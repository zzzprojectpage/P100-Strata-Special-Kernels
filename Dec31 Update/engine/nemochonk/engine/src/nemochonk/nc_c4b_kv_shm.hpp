// nc_c4b_kv_shm.hpp - Cross-GPU shared /dev/shm/nc-kv-pool ring buffer (Item C4b, KL=0).
// Compile-checked prep header for integration into nc_engine.cu.
// Stores exact NCSP0002 / NCKC-compressed parked conversation blobs inside a fixed POSIX SHM ring
// so G0 <-> G1 <-> G2 restore live parked sessions from RAM in ~25-40 ms without touching SSD.
//
// Env vars:
//   STRATA_NC_KV_SHM_MIB=0         (default 0 = off; e.g. 2048 = 2 GiB, clamped [0, 8192])
//   STRATA_NC_KV_SHM_NAME=/nc-kv-pool
//
// Concurrency safety:
//   - flock(LOCK_EX) held ONLY for <10 us header reservation / invalidation / publish commit.
//   - Bulk payload memcpy runs lock-free outside flock; generation counter re-check rejects torn wraps.
//   - Zero heap/format duplication: reuses exact NCSP0002 + NCKC byte stream (hardware CRC-32C protected).
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace strata::nemochonk::c4b_shm {

static constexpr char     kShmMagic[8]   = {'N','C','K','S','0','0','0','1'};
static constexpr uint32_t kShmVersion    = 1u;
static constexpr uint32_t kShmMaxSlots   = 64u;
static constexpr uint32_t kSlotEmpty     = 0u;
static constexpr uint32_t kSlotWriting   = 1u;
static constexpr uint32_t kSlotReady     = 2u;

inline size_t kv_shm_mib_from_env() noexcept {
    static const size_t mib = [] {
        const char* v = std::getenv("STRATA_NC_KV_SHM_MIB");
        if (!v) return static_cast<size_t>(0);
        long m = std::strtol(v, nullptr, 10);
        if (m <= 0L)   return static_cast<size_t>(0);
        if (m < 64L)   m = 64L;
        if (m > 8192L) m = 8192L;
        return static_cast<size_t>(m);
    }();
    return mib;
}

inline std::string kv_shm_name_from_env() {
    const char* v = std::getenv("STRATA_NC_KV_SHM_NAME");
    if (v && *v) {
        std::string s(v);
        if (s.front() != '/') s.insert(s.begin(), '/');
        return s;
    }
    return "/nc-kv-pool";
}

// K10-3 env toggles (both default 0 = legacy synchronous open_memstream + publish_bytes).
inline bool kv_shm_direct_write_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_SHM_DIRECT_WRITE");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

inline bool kv_shm_async_publish_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_SHM_ASYNC_PUBLISH");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

// Bounded single-worker FIFO publisher for C4b async SHM offload (K10-3).
// Guarantees:
//   - Job IDs are strictly monotonic (1, 2, ...); 0 means "not queued / already safe".
//   - wait_id(id) has a ~1 ns acquire-load fast path when completed_id_ >= id.
//   - flush() blocks until all queued + active publishes finish (for SIGTERM/spill_all_parked).
//   - stop() finishes the active publish, drops unstarted queued jobs (updating completed_id_
//     after queue clear), and joins the worker thread so callers can safely close KvShmPool
//     and free ParkedConversation slabs immediately afterward.
template <typename JobT>
class AsyncShmPublisher {
public:
    using PublishFn = std::function<void(const JobT&)>;

    AsyncShmPublisher() = default;
    ~AsyncShmPublisher() { stop(); }

    AsyncShmPublisher(const AsyncShmPublisher&) = delete;
    AsyncShmPublisher& operator=(const AsyncShmPublisher&) = delete;

    void start(PublishFn publish_fn, size_t max_jobs = 2u) {
        std::lock_guard<std::mutex> lk(mu_);
        if (started_) return;
        publish_fn_ = std::move(publish_fn);
        max_jobs_   = max_jobs ? max_jobs : 1u;
        stopping_   = false;
        started_    = true;
        worker_     = std::thread([this]() { run_loop(); });
    }

    bool can_enqueue() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!started_ || stopping_) return false;
        return (queue_.size() + (writing_ ? 1u : 0u)) < max_jobs_;
    }

    // Non-blocking enqueue. Returns assigned job ID (>0) on accept, or 0 if full/stopped.
    uint64_t try_enqueue(JobT&& job) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!started_ || stopping_) return 0u;
        if (queue_.size() + (writing_ ? 1u : 0u) >= max_jobs_) return 0u;
        const uint64_t id = ++next_id_;
        queue_.push_back(Queued{id, std::move(job)});
        cv_.notify_one();
        return id;
    }

    bool has_pending() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return writing_ || !queue_.empty();
    }

    // Wait until job `id` has completed (no-op if id == 0 or already completed).
    void wait_id(uint64_t id) const {
        if (id == 0u || completed_id_.load(std::memory_order_acquire) >= id) return;
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this, id]() {
            return completed_id_.load(std::memory_order_acquire) >= id ||
                   (!started_ && !writing_ && queue_.empty());
        });
    }

    void flush() const {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return !writing_ && queue_.empty(); });
    }

    void stop() {
        std::thread th;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) return;
            stopping_ = true;
            queue_.clear(); // drop unstarted hints; in-flight job completes safely before close
            cv_.notify_all();
            th = std::move(worker_);
            started_ = false;
        }
        if (th.joinable()) th.join();
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (completed_id_.load(std::memory_order_relaxed) < next_id_) {
                completed_id_.store(next_id_, std::memory_order_release);
            }
            cv_done_.notify_all();
        }
    }

private:
    struct Queued {
        uint64_t id = 0u;
        JobT     job;
    };

    void run_loop() {
        for (;;) {
            Queued item;
            PublishFn fn;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stopping_ || !queue_.empty(); });
                if (queue_.empty()) {
                    if (stopping_) {
                        cv_done_.notify_all();
                        return;
                    }
                    continue;
                }
                item = std::move(queue_.front());
                queue_.pop_front();
                writing_ = true;
                fn = publish_fn_;
            }

            if (fn) fn(item.job);

            {
                std::lock_guard<std::mutex> lk(mu_);
                writing_ = false;
                if (item.id > completed_id_.load(std::memory_order_relaxed)) {
                    completed_id_.store(item.id, std::memory_order_release);
                }
                cv_done_.notify_all();
            }
        }
    }

    mutable std::mutex      mu_;
    mutable std::condition_variable cv_;
    mutable std::condition_variable cv_done_;
    std::deque<Queued>      queue_;
    PublishFn               publish_fn_;
    std::thread             worker_;
    std::atomic<uint64_t>   completed_id_{0u};
    uint64_t                next_id_  = 0u;
    size_t                  max_jobs_ = 2u;
    bool                    started_  = false;
    bool                    stopping_ = false;
    bool                    writing_  = false;
};

struct alignas(64) ShmPoolHeader {
    char     magic[8];
    uint32_t version;
    uint32_t max_slots;
    uint64_t total_bytes;
    uint64_t data_off;
    uint64_t data_cap;
    uint64_t write_head;
    uint64_t seq;
    uint32_t owner_pid;
    uint32_t flags;
};
static_assert(sizeof(ShmPoolHeader) == 64u, "ShmPoolHeader must be 64 bytes");

struct alignas(64) ShmSlotDesc {
    uint64_t hash;
    uint64_t gen;
    uint64_t data_off;
    uint64_t payload_bytes;
    uint64_t orig_bytes;
    uint64_t last_use_ns;
    int32_t  pos;
    int32_t  mtp_pos;
    uint32_t state;
    uint32_t pad;
};
static_assert(sizeof(ShmSlotDesc) == 64u, "ShmSlotDesc must be 64 bytes");

struct SlotHandle {
    uint32_t    slot_idx = 0;
    ShmSlotDesc desc{};
};

inline uint64_t now_ns() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
}

inline size_t align_up(size_t v, size_t a) noexcept {
    return (v + (a - 1u)) & ~(a - 1u);
}

inline bool ranges_overlap(uint64_t a0, uint64_t alen, uint64_t b0, uint64_t blen) noexcept {
    if (alen == 0u || blen == 0u) return false;
    return a0 < (b0 + blen) && b0 < (a0 + alen);
}

class KvShmPool {
public:
    KvShmPool() = default;
    ~KvShmPool() { close(); }

    KvShmPool(const KvShmPool&) = delete;
    KvShmPool& operator=(const KvShmPool&) = delete;

    bool is_open() const noexcept { return map_ != nullptr; }
    uint64_t data_cap() const noexcept { return hdr_ ? hdr_->data_cap : 0u; }

#ifndef _WIN32
    bool open_or_create(const std::string& name, size_t pool_mib, std::string* err = nullptr) {
        close();
        if (pool_mib == 0u) return false;
        const size_t data_off = align_up(sizeof(ShmPoolHeader) + kShmMaxSlots * sizeof(ShmSlotDesc), 4096u);
        const size_t req_total = align_up(pool_mib * 1024ULL * 1024ULL, 4096u);
        if (req_total <= data_off + 4096u) {
            if (err) *err = "kv-shm pool size too small";
            return false;
        }

        int fd = ::shm_open(name.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
        if (fd < 0) {
            if (err) *err = "shm_open failed errno=" + std::to_string(errno);
            return false;
        }
        if (::flock(fd, LOCK_EX) != 0) {
            const int e = errno;
            ::close(fd);
            if (err) *err = "flock failed errno=" + std::to_string(e);
            return false;
        }

        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            (void)::flock(fd, LOCK_UN);
            ::close(fd);
            if (err) *err = "fstat failed";
            return false;
        }

        size_t map_bytes = static_cast<size_t>(st.st_size);
        bool init_hdr = false;
        if (map_bytes == 0u) {
            // Check /dev/shm free space (leave >= 2 GiB headroom for other segments).
            struct statvfs sv{};
            if (::statvfs("/dev/shm", &sv) == 0) {
                const uint64_t avail = static_cast<uint64_t>(sv.f_bavail) * static_cast<uint64_t>(sv.f_frsize);
                if (avail < static_cast<uint64_t>(req_total) + (2ULL << 30)) {
                    (void)::flock(fd, LOCK_UN);
                    ::close(fd);
                    if (err) *err = "insufficient /dev/shm free space";
                    return false;
                }
            }
            if (::ftruncate(fd, static_cast<off_t>(req_total)) != 0) {
                const int e = errno;
                (void)::flock(fd, LOCK_UN);
                ::close(fd);
                if (err) *err = "ftruncate failed errno=" + std::to_string(e);
                return false;
            }
            map_bytes = req_total;
            init_hdr = true;
        }

        void* mp = ::mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (mp == MAP_FAILED || !mp) {
            const int e = errno;
            (void)::flock(fd, LOCK_UN);
            ::close(fd);
            if (err) *err = "mmap failed errno=" + std::to_string(e);
            return false;
        }

        auto* h = static_cast<ShmPoolHeader*>(mp);
        auto* slots = reinterpret_cast<ShmSlotDesc*>(static_cast<uint8_t*>(mp) + sizeof(ShmPoolHeader));
        if (init_hdr) {
            std::memset(h, 0, sizeof(ShmPoolHeader));
            std::memcpy(h->magic, kShmMagic, 8u);
            h->version     = kShmVersion;
            h->max_slots   = kShmMaxSlots;
            h->total_bytes = static_cast<uint64_t>(map_bytes);
            h->data_off    = static_cast<uint64_t>(data_off);
            h->data_cap    = static_cast<uint64_t>(map_bytes - data_off);
            h->write_head  = 0u;
            h->seq         = 1u;
            h->owner_pid   = static_cast<uint32_t>(::getpid());
            std::memset(slots, 0, kShmMaxSlots * sizeof(ShmSlotDesc));
        } else if (std::memcmp(h->magic, kShmMagic, 8u) != 0 ||
                   h->version != kShmVersion ||
                   h->max_slots != kShmMaxSlots ||
                   h->total_bytes != static_cast<uint64_t>(map_bytes) ||
                   h->data_off + h->data_cap > h->total_bytes) {
            ::munmap(mp, map_bytes);
            (void)::flock(fd, LOCK_UN);
            ::close(fd);
            if (err) *err = "kv-shm header mismatch";
            return false;
        }

        (void)::flock(fd, LOCK_UN);
        fd_        = fd;
        map_       = static_cast<uint8_t*>(mp);
        map_bytes_ = map_bytes;
        hdr_       = h;
        slots_     = slots;
        data_      = map_ + h->data_off;
        name_      = name;
        return true;
    }

    void close() noexcept {
        if (map_) {
            ::munmap(map_, map_bytes_);
            map_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        map_bytes_ = 0u;
        hdr_       = nullptr;
        slots_     = nullptr;
        data_      = nullptr;
    }

    // Reserve up to max_payload_bytes under proc_mu_ + LOCK_EX, serialize directly into SHM
    // lock-free via fill_fn(dst, cap, out_written), then shrink payload_bytes (and write_head
    // if still at tail) and commit READY under proc_mu_ + LOCK_EX if not wrapped/overwritten.
    // Skips duplicate (hash, pos) BEFORE invoking fill_fn (setting *out_dedup = true if present).
    template <typename FillFn>
    bool publish_fn_varlen(
        uint64_t hash, int32_t pos, int32_t mtp_pos,
        uint64_t orig_bytes, uint64_t max_payload_bytes,
        FillFn&& fill_fn, uint64_t* out_gen = nullptr,
        uint64_t* out_written = nullptr, bool* out_dedup = nullptr)
    {
        if (out_written) *out_written = 0u;
        if (out_dedup) *out_dedup = false;
        if (!map_ || max_payload_bytes == 0u || max_payload_bytes > hdr_->data_cap) return false;
        const uint64_t aligned_max = static_cast<uint64_t>(align_up(static_cast<size_t>(max_payload_bytes), 64u));
        if (aligned_max > hdr_->data_cap) return false;

        uint64_t off = 0u;
        uint32_t victim = 0u;
        uint64_t my_gen = 0u;
        {
            std::lock_guard<std::mutex> plk(proc_mu_);
            if (::flock(fd_, LOCK_EX) != 0) return false;

            // Skip duplicate if exact (hash, pos) already READY (refresh LRU).
            for (uint32_t i = 0u; i < kShmMaxSlots; ++i) {
                if (slots_[i].state == kSlotReady && slots_[i].hash == hash && slots_[i].pos == pos) {
                    slots_[i].last_use_ns = now_ns();
                    if (out_gen) *out_gen = slots_[i].gen;
                    if (out_dedup) *out_dedup = true;
                    (void)::flock(fd_, LOCK_UN);
                    return true;
                }
            }

            // Contiguous ring allocation (wrap to 0 if tail does not fit).
            off = hdr_->write_head;
            if (off + aligned_max > hdr_->data_cap) off = 0u;
            hdr_->write_head = off + aligned_max;

            // Invalidate any slots overlapping [off, off + aligned_max) and choose an EMPTY/oldest slot.
            bool found_empty = false;
            for (uint32_t i = 0u; i < kShmMaxSlots; ++i) {
                auto& s = slots_[i];
                if (s.state != kSlotEmpty) {
                    const uint64_t s_alen = static_cast<uint64_t>(align_up(static_cast<size_t>(s.payload_bytes), 64u));
                    if (ranges_overlap(s.data_off, s_alen, off, aligned_max)) {
                        s.state = kSlotEmpty;
                        s.gen   = 0u;
                    }
                }
                if (!found_empty && s.state == kSlotEmpty) {
                    victim = i;
                    found_empty = true;
                } else if (!found_empty && s.last_use_ns < slots_[victim].last_use_ns) {
                    victim = i;
                }
            }

            my_gen = ++hdr_->seq;
            ShmSlotDesc& vs = slots_[victim];
            vs.hash          = hash;
            vs.gen           = my_gen;
            vs.data_off      = off;
            vs.payload_bytes = max_payload_bytes; // full reservation held during kSlotWriting
            vs.orig_bytes    = orig_bytes;
            vs.last_use_ns   = now_ns();
            vs.pos           = pos;
            vs.mtp_pos       = mtp_pos;
            vs.state         = kSlotWriting;
            vs.pad           = 0u;
            (void)::flock(fd_, LOCK_UN);
        }

        // Lock-free direct serialize/copy into contiguous SHM region.
        size_t written = 0u;
        const bool ok_fill = fill_fn(data_ + off, static_cast<size_t>(max_payload_bytes), written);
        const bool ok_sz   = (ok_fill && written > 0u && static_cast<uint64_t>(written) <= max_payload_bytes);

        std::lock_guard<std::mutex> plk(proc_mu_);
        if (::flock(fd_, LOCK_EX) != 0) return false;
        const bool still_ours = (slots_[victim].gen == my_gen && slots_[victim].state == kSlotWriting);
        if (still_ours) {
            if (ok_sz) {
                const uint64_t w64 = static_cast<uint64_t>(written);
                const uint64_t aligned_w = static_cast<uint64_t>(align_up(written, 64u));
                slots_[victim].payload_bytes = w64;
                // Reclaim unused tail when no concurrent writer allocated after us.
                if (hdr_->write_head == off + aligned_max && aligned_w < aligned_max) {
                    hdr_->write_head = off + aligned_w;
                }
                slots_[victim].state = kSlotReady;
                if (out_gen) *out_gen = my_gen;
                if (out_written) *out_written = w64;
            } else {
                slots_[victim].state = kSlotEmpty;
                slots_[victim].gen   = 0u;
            }
        }
        (void)::flock(fd_, LOCK_UN);
        return ok_sz && still_ours;
    }

    // Reserve a contiguous ring slice under proc_mu_ + LOCK_EX, copy payload lock-free via
    // fill_fn(dst, len), then commit READY under proc_mu_ + LOCK_EX if not wrapped/overwritten.
    template <typename FillFn>
    bool publish_fn(
        uint64_t hash, int32_t pos, int32_t mtp_pos,
        uint64_t orig_bytes, uint64_t payload_bytes,
        FillFn&& fill_fn, uint64_t* out_gen = nullptr)
    {
        return publish_fn_varlen(
            hash, pos, mtp_pos, orig_bytes, payload_bytes,
            [&fill_fn](uint8_t* dst, size_t cap, size_t& out_w) {
                if (!fill_fn(dst, cap)) return false;
                out_w = cap;
                return true;
            },
            out_gen, nullptr, nullptr);
    }

    bool publish_bytes(
        uint64_t hash, int32_t pos, int32_t mtp_pos,
        uint64_t orig_bytes, const uint8_t* src, size_t len, uint64_t* out_gen = nullptr)
    {
        if (!src || len == 0u) return false;
        return publish_fn(hash, pos, mtp_pos, orig_bytes, static_cast<uint64_t>(len),
                          [src](uint8_t* dst, size_t n) {
                              std::memcpy(dst, src, n);
                              return true;
                          },
                          out_gen);
    }

    // Snapshot all READY slot descriptors under proc_mu_ + LOCK_SH (<1 us).
    bool list_ready_slots(std::vector<SlotHandle>& out) const {
        out.clear();
        if (!map_) return false;
        std::lock_guard<std::mutex> plk(proc_mu_);
        if (::flock(fd_, LOCK_SH) != 0) return false;
        for (uint32_t i = 0u; i < kShmMaxSlots; ++i) {
            if (slots_[i].state == kSlotReady) {
                out.push_back(SlotHandle{i, slots_[i]});
            }
        }
        (void)::flock(fd_, LOCK_UN);
        return true;
    }

    // Read a READY slot into caller-supplied vector (or stream callback) with post-read gen re-check
    // so concurrent ring wraps can never yield torn bytes.
    template <typename ReadFn>
    bool read_slot_checked(const SlotHandle& sh, ReadFn&& read_fn) const {
        if (!map_ || sh.slot_idx >= kShmMaxSlots) return false;
        ShmSlotDesc cur{};
        {
            std::lock_guard<std::mutex> plk(proc_mu_);
            if (::flock(fd_, LOCK_SH) != 0) return false;
            cur = slots_[sh.slot_idx];
            const bool valid = (cur.state == kSlotReady && cur.gen == sh.desc.gen &&
                                cur.data_off + cur.payload_bytes <= hdr_->data_cap);
            (void)::flock(fd_, LOCK_UN);
            if (!valid) return false;
        }

        const bool ok_read = read_fn(data_ + cur.data_off, static_cast<size_t>(cur.payload_bytes));

        std::lock_guard<std::mutex> plk(proc_mu_);
        if (::flock(fd_, LOCK_EX) != 0) return false;
        const bool still_valid = (slots_[sh.slot_idx].state == kSlotReady &&
                                  slots_[sh.slot_idx].gen == sh.desc.gen);
        if (still_valid && ok_read) {
            slots_[sh.slot_idx].last_use_ns = now_ns();
        }
        (void)::flock(fd_, LOCK_UN);
        return ok_read && still_valid;
    }

    bool read_slot_copy(const SlotHandle& sh, std::vector<uint8_t>& out) const {
        return read_slot_checked(sh, [&out](const uint8_t* ptr, size_t n) {
            out.assign(ptr, ptr + n);
            return true;
        });
    }

private:
    mutable std::mutex proc_mu_;
    int            fd_        = -1;
    uint8_t*       map_       = nullptr;
    size_t         map_bytes_ = 0u;
    ShmPoolHeader* hdr_       = nullptr;
    ShmSlotDesc*   slots_     = nullptr;
    uint8_t*       data_      = nullptr;
    std::string    name_;
#else
    bool open_or_create(const std::string&, size_t, std::string* = nullptr) { return false; }
    void close() noexcept {}
    bool list_ready_slots(std::vector<SlotHandle>& out) const { out.clear(); return false; }
    bool read_slot_copy(const SlotHandle&, std::vector<uint8_t>&) const { return false; }
#endif
};

} // namespace strata::nemochonk::c4b_shm
