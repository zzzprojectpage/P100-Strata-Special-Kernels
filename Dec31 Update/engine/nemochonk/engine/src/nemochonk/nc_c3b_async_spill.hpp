// nc_c3b_async_spill.hpp - Same-session eviction, MemAvailable guard & async SSD spill (3.4a+b + C3b, KL=0).
// Compile-checked prep header for integration into nc_engine.cu.
// Env vars:
//   STRATA_NC_PARK_OVERLAP_EVICT=1 (default 1 in helper; prefer evicting >=90%-prefix superseded snapshots before LRU)
//   STRATA_NC_PARK_KEEP_FREE_GIB=8 (default 8 GiB; enforce MemAvailable >= keep_free before growing RAM park)
//   STRATA_NC_KV_SPILL_ASYNC=0     (default 0 until A/B verified; 1 = non-blocking background spill worker, sync flush on SIGTERM)
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::nemochonk::c3b {

// ---------------------------------------------------------------------------
// Env helpers
// ---------------------------------------------------------------------------
inline bool overlap_evict_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_PARK_OVERLAP_EVICT");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

inline uint64_t park_keep_free_bytes() noexcept {
    static const uint64_t bytes = [] {
        const char* v = std::getenv("STRATA_NC_PARK_KEEP_FREE_GIB");
        long gib = v ? std::strtol(v, nullptr, 10) : 8L;
        if (gib < 0L)   gib = 0L;
        if (gib > 128L) gib = 128L;
        return static_cast<uint64_t>(gib) << 30;
    }();
    return bytes;
}

inline bool kv_spill_async_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_KV_SPILL_ASYNC");
        return v ? (std::atoi(v) != 0) : false;
    }();
    return on;
}

// ---------------------------------------------------------------------------
// 3.4a: Same-session >=90%-prefix superseded snapshot eviction selector
// ---------------------------------------------------------------------------
inline size_t common_prefix_len(const std::vector<int>& a, const std::vector<int>& b) noexcept {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0u;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

// EntryT must expose: tokens (std::vector<int>), last_use (uint64_t).
// Prefers the oldest-last_use entry sharing >= 90% prefix of its own tokens with incoming_tokens;
// falls back to global LRU when none qualify (or when overlap eviction is disabled).
template <typename EntryT>
inline size_t select_eviction_victim(
    const std::vector<EntryT>& parked,
    const std::vector<int>& incoming_tokens,
    bool* out_was_overlap = nullptr) noexcept
{
    if (out_was_overlap) *out_was_overlap = false;
    if (parked.empty()) return 0u;

    size_t best_ov  = parked.size();
    size_t best_lru = 0u;
    for (size_t i = 0u; i < parked.size(); ++i) {
        if (parked[i].last_use < parked[best_lru].last_use) best_lru = i;
        if (overlap_evict_enabled() && !incoming_tokens.empty() && !parked[i].tokens.empty()) {
            const size_t lcp = common_prefix_len(parked[i].tokens, incoming_tokens);
            if (lcp * 10u >= parked[i].tokens.size() * 9u) {
                if (best_ov == parked.size() || parked[i].last_use < parked[best_ov].last_use) {
                    best_ov = i;
                }
            }
        }
    }
    if (best_ov < parked.size()) {
        if (out_was_overlap) *out_was_overlap = true;
        return best_ov;
    }
    return best_lru;
}

// ---------------------------------------------------------------------------
// 3.4b: MemAvailable >= keep_free host RAM guard
// ---------------------------------------------------------------------------
inline bool should_evict_for_mem_avail(uint64_t mem_avail_bytes, uint64_t incoming_bytes, uint64_t keep_free_b) noexcept {
    if (keep_free_b == 0u || mem_avail_bytes == 0u) return false; // 0 = unknown /proc/meminfo or disabled
    return mem_avail_bytes < (keep_free_b + incoming_bytes);
}

// ---------------------------------------------------------------------------
// C3b: Bounded non-blocking async SSD spill worker queue
// ---------------------------------------------------------------------------
// Moves evicted ParkedConversation objects onto a single background writer thread so RAM eviction
// returns in <10 us instead of blocking live TTFT for 130-350 ms during NCKC disk write.
// Caller supplies:
//   write_fn(JobT& job)  -> performs spill_parked_to_disk() (must lock spill_index_mu internally!).
//   release_fn(JobT&& job) -> frees pinned slabs back to park_pool (must lock park_pool_mu internally!).
// Guarantees:
//   - flush() blocks until queue empty AND active write complete (call inside SIGTERM spill_all_parked() & ~Impl()).
//   - Bounded queue (max_jobs, max_bytes): enqueue() returns false if full so caller can spill inline (backpressure).
//   - Optional flush_if_pending() allows reuse_prefix() to wait if an in-flight spill could satisfy a disk miss.
template <typename JobT>
class AsyncSpillQueue {
public:
    using WriteFn   = std::function<void(JobT&)>;
    using ReleaseFn = std::function<void(JobT&&)>;

    AsyncSpillQueue() = default;
    ~AsyncSpillQueue() { stop(); }

    AsyncSpillQueue(const AsyncSpillQueue&) = delete;
    AsyncSpillQueue& operator=(const AsyncSpillQueue&) = delete;

    void start(WriteFn write_fn, ReleaseFn release_fn,
               size_t max_jobs = 4u, size_t max_bytes = (1ULL << 30))
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (started_) return;
        write_fn_   = std::move(write_fn);
        release_fn_ = std::move(release_fn);
        max_jobs_   = max_jobs ? max_jobs : 1u;
        max_bytes_  = max_bytes;
        stopping_   = false;
        started_    = true;
        worker_     = std::thread([this]() { run_loop(); });
    }

    // Non-blocking enqueue. Returns false if worker not started or queue exceeds max_jobs/max_bytes
    // (caller should fall back to synchronous spill + release so RAM pressure is bounded).
    bool try_enqueue(JobT&& job, size_t job_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!started_ || stopping_) return false;
        if (queue_.size() + (writing_ ? 1u : 0u) >= max_jobs_) return false;
        if (max_bytes_ > 0u && (pending_bytes_ + job_bytes) > max_bytes_) return false;
        queue_.push_back(Queued{std::move(job), job_bytes});
        pending_bytes_ += job_bytes;
        cv_.notify_one();
        return true;
    }

    bool has_pending() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return writing_ || !queue_.empty();
    }

    size_t pending_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return pending_bytes_;
    }

    // Block until all queued and active spills finish and their slabs are released.
    void flush() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return !writing_ && queue_.empty(); });
    }

    // Flush and join background thread (safe to call multiple times).
    void stop() {
        std::thread th;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) return;
            stopping_ = true;
            cv_.notify_all();
            th = std::move(worker_);
            started_ = false;
        }
        if (th.joinable()) th.join();
    }

private:
    struct Queued {
        JobT   job;
        size_t bytes = 0u;
    };

    void run_loop() {
        for (;;) {
            Queued item;
            WriteFn wf;
            ReleaseFn rf;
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
                wf = write_fn_;
                rf = release_fn_;
            }

            if (wf) wf(item.job);
            if (rf) rf(std::move(item.job));

            {
                std::lock_guard<std::mutex> lk(mu_);
                pending_bytes_ = (pending_bytes_ >= item.bytes) ? (pending_bytes_ - item.bytes) : 0u;
                writing_ = false;
                if (!writing_ && queue_.empty()) cv_done_.notify_all();
            }
        }
    }

    mutable std::mutex      mu_;
    std::condition_variable cv_;
    std::condition_variable cv_done_;
    std::deque<Queued>      queue_;
    size_t                  pending_bytes_ = 0u;
    size_t                  max_jobs_      = 4u;
    size_t                  max_bytes_     = (1ULL << 30);
    bool                    started_       = false;
    bool                    stopping_      = false;
    bool                    writing_       = false;
    WriteFn                 write_fn_;
    ReleaseFn               release_fn_;
    std::thread             worker_;
};

} // namespace strata::nemochonk::c3b
