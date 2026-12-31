// nc_shared_arena.hpp - Cross-process read-only shared weight arena (POSIX shm_open + MAP_SHARED PROT_READ).
// Supports:
//   - Single-NUMA: STRATA_NC_SHARED_ARENA=<name> (+ STRATA_NC_SHARED_ARENA_NUMA=0|1)
//   - Dual-NUMA:   STRATA_NC_SHARED_ARENA_DUAL=<prefix> (binds /<prefix>-n0 to Node 0, /<prefix>-n1 to Node 1)
//                  or STRATA_NC_SHARED_ARENA=<n0>,<n1>
//   - Compact W1+W2_col layout (NC_SHM_FLAG_COMPACT): 46.22 GiB/node (29L) = 92.44 GiB dual in 104G /dev/shm.
//   - NCAR2 directory header structs for Phase 2 pre-packed /nc-dense segment.
// Pure POSIX C++17 (no CUDA header dependency; strata-arena-keeper compiles with plain g++).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <atomic>
#include <cerrno>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/mempolicy.h>
#endif
#endif

namespace strata::nemochonk {

struct NcSharedLayerDesc {
    int32_t  layer_idx = -1;
    uint32_t reserved = 0;
    uint64_t eb_total = 0;
    uint64_t aligned_eb = 0;
    uint64_t arena_off = 0;
    uint64_t arena_bytes = 0;
    uint64_t w2_col_off = 0;
    uint64_t w2_col_bytes = 0;
    uint64_t w2_col_p_bytes = 0;
    uint64_t w2_col_s_bytes = 0;
    uint64_t w2_col_stride = 0;
};

struct NcSharedArenaHeader {
    char     magic[8];          // "NCAR1\0\0\0" (or "NCAR2\0\0\0" for v2 dense pack)
    uint32_t version;           // 1 (MOE) or 2 (NCAR2)
    uint32_t num_layers;
    uint32_t num_experts;
    uint32_t latent_dim;
    uint32_t hidden_dim;
    uint32_t has_w2_col;        // 0 or 1
    uint64_t model_fingerprint;
    uint64_t total_bytes;
    uint64_t ready;             // 0 = initializing, 1 = complete
    uint32_t flags;             // NC_SHM_FLAG_*
    uint32_t section_kind;      // NC_SHM_SEC_MOE_COMPACT (0) or NC_SHM_SEC_DENSE_PACK (1)
    uint64_t pad[1];
    // Followed immediately by NcSharedLayerDesc layers[num_layers] (or NcDenseEntry[num_layers]), padded to 2 MiB.
};

// NCAR2 Phase 2 dense pack entry (64-byte aligned).
struct NcDenseEntry {
    uint64_t name_hash64 = 0;
    uint32_t qtype = 0;
    uint32_t flags = 0;         // bit 0: col_w2, bit 1: fused_qkv, bit 2: f16
    uint32_t N = 0;
    uint32_t K = 0;
    uint64_t off_data = 0;
    uint64_t bytes_data = 0;
    uint64_t off_scale = 0;
    uint64_t bytes_scale = 0;
    uint64_t reserved = 0;
};

static constexpr uint32_t NC_SHM_FLAG_COMPACT      = 1u;
static constexpr uint32_t NC_SHM_SEC_MOE_COMPACT = 0u;
static constexpr uint32_t NC_SHM_SEC_DENSE_PACK  = 1u;

static inline uint64_t nc_shm_align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

static inline uint64_t nc_shm_fnv1a(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline std::string nc_shm_sanitize_name(const std::string& raw) {
    std::string out;
    out.reserve(raw.size() + 1);
    for (char c : raw) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.') {
            out.push_back(c);
        } else if (c == '/' && !out.empty()) {
            out.push_back('_');
        }
    }
    return out;
}

static inline int nc_shm_first_cpu_of_node(int node) {
#if defined(__linux__)
    char p[128];
    std::snprintf(p, sizeof(p), "/sys/devices/system/node/node%d/cpulist", node);
    if (FILE* f = std::fopen(p, "r")) {
        int cpu = -1;
        if (std::fscanf(f, "%d", &cpu) == 1 && cpu >= 0) {
            std::fclose(f);
            return cpu;
        }
        std::fclose(f);
    }
#else
    (void)node;
#endif
    return 0;
}

static inline void nc_shm_touch_2m_on_node(void* addr, size_t nbytes, int node) {
#if defined(__linux__)
    if (!addr || nbytes == 0) return;
    uint8_t* base = static_cast<uint8_t*>(addr);
    constexpr size_t page2m = (2u << 20);
    const size_t n_thr = (nbytes >= (64u << 20)) ? 4u : 1u;
    const size_t chunk = ((nbytes / n_thr) + page2m - 1u) & ~(page2m - 1u);
    const int cpu0 = (node >= 0) ? nc_shm_first_cpu_of_node(node) : -1;
    std::vector<std::thread> ths;
    ths.reserve(n_thr);
    for (size_t t = 0; t < n_thr; ++t) {
        const size_t off = t * chunk;
        if (off >= nbytes) break;
        const size_t len = std::min(chunk, nbytes - off);
        ths.emplace_back([base, off, len, cpu0, t, page2m]() {
            if (cpu0 >= 0) {
                cpu_set_t set;
                CPU_ZERO(&set);
                CPU_SET(cpu0 + (int)t, &set);
                (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
            }
            for (size_t i = off; i < off + len; i += page2m) base[i] = 0;
            if (len > 0) base[off + len - 1u] = 0;
        });
    }
    for (auto& th : ths) th.join();
#else
    (void)addr; (void)nbytes; (void)node;
#endif
}

static inline double nc_shm_verify_pages_node(const void* addr, size_t nbytes, int want_nd,
                                              int& first_nd, size_t max_samples = 64u) {
    first_nd = -99;
#if defined(__linux__)
    if (!addr || nbytes == 0 || want_nd < 0) return 0.0;
    const uint8_t* base = static_cast<const uint8_t*>(addr);
    const size_t n_samp = std::min<size_t>(max_samples, std::max<size_t>(1u, nbytes / (2u << 20)));
    std::vector<void*> pts(n_samp);
    std::vector<int> sts(n_samp, -99);
    for (size_t i = 0; i < n_samp; ++i) {
        const size_t off = (n_samp == 1u) ? 0u : ((i * (nbytes - 1u)) / (n_samp - 1u)) & ~size_t(4095);
        pts[i] = const_cast<uint8_t*>(base + off);
    }
    if (::syscall(SYS_move_pages, 0, (unsigned long)n_samp, pts.data(), nullptr, sts.data(), 0) != 0) return 0.0;
    first_nd = sts[0];
    size_t bad = 0;
    for (size_t i = 0; i < n_samp; ++i) {
        if (sts[i] != want_nd) ++bad;
    }
    return ((double)bad / (double)n_samp) * ((double)nbytes / 1048576.0);
#else
    (void)addr; (void)nbytes; (void)want_nd; (void)max_samples;
    return 0.0;
#endif
}

class NcSharedArena {
public:
    NcSharedArena() = default;
    ~NcSharedArena() { close(); }
    NcSharedArena(const NcSharedArena&) = delete;
    NcSharedArena& operator=(const NcSharedArena&) = delete;

    bool active() const noexcept { return map_ != nullptr || rw_map_ != nullptr; }
    bool is_ro() const noexcept { return map_ != nullptr; }
    bool is_creator() const noexcept { return created_; }
    bool has_w2_col() const noexcept { return has_w2_col_; }
    bool is_compact() const noexcept { return compact_; }
    int  bound_numa_node() const noexcept { return bound_numa_node_; }
    bool is_interleaved() const noexcept { return interleaved_; }
    const void* ro_base() const noexcept { return map_; }
    void* ro_base_mut() noexcept { return map_; }
    void* rw_base() noexcept { return rw_map_; }
    const std::string& shm_name() const noexcept { return shm_name_; }
    size_t total_bytes() const noexcept { return total_bytes_; }
    size_t num_layers() const noexcept { return layers_.size(); }

    static bool check_thp_and_space(size_t need_bytes, const std::string& shm_name, bool verbose = true) {
#if defined(__linux__)
        bool thp_ok = false;
        bool mount_huge = false;
        std::string shmem_val = "unknown";
        if (FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/shmem_enabled", "r")) {
            char buf[256] = {};
            if (std::fgets(buf, sizeof(buf), f)) {
                shmem_val = buf;
                while (!shmem_val.empty() && (shmem_val.back() == '\n' || shmem_val.back() == '\r')) shmem_val.pop_back();
                if (shmem_val.find("[advise]") != std::string::npos ||
                    shmem_val.find("[always]") != std::string::npos ||
                    shmem_val.find("[within_size]") != std::string::npos) {
                    thp_ok = true;
                }
            }
            std::fclose(f);
        }
        if (FILE* f = std::fopen("/proc/mounts", "r")) {
            char line[512] = {};
            while (std::fgets(line, sizeof(line), f)) {
                if (std::strstr(line, " /dev/shm ") &&
                    (std::strstr(line, "huge=advise") || std::strstr(line, "huge=always") ||
                     std::strstr(line, "huge=within_size"))) {
                    mount_huge = true;
                    break;
                }
            }
            std::fclose(f);
        }
        struct statvfs sv{};
        uint64_t avail_b = 0;
        if (::statvfs("/dev/shm", &sv) == 0) {
            avail_b = (uint64_t)sv.f_bavail * (uint64_t)sv.f_frsize;
        }
        const double need_gib = (double)need_bytes / (1024.0 * 1024.0 * 1024.0);
        const double avail_gib = (double)avail_b / (1024.0 * 1024.0 * 1024.0);
        if (verbose && (!thp_ok || !mount_huge)) {
            std::fprintf(stderr,
                "[nc-shm] WARNING: THP for /dev/shm is NOT active (shmem_enabled=\"%s\", mount_huge=%d). "
                "For 2 MiB pages, ask admin to run:\n"
                "[nc-shm]   sudo mount -o remount,huge=advise,size=104G /dev/shm && "
                "echo advise | sudo tee /sys/kernel/mm/transparent_hugepage/shmem_enabled\n",
                shmem_val.c_str(), mount_huge ? 1 : 0);
        }
        if (verbose && avail_b > 0 && avail_b < need_bytes) {
            std::fprintf(stderr,
                "[nc-shm] WARNING: /dev/shm free %.2f GiB < need %.2f GiB for %s\n",
                avail_gib, need_gib, shm_name.c_str());
        }
        return thp_ok && mount_huge && (avail_b == 0 || avail_b >= need_bytes);
#else
        (void)need_bytes; (void)shm_name; (void)verbose;
        return true;
#endif
    }

    bool apply_numa_policy(void* addr, size_t len, int explicit_node, bool is_create) {
#if defined(__linux__)
        if (!addr || len == 0) return true;
        int mode = -1;
        unsigned long nodemask = 0UL;
        int target_node = -1;
        bool interleave = false;
        if (explicit_node >= 0 && explicit_node < 64) {
            mode = MPOL_BIND;
            nodemask = (1UL << (unsigned)explicit_node);
            target_node = explicit_node;
        } else if (const char* nv = std::getenv("STRATA_NC_SHARED_ARENA_NUMA")) {
            if (nv[0] != '\0') {
                int nd = std::atoi(nv);
                if (nd >= 0 && nd < 64) {
                    mode = MPOL_BIND;
                    nodemask = (1UL << (unsigned)nd);
                    target_node = nd;
                }
            }
        } else if (const char* iv = std::getenv("STRATA_NC_SHARED_ARENA_INTERLEAVE")) {
            if (std::atoi(iv) != 0) {
                mode = MPOL_INTERLEAVE;
                for (int n = 0; n < 64; ++n) {
                    char p[64];
                    std::snprintf(p, sizeof(p), "/sys/devices/system/node/node%d", n);
                    if (::access(p, F_OK) == 0) nodemask |= (1UL << (unsigned)n);
                }
                if (nodemask == 0) nodemask = 1UL;
                interleave = true;
            }
        }
        if (mode < 0) return true;
        if (!is_create) {
            bound_numa_node_ = target_node;
            interleaved_ = interleave;
            return true;
        }
        const unsigned flags = MPOL_MF_MOVE;
        long rc = ::syscall(SYS_mbind, addr, len, mode, &nodemask, 64UL, flags);
        if (rc != 0) {
            std::fprintf(stderr,
                "[nc-shm] WARNING: mbind(mode=%d, mask=0x%lx, %.2f GiB) failed: %s\n",
                mode, nodemask, (double)len / (1024.0 * 1024.0 * 1024.0), std::strerror(errno));
            return false;
        }
        bound_numa_node_ = target_node;
        interleaved_ = interleave;
        if (interleave) {
            std::fprintf(stderr, "[nc-shm] mbind(MPOL_INTERLEAVE mask=0x%lx, %.2f GiB) OK\n",
                         nodemask, (double)len / (1024.0 * 1024.0 * 1024.0));
        } else {
            std::fprintf(stderr, "[nc-shm] mbind(MPOL_BIND node=%d, %.2f GiB) OK\n",
                         target_node, (double)len / (1024.0 * 1024.0 * 1024.0));
        }
        return true;
#else
        (void)addr; (void)len; (void)explicit_node; (void)is_create;
        return true;
#endif
    }

    const NcSharedLayerDesc* layer_desc(size_t li) const noexcept {
        return li < layers_.size() ? &layers_[li] : nullptr;
    }
    const uint8_t* layer_arena_ro(size_t li) const noexcept {
        return (map_ && li < layers_.size()) ? (static_cast<const uint8_t*>(map_) + layers_[li].arena_off) : nullptr;
    }
    const uint8_t* layer_w2_col_ro(size_t li) const noexcept {
        return (map_ && li < layers_.size() && layers_[li].w2_col_bytes > 0)
            ? (static_cast<const uint8_t*>(map_) + layers_[li].w2_col_off) : nullptr;
    }
    uint8_t* layer_arena_rw(size_t li) noexcept {
        return (rw_map_ && li < layers_.size()) ? (static_cast<uint8_t*>(rw_map_) + layers_[li].arena_off) : nullptr;
    }
    uint8_t* layer_w2_col_rw(size_t li) noexcept {
        return (rw_map_ && li < layers_.size() && layers_[li].w2_col_bytes > 0)
            ? (static_cast<uint8_t*>(rw_map_) + layers_[li].w2_col_off) : nullptr;
    }
    uint8_t* layer_arena_ptr(size_t li) noexcept {
        return rw_map_ ? layer_arena_rw(li) : const_cast<uint8_t*>(layer_arena_ro(li));
    }
    uint8_t* layer_w2_col_ptr(size_t li) noexcept {
        return rw_map_ ? layer_w2_col_rw(li) : const_cast<uint8_t*>(layer_w2_col_ro(li));
    }

#ifndef _WIN32
    static bool stat_segment(const std::string& raw_name, NcSharedArenaHeader& hdr_out,
                             size_t& file_bytes, std::string& err) {
        std::memset(&hdr_out, 0, sizeof(hdr_out));
        file_bytes = 0;
        const std::string clean = nc_shm_sanitize_name(raw_name);
        if (clean.empty()) { err = "empty segment name"; return false; }
        const std::string sname = "/" + clean;
        int efd = ::shm_open(sname.c_str(), O_RDONLY, 0600);
        if (efd < 0) { err = "shm_open(" + sname + ") failed: " + std::strerror(errno); return false; }
        struct stat st{};
        if (::fstat(efd, &st) != 0 || (size_t)st.st_size < sizeof(NcSharedArenaHeader)) {
            ::close(efd);
            err = "stat(" + sname + ") failed or truncated";
            return false;
        }
        file_bytes = (size_t)st.st_size;
        void* p = ::mmap(nullptr, sizeof(NcSharedArenaHeader), PROT_READ, MAP_SHARED, efd, 0);
        ::close(efd);
        if (p == MAP_FAILED) { err = "mmap(" + sname + ") failed: " + std::strerror(errno); return false; }
        std::memcpy(&hdr_out, p, sizeof(hdr_out));
        ::munmap(p, sizeof(NcSharedArenaHeader));
        return true;
    }

    bool open_or_create(const std::string& raw_name,
                        uint64_t fingerprint,
                        uint32_t num_experts,
                        uint32_t latent_dim,
                        uint32_t hidden_dim,
                        bool want_w2_col,
                        const std::vector<NcSharedLayerDesc>& layout_in,
                        bool& out_need_populate,
                        std::string& err,
                        bool want_compact = false,
                        int explicit_numa_node = -1) {
        close();
        out_need_populate = false;
        const std::string clean = nc_shm_sanitize_name(raw_name);
        if (clean.empty()) { err = "STRATA_NC_SHARED_ARENA name is empty"; return false; }
        shm_name_ = "/" + clean;
        lock_path_ = "/dev/shm/." + clean + ".lock";

        constexpr uint64_t kAlign = 2ULL * 1024ULL * 1024ULL;
        const uint64_t hdr_bytes = nc_shm_align_up(
            sizeof(NcSharedArenaHeader) + layout_in.size() * sizeof(NcSharedLayerDesc), kAlign);
        uint64_t cur = hdr_bytes;
        layers_ = layout_in;
        for (auto& ld : layers_) {
            ld.arena_off = cur;
            cur = nc_shm_align_up(cur + ld.arena_bytes, kAlign);
            if (want_w2_col && ld.w2_col_bytes > 0) {
                ld.w2_col_off = cur;
                cur = nc_shm_align_up(cur + ld.w2_col_bytes, kAlign);
            } else {
                ld.w2_col_off = 0;
                ld.w2_col_bytes = 0;
                ld.w2_col_p_bytes = 0;
                ld.w2_col_s_bytes = 0;
                ld.w2_col_stride = 0;
            }
        }
        total_bytes_ = (size_t)cur;
        fingerprint_ = fingerprint;
        num_experts_ = num_experts;
        latent_dim_ = latent_dim;
        hidden_dim_ = hidden_dim;
        if (want_compact && !want_w2_col) {
            err = "STRATA_NC_SHARED_ARENA_COMPACT=1 requires sparse W2 (want_w2_col=true)";
            return false;
        }
        has_w2_col_ = want_w2_col;
        compact_ = want_compact;

        lock_fd_ = ::open(lock_path_.c_str(), O_CREAT | O_RDWR, 0600);
        if (lock_fd_ < 0) {
            err = "shared arena lock open failed (" + lock_path_ + "): " + std::strerror(errno);
            return false;
        }
        if (::flock(lock_fd_, LOCK_EX) != 0) {
            err = "shared arena flock failed: " + std::string(std::strerror(errno));
            close();
            return false;
        }

        int efd = ::shm_open(shm_name_.c_str(), O_RDONLY, 0600);
        if (efd >= 0) {
            struct stat st{};
            if (::fstat(efd, &st) == 0 && (size_t)st.st_size >= sizeof(NcSharedArenaHeader)) {
                void* p = ::mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, efd, 0);
                if (p != MAP_FAILED) {
                    const auto* h = static_cast<const NcSharedArenaHeader*>(p);
                    const bool magic_ok = (std::memcmp(h->magic, "NCAR1\0\0\0", 8) == 0) && h->version == 1;
                    const bool ready_ok = magic_ok && (__atomic_load_n(&h->ready, __ATOMIC_ACQUIRE) == 1ULL);
                    if (ready_ok) {
                        const bool fp_ok = (h->model_fingerprint == fingerprint &&
                                            h->num_layers == (uint32_t)layers_.size() &&
                                            h->num_experts == num_experts &&
                                            h->latent_dim == latent_dim &&
                                            h->hidden_dim == hidden_dim);
                        if (!fp_ok) {
                            ::munmap(p, (size_t)st.st_size);
                            ::close(efd);
                            err = "shared arena " + shm_name_ + " exists with different model fingerprint/geometry";
                            close();
                            return false;
                        }
                        if (want_w2_col && h->has_w2_col == 0) {
                            ::munmap(p, (size_t)st.st_size);
                            ::close(efd);
                            err = "shared arena " + shm_name_ + " exists without w2_col";
                            close();
                            return false;
                        }
                        const bool existing_compact = ((h->flags & NC_SHM_FLAG_COMPACT) != 0);
                        if (existing_compact != want_compact) {
                            ::munmap(p, (size_t)st.st_size);
                            ::close(efd);
                            err = "shared arena " + shm_name_ + " layout mismatch (existing compact=" +
                                  std::to_string(existing_compact ? 1 : 0) + ", requested=" +
                                  std::to_string(want_compact ? 1 : 0) + ")";
                            close();
                            return false;
                        }
                        if ((size_t)st.st_size != (size_t)h->total_bytes) {
                            ::munmap(p, (size_t)st.st_size);
                            ::close(efd);
                            err = "shared arena " + shm_name_ + " size mismatch";
                            close();
                            return false;
                        }
                        const auto* descs = reinterpret_cast<const NcSharedLayerDesc*>(
                            static_cast<const uint8_t*>(p) + sizeof(NcSharedArenaHeader));
                        layers_.assign(descs, descs + h->num_layers);
                        total_bytes_ = (size_t)h->total_bytes;
                        has_w2_col_ = (h->has_w2_col != 0);
                        compact_ = existing_compact;
#if defined(MADV_HUGEPAGE)
                        (void)::madvise(p, total_bytes_, MADV_HUGEPAGE);
#endif
                        (void)apply_numa_policy(p, total_bytes_, explicit_numa_node, false);
                        map_ = p;
                        fd_ = efd;
                        ::flock(lock_fd_, LOCK_UN);
                        ::close(lock_fd_);
                        lock_fd_ = -1;
                        return true;
                    }
                    ::munmap(p, (size_t)st.st_size);
                }
            }
            ::close(efd);
            ::shm_unlink(shm_name_.c_str());
        }

        fd_ = ::shm_open(shm_name_.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd_ < 0) {
            err = "shm_open(" + shm_name_ + ") failed: " + std::strerror(errno);
            close();
            return false;
        }
        if (::ftruncate(fd_, (off_t)total_bytes_) != 0) {
            err = "ftruncate(" + shm_name_ + ", " + std::to_string(total_bytes_) + " B) failed: " + std::strerror(errno);
            ::shm_unlink(shm_name_.c_str());
            close();
            return false;
        }
        void* wp = ::mmap(nullptr, total_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (wp == MAP_FAILED) {
            err = "mmap RW(" + shm_name_ + ") failed: " + std::strerror(errno);
            ::shm_unlink(shm_name_.c_str());
            close();
            return false;
        }
        (void)check_thp_and_space(total_bytes_, shm_name_, true);
#if defined(MADV_HUGEPAGE)
        (void)::madvise(wp, total_bytes_, MADV_HUGEPAGE);
#endif
        (void)apply_numa_policy(wp, total_bytes_, explicit_numa_node, true);
        if (bound_numa_node_ >= 0) {
            nc_shm_touch_2m_on_node(wp, total_bytes_, bound_numa_node_);
        }
        auto* h = static_cast<NcSharedArenaHeader*>(wp);
        std::memset(h, 0, sizeof(*h));
        std::memcpy(h->magic, "NCAR1\0\0\0", 8);
        h->version = 1;
        h->num_layers = (uint32_t)layers_.size();
        h->num_experts = num_experts;
        h->latent_dim = latent_dim;
        h->hidden_dim = hidden_dim;
        h->has_w2_col = want_w2_col ? 1u : 0u;
        h->flags = want_compact ? NC_SHM_FLAG_COMPACT : 0u;
        h->section_kind = NC_SHM_SEC_MOE_COMPACT;
        h->model_fingerprint = fingerprint;
        h->total_bytes = total_bytes_;
        h->ready = 0;
        std::memcpy(static_cast<uint8_t*>(wp) + sizeof(NcSharedArenaHeader),
                    layers_.data(), layers_.size() * sizeof(NcSharedLayerDesc));
        rw_map_ = wp;
        created_ = true;
        out_need_populate = true;
        return true;
    }

    bool finalize_and_protect_ro(std::string& err) {
        if (!rw_map_) { err = "shared arena finalize called without RW mapping"; return false; }
        auto* h = static_cast<NcSharedArenaHeader*>(rw_map_);
        std::atomic_thread_fence(std::memory_order_release);
        __atomic_store_n(&h->ready, 1ULL, __ATOMIC_RELEASE);
        ::munmap(rw_map_, total_bytes_);
        rw_map_ = nullptr;

        void* rp = ::mmap(nullptr, total_bytes_, PROT_READ, MAP_SHARED, fd_, 0);
        if (rp == MAP_FAILED) {
            err = "mmap RO(" + shm_name_ + ") failed: " + std::strerror(errno);
            close();
            return false;
        }
#if defined(MADV_HUGEPAGE)
        (void)::madvise(rp, total_bytes_, MADV_HUGEPAGE);
#endif
        map_ = rp;
        if (lock_fd_ >= 0) {
            ::flock(lock_fd_, LOCK_UN);
            ::close(lock_fd_);
            lock_fd_ = -1;
        }
        return true;
    }

    void abort_create() {
        if (created_ && rw_map_) ::shm_unlink(shm_name_.c_str());
        close();
    }

    void close() {
        if (rw_map_) { ::munmap(rw_map_, total_bytes_); rw_map_ = nullptr; }
        if (map_)    { ::munmap(map_, total_bytes_);    map_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        if (lock_fd_ >= 0) { ::flock(lock_fd_, LOCK_UN); ::close(lock_fd_); lock_fd_ = -1; }
        created_ = false;
    }

    static void unlink_by_name(const std::string& raw_name) {
        const std::string clean = nc_shm_sanitize_name(raw_name);
        if (!clean.empty()) {
            ::shm_unlink(("/" + clean).c_str());
            ::unlink(("/dev/shm/." + clean + ".lock").c_str());
        }
    }
#else
    static bool stat_segment(const std::string&, NcSharedArenaHeader&, size_t&, std::string& err) {
        err = "POSIX-only"; return false;
    }
    bool open_or_create(const std::string&, uint64_t, uint32_t, uint32_t, uint32_t, bool,
                        const std::vector<NcSharedLayerDesc>&, bool&, std::string& err, bool = false, int = -1) {
        err = "STRATA_NC_SHARED_ARENA is POSIX-only"; return false;
    }
    bool finalize_and_protect_ro(std::string& err) { err = "POSIX-only"; return false; }
    void abort_create() {}
    void close() {}
    static void unlink_by_name(const std::string&) {}
#endif

private:
    std::string shm_name_;
    std::string lock_path_;
    std::vector<NcSharedLayerDesc> layers_;
    void* map_ = nullptr;
    void* rw_map_ = nullptr;
    size_t total_bytes_ = 0;
    uint64_t fingerprint_ = 0;
    uint32_t num_experts_ = 0;
    uint32_t latent_dim_ = 0;
    uint32_t hidden_dim_ = 0;
    bool has_w2_col_ = false;
    bool compact_ = false;
    int  bound_numa_node_ = -1;
    bool interleaved_ = false;
    bool created_ = false;
    int fd_ = -1;
    int lock_fd_ = -1;
};


// ============================================================================
// NCAR2 Pre-Packed Dense Segment (/nc-dense, ~5.87 GiB, MPOL_BIND Node 0)
// Caches pre-quantized trunk linears (F16/Q8_P/Q6_P/Q4_P), norms, routers,
// token_embd.weight, output.weight, draft_output_q4p, MTP & EAGLE-3 dense.
// ============================================================================
class NcDenseArena {
public:
    static constexpr uint32_t kMaxEntries = 4096u;
    static constexpr uint64_t kAlign2M    = 2ULL * 1024ULL * 1024ULL;
    static constexpr uint32_t kFlagBf16Ptr = 1u;
    static constexpr uint32_t kFlagIsCol   = 2u;

    NcDenseArena() = default;
    ~NcDenseArena() { close(); }
    NcDenseArena(const NcDenseArena&) = delete;
    NcDenseArena& operator=(const NcDenseArena&) = delete;

    bool active() const noexcept { return map_ != nullptr || rw_map_ != nullptr; }
    bool is_ro() const noexcept { return map_ != nullptr; }
    bool is_creator() const noexcept { return created_; }
    bool need_populate() const noexcept { return rw_map_ != nullptr; }
    const std::string& shm_name() const noexcept { return shm_name_; }
    size_t total_bytes() const noexcept { return total_bytes_; }
    uint32_t num_entries() const noexcept { return n_entries_; }
    int bound_numa_node() const noexcept { return bound_numa_node_; }
    const void* ro_base() const noexcept { return map_; }
    void* ro_base_mut() noexcept { return map_; }

    static uint64_t make_key(const char* tag, const std::string& name, uint64_t a = 0, uint64_t b = 0) {
        uint64_t h = 14695981039346656037ULL;
        h = nc_shm_fnv1a(h, tag, std::strlen(tag));
        h = nc_shm_fnv1a(h, ":", 1);
        h = nc_shm_fnv1a(h, name.data(), name.size());
        h = nc_shm_fnv1a(h, &a, sizeof(a));
        h = nc_shm_fnv1a(h, &b, sizeof(b));
        return h;
    }

    const NcDenseEntry* find(uint64_t key) const noexcept {
        if (!map_) return nullptr;
        auto it = index_.find(key);
        return (it != index_.end()) ? it->second : nullptr;
    }

    const uint8_t* blob_ro(const NcDenseEntry* e) const noexcept {
        return (map_ && e && e->off_data + e->bytes_data <= total_bytes_)
            ? (static_cast<const uint8_t*>(map_) + e->off_data) : nullptr;
    }

    bool append_blob(uint64_t key, uint32_t qtype, uint32_t flags, uint32_t N, uint32_t K,
                     const void* data, size_t nbytes) {
        if (!rw_map_ || !data || nbytes == 0) return false;
        if (n_entries_ >= kMaxEntries) return false;
        const uint64_t align = (nbytes >= (64ULL << 20)) ? kAlign2M : 64ULL;
        const uint64_t off = nc_shm_align_up(write_cur_, align);
        if (off + nbytes > cap_bytes_) return false;
        std::memcpy(static_cast<uint8_t*>(rw_map_) + off, data, nbytes);
        auto* dir = reinterpret_cast<NcDenseEntry*>(static_cast<uint8_t*>(rw_map_) + sizeof(NcSharedArenaHeader));
        NcDenseEntry& e = dir[n_entries_++];
        e = NcDenseEntry{};
        e.name_hash64 = key;
        e.qtype = qtype;
        e.flags = flags;
        e.N = N;
        e.K = K;
        e.off_data = off;
        e.bytes_data = nbytes;
        write_cur_ = off + nbytes;
        return true;
    }

#ifndef _WIN32
    bool open_or_create(const std::string& raw_name,
                        uint64_t fingerprint,
                        size_t cap_bytes,
                        bool& out_need_populate,
                        std::string& err,
                        int explicit_numa_node = 0,
                        bool allow_rebuild = true) {
        close();
        out_need_populate = false;
        const std::string clean = nc_shm_sanitize_name(raw_name);
        if (clean.empty()) { err = "STRATA_NC_SHARED_DENSE name is empty"; return false; }
        shm_name_ = "/" + clean;
        lock_path_ = "/dev/shm/." + clean + ".lock";
        cap_bytes_ = (size_t)nc_shm_align_up(std::max<size_t>(cap_bytes, 4ULL << 20), kAlign2M);

        lock_fd_ = ::open(lock_path_.c_str(), O_CREAT | O_RDWR, 0600);
        if (lock_fd_ < 0) {
            err = "dense arena lock open failed (" + lock_path_ + "): " + std::strerror(errno);
            return false;
        }
        if (::flock(lock_fd_, LOCK_EX) != 0) {
            err = "dense arena flock failed: " + std::string(std::strerror(errno));
            close();
            return false;
        }

        int efd = ::shm_open(shm_name_.c_str(), O_RDONLY, 0600);
        if (efd >= 0) {
            struct stat st{};
            if (::fstat(efd, &st) == 0 && (size_t)st.st_size >= sizeof(NcSharedArenaHeader)) {
                void* p = ::mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, efd, 0);
                if (p != MAP_FAILED) {
                    const auto* h = static_cast<const NcSharedArenaHeader*>(p);
                    const bool magic_ok = (std::memcmp(h->magic, "NCAR2\0\0\0", 8) == 0) &&
                                          h->version == 2u &&
                                          h->section_kind == NC_SHM_SEC_DENSE_PACK;
                    const bool ready_ok = magic_ok && (__atomic_load_n(&h->ready, __ATOMIC_ACQUIRE) == 1ULL);
                    if (ready_ok) {
                        if (h->model_fingerprint == fingerprint &&
                            (size_t)st.st_size == (size_t)h->total_bytes &&
                            h->num_layers <= kMaxEntries) {
#if defined(MADV_HUGEPAGE)
                            (void)::madvise(p, (size_t)st.st_size, MADV_HUGEPAGE);
#endif
                            map_ = p;
                            fd_ = efd;
                            total_bytes_ = (size_t)h->total_bytes;
                            n_entries_ = h->num_layers;
                            bound_numa_node_ = explicit_numa_node;
                            build_index_();
                            ::flock(lock_fd_, LOCK_UN);
                            ::close(lock_fd_);
                            lock_fd_ = -1;
                            return true;
                        }
                        ::munmap(p, (size_t)st.st_size);
                        ::close(efd);
                        if (!allow_rebuild) {
                            err = "dense arena " + shm_name_ + " fingerprint/flag mismatch";
                            close();
                            return false;
                        }
                        std::fprintf(stderr, "[nc-dense] Fingerprint mismatch on %s — rebuilding NCAR2 segment\n",
                                     shm_name_.c_str());
                        ::shm_unlink(shm_name_.c_str());
                        efd = -1;
                    } else {
                        ::munmap(p, (size_t)st.st_size);
                    }
                }
            }
            if (efd >= 0) {
                ::close(efd);
                ::shm_unlink(shm_name_.c_str());
            }
        }

        fd_ = ::shm_open(shm_name_.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd_ < 0) {
            err = "shm_open(" + shm_name_ + ") failed: " + std::strerror(errno);
            close();
            return false;
        }
        if (::ftruncate(fd_, (off_t)cap_bytes_) != 0) {
            err = "ftruncate(" + shm_name_ + ", " + std::to_string(cap_bytes_) + " B) failed: " + std::strerror(errno);
            ::shm_unlink(shm_name_.c_str());
            close();
            return false;
        }
        void* wp = ::mmap(nullptr, cap_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (wp == MAP_FAILED) {
            err = "mmap RW(" + shm_name_ + ") failed: " + std::strerror(errno);
            ::shm_unlink(shm_name_.c_str());
            close();
            return false;
        }
        (void)NcSharedArena::check_thp_and_space(6ULL << 30, shm_name_, false);
#if defined(MADV_HUGEPAGE)
        (void)::madvise(wp, cap_bytes_, MADV_HUGEPAGE);
#endif
#if defined(__linux__)
        if (explicit_numa_node >= 0 && explicit_numa_node < 64) {
            unsigned long nodemask = (1UL << (unsigned)explicit_numa_node);
            long rc = ::syscall(SYS_mbind, wp, cap_bytes_, MPOL_BIND, &nodemask, 64UL, MPOL_MF_MOVE);
            if (rc == 0) {
                bound_numa_node_ = explicit_numa_node;
                nc_shm_touch_2m_on_node(wp, cap_bytes_, bound_numa_node_);
            }
        }
#endif
        auto* h = static_cast<NcSharedArenaHeader*>(wp);
        std::memset(h, 0, sizeof(*h));
        std::memcpy(h->magic, "NCAR2\0\0\0", 8);
        h->version = 2u;
        h->section_kind = NC_SHM_SEC_DENSE_PACK;
        h->model_fingerprint = fingerprint;
        h->ready = 0;
        rw_map_ = wp;
        write_cur_ = kAlign2M; // directory fits in [sizeof(hdr) .. 2 MiB)
        n_entries_ = 0;
        total_bytes_ = cap_bytes_;
        created_ = true;
        out_need_populate = true;
        return true;
    }

    bool finalize_and_protect_ro(std::string& err) {
        if (!rw_map_) { err = "dense arena finalize called without RW mapping"; return false; }
        const size_t final_bytes = (size_t)nc_shm_align_up(write_cur_, kAlign2M);
        auto* h = static_cast<NcSharedArenaHeader*>(rw_map_);
        h->num_layers = n_entries_;
        h->total_bytes = final_bytes;
        std::atomic_thread_fence(std::memory_order_release);
        __atomic_store_n(&h->ready, 1ULL, __ATOMIC_RELEASE);
        ::munmap(rw_map_, cap_bytes_);
        rw_map_ = nullptr;
        if (::ftruncate(fd_, (off_t)final_bytes) != 0) {
            err = "ftruncate shrink(" + shm_name_ + ") failed: " + std::strerror(errno);
            close();
            return false;
        }
        void* rp = ::mmap(nullptr, final_bytes, PROT_READ, MAP_SHARED, fd_, 0);
        if (rp == MAP_FAILED) {
            err = "mmap RO(" + shm_name_ + ") failed: " + std::strerror(errno);
            close();
            return false;
        }
#if defined(MADV_HUGEPAGE)
        (void)::madvise(rp, final_bytes, MADV_HUGEPAGE);
#endif
        map_ = rp;
        total_bytes_ = final_bytes;
        build_index_();
        if (lock_fd_ >= 0) {
            ::flock(lock_fd_, LOCK_UN);
            ::close(lock_fd_);
            lock_fd_ = -1;
        }
        return true;
    }

    void abort_create() {
        if (created_ && rw_map_) ::shm_unlink(shm_name_.c_str());
        close();
    }

    void close() {
        index_.clear();
        if (rw_map_) { ::munmap(rw_map_, cap_bytes_); rw_map_ = nullptr; }
        if (map_)    { ::munmap(map_, total_bytes_);  map_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        if (lock_fd_ >= 0) { ::flock(lock_fd_, LOCK_UN); ::close(lock_fd_); lock_fd_ = -1; }
        created_ = false;
        n_entries_ = 0;
        write_cur_ = 0;
    }
#else
    bool open_or_create(const std::string&, uint64_t, size_t, bool&, std::string& err, int = 0, bool = true) {
        err = "POSIX-only"; return false;
    }
    bool finalize_and_protect_ro(std::string& err) { err = "POSIX-only"; return false; }
    void abort_create() {}
    void close() {}
#endif

private:
    void build_index_() {
        index_.clear();
        if (!map_) return;
        const auto* dir = reinterpret_cast<const NcDenseEntry*>(
            static_cast<const uint8_t*>(map_) + sizeof(NcSharedArenaHeader));
        index_.reserve(n_entries_ * 2u + 16u);
        for (uint32_t i = 0; i < n_entries_; ++i) {
            index_[dir[i].name_hash64] = &dir[i];
        }
    }

    std::string shm_name_;
    std::string lock_path_;
    void* map_ = nullptr;
    void* rw_map_ = nullptr;
    size_t cap_bytes_ = 0;
    size_t total_bytes_ = 0;
    uint64_t write_cur_ = 0;
    uint32_t n_entries_ = 0;
    int bound_numa_node_ = -1;
    bool created_ = false;
    int fd_ = -1;
    int lock_fd_ = -1;
    std::unordered_map<uint64_t, const NcDenseEntry*> index_;
};

}  // namespace strata::nemochonk
