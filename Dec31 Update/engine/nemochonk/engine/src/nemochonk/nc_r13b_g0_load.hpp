// r13b_g0_load.hpp - Adaptive THP-free-aware NUMA arena allocator & touch helper
// Prevents synchronous direct compaction stalls (compact_stall/compact_fail=91.6%)
// during G0 NUMA_REPLICA=1 reload when Node 0/1 order>=9 buddy blocks are scarce.
//
// Strictly read-only prep header (zero CUDA dependency; pure POSIX C++17/20).
// Env knobs (all default OFF / conservative for safe A/B):
//   STRATA_NC_G0_FAST_LOAD=0|1      (master switch; 0 preserves existing behavior)
//   STRATA_NC_THP_MIN_FREE_MIB=4096 (safety headroom of order>=9 contiguous RAM/node)
//   STRATA_NC_ALLOC_TOUCH_THREADS=8 (per-arena local fault threads; clamped to node CPUs)
//   STRATA_NC_MBIND_STRICT=0|1      (1 passes MPOL_MF_MOVE to mbind)
//   STRATA_NC_RAW_BUF_NOHUGEPAGE=1  (when FAST_LOAD=1, always MADV_NOHUGEPAGE raw_up/raw_dn)
#pragma once

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/mempolicy.h>
#endif
#endif

namespace strata::nemochonk::r13b {

struct FastLoadConfig {
    bool enabled = false;
    bool mbind_strict = false;
    bool raw_buf_nohugepage = true;
    uint64_t thp_min_free_bytes = 4096ULL << 20;
    size_t touch_threads = 8u;
};

static inline FastLoadConfig config_from_env() noexcept {
    FastLoadConfig c;
    if (const char* v = std::getenv("STRATA_NC_G0_FAST_LOAD")) {
        c.enabled = (std::atoi(v) != 0);
    }
    if (const char* v = std::getenv("STRATA_NC_MBIND_STRICT")) {
        c.mbind_strict = (std::atoi(v) != 0);
    }
    if (const char* v = std::getenv("STRATA_NC_RAW_BUF_NOHUGEPAGE")) {
        c.raw_buf_nohugepage = (std::atoi(v) != 0);
    }
    if (const char* v = std::getenv("STRATA_NC_THP_MIN_FREE_MIB")) {
        const long long mb = std::atoll(v);
        if (mb >= 0) c.thp_min_free_bytes = (uint64_t)mb << 20;
    }
    if (const char* v = std::getenv("STRATA_NC_ALLOC_TOUCH_THREADS")) {
        const int t = std::atoi(v);
        if (t >= 1 && t <= 28) c.touch_threads = (size_t)t;
    }
    return c;
}

// Parse /proc/buddyinfo text and return sum of contiguous free bytes in order >= min_order
// for `node` across Normal/DMA32 zones (order 9 = 2 MiB on 4 KiB base-page x86_64).
static inline uint64_t parse_buddyinfo_bytes(const std::string& text, int node, int min_order = 9) noexcept {
    uint64_t total_pages = 0;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        // Format: "Node 1, zone   Normal  17277 36173 ..."
        std::istringstream ls(line);
        std::string tok_node, tok_id, tok_zone, zone_name;
        if (!(ls >> tok_node >> tok_id >> tok_zone >> zone_name)) continue;
        if (tok_node != "Node" || tok_zone != "zone") continue;
        const int n = std::atoi(tok_id.c_str());
        if (n != node) continue;
        if (zone_name == "DMA") continue; // Skip low 16 MiB DMA zone
        int order = 0;
        uint64_t count = 0;
        while (ls >> count) {
            if (order >= min_order && order < 30) {
                total_pages += count << (unsigned)order;
            }
            ++order;
        }
    }
    return total_pages << 12; // 4 KiB base pages -> bytes
}

static inline uint64_t node_contiguous_2m_bytes(int node) noexcept {
#if defined(__linux__)
    std::ifstream ifs("/proc/buddyinfo");
    if (!ifs) return 0;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_buddyinfo_bytes(oss.str(), node, 9);
#else
    (void)node;
    return 0;
#endif
}

struct AllocDecision {
    bool use_thp = false;
    uint64_t avail_2m_bytes = 0;
    size_t touch_stride = 4096u;
};

static inline AllocDecision decide_thp(size_t nbytes, int node, const FastLoadConfig& cfg) noexcept {
    AllocDecision d;
    d.avail_2m_bytes = node_contiguous_2m_bytes(node);
    const uint64_t need = (uint64_t)nbytes + cfg.thp_min_free_bytes;
    d.use_thp = (d.avail_2m_bytes >= need);
    d.touch_stride = d.use_thp ? (2u << 20) : 4096u;
    return d;
}

static inline void advise_nohugepage(void* ptr, size_t nbytes) noexcept {
#if defined(__linux__) && defined(MADV_NOHUGEPAGE)
    if (!ptr || nbytes == 0) return;
    const uintptr_t a = reinterpret_cast<uintptr_t>(ptr) & ~uintptr_t(4095u);
    const uintptr_t end = (reinterpret_cast<uintptr_t>(ptr) + nbytes + 4095u) & ~uintptr_t(4095u);
    if (end > a) (void)::madvise(reinterpret_cast<void*>(a), end - a, MADV_NOHUGEPAGE);
#else
    (void)ptr; (void)nbytes;
#endif
}

struct MmapStats {
    uint64_t thp_arenas = 0;
    uint64_t nohuge_arenas = 0;
    double alloc_ms = 0.0;
};

// Drop-in replacement for nc_mmap_on_node() when STRATA_NC_G0_FAST_LOAD=1.
// Uses actual node CPU list (fixing hardcoded cpu+t assumption) and avoids
// synchronous direct compaction by falling back to MADV_NOHUGEPAGE + 4 KiB
// local pre-touch whenever order>=9 contiguous free bytes drop below threshold.
static inline uint8_t* mmap_on_node_fast(size_t nbytes, int node,
                                         const std::vector<int>& node_cpus,
                                         const FastLoadConfig& cfg,
                                         MmapStats* stats = nullptr,
                                         bool* out_used_thp = nullptr) {
#if defined(__linux__)
    if (nbytes == 0) return nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    void* p = ::mmap(nullptr, nbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;

    unsigned long nodemask = 1UL << (unsigned)node;
    const unsigned long mb_flags = cfg.mbind_strict ? (unsigned long)MPOL_MF_MOVE : 0UL;
    long mbr = ::syscall(SYS_mbind, p, nbytes, MPOL_BIND, &nodemask, 64UL, mb_flags);
    if (mbr != 0) {
        static bool warned_mb = false;
        if (!warned_mb) {
            std::fprintf(stderr, "[nc_engine] WARN: mbind(node=%d, %zu MB, strict=%d) failed (errno=%d)\n",
                         node, nbytes >> 20, cfg.mbind_strict ? 1 : 0, errno);
            warned_mb = true;
        }
    }

    const AllocDecision dec = decide_thp(nbytes, node, cfg);
    if (out_used_thp) *out_used_thp = dec.use_thp;
#if defined(MADV_HUGEPAGE) && defined(MADV_NOHUGEPAGE)
    (void)::madvise(p, nbytes, dec.use_thp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
#endif
    if (stats) {
        if (dec.use_thp) stats->thp_arenas++;
        else stats->nohuge_arenas++;
    }

    uint8_t* base = static_cast<uint8_t*>(p);
    const size_t stride = dec.touch_stride;
    const size_t max_thr = node_cpus.empty() ? 1u : node_cpus.size();
    const size_t want_thr = (nbytes >= (64u << 20)) ? std::min(cfg.touch_threads, max_thr) : 1u;
    const size_t align_mask = stride - 1u;
    const size_t chunk = (((nbytes + want_thr - 1u) / want_thr) + align_mask) & ~align_mask;

    std::vector<std::thread> ths;
    ths.reserve(want_thr);
    for (size_t t = 0; t < want_thr; ++t) {
        const size_t off = t * chunk;
        if (off >= nbytes) break;
        const size_t len = std::min(chunk, nbytes - off);
        const int pin_cpu = node_cpus.empty() ? -1 : node_cpus[t % node_cpus.size()];
        ths.emplace_back([base, off, len, pin_cpu, stride]() {
            if (pin_cpu >= 0) {
                cpu_set_t set;
                CPU_ZERO(&set);
                CPU_SET(pin_cpu, &set);
                (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
            }
            // Write 1 byte per page (2 MiB if THP, 4 KiB if NOHUGEPAGE) so EVERY page is
            // faulted locally on `node` before repack/cudaHostRegister (zero spill, zero stall).
            for (size_t i = off; i < off + len; i += stride) {
                base[i] = 0;
            }
            if (len > 0) base[off + len - 1u] = 0;
        });
    }
    for (auto& th : ths) th.join();
    if (stats) {
        const auto t1 = std::chrono::steady_clock::now();
        stats->alloc_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return base;
#else
    (void)nbytes; (void)node; (void)node_cpus; (void)cfg; (void)stats; (void)out_used_thp;
    return nullptr;
#endif
}

}  // namespace strata::nemochonk::r13b
