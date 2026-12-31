// nc_http_cache.hpp - HTTP cache-bust, ingress, and NCB2 img-cache helpers (Item C2a, KL=0).
// Compile-checked prep header for integration into nc_http_server.hpp.
// Env vars:
//   STRATA_NC_TOOLS_SORT=1         (sort tools[] stably by function.name)
//   STRATA_NC_CACHE_TRACE=1        (log pcache=%d/%d (%.1f%%) + diverge=@%d sec=... on misses)
//   STRATA_NC_HTTP_MAX_BODY_MIB=128 (clean HTTP 413 JSON response + O(N) chunked terminator scan)
//   STRATA_NC_IMG_CACHE_RAM_MIB=256 (128-bit (h1,h2,size,mmproj_fp) O(1) RAM LRU)
//   STRATA_NC_IMG_CACHE_GB=4        (NCB2 disk LRU cap + utimensat touch on hit)
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::nemochonk::http_cache {

// ---------------------------------------------------------------------------
// Env helpers
// ---------------------------------------------------------------------------
inline bool tools_sort_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_TOOLS_SORT");
        return v ? (std::atoi(v) != 0) : false;
    }();
    return on;
}

inline bool cache_trace_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_CACHE_TRACE");
        return v ? (std::atoi(v) != 0) : false;
    }();
    return on;
}

inline size_t max_body_bytes() noexcept {
    static const size_t bytes = [] {
        const char* v = std::getenv("STRATA_NC_HTTP_MAX_BODY_MIB");
        long mib = v ? std::strtol(v, nullptr, 10) : 128L;
        if (mib < 1L)    mib = 1L;
        if (mib > 1024L) mib = 1024L;
        return static_cast<size_t>(mib) * 1024ULL * 1024ULL;
    }();
    return bytes;
}

inline size_t img_cache_ram_bytes() noexcept {
    static const size_t bytes = [] {
        const char* v = std::getenv("STRATA_NC_IMG_CACHE_RAM_MIB");
        long mib = v ? std::strtol(v, nullptr, 10) : 256L;
        if (mib < 0L)    mib = 0L;
        if (mib > 4096L) mib = 4096L;
        return static_cast<size_t>(mib) * 1024ULL * 1024ULL;
    }();
    return bytes;
}

inline uint64_t img_cache_disk_bytes() noexcept {
    static const uint64_t bytes = [] {
        const char* v = std::getenv("STRATA_NC_IMG_CACHE_GB");
        long gb = v ? std::strtol(v, nullptr, 10) : 4L;
        if (gb < 0L)   gb = 0L;
        if (gb > 64L)  gb = 64L;
        return static_cast<uint64_t>(gb) * 1024ULL * 1024ULL * 1024ULL;
    }();
    return bytes;
}

// ---------------------------------------------------------------------------
// 1. Canonical tools[] ordering (prevents prefix bust on reordered tool defs)
// ---------------------------------------------------------------------------
struct ToolEntry {
    std::string name;
    std::string json;
};

inline std::string serialize_tools_canonical(std::vector<ToolEntry>& entries, bool sort_by_name) {
    if (entries.empty()) return {};
    if (sort_by_name && entries.size() > 1u) {
        std::stable_sort(entries.begin(), entries.end(),
                         [](const ToolEntry& a, const ToolEntry& b) { return a.name < b.name; });
    }
    std::string out = "[";
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i > 0u) out += ", ";
        out += entries[i].json;
    }
    out += "]";
    return out;
}

// ---------------------------------------------------------------------------
// 2. HTTP 413 response + O(N) chunked terminator helper
// ---------------------------------------------------------------------------
inline std::string build_http_413_json(size_t limit_bytes) {
    char body[192];
    std::snprintf(body, sizeof(body),
                  "{\"error\":{\"message\":\"request body exceeds STRATA_NC_HTTP_MAX_BODY_MIB (%zu MiB)\","
                  "\"type\":\"invalid_request_error\",\"code\":\"payload_too_large\"}}",
                  static_cast<size_t>(limit_bytes / (1024u * 1024u)));
    const size_t blen = std::strlen(body);
    char hdr[256];
    std::snprintf(hdr, sizeof(hdr),
                  "HTTP/1.1 413 Payload Too Large\r\n"
                  "Content-Type: application/json\r\n"
                  "Content-Length: %zu\r\n"
                  "Connection: close\r\n\r\n",
                  blen);
    return std::string(hdr) + std::string(body, blen);
}

// O(N) incremental search for chunked terminator "\r\n0\r\n\r\n" (or leading "0\r\n\r\n").
// Pass prev_sz = rest.size() BEFORE appending the newly received bytes.
inline bool chunked_body_complete(const std::string& rest, size_t prev_sz) noexcept {
    if (rest.size() >= 5u && rest.compare(0u, 5u, "0\r\n\r\n") == 0) return true;
    const size_t start = (prev_sz > 6u) ? (prev_sz - 6u) : 0u;
    return rest.find("\r\n0\r\n\r\n", start) != std::string::npos;
}

// ---------------------------------------------------------------------------
// 3. Prefix-cache divergence tracer (identifies exact section on miss)
// ---------------------------------------------------------------------------
class CacheTracer {
public:
    void log_result(const std::vector<int>& prompt_ids, int cache_n) {
        if (!cache_trace_enabled()) return;
        const int total = static_cast<int>(prompt_ids.size());
        const double pct = (total > 0) ? (100.0 * static_cast<double>(cache_n) / static_cast<double>(total)) : 100.0;
        std::lock_guard<std::mutex> lk(mu_);
        if (cache_n < total && !prev_ids_.empty()) {
            const size_t n = std::min(prompt_ids.size(), prev_ids_.size());
            size_t div = 0u;
            while (div < n && prompt_ids[div] == prev_ids_[div]) ++div;
            const char* sec = classify_section(prompt_ids, div);
            std::fprintf(stderr, "[nc-cache-trace] pcache=%d/%d (%.1f%%) diverge=@%zu sec=%s prev_len=%zu\n",
                         cache_n, total, pct, div, sec, prev_ids_.size());
        } else if (cache_n < total) {
            std::fprintf(stderr, "[nc-cache-trace] pcache=%d/%d (%.1f%%) diverge=@0 sec=COLD\n",
                         cache_n, total, pct);
        }
        prev_ids_ = prompt_ids;
    }

private:
    static const char* classify_section(const std::vector<int>& ids, size_t div) noexcept {
        // Tekken v15 boundary IDs: [/SYSTEM_PROMPT]=18, [/AVAILABLE_TOOLS]=6, [/MODEL_SETTINGS]=37.
        int sys_end = -1, tools_end = -1, settings_end = -1;
        const size_t scan_lim = std::min(ids.size(), static_cast<size_t>(32768u));
        for (size_t i = 0; i < scan_lim; ++i) {
            if (sys_end < 0 && ids[i] == 18)      sys_end = static_cast<int>(i);
            else if (tools_end < 0 && ids[i] == 6) tools_end = static_cast<int>(i);
            else if (settings_end < 0 && ids[i] == 37) { settings_end = static_cast<int>(i); break; }
        }
        const int d = static_cast<int>(div);
        if (sys_end >= 0 && d <= sys_end)           return "SYS";
        if (tools_end >= 0 && d <= tools_end)       return "TOOLS";
        if (settings_end >= 0 && d <= settings_end) return "SETTINGS";
        return "MSGS";
    }

    std::mutex mu_;
    std::vector<int> prev_ids_;
};

// ---------------------------------------------------------------------------
// 4. NCB2 mmproj-fingerprinted img-cache (128-bit RAM LRU + disk LRU cap)
// ---------------------------------------------------------------------------
inline uint64_t fnv1a_u64(const void* data, size_t n, uint64_t seed = 14695981039346656037ULL) noexcept {
    const auto* p = static_cast<const unsigned char*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t compute_mmproj_fingerprint(const std::string& mmproj_path) noexcept {
    uint64_t h = fnv1a_u64(mmproj_path.data(), mmproj_path.size());
#ifndef _WIN32
    struct stat st{};
    if (!mmproj_path.empty() && ::stat(mmproj_path.c_str(), &st) == 0) {
        const uint64_t sz = static_cast<uint64_t>(st.st_size);
        const uint64_t mt = static_cast<uint64_t>(st.st_mtim.tv_sec) * 1000000000ULL +
                            static_cast<uint64_t>(st.st_mtim.tv_nsec);
        h = fnv1a_u64(&sz, sizeof(sz), h);
        h = fnv1a_u64(&mt, sizeof(mt), h);
    }
#endif
    return h;
}

struct ImgCacheKey {
    uint64_t h1        = 0;
    uint64_t h2        = 0;
    size_t   src_size  = 0;
    uint64_t mmproj_fp = 0;
    bool operator==(const ImgCacheKey& o) const noexcept {
        return h1 == o.h1 && h2 == o.h2 && src_size == o.src_size && mmproj_fp == o.mmproj_fp;
    }
};

struct ImgCacheKeyHash {
    size_t operator()(const ImgCacheKey& k) const noexcept {
        return static_cast<size_t>(k.h1 ^ (k.h2 * 0x9e3779b97f4a7c15ULL) ^ k.mmproj_fp ^ (k.src_size << 1));
    }
};

template <typename ReqImageT>
class ImgRamLru {
public:
    bool get(const ImgCacheKey& key, ReqImageT& out) {
        if (img_cache_ram_bytes() == 0u) return false;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) return false;
        lru_.splice(lru_.begin(), lru_, it->second);
        out = it->second->img;
        return true;
    }

    void put(const ImgCacheKey& key, const ReqImageT& img, size_t payload_bytes) {
        const size_t cap = img_cache_ram_bytes();
        if (cap == 0u || payload_bytes > (cap >> 1)) return;
        const size_t est = payload_bytes + 128u;
        std::lock_guard<std::mutex> lk(mu_);
        auto existing = map_.find(key);
        if (existing != map_.end()) {
            lru_.splice(lru_.begin(), lru_, existing->second);
            return;
        }
        while (bytes_ + est > cap && !lru_.empty()) {
            auto& back = lru_.back();
            map_.erase(back.key);
            bytes_ -= back.bytes;
            lru_.pop_back();
        }
        lru_.push_front(Node{key, img, est});
        map_.emplace(key, lru_.begin());
        bytes_ += est;
    }

private:
    struct Node {
        ImgCacheKey key;
        ReqImageT   img;
        size_t      bytes = 0;
    };
    std::mutex mu_;
    std::list<Node> lru_;
    std::unordered_map<ImgCacheKey, typename std::list<Node>::iterator, ImgCacheKeyHash> map_;
    size_t bytes_ = 0;
};

struct Ncb2Header {
    char     magic[4];   // "NCB2"
    uint32_t nx;
    uint32_t ny;
    uint32_t dim;        // 3072
    uint64_t mmproj_fp;  // fingerprint of mmproj file path+size+mtime
};
static_assert(sizeof(Ncb2Header) == 24u, "NCB2 header must be 24 bytes");

inline bool read_ncb2_header(FILE* f, uint64_t expect_mmproj_fp, uint32_t& nx, uint32_t& ny) noexcept {
    Ncb2Header h{};
    if (!f || std::fread(&h, sizeof(h), 1, f) != 1) return false;
    if (std::memcmp(h.magic, "NCB2", 4) != 0) return false;
    if (h.nx == 0u || h.ny == 0u || h.dim != 3072u) return false;
    if (h.mmproj_fp != expect_mmproj_fp) return false;
    nx = h.nx;
    ny = h.ny;
    return true;
}

inline bool write_ncb2_header(FILE* f, uint32_t nx, uint32_t ny, uint64_t mmproj_fp) noexcept {
    Ncb2Header h{};
    std::memcpy(h.magic, "NCB2", 4);
    h.nx = nx;
    h.ny = ny;
    h.dim = 3072u;
    h.mmproj_fp = mmproj_fp;
    return f && std::fwrite(&h, sizeof(h), 1, f) == 1;
}

inline void touch_img_cache_file(const std::string& path) noexcept {
#ifndef _WIN32
    (void)::utimensat(AT_FDCWD, path.c_str(), nullptr, 0);
#else
    (void)path;
#endif
}

inline void enforce_img_disk_lru_cap(const std::string& dir, const std::string& keep_path = {}) {
#ifndef _WIN32
    const uint64_t cap = img_cache_disk_bytes();
    if (dir.empty() || cap == 0u) return;
    DIR* d = ::opendir(dir.c_str());
    if (!d) return;
    struct Rec { std::string path; uint64_t bytes; uint64_t mtime_ns; };
    std::vector<Rec> files;
    uint64_t total = 0u;
    const int dfd = ::dirfd(d);
    while (struct dirent* ent = ::readdir(d)) {
        const size_t n = std::strlen(ent->d_name);
        const bool is_ncb  = (n >= 4u && std::memcmp(ent->d_name + (n - 4u), ".ncb", 4u) == 0);
        const bool is_ncb2 = (n >= 5u && std::memcmp(ent->d_name + (n - 5u), ".ncb2", 5u) == 0);
        if (!is_ncb && !is_ncb2) continue;
        struct stat st{};
        if (::fstatat(dfd, ent->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0 || !S_ISREG(st.st_mode)) continue;
        const uint64_t mt = static_cast<uint64_t>(st.st_mtim.tv_sec) * 1000000000ULL +
                            static_cast<uint64_t>(st.st_mtim.tv_nsec);
        const uint64_t sz = static_cast<uint64_t>(st.st_size);
        total += sz;
        files.push_back({dir + "/" + ent->d_name, sz, mt});
    }
    ::closedir(d);
    if (total <= cap) return;
    std::sort(files.begin(), files.end(), [](const Rec& a, const Rec& b) { return a.mtime_ns < b.mtime_ns; });
    for (const auto& f : files) {
        if (total <= cap) break;
        if (!keep_path.empty() && f.path == keep_path) continue;
        if (::unlink(f.path.c_str()) == 0) {
            total = (total > f.bytes) ? (total - f.bytes) : 0u;
        }
    }
#else
    (void)dir;
    (void)keep_path;
#endif
}

} // namespace strata::nemochonk::http_cache
