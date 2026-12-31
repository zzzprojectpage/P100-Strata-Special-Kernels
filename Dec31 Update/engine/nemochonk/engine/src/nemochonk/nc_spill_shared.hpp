// nc_spill_shared.hpp - Cross-GPU coherent kv-spill helper (Item C4a, KL=0).
// Compile-checked prep header for integration into nc_engine.cu (gated by STRATA_NC_KV_SPILL_SHARED_REFRESH=1).
// Features:
//   1. ~2 us stat(spill_dir) st_mtim check + incremental inode/mtime/size diff rescan (zero full re-reads).
//   2. utimensat() LRU touch on hit and duplicate-skip (global LRU across G0/G1/G2 without touching dir mtime).
//   3. Scoped non-blocking-retry flock on <spill_dir>/.spill.lock around enforce_spill_cap() summing real dir bytes.
//   4. ENOENT tolerance when a sibling GPU concurrently evicts a .ncpark victim.
#pragma once

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::nemochonk::spill_shared {

inline bool shared_refresh_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_KV_SPILL_SHARED_REFRESH");
        return v ? (std::atoi(v) != 0) : false;
    }();
    return on;
}

struct DirMtime {
    int64_t sec  = -1;
    int64_t nsec = -1;
    bool valid() const noexcept { return sec >= 0; }
    bool operator==(const DirMtime& o) const noexcept { return sec == o.sec && nsec == o.nsec; }
    bool operator!=(const DirMtime& o) const noexcept { return !(*this == o); }
};

struct FileStatInfo {
    std::string path;
    uint64_t    ino        = 0;
    uint64_t    file_bytes = 0;
    uint64_t    mtime_ns   = 0;
};

struct RescanStats {
    size_t added   = 0;
    size_t removed = 0;
    size_t kept    = 0;
};

inline bool is_ncpark_name(const char* name) noexcept {
    if (!name) return false;
    const size_t n = std::char_traits<char>::length(name);
    return n >= 7u && std::char_traits<char>::compare(name + (n - 7u), ".ncpark", 7u) == 0;
}

#ifndef _WIN32

inline uint64_t timespec_to_ns(const struct timespec& ts) noexcept {
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

inline bool read_dir_mtime(const std::string& dir, DirMtime& out) noexcept {
    struct stat st{};
    if (::stat(dir.c_str(), &st) != 0) return false;
    out.sec  = static_cast<int64_t>(st.st_mtim.tv_sec);
    out.nsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
    return true;
}

inline bool list_ncpark_files(const std::string& dir, std::vector<FileStatInfo>& out) {
    out.clear();
    DIR* d = ::opendir(dir.c_str());
    if (!d) return false;
    const int dfd = ::dirfd(d);
    while (struct dirent* ent = ::readdir(d)) {
        if (!is_ncpark_name(ent->d_name)) continue;
        struct stat st{};
        if (::fstatat(dfd, ent->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0) continue; // ENOENT-safe
        if (!S_ISREG(st.st_mode)) continue;
        FileStatInfo info;
        info.path       = dir + "/" + ent->d_name;
        info.ino        = static_cast<uint64_t>(st.st_ino);
        info.file_bytes = static_cast<uint64_t>(st.st_size);
        info.mtime_ns   = timespec_to_ns(st.st_mtim);
        out.push_back(std::move(info));
    }
    ::closedir(d);
    return true;
}

// Refresh file mtime/atime to kernel now (global LRU across G0/G1/G2; does NOT alter dir st_mtim).
// Returns false on ENOENT or error (caller tolerates ENOENT cleanly).
inline bool touch_lru(const std::string& path, uint64_t* new_mtime_ns = nullptr) noexcept {
    if (::utimensat(AT_FDCWD, path.c_str(), nullptr, 0) != 0) return false;
    if (new_mtime_ns) {
        struct stat st{};
        if (::stat(path.c_str(), &st) == 0) *new_mtime_ns = timespec_to_ns(st.st_mtim);
    }
    return true;
}

// Scoped cross-process flock on <spill_dir>/.spill.lock with bounded retry (never unlinks lockfile).
class SpillDirLock {
public:
    explicit SpillDirLock(const std::string& dir, int timeout_ms = 200) {
        if (dir.empty()) return;
        const std::string lock_path = dir + "/.spill.lock";
        fd_ = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
        if (fd_ < 0) return;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        for (;;) {
            if (::flock(fd_, LOCK_EX | LOCK_NB) == 0) {
                locked_ = true;
                return;
            }
            if (errno != EWOULDBLOCK && errno != EAGAIN && errno != EINTR) break;
            if (timeout_ms <= 0 || std::chrono::steady_clock::now() >= deadline) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        ::close(fd_);
        fd_ = -1;
    }

    ~SpillDirLock() {
        if (fd_ >= 0) {
            if (locked_) (void)::flock(fd_, LOCK_UN);
            ::close(fd_);
        }
    }

    SpillDirLock(const SpillDirLock&) = delete;
    SpillDirLock& operator=(const SpillDirLock&) = delete;

    bool locked() const noexcept { return locked_; }

private:
    int  fd_     = -1;
    bool locked_ = false;
};

// Incremental diff rescan of spill_index against current directory entries.
// EntryT must expose: path (std::string), ino (uint64_t), file_bytes (uint64_t), mtime_ns (uint64_t).
// parse_fn(const FileStatInfo& info, EntryT& out) -> bool parses header + tokens[] only for new/changed files.
template <typename EntryT, typename ParseFn>
RescanStats refresh_index_if_changed(
    const std::string& dir,
    DirMtime& last_dir_mtime,
    std::vector<EntryT>& index,
    ParseFn&& parse_fn,
    bool force = false)
{
    RescanStats stats;
    if (dir.empty()) return stats;
    DirMtime cur{};
    if (!read_dir_mtime(dir, cur)) return stats;
    if (!force && last_dir_mtime.valid() && cur == last_dir_mtime) {
        stats.kept = index.size();
        return stats;
    }
    // Capture mtime BEFORE reading directory so any concurrent mid-scan write triggers rescan next call.
    std::vector<FileStatInfo> files;
    if (!list_ncpark_files(dir, files)) return stats;

    std::unordered_map<std::string, size_t> old_by_path;
    old_by_path.reserve(index.size() * 2u + 1u);
    for (size_t i = 0; i < index.size(); ++i) {
        old_by_path.emplace(index[i].path, i);
    }

    std::vector<uint8_t> kept_flags(index.size(), 0u);
    std::vector<EntryT> next;
    next.reserve(files.size());

    for (const auto& info : files) {
        auto it = old_by_path.find(info.path);
        if (it != old_by_path.end()) {
            EntryT& existing = index[it->second];
            if (existing.ino == info.ino && existing.file_bytes == info.file_bytes) {
                // Keep parsed header/tokens; sync mtime_ns in case a sibling called utimensat().
                existing.mtime_ns = info.mtime_ns;
                kept_flags[it->second] = 1u;
                next.push_back(std::move(existing));
                ++stats.kept;
                continue;
            }
        }
        EntryT parsed{};
        if (parse_fn(info, parsed)) {
            next.push_back(std::move(parsed));
            ++stats.added;
        }
    }
    for (uint8_t f : kept_flags) {
        if (!f) ++stats.removed;
    }
    index.swap(next);
    last_dir_mtime = cur;
    return stats;
}

// Enforce a shared disk cap across ALL processes sharing spill_dir (holds .spill.lock briefly).
// Sums real on-disk .ncpark sizes, unlinks oldest mtime_ns victims (excluding keep_path), and returns
// evicted paths so caller can prune local spill_index immediately.
inline std::vector<std::string> enforce_shared_cap(
    const std::string& dir,
    uint64_t cap_bytes,
    uint64_t incoming_bytes,
    const std::string& keep_path = {})
{
    std::vector<std::string> evicted;
    if (dir.empty() || cap_bytes == 0u) return evicted;
    SpillDirLock lock(dir);
    // Proceed even if lock timed out? Prefer skipping eviction without lock to avoid double-evict race.
    if (!lock.locked()) return evicted;

    std::vector<FileStatInfo> files;
    if (!list_ncpark_files(dir, files)) return evicted;

    uint64_t total = 0u;
    for (const auto& f : files) {
        if (!keep_path.empty() && f.path == keep_path) continue; // replacing in-place
        total += f.file_bytes;
    }
    if (total + incoming_bytes <= cap_bytes) return evicted;

    std::sort(files.begin(), files.end(), [](const FileStatInfo& a, const FileStatInfo& b) {
        return a.mtime_ns < b.mtime_ns;
    });

    for (const auto& f : files) {
        if (total + incoming_bytes <= cap_bytes) break;
        if (!keep_path.empty() && f.path == keep_path) continue;
        if (::unlink(f.path.c_str()) == 0 || errno == ENOENT) {
            total = (total > f.file_bytes) ? (total - f.file_bytes) : 0u;
            evicted.push_back(f.path);
        }
    }
    return evicted;
}

// Prune a single missing/evicted path from local spill_index.
template <typename EntryT>
inline bool prune_index_path(std::vector<EntryT>& index, const std::string& path) {
    bool removed = false;
    for (size_t i = 0; i < index.size(); ) {
        if (index[i].path == path) {
            index.erase(index.begin() + static_cast<ptrdiff_t>(i));
            removed = true;
        } else {
            ++i;
        }
    }
    return removed;
}

#else // _WIN32 stubs (compile-safe)

inline bool read_dir_mtime(const std::string&, DirMtime&) noexcept { return false; }
inline bool touch_lru(const std::string&, uint64_t* = nullptr) noexcept { return false; }
class SpillDirLock {
public:
    explicit SpillDirLock(const std::string&, int = 200) {}
    bool locked() const noexcept { return false; }
};
template <typename EntryT, typename ParseFn>
RescanStats refresh_index_if_changed(const std::string&, DirMtime&, std::vector<EntryT>&, ParseFn&&, bool = false) {
    return {};
}
inline std::vector<std::string> enforce_shared_cap(const std::string&, uint64_t, uint64_t, const std::string& = {}) {
    return {};
}
template <typename EntryT>
inline bool prune_index_path(std::vector<EntryT>&, const std::string&) { return false; }

#endif // _WIN32

} // namespace strata::nemochonk::spill_shared
