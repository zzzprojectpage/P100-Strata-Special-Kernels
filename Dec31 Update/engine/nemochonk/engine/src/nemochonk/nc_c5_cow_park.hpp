// nc_c5_cow_park.hpp - Non-destructive sub-cp restore & incremental delta-parking (Item C5, KL=0).
// Compile-checked prep header for integration into nc_engine.cu.
//
// Env vars (default 0 until A/B verified):
//   STRATA_NC_NON_DESTRUCT_RESTORE=0 (keep parent ParkedConversation in parked_convs on sub_checkpoint restore!)
//   STRATA_NC_DELTA_PARK=0           (when updating an existing same-prefix ParkedConversation, reuse [0..old_pos]
//                                     pinned 64 KiB sub-chunks + arena_ids and D2H ONLY [old_pos..cur_pos]!)
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::nemochonk::c5_cow {

inline bool non_destruct_restore_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_NON_DESTRUCT_RESTORE");
        return v ? (std::atoi(v) != 0) : false;
    }();
    return on;
}

inline bool delta_park_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_DELTA_PARK");
        return v ? (std::atoi(v) != 0) : false;
    }();
    return on;
}

// ---------------------------------------------------------------------------
// C5a: Non-destructive restore eligibility check
// ---------------------------------------------------------------------------
// Keep parent in parked_convs only when:
//   - restoring a sub_checkpoint (not the exact full entry),
//   - parent came from RAM (pbest_i >= 0),
//   - parent + incoming park fits comfortably within max_cache_bytes (otherwise fall back to erase+free).
inline bool should_keep_parent_on_sub_restore(
    bool has_restored_sub,
    int  pbest_i,
    size_t parked_bytes,
    size_t incoming_park_bytes,
    size_t max_cache_bytes) noexcept
{
    if (!non_destruct_restore_enabled() || !has_restored_sub || pbest_i < 0) return false;
    if (max_cache_bytes == 0u) return false;
    return (parked_bytes + incoming_park_bytes) <= max_cache_bytes;
}

// ---------------------------------------------------------------------------
// C5b: Incremental delta-park base selection & NcPinnedBuf chunk-append helper
// ---------------------------------------------------------------------------
// EntryT must expose: pos (int), tokens (std::vector<int>).
// Finds the longest parked entry strictly shorter than cur_pos whose full tokens[] match
// active_tokens[0..base.pos) AND physical prefix_kv_tokens[0..base.pos).
// Excludes protect_idx (e.g. pbest_i currently being read by restore_stream!).
// Returns -1 if no reusable base qualifies.
template <typename EntryT>
inline int find_delta_park_base(
    const std::vector<EntryT>& parked,
    const std::vector<int>& active_tokens,
    const std::vector<int>& prefix_kv_tokens,
    int cur_pos,
    int protect_idx = -1) noexcept
{
    if (!delta_park_enabled() || cur_pos <= 0) return -1;
    if (static_cast<int>(active_tokens.size()) < cur_pos) return -1;
    if (static_cast<int>(prefix_kv_tokens.size()) < cur_pos) return -1;

    int best_i = -1;
    int best_pos = 0;
    for (size_t i = 0u; i < parked.size(); ++i) {
        if (static_cast<int>(i) == protect_idx) continue;
        const auto& e = parked[i];
        if (e.pos <= best_pos || e.pos >= cur_pos) continue;
        if (static_cast<int>(e.tokens.size()) != e.pos) continue;
        bool exact = true;
        for (int t = 0; t < e.pos; ++t) {
            const int tok = e.tokens[static_cast<size_t>(t)];
            if (tok < 0 || tok != active_tokens[static_cast<size_t>(t)] ||
                tok != prefix_kv_tokens[static_cast<size_t>(t)]) {
                exact = false;
                break;
            }
        }
        if (exact) {
            best_i = static_cast<int>(i);
            best_pos = e.pos;
        }
    }
    return best_i;
}

// Extend an existing NcPinnedBuf from old_bytes -> new_bytes in-place by moving its existing
// sub-chunks + arena_ids (C3a-safe!) and appending ONLY the missing delta sub-chunks.
// Caller then issues copy_d2h_range_async(dst, old_bytes, d_src + old_bytes, new_bytes - old_bytes, stream).
// Returns false if pool allocation fails (leaving src untouched so caller falls back cleanly).
//
// PoolT must expose: alloc(size_t, BufT&, size_t max_bytes), free(BufT&), chunk_bytes().
// BufT must expose: chunks (vector<uint8_t*>), arena_ids (vector<uint32_t>), size (size_t), chunk_bytes (size_t).
template <typename PoolT, typename BufT>
inline bool extend_pinned_buf_delta(
    PoolT& pool,
    BufT& src_buf,
    BufT& dst_buf,
    size_t old_bytes,
    size_t new_bytes,
    size_t max_cache_bytes,
    size_t& out_reused_bytes,
    size_t& out_copy_off,
    size_t& out_copy_bytes)
{
    out_reused_bytes = 0u;
    out_copy_off     = 0u;
    out_copy_bytes   = new_bytes;

    if (new_bytes < old_bytes || src_buf.size < old_bytes || src_buf.chunks.empty()) {
        return false;
    }
    const size_t csz = src_buf.chunk_bytes ? src_buf.chunk_bytes : pool.chunk_bytes();
    if (csz == 0u || csz != pool.chunk_bytes()) {
        return false;
    }
    const size_t keep_chunks = (old_bytes + csz - 1u) / csz;
    const size_t need_chunks = (new_bytes + csz - 1u) / csz;
    if (keep_chunks > src_buf.chunks.size() || src_buf.arena_ids.size() != src_buf.chunks.size()) {
        return false;
    }

    const size_t extra_chunks = (need_chunks > keep_chunks) ? (need_chunks - keep_chunks) : 0u;
    BufT extra;
    if (extra_chunks > 0u) {
        if (!pool.alloc(extra_chunks * csz, extra, max_cache_bytes)) {
            return false;
        }
        if (extra.chunks.size() != extra_chunks || extra.arena_ids.size() != extra_chunks ||
            extra.chunk_bytes != csz) {
            pool.free(extra);
            return false;
        }
    }

    // Move [0..keep_chunks) from src_buf -> dst_buf (zero copy, preserves per-chunk arena_id!).
    dst_buf.chunks.clear();
    dst_buf.arena_ids.clear();
    dst_buf.chunks.reserve(need_chunks);
    dst_buf.arena_ids.reserve(need_chunks);
    for (size_t ci = 0u; ci < keep_chunks; ++ci) {
        dst_buf.chunks.push_back(src_buf.chunks[ci]);
        dst_buf.arena_ids.push_back(src_buf.arena_ids[ci]);
    }
    // Any unused tail chunks beyond keep_chunks in src_buf are returned via pool.free(src_buf).
    src_buf.chunks.erase(src_buf.chunks.begin(), src_buf.chunks.begin() + static_cast<ptrdiff_t>(keep_chunks));
    src_buf.arena_ids.erase(src_buf.arena_ids.begin(), src_buf.arena_ids.begin() + static_cast<ptrdiff_t>(keep_chunks));
    src_buf.size = 0u;

    // Append newly allocated tail sub-chunks (preserving their own arena_ids so DMA coalescing stays safe).
    if (extra_chunks > 0u) {
        for (size_t ci = 0u; ci < extra_chunks; ++ci) {
            dst_buf.chunks.push_back(extra.chunks[ci]);
            dst_buf.arena_ids.push_back(extra.arena_ids[ci]);
        }
        extra.chunks.clear();
        extra.arena_ids.clear();
        extra.size = 0u;
    }

    dst_buf.chunk_bytes = csz;
    dst_buf.size        = new_bytes;
    out_reused_bytes    = old_bytes;
    out_copy_off        = old_bytes;
    out_copy_bytes      = new_bytes - old_bytes;
    return true;
}

} // namespace strata::nemochonk::c5_cow
