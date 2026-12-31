// nc_r32_33_gp_cp.hpp - Items 3.2 (GlobalPool ahead_mult/pf_rkeep) & 3.3 (checkpoint caps), KL=0.
// Compile-checked prep header for integration into nc_engine.cu.
//
// Env vars (all default to current live behavior until A/B verified):
//   Item 3.2:
//     STRATA_NC_GP_AHEAD_MULT=1     (prefill chunk >= 32 swap-budget multiplier, clamped [1, 8])
//     STRATA_NC_GP_PF_RKEEP=32      (victim age protection window on prefill chunks >= 32, clamped [0, 64])
//     STRATA_NC_GP_PF_REBAL=0       (optional post-prefill-chunk extra rebalance pass, 0 = off)
//   Item 3.3:
//     STRATA_NC_MAX_CHECKPOINTS=6      (active RAM PrefixCheckpoint ring cap, clamped [2, 32]; test 10)
//     STRATA_NC_MAX_SUB_CHECKPOINTS=2  (non-pinned sub_checkpoints per parked conv, clamped [1, 7];
//                                       1 pinned + <=7 non-pinned <= 8 matches existing .ncpark NCSP0001/2 limit!)
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::nemochonk::r32_33 {

// ---------------------------------------------------------------------------
// Item 3.2: GlobalPool prefill ahead_mult & post-chunk victim window (pf_rkeep)
// ---------------------------------------------------------------------------
inline int gp_ahead_mult() noexcept {
    static const int mult = [] {
        const char* v = std::getenv("STRATA_NC_GP_AHEAD_MULT");
        int m = v ? std::atoi(v) : 1;
        if (m < 1) m = 1;
        if (m > 8) m = 8;
        return m;
    }();
    return mult;
}

// Returns -1 when STRATA_NC_GP_PF_RKEEP is unset/empty (preserves run_gp_warm baseline: global_round + 1),
// otherwise clamped [0, 64].
inline int gp_pf_rkeep_override() noexcept {
    static const int rk = [] {
        const char* v = std::getenv("STRATA_NC_GP_PF_RKEEP");
        if (!v || !*v) return -1;
        int r = std::atoi(v);
        if (r < 0)  r = 0;
        if (r > 64) r = 64;
        return r;
    }();
    return rk;
}

inline int gp_pf_rkeep() noexcept {
    static const int rk = [] {
        const char* v = std::getenv("STRATA_NC_GP_PF_RKEEP");
        int r = v ? std::atoi(v) : 32;
        if (r < 0)  r = 0;
        if (r > 64) r = 64;
        return r;
    }();
    return rk;
}

inline bool gp_pf_rebal_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_GP_PF_REBAL");
        return v ? (std::atoi(v) != 0) : false;
    }();
    return on;
}

struct GpRoundParams {
    int      eff_budget = 0;
    uint64_t safe_round = 0;
};

// Compute effective swap budget & safe victim round for a forward chunk at nc_engine.cu:13767-13775.
// Decode steps (chunk < 32) keep exact baseline behavior (eff_budget unchanged, rkeep=32).
inline GpRoundParams compute_gp_round_params(
    int chunk, int base_eff_budget, uint64_t global_round, int max_promo_cap = 64) noexcept
{
    GpRoundParams p;
    if (chunk >= 32) {
        const int mult = gp_ahead_mult();
        const int scaled = base_eff_budget * mult;
        p.eff_budget = (max_promo_cap > 0) ? std::min(scaled, max_promo_cap) : scaled;
        const uint64_t rk = static_cast<uint64_t>(gp_pf_rkeep());
        p.safe_round = (global_round > rk) ? (global_round - rk) : 0ULL;
    } else {
        p.eff_budget = base_eff_budget;
        p.safe_round = (global_round > 32ULL) ? (global_round - 32ULL) : 0ULL;
    }
    return p;
}

// ---------------------------------------------------------------------------
// Item 3.3: Env-tunable checkpoint & sub-checkpoint caps (.ncpark <=8 safe)
// ---------------------------------------------------------------------------
static constexpr size_t kNcparkMaxSubCps   = 8u; // matches nc_engine.cu:2738, 2987
static constexpr size_t kMaxPinnedSubCps   = 1u;

inline size_t max_checkpoints_cap() noexcept {
    static const size_t cap = [] {
        const char* v = std::getenv("STRATA_NC_MAX_CHECKPOINTS");
        long c = v ? std::strtol(v, nullptr, 10) : 6L;
        if (c < 2L)  c = 2L;
        if (c > 32L) c = 32L;
        return static_cast<size_t>(c);
    }();
    return cap;
}

// Non-pinned sub-checkpoints allowed per parked conversation (1 pinned + <=7 non-pinned <= 8 .ncpark cap).
inline size_t max_nonpinned_sub_cps_cap() noexcept {
    static const size_t cap = [] {
        const char* v = std::getenv("STRATA_NC_MAX_SUB_CHECKPOINTS");
        long c = v ? std::strtol(v, nullptr, 10) : 2L;
        if (c < 1L) c = 1L;
        const long max_np = static_cast<long>(kNcparkMaxSubCps - kMaxPinnedSubCps); // 7
        if (c > max_np) c = max_np;
        return static_cast<size_t>(c);
    }();
    return cap;
}

// Shared pinned-first + longest-first + C1 SUBCP_MIN_GAP selector parameterized by max_np.
// Guarantees out_cps.size() <= kNcparkMaxSubCps (8) -> 100% NCSP0001/NCSP0002 compatible.
// CpT must expose: pos (int), pinned (bool).
template <typename CpT, typename ValidFn, typename BytesFn>
inline void select_sub_checkpoints_cap(
    const std::vector<CpT>& src_cps,
    int cur_pos,
    int min_gap,
    size_t max_np,
    size_t& io_bytes,
    size_t max_bytes,
    ValidFn&& is_valid_fn,
    BytesFn&& calc_bytes_fn,
    std::vector<CpT>& out_cps)
{
    if (max_np > kNcparkMaxSubCps - kMaxPinnedSubCps) {
        max_np = kNcparkMaxSubCps - kMaxPinnedSubCps;
    }
    std::vector<size_t> pinned_idxs, nonpinned_idxs;
    for (size_t ci = 0u; ci < src_cps.size(); ++ci) {
        const auto& cp = src_cps[ci];
        if (cp.pos <= 0 || cp.pos >= cur_pos) continue;
        if (!is_valid_fn(cp)) continue;
        if (cp.pinned) pinned_idxs.push_back(ci);
        else           nonpinned_idxs.push_back(ci);
    }
    std::sort(pinned_idxs.begin(), pinned_idxs.end(), [&](size_t a, size_t b) {
        return src_cps[a].pos > src_cps[b].pos;
    });
    std::sort(nonpinned_idxs.begin(), nonpinned_idxs.end(), [&](size_t a, size_t b) {
        return src_cps[a].pos > src_cps[b].pos;
    });

    size_t pinned_kept = 0u;
    for (size_t ci : pinned_idxs) {
        if (pinned_kept >= kMaxPinnedSubCps) break;
        const size_t cpb = calc_bytes_fn(src_cps[ci]);
        if (max_bytes == 0u || io_bytes + cpb <= max_bytes) {
            out_cps.push_back(src_cps[ci]);
            io_bytes += cpb;
            ++pinned_kept;
        }
    }

    size_t np_kept = 0u;
    for (size_t ci : nonpinned_idxs) {
        if (np_kept >= max_np) break;
        const auto& cp = src_cps[ci];
        // C1 rule preserved: always keep the latest non-pinned split_pos; apply min_gap for np_kept >= 1.
        if (min_gap > 0 && np_kept >= 1u) {
            if (cur_pos - cp.pos < min_gap) continue;
            bool too_close = false;
            for (const auto& kept : out_cps) {
                if (std::abs(cp.pos - kept.pos) < min_gap) { too_close = true; break; }
            }
            if (too_close) continue;
        }
        const size_t cpb = calc_bytes_fn(cp);
        if (max_bytes == 0u || io_bytes + cpb <= max_bytes) {
            out_cps.push_back(cp);
            io_bytes += cpb;
            ++np_kept;
        }
    }
}

} // namespace strata::nemochonk::r32_33
