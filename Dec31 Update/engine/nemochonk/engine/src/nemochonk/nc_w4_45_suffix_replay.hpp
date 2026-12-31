// nc_w4_45_suffix_replay.hpp - Hybrid GDP+DSA SuffixReplay Feasibility & Anchor Planner.
//
// HONEST VERDICT (Item 4.5):
//   - Naive zero-init W=512 SuffixReplay (S_{div-W} = 0) is UNSAFE on NemoChonk Nano because 32/40 layers
//     are recurrent DeltaProduct (hh=3) GDP layers whose slow-decay heads (g = 0.999..0.9995) retain
//     60-77% of pre-window state after 512 tokens. Zeroing S cascades across 32 serial layers and
//     corrupts the DSA k/v/idx_k written during replay.
//   - Recommended [KL=0] alternative: periodic GDP-only anchor checkpoints (STRATA_NC_GDP_ANCHOR_STEP,
//     e.g. 16384 or 32768 tokens; 27.1 MiB raw / 15.1 MiB NGF1 each -> 75.5 MiB = 3.9% of 1.93 GiB KV at 165K!).
//
// Env vars (all default OFF / conservative):
//   STRATA_NC_GDP_ANCHOR_STEP=0    (0 = off; >0 = save exact GDP-only anchor every N tokens during prefill, [KL=0])
//   STRATA_NC_SUFFIX_REPLAY=0      ([Tier A] experimental ablation ONLY; default 0 = NEVER zero-init GDP state)
//   STRATA_NC_SUFFIX_REPLAY_W=512  (warmup replay window tokens when experimental ablation is explicitly enabled)
//   STRATA_NC_SUFFIX_REPLAY_MIN=2048
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::nemochonk::w4_suffix {

inline int gdp_anchor_step() noexcept {
    static const int step = [] {
        const char* v = std::getenv("STRATA_NC_GDP_ANCHOR_STEP");
        int s = v ? std::atoi(v) : 0;
        if (s <= 0) return 0;
        if (s < 4096) s = 4096;
        if (s > 65536) s = 65536;
        return s;
    }();
    return step;
}

inline bool suffix_replay_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_SUFFIX_REPLAY");
        return v ? (std::atoi(v) != 0) : false;
    }();
    return on;
}

inline int suffix_replay_window() noexcept {
    static const int w = [] {
        const char* v = std::getenv("STRATA_NC_SUFFIX_REPLAY_W");
        int val = v ? std::atoi(v) : 512;
        if (val < 64) val = 64;
        if (val > 4096) val = 4096;
        return val;
    }();
    return w;
}

inline int suffix_replay_min_div() noexcept {
    static const int m = [] {
        const char* v = std::getenv("STRATA_NC_SUFFIX_REPLAY_MIN");
        int val = v ? std::atoi(v) : 2048;
        if (val < 512) val = 512;
        return val;
    }();
    return m;
}

enum class ReplayMode : uint8_t {
    NONE               = 0, // Full cold prefill from token 0
    EXACT_CHECKPOINT   = 1, // [KL=0] Restore exact GDP+conv checkpoint at cp_pos <= div_pos
    APPROX_ZERO_INIT_W = 2, // [Tier A] Experimental only: zero GDP state at div_pos-W and replay W tokens
};

struct ReplayPlan {
    ReplayMode mode         = ReplayMode::NONE;
    int        restore_pos  = 0; // Restore DSA KV [0..restore_pos) (exact) and GDP state (if EXACT_CHECKPOINT)
    int        replay_from  = 0; // Forward starts at this token index
    int        div_pos      = 0; // First diverging token index
};

// Decide whether to save an exact [KL=0] GDP-only periodic anchor while advancing prefill [old_pos, new_pos].
inline bool should_save_gdp_anchor(int old_pos, int new_pos, int step = gdp_anchor_step()) noexcept {
    if (step <= 0 || new_pos <= old_pos) return false;
    return (old_pos / step) < (new_pos / step);
}

// Compute retained fraction of pre-window recurrent state after W tokens for a head with per-token decay g in (0, 1).
inline double gdp_state_retention(double decay_g, int window_tokens) noexcept {
    if (decay_g <= 0.0) return 0.0;
    if (decay_g >= 1.0) return 1.0;
    if (window_tokens <= 0) return 1.0;
    return std::pow(decay_g, static_cast<double>(window_tokens));
}

// Select the safest replay plan given a candidate exact checkpoint position (<= div_pos, or 0 if none).
// Always prefers [KL=0] EXACT_CHECKPOINT whenever a valid anchor exists; only selects APPROX_ZERO_INIT_W
// when explicitly enabled by STRATA_NC_SUFFIX_REPLAY=1 AND no anchor is closer than W * 2.
inline ReplayPlan plan_replay(
    int div_pos,
    int best_exact_cp_pos,
    bool allow_approx = suffix_replay_enabled(),
    int window_w      = suffix_replay_window(),
    int min_div       = suffix_replay_min_div()) noexcept
{
    ReplayPlan p;
    p.div_pos = div_pos;
    if (best_exact_cp_pos > 0 && best_exact_cp_pos <= div_pos) {
        p.mode        = ReplayMode::EXACT_CHECKPOINT;
        p.restore_pos = best_exact_cp_pos;
        p.replay_from = best_exact_cp_pos;
        if (!allow_approx) return p;
        // Even with approx enabled, never downgrade to lossy replay if an exact anchor is reasonably close.
        if ((div_pos - best_exact_cp_pos) <= window_w * 2) return p;
    }
    if (allow_approx && div_pos >= min_div && div_pos > window_w) {
        p.mode        = ReplayMode::APPROX_ZERO_INIT_W;
        p.restore_pos = div_pos - window_w;
        p.replay_from = div_pos - window_w;
        return p;
    }
    return p;
}

} // namespace strata::nemochonk::w4_suffix
