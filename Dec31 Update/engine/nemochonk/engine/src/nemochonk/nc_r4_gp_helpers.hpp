#pragma once
// ============================================================================
// r4_gp_helpers.hpp — Item R4: GlobalPool [KL=0] Quick-Win Helpers
//
// Env toggles (all default 0 / preserve existing behavior until G2 A/B):
//   STRATA_NC_GP_INIT_SS_FRAC=0        (test 0.15, 0.25; 0 = legacy 8.0/max_c)
//   STRATA_NC_GP_WARM_DEFER=0          (1 = run GP_WARM_LOAD AFTER lm_head/tok0)
//   STRATA_NC_GP_WARM_MIN_TOKENS=256   (skip GP_WARM_LOAD when prompt T_tot < min)
//   STRATA_NC_GP_PF_DECAY=0            (1 = pf_hits[e] >>= 1 on non-last chunks)
// ============================================================================

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace r4_gp {

static inline float init_ss_frac_env() {
    static const float f = [] {
        const char* v = std::getenv("STRATA_NC_GP_INIT_SS_FRAC");
        if (!v || !*v) return 0.0f;
        float x = std::strtof(v, nullptr);
        return std::clamp(x, 0.0f, 1.0f);
    }();
    return f;
}

static inline bool warm_defer_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_GP_WARM_DEFER");
        return v ? (std::atoi(v) != 0) : false;
    }();
    return on;
}

static inline int warm_min_tokens_env() {
    static const int n = [] {
        const char* v = std::getenv("STRATA_NC_GP_WARM_MIN_TOKENS");
        return v ? std::max(0, std::atoi(v)) : 0;
    }();
    return n;
}

static inline float warm_cand_cap_env() {
    static const float c = [] {
        const char* v = std::getenv("STRATA_NC_GP_WARM_CAND_CAP");
        if (!v || !*v) return 8.0f;
        return std::max(1.0f, std::strtof(v, nullptr));
    }();
    return c;
}

static inline bool pf_decay_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_GP_PF_DECAY");
        return v ? (std::atoi(v) != 0) : false;
    }();
    return on;
}

// Compute steady-state-scaled initial heat for one MoE layer.
// Pass norm_denom = trunk_mean_sum (computed across trunk layers 0..num_moe_layers-1)
// so MTP blk.40 preserves its relative MTP_GP_WEIGHT scaling!
// SS layer heat sum at half-life hl and K=10, T=2/round is 20 * (hl / ln2).
// If norm_denom <= 0 or ss_frac <= 0, returns false so caller uses legacy 8.0/max_c.
static inline bool fill_ss_scaled_heat(const uint64_t* heat_ptr,
                                       int num_experts,
                                       double norm_denom,
                                       double global_heat_hl,
                                       float ss_frac,
                                       std::vector<float>& out_heat) {
    if (!heat_ptr || num_experts <= 0 || norm_denom <= 0.0 || ss_frac <= 0.0f || global_heat_hl <= 0.0)
        return false;
    const double ss_layer_total = 20.0 * (global_heat_hl / 0.6931471805599453);
    const double scale = (double)ss_frac * ss_layer_total / norm_denom;
    out_heat.assign((size_t)num_experts, 0.0f);
    for (int e = 0; e < num_experts; ++e) {
        out_heat[(size_t)e] = (float)((double)heat_ptr[e] * scale);
    }
    return true;
}

// Decay prefill hit counters between multi-chunk prefill steps (recency weighting)
static inline void decay_pf_hits_u32(std::vector<uint32_t>& pf_hits) {
    for (uint32_t& h : pf_hits) h >>= 1;
}

} // namespace r4_gp
