#pragma once
// Item 1.2b — Gated MTP_VRAM_BIAS_D0 + True Zero-Skip Toggle (KL=0 via Leviathan rejection!)
// Env toggles (all default OFF to match live behavior @ 29040a5):
//   STRATA_NC_MTP_VRAM_BIAS_D0=0.0          (float; test 0.04 / 0.06 / 0.08)
//   STRATA_NC_MTP_BIAS_D0_MIN_SLOTS=200     (int; hard gate so GP=0 ~115-slot never regresses!)
//   STRATA_NC_MTP_TRUE_ZEROSKIP_D0=0        (bool; 0=vram_mask substitution, 1=unmasked top-K + k_mtp_build_vram_groups wt=0)
//
// Zero edits to src-opt / src-r11-stage.

#include <algorithm>
#include <cstdlib>

namespace strata::nemochonk::r12b {

struct MtpBiasPolicy {
    float bias_d1;            // existing STRATA_NC_MTP_VRAM_BIAS (is_speculative_draft == true)
    float bias_d0;            // new STRATA_NC_MTP_VRAM_BIAS_D0 (is_speculative_draft == false)
    int   d0_min_slots;       // gate: blk.40 vram_slots >= d0_min_slots
    bool  true_zeroskip_d0;   // unmasked top-K + k_mtp_build_vram_groups zero-skip
};

inline MtpBiasPolicy env_mtp_bias_policy() {
    static const MtpBiasPolicy p = [] {
        auto gf = [](const char* k, float d) {
            const char* s = std::getenv(k);
            return s ? std::strtof(s, nullptr) : d;
        };
        auto gi = [](const char* k, int d) {
            const char* s = std::getenv(k);
            return s ? std::atoi(s) : d;
        };
        MtpBiasPolicy out{};
        out.bias_d1          = std::max(0.0f, gf("STRATA_NC_MTP_VRAM_BIAS", 0.0f));
        out.bias_d0          = std::max(0.0f, gf("STRATA_NC_MTP_VRAM_BIAS_D0", 0.0f));
        out.d0_min_slots     = std::max(0, gi("STRATA_NC_MTP_BIAS_D0_MIN_SLOTS", 200));
        out.true_zeroskip_d0 = (gi("STRATA_NC_MTP_TRUE_ZEROSKIP_D0", 0) != 0);
        return out;
    }();
    return p;
}

// Compute effective per-step VRAM bias for run_mtp_step (:8424) and run_mtp_step_top3 (:8642, :8869).
// Strictly blocks D0 bias when GlobalPool is OFF or blk.40 vram_slots < d0_min_slots (prevents #172 DET GP=0 regression!).
inline float resolve_step_vram_bias(
    const MtpBiasPolicy& pol,
    bool is_speculative_draft,
    bool step_vo_d1,
    bool global_pool_on,
    int  blk40_vram_slots,
    bool has_exp_to_slot) {
    if (!has_exp_to_slot) return 0.0f;
    if (step_vo_d1) {
        // -1.0f = legacy vram_mask substitution; -2.0f = true zero-skip (unmasked top-K + wt=0 in k_mtp_build_vram_groups)
        return pol.true_zeroskip_d0 ? -2.0f : -1.0f;
    }
    if (is_speculative_draft) {
        return pol.bias_d1;
    }
    if (pol.bias_d0 > 0.0f && global_pool_on && blk40_vram_slots >= pol.d0_min_slots) {
        return pol.bias_d0;
    }
    return 0.0f;
}

struct MtpRouterMaskFlags {
    bool use_mtp_mask;   // true -> k_moe_router_topk_vram_mask (substitutes cold experts before top-K)
    bool use_mtp_bias;   // true -> k_moe_router_topk_vram_bias (soft tie-break bias)
    bool sync_exp_map;   // MUST stay true whenever mask, bias, OR mtp_zero_sync (true zero-skip!) uses d_mtp_exp_to_slot!
};

// Replaces nc_engine.cu:6809-6812 cleanly.
// Fixes stale d_mtp_exp_to_slot hazard when use_mtp_mask=false under GlobalPool swaps!
inline MtpRouterMaskFlags resolve_router_mask_flags(
    bool is_mtp_moe,
    bool has_exp_to_slot,
    bool mtp_vram_only,
    float step_vram_bias,
    bool mtp_zero_sync,
    bool true_zeroskip_d0) {
    MtpRouterMaskFlags f{false, false, false};
    if (!is_mtp_moe || !has_exp_to_slot) return f;
    const bool want_vo = (mtp_vram_only || step_vram_bias < 0.0f);
    const bool use_zs  = (step_vram_bias <= -1.5f) || (want_vo && true_zeroskip_d0);
    f.use_mtp_mask = want_vo && !use_zs;
    f.use_mtp_bias = !want_vo && (step_vram_bias > 0.0f);
    f.sync_exp_map = f.use_mtp_mask || f.use_mtp_bias || mtp_zero_sync;
    return f;
}

} // namespace strata::nemochonk::r12b
