// nc_r15_16_spec_policy.hpp - // Compile-verified Items 1.5 (STRATA_NC_MTP_SURE) & 1.6 (STRATA_NC_LOOKUP_POLICY) helper for nc_engine.cu.
// Strictly lossless (KL=0): only decides whether to offer drafts to the exact trunk verifier.
//
// Exact gdp_hist + d_logits VRAM math (NemoChonk: 32 GDP layers, n_qk=24, n_v=24, qk_d=128, v_d=64, n_hh=3, vocab=262144):
//   - 1 gdp_hist slot (32L): 32 * (3072*3*2 + 9216*3*2 + 4608*3*2 + 24*64*128*4) = 28,409,856 B = 27.094 MiB/slot
//   - 1 d_logits slot:       262144 * 4 B = 1,048,576 B = 1.000 MiB/slot
//   - Live (--mtp-depth 1 --lookup 0):    slots=2, alloc=2 -> +0.000 MiB baseline (~120-122 MiB free pre-park)
//   - Current --lookup 3 (hardcoded :10362): slots=6, alloc=6 -> +108.375 + 4.000 = +112.375 MiB (dangerously tight!)
//   - With lookup_max_t=3 (no R7b trim):  slots=4, alloc=4 -> +54.188 + 2.000 = +56.188 MiB
//   - With lookup_max_t=3 + R7b (T-1):    slots=4, alloc=3 -> +27.094 + 2.000 = +29.094 MiB (requires verifying linear hist[0..T-2])
//   - With lookup_max_t=2 + R7b (T-1):    slots=3, alloc=2 -> +0.000  + 1.000 = +1.000 MiB
//
// Hook lines in src-opt/engine/nemochonk/engine/src/nemochonk/nc_engine.cu:
//   - NcEngine::Impl (~:3230): add `spec_policy::SpecPolicyState spec_policy;` (call `spec_policy.on_reset()` in reset_conversation)
//   - gdp_hist_slots (:10360-10367): replace hardcoded `: 6` for lookup with
//       `std::clamp(std::max(opts.mtp_depth, opts.lookup_min_match > 0 ? opts.lookup_max_t : 0) + 1, 2, 6)`
//   - Greedy loop (:14045-14360):
//       1) Lookup gate (:14088, :14102): require `!sp_cfg.lookup_policy || impl_->spec_policy.should_use_lookup(take)`
//       2) Pre-d=0 rest gate (:14164): if `sp_cfg.mtp_sure && impl_->spec_policy.should_skip_draft_d0()` -> `eff_depth = 0;`
//          (falls cleanly through to Vlen=1 exact verify at :14299, where we still measure ema_ver_ms[1]!)
//       3) Want prob (:14196): include `|| sp_cfg.mtp_sure`
//       4) Post-draft gate (:14247-14265): if `sp_cfg.mtp_sure`, call
//            `if (d + 1 < eff_depth && !impl_->spec_policy.should_continue_draft(d, max_p, sure_cum_p, sure_exp_acc)) break;`
//       5) Timing: `t_draft0` before draft loop, `t_ver0` before `forward_tokens(verify_in, Vlen)` (:14305),
//          `t_ver1` after `cudaStreamSynchronize` (:14323); call `impl_->spec_policy.observe_step(...)` at :14357.
//   - Sampled loop (:14682-15191): identical 5 hooks using `qp` (:14941) instead of `max_p`, `Vlen` verify at :15030-15165,
//     observe at :15190.
//   - Also pair with `STRATA_NC_MTP_KEEP1=1` (already live/wired at :2492) & `STRATA_NC_MTP_TOPW=1` (:15054).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata::nemochonk::spec_policy {

struct SpecPolicyConfig {
    bool   mtp_sure = false;           // STRATA_NC_MTP_SURE=1
    double mtp_sure_alpha = 0.55;      // STRATA_NC_MTP_SURE_ALPHA (blend weight on raw p_raw vs ema_acc[d])
    int    mtp_sure_rest_streak = 3;   // STRATA_NC_MTP_SURE_REST_STREAK
    int    mtp_sure_rest_max = 8;      // STRATA_NC_MTP_SURE_REST_MAX
    double mtp_sure_margin = 1.00;     // STRATA_NC_MTP_SURE_MARGIN (throughput ratio hurdle)
    bool   lookup_policy = false;      // STRATA_NC_LOOKUP_POLICY=1
    double lookup_margin = 1.00;       // STRATA_NC_LOOKUP_POLICY_MARGIN

    static SpecPolicyConfig from_env() noexcept {
        SpecPolicyConfig c;
        if (const char* v = std::getenv("STRATA_NC_MTP_SURE"))
            c.mtp_sure = (std::atoi(v) != 0);
        if (const char* v = std::getenv("STRATA_NC_MTP_SURE_ALPHA"))
            c.mtp_sure_alpha = std::clamp(std::strtod(v, nullptr), 0.0, 1.0);
        if (const char* v = std::getenv("STRATA_NC_MTP_SURE_REST_STREAK"))
            c.mtp_sure_rest_streak = std::clamp(std::atoi(v), 1, 32);
        if (const char* v = std::getenv("STRATA_NC_MTP_SURE_REST_MAX"))
            c.mtp_sure_rest_max = std::clamp(std::atoi(v), 1, 64);
        if (const char* v = std::getenv("STRATA_NC_MTP_SURE_MARGIN"))
            c.mtp_sure_margin = std::clamp(std::strtod(v, nullptr), 0.5, 2.0);
        if (const char* v = std::getenv("STRATA_NC_LOOKUP_POLICY"))
            c.lookup_policy = (std::atoi(v) != 0);
        if (const char* v = std::getenv("STRATA_NC_LOOKUP_POLICY_MARGIN"))
            c.lookup_margin = std::clamp(std::strtod(v, nullptr), 0.5, 2.0);
        return c;
    }
};

struct SpecPolicyState {
    static constexpr int kMaxDraft = 5;
    static constexpr int kMaxVlen  = 6;  // index 1..5 valid (Vlen = 1 + n_draft)

    // Calibrated per-draft-position acceptance probability EMAs (0..4).
    double ema_acc[kMaxDraft] = {0.72, 0.55, 0.42, 0.35, 0.30};
    // Measured per-draft wall-clock cost (1-layer blk.40 + draft lm_head).
    double ema_draft_ms = 2.8;
    // Measured trunk verify window wall-clock cost indexed by Vlen (1..5).
    double ema_ver_ms[kMaxVlen] = {18.0, 18.0, 21.5, 25.0, 28.5, 32.0};
    // Per-length lookup acceptance fraction E[accepted] / take for take in [1..5].
    double ema_lookup_acc_rate[kMaxVlen] = {0.0, 0.85, 0.72, 0.62, 0.54, 0.48};

    // d=0 rest cooldown state (prevents wasting drafts on low-accept prose/topic shifts).
    int rest_steps = 0;
    int miss_streak = 0;

    // Telemetry counters for clean A/B inspection.
    uint64_t rest_skips = 0;
    uint64_t sure_stops = 0;
    uint64_t lookup_allowed = 0;
    uint64_t lookup_gated_out = 0;

    // Keep cost EMAs warm across turns; only clear transient rest streak on reset.
    void on_reset() noexcept {
        rest_steps = 0;
        miss_streak = 0;
    }

    // Call right before d=0 in MTP draft loop. Returns true if d=0 should be skipped.
    bool should_skip_draft_d0(const SpecPolicyConfig& cfg) noexcept {
        if (!cfg.mtp_sure) return false;
        if (rest_steps > 0) {
            --rest_steps;
            ++rest_skips;
            return true;
        }
        return false;
    }

    // Call right after drafting token `d` (0-indexed) with raw prob `p_raw` in [0, 1].
    // Updates `cum_p_cal` and `exp_acc` for drafts 0..d, then returns whether offering
    // draft `d+1` improves expected tokens/ms over stopping at `d`.
    bool should_continue_draft(const SpecPolicyConfig& cfg, int d, double p_raw,
                               double& cum_p_cal, double& exp_acc) noexcept {
        if (!cfg.mtp_sure || d < 0 || d >= kMaxDraft - 1) return true;
        const double pr = std::clamp(p_raw, 0.0, 1.0);
        const double p_cal = std::clamp(cfg.mtp_sure_alpha * pr +
                                        (1.0 - cfg.mtp_sure_alpha) * ema_acc[d], 0.0, 1.0);
        cum_p_cal *= p_cal;
        exp_acc += cum_p_cal;

        const int cur_k = d + 1;
        const int nxt_k = d + 2;
        if (nxt_k + 1 >= kMaxVlen) return false;

        // Expected marginal acceptance of draft `d+1` using its prior EMA.
        const double exp_next = exp_acc + cum_p_cal * ema_acc[d + 1];
        const double t_cur = std::max(0.1, ema_ver_ms[cur_k + 1] + (double)cur_k * ema_draft_ms);
        const double t_nxt = std::max(0.1, ema_ver_ms[nxt_k + 1] + (double)nxt_k * ema_draft_ms);
        const double t_base = std::max(0.1, ema_ver_ms[1]);

        const double rate_cur = (1.0 + exp_acc) / t_cur;
        const double rate_nxt = (1.0 + exp_next) / t_nxt;
        const double rate_base = cfg.mtp_sure_margin / t_base;
        if (rate_nxt > rate_cur && rate_nxt > rate_base) {
            return true;
        }
        ++sure_stops;
        return false;
    }

    // Item 1.6 cost gate for --lookup / SAM bypass. Returns true if taking `take`
    // lookup draft tokens beats Vlen=1 exact decode in expected tokens/ms.
    bool should_use_lookup(const SpecPolicyConfig& cfg, int take) noexcept {
        if (!cfg.lookup_policy) return true;
        const int k = std::clamp(take, 1, kMaxVlen - 2);
        const double exp_acc = std::clamp((double)k * ema_lookup_acc_rate[k], 0.0, (double)k);
        const double t_spec = std::max(0.1, ema_ver_ms[k + 1]);
        const double t_base = std::max(0.1, ema_ver_ms[1]);
        const bool ok = ((1.0 + exp_acc) / t_spec) > (cfg.lookup_margin / t_base);
        if (ok) ++lookup_allowed;
        else ++lookup_gated_out;
        return ok;
    }

    // Call once after exact trunk verify completes (even when n_draft == 0 during rest,
    // so ema_ver_ms[1] stays freshly calibrated!).
    void observe_step(const SpecPolicyConfig& cfg,
                      bool used_lookup, int n_draft, int n_neural_draft,
                      int chain_ext_n, int accepted,
                      double draft_ms, double verify_ms) noexcept {
        constexpr double kRhoTime = 0.08;
        constexpr double kRhoAcc  = 0.10;
        const int vlen = std::clamp(1 + n_draft, 1, kMaxVlen - 1);
        if (verify_ms > 0.1 && verify_ms < 2000.0) {
            ema_ver_ms[vlen] += kRhoTime * (verify_ms - ema_ver_ms[vlen]);
        }
        if (n_draft <= 0) return;

        if (used_lookup) {
            const int k = std::clamp(n_draft, 1, kMaxVlen - 1);
            const double rate = std::clamp((double)accepted / (double)k, 0.0, 1.0);
            ema_lookup_acc_rate[k] += kRhoAcc * (rate - ema_lookup_acc_rate[k]);
            return;
        }

        if (n_neural_draft > 0) {
            if (draft_ms > 0.05 && draft_ms < 500.0) {
                const double per_d = draft_ms / (double)n_neural_draft;
                ema_draft_ms += kRhoTime * (per_d - ema_draft_ms);
            }
            // Right-censored survival update: only update slots that were actually verified!
            const int limit = std::min(n_neural_draft - 1, accepted);
            for (int d = 0; d <= limit && d < kMaxDraft; ++d) {
                const double hit = (d < accepted) ? 1.0 : 0.0;
                ema_acc[d] += kRhoAcc * (hit - ema_acc[d]);
            }
            if (accepted == 0) {
                ++miss_streak;
                if (miss_streak >= cfg.mtp_sure_rest_streak) {
                    rest_steps = std::min(cfg.mtp_sure_rest_max, miss_streak);
                }
            } else {
                miss_streak = 0;
            }
        }
        if (chain_ext_n > 0) {
            const int ext_acc = std::max(0, accepted - n_neural_draft);
            const int k = std::clamp(chain_ext_n, 1, kMaxVlen - 1);
            const double rate = std::clamp((double)ext_acc / (double)k, 0.0, 1.0);
            ema_lookup_acc_rate[k] += kRhoAcc * (rate - ema_lookup_acc_rate[k]);
        }
    }
};

}  // namespace strata::nemochonk::spec_policy
