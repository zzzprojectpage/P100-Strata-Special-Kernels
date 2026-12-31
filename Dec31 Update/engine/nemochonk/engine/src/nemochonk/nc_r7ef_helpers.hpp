#pragma once
// ============================================================================
// r7ef_helpers.hpp — Items R7e (Packed 2 MiB DSA KV Head) + R7f (EAGLE-3 Mixed)
//
// Strictly [KL=0] lossless:
//   - R7e eliminates 2 MiB VMM rounding waste across 9 DSA layers at init=2048
//     (54.0 MiB -> 24.0 MiB = +30.0 MiB = +9 permanent hot slabs!).
//   - R7f keeps outlier-heavy mtp_linear (55.4x) + shared_experts.w2 (27.6x)
//     in Q8_P while quantizing smooth wq/wk/wv/wo/sh_w1 to Q4_P (target verifies
//     every draft via Leviathan rejection -> 100% KL=0!).
// ============================================================================

#include <cstdint>
#include <cstdlib>

namespace r7ef {

static inline bool kv_pack_vmm_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_KV_PACK_VMM");
        return v ? (std::atoi(v) != 0) : false;
    }();
    return on;
}

// Compute exact packed head layout for N_LAYERS (9) DSA caches at 2048 tokens:
//   k[l] = 1.0 MiB, v[l] = 1.0 MiB -> (k[l], v[l]) share 1 x 2 MiB slab (0 waste!)
//   idx_k[l] = 0.5 MiB -> 4 layers share 1 x 2 MiB slab (9 -> 3 x 2 MiB slabs!)
// Total for 9 layers: 9*2 + 3*2 = 24.0 MiB (vs 27*2 = 54.0 MiB -> saves 30.0 MiB!).
struct PackedKvLayout {
    size_t total_bytes = 0;
    size_t k_off[16]   = {};
    size_t v_off[16]   = {};
    size_t idx_off[16] = {};
    int    pack_tokens = 0;
    bool   valid       = false;
};

static inline PackedKvLayout compute_packed_kv_layout(
    int n_layers, int pack_tokens, int head_dim, int dsa_head_dim, uint64_t gran = 2ULL << 20) {
    PackedKvLayout L;
    if (n_layers <= 0 || n_layers > 16 || pack_tokens <= 0 || gran == 0) return L;
    const size_t kv_b  = (size_t)pack_tokens * (size_t)head_dim * 2u;
    const size_t idx_b = (size_t)pack_tokens * (size_t)dsa_head_dim * 2u;
    if (kv_b == 0 || idx_b == 0 || (kv_b & 255u) != 0 || (idx_b & 255u) != 0) return L;
    // Pack K+V pairs and idx_k slices densely, rounding up only once to gran!
    size_t off = 0;
    for (int i = 0; i < n_layers; ++i) {
        L.k_off[i] = off; off += kv_b;
        L.v_off[i] = off; off += kv_b;
    }
    for (int i = 0; i < n_layers; ++i) {
        L.idx_off[i] = off; off += idx_b;
    }
    L.total_bytes = (off + (size_t)gran - 1u) & ~((size_t)gran - 1u);
    L.pack_tokens = pack_tokens;
    L.valid = true;
    return L;
}

// Outlier-aware EAGLE-3 precision policy (matches nc_engine.cu:4601-4669)
//   mixed=0: legacy (uses STRATA_NC_EAGLE3_Q8)
//   mixed=1: fc=Q8_P, all 7 other dense=Q4_P (existing)
//   mixed=2: fc=Q6_P, all 7 other dense=Q4_P (existing)
//   mixed=3: mtp_linear+sh_w2+fc=Q8_P, smooth (wq/wk/wv/wo/sh_w1)=Q4_P (-18.75 MiB, +5.9 slabs)
//   mixed=4: mtp_linear+sh_w2=Q8_P, fc=Q6_P, smooth=Q4_P               (-25.50 MiB, +8.0 slabs)
//   mixed=5: mtp_linear+sh_w2=Q8_P, fc=Q4_P, smooth=Q4_P               (-32.25 MiB, +10.1 slabs)
struct Eagle3PrecPolicy {
    bool dense_q8;     // wq, wk, wv, wo, sh_w1 (and fused qkv key)
    bool outlier_q8;   // mtp_linear (55.4x crest), shared_experts.w2 (27.6x crest)
    int  fc_bits;      // 8, 6, or 4 for mtp_fc_3tap
};

static inline Eagle3PrecPolicy resolve_eagle3_policy(int e3_mixed, bool e3_q8) {
    if (e3_mixed == 3) return {false, true, 8};
    if (e3_mixed == 4) return {false, true, 6};
    if (e3_mixed == 5) return {false, true, 4};
    if (e3_mixed == 2) return {false, false, 6};
    if (e3_mixed == 1) return {false, false, 8};
    return {e3_q8, e3_q8, e3_q8 ? 8 : 4};
}

} // namespace r7ef
