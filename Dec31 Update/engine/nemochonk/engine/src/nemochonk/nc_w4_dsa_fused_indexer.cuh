#pragma once
// Wave 4 Item 4.2 — Fused Tiled Lightning Indexer (Eliminates d_H, d_win_scores, AND d_kh HBM2!)
// Env modes:
//   STRATA_NC_DSA_IDX_PF=3 -> [KL=0]   FP32-dot fused tiled kernel (eliminates 16/32 GiB d_H + 8/16 GiB win!)
//   STRATA_NC_DSA_IDX_PF=4 -> [Tier A] HFMA2-dot + FP32 ReLU/sum fused tiled kernel (-60..90 ms/chunk @ 128K!)
//
// Design:
//   - Block: 256 threads (16x16 logical grid).
//   - Tile:  BM keys x BN queries, each thread owns TM x TN (key x query) outputs.
//   - Loops sequentially over h = 0..IH-1 keeping keys k[BM][D] resident in smem across ALL heads
//     (so idx_k_cache is read from HBM2 ONCE per BN query tile instead of 4x!).
//   - Applies exact tie-safe ordered-u32 running threshold (d_run_min_u32[t]) directly in registers
//     and compacts survivors via warp-aggregated __ballot_sync + __popc into (cand_idx, cand_val).
//   - WRITE_WIN=true handles j0==0 (is_first) or overflow fallback without a separate kernel!

#include "nc_w4_idx_k_fp16.cuh"

namespace strata::nemochonk::w4 {

__device__ __forceinline__ uint32_t w4_float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// P5-6 K5-1: Vectorized BF16->FP16 converter matching inline [-65504, 65504] clamp (KL=0 vs IDX_PF=4).
__global__ void __launch_bounds__(256)
k_dsa_pf_bf16_to_f16_clamped(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n8) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n8) return;
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(in) + i);
    const float2 f0 = w4_bf162_to_f32x2(bv.x), f1 = w4_bf162_to_f32x2(bv.y);
    const float2 f2 = w4_bf162_to_f32x2(bv.z), f3 = w4_bf162_to_f32x2(bv.w);
    auto cl = [](float x) -> float { return fminf(fmaxf(x, -65504.0f), 65504.0f); };
    const __half2 h0 = __floats2half2_rn(cl(f0.x), cl(f0.y));
    const __half2 h1 = __floats2half2_rn(cl(f1.x), cl(f1.y));
    const __half2 h2 = __floats2half2_rn(cl(f2.x), cl(f2.y));
    const __half2 h3 = __floats2half2_rn(cl(f3.x), cl(f3.y));
    uint4 o;
    memcpy(&o.x, &h0, 4); memcpy(&o.y, &h1, 4); memcpy(&o.z, &h2, 4); memcpy(&o.w, &h3, 4);
    reinterpret_cast<uint4*>(out)[i] = o;
}

// Template parameters:
//   USE_H2       : false = FP32 dot (IDX_PF=3, KL=0), true = HFMA2 dot (IDX_PF=4, Tier A)
//   IDX_K_IS_F16 : true = native __half idx_k_cache (Item 4.1), false = __nv_bfloat16
//   IH           : 4 (NemoChonk-Nano-95B live dsa_n_heads)
//   BM, BN       : keys/CTA, queries/CTA (tested: 32x32 TM=2,TN=2 and 64x64 TM=4,TN=4)
//   WRITE_WIN    : true writes full win_scores[t*jc + j], false applies d_run_min_u32 threshold filter
//   CHECK_OV     : true skips CTAs whose BN queries all have overflow==0
//   Q_IS_F16     : true reads pre-clamped FP16 q_idx directly (eliminates 2048x redundant BF16->F16 clamp!)
template <bool USE_H2, bool IDX_K_IS_F16, int IH, int BM, int BN, int TM, int TN, bool WRITE_WIN, bool CHECK_OV = false, bool Q_IS_F16 = false>
__global__ void __launch_bounds__(256, (USE_H2 && BM == 64 && BN == 64 && IH == 4) ? 3 : 2)
k_dsa_pf_fused_relu_thresh(
    const void* __restrict__ q_idx,             // [T_total, IH, 128] (__half if Q_IS_F16 else __nv_bfloat16)
    const __nv_bfloat16* __restrict__ w_idx,    // [T_total, IH]
    const void* __restrict__ idx_k_cache,       // [max_kv, 128] (__half or __nv_bfloat16)
    const uint32_t* __restrict__ run_min_u32,   // [tc] (may be null when WRITE_WIN=true)
    float* __restrict__ win_scores,             // [tc, jc] (used when WRITE_WIN=true)
    int32_t* __restrict__ cand_idx,             // [tc, topk]
    float* __restrict__ cand_val,               // [tc, topk]
    uint32_t* __restrict__ cand_cnt,            // [tc]
    uint32_t* __restrict__ overflow,            // [tc]
    int j0, int jc, int t0, int tc, int pos_start, int topk, float w_scale) {
    static_assert((BM / TM) * (BN / TN) == 256, "Must match 256 threads/CTA");
    constexpr int D = 128;
    constexpr int BK = 32;
    const int tid = threadIdx.x;
    const int ty  = tid >> 4; // 0..15 (query tile row)
    const int tx  = tid & 15; // 0..15 (key tile col)
    const int j_cta = blockIdx.x * BM;
    const int t_cta = blockIdx.y * BN;
    const int n_j = min(BM, jc - j_cta);
    const int n_t = min(BN, tc - t_cta);
    if (n_j <= 0 || n_t <= 0) return;
    // (CHECK_OV moved below smem decl to reuse s_w[0][0] and keep static smem <= 21,760 B on sm_60!)

    // Shared memory (P5-6 K5-1: drop unused +1 pad on s_q for USE_H2 -> 21,760 B exact = 85x256 B -> 3 CTAs/SM on sm_60!):
    //   USE_H2=true : s_k[BM][65] (16,640 B @ BM=64) + s_q[16][BN] (4,096 B) + s_w[BN][4] (1,024 B) = 21,760 B!
    //   USE_H2=false: s_k_f[BK][BM+1] float (4.2..8.3 KiB), s_q_f[BK][BN+1] float (4.2..8.3 KiB)
    using SmemElem = typename std::conditional<USE_H2, __half2, float>::type;
    constexpr int SK_COLS = USE_H2 ? (D / 2) : BK;
    constexpr int SQ_ROWS = USE_H2 ? (BK / 2) : BK;
    constexpr int SQ_COLS = USE_H2 ? BN : (BN + 1);
    __shared__ SmemElem s_k[USE_H2 ? BM : SK_COLS][USE_H2 ? (D / 2 + 1) : (BM + 1)];
    __shared__ SmemElem s_q[SQ_ROWS][SQ_COLS];
    __shared__ float    s_w[BN][IH];
    if constexpr (CHECK_OV) {
        volatile uint32_t* s_any_ov = reinterpret_cast<volatile uint32_t*>(&s_w[0][0]);
        if (tid == 0) *s_any_ov = 0u;
        __syncthreads();
        if (tid < n_t && __ldg(overflow + t_cta + tid) != 0u) *s_any_ov = 1u;
        __syncthreads();
        if (*s_any_ov == 0u) return;
        __syncthreads();
    }

    // Load weights [n_t, IH] once.
    for (int i = tid; i < BN * IH; i += 256) {
        const int tl = i / IH, h = i - tl * IH;
        s_w[tl][h] = (tl < n_t)
            ? (w4_bf16_to_f32(__ldg(w_idx + (int64_t)(t0 + t_cta + tl) * IH + h)) * w_scale)
            : 0.0f;
    }

    // For USE_H2=true, stage ALL D=128 of BM keys in smem ONCE across all IH heads!
    if constexpr (USE_H2) {
        constexpr int F16_PAIRS = D / 2; // 64 half2 per key
        for (int idx = tid; idx < BM * F16_PAIRS; idx += 256) {
            const int jl = idx / F16_PAIRS;
            const int d2 = idx - jl * F16_PAIRS;
            if (jl < n_j) {
                const int64_t g_off = (int64_t)(j0 + j_cta + jl) * D + d2 * 2;
                if constexpr (IDX_K_IS_F16) {
                    const __half2* kp = reinterpret_cast<const __half2*>(static_cast<const __half*>(idx_k_cache) + g_off);
                    s_k[jl][d2] = __ldg(kp);
                } else {
                    const uint32_t pair = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const __nv_bfloat16*>(idx_k_cache) + g_off));
                    const float2 f = w4_bf162_to_f32x2(pair);
                    s_k[jl][d2] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0f), 65504.0f),
                                                    fminf(fmaxf(f.y, -65504.0f), 65504.0f));
                }
            } else {
                s_k[jl][d2] = __float2half2_rn(0.0f);
            }
        }
    }
    __syncthreads();

    float score[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            score[i][j] = 0.0f;

    // Loop over indexer heads h = 0..IH-1.
    for (int h = 0; h < IH; ++h) {
        if constexpr (USE_H2) {
            __half2 dot[TM][TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    dot[i][j] = __float2half2_rn(0.0f);

            for (int k0 = 0; k0 < D; k0 += BK) {
                const int k2_0 = k0 >> 1;
                constexpr int SQ2 = BK / 2; // 16 half2
                for (int idx = tid; idx < BN * SQ2; idx += 256) {
                    const int tl = idx / SQ2;
                    const int d2 = idx - tl * SQ2;
                    if (tl < n_t) {
                        const int64_t qo = ((int64_t)(t0 + t_cta + tl) * IH + h) * D + k0 + d2 * 2;
                        if constexpr (Q_IS_F16) {
                            s_q[d2][tl] = __ldg(reinterpret_cast<const __half2*>(static_cast<const __half*>(q_idx) + qo));
                        } else {
                            const uint32_t pair = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const __nv_bfloat16*>(q_idx) + qo));
                            const float2 f = w4_bf162_to_f32x2(pair);
                            s_q[d2][tl] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0f), 65504.0f),
                                                            fminf(fmaxf(f.y, -65504.0f), 65504.0f));
                        }
                    } else {
                        s_q[d2][tl] = __float2half2_rn(0.0f);
                    }
                }
                __syncthreads();

                #pragma unroll
                for (int d2 = 0; d2 < SQ2; ++d2) {
                    __half2 kr[TM], qr[TN];
                    #pragma unroll
                    for (int i = 0; i < TM; ++i) kr[i] = s_k[tx * TM + i][k2_0 + d2];
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) qr[j] = s_q[d2][ty * TN + j];
                    #pragma unroll
                    for (int i = 0; i < TM; ++i)
                        #pragma unroll
                        for (int j = 0; j < TN; ++j)
                            dot[i][j] = __hfma2(kr[i], qr[j], dot[i][j]);
                }
                __syncthreads();
            }

            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const float wt = s_w[ty * TN + j][h];
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const float2 df = __half22float2(dot[i][j]);
                    const float d_sum = df.x + df.y;
                    score[i][j] = fmaf(wt, fmaxf(0.0f, d_sum), score[i][j]);
                }
            }
        } else {
            // Exact FP32 dot path (STRATA_NC_DSA_IDX_PF=3, KL=0).
            float dot[TM][TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    dot[i][j] = 0.0f;

            for (int k0 = 0; k0 < D; k0 += BK) {
                for (int idx = tid; idx < BM * BK; idx += 256) {
                    const int jl = idx / BK;
                    const int dk = idx - jl * BK;
                    if (jl < n_j) {
                        const int64_t go = (int64_t)(j0 + j_cta + jl) * D + k0 + dk;
                        if constexpr (IDX_K_IS_F16) {
                            s_k[dk][jl] = __half2float(__ldg(static_cast<const __half*>(idx_k_cache) + go));
                        } else {
                            s_k[dk][jl] = w4_bf16_to_f32(__ldg(static_cast<const __nv_bfloat16*>(idx_k_cache) + go));
                        }
                    } else {
                        s_k[dk][jl] = 0.0f;
                    }
                }
                for (int idx = tid; idx < BN * BK; idx += 256) {
                    const int tl = idx / BK;
                    const int dk = idx - tl * BK;
                    if (tl < n_t) {
                        const int64_t qo = ((int64_t)(t0 + t_cta + tl) * IH + h) * D + k0 + dk;
                        s_q[dk][tl] = w4_bf16_to_f32(__ldg(static_cast<const __nv_bfloat16*>(q_idx) + qo));
                    } else {
                        s_q[dk][tl] = 0.0f;
                    }
                }
                __syncthreads();

                #pragma unroll
                for (int dk = 0; dk < BK; ++dk) {
                    float kr[TM], qr[TN];
                    #pragma unroll
                    for (int i = 0; i < TM; ++i) kr[i] = s_k[dk][tx * TM + i];
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) qr[j] = s_q[dk][ty * TN + j];
                    #pragma unroll
                    for (int i = 0; i < TM; ++i)
                        #pragma unroll
                        for (int j = 0; j < TN; ++j)
                            dot[i][j] = fmaf(kr[i], qr[j], dot[i][j]);
                }
                __syncthreads();
            }

            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const float wt = s_w[ty * TN + j][h];
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    score[i][j] = fmaf(wt, fmaxf(0.0f, dot[i][j]), score[i][j]);
                }
            }
        }
    }

    // Epilogue: causal mask + direct write OR single-atomic half-warp aggregated compaction!
    // P5-6 K5-1: Aggregate all TM keys sharing the same tl into 1 atomicAdd (4x fewer atomics + fast skip!).
    const int lane = tid & 31;
    const uint32_t half_mask = (lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int tl = t_cta + ty * TN + j;
        const bool t_valid = (tl < t_cta + n_t);
        const int max_gj = pos_start + t0 + tl;
        const uint32_t tau = (WRITE_WIN || !t_valid) ? 0u : __ldg(run_min_u32 + tl);

        if constexpr (WRITE_WIN) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int jl = j_cta + tx * TM + i;
                const int gj = j0 + jl;
                if (t_valid && jl < jc) {
                    win_scores[(int64_t)tl * jc + jl] = (gj <= max_gj) ? score[i][j] : -3.402823466e+38f;
                }
            }
        } else {
            bool keep[TM];
            uint32_t mask[TM];
            uint32_t any_mask = 0u;
            uint32_t tot_cnt = 0u;
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int jl = j_cta + tx * TM + i;
                const int gj = j0 + jl;
                const bool valid = t_valid && (jl < jc) && (gj <= max_gj);
                keep[i] = valid && (w4_float_to_ordered_u32(score[i][j]) >= tau);
                mask[i] = __ballot_sync(0xFFFFFFFFu, keep[i]) & half_mask;
                any_mask |= mask[i];
                tot_cnt += (uint32_t)__popc(mask[i]);
            }
            if (any_mask && t_valid) {
                const int leader = __ffs(any_mask) - 1;
                uint32_t base = 0u;
                if (lane == leader) base = atomicAdd(&cand_cnt[tl], tot_cnt);
                base = __shfl_sync(half_mask, base, leader);
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    if (keep[i]) {
                        const int gj = j0 + j_cta + tx * TM + i;
                        const uint32_t pos = base + (uint32_t)__popc(mask[i] & lane_lt_mask);
                        if ((int)pos < topk) {
                            const int64_t out_i = (int64_t)tl * topk + pos;
                            cand_idx[out_i] = gj;
                            cand_val[out_i] = score[i][j];
                        } else {
                            overflow[tl] = 1u;
                        }
                    }
                    base += (uint32_t)__popc(mask[i]);
                }
            }
        }
    }
}

} // namespace strata::nemochonk::w4
