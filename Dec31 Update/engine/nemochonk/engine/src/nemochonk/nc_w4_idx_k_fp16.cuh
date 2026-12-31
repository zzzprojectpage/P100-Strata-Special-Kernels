#pragma once
// Wave 4 Item 4.1 — Native FP16 idx_k_cache Storage (STRATA_NC_IDX_K_FP16=0)
// Eliminates:
//   - Prefill: k_dsa_pf_bf16_to_f16 on idx_k_cache + 4.0 MiB d_kh scratch (0.5/1.0 GiB @ 128K/256K)
//   - Decode:  16x BF16->F32 + 8x F32x2->H2 per key in k_dsa_idx_scores_h2_8lane_pers* (~40-45% fewer ALU ops!)
// Zero extra VRAM (256 B/tok unchanged). Exact match to existing sm_60 FP16 compute for |x| in [6.1e-5, 65504].
// NCKC snapshot note: skip NCKC on idx_k (only 20% of KV bytes) via 1-bit is_fp16 header flag,
// OR convert via k_dsa_idx_k_f16_to_bf16 / bf16_to_f16 on spill/restore (zero disk format change!).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace strata::nemochonk::w4 {

struct alignas(16) W4DsaMeta {
    int32_t  pos_start;
    int32_t  score_stride;
    uint64_t tree_mask_packed;
};

__device__ __forceinline__ float w4_bf16_to_f32(__nv_bfloat16 x) {
    uint16_t raw; memcpy(&raw, &x, 2);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
}
__device__ __forceinline__ float2 w4_bf162_to_f32x2(uint32_t pair_bits) {
    float2 r;
    r.x = __uint_as_float((pair_bits & 0xFFFFu) << 16);
    r.y = __uint_as_float(pair_bits & 0xFFFF0000u);
    return r;
}
__device__ __forceinline__ __half w4_f32_to_f16_clamped(float y) {
    return __float2half_rn(fminf(fmaxf(y, -65504.0f), 65504.0f));
}

// Persistent 8-lane sm_60 HFMA2 scorer reading native __half idx_k_cache directly (ZERO key conversion ops!).
template <int MT, int WPB, int IH, bool USE_TREE, bool USE_PTR>
__global__ void __launch_bounds__(WPB * 32)
k_dsa_idx_scores_h2_8lane_pers_f16k(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __half* __restrict__ idx_k_cache_f16,
    float* __restrict__ scores,
    int pos_start_arg,
    int score_stride_arg,
    uint64_t tree_mask_arg,
    const W4DsaMeta* __restrict__ d_meta,
    float w_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int pos_start      = USE_PTR ? __ldg(&d_meta->pos_start)    : pos_start_arg;
    const int score_stride   = USE_PTR ? __ldg(&d_meta->score_stride) : score_stride_arg;
    const uint64_t tree_mask = USE_PTR ? __ldg(&d_meta->tree_mask_packed) : tree_mask_arg;

    constexpr int KEYS_PER_STEP = WPB * 4;
    const int tid = threadIdx.x, hw = tid >> 3, slane = tid & 7;
    __shared__ __half2 s_q[MT][IH][8][8];
    __shared__ float   s_w[MT][IH];

    for (int i = tid; i < MT * IH * 16; i += WPB * 32) {
        int t = i / (IH * 16), rem = i - t * (IH * 16), h = rem >> 4, v = rem & 15;
        uint4 qb = __ldg(reinterpret_cast<const uint4*>(q_idx + (int64_t)(t * IH + h) * 128) + v);
        float2 f0 = w4_bf162_to_f32x2(qb.x), f1 = w4_bf162_to_f32x2(qb.y);
        float2 f2 = w4_bf162_to_f32x2(qb.z), f3 = w4_bf162_to_f32x2(qb.w);
        int sl = v & 7, p = (v >> 3) * 4;
        s_q[t][h][p + 0][sl] = __floats2half2_rn(f0.x, f0.y);
        s_q[t][h][p + 1][sl] = __floats2half2_rn(f1.x, f1.y);
        s_q[t][h][p + 2][sl] = __floats2half2_rn(f2.x, f2.y);
        s_q[t][h][p + 3][sl] = __floats2half2_rn(f3.x, f3.y);
    }
    if (tid < MT * IH) {
        int t = tid / IH, h = tid - t * IH;
        s_w[t][h] = w4_bf16_to_f32(__ldg(w_idx + t * IH + h)) * w_scale;
    }
    __syncthreads();

    const int max_j = pos_start + MT;
    const int stride = gridDim.x * KEYS_PER_STEP;
    for (int j0 = blockIdx.x * KEYS_PER_STEP; j0 < max_j; j0 += stride) {
        const int j = j0 + hw;
        if (j >= max_j) break;
        // Native FP16 load: 2x uint4 -> 8x __half2 directly (ZERO BF16->F32->F16 conversion ops!).
        const uint4* kp = reinterpret_cast<const uint4*>(idx_k_cache_f16 + (int64_t)j * 128);
        const uint4 kb0 = __ldg(kp + slane);
        const uint4 kb1 = __ldg(kp + slane + 8);
        const __half2* kh0 = reinterpret_cast<const __half2*>(&kb0);
        const __half2* kh1 = reinterpret_cast<const __half2*>(&kb1);

        float total[MT];
        #pragma unroll
        for (int t = 0; t < MT; ++t) total[t] = 0.0f;

        #pragma unroll
        for (int h = 0; h < IH; ++h) {
            #pragma unroll
            for (int t = 0; t < MT; ++t) {
                __half2 a = __hmul2(s_q[t][h][0][slane], kh0[0]);
                a = __hfma2(s_q[t][h][1][slane], kh0[1], a);
                a = __hfma2(s_q[t][h][2][slane], kh0[2], a);
                a = __hfma2(s_q[t][h][3][slane], kh0[3], a);
                a = __hfma2(s_q[t][h][4][slane], kh1[0], a);
                a = __hfma2(s_q[t][h][5][slane], kh1[1], a);
                a = __hfma2(s_q[t][h][6][slane], kh1[2], a);
                a = __hfma2(s_q[t][h][7][slane], kh1[3], a);
                float2 af = __half22float2(a);
                float dot = af.x + af.y;
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                if (slane == 0) total[t] = fmaf(s_w[t][h], fmaxf(0.0f, dot), total[t]);
            }
        }
        if (slane == 0 && j < score_stride) {
            #pragma unroll
            for (int t = 0; t < MT; ++t) {
                bool vis;
                if constexpr (USE_TREE) {
                    const uint8_t mt = (uint8_t)((tree_mask >> (t * 8)) & 0xFFu);
                    vis = (j < pos_start) || ((j - pos_start) < MT && ((mt >> (j - pos_start)) & 1u));
                } else {
                    vis = (j <= pos_start + t);
                }
                scores[(int64_t)t * score_stride + j] = vis ? total[t] : -3.402823466e+38f;
            }
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache_f16; (void)scores;
    (void)pos_start_arg; (void)score_stride_arg; (void)tree_mask_arg; (void)d_meta; (void)w_scale;
#endif
}

// Conversion helpers for NCKC backward-compatible park/restore (0 disk format churn option!).
__global__ void __launch_bounds__(256)
k_dsa_idx_k_f16_to_bf16(const __half* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(__half2float(__ldg(src + i)));
}
__global__ void __launch_bounds__(256)
k_dsa_idx_k_bf16_to_f16(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = w4_f32_to_f16_clamped(w4_bf16_to_f32(__ldg(src + i)));
}

inline bool env_idx_k_fp16() {
    static const bool v = [] {
        const char* s = std::getenv("STRATA_NC_IDX_K_FP16");
        return s ? (std::atoi(s) != 0) : false;
    }();
    return v;
}

} // namespace strata::nemochonk::w4
