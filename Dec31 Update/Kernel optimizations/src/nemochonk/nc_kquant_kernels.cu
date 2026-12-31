#include <cfloat>
// engine/src/nemochonk/nc_kquant_kernels.cu - Clean-room roofline CUDA DP4A K-quant (Q4_K/Q6_K/Q5_K/Q3_K/Q8_0/F16/F32)
// dense GEMV, prefill dequant, and MoE batched/grouped kernels for Mistral 5 NemoChonk (sm_75..sm_120, 0 register spills).
#include "nc_kernels.cuh"
#include "nc_iq_tables.hpp"
#include "strata/kernels/dp4a.hpp"

#include <algorithm>
#include <cstdio>
#include <type_traits>

namespace strata::nemochonk {

namespace {

__device__ __forceinline__ float kq_bf16_to_f32(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(x);
#else
    unsigned short raw;
    memcpy(&raw, &x, sizeof(raw));
    unsigned int bits = ((unsigned int)raw) << 16;
    return __uint_as_float(bits);
#endif
}

__device__ __forceinline__ __nv_bfloat16 kq_f32_to_bf16(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __float2bfloat16(x);
#else
    unsigned int bits = __float_as_uint(x);
    unsigned int lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    unsigned short raw = (unsigned short)(bits >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, sizeof(out));
    return out;
#endif
}

__device__ __forceinline__ float kq_clamped_relu2(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x / clamp_scale);
    c = kq_bf16_to_f32(kq_f32_to_bf16(c));
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float kq_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ int kq_warp_sum_i32(int v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float kq_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    return __ldg(reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ float ld_f16_f32(const uint8_t* p) {
    return __half2float(__ushort_as_half(ld_u16(p)));
}

// 2-byte aligned uint32 load (safe for 210B Q6_K, 110B Q3_K, 34B Q8_0 odd blocks)
__device__ __forceinline__ uint32_t ld_u32_a2(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)__ldg(h) | ((uint32_t)__ldg(h + 1) << 16);
}

// Signed (x - 32) across all 4 bytes where each input byte is in 0..63
__device__ __forceinline__ int bias32_bytes(uint32_t x) {
    const uint32_t mk = (~x) & 0x20202020u;
    return (int)((x & 0x1F1F1F1Fu) | (mk * 7u));
}

// =====================================================================    }
// 1. Warp-cooperative BF16 -> Decode Activation Image (Q8_1: q[K], d[K/32], s[K/32])
//    1 warp per 32-element block -> 0 local arrays, 0 spills, 100% coalesced!
// ============================================================================
__global__ void __launch_bounds__(128, 8)
k_quant_bf16_to_act_img(const __nv_bfloat16* __restrict__ x,
                        uint8_t* __restrict__ act_img,
                        int M, int K, size_t col_bytes, size_t dsz) {
    const int nb = K >> 5;
    const int blk_idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk_idx >= M * nb) return;

    const int t = blk_idx / nb;
    const int b = blk_idx - t * nb;
    const float v = kq_bf16_to_f32(x[(int64_t)t * K + (b << 5) + lane]);
    const float amax = kq_warp_max(fabsf(v));
    const bool live = amax >= 1e-30f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const float r = fminf(127.0f, fmaxf(-127.0f, v * id));
    const int q = __float2int_rn(r);
    const int sum_q = kq_warp_sum_i32(q);

    uint8_t* xc = act_img + (size_t)t * col_bytes;
    reinterpret_cast<int8_t*>(xc)[(b << 5) + lane] = (int8_t)q;
    if (lane == 0) {
        const float d = live ? (amax / 127.0f) : 0.0f;
        reinterpret_cast<float*>(xc + K)[b] = d;
        reinterpret_cast<float*>(xc + K + dsz)[b] = d * (float)sum_q;
    }
}

// ============================================================================
template <bool Smem, typename T>
__device__ __forceinline__ T kq_ld_act(const T* p) {
    if constexpr (Smem) return *p;
    else return __ldg(p);
}

// 2. Core Warp Row-Dot Primitives (Q4_K, Q6_K, Q5_K, Q3_K, Q8_0)
//    All guaranteed 0 register spills across sm_75..sm_120!
// ============================================================================

// Q4_K (144 B / 256w, 16-byte aligned superblocks): 4 superblocks/warp-iter, LDG.E.128!
template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q4k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K, size_t dsz,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int hf  = (lane >> 2) & 1;
    const int g   = lane & 3;
    const uint32_t sh = (uint32_t)(g & 1) * 16u;
    const bool hi = (g >= 2);
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
        const int sb = sb0 + sbl;
        if (sb < nsb) {
            uint4 qv[R];
            float dsc0[R], dsc1[R], mm0[R], mm1[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)144 * sb;
                const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
                qv[r] = __ldg(reinterpret_cast<const uint4*>(p + 16 + 32 * g + 16 * hf));
                const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
                const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
                const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
                const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
                dsc0[r] = d * (float)(scp & 0xFFu);
                dsc1[r] = d * (float)((scp >> 8) & 0xFFu);
                mm0[r]  = (hf == 0) ? (dmin * (float)(mnp & 0xFFu)) : 0.0f;
                mm1[r]  = (hf == 0) ? (dmin * (float)((mnp >> 8) & 0xFFu)) : 0.0f;
            }
            const size_t blk = (size_t)8 * sb + 2 * g;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float2 ds = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + 4 * blk));
                    const float2 ss = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + dsz + 4 * blk));
                    const int4 qa = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 16 * hf));
                    const int4 qb = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 32 + 16 * hf));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int i0 = STRATA_DP4A((int)(qv[r].x & 0x0F0F0F0Fu), qa.x, 0);
                        i0 = STRATA_DP4A((int)(qv[r].y & 0x0F0F0F0Fu), qa.y, i0);
                        i0 = STRATA_DP4A((int)(qv[r].z & 0x0F0F0F0Fu), qa.z, i0);
                        i0 = STRATA_DP4A((int)(qv[r].w & 0x0F0F0F0Fu), qa.w, i0);
                        int i1 = STRATA_DP4A((int)((qv[r].x >> 4) & 0x0F0F0F0Fu), qb.x, 0);
                        i1 = STRATA_DP4A((int)((qv[r].y >> 4) & 0x0F0F0F0Fu), qb.y, i1);
                        i1 = STRATA_DP4A((int)((qv[r].z >> 4) & 0x0F0F0F0Fu), qb.z, i1);
                        i1 = STRATA_DP4A((int)((qv[r].w >> 4) & 0x0F0F0F0Fu), qb.w, i1);
                        float a = acc[r][j];
                        a = fmaf((float)i0, dsc0[r] * ds.x, a);
                        a = fmaf(-mm0[r], ss.x, a);
                        a = fmaf((float)i1, dsc1[r] * ds.y, a);
                        a = fmaf(-mm1[r], ss.y, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

// Q5_K (176 B / 256w, 16-byte aligned superblocks): 4 superblocks/warp-iter, LDG.E.128!
template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q5k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K, size_t dsz,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int hf  = (lane >> 2) & 1;
    const int g   = lane & 3;
    const uint32_t sh = (uint32_t)(g & 1) * 16u;
    const bool hi = (g >= 2);
    const int hb0 = 2 * g;
    const int hb1 = 2 * g + 1;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
        const int sb = sb0 + sbl;
        if (sb < nsb) {
            uint4 qv[R], qh[R];
            float dsc0[R], dsc1[R], mm0[R], mm1[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)176 * sb;
                const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
                qh[r] = __ldg(reinterpret_cast<const uint4*>(p + 16 + 16 * hf));
                qv[r] = __ldg(reinterpret_cast<const uint4*>(p + 48 + 32 * g + 16 * hf));
                const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
                const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
                const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
                const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
                dsc0[r] = d * (float)(scp & 0xFFu);
                dsc1[r] = d * (float)((scp >> 8) & 0xFFu);
                mm0[r]  = (hf == 0) ? (dmin * (float)(mnp & 0xFFu)) : 0.0f;
                mm1[r]  = (hf == 0) ? (dmin * (float)((mnp >> 8) & 0xFFu)) : 0.0f;
            }
            const size_t blk = (size_t)8 * sb + 2 * g;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float2 ds = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + 4 * blk));
                    const float2 ss = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + dsz + 4 * blk));
                    const int4 qa = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 16 * hf));
                    const int4 qb = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 32 + 16 * hf));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int i0 = STRATA_DP4A((int)((qv[r].x & 0x0F0F0F0Fu) | (((qh[r].x >> hb0) & 0x01010101u) << 4)), qa.x, 0);
                        i0 = STRATA_DP4A((int)((qv[r].y & 0x0F0F0F0Fu) | (((qh[r].y >> hb0) & 0x01010101u) << 4)), qa.y, i0);
                        i0 = STRATA_DP4A((int)((qv[r].z & 0x0F0F0F0Fu) | (((qh[r].z >> hb0) & 0x01010101u) << 4)), qa.z, i0);
                        i0 = STRATA_DP4A((int)((qv[r].w & 0x0F0F0F0Fu) | (((qh[r].w >> hb0) & 0x01010101u) << 4)), qa.w, i0);
                        int i1 = STRATA_DP4A((int)(((qv[r].x >> 4) & 0x0F0F0F0Fu) | (((qh[r].x >> hb1) & 0x01010101u) << 4)), qb.x, 0);
                        i1 = STRATA_DP4A((int)(((qv[r].y >> 4) & 0x0F0F0F0Fu) | (((qh[r].y >> hb1) & 0x01010101u) << 4)), qb.y, i1);
                        i1 = STRATA_DP4A((int)(((qv[r].z >> 4) & 0x0F0F0F0Fu) | (((qh[r].z >> hb1) & 0x01010101u) << 4)), qb.z, i1);
                        i1 = STRATA_DP4A((int)(((qv[r].w >> 4) & 0x0F0F0F0Fu) | (((qh[r].w >> hb1) & 0x01010101u) << 4)), qb.w, i1);
                        float a = acc[r][j];
                        a = fmaf((float)i0, dsc0[r] * ds.x, a);
                        a = fmaf(-mm0[r], ss.x, a);
                        a = fmaf((float)i1, dsc1[r] * ds.y, a);
                        a = fmaf(-mm1[r], ss.y, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

// Q6_K (210 B / 256w, 2-byte aligned): 2 superblocks/warp-iter, branchless bias32_bytes!
template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q6k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int h   = lane >> 4;
    const int u   = lane & 15;
    const int n   = u >> 3;
    const int up  = u & 7;
    const int sub = up >> 2;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
        const int sb = sb0 + h;
        if (sb < nsb) {
            int qv[R][4], sc[R][4];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)210 * sb;
                const uint32_t qla = ld_u32_a2(p + 64 * n + 4 * up);
                const uint32_t qlb = ld_u32_a2(p + 64 * n + 32 + 4 * up);
                const uint32_t qh  = ld_u32_a2(p + 128 + 32 * n + 4 * up);
                d[r] = ld_f16_f32(p + 208);
                qv[r][0] = bias32_bytes((qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
                qv[r][1] = bias32_bytes((qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
                qv[r][2] = bias32_bytes(((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
                qv[r][3] = bias32_bytes(((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sc[r][k] = (int)(int8_t)__ldg(p + 192 + 8 * n + 2 * k + sub);
                }
            }
            const size_t blk = (size_t)8 * sb + 4 * n;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float4 da = kq_ld_act<Smem>(reinterpret_cast<const float4*>(xc + K + 4 * blk));
                    const int aq0 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 0) + 4 * up));
                    const int aq1 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 1) + 4 * up));
                    const int aq2 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 2) + 4 * up));
                    const int aq3 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 3) + 4 * up));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float a = acc[r][j];
                        a = fmaf((float)(sc[r][0] * STRATA_DP4A(qv[r][0], aq0, 0)), d[r] * da.x, a);
                        a = fmaf((float)(sc[r][1] * STRATA_DP4A(qv[r][1], aq1, 0)), d[r] * da.y, a);
                        a = fmaf((float)(sc[r][2] * STRATA_DP4A(qv[r][2], aq2, 0)), d[r] * da.z, a);
                        a = fmaf((float)(sc[r][3] * STRATA_DP4A(qv[r][3], aq3, 0)), d[r] * da.w, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

// Q3_K (110 B / 256w, 2-byte aligned): 2 superblocks/warp-iter, branchless 3-bit signed decode!
template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q3k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int h   = lane >> 4;
    const int u   = lane & 15;
    const int n   = u >> 3;
    const int up  = u & 7;
    const int sub = up >> 2;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
        const int sb = sb0 + h;
        if (sb < nsb) {
            int qv[R][4], sc[R][4];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)110 * sb;
                const uint32_t hmw = ld_u32_a2(p + 4 * up);
                const uint32_t qsw = ld_u32_a2(p + 32 + 32 * n + 4 * up);
                d[r] = ld_f16_f32(p + 108);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t lo2 = (qsw >> (2 * k)) & 0x03030303u;
                    const uint32_t hb  = (hmw >> (4 * n + k)) & 0x01010101u;
                    qv[r][k] = (int)(lo2 | (((~hb) & 0x01010101u) * 0xFCu));
                    const int t = 8 * n + 2 * k + sub;
                    const uint8_t sb_lo = __ldg(p + 96 + (t & 7));
                    const uint8_t sb_hi = __ldg(p + 104 + (t & 3));
                    const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
                    const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
                    sc[r][k] = (lo4 | (hi2 << 4)) - 32;
                }
            }
            const size_t blk = (size_t)8 * sb + 4 * n;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float4 da = kq_ld_act<Smem>(reinterpret_cast<const float4*>(xc + K + 4 * blk));
                    const int aq0 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 0) + 4 * up));
                    const int aq1 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 1) + 4 * up));
                    const int aq2 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 2) + 4 * up));
                    const int aq3 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 3) + 4 * up));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float a = acc[r][j];
                        a = fmaf((float)(sc[r][0] * STRATA_DP4A(qv[r][0], aq0, 0)), d[r] * da.x, a);
                        a = fmaf((float)(sc[r][1] * STRATA_DP4A(qv[r][1], aq1, 0)), d[r] * da.y, a);
                        a = fmaf((float)(sc[r][2] * STRATA_DP4A(qv[r][2], aq2, 0)), d[r] * da.z, a);
                        a = fmaf((float)(sc[r][3] * STRATA_DP4A(qv[r][3], aq3, 0)), d[r] * da.w, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

// Q8_0 (34 B / 32w, 2-byte aligned): 16 blocks/warp-iter!
template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q8_0(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int bl = lane >> 1;
    const int hf = lane & 1;
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            uint32_t w0[R], w1[R], w2[R], w3[R];
            float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)34 * b;
                dw[r] = ld_f16_f32(p);
                const uint8_t* q = p + 2 + 16 * hf;
                w0[r] = ld_u32_a2(q + 0);
                w1[r] = ld_u32_a2(q + 4);
                w2[r] = ld_u32_a2(q + 8);
                w3[r] = ld_u32_a2(q + 12);
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xc + K + 4 * b));
                    const int4 a4 = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * b + 16 * hf));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = STRATA_DP4A((int)w0[r], a4.x, 0);
                        isum = STRATA_DP4A((int)w1[r], a4.y, isum);
                        isum = STRATA_DP4A((int)w2[r], a4.z, isum);
                        isum = STRATA_DP4A((int)w3[r], a4.w, isum);
                        acc[r][j] = fmaf((float)isum, dw[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ int iq_pack4_signed(uint32_t g, uint8_t signs4) {
    int out = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int v = (int)((g >> (8 * k)) & 0xFFu);
        if (signs4 & (1u << k)) v = -v;
        out |= (v & 0xFF) << (8 * k);
    }
    return out;
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq2xxs(const uint8_t* const (&wr)[R], int nsb,
                                                const uint8_t* xb, size_t cs, int K, size_t dsz,
                                                int nc, int lane, float (&acc)[R][NC]) {
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 66u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint32_t aux0 = ld_u32_a2(wr[r] + base + 2u + (size_t)ib32 * 8u);
            const uint32_t aux1 = ld_u32_a2(wr[r] + base + 6u + (size_t)ib32 * 8u);
            db[r] = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
            const uint64_t grid = iq::c_iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
            const uint8_t signs = iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
            w_lo[r] = iq_pack4_signed((uint32_t)grid, signs & 0xFu);
            w_hi[r] = iq_pack4_signed((uint32_t)(grid >> 32), (signs >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq2xs(const uint8_t* const (&wr)[R], int nsb,
                                               const uint8_t* xb, size_t cs, int K, size_t dsz,
                                               int nc, int lane, float (&acc)[R][NC]) {
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 74u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint16_t q16 = ld_u16(wr[r] + base + 2u + (size_t)(ib32 * 4 + l) * 2u);
            const uint8_t scb = __ldg(wr[r] + base + 66u + (size_t)ib32);
            const uint8_t sc4 = (l < 2) ? (scb & 0xFu) : (scb >> 4);
            db[r] = d * (0.5f + (float)sc4) * 0.25f;
            const uint64_t grid = iq::c_iq2xs_grid[q16 & 511u];
            const uint8_t signs = iq::c_ksigns_iq2xs[q16 >> 9];
            w_lo[r] = iq_pack4_signed((uint32_t)grid, signs & 0xFu);
            w_hi[r] = iq_pack4_signed((uint32_t)(grid >> 32), (signs >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq3xxs(const uint8_t* const (&wr)[R], int nsb,
                                                const uint8_t* xb, size_t cs, int K, size_t dsz,
                                                int nc, int lane, float (&acc)[R][NC]) {
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 98u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint32_t g0 = iq::c_iq3xxs_grid[__ldg(wr[r] + base + 2u + (size_t)ib32 * 8u + (size_t)(2 * l))];
            const uint32_t g1 = iq::c_iq3xxs_grid[__ldg(wr[r] + base + 2u + (size_t)ib32 * 8u + (size_t)(2 * l + 1))];
            const uint32_t aux1 = ld_u32_a2(wr[r] + base + 66u + (size_t)ib32 * 4u);
            db[r] = d * (0.5f + (float)(aux1 >> 28)) * 0.5f;
            const uint8_t signs = iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
            w_lo[r] = iq_pack4_signed(g0, signs & 0xFu);
            w_hi[r] = iq_pack4_signed(g1, (signs >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q2k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K, size_t dsz,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int n    = ib32 >> 2;
    const int shift = (ib32 & 3) * 2;
    const int hf   = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (ib32 << 5) + (l << 3);

    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 84u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R], sc4[R], m4[R];
        float d[R], dmin[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r]    = ld_f16_f32(wr[r] + base + 80u);
            dmin[r] = ld_f16_f32(wr[r] + base + 82u);
            const uint8_t scb = __ldg(wr[r] + base + (size_t)(2 * ib32 + hf));
            sc4[r] = (int)(scb & 0xFu);
            m4[r]  = (int)(scb >> 4);
            const uint8_t* qp = wr[r] + base + 16u + (size_t)(32 * n + hf * 16 + sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                wl |= (int)((__ldg(qp + k)     >> shift) & 3u) << (8 * k);
                wh |= (int)((__ldg(qp + 4 + k) >> shift) & 3u) << (8 * k);
            }
            w_lo[r] = wl;
            w_hi[r] = wh;
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = STRATA_DP4A(0x01010101, a_lo, 0);
                sa = STRATA_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    const float term = d[r] * (float)(sc4[r] * isum) - dmin[r] * (float)(m4[r] * sa);
                    acc[r][j] = fmaf(da, term, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq2s(const uint8_t* const (&wr)[R], int nsb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 82u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint8_t q0 = __ldg(wr[r] + base + 2u + (size_t)(ib32 * 4 + l));
            const uint8_t qh = __ldg(wr[r] + base + 66u + (size_t)ib32);
            const uint32_t gidx = (uint32_t)q0 | (((uint32_t)(qh >> (2 * l)) & 3u) << 8);
            const uint64_t grid = iq::c_iq2s_grid[gidx];
            const uint8_t sbyte = __ldg(wr[r] + base + 34u + (size_t)(ib32 * 4 + l));
            const uint8_t scb = __ldg(wr[r] + base + 74u + (size_t)ib32);
            db[r] = d * (0.5f + (float)((l < 2) ? (scb & 0xFu) : (scb >> 4))) * 0.25f;
            w_lo[r] = iq_pack4_signed((uint32_t)grid, sbyte & 0xFu);
            w_hi[r] = iq_pack4_signed((uint32_t)(grid >> 32), (sbyte >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq3s(const uint8_t* const (&wr)[R], int nsb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 110u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint8_t qh = __ldg(wr[r] + base + 66u + (size_t)ib32);
            const uint32_t i0 = (uint32_t)__ldg(wr[r] + base + 2u + (size_t)(ib32 * 8 + 2 * l))     | (((uint32_t)(qh >> (2 * l))     & 1u) << 8);
            const uint32_t i1 = (uint32_t)__ldg(wr[r] + base + 2u + (size_t)(ib32 * 8 + 2 * l + 1)) | (((uint32_t)(qh >> (2 * l + 1)) & 1u) << 8);
            const uint32_t g0 = iq::c_iq3s_grid[i0];
            const uint32_t g1 = iq::c_iq3s_grid[i1];
            const uint8_t sbyte = __ldg(wr[r] + base + 74u + (size_t)(ib32 * 4 + l));
            const uint8_t scb = __ldg(wr[r] + base + 106u + (size_t)(ib32 >> 1));
            const uint8_t sc4 = (ib32 & 1) ? (scb >> 4) : (scb & 0xFu);
            db[r] = d * (1.0f + 2.0f * (float)sc4);
            w_lo[r] = iq_pack4_signed(g0, sbyte & 0xFu);
            w_hi[r] = iq_pack4_signed(g1, (sbyte >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq4nl(const uint8_t* const (&wr)[R], int nb,
                                               const uint8_t* xb, size_t cs, int K, size_t dsz,
                                               int nc, int lane, float (&acc)[R][NC]) {
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 18u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r] = ld_f16_f32(wr[r] + base);
            const uint8_t* qp = wr[r] + base + 2u + (size_t)(sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint8_t b0 = __ldg(qp + k);
                const uint8_t b1 = __ldg(qp + 4 + k);
                const int8_t v0 = iq::c_kvalues_iq4nl[hi_nib ? (b0 >> 4) : (b0 & 15u)];
                const int8_t v1 = iq::c_kvalues_iq4nl[hi_nib ? (b1 >> 4) : (b1 & 15u)];
                wl |= ((int)(uint8_t)v0) << (8 * k);
                wh |= ((int)(uint8_t)v1) << (8 * k);
            }
            w_lo[r] = wl;
            w_hi[r] = wh;
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, d[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq4xs(const uint8_t* const (&wr)[R], int nsb,
                                               const uint8_t* xb, size_t cs, int K, size_t dsz,
                                               int nc, int lane, float (&acc)[R][NC]) {
    const int ib = lane >> 2;
    const int l  = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (ib << 5) + (hi_nib << 4) + (sub8 << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 136u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib) * 4u;

        int w_lo[R], w_hi[R];
        float dl[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint16_t sh = ld_u16(wr[r] + base + 2u);
            const uint8_t sl_b = __ldg(wr[r] + base + 4u + (size_t)(ib >> 1));
            const int ls = ((sl_b >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
            dl[r] = d * (float)(ls - 32);
            const uint8_t* qp = wr[r] + base + 8u + (size_t)(ib * 16 + sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint8_t b0 = __ldg(qp + k);
                const uint8_t b1 = __ldg(qp + 4 + k);
                const int8_t v0 = iq::c_kvalues_iq4nl[hi_nib ? (b0 >> 4) : (b0 & 15u)];
                const int8_t v1 = iq::c_kvalues_iq4nl[hi_nib ? (b1 >> 4) : (b1 & 15u)];
                wl |= ((int)(uint8_t)v0) << (8 * k);
                wh |= ((int)(uint8_t)v1) << (8 * k);
            }
            w_lo[r] = wl;
            w_hi[r] = wh;
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, dl[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq1s(const uint8_t* const (&wr)[R], int nsb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 50u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float dl[R], delta[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint16_t qhv = ld_u16(wr[r] + base + 34u + (size_t)(ib32 * 2));
            dl[r]    = d * (float)(2 * ((qhv >> 12) & 7u) + 1);
            delta[r] = (qhv & 0x8000u) ? -0.125f : 0.125f;
            const uint32_t gidx = (uint32_t)__ldg(wr[r] + base + 2u + (size_t)(ib32 * 4 + l)) | (((uint32_t)(qhv >> (3 * l)) & 7u) << 8);
            const uint64_t gp = iq::c_iq1s_grid[gidx];
            w_lo[r] = (int)(uint32_t)gp;
            w_hi[r] = (int)(uint32_t)(gp >> 32);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = STRATA_DP4A(0x01010101, a_lo, 0);
                sa = STRATA_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(dl[r] * da, (float)isum + delta[r] * (float)sa, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq1m(const uint8_t* const (&wr)[R], int nsb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int ib = lane >> 2;
    const int l  = lane & 3;
    const int hf = l >> 1;
    const int q_off = (ib << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 56u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib) * 4u;

        int w_lo[R], w_hi[R];
        float dl[R], delta[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint16_t sc0 = ld_u16(wr[r] + base + 48u);
            const uint16_t sc1 = ld_u16(wr[r] + base + 50u);
            const uint16_t sc2 = ld_u16(wr[r] + base + 52u);
            const uint16_t sc3 = ld_u16(wr[r] + base + 54u);
            const uint16_t scale_u16 = (uint16_t)((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                                                  ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            const float d = __half2float(__ushort_as_half(scale_u16));
            const uint16_t sc_pair = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
            const uint16_t sc_ib = (uint16_t)(sc_pair >> (6 * (ib & 1)));
            const int sc3b = hf ? ((sc_ib >> 3) & 7u) : (sc_ib & 7u);
            dl[r] = d * (float)(2 * sc3b + 1);
            const uint8_t qhb = __ldg(wr[r] + base + 32u + (size_t)(2 * ib + hf));
            const uint8_t qsb = __ldg(wr[r] + base + (size_t)(4 * ib + l));
            const uint32_t gidx = (uint32_t)qsb | (((uint32_t)qhb << ((l & 1) ? 4 : 8)) & 0x700u);
            delta[r] = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
            const uint64_t gp = iq::c_iq1s_grid[gidx];
            w_lo[r] = (int)(uint32_t)gp;
            w_hi[r] = (int)(uint32_t)(gp >> 32);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = STRATA_DP4A(0x01010101, a_lo, 0);
                sa = STRATA_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(dl[r] * da, (float)isum + delta[r] * (float)sa, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q4_0(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 18u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r] = ld_f16_f32(wr[r] + base);
            const uint8_t* qp = wr[r] + base + 2u + (size_t)(sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint8_t b0 = __ldg(qp + k), b1 = __ldg(qp + 4 + k);
                const int v0 = (int)(hi_nib ? (b0 >> 4) : (b0 & 15u)) - 8;
                const int v1 = (int)(hi_nib ? (b1 >> 4) : (b1 & 15u)) - 8;
                wl |= (v0 & 0xFF) << (8 * k);
                wh |= (v1 & 0xFF) << (8 * k);
            }
            w_lo[r] = wl; w_hi[r] = wh;
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, d[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q4_1(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 20u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R], mn[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r]  = ld_f16_f32(wr[r] + base);
            mn[r] = ld_f16_f32(wr[r] + base + 2u);
            const uint8_t* qp = wr[r] + base + 4u + (size_t)(sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint8_t b0 = __ldg(qp + k), b1 = __ldg(qp + 4 + k);
                const int v0 = (int)(hi_nib ? (b0 >> 4) : (b0 & 15u));
                const int v1 = (int)(hi_nib ? (b1 >> 4) : (b1 & 15u));
                wl |= v0 << (8 * k);
                wh |= v1 << (8 * k);
            }
            w_lo[r] = wl; w_hi[r] = wh;
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = STRATA_DP4A(0x01010101, a_lo, 0);
                sa = STRATA_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(da, d[r] * (float)isum + mn[r] * (float)sa, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q5_0(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 22u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r] = ld_f16_f32(wr[r] + base);
            const uint32_t qh = ld_u32_a2(wr[r] + base + 2u);
            const uint8_t* qp = wr[r] + base + 6u + (size_t)(sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j0 = sub8 * 8 + k, j1 = j0 + 4;
                const uint8_t b0 = __ldg(qp + k), b1 = __ldg(qp + 4 + k);
                const int q0 = hi_nib ? ((b0 >> 4) | ((qh >> (j0 + 12)) & 0x10u)) : ((b0 & 15u) | (((qh >> j0) << 4) & 0x10u));
                const int q1 = hi_nib ? ((b1 >> 4) | ((qh >> (j1 + 12)) & 0x10u)) : ((b1 & 15u) | (((qh >> j1) << 4) & 0x10u));
                wl |= ((q0 - 16) & 0xFF) << (8 * k);
                wh |= ((q1 - 16) & 0xFF) << (8 * k);
            }
            w_lo[r] = wl; w_hi[r] = wh;
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, d[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q5_1(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 24u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R], mn[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r]  = ld_f16_f32(wr[r] + base);
            mn[r] = ld_f16_f32(wr[r] + base + 2u);
            const uint32_t qh = ld_u32_a2(wr[r] + base + 4u);
            const uint8_t* qp = wr[r] + base + 8u + (size_t)(sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j0 = sub8 * 8 + k, j1 = j0 + 4;
                const uint8_t b0 = __ldg(qp + k), b1 = __ldg(qp + 4 + k);
                const int q0 = hi_nib ? ((b0 >> 4) | ((qh >> (j0 + 12)) & 0x10u)) : ((b0 & 15u) | (((qh >> j0) << 4) & 0x10u));
                const int q1 = hi_nib ? ((b1 >> 4) | ((qh >> (j1 + 12)) & 0x10u)) : ((b1 & 15u) | (((qh >> j1) << 4) & 0x10u));
                wl |= q0 << (8 * k);
                wh |= q1 << (8 * k);
            }
            w_lo[r] = wl; w_hi[r] = wh;
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = STRATA_DP4A(0x01010101, a_lo, 0);
                sa = STRATA_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(da, d[r] * (float)isum + mn[r] * (float)sa, acc[r][j]);
                }
            }
        }
    }
}

template <NcQuantType QT, int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_dispatch(const uint8_t* const (&wr)[R], int K, size_t dsz,
                                                  const uint8_t* xb, size_t cs, int nc, int lane,
                                                  float (&acc)[R][NC]) {
    if constexpr (QT == NcQuantType::Q4_K)         warp_dot_q4k<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q6_K)    warp_dot_q6k<NC, R, Smem>(wr, K >> 8, xb, cs, K, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q5_K)    warp_dot_q5k<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q3_K)    warp_dot_q3k<NC, R, Smem>(wr, K >> 8, xb, cs, K, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q2_K)    warp_dot_q2k<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ2_XXS) warp_dot_iq2xxs<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ2_XS)  warp_dot_iq2xs<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ2_S)   warp_dot_iq2s<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ3_XXS) warp_dot_iq3xxs<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ3_S)   warp_dot_iq3s<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ4_NL)  warp_dot_iq4nl<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ4_XS)  warp_dot_iq4xs<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ1_S)   warp_dot_iq1s<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ1_M)   warp_dot_iq1m<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q4_0)    warp_dot_q4_0<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q4_1)    warp_dot_q4_1<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q5_0)    warp_dot_q5_0<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q5_1)    warp_dot_q5_1<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else                                           warp_dot_q8_0<NC, R, Smem>(wr, K >> 5, xb, cs, K, nc, lane, acc);
}

template <NcQuantType QT>
__host__ __device__ constexpr size_t kq_row_bytes_ct(int K) {
    if constexpr (QT == NcQuantType::Q4_K)         return (size_t)(K >> 8) * 144u;
    else if constexpr (QT == NcQuantType::Q6_K)    return (size_t)(K >> 8) * 210u;
    else if constexpr (QT == NcQuantType::Q5_K)    return (size_t)(K >> 8) * 176u;
    else if constexpr (QT == NcQuantType::Q3_K)    return (size_t)(K >> 8) * 110u;
    else if constexpr (QT == NcQuantType::Q2_K)    return (size_t)(K >> 8) * 84u;
    else if constexpr (QT == NcQuantType::IQ2_XXS) return (size_t)(K >> 8) * 66u;
    else if constexpr (QT == NcQuantType::IQ2_XS)  return (size_t)(K >> 8) * 74u;
    else if constexpr (QT == NcQuantType::IQ2_S)   return (size_t)(K >> 8) * 82u;
    else if constexpr (QT == NcQuantType::IQ3_XXS) return (size_t)(K >> 8) * 98u;
    else if constexpr (QT == NcQuantType::IQ3_S)   return (size_t)(K >> 8) * 110u;
    else if constexpr (QT == NcQuantType::IQ4_NL)  return (size_t)(K >> 5) * 18u;
    else if constexpr (QT == NcQuantType::IQ4_XS)  return (size_t)(K >> 8) * 136u;
    else if constexpr (QT == NcQuantType::IQ1_S)   return (size_t)(K >> 8) * 50u;
    else if constexpr (QT == NcQuantType::IQ1_M)   return (size_t)(K >> 8) * 56u;
    else if constexpr (QT == NcQuantType::Q4_0)    return (size_t)(K >> 5) * 18u;
    else if constexpr (QT == NcQuantType::Q4_1)    return (size_t)(K >> 5) * 20u;
    else if constexpr (QT == NcQuantType::Q5_0)    return (size_t)(K >> 5) * 22u;
    else if constexpr (QT == NcQuantType::Q5_1)    return (size_t)(K >> 5) * 24u;
    else                                           return (size_t)(K >> 5) * 34u;
}

// ============================================================================
// 3. Dense K-Quant GEMV Kernels (M=1 specialized & M=2..4, BF16 or FP32 out)
// ============================================================================
template <NcQuantType QT, int NC, int R, typename OutT, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 4)
k_kquant_gemv(const uint8_t* __restrict__ W,
              const uint8_t* __restrict__ act_img,
              OutT* __restrict__ C,
              int M, int N, int K, size_t col_bytes, size_t dsz) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * WPB + warp_id) * R;
    if (row0 >= N) return;

    const size_t rb = kq_row_bytes_ct<QT>(K);
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        wr[r] = W + (size_t)rr * rb;
    }

    float acc[R][NC];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    warp_dot_dispatch<QT, NC, R>(wr, K, dsz, act_img, col_bytes, M, lane, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < M) acc[r][j] = kq_warp_sum(acc[r][j]);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                #pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < M) {
                        if constexpr (sizeof(OutT) == 4) {
                            C[(int64_t)j * N + row] = acc[r][j];
                        } else {
                            C[(int64_t)j * N + row] = kq_f32_to_bf16(acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

// Vectorized F16 GEMV for M <= 6 (R=2 rows per warp, compile-time MC/WPB dispatch; WPB=2 fills 56 SMs on N=512 router!)
template <typename OutT, int MC, int R, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 4)
k_f16_gemv_vec_t(const __nv_bfloat16* __restrict__ A,
                 const __half* __restrict__ W,
                 OutT* __restrict__ C, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * WPB + warp_id) * R;
    if (row0 >= N) return;
    const int K8 = K >> 3;
    const uint4* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        wr[r] = (row < N) ? reinterpret_cast<const uint4*>(W + (int64_t)row * K) : nullptr;
    }
    float acc[R][MC];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
    }
    for (int i = lane; i < K8; i += 32) {
        float2 w0[R], w1[R], w2[R], w3[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (wr[r]) {
                uint4 wv = __ldg(wr[r] + i);
                const __half2* wh = reinterpret_cast<const __half2*>(&wv);
                w0[r] = __half22float2(wh[0]); w1[r] = __half22float2(wh[1]);
                w2[r] = __half22float2(wh[2]); w3[r] = __half22float2(wh[3]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + i);
            const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&av);
            const float a0 = kq_bf16_to_f32(ab[0]), a1 = kq_bf16_to_f32(ab[1]);
            const float a2 = kq_bf16_to_f32(ab[2]), a3 = kq_bf16_to_f32(ab[3]);
            const float a4 = kq_bf16_to_f32(ab[4]), a5 = kq_bf16_to_f32(ab[5]);
            const float a6 = kq_bf16_to_f32(ab[6]), a7 = kq_bf16_to_f32(ab[7]);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (wr[r]) {
                    float s = acc[r][m];
                    s = fmaf(a0, w0[r].x, s); s = fmaf(a1, w0[r].y, s);
                    s = fmaf(a2, w1[r].x, s); s = fmaf(a3, w1[r].y, s);
                    s = fmaf(a4, w2[r].x, s); s = fmaf(a5, w2[r].y, s);
                    s = fmaf(a6, w3[r].x, s); s = fmaf(a7, w3[r].y, s);
                    acc[r][m] = s;
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row < N) {
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                float s = kq_warp_sum(acc[r][m]);
                if (lane == 0) {
                    if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                    else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
                }
            }
        }
    }
}

template <typename OutT>
static void launch_f16_gemv_vec(const __nv_bfloat16* A, const __half* W, OutT* C,
                                int mc, int N, int K, cudaStream_t stream) {
    if (N <= 1024 && N >= 256) {
        const int grid2 = (N + 3) / 4;
        switch (mc) {
            case 1: k_f16_gemv_vec_t<OutT, 1, 2, 2><<<grid2, 64, 0, stream>>>(A, W, C, N, K); return;
            case 2: k_f16_gemv_vec_t<OutT, 2, 2, 2><<<grid2, 64, 0, stream>>>(A, W, C, N, K); return;
            case 3: k_f16_gemv_vec_t<OutT, 3, 2, 2><<<grid2, 64, 0, stream>>>(A, W, C, N, K); return;
            case 4: k_f16_gemv_vec_t<OutT, 4, 2, 2><<<grid2, 64, 0, stream>>>(A, W, C, N, K); return;
            case 5: k_f16_gemv_vec_t<OutT, 5, 2, 2><<<grid2, 64, 0, stream>>>(A, W, C, N, K); return;
            default: k_f16_gemv_vec_t<OutT, 6, 2, 2><<<grid2, 64, 0, stream>>>(A, W, C, N, K); return;
        }
    }
    const int grid = (N + 7) / 8;
    switch (mc) {
        case 1: k_f16_gemv_vec_t<OutT, 1, 2, 4><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
        case 2: k_f16_gemv_vec_t<OutT, 2, 2, 4><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
        case 3: k_f16_gemv_vec_t<OutT, 3, 2, 4><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
        case 4: k_f16_gemv_vec_t<OutT, 4, 2, 4><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
        case 5: k_f16_gemv_vec_t<OutT, 5, 2, 4><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
        default: k_f16_gemv_vec_t<OutT, 6, 2, 4><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
    }
}

template <typename OutT, int MC, int R>
__global__ void __launch_bounds__(128, 4)
k_q8_0_gemv_w8a16_t(const __nv_bfloat16* __restrict__ A,
                    const uint8_t* __restrict__ W,
                    OutT* __restrict__ C, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * R;
    if (row0 >= N) return;
    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        wr[r] = (row < N) ? (W + (size_t)row * row_bytes) : nullptr;
    }
    float acc[R][MC];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
    }
    const int bl  = lane >> 2;
    const int sub = lane & 3;
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int b = b0 + bl;
        if (b < nb) {
            float dw[R];
            float wf[R][8];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (wr[r]) {
                    const uint8_t* p = wr[r] + (size_t)34 * b;
                    dw[r] = ld_f16_f32(p);
                    const uint8_t* q = p + 2 + 8 * sub;
                    const uint32_t u0 = ld_u32_a2(q);
                    const uint32_t u1 = ld_u32_a2(q + 4);
                    wf[r][0] = (float)(int8_t)(u0 & 0xFFu);
                    wf[r][1] = (float)(int8_t)((u0 >> 8) & 0xFFu);
                    wf[r][2] = (float)(int8_t)((u0 >> 16) & 0xFFu);
                    wf[r][3] = (float)(int8_t)((u0 >> 24) & 0xFFu);
                    wf[r][4] = (float)(int8_t)(u1 & 0xFFu);
                    wf[r][5] = (float)(int8_t)((u1 >> 8) & 0xFFu);
                    wf[r][6] = (float)(int8_t)((u1 >> 16) & 0xFFu);
                    wf[r][7] = (float)(int8_t)((u1 >> 24) & 0xFFu);
                }
            }
            const int a_vec_idx = (b << 2) + sub;
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + a_vec_idx);
                const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&av);
                const float a0 = kq_bf16_to_f32(ab[0]), a1 = kq_bf16_to_f32(ab[1]);
                const float a2 = kq_bf16_to_f32(ab[2]), a3 = kq_bf16_to_f32(ab[3]);
                const float a4 = kq_bf16_to_f32(ab[4]), a5 = kq_bf16_to_f32(ab[5]);
                const float a6 = kq_bf16_to_f32(ab[6]), a7 = kq_bf16_to_f32(ab[7]);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (wr[r]) {
                        float s = a0 * wf[r][0];
                        s = fmaf(a1, wf[r][1], s);
                        s = fmaf(a2, wf[r][2], s);
                        s = fmaf(a3, wf[r][3], s);
                        s = fmaf(a4, wf[r][4], s);
                        s = fmaf(a5, wf[r][5], s);
                        s = fmaf(a6, wf[r][6], s);
                        s = fmaf(a7, wf[r][7], s);
                        acc[r][m] = fmaf(s, dw[r], acc[r][m]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row < N) {
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                float s = kq_warp_sum(acc[r][m]);
                if (lane == 0) {
                    if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                    else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
                }
            }
        }
    }
}

template <typename OutT>
static void launch_q8_0_gemv_w8a16(const __nv_bfloat16* A, const uint8_t* W, OutT* C,
                                   int mc, int N, int K, cudaStream_t stream) {
    if (mc <= 0) return;
    const int grid = (N + 7) / 8;
    switch (mc) {
        case 1: k_q8_0_gemv_w8a16_t<OutT, 1, 2><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
        case 2: k_q8_0_gemv_w8a16_t<OutT, 2, 2><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
        case 3: k_q8_0_gemv_w8a16_t<OutT, 3, 2><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
        case 4: k_q8_0_gemv_w8a16_t<OutT, 4, 2><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
        case 5: k_q8_0_gemv_w8a16_t<OutT, 5, 2><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
        default: k_q8_0_gemv_w8a16_t<OutT, 6, 2><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
    }
}

// Planar Q8_P W8A16 GEMV: 128-bit uint4 coalesced weight loads (16 int8s/lane) + 256B-aligned planes
template <typename OutT, int MC, int R>
__global__ void __launch_bounds__(128, 8)
k_q8p_gemv_t(const __nv_bfloat16* __restrict__ A,
             const int8_t* __restrict__ qs_base,
             const uint16_t* __restrict__ d_base,
             OutT* __restrict__ C, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * R;
    if (row0 >= N) return;
    const int nb = K >> 5;
    const int8_t* qs_r[R];
    const uint16_t* d_r[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        qs_r[r] = (row < N) ? (qs_base + (size_t)row * K) : nullptr;
        d_r[r]  = (row < N) ? (d_base  + (size_t)row * nb) : nullptr;
    }
    float acc[R][MC];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
    }
    const int bl   = lane >> 1;  // 0..15 blocks per warp iteration (512 elems)
    const int half = lane & 1;   // 0 or 1 (16 elems)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const __half2 bias = __float2half2_rn(1152.0f);
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            const int elem_off = (b << 5) + (half << 4);
            float dw128[R];
            uint4 qv[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (qs_r[r]) {
                    dw128[r] = 128.0f * __half2float(__ushort_as_half(__ldg(d_r[r] + b)));
                    qv[r] = __ldg(reinterpret_cast<const uint4*>(qs_r[r] + elem_off));
                }
            }
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const uint4* ap = reinterpret_cast<const uint4*>(A + (int64_t)m * K + elem_off);
                const uint4 av0 = __ldg(ap);
                const uint4 av1 = __ldg(ap + 1);
                const __nv_bfloat16* ab0 = reinterpret_cast<const __nv_bfloat16*>(&av0);
                const __nv_bfloat16* ab1 = reinterpret_cast<const __nv_bfloat16*>(&av1);
                __half2 ah[8];
                constexpr float inv128 = 1.0f / 128.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    ah[i]     = __floats2half2_rn(kq_bf16_to_f32(ab0[2 * i]) * inv128,
                                                  kq_bf16_to_f32(ab0[2 * i + 1]) * inv128);
                    ah[i + 4] = __floats2half2_rn(kq_bf16_to_f32(ab1[2 * i]) * inv128,
                                                  kq_bf16_to_f32(ab1[2 * i + 1]) * inv128);
                }
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (qs_r[r]) {
                        __half2 s2 = __float2half2_rn(0.0f);
                        const uint32_t words[4] = {qv[r].x, qv[r].y, qv[r].z, qv[r].w};
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const uint32_t ux = words[u] ^ 0x80808080u;
                            const uint32_t h01_u = __byte_perm(ux, 0x64006400u, 0x5150u);
                            const uint32_t h23_u = __byte_perm(ux, 0x64006400u, 0x5352u);
                            const __half2 w01 = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias);
                            const __half2 w23 = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias);
                            s2 = __hfma2(ah[u * 2 + 0], w01, s2);
                            s2 = __hfma2(ah[u * 2 + 1], w23, s2);
                        }
                        const float2 sf = __half22float2(s2);
                        acc[r][m] = fmaf(sf.x + sf.y, dw128[r], acc[r][m]);
                    }
                }
            }
        }
    }
#else
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            const int elem_off = (b << 5) + (half << 4);
            float dw[R];
            float wf[R][16];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (qs_r[r]) {
                    dw[r] = __half2float(__ushort_as_half(__ldg(d_r[r] + b)));
                    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qs_r[r] + elem_off));
                    const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const uint32_t w = words[u];
                        wf[r][u * 4 + 0] = (float)(int8_t)(w & 0xFFu);
                        wf[r][u * 4 + 1] = (float)(int8_t)((w >> 8) & 0xFFu);
                        wf[r][u * 4 + 2] = (float)(int8_t)((w >> 16) & 0xFFu);
                        wf[r][u * 4 + 3] = (float)(int8_t)((w >> 24) & 0xFFu);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const uint4* ap = reinterpret_cast<const uint4*>(A + (int64_t)m * K + elem_off);
                const uint4 av0 = __ldg(ap);
                const uint4 av1 = __ldg(ap + 1);
                const __nv_bfloat16* ab0 = reinterpret_cast<const __nv_bfloat16*>(&av0);
                const __nv_bfloat16* ab1 = reinterpret_cast<const __nv_bfloat16*>(&av1);
                float af[16];
                #pragma unroll
                for (int i = 0; i < 8; ++i) af[i]     = kq_bf16_to_f32(ab0[i]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) af[i + 8] = kq_bf16_to_f32(ab1[i]);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (qs_r[r]) {
                        float s = af[0] * wf[r][0];
                        #pragma unroll
                        for (int i = 1; i < 16; ++i) s = fmaf(af[i], wf[r][i], s);
                        acc[r][m] = fmaf(s, dw[r], acc[r][m]);
                    }
                }
            }
        }
    }
#endif
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row < N) {
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                float s = kq_warp_sum(acc[r][m]);
                if (lane == 0) {
                    if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                    else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
                }
            }
        }
    }
}


// ============================================================================
// Opt sm_60 Planar Q8_P / Q4_P / Q8_P-indexed GEMV (STRATA_NC_Q8P_OPT=1, bit-exact)
// Pre-scales A[M,K] -> __half2 once (avoids N/8 BF16->F32->F16 loops), inverts u-outer/m-inner,
// and drops forced minBlocks=8 so ptxas avoids stalls (~1.47x-1.97x faster at M=2..4!).
// ============================================================================
static inline bool nc_is_sm60_cached(int dev) {
    static int cache[16] = {0}; // 0=unknown, 1=sm60, -1=not
    if (dev < 0 || dev >= 16) return false;
    if (cache[dev] == 0) {
        cudaDeviceProp dp{}; cudaGetDeviceProperties(&dp, dev);
        cache[dev] = (dp.major == 6 && dp.minor == 0) ? 1 : -1;
    }
    return cache[dev] == 1;
}
static inline bool nc_q8p_opt_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_Q8P_OPT");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

static inline int nc_sm_count_cached(int dev) {
    static int cache[16] = {0};
    if (dev < 0 || dev >= 16) return 56;
    if (cache[dev] == 0) {
        cudaDeviceProp dp{}; cudaGetDeviceProperties(&dp, dev);
        cache[dev] = (dp.multiProcessorCount > 0) ? dp.multiProcessorCount : 56;
    }
    return cache[dev];
}

static inline int nc_q8p_blks_sm_cap() noexcept {
    static const int v = [] {
        const char* s = std::getenv("STRATA_NC_Q8P_BLKS_SM");
        int x = (s && *s) ? std::atoi(s) : 5;
        return (x < 1) ? 1 : ((x > 6) ? 6 : x);
    }();
    return v;
}

static inline bool nc_q8p_pers_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_Q8P_PERS");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

__device__ __forceinline__ uint4 kq_bf16x8_to_f16x8_scaled(uint4 v, float sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
    uint4 o;
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
    __half2* h = reinterpret_cast<__half2*>(&o);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(b[i]);
        h[i] = __floats2half2_rn(f.x * sc, f.y * sc);
    }
    return o;
#else
    return v;
#endif
}

// Persistent sm_60 Q8_P / Q4_P / Q8_P-indexed GEMV (STRATA_NC_Q8P_PERS=1, bit-exact vs k_q8p_opt_gemv_t)
// Loads A[MC,K] BF16 -> scaled FP16 ONCE per persistent CTA into shared memory (ZERO k_kq_bf16_to_f16_scaled
// launch, ZERO __syncthreads() in row loop, shared-memory broadcast across warps -> eliminates L1/TEX bottleneck!).
template <typename OutT, int MC, int R, int WPB>
__global__ void __launch_bounds__(WPB * 32)
k_q8p_pers_bf16_t(const __nv_bfloat16* __restrict__ A, const int8_t* __restrict__ qs_base,
                  const uint16_t* __restrict__ d_base, OutT* __restrict__ C, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    extern __shared__ uint4 smem_u4[];
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = K >> 5, K8 = K >> 3;
    const int bl = lane >> 1, half = lane & 1;
    const int n_sub = nb >> 4;
    const float sc = 1.0f / 128.0f;
    for (int i = threadIdx.x; i < K8; i += WPB * 32) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            uint4 bv = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + i);
            smem_u4[m * K8 + i] = kq_bf16x8_to_f16x8_scaled(bv, sc);
        }
    }
    __syncthreads();
    const __half2 bias = __float2half2_rn(1152.0f);
    const int rows_per_blk = WPB * R;
    const int stride = gridDim.x * rows_per_blk;
    for (int row_blk = blockIdx.x * rows_per_blk; row_blk < N; row_blk += stride) {
        const int row0 = row_blk + warp_id * R;
        if (row0 >= N) continue;
        const int8_t* qs_p[R]; const uint16_t* d_p[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int rr = (row0 + r < N) ? (row0 + r) : 0;
            qs_p[r] = qs_base + (size_t)rr * K + (bl << 5) + (half << 4);
            d_p[r]  = d_base  + (size_t)rr * nb + bl;
        }
        float acc[R][MC];
        #pragma unroll
        for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
        #pragma unroll 1
        for (int sub = 0; sub < n_sub; ++sub) {
            const int bs = sub * 16;
            uint4 qv[R]; float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                qv[r] = __ldg(reinterpret_cast<const uint4*>(qs_p[r] + (bs << 5)));
                dw[r] = 128.0f * __half2float(__ushort_as_half(__ldg(d_p[r] + bs)));
            }
            const int aoff = (sub << 6) + (lane << 1);
            __half2 s2[R][MC];
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) s2[r][m] = __float2half2_rn(0.0f);
            if constexpr (MC >= 6) {
                #pragma unroll
                for (int part = 0; part < 2; ++part) {
                    __half2 w01[R][2], w23[R][2];
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const uint32_t ux = (&qv[r].x)[part * 2 + u] ^ 0x80808080u;
                            const uint32_t h01_u = __byte_perm(ux, 0x64006400u, 0x5150u);
                            const uint32_t h23_u = __byte_perm(ux, 0x64006400u, 0x5352u);
                            w01[r][u] = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias);
                            w23[r][u] = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias);
                        }
                    }
                    #pragma unroll
                    for (int m = 0; m < MC; ++m) {
                        __half2 a[4];
                        *reinterpret_cast<uint4*>(&a[0]) = smem_u4[m * K8 + aoff + part];
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            s2[r][m] = __hfma2(a[0], w01[r][0], s2[r][m]);
                            s2[r][m] = __hfma2(a[1], w23[r][0], s2[r][m]);
                            s2[r][m] = __hfma2(a[2], w01[r][1], s2[r][m]);
                            s2[r][m] = __hfma2(a[3], w23[r][1], s2[r][m]);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int part = 0; part < 2; ++part) {
                    __half2 a[MC][4];
                    #pragma unroll
                    for (int m = 0; m < MC; ++m) *reinterpret_cast<uint4*>(&a[m][0]) = smem_u4[m * K8 + aoff + part];
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const uint32_t ux = (&qv[r].x)[part * 2 + u] ^ 0x80808080u;
                            const uint32_t h01_u = __byte_perm(ux, 0x64006400u, 0x5150u);
                            const uint32_t h23_u = __byte_perm(ux, 0x64006400u, 0x5352u);
                            const __half2 w01 = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias);
                            const __half2 w23 = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias);
                            #pragma unroll
                            for (int m = 0; m < MC; ++m) {
                                s2[r][m] = __hfma2(a[m][u * 2 + 0], w01, s2[r][m]);
                                s2[r][m] = __hfma2(a[m][u * 2 + 1], w23, s2[r][m]);
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) {
                float2 sf = __half22float2(s2[r][m]);
                acc[r][m] = fmaf(sf.x + sf.y, dw[r], acc[r][m]);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row0 + r;
            if (row < N) for (int m = 0; m < MC; ++m) {
                float s = kq_warp_sum(acc[r][m]);
                if (lane == 0) {
                    if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                    else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
                }
            }
        }
    }
#endif
}

template <typename OutT, int MC, int R, int WPB>
__global__ void __launch_bounds__(WPB * 32)
k_q4p_pers_bf16_t(const __nv_bfloat16* __restrict__ A, const uint8_t* __restrict__ qs_base,
                  const uint16_t* __restrict__ d_base, OutT* __restrict__ C, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    extern __shared__ uint4 smem_u4[];
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = K >> 5, half_K = K >> 1, K8 = K >> 3;
    const int bl = lane >> 1, half = lane & 1;
    const int n_sub = nb >> 4;
    const float sc = 1.0f / 16.0f;
    for (int i = threadIdx.x; i < K8; i += WPB * 32) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            uint4 bv = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + i);
            smem_u4[m * K8 + i] = kq_bf16x8_to_f16x8_scaled(bv, sc);
        }
    }
    __syncthreads();
    const __half2 bias = __float2half2_rn(1032.0f);
    const int rows_per_blk = WPB * R;
    const int stride = gridDim.x * rows_per_blk;
    for (int row_blk = blockIdx.x * rows_per_blk; row_blk < N; row_blk += stride) {
        const int row0 = row_blk + warp_id * R;
        if (row0 >= N) continue;
        const uint8_t* qs_p[R]; const uint16_t* d_p[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int rr = (row0 + r < N) ? (row0 + r) : 0;
            qs_p[r] = qs_base + (size_t)rr * half_K + (bl << 4) + (half << 3);
            d_p[r]  = d_base  + (size_t)rr * nb + bl;
        }
        float acc[R][MC];
        #pragma unroll
        for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
        #pragma unroll 1
        for (int sub = 0; sub < n_sub; ++sub) {
            const int bs = sub * 16;
            uint2 qv[R]; float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                qv[r] = __ldg(reinterpret_cast<const uint2*>(qs_p[r] + (bs << 4)));
                dw[r] = 16.0f * __half2float(__ushort_as_half(__ldg(d_p[r] + bs)));
            }
            const int aoff = (sub << 6) + (lane << 1);
            __half2 s2[R][MC];
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) s2[r][m] = __float2half2_rn(0.0f);
            if constexpr (MC >= 5) {
                #pragma unroll
                for (int part = 0; part < 2; ++part) {
                    __half2 x00[R], x01[R], x10[R], x11[R];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint32_t w0 = part ? ((qv[r].x >> 4) & 0x0F0F0F0Fu) : (qv[r].x & 0x0F0F0F0Fu);
                        const uint32_t w1 = part ? ((qv[r].y >> 4) & 0x0F0F0F0Fu) : (qv[r].y & 0x0F0F0F0Fu);
                        const uint32_t h00 = __byte_perm(w0, 0x64006400u, 0x5150u);
                        const uint32_t h01 = __byte_perm(w0, 0x64006400u, 0x5352u);
                        const uint32_t h10 = __byte_perm(w1, 0x64006400u, 0x5150u);
                        const uint32_t h11 = __byte_perm(w1, 0x64006400u, 0x5352u);
                        x00[r] = __hsub2(*reinterpret_cast<const __half2*>(&h00), bias);
                        x01[r] = __hsub2(*reinterpret_cast<const __half2*>(&h01), bias);
                        x10[r] = __hsub2(*reinterpret_cast<const __half2*>(&h10), bias);
                        x11[r] = __hsub2(*reinterpret_cast<const __half2*>(&h11), bias);
                    }
                    #pragma unroll
                    for (int m = 0; m < MC; ++m) {
                        __half2 a[4];
                        *reinterpret_cast<uint4*>(&a[0]) = smem_u4[m * K8 + aoff + part];
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            s2[r][m] = __hfma2(a[0], x00[r], s2[r][m]);
                            s2[r][m] = __hfma2(a[1], x01[r], s2[r][m]);
                            s2[r][m] = __hfma2(a[2], x10[r], s2[r][m]);
                            s2[r][m] = __hfma2(a[3], x11[r], s2[r][m]);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int part = 0; part < 2; ++part) {
                    __half2 a[MC][4];
                    #pragma unroll
                    for (int m = 0; m < MC; ++m) *reinterpret_cast<uint4*>(&a[m][0]) = smem_u4[m * K8 + aoff + part];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint32_t w0 = part ? ((qv[r].x >> 4) & 0x0F0F0F0Fu) : (qv[r].x & 0x0F0F0F0Fu);
                        const uint32_t w1 = part ? ((qv[r].y >> 4) & 0x0F0F0F0Fu) : (qv[r].y & 0x0F0F0F0Fu);
                        const uint32_t h00 = __byte_perm(w0, 0x64006400u, 0x5150u);
                        const uint32_t h01 = __byte_perm(w0, 0x64006400u, 0x5352u);
                        const uint32_t h10 = __byte_perm(w1, 0x64006400u, 0x5150u);
                        const uint32_t h11 = __byte_perm(w1, 0x64006400u, 0x5352u);
                        const __half2 x00 = __hsub2(*reinterpret_cast<const __half2*>(&h00), bias);
                        const __half2 x01 = __hsub2(*reinterpret_cast<const __half2*>(&h01), bias);
                        const __half2 x10 = __hsub2(*reinterpret_cast<const __half2*>(&h10), bias);
                        const __half2 x11 = __hsub2(*reinterpret_cast<const __half2*>(&h11), bias);
                        #pragma unroll
                        for (int m = 0; m < MC; ++m) {
                            s2[r][m] = __hfma2(a[m][0], x00, s2[r][m]);
                            s2[r][m] = __hfma2(a[m][1], x01, s2[r][m]);
                            s2[r][m] = __hfma2(a[m][2], x10, s2[r][m]);
                            s2[r][m] = __hfma2(a[m][3], x11, s2[r][m]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) {
                float2 sf = __half22float2(s2[r][m]);
                acc[r][m] = fmaf(sf.x + sf.y, dw[r], acc[r][m]);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row0 + r;
            if (row < N) for (int m = 0; m < MC; ++m) {
                float s = kq_warp_sum(acc[r][m]);
                if (lane == 0) {
                    if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                    else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
                }
            }
        }
    }
#endif
}

template <int MC, int R, int WPB>
__global__ void __launch_bounds__(WPB * 32)
k_q8p_pers_indexed_bf16_t(const __nv_bfloat16* __restrict__ A, const int8_t* __restrict__ qs_base,
                          const uint16_t* __restrict__ d_base, const int32_t* __restrict__ row_ids,
                          int N_sub, float* __restrict__ C, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    extern __shared__ uint4 smem_u4[];
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = K >> 5, K8 = K >> 3;
    const int bl = lane >> 1, half = lane & 1;
    const int n_sub = nb >> 4;
    const float sc = 1.0f / 128.0f;
    for (int i = threadIdx.x; i < K8; i += WPB * 32) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            uint4 bv = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + i);
            smem_u4[m * K8 + i] = kq_bf16x8_to_f16x8_scaled(bv, sc);
        }
    }
    __syncthreads();
    const __half2 bias = __float2half2_rn(1152.0f);
    const int rows_per_blk = WPB * R;
    const int stride = gridDim.x * rows_per_blk;
    for (int row_blk = blockIdx.x * rows_per_blk; row_blk < N_sub; row_blk += stride) {
        const int idx0 = row_blk + warp_id * R;
        if (idx0 >= N_sub) continue;
        const int8_t* qs_p[R]; const uint16_t* d_p[R];
        int valid[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int idx = idx0 + r;
            const int row = (idx < N_sub) ? __ldg(row_ids + idx) : -1;
            valid[r] = (row >= 0);
            qs_p[r] = (row >= 0) ? (qs_base + (size_t)row * K + (bl << 5) + (half << 4)) : nullptr;
            d_p[r]  = (row >= 0) ? (d_base  + (size_t)row * nb + bl) : nullptr;
        }
        float acc[R][MC];
        #pragma unroll
        for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
        #pragma unroll 1
        for (int sub = 0; sub < n_sub; ++sub) {
            const int bs = sub * 16;
            uint4 qv[R]; float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (valid[r]) {
                    qv[r] = __ldg(reinterpret_cast<const uint4*>(qs_p[r] + (bs << 5)));
                    dw[r] = 128.0f * __half2float(__ushort_as_half(__ldg(d_p[r] + bs)));
                }
            }
            const int aoff = (sub << 6) + (lane << 1);
            __half2 s2[R][MC];
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) s2[r][m] = __float2half2_rn(0.0f);
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                __half2 a[MC][4];
                #pragma unroll
                for (int m = 0; m < MC; ++m) *reinterpret_cast<uint4*>(&a[m][0]) = smem_u4[m * K8 + aoff + part];
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) if (valid[r]) {
                        const uint32_t ux = (&qv[r].x)[part * 2 + u] ^ 0x80808080u;
                        const uint32_t h01_u = __byte_perm(ux, 0x64006400u, 0x5150u);
                        const uint32_t h23_u = __byte_perm(ux, 0x64006400u, 0x5352u);
                        const __half2 w01 = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias);
                        const __half2 w23 = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias);
                        #pragma unroll
                        for (int m = 0; m < MC; ++m) {
                            s2[r][m] = __hfma2(a[m][u * 2 + 0], w01, s2[r][m]);
                            s2[r][m] = __hfma2(a[m][u * 2 + 1], w23, s2[r][m]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) if (valid[r]) for (int m = 0; m < MC; ++m) {
                float2 sf = __half22float2(s2[r][m]);
                acc[r][m] = fmaf(sf.x + sf.y, dw[r], acc[r][m]);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int idx = idx0 + r;
            if (idx < N_sub) for (int m = 0; m < MC; ++m) {
                float s = valid[r] ? kq_warp_sum(acc[r][m]) : -1e30f;
                if (lane == 0) C[(int64_t)m * N_sub + idx] = s;
            }
        }
    }
#endif
}

__global__ void k_kq_bf16_to_f16_scaled(const __nv_bfloat16* __restrict__ A,
                                        __half* __restrict__ Ah, int64_t n, float scale) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
        Ah[i] = __float2half_rn(kq_bf16_to_f32(A[i]) * scale);
#else
        Ah[i] = __float2half(kq_bf16_to_f32(A[i]) * scale);
#endif
    }
}

static __half* get_q8p_opt_ah_scratch(int dev, size_t need_halves) {
    static __half* bufs[16] = {nullptr};
    static size_t caps[16] = {0};
    if (dev < 0 || dev >= 16) dev = 0;
    if (caps[dev] < need_halves) {
        size_t alloc_n = (need_halves < (1ULL << 18)) ? (1ULL << 18) : need_halves; // >= 512 KB
        if (bufs[dev]) cudaFree(bufs[dev]);
        __half* p = nullptr;
        if (cudaMalloc(&p, alloc_n * sizeof(__half)) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        bufs[dev] = p;
        caps[dev] = alloc_n;
    }
    return bufs[dev];
}

template <typename OutT, int MC, int R>
__global__ void __launch_bounds__(128)
k_q8p_opt_gemv_t(const __half2* __restrict__ Ah, const int8_t* __restrict__ qs_base,
                 const uint16_t* __restrict__ d_base, OutT* __restrict__ C, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp_id) * R;
    if (row0 >= N) return;
    const int nb = K >> 5, K2 = K >> 1;
    const int8_t* qs_r[R]; const uint16_t* d_r[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        qs_r[r] = (row < N) ? (qs_base + (size_t)row * K) : nullptr;
        d_r[r]  = (row < N) ? (d_base  + (size_t)row * nb) : nullptr;
    }
    float acc[R][MC];
    #pragma unroll
    for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
    const int bl = lane >> 1, half = lane & 1;
    const __half2 bias = __float2half2_rn(1152.0f);
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b >= nb) break;
        const int elem_off = (b << 5) + (half << 4), h2_off = elem_off >> 1;
        float dw128[R]; uint4 qv[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) if (qs_r[r]) {
            dw128[r] = 128.0f * __half2float(__ushort_as_half(__ldg(d_r[r] + b)));
            qv[r] = __ldg(reinterpret_cast<const uint4*>(qs_r[r] + elem_off));
        }
        __half2 ah[MC][8];
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            const uint4* ap = reinterpret_cast<const uint4*>(Ah + (int64_t)m * K2 + h2_off);
            *reinterpret_cast<uint4*>(&ah[m][0]) = __ldg(ap);
            *reinterpret_cast<uint4*>(&ah[m][4]) = __ldg(ap + 1);
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) if (qs_r[r]) {
            __half2 s2[MC];
            #pragma unroll
            for (int m = 0; m < MC; ++m) s2[m] = __float2half2_rn(0.0f);
            const uint32_t words[4] = {qv[r].x, qv[r].y, qv[r].z, qv[r].w};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t ux = words[u] ^ 0x80808080u;
                const uint32_t h01_u = __byte_perm(ux, 0x64006400u, 0x5150u);
                const uint32_t h23_u = __byte_perm(ux, 0x64006400u, 0x5352u);
                const __half2 w01 = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias);
                const __half2 w23 = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias);
                #pragma unroll
                for (int m = 0; m < MC; ++m) {
                    s2[m] = __hfma2(ah[m][u * 2 + 0], w01, s2[m]);
                    s2[m] = __hfma2(ah[m][u * 2 + 1], w23, s2[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const float2 sf = __half22float2(s2[m]);
                acc[r][m] = fmaf(sf.x + sf.y, dw128[r], acc[r][m]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row < N) {
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                float s = kq_warp_sum(acc[r][m]);
                if (lane == 0) {
                    if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                    else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
                }
            }
        }
    }
#endif
}

template <typename OutT, int MC, int R>
__global__ void __launch_bounds__(128)
k_q4p_opt_gemv_t(const __half2* __restrict__ Ah, const uint8_t* __restrict__ qs_base,
                 const uint16_t* __restrict__ d_base, OutT* __restrict__ C, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp_id) * R;
    if (row0 >= N) return;
    const int nb = K >> 5, half_K = K >> 1, K2 = K >> 1;
    const uint8_t* qs_r[R]; const uint16_t* d_r[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        qs_r[r] = (row < N) ? (qs_base + (size_t)row * half_K) : nullptr;
        d_r[r]  = (row < N) ? (d_base  + (size_t)row * nb) : nullptr;
    }
    float acc[R][MC];
    #pragma unroll
    for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
    const int bl = lane >> 1, half = lane & 1;
    const __half2 bias = __float2half2_rn(1032.0f);
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b >= nb) break;
        const int elem_off = (b << 5) + (half << 4), byte_off = (b << 4) + (half << 3), h2_off = elem_off >> 1;
        float dw16[R]; uint2 qv[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) if (qs_r[r]) {
            dw16[r] = 16.0f * __half2float(__ushort_as_half(__ldg(d_r[r] + b)));
            qv[r] = __ldg(reinterpret_cast<const uint2*>(qs_r[r] + byte_off));
        }
        __half2 ah[MC][8];
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            const uint4* ap = reinterpret_cast<const uint4*>(Ah + (int64_t)m * K2 + h2_off);
            *reinterpret_cast<uint4*>(&ah[m][0]) = __ldg(ap);
            *reinterpret_cast<uint4*>(&ah[m][4]) = __ldg(ap + 1);
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) if (qs_r[r]) {
            __half2 s2[MC];
            #pragma unroll
            for (int m = 0; m < MC; ++m) s2[m] = __float2half2_rn(0.0f);
            const uint32_t words[4] = { qv[r].x & 0x0F0F0F0Fu, qv[r].y & 0x0F0F0F0Fu,
                                        (qv[r].x >> 4) & 0x0F0F0F0Fu, (qv[r].y >> 4) & 0x0F0F0F0Fu };
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t h01_u = __byte_perm(words[u], 0x64006400u, 0x5150u);
                const uint32_t h23_u = __byte_perm(words[u], 0x64006400u, 0x5352u);
                const __half2 w01 = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias);
                const __half2 w23 = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias);
                #pragma unroll
                for (int m = 0; m < MC; ++m) {
                    s2[m] = __hfma2(ah[m][u * 2 + 0], w01, s2[m]);
                    s2[m] = __hfma2(ah[m][u * 2 + 1], w23, s2[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const float2 sf = __half22float2(s2[m]);
                acc[r][m] = fmaf(sf.x + sf.y, dw16[r], acc[r][m]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row < N) {
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                float s = kq_warp_sum(acc[r][m]);
                if (lane == 0) {
                    if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                    else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
                }
            }
        }
    }
#endif
}

template <int MC, int R>
__global__ void __launch_bounds__(128)
k_q8p_opt_gemv_indexed_t(const __half2* __restrict__ Ah, const int8_t* __restrict__ qs_base,
                         const uint16_t* __restrict__ d_base, const int32_t* __restrict__ row_ids,
                         int N_sub, float* __restrict__ C, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int idx0 = (blockIdx.x * 4 + warp_id) * R;
    if (idx0 >= N_sub) return;
    const int nb = K >> 5, K2 = K >> 1;
    const int8_t* qs_r[R]; const uint16_t* d_r[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int idx = idx0 + r;
        if (idx < N_sub) {
            const int row = row_ids[idx];
            qs_r[r] = qs_base + (size_t)row * K;
            d_r[r]  = d_base  + (size_t)row * nb;
        } else {
            qs_r[r] = nullptr; d_r[r] = nullptr;
        }
    }
    float acc[R][MC];
    #pragma unroll
    for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
    const int bl = lane >> 1, half = lane & 1;
    const __half2 bias = __float2half2_rn(1152.0f);
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b >= nb) break;
        const int elem_off = (b << 5) + (half << 4), h2_off = elem_off >> 1;
        float dw128[R]; uint4 qv[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) if (qs_r[r]) {
            dw128[r] = 128.0f * __half2float(__ushort_as_half(__ldg(d_r[r] + b)));
            qv[r] = __ldg(reinterpret_cast<const uint4*>(qs_r[r] + elem_off));
        }
        __half2 ah[MC][8];
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            const uint4* ap = reinterpret_cast<const uint4*>(Ah + (int64_t)m * K2 + h2_off);
            *reinterpret_cast<uint4*>(&ah[m][0]) = __ldg(ap);
            *reinterpret_cast<uint4*>(&ah[m][4]) = __ldg(ap + 1);
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) if (qs_r[r]) {
            __half2 s2[MC];
            #pragma unroll
            for (int m = 0; m < MC; ++m) s2[m] = __float2half2_rn(0.0f);
            const uint32_t words[4] = {qv[r].x, qv[r].y, qv[r].z, qv[r].w};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t ux = words[u] ^ 0x80808080u;
                const uint32_t h01_u = __byte_perm(ux, 0x64006400u, 0x5150u);
                const uint32_t h23_u = __byte_perm(ux, 0x64006400u, 0x5352u);
                const __half2 w01 = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias);
                const __half2 w23 = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias);
                #pragma unroll
                for (int m = 0; m < MC; ++m) {
                    s2[m] = __hfma2(ah[m][u * 2 + 0], w01, s2[m]);
                    s2[m] = __hfma2(ah[m][u * 2 + 1], w23, s2[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const float2 sf = __half22float2(s2[m]);
                acc[r][m] = fmaf(sf.x + sf.y, dw128[r], acc[r][m]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int idx = idx0 + r;
        if (idx < N_sub) {
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                float s = kq_warp_sum(acc[r][m]);
                if (lane == 0) C[(int64_t)m * N_sub + idx] = s;
            }
        }
    }
#endif
}


// Round 3 sm_60 quarter-warp persistent Q8_P / Q4_P for K % 256 == 0 && K % 512 != 0 (e.g. up_proj K=768!).
// 8 lanes/row covers 4 blocks (128 elems) -> 100% lane utilization across all 24 blocks of K=768
// (eliminates k_kq_bf16_to_f16_scaled launch + 25% idle lanes -> 1.54x faster @ T=3, 1.57x Q4_P @ T=1!).
__device__ __forceinline__ float kq_qsum8(float v) {
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

template <typename OutT, int MC, int R, int QWPB>
__global__ void __launch_bounds__(QWPB * 8)
k_q8p_pers_k256_q8(const __nv_bfloat16* __restrict__ A, const int8_t* __restrict__ qs_base,
                   const uint16_t* __restrict__ d_base, OutT* __restrict__ C, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    extern __shared__ uint4 smem_u4[];
    const int qw_id = threadIdx.x >> 3, qlane = threadIdx.x & 7;
    const int nb = K >> 5, K8 = K >> 3;
    const int bl = qlane >> 1, half = qlane & 1;
    const int n_sub = nb >> 2;
    const float sc = 1.0f / 128.0f;
    for (int i = threadIdx.x; i < K8; i += QWPB * 8) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            uint4 bv = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + i);
            smem_u4[m * K8 + i] = kq_bf16x8_to_f16x8_scaled(bv, sc);
        }
    }
    __syncthreads();
    const __half2 bias = __float2half2_rn(1152.0f);
    const int rows_per_blk = QWPB * R;
    const int stride = gridDim.x * rows_per_blk;
    for (int row_blk = blockIdx.x * rows_per_blk; row_blk < N; row_blk += stride) {
        const int row0 = row_blk + qw_id * R;
        if (row0 >= N) continue;
        const int8_t* qs_p[R]; const uint16_t* d_p[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int rr = (row0 + r < N) ? (row0 + r) : 0;
            qs_p[r] = qs_base + (size_t)rr * K + (bl << 5) + (half << 4);
            d_p[r]  = d_base  + (size_t)rr * nb + bl;
        }
        float acc[R][MC];
        #pragma unroll
        for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
        #pragma unroll 1
        for (int sub = 0; sub < n_sub; ++sub) {
            const int bs = sub * 4;
            uint4 qv[R]; float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                qv[r] = __ldg(reinterpret_cast<const uint4*>(qs_p[r] + (bs << 5)));
                dw[r] = 128.0f * __half2float(__ushort_as_half(__ldg(d_p[r] + bs)));
            }
            const int aoff = (sub << 4) + (qlane << 1);
            __half2 s2[R][MC];
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) s2[r][m] = __float2half2_rn(0.0f);
            if constexpr (MC >= 6) {
                #pragma unroll
                for (int part = 0; part < 2; ++part) {
                    __half2 w01[R][2], w23[R][2];
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const uint32_t ux = (&qv[r].x)[part * 2 + u] ^ 0x80808080u;
                            const uint32_t h01_u = __byte_perm(ux, 0x64006400u, 0x5150u);
                            const uint32_t h23_u = __byte_perm(ux, 0x64006400u, 0x5352u);
                            w01[r][u] = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias);
                            w23[r][u] = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias);
                        }
                    }
                    #pragma unroll
                    for (int m = 0; m < MC; ++m) {
                        __half2 a[4];
                        *reinterpret_cast<uint4*>(&a[0]) = smem_u4[m * K8 + aoff + part];
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            s2[r][m] = __hfma2(a[0], w01[r][0], s2[r][m]);
                            s2[r][m] = __hfma2(a[1], w23[r][0], s2[r][m]);
                            s2[r][m] = __hfma2(a[2], w01[r][1], s2[r][m]);
                            s2[r][m] = __hfma2(a[3], w23[r][1], s2[r][m]);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int part = 0; part < 2; ++part) {
                    __half2 a[MC][4];
                    #pragma unroll
                    for (int m = 0; m < MC; ++m) *reinterpret_cast<uint4*>(&a[m][0]) = smem_u4[m * K8 + aoff + part];
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const uint32_t ux = (&qv[r].x)[part * 2 + u] ^ 0x80808080u;
                            const uint32_t h01_u = __byte_perm(ux, 0x64006400u, 0x5150u);
                            const uint32_t h23_u = __byte_perm(ux, 0x64006400u, 0x5352u);
                            const __half2 w01 = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias);
                            const __half2 w23 = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias);
                            #pragma unroll
                            for (int m = 0; m < MC; ++m) {
                                s2[r][m] = __hfma2(a[m][u * 2 + 0], w01, s2[r][m]);
                                s2[r][m] = __hfma2(a[m][u * 2 + 1], w23, s2[r][m]);
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) {
                float2 sf = __half22float2(s2[r][m]);
                acc[r][m] = fmaf(sf.x + sf.y, dw[r], acc[r][m]);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row0 + r;
            if (row < N) for (int m = 0; m < MC; ++m) {
                float s = kq_qsum8(acc[r][m]);
                if (qlane == 0) {
                    if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                    else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
                }
            }
        }
    }
#endif
}

template <typename OutT, int MC, int R, int QWPB>
__global__ void __launch_bounds__(QWPB * 8)
k_q4p_pers_k256_q8(const __nv_bfloat16* __restrict__ A, const uint8_t* __restrict__ qs_base,
                   const uint16_t* __restrict__ d_base, OutT* __restrict__ C, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    extern __shared__ uint4 smem_u4[];
    const int qw_id = threadIdx.x >> 3, qlane = threadIdx.x & 7;
    const int nb = K >> 5, half_K = K >> 1, K8 = K >> 3;
    const int bl = qlane >> 1, half = qlane & 1;
    const int n_sub = nb >> 2;
    const float sc = 1.0f / 16.0f;
    for (int i = threadIdx.x; i < K8; i += QWPB * 8) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            uint4 bv = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + i);
            smem_u4[m * K8 + i] = kq_bf16x8_to_f16x8_scaled(bv, sc);
        }
    }
    __syncthreads();
    const __half2 bias = __float2half2_rn(1032.0f);
    const int rows_per_blk = QWPB * R;
    const int stride = gridDim.x * rows_per_blk;
    for (int row_blk = blockIdx.x * rows_per_blk; row_blk < N; row_blk += stride) {
        const int row0 = row_blk + qw_id * R;
        if (row0 >= N) continue;
        const uint8_t* qs_p[R]; const uint16_t* d_p[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int rr = (row0 + r < N) ? (row0 + r) : 0;
            qs_p[r] = qs_base + (size_t)rr * half_K + (bl << 4) + (half << 3);
            d_p[r]  = d_base  + (size_t)rr * nb + bl;
        }
        float acc[R][MC];
        #pragma unroll
        for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
        #pragma unroll 1
        for (int sub = 0; sub < n_sub; ++sub) {
            const int bs = sub * 4;
            uint2 qv[R]; float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                qv[r] = __ldg(reinterpret_cast<const uint2*>(qs_p[r] + (bs << 4)));
                dw[r] = 16.0f * __half2float(__ushort_as_half(__ldg(d_p[r] + bs)));
            }
            const int aoff = (sub << 4) + (qlane << 1);
            __half2 s2[R][MC];
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) s2[r][m] = __float2half2_rn(0.0f);
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                __half2 a[MC][4];
                #pragma unroll
                for (int m = 0; m < MC; ++m) *reinterpret_cast<uint4*>(&a[m][0]) = smem_u4[m * K8 + aoff + part];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t w0 = part ? ((qv[r].x >> 4) & 0x0F0F0F0Fu) : (qv[r].x & 0x0F0F0F0Fu);
                    const uint32_t w1 = part ? ((qv[r].y >> 4) & 0x0F0F0F0Fu) : (qv[r].y & 0x0F0F0F0Fu);
                    const uint32_t h00 = __byte_perm(w0, 0x64006400u, 0x5150u);
                    const uint32_t h01 = __byte_perm(w0, 0x64006400u, 0x5352u);
                    const uint32_t h10 = __byte_perm(w1, 0x64006400u, 0x5150u);
                    const uint32_t h11 = __byte_perm(w1, 0x64006400u, 0x5352u);
                    const __half2 x00 = __hsub2(*reinterpret_cast<const __half2*>(&h00), bias);
                    const __half2 x01 = __hsub2(*reinterpret_cast<const __half2*>(&h01), bias);
                    const __half2 x10 = __hsub2(*reinterpret_cast<const __half2*>(&h10), bias);
                    const __half2 x11 = __hsub2(*reinterpret_cast<const __half2*>(&h11), bias);
                    #pragma unroll
                    for (int m = 0; m < MC; ++m) {
                        s2[r][m] = __hfma2(a[m][0], x00, s2[r][m]);
                        s2[r][m] = __hfma2(a[m][1], x01, s2[r][m]);
                        s2[r][m] = __hfma2(a[m][2], x10, s2[r][m]);
                        s2[r][m] = __hfma2(a[m][3], x11, s2[r][m]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) {
                float2 sf = __half22float2(s2[r][m]);
                acc[r][m] = fmaf(sf.x + sf.y, dw[r], acc[r][m]);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row0 + r;
            if (row < N) for (int m = 0; m < MC; ++m) {
                float s = kq_qsum8(acc[r][m]);
                if (qlane == 0) {
                    if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                    else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
                }
            }
        }
    }
#endif
}

static inline bool nc_q8p_k256_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_Q8P_K256");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

template <typename OutT, int MC, int R, int WPB, int K_TILE>
__global__ void __launch_bounds__(WPB * 32)
k_q8p_pers_bf16_ktile_t(const __nv_bfloat16* __restrict__ A, const int8_t* __restrict__ qs_base,
                        const uint16_t* __restrict__ d_base, OutT* __restrict__ C, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    constexpr int KT8 = K_TILE >> 3;
    constexpr int NB_T = K_TILE >> 5;
    constexpr int NSUB_T = NB_T >> 4;
    extern __shared__ uint4 smem_u4[];
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const int bl = lane >> 1, half = lane & 1;
    const int row0 = (blockIdx.x * WPB + warp_id) * R;
    const float sc = 1.0f / 128.0f;
    const __half2 bias = __float2half2_rn(1152.0f);
    float acc[R][MC];
    #pragma unroll
    for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
    const int8_t* qs_p[R]; const uint16_t* d_p[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int rr = (row0 + r < N) ? (row0 + r) : 0;
        qs_p[r] = qs_base + (size_t)rr * K + (bl << 5) + (half << 4);
        d_p[r]  = d_base  + (size_t)rr * nb + bl;
    }
    for (int k0 = 0; k0 < K; k0 += K_TILE) {
        for (int i = threadIdx.x; i < KT8; i += WPB * 32) {
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                uint4 bv = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K + k0) + i);
                smem_u4[m * KT8 + i] = kq_bf16x8_to_f16x8_scaled(bv, sc);
            }
        }
        __syncthreads();
        if (row0 < N) {
            const int b0 = k0 >> 5;
            #pragma unroll 1
            for (int sub = 0; sub < NSUB_T; ++sub) {
                const int bs = b0 + sub * 16;
                uint4 qv[R]; float dw[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    qv[r] = __ldg(reinterpret_cast<const uint4*>(qs_p[r] + (bs << 5)));
                    dw[r] = 128.0f * __half2float(__ushort_as_half(__ldg(d_p[r] + bs)));
                }
                const int aoff = (sub << 6) + (lane << 1);
                __half2 s2[R][MC];
                #pragma unroll
                for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) s2[r][m] = __float2half2_rn(0.0f);
                #pragma unroll
                for (int part = 0; part < 2; ++part) {
                    __half2 w01[R][2], w23[R][2];
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const uint32_t ux = (&qv[r].x)[part * 2 + u] ^ 0x80808080u;
                            const uint32_t h01_u = __byte_perm(ux, 0x64006400u, 0x5150u);
                            const uint32_t h23_u = __byte_perm(ux, 0x64006400u, 0x5352u);
                            w01[r][u] = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias);
                            w23[r][u] = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias);
                        }
                    }
                    #pragma unroll
                    for (int m = 0; m < MC; ++m) {
                        __half2 a[4];
                        *reinterpret_cast<uint4*>(&a[0]) = smem_u4[m * KT8 + aoff + part];
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            s2[r][m] = __hfma2(a[0], w01[r][0], s2[r][m]);
                            s2[r][m] = __hfma2(a[1], w23[r][0], s2[r][m]);
                            s2[r][m] = __hfma2(a[2], w01[r][1], s2[r][m]);
                            s2[r][m] = __hfma2(a[3], w23[r][1], s2[r][m]);
                        }
                    }
                }
                #pragma unroll
                for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) {
                    float2 sf = __half22float2(s2[r][m]);
                    acc[r][m] = fmaf(sf.x + sf.y, dw[r], acc[r][m]);
                }
            }
        }
        __syncthreads();
    }
    if (row0 < N) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row0 + r;
            if (row < N) for (int m = 0; m < MC; ++m) {
                float s = kq_warp_sum(acc[r][m]);
                if (lane == 0) {
                    if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                    else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
                }
            }
        }
    }
#endif
}

static inline bool nc_q8p_ktile_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_Q8P_KTILE");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

static inline bool nc_q8p_w16_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_Q8P_W16");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

template <typename OutT>
static void launch_q8p_gemv(const __nv_bfloat16* A, const uint8_t* W, OutT* C,
                            int mc, int N, int K, cudaStream_t stream) {
    if (mc <= 0) return;
    const int8_t* qs_base = reinterpret_cast<const int8_t*>(W);
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(W + nc_q8p_qs_bytes(N, K));
    const int grid = (N + 7) / 8;
    if (nc_q8p_pers_enabled() && nc_q8p_ktile_enabled() && mc >= 2 && mc <= 6 && (K % 1024 == 0)) {
        int dev = 0; cudaGetDevice(&dev);
        if (nc_is_sm60_cached(dev)) {
            const size_t sm = (size_t)mc * (size_t)K * 2u;
            const int g16 = (N + 31) / 32;
            // GPU2-verified optimal dispatch (0 spills, 2.4-2.8x vs fallback_gemv, 1.37-1.66x vs pers_orig M=6):
            //  - K%2048==0 & M=4..6: K_TILE=2048 WPB=16 (sm<=24KB, 2-3 CTAs/SM)
            //  - M=6 & sm>30720 (e.g. K=3072): K_TILE=1024 WPB=16 (sm=12KB, 4 CTAs/SM, avoids 1-CTA/SM cliff)
            //  - Any large K%1024==0 & sm>36864: K_TILE=1024 WPB=16 (never falls back to 145 GB/s k_q8p_gemv_t)
            if (mc >= 4 && (K % 2048 == 0)) {
                const size_t smt = (size_t)mc * 2048u * 2u;
                switch (mc) {
                    case 4: k_q8p_pers_bf16_ktile_t<OutT, 4, 2, 16, 2048><<<g16, 512, smt, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 5: k_q8p_pers_bf16_ktile_t<OutT, 5, 2, 16, 2048><<<g16, 512, smt, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 6: k_q8p_pers_bf16_ktile_t<OutT, 6, 2, 16, 2048><<<g16, 512, smt, stream>>>(A, qs_base, d_base, C, N, K); return;
                    default: break;
                }
            }
            if ((mc == 6 && sm > 30720u) || sm > 36864u) {
                const size_t smt = (size_t)mc * 1024u * 2u;
                switch (mc) {
                    case 2: k_q8p_pers_bf16_ktile_t<OutT, 2, 2, 16, 1024><<<g16, 512, smt, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 3: k_q8p_pers_bf16_ktile_t<OutT, 3, 2, 16, 1024><<<g16, 512, smt, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 4: k_q8p_pers_bf16_ktile_t<OutT, 4, 2, 16, 1024><<<g16, 512, smt, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 5: k_q8p_pers_bf16_ktile_t<OutT, 5, 2, 16, 1024><<<g16, 512, smt, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 6: k_q8p_pers_bf16_ktile_t<OutT, 6, 2, 16, 1024><<<g16, 512, smt, stream>>>(A, qs_base, d_base, C, N, K); return;
                    default: break;
                }
            }
        }
    }
    if (nc_q8p_pers_enabled() && mc >= 2 && mc <= 6 && (K % 512 == 0)) {
        int dev = 0; cudaGetDevice(&dev);
        const size_t sm = (size_t)mc * (size_t)K * 2u;
        if (nc_is_sm60_cached(dev) && sm <= 36864u) {
            const int smc = nc_sm_count_cached(dev);
            const int blks_sm = (int)(65536u / sm);
            const int cap = smc * ((blks_sm < nc_q8p_blks_sm_cap()) ? blks_sm : nc_q8p_blks_sm_cap());
            const int need = (N + 15) / 16;
            // Wave-exact WPB=16 (512 thr/CTA, 50% occ, 57 regs): fits 1 wave while WPB=8 overflows into 2nd iter (e.g. sh2 3072x4096).
            const int need16 = (N + 31) / 32;
            if (nc_q8p_w16_enabled() && blks_sm == 2 && need > cap && need16 <= cap && need16 > 0 && mc == 3) {
                k_q8p_pers_bf16_t<OutT, 3, 2, 16><<<need16, 512, sm, stream>>>(A, qs_base, d_base, C, N, K);
                return;
            }
            const int pg = (need < cap) ? need : cap;
            if (pg > 0) {
                switch (mc) {
                    case 2: k_q8p_pers_bf16_t<OutT, 2, 2, 8><<<pg, 256, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 3: k_q8p_pers_bf16_t<OutT, 3, 2, 8><<<pg, 256, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 4: k_q8p_pers_bf16_t<OutT, 4, 2, 8><<<pg, 256, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 5: k_q8p_pers_bf16_t<OutT, 5, 2, 8><<<pg, 256, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 6: k_q8p_pers_bf16_t<OutT, 6, 2, 8><<<pg, 256, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    default: break;
                }
            }
        }
    }
    if (nc_q8p_pers_enabled() && nc_q8p_k256_enabled() && mc >= 1 && mc <= 6 && (K % 256 == 0) && (K % 512 != 0)) {
        int dev = 0; cudaGetDevice(&dev);
        const size_t sm = (size_t)mc * (size_t)K * 2u;
        if (nc_is_sm60_cached(dev) && sm <= 24576u) {
            const int smc = nc_sm_count_cached(dev);
            const int blks_sm = (int)(65536u / sm);
            const int cap = smc * ((blks_sm < nc_q8p_blks_sm_cap()) ? blks_sm : nc_q8p_blks_sm_cap());
            const int need1 = (N + 31) / 32;
            const int need2 = (N + 63) / 64;
            const int pg1 = (need1 < cap) ? need1 : cap;
            const int pg2 = (need2 < cap) ? need2 : cap;
            if (pg1 > 0 && pg2 > 0) {
                switch (mc) {
                    case 1: k_q8p_pers_k256_q8<OutT, 1, 1, 32><<<pg1, 256, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 2: k_q8p_pers_k256_q8<OutT, 2, 1, 32><<<pg1, 256, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 3: k_q8p_pers_k256_q8<OutT, 3, 2, 32><<<pg2, 256, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 4: k_q8p_pers_k256_q8<OutT, 4, 2, 32><<<pg2, 256, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 5: k_q8p_pers_k256_q8<OutT, 5, 2, 32><<<pg2, 256, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 6: k_q8p_pers_k256_q8<OutT, 6, 2, 32><<<pg2, 256, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    default: break;
                }
            }
        }
    }
    if (nc_q8p_opt_enabled() && mc >= 2 && mc <= 4) {
        int dev = 0; cudaGetDevice(&dev);
        if (nc_is_sm60_cached(dev)) {
            const size_t nh = (size_t)mc * (size_t)K;
            __half* ah = get_q8p_opt_ah_scratch(dev, nh);
            if (ah) {
                k_kq_bf16_to_f16_scaled<<<(int)((nh + 255) / 256), 256, 0, stream>>>(A, ah, (int64_t)nh, 1.0f / 128.0f);
                const __half2* ah2 = reinterpret_cast<const __half2*>(ah);
                switch (mc) {
                    case 1: k_q8p_opt_gemv_t<OutT, 1, 2><<<grid, 128, 0, stream>>>(ah2, qs_base, d_base, C, N, K); return;
                    case 2: k_q8p_opt_gemv_t<OutT, 2, 2><<<grid, 128, 0, stream>>>(ah2, qs_base, d_base, C, N, K); return;
                    case 3: k_q8p_opt_gemv_t<OutT, 3, 2><<<grid, 128, 0, stream>>>(ah2, qs_base, d_base, C, N, K); return;
                    case 4: k_q8p_opt_gemv_t<OutT, 4, 2><<<grid, 128, 0, stream>>>(ah2, qs_base, d_base, C, N, K); return;
                    default: break;
                }
            }
        }
    }
    switch (mc) {
        case 1: k_q8p_gemv_t<OutT, 1, 2><<<grid, 128, 0, stream>>>(A, qs_base, d_base, C, N, K); break;
        case 2: k_q8p_gemv_t<OutT, 2, 2><<<grid, 128, 0, stream>>>(A, qs_base, d_base, C, N, K); break;
        case 3: k_q8p_gemv_t<OutT, 3, 2><<<grid, 128, 0, stream>>>(A, qs_base, d_base, C, N, K); break;
        case 4: k_q8p_gemv_t<OutT, 4, 2><<<grid, 128, 0, stream>>>(A, qs_base, d_base, C, N, K); break;
        case 5: k_q8p_gemv_t<OutT, 5, 2><<<grid, 128, 0, stream>>>(A, qs_base, d_base, C, N, K); break;
        case 6: k_q8p_gemv_t<OutT, 6, 2><<<grid, 128, 0, stream>>>(A, qs_base, d_base, C, N, K); break;
        case 7: k_q8p_gemv_t<OutT, 7, 2><<<grid, 128, 0, stream>>>(A, qs_base, d_base, C, N, K); break;
        default: k_q8p_gemv_t<OutT, 8, 2><<<grid, 128, 0, stream>>>(A, qs_base, d_base, C, N, K); break;
    }
}

// Planar Q4_P W4A16 GEMV: 64-bit uint2 coalesced nibble loads (16 4-bit weights/lane) + 256B-aligned planes
template <typename OutT, int MC, int R>
__global__ void __launch_bounds__(128, 8)
k_q4p_gemv_t(const __nv_bfloat16* __restrict__ A,
             const uint8_t* __restrict__ qs_base,
             const uint16_t* __restrict__ d_base,
             OutT* __restrict__ C, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * R;
    if (row0 >= N) return;
    const int nb = K >> 5;
    const int half_K = K >> 1;
    const uint8_t* qs_r[R];
    const uint16_t* d_r[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        qs_r[r] = (row < N) ? (qs_base + (size_t)row * half_K) : nullptr;
        d_r[r]  = (row < N) ? (d_base  + (size_t)row * nb) : nullptr;
    }
    float acc[R][MC];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
    }
    const int bl   = lane >> 1;  // 0..15 blocks per warp iteration (512 elems)
    const int half = lane & 1;   // 0 or 1 (16 elems)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const __half2 bias_1032 = __float2half2_rn(1032.0f);
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            const int elem_off = (b << 5) + (half << 4);
            const int byte_off = (b << 4) + (half << 3);
            float dw16[R];
            uint2 qv[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (qs_r[r]) {
                    dw16[r] = 16.0f * __half2float(__ushort_as_half(__ldg(d_r[r] + b)));
                    qv[r] = __ldg(reinterpret_cast<const uint2*>(qs_r[r] + byte_off));
                }
            }
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const uint4* ap = reinterpret_cast<const uint4*>(A + (int64_t)m * K + elem_off);
                const uint4 av0 = __ldg(ap);
                const uint4 av1 = __ldg(ap + 1);
                const __nv_bfloat16* ab0 = reinterpret_cast<const __nv_bfloat16*>(&av0);
                const __nv_bfloat16* ab1 = reinterpret_cast<const __nv_bfloat16*>(&av1);
                __half2 ah[8];
                constexpr float inv16 = 1.0f / 16.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    ah[i]     = __floats2half2_rn(kq_bf16_to_f32(ab0[2 * i]) * inv16,
                                                  kq_bf16_to_f32(ab0[2 * i + 1]) * inv16);
                    ah[i + 4] = __floats2half2_rn(kq_bf16_to_f32(ab1[2 * i]) * inv16,
                                                  kq_bf16_to_f32(ab1[2 * i + 1]) * inv16);
                }
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (qs_r[r]) {
                        __half2 s2 = __float2half2_rn(0.0f);
                        const uint32_t words[4] = {
                            qv[r].x & 0x0F0F0F0Fu,
                            qv[r].y & 0x0F0F0F0Fu,
                            (qv[r].x >> 4) & 0x0F0F0F0Fu,
                            (qv[r].y >> 4) & 0x0F0F0F0Fu
                        };
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const uint32_t h01_u = __byte_perm(words[u], 0x64006400u, 0x5150u);
                            const uint32_t h23_u = __byte_perm(words[u], 0x64006400u, 0x5352u);
                            const __half2 w01 = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias_1032);
                            const __half2 w23 = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias_1032);
                            s2 = __hfma2(ah[u * 2 + 0], w01, s2);
                            s2 = __hfma2(ah[u * 2 + 1], w23, s2);
                        }
                        const float2 sf = __half22float2(s2);
                        acc[r][m] = fmaf(sf.x + sf.y, dw16[r], acc[r][m]);
                    }
                }
            }
        }
    }
#else
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            const int elem_off = (b << 5) + (half << 4);
            const int byte_off = (b << 4) + (half << 3);
            float dw[R];
            float wf[R][16];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (qs_r[r]) {
                    dw[r] = __half2float(__ushort_as_half(__ldg(d_r[r] + b)));
                    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(qs_r[r] + byte_off));
                    const uint32_t words[4] = {
                        qv.x & 0x0F0F0F0Fu,
                        qv.y & 0x0F0F0F0Fu,
                        (qv.x >> 4) & 0x0F0F0F0Fu,
                        (qv.y >> 4) & 0x0F0F0F0Fu
                    };
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const uint32_t w = words[u];
                        wf[r][u * 4 + 0] = (float)((int)(w & 0xFFu) - 8);
                        wf[r][u * 4 + 1] = (float)((int)((w >> 8) & 0xFFu) - 8);
                        wf[r][u * 4 + 2] = (float)((int)((w >> 16) & 0xFFu) - 8);
                        wf[r][u * 4 + 3] = (float)((int)((w >> 24) & 0xFFu) - 8);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const uint4* ap = reinterpret_cast<const uint4*>(A + (int64_t)m * K + elem_off);
                const uint4 av0 = __ldg(ap);
                const uint4 av1 = __ldg(ap + 1);
                const __nv_bfloat16* ab0 = reinterpret_cast<const __nv_bfloat16*>(&av0);
                const __nv_bfloat16* ab1 = reinterpret_cast<const __nv_bfloat16*>(&av1);
                float af[16];
                #pragma unroll
                for (int i = 0; i < 8; ++i) af[i]     = kq_bf16_to_f32(ab0[i]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) af[i + 8] = kq_bf16_to_f32(ab1[i]);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (qs_r[r]) {
                        float s = af[0] * wf[r][0];
                        #pragma unroll
                        for (int i = 1; i < 16; ++i) s = fmaf(af[i], wf[r][i], s);
                        acc[r][m] = fmaf(s, dw[r], acc[r][m]);
                    }
                }
            }
        }
    }
#endif
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row < N) {
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                float s = kq_warp_sum(acc[r][m]);
                if (lane == 0) {
                    if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                    else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
                }
            }
        }
    }
}

template <typename OutT>
static void launch_q4p_gemv(const __nv_bfloat16* A, const uint8_t* W, OutT* C,
                            int mc, int N, int K, cudaStream_t stream) {
    if (mc <= 0) return;
    const uint8_t* qs_base = W;
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(W + nc_q4p_qs_bytes(N, K));
    const int grid = (N + 7) / 8;
    if (nc_q8p_pers_enabled() && mc >= 2 && mc <= 6 && (K % 512 == 0)) {
        int dev = 0; cudaGetDevice(&dev);
        const size_t sm = (size_t)mc * (size_t)K * 2u;
        if (nc_is_sm60_cached(dev) && sm <= 36864u) {
            const int smc = nc_sm_count_cached(dev);
            const int blks_sm = (int)(65536u / sm);
            const int cap = smc * ((blks_sm < 2) ? blks_sm : 2);
            const int need = (N + 31) / 32;
            const int pg = (need < cap) ? need : cap;
            if (pg > 0) {
                switch (mc) {
                    case 2: k_q4p_pers_bf16_t<OutT, 2, 2, 16><<<pg, 512, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 3: k_q4p_pers_bf16_t<OutT, 3, 2, 16><<<pg, 512, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 4: k_q4p_pers_bf16_t<OutT, 4, 2, 16><<<pg, 512, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 5: k_q4p_pers_bf16_t<OutT, 5, 2, 16><<<pg, 512, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 6: k_q4p_pers_bf16_t<OutT, 6, 2, 16><<<pg, 512, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    default: break;
                }
            }
        }
    }
    if (nc_q8p_pers_enabled() && nc_q8p_k256_enabled() && mc >= 1 && mc <= 6 && (K % 256 == 0) && (K % 512 != 0)) {
        int dev = 0; cudaGetDevice(&dev);
        const size_t sm = (size_t)mc * (size_t)K * 2u;
        if (nc_is_sm60_cached(dev) && sm <= 24576u) {
            const int smc = nc_sm_count_cached(dev);
            const int blks_sm = (int)(65536u / sm);
            const int cap = smc * ((blks_sm < nc_q8p_blks_sm_cap()) ? blks_sm : nc_q8p_blks_sm_cap());
            const int need1 = (N + 31) / 32;
            const int need2 = (N + 63) / 64;
            const int pg1 = (need1 < cap) ? need1 : cap;
            const int pg2 = (need2 < cap) ? need2 : cap;
            if (pg1 > 0 && pg2 > 0) {
                switch (mc) {
                    case 1: k_q4p_pers_k256_q8<OutT, 1, 1, 32><<<pg1, 256, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 2: k_q4p_pers_k256_q8<OutT, 2, 2, 32><<<pg2, 256, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 3: k_q4p_pers_k256_q8<OutT, 3, 2, 32><<<pg2, 256, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 4: k_q4p_pers_k256_q8<OutT, 4, 2, 32><<<pg2, 256, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 5: k_q4p_pers_k256_q8<OutT, 5, 2, 32><<<pg2, 256, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    case 6: k_q4p_pers_k256_q8<OutT, 6, 2, 32><<<pg2, 256, sm, stream>>>(A, qs_base, d_base, C, N, K); return;
                    default: break;
                }
            }
        }
    }
    if (nc_q8p_opt_enabled() && mc <= 4) {
        int dev = 0; cudaGetDevice(&dev);
        if (nc_is_sm60_cached(dev)) {
            const size_t nh = (size_t)mc * (size_t)K;
            __half* ah = get_q8p_opt_ah_scratch(dev, nh);
            if (ah) {
                k_kq_bf16_to_f16_scaled<<<(int)((nh + 255) / 256), 256, 0, stream>>>(A, ah, (int64_t)nh, 1.0f / 16.0f);
                const __half2* ah2 = reinterpret_cast<const __half2*>(ah);
                switch (mc) {
                    case 1: k_q4p_opt_gemv_t<OutT, 1, 2><<<grid, 128, 0, stream>>>(ah2, qs_base, d_base, C, N, K); return;
                    case 2: k_q4p_opt_gemv_t<OutT, 2, 2><<<grid, 128, 0, stream>>>(ah2, qs_base, d_base, C, N, K); return;
                    case 3: k_q4p_opt_gemv_t<OutT, 3, 2><<<grid, 128, 0, stream>>>(ah2, qs_base, d_base, C, N, K); return;
                    case 4: k_q4p_opt_gemv_t<OutT, 4, 2><<<grid, 128, 0, stream>>>(ah2, qs_base, d_base, C, N, K); return;
                    default: break;
                }
            }
        }
    }
    switch (mc) {
        case 1: k_q4p_gemv_t<OutT, 1, 2><<<grid, 128, 0, stream>>>(A, qs_base, d_base, C, N, K); break;
        case 2: k_q4p_gemv_t<OutT, 2, 2><<<grid, 128, 0, stream>>>(A, qs_base, d_base, C, N, K); break;
        case 3: k_q4p_gemv_t<OutT, 3, 2><<<grid, 128, 0, stream>>>(A, qs_base, d_base, C, N, K); break;
        case 4: k_q4p_gemv_t<OutT, 4, 2><<<grid, 128, 0, stream>>>(A, qs_base, d_base, C, N, K); break;
        case 5: k_q4p_gemv_t<OutT, 5, 2><<<grid, 128, 0, stream>>>(A, qs_base, d_base, C, N, K); break;
        case 6: k_q4p_gemv_t<OutT, 6, 2><<<grid, 128, 0, stream>>>(A, qs_base, d_base, C, N, K); break;
        case 7: k_q4p_gemv_t<OutT, 7, 2><<<grid, 128, 0, stream>>>(A, qs_base, d_base, C, N, K); break;
        default: k_q4p_gemv_t<OutT, 8, 2><<<grid, 128, 0, stream>>>(A, qs_base, d_base, C, N, K); break;
    }
}

template <typename OutT, int MC>
__global__ void __launch_bounds__(128, 4)
k_f32_gemv_vec_t(const __nv_bfloat16* __restrict__ A,
                 const float* __restrict__ W,
                 OutT* __restrict__ C, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;
    const int K4 = K >> 2;
    const float4* wr = reinterpret_cast<const float4*>(W + (int64_t)row * K);
    float acc[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
    for (int i = lane; i < K4; i += 32) {
        float4 wv = __ldg(wr + i);
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            uint2 av = __ldg(reinterpret_cast<const uint2*>(A + (int64_t)m * K) + i);
            const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&av);
            float s = acc[m];
            s = fmaf(kq_bf16_to_f32(ab[0]), wv.x, s);
            s = fmaf(kq_bf16_to_f32(ab[1]), wv.y, s);
            s = fmaf(kq_bf16_to_f32(ab[2]), wv.z, s);
            s = fmaf(kq_bf16_to_f32(ab[3]), wv.w, s);
            acc[m] = s;
        }
    }
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = kq_warp_sum(acc[m]);
        if (lane == 0) {
            if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
            else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
        }
    }
}

template <typename OutT>
static void launch_f32_gemv_vec(const __nv_bfloat16* A, const float* W, OutT* C,
                                int mc, int N, int K, cudaStream_t stream) {
    if (mc <= 0) return;
    const int grid = (N + 3) / 4;
    switch (mc) {
        case 1: k_f32_gemv_vec_t<OutT, 1><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
        case 2: k_f32_gemv_vec_t<OutT, 2><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
        case 3: k_f32_gemv_vec_t<OutT, 3><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
        case 4: k_f32_gemv_vec_t<OutT, 4><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
        case 5: k_f32_gemv_vec_t<OutT, 5><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
        case 6: k_f32_gemv_vec_t<OutT, 6><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
        case 7: k_f32_gemv_vec_t<OutT, 7><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
        default: k_f32_gemv_vec_t<OutT, 8><<<grid, 128, 0, stream>>>(A, W, C, N, K); break;
    }
}

// ============================================================================
// 4. Fast Prefill Dequant Kernels (K-Quant -> BF16 on sm_80+ / FP16 on sm_75)
//    1 warp per superblock (256w) -> 8 outputs/lane, 0 spills, ~700+ GB/s!
// ============================================================================
template <typename DstT>
__device__ __forceinline__ DstT cvt_f32_dst(float v) {
    if constexpr (std::is_same<DstT, __nv_bfloat16>::value) return kq_f32_to_bf16(v);
    else return __float2half(v);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q4k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 144;
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
    const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t sh = (uint32_t)(g & 1) * 16u;
        const bool hi = (g >= 2);
        const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
        const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
        const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
        const float d0 = d * (float)(scp & 0xFFu), n0 = dmin * (float)(mnp & 0xFFu);
        const float d1 = d * (float)((scp >> 8) & 0xFFu), n1 = dmin * (float)((mnp >> 8) & 0xFFu);
        const uint8_t v = __ldg(p + 16 + 32 * g + lane);
        y[64 * g + lane]      = cvt_f32_dst<DstT>(fmaf(d0, (float)(v & 15u), -n0));
        y[64 * g + 32 + lane] = cvt_f32_dst<DstT>(fmaf(d1, (float)(v >> 4),  -n1));
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q5k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 176;
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
    const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
    const uint8_t hbyte = __ldg(p + 16 + lane);
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t sh = (uint32_t)(g & 1) * 16u;
        const bool hi = (g >= 2);
        const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
        const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
        const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
        const float d0 = d * (float)(scp & 0xFFu), n0 = dmin * (float)(mnp & 0xFFu);
        const float d1 = d * (float)((scp >> 8) & 0xFFu), n1 = dmin * (float)((mnp >> 8) & 0xFFu);
        const uint8_t v = __ldg(p + 48 + 32 * g + lane);
        const int q0 = (int)(v & 15u) | (int)(((hbyte >> (2 * g)) & 1u) << 4);
        const int q1 = (int)(v >> 4)  | (int)(((hbyte >> (2 * g + 1)) & 1u) << 4);
        y[64 * g + lane]      = cvt_f32_dst<DstT>(fmaf(d0, (float)q0, -n0));
        y[64 * g + 32 + lane] = cvt_f32_dst<DstT>(fmaf(d1, (float)q1, -n1));
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q6k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 210;
    const float d = ld_f16_f32(p + 208);
    const int is = lane >> 4;
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t ql0 = __ldg(p + 64 * n + lane);
        const uint8_t ql1 = __ldg(p + 64 * n + 32 + lane);
        const uint8_t qh  = __ldg(p + 128 + 32 * n + lane);
        const int q1 = (int)((ql0 & 15u) | (((qh >> 0) & 3u) << 4)) - 32;
        const int q2 = (int)((ql1 & 15u) | (((qh >> 2) & 3u) << 4)) - 32;
        const int q3 = (int)((ql0 >> 4)  | (((qh >> 4) & 3u) << 4)) - 32;
        const int q4 = (int)((ql1 >> 4)  | (((qh >> 6) & 3u) << 4)) - 32;
        const int s0 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 0);
        const int s2 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 2);
        const int s4 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 4);
        const int s6 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 6);
        y[128 * n + lane +  0] = cvt_f32_dst<DstT>(d * (float)(s0 * q1));
        y[128 * n + lane + 32] = cvt_f32_dst<DstT>(d * (float)(s2 * q2));
        y[128 * n + lane + 64] = cvt_f32_dst<DstT>(d * (float)(s4 * q3));
        y[128 * n + lane + 96] = cvt_f32_dst<DstT>(d * (float)(s6 * q4));
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q3k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 110;
    const float d = ld_f16_f32(p + 108);
    const uint8_t hm = __ldg(p + lane);
    const int sub = lane >> 4;
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t qbyte = __ldg(p + 32 + 32 * n + lane);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int lo = (qbyte >> (2 * s)) & 3;
            const int hb = (hm >> (4 * n + s)) & 1;
            const int q  = hb ? lo : (lo - 4);
            const int t  = 8 * n + 2 * s + sub;
            const uint8_t sb_lo = __ldg(p + 96 + (t & 7));
            const uint8_t sb_hi = __ldg(p + 104 + (t & 3));
            const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
            const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
            const int sc  = (lo4 | (hi2 << 4)) - 32;
            y[128 * n + 32 * s + lane] = cvt_f32_dst<DstT>(d * (float)(sc * q));
        }
    }
}

// P5-10b K4-2: Env-pinned cublasGemmEx(CUBLAS_COMPUTE_16F, ALGO0..23) hook for sm_60 (default -1 = cublasHgemm).
static inline void nc_sm60_hgemm_ex(cublasHandle_t handle, cublasOperation_t opA, cublasOperation_t opB,
                                    int N, int M, int K,
                                    const __half* A, int lda, const __half* B, int ldb,
                                    __half* C, int ldc) {
    static const int algo_all = [] { const char* v = std::getenv("STRATA_NC_KQ_HGEMM_ALGO"); return (v && *v) ? std::atoi(v) : 5; }();
    static const int algo_nn  = [] { const char* v = std::getenv("STRATA_NC_KQ_HGEMM_ALGO_NN"); return (v && *v) ? std::atoi(v) : -1; }();
    static const int algo_tn  = [] { const char* v = std::getenv("STRATA_NC_KQ_HGEMM_ALGO_TN"); return (v && *v) ? std::atoi(v) : -1; }();
    static const int algo_n4740 = [] { const char* v = std::getenv("STRATA_NC_KQ_HGEMM_ALGO_N4740"); return (v && *v) ? std::atoi(v) : -1; }();
    int al = algo_all;
    if (opA == CUBLAS_OP_N && algo_nn >= 0) al = algo_nn;
    if (opA == CUBLAS_OP_T && algo_tn >= 0) al = algo_tn;
    if (N == 4740 && algo_n4740 >= 0) al = algo_n4740;
    const __half ha1 = __float2half(1.0f), hb0 = __float2half(0.0f);
    if (al >= 0 && al <= 23) {
        if (cublasGemmEx(handle, opA, opB, N, M, K, &ha1,
                         A, CUDA_R_16F, lda, B, CUDA_R_16F, ldb, &hb0,
                         C, CUDA_R_16F, ldc, CUBLAS_COMPUTE_16F,
                         (cublasGemmAlgo_t)(CUBLAS_GEMM_ALGO0 + al)) == CUBLAS_STATUS_SUCCESS) {
            return;
        }
    }
    cublasHgemm(handle, opA, opB, N, M, K, &ha1, A, lda, B, ldb, &hb0, C, ldc);
}

static inline bool nc_hgemm_sm60_enabled(int dev) {
    static const int env = [] {
        const char* v = std::getenv("STRATA_NC_HGEMM_SM60");
        return v ? std::atoi(v) : 1;
    }();
    return env != 0 && nc_device_sm_version(dev) == 60;
}

static inline bool nc_q8_w8a16_sm60_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_Q8_W8A16");
        if (v) return std::atoi(v) != 0;
        int dev = 0;
        cudaGetDevice(&dev);
        return nc_device_sm_version(dev) == 60;
    }();
    return on;
}


// ---- Planar Q6_P (6.50 bpw G32, 4+2 bit-plane) sm_60 LOP3.0xEA/PRMT + HFMA2 kernels ----
// Byte i of hi_blk[0..3] (first 16 weights) / hi_blk[4..7] (second 16 weights) packs:
//   [1:0] = (u[i]      >> 4) & 3  -> (hi << 4) & 0x30303030u  (part=0, w0)
//   [3:2] = (u[i + 4]  >> 4) & 3  -> (hi << 2) & 0x30303030u  (part=0, w1)
//   [5:4] = (u[i + 8]  >> 4) & 3  ->  hi       & 0x30303030u  (part=1, w0, 0 shifts!)
//   [7:6] = (u[i + 12] >> 4) & 3  -> (hi >> 2) & 0x30303030u  (part=1, w1)
static __device__ __forceinline__ uint32_t kq_lop3_0xEA(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return (a & b) | c;
#endif
}

template <typename OutT, int MC, int R, int WPB>
__global__ void __launch_bounds__(WPB * 32)
k_q6p_pers_bf16_t(const __nv_bfloat16* __restrict__ A,
                  const uint8_t* __restrict__ lo_base,
                  const uint8_t* __restrict__ hi_base,
                  const uint16_t* __restrict__ d_base,
                  OutT* __restrict__ C, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    extern __shared__ uint4 smem_u4[];
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = K >> 5, half_K = K >> 1, qtr_K = K >> 2, K8 = K >> 3;
    const int bl = lane >> 1, half = lane & 1;
    const int n_sub = nb >> 4;
    const float sc = 1.0f / 16.0f;
    for (int i = threadIdx.x; i < K8; i += WPB * 32) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            uint4 bv = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + i);
            smem_u4[m * K8 + i] = kq_bf16x8_to_f16x8_scaled(bv, sc);
        }
    }
    __syncthreads();
    const __half2 bias = __float2half2_rn(1056.0f);
    const int rows_per_blk = WPB * R;
    const int stride = gridDim.x * rows_per_blk;
    for (int row_blk = blockIdx.x * rows_per_blk; row_blk < N; row_blk += stride) {
        const int row0 = row_blk + warp_id * R;
        if (row0 >= N) continue;
        const uint8_t* lo_p[R];
        const uint8_t* hi_p[R];
        const uint16_t* d_p[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int rr = (row0 + r < N) ? (row0 + r) : 0;
            lo_p[r] = lo_base + (size_t)rr * half_K + (bl << 4) + (half << 3);
            hi_p[r] = hi_base + (size_t)rr * qtr_K  + (bl << 3) + (half << 2);
            d_p[r]  = d_base  + (size_t)rr * nb     + bl;
        }
        float acc[R][MC];
        #pragma unroll
        for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
        #pragma unroll 1
        for (int sub = 0; sub < n_sub; ++sub) {
            const int bs = sub * 16;
            uint2 qlo[R];
            uint32_t qhi[R];
            float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                qlo[r] = __ldg(reinterpret_cast<const uint2*>(lo_p[r] + (bs << 4)));
                qhi[r] = __ldg(reinterpret_cast<const uint32_t*>(hi_p[r] + (bs << 3)));
                dw[r]  = 16.0f * __half2float(__ushort_as_half(__ldg(d_p[r] + bs)));
            }
            const int aoff = (sub << 6) + (lane << 1);
            __half2 s2[R][MC];
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) s2[r][m] = __float2half2_rn(0.0f);
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                __half2 a[MC][4];
                #pragma unroll
                for (int m = 0; m < MC; ++m) *reinterpret_cast<uint4*>(&a[m][0]) = smem_u4[m * K8 + aoff + part];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t hi_w = qhi[r];
                    const uint32_t w0 = part
                        ? kq_lop3_0xEA(qlo[r].x >> 4, 0x0F0F0F0Fu, hi_w & 0x30303030u)
                        : kq_lop3_0xEA(qlo[r].x,      0x0F0F0F0Fu, (hi_w << 4) & 0x30303030u);
                    const uint32_t w1 = part
                        ? kq_lop3_0xEA(qlo[r].y >> 4, 0x0F0F0F0Fu, (hi_w >> 2) & 0x30303030u)
                        : kq_lop3_0xEA(qlo[r].y,      0x0F0F0F0Fu, (hi_w << 2) & 0x30303030u);
                    const uint32_t h00 = __byte_perm(w0, 0x64006400u, 0x5150u);
                    const uint32_t h01 = __byte_perm(w0, 0x64006400u, 0x5352u);
                    const uint32_t h10 = __byte_perm(w1, 0x64006400u, 0x5150u);
                    const uint32_t h11 = __byte_perm(w1, 0x64006400u, 0x5352u);
                    const __half2 x00 = __hsub2(*reinterpret_cast<const __half2*>(&h00), bias);
                    const __half2 x01 = __hsub2(*reinterpret_cast<const __half2*>(&h01), bias);
                    const __half2 x10 = __hsub2(*reinterpret_cast<const __half2*>(&h10), bias);
                    const __half2 x11 = __hsub2(*reinterpret_cast<const __half2*>(&h11), bias);
                    #pragma unroll
                    for (int m = 0; m < MC; ++m) {
                        s2[r][m] = __hfma2(a[m][0], x00, s2[r][m]);
                        s2[r][m] = __hfma2(a[m][1], x01, s2[r][m]);
                        s2[r][m] = __hfma2(a[m][2], x10, s2[r][m]);
                        s2[r][m] = __hfma2(a[m][3], x11, s2[r][m]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) {
                float2 sf = __half22float2(s2[r][m]);
                acc[r][m] = fmaf(sf.x + sf.y, dw[r], acc[r][m]);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row0 + r;
            if (row < N) for (int m = 0; m < MC; ++m) {
                float s = kq_warp_sum(acc[r][m]);
                if (lane == 0) {
                    if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                    else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
                }
            }
        }
    }
#endif
}

template <typename OutT, int MC, int R, int QWPB>
__global__ void __launch_bounds__(QWPB * 8)
k_q6p_pers_k256_q8(const __nv_bfloat16* __restrict__ A,
                   const uint8_t* __restrict__ lo_base,
                   const uint8_t* __restrict__ hi_base,
                   const uint16_t* __restrict__ d_base,
                   OutT* __restrict__ C, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    extern __shared__ uint4 smem_u4[];
    const int qw_id = threadIdx.x >> 3, qlane = threadIdx.x & 7;
    const int nb = K >> 5, half_K = K >> 1, qtr_K = K >> 2, K8 = K >> 3;
    const int bl = qlane >> 1, half = qlane & 1;
    const int n_sub = nb >> 2;
    const float sc = 1.0f / 16.0f;
    for (int i = threadIdx.x; i < K8; i += QWPB * 8) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            uint4 bv = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + i);
            smem_u4[m * K8 + i] = kq_bf16x8_to_f16x8_scaled(bv, sc);
        }
    }
    __syncthreads();
    const __half2 bias = __float2half2_rn(1056.0f);
    const int rows_per_blk = QWPB * R;
    const int stride = gridDim.x * rows_per_blk;
    for (int row_blk = blockIdx.x * rows_per_blk; row_blk < N; row_blk += stride) {
        const int row0 = row_blk + qw_id * R;
        if (row0 >= N) continue;
        const uint8_t* lo_p[R];
        const uint8_t* hi_p[R];
        const uint16_t* d_p[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int rr = (row0 + r < N) ? (row0 + r) : 0;
            lo_p[r] = lo_base + (size_t)rr * half_K + (bl << 4) + (half << 3);
            hi_p[r] = hi_base + (size_t)rr * qtr_K  + (bl << 3) + (half << 2);
            d_p[r]  = d_base  + (size_t)rr * nb     + bl;
        }
        float acc[R][MC];
        #pragma unroll
        for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
        #pragma unroll 1
        for (int sub = 0; sub < n_sub; ++sub) {
            const int bs = sub * 4;
            uint2 qlo[R];
            uint32_t qhi[R];
            float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                qlo[r] = __ldg(reinterpret_cast<const uint2*>(lo_p[r] + (bs << 4)));
                qhi[r] = __ldg(reinterpret_cast<const uint32_t*>(hi_p[r] + (bs << 3)));
                dw[r]  = 16.0f * __half2float(__ushort_as_half(__ldg(d_p[r] + bs)));
            }
            const int aoff = (sub << 4) + (qlane << 1);
            __half2 s2[R][MC];
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) s2[r][m] = __float2half2_rn(0.0f);
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                __half2 a[MC][4];
                #pragma unroll
                for (int m = 0; m < MC; ++m) *reinterpret_cast<uint4*>(&a[m][0]) = smem_u4[m * K8 + aoff + part];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t hi_w = qhi[r];
                    const uint32_t w0 = part
                        ? kq_lop3_0xEA(qlo[r].x >> 4, 0x0F0F0F0Fu, hi_w & 0x30303030u)
                        : kq_lop3_0xEA(qlo[r].x,      0x0F0F0F0Fu, (hi_w << 4) & 0x30303030u);
                    const uint32_t w1 = part
                        ? kq_lop3_0xEA(qlo[r].y >> 4, 0x0F0F0F0Fu, (hi_w >> 2) & 0x30303030u)
                        : kq_lop3_0xEA(qlo[r].y,      0x0F0F0F0Fu, (hi_w << 2) & 0x30303030u);
                    const uint32_t h00 = __byte_perm(w0, 0x64006400u, 0x5150u);
                    const uint32_t h01 = __byte_perm(w0, 0x64006400u, 0x5352u);
                    const uint32_t h10 = __byte_perm(w1, 0x64006400u, 0x5150u);
                    const uint32_t h11 = __byte_perm(w1, 0x64006400u, 0x5352u);
                    const __half2 x00 = __hsub2(*reinterpret_cast<const __half2*>(&h00), bias);
                    const __half2 x01 = __hsub2(*reinterpret_cast<const __half2*>(&h01), bias);
                    const __half2 x10 = __hsub2(*reinterpret_cast<const __half2*>(&h10), bias);
                    const __half2 x11 = __hsub2(*reinterpret_cast<const __half2*>(&h11), bias);
                    #pragma unroll
                    for (int m = 0; m < MC; ++m) {
                        s2[r][m] = __hfma2(a[m][0], x00, s2[r][m]);
                        s2[r][m] = __hfma2(a[m][1], x01, s2[r][m]);
                        s2[r][m] = __hfma2(a[m][2], x10, s2[r][m]);
                        s2[r][m] = __hfma2(a[m][3], x11, s2[r][m]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) {
                float2 sf = __half22float2(s2[r][m]);
                acc[r][m] = fmaf(sf.x + sf.y, dw[r], acc[r][m]);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row0 + r;
            if (row < N) for (int m = 0; m < MC; ++m) {
                float s = kq_qsum8(acc[r][m]);
                if (qlane == 0) {
                    if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                    else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
                }
            }
        }
    }
#endif
}

template <typename OutT, int MC, int R>
__global__ void __launch_bounds__(128, 8)
k_q6p_gemv_t(const __nv_bfloat16* __restrict__ A,
             const uint8_t* __restrict__ lo_base,
             const uint8_t* __restrict__ hi_base,
             const uint16_t* __restrict__ d_base,
             OutT* __restrict__ C, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * R;
    if (row0 >= N) return;
    const int nb = K >> 5;
    const int half_K = K >> 1;
    const int qtr_K  = K >> 2;
    const uint8_t* lo_r[R];
    const uint8_t* hi_r[R];
    const uint16_t* d_r[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        lo_r[r] = (row < N) ? (lo_base + (size_t)row * half_K) : nullptr;
        hi_r[r] = (row < N) ? (hi_base + (size_t)row * qtr_K)  : nullptr;
        d_r[r]  = (row < N) ? (d_base  + (size_t)row * nb)     : nullptr;
    }
    float acc[R][MC];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;

    const int bl   = lane >> 1;
    const int half = lane & 1;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const __half2 bias_1056 = __float2half2_rn(1056.0f);
    const float inv16 = 1.0f / 16.0f;
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            const int elem_off = (b << 5) + (half << 4);
            const int lo_off   = (b << 4) + (half << 3);
            const int hi_off   = (b << 3) + (half << 2);
            uint2 qlo[R];
            uint32_t qhi[R];
            float dw16[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (lo_r[r]) {
                    qlo[r]  = __ldg(reinterpret_cast<const uint2*>(lo_r[r] + lo_off));
                    qhi[r]  = __ldg(reinterpret_cast<const uint32_t*>(hi_r[r] + hi_off));
                    dw16[r] = 16.0f * __half2float(__ushort_as_half(__ldg(d_r[r] + b)));
                } else {
                    qlo[r]  = make_uint2(0u, 0u);
                    qhi[r]  = 0u;
                    dw16[r] = 0.0f;
                }
            }
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const uint4* ap = reinterpret_cast<const uint4*>(A + (int64_t)m * K + elem_off);
                const uint4 av0 = __ldg(ap);
                const uint4 av1 = __ldg(ap + 1);
                const __nv_bfloat16* ab0 = reinterpret_cast<const __nv_bfloat16*>(&av0);
                const __nv_bfloat16* ab1 = reinterpret_cast<const __nv_bfloat16*>(&av1);
                __half2 ah[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    ah[i]     = __floats2half2_rn(kq_bf16_to_f32(ab0[2 * i]) * inv16,
                                                  kq_bf16_to_f32(ab0[2 * i + 1]) * inv16);
                    ah[i + 4] = __floats2half2_rn(kq_bf16_to_f32(ab1[2 * i]) * inv16,
                                                  kq_bf16_to_f32(ab1[2 * i + 1]) * inv16);
                }
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (lo_r[r]) {
                        __half2 s2 = __float2half2_rn(0.0f);
                        const uint32_t hi_w = qhi[r];
                        const uint32_t words[4] = {
                            kq_lop3_0xEA(qlo[r].x,      0x0F0F0F0Fu, (hi_w << 4) & 0x30303030u),
                            kq_lop3_0xEA(qlo[r].y,      0x0F0F0F0Fu, (hi_w << 2) & 0x30303030u),
                            kq_lop3_0xEA(qlo[r].x >> 4, 0x0F0F0F0Fu,  hi_w       & 0x30303030u),
                            kq_lop3_0xEA(qlo[r].y >> 4, 0x0F0F0F0Fu, (hi_w >> 2) & 0x30303030u)
                        };
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const uint32_t h01_u = __byte_perm(words[u], 0x64006400u, 0x5150u);
                            const uint32_t h23_u = __byte_perm(words[u], 0x64006400u, 0x5352u);
                            const __half2 w01 = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias_1056);
                            const __half2 w23 = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias_1056);
                            s2 = __hfma2(ah[u * 2 + 0], w01, s2);
                            s2 = __hfma2(ah[u * 2 + 1], w23, s2);
                        }
                        const float2 sf = __half22float2(s2);
                        acc[r][m] = fmaf(sf.x + sf.y, dw16[r], acc[r][m]);
                    }
                }
            }
        }
    }
#else
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            const int elem_off = (b << 5) + (half << 4);
            const int lo_off   = (b << 4) + (half << 3);
            const int hi_off   = (b << 3) + (half << 2);
            float dw[R];
            float wf[R][16];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (lo_r[r]) {
                    dw[r] = __half2float(__ushort_as_half(__ldg(d_r[r] + b)));
                    const uint2 ql = __ldg(reinterpret_cast<const uint2*>(lo_r[r] + lo_off));
                    const uint32_t qh = __ldg(reinterpret_cast<const uint32_t*>(hi_r[r] + hi_off));
                    const uint32_t words[4] = {
                        (ql.x      & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u),
                        (ql.y      & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u),
                        ((ql.x>>4) & 0x0F0F0F0Fu) | ( qh       & 0x30303030u),
                        ((ql.y>>4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u)
                    };
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const uint32_t w = words[u];
                        wf[r][u * 4 + 0] = (float)((int)(w & 0xFFu) - 32);
                        wf[r][u * 4 + 1] = (float)((int)((w >> 8) & 0xFFu) - 32);
                        wf[r][u * 4 + 2] = (float)((int)((w >> 16) & 0xFFu) - 32);
                        wf[r][u * 4 + 3] = (float)((int)((w >> 24) & 0xFFu) - 32);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const uint4* ap = reinterpret_cast<const uint4*>(A + (int64_t)m * K + elem_off);
                const uint4 av0 = __ldg(ap);
                const uint4 av1 = __ldg(ap + 1);
                const __nv_bfloat16* ab0 = reinterpret_cast<const __nv_bfloat16*>(&av0);
                const __nv_bfloat16* ab1 = reinterpret_cast<const __nv_bfloat16*>(&av1);
                float af[16];
                #pragma unroll
                for (int i = 0; i < 8; ++i) af[i]     = kq_bf16_to_f32(ab0[i]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) af[i + 8] = kq_bf16_to_f32(ab1[i]);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (lo_r[r]) {
                        float s = af[0] * wf[r][0];
                        #pragma unroll
                        for (int i = 1; i < 16; ++i) s = fmaf(af[i], wf[r][i], s);
                        acc[r][m] = fmaf(s, dw[r], acc[r][m]);
                    }
                }
            }
        }
    }
#endif
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row < N) {
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                float s = kq_warp_sum(acc[r][m]);
                if (lane == 0) {
                    if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                    else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
                }
            }
        }
    }
}

template <typename OutT>
static void launch_q6p_gemv(const __nv_bfloat16* A, const uint8_t* W, OutT* C,
                            int mc, int N, int K, cudaStream_t stream) {
    if (mc <= 0) return;
    const size_t lo_bytes = nc_q6p_lo_bytes(N, K);
    const size_t hi_bytes = nc_q6p_hi_bytes(N, K);
    const uint8_t* lo_base = W;
    const uint8_t* hi_base = W + lo_bytes;
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(W + lo_bytes + hi_bytes);
    if (nc_q8p_pers_enabled() && mc >= 1 && mc <= 4 && (K % 512 == 0)) {
        int dev = 0; cudaGetDevice(&dev);
        const size_t sm = (size_t)mc * (size_t)K * 2u;
        if (nc_is_sm60_cached(dev) && sm <= 32768u) {
            const int smc = nc_sm_count_cached(dev);
            const int blks_sm = (int)(65536u / sm);
            // Measured on GP100 (sm_60, #294 B3 + q6p_w16_check):
            // - At mc==3, WPB=16 R=2 (cap 2/SM = 1024 thr/SM, 50% occ) beats/matches WPB=8 on:
            //   18528x3072 (GDP w_fused_in), 12288x3072 (dense.w1, -5.2us/1.07x), and 3072x4096 (shared_w2, -5.9us/1.20x).
            // - On 3072x4096 (K>=4096), WPB=16 wins across all mc==1..4.
            // - On 4096x3072 and M=1,2,4 tall matrices, WPB=8 (cap 4/SM) remains fastest.
            const int cap8 = smc * ((blks_sm < nc_q8p_blks_sm_cap()) ? blks_sm : nc_q8p_blks_sm_cap());
            const int need8 = (N + 15) / 16;
            const int cap16 = smc * ((blks_sm < 2) ? blks_sm : 2);
            const int need16 = (N + 31) / 32;
            const bool use_w16 = nc_q8p_w16_enabled() && (need16 > 0) && (
                (mc == 3 && ((blks_sm == 2 && need8 > cap8 && need16 <= cap16) || N >= 12288)) ||
                (K >= 4096 && need16 <= cap16));
            if (use_w16) {
                const int pg16 = (need16 < cap16) ? need16 : cap16;
                switch (mc) {
                    case 1: k_q6p_pers_bf16_t<OutT, 1, 2, 16><<<pg16, 512, sm, stream>>>(A, lo_base, hi_base, d_base, C, N, K); return;
                    case 2: k_q6p_pers_bf16_t<OutT, 2, 2, 16><<<pg16, 512, sm, stream>>>(A, lo_base, hi_base, d_base, C, N, K); return;
                    case 3: k_q6p_pers_bf16_t<OutT, 3, 2, 16><<<pg16, 512, sm, stream>>>(A, lo_base, hi_base, d_base, C, N, K); return;
                    case 4: k_q6p_pers_bf16_t<OutT, 4, 2, 16><<<pg16, 512, sm, stream>>>(A, lo_base, hi_base, d_base, C, N, K); return;
                    default: break;
                }
            }
            const int pg = (need8 < cap8) ? need8 : cap8;
            if (pg > 0) {
                switch (mc) {
                    case 1: k_q6p_pers_bf16_t<OutT, 1, 2, 8><<<pg, 256, sm, stream>>>(A, lo_base, hi_base, d_base, C, N, K); return;
                    case 2: k_q6p_pers_bf16_t<OutT, 2, 2, 8><<<pg, 256, sm, stream>>>(A, lo_base, hi_base, d_base, C, N, K); return;
                    case 3: k_q6p_pers_bf16_t<OutT, 3, 2, 8><<<pg, 256, sm, stream>>>(A, lo_base, hi_base, d_base, C, N, K); return;
                    case 4: k_q6p_pers_bf16_t<OutT, 4, 2, 8><<<pg, 256, sm, stream>>>(A, lo_base, hi_base, d_base, C, N, K); return;
                    default: break;
                }
            }
        }
    }
    if (nc_q8p_pers_enabled() && nc_q8p_k256_enabled() && mc >= 1 && mc <= 4 && (K % 256 == 0) && (K % 512 != 0)) {
        int dev = 0; cudaGetDevice(&dev);
        const size_t sm = (size_t)mc * (size_t)K * 2u;
        if (nc_is_sm60_cached(dev) && sm <= 24576u) {
            const int smc = nc_sm_count_cached(dev);
            const int blks_sm = (int)(65536u / sm);
            const int cap = smc * ((blks_sm < nc_q8p_blks_sm_cap()) ? blks_sm : nc_q8p_blks_sm_cap());
            const int need1 = (N + 31) / 32;
            const int need2 = (N + 63) / 64;
            const int pg1 = (need1 < cap) ? need1 : cap;
            const int pg2 = (need2 < cap) ? need2 : cap;
            if (pg1 > 0 && pg2 > 0) {
                switch (mc) {
                    case 1: k_q6p_pers_k256_q8<OutT, 1, 1, 32><<<pg1, 256, sm, stream>>>(A, lo_base, hi_base, d_base, C, N, K); return;
                    case 2: k_q6p_pers_k256_q8<OutT, 2, 2, 32><<<pg2, 256, sm, stream>>>(A, lo_base, hi_base, d_base, C, N, K); return;
                    case 3: k_q6p_pers_k256_q8<OutT, 3, 2, 32><<<pg2, 256, sm, stream>>>(A, lo_base, hi_base, d_base, C, N, K); return;
                    case 4: k_q6p_pers_k256_q8<OutT, 4, 2, 32><<<pg2, 256, sm, stream>>>(A, lo_base, hi_base, d_base, C, N, K); return;
                    default: break;
                }
            }
        }
    }
    const int grid = (N + 7) / 8;
    switch (mc) {
        case 1: k_q6p_gemv_t<OutT, 1, 2><<<grid, 128, 0, stream>>>(A, lo_base, hi_base, d_base, C, N, K); break;
        case 2: k_q6p_gemv_t<OutT, 2, 2><<<grid, 128, 0, stream>>>(A, lo_base, hi_base, d_base, C, N, K); break;
        case 3: k_q6p_gemv_t<OutT, 3, 2><<<grid, 128, 0, stream>>>(A, lo_base, hi_base, d_base, C, N, K); break;
        case 4: k_q6p_gemv_t<OutT, 4, 2><<<grid, 128, 0, stream>>>(A, lo_base, hi_base, d_base, C, N, K); break;
        case 5: k_q6p_gemv_t<OutT, 5, 2><<<grid, 128, 0, stream>>>(A, lo_base, hi_base, d_base, C, N, K); break;
        case 6: k_q6p_gemv_t<OutT, 6, 2><<<grid, 128, 0, stream>>>(A, lo_base, hi_base, d_base, C, N, K); break;
        case 7: k_q6p_gemv_t<OutT, 7, 2><<<grid, 128, 0, stream>>>(A, lo_base, hi_base, d_base, C, N, K); break;
        default: k_q6p_gemv_t<OutT, 8, 2><<<grid, 128, 0, stream>>>(A, lo_base, hi_base, d_base, C, N, K); break;
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q6p(const uint8_t* __restrict__ lo_base, const uint8_t* __restrict__ hi_base,
              const uint16_t* __restrict__ d_base, DstT* __restrict__ dst, int64_t nb) {
    const int64_t b = (int64_t)blockIdx.x * 16 + (threadIdx.x >> 3);
    const int g = threadIdx.x & 7;
    if (b >= nb) return;
    const float d = __half2float(__ushort_as_half(__ldg(d_base + b)));
    const int h = g >> 2;
    const int is_hi = (g >> 1) & 1;
    const int sub = g & 1;
    const uint32_t lo_raw = __ldg(reinterpret_cast<const uint32_t*>(lo_base + b * 16 + h * 8 + sub * 4));
    const uint32_t hi_raw = __ldg(reinterpret_cast<const uint32_t*>(hi_base + b * 8 + h * 4));
    const uint32_t lo4 = is_hi ? ((lo_raw >> 4) & 0x0F0F0F0Fu) : (lo_raw & 0x0F0F0F0Fu);
    const uint32_t hi_mask = (is_hi == 0)
        ? ((sub == 0 ? (hi_raw << 4) : (hi_raw << 2)) & 0x30303030u)
        : ((sub == 0 ?  hi_raw       : (hi_raw >> 2)) & 0x30303030u);
    const uint32_t u = lo4 | hi_mask;
    const float f0 = d * (float)((int)(u & 0xFFu) - 32);
    const float f1 = d * (float)((int)((u >> 8) & 0xFFu) - 32);
    const float f2 = d * (float)((int)((u >> 16) & 0xFFu) - 32);
    const float f3 = d * (float)((int)((u >> 24) & 0xFFu) - 32);
    if constexpr (std::is_same_v<DstT, __half>) {
        const __half2 h01 = __floats2half2_rn(f0, f1);
        const __half2 h23 = __floats2half2_rn(f2, f3);
        uint2 out2;
        memcpy(&out2.x, &h01, 4);
        memcpy(&out2.y, &h23, 4);
        reinterpret_cast<uint2*>(dst + b * 32)[g] = out2;
    } else {
        DstT* out = dst + b * 32 + g * 4;
        out[0] = cvt_f32_dst<DstT>(f0);
        out[1] = cvt_f32_dst<DstT>(f1);
        out[2] = cvt_f32_dst<DstT>(f2);
        out[3] = cvt_f32_dst<DstT>(f3);
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q8p(const int8_t* __restrict__ qs_base, const uint16_t* __restrict__ d_base,
              DstT* __restrict__ dst, int64_t nb) {
    const int64_t b = (int64_t)blockIdx.x * 16 + (threadIdx.x >> 3);
    const int g = threadIdx.x & 7;
    if (b >= nb) return;
    const float d = __half2float(__ushort_as_half(__ldg(d_base + b)));
    const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(qs_base + b * 32 + g * 4));
    const float f0 = d * (float)(int8_t)(q4 & 0xFFu);
    const float f1 = d * (float)(int8_t)((q4 >> 8) & 0xFFu);
    const float f2 = d * (float)(int8_t)((q4 >> 16) & 0xFFu);
    const float f3 = d * (float)(int8_t)((q4 >> 24) & 0xFFu);
    if constexpr (std::is_same_v<DstT, __half>) {
        const __half2 h01 = __floats2half2_rn(f0, f1);
        const __half2 h23 = __floats2half2_rn(f2, f3);
        uint2 out2;
        memcpy(&out2.x, &h01, 4);
        memcpy(&out2.y, &h23, 4);
        reinterpret_cast<uint2*>(dst + b * 32)[g] = out2;
    } else {
        DstT* out = dst + b * 32 + g * 4;
        out[0] = cvt_f32_dst<DstT>(f0);
        out[1] = cvt_f32_dst<DstT>(f1);
        out[2] = cvt_f32_dst<DstT>(f2);
        out[3] = cvt_f32_dst<DstT>(f3);
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q4p(const uint8_t* __restrict__ qs_base, const uint16_t* __restrict__ d_base,
              DstT* __restrict__ dst, int64_t nb) {
    const int64_t b = (int64_t)blockIdx.x * 16 + (threadIdx.x >> 3);
    const int g = threadIdx.x & 7;
    if (b >= nb) return;
    const float d = __half2float(__ushort_as_half(__ldg(d_base + b)));
    const int h = g >> 2;
    const int is_hi = (g >> 1) & 1;
    const int sub = g & 1;
    const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(qs_base + b * 16 + h * 8 + sub * 4));
    const uint32_t u = is_hi ? ((raw >> 4) & 0x0F0F0F0Fu) : (raw & 0x0F0F0F0Fu);
    const float f0 = d * (float)((int)(u & 0xFFu) - 8);
    const float f1 = d * (float)((int)((u >> 8) & 0xFFu) - 8);
    const float f2 = d * (float)((int)((u >> 16) & 0xFFu) - 8);
    const float f3 = d * (float)((int)((u >> 24) & 0xFFu) - 8);
    if constexpr (std::is_same_v<DstT, __half>) {
        const __half2 h01 = __floats2half2_rn(f0, f1);
        const __half2 h23 = __floats2half2_rn(f2, f3);
        uint2 out2;
        memcpy(&out2.x, &h01, 4);
        memcpy(&out2.y, &h23, 4);
        reinterpret_cast<uint2*>(dst + b * 32)[g] = out2;
    } else {
        DstT* out = dst + b * 32 + g * 4;
        out[0] = cvt_f32_dst<DstT>(f0);
        out[1] = cvt_f32_dst<DstT>(f1);
        out[2] = cvt_f32_dst<DstT>(f2);
        out[3] = cvt_f32_dst<DstT>(f3);
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q8_0(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb) {
    const int64_t b = (int64_t)blockIdx.x * 16 + (threadIdx.x >> 3);
    const int g = threadIdx.x & 7;
    if (b >= nb) return;
    const uint8_t* p = src + b * 34;
    const float d = ld_f16_f32(p);
    const uint32_t q4 = ld_u32_a2(p + 2 + g * 4);
    const float f0 = d * (float)(int8_t)(q4 & 0xFFu);
    const float f1 = d * (float)(int8_t)((q4 >> 8) & 0xFFu);
    const float f2 = d * (float)(int8_t)((q4 >> 16) & 0xFFu);
    const float f3 = d * (float)(int8_t)((q4 >> 24) & 0xFFu);
    if constexpr (std::is_same_v<DstT, __half>) {
        const __half2 h01 = __floats2half2_rn(f0, f1);
        const __half2 h23 = __floats2half2_rn(f2, f3);
        uint2 out2;
        memcpy(&out2.x, &h01, 4);
        memcpy(&out2.y, &h23, 4);
        reinterpret_cast<uint2*>(dst + b * 32)[g] = out2;
    } else {
        DstT* out = dst + b * 32 + g * 4;
        out[0] = cvt_f32_dst<DstT>(f0);
        out[1] = cvt_f32_dst<DstT>(f1);
        out[2] = cvt_f32_dst<DstT>(f2);
        out[3] = cvt_f32_dst<DstT>(f3);
    }
}

__global__ void k_kq_bf16_to_f16(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n) {
    const int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(in + i));
        const __half2 h01 = __floats2half2_rn(__uint_as_float((v.x & 0xFFFFu) << 16),
                                              __uint_as_float(v.x & 0xFFFF0000u));
        const __half2 h23 = __floats2half2_rn(__uint_as_float((v.y & 0xFFFFu) << 16),
                                              __uint_as_float(v.y & 0xFFFF0000u));
        uint2 o2;
        memcpy(&o2.x, &h01, 4);
        memcpy(&o2.y, &h23, 4);
        *reinterpret_cast<uint2*>(out + i) = o2;
    } else {
        for (int64_t j = i; j < n; ++j) out[j] = __float2half(kq_bf16_to_f32(in[j]));
    }
}

__global__ void k_kq_bf16_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_bf16_to_f32(in[i]);
}

__global__ void k_kq_f32_to_bf16(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_f32_to_bf16(in[i]);
}

__global__ void k_kq_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    const int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(in + i));
        __half2 h01, h23;
        memcpy(&h01, &v.x, 4);
        memcpy(&h23, &v.y, 4);
        const float2 f01 = __half22float2(h01);
        const float2 f23 = __half22float2(h23);
        const __nv_bfloat16 b0 = kq_f32_to_bf16(f01.x);
        const __nv_bfloat16 b1 = kq_f32_to_bf16(f01.y);
        const __nv_bfloat16 b2 = kq_f32_to_bf16(f23.x);
        const __nv_bfloat16 b3 = kq_f32_to_bf16(f23.y);
        uint16_t r0, r1, r2, r3;
        memcpy(&r0, &b0, 2); memcpy(&r1, &b1, 2);
        memcpy(&r2, &b2, 2); memcpy(&r3, &b3, 2);
        uint2 o2;
        o2.x = (uint32_t)r0 | ((uint32_t)r1 << 16);
        o2.y = (uint32_t)r2 | ((uint32_t)r3 << 16);
        *reinterpret_cast<uint2*>(out + i) = o2;
    } else {
        for (int64_t j = i; j < n; ++j) out[j] = kq_f32_to_bf16(__half2float(in[j]));
    }
}

// P5-10b K4-4: 2D grid eliminates 64-bit software div (159 XMADs + MUFU.RCP -> 0 div!).
__global__ void __launch_bounds__(256)
k_kq_f16_to_bf16_strided_vec4(
    const __half* __restrict__ in, __nv_bfloat16* __restrict__ out,
    int M, int nt, int ldo) {
    const int nt4 = nt >> 2;
    const int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= nt4) return;
    for (int m = (int)blockIdx.y; m < M; m += (int)gridDim.y) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(in + (int64_t)m * nt) + c4);
        __half2 h01, h23;
        memcpy(&h01, &v.x, 4);
        memcpy(&h23, &v.y, 4);
        const float2 f01 = __half22float2(h01);
        const float2 f23 = __half22float2(h23);
        const __nv_bfloat16 b0 = kq_f32_to_bf16(f01.x);
        const __nv_bfloat16 b1 = kq_f32_to_bf16(f01.y);
        const __nv_bfloat16 b2 = kq_f32_to_bf16(f23.x);
        const __nv_bfloat16 b3 = kq_f32_to_bf16(f23.y);
        uint16_t r0, r1, r2, r3;
        memcpy(&r0, &b0, 2); memcpy(&r1, &b1, 2);
        memcpy(&r2, &b2, 2); memcpy(&r3, &b3, 2);
        uint2 o2;
        o2.x = (uint32_t)r0 | ((uint32_t)r1 << 16);
        o2.y = (uint32_t)r2 | ((uint32_t)r3 << 16);
        *reinterpret_cast<uint2*>(out + (int64_t)m * ldo + (c4 << 2)) = o2;
    }
}

__global__ void __launch_bounds__(256)
k_kq_f16_to_bf16_strided_scalar(
    const __half* __restrict__ in, __nv_bfloat16* __restrict__ out,
    int M, int nt, int ldo) {
    const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= nt) return;
    for (int m = (int)blockIdx.y; m < M; m += (int)gridDim.y) {
        out[(int64_t)m * ldo + c] = kq_f32_to_bf16(__half2float(in[(int64_t)m * nt + c]));
    }
}

static inline void launch_kq_f16_to_bf16_strided(
    const __half* in, __nv_bfloat16* out, int M, int nt, int ldo, cudaStream_t stream) {
    if (M <= 0 || nt <= 0) return;
    if (nt == ldo) {
        k_kq_f16_to_bf16<<<(int)(((int64_t)M * nt + 1023) / 1024), 256, 0, stream>>>(
            in, out, (int64_t)M * nt);
        return;
    }
    const unsigned gy = (unsigned)((M < 65535) ? M : 65535);
    if ((nt & 3) == 0 && (ldo & 3) == 0 && ((((uintptr_t)in) & 7u) == 0) && ((((uintptr_t)out) & 7u) == 0)) {
        const int nt4 = nt >> 2;
        k_kq_f16_to_bf16_strided_vec4<<<dim3((nt4 + 255) / 256, gy), 256, 0, stream>>>(
            in, out, M, nt, ldo);
    } else {
        k_kq_f16_to_bf16_strided_scalar<<<dim3((nt + 255) / 256, gy), 256, 0, stream>>>(
            in, out, M, nt, ldo);
    }
}

__global__ void k_widen_f16_inplace_sm60(float* __restrict__ Y, int N, int ldy) {
    float* row = Y + (int64_t)blockIdx.x * ldy;
    const uint4* h4 = reinterpret_cast<const uint4*>(row);
    float4* f4 = reinterpret_cast<float4*>(row);
    const int n8 = N >> 3;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    uint4 v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * stride;
        if (idx < n8) v[k] = h4[idx];
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * stride;
        if (idx < n8) {
            const __half2* h2 = reinterpret_cast<const __half2*>(&v[k]);
            const float2 a = __half22float2(h2[0]);
            const float2 b = __half22float2(h2[1]);
            const float2 c = __half22float2(h2[2]);
            const float2 d = __half22float2(h2[3]);
            f4[2 * idx + 0] = make_float4(a.x, a.y, b.x, b.y);
            f4[2 * idx + 1] = make_float4(c.x, c.y, d.x, d.y);
        }
    }
}

// ============================================================================
// 5. Roofline GPU MoE K-Quant Batched (Decode) & Grouped (Prefill) Kernels
// ============================================================================
// Full warp (32 lanes), each holding 1 BF16-rounded float -> 1 Q8_1 block (32 elems)
__device__ __forceinline__ void kq_store_q8_block_32(
    float y, int blk, int lane, uint8_t* __restrict__ act_img, int K, size_t dsz) {
    float amax = fabsf(y);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const bool live = (amax >= 1e-30f);
    const float d  = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(y * id)));
    reinterpret_cast<int8_t*>(act_img)[blk * 32 + lane] = (int8_t)q;
    int sq = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) {
        reinterpret_cast<float*>(act_img + K)[blk] = d;
        reinterpret_cast<float*>(act_img + K + dsz)[blk] = d * (float)sq;
    }
}

template <NcQuantType QT, int R>
__global__ void __launch_bounds__(128, 4)
k_kquant_moe_w1_batched(const uint8_t* __restrict__ latent_act_img,
                        const uint8_t* const* __restrict__ w1_ptrs,
                        const int32_t* __restrict__ tok_idx,
                        __nv_bfloat16* __restrict__ inter_out,
                        int n_tasks, int L, int I,
                        size_t col_bytes, size_t dsz, float clamp_scale) {
    const int task    = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * R;
    if (task >= n_tasks || row0 >= I) return;

    const int tok = tok_idx[task];
    const uint8_t* xc = latent_act_img + (size_t)tok * col_bytes;
    const uint8_t* base = w1_ptrs[task];
    const size_t rb = kq_row_bytes_ct<QT>(L);

    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < I) ? (row0 + r) : (I - 1);
        wr[r] = base + (size_t)rr * rb;
    }

    float acc[R][1];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r][0] = 0.0f;

    warp_dot_dispatch<QT, 1, R>(wr, L, dsz, xc, col_bytes, 1, lane, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = kq_warp_sum(acc[r][0]);
        if (lane == 0 && (row0 + r) < I) {
            inter_out[(int64_t)task * I + row0 + r] = kq_f32_to_bf16(kq_clamped_relu2(s, clamp_scale));
        }
    }
}

// Fused W1 + clamped ReLU^2 + Q8_1 quantization (8 warps x 4 rows = 32 rows = 1 Q8_1 block, zero BF16 round-trip)
template <NcQuantType QT>
__global__ void __launch_bounds__(256, 2)
k_kquant_moe_w1_batched_q8(const uint8_t* __restrict__ latent_act_img,
                           const uint8_t* const* __restrict__ w1_ptrs,
                           const int32_t* __restrict__ tok_idx,
                           uint8_t* __restrict__ inter_act_img,
                           int n_tasks, int L, int I,
                           size_t l_cs, size_t l_dsz,
                           size_t i_cs, size_t i_dsz, float clamp_scale) {
    const int task    = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane    = threadIdx.x & 31;
    const int row0    = blockIdx.x * 32 + warp_id * 4;
    if (task >= n_tasks || blockIdx.x * 32 >= I) return;

    __shared__ float s_rel[32];

    const int tok = tok_idx[task];
    const uint8_t* xc = latent_act_img + (size_t)tok * l_cs;
    const uint8_t* base = w1_ptrs[task];
    const size_t rb = kq_row_bytes_ct<QT>(L);

    const uint8_t* wr[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int rr = (row0 + r < I) ? (row0 + r) : (I - 1);
        wr[r] = base + (size_t)rr * rb;
    }

    float acc[4][1] = {{0.0f}, {0.0f}, {0.0f}, {0.0f}};
    warp_dot_dispatch<QT, 1, 4>(wr, L, l_dsz, xc, l_cs, 1, lane, acc);

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float s = kq_warp_sum(acc[r][0]);
        if (lane == 0 && (row0 + r) < I) {
            s_rel[warp_id * 4 + r] = __bfloat162float(kq_f32_to_bf16(kq_clamped_relu2(s, clamp_scale)));
        }
    }
    __syncthreads();
    if (warp_id == 0) {
        kq_store_q8_block_32(s_rel[lane], blockIdx.x, lane, inter_act_img + (size_t)task * i_cs, I, i_dsz);
    }
}

template <NcQuantType QT, int R>
__global__ void __launch_bounds__(128, 4)
k_kquant_moe_w2_batched(const uint8_t* __restrict__ inter_act_img,
                        const uint8_t* const* __restrict__ w2_ptrs,
                        const int32_t* __restrict__ tok_idx,
                        const float* __restrict__ weights,
                        float* __restrict__ latent_accum,
                        int n_tasks, int L, int I,
                        size_t col_bytes, size_t dsz) {
    const int task    = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * R;
    if (task >= n_tasks || row0 >= L) return;

    const int tok = tok_idx[task];
    const float wt = weights[task];
    const uint8_t* xc = inter_act_img + (size_t)task * col_bytes;
    const uint8_t* base = w2_ptrs[task];
    const size_t rb = kq_row_bytes_ct<QT>(I);

    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < L) ? (row0 + r) : (L - 1);
        wr[r] = base + (size_t)rr * rb;
    }

    float acc[R][1];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r][0] = 0.0f;

    warp_dot_dispatch<QT, 1, R>(wr, I, dsz, xc, col_bytes, 1, lane, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = kq_warp_sum(acc[r][0]);
        if (lane == 0 && (row0 + r) < L) {
            atomicAdd(&latent_accum[(int64_t)tok * L + row0 + r], wt * s);
        }
    }
}

// Grouped Prefill (reuses each weight superblock across up to 4 tokens at a time, 0 spills!)
__global__ void __launch_bounds__(128, 8)
k_gather_act_img(const uint8_t* __restrict__ src_img,
                 const int32_t* __restrict__ tok_ids,
                 uint8_t* __restrict__ dst_img,
                 int n_tasks, size_t col_bytes) {
    const int task = blockIdx.y;
    if (task >= n_tasks) return;
    const int tok = tok_ids[task];
    const size_t n16 = col_bytes >> 4;
    const uint4* src = reinterpret_cast<const uint4*>(src_img + (size_t)tok * col_bytes);
    uint4* dst = reinterpret_cast<uint4*>(dst_img + (size_t)task * col_bytes);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = __ldg(src + i);
    }
}

template <NcQuantType QT>
__global__ void __launch_bounds__(256, 2)
k_kquant_moe_w1_grouped(const uint8_t* __restrict__ grouped_latent_img,
                        const GpuExpertGroup* __restrict__ groups,
                        int n_groups,
                        __nv_bfloat16* __restrict__ inter_out,
                        uint8_t* __restrict__ inter_act_img,
                        int L, int I, size_t col_bytes, size_t dsz,
                        size_t i_cs, size_t i_dsz, float clamp_scale) {
    const int g        = blockIdx.y;
    const int warp_id  = threadIdx.x >> 5;  // 0..7 (8 warps)
    const int lane     = threadIdx.x & 31;
    const int row_base = blockIdx.x * 32;   // 32 output rows/block -> 32x activation reuse from smem!
    if (g >= n_groups || row_base >= I) return;

    const GpuExpertGroup grp = groups[g];
    const size_t rb = kq_row_bytes_ct<QT>(L);
    const bool fuse_q8 = (inter_act_img != nullptr) && ((I & 31) == 0);

    // 8 KiB shared activation cache: holds 8*960B (Nano L=768) or 4*1920B (Flash L=1536) in ONE cooperative load!
    __shared__ uint4 s_xb_u4[512];
    __shared__ float s_rel[8][32];
    uint8_t* s_xb = reinterpret_cast<uint8_t*>(s_xb_u4);

    for (int off = 0; off < grp.count; off += 8) {
        const int nc = (grp.count - off < 8) ? (grp.count - off) : 8;
        const uint8_t* xb_g = grouped_latent_img + (size_t)(grp.tok_offset + off) * col_bytes;
        const size_t tot_bytes = (size_t)nc * col_bytes;
        const bool use_smem = (tot_bytes <= 8192u) && ((col_bytes & 15u) == 0u);
        if (use_smem) {
            const int n_u4 = (int)(tot_bytes >> 4);
            const uint4* src_u4 = reinterpret_cast<const uint4*>(xb_g);
            for (int idx = threadIdx.x; idx < n_u4; idx += 256) {
                s_xb_u4[idx] = __ldg(src_u4 + idx);
            }
            __syncthreads();
        }

        #pragma unroll 1
        for (int ri = 0; ri < 4; ++ri) {
            const int row = row_base + ri * 8 + warp_id;
            if (row < I) {
                const uint8_t* wr[1] = { grp.w1_packed + (size_t)row * rb };
                float acc[1][8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                if (use_smem) {
                    warp_dot_dispatch<QT, 8, 1, true>(wr, L, dsz, s_xb, col_bytes, nc, lane, acc);
                } else {
                    warp_dot_dispatch<QT, 8, 1, false>(wr, L, dsz, xb_g, col_bytes, nc, lane, acc);
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j < nc) {
                        float s = kq_warp_sum(acc[0][j]);
                        if (lane == 0) {
                            __nv_bfloat16 ob = kq_f32_to_bf16(kq_clamped_relu2(s, clamp_scale));
                            if (fuse_q8) {
                                s_rel[j][ri * 8 + warp_id] = __bfloat162float(ob);
                            } else {
                                inter_out[(int64_t)(grp.tok_offset + off + j) * I + row] = ob;
                            }
                        }
                    }
                }
            }
        }
        if (fuse_q8) {
            __syncthreads();
            if (warp_id < nc) {
                const int task = grp.tok_offset + off + warp_id;
                kq_store_q8_block_32(s_rel[warp_id][lane], blockIdx.x, lane,
                                     inter_act_img + (size_t)task * i_cs, I, i_dsz);
            }
            __syncthreads();
        } else if (use_smem) {
            __syncthreads();
        }
    }
}

template <NcQuantType QT>
__global__ void __launch_bounds__(256, 2)
k_kquant_moe_w2_grouped(const uint8_t* __restrict__ inter_act_img,
                        const GpuExpertGroup* __restrict__ groups,
                        int n_groups,
                        const int32_t* __restrict__ group_tok_ids,
                        const float* __restrict__ group_weights,
                        float* __restrict__ latent_accum,
                        int L, int I, size_t col_bytes, size_t dsz) {
    const int g       = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;  // 0..7 (8 rows/block -> 8x smem activation reuse!)
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 8 + warp_id;
    if (g >= n_groups) return;

    const GpuExpertGroup grp = groups[g];
    const size_t rb = kq_row_bytes_ct<QT>(I);
    const uint8_t* row_base_ptr = (row < L) ? (grp.w2_packed + (size_t)row * rb) : nullptr;

    // 10 KiB tiled shared memory: 8 tokens x 1024 weights (4 superblocks: 1024B q + 128B d + 128B s = 1280B/tok)
    __shared__ uint4 s_tile_u4[640];
    uint8_t* s_tile = reinterpret_cast<uint8_t*>(s_tile_u4);

    for (int off = 0; off < grp.count; off += 8) {
        const int nc = (grp.count - off < 8) ? (grp.count - off) : 8;
        const uint8_t* xb_g = inter_act_img + (size_t)(grp.tok_offset + off) * col_bytes;
        float acc[1][8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

        for (int k0 = 0; k0 < I; k0 += 1024) {
            const int k_tile = (I - k0 < 1024) ? (I - k0) : 1024;
            const int q_u4 = k_tile >> 4;
            const int d_f  = k_tile >> 5;
            const size_t tile_dsz = 128u;
            const size_t tile_cs  = 1280u;

            const int tot_q_u4 = nc * q_u4;
            for (int idx = threadIdx.x; idx < tot_q_u4; idx += 256) {
                const int j = idx / q_u4;
                const int u = idx - j * q_u4;
                const uint4* src = reinterpret_cast<const uint4*>(xb_g + (size_t)j * col_bytes + k0);
                reinterpret_cast<uint4*>(s_tile + (size_t)j * tile_cs)[u] = __ldg(src + u);
            }
            const int tot_df = nc * d_f;
            for (int idx = threadIdx.x; idx < tot_df; idx += 256) {
                const int j = idx / d_f;
                const int f = idx - j * d_f;
                const uint8_t* xc = xb_g + (size_t)j * col_bytes;
                const int blk_off = (k0 >> 5) + f;
                reinterpret_cast<float*>(s_tile + (size_t)j * tile_cs + k_tile)[f] =
                    __ldg(reinterpret_cast<const float*>(xc + I) + blk_off);
                reinterpret_cast<float*>(s_tile + (size_t)j * tile_cs + k_tile + tile_dsz)[f] =
                    __ldg(reinterpret_cast<const float*>(xc + I + dsz) + blk_off);
            }
            __syncthreads();

            if (row < L) {
                const uint8_t* wr[1] = { row_base_ptr + kq_row_bytes_ct<QT>(k0) };
                warp_dot_dispatch<QT, 8, 1, true>(wr, k_tile, tile_dsz, s_tile, tile_cs, nc, lane, acc);
            }
            __syncthreads();
        }

        if (row < L) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < nc) {
                    float s = kq_warp_sum(acc[0][j]);
                    if (lane == 0) {
                        const int idx = grp.tok_offset + off + j;
                        atomicAdd(&latent_accum[(int64_t)group_tok_ids[idx] * L + row], group_weights[idx] * s);
                    }
                }
            }
        }
    }
}

template <NcQuantType QT, typename OutT>
void launch_kquant_gemv_t(const uint8_t* W, const uint8_t* act_img, OutT* C,
                          int M, int N, int K, cudaStream_t stream) {
    const size_t dsz = nc_act_img_dsz(K);
    const size_t cs  = nc_act_img_col_bytes(K);
    if (M == 1) {
        if (N >= 1024) {
            const int blocks = (N + 7) / 8;
            k_kquant_gemv<QT, 1, 2, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, 1, N, K, cs, dsz);
        } else {
            const int blocks = (N + 1) / 2;
            k_kquant_gemv<QT, 1, 1, OutT, 2><<<blocks, 64, 0, stream>>>(W, act_img, C, 1, N, K, cs, dsz);
        }
    } else if (M <= 4) {
        const int blocks = (N + 3) / 4;
        k_kquant_gemv<QT, 4, 1, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, M, N, K, cs, dsz);
    } else {
        const int blocks = (N + 3) / 4;
        k_kquant_gemv<QT, 6, 1, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, M, N, K, cs, dsz);
    }
}

template <typename DstT>
void launch_dequant_t(NcQuantType qt, const uint8_t* src, DstT* dst, int64_t total_elems, cudaStream_t stream) {
    if (qt == NcQuantType::Q8_P) {
        int64_t nb = total_elems / 32;
        const size_t qs_bytes = (((size_t)total_elems) + 255u) & ~size_t(255);
        k_dequant_q8p<DstT><<<(int)((nb + 15) / 16), 128, 0, stream>>>(
            reinterpret_cast<const int8_t*>(src),
            reinterpret_cast<const uint16_t*>(src + qs_bytes),
            dst, nb);
    } else if (qt == NcQuantType::Q4_P) {
        int64_t nb = total_elems / 32;
        const size_t qs_bytes = (((size_t)(total_elems >> 1)) + 255u) & ~size_t(255);
        k_dequant_q4p<DstT><<<(int)((nb + 15) / 16), 128, 0, stream>>>(
            src,
            reinterpret_cast<const uint16_t*>(src + qs_bytes),
            dst, nb);
    } else if (qt == NcQuantType::Q6_P) {
        int64_t nb = total_elems / 32;
        const size_t lo_bytes = (((size_t)(total_elems >> 1)) + 255u) & ~size_t(255);
        const size_t hi_bytes = (((size_t)(total_elems >> 2)) + 255u) & ~size_t(255);
        k_dequant_q6p<DstT><<<(int)((nb + 15) / 16), 128, 0, stream>>>(
            src, src + lo_bytes,
            reinterpret_cast<const uint16_t*>(src + lo_bytes + hi_bytes),
            dst, nb);
    } else if (qt == NcQuantType::Q8_0) {
        int64_t nb = total_elems / 32;
        k_dequant_q8_0<DstT><<<(int)((nb + 15) / 16), 128, 0, stream>>>(src, dst, nb);
    } else {
        int64_t nsb = total_elems / 256;
        int blocks = (int)((nsb + 3) / 4);
        if (qt == NcQuantType::Q4_K)      k_dequant_q4k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb);
        else if (qt == NcQuantType::Q6_K) k_dequant_q6k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb);
        else if (qt == NcQuantType::Q5_K) k_dequant_q5k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb);
        else if (qt == NcQuantType::Q3_K) k_dequant_q3k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb);
    }
}

template <typename DstT>
static bool launch_dequant_row_tile_t(NcQuantType qt, const uint8_t* src, DstT* dst,
                                      int N, int K, int r0, int nt, cudaStream_t stream) {
    if (qt == NcQuantType::Q8_P && (K & 31) == 0) {
        const int64_t nb_row = K >> 5;
        const int64_t nb = (int64_t)nt * nb_row;
        const size_t qs_bytes = nc_q8p_qs_bytes(N, K);
        k_dequant_q8p<DstT><<<(int)((nb + 15) / 16), 128, 0, stream>>>(
            reinterpret_cast<const int8_t*>(src) + (int64_t)r0 * K,
            reinterpret_cast<const uint16_t*>(src + qs_bytes) + (int64_t)r0 * nb_row,
            dst, nb);
        return true;
    }
    if (qt == NcQuantType::Q4_P && (K & 31) == 0) {
        const int64_t nb_row = K >> 5;
        const int64_t nb = (int64_t)nt * nb_row;
        const size_t qs_bytes = nc_q4p_qs_bytes(N, K);
        k_dequant_q4p<DstT><<<(int)((nb + 15) / 16), 128, 0, stream>>>(
            src + (int64_t)r0 * (K >> 1),
            reinterpret_cast<const uint16_t*>(src + qs_bytes) + (int64_t)r0 * nb_row,
            dst, nb);
        return true;
    }
    if (qt == NcQuantType::Q6_P && (K & 31) == 0) {
        const int64_t nb_row = K >> 5;
        const int64_t nb = (int64_t)nt * nb_row;
        const size_t lo_bytes = nc_q6p_lo_bytes(N, K);
        const size_t hi_bytes = nc_q6p_hi_bytes(N, K);
        k_dequant_q6p<DstT><<<(int)((nb + 15) / 16), 128, 0, stream>>>(
            src + (int64_t)r0 * (K >> 1),
            src + lo_bytes + (int64_t)r0 * (K >> 2),
            reinterpret_cast<const uint16_t*>(src + lo_bytes + hi_bytes) + (int64_t)r0 * nb_row,
            dst, nb);
        return true;
    }
    if (qt == NcQuantType::Q8_0 && (K & 31) == 0) {
        const int64_t nb_row = K >> 5;
        const int64_t nb = (int64_t)nt * nb_row;
        k_dequant_q8_0<DstT><<<(int)((nb + 15) / 16), 128, 0, stream>>>(
            src + (int64_t)r0 * nb_row * 34, dst, nb);
        return true;
    }
    if ((K & 255) == 0 && (qt == NcQuantType::Q4_K || qt == NcQuantType::Q6_K ||
                           qt == NcQuantType::Q5_K || qt == NcQuantType::Q3_K)) {
        const int64_t nsb_row = K >> 8;
        const int64_t nsb = (int64_t)nt * nsb_row;
        const int blocks = (int)((nsb + 3) / 4);
        if (qt == NcQuantType::Q4_K)      k_dequant_q4k<DstT><<<blocks, 128, 0, stream>>>(src + (int64_t)r0 * nsb_row * 144, dst, nsb);
        else if (qt == NcQuantType::Q6_K) k_dequant_q6k<DstT><<<blocks, 128, 0, stream>>>(src + (int64_t)r0 * nsb_row * 210, dst, nsb);
        else if (qt == NcQuantType::Q5_K) k_dequant_q5k<DstT><<<blocks, 128, 0, stream>>>(src + (int64_t)r0 * nsb_row * 176, dst, nsb);
        else                              k_dequant_q3k<DstT><<<blocks, 128, 0, stream>>>(src + (int64_t)r0 * nsb_row * 110, dst, nsb);
        return true;
    }
    return false;
}

static inline int choose_balanced_row_tile(int N, int max_nt, int align) {
    if (max_nt >= N) return N;
    max_nt = (max_nt / align) * align;
    if (max_nt < align) return 0;
    const int n_tiles = (N + max_nt - 1) / max_nt;
    const int raw_even = (N + n_tiles - 1) / n_tiles;
    const int even = ((raw_even + align - 1) / align) * align;
    return (even <= max_nt) ? even : max_nt;
}

template <int MC, int R>
__global__ void __launch_bounds__(128, 8)
k_q8p_gemv_indexed_t(const __nv_bfloat16* __restrict__ A,
                     const int8_t* __restrict__ qs_base,
                     const uint16_t* __restrict__ d_base,
                     const int32_t* __restrict__ row_ids,
                     int N_sub, float* __restrict__ C, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int idx0    = (blockIdx.x * 4 + warp_id) * R;
    if (idx0 >= N_sub) return;
    const int nb = K >> 5;
    const int8_t* qs_r[R];
    const uint16_t* d_r[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int idx = idx0 + r;
        const int row = (idx < N_sub) ? __ldg(row_ids + idx) : -1;
        qs_r[r] = (row >= 0) ? (qs_base + (size_t)row * K) : nullptr;
        d_r[r]  = (row >= 0) ? (d_base  + (size_t)row * nb) : nullptr;
    }
    float acc[R][MC];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
    }
    const int bl   = lane >> 1;
    const int half = lane & 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const __half2 bias = __float2half2_rn(1152.0f);
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            const int elem_off = (b << 5) + (half << 4);
            float dw128[R];
            uint4 qv[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (qs_r[r]) {
                    dw128[r] = 128.0f * __half2float(__ushort_as_half(__ldg(d_r[r] + b)));
                    qv[r] = __ldg(reinterpret_cast<const uint4*>(qs_r[r] + elem_off));
                }
            }
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const uint4* ap = reinterpret_cast<const uint4*>(A + (int64_t)m * K + elem_off);
                const uint4 av0 = __ldg(ap);
                const uint4 av1 = __ldg(ap + 1);
                const __nv_bfloat16* ab0 = reinterpret_cast<const __nv_bfloat16*>(&av0);
                const __nv_bfloat16* ab1 = reinterpret_cast<const __nv_bfloat16*>(&av1);
                __half2 ah[8];
                constexpr float inv128 = 1.0f / 128.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    ah[i]     = __floats2half2_rn(kq_bf16_to_f32(ab0[2 * i]) * inv128,
                                                  kq_bf16_to_f32(ab0[2 * i + 1]) * inv128);
                    ah[i + 4] = __floats2half2_rn(kq_bf16_to_f32(ab1[2 * i]) * inv128,
                                                  kq_bf16_to_f32(ab1[2 * i + 1]) * inv128);
                }
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (qs_r[r]) {
                        __half2 s2 = __float2half2_rn(0.0f);
                        const uint32_t words[4] = {qv[r].x, qv[r].y, qv[r].z, qv[r].w};
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const uint32_t ux = words[u] ^ 0x80808080u;
                            const uint32_t h01_u = __byte_perm(ux, 0x64006400u, 0x5150u);
                            const uint32_t h23_u = __byte_perm(ux, 0x64006400u, 0x5352u);
                            const __half2 w01 = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias);
                            const __half2 w23 = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias);
                            s2 = __hfma2(ah[u * 2 + 0], w01, s2);
                            s2 = __hfma2(ah[u * 2 + 1], w23, s2);
                        }
                        const float2 sf = __half22float2(s2);
                        acc[r][m] = fmaf(sf.x + sf.y, dw128[r], acc[r][m]);
                    }
                }
            }
        }
    }
#else
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            const int elem_off = (b << 5) + (half << 4);
            float dw[R];
            float wf[R][16];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (qs_r[r]) {
                    dw[r] = __half2float(__ushort_as_half(__ldg(d_r[r] + b)));
                    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qs_r[r] + elem_off));
                    const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const uint32_t w = words[u];
                        wf[r][u * 4 + 0] = (float)(int8_t)(w & 0xFFu);
                        wf[r][u * 4 + 1] = (float)(int8_t)((w >> 8) & 0xFFu);
                        wf[r][u * 4 + 2] = (float)(int8_t)((w >> 16) & 0xFFu);
                        wf[r][u * 4 + 3] = (float)(int8_t)((w >> 24) & 0xFFu);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const uint4* ap = reinterpret_cast<const uint4*>(A + (int64_t)m * K + elem_off);
                const uint4 av0 = __ldg(ap);
                const uint4 av1 = __ldg(ap + 1);
                const __nv_bfloat16* ab0 = reinterpret_cast<const __nv_bfloat16*>(&av0);
                const __nv_bfloat16* ab1 = reinterpret_cast<const __nv_bfloat16*>(&av1);
                float af[16];
                #pragma unroll
                for (int i = 0; i < 8; ++i) af[i]     = kq_bf16_to_f32(ab0[i]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) af[i + 8] = kq_bf16_to_f32(ab1[i]);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (qs_r[r]) {
                        float s = af[0] * wf[r][0];
                        #pragma unroll
                        for (int i = 1; i < 16; ++i) s = fmaf(af[i], wf[r][i], s);
                        acc[r][m] = fmaf(s, dw[r], acc[r][m]);
                    }
                }
            }
        }
    }
#endif
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int idx = idx0 + r;
        if (idx < N_sub) {
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                float s = kq_warp_sum(acc[r][m]);
                if (lane == 0) C[(int64_t)m * N_sub + idx] = s;
            }
        }
    }
}

}  // namespace

// ============================================================================
// Public Host Dispatch API
// ============================================================================

static inline bool nc_lmhead_argmax_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_LMHEAD_ARGMAX");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

template <int MC, int R, int WPB, bool INDEXED, bool COMPUTE_PROB>
__global__ void __launch_bounds__(WPB * 32)
k_q8p_pers_lmhead_argmax_p1(const __nv_bfloat16* __restrict__ A, const int8_t* __restrict__ qs_base,
                            const uint16_t* __restrict__ d_base, const int32_t* __restrict__ row_ids,
                            int N_sub, int K,
                            float* __restrict__ blk_val, int32_t* __restrict__ blk_id,
                            float* __restrict__ blk_l) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    extern __shared__ uint4 smem_u4[];
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int nb = K >> 5, K8 = K >> 3;
    const int bl = lane >> 1, half = lane & 1;
    const int n_sub = nb >> 4;
    const float sc = 1.0f / 128.0f;
    for (int i = tid; i < K8; i += WPB * 32) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            uint4 bv = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + i);
            smem_u4[m * K8 + i] = kq_bf16x8_to_f16x8_scaled(bv, sc);
        }
    }
    __syncthreads();
    const __half2 bias = __float2half2_rn(1152.0f);
    const int rows_per_blk = WPB * R;
    const int stride = gridDim.x * rows_per_blk;

    float best_v[MC], sum_e[MC];
    int32_t best_i[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) { best_v[m] = -FLT_MAX; best_i[m] = 0x7FFFFFFF; sum_e[m] = 0.0f; }

    for (int row_blk = blockIdx.x * rows_per_blk; row_blk < N_sub; row_blk += stride) {
        const int idx0 = row_blk + warp_id * R;
        if (idx0 >= N_sub) continue;
        const int8_t* qs_p[R]; const uint16_t* d_p[R]; int valid[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int idx = idx0 + r;
            const int row = INDEXED ? ((idx < N_sub) ? __ldg(row_ids + idx) : -1) : ((idx < N_sub) ? idx : -1);
            valid[r] = (row >= 0);
            qs_p[r] = (row >= 0) ? (qs_base + (size_t)row * K + (bl << 5) + (half << 4)) : nullptr;
            d_p[r]  = (row >= 0) ? (d_base  + (size_t)row * nb + bl) : nullptr;
        }
        float acc[R][MC];
        #pragma unroll
        for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
        #pragma unroll 1
        for (int sub = 0; sub < n_sub; ++sub) {
            const int bs = sub * 16;
            uint4 qv[R]; float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (valid[r]) {
                    qv[r] = __ldg(reinterpret_cast<const uint4*>(qs_p[r] + (bs << 5)));
                    dw[r] = 128.0f * __half2float(__ushort_as_half(__ldg(d_p[r] + bs)));
                }
            }
            const int aoff = (sub << 6) + (lane << 1);
            __half2 s2[R][MC];
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) s2[r][m] = __float2half2_rn(0.0f);
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                __half2 a[MC][4];
                #pragma unroll
                for (int m = 0; m < MC; ++m) *reinterpret_cast<uint4*>(&a[m][0]) = smem_u4[m * K8 + aoff + part];
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) if (valid[r]) {
                        const uint32_t ux = (&qv[r].x)[part * 2 + u] ^ 0x80808080u;
                        const uint32_t h01_u = __byte_perm(ux, 0x64006400u, 0x5150u);
                        const uint32_t h23_u = __byte_perm(ux, 0x64006400u, 0x5352u);
                        const __half2 w01 = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias);
                        const __half2 w23 = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias);
                        #pragma unroll
                        for (int m = 0; m < MC; ++m) {
                            s2[r][m] = __hfma2(a[m][u * 2 + 0], w01, s2[r][m]);
                            s2[r][m] = __hfma2(a[m][u * 2 + 1], w23, s2[r][m]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) if (valid[r]) for (int m = 0; m < MC; ++m) {
                float2 sf = __half22float2(s2[r][m]);
                acc[r][m] = fmaf(sf.x + sf.y, dw[r], acc[r][m]);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int idx = idx0 + r;
            if (valid[r]) {
                #pragma unroll
                for (int m = 0; m < MC; ++m) {
                    float s = kq_warp_sum(acc[r][m]);
                    if (lane == 0) {
                        if constexpr (COMPUTE_PROB) {
                            if (s > best_v[m]) {
                                sum_e[m] = (best_v[m] == -FLT_MAX) ? 1.0f : fmaf(sum_e[m], __expf(best_v[m] - s), 1.0f);
                                best_v[m] = s;
                                best_i[m] = idx;
                            } else {
                                if (s == best_v[m] && idx < best_i[m]) best_i[m] = idx;
                                sum_e[m] += __expf(s - best_v[m]);
                            }
                        } else {
                            if (s > best_v[m] || (s == best_v[m] && idx < best_i[m])) {
                                best_v[m] = s;
                                best_i[m] = idx;
                            }
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    float* s_v = reinterpret_cast<float*>(smem_u4);
    int32_t* s_i = reinterpret_cast<int32_t*>(s_v + WPB * MC);
    float* s_l = reinterpret_cast<float*>(s_i + WPB * MC);
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            s_v[m * WPB + warp_id] = best_v[m];
            s_i[m * WPB + warp_id] = best_i[m];
            if constexpr (COMPUTE_PROB) s_l[m * WPB + warp_id] = sum_e[m];
        }
    }
    __syncthreads();
    if (warp_id == 0) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            float bv = (lane < WPB) ? s_v[m * WPB + lane] : -FLT_MAX;
            int32_t bi = (lane < WPB) ? s_i[m * WPB + lane] : 0x7FFFFFFF;
            float bls = (COMPUTE_PROB && lane < WPB) ? s_l[m * WPB + lane] : 0.0f;
            #pragma unroll
            for (int off = WPB / 2; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if constexpr (COMPUTE_PROB) {
                    float ol = __shfl_xor_sync(0xFFFFFFFFu, bls, off);
                    float nm = fmaxf(bv, ov);
                    if (nm != -FLT_MAX) {
                        float wl = (bv == -FLT_MAX) ? 0.0f : __expf(bv - nm);
                        float wr = (ov == -FLT_MAX) ? 0.0f : __expf(ov - nm);
                        bls = fmaf(bls, wl, ol * wr);
                    }
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                } else {
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
            }
            if (lane == 0) {
                blk_val[m * gridDim.x + blockIdx.x] = bv;
                blk_id[m * gridDim.x + blockIdx.x] = bi;
                if constexpr (COMPUTE_PROB) blk_l[m * gridDim.x + blockIdx.x] = bls;
            }
        }
    }
#endif
}

template <bool COMPUTE_PROB>
__global__ void __launch_bounds__(256)
k_q8p_pers_lmhead_argmax_p2(const float* __restrict__ bv, const int32_t* __restrict__ bi,
                            const float* __restrict__ bl, int n,
                            int32_t* __restrict__ out_id, float* __restrict__ out_val,
                            float* __restrict__ out_prob) {
    const int m = blockIdx.x, tid = threadIdx.x;
    float v = -FLT_MAX, l = 0.0f;
    int32_t idx = 0x7FFFFFFF;
    for (int i = tid; i < n; i += 256) {
        float tv = bv[m * n + i];
        int32_t ti = bi[m * n + i];
        if constexpr (COMPUTE_PROB) {
            float tl = bl[m * n + i];
            float nm = fmaxf(v, tv);
            if (nm != -FLT_MAX) {
                float wl = (v == -FLT_MAX) ? 0.0f : __expf(v - nm);
                float wr = (tv == -FLT_MAX) ? 0.0f : __expf(tv - nm);
                l = fmaf(l, wl, tl * wr);
            }
        }
        if (tv > v || (tv == v && ti < idx)) { v = tv; idx = ti; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if constexpr (COMPUTE_PROB) {
            float ol = __shfl_xor_sync(0xFFFFFFFFu, l, off);
            float nm = fmaxf(v, ov);
            if (nm != -FLT_MAX) {
                float wl = (v == -FLT_MAX) ? 0.0f : __expf(v - nm);
                float wr = (ov == -FLT_MAX) ? 0.0f : __expf(ov - nm);
                l = fmaf(l, wl, ol * wr);
            }
        }
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    __shared__ float sv[8], sl[8];
    __shared__ int32_t si[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = v; si[tid >> 5] = idx; if constexpr (COMPUTE_PROB) sl[tid >> 5] = l; }
    __syncthreads();
    if (tid < 32) {
        v = (tid < 8) ? sv[tid] : -FLT_MAX;
        idx = (tid < 8) ? si[tid] : 0x7FFFFFFF;
        l = (COMPUTE_PROB && tid < 8) ? sl[tid] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
            if constexpr (COMPUTE_PROB) {
                float ol = __shfl_xor_sync(0xFFFFFFFFu, l, off);
                float nm = fmaxf(v, ov);
                if (nm != -FLT_MAX) {
                    float wl = (v == -FLT_MAX) ? 0.0f : __expf(v - nm);
                    float wr = (ov == -FLT_MAX) ? 0.0f : __expf(ov - nm);
                    l = fmaf(l, wl, ol * wr);
                }
            }
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (tid == 0) {
            out_id[m] = idx;
            out_val[m] = v;
            if constexpr (COMPUTE_PROB) out_prob[m] = (l > 0.0f) ? (1.0f / l) : 0.0f;
        }
    }
}


// ============================================================================
// P6-12 (STRATA_NC_LMHEAD_SPLIT44): Exact Bijective 4+4C Split-Plane Q8_P lm_head
// Layout inside W.raw (EXACTLY 816.000 MiB for 262144x3072 = 0 B net weight VRAM!):
//   hi4 : [N, nb*16 B] (384.0 MiB) — per half (8B): byte[i] = hi4[i] | (hi4[i+8] << 4)
//   lo4 : [N, nb*16 B] (384.0 MiB) — per half (8B): byte[i] = lo4[i] | (lo4[i+8] << 4)
//   d16 : [N, nb*2 B]  ( 48.0 MiB) — FP16 block32 scales
// Aux: W.q44_wln [N] (0.50 MiB, strict round-UP FP16 >= ||w_lo[r]||_2)
//      W.q44_scr (0.064 MiB: surv_ids[16384], surv_cnt, xnorm[6], gmax_lb[6])
// Exact bijection over q8 in [-128..+127]:
//   u8 = q8 + 128 in [0..255], hi4 = u8 >> 4, lo4 = u8 & 15
//   q_hi = 16*(hi4 - 8) + 7.5,  q_lo = lo4 - 7.5 in [-7.5..+7.5]
// ============================================================================
static constexpr int kQ44SurvCap = 16384;
__device__ __forceinline__ uint32_t q44_u4_get(uint4 v, int w) {
    if (w == 0) return v.x;
    if (w == 1) return v.y;
    if (w == 2) return v.z;
    return v.w;
}
__device__ __forceinline__ uint4 kq44_ldg_cs_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    return __ldg(p);
#else
    return __ldg(p);
#endif
}
__device__ __forceinline__ uint16_t kq44_ldg_cs_u16(const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    return __ldg(p);
#else
    return __ldg(p);
#endif
}

static inline size_t q44_plane_bytes(int N, int K) {
    return (size_t)N * (size_t)(K >> 1);
}

static inline bool nc_q44_ptrs(const NcLinearWeight& W,
                               const uint8_t*& hi4, const uint8_t*& lo4, const uint16_t*& d16) {
    if (!W.is_q44 || W.qtype != NcQuantType::Q8_P || !W.raw || !W.q44_wln || !W.q44_scr) return false;
    const size_t pb = q44_plane_bytes(W.N, W.K);
    hi4 = W.raw;
    lo4 = W.raw + pb;
    d16 = reinterpret_cast<const uint16_t*>(W.raw + pb * 2u);
    return true;
}

static inline void nc_q44_scr_ptrs(uint8_t* scr, int32_t*& surv_ids, uint32_t*& surv_cnt,
                                   float*& xnorm, float*& gmax_lb) {
    surv_ids = reinterpret_cast<int32_t*>(scr);
    surv_cnt = reinterpret_cast<uint32_t*>(scr + (size_t)kQ44SurvCap * 4u);
    xnorm    = reinterpret_cast<float*>(scr + (size_t)kQ44SurvCap * 4u + 16u);
    gmax_lb  = xnorm + 8;
}

template <int MC, int R, int WPB>
__global__ void __launch_bounds__(WPB * 32)
k_q44_cs_p1(const __nv_bfloat16* __restrict__ A, const uint8_t* __restrict__ hi4_base,
            const uint16_t* __restrict__ d_base, int N, int K,
            float* __restrict__ dot_hi_out, float* __restrict__ blk_v, int32_t* __restrict__ blk_i,
            float* __restrict__ d_xnorm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    extern __shared__ uint4 smem_u4[];
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int nb = K >> 5, K8 = K >> 3, n_sub = nb >> 5;
    const float sc = 1.0f / 32.0f;
    float* s_xh = reinterpret_cast<float*>(smem_u4 + MC * K8);
    float* s_bv = s_xh + MC * nb;
    int32_t* s_bi = reinterpret_cast<int32_t*>(s_bv + MC * WPB);

    for (int i = tid; i < K8; i += WPB * 32) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            smem_u4[m * K8 + i] = kq_bf16x8_to_f16x8_scaled(
                __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + i), sc);
        }
    }
    __syncthreads();

    float xsq_r[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) xsq_r[m] = 0.0f;
    for (int b = tid; b < nb; b += WPB * 32) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            float hs = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint4 v = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + b * 4 + q);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float2 f = __bfloat1622float2(b2[e]);
                    hs += f.x + f.y;
                    xsq_r[m] = fmaf(f.x, f.x, xsq_r[m]);
                    xsq_r[m] = fmaf(f.y, f.y, xsq_r[m]);
                }
            }
            s_xh[m * nb + b] = hs * 7.5f;
        }
    }
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        float ws = kq_warp_sum(xsq_r[m]);
        if (lane == 0) s_bv[m * WPB + warp_id] = ws;
    }
    __syncthreads();
    if (blockIdx.x == 0 && tid < MC) {
        float sum = 0.0f;
        for (int w = 0; w < WPB; ++w) sum += s_bv[tid * WPB + w];
        d_xnorm[tid] = sqrtf(sum);
    }

    const __half2 bias = __float2half2_rn(1032.0f);
    float bv_r[MC]; int32_t bi_r[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) { bv_r[m] = -FLT_MAX; bi_r[m] = 0x7FFFFFFF; }
    const int rows_per_blk = WPB * R, stride = gridDim.x * rows_per_blk;
    const uint32_t u_nb = (uint32_t)nb, u_row4 = u_nb * 16u;

    for (int row_blk = blockIdx.x * rows_per_blk; row_blk < N; row_blk += stride) {
        const int row0 = row_blk + warp_id * R;
        if (row0 >= N) continue;
        const uint8_t* p4[R]; const uint16_t* pd[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            uint32_t urr = (uint32_t)((row0 + r < N) ? (row0 + r) : 0);
            p4[r] = hi4_base + urr * u_row4 + (uint32_t)(lane << 4);
            pd[r] = d_base   + urr * u_nb   + (uint32_t)lane;
        }
        float acc[R][MC];
        #pragma unroll
        for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
        #pragma unroll 1
        for (int sub = 0; sub < n_sub; ++sub) {
            const int bs = sub << 5;
            uint4 qv[R]; float df[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                qv[r] = kq44_ldg_cs_u4(reinterpret_cast<const uint4*>(p4[r] + (bs << 4)));
                df[r] = __half2float(__ushort_as_half(kq44_ldg_cs_u16(pd[r] + bs)));
            }
            const int bidx = bs + lane, aoff = bidx << 2;
            __half2 s2[R][MC];
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) s2[r][m] = __float2half2_rn(0.0f);
            #pragma unroll
            for (int part = 0; part < 4; ++part) {
                __half2 a[MC][4];
                #pragma unroll
                for (int m = 0; m < MC; ++m) *reinterpret_cast<uint4*>(&a[m][0]) = smem_u4[m * K8 + aoff + part];
                const int word = part >> 1, bsh = (part & 1) * 4;
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint32_t qw = q44_u4_get(qv[r], word * 2 + u);
                        const uint32_t w = (qw >> bsh) & 0x0F0F0F0Fu;
                        const uint32_t h01_u = __byte_perm(w, 0x64006400u, 0x5150u);
                        const uint32_t h23_u = __byte_perm(w, 0x64006400u, 0x5352u);
                        const __half2 w01 = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias);
                        const __half2 w23 = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias);
                        #pragma unroll
                        for (int m = 0; m < MC; ++m) {
                            s2[r][m] = __hfma2(a[m][u * 2 + 0], w01, s2[r][m]);
                            s2[r][m] = __hfma2(a[m][u * 2 + 1], w23, s2[r][m]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float dw = df[r] * 512.0f;
                #pragma unroll
                for (int m = 0; m < MC; ++m) {
                    float2 sf = __half22float2(s2[r][m]);
                    acc[r][m] = fmaf(sf.x + sf.y, dw, fmaf(s_xh[m * nb + bidx], df[r], acc[r][m]));
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                #pragma unroll
                for (int m = 0; m < MC; ++m) {
                    const float dh = kq_warp_sum(acc[r][m]);
                    if (lane == 0) {
                        dot_hi_out[(size_t)m * (size_t)N + (uint32_t)row] = dh;
                        if (dh > bv_r[m] || (dh == bv_r[m] && row < bi_r[m])) { bv_r[m] = dh; bi_r[m] = row; }
                    }
                }
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) { s_bv[m * WPB + warp_id] = bv_r[m]; s_bi[m * WPB + warp_id] = bi_r[m]; }
    }
    __syncthreads();
    if (warp_id == 0 && lane == 0) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            float mv = -FLT_MAX; int32_t mi = 0x7FFFFFFF;
            for (int w = 0; w < WPB; ++w) {
                float tv = s_bv[m * WPB + w]; int32_t ti = s_bi[m * WPB + w];
                if (tv > mv || (tv == mv && ti < mi)) { mv = tv; mi = ti; }
            }
            blk_v[m * gridDim.x + blockIdx.x] = mv;
            blk_i[m * gridDim.x + blockIdx.x] = mi;
        }
    }
#endif
}

template <int MC>
__global__ void __launch_bounds__(256)
k_q44_cs_p1b(const __nv_bfloat16* __restrict__ A, const uint8_t* __restrict__ hi4_base,
             const uint8_t* __restrict__ lo4_base, const uint16_t* __restrict__ d_base,
             const float* __restrict__ blk_v, const int32_t* __restrict__ blk_i,
             int pg, int N, int K, float* __restrict__ d_gmax_lb, uint32_t* __restrict__ d_surv_cnt) {
    const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int nb = K >> 5;
    const __nv_bfloat16* Am = A + (int64_t)m * K;
    __shared__ float s_v[8], s_best_lb;
    __shared__ int32_t s_i[8], s_pick[4];
    if (tid == 0) {
        if (m == 0) *d_surv_cnt = 0u;
        s_best_lb = -FLT_MAX;
        s_pick[0] = -1; s_pick[1] = -1; s_pick[2] = -1; s_pick[3] = -1;
    }
    __syncthreads();
    // Exact-eval top-4 distinct CTA dot_hi winners to prevent a single negative-lo4 outlier from loosening gmax_lb.
    for (int k = 0; k < 4; ++k) {
        float v = -FLT_MAX; int32_t idx = 0x7FFFFFFF;
        for (int i = tid; i < pg; i += 256) {
            const int32_t ti = blk_i[m * pg + i];
            if (ti == s_pick[0] || ti == s_pick[1] || ti == s_pick[2] || ti == s_pick[3]) continue;
            const float tv = blk_v[m * pg + i];
            if (tv > v || (tv == v && ti < idx)) { v = tv; idx = ti; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { s_v[wid] = v; s_i[wid] = idx; }
        __syncthreads();
        if (wid == 0) {
            v = (lane < 8) ? s_v[lane] : -FLT_MAX; idx = (lane < 8) ? s_i[lane] : 0x7FFFFFFF;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (lane == 0) s_pick[k] = (idx == 0x7FFFFFFF) ? -1 : idx;
        }
        __syncthreads();
        const int row = s_pick[k];
        if (row < 0) break;
        const uint8_t* hp = hi4_base + (size_t)row * nb * 16u;
        const uint8_t* lp = lo4_base + (size_t)row * nb * 16u;
        const uint16_t* dp = d_base + (size_t)row * nb;
        float part = 0.0f;
        for (int b = tid; b < nb; b += 256) {
            const float df = __half2float(__ushort_as_half(__ldg(dp + b)));
            float s = 0.0f;
            for (int h = 0; h < 2; ++h) {
                const uint8_t* bh = hp + b * 16 + h * 8;
                const uint8_t* bl = lp + b * 16 + h * 8;
                for (int i = 0; i < 8; ++i) {
                    s = fmaf((float)((int)(((bh[i] & 0xFu) << 4) | (bl[i] & 0xFu)) - 128),
                             __bfloat162float(__ldg(Am + b * 32 + h * 16 + i)), s);
                    s = fmaf((float)((int)((bh[i] & 0xF0u) | (bl[i] >> 4)) - 128),
                             __bfloat162float(__ldg(Am + b * 32 + h * 16 + i + 8)), s);
                }
            }
            part = fmaf(s, df, part);
        }
        float ws = kq_warp_sum(part);
        if (lane == 0) s_v[wid] = ws;
        __syncthreads();
        if (wid == 0) {
            float t = (lane < 8) ? s_v[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) t += __shfl_down_sync(0xFFFFFFFFu, t, off);
            if (lane == 0 && t > s_best_lb) s_best_lb = t;
        }
        __syncthreads();
    }
    if (tid == 0) d_gmax_lb[m] = s_best_lb;
}

template <int MC>
__global__ void __launch_bounds__(256)
k_q44_cs_p1c(const float* __restrict__ dot_hi, const uint16_t* __restrict__ wln,
             const float* __restrict__ d_gmax_lb, const float* __restrict__ d_xnorm,
             int N, float delta_cut,
             uint32_t* __restrict__ d_surv_cnt, int32_t* __restrict__ d_surv_ids, int surv_cap) {
    float thr[MC], xn[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        xn[m] = d_xnorm[m];
        const float eps_m = 0.002f * xn[m] + 0.08f; // 37x safety margin over measured 0.0085 max FP16 err
        thr[m] = d_gmax_lb[m] + delta_cut - eps_m;
    }
    const int lane = threadIdx.x & 31;
    const unsigned int llt = (1u << lane) - 1u;
    for (int r = blockIdx.x * 256 + threadIdx.x; r < N; r += gridDim.x * 256) {
        const float wn = __half2float(__ushort_as_half(__ldg(wln + r)));
        bool keep = false;
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            if (__ldg(dot_hi + (size_t)m * (size_t)N + (uint32_t)r) + wn * xn[m] >= thr[m]) keep = true;
        }
        const unsigned int msk = __ballot_sync(0xFFFFFFFFu, keep);
        if (msk != 0u) {
            uint32_t base = 0u;
            if (lane == 0) base = atomicAdd(d_surv_cnt, __popc(msk));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (keep) {
                const uint32_t pos = base + __popc(msk & llt);
                if ((int)pos < surv_cap) d_surv_ids[pos] = r;
            }
        }
    }
}

template <int MC>
__global__ void __launch_bounds__(256)
k_q44_cs_p2_dots(const __nv_bfloat16* __restrict__ A, const uint8_t* __restrict__ hi4_base,
                 const uint8_t* __restrict__ lo4_base, const uint16_t* __restrict__ d_base,
                 const int32_t* __restrict__ d_surv_ids, const uint32_t* __restrict__ d_surv_cnt,
                 int surv_cap, int K,
                 int32_t* __restrict__ d_sup_ids, float* __restrict__ d_sup_vals) {
    const uint32_t scnt = *d_surv_cnt;
    if ((int)scnt > surv_cap) return;
    const int cnt = (int)scnt;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nb = K >> 5;
    const uint32_t u_nb = (uint32_t)nb, u_row = u_nb * 16u;
    for (int s = blockIdx.x * 8 + wid; s < cnt; s += gridDim.x * 8) {
        const int32_t row = d_surv_ids[s];
        const uint8_t* hp = hi4_base + (size_t)row * u_row;
        const uint8_t* lp = lo4_base + (size_t)row * u_row;
        const uint16_t* dp = d_base + (size_t)row * u_nb;
        float acc[MC];
        #pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            const float df = __half2float(__ushort_as_half(__ldg(dp + b)));
            const uint4 hv = __ldg(reinterpret_cast<const uint4*>(hp + b * 16));
            const uint4 lv = __ldg(reinterpret_cast<const uint4*>(lp + b * 16));
            float sm[MC];
            #pragma unroll
            for (int m = 0; m < MC; ++m) sm[m] = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t hw = q44_u4_get(hv, w), lw = q44_u4_get(lv, w);
                const int h = w >> 1, off = (w & 1) * 4;
                #pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    const uint32_t hb = (hw >> (i * 8)) & 0xFFu;
                    const uint32_t lb = (lw >> (i * 8)) & 0xFFu;
                    const float qe = (float)((int)(((hb & 0xFu) << 4) | (lb & 0xFu)) - 128);
                    const float qo = (float)((int)((hb & 0xF0u) | (lb >> 4)) - 128);
                    const int c0 = b * 32 + h * 16 + off + i;
                    #pragma unroll
                    for (int m = 0; m < MC; ++m) {
                        sm[m] = fmaf(qe, __bfloat162float(__ldg(A + (int64_t)m * K + c0)), sm[m]);
                        sm[m] = fmaf(qo, __bfloat162float(__ldg(A + (int64_t)m * K + c0 + 8)), sm[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MC; ++m) acc[m] = fmaf(sm[m], df, acc[m]);
        }
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            const float ex = kq_warp_sum(acc[m]);
            if (lane == 0) {
                d_sup_ids[(size_t)m * (size_t)surv_cap + (size_t)s] = row;
                d_sup_vals[(size_t)m * (size_t)surv_cap + (size_t)s] = ex;
            }
        }
    }
}

__global__ void __launch_bounds__(256)
k_q44_cs_p2_pack(const uint32_t* __restrict__ d_surv_cnt, int surv_cap,
                 const int32_t* __restrict__ d_sup_ids, const float* __restrict__ d_sup_vals,
                 float delta_cut,
                 int32_t* __restrict__ d_ovf_ids, float* __restrict__ d_ovf_vals,
                 int ovf_stride, int max_cands,
                 NcSamplePack* __restrict__ out_pack) {
    const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const uint32_t scnt = *d_surv_cnt;
    if ((int)scnt > surv_cap) {
        if (tid == 0) { out_pack[m].max_id = 0; out_pack[m].max_v = 0.0f; out_pack[m].pad = 0; out_pack[m].cnt = -1; }
        return;
    }
    const int32_t* sup_i = d_sup_ids + (size_t)m * (size_t)surv_cap;
    const float*   sup_v = d_sup_vals + (size_t)m * (size_t)surv_cap;
    float v = -FLT_MAX; int32_t idx = 0x7FFFFFFF;
    for (uint32_t k = (uint32_t)tid; k < scnt; k += 256u) {
        const float tv = sup_v[k]; const int32_t ti = sup_i[k];
        if (tv > v || (tv == v && ti < idx)) { v = tv; idx = ti; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    __shared__ float s_v[8]; __shared__ int32_t s_i[8]; __shared__ float s_gmax; __shared__ uint32_t s_out;
    if (lane == 0) { s_v[wid] = v; s_i[wid] = idx; }
    __syncthreads();
    if (wid == 0) {
        v = (lane < 8) ? s_v[lane] : -FLT_MAX; idx = (lane < 8) ? s_i[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            if (idx == 0x7FFFFFFF) idx = 0;
            s_gmax = v; s_out = 0u;
            out_pack[m].max_id = idx; out_pack[m].max_v = v; out_pack[m].pad = 0; out_pack[m].cnt = 0;
        }
    }
    __syncthreads();
    const float thresh = s_gmax + delta_cut;
    int32_t* ovf_i = d_ovf_ids + (size_t)m * (size_t)ovf_stride;
    float*   ovf_v = d_ovf_vals + (size_t)m * (size_t)ovf_stride;
    const unsigned int lane_mask_lt = (1u << lane) - 1u;
    for (uint32_t base = 0; base < scnt; base += 256u) {
        const uint32_t k = base + (uint32_t)tid;
        int32_t tok = 0; float val = 0.0f; bool keep = false;
        if (k < scnt) { val = sup_v[k]; if (val >= thresh) { tok = sup_i[k]; keep = true; } }
        const unsigned int mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask != 0u) {
            uint32_t bpos = 0u;
            if (lane == 0) bpos = atomicAdd(&s_out, __popc(mask));
            bpos = __shfl_sync(0xFFFFFFFFu, bpos, 0);
            if (keep) {
                const int pos = (int)(bpos + __popc(mask & lane_mask_lt));
                if (pos < NC_SAMPLE_PACK_PREFETCH) { out_pack[m].ids[pos] = tok; out_pack[m].vals[pos] = val; }
                else if (pos < max_cands) { ovf_i[pos - NC_SAMPLE_PACK_PREFETCH] = tok; ovf_v[pos - NC_SAMPLE_PACK_PREFETCH] = val; }
            }
        }
    }
    __syncthreads();
    if (tid == 0) out_pack[m].cnt = (int32_t)s_out;
}

__global__ void __launch_bounds__(256)
k_q44_cs_p2_argmax(const __nv_bfloat16* __restrict__ A, const uint8_t* __restrict__ hi4_base,
                   const uint8_t* __restrict__ lo4_base, const uint16_t* __restrict__ d_base,
                   const uint32_t* __restrict__ d_surv_cnt, int surv_cap,
                   const int32_t* __restrict__ d_sup_ids, const float* __restrict__ d_sup_vals,
                   int N, int K, int32_t* __restrict__ out_id, float* __restrict__ out_val) {
    const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const uint32_t scnt = *d_surv_cnt;
    float v = -FLT_MAX; int32_t idx = 0x7FFFFFFF;
    if ((int)scnt <= surv_cap) {
        const int32_t* sup_i = d_sup_ids + (size_t)m * (size_t)surv_cap;
        const float*   sup_v = d_sup_vals + (size_t)m * (size_t)surv_cap;
        for (uint32_t k = (uint32_t)tid; k < scnt; k += 256u) {
            const float tv = sup_v[k]; const int32_t ti = sup_i[k];
            if (tv > v || (tv == v && ti < idx)) { v = tv; idx = ti; }
        }
    } else {
        const int nb = K >> 5;
        const uint32_t u_nb = (uint32_t)nb, u_row = u_nb * 16u;
        const __nv_bfloat16* Am = A + (int64_t)m * K;
        for (int row = wid; row < N; row += 8) {
            const uint8_t* hp = hi4_base + (size_t)row * u_row;
            const uint8_t* lp = lo4_base + (size_t)row * u_row;
            const uint16_t* dp = d_base + (size_t)row * u_nb;
            float acc = 0.0f;
            for (int b = lane; b < nb; b += 32) {
                const float df = __half2float(__ushort_as_half(__ldg(dp + b)));
                const uint4 hv = __ldg(reinterpret_cast<const uint4*>(hp + b * 16));
                const uint4 lv = __ldg(reinterpret_cast<const uint4*>(lp + b * 16));
                float sm = 0.0f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t hw = q44_u4_get(hv, w), lw = q44_u4_get(lv, w); int h = w >> 1, off = (w & 1) * 4;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t hb = (hw >> (i * 8)) & 0xFFu, lb = (lw >> (i * 8)) & 0xFFu;
                        float qe = (float)((int)(((hb & 0xFu) << 4) | (lb & 0xFu)) - 128);
                        float qo = (float)((int)((hb & 0xF0u) | (lb >> 4)) - 128);
                        int c0 = b * 32 + h * 16 + off + i;
                        sm = fmaf(qe, __bfloat162float(__ldg(Am + c0)), fmaf(qo, __bfloat162float(__ldg(Am + c0 + 8)), sm));
                    }
                }
                acc = fmaf(sm, df, acc);
            }
            float ex = kq_warp_sum(acc);
            if (lane == 0 && (ex > v || (ex == v && row < idx))) { v = ex; idx = row; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    __shared__ float s_v[8]; __shared__ int32_t s_i[8];
    if (lane == 0) { s_v[wid] = v; s_i[wid] = idx; }
    __syncthreads();
    if (wid == 0) {
        v = (lane < 8) ? s_v[lane] : -FLT_MAX; idx = (lane < 8) ? s_i[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { out_id[m] = (idx == 0x7FFFFFFF) ? 0 : idx; out_val[m] = v; }
    }
}

__global__ void __launch_bounds__(256)
k_q44_linear_f32(const __nv_bfloat16* __restrict__ A, const uint8_t* __restrict__ hi4_base,
                 const uint8_t* __restrict__ lo4_base, const uint16_t* __restrict__ d_base,
                 const int32_t* __restrict__ d_row_ids, int N_sub, int M, int K, float* __restrict__ C) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 8 + wid;
    if (idx >= N_sub) return;
    const int row = d_row_ids ? __ldg(d_row_ids + idx) : idx;
    const int nb = K >> 5;
    const uint32_t u_nb = (uint32_t)nb, u_row = u_nb * 16u;
    const uint8_t* hp = hi4_base + (size_t)row * u_row;
    const uint8_t* lp = lo4_base + (size_t)row * u_row;
    const uint16_t* dp = d_base + (size_t)row * u_nb;
    for (int m = 0; m < M; ++m) {
        const __nv_bfloat16* Am = A + (int64_t)m * K;
        float acc = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            const float df = __half2float(__ushort_as_half(__ldg(dp + b)));
            const uint4 hv = __ldg(reinterpret_cast<const uint4*>(hp + b * 16));
            const uint4 lv = __ldg(reinterpret_cast<const uint4*>(lp + b * 16));
            float sm = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t hw = q44_u4_get(hv, w), lw = q44_u4_get(lv, w); int h = w >> 1, off = (w & 1) * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t hb = (hw >> (i * 8)) & 0xFFu, lb = (lw >> (i * 8)) & 0xFFu;
                    float qe = (float)((int)(((hb & 0xFu) << 4) | (lb & 0xFu)) - 128);
                    float qo = (float)((int)((hb & 0xF0u) | (lb >> 4)) - 128);
                    int c0 = b * 32 + h * 16 + off + i;
                    sm = fmaf(qe, __bfloat162float(__ldg(Am + c0)), fmaf(qo, __bfloat162float(__ldg(Am + c0 + 8)), sm));
                }
            }
            acc = fmaf(sm, df, acc);
        }
        float ex = kq_warp_sum(acc);
        if (lane == 0) C[(int64_t)m * (int64_t)N_sub + idx] = ex;
    }
}

// Fast exact M-parallel Q4_4 linear (KL=0): reads hi4+lo4+d16 (816 MiB) ONCE across all MC rows,
// caches A as BF16x2 in SMEM with 17-word block32 stride (gcd(17,32)=1 => 0 bank conflicts!),
// coalesced uint4 loads, exact FP32 HI+LO accumulation. Used for rare surv_cap>16384 overflow fallback
// AND M>3 chunked callers (~1.5-1.8 ms vs ~27 ms scalar k_q44_linear_f32).
template <int MC, int WPB>
__global__ void __launch_bounds__(WPB * 32)
k_q44_linear_f32_fast(const __nv_bfloat16* __restrict__ A, const uint8_t* __restrict__ hi4_base,
                      const uint8_t* __restrict__ lo4_base, const uint16_t* __restrict__ d_base,
                      const int32_t* __restrict__ d_row_ids, int N_sub, int K, float* __restrict__ C) {
    extern __shared__ uint32_t s_a2[]; // [MC][nb][17] packed bf162 (17th word pad avoids 16-way bank conflict)
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int nb = K >> 5;
    const uint32_t* A2 = reinterpret_cast<const uint32_t*>(A);
    for (int b = wid; b < nb; b += WPB) {
        if (lane < 16) {
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                s_a2[((size_t)m * nb + b) * 17u + lane] = __ldg(A2 + (size_t)m * (nb * 16) + b * 16 + lane);
            }
        }
    }
    __syncthreads();
    const uint32_t u_nb = (uint32_t)nb, u_row = u_nb * 16u;
    for (int idx = blockIdx.x * WPB + wid; idx < N_sub; idx += gridDim.x * WPB) {
        const int row = d_row_ids ? __ldg(d_row_ids + idx) : idx;
        const uint8_t* hp = hi4_base + (size_t)row * u_row;
        const uint8_t* lp = lo4_base + (size_t)row * u_row;
        const uint16_t* dp = d_base + (size_t)row * u_nb;
        float acc[MC];
        #pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            const float df = __half2float(__ushort_as_half(__ldg(dp + b)));
            const uint4 hv = __ldg(reinterpret_cast<const uint4*>(hp + b * 16));
            const uint4 lv = __ldg(reinterpret_cast<const uint4*>(lp + b * 16));
            float sm[MC];
            #pragma unroll
            for (int m = 0; m < MC; ++m) sm[m] = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t hw = q44_u4_get(hv, w), lw = q44_u4_get(lv, w);
                const int h = w >> 1, off2 = (w & 1) * 2;
                const uint32_t e0 = ((hw & 0x0F0F0F0Fu) << 4) | (lw & 0x0F0F0F0Fu);
                const uint32_t o0 = (hw & 0xF0F0F0F0u) | ((lw & 0xF0F0F0F0u) >> 4);
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t eb = (e0 >> (p * 16)) & 0xFFFFu;
                    const uint32_t ob = (o0 >> (p * 16)) & 0xFFFFu;
                    const float qe0 = (float)((int)(eb & 0xFFu) - 128);
                    const float qe1 = (float)((int)(eb >> 8) - 128);
                    const float qo0 = (float)((int)(ob & 0xFFu) - 128);
                    const float qo1 = (float)((int)(ob >> 8) - 128);
                    const int s_off = b * 17 + h * 8 + off2 + p;
                    #pragma unroll
                    for (int m = 0; m < MC; ++m) {
                        const uint32_t pe = s_a2[m * (nb * 17) + s_off];
                        const uint32_t po = s_a2[m * (nb * 17) + s_off + 4];
                        const float ae0 = __uint_as_float(pe << 16);
                        const float ae1 = __uint_as_float(pe & 0xFFFF0000u);
                        const float ao0 = __uint_as_float(po << 16);
                        const float ao1 = __uint_as_float(po & 0xFFFF0000u);
                        sm[m] = fmaf(qe0, ae0, fmaf(qe1, ae1, fmaf(qo0, ao0, fmaf(qo1, ao1, sm[m]))));
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MC; ++m) acc[m] = fmaf(sm[m], df, acc[m]);
        }
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            const float ex = kq_warp_sum(acc[m]);
            if (lane == 0) C[(int64_t)m * (int64_t)N_sub + idx] = ex;
        }
    }
}

static void nc_q44_linear_f32_impl(const __nv_bfloat16* A, const NcLinearWeight& W,
                                   float* C, int M, cudaStream_t stream) {
    const uint8_t *hi4 = nullptr, *lo4 = nullptr; const uint16_t* d16 = nullptr;
    if (!nc_q44_ptrs(W, hi4, lo4, d16) || M <= 0 || W.N <= 0) return;
    int dev = 0; cudaGetDevice(&dev);
    const int smc = nc_sm_count_cached(dev);
    const int nb = W.K >> 5;
    const bool can_fast = ((W.K & 31) == 0) && (smc > 0);
    for (int m0 = 0; m0 < M; ) {
        const int rem = M - m0;
        const int mc = (rem >= 3) ? 3 : rem;
        const size_t sm = (size_t)mc * (size_t)nb * 17u * 4u;
        const __nv_bfloat16* Am = A + (int64_t)m0 * W.K;
        float* Cm = C + (int64_t)m0 * W.N;
        if (can_fast && sm <= 32768u) {
            const int blks_sm = (int)(65536u / ((sm + 255u) & ~size_t(255u)));
            const int max_b = (mc == 1) ? 4 : 3;
            const int cap = smc * ((blks_sm < max_b) ? blks_sm : max_b);
            const int need = (W.N + 7) / 8;
            const int pg = (need < cap) ? need : cap;
            if (mc == 1)      k_q44_linear_f32_fast<1, 8><<<pg, 256, sm, stream>>>(Am, hi4, lo4, d16, nullptr, W.N, W.K, Cm);
            else if (mc == 2) k_q44_linear_f32_fast<2, 8><<<pg, 256, sm, stream>>>(Am, hi4, lo4, d16, nullptr, W.N, W.K, Cm);
            else              k_q44_linear_f32_fast<3, 8><<<pg, 256, sm, stream>>>(Am, hi4, lo4, d16, nullptr, W.N, W.K, Cm);
            m0 += mc;
        } else {
            k_q44_linear_f32<<<(W.N + 7) / 8, 256, 0, stream>>>(Am, hi4, lo4, d16, nullptr, W.N, rem, W.K, Cm);
            break;
        }
    }
}

template <int MC, int R>
static inline void nc_q44_cs_launch_p1_p2(
    const __nv_bfloat16* A, const uint8_t* hi4, const uint8_t* lo4, const uint16_t* d16,
    const uint16_t* wln, int N, int K, int pg, size_t sm, float delta_cut,
    float* d_dot_hi_buf, float* blk_v, int32_t* blk_i,
    float* xnorm, float* gmax_lb, uint32_t* surv_cnt, int32_t* surv_ids,
    int32_t* sup_i, float* sup_v, cudaStream_t stream) {
    k_q44_cs_p1<MC, R, 8><<<pg, 256, sm, stream>>>(A, hi4, d16, N, K, d_dot_hi_buf, blk_v, blk_i, xnorm);
    k_q44_cs_p1b<MC><<<MC, 256, 0, stream>>>(A, hi4, lo4, d16, blk_v, blk_i, pg, N, K, gmax_lb, surv_cnt);
    k_q44_cs_p1c<MC><<<224, 256, 0, stream>>>(d_dot_hi_buf, wln, gmax_lb, xnorm, N, delta_cut, surv_cnt, surv_ids, kQ44SurvCap);
    k_q44_cs_p2_dots<MC><<<112, 256, 0, stream>>>(A, hi4, lo4, d16, surv_ids, surv_cnt, kQ44SurvCap, K, sup_i, sup_v);
}

static bool nc_q44_lmhead_argmax_impl(const __nv_bfloat16* A, const NcLinearWeight& W,
                                      int M, float* d_dot_hi_buf, float* d_meta_scratch,
                                      int32_t* d_out_ids, float* d_out_vals, cudaStream_t stream) {
    const uint8_t *hi4 = nullptr, *lo4 = nullptr; const uint16_t* d16 = nullptr;
    if (!nc_q44_ptrs(W, hi4, lo4, d16) || !d_dot_hi_buf) return false;
    (void)d_meta_scratch;
    if (M < 1 || M > 3 || (W.K % 1024 != 0)) return false;
    int dev = 0; cudaGetDevice(&dev);
    if (!nc_is_sm60_cached(dev)) return false;
    const int nb = W.K >> 5;
    const size_t sm = ((size_t)M * (size_t)W.K * 2u + (size_t)M * (size_t)nb * 4u + (size_t)M * 64u + 255u) & ~size_t(255u);
    if (sm > 24576u) return false;
    const int smc = nc_sm_count_cached(dev);
    const int blks_sm = (int)(65536u / sm);
    const int max_b = (M == 1) ? 5 : 2;
    const int pg = smc * ((blks_sm < max_b) ? blks_sm : max_b);
    if (pg <= 0 || pg > 336) return false;
    int32_t* surv_ids = nullptr; uint32_t* surv_cnt = nullptr; float *xnorm = nullptr, *gmax_lb = nullptr;
    nc_q44_scr_ptrs(W.q44_scr, surv_ids, surv_cnt, xnorm, gmax_lb);
    uint8_t* scr_ext = W.q44_scr + (size_t)kQ44SurvCap * 4u + 128u;
    float*   blk_v = reinterpret_cast<float*>(scr_ext);
    int32_t* blk_i = reinterpret_cast<int32_t*>(blk_v + 6 * 336);
    int32_t* sup_i = reinterpret_cast<int32_t*>(scr_ext + 6u * 336u * 8u);
    float*   sup_v = reinterpret_cast<float*>(sup_i + (size_t)3 * (size_t)kQ44SurvCap);
    if (M == 1)      nc_q44_cs_launch_p1_p2<1, 2>(A, hi4, lo4, d16, W.q44_wln, W.N, W.K, pg, sm, 0.0f, d_dot_hi_buf, blk_v, blk_i, xnorm, gmax_lb, surv_cnt, surv_ids, sup_i, sup_v, stream);
    else if (M == 2) nc_q44_cs_launch_p1_p2<2, 4>(A, hi4, lo4, d16, W.q44_wln, W.N, W.K, pg, sm, 0.0f, d_dot_hi_buf, blk_v, blk_i, xnorm, gmax_lb, surv_cnt, surv_ids, sup_i, sup_v, stream);
    else             nc_q44_cs_launch_p1_p2<3, 4>(A, hi4, lo4, d16, W.q44_wln, W.N, W.K, pg, sm, 0.0f, d_dot_hi_buf, blk_v, blk_i, xnorm, gmax_lb, surv_cnt, surv_ids, sup_i, sup_v, stream);
    k_q44_cs_p2_argmax<<<M, 256, 0, stream>>>(A, hi4, lo4, d16, surv_cnt, kQ44SurvCap, sup_i, sup_v, W.N, W.K, d_out_ids, d_out_vals);
    return true;
}

static bool nc_q44_lmhead_minp_impl(const __nv_bfloat16* A, const NcLinearWeight& W,
                                    int M, float delta_cut,
                                    float* d_dot_hi_buf, float* d_meta_scratch,
                                    int32_t* d_sup_ids, float* d_sup_vals, int sup_cap,
                                    int32_t* d_ovf_ids, float* d_ovf_vals, int max_cands,
                                    NcSamplePack* d_out_pack, cudaStream_t stream) {
    const uint8_t *hi4 = nullptr, *lo4 = nullptr; const uint16_t* d16 = nullptr;
    if (!nc_q44_ptrs(W, hi4, lo4, d16) || !d_dot_hi_buf) return false;
    (void)d_meta_scratch;
    if (M < 1 || M > 3 || (W.K % 1024 != 0) || sup_cap < kQ44SurvCap) return false;
    int dev = 0; cudaGetDevice(&dev);
    if (!nc_is_sm60_cached(dev)) return false;
    const int nb = W.K >> 5;
    const size_t sm = ((size_t)M * (size_t)W.K * 2u + (size_t)M * (size_t)nb * 4u + (size_t)M * 64u + 255u) & ~size_t(255u);
    if (sm > 24576u) return false;
    const int smc = nc_sm_count_cached(dev);
    const int blks_sm = (int)(65536u / sm);
    const int max_b = (M == 1) ? 5 : 2;
    const int pg = smc * ((blks_sm < max_b) ? blks_sm : max_b);
    if (pg <= 0 || pg > 336) return false;
    int32_t* surv_ids = nullptr; uint32_t* surv_cnt = nullptr; float *xnorm = nullptr, *gmax_lb = nullptr;
    nc_q44_scr_ptrs(W.q44_scr, surv_ids, surv_cnt, xnorm, gmax_lb);
    uint8_t* scr_ext = W.q44_scr + (size_t)kQ44SurvCap * 4u + 128u;
    float*   blk_v = reinterpret_cast<float*>(scr_ext);
    int32_t* blk_i = reinterpret_cast<int32_t*>(blk_v + 6 * 336);
    if (M == 1)      nc_q44_cs_launch_p1_p2<1, 2>(A, hi4, lo4, d16, W.q44_wln, W.N, W.K, pg, sm, delta_cut, d_dot_hi_buf, blk_v, blk_i, xnorm, gmax_lb, surv_cnt, surv_ids, d_sup_ids, d_sup_vals, stream);
    else if (M == 2) nc_q44_cs_launch_p1_p2<2, 4>(A, hi4, lo4, d16, W.q44_wln, W.N, W.K, pg, sm, delta_cut, d_dot_hi_buf, blk_v, blk_i, xnorm, gmax_lb, surv_cnt, surv_ids, d_sup_ids, d_sup_vals, stream);
    else             nc_q44_cs_launch_p1_p2<3, 4>(A, hi4, lo4, d16, W.q44_wln, W.N, W.K, pg, sm, delta_cut, d_dot_hi_buf, blk_v, blk_i, xnorm, gmax_lb, surv_cnt, surv_ids, d_sup_ids, d_sup_vals, stream);
    k_q44_cs_p2_pack<<<M, 256, 0, stream>>>(surv_cnt, kQ44SurvCap, d_sup_ids, d_sup_vals, delta_cut,
                                            d_ovf_ids, d_ovf_vals, max_cands, max_cands, d_out_pack);
    return true;
}

bool nc_q8p_lmhead_argmax_f32(const __nv_bfloat16* A, const NcLinearWeight& W,
                              const int32_t* d_row_ids, int N_sub, int M,
                              float* scratch_logits, int32_t* d_out_ids, float* d_out_vals,
                              float* d_out_probs, cudaStream_t stream) {
    if (!nc_lmhead_argmax_enabled() || !nc_q8p_pers_enabled()) return false;
    if (W.qtype != NcQuantType::Q8_P || M < 1 || M > 6 || N_sub <= 0 || (W.K % 512 != 0)) return false;
    if (scratch_logits == nullptr || d_out_ids == nullptr || d_out_vals == nullptr) return false;
    if (W.is_q44) {
        if (d_row_ids != nullptr || d_out_probs != nullptr || N_sub != W.N) return false;
        return nc_q44_lmhead_argmax_impl(A, W, M, scratch_logits, nullptr,
                                         d_out_ids, d_out_vals, stream);
    }
    int dev = 0; cudaGetDevice(&dev);
    const size_t sm = (size_t)M * (size_t)W.K * 2u;
    if (!nc_is_sm60_cached(dev) || sm > 36864u) return false;
    const int smc = nc_sm_count_cached(dev);
    const int blks_sm = (int)(65536u / sm);
    const int cap = smc * ((blks_sm < nc_q8p_blks_sm_cap()) ? blks_sm : nc_q8p_blks_sm_cap());
    const int need = (N_sub + 15) / 16;
    const int pg = (need < cap) ? need : cap;
    if (pg <= 0 || pg > 336) return false;
    const int8_t* qs_base = reinterpret_cast<const int8_t*>(W.raw);
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(W.raw + nc_q8p_qs_bytes(W.N, W.K));
    float* blk_val = scratch_logits;
    int32_t* blk_id = reinterpret_cast<int32_t*>(scratch_logits + 6 * 336);
    float* blk_l = scratch_logits + 12 * 336;
    const bool idx = (d_row_ids != nullptr);
    const bool prob = (d_out_probs != nullptr);
    auto go = [&]<int MC>() {
        if (idx && prob)       k_q8p_pers_lmhead_argmax_p1<MC, 2, 8, true,  true ><<<pg, 256, sm, stream>>>(A, qs_base, d_base, d_row_ids, N_sub, W.K, blk_val, blk_id, blk_l);
        else if (idx && !prob) k_q8p_pers_lmhead_argmax_p1<MC, 2, 8, true,  false><<<pg, 256, sm, stream>>>(A, qs_base, d_base, d_row_ids, N_sub, W.K, blk_val, blk_id, blk_l);
        else if (!idx && prob) k_q8p_pers_lmhead_argmax_p1<MC, 2, 8, false, true ><<<pg, 256, sm, stream>>>(A, qs_base, d_base, nullptr,   N_sub, W.K, blk_val, blk_id, blk_l);
        else                   k_q8p_pers_lmhead_argmax_p1<MC, 2, 8, false, false><<<pg, 256, sm, stream>>>(A, qs_base, d_base, nullptr,   N_sub, W.K, blk_val, blk_id, blk_l);
    };
    switch (M) {
        case 1: go.template operator()<1>(); break;
        case 2: go.template operator()<2>(); break;
        case 3: go.template operator()<3>(); break;
        case 4: go.template operator()<4>(); break;
        case 5: go.template operator()<5>(); break;
        case 6: go.template operator()<6>(); break;
        default: return false;
    }
    if (prob) k_q8p_pers_lmhead_argmax_p2<true ><<<M, 256, 0, stream>>>(blk_val, blk_id, blk_l, pg, d_out_ids, d_out_vals, d_out_probs);
    else      k_q8p_pers_lmhead_argmax_p2<false><<<M, 256, 0, stream>>>(blk_val, blk_id, blk_l, pg, d_out_ids, d_out_vals, nullptr);
    return true;
}

// 0 = off, 1 = M==2 only (GPU2-verified -39 us @ V=262K, default), 2 = M=1..3
static inline int nc_lmhead_fuse_max_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_NC_LMHEAD_FUSE_MAX");
        return v ? std::atoi(v) : 1;
    }();
    return mode;
}

__device__ __forceinline__ uint32_t lm_f2u_ord(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
__device__ __forceinline__ float lm_u2f_ord(uint32_t u) {
    uint32_t f = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return __uint_as_float(f);
}

template <int MC, int R, int WPB>
__global__ void __launch_bounds__(WPB * 32)
k_q8p_pers_lmhead_minp_p1(const __nv_bfloat16* __restrict__ A, const int8_t* __restrict__ qs_base,
                          const uint16_t* __restrict__ d_base, int N, int K,
                          float delta_cut,
                          float* __restrict__ blk_val, int32_t* __restrict__ blk_id,
                          uint32_t* __restrict__ d_gmax, uint32_t* __restrict__ d_sup_cnt,
                          int32_t* __restrict__ d_sup_ids, float* __restrict__ d_sup_vals,
                          int sup_cap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    extern __shared__ uint4 smem_u4[];
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int nb = K >> 5, K8 = K >> 3;
    const int bl = lane >> 1, half = lane & 1;
    const int n_sub = nb >> 4;
    const float sc = 1.0f / 128.0f;
    float* s_bv = reinterpret_cast<float*>(smem_u4 + MC * K8);
    int32_t* s_bi = reinterpret_cast<int32_t*>(s_bv + MC * WPB);
    __shared__ float s_gth[MC];
    for (int i = tid; i < K8; i += WPB * 32) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            uint4 bv = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + i);
            smem_u4[m * K8 + i] = kq_bf16x8_to_f16x8_scaled(bv, sc);
        }
    }
    if (tid < MC) s_gth[tid] = -FLT_MAX;
    __syncthreads();
    const __half2 bias = __float2half2_rn(1152.0f);
    const int rows_per_blk = WPB * R;
    const int stride = gridDim.x * rows_per_blk;
    float bv_r[MC];
    int32_t bi_r[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) { bv_r[m] = -FLT_MAX; bi_r[m] = 0x7FFFFFFF; }

    for (int row_blk = blockIdx.x * rows_per_blk; row_blk < N; row_blk += stride) {
        const int row0 = row_blk + warp_id * R;
        if (row0 >= N) continue;
        const int8_t* qs_p[R]; const uint16_t* d_p[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int rr = (row0 + r < N) ? (row0 + r) : 0;
            qs_p[r] = qs_base + (size_t)rr * K + (bl << 5) + (half << 4);
            d_p[r]  = d_base  + (size_t)rr * nb + bl;
        }
        float acc[R][MC];
        #pragma unroll
        for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
        #pragma unroll 1
        for (int sub = 0; sub < n_sub; ++sub) {
            const int bs = sub * 16;
            uint4 qv[R]; float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                qv[r] = __ldg(reinterpret_cast<const uint4*>(qs_p[r] + (bs << 5)));
                dw[r] = 128.0f * __half2float(__ushort_as_half(__ldg(d_p[r] + bs)));
            }
            const int aoff = (sub << 6) + (lane << 1);
            __half2 s2[R][MC];
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) s2[r][m] = __float2half2_rn(0.0f);
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                __half2 a[MC][4];
                #pragma unroll
                for (int m = 0; m < MC; ++m) *reinterpret_cast<uint4*>(&a[m][0]) = smem_u4[m * K8 + aoff + part];
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint32_t ux = (&qv[r].x)[part * 2 + u] ^ 0x80808080u;
                        const uint32_t h01_u = __byte_perm(ux, 0x64006400u, 0x5150u);
                        const uint32_t h23_u = __byte_perm(ux, 0x64006400u, 0x5352u);
                        const __half2 w01 = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias);
                        const __half2 w23 = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias);
                        #pragma unroll
                        for (int m = 0; m < MC; ++m) {
                            s2[r][m] = __hfma2(a[m][u * 2 + 0], w01, s2[r][m]);
                            s2[r][m] = __hfma2(a[m][u * 2 + 1], w23, s2[r][m]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) {
                float2 sf = __half22float2(s2[r][m]);
                acc[r][m] = fmaf(sf.x + sf.y, dw[r], acc[r][m]);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                #pragma unroll
                for (int m = 0; m < MC; ++m) {
                    const float s = kq_warp_sum(acc[r][m]);
                    if (lane == 0) {
                        if (s > bv_r[m]) {
                            bv_r[m] = s;
                            bi_r[m] = row;
                            atomicMax(&d_gmax[m], lm_f2u_ord(s));
                            const float lth = s + delta_cut;
                            if (lth > s_gth[m]) s_gth[m] = lth;
                        } else if (s == bv_r[m] && row < bi_r[m]) {
                            bi_r[m] = row;
                        }
                        if (s >= s_gth[m]) {
                            const float gth = lm_u2f_ord(__ldcg(&d_gmax[m])) + delta_cut;
                            if (gth > s_gth[m]) s_gth[m] = gth;
                            if (s >= gth && __ldcg(&d_sup_cnt[m]) <= (uint32_t)sup_cap) {
                                const uint32_t pos = atomicAdd(&d_sup_cnt[m], 1u);
                                if ((int)pos < sup_cap) {
                                    d_sup_ids[(size_t)m * (size_t)sup_cap + pos] = row;
                                    d_sup_vals[(size_t)m * (size_t)sup_cap + pos] = s;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            s_bv[m * WPB + warp_id] = bv_r[m];
            s_bi[m * WPB + warp_id] = bi_r[m];
        }
    }
    __syncthreads();
    if (warp_id == 0) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            float bv = (lane < WPB) ? s_bv[m * WPB + lane] : -FLT_MAX;
            int32_t bi = (lane < WPB) ? s_bi[m * WPB + lane] : 0x7FFFFFFF;
            #pragma unroll
            for (int off = WPB / 2; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                blk_val[m * gridDim.x + blockIdx.x] = bv;
                blk_id[m * gridDim.x + blockIdx.x] = bi;
            }
        }
    }
#endif
}

__global__ void __launch_bounds__(256)
k_q8p_pers_lmhead_minp_p2(const float* __restrict__ bv, const int32_t* __restrict__ bi, int n,
                          float delta_cut,
                          uint32_t* __restrict__ d_gmax, uint32_t* __restrict__ d_sup_cnt,
                          const int32_t* __restrict__ d_sup_ids, const float* __restrict__ d_sup_vals,
                          int sup_cap,
                          int32_t* __restrict__ d_ovf_ids, float* __restrict__ d_ovf_vals,
                          int ovf_stride, int max_cands,
                          NcSamplePack* __restrict__ out_pack) {
    const int m = blockIdx.x, tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    float v = -FLT_MAX;
    int32_t idx = 0x7FFFFFFF;
    for (int i = tid; i < n; i += 256) {
        const float tv = bv[m * n + i];
        const int32_t ti = bi[m * n + i];
        if (tv > v || (tv == v && ti < idx)) { v = tv; idx = ti; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ float s_gmax;
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_out;
    if (lane == 0) { s_v[wid] = v; s_i[wid] = idx; }
    __syncthreads();
    if (wid == 0) {
        v = (lane < 8) ? s_v[lane] : -FLT_MAX;
        idx = (lane < 8) ? s_i[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            if (idx == 0x7FFFFFFF) idx = 0;
            s_gmax = v;
            s_cnt = d_sup_cnt[m];
            s_out = 0u;
            d_gmax[m] = 0u;
            d_sup_cnt[m] = 0u;
            out_pack[m].max_id = idx;
            out_pack[m].max_v = v;
            out_pack[m].pad = 0;
            out_pack[m].cnt = ((int)s_cnt > sup_cap) ? -1 : 0;
        }
    }
    __syncthreads();
    const uint32_t scnt = s_cnt;
    if ((int)scnt > sup_cap) return;
    const float thresh = s_gmax + delta_cut;
    const int32_t* sup_i = d_sup_ids + (size_t)m * (size_t)sup_cap;
    const float*   sup_v = d_sup_vals + (size_t)m * (size_t)sup_cap;
    int32_t* ovf_i = d_ovf_ids + (size_t)m * (size_t)ovf_stride;
    float*   ovf_v = d_ovf_vals + (size_t)m * (size_t)ovf_stride;
    const unsigned int lane_mask_lt = (1u << lane) - 1u;
    for (uint32_t base = 0; base < scnt; base += 256u) {
        const uint32_t k = base + (uint32_t)tid;
        int32_t tok = 0;
        float val = 0.0f;
        bool keep = false;
        if (k < scnt) {
            val = sup_v[k];
            if (val >= thresh) {
                tok = sup_i[k];
                keep = true;
            }
        }
        const unsigned int mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask != 0u) {
            uint32_t bpos = 0u;
            if (lane == 0) bpos = atomicAdd(&s_out, __popc(mask));
            bpos = __shfl_sync(0xFFFFFFFFu, bpos, 0);
            if (keep) {
                const int pos = (int)(bpos + __popc(mask & lane_mask_lt));
                if (pos < NC_SAMPLE_PACK_PREFETCH) {
                    out_pack[m].ids[pos] = tok;
                    out_pack[m].vals[pos] = val;
                } else if (pos < max_cands) {
                    ovf_i[pos - NC_SAMPLE_PACK_PREFETCH] = tok;
                    ovf_v[pos - NC_SAMPLE_PACK_PREFETCH] = val;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) out_pack[m].cnt = (int32_t)s_out;
}

bool nc_q8p_lmhead_minp_f32(const __nv_bfloat16* A, const NcLinearWeight& W,
                            int M, float delta_cut,
                            float* d_meta_scratch,
                            int32_t* d_sup_ids, float* d_sup_vals, int sup_cap,
                            int32_t* d_ovf_ids, float* d_ovf_vals, int max_cands,
                            NcSamplePack* d_out_pack, cudaStream_t stream,
                            float* d_dot_hi_buf) {
    const int mode = nc_lmhead_fuse_max_mode();
    if (mode <= 0 || !nc_q8p_pers_enabled()) return false;
    const bool m_ok = (mode >= 2) ? (M >= 1 && M <= 3) : (M == 2);
    if (W.qtype != NcQuantType::Q8_P || !m_ok || W.N <= 0 || (W.K % 512 != 0)) return false;
    if (!A || !d_meta_scratch || !d_sup_ids || !d_sup_vals || !d_ovf_ids || !d_ovf_vals || !d_out_pack) return false;
    if (W.is_q44) {
        return nc_q44_lmhead_minp_impl(A, W, M, delta_cut, d_dot_hi_buf, d_meta_scratch,
                                       d_sup_ids, d_sup_vals, sup_cap,
                                       d_ovf_ids, d_ovf_vals, max_cands, d_out_pack, stream);
    }
    int dev = 0; cudaGetDevice(&dev);
    const size_t sm = (size_t)M * (size_t)W.K * 2u + (size_t)M * 8u * 8u;
    if (!nc_is_sm60_cached(dev) || sm > 32768u) return false;
    const int smc = nc_sm_count_cached(dev);
    const int blks_sm = (int)(65536u / sm);
    const int cap = smc * ((blks_sm < nc_q8p_blks_sm_cap()) ? blks_sm : nc_q8p_blks_sm_cap());
    const int need = (W.N + 15) / 16;
    const int pg = (need < cap) ? need : cap;
    if (pg <= 0 || pg > 336) return false;
    const int8_t* qs_base = reinterpret_cast<const int8_t*>(W.raw);
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(W.raw + nc_q8p_qs_bytes(W.N, W.K));
    float* blk_val = d_meta_scratch;
    int32_t* blk_id = reinterpret_cast<int32_t*>(d_meta_scratch + 6 * 336);
    uint32_t* d_gmax = reinterpret_cast<uint32_t*>(d_meta_scratch + 6 * 336 * 2);
    uint32_t* d_sup_cnt = d_gmax + 6;
    switch (M) {
        case 1: k_q8p_pers_lmhead_minp_p1<1, 2, 8><<<pg, 256, sm, stream>>>(A, qs_base, d_base, W.N, W.K, delta_cut, blk_val, blk_id, d_gmax, d_sup_cnt, d_sup_ids, d_sup_vals, sup_cap); break;
        case 2: k_q8p_pers_lmhead_minp_p1<2, 2, 8><<<pg, 256, sm, stream>>>(A, qs_base, d_base, W.N, W.K, delta_cut, blk_val, blk_id, d_gmax, d_sup_cnt, d_sup_ids, d_sup_vals, sup_cap); break;
        case 3: k_q8p_pers_lmhead_minp_p1<3, 2, 8><<<pg, 256, sm, stream>>>(A, qs_base, d_base, W.N, W.K, delta_cut, blk_val, blk_id, d_gmax, d_sup_cnt, d_sup_ids, d_sup_vals, sup_cap); break;
        default: return false;
    }
    k_q8p_pers_lmhead_minp_p2<<<M, 256, 0, stream>>>(
        blk_val, blk_id, pg, delta_cut, d_gmax, d_sup_cnt,
        d_sup_ids, d_sup_vals, sup_cap,
        d_ovf_ids, d_ovf_vals, max_cands, max_cands, d_out_pack);
    return true;
}

void nc_q8p_indexed_linear_f32(const __nv_bfloat16* A, const NcLinearWeight& W,
                               const int32_t* d_row_ids, int N_sub, float* C,
                               int M, cudaStream_t stream) {
    if (M <= 0 || N_sub <= 0 || W.qtype != NcQuantType::Q8_P) return;
    if (W.is_q44) {
        const uint8_t *hi4 = nullptr, *lo4 = nullptr; const uint16_t* d16 = nullptr;
        if (!nc_q44_ptrs(W, hi4, lo4, d16)) return;
        k_q44_linear_f32<<<(N_sub + 7) / 8, 256, 0, stream>>>(A, hi4, lo4, d16, d_row_ids, N_sub, M, W.K, C);
        return;
    }
    const int8_t* qs_base = reinterpret_cast<const int8_t*>(W.raw);
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(W.raw + nc_q8p_qs_bytes(W.N, W.K));
    const int grid = (N_sub + 7) / 8;
    for (int m = 0; m < M; m += 8) {
        const int mc = (M - m < 8) ? (M - m) : 8;
        const __nv_bfloat16* Am = A + (int64_t)m * W.K;
        float* Cm = C + (int64_t)m * N_sub;
        if (nc_q8p_pers_enabled() && mc >= 2 && mc <= 4 && (W.K % 512 == 0)) {
            int dev = 0; cudaGetDevice(&dev);
            const size_t sm = (size_t)mc * (size_t)W.K * 2u;
            if (nc_is_sm60_cached(dev) && sm <= 24576u) {
                const int smc = nc_sm_count_cached(dev);
                const int blks_sm = (int)(65536u / sm);
                const int cap = smc * ((blks_sm < nc_q8p_blks_sm_cap()) ? blks_sm : nc_q8p_blks_sm_cap());
                const int need = (N_sub + 15) / 16;
                const int pg = (need < cap) ? need : cap;
                if (pg > 0) {
                    switch (mc) {
                        case 2: k_q8p_pers_indexed_bf16_t<2, 2, 8><<<pg, 256, sm, stream>>>(Am, qs_base, d_base, d_row_ids, N_sub, Cm, W.K); continue;
                        case 3: k_q8p_pers_indexed_bf16_t<3, 2, 8><<<pg, 256, sm, stream>>>(Am, qs_base, d_base, d_row_ids, N_sub, Cm, W.K); continue;
                        case 4: k_q8p_pers_indexed_bf16_t<4, 2, 8><<<pg, 256, sm, stream>>>(Am, qs_base, d_base, d_row_ids, N_sub, Cm, W.K); continue;
                        default: break;
                    }
                }
            }
        }
        if (nc_q8p_opt_enabled() && mc >= 2 && mc <= 4) {
            int dev = 0; cudaGetDevice(&dev);
            if (nc_is_sm60_cached(dev)) {
                const size_t nh = (size_t)mc * (size_t)W.K;
                __half* ah = get_q8p_opt_ah_scratch(dev, nh);
                if (ah) {
                    k_kq_bf16_to_f16_scaled<<<(int)((nh + 255) / 256), 256, 0, stream>>>(Am, ah, (int64_t)nh, 1.0f / 128.0f);
                    const __half2* ah2 = reinterpret_cast<const __half2*>(ah);
                    switch (mc) {
                        case 1: k_q8p_opt_gemv_indexed_t<1, 2><<<grid, 128, 0, stream>>>(ah2, qs_base, d_base, d_row_ids, N_sub, Cm, W.K); continue;
                        case 2: k_q8p_opt_gemv_indexed_t<2, 2><<<grid, 128, 0, stream>>>(ah2, qs_base, d_base, d_row_ids, N_sub, Cm, W.K); continue;
                        case 3: k_q8p_opt_gemv_indexed_t<3, 2><<<grid, 128, 0, stream>>>(ah2, qs_base, d_base, d_row_ids, N_sub, Cm, W.K); continue;
                        case 4: k_q8p_opt_gemv_indexed_t<4, 2><<<grid, 128, 0, stream>>>(ah2, qs_base, d_base, d_row_ids, N_sub, Cm, W.K); continue;
                        default: break;
                    }
                }
            }
        }
        switch (mc) {
            case 1: k_q8p_gemv_indexed_t<1, 2><<<grid, 128, 0, stream>>>(Am, qs_base, d_base, d_row_ids, N_sub, Cm, W.K); break;
            case 2: k_q8p_gemv_indexed_t<2, 2><<<grid, 128, 0, stream>>>(Am, qs_base, d_base, d_row_ids, N_sub, Cm, W.K); break;
            case 3: k_q8p_gemv_indexed_t<3, 2><<<grid, 128, 0, stream>>>(Am, qs_base, d_base, d_row_ids, N_sub, Cm, W.K); break;
            case 4: k_q8p_gemv_indexed_t<4, 2><<<grid, 128, 0, stream>>>(Am, qs_base, d_base, d_row_ids, N_sub, Cm, W.K); break;
            case 5: k_q8p_gemv_indexed_t<5, 2><<<grid, 128, 0, stream>>>(Am, qs_base, d_base, d_row_ids, N_sub, Cm, W.K); break;
            case 6: k_q8p_gemv_indexed_t<6, 2><<<grid, 128, 0, stream>>>(Am, qs_base, d_base, d_row_ids, N_sub, Cm, W.K); break;
            case 7: k_q8p_gemv_indexed_t<7, 2><<<grid, 128, 0, stream>>>(Am, qs_base, d_base, d_row_ids, N_sub, Cm, W.K); break;
            default: k_q8p_gemv_indexed_t<8, 2><<<grid, 128, 0, stream>>>(Am, qs_base, d_base, d_row_ids, N_sub, Cm, W.K); break;
        }
    }
}

void nc_quant_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img,
                              int M, int K, cudaStream_t stream) {
    const int nb = K >> 5;
    const int total_blks = M * nb;
    const int grid = (total_blks + 3) / 4;
    const size_t dsz = nc_act_img_dsz(K);
    const size_t cs  = nc_act_img_col_bytes(K);
    k_quant_bf16_to_act_img<<<grid, 128, 0, stream>>>(x, act_img, M, K, cs, dsz);
}

void nc_dequant_to_bf16(NcQuantType qt, const uint8_t* src, __nv_bfloat16* dst,
                        int64_t total_elems, cudaStream_t stream) {
    launch_dequant_t<__nv_bfloat16>(qt, src, dst, total_elems, stream);
}

void nc_dequant_to_f16(NcQuantType qt, const uint8_t* src, __half* dst,
                       int64_t total_elems, cudaStream_t stream) {
    launch_dequant_t<__half>(qt, src, dst, total_elems, stream);
}


// Fast sm_60 int8x4 -> half2x2 using PRMT + magic bias (1024+u-1152 = q, 0 I2F!).
static __device__ __forceinline__ void nc_q8p_4_to_h2x2(uint32_t q4, __half2 sc, __half2& o01, __half2& o23) {
    const uint32_t u = q4 ^ 0x80808080u;
    const uint32_t p01 = __byte_perm(u, 0x64646464u, 0x5140u);
    const uint32_t p23 = __byte_perm(u, 0x64646464u, 0x5342u);
    const __half2 bias = __float2half2_rn(-1152.0f);
    o01 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p01), bias), sc);
    o23 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p23), bias), sc);
}

// Fast sm_60 uint4_nibble x4 -> half2x2 using PRMT + magic bias (1024+u4-1032 = u4-8, 0 I2F!).
static __device__ __forceinline__ void nc_q4p_4_to_h2x2(uint32_t u4, __half2 sc, __half2& o01, __half2& o23) {
    const uint32_t p01 = __byte_perm(u4, 0x64646464u, 0x5140u);
    const uint32_t p23 = __byte_perm(u4, 0x64646464u, 0x5342u);
    const __half2 bias = __float2half2_rn(-1032.0f);
    o01 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p01), bias), sc);
    o23 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p23), bias), sc);
}

// SHFL-free 2D-tiled fused HFMA2 GEMM for planar Q8_P / Q4_P (M=17..64, K%32==0).
// Reads weights ONCE per tile (4.7x-6.4x less HBM2 vs dequant+cublasHgemm on sm_60!).
template <bool IS_Q4P, int BM, int BN, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
k_qp_gemm_2d_short_sm60(const __nv_bfloat16* __restrict__ A,
                        const uint8_t* __restrict__ qs_base,
                        const uint16_t* __restrict__ d_base,
                        __nv_bfloat16* __restrict__ C,
                        int M, int N, int K) {
    constexpr int KT = 32;
    constexpr int KT2 = 16;
    constexpr int NTHR = (BM / TM) * (BN / TN);
    const int tid = threadIdx.x;
    const int tn_idx = tid % (BN / TN);
    const int tm_idx = tid / (BN / TN);
    const int n_cta0 = blockIdx.x * BN;
    const int m_cta0 = blockIdx.y * BM;
    const int nb_k = K >> 5;

    __shared__ __half2 s_W[KT2][BN + 1];
    __shared__ __half2 s_A[KT2][BM + 1];

    __half2 acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            acc[i][j] = __float2half2_rn(0.0f);

    const int n_m = min(BM, M - m_cta0);
    const int n_n = min(BN, N - n_cta0);
    const int m_r0 = tm_idx * TM;
    const int n_r0 = tn_idx * TN;

    for (int k0 = 0; k0 < K; k0 += KT) {
        const int b_k = k0 >> 5;
        for (int idx = tid; idx < BN * 8; idx += NTHR) {
            const int n_loc = idx >> 3;
            const int g = idx & 7;
            const int n = n_cta0 + n_loc;
            if (n < N) {
                const int64_t bk = (int64_t)n * nb_k + b_k;
                const __half2 sc = __half2half2(__ushort_as_half(__ldg(d_base + bk)));
                __half2 h01, h23;
                if constexpr (!IS_Q4P) {
                    const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(qs_base + (int64_t)n * K + k0 + g * 4));
                    nc_q8p_4_to_h2x2(q4, sc, h01, h23);
                } else {
                    const int h = g >> 2;
                    const int is_hi = (g >> 1) & 1;
                    const int sub = g & 1;
                    const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(qs_base + bk * 16 + h * 8 + sub * 4));
                    const uint32_t u4 = is_hi ? ((raw >> 4) & 0x0F0F0F0Fu) : (raw & 0x0F0F0F0Fu);
                    nc_q4p_4_to_h2x2(u4, sc, h01, h23);
                }
                s_W[g * 2][n_loc]     = h01;
                s_W[g * 2 + 1][n_loc] = h23;
            } else {
                s_W[g * 2][n_loc]     = __float2half2_rn(0.0f);
                s_W[g * 2 + 1][n_loc] = __float2half2_rn(0.0f);
            }
        }
        for (int idx = tid; idx < BM * 8; idx += NTHR) {
            const int m_loc = idx >> 3;
            const int g = idx & 7;
            if (m_loc < n_m) {
                const uint2 u = __ldg(reinterpret_cast<const uint2*>(A + (int64_t)(m_cta0 + m_loc) * K + k0 + g * 4));
                __nv_bfloat162 b0, b1;
                memcpy(&b0, &u.x, 4); memcpy(&b1, &u.y, 4);
                const float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
                s_A[g * 2][m_loc]     = __floats2half2_rn(f0.x, f0.y);
                s_A[g * 2 + 1][m_loc] = __floats2half2_rn(f1.x, f1.y);
            } else {
                s_A[g * 2][m_loc]     = __float2half2_rn(0.0f);
                s_A[g * 2 + 1][m_loc] = __float2half2_rn(0.0f);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k2 = 0; k2 < KT2; ++k2) {
            __half2 ar[TM], wr[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) ar[i] = s_A[k2][m_r0 + i];
            #pragma unroll
            for (int j = 0; j < TN; ++j) wr[j] = s_W[k2][n_r0 + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = __hfma2(ar[i], wr[j], acc[i][j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        if (m_r0 + i >= n_m) break;
        __nv_bfloat16* c_row = C + (int64_t)(m_cta0 + m_r0 + i) * N + n_cta0 + n_r0;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            if (n_r0 + j < n_n) {
                const float2 fp = __half22float2(acc[i][j]);
                c_row[j] = __float2bfloat16_rn(fp.x + fp.y);
            }
        }
    }
}

bool nc_q8p_gemm_short_sm60(const __nv_bfloat16* A, const uint8_t* W_raw, __nv_bfloat16* C,
                            int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || M > 64 || N <= 0 || K <= 0 || (K & 31) != 0) return false;
    if ((((uintptr_t)A | (uintptr_t)W_raw) & 15u) != 0u) return false;
    const size_t qs_bytes = (((size_t)N * (size_t)K) + 255u) & ~size_t(255);
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(W_raw + qs_bytes);
    if (M <= 24 || (M <= 32 && N <= 4096)) {
        k_qp_gemm_2d_short_sm60<false, 32, 32, 4, 4><<<dim3((N + 31) / 32, 1), 64, 0, stream>>>(
            A, W_raw, d_base, C, M, N, K);
    } else if (M <= 32) {
        k_qp_gemm_2d_short_sm60<false, 32, 64, 4, 4><<<dim3((N + 63) / 64, 1), 128, 0, stream>>>(
            A, W_raw, d_base, C, M, N, K);
    } else if (N <= 4096) {
        k_qp_gemm_2d_short_sm60<false, 64, 32, 4, 4><<<dim3((N + 31) / 32, 1), 128, 0, stream>>>(
            A, W_raw, d_base, C, M, N, K);
    } else {
        k_qp_gemm_2d_short_sm60<false, 64, 128, 4, 8><<<dim3((N + 127) / 128, 1), 256, 0, stream>>>(
            A, W_raw, d_base, C, M, N, K);
    }
    return true;
}

bool nc_q4p_gemm_short_sm60(const __nv_bfloat16* A, const uint8_t* W_raw, __nv_bfloat16* C,
                            int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || M > 64 || N <= 0 || K <= 0 || (K & 31) != 0) return false;
    if ((((uintptr_t)A | (uintptr_t)W_raw) & 15u) != 0u) return false;
    const size_t qs_bytes = (((size_t)((int64_t)N * K >> 1)) + 255u) & ~size_t(255);
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(W_raw + qs_bytes);
    if (M <= 24 || (M <= 32 && N <= 4096)) {
        k_qp_gemm_2d_short_sm60<true, 32, 32, 4, 4><<<dim3((N + 31) / 32, 1), 64, 0, stream>>>(
            A, W_raw, d_base, C, M, N, K);
    } else if (M <= 32) {
        k_qp_gemm_2d_short_sm60<true, 32, 64, 4, 4><<<dim3((N + 63) / 64, 1), 128, 0, stream>>>(
            A, W_raw, d_base, C, M, N, K);
    } else if (N <= 4096) {
        k_qp_gemm_2d_short_sm60<true, 64, 32, 4, 4><<<dim3((N + 31) / 32, 1), 128, 0, stream>>>(
            A, W_raw, d_base, C, M, N, K);
    } else {
        k_qp_gemm_2d_short_sm60<true, 64, 128, 4, 8><<<dim3((N + 127) / 128, 1), 256, 0, stream>>>(
            A, W_raw, d_base, C, M, N, K);
    }
    return true;
}

// ============================================================================
// Round 4 Part B: Bit-Exact Column-Major Q8_P shared_w2 / dense.w2 Zero-Skip
// Layout (identical byte size, zero extra VRAM, zero requantization!):
//   qs_col[K, N]   (int8_t)
//   d_col[K/32, N] (uint16_t FP16 scale)
// ============================================================================
bool nc_shared_sparse_w2_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_SHARED_SPARSE_W2");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

uint32_t* nc_get_shared_nz_mask_buf(int dev, int nb_cols) {
    static uint32_t* d_buf[16] = {};
    static int d_cap[16] = {};
    if (dev < 0 || dev >= 16) return nullptr;
    if (d_cap[dev] < nb_cols) {
        if (d_buf[dev]) cudaFree(d_buf[dev]);
        int nc = (nb_cols < 1024) ? 1024 : nb_cols;
        if (cudaMalloc(&d_buf[dev], (size_t)nc * sizeof(uint32_t)) != cudaSuccess) {
            d_buf[dev] = nullptr; d_cap[dev] = 0; return nullptr;
        }
        cudaMemset(d_buf[dev], 0xFF, (size_t)nc * sizeof(uint32_t));
        d_cap[dev] = nc;
    }
    return d_buf[dev];
}

__global__ void __launch_bounds__(256) k_q8p_transpose_qs_to_col(
    const int8_t* __restrict__ src, int8_t* __restrict__ dst, int N, int K) {
    __shared__ int8_t tile[32][33];
    const int bx = blockIdx.x << 5; // k tile
    const int by = blockIdx.y << 5; // n tile
    const int lx = threadIdx.x, ly = threadIdx.y; // 32 x 8
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        const int r = by + ly + j;
        const int k = bx + lx;
        if (r < N && k < K) tile[ly + j][lx] = src[(int64_t)r * K + k];
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        const int k = bx + ly + j;
        const int r = by + lx;
        if (k < K && r < N) dst[(int64_t)k * N + r] = tile[lx][ly + j];
    }
}

__global__ void __launch_bounds__(256) k_q8p_transpose_d_to_col(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int N, int nb) {
    __shared__ uint16_t tile[32][33];
    const int bx = blockIdx.x << 5; // b tile
    const int by = blockIdx.y << 5; // n tile
    const int lx = threadIdx.x, ly = threadIdx.y; // 32 x 8
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        const int r = by + ly + j;
        const int b = bx + lx;
        if (r < N && b < nb) tile[ly + j][lx] = src[(int64_t)r * nb + b];
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        const int b = bx + ly + j;
        const int r = by + lx;
        if (b < nb && r < N) dst[(int64_t)b * N + r] = tile[lx][ly + j];
    }
}

bool nc_q8p_to_col_inplace(NcLinearWeight& w, cudaStream_t stream) {
    if (w.qtype != NcQuantType::Q8_P || w.is_col || w.raw == nullptr) return false;
    if ((w.N & 511) != 0 || (w.K & 255) != 0) return false;
    const size_t qs_bytes = nc_q8p_qs_bytes(w.N, w.K);
    const size_t tot_bytes = nc_q8p_total_bytes(w.N, w.K);
    uint8_t* tmp = nullptr;
    if (cudaMalloc(&tmp, tot_bytes) != cudaSuccess) return false;
    const int nb = w.K >> 5;
    k_q8p_transpose_qs_to_col<<<dim3((w.K + 31) / 32, (w.N + 31) / 32), dim3(32, 8), 0, stream>>>(
        reinterpret_cast<const int8_t*>(w.raw), reinterpret_cast<int8_t*>(tmp), w.N, w.K);
    k_q8p_transpose_d_to_col<<<dim3((nb + 31) / 32, (w.N + 31) / 32), dim3(32, 8), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(w.raw + qs_bytes), reinterpret_cast<uint16_t*>(tmp + qs_bytes), w.N, nb);
    cudaMemcpyAsync(w.raw, tmp, tot_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaStreamSynchronize(stream);
    cudaFree(tmp);
    w.is_col = true;
    return true;
}

template <typename DstT>
__global__ void __launch_bounds__(256) k_dequant_q8p_col(
    const int8_t* __restrict__ qs_col,
    const uint16_t* __restrict__ d_col,
    DstT* __restrict__ dst_col,
    int N, int K) {
    const int N4 = N >> 2;
    const int r4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int k = (int)blockIdx.y;
    if (r4 >= N4 || k >= K) return;
    const int64_t idx = (int64_t)k * N4 + r4;
    const int sb = k >> 5;
    const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(qs_col) + idx);
    const uint2 dv = __ldg(reinterpret_cast<const uint2*>(d_col + (int64_t)sb * N) + r4);
    const uint32_t u = qw ^ 0x80808080u;
    const uint32_t p01 = __byte_perm(u, 0x64646464u, 0x5140u);
    const uint32_t p23 = __byte_perm(u, 0x64646464u, 0x5342u);
    const __half2 bias = __float2half2_rn(-1152.0f);
    const __half2 sc01 = *reinterpret_cast<const __half2*>(&dv.x);
    const __half2 sc23 = *reinterpret_cast<const __half2*>(&dv.y);
    const __half2 o01 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p01), bias), sc01);
    const __half2 o23 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p23), bias), sc23);
    if constexpr (std::is_same_v<DstT, __half>) {
        uint2 o; memcpy(&o.x, &o01, 4); memcpy(&o.y, &o23, 4);
        reinterpret_cast<uint2*>(dst_col)[idx] = o;
    } else {
        const float2 f01 = __half22float2(o01);
        const float2 f23 = __half22float2(o23);
        dst_col[idx * 4 + 0] = kq_f32_to_bf16(f01.x);
        dst_col[idx * 4 + 1] = kq_f32_to_bf16(f01.y);
        dst_col[idx * 4 + 2] = kq_f32_to_bf16(f23.x);
        dst_col[idx * 4 + 3] = kq_f32_to_bf16(f23.y);
    }
}

// P5-10b K4-3a: Tile k_dequant_q8p_col_tile over 32 k-rows/CTA (1x d_col load vs 32x, exact KL=0!).
template <typename DstT>
__global__ void __launch_bounds__(256) k_dequant_q8p_col_tile32(
    const int8_t* __restrict__ qs_col,
    const uint16_t* __restrict__ d_col,
    DstT* __restrict__ dst_col,
    int N, int K, int r0, int nt) {
    const int N4 = N >> 2;
    const int nt4 = nt >> 2;
    const int r4_off = r0 >> 2;
    const int r4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int sb = (int)blockIdx.y;
    const int k0 = sb << 5;
    if (r4 >= nt4 || k0 >= K) return;
    const uint2 dv = __ldg(reinterpret_cast<const uint2*>(d_col + (int64_t)sb * N) + (r4_off + r4));
    const __half2 bias = __float2half2_rn(-1152.0f);
    const __half2 sc01 = *reinterpret_cast<const __half2*>(&dv.x);
    const __half2 sc23 = *reinterpret_cast<const __half2*>(&dv.y);
    const int k1 = min(K, k0 + 32);
    for (int k = k0; k < k1; ++k) {
        const int64_t src_idx = (int64_t)k * N4 + (r4_off + r4);
        const int64_t dst_idx = (int64_t)k * nt4 + r4;
        const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(qs_col) + src_idx);
        const uint32_t u = qw ^ 0x80808080u;
        const uint32_t p01 = __byte_perm(u, 0x64646464u, 0x5140u);
        const uint32_t p23 = __byte_perm(u, 0x64646464u, 0x5342u);
        const __half2 o01 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p01), bias), sc01);
        const __half2 o23 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p23), bias), sc23);
        if constexpr (std::is_same_v<DstT, __half>) {
            uint2 o; memcpy(&o.x, &o01, 4); memcpy(&o.y, &o23, 4);
            reinterpret_cast<uint2*>(dst_col)[dst_idx] = o;
        } else {
            const float2 f01 = __half22float2(o01);
            const float2 f23 = __half22float2(o23);
            dst_col[dst_idx * 4 + 0] = kq_f32_to_bf16(f01.x);
            dst_col[dst_idx * 4 + 1] = kq_f32_to_bf16(f01.y);
            dst_col[dst_idx * 4 + 2] = kq_f32_to_bf16(f23.x);
            dst_col[dst_idx * 4 + 3] = kq_f32_to_bf16(f23.y);
        }
    }
}

template <typename DstT>
__global__ void __launch_bounds__(256) k_dequant_q8p_col_tile(
    const int8_t* __restrict__ qs_col,
    const uint16_t* __restrict__ d_col,
    DstT* __restrict__ dst_col,
    int N, int K, int r0, int nt) {
    const int N4 = N >> 2;
    const int nt4 = nt >> 2;
    const int r4_off = r0 >> 2;
    const int r4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int k = (int)blockIdx.y;
    if (r4 >= nt4 || k >= K) return;
    const int64_t src_idx = (int64_t)k * N4 + (r4_off + r4);
    const int64_t dst_idx = (int64_t)k * nt4 + r4;
    const int sb = k >> 5;
    const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(qs_col) + src_idx);
    const uint2 dv = __ldg(reinterpret_cast<const uint2*>(d_col + (int64_t)sb * N) + (r4_off + r4));
    const uint32_t u = qw ^ 0x80808080u;
    const uint32_t p01 = __byte_perm(u, 0x64646464u, 0x5140u);
    const uint32_t p23 = __byte_perm(u, 0x64646464u, 0x5342u);
    const __half2 bias = __float2half2_rn(-1152.0f);
    const __half2 sc01 = *reinterpret_cast<const __half2*>(&dv.x);
    const __half2 sc23 = *reinterpret_cast<const __half2*>(&dv.y);
    const __half2 o01 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p01), bias), sc01);
    const __half2 o23 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p23), bias), sc23);
    if constexpr (std::is_same_v<DstT, __half>) {
        uint2 o; memcpy(&o.x, &o01, 4); memcpy(&o.y, &o23, 4);
        reinterpret_cast<uint2*>(dst_col)[dst_idx] = o;
    } else {
        const float2 f01 = __half22float2(o01);
        const float2 f23 = __half22float2(o23);
        dst_col[dst_idx * 4 + 0] = kq_f32_to_bf16(f01.x);
        dst_col[dst_idx * 4 + 1] = kq_f32_to_bf16(f01.y);
        dst_col[dst_idx * 4 + 2] = kq_f32_to_bf16(f23.x);
        dst_col[dst_idx * 4 + 3] = kq_f32_to_bf16(f23.y);
    }
}

static float* nc_get_shared_w2_f32_buf(int dev, size_t n_floats) {
    static float* d_buf[16] = {};
    static size_t d_cap[16] = {};
    if (dev < 0 || dev >= 16) return nullptr;
    if (d_cap[dev] < n_floats) {
        if (d_buf[dev]) cudaFree(d_buf[dev]);
        size_t nc = (n_floats < 65536u) ? 65536u : n_floats;
        if (cudaMalloc(&d_buf[dev], nc * sizeof(float)) != cudaSuccess) {
            d_buf[dev] = nullptr; d_cap[dev] = 0; return nullptr;
        }
        cudaMemset(d_buf[dev], 0, nc * sizeof(float));
        d_cap[dev] = nc;
    }
    return d_buf[dev];
}

void nc_prealloc_shared_w2_f32_buf(int dev, size_t n_floats) {
    (void)nc_get_shared_w2_f32_buf(dev, n_floats);
}

void nc_prealloc_q8p_ah_scratch(int dev, size_t need_halves) {
    (void)get_q8p_opt_ah_scratch(dev, need_halves);
}

__global__ void __launch_bounds__(256) k_q8p_sp_f32_to_bf16_zero(
    float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = kq_f32_to_bf16(src[i]);
        src[i] = 0.0f;
    }
}

__global__ void __launch_bounds__(256) k_q8p_sp_f32_copy_zero(
    float* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = src[i];
        src[i] = 0.0f;
    }
}

// Uniform-warp column-major Q8_P sparse GEMV:
// ROW_TILE=512 (32 lanes x uint4 = 512 B/col!) + HFMA2 + PRMT magic-bias ((u^0x80)-1152, 0 I2F!)
// Combines peak 512B DRAM burst efficiency with half-precision accum regs (M=1..6, 0 spills!)
template <int CNT, int WPB = 8, int ILP = 2>
__global__ void __launch_bounds__(WPB * 32) k_q8p_col_sparse_t(
    const __nv_bfloat16* __restrict__ A,
    const int8_t* __restrict__ qs_col,
    const uint16_t* __restrict__ d_col,
    const uint32_t* __restrict__ nz_mask,
    float* __restrict__ C,
    int N, int K, int b_chunk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int r_base = blockIdx.x << 9; // 512 rows/CTA
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int nb = K >> 5;
    const int bs = (int)blockIdx.y * b_chunk;
    const int be = min(nb, bs + b_chunk);
    const int N16 = N >> 4;
    const uint4* qs_u4 = reinterpret_cast<const uint4*>(qs_col) + (r_base >> 4) + lane;
    const __half2 h_bias = __float2half2_rn(-1152.0f);

    float acc[16][CNT];
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        #pragma unroll
        for (int m = 0; m < CNT; ++m) acc[j][m] = 0.0f;

    for (int sb = bs + wid; sb < be; sb += WPB) {
        uint32_t mask = __ldg(nz_mask + sb);
        if (mask == 0u) continue;
        const uint4 dv0 = __ldg(reinterpret_cast<const uint4*>(d_col + (int64_t)sb * N + r_base) + lane * 2);
        const uint4 dv1 = __ldg(reinterpret_cast<const uint4*>(d_col + (int64_t)sb * N + r_base) + lane * 2 + 1);
        uint32_t my_x[CNT];
        #pragma unroll
        for (int m = 0; m < CNT; ++m) {
            const float xf = kq_bf16_to_f32(__ldg(A + (int64_t)m * K + (sb << 5) + lane));
            const __half xh = __float2half_rn(xf * (1.0f / 64.0f));
            my_x[m] = (uint32_t)__half_as_ushort(xh);
        }
        __half2 bacc[8][CNT];
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            #pragma unroll
            for (int m = 0; m < CNT; ++m) bacc[j][m] = __float2half2_rn(0.0f);

        const int base_k = sb << 5;
        while (mask != 0u) {
            int nb_i = 0, dk[ILP];
            uint4 qw[ILP];
            #pragma unroll
            for (int i = 0; i < ILP; ++i) {
                if (mask != 0u) {
                    dk[i] = __ffs(mask) - 1;
                    mask &= (mask - 1u);
                    const uint4* p = qs_u4 + (int64_t)(base_k + dk[i]) * N16;
                    qw[i] = __ldg(p);
                    nb_i = i + 1;
                }
            }
            #pragma unroll
            for (int i = 0; i < ILP; ++i) {
                if (i < nb_i) {
                    const uint32_t us[4] = {
                        qw[i].x ^ 0x80808080u, qw[i].y ^ 0x80808080u,
                        qw[i].z ^ 0x80808080u, qw[i].w ^ 0x80808080u
                    };
                    __half2 wh[8];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const uint32_t p0 = __byte_perm(us[c], 0x64006400u, 0x5150u);
                        const uint32_t p1 = __byte_perm(us[c], 0x64006400u, 0x5352u);
                        wh[c * 2 + 0] = __hadd2(*reinterpret_cast<const __half2*>(&p0), h_bias);
                        wh[c * 2 + 1] = __hadd2(*reinterpret_cast<const __half2*>(&p1), h_bias);
                    }
                    #pragma unroll
                    for (int m = 0; m < CNT; ++m) {
                        const uint32_t xb = __shfl_sync(0xFFFFFFFFu, my_x[m], dk[i]);
                        if ((xb & 0x7FFFu) != 0u) {
                            const uint32_t xp = xb | (xb << 16);
                            const __half2 xh = *reinterpret_cast<const __half2*>(&xp);
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) bacc[j][m] = __hfma2(wh[j], xh, bacc[j][m]);
                        }
                    }
                }
            }
        }
        const uint32_t dws[8] = {dv0.x, dv0.y, dv0.z, dv0.w, dv1.x, dv1.y, dv1.z, dv1.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const __half h0 = *reinterpret_cast<const __half*>(&dws[j]);
            const uint16_t h1u = (uint16_t)(dws[j] >> 16);
            const __half h1 = *reinterpret_cast<const __half*>(&h1u);
            const float s0 = __half2float(h0) * 64.0f;
            const float s1 = __half2float(h1) * 64.0f;
            #pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const float2 f = __half22float2(bacc[j][m]);
                acc[2 * j][m]     = fmaf(f.x, s0, acc[2 * j][m]);
                acc[2 * j + 1][m] = fmaf(f.y, s1, acc[2 * j + 1][m]);
            }
        }
    }

    // P7-2b: stride-33 swizzle r + (r >> 5) eliminates 16-way write conflicts (0 conflicts read & write, KL=0).
    __shared__ float s_red[WPB][512 + 16];
    #pragma unroll
    for (int m = 0; m < CNT; ++m) {
        const int sr_base = (lane << 4) + (lane >> 1);
        #pragma unroll
        for (int j = 0; j < 16; ++j) s_red[wid][sr_base + j] = acc[j][m];
        __syncthreads();
        for (int r = tid; r < 512; r += WPB * 32) {
            const int rs = r + (r >> 5);
            float sum = s_red[0][rs];
            #pragma unroll
            for (int w = 1; w < WPB; ++w) sum += s_red[w][rs];
            if (sum != 0.0f) atomicAdd(&C[(int64_t)m * N + r_base + r], sum);
        }
        if (m + 1 < CNT) __syncthreads();
    }
#endif
}

// ROW_TILE=256 (32 lanes x uint2 = 256 B/col) + HFMA2 + PRMT magic-bias for M=4..6:
// Halves regs/SMEM vs RT512 (M=4: 137r->78r 3 CTAs/SM, M=5: 162r->89r 2/SM, M=6: 188r->103r 2/SM, 0 spills!)
template <int CNT, int WPB = 8, int ILP = 2>
__global__ void __launch_bounds__(WPB * 32) k_q8p_col_sparse_t_rt256(
    const __nv_bfloat16* __restrict__ A,
    const int8_t* __restrict__ qs_col,
    const uint16_t* __restrict__ d_col,
    const uint32_t* __restrict__ nz_mask,
    float* __restrict__ C,
    int N, int K, int b_chunk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int r_base = blockIdx.x << 8; // 256 rows/CTA
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int nb = K >> 5;
    const int bs = (int)blockIdx.y * b_chunk;
    const int be = min(nb, bs + b_chunk);
    const int N8 = N >> 3;
    const uint2* qs_u2 = reinterpret_cast<const uint2*>(qs_col) + (r_base >> 3) + lane;
    const __half2 h_bias = __float2half2_rn(-1152.0f);

    float acc[8][CNT];
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        #pragma unroll
        for (int m = 0; m < CNT; ++m) acc[j][m] = 0.0f;

    for (int sb = bs + wid; sb < be; sb += WPB) {
        uint32_t mask = __ldg(nz_mask + sb);
        if (mask == 0u) continue;
        const uint4 dv0 = __ldg(reinterpret_cast<const uint4*>(d_col + (int64_t)sb * N + r_base) + lane);
        uint32_t my_x[CNT];
        #pragma unroll
        for (int m = 0; m < CNT; ++m) {
            const float xf = kq_bf16_to_f32(__ldg(A + (int64_t)m * K + (sb << 5) + lane));
            const __half xh = __float2half_rn(xf * (1.0f / 64.0f));
            my_x[m] = (uint32_t)__half_as_ushort(xh);
        }
        __half2 bacc[4][CNT];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int m = 0; m < CNT; ++m) bacc[j][m] = __float2half2_rn(0.0f);

        const int base_k = sb << 5;
        while (mask != 0u) {
            int nb_i = 0, dk[ILP];
            uint2 qw[ILP];
            #pragma unroll
            for (int i = 0; i < ILP; ++i) {
                if (mask != 0u) {
                    dk[i] = __ffs(mask) - 1;
                    mask &= (mask - 1u);
                    const uint2* p = qs_u2 + (int64_t)(base_k + dk[i]) * N8;
                    qw[i] = __ldg(p);
                    nb_i = i + 1;
                }
            }
            #pragma unroll
            for (int i = 0; i < ILP; ++i) {
                if (i < nb_i) {
                    const uint32_t us[2] = {qw[i].x ^ 0x80808080u, qw[i].y ^ 0x80808080u};
                    __half2 wh[4];
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const uint32_t p0 = __byte_perm(us[c], 0x64006400u, 0x5150u);
                        const uint32_t p1 = __byte_perm(us[c], 0x64006400u, 0x5352u);
                        wh[c * 2 + 0] = __hadd2(*reinterpret_cast<const __half2*>(&p0), h_bias);
                        wh[c * 2 + 1] = __hadd2(*reinterpret_cast<const __half2*>(&p1), h_bias);
                    }
                    #pragma unroll
                    for (int m = 0; m < CNT; ++m) {
                        const uint32_t xb = __shfl_sync(0xFFFFFFFFu, my_x[m], dk[i]);
                        if ((xb & 0x7FFFu) != 0u) {
                            const uint32_t xp = xb | (xb << 16);
                            const __half2 xh = *reinterpret_cast<const __half2*>(&xp);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) bacc[j][m] = __hfma2(wh[j], xh, bacc[j][m]);
                        }
                    }
                }
            }
        }
        const uint32_t dws[4] = {dv0.x, dv0.y, dv0.z, dv0.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __half h0 = *reinterpret_cast<const __half*>(&dws[j]);
            const uint16_t h1u = (uint16_t)(dws[j] >> 16);
            const __half h1 = *reinterpret_cast<const __half*>(&h1u);
            const float s0 = __half2float(h0) * 64.0f;
            const float s1 = __half2float(h1) * 64.0f;
            #pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const float2 f = __half22float2(bacc[j][m]);
                acc[2 * j][m]     = fmaf(f.x, s0, acc[2 * j][m]);
                acc[2 * j + 1][m] = fmaf(f.y, s1, acc[2 * j + 1][m]);
            }
        }
    }

    // P7-2b: stride-33 swizzle r + (r >> 5) eliminates 8-way write conflicts (0 conflicts read & write, KL=0).
    __shared__ float s_red[WPB][256 + 8];
    for (int m = 0; m < CNT; ++m) {
        const int sr_base = (lane << 3) + (lane >> 2);
        #pragma unroll
        for (int j = 0; j < 8; ++j) s_red[wid][sr_base + j] = acc[j][m];
        __syncthreads();
        for (int r = tid; r < 256; r += WPB * 32) {
            const int rs = r + (r >> 5);
            float sum = s_red[0][rs];
            #pragma unroll
            for (int w = 1; w < WPB; ++w) sum += s_red[w][rs];
            if (sum != 0.0f) atomicAdd(&C[(int64_t)m * N + r_base + r], sum);
        }
        if (m + 1 < CNT) __syncthreads();
    }
#endif
}

template <typename OutT>
static void launch_q8p_col_sparse(const __nv_bfloat16* A, const uint8_t* W, OutT* C,
                                  int mc, int N, int K, cudaStream_t stream) {
    int dev = 0; cudaGetDevice(&dev);
    const int nb = K >> 5;
    uint32_t* d_nz = nc_get_shared_nz_mask_buf(dev, nb);
    float* d_tmp = nc_get_shared_w2_f32_buf(dev, (size_t)mc * (size_t)N);
    const int8_t* qs_col = reinterpret_cast<const int8_t*>(W);
    const uint16_t* d_col = reinterpret_cast<const uint16_t*>(W + nc_q8p_qs_bytes(N, K));
    if (mc >= 4) {
        const int gz = (K >= 8192) ? 32 : 16;
        const int b_chunk = (nb + gz - 1) / gz;
        dim3 grid(N >> 8, gz);
        switch (mc) {
            case 4: k_q8p_col_sparse_t_rt256<4, 8, 2><<<grid, 256, 0, stream>>>(A, qs_col, d_col, d_nz, d_tmp, N, K, b_chunk); break;
            case 5: k_q8p_col_sparse_t_rt256<5, 8, 2><<<grid, 256, 0, stream>>>(A, qs_col, d_col, d_nz, d_tmp, N, K, b_chunk); break;
            default: k_q8p_col_sparse_t_rt256<6, 8, 2><<<grid, 256, 0, stream>>>(A, qs_col, d_col, d_nz, d_tmp, N, K, b_chunk); break;
        }
    } else {
        const int gz = 16; // 6 * 16 = 96 CTAs
        const int b_chunk = (nb + gz - 1) / gz;
        dim3 grid(N >> 9, gz);
        switch (mc) {
            case 1: k_q8p_col_sparse_t<1, 8, 2><<<grid, 256, 0, stream>>>(A, qs_col, d_col, d_nz, d_tmp, N, K, b_chunk); break;
            case 2: k_q8p_col_sparse_t<2, 8, 2><<<grid, 256, 0, stream>>>(A, qs_col, d_col, d_nz, d_tmp, N, K, b_chunk); break;
            default: k_q8p_col_sparse_t<3, 8, 2><<<grid, 256, 0, stream>>>(A, qs_col, d_col, d_nz, d_tmp, N, K, b_chunk); break;
        }
    }
    const int n_out = mc * N;
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        k_q8p_sp_f32_to_bf16_zero<<<(n_out + 255) / 256, 256, 0, stream>>>(d_tmp, C, n_out);
    } else {
        k_q8p_sp_f32_copy_zero<<<(n_out + 255) / 256, 256, 0, stream>>>(d_tmp, C, n_out);
    }
}

void nc_kquant_linear(cublasHandle_t handle,
                      const __nv_bfloat16* A, const uint8_t* A_act_img,
                      const NcLinearWeight& W, __nv_bfloat16* C, int M,
                      __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                      cudaStream_t stream, size_t scratch_elems) {
    const int N = W.N, K = W.K;
    if (W.qtype == NcQuantType::F16) {
        const size_t per_m_f16 = (size_t)K + (size_t)N;
        const int max_mt = (deq_scratch != nullptr && scratch_elems > 0)
            ? (int)(scratch_elems / per_m_f16)
            : M;
        if (M <= 8 || deq_scratch == nullptr || max_mt < 16) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                launch_f16_gemv_vec<__nv_bfloat16>(
                    A + (int64_t)m * K, reinterpret_cast<const __half*>(W.raw), C + (int64_t)m * N, mc, N, K, stream);
            }
            return;
        }
        const int num_m = (M + max_mt - 1) / max_mt;
        const int m_tile = std::min(M, (M + num_m - 1) / num_m);
        cublasSetStream(handle, stream);
        int dev = 0;
        cudaGetDevice(&dev);
        const bool use_hgemm = nc_hgemm_sm60_enabled(dev);
        const __half ha1 = __float2half(1.0f), hb0 = __float2half(0.0f);
        const float alpha = 1.0f, beta = 0.0f;
        for (int m0 = 0; m0 < M; m0 += m_tile) {
            const int mt = (M - m0 < m_tile) ? (M - m0) : m_tile;
            __half* a_f16 = reinterpret_cast<__half*>(deq_scratch);
            __half* c_f16 = a_f16 + (int64_t)mt * K;
            k_kq_bf16_to_f16<<<(int)(((int64_t)mt * K + 1023) / 1024), 256, 0, stream>>>(
                A + (int64_t)m0 * K, a_f16, (int64_t)mt * K);
            if (use_hgemm) {
                cublasHgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, mt, K, &ha1,
                            reinterpret_cast<const __half*>(W.raw), K, a_f16, K, &hb0, c_f16, N);
            } else {
                cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, mt, K, &alpha,
                             W.raw, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                             c_f16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
            k_kq_f16_to_bf16<<<(int)(((int64_t)mt * N + 1023) / 1024), 256, 0, stream>>>(
                c_f16, C + (int64_t)m0 * N, (int64_t)mt * N);
        }
        return;
    }
    if (W.qtype == NcQuantType::F32) {
        const size_t per_m_f32 = (size_t)2 * ((size_t)K + (size_t)N);
        const int max_mt = (deq_scratch != nullptr && scratch_elems > 0)
            ? (int)(scratch_elems / per_m_f32)
            : M;
        if (M <= 8 || deq_scratch == nullptr || max_mt < 16) {
            for (int m = 0; m < M; m += 8) {
                int mc = (M - m < 8) ? (M - m) : 8;
                launch_f32_gemv_vec<__nv_bfloat16>(
                    A + (int64_t)m * K, reinterpret_cast<const float*>(W.raw), C + (int64_t)m * N, mc, N, K, stream);
            }
            return;
        }
        const int num_m = (M + max_mt - 1) / max_mt;
        const int m_tile = std::min(M, (M + num_m - 1) / num_m);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        for (int m0 = 0; m0 < M; m0 += m_tile) {
            const int mt = (M - m0 < m_tile) ? (M - m0) : m_tile;
            float* a_f32 = reinterpret_cast<float*>(deq_scratch);
            float* c_f32 = a_f32 + (int64_t)mt * K;
            k_kq_bf16_to_f32<<<((int64_t)mt * K + 255) / 256, 256, 0, stream>>>(
                A + (int64_t)m0 * K, a_f32, (int64_t)mt * K);
            cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, mt, K, &alpha,
                         W.raw, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                         c_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            k_kq_f32_to_bf16<<<((int64_t)mt * N + 255) / 256, 256, 0, stream>>>(
                c_f32, C + (int64_t)m0 * N, (int64_t)mt * N);
        }
        return;
    }

    if (W.qtype == NcQuantType::Q8_P && W.is_col && (N & 511) == 0 && (K & 255) == 0) {
        if (M <= 6) {
            launch_q8p_col_sparse<__nv_bfloat16>(A, W.raw, C, M, N, K, stream);
            return;
        }
        // Prefill M > 4: dequant col-major Q8_P directly into col-major [N,K] + CUBLAS_OP_N!
        int dev = 0; cudaGetDevice(&dev);
        const bool has_bf16_tc = nc_device_has_bf16_tc(dev);
        const size_t need = has_bf16_tc ? (size_t)N * (size_t)K : ((size_t)N * (size_t)K + (size_t)M * ((size_t)K + (size_t)N));
        if (deq_scratch != nullptr && (scratch_elems == 0 || scratch_elems >= need)) {
            const size_t qs_bytes = nc_q8p_qs_bytes(N, K);
            const int8_t* qs_col = reinterpret_cast<const int8_t*>(W.raw);
            const uint16_t* d_col = reinterpret_cast<const uint16_t*>(W.raw + qs_bytes);
            float alpha = 1.0f, beta = 0.0f;
            cublasSetStream(handle, stream);
            if (has_bf16_tc) {
                k_dequant_q8p_col<__nv_bfloat16><<<dim3(((N >> 2) + 255) / 256, K), 256, 0, stream>>>(qs_col, d_col, deq_scratch, N, K);
                cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                             deq_scratch, CUDA_R_16BF, N, A, CUDA_R_16BF, K, &beta,
                             C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            } else {
                __half* w_f16 = reinterpret_cast<__half*>(deq_scratch);
                __half* a_f16 = w_f16 + (int64_t)N * K;
                __half* c_f16 = a_f16 + (int64_t)M * K;
                k_dequant_q8p_col<__half><<<dim3(((N >> 2) + 255) / 256, K), 256, 0, stream>>>(qs_col, d_col, w_f16, N, K);
                k_kq_bf16_to_f16<<<(int)(((int64_t)M * K + 1023) / 1024), 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
                if (nc_hgemm_sm60_enabled(dev)) {
                    nc_sm60_hgemm_ex(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, w_f16, N, a_f16, K, c_f16, N);
                } else {
                    cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                                 w_f16, CUDA_R_16F, N, a_f16, CUDA_R_16F, K, &beta,
                                 c_f16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                }
                k_kq_f16_to_bf16<<<(int)(((int64_t)M * N + 1023) / 1024), 256, 0, stream>>>(c_f16, C, (int64_t)M * N);
            }
            return;
        }
        if (deq_scratch != nullptr && scratch_elems > 0) {
            const size_t qs_bytes = nc_q8p_qs_bytes(N, K);
            const int8_t* qs_col = reinterpret_cast<const int8_t*>(W.raw);
            const uint16_t* d_col = reinterpret_cast<const uint16_t*>(W.raw + qs_bytes);
            const bool use_hgemm = !has_bf16_tc && nc_hgemm_sm60_enabled(dev);
            float alpha = 1.0f, beta = 0.0f;
            cublasSetStream(handle, stream);
            if (has_bf16_tc) {
                const int max_nt = std::min(std::min(N, 4096), (int)(scratch_elems / (size_t)K));
                const int n_tile = choose_balanced_row_tile(N, max_nt, 32);
                if (n_tile >= 32) {
                    for (int r0 = 0; r0 < N; r0 += n_tile) {
                        const int nt = (N - r0 < n_tile) ? (N - r0) : n_tile;
                        k_dequant_q8p_col_tile<__nv_bfloat16><<<dim3(((nt >> 2) + 255) / 256, K), 256, 0, stream>>>(
                            qs_col, d_col, deq_scratch, N, K, r0, nt);
                        cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, nt, M, K, &alpha,
                                     deq_scratch, CUDA_R_16BF, nt, A, CUDA_R_16BF, K, &beta,
                                     C + r0, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    }
                    return;
                }
            } else {
                int target_nt = std::min(N, 1024);
                while (target_nt > 32 &&
                       (size_t)target_nt * (size_t)K + 64u * ((size_t)K + (size_t)target_nt) > scratch_elems) {
                    target_nt >>= 1;
                }
                if (target_nt < 32) target_nt = std::min(N, 32);
                const size_t min_w_elems = (size_t)target_nt * (size_t)K;
                const int max_mt = (scratch_elems > min_w_elems)
                    ? (int)((scratch_elems - min_w_elems) / ((size_t)K + (size_t)target_nt))
                    : 0;
                const int num_m = (max_mt > 0) ? ((M + max_mt - 1) / max_mt) : 0;
                const int m_tile = (num_m > 0) ? std::min(M, (M + num_m - 1) / num_m) : 0;
                if (m_tile > 0) {
                    for (int m0 = 0; m0 < M; m0 += m_tile) {
                        const int mt = (M - m0 < m_tile) ? (M - m0) : m_tile;
                        const size_t a_elems = (size_t)mt * (size_t)K;
                        const int max_nt = std::min(std::min(N, 4096),
                            (int)((scratch_elems - a_elems) / ((size_t)K + (size_t)mt)));
                        const int n_tile = choose_balanced_row_tile(N, max_nt, 32);
                        if (n_tile < 32) break;
                        __half* w_f16 = reinterpret_cast<__half*>(deq_scratch);
                        __half* a_f16 = w_f16 + (int64_t)n_tile * K;
                        __half* c_f16 = a_f16 + (int64_t)mt * K;
                        k_kq_bf16_to_f16<<<(int)(((int64_t)mt * K + 1023) / 1024), 256, 0, stream>>>(
                            A + (int64_t)m0 * K, a_f16, (int64_t)mt * K);
                        for (int r0 = 0; r0 < N; r0 += n_tile) {
                            const int nt = (N - r0 < n_tile) ? (N - r0) : n_tile;
                            const int blk = (nt >= 1024) ? 256 : 128;
                            k_dequant_q8p_col_tile32<__half><<<dim3(((nt >> 2) + blk - 1) / blk, (K + 31) >> 5), blk, 0, stream>>>(
                                qs_col, d_col, w_f16, N, K, r0, nt);
                            if (use_hgemm) {
                                nc_sm60_hgemm_ex(handle, CUBLAS_OP_N, CUBLAS_OP_N, nt, mt, K,
                                                 w_f16, nt, a_f16, K, c_f16, nt);
                            } else {
                                cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, nt, mt, K, &alpha,
                                             w_f16, CUDA_R_16F, nt, a_f16, CUDA_R_16F, K, &beta,
                                             c_f16, CUDA_R_16F, nt, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                            }
                            launch_kq_f16_to_bf16_strided(c_f16, C + (int64_t)m0 * N + r0, mt, nt, N, stream);
                        }
                    }
                    return;
                }
            }
        }
    }
    if (W.qtype == NcQuantType::Q8_P && M <= 16 && (K & 31) == 0) {
        for (int m = 0; m < M; m += 8) {
            int mc = (M - m < 8) ? (M - m) : 8;
            launch_q8p_gemv<__nv_bfloat16>(A + (size_t)m * K, W.raw, C + (size_t)m * N, mc, N, K, stream);
        }
        return;
    }
    if (W.qtype == NcQuantType::Q4_P && M <= 16 && (K & 31) == 0) {
        for (int m = 0; m < M; m += 8) {
            int mc = (M - m < 8) ? (M - m) : 8;
            launch_q4p_gemv<__nv_bfloat16>(A + (size_t)m * K, W.raw, C + (size_t)m * N, mc, N, K, stream);
        }
        return;
    }
    static const bool pf_short_gemm = [] {
        const char* v = std::getenv("STRATA_NC_PF_SHORT_GEMM");
        return v ? (std::atoi(v) != 0) : true;
    }();
    if (pf_short_gemm && M >= 17 && M <= 64 && N >= 1024 && (K & 31) == 0 &&
        (W.qtype == NcQuantType::Q8_P || W.qtype == NcQuantType::Q4_P)) {
        int dev_sg = 0;
        cudaGetDevice(&dev_sg);
        if (!nc_device_has_bf16_tc(dev_sg) && nc_hgemm_sm60_enabled(dev_sg)) {
            const bool ok = (W.qtype == NcQuantType::Q8_P)
                ? nc_q8p_gemm_short_sm60(A, W.raw, C, M, N, K, stream)
                : nc_q4p_gemm_short_sm60(A, W.raw, C, M, N, K, stream);
            if (ok) return;
        }
    }
    if (W.qtype == NcQuantType::Q6_P && M <= 16 && (K & 31) == 0) {
        for (int m = 0; m < M; m += 8) {
            int mc = (M - m < 8) ? (M - m) : 8;
            launch_q6p_gemv<__nv_bfloat16>(A + (size_t)m * K, W.raw, C + (size_t)m * N, mc, N, K, stream);
        }
        return;
    }

    if (M <= 6) {
        if (W.qtype == NcQuantType::Q8_0 && (K & 31) == 0 && nc_q8_w8a16_sm60_enabled()) {
            launch_q8_0_gemv_w8a16<__nv_bfloat16>(A, W.raw, C, M, N, K, stream);
            return;
        }
        const uint8_t* img = A_act_img;
        if (img == nullptr) {
            nc_quant_bf16_to_act_img(A, act_scratch, M, K, stream);
            img = act_scratch;
        }
        switch (W.qtype) {
            case NcQuantType::Q4_K: launch_kquant_gemv_t<NcQuantType::Q4_K, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q6_K: launch_kquant_gemv_t<NcQuantType::Q6_K, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_K: launch_kquant_gemv_t<NcQuantType::Q5_K, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q3_K: launch_kquant_gemv_t<NcQuantType::Q3_K, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q8_0: launch_kquant_gemv_t<NcQuantType::Q8_0, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ2_XXS: launch_kquant_gemv_t<NcQuantType::IQ2_XXS, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ2_XS:  launch_kquant_gemv_t<NcQuantType::IQ2_XS, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ3_XXS: launch_kquant_gemv_t<NcQuantType::IQ3_XXS, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q2_K:    launch_kquant_gemv_t<NcQuantType::Q2_K, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ2_S:   launch_kquant_gemv_t<NcQuantType::IQ2_S, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ3_S:   launch_kquant_gemv_t<NcQuantType::IQ3_S, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ4_NL:  launch_kquant_gemv_t<NcQuantType::IQ4_NL, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ4_XS:  launch_kquant_gemv_t<NcQuantType::IQ4_XS, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ1_S:   launch_kquant_gemv_t<NcQuantType::IQ1_S, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ1_M:   launch_kquant_gemv_t<NcQuantType::IQ1_M, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q4_0:    launch_kquant_gemv_t<NcQuantType::Q4_0, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q4_1:    launch_kquant_gemv_t<NcQuantType::Q4_1, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_0:    launch_kquant_gemv_t<NcQuantType::Q5_0, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_1:    launch_kquant_gemv_t<NcQuantType::Q5_1, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            default: break;
        }
        return;
    }

    int dev = 0;
    cudaGetDevice(&dev);
    const bool has_bf16_tc = nc_device_has_bf16_tc(dev);
    const size_t need = has_bf16_tc
        ? (size_t)N * (size_t)K
        : ((size_t)N * (size_t)K + (size_t)M * ((size_t)K + (size_t)N));
    if (deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        if (deq_scratch != nullptr && scratch_elems > 0) {
            const bool use_hgemm = !has_bf16_tc && nc_hgemm_sm60_enabled(dev);
            float alpha = 1.0f, beta = 0.0f;
            cublasSetStream(handle, stream);
            if (has_bf16_tc) {
                const int max_nt = std::min(std::min(N, 4096), (int)(scratch_elems / (size_t)K));
                const int n_tile = choose_balanced_row_tile(N, max_nt, 32);
                if (n_tile >= 32) {
                    bool ok = true;
                    for (int r0 = 0; r0 < N && ok; r0 += n_tile) {
                        const int nt = (N - r0 < n_tile) ? (N - r0) : n_tile;
                        ok = launch_dequant_row_tile_t<__nv_bfloat16>(W.qtype, W.raw, deq_scratch, N, K, r0, nt, stream);
                        if (!ok) break;
                        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, nt, M, K, &alpha,
                                     deq_scratch, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta,
                                     C + r0, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    }
                    if (ok) return;
                }
            } else {
                static const int row_cap_env = [] {
                    const char* v = std::getenv("STRATA_NC_KQ_ROW_MAX_NT");
                    int x = (v && *v) ? std::atoi(v) : 4864;
                    return (x >= 1024 && x <= 8192) ? x : 4096;
                }();
                static const int row_align_env = [] {
                    const char* v = std::getenv("STRATA_NC_KQ_ROW_ALIGN");
                    int x = (v && *v) ? std::atoi(v) : 128;
                    return (x >= 128) ? 128 : 32;
                }();
                const int floor_nt = std::min(N, row_align_env);
                int target_nt = std::min(N, 1024);
                while (target_nt > floor_nt &&
                       (size_t)target_nt * (size_t)K + 64u * ((size_t)K + (size_t)target_nt) > scratch_elems) {
                    target_nt = std::max(floor_nt, target_nt >> 1);
                }
                const size_t min_w_elems = (size_t)target_nt * (size_t)K;
                const int max_mt = (scratch_elems > min_w_elems)
                    ? (int)((scratch_elems - min_w_elems) / ((size_t)K + (size_t)target_nt))
                    : 0;
                const int num_m = (max_mt > 0) ? ((M + max_mt - 1) / max_mt) : 0;
                const int m_tile = (num_m > 0) ? std::min(M, (M + num_m - 1) / num_m) : 0;
                if (m_tile > 0) {
                    bool ok = true;
                    for (int m0 = 0; m0 < M && ok; m0 += m_tile) {
                        const int mt = (M - m0 < m_tile) ? (M - m0) : m_tile;
                        const size_t a_elems = (size_t)mt * (size_t)K;
                        const int max_nt = std::min(std::min(N, row_cap_env),
                            (int)((scratch_elems - a_elems) / ((size_t)K + (size_t)mt)));
                        const int n_tile = choose_balanced_row_tile(N, max_nt, row_align_env);
                        if (n_tile < 32) { ok = false; break; }
                        __half* w_f16 = reinterpret_cast<__half*>(deq_scratch);
                        __half* a_f16 = w_f16 + (int64_t)n_tile * K;
                        __half* c_f16 = a_f16 + (int64_t)mt * K;
                        k_kq_bf16_to_f16<<<(int)(((int64_t)mt * K + 1023) / 1024), 256, 0, stream>>>(
                            A + (int64_t)m0 * K, a_f16, (int64_t)mt * K);
                        for (int r0 = 0; r0 < N; r0 += n_tile) {
                            const int nt = (N - r0 < n_tile) ? (N - r0) : n_tile;
                            ok = launch_dequant_row_tile_t<__half>(W.qtype, W.raw, w_f16, N, K, r0, nt, stream);
                            if (!ok) break;
                            if (use_hgemm) {
                                nc_sm60_hgemm_ex(handle, CUBLAS_OP_T, CUBLAS_OP_N, nt, mt, K,
                                                 w_f16, K, a_f16, K, c_f16, nt);
                            } else {
                                cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, nt, mt, K, &alpha,
                                             w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                                             c_f16, CUDA_R_16F, nt, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                            }
                            launch_kq_f16_to_bf16_strided(c_f16, C + (int64_t)m0 * N + r0, mt, nt, N, stream);
                        }
                    }
                    if (ok) return;
                }
            }
        }
        std::fprintf(stderr, "[nc] ERROR: nc_kquant_linear scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)deq_scratch);
        return;
    }
    float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, stream);
    if (has_bf16_tc) {
        nc_dequant_to_bf16(W.qtype, W.raw, deq_scratch, (int64_t)N * K, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     deq_scratch, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta,
                     C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(deq_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        __half* c_f16 = a_f16 + (int64_t)M * K;
        nc_dequant_to_f16(W.qtype, W.raw, w_f16, (int64_t)N * K, stream);
        k_kq_bf16_to_f16<<<(int)(((int64_t)M * K + 1023) / 1024), 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        if (nc_hgemm_sm60_enabled(dev)) {
            nc_sm60_hgemm_ex(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                             w_f16, K, a_f16, K, c_f16, N);
        } else {
            cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                         w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                         c_f16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        k_kq_f16_to_bf16<<<(int)(((int64_t)M * N + 1023) / 1024), 256, 0, stream>>>(c_f16, C, (int64_t)M * N);
    }
}

void nc_kquant_linear_f32(cublasHandle_t handle,
                          const __nv_bfloat16* A, const uint8_t* A_act_img,
                          const NcLinearWeight& W, float* C, int M,
                          __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                          cudaStream_t stream, size_t scratch_elems) {
    const int N = W.N, K = W.K;
    if (W.is_q44 && W.qtype == NcQuantType::Q8_P) {
        nc_q44_linear_f32_impl(A, W, C, M, stream);
        return;
    }
    if (W.qtype == NcQuantType::F16) {
        const size_t need_f16 = (size_t)M * (size_t)K;
        if (M <= 8 || deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need_f16)) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                launch_f16_gemv_vec<float>(
                    A + (int64_t)m * K, reinterpret_cast<const __half*>(W.raw), C + (int64_t)m * N, mc, N, K, stream);
            }
            return;
        }
        __half* a_f16 = reinterpret_cast<__half*>(deq_scratch);
        k_kq_bf16_to_f16<<<(int)(((int64_t)M * K + 1023) / 1024), 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        int dev = 0;
        cudaGetDevice(&dev);
        if (nc_hgemm_sm60_enabled(dev) && N <= 16384 && (N & 7) == 0 && (((uintptr_t)C) & 15u) == 0) {
            const __half ha1 = __float2half(1.0f), hb0 = __float2half(0.0f);
            cublasHgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &ha1,
                        reinterpret_cast<const __half*>(W.raw), K, a_f16, K, &hb0,
                        reinterpret_cast<__half*>(C), 2 * N);
            const unsigned blk = (N <= 2048) ? 256u : 512u;
            k_widen_f16_inplace_sm60<<<(unsigned)M, blk, 0, stream>>>(C, N, N);
        } else {
            cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                         W.raw, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                         C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        return;
    }
    if (W.qtype == NcQuantType::F32) {
        const size_t need_f32 = (size_t)2 * (size_t)M * (size_t)K;
        if (M <= 8 || deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need_f32)) {
            for (int m = 0; m < M; m += 8) {
                int mc = (M - m < 8) ? (M - m) : 8;
                launch_f32_gemv_vec<float>(
                    A + (int64_t)m * K, reinterpret_cast<const float*>(W.raw), C + (int64_t)m * N, mc, N, K, stream);
            }
            return;
        }
        float* a_f32 = reinterpret_cast<float*>(deq_scratch);
        k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     W.raw, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        return;
    }
    if (W.qtype == NcQuantType::Q8_P && W.is_col && M <= 6 && (N & 511) == 0 && (K & 255) == 0) {
        launch_q8p_col_sparse<float>(A, W.raw, C, M, N, K, stream);
        return;
    }
    if (W.qtype == NcQuantType::Q8_P && M <= 16 && (K & 31) == 0) {
        for (int m = 0; m < M; m += 8) {
            int mc = (M - m < 8) ? (M - m) : 8;
            launch_q8p_gemv<float>(A + (size_t)m * K, W.raw, C + (size_t)m * N, mc, N, K, stream);
        }
        return;
    }
    if (W.qtype == NcQuantType::Q4_P && M <= 16 && (K & 31) == 0) {
        for (int m = 0; m < M; m += 8) {
            int mc = (M - m < 8) ? (M - m) : 8;
            launch_q4p_gemv<float>(A + (size_t)m * K, W.raw, C + (size_t)m * N, mc, N, K, stream);
        }
        return;
    }
    if (W.qtype == NcQuantType::Q6_P && M <= 16 && (K & 31) == 0) {
        for (int m = 0; m < M; m += 8) {
            int mc = (M - m < 8) ? (M - m) : 8;
            launch_q6p_gemv<float>(A + (size_t)m * K, W.raw, C + (size_t)m * N, mc, N, K, stream);
        }
        return;
    }

    if (M <= 6) {
        if (W.qtype == NcQuantType::Q8_0 && (K & 31) == 0 && nc_q8_w8a16_sm60_enabled()) {
            launch_q8_0_gemv_w8a16<float>(A, W.raw, C, M, N, K, stream);
            return;
        }
        const uint8_t* img = A_act_img;
        if (img == nullptr) {
            nc_quant_bf16_to_act_img(A, act_scratch, M, K, stream);
            img = act_scratch;
        }
        switch (W.qtype) {
            case NcQuantType::Q4_K: launch_kquant_gemv_t<NcQuantType::Q4_K, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q6_K: launch_kquant_gemv_t<NcQuantType::Q6_K, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_K: launch_kquant_gemv_t<NcQuantType::Q5_K, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q3_K: launch_kquant_gemv_t<NcQuantType::Q3_K, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q8_0: launch_kquant_gemv_t<NcQuantType::Q8_0, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ2_XXS: launch_kquant_gemv_t<NcQuantType::IQ2_XXS, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ2_XS:  launch_kquant_gemv_t<NcQuantType::IQ2_XS, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ3_XXS: launch_kquant_gemv_t<NcQuantType::IQ3_XXS, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q2_K:    launch_kquant_gemv_t<NcQuantType::Q2_K, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ2_S:   launch_kquant_gemv_t<NcQuantType::IQ2_S, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ3_S:   launch_kquant_gemv_t<NcQuantType::IQ3_S, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ4_NL:  launch_kquant_gemv_t<NcQuantType::IQ4_NL, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ4_XS:  launch_kquant_gemv_t<NcQuantType::IQ4_XS, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ1_S:   launch_kquant_gemv_t<NcQuantType::IQ1_S, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ1_M:   launch_kquant_gemv_t<NcQuantType::IQ1_M, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q4_0:    launch_kquant_gemv_t<NcQuantType::Q4_0, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q4_1:    launch_kquant_gemv_t<NcQuantType::Q4_1, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_0:    launch_kquant_gemv_t<NcQuantType::Q5_0, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_1:    launch_kquant_gemv_t<NcQuantType::Q5_1, float>(W.raw, img, C, M, N, K, stream); break;
            default: break;
        }
        return;
    }

    int dev = 0;
    cudaGetDevice(&dev);
    const bool has_bf16_tc = nc_device_has_bf16_tc(dev);
    const size_t need = has_bf16_tc
        ? (size_t)N * (size_t)K
        : ((size_t)N * (size_t)K + (size_t)M * (size_t)K);
    if (deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        if (deq_scratch != nullptr && scratch_elems > 0) {
            const bool use_hgemm = !has_bf16_tc && nc_hgemm_sm60_enabled(dev);
            const __half ha1 = __float2half(1.0f), hb0 = __float2half(0.0f);
            float alpha = 1.0f, beta = 0.0f;
            cublasSetStream(handle, stream);
            if (has_bf16_tc) {
                const int max_nt = std::min(std::min(N, 4096), (int)(scratch_elems / (size_t)K));
                const int n_tile = choose_balanced_row_tile(N, max_nt, 32);
                if (n_tile >= 32) {
                    bool ok = true;
                    for (int r0 = 0; r0 < N && ok; r0 += n_tile) {
                        const int nt = (N - r0 < n_tile) ? (N - r0) : n_tile;
                        ok = launch_dequant_row_tile_t<__nv_bfloat16>(W.qtype, W.raw, deq_scratch, N, K, r0, nt, stream);
                        if (!ok) break;
                        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, nt, M, K, &alpha,
                                     deq_scratch, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta,
                                     C + r0, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    }
                    if (ok) return;
                }
            } else {
                const int min_w_elems = 32 * K;
                const int max_mt = (scratch_elems > (size_t)min_w_elems)
                    ? (int)((scratch_elems - (size_t)min_w_elems) / (size_t)K)
                    : 0;
                const int m_tile = std::min(M, max_mt);
                if (m_tile > 0) {
                    bool ok = true;
                    for (int m0 = 0; m0 < M && ok; m0 += m_tile) {
                        const int mt = (M - m0 < m_tile) ? (M - m0) : m_tile;
                        const size_t a_elems = (size_t)mt * (size_t)K;
                        const int max_nt = std::min(std::min(N, 4096),
                            (int)((scratch_elems - a_elems) / (size_t)K));
                        const int n_tile = choose_balanced_row_tile(N, max_nt, 32);
                        if (n_tile < 32) { ok = false; break; }
                        __half* w_f16 = reinterpret_cast<__half*>(deq_scratch);
                        __half* a_f16 = w_f16 + (int64_t)n_tile * K;
                        k_kq_bf16_to_f16<<<(int)(((int64_t)mt * K + 1023) / 1024), 256, 0, stream>>>(
                            A + (int64_t)m0 * K, a_f16, (int64_t)mt * K);
                        for (int r0 = 0; r0 < N; r0 += n_tile) {
                            const int nt = (N - r0 < n_tile) ? (N - r0) : n_tile;
                            ok = launch_dequant_row_tile_t<__half>(W.qtype, W.raw, w_f16, N, K, r0, nt, stream);
                            if (!ok) break;
                            float* c_ptr = C + (int64_t)m0 * N + r0;
                            if (use_hgemm && nt <= 16384 && (nt & 7) == 0 && (N & 7) == 0 && (r0 & 7) == 0 &&
                                (((uintptr_t)C) & 15u) == 0) {
                                cublasHgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, nt, mt, K, &ha1,
                                            w_f16, K, a_f16, K, &hb0,
                                            reinterpret_cast<__half*>(c_ptr), 2 * N);
                                const unsigned blk = (nt <= 2048) ? 256u : 512u;
                                k_widen_f16_inplace_sm60<<<(unsigned)mt, blk, 0, stream>>>(c_ptr, nt, N);
                            } else {
                                cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, nt, mt, K, &alpha,
                                             w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                                             c_ptr, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                            }
                        }
                    }
                    if (ok) return;
                }
            }
        }
        std::fprintf(stderr, "[nc] ERROR: nc_kquant_linear_f32 scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)deq_scratch);
        return;
    }
    float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, stream);
    if (has_bf16_tc) {
        nc_dequant_to_bf16(W.qtype, W.raw, deq_scratch, (int64_t)N * K, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     deq_scratch, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(deq_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        nc_dequant_to_f16(W.qtype, W.raw, w_f16, (int64_t)N * K, stream);
        k_kq_bf16_to_f16<<<(int)(((int64_t)M * K + 1023) / 1024), 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        if (nc_hgemm_sm60_enabled(dev) && N <= 16384 && (N & 7) == 0 && (((uintptr_t)C) & 15u) == 0) {
            const __half ha1 = __float2half(1.0f), hb0 = __float2half(0.0f);
            cublasHgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &ha1,
                        w_f16, K, a_f16, K, &hb0, reinterpret_cast<__half*>(C), 2 * N);
            const unsigned blk = (N <= 2048) ? 256u : 512u;
            k_widen_f16_inplace_sm60<<<(unsigned)M, blk, 0, stream>>>(C, N, N);
        } else {
            cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                         w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                         C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
    }
}

void nc_kquant_experts_gpu_batched(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    const uint8_t* latent_act_pre) {
    if (n_tasks <= 0) return;

    const uint8_t* lat_img = latent_act_pre;
    if (!lat_img) {
        nc_quant_bf16_to_act_img(latent_in, latent_act_scratch, n_tokens, latent_dim, stream);
        lat_img = latent_act_scratch;
    }
    const size_t l_dsz = nc_act_img_dsz(latent_dim);
    const size_t l_cs  = nc_act_img_col_bytes(latent_dim);
    const size_t i_dsz = nc_act_img_dsz(inter_dim);
    const size_t i_cs  = nc_act_img_col_bytes(inter_dim);

    if ((inter_dim & 31) == 0) {
        dim3 g1((inter_dim + 31) / 32, n_tasks);
        switch (w1_qt) {
            case NcQuantType::Q4_K: k_kquant_moe_w1_batched_q8<NcQuantType::Q4_K><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q6_K: k_kquant_moe_w1_batched_q8<NcQuantType::Q6_K><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q5_K: k_kquant_moe_w1_batched_q8<NcQuantType::Q5_K><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q3_K: k_kquant_moe_w1_batched_q8<NcQuantType::Q3_K><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q8_0: k_kquant_moe_w1_batched_q8<NcQuantType::Q8_0><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::IQ2_XXS: k_kquant_moe_w1_batched_q8<NcQuantType::IQ2_XXS><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::IQ2_XS: k_kquant_moe_w1_batched_q8<NcQuantType::IQ2_XS><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::IQ3_XXS: k_kquant_moe_w1_batched_q8<NcQuantType::IQ3_XXS><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q2_K: k_kquant_moe_w1_batched_q8<NcQuantType::Q2_K><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::IQ2_S: k_kquant_moe_w1_batched_q8<NcQuantType::IQ2_S><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::IQ3_S: k_kquant_moe_w1_batched_q8<NcQuantType::IQ3_S><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::IQ4_NL: k_kquant_moe_w1_batched_q8<NcQuantType::IQ4_NL><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::IQ4_XS: k_kquant_moe_w1_batched_q8<NcQuantType::IQ4_XS><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::IQ1_S: k_kquant_moe_w1_batched_q8<NcQuantType::IQ1_S><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::IQ1_M: k_kquant_moe_w1_batched_q8<NcQuantType::IQ1_M><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q4_0: k_kquant_moe_w1_batched_q8<NcQuantType::Q4_0><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q4_1: k_kquant_moe_w1_batched_q8<NcQuantType::Q4_1><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q5_0: k_kquant_moe_w1_batched_q8<NcQuantType::Q5_0><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q5_1: k_kquant_moe_w1_batched_q8<NcQuantType::Q5_1><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            default: break;
        }
    } else {
        dim3 g1((inter_dim + 7) / 8, n_tasks);
        switch (w1_qt) {
            case NcQuantType::Q4_K: k_kquant_moe_w1_batched<NcQuantType::Q4_K, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q6_K: k_kquant_moe_w1_batched<NcQuantType::Q6_K, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q5_K: k_kquant_moe_w1_batched<NcQuantType::Q5_K, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q3_K: k_kquant_moe_w1_batched<NcQuantType::Q3_K, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q8_0: k_kquant_moe_w1_batched<NcQuantType::Q8_0, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::IQ2_XXS: k_kquant_moe_w1_batched<NcQuantType::IQ2_XXS, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::IQ2_XS: k_kquant_moe_w1_batched<NcQuantType::IQ2_XS, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::IQ3_XXS: k_kquant_moe_w1_batched<NcQuantType::IQ3_XXS, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q2_K: k_kquant_moe_w1_batched<NcQuantType::Q2_K, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::IQ2_S: k_kquant_moe_w1_batched<NcQuantType::IQ2_S, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::IQ3_S: k_kquant_moe_w1_batched<NcQuantType::IQ3_S, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::IQ4_NL: k_kquant_moe_w1_batched<NcQuantType::IQ4_NL, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::IQ4_XS: k_kquant_moe_w1_batched<NcQuantType::IQ4_XS, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::IQ1_S: k_kquant_moe_w1_batched<NcQuantType::IQ1_S, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::IQ1_M: k_kquant_moe_w1_batched<NcQuantType::IQ1_M, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q4_0: k_kquant_moe_w1_batched<NcQuantType::Q4_0, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q4_1: k_kquant_moe_w1_batched<NcQuantType::Q4_1, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q5_0: k_kquant_moe_w1_batched<NcQuantType::Q5_0, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q5_1: k_kquant_moe_w1_batched<NcQuantType::Q5_1, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            default: break;
        }
        nc_quant_bf16_to_act_img(inter_scratch, inter_act_scratch, n_tasks, inter_dim, stream);
    }

    dim3 g2((latent_dim + 7) / 8, n_tasks);
    switch (w2_qt) {
        case NcQuantType::Q4_K: k_kquant_moe_w2_batched<NcQuantType::Q4_K, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q6_K: k_kquant_moe_w2_batched<NcQuantType::Q6_K, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_K: k_kquant_moe_w2_batched<NcQuantType::Q5_K, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q3_K: k_kquant_moe_w2_batched<NcQuantType::Q3_K, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q8_0: k_kquant_moe_w2_batched<NcQuantType::Q8_0, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ2_XXS: k_kquant_moe_w2_batched<NcQuantType::IQ2_XXS, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ2_XS:  k_kquant_moe_w2_batched<NcQuantType::IQ2_XS, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ3_XXS: k_kquant_moe_w2_batched<NcQuantType::IQ3_XXS, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q2_K:    k_kquant_moe_w2_batched<NcQuantType::Q2_K, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ2_S:   k_kquant_moe_w2_batched<NcQuantType::IQ2_S, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ3_S:   k_kquant_moe_w2_batched<NcQuantType::IQ3_S, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ4_NL:  k_kquant_moe_w2_batched<NcQuantType::IQ4_NL, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ4_XS:  k_kquant_moe_w2_batched<NcQuantType::IQ4_XS, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ1_S:   k_kquant_moe_w2_batched<NcQuantType::IQ1_S, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ1_M:   k_kquant_moe_w2_batched<NcQuantType::IQ1_M, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q4_0:    k_kquant_moe_w2_batched<NcQuantType::Q4_0, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q4_1:    k_kquant_moe_w2_batched<NcQuantType::Q4_1, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_0:    k_kquant_moe_w2_batched<NcQuantType::Q5_0, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_1:    k_kquant_moe_w2_batched<NcQuantType::Q5_1, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        default: break;
    }
}

void nc_kquant_experts_gpu_grouped(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream) {
    if (n_groups <= 0 || total_tasks <= 0) return;

    nc_quant_bf16_to_act_img(latent_in, latent_act_scratch, n_tokens, latent_dim, stream);
    const size_t l_dsz = nc_act_img_dsz(latent_dim);
    const size_t l_cs  = nc_act_img_col_bytes(latent_dim);
    dim3 gg((unsigned)((l_cs / 16 + 127) / 128), (unsigned)total_tasks);
    k_gather_act_img<<<gg, 128, 0, stream>>>(latent_act_scratch, d_group_tok_ids, grouped_latent_scratch, total_tasks, l_cs);

    const size_t i_dsz = nc_act_img_dsz(inter_dim);
    const size_t i_cs  = nc_act_img_col_bytes(inter_dim);
    uint8_t* fused_i_q8 = ((inter_dim & 31) == 0) ? inter_act_scratch : nullptr;

    dim3 g1((inter_dim + 31) / 32, n_groups);
    switch (w1_qt) {
        case NcQuantType::Q4_K: k_kquant_moe_w1_grouped<NcQuantType::Q4_K><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q6_K: k_kquant_moe_w1_grouped<NcQuantType::Q6_K><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q5_K: k_kquant_moe_w1_grouped<NcQuantType::Q5_K><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q3_K: k_kquant_moe_w1_grouped<NcQuantType::Q3_K><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q8_0: k_kquant_moe_w1_grouped<NcQuantType::Q8_0><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::IQ2_XXS: k_kquant_moe_w1_grouped<NcQuantType::IQ2_XXS><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::IQ2_XS: k_kquant_moe_w1_grouped<NcQuantType::IQ2_XS><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::IQ3_XXS: k_kquant_moe_w1_grouped<NcQuantType::IQ3_XXS><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q2_K: k_kquant_moe_w1_grouped<NcQuantType::Q2_K><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::IQ2_S: k_kquant_moe_w1_grouped<NcQuantType::IQ2_S><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::IQ3_S: k_kquant_moe_w1_grouped<NcQuantType::IQ3_S><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::IQ4_NL: k_kquant_moe_w1_grouped<NcQuantType::IQ4_NL><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::IQ4_XS: k_kquant_moe_w1_grouped<NcQuantType::IQ4_XS><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::IQ1_S: k_kquant_moe_w1_grouped<NcQuantType::IQ1_S><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::IQ1_M: k_kquant_moe_w1_grouped<NcQuantType::IQ1_M><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q4_0: k_kquant_moe_w1_grouped<NcQuantType::Q4_0><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q4_1: k_kquant_moe_w1_grouped<NcQuantType::Q4_1><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q5_0: k_kquant_moe_w1_grouped<NcQuantType::Q5_0><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q5_1: k_kquant_moe_w1_grouped<NcQuantType::Q5_1><<<g1, 256, 0, stream>>>(grouped_latent_scratch, d_groups, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        default: break;
    }

    if (!fused_i_q8) {
        nc_quant_bf16_to_act_img(inter_scratch, inter_act_scratch, total_tasks, inter_dim, stream);
    }

    dim3 g2((latent_dim + 7) / 8, n_groups);
    switch (w2_qt) {
        case NcQuantType::Q4_K: k_kquant_moe_w2_grouped<NcQuantType::Q4_K><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q6_K: k_kquant_moe_w2_grouped<NcQuantType::Q6_K><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_K: k_kquant_moe_w2_grouped<NcQuantType::Q5_K><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q3_K: k_kquant_moe_w2_grouped<NcQuantType::Q3_K><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q8_0: k_kquant_moe_w2_grouped<NcQuantType::Q8_0><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ2_XXS: k_kquant_moe_w2_grouped<NcQuantType::IQ2_XXS><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ2_XS:  k_kquant_moe_w2_grouped<NcQuantType::IQ2_XS><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ3_XXS: k_kquant_moe_w2_grouped<NcQuantType::IQ3_XXS><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q2_K:    k_kquant_moe_w2_grouped<NcQuantType::Q2_K><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ2_S:   k_kquant_moe_w2_grouped<NcQuantType::IQ2_S><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ3_S:   k_kquant_moe_w2_grouped<NcQuantType::IQ3_S><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ4_NL:  k_kquant_moe_w2_grouped<NcQuantType::IQ4_NL><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ4_XS:  k_kquant_moe_w2_grouped<NcQuantType::IQ4_XS><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ1_S:   k_kquant_moe_w2_grouped<NcQuantType::IQ1_S><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ1_M:   k_kquant_moe_w2_grouped<NcQuantType::IQ1_M><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q4_0:    k_kquant_moe_w2_grouped<NcQuantType::Q4_0><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q4_1:    k_kquant_moe_w2_grouped<NcQuantType::Q4_1><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_0:    k_kquant_moe_w2_grouped<NcQuantType::Q5_0><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_1:    k_kquant_moe_w2_grouped<NcQuantType::Q5_1><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        default: break;
    }
}


// ============================================================================
// R5 Phase 1: Fused Q8_P Top-3 + Exact Softmax Probs LM-Head (MC=1..3, ONE HBM2 pass!)
// ============================================================================
__device__ __forceinline__ bool d_cand_better(float av, int32_t ai, float bv, int32_t bi) {
    return (av > bv) || (av == bv && ai < bi);
}

__device__ __forceinline__ void d_insert_top3(
    float v, int32_t idx,
    float& v0, int32_t& i0, float& v1, int32_t& i1, float& v2, int32_t& i2) {
    if (d_cand_better(v, idx, v0, i0)) {
        v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = idx;
    } else if (d_cand_better(v, idx, v1, i1)) {
        v2 = v1; i2 = i1; v1 = v; i1 = idx;
    } else if (d_cand_better(v, idx, v2, i2)) {
        v2 = v; i2 = idx;
    }
}

template <int MC, int R, int WPB, bool INDEXED>
__global__ void __launch_bounds__(WPB * 32)
k_q8p_pers_lmhead_top3_p1(const __nv_bfloat16* __restrict__ A, const int8_t* __restrict__ qs_base,
                          const uint16_t* __restrict__ d_base, const int32_t* __restrict__ row_ids,
                          int N_sub, int K, float inv_temp,
                          float* __restrict__ blk_val, int32_t* __restrict__ blk_id,
                          float* __restrict__ blk_l) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    extern __shared__ uint4 smem_u4[];
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int nb = K >> 5, K8 = K >> 3;
    const int bl = lane >> 1, half = lane & 1;
    const int n_sub = nb >> 4;
    const float sc = 1.0f / 128.0f;
    for (int i = tid; i < K8; i += WPB * 32) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            uint4 bv = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + i);
            smem_u4[m * K8 + i] = kq_bf16x8_to_f16x8_scaled(bv, sc);
        }
    }
    // Stash per-warp top-3 + sum_e in SMEM tail (only lane 0 touches it -> 0 spills, REG:38!)
    float*   s_v = reinterpret_cast<float*>(smem_u4 + MC * K8);
    int32_t* s_i = reinterpret_cast<int32_t*>(s_v + 3 * WPB * MC);
    float*   s_l = reinterpret_cast<float*>(s_i + 3 * WPB * MC);
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            const int base = (m * WPB + warp_id) * 3;
            s_v[base + 0] = -FLT_MAX; s_i[base + 0] = 0x7FFFFFFF;
            s_v[base + 1] = -FLT_MAX; s_i[base + 1] = 0x7FFFFFFF;
            s_v[base + 2] = -FLT_MAX; s_i[base + 2] = 0x7FFFFFFF;
            s_l[m * WPB + warp_id] = 0.0f;
        }
    }
    __syncthreads();
    const __half2 bias = __float2half2_rn(1152.0f);
    const int step = gridDim.x * WPB * R;
    for (int idx0 = (blockIdx.x * WPB + warp_id) * R; idx0 < N_sub; idx0 += step) {
        const int8_t* qs_p[R]; const uint16_t* d_p[R]; int valid[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int idx = idx0 + r;
            const int row = INDEXED ? ((idx < N_sub) ? __ldg(row_ids + idx) : -1) : ((idx < N_sub) ? idx : -1);
            valid[r] = (row >= 0);
            qs_p[r] = (row >= 0) ? (qs_base + (size_t)row * K + (bl << 5) + (half << 4)) : nullptr;
            d_p[r]  = (row >= 0) ? (d_base  + (size_t)row * nb + bl) : nullptr;
        }
        float acc[R][MC];
        #pragma unroll
        for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
        #pragma unroll 1
        for (int sub = 0; sub < n_sub; ++sub) {
            const int bs = sub * 16;
            uint4 qv[R]; float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (valid[r]) {
                    qv[r] = __ldg(reinterpret_cast<const uint4*>(qs_p[r] + (bs << 5)));
                    dw[r] = 128.0f * __half2float(__ushort_as_half(__ldg(d_p[r] + bs)));
                }
            }
            const int aoff = (sub << 6) + (lane << 1);
            __half2 s2[R][MC];
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) s2[r][m] = __float2half2_rn(0.0f);
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                __half2 a[MC][4];
                #pragma unroll
                for (int m = 0; m < MC; ++m) *reinterpret_cast<uint4*>(&a[m][0]) = smem_u4[m * K8 + aoff + part];
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) if (valid[r]) {
                        const uint32_t ux = (&qv[r].x)[part * 2 + u] ^ 0x80808080u;
                        const uint32_t h01_u = __byte_perm(ux, 0x64006400u, 0x5150u);
                        const uint32_t h23_u = __byte_perm(ux, 0x64006400u, 0x5352u);
                        const __half2 w01 = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias);
                        const __half2 w23 = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias);
                        #pragma unroll
                        for (int m = 0; m < MC; ++m) {
                            s2[r][m] = __hfma2(a[m][u * 2 + 0], w01, s2[r][m]);
                            s2[r][m] = __hfma2(a[m][u * 2 + 1], w23, s2[r][m]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) if (valid[r]) for (int m = 0; m < MC; ++m) {
                float2 sf = __half22float2(s2[r][m]);
                acc[r][m] = fmaf(sf.x + sf.y, dw[r], acc[r][m]);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int idx = idx0 + r;
            if (valid[r]) {
                #pragma unroll
                for (int m = 0; m < MC; ++m) {
                    const float s = kq_warp_sum(acc[r][m]) * inv_temp;
                    if (lane == 0) {
                        const int base = (m * WPB + warp_id) * 3;
                        float mv0 = s_v[base + 0], mv1 = s_v[base + 1], mv2 = s_v[base + 2];
                        int32_t mi0 = s_i[base + 0], mi1 = s_i[base + 1], mi2 = s_i[base + 2];
                        float ml = s_l[m * WPB + warp_id];
                        if (s > mv0) {
                            ml = (mv0 == -FLT_MAX) ? 1.0f : fmaf(ml, __expf(mv0 - s), 1.0f);
                        } else {
                            ml += __expf(s - mv0);
                        }
                        d_insert_top3(s, idx, mv0, mi0, mv1, mi1, mv2, mi2);
                        s_v[base + 0] = mv0; s_i[base + 0] = mi0;
                        s_v[base + 1] = mv1; s_i[base + 1] = mi1;
                        s_v[base + 2] = mv2; s_i[base + 2] = mi2;
                        s_l[m * WPB + warp_id] = ml;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (warp_id == 0 && lane == 0) {
        #pragma unroll 1
        for (int m = 0; m < MC; ++m) {
            float mv0 = -FLT_MAX, mv1 = -FLT_MAX, mv2 = -FLT_MAX, ml = 0.0f;
            int32_t mi0 = 0x7FFFFFFF, mi1 = 0x7FFFFFFF, mi2 = 0x7FFFFFFF;
            for (int w = 0; w < WPB; ++w) {
                const int base = (m * WPB + w) * 3;
                const float wv0 = s_v[base + 0], wl = s_l[m * WPB + w];
                const float nm = fmaxf(mv0, wv0);
                if (nm != -FLT_MAX) {
                    const float a = (mv0 == -FLT_MAX) ? 0.0f : __expf(mv0 - nm);
                    const float b = (wv0 == -FLT_MAX) ? 0.0f : __expf(wv0 - nm);
                    ml = fmaf(ml, a, wl * b);
                }
                d_insert_top3(s_v[base + 0], s_i[base + 0], mv0, mi0, mv1, mi1, mv2, mi2);
                d_insert_top3(s_v[base + 1], s_i[base + 1], mv0, mi0, mv1, mi1, mv2, mi2);
                d_insert_top3(s_v[base + 2], s_i[base + 2], mv0, mi0, mv1, mi1, mv2, mi2);
            }
            const int o = (m * gridDim.x + blockIdx.x) * 3;
            blk_val[o + 0] = mv0; blk_id[o + 0] = mi0;
            blk_val[o + 1] = mv1; blk_id[o + 1] = mi1;
            blk_val[o + 2] = mv2; blk_id[o + 2] = mi2;
            blk_l[m * gridDim.x + blockIdx.x] = ml;
        }
    }
#endif
}

__global__ void __launch_bounds__(256)
k_q8p_pers_lmhead_top3_p2(const float* __restrict__ bv, const int32_t* __restrict__ bi,
                          const float* __restrict__ bl, int n,
                          int32_t* __restrict__ out_ids, float* __restrict__ out_probs,
                          float* __restrict__ out_vals) {
    // 256 threads load, tree-reduce to 8 slots, then tid==0 finishes 8-element merge!
    const int m = blockIdx.x, tid = threadIdx.x;
    float v0 = -FLT_MAX, v1 = -FLT_MAX, v2 = -FLT_MAX, l = 0.0f;
    int32_t i0 = 0x7FFFFFFF, i1 = 0x7FFFFFFF, i2 = 0x7FFFFFFF;
    for (int i = tid; i < n; i += 256) {
        const int o = (m * n + i) * 3;
        const float tv0 = bv[o + 0], tl = bl[m * n + i];
        const float nm = fmaxf(v0, tv0);
        if (nm != -FLT_MAX) {
            const float wl = (v0 == -FLT_MAX) ? 0.0f : __expf(v0 - nm);
            const float wr = (tv0 == -FLT_MAX) ? 0.0f : __expf(tv0 - nm);
            l = fmaf(l, wl, tl * wr);
        }
        d_insert_top3(tv0,       bi[o + 0], v0, i0, v1, i1, v2, i2);
        d_insert_top3(bv[o + 1], bi[o + 1], v0, i0, v1, i1, v2, i2);
        d_insert_top3(bv[o + 2], bi[o + 2], v0, i0, v1, i1, v2, i2);
    }
    __shared__ float sv[256 * 3], sl[256];
    __shared__ int32_t si[256 * 3];
    sv[tid * 3 + 0] = v0; si[tid * 3 + 0] = i0;
    sv[tid * 3 + 1] = v1; si[tid * 3 + 1] = i1;
    sv[tid * 3 + 2] = v2; si[tid * 3 + 2] = i2;
    sl[tid] = l;
    __syncthreads();
    for (int step = 128; step >= 1; step >>= 1) {
        if (tid < step) {
            const int o = (tid + step) * 3;
            const float tv0 = sv[o + 0], tl = sl[tid + step];
            const float nm = fmaxf(v0, tv0);
            if (nm != -FLT_MAX) {
                const float wl = (v0 == -FLT_MAX) ? 0.0f : __expf(v0 - nm);
                const float wr = (tv0 == -FLT_MAX) ? 0.0f : __expf(tv0 - nm);
                l = fmaf(l, wl, tl * wr);
            }
            d_insert_top3(tv0,       si[o + 0], v0, i0, v1, i1, v2, i2);
            d_insert_top3(sv[o + 1], si[o + 1], v0, i0, v1, i1, v2, i2);
            d_insert_top3(sv[o + 2], si[o + 2], v0, i0, v1, i1, v2, i2);
            sv[tid * 3 + 0] = v0; si[tid * 3 + 0] = i0;
            sv[tid * 3 + 1] = v1; si[tid * 3 + 1] = i1;
            sv[tid * 3 + 2] = v2; si[tid * 3 + 2] = i2;
            sl[tid] = l;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const int o = m * 3;
        out_ids[o + 0] = i0; out_probs[o + 0] = (v0 == -FLT_MAX) ? 0.0f : inv_l;
        out_ids[o + 1] = i1; out_probs[o + 1] = (v1 == -FLT_MAX) ? 0.0f : (__expf(v1 - v0) * inv_l);
        out_ids[o + 2] = i2; out_probs[o + 2] = (v2 == -FLT_MAX) ? 0.0f : (__expf(v2 - v0) * inv_l);
        if (out_vals != nullptr) {
            out_vals[o + 0] = v0; out_vals[o + 1] = v1; out_vals[o + 2] = v2;
        }
    }
}

bool nc_q8p_lmhead_top3_f32(
    const __nv_bfloat16* A, const NcLinearWeight& W,
    const int32_t* d_row_ids, int N_sub, int M,
    float* scratch_logits, int32_t* d_out_ids, float* d_out_probs,
    float* d_out_vals, cudaStream_t stream, float inv_temp) {
    if (!nc_lmhead_argmax_enabled() || !nc_q8p_pers_enabled()) return false;
    if (W.qtype != NcQuantType::Q8_P || W.is_q44 || M < 1 || M > 3 || N_sub <= 0 || (W.K % 512 != 0)) return false;
    if (!scratch_logits || !d_out_ids || !d_out_probs) return false;
    int dev = 0; cudaGetDevice(&dev);
    const size_t sm = (size_t)M * (size_t)W.K * 2u + (size_t)M * 256u;
    if (!nc_is_sm60_cached(dev) || sm > 24576u) return false;
    const int smc = nc_sm_count_cached(dev);
    const int blks_sm = (int)(65536u / sm);
    const int cap = smc * ((blks_sm < 6) ? blks_sm : 6);
    const int need = (N_sub + 15) / 16;
    const int pg = (need < cap) ? need : cap;
    if (pg <= 0 || pg > 384) return false;
    const int8_t* qs_base = reinterpret_cast<const int8_t*>(W.raw);
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(W.raw + nc_q8p_qs_bytes(W.N, W.K));
    float*   blk_val = scratch_logits;
    int32_t* blk_id  = reinterpret_cast<int32_t*>(scratch_logits + 9 * 384);
    float*   blk_l   = scratch_logits + 18 * 384;
    const bool idx = (d_row_ids != nullptr);
    const float it = (inv_temp > 0.0f && std::isfinite(inv_temp)) ? inv_temp : 1.0f;
    auto go = [&]<int MC>() {
        if (idx) k_q8p_pers_lmhead_top3_p1<MC, 2, 8, true ><<<pg, 256, sm, stream>>>(A, qs_base, d_base, d_row_ids, N_sub, W.K, it, blk_val, blk_id, blk_l);
        else     k_q8p_pers_lmhead_top3_p1<MC, 2, 8, false><<<pg, 256, sm, stream>>>(A, qs_base, d_base, nullptr,   N_sub, W.K, it, blk_val, blk_id, blk_l);
    };
    switch (M) {
        case 1: go.template operator()<1>(); break;
        case 2: go.template operator()<2>(); break;
        case 3: go.template operator()<3>(); break;
        default: return false;
    }
    k_q8p_pers_lmhead_top3_p2<<<M, 256, 0, stream>>>(blk_val, blk_id, blk_l, pg, d_out_ids, d_out_probs, d_out_vals);
    return true;
}


template <int MC, int R, int WPB>
__global__ void __launch_bounds__(WPB * 32)
k_q4p_pers_lmhead_top3_p1(const __nv_bfloat16* __restrict__ A, const uint8_t* __restrict__ qs_base,
                          const uint16_t* __restrict__ d_base, int N_base, int K, int out_stride, float inv_temp,
                          float* __restrict__ blk_val, int32_t* __restrict__ blk_id,
                          float* __restrict__ blk_l) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    extern __shared__ uint4 smem_u4[];
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int nb = K >> 5, half_K = K >> 1, K8 = K >> 3;
    const int bl = lane >> 1, half = lane & 1;
    const int n_sub = nb >> 4;
    const float sc = 1.0f / 16.0f;
    for (int i = tid; i < K8; i += WPB * 32) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            uint4 bv = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + i);
            smem_u4[m * K8 + i] = kq_bf16x8_to_f16x8_scaled(bv, sc);
        }
    }
    float*   s_v = reinterpret_cast<float*>(smem_u4 + MC * K8);
    int32_t* s_i = reinterpret_cast<int32_t*>(s_v + 3 * WPB * MC);
    float*   s_l = reinterpret_cast<float*>(s_i + 3 * WPB * MC);
    float r_v0 = -FLT_MAX, r_v1 = -FLT_MAX, r_v2 = -FLT_MAX, r_l = 0.0f;
    int32_t r_i0 = 0x7FFFFFFF, r_i1 = 0x7FFFFFFF, r_i2 = 0x7FFFFFFF;
    if constexpr (MC > 1) {
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const int base = (m * WPB + warp_id) * 3;
                s_v[base + 0] = -FLT_MAX; s_i[base + 0] = 0x7FFFFFFF;
                s_v[base + 1] = -FLT_MAX; s_i[base + 1] = 0x7FFFFFFF;
                s_v[base + 2] = -FLT_MAX; s_i[base + 2] = 0x7FFFFFFF;
                s_l[m * WPB + warp_id] = 0.0f;
            }
        }
    }
    __syncthreads();
    const __half2 bias = __float2half2_rn(1032.0f);
    const int step = gridDim.x * WPB * R;
    for (int idx0 = (blockIdx.x * WPB + warp_id) * R; idx0 < N_base; idx0 += step) {
        const uint8_t* qs_p[R]; const uint16_t* d_p[R]; int valid[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = idx0 + r;
            valid[r] = (row < N_base);
            qs_p[r] = valid[r] ? (qs_base + (size_t)row * half_K + (bl << 4) + (half << 3)) : nullptr;
            d_p[r]  = valid[r] ? (d_base  + (size_t)row * nb + bl) : nullptr;
        }
        float acc[R][MC];
        #pragma unroll
        for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
        #pragma unroll 1
        for (int sub = 0; sub < n_sub; ++sub) {
            const int bs = sub * 16;
            uint2 qv[R]; float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (valid[r]) {
                    qv[r] = __ldg(reinterpret_cast<const uint2*>(qs_p[r] + (bs << 4)));
                    dw[r] = 16.0f * __half2float(__ushort_as_half(__ldg(d_p[r] + bs)));
                }
            }
            const int aoff = (sub << 6) + (lane << 1);
            __half2 s2[R][MC];
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < MC; ++m) s2[r][m] = __float2half2_rn(0.0f);
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                __half2 a[MC][4];
                #pragma unroll
                for (int m = 0; m < MC; ++m) *reinterpret_cast<uint4*>(&a[m][0]) = smem_u4[m * K8 + aoff + part];
                #pragma unroll
                for (int r = 0; r < R; ++r) if (valid[r]) {
                    const uint32_t w0 = part ? ((qv[r].x >> 4) & 0x0F0F0F0Fu) : (qv[r].x & 0x0F0F0F0Fu);
                    const uint32_t w1 = part ? ((qv[r].y >> 4) & 0x0F0F0F0Fu) : (qv[r].y & 0x0F0F0F0Fu);
                    const uint32_t h00 = __byte_perm(w0, 0x64006400u, 0x5150u);
                    const uint32_t h01 = __byte_perm(w0, 0x64006400u, 0x5352u);
                    const uint32_t h10 = __byte_perm(w1, 0x64006400u, 0x5150u);
                    const uint32_t h11 = __byte_perm(w1, 0x64006400u, 0x5352u);
                    const __half2 x00 = __hsub2(*reinterpret_cast<const __half2*>(&h00), bias);
                    const __half2 x01 = __hsub2(*reinterpret_cast<const __half2*>(&h01), bias);
                    const __half2 x10 = __hsub2(*reinterpret_cast<const __half2*>(&h10), bias);
                    const __half2 x11 = __hsub2(*reinterpret_cast<const __half2*>(&h11), bias);
                    #pragma unroll
                    for (int m = 0; m < MC; ++m) {
                        s2[r][m] = __hfma2(a[m][0], x00, s2[r][m]);
                        s2[r][m] = __hfma2(a[m][1], x01, s2[r][m]);
                        s2[r][m] = __hfma2(a[m][2], x10, s2[r][m]);
                        s2[r][m] = __hfma2(a[m][3], x11, s2[r][m]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) if (valid[r]) for (int m = 0; m < MC; ++m) {
                float2 sf = __half22float2(s2[r][m]);
                acc[r][m] = fmaf(sf.x + sf.y, dw[r], acc[r][m]);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int idx = idx0 + r;
            if (valid[r]) {
                #pragma unroll
                for (int m = 0; m < MC; ++m) {
                    const float s = kq_warp_sum(acc[r][m]) * inv_temp;
                    if (lane == 0) {
                        if constexpr (MC == 1) {
                            if (s > r_v0) r_l = (r_v0 == -FLT_MAX) ? 1.0f : fmaf(r_l, __expf(r_v0 - s), 1.0f);
                            else          r_l += __expf(s - r_v0);
                            d_insert_top3(s, idx, r_v0, r_i0, r_v1, r_i1, r_v2, r_i2);
                        } else {
                            const int base = (m * WPB + warp_id) * 3;
                            float mv0 = s_v[base + 0], mv1 = s_v[base + 1], mv2 = s_v[base + 2];
                            int32_t mi0 = s_i[base + 0], mi1 = s_i[base + 1], mi2 = s_i[base + 2];
                            float ml = s_l[m * WPB + warp_id];
                            if (s > mv0) ml = (mv0 == -FLT_MAX) ? 1.0f : fmaf(ml, __expf(mv0 - s), 1.0f);
                            else         ml += __expf(s - mv0);
                            d_insert_top3(s, idx, mv0, mi0, mv1, mi1, mv2, mi2);
                            s_v[base + 0] = mv0; s_i[base + 0] = mi0;
                            s_v[base + 1] = mv1; s_i[base + 1] = mi1;
                            s_v[base + 2] = mv2; s_i[base + 2] = mi2;
                            s_l[m * WPB + warp_id] = ml;
                        }
                    }
                }
            }
        }
    }
    if constexpr (MC == 1) {
        if (lane == 0) {
            const int base = warp_id * 3;
            s_v[base + 0] = r_v0; s_i[base + 0] = r_i0;
            s_v[base + 1] = r_v1; s_i[base + 1] = r_i1;
            s_v[base + 2] = r_v2; s_i[base + 2] = r_i2;
            s_l[warp_id] = r_l;
        }
    }
    __syncthreads();
    if (warp_id == 0 && lane == 0) {
        #pragma unroll 1
        for (int m = 0; m < MC; ++m) {
            float mv0 = -FLT_MAX, mv1 = -FLT_MAX, mv2 = -FLT_MAX, ml = 0.0f;
            int32_t mi0 = 0x7FFFFFFF, mi1 = 0x7FFFFFFF, mi2 = 0x7FFFFFFF;
            for (int w = 0; w < WPB; ++w) {
                const int base = (m * WPB + w) * 3;
                const float wv0 = s_v[base + 0], wl = s_l[m * WPB + w];
                const float nm = fmaxf(mv0, wv0);
                if (nm != -FLT_MAX) {
                    const float a = (mv0 == -FLT_MAX) ? 0.0f : __expf(mv0 - nm);
                    const float b = (wv0 == -FLT_MAX) ? 0.0f : __expf(wv0 - nm);
                    ml = fmaf(ml, a, wl * b);
                }
                d_insert_top3(s_v[base + 0], s_i[base + 0], mv0, mi0, mv1, mi1, mv2, mi2);
                d_insert_top3(s_v[base + 1], s_i[base + 1], mv0, mi0, mv1, mi1, mv2, mi2);
                d_insert_top3(s_v[base + 2], s_i[base + 2], mv0, mi0, mv1, mi1, mv2, mi2);
            }
            const int o = (m * out_stride + blockIdx.x) * 3;
            blk_val[o + 0] = mv0; blk_id[o + 0] = mi0;
            blk_val[o + 1] = mv1; blk_id[o + 1] = mi1;
            blk_val[o + 2] = mv2; blk_id[o + 2] = mi2;
            blk_l[m * out_stride + blockIdx.x] = ml;
        }
    }
#endif
}

template <int MC, int WPB>
__global__ void __launch_bounds__(WPB * 32)
k_q44_pers_lmhead_top3_tail_p1(const __nv_bfloat16* __restrict__ A,
                               const uint8_t* __restrict__ hi4_base,
                               const uint8_t* __restrict__ lo4_base,
                               const uint16_t* __restrict__ d_base,
                               const int32_t* __restrict__ tail_row_ids,
                               int n_tail, int id_offset, int K,
                               int out_slot, int out_stride, float inv_temp,
                               float* __restrict__ blk_val, int32_t* __restrict__ blk_id,
                               float* __restrict__ blk_l) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int nb = K >> 5;
    const uint32_t u_nb = (uint32_t)nb, u_row = u_nb * 16u;
    __shared__ float   s_v[3 * WPB * MC];
    __shared__ int32_t s_i[3 * WPB * MC];
    __shared__ float   s_l[WPB * MC];
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            const int base = (m * WPB + warp_id) * 3;
            s_v[base + 0] = -FLT_MAX; s_i[base + 0] = 0x7FFFFFFF;
            s_v[base + 1] = -FLT_MAX; s_i[base + 1] = 0x7FFFFFFF;
            s_v[base + 2] = -FLT_MAX; s_i[base + 2] = 0x7FFFFFFF;
            s_l[m * WPB + warp_id] = 0.0f;
        }
    }
    __syncthreads();
    for (int idx = warp_id; idx < n_tail; idx += WPB) {
        const int row = __ldg(tail_row_ids + idx);
        if (row < 0) continue;
        const uint8_t* hp = hi4_base + (size_t)row * u_row;
        const uint8_t* lp = lo4_base + (size_t)row * u_row;
        const uint16_t* dp = d_base + (size_t)row * u_nb;
        float acc[MC];
        #pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            const float df = __half2float(__ushort_as_half(__ldg(dp + b)));
            const uint4 hv = __ldg(reinterpret_cast<const uint4*>(hp + b * 16));
            const uint4 lv = __ldg(reinterpret_cast<const uint4*>(lp + b * 16));
            float sm[MC];
            #pragma unroll
            for (int m = 0; m < MC; ++m) sm[m] = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t hw = q44_u4_get(hv, w), lw = q44_u4_get(lv, w); int h = w >> 1, off = (w & 1) * 4;
                #pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    uint32_t hb = (hw >> (i * 8)) & 0xFFu, lb = (lw >> (i * 8)) & 0xFFu;
                    float qe = (float)((int)(((hb & 0xFu) << 4) | (lb & 0xFu)) - 128);
                    float qo = (float)((int)((hb & 0xF0u) | (lb >> 4)) - 128);
                    int c0 = b * 32 + h * 16 + off + i;
                    #pragma unroll
                    for (int m = 0; m < MC; ++m) {
                        sm[m] = fmaf(qe, __bfloat162float(__ldg(A + (int64_t)m * K + c0)),
                                     fmaf(qo, __bfloat162float(__ldg(A + (int64_t)m * K + c0 + 8)), sm[m]));
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MC; ++m) acc[m] = fmaf(sm[m], df, acc[m]);
        }
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            const float s = kq_warp_sum(acc[m]) * inv_temp;
            if (lane == 0) {
                const int base = (m * WPB + warp_id) * 3;
                float mv0 = s_v[base + 0], mv1 = s_v[base + 1], mv2 = s_v[base + 2];
                int32_t mi0 = s_i[base + 0], mi1 = s_i[base + 1], mi2 = s_i[base + 2];
                float ml = s_l[m * WPB + warp_id];
                if (s > mv0) ml = (mv0 == -FLT_MAX) ? 1.0f : fmaf(ml, __expf(mv0 - s), 1.0f);
                else         ml += __expf(s - mv0);
                d_insert_top3(s, id_offset + idx, mv0, mi0, mv1, mi1, mv2, mi2);
                s_v[base + 0] = mv0; s_i[base + 0] = mi0;
                s_v[base + 1] = mv1; s_i[base + 1] = mi1;
                s_v[base + 2] = mv2; s_i[base + 2] = mi2;
                s_l[m * WPB + warp_id] = ml;
            }
        }
    }
    __syncthreads();
    if (warp_id == 0 && lane == 0) {
        #pragma unroll 1
        for (int m = 0; m < MC; ++m) {
            float mv0 = -FLT_MAX, mv1 = -FLT_MAX, mv2 = -FLT_MAX, ml = 0.0f;
            int32_t mi0 = 0x7FFFFFFF, mi1 = 0x7FFFFFFF, mi2 = 0x7FFFFFFF;
            for (int w = 0; w < WPB; ++w) {
                const int base = (m * WPB + w) * 3;
                const float wv0 = s_v[base + 0], wl = s_l[m * WPB + w];
                const float nm = fmaxf(mv0, wv0);
                if (nm != -FLT_MAX) {
                    const float a = (mv0 == -FLT_MAX) ? 0.0f : __expf(mv0 - nm);
                    const float b = (wv0 == -FLT_MAX) ? 0.0f : __expf(wv0 - nm);
                    ml = fmaf(ml, a, wl * b);
                }
                d_insert_top3(s_v[base + 0], s_i[base + 0], mv0, mi0, mv1, mi1, mv2, mi2);
                d_insert_top3(s_v[base + 1], s_i[base + 1], mv0, mi0, mv1, mi1, mv2, mi2);
                d_insert_top3(s_v[base + 2], s_i[base + 2], mv0, mi0, mv1, mi1, mv2, mi2);
            }
            const int o = (m * out_stride + out_slot) * 3;
            blk_val[o + 0] = mv0; blk_id[o + 0] = mi0;
            blk_val[o + 1] = mv1; blk_id[o + 1] = mi1;
            blk_val[o + 2] = mv2; blk_id[o + 2] = mi2;
            blk_l[m * out_stride + out_slot] = ml;
        }
    }
#endif
}

template <int MC, int WPB>
__global__ void __launch_bounds__(WPB * 32)
k_q8p_pers_lmhead_top3_tail_p1(const __nv_bfloat16* __restrict__ A,
                               const int8_t* __restrict__ qs_base,
                               const uint16_t* __restrict__ d_base,
                               const int32_t* __restrict__ tail_row_ids,
                               int n_tail, int id_offset, int K,
                               int out_slot, int out_stride, float inv_temp,
                               float* __restrict__ blk_val, int32_t* __restrict__ blk_id,
                               float* __restrict__ blk_l) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    extern __shared__ uint4 smem_u4[];
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int nb = K >> 5, K8 = K >> 3;
    const int bl = lane >> 1, half = lane & 1;
    const int n_sub = nb >> 4;
    const float sc = 1.0f / 128.0f;
    for (int i = tid; i < K8; i += WPB * 32) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            uint4 bv = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + i);
            smem_u4[m * K8 + i] = kq_bf16x8_to_f16x8_scaled(bv, sc);
        }
    }
    float*   s_v = reinterpret_cast<float*>(smem_u4 + MC * K8);
    int32_t* s_i = reinterpret_cast<int32_t*>(s_v + 3 * WPB * MC);
    float*   s_l = reinterpret_cast<float*>(s_i + 3 * WPB * MC);
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            const int base = (m * WPB + warp_id) * 3;
            s_v[base + 0] = -FLT_MAX; s_i[base + 0] = 0x7FFFFFFF;
            s_v[base + 1] = -FLT_MAX; s_i[base + 1] = 0x7FFFFFFF;
            s_v[base + 2] = -FLT_MAX; s_i[base + 2] = 0x7FFFFFFF;
            s_l[m * WPB + warp_id] = 0.0f;
        }
    }
    __syncthreads();
    const __half2 bias = __float2half2_rn(1152.0f);
    for (int idx = warp_id; idx < n_tail; idx += WPB) {
        const int row = __ldg(tail_row_ids + idx);
        if (row < 0) continue;
        const int8_t* qs_p = qs_base + (size_t)row * K + (bl << 5) + (half << 4);
        const uint16_t* d_p = d_base + (size_t)row * nb + bl;
        float acc[MC];
        #pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
        #pragma unroll 1
        for (int sub = 0; sub < n_sub; ++sub) {
            const int bs = sub * 16;
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qs_p + (bs << 5)));
            const float dw = 128.0f * __half2float(__ushort_as_half(__ldg(d_p + bs)));
            const int aoff = (sub << 6) + (lane << 1);
            __half2 s2[MC];
            #pragma unroll
            for (int m = 0; m < MC; ++m) s2[m] = __float2half2_rn(0.0f);
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                __half2 a[MC][4];
                #pragma unroll
                for (int m = 0; m < MC; ++m) *reinterpret_cast<uint4*>(&a[m][0]) = smem_u4[m * K8 + aoff + part];
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const uint32_t ux = (&qv.x)[part * 2 + u] ^ 0x80808080u;
                    const uint32_t h01_u = __byte_perm(ux, 0x64006400u, 0x5150u);
                    const uint32_t h23_u = __byte_perm(ux, 0x64006400u, 0x5352u);
                    const __half2 w01 = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias);
                    const __half2 w23 = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias);
                    #pragma unroll
                    for (int m = 0; m < MC; ++m) {
                        s2[m] = __hfma2(a[m][u * 2 + 0], w01, s2[m]);
                        s2[m] = __hfma2(a[m][u * 2 + 1], w23, s2[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                float2 sf = __half22float2(s2[m]);
                acc[m] = fmaf(sf.x + sf.y, dw, acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            const float s = kq_warp_sum(acc[m]) * inv_temp;
            if (lane == 0) {
                const int base = (m * WPB + warp_id) * 3;
                float mv0 = s_v[base + 0], mv1 = s_v[base + 1], mv2 = s_v[base + 2];
                int32_t mi0 = s_i[base + 0], mi1 = s_i[base + 1], mi2 = s_i[base + 2];
                float ml = s_l[m * WPB + warp_id];
                if (s > mv0) ml = (mv0 == -FLT_MAX) ? 1.0f : fmaf(ml, __expf(mv0 - s), 1.0f);
                else         ml += __expf(s - mv0);
                d_insert_top3(s, id_offset + idx, mv0, mi0, mv1, mi1, mv2, mi2);
                s_v[base + 0] = mv0; s_i[base + 0] = mi0;
                s_v[base + 1] = mv1; s_i[base + 1] = mi1;
                s_v[base + 2] = mv2; s_i[base + 2] = mi2;
                s_l[m * WPB + warp_id] = ml;
            }
        }
    }
    __syncthreads();
    if (warp_id == 0 && lane == 0) {
        #pragma unroll 1
        for (int m = 0; m < MC; ++m) {
            float mv0 = -FLT_MAX, mv1 = -FLT_MAX, mv2 = -FLT_MAX, ml = 0.0f;
            int32_t mi0 = 0x7FFFFFFF, mi1 = 0x7FFFFFFF, mi2 = 0x7FFFFFFF;
            for (int w = 0; w < WPB; ++w) {
                const int base = (m * WPB + w) * 3;
                const float wv0 = s_v[base + 0], wl = s_l[m * WPB + w];
                const float nm = fmaxf(mv0, wv0);
                if (nm != -FLT_MAX) {
                    const float a = (mv0 == -FLT_MAX) ? 0.0f : __expf(mv0 - nm);
                    const float b = (wv0 == -FLT_MAX) ? 0.0f : __expf(wv0 - nm);
                    ml = fmaf(ml, a, wl * b);
                }
                d_insert_top3(s_v[base + 0], s_i[base + 0], mv0, mi0, mv1, mi1, mv2, mi2);
                d_insert_top3(s_v[base + 1], s_i[base + 1], mv0, mi0, mv1, mi1, mv2, mi2);
                d_insert_top3(s_v[base + 2], s_i[base + 2], mv0, mi0, mv1, mi1, mv2, mi2);
            }
            const int o = (m * out_stride + out_slot) * 3;
            blk_val[o + 0] = mv0; blk_id[o + 0] = mi0;
            blk_val[o + 1] = mv1; blk_id[o + 1] = mi1;
            blk_val[o + 2] = mv2; blk_id[o + 2] = mi2;
            blk_l[m * out_stride + out_slot] = ml;
        }
    }
#endif
}

bool nc_q4p_lmhead_top3_tail_q8p_f32(
    const __nv_bfloat16* A, const NcLinearWeight& W_q4p,
    const NcLinearWeight* W_q8p_tail, const int32_t* d_tail_row_ids, int n_tail,
    int N_base, int M,
    float* scratch_logits, int32_t* d_out_ids, float* d_out_probs,
    float* d_out_vals, cudaStream_t stream, float inv_temp) {
    if (!nc_lmhead_argmax_enabled() || !nc_q8p_pers_enabled()) return false;
    if (W_q4p.qtype != NcQuantType::Q4_P || M < 1 || M > 3 || N_base <= 0 || (W_q4p.K % 512 != 0)) return false;
    if (n_tail > 0 && (!W_q8p_tail || W_q8p_tail->qtype != NcQuantType::Q8_P || !d_tail_row_ids || W_q8p_tail->K != W_q4p.K)) return false;
    if (!scratch_logits || !d_out_ids || !d_out_probs) return false;
    int dev = 0; cudaGetDevice(&dev);
    const size_t sm = (size_t)M * (size_t)W_q4p.K * 2u + (size_t)M * 256u;
    if (!nc_is_sm60_cached(dev) || sm > 24576u) return false;
    const int smc = nc_sm_count_cached(dev);
    const int blks_sm = (int)(65536u / sm);
    const int cap = smc * ((blks_sm < 6) ? blks_sm : 6);
    const int need = (N_base + 15) / 16;
    const int pg = (need < cap) ? need : cap;
    const int pg_tot = pg + ((n_tail > 0) ? 1 : 0);
    if (pg <= 0 || pg_tot > 385) return false;
    const uint8_t* qs4 = reinterpret_cast<const uint8_t*>(W_q4p.raw);
    const uint16_t* d4 = reinterpret_cast<const uint16_t*>(W_q4p.raw + nc_q4p_qs_bytes(W_q4p.N, W_q4p.K));
    float*   blk_val = scratch_logits;
    int32_t* blk_id  = reinterpret_cast<int32_t*>(scratch_logits + 9 * 385);
    float*   blk_l   = scratch_logits + 18 * 385;
    const float it = (inv_temp > 0.0f && std::isfinite(inv_temp)) ? inv_temp : 1.0f;
    auto go = [&]<int MC>() {
        k_q4p_pers_lmhead_top3_p1<MC, 2, 8><<<pg, 256, sm, stream>>>(A, qs4, d4, N_base, W_q4p.K, pg_tot, it, blk_val, blk_id, blk_l);
        if (n_tail > 0) {
            if (W_q8p_tail->is_q44) {
                const uint8_t *hi4 = nullptr, *lo4 = nullptr; const uint16_t* d16 = nullptr;
                if (nc_q44_ptrs(*W_q8p_tail, hi4, lo4, d16)) {
                    k_q44_pers_lmhead_top3_tail_p1<MC, 8><<<1, 256, 0, stream>>>(A, hi4, lo4, d16, d_tail_row_ids, n_tail, N_base, W_q4p.K, pg, pg_tot, it, blk_val, blk_id, blk_l);
                }
            } else {
                const int8_t* qs8 = reinterpret_cast<const int8_t*>(W_q8p_tail->raw);
                const uint16_t* d8 = reinterpret_cast<const uint16_t*>(W_q8p_tail->raw + nc_q8p_qs_bytes(W_q8p_tail->N, W_q8p_tail->K));
                k_q8p_pers_lmhead_top3_tail_p1<MC, 8><<<1, 256, sm, stream>>>(A, qs8, d8, d_tail_row_ids, n_tail, N_base, W_q4p.K, pg, pg_tot, it, blk_val, blk_id, blk_l);
            }
        }
    };
    switch (M) {
        case 1: go.template operator()<1>(); break;
        case 2: go.template operator()<2>(); break;
        case 3: go.template operator()<3>(); break;
        default: return false;
    }
    k_q8p_pers_lmhead_top3_p2<<<M, 256, 0, stream>>>(blk_val, blk_id, blk_l, pg_tot, d_out_ids, d_out_probs, d_out_vals);
    return true;
}

}  // namespace strata::nemochonk
