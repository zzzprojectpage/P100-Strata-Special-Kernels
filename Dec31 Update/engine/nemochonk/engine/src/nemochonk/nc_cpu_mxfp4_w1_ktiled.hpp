// nc_cpu_mxfp4_w1_ktiled.hpp - // Compile-verified Item R10 candidate for nc_cpu_mxfp4_avx2.cpp (pure AVX2+FMA+F16C, 0 ZMM, 0 inner-loop spills, 0 inline asm).
//
// Targets dense prefill W1 (tot_m >= 12, where W1 is 4.79x compute-bound on Broadwell-EP).
// Eliminates:
//   - 96 KiB x_pack6 memcpy per expert (reads x_de_ptrs[m] + k0 + k directly!)
//   - 1,024x hsum256_ps_avx2 per 32-row block (0 vhaddps!)
//   - 11x 96 KiB L2->L1d refills of x_pack6 per 32-row block
//
// Two L1d-resident template instantiations (selected by `kc`):
//   - kc == 128 (default): 16-row strip x 6-tok outer-product (8 KiB w_t + 16 KiB x_tile + 2 KiB o_t = 26 KiB <= 32 KiB L1d; 1.5% RMW)
//       12 FMAs (6.0 cyc p01) / 8 loads (4.0 cyc p23) -> 100% FMA-port bound, 15 YMMs max.
//   - kc == 64:            32-row strip x 3-tok (4x3) outer-product (8 KiB w_t + 8 KiB x_tile + 4 KiB o_t = 20 KiB <= 32 KiB L1d; 3.1% RMW)
//       12 FMAs (6.0 cyc p01) / 7 loads (3.5 cyc p23) -> 100% FMA-port bound, 16 YMMs max.
//
// Drop-in integration notes:
//   1. Paste inside `namespace strata::nemochonk { ... }` in nc_cpu_mxfp4_avx2.cpp (uses existing `kE8M0Full` and `prefetch_row_hint`).
//   2. Declare in nc_cpu_mxfp4.cpp (no header change needed):
//        void nc_mxfp4_w1_block32_f32_ktiled_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
//                                                      const float* const* x_de_ptrs, int cnt, int K,
//                                                      float* out_base, int out_stride, int pref_mode,
//                                                      int kc = 128) noexcept;
//   3. Hook in nc_cpu_mxfp4.cpp (~lines 2488-2536, gated by STRATA_NC_PF_W1_KTILED=1 and STRATA_NC_PF_W1_KT_KC=128):
//        - When `use_w1_ktiled = (tot_m >= pf_w1_kt_min_m) && pf_w1_ktiled && (pf_w1_ob == 0) && H <= 768 && ((H & 31) == 0)`:
//          set `use_w1_packed = false` (skipping the 96 KiB `x_pack6` memcpy!) and call
//          `nc_mxfp4_w1_block32_f32_ktiled_avx2_impl(wp, w1_pstride, ws, w1_sstride, x_ptrs, tot_m, H, o_blk, tot_m, w1_prefetch_mode_, pf_w1_kt_kc);`
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#endif

namespace strata::nemochonk {

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
namespace r10_detail {

// In-register 8x8 FP32 transpose: input r0..r7 (8 rows x 8 cols), output c0..c7 (8 cols x 8 rows).
static inline void transpose8x8_store_ps(float* dst,
                                         __m256 r0, __m256 r1, __m256 r2, __m256 r3,
                                         __m256 r4, __m256 r5, __m256 r6, __m256 r7) noexcept {
    __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    __m256 u0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 u1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 u2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 u3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 u4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 u5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 u6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 u7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    _mm256_store_ps(dst +  0, _mm256_permute2f128_ps(u0, u4, 0x20));
    _mm256_store_ps(dst +  8, _mm256_permute2f128_ps(u1, u5, 0x20));
    _mm256_store_ps(dst + 16, _mm256_permute2f128_ps(u2, u6, 0x20));
    _mm256_store_ps(dst + 24, _mm256_permute2f128_ps(u3, u7, 0x20));
    _mm256_store_ps(dst + 32, _mm256_permute2f128_ps(u0, u4, 0x31));
    _mm256_store_ps(dst + 40, _mm256_permute2f128_ps(u1, u5, 0x31));
    _mm256_store_ps(dst + 48, _mm256_permute2f128_ps(u2, u6, 0x31));
    _mm256_store_ps(dst + 56, _mm256_permute2f128_ps(u3, u7, 0x31));
}

// Unpack 8 rows x (nb * 32) MXFP4 cols starting at block `b0` into transposed [nb*32][8] (deinterleaved order matches x_de_buf_).
static inline void unpack_transpose_8rows_tile(const uint8_t* pb, size_t ps,
                                               const uint8_t* sb, size_t ss,
                                               int b0, int nb,
                                               const float* e8m0_lut,
                                               float* w_t) noexcept {
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    for (int bi = 0; bi < nb; ++bi) {
        const int b = b0 + bi;
        __m256 q0[8], q1[8], q2[8], q3[8];
        for (int r = 0; r < 8; ++r) {
            const uint8_t* p = pb + static_cast<size_t>(r) * ps + (static_cast<size_t>(b) << 4);
            const uint8_t  e = sb[static_cast<size_t>(r) * ss + static_cast<size_t>(b)];
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            const __m128i lo  = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo));
            const __m128i hi  = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo));
            const __m256  vsc = _mm256_broadcast_ss(&e8m0_lut[e]);
            q0[r] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vsc);
            q1[r] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vsc);
            q2[r] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vsc);
            q3[r] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vsc);
        }
        float* d = w_t + static_cast<size_t>(bi) * (32 * 8);
        transpose8x8_store_ps(d +   0, q0[0], q0[1], q0[2], q0[3], q0[4], q0[5], q0[6], q0[7]);
        transpose8x8_store_ps(d +  64, q1[0], q1[1], q1[2], q1[3], q1[4], q1[5], q1[6], q1[7]);
        transpose8x8_store_ps(d + 128, q2[0], q2[1], q2[2], q2[3], q2[4], q2[5], q2[6], q2[7]);
        transpose8x8_store_ps(d + 192, q3[0], q3[1], q3[2], q3[3], q3[4], q3[5], q3[6], q3[7]);
    }
}

// 16-row strip (2 x 8-row YMM vectors) x 6 tokens outer-product.
// Inner loop: 12 vfmadd231ps (6.0 cyc p01) + 2 vmovaps + 6 vbroadcastss (4.0 cyc p23). Zero spills, zero hsum256.
template <int KC>
static inline void w1_ktiled_16r(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                 const float* const* x_de_ptrs, int cnt, int K,
                                 float* out_base, int out_stride, int pref_mode,
                                 const float* e8m0_lut) noexcept {
    alignas(64) float w_t0[KC * 8];
    alignas(64) float w_t1[KC * 8];
    alignas(64) float o_t[64 * 16];  // contiguous [m][16] accumulator tile (<= 4 KiB)
    const int n_m = std::min(cnt, 64);

    for (int rs = 0; rs < 32; rs += 16) {
        for (int k0 = 0; k0 < K; k0 += KC) {
            const int klen = std::min(KC, K - k0);
            const int b0 = k0 >> 5;
            const int nb = klen >> 5;
            const bool first_k = (k0 == 0);
            const bool last_k  = (k0 + klen >= K);

            unpack_transpose_8rows_tile(pb + static_cast<size_t>(rs + 0) * ps, ps,
                                        sb + static_cast<size_t>(rs + 0) * ss, ss, b0, nb, e8m0_lut, w_t0);
            unpack_transpose_8rows_tile(pb + static_cast<size_t>(rs + 8) * ps, ps,
                                        sb + static_cast<size_t>(rs + 8) * ss, ss, b0, nb, e8m0_lut, w_t1);

            if (pref_mode != 0 && !last_k) {
                const int nb0 = (k0 + klen) >> 5;
                const int hint = (pref_mode == 3) ? _MM_HINT_NTA : ((pref_mode == 2) ? _MM_HINT_T1 : _MM_HINT_T0);
                for (int r = 0; r < 16; r += 4) {
                    const char* pp = reinterpret_cast<const char*>(pb + static_cast<size_t>(rs + r) * ps + (static_cast<size_t>(nb0) << 4));
                    if (hint == _MM_HINT_NTA) _mm_prefetch(pp, _MM_HINT_NTA);
                    else if (hint == _MM_HINT_T1) _mm_prefetch(pp, _MM_HINT_T1);
                    else _mm_prefetch(pp, _MM_HINT_T0);
                }
            }

            int m = 0;
            for (; m + 6 <= n_m; m += 6) {
                const float* x0 = x_de_ptrs[m + 0] + k0;
                const float* x1 = x_de_ptrs[m + 1] + k0;
                const float* x2 = x_de_ptrs[m + 2] + k0;
                const float* x3 = x_de_ptrs[m + 3] + k0;
                const float* x4 = x_de_ptrs[m + 4] + k0;
                const float* x5 = x_de_ptrs[m + 5] + k0;
                float* op = o_t + m * 16;
                __m256 a00, a01, a02, a03, a04, a05;
                __m256 a10, a11, a12, a13, a14, a15;
                if (first_k) {
                    a00 = a01 = a02 = a03 = a04 = a05 = _mm256_setzero_ps();
                    a10 = a11 = a12 = a13 = a14 = a15 = _mm256_setzero_ps();
                } else {
                    a00 = _mm256_load_ps(op + 0 * 16 + 0); a10 = _mm256_load_ps(op + 0 * 16 + 8);
                    a01 = _mm256_load_ps(op + 1 * 16 + 0); a11 = _mm256_load_ps(op + 1 * 16 + 8);
                    a02 = _mm256_load_ps(op + 2 * 16 + 0); a12 = _mm256_load_ps(op + 2 * 16 + 8);
                    a03 = _mm256_load_ps(op + 3 * 16 + 0); a13 = _mm256_load_ps(op + 3 * 16 + 8);
                    a04 = _mm256_load_ps(op + 4 * 16 + 0); a14 = _mm256_load_ps(op + 4 * 16 + 8);
                    a05 = _mm256_load_ps(op + 5 * 16 + 0); a15 = _mm256_load_ps(op + 5 * 16 + 8);
                }
                for (int k = 0; k < klen; ++k) {
                    const __m256 vw0 = _mm256_load_ps(w_t0 + k * 8);
                    const __m256 vw1 = _mm256_load_ps(w_t1 + k * 8);
                    __m256 vx;
                    vx = _mm256_broadcast_ss(x0 + k); a00 = _mm256_fmadd_ps(vw0, vx, a00); a10 = _mm256_fmadd_ps(vw1, vx, a10);
                    vx = _mm256_broadcast_ss(x1 + k); a01 = _mm256_fmadd_ps(vw0, vx, a01); a11 = _mm256_fmadd_ps(vw1, vx, a11);
                    vx = _mm256_broadcast_ss(x2 + k); a02 = _mm256_fmadd_ps(vw0, vx, a02); a12 = _mm256_fmadd_ps(vw1, vx, a12);
                    vx = _mm256_broadcast_ss(x3 + k); a03 = _mm256_fmadd_ps(vw0, vx, a03); a13 = _mm256_fmadd_ps(vw1, vx, a13);
                    vx = _mm256_broadcast_ss(x4 + k); a04 = _mm256_fmadd_ps(vw0, vx, a04); a14 = _mm256_fmadd_ps(vw1, vx, a14);
                    vx = _mm256_broadcast_ss(x5 + k); a05 = _mm256_fmadd_ps(vw0, vx, a05); a15 = _mm256_fmadd_ps(vw1, vx, a15);
                }
                if (last_k) {
                    const __m256 vh = _mm256_set1_ps(0.5f);
                    a00 = _mm256_mul_ps(a00, vh); a10 = _mm256_mul_ps(a10, vh);
                    a01 = _mm256_mul_ps(a01, vh); a11 = _mm256_mul_ps(a11, vh);
                    a02 = _mm256_mul_ps(a02, vh); a12 = _mm256_mul_ps(a12, vh);
                    a03 = _mm256_mul_ps(a03, vh); a13 = _mm256_mul_ps(a13, vh);
                    a04 = _mm256_mul_ps(a04, vh); a14 = _mm256_mul_ps(a14, vh);
                    a05 = _mm256_mul_ps(a05, vh); a15 = _mm256_mul_ps(a15, vh);
                }
                _mm256_store_ps(op + 0 * 16 + 0, a00); _mm256_store_ps(op + 0 * 16 + 8, a10);
                _mm256_store_ps(op + 1 * 16 + 0, a01); _mm256_store_ps(op + 1 * 16 + 8, a11);
                _mm256_store_ps(op + 2 * 16 + 0, a02); _mm256_store_ps(op + 2 * 16 + 8, a12);
                _mm256_store_ps(op + 3 * 16 + 0, a03); _mm256_store_ps(op + 3 * 16 + 8, a13);
                _mm256_store_ps(op + 4 * 16 + 0, a04); _mm256_store_ps(op + 4 * 16 + 8, a14);
                _mm256_store_ps(op + 5 * 16 + 0, a05); _mm256_store_ps(op + 5 * 16 + 8, a15);
            }
            if (m + 3 <= n_m) {
                const float* x0 = x_de_ptrs[m + 0] + k0;
                const float* x1 = x_de_ptrs[m + 1] + k0;
                const float* x2 = x_de_ptrs[m + 2] + k0;
                float* op = o_t + m * 16;
                __m256 a00, a01, a02, a10, a11, a12;
                if (first_k) {
                    a00 = a01 = a02 = a10 = a11 = a12 = _mm256_setzero_ps();
                } else {
                    a00 = _mm256_load_ps(op + 0 * 16 + 0); a10 = _mm256_load_ps(op + 0 * 16 + 8);
                    a01 = _mm256_load_ps(op + 1 * 16 + 0); a11 = _mm256_load_ps(op + 1 * 16 + 8);
                    a02 = _mm256_load_ps(op + 2 * 16 + 0); a12 = _mm256_load_ps(op + 2 * 16 + 8);
                }
                for (int k = 0; k < klen; ++k) {
                    const __m256 vw0 = _mm256_load_ps(w_t0 + k * 8);
                    const __m256 vw1 = _mm256_load_ps(w_t1 + k * 8);
                    __m256 vx;
                    vx = _mm256_broadcast_ss(x0 + k); a00 = _mm256_fmadd_ps(vw0, vx, a00); a10 = _mm256_fmadd_ps(vw1, vx, a10);
                    vx = _mm256_broadcast_ss(x1 + k); a01 = _mm256_fmadd_ps(vw0, vx, a01); a11 = _mm256_fmadd_ps(vw1, vx, a11);
                    vx = _mm256_broadcast_ss(x2 + k); a02 = _mm256_fmadd_ps(vw0, vx, a02); a12 = _mm256_fmadd_ps(vw1, vx, a12);
                }
                if (last_k) {
                    const __m256 vh = _mm256_set1_ps(0.5f);
                    a00 = _mm256_mul_ps(a00, vh); a10 = _mm256_mul_ps(a10, vh);
                    a01 = _mm256_mul_ps(a01, vh); a11 = _mm256_mul_ps(a11, vh);
                    a02 = _mm256_mul_ps(a02, vh); a12 = _mm256_mul_ps(a12, vh);
                }
                _mm256_store_ps(op + 0 * 16 + 0, a00); _mm256_store_ps(op + 0 * 16 + 8, a10);
                _mm256_store_ps(op + 1 * 16 + 0, a01); _mm256_store_ps(op + 1 * 16 + 8, a11);
                _mm256_store_ps(op + 2 * 16 + 0, a02); _mm256_store_ps(op + 2 * 16 + 8, a12);
                m += 3;
            }
            for (; m < n_m; ++m) {
                const float* x0 = x_de_ptrs[m] + k0;
                float* op = o_t + m * 16;
                __m256 a0 = first_k ? _mm256_setzero_ps() : _mm256_load_ps(op + 0);
                __m256 a1 = first_k ? _mm256_setzero_ps() : _mm256_load_ps(op + 8);
                for (int k = 0; k < klen; ++k) {
                    const __m256 vx = _mm256_broadcast_ss(x0 + k);
                    a0 = _mm256_fmadd_ps(_mm256_load_ps(w_t0 + k * 8), vx, a0);
                    a1 = _mm256_fmadd_ps(_mm256_load_ps(w_t1 + k * 8), vx, a1);
                }
                if (last_k) {
                    const __m256 vh = _mm256_set1_ps(0.5f);
                    a0 = _mm256_mul_ps(a0, vh);
                    a1 = _mm256_mul_ps(a1, vh);
                }
                _mm256_store_ps(op + 0, a0);
                _mm256_store_ps(op + 8, a1);
            }
        }
        // Scatter o_t[m][16] -> out_base[(rs+r)*out_stride + m]
        for (int r = 0; r < 16; ++r) {
            float* dst = out_base + static_cast<size_t>(rs + r) * static_cast<size_t>(out_stride);
            for (int m = 0; m < n_m; ++m) dst[m] = o_t[m * 16 + r];
        }
    }
}

// 32-row strip (4 x 8-row YMM vectors) x 3 tokens (4x3 outer-product, matches #216).
// Inner loop: 12 vfmadd231ps (6.0 cyc p01) + 4 vmovaps + 3 vbroadcastss (3.5 cyc p23).
template <int KC>
static inline void w1_ktiled_32r(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                 const float* const* x_de_ptrs, int cnt, int K,
                                 float* out_base, int out_stride, int pref_mode,
                                 const float* e8m0_lut) noexcept {
    alignas(64) float w_t0[KC * 8];
    alignas(64) float w_t1[KC * 8];
    alignas(64) float w_t2[KC * 8];
    alignas(64) float w_t3[KC * 8];
    alignas(64) float o_t[64 * 32];  // contiguous [m][32] accumulator tile
    const int n_m = std::min(cnt, 64);

    for (int k0 = 0; k0 < K; k0 += KC) {
        const int klen = std::min(KC, K - k0);
        const int b0 = k0 >> 5;
        const int nb = klen >> 5;
        const bool first_k = (k0 == 0);
        const bool last_k  = (k0 + klen >= K);

        unpack_transpose_8rows_tile(pb +  0 * ps, ps, sb +  0 * ss, ss, b0, nb, e8m0_lut, w_t0);
        unpack_transpose_8rows_tile(pb +  8 * ps, ps, sb +  8 * ss, ss, b0, nb, e8m0_lut, w_t1);
        unpack_transpose_8rows_tile(pb + 16 * ps, ps, sb + 16 * ss, ss, b0, nb, e8m0_lut, w_t2);
        unpack_transpose_8rows_tile(pb + 24 * ps, ps, sb + 24 * ss, ss, b0, nb, e8m0_lut, w_t3);

        if (pref_mode != 0 && !last_k) {
            const int nb0 = (k0 + klen) >> 5;
            const int hint = (pref_mode == 3) ? _MM_HINT_NTA : ((pref_mode == 2) ? _MM_HINT_T1 : _MM_HINT_T0);
            for (int r = 0; r < 32; r += 8) {
                const char* pp = reinterpret_cast<const char*>(pb + static_cast<size_t>(r) * ps + (static_cast<size_t>(nb0) << 4));
                if (hint == _MM_HINT_NTA) _mm_prefetch(pp, _MM_HINT_NTA);
                else if (hint == _MM_HINT_T1) _mm_prefetch(pp, _MM_HINT_T1);
                else _mm_prefetch(pp, _MM_HINT_T0);
            }
        }

        int m = 0;
        for (; m + 3 <= n_m; m += 3) {
            const float* x0 = x_de_ptrs[m + 0] + k0;
            const float* x1 = x_de_ptrs[m + 1] + k0;
            const float* x2 = x_de_ptrs[m + 2] + k0;
            float* op = o_t + m * 32;
            __m256 a00, a01, a02, a10, a11, a12, a20, a21, a22, a30, a31, a32;
            if (first_k) {
                a00 = a01 = a02 = a10 = a11 = a12 = _mm256_setzero_ps();
                a20 = a21 = a22 = a30 = a31 = a32 = _mm256_setzero_ps();
            } else {
                a00 = _mm256_load_ps(op + 0 * 32 +  0); a10 = _mm256_load_ps(op + 0 * 32 +  8);
                a20 = _mm256_load_ps(op + 0 * 32 + 16); a30 = _mm256_load_ps(op + 0 * 32 + 24);
                a01 = _mm256_load_ps(op + 1 * 32 +  0); a11 = _mm256_load_ps(op + 1 * 32 +  8);
                a21 = _mm256_load_ps(op + 1 * 32 + 16); a31 = _mm256_load_ps(op + 1 * 32 + 24);
                a02 = _mm256_load_ps(op + 2 * 32 +  0); a12 = _mm256_load_ps(op + 2 * 32 +  8);
                a22 = _mm256_load_ps(op + 2 * 32 + 16); a32 = _mm256_load_ps(op + 2 * 32 + 24);
            }
            for (int k = 0; k < klen; ++k) {
                const __m256 vx0 = _mm256_broadcast_ss(x0 + k);
                const __m256 vx1 = _mm256_broadcast_ss(x1 + k);
                const __m256 vx2 = _mm256_broadcast_ss(x2 + k);
                __m256 vw;
                vw = _mm256_load_ps(w_t0 + k * 8); a00 = _mm256_fmadd_ps(vw, vx0, a00); a01 = _mm256_fmadd_ps(vw, vx1, a01); a02 = _mm256_fmadd_ps(vw, vx2, a02);
                vw = _mm256_load_ps(w_t1 + k * 8); a10 = _mm256_fmadd_ps(vw, vx0, a10); a11 = _mm256_fmadd_ps(vw, vx1, a11); a12 = _mm256_fmadd_ps(vw, vx2, a12);
                vw = _mm256_load_ps(w_t2 + k * 8); a20 = _mm256_fmadd_ps(vw, vx0, a20); a21 = _mm256_fmadd_ps(vw, vx1, a21); a22 = _mm256_fmadd_ps(vw, vx2, a22);
                vw = _mm256_load_ps(w_t3 + k * 8); a30 = _mm256_fmadd_ps(vw, vx0, a30); a31 = _mm256_fmadd_ps(vw, vx1, a31); a32 = _mm256_fmadd_ps(vw, vx2, a32);
            }
            if (last_k) {
                const __m256 vh = _mm256_set1_ps(0.5f);
                a00 = _mm256_mul_ps(a00, vh); a10 = _mm256_mul_ps(a10, vh); a20 = _mm256_mul_ps(a20, vh); a30 = _mm256_mul_ps(a30, vh);
                a01 = _mm256_mul_ps(a01, vh); a11 = _mm256_mul_ps(a11, vh); a21 = _mm256_mul_ps(a21, vh); a31 = _mm256_mul_ps(a31, vh);
                a02 = _mm256_mul_ps(a02, vh); a12 = _mm256_mul_ps(a12, vh); a22 = _mm256_mul_ps(a22, vh); a32 = _mm256_mul_ps(a32, vh);
            }
            _mm256_store_ps(op + 0 * 32 +  0, a00); _mm256_store_ps(op + 0 * 32 +  8, a10);
            _mm256_store_ps(op + 0 * 32 + 16, a20); _mm256_store_ps(op + 0 * 32 + 24, a30);
            _mm256_store_ps(op + 1 * 32 +  0, a01); _mm256_store_ps(op + 1 * 32 +  8, a11);
            _mm256_store_ps(op + 1 * 32 + 16, a21); _mm256_store_ps(op + 1 * 32 + 24, a31);
            _mm256_store_ps(op + 2 * 32 +  0, a02); _mm256_store_ps(op + 2 * 32 +  8, a12);
            _mm256_store_ps(op + 2 * 32 + 16, a22); _mm256_store_ps(op + 2 * 32 + 24, a32);
        }
        if (m + 2 <= n_m) {
            const float* x0 = x_de_ptrs[m + 0] + k0;
            const float* x1 = x_de_ptrs[m + 1] + k0;
            float* op = o_t + m * 32;
            __m256 a00, a01, a10, a11, a20, a21, a30, a31;
            if (first_k) {
                a00 = a01 = a10 = a11 = a20 = a21 = a30 = a31 = _mm256_setzero_ps();
            } else {
                a00 = _mm256_load_ps(op + 0 * 32 +  0); a10 = _mm256_load_ps(op + 0 * 32 +  8);
                a20 = _mm256_load_ps(op + 0 * 32 + 16); a30 = _mm256_load_ps(op + 0 * 32 + 24);
                a01 = _mm256_load_ps(op + 1 * 32 +  0); a11 = _mm256_load_ps(op + 1 * 32 +  8);
                a21 = _mm256_load_ps(op + 1 * 32 + 16); a31 = _mm256_load_ps(op + 1 * 32 + 24);
            }
            for (int k = 0; k < klen; ++k) {
                const __m256 vx0 = _mm256_broadcast_ss(x0 + k);
                const __m256 vx1 = _mm256_broadcast_ss(x1 + k);
                __m256 vw;
                vw = _mm256_load_ps(w_t0 + k * 8); a00 = _mm256_fmadd_ps(vw, vx0, a00); a01 = _mm256_fmadd_ps(vw, vx1, a01);
                vw = _mm256_load_ps(w_t1 + k * 8); a10 = _mm256_fmadd_ps(vw, vx0, a10); a11 = _mm256_fmadd_ps(vw, vx1, a11);
                vw = _mm256_load_ps(w_t2 + k * 8); a20 = _mm256_fmadd_ps(vw, vx0, a20); a21 = _mm256_fmadd_ps(vw, vx1, a21);
                vw = _mm256_load_ps(w_t3 + k * 8); a30 = _mm256_fmadd_ps(vw, vx0, a30); a31 = _mm256_fmadd_ps(vw, vx1, a31);
            }
            if (last_k) {
                const __m256 vh = _mm256_set1_ps(0.5f);
                a00 = _mm256_mul_ps(a00, vh); a10 = _mm256_mul_ps(a10, vh); a20 = _mm256_mul_ps(a20, vh); a30 = _mm256_mul_ps(a30, vh);
                a01 = _mm256_mul_ps(a01, vh); a11 = _mm256_mul_ps(a11, vh); a21 = _mm256_mul_ps(a21, vh); a31 = _mm256_mul_ps(a31, vh);
            }
            _mm256_store_ps(op + 0 * 32 +  0, a00); _mm256_store_ps(op + 0 * 32 +  8, a10);
            _mm256_store_ps(op + 0 * 32 + 16, a20); _mm256_store_ps(op + 0 * 32 + 24, a30);
            _mm256_store_ps(op + 1 * 32 +  0, a01); _mm256_store_ps(op + 1 * 32 +  8, a11);
            _mm256_store_ps(op + 1 * 32 + 16, a21); _mm256_store_ps(op + 1 * 32 + 24, a31);
            m += 2;
        }
        if (m < n_m) {
            const float* x0 = x_de_ptrs[m] + k0;
            float* op = o_t + m * 32;
            __m256 a0 = first_k ? _mm256_setzero_ps() : _mm256_load_ps(op +  0);
            __m256 a1 = first_k ? _mm256_setzero_ps() : _mm256_load_ps(op +  8);
            __m256 a2 = first_k ? _mm256_setzero_ps() : _mm256_load_ps(op + 16);
            __m256 a3 = first_k ? _mm256_setzero_ps() : _mm256_load_ps(op + 24);
            for (int k = 0; k < klen; ++k) {
                const __m256 vx = _mm256_broadcast_ss(x0 + k);
                a0 = _mm256_fmadd_ps(_mm256_load_ps(w_t0 + k * 8), vx, a0);
                a1 = _mm256_fmadd_ps(_mm256_load_ps(w_t1 + k * 8), vx, a1);
                a2 = _mm256_fmadd_ps(_mm256_load_ps(w_t2 + k * 8), vx, a2);
                a3 = _mm256_fmadd_ps(_mm256_load_ps(w_t3 + k * 8), vx, a3);
            }
            if (last_k) {
                const __m256 vh = _mm256_set1_ps(0.5f);
                a0 = _mm256_mul_ps(a0, vh); a1 = _mm256_mul_ps(a1, vh);
                a2 = _mm256_mul_ps(a2, vh); a3 = _mm256_mul_ps(a3, vh);
            }
            _mm256_store_ps(op +  0, a0); _mm256_store_ps(op +  8, a1);
            _mm256_store_ps(op + 16, a2); _mm256_store_ps(op + 24, a3);
        }
    }
    for (int r = 0; r < 32; ++r) {
        float* dst = out_base + static_cast<size_t>(r) * static_cast<size_t>(out_stride);
        for (int m = 0; m < n_m; ++m) dst[m] = o_t[m * 32 + r];
    }
}

}  // namespace r10_detail
#endif

// Drop-in symbol for nc_cpu_mxfp4_avx2.cpp (pass `kE8M0Full` inside nc_cpu_mxfp4_avx2.cpp).
// Handles arbitrary cnt > 0 (chunked in <= 64-token strips), any (K & 31) == 0 && K <= 768.
inline void nc_mxfp4_w1_block32_f32_ktiled_avx2_core(const uint8_t* pb, size_t ps,
                                                     const uint8_t* sb, size_t ss,
                                                     const float* const* x_de_ptrs, int cnt, int K,
                                                     float* out_base, int out_stride,
                                                     int pref_mode, int kc,
                                                     const float* e8m0_lut) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    if (cnt <= 0 || K <= 0 || (K & 31) != 0 || K > 768) return;
    int off = 0;
    while (off < cnt) {
        const int chunk = std::min(cnt - off, 64);
        if (kc == 64) {
            r10_detail::w1_ktiled_32r<64>(pb, ps, sb, ss, x_de_ptrs + off, chunk, K,
                                          out_base + off, out_stride, (off == 0) ? pref_mode : 0, e8m0_lut);
        } else {
            r10_detail::w1_ktiled_16r<128>(pb, ps, sb, ss, x_de_ptrs + off, chunk, K,
                                           out_base + off, out_stride, (off == 0) ? pref_mode : 0, e8m0_lut);
        }
        off += chunk;
    }
#else
    (void)pb; (void)ps; (void)sb; (void)ss; (void)x_de_ptrs; (void)cnt; (void)K;
    (void)out_base; (void)out_stride; (void)pref_mode; (void)kc; (void)e8m0_lut;
#endif
}

}  // namespace strata::nemochonk
