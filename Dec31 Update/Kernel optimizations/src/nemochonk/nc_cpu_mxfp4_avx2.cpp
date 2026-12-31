// engine/src/nemochonk/nc_cpu_mxfp4_avx2.cpp - Isolated AVX2+FMA+F16C translation unit for MXFP4 + K-quant CPU experts.
// Compiled ONLY on x86_64 with -mavx2 -mfma -mf16c (/arch:AVX2 on MSVC).
// Zero static initializers, called strictly behind runtime CPUID check (nc_cpu_has_avx2()).
#include "nc_cpu_mxfp4.hpp"
#include "nc_cpu_mxfp4_w1_ktiled.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#endif

namespace strata::nemochonk {

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
namespace {

inline float hsum256_ps_avx2(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline int hsum128_epi32_avx2(__m128i v) noexcept {
    __m128i t = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
}

inline int hsum256_epi32_avx2(__m256i v) noexcept {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return hsum128_epi32_avx2(s);
}

inline float fp16_u16_to_f32_avx2(uint16_t h) noexcept {
#if defined(__F16C__) || defined(_MSC_VER)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
#else
    return nc_dq::fp16_to_f32(h);
#endif
}

inline uint16_t rd_u16_avx2(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline float e8m0_to_f32_avx2(uint8_t e) noexcept {
    if (e == 0) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Returns [sum_lo16, sum_hi16] exact int32 dot products of 32 unsigned bytes u and 32 signed bytes s
inline void dot_u8s8_halves_avx2(__m256i u, __m256i s, int& lo16, int& hi16) noexcept {
    __m256i p16 = _mm256_maddubs_epi16(u, s);
    __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    lo16 = hsum128_epi32_avx2(_mm256_castsi256_si128(p32));
    hi16 = hsum128_epi32_avx2(_mm256_extracti128_si256(p32, 1));
}

inline int dot_u8s8_sum32_avx2(__m256i u, __m256i s) noexcept {
    __m256i p16 = _mm256_maddubs_epi16(u, s);
    __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    return hsum256_epi32_avx2(p32);
}

inline void get_scale_min_k4_avx2(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (uint8_t)((q[j + 4] & 15u) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

}  // namespace
#endif

float nc_mxfp4_dot_f32_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                 const float* x, int K) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m256 total_acc = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const float half_scale = 0.5f * e8m0_to_f32_avx2(e);
        const __m256 vscale = _mm256_set1_ps(half_scale);

        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo_idx = _mm_and_si128(raw, mask_lo);
        const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
        const __m128i lo_q = _mm_shuffle_epi8(lut_2x, lo_idx);
        const __m128i hi_q = _mm_shuffle_epi8(lut_2x, hi_idx);
        const __m128i q0 = _mm_unpacklo_epi8(lo_q, hi_q);
        const __m128i q1 = _mm_unpackhi_epi8(lo_q, hi_q);

        const float* xb = x + (b << 5);
        __m256 blk_acc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), _mm256_loadu_ps(xb + 0));
        blk_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), _mm256_loadu_ps(xb + 8), blk_acc);
        blk_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), _mm256_loadu_ps(xb + 16), blk_acc);
        blk_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), _mm256_loadu_ps(xb + 24), blk_acc);
        total_acc = _mm256_fmadd_ps(blk_acc, vscale, total_acc);
    }
    return hsum256_ps_avx2(total_acc);
#else
    (void)packed_row; (void)scale_row; (void)x; (void)K;
    return 0.0f;
#endif
}

void nc_mxfp4_gemv_4rows_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                   const uint8_t* scale_base,  size_t scale_stride,
                                   const float* x, int K, float out4[4]) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    const uint8_t* p0 = packed_base, *p1 = p0 + packed_stride, *p2 = p1 + packed_stride, *p3 = p2 + packed_stride;
    const uint8_t* s0 = scale_base,  *s1 = s0 + scale_stride,  *s2 = s1 + scale_stride,  *s3 = s2 + scale_stride;

    for (int b = 0; b < n_blocks; ++b) {
        const float* xb = x + (b << 5);
        const __m256 x0 = _mm256_loadu_ps(xb + 0),  x1 = _mm256_loadu_ps(xb + 8);
        const __m256 x2 = _mm256_loadu_ps(xb + 16), x3 = _mm256_loadu_ps(xb + 24);
        auto do_row = [&](const uint8_t* pr, uint8_t e, __m256& acc) {
            if (e == 0) return;
            const __m256 vs = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e));
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + (b << 4)));
            const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
            const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
            const __m128i q0 = _mm_unpacklo_epi8(lo, hi), q1 = _mm_unpackhi_epi8(lo, hi);
            __m256 ba = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), x0);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), x1, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), x2, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), x3, ba);
            acc = _mm256_fmadd_ps(ba, vs, acc);
        };
        do_row(p0, s0[b], acc0); do_row(p1, s1[b], acc1);
        do_row(p2, s2[b], acc2); do_row(p3, s3[b], acc3);
    }
    out4[0] = hsum256_ps_avx2(acc0); out4[1] = hsum256_ps_avx2(acc1);
    out4[2] = hsum256_ps_avx2(acc2); out4[3] = hsum256_ps_avx2(acc3);
#else
    (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride; (void)x; (void)K;
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
#endif
}

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
template <int M>
static inline void mxfp4_2rows_f32_m_avx2(const uint8_t* p0, const uint8_t* s0,
                                          const uint8_t* p1, const uint8_t* s1,
                                          const float* const* x_ptrs, int K,
                                          float* out0, float* out1) noexcept {
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 a0[M], a1[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) { a0[m] = _mm256_setzero_ps(); a1[m] = _mm256_setzero_ps(); }

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e0 = s0[b];
        const uint8_t e1 = s1[b];
        if ((e0 | e1) == 0) continue;
        const int off = b << 5;
        __m256 w00, w01, w02, w03, w10, w11, w12, w13;
        if (e0 != 0) {
            const __m256 vs = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e0));
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + (b << 4)));
            const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
            const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
            const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
            const __m128i q1 = _mm_unpackhi_epi8(lo, hi);
            w00 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vs);
            w01 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), vs);
            w02 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), vs);
            w03 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), vs);
        }
        if (e1 != 0) {
            const __m256 vs = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e1));
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + (b << 4)));
            const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
            const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
            const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
            const __m128i q1 = _mm_unpackhi_epi8(lo, hi);
            w10 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vs);
            w11 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), vs);
            w12 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), vs);
            w13 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), vs);
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float* xb = x_ptrs[m] + off;
            const __m256 x0 = _mm256_loadu_ps(xb + 0);
            const __m256 x1 = _mm256_loadu_ps(xb + 8);
            const __m256 x2 = _mm256_loadu_ps(xb + 16);
            const __m256 x3 = _mm256_loadu_ps(xb + 24);
            if (e0 != 0) {
                a0[m] = _mm256_fmadd_ps(w00, x0, a0[m]);
                a0[m] = _mm256_fmadd_ps(w01, x1, a0[m]);
                a0[m] = _mm256_fmadd_ps(w02, x2, a0[m]);
                a0[m] = _mm256_fmadd_ps(w03, x3, a0[m]);
            }
            if (e1 != 0) {
                a1[m] = _mm256_fmadd_ps(w10, x0, a1[m]);
                a1[m] = _mm256_fmadd_ps(w11, x1, a1[m]);
                a1[m] = _mm256_fmadd_ps(w12, x2, a1[m]);
                a1[m] = _mm256_fmadd_ps(w13, x3, a1[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        out0[m] = hsum256_ps_avx2(a0[m]);
        out1[m] = hsum256_ps_avx2(a1[m]);
    }
}
#endif

void nc_mxfp4_2rows_multi_tok_avx2_impl(const uint8_t* w_p0, const uint8_t* w_s0,
                                        const uint8_t* w_p1, const uint8_t* w_s1,
                                        const float* const* x_ptrs, int cnt, int K,
                                        float* out0, float* out1) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    switch (cnt) {
        case 1: mxfp4_2rows_f32_m_avx2<1>(w_p0, w_s0, w_p1, w_s1, x_ptrs, K, out0, out1); break;
        case 2: mxfp4_2rows_f32_m_avx2<2>(w_p0, w_s0, w_p1, w_s1, x_ptrs, K, out0, out1); break;
        case 3: mxfp4_2rows_f32_m_avx2<3>(w_p0, w_s0, w_p1, w_s1, x_ptrs, K, out0, out1); break;
        case 4: mxfp4_2rows_f32_m_avx2<4>(w_p0, w_s0, w_p1, w_s1, x_ptrs, K, out0, out1); break;
        default:
            nc_mxfp4_row_multi_tok_avx2_impl(w_p0, w_s0, x_ptrs, cnt, K, out0);
            nc_mxfp4_row_multi_tok_avx2_impl(w_p1, w_s1, x_ptrs, cnt, K, out1);
            break;
    }
#else
    (void)w_p0; (void)w_s0; (void)w_p1; (void)w_s1; (void)x_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) { out0[m] = 0.0f; out1[m] = 0.0f; }
#endif
}

void nc_mxfp4_row_multi_tok_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                      const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc[8];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const __m256 vs = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
        const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
        const __m128i q1 = _mm_unpackhi_epi8(lo, hi);

        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vs);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), vs);
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), vs);
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), vs);

        const int off = b << 5;
        for (int m = 0; m < cnt; ++m) {
            const float* xb = x_ptrs[m] + off;
            __m256 a = acc[m];
            a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0),  a);
            a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8),  a);
            a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), a);
            a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), a);
            acc[m] = a;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = hsum256_ps_avx2(acc[m]);
#else
    (void)packed_row; (void)scale_row; (void)x_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
template <int M>
static inline void mxfp4_dot_q8_m_avx2(const uint8_t* packed_row, const uint8_t* scale_row,
                                       const NcCpuActQ8_1* const* act_ptrs, int cnt, int K, float* out_m) noexcept {
    const int n_blocks = K >> 5;
    const __m256i lut_2x = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12));
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);

    __m256 acc[M];
    for (int j = 0; j < M; ++j) acc[j] = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        bool any_nz = false;
        for (int j = 0; j < M; ++j) {
            if (j >= cnt) break;
            if (act_ptrs[j][b].d != 0.0f) { any_nz = true; break; }
        }
        if (!any_nz) continue;
        const float sw = 0.5f * e8m0_to_f32_avx2(e);
        const __m256i raw = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4))));
        const __m256i pair = _mm256_or_si256(raw, _mm256_slli_epi16(raw, 4));
        const __m256i w = _mm256_shuffle_epi8(lut_2x, _mm256_and_si256(pair, mask_lo));
        const __m256i w_abs = _mm256_abs_epi8(w);

        for (int j = 0; j < M; ++j) {
            if (j >= cnt) break;
            const NcCpuActQ8_1& a = act_ptrs[j][b];
            const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs));
            const __m256i h = _mm256_maddubs_epi16(w_abs, _mm256_sign_epi8(q, w));
            const __m256i d32 = _mm256_madd_epi16(h, ones16);
            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), _mm256_set1_ps(sw * a.d), acc[j]);
        }
    }
    for (int j = 0; j < cnt; ++j) out_m[j] = hsum256_ps_avx2(acc[j]);
}
#endif

void nc_mxfp4_row_multi_tok_q8_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                         const NcCpuActQ8_1* const* act_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    if (cnt == 1)      mxfp4_dot_q8_m_avx2<1>(packed_row, scale_row, act_ptrs, 1, K, out_m);
    else if (cnt == 2) mxfp4_dot_q8_m_avx2<2>(packed_row, scale_row, act_ptrs, 2, K, out_m);
    else if (cnt == 3) mxfp4_dot_q8_m_avx2<3>(packed_row, scale_row, act_ptrs, 3, K, out_m);
    else if (cnt == 4) mxfp4_dot_q8_m_avx2<4>(packed_row, scale_row, act_ptrs, 4, K, out_m);
    else               mxfp4_dot_q8_m_avx2<8>(packed_row, scale_row, act_ptrs, cnt, K, out_m);
#else
    (void)packed_row; (void)scale_row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
template <int M>
static inline void mxfp4_2rows_q8_m_avx2(const uint8_t* w_p0, const uint8_t* w_s0,
                                         const uint8_t* w_p1, const uint8_t* w_s1,
                                         const NcCpuActQ8_1* const* act_ptrs, int K,
                                         float* out0, float* out1) noexcept {
    const int n_blocks = K >> 5;
    const __m256i lut_2x = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12));
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);

    __m256 acc0[M], acc1[M];
    for (int j = 0; j < M; ++j) {
        acc0[j] = _mm256_setzero_ps();
        acc1[j] = _mm256_setzero_ps();
    }

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e0 = w_s0[b];
        const uint8_t e1 = w_s1[b];
        if ((e0 | e1) == 0) continue;
        bool any_nz = false;
        for (int j = 0; j < M; ++j) {
            if (act_ptrs[j][b].d != 0.0f) { any_nz = true; break; }
        }
        if (!any_nz) continue;

        __m256i w0 = _mm256_setzero_si256(), w0_abs = _mm256_setzero_si256();
        __m256i w1 = _mm256_setzero_si256(), w1_abs = _mm256_setzero_si256();
        float sw0 = 0.0f, sw1 = 0.0f;
        if (e0 != 0) {
            sw0 = 0.5f * e8m0_to_f32_avx2(e0);
            const __m256i raw0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w_p0 + (b << 4))));
            const __m256i pair0 = _mm256_or_si256(raw0, _mm256_slli_epi16(raw0, 4));
            w0 = _mm256_shuffle_epi8(lut_2x, _mm256_and_si256(pair0, mask_lo));
            w0_abs = _mm256_abs_epi8(w0);
        }
        if (e1 != 0) {
            sw1 = 0.5f * e8m0_to_f32_avx2(e1);
            const __m256i raw1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w_p1 + (b << 4))));
            const __m256i pair1 = _mm256_or_si256(raw1, _mm256_slli_epi16(raw1, 4));
            w1 = _mm256_shuffle_epi8(lut_2x, _mm256_and_si256(pair1, mask_lo));
            w1_abs = _mm256_abs_epi8(w1);
        }

        for (int j = 0; j < M; ++j) {
            const NcCpuActQ8_1& a = act_ptrs[j][b];
            const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs));
            const float ad = a.d;
            if (e0 != 0) {
                const __m256i h0 = _mm256_maddubs_epi16(w0_abs, _mm256_sign_epi8(q, w0));
                const __m256i d0 = _mm256_madd_epi16(h0, ones16);
                acc0[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(sw0 * ad), acc0[j]);
            }
            if (e1 != 0) {
                const __m256i h1 = _mm256_maddubs_epi16(w1_abs, _mm256_sign_epi8(q, w1));
                const __m256i d1 = _mm256_madd_epi16(h1, ones16);
                acc1[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(sw1 * ad), acc1[j]);
            }
        }
    }
    for (int j = 0; j < M; ++j) {
        out0[j] = hsum256_ps_avx2(acc0[j]);
        out1[j] = hsum256_ps_avx2(acc1[j]);
    }
}
#endif

void nc_mxfp4_2rows_multi_tok_q8_avx2_impl(const uint8_t* w_p0, const uint8_t* w_s0,
                                           const uint8_t* w_p1, const uint8_t* w_s1,
                                           const NcCpuActQ8_1* const* act_ptrs, int cnt, int K,
                                           float* out0, float* out1) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    switch (cnt) {
        case 1: mxfp4_2rows_q8_m_avx2<1>(w_p0, w_s0, w_p1, w_s1, act_ptrs, K, out0, out1); break;
        case 2: mxfp4_2rows_q8_m_avx2<2>(w_p0, w_s0, w_p1, w_s1, act_ptrs, K, out0, out1); break;
        case 3: mxfp4_2rows_q8_m_avx2<3>(w_p0, w_s0, w_p1, w_s1, act_ptrs, K, out0, out1); break;
        case 4: mxfp4_2rows_q8_m_avx2<4>(w_p0, w_s0, w_p1, w_s1, act_ptrs, K, out0, out1); break;
        case 5:
            mxfp4_2rows_q8_m_avx2<4>(w_p0, w_s0, w_p1, w_s1, act_ptrs, K, out0, out1);
            mxfp4_2rows_q8_m_avx2<1>(w_p0, w_s0, w_p1, w_s1, act_ptrs + 4, K, out0 + 4, out1 + 4);
            break;
        case 6:
            mxfp4_2rows_q8_m_avx2<4>(w_p0, w_s0, w_p1, w_s1, act_ptrs, K, out0, out1);
            mxfp4_2rows_q8_m_avx2<2>(w_p0, w_s0, w_p1, w_s1, act_ptrs + 4, K, out0 + 4, out1 + 4);
            break;
        case 7:
            mxfp4_2rows_q8_m_avx2<4>(w_p0, w_s0, w_p1, w_s1, act_ptrs, K, out0, out1);
            mxfp4_2rows_q8_m_avx2<3>(w_p0, w_s0, w_p1, w_s1, act_ptrs + 4, K, out0 + 4, out1 + 4);
            break;
        default:
            mxfp4_2rows_q8_m_avx2<4>(w_p0, w_s0, w_p1, w_s1, act_ptrs, K, out0, out1);
            mxfp4_2rows_q8_m_avx2<4>(w_p0, w_s0, w_p1, w_s1, act_ptrs + 4, K, out0 + 4, out1 + 4);
            break;
    }
#else
    (void)w_p0; (void)w_s0; (void)w_p1; (void)w_s1; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) { out0[m] = 0.0f; out1[m] = 0.0f; }
#endif
}

void nc_mxfp4_gemv_4rows_q8_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                      const uint8_t* scale_base,  size_t scale_stride,
                                      const NcCpuActQ8_1* act, int K, float out4[4]) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m256i lut_2x = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12));
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    const uint8_t* p0 = packed_base, *p1 = p0 + packed_stride, *p2 = p1 + packed_stride, *p3 = p2 + packed_stride;
    const uint8_t* s0 = scale_base,  *s1 = s0 + scale_stride,  *s2 = s1 + scale_stride,  *s3 = s2 + scale_stride;

    for (int b = 0; b < n_blocks; ++b) {
        const NcCpuActQ8_1& a = act[b];
        if (a.d == 0.0f) continue;
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs));
        const float ad = a.d;
        auto do_row = [&](const uint8_t* pr, uint8_t e, __m256& acc) {
            if (e == 0) return;
            const __m256i raw = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + (b << 4))));
            const __m256i pair = _mm256_or_si256(raw, _mm256_slli_epi16(raw, 4));
            const __m256i w = _mm256_shuffle_epi8(lut_2x, _mm256_and_si256(pair, mask_lo));
            const __m256i h = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(q, w));
            const __m256i d32 = _mm256_madd_epi16(h, ones16);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e) * ad), acc);
        };
        do_row(p0, s0[b], acc0); do_row(p1, s1[b], acc1);
        do_row(p2, s2[b], acc2); do_row(p3, s3[b], acc3);
    }
    out4[0] = hsum256_ps_avx2(acc0); out4[1] = hsum256_ps_avx2(acc1);
    out4[2] = hsum256_ps_avx2(acc2); out4[3] = hsum256_ps_avx2(acc3);
#else
    (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride; (void)act; (void)K;
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
#endif
}

void nc_mxfp4_col_axpy_avx2_impl(const uint8_t* col_packed, const uint8_t* blk_scale,
                                 float h_scaled, float* acc, int L) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_chunks = L >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256 v_hh = _mm256_set1_ps(0.5f * h_scaled);

    for (int c = 0; c < n_chunks; ++c) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(col_packed + (c << 4)));
        const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
        const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
        const __m128i q1 = _mm_unpackhi_epi8(lo, hi);

        const __m128i s_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_scale + (c << 5)));
        const __m128i s_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_scale + (c << 5) + 16));

        float* dst = acc + (c << 5);
        auto do8 = [&](__m128i q_vec, __m128i s_vec, int off) {
            const __m256 wf = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_vec)), v_hh);
            const __m256 sf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(s_vec), 23));
            _mm256_storeu_ps(dst + off, _mm256_fmadd_ps(wf, sf, _mm256_loadu_ps(dst + off)));
        };
        do8(q0, s_lo, 0);
        do8(_mm_srli_si128(q0, 8), _mm_srli_si128(s_lo, 8), 8);
        do8(q1, s_hi, 16);
        do8(_mm_srli_si128(q1, 8), _mm_srli_si128(s_hi, 8), 24);
    }
#else
    (void)col_packed; (void)blk_scale; (void)h_scaled; (void)acc; (void)L;
#endif
}

void nc_mxfp4_col_axpy_multi_avx2_impl(const uint8_t* col_packed, const uint8_t* blk_scale,
                                       const float* h_scaled, float* const* acc_ptrs,
                                       int n_act, int L) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_chunks = L >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    for (int c = 0; c < n_chunks; ++c) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(col_packed + (c << 4)));
        const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
        const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
        const __m128i q1 = _mm_unpackhi_epi8(lo, hi);

        const __m128i s_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_scale + (c << 5)));
        const __m128i s_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_scale + (c << 5) + 16));

        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)),
                                        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(s_lo), 23)));
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))),
                                        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(s_lo, 8)), 23)));
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)),
                                        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(s_hi), 23)));
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))),
                                        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(s_hi, 8)), 23)));

        const int off = c << 5;
        for (int m = 0; m < n_act; ++m) {
            const __m256 vh = _mm256_set1_ps(0.5f * h_scaled[m]);
            float* dst = acc_ptrs[m] + off;
            _mm256_storeu_ps(dst +  0, _mm256_fmadd_ps(w0, vh, _mm256_loadu_ps(dst +  0)));
            _mm256_storeu_ps(dst +  8, _mm256_fmadd_ps(w1, vh, _mm256_loadu_ps(dst +  8)));
            _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(w2, vh, _mm256_loadu_ps(dst + 16)));
            _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(w3, vh, _mm256_loadu_ps(dst + 24)));
        }
    }
#else
    (void)col_packed; (void)blk_scale; (void)h_scaled; (void)acc_ptrs; (void)n_act; (void)L;
#endif
}

// ============================================================================
// Fast AVX2+FMA+F16C K-Quant CPU Activation Quantizer & Multi-Token Row Dots
// ============================================================================

void nc_quant_f32_to_q8_1_avx2_impl(const float* x, NcCpuActQ8_1* out, int K) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 5;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vmax127 = _mm256_set1_ps(127.0f);
    const __m256 vmin127 = _mm256_set1_ps(-127.0f);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 5);
        __m256 v0 = _mm256_loadu_ps(xb + 0),  v1 = _mm256_loadu_ps(xb + 8);
        __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
        __m256 mx = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v0, absmask), _mm256_and_ps(v1, absmask)),
                                  _mm256_max_ps(_mm256_and_ps(v2, absmask), _mm256_and_ps(v3, absmask)));
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0x4E));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0xB1));
        const float amax = _mm_cvtss_f32(m128);
        if (amax < 1e-30f) {
            out[b].d = 0.0f;
            out[b].s = 0.0f;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[b].qs), _mm256_setzero_si256());
            continue;
        }
        const float d = amax / 127.0f;
        const __m256 vid = _mm256_set1_ps(127.0f / amax);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v0, vid))));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v1, vid))));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v2, vid))));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v3, vid))));
        int sum_q = hsum256_epi32_avx2(_mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
        // Pack 4 x 8 int32 -> 32 int8 in linear lane order
        __m128i p01 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        __m128i p23 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        __m128i p45 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
        __m128i p67 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 0),  _mm_packs_epi16(p01, p23));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 16), _mm_packs_epi16(p45, p67));
        out[b].d = d;
        out[b].s = d * (float)sum_q;
    }
#else
    (void)x; (void)out; (void)K;
#endif
}

void nc_q4k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 144u;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p));
        const float dmin = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 2));
        const uint8_t* sc = p + 4;
        const uint8_t* qs = p + 16;

        __m256i wv[8];
        float ds[8], mn[8];
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_avx2(2 * g,     sc, sc0, m0);
            get_scale_min_k4_avx2(2 * g + 1, sc, sc1, m1);
            ds[2 * g]     = d * (float)sc0; mn[2 * g]     = dmin * (float)m0;
            ds[2 * g + 1] = d * (float)sc1; mn[2 * g + 1] = dmin * (float)m1;
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * g));
            wv[2 * g]     = _mm256_and_si256(raw, m4);
            wv[2 * g + 1] = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
        }
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int j = 0; j < 8; ++j) {
                int dot = dot_u8s8_sum32_avx2(wv[j], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[j].qs)));
                s += (ds[j] * a[j].d) * (float)dot - mn[j] * a[j].s;
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q5k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m1 = _mm256_set1_epi8(0x01);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 176u;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p));
        const float dmin = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 2));
        const uint8_t* sc = p + 4;
        const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
        const uint8_t* qs = p + 48;

        __m256i wv[8];
        float ds[8], mn[8];
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0, m0, sc1, m1v;
            get_scale_min_k4_avx2(2 * g,     sc, sc0, m0);
            get_scale_min_k4_avx2(2 * g + 1, sc, sc1, m1v);
            ds[2 * g]     = d * (float)sc0; mn[2 * g]     = dmin * (float)m0;
            ds[2 * g + 1] = d * (float)sc1; mn[2 * g + 1] = dmin * (float)m1v;
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * g));
            __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2 * g), m1), 4);
            __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2 * g + 1), m1), 4);
            wv[2 * g]     = _mm256_or_si256(_mm256_and_si256(raw, m4), h0);
            wv[2 * g + 1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m4), h1);
        }
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int j = 0; j < 8; ++j) {
                int dot = dot_u8s8_sum32_avx2(wv[j], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[j].qs)));
                s += (ds[j] * a[j].d) * (float)dot - mn[j] * a[j].s;
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q6k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m3 = _mm256_set1_epi8(0x03);
    const __m256i bias = _mm256_set1_epi8(32);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 210u;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 208));
        const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);

        __m256i qv[8], av[8];
        for (int n = 0; n < 2; ++n) {
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64 * n));
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64 * n + 32));
            const __m256i qh  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 128 + 32 * n));
            qv[4 * n + 0] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql0, m4),
                _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4)), bias);
            qv[4 * n + 1] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql1, m4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m3), 4)), bias);
            qv[4 * n + 2] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m3), 4)), bias);
            qv[4 * n + 3] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m3), 4)), bias);
        }
        for (int b = 0; b < 8; ++b) av[b] = _mm256_abs_epi8(qv[b]);

        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int b = 0; b < 8; ++b) {
                __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
                int lo16, hi16;
                dot_u8s8_halves_avx2(av[b], _mm256_sign_epi8(aq, qv[b]), lo16, hi16);
                s += (d * a[b].d) * (float)((int)sc[2 * b] * lo16 + (int)sc[2 * b + 1] * hi16);
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q3k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m3 = _mm256_set1_epi8(0x03);
    const __m256i m1 = _mm256_set1_epi8(0x01);
    const __m256i four = _mm256_set1_epi8(4);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 110u;
        const __m256i hm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const uint8_t* sc_raw = p + 96;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 108));
        int sc[16];
        for (int t = 0; t < 16; ++t) {
            const int lo4 = (t < 8) ? (sc_raw[t] & 15) : (sc_raw[t - 8] >> 4);
            const int hi2 = (sc_raw[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
            sc[t] = (lo4 | (hi2 << 4)) - 32;
        }
        __m256i qv[8], av[8];
        for (int n = 0; n < 2; ++n) {
            const __m256i qs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32 + 32 * n));
            for (int k = 0; k < 4; ++k) {
                __m256i lo2 = _mm256_and_si256(_mm256_srli_epi16(qs, 2 * k), m3);
                __m256i hb  = _mm256_and_si256(_mm256_srli_epi16(hm, 4 * n + k), m1);
                __m256i sub = _mm256_slli_epi16(_mm256_xor_si256(hb, m1), 2); // 0 if hb==1, 4 if hb==0
                qv[4 * n + k] = _mm256_sub_epi8(lo2, _mm256_and_si256(sub, four));
                av[4 * n + k] = _mm256_abs_epi8(qv[4 * n + k]);
            }
        }
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int b = 0; b < 8; ++b) {
                __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
                int lo16, hi16;
                dot_u8s8_halves_avx2(av[b], _mm256_sign_epi8(aq, qv[b]), lo16, hi16);
                s += (d * a[b].d) * (float)(sc[2 * b] * lo16 + sc[2 * b + 1] * hi16);
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q8_0_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                     int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 5;
    float acc[8] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t)b * 34u;
        const float dw = fp16_u16_to_f32_avx2(rd_u16_avx2(p));
        const __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2));
        const __m256i aw = _mm256_abs_epi8(qw);
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1& a = act_ptrs[m][b];
            __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs));
            int dot = dot_u8s8_sum32_avx2(aw, _mm256_sign_epi8(aq, qw));
            acc[m] += (dw * a.d) * (float)dot;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}


// ============================================================================
// Round 2 Broadwell AVX2+FMA MXFP4 Kernels (zero AVX-512, zero stack spills!)
// - kE8M0_full[256] L1-resident table (0 p5 uops via vbroadcastss mem32!)
// - Pre-deinterleaved x_de / q8_de (eliminates vpunpcklbw/hbw on every 32w!)
// - 100% lossless F32 (cos=1.00000000): 4x1 (+47%), 2x2_ba (+52%), 1x3_ba (+35%), 1x4_ba (+25%)
// - 64-weight 256-bit Q8_1 (cos=0.999993): parallel lut_a/lut_s, 0 spills (+40-45%)
// - Batched 4-col/2-col sparse W2 col_axpy with hoisted blk_scale (+47-71%)
// ============================================================================

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
namespace {

alignas(64) constexpr float kE8M0Full[256] = {
    0.0f,
    0x1p-126f, 0x1p-125f, 0x1p-124f, 0x1p-123f, 0x1p-122f, 0x1p-121f, 0x1p-120f,
    0x1p-119f, 0x1p-118f, 0x1p-117f, 0x1p-116f, 0x1p-115f, 0x1p-114f, 0x1p-113f, 0x1p-112f,
    0x1p-111f, 0x1p-110f, 0x1p-109f, 0x1p-108f, 0x1p-107f, 0x1p-106f, 0x1p-105f, 0x1p-104f,
    0x1p-103f, 0x1p-102f, 0x1p-101f, 0x1p-100f, 0x1p-99f,  0x1p-98f,  0x1p-97f,  0x1p-96f,
    0x1p-95f,  0x1p-94f,  0x1p-93f,  0x1p-92f,  0x1p-91f,  0x1p-90f,  0x1p-89f,  0x1p-88f,
    0x1p-87f,  0x1p-86f,  0x1p-85f,  0x1p-84f,  0x1p-83f,  0x1p-82f,  0x1p-81f,  0x1p-80f,
    0x1p-79f,  0x1p-78f,  0x1p-77f,  0x1p-76f,  0x1p-75f,  0x1p-74f,  0x1p-73f,  0x1p-72f,
    0x1p-71f,  0x1p-70f,  0x1p-69f,  0x1p-68f,  0x1p-67f,  0x1p-66f,  0x1p-65f,  0x1p-64f,
    0x1p-63f,  0x1p-62f,  0x1p-61f,  0x1p-60f,  0x1p-59f,  0x1p-58f,  0x1p-57f,  0x1p-56f,
    0x1p-55f,  0x1p-54f,  0x1p-53f,  0x1p-52f,  0x1p-51f,  0x1p-50f,  0x1p-49f,  0x1p-48f,
    0x1p-47f,  0x1p-46f,  0x1p-45f,  0x1p-44f,  0x1p-43f,  0x1p-42f,  0x1p-41f,  0x1p-40f,
    0x1p-39f,  0x1p-38f,  0x1p-37f,  0x1p-36f,  0x1p-35f,  0x1p-34f,  0x1p-33f,  0x1p-32f,
    0x1p-31f,  0x1p-30f,  0x1p-29f,  0x1p-28f,  0x1p-27f,  0x1p-26f,  0x1p-25f,  0x1p-24f,
    0x1p-23f,  0x1p-22f,  0x1p-21f,  0x1p-20f,  0x1p-19f,  0x1p-18f,  0x1p-17f,  0x1p-16f,
    0x1p-15f,  0x1p-14f,  0x1p-13f,  0x1p-12f,  0x1p-11f,  0x1p-10f,  0x1p-9f,   0x1p-8f,
    0x1p-7f,   0x1p-6f,   0x1p-5f,   0x1p-4f,   0x1p-3f,   0x1p-2f,   0x1p-1f,   0x1p0f,
    0x1p1f,    0x1p2f,    0x1p3f,    0x1p4f,    0x1p5f,    0x1p6f,    0x1p7f,    0x1p8f,
    0x1p9f,    0x1p10f,   0x1p11f,   0x1p12f,   0x1p13f,   0x1p14f,   0x1p15f,   0x1p16f,
    0x1p17f,   0x1p18f,   0x1p19f,   0x1p20f,   0x1p21f,   0x1p22f,   0x1p23f,   0x1p24f,
    0x1p25f,   0x1p26f,   0x1p27f,   0x1p28f,   0x1p29f,   0x1p30f,   0x1p31f,   0x1p32f,
    0x1p33f,   0x1p34f,   0x1p35f,   0x1p36f,   0x1p37f,   0x1p38f,   0x1p39f,   0x1p40f,
    0x1p41f,   0x1p42f,   0x1p43f,   0x1p44f,   0x1p45f,   0x1p46f,   0x1p47f,   0x1p48f,
    0x1p49f,   0x1p50f,   0x1p51f,   0x1p52f,   0x1p53f,   0x1p54f,   0x1p55f,   0x1p56f,
    0x1p57f,   0x1p58f,   0x1p59f,   0x1p60f,   0x1p61f,   0x1p62f,   0x1p63f,   0x1p64f,
    0x1p65f,   0x1p66f,   0x1p67f,   0x1p68f,   0x1p69f,   0x1p70f,   0x1p71f,   0x1p72f,
    0x1p73f,   0x1p74f,   0x1p75f,   0x1p76f,   0x1p77f,   0x1p78f,   0x1p79f,   0x1p80f,
    0x1p81f,   0x1p82f,   0x1p83f,   0x1p84f,   0x1p85f,   0x1p86f,   0x1p87f,   0x1p88f,
    0x1p89f,   0x1p90f,   0x1p91f,   0x1p92f,   0x1p93f,   0x1p94f,   0x1p95f,   0x1p96f,
    0x1p97f,   0x1p98f,   0x1p99f,   0x1p100f,  0x1p101f,  0x1p102f,  0x1p103f,  0x1p104f,
    0x1p105f,  0x1p106f,  0x1p107f,  0x1p108f,  0x1p109f,  0x1p110f,  0x1p111f,  0x1p112f,
    0x1p113f,  0x1p114f,  0x1p115f,  0x1p116f,  0x1p117f,  0x1p118f,  0x1p119f,  0x1p120f,
    0x1p121f,  0x1p122f,  0x1p123f,  0x1p124f,  0x1p125f,  0x1p126f,  0x1p127f,  0.0f
};

static inline void prefetch_row_hint(const uint8_t* p, size_t bytes, int mode) noexcept {
    if (mode == 0) return;
    // LFB-safe: 2 cachelines per row (avoids overflowing Broadwell's 10-entry LFB when prefetching 2-4 rows!)
    const size_t half = (bytes >= 256) ? (bytes >> 1) : bytes;
    if (mode == 1) {
        _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
        if (bytes >= 256) _mm_prefetch(reinterpret_cast<const char*>(p + half), _MM_HINT_T0);
    } else if (mode == 2) {
        _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T1);
        if (bytes >= 256) _mm_prefetch(reinterpret_cast<const char*>(p + half), _MM_HINT_T1);
    } else {
        _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_NTA);
    }
}

template <int R, int M>
static inline void f32_RM_lut2x_ba_tbl_avx2(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                            const float* const* xde_ptrs, int K, float out[R][M]) noexcept {
    const int nb = K >> 5;
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    __m256 acc[R][M];
    for (int r = 0; r < R; ++r)
        for (int m = 0; m < M; ++m) acc[r][m] = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const int off = b << 4;
        const int xoff = b << 5;
        __m256 ba[R][M];
        for (int r = 0; r < R; ++r)
            for (int m = 0; m < M; ++m) ba[r][m] = _mm256_setzero_ps();
        __m128i lo_b[R], hi_b[R];
        for (int r = 0; r < R; ++r) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb + (size_t)r * ps + off));
            lo_b[r] = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo));
            hi_b[r] = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo));
        }
        auto step_q = [&](int qx, bool is_hi_vec, bool is_hi_half) {
            __m256 wq[R];
            for (int r = 0; r < R; ++r) {
                const __m128i src = is_hi_vec ? hi_b[r] : lo_b[r];
                const __m128i u = is_hi_half ? _mm_srli_si128(src, 8) : src;
                wq[r] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(u));
            }
            for (int m = 0; m < M; ++m) {
                const __m256 xv = _mm256_loadu_ps(xde_ptrs[m] + xoff + qx);
                for (int r = 0; r < R; ++r) ba[r][m] = _mm256_fmadd_ps(wq[r], xv, ba[r][m]);
            }
        };
        step_q(0,  false, false);
        step_q(8,  false, true);
        step_q(16, true,  false);
        step_q(24, true,  true);
        for (int r = 0; r < R; ++r) {
            const __m256 vs = _mm256_broadcast_ss(&kE8M0Full[sb[(size_t)r * ss + b]]);
            for (int m = 0; m < M; ++m) acc[r][m] = _mm256_fmadd_ps(ba[r][m], vs, acc[r][m]);
        }
    }
    for (int r = 0; r < R; ++r)
        for (int m = 0; m < M; ++m) out[r][m] = 0.5f * hsum256_ps_avx2(acc[r][m]);
}

template <int R, int M>
static inline void q8_RM_64w_tbl_avx2(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                      const NcCpuActQ8_1* const* act_de, int K, float out[R][M]) noexcept {
    const int nb2 = K >> 6;
    const __m256i lut_s = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12));
    const __m256i lut_a = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0,1,2,3,4,6,8,12, 0, 1, 2, 3, 4, 6, 8, 12));
    const __m256i mlo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[R][M];
    for (int r = 0; r < R; ++r)
        for (int m = 0; m < M; ++m) acc[r][m] = _mm256_setzero_ps();

    for (int b2 = 0; b2 < nb2; ++b2) {
        const int b = b2 << 1;
        const int off = b2 << 5;
        __m256i wls[R], wla[R], whs[R], wha[R];
        const __m256i ones8 = _mm256_set1_epi8(1);
        for (int r = 0; r < R; ++r) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + (size_t)r * ps + off));
            const __m256i ilo = _mm256_and_si256(raw, mlo);
            const __m256i ihi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mlo);
            wls[r] = _mm256_shuffle_epi8(lut_s, ilo);
            wla[r] = _mm256_shuffle_epi8(lut_a, ilo);
            whs[r] = (R <= 2) ? _mm256_or_si256(raw, ones8) : _mm256_shuffle_epi8(lut_s, ihi);
            wha[r] = _mm256_shuffle_epi8(lut_a, ihi);
        }
        for (int m = 0; m < M; ++m) {
            const NcCpuActQ8_1& a0 = act_de[m][b];
            const NcCpuActQ8_1& a1 = act_de[m][b + 1];
            const __m256i ql = _mm256_set_m128i(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(a1.qs)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(a0.qs)));
            const __m256i qh = _mm256_set_m128i(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(a1.qs + 16)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(a0.qs + 16)));
            const __m256 vad = (R <= 2)
                ? _mm256_blend_ps(_mm256_broadcast_ss(&a0.d), _mm256_broadcast_ss(&a1.d), 0xF0)
                : _mm256_set_m128(_mm_broadcast_ss(&a1.d), _mm_broadcast_ss(&a0.d));
            for (int r = 0; r < R; ++r) {
                const uint8_t e0 = sb[(size_t)r * ss + b];
                const uint8_t e1 = sb[(size_t)r * ss + b + 1];
                const __m256 vsw = (R <= 2)
                    ? _mm256_blend_ps(_mm256_broadcast_ss(&kE8M0Full[e0]), _mm256_broadcast_ss(&kE8M0Full[e1]), 0xF0)
                    : _mm256_set_m128(_mm_broadcast_ss(&kE8M0Full[e1]), _mm_broadcast_ss(&kE8M0Full[e0]));
                const __m256i h_lo = _mm256_maddubs_epi16(wla[r], _mm256_sign_epi8(ql, wls[r]));
                const __m256i h_hi = _mm256_maddubs_epi16(wha[r], _mm256_sign_epi8(qh, whs[r]));
                const __m256i d32 = _mm256_madd_epi16(_mm256_adds_epi16(h_lo, h_hi), ones16);
                acc[r][m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), _mm256_mul_ps(vsw, vad), acc[r][m]);
            }
        }
    }
    if ((K & 32) != 0) {
        const int b = nb2 << 1;
        const int off = b << 4;
        const __m128i lut_s128 = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
        const __m128i lut_a128 = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0, 1, 2, 3, 4, 6, 8, 12);
        const __m128i mlo128 = _mm_set1_epi8(0x0F);
        const __m128i ones16_128 = _mm_set1_epi16(1);
        for (int r = 0; r < R; ++r) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb + (size_t)r * ps + off));
            const __m128i ilo = _mm_and_si128(raw, mlo128);
            const __m128i ihi = _mm_and_si128(_mm_srli_epi16(raw, 4), mlo128);
            const __m128i ws_l = _mm_shuffle_epi8(lut_s128, ilo), wa_l = _mm_shuffle_epi8(lut_a128, ilo);
            const __m128i ws_h = _mm_shuffle_epi8(lut_s128, ihi), wa_h = _mm_shuffle_epi8(lut_a128, ihi);
            const float sw = kE8M0Full[sb[(size_t)r * ss + b]];
            for (int m = 0; m < M; ++m) {
                const NcCpuActQ8_1& a = act_de[m][b];
                const __m128i ql = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a.qs));
                const __m128i qh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a.qs + 16));
                const __m128i h_l = _mm_maddubs_epi16(wa_l, _mm_sign_epi8(ql, ws_l));
                const __m128i h_h = _mm_maddubs_epi16(wa_h, _mm_sign_epi8(qh, ws_h));
                const __m128i d32 = _mm_madd_epi16(_mm_adds_epi16(h_l, h_h), ones16_128);
                const __m128 f = _mm_mul_ps(_mm_cvtepi32_ps(d32), _mm_set1_ps(sw * a.d));
                acc[r][m] = _mm256_add_ps(acc[r][m], _mm256_castps128_ps256(f));
            }
        }
    }
    for (int r = 0; r < R; ++r)
        for (int m = 0; m < M; ++m) out[r][m] = 0.5f * hsum256_ps_avx2(acc[r][m]);
}

}  // namespace
#endif

void nc_deinterleave_f32_avx2_impl(const float* x, float* x_de, int K) noexcept {
#if defined(__AVX2__)
    const int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        const float* s = x + (b << 5);
        float* d = x_de + (b << 5);
        // 4 x 8 floats -> 2 x 16 floats (even then odd)
        const __m256 a0 = _mm256_loadu_ps(s + 0);   // 0,1,2,3 | 4,5,6,7
        const __m256 a1 = _mm256_loadu_ps(s + 8);   // 8,9,10,11 | 12,13,14,15
        const __m256 a2 = _mm256_loadu_ps(s + 16);  // 16..23
        const __m256 a3 = _mm256_loadu_ps(s + 24);  // 24..31
        // shuf_ps picks [0,2] from first, [0,2] from second per 128-bit lane
        const __m256 e01 = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(a0, a1, 0x88),
            _mm256_setr_epi32(0,1,4,5,2,3,6,7)); // 0,2,4,6,8,10,12,14
        const __m256 o01 = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(a0, a1, 0xDD),
            _mm256_setr_epi32(0,1,4,5,2,3,6,7)); // 1,3,5,7,9,11,13,15
        const __m256 e23 = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(a2, a3, 0x88),
            _mm256_setr_epi32(0,1,4,5,2,3,6,7)); // 16,18,...,30
        const __m256 o23 = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(a2, a3, 0xDD),
            _mm256_setr_epi32(0,1,4,5,2,3,6,7)); // 17,19,...,31
        _mm256_storeu_ps(d + 0,  e01);
        _mm256_storeu_ps(d + 8,  e23);
        _mm256_storeu_ps(d + 16, o01);
        _mm256_storeu_ps(d + 24, o23);
    }
#else
    for (int b = 0; b < (K >> 5); ++b) {
        const float* s = x + (b << 5); float* d = x_de + (b << 5);
        for (int j = 0; j < 16; ++j) { d[j] = s[2*j]; d[16+j] = s[2*j+1]; }
    }
#endif
}

void nc_deinterleave_u8_block32_avx2_impl(const uint8_t* s, uint8_t* s_de, int L) noexcept {
#if defined(__AVX2__)
    const __m128i idx = _mm_setr_epi8(0,2,4,6,8,10,12,14, 1,3,5,7,9,11,13,15);
    const int nc = L >> 5;
    for (int c = 0; c < nc; ++c) {
        const __m128i v0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + (c << 5))), idx);
        const __m128i v1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + (c << 5) + 16)), idx);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(s_de + (c << 5) +  0), v0);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(s_de + (c << 5) +  8), v1);
        _mm_storeh_pi(reinterpret_cast<__m64*>(s_de + (c << 5) + 16), _mm_castsi128_ps(v0));
        _mm_storeh_pi(reinterpret_cast<__m64*>(s_de + (c << 5) + 24), _mm_castsi128_ps(v1));
    }
#else
    for (int c = 0; c < (L >> 5); ++c) {
        const uint8_t* p = s + (c << 5); uint8_t* d = s_de + (c << 5);
        for (int j = 0; j < 16; ++j) { d[j] = p[2*j]; d[16+j] = p[2*j+1]; }
    }
#endif
}

void nc_interleave_add_f32_avx2_impl(const float* src_de, float* dst, int L) noexcept {
#if defined(__AVX2__)
    const int nc = L >> 5;
    for (int c = 0; c < nc; ++c) {
        const float* s = src_de + (c << 5);
        float* d = dst + (c << 5);
        const __m256 e0 = _mm256_loadu_ps(s + 0);   // 0,2,4,6,8,10,12,14
        const __m256 e1 = _mm256_loadu_ps(s + 8);   // 16..30
        const __m256 o0 = _mm256_loadu_ps(s + 16);  // 1,3,5,7,9,11,13,15
        const __m256 o1 = _mm256_loadu_ps(s + 24);  // 17..31
        const __m256 p0l = _mm256_unpacklo_ps(e0, o0); // 0,1,2,3 | 8,9,10,11
        const __m256 p0h = _mm256_unpackhi_ps(e0, o0); // 4,5,6,7 | 12,13,14,15
        const __m256 p1l = _mm256_unpacklo_ps(e1, o1); // 16..19 | 24..27
        const __m256 p1h = _mm256_unpackhi_ps(e1, o1); // 20..23 | 28..31
        const __m256 v0 = _mm256_permute2f128_ps(p0l, p0h, 0x20);
        const __m256 v1 = _mm256_permute2f128_ps(p0l, p0h, 0x31);
        const __m256 v2 = _mm256_permute2f128_ps(p1l, p1h, 0x20);
        const __m256 v3 = _mm256_permute2f128_ps(p1l, p1h, 0x31);
        _mm256_storeu_ps(d +  0, _mm256_add_ps(_mm256_loadu_ps(d +  0), v0));
        _mm256_storeu_ps(d +  8, _mm256_add_ps(_mm256_loadu_ps(d +  8), v1));
        _mm256_storeu_ps(d + 16, _mm256_add_ps(_mm256_loadu_ps(d + 16), v2));
        _mm256_storeu_ps(d + 24, _mm256_add_ps(_mm256_loadu_ps(d + 24), v3));
    }
#else
    for (int c = 0; c < (L >> 5); ++c) {
        const float* s = src_de + (c << 5); float* d = dst + (c << 5);
        for (int j = 0; j < 16; ++j) { d[2*j] += s[j]; d[2*j+1] += s[16+j]; }
    }
#endif
}

void nc_interleave_store_f32_avx2_impl(const float* src_de, float* dst, int L) noexcept {
#if defined(__AVX2__)
    const int nc = L >> 5;
    for (int c = 0; c < nc; ++c) {
        const float* s = src_de + (c << 5);
        float* d = dst + (c << 5);
        const __m256 e0 = _mm256_loadu_ps(s + 0);
        const __m256 e1 = _mm256_loadu_ps(s + 8);
        const __m256 o0 = _mm256_loadu_ps(s + 16);
        const __m256 o1 = _mm256_loadu_ps(s + 24);
        const __m256 p0l = _mm256_unpacklo_ps(e0, o0);
        const __m256 p0h = _mm256_unpackhi_ps(e0, o0);
        const __m256 p1l = _mm256_unpacklo_ps(e1, o1);
        const __m256 p1h = _mm256_unpackhi_ps(e1, o1);
        _mm256_storeu_ps(d +  0, _mm256_permute2f128_ps(p0l, p0h, 0x20));
        _mm256_storeu_ps(d +  8, _mm256_permute2f128_ps(p0l, p0h, 0x31));
        _mm256_storeu_ps(d + 16, _mm256_permute2f128_ps(p1l, p1h, 0x20));
        _mm256_storeu_ps(d + 24, _mm256_permute2f128_ps(p1l, p1h, 0x31));
    }
#else
    for (int c = 0; c < (L >> 5); ++c) {
        const float* s = src_de + (c << 5); float* d = dst + (c << 5);
        for (int j = 0; j < 16; ++j) { d[2*j] = s[j]; d[2*j+1] = s[16+j]; }
    }
#endif
}

void nc_deinterleave_q8_avx2_impl(const NcCpuActQ8_1* in, NcCpuActQ8_1* out, int K) noexcept {
#if defined(__AVX2__)
    const __m128i idx = _mm_setr_epi8(0,2,4,6,8,10,12,14, 1,3,5,7,9,11,13,15);
    const int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        out[b].d = in[b].d;
        out[b].s = in[b].s;
        const __m128i v0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in[b].qs)), idx);
        const __m128i v1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in[b].qs + 16)), idx);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out[b].qs +  0), v0);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out[b].qs +  8), v1);
        _mm_storeh_pi(reinterpret_cast<__m64*>(out[b].qs + 16), _mm_castsi128_ps(v0));
        _mm_storeh_pi(reinterpret_cast<__m64*>(out[b].qs + 24), _mm_castsi128_ps(v1));
    }
#else
    for (int b = 0; b < (K >> 5); ++b) {
        out[b].d = in[b].d; out[b].s = in[b].s;
        for (int j = 0; j < 16; ++j) { out[b].qs[j] = in[b].qs[2*j]; out[b].qs[16+j] = in[b].qs[2*j+1]; }
    }
#endif
}

void nc_reduce_add_f32_avx2_impl(float* dst, const float* src, size_t n) noexcept {
#if defined(__AVX2__)
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(dst + i,     _mm256_add_ps(_mm256_loadu_ps(dst + i),     _mm256_loadu_ps(src + i)));
        _mm256_storeu_ps(dst + i + 8, _mm256_add_ps(_mm256_loadu_ps(dst + i + 8), _mm256_loadu_ps(src + i + 8)));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
#else
    for (size_t i = 0; i < n; ++i) dst[i] += src[i];
#endif
}

void nc_mxfp4_gemv_4rows_deint_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                         const uint8_t* scale_base,  size_t scale_stride,
                                         const float* x_de, int K, float out4[4], int pref_mode) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    if (pref_mode != 0) {
        for (int r = 0; r < 4; ++r) prefetch_row_hint(packed_base + (size_t)(r + 4) * packed_stride, packed_stride, pref_mode);
    }
    const int nb = K >> 5;
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    const uint8_t* p0 = packed_base, *p1 = p0 + packed_stride, *p2 = p1 + packed_stride, *p3 = p2 + packed_stride;
    const uint8_t* s0 = scale_base,  *s1 = s0 + scale_stride,  *s2 = s1 + scale_stride,  *s3 = s2 + scale_stride;

    for (int b = 0; b < nb; ++b) {
        const float* xb = x_de + (b << 5);
        const __m256 xl0 = _mm256_loadu_ps(xb + 0),  xl1 = _mm256_loadu_ps(xb + 8);
        const __m256 xh0 = _mm256_loadu_ps(xb + 16), xh1 = _mm256_loadu_ps(xb + 24);
        const int off = b << 4;
        auto do_row = [&](const uint8_t* p, uint8_t e, __m256& acc) {
            const __m256 vs = _mm256_broadcast_ss(&kE8M0Full[e]);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + off));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo));
            __m256 t0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), xl0);
            __m256 t1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), xh0);
            t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), xl1, t0);
            t1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), xh1, t1);
            acc = _mm256_fmadd_ps(_mm256_add_ps(t0, t1), vs, acc);
        };
        do_row(p0, s0[b], a0); do_row(p1, s1[b], a1);
        do_row(p2, s2[b], a2); do_row(p3, s3[b], a3);
    }
    out4[0] = 0.5f * hsum256_ps_avx2(a0);
    out4[1] = 0.5f * hsum256_ps_avx2(a1);
    out4[2] = 0.5f * hsum256_ps_avx2(a2);
    out4[3] = 0.5f * hsum256_ps_avx2(a3);
#else
    (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride; (void)x_de; (void)K; (void)pref_mode;
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
#endif
}

void nc_mxfp4_1row_multi_tok_deint_avx2_impl(const uint8_t* p0, const uint8_t* s0,
                                             const float* const* x_de_ptrs, int cnt, int K,
                                             float* out0, int pref_mode) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const size_t ps = (size_t)(K >> 1);
    const size_t ss = (size_t)(K >> 5);
    if (pref_mode != 0) prefetch_row_hint(p0 + ps, ps, pref_mode);
    float o[1][4];
    switch (cnt) {
        case 1: f32_RM_lut2x_ba_tbl_avx2<1,1>(p0, ps, s0, ss, x_de_ptrs, K, reinterpret_cast<float(*)[1]>(o[0])); out0[0]=o[0][0]; break;
        case 2: f32_RM_lut2x_ba_tbl_avx2<1,2>(p0, ps, s0, ss, x_de_ptrs, K, reinterpret_cast<float(*)[2]>(o[0])); out0[0]=o[0][0]; out0[1]=o[0][1]; break;
        case 3: f32_RM_lut2x_ba_tbl_avx2<1,3>(p0, ps, s0, ss, x_de_ptrs, K, reinterpret_cast<float(*)[3]>(o[0])); out0[0]=o[0][0]; out0[1]=o[0][1]; out0[2]=o[0][2]; break;
        case 4: f32_RM_lut2x_ba_tbl_avx2<1,4>(p0, ps, s0, ss, x_de_ptrs, K, o); for(int m=0;m<4;++m) out0[m]=o[0][m]; break;
        default: {
            int m = 0;
            for (; m + 4 <= cnt; m += 4) {
                f32_RM_lut2x_ba_tbl_avx2<1,4>(p0, ps, s0, ss, x_de_ptrs + m, K, o);
                for (int j = 0; j < 4; ++j) out0[m + j] = o[0][j];
            }
            if (m < cnt) nc_mxfp4_1row_multi_tok_deint_avx2_impl(p0, s0, x_de_ptrs + m, cnt - m, K, out0 + m, 0);
            break;
        }
    }
#else
    (void)p0; (void)s0; (void)x_de_ptrs; (void)K; (void)pref_mode;
    for (int m = 0; m < cnt; ++m) out0[m] = 0.0f;
#endif
}

void nc_mxfp4_2rows_multi_tok_deint_avx2_impl(const uint8_t* p0, const uint8_t* s0,
                                              const uint8_t* p1, const uint8_t* s1,
                                              const float* const* x_de_ptrs, int cnt, int K,
                                              float* out0, float* out1, int pref_mode) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const size_t ps = (size_t)(K >> 1);
    const size_t ss = (size_t)(K >> 5);
    if (pref_mode != 0) {
        prefetch_row_hint(p0 + 2 * ps, ps, pref_mode);
        prefetch_row_hint(p1 + 2 * ps, ps, pref_mode);
    }
    if (cnt == 2 && p1 == p0 + ps && s1 == s0 + ss) {
        float o[2][2];
        f32_RM_lut2x_ba_tbl_avx2<2,2>(p0, ps, s0, ss, x_de_ptrs, K, o);
        out0[0] = o[0][0]; out0[1] = o[0][1];
        out1[0] = o[1][0]; out1[1] = o[1][1];
        return;
    }
    if (cnt == 1) {
        float o0 = 0, o1 = 0;
        if (p1 == p0 + ps && s1 == s0 + ss) {
            float o[2][1];
            f32_RM_lut2x_ba_tbl_avx2<2,1>(p0, ps, s0, ss, x_de_ptrs, K, o);
            o0 = o[0][0]; o1 = o[1][0];
        } else {
            nc_mxfp4_1row_multi_tok_deint_avx2_impl(p0, s0, x_de_ptrs, 1, K, &o0, 0);
            nc_mxfp4_1row_multi_tok_deint_avx2_impl(p1, s1, x_de_ptrs, 1, K, &o1, 0);
        }
        out0[0] = o0; out1[0] = o1;
        return;
    }
    // M=3,4: 1xM is fastest & 0 stack spills on 16-YMM Broadwell!
    nc_mxfp4_1row_multi_tok_deint_avx2_impl(p0, s0, x_de_ptrs, cnt, K, out0, 0);
    nc_mxfp4_1row_multi_tok_deint_avx2_impl(p1, s1, x_de_ptrs, cnt, K, out1, 0);
#else
    (void)p0; (void)s0; (void)p1; (void)s1; (void)x_de_ptrs; (void)K; (void)pref_mode;
    for (int m = 0; m < cnt; ++m) { out0[m] = 0.0f; out1[m] = 0.0f; }
#endif
}

void nc_mxfp4_gemv_4rows_q8_deint_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                            const uint8_t* scale_base,  size_t scale_stride,
                                            const NcCpuActQ8_1* act_de, int K, float out4[4], int pref_mode) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    if (pref_mode != 0) {
        for (int r = 0; r < 4; ++r) prefetch_row_hint(packed_base + (size_t)(r + 4) * packed_stride, packed_stride, pref_mode);
    }
    const NcCpuActQ8_1* ptrs[1] = { act_de };
    float o[4][1];
    q8_RM_64w_tbl_avx2<4,1>(packed_base, packed_stride, scale_base, scale_stride, ptrs, K, o);
    for (int r = 0; r < 4; ++r) out4[r] = o[r][0];
#else
    (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride; (void)act_de; (void)K; (void)pref_mode;
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
#endif
}

void nc_mxfp4_multi_tok_q8_deint_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                           const uint8_t* scale_base,  size_t scale_stride,
                                           const NcCpuActQ8_1* const* act_de_ptrs, int cnt, int nrows, int K,
                                           float* out_base, int out_stride, int pref_mode) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    if (pref_mode != 0) {
        for (int r = 0; r < nrows; ++r)
            prefetch_row_hint(packed_base + (size_t)(r + nrows) * packed_stride, packed_stride, pref_mode);
    }
    int r = 0;
    if (cnt == 2) {
        for (; r + 3 < nrows; r += 4) {
            float o[4][2];
            q8_RM_64w_tbl_avx2<4,2>(packed_base + r*packed_stride, packed_stride, scale_base + r*scale_stride, scale_stride, act_de_ptrs, K, o);
            for (int j = 0; j < 4; ++j) { out_base[(r+j)*out_stride+0]=o[j][0]; out_base[(r+j)*out_stride+1]=o[j][1]; }
        }
        for (; r + 1 < nrows; r += 2) {
            float o[2][2];
            q8_RM_64w_tbl_avx2<2,2>(packed_base + r*packed_stride, packed_stride, scale_base + r*scale_stride, scale_stride, act_de_ptrs, K, o);
            for (int j = 0; j < 2; ++j) { out_base[(r+j)*out_stride+0]=o[j][0]; out_base[(r+j)*out_stride+1]=o[j][1]; }
        }
        for (; r < nrows; ++r) {
            float o[1][2];
            q8_RM_64w_tbl_avx2<1,2>(packed_base + r*packed_stride, packed_stride, scale_base + r*scale_stride, scale_stride, act_de_ptrs, K, o);
            out_base[r*out_stride+0]=o[0][0]; out_base[r*out_stride+1]=o[0][1];
        }
    } else if (cnt == 3) {
        for (; r + 3 < nrows; r += 4) {
            float o[4][3];
            q8_RM_64w_tbl_avx2<4,3>(packed_base + r*packed_stride, packed_stride, scale_base + r*scale_stride, scale_stride, act_de_ptrs, K, o);
            for (int j = 0; j < 4; ++j) for (int m = 0; m < 3; ++m) out_base[(r+j)*out_stride+m]=o[j][m];
        }
        for (; r + 1 < nrows; r += 2) {
            float o[2][3];
            q8_RM_64w_tbl_avx2<2,3>(packed_base + r*packed_stride, packed_stride, scale_base + r*scale_stride, scale_stride, act_de_ptrs, K, o);
            for (int j = 0; j < 2; ++j) for (int m = 0; m < 3; ++m) out_base[(r+j)*out_stride+m]=o[j][m];
        }
        for (; r < nrows; ++r) {
            float o[1][3];
            q8_RM_64w_tbl_avx2<1,3>(packed_base + r*packed_stride, packed_stride, scale_base + r*scale_stride, scale_stride, act_de_ptrs, K, o);
            for (int m = 0; m < 3; ++m) out_base[r*out_stride+m]=o[0][m];
        }
    } else if (cnt == 4) {
        for (; r + 1 < nrows; r += 2) {
            float o[2][4];
            q8_RM_64w_tbl_avx2<2,4>(packed_base + r*packed_stride, packed_stride, scale_base + r*scale_stride, scale_stride, act_de_ptrs, K, o);
            for (int j = 0; j < 2; ++j) for (int m = 0; m < 4; ++m) out_base[(r+j)*out_stride+m]=o[j][m];
        }
        for (; r < nrows; ++r) {
            float o[1][4];
            q8_RM_64w_tbl_avx2<1,4>(packed_base + r*packed_stride, packed_stride, scale_base + r*scale_stride, scale_stride, act_de_ptrs, K, o);
            for (int m = 0; m < 4; ++m) out_base[r*out_stride+m]=o[0][m];
        }
    } else if (cnt == 1) {
        for (; r + 3 < nrows; r += 4) {
            float o[4][1];
            q8_RM_64w_tbl_avx2<4,1>(packed_base + r*packed_stride, packed_stride, scale_base + r*scale_stride, scale_stride, act_de_ptrs, K, o);
            for (int j = 0; j < 4; ++j) out_base[(r+j)*out_stride]=o[j][0];
        }
        for (; r < nrows; ++r) {
            float o[1][1];
            q8_RM_64w_tbl_avx2<1,1>(packed_base + r*packed_stride, packed_stride, scale_base + r*scale_stride, scale_stride, act_de_ptrs, K, o);
            out_base[r*out_stride]=o[0][0];
        }
    } else {
        int m = 0;
        for (; m + 4 <= cnt; m += 4) {
            nc_mxfp4_multi_tok_q8_deint_avx2_impl(packed_base, packed_stride, scale_base, scale_stride,
                                                  act_de_ptrs + m, 4, nrows, K, out_base + m, out_stride, 0);
        }
        if (m < cnt) {
            nc_mxfp4_multi_tok_q8_deint_avx2_impl(packed_base, packed_stride, scale_base, scale_stride,
                                                  act_de_ptrs + m, cnt - m, nrows, K, out_base + m, out_stride, 0);
        }
    }
#else
    (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride;
    (void)act_de_ptrs; (void)cnt; (void)nrows; (void)K; (void)out_base; (void)out_stride; (void)pref_mode;
#endif
}

void nc_mxfp4_col_axpy_b4_avx2_impl(const uint8_t* const cp[4], const uint8_t* blk_scale,
                                    const float h4[4], float* acc, int L) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nc = L >> 5;
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    const __m256 vh0 = _mm256_set1_ps(0.5f * h4[0]);
    const __m256 vh1 = _mm256_set1_ps(0.5f * h4[1]);
    const __m256 vh2 = _mm256_set1_ps(0.5f * h4[2]);
    const __m256 vh3 = _mm256_set1_ps(0.5f * h4[3]);
    for (int c = 0; c < nc; ++c) {
        const int off = c << 4;
        auto load_col = [&](const uint8_t* p, __m256& w0, __m256& w1, __m256& w2, __m256& w3) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + off));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo));
            const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
            const __m128i q1 = _mm_unpackhi_epi8(lo, hi);
            w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
            w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
            w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
            w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));
        };
        __m256 s0, s1, s2, s3;
        { __m256 w0,w1,w2,w3; load_col(cp[0],w0,w1,w2,w3); s0=_mm256_mul_ps(w0,vh0); s1=_mm256_mul_ps(w1,vh0); s2=_mm256_mul_ps(w2,vh0); s3=_mm256_mul_ps(w3,vh0); }
        { __m256 w0,w1,w2,w3; load_col(cp[1],w0,w1,w2,w3); s0=_mm256_fmadd_ps(w0,vh1,s0); s1=_mm256_fmadd_ps(w1,vh1,s1); s2=_mm256_fmadd_ps(w2,vh1,s2); s3=_mm256_fmadd_ps(w3,vh1,s3); }
        { __m256 w0,w1,w2,w3; load_col(cp[2],w0,w1,w2,w3); s0=_mm256_fmadd_ps(w0,vh2,s0); s1=_mm256_fmadd_ps(w1,vh2,s1); s2=_mm256_fmadd_ps(w2,vh2,s2); s3=_mm256_fmadd_ps(w3,vh2,s3); }
        { __m256 w0,w1,w2,w3; load_col(cp[3],w0,w1,w2,w3); s0=_mm256_fmadd_ps(w0,vh3,s0); s1=_mm256_fmadd_ps(w1,vh3,s1); s2=_mm256_fmadd_ps(w2,vh3,s2); s3=_mm256_fmadd_ps(w3,vh3,s3); }
        const __m128i sl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_scale + (c << 5)));
        const __m128i sh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_scale + (c << 5) + 16));
        const __m256 sf0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(sl), 23));
        const __m256 sf1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(sl, 8)), 23));
        const __m256 sf2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(sh), 23));
        const __m256 sf3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(sh, 8)), 23));
        float* dst = acc + (c << 5);
        _mm256_storeu_ps(dst +  0, _mm256_fmadd_ps(s0, sf0, _mm256_loadu_ps(dst +  0)));
        _mm256_storeu_ps(dst +  8, _mm256_fmadd_ps(s1, sf1, _mm256_loadu_ps(dst +  8)));
        _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(s2, sf2, _mm256_loadu_ps(dst + 16)));
        _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(s3, sf3, _mm256_loadu_ps(dst + 24)));
    }
#else
    (void)cp; (void)blk_scale; (void)h4; (void)acc; (void)L;
#endif
}

void nc_mxfp4_col_axpy_b2_avx2_impl(const uint8_t* cp0, const uint8_t* cp1, const uint8_t* blk_scale,
                                    float h0, float h1, float* acc, int L) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nc = L >> 5;
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    const __m256 vh0 = _mm256_set1_ps(0.5f * h0);
    const __m256 vh1 = _mm256_set1_ps(0.5f * h1);
    for (int c = 0; c < nc; ++c) {
        const int off = c << 4;
        auto load_col = [&](const uint8_t* p, __m256& w0, __m256& w1, __m256& w2, __m256& w3) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + off));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo));
            const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
            const __m128i q1 = _mm_unpackhi_epi8(lo, hi);
            w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
            w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
            w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
            w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));
        };
        __m256 s0, s1, s2, s3;
        { __m256 w0,w1,w2,w3; load_col(cp0,w0,w1,w2,w3); s0=_mm256_mul_ps(w0,vh0); s1=_mm256_mul_ps(w1,vh0); s2=_mm256_mul_ps(w2,vh0); s3=_mm256_mul_ps(w3,vh0); }
        { __m256 w0,w1,w2,w3; load_col(cp1,w0,w1,w2,w3); s0=_mm256_fmadd_ps(w0,vh1,s0); s1=_mm256_fmadd_ps(w1,vh1,s1); s2=_mm256_fmadd_ps(w2,vh1,s2); s3=_mm256_fmadd_ps(w3,vh1,s3); }
        const __m128i sl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_scale + (c << 5)));
        const __m128i sh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_scale + (c << 5) + 16));
        const __m256 sf0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(sl), 23));
        const __m256 sf1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(sl, 8)), 23));
        const __m256 sf2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(sh), 23));
        const __m256 sf3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(sh, 8)), 23));
        float* dst = acc + (c << 5);
        _mm256_storeu_ps(dst +  0, _mm256_fmadd_ps(s0, sf0, _mm256_loadu_ps(dst +  0)));
        _mm256_storeu_ps(dst +  8, _mm256_fmadd_ps(s1, sf1, _mm256_loadu_ps(dst +  8)));
        _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(s2, sf2, _mm256_loadu_ps(dst + 16)));
        _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(s3, sf3, _mm256_loadu_ps(dst + 24)));
    }
#else
    (void)cp0; (void)cp1; (void)blk_scale; (void)h0; (void)h1; (void)acc; (void)L;
#endif
}

void nc_mxfp4_col_axpy_b4_deint_avx2_impl(const uint8_t* const cp[4], const uint8_t* blk_s_de,
                                          const float h4[4], float* acc_de, int L) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nc = L >> 5;
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    const __m256 vh0 = _mm256_set1_ps(0.5f * h4[0]);
    const __m256 vh1 = _mm256_set1_ps(0.5f * h4[1]);
    const __m256 vh2 = _mm256_set1_ps(0.5f * h4[2]);
    const __m256 vh3 = _mm256_set1_ps(0.5f * h4[3]);
    if ((L & 63) == 0 && L >= 64) {
        const int nc2 = L >> 6;
        const __m256i lut256 = _mm256_broadcastsi128_si256(lut);
        const __m256i mlo256 = _mm256_set1_epi8(0x0F);
        alignas(64) int8_t st[2][256];
        auto prod = [&](int idx, int off) {
            int8_t* sp = st[idx];
            auto one = [&](const uint8_t* p, int o) {
                const __m256i r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + off));
                _mm256_store_si256(reinterpret_cast<__m256i*>(sp + o),      _mm256_shuffle_epi8(lut256, _mm256_and_si256(r, mlo256)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(sp + o + 32), _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(r, 4), mlo256)));
            };
            one(cp[0], 0); one(cp[1], 64); one(cp[2], 128); one(cp[3], 192);
        };
        auto cons = [&](const int8_t* sp, int boff, int c) {
            auto ld4 = [&](int o, __m256& w0, __m256& w1, __m256& w2, __m256& w3) {
                // Round 8 #8E: intrinsics without asm volatile("memory") barrier let GCC overlap
                // prod/cons on st[2][256] and fold 8B loads directly into vpmovsxbd (+7.4% b4!).
                const int8_t* pl = sp + o + boff;
                const int8_t* ph = pl + 32;
                w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pl))));
                w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pl + 8))));
                w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ph))));
                w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ph + 8))));
            };
            __m256 s0, s1, s2, s3;
            { __m256 w0,w1,w2,w3; ld4(  0,w0,w1,w2,w3); s0=_mm256_mul_ps(w0,vh0); s1=_mm256_mul_ps(w1,vh0); s2=_mm256_mul_ps(w2,vh0); s3=_mm256_mul_ps(w3,vh0); }
            { __m256 w0,w1,w2,w3; ld4( 64,w0,w1,w2,w3); s0=_mm256_fmadd_ps(w0,vh1,s0); s1=_mm256_fmadd_ps(w1,vh1,s1); s2=_mm256_fmadd_ps(w2,vh1,s2); s3=_mm256_fmadd_ps(w3,vh1,s3); }
            { __m256 w0,w1,w2,w3; ld4(128,w0,w1,w2,w3); s0=_mm256_fmadd_ps(w0,vh2,s0); s1=_mm256_fmadd_ps(w1,vh2,s1); s2=_mm256_fmadd_ps(w2,vh2,s2); s3=_mm256_fmadd_ps(w3,vh2,s3); }
            { __m256 w0,w1,w2,w3; ld4(192,w0,w1,w2,w3); s0=_mm256_fmadd_ps(w0,vh3,s0); s1=_mm256_fmadd_ps(w1,vh3,s1); s2=_mm256_fmadd_ps(w2,vh3,s2); s3=_mm256_fmadd_ps(w3,vh3,s3); }
            const __m128i sl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_s_de + (c << 5)));
            const __m128i sh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_s_de + (c << 5) + 16));
            const __m256 sf0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(sl), 23));
            const __m256 sf1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(sl, 8)), 23));
            const __m256 sf2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(sh), 23));
            const __m256 sf3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(sh, 8)), 23));
            float* dst = acc_de + (c << 5);
            _mm256_storeu_ps(dst +  0, _mm256_fmadd_ps(s0, sf0, _mm256_loadu_ps(dst +  0)));
            _mm256_storeu_ps(dst +  8, _mm256_fmadd_ps(s1, sf1, _mm256_loadu_ps(dst +  8)));
            _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(s2, sf2, _mm256_loadu_ps(dst + 16)));
            _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(s3, sf3, _mm256_loadu_ps(dst + 24)));
        };
        prod(0, 0);
        for (int c2 = 0; c2 + 1 < nc2; ++c2) {
            prod((c2 + 1) & 1, (c2 + 1) << 5);
            cons(st[c2 & 1], 0, c2 * 2);
            cons(st[c2 & 1], 16, c2 * 2 + 1);
        }
        cons(st[(nc2 - 1) & 1], 0, (nc2 - 1) * 2);
        cons(st[(nc2 - 1) & 1], 16, (nc2 - 1) * 2 + 1);
        return;
    }
    for (int c = 0; c < nc; ++c) {
        const int off = c << 4;
        auto load_col = [&](const uint8_t* p, __m256& w0, __m256& w1, __m256& w2, __m256& w3) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + off));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo));
            w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
            w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
            w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
            w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
        };
        __m256 s0, s1, s2, s3;
        { __m256 w0,w1,w2,w3; load_col(cp[0],w0,w1,w2,w3); s0=_mm256_mul_ps(w0,vh0); s1=_mm256_mul_ps(w1,vh0); s2=_mm256_mul_ps(w2,vh0); s3=_mm256_mul_ps(w3,vh0); }
        { __m256 w0,w1,w2,w3; load_col(cp[1],w0,w1,w2,w3); s0=_mm256_fmadd_ps(w0,vh1,s0); s1=_mm256_fmadd_ps(w1,vh1,s1); s2=_mm256_fmadd_ps(w2,vh1,s2); s3=_mm256_fmadd_ps(w3,vh1,s3); }
        { __m256 w0,w1,w2,w3; load_col(cp[2],w0,w1,w2,w3); s0=_mm256_fmadd_ps(w0,vh2,s0); s1=_mm256_fmadd_ps(w1,vh2,s1); s2=_mm256_fmadd_ps(w2,vh2,s2); s3=_mm256_fmadd_ps(w3,vh2,s3); }
        { __m256 w0,w1,w2,w3; load_col(cp[3],w0,w1,w2,w3); s0=_mm256_fmadd_ps(w0,vh3,s0); s1=_mm256_fmadd_ps(w1,vh3,s1); s2=_mm256_fmadd_ps(w2,vh3,s2); s3=_mm256_fmadd_ps(w3,vh3,s3); }
        const __m128i sl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_s_de + (c << 5)));
        const __m128i sh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_s_de + (c << 5) + 16));
        const __m256 sf0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(sl), 23));
        const __m256 sf1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(sl, 8)), 23));
        const __m256 sf2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(sh), 23));
        const __m256 sf3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(sh, 8)), 23));
        float* dst = acc_de + (c << 5);
        _mm256_storeu_ps(dst +  0, _mm256_fmadd_ps(s0, sf0, _mm256_loadu_ps(dst +  0)));
        _mm256_storeu_ps(dst +  8, _mm256_fmadd_ps(s1, sf1, _mm256_loadu_ps(dst +  8)));
        _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(s2, sf2, _mm256_loadu_ps(dst + 16)));
        _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(s3, sf3, _mm256_loadu_ps(dst + 24)));
    }
#else
    (void)cp; (void)blk_s_de; (void)h4; (void)acc_de; (void)L;
#endif
}

void nc_mxfp4_col_axpy_b2_deint_avx2_impl(const uint8_t* cp0, const uint8_t* cp1, const uint8_t* blk_s_de,
                                          float h0, float h1, float* acc_de, int L) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nc = L >> 5;
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    const __m256 vh0 = _mm256_set1_ps(0.5f * h0);
    const __m256 vh1 = _mm256_set1_ps(0.5f * h1);
    for (int c = 0; c < nc; ++c) {
        const int off = c << 4;
        auto load_col = [&](const uint8_t* p, __m256& w0, __m256& w1, __m256& w2, __m256& w3) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + off));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo));
            w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
            w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
            w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
            w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
        };
        __m256 s0, s1, s2, s3;
        { __m256 w0,w1,w2,w3; load_col(cp0,w0,w1,w2,w3); s0=_mm256_mul_ps(w0,vh0); s1=_mm256_mul_ps(w1,vh0); s2=_mm256_mul_ps(w2,vh0); s3=_mm256_mul_ps(w3,vh0); }
        { __m256 w0,w1,w2,w3; load_col(cp1,w0,w1,w2,w3); s0=_mm256_fmadd_ps(w0,vh1,s0); s1=_mm256_fmadd_ps(w1,vh1,s1); s2=_mm256_fmadd_ps(w2,vh1,s2); s3=_mm256_fmadd_ps(w3,vh1,s3); }
        const __m128i sl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_s_de + (c << 5)));
        const __m128i sh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_s_de + (c << 5) + 16));
        const __m256 sf0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(sl), 23));
        const __m256 sf1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(sl, 8)), 23));
        const __m256 sf2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(sh), 23));
        const __m256 sf3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(sh, 8)), 23));
        float* dst = acc_de + (c << 5);
        _mm256_storeu_ps(dst +  0, _mm256_fmadd_ps(s0, sf0, _mm256_loadu_ps(dst +  0)));
        _mm256_storeu_ps(dst +  8, _mm256_fmadd_ps(s1, sf1, _mm256_loadu_ps(dst +  8)));
        _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(s2, sf2, _mm256_loadu_ps(dst + 16)));
        _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(s3, sf3, _mm256_loadu_ps(dst + 24)));
    }
#else
    (void)cp0; (void)cp1; (void)blk_s_de; (void)h0; (void)h1; (void)acc_de; (void)L;
#endif
}

void nc_mxfp4_col_axpy_deint_avx2_impl(const uint8_t* cp, const uint8_t* blk_s_de,
                                       float h_scaled, float* acc_de, int L) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nc = L >> 5;
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    const __m256 vh = _mm256_set1_ps(0.5f * h_scaled);
    for (int c = 0; c < nc; ++c) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp + (c << 4)));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo));
        const __m128i sl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_s_de + (c << 5)));
        const __m128i sh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_s_de + (c << 5) + 16));
        float* dst = acc_de + (c << 5);
        auto do8 = [&](__m128i qv, __m128i sv, int off) {
            const __m256 wf = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qv)), vh);
            const __m256 sf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(sv), 23));
            _mm256_storeu_ps(dst + off, _mm256_fmadd_ps(wf, sf, _mm256_loadu_ps(dst + off)));
        };
        do8(lo, sl, 0);
        do8(_mm_srli_si128(lo, 8), _mm_srli_si128(sl, 8), 8);
        do8(hi, sh, 16);
        do8(_mm_srli_si128(hi, 8), _mm_srli_si128(sh, 8), 24);
    }
#else
    (void)cp; (void)blk_s_de; (void)h_scaled; (void)acc_de; (void)L;
#endif
}


// ============================================================================
// CPU R2 #3: Fused 32-row W1 kernels (1 vzeroupper/32 rows, hsum4_ps,
// dual-acc p0+p1 unroll, non-indexed ptr-bump, 0 spills!)
// - F32 M=3: +27.8% over R2 #1 (~1.74x over 69d30c3!)
// - Q8_1 M=1: 156.8 us/exp = 10.66 GB/s/core (+14.7% over R2 #1, +81% over 69d30c3!)
// ============================================================================
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
namespace {
static inline __m128 hsum4_ps_avx2(__m256 a0, __m256 a1, __m256 a2, __m256 a3) noexcept {
    __m256 t01 = _mm256_hadd_ps(a0, a1);
    __m256 t23 = _mm256_hadd_ps(a2, a3);
    __m256 t = _mm256_hadd_ps(t01, t23);
    return _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
}
}  // namespace
#endif

void nc_mxfp4_w1_block32_f32_deint_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                             const float* const* x_de_ptrs, int cnt, int K,
                                             float* out_base, int out_stride, int pref_mode) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 5;
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    const __m128 vhalf = _mm_set1_ps(0.5f);

    if ((K & 63) == 0 && (cnt >= 1 && cnt <= 4)) {
        const int nb2 = K >> 6;
        const __m256i lut256 = _mm256_broadcastsi128_si256(lut);
        const __m256i mlo256 = _mm256_set1_epi8(0x0F);
        if (cnt == 1) {
            const float* x_de = x_de_ptrs[0];
            alignas(64) int8_t st[2][256];
            for (int j = 0; j < 32; j += 4) {
                if (pref_mode != 0 && j + 4 < 32) {
                    const uint8_t* pnp = pb + (size_t)(j + 4) * ps;
                    const uint8_t* pns = sb + (size_t)(j + 4) * ss;
                    if (pref_mode == 3) {
                        _mm_prefetch(reinterpret_cast<const char*>(pnp), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char*>(pnp + ps), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char*>(pns), _MM_HINT_NTA);
                    } else {
                        const int hint = (pref_mode == 2) ? _MM_HINT_T1 : _MM_HINT_T0;
                        for (int r = 0; r < 4; ++r) {
                            const uint8_t* rp = pb + (size_t)(j + 4 + r) * ps;
                            if (hint == _MM_HINT_T0) {
                                _mm_prefetch(reinterpret_cast<const char*>(rp), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(rp + 192), _MM_HINT_T0);
                            } else {
                                _mm_prefetch(reinterpret_cast<const char*>(rp), _MM_HINT_T1);
                                _mm_prefetch(reinterpret_cast<const char*>(rp + 192), _MM_HINT_T1);
                            }
                        }
                        if (hint == _MM_HINT_T0) _mm_prefetch(reinterpret_cast<const char*>(pns), _MM_HINT_T0);
                        else _mm_prefetch(reinterpret_cast<const char*>(pns), _MM_HINT_T1);
                    }
                }
                const uint8_t* p0 = pb + (size_t)j * ps, *p1 = p0 + ps, *p2 = p1 + ps, *p3 = p2 + ps;
                const uint8_t* s0 = sb + (size_t)j * ss, *s1 = s0 + ss, *s2 = s1 + ss, *s3 = s2 + ss;
                const float* xb = x_de;
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                auto prod = [&](int idx) {
                    int8_t* sp = st[idx];
                    auto one = [&](const uint8_t* p, int off) {
                        const __m256i r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
                        _mm256_store_si256(reinterpret_cast<__m256i*>(sp + off),      _mm256_shuffle_epi8(lut256, _mm256_and_si256(r, mlo256)));
                        _mm256_store_si256(reinterpret_cast<__m256i*>(sp + off + 32), _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(r, 4), mlo256)));
                    };
                    one(p0, 0); one(p1, 64); one(p2, 128); one(p3, 192);
                    p0 += 32; p1 += 32; p2 += 32; p3 += 32;
                };
                auto cons_sub = [&](const int8_t* sp, int boff, int b) {
                    const __m256 xl0 = _mm256_loadu_ps(xb +  0), xl1 = _mm256_loadu_ps(xb +  8);
                    const __m256 xh0 = _mm256_loadu_ps(xb + 16), xh1 = _mm256_loadu_ps(xb + 24);
                    xb += 32;
                    auto acc_r = [&](int lo_off, int hi_off, uint8_t e, __m256& a) {
                        const __m256i i0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sp + lo_off)));
                        const __m256i i1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sp + lo_off + 8)));
                        const __m256i i2 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sp + hi_off)));
                        const __m256i i3 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sp + hi_off + 8)));
                        __m256 t0 = _mm256_mul_ps(_mm256_cvtepi32_ps(i0), xl0);
                        __m256 t1 = _mm256_mul_ps(_mm256_cvtepi32_ps(i2), xh0);
                        t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i1), xl1, t0);
                        t1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i3), xh1, t1);
                        a = _mm256_fmadd_ps(_mm256_add_ps(t0, t1), _mm256_broadcast_ss(&kE8M0Full[e]), a);
                    };
                    acc_r(  0 + boff,  32 + boff, s0[b], a0);
                    acc_r( 64 + boff,  96 + boff, s1[b], a1);
                    acc_r(128 + boff, 160 + boff, s2[b], a2);
                    acc_r(192 + boff, 224 + boff, s3[b], a3);
                };
                if (nb2 > 0) {
                    prod(0);
                    for (int b2 = 0; b2 + 1 < nb2; ++b2) {
                        prod((b2 + 1) & 1);
                        cons_sub(st[b2 & 1], 0, b2 * 2);
                        cons_sub(st[b2 & 1], 16, b2 * 2 + 1);
                    }
                    cons_sub(st[(nb2 - 1) & 1], 0, (nb2 - 1) * 2);
                    cons_sub(st[(nb2 - 1) & 1], 16, (nb2 - 1) * 2 + 1);
                }
                const __m128 s4 = _mm_mul_ps(hsum4_ps_avx2(a0, a1, a2, a3), vhalf);
                if (out_stride == 1) {
                    _mm_storeu_ps(out_base + j, s4);
                } else {
                    float tmp[4]; _mm_storeu_ps(tmp, s4);
                    for (int r = 0; r < 4; ++r) out_base[(j + r) * out_stride] = tmp[r];
                }
            }
            return;
        }
        if (cnt == 2) {
            const float* x0 = x_de_ptrs[0], *x1 = x_de_ptrs[1];
            alignas(64) int8_t st[2][128];
            for (int j = 0; j < 32; j += 2) {
                if (pref_mode != 0 && j + 2 < 32) {
                    prefetch_row_hint(pb + (size_t)(j + 2) * ps, ps, pref_mode);
                    prefetch_row_hint(pb + (size_t)(j + 3) * ps, ps, pref_mode);
                }
                const uint8_t* p0 = pb + (size_t)j * ps, *p1 = p0 + ps;
                const uint8_t* s0 = sb + (size_t)j * ss, *s1 = s0 + ss;
                const float* xp0 = x0, *xp1 = x1;
                __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
                __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
                auto prod = [&](int idx) {
                    int8_t* sp = st[idx];
                    const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0)); p0 += 32;
                    const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1)); p1 += 32;
                    _mm256_store_si256(reinterpret_cast<__m256i*>(sp +  0), _mm256_shuffle_epi8(lut256, _mm256_and_si256(r0, mlo256)));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(sp + 32), _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(r0, 4), mlo256)));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(sp + 64), _mm256_shuffle_epi8(lut256, _mm256_and_si256(r1, mlo256)));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(sp + 96), _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(r1, 4), mlo256)));
                };
                auto cons_sub = [&](const int8_t* sp, int boff, int b) {
                    __m256i i0, i1;
                    __m256 b00, b01, b10, b11;
                    auto ld = [&](int off) {
                        i0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sp + boff + off)));
                        i1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sp + boff + 64 + off)));
                    };
                    ld(0);
                    { const __m256 w0=_mm256_cvtepi32_ps(i0), w1=_mm256_cvtepi32_ps(i1), xv0=_mm256_loadu_ps(xp0+0), xv1=_mm256_loadu_ps(xp1+0);
                      b00=_mm256_mul_ps(w0,xv0); b01=_mm256_mul_ps(w0,xv1); b10=_mm256_mul_ps(w1,xv0); b11=_mm256_mul_ps(w1,xv1); }
                    ld(8);
                    { const __m256 w0=_mm256_cvtepi32_ps(i0), w1=_mm256_cvtepi32_ps(i1), xv0=_mm256_loadu_ps(xp0+8), xv1=_mm256_loadu_ps(xp1+8);
                      b00=_mm256_fmadd_ps(w0,xv0,b00); b01=_mm256_fmadd_ps(w0,xv1,b01); b10=_mm256_fmadd_ps(w1,xv0,b10); b11=_mm256_fmadd_ps(w1,xv1,b11); }
                    ld(32);
                    { const __m256 w0=_mm256_cvtepi32_ps(i0), w1=_mm256_cvtepi32_ps(i1), xv0=_mm256_loadu_ps(xp0+16), xv1=_mm256_loadu_ps(xp1+16);
                      b00=_mm256_fmadd_ps(w0,xv0,b00); b01=_mm256_fmadd_ps(w0,xv1,b01); b10=_mm256_fmadd_ps(w1,xv0,b10); b11=_mm256_fmadd_ps(w1,xv1,b11); }
                    ld(40);
                    { const __m256 w0=_mm256_cvtepi32_ps(i0), w1=_mm256_cvtepi32_ps(i1), xv0=_mm256_loadu_ps(xp0+24), xv1=_mm256_loadu_ps(xp1+24);
                      b00=_mm256_fmadd_ps(w0,xv0,b00); b01=_mm256_fmadd_ps(w0,xv1,b01); b10=_mm256_fmadd_ps(w1,xv0,b10); b11=_mm256_fmadd_ps(w1,xv1,b11); }
                    xp0 += 32; xp1 += 32;
                    const __m256 v0 = _mm256_broadcast_ss(&kE8M0Full[s0[b]]);
                    const __m256 v1 = _mm256_broadcast_ss(&kE8M0Full[s1[b]]);
                    a00 = _mm256_fmadd_ps(b00, v0, a00); a01 = _mm256_fmadd_ps(b01, v0, a01);
                    a10 = _mm256_fmadd_ps(b10, v1, a10); a11 = _mm256_fmadd_ps(b11, v1, a11);
                };
                if (nb2 > 0) {
                    prod(0);
                    for (int b2 = 0; b2 + 1 < nb2; ++b2) {
                        prod((b2 + 1) & 1);
                        cons_sub(st[b2 & 1], 0, b2 * 2);
                        cons_sub(st[b2 & 1], 16, b2 * 2 + 1);
                    }
                    cons_sub(st[(nb2 - 1) & 1], 0, (nb2 - 1) * 2);
                    cons_sub(st[(nb2 - 1) & 1], 16, (nb2 - 1) * 2 + 1);
                }
                const __m128 s4 = _mm_mul_ps(hsum4_ps_avx2(a00, a01, a10, a11), vhalf);
                float tmp[4]; _mm_storeu_ps(tmp, s4);
                out_base[j * out_stride + 0]       = tmp[0];
                out_base[j * out_stride + 1]       = tmp[1];
                out_base[(j + 1) * out_stride + 0] = tmp[2];
                out_base[(j + 1) * out_stride + 1] = tmp[3];
            }
            return;
        }
        if (cnt == 3) {
            const float* x0 = x_de_ptrs[0], *x1 = x_de_ptrs[1], *x2 = x_de_ptrs[2];
            alignas(64) int8_t st[2][128];
            for (int j = 0; j < 32; j += 2) {
                if (pref_mode != 0 && j + 2 < 32) {
                    prefetch_row_hint(pb + (size_t)(j + 2) * ps, ps, pref_mode);
                    prefetch_row_hint(pb + (size_t)(j + 3) * ps, ps, pref_mode);
                }
                const uint8_t* p0 = pb + (size_t)j * ps, *p1 = p0 + ps;
                const uint8_t* s0 = sb + (size_t)j * ss, *s1 = s0 + ss;
                const float* xp0 = x0, *xp1 = x1, *xp2 = x2;
                __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps();
                __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps();
                auto prod = [&](int idx) {
                    int8_t* sp = st[idx];
                    const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0)); p0 += 32;
                    const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1)); p1 += 32;
                    _mm256_store_si256(reinterpret_cast<__m256i*>(sp +  0), _mm256_shuffle_epi8(lut256, _mm256_and_si256(r0, mlo256)));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(sp + 32), _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(r0, 4), mlo256)));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(sp + 64), _mm256_shuffle_epi8(lut256, _mm256_and_si256(r1, mlo256)));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(sp + 96), _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(r1, 4), mlo256)));
                };
                auto cons_sub = [&](const int8_t* sp, int boff, int b) {
                    __m256 b00, b01, b02, b10, b11, b12;
                    __m256i i0, i1;
                    auto step = [&](int off, int xoff, bool first) {
                        i0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sp + boff + off)));
                        i1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sp + boff + 64 + off)));
                        const __m256 w0 = _mm256_cvtepi32_ps(i0), w1 = _mm256_cvtepi32_ps(i1);
                        const __m256 vx0 = _mm256_loadu_ps(xp0 + xoff);
                        const __m256 vx1 = _mm256_loadu_ps(xp1 + xoff);
                        const __m256 vx2 = _mm256_loadu_ps(xp2 + xoff);
                        if (first) {
                            b00 = _mm256_mul_ps(w0, vx0); b01 = _mm256_mul_ps(w0, vx1); b02 = _mm256_mul_ps(w0, vx2);
                            b10 = _mm256_mul_ps(w1, vx0); b11 = _mm256_mul_ps(w1, vx1); b12 = _mm256_mul_ps(w1, vx2);
                        } else {
                            b00 = _mm256_fmadd_ps(w0, vx0, b00); b01 = _mm256_fmadd_ps(w0, vx1, b01); b02 = _mm256_fmadd_ps(w0, vx2, b02);
                            b10 = _mm256_fmadd_ps(w1, vx0, b10); b11 = _mm256_fmadd_ps(w1, vx1, b11); b12 = _mm256_fmadd_ps(w1, vx2, b12);
                        }
                    };
                    step( 0,  0, true);
                    step( 8,  8, false);
                    step(32, 16, false);
                    step(40, 24, false);
                    xp0 += 32; xp1 += 32; xp2 += 32;
                    const __m256 v0 = _mm256_broadcast_ss(&kE8M0Full[s0[b]]);
                    const __m256 v1 = _mm256_broadcast_ss(&kE8M0Full[s1[b]]);
                    a00 = _mm256_fmadd_ps(b00, v0, a00); a01 = _mm256_fmadd_ps(b01, v0, a01); a02 = _mm256_fmadd_ps(b02, v0, a02);
                    a10 = _mm256_fmadd_ps(b10, v1, a10); a11 = _mm256_fmadd_ps(b11, v1, a11); a12 = _mm256_fmadd_ps(b12, v1, a12);
                };
                if (nb2 > 0) {
                    prod(0);
                    for (int b2 = 0; b2 + 1 < nb2; ++b2) {
                        prod((b2 + 1) & 1);
                        cons_sub(st[b2 & 1], 0, b2 * 2);
                        cons_sub(st[b2 & 1], 16, b2 * 2 + 1);
                    }
                    cons_sub(st[(nb2 - 1) & 1], 0, (nb2 - 1) * 2);
                    cons_sub(st[(nb2 - 1) & 1], 16, (nb2 - 1) * 2 + 1);
                }
                float t0[4], t1[4];
                _mm_storeu_ps(t0, _mm_mul_ps(hsum4_ps_avx2(a00, a01, a02, a02), vhalf));
                _mm_storeu_ps(t1, _mm_mul_ps(hsum4_ps_avx2(a10, a11, a12, a12), vhalf));
                out_base[j * out_stride + 0] = t0[0]; out_base[j * out_stride + 1] = t0[1]; out_base[j * out_stride + 2] = t0[2];
                out_base[(j + 1) * out_stride + 0] = t1[0]; out_base[(j + 1) * out_stride + 1] = t1[1]; out_base[(j + 1) * out_stride + 2] = t1[2];
            }
            return;
        }
        if (cnt == 4) {
            const float* x0 = x_de_ptrs[0], *x1 = x_de_ptrs[1], *x2 = x_de_ptrs[2], *x3 = x_de_ptrs[3];
            alignas(64) int8_t st[2][128];
            for (int j = 0; j < 32; j += 2) {
                if (pref_mode != 0 && j + 2 < 32) {
                    prefetch_row_hint(pb + (size_t)(j + 2) * ps, ps, pref_mode);
                    prefetch_row_hint(pb + (size_t)(j + 3) * ps, ps, pref_mode);
                }
                const uint8_t* p0 = pb + (size_t)j * ps, *p1 = p0 + ps;
                const uint8_t* s0 = sb + (size_t)j * ss, *s1 = s0 + ss;
                const float* xp0 = x0, *xp1 = x1, *xp2 = x2, *xp3 = x3;
                __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
                __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
                auto prod = [&](int idx) {
                    int8_t* sp = st[idx];
                    const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0)); p0 += 32;
                    const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1)); p1 += 32;
                    _mm256_store_si256(reinterpret_cast<__m256i*>(sp +  0), _mm256_shuffle_epi8(lut256, _mm256_and_si256(r0, mlo256)));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(sp + 32), _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(r0, 4), mlo256)));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(sp + 64), _mm256_shuffle_epi8(lut256, _mm256_and_si256(r1, mlo256)));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(sp + 96), _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(r1, 4), mlo256)));
                };
                auto cons_sub = [&](const int8_t* sp, int boff, int b) {
                    const __m256 v0 = _mm256_broadcast_ss(&kE8M0Full[s0[b]]);
                    const __m256 v1 = _mm256_broadcast_ss(&kE8M0Full[s1[b]]);
                    __m256i i0, i1;
                    auto step_r = [&](int row_off, __m256& a0, __m256& a1, __m256& a2, __m256& a3, __m256 vs) {
                        i0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sp + boff + row_off)));
                        i1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sp + boff + row_off + 8)));
                        __m256 w0 = _mm256_cvtepi32_ps(i0), w1 = _mm256_cvtepi32_ps(i1);
                        __m256 b0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xp0)), b1 = _mm256_mul_ps(w0, _mm256_loadu_ps(xp1));
                        __m256 b2 = _mm256_mul_ps(w0, _mm256_loadu_ps(xp2)), b3 = _mm256_mul_ps(w0, _mm256_loadu_ps(xp3));
                        b0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp0 +  8), b0); b1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp1 +  8), b1);
                        b2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp2 +  8), b2); b3 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp3 +  8), b3);
                        i0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sp + boff + row_off + 32)));
                        i1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sp + boff + row_off + 40)));
                        w0 = _mm256_cvtepi32_ps(i0); w1 = _mm256_cvtepi32_ps(i1);
                        b0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp0 + 16), b0); b1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp1 + 16), b1);
                        b2 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp2 + 16), b2); b3 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp3 + 16), b3);
                        b0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp0 + 24), b0); b1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp1 + 24), b1);
                        b2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp2 + 24), b2); b3 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp3 + 24), b3);
                        a0 = _mm256_fmadd_ps(b0, vs, a0); a1 = _mm256_fmadd_ps(b1, vs, a1);
                        a2 = _mm256_fmadd_ps(b2, vs, a2); a3 = _mm256_fmadd_ps(b3, vs, a3);
                    };
                    step_r( 0, a00, a01, a02, a03, v0);
                    step_r(64, a10, a11, a12, a13, v1);
                    xp0 += 32; xp1 += 32; xp2 += 32; xp3 += 32;
                };
                if (nb2 > 0) {
                    prod(0);
                    for (int b2 = 0; b2 + 1 < nb2; ++b2) {
                        prod((b2 + 1) & 1);
                        cons_sub(st[b2 & 1], 0, b2 * 2);
                        cons_sub(st[b2 & 1], 16, b2 * 2 + 1);
                    }
                    cons_sub(st[(nb2 - 1) & 1], 0, (nb2 - 1) * 2);
                    cons_sub(st[(nb2 - 1) & 1], 16, (nb2 - 1) * 2 + 1);
                }
                const __m128 s0_4 = _mm_mul_ps(hsum4_ps_avx2(a00, a01, a02, a03), vhalf);
                const __m128 s1_4 = _mm_mul_ps(hsum4_ps_avx2(a10, a11, a12, a13), vhalf);
                if (out_stride == 4) {
                    _mm_storeu_ps(out_base + j * 4, s0_4);
                    _mm_storeu_ps(out_base + (j + 1) * 4, s1_4);
                } else {
                    float t0[4], t1[4]; _mm_storeu_ps(t0, s0_4); _mm_storeu_ps(t1, s1_4);
                    for (int m = 0; m < 4; ++m) {
                        out_base[j * out_stride + m] = t0[m];
                        out_base[(j + 1) * out_stride + m] = t1[m];
                    }
                }
            }
            return;
        }
    }
    if (cnt == 1) {
        const float* x_de = x_de_ptrs[0];
        for (int j = 0; j < 32; j += 4) {
            if (pref_mode != 0 && j + 4 < 32) {
                // LFB-safe: 1 cacheline of scale + 1st half of next 2 rows (avoids overflowing 10-entry Broadwell LFB!)
                const uint8_t* pnp = pb + (size_t)(j + 4) * ps;
                const uint8_t* pns = sb + (size_t)(j + 4) * ss;
                if (pref_mode == 3) {
                    _mm_prefetch(reinterpret_cast<const char*>(pnp), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(pnp + ps), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(pns), _MM_HINT_NTA);
                } else {
                    const int hint = (pref_mode == 2) ? _MM_HINT_T1 : _MM_HINT_T0;
                    for (int r = 0; r < 4; ++r) {
                        const uint8_t* rp = pb + (size_t)(j + 4 + r) * ps;
                        if (hint == _MM_HINT_T0) {
                            _mm_prefetch(reinterpret_cast<const char*>(rp), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(rp + 192), _MM_HINT_T0);
                        } else {
                            _mm_prefetch(reinterpret_cast<const char*>(rp), _MM_HINT_T1);
                            _mm_prefetch(reinterpret_cast<const char*>(rp + 192), _MM_HINT_T1);
                        }
                    }
                    if (hint == _MM_HINT_T0) _mm_prefetch(reinterpret_cast<const char*>(pns), _MM_HINT_T0);
                    else _mm_prefetch(reinterpret_cast<const char*>(pns), _MM_HINT_T1);
                }
            }
            const uint8_t* p0 = pb + (size_t)j * ps, *p1 = p0 + ps, *p2 = p1 + ps, *p3 = p2 + ps;
            const uint8_t* s0 = sb + (size_t)j * ss, *s1 = s0 + ss, *s2 = s1 + ss, *s3 = s2 + ss;
            const float* xb = x_de;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const __m256 xl0 = _mm256_loadu_ps(xb +  0), xl1 = _mm256_loadu_ps(xb +  8);
                const __m256 xh0 = _mm256_loadu_ps(xb + 16), xh1 = _mm256_loadu_ps(xb + 24);
                xb += 32;
                auto do_r = [&](const uint8_t* p, uint8_t e, __m256& a) {
                    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
                    const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo));
                    const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo));
                    __m256 t0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), xl0);
                    __m256 t1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), xh0);
                    t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), xl1, t0);
                    t1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), xh1, t1);
                    a = _mm256_fmadd_ps(_mm256_add_ps(t0, t1), _mm256_broadcast_ss(&kE8M0Full[e]), a);
                };
                do_r(p0, s0[b], a0); do_r(p1, s1[b], a1); do_r(p2, s2[b], a2); do_r(p3, s3[b], a3);
                p0 += 16; p1 += 16; p2 += 16; p3 += 16;
            }
            const __m128 s4 = _mm_mul_ps(hsum4_ps_avx2(a0, a1, a2, a3), vhalf);
            if (out_stride == 1) {
                _mm_storeu_ps(out_base + j, s4);
            } else {
                float tmp[4]; _mm_storeu_ps(tmp, s4);
                for (int r = 0; r < 4; ++r) out_base[(j + r) * out_stride] = tmp[r];
            }
        }
        return;
    }

    if (cnt == 2) {
        const float* x0 = x_de_ptrs[0];
        const float* x1 = x_de_ptrs[1];
        for (int j = 0; j < 32; j += 2) {
            if (pref_mode != 0 && j + 2 < 32) {
                prefetch_row_hint(pb + (size_t)(j + 2) * ps, ps, pref_mode);
                prefetch_row_hint(pb + (size_t)(j + 3) * ps, ps, pref_mode);
            }
            const uint8_t* p0 = pb + (size_t)j * ps, *p1 = p0 + ps;
            const uint8_t* s0 = sb + (size_t)j * ss, *s1 = s0 + ss;
            const float* xp0 = x0, *xp1 = x1;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0)); p0 += 16;
                const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1)); p1 += 16;
                const __m128i l0 = _mm_shuffle_epi8(lut, _mm_and_si128(r0, mlo));
                const __m128i h0 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(r0, 4), mlo));
                const __m128i l1 = _mm_shuffle_epi8(lut, _mm_and_si128(r1, mlo));
                const __m128i h1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(r1, 4), mlo));
                __m256 b00, b01, b10, b11;
                {
                    const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(l0));
                    const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(l1));
                    const __m256 xv0 = _mm256_loadu_ps(xp0 + 0), xv1 = _mm256_loadu_ps(xp1 + 0);
                    b00 = _mm256_mul_ps(w0, xv0); b01 = _mm256_mul_ps(w0, xv1);
                    b10 = _mm256_mul_ps(w1, xv0); b11 = _mm256_mul_ps(w1, xv1);
                }
                {
                    const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(l0, 8)));
                    const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(l1, 8)));
                    const __m256 xv0 = _mm256_loadu_ps(xp0 + 8), xv1 = _mm256_loadu_ps(xp1 + 8);
                    b00 = _mm256_fmadd_ps(w0, xv0, b00); b01 = _mm256_fmadd_ps(w0, xv1, b01);
                    b10 = _mm256_fmadd_ps(w1, xv0, b10); b11 = _mm256_fmadd_ps(w1, xv1, b11);
                }
                {
                    const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(h0));
                    const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(h1));
                    const __m256 xv0 = _mm256_loadu_ps(xp0 + 16), xv1 = _mm256_loadu_ps(xp1 + 16);
                    b00 = _mm256_fmadd_ps(w0, xv0, b00); b01 = _mm256_fmadd_ps(w0, xv1, b01);
                    b10 = _mm256_fmadd_ps(w1, xv0, b10); b11 = _mm256_fmadd_ps(w1, xv1, b11);
                }
                {
                    const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(h0, 8)));
                    const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(h1, 8)));
                    const __m256 xv0 = _mm256_loadu_ps(xp0 + 24), xv1 = _mm256_loadu_ps(xp1 + 24);
                    b00 = _mm256_fmadd_ps(w0, xv0, b00); b01 = _mm256_fmadd_ps(w0, xv1, b01);
                    b10 = _mm256_fmadd_ps(w1, xv0, b10); b11 = _mm256_fmadd_ps(w1, xv1, b11);
                }
                xp0 += 32; xp1 += 32;
                const __m256 v0 = _mm256_broadcast_ss(&kE8M0Full[s0[b]]);
                const __m256 v1 = _mm256_broadcast_ss(&kE8M0Full[s1[b]]);
                a00 = _mm256_fmadd_ps(b00, v0, a00); a01 = _mm256_fmadd_ps(b01, v0, a01);
                a10 = _mm256_fmadd_ps(b10, v1, a10); a11 = _mm256_fmadd_ps(b11, v1, a11);
            }
            const __m128 s4 = _mm_mul_ps(hsum4_ps_avx2(a00, a01, a10, a11), vhalf);
            float tmp[4]; _mm_storeu_ps(tmp, s4);
            out_base[j * out_stride + 0]       = tmp[0];
            out_base[j * out_stride + 1]       = tmp[1];
            out_base[(j + 1) * out_stride + 0] = tmp[2];
            out_base[(j + 1) * out_stride + 1] = tmp[3];
        }
        return;
    }

    if (cnt == 3) {
        const float* x0 = x_de_ptrs[0];
        const float* x1 = x_de_ptrs[1];
        const float* x2 = x_de_ptrs[2];
        for (int j = 0; j < 32; ++j) {
            if (pref_mode != 0 && j + 2 < 32) {
                prefetch_row_hint(pb + (size_t)(j + 2) * ps, ps, pref_mode);
            }
            const uint8_t* p = pb + (size_t)j * ps;
            const uint8_t* s = sb + (size_t)j * ss;
            const float* p0 = x0, *p1 = x1, *p2 = x2;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); p += 16;
                const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo));
                const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo));
                const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
                const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
                const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
                const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
                __m256 b0l = _mm256_mul_ps(w0, _mm256_loadu_ps(p0));
                __m256 b1l = _mm256_mul_ps(w0, _mm256_loadu_ps(p1));
                __m256 b2l = _mm256_mul_ps(w0, _mm256_loadu_ps(p2));
                __m256 b0h = _mm256_mul_ps(w2, _mm256_loadu_ps(p0 + 16));
                __m256 b1h = _mm256_mul_ps(w2, _mm256_loadu_ps(p1 + 16));
                __m256 b2h = _mm256_mul_ps(w2, _mm256_loadu_ps(p2 + 16));
                b0l = _mm256_fmadd_ps(w1, _mm256_loadu_ps(p0 +  8), b0l);
                b1l = _mm256_fmadd_ps(w1, _mm256_loadu_ps(p1 +  8), b1l);
                b2l = _mm256_fmadd_ps(w1, _mm256_loadu_ps(p2 +  8), b2l);
                b0h = _mm256_fmadd_ps(w3, _mm256_loadu_ps(p0 + 24), b0h);
                b1h = _mm256_fmadd_ps(w3, _mm256_loadu_ps(p1 + 24), b1h);
                b2h = _mm256_fmadd_ps(w3, _mm256_loadu_ps(p2 + 24), b2h);
                p0 += 32; p1 += 32; p2 += 32;
                const __m256 vs = _mm256_broadcast_ss(&kE8M0Full[s[b]]);
                a0 = _mm256_fmadd_ps(_mm256_add_ps(b0l, b0h), vs, a0);
                a1 = _mm256_fmadd_ps(_mm256_add_ps(b1l, b1h), vs, a1);
                a2 = _mm256_fmadd_ps(_mm256_add_ps(b2l, b2h), vs, a2);
            }
            const __m128 sm = _mm_mul_ps(hsum4_ps_avx2(a0, a1, a2, a2), vhalf);
            float tmp[4]; _mm_storeu_ps(tmp, sm);
            out_base[j * out_stride + 0] = tmp[0];
            out_base[j * out_stride + 1] = tmp[1];
            out_base[j * out_stride + 2] = tmp[2];
        }
        return;
    }

    if (cnt == 4) {
        const float* x0 = x_de_ptrs[0], *x1 = x_de_ptrs[1], *x2 = x_de_ptrs[2], *x3 = x_de_ptrs[3];
        for (int j = 0; j < 32; ++j) {
            if (pref_mode != 0 && j + 2 < 32) {
                prefetch_row_hint(pb + (size_t)(j + 2) * ps, ps, pref_mode);
            }
            const uint8_t* p = pb + (size_t)j * ps;
            const uint8_t* s = sb + (size_t)j * ss;
            const float* p0 = x0, *p1 = x1, *p2 = x2, *p3 = x3;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); p += 16;
                const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo));
                const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo));
                const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
                const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
                const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
                const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
                __m256 b0 = _mm256_mul_ps(w0, _mm256_loadu_ps(p0));
                __m256 b1 = _mm256_mul_ps(w0, _mm256_loadu_ps(p1));
                __m256 b2 = _mm256_mul_ps(w0, _mm256_loadu_ps(p2));
                __m256 b3 = _mm256_mul_ps(w0, _mm256_loadu_ps(p3));
                b0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(p0 +  8), b0);
                b1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(p1 +  8), b1);
                b2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(p2 +  8), b2);
                b3 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(p3 +  8), b3);
                b0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(p0 + 16), b0);
                b1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(p1 + 16), b1);
                b2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(p2 + 16), b2);
                b3 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(p3 + 16), b3);
                b0 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(p0 + 24), b0);
                b1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(p1 + 24), b1);
                b2 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(p2 + 24), b2);
                b3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(p3 + 24), b3);
                p0 += 32; p1 += 32; p2 += 32; p3 += 32;
                const __m256 vs = _mm256_broadcast_ss(&kE8M0Full[s[b]]);
                a0 = _mm256_fmadd_ps(b0, vs, a0); a1 = _mm256_fmadd_ps(b1, vs, a1);
                a2 = _mm256_fmadd_ps(b2, vs, a2); a3 = _mm256_fmadd_ps(b3, vs, a3);
            }
            _mm_storeu_ps(out_base + j * out_stride, _mm_mul_ps(hsum4_ps_avx2(a0, a1, a2, a3), vhalf));
        }
        return;
    }

    int m = 0;
    for (; m + 4 <= cnt; m += 4) {
        nc_mxfp4_w1_block32_f32_deint_avx2_impl(pb, ps, sb, ss, x_de_ptrs + m, 4, K, out_base + m, out_stride, 0);
    }
    if (m < cnt) {
        nc_mxfp4_w1_block32_f32_deint_avx2_impl(pb, ps, sb, ss, x_de_ptrs + m, cnt - m, K, out_base + m, out_stride, 0);
    }
#else
    (void)pb; (void)ps; (void)sb; (void)ss; (void)x_de_ptrs; (void)cnt; (void)K; (void)out_base; (void)out_stride; (void)pref_mode;
#endif
}

void nc_mxfp4_w1_block32_q8_deint_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                            const NcCpuActQ8_1* const* act_de_ptrs, int cnt, int K,
                                            float* out_base, int out_stride, int pref_mode) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    if (cnt == 1 && (K & 32) == 0) {
        const NcCpuActQ8_1* act = act_de_ptrs[0];
        const int nb2 = K >> 6;
        const __m256i lut_s = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12));
        const __m256i lut_a = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,2,3,4,6,8,12, 0, 1, 2, 3, 4, 6, 8, 12));
        const __m256i mlo = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i ones8 = _mm256_set1_epi8(1);
        const __m128 vhalf = _mm_set1_ps(0.5f);
        for (int j = 0; j < 32; j += 4) {
            if (pref_mode != 0 && j + 4 < 32) {
                // LFB-safe: 1 cacheline of scale + 1st half of next 2 rows (avoids overflowing 10-entry Broadwell LFB!)
                const uint8_t* pnp = pb + (size_t)(j + 4) * ps;
                const uint8_t* pns = sb + (size_t)(j + 4) * ss;
                if (pref_mode == 3) {
                    _mm_prefetch(reinterpret_cast<const char*>(pnp), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(pnp + ps), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(pns), _MM_HINT_NTA);
                } else {
                    const int hint = (pref_mode == 2) ? _MM_HINT_T1 : _MM_HINT_T0;
                    for (int r = 0; r < 4; ++r) {
                        const uint8_t* rp = pb + (size_t)(j + 4 + r) * ps;
                        if (hint == _MM_HINT_T0) {
                            _mm_prefetch(reinterpret_cast<const char*>(rp), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(rp + 192), _MM_HINT_T0);
                        } else {
                            _mm_prefetch(reinterpret_cast<const char*>(rp), _MM_HINT_T1);
                            _mm_prefetch(reinterpret_cast<const char*>(rp + 192), _MM_HINT_T1);
                        }
                    }
                    if (hint == _MM_HINT_T0) _mm_prefetch(reinterpret_cast<const char*>(pns), _MM_HINT_T0);
                    else _mm_prefetch(reinterpret_cast<const char*>(pns), _MM_HINT_T1);
                }
            }
            const uint8_t* p0 = pb + (size_t)j * ps, *p1 = p0 + ps, *p2 = p1 + ps, *p3 = p2 + ps;
            const uint8_t* s0 = sb + (size_t)j * ss, *s1 = s0 + ss, *s2 = s1 + ss, *s3 = s2 + ss;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int b2 = 0; b2 < nb2; ++b2) {
                const int b = b2 << 1;
                const NcCpuActQ8_1& x0 = act[b], &x1 = act[b + 1];
                const __m256i ql = _mm256_set_m128i(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(x1.qs)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0.qs)));
                const __m256i qh = _mm256_set_m128i(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(x1.qs + 16)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0.qs + 16)));
                const __m256 vad = _mm256_blend_ps(_mm256_broadcast_ss(&x0.d), _mm256_broadcast_ss(&x1.d), 0xF0);
                auto do_r = [&](const uint8_t* p, const uint8_t* s, __m256& a) {
                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
                    const __m256i ilo = _mm256_and_si256(raw, mlo);
                    const __m256i ihi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mlo);
                    const __m256i hl = _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_a, ilo), _mm256_sign_epi8(ql, _mm256_shuffle_epi8(lut_s, ilo)));
                    const __m256i hh = _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_a, ihi), _mm256_sign_epi8(qh, _mm256_or_si256(raw, ones8)));
                    const __m256i d32 = _mm256_madd_epi16(_mm256_adds_epi16(hl, hh), ones16);
                    const __m256 vsw = _mm256_blend_ps(_mm256_broadcast_ss(&kE8M0Full[s[b]]), _mm256_broadcast_ss(&kE8M0Full[s[b + 1]]), 0xF0);
                    a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), _mm256_mul_ps(vsw, vad), a);
                };
                do_r(p0, s0, a0); do_r(p1, s1, a1); do_r(p2, s2, a2); do_r(p3, s3, a3);
                p0 += 32; p1 += 32; p2 += 32; p3 += 32;
            }
            const __m128 s4 = _mm_mul_ps(hsum4_ps_avx2(a0, a1, a2, a3), vhalf);
            if (out_stride == 1) {
                _mm_storeu_ps(out_base + j, s4);
            } else {
                float tmp[4]; _mm_storeu_ps(tmp, s4);
                for (int r = 0; r < 4; ++r) out_base[(j + r) * out_stride] = tmp[r];
            }
        }
        return;
    }
    nc_mxfp4_multi_tok_q8_deint_avx2_impl(pb, ps, sb, ss, act_de_ptrs, cnt, 32, K, out_base, out_stride, pref_mode);
#else
    (void)pb; (void)ps; (void)sb; (void)ss; (void)act_de_ptrs; (void)cnt; (void)K; (void)out_base; (void)out_stride; (void)pref_mode;
#endif
}


// Round 6 #3 (#410 #4): HYBRID_W2 v2 zero-spill multi-token column axpy with pre-expanded
// float32 E8M0 blk_sf_de (exact power-of-2 multiply -> KL=0.000, eliminates per-col slli+cvtepu8).
void nc_mxfp4_col_axpy_multi_deint_sf_avx2_impl(const uint8_t* cp, const float* blk_sf_de,
                                                const float* h_scaled, float* const* acc_de_ptrs,
                                                int n_act, int L) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nc = L >> 5;
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    float h05[8];
    for (int m = 0; m < n_act; ++m) h05[m] = 0.5f * h_scaled[m];
    for (int c = 0; c < nc; ++c) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp + (c << 4)));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo));
        const int off = c << 5;
        const float* sf = blk_sf_de + off;
        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(sf +  0));
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(sf +  8));
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(sf + 16));
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(sf + 24));
        for (int m = 0; m < n_act; ++m) {
            float* dst = acc_de_ptrs[m] + off;
            const __m256 h = _mm256_broadcast_ss(&h05[m]);
            _mm256_storeu_ps(dst +  0, _mm256_fmadd_ps(w0, h, _mm256_loadu_ps(dst +  0)));
            _mm256_storeu_ps(dst +  8, _mm256_fmadd_ps(w1, h, _mm256_loadu_ps(dst +  8)));
            _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(w2, h, _mm256_loadu_ps(dst + 16)));
            _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(w3, h, _mm256_loadu_ps(dst + 24)));
        }
    }
#else
    (void)cp; (void)blk_sf_de; (void)h_scaled; (void)acc_de_ptrs; (void)n_act; (void)L;
#endif
}

void nc_mxfp4_col_axpy_multi_deint_avx2_impl(const uint8_t* cp, const uint8_t* blk_s_de,
                                             const float* h_scaled, float* const* acc_de_ptrs,
                                             int n_act, int L) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nc = L >> 5;
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    __m256 vh[8];
    for (int m = 0; m < n_act; ++m) vh[m] = _mm256_set1_ps(0.5f * h_scaled[m]);
    for (int c = 0; c < nc; ++c) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp + (c << 4)));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo));
        const __m128i sl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_s_de + (c << 5)));
        const __m128i sh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_s_de + (c << 5) + 16));
        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)),
            _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(sl), 23)));
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))),
            _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(sl, 8)), 23)));
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)),
            _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(sh), 23)));
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))),
            _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(sh, 8)), 23)));
        const int off = c << 5;
        for (int m = 0; m < n_act; ++m) {
            float* dst = acc_de_ptrs[m] + off;
            const __m256 h = vh[m];
            _mm256_storeu_ps(dst +  0, _mm256_fmadd_ps(w0, h, _mm256_loadu_ps(dst +  0)));
            _mm256_storeu_ps(dst +  8, _mm256_fmadd_ps(w1, h, _mm256_loadu_ps(dst +  8)));
            _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(w2, h, _mm256_loadu_ps(dst + 16)));
            _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(w3, h, _mm256_loadu_ps(dst + 24)));
        }
    }
#else
    (void)cp; (void)blk_s_de; (void)h_scaled; (void)acc_de_ptrs; (void)n_act; (void)L;
#endif
}


namespace {
template <int R, int M>
static inline void q16_RM_b32_avx2(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                   const NcCpuActQ16* const* act, int K, float* out_base, int out_stride,
                                   int pref_mode) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 5;
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    const __m128 vhalf = _mm_set1_ps(0.5f);
    for (int j = 0; j < 32; j += R) {
        if (pref_mode != 0 && j + R < 32) {
            prefetch_row_hint(pb + (size_t)(j + R) * ps, ps, pref_mode);
            if constexpr (R >= 2) prefetch_row_hint(pb + (size_t)(j + R + 1) * ps, ps, pref_mode);
        }
        __m256 acc[R][M];
        for (int r = 0; r < R; ++r) for (int m = 0; m < M; ++m) acc[r][m] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            __m256i wl[R], wh[R];
            for (int r = 0; r < R; ++r) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb + (size_t)(j + r) * ps + (b << 4)));
                wl[r] = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo)));
                wh[r] = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo)));
            }
            for (int m = 0; m < M; ++m) {
                const __m256i xl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act[m][b].qs));
                const __m256i xh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act[m][b].qs + 16));
                const __m256 xd = _mm256_broadcast_ss(&act[m][b].d);
                for (int r = 0; r < R; ++r) {
                    const __m256i d32 = _mm256_add_epi32(_mm256_madd_epi16(wl[r], xl), _mm256_madd_epi16(wh[r], xh));
                    acc[r][m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32),
                                                _mm256_mul_ps(_mm256_broadcast_ss(&kE8M0Full[sb[(size_t)(j + r) * ss + b]]), xd),
                                                acc[r][m]);
                }
            }
        }
        if constexpr (R == 2 && M == 2) {
            const __m128 s4 = _mm_mul_ps(hsum4_ps_avx2(acc[0][0], acc[0][1], acc[1][0], acc[1][1]), vhalf);
            float tmp[4]; _mm_storeu_ps(tmp, s4);
            out_base[j * out_stride + 0] = tmp[0]; out_base[j * out_stride + 1] = tmp[1];
            out_base[(j + 1) * out_stride + 0] = tmp[2]; out_base[(j + 1) * out_stride + 1] = tmp[3];
        } else {
            for (int r = 0; r < R; ++r)
                for (int m = 0; m < M; ++m)
                    out_base[(j + r) * out_stride + m] = 0.5f * hsum256_ps_avx2(acc[r][m]);
        }
    }
#else
    (void)pb; (void)ps; (void)sb; (void)ss; (void)act; (void)K; (void)out_base; (void)out_stride; (void)pref_mode;
#endif
}
}  // namespace

void nc_quant_f32_deint_to_q16_avx2_impl(const float* x_de, NcCpuActQ16* out, int K) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 5;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vmax = _mm256_set1_ps(32767.0f);
    const __m256 vmin = _mm256_set1_ps(-32767.0f);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x_de + (b << 5);
        const __m256 v0 = _mm256_loadu_ps(xb +  0), v1 = _mm256_loadu_ps(xb +  8);
        const __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
        __m256 mx = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v0, absmask), _mm256_and_ps(v1, absmask)),
                                  _mm256_max_ps(_mm256_and_ps(v2, absmask), _mm256_and_ps(v3, absmask)));
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0x4E));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0xB1));
        const float amax = _mm_cvtss_f32(m128);
        if (amax < 1e-30f) {
            out[b].d = 0.0f;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[b].qs +  0), _mm256_setzero_si256());
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[b].qs + 16), _mm256_setzero_si256());
            continue;
        }
        out[b].d = amax / 32767.0f;
        const __m256 inv = _mm256_set1_ps(32767.0f / amax);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(v0, inv))));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(v1, inv))));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(v2, inv))));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(v3, inv))));
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[b].qs +  0), p01);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[b].qs + 16), p23);
    }
#else
    (void)x_de; (void)out; (void)K;
#endif
}

namespace {
template <bool USE_PREF>
__attribute__((noinline))
void q16_m3_3x3_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                     const NcCpuActQ16* a0, const NcCpuActQ16* a1, const NcCpuActQ16* a2,
                     int K, float* out_base, int out_stride, int pref_mode) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 5;
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    int j = 0;
    for (; j + 3 <= 32; j += 3) {
        if constexpr (USE_PREF) {
            if (j + 3 < 32) {
                prefetch_row_hint(pb + static_cast<size_t>(j + 3) * ps, ps, pref_mode);
                prefetch_row_hint(pb + static_cast<size_t>(j + 4) * ps, ps, pref_mode);
            }
        }
        __m256 acc[3][3];
        for (int r = 0; r < 3; ++r) for (int m = 0; m < 3; ++m) acc[r][m] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const __m256i x0l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0[b].qs));
            const __m256i x0h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0[b].qs + 16));
            const __m256i x1l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1[b].qs));
            const __m256i x1h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1[b].qs + 16));
            const __m256i x2l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a2[b].qs));
            const __m256i x2h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a2[b].qs + 16));
            for (int r = 0; r < 3; ++r) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb + static_cast<size_t>(j + r) * ps + (b << 4)));
                const __m256i wl = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo)));
                const __m256i wh = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo)));
                const __m256 vsw = _mm256_broadcast_ss(&kE8M0Full[sb[static_cast<size_t>(j + r) * ss + b]]);
                acc[r][0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_madd_epi16(wl, x0l), _mm256_madd_epi16(wh, x0h))),
                                            _mm256_mul_ps(vsw, _mm256_broadcast_ss(&a0[b].d)), acc[r][0]);
                acc[r][1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_madd_epi16(wl, x1l), _mm256_madd_epi16(wh, x1h))),
                                            _mm256_mul_ps(vsw, _mm256_broadcast_ss(&a1[b].d)), acc[r][1]);
                acc[r][2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_madd_epi16(wl, x2l), _mm256_madd_epi16(wh, x2h))),
                                            _mm256_mul_ps(vsw, _mm256_broadcast_ss(&a2[b].d)), acc[r][2]);
            }
        }
        for (int r = 0; r < 3; ++r) {
            out_base[(j + r) * out_stride + 0] = 0.5f * hsum256_ps_avx2(acc[r][0]);
            out_base[(j + r) * out_stride + 1] = 0.5f * hsum256_ps_avx2(acc[r][1]);
            out_base[(j + r) * out_stride + 2] = 0.5f * hsum256_ps_avx2(acc[r][2]);
        }
    }
    for (; j < 32; j += 2) {
        __m256 acc[2][3];
        for (int r = 0; r < 2; ++r) for (int m = 0; m < 3; ++m) acc[r][m] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const __m256i x0l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0[b].qs));
            const __m256i x0h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0[b].qs + 16));
            const __m256i x1l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1[b].qs));
            const __m256i x1h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1[b].qs + 16));
            const __m256i x2l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a2[b].qs));
            const __m256i x2h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a2[b].qs + 16));
            for (int r = 0; r < 2; ++r) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb + static_cast<size_t>(j + r) * ps + (b << 4)));
                const __m256i wl = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo)));
                const __m256i wh = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo)));
                const __m256 vsw = _mm256_broadcast_ss(&kE8M0Full[sb[static_cast<size_t>(j + r) * ss + b]]);
                acc[r][0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_madd_epi16(wl, x0l), _mm256_madd_epi16(wh, x0h))),
                                            _mm256_mul_ps(vsw, _mm256_broadcast_ss(&a0[b].d)), acc[r][0]);
                acc[r][1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_madd_epi16(wl, x1l), _mm256_madd_epi16(wh, x1h))),
                                            _mm256_mul_ps(vsw, _mm256_broadcast_ss(&a1[b].d)), acc[r][1]);
                acc[r][2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_madd_epi16(wl, x2l), _mm256_madd_epi16(wh, x2h))),
                                            _mm256_mul_ps(vsw, _mm256_broadcast_ss(&a2[b].d)), acc[r][2]);
            }
        }
        for (int r = 0; r < 2; ++r) {
            out_base[(j + r) * out_stride + 0] = 0.5f * hsum256_ps_avx2(acc[r][0]);
            out_base[(j + r) * out_stride + 1] = 0.5f * hsum256_ps_avx2(acc[r][1]);
            out_base[(j + r) * out_stride + 2] = 0.5f * hsum256_ps_avx2(acc[r][2]);
        }
    }
#else
    (void)pb; (void)ps; (void)sb; (void)ss; (void)a0; (void)a1; (void)a2; (void)K; (void)out_base; (void)out_stride; (void)pref_mode;
#endif
}
inline void q16_m3_r4_wonce_avx2(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                 const NcCpuActQ16* a0, const NcCpuActQ16* a1, const NcCpuActQ16* a2,
                                 int K, float* out_base, int out_stride, int pref_mode) noexcept {
    if (pref_mode == 0) q16_m3_3x3_impl<false>(pb, ps, sb, ss, a0, a1, a2, K, out_base, out_stride, 0);
    else                q16_m3_3x3_impl<true>(pb, ps, sb, ss, a0, a1, a2, K, out_base, out_stride, pref_mode);
}
}  // namespace

void nc_mxfp4_w1_block32_q16_deint_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                             const NcCpuActQ16* const* act_de_ptrs, int cnt, int K,
                                             float* out_base, int out_stride, int pref_mode) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    if (cnt == 1 && (K & 63) == 0) {
        const NcCpuActQ16* act = act_de_ptrs[0];
        const int nb2 = K >> 6;
        const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12));
        const __m256i mlo = _mm256_set1_epi8(0x0F);
        const __m128 vhalf = _mm_set1_ps(0.5f);
        for (int j = 0; j < 32; j += 4) {
            if (pref_mode != 0 && j + 4 < 32) {
                const uint8_t* pnp = pb + (size_t)(j + 4) * ps;
                const uint8_t* pns = sb + (size_t)(j + 4) * ss;
                if (pref_mode == 3) {
                    _mm_prefetch(reinterpret_cast<const char*>(pnp), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(pnp + ps), _MM_HINT_NTA);
                    _mm_prefetch(reinterpret_cast<const char*>(pns), _MM_HINT_NTA);
                } else {
                    const int hint = (pref_mode == 2) ? _MM_HINT_T1 : _MM_HINT_T0;
                    for (int r = 0; r < 4; ++r) {
                        const uint8_t* rp = pb + (size_t)(j + 4 + r) * ps;
                        if (hint == _MM_HINT_T0) {
                            _mm_prefetch(reinterpret_cast<const char*>(rp), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(rp + 192), _MM_HINT_T0);
                        } else {
                            _mm_prefetch(reinterpret_cast<const char*>(rp), _MM_HINT_T1);
                            _mm_prefetch(reinterpret_cast<const char*>(rp + 192), _MM_HINT_T1);
                        }
                    }
                    if (hint == _MM_HINT_T0) _mm_prefetch(reinterpret_cast<const char*>(pns), _MM_HINT_T0);
                    else _mm_prefetch(reinterpret_cast<const char*>(pns), _MM_HINT_T1);
                }
            }
            const uint8_t* p0 = pb + (size_t)j * ps, *p1 = p0 + ps, *p2 = p1 + ps, *p3 = p2 + ps;
            const uint8_t* s0 = sb + (size_t)j * ss, *s1 = s0 + ss, *s2 = s1 + ss, *s3 = s2 + ss;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int b2 = 0; b2 < nb2; ++b2) {
                const int b = b2 << 1;
                const __m256i x0l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act[b].qs));
                const __m256i x0h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act[b].qs + 16));
                const __m256i x1l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act[b + 1].qs));
                const __m256i x1h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act[b + 1].qs + 16));
                const __m256 xd0 = _mm256_broadcast_ss(&act[b].d);
                const __m256 xd1 = _mm256_broadcast_ss(&act[b + 1].d);
                auto do_r = [&](const uint8_t* p, const uint8_t* s, __m256& a) {
                    const __m256i r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
                    const __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(r, mlo));
                    const __m256i hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r, 4), mlo));
                    const __m256i d0 = _mm256_add_epi32(
                        _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(lo)), x0l),
                        _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(hi)), x0h));
                    const __m256i d1 = _mm256_add_epi32(
                        _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(lo, 1)), x1l),
                        _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(hi, 1)), x1h));
                    a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_mul_ps(_mm256_broadcast_ss(&kE8M0Full[s[b]]), xd0), a);
                    a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_mul_ps(_mm256_broadcast_ss(&kE8M0Full[s[b + 1]]), xd1), a);
                };
                do_r(p0, s0, a0); do_r(p1, s1, a1); do_r(p2, s2, a2); do_r(p3, s3, a3);
                p0 += 32; p1 += 32; p2 += 32; p3 += 32;
            }
            const __m128 s4 = _mm_mul_ps(hsum4_ps_avx2(a0, a1, a2, a3), vhalf);
            if (out_stride == 1) _mm_storeu_ps(out_base + j, s4);
            else { float tmp[4]; _mm_storeu_ps(tmp, s4); for (int r = 0; r < 4; ++r) out_base[(j + r) * out_stride] = tmp[r]; }
        }
        return;
    }
    if (cnt == 1) { q16_RM_b32_avx2<4, 1>(pb, ps, sb, ss, act_de_ptrs, K, out_base, out_stride, pref_mode); return; }
    if (cnt == 2) { q16_RM_b32_avx2<2, 2>(pb, ps, sb, ss, act_de_ptrs, K, out_base, out_stride, pref_mode); return; }
    if (cnt == 3) { q16_m3_r4_wonce_avx2(pb, ps, sb, ss, act_de_ptrs[0], act_de_ptrs[1], act_de_ptrs[2], K, out_base, out_stride, pref_mode); return; }
    if (cnt == 4) { q16_RM_b32_avx2<2, 4>(pb, ps, sb, ss, act_de_ptrs, K, out_base, out_stride, pref_mode); return; }
    // #320 Phase 0: route cnt >= 5 to L1d F32 SGEMM (unpacks W1 once into 12 KB L1d instead of 4+(1|2) passes).
    if (cnt >= 5 && cnt <= 32 && ((K & 31) == 0) && K <= 768) {
        alignas(64) float x_buf[8][768];
        const float* x_ptrs[32];
        const int nb = K >> 5;
        int m_base = 0;
        while (m_base < cnt) {
            const int chunk = std::min(8, cnt - m_base);
            for (int mi = 0; mi < chunk; ++mi) {
                const NcCpuActQ16* q = act_de_ptrs[m_base + mi];
                float* dst = x_buf[mi];
                for (int b = 0; b < nb; ++b) {
                    const __m256 vd = _mm256_broadcast_ss(&q[b].d);
                    const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q[b].qs));
                    const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q[b].qs + 8));
                    const __m128i q2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q[b].qs + 16));
                    const __m128i q3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q[b].qs + 24));
                    _mm256_storeu_ps(dst + (b << 5) + 0,  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(q0)), vd));
                    _mm256_storeu_ps(dst + (b << 5) + 8,  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(q1)), vd));
                    _mm256_storeu_ps(dst + (b << 5) + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(q2)), vd));
                    _mm256_storeu_ps(dst + (b << 5) + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(q3)), vd));
                }
                x_ptrs[mi] = dst;
            }
            nc_mxfp4_w1_block32_f32_l1_sgemm_avx2_impl(
                pb, ps, sb, ss, x_ptrs, chunk, K,
                out_base + m_base, out_stride, (m_base == 0) ? pref_mode : 0);
            m_base += chunk;
        }
        return;
    }
    int m = 0;
    for (; m + 4 <= cnt; m += 4)
        q16_RM_b32_avx2<2, 4>(pb, ps, sb, ss, act_de_ptrs + m, K, out_base + m, out_stride, (m == 0) ? pref_mode : 0);
    if (m < cnt)
        nc_mxfp4_w1_block32_q16_deint_avx2_impl(pb, ps, sb, ss, act_de_ptrs + m, cnt - m, K, out_base + m, out_stride, 0);
#else
    (void)pb; (void)ps; (void)sb; (void)ss; (void)act_de_ptrs; (void)cnt; (void)K; (void)out_base; (void)out_stride; (void)pref_mode;
#endif
}

// Round 3 #1: L1d-resident MXFP4 W1 pre-dequant + pure F32 4r x 3m SGEMM microkernel.
// Unpacks 4 rows of W1[b] into 12 KB L1d-hot wf[4][768] ONCE for ALL cnt tokens (up to 32),
// then executes pure F32 vfmadd231ps (2x FMA/cyc on Broadwell p0+p1, 0 spills, 100% lossless).
void nc_mxfp4_w1_block32_f32_l1_sgemm_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                                const float* const* x_de_ptrs, int cnt, int K,
                                                float* out_base, int out_stride, int pref_mode) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    if (cnt <= 0 || K <= 0) return;
    if ((K & 31) != 0 || K > 768) {
        // Fallback for non-multiple-of-32 or oversized K (never hit for NemoChonk H=768).
        int m = 0;
        for (; m + 4 <= cnt; m += 4)
            nc_mxfp4_w1_block32_f32_deint_avx2_impl(pb, ps, sb, ss, x_de_ptrs + m, 4, K, out_base + m, out_stride, (m == 0) ? pref_mode : 0);
        if (m < cnt)
            nc_mxfp4_w1_block32_f32_deint_avx2_impl(pb, ps, sb, ss, x_de_ptrs + m, cnt - m, K, out_base + m, out_stride, 0);
        return;
    }
    const int nb = K >> 5;
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    alignas(64) float wf[4][768];

    for (int j = 0; j < 32; j += 4) {
        // Pass 1: E2M1 + E8M0 -> L1d-hot float wf[4][K] (12 KB << 32 KB L1d) ONCE for all cnt tokens.
        // Layout matches x_de_buf_ deinterleaved order: [lo0..7, lo8..15, hi0..7, hi8..15] per 32-elem block.
        for (int r = 0; r < 4; ++r) {
            const uint8_t* p = pb + static_cast<size_t>(j + r) * ps;
            const uint8_t* s = sb + static_cast<size_t>(j + r) * ss;
            float* dst = wf[r];
            for (int b = 0; b < nb; ++b) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + (b << 4)));
                const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo));
                const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo));
                const __m256 vsc = _mm256_broadcast_ss(&kE8M0Full[s[b]]);
                _mm256_store_ps(dst + (b << 5) +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vsc));
                _mm256_store_ps(dst + (b << 5) +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vsc));
                _mm256_store_ps(dst + (b << 5) + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vsc));
                _mm256_store_ps(dst + (b << 5) + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vsc));
            }
        }
        // Hide next 4-row DRAM fetch behind Pass 2 pure L1d FMA compute.
        if (pref_mode != 0 && j + 4 < 32) {
            for (int r = 0; r < 4; ++r) {
                prefetch_row_hint(pb + static_cast<size_t>(j + 4 + r) * ps, ps, pref_mode);
            }
            const int hint = (pref_mode == 3) ? _MM_HINT_NTA : ((pref_mode == 2) ? _MM_HINT_T1 : _MM_HINT_T0);
            const char* pns = reinterpret_cast<const char*>(sb + static_cast<size_t>(j + 4) * ss);
            if (hint == _MM_HINT_NTA) _mm_prefetch(pns, _MM_HINT_NTA);
            else if (hint == _MM_HINT_T1) _mm_prefetch(pns, _MM_HINT_T1);
            else _mm_prefetch(pns, _MM_HINT_T0);
        }

        // Pass 2: pure F32 FMA microkernel (4 rows x 3 tokens = 12 accs + 3 x + 1 w = 16 YMMs, 0 spills).
        const float* w0 = wf[0];
        const float* w1 = wf[1];
        const float* w2 = wf[2];
        const float* w3 = wf[3];
        int m = 0;
        for (; m + 3 <= cnt; m += 3) {
            __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00;
            __m256 a10 = a00, a11 = a00, a12 = a00;
            __m256 a20 = a00, a21 = a00, a22 = a00;
            __m256 a30 = a00, a31 = a00, a32 = a00;
            const float* x0 = x_de_ptrs[m];
            const float* x1 = x_de_ptrs[m + 1];
            const float* x2 = x_de_ptrs[m + 2];
            for (int k = 0; k < K; k += 8) {
                const __m256 vx0 = _mm256_loadu_ps(x0 + k);
                const __m256 vx1 = _mm256_loadu_ps(x1 + k);
                const __m256 vx2 = _mm256_loadu_ps(x2 + k);
                __m256 w;
                w = _mm256_load_ps(w0 + k); a00 = _mm256_fmadd_ps(w, vx0, a00); a01 = _mm256_fmadd_ps(w, vx1, a01); a02 = _mm256_fmadd_ps(w, vx2, a02);
                w = _mm256_load_ps(w1 + k); a10 = _mm256_fmadd_ps(w, vx0, a10); a11 = _mm256_fmadd_ps(w, vx1, a11); a12 = _mm256_fmadd_ps(w, vx2, a12);
                w = _mm256_load_ps(w2 + k); a20 = _mm256_fmadd_ps(w, vx0, a20); a21 = _mm256_fmadd_ps(w, vx1, a21); a22 = _mm256_fmadd_ps(w, vx2, a22);
                w = _mm256_load_ps(w3 + k); a30 = _mm256_fmadd_ps(w, vx0, a30); a31 = _mm256_fmadd_ps(w, vx1, a31); a32 = _mm256_fmadd_ps(w, vx2, a32);
            }
            out_base[(j + 0) * out_stride + m + 0] = 0.5f * hsum256_ps_avx2(a00);
            out_base[(j + 0) * out_stride + m + 1] = 0.5f * hsum256_ps_avx2(a01);
            out_base[(j + 0) * out_stride + m + 2] = 0.5f * hsum256_ps_avx2(a02);
            out_base[(j + 1) * out_stride + m + 0] = 0.5f * hsum256_ps_avx2(a10);
            out_base[(j + 1) * out_stride + m + 1] = 0.5f * hsum256_ps_avx2(a11);
            out_base[(j + 1) * out_stride + m + 2] = 0.5f * hsum256_ps_avx2(a12);
            out_base[(j + 2) * out_stride + m + 0] = 0.5f * hsum256_ps_avx2(a20);
            out_base[(j + 2) * out_stride + m + 1] = 0.5f * hsum256_ps_avx2(a21);
            out_base[(j + 2) * out_stride + m + 2] = 0.5f * hsum256_ps_avx2(a22);
            out_base[(j + 3) * out_stride + m + 0] = 0.5f * hsum256_ps_avx2(a30);
            out_base[(j + 3) * out_stride + m + 1] = 0.5f * hsum256_ps_avx2(a31);
            out_base[(j + 3) * out_stride + m + 2] = 0.5f * hsum256_ps_avx2(a32);
        }
        if (m + 2 <= cnt) {
            __m256 a00 = _mm256_setzero_ps(), a01 = a00;
            __m256 a10 = a00, a11 = a00, a20 = a00, a21 = a00, a30 = a00, a31 = a00;
            const float* x0 = x_de_ptrs[m];
            const float* x1 = x_de_ptrs[m + 1];
            for (int k = 0; k < K; k += 8) {
                const __m256 vx0 = _mm256_loadu_ps(x0 + k);
                const __m256 vx1 = _mm256_loadu_ps(x1 + k);
                __m256 w;
                w = _mm256_load_ps(w0 + k); a00 = _mm256_fmadd_ps(w, vx0, a00); a01 = _mm256_fmadd_ps(w, vx1, a01);
                w = _mm256_load_ps(w1 + k); a10 = _mm256_fmadd_ps(w, vx0, a10); a11 = _mm256_fmadd_ps(w, vx1, a11);
                w = _mm256_load_ps(w2 + k); a20 = _mm256_fmadd_ps(w, vx0, a20); a21 = _mm256_fmadd_ps(w, vx1, a21);
                w = _mm256_load_ps(w3 + k); a30 = _mm256_fmadd_ps(w, vx0, a30); a31 = _mm256_fmadd_ps(w, vx1, a31);
            }
            out_base[(j + 0) * out_stride + m + 0] = 0.5f * hsum256_ps_avx2(a00);
            out_base[(j + 0) * out_stride + m + 1] = 0.5f * hsum256_ps_avx2(a01);
            out_base[(j + 1) * out_stride + m + 0] = 0.5f * hsum256_ps_avx2(a10);
            out_base[(j + 1) * out_stride + m + 1] = 0.5f * hsum256_ps_avx2(a11);
            out_base[(j + 2) * out_stride + m + 0] = 0.5f * hsum256_ps_avx2(a20);
            out_base[(j + 2) * out_stride + m + 1] = 0.5f * hsum256_ps_avx2(a21);
            out_base[(j + 3) * out_stride + m + 0] = 0.5f * hsum256_ps_avx2(a30);
            out_base[(j + 3) * out_stride + m + 1] = 0.5f * hsum256_ps_avx2(a31);
            m += 2;
        }
        if (m < cnt) {
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            const float* x0 = x_de_ptrs[m];
            for (int k = 0; k < K; k += 8) {
                const __m256 vx0 = _mm256_loadu_ps(x0 + k);
                a0 = _mm256_fmadd_ps(_mm256_load_ps(w0 + k), vx0, a0);
                a1 = _mm256_fmadd_ps(_mm256_load_ps(w1 + k), vx0, a1);
                a2 = _mm256_fmadd_ps(_mm256_load_ps(w2 + k), vx0, a2);
                a3 = _mm256_fmadd_ps(_mm256_load_ps(w3 + k), vx0, a3);
            }
            out_base[(j + 0) * out_stride + m] = 0.5f * hsum256_ps_avx2(a0);
            out_base[(j + 1) * out_stride + m] = 0.5f * hsum256_ps_avx2(a1);
            out_base[(j + 2) * out_stride + m] = 0.5f * hsum256_ps_avx2(a2);
            out_base[(j + 3) * out_stride + m] = 0.5f * hsum256_ps_avx2(a3);
        }
    }
#else
    (void)pb; (void)ps; (void)sb; (void)ss; (void)x_de_ptrs; (void)cnt; (void)K; (void)out_base; (void)out_stride; (void)pref_mode;
#endif
}

// Round 3 #3: Pre-expanded E8M0 float32 scale deinterleave + zero-p5 sparse W2 col-axpy (bit-exact 0.00e+00).
// Hoisting blk_s_de[768] (u8) -> blk_sf_de[768] (f32) once per 32-row block eliminates 4x (vpmovzxbd+vpslld)
// per b4/b2/b1 call (+14.8% faster b4_deint: 35.06 -> 30.55 us/exp on Broadwell-EP).
void nc_deinterleave_u8_to_f32_block32_avx2_impl(const uint8_t* s, float* s_sf_de, int L) noexcept {
#if defined(__AVX2__)
    const __m128i idx = _mm_setr_epi8(0,2,4,6,8,10,12,14, 1,3,5,7,9,11,13,15);
    const int nc = L >> 5;
    for (int c = 0; c < nc; ++c) {
        const __m128i v0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + (c << 5))), idx);
        const __m128i v1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + (c << 5) + 16)), idx);
        float* d = s_sf_de + (c << 5);
        _mm256_storeu_ps(d +  0, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(v0), 23)));
        _mm256_storeu_ps(d +  8, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(v1), 23)));
        _mm256_storeu_ps(d + 16, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(v0, 8)), 23)));
        _mm256_storeu_ps(d + 24, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(v1, 8)), 23)));
    }
#else
    for (int c = 0; c < (L >> 5); ++c) {
        const uint8_t* p = s + (c << 5); float* d = s_sf_de + (c << 5);
        for (int j = 0; j < 16; ++j) {
            uint32_t b0 = static_cast<uint32_t>(p[2*j]) << 23;
            uint32_t b1 = static_cast<uint32_t>(p[2*j+1]) << 23;
            std::memcpy(d + j, &b0, 4);
            std::memcpy(d + 16 + j, &b1, 4);
        }
    }
#endif
}

void nc_mxfp4_col_axpy_b4_deint_sf_avx2_impl(const uint8_t* const cp[4], const float* blk_sf_de,
                                             const float h4[4], float* acc_de, int L) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nc = L >> 5;
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    const __m256 vh0 = _mm256_set1_ps(0.5f * h4[0]);
    const __m256 vh1 = _mm256_set1_ps(0.5f * h4[1]);
    const __m256 vh2 = _mm256_set1_ps(0.5f * h4[2]);
    const __m256 vh3 = _mm256_set1_ps(0.5f * h4[3]);
    if ((L & 63) == 0 && L >= 64) {
        const int nc2 = L >> 6;
        const __m256i lut256 = _mm256_broadcastsi128_si256(lut);
        const __m256i mlo256 = _mm256_set1_epi8(0x0F);
        alignas(64) int8_t st[2][256];
        auto prod = [&](int idx, int off) {
            int8_t* sp = st[idx];
            auto one = [&](const uint8_t* p, int o) {
                const __m256i r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + off));
                _mm256_store_si256(reinterpret_cast<__m256i*>(sp + o),      _mm256_shuffle_epi8(lut256, _mm256_and_si256(r, mlo256)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(sp + o + 32), _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(r, 4), mlo256)));
            };
            one(cp[0], 0); one(cp[1], 64); one(cp[2], 128); one(cp[3], 192);
        };
        auto cons = [&](const int8_t* sp, int boff, int c) {
            auto ld4 = [&](int o, __m256& w0, __m256& w1, __m256& w2, __m256& w3) {
                // Round 8 #8E: intrinsics without asm volatile("memory") barrier let GCC overlap
                // prod/cons on st[2][256] and fold 8B loads directly into vpmovsxbd (+7.4% b4!).
                const int8_t* pl = sp + o + boff;
                const int8_t* ph = pl + 32;
                w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pl))));
                w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pl + 8))));
                w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ph))));
                w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ph + 8))));
            };
            __m256 s0, s1, s2, s3;
            { __m256 w0,w1,w2,w3; ld4(  0,w0,w1,w2,w3); s0=_mm256_mul_ps(w0,vh0); s1=_mm256_mul_ps(w1,vh0); s2=_mm256_mul_ps(w2,vh0); s3=_mm256_mul_ps(w3,vh0); }
            { __m256 w0,w1,w2,w3; ld4( 64,w0,w1,w2,w3); s0=_mm256_fmadd_ps(w0,vh1,s0); s1=_mm256_fmadd_ps(w1,vh1,s1); s2=_mm256_fmadd_ps(w2,vh1,s2); s3=_mm256_fmadd_ps(w3,vh1,s3); }
            { __m256 w0,w1,w2,w3; ld4(128,w0,w1,w2,w3); s0=_mm256_fmadd_ps(w0,vh2,s0); s1=_mm256_fmadd_ps(w1,vh2,s1); s2=_mm256_fmadd_ps(w2,vh2,s2); s3=_mm256_fmadd_ps(w3,vh2,s3); }
            { __m256 w0,w1,w2,w3; ld4(192,w0,w1,w2,w3); s0=_mm256_fmadd_ps(w0,vh3,s0); s1=_mm256_fmadd_ps(w1,vh3,s1); s2=_mm256_fmadd_ps(w2,vh3,s2); s3=_mm256_fmadd_ps(w3,vh3,s3); }
            const float* sf = blk_sf_de + (c << 5);
            float* dst = acc_de + (c << 5);
            _mm256_storeu_ps(dst +  0, _mm256_fmadd_ps(s0, _mm256_loadu_ps(sf +  0), _mm256_loadu_ps(dst +  0)));
            _mm256_storeu_ps(dst +  8, _mm256_fmadd_ps(s1, _mm256_loadu_ps(sf +  8), _mm256_loadu_ps(dst +  8)));
            _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(s2, _mm256_loadu_ps(sf + 16), _mm256_loadu_ps(dst + 16)));
            _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(s3, _mm256_loadu_ps(sf + 24), _mm256_loadu_ps(dst + 24)));
        };
        prod(0, 0);
        for (int c2 = 0; c2 + 1 < nc2; ++c2) {
            prod((c2 + 1) & 1, (c2 + 1) << 5);
            cons(st[c2 & 1], 0, c2 * 2);
            cons(st[c2 & 1], 16, c2 * 2 + 1);
        }
        cons(st[(nc2 - 1) & 1], 0, (nc2 - 1) * 2);
        cons(st[(nc2 - 1) & 1], 16, (nc2 - 1) * 2 + 1);
        return;
    }
    for (int c = 0; c < nc; ++c) {
        const int off = c << 4;
        auto load_col = [&](const uint8_t* p, __m256& w0, __m256& w1, __m256& w2, __m256& w3) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + off));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo));
            w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
            w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
            w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
            w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
        };
        __m256 s0, s1, s2, s3;
        { __m256 w0,w1,w2,w3; load_col(cp[0],w0,w1,w2,w3); s0=_mm256_mul_ps(w0,vh0); s1=_mm256_mul_ps(w1,vh0); s2=_mm256_mul_ps(w2,vh0); s3=_mm256_mul_ps(w3,vh0); }
        { __m256 w0,w1,w2,w3; load_col(cp[1],w0,w1,w2,w3); s0=_mm256_fmadd_ps(w0,vh1,s0); s1=_mm256_fmadd_ps(w1,vh1,s1); s2=_mm256_fmadd_ps(w2,vh1,s2); s3=_mm256_fmadd_ps(w3,vh1,s3); }
        { __m256 w0,w1,w2,w3; load_col(cp[2],w0,w1,w2,w3); s0=_mm256_fmadd_ps(w0,vh2,s0); s1=_mm256_fmadd_ps(w1,vh2,s1); s2=_mm256_fmadd_ps(w2,vh2,s2); s3=_mm256_fmadd_ps(w3,vh2,s3); }
        { __m256 w0,w1,w2,w3; load_col(cp[3],w0,w1,w2,w3); s0=_mm256_fmadd_ps(w0,vh3,s0); s1=_mm256_fmadd_ps(w1,vh3,s1); s2=_mm256_fmadd_ps(w2,vh3,s2); s3=_mm256_fmadd_ps(w3,vh3,s3); }
        const float* sf = blk_sf_de + (c << 5);
        float* dst = acc_de + (c << 5);
        _mm256_storeu_ps(dst +  0, _mm256_fmadd_ps(s0, _mm256_loadu_ps(sf +  0), _mm256_loadu_ps(dst +  0)));
        _mm256_storeu_ps(dst +  8, _mm256_fmadd_ps(s1, _mm256_loadu_ps(sf +  8), _mm256_loadu_ps(dst +  8)));
        _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(s2, _mm256_loadu_ps(sf + 16), _mm256_loadu_ps(dst + 16)));
        _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(s3, _mm256_loadu_ps(sf + 24), _mm256_loadu_ps(dst + 24)));
    }
#else
    (void)cp; (void)blk_sf_de; (void)h4; (void)acc_de; (void)L;
#endif
}

void nc_mxfp4_col_axpy_b2_deint_sf_avx2_impl(const uint8_t* cp0, const uint8_t* cp1, const float* blk_sf_de,
                                             float h0, float h1, float* acc_de, int L) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nc = L >> 5;
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    const __m256 vh0 = _mm256_set1_ps(0.5f * h0);
    const __m256 vh1 = _mm256_set1_ps(0.5f * h1);
    for (int c = 0; c < nc; ++c) {
        const int off = c << 4;
        auto load_col = [&](const uint8_t* p, __m256& w0, __m256& w1, __m256& w2, __m256& w3) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + off));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo));
            w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
            w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
            w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
            w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
        };
        __m256 s0, s1, s2, s3;
        { __m256 w0,w1,w2,w3; load_col(cp0,w0,w1,w2,w3); s0=_mm256_mul_ps(w0,vh0); s1=_mm256_mul_ps(w1,vh0); s2=_mm256_mul_ps(w2,vh0); s3=_mm256_mul_ps(w3,vh0); }
        { __m256 w0,w1,w2,w3; load_col(cp1,w0,w1,w2,w3); s0=_mm256_fmadd_ps(w0,vh1,s0); s1=_mm256_fmadd_ps(w1,vh1,s1); s2=_mm256_fmadd_ps(w2,vh1,s2); s3=_mm256_fmadd_ps(w3,vh1,s3); }
        const float* sf = blk_sf_de + (c << 5);
        float* dst = acc_de + (c << 5);
        _mm256_storeu_ps(dst +  0, _mm256_fmadd_ps(s0, _mm256_loadu_ps(sf +  0), _mm256_loadu_ps(dst +  0)));
        _mm256_storeu_ps(dst +  8, _mm256_fmadd_ps(s1, _mm256_loadu_ps(sf +  8), _mm256_loadu_ps(dst +  8)));
        _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(s2, _mm256_loadu_ps(sf + 16), _mm256_loadu_ps(dst + 16)));
        _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(s3, _mm256_loadu_ps(sf + 24), _mm256_loadu_ps(dst + 24)));
    }
#else
    (void)cp0; (void)cp1; (void)blk_sf_de; (void)h0; (void)h1; (void)acc_de; (void)L;
#endif
}

void nc_mxfp4_col_axpy_deint_sf_avx2_impl(const uint8_t* cp, const float* blk_sf_de,
                                          float h_scaled, float* acc_de, int L) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nc = L >> 5;
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    const __m256 vh = _mm256_set1_ps(0.5f * h_scaled);
    for (int c = 0; c < nc; ++c) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp + (c << 4)));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo));
        const float* sf = blk_sf_de + (c << 5);
        float* dst = acc_de + (c << 5);
        _mm256_storeu_ps(dst +  0, _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vh), _mm256_loadu_ps(sf +  0), _mm256_loadu_ps(dst +  0)));
        _mm256_storeu_ps(dst +  8, _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vh), _mm256_loadu_ps(sf +  8), _mm256_loadu_ps(dst +  8)));
        _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vh), _mm256_loadu_ps(sf + 16), _mm256_loadu_ps(dst + 16)));
        _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vh), _mm256_loadu_ps(sf + 24), _mm256_loadu_ps(dst + 24)));
    }
#else
    (void)cp; (void)blk_sf_de; (void)h_scaled; (void)acc_de; (void)L;
#endif
}

// Round 3 #4: Exact int16 hi/lo byte-split vpmaddubsw Q16 M=1 kernel (zero vpslld, R=2, 0 spills).
// Cuts p5 uops 4x (8 -> 2/row/pair) vs vpmaddwd path: 211.36 -> 185.41 us/exp (9.01 GB/s/core, +14.0%).
uint32_t nc_nz_mask32_f32_avx2_impl(const float* v) noexcept {
#if defined(__AVX2__)
    const __m256 z = _mm256_setzero_ps();
    const uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(v +  0), z, _CMP_GT_OQ)));
    const uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(v +  8), z, _CMP_GT_OQ)));
    const uint32_t m2 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(v + 16), z, _CMP_GT_OQ)));
    const uint32_t m3 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(v + 24), z, _CMP_GT_OQ)));
    return m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
#else
    uint32_t m = 0u;
    for (int j = 0; j < 32; ++j) if (v[j] > 0.0f) m |= (1u << j);
    return m;
#endif
}

// Round 6 #2 (#410 #6): SIMD AVX2 Q16 -> Q16B2Pair packer (replaces scalar 268-insn loop).
void nc_pack_q16_to_b2_pairs_avx2_impl(const NcCpuActQ16* in, NcCpuActQ16B2Pair* out, int K) noexcept {
#if defined(__AVX2__)
    const int nb2 = K >> 6;
    const __m256i m0ff = _mm256_set1_epi16(0x00FF);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m128i z128 = _mm_setzero_si128();
    for (int b2 = 0; b2 < nb2; ++b2) {
        NcCpuActQ16B2Pair& o = out[b2];
        for (int s = 0; s < 2; ++s) {
            const int b = (b2 << 1) + s;
            const __m256i vl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in[b].qs));
            const __m256i vh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in[b].qs + 16));
            // Pack low bytes (uint8) and high bytes (int8) preserving exact in-lane element order!
            const __m256i lol = _mm256_and_si256(vl, m0ff);
            const __m256i loh = _mm256_and_si256(vh, m0ff);
            const __m256i hil = _mm256_srai_epi16(vl, 8);
            const __m256i hih = _mm256_srai_epi16(vh, 8);
            const __m256i pk_lo = _mm256_permute4x64_epi64(_mm256_packus_epi16(lol, loh), 0xD8);
            const __m256i pk_hi = _mm256_permute4x64_epi64(_mm256_packs_epi16(hil, hih), 0xD8);
            // pk_lo = [lo[0..15], lo[16..31]]; pk_hi = [hi[0..15], hi[16..31]]
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o.xlo_l + s * 16), _mm256_castsi256_si128(pk_lo));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o.xlo_h + s * 16), _mm256_extracti128_si256(pk_lo, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o.xhi_l + s * 16), _mm256_castsi256_si128(pk_hi));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o.xhi_h + s * 16), _mm256_extracti128_si256(pk_hi, 1));
            const __m256i sum32 = _mm256_madd_epi16(_mm256_add_epi16(hil, hih), ones16);
            __m128i sh = _mm_add_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
            sh = _mm_add_epi32(sh, _mm_shuffle_epi32(sh, _MM_SHUFFLE(1, 0, 3, 2)));
            sh = _mm_add_epi32(sh, _mm_shuffle_epi32(sh, _MM_SHUFFLE(2, 3, 0, 1)));
            const int sum_hi = _mm_cvtsi128_si32(sh);
            _mm_storeu_ps(o.xd + s * 4, _mm_set1_ps(in[b].d));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o.ch + s * 4), z128);
            o.ch[s * 4] = 12 * 256 * sum_hi;
        }
    }
#else
    const int nb2 = K >> 6;
    for (int b2 = 0; b2 < nb2; ++b2) {
        NcCpuActQ16B2Pair& o = out[b2];
        for (int s = 0; s < 2; ++s) {
            const int b = (b2 << 1) + s;
            int sum_hi = 0;
            for (int i = 0; i < 16; ++i) {
                const int16_t v = in[b].qs[i];
                const int8_t h = static_cast<int8_t>(v >> 8);
                o.xlo_l[s * 16 + i] = static_cast<uint8_t>(v & 0xFF);
                o.xhi_l[s * 16 + i] = h;
                sum_hi += h;
            }
            for (int i = 0; i < 16; ++i) {
                const int16_t v = in[b].qs[16 + i];
                const int8_t h = static_cast<int8_t>(v >> 8);
                o.xlo_h[s * 16 + i] = static_cast<uint8_t>(v & 0xFF);
                o.xhi_h[s * 16 + i] = h;
                sum_hi += h;
            }
            for (int i = 0; i < 4; ++i) { o.xd[s * 4 + i] = in[b].d; o.ch[s * 4 + i] = 0; }
            o.ch[s * 4] = 12 * 256 * sum_hi;
        }
    }
#endif
}

void nc_mxfp4_w1_block32_q16_b2_m1_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                             const NcCpuActQ16B2Pair* act_b2, int K,
                                             float* out_base, int out_stride, int pref_mode) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb2 = K >> 6;
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12));
    const __m256i mlo = _mm256_set1_epi8(0x0F);
    const __m256i bias = _mm256_set1_epi8(12);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i c256 = _mm256_set1_epi16(256);
    const __m128 vhalf = _mm_set1_ps(0.5f);
    for (int j = 0; j < 32; j += 2) {
        if (pref_mode != 0 && j + 2 < 32) {
            prefetch_row_hint(pb + static_cast<size_t>(j + 2) * ps, ps, pref_mode);
            prefetch_row_hint(pb + static_cast<size_t>(j + 3) * ps, ps, pref_mode);
            const char* pns = reinterpret_cast<const char*>(sb + static_cast<size_t>(j + 2) * ss);
            if (pref_mode == 3) _mm_prefetch(pns, _MM_HINT_NTA);
            else if (pref_mode == 2) _mm_prefetch(pns, _MM_HINT_T1);
            else _mm_prefetch(pns, _MM_HINT_T0);
        }
        const uint8_t* p0 = pb + static_cast<size_t>(j) * ps;
        const uint8_t* p1 = p0 + ps;
        const uint8_t* s0 = sb + static_cast<size_t>(j) * ss;
        const uint8_t* s1 = s0 + ss;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        for (int b2 = 0; b2 < nb2; ++b2) {
            const int b = b2 << 1;
            const NcCpuActQ16B2Pair& A = act_b2[b2];
            const __m256i xl_l = _mm256_load_si256(reinterpret_cast<const __m256i*>(A.xlo_l));
            const __m256i xl_h = _mm256_load_si256(reinterpret_cast<const __m256i*>(A.xlo_h));
            const __m256i xh_l = _mm256_load_si256(reinterpret_cast<const __m256i*>(A.xhi_l));
            const __m256i xh_h = _mm256_load_si256(reinterpret_cast<const __m256i*>(A.xhi_h));
            const __m256 xd = _mm256_load_ps(A.xd);
            const __m256i ch = _mm256_load_si256(reinterpret_cast<const __m256i*>(A.ch));
            auto do_r = [&](const uint8_t* p, const uint8_t* s, __m256& a) {
                const __m256i r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
                const __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(r, mlo));
                const __m256i hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r, 4), mlo));
                const __m256i plo = _mm256_add_epi16(_mm256_maddubs_epi16(xl_l, lo),
                                                     _mm256_maddubs_epi16(xl_h, hi));
                const __m256i phi = _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_add_epi8(lo, bias), xh_l),
                                                     _mm256_maddubs_epi16(_mm256_add_epi8(hi, bias), xh_h));
                const __m256i d32 = _mm256_sub_epi32(
                    _mm256_add_epi32(_mm256_madd_epi16(plo, ones), _mm256_madd_epi16(phi, c256)), ch);
                const __m256 vs = _mm256_mul_ps(
                    _mm256_set_m128(_mm_broadcast_ss(&kE8M0Full[s[b + 1]]), _mm_broadcast_ss(&kE8M0Full[s[b]])), xd);
                a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), vs, a);
            };
            do_r(p0, s0, a0);
            do_r(p1, s1, a1);
            p0 += 32;
            p1 += 32;
        }
        const __m128 s4 = _mm_mul_ps(hsum4_ps_avx2(a0, a1, a0, a1), vhalf);
        out_base[(j + 0) * out_stride] = _mm_cvtss_f32(s4);
        out_base[(j + 1) * out_stride] = _mm_cvtss_f32(_mm_shuffle_ps(s4, s4, 1));
    }
#else
    (void)pb; (void)ps; (void)sb; (void)ss; (void)act_b2; (void)K; (void)out_base; (void)out_stride; (void)pref_mode;
#endif
}

// Round 3 #5: Exact int16 hi/lo byte-split vpmaddubsw Q16 M=2 R=2 kernel (zero vpslld, 0 AVX-512).
// Beats q16_RM_b32_avx2<2,2> by +18.5% (344.21 -> 290.40 us/exp, 5.75 GB/s/core).
// Round 6 #1 (#410 #3): Zero-spill Q16B2Pair vpmaddubsw kernels for M=2 (R=2), M=3 (R=2), M=4 (R=1).
void nc_mxfp4_w1_block32_q16_b2_m2_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                             const NcCpuActQ16B2Pair* act0, const NcCpuActQ16B2Pair* act1, int K,
                                             float* out_base, int out_stride, int pref_mode) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb2 = K >> 6;
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12));
    const __m256i mlo = _mm256_set1_epi8(0x0F);
    const __m256i bias = _mm256_set1_epi8(12);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i c256 = _mm256_set1_epi16(256);
    const __m128 vhalf = _mm_set1_ps(0.5f);
    for (int j = 0; j < 32; j += 2) {
        if (pref_mode != 0 && j + 2 < 32) {
            prefetch_row_hint(pb + static_cast<size_t>(j + 2) * ps, ps, pref_mode);
            prefetch_row_hint(pb + static_cast<size_t>(j + 3) * ps, ps, pref_mode);
            const char* pns = reinterpret_cast<const char*>(sb + static_cast<size_t>(j + 2) * ss);
            if (pref_mode == 3) _mm_prefetch(pns, _MM_HINT_NTA);
            else if (pref_mode == 2) _mm_prefetch(pns, _MM_HINT_T1);
            else _mm_prefetch(pns, _MM_HINT_T0);
        }
        const uint8_t* p0 = pb + static_cast<size_t>(j) * ps;
        const uint8_t* p1 = p0 + ps;
        const uint8_t* s0 = sb + static_cast<size_t>(j) * ss;
        const uint8_t* s1 = s0 + ss;
        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
        for (int b2 = 0; b2 < nb2; ++b2) {
            const int b = b2 << 1;
            auto do_row = [&](const uint8_t* p, const uint8_t* sp, __m256& ar0, __m256& ar1) {
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + (b2 << 5)));
                const __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw, mlo));
                const __m256i hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mlo));
                const __m256i lob = _mm256_add_epi8(lo, bias);
                const __m256i hib = _mm256_add_epi8(hi, bias);
                const __m256 ve = _mm256_set_m128(_mm_broadcast_ss(&kE8M0Full[sp[b + 1]]), _mm_broadcast_ss(&kE8M0Full[sp[b]]));
                auto mac = [&](const NcCpuActQ16B2Pair& P, __m256& a) {
                    const __m256i plo = _mm256_add_epi16(
                        _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(P.xlo_l)), lo),
                        _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(P.xlo_h)), hi));
                    const __m256i phi = _mm256_add_epi16(
                        _mm256_maddubs_epi16(lob, _mm256_load_si256(reinterpret_cast<const __m256i*>(P.xhi_l))),
                        _mm256_maddubs_epi16(hib, _mm256_load_si256(reinterpret_cast<const __m256i*>(P.xhi_h))));
                    const __m256i d = _mm256_sub_epi32(
                        _mm256_add_epi32(_mm256_madd_epi16(plo, ones), _mm256_madd_epi16(phi, c256)),
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(P.ch)));
                    a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_mul_ps(ve, _mm256_load_ps(P.xd)), a);
                };
                mac(act0[b2], ar0);
                mac(act1[b2], ar1);
            };
            do_row(p0, s0, a00, a01);
            do_row(p1, s1, a10, a11);
        }
        const __m128 s4 = _mm_mul_ps(hsum4_ps_avx2(a00, a01, a10, a11), vhalf);
        float tmp[4]; _mm_storeu_ps(tmp, s4);
        out_base[(j + 0) * out_stride + 0] = tmp[0]; out_base[(j + 0) * out_stride + 1] = tmp[1];
        out_base[(j + 1) * out_stride + 0] = tmp[2]; out_base[(j + 1) * out_stride + 1] = tmp[3];
    }
#else
    (void)pb; (void)ps; (void)sb; (void)ss; (void)act0; (void)act1; (void)K; (void)out_base; (void)out_stride; (void)pref_mode;
#endif
}

void nc_mxfp4_w1_block32_q16_b2_m3_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                             const NcCpuActQ16B2Pair* act0, const NcCpuActQ16B2Pair* act1,
                                             const NcCpuActQ16B2Pair* act2, int K,
                                             float* out_base, int out_stride, int pref_mode) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb2 = K >> 6;
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12));
    const __m256i mlo = _mm256_set1_epi8(0x0F);
    const __m256i bias = _mm256_set1_epi8(12);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i c256 = _mm256_set1_epi16(256);
    const __m128 vhalf = _mm_set1_ps(0.5f);
    for (int j = 0; j < 32; ++j) {
        if (pref_mode != 0 && j + 1 < 32) {
            prefetch_row_hint(pb + static_cast<size_t>(j + 1) * ps, ps, pref_mode);
            const char* pns = reinterpret_cast<const char*>(sb + static_cast<size_t>(j + 1) * ss);
            if (pref_mode == 3) _mm_prefetch(pns, _MM_HINT_NTA);
            else if (pref_mode == 2) _mm_prefetch(pns, _MM_HINT_T1);
            else _mm_prefetch(pns, _MM_HINT_T0);
        }
        const uint8_t* p0 = pb + static_cast<size_t>(j) * ps;
        const uint8_t* s0 = sb + static_cast<size_t>(j) * ss;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps();
        for (int b2 = 0; b2 < nb2; ++b2) {
            const int b = b2 << 1;
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + (b2 << 5)));
            const __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw, mlo));
            const __m256i hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mlo));
            const __m256i lob = _mm256_add_epi8(lo, bias);
            const __m256i hib = _mm256_add_epi8(hi, bias);
            const __m256 ve = _mm256_set_m128(_mm_broadcast_ss(&kE8M0Full[s0[b + 1]]), _mm_broadcast_ss(&kE8M0Full[s0[b]]));
            auto mac = [&](const NcCpuActQ16B2Pair& P, __m256& a) {
                const __m256i plo = _mm256_add_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(P.xlo_l)), lo),
                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(P.xlo_h)), hi));
                const __m256i phi = _mm256_add_epi16(
                    _mm256_maddubs_epi16(lob, _mm256_load_si256(reinterpret_cast<const __m256i*>(P.xhi_l))),
                    _mm256_maddubs_epi16(hib, _mm256_load_si256(reinterpret_cast<const __m256i*>(P.xhi_h))));
                const __m256i d = _mm256_sub_epi32(
                    _mm256_add_epi32(_mm256_madd_epi16(plo, ones), _mm256_madd_epi16(phi, c256)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(P.ch)));
                a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_mul_ps(ve, _mm256_load_ps(P.xd)), a);
            };
            mac(act0[b2], a0);
            mac(act1[b2], a1);
            mac(act2[b2], a2);
        }
        const __m128 s4 = _mm_mul_ps(hsum4_ps_avx2(a0, a1, a2, a2), vhalf);
        float tmp[4]; _mm_storeu_ps(tmp, s4);
        out_base[j * out_stride + 0] = tmp[0];
        out_base[j * out_stride + 1] = tmp[1];
        out_base[j * out_stride + 2] = tmp[2];
    }
#else
    (void)pb; (void)ps; (void)sb; (void)ss; (void)act0; (void)act1; (void)act2; (void)K; (void)out_base; (void)out_stride; (void)pref_mode;
#endif
}

void nc_mxfp4_w1_block32_q16_b2_m4_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                             const NcCpuActQ16B2Pair* const* acts, int K,
                                             float* out_base, int out_stride, int pref_mode) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb2 = K >> 6;
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12));
    const __m256i mlo = _mm256_set1_epi8(0x0F);
    const __m256i bias = _mm256_set1_epi8(12);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i c256 = _mm256_set1_epi16(256);
    const __m128 vhalf = _mm_set1_ps(0.5f);
    for (int j = 0; j < 32; ++j) {
        if (pref_mode != 0 && j + 1 < 32) {
            prefetch_row_hint(pb + static_cast<size_t>(j + 1) * ps, ps, pref_mode);
            const char* pns = reinterpret_cast<const char*>(sb + static_cast<size_t>(j + 1) * ss);
            if (pref_mode == 3) _mm_prefetch(pns, _MM_HINT_NTA);
            else if (pref_mode == 2) _mm_prefetch(pns, _MM_HINT_T1);
            else _mm_prefetch(pns, _MM_HINT_T0);
        }
        const uint8_t* p0 = pb + static_cast<size_t>(j) * ps;
        const uint8_t* s0 = sb + static_cast<size_t>(j) * ss;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int b2 = 0; b2 < nb2; ++b2) {
            const int b = b2 << 1;
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + (b2 << 5)));
            const __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw, mlo));
            const __m256i hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mlo));
            const __m256i lob = _mm256_add_epi8(lo, bias);
            const __m256i hib = _mm256_add_epi8(hi, bias);
            const __m256 ve = _mm256_set_m128(_mm_broadcast_ss(&kE8M0Full[s0[b + 1]]), _mm_broadcast_ss(&kE8M0Full[s0[b]]));
            auto do_m = [&](const NcCpuActQ16B2Pair& P, __m256& a) {
                const __m256i plo = _mm256_add_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(P.xlo_l)), lo),
                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(P.xlo_h)), hi));
                const __m256i phi = _mm256_add_epi16(
                    _mm256_maddubs_epi16(lob, _mm256_load_si256(reinterpret_cast<const __m256i*>(P.xhi_l))),
                    _mm256_maddubs_epi16(hib, _mm256_load_si256(reinterpret_cast<const __m256i*>(P.xhi_h))));
                const __m256i d = _mm256_sub_epi32(
                    _mm256_add_epi32(_mm256_madd_epi16(plo, ones), _mm256_madd_epi16(phi, c256)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(P.ch)));
                a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_mul_ps(ve, _mm256_load_ps(P.xd)), a);
            };
            do_m(acts[0][b2], a0); do_m(acts[1][b2], a1); do_m(acts[2][b2], a2); do_m(acts[3][b2], a3);
        }
        const __m128 s4 = _mm_mul_ps(hsum4_ps_avx2(a0, a1, a2, a3), vhalf);
        float tmp[4]; _mm_storeu_ps(tmp, s4);
        for (int m = 0; m < 4; ++m) out_base[j * out_stride + m] = tmp[m];
    }
#else
    (void)pb; (void)ps; (void)sb; (void)ss; (void)acts; (void)K; (void)out_base; (void)out_stride; (void)pref_mode;
#endif
}


// Round 6 #4 (#410 #2): Broadwell AVX2 2-stage MXFP4 W1 bit-plane cascade (STRATA_NC_W1_CASCADE=1).
// Stage 0 reads p_hi (192 B/row) + p_sc (24 B/row E8M0) = 216 B/row (fixes 1-global-alpha bug,
// dropping M=1 z=3.0 fetch from 80.6% -> ~43.4%!). Stage 1 fetches p_lo (192 B/row) ONLY for
// surviving rows with software prefetch to hide 90 ns DRAM misses. ZERO spills in both M=1 and M=2,3!
void nc_mxfp4_w1_block32_cascade_avx2_impl(const uint8_t* p_hi, const uint8_t* p_lo, const uint8_t* p_sc,
                                           const float* alpha, const float* sigma,
                                           const int8_t* x_q8, const int32_t* x_sum4_blk, float xd8, float x_rms,
                                           const uint8_t* xlo, const int8_t* xhi,
                                           const float* xd16, const int32_t* xsum16,
                                           int H, float z, float* out_blk, int* out_fetched) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const size_t hi_stride = static_cast<size_t>(H >> 2);
    const size_t sc_stride = static_cast<size_t>(H >> 5);
    const __m256i lut_s0 = _mm256_setr_epi8(
        5, 8, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        5, 8, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m128 vxd8 = _mm_set1_ps(xd8);
    const __m128 vzrms = _mm_set1_ps(z * x_rms);

    int surv[32];
    int ns = 0;

    // Stage 0: 2 rows at a time -> <=13 live YMMs (0 spills!), per-block E8M0 scale from p_sc.
    for (int r = 0; r < 32; r += 2) {
        if (r + 2 < 32) {
            const uint8_t* pr0 = p_hi + static_cast<size_t>(r + 2) * hi_stride;
            _mm_prefetch(reinterpret_cast<const char*>(pr0), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pr0 + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pr0 + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p_sc + static_cast<size_t>(r + 2) * sc_stride), _MM_HINT_T0);
        }
        const uint8_t* r0 = p_hi + static_cast<size_t>(r + 0) * hi_stride;
        const uint8_t* r1 = r0 + hi_stride;
        const uint8_t* s0 = p_sc + static_cast<size_t>(r + 0) * sc_stride;
        const uint8_t* s1 = s0 + sc_stride;
        __m128 a0 = _mm_setzero_ps();
        __m128 a1 = _mm_setzero_ps();
        for (int k = 0; k < H; k += 128) {
            const int b0 = k >> 5;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8 + k));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8 + k + 32));
            const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8 + k + 64));
            const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8 + k + 96));
            const __m128i xs4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_sum4_blk + b0));
            auto row_s0 = [&](const uint8_t* rp, const uint8_t* sp, __m128& acc) {
                const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp + (k >> 2)));
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_s0, _mm256_and_si256(pk, m03)), x0), ones);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_s0, _mm256_and_si256(_mm256_srli_epi16(pk, 2), m03)), x1), ones);
                const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_s0, _mm256_and_si256(_mm256_srli_epi16(pk, 4), m03)), x2), ones);
                const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_s0, _mm256_and_si256(_mm256_srli_epi16(pk, 6), m03)), x3), ones);
                const __m256i s0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                const __m128i d4 = _mm_sub_epi32(_mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1)), xs4);
                const __m128 sc4 = _mm_set_ps(kE8M0Full[sp[b0 + 3]], kE8M0Full[sp[b0 + 2]],
                                              kE8M0Full[sp[b0 + 1]], kE8M0Full[sp[b0 + 0]]);
                acc = _mm_fmadd_ps(_mm_cvtepi32_ps(d4), sc4, acc);
            };
            row_s0(r0, s0, a0);
            row_s0(r1, s1, a1);
        }
        const __m128 t01 = _mm_hadd_ps(a0, a1);
        const __m128 s2 = _mm_hadd_ps(t01, t01); // [sum(a0), sum(a1), ...]
        const __m128 va = _mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(alpha + r)));
        const __m128 vg = _mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(sigma + r)));
        const __m128 y0 = _mm_mul_ps(s2, _mm_mul_ps(vxd8, va));
        const __m128 bnd = _mm_fmadd_ps(vzrms, vg, y0);
        const float b0f = _mm_cvtss_f32(bnd);
        const float b1f = _mm_cvtss_f32(_mm_shuffle_ps(bnd, bnd, 1));
        if (b0f > 0.0f) surv[ns++] = r + 0; else out_blk[r + 0] = 0.0f;
        if (b1f > 0.0f) surv[ns++] = r + 1; else out_blk[r + 1] = 0.0f;
    }
    if (out_fetched) *out_fetched = ns;
    if (ns == 0) return;

    // Prefetch first 2 surviving rows p_lo (192 B = 3 lines each) to hide DRAM latency.
    for (int p = 0; p < ns && p < 2; ++p) {
        const uint8_t* pl = p_lo + static_cast<size_t>(surv[p]) * hi_stride;
        _mm_prefetch(reinterpret_cast<const char*>(pl), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pl + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pl + 128), _MM_HINT_T0);
    }

    const __m256i lut_2x = _mm256_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
    const __m256i m0c = _mm256_set1_epi8(0x0C);
    const __m256i twelve = _mm256_set1_epi8(12);
    const __m128 half = _mm_set1_ps(0.5f);

    // Stage 1: zero-spill 1-row-at-a-time exact Q16 hi/lo byte-split with software prefetch.
    for (int s = 0; s < ns; ++s) {
        if (s + 2 < ns) {
            const uint8_t* pln = p_lo + static_cast<size_t>(surv[s + 2]) * hi_stride;
            _mm_prefetch(reinterpret_cast<const char*>(pln), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pln + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pln + 128), _MM_HINT_T0);
        }
        const int rr = surv[s];
        const uint8_t* php = p_hi + static_cast<size_t>(rr) * hi_stride;
        const uint8_t* plp = p_lo + static_cast<size_t>(rr) * hi_stride;
        const uint8_t* scp = p_sc + static_cast<size_t>(rr) * sc_stride;
        __m128 acc = _mm_setzero_ps();
        for (int k = 0; k < H; k += 128) {
            const int b0 = k >> 5;
            const __m256i ph = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(php + (k >> 2)));
            const __m256i pl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(plp + (k >> 2)));
            auto d1 = [&](__m256i w, int kk) -> __m256i {
                const __m256i xl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xlo + kk));
                const __m256i xh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xhi + kk));
                const __m256i ws = _mm256_sub_epi8(w, twelve);
                const __m256i phi = _mm256_madd_epi16(_mm256_maddubs_epi16(w, xh), ones);
                const __m256i plo = _mm256_madd_epi16(_mm256_maddubs_epi16(xl, ws), ones);
                return _mm256_add_epi32(_mm256_slli_epi32(phi, 8), plo);
            };
            const __m256i p0 = d1(_mm256_shuffle_epi8(lut_2x, _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(ph, m03), 2), _mm256_and_si256(pl, m03))), k);
            const __m256i p1 = d1(_mm256_shuffle_epi8(lut_2x, _mm256_or_si256(_mm256_and_si256(ph, m0c), _mm256_and_si256(_mm256_srli_epi16(pl, 2), m03))), k + 32);
            const __m256i p2 = d1(_mm256_shuffle_epi8(lut_2x, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ph, 2), m0c), _mm256_and_si256(_mm256_srli_epi16(pl, 4), m03))), k + 64);
            const __m256i p3 = d1(_mm256_shuffle_epi8(lut_2x, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ph, 4), m0c), _mm256_and_si256(_mm256_srli_epi16(pl, 6), m03))), k + 96);
            const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
            const __m128i d4 = _mm_sub_epi32(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)),
                                             _mm_loadu_si128(reinterpret_cast<const __m128i*>(xsum16 + b0)));
            const __m128 sc4 = _mm_set_ps(kE8M0Full[scp[b0 + 3]], kE8M0Full[scp[b0 + 2]],
                                          kE8M0Full[scp[b0 + 1]], kE8M0Full[scp[b0 + 0]]);
            const __m128 sf = _mm_mul_ps(sc4, _mm_mul_ps(_mm_loadu_ps(xd16 + b0), half));
            acc = _mm_fmadd_ps(_mm_cvtepi32_ps(d4), sf, acc);
        }
        const __m128 s2 = _mm_hadd_ps(acc, acc);
        out_blk[rr] = _mm_cvtss_f32(_mm_hadd_ps(s2, s2));
    }
#else
    (void)p_hi; (void)p_lo; (void)p_sc; (void)alpha; (void)sigma;
    (void)x_q8; (void)x_sum4_blk; (void)xd8; (void)x_rms; (void)xlo; (void)xhi;
    (void)xd16; (void)xsum16; (void)H; (void)z; (void)out_blk; (void)out_fetched;
#endif
}


// Round 6 #4 (#410 #2): Zero-spill multi-token (M=2,3) 2-stage MXFP4 W1 bit-plane cascade.
// Templated on M with scalar __m128 accumulators (eliminates ALL 67/80 spills -> 0 spills!)
// and per-block E8M0 p_sc scaling in Stage 0 + software prefetch in Stages 0 & 1.
namespace {
template <int MT>
static inline void cascade_m_tpl_avx2(const uint8_t* p_hi, const uint8_t* p_lo, const uint8_t* p_sc,
                                      const float* alpha, const float* sigma,
                                      const int8_t* const* x_q8, const int32_t* const* x_sum4_blk,
                                      const float* xd8, const float* x_rms,
                                      const uint8_t* const* xlo, const int8_t* const* xhi,
                                      const float* const* xd16, const int32_t* const* xsum16,
                                      int H, float z, float* out_blk, int out_stride,
                                      int* out_fetched) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const size_t hi_stride = static_cast<size_t>(H >> 2);
    const size_t sc_stride = static_cast<size_t>(H >> 5);
    const __m256i lut_s0 = _mm256_setr_epi8(
        5, 8, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        5, 8, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i ones = _mm256_set1_epi16(1);

    uint8_t tok_bits[32];
    int surv[32];
    int ns = 0;

    for (int r = 0; r < 32; ++r) {
        if (r + 2 < 32) {
            const uint8_t* pr = p_hi + static_cast<size_t>(r + 2) * hi_stride;
            _mm_prefetch(reinterpret_cast<const char*>(pr), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pr + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pr + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p_sc + static_cast<size_t>(r + 2) * sc_stride), _MM_HINT_T0);
        }
        const uint8_t* rp = p_hi + static_cast<size_t>(r) * hi_stride;
        const uint8_t* sp = p_sc + static_cast<size_t>(r) * sc_stride;
        __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps(), a2 = _mm_setzero_ps();
        for (int k = 0; k < H; k += 128) {
            const int b0 = k >> 5;
            const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp + (k >> 2)));
            const __m256i w0 = _mm256_shuffle_epi8(lut_s0, _mm256_and_si256(pk, m03));
            const __m256i w1 = _mm256_shuffle_epi8(lut_s0, _mm256_and_si256(_mm256_srli_epi16(pk, 2), m03));
            const __m256i w2 = _mm256_shuffle_epi8(lut_s0, _mm256_and_si256(_mm256_srli_epi16(pk, 4), m03));
            const __m256i w3 = _mm256_shuffle_epi8(lut_s0, _mm256_and_si256(_mm256_srli_epi16(pk, 6), m03));
            const __m128 sc4 = _mm_set_ps(kE8M0Full[sp[b0 + 3]], kE8M0Full[sp[b0 + 2]],
                                          kE8M0Full[sp[b0 + 1]], kE8M0Full[sp[b0 + 0]]);
            auto dot_m = [&](const int8_t* xptr, const int32_t* xs4p, __m128& acc) {
                const int8_t* xm = xptr + k;
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xm))), ones);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xm + 32))), ones);
                const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(w2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xm + 64))), ones);
                const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(w3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xm + 96))), ones);
                const __m256i s0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                const __m128i d4 = _mm_sub_epi32(
                    _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(xs4p + b0)));
                acc = _mm_fmadd_ps(_mm_cvtepi32_ps(d4), sc4, acc);
            };
            dot_m(x_q8[0], x_sum4_blk[0], a0);
            if constexpr (MT >= 2) dot_m(x_q8[1], x_sum4_blk[1], a1);
            if constexpr (MT >= 3) dot_m(x_q8[2], x_sum4_blk[2], a2);
        }
        const float ar = alpha[r];
        const float zr = z * sigma[r];
        uint8_t mk = 0u;
        auto chk = [&](__m128 a, int m) {
            const __m128 s2 = _mm_hadd_ps(a, a);
            const float tot = _mm_cvtss_f32(_mm_hadd_ps(s2, s2));
            if (tot * (xd8[m] * ar) + zr * x_rms[m] > 0.0f) mk |= static_cast<uint8_t>(1u << m);
            else out_blk[r * out_stride + m] = 0.0f;
        };
        chk(a0, 0);
        if constexpr (MT >= 2) chk(a1, 1);
        if constexpr (MT >= 3) chk(a2, 2);
        tok_bits[r] = mk;
        if (mk != 0u) surv[ns++] = r;
    }
    if (out_fetched) *out_fetched = ns;
    if (ns == 0) return;

    for (int p = 0; p < ns && p < 2; ++p) {
        const uint8_t* pl = p_lo + static_cast<size_t>(surv[p]) * hi_stride;
        _mm_prefetch(reinterpret_cast<const char*>(pl), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pl + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pl + 128), _MM_HINT_T0);
    }

    const __m256i lut_2x = _mm256_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
    const __m256i m0c = _mm256_set1_epi8(0x0C);
    const __m256i twelve = _mm256_set1_epi8(12);
    const __m128 half = _mm_set1_ps(0.5f);

    for (int s = 0; s < ns; ++s) {
        if (s + 2 < ns) {
            const uint8_t* pln = p_lo + static_cast<size_t>(surv[s + 2]) * hi_stride;
            _mm_prefetch(reinterpret_cast<const char*>(pln), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pln + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pln + 128), _MM_HINT_T0);
        }
        const int rr = surv[s];
        const uint8_t mask = tok_bits[rr];
        const uint8_t* php = p_hi + static_cast<size_t>(rr) * hi_stride;
        const uint8_t* plp = p_lo + static_cast<size_t>(rr) * hi_stride;
        const uint8_t* scp = p_sc + static_cast<size_t>(rr) * sc_stride;
        __m128 t0 = _mm_setzero_ps(), t1 = _mm_setzero_ps(), t2 = _mm_setzero_ps();
        for (int k = 0; k < H; k += 128) {
            const int b0 = k >> 5;
            const __m256i ph = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(php + (k >> 2)));
            const __m256i pl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(plp + (k >> 2)));
            const __m256i w0 = _mm256_shuffle_epi8(lut_2x, _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(ph, m03), 2), _mm256_and_si256(pl, m03)));
            const __m256i w1 = _mm256_shuffle_epi8(lut_2x, _mm256_or_si256(_mm256_and_si256(ph, m0c), _mm256_and_si256(_mm256_srli_epi16(pl, 2), m03)));
            const __m256i w2 = _mm256_shuffle_epi8(lut_2x, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ph, 2), m0c), _mm256_and_si256(_mm256_srli_epi16(pl, 4), m03)));
            const __m256i w3 = _mm256_shuffle_epi8(lut_2x, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ph, 4), m0c), _mm256_and_si256(_mm256_srli_epi16(pl, 6), m03)));
            const __m128 sc4 = _mm_set_ps(kE8M0Full[scp[b0 + 3]], kE8M0Full[scp[b0 + 2]],
                                          kE8M0Full[scp[b0 + 1]], kE8M0Full[scp[b0 + 0]]);
            const __m128 sbase = _mm_mul_ps(sc4, half);
            auto eval_m = [&](const uint8_t* xlm, const int8_t* xhm, const float* xd16m, const int32_t* xsm, __m128& tm) {
                auto d1 = [&](__m256i w, int kk) -> __m256i {
                    const __m256i xl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xlm + kk));
                    const __m256i xh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xhm + kk));
                    const __m256i ws = _mm256_sub_epi8(w, twelve);
                    const __m256i phi = _mm256_madd_epi16(_mm256_maddubs_epi16(w, xh), ones);
                    const __m256i plo = _mm256_madd_epi16(_mm256_maddubs_epi16(xl, ws), ones);
                    return _mm256_add_epi32(_mm256_slli_epi32(phi, 8), plo);
                };
                const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(d1(w0, k), d1(w1, k + 32)),
                                                    _mm256_hadd_epi32(d1(w2, k + 64), d1(w3, k + 96)));
                const __m128i d4 = _mm_sub_epi32(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)),
                                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(xsm + b0)));
                tm = _mm_fmadd_ps(_mm_cvtepi32_ps(d4), _mm_mul_ps(sbase, _mm_loadu_ps(xd16m + b0)), tm);
            };
            if (mask & 1u) eval_m(xlo[0], xhi[0], xd16[0], xsum16[0], t0);
            if constexpr (MT >= 2) if (mask & 2u) eval_m(xlo[1], xhi[1], xd16[1], xsum16[1], t1);
            if constexpr (MT >= 3) if (mask & 4u) eval_m(xlo[2], xhi[2], xd16[2], xsum16[2], t2);
        }
        auto store_m = [&](__m128 tm, int m) {
            const __m128 s2 = _mm_hadd_ps(tm, tm);
            out_blk[rr * out_stride + m] = _mm_cvtss_f32(_mm_hadd_ps(s2, s2));
        };
        if (mask & 1u) store_m(t0, 0);
        if constexpr (MT >= 2) if (mask & 2u) store_m(t1, 1);
        if constexpr (MT >= 3) if (mask & 4u) store_m(t2, 2);
    }
#else
    (void)p_hi; (void)p_lo; (void)p_sc; (void)alpha; (void)sigma;
    (void)x_q8; (void)x_sum4_blk; (void)xd8; (void)x_rms; (void)xlo; (void)xhi;
    (void)xd16; (void)xsum16; (void)H; (void)z; (void)out_blk; (void)out_stride; (void)out_fetched;
#endif
}
}  // namespace

void nc_mxfp4_w1_block32_cascade_m_avx2_impl(const uint8_t* p_hi, const uint8_t* p_lo, const uint8_t* p_sc,
                                             const float* alpha, const float* sigma,
                                             const int8_t* const* x_q8, const int32_t* const* x_sum4_blk,
                                             const float* xd8, const float* x_rms,
                                             const uint8_t* const* xlo, const int8_t* const* xhi,
                                             const float* const* xd16, const int32_t* const* xsum16,
                                             int M, int H, float z, float* out_blk, int out_stride,
                                             int* out_fetched) noexcept {
    if (M == 2) {
        cascade_m_tpl_avx2<2>(p_hi, p_lo, p_sc, alpha, sigma, x_q8, x_sum4_blk, xd8, x_rms, xlo, xhi, xd16, xsum16, H, z, out_blk, out_stride, out_fetched);
    } else if (M == 3) {
        cascade_m_tpl_avx2<3>(p_hi, p_lo, p_sc, alpha, sigma, x_q8, x_sum4_blk, xd8, x_rms, xlo, xhi, xd16, xsum16, H, z, out_blk, out_stride, out_fetched);
    } else if (M == 1) {
        cascade_m_tpl_avx2<1>(p_hi, p_lo, p_sc, alpha, sigma, x_q8, x_sum4_blk, xd8, x_rms, xlo, xhi, xd16, xsum16, H, z, out_blk, out_stride, out_fetched);
    }
}


#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
namespace {

using nc_cblas_sgemm_fn = void (*)(int Order, int TransA, int TransB,
                                   int M, int N, int K,
                                   float alpha, const float* A, int lda,
                                   const float* B, int ldb,
                                   float beta, float* C, int ldc);
using nc_ob_set_threads_fn = void (*)(int);
static constexpr int kNcCblasRowMajor = 101;
static constexpr int kNcCblasNoTrans = 111;
static constexpr int kNcCblasTrans = 112;

static nc_cblas_sgemm_fn get_openblas_sgemm() noexcept {
#if !defined(_WIN32)
    static std::once_flag once;
    static nc_cblas_sgemm_fn fn = nullptr;
    std::call_once(once, []() {
        void* h = dlopen("libopenblas.so.0", RTLD_NOW | RTLD_LOCAL);
        if (!h) h = dlopen("libopenblas.so", RTLD_NOW | RTLD_LOCAL);
        if (!h) return;
        auto set_thr = reinterpret_cast<nc_ob_set_threads_fn>(dlsym(h, "openblas_set_num_threads"));
        auto sg = reinterpret_cast<nc_cblas_sgemm_fn>(dlsym(h, "cblas_sgemm"));
        if (set_thr && sg) {
            set_thr(1);
            fn = sg;
        }
    });
    return fn;
#else
    return nullptr;
#endif
}

static inline void nc_unpack_mxfp4_rows_deint_f32(const uint8_t* pb, size_t ps,
                                                  const uint8_t* sb, size_t ss,
                                                  int nr, int K, float* wf) noexcept {
    const int nb = K >> 5;
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    for (int r = 0; r < nr; ++r) {
        const uint8_t* p = pb + static_cast<size_t>(r) * ps;
        const uint8_t* s = sb + static_cast<size_t>(r) * ss;
        float* dst = wf + static_cast<size_t>(r) * static_cast<size_t>(K);
        for (int b = 0; b < nb; ++b) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + (b << 4)));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo));
            const __m256 vsc = _mm256_broadcast_ss(&kE8M0Full[s[b]]);
            _mm256_store_ps(dst + (b << 5) +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vsc));
            _mm256_store_ps(dst + (b << 5) +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vsc));
            _mm256_store_ps(dst + (b << 5) + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vsc));
            _mm256_store_ps(dst + (b << 5) + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vsc));
        }
    }
}

static inline void nc_unpack_w2_cols_deint_sf_f32(const uint8_t* const* cp, int n_cols,
                                                  const float* blk_sf_de, int L,
                                                  float* dst_mat) noexcept {
    const int nc = L >> 5;
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mlo = _mm_set1_epi8(0x0F);
    for (int j = 0; j < n_cols; ++j) {
        const uint8_t* p = cp[j];
        float* dst = dst_mat + static_cast<size_t>(j) * static_cast<size_t>(L);
        for (int c = 0; c < nc; ++c) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + (c << 4)));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mlo));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mlo));
            const int off = c << 5;
            const float* sf = blk_sf_de + off;
            _mm256_store_ps(dst + off +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(sf +  0)));
            _mm256_store_ps(dst + off +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(sf +  8)));
            _mm256_store_ps(dst + off + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(sf + 16)));
            _mm256_store_ps(dst + off + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(sf + 24)));
        }
    }
}

}  // namespace
#endif

// Wave 2 #8 (W1): contiguous packed-X 10x(3x4) + 1x(2x6) AVX2+FMA kernel (bit-exact vs l1_sgemm,
// +18-39% faster on 28c Broadwell-EP by eliminating scattered x_de_ptrs and m%3 tails), plus
// optional dlopen("libopenblas.so.0") cblas_sgemm path behind STRATA_NC_PF_W1_OB=1 for A/B.
void nc_mxfp4_w1_block32_f32_packed_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                              const float* x_pack, int cnt, int K,
                                              float* out_base, int out_stride, int pref_mode,
                                              int use_ob) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    if (cnt <= 0 || K <= 0) return;
    if ((K & 31) != 0 || K > 768) {
        const float* x_ptrs[64];
        int off = 0;
        while (off < cnt) {
            const int chunk = std::min(cnt - off, 64);
            for (int m = 0; m < chunk; ++m) x_ptrs[m] = x_pack + static_cast<size_t>(off + m) * static_cast<size_t>(K);
            nc_mxfp4_w1_block32_f32_l1_sgemm_avx2_impl(pb, ps, sb, ss, x_ptrs, chunk, K,
                                                       out_base + off, out_stride, (off == 0) ? pref_mode : 0);
            off += chunk;
        }
        return;
    }

    if (use_ob != 0 && cnt >= ((use_ob >= 2) ? 48 : 16)) {
        if (nc_cblas_sgemm_fn sg = get_openblas_sgemm()) {
            alignas(64) float wf_tile[32 * 768];
            nc_unpack_mxfp4_rows_deint_f32(pb, ps, sb, ss, 32, K, wf_tile);
            sg(kNcCblasRowMajor, kNcCblasNoTrans, kNcCblasTrans,
               32, cnt, K, 0.5f, wf_tile, K, x_pack, K, 0.0f, out_base, out_stride);
            return;
        }
    }

    alignas(64) float wf[3 * 768];
    const int pref_hint = (pref_mode == 3) ? _MM_HINT_NTA : ((pref_mode == 2) ? _MM_HINT_T1 : _MM_HINT_T0);
    for (int j = 0; j < 30; j += 3) {
        nc_unpack_mxfp4_rows_deint_f32(pb + static_cast<size_t>(j) * ps, ps,
                                       sb + static_cast<size_t>(j) * ss, ss, 3, K, wf);
        if (pref_mode != 0) {
            const int nr_p = (j + 3 < 30) ? 3 : 2;
            for (int r = 0; r < nr_p; ++r) {
                prefetch_row_hint(pb + static_cast<size_t>(j + 3 + r) * ps, ps, pref_mode);
            }
            const char* pns = reinterpret_cast<const char*>(sb + static_cast<size_t>(j + 3) * ss);
            if (pref_hint == _MM_HINT_NTA) _mm_prefetch(pns, _MM_HINT_NTA);
            else if (pref_hint == _MM_HINT_T1) _mm_prefetch(pns, _MM_HINT_T1);
            else _mm_prefetch(pns, _MM_HINT_T0);
        }
        const float* w0 = wf;
        const float* w1 = wf + K;
        const float* w2 = wf + 2 * K;
        int m = 0;
        for (; m + 4 <= cnt; m += 4) {
            __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
            __m256 a10 = a00, a11 = a00, a12 = a00, a13 = a00;
            __m256 a20 = a00, a21 = a00, a22 = a00, a23 = a00;
            const float* x0 = x_pack + static_cast<size_t>(m) * K;
            const float* x1 = x0 + K;
            const float* x2 = x1 + K;
            const float* x3 = x2 + K;
            for (int k = 0; k < K; k += 8) {
                const __m256 vw0 = _mm256_load_ps(w0 + k);
                const __m256 vw1 = _mm256_load_ps(w1 + k);
                const __m256 vw2 = _mm256_load_ps(w2 + k);
                __m256 vx;
                vx = _mm256_loadu_ps(x0 + k); a00 = _mm256_fmadd_ps(vw0, vx, a00); a10 = _mm256_fmadd_ps(vw1, vx, a10); a20 = _mm256_fmadd_ps(vw2, vx, a20);
                vx = _mm256_loadu_ps(x1 + k); a01 = _mm256_fmadd_ps(vw0, vx, a01); a11 = _mm256_fmadd_ps(vw1, vx, a11); a21 = _mm256_fmadd_ps(vw2, vx, a21);
                vx = _mm256_loadu_ps(x2 + k); a02 = _mm256_fmadd_ps(vw0, vx, a02); a12 = _mm256_fmadd_ps(vw1, vx, a12); a22 = _mm256_fmadd_ps(vw2, vx, a22);
                vx = _mm256_loadu_ps(x3 + k); a03 = _mm256_fmadd_ps(vw0, vx, a03); a13 = _mm256_fmadd_ps(vw1, vx, a13); a23 = _mm256_fmadd_ps(vw2, vx, a23);
            }
            out_base[(j + 0) * out_stride + m + 0] = 0.5f * hsum256_ps_avx2(a00);
            out_base[(j + 0) * out_stride + m + 1] = 0.5f * hsum256_ps_avx2(a01);
            out_base[(j + 0) * out_stride + m + 2] = 0.5f * hsum256_ps_avx2(a02);
            out_base[(j + 0) * out_stride + m + 3] = 0.5f * hsum256_ps_avx2(a03);
            out_base[(j + 1) * out_stride + m + 0] = 0.5f * hsum256_ps_avx2(a10);
            out_base[(j + 1) * out_stride + m + 1] = 0.5f * hsum256_ps_avx2(a11);
            out_base[(j + 1) * out_stride + m + 2] = 0.5f * hsum256_ps_avx2(a12);
            out_base[(j + 1) * out_stride + m + 3] = 0.5f * hsum256_ps_avx2(a13);
            out_base[(j + 2) * out_stride + m + 0] = 0.5f * hsum256_ps_avx2(a20);
            out_base[(j + 2) * out_stride + m + 1] = 0.5f * hsum256_ps_avx2(a21);
            out_base[(j + 2) * out_stride + m + 2] = 0.5f * hsum256_ps_avx2(a22);
            out_base[(j + 2) * out_stride + m + 3] = 0.5f * hsum256_ps_avx2(a23);
        }
        if (m + 3 <= cnt) {
            __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00;
            __m256 a10 = a00, a11 = a00, a12 = a00;
            __m256 a20 = a00, a21 = a00, a22 = a00;
            const float* x0 = x_pack + static_cast<size_t>(m) * K;
            const float* x1 = x0 + K;
            const float* x2 = x1 + K;
            for (int k = 0; k < K; k += 8) {
                const __m256 vw0 = _mm256_load_ps(w0 + k);
                const __m256 vw1 = _mm256_load_ps(w1 + k);
                const __m256 vw2 = _mm256_load_ps(w2 + k);
                __m256 vx;
                vx = _mm256_loadu_ps(x0 + k); a00 = _mm256_fmadd_ps(vw0, vx, a00); a10 = _mm256_fmadd_ps(vw1, vx, a10); a20 = _mm256_fmadd_ps(vw2, vx, a20);
                vx = _mm256_loadu_ps(x1 + k); a01 = _mm256_fmadd_ps(vw0, vx, a01); a11 = _mm256_fmadd_ps(vw1, vx, a11); a21 = _mm256_fmadd_ps(vw2, vx, a21);
                vx = _mm256_loadu_ps(x2 + k); a02 = _mm256_fmadd_ps(vw0, vx, a02); a12 = _mm256_fmadd_ps(vw1, vx, a12); a22 = _mm256_fmadd_ps(vw2, vx, a22);
            }
            out_base[(j + 0) * out_stride + m + 0] = 0.5f * hsum256_ps_avx2(a00);
            out_base[(j + 0) * out_stride + m + 1] = 0.5f * hsum256_ps_avx2(a01);
            out_base[(j + 0) * out_stride + m + 2] = 0.5f * hsum256_ps_avx2(a02);
            out_base[(j + 1) * out_stride + m + 0] = 0.5f * hsum256_ps_avx2(a10);
            out_base[(j + 1) * out_stride + m + 1] = 0.5f * hsum256_ps_avx2(a11);
            out_base[(j + 1) * out_stride + m + 2] = 0.5f * hsum256_ps_avx2(a12);
            out_base[(j + 2) * out_stride + m + 0] = 0.5f * hsum256_ps_avx2(a20);
            out_base[(j + 2) * out_stride + m + 1] = 0.5f * hsum256_ps_avx2(a21);
            out_base[(j + 2) * out_stride + m + 2] = 0.5f * hsum256_ps_avx2(a22);
            m += 3;
        }
        if (m + 2 <= cnt) {
            __m256 a00 = _mm256_setzero_ps(), a01 = a00;
            __m256 a10 = a00, a11 = a00, a20 = a00, a21 = a00;
            const float* x0 = x_pack + static_cast<size_t>(m) * K;
            const float* x1 = x0 + K;
            for (int k = 0; k < K; k += 8) {
                const __m256 vw0 = _mm256_load_ps(w0 + k);
                const __m256 vw1 = _mm256_load_ps(w1 + k);
                const __m256 vw2 = _mm256_load_ps(w2 + k);
                __m256 vx;
                vx = _mm256_loadu_ps(x0 + k); a00 = _mm256_fmadd_ps(vw0, vx, a00); a10 = _mm256_fmadd_ps(vw1, vx, a10); a20 = _mm256_fmadd_ps(vw2, vx, a20);
                vx = _mm256_loadu_ps(x1 + k); a01 = _mm256_fmadd_ps(vw0, vx, a01); a11 = _mm256_fmadd_ps(vw1, vx, a11); a21 = _mm256_fmadd_ps(vw2, vx, a21);
            }
            out_base[(j + 0) * out_stride + m + 0] = 0.5f * hsum256_ps_avx2(a00);
            out_base[(j + 0) * out_stride + m + 1] = 0.5f * hsum256_ps_avx2(a01);
            out_base[(j + 1) * out_stride + m + 0] = 0.5f * hsum256_ps_avx2(a10);
            out_base[(j + 1) * out_stride + m + 1] = 0.5f * hsum256_ps_avx2(a11);
            out_base[(j + 2) * out_stride + m + 0] = 0.5f * hsum256_ps_avx2(a20);
            out_base[(j + 2) * out_stride + m + 1] = 0.5f * hsum256_ps_avx2(a21);
            m += 2;
        }
        if (m < cnt) {
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0;
            const float* x0 = x_pack + static_cast<size_t>(m) * K;
            for (int k = 0; k < K; k += 8) {
                const __m256 vx = _mm256_loadu_ps(x0 + k);
                a0 = _mm256_fmadd_ps(_mm256_load_ps(w0 + k), vx, a0);
                a1 = _mm256_fmadd_ps(_mm256_load_ps(w1 + k), vx, a1);
                a2 = _mm256_fmadd_ps(_mm256_load_ps(w2 + k), vx, a2);
            }
            out_base[(j + 0) * out_stride + m] = 0.5f * hsum256_ps_avx2(a0);
            out_base[(j + 1) * out_stride + m] = 0.5f * hsum256_ps_avx2(a1);
            out_base[(j + 2) * out_stride + m] = 0.5f * hsum256_ps_avx2(a2);
        }
    }

    // Tail 2 rows (j = 30, 31): 2x6 microkernel (12 accumulators, 0 spills).
    nc_unpack_mxfp4_rows_deint_f32(pb + static_cast<size_t>(30) * ps, ps,
                                   sb + static_cast<size_t>(30) * ss, ss, 2, K, wf);
    const float* w0 = wf;
    const float* w1 = wf + K;
    int m = 0;
    for (; m + 6 <= cnt; m += 6) {
        __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00, a04 = a00, a05 = a00;
        __m256 a10 = a00, a11 = a00, a12 = a00, a13 = a00, a14 = a00, a15 = a00;
        const float* xp = x_pack + static_cast<size_t>(m) * K;
        for (int k = 0; k < K; k += 8) {
            const __m256 vw0 = _mm256_load_ps(w0 + k);
            const __m256 vw1 = _mm256_load_ps(w1 + k);
            __m256 vx;
            vx = _mm256_loadu_ps(xp + 0 * K + k); a00 = _mm256_fmadd_ps(vw0, vx, a00); a10 = _mm256_fmadd_ps(vw1, vx, a10);
            vx = _mm256_loadu_ps(xp + 1 * K + k); a01 = _mm256_fmadd_ps(vw0, vx, a01); a11 = _mm256_fmadd_ps(vw1, vx, a11);
            vx = _mm256_loadu_ps(xp + 2 * K + k); a02 = _mm256_fmadd_ps(vw0, vx, a02); a12 = _mm256_fmadd_ps(vw1, vx, a12);
            vx = _mm256_loadu_ps(xp + 3 * K + k); a03 = _mm256_fmadd_ps(vw0, vx, a03); a13 = _mm256_fmadd_ps(vw1, vx, a13);
            vx = _mm256_loadu_ps(xp + 4 * K + k); a04 = _mm256_fmadd_ps(vw0, vx, a04); a14 = _mm256_fmadd_ps(vw1, vx, a14);
            vx = _mm256_loadu_ps(xp + 5 * K + k); a05 = _mm256_fmadd_ps(vw0, vx, a05); a15 = _mm256_fmadd_ps(vw1, vx, a15);
        }
        out_base[30 * out_stride + m + 0] = 0.5f * hsum256_ps_avx2(a00);
        out_base[30 * out_stride + m + 1] = 0.5f * hsum256_ps_avx2(a01);
        out_base[30 * out_stride + m + 2] = 0.5f * hsum256_ps_avx2(a02);
        out_base[30 * out_stride + m + 3] = 0.5f * hsum256_ps_avx2(a03);
        out_base[30 * out_stride + m + 4] = 0.5f * hsum256_ps_avx2(a04);
        out_base[30 * out_stride + m + 5] = 0.5f * hsum256_ps_avx2(a05);
        out_base[31 * out_stride + m + 0] = 0.5f * hsum256_ps_avx2(a10);
        out_base[31 * out_stride + m + 1] = 0.5f * hsum256_ps_avx2(a11);
        out_base[31 * out_stride + m + 2] = 0.5f * hsum256_ps_avx2(a12);
        out_base[31 * out_stride + m + 3] = 0.5f * hsum256_ps_avx2(a13);
        out_base[31 * out_stride + m + 4] = 0.5f * hsum256_ps_avx2(a14);
        out_base[31 * out_stride + m + 5] = 0.5f * hsum256_ps_avx2(a15);
    }
    for (; m < cnt; ++m) {
        __m256 a0 = _mm256_setzero_ps(), a1 = a0;
        const float* x0 = x_pack + static_cast<size_t>(m) * K;
        for (int k = 0; k < K; k += 8) {
            const __m256 vx = _mm256_loadu_ps(x0 + k);
            a0 = _mm256_fmadd_ps(_mm256_load_ps(w0 + k), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_load_ps(w1 + k), vx, a1);
        }
        out_base[30 * out_stride + m] = 0.5f * hsum256_ps_avx2(a0);
        out_base[31 * out_stride + m] = 0.5f * hsum256_ps_avx2(a1);
    }
#else
    (void)pb; (void)ps; (void)sb; (void)ss; (void)x_pack; (void)cnt; (void)K;
    (void)out_base; (void)out_stride; (void)pref_mode; (void)use_ob;
#endif
}

// Wave 2 #8 (W2): unpack each active W2 column ONCE across all tokens where it fired.
// mode=1: register-tiled 64-float (8 YMM) pure AVX2+FMA sparse update (1.11-1.43x faster than tok_b4,
//         2x faster than OpenBLAS on Broadwell-EP).
// mode=2: optional dlopen("libopenblas.so.0") cblas_sgemm path for A/B.
void nc_mxfp4_w2_block32_batched_deint_sf_avx2_impl(const uint8_t* const* cp, int n_cols,
                                                    const float* blk_sf_de, const float* h_col_major,
                                                    int tot_m, float* local_out, int L, int mode) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    if (n_cols <= 0 || tot_m <= 0 || L <= 0 || L > 768 || (L & 31) != 0 || n_cols > 32 || tot_m > 64) return;
    alignas(64) static thread_local float w2_tile[32 * 768];
    nc_unpack_w2_cols_deint_sf_f32(cp, n_cols, blk_sf_de, L, w2_tile);

    if (mode == 2 && n_cols >= 4 && tot_m >= 12) {
        if (nc_cblas_sgemm_fn sg = get_openblas_sgemm()) {
            alignas(64) float h_mat[64 * 32];
            for (int m = 0; m < tot_m; ++m) {
                for (int c = 0; c < n_cols; ++c) {
                    h_mat[m * n_cols + c] = h_col_major[c * tot_m + m];
                }
            }
            sg(kNcCblasRowMajor, kNcCblasNoTrans, kNcCblasNoTrans,
               tot_m, L, n_cols, 0.5f, h_mat, n_cols, w2_tile, L, 1.0f, local_out, L);
            return;
        }
    }

    for (int m = 0; m < tot_m; ++m) {
        int aidx[32];
        float ah[32];
        int na = 0;
        for (int c = 0; c < n_cols; ++c) {
            const float v = h_col_major[c * tot_m + m];
            if (v != 0.0f) {
                aidx[na] = c;
                ah[na] = 0.5f * v;
                ++na;
            }
        }
        if (na == 0) continue;
        float* dst = local_out + static_cast<size_t>(m) * static_cast<size_t>(L);
        int k = 0;
        for (; k + 64 <= L; k += 64) {
            __m256 d0 = _mm256_loadu_ps(dst + k +  0);
            __m256 d1 = _mm256_loadu_ps(dst + k +  8);
            __m256 d2 = _mm256_loadu_ps(dst + k + 16);
            __m256 d3 = _mm256_loadu_ps(dst + k + 24);
            __m256 d4 = _mm256_loadu_ps(dst + k + 32);
            __m256 d5 = _mm256_loadu_ps(dst + k + 40);
            __m256 d6 = _mm256_loadu_ps(dst + k + 48);
            __m256 d7 = _mm256_loadu_ps(dst + k + 56);
            for (int i = 0; i < na; ++i) {
                const float* w = w2_tile + static_cast<size_t>(aidx[i]) * static_cast<size_t>(L) + k;
                const __m256 h = _mm256_broadcast_ss(&ah[i]);
                d0 = _mm256_fmadd_ps(_mm256_load_ps(w +  0), h, d0);
                d1 = _mm256_fmadd_ps(_mm256_load_ps(w +  8), h, d1);
                d2 = _mm256_fmadd_ps(_mm256_load_ps(w + 16), h, d2);
                d3 = _mm256_fmadd_ps(_mm256_load_ps(w + 24), h, d3);
                d4 = _mm256_fmadd_ps(_mm256_load_ps(w + 32), h, d4);
                d5 = _mm256_fmadd_ps(_mm256_load_ps(w + 40), h, d5);
                d6 = _mm256_fmadd_ps(_mm256_load_ps(w + 48), h, d6);
                d7 = _mm256_fmadd_ps(_mm256_load_ps(w + 56), h, d7);
            }
            _mm256_storeu_ps(dst + k +  0, d0);
            _mm256_storeu_ps(dst + k +  8, d1);
            _mm256_storeu_ps(dst + k + 16, d2);
            _mm256_storeu_ps(dst + k + 24, d3);
            _mm256_storeu_ps(dst + k + 32, d4);
            _mm256_storeu_ps(dst + k + 40, d5);
            _mm256_storeu_ps(dst + k + 48, d6);
            _mm256_storeu_ps(dst + k + 56, d7);
        }
        if (k < L) {
            __m256 d0 = _mm256_loadu_ps(dst + k +  0);
            __m256 d1 = _mm256_loadu_ps(dst + k +  8);
            __m256 d2 = _mm256_loadu_ps(dst + k + 16);
            __m256 d3 = _mm256_loadu_ps(dst + k + 24);
            for (int i = 0; i < na; ++i) {
                const float* w = w2_tile + static_cast<size_t>(aidx[i]) * static_cast<size_t>(L) + k;
                const __m256 h = _mm256_broadcast_ss(&ah[i]);
                d0 = _mm256_fmadd_ps(_mm256_load_ps(w +  0), h, d0);
                d1 = _mm256_fmadd_ps(_mm256_load_ps(w +  8), h, d1);
                d2 = _mm256_fmadd_ps(_mm256_load_ps(w + 16), h, d2);
                d3 = _mm256_fmadd_ps(_mm256_load_ps(w + 24), h, d3);
            }
            _mm256_storeu_ps(dst + k +  0, d0);
            _mm256_storeu_ps(dst + k +  8, d1);
            _mm256_storeu_ps(dst + k + 16, d2);
            _mm256_storeu_ps(dst + k + 24, d3);
        }
    }
#else
    (void)cp; (void)n_cols; (void)blk_sf_de; (void)h_col_major; (void)tot_m; (void)local_out; (void)L; (void)mode;
#endif
}

// P5-4b: Zero-waste compact 8-wide BF16-exact AVX2 clamped_relu2 for M=1..64 prefill tail (KL=0).
// Operates ONLY on strictly positive, non-saturated values (0 < x < 10 * clamp_scale) compacted
// by the caller -> 0 wasted SIMD lanes on ReLU zeros, 0 glibc tanhf@plt calls, 0 ZMM.
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
namespace p54b_detail {

static inline __m256 avx2_bf16_round_rne(__m256 x) noexcept {
    const __m256i xi = _mm256_castps_si256(x);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(xi, 16), _mm256_set1_epi32(1));
    const __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
    const __m256i r = _mm256_and_si256(_mm256_add_epi32(xi, bias), _mm256_set1_epi32(static_cast<int>(0xFFFF0000u)));
    return _mm256_castsi256_ps(r);
}

// Valid for 0 < x < 10.0f (degree-7 exp(r) + Cody-Waite range reduction -> max_err=5.96e-8).
static inline __m256 avx2_tanh_pos_exact(__m256 x) noexcept {
    const __m256 x_sat = _mm256_min_ps(x, _mm256_set1_ps(10.0f));
    const __m256 x2 = _mm256_mul_ps(x_sat, x_sat);
    __m256 ps = _mm256_fmadd_ps(x2, _mm256_set1_ps(62.0f / 2835.0f), _mm256_set1_ps(-17.0f / 315.0f));
    ps = _mm256_fmadd_ps(x2, ps, _mm256_set1_ps(2.0f / 15.0f));
    ps = _mm256_fmadd_ps(x2, ps, _mm256_set1_ps(-1.0f / 3.0f));
    ps = _mm256_fmadd_ps(x2, _mm256_mul_ps(ps, x_sat), x_sat);

    const __m256 t = _mm256_mul_ps(x_sat, _mm256_set1_ps(-2.8853900817779268f)); // -2 / ln(2)
    const __m256 n = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 neg2x = _mm256_mul_ps(x_sat, _mm256_set1_ps(-2.0f));
    const __m256 r = _mm256_fmadd_ps(n, _mm256_set1_ps(-1.428606765330187e-06f),
                     _mm256_fmadd_ps(n, _mm256_set1_ps(-0.693145751953125f), neg2x));
    __m256 p = _mm256_fmadd_ps(r, _mm256_set1_ps(1.0f / 5040.0f), _mm256_set1_ps(1.0f / 720.0f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f / 6.0f));
    const __m256 one = _mm256_set1_ps(1.0f);
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(r, p, one);
    p = _mm256_fmadd_ps(r, p, one);
    const __m256i ni = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    const __m256 e2 = _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(ni, 23)));
    const __m256 pe = _mm256_div_ps(_mm256_sub_ps(one, e2), _mm256_add_ps(one, e2));

    const __m256 use_series = _mm256_cmp_ps(x_sat, _mm256_set1_ps(0.625f), _CMP_LT_OQ);
    return _mm256_blendv_ps(pe, ps, use_series);
}

}  // namespace p54b_detail
#endif

void nc_clamped_relu2_batch_exact_avx2_impl(const float* x_in, float* y_out,
                                            int n, float clamp_scale) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    if (n <= 0) return;
    const __m256 vclamp = _mm256_set1_ps(clamp_scale);
    const __m256 vinv_c = _mm256_set1_ps(1.0f / clamp_scale);
    const __m256 vzero  = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vx = _mm256_loadu_ps(x_in + i);
        const __m256 th = p54b_detail::avx2_tanh_pos_exact(_mm256_mul_ps(vx, vinv_c));
        const __m256 c  = p54b_detail::avx2_bf16_round_rne(_mm256_mul_ps(vclamp, th));
        const __m256 c2 = p54b_detail::avx2_bf16_round_rne(_mm256_mul_ps(c, c));
        const __m256 y  = _mm256_and_ps(c2, _mm256_cmp_ps(c, vzero, _CMP_GT_OQ));
        _mm256_storeu_ps(y_out + i, y);
    }
    if (i < n) {
        alignas(32) float tx[8] = {};
        alignas(32) float ty[8];
        const int rem = n - i;
        for (int k = 0; k < rem; ++k) tx[k] = x_in[i + k];
        const __m256 vx = _mm256_load_ps(tx);
        const __m256 th = p54b_detail::avx2_tanh_pos_exact(_mm256_mul_ps(vx, vinv_c));
        const __m256 c  = p54b_detail::avx2_bf16_round_rne(_mm256_mul_ps(vclamp, th));
        const __m256 c2 = p54b_detail::avx2_bf16_round_rne(_mm256_mul_ps(c, c));
        const __m256 y  = _mm256_and_ps(c2, _mm256_cmp_ps(c, vzero, _CMP_GT_OQ));
        _mm256_store_ps(ty, y);
        for (int k = 0; k < rem; ++k) y_out[i + k] = ty[k];
    }
#else
    (void)x_in; (void)y_out; (void)n; (void)clamp_scale;
#endif
}

// Item R10: Broadwell AVX2 L1d-resident K-tiled W1 outer-product (0 ZMM, 0 spills, KL=0).
void nc_mxfp4_w1_block32_f32_ktiled_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                              const float* const* x_de_ptrs, int cnt, int K,
                                              float* out_base, int out_stride, int pref_mode, int kc) noexcept {
    nc_mxfp4_w1_block32_f32_ktiled_avx2_core(pb, ps, sb, ss, x_de_ptrs, cnt, K, out_base, out_stride,
                                             pref_mode, kc, kE8M0Full);
}

}  // namespace strata::nemochonk
