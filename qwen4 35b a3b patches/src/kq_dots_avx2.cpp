// kq_dots_avx2.cpp - see kq_dots_avx2.hpp.  Written from FORMAT-SPEC (Q4_K, Q5_1, Q8_0, Q8_K, Q8_1 layouts) and the float composition measured on the
// single-token Avx2 dots of the quant layer (tests/clean_p2/probe_*.cpp, model_*.cpp):
//   * the integer part of a block is exact, in 8 int32 lanes (lane l = elements 4l .. 4l+3 of each 32-element group, scales applied inside the lane);
//   * acc[l] += fma(D, float(lane l)) per block with D = float(d_w) * d_a, blocks in order; the 8 lanes are added as ((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7));
//   * Q4_K: min lanes (sub-block pairs) accumulated the same way with dm = float(dmin) * d_a, and the result is the sum minus their tree (k0+k2)+(k1+k3);
//   * Q5_1: the min part sum_b m_w * s_a (sequential float), added to the lane sum; Q8_0: the sign of a weight moves onto the activation (-128 wraps).
#include "kq_dots_avx2.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::kernels::cpu::kqd {

static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q6_K) == 210 && sizeof(block_q5_1) == 24 && sizeof(block_q8_0) == 34 && sizeof(block_q8_K) == 292 && sizeof(block_q8_1) == 36,
              "block layouts of the format spec");

namespace {

#if defined(_MSC_VER)
inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h))); }
#else
inline float h2f(uint16_t h) { return _cvtsh_ss(h); }
#endif

inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t ld16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
inline float ldf(const uint8_t* p) { float v; std::memcpy(&v, p, 4); return v; }
inline __m256i ld256(const uint8_t* p) { return _mm256_loadu_si256((const __m256i*)p); }

inline float tree8(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}
// the four min lanes sit in the even lanes: (k0 + k2) + (k1 + k3)
inline float tree4_even(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehl_ps(a, a)));
}
inline __m256i madd_group(__m256i u8, __m256i s8, __m256i scale16) { return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), scale16); }
inline __m256 acc_step(__m256 acc, float D, __m256i lanes) { return _mm256_fmadd_ps(_mm256_set1_ps(D), _mm256_cvtepi32_ps(lanes), acc); }

}  // namespace

// ============================================================================================================================================
// Q4_K x Q8_K
// ============================================================================================================================================
void q4k_dot(const block_q4_K* x, int nb, const void* const* act, int nt, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    __m256 acc[8], accm[8];
    for (int t = 0; t < nt; ++t) acc[t] = accm[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 144;
        // 6-bit scales and mins (12 bytes): sc32[j] = scale j in both halves of a 32-bit word, mm = the mins as 32-bit words
        const uint32_t u0 = ld32(xb + 4), u1 = ld32(xb + 8), u2 = ld32(xb + 12);
        const uint32_t sc_lo = u0 & 0x3f3f3f3fu, m_lo = u1 & 0x3f3f3f3fu;
        const uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
        const uint32_t m_hi = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
        const __m256i scd = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)sc_lo | ((uint64_t)sc_hi << 32))));
        alignas(32) uint32_t sc32[8];
        _mm256_store_si256((__m256i*)sc32, _mm256_or_si256(scd, _mm256_slli_epi32(scd, 16)));
        const __m256i mm = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)m_lo | ((uint64_t)m_hi << 32))));
        // the weights' nibbles, unpacked once for all tokens: sub-block 2g from the low and 2g + 1 from the high nibbles of qs[32g .. 32g+31]
        __m256i w[8];
        for (int g = 0; g < 4; ++g) {
            const __m256i q = ld256(xb + 16 + 32 * g);
            w[2 * g] = _mm256_and_si256(q, lowmask);
            w[2 * g + 1] = _mm256_and_si256(_mm256_srli_epi16(q, 4), lowmask);
        }
        const float dw = h2f(ld16(xb)), dmin = h2f(ld16(xb + 2));
        for (int t = 0; t < nt; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 292;
            const float da = ldf(yb);
            __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
            for (int g = 0; g < 4; ++g) {
                s0 = _mm256_add_epi32(s0, madd_group(w[2 * g], ld256(yb + 4 + 64 * g), _mm256_set1_epi32((int)sc32[2 * g])));
                s1 = _mm256_add_epi32(s1, madd_group(w[2 * g + 1], ld256(yb + 4 + 64 * g + 32), _mm256_set1_epi32((int)sc32[2 * g + 1])));
            }
            acc[t] = acc_step(acc[t], dw * da, _mm256_add_epi32(s0, s1));
            // min lanes: m_j * (bsums[2j] + bsums[2j+1]) with the pair added as 16-bit integers; lane k = j = 2k and 2k + 1 added
            const __m256i bs = ld256(yb + 260);
            const __m256i p = _mm256_madd_epi16(_mm256_add_epi16(bs, _mm256_srli_epi32(bs, 16)), mm);
            const __m256i v = _mm256_add_epi32(p, _mm256_srli_epi64(p, 32));
            accm[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin * da), _mm256_cvtepi32_ps(v), accm[t]);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = tree8(acc[t]) - tree4_even(accm[t]);
}

// ============================================================================================================================================
// Q6_K x Q8_K : 210-byte blocks (ql[128], qh[64], scales[16] int8, d half), bit-identical to dot_q6_K_q8_K_opt
// ============================================================================================================================================
void q6k_dot(const block_q6_K* x, int nb, const void* const* act, int nt, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i hmask = _mm256_set1_epi8(0x30);
    const __m256i pick = _mm256_set_epi8(3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2,
                                         1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0);
    __m256 acc[8];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 210;
        _mm_prefetch((const char*)(xb + 3 * 210), _MM_HINT_T0);
        _mm_prefetch((const char*)(xb + 3 * 210 + 128), _MM_HINT_T0);
        const uint8_t* ql = xb;
        const uint8_t* qh = xb + 128;
        alignas(32) int16_t sc16[16];
        const __m256i sc16v = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(xb + 192)));
        _mm256_store_si256((__m256i*)sc16, sc16v);
        __m256i w[8], scv[8];
        for (int h = 0; h < 2; ++h) {
            const __m256i a = ld256(ql + 64 * h);
            const __m256i b = ld256(ql + 64 * h + 32);
            const __m256i hb = ld256(qh + 32 * h);
            w[4 * h + 0] = _mm256_or_si256(_mm256_and_si256(a, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 4), hmask));
            w[4 * h + 1] = _mm256_or_si256(_mm256_and_si256(b, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 2), hmask));
            w[4 * h + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), lowmask), _mm256_and_si256(hb, hmask));
            w[4 * h + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), lowmask), _mm256_and_si256(_mm256_srli_epi16(hb, 2), hmask));
            for (int k = 0; k < 4; ++k) {
                int32_t pr;
                std::memcpy(&pr, &sc16[8 * h + 2 * k], 4);
                scv[4 * h + k] = _mm256_shuffle_epi8(_mm256_set1_epi32(pr), pick);
            }
        }
        const float dw = h2f(ld16(xb + 208));
        for (int t = 0; t < nt; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 292;
            const float da = ldf(yb);
            __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
            for (int h = 0; h < 2; ++h) {
                const uint8_t* aq = yb + 4 + 128 * h;
                s0 = _mm256_add_epi32(s0, madd_group(w[4 * h + 0], ld256(aq),      scv[4 * h + 0]));
                s1 = _mm256_add_epi32(s1, madd_group(w[4 * h + 1], ld256(aq + 32), scv[4 * h + 1]));
                s0 = _mm256_add_epi32(s0, madd_group(w[4 * h + 2], ld256(aq + 64), scv[4 * h + 2]));
                s1 = _mm256_add_epi32(s1, madd_group(w[4 * h + 3], ld256(aq + 96), scv[4 * h + 3]));
            }
            const __m256i bias = _mm256_madd_epi16(ld256(yb + 260), sc16v);
            const __m256i lanes = _mm256_sub_epi32(_mm256_add_epi32(s0, s1), _mm256_slli_epi32(bias, 5));
            acc[t] = acc_step(acc[t], dw * da, lanes);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = tree8(acc[t]);
}

// ============================================================================================================================================
// Q5_1 x Q8_1 : 24-byte weight blocks (d, m, qh[4], qs[16]) against 36-byte activation blocks (d, s, qs[32])
// ============================================================================================================================================
void q5_1_dot_nt(const block_q5_1* x, int nb, const void* const* act, int nt, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i bitsel = _mm256_set1_epi64x((long long)0x8040201008040201ull);   // bit (k mod 8) in byte k
    const __m256i pick = _mm256_set_epi64x(0x0303030303030303ll, 0x0202020202020202ll, 0x0101010101010101ll, 0x0000000000000000ll);   // byte k of the 32-bit mask -> element k
    const __m256i ones = _mm256_set1_epi16(1);
    // the mask expansion needs, per element e, byte e / 8 of qh: lane 0 (elements 0..15) uses qh bytes 0, 1 and lane 1 (elements 16..31) bytes 2, 3
    const __m256i sel = _mm256_set_epi8(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    (void)pick;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int n = (nt - t0) < 4 ? (nt - t0) : 4;
        __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        float summs[4] = {0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < nb; ++i) {
            const uint8_t* xb = xr + (size_t)i * 24;
            // element e (0..31): nibble of qs[e % 16] (low for e < 16, high otherwise) plus 16 * bit e of qh
            const __m128i raw = _mm_loadu_si128((const __m128i*)(xb + 8));
            const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), lowmask);
            const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32((int)ld32(xb + 4)), sel);
            const __m256i fifth = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits, bitsel), bitsel), _mm256_set1_epi8(0x10));
            const __m256i q5 = _mm256_or_si256(nib, fifth);
            const float dw = h2f(ld16(xb)), mw = h2f(ld16(xb + 2));
            for (int t = 0; t < n; ++t) {
                const uint8_t* yb = (const uint8_t*)act[t0 + t] + (size_t)i * 36;
                const __m256i lanes = _mm256_madd_epi16(_mm256_maddubs_epi16(q5, ld256(yb + 4)), ones);
                acc[t] = acc_step(acc[t], dw * h2f(ld16(yb)), lanes);
                summs[t] += mw * h2f(ld16(yb + 2));
            }
        }
        for (int t = 0; t < n; ++t) res[t0 + t] = tree8(acc[t]) + summs[t];
    }
}

// ============================================================================================================================================
// Q8_0 x Q8_0 (bit-identical to dot_q8_0_q8_0_opt for every nt=1..8)
// ============================================================================================================================================
namespace {

constexpr int kQ8MaxT = 8;
constexpr int kQ8MaxNb = 128;   // up to n = 4096 (Q4-lite: n_embd=2048 -> nb=64, n_ff=512 -> nb=16)

// Interleaved L1-resident activation pack: a_qs[i * NT + t] (32B aligned), a_d[i * DSTR + t] (pre-converted float scales).
template<int NT, int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT))>
inline void q8_0_pack_act(int nb, const void* const* act, __m256i* a_qs, float* a_d) {
    for (int i = 0; i < nb; ++i) {
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 34;
            _mm256_store_si256(a_qs + i * NT + t, ld256(yb + 2));
            a_d[i * DSTR + t] = h2f(ld16(yb));
        }
        for (int t = NT; t < DSTR; ++t) a_d[i * DSTR + t] = 0.0f;
    }
}

// Single row x NT tokens (reads weight row once, aligned L1D activations, vectorized scale mul -> memory-broadcast).
template<int NT, int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT))>
inline void q8_0_row1_packed(const uint8_t* xr, int nb, const __m256i* a_qs, const float* a_d, float* res) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 34;
        if ((i & 1) == 0 && i + 8 < nb) _mm_prefetch((const char*)(xb + 8 * 34), _MM_HINT_T0);
        const __m256i w = ld256(xb + 2);
        const __m256i aw = _mm256_sign_epi8(w, w);
        const float dw = h2f(ld16(xb));
        const __m256i* y_i = a_qs + i * NT;
        const float* d_i = a_d + i * DSTR;
        if constexpr (NT >= 5) {
            alignas(32) float D[8];
            _mm256_store_ps(D, _mm256_mul_ps(_mm256_set1_ps(dw), _mm256_load_ps(d_i)));
            for (int t = 0; t < NT; ++t) {
                const __m256i sy = _mm256_sign_epi8(_mm256_load_si256(y_i + t), w);
                const __m256 dv = _mm256_broadcast_ss(D + t);
                acc[t] = _mm256_fmadd_ps(dv, _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, sy), ones)), acc[t]);
            }
        } else if constexpr (NT == 4) {
            alignas(16) float D[4];
            _mm_store_ps(D, _mm_mul_ps(_mm_set1_ps(dw), _mm_load_ps(d_i)));
            for (int t = 0; t < 4; ++t) {
                const __m256i sy = _mm256_sign_epi8(_mm256_load_si256(y_i + t), w);
                const __m256 dv = _mm256_broadcast_ss(D + t);
                acc[t] = _mm256_fmadd_ps(dv, _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, sy), ones)), acc[t]);
            }
        } else {
            for (int t = 0; t < NT; ++t) {
                const __m256i sy = _mm256_sign_epi8(_mm256_load_si256(y_i + t), w);
                acc[t] = acc_step(acc[t], dw * d_i[t], _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sy), ones));
            }
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]);
}

// Two rows x NT tokens (NT <= 4): shares activation loads y_i[t] and d_i[t] across 2 weight rows & hides 5-cycle Haswell FMA latency!
template<int NT, int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT))>
inline void q8_0_row2_packed(const uint8_t* xr0, const uint8_t* xr1, int nb, const __m256i* a_qs, const float* a_d,
                             float* res0, float* res1) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) {
        acc0[t] = _mm256_setzero_ps();
        acc1[t] = _mm256_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb0 = xr0 + (size_t)i * 34;
        const uint8_t* xb1 = xr1 + (size_t)i * 34;
        if ((i & 1) == 0 && i + 8 < nb) {
            _mm_prefetch((const char*)(xb0 + 8 * 34), _MM_HINT_T0);
            _mm_prefetch((const char*)(xb1 + 8 * 34), _MM_HINT_T0);
        }
        const __m256i w0 = ld256(xb0 + 2);
        const __m256i w1 = ld256(xb1 + 2);
        const __m256i aw0 = _mm256_sign_epi8(w0, w0);
        const __m256i aw1 = _mm256_sign_epi8(w1, w1);
        const float dw0 = h2f(ld16(xb0));
        const float dw1 = h2f(ld16(xb1));
        const __m256i* y_i = a_qs + i * NT;
        const float* d_i = a_d + i * DSTR;
        if constexpr (NT == 4) {
            alignas(16) float D0[4], D1[4];
            const __m128 dv = _mm_load_ps(d_i);
            _mm_store_ps(D0, _mm_mul_ps(_mm_set1_ps(dw0), dv));
            _mm_store_ps(D1, _mm_mul_ps(_mm_set1_ps(dw1), dv));
            for (int t = 0; t < 4; ++t) {
                const __m256i yv = _mm256_load_si256(y_i + t);
                const __m256i sy0 = _mm256_sign_epi8(yv, w0);
                const __m256i sy1 = _mm256_sign_epi8(yv, w1);
                acc0[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(D0 + t), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aw0, sy0), ones)), acc0[t]);
                acc1[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(D1 + t), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aw1, sy1), ones)), acc1[t]);
            }
        } else {
            for (int t = 0; t < NT; ++t) {
                const __m256i yv = _mm256_load_si256(y_i + t);
                const float dy = d_i[t];
                const __m256i sy0 = _mm256_sign_epi8(yv, w0);
                const __m256i sy1 = _mm256_sign_epi8(yv, w1);
                acc0[t] = acc_step(acc0[t], dw0 * dy, _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, sy0), ones));
                acc1[t] = acc_step(acc1[t], dw1 * dy, _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, sy1), ones));
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        res0[t] = tree8(acc0[t]);
        res1[t] = tree8(acc1[t]);
    }
}

template<int NT>
inline void q8_0_gu_chunk(const uint8_t* blob, size_t gu_row, size_t up_off, int nb, const void* const* act,
                          float* const* ff, int r0, int r1) {
    constexpr int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT));
    alignas(32) __m256i a_qs[kQ8MaxNb * NT];
    alignas(32) float a_d[kQ8MaxNb * DSTR];
    q8_0_pack_act<NT, DSTR>(nb, act, a_qs, a_d);
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t)r * gu_row;
        const uint8_t* ur = blob + up_off + (size_t)r * gu_row;
        if constexpr (NT <= 4) {
            q8_0_row2_packed<NT, DSTR>(gr, ur, nb, a_qs, a_d, g, u);
        } else {
            q8_0_row1_packed<NT, DSTR>(gr, nb, a_qs, a_d, g);
            q8_0_row1_packed<NT, DSTR>(ur, nb, a_qs, a_d, u);
        }
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template<int NT>
inline void q8_0_down_chunk(const uint8_t* w, size_t row_bytes, int nb, const void* const* act,
                            float* const* out, int r0, int r1) {
    constexpr int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT));
    alignas(32) __m256i a_qs[kQ8MaxNb * NT];
    alignas(32) float a_d[kQ8MaxNb * DSTR];
    q8_0_pack_act<NT, DSTR>(nb, act, a_qs, a_d);
    int r = r0;
    if constexpr (NT <= 4) {
        float s0[NT], s1[NT];
        for (; r + 1 < r1; r += 2) {
            const uint8_t* wr0 = w + (size_t)r * row_bytes;
            q8_0_row2_packed<NT, DSTR>(wr0, wr0 + row_bytes, nb, a_qs, a_d, s0, s1);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = s0[t];
                out[t][r + 1] = s1[t];
            }
        }
    }
    float s[NT];
    for (; r < r1; ++r) {
        q8_0_row1_packed<NT, DSTR>(w + (size_t)r * row_bytes, nb, a_qs, a_d, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

template<int NT>
inline void q8_0_dot_direct(const uint8_t* xr, int nb, const void* const* act, float* res) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 34;
        if ((i & 1) == 0 && i + 8 < nb) _mm_prefetch((const char*)(xb + 8 * 34), _MM_HINT_T0);
        const __m256i w = ld256(xb + 2);
        const __m256i aw = _mm256_sign_epi8(w, w);
        const float dw = h2f(ld16(xb));
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 34;
            const __m256i sy = _mm256_sign_epi8(ld256(yb + 2), w);
            acc[t] = acc_step(acc[t], dw * h2f(ld16(yb)), _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sy), ones));
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]);
}

}  // namespace

void q8_0_dot_nt(const block_q8_0* x, int nb, const void* const* act, int nt, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    for (int t0 = 0; t0 < nt; t0 += kQ8MaxT) {
        const int n = (nt - t0) < kQ8MaxT ? (nt - t0) : kQ8MaxT;
        switch (n) {
            case 1: q8_0_dot_direct<1>(xr, nb, act + t0, res + t0); break;
            case 2: q8_0_dot_direct<2>(xr, nb, act + t0, res + t0); break;
            case 3: q8_0_dot_direct<3>(xr, nb, act + t0, res + t0); break;
            case 4: q8_0_dot_direct<4>(xr, nb, act + t0, res + t0); break;
            case 5: q8_0_dot_direct<5>(xr, nb, act + t0, res + t0); break;
            case 6: q8_0_dot_direct<6>(xr, nb, act + t0, res + t0); break;
            case 7: q8_0_dot_direct<7>(xr, nb, act + t0, res + t0); break;
            default: q8_0_dot_direct<8>(xr, nb, act + t0, res + t0); break;
        }
    }
}

void q8_0_gu_rows_avx2(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                       float* const* ff, int r0, int r1) {
    const int nb = n / QK8_0;
    if (nb > kQ8MaxNb) {
        for (int t0 = 0; t0 < nt; t0 += kQ8MaxT) {
            const int m = (nt - t0) < kQ8MaxT ? (nt - t0) : kQ8MaxT;
            float g[kQ8MaxT], u[kQ8MaxT];
            for (int r = r0; r < r1; ++r) {
                q8_0_dot_nt((const block_q8_0*)(blob + (size_t)r * gu_row), nb, act + t0, m, g);
                q8_0_dot_nt((const block_q8_0*)(blob + up_off + (size_t)r * gu_row), nb, act + t0, m, u);
                for (int t = 0; t < m; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
            }
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += kQ8MaxT) {
        const int m = (nt - t0) < kQ8MaxT ? (nt - t0) : kQ8MaxT;
        switch (m) {
            case 1: q8_0_gu_chunk<1>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 2: q8_0_gu_chunk<2>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 3: q8_0_gu_chunk<3>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 4: q8_0_gu_chunk<4>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 5: q8_0_gu_chunk<5>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 6: q8_0_gu_chunk<6>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 7: q8_0_gu_chunk<7>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            default: q8_0_gu_chunk<8>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
        }
    }
}

void q8_0_rows_avx2(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                    int r0, int r1) {
    const int nb = n / QK8_0;
    if (nb > kQ8MaxNb) {
        for (int t0 = 0; t0 < nt; t0 += kQ8MaxT) {
            const int m = (nt - t0) < kQ8MaxT ? (nt - t0) : kQ8MaxT;
            float s[kQ8MaxT];
            for (int r = r0; r < r1; ++r) {
                q8_0_dot_nt((const block_q8_0*)(w + (size_t)r * row_bytes), nb, act + t0, m, s);
                for (int t = 0; t < m; ++t) out[t0 + t][r] = s[t];
            }
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += kQ8MaxT) {
        const int m = (nt - t0) < kQ8MaxT ? (nt - t0) : kQ8MaxT;
        switch (m) {
            case 1: q8_0_down_chunk<1>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 2: q8_0_down_chunk<2>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 3: q8_0_down_chunk<3>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 4: q8_0_down_chunk<4>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 5: q8_0_down_chunk<5>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 6: q8_0_down_chunk<6>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 7: q8_0_down_chunk<7>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            default: q8_0_down_chunk<8>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
        }
    }
}

}  // namespace strata::kernels::cpu::kqd
