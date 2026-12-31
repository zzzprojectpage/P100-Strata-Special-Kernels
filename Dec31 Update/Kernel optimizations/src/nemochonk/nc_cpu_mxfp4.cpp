#include <vector>
#include <string>
#include <cstdio>
#include <cstdlib>
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

#ifndef _WIN32
#include <pthread.h>
#include <sched.h>
#include <fstream>
#include <sstream>
static std::vector<int> nc_read_node_cpus_phys_first(int node) {
    std::vector<int> all_cpus;
    std::ifstream ifs("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
    std::string line;
    if (std::getline(ifs, line)) {
        std::stringstream ss(line);
        std::string tok;
        while (std::getline(ss, tok, ","[0])) {
            int a = 0, b = 0;
            if (std::sscanf(tok.c_str(), "%d-%d", &a, &b) == 2) {
                for (int c = a; c <= b; ++c) all_cpus.push_back(c);
            } else if (std::sscanf(tok.c_str(), "%d", &a) == 1) {
                all_cpus.push_back(a);
            }
        }
    }
    // Order physical cores first (first sibling in thread_siblings_list == self)
    std::vector<int> phys, ht;
    for (int c : all_cpus) {
        std::ifstream sf("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
        int first = c;
        if (sf) sf >> first;
        if (first == c) phys.push_back(c);
        else ht.push_back(c);
    }
    phys.insert(phys.end(), ht.begin(), ht.end());
    return phys;
}
static void nc_pin_this_thread_to_cpu(int cpu_id) noexcept {
    if (cpu_id < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}
#else
static std::vector<int> nc_read_node_cpus_phys_first(int) { return {}; }
static void nc_pin_this_thread_to_cpu(int) noexcept {}
#endif
// engine/src/nemochonk/nc_cpu_mxfp4.cpp - Baseline-ISA CPU expert coordinator with runtime AVX2 / ARM64 NEON / scalar dispatch + Strata S_K gemm_sk_q8_1.
#include "nc_cpu_mxfp4.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace strata::nemochonk {

#if defined(NC_HAVE_AVX2_TU)
void nc_mxfp4_w1_block32_f32_packed_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                              const float* x_pack, int cnt, int K,
                                              float* out_base, int out_stride, int pref_mode,
                                              int use_ob) noexcept;
void nc_mxfp4_w1_block32_f32_ktiled_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                              const float* const* x_de_ptrs, int cnt, int K,
                                              float* out_base, int out_stride, int pref_mode,
                                              int kc) noexcept;
void nc_mxfp4_w2_block32_batched_deint_sf_avx2_impl(const uint8_t* const* cp, int n_cols,
                                                    const float* blk_sf_de, const float* h_col_major,
                                                    int tot_m, float* local_out, int L, int mode) noexcept;
void nc_clamped_relu2_batch_exact_avx2_impl(const float* x_in, float* y_out,
                                            int n, float clamp_scale) noexcept;
#endif

namespace {
constexpr int kNcP6MaxM = 64;
constexpr int kNcP6Stripes = 64;
struct alignas(64) NcP6StripeLock { std::atomic_flag flag = ATOMIC_FLAG_INIT; };
NcP6StripeLock g_p6_locks[2][kNcP6Stripes];
std::vector<uint8_t> g_p6_tok_zeroed[2];
bool g_p6_sock_reduce_active = false;
int g_p6_n_sock_bufs = 1;

static inline bool nc_pf_skip_q16_enabled() noexcept {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_NC_PF_SKIP_Q16");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}
static inline int nc_p6_max_m() noexcept {
    static const int v = [] {
        const char* e = std::getenv("STRATA_NC_P6_MAX_M");
        int m = e ? std::atoi(e) : kNcP6MaxM;
        if (m < 8) m = 8;
        if (m > kNcP6MaxM) m = kNcP6MaxM;
        return m;
    }();
    return v;
}
static inline bool nc_pf_sock_reduce_enabled() noexcept {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_NC_PF_SOCK_REDUCE");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}
static inline bool nc_pf_prep_par_enabled() noexcept {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_NC_PF_PREP_PAR");
        return e ? (std::atoi(e) != 0) : false;
    }();
    return v;
}
static inline int nc_pf_w2_batch_mode() noexcept {
    static const int v = [] {
        const char* e = std::getenv("STRATA_NC_PF_W2_BATCH");
        if (!e) return 1;
        int m = std::atoi(e);
        return (m < 0) ? 0 : (m > 2 ? 2 : m);
    }();
    return v;
}
static inline int nc_pf_w1_ob_mode() noexcept {
    static const int v = [] {
        const char* e = std::getenv("STRATA_NC_PF_W1_OB");
        if (!e) return 0;  // Default 0: 28-thread Broadwell-EP microbench showed pure AVX2 3x4+2x6 beats OpenBLAS 1.15-4.3x
        int m = std::atoi(e);
        return (m < 0) ? 0 : (m > 2 ? 2 : m);
    }();
    return v;
}
static inline bool nc_pf_w1_3x4_enabled() noexcept {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_NC_PF_W1_3X4");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}
static inline bool nc_pf_w1_ktiled_enabled() noexcept {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_NC_PF_W1_KTILED");
        return e ? (std::atoi(e) != 0) : false;
    }();
    return v;
}
static inline int nc_pf_w1_kt_kc() noexcept {
    static const int v = [] {
        const char* e = std::getenv("STRATA_NC_PF_W1_KT_KC");
        if (!e) return 128;
        int k = std::atoi(e);
        return (k == 64) ? 64 : 128;
    }();
    return v;
}
static inline int nc_pf_w1_kt_min_m() noexcept {
    static const int v = [] {
        const char* e = std::getenv("STRATA_NC_PF_W1_KT_MIN_M");
        if (!e) return 12;
        int m = std::atoi(e);
        return (m < 1) ? 1 : m;
    }();
    return v;
}
static inline bool nc_pf_m11_opt_enabled() noexcept {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_NC_PF_M11_OPT");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}
static inline int nc_pf_w2_min_m() noexcept {
    static const int v = [] {
        const char* e = std::getenv("STRATA_NC_PF_W2_MIN_M");
        if (!e) return 12;
        int m = std::atoi(e);
        return (m < 2) ? 2 : (m > kNcP6MaxM ? kNcP6MaxM : m);
    }();
    return v;
}
}  // namespace

static inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

bool nc_cpu_has_avx2() noexcept {
#if defined(NC_HAVE_AVX2_TU)
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuid(regs, 1);
    bool osxsave = (regs[2] & (1 << 27)) != 0;
    bool avx     = (regs[2] & (1 << 28)) != 0;
    bool f16c    = (regs[2] & (1 << 29)) != 0;
    bool fma     = (regs[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !f16c || !fma) return false;
    unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    return false;
#endif
#else
    return false;
#endif
}

const char* active_mxfp4_cpu_isa() noexcept {
    if (nc_cpu_has_avx2()) return "avx2-fma";
#if defined(__aarch64__) || defined(_M_ARM64)
    return "neon";
#else
    return "scalar";
#endif
}

static inline float e8m0_to_f32(uint8_t e) noexcept {
    if (e == 0) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float v;
    std::memcpy(&v, &bits, sizeof(float));
    return v;
}

static inline float bf16_round_f32(float x) noexcept {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(float));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    std::memcpy(&x, &u, sizeof(float));
    return x;
}

static bool g_nc_fast_tanh = false;

static inline float fast_tanh_pade76(float x) noexcept {
    if (x >= 4.5f) return 1.0f;
    const float x2 = x * x;
    const float num = x * (135135.0f + x2 * (17325.0f + x2 * (378.0f + x2)));
    const float den = 135135.0f + x2 * (62370.0f + x2 * (3150.0f + x2 * 28.0f));
    const float t = num / den;
    return t > 1.0f ? 1.0f : t;
}

static inline float clamped_relu2_scalar(float x, float clamp_scale) noexcept {
    if (x <= 0.0f) return 0.0f;
    if (x >= clamp_scale * 10.0f) {
        const float c = bf16_round_f32(clamp_scale);
        return bf16_round_f32(c * c);
    }
    const float tx = x / clamp_scale;
    float c = clamp_scale * (g_nc_fast_tanh ? fast_tanh_pade76(tx) : std::tanh(tx));
    c = bf16_round_f32(c);
    return c > 0.0f ? bf16_round_f32(c * c) : 0.0f;
}

static inline strata::quant::sk::SkCode fmt_to_sk(ExpertFmt f) noexcept {
    using strata::quant::sk::SkCode;
    if (f == ExpertFmt::S4_K) return SkCode::S4_K;
    if (f == ExpertFmt::S3_K) return SkCode::S3_K;
    return SkCode::S2_K;
}

static constexpr float kE2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

#if defined(__aarch64__) || defined(_M_ARM64)
static float mxfp4_dot_f32_neon(const uint8_t* packed_row, const uint8_t* scale_row,
                                const float* x, int K) noexcept {
    static constexpr int8_t kLut2x[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    const int8x16_t lut = vld1q_s8(kLut2x);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    const int n_blocks = K >> 5;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const float32x4_t vs = vdupq_n_f32(0.5f * e8m0_to_f32(e));
        const uint8x16_t raw = vld1q_u8(packed_row + (b << 4));
        const int8x16_t lo = vqtbl1q_s8(lut, vandq_u8(raw, mask_lo));
        const int8x16_t hi = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
        const int8x16x2_t zipped = vzipq_s8(lo, hi);
        const float* xb = x + (b << 5);
        auto accum16 = [&](int8x16_t q16, const float* xp) {
            int16x8_t s0 = vmovl_s8(vget_low_s8(q16));
            int16x8_t s1 = vmovl_s8(vget_high_s8(q16));
            float32x4_t b0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))), vld1q_f32(xp + 0));
            b0 = vmlaq_f32(b0, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vld1q_f32(xp + 4));
            float32x4_t b1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))), vld1q_f32(xp + 8));
            b1 = vmlaq_f32(b1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vld1q_f32(xp + 12));
            acc0 = vmlaq_f32(acc0, b0, vs);
            acc1 = vmlaq_f32(acc1, b1, vs);
        };
        accum16(zipped.val[0], xb + 0);
        accum16(zipped.val[1], xb + 16);
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}
#endif

static float mxfp4_dot_f32_scalar(const uint8_t* packed_row, const uint8_t* scale_row,
                                  const float* x, int K) noexcept {
    const int n_blocks = K >> 5;
    float total = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const float sc = e8m0_to_f32(scale_row[b]);
        if (sc == 0.0f) continue;
        float bacc = 0.0f;
        const uint8_t* pb = packed_row + (b << 4);
        const float* xb = x + (b << 5);
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = pb[j];
            bacc += kE2M1Lut[byte & 0x0F] * xb[2 * j] + kE2M1Lut[byte >> 4] * xb[2 * j + 1];
        }
        total += bacc * sc;
    }
    return total;
}

float mxfp4_dot_f32_avx2(const uint8_t* packed_row, const uint8_t* scale_row,
                         const float* x, int K) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (nc_cpu_has_avx2()) {
        return nc_mxfp4_dot_f32_avx2_impl(packed_row, scale_row, x, K);
    }
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    return mxfp4_dot_f32_neon(packed_row, scale_row, x, K);
#else
    return mxfp4_dot_f32_scalar(packed_row, scale_row, x, K);
#endif
}

static inline void mxfp4_gemv_4rows(
    bool use_avx2,
    const uint8_t* packed_base, size_t packed_stride,
    const uint8_t* scale_base,  size_t scale_stride,
    const float* x, int K, float out4[4]) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (use_avx2) {
        nc_mxfp4_gemv_4rows_avx2_impl(packed_base, packed_stride, scale_base, scale_stride, x, K, out4);
        return;
    }
#else
    (void)use_avx2;
#endif
    for (int r = 0; r < 4; ++r) {
        out4[r] = mxfp4_dot_f32_avx2(packed_base + (size_t)r * packed_stride,
                                     scale_base + (size_t)r * scale_stride, x, K);
    }
}

static inline void mxfp4_row_multi_tok(
    bool use_avx2,
    const uint8_t* packed_row, const uint8_t* scale_row,
    const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (use_avx2) {
        nc_mxfp4_row_multi_tok_avx2_impl(packed_row, scale_row, x_ptrs, cnt, K, out_m);
        return;
    }
#else
    (void)use_avx2;
#endif
    for (int m = 0; m < cnt; ++m) {
        out_m[m] = mxfp4_dot_f32_avx2(packed_row, scale_row, x_ptrs[m], K);
    }
}


// ---- Portable scalar K-quant activation quantizer & dot fallbacks (used on non-AVX2 / ARM64) ----
namespace {

inline void quant_f32_to_q8_1_scalar(const float* x, NcCpuActQ8_1* out, int K) noexcept {
    const int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 5);
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        if (amax < 1e-30f) {
            out[b].d = 0.0f;
            out[b].s = 0.0f;
            std::memset(out[b].qs, 0, 32);
            continue;
        }
        const float d = amax / 127.0f;
        const float id = 127.0f / amax;
        int sum_q = 0;
        for (int i = 0; i < 32; ++i) {
            float r = xb[i] * id;
            if (r > 127.0f) r = 127.0f;
            if (r < -127.0f) r = -127.0f;
            int q = (int)std::nearbyintf(r);
            out[b].qs[i] = (int8_t)q;
            sum_q += q;
        }
        out[b].d = d;
        out[b].s = d * (float)sum_q;
    }
}

inline void kquant_row_multi_tok_scalar(NcQuantType qt, const uint8_t* row,
                                        const NcCpuActQ8_1* const* act_ptrs, int cnt, int K,
                                        float* out_m) noexcept {
    float acc[8] = {};
    if (qt == NcQuantType::Q4_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 144u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const float dmin = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 2));
            const uint8_t* sc = p + 4;
            const uint8_t* qs = p + 16;
            for (int g = 0; g < 4; ++g) {
                uint8_t sc0, m0, sc1, m1;
                nc_dq::get_scale_min_k4(2 * g,     sc, sc0, m0);
                nc_dq::get_scale_min_k4(2 * g + 1, sc, sc1, m1);
                const float d0 = d * (float)sc0, n0 = dmin * (float)m0;
                const float d1 = d * (float)sc1, n1 = dmin * (float)m1;
                for (int m = 0; m < cnt; ++m) {
                    const NcCpuActQ8_1& a0 = act_ptrs[m][(sb << 3) + 2 * g];
                    const NcCpuActQ8_1& a1 = act_ptrs[m][(sb << 3) + 2 * g + 1];
                    int i0 = 0, i1 = 0;
                    for (int l = 0; l < 32; ++l) {
                        uint8_t v = qs[32 * g + l];
                        i0 += (int)(v & 15u) * (int)a0.qs[l];
                        i1 += (int)(v >> 4)  * (int)a1.qs[l];
                    }
                    acc[m] += (d0 * a0.d) * (float)i0 - n0 * a0.s + (d1 * a1.d) * (float)i1 - n1 * a1.s;
                }
            }
        }
    } else if (qt == NcQuantType::Q5_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 176u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const float dmin = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 2));
            const uint8_t* sc = p + 4;
            const uint8_t* qh = p + 16;
            const uint8_t* qs = p + 48;
            for (int g = 0; g < 4; ++g) {
                uint8_t sc0, m0, sc1, m1;
                nc_dq::get_scale_min_k4(2 * g,     sc, sc0, m0);
                nc_dq::get_scale_min_k4(2 * g + 1, sc, sc1, m1);
                const float d0 = d * (float)sc0, n0 = dmin * (float)m0;
                const float d1 = d * (float)sc1, n1 = dmin * (float)m1;
                for (int m = 0; m < cnt; ++m) {
                    const NcCpuActQ8_1& a0 = act_ptrs[m][(sb << 3) + 2 * g];
                    const NcCpuActQ8_1& a1 = act_ptrs[m][(sb << 3) + 2 * g + 1];
                    int i0 = 0, i1 = 0;
                    for (int l = 0; l < 32; ++l) {
                        uint8_t v = qs[32 * g + l];
                        int q0 = (int)(v & 15u) | (int)(((qh[l] >> (2 * g)) & 1u) << 4);
                        int q1 = (int)(v >> 4)  | (int)(((qh[l] >> (2 * g + 1)) & 1u) << 4);
                        i0 += q0 * (int)a0.qs[l];
                        i1 += q1 * (int)a1.qs[l];
                    }
                    acc[m] += (d0 * a0.d) * (float)i0 - n0 * a0.s + (d1 * a1.d) * (float)i1 - n1 * a1.s;
                }
            }
        }
    } else if (qt == NcQuantType::Q6_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 210u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 208));
            const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
            int8_t q[256];
            for (int n = 0; n < 2; ++n) {
                const uint8_t* ql = p + 64 * n;
                const uint8_t* qh = p + 128 + 32 * n;
                for (int l = 0; l < 32; ++l) {
                    q[128 * n + l +  0] = (int8_t)(((ql[l] & 15u)      | (((qh[l] >> 0) & 3u) << 4)) - 32);
                    q[128 * n + l + 32] = (int8_t)(((ql[l + 32] & 15u) | (((qh[l] >> 2) & 3u) << 4)) - 32);
                    q[128 * n + l + 64] = (int8_t)(((ql[l] >> 4)       | (((qh[l] >> 4) & 3u) << 4)) - 32);
                    q[128 * n + l + 96] = (int8_t)(((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3u) << 4)) - 32);
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int lo16 = 0, hi16 = 0;
                    for (int l = 0; l < 16; ++l) {
                        lo16 += (int)q[32 * b + l]      * (int)a[b].qs[l];
                        hi16 += (int)q[32 * b + 16 + l] * (int)a[b].qs[16 + l];
                    }
                    acc[m] += (d * a[b].d) * (float)((int)sc[2 * b] * lo16 + (int)sc[2 * b + 1] * hi16);
                }
            }
        }
    } else if (qt == NcQuantType::Q3_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 110u;
            const uint8_t* hm = p;
            const uint8_t* qs = p + 32;
            const uint8_t* sc_raw = p + 96;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 108));
            int sc[16];
            for (int t = 0; t < 16; ++t) {
                int lo4 = (t < 8) ? (sc_raw[t] & 15) : (sc_raw[t - 8] >> 4);
                int hi2 = (sc_raw[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
                sc[t] = (lo4 | (hi2 << 4)) - 32;
            }
            int8_t q[256];
            for (int n = 0; n < 2; ++n) {
                for (int k = 0; k < 4; ++k) {
                    for (int l = 0; l < 32; ++l) {
                        int lo = (qs[32 * n + l] >> (2 * k)) & 3;
                        int hb = (hm[l] >> (4 * n + k)) & 1;
                        q[128 * n + 32 * k + l] = (int8_t)(hb ? lo : (lo - 4));
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int lo16 = 0, hi16 = 0;
                    for (int l = 0; l < 16; ++l) {
                        lo16 += (int)q[32 * b + l]      * (int)a[b].qs[l];
                        hi16 += (int)q[32 * b + 16 + l] * (int)a[b].qs[16 + l];
                    }
                    acc[m] += (d * a[b].d) * (float)(sc[2 * b] * lo16 + sc[2 * b + 1] * hi16);
                }
            }
        }
    } else if (qt == NcQuantType::Q8_0) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 34u;
            const float dw = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int l = 0; l < 32; ++l) dot += (int)(int8_t)p[2 + l] * (int)a.qs[l];
                acc[m] += (dw * a.d) * (float)dot;
            }
        }
    } else if (qt == NcQuantType::IQ2_XXS) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 66u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            int8_t q[256];
            float db[8];
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint32_t aux0 = nc_dq::rd_u32(qs + ib32 * 8);
                const uint32_t aux1 = nc_dq::rd_u32(qs + ib32 * 8 + 4);
                db[ib32] = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint64_t grid = iq::iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
                    const uint8_t signs = iq::ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                    for (int j = 0; j < 8; ++j) {
                        const int gv = (int)((uint8_t)((grid >> (8 * j)) & 0xFFu));
                        q[ib32 * 32 + l * 8 + j] = (int8_t)((signs & iq::kmask_iq2xs[j]) ? -gv : gv);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int dot = 0;
                    for (int l = 0; l < 32; ++l) dot += (int)q[32 * b + l] * (int)a[b].qs[l];
                    acc[m] += (db[b] * a[b].d) * (float)dot;
                }
            }
        }
    } else if (qt == NcQuantType::IQ2_XS) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 74u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            const uint8_t* sc = p + 66;
            int8_t q[256];
            float db[16];
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                db[2 * ib32]     = d * (0.5f + (float)(sc[ib32] & 0xFu)) * 0.25f;
                db[2 * ib32 + 1] = d * (0.5f + (float)(sc[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint16_t q16 = nc_dq::rd_u16(qs + (ib32 * 4 + l) * 2);
                    const uint64_t grid = iq::iq2xs_grid[q16 & 511u];
                    const uint8_t signs = iq::ksigns_iq2xs[q16 >> 9];
                    for (int j = 0; j < 8; ++j) {
                        const int gv = (int)((uint8_t)((grid >> (8 * j)) & 0xFFu));
                        q[ib32 * 32 + l * 8 + j] = (int8_t)((signs & iq::kmask_iq2xs[j]) ? -gv : gv);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int lo16 = 0, hi16 = 0;
                    for (int l = 0; l < 16; ++l) {
                        lo16 += (int)q[32 * b + l]      * (int)a[b].qs[l];
                        hi16 += (int)q[32 * b + 16 + l] * (int)a[b].qs[16 + l];
                    }
                    acc[m] += a[b].d * (db[2 * b] * (float)lo16 + db[2 * b + 1] * (float)hi16);
                }
            }
        }
    } else if (qt == NcQuantType::IQ3_XXS) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 98u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            const uint8_t* sc = p + 66;
            int8_t q[256];
            float db[8];
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint32_t aux1 = nc_dq::rd_u32(sc + ib32 * 4);
                db[ib32] = d * (0.5f + (float)(aux1 >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g0 = iq::iq3xxs_grid[qs[ib32 * 8 + 2 * l]];
                    const uint32_t g1 = iq::iq3xxs_grid[qs[ib32 * 8 + 2 * l + 1]];
                    const uint8_t signs = iq::ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                    for (int j = 0; j < 4; ++j) {
                        const int v0 = (int)((uint8_t)((g0 >> (8 * j)) & 0xFFu));
                        const int v1 = (int)((uint8_t)((g1 >> (8 * j)) & 0xFFu));
                        q[ib32 * 32 + l * 8 + j]     = (int8_t)((signs & iq::kmask_iq2xs[j]) ? -v0 : v0);
                        q[ib32 * 32 + l * 8 + 4 + j] = (int8_t)((signs & iq::kmask_iq2xs[j + 4]) ? -v1 : v1);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int dot = 0;
                    for (int l = 0; l < 32; ++l) dot += (int)q[32 * b + l] * (int)a[b].qs[l];
                    acc[m] += (db[b] * a[b].d) * (float)dot;
                }
            }
        }
    } else if (qt == NcQuantType::Q2_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 84u;
            const uint8_t* sc = p;
            const uint8_t* qs = p + 16;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 80));
            const float dmin = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 82));
            int8_t q[256];
            int is = 0;
            for (int n = 0; n < 2; ++n) {
                const uint8_t* qptr = qs + 32 * n;
                for (int shift = 0; shift < 8; shift += 2) {
                    for (int l = 0; l < 16; ++l) {
                        q[128 * n + 16 * shift + l]      = (int8_t)((qptr[l] >> shift) & 3u);
                        q[128 * n + 16 * shift + 16 + l] = (int8_t)((qptr[l + 16] >> shift) & 3u);
                    }
                    is += 2;
                }
            }
            (void)is;
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    const uint8_t s0 = sc[2 * b], s1 = sc[2 * b + 1];
                    int lo16 = 0, hi16 = 0, sum_a_lo = 0, sum_a_hi = 0;
                    for (int l = 0; l < 16; ++l) {
                        lo16 += (int)q[32 * b + l]      * (int)a[b].qs[l];
                        hi16 += (int)q[32 * b + 16 + l] * (int)a[b].qs[16 + l];
                        sum_a_lo += (int)a[b].qs[l];
                        sum_a_hi += (int)a[b].qs[16 + l];
                    }
                    acc[m] += a[b].d * (d * ((float)(s0 & 15u) * (float)lo16 + (float)(s1 & 15u) * (float)hi16)
                                        - dmin * ((float)(s0 >> 4) * (float)sum_a_lo + (float)(s1 >> 4) * (float)sum_a_hi));
                }
            }
        }
    } else if (qt == NcQuantType::IQ2_S) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 82u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            const uint8_t* signs = qs + 32;
            const uint8_t* qh = p + 66;
            const uint8_t* sc = p + 74;
            int8_t q[256];
            float db[16];
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                db[2 * ib32]     = d * (0.5f + (float)(sc[ib32] & 0xFu)) * 0.25f;
                db[2 * ib32 + 1] = d * (0.5f + (float)(sc[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t gidx = (uint32_t)qs[ib32 * 4 + l] | (((uint32_t)(qh[ib32] >> (2 * l)) & 3u) << 8);
                    const uint64_t grid = iq::iq2s_grid[gidx];
                    const uint8_t sbyte = signs[ib32 * 4 + l];
                    for (int j = 0; j < 8; ++j) {
                        const int gv = (int)((uint8_t)((grid >> (8 * j)) & 0xFFu));
                        q[ib32 * 32 + l * 8 + j] = (int8_t)((sbyte & iq::kmask_iq2xs[j]) ? -gv : gv);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int lo16 = 0, hi16 = 0;
                    for (int l = 0; l < 16; ++l) {
                        lo16 += (int)q[32 * b + l]      * (int)a[b].qs[l];
                        hi16 += (int)q[32 * b + 16 + l] * (int)a[b].qs[16 + l];
                    }
                    acc[m] += a[b].d * (db[2 * b] * (float)lo16 + db[2 * b + 1] * (float)hi16);
                }
            }
        }
    } else if (qt == NcQuantType::IQ3_S) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 110u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            const uint8_t* qh = p + 66;
            const uint8_t* signs = p + 74;
            const uint8_t* sc = p + 106;
            int8_t q[256];
            float db[8];
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t sc4 = (ib32 & 1) ? (sc[ib32 >> 1] >> 4) : (sc[ib32 >> 1] & 0xFu);
                db[ib32] = d * (1.0f + 2.0f * (float)sc4);
                for (int l = 0; l < 4; ++l) {
                    const uint32_t i0 = (uint32_t)qs[ib32 * 8 + 2 * l]     | (((uint32_t)(qh[ib32] >> (2 * l))     & 1u) << 8);
                    const uint32_t i1 = (uint32_t)qs[ib32 * 8 + 2 * l + 1] | (((uint32_t)(qh[ib32] >> (2 * l + 1)) & 1u) << 8);
                    const uint32_t g0 = iq::iq3s_grid[i0];
                    const uint32_t g1 = iq::iq3s_grid[i1];
                    const uint8_t sbyte = signs[ib32 * 4 + l];
                    for (int j = 0; j < 4; ++j) {
                        const int v0 = (int)((uint8_t)((g0 >> (8 * j)) & 0xFFu));
                        const int v1 = (int)((uint8_t)((g1 >> (8 * j)) & 0xFFu));
                        q[ib32 * 32 + l * 8 + j]     = (int8_t)((sbyte & iq::kmask_iq2xs[j])     ? -v0 : v0);
                        q[ib32 * 32 + l * 8 + 4 + j] = (int8_t)((sbyte & iq::kmask_iq2xs[j + 4]) ? -v1 : v1);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int dot = 0;
                    for (int l = 0; l < 32; ++l) dot += (int)q[32 * b + l] * (int)a[b].qs[l];
                    acc[m] += (db[b] * a[b].d) * (float)dot;
                }
            }
        }
    } else if (qt == NcQuantType::IQ4_NL) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 18u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            int8_t q[32];
            for (int j = 0; j < 16; ++j) {
                q[j]      = iq::kvalues_iq4nl[qs[j] & 15u];
                q[j + 16] = iq::kvalues_iq4nl[qs[j] >> 4];
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int l = 0; l < 32; ++l) dot += (int)q[l] * (int)a.qs[l];
                acc[m] += (d * a.d) * (float)dot;
            }
        }
    } else if (qt == NcQuantType::IQ4_XS) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 136u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint16_t sh = nc_dq::rd_u16(p + 2);
            const uint8_t* sl = p + 4;
            const uint8_t* qs = p + 8;
            int8_t q[256];
            float dl[8];
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
                dl[ib] = d * (float)(ls - 32);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t qv = qs[16 * ib + j];
                    q[32 * ib + j]      = iq::kvalues_iq4nl[qv & 15u];
                    q[32 * ib + 16 + j] = iq::kvalues_iq4nl[qv >> 4];
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int dot = 0;
                    for (int l = 0; l < 32; ++l) dot += (int)q[32 * b + l] * (int)a[b].qs[l];
                    acc[m] += (dl[b] * a[b].d) * (float)dot;
                }
            }
        }
    } else if (qt == NcQuantType::IQ1_S) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 50u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            const uint8_t* qh = p + 34;
            int8_t q[256];
            float dl[8], delta[8];
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t qhv = nc_dq::rd_u16(qh + ib * 2);
                dl[ib] = d * (float)(2 * ((qhv >> 12) & 7u) + 1);
                delta[ib] = (qhv & 0x8000u) ? -0.125f : 0.125f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t gidx = (uint32_t)qs[4 * ib + l] | (((uint32_t)(qhv >> (3 * l)) & 7u) << 8);
                    const uint64_t grid = iq::iq1s_grid[gidx];
                    for (int j = 0; j < 8; ++j) {
                        q[ib * 32 + l * 8 + j] = (int8_t)((grid >> (8 * j)) & 0xFFu);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int dot = 0;
                    for (int l = 0; l < 32; ++l) dot += (int)q[32 * b + l] * (int)a[b].qs[l];
                    acc[m] += dl[b] * (a[b].d * (float)dot + delta[b] * a[b].s);
                }
            }
        }
    } else if (qt == NcQuantType::IQ1_M) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 56u;
            const uint8_t* qs = p;
            const uint8_t* qh = p + 32;
            const uint16_t sc[4] = { nc_dq::rd_u16(p + 48), nc_dq::rd_u16(p + 50), nc_dq::rd_u16(p + 52), nc_dq::rd_u16(p + 54) };
            const uint16_t scale_u16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                                  ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
            const float d = nc_dq::fp16_to_f32(scale_u16);
            int8_t q[256];
            float dl[16], delta[32];
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t sc_ib = (uint16_t)(sc[ib >> 1] >> (6 * (ib & 1)));
                dl[2 * ib]     = d * (float)(2 * (sc_ib & 7u) + 1);
                dl[2 * ib + 1] = d * (float)(2 * ((sc_ib >> 3) & 7u) + 1);
                const uint8_t qh0 = qh[2 * ib], qh1 = qh[2 * ib + 1];
                const uint32_t idx[4] = {
                    (uint32_t)qs[4 * ib + 0] | (((uint32_t)qh0 << 8) & 0x700u),
                    (uint32_t)qs[4 * ib + 1] | (((uint32_t)qh0 << 4) & 0x700u),
                    (uint32_t)qs[4 * ib + 2] | (((uint32_t)qh1 << 8) & 0x700u),
                    (uint32_t)qs[4 * ib + 3] | (((uint32_t)qh1 << 4) & 0x700u)
                };
                delta[4 * ib + 0] = (qh0 & 0x08u) ? -0.125f : 0.125f;
                delta[4 * ib + 1] = (qh0 & 0x80u) ? -0.125f : 0.125f;
                delta[4 * ib + 2] = (qh1 & 0x08u) ? -0.125f : 0.125f;
                delta[4 * ib + 3] = (qh1 & 0x80u) ? -0.125f : 0.125f;
                for (int l = 0; l < 4; ++l) {
                    const uint64_t grid = iq::iq1s_grid[idx[l]];
                    for (int j = 0; j < 8; ++j) q[ib * 32 + l * 8 + j] = (int8_t)((grid >> (8 * j)) & 0xFFu);
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    for (int hf = 0; hf < 2; ++hf) {
                        int d0 = 0, d1 = 0, sa0 = 0, sa1 = 0;
                        const int off0 = 32 * b + hf * 16;
                        for (int j = 0; j < 8; ++j) {
                            d0 += (int)q[off0 + j]     * (int)a[b].qs[hf * 16 + j];
                            d1 += (int)q[off0 + 8 + j] * (int)a[b].qs[hf * 16 + 8 + j];
                            sa0 += (int)a[b].qs[hf * 16 + j];
                            sa1 += (int)a[b].qs[hf * 16 + 8 + j];
                        }
                        const float dlt = dl[2 * b + hf] * a[b].d;
                        acc[m] += dlt * ((float)(d0 + d1) + delta[4 * b + 2 * hf] * (float)sa0 + delta[4 * b + 2 * hf + 1] * (float)sa1);
                    }
                }
            }
        }
    } else if (qt == NcQuantType::Q4_0) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 18u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int j = 0; j < 16; ++j) {
                    dot += ((int)(qs[j] & 15u) - 8) * (int)a.qs[j] + ((int)(qs[j] >> 4) - 8) * (int)a.qs[j + 16];
                }
                acc[m] += (d * a.d) * (float)dot;
            }
        }
    } else if (qt == NcQuantType::Q4_1) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 20u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const float mn = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 2));
            const uint8_t* qs = p + 4;
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int j = 0; j < 16; ++j) {
                    dot += (int)(qs[j] & 15u) * (int)a.qs[j] + (int)(qs[j] >> 4) * (int)a.qs[j + 16];
                }
                acc[m] += (d * a.d) * (float)dot + mn * a.s;
            }
        }
    } else if (qt == NcQuantType::Q5_0) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 22u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint32_t qh = nc_dq::rd_u32(p + 2);
            const uint8_t* qs = p + 6;
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int j = 0; j < 16; ++j) {
                    const int x0 = (int)((qs[j] & 15u) | (((qh >> j) << 4) & 0x10u)) - 16;
                    const int x1 = (int)((qs[j] >> 4)  | ((qh >> (j + 12)) & 0x10u)) - 16;
                    dot += x0 * (int)a.qs[j] + x1 * (int)a.qs[j + 16];
                }
                acc[m] += (d * a.d) * (float)dot;
            }
        }
    } else if (qt == NcQuantType::Q5_1) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 24u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const float mn = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 2));
            const uint32_t qh = nc_dq::rd_u32(p + 4);
            const uint8_t* qs = p + 8;
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int j = 0; j < 16; ++j) {
                    const int x0 = (int)((qs[j] & 15u) | (((qh >> j) << 4) & 0x10u));
                    const int x1 = (int)((qs[j] >> 4)  | ((qh >> (j + 12)) & 0x10u));
                    dot += x0 * (int)a.qs[j] + x1 * (int)a.qs[j + 16];
                }
                acc[m] += (d * a.d) * (float)dot + mn * a.s;
            }
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
}

}  // namespace

static inline bool mxfp4_cpu_q8_enabled(bool use_avx2) noexcept {
    if (!use_avx2) return false;
    static const int env = [] {
        const char* v = std::getenv("STRATA_NC_CPU_Q8");
        return v ? std::atoi(v) : 1;
    }();
    return env != 0;
}

void nc_quant_f32_to_q8_1_cpu(const float* x, NcCpuActQ8_1* out, int K) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (nc_cpu_has_avx2()) {
        nc_quant_f32_to_q8_1_avx2_impl(x, out, K);
        return;
    }
#endif
    quant_f32_to_q8_1_scalar(x, out, K);
}

void nc_kquant_row_multi_tok_cpu(NcQuantType qt, const uint8_t* row,
                                 const NcCpuActQ8_1* const* act_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (nc_cpu_has_avx2()) {
        switch (qt) {
            case NcQuantType::Q4_K: nc_q4k_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q6_K: nc_q6k_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q5_K: nc_q5k_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q3_K: nc_q3k_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q8_0: nc_q8_0_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            default: break;
        }
    }
#endif
    kquant_row_multi_tok_scalar(qt, row, act_ptrs, cnt, K, out_m);
}

float nc_kquant_dot_q8_1_cpu(NcQuantType qt, const uint8_t* row, const NcCpuActQ8_1* act, int K) noexcept {
    const NcCpuActQ8_1* ptrs[1] = { act };
    float out = 0.0f;
    nc_kquant_row_multi_tok_cpu(qt, row, ptrs, 1, K, &out);
    return out;
}

CpuMxfp4Pool::CpuMxfp4Pool(int num_threads) {
    use_avx2_ = nc_cpu_has_avx2();
    if (num_threads <= 0) {
        int hc = static_cast<int>(std::thread::hardware_concurrency());
        num_threads_ = std::max(1, hc > 4 ? hc - 2 : hc);
    } else {
        num_threads_ = std::max(1, num_threads);
    }
    {
        const char* ns = std::getenv("STRATA_NC_NUMA_SHARD");
        const char* nr = std::getenv("STRATA_NC_NUMA_REPLICA");
        const char* st = std::getenv("STRATA_NC_NUMA_STEAL");
        numa_steal_ = st ? (std::atoi(st) != 0) : true;
        const char* n2 = std::getenv("STRATA_NC_NUMA_2LVL");
        numa_2lvl_ = n2 ? (std::atoi(n2) != 0) : false;
        const bool want_pin = (ns && std::atoi(ns) != 0) || (nr && std::atoi(nr) != 0);
        if (want_pin && num_threads_ >= 4) {
            auto c0 = nc_read_node_cpus_phys_first(0);
            auto c1 = nc_read_node_cpus_phys_first(1);
            if (!c0.empty() && !c1.empty()) {
                numa_shard_ = true;
                thread_node_.assign(static_cast<size_t>(num_threads_), 1);
                thread_cpu_.assign(static_cast<size_t>(num_threads_), -1);
                const char* np_env = std::getenv("STRATA_NC_NUMA_NODE1_PCT");
                int n1_pct = np_env ? std::atoi(np_env) : 50;
                if (n1_pct < 10) n1_pct = 10;
                if (n1_pct > 90) n1_pct = 90;
                const int n1_thr = std::max(1, std::min(num_threads_ - 1, (num_threads_ * n1_pct + 50) / 100));
                int i0 = 0, i1 = 0;
                for (int t = 0; t < num_threads_; ++t) {
                    if (t < n1_thr) {
                        thread_node_[static_cast<size_t>(t)] = 1;
                        thread_cpu_[static_cast<size_t>(t)] = c1[static_cast<size_t>(i1++ % (int)c1.size())];
                    } else {
                        thread_node_[static_cast<size_t>(t)] = 0;
                        thread_cpu_[static_cast<size_t>(t)] = c0[static_cast<size_t>(i0++ % (int)c0.size())];
                    }
                }
                std::fprintf(stderr, "[nc_cpu] NUMA %s ON: %d thr on Node 1, %d thr on Node 0 (n1_pct=%d, steal=%d)\n",
                             (nr && std::atoi(nr) != 0) ? "replica" : "shard",
                             n1_thr, num_threads_ - n1_thr, n1_pct, numa_steal_ ? 1 : 0);
            }
        }
    }
    {
        if (const char* v = std::getenv("STRATA_NC_POOL_SPIN_US")) {
            int s = std::atoi(v);
            pool_spin_us_ = (s < 0) ? 0 : (s > 100000 ? 100000 : s);
        }
        if (const char* v = std::getenv("STRATA_NC_POOL_YIELD_US")) {
            int y = std::atoi(v);
            pool_yield_us_ = (y < 0) ? 0 : (y > 100000 ? 100000 : y);
        }
        if (const char* v = std::getenv("STRATA_NC_CPU_FAST_AVX2")) {
            fast_avx2_ = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("STRATA_NC_CPU_Q16")) {
            cpu_q16_ = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("STRATA_NC_Q16_MADDUBS")) {
            q16_maddubs_ = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("STRATA_NC_SINGLE_BARRIER_REDUCE")) {
            single_barrier_reduce_ = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("STRATA_NC_W1_PREFETCH")) {
            int pm = std::atoi(v);
            w1_prefetch_mode_ = (pm < 0) ? 0 : (pm > 3 ? 3 : pm);
        }
        if (const char* v = std::getenv("STRATA_NC_L3_SPIN_PREF")) {
            l3_spin_pref_ = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("STRATA_NC_FAST_TANH")) {
            fast_tanh_ = (std::atoi(v) != 0);
            g_nc_fast_tanh = fast_tanh_;
        }
        if (const char* v = std::getenv("STRATA_NC_P5_LPT")) {
            p5_lpt_ = (std::atoi(v) != 0);
        }
        sock_done_p5_[0].v.store(0, std::memory_order_relaxed);
        sock_done_p5_[1].v.store(0, std::memory_order_relaxed);
        if (fast_tanh_) {
            std::fprintf(stderr, "[nc_cpu] FAST_TANH ON (Pade [7/6])\n");
        }
        if (const char* v = std::getenv("STRATA_NC_W1_CASCADE")) {
            w1_cascade_ = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("STRATA_NC_W1_CASCADE_Z")) {
            float zf = static_cast<float>(std::atof(v));
            if (zf >= 0.0f && zf <= 10.0f) w1_cascade_z_ = zf;
        }
        if (const char* v = std::getenv("STRATA_NC_W1_CASCADE_STATS")) {
            w1_cascade_stats_ = (std::atoi(v) != 0);
        }
        if (w1_cascade_) {
            std::fprintf(stderr, "[nc_cpu] W1_CASCADE ON: z=%.2f stats=%d\n", w1_cascade_z_, w1_cascade_stats_ ? 1 : 0);
        }
        pref_gen_.v.store(0, std::memory_order_relaxed);
        pref_active_[0].v.store(0, std::memory_order_relaxed);
        pref_active_[1].v.store(0, std::memory_order_relaxed);
        node_work_[0].reserve(2048);
        node_work_[1].reserve(2048);
        node_groups_[0].reserve(64);
        node_groups_[1].reserve(64);
    }
#ifndef _WIN32
    if (!numa_shard_) {
        const char* pl = std::getenv("STRATA_NC_PIN_LOCAL");
        if (pl && std::atoi(pl) != 0) {
            cpu_set_t avail;
            CPU_ZERO(&avail);
            if (sched_getaffinity(0, sizeof(avail), &avail) == 0) {
                std::vector<int> phys, ht;
                for (int c = 0; c < CPU_SETSIZE; ++c) {
                    if (!CPU_ISSET(c, &avail)) continue;
                    std::ifstream sf("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
                    int first = c;
                    if (sf) sf >> first;
                    if (first == c) phys.push_back(c);
                    else ht.push_back(c);
                }
                phys.insert(phys.end(), ht.begin(), ht.end());
                if ((int)phys.size() >= num_threads_) {
                    thread_cpu_.assign(phys.begin(), phys.begin() + num_threads_);
                    std::fprintf(stderr, "[nc_cpu] PIN_LOCAL ON: %d thr pinned to distinct physical-first cores in cpuset\n", num_threads_);
                }
            }
        }
    }
#endif
    worker_node_ord_.assign(static_cast<size_t>(num_threads_), 0);
    worker_node_cnt_[0] = 0;
    worker_node_cnt_[1] = 0;
    sock_thr_total_[0] = 0;
    sock_thr_total_[1] = 0;
    for (int t = 0; t < num_threads_; ++t) {
        const int nd = (numa_shard_ && t < (int)thread_node_.size()) ? thread_node_[static_cast<size_t>(t)] : 0;
        sock_thr_total_[(nd == 0) ? 0 : 1]++;
        if (t >= 1) worker_node_ord_[static_cast<size_t>(t)] = worker_node_cnt_[nd]++;
    }
    if (l3_spin_pref_) {
        std::fprintf(stderr, "[nc_cpu] L3_SPIN_PREF ON: %d Node0 + %d Node1 worker threads\n",
                     worker_node_cnt_[0], worker_node_cnt_[1]);
    }
    workers_.reserve(static_cast<size_t>(num_threads_ - 1));
    for (int t = 1; t < num_threads_; ++t) {
        workers_.emplace_back([this, t]() {
            if (t < (int)thread_cpu_.size()) nc_pin_this_thread_to_cpu(thread_cpu_[static_cast<size_t>(t)]);
            worker_loop(t);
        });
    }
    async_thread_ = std::thread([this]() {
        if (!thread_cpu_.empty()) nc_pin_this_thread_to_cpu(thread_cpu_[0]);
        async_loop();
    });
}

void CpuMxfp4Pool::submit_l3_prefetch(const uint8_t* const* w1_n0, const uint8_t* const* w1_n1,
                                      int n_exps, size_t w1_bytes) noexcept {
    if (!l3_spin_pref_ || n_exps <= 0 || w1_bytes == 0) return;
    if (n_exps > kMaxL3Pref) n_exps = kMaxL3Pref;
    const uint64_t cur = pref_gen_.v.load(std::memory_order_relaxed);
    const uint64_t next = (cur == 0) ? 1 : (cur + 1);
    const int slot = static_cast<int>(next & 1ULL);
    if (pref_active_[slot].v.load(std::memory_order_acquire) != 0) return;
    PrefBatch& b = pref_buf_[slot];
    for (int i = 0; i < n_exps; ++i) {
        b.n0[i] = w1_n0 ? w1_n0[i] : nullptr;
        b.n1[i] = w1_n1 ? w1_n1[i] : nullptr;
    }
    b.count = n_exps;
    b.bytes = w1_bytes;
    pref_gen_.v.store(next, std::memory_order_release);
}

void CpuMxfp4Pool::clear_l3_prefetch() noexcept {
    if (!l3_spin_pref_) return;
    pref_gen_.v.store(0, std::memory_order_seq_cst);
    while (pref_active_[0].v.load(std::memory_order_acquire) != 0 ||
           pref_active_[1].v.load(std::memory_order_acquire) != 0) {
        cpu_relax();
    }
}

CpuMxfp4Pool::~CpuMxfp4Pool() {
    if (w1_cascade_stats_) {
        const uint64_t tot = cas_rows_total_.load(std::memory_order_relaxed);
        const uint64_t fet = cas_rows_fetched_.load(std::memory_order_relaxed);
        if (tot > 0) {
            const double fp = 100.0 * (double)fet / (double)tot;
            const double avg_b = 216.0 + ((double)fet / (double)tot) * 192.0;
            std::fprintf(stderr, "[nc_cpu] W1_CASCADE summary: z=%.2f rows=%llu fetched=%llu (%.2f%%) avg=%.1f/408B (%.2fx)\n",
                         w1_cascade_z_, (unsigned long long)tot, (unsigned long long)fet, fp, avg_b, 408.0 / avg_b);
        }
    }
    clear_l3_prefetch();
    wait_groups_async();
    stop_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(worker_mu_);
        epoch_.fetch_add(1, std::memory_order_release);
    }
    worker_cv_.notify_all();
    {
        std::lock_guard<std::mutex> lk(async_mu_);
        async_epoch_.fetch_add(1, std::memory_order_release);
    }
    async_cv_.notify_all();
    if (async_thread_.joinable()) async_thread_.join();
    for (auto& w : workers_) if (w.joinable()) w.join();
}

void CpuMxfp4Pool::async_loop() {
    uint64_t seen = 0;
    while (true) {
        uint64_t cur = async_epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            bool woke = false;
            if (pool_spin_us_ > 0) {
                const auto spin_start = std::chrono::steady_clock::now();
                for (int s = 0; ; ++s) {
                    cur = async_epoch_.load(std::memory_order_acquire);
                    if (cur != seen) { woke = true; break; }
                    if (stop_.load(std::memory_order_acquire)) break;
                    cpu_relax();
                    if ((s & 255) == 255 &&
                        std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - spin_start).count() >= pool_spin_us_) {
                        break;
                    }
                }
            } else {
                for (int spin = 0; spin < 2000; ++spin) {
                    cur = async_epoch_.load(std::memory_order_acquire);
                    if (cur != seen) { woke = true; break; }
                    cpu_relax();
                }
            }
            if (!woke && pool_yield_us_ > 0 && !stop_.load(std::memory_order_acquire)) {
                const auto yield_start = std::chrono::steady_clock::now();
                for (int y = 0; ; ++y) {
                    std::this_thread::yield();
                    cur = async_epoch_.load(std::memory_order_acquire);
                    if (cur != seen) { woke = true; break; }
                    if (stop_.load(std::memory_order_acquire)) break;
                    if ((y & 63) == 63 &&
                        std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - yield_start).count() >= pool_yield_us_) {
                        break;
                    }
                }
            }
            if (!woke) {
                if (stop_.load(std::memory_order_acquire)) break;
                std::unique_lock<std::mutex> lk(async_mu_);
                async_sleeping_.fetch_add(1, std::memory_order_seq_cst);
                async_cv_.wait(lk, [&]() {
                    return async_epoch_.load(std::memory_order_seq_cst) != seen ||
                           stop_.load(std::memory_order_seq_cst);
                });
                async_sleeping_.fetch_sub(1, std::memory_order_relaxed);
                cur = async_epoch_.load(std::memory_order_acquire);
                if (cur == seen && stop_.load(std::memory_order_acquire)) break;
            }
        }
        seen = cur;
        if (stop_.load(std::memory_order_acquire)) break;
        if (async_mode_ == 1) {
            run_sparse_w2_only(async_w2_jobs_, async_n_w2_jobs_, async_out_,
                               async_n_tokens_, async_latent_dim_, async_inter_dim_,
                               async_w2_accum_);
        } else {
            run_groups(async_groups_, async_n_groups_, async_latent_all_, async_out_,
                       async_n_tokens_, async_latent_dim_, async_inter_dim_, async_clamp_, async_out_zeroed_);
        }
        async_done_.store(true, std::memory_order_release);
    }
}

void CpuMxfp4Pool::start_groups_async(const CpuExpertGroup* groups, int n_groups,
                                      const float* latent_in_all, float* out_accum, int n_tokens,
                                      int latent_dim, int inter_dim, float clamp_scale, bool out_already_zeroed) {
    if (n_groups <= 0) {
        async_done_.store(true, std::memory_order_release);
        return;
    }
    async_mode_ = 0;
    async_groups_ = groups;
    async_n_groups_ = n_groups;
    async_latent_all_ = latent_in_all;
    async_out_ = out_accum;
    async_n_tokens_ = n_tokens;
    async_latent_dim_ = latent_dim;
    async_inter_dim_ = inter_dim;
    async_clamp_ = clamp_scale;
    async_out_zeroed_ = out_already_zeroed;
    async_done_.store(false, std::memory_order_release);
    async_epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (async_sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(async_mu_);
        async_cv_.notify_one();
    }
}

void CpuMxfp4Pool::start_sparse_w2_only_async(const CpuSparseW2Job* jobs, int n_jobs,
                                              float* out_accum, int n_tokens,
                                              int latent_dim, int inter_dim,
                                              bool accumulate) {
    if (n_jobs <= 0 || n_tokens <= 0) {
        if (!accumulate && n_tokens > 0 && latent_dim > 0) {
            std::memset(out_accum, 0, static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim) * sizeof(float));
        }
        async_done_.store(true, std::memory_order_release);
        return;
    }
    async_mode_ = 1;
    async_w2_jobs_ = jobs;
    async_n_w2_jobs_ = n_jobs;
    async_out_ = out_accum;
    async_n_tokens_ = n_tokens;
    async_latent_dim_ = latent_dim;
    async_inter_dim_ = inter_dim;
    async_w2_accum_ = accumulate;
    async_done_.store(false, std::memory_order_release);
    async_epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (async_sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(async_mu_);
        async_cv_.notify_one();
    }
}

void CpuMxfp4Pool::wait_groups_async() {
    while (!async_done_.load(std::memory_order_acquire)) {
        for (int spin = 0; spin < 1000; ++spin) {
            if (async_done_.load(std::memory_order_acquire)) return;
            cpu_relax();
        }
        std::this_thread::yield();
    }
}

void CpuMxfp4Pool::worker_loop(int tid) {
    uint64_t seen = 0;
    uint64_t pref_seen = 0;
    const int my_nd_pref = (numa_shard_ && tid < (int)thread_node_.size()) ? thread_node_[static_cast<size_t>(tid)] : 0;
    const int my_ord_pref = (tid < (int)worker_node_ord_.size()) ? worker_node_ord_[static_cast<size_t>(tid)] : 0;
    const int my_cnt_pref = (worker_node_cnt_[my_nd_pref] > 0) ? worker_node_cnt_[my_nd_pref] : 1;
    while (true) {
        uint64_t cur = epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            bool woke = false;
            auto run_l3_pref_if_new = [&]() {
                if (!l3_spin_pref_) return;
                const uint64_t pg = pref_gen_.v.load(std::memory_order_acquire);
                if (pg == 0 || pg == pref_seen) return;
                const int slot = static_cast<int>(pg & 1ULL);
                pref_active_[slot].v.fetch_add(1, std::memory_order_acq_rel);
                if (pref_gen_.v.load(std::memory_order_acquire) == pg) {
                    const PrefBatch& b = pref_buf_[slot];
                    const int cnt = b.count;
                    const size_t bytes = b.bytes;
                    // Partition bytes across workers on this NUMA node in 64-byte lines.
                    const size_t lines = (bytes + 63) >> 6;
                    const size_t l0 = (lines * static_cast<size_t>(my_ord_pref)) / static_cast<size_t>(my_cnt_pref);
                    const size_t l1 = (lines * static_cast<size_t>(my_ord_pref + 1)) / static_cast<size_t>(my_cnt_pref);
                    const size_t off0 = l0 << 6;
                    const size_t off1 = std::min(bytes, l1 << 6);
                    bool aborted = false;
                    for (int i = 0; i < cnt && !aborted; ++i) {
                        const uint8_t* ptr = (my_nd_pref == 1) ? (b.n1[i] ? b.n1[i] : nullptr)
                                                               : (b.n0[i] ? b.n0[i] : (numa_shard_ ? nullptr : b.n1[i]));
                        if (!ptr) continue;
                        for (size_t off = off0; off < off1; off += 256) {
                            cur = epoch_.load(std::memory_order_acquire);
                            if (cur != seen) { woke = true; aborted = true; break; }
                            if (stop_.load(std::memory_order_acquire) ||
                                pref_gen_.v.load(std::memory_order_acquire) != pg) {
                                aborted = true;
                                break;
                            }
#if defined(__x86_64__) || defined(_M_X64)
                            _mm_prefetch(reinterpret_cast<const char*>(ptr + off), _MM_HINT_T2);
                            if (off + 64 < off1)  _mm_prefetch(reinterpret_cast<const char*>(ptr + off + 64), _MM_HINT_T2);
                            if (off + 128 < off1) _mm_prefetch(reinterpret_cast<const char*>(ptr + off + 128), _MM_HINT_T2);
                            if (off + 192 < off1) _mm_prefetch(reinterpret_cast<const char*>(ptr + off + 192), _MM_HINT_T2);
#endif
                        }
                    }
                    if (!aborted) pref_seen = pg;
                }
                pref_active_[slot].v.fetch_sub(1, std::memory_order_release);
            };
            run_l3_pref_if_new();
            if (!woke && pool_spin_us_ > 0) {
                const auto spin_start = std::chrono::steady_clock::now();
                for (int s = 0; ; ++s) {
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen) { woke = true; break; }
                    if (stop_.load(std::memory_order_acquire)) break;
                    cpu_relax();
                    if ((s & 63) == 63) {
                        if (l3_spin_pref_) {
                            run_l3_pref_if_new();
                            if (woke) break;
                        }
                        if ((s & 255) == 255 &&
                            std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - spin_start).count() >= pool_spin_us_) {
                            break;
                        }
                    }
                }
            } else if (!woke) {
                for (int spin = 0; spin < 2000; ++spin) {
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen) { woke = true; break; }
                    cpu_relax();
                }
            }
            if (!woke && pool_yield_us_ > 0 && !stop_.load(std::memory_order_acquire)) {
                const auto yield_start = std::chrono::steady_clock::now();
                for (int y = 0; ; ++y) {
                    std::this_thread::yield();
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen) { woke = true; break; }
                    if (stop_.load(std::memory_order_acquire)) break;
                    if ((y & 63) == 63 &&
                        std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - yield_start).count() >= pool_yield_us_) {
                        break;
                    }
                }
            }
            if (!woke) {
                if (stop_.load(std::memory_order_acquire)) break;
                std::unique_lock<std::mutex> lk(worker_mu_);
                sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                worker_cv_.wait(lk, [&]() {
                    return epoch_.load(std::memory_order_seq_cst) != seen ||
                           stop_.load(std::memory_order_seq_cst);
                });
                sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
                cur = epoch_.load(std::memory_order_acquire);
                if (cur == seen && stop_.load(std::memory_order_acquire)) break;
            }
        }
        seen = cur;
        if (stop_.load(std::memory_order_acquire)) break;
        run_single_range(tid);
        done_count_.fetch_add(1, std::memory_order_release);
    }
}

void CpuMxfp4Pool::run_single_range(int tid) {
    const int p = phase_.load(std::memory_order_relaxed);
    const int n_groups = cur_n_groups_;
    const int H = cur_latent_dim_;
    const int I = cur_inter_dim_;
    const size_t w1_pstride = static_cast<size_t>(H >> 1);
    const size_t w1_sstride = static_cast<size_t>(H >> 5);
    const size_t w2_pstride = static_cast<size_t>(I >> 1);
    const size_t w2_sstride = static_cast<size_t>(I >> 5);
    const size_t q8_per_H = static_cast<size_t>(H >> 6);
    const size_t q8_per_I = static_cast<size_t>(I >> 6);

    if (p == 7) {
        const int n_jobs = cur_n_w2_jobs_;
        const int my_out_elems = cur_n_tokens_ * H;
        float* my_out = tls_out_.data() + static_cast<size_t>(tid) * static_cast<size_t>(my_out_elems);
        bool my_zeroed = false;
        const int my_nd7 = (numa_shard_ && tid < (int)thread_node_.size()) ? thread_node_[static_cast<size_t>(tid)] : 0;
        const size_t col_p_stride = static_cast<size_t>(H >> 1);
#if defined(NC_HAVE_AVX2_TU)
        const bool fast7 = use_avx2_ && ((H & 31) == 0) && ((I & 31) == 0);
        thread_local std::vector<float> my_out_de7;
        thread_local std::vector<float> blk_sf_de7;
        thread_local std::vector<uint16_t> s_rows7;
        thread_local std::vector<float> s_hs7;
        if (fast7) {
            if ((int)my_out_de7.size() < my_out_elems) my_out_de7.resize(static_cast<size_t>(my_out_elems));
            if ((int)blk_sf_de7.size() < H) blk_sf_de7.resize(static_cast<size_t>(H));
            if (s_rows7.size() < 4096) s_rows7.resize(4096);
            if (s_hs7.size() < 4096) s_hs7.resize(4096);
        }
#else
        const bool fast7 = false;
#endif
        const bool has_w2_ns = numa_shard_ && n_jobs > 0 && cur_w2_jobs_[0].numa_node >= 0 && cur_w2_jobs_[0].alt_node < 0;
        auto exec_item = [&](const NumaWorkItem& it) {
            const CpuSparseW2Job& j = cur_w2_jobs_[it.g_i];
            if (!j.nz_count || !j.nz_rows || !j.nz_hs) return;
            const int32_t raw_cnt = *j.nz_count;
            if (raw_cnt <= 0) return;
            const int cnt = std::min(static_cast<int>(raw_cnt), std::min(static_cast<int>(j.max_nz), 4096));
            const int tok = j.token_idx;
            if (tok < 0 || tok >= cur_n_tokens_) return;
            const bool use_alt = (numa_shard_ && j.alt_node >= 0 && j.w2_col_packed_alt && j.w2_col_scale_alt && my_nd7 == j.alt_node);
            const uint8_t* w2_cp = use_alt ? j.w2_col_packed_alt : j.w2_col_packed;
            const uint8_t* w2_cs = use_alt ? j.w2_col_scale_alt  : j.w2_col_scale;
            if (!w2_cp || !w2_cs) return;
            const int b0 = it.b_start;
            const int b1 = it.b_end;
            const int nb = b1 - b0;
            if (nb <= 0 || nb > 32) return;

#if defined(NC_HAVE_AVX2_TU)
            if (fast7) {
                uint16_t b_cnt[32] = {};
                uint32_t occ = 0u;
                for (int i = 0; i < cnt; ++i) {
                    const int r = static_cast<int>(j.nz_rows[i]);
                    if (r >= I) continue;
                    const int b = r >> 5;
                    if (b < b0 || b >= b1) continue;
                    const float h = j.nz_hs[i];
                    if (!(h > 0.0f)) continue;
                    const int bi = b - b0;
                    ++b_cnt[bi];
                    occ |= (1u << bi);
                }
                if (occ == 0u) return;
                if (!my_zeroed) {
                    std::memset(my_out_de7.data(), 0, static_cast<size_t>(my_out_elems) * sizeof(float));
                    my_zeroed = true;
                    tls_used_[static_cast<size_t>(tid)] = 1;
                }
                uint16_t b_off[33];
                uint16_t b_cur[32];
                b_off[0] = 0;
                for (int bi = 0; bi < nb; ++bi) {
                    b_cur[bi] = b_off[bi];
                    b_off[bi + 1] = static_cast<uint16_t>(b_off[bi] + b_cnt[bi]);
                }
                for (int i = 0; i < cnt; ++i) {
                    const int r = static_cast<int>(j.nz_rows[i]);
                    if (r >= I) continue;
                    const int b = r >> 5;
                    if (b < b0 || b >= b1) continue;
                    const float h = j.nz_hs[i];
                    if (!(h > 0.0f)) continue;
                    const int bi = b - b0;
                    const int pos = b_cur[bi]++;
                    s_rows7[pos] = static_cast<uint16_t>(r);
                    s_hs7[pos] = h;
                }
                float* dst_de = my_out_de7.data() + static_cast<size_t>(tok) * H;
                const uint8_t* cp_buf[32];
                float h_buf[32];
                uint32_t m = occ;
                while (m != 0u) {
                    const int bi = __builtin_ctz(m);
                    m &= (m - 1u);
                    const int b = b0 + bi;
                    const uint8_t* w2_blk_s = w2_cs + static_cast<size_t>(b) * H;
                    nc_deinterleave_u8_to_f32_block32_avx2_impl(w2_blk_s, blk_sf_de7.data(), H);
                    const int s0 = b_off[bi];
                    const int s1 = b_off[bi + 1];
                    int p = s0;
                    while (p < s1) {
                        const int n_act = std::min(32, s1 - p);
                        for (int k = 0; k < n_act; ++k) {
                            cp_buf[k] = w2_cp + static_cast<size_t>(s_rows7[p + k]) * col_p_stride;
                            h_buf[k] = s_hs7[p + k];
                        }
                        int q = 0;
                        for (; q + 3 < n_act; q += 4) {
                            if (q + 7 < n_act) {
                                __builtin_prefetch(cp_buf[q + 4], 0, 1);
                                __builtin_prefetch(cp_buf[q + 5], 0, 1);
                                __builtin_prefetch(cp_buf[q + 6], 0, 1);
                                __builtin_prefetch(cp_buf[q + 7], 0, 1);
                            }
                            nc_mxfp4_col_axpy_b4_deint_sf_avx2_impl(cp_buf + q, blk_sf_de7.data(), h_buf + q, dst_de, H);
                        }
                        if (q + 1 < n_act) {
                            nc_mxfp4_col_axpy_b2_deint_sf_avx2_impl(cp_buf[q], cp_buf[q + 1], blk_sf_de7.data(), h_buf[q], h_buf[q + 1], dst_de, H);
                            q += 2;
                        }
                        if (q < n_act) {
                            nc_mxfp4_col_axpy_deint_sf_avx2_impl(cp_buf[q], blk_sf_de7.data(), h_buf[q], dst_de, H);
                        }
                        p += n_act;
                    }
                }
                return;
            }
#endif
            static const float kE2M1[16] = {
                0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
            };
            float* dst = my_out + static_cast<size_t>(tok) * H;
            for (int i = 0; i < cnt; ++i) {
                const int r = static_cast<int>(j.nz_rows[i]);
                if (r >= I) continue;
                const int b = r >> 5;
                if (b < b0 || b >= b1) continue;
                const float h = j.nz_hs[i];
                if (!(h > 0.0f)) continue;
                if (!my_zeroed) {
                    std::memset(my_out, 0, static_cast<size_t>(my_out_elems) * sizeof(float));
                    my_zeroed = true;
                    tls_used_[static_cast<size_t>(tid)] = 1;
                }
                const uint8_t* col = w2_cp + static_cast<size_t>(r) * col_p_stride;
                const uint8_t* bs = w2_cs + static_cast<size_t>(b) * H;
                for (int d = 0; d < H; d += 2) {
                    const uint8_t byte = col[d >> 1];
                    const float s0 = std::ldexp(1.0f, static_cast<int>(bs[d]) - 127);
                    const float s1 = std::ldexp(1.0f, static_cast<int>(bs[d + 1]) - 127);
                    dst[d]     += h * (kE2M1[byte & 0x0F] * s0);
                    dst[d + 1] += h * (kE2M1[byte >> 4]   * s1);
                }
            }
        };
        if (has_w2_ns) {
            for (int pass = 0; pass < (numa_steal_ ? 2 : 1); ++pass) {
                const int nd = (pass == 0) ? my_nd7 : (1 - my_nd7);
                const auto& wv = node_work_[nd];
                const int nw = static_cast<int>(wv.size());
                while (true) {
                    const int idx = next_work_n_[nd].v.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= nw) break;
                    exec_item(wv[static_cast<size_t>(idx)]);
                }
            }
        } else {
            const auto& wv = node_work_[0];
            const int nw = static_cast<int>(wv.size());
            while (true) {
                const int idx = next_work_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= nw) break;
                exec_item(wv[static_cast<size_t>(idx)]);
            }
        }
#if defined(NC_HAVE_AVX2_TU)
        if (fast7 && my_zeroed) {
            for (int t = 0; t < cur_n_tokens_; ++t) {
                nc_interleave_store_f32_avx2_impl(
                    my_out_de7.data() + static_cast<size_t>(t) * H,
                    my_out + static_cast<size_t>(t) * H, H);
            }
        }
#endif
        return;
    }
    if (p == 0) {
        constexpr int TILE = 64;
        const int tiles_per_grp = (I + TILE - 1) / TILE;
        const int total_work = n_groups * tiles_per_grp;
        std::vector<strata::quant::sk::BlockQ8_1_G64> qx_grp;
        std::vector<float> sk_tile_out;
        while (true) {
            int w = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (w >= total_work) break;
            int g_i = w / tiles_per_grp;
            int r0  = (w % tiles_per_grp) * TILE;
            int r1  = std::min(r0 + TILE, I);
            const auto& grp = cur_groups_[g_i];
            const int cnt = grp.count;
            const int ioff = grp_inter_off_[g_i];

            if (grp.fmt == ExpertFmt::MXFP4) {
#if defined(NC_HAVE_AVX2_TU)
                if (mxfp4_cpu_q8_enabled(use_avx2_)) {
                    const size_t kq_per_H = static_cast<size_t>(H >> 5);
                    if (cnt == 1) {
                        const NcCpuActQ8_1* act = kq_x_q8_.data() + static_cast<size_t>(grp.token_idx[0]) * kq_per_H;
                        float* dst = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                        int r = r0;
                        for (; r + 3 < r1; r += 4) {
                            float o4[4];
                            nc_mxfp4_gemv_4rows_q8_avx2_impl(
                                grp.w1_packed + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                                grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                                act, H, o4);
                            dst[r + 0] = clamped_relu2_scalar(o4[0], cur_clamp_);
                            dst[r + 1] = clamped_relu2_scalar(o4[1], cur_clamp_);
                            dst[r + 2] = clamped_relu2_scalar(o4[2], cur_clamp_);
                            dst[r + 3] = clamped_relu2_scalar(o4[3], cur_clamp_);
                        }
                        for (; r < r1; ++r) {
                            float v = 0.0f;
                            nc_mxfp4_row_multi_tok_q8_avx2_impl(
                                grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                                grp.w1_scale  + static_cast<size_t>(r) * w1_sstride,
                                &act, 1, H, &v);
                            dst[r] = clamped_relu2_scalar(v, cur_clamp_);
                        }
                    } else {
                        const NcCpuActQ8_1* act_ptrs[8];
                        for (int m = 0; m < cnt; ++m) {
                            act_ptrs[m] = kq_x_q8_.data() + static_cast<size_t>(grp.token_idx[m]) * kq_per_H;
                        }
                        float om0[8], om1[8];
                        int r = r0;
                        for (; r + 1 < r1; r += 2) {
                            nc_mxfp4_2rows_multi_tok_q8_avx2_impl(
                                grp.w1_packed + static_cast<size_t>(r)     * w1_pstride,
                                grp.w1_scale  + static_cast<size_t>(r)     * w1_sstride,
                                grp.w1_packed + static_cast<size_t>(r + 1) * w1_pstride,
                                grp.w1_scale  + static_cast<size_t>(r + 1) * w1_sstride,
                                act_ptrs, cnt, H, om0, om1);
                            for (int m = 0; m < cnt; ++m) {
                                inter_buf_[static_cast<size_t>(ioff + m) * I + r]     = clamped_relu2_scalar(om0[m], cur_clamp_);
                                inter_buf_[static_cast<size_t>(ioff + m) * I + r + 1] = clamped_relu2_scalar(om1[m], cur_clamp_);
                            }
                        }
                        for (; r < r1; ++r) {
                            nc_mxfp4_row_multi_tok_q8_avx2_impl(
                                grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                                grp.w1_scale  + static_cast<size_t>(r) * w1_sstride,
                                act_ptrs, cnt, H, om0);
                            for (int m = 0; m < cnt; ++m) {
                                inter_buf_[static_cast<size_t>(ioff + m) * I + r] = clamped_relu2_scalar(om0[m], cur_clamp_);
                            }
                        }
                    }
                    continue;
                }
#endif
                if (cnt == 1) {
                    const float* x = cur_latent_all_ + static_cast<size_t>(grp.token_idx[0]) * H;
                    float* dst = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                    int r = r0;
                    for (; r + 3 < r1; r += 4) {
                        float o4[4];
                        mxfp4_gemv_4rows(
                            use_avx2_,
                            grp.w1_packed + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                            grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                            x, H, o4);
                        dst[r + 0] = clamped_relu2_scalar(o4[0], cur_clamp_);
                        dst[r + 1] = clamped_relu2_scalar(o4[1], cur_clamp_);
                        dst[r + 2] = clamped_relu2_scalar(o4[2], cur_clamp_);
                        dst[r + 3] = clamped_relu2_scalar(o4[3], cur_clamp_);
                    }
                    for (; r < r1; ++r) {
                        dst[r] = clamped_relu2_scalar(
                            mxfp4_dot_f32_avx2(grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                                               grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, x, H),
                            cur_clamp_);
                    }
                } else {
                    const float* x_ptrs[8];
                    for (int m = 0; m < cnt; ++m) x_ptrs[m] = cur_latent_all_ + static_cast<size_t>(grp.token_idx[m]) * H;
                    float om[8];
                    for (int r = r0; r < r1; ++r) {
                        mxfp4_row_multi_tok(
                            use_avx2_,
                            grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                            grp.w1_scale  + static_cast<size_t>(r) * w1_sstride,
                            x_ptrs, cnt, H, om);
                        for (int m = 0; m < cnt; ++m) {
                            inter_buf_[static_cast<size_t>(ioff + m) * I + r] = clamped_relu2_scalar(om[m], cur_clamp_);
                        }
                    }
                }
            } else if (grp.fmt == ExpertFmt::KQUANT) {
                const size_t rb = nc_qtype_row_bytes(grp.w1_qtype, H);
                const size_t kq_per_H = static_cast<size_t>(H >> 5);
                const NcCpuActQ8_1* act_ptrs[8];
                for (int m = 0; m < cnt; ++m) {
                    act_ptrs[m] = kq_x_q8_.data() + static_cast<size_t>(grp.token_idx[m]) * kq_per_H;
                }
                float om[8];
                for (int r = r0; r < r1; ++r) {
                    nc_kquant_row_multi_tok_cpu(grp.w1_qtype, grp.w1_packed + static_cast<size_t>(r) * rb, act_ptrs, cnt, H, om);
                    for (int m = 0; m < cnt; ++m) {
                        inter_buf_[static_cast<size_t>(ioff + m) * I + r] = clamped_relu2_scalar(om[m], cur_clamp_);
                    }
                }
            } else {
                // Strata native S4_K / S3_K / S2_K with fwht64 + Q8_1_G64 (uses multi-token gemm_sk_q8_1 for cnt>1!)
                auto code = fmt_to_sk(grp.fmt);
                const size_t row_bytes = static_cast<size_t>(H / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(code);
                const int nrows = r1 - r0;
                if (cnt == 1) {
                    const auto* qx = sk_x_q8_.data() + static_cast<size_t>(grp.token_idx[0]) * q8_per_H;
                    float* dst = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                    for (int r = r0; r < r1; ++r) {
                        float v = strata::quant::sk::dot_sk_q8_1_row(
                            grp.w1_packed + static_cast<size_t>(r) * row_bytes, code, qx, static_cast<size_t>(H));
                        dst[r] = clamped_relu2_scalar(v, cur_clamp_);
                    }
                } else {
                    qx_grp.resize(static_cast<size_t>(cnt) * q8_per_H);
                    for (int m = 0; m < cnt; ++m) {
                        std::memcpy(qx_grp.data() + static_cast<size_t>(m) * q8_per_H,
                                    sk_x_q8_.data() + static_cast<size_t>(grp.token_idx[m]) * q8_per_H,
                                    q8_per_H * sizeof(strata::quant::sk::BlockQ8_1_G64));
                    }
                    sk_tile_out.resize(static_cast<size_t>(cnt) * static_cast<size_t>(nrows));
                    strata::quant::sk::gemm_sk_q8_1(
                        grp.w1_packed + static_cast<size_t>(r0) * row_bytes,
                        code, qx_grp.data(), sk_tile_out.data(),
                        static_cast<size_t>(nrows), static_cast<size_t>(H), static_cast<size_t>(cnt));
                    for (int m = 0; m < cnt; ++m) {
                        float* dst = inter_buf_.data() + static_cast<size_t>(ioff + m) * I + r0;
                        const float* src = sk_tile_out.data() + static_cast<size_t>(m) * nrows;
                        for (int j = 0; j < nrows; ++j) dst[j] = clamped_relu2_scalar(src[j], cur_clamp_);
                    }
                }
            }
        }
    } else if (p == 2) {
        const size_t kq_per_I = static_cast<size_t>(I >> 5);
        while (true) {
            int idx = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= cur_total_group_toks_) break;
            nc_quant_f32_to_q8_1_cpu(
                inter_buf_.data() + static_cast<size_t>(idx) * I,
                kq_inter_q8_.data() + static_cast<size_t>(idx) * kq_per_I, I);
        }
    } else if (p == 3) {
        const size_t out_elems = static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H);
        constexpr size_t RED_TILE = 256;
        const int n_tiles = static_cast<int>((out_elems + RED_TILE - 1) / RED_TILE);
        while (true) {
            int w = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (w >= n_tiles) break;
            const size_t i0 = static_cast<size_t>(w) * RED_TILE;
            const size_t i1 = std::min(i0 + RED_TILE, out_elems);
            for (int t = 0; t < num_threads_; ++t) {
                if (!tls_used_[static_cast<size_t>(t)]) continue;
                const float* src = tls_out_.data() + static_cast<size_t>(t) * out_elems;
                for (size_t i = i0; i < i1; ++i) cur_out_[i] += src[i];
            }
        }
    } else if (p == 4) {
        const size_t kq_per_H = static_cast<size_t>(H >> 5);
        while (true) {
            int t = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (t >= cur_n_tokens_) break;
            nc_quant_f32_to_q8_1_cpu(cur_latent_all_ + static_cast<size_t>(t) * H,
                                     kq_x_q8_.data() + static_cast<size_t>(t) * kq_per_H, H);
        }
#if defined(NC_HAVE_AVX2_TU)
    } else if (p == 8) {
        // Item R12: fused L1d-hot per-token deint -> q16 -> b2 (16-token chunks, bit-exact KL=0).
        const size_t q16_per_H = static_cast<size_t>(H >> 5);
        const size_t nb2_per_H = static_cast<size_t>(H >> 6);
        constexpr int CHUNK_T = 16;
        const int n_chunks = (cur_n_tokens_ + CHUNK_T - 1) / CHUNK_T;
        while (true) {
            const int w = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (w >= n_chunks) break;
            const int t0 = w * CHUNK_T;
            const int t1 = std::min(t0 + CHUNK_T, cur_n_tokens_);
            for (int t = t0; t < t1; ++t) {
                float* xde = x_de_buf_.data() + static_cast<size_t>(t) * H;
                nc_deinterleave_f32_avx2_impl(cur_latent_all_ + static_cast<size_t>(t) * H, xde, H);
                if (prep_do_q16_) {
                    auto* q16 = q16_x_de_.data() + static_cast<size_t>(t) * q16_per_H;
                    nc_quant_f32_deint_to_q16_avx2_impl(xde, q16, H);
                    if (prep_do_b2_) {
                        nc_pack_q16_to_b2_pairs_avx2_impl(
                            q16, q16_b2_x_de_.data() + static_cast<size_t>(t) * nb2_per_H, H);
                    }
                }
            }
        }
    } else if (p == 9) {
        // Item R12: parallel overwrite sock_out_[0..1] -> cur_out_ (8-token chunks, strict zeroing on z0==0&&z1==0).
        const int n_bufs = g_p6_n_sock_bufs;
        const float* s0_base = sock_out_[0].data();
        const float* s1_base = (n_bufs > 1) ? sock_out_[1].data() : nullptr;
        const uint8_t* z0_map = g_p6_tok_zeroed[0].data();
        const uint8_t* z1_map = (n_bufs > 1) ? g_p6_tok_zeroed[1].data() : nullptr;
        const size_t row_bytes = static_cast<size_t>(H) * sizeof(float);
        constexpr int CHUNK_T = 8;
        const int n_chunks = (cur_n_tokens_ + CHUNK_T - 1) / CHUNK_T;
        const bool already_zero = cur_out_already_zeroed_;
        while (true) {
            const int w = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (w >= n_chunks) break;
            const int t0 = w * CHUNK_T;
            const int t1 = std::min(t0 + CHUNK_T, cur_n_tokens_);
            for (int t = t0; t < t1; ++t) {
                const bool z0 = (z0_map[static_cast<size_t>(t)] != 0);
                const bool z1 = (z1_map != nullptr && z1_map[static_cast<size_t>(t)] != 0);
                float* dst = cur_out_ + static_cast<size_t>(t) * static_cast<size_t>(H);
                if (already_zero) {
                    if (z0) nc_reduce_add_f32_avx2_impl(dst, s0_base + static_cast<size_t>(t) * static_cast<size_t>(H), static_cast<size_t>(H));
                    if (z1) nc_reduce_add_f32_avx2_impl(dst, s1_base + static_cast<size_t>(t) * static_cast<size_t>(H), static_cast<size_t>(H));
                } else if (!z0 && !z1) {
                    std::memset(dst, 0, row_bytes);
                } else if (z0 && !z1) {
                    std::memcpy(dst, s0_base + static_cast<size_t>(t) * static_cast<size_t>(H), row_bytes);
                } else if (!z0 && z1) {
                    std::memcpy(dst, s1_base + static_cast<size_t>(t) * static_cast<size_t>(H), row_bytes);
                } else {
                    std::memcpy(dst, s0_base + static_cast<size_t>(t) * static_cast<size_t>(H), row_bytes);
                    nc_reduce_add_f32_avx2_impl(dst, s1_base + static_cast<size_t>(t) * static_cast<size_t>(H), static_cast<size_t>(H));
                }
            }
        }
#endif
    } else if (p == 5) {
#if defined(NC_HAVE_AVX2_TU)
        const int blocks_per_grp = I >> 5;
        static const int BLK_CHUNK = [] {
            const char* v = std::getenv("STRATA_NC_BLK_CHUNK");
            int c = v ? std::atoi(v) : 2;
            return (c < 1) ? 1 : (c > 16 ? 16 : c);
        }();
        const int chunks_per_grp = (blocks_per_grp + BLK_CHUNK - 1) / BLK_CHUNK;
        const int total_work = n_groups * chunks_per_grp;
        float* my_out = tls_out_.data() + static_cast<size_t>(tid) * static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H);
        bool my_zeroed = false;
        const size_t kq_per_H = static_cast<size_t>(H >> 5);
        const size_t col_p_stride = static_cast<size_t>(H >> 1);
        const bool has_rep_p5 = (n_groups > 0 && cur_groups_[0].alt_node >= 0 && cur_groups_[0].w1_packed_alt != nullptr);
        const bool use_2lvl_p5 = has_rep_p5 && numa_shard_ && numa_2lvl_;
        const bool use_ns_p5 = !has_rep_p5 && numa_shard_ && n_groups > 0 && cur_groups_[0].numa_node >= 0;
        const int my_nd = (tid < (int)thread_node_.size()) ? thread_node_[static_cast<size_t>(tid)] : 0;
        const bool use_fast = fast_avx2_ && use_avx2_ && ((H & 31) == 0);
        const bool use_q8_p5_const = mxfp4_cpu_q8_enabled(use_avx2_);
        static const bool w2_pref_on = [] {
            const char* v = std::getenv("STRATA_NC_W2_PREFETCH");
            return v ? (std::atoi(v) != 0) : true;
        }();
        // Thread-local deinterleaved output accumulator when use_fast (eliminates vpunpck across ALL ~450 active W2 cols!)
        thread_local std::vector<float> my_out_de;
        thread_local std::vector<uint8_t> blk_s_de;
        thread_local std::vector<float> blk_sf_de;
        const size_t my_out_elems = static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H);
        if (use_fast) {
            if (my_out_de.size() < my_out_elems) my_out_de.resize(my_out_elems);
            if (blk_s_de.size() < static_cast<size_t>(H)) blk_s_de.resize(static_cast<size_t>(H));
            if (blk_sf_de.size() < static_cast<size_t>(H)) blk_sf_de.resize(static_cast<size_t>(H));
        }
        int cur_nd = my_nd;
        bool stole = false;
        while (true) {
            int g_i = 0, b_start = 0, b_end = 0;
            if (use_2lvl_p5) {
                constexpr uint32_t kDoneG = 0x7FFFFFFFu;
                constexpr uint32_t kInitG = 0x7FFFFFFEu;
                const int nd = (my_nd == 0) ? 0 : 1;
                bool got = false;
                while (!got) {
                    const uint64_t s = sock_cursor_[nd].v.fetch_add(1, std::memory_order_relaxed);
                    const uint32_t g = static_cast<uint32_t>(s >> 32);
                    const uint32_t c = static_cast<uint32_t>(s);
                    if (g == kDoneG) break;
                    if (g != kInitG && static_cast<int>(c) < chunks_per_grp) {
                        g_i = static_cast<int>(g);
                        b_start = static_cast<int>(c) * BLK_CHUNK;
                        b_end = std::min(b_start + BLK_CHUNK, blocks_per_grp);
                        got = true;
                        break;
                    }
                    if (sock_claiming_[nd].v.exchange(1, std::memory_order_acquire) == 0) {
                        const uint64_t cur = sock_cursor_[nd].v.load(std::memory_order_relaxed);
                        const uint32_t cg_cur = static_cast<uint32_t>(cur >> 32);
                        if (cg_cur != g) {
                            sock_claiming_[nd].v.store(0, std::memory_order_release);
                            continue;
                        }
                        uint64_t ht = rep_head_tail_.v.load(std::memory_order_relaxed);
                        int claimed = -1;
                        while (true) {
                            uint32_t head = static_cast<uint32_t>(ht);
                            uint32_t tail = static_cast<uint32_t>(ht >> 32);
                            if (head >= tail) break;
                            uint32_t next_h = head, next_t = tail;
                            if (nd == 0) { claimed = static_cast<int>(head); next_h = head + 1u; }
                            else         { claimed = static_cast<int>(tail - 1u); next_t = tail - 1u; }
                            const uint64_t next_ht = (static_cast<uint64_t>(next_t) << 32) | static_cast<uint64_t>(next_h);
                            if (rep_head_tail_.v.compare_exchange_weak(ht, next_ht, std::memory_order_relaxed, std::memory_order_relaxed)) {
                                break;
                            }
                            claimed = -1;
                        }
                        if (claimed < 0) {
                            sock_cursor_[nd].v.store(static_cast<uint64_t>(kDoneG) << 32, std::memory_order_release);
                            sock_claiming_[nd].v.store(0, std::memory_order_release);
                            break;
                        }
                        sock_cursor_[nd].v.store((static_cast<uint64_t>(static_cast<uint32_t>(claimed)) << 32) | 1ULL, std::memory_order_release);
                        sock_claiming_[nd].v.store(0, std::memory_order_release);
                        g_i = claimed;
                        b_start = 0;
                        b_end = std::min(BLK_CHUNK, blocks_per_grp);
                        got = true;
                    } else {
                        cpu_relax();
                    }
                }
                if (!got) break;
            } else if (use_ns_p5) {
                const auto& q = node_work_[cur_nd];
                int w = next_work_n_[cur_nd].v.fetch_add(1, std::memory_order_relaxed);
                if (w >= (int)q.size()) {
                    if (numa_steal_ && !stole) {
                        stole = true;
                        cur_nd = 1 - my_nd;
                        continue;
                    }
                    break;
                }
                g_i = q[w].g_i; b_start = q[w].b_start; b_end = q[w].b_end;
            } else {
                int w = next_work_.fetch_add(1, std::memory_order_relaxed);
                if (w >= total_work) break;
                g_i = w / chunks_per_grp;
                b_start = (w - g_i * chunks_per_grp) * BLK_CHUNK;
                b_end = std::min(b_start + BLK_CHUNK, blocks_per_grp);
            }
            if (!my_zeroed) {
                if (use_fast) std::memset(my_out_de.data(), 0, my_out_elems * sizeof(float));
                else std::memset(my_out, 0, my_out_elems * sizeof(float));
                tls_used_[static_cast<size_t>(tid)] = 1;
                my_zeroed = true;
            }
            const auto& grp = cur_groups_[g_i];
            const int cnt = grp.count;
            const bool use_alt = (numa_shard_ && grp.alt_node >= 0 && grp.w1_packed_alt != nullptr && my_nd == grp.alt_node);
            const uint8_t* g_w1_p = use_alt ? grp.w1_packed_alt : grp.w1_packed;
            const uint8_t* g_w1_s = use_alt ? grp.w1_scale_alt  : grp.w1_scale;
            const uint8_t* g_w2_cp = (use_alt && grp.w2_col_packed_alt) ? grp.w2_col_packed_alt : grp.w2_col_packed;
            const uint8_t* g_w2_cs = (use_alt && grp.w2_col_scale_alt)  ? grp.w2_col_scale_alt  : grp.w2_col_scale;
            if (use_fast) {
                for (int b = b_start; b < b_end; ++b) {
                    const int k0 = b << 5;
                    const uint8_t* w2_blk_s = g_w2_cs + static_cast<size_t>(b) * H;
                    if (cnt == 1) {
                        float o_blk[32];
                        const uint8_t* wp = g_w1_p + static_cast<size_t>(k0) * w1_pstride;
                        const uint8_t* ws = g_w1_s + static_cast<size_t>(k0) * w1_sstride;
                        if (cas_active_this_call_ && grp.w1_cas_hi != nullptr && ((H & 127) == 0)) {
                            const bool use_alt_c = (use_alt && grp.w1_cas_hi_alt != nullptr);
                            const size_t hi_st = static_cast<size_t>(H >> 2);
                            const size_t sc_st = static_cast<size_t>(H >> 5);
                            const uint8_t* ch = (use_alt_c ? grp.w1_cas_hi_alt : grp.w1_cas_hi) + static_cast<size_t>(k0) * hi_st;
                            const uint8_t* cl = (use_alt_c ? grp.w1_cas_lo_alt : grp.w1_cas_lo) + static_cast<size_t>(k0) * hi_st;
                            const uint8_t* cs = (use_alt_c ? grp.w1_cas_sc_alt : grp.w1_cas_sc) + static_cast<size_t>(k0) * sc_st;
                            const float* ca = (use_alt_c ? grp.w1_cas_alpha_alt : grp.w1_cas_alpha) + static_cast<size_t>(k0);
                            const float* cg = (use_alt_c ? grp.w1_cas_sigma_alt : grp.w1_cas_sigma) + static_cast<size_t>(k0);
                            const CasAct& A = cas_acts_[static_cast<size_t>(grp.token_idx[0])];
                            int fet = 0;
                            nc_mxfp4_w1_block32_cascade_avx2_impl(
                                ch, cl, cs, ca, cg,
                                A.x_q8.data(), A.x_sum4_blk.data(), A.xd8, A.x_rms,
                                A.x_lo.data(), A.x_hi.data(), A.xd16.data(), A.xsum16.data(),
                                H, w1_cascade_z_, o_blk, &fet);
                            if (w1_cascade_stats_) {
                                cas_rows_total_.fetch_add(32, std::memory_order_relaxed);
                                cas_rows_fetched_.fetch_add(static_cast<uint64_t>(fet), std::memory_order_relaxed);
                            }
                        } else if (use_q8_p5_const) {
                            const NcCpuActQ8_1* act_de = kq_x_q8_de_.data() + static_cast<size_t>(grp.token_idx[0]) * kq_per_H;
                            nc_mxfp4_w1_block32_q8_deint_avx2_impl(wp, w1_pstride, ws, w1_sstride, &act_de, 1, H, o_blk, 1, w1_prefetch_mode_);
                        } else if (cpu_q16_) {
                            if (q16_maddubs_ && ((H & 63) == 0) && grp.token_idx[0] < q16_b2_toks_) {
                                const NcCpuActQ16B2Pair* qb2 = q16_b2_x_de_.data() + static_cast<size_t>(grp.token_idx[0]) * static_cast<size_t>(H >> 6);
                                nc_mxfp4_w1_block32_q16_b2_m1_avx2_impl(wp, w1_pstride, ws, w1_sstride, qb2, H, o_blk, 1, w1_prefetch_mode_);
                            } else {
                                const NcCpuActQ16* qde = q16_x_de_.data() + static_cast<size_t>(grp.token_idx[0]) * kq_per_H;
                                nc_mxfp4_w1_block32_q16_deint_avx2_impl(wp, w1_pstride, ws, w1_sstride, &qde, 1, H, o_blk, 1, w1_prefetch_mode_);
                            }
                        } else {
                            const float* xde = x_de_buf_.data() + static_cast<size_t>(grp.token_idx[0]) * H;
                            nc_mxfp4_w1_block32_f32_deint_avx2_impl(wp, w1_pstride, ws, w1_sstride, &xde, 1, H, o_blk, 1, w1_prefetch_mode_);
                        }
                        // Branchless-mask compaction over L1-hot 32 outputs (4x _mm256_movemask_ps)
                        uint32_t nz_mask = nc_nz_mask32_f32_avx2_impl(o_blk);
                        if (nz_mask == 0u) continue;
                        nc_deinterleave_u8_to_f32_block32_avx2_impl(w2_blk_s, blk_sf_de.data(), H);
                        const float wt = grp.weight[0];
                        float* dst_de = my_out_de.data() + static_cast<size_t>(grp.token_idx[0]) * H;
                        const uint8_t* cp_buf[32];
                        float h_buf[32];
                        int n_act = 0;
                        while (nz_mask != 0u) {
                            const int j = __builtin_ctz(nz_mask);
                            nz_mask &= (nz_mask - 1u);
                            const float h = clamped_relu2_scalar(o_blk[j], cur_clamp_);
                            if (h > 0.0f) {
                                cp_buf[n_act] = g_w2_cp + static_cast<size_t>(k0 + j) * col_p_stride;
                                h_buf[n_act] = h * wt;
                                ++n_act;
                            }
                        }
                        int i = 0;
                        for (; i + 3 < n_act; i += 4) {
                            if (w2_pref_on && i + 7 < n_act) {
                                // Hide 90ns random-col DRAM miss for next 4 active W2 columns (1 line each -> LFB-safe!)
                                __builtin_prefetch(cp_buf[i + 4], 0, 1);
                                __builtin_prefetch(cp_buf[i + 5], 0, 1);
                                __builtin_prefetch(cp_buf[i + 6], 0, 1);
                                __builtin_prefetch(cp_buf[i + 7], 0, 1);
                            }
                            nc_mxfp4_col_axpy_b4_deint_sf_avx2_impl(cp_buf + i, blk_sf_de.data(), h_buf + i, dst_de, H);
                        }
                        if (i + 1 < n_act) {
                            nc_mxfp4_col_axpy_b2_deint_sf_avx2_impl(cp_buf[i], cp_buf[i + 1], blk_sf_de.data(), h_buf[i], h_buf[i + 1], dst_de, H);
                            i += 2;
                        }
                        if (i < n_act) {
                            nc_mxfp4_col_axpy_deint_sf_avx2_impl(cp_buf[i], blk_sf_de.data(), h_buf[i], dst_de, H);
                        }
                    } else {
                        const uint8_t* wp = g_w1_p + static_cast<size_t>(k0) * w1_pstride;
                        const uint8_t* ws = g_w1_s  + static_cast<size_t>(k0) * w1_sstride;
                        float o_blk[32 * 8];
                        static const bool prefill_sgemm_p5 = [] {
                            const char* v = std::getenv("STRATA_NC_PREFILL_SGEMM");
                            return v ? (std::atoi(v) != 0) : true;
                        }();
                        if (cas_active_this_call_ && grp.w1_cas_hi != nullptr && (cnt == 2 || cnt == 3) && ((H & 127) == 0)) {
                            const bool use_alt_c = (use_alt && grp.w1_cas_hi_alt != nullptr);
                            const size_t hi_st = static_cast<size_t>(H >> 2);
                            const size_t sc_st = static_cast<size_t>(H >> 5);
                            const uint8_t* ch = (use_alt_c ? grp.w1_cas_hi_alt : grp.w1_cas_hi) + static_cast<size_t>(k0) * hi_st;
                            const uint8_t* cl = (use_alt_c ? grp.w1_cas_lo_alt : grp.w1_cas_lo) + static_cast<size_t>(k0) * hi_st;
                            const uint8_t* cs = (use_alt_c ? grp.w1_cas_sc_alt : grp.w1_cas_sc) + static_cast<size_t>(k0) * sc_st;
                            const float* ca = (use_alt_c ? grp.w1_cas_alpha_alt : grp.w1_cas_alpha) + static_cast<size_t>(k0);
                            const float* cg = (use_alt_c ? grp.w1_cas_sigma_alt : grp.w1_cas_sigma) + static_cast<size_t>(k0);
                            const int8_t* xq8p[3]; const int32_t* xs4p[3]; float xd8p[3], xrp[3];
                            const uint8_t* xlop[3]; const int8_t* xhip[3]; const float* xd16p[3]; const int32_t* xsum16p[3];
                            for (int m = 0; m < cnt; ++m) {
                                const CasAct& A = cas_acts_[static_cast<size_t>(grp.token_idx[m])];
                                xq8p[m] = A.x_q8.data(); xs4p[m] = A.x_sum4_blk.data(); xd8p[m] = A.xd8; xrp[m] = A.x_rms;
                                xlop[m] = A.x_lo.data(); xhip[m] = A.x_hi.data(); xd16p[m] = A.xd16.data(); xsum16p[m] = A.xsum16.data();
                            }
                            int fet = 0;
                            nc_mxfp4_w1_block32_cascade_m_avx2_impl(
                                ch, cl, cs, ca, cg,
                                xq8p, xs4p, xd8p, xrp, xlop, xhip, xd16p, xsum16p,
                                cnt, H, w1_cascade_z_, o_blk, 8, &fet);
                            if (w1_cascade_stats_) {
                                cas_rows_total_.fetch_add(32, std::memory_order_relaxed);
                                cas_rows_fetched_.fetch_add(static_cast<uint64_t>(fet), std::memory_order_relaxed);
                            }
                        } else if (use_q8_p5_const) {
                            const NcCpuActQ8_1* act_ptrs[8];
                            for (int m = 0; m < cnt; ++m)
                                act_ptrs[m] = kq_x_q8_de_.data() + static_cast<size_t>(grp.token_idx[m]) * kq_per_H;
                            nc_mxfp4_w1_block32_q8_deint_avx2_impl(wp, w1_pstride, ws, w1_sstride, act_ptrs, cnt, H, o_blk, 8, w1_prefetch_mode_);
                        } else if (prefill_sgemm_p5 && cnt >= 5) {
                            const float* x_ptrs[8];
                            for (int m = 0; m < cnt; ++m)
                                x_ptrs[m] = x_de_buf_.data() + static_cast<size_t>(grp.token_idx[m]) * H;
                            nc_mxfp4_w1_block32_f32_l1_sgemm_avx2_impl(wp, w1_pstride, ws, w1_sstride, x_ptrs, cnt, H, o_blk, 8, w1_prefetch_mode_);
                        } else if (cpu_q16_) {
                            const size_t nb2_per_H = static_cast<size_t>(H >> 6);
                            bool all_b2 = q16_maddubs_ && ((H & 63) == 0) && cnt >= 2 && cnt <= 4;
                            if (all_b2) {
                                for (int m = 0; m < cnt; ++m) if (grp.token_idx[m] >= q16_b2_toks_) { all_b2 = false; break; }
                            }
                            if (all_b2 && cnt == 2) {
                                nc_mxfp4_w1_block32_q16_b2_m2_avx2_impl(
                                    wp, w1_pstride, ws, w1_sstride,
                                    q16_b2_x_de_.data() + static_cast<size_t>(grp.token_idx[0]) * nb2_per_H,
                                    q16_b2_x_de_.data() + static_cast<size_t>(grp.token_idx[1]) * nb2_per_H,
                                    H, o_blk, 8, w1_prefetch_mode_);
                            } else if (all_b2 && cnt == 3) {
                                nc_mxfp4_w1_block32_q16_b2_m3_avx2_impl(
                                    wp, w1_pstride, ws, w1_sstride,
                                    q16_b2_x_de_.data() + static_cast<size_t>(grp.token_idx[0]) * nb2_per_H,
                                    q16_b2_x_de_.data() + static_cast<size_t>(grp.token_idx[1]) * nb2_per_H,
                                    q16_b2_x_de_.data() + static_cast<size_t>(grp.token_idx[2]) * nb2_per_H,
                                    H, o_blk, 8, w1_prefetch_mode_);
                            } else if (all_b2 && cnt == 4) {
                                const NcCpuActQ16B2Pair* bp4[4];
                                for (int m = 0; m < 4; ++m)
                                    bp4[m] = q16_b2_x_de_.data() + static_cast<size_t>(grp.token_idx[m]) * nb2_per_H;
                                nc_mxfp4_w1_block32_q16_b2_m4_avx2_impl(
                                    wp, w1_pstride, ws, w1_sstride, bp4, H, o_blk, 8, w1_prefetch_mode_);
                            } else {
                                const NcCpuActQ16* q_ptrs[8];
                                for (int m = 0; m < cnt; ++m)
                                    q_ptrs[m] = q16_x_de_.data() + static_cast<size_t>(grp.token_idx[m]) * kq_per_H;
                                nc_mxfp4_w1_block32_q16_deint_avx2_impl(wp, w1_pstride, ws, w1_sstride, q_ptrs, cnt, H, o_blk, 8, w1_prefetch_mode_);
                            }
                        } else {
                            const float* x_ptrs[8];
                            for (int m = 0; m < cnt; ++m)
                                x_ptrs[m] = x_de_buf_.data() + static_cast<size_t>(grp.token_idx[m]) * H;
                            nc_mxfp4_w1_block32_f32_deint_avx2_impl(wp, w1_pstride, ws, w1_sstride, x_ptrs, cnt, H, o_blk, 8, w1_prefetch_mode_);
                        }
                        uint32_t tok_mask[8] = {};
                        uint32_t any_mask = 0u;
                        for (int m = 0; m < cnt; ++m) {
                            uint32_t mk = 0u;
                            for (int j = 0; j < 32; ++j) {
                                if (o_blk[j * 8 + m] > 0.0f) mk |= (1u << j);
                            }
                            tok_mask[m] = mk;
                            any_mask |= mk;
                        }
                        if (any_mask == 0u) continue;
                        static const bool hybrid_w2 = [] {
                            const char* v = std::getenv("STRATA_NC_HYBRID_W2");
                            return v ? (std::atoi(v) != 0) : false;
                        }();
                        if (hybrid_w2) {
                            // Round 6 #3 (#410 #4): HYBRID_W2 v2 with pre-expanded blk_sf_de + LFB-safe prefetch.
                            nc_deinterleave_u8_to_f32_block32_avx2_impl(w2_blk_s, blk_sf_de.data(), H);
                            const uint8_t* uniq_cp[8][32];
                            float uniq_h[8][32];
                            int uniq_n[8] = {};
                            const uint8_t* sh_cp[32];
                            float sh_h[32][8];
                            float* sh_d[32][8];
                            int sh_cnt[32];
                            int n_sh_cols = 0;
                            uint32_t am = any_mask;
                            while (am != 0u) {
                                const int j = __builtin_ctz(am);
                                am &= (am - 1u);
                                const uint32_t bit = 1u << j;
                                float h_sh[8]; float* d_sh[8]; int m_sh[8]; int n_sh = 0;
                                for (int m = 0; m < cnt; ++m) {
                                    if ((tok_mask[m] & bit) == 0u) continue;
                                    const float h = clamped_relu2_scalar(o_blk[j * 8 + m], cur_clamp_);
                                    if (h > 0.0f) {
                                        h_sh[n_sh] = h * grp.weight[m];
                                        d_sh[n_sh] = my_out_de.data() + static_cast<size_t>(grp.token_idx[m]) * H;
                                        m_sh[n_sh] = m; ++n_sh;
                                    }
                                }
                                const uint8_t* cp_j = g_w2_cp + static_cast<size_t>(k0 + j) * col_p_stride;
                                if (n_sh == 1) {
                                    const int mm = m_sh[0];
                                    uniq_cp[mm][uniq_n[mm]] = cp_j; uniq_h[mm][uniq_n[mm]] = h_sh[0]; ++uniq_n[mm];
                                } else if (n_sh >= 2) {
                                    const int si = n_sh_cols++;
                                    sh_cp[si] = cp_j;
                                    sh_cnt[si] = n_sh;
                                    for (int q = 0; q < n_sh; ++q) { sh_h[si][q] = h_sh[q]; sh_d[si][q] = d_sh[q]; }
                                }
                            }
                            for (int si = 0; si < n_sh_cols; ++si) {
                                if (w2_pref_on) {
                                    if (si + 2 < n_sh_cols) __builtin_prefetch(sh_cp[si + 2], 0, 1);
                                    if (si + 3 < n_sh_cols) __builtin_prefetch(sh_cp[si + 3], 0, 1);
                                }
                                nc_mxfp4_col_axpy_multi_deint_sf_avx2_impl(sh_cp[si], blk_sf_de.data(), sh_h[si], sh_d[si], sh_cnt[si], H);
                            }
                            for (int m = 0; m < cnt; ++m) {
                                const int n_act = uniq_n[m]; if (n_act == 0) continue;
                                float* dst_de = my_out_de.data() + static_cast<size_t>(grp.token_idx[m]) * H;
                                int i = 0;
                                for (; i + 3 < n_act; i += 4) {
                                    if (w2_pref_on && i + 7 < n_act) {
                                        __builtin_prefetch(uniq_cp[m][i + 4], 0, 1);
                                        __builtin_prefetch(uniq_cp[m][i + 5], 0, 1);
                                        __builtin_prefetch(uniq_cp[m][i + 6], 0, 1);
                                        __builtin_prefetch(uniq_cp[m][i + 7], 0, 1);
                                    }
                                    nc_mxfp4_col_axpy_b4_deint_sf_avx2_impl(uniq_cp[m] + i, blk_sf_de.data(), uniq_h[m] + i, dst_de, H);
                                }
                                if (i + 1 < n_act) { nc_mxfp4_col_axpy_b2_deint_sf_avx2_impl(uniq_cp[m][i], uniq_cp[m][i + 1], blk_sf_de.data(), uniq_h[m][i], uniq_h[m][i + 1], dst_de, H); i += 2; }
                                if (i < n_act) nc_mxfp4_col_axpy_deint_sf_avx2_impl(uniq_cp[m][i], blk_sf_de.data(), uniq_h[m][i], dst_de, H);
                            }
                        } else {
                            nc_deinterleave_u8_to_f32_block32_avx2_impl(w2_blk_s, blk_sf_de.data(), H);
                            for (int m = 0; m < cnt; ++m) {
                                uint32_t mk = tok_mask[m]; if (mk == 0u) continue;
                                const float wt = grp.weight[m];
                                float* dst_de = my_out_de.data() + static_cast<size_t>(grp.token_idx[m]) * H;
                                const uint8_t* cp_buf[32]; float h_buf[32]; int n_act = 0;
                                while (mk != 0u) {
                                    const int j = __builtin_ctz(mk); mk &= (mk - 1u);
                                    const float h = clamped_relu2_scalar(o_blk[j * 8 + m], cur_clamp_);
                                    if (h > 0.0f) { cp_buf[n_act] = g_w2_cp + static_cast<size_t>(k0 + j) * col_p_stride; h_buf[n_act] = h * wt; ++n_act; }
                                }
                                int i = 0;
                                for (; i + 3 < n_act; i += 4) {
                                    if (w2_pref_on && i + 7 < n_act) {
                                        __builtin_prefetch(cp_buf[i + 4], 0, 1);
                                        __builtin_prefetch(cp_buf[i + 5], 0, 1);
                                        __builtin_prefetch(cp_buf[i + 6], 0, 1);
                                        __builtin_prefetch(cp_buf[i + 7], 0, 1);
                                    }
                                    nc_mxfp4_col_axpy_b4_deint_sf_avx2_impl(cp_buf + i, blk_sf_de.data(), h_buf + i, dst_de, H);
                                }
                                if (i + 1 < n_act) { nc_mxfp4_col_axpy_b2_deint_sf_avx2_impl(cp_buf[i], cp_buf[i + 1], blk_sf_de.data(), h_buf[i], h_buf[i + 1], dst_de, H); i += 2; }
                                if (i < n_act) nc_mxfp4_col_axpy_deint_sf_avx2_impl(cp_buf[i], blk_sf_de.data(), h_buf[i], dst_de, H);
                            }
                        }
                    }
                }
                continue;
            }
            for (int b = b_start; b < b_end; ++b) {
            const int k0 = b << 5;
            const uint8_t* w2_blk_s = g_w2_cs + static_cast<size_t>(b) * H;
            const bool use_q8_p5 = mxfp4_cpu_q8_enabled(use_avx2_);
            if (cnt == 1) {
                const NcCpuActQ8_1* act = use_q8_p5 ? (kq_x_q8_.data() + static_cast<size_t>(grp.token_idx[0]) * kq_per_H) : nullptr;
                const float* xf = cur_latent_all_ + static_cast<size_t>(grp.token_idx[0]) * H;
                float* dst = my_out + static_cast<size_t>(grp.token_idx[0]) * H;
                const float wt = grp.weight[0];
                for (int r = k0; r < k0 + 32; r += 4) {
                    float o4[4];
                    if (use_q8_p5) {
                        nc_mxfp4_gemv_4rows_q8_avx2_impl(
                            g_w1_p + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                            g_w1_s  + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                            act, H, o4);
                    } else {
                        nc_mxfp4_gemv_4rows_avx2_impl(
                            g_w1_p + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                            g_w1_s  + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                            xf, H, o4);
                    }
                    for (int j = 0; j < 4; ++j) {
                        const float h = clamped_relu2_scalar(o4[j], cur_clamp_);
                        if (h > 0.0f) {
                            nc_mxfp4_col_axpy_avx2_impl(
                                g_w2_cp + static_cast<size_t>(r + j) * col_p_stride,
                                w2_blk_s, h * wt, dst, H);
                        }
                    }
                }
            } else {
                const NcCpuActQ8_1* act_ptrs[8];
                const float* x_ptrs[8];
                for (int m = 0; m < cnt; ++m) {
                    if (use_q8_p5) act_ptrs[m] = kq_x_q8_.data() + static_cast<size_t>(grp.token_idx[m]) * kq_per_H;
                    x_ptrs[m] = cur_latent_all_ + static_cast<size_t>(grp.token_idx[m]) * H;
                }
                float om0[8], om1[8];
                for (int r = k0; r < k0 + 32; r += 2) {
                    if (use_q8_p5) {
                        nc_mxfp4_2rows_multi_tok_q8_avx2_impl(
                            g_w1_p + static_cast<size_t>(r)     * w1_pstride,
                            g_w1_s  + static_cast<size_t>(r)     * w1_sstride,
                            g_w1_p + static_cast<size_t>(r + 1) * w1_pstride,
                            g_w1_s  + static_cast<size_t>(r + 1) * w1_sstride,
                            act_ptrs, cnt, H, om0, om1);
                    } else {
                        nc_mxfp4_2rows_multi_tok_avx2_impl(
                            g_w1_p + static_cast<size_t>(r)     * w1_pstride,
                            g_w1_s  + static_cast<size_t>(r)     * w1_sstride,
                            g_w1_p + static_cast<size_t>(r + 1) * w1_pstride,
                            g_w1_s  + static_cast<size_t>(r + 1) * w1_sstride,
                            x_ptrs, cnt, H, om0, om1);
                    }
                    auto emit_col = [&](int col_k, const float* vals) {
                        float h_act[8];
                        float* dst_ptrs[8];
                        int n_act = 0;
                        for (int m = 0; m < cnt; ++m) {
                            const float h = clamped_relu2_scalar(vals[m], cur_clamp_);
                            if (h > 0.0f) {
                                h_act[n_act] = h * grp.weight[m];
                                dst_ptrs[n_act] = my_out + static_cast<size_t>(grp.token_idx[m]) * H;
                                ++n_act;
                            }
                        }
                        if (n_act == 1) {
                            nc_mxfp4_col_axpy_avx2_impl(
                                g_w2_cp + static_cast<size_t>(col_k) * col_p_stride,
                                w2_blk_s, h_act[0], dst_ptrs[0], H);
                        } else if (n_act > 1) {
                            nc_mxfp4_col_axpy_multi_avx2_impl(
                                g_w2_cp + static_cast<size_t>(col_k) * col_p_stride,
                                w2_blk_s, h_act, dst_ptrs, n_act, H);
                        }
                    };
                    emit_col(r, om0);
                    emit_col(r + 1, om1);
                }
            }
            }
        }
        if (use_fast && my_zeroed) {
            for (int t = 0; t < cur_n_tokens_; ++t) {
                nc_interleave_store_f32_avx2_impl(
                    my_out_de.data() + static_cast<size_t>(t) * H,
                    my_out + static_cast<size_t>(t) * H, H);
            }
        }
        if (sock_reduce_on_) {
            const int nd_red = (my_nd == 0) ? 0 : 1;
            const int done_ord = sock_done_p5_[nd_red].v.fetch_add(1, std::memory_order_acq_rel) + 1;
            if (done_ord == sock_thr_total_[nd_red]) {
                float* sdst = sock_out_[nd_red].data();
                bool any_s = false;
                for (int t = 0; t < num_threads_; ++t) {
                    const int t_nd = (t < (int)thread_node_.size()) ? thread_node_[static_cast<size_t>(t)] : 0;
                    if (t_nd != nd_red || !tls_used_[static_cast<size_t>(t)]) continue;
                    const float* src = tls_out_.data() + static_cast<size_t>(t) * my_out_elems;
                    if (!any_s) {
                        std::memcpy(sdst, src, my_out_elems * sizeof(float));
                        any_s = true;
                    } else {
                        nc_reduce_add_f32_avx2_impl(sdst, src, my_out_elems);
                    }
                }
                sock_buf_used_[nd_red] = any_s;
            }
        }
#endif
    } else if (p == 6) {
#if defined(NC_HAVE_AVX2_TU)
        const int blocks_per_grp = I >> 5;
        const bool p6_sock_on = g_p6_sock_reduce_active;
        float* my_out = p6_sock_on ? nullptr : (tls_out_.data() + static_cast<size_t>(tid) * static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H));
        bool my_zeroed = false;
        const size_t kq_per_H = static_cast<size_t>(H >> 5);
        const size_t col_p_stride = static_cast<size_t>(H >> 1);
        thread_local std::vector<float> local_out;
        thread_local std::vector<float> blk_sf_de6;
        thread_local std::vector<float> x_pack6;
        if (local_out.size() < static_cast<size_t>(8) * static_cast<size_t>(H)) local_out.resize(static_cast<size_t>(8) * static_cast<size_t>(H));
        const bool use_fast6 = fast_avx2_ && use_avx2_ && ((H & 31) == 0);
        if (use_fast6 && blk_sf_de6.size() < static_cast<size_t>(H)) blk_sf_de6.resize(static_cast<size_t>(H));
        const bool has_rep_p6 = (n_groups > 0 && cur_groups_[0].alt_node >= 0 && cur_groups_[0].w1_packed_alt != nullptr);
        const bool use_ns_p6 = !has_rep_p6 && numa_shard_ && n_groups > 0 && cur_groups_[0].numa_node >= 0;
        const int my_nd6 = (tid < (int)thread_node_.size()) ? thread_node_[static_cast<size_t>(tid)] : 0;
        int cur_nd6 = my_nd6;
        bool stole6 = false;
        while (true) {
            int g_s = 0, g_e = 0;
            if (use_ns_p6) {
                const auto& q = p6_ranges_[cur_nd6];
                int w = next_work_n_[cur_nd6].v.fetch_add(1, std::memory_order_relaxed);
                if (w >= (int)q.size()) {
                    if (numa_steal_ && !stole6) {
                        stole6 = true;
                        cur_nd6 = 1 - my_nd6;
                        continue;
                    }
                    break;
                }
                g_s = q[w].first; g_e = q[w].second;
            } else if (has_rep_p6 && numa_shard_ && numa_2lvl_) {
                const auto& q = p6_ranges_all_;
                const int nd = (my_nd6 == 0) ? 0 : 1;
                uint64_t ht = rep_head_tail_.v.load(std::memory_order_relaxed);
                int claimed = -1;
                while (true) {
                    uint32_t head = static_cast<uint32_t>(ht);
                    uint32_t tail = static_cast<uint32_t>(ht >> 32);
                    if (head >= tail) break;
                    uint32_t next_h = head, next_t = tail;
                    if (nd == 0) { claimed = static_cast<int>(head); next_h = head + 1u; }
                    else         { claimed = static_cast<int>(tail - 1u); next_t = tail - 1u; }
                    const uint64_t next_ht = (static_cast<uint64_t>(next_t) << 32) | static_cast<uint64_t>(next_h);
                    if (rep_head_tail_.v.compare_exchange_weak(ht, next_ht, std::memory_order_relaxed, std::memory_order_relaxed)) {
                        break;
                    }
                    claimed = -1;
                }
                if (claimed < 0) break;
                g_s = q[claimed].first; g_e = q[claimed].second;
            } else {
                const auto& q = p6_ranges_all_;
                int w = next_work_.fetch_add(1, std::memory_order_relaxed);
                if (w >= (int)q.size()) break;
                g_s = q[w].first; g_e = q[w].second;
            }
            if (!my_zeroed) {
                if (!p6_sock_on) {
                    std::memset(my_out, 0, static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H) * sizeof(float));
                    tls_used_[static_cast<size_t>(tid)] = 1;
                }
                my_zeroed = true;
            }
            auto scatter_add_p6 = [&](const float* src_de, int tidx) {
                if (p6_sock_on) {
                    const int nd_s = (g_p6_n_sock_bufs == 2 && my_nd6 != 0) ? 1 : 0;
                    auto& lk = g_p6_locks[nd_s][tidx & (kNcP6Stripes - 1)].flag;
                    while (lk.test_and_set(std::memory_order_acquire)) cpu_relax();
                    float* dst = sock_out_[nd_s].data() + static_cast<size_t>(tidx) * static_cast<size_t>(H);
                    uint8_t& z = g_p6_tok_zeroed[nd_s][static_cast<size_t>(tidx)];
                    if (!z) {
                        std::memset(dst, 0, static_cast<size_t>(H) * sizeof(float));
                        z = 1;
                    }
                    nc_interleave_add_f32_avx2_impl(src_de, dst, H);
                    lk.clear(std::memory_order_release);
                } else {
                    nc_interleave_add_f32_avx2_impl(src_de, my_out + static_cast<size_t>(tidx) * static_cast<size_t>(H), H);
                }
            };
            const bool use_q8_p6 = mxfp4_cpu_q8_enabled(use_avx2_);
            const bool use_q16_p6 = cpu_q16_ && !(nc_pf_skip_q16_enabled() && cur_n_tokens_ > 16);
            if (use_fast6) {
                static const bool prefill_sgemm_p6 = [] {
                    const char* v = std::getenv("STRATA_NC_PREFILL_SGEMM");
                    return v ? (std::atoi(v) != 0) : true;
                }();
                static const bool w2_pref_on_p6 = [] {
                    const char* v = std::getenv("STRATA_NC_W2_PREFETCH");
                    return v ? (std::atoi(v) != 0) : true;
                }();
                // Fast coalesced path: process all sub-groups [g_s, g_e) (up to 64 toks!) while W1[b] stays L1d-hot!
                int tot_m = 0;
                int sub_off[kNcP6MaxM] = {};
                const int n_sub = g_e - g_s;
                if (n_sub <= kNcP6MaxM) {
                    for (int si = 0; si < n_sub; ++si) { sub_off[si] = tot_m; tot_m += cur_groups_[g_s + si].count; }
                } else {
                    for (int si = 0; si < n_sub; ++si) tot_m += cur_groups_[g_s + si].count;
                }
                if (local_out.size() < static_cast<size_t>(tot_m) * static_cast<size_t>(H)) {
                    local_out.resize(static_cast<size_t>(tot_m) * static_cast<size_t>(H));
                }
                std::memset(local_out.data(), 0, static_cast<size_t>(tot_m) * static_cast<size_t>(H) * sizeof(float));
                const auto& grp0 = cur_groups_[g_s];
                const bool use_alt0 = (numa_shard_ && grp0.alt_node >= 0 && grp0.w1_packed_alt != nullptr && my_nd6 == grp0.alt_node);
                const uint8_t* g0_w1_p = use_alt0 ? grp0.w1_packed_alt : grp0.w1_packed;
                const uint8_t* g0_w1_s = use_alt0 ? grp0.w1_scale_alt  : grp0.w1_scale;
                const uint8_t* g0_w2_cp = (use_alt0 && grp0.w2_col_packed_alt) ? grp0.w2_col_packed_alt : grp0.w2_col_packed;
                const uint8_t* g0_w2_cs = (use_alt0 && grp0.w2_col_scale_alt)  ? grp0.w2_col_scale_alt  : grp0.w2_col_scale;
                const int pf_w1_ob = nc_pf_w1_ob_mode();
                const bool pf_w1_3x4 = nc_pf_w1_3x4_enabled();
                const bool pf_w1_ktiled = nc_pf_w1_ktiled_enabled();
                const int pf_w1_kt_kc = nc_pf_w1_kt_kc();
                const int pf_w1_kt_min_m = nc_pf_w1_kt_min_m();
                const int pf_w2_batch = nc_pf_w2_batch_mode();
                const int pf_w2_min_m = nc_pf_w2_min_m();
                const bool pf_m11_opt = nc_pf_m11_opt_enabled();
                const float sat_lim6 = cur_clamp_ * 10.0f;
                const float c_sat6 = bf16_round_f32(cur_clamp_);
                const float sat_val6 = bf16_round_f32(c_sat6 * c_sat6);
                const bool use_batch_sgemm = prefill_sgemm_p6 && !use_q8_p6 && tot_m >= 5 && tot_m <= kNcP6MaxM && n_sub <= kNcP6MaxM;
                const bool use_batch_small = !use_q8_p6 && tot_m >= 1 && tot_m <= 4 && n_sub <= 4 && (n_sub > 1 || (use_q16_p6 && q16_maddubs_ && tot_m <= 4));
                if (use_batch_sgemm || use_batch_small) {
                    // Round 3 #1 + #6 + Wave 2 #8: batch ALL tot_m tokens (up to 64) across the coalesced mega-group
                    // into ONE W1 call per 32-row block (packed 3x4+2x6 / optional OB for tot_m>=5; Q16/F32 for tot_m=1..4).
                    const float* x_ptrs[kNcP6MaxM];
                    const NcCpuActQ16* q_ptrs[4];
                    int tok_ids[4];
                    float tok_w[kNcP6MaxM];
                    const bool use_w1_ktiled = (tot_m >= pf_w1_kt_min_m) && pf_w1_ktiled && (pf_w1_ob == 0) && H <= 768 && ((H & 31) == 0);
                    const bool use_w1_packed = !use_w1_ktiled && (tot_m >= 5) && (pf_w1_3x4 || pf_w1_ob != 0) && H <= 768 && ((H & 31) == 0);
                    if (use_w1_packed && x_pack6.size() < static_cast<size_t>(tot_m) * static_cast<size_t>(H)) {
                        x_pack6.resize(static_cast<size_t>(tot_m) * static_cast<size_t>(H));
                    }
                    int flat = 0;
                    for (int si = 0; si < n_sub; ++si) {
                        const auto& grp = cur_groups_[g_s + si];
                        for (int m = 0; m < grp.count; ++m) {
                            const int tidx = grp.token_idx[m];
                            const float* xp = x_de_buf_.data() + static_cast<size_t>(tidx) * H;
                            x_ptrs[flat] = xp;
                            if (use_w1_packed) {
                                std::memcpy(x_pack6.data() + static_cast<size_t>(flat) * H, xp, static_cast<size_t>(H) * sizeof(float));
                            }
                            if (tot_m <= 4 && use_q16_p6) {
                                tok_ids[flat] = tidx;
                                q_ptrs[flat] = q16_x_de_.data() + static_cast<size_t>(tidx) * kq_per_H;
                            }
                            tok_w[flat] = grp.weight[m];
                            ++flat;
                        }
                    }
                    alignas(64) float o_blk[32 * kNcP6MaxM];
                    const size_t nb2_per_H = static_cast<size_t>(H >> 6);
                    for (int b = 0; b < blocks_per_grp; ++b) {
                        const int k0 = b << 5;
                        const uint8_t* wp = g0_w1_p + static_cast<size_t>(k0) * w1_pstride;
                        const uint8_t* ws = g0_w1_s + static_cast<size_t>(k0) * w1_sstride;
                        const uint8_t* w2_blk_s = g0_w2_cs + static_cast<size_t>(b) * H;
                        if (tot_m >= 5) {
                            if (use_w1_ktiled) {
                                nc_mxfp4_w1_block32_f32_ktiled_avx2_impl(wp, w1_pstride, ws, w1_sstride,
                                                                         x_ptrs, tot_m, H, o_blk, tot_m,
                                                                         w1_prefetch_mode_, pf_w1_kt_kc);
                            } else if (use_w1_packed) {
                                nc_mxfp4_w1_block32_f32_packed_avx2_impl(wp, w1_pstride, ws, w1_sstride,
                                                                         x_pack6.data(), tot_m, H, o_blk, tot_m,
                                                                         w1_prefetch_mode_, pf_w1_ob);
                            } else {
                                nc_mxfp4_w1_block32_f32_l1_sgemm_avx2_impl(wp, w1_pstride, ws, w1_sstride,
                                                                           x_ptrs, tot_m, H, o_blk, tot_m, w1_prefetch_mode_);
                            }
                        } else if (use_q16_p6) {
                            if (q16_maddubs_ && tot_m == 1 && ((H & 63) == 0) && tok_ids[0] < q16_b2_toks_) {
                                nc_mxfp4_w1_block32_q16_b2_m1_avx2_impl(
                                    wp, w1_pstride, ws, w1_sstride,
                                    q16_b2_x_de_.data() + static_cast<size_t>(tok_ids[0]) * nb2_per_H,
                                    H, o_blk, 1, w1_prefetch_mode_);
                            } else if (q16_maddubs_ && tot_m == 2 && ((H & 63) == 0) &&
                                       tok_ids[0] < q16_b2_toks_ && tok_ids[1] < q16_b2_toks_) {
                                nc_mxfp4_w1_block32_q16_b2_m2_avx2_impl(
                                    wp, w1_pstride, ws, w1_sstride,
                                    q16_b2_x_de_.data() + static_cast<size_t>(tok_ids[0]) * nb2_per_H,
                                    q16_b2_x_de_.data() + static_cast<size_t>(tok_ids[1]) * nb2_per_H,
                                    H, o_blk, 2, w1_prefetch_mode_);
                            } else if (q16_maddubs_ && tot_m == 3 && ((H & 63) == 0) &&
                                       tok_ids[0] < q16_b2_toks_ && tok_ids[1] < q16_b2_toks_ && tok_ids[2] < q16_b2_toks_) {
                                nc_mxfp4_w1_block32_q16_b2_m3_avx2_impl(
                                    wp, w1_pstride, ws, w1_sstride,
                                    q16_b2_x_de_.data() + static_cast<size_t>(tok_ids[0]) * nb2_per_H,
                                    q16_b2_x_de_.data() + static_cast<size_t>(tok_ids[1]) * nb2_per_H,
                                    q16_b2_x_de_.data() + static_cast<size_t>(tok_ids[2]) * nb2_per_H,
                                    H, o_blk, 3, w1_prefetch_mode_);
                            } else if (q16_maddubs_ && tot_m == 4 && ((H & 63) == 0) &&
                                       tok_ids[0] < q16_b2_toks_ && tok_ids[1] < q16_b2_toks_ &&
                                       tok_ids[2] < q16_b2_toks_ && tok_ids[3] < q16_b2_toks_) {
                                const NcCpuActQ16B2Pair* bp4[4];
                                for (int m = 0; m < 4; ++m)
                                    bp4[m] = q16_b2_x_de_.data() + static_cast<size_t>(tok_ids[m]) * nb2_per_H;
                                nc_mxfp4_w1_block32_q16_b2_m4_avx2_impl(
                                    wp, w1_pstride, ws, w1_sstride, bp4, H, o_blk, 4, w1_prefetch_mode_);
                            } else {
                                nc_mxfp4_w1_block32_q16_deint_avx2_impl(wp, w1_pstride, ws, w1_sstride,
                                                                         q_ptrs, tot_m, H, o_blk, tot_m, w1_prefetch_mode_);
                            }
                        } else {
                            nc_mxfp4_w1_block32_f32_deint_avx2_impl(wp, w1_pstride, ws, w1_sstride,
                                                                     x_ptrs, tot_m, H, o_blk, tot_m, w1_prefetch_mode_);
                        }
                        if (pf_m11_opt) {
                            // P5-4b: single-pass compact positive gather -> 8-wide BF16-exact AVX2 tanh+relu2
                            // (0 tanhf@plt, 0 wasted SIMD lanes on zeros, 0 o_blk 2nd read, exact j-order KL=0!).
                            float pos_h[32 * kNcP6MaxM];
                            float tan_x[32 * kNcP6MaxM];
                            uint16_t tan_idx[32 * kNcP6MaxM];
                            uint8_t pos_j[32 * kNcP6MaxM];
                            uint8_t pos_m[32 * kNcP6MaxM];
                            int n_pos = 0, n_tan = 0;
                            for (int j = 0; j < 32; ++j) {
                                const float* row = o_blk + j * tot_m;
                                for (int m = 0; m < tot_m; ++m) {
                                    const float x = row[m];
                                    if (x > 0.0f) {
                                        pos_j[n_pos] = static_cast<uint8_t>(j);
                                        pos_m[n_pos] = static_cast<uint8_t>(m);
                                        if (x >= sat_lim6) {
                                            pos_h[n_pos] = sat_val6;
                                        } else {
                                            tan_x[n_tan] = x;
                                            tan_idx[n_tan] = static_cast<uint16_t>(n_pos);
                                            ++n_tan;
                                        }
                                        ++n_pos;
                                    }
                                }
                            }
                            if (n_pos == 0) continue;
                            if (n_tan > 0) {
                                nc_clamped_relu2_batch_exact_avx2_impl(tan_x, tan_x, n_tan, cur_clamp_);
                                for (int q = 0; q < n_tan; ++q) pos_h[tan_idx[q]] = tan_x[q];
                            }
                            nc_deinterleave_u8_to_f32_block32_avx2_impl(w2_blk_s, blk_sf_de6.data(), H);
                            if (pf_w2_batch > 0 && tot_m >= pf_w2_min_m && H <= 768) {
                                const uint8_t* cp_act[32];
                                float h_col_major[32 * kNcP6MaxM];
                                int n_act_cols = 0, tot_pairs = 0;
                                int cur_j = -1, col_pairs = 0;
                                float* hdst = nullptr;
                                for (int p_i = 0; p_i < n_pos; ++p_i) {
                                    const float h = pos_h[p_i];
                                    if (h <= 0.0f) continue;
                                    const int j = static_cast<int>(pos_j[p_i]);
                                    const int m = static_cast<int>(pos_m[p_i]);
                                    if (j != cur_j) {
                                        if (col_pairs > 0) {
                                            cp_act[n_act_cols] = g0_w2_cp + static_cast<size_t>(k0 + cur_j) * col_p_stride;
                                            ++n_act_cols;
                                            tot_pairs += col_pairs;
                                        }
                                        cur_j = j;
                                        col_pairs = 0;
                                        hdst = h_col_major + n_act_cols * tot_m;
                                        std::memset(hdst, 0, static_cast<size_t>(tot_m) * sizeof(float));
                                    }
                                    hdst[m] = h * tok_w[m];
                                    ++col_pairs;
                                }
                                if (col_pairs > 0) {
                                    cp_act[n_act_cols] = g0_w2_cp + static_cast<size_t>(k0 + cur_j) * col_p_stride;
                                    ++n_act_cols;
                                    tot_pairs += col_pairs;
                                }
                                if (n_act_cols >= 2 && tot_pairs >= 3 * n_act_cols) {
                                    nc_mxfp4_w2_block32_batched_deint_sf_avx2_impl(
                                        cp_act, n_act_cols, blk_sf_de6.data(), h_col_major,
                                        tot_m, local_out.data(), H, pf_w2_batch);
                                    continue;
                                }
                            }
                            if (tot_m <= 16) {
                                const uint8_t* cp_tok[16][32];
                                float h_tok[16][32];
                                uint8_t na_tok[16] = {};
                                for (int p_i = 0; p_i < n_pos; ++p_i) {
                                    const float h = pos_h[p_i];
                                    if (h <= 0.0f) continue;
                                    const int m = static_cast<int>(pos_m[p_i]);
                                    const int j = static_cast<int>(pos_j[p_i]);
                                    const int na = na_tok[m]++;
                                    cp_tok[m][na] = g0_w2_cp + static_cast<size_t>(k0 + j) * col_p_stride;
                                    h_tok[m][na] = h * tok_w[m];
                                }
                                for (int m = 0; m < tot_m; ++m) {
                                    const int n_act = static_cast<int>(na_tok[m]);
                                    if (n_act == 0) continue;
                                    float* dst_de = local_out.data() + static_cast<size_t>(m) * H;
                                    int i = 0;
                                    for (; i + 3 < n_act; i += 4) {
                                        if (w2_pref_on_p6 && i + 7 < n_act) {
                                            __builtin_prefetch(cp_tok[m][i + 4], 0, 1);
                                            __builtin_prefetch(cp_tok[m][i + 5], 0, 1);
                                            __builtin_prefetch(cp_tok[m][i + 6], 0, 1);
                                            __builtin_prefetch(cp_tok[m][i + 7], 0, 1);
                                        }
                                        nc_mxfp4_col_axpy_b4_deint_sf_avx2_impl(cp_tok[m] + i, blk_sf_de6.data(), h_tok[m] + i, dst_de, H);
                                    }
                                    if (i + 1 < n_act) { nc_mxfp4_col_axpy_b2_deint_sf_avx2_impl(cp_tok[m][i], cp_tok[m][i + 1], blk_sf_de6.data(), h_tok[m][i], h_tok[m][i + 1], dst_de, H); i += 2; }
                                    if (i < n_act) nc_mxfp4_col_axpy_deint_sf_avx2_impl(cp_tok[m][i], blk_sf_de6.data(), h_tok[m][i], dst_de, H);
                                }
                            } else {
                                for (int m = 0; m < tot_m; ++m) {
                                    const uint8_t* cp_buf[32]; float h_buf[32]; int n_act = 0;
                                    const float wt = tok_w[m];
                                    for (int p_i = 0; p_i < n_pos; ++p_i) {
                                        if (static_cast<int>(pos_m[p_i]) != m) continue;
                                        const float h = pos_h[p_i];
                                        if (h > 0.0f) {
                                            cp_buf[n_act] = g0_w2_cp + static_cast<size_t>(k0 + static_cast<int>(pos_j[p_i])) * col_p_stride;
                                            h_buf[n_act] = h * wt;
                                            ++n_act;
                                        }
                                    }
                                    if (n_act == 0) continue;
                                    float* dst_de = local_out.data() + static_cast<size_t>(m) * H;
                                    int i = 0;
                                    for (; i + 3 < n_act; i += 4) {
                                        if (w2_pref_on_p6 && i + 7 < n_act) {
                                            __builtin_prefetch(cp_buf[i + 4], 0, 1);
                                            __builtin_prefetch(cp_buf[i + 5], 0, 1);
                                            __builtin_prefetch(cp_buf[i + 6], 0, 1);
                                            __builtin_prefetch(cp_buf[i + 7], 0, 1);
                                        }
                                        nc_mxfp4_col_axpy_b4_deint_sf_avx2_impl(cp_buf + i, blk_sf_de6.data(), h_buf + i, dst_de, H);
                                    }
                                    if (i + 1 < n_act) { nc_mxfp4_col_axpy_b2_deint_sf_avx2_impl(cp_buf[i], cp_buf[i + 1], blk_sf_de6.data(), h_buf[i], h_buf[i + 1], dst_de, H); i += 2; }
                                    if (i < n_act) nc_mxfp4_col_axpy_deint_sf_avx2_impl(cp_buf[i], blk_sf_de6.data(), h_buf[i], dst_de, H);
                                }
                            }
                            continue;
                        }
                        uint32_t tok_mask[kNcP6MaxM] = {};
                        uint32_t any_mask = 0u;
                        for (int j = 0; j < 32; ++j) {
                            const float* row = o_blk + j * tot_m;
                            const uint32_t bit = 1u << j;
                            for (int m = 0; m < tot_m; ++m) {
                                if (row[m] > 0.0f) { tok_mask[m] |= bit; any_mask |= bit; }
                            }
                        }
                        if (any_mask == 0u) continue;
                        nc_deinterleave_u8_to_f32_block32_avx2_impl(w2_blk_s, blk_sf_de6.data(), H);
                        if (pf_w2_batch > 0 && tot_m >= pf_w2_min_m && H <= 768) {
                            const uint8_t* cp_act[32];
                            float h_col_major[32 * kNcP6MaxM];
                            int n_act_cols = 0;
                            int tot_pairs = 0;
                            uint32_t am = any_mask;
                            while (am != 0u) {
                                const int j = __builtin_ctz(am);
                                am &= (am - 1u);
                                const float* row = o_blk + j * tot_m;
                                float* hdst = h_col_major + n_act_cols * tot_m;
                                int col_pairs = 0;
                                for (int m = 0; m < tot_m; ++m) {
                                    const float h = clamped_relu2_scalar(row[m], cur_clamp_);
                                    if (h > 0.0f) { hdst[m] = h * tok_w[m]; ++col_pairs; }
                                    else { hdst[m] = 0.0f; }
                                }
                                if (col_pairs > 0) {
                                    cp_act[n_act_cols] = g0_w2_cp + static_cast<size_t>(k0 + j) * col_p_stride;
                                    ++n_act_cols;
                                    tot_pairs += col_pairs;
                                }
                            }
                            if (n_act_cols >= 2 && tot_pairs >= 3 * n_act_cols) {
                                nc_mxfp4_w2_block32_batched_deint_sf_avx2_impl(
                                    cp_act, n_act_cols, blk_sf_de6.data(), h_col_major,
                                    tot_m, local_out.data(), H, pf_w2_batch);
                                continue;
                            }
                        }
                        for (int m = 0; m < tot_m; ++m) {
                            uint32_t mk = tok_mask[m];
                            if (mk == 0u) continue;
                            const float wt = tok_w[m];
                            float* dst_de = local_out.data() + static_cast<size_t>(m) * H;
                            const uint8_t* cp_buf[32]; float h_buf[32]; int n_act = 0;
                            while (mk != 0u) {
                                const int j = __builtin_ctz(mk); mk &= (mk - 1u);
                                const float h = clamped_relu2_scalar(o_blk[j * tot_m + m], cur_clamp_);
                                if (h > 0.0f) { cp_buf[n_act] = g0_w2_cp + static_cast<size_t>(k0 + j) * col_p_stride; h_buf[n_act] = h * wt; ++n_act; }
                            }
                            int i = 0;
                            for (; i + 3 < n_act; i += 4) {
                                if (w2_pref_on_p6 && i + 7 < n_act) {
                                    __builtin_prefetch(cp_buf[i + 4], 0, 1);
                                    __builtin_prefetch(cp_buf[i + 5], 0, 1);
                                    __builtin_prefetch(cp_buf[i + 6], 0, 1);
                                    __builtin_prefetch(cp_buf[i + 7], 0, 1);
                                }
                                nc_mxfp4_col_axpy_b4_deint_sf_avx2_impl(cp_buf + i, blk_sf_de6.data(), h_buf + i, dst_de, H);
                            }
                            if (i + 1 < n_act) { nc_mxfp4_col_axpy_b2_deint_sf_avx2_impl(cp_buf[i], cp_buf[i + 1], blk_sf_de6.data(), h_buf[i], h_buf[i + 1], dst_de, H); i += 2; }
                            if (i < n_act) nc_mxfp4_col_axpy_deint_sf_avx2_impl(cp_buf[i], blk_sf_de6.data(), h_buf[i], dst_de, H);
                        }
                    }
                    int flat2 = 0;
                    for (int si = 0; si < n_sub; ++si) {
                        const auto& grp = cur_groups_[g_s + si];
                        for (int m = 0; m < grp.count; ++m) {
                            scatter_add_p6(local_out.data() + static_cast<size_t>(flat2) * H, grp.token_idx[m]);
                            ++flat2;
                        }
                    }
                    continue;
                }
                for (int b = 0; b < blocks_per_grp; ++b) {
                    const int k0 = b << 5;
                    const uint8_t* wp = g0_w1_p + static_cast<size_t>(k0) * w1_pstride;
                    const uint8_t* ws = g0_w1_s + static_cast<size_t>(k0) * w1_sstride;
                    const uint8_t* w2_blk_s = g0_w2_cs + static_cast<size_t>(b) * H;
                    bool blk_s_ready = false;
                    for (int si = 0; si < n_sub; ++si) {
                        const auto& grp = cur_groups_[g_s + si];
                        const int cnt = grp.count;
                        float* lbase = local_out.data() + static_cast<size_t>(sub_off[si]) * H;
                        if (cnt == 1) {
                            float o_blk[32];
                            if (use_q8_p6) {
                                const NcCpuActQ8_1* act_de = kq_x_q8_de_.data() + static_cast<size_t>(grp.token_idx[0]) * kq_per_H;
                                nc_mxfp4_w1_block32_q8_deint_avx2_impl(wp, w1_pstride, ws, w1_sstride, &act_de, 1, H, o_blk, 1, (si == 0) ? w1_prefetch_mode_ : 0);
                            } else if (use_q16_p6) {
                                const NcCpuActQ16* qde = q16_x_de_.data() + static_cast<size_t>(grp.token_idx[0]) * kq_per_H;
                                nc_mxfp4_w1_block32_q16_deint_avx2_impl(wp, w1_pstride, ws, w1_sstride, &qde, 1, H, o_blk, 1, (si == 0) ? w1_prefetch_mode_ : 0);
                            } else {
                                const float* xde = x_de_buf_.data() + static_cast<size_t>(grp.token_idx[0]) * H;
                                nc_mxfp4_w1_block32_f32_deint_avx2_impl(wp, w1_pstride, ws, w1_sstride, &xde, 1, H, o_blk, 1, (si == 0) ? w1_prefetch_mode_ : 0);
                            }
                            uint32_t nz_mask = nc_nz_mask32_f32_avx2_impl(o_blk);
                            if (nz_mask == 0u) continue;
                            if (!blk_s_ready) { nc_deinterleave_u8_to_f32_block32_avx2_impl(w2_blk_s, blk_sf_de6.data(), H); blk_s_ready = true; }
                            const float wt = grp.weight[0];
                            const uint8_t* cp_buf[32]; float h_buf[32]; int n_act = 0;
                            while (nz_mask != 0u) {
                                const int j = __builtin_ctz(nz_mask); nz_mask &= (nz_mask - 1u);
                                const float h = clamped_relu2_scalar(o_blk[j], cur_clamp_);
                                if (h > 0.0f) { cp_buf[n_act] = g0_w2_cp + static_cast<size_t>(k0+j)*col_p_stride; h_buf[n_act] = h*wt; ++n_act; }
                            }
                            int i = 0;
                            for (; i + 3 < n_act; i += 4) nc_mxfp4_col_axpy_b4_deint_sf_avx2_impl(cp_buf+i, blk_sf_de6.data(), h_buf+i, lbase, H);
                            if (i + 1 < n_act) { nc_mxfp4_col_axpy_b2_deint_sf_avx2_impl(cp_buf[i], cp_buf[i+1], blk_sf_de6.data(), h_buf[i], h_buf[i+1], lbase, H); i += 2; }
                            if (i < n_act) nc_mxfp4_col_axpy_deint_sf_avx2_impl(cp_buf[i], blk_sf_de6.data(), h_buf[i], lbase, H);
                        } else {
                            float o_blk[32 * 8];
                            if (use_q8_p6) {
                                const NcCpuActQ8_1* act_ptrs[8];
                                for (int m = 0; m < cnt; ++m) act_ptrs[m] = kq_x_q8_de_.data() + static_cast<size_t>(grp.token_idx[m]) * kq_per_H;
                                nc_mxfp4_w1_block32_q8_deint_avx2_impl(wp, w1_pstride, ws, w1_sstride, act_ptrs, cnt, H, o_blk, 8, (si == 0) ? w1_prefetch_mode_ : 0);
                            } else if (use_q16_p6) {
                                const NcCpuActQ16* q_ptrs[8];
                                for (int m = 0; m < cnt; ++m) q_ptrs[m] = q16_x_de_.data() + static_cast<size_t>(grp.token_idx[m]) * kq_per_H;
                                nc_mxfp4_w1_block32_q16_deint_avx2_impl(wp, w1_pstride, ws, w1_sstride, q_ptrs, cnt, H, o_blk, 8, (si == 0) ? w1_prefetch_mode_ : 0);
                            } else {
                                const float* x_ptrs[8];
                                for (int m = 0; m < cnt; ++m) x_ptrs[m] = x_de_buf_.data() + static_cast<size_t>(grp.token_idx[m]) * H;
                                nc_mxfp4_w1_block32_f32_deint_avx2_impl(wp, w1_pstride, ws, w1_sstride, x_ptrs, cnt, H, o_blk, 8, (si == 0) ? w1_prefetch_mode_ : 0);
                            }
                            uint32_t tok_mask[8] = {}, any_mask = 0u;
                            for (int m = 0; m < cnt; ++m) {
                                uint32_t mk = 0u;
                                for (int j = 0; j < 32; ++j) if (o_blk[j*8+m] > 0.0f) mk |= (1u << j);
                                tok_mask[m] = mk; any_mask |= mk;
                            }
                            if (any_mask == 0u) continue;
                            if (!blk_s_ready) { nc_deinterleave_u8_to_f32_block32_avx2_impl(w2_blk_s, blk_sf_de6.data(), H); blk_s_ready = true; }
                            for (int m = 0; m < cnt; ++m) {
                                uint32_t mk = tok_mask[m]; if (mk == 0u) continue;
                                const float wt = grp.weight[m];
                                float* dst_de = lbase + static_cast<size_t>(m) * H;
                                const uint8_t* cp_buf[32]; float h_buf[32]; int n_act = 0;
                                while (mk != 0u) {
                                    const int j = __builtin_ctz(mk); mk &= (mk - 1u);
                                    const float h = clamped_relu2_scalar(o_blk[j*8+m], cur_clamp_);
                                    if (h > 0.0f) { cp_buf[n_act] = g0_w2_cp + static_cast<size_t>(k0+j)*col_p_stride; h_buf[n_act] = h*wt; ++n_act; }
                                }
                                int i = 0;
                                for (; i + 3 < n_act; i += 4) nc_mxfp4_col_axpy_b4_deint_sf_avx2_impl(cp_buf+i, blk_sf_de6.data(), h_buf+i, dst_de, H);
                                if (i + 1 < n_act) { nc_mxfp4_col_axpy_b2_deint_sf_avx2_impl(cp_buf[i], cp_buf[i+1], blk_sf_de6.data(), h_buf[i], h_buf[i+1], dst_de, H); i += 2; }
                                if (i < n_act) nc_mxfp4_col_axpy_deint_sf_avx2_impl(cp_buf[i], blk_sf_de6.data(), h_buf[i], dst_de, H);
                            }
                        }
                    }
                }
                for (int si = 0; si < n_sub; ++si) {
                    const auto& grp = cur_groups_[g_s + si];
                    float* lbase = local_out.data() + static_cast<size_t>(sub_off[si]) * H;
                    for (int m = 0; m < grp.count; ++m) {
                        scatter_add_p6(lbase + static_cast<size_t>(m) * H, grp.token_idx[m]);
                    }
                }
                continue;
            }
            for (int g_i = g_s; g_i < g_e; ++g_i) {
            const auto& grp = cur_groups_[g_i];
            const bool use_altf = (numa_shard_ && grp.alt_node >= 0 && grp.w1_packed_alt != nullptr && my_nd6 == grp.alt_node);
            const uint8_t* gf_w1_p = use_altf ? grp.w1_packed_alt : grp.w1_packed;
            const uint8_t* gf_w1_s = use_altf ? grp.w1_scale_alt  : grp.w1_scale;
            const uint8_t* gf_w2_cp = (use_altf && grp.w2_col_packed_alt) ? grp.w2_col_packed_alt : grp.w2_col_packed;
            const uint8_t* gf_w2_cs = (use_altf && grp.w2_col_scale_alt)  ? grp.w2_col_scale_alt  : grp.w2_col_scale;
            const int cnt = grp.count;
            std::memset(local_out.data(), 0, static_cast<size_t>(cnt) * static_cast<size_t>(H) * sizeof(float));
            if (cnt == 1) {
                const NcCpuActQ8_1* act = use_q8_p6 ? (kq_x_q8_.data() + static_cast<size_t>(grp.token_idx[0]) * kq_per_H) : nullptr;
                const float* xf = cur_latent_all_ + static_cast<size_t>(grp.token_idx[0]) * H;
                float* dst = local_out.data();
                const float wt = grp.weight[0];
                for (int b = 0; b < blocks_per_grp; ++b) {
                    const int k0 = b << 5;
                    const uint8_t* w2_blk_s = gf_w2_cs + static_cast<size_t>(b) * H;
                    for (int r = k0; r < k0 + 32; r += 4) {
                        float o4[4];
                        if (!use_q8_p6) nc_mxfp4_gemv_4rows_avx2_impl(gf_w1_p + static_cast<size_t>(r) * w1_pstride, w1_pstride, gf_w1_s + static_cast<size_t>(r) * w1_sstride, w1_sstride, xf, H, o4);
                        else nc_mxfp4_gemv_4rows_q8_avx2_impl(
                            gf_w1_p + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                            gf_w1_s  + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                            act, H, o4);
                        for (int j = 0; j < 4; ++j) {
                            const float h = clamped_relu2_scalar(o4[j], cur_clamp_);
                            if (h > 0.0f) {
                                nc_mxfp4_col_axpy_avx2_impl(
                                    gf_w2_cp + static_cast<size_t>(r + j) * col_p_stride,
                                    w2_blk_s, h * wt, dst, H);
                            }
                        }
                    }
                }
            } else {
                const NcCpuActQ8_1* act_ptrs[8];
                const float* x_ptrs[8];
                float* local_ptrs[8];
                for (int m = 0; m < cnt; ++m) {
                    if (use_q8_p6) act_ptrs[m] = kq_x_q8_.data() + static_cast<size_t>(grp.token_idx[m]) * kq_per_H;
                    x_ptrs[m] = cur_latent_all_ + static_cast<size_t>(grp.token_idx[m]) * H;
                    local_ptrs[m] = local_out.data() + static_cast<size_t>(m) * H;
                }
                float om0[8], om1[8];
                for (int b = 0; b < blocks_per_grp; ++b) {
                    const int k0 = b << 5;
                    const uint8_t* w2_blk_s = gf_w2_cs + static_cast<size_t>(b) * H;
                    for (int r = k0; r < k0 + 32; r += 2) {
                        if (use_q8_p6) {
                            nc_mxfp4_2rows_multi_tok_q8_avx2_impl(
                                gf_w1_p + static_cast<size_t>(r)     * w1_pstride,
                                gf_w1_s  + static_cast<size_t>(r)     * w1_sstride,
                                gf_w1_p + static_cast<size_t>(r + 1) * w1_pstride,
                                gf_w1_s  + static_cast<size_t>(r + 1) * w1_sstride,
                                act_ptrs, cnt, H, om0, om1);
                        } else {
                            nc_mxfp4_row_multi_tok_avx2_impl(
                                gf_w1_p + static_cast<size_t>(r)     * w1_pstride,
                                gf_w1_s  + static_cast<size_t>(r)     * w1_sstride,
                                x_ptrs, cnt, H, om0);
                            nc_mxfp4_row_multi_tok_avx2_impl(
                                gf_w1_p + static_cast<size_t>(r + 1) * w1_pstride,
                                gf_w1_s  + static_cast<size_t>(r + 1) * w1_sstride,
                                x_ptrs, cnt, H, om1);
                        }
                        auto emit_col = [&](int col_k, const float* vals) {
                            float h_act[8];
                            float* dst_ptrs[8];
                            int n_act = 0;
                            for (int m = 0; m < cnt; ++m) {
                                const float h = clamped_relu2_scalar(vals[m], cur_clamp_);
                                if (h > 0.0f) {
                                    h_act[n_act] = h * grp.weight[m];
                                    dst_ptrs[n_act] = local_ptrs[m];
                                    ++n_act;
                                }
                            }
                            if (n_act == 1) {
                                nc_mxfp4_col_axpy_avx2_impl(
                                    gf_w2_cp + static_cast<size_t>(col_k) * col_p_stride,
                                    w2_blk_s, h_act[0], dst_ptrs[0], H);
                            } else if (n_act > 1) {
                                nc_mxfp4_col_axpy_multi_avx2_impl(
                                    gf_w2_cp + static_cast<size_t>(col_k) * col_p_stride,
                                    w2_blk_s, h_act, dst_ptrs, n_act, H);
                            }
                        };
                        emit_col(r, om0);
                        emit_col(r + 1, om1);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                float* dst = my_out + static_cast<size_t>(grp.token_idx[m]) * H;
                const float* src = local_out.data() + static_cast<size_t>(m) * H;
                for (int d = 0; d < H; ++d) dst[d] += src[d];
            }
            }
        }
#endif
    } else {
        constexpr int TILE = 32;
        const int tiles_per_grp = (H + TILE - 1) / TILE;
        const int total_work = n_groups * tiles_per_grp;
        float* my_out = tls_out_.data() + static_cast<size_t>(tid) * static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H);
        bool my_zeroed = false;

        std::vector<float> rot_tmp;
        std::vector<strata::quant::sk::BlockQ8_1_G64> qi_tmp;
        std::vector<float> sk_tile_out;
        int cached_sk_grp = -1;

        while (true) {
            int w = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (w >= total_work) break;
            if (!my_zeroed) {
                std::memset(my_out, 0, static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H) * sizeof(float));
                tls_used_[static_cast<size_t>(tid)] = 1;
                my_zeroed = true;
            }
            int g_i = w / tiles_per_grp;
            int r0  = (w % tiles_per_grp) * TILE;
            int r1  = std::min(r0 + TILE, H);
            const auto& grp = cur_groups_[g_i];
            const int cnt = grp.count;
            const int ioff = grp_inter_off_[g_i];

            if (grp.fmt == ExpertFmt::MXFP4) {
#if defined(NC_HAVE_AVX2_TU)
                if (mxfp4_cpu_q8_enabled(use_avx2_)) {
                    const size_t kq_per_I = static_cast<size_t>(I >> 5);
                    if (cnt == 1) {
                        const NcCpuActQ8_1* act = kq_inter_q8_.data() + static_cast<size_t>(ioff) * kq_per_I;
                        float* dst = my_out + static_cast<size_t>(grp.token_idx[0]) * H;
                        const float wt = grp.weight[0];
                        int r = r0;
                        for (; r + 3 < r1; r += 4) {
                            float o4[4];
                            nc_mxfp4_gemv_4rows_q8_avx2_impl(
                                grp.w2_packed + static_cast<size_t>(r) * w2_pstride, w2_pstride,
                                grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, w2_sstride,
                                act, I, o4);
                            dst[r + 0] += o4[0] * wt;
                            dst[r + 1] += o4[1] * wt;
                            dst[r + 2] += o4[2] * wt;
                            dst[r + 3] += o4[3] * wt;
                        }
                        for (; r < r1; ++r) {
                            float v = 0.0f;
                            nc_mxfp4_row_multi_tok_q8_avx2_impl(
                                grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                                grp.w2_scale  + static_cast<size_t>(r) * w2_sstride,
                                &act, 1, I, &v);
                            dst[r] += v * wt;
                        }
                    } else {
                        const NcCpuActQ8_1* act_ptrs[8];
                        for (int m = 0; m < cnt; ++m) {
                            act_ptrs[m] = kq_inter_q8_.data() + static_cast<size_t>(ioff + m) * kq_per_I;
                        }
                        float om0[8], om1[8];
                        int r = r0;
                        for (; r + 1 < r1; r += 2) {
                            nc_mxfp4_2rows_multi_tok_q8_avx2_impl(
                                grp.w2_packed + static_cast<size_t>(r)     * w2_pstride,
                                grp.w2_scale  + static_cast<size_t>(r)     * w2_sstride,
                                grp.w2_packed + static_cast<size_t>(r + 1) * w2_pstride,
                                grp.w2_scale  + static_cast<size_t>(r + 1) * w2_sstride,
                                act_ptrs, cnt, I, om0, om1);
                            for (int m = 0; m < cnt; ++m) {
                                const float w = grp.weight[m];
                                const size_t idx = static_cast<size_t>(grp.token_idx[m]) * H + r;
                                my_out[idx + 0] += om0[m] * w;
                                my_out[idx + 1] += om1[m] * w;
                            }
                        }
                        for (; r < r1; ++r) {
                            nc_mxfp4_row_multi_tok_q8_avx2_impl(
                                grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                                grp.w2_scale  + static_cast<size_t>(r) * w2_sstride,
                                act_ptrs, cnt, I, om0);
                            for (int m = 0; m < cnt; ++m) {
                                my_out[static_cast<size_t>(grp.token_idx[m]) * H + r] += om0[m] * grp.weight[m];
                            }
                        }
                    }
                    continue;
                }
#endif
                if (cnt == 1) {
                    const float* x = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                    float* dst = my_out + static_cast<size_t>(grp.token_idx[0]) * H;
                    const float wt = grp.weight[0];
                    int r = r0;
                    for (; r + 3 < r1; r += 4) {
                        float o4[4];
                        mxfp4_gemv_4rows(
                            use_avx2_,
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride, w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, w2_sstride,
                            x, I, o4);
                        dst[r + 0] += o4[0] * wt;
                        dst[r + 1] += o4[1] * wt;
                        dst[r + 2] += o4[2] * wt;
                        dst[r + 3] += o4[3] * wt;
                    }
                    for (; r < r1; ++r) {
                        dst[r] += mxfp4_dot_f32_avx2(
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, x, I) * wt;
                    }
                } else {
                    const float* x_ptrs[8];
                    for (int m = 0; m < cnt; ++m) x_ptrs[m] = inter_buf_.data() + static_cast<size_t>(ioff + m) * I;
                    float om[8];
                    for (int r = r0; r < r1; ++r) {
                        mxfp4_row_multi_tok(
                            use_avx2_,
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride,
                            x_ptrs, cnt, I, om);
                        for (int m = 0; m < cnt; ++m) {
                            my_out[static_cast<size_t>(grp.token_idx[m]) * H + r] += om[m] * grp.weight[m];
                        }
                    }
                }
            } else if (grp.fmt == ExpertFmt::KQUANT) {
                const size_t rb = nc_qtype_row_bytes(grp.w2_qtype, I);
                const size_t kq_per_I = static_cast<size_t>(I >> 5);
                const NcCpuActQ8_1* act_ptrs[8];
                for (int m = 0; m < cnt; ++m) {
                    act_ptrs[m] = kq_inter_q8_.data() + static_cast<size_t>(ioff + m) * kq_per_I;
                }
                float om[8];
                for (int r = r0; r < r1; ++r) {
                    nc_kquant_row_multi_tok_cpu(grp.w2_qtype, grp.w2_packed + static_cast<size_t>(r) * rb, act_ptrs, cnt, I, om);
                    for (int m = 0; m < cnt; ++m) {
                        my_out[static_cast<size_t>(grp.token_idx[m]) * H + r] += om[m] * grp.weight[m];
                    }
                }
            } else {
                auto code = fmt_to_sk(grp.fmt);
                const size_t row_bytes = static_cast<size_t>(I / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(code);
                if (cached_sk_grp != g_i) {
                    rot_tmp.resize(static_cast<size_t>(I));
                    qi_tmp.resize(static_cast<size_t>(cnt) * q8_per_I);
                    for (int m = 0; m < cnt; ++m) {
                        const float* xm = inter_buf_.data() + static_cast<size_t>(ioff + m) * I;
                        strata::quant::sk::fwht64_f32(xm, rot_tmp.data(), static_cast<size_t>(I));
                        strata::quant::sk::quantize_q8_1_g64(rot_tmp.data(), qi_tmp.data() + static_cast<size_t>(m) * q8_per_I, static_cast<size_t>(I));
                    }
                    cached_sk_grp = g_i;
                }
                const int nrows = r1 - r0;
                if (cnt == 1) {
                    float* dst = my_out + static_cast<size_t>(grp.token_idx[0]) * H;
                    const float wt = grp.weight[0];
                    for (int r = r0; r < r1; ++r) {
                        float v = strata::quant::sk::dot_sk_q8_1_row(
                            grp.w2_packed + static_cast<size_t>(r) * row_bytes, code, qi_tmp.data(), static_cast<size_t>(I));
                        dst[r] += v * wt;
                    }
                } else {
                    sk_tile_out.resize(static_cast<size_t>(cnt) * static_cast<size_t>(nrows));
                    strata::quant::sk::gemm_sk_q8_1(
                        grp.w2_packed + static_cast<size_t>(r0) * row_bytes,
                        code, qi_tmp.data(), sk_tile_out.data(),
                        static_cast<size_t>(nrows), static_cast<size_t>(I), static_cast<size_t>(cnt));
                    for (int m = 0; m < cnt; ++m) {
                        float* dst = my_out + static_cast<size_t>(grp.token_idx[m]) * H + r0;
                        const float* src = sk_tile_out.data() + static_cast<size_t>(m) * nrows;
                        const float wt = grp.weight[m];
                        for (int j = 0; j < nrows; ++j) dst[j] += src[j] * wt;
                    }
                }
            }
        }
    }
}

void CpuMxfp4Pool::run_groups(const CpuExpertGroup* groups, int n_groups,
                              const float* latent_in_all, float* out_accum, int n_tokens,
                              int latent_dim, int inter_dim, float clamp_scale, bool out_already_zeroed) {
    if (n_groups <= 0) return;
    cur_out_already_zeroed_ = out_already_zeroed;
    cur_groups_ = groups;
    cur_n_groups_ = n_groups;
    cur_latent_all_ = latent_in_all;
    cur_out_ = out_accum;
    cur_n_tokens_ = n_tokens;
    cur_latent_dim_ = latent_dim;
    cur_inter_dim_ = inter_dim;
    cur_clamp_ = clamp_scale;

    grp_inter_off_.resize(static_cast<size_t>(n_groups));
    int total_toks = 0;
    has_sk_groups_ = false;
    has_kq_groups_ = false;
    const bool use_mxfp4_q8 = mxfp4_cpu_q8_enabled(use_avx2_);
    static const bool f32_sparse_w2 = [] {
        const char* v = std::getenv("STRATA_NC_F32_SPARSE_W2");
        return v ? (std::atoi(v) != 0) : true;
    }();
    bool can_fused_sparse = (use_mxfp4_q8 || f32_sparse_w2) && use_avx2_ && ((inter_dim & 31) == 0) && ((latent_dim & 31) == 0);
    for (int g = 0; g < n_groups; ++g) {
        grp_inter_off_[static_cast<size_t>(g)] = total_toks;
        total_toks += groups[g].count;
        if (groups[g].fmt == ExpertFmt::KQUANT) { has_kq_groups_ = true; can_fused_sparse = false; }
        else if (groups[g].fmt == ExpertFmt::MXFP4) {
            if (use_mxfp4_q8) has_kq_groups_ = true;
            if (groups[g].w2_col_packed == nullptr || groups[g].w2_col_scale == nullptr) can_fused_sparse = false;
        }
        else { has_sk_groups_ = true; can_fused_sparse = false; }
    }
    cur_total_group_toks_ = total_toks;

    if (has_sk_groups_) {
        const size_t q8_per_H = static_cast<size_t>(latent_dim >> 6);
        sk_x_q8_.resize(static_cast<size_t>(n_tokens) * q8_per_H);
        std::vector<float> rot(static_cast<size_t>(latent_dim));
        for (int t = 0; t < n_tokens; ++t) {
            strata::quant::sk::fwht64_f32(latent_in_all + static_cast<size_t>(t) * latent_dim, rot.data(), static_cast<size_t>(latent_dim));
            strata::quant::sk::quantize_q8_1_g64(rot.data(), sk_x_q8_.data() + static_cast<size_t>(t) * q8_per_H, static_cast<size_t>(latent_dim));
        }
    }
    if (has_kq_groups_) {
        const size_t kq_per_H = static_cast<size_t>(latent_dim >> 5);
        kq_x_q8_.resize(static_cast<size_t>(n_tokens) * kq_per_H);
        if (!can_fused_sparse) {
            const size_t kq_per_I = static_cast<size_t>(inter_dim >> 5);
            const size_t need_ki = static_cast<size_t>(total_toks) * kq_per_I;
            if (kq_inter_q8_.size() < need_ki) kq_inter_q8_.resize(need_ki);
        }
    }

    if (!can_fused_sparse) {
        const size_t need_inter = static_cast<size_t>(total_toks) * static_cast<size_t>(inter_dim);
        if (inter_buf_.size() < need_inter) inter_buf_.resize(need_inter);
    }
    cas_active_this_call_ = false;
#if defined(NC_HAVE_AVX2_TU)
    if (w1_cascade_ && can_fused_sparse && use_avx2_ && n_tokens <= 16 && ((latent_dim & 127) == 0)) {
        bool any_cas = false;
        for (int g = 0; g < n_groups; ++g) {
            if (groups[g].count >= 1 && groups[g].count <= 3 && groups[g].w1_cas_hi != nullptr) { any_cas = true; break; }
        }
        if (any_cas) {
            cas_active_this_call_ = true;
            if ((int)cas_acts_.size() < n_tokens) cas_acts_.resize(static_cast<size_t>(n_tokens));
            const int nb = latent_dim >> 5;
            for (int t = 0; t < n_tokens; ++t) {
                CasAct& A = cas_acts_[static_cast<size_t>(t)];
                const float* xf = latent_in_all + static_cast<size_t>(t) * latent_dim;
                A.x_q8.resize(static_cast<size_t>(latent_dim));
                A.x_sum4_blk.resize(static_cast<size_t>(nb));
                A.x_hi.resize(static_cast<size_t>(latent_dim));
                A.x_lo.resize(static_cast<size_t>(latent_dim));
                A.xd16.resize(static_cast<size_t>(nb));
                A.xsum16.resize(static_cast<size_t>(nb));
                float amax = 0.0f, x2 = 0.0f;
                for (int j = 0; j < latent_dim; ++j) {
                    const float v = xf[j];
                    const float av = v < 0.0f ? -v : v;
                    if (av > amax) amax = av;
                    x2 += v * v;
                }
                A.x_rms = std::sqrt(x2 / static_cast<float>(latent_dim));
                A.xd8 = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                const float inv8 = (A.xd8 > 0.0f) ? (1.0f / A.xd8) : 0.0f;
                int32_t xs8 = 0;
                for (int b = 0; b < nb; ++b) {
                    int32_t bs8 = 0;
                    const int j0 = b << 5;
                    for (int j = 0; j < 32; ++j) {
                        int q = static_cast<int>(std::lrintf(xf[j0 + j] * inv8));
                        if (q < -127) q = -127;
                        if (q > 127) q = 127;
                        A.x_q8[static_cast<size_t>(j0 + j)] = static_cast<int8_t>(q);
                        bs8 += q;
                    }
                    A.x_sum4_blk[static_cast<size_t>(b)] = 4 * bs8;
                    xs8 += bs8;
                }
                A.x_sum4 = 4 * xs8;
                for (int b = 0; b < nb; ++b) {
                    const float* xb = xf + static_cast<size_t>(b << 5);
                    float bm = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        const float av = xb[j] < 0.0f ? -xb[j] : xb[j];
                        if (av > bm) bm = av;
                    }
                    const float d16 = (bm > 0.0f) ? (bm / 32767.0f) : 0.0f;
                    const float inv16 = (d16 > 0.0f) ? (1.0f / d16) : 0.0f;
                    A.xd16[static_cast<size_t>(b)] = d16;
                    int32_t sh = 0;
                    for (int j = 0; j < 32; ++j) {
                        int q = static_cast<int>(std::lrintf(xb[j] * inv16));
                        if (q < -32767) q = -32767;
                        if (q > 32767) q = 32767;
                        const int16_t qs = static_cast<int16_t>(q);
                        A.x_lo[static_cast<size_t>((b << 5) + j)] = static_cast<uint8_t>(static_cast<uint16_t>(qs) & 0xFFu);
                        A.x_hi[static_cast<size_t>((b << 5) + j)] = static_cast<int8_t>(qs >> 8);
                        sh += static_cast<int32_t>(static_cast<int8_t>(qs >> 8));
                    }
                    A.xsum16[static_cast<size_t>(b)] = 12 * 256 * sh;
                }
            }
            if (w1_cascade_stats_) {
                const uint64_t cc = cas_calls_.fetch_add(1, std::memory_order_relaxed) + 1;
                if ((cc % 1000ULL) == 0ULL) {
                    const uint64_t tot = cas_rows_total_.load(std::memory_order_relaxed);
                    const uint64_t fet = cas_rows_fetched_.load(std::memory_order_relaxed);
                    if (tot > 0) {
                        const double fp = 100.0 * (double)fet / (double)tot;
                        const double avg_b = 216.0 + ((double)fet / (double)tot) * 192.0;
                        std::fprintf(stderr, "[nc_cpu] W1_CASCADE @%llu calls: z=%.2f fetched=%.2f%% avg=%.1f/408B (%.2fx)\n",
                                     (unsigned long long)cc, w1_cascade_z_, fp, avg_b, 408.0 / avg_b);
                    }
                }
            }
        }
    }
#endif
    const bool p6_sock_reduce_on = nc_pf_sock_reduce_enabled() && (n_tokens > 16) && can_fused_sparse &&
                                   fast_avx2_ && use_avx2_ && ((latent_dim & 31) == 0);
    if (!p6_sock_reduce_on) {
        const size_t need_tls = static_cast<size_t>(num_threads_) * static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim);
        if (tls_out_.size() < need_tls) tls_out_.resize(need_tls);
        tls_used_.assign(static_cast<size_t>(num_threads_), 0);
    }

    auto run_phase = [&](int ph) {
        phase_.store(ph, std::memory_order_relaxed);
        next_work_.store(0, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_release);
        if (num_threads_ > 1) {
            epoch_.fetch_add(1, std::memory_order_seq_cst);
            if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(worker_mu_);
                worker_cv_.notify_all();
            }
        }
        run_single_range(0);
        while (done_count_.load(std::memory_order_acquire) < num_threads_ - 1) {
            cpu_relax();
        }
    };

    sock_reduce_on_ = false;
    if (has_kq_groups_ && n_tokens >= 64 && num_threads_ > 1) {
        run_phase(4);
    } else if (has_kq_groups_) {
        const size_t kq_per_H = static_cast<size_t>(latent_dim >> 5);
        for (int t = 0; t < n_tokens; ++t) {
            nc_quant_f32_to_q8_1_cpu(latent_in_all + static_cast<size_t>(t) * latent_dim,
                                     kq_x_q8_.data() + static_cast<size_t>(t) * kq_per_H, latent_dim);
        }
    }
#if defined(NC_HAVE_AVX2_TU)
    if (fast_avx2_ && use_avx2_ && can_fused_sparse && ((latent_dim & 31) == 0)) {
        if (use_mxfp4_q8) {
            const size_t kq_per_H = static_cast<size_t>(latent_dim >> 5);
            const size_t need = static_cast<size_t>(n_tokens) * kq_per_H;
            if (kq_x_q8_de_.size() < need) kq_x_q8_de_.resize(need);
            for (int t = 0; t < n_tokens; ++t) {
                nc_deinterleave_q8_avx2_impl(
                    kq_x_q8_.data() + static_cast<size_t>(t) * kq_per_H,
                    kq_x_q8_de_.data() + static_cast<size_t>(t) * kq_per_H, latent_dim);
            }
        } else {
            const size_t need = static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim);
            if (x_de_buf_.size() < need) x_de_buf_.resize(need);
            const bool do_q16 = cpu_q16_ && !(nc_pf_skip_q16_enabled() && n_tokens > 16);
            const bool do_b2 = do_q16 && q16_maddubs_ && ((latent_dim & 63) == 0) && n_tokens <= 2048;
            if (do_q16) {
                const size_t q16_per_H = static_cast<size_t>(latent_dim >> 5);
                if (q16_x_de_.size() < static_cast<size_t>(n_tokens) * q16_per_H)
                    q16_x_de_.resize(static_cast<size_t>(n_tokens) * q16_per_H);
            }
            if (do_b2) {
                const size_t nb2_per_H = static_cast<size_t>(latent_dim >> 6);
                if (q16_b2_x_de_.size() < static_cast<size_t>(n_tokens) * nb2_per_H)
                    q16_b2_x_de_.resize(static_cast<size_t>(n_tokens) * nb2_per_H);
            }
            if (nc_pf_prep_par_enabled() && n_tokens >= 64 && num_threads_ > 1) {
                prep_do_q16_ = do_q16;
                prep_do_b2_ = do_b2;
                run_phase(8);
                q16_b2_toks_ = do_b2 ? n_tokens : 0;
            } else {
                for (int t = 0; t < n_tokens; ++t) {
                    nc_deinterleave_f32_avx2_impl(
                        latent_in_all + static_cast<size_t>(t) * latent_dim,
                        x_de_buf_.data() + static_cast<size_t>(t) * latent_dim, latent_dim);
                }
                if (do_q16) {
                    const size_t q16_per_H = static_cast<size_t>(latent_dim >> 5);
                    for (int t = 0; t < n_tokens; ++t) {
                        nc_quant_f32_deint_to_q16_avx2_impl(
                            x_de_buf_.data() + static_cast<size_t>(t) * latent_dim,
                            q16_x_de_.data() + static_cast<size_t>(t) * q16_per_H, latent_dim);
                    }
                    if (do_b2) {
                        const size_t nb2_per_H = static_cast<size_t>(latent_dim >> 6);
                        for (int t = 0; t < n_tokens; ++t) {
                            nc_pack_q16_to_b2_pairs_avx2_impl(
                                q16_x_de_.data() + static_cast<size_t>(t) * q16_per_H,
                                q16_b2_x_de_.data() + static_cast<size_t>(t) * nb2_per_H, latent_dim);
                        }
                        q16_b2_toks_ = n_tokens;
                    } else {
                        q16_b2_toks_ = 0;
                    }
                } else {
                    q16_b2_toks_ = 0;
                }
            }
        }
    }
#endif

    if (can_fused_sparse) {
        static const int blk_chk_rg = [] {
            const char* v = std::getenv("STRATA_NC_BLK_CHUNK");
            int c = v ? std::atoi(v) : 2;
            return (c < 1) ? 1 : (c > 16 ? 16 : c);
        }();
        const bool has_rep_rg = (n_groups > 0 && cur_groups_[0].alt_node >= 0 && cur_groups_[0].w1_packed_alt != nullptr);
        if (!has_rep_rg && numa_shard_ && n_groups > 0 && cur_groups_[0].numa_node >= 0) {
            node_work_[0].clear(); node_work_[1].clear();
            node_groups_[0].clear(); node_groups_[1].clear();
            const int bpg = inter_dim >> 5;
            const int cpg = (bpg + blk_chk_rg - 1) / blk_chk_rg;
            static const bool sort_work = [] {
                const char* v = std::getenv("STRATA_NC_SORT_WORK");
                return v ? (std::atoi(v) != 0) : false;
            }();
            if (sort_work) {
                for (int pass = 0; pass < 2; ++pass) {
                    for (int g_i = 0; g_i < n_groups; ++g_i) {
                        const bool heavy = (cur_groups_[g_i].count >= 2);
                        if ((pass == 0) != heavy) continue;
                        int nd = (cur_groups_[g_i].numa_node == 0) ? 0 : 1;
                        node_groups_[nd].push_back(g_i);
                        for (int c_i = 0; c_i < cpg; ++c_i) {
                            int bs = c_i * blk_chk_rg;
                            int be = std::min(bs + blk_chk_rg, bpg);
                            node_work_[nd].push_back({g_i, bs, be});
                        }
                    }
                }
            } else {
                for (int g_i = 0; g_i < n_groups; ++g_i) {
                    int nd = (cur_groups_[g_i].numa_node == 0) ? 0 : 1;
                    node_groups_[nd].push_back(g_i);
                    for (int c_i = 0; c_i < cpg; ++c_i) {
                        int bs = c_i * blk_chk_rg;
                        int be = std::min(bs + blk_chk_rg, bpg);
                        node_work_[nd].push_back({g_i, bs, be});
                    }
                }
            }
            if (p5_lpt_ && !sort_work) {
                for (int nd = 0; nd < 2; ++nd) {
                    if (node_work_[nd].size() > 1) {
                        std::sort(node_work_[nd].begin(), node_work_[nd].end(),
                                  [&](const NumaWorkItem& a, const NumaWorkItem& b) {
                                      const int ca = cur_groups_[a.g_i].count;
                                      const int cb = cur_groups_[b.g_i].count;
                                      if (ca != cb) return ca > cb;
                                      if (a.g_i != b.g_i) return a.g_i < b.g_i;
                                      return a.b_start < b.b_start;
                                  });
                    }
                }
            }
            next_work_n_[0].v.store(0, std::memory_order_relaxed);
            next_work_n_[1].v.store(0, std::memory_order_relaxed);
        }
        if (n_tokens > 16) {
            p6_ranges_[0].clear(); p6_ranges_[1].clear(); p6_ranges_all_.clear();
            const bool use_ns_rg = !has_rep_rg && numa_shard_ && n_groups > 0 && cur_groups_[0].numa_node >= 0;
            int g = 0;
            while (g < n_groups) {
                const uint8_t* w1p = cur_groups_[g].w1_packed;
                const uint8_t* w2p = cur_groups_[g].w2_col_packed;
                const int8_t nd = cur_groups_[g].numa_node;
                int ge = g + 1;
                int tot_m = cur_groups_[g].count;
                // Coalesce up to 64 tokens of the same expert so W1 (1.67 MB) is read from DDR4 ONCE!
                const int p6_cap = nc_p6_max_m();
                while (ge < n_groups &&
                       cur_groups_[ge].w1_packed == w1p &&
                       cur_groups_[ge].w2_col_packed == w2p &&
                       cur_groups_[ge].numa_node == nd &&
                       tot_m + cur_groups_[ge].count <= p6_cap) {
                    tot_m += cur_groups_[ge].count;
                    ++ge;
                }
                if (use_ns_rg) p6_ranges_[(nd == 0) ? 0 : 1].push_back({g, ge});
                else p6_ranges_all_.push_back({g, ge});
                g = ge;
            }
            static const bool p6_lpt = [] {
                const char* v = std::getenv("STRATA_NC_P6_LPT");
                return v ? (std::atoi(v) != 0) : true;
            }();
            if (p6_lpt) {
                auto sort_lpt = [&](std::vector<std::pair<int, int>>& qr) {
                    if (qr.size() <= 1) return;
                    std::sort(qr.begin(), qr.end(), [&](const std::pair<int, int>& a, const std::pair<int, int>& b) {
                        int ma = 0, mb = 0;
                        for (int k = a.first; k < a.second; ++k) ma += cur_groups_[k].count;
                        for (int k = b.first; k < b.second; ++k) mb += cur_groups_[k].count;
                        return (ma != mb) ? (ma > mb) : (a.first < b.first);
                    });
                };
                if (use_ns_rg) { sort_lpt(p6_ranges_[0]); sort_lpt(p6_ranges_[1]); }
                else sort_lpt(p6_ranges_all_);
            }
            if (use_ns_rg) {
                next_work_n_[0].v.store(0, std::memory_order_relaxed);
                next_work_n_[1].v.store(0, std::memory_order_relaxed);
            }
        }
        if (has_rep_rg && numa_shard_ && numa_2lvl_) {
            const uint32_t tot_2lvl = (n_tokens <= 16) ? static_cast<uint32_t>(n_groups)
                                                       : static_cast<uint32_t>(p6_ranges_all_.size());
            rep_head_tail_.v.store(static_cast<uint64_t>(tot_2lvl) << 32, std::memory_order_relaxed);
            sock_cursor_[0].v.store(static_cast<uint64_t>(0x7FFFFFFEu) << 32, std::memory_order_relaxed);
            sock_cursor_[1].v.store(static_cast<uint64_t>(0x7FFFFFFEu) << 32, std::memory_order_relaxed);
            sock_claiming_[0].v.store(0, std::memory_order_relaxed);
            sock_claiming_[1].v.store(0, std::memory_order_relaxed);
        }
        const size_t out_elems_p5 = static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim);
        g_p6_sock_reduce_active = false;
        if (p6_sock_reduce_on) {
            g_p6_n_sock_bufs = (numa_shard_ && sock_thr_total_[0] > 0 && sock_thr_total_[1] > 0) ? 2 : 1;
            for (int nd = 0; nd < g_p6_n_sock_bufs; ++nd) {
                if (sock_out_[nd].size() < out_elems_p5) sock_out_[nd].resize(out_elems_p5);
                g_p6_tok_zeroed[nd].assign(static_cast<size_t>(n_tokens), 0);
            }
            g_p6_sock_reduce_active = true;
        } else if (n_tokens <= 16 && numa_shard_ && num_threads_ >= 4 &&
                   sock_thr_total_[0] > 0 && sock_thr_total_[1] > 0 && out_elems_p5 <= 65536u) {
            if (sock_out_[0].size() < out_elems_p5) sock_out_[0].resize(out_elems_p5);
            if (sock_out_[1].size() < out_elems_p5) sock_out_[1].resize(out_elems_p5);
            sock_done_p5_[0].v.store(0, std::memory_order_relaxed);
            sock_done_p5_[1].v.store(0, std::memory_order_relaxed);
            sock_buf_used_[0] = false;
            sock_buf_used_[1] = false;
            sock_reduce_on_ = true;
        }
        run_phase((n_tokens <= 16) ? 5 : 6);
    } else {
        run_phase(0);
        static const bool sparsity_stat = (std::getenv("STRATA_NC_CPU_SPARSITY_STAT") != nullptr);
        if (sparsity_stat && total_toks > 0) {
            static std::atomic<uint64_t> st_tot{0}, st_zero{0}, st_blk_tot{0}, st_blk_zero{0}, st_calls{0};
            uint64_t z = 0, bt = 0, bz = 0;
            for (int i = 0; i < total_toks; ++i) {
                const float* ip = inter_buf_.data() + static_cast<size_t>(i) * inter_dim;
                for (int k = 0; k < inter_dim; k += 32) {
                    int nz = 0;
                    for (int j = 0; j < 32; ++j) {
                        if (ip[k + j] == 0.0f) ++z;
                        else nz = 1;
                    }
                    ++bt;
                    if (!nz) ++bz;
                }
            }
            st_tot.fetch_add((uint64_t)total_toks * (uint64_t)inter_dim, std::memory_order_relaxed);
            st_zero.fetch_add(z, std::memory_order_relaxed);
            st_blk_tot.fetch_add(bt, std::memory_order_relaxed);
            st_blk_zero.fetch_add(bz, std::memory_order_relaxed);
            uint64_t c = st_calls.fetch_add(1, std::memory_order_relaxed) + 1;
            if ((c % 500) == 0) {
                uint64_t t_e = st_tot.load(std::memory_order_relaxed);
                uint64_t z_e = st_zero.load(std::memory_order_relaxed);
                uint64_t t_b = st_blk_tot.load(std::memory_order_relaxed);
                uint64_t z_b = st_blk_zero.load(std::memory_order_relaxed);
                std::fprintf(stderr, "[nc-sparsity] calls=%llu elem_zero=%.2f%% blk32_zero=%.2f%%\n",
                             (unsigned long long)c, 100.0 * z_e / std::max<uint64_t>(1, t_e),
                             100.0 * z_b / std::max<uint64_t>(1, t_b));
            }
        }
        if (has_kq_groups_) {
            if (total_toks >= 4 && num_threads_ > 1) {
                run_phase(2);
            } else {
                const size_t kq_per_I = static_cast<size_t>(inter_dim >> 5);
                for (int i = 0; i < total_toks; ++i) {
                    nc_quant_f32_to_q8_1_cpu(inter_buf_.data() + static_cast<size_t>(i) * inter_dim,
                                             kq_inter_q8_.data() + static_cast<size_t>(i) * kq_per_I, inter_dim);
                }
            }
        }
        run_phase(1);
    }

    const size_t out_elems = static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim);
    const size_t par_red_thresh = (single_barrier_reduce_ || fast_avx2_) ? 8192u : 2048u;
    if (!g_p6_sock_reduce_active && !cur_out_already_zeroed_) {
        std::memset(out_accum, 0, out_elems * sizeof(float));
        cur_out_already_zeroed_ = true;
    }
    if (g_p6_sock_reduce_active) {
#if defined(NC_HAVE_AVX2_TU)
        if (nc_pf_prep_par_enabled() && n_tokens >= 64 && num_threads_ > 1) {
            run_phase(9);
            g_p6_sock_reduce_active = false;
        } else
#endif
        {
        for (int nd = 0; nd < g_p6_n_sock_bufs; ++nd) {
            const float* sbase = sock_out_[nd].data();
            const uint8_t* zmap = g_p6_tok_zeroed[nd].data();
            for (int t = 0; t < n_tokens; ++t) {
                if (!zmap[static_cast<size_t>(t)]) continue;
#if defined(NC_HAVE_AVX2_TU)
                nc_reduce_add_f32_avx2_impl(
                    out_accum + static_cast<size_t>(t) * static_cast<size_t>(latent_dim),
                    sbase + static_cast<size_t>(t) * static_cast<size_t>(latent_dim),
                    static_cast<size_t>(latent_dim));
#else
                float* d = out_accum + static_cast<size_t>(t) * static_cast<size_t>(latent_dim);
                const float* s = sbase + static_cast<size_t>(t) * static_cast<size_t>(latent_dim);
                for (int i = 0; i < latent_dim; ++i) d[i] += s[i];
#endif
            }
        }
        g_p6_sock_reduce_active = false;
        }
    } else if (sock_reduce_on_) {
        for (int nd = 0; nd < 2; ++nd) {
            if (!sock_buf_used_[nd]) continue;
#if defined(NC_HAVE_AVX2_TU)
            if (use_avx2_) {
                nc_reduce_add_f32_avx2_impl(out_accum, sock_out_[nd].data(), out_elems);
                continue;
            }
#endif
            const float* src = sock_out_[nd].data();
            for (size_t i = 0; i < out_elems; ++i) out_accum[i] += src[i];
        }
    } else if (out_elems >= par_red_thresh && num_threads_ > 1) {
        run_phase(3);
    } else {
        for (int t = 0; t < num_threads_; ++t) {
            if (!tls_used_[static_cast<size_t>(t)]) continue;
            const float* src = tls_out_.data() + static_cast<size_t>(t) * out_elems;
#if defined(NC_HAVE_AVX2_TU)
            if (use_avx2_) {
                nc_reduce_add_f32_avx2_impl(out_accum, src, out_elems);
                continue;
            }
#endif
            for (size_t i = 0; i < out_elems; ++i) out_accum[i] += src[i];
        }
    }
}

void CpuMxfp4Pool::run_sparse_w2_only(const CpuSparseW2Job* jobs, int n_jobs,
                                      float* out_accum, int n_tokens,
                                      int latent_dim, int inter_dim,
                                      bool accumulate) {
    if (n_tokens <= 0 || latent_dim <= 0) return;
    const size_t out_elems = static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim);
    if (!accumulate) std::memset(out_accum, 0, out_elems * sizeof(float));
    if (n_jobs <= 0 || inter_dim <= 0) return;

    cur_w2_jobs_ = jobs;
    cur_n_w2_jobs_ = n_jobs;
    cur_out_ = out_accum;
    cur_n_tokens_ = n_tokens;
    cur_latent_dim_ = latent_dim;
    cur_inter_dim_ = inter_dim;

    const size_t need_tls = static_cast<size_t>(num_threads_) * out_elems;
    if (tls_out_.size() < need_tls) tls_out_.resize(need_tls);
    tls_used_.assign(static_cast<size_t>(num_threads_), 0);

    const int n_blks = (inter_dim + 31) >> 5;
    int chunks_per_job = (n_jobs * 4 >= num_threads_) ? 4 : std::min(n_blks, 8);
    if (chunks_per_job < 1) chunks_per_job = 1;
    int bpc = (n_blks + chunks_per_job - 1) / chunks_per_job;
    if (bpc > 32) { bpc = 32; chunks_per_job = (n_blks + bpc - 1) / bpc; }

    const bool has_w2_ns = numa_shard_ && jobs[0].numa_node >= 0 && jobs[0].alt_node < 0;
    node_work_[0].clear();
    node_work_[1].clear();
    for (int ji = 0; ji < n_jobs; ++ji) {
        const int nd = has_w2_ns ? ((jobs[ji].numa_node == 0) ? 0 : 1) : 0;
        for (int ci = 0; ci < chunks_per_job; ++ci) {
            const int b0 = ci * bpc;
            const int b1 = std::min(b0 + bpc, n_blks);
            if (b0 < b1) node_work_[nd].push_back({ji, b0, b1});
        }
    }
    next_work_n_[0].v.store(0, std::memory_order_relaxed);
    next_work_n_[1].v.store(0, std::memory_order_relaxed);

    auto run_phase = [&](int ph) {
        phase_.store(ph, std::memory_order_relaxed);
        next_work_.store(0, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_release);
        if (num_threads_ > 1) {
            epoch_.fetch_add(1, std::memory_order_seq_cst);
            if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(worker_mu_);
                worker_cv_.notify_all();
            }
        }
        run_single_range(0);
        if (num_threads_ > 1) {
            const int target = num_threads_ - 1;
            for (int spin = 0; done_count_.load(std::memory_order_acquire) < target; ++spin) {
                if (spin < 512) cpu_relax();
                else std::this_thread::yield();
            }
        }
    };
    run_phase(7);

    const size_t par_red_thresh = (single_barrier_reduce_ || fast_avx2_) ? 8192u : 2048u;
    if (out_elems >= par_red_thresh && num_threads_ > 1) {
        run_phase(3);
    } else {
        for (int t = 0; t < num_threads_; ++t) {
            if (!tls_used_[static_cast<size_t>(t)]) continue;
            const float* src = tls_out_.data() + static_cast<size_t>(t) * out_elems;
#if defined(NC_HAVE_AVX2_TU)
            if (use_avx2_) {
                nc_reduce_add_f32_avx2_impl(out_accum, src, out_elems);
                continue;
            }
#endif
            for (size_t i = 0; i < out_elems; ++i) out_accum[i] += src[i];
        }
    }
}

void CpuMxfp4Pool::run_tasks(const CpuExpertTask* tasks, int n_tasks,
                             float* out_accum, int n_tokens,
                             int latent_dim, int inter_dim, float clamp_scale) {
    if (n_tasks <= 0) return;
    std::vector<CpuExpertGroup> grps(static_cast<size_t>(n_tasks));
    std::vector<float> lat(static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim), 0.0f);
    for (int i = 0; i < n_tasks; ++i) {
        std::memcpy(lat.data() + static_cast<size_t>(tasks[i].token_idx) * latent_dim, tasks[i].latent_in, static_cast<size_t>(latent_dim) * 4);
        grps[static_cast<size_t>(i)].fmt = ExpertFmt::MXFP4;
        grps[static_cast<size_t>(i)].w1_packed = tasks[i].w1_packed;
        grps[static_cast<size_t>(i)].w1_scale  = tasks[i].w1_scale;
        grps[static_cast<size_t>(i)].w2_packed = tasks[i].w2_packed;
        grps[static_cast<size_t>(i)].w2_scale  = tasks[i].w2_scale;
        grps[static_cast<size_t>(i)].count = 1;
        grps[static_cast<size_t>(i)].token_idx[0] = tasks[i].token_idx;
        grps[static_cast<size_t>(i)].weight[0] = tasks[i].weight;
    }
    run_groups(grps.data(), n_tasks, lat.data(), out_accum, n_tokens, latent_dim, inter_dim, clamp_scale);
}


void nc_mxfp4_repack_w1_cascade_row(const uint8_t* pb, const uint8_t* sb, int H,
                                    uint8_t* p_hi, uint8_t* p_lo, uint8_t* p_sc,
                                    float* alpha, float* sigma) noexcept {
    static const float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    static const int8_t kCInt[4] = {1, 4, -1, -4};
    const int nb = H >> 5;
    std::memcpy(p_sc, sb, static_cast<size_t>(nb));
    std::vector<uint8_t> nib(static_cast<size_t>(H));
    std::vector<float> wf(static_cast<size_t>(H));
    std::vector<float> sf_blk(static_cast<size_t>(nb));
    for (int b = 0; b < nb; ++b) {
        const uint8_t sc = sb[b];
        const uint32_t u = (sc == 0) ? 0x00400000u : (static_cast<uint32_t>(sc) << 23);
        float sf = 0.0f;
        std::memcpy(&sf, &u, 4);
        sf_blk[static_cast<size_t>(b)] = sf;
        const uint8_t* bp = pb + static_cast<size_t>(b << 4);
        for (int j = 0; j < 16; ++j) {
            const uint8_t n0 = bp[j] & 0x0Fu;
            const uint8_t n1 = bp[j] >> 4;
            // OCP MXFP4 (convert_mxfp4_blk_to_ocp): lo nibble = 2*j (even), hi nibble = 2*j+1 (odd).
            nib[static_cast<size_t>((b << 5) + 2 * j)] = n0;
            nib[static_cast<size_t>((b << 5) + 2 * j + 1)] = n1;
            wf[static_cast<size_t>((b << 5) + 2 * j)] = kE2M1[n0] * sf;
            wf[static_cast<size_t>((b << 5) + 2 * j + 1)] = kE2M1[n1] * sf;
        }
    }
    // Round 6 #4 (#410 #2): fit alpha/sigma against per-block E8M0-scaled {-4,-1,+1,+4}!
    double dot = 0.0, nn = 0.0;
    for (int k = 0; k < H; k += 128) {
        for (int j = 0; j < 32; ++j) {
            uint8_t hi_b = 0, lo_b = 0;
            for (int s = 0; s < 4; ++s) {
                const int idx = k + (s << 5) + j;
                const uint8_t n = nib[static_cast<size_t>(idx)];
                hi_b |= static_cast<uint8_t>(((n >> 2) & 3u) << (2 * s));
                lo_b |= static_cast<uint8_t>((n & 3u) << (2 * s));
                const double ci = static_cast<double>(kCInt[(n >> 2) & 3u]) *
                                  static_cast<double>(sf_blk[static_cast<size_t>(idx >> 5)]);
                dot += static_cast<double>(wf[static_cast<size_t>(idx)]) * ci;
                nn += ci * ci;
            }
            p_hi[(k >> 2) + j] = hi_b;
            p_lo[(k >> 2) + j] = lo_b;
        }
    }
    const float a = (nn > 0.0) ? static_cast<float>(dot / nn) : 0.0f;
    double r2 = 0.0;
    for (int j = 0; j < H; ++j) {
        const double d = static_cast<double>(wf[static_cast<size_t>(j)]) -
                         static_cast<double>(a) *
                         static_cast<double>(sf_blk[static_cast<size_t>(j >> 5)]) *
                         static_cast<double>(kCInt[(nib[static_cast<size_t>(j)] >> 2) & 3u]);
        r2 += d * d;
    }
    *alpha = a;
    *sigma = static_cast<float>(std::sqrt(r2));
}

}  // namespace strata::nemochonk
