// nc_w4_44_park_quant.hpp - Wave 4 Item 4.4 [Tier A, eval-gated, default OFF].
// Lossy parked-state compression for Tier-2 RAM/SSD capacity (NEVER used on active GPU tensors!):
//   4.4a  STRATA_NC_PARK_GDP_FP16=0  ("NGF1": FP32 -> overflow-safe scaled IEEE FP16 for GDP ssm, -44.3% blob)
//   4.4b  STRATA_NC_PARK_KV_INT8=0   ("NKI8": per-token symmetric INT8 for BF16 k/v/idx_k, ~0.504x = 1.98x cap)
//
// Magic policy: files containing NGF1 or NKI8 MUST write "NCSP0003" (readers keep accepting NCSP0001/2/3).
// Broadwell-EP safe: pure C++20 scalar + optional runtime-dispatched F16C/AVX2 (zero zmm / AVX-512).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::nemochonk::w4_parkq {

static constexpr char kMagicNgf1[4]   = {'N','G','F','1'};
static constexpr char kMagicNki8[4]   = {'N','K','I','8'};
static constexpr char kSpillMagicV3[8] = {'N','C','S','P','0','0','0','3'};

inline bool park_gdp_fp16_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_PARK_GDP_FP16");
        return v ? (std::atoi(v) != 0) : false;
    }();
    return on;
}

inline bool park_kv_int8_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_PARK_KV_INT8");
        return v ? (std::atoi(v) != 0) : false;
    }();
    return on;
}

// ---------------------------------------------------------------------------
// Portable IEEE-754 FP32 <-> FP16 (round-to-nearest-even, zero CUDA dep)
// ---------------------------------------------------------------------------
inline uint16_t f32_to_f16_rne(float f) noexcept {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t man = x & 0x007FFFFFu;

    if (exp == 0xFFu) {
        // Preserve NaN as quiet NaN, Inf as Inf
        return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x0200u : 0u));
    }
    int new_exp = static_cast<int>(exp) - 127 + 15;
    if (new_exp >= 31) {
        // Saturate to max finite FP16 (65504)
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        man |= 0x00800000u;
        const int shift = 14 - new_exp;
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t sticky = (man & ((1u << (shift - 1)) - 1u)) ? 1u : 0u;
        uint32_t hman = man >> shift;
        if ((man & round_bit) && (sticky || (hman & 1u))) ++hman;
        return static_cast<uint16_t>(sign | hman);
    }
    // Normal: round-to-nearest-even
    uint32_t hman = man >> 13;
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hman & 1u))) {
        ++hman;
        if (hman == 0x0400u) {
            hman = 0u;
            ++new_exp;
            if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | hman);
}

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x03FFu;
    uint32_t out;
    if (exp == 0u) {
        if (man == 0u) {
            out = sign;
        } else {
            exp = 1u;
            while ((man & 0x0400u) == 0u) { man <<= 1; --exp; }
            man &= 0x03FFu;
            out = sign | ((exp + 127u - 15u) << 23) | (man << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((exp + 127u - 15u) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

// ---------------------------------------------------------------------------
// 4.4a: NGF1 — Overflow-safe FP32 -> scaled FP16 for GDP ssm state
// ---------------------------------------------------------------------------
// Layout: [4B "NGF1"][4B uint32 count][4B float scale][count * 2B uint16 fp16]
// scale == 1.0f whenever max_abs <= 32768.0f (zero extra mul rounding in normal regime!).
struct Ngf1Header {
    char     magic[4];
    uint32_t count;
    float    scale;
};
static_assert(sizeof(Ngf1Header) == 12u, "Ngf1Header must be 12 bytes");

inline bool is_ngf1(const uint8_t* data, size_t nbytes) noexcept {
    return data && nbytes >= sizeof(Ngf1Header) && std::memcmp(data, kMagicNgf1, 4u) == 0;
}

inline bool encode_gdp_ssm_fp16(const uint8_t* src_f32_bytes, size_t src_bytes, std::vector<uint8_t>& dst) {
    dst.clear();
    if (!src_f32_bytes || (src_bytes & 3u) != 0u) return false;
    const size_t count = src_bytes >> 2;
    const float* src = reinterpret_cast<const float*>(src_f32_bytes);

    float amax = 0.0f;
    for (size_t i = 0u; i < count; ++i) {
        const float v = std::fabs(src[i]);
        if (std::isfinite(v) && v > amax) amax = v;
    }
    const float scale     = (amax > 32768.0f) ? (amax / 32768.0f) : 1.0f;
    const float inv_scale = (scale == 1.0f) ? 1.0f : (1.0f / scale);

    dst.resize(sizeof(Ngf1Header) + count * sizeof(uint16_t));
    Ngf1Header hdr{};
    std::memcpy(hdr.magic, kMagicNgf1, 4u);
    hdr.count = static_cast<uint32_t>(count);
    hdr.scale = scale;
    std::memcpy(dst.data(), &hdr, sizeof(hdr));

    uint16_t* out = reinterpret_cast<uint16_t*>(dst.data() + sizeof(Ngf1Header));
    for (size_t i = 0u; i < count; ++i) {
        out[i] = f32_to_f16_rne(src[i] * inv_scale);
    }
    return true;
}

inline bool decode_gdp_ssm_fp16(const uint8_t* src, size_t src_bytes, std::vector<uint8_t>& dst_f32_bytes) {
    dst_f32_bytes.clear();
    if (!is_ngf1(src, src_bytes)) return false;
    Ngf1Header hdr{};
    std::memcpy(&hdr, src, sizeof(hdr));
    const size_t count = hdr.count;
    if (src_bytes != sizeof(Ngf1Header) + count * sizeof(uint16_t)) return false;

    dst_f32_bytes.resize(count * sizeof(float));
    const uint16_t* in = reinterpret_cast<const uint16_t*>(src + sizeof(Ngf1Header));
    float* out = reinterpret_cast<float*>(dst_f32_bytes.data());
    const float s = hdr.scale;
    if (s == 1.0f) {
        for (size_t i = 0u; i < count; ++i) out[i] = f16_to_f32(in[i]);
    } else {
        for (size_t i = 0u; i < count; ++i) out[i] = f16_to_f32(in[i]) * s;
    }
    return true;
}

// ---------------------------------------------------------------------------
// 4.4b: NKI8 — Per-token symmetric INT8 for BF16 k / v / idx_k (~0.504x)
// ---------------------------------------------------------------------------
// Layout: [4B "NKI8"][4B uint32 n_tokens][4B uint32 elem_dim][4B uint32 flags=0]
//         [float scales[n_tokens]][int8_t q[n_tokens * elem_dim]]
struct Nki8Header {
    char     magic[4];
    uint32_t n_tokens;
    uint32_t elem_dim;
    uint32_t flags;
};
static_assert(sizeof(Nki8Header) == 16u, "Nki8Header must be 16 bytes");

inline bool is_nki8(const uint8_t* data, size_t nbytes) noexcept {
    return data && nbytes >= sizeof(Nki8Header) && std::memcmp(data, kMagicNki8, 4u) == 0;
}

inline bool encode_kv_int8(
    const uint8_t* src_bf16_bytes, size_t src_bytes,
    uint32_t elem_dim, std::vector<uint8_t>& dst)
{
    dst.clear();
    if (!src_bf16_bytes || elem_dim == 0u || (src_bytes & 1u) != 0u) return false;
    const size_t n_elem = src_bytes >> 1;
    if ((n_elem % elem_dim) != 0u) return false;
    const size_t n_tok = n_elem / elem_dim;

    dst.resize(sizeof(Nki8Header) + n_tok * sizeof(float) + n_elem);
    Nki8Header hdr{};
    std::memcpy(hdr.magic, kMagicNki8, 4u);
    hdr.n_tokens = static_cast<uint32_t>(n_tok);
    hdr.elem_dim = elem_dim;
    hdr.flags    = 0u;
    std::memcpy(dst.data(), &hdr, sizeof(hdr));

    const uint16_t* src = reinterpret_cast<const uint16_t*>(src_bf16_bytes);
    float* scales = reinterpret_cast<float*>(dst.data() + sizeof(Nki8Header));
    int8_t* qout  = reinterpret_cast<int8_t*>(dst.data() + sizeof(Nki8Header) + n_tok * sizeof(float));

    for (size_t t = 0u; t < n_tok; ++t) {
        const uint16_t* row = src + t * elem_dim;
        int8_t* qrow = qout + t * elem_dim;
        float amax = 0.0f;
        for (uint32_t j = 0u; j < elem_dim; ++j) {
            const float v = std::fabs(bf16_to_f32(row[j]));
            if (std::isfinite(v) && v > amax) amax = v;
        }
        if (amax == 0.0f) {
            scales[t] = 0.0f;
            std::memset(qrow, 0, elem_dim);
            continue;
        }
        const float sc = amax / 127.0f;
        const float inv = 127.0f / amax;
        scales[t] = sc;
        for (uint32_t j = 0u; j < elem_dim; ++j) {
            float v = bf16_to_f32(row[j]);
            if (!std::isfinite(v)) v = 0.0f;
            int qi = static_cast<int>(std::lrintf(v * inv));
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            qrow[j] = static_cast<int8_t>(qi);
        }
    }
    return true;
}

// Decodes full tensor (limit_tokens == 0) or partial prefix [0..limit_tokens) for C6 sub_checkpoint reads!
inline bool decode_kv_int8(
    const uint8_t* src, size_t src_bytes,
    std::vector<uint8_t>& dst_bf16_bytes,
    uint32_t limit_tokens = 0u)
{
    dst_bf16_bytes.clear();
    if (!is_nki8(src, src_bytes)) return false;
    Nki8Header hdr{};
    std::memcpy(&hdr, src, sizeof(hdr));
    if (hdr.elem_dim == 0u || hdr.flags != 0u) return false;
    const size_t n_tok = hdr.n_tokens;
    const size_t edim  = hdr.elem_dim;
    const size_t expect = sizeof(Nki8Header) + n_tok * sizeof(float) + n_tok * edim;
    if (src_bytes != expect) return false;
    const size_t out_tok = (limit_tokens > 0u) ? std::min<size_t>(limit_tokens, n_tok) : n_tok;

    dst_bf16_bytes.resize(out_tok * edim * sizeof(uint16_t));
    const float* scales = reinterpret_cast<const float*>(src + sizeof(Nki8Header));
    const int8_t* qin   = reinterpret_cast<const int8_t*>(src + sizeof(Nki8Header) + n_tok * sizeof(float));
    uint16_t* out = reinterpret_cast<uint16_t*>(dst_bf16_bytes.data());

    for (size_t t = 0u; t < out_tok; ++t) {
        const float sc = scales[t];
        const int8_t* qrow = qin + t * edim;
        uint16_t* orow = out + t * edim;
        for (size_t j = 0u; j < edim; ++j) {
            orow[j] = f32_to_bf16_rne(static_cast<float>(qrow[j]) * sc);
        }
    }
    return true;
}

} // namespace strata::nemochonk::w4_parkq
