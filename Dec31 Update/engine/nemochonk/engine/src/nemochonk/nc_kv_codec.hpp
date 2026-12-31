// engine/src/nemochonk/nc_kv_codec.hpp - Strictly bit-exact BF16 KV-cache lossless codec (LoomKV / KVSeal style).
// Page-local (64 KiB = 32768 BF16 elements) high-byte (sign + upper 7 exponent bits) adaptive dictionary coding
// (CONST16 / CONST_HI / DICT2_HI / DICT3_HI / DICT4_HI) + bounded escape stream + verbatim low byte
// (7 mantissa + 1 exponent LSB), with RAW fallback on incompressible blocks and per-block NCKC header + CRC-32C.
//
// Broadwell-EP safe: AVX2 + SSE4.2 only via per-function target attributes with runtime CPUID dispatch.
// Zero AVX-512 instructions, zero external dependencies, pure C++17/C++20 header.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define NC_KV_CODEC_X86_GCC 1
#include <immintrin.h>
#else
#define NC_KV_CODEC_X86_GCC 0
#endif

namespace strata::nemochonk {

// ---------------------------------------------------------------------------
// Format constants & public metadata
// ---------------------------------------------------------------------------
static constexpr uint32_t kNckcMagic              = 0x434B434Eu; // "NCKC" little-endian
static constexpr uint16_t kNckcVersion            = 1u;
static constexpr size_t   kNckcStreamHeaderBytes  = 16u;
static constexpr size_t   kNckcBlockHeaderBytes   = 20u;
static constexpr size_t   kNckcBlockElems         = 32768u;      // 64 KiB per self-contained block
static constexpr size_t   kNckcBlockBytes         = kNckcBlockElems * 2u;
static constexpr size_t   kNckcMinBlockTotalBytes = kNckcBlockHeaderBytes + 2u; // CONST16 minimum

enum NckcMode : uint8_t {
    NCKC_MODE_RAW      = 0,
    NCKC_MODE_CONST16  = 1,
    NCKC_MODE_CONST_HI = 2,
    NCKC_MODE_DICT2_HI = 3, // 2-bit codes: 0..2 dict, 3 escape
    NCKC_MODE_DICT3_HI = 4, // 3-bit codes: 0..6 dict, 7 escape
    NCKC_MODE_DICT4_HI = 5, // 4-bit codes: 0..14 dict, 15 escape
};

namespace kv_codec_detail {

static inline uint16_t load_u16_le(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t load_u32_le(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t load_u64_le(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static inline void store_u16_le(uint8_t* p, uint16_t v) { std::memcpy(p, &v, sizeof(v)); }
static inline void store_u32_le(uint8_t* p, uint32_t v) { std::memcpy(p, &v, sizeof(v)); }
static inline void store_u64_le(uint8_t* p, uint64_t v) { std::memcpy(p, &v, sizeof(v)); }

// ---------------------------------------------------------------------------
// CRC-32C (Castagnoli, reflected poly 0x82F63B78)
// ---------------------------------------------------------------------------
static inline uint32_t crc32c_update_sw(uint32_t crc, const uint8_t* data, size_t len) {
    static const auto table = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    for (size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc;
}

#if NC_KV_CODEC_X86_GCC
__attribute__((target("sse4.2")))
static inline uint32_t crc32c_update_hw(uint32_t crc, const uint8_t* data, size_t len) {
    uint64_t c = static_cast<uint64_t>(crc);
    size_t i = 0;
    while (i + 8 <= len) {
        c = _mm_crc32_u64(c, load_u64_le(data + i));
        i += 8;
    }
    uint32_t c32 = static_cast<uint32_t>(c);
    while (i < len) {
        c32 = _mm_crc32_u8(c32, data[i]);
        ++i;
    }
    return c32;
}

static inline bool cpu_has_sse42() {
    static const bool ok = __builtin_cpu_supports("sse4.2");
    return ok;
}

static inline bool cpu_has_avx2() {
    static const bool ok = __builtin_cpu_supports("avx2");
    return ok;
}
#else
static inline bool cpu_has_sse42() { return false; }
static inline bool cpu_has_avx2()  { return false; }
#endif

static inline uint32_t crc32c_update(uint32_t crc, const uint8_t* data, size_t len) {
#if NC_KV_CODEC_X86_GCC
    if (cpu_has_sse42()) return crc32c_update_hw(crc, data, len);
#endif
    return crc32c_update_sw(crc, data, len);
}

// Compute CRC-32C covering block header metadata (raw_bytes..esc_count, 12 bytes) + payload.
static inline uint32_t compute_block_crc(const uint8_t* hdr_meta_12, const uint8_t* payload, size_t payload_bytes) {
    uint32_t crc = 0xFFFFFFFFu;
    crc = crc32c_update(crc, hdr_meta_12, 12u);
    crc = crc32c_update(crc, payload, payload_bytes);
    return ~crc;
}

// ---------------------------------------------------------------------------
// Bit-plane spread LUTs for fast AVX2 bit-packing (1 KiB each, L1-resident)
// ---------------------------------------------------------------------------
static inline const uint32_t* spread3_table() {
    static const auto tbl = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t v = 0; v < 256u; ++v) {
            uint32_t r = 0u;
            for (int k = 0; k < 8; ++k) r |= ((v >> k) & 1u) << (3 * k);
            t[v] = r;
        }
        return t;
    }();
    return tbl.data();
}

static inline const uint32_t* spread4_table() {
    static const auto tbl = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t v = 0; v < 256u; ++v) {
            uint32_t r = 0u;
            for (int k = 0; k < 8; ++k) r |= ((v >> k) & 1u) << (4 * k);
            t[v] = r;
        }
        return t;
    }();
    return tbl.data();
}

static inline const uint16_t* spread2_table() {
    static const auto tbl = []() {
        std::array<uint16_t, 256> t{};
        for (uint32_t v = 0; v < 256u; ++v) {
            uint16_t r = 0u;
            for (int k = 0; k < 8; ++k) r |= static_cast<uint16_t>(((v >> k) & 1u) << (2 * k));
            t[v] = r;
        }
        return t;
    }();
    return tbl.data();
}

// ---------------------------------------------------------------------------
// BF16 lo/hi deinterleave & interleave
// ---------------------------------------------------------------------------
static inline void deinterleave_bf16_scalar(const uint8_t* src, uint8_t* lo, uint8_t* hi, size_t n_elem) {
    for (size_t i = 0; i < n_elem; ++i) {
        lo[i] = src[2u * i];
        hi[i] = src[2u * i + 1u];
    }
}

#if NC_KV_CODEC_X86_GCC
__attribute__((target("avx2")))
static inline void deinterleave_bf16_avx2(const uint8_t* src, uint8_t* lo, uint8_t* hi, size_t n_elem) {
    const __m256i mask_lo = _mm256_set1_epi16(0x00FF);
    size_t i = 0;
    for (; i + 32 <= n_elem; i += 32) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2u * i));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2u * i + 32u));
        const __m256i lo_p = _mm256_packus_epi16(_mm256_and_si256(v0, mask_lo), _mm256_and_si256(v1, mask_lo));
        const __m256i hi_p = _mm256_packus_epi16(_mm256_srli_epi16(v0, 8), _mm256_srli_epi16(v1, 8));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo + i), _mm256_permute4x64_epi64(lo_p, 0xD8));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi + i), _mm256_permute4x64_epi64(hi_p, 0xD8));
    }
    if (i < n_elem) {
        deinterleave_bf16_scalar(src + 2u * i, lo + i, hi + i, n_elem - i);
    }
}

__attribute__((target("avx2")))
static inline bool all_bytes_equal_avx2(const uint8_t* data, size_t n, uint8_t val) {
    const __m256i target = _mm256_set1_epi8(static_cast<char>(val));
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, target)) != -1) return false;
    }
    for (; i < n; ++i) {
        if (data[i] != val) return false;
    }
    return true;
}

__attribute__((target("avx2")))
static inline void fill_const_hi_interleave_avx2(const uint8_t* lo, uint8_t const_hi, uint8_t* dst, size_t n_elem) {
    const __m256i hi_p = _mm256_set1_epi8(static_cast<char>(const_hi));
    size_t i = 0;
    for (; i + 32 <= n_elem; i += 32) {
        const __m256i lo_v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + i));
        const __m256i lo_p = _mm256_permute4x64_epi64(lo_v, 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2u * i), _mm256_unpacklo_epi8(lo_p, hi_p));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2u * i + 32u), _mm256_unpackhi_epi8(lo_p, hi_p));
    }
    for (; i < n_elem; ++i) {
        dst[2u * i]      = lo[i];
        dst[2u * i + 1u] = const_hi;
    }
}

__attribute__((target("avx2")))
static inline void store_interleaved_32(uint8_t* dst, const uint8_t* lo, const __m256i hi_v) {
    const __m256i lo_v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo));
    const __m256i lo_p = _mm256_permute4x64_epi64(lo_v, 0xD8);
    const __m256i hi_p = _mm256_permute4x64_epi64(hi_v, 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),       _mm256_unpacklo_epi8(lo_p, hi_p));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32u), _mm256_unpackhi_epi8(lo_p, hi_p));
}

// ---------------------------------------------------------------------------
// AVX2 encoders (cmpeq + movemask + bit-plane spread LUT; zero serial chains)
// ---------------------------------------------------------------------------
__attribute__((target("avx2")))
static inline size_t encode_dict3_avx2(
    const uint8_t* dict, const uint8_t* hi, size_t n_elem,
    uint8_t* codes, uint8_t* esc_scratch)
{
    // Requires dict_len == 7 and n_elem % 32 == 0 (full 64 KiB block).
    const __m256i d0 = _mm256_set1_epi8(static_cast<char>(dict[0]));
    const __m256i d1 = _mm256_set1_epi8(static_cast<char>(dict[1]));
    const __m256i d2 = _mm256_set1_epi8(static_cast<char>(dict[2]));
    const __m256i d3 = _mm256_set1_epi8(static_cast<char>(dict[3]));
    const __m256i d4 = _mm256_set1_epi8(static_cast<char>(dict[4]));
    const __m256i d5 = _mm256_set1_epi8(static_cast<char>(dict[5]));
    const __m256i d6 = _mm256_set1_epi8(static_cast<char>(dict[6]));
    const uint32_t* sp3 = spread3_table();

    size_t esc_n = 0u;
    size_t cp = 0u;
    for (size_t i = 0u; i + 32u <= n_elem; i += 32u, cp += 12u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i));
        const __m256i e0 = _mm256_cmpeq_epi8(v, d0);
        const __m256i e1 = _mm256_cmpeq_epi8(v, d1);
        const __m256i e2 = _mm256_cmpeq_epi8(v, d2);
        const __m256i e3 = _mm256_cmpeq_epi8(v, d3);
        const __m256i e4 = _mm256_cmpeq_epi8(v, d4);
        const __m256i e5 = _mm256_cmpeq_epi8(v, d5);
        const __m256i e6 = _mm256_cmpeq_epi8(v, d6);

        const __m256i hit = _mm256_or_si256(
            _mm256_or_si256(_mm256_or_si256(e0, e1), _mm256_or_si256(e2, e3)),
            _mm256_or_si256(_mm256_or_si256(e4, e5), e6));
        const uint32_t hit_m = static_cast<uint32_t>(_mm256_movemask_epi8(hit));
        const uint32_t esc_m = ~hit_m;

        const uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_epi8(
            _mm256_or_si256(_mm256_or_si256(e1, e3), e5))) | esc_m;
        const uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_epi8(
            _mm256_or_si256(_mm256_or_si256(e2, e3), e6))) | esc_m;
        const uint32_t m2 = static_cast<uint32_t>(_mm256_movemask_epi8(
            _mm256_or_si256(_mm256_or_si256(e4, e5), e6))) | esc_m;

        const uint32_t w0 = sp3[m0 & 0xFFu] | (sp3[m1 & 0xFFu] << 1) | (sp3[m2 & 0xFFu] << 2);
        const uint32_t w1 = sp3[(m0 >> 8) & 0xFFu] | (sp3[(m1 >> 8) & 0xFFu] << 1) | (sp3[(m2 >> 8) & 0xFFu] << 2);
        const uint32_t w2 = sp3[(m0 >> 16) & 0xFFu] | (sp3[(m1 >> 16) & 0xFFu] << 1) | (sp3[(m2 >> 16) & 0xFFu] << 2);
        const uint32_t w3 = sp3[m0 >> 24] | (sp3[m1 >> 24] << 1) | (sp3[m2 >> 24] << 2);

        codes[cp + 0]  = static_cast<uint8_t>(w0);
        codes[cp + 1]  = static_cast<uint8_t>(w0 >> 8);
        codes[cp + 2]  = static_cast<uint8_t>(w0 >> 16);
        codes[cp + 3]  = static_cast<uint8_t>(w1);
        codes[cp + 4]  = static_cast<uint8_t>(w1 >> 8);
        codes[cp + 5]  = static_cast<uint8_t>(w1 >> 16);
        codes[cp + 6]  = static_cast<uint8_t>(w2);
        codes[cp + 7]  = static_cast<uint8_t>(w2 >> 8);
        codes[cp + 8]  = static_cast<uint8_t>(w2 >> 16);
        codes[cp + 9]  = static_cast<uint8_t>(w3);
        codes[cp + 10] = static_cast<uint8_t>(w3 >> 8);
        codes[cp + 11] = static_cast<uint8_t>(w3 >> 16);

        uint32_t m = esc_m;
        while (m != 0u) {
            const int bit = __builtin_ctz(m);
            m &= m - 1u;
            esc_scratch[esc_n++] = hi[i + static_cast<size_t>(bit)];
        }
    }
    return esc_n;
}

__attribute__((target("avx2")))
static inline size_t encode_dict4_avx2(
    const uint8_t* dict, const uint8_t* hi, size_t n_elem,
    uint8_t* codes, uint8_t* esc_scratch)
{
    // Requires dict_len == 15 and n_elem % 32 == 0.
    const __m256i d0  = _mm256_set1_epi8(static_cast<char>(dict[0]));
    const __m256i d1  = _mm256_set1_epi8(static_cast<char>(dict[1]));
    const __m256i d2  = _mm256_set1_epi8(static_cast<char>(dict[2]));
    const __m256i d3  = _mm256_set1_epi8(static_cast<char>(dict[3]));
    const __m256i d4  = _mm256_set1_epi8(static_cast<char>(dict[4]));
    const __m256i d5  = _mm256_set1_epi8(static_cast<char>(dict[5]));
    const __m256i d6  = _mm256_set1_epi8(static_cast<char>(dict[6]));
    const __m256i d7  = _mm256_set1_epi8(static_cast<char>(dict[7]));
    const __m256i d8  = _mm256_set1_epi8(static_cast<char>(dict[8]));
    const __m256i d9  = _mm256_set1_epi8(static_cast<char>(dict[9]));
    const __m256i d10 = _mm256_set1_epi8(static_cast<char>(dict[10]));
    const __m256i d11 = _mm256_set1_epi8(static_cast<char>(dict[11]));
    const __m256i d12 = _mm256_set1_epi8(static_cast<char>(dict[12]));
    const __m256i d13 = _mm256_set1_epi8(static_cast<char>(dict[13]));
    const __m256i d14 = _mm256_set1_epi8(static_cast<char>(dict[14]));
    const uint32_t* sp4 = spread4_table();

    size_t esc_n = 0u;
    for (size_t i = 0u; i + 32u <= n_elem; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i));
        const __m256i e0  = _mm256_cmpeq_epi8(v, d0);
        const __m256i e1  = _mm256_cmpeq_epi8(v, d1);
        const __m256i e2  = _mm256_cmpeq_epi8(v, d2);
        const __m256i e3  = _mm256_cmpeq_epi8(v, d3);
        const __m256i e4  = _mm256_cmpeq_epi8(v, d4);
        const __m256i e5  = _mm256_cmpeq_epi8(v, d5);
        const __m256i e6  = _mm256_cmpeq_epi8(v, d6);
        const __m256i e7  = _mm256_cmpeq_epi8(v, d7);
        const __m256i e8  = _mm256_cmpeq_epi8(v, d8);
        const __m256i e9  = _mm256_cmpeq_epi8(v, d9);
        const __m256i e10 = _mm256_cmpeq_epi8(v, d10);
        const __m256i e11 = _mm256_cmpeq_epi8(v, d11);
        const __m256i e12 = _mm256_cmpeq_epi8(v, d12);
        const __m256i e13 = _mm256_cmpeq_epi8(v, d13);
        const __m256i e14 = _mm256_cmpeq_epi8(v, d14);

        const __m256i lo8  = _mm256_or_si256(
            _mm256_or_si256(_mm256_or_si256(e0, e1), _mm256_or_si256(e2, e3)),
            _mm256_or_si256(_mm256_or_si256(e4, e5), _mm256_or_si256(e6, e7)));
        const __m256i hi7  = _mm256_or_si256(
            _mm256_or_si256(_mm256_or_si256(e8, e9), _mm256_or_si256(e10, e11)),
            _mm256_or_si256(_mm256_or_si256(e12, e13), e14));
        const uint32_t esc_m = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_or_si256(lo8, hi7)));

        const __m256i b0 = _mm256_or_si256(
            _mm256_or_si256(_mm256_or_si256(e1, e3), _mm256_or_si256(e5, e7)),
            _mm256_or_si256(_mm256_or_si256(e9, e11), e13));
        const __m256i b1 = _mm256_or_si256(
            _mm256_or_si256(_mm256_or_si256(e2, e3), _mm256_or_si256(e6, e7)),
            _mm256_or_si256(_mm256_or_si256(e10, e11), e14));
        const __m256i b2 = _mm256_or_si256(
            _mm256_or_si256(_mm256_or_si256(e4, e5), _mm256_or_si256(e6, e7)),
            _mm256_or_si256(_mm256_or_si256(e12, e13), e14));

        const uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_epi8(b0)) | esc_m;
        const uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_epi8(b1)) | esc_m;
        const uint32_t m2 = static_cast<uint32_t>(_mm256_movemask_epi8(b2)) | esc_m;
        const uint32_t m3 = static_cast<uint32_t>(_mm256_movemask_epi8(hi7)) | esc_m;

        const uint32_t w0 = sp4[m0 & 0xFFu] | (sp4[m1 & 0xFFu] << 1) | (sp4[m2 & 0xFFu] << 2) | (sp4[m3 & 0xFFu] << 3);
        const uint32_t w1 = sp4[(m0 >> 8) & 0xFFu] | (sp4[(m1 >> 8) & 0xFFu] << 1) | (sp4[(m2 >> 8) & 0xFFu] << 2) | (sp4[(m3 >> 8) & 0xFFu] << 3);
        const uint32_t w2 = sp4[(m0 >> 16) & 0xFFu] | (sp4[(m1 >> 16) & 0xFFu] << 1) | (sp4[(m2 >> 16) & 0xFFu] << 2) | (sp4[(m3 >> 16) & 0xFFu] << 3);
        const uint32_t w3 = sp4[m0 >> 24] | (sp4[m1 >> 24] << 1) | (sp4[m2 >> 24] << 2) | (sp4[m3 >> 24] << 3);

        store_u32_le(codes + (i >> 1) + 0,  w0);
        store_u32_le(codes + (i >> 1) + 4,  w1);
        store_u32_le(codes + (i >> 1) + 8,  w2);
        store_u32_le(codes + (i >> 1) + 12, w3);

        uint32_t m = esc_m;
        while (m != 0u) {
            const int bit = __builtin_ctz(m);
            m &= m - 1u;
            esc_scratch[esc_n++] = hi[i + static_cast<size_t>(bit)];
        }
    }
    return esc_n;
}

__attribute__((target("avx2")))
static inline size_t encode_dict2_avx2(
    const uint8_t* dict, const uint8_t* hi, size_t n_elem,
    uint8_t* codes, uint8_t* esc_scratch)
{
    // Requires dict_len == 3 and n_elem % 32 == 0.
    const __m256i d0 = _mm256_set1_epi8(static_cast<char>(dict[0]));
    const __m256i d1 = _mm256_set1_epi8(static_cast<char>(dict[1]));
    const __m256i d2 = _mm256_set1_epi8(static_cast<char>(dict[2]));
    const uint16_t* sp2 = spread2_table();

    size_t esc_n = 0u;
    for (size_t i = 0u; i + 32u <= n_elem; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i));
        const __m256i e0 = _mm256_cmpeq_epi8(v, d0);
        const __m256i e1 = _mm256_cmpeq_epi8(v, d1);
        const __m256i e2 = _mm256_cmpeq_epi8(v, d2);
        const uint32_t esc_m = ~static_cast<uint32_t>(_mm256_movemask_epi8(
            _mm256_or_si256(_mm256_or_si256(e0, e1), e2)));
        const uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_epi8(e1)) | esc_m;
        const uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_epi8(e2)) | esc_m;

        store_u16_le(codes + (i >> 2) + 0, static_cast<uint16_t>(sp2[m0 & 0xFFu] | (sp2[m1 & 0xFFu] << 1)));
        store_u16_le(codes + (i >> 2) + 2, static_cast<uint16_t>(sp2[(m0 >> 8) & 0xFFu] | (sp2[(m1 >> 8) & 0xFFu] << 1)));
        store_u16_le(codes + (i >> 2) + 4, static_cast<uint16_t>(sp2[(m0 >> 16) & 0xFFu] | (sp2[(m1 >> 16) & 0xFFu] << 1)));
        store_u16_le(codes + (i >> 2) + 6, static_cast<uint16_t>(sp2[m0 >> 24] | (sp2[m1 >> 24] << 1)));

        uint32_t m = esc_m;
        while (m != 0u) {
            const int bit = __builtin_ctz(m);
            m &= m - 1u;
            esc_scratch[esc_n++] = hi[i + static_cast<size_t>(bit)];
        }
    }
    return esc_n;
}

// ---------------------------------------------------------------------------
// AVX2 decoders (fused unpack + vpshufb + interleave; direct dst escape patch)
// ---------------------------------------------------------------------------
__attribute__((target("avx2")))
static inline bool decode_dict4_interleave_avx2(
    const uint8_t* dict, uint8_t dict_len,
    const uint8_t* codes,
    const uint8_t* esc, size_t esc_count,
    const uint8_t* lo, uint8_t* dst, size_t n_elem)
{
    uint8_t lut_bytes[16]{};
    std::memcpy(lut_bytes, dict, dict_len);
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_bytes));
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    const __m128i nmask  = _mm_set1_epi8(0x0F);
    const __m256i v15    = _mm256_set1_epi8(15);
    const __m256i v_max  = _mm256_set1_epi8(static_cast<char>(dict_len));
    int invalid_acc = 0;

    size_t esc_pos = 0;
    size_t i = 0;
    for (; i + 32 <= n_elem; i += 32) {
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + (i >> 1)));
        const __m128i lo_n   = _mm_and_si128(packed, nmask);
        const __m128i hi_n   = _mm_and_si128(_mm_srli_epi16(packed, 4), nmask);
        const __m128i idx0   = _mm_unpacklo_epi8(lo_n, hi_n);
        const __m128i idx1   = _mm_unpackhi_epi8(lo_n, hi_n);
        const __m256i idx    = _mm256_inserti128_si256(_mm256_castsi128_si256(idx0), idx1, 1);

        const uint32_t esc_m = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(idx, v15)));
        if (dict_len < 15u) {
            const __m256i ge = _mm256_xor_si256(_mm256_cmpgt_epi8(v_max, idx), _mm256_set1_epi8(-1));
            const __m256i bad = _mm256_andnot_si256(_mm256_cmpeq_epi8(idx, v15), ge);
            invalid_acc |= _mm256_movemask_epi8(bad);
        }

        const __m256i hi_v = _mm256_shuffle_epi8(lut256, idx);
        uint8_t* out = dst + 2u * i;
        store_interleaved_32(out, lo + i, hi_v);

        if (esc_m != 0u) {
            const size_t cnt = static_cast<size_t>(__builtin_popcount(esc_m));
            if (esc_pos + cnt > esc_count) return false;
            uint32_t m = esc_m;
            while (m != 0u) {
                const int bit = __builtin_ctz(m);
                m &= m - 1u;
                out[2 * bit + 1] = esc[esc_pos++];
            }
        }
    }

    for (; i < n_elem; ++i) {
        const uint8_t b = codes[i >> 1];
        const uint8_t c = (i & 1u) ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0x0Fu);
        uint8_t h;
        if (c == 15u) {
            if (esc_pos >= esc_count) return false;
            h = esc[esc_pos++];
        } else {
            if (c >= dict_len) return false;
            h = dict[c];
        }
        dst[2u * i]      = lo[i];
        dst[2u * i + 1u] = h;
    }
    return invalid_acc == 0 && esc_pos == esc_count;
}

static inline uint64_t unpack_8x3bit_u64(uint32_t w) {
    return (static_cast<uint64_t>(w & 0x000007u)      ) |
           (static_cast<uint64_t>(w & 0x000038u) <<  5) |
           (static_cast<uint64_t>(w & 0x0001C0u) << 10) |
           (static_cast<uint64_t>(w & 0x000E00u) << 15) |
           (static_cast<uint64_t>(w & 0x007000u) << 20) |
           (static_cast<uint64_t>(w & 0x038000u) << 25) |
           (static_cast<uint64_t>(w & 0x1C0000u) << 30) |
           (static_cast<uint64_t>(w & 0xE00000u) << 35);
}

__attribute__((target("avx2")))
static inline bool decode_dict3_interleave_avx2(
    const uint8_t* dict, uint8_t dict_len,
    const uint8_t* codes,
    const uint8_t* esc, size_t esc_count,
    const uint8_t* lo, uint8_t* dst, size_t n_elem)
{
    uint8_t lut_bytes[16]{};
    std::memcpy(lut_bytes, dict, dict_len);
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_bytes));
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    const __m256i v7     = _mm256_set1_epi8(7);
    const __m256i v_max  = _mm256_set1_epi8(static_cast<char>(dict_len));
    int invalid_acc = 0;

    size_t esc_pos = 0;
    size_t i = 0;
    size_t cp = 0;
    for (; i + 32 <= n_elem; i += 32, cp += 12) {
        const uint32_t w0 = load_u32_le(codes + cp);
        const uint32_t w1 = load_u32_le(codes + cp + 3);
        const uint32_t w2 = load_u32_le(codes + cp + 6);
        const uint32_t w3 = static_cast<uint32_t>(codes[cp + 9]) |
                           (static_cast<uint32_t>(codes[cp + 10]) << 8) |
                           (static_cast<uint32_t>(codes[cp + 11]) << 16);
        const __m256i idx = _mm256_setr_epi64x(
            static_cast<long long>(unpack_8x3bit_u64(w0)),
            static_cast<long long>(unpack_8x3bit_u64(w1)),
            static_cast<long long>(unpack_8x3bit_u64(w2)),
            static_cast<long long>(unpack_8x3bit_u64(w3)));

        const uint32_t esc_m = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(idx, v7)));
        if (dict_len < 7u) {
            const __m256i ge = _mm256_xor_si256(_mm256_cmpgt_epi8(v_max, idx), _mm256_set1_epi8(-1));
            const __m256i bad = _mm256_andnot_si256(_mm256_cmpeq_epi8(idx, v7), ge);
            invalid_acc |= _mm256_movemask_epi8(bad);
        }

        const __m256i hi_v = _mm256_shuffle_epi8(lut256, idx);
        uint8_t* out = dst + 2u * i;
        store_interleaved_32(out, lo + i, hi_v);

        if (esc_m != 0u) {
            const size_t cnt = static_cast<size_t>(__builtin_popcount(esc_m));
            if (esc_pos + cnt > esc_count) return false;
            uint32_t m = esc_m;
            while (m != 0u) {
                const int bit = __builtin_ctz(m);
                m &= m - 1u;
                out[2 * bit + 1] = esc[esc_pos++];
            }
        }
    }

    for (; i < n_elem; i += 8, cp += 3) {
        const uint32_t w = static_cast<uint32_t>(codes[cp]) |
                          (static_cast<uint32_t>(codes[cp + 1]) << 8) |
                          (static_cast<uint32_t>(codes[cp + 2]) << 16);
        const size_t cnt = std::min<size_t>(8u, n_elem - i);
        for (size_t k = 0; k < cnt; ++k) {
            const uint8_t c = static_cast<uint8_t>((w >> (3u * k)) & 7u);
            uint8_t h;
            if (c == 7u) {
                if (esc_pos >= esc_count) return false;
                h = esc[esc_pos++];
            } else {
                if (c >= dict_len) return false;
                h = dict[c];
            }
            dst[2u * (i + k)]      = lo[i + k];
            dst[2u * (i + k) + 1u] = h;
        }
    }
    return invalid_acc == 0 && esc_pos == esc_count;
}

__attribute__((target("avx2")))
static inline bool decode_dict2_interleave_avx2(
    const uint8_t* dict, uint8_t dict_len,
    const uint8_t* codes,
    const uint8_t* esc, size_t esc_count,
    const uint8_t* lo, uint8_t* dst, size_t n_elem)
{
    uint8_t lut_bytes[16]{};
    std::memcpy(lut_bytes, dict, dict_len);
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_bytes));
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    const __m256i v3     = _mm256_set1_epi8(3);
    const __m256i m3     = _mm256_set1_epi8(0x03);
    const __m256i v_max  = _mm256_set1_epi8(static_cast<char>(dict_len));
    const __m256i shuf_unpack = _mm256_setr_epi8(
        0, 4, 8, 12,  1, 5, 9, 13,  2, 6, 10, 14,  3, 7, 11, 15,
        0, 4, 8, 12,  1, 5, 9, 13,  2, 6, 10, 14,  3, 7, 11, 15);
    int invalid_acc = 0;

    size_t esc_pos = 0;
    size_t i = 0;
    for (; i + 32 <= n_elem; i += 32) {
        const uint32_t c0 = load_u32_le(codes + (i >> 2));
        const uint32_t c1 = load_u32_le(codes + (i >> 2) + 4u);
        const __m128i p0 = _mm_setr_epi32(
            static_cast<int>(c0),
            static_cast<int>(c0 >> 2),
            static_cast<int>(c0 >> 4),
            static_cast<int>(c0 >> 6));
        const __m128i p1 = _mm_setr_epi32(
            static_cast<int>(c1),
            static_cast<int>(c1 >> 2),
            static_cast<int>(c1 >> 4),
            static_cast<int>(c1 >> 6));
        const __m256i planes = _mm256_and_si256(
            _mm256_inserti128_si256(_mm256_castsi128_si256(p0), p1, 1), m3);
        const __m256i idx = _mm256_shuffle_epi8(planes, shuf_unpack);

        const uint32_t esc_m = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(idx, v3)));
        if (dict_len < 3u) {
            const __m256i ge = _mm256_xor_si256(_mm256_cmpgt_epi8(v_max, idx), _mm256_set1_epi8(-1));
            const __m256i bad = _mm256_andnot_si256(_mm256_cmpeq_epi8(idx, v3), ge);
            invalid_acc |= _mm256_movemask_epi8(bad);
        }

        const __m256i hi_v = _mm256_shuffle_epi8(lut256, idx);
        uint8_t* out = dst + 2u * i;
        store_interleaved_32(out, lo + i, hi_v);

        if (esc_m != 0u) {
            const size_t cnt = static_cast<size_t>(__builtin_popcount(esc_m));
            if (esc_pos + cnt > esc_count) return false;
            uint32_t m = esc_m;
            while (m != 0u) {
                const int bit = __builtin_ctz(m);
                m &= m - 1u;
                out[2 * bit + 1] = esc[esc_pos++];
            }
        }
    }

    for (; i < n_elem; ++i) {
        const uint8_t c = static_cast<uint8_t>((codes[i >> 2] >> ((i & 3u) * 2u)) & 3u);
        uint8_t h;
        if (c == 3u) {
            if (esc_pos >= esc_count) return false;
            h = esc[esc_pos++];
        } else {
            if (c >= dict_len) return false;
            h = dict[c];
        }
        dst[2u * i]      = lo[i];
        dst[2u * i + 1u] = h;
    }
    return invalid_acc == 0 && esc_pos == esc_count;
}
#endif // NC_KV_CODEC_X86_GCC

// ---------------------------------------------------------------------------
// Scalar decode fallbacks
// ---------------------------------------------------------------------------
static inline bool decode_dict4_interleave_scalar(
    const uint8_t* dict, uint8_t dict_len,
    const uint8_t* codes,
    const uint8_t* esc, size_t esc_count,
    const uint8_t* lo, uint8_t* dst, size_t n_elem)
{
    size_t esc_pos = 0;
    for (size_t i = 0; i < n_elem; ++i) {
        const uint8_t b = codes[i >> 1];
        const uint8_t c = (i & 1u) ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0x0Fu);
        uint8_t h;
        if (c == 15u) {
            if (esc_pos >= esc_count) return false;
            h = esc[esc_pos++];
        } else {
            if (c >= dict_len) return false;
            h = dict[c];
        }
        dst[2u * i]      = lo[i];
        dst[2u * i + 1u] = h;
    }
    return esc_pos == esc_count;
}

static inline bool decode_dict3_interleave_scalar(
    const uint8_t* dict, uint8_t dict_len,
    const uint8_t* codes,
    const uint8_t* esc, size_t esc_count,
    const uint8_t* lo, uint8_t* dst, size_t n_elem)
{
    size_t esc_pos = 0;
    size_t cp = 0;
    for (size_t i = 0; i < n_elem; i += 8, cp += 3) {
        const uint32_t w = static_cast<uint32_t>(codes[cp]) |
                          (static_cast<uint32_t>(codes[cp + 1]) << 8) |
                          (static_cast<uint32_t>(codes[cp + 2]) << 16);
        const size_t cnt = std::min<size_t>(8u, n_elem - i);
        for (size_t k = 0; k < cnt; ++k) {
            const uint8_t c = static_cast<uint8_t>((w >> (3u * k)) & 7u);
            uint8_t h;
            if (c == 7u) {
                if (esc_pos >= esc_count) return false;
                h = esc[esc_pos++];
            } else {
                if (c >= dict_len) return false;
                h = dict[c];
            }
            dst[2u * (i + k)]      = lo[i + k];
            dst[2u * (i + k) + 1u] = h;
        }
    }
    return esc_pos == esc_count;
}

static inline bool decode_dict2_interleave_scalar(
    const uint8_t* dict, uint8_t dict_len,
    const uint8_t* codes,
    const uint8_t* esc, size_t esc_count,
    const uint8_t* lo, uint8_t* dst, size_t n_elem)
{
    size_t esc_pos = 0;
    for (size_t i = 0; i < n_elem; ++i) {
        const uint8_t c = static_cast<uint8_t>((codes[i >> 2] >> ((i & 3u) * 2u)) & 3u);
        uint8_t h;
        if (c == 3u) {
            if (esc_pos >= esc_count) return false;
            h = esc[esc_pos++];
        } else {
            if (c >= dict_len) return false;
            h = dict[c];
        }
        dst[2u * i]      = lo[i];
        dst[2u * i + 1u] = h;
    }
    return esc_pos == esc_count;
}

// ---------------------------------------------------------------------------
// Fast histogram (4-way interleaved uint16_t; safe because n <= kNckcBlockElems = 32768)
// ---------------------------------------------------------------------------
static inline size_t histogram_u8_sampled(const uint8_t* data, size_t n, uint32_t hist[256]) {
    // Coprime stride 7 avoids aliasing against power-of-2 head dimensions (64/128/256)
    // while cutting histogram work ~7x on full 64 KiB blocks. Exact payload size is always
    // checked after encoding with RAW fallback, so bit-exactness and bounds remain strict.
    if (n <= 8192u) {
        uint16_t h0[256]{}, h1[256]{}, h2[256]{}, h3[256]{};
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            ++h0[data[i + 0]]; ++h1[data[i + 1]]; ++h2[data[i + 2]]; ++h3[data[i + 3]];
            ++h0[data[i + 4]]; ++h1[data[i + 5]]; ++h2[data[i + 6]]; ++h3[data[i + 7]];
        }
        for (; i < n; ++i) ++h0[data[i]];
        for (size_t b = 0; b < 256; ++b) {
            hist[b] = static_cast<uint32_t>(h0[b]) + h1[b] + h2[b] + h3[b];
        }
        return n;
    }
    uint16_t h0[256]{}, h1[256]{};
    size_t i = 0;
    size_t cnt = 0;
    for (; i + 14 <= n; i += 14, cnt += 2) {
        ++h0[data[i]];
        ++h1[data[i + 7]];
    }
    for (; i < n; i += 7, ++cnt) {
        ++h0[data[i]];
    }
    for (size_t b = 0; b < 256; ++b) {
        hist[b] = static_cast<uint32_t>(h0[b]) + h1[b];
    }
    return cnt;
}

// ---------------------------------------------------------------------------
// Single-block encoder
// ---------------------------------------------------------------------------
struct BlockScratch {
    alignas(32) uint8_t lo[kNckcBlockElems];
    alignas(32) uint8_t hi[kNckcBlockElems];
    alignas(32) uint8_t esc[kNckcBlockElems];
};

static inline size_t code_bytes_for_mode(uint8_t mode, size_t n_elem) {
    switch (mode) {
        case NCKC_MODE_DICT2_HI: return (n_elem + 3u) / 4u;
        case NCKC_MODE_DICT3_HI: return ((n_elem + 7u) / 8u) * 3u;
        case NCKC_MODE_DICT4_HI: return (n_elem + 1u) / 2u;
        default: return 0u;
    }
}

static inline size_t encode_dict_hi(
    uint8_t mode,
    const uint8_t* dict, uint8_t dict_len,
    const uint8_t* hi, const uint8_t* lo, size_t n_elem,
    uint8_t* esc_scratch, uint8_t* out_payload)
{
    uint8_t* dict_out = out_payload;
    std::memcpy(dict_out, dict, dict_len);
    uint8_t* codes = dict_out + dict_len;
    const size_t cbytes = code_bytes_for_mode(mode, n_elem);
    size_t esc_n = 0;

#if NC_KV_CODEC_X86_GCC
    if (cpu_has_avx2() && (n_elem & 31u) == 0u) {
        if (mode == NCKC_MODE_DICT3_HI && dict_len == 7u) {
            esc_n = encode_dict3_avx2(dict, hi, n_elem, codes, esc_scratch);
            uint8_t* esc_out = codes + cbytes;
            if (esc_n > 0) std::memcpy(esc_out, esc_scratch, esc_n);
            std::memcpy(esc_out + esc_n, lo, n_elem);
            return esc_n;
        }
        if (mode == NCKC_MODE_DICT4_HI && dict_len == 15u) {
            esc_n = encode_dict4_avx2(dict, hi, n_elem, codes, esc_scratch);
            uint8_t* esc_out = codes + cbytes;
            if (esc_n > 0) std::memcpy(esc_out, esc_scratch, esc_n);
            std::memcpy(esc_out + esc_n, lo, n_elem);
            return esc_n;
        }
        if (mode == NCKC_MODE_DICT2_HI && dict_len == 3u) {
            esc_n = encode_dict2_avx2(dict, hi, n_elem, codes, esc_scratch);
            uint8_t* esc_out = codes + cbytes;
            if (esc_n > 0) std::memcpy(esc_out, esc_scratch, esc_n);
            std::memcpy(esc_out + esc_n, lo, n_elem);
            return esc_n;
        }
    }
#endif

    const uint8_t esc_code = (mode == NCKC_MODE_DICT2_HI) ? 3u
                           : (mode == NCKC_MODE_DICT3_HI) ? 7u
                           : 15u;
    uint8_t sym[256];
    std::memset(sym, esc_code, sizeof(sym));
    for (uint8_t k = 0; k < dict_len; ++k) {
        sym[dict[k]] = k;
    }

    if (mode == NCKC_MODE_DICT4_HI) {
        size_t i = 0;
        for (; i + 8 <= n_elem; i += 8) {
            const uint8_t h0 = hi[i + 0], h1 = hi[i + 1], h2 = hi[i + 2], h3 = hi[i + 3];
            const uint8_t h4 = hi[i + 4], h5 = hi[i + 5], h6 = hi[i + 6], h7 = hi[i + 7];
            const uint8_t s0 = sym[h0], s1 = sym[h1], s2 = sym[h2], s3 = sym[h3];
            const uint8_t s4 = sym[h4], s5 = sym[h5], s6 = sym[h6], s7 = sym[h7];
            if (s0 == 15u) esc_scratch[esc_n++] = h0;
            if (s1 == 15u) esc_scratch[esc_n++] = h1;
            if (s2 == 15u) esc_scratch[esc_n++] = h2;
            if (s3 == 15u) esc_scratch[esc_n++] = h3;
            if (s4 == 15u) esc_scratch[esc_n++] = h4;
            if (s5 == 15u) esc_scratch[esc_n++] = h5;
            if (s6 == 15u) esc_scratch[esc_n++] = h6;
            if (s7 == 15u) esc_scratch[esc_n++] = h7;
            const uint32_t packed = static_cast<uint32_t>(s0 | (s1 << 4)) |
                                   (static_cast<uint32_t>(s2 | (s3 << 4)) << 8) |
                                   (static_cast<uint32_t>(s4 | (s5 << 4)) << 16) |
                                   (static_cast<uint32_t>(s6 | (s7 << 4)) << 24);
            store_u32_le(codes + (i >> 1), packed);
        }
        for (; i + 2 <= n_elem; i += 2) {
            const uint8_t h0 = hi[i], h1 = hi[i + 1];
            const uint8_t s0 = sym[h0], s1 = sym[h1];
            if (s0 == 15u) esc_scratch[esc_n++] = h0;
            if (s1 == 15u) esc_scratch[esc_n++] = h1;
            codes[i >> 1] = static_cast<uint8_t>(s0 | (s1 << 4));
        }
        if (i < n_elem) {
            const uint8_t h0 = hi[i];
            const uint8_t s0 = sym[h0];
            if (s0 == 15u) esc_scratch[esc_n++] = h0;
            codes[i >> 1] = s0;
        }
    } else if (mode == NCKC_MODE_DICT3_HI) {
        size_t i = 0, cp = 0;
        for (; i + 8 <= n_elem; i += 8, cp += 3) {
            const uint8_t h0 = hi[i + 0], h1 = hi[i + 1], h2 = hi[i + 2], h3 = hi[i + 3];
            const uint8_t h4 = hi[i + 4], h5 = hi[i + 5], h6 = hi[i + 6], h7 = hi[i + 7];
            const uint8_t s0 = sym[h0], s1 = sym[h1], s2 = sym[h2], s3 = sym[h3];
            const uint8_t s4 = sym[h4], s5 = sym[h5], s6 = sym[h6], s7 = sym[h7];
            if (s0 == 7u) esc_scratch[esc_n++] = h0;
            if (s1 == 7u) esc_scratch[esc_n++] = h1;
            if (s2 == 7u) esc_scratch[esc_n++] = h2;
            if (s3 == 7u) esc_scratch[esc_n++] = h3;
            if (s4 == 7u) esc_scratch[esc_n++] = h4;
            if (s5 == 7u) esc_scratch[esc_n++] = h5;
            if (s6 == 7u) esc_scratch[esc_n++] = h6;
            if (s7 == 7u) esc_scratch[esc_n++] = h7;
            const uint32_t w = static_cast<uint32_t>(s0)        |
                              (static_cast<uint32_t>(s1) <<  3) |
                              (static_cast<uint32_t>(s2) <<  6) |
                              (static_cast<uint32_t>(s3) <<  9) |
                              (static_cast<uint32_t>(s4) << 12) |
                              (static_cast<uint32_t>(s5) << 15) |
                              (static_cast<uint32_t>(s6) << 18) |
                              (static_cast<uint32_t>(s7) << 21);
            codes[cp]     = static_cast<uint8_t>(w & 0xFFu);
            codes[cp + 1] = static_cast<uint8_t>((w >> 8) & 0xFFu);
            codes[cp + 2] = static_cast<uint8_t>((w >> 16) & 0xFFu);
        }
        if (i < n_elem) {
            uint32_t w = 0;
            const size_t cnt = n_elem - i;
            for (size_t k = 0; k < cnt; ++k) {
                const uint8_t hk = hi[i + k];
                const uint8_t sk = sym[hk];
                if (sk == 7u) esc_scratch[esc_n++] = hk;
                w |= static_cast<uint32_t>(sk) << (3u * k);
            }
            codes[cp]     = static_cast<uint8_t>(w & 0xFFu);
            codes[cp + 1] = static_cast<uint8_t>((w >> 8) & 0xFFu);
            codes[cp + 2] = static_cast<uint8_t>((w >> 16) & 0xFFu);
        }
    } else { // NCKC_MODE_DICT2_HI
        size_t i = 0;
        for (; i + 4 <= n_elem; i += 4) {
            const uint8_t h0 = hi[i + 0], h1 = hi[i + 1], h2 = hi[i + 2], h3 = hi[i + 3];
            const uint8_t s0 = sym[h0], s1 = sym[h1], s2 = sym[h2], s3 = sym[h3];
            if (s0 == 3u) esc_scratch[esc_n++] = h0;
            if (s1 == 3u) esc_scratch[esc_n++] = h1;
            if (s2 == 3u) esc_scratch[esc_n++] = h2;
            if (s3 == 3u) esc_scratch[esc_n++] = h3;
            codes[i >> 2] = static_cast<uint8_t>(s0 | (s1 << 2) | (s2 << 4) | (s3 << 6));
        }
        if (i < n_elem) {
            uint8_t b = 0;
            const size_t cnt = n_elem - i;
            for (size_t k = 0; k < cnt; ++k) {
                const uint8_t hk = hi[i + k];
                const uint8_t sk = sym[hk];
                if (sk == 3u) esc_scratch[esc_n++] = hk;
                b |= static_cast<uint8_t>(sk << (2u * k));
            }
            codes[i >> 2] = b;
        }
    }

    uint8_t* esc_out = codes + cbytes;
    if (esc_n > 0) std::memcpy(esc_out, esc_scratch, esc_n);
    std::memcpy(esc_out + esc_n, lo, n_elem);
    return esc_n;
}

static inline size_t write_block_header(
    uint8_t* out,
    uint32_t raw_bytes, uint32_t payload_bytes,
    uint8_t mode, uint8_t dict_len, uint16_t esc_count)
{
    store_u32_le(out + 0, kNckcMagic);
    store_u32_le(out + 4, raw_bytes);
    store_u32_le(out + 8, payload_bytes);
    out[16] = mode;
    out[17] = dict_len;
    store_u16_le(out + 18, esc_count);
    uint8_t meta[12];
    std::memcpy(meta, out + 4, 8);
    std::memcpy(meta + 8, out + 16, 4);
    const uint32_t crc = compute_block_crc(meta, out + kNckcBlockHeaderBytes, payload_bytes);
    store_u32_le(out + 12, crc);
    return kNckcBlockHeaderBytes + payload_bytes;
}

static inline size_t compress_block(
    const uint8_t* src, size_t raw_bytes, uint8_t* out, BlockScratch& sc)
{
    const size_t n_elem = raw_bytes >> 1;
    uint8_t* payload = out + kNckcBlockHeaderBytes;

#if NC_KV_CODEC_X86_GCC
    const bool avx2 = cpu_has_avx2();
    if (avx2) deinterleave_bf16_avx2(src, sc.lo, sc.hi, n_elem);
    else      deinterleave_bf16_scalar(src, sc.lo, sc.hi, n_elem);
#else
    deinterleave_bf16_scalar(src, sc.lo, sc.hi, n_elem);
#endif

    // Fast path for constant high byte (all zeros, -0.0, uniform exponent)
    const uint8_t first_hi = sc.hi[0];
    bool const_hi = false;
#if NC_KV_CODEC_X86_GCC
    if (avx2) const_hi = all_bytes_equal_avx2(sc.hi, n_elem, first_hi);
    else
#endif
    {
        const_hi = true;
        for (size_t i = 1; i < n_elem; ++i) {
            if (sc.hi[i] != first_hi) { const_hi = false; break; }
        }
    }

    if (const_hi && n_elem >= 2u) {
        const uint8_t first_lo = sc.lo[0];
        bool const_lo = false;
#if NC_KV_CODEC_X86_GCC
        if (avx2) const_lo = all_bytes_equal_avx2(sc.lo, n_elem, first_lo);
        else
#endif
        {
            const_lo = true;
            for (size_t i = 1; i < n_elem; ++i) {
                if (sc.lo[i] != first_lo) { const_lo = false; break; }
            }
        }
        if (const_lo) {
            payload[0] = first_lo;
            payload[1] = first_hi;
            return write_block_header(out, static_cast<uint32_t>(raw_bytes), 2u, NCKC_MODE_CONST16, 0u, 0u);
        }
        if (1u + n_elem < raw_bytes) {
            payload[0] = first_hi;
            std::memcpy(payload + 1, sc.lo, n_elem);
            return write_block_header(out, static_cast<uint32_t>(raw_bytes),
                                      static_cast<uint32_t>(1u + n_elem), NCKC_MODE_CONST_HI, 1u, 0u);
        }
    }

    // Frequency histogram of high byte (coprime-strided sample on large blocks)
    uint32_t hist[256];
    const size_t n_sampled = histogram_u8_sampled(sc.hi, n_elem, hist);

    // Select top-15 most frequent high bytes (sorted descending)
    uint8_t  top_val[15]{};
    uint32_t top_cnt[15]{};
    uint8_t  n_top = 0;
    for (uint32_t b = 0; b < 256u; ++b) {
        const uint32_t c = hist[b];
        if (c == 0u) continue;
        if (n_top < 15u || c > top_cnt[14]) {
            uint8_t pos = (n_top < 15u) ? n_top++ : 14u;
            while (pos > 0u && c > top_cnt[pos - 1u]) {
                top_val[pos] = top_val[pos - 1u];
                top_cnt[pos] = top_cnt[pos - 1u];
                --pos;
            }
            top_val[pos] = static_cast<uint8_t>(b);
            top_cnt[pos] = c;
        }
    }

    uint32_t prefix_sum[16]{};
    for (uint8_t k = 0; k < n_top; ++k) {
        prefix_sum[k + 1] = prefix_sum[k] + top_cnt[k];
    }

    // Pick strictly smallest exact payload size (tie-break prefers faster decode: DICT4 > DICT3 > DICT2 > RAW)
    uint8_t best_mode = NCKC_MODE_RAW;
    uint8_t best_k    = 0u;
    size_t  best_size = raw_bytes;

    auto consider = [&](uint8_t mode, uint8_t max_k) {
        const uint8_t k = std::min<uint8_t>(n_top, max_k);
        const size_t est_esc = (n_sampled == n_elem)
            ? static_cast<size_t>(n_elem - prefix_sum[k])
            : ((static_cast<size_t>(n_sampled - prefix_sum[k]) * n_elem + (n_sampled >> 1)) / n_sampled);
        const size_t sz = k + code_bytes_for_mode(mode, n_elem) + est_esc + n_elem;
        if (sz < best_size) {
            best_size = sz;
            best_mode = mode;
            best_k    = k;
        }
    };
    consider(NCKC_MODE_DICT4_HI, 15u);
    consider(NCKC_MODE_DICT3_HI, 7u);
    consider(NCKC_MODE_DICT2_HI, 3u);

    if (best_mode == NCKC_MODE_RAW) {
        std::memcpy(payload, src, raw_bytes);
        return write_block_header(out, static_cast<uint32_t>(raw_bytes),
                                  static_cast<uint32_t>(raw_bytes), NCKC_MODE_RAW, 0u, 0u);
    }

    const size_t esc_n = encode_dict_hi(best_mode, top_val, best_k, sc.hi, sc.lo, n_elem, sc.esc, payload);
    const size_t actual_payload = best_k + code_bytes_for_mode(best_mode, n_elem) + esc_n + n_elem;
    if (actual_payload >= raw_bytes) {
        std::memcpy(payload, src, raw_bytes);
        return write_block_header(out, static_cast<uint32_t>(raw_bytes),
                                  static_cast<uint32_t>(raw_bytes), NCKC_MODE_RAW, 0u, 0u);
    }
    return write_block_header(out, static_cast<uint32_t>(raw_bytes),
                              static_cast<uint32_t>(actual_payload),
                              best_mode, best_k, static_cast<uint16_t>(esc_n));
}

// ---------------------------------------------------------------------------
// Single-block decoder
// ---------------------------------------------------------------------------
static inline bool decompress_block(
    const uint8_t* block, size_t avail,
    uint8_t* dst, size_t dst_avail,
    size_t& consumed_out, size_t& produced_out)
{
    if (avail < kNckcBlockHeaderBytes) return false;
    if (load_u32_le(block) != kNckcMagic) return false;

    const uint32_t raw_bytes     = load_u32_le(block + 4);
    const uint32_t payload_bytes = load_u32_le(block + 8);
    const uint32_t stored_crc    = load_u32_le(block + 12);
    const uint8_t  mode          = block[16];
    const uint8_t  dict_len      = block[17];
    const uint16_t esc_count     = load_u16_le(block + 18);

    if (raw_bytes == 0u || (raw_bytes & 1u) != 0u || raw_bytes > kNckcBlockBytes) return false;
    if (payload_bytes > raw_bytes) return false;
    if (static_cast<size_t>(kNckcBlockHeaderBytes) + payload_bytes > avail) return false;
    if (raw_bytes > dst_avail) return false;

    const uint8_t* payload = block + kNckcBlockHeaderBytes;
    uint8_t meta[12];
    std::memcpy(meta, block + 4, 8);
    std::memcpy(meta + 8, block + 16, 4);
    if (compute_block_crc(meta, payload, payload_bytes) != stored_crc) return false;

    const size_t n_elem = raw_bytes >> 1;
    bool ok = false;

    switch (mode) {
        case NCKC_MODE_RAW: {
            if (dict_len != 0u || esc_count != 0u || payload_bytes != raw_bytes) return false;
            std::memcpy(dst, payload, raw_bytes);
            ok = true;
            break;
        }
        case NCKC_MODE_CONST16: {
            if (dict_len != 0u || esc_count != 0u || payload_bytes != 2u) return false;
            const uint16_t v = load_u16_le(payload);
            uint16_t* out16 = reinterpret_cast<uint16_t*>(dst);
            for (size_t i = 0; i < n_elem; ++i) {
                store_u16_le(reinterpret_cast<uint8_t*>(out16 + i), v);
            }
            ok = true;
            break;
        }
        case NCKC_MODE_CONST_HI: {
            if (dict_len != 1u || esc_count != 0u || payload_bytes != 1u + n_elem) return false;
            const uint8_t const_hi = payload[0];
            const uint8_t* lo = payload + 1;
#if NC_KV_CODEC_X86_GCC
            if (cpu_has_avx2()) fill_const_hi_interleave_avx2(lo, const_hi, dst, n_elem);
            else
#endif
            {
                for (size_t i = 0; i < n_elem; ++i) {
                    dst[2u * i]      = lo[i];
                    dst[2u * i + 1u] = const_hi;
                }
            }
            ok = true;
            break;
        }
        case NCKC_MODE_DICT2_HI:
        case NCKC_MODE_DICT3_HI:
        case NCKC_MODE_DICT4_HI: {
            const uint8_t max_dict = (mode == NCKC_MODE_DICT2_HI) ? 3u
                                   : (mode == NCKC_MODE_DICT3_HI) ? 7u
                                   : 15u;
            if (dict_len == 0u || dict_len > max_dict) return false;
            if (esc_count > n_elem) return false;
            const size_t cbytes = code_bytes_for_mode(mode, n_elem);
            const size_t expected = static_cast<size_t>(dict_len) + cbytes + esc_count + n_elem;
            if (payload_bytes != expected || payload_bytes >= raw_bytes) return false;
            const uint8_t* dict  = payload;
            const uint8_t* codes = dict + dict_len;
            const uint8_t* esc   = codes + cbytes;
            const uint8_t* lo    = esc + esc_count;
#if NC_KV_CODEC_X86_GCC
            const bool avx2 = cpu_has_avx2();
            if (mode == NCKC_MODE_DICT4_HI) {
                ok = avx2 ? decode_dict4_interleave_avx2(dict, dict_len, codes, esc, esc_count, lo, dst, n_elem)
                          : decode_dict4_interleave_scalar(dict, dict_len, codes, esc, esc_count, lo, dst, n_elem);
            } else if (mode == NCKC_MODE_DICT3_HI) {
                ok = avx2 ? decode_dict3_interleave_avx2(dict, dict_len, codes, esc, esc_count, lo, dst, n_elem)
                          : decode_dict3_interleave_scalar(dict, dict_len, codes, esc, esc_count, lo, dst, n_elem);
            } else {
                ok = avx2 ? decode_dict2_interleave_avx2(dict, dict_len, codes, esc, esc_count, lo, dst, n_elem)
                          : decode_dict2_interleave_scalar(dict, dict_len, codes, esc, esc_count, lo, dst, n_elem);
            }
#else
            if (mode == NCKC_MODE_DICT4_HI) {
                ok = decode_dict4_interleave_scalar(dict, dict_len, codes, esc, esc_count, lo, dst, n_elem);
            } else if (mode == NCKC_MODE_DICT3_HI) {
                ok = decode_dict3_interleave_scalar(dict, dict_len, codes, esc, esc_count, lo, dst, n_elem);
            } else {
                ok = decode_dict2_interleave_scalar(dict, dict_len, codes, esc, esc_count, lo, dst, n_elem);
            }
#endif
            break;
        }
        default:
            return false;
    }

    if (!ok) return false;
    consumed_out = static_cast<size_t>(kNckcBlockHeaderBytes) + payload_bytes;
    produced_out = raw_bytes;
    return true;
}

} // namespace kv_codec_detail

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

// Tight worst-case compressed size upper bound for n_bytes (valid for even n_bytes).
inline size_t nc_kv_max_compressed_size(size_t n_bytes) {
    const size_t n_blocks = (n_bytes == 0u) ? 0u : ((n_bytes - 1u) / kNckcBlockBytes + 1u);
    return kNckcStreamHeaderBytes + n_bytes + n_blocks * kNckcBlockHeaderBytes;
}

// Inspect header and return expected uncompressed byte length without decoding.
inline bool nc_kv_peek_uncompressed_size(const uint8_t* src, size_t n_bytes, size_t& orig_bytes) {
    if (!src || n_bytes < kNckcStreamHeaderBytes) return false;
    if (kv_codec_detail::load_u32_le(src) != kNckcMagic) return false;
    const uint16_t version = kv_codec_detail::load_u16_le(src + 4);
    const uint16_t flags   = kv_codec_detail::load_u16_le(src + 6);
    if (version != kNckcVersion || flags != 0u) return false;
    const uint64_t orig = kv_codec_detail::load_u64_le(src + 8);
    if ((orig & 1u) != 0u) return false;
    const uint64_t n_blocks = (orig == 0u) ? 0u : ((orig - 1u) / kNckcBlockBytes + 1u);
    const uint64_t avail_payload = static_cast<uint64_t>(n_bytes - kNckcStreamHeaderBytes);
    if (orig == 0u && avail_payload != 0u) return false;
    if (n_blocks > avail_payload / kNckcMinBlockTotalBytes) return false;
    orig_bytes = static_cast<size_t>(orig);
    return true;
}

// Direct-buffer compression overload (zero heap allocation).
inline bool nc_kv_compress_bf16(
    const uint8_t* src, size_t n_bytes,
    uint8_t* dst, size_t dst_cap, size_t& out_len)
{
    out_len = 0u;
    if ((n_bytes & 1u) != 0u) return false;
    if (n_bytes > 0u && !src) return false;
    if (!dst) return false;
    const size_t max_out = nc_kv_max_compressed_size(n_bytes);
    if (dst_cap < max_out) return false;

    kv_codec_detail::store_u32_le(dst + 0, kNckcMagic);
    kv_codec_detail::store_u16_le(dst + 4, kNckcVersion);
    kv_codec_detail::store_u16_le(dst + 6, 0u);
    kv_codec_detail::store_u64_le(dst + 8, static_cast<uint64_t>(n_bytes));

    size_t out_off = kNckcStreamHeaderBytes;
    if (n_bytes > 0u) {
        thread_local kv_codec_detail::BlockScratch scratch;
        size_t in_off = 0u;
        while (in_off < n_bytes) {
            const size_t chunk = std::min(kNckcBlockBytes, n_bytes - in_off);
            out_off += kv_codec_detail::compress_block(src + in_off, chunk, dst + out_off, scratch);
            in_off += chunk;
        }
    }
    out_len = out_off;
    return true;
}

// Vector compression overload.
inline bool nc_kv_compress_bf16(const uint8_t* src, size_t n_bytes, std::vector<uint8_t>& dst) {
    dst.clear();
    if ((n_bytes & 1u) != 0u) return false;
    if (n_bytes > 0u && !src) return false;
    dst.resize(nc_kv_max_compressed_size(n_bytes));
    size_t out_len = 0u;
    if (!nc_kv_compress_bf16(src, n_bytes, dst.data(), dst.size(), out_len)) {
        dst.clear();
        return false;
    }
    dst.resize(out_len);
    return true;
}

// Direct-buffer decompression overload (zero heap allocation).
inline bool nc_kv_decompress_bf16(
    const uint8_t* src, size_t n_bytes,
    uint8_t* dst, size_t dst_cap, size_t& out_len)
{
    out_len = 0u;
    size_t orig_bytes = 0u;
    if (!nc_kv_peek_uncompressed_size(src, n_bytes, orig_bytes)) return false;
    if (dst_cap < orig_bytes) return false;
    if (orig_bytes > 0u && !dst) return false;

    size_t in_off = kNckcStreamHeaderBytes;
    size_t dst_off = 0u;
    while (dst_off < orig_bytes) {
        size_t consumed = 0u, produced = 0u;
        if (!kv_codec_detail::decompress_block(
                src + in_off, n_bytes - in_off,
                dst + dst_off, orig_bytes - dst_off,
                consumed, produced)) {
            return false;
        }
        in_off  += consumed;
        dst_off += produced;
    }
    if (in_off != n_bytes || dst_off != orig_bytes) return false;
    out_len = dst_off;
    return true;
}

// Vector decompression overload.
inline bool nc_kv_decompress_bf16(const uint8_t* src, size_t n_bytes, std::vector<uint8_t>& dst) {
    dst.clear();
    size_t orig_bytes = 0u;
    if (!nc_kv_peek_uncompressed_size(src, n_bytes, orig_bytes)) return false;
    if (orig_bytes == 0u) return true;
    dst.resize(orig_bytes);
    size_t out_len = 0u;
    if (!nc_kv_decompress_bf16(src, n_bytes, dst.data(), dst.size(), out_len)) {
        dst.clear();
        return false;
    }
    return true;
}

} // namespace strata::nemochonk
