// nc_c6_warm_ram.hpp - Warm NCKC-compressed Host-RAM KV pool & partial sub-cp SSD reader (Item C6, KL=0).
// Reuses existing nc_kv_codec.hpp (NCKC v1, 64 KiB self-contained CRC-32C blocks, 0.709x, 1.77/2.79 GB/s).
// Compile-checked prep header for integration into nc_engine.cu.
//
// Env vars:
//   STRATA_NC_WARM_RAM_COMP=0     (default 0 = off; 1 = compress cold parked convs in host RAM at 0.709x)
//   STRATA_NC_WARM_RAM_KEEP_HOT=2 (keep N most-recent parked convs uncompressed pinned for ~10 ms restore)
//   STRATA_NC_WARM_RAM_MIB=0      (0 = share conversation_cache_mib budget; >0 = separate warm RAM cap)
#pragma once

#include "nc_kv_codec.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::nemochonk::c6_warm {

inline bool warm_ram_comp_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_WARM_RAM_COMP");
        return v ? (std::atoi(v) != 0) : false;
    }();
    return on;
}

inline size_t warm_ram_keep_hot() noexcept {
    static const size_t k = [] {
        const char* v = std::getenv("STRATA_NC_WARM_RAM_KEEP_HOT");
        long n = v ? std::strtol(v, nullptr, 10) : 2L;
        if (n < 0L)  n = 0L;
        if (n > 16L) n = 16L;
        return static_cast<size_t>(n);
    }();
    return k;
}

inline size_t warm_ram_cap_bytes() noexcept {
    static const size_t b = [] {
        const char* v = std::getenv("STRATA_NC_WARM_RAM_MIB");
        long mib = v ? std::strtol(v, nullptr, 10) : 0L;
        if (mib <= 0L) return static_cast<size_t>(0);
        if (mib > 65536L) mib = 65536L;
        return static_cast<size_t>(mib) * size_t(1024u * 1024u);
    }();
    return b;
}

// One compressed (or raw-fallback) BF16 KV tensor resident in pageable host RAM (0 pinned arena bytes).
struct WarmCompBlob {
    std::vector<uint8_t> data;       // exact NCKC stream if is_nckc==true, else raw verbatim bytes
    size_t               orig_bytes = 0u;
    bool                 is_nckc    = false;

    size_t mem_bytes() const noexcept { return data.size(); }
    void clear() noexcept {
        std::vector<uint8_t>().swap(data);
        orig_bytes = 0u;
        is_nckc    = false;
    }
};

// Gather NcPinnedBuf -> scratch_raw -> NCKC compress into WarmCompBlob (raw fallback if incompressible).
template <typename BufT>
inline bool compress_pinned_to_warm(
    const BufT& src_buf,
    std::vector<uint8_t>& scratch_raw,
    WarmCompBlob& out)
{
    out.clear();
    if (src_buf.size == 0u) return true;

    scratch_raw.resize(src_buf.size);
    size_t off = 0u, rem = src_buf.size;
    for (uint8_t* ch : src_buf.chunks) {
        if (rem == 0u) break;
        const size_t n = std::min(rem, src_buf.chunk_bytes);
        std::memcpy(scratch_raw.data() + off, ch, n);
        off += n;
        rem -= n;
    }
    if (rem != 0u) return false;

    out.orig_bytes = src_buf.size;
    if (src_buf.size >= 4096u && (src_buf.size & 1u) == 0u) {
        std::vector<uint8_t> comp;
        if (nc_kv_compress_bf16(scratch_raw.data(), src_buf.size, comp) && comp.size() < src_buf.size) {
            out.data    = std::move(comp);
            out.is_nckc = true;
            return true;
        }
    }
    out.data.assign(scratch_raw.begin(), scratch_raw.end());
    out.is_nckc = false;
    return true;
}

// Zero-recompress write to NCSP0002 .ncpark file (exact same [uint64_t csz][payload] framing as write_kv_pinned_codec!).
template <typename WriteChunkedFn>
inline bool write_warm_blob_to_ncpark(
    FILE* f,
    const WarmCompBlob& blob,
    WriteChunkedFn&& write_bytes_fn,
    uint64_t& raw_acc,
    uint64_t& comp_acc)
{
    if (!f) return false;
    raw_acc += static_cast<uint64_t>(blob.orig_bytes);
    if (!blob.is_nckc || blob.orig_bytes == 0u) {
        const uint64_t z = 0u;
        comp_acc += static_cast<uint64_t>(blob.orig_bytes);
        return std::fwrite(&z, sizeof(z), 1, f) == 1 &&
               (blob.data.empty() || write_bytes_fn(f, blob.data.data(), blob.data.size()));
    }
    const uint64_t csz = static_cast<uint64_t>(blob.data.size());
    comp_acc += csz;
    return std::fwrite(&csz, sizeof(csz), 1, f) == 1 &&
           write_bytes_fn(f, blob.data.data(), blob.data.size());
}

// Decompress WarmCompBlob back into NcPinnedBuf (exact memcmp==0 round-trip).
template <typename PoolT, typename BufT>
inline bool decompress_warm_to_pinned(
    const WarmCompBlob& blob,
    PoolT& pool,
    BufT& out_buf,
    size_t max_bytes,
    std::vector<uint8_t>& scratch_raw)
{
    if (blob.orig_bytes == 0u) return true;
    const uint8_t* raw_ptr = nullptr;
    if (blob.is_nckc) {
        if (!nc_kv_decompress_bf16(blob.data.data(), blob.data.size(), scratch_raw) ||
            scratch_raw.size() != blob.orig_bytes) {
            return false;
        }
        raw_ptr = scratch_raw.data();
    } else {
        if (blob.data.size() != blob.orig_bytes) return false;
        raw_ptr = blob.data.data();
    }

    if (!pool.alloc(blob.orig_bytes, out_buf, max_bytes)) return false;
    size_t off = 0u, rem = blob.orig_bytes;
    for (uint8_t* ch : out_buf.chunks) {
        if (rem == 0u) break;
        const size_t n = std::min(rem, out_buf.chunk_bytes);
        std::memcpy(ch, raw_ptr + off, n);
        off += n;
        rem -= n;
    }
    if (rem != 0u) {
        pool.free(out_buf);
        return false;
    }
    return true;
}

// Partial sub_checkpoint SSD reader: streams ONLY enough 64 KiB self-contained NCKC blocks
// from an NCSP0002 tensor on disk to produce need_bytes (skipping the unused tail via fseek!).
// Leaves file cursor positioned strictly at the end of the csz-byte compressed record.
// Note: for uncompressed records (csz==0 or !is_v2), caller reads need_bytes and fseeks (full_bytes - need_bytes).
inline bool read_nckc_prefix_from_file(
    FILE* f,
    uint64_t csz,
    size_t need_bytes,
    uint8_t* dst,
    size_t dst_cap,
    std::vector<uint8_t>& blk_buf,
    std::vector<uint8_t>& raw_blk_tmp)
{
    if (!f || !dst || need_bytes > dst_cap || csz < kNckcStreamHeaderBytes) return false;
    uint8_t shdr[kNckcStreamHeaderBytes];
    if (std::fread(shdr, 1u, kNckcStreamHeaderBytes, f) != kNckcStreamHeaderBytes) return false;
    if (kv_codec_detail::load_u32_le(shdr) != kNckcMagic) return false;
    const uint16_t ver   = kv_codec_detail::load_u16_le(shdr + 4);
    const uint16_t flags = kv_codec_detail::load_u16_le(shdr + 6);
    const uint64_t orig  = kv_codec_detail::load_u64_le(shdr + 8);
    if (ver != kNckcVersion || flags != 0u || (orig & 1u) != 0u || orig < need_bytes) return false;

    uint64_t rem_file = csz - kNckcStreamHeaderBytes;
    size_t produced = 0u;
    raw_blk_tmp.resize(kNckcBlockBytes);

    while (produced < need_bytes) {
        if (rem_file < kNckcBlockHeaderBytes) return false;
        uint8_t bhdr[kNckcBlockHeaderBytes];
        if (std::fread(bhdr, 1u, kNckcBlockHeaderBytes, f) != kNckcBlockHeaderBytes) return false;
        rem_file -= kNckcBlockHeaderBytes;
        if (kv_codec_detail::load_u32_le(bhdr) != kNckcMagic) return false;
        const uint32_t raw_b     = kv_codec_detail::load_u32_le(bhdr + 4);
        const uint32_t payload_b = kv_codec_detail::load_u32_le(bhdr + 8);
        if (raw_b == 0u || raw_b > kNckcBlockBytes || payload_b > raw_b || payload_b > rem_file) return false;

        blk_buf.resize(kNckcBlockHeaderBytes + payload_b);
        std::memcpy(blk_buf.data(), bhdr, kNckcBlockHeaderBytes);
        if (std::fread(blk_buf.data() + kNckcBlockHeaderBytes, 1u, payload_b, f) != payload_b) return false;
        rem_file -= payload_b;

        size_t consumed = 0u, prod_blk = 0u;
        const size_t rem_need = need_bytes - produced;
        if (raw_b <= rem_need) {
            if (!kv_codec_detail::decompress_block(
                    blk_buf.data(), blk_buf.size(),
                    dst + produced, dst_cap - produced,
                    consumed, prod_blk)) {
                return false;
            }
            produced += prod_blk;
        } else {
            // Partial final block: decode into scratch and copy only exact prefix bytes needed.
            if (!kv_codec_detail::decompress_block(
                    blk_buf.data(), blk_buf.size(),
                    raw_blk_tmp.data(), kNckcBlockBytes,
                    consumed, prod_blk) || prod_blk < rem_need) {
                return false;
            }
            std::memcpy(dst + produced, raw_blk_tmp.data(), rem_need);
            produced += rem_need;
        }
    }

    if (rem_file > 0u) {
        if (std::fseek(f, static_cast<long>(rem_file), SEEK_CUR) != 0) return false;
    }
    return true;
}

} // namespace strata::nemochonk::c6_warm
