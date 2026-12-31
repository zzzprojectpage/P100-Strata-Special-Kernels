#pragma once
// ============================================================================
// r7a2_dense_vmm.hpp — Item R7a2: 2 MiB-Granular Contiguous Dense VMM Arena
//
// Strictly [KL=0] lossless:
//   Replaces GpuCtx::dense_slabs (16/64 MiB independent cudaMalloc slabs, which
//   stranded tail=23.94 MiB inside the final 64 MiB slab -> cap=3712, used=3688.06)
//   with a single contiguous NcVmmRange-backed 2 MiB-granular bump arena.
//   Physical tail waste is strictly < 2.00 MiB (avg 1.00 MiB), unlocking ~22 MiB
//   (+7 permanent hot MoE slabs/GPU = +21 fleet-wide) at 100% EAGLE3_Q8=1 accuracy!
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace r7a2 {

static inline bool dense_vmm_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_DENSE_VMM_ARENA");
        return v ? (std::atoi(v) != 0) : false;
    }();
    return on;
}

// Generic 2 MiB-granular bump allocator (RangeT satisfies:
//   bool reserve(int dev_id, uint64_t bytes);
//   void release();
//   uint64_t gran() const;
//   int64_t chunks() const;
//   bool is_mapped(int64_t idx) const;
//   bool map_new_chunk(int64_t idx);   // wraps nc_vmm_chunk_new + vmm.map(idx, h)
//   uint8_t* base_ptr() const;
// ).
// Unit-testable on host with a mock RangeT, and drop-in in GpuCtx on sm_60.
template <class RangeT>
struct DenseVmmBump {
    RangeT range{};
    size_t reserve_bytes = 0;
    size_t used_bytes    = 0;
    size_t mapped_bytes  = 0;
    size_t calls         = 0;
    bool   active        = false;
    bool   failed        = false;

    static constexpr size_t kAlign = 256u;

    void reset() {
        range.release();
        reserve_bytes = 0;
        used_bytes    = 0;
        mapped_bytes  = 0;
        calls         = 0;
        active        = false;
        failed        = false;
    }

    bool init(int dev_id, size_t va_reserve_bytes = (6ULL << 30)) {
        reset();
        if (!range.reserve(dev_id, (uint64_t)va_reserve_bytes)) {
            failed = true;
            return false;
        }
        reserve_bytes = (size_t)((uint64_t)range.chunks() * range.gran());
        active = true;
        return true;
    }

    // Returns 256B-aligned pointer inside contiguous VA range, mapping only
    // the exact 2 MiB physical chunks needed. Returns nullptr on OOM/fallback.
    uint8_t* alloc(size_t bytes, std::string& err) {
        if (!active || failed || bytes == 0) return nullptr;
        const size_t align_b = (bytes + (kAlign - 1u)) & ~(kAlign - 1u);
        if (align_b > reserve_bytes || used_bytes > reserve_bytes - align_b) {
            err = "dense_vmm_arena VA exhausted";
            return nullptr;
        }
        const size_t gran = (size_t)range.gran();
        const size_t need_end = used_bytes + align_b;
        const size_t need_mapped = (need_end + gran - 1u) & ~(gran - 1u);
        while (mapped_bytes < need_mapped) {
            const int64_t ci = (int64_t)(mapped_bytes / gran);
            if (!range.map_new_chunk(ci)) {
                err = "dense_vmm_arena map_new_chunk failed at chunk " + std::to_string(ci);
                return nullptr;
            }
            mapped_bytes += gran;
        }
        uint8_t* ret = range.base_ptr() + used_bytes;
        used_bytes = need_end;
        calls += 1;
        return ret;
    }

    size_t tail_bytes() const noexcept {
        return (mapped_bytes >= used_bytes) ? (mapped_bytes - used_bytes) : 0;
    }
};

} // namespace r7a2
