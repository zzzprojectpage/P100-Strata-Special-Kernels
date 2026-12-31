#pragma once
// Item R16c — Extend DSA_GRAPH_LONG (dsa_reg=5) across 64K-262K Decode (KL=0, 0 extra VRAM!)
// Env toggle: STRATA_NC_DSA_GRAPH_262K=0 (default 0).
//
// Eliminates the eager max_kv_d >= 65536 fallback (nc_engine.cu:13987), which currently kicks
// 64K-262K decode out of CUDA Graphs into an unbatched for(t) loop of 14 kernels + 4 memsets/layer
// (112 kernels + 32 memsets/step across 8 DSA layers @ T=2!).
//
// Features:
//   - Batched across y=t reading pos_start/score_stride from NcDsaMeta (100% CUDA-graph safe!).
//   - Exact same 11+11+10-bit ascending-order KL=0 algorithm as nc_kernels.cu:11324-11339.
//   - Fused g_hist zero-clear inside k_dsa_find_bin11_y_clear (drops 2nd cudaMemsetAsync node!).
//   - Safe cand_cap bounds check in emit11_ballot_y_ptr_cap and all p2 kernels (fixes latent
//     unchecked g_cand[base+...] write at nc_kernels.cu:11180 for >=65K!).
//   - Zero extra VRAM (reuses g.d_idx_topk_scratch with cand_per_t = min(max_ctx, 65536)).

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <algorithm>

namespace strata::nemochonk::r16c {

struct alignas(16) DsaMeta16 {
    int32_t  pos_start;
    int32_t  score_stride;
    uint64_t tree_mask_packed;
};
static_assert(sizeof(DsaMeta16) == 16, "DsaMeta16 must match NcDsaMeta (16 B)");

__device__ __forceinline__ uint32_t r16c_float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// 1) Fused find_bin11 + clear g_hist for p2 (eliminates 2nd cudaMemsetAsync graph node!).
// Grid: T, Block: 256.
__global__ void __launch_bounds__(256, 2)
k_dsa_find_bin11_y_clear(uint32_t* __restrict__ g_hist_base,
                         uint32_t* __restrict__ g_meta_base, int topk) {
    const int t = blockIdx.x;
    uint32_t* g_hist = g_hist_base + (size_t)t * 2048u;
    uint32_t* g_meta = g_meta_base + (size_t)t * 4u;
    __shared__ uint32_t s_h[2048];
    __shared__ uint32_t s_grp[256];
    const int tid = threadIdx.x;
    uint4* g4 = reinterpret_cast<uint4*>(g_hist);
    uint4* s4 = reinterpret_cast<uint4*>(s_h);
    s4[tid]       = g4[tid];
    s4[tid + 256] = g4[tid + 256];
    __syncthreads();
    // Safe: all 2048 bins are now in s_h; clear g_hist in-place for pass 2 atomicAdd!
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    g4[tid]       = z4;
    g4[tid + 256] = z4;
    const int b_hi = 2047 - tid * 8;
    uint32_t gsum = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) gsum += s_h[b_hi - k];
    s_grp[tid] = gsum;
    __syncthreads();
    if (tid == 0) {
        uint32_t rem = (uint32_t)topk;
        uint32_t chosen = 0;
        #pragma unroll 1
        for (int g = 0; g < 256; ++g) {
            uint32_t gs = s_grp[g];
            if (gs >= rem) {
                int bh = 2047 - g * 8;
                for (int k = 0; k < 8; ++k) {
                    uint32_t c = s_h[bh - k];
                    if (c >= rem) { chosen = (uint32_t)(bh - k); break; }
                    rem -= c;
                }
                break;
            }
            rem -= gs;
        }
        g_meta[0] = chosen;
        g_meta[1] = rem;
        g_meta[2] = 0u;
        g_meta[3] = 0u;
    }
}

// 2) Bounds-checked batched emit11_ballot_y_ptr (prevents g_cand OOB at >=65K!).
// Grid: dim3(nb_fixed, T), Block: 256. Exact ascending-order bin>bound emission.
__global__ void __launch_bounds__(256)
k_dsa_emit11_ballot_y_ptr_cap(const float* __restrict__ scores,
                              const DsaMeta16* __restrict__ d_meta, int topk,
                              uint32_t* __restrict__ g_meta_base,
                              int32_t* __restrict__ topk_out,
                              uint32_t* __restrict__ g_cand_base,
                              int cand_stride) {
    const int t = blockIdx.y;
    const int pos_start    = __ldg(&d_meta->pos_start);
    const int score_stride = __ldg(&d_meta->score_stride);
    const int kv_len_t     = pos_start + t + 1;
    if ((int)(blockIdx.x * 256) >= kv_len_t) return;

    const float* sc_t = scores + (int64_t)t * score_stride;
    uint32_t* g_meta  = g_meta_base + (size_t)t * 4u;
    int32_t* out_t    = topk_out + (int64_t)t * topk;
    uint32_t* g_cand  = g_cand_base + (size_t)t * (size_t)cand_stride;
    const uint32_t cand_cap = (uint32_t)cand_stride;

    const uint32_t bound = g_meta[0];
    const int lane = threadIdx.x & 31;
    const int stride = gridDim.x * 256;
    for (int j0 = blockIdx.x * 256; j0 < kv_len_t; j0 += stride) {
        int j = j0 + threadIdx.x;
        bool gt = false, eq = false;
        if (j < kv_len_t) {
            uint32_t bin = r16c_float_to_ordered_u32(__ldg(sc_t + j)) >> 21;
            gt = (bin > bound); eq = (bin == bound);
        }
        uint32_t mg = __ballot_sync(0xFFFFFFFFu, gt);
        if (mg) {
            uint32_t base = 0;
            if (lane == 0) base = atomicAdd(&g_meta[2], __popc(mg));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (gt) {
                uint32_t p = base + __popc(mg & ((1u << lane) - 1u));
                if ((int)p < topk) out_t[p] = j;
            }
        }
        uint32_t me = __ballot_sync(0xFFFFFFFFu, eq);
        if (me) {
            uint32_t base = 0;
            if (lane == 0) base = atomicAdd(&g_meta[3], __popc(me));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (eq) {
                uint32_t cp = base + __popc(me & ((1u << lane) - 1u));
                if (cp < cand_cap) g_cand[cp] = (uint32_t)j;
            }
        }
    }
}

// 3) Batched pass-2 11-bit histogram over g_cand[0..min(n_cand, cand_cap)).
// Grid: dim3(32, T), Block: 256.
__global__ void __launch_bounds__(256)
k_dsa_hist11_p2_y_ptr(const float* __restrict__ scores,
                      const DsaMeta16* __restrict__ d_meta,
                      const uint32_t* __restrict__ g_meta_base,
                      const uint32_t* __restrict__ g_cand_base,
                      uint32_t* __restrict__ g_hist_base,
                      int cand_stride) {
    const int t = blockIdx.y;
    const uint32_t* g_meta = g_meta_base + (size_t)t * 4u;
    const uint32_t n_cand  = min(g_meta[3], (uint32_t)cand_stride);
    const uint32_t rem0    = g_meta[1];
    if (rem0 == 0u || n_cand == 0u) return;

    const int score_stride = __ldg(&d_meta->score_stride);
    const float* sc_t      = scores + (int64_t)t * score_stride;
    const uint32_t* g_cand = g_cand_base + (size_t)t * (size_t)cand_stride;
    uint32_t* g_hist       = g_hist_base + (size_t)t * 2048u;

    __shared__ uint32_t s[2048];
    for (int b = threadIdx.x; b < 2048; b += 256) s[b] = 0u;
    __syncthreads();
    const int stride = gridDim.x * 256;
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < n_cand; i += stride) {
        const uint32_t bin2 = (r16c_float_to_ordered_u32(__ldg(sc_t + g_cand[i])) >> 10) & 0x7FFu;
        atomicAdd(&s[bin2], 1u);
    }
    __syncthreads();
    for (int b = threadIdx.x; b < 2048; b += 256) {
        uint32_t c = s[b];
        if (c) atomicAdd(&g_hist[b], c);
    }
}

// 4) Batched pass-2 find_bin11. Grid: T, Block: 256.
__global__ void __launch_bounds__(256, 2)
k_dsa_find_bin11_p2_y(const uint32_t* __restrict__ g_hist_base,
                      uint32_t* __restrict__ g_meta_base) {
    const int t = blockIdx.x;
    const uint32_t* g_hist = g_hist_base + (size_t)t * 2048u;
    uint32_t* g_meta       = g_meta_base + (size_t)t * 4u;
    __shared__ uint32_t s_h[2048], s_grp[256];
    const int tid = threadIdx.x;
    const uint4* g4 = reinterpret_cast<const uint4*>(g_hist);
    uint4* s4 = reinterpret_cast<uint4*>(s_h);
    s4[tid]       = g4[tid];
    s4[tid + 256] = g4[tid + 256];
    __syncthreads();
    int b_hi = 2047 - tid * 8;
    uint32_t gs = 0u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) gs += s_h[b_hi - k];
    s_grp[tid] = gs;
    __syncthreads();
    if (tid == 0) {
        uint32_t rem = g_meta[1], chosen = 0u;
        if (rem > 0u) {
            #pragma unroll 1
            for (int g = 0; g < 256; ++g) {
                uint32_t v = s_grp[g];
                if (v >= rem) {
                    int bh = 2047 - g * 8;
                    for (int k = 0; k < 8; ++k) {
                        uint32_t c = s_h[bh - k];
                        if (c >= rem) { chosen = (uint32_t)(bh - k); break; }
                        rem -= c;
                    }
                    break;
                }
                rem -= v;
            }
        }
        g_meta[0] = chosen;
        g_meta[1] = rem;
    }
}

// 5) Batched pass-2 strictly-greater ballot emission. Grid: dim3(32, T), Block: 256.
__global__ void __launch_bounds__(256)
k_dsa_finish22_gt_ballot_y_ptr(const float* __restrict__ scores,
                               const DsaMeta16* __restrict__ d_meta, int topk,
                               uint32_t* __restrict__ g_meta_base,
                               const uint32_t* __restrict__ g_cand_base,
                               int32_t* __restrict__ topk_out,
                               int cand_stride) {
    const int t = blockIdx.y;
    uint32_t* g_meta       = g_meta_base + (size_t)t * 4u;
    const uint32_t bound2  = g_meta[0];
    const uint32_t rem0    = g_meta[1];
    const uint32_t n_cand  = min(g_meta[3], (uint32_t)cand_stride);
    if (rem0 == 0u || n_cand == 0u) return;

    const int score_stride = __ldg(&d_meta->score_stride);
    const float* sc_t      = scores + (int64_t)t * score_stride;
    const uint32_t* g_cand = g_cand_base + (size_t)t * (size_t)cand_stride;
    int32_t* out_t         = topk_out + (int64_t)t * topk;

    const int lane = threadIdx.x & 31;
    const int stride = gridDim.x * 256;
    for (uint32_t i0 = blockIdx.x * 256; i0 < n_cand; i0 += stride) {
        uint32_t i = i0 + threadIdx.x;
        bool gt = false; uint32_t j = 0u;
        if (i < n_cand) {
            j = g_cand[i];
            gt = (((r16c_float_to_ordered_u32(__ldg(sc_t + j)) >> 10) & 0x7FFu) > bound2);
        }
        uint32_t mg = __ballot_sync(0xFFFFFFFFu, gt);
        if (mg) {
            uint32_t base = 0u;
            if (lane == 0) base = atomicAdd(&g_meta[2], __popc(mg));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (gt) {
                uint32_t p = base + __popc(mg & ((1u << lane) - 1u));
                if ((int)p < topk) out_t[p] = (int32_t)j;
            }
        }
    }
}

// 6) Batched pass-2 exact 10-bit tie finish. Grid: T, Block: 256.
__global__ void __launch_bounds__(256)
k_dsa_finish22_eq_y_ptr(const float* __restrict__ scores,
                        const DsaMeta16* __restrict__ d_meta, int topk,
                        const uint32_t* __restrict__ g_meta_base,
                        const uint32_t* __restrict__ g_cand_base,
                        int32_t* __restrict__ topk_out,
                        int cand_stride) {
    const int t = blockIdx.x;
    const uint32_t* g_meta = g_meta_base + (size_t)t * 4u;
    const uint32_t bound2  = g_meta[0];
    const uint32_t rem0    = g_meta[1];
    const uint32_t out_now = g_meta[2];
    const uint32_t n_cand  = min(g_meta[3], (uint32_t)cand_stride);
    if (rem0 == 0u || (int)out_now >= topk) return;

    const int score_stride = __ldg(&d_meta->score_stride);
    const float* sc_t      = scores + (int64_t)t * score_stride;
    const uint32_t* g_cand = g_cand_base + (size_t)t * (size_t)cand_stride;
    int32_t* out_t         = topk_out + (int64_t)t * topk;

    const uint32_t need = (uint32_t)topk - out_now;
    __shared__ uint32_t s[1024], s_th, s_wc;
    const int tid = threadIdx.x;
    for (int b = tid; b < 1024; b += 256) s[b] = 0u;
    if (tid == 0) s_wc = out_now;
    __syncthreads();
    for (uint32_t i = (uint32_t)tid; i < n_cand; i += 256u) {
        uint32_t key = r16c_float_to_ordered_u32(__ldg(sc_t + g_cand[i]));
        if (((key >> 10) & 0x7FFu) == bound2) atomicAdd(&s[key & 0x3FFu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t r = need, ch = 0u;
        for (int b = 1023; b >= 0; --b) {
            uint32_t c = s[b];
            if (c >= r) { ch = (uint32_t)b; break; }
            r -= c;
        }
        s_th = ch;
    }
    __syncthreads();
    const uint32_t th = s_th;
    for (uint32_t i = (uint32_t)tid; i < n_cand; i += 256u) {
        uint32_t j = g_cand[i];
        uint32_t key = r16c_float_to_ordered_u32(__ldg(sc_t + j));
        if (((key >> 10) & 0x7FFu) == bound2 && (key & 0x3FFu) > th) {
            uint32_t p = atomicAdd(&s_wc, 1u);
            if ((int)p < topk) out_t[p] = (int32_t)j;
        }
    }
    __syncthreads();
    for (uint32_t i = (uint32_t)tid; i < n_cand; i += 256u) {
        uint32_t j = g_cand[i];
        uint32_t key = r16c_float_to_ordered_u32(__ldg(sc_t + j));
        if (((key >> 10) & 0x7FFu) == bound2 && (key & 0x3FFu) == th) {
            uint32_t p = atomicAdd(&s_wc, 1u);
            if ((int)p < topk) out_t[p] = (int32_t)j;
        }
    }
}

// Helper: pick nb_fixed so dim3(nb_fixed, T) saturates 56 SMs cleanly at 64K-262K.
inline int nb_fixed_p2(int T) {
    if (T <= 1) return 56;
    if (T == 2) return 28;
    if (T == 3) return 19;
    return 16;
}

inline bool env_dsa_graph_262k() {
    static const bool v = [] {
        const char* s = std::getenv("STRATA_NC_DSA_GRAPH_262K");
        return s ? (std::atoi(s) != 0) : false;
    }();
    return v;
}

} // namespace strata::nemochonk::r16c
