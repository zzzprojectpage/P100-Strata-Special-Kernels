#pragma once
// ============================================================================
// nc_vision_pixtral.cuh — Zero-Malloc Layer-Streaming P100 GPU Pixtral ViT
//
// Target: sm_60 (Pascal P100, 125 W, NO Tensor Cores, NO DP4A).
// Supports BOTH:
//   - mmproj-BF16.gguf (primary, F32 norms/patch/merger + BF16 blk/proj, cos >= 0.9999)
//   - mmproj-Q8_0.gguf (fallback, F32 norms/patch + Q8_0 blk/merger/proj, cos >= 0.9975)
//
// Zero permanent VRAM (0 B cudaMalloc for P <= 4,500 patches):
//   Uses caller-supplied post-R7c idle prefill scratch buffers:
//     d_fp8_deq    >= 36 MiB (max tensor dequant/convert: 32 MiB F16 merger, 24 MiB FFN)
//     d_moe_inter  >= 40 MiB (K+V+attn_sc during attn; gate+up during FFN; merger/proj)
//     d_streams    >= 18 MiB (persistent x_f16 across all 30 blocks, P<=4500)
//     d_act[0..7]  >= 3 MiB each (d_emb_in..d_routed_out: q/o/xnorm/acc/p/meta/proj)
//     d_h2d_stage  >= 2 * stage_half (e.g. d_cold_stage 19.125 MiB -> 2 x 9.5 MiB)
//   Optional hi_res_buf (or borrow callback) enables P > 4,500 up to 1540x1540 (12,100).
//
// Numeric safety (strictly lossless/near-exact):
//   - All GEMMs default to cublasGemmEx(..., CUDA_R_16F, ..., CUBLAS_COMPUTE_32F)
//     (FP32 accumulation prevents FP16 65504 overflow; optional hybrid=false default).
//   - Tiled FlashAttention uses FP32 online softmax (m, l) and FP32 V accumulation.
//   - 2D RoPE matches llama.cpp clip.cpp:build_rope_2d (interleave_freq=true, normal pairs).
//   - Merger matches pixtral.cpp:36-43 im2col unfold (d*4 + dy*2 + dx).
//   - Projector uses exact GELU (tanh approximation matching ggml_gelu).
//   - Splices v.token_embd.img_break after every row except the last row.
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace nc_vit {

// GGUF tensor types we support
static constexpr uint32_t GGUF_T_F32  = 0;
static constexpr uint32_t GGUF_T_F16  = 1;
static constexpr uint32_t GGUF_T_Q8_0 = 8;
static constexpr uint32_t GGUF_T_BF16 = 30;

struct TensorDesc {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t offset = 0; // relative to data_off
    uint64_t nbytes = 0;
};

struct PixtralConfig {
    int n_layers   = 30;
    int dim        = 2048;
    int ffn_dim    = 6144;
    int n_heads    = 16;
    int head_dim   = 128;
    int patch_size = 14;
    int n_merge    = 2;
    int proj_dim   = 3072;
    float eps      = 1e-5f;
    float rope_theta = 10000.0f;
};

// Caller-supplied idle scratch pointers (zero permanent VRAM!).
// Note: d_act[0..7] correspond to d_emb_in, d_normed, d_shortcut, d_mixer_out,
//       d_ffn_in, d_ffn_out, d_shared_out, d_routed_out (each >= 3 MiB).
//       d_gdp_fused is NOT listed because post-R7c it aliases inside d_moe_inter.
struct ScratchView {
    cublasHandle_t cublas = nullptr;
    cudaStream_t   stream = nullptr;       // compute stream
    void*  d_fp8_deq      = nullptr;       // >= 36 MiB
    size_t fp8_deq_bytes  = 0;
    void*  d_moe_inter    = nullptr;       // >= 40 MiB
    size_t moe_inter_bytes = 0;
    void*  d_streams      = nullptr;       // >= 18 MiB
    size_t streams_bytes  = 0;
    void*  d_act[8]       = {};            // 8 x >= 3 MiB independent buffers
    size_t act_bytes      = 0;
    void*  d_h2d_stage    = nullptr;       // contiguous staging (e.g. d_cold_stage, >= 8 MiB)
    size_t h2d_stage_bytes = 0;
    // Optional transient high-res borrow callback (only invoked if P > max_p_base)
    void*  borrow_ctx     = nullptr;
    void* (*borrow_fn)(void* ctx, size_t need_bytes, size_t* out_bytes) = nullptr;
    void   (*release_fn)(void* ctx) = nullptr;
};

// ============================================================================
// CUDA Kernels (sm_60 friendly, FP32 accumulation throughout)
// ============================================================================
__device__ __forceinline__ float vit_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ float vit_f16_to_f32(uint16_t h) {
    __half hv;
    memcpy(&hv, &h, 2);
    return __half2float(hv);
}

__device__ __forceinline__ float vit_gelu_tanh(float x) {
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    float x3 = x * x * x;
    return 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * (x + 0.044715f * x3)));
}

__device__ __forceinline__ float vit_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float vit_warp_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

__device__ __forceinline__ float vit_warp_max(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
    return v;
}

// Weight conversion kernels -> __half row-major [N, K] (compatible with cublasGemmEx OP_T)
__global__ void __launch_bounds__(256)
k_vit_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void __launch_bounds__(256)
k_vit_bf16_to_f16(const uint16_t* __restrict__ src, __half* __restrict__ dst, int64_t n4) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n4) return;
    const uint2 bv = __ldg(reinterpret_cast<const uint2*>(src) + i);
    const float f0 = vit_bf16_to_f32((uint16_t)(bv.x & 0xFFFFu));
    const float f1 = vit_bf16_to_f32((uint16_t)(bv.x >> 16));
    const float f2 = vit_bf16_to_f32((uint16_t)(bv.y & 0xFFFFu));
    const float f3 = vit_bf16_to_f32((uint16_t)(bv.y >> 16));
    const __half2 h0 = __floats2half2_rn(f0, f1);
    const __half2 h1 = __floats2half2_rn(f2, f3);
    uint2 o;
    memcpy(&o.x, &h0, 4);
    memcpy(&o.y, &h1, 4);
    reinterpret_cast<uint2*>(dst)[i] = o;
}

__global__ void __launch_bounds__(256)
k_vit_bf16_to_f16_tail(const uint16_t* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(vit_bf16_to_f32(src[i]));
}

// Q8_0 block: 2-byte FP16 scale d + 32 int8 qs = 34 bytes
__global__ void __launch_bounds__(256)
k_vit_q8_0_to_f16(const uint8_t* __restrict__ src, __half* __restrict__ dst, int64_t n_blocks) {
    const int64_t bi = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bi >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const uint8_t* blk = src + bi * 34;
    uint16_t dbits;
    memcpy(&dbits, blk, 2);
    const float d = vit_f16_to_f32(dbits);
    const int8_t q = static_cast<int8_t>(blk[2 + lane]);
    dst[bi * 32 + lane] = __float2half_rn(d * (float)q);
}

// Patch embedding: inp_chw is [3, ny, nx] FP32 (ny=py*14, nx=px*14),
// patch_w is [D, 3, 14, 14] FP32 (ggml dims: (14, 14, 3, D)).
// Output x_f16 is [P, D] FP16 where p = py * n_px + px.
__global__ void __launch_bounds__(256)
k_vit_patch_embed(const float* __restrict__ inp_chw,
                  const float* __restrict__ patch_w,
                  __nv_bfloat16* __restrict__ x_bf16,
                  int n_px, int n_py, int ps, int D) {
    const int p = blockIdx.y;
    const int py = p / n_px;
    const int px = p - py * n_px;
    const int nx = n_px * ps;
    const int ny = n_py * ps;
    const int y0 = py * ps;
    const int x0 = px * ps;
    const int p_elems = 3 * ps * ps; // 588
    for (int d = blockIdx.x * 256 + threadIdx.x; d < D; d += gridDim.x * 256) {
        const float* wd = patch_w + (int64_t)d * p_elems;
        float acc = 0.0f;
        for (int c = 0; c < 3; ++c) {
            const float* ic = inp_chw + (int64_t)c * ny * nx;
            const float* wc = wd + c * ps * ps;
            for (int ky = 0; ky < ps; ++ky) {
                const float* ir = ic + (int64_t)(y0 + ky) * nx + x0;
                const float* wr = wc + ky * ps;
                for (int kx = 0; kx < ps; ++kx) {
                    acc = fmaf(ir[kx], wr[kx], acc);
                }
            }
        }
        x_bf16[(int64_t)p * D + d] = __float2bfloat16_rn(acc);
    }
}

// RMSNorm: src [M, D] FP16, w [D] FP32 -> dst [M, D] FP16 (in-place safe if src == dst)
__global__ void __launch_bounds__(256)
k_vit_rmsnorm_f16(const __half* src,
                  const float* __restrict__ w,
                  __half* dst,
                  int M, int D, float eps) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const __half* sr = src + (int64_t)row * D;
    __half* dr = dst + (int64_t)row * D;
    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = __half2float(sr[d]);
        sq = fmaf(v, v, sq);
    }
    sq = vit_warp_sum(sq);
    __shared__ float s_sum[8];
    if (lane == 0) s_sum[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_sum[lane] : 0.0f;
        v = vit_warp_sum(v);
        if (lane == 0) s_sum[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int d = tid; d < D; d += 256) {
        dr[d] = __float2half_rn(__half2float(sr[d]) * inv * w[d]);
    }
}

// 2D interleaved RoPE matching llama.cpp clip.cpp:build_rope_2d (interleave_freq=true, normal pairs).
// Tensor layout: [M, H, hd] FP16. Row r corresponds to patch index p = p0 + r.
// First half [0..hd/2-1] uses pos_h = py with freq_base^(-4j/hd);
// Second half [hd/2..hd-1] uses pos_w = px with freq_base^(-(4j+2)/hd).
__global__ void __launch_bounds__(256)
k_vit_rope2d_f16(__half* __restrict__ qk,
                 int p0, int M, int n_px, int H, int hd,
                 float log_base, float q_scale) {
    const int mh = blockIdx.x;
    if (mh >= M * H) return;
    const int r = mh / H;
    const int p = p0 + r;
    const int py = p / n_px;
    const int px = p - py * n_px;
    const int half_d = hd >> 1;   // 64
    const int qtr_d  = hd >> 2;   // 32 pairs per axis
    __half* ptr = qk + (int64_t)mh * hd;
    for (int j = threadIdx.x; j < qtr_d; j += blockDim.x) {
        // First half: pos_h = py, exponent = -4*j / hd
        const float freq0 = expf(log_base * (float)(-4 * j) / (float)hd);
        const float ang0  = (float)py * freq0;
        float s0, c0; sincosf(ang0, &s0, &c0);
        const float x0 = __half2float(ptr[2 * j + 0]) * q_scale;
        const float x1 = __half2float(ptr[2 * j + 1]) * q_scale;
        ptr[2 * j + 0] = __float2half_rn(x0 * c0 - x1 * s0);
        ptr[2 * j + 1] = __float2half_rn(x0 * s0 + x1 * c0);
        // Second half: pos_w = px, exponent = -(4*j + 2) / hd
        const float freq1 = expf(log_base * (float)(-(4 * j + 2)) / (float)hd);
        const float ang1  = (float)px * freq1;
        float s1, c1; sincosf(ang1, &s1, &c1);
        const float y0 = __half2float(ptr[half_d + 2 * j + 0]) * q_scale;
        const float y1 = __half2float(ptr[half_d + 2 * j + 1]) * q_scale;
        ptr[half_d + 2 * j + 0] = __float2half_rn(y0 * c1 - y1 * s1);
        ptr[half_d + 2 * j + 1] = __float2half_rn(y0 * s1 + y1 * c1);
    }
}

// Residual add: x_f16[i] += y_f16[i] (FP32 add)
__global__ void __launch_bounds__(256)
k_vit_rmsnorm_bf16_to_f16(const __nv_bfloat16* src,
                          const float* __restrict__ w,
                          __half* dst,
                          int M, int D, float eps) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const __nv_bfloat16* sr = src + (int64_t)row * D;
    __half* dr = dst + (int64_t)row * D;
    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = __bfloat162float(sr[d]);
        sq = fmaf(v, v, sq);
    }
    sq = vit_warp_sum(sq);
    __shared__ float s_sum[8];
    if (lane == 0) s_sum[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_sum[lane] : 0.0f;
        v = vit_warp_sum(v);
        if (lane == 0) s_sum[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    // Safe for in-place when reinterpret_cast<void*>(src)==reinterpret_cast<void*>(dst) (D<=2048)
    __shared__ float s_x[2048];
    if (D <= 2048) {
        for (int d = tid; d < D; d += 256) s_x[d] = __bfloat162float(sr[d]);
        __syncthreads();
        for (int d = tid; d < D; d += 256) dr[d] = __float2half_rn(s_x[d] * inv * w[d]);
    } else {
        for (int d = tid; d < D; d += 256) dr[d] = __float2half_rn(__bfloat162float(sr[d]) * inv * w[d]);
    }
}

__global__ void __launch_bounds__(256)
k_vit_rmsnorm_bf16_inplace(__nv_bfloat16* src,
                           const float* __restrict__ w,
                           int M, int D, float eps) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    __nv_bfloat16* sr = src + (int64_t)row * D;
    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = __bfloat162float(sr[d]);
        sq = fmaf(v, v, sq);
    }
    sq = vit_warp_sum(sq);
    __shared__ float s_sum[8];
    if (lane == 0) s_sum[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_sum[lane] : 0.0f;
        v = vit_warp_sum(v);
        if (lane == 0) s_sum[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int d = tid; d < D; d += 256) sr[d] = __float2bfloat16_rn(__bfloat162float(sr[d]) * inv * w[d]);
}

__global__ void __launch_bounds__(256)
k_vit_add_f32_to_bf16(__nv_bfloat16* __restrict__ x, const float* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + y[i]);
}

__global__ void __launch_bounds__(256)
k_vit_add_f16(__half* __restrict__ x, const __half* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = __float2half_rn(__half2float(x[i]) + __half2float(y[i]));
}

// SwiGLU in-place: gate[i] = silu(gate[i]) * up[i] (FP32)
__global__ void __launch_bounds__(256)
k_vit_swiglu_f16(__half* __restrict__ gate, const __half* __restrict__ up, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float g = __half2float(gate[i]);
        float u = __half2float(up[i]);
        gate[i] = __float2half_rn(vit_silu(g) * u);
    }
}

// GELU in-place: x[i] = gelu_tanh(x[i]) (FP32)
__global__ void __launch_bounds__(256)
k_vit_gelu_f16(__half* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = __float2half_rn(vit_gelu_tanh(__half2float(x[i])));
}

// Softmax (full bidirectional, 1 row per CTA) on FP32 scores [Q_tile, P] -> FP16 P_out [Q_tile, P]
__global__ void __launch_bounds__(256)
k_vit_softmax_f32_to_f16(const float* __restrict__ S, __half* __restrict__ P_out, int Q_tile, int P) {
    const int q = blockIdx.x;
    if (q >= Q_tile) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float* sr = S + (int64_t)q * P;
    __half* pr = P_out + (int64_t)q * P;
    float mx = -FLT_MAX;
    for (int j = tid; j < P; j += 256) mx = fmaxf(mx, sr[j]);
    mx = vit_warp_max(mx);
    __shared__ float s_red[8];
    __shared__ float s_max, s_inv;
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : -FLT_MAX;
        v = vit_warp_max(v);
        if (lane == 0) s_max = v;
    }
    __syncthreads();
    const float rmax = s_max;
    float sum = 0.0f;
    for (int j = tid; j < P; j += 256) sum += expf(sr[j] - rmax);
    sum = vit_warp_sum(sum);
    if (lane == 0) s_red[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = vit_warp_sum(v);
        if (lane == 0) s_inv = (v > 0.0f) ? (1.0f / v) : 0.0f;
    }
    __syncthreads();
    const float inv = s_inv;
    for (int j = tid; j < P; j += 256) pr[j] = __float2half_rn(expf(sr[j] - rmax) * inv);
}

// Convert FP32 [Q_tile, hd] -> FP16 interleaved inside o_buf [Q_tile, H, hd] at head h
__global__ void __launch_bounds__(256)
k_vit_scatter_head_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst,
                              int Q_tile, int H, int hd, int h) {
    const int64_t tot = (int64_t)Q_tile * hd;
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= tot) return;
    const int q = (int)(i / hd);
    const int d = (int)(i - (int64_t)q * hd);
    dst[((int64_t)q * H + h) * hd + d] = __float2half_rn(src[i]);
}

__global__ void __launch_bounds__(256)
k_vit_scatter_head_f16_to_f16(const __half* __restrict__ src, __half* __restrict__ dst,
                              int Q_tile, int H, int hd, int h) {
    const int64_t tot = (int64_t)Q_tile * hd;
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= tot) return;
    const int q = (int)(i / hd);
    const int d = (int)(i - (int64_t)q * hd);
    dst[((int64_t)q * H + h) * hd + d] = src[i];
}

// 2x2 patch merger im2col matching pixtral.cpp:36-43:
// src is [n_py*n_px, D] FP16 (post mm.input_norm).
// dst is [my*mx, 4*D] FP16 where (d*2 + dy)*2 + dx = col index (ggml im2col order: kx, ky, c).
__global__ void __launch_bounds__(256)
k_vit_merge_im2col_f16(const __half* __restrict__ src,
                       __half* __restrict__ dst,
                       int n_px, int n_py, int D, int n_merge) {
    const int mx = n_px / n_merge;
    const int my = n_py / n_merge;
    const int mp = blockIdx.y; // 0..my*mx-1
    if (mp >= my * mx) return;
    const int gy = mp / mx;
    const int gx = mp - gy * mx;
    const int out_d = D * n_merge * n_merge;
    __half* dr = dst + (int64_t)mp * out_d;
    const int m2 = n_merge * n_merge;
    for (int d = blockIdx.x * 256 + threadIdx.x; d < D; d += gridDim.x * 256) {
        for (int dy = 0; dy < n_merge; ++dy) {
            for (int dx = 0; dx < n_merge; ++dx) {
                const int py = gy * n_merge + dy;
                const int px = gx * n_merge + dx;
                const int p = py * n_px + px;
                dr[d * m2 + dy * n_merge + dx] = src[(int64_t)p * D + d];
            }
        }
    }
}

// Splice [IMG_BREAK] tokens after each merged row except the last:
// src [my*mx, proj_dim] FP16, img_break [proj_dim] FP32 -> dst [my*mx + my - 1, proj_dim] FP32
__global__ void __launch_bounds__(256)
k_vit_splice_img_break(const __half* __restrict__ src,
                       const float* __restrict__ img_break,
                       float* __restrict__ dst,
                       int mx, int my, int proj_dim) {
    const int out_row = blockIdx.y;
    const int stride = mx + 1;
    const int gy = out_row / stride;
    const int gx = out_row - gy * stride;
    const int n_out = my * mx + my - 1;
    if (out_row >= n_out) return;
    const bool is_break = (gx == mx);
    float* dr = dst + (int64_t)out_row * proj_dim;
    if (is_break) {
        for (int d = blockIdx.x * 256 + threadIdx.x; d < proj_dim; d += gridDim.x * 256) {
            dr[d] = img_break[d];
        }
    } else {
        const __half* sr = src + (int64_t)(gy * mx + gx) * proj_dim;
        for (int d = blockIdx.x * 256 + threadIdx.x; d < proj_dim; d += gridDim.x * 256) {
            dr[d] = __half2float(sr[d]);
        }
    }
}

// ============================================================================
// GGUF Loader + Zero-Malloc Streaming Engine
// ============================================================================

// ---- Full IEEE-754 FP32 kernels for STRATA_NC_GPU_VISION_PREC=fp32 (0 B permanent VRAM) ----
// P5-2: Vectorized uint2 (4x BF16) -> float4 store (4x fewer memory ops vs scalar u16!)
__global__ void __launch_bounds__(256)
k_vit_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t i4 = ((int64_t)blockIdx.x * 256 + threadIdx.x) * 4;
    if (i4 + 3 < n) {
        uint2 u = __ldg(reinterpret_cast<const uint2*>(src + i4));
        float4 o;
        o.x = __uint_as_float((u.x & 0xFFFFu) << 16);
        o.y = __uint_as_float(u.x & 0xFFFF0000u);
        o.z = __uint_as_float((u.y & 0xFFFFu) << 16);
        o.w = __uint_as_float(u.y & 0xFFFF0000u);
        *reinterpret_cast<float4*>(dst + i4) = o;
    } else {
        for (int64_t i = i4; i < n; ++i) dst[i] = vit_bf16_to_f32(src[i]);
    }
}
__global__ void __launch_bounds__(256)
k_vit_q8_0_to_f32(const uint8_t* __restrict__ src, float* __restrict__ dst, int64_t n_blocks) {
    const int64_t bi = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bi >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const uint8_t* blk = src + bi * 34;
    uint16_t dbits; memcpy(&dbits, blk, 2);
    const float d = vit_f16_to_f32(dbits);
    dst[bi * 32 + lane] = d * (float)static_cast<int8_t>(blk[2 + lane]);
}
__global__ void __launch_bounds__(256)
k_vit_f16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}
__global__ void __launch_bounds__(256)
k_vit_patch_embed_f32(const float* __restrict__ inp_chw, const float* __restrict__ patch_w,
                      float* __restrict__ out, int n_px, int n_py, int ps, int D) {
    const int p = blockIdx.y, py = p / n_px, px = p - py * n_px;
    const int nx = n_px * ps, ny = n_py * ps, y0 = py * ps, x0 = px * ps, pe = 3 * ps * ps;
    for (int d = blockIdx.x * 256 + threadIdx.x; d < D; d += gridDim.x * 256) {
        const float* wd = patch_w + (int64_t)d * pe;
        float acc = 0.0f;
        for (int c = 0; c < 3; ++c) {
            const float* ic = inp_chw + (int64_t)c * ny * nx;
            const float* wc = wd + c * ps * ps;
            for (int ky = 0; ky < ps; ++ky) {
                const float* ir = ic + (int64_t)(y0 + ky) * nx + x0;
                const float* wr = wc + ky * ps;
                for (int kx = 0; kx < ps; ++kx) acc = fmaf(ir[kx], wr[kx], acc);
            }
        }
        out[(int64_t)p * D + d] = acc;
    }
}
__global__ void __launch_bounds__(256)
k_vit_rmsnorm_f32(const float* src, const float* __restrict__ w, float* dst, int M, int D, float eps) {
    const int row = blockIdx.x; if (row >= M) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float* sr = src + (int64_t)row * D; float* dr = dst + (int64_t)row * D;
    __shared__ float s_x[2048];
    __shared__ float s_sum[8];
    float sq = 0.0f;
    if (D <= 2048) {
        for (int d = tid; d < D; d += 256) { float v = sr[d]; s_x[d] = v; sq = fmaf(v, v, sq); }
    } else {
        for (int d = tid; d < D; d += 256) { float v = sr[d]; sq = fmaf(v, v, sq); }
    }
    sq = vit_warp_sum(sq);
    if (lane == 0) s_sum[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_sum[lane] : 0.0f; v = vit_warp_sum(v);
        if (lane == 0) s_sum[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    if (D <= 2048) {
        for (int d = tid; d < D; d += 256) dr[d] = s_x[d] * inv * __ldg(w + d);
    } else {
        for (int d = tid; d < D; d += 256) dr[d] = sr[d] * inv * __ldg(w + d);
    }
}
// P5-2: Precompute [n_py + n_px, qtr_d] float2(cos, sin) table ONCE per image!
__global__ void __launch_bounds__(256)
k_vit_precompute_rope2d_f32(float2* __restrict__ tbl_y, float2* __restrict__ tbl_x,
                            int n_px, int n_py, int hd, float log_base) {
    const int qtr_d = hd >> 2;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int n_y = n_py * qtr_d;
    const int n_x = n_px * qtr_d;
    if (idx < n_y) {
        const int py = idx / qtr_d, j = idx - py * qtr_d;
        const float f0 = expf(log_base * (float)(-4 * j) / (float)hd);
        float s0, c0; sincosf((float)py * f0, &s0, &c0);
        tbl_y[idx] = make_float2(c0, s0);
    }
    if (idx < n_x) {
        const int px = idx / qtr_d, j = idx - px * qtr_d;
        const float f1 = expf(log_base * (float)(-(4 * j + 2)) / (float)hd);
        float s1, c1; sincosf((float)px * f1, &s1, &c1);
        tbl_x[idx] = make_float2(c1, s1);
    }
}
__global__ void __launch_bounds__(64)
k_vit_rope2d_f32_tbl(float* __restrict__ qk, const float2* __restrict__ tbl_y,
                     const float2* __restrict__ tbl_x, int p0, int M, int n_px, int H, int hd) {
    const int mh = blockIdx.x; if (mh >= M * H) return;
    const int r = mh / H, p = p0 + r, py = p / n_px, px = p - py * n_px;
    const int half_d = hd >> 1, qtr_d = hd >> 2;
    float* ptr = qk + (int64_t)mh * hd;
    const float2* ty = tbl_y + py * qtr_d;
    const float2* tx = tbl_x + px * qtr_d;
    for (int j = threadIdx.x; j < qtr_d; j += blockDim.x) {
        const float2 cs0 = __ldg(ty + j);
        const float x0 = ptr[2 * j + 0], x1 = ptr[2 * j + 1];
        ptr[2 * j + 0] = x0 * cs0.x - x1 * cs0.y;
        ptr[2 * j + 1] = x0 * cs0.y + x1 * cs0.x;
        const float2 cs1 = __ldg(tx + j);
        const float y0 = ptr[half_d + 2 * j + 0], y1 = ptr[half_d + 2 * j + 1];
        ptr[half_d + 2 * j + 0] = y0 * cs1.x - y1 * cs1.y;
        ptr[half_d + 2 * j + 1] = y0 * cs1.y + y1 * cs1.x;
    }
}
__global__ void __launch_bounds__(256)
k_vit_rope2d_f32(float* __restrict__ qk, int p0, int M, int n_px, int H, int hd, float log_base) {
    const int mh = blockIdx.x; if (mh >= M * H) return;
    const int r = mh / H, p = p0 + r, py = p / n_px, px = p - py * n_px;
    const int half_d = hd >> 1, qtr_d = hd >> 2;
    float* ptr = qk + (int64_t)mh * hd;
    for (int j = threadIdx.x; j < qtr_d; j += blockDim.x) {
        const float f0 = expf(log_base * (float)(-4 * j) / (float)hd);
        float s0, c0; sincosf((float)py * f0, &s0, &c0);
        const float x0 = ptr[2 * j + 0], x1 = ptr[2 * j + 1];
        ptr[2 * j + 0] = x0 * c0 - x1 * s0; ptr[2 * j + 1] = x0 * s0 + x1 * c0;
        const float f1 = expf(log_base * (float)(-(4 * j + 2)) / (float)hd);
        float s1, c1; sincosf((float)px * f1, &s1, &c1);
        const float y0 = ptr[half_d + 2 * j + 0], y1 = ptr[half_d + 2 * j + 1];
        ptr[half_d + 2 * j + 0] = y0 * c1 - y1 * s1; ptr[half_d + 2 * j + 1] = y0 * s1 + y1 * c1;
    }
}
// P5-2: Single-expf smem-cached FP32 softmax (for P <= 4096: 16 KiB smem, 1 HBM2 read + 1 write, 1x MUFU.EX2!).
__global__ void __launch_bounds__(256)
k_vit_softmax_f32_fast(float* __restrict__ S, int rows, int P) {
    const int q = blockIdx.x; if (q >= rows) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float* row = S + (int64_t)q * P;
    __shared__ float s_buf[4096];
    __shared__ float s_red[8];
    __shared__ float s_max, s_inv;
    if (P <= 4096) {
        float mx = -FLT_MAX;
        for (int p = tid; p < P; p += 256) {
            const float v = row[p];
            s_buf[p] = v;
            mx = fmaxf(mx, v);
        }
        mx = vit_warp_max(mx);
        if (lane == 0) s_red[wid] = mx;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_red[lane] : -FLT_MAX;
            v = vit_warp_max(v);
            if (lane == 0) s_max = v;
        }
        __syncthreads();
        const float rmax = s_max;
        float sum = 0.0f;
        for (int p = tid; p < P; p += 256) {
            const float e = expf(s_buf[p] - rmax);
            s_buf[p] = e;
            sum += e;
        }
        sum = vit_warp_sum(sum);
        if (lane == 0) s_red[wid] = sum;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_red[lane] : 0.0f;
            v = vit_warp_sum(v);
            if (lane == 0) s_inv = 1.0f / fmaxf(v, 1e-20f);
        }
        __syncthreads();
        const float inv = s_inv;
        for (int p = tid; p < P; p += 256) row[p] = s_buf[p] * inv;
    } else {
        float mx = -FLT_MAX;
        for (int p = tid; p < P; p += 256) mx = fmaxf(mx, row[p]);
        mx = vit_warp_max(mx);
        if (lane == 0) s_red[wid] = mx;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_red[lane] : -FLT_MAX;
            v = vit_warp_max(v);
            if (lane == 0) s_max = v;
        }
        __syncthreads();
        const float rmax = s_max;
        float sum = 0.0f;
        for (int p = tid; p < P; p += 256) { const float e = expf(row[p] - rmax); row[p] = e; sum += e; }
        sum = vit_warp_sum(sum);
        if (lane == 0) s_red[wid] = sum;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_red[lane] : 0.0f;
            v = vit_warp_sum(v);
            if (lane == 0) s_inv = 1.0f / fmaxf(v, 1e-20f);
        }
        __syncthreads();
        const float inv = s_inv;
        for (int p = tid; p < P; p += 256) row[p] *= inv;
    }
}
__global__ void __launch_bounds__(256)
k_vit_softmax_f32_inplace(float* __restrict__ S, int Q_tile, int P) {
    const int q = blockIdx.x; if (q >= Q_tile) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float* sr = S + (int64_t)q * P;
    float mx = -FLT_MAX;
    for (int j = tid; j < P; j += 256) mx = fmaxf(mx, sr[j]);
    mx = vit_warp_max(mx);
    __shared__ float s_red[8];
    __shared__ float s_max, s_inv;
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : -FLT_MAX; v = vit_warp_max(v);
        if (lane == 0) s_max = v;
    }
    __syncthreads();
    const float rmax = s_max;
    float sum = 0.0f;
    for (int j = tid; j < P; j += 256) sum += expf(sr[j] - rmax);
    sum = vit_warp_sum(sum);
    if (lane == 0) s_red[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f; v = vit_warp_sum(v);
        if (lane == 0) s_inv = (v > 0.0f) ? (1.0f / v) : 0.0f;
    }
    __syncthreads();
    const float inv = s_inv;
    for (int j = tid; j < P; j += 256) sr[j] = expf(sr[j] - rmax) * inv;
}
__global__ void __launch_bounds__(256)
k_vit_scatter_head_f32(const float* __restrict__ src, float* __restrict__ dst, int Q_tile, int H, int hd, int h) {
    const int64_t tot = (int64_t)Q_tile * hd;
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= tot) return;
    const int q = (int)(i / hd), d = (int)(i - (int64_t)q * hd);
    dst[((int64_t)q * H + h) * hd + d] = src[i];
}
__global__ void __launch_bounds__(256)
k_vit_add_f32(float* __restrict__ x, const float* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] += y[i];
}
__global__ void __launch_bounds__(256)
k_vit_swiglu_f32(float* __restrict__ gate, const float* __restrict__ up, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) gate[i] = vit_silu(gate[i]) * up[i];
}
// P5-2: Strided half-FFN SwiGLU (writes gate[p, h0+c] = silu(gate[p, h0+c]) * up[p, c])
__global__ void __launch_bounds__(256)
k_vit_swiglu_half_f32(float* __restrict__ gate, const float* __restrict__ up,
                      int P, int F_tot, int h0, int half_F) {
    const int64_t idx = (int64_t)blockIdx.x * 256 + threadIdx.x;
    const int64_t tot = (int64_t)P * half_F;
    if (idx >= tot) return;
    const int p = (int)(idx / half_F);
    const int c = (int)(idx - (int64_t)p * half_F);
    float* gp = gate + (int64_t)p * F_tot + h0 + c;
    *gp = vit_silu(*gp) * up[idx];
}
__global__ void __launch_bounds__(256)
k_vit_gelu_f32(float* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = vit_gelu_tanh(x[i]);
}
// P5-2: Zero-spill (STACK:0!) coalesced float4 im2col for n_merge==2 (general fallback intact).
__global__ void __launch_bounds__(256, 4)
k_vit_merge_im2col_f32_tile(const float* __restrict__ src, float* __restrict__ dst,
                            int n_px, int D, int n_merge, int mp0, int mc) {
    const int mx = n_px / n_merge;
    const int lm = blockIdx.y; if (lm >= mc) return;
    const int mp = mp0 + lm;
    const int gy = mp / mx, gx = mp - gy * mx;
    if (n_merge == 2) {
        const int64_t r00 = ((int64_t)(gy * 2 + 0) * n_px + (gx * 2 + 0)) * D;
        const int64_t r01 = ((int64_t)(gy * 2 + 0) * n_px + (gx * 2 + 1)) * D;
        const int64_t r10 = ((int64_t)(gy * 2 + 1) * n_px + (gx * 2 + 0)) * D;
        const int64_t r11 = ((int64_t)(gy * 2 + 1) * n_px + (gx * 2 + 1)) * D;
        float4* dr4 = reinterpret_cast<float4*>(dst + (int64_t)lm * (D * 4));
        for (int d = blockIdx.x * 256 + threadIdx.x; d < D; d += gridDim.x * 256) {
            dr4[d] = make_float4(__ldg(src + r00 + d), __ldg(src + r01 + d),
                                 __ldg(src + r10 + d), __ldg(src + r11 + d));
        }
        return;
    }
    const int m2 = n_merge * n_merge;
    float* dr = dst + (int64_t)lm * (D * m2);
    for (int d = blockIdx.x * 256 + threadIdx.x; d < D; d += gridDim.x * 256) {
        for (int dy = 0; dy < n_merge; ++dy)
            for (int dx = 0; dx < n_merge; ++dx)
                dr[d * m2 + dy * n_merge + dx] = __ldg(src + (int64_t)((gy * n_merge + dy) * n_px + (gx * n_merge + dx)) * D + d);
    }
}
__global__ void __launch_bounds__(256)
k_vit_splice_img_break_f32(const float* __restrict__ src, const float* __restrict__ img_break,
                           float* __restrict__ dst, int mx, int my, int proj_dim) {
    const int out_row = blockIdx.y, stride = mx + 1;
    const int gy = out_row / stride, gx = out_row - gy * stride;
    if (out_row >= my * mx + my - 1) return;
    const float* sr = (gx == mx) ? img_break : (src + (int64_t)(gy * mx + gx) * proj_dim);
    float* dr = dst + (int64_t)out_row * proj_dim;
    for (int d = blockIdx.x * 256 + threadIdx.x; d < proj_dim; d += gridDim.x * 256) dr[d] = sr[d];
}

class PixtralGpuEncoder {
public:
    PixtralConfig cfg;
    bool loaded = false;
    bool is_q8  = false;

    ~PixtralGpuEncoder() { close(); }

    void close() {
        if (copy_stream_) { cudaStreamDestroy(copy_stream_); copy_stream_ = nullptr; }
        for (int i = 0; i < 2; ++i) {
            if (ev_h2d_[i])  { cudaEventDestroy(ev_h2d_[i]);  ev_h2d_[i]  = nullptr; }
            if (ev_comp_[i]) { cudaEventDestroy(ev_comp_[i]); ev_comp_[i] = nullptr; }
            if (h_ring_[i])  { cudaFreeHost(h_ring_[i]);      h_ring_[i]  = nullptr; }
        }
        if (h_vec_) { cudaFreeHost(h_vec_); h_vec_ = nullptr; }
        if (mapped_ && mapped_size_ > 0) {
            munmap(mapped_, mapped_size_);
            mapped_ = nullptr;
            mapped_size_ = 0;
        }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        tensors_.clear();
        loaded = false;
    }

    bool load_gguf(const std::string& path, std::string& err) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) { err = "open failed: " + path; return false; }
        struct stat st{};
        if (fstat(fd_, &st) != 0 || st.st_size < 64) { err = "stat failed: " + path; close(); return false; }
        mapped_size_ = (size_t)st.st_size;
        mapped_ = mmap(nullptr, mapped_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mapped_ == MAP_FAILED) { mapped_ = nullptr; err = "mmap failed: " + path; close(); return false; }
        (void)madvise(mapped_, mapped_size_, MADV_WILLNEED);
        const uint8_t* base = static_cast<const uint8_t*>(mapped_);
        size_t pos = 0;
        auto need = [&](size_t n) { return pos + n <= mapped_size_; };
        auto ru32 = [&]() { uint32_t v = 0; memcpy(&v, base + pos, 4); pos += 4; return v; };
        auto ru64 = [&]() { uint64_t v = 0; memcpy(&v, base + pos, 8); pos += 8; return v; };
        auto rf32 = [&]() { float v = 0; memcpy(&v, base + pos, 4); pos += 4; return v; };
        auto rstr = [&]() -> std::string {
            uint64_t n = ru64();
            if (!need(n)) return {};
            std::string s(reinterpret_cast<const char*>(base + pos), (size_t)n);
            pos += (size_t)n;
            return s;
        };
        auto skip_val = [&](uint32_t t, const std::string& key) -> bool {
            static const size_t SZ[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
            if (t == 8) { (void)rstr(); return true; }
            if (t == 9) {
                if (!need(12)) return false;
                uint32_t at = ru32(); uint64_t al = ru64();
                if (at < 13 && SZ[at] > 0) { if (!need(SZ[at] * (size_t)al)) return false; pos += SZ[at] * (size_t)al; return true; }
                if (at == 8) { for (uint64_t i = 0; i < al; ++i) (void)rstr(); return true; }
                return false;
            }
            if (t >= 13 || !need(SZ[t])) return false;
            if (t == 4 || t == 5) {
                int32_t iv = (int32_t)ru32();
                if (key == "clip.vision.block_count") cfg.n_layers = iv;
                else if (key == "clip.vision.embedding_length") cfg.dim = iv;
                else if (key == "clip.vision.feed_forward_length") cfg.ffn_dim = iv;
                else if (key == "clip.vision.attention.head_count") cfg.n_heads = iv;
                else if (key == "clip.vision.patch_size") cfg.patch_size = iv;
                else if (key == "clip.vision.spatial_merge_size") cfg.n_merge = iv;
                else if (key == "clip.vision.projection_dim") cfg.proj_dim = iv;
                return true;
            }
            if (t == 6) {
                float fv = rf32();
                if (key == "clip.vision.attention.layer_norm_epsilon") cfg.eps = fv;
                else if (key == "clip.rope.freq_base") cfg.rope_theta = fv;
                return true;
            }
            pos += SZ[t];
            return true;
        };

        if (!need(24) || memcmp(base, "GGUF", 4) != 0) { err = "not a GGUF file"; close(); return false; }
        pos = 4;
        uint32_t ver = ru32();
        uint64_t n_t = ru64();
        uint64_t n_kv = ru64();
        if (ver < 2 || ver > 3) { err = "unsupported GGUF version"; close(); return false; }
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = rstr();
            if (!need(4)) { err = "truncated kv"; close(); return false; }
            uint32_t t = ru32();
            if (!skip_val(t, k)) { err = "bad kv value for " + k; close(); return false; }
        }
        cfg.head_dim = cfg.dim / std::max(1, cfg.n_heads);
        std::vector<TensorDesc> list;
        list.reserve((size_t)n_t);
        for (uint64_t i = 0; i < n_t; ++i) {
            TensorDesc td;
            td.name = rstr();
            if (!need(4)) { err = "truncated tensor"; close(); return false; }
            td.n_dims = ru32();
            if (td.n_dims == 0 || td.n_dims > 4 || !need(td.n_dims * 8 + 12)) { err = "bad tensor dims"; close(); return false; }
            uint64_t elems = 1;
            for (uint32_t d = 0; d < td.n_dims; ++d) { td.dims[d] = ru64(); elems *= td.dims[d]; }
            td.type = ru32();
            td.offset = ru64();
            if (td.type == GGUF_T_F32)       td.nbytes = elems * 4;
            else if (td.type == GGUF_T_F16)  td.nbytes = elems * 2;
            else if (td.type == GGUF_T_BF16) td.nbytes = elems * 2;
            else if (td.type == GGUF_T_Q8_0) td.nbytes = (elems / 32) * 34;
            else { err = "unsupported tensor type in " + td.name; close(); return false; }
            if (td.name == "v.blk.0.attn_q.weight") is_q8 = (td.type == GGUF_T_Q8_0);
            list.push_back(std::move(td));
        }
        data_off_ = (pos + 31u) & ~size_t(31u);
        for (auto& td : list) {
            if (data_off_ + td.offset + td.nbytes > mapped_size_) { err = "tensor oob: " + td.name; close(); return false; }
            tensors_[td.name] = td;
        }
        if (!tensors_.count("v.patch_embd.weight") || !tensors_.count("mm.patch_merger.weight")) {
            err = "missing required pixtral tensors"; close(); return false;
        }
        loaded = true;
        return true;
    }

    // Encode preprocessed RGB CHW FP32 image [3, n_py*patch, n_px*patch] into
    // out_embd [n_tokens, cfg.proj_dim] FP32 (n_tokens = (n_py/2)*(n_px/2) + (n_py/2) - 1).
    bool encode(const ScratchView& sv,
                const float* h_inp_chw,
                int n_px, int n_py,
                std::vector<float>& out_embd,
                bool hybrid_fp16_attn,
                std::string& err) {
        if (!loaded) { err = "encoder not loaded"; return false; }
        if (!sv.cublas || !sv.d_fp8_deq || !sv.d_moe_inter || !sv.d_streams || !sv.d_h2d_stage) {
            err = "missing scratch buffers"; return false;
        }
        for (int i = 0; i < 8; ++i) {
            if (!sv.d_act[i] || sv.act_bytes < (size_t)2 * 1024 * 1024) {
                err = "d_act scratch too small"; return false;
            }
        }
        if (n_px <= 0 || n_py <= 0 || (n_px % cfg.n_merge) != 0 || (n_py % cfg.n_merge) != 0) {
            err = "patch grid must be positive multiple of n_merge"; return false;
        }
        if (!ensure_streams(err)) return false;

        const int D   = cfg.dim;
        const int F   = cfg.ffn_dim;
        const int H   = cfg.n_heads;
        const int HD  = cfg.head_dim;
        const int P   = n_px * n_py;
        const int mx  = n_px / cfg.n_merge;
        const int my  = n_py / cfg.n_merge;
        const int MP  = mx * my;
        const int n_out_tok = MP + my - 1;
        const size_t x_bytes  = (size_t)P * D * sizeof(__half);
        const size_t kv_bytes = (size_t)P * D * sizeof(__half);
        const size_t attn_sc_bytes = (size_t)256 * P * sizeof(float);
        const size_t attn_p_bytes  = (size_t)256 * P * sizeof(__half);

        // High-res transient borrow ONLY if P exceeds idle scratch capacity (~4,500 patches)
        uint8_t* hi_buf = nullptr;
        size_t hi_bytes = 0;
        const size_t mp_need_a = ((size_t)MP * D + (size_t)MP * D * cfg.n_merge * cfg.n_merge) * sizeof(__half) + 512u;
        const size_t mp_need_b = (size_t)2 * MP * cfg.proj_dim * sizeof(__half) + (size_t)n_out_tok * cfg.proj_dim * sizeof(float) + 768u;
        const bool need_hi = (x_bytes > sv.streams_bytes) ||
                             (2u * kv_bytes + attn_sc_bytes > sv.moe_inter_bytes) ||
                             (mp_need_a > sv.moe_inter_bytes) ||
                             (mp_need_b > sv.moe_inter_bytes) ||
                             (attn_p_bytes > sv.act_bytes);
        struct BorrowGuard {
            const ScratchView* sv = nullptr;
            bool active = false;
            ~BorrowGuard() { if (active && sv && sv->release_fn) sv->release_fn(sv->borrow_ctx); }
        } guard{&sv, false};

        if (need_hi) {
            if (!sv.borrow_fn) { err = "image too large for base scratch and no borrow callback"; return false; }
            const size_t need_b = x_bytes + 2u * kv_bytes + attn_sc_bytes + attn_p_bytes + (size_t)1024;
            hi_buf = static_cast<uint8_t*>(sv.borrow_fn(sv.borrow_ctx, need_b, &hi_bytes));
            if (!hi_buf || hi_bytes < need_b) { err = "transient high-res borrow failed"; return false; }
            guard.active = true;
        }

        auto align256 = [](size_t n) { return (n + 255u) & ~size_t(255u); };
        __nv_bfloat16* d_x = need_hi ? reinterpret_cast<__nv_bfloat16*>(hi_buf) : reinterpret_cast<__nv_bfloat16*>(sv.d_streams);
        __half* d_k      = need_hi ? reinterpret_cast<__half*>(hi_buf + align256(x_bytes))
                                   : reinterpret_cast<__half*>(sv.d_moe_inter);
        __half* d_v      = need_hi ? reinterpret_cast<__half*>(hi_buf + align256(x_bytes) + align256(kv_bytes))
                                   : reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(sv.d_moe_inter) + align256(kv_bytes));
        float*  d_sc     = need_hi ? reinterpret_cast<float*>(hi_buf + align256(x_bytes) + 2u * align256(kv_bytes))
                                   : reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(sv.d_moe_inter) + 2u * align256(kv_bytes));
        __half* d_p_tile = need_hi ? reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(d_sc) + align256(attn_sc_bytes))
                                   : reinterpret_cast<__half*>(sv.d_act[4]);

        __half* d_xnorm = reinterpret_cast<__half*>(sv.d_act[0]); // >= 2 MiB (M_tile=512 -> 2 MiB)
        __half* d_q     = reinterpret_cast<__half*>(sv.d_act[1]); // >= 2 MiB (M_tile=512 -> 2 MiB)
        __half* d_o     = reinterpret_cast<__half*>(sv.d_act[2]); // >= 2 MiB (M_tile=512 -> 2 MiB)
        float*  d_o_f32 = reinterpret_cast<float*>(sv.d_act[3]);  // >= 2 MiB (Q_tile=256 -> 2 MiB)
        float*  d_ln_w  = reinterpret_cast<float*>(sv.d_act[5]);  // 8 KB F32 norm weights
        float*  d_imgb  = reinterpret_cast<float*>(sv.d_act[7]);  // 12 KB img_break F32
        __half* d_w_f16 = reinterpret_cast<__half*>(sv.d_fp8_deq);

        const size_t stage_half = (sv.h2d_stage_bytes / 2u) & ~size_t(255u);
        if (stage_half < (size_t)4 * 1024 * 1024) { err = "h2d stage too small"; return false; }
        uint8_t* d_stage[2] = {
            static_cast<uint8_t*>(sv.d_h2d_stage),
            static_cast<uint8_t*>(sv.d_h2d_stage) + stage_half
        };
        int ring_idx = 0;

        cublasSetStream(sv.cublas, sv.stream);
        const float one = 1.0f, zero = 0.0f;
        const __half h1 = __float2half(1.0f), h0 = __float2half(0.0f);
        const float log_base = logf(cfg.rope_theta);
        const float q_scale = 1.0f / sqrtf((float)HD);

        // Helper: stream & convert any 2D weight [N, K] into d_w_f16 (row-chunked if > stage_half)
        auto load_weight_f16 = [&](const std::string& name, __half* dst_f16, int N, int K) -> bool {
            auto it = tensors_.find(name);
            if (it == tensors_.end()) { err = "missing tensor: " + name; return false; }
            const TensorDesc& td = it->second;
            const size_t dst_bytes = (size_t)N * K * sizeof(__half);
            if (dst_bytes > sv.fp8_deq_bytes) { err = "weight exceeds d_fp8_deq: " + name; return false; }
            const uint8_t* src_base = static_cast<const uint8_t*>(mapped_) + data_off_ + td.offset;
            const size_t row_bytes = (td.type == GGUF_T_F32) ? (size_t)K * 4 :
                                     (td.type == GGUF_T_Q8_0) ? (size_t)(K / 32) * 34 : (size_t)K * 2;
            const int rows_per_chunk = std::max(1, (int)(std::min(stage_half, h_ring_cap_) / row_bytes));
            for (int r0 = 0; r0 < N; r0 += rows_per_chunk) {
                const int rc = std::min(rows_per_chunk, N - r0);
                const size_t cbytes = (size_t)rc * row_bytes;
                const int slot = ring_idx;
                ring_idx ^= 1;
                cudaEventSynchronize(ev_h2d_[slot]);
                cudaStreamWaitEvent(copy_stream_, ev_comp_[slot], 0);
                memcpy(h_ring_[slot], src_base + (size_t)r0 * row_bytes, cbytes);
                cudaMemcpyAsync(d_stage[slot], h_ring_[slot], cbytes, cudaMemcpyHostToDevice, copy_stream_);
                cudaEventRecord(ev_h2d_[slot], copy_stream_);
                cudaStreamWaitEvent(sv.stream, ev_h2d_[slot], 0);

                __half* out_ptr = dst_f16 + (int64_t)r0 * K;
                const int64_t elems = (int64_t)rc * K;
                if (td.type == GGUF_T_BF16) {
                    if ((elems & 3) == 0)
                        k_vit_bf16_to_f16<<<(int)((elems / 4 + 255) / 256), 256, 0, sv.stream>>>(
                            reinterpret_cast<const uint16_t*>(d_stage[slot]), out_ptr, elems / 4);
                    else
                        k_vit_bf16_to_f16_tail<<<(int)((elems + 255) / 256), 256, 0, sv.stream>>>(
                            reinterpret_cast<const uint16_t*>(d_stage[slot]), out_ptr, elems);
                } else if (td.type == GGUF_T_Q8_0) {
                    const int64_t nb = elems / 32;
                    k_vit_q8_0_to_f16<<<(int)((nb + 7) / 8), 256, 0, sv.stream>>>(
                        d_stage[slot], out_ptr, nb);
                } else if (td.type == GGUF_T_F32) {
                    k_vit_f32_to_f16<<<(int)((elems + 255) / 256), 256, 0, sv.stream>>>(
                        reinterpret_cast<const float*>(d_stage[slot]), out_ptr, elems);
                } else {
                    cudaMemcpyAsync(out_ptr, d_stage[slot], elems * 2, cudaMemcpyDeviceToDevice, sv.stream);
                }
                cudaEventRecord(ev_comp_[slot], sv.stream);
            }
            return true;
        };

        // Helper: load small F32 1D tensor directly into device ptr (synchronous via ring)
        auto load_f32_vec = [&](const std::string& name, float* dst, size_t max_bytes) -> bool {
            auto it = tensors_.find(name);
            if (it == tensors_.end() || it->second.nbytes > max_bytes) {
                err = "bad f32 vec: " + name; return false;
            }
            const uint8_t* src = static_cast<const uint8_t*>(mapped_) + data_off_ + it->second.offset;
            cudaMemcpyAsync(dst, src, (size_t)it->second.nbytes, cudaMemcpyHostToDevice, sv.stream);
            return true;
        };

        auto gemm_nt_f32 = [&](int M, int N, int K, const __half* A, const __half* W, float* C_f32) {
            cublasGemmEx(sv.cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one,
                         W, CUDA_R_16F, K, A, CUDA_R_16F, K, &zero,
                         C_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        };
        // Helper: FP32-accum GEMM C[M, N] = A[M, K] @ W[N, K]^T (all row-major FP16)
        auto gemm_nt = [&](int M, int N, int K, const __half* A, const __half* W, __half* C, bool fp16_acc = false) {
            if (fp16_acc) {
                cublasGemmEx(sv.cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &h1,
                             W, CUDA_R_16F, K, A, CUDA_R_16F, K, &h0,
                             C, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT);
            } else {
                cublasGemmEx(sv.cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one,
                             W, CUDA_R_16F, K, A, CUDA_R_16F, K, &zero,
                             C, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            }
        };

        // 1. Patch embedding (stream inp_chw + patch_w into d_fp8_deq, write d_x [P, D] FP16)
        {
            auto it = tensors_.find("v.patch_embd.weight");
            const size_t pw_b = (size_t)it->second.nbytes;
            const size_t inp_b = (size_t)3 * n_py * cfg.patch_size * n_px * cfg.patch_size * sizeof(float);
            if (pw_b + inp_b > sv.fp8_deq_bytes) { err = "patch_embd + inp exceeds d_fp8_deq"; return false; }
            float* d_pw = reinterpret_cast<float*>(sv.d_fp8_deq);
            float* d_inp = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(sv.d_fp8_deq) + align256(pw_b));
            const uint8_t* pw_src = static_cast<const uint8_t*>(mapped_) + data_off_ + it->second.offset;
            cudaMemcpyAsync(d_pw, pw_src, pw_b, cudaMemcpyHostToDevice, sv.stream);
            cudaMemcpyAsync(d_inp, h_inp_chw, inp_b, cudaMemcpyHostToDevice, sv.stream);
            k_vit_patch_embed<<<dim3((D + 255) / 256, P), 256, 0, sv.stream>>>(
                d_inp, d_pw, d_x, n_px, n_py, cfg.patch_size, D);
        }

        // 2. Pre-LN RMSNorm (v.pre_ln.weight)
        if (!load_f32_vec("v.pre_ln.weight", d_ln_w, sv.act_bytes)) return false;
        k_vit_rmsnorm_bf16_inplace<<<P, 256, 0, sv.stream>>>(d_x, d_ln_w, P, D, cfg.eps);

        // 3. 30 Pixtral Transformer blocks (zero-malloc layer-streaming!)
        const int M_TILE = 512; // 512 * 2048 * 2B = 2.0 MiB (fits d_act[0..2] = 3 MiB)
        const int Q_TILE = 256; // 256 * P * 4B <= 4.39 MiB (fits d_moe_inter tail)
        for (int il = 0; il < cfg.n_layers; ++il) {
            const std::string pfx = "v.blk." + std::to_string(il) + ".";

            // 3a. ln1 + K, V projections (full P rows -> d_k, d_v) + 2D RoPE on K
            if (!load_f32_vec(pfx + "ln1.weight", d_ln_w, sv.act_bytes)) return false;

            if (!load_weight_f16(pfx + "attn_k.weight", d_w_f16, D, D)) return false;
            for (int r0 = 0; r0 < P; r0 += M_TILE) {
                const int rc = std::min(M_TILE, P - r0);
                k_vit_rmsnorm_bf16_to_f16<<<rc, 256, 0, sv.stream>>>(d_x + (int64_t)r0 * D, d_ln_w, d_xnorm, rc, D, cfg.eps);
                gemm_nt(rc, D, D, d_xnorm, d_w_f16, d_k + (int64_t)r0 * D);
            }
            k_vit_rope2d_f16<<<P * H, 64, 0, sv.stream>>>(d_k, 0, P, n_px, H, HD, log_base, 1.0f);

            if (!load_weight_f16(pfx + "attn_v.weight", d_w_f16, D, D)) return false;
            for (int r0 = 0; r0 < P; r0 += M_TILE) {
                const int rc = std::min(M_TILE, P - r0);
                k_vit_rmsnorm_bf16_to_f16<<<rc, 256, 0, sv.stream>>>(d_x + (int64_t)r0 * D, d_ln_w, d_xnorm, rc, D, cfg.eps);
                gemm_nt(rc, D, D, d_xnorm, d_w_f16, d_v + (int64_t)r0 * D);
            }

            // 3b. Q projection + 2D RoPE + head-wise tiled bidirectional FlashAttention + O projection
            if (!load_weight_f16(pfx + "attn_q.weight", d_w_f16, D, D)) return false;
            // Process attn in Q_TILE=256 chunks so d_o[256, D] is small; reload W_o only if > remaining d_fp8_deq.
            // Since D*D*2 = 8 MiB and d_fp8_deq = 36 MiB, keep W_q [0..8 MiB] and W_o [8..16 MiB] BOTH resident!
            if (sv.fp8_deq_bytes >= (size_t)2 * D * D * sizeof(__half)) {
                __half* d_wq = d_w_f16;
                __half* d_wo = d_w_f16 + (size_t)D * D;
                if (!load_weight_f16(pfx + "attn_out.weight", d_wo, D, D)) return false;
                for (int r0 = 0; r0 < P; r0 += Q_TILE) {
                    const int qc = std::min(Q_TILE, P - r0);
                    k_vit_rmsnorm_bf16_to_f16<<<qc, 256, 0, sv.stream>>>(d_x + (int64_t)r0 * D, d_ln_w, d_xnorm, qc, D, cfg.eps);
                    cublasGemmEx(sv.cublas, CUBLAS_OP_T, CUBLAS_OP_N, D, qc, D, &q_scale,
                                 d_wq, CUDA_R_16F, D, d_xnorm, CUDA_R_16F, D, &zero,
                                 d_q, CUDA_R_16F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    k_vit_rope2d_f16<<<qc * H, 64, 0, sv.stream>>>(d_q, r0, qc, n_px, H, HD, log_base, 1.0f);

                    for (int h = 0; h < H; ++h) {
                        const __half* qh = d_q + (size_t)h * HD;
                        const __half* kh = d_k + (size_t)h * HD;
                        const __half* vh = d_v + (size_t)h * HD;
                        // S[qc, P] = Q_h[qc, hd] @ K_h[P, hd]^T (FP32 accum into d_sc)
                        cublasGemmEx(sv.cublas, CUBLAS_OP_T, CUBLAS_OP_N, P, qc, HD, &one,
                                     kh, CUDA_R_16F, D, qh, CUDA_R_16F, D, &zero,
                                     d_sc, CUDA_R_32F, P, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                        k_vit_softmax_f32_to_f16<<<qc, 256, 0, sv.stream>>>(d_sc, d_p_tile, qc, P);
                        // O_h[qc, hd] = P[qc, P] @ V_h[P, hd] (FP32 accum into d_o_f32, optional FP16)
                        if (hybrid_fp16_attn) {
                            __half* d_oh16 = reinterpret_cast<__half*>(d_o_f32);
                            cublasGemmEx(sv.cublas, CUBLAS_OP_N, CUBLAS_OP_N, HD, qc, P, &h1,
                                         vh, CUDA_R_16F, D, d_p_tile, CUDA_R_16F, P, &h0,
                                         d_oh16, CUDA_R_16F, HD, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT);
                            k_vit_scatter_head_f16_to_f16<<<((int64_t)qc * HD + 255) / 256, 256, 0, sv.stream>>>(
                                d_oh16, d_o, qc, H, HD, h);
                        } else {
                            cublasGemmEx(sv.cublas, CUBLAS_OP_N, CUBLAS_OP_N, HD, qc, P, &one,
                                         vh, CUDA_R_16F, D, d_p_tile, CUDA_R_16F, P, &zero,
                                         d_o_f32, CUDA_R_32F, HD, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                            k_vit_scatter_head_f32_to_f16<<<((int64_t)qc * HD + 255) / 256, 256, 0, sv.stream>>>(
                                d_o_f32, d_o, qc, H, HD, h);
                        }
                    }
                    // Residual += O_proj(d_o) via FP32 -> BF16 (zero FP16 overflow!)
                    gemm_nt_f32(qc, D, D, d_o, d_wo, d_o_f32);
                    k_vit_add_f32_to_bf16<<<((int64_t)qc * D + 255) / 256, 256, 0, sv.stream>>>(
                        d_x + (int64_t)r0 * D, d_o_f32, (int64_t)qc * D);
                }
            } else {
                err = "d_fp8_deq < 2*D*D*2"; return false;
            }

            // 3c. FFN: ln2 + SwiGLU(gate, up) -> down + residual (tiled M_FFN=512 inside d_moe_inter!)
            // K/V are now dead, so d_moe_inter (40 MiB) holds gate_t (12 MiB) + up_t (12 MiB) = 24 MiB @ M_FFN=1024!
            if (!load_f32_vec(pfx + "ln2.weight", d_ln_w, sv.act_bytes)) return false;
            const int M_FFN = (sv.moe_inter_bytes >= (size_t)2 * 1024 * F * sizeof(__half)) ? 1024 : 512;
            __half* d_gate_t = reinterpret_cast<__half*>(sv.d_moe_inter);
            __half* d_up_t   = d_gate_t + (size_t)M_FFN * F;
            // Compute gate & up into d_gate_t/d_up_t one FFN tile at a time? Wait: better load each weight ONCE!
            // If M_FFN=1024, 4-5 tiles per block; keeping FFN in chunks of M_FFN hides weight reload only if
            // we pass ALL P rows per weight. With 1024 rows: 24 MiB gate+up fits 1 tile -> wait, loading gate+up+down
            // per tile is 4.2x PCIe (still only ~40 ms? No: 12 MB * 2 = 24 MB * 5 = 120 MB/blk).
            // Optimal: store gate+up in d_moe_inter only when P <= 1700, otherwise tile M_FFN=1024 (PCIe is still
            // only ~10 ms/tile vs ~60 ms compute/tile -> 6x hidden!).
            for (int r0 = 0; r0 < P; r0 += M_FFN) {
                const int rc = std::min(M_FFN, P - r0);
                // gate
                if (!load_weight_f16(pfx + "ffn_gate.weight", d_w_f16, F, D)) return false;
                for (int t0 = 0; t0 < rc; t0 += M_TILE) {
                    const int tc = std::min(M_TILE, rc - t0);
                    k_vit_rmsnorm_bf16_to_f16<<<tc, 256, 0, sv.stream>>>(
                        d_x + (int64_t)(r0 + t0) * D, d_ln_w, d_xnorm, tc, D, cfg.eps);
                    gemm_nt(tc, F, D, d_xnorm, d_w_f16, d_gate_t + (int64_t)t0 * F);
                }
                // up
                if (!load_weight_f16(pfx + "ffn_up.weight", d_w_f16, F, D)) return false;
                for (int t0 = 0; t0 < rc; t0 += M_TILE) {
                    const int tc = std::min(M_TILE, rc - t0);
                    k_vit_rmsnorm_bf16_to_f16<<<tc, 256, 0, sv.stream>>>(
                        d_x + (int64_t)(r0 + t0) * D, d_ln_w, d_xnorm, tc, D, cfg.eps);
                    gemm_nt(tc, F, D, d_xnorm, d_w_f16, d_up_t + (int64_t)t0 * F);
                }
                k_vit_swiglu_f16<<<((int64_t)rc * F + 255) / 256, 256, 0, sv.stream>>>(
                    d_gate_t, d_up_t, (int64_t)rc * F);
                // down via FP32 -> BF16 (eliminates L29 FP16 >65504 overflow!)
                if (!load_weight_f16(pfx + "ffn_down.weight", d_w_f16, D, F)) return false;
                for (int t0 = 0; t0 < rc; t0 += Q_TILE) {
                    const int tc = std::min(Q_TILE, rc - t0);
                    gemm_nt_f32(tc, D, F, d_gate_t + (int64_t)t0 * F, d_w_f16, d_o_f32);
                    k_vit_add_f32_to_bf16<<<((int64_t)tc * D + 255) / 256, 256, 0, sv.stream>>>(
                        d_x + (int64_t)(r0 + t0) * D, d_o_f32, (int64_t)tc * D);
                }
            }
        }

        // 4. Patch merger: mm.input_norm -> 2x2 im2col -> mm.patch_merger.weight [D, 4*D]
        if (!load_f32_vec("mm.input_norm.weight", d_ln_w, sv.act_bytes)) return false;
        __half* d_x_f16 = reinterpret_cast<__half*>(d_x);
        k_vit_rmsnorm_bf16_to_f16<<<P, 256, 0, sv.stream>>>(d_x, d_ln_w, d_x_f16, P, D, cfg.eps);

        const int merge_in_d = D * cfg.n_merge * cfg.n_merge; // 8192
        const int PD = cfg.proj_dim;
        // Allocate non-overlapping merger/projector workspace in d_moe_inter (or hi_buf tail for P > 4,500)
        // Base budget @ MP<=1125: d_merged (4.4 MiB) + d_im2col (17.6 MiB) = 22.0 MiB <= 40 MiB;
        // Projector @ MP<=1125: d_mm2_out (6.6) + d_mm1_out (6.6) + d_final (13.2) = 26.4 MiB <= 40 MiB.
        uint8_t* mp_ws = need_hi ? reinterpret_cast<uint8_t*>(d_k) : reinterpret_cast<uint8_t*>(sv.d_moe_inter);
        const size_t mp_ws_bytes = need_hi ? (2u * align256(kv_bytes) + align256(attn_sc_bytes)) : sv.moe_inter_bytes;
        const size_t merged_b = align256((size_t)MP * D * sizeof(__half));
        const size_t im2col_b = align256((size_t)MP * merge_in_d * sizeof(__half));
        const size_t mm_pd_b  = align256((size_t)MP * PD * sizeof(__half));
        const size_t final_b  = align256((size_t)n_out_tok * PD * sizeof(float));
        if (merged_b + im2col_b > mp_ws_bytes || 2u * mm_pd_b + final_b > mp_ws_bytes) {
            err = "merger/projector workspace overflow"; return false;
        }
        __half* d_merged = reinterpret_cast<__half*>(mp_ws);
        __half* d_im2col = reinterpret_cast<__half*>(mp_ws + merged_b);
        if (!load_weight_f16("mm.patch_merger.weight", d_w_f16, D, merge_in_d)) return false;
        k_vit_merge_im2col_f16<<<dim3((D + 255) / 256, MP), 256, 0, sv.stream>>>(
            d_x_f16, d_im2col, n_px, n_py, D, cfg.n_merge);
        gemm_nt(MP, D, merge_in_d, d_im2col, d_w_f16, d_merged);

        // 5. Projector: mm.1 [proj_dim, D] -> GELU -> mm.2 [proj_dim, proj_dim] (strictly non-overlapping!)
        __half* d_mm1_out = reinterpret_cast<__half*>(mp_ws + mm_pd_b);
        if (merged_b > mm_pd_b) { err = "unexpected D > PD"; return false; }
        // Copy d_merged to d_x (dead after step 4!) so d_mm1_out / d_mm2_out / d_final never alias d_merged!
        cudaMemcpyAsync(d_x_f16, d_merged, (size_t)MP * D * sizeof(__half), cudaMemcpyDeviceToDevice, sv.stream);
        if (!load_weight_f16("mm.1.weight", d_w_f16, PD, D)) return false;
        gemm_nt(MP, PD, D, d_x_f16, d_w_f16, d_mm1_out);
        k_vit_gelu_f16<<<((int64_t)MP * PD + 255) / 256, 256, 0, sv.stream>>>(d_mm1_out, (int64_t)MP * PD);

        __half* d_mm2_out = reinterpret_cast<__half*>(mp_ws);
        if (!load_weight_f16("mm.2.weight", d_w_f16, PD, PD)) return false;
        gemm_nt(MP, PD, PD, d_mm1_out, d_w_f16, d_mm2_out);

        // 6. Splice [IMG_BREAK] and copy final [n_out_tok, proj_dim] FP32 to host
        if (!load_f32_vec("v.token_embd.img_break", d_imgb, sv.act_bytes)) return false;
        float* d_final = reinterpret_cast<float*>(mp_ws + 2u * mm_pd_b);
        k_vit_splice_img_break<<<dim3((PD + 255) / 256, n_out_tok), 256, 0, sv.stream>>>(
            d_mm2_out, d_imgb, d_final, mx, my, PD);

        out_embd.resize((size_t)n_out_tok * PD);
        cudaMemcpyAsync(out_embd.data(), d_final, out_embd.size() * sizeof(float),
                        cudaMemcpyDeviceToHost, sv.stream);
        cudaStreamSynchronize(sv.stream);
        return true;
    }


    // Full IEEE-754 FP32 encoder (zero FP16/BF16 anywhere, 0 B permanent VRAM).
    // Strictly higher accuracy than llama.cpp mmproj-BF16.gguf CPU reference!
    bool encode_fp32(const ScratchView& sv,
                     const float* h_inp_chw,
                     int n_px, int n_py,
                     std::vector<float>& out_embd,
                     std::string& err) {
        if (!loaded) { err = "encoder not loaded"; return false; }
        if (!sv.cublas || !sv.d_fp8_deq || !sv.d_moe_inter || !sv.d_streams || !sv.d_h2d_stage) {
            err = "missing scratch buffers"; return false;
        }
        if (!ensure_streams(err)) return false;
        const int D = cfg.dim, F = cfg.ffn_dim, H = cfg.n_heads, HD = cfg.head_dim, PD = cfg.proj_dim;
        const int P = n_px * n_py;
        const int mx = n_px / cfg.n_merge, my = n_py / cfg.n_merge;
        const int MP = mx * my;
        const int n_out_tok = MP + std::max(0, my - 1);
        auto align256 = [](size_t n) { return (n + 255u) & ~size_t(255u); };
        const int half_F = (F + 1) / 2; // 3072 for F=6144
        const int merge_in_d = D * cfg.n_merge * cfg.n_merge;
        const size_t x_bytes    = align256((size_t)P * D * sizeof(float));
        const size_t g_bytes    = align256((size_t)P * F * sizeof(float));
        const size_t rope_bytes = align256((size_t)(n_py + n_px) * (HD >> 2) * sizeof(float2));
        // Transient borrow layout (released on return -> 0 B permanent VRAM!):
        //   P=4000  (1120x700):   d_x(31.25)+d_xn(31.25)+d_k(31.25)+d_v(31.25)+d_g(93.75) = 218.75 MiB
        //   P=12100 (1540x1540):  ~662 MiB (< 7% of elastic expert pool!)
        // During Attn: d_g [P, F=6144] doubles as d_q [P, D] + d_o [P, D] + d_sc [H*Q_TILE*P].
        // During FFN:  d_k + d_v [P, 2*D=4096] doubles as d_u [P, half_F=3072] (zero extra alloc!).
        // During Merge: d_g [P, F] holds d_im [MP, 8192]; d_xn holds d_mg; d_k+d_v holds d_m1+d_m2!
        const size_t need_b = x_bytes * 4u + g_bytes + rope_bytes + 4096u;

        struct BorrowGuard { const ScratchView* sv = nullptr; bool active = false; ~BorrowGuard() { if (active && sv && sv->release_fn) sv->release_fn(sv->borrow_ctx); } } guard{&sv, false};
        uint8_t* hi_buf = nullptr; size_t hi_bytes = 0;
        if (sv.borrow_fn) {
            hi_buf = static_cast<uint8_t*>(sv.borrow_fn(sv.borrow_ctx, need_b, &hi_bytes));
            if (hi_buf && hi_bytes >= need_b) guard.active = true;
        }
        if (!guard.active) {
            err = "P5-2 FP32 weight-outer transient borrow unavailable";
            return false;
        }
        float*  d_x     = reinterpret_cast<float*>(hi_buf);
        float*  d_xn    = reinterpret_cast<float*>(hi_buf + x_bytes);
        float*  d_k     = reinterpret_cast<float*>(hi_buf + x_bytes * 2u);
        float*  d_v     = reinterpret_cast<float*>(hi_buf + x_bytes * 3u);
        float*  d_g     = reinterpret_cast<float*>(hi_buf + x_bytes * 4u);
        float2* d_ropey = reinterpret_cast<float2*>(hi_buf + x_bytes * 4u + g_bytes);
        float2* d_ropex = d_ropey + (size_t)n_py * (HD >> 2);

        // Reuse d_g [P, F] sub-regions cleanly during Attention:
        // d_q [P, D] = d_g; d_o [P, D] = d_g + P*D; d_sc uses remaining (F - 2*D)*P floats (and d_u = d_k during FFN!).
        float* d_q  = d_g;
        float* d_o  = d_g + (size_t)P * D;
        const size_t sc_cap_floats = (size_t)P * (size_t)std::max(1, F - 2 * D); // P*2048 for D=2048,F=6144
        float* d_sc = d_g + (size_t)P * (2 * D);
        int Q_TILE  = (int)(sc_cap_floats / ((size_t)H * (size_t)P));
        Q_TILE = std::max(16, std::min(Q_TILE, 128)); // 128 for H=16, F-2D=2048!
        if ((size_t)H * (size_t)Q_TILE * (size_t)P > sc_cap_floats) {
            Q_TILE = std::max(1, (int)(sc_cap_floats / ((size_t)H * (size_t)P)));
        }

        float* d_ln_w = reinterpret_cast<float*>(sv.d_act[5]);
        float* d_imgb = reinterpret_cast<float*>(sv.d_act[7]);
        float* d_w    = reinterpret_cast<float*>(sv.d_fp8_deq);

        const size_t stage_half = (sv.h2d_stage_bytes / 2u) & ~size_t(255u);
        if (stage_half < (size_t(4) << 20)) { err = "h2d stage too small"; return false; }
        uint8_t* d_stage[2] = { static_cast<uint8_t*>(sv.d_h2d_stage), static_cast<uint8_t*>(sv.d_h2d_stage) + stage_half };
        int ring_idx = 0;

        cublasSetStream(sv.cublas, sv.stream);
        const float one = 1.0f, zero = 0.0f;
        const float log_base = logf(cfg.rope_theta);
        const float q_scale  = 1.0f / sqrtf((float)HD);

        auto load_rows_f32 = [&](const std::string& name, float* dst, int r0, int rn, int K) -> bool {
            auto it = tensors_.find(name);
            if (it == tensors_.end()) { err = "missing tensor: " + name; return false; }
            const TensorDesc& td = it->second;
            const size_t dst_b = (size_t)rn * K * sizeof(float);
            if (dst_b > sv.fp8_deq_bytes) { err = "fp32 weight slice exceeds d_fp8_deq: " + name; return false; }
            const size_t row_b = (td.type == GGUF_T_F32) ? (size_t)K * 4 : (td.type == GGUF_T_Q8_0) ? (size_t)(K / 32) * 34 : (size_t)K * 2;
            const uint8_t* src_base = static_cast<const uint8_t*>(mapped_) + data_off_ + td.offset + (size_t)r0 * row_b;
            const int rpc = std::max(1, (int)(std::min(stage_half, h_ring_cap_) / row_b));
            for (int rr = 0; rr < rn; rr += rpc) {
                const int rc = std::min(rpc, rn - rr);
                const size_t cb = (size_t)rc * row_b;
                const int slot = ring_idx; ring_idx ^= 1;
                cudaEventSynchronize(ev_h2d_[slot]);
                cudaStreamWaitEvent(copy_stream_, ev_comp_[slot], 0);
                memcpy(h_ring_[slot], src_base + (size_t)rr * row_b, cb);
                cudaMemcpyAsync(d_stage[slot], h_ring_[slot], cb, cudaMemcpyHostToDevice, copy_stream_);
                cudaEventRecord(ev_h2d_[slot], copy_stream_);
                cudaStreamWaitEvent(sv.stream, ev_h2d_[slot], 0);
                float* out_p = dst + (int64_t)rr * K;
                const int64_t elems = (int64_t)rc * K;
                if (td.type == GGUF_T_BF16)
                    k_vit_bf16_to_f32<<<(int)((elems + 1023) / 1024), 256, 0, sv.stream>>>(reinterpret_cast<const uint16_t*>(d_stage[slot]), out_p, elems);
                else if (td.type == GGUF_T_Q8_0)
                    k_vit_q8_0_to_f32<<<(int)((elems / 32 + 7) / 8), 256, 0, sv.stream>>>(d_stage[slot], out_p, elems / 32);
                else if (td.type == GGUF_T_F16)
                    k_vit_f16_to_f32<<<(int)((elems + 255) / 256), 256, 0, sv.stream>>>(reinterpret_cast<const __half*>(d_stage[slot]), out_p, elems);
                else
                    cudaMemcpyAsync(out_p, d_stage[slot], cb, cudaMemcpyDeviceToDevice, sv.stream);
                cudaEventRecord(ev_comp_[slot], sv.stream);
            }
            return true;
        };
        // P5-2: Route small norm/img_break vectors through 1 MiB pinned bump arena on sv.stream
        // (63 vecs/image ~ 508 KiB <= 1 MiB -> zero host-overwrite race, zero pageable sync stall!).
        h_vec_off_ = 0;
        auto load_f32_vec = [&](const std::string& name, float* dst, size_t max_b) -> bool {
            auto it = tensors_.find(name);
            if (it == tensors_.end() || it->second.nbytes > max_b) { err = "bad f32 vec: " + name; return false; }
            const size_t nb = (size_t)it->second.nbytes;
            const uint8_t* srcp = static_cast<const uint8_t*>(mapped_) + data_off_ + it->second.offset;
            const size_t aligned_nb = (nb + 255u) & ~size_t(255u);
            if (aligned_nb <= h_vec_cap_) {
                if (h_vec_off_ + aligned_nb > h_vec_cap_) {
                    cudaStreamSynchronize(sv.stream);
                    h_vec_off_ = 0;
                }
                uint8_t* slot = h_vec_ + h_vec_off_;
                h_vec_off_ += aligned_nb;
                memcpy(slot, srcp, nb);
                cudaMemcpyAsync(dst, slot, nb, cudaMemcpyHostToDevice, sv.stream);
            } else {
                cudaMemcpyAsync(dst, srcp, nb, cudaMemcpyHostToDevice, sv.stream);
            }
            return true;
        };
        auto sgemm_nt = [&](int M, int N, int K, const float* A, const float* W, float* C, int ldc, float alpha = 1.0f, float beta = 0.0f) {
            cublasSgemm(sv.cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W, K, A, K, &beta, C, ldc);
        };

        // Precompute RoPE 2D cos/sin table ONCE per image!
        {
            const int n_max = std::max(n_py, n_px) * (HD >> 2);
            k_vit_precompute_rope2d_f32<<<(n_max + 255) / 256, 256, 0, sv.stream>>>(d_ropey, d_ropex, n_px, n_py, HD, log_base);
        }

        // 1. Patch embed + pre_ln
        {
            auto it = tensors_.find("v.patch_embd.weight");
            const size_t pw_b = (size_t)it->second.nbytes;
            const size_t inp_b = (size_t)3 * n_py * cfg.patch_size * n_px * cfg.patch_size * sizeof(float);
            const size_t avail_inp = (sv.fp8_deq_bytes > align256(pw_b)) ? (sv.fp8_deq_bytes - align256(pw_b)) : 0;
            float* d_pw = d_w;
            cudaMemcpyAsync(d_pw, static_cast<const uint8_t*>(mapped_) + data_off_ + it->second.offset, pw_b, cudaMemcpyHostToDevice, sv.stream);
            if (inp_b <= avail_inp) {
                float* d_inp = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(sv.d_fp8_deq) + align256(pw_b));
                cudaMemcpyAsync(d_inp, h_inp_chw, inp_b, cudaMemcpyHostToDevice, sv.stream);
                k_vit_patch_embed_f32<<<dim3((D + 255) / 256, P), 256, 0, sv.stream>>>(d_inp, d_pw, d_x, n_px, n_py, cfg.patch_size, D);
            } else {
                const int ps = cfg.patch_size, nx = n_px * ps, ny = n_py * ps;
                const size_t py_b = (size_t)3 * ps * nx * sizeof(float);
                float* d_inp = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(sv.d_fp8_deq) + align256(pw_b));
                const int ppy = std::max(1, (int)(avail_inp / py_b));
                std::vector<float> tmp;
                for (int py0 = 0; py0 < n_py; py0 += ppy) {
                    const int pyc = std::min(ppy, n_py - py0);
                    const int rows = pyc * ps, y0 = py0 * ps;
                    const size_t c_plane = (size_t)rows * nx;
                    tmp.resize(3u * c_plane);
                    for (int c = 0; c < 3; ++c)
                        memcpy(tmp.data() + (size_t)c * c_plane, h_inp_chw + ((size_t)c * ny + y0) * nx, c_plane * sizeof(float));
                    cudaMemcpyAsync(d_inp, tmp.data(), tmp.size() * sizeof(float), cudaMemcpyHostToDevice, sv.stream);
                    k_vit_patch_embed_f32<<<dim3((D + 255) / 256, pyc * n_px), 256, 0, sv.stream>>>(d_inp, d_pw, d_x + (int64_t)py0 * n_px * D, n_px, pyc, ps, D);
                    cudaStreamSynchronize(sv.stream);
                }
            }
        }
        if (!load_f32_vec("v.pre_ln.weight", d_ln_w, sv.act_bytes)) return false;
        k_vit_rmsnorm_f32<<<P, 256, 0, sv.stream>>>(d_x, d_ln_w, d_x, P, D, cfg.eps);

        // 2. 30 Pixtral blocks — 100% IEEE-754 FP32, weight-outer (1x unique load per tensor!)
        float* d_wq = d_w;
        float* d_wo = d_w + (size_t)D * D; // 16 + 16 = 32 MiB <= 36 MiB!
        for (int il = 0; il < cfg.n_layers; ++il) {
            const std::string pfx = "v.blk." + std::to_string(il) + ".";

            // ln1 computed ONCE per layer (was 3x!)
            if (!load_f32_vec(pfx + "ln1.weight", d_ln_w, sv.act_bytes)) return false;
            k_vit_rmsnorm_f32<<<P, 256, 0, sv.stream>>>(d_x, d_ln_w, d_xn, P, D, cfg.eps);

            // K, V, Q, O each loaded ONCE (full M=P GEMM!)
            if (!load_rows_f32(pfx + "attn_k.weight", d_wq, 0, D, D)) return false;
            sgemm_nt(P, D, D, d_xn, d_wq, d_k, D);
            k_vit_rope2d_f32_tbl<<<P * H, 64, 0, sv.stream>>>(d_k, d_ropey, d_ropex, 0, P, n_px, H, HD);

            if (!load_rows_f32(pfx + "attn_v.weight", d_wq, 0, D, D)) return false;
            sgemm_nt(P, D, D, d_xn, d_wq, d_v, D);

            if (!load_rows_f32(pfx + "attn_q.weight", d_wq, 0, D, D)) return false;
            if (!load_rows_f32(pfx + "attn_out.weight", d_wo, 0, D, D)) return false;
            sgemm_nt(P, D, D, d_xn, d_wq, d_q, D, q_scale, 0.0f);
            k_vit_rope2d_f32_tbl<<<P * H, 64, 0, sv.stream>>>(d_q, d_ropey, d_ropex, 0, P, n_px, H, HD);

            // Batched multi-head attention (ALL H=16 heads in 1 cuBLAS call! Zero scatter_head!)
            for (int r0 = 0; r0 < P; r0 += Q_TILE) {
                const int qc = std::min(Q_TILE, P - r0);
                // QK^T: [H, qc, P]
                cublasSgemmStridedBatched(sv.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    P, qc, HD, &one,
                    d_k, D, (long long)HD,
                    d_q + (int64_t)r0 * D, D, (long long)HD,
                    &zero,
                    d_sc, P, (long long)qc * P, H);
                // Single-expf smem-cached softmax (1x MUFU.EX2, 1 HBM2 pass for P <= 4096!)
                k_vit_softmax_f32_fast<<<H * qc, 256, 0, sv.stream>>>(d_sc, H * qc, P);
                // PV directly into d_o[r0..r0+qc, h*HD..(h+1)*HD] (strideC = HD, ldc = D -> zero scatter!)
                cublasSgemmStridedBatched(sv.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    HD, qc, P, &one,
                    d_v, D, (long long)HD,
                    d_sc, P, (long long)qc * P,
                    &zero,
                    d_o + (int64_t)r0 * D, D, (long long)HD, H);
            }
            //attn_out directly added into d_x (beta = 1.0f -> drops k_vit_add_f32!)
            sgemm_nt(P, D, D, d_o, d_wo, d_x, D, 1.0f, 1.0f);

            // ln2 computed ONCE per layer!
            if (!load_f32_vec(pfx + "ln2.weight", d_ln_w, sv.act_bytes)) return false;
            k_vit_rmsnorm_f32<<<P, 256, 0, sv.stream>>>(d_x, d_ln_w, d_xn, P, D, cfg.eps);

            // Weight-outer FFN: 1x unique load per tensor (36.24 GB -> 2.265 GB = 16x less PCIe!)
            // d_u aliases dead d_k [P, D] + d_v [P, D] (= 2*D >= half_F = 3072!).
            float* d_u = d_k;
            for (int h0 = 0; h0 < F; h0 += half_F) {
                const int hc = std::min(half_F, F - h0);
                if (!load_rows_f32(pfx + "ffn_gate.weight", d_w, h0, hc, D)) return false;
                sgemm_nt(P, hc, D, d_xn, d_w, d_g + h0, F);
                if (!load_rows_f32(pfx + "ffn_up.weight", d_w, h0, hc, D)) return false;
                sgemm_nt(P, hc, D, d_xn, d_w, d_u, hc);
                const int64_t tot_sw = (int64_t)P * hc;
                k_vit_swiglu_half_f32<<<(int)((tot_sw + 255) / 256), 256, 0, sv.stream>>>(d_g, d_u, P, F, h0, hc);
            }
            // ffn_down loaded ONCE in 2 contiguous 1024xF halves, beta=1.0f straight into d_x!
            for (int n0 = 0; n0 < D; n0 += 1024) {
                const int nc = std::min(1024, D - n0);
                if (!load_rows_f32(pfx + "ffn_down.weight", d_w, n0, nc, F)) return false;
                sgemm_nt(P, nc, F, d_g, d_w, d_x + n0, D, 1.0f, 1.0f);
            }
        }

        // 3. Patch merger + Projector + IMG_BREAK — weight-outer (4x -> 1x reload!), 0 intermediate syncs!
        if (!load_f32_vec("mm.input_norm.weight", d_ln_w, sv.act_bytes)) return false;
        k_vit_rmsnorm_f32<<<P, 256, 0, sv.stream>>>(d_x, d_ln_w, d_x, P, D, cfg.eps);
        if (!load_f32_vec("v.token_embd.img_break", d_imgb, sv.act_bytes)) return false;

        // Reuse d_g/d_xn/d_k/d_v cleanly: MP <= P/4, so:
        //   d_im [MP, 8192] fits inside d_g [P, 6144] (since (P/4)*8192 = 2048*P <= 6144*P!)
        //   d_mg [MP, 2048] fits inside d_xn [P, 2048]
        //   d_m1 [MP, 3072] fits inside d_k+d_v [P, 4096]
        //   d_m2 [MP, 3072] fits at d_m1 + MP*PD (total 2*MP*PD = 1536*P <= 4096*P!)
        float* d_im = d_g;
        float* d_mg = d_xn;
        float* d_m1 = d_k;
        float* d_m2 = d_k + (size_t)MP * PD;
        k_vit_merge_im2col_f32_tile<<<dim3((D + 255) / 256, MP), 256, 0, sv.stream>>>(d_x, d_im, n_px, D, cfg.n_merge, 0, MP);
        for (int n0 = 0; n0 < D; n0 += 1024) {
            const int nc = std::min(1024, D - n0);
            if (!load_rows_f32("mm.patch_merger.weight", d_w, n0, nc, merge_in_d)) return false;
            sgemm_nt(MP, nc, merge_in_d, d_im, d_w, d_mg + n0, D);
        }
        if (!load_rows_f32("mm.1.weight", d_w, 0, PD, D)) return false;
        sgemm_nt(MP, PD, D, d_mg, d_w, d_m1, PD);
        k_vit_gelu_f32<<<((int64_t)MP * PD + 255) / 256, 256, 0, sv.stream>>>(d_m1, (int64_t)MP * PD);
        for (int n0 = 0; n0 < PD; n0 += 1536) {
            const int nc = std::min(1536, PD - n0);
            if (!load_rows_f32("mm.2.weight", d_w, n0, nc, PD)) return false;
            sgemm_nt(MP, nc, PD, d_m1, d_w, d_m2 + n0, PD);
        }

        // Single D2H + single sync at the very end!
        std::vector<float> h_mm2((size_t)MP * PD);
        std::vector<float> h_ib(PD);
        cudaMemcpyAsync(h_mm2.data(), d_m2, (size_t)MP * PD * sizeof(float), cudaMemcpyDeviceToHost, sv.stream);
        cudaMemcpyAsync(h_ib.data(), d_imgb, (size_t)PD * sizeof(float), cudaMemcpyDeviceToHost, sv.stream);
        cudaStreamSynchronize(sv.stream);

        out_embd.resize((size_t)n_out_tok * PD);
        for (int gy = 0; gy < my; ++gy) {
            memcpy(out_embd.data() + (size_t)gy * (mx + 1) * PD,
                   h_mm2.data() + (size_t)gy * mx * PD,
                   (size_t)mx * PD * sizeof(float));
            if (gy + 1 < my) {
                memcpy(out_embd.data() + (size_t)(gy * (mx + 1) + mx) * PD,
                       h_ib.data(),
                       (size_t)PD * sizeof(float));
            }
        }
        return true;
    }

private:
    int fd_ = -1;
    void* mapped_ = nullptr;
    size_t mapped_size_ = 0;
    size_t data_off_ = 0;
    std::unordered_map<std::string, TensorDesc> tensors_;

    cudaStream_t copy_stream_ = nullptr;
    cudaEvent_t  ev_h2d_[2]  = {};
    cudaEvent_t  ev_comp_[2] = {};
    uint8_t*     h_ring_[2]  = {};
    size_t       h_ring_cap_ = 24u * 1024u * 1024u;
    uint8_t*     h_vec_      = nullptr;
    size_t       h_vec_cap_  = 1024u * 1024u; // 1 MiB pinned bump arena for ~63 norm/img_break vecs/image (~508 KiB)
    size_t       h_vec_off_  = 0;

    bool ensure_streams(std::string& err) {
        if (copy_stream_) return true;
        if (cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking) != cudaSuccess) {
            err = "cudaStreamCreate(copy_stream) failed"; return false;
        }
        for (int i = 0; i < 2; ++i) {
            if (cudaEventCreateWithFlags(&ev_h2d_[i], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_comp_[i], cudaEventDisableTiming) != cudaSuccess ||
                cudaHostAlloc(&h_ring_[i], h_ring_cap_, cudaHostAllocDefault) != cudaSuccess) {
                err = "event/pinned ring alloc failed"; return false;
            }
        }
        if (cudaHostAlloc(&h_vec_, h_vec_cap_, cudaHostAllocDefault) != cudaSuccess) {
            err = "pinned vec alloc failed"; return false;
        }
        return true;
    }
};

} // namespace nc_vit
