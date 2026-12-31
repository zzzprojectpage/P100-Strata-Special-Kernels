// engine/src/nemochonk/nc_kernels.cu - Multi-SM (sm_75..sm_120) roofline CUDA kernels for Mistral 5 NemoChonk.
#include "nc_kernels.cuh"
#include "strata/kernels/dp4a.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <float.h>

namespace strata::nemochonk {

// ---- Runtime per-device SM capability cache ----
static int g_dev_sm_cache[32] = {};

int nc_device_sm_version(int dev_id) {
    if (dev_id >= 0 && dev_id < 32 && g_dev_sm_cache[dev_id] != 0) {
        return g_dev_sm_cache[dev_id];
    }
    int major = 8, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_id) != cudaSuccess) {
        return 80;
    }
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev_id);
    int sm = major * 10 + minor;
    if (dev_id >= 0 && dev_id < 32) g_dev_sm_cache[dev_id] = sm;
    return sm;
}

bool nc_device_has_bf16_tc(int dev_id) {
    return nc_device_sm_version(dev_id) >= 80;
}

static int current_device_sm() {
    int dev = 0;
    cudaGetDevice(&dev);
    return nc_device_sm_version(dev);
}

static inline bool nc_hgemm_sm60_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_NC_HGEMM_SM60");
        return v ? std::atoi(v) : 1;
    }();
    return env != 0 && current_device_sm() == 60;
}

// ---- Cross-SM (sm_75..sm_120) bit-exact BF16 device helpers ----
__device__ __forceinline__ float nc_bf16_to_f32_dev(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(x);
#else
    uint16_t raw;
    memcpy(&raw, &x, 2);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
#endif
}

__device__ __forceinline__ __nv_bfloat16 nc_f32_to_bf16_dev(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __float2bfloat16(x);
#else
    uint32_t i = __float_as_uint(x);
    uint16_t raw = ((i & 0x7FFFFFFFu) > 0x7F800000u)
        ? static_cast<uint16_t>((i >> 16) | 64u)
        : static_cast<uint16_t>((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, 2);
    return out;
#endif
}

__device__ __forceinline__ float2 nc_bf162_to_f32x2_dev(uint32_t pair_bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 b2;
    memcpy(&b2, &pair_bits, 4);
    return __bfloat1622float2(b2);
#else
    float2 r;
    r.x = __uint_as_float((pair_bits & 0xFFFFu) << 16);
    r.y = __uint_as_float(pair_bits & 0xFFFF0000u);
    return r;
#endif
}

__device__ __forceinline__ uint32_t nc_f32x2_to_bf162_bits(float a, float b) {
    __nv_bfloat16 ba = nc_f32_to_bf16_dev(a);
    __nv_bfloat16 bb = nc_f32_to_bf16_dev(b);
    uint16_t ra, rb;
    memcpy(&ra, &ba, 2);
    memcpy(&rb, &bb, 2);
    return static_cast<uint32_t>(ra) | (static_cast<uint32_t>(rb) << 16);
}

// ---- Device math helpers ----
__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

__device__ __forceinline__ float d_bf16_round(float x) {
    return nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(x));
}

__device__ __forceinline__ float d_clamped_relu2(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * inv_clamp);
    c = d_bf16_round(c);
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float d_clamped_relu2_fp32(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * inv_clamp);
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float d_e8m0_to_f32(uint8_t e) {
    if (e == 0) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Zero-memory, branchless, 3-instruction register-only 2x OCP MXFP4 E2M1 decode (0 constant-memory serialization!).
// Packing 2*|E2M1(0..7)| = {0,1,2,3,4,6,8,12} into one 32-bit literal 0xC8643210u (scale by 0.5f once per 32-weight block!).
__device__ __forceinline__ float d_e2m1_2x_reg(uint32_t nib) {
    uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    float v = __uint2float_rn(mag);
    uint32_t bits = __float_as_uint(v) | ((nib & 8u) << 28);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

// ============================================================================
// 1. Wide Residual (3 FP32 streams) - Single-Pass float4 Vectorized Roofline
// ============================================================================

// Fused Q8_1 block epilogue helpers (100% bit-exact match with k_quant_bf16_to_act_img!)
// Group of 8 contiguous threads (sub8 = 0..7), each holding 4 consecutive BF16-rounded floats -> 1 Q8_1 block (32 elems)
__device__ __forceinline__ void d_store_q8_block_8x4(
    float y0, float y1, float y2, float y3,
    int blk, int sub8, uint8_t* __restrict__ act_q8, int K, size_t dsz) {
    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const bool live = (amax >= 1e-30f);
    const float d  = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(y0 * id)));
    const int q1 = max(-127, min(127, __float2int_rn(y1 * id)));
    const int q2 = max(-127, min(127, __float2int_rn(y2 * id)));
    const int q3 = max(-127, min(127, __float2int_rn(y3 * id)));
    const uint32_t packed = ((uint32_t)(uint8_t)(int8_t)q0)
                          | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                          | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                          | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    reinterpret_cast<uint32_t*>(act_q8)[blk * 8 + sub8] = packed;
    int sq = q0 + q1 + q2 + q3;
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
    if (sub8 == 0) {
        reinterpret_cast<float*>(act_q8 + K)[blk] = d;
        reinterpret_cast<float*>(act_q8 + K + dsz)[blk] = d * (float)sq;
    }
}

// Full warp (32 lanes), each holding 1 BF16-rounded float -> 1 Q8_1 block (32 elems)
__device__ __forceinline__ void d_store_q8_block_32x1(
    float y, int blk, int lane, uint8_t* __restrict__ act_q8, int K, size_t dsz) {
    float amax = fabsf(y);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const bool live = (amax >= 1e-30f);
    const float d  = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(y * id)));
    reinterpret_cast<int8_t*>(act_q8)[blk * 32 + lane] = (int8_t)q;
    int sq = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) {
        reinterpret_cast<float*>(act_q8 + K)[blk] = d;
        reinterpret_cast<float*>(act_q8 + K + dsz)[blk] = d * (float)sq;
    }
}

__global__ void k_embed_to_wide_streams(const __nv_bfloat16* __restrict__ emb_rows,
                                        float* __restrict__ streams,
                                        int T, int H, int R) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * R * H;
    if (idx >= total) return;
    int h = (int)(idx % H);
    int t = (int)(idx / ((int64_t)R * H));
    streams[idx] = nc_bf16_to_f32_dev(emb_rows[(int64_t)t * H + h]);
}

void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams,
                              int T, int H, int R, cudaStream_t stream) {
    int64_t total = (int64_t)T * R * H;
    k_embed_to_wide_streams<<<(int)((total + 255) / 256), 256, 0, stream>>>(emb_rows, streams, T, H, R);
}

// Fast single-pass float4 WideResidual read+RMSNorm for H%4==0 && H<=6144 && R==3 (Nano H=3072, Flash H=5632)
// Reads the 3 FP32 streams ONCE (2x less memory traffic!), caches up to 6 float4s in registers (0 spills!).
__global__ void k_wide_read_rmsnorm_v4(const float* __restrict__ streams,
                                       const float* __restrict__ read_param,
                                       const __nv_bfloat16* __restrict__ norm_w,
                                       __nv_bfloat16* __restrict__ out,
                                       int H, float eps, bool prebaked,
                                       uint8_t* __restrict__ out_act_q8, size_t dsz) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int H4 = H >> 2;       // 768 for Nano, 1408 for Flash
    __shared__ float s_warp[8];

    const float f0 = prebaked ? read_param[0] : d_sigmoid(read_param[0]);
    const float f1 = prebaked ? read_param[1] : d_sigmoid(read_param[1]);
    const float f2 = prebaked ? read_param[2] : d_sigmoid(read_param[2]);

    const float4* st0 = reinterpret_cast<const float4*>(streams + (int64_t)t * 3 * H);
    const float4* st1 = st0 + H4;
    const float4* st2 = st1 + H4;

    float4 xr[6];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            float4 a = st0[i];
            float4 b = st1[i];
            float4 c = st2[i];
            float4 m;
            m.x = d_bf16_round(fmaf(a.x, f0, fmaf(b.x, f1, c.x * f2)));
            m.y = d_bf16_round(fmaf(a.y, f0, fmaf(b.y, f1, c.y * f2)));
            m.z = d_bf16_round(fmaf(a.z, f0, fmaf(b.z, f1, c.z * f2)));
            m.w = d_bf16_round(fmaf(a.w, f0, fmaf(b.w, f1, c.w * f2)));
            xr[k] = m;
            sumsq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq))));
        }
    }

    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];

    const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
    uint2* out4 = reinterpret_cast<uint2*>(out + (int64_t)t * H);
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            uint2 wbits = nw4[i];
            float2 w01 = nc_bf162_to_f32x2_dev(wbits.x);
            float2 w23 = nc_bf162_to_f32x2_dev(wbits.y);
            float4 m = xr[k];
            uint2 ob;
            ob.x = nc_f32x2_to_bf162_bits(m.x * inv_rms * w01.x, m.y * inv_rms * w01.y);
            ob.y = nc_f32x2_to_bf162_bits(m.z * inv_rms * w23.x, m.w * inv_rms * w23.y);
            out4[i] = ob;
        }
    }
    if (out_act_q8 != nullptr && t == 0) {
        // P7-2b: separate unroll-1 pass reads L1-hot out4[i] so d_store_q8_block_8x4 inlines 1x vs 6x (0 spills!).
        #pragma unroll 1
        for (int k = 0; k < 6; ++k) {
            const int i = tid + k * 256;
            if (i < H4) {
                const uint2 ob = out4[i];
                const float2 y01 = nc_bf162_to_f32x2_dev(ob.x);
                const float2 y23 = nc_bf162_to_f32x2_dev(ob.y);
                d_store_q8_block_8x4(y01.x, y01.y, y23.x, y23.y, i >> 3, i & 7, out_act_q8, H, dsz);
            }
        }
    }
}

__global__ void k_wide_read_rmsnorm(const float* __restrict__ streams,
                                    const float* __restrict__ read_param,
                                    const __nv_bfloat16* __restrict__ norm_w,
                                    __nv_bfloat16* __restrict__ out,
                                    int H, int R, float eps, bool prebaked) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_factors[8];
    __shared__ float s_warp[8];
    if (tid < R) s_factors[tid] = prebaked ? read_param[tid] : d_sigmoid(read_param[tid]);
    __syncthreads();

    const float* st = streams + (int64_t)t * R * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float mix = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (r < R) mix = fmaf(st[(int64_t)r * H + h], s_factors[r], mix);
        }
        float x = d_bf16_round(mix);
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    float inv_rms = s_warp[0];

    __nv_bfloat16* out_row = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float mix = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (r < R) mix = fmaf(st[(int64_t)r * H + h], s_factors[r], mix);
        }
        float x = d_bf16_round(mix);
        out_row[h] = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(norm_w[h]));
    }
}

static inline bool nc_wide_nano_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_WIDE_NANO");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

// Nano H=3072 R=3 specialized wide_read_rmsnorm (exact 3 float4s/thr, zero dead branches, 32 regs vs 54, 0 spills, bit-exact)
__global__ void __launch_bounds__(256)
k_wide_read_rmsnorm_nano(const float* __restrict__ streams,
                         const float* __restrict__ read_param,
                         const __nv_bfloat16* __restrict__ norm_w,
                         __nv_bfloat16* __restrict__ out,
                         float eps, bool prebaked) {
    constexpr int H = 3072, H4 = 768;
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    __shared__ float s_warp[8];

    const float f0 = prebaked ? __ldg(read_param)     : d_sigmoid(__ldg(read_param));
    const float f1 = prebaked ? __ldg(read_param + 1) : d_sigmoid(__ldg(read_param + 1));
    const float f2 = prebaked ? __ldg(read_param + 2) : d_sigmoid(__ldg(read_param + 2));

    const float4* st0 = reinterpret_cast<const float4*>(streams + (int64_t)t * 3 * H);
    const float4* st1 = st0 + H4;
    const float4* st2 = st1 + H4;

    float4 xr[3];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int i = tid + k * 256;
        float4 a = __ldg(st0 + i);
        float4 b = __ldg(st1 + i);
        float4 c = __ldg(st2 + i);
        float4 m;
        m.x = d_bf16_round(fmaf(a.x, f0, fmaf(b.x, f1, c.x * f2)));
        m.y = d_bf16_round(fmaf(a.y, f0, fmaf(b.y, f1, c.y * f2)));
        m.z = d_bf16_round(fmaf(a.z, f0, fmaf(b.z, f1, c.z * f2)));
        m.w = d_bf16_round(fmaf(a.w, f0, fmaf(b.w, f1, c.w * f2)));
        xr[k] = m;
        sumsq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq))));
    }

    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];

    const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
    uint2* out4 = reinterpret_cast<uint2*>(out + (int64_t)t * H);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int i = tid + k * 256;
        uint2 wbits = __ldg(nw4 + i);
        float2 w01 = nc_bf162_to_f32x2_dev(wbits.x);
        float2 w23 = nc_bf162_to_f32x2_dev(wbits.y);
        float4 m = xr[k];
        uint2 ob;
        ob.x = nc_f32x2_to_bf162_bits(m.x * inv_rms * w01.x, m.y * inv_rms * w01.y);
        ob.y = nc_f32x2_to_bf162_bits(m.z * inv_rms * w23.x, m.w * inv_rms * w23.y);
        out4[i] = ob;
    }
}

void nc_wide_read_rmsnorm(const float* streams, const float* d_read_param,
                          const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                          int T, int H, int R, float eps, cudaStream_t stream, bool prebaked,
                          uint8_t* out_act_q8) {
    if (R == 3 && (H & 3) == 0 && H <= 6144) {
        const bool fuse_q8 = (out_act_q8 != nullptr && T == 1 && (H & 127) == 0);
        if (nc_wide_nano_enabled() && H == 3072 && !fuse_q8 && T > 0) {
            k_wide_read_rmsnorm_nano<<<T, 256, 0, stream>>>(
                streams, d_read_param, norm_w, out, eps, prebaked);
            return;
        }
        k_wide_read_rmsnorm_v4<<<T, 256, 0, stream>>>(
            streams, d_read_param, norm_w, out, H, eps, prebaked,
            fuse_q8 ? out_act_q8 : nullptr, fuse_q8 ? nc_act_img_dsz(H) : 0);
    } else {
        k_wide_read_rmsnorm<<<T, 256, 0, stream>>>(streams, d_read_param, norm_w, out, H, R, eps, prebaked);
        if (out_act_q8 != nullptr && T == 1) nc_quant_bf16_to_act_img(out, out_act_q8, 1, H, stream);
    }
}

__global__ void k_wide_write_v4(float* __restrict__ streams,
                                const __nv_bfloat16* __restrict__ update,
                                const __nv_bfloat16* __restrict__ extra_update,
                                const float* __restrict__ write_param,
                                const float* __restrict__ ret_param,
                                float max_forget, int T, int H, bool prebaked) {
    const int H4 = H >> 2;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)T * H4;
    if (idx >= total) return;

    const float w0 = prebaked ? write_param[0] : (2.0f * d_sigmoid(write_param[0]));
    const float w1 = prebaked ? write_param[1] : (2.0f * d_sigmoid(write_param[1]));
    const float w2 = prebaked ? write_param[2] : (2.0f * d_sigmoid(write_param[2]));
    const float r0 = prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[0]));
    const float r1 = prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[1]));
    const float r2 = prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[2]));

    const int t = (int)(idx / H4);
    const int i = (int)(idx % H4);

    uint2 u = reinterpret_cast<const uint2*>(update)[idx];
    float2 u01 = nc_bf162_to_f32x2_dev(u.x);
    float2 u23 = nc_bf162_to_f32x2_dev(u.y);
    if (extra_update != nullptr) {
        uint2 e = reinterpret_cast<const uint2*>(extra_update)[idx];
        float2 e01 = nc_bf162_to_f32x2_dev(e.x);
        float2 e23 = nc_bf162_to_f32x2_dev(e.y);
        u01.x += e01.x; u01.y += e01.y;
        u23.x += e23.x; u23.y += e23.y;
    }

    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H) + i;
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    auto upd = [&](float4* ptr, float rf, float wf) {
        float4 s = *ptr;
        s.x = fmaf(s.x, rf, wf * u01.x);
        s.y = fmaf(s.y, rf, wf * u01.y);
        s.z = fmaf(s.z, rf, wf * u23.x);
        s.w = fmaf(s.w, rf, wf * u23.y);
        *ptr = s;
    };
    upd(st0, r0, w0);
    upd(st1, r1, w1);
    upd(st2, r2, w2);
}

__global__ void k_wide_write(float* __restrict__ streams,
                             const __nv_bfloat16* __restrict__ update,
                             const __nv_bfloat16* __restrict__ extra_update,
                             const float* __restrict__ write_param,
                             const float* __restrict__ ret_param,
                             float max_forget, int T, int H, int R, bool prebaked) {
    __shared__ float s_wf[8];
    __shared__ float s_rf[8];
    if (threadIdx.x < R) {
        s_wf[threadIdx.x] = prebaked ? write_param[threadIdx.x] : (2.0f * d_sigmoid(write_param[threadIdx.x]));
        s_rf[threadIdx.x] = prebaked ? ret_param[threadIdx.x] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[threadIdx.x]));
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * H;
    if (idx >= total) return;
    int t = (int)(idx / H);
    int h = (int)(idx % H);

    float u = nc_bf16_to_f32_dev(update[idx]);
    if (extra_update != nullptr) u += nc_bf16_to_f32_dev(extra_update[idx]);

    float* st = streams + (int64_t)t * R * H + h;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (r < R) {
            int64_t off = (int64_t)r * H;
            st[off] = fmaf(st[off], s_rf[r], s_wf[r] * u);
        }
    }
}

// Nano H=3072 R=3 specialized wide_write (block=64 -> 36 CTAs @ T=3 for SM balance, zero div/mod, 0 spills, bit-exact)
template <bool HasExtra>
__global__ void __launch_bounds__(64)
k_wide_write_nano(float* __restrict__ streams,
                  const __nv_bfloat16* __restrict__ update,
                  const __nv_bfloat16* __restrict__ extra_update,
                  const float* __restrict__ write_param,
                  const float* __restrict__ ret_param,
                  float max_forget, bool prebaked) {
    constexpr int H4 = 768;
    const int t = blockIdx.y;
    const int i = blockIdx.x * 64 + threadIdx.x;

    const float w0 = prebaked ? __ldg(write_param)     : (2.0f * d_sigmoid(__ldg(write_param)));
    const float w1 = prebaked ? __ldg(write_param + 1) : (2.0f * d_sigmoid(__ldg(write_param + 1)));
    const float w2 = prebaked ? __ldg(write_param + 2) : (2.0f * d_sigmoid(__ldg(write_param + 2)));
    const float r0 = prebaked ? __ldg(ret_param)       : (1.0f - max_forget + max_forget * d_sigmoid(__ldg(ret_param)));
    const float r1 = prebaked ? __ldg(ret_param + 1)   : (1.0f - max_forget + max_forget * d_sigmoid(__ldg(ret_param + 1)));
    const float r2 = prebaked ? __ldg(ret_param + 2)   : (1.0f - max_forget + max_forget * d_sigmoid(__ldg(ret_param + 2)));

    const int64_t idx = (int64_t)t * H4 + i;
    uint2 u = __ldg(reinterpret_cast<const uint2*>(update) + idx);
    float2 u01 = nc_bf162_to_f32x2_dev(u.x);
    float2 u23 = nc_bf162_to_f32x2_dev(u.y);
    if constexpr (HasExtra) {
        uint2 e = __ldg(reinterpret_cast<const uint2*>(extra_update) + idx);
        float2 e01 = nc_bf162_to_f32x2_dev(e.x);
        float2 e23 = nc_bf162_to_f32x2_dev(e.y);
        u01.x += e01.x; u01.y += e01.y;
        u23.x += e23.x; u23.y += e23.y;
    }

    float4* st0 = reinterpret_cast<float4*>(streams) + (int64_t)t * (3 * H4) + i;
    float4 s0 = st0[0];
    float4 s1 = st0[H4];
    float4 s2 = st0[2 * H4];
    s0.x = fmaf(s0.x, r0, w0 * u01.x); s0.y = fmaf(s0.y, r0, w0 * u01.y);
    s0.z = fmaf(s0.z, r0, w0 * u23.x); s0.w = fmaf(s0.w, r0, w0 * u23.y);
    s1.x = fmaf(s1.x, r1, w1 * u01.x); s1.y = fmaf(s1.y, r1, w1 * u01.y);
    s1.z = fmaf(s1.z, r1, w1 * u23.x); s1.w = fmaf(s1.w, r1, w1 * u23.y);
    s2.x = fmaf(s2.x, r2, w2 * u01.x); s2.y = fmaf(s2.y, r2, w2 * u01.y);
    s2.z = fmaf(s2.z, r2, w2 * u23.x); s2.w = fmaf(s2.w, r2, w2 * u23.y);
    st0[0] = s0;
    st0[H4] = s1;
    st0[2 * H4] = s2;
}

void nc_wide_write(float* streams, const __nv_bfloat16* update,
                   const __nv_bfloat16* extra_update,
                   const float* d_write_param, const float* d_ret_param,
                   float max_forget, int T, int H, int R, cudaStream_t stream, bool prebaked) {
    if (R == 3 && (H & 3) == 0) {
        if (nc_wide_nano_enabled() && H == 3072 && T > 0 && T <= 65535) {
            if (extra_update != nullptr)
                k_wide_write_nano<true><<<dim3(12, T), 64, 0, stream>>>(
                    streams, update, extra_update, d_write_param, d_ret_param, max_forget, prebaked);
            else
                k_wide_write_nano<false><<<dim3(12, T), 64, 0, stream>>>(
                    streams, update, nullptr, d_write_param, d_ret_param, max_forget, prebaked);
            return;
        }
        int64_t total = (int64_t)T * (H >> 2);
        k_wide_write_v4<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            streams, update, extra_update, d_write_param, d_ret_param, max_forget, T, H, prebaked);
    } else {
        int64_t total = (int64_t)T * H;
        k_wide_write<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            streams, update, extra_update, d_write_param, d_ret_param, max_forget, T, H, R, prebaked);
    }
}

// ============================================================================
// 2. RMSNorm, LayerNorm, ClampedReLU2, Elementwise & Fused Projection Splitters
// ============================================================================
template <typename InT>
__global__ void k_rmsnorm_tmpl(const InT* __restrict__ in,
                               const __nv_bfloat16* __restrict__ w,
                               __nv_bfloat16* __restrict__ out,
                               int H, float eps,
                               uint8_t* __restrict__ out_act_q8, size_t dsz) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_warp[8];
    const InT* row = in + (int64_t)t * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float x;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) x = nc_bf16_to_f32_dev(row[h]);
        else x = row[h];
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    float inv_rms = s_warp[0];

    __nv_bfloat16* dst = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float x;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) x = nc_bf16_to_f32_dev(row[h]);
        else x = row[h];
        __nv_bfloat16 ob = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(w[h]));
        dst[h] = ob;
        if (out_act_q8 != nullptr && t == 0) {
            d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31, out_act_q8, H, dsz);
        }
    }
}

// K6-5 (STRATA_NC_NORM_VEC4=1): single-pass register-cached uint4 (8x BF16) RMSNorm with out_stride.
// Supports H <= 4096 (256 thr x <=2 uint4/thr), H % 8 == 0, 16-byte aligned rows.
__global__ void __launch_bounds__(256)
k_rmsnorm_bf16_strided_vec4(const __nv_bfloat16* __restrict__ in,
                            const __nv_bfloat16* __restrict__ w,
                            __nv_bfloat16* __restrict__ out,
                            int H, int out_stride, float eps) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const int H8 = H >> 3;
    const uint4* row = reinterpret_cast<const uint4*>(in + (int64_t)t * H);
    const uint4* w4  = reinterpret_cast<const uint4*>(w);
    uint4* dst = reinterpret_cast<uint4*>(out + (int64_t)t * out_stride);
    uint4 cache[2];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int idx = tid + k * 256;
        if (idx < H8) {
            const uint4 u = __ldg(row + idx);
            cache[k] = u;
            const float2 f0 = nc_bf162_to_f32x2_dev(u.x);
            const float2 f1 = nc_bf162_to_f32x2_dev(u.y);
            const float2 f2 = nc_bf162_to_f32x2_dev(u.z);
            const float2 f3 = nc_bf162_to_f32x2_dev(u.w);
            sumsq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, sumsq));
            sumsq = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sumsq));
            sumsq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, sumsq));
            sumsq = fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sumsq));
        }
    }
    __shared__ float s_warp[8];
    sumsq = warp_reduce_sum(sumsq);
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int idx = tid + k * 256;
        if (idx < H8) {
            const uint4 u = cache[k];
            const uint4 wu = __ldg(w4 + idx);
            const float2 x0 = nc_bf162_to_f32x2_dev(u.x),  ww0 = nc_bf162_to_f32x2_dev(wu.x);
            const float2 x1 = nc_bf162_to_f32x2_dev(u.y),  ww1 = nc_bf162_to_f32x2_dev(wu.y);
            const float2 x2 = nc_bf162_to_f32x2_dev(u.z),  ww2 = nc_bf162_to_f32x2_dev(wu.z);
            const float2 x3 = nc_bf162_to_f32x2_dev(u.w),  ww3 = nc_bf162_to_f32x2_dev(wu.w);
            uint4 o;
            o.x = nc_f32x2_to_bf162_bits(x0.x * inv_rms * ww0.x, x0.y * inv_rms * ww0.y);
            o.y = nc_f32x2_to_bf162_bits(x1.x * inv_rms * ww1.x, x1.y * inv_rms * ww1.y);
            o.z = nc_f32x2_to_bf162_bits(x2.x * inv_rms * ww2.x, x2.y * inv_rms * ww2.y);
            o.w = nc_f32x2_to_bf162_bits(x3.x * inv_rms * ww3.x, x3.y * inv_rms * ww3.y);
            dst[idx] = o;
        }
    }
}

__global__ void __launch_bounds__(256)
k_rmsnorm_bf16_strided_scalar(const __nv_bfloat16* __restrict__ in,
                              const __nv_bfloat16* __restrict__ w,
                              __nv_bfloat16* __restrict__ out,
                              int H, int out_stride, float eps) {
    const int t = blockIdx.x, tid = threadIdx.x;
    __shared__ float s_warp[8];
    const __nv_bfloat16* row = in + (int64_t)t * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += 256) {
        const float x = nc_bf16_to_f32_dev(row[h]);
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];
    __nv_bfloat16* dst = out + (int64_t)t * out_stride;
    for (int h = tid; h < H; h += 256) {
        const float x = nc_bf16_to_f32_dev(row[h]);
        dst[h] = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(w[h]));
    }
}

static inline bool nc_norm_vec4_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_NORM_VEC4");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

void nc_rmsnorm_bf16_strided(const __nv_bfloat16* in, const __nv_bfloat16* w,
                             __nv_bfloat16* out, int T, int H, int out_stride,
                             float eps, cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    if (nc_norm_vec4_enabled() && H <= 4096 && ((H | out_stride) & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(w) |
          reinterpret_cast<uintptr_t>(out)) & 15u) == 0u) {
        k_rmsnorm_bf16_strided_vec4<<<T, 256, 0, stream>>>(in, w, out, H, out_stride, eps);
        return;
    }
    k_rmsnorm_bf16_strided_scalar<<<T, 256, 0, stream>>>(in, w, out, H, out_stride, eps);
}

void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                     __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream) {
    if (nc_norm_vec4_enabled() && T > 0 && H > 0 && H <= 4096 && (H & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(w) |
          reinterpret_cast<uintptr_t>(out)) & 15u) == 0u) {
        k_rmsnorm_bf16_strided_vec4<<<T, 256, 0, stream>>>(in, w, out, H, H, eps);
        return;
    }
    k_rmsnorm_tmpl<__nv_bfloat16><<<T, 256, 0, stream>>>(in, w, out, H, eps, nullptr, 0);
}

__global__ void __launch_bounds__(256) k_mtp_norm_concat_bf16(
    const __nv_bfloat16* __restrict__ emb, const __nv_bfloat16* __restrict__ norm_e,
    const __nv_bfloat16* __restrict__ prev_h, const __nv_bfloat16* __restrict__ norm_h,
    __nv_bfloat16* __restrict__ out_concat, int H, float eps) {
    const int t = blockIdx.x >> 1;
    const int side = blockIdx.x & 1;
    const int tid = threadIdx.x;
    const __nv_bfloat16* row = (side == 0 ? emb : prev_h) + (int64_t)t * H;
    const __nv_bfloat16* w   = (side == 0 ? norm_e : norm_h);
    __shared__ float s_warp[8];
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += 256) {
        float x = nc_bf16_to_f32_dev(row[h]);
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];
    __nv_bfloat16* dst = out_concat + ((int64_t)t * 2 + side) * H;
    for (int h = tid; h < H; h += 256) {
        float x = nc_bf16_to_f32_dev(row[h]);
        dst[h] = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(w[h]));
    }
}

__global__ void __launch_bounds__(256) k_mtp_norm_concat_bf16_vec4(
    const __nv_bfloat16* __restrict__ emb, const __nv_bfloat16* __restrict__ norm_e,
    const __nv_bfloat16* __restrict__ prev_h, const __nv_bfloat16* __restrict__ norm_h,
    __nv_bfloat16* __restrict__ out_concat, int H, float eps) {
    const int t = blockIdx.x >> 1, side = blockIdx.x & 1, tid = threadIdx.x;
    const int H8 = H >> 3;
    const uint4* row = reinterpret_cast<const uint4*>((side == 0 ? emb : prev_h) + (int64_t)t * H);
    const uint4* w4  = reinterpret_cast<const uint4*>(side == 0 ? norm_e : norm_h);
    uint4* dst = reinterpret_cast<uint4*>(out_concat + ((int64_t)t * 2 + side) * H);
    uint4 cache[2];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int idx = tid + k * 256;
        if (idx < H8) {
            const uint4 u = __ldg(row + idx);
            cache[k] = u;
            const float2 f0 = nc_bf162_to_f32x2_dev(u.x);
            const float2 f1 = nc_bf162_to_f32x2_dev(u.y);
            const float2 f2 = nc_bf162_to_f32x2_dev(u.z);
            const float2 f3 = nc_bf162_to_f32x2_dev(u.w);
            sumsq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, sumsq));
            sumsq = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sumsq));
            sumsq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, sumsq));
            sumsq = fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sumsq));
        }
    }
    __shared__ float s_warp[8];
    sumsq = warp_reduce_sum(sumsq);
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int idx = tid + k * 256;
        if (idx < H8) {
            const uint4 u = cache[k];
            const uint4 wu = __ldg(w4 + idx);
            const float2 x0 = nc_bf162_to_f32x2_dev(u.x),  ww0 = nc_bf162_to_f32x2_dev(wu.x);
            const float2 x1 = nc_bf162_to_f32x2_dev(u.y),  ww1 = nc_bf162_to_f32x2_dev(wu.y);
            const float2 x2 = nc_bf162_to_f32x2_dev(u.z),  ww2 = nc_bf162_to_f32x2_dev(wu.z);
            const float2 x3 = nc_bf162_to_f32x2_dev(u.w),  ww3 = nc_bf162_to_f32x2_dev(wu.w);
            uint4 o;
            o.x = nc_f32x2_to_bf162_bits(x0.x * inv_rms * ww0.x, x0.y * inv_rms * ww0.y);
            o.y = nc_f32x2_to_bf162_bits(x1.x * inv_rms * ww1.x, x1.y * inv_rms * ww1.y);
            o.z = nc_f32x2_to_bf162_bits(x2.x * inv_rms * ww2.x, x2.y * inv_rms * ww2.y);
            o.w = nc_f32x2_to_bf162_bits(x3.x * inv_rms * ww3.x, x3.y * inv_rms * ww3.y);
            dst[idx] = o;
        }
    }
}

void nc_mtp_norm_concat_bf16(const __nv_bfloat16* emb, const __nv_bfloat16* norm_e,
                             const __nv_bfloat16* prev_h, const __nv_bfloat16* norm_h,
                             __nv_bfloat16* out_concat, int T, int H, float eps,
                             cudaStream_t stream) {
    if (T <= 0) return;
    if (nc_norm_vec4_enabled() && H > 0 && H <= 4096 && (H & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(emb) | reinterpret_cast<uintptr_t>(norm_e) |
          reinterpret_cast<uintptr_t>(prev_h) | reinterpret_cast<uintptr_t>(norm_h) |
          reinterpret_cast<uintptr_t>(out_concat)) & 15u) == 0u) {
        k_mtp_norm_concat_bf16_vec4<<<2 * T, 256, 0, stream>>>(emb, norm_e, prev_h, norm_h, out_concat, H, eps);
        return;
    }
    k_mtp_norm_concat_bf16<<<2 * T, 256, 0, stream>>>(emb, norm_e, prev_h, norm_h, out_concat, H, eps);
}

__global__ void __launch_bounds__(256) k_mtp_add2_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ res, const __nv_bfloat16* __restrict__ routed,
    const __nv_bfloat16* __restrict__ shared, const __nv_bfloat16* __restrict__ w_final,
    __nv_bfloat16* __restrict__ out_h, int H, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t base = (int64_t)t * H;
    __shared__ float s_warp[8];
    __shared__ __nv_bfloat16 s_x[4096];
    const bool use_smem = (H <= 4096);
    float sumsq = 0.0f;
    #pragma unroll 1
    for (int h = tid; h < H; h += 256) {
        float ffn_f = nc_bf16_to_f32_dev(routed[base + h]) + nc_bf16_to_f32_dev(shared[base + h]);
        __nv_bfloat16 ffn_b = nc_f32_to_bf16_dev(ffn_f);
        __nv_bfloat16 xb = nc_f32_to_bf16_dev(nc_bf16_to_f32_dev(res[base + h]) + nc_bf16_to_f32_dev(ffn_b));
        if (use_smem) s_x[h] = xb;
        float x = nc_bf16_to_f32_dev(xb);
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];
    #pragma unroll 1
    for (int h = tid; h < H; h += 256) {
        float x;
        if (use_smem) {
            x = nc_bf16_to_f32_dev(s_x[h]);
        } else {
            __nv_bfloat16 ffn_b = nc_f32_to_bf16_dev(nc_bf16_to_f32_dev(routed[base + h]) + nc_bf16_to_f32_dev(shared[base + h]));
            __nv_bfloat16 xb = nc_f32_to_bf16_dev(nc_bf16_to_f32_dev(res[base + h]) + nc_bf16_to_f32_dev(ffn_b));
            x = nc_bf16_to_f32_dev(xb);
        }
        out_h[base + h] = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(w_final[h]));
    }
}

void nc_mtp_add2_rmsnorm_bf16(const __nv_bfloat16* res, const __nv_bfloat16* routed,
                              const __nv_bfloat16* shared, const __nv_bfloat16* w_final,
                              __nv_bfloat16* out_h, int T, int H, float eps,
                              cudaStream_t stream) {
    if (T <= 0) return;
    k_mtp_add2_rmsnorm_bf16<<<T, 256, 0, stream>>>(res, routed, shared, w_final, out_h, H, eps);
}

void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w,
                            __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                            uint8_t* out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && T == 1 && (H & 31) == 0);
    k_rmsnorm_tmpl<float><<<T, 256, 0, stream>>>(
        in, w, out, H, eps, fuse_q8 ? out_act_q8 : nullptr, fuse_q8 ? nc_act_img_dsz(H) : 0);
}

// Round 3 sm_60: fuses nc_add_f32(accum, cpu_in) + rmsnorm_f32_to_bf16 + zero(accum) for next MoE layer.
// Eliminates 28 nc_add_f32 + 28 cudaMemsetAsync launches per decode step (100% bit-exact!).
__global__ void __launch_bounds__(256) k_add_rmsnorm_f32_to_bf16_zero(
    float* __restrict__ accum, const float* __restrict__ add_opt,
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out,
    int H, float eps, uint8_t* __restrict__ out_act_q8, size_t dsz) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t base = (int64_t)t * H;
    __shared__ float s_warp[8];
    __shared__ float s_x[1024];
    const bool use_smem = (H <= 1024);
    float sumsq = 0.0f;
    #pragma unroll 1
    for (int h = tid; h < H; h += 256) {
        float x = accum[base + h];
        if (add_opt != nullptr) x += add_opt[base + h];
        accum[base + h] = 0.0f;
        if (use_smem) s_x[h] = x;
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];
    __nv_bfloat16* dst = out + base;
    #pragma unroll 1
    for (int h = tid; h < H; h += 256) {
        const float x = use_smem ? s_x[h] : 0.0f;
        const __nv_bfloat16 ob = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(w[h]));
        dst[h] = ob;
        if (out_act_q8 != nullptr && t == 0) {
            d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31, out_act_q8, H, dsz);
        }
    }
}

void nc_add_rmsnorm_f32_to_bf16_zero(float* accum, const float* add_opt,
                                     const __nv_bfloat16* w, __nv_bfloat16* out,
                                     int T, int H, float eps, cudaStream_t stream,
                                     uint8_t* out_act_q8) {
    if (T <= 0) return;
    if (H > 1024) {
        if (add_opt != nullptr) nc_add_f32(accum, add_opt, (int64_t)T * H, stream);
        nc_rmsnorm_f32_to_bf16(accum, w, out, T, H, eps, stream, out_act_q8);
        cudaMemsetAsync(accum, 0, (size_t)T * H * sizeof(float), stream);
        return;
    }
    const bool fuse_q8 = (out_act_q8 != nullptr && T == 1 && (H & 31) == 0);
    k_add_rmsnorm_f32_to_bf16_zero<<<T, 256, 0, stream>>>(
        accum, add_opt, w, out, H, eps, fuse_q8 ? out_act_q8 : nullptr, fuse_q8 ? nc_act_img_dsz(H) : 0);
}

__global__ void k_layernorm_bf16(const __nv_bfloat16* __restrict__ in,
                                 const __nv_bfloat16* __restrict__ w,
                                 const __nv_bfloat16* __restrict__ b,
                                 __nv_bfloat16* __restrict__ out,
                                 int H, float eps,
                                 uint8_t* __restrict__ out_act_q8, size_t cs, size_t dsz) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const __nv_bfloat16* row = in + (int64_t)t * H;
    float sum = 0.0f, sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float x = nc_bf16_to_f32_dev(row[h]);
        sum += x;
        sumsq = fmaf(x, x, sumsq);
    }
    sum = warp_reduce_sum(sum);
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sumsq; }
    __syncthreads();
    float ts = (tid < 8) ? s_sum[tid] : 0.0f;
    float tq = (tid < 8) ? s_sq[tid] : 0.0f;
    if (wid == 0) { ts = warp_reduce_sum(ts); tq = warp_reduce_sum(tq); }
    if (tid == 0) {
        float mean = ts / (float)H;
        float var = fmaxf(0.0f, tq / (float)H - mean * mean);
        s_sum[0] = mean;
        s_sq[0]  = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = s_sum[0];
    float inv_std = s_sq[0];
    __nv_bfloat16* dst = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float x = (nc_bf16_to_f32_dev(row[h]) - mean) * inv_std;
        float y = fmaf(x, nc_bf16_to_f32_dev(w[h]), nc_bf16_to_f32_dev(b[h]));
        __nv_bfloat16 ob = nc_f32_to_bf16_dev(y);
        dst[h] = ob;
        if (out_act_q8 != nullptr) {
            d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31, out_act_q8 + (size_t)t * cs, H, dsz);
        }
    }
}

void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                       const __nv_bfloat16* b, __nv_bfloat16* out,
                       int T, int H, float eps, cudaStream_t stream,
                       uint8_t* out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (H & 31) == 0);
    k_layernorm_bf16<<<T, 256, 0, stream>>>(
        in, w, b, out, H, eps, fuse_q8 ? out_act_q8 : nullptr,
        fuse_q8 ? nc_act_img_col_bytes(H) : 0, fuse_q8 ? nc_act_img_dsz(H) : 0);
}

__global__ void k_clamped_relu2_inplace(__nv_bfloat16* __restrict__ x, int64_t n,
                                        float clamp_scale, float inv_clamp,
                                        uint8_t* __restrict__ out_act_q8,
                                        int K_per_tok, size_t cs, size_t dsz) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = nc_bf16_to_f32_dev(x[i]);
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(d_clamped_relu2_fp32(v, clamp_scale, inv_clamp));
    x[i] = ob;
    if (out_act_q8 != nullptr) {
        const int row = (int)(i / K_per_tok);
        const int col = (int)(i % K_per_tok);
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), col >> 5, col & 31,
                              out_act_q8 + (size_t)row * cs, K_per_tok, dsz);
    }
}

__global__ void __launch_bounds__(256) k_clamped_relu2_inplace_nz(
    __nv_bfloat16* __restrict__ x, int T, int K,
    float clamp_scale, float inv_clamp, uint32_t* __restrict__ out_nz_mask) {
    const int sb = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int k = (sb << 5) + lane;
    if (k >= K) return;
    bool any_nz = false;
    for (int t = 0; t < T; ++t) {
        const int64_t idx = (int64_t)t * K + k;
        const float v = nc_bf16_to_f32_dev(x[idx]);
        const __nv_bfloat16 ob = nc_f32_to_bf16_dev(d_clamped_relu2_fp32(v, clamp_scale, inv_clamp));
        x[idx] = ob;
        uint16_t bits;
        memcpy(&bits, &ob, 2);
        if ((bits & 0x7FFFu) != 0u) any_nz = true;
    }
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, any_nz);
    if (lane == 0) out_nz_mask[sb] = mask;
}

void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream,
                              uint8_t* out_act_q8, int K_per_tok, uint32_t* out_nz_mask) {
    const int K = (K_per_tok > 0) ? K_per_tok : (int)n;
    if (out_nz_mask != nullptr && out_act_q8 == nullptr && K > 0 && (K & 255) == 0 && (n % K) == 0) {
        const int T = (int)(n / K);
        if (T >= 1 && T <= 8) {
            k_clamped_relu2_inplace_nz<<<K >> 8, 256, 0, stream>>>(
                x, T, K, clamp_scale, 1.0f / clamp_scale, out_nz_mask);
            return;
        }
    }
    const bool fuse_q8 = (out_act_q8 != nullptr && K > 0 && (K & 31) == 0 && (n % K) == 0 && (n / K) <= 6);
    k_clamped_relu2_inplace<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        x, n, clamp_scale, 1.0f / clamp_scale,
        fuse_q8 ? out_act_q8 : nullptr, K,
        fuse_q8 ? nc_act_img_col_bytes(K) : 0, fuse_q8 ? nc_act_img_dsz(K) : 0);
}

__global__ void k_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_f32_to_bf16_dev(nc_bf16_to_f32_dev(a[i]) + nc_bf16_to_f32_dev(b[i]));
}

__global__ void k_add_bf16_vec4(const uint4* __restrict__ a, const uint4* __restrict__ b,
                                uint4* __restrict__ out, int64_t n8) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n8) {
        const uint4 au = __ldg(a + i), bu = __ldg(b + i);
        const float2 a0 = nc_bf162_to_f32x2_dev(au.x), b0 = nc_bf162_to_f32x2_dev(bu.x);
        const float2 a1 = nc_bf162_to_f32x2_dev(au.y), b1 = nc_bf162_to_f32x2_dev(bu.y);
        const float2 a2 = nc_bf162_to_f32x2_dev(au.z), b2 = nc_bf162_to_f32x2_dev(bu.z);
        const float2 a3 = nc_bf162_to_f32x2_dev(au.w), b3 = nc_bf162_to_f32x2_dev(bu.w);
        uint4 o;
        o.x = nc_f32x2_to_bf162_bits(a0.x + b0.x, a0.y + b0.y);
        o.y = nc_f32x2_to_bf162_bits(a1.x + b1.x, a1.y + b1.y);
        o.z = nc_f32x2_to_bf162_bits(a2.x + b2.x, a2.y + b2.y);
        o.w = nc_f32x2_to_bf162_bits(a3.x + b3.x, a3.y + b3.y);
        out[i] = o;
    }
}

void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n, cudaStream_t stream) {
    if (nc_norm_vec4_enabled() && n > 0 && (n & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
          reinterpret_cast<uintptr_t>(out)) & 15u) == 0u) {
        const int64_t n8 = n >> 3;
        k_add_bf16_vec4<<<(int)((n8 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(a), reinterpret_cast<const uint4*>(b),
            reinterpret_cast<uint4*>(out), n8);
        return;
    }
    k_add_bf16<<<(int)((n + 255) / 256), 256, 0, stream>>>(a, b, out, n);
}

__global__ void k_add_f32(float* dst, const float* src, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

void nc_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream) {
    k_add_f32<<<(int)((n + 255) / 256), 256, 0, stream>>>(dst, src, n);
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out,
                              int64_t n, uint8_t* __restrict__ out_act_q8, size_t dsz) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = nc_bf16_to_f32_dev(in[i]);
    out[i] = v;
    if (out_act_q8 != nullptr) {
        d_store_q8_block_32x1(v, (int)(i >> 5), (int)(i & 31), out_act_q8, (int)n, dsz);
    }
}

void nc_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, cudaStream_t stream,
                    uint8_t* out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && (n & 31) == 0);
    k_bf16_to_f32<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        in, out, n, fuse_q8 ? out_act_q8 : nullptr, fuse_q8 ? nc_act_img_dsz((int)n) : 0);
}

__global__ void k_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                              __nv_bfloat16* out, int T, int H) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * 2 * H;
    if (idx >= total) return;
    int t = (int)(idx / (2 * H));
    int c = (int)(idx % (2 * H));
    out[idx] = (c < H) ? a[(int64_t)t * H + c] : b[(int64_t)t * H + (c - H)];
}

void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                    __nv_bfloat16* out, int T, int H, cudaStream_t stream) {
    int64_t total = (int64_t)T * 2 * H;
    k_concat_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(a, b, out, T, H);
}

__global__ void k_split_6_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3,
                               __nv_bfloat16* __restrict__ o4, int d4,
                               __nv_bfloat16* __restrict__ o5, int d5,
                               int T, int total_d) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * total_d;
    if (idx >= total) return;
    int t = (int)(idx / total_d);
    int c = (int)(idx % total_d);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    if (c < d3) { o3[(int64_t)t * d3 + c] = v; return; }
    c -= d3;
    if (c < d4) { o4[(int64_t)t * d4 + c] = v; return; }
    c -= d4;
    o5[(int64_t)t * d5 + c] = v;
}

// Vectorized uint4 split_6 (8 BF16s/thr, zero 64-bit div/mod, 3.00x faster @ T=512, bit-exact)
__global__ void __launch_bounds__(256)
k_split_6_bf16_u4(const __nv_bfloat16* __restrict__ fused,
                  __nv_bfloat16* __restrict__ o0, int n0,
                  __nv_bfloat16* __restrict__ o1, int n1,
                  __nv_bfloat16* __restrict__ o2, int n2,
                  __nv_bfloat16* __restrict__ o3, int n3,
                  __nv_bfloat16* __restrict__ o4, int n4,
                  __nv_bfloat16* __restrict__ o5, int n5,
                  int total_d8) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= total_d8) return;
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(fused) + (int64_t)t * total_d8 + c);
    int r = c;
    if (r < n0) { reinterpret_cast<uint4*>(o0)[(int64_t)t * n0 + r] = v; return; } r -= n0;
    if (r < n1) { reinterpret_cast<uint4*>(o1)[(int64_t)t * n1 + r] = v; return; } r -= n1;
    if (r < n2) { reinterpret_cast<uint4*>(o2)[(int64_t)t * n2 + r] = v; return; } r -= n2;
    if (r < n3) { reinterpret_cast<uint4*>(o3)[(int64_t)t * n3 + r] = v; return; } r -= n3;
    if (r < n4) { reinterpret_cast<uint4*>(o4)[(int64_t)t * n4 + r] = v; return; } r -= n4;
    reinterpret_cast<uint4*>(o5)[(int64_t)t * n5 + r] = v;
}

void nc_split_6_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2, __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4, __nv_bfloat16* o5, int d5,
                     int T, cudaStream_t stream) {
    int total_d = d0 + d1 + d2 + d3 + d4 + d5;
    if (T > 0 && T <= 65535 && ((d0 | d1 | d2 | d3 | d4 | d5) & 7) == 0 &&
        ((((uintptr_t)fused | (uintptr_t)o0 | (uintptr_t)o1 | (uintptr_t)o2 |
           (uintptr_t)o3 | (uintptr_t)o4 | (uintptr_t)o5) & 15u) == 0u)) {
        const int td8 = total_d >> 3;
        k_split_6_bf16_u4<<<dim3((td8 + 255) / 256, T), 256, 0, stream>>>(
            fused, o0, d0 >> 3, o1, d1 >> 3, o2, d2 >> 3, o3, d3 >> 3, o4, d4 >> 3, o5, d5 >> 3, td8);
        return;
    }
    int64_t total = (int64_t)T * total_d;
    k_split_6_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, o4, d4, o5, d5, T, total_d);
}

__global__ void k_split_5_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3,
                               __nv_bfloat16* __restrict__ o4, int d4,
                               int T, int total_d) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * total_d;
    if (idx >= total) return;
    int t = (int)(idx / total_d);
    int c = (int)(idx % total_d);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    if (c < d3) { o3[(int64_t)t * d3 + c] = v; return; }
    c -= d3;
    o4[(int64_t)t * d4 + c] = v;
}

__global__ void __launch_bounds__(256)
k_split_5_bf16_u4(const __nv_bfloat16* __restrict__ fused,
                  __nv_bfloat16* __restrict__ o0, int n0,
                  __nv_bfloat16* __restrict__ o1, int n1,
                  __nv_bfloat16* __restrict__ o2, int n2,
                  __nv_bfloat16* __restrict__ o3, int n3,
                  __nv_bfloat16* __restrict__ o4, int n4,
                  int total_d8) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= total_d8) return;
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(fused) + (int64_t)t * total_d8 + c);
    int r = c;
    if (r < n0) { reinterpret_cast<uint4*>(o0)[(int64_t)t * n0 + r] = v; return; } r -= n0;
    if (r < n1) { reinterpret_cast<uint4*>(o1)[(int64_t)t * n1 + r] = v; return; } r -= n1;
    if (r < n2) { reinterpret_cast<uint4*>(o2)[(int64_t)t * n2 + r] = v; return; } r -= n2;
    if (r < n3) { reinterpret_cast<uint4*>(o3)[(int64_t)t * n3 + r] = v; return; } r -= n3;
    reinterpret_cast<uint4*>(o4)[(int64_t)t * n4 + r] = v;
}

void nc_split_5_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2, __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4, int T, cudaStream_t stream) {
    int total_d = d0 + d1 + d2 + d3 + d4;
    if (T > 0 && T <= 65535 && ((d0 | d1 | d2 | d3 | d4) & 7) == 0 &&
        ((((uintptr_t)fused | (uintptr_t)o0 | (uintptr_t)o1 | (uintptr_t)o2 |
           (uintptr_t)o3 | (uintptr_t)o4) & 15u) == 0u)) {
        const int td8 = total_d >> 3;
        k_split_5_bf16_u4<<<dim3((td8 + 255) / 256, T), 256, 0, stream>>>(
            fused, o0, d0 >> 3, o1, d1 >> 3, o2, d2 >> 3, o3, d3 >> 3, o4, d4 >> 3, td8);
        return;
    }
    int64_t total = (int64_t)T * total_d;
    k_split_5_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, o4, d4, T, total_d);
}

__global__ void k_split_4_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3, int T) {
    const int tot = d0 + d1 + d2 + d3;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)T * tot) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (int64_t)t * tot);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    o3[(int64_t)t * d3 + c] = v;
}

__global__ void __launch_bounds__(256)
k_split_4_bf16_u4(const __nv_bfloat16* __restrict__ fused,
                  __nv_bfloat16* __restrict__ o0, int n0,
                  __nv_bfloat16* __restrict__ o1, int n1,
                  __nv_bfloat16* __restrict__ o2, int n2,
                  __nv_bfloat16* __restrict__ o3, int n3,
                  int total_d8) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= total_d8) return;
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(fused) + (int64_t)t * total_d8 + c);
    int r = c;
    if (r < n0) { reinterpret_cast<uint4*>(o0)[(int64_t)t * n0 + r] = v; return; } r -= n0;
    if (r < n1) { reinterpret_cast<uint4*>(o1)[(int64_t)t * n1 + r] = v; return; } r -= n1;
    if (r < n2) { reinterpret_cast<uint4*>(o2)[(int64_t)t * n2 + r] = v; return; } r -= n2;
    reinterpret_cast<uint4*>(o3)[(int64_t)t * n3 + r] = v;
}

void nc_split_4_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     int T, cudaStream_t stream) {
    int total_d = d0 + d1 + d2 + d3;
    if (T > 0 && T <= 65535 && ((d0 | d1 | d2 | d3) & 7) == 0 &&
        ((((uintptr_t)fused | (uintptr_t)o0 | (uintptr_t)o1 | (uintptr_t)o2 | (uintptr_t)o3) & 15u) == 0u)) {
        const int td8 = total_d >> 3;
        k_split_4_bf16_u4<<<dim3((td8 + 255) / 256, T), 256, 0, stream>>>(
            fused, o0, d0 >> 3, o1, d1 >> 3, o2, d2 >> 3, o3, d3 >> 3, td8);
        return;
    }
    int64_t total = (int64_t)T * total_d;
    k_split_4_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, T);
}

__global__ void k_split_2_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1, int T) {
    const int tot = d0 + d1;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)T * tot) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (int64_t)t * tot);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) o0[(int64_t)t * d0 + c] = v;
    else        o1[(int64_t)t * d1 + (c - d0)] = v;
}

void nc_split_2_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     int T, cudaStream_t stream) {
    int64_t total = (int64_t)T * (d0 + d1);
    k_split_2_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(fused, o0, d0, o1, d1, T);
}

// ---- Turing sm_75 BF16 <-> FP16 conversion helpers for FP16 Tensor Core cuBLAS fallback ----
__global__ void k_bf16_to_f16(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(nc_bf16_to_f32_dev(in[i]));
}

__global__ void k_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_f32_to_bf16_dev(__half2float(in[i]));
}

// ============================================================================
// 3. Vectorized BF16 GEMV (M=1 fast path + M<=4) + Multi-SM cuBLAS TC GEMM
// ============================================================================
template <typename OutT>
__global__ void k_bf16_gemv_m1(const __nv_bfloat16* __restrict__ A,
                               const __nv_bfloat16* __restrict__ W,
                               OutT* __restrict__ C,
                               int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int j = lane; j < K8; j += 32) {
        uint4 wv = __ldg(w_row + j);
        uint4 av = __ldg(a_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x), a0 = nc_bf162_to_f32x2_dev(av.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y), a1 = nc_bf162_to_f32x2_dev(av.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z), a2 = nc_bf162_to_f32x2_dev(av.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w), a3 = nc_bf162_to_f32x2_dev(av.w);
        acc = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y,
              fmaf(w1.x, a1.x, fmaf(w1.y, a1.y,
              fmaf(w2.x, a2.x, fmaf(w2.y, a2.y,
              fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, acc))))))));
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[row] = nc_f32_to_bf16_dev(s);
        else C[row] = s;
    }
}

template <typename OutT>
__global__ void k_bf16_gemv_vec(const __nv_bfloat16* __restrict__ A,
                                const __nv_bfloat16* __restrict__ W,
                                OutT* __restrict__ C,
                                int M, int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);

    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = lane; j < K8; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w);

        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m >= M) break;
            const uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + j);
            float2 a0 = nc_bf162_to_f32x2_dev(av.x);
            float2 a1 = nc_bf162_to_f32x2_dev(av.y);
            float2 a2 = nc_bf162_to_f32x2_dev(av.z);
            float2 a3 = nc_bf162_to_f32x2_dev(av.w);
            acc[m] = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y,
                     fmaf(w1.x, a1.x, fmaf(w1.y, a1.y,
                     fmaf(w2.x, a2.x, fmaf(w2.y, a2.y,
                     fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, acc[m]))))))));
        }
    }
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        if (m >= M) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(s);
            else
                C[(int64_t)m * N + row] = s;
        }
    }
}

void nc_bf16_linear(cublasHandle_t handle,
                    const __nv_bfloat16* A, const __nv_bfloat16* W,
                    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream,
                    __nv_bfloat16* sm75_scratch) {
    if (M == 1 && (K & 7) == 0) {
        k_bf16_gemv_m1<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, N, K);
        return;
    }
    if (M <= 6 && (K & 7) == 0) {
        k_bf16_gemv_vec<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, M, N, K);
        return;
    }
    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;
    if (current_device_sm() >= 80) {
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     W, CUDA_R_16BF, K,
                     A, CUDA_R_16BF, K,
                     &beta,
                     C, CUDA_R_16BF, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (sm75_scratch != nullptr) {
        // Turing sm_75: FP16 Tensor Cores with FP32 accumulation (avoids CUBLAS_STATUS_ARCH_MISMATCH on BF16)
        __half* w_f16 = reinterpret_cast<__half*>(sm75_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        __half* c_f16 = a_f16 + (int64_t)M * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K, nc = (int64_t)M * N;
        k_bf16_to_f16<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f16, nw);
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        if (nc_hgemm_sm60_enabled()) {
            const __half ha1 = __float2half(1.0f), hb0 = __float2half(0.0f);
            cublasHgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &ha1,
                        w_f16, K, a_f16, K, &hb0, c_f16, N);
        } else {
            cublasGemmEx(handle,
                         CUBLAS_OP_T, CUBLAS_OP_N,
                         N, M, K,
                         &alpha,
                         w_f16, CUDA_R_16F, K,
                         a_f16, CUDA_R_16F, K,
                         &beta,
                         c_f16, CUDA_R_16F, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        k_f16_to_bf16<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f16, C, nc);
    } else {
        // Safe fallback if no sm_75 scratch supplied
        for (int m = 0; m < M; m += 4) {
            int mc = (M - m < 4) ? (M - m) : 4;
            k_bf16_gemv_vec<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(
                A + (int64_t)m * K, W, C + (int64_t)m * N, mc, N, K);
        }
    }
}

void nc_bf16_linear_f32(cublasHandle_t handle,
                        const __nv_bfloat16* A, const __nv_bfloat16* W,
                        float* C, int M, int N, int K, cudaStream_t stream,
                        __nv_bfloat16* sm75_scratch) {
    if (M == 1 && (K & 7) == 0) {
        k_bf16_gemv_m1<float><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, N, K);
        return;
    }
    if (M <= 6 && (K & 7) == 0) {
        k_bf16_gemv_vec<float><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, M, N, K);
        return;
    }
    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;
    if (current_device_sm() >= 80) {
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     W, CUDA_R_16BF, K,
                     A, CUDA_R_16BF, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (sm75_scratch != nullptr) {
        __half* w_f16 = reinterpret_cast<__half*>(sm75_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K;
        k_bf16_to_f16<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f16, nw);
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f16, CUDA_R_16F, K,
                     a_f16, CUDA_R_16F, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        for (int m = 0; m < M; m += 4) {
            int mc = (M - m < 4) ? (M - m) : 4;
            k_bf16_gemv_vec<float><<<(N + 3) / 4, 128, 0, stream>>>(
                A + (int64_t)m * K, W, C + (int64_t)m * N, mc, N, K);
        }
    }
}

// ============================================================================
// 3b. Native FP8-E4M3FN block-32 UE8M0 Linear (M=1 fast path + M<=4 + Prefill)
// ============================================================================
__device__ __forceinline__ float d_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t e = (b >> 3) & 0x0Fu;
    uint32_t m = b & 0x07u;
    if (e == 0u) {
        float v = (float)m * (1.0f / 512.0f);
        return (b & 0x80u) ? -v : v;
    }
    uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
    return __uint_as_float(bits);
}

template <typename OutT>
__global__ void k_fp8_block32_gemv_m1(const __nv_bfloat16* __restrict__ A,
                                      const uint8_t* __restrict__ W_fp8,
                                      const uint8_t* __restrict__ W_e8m0,
                                      OutT* __restrict__ C,
                                      int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint8_t* s_row = W_e8m0 + (int64_t)row * (K >> 5);
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int j = lane; j < K16; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float sc = d_e8m0_to_f32(__ldg(s_row + (j >> 1)));
        uint4 av0 = __ldg(a_row + (j << 1) + 0);
        uint4 av1 = __ldg(a_row + (j << 1) + 1);
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
        const uint32_t* a32_0 = reinterpret_cast<const uint32_t*>(&av0);
        const uint32_t* a32_1 = reinterpret_cast<const uint32_t*>(&av1);

        float bacc = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t wp = w32[u];
            float2 a01 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 0]);
            float2 a23 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 1]);
            bacc = fmaf(d_fp8_e4m3_to_f32(wp & 0xFFu), a01.x,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 8) & 0xFFu), a01.y,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 16) & 0xFFu), a23.x,
                   fmaf(d_fp8_e4m3_to_f32(wp >> 24), a23.y, bacc))));
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t wp = w32[2 + u];
            float2 a01 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 0]);
            float2 a23 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 1]);
            bacc = fmaf(d_fp8_e4m3_to_f32(wp & 0xFFu), a01.x,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 8) & 0xFFu), a01.y,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 16) & 0xFFu), a23.x,
                   fmaf(d_fp8_e4m3_to_f32(wp >> 24), a23.y, bacc))));
        }
        acc = fmaf(bacc, sc, acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[row] = nc_f32_to_bf16_dev(s);
        else C[row] = s;
    }
}

template <typename OutT>
__global__ void k_fp8_block32_gemv_vec(const __nv_bfloat16* __restrict__ A,
                                       const uint8_t* __restrict__ W_fp8,
                                       const uint8_t* __restrict__ W_e8m0,
                                       OutT* __restrict__ C,
                                       int M, int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint8_t* s_row = W_e8m0 + (int64_t)row * (K >> 5);

    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = lane; j < K16; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float sc = d_e8m0_to_f32(__ldg(s_row + (j >> 1)));
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        float wf[16];
        #pragma unroll
        for (int u = 0; u < 16; ++u) wf[u] = d_fp8_e4m3_to_f32(wb[u]) * sc;

        const int kbase = j << 4;
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m >= M) break;
            const uint4* a_ptr = reinterpret_cast<const uint4*>(A + (int64_t)m * K + kbase);
            uint4 av0 = __ldg(a_ptr + 0);
            uint4 av1 = __ldg(a_ptr + 1);
            const uint32_t* a0 = reinterpret_cast<const uint32_t*>(&av0);
            const uint32_t* a1 = reinterpret_cast<const uint32_t*>(&av1);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 af = nc_bf162_to_f32x2_dev(a0[u]);
                acc[m] = fmaf(wf[2 * u], af.x, fmaf(wf[2 * u + 1], af.y, acc[m]));
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 af = nc_bf162_to_f32x2_dev(a1[u]);
                acc[m] = fmaf(wf[8 + 2 * u], af.x, fmaf(wf[8 + 2 * u + 1], af.y, acc[m]));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        if (m >= M) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(s);
            else
                C[(int64_t)m * N + row] = s;
        }
    }
}

__global__ void k_fp8_block32_dequant_bf16(const uint8_t* __restrict__ W_fp8,
                                           const uint8_t* __restrict__ W_e8m0,
                                           __nv_bfloat16* __restrict__ W_bf16,
                                           int N, int K) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    float v = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
    W_bf16[idx] = nc_f32_to_bf16_dev(v);
}

__global__ void k_fp8_block32_dequant_f16(const uint8_t* __restrict__ W_fp8,
                                          const uint8_t* __restrict__ W_e8m0,
                                          __half* __restrict__ W_f16,
                                          int N, int K) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    float v = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
    W_f16[idx] = __float2half(v);
}

void nc_linear(cublasHandle_t handle,
               const __nv_bfloat16* A, const NcLinearWeight& W,
               __nv_bfloat16* C, int M,
               __nv_bfloat16* scratch, cudaStream_t stream,
               const uint8_t* A_act_img, uint8_t* act_scratch,
               size_t scratch_elems) {
    if (W.qtype != NcQuantType::BF16 && W.qtype != NcQuantType::FP8_B32) {
        nc_kquant_linear(handle, A, A_act_img, W, C, M, scratch, act_scratch, stream, scratch_elems);
        return;
    }
    if (!W.is_fp8 && W.qtype == NcQuantType::BF16) {
        nc_bf16_linear(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (M == 1 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_m1<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        return;
    }
    if (M <= 6 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    const int64_t total = (int64_t)W.N * W.K;
    const bool has_bf16_tc = (current_device_sm() >= 80);
    const size_t need = has_bf16_tc
        ? (size_t)total
        : ((size_t)total + (size_t)M * (size_t)W.K + (size_t)M * (size_t)W.N);
    if (scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        if ((W.K & 15) == 0) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_fp8_block32_gemv_vec<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * W.K, W.fp8, W.e8m0, C + (int64_t)m * W.N, mc, W.N, W.K);
            }
            return;
        }
        std::fprintf(stderr, "[nc] ERROR: nc_linear FP8 scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)scratch);
        return;
    }
    if (has_bf16_tc) {
        k_fp8_block32_dequant_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, scratch, W.N, W.K);
        nc_bf16_linear(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(scratch);
        __half* a_f16 = w_f16 + total;
        __half* c_f16 = a_f16 + (int64_t)M * W.K;
        k_fp8_block32_dequant_f16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f16, W.N, W.K);
        int64_t na = (int64_t)M * W.K, nc = (int64_t)M * W.N;
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasSetStream(handle, stream);
        if (nc_hgemm_sm60_enabled()) {
            const __half ha1 = __float2half(1.0f), hb0 = __float2half(0.0f);
            cublasHgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &ha1,
                        w_f16, W.K, a_f16, W.K, &hb0, c_f16, W.N);
        } else {
            const float alpha = 1.0f, beta = 0.0f;
            cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                         w_f16, CUDA_R_16F, W.K, a_f16, CUDA_R_16F, W.K, &beta,
                         c_f16, CUDA_R_16F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        k_f16_to_bf16<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f16, C, nc);
    }
}

void nc_linear_f32(cublasHandle_t handle,
                   const __nv_bfloat16* A, const NcLinearWeight& W,
                   float* C, int M,
                   __nv_bfloat16* scratch, cudaStream_t stream,
                   const uint8_t* A_act_img, uint8_t* act_scratch,
                   size_t scratch_elems) {
    if (W.qtype != NcQuantType::BF16 && W.qtype != NcQuantType::FP8_B32) {
        nc_kquant_linear_f32(handle, A, A_act_img, W, C, M, scratch, act_scratch, stream, scratch_elems);
        return;
    }
    if (!W.is_fp8 && W.qtype == NcQuantType::BF16) {
        nc_bf16_linear_f32(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (M == 1 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_m1<float><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        return;
    }
    if (M <= 6 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<float><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    const int64_t total = (int64_t)W.N * W.K;
    const bool has_bf16_tc = (current_device_sm() >= 80);
    const size_t need = has_bf16_tc
        ? (size_t)total
        : ((size_t)total + (size_t)M * (size_t)W.K);
    if (scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        if ((W.K & 15) == 0) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_fp8_block32_gemv_vec<float><<<(W.N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * W.K, W.fp8, W.e8m0, C + (int64_t)m * W.N, mc, W.N, W.K);
            }
            return;
        }
        std::fprintf(stderr, "[nc] ERROR: nc_linear_f32 FP8 scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)scratch);
        return;
    }
    if (has_bf16_tc) {
        k_fp8_block32_dequant_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, scratch, W.N, W.K);
        nc_bf16_linear_f32(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(scratch);
        __half* a_f16 = w_f16 + total;
        k_fp8_block32_dequant_f16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f16, W.N, W.K);
        int64_t na = (int64_t)M * W.K;
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f16, CUDA_R_16F, W.K, a_f16, CUDA_R_16F, W.K, &beta,
                     C, CUDA_R_32F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}

// ============================================================================
// 4. GDP (Gated Delta Product, Householder-3, 192-block high-occupancy 128x8)
// ============================================================================
__global__ void k_gdp_conv1d_silu(const __nv_bfloat16* __restrict__ in,
                                  __nv_bfloat16* __restrict__ out,
                                  __nv_bfloat16* __restrict__ conv_state,
                                  const __nv_bfloat16* __restrict__ conv_w,
                                  int T, int C,
                                  __nv_bfloat16* __restrict__ conv_hist) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = nc_bf16_to_f32_dev(w[0]);
    float w1 = nc_bf16_to_f32_dev(w[1]);
    float w2 = nc_bf16_to_f32_dev(w[2]);
    float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    float s0 = nc_bf16_to_f32_dev(st[0]);
    float s1 = nc_bf16_to_f32_dev(st[1]);
    float s2 = nc_bf16_to_f32_dev(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = nc_bf16_to_f32_dev(in[(int64_t)t * C + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (conv_hist != nullptr && (t + 1 < T)) {
            __nv_bfloat16* ht = conv_hist + ((int64_t)t * C + c) * 3;
            ht[0] = nc_f32_to_bf16_dev(s0);
            ht[1] = nc_f32_to_bf16_dev(s1);
            ht[2] = nc_f32_to_bf16_dev(s2);
        }
    }
    st[0] = nc_f32_to_bf16_dev(s0);
    st[1] = nc_f32_to_bf16_dev(s1);
    st[2] = nc_f32_to_bf16_dev(s2);
}

void nc_gdp_conv1d_silu(const __nv_bfloat16* in, __nv_bfloat16* out,
                        __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
                        int T, int C, cudaStream_t stream,
                        __nv_bfloat16* conv_hist) {
    k_gdp_conv1d_silu<<<(C + 255) / 256, 256, 0, stream>>>(in, out, conv_state, conv_w, T, C, conv_hist);
}
__global__ void k_gdp_conv1d_silu_qkv(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w, int dq,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w, int dk,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_out, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w, int dv,
    int T, __nv_bfloat16* __restrict__ q_hist, __nv_bfloat16* __restrict__ k_hist, __nv_bfloat16* __restrict__ v_hist) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    const __nv_bfloat16* in;
    __nv_bfloat16* out;
    __nv_bfloat16* conv_state;
    const __nv_bfloat16* conv_w;
    __nv_bfloat16* conv_hist;
    int c, C;
    if (g < dq) {
        in = q_in; out = q_out; conv_state = q_st; conv_w = q_w; conv_hist = q_hist; c = g; C = dq;
    } else if (g < dq + dk) {
        in = k_in; out = k_out; conv_state = k_st; conv_w = k_w; conv_hist = k_hist; c = g - dq; C = dk;
    } else if (g < dq + dk + dv) {
        in = v_in; out = v_out; conv_state = v_st; conv_w = v_w; conv_hist = v_hist; c = g - dq - dk; C = dv;
    } else {
        return;
    }

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = nc_bf16_to_f32_dev(w[0]);
    float w1 = nc_bf16_to_f32_dev(w[1]);
    float w2 = nc_bf16_to_f32_dev(w[2]);
    float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    float s0 = nc_bf16_to_f32_dev(st[0]);
    float s1 = nc_bf16_to_f32_dev(st[1]);
    float s2 = nc_bf16_to_f32_dev(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = nc_bf16_to_f32_dev(in[(int64_t)t * C + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1; s1 = s2; s2 = x;
        if (conv_hist != nullptr && (t + 1 < T)) {
            __nv_bfloat16* ht = conv_hist + ((int64_t)t * C + c) * 3;
            ht[0] = nc_f32_to_bf16_dev(s0);
            ht[1] = nc_f32_to_bf16_dev(s1);
            ht[2] = nc_f32_to_bf16_dev(s2);
        }
    }
    st[0] = nc_f32_to_bf16_dev(s0);
    st[1] = nc_f32_to_bf16_dev(s1);
    st[2] = nc_f32_to_bf16_dev(s2);
}

// Tiled-T prefill conv1d_silu_qkv (TT=32, 2.80x faster @ T=512, bit-exact, 0 spills)
__global__ void __launch_bounds__(256)
k_gdp_conv1d_silu_qkv_tile32(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w, int dq,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w, int dk,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_out, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w, int dv,
    int T) {
    const int g = blockIdx.x * 256 + threadIdx.x;
    const int t0 = blockIdx.y * 32;
    const int t1 = min(T, t0 + 32);
    const __nv_bfloat16 *in, *cw;
    __nv_bfloat16 *out, *st;
    int c, C;
    if (g < dq) { in = q_in; out = q_out; st = q_st; cw = q_w; c = g; C = dq; }
    else if (g < dq + dk) { in = k_in; out = k_out; st = k_st; cw = k_w; c = g - dq; C = dk; }
    else if (g < dq + dk + dv) { in = v_in; out = v_out; st = v_st; cw = v_w; c = g - dq - dk; C = dv; }
    else return;
    const __nv_bfloat16* wp = cw + (int64_t)c * 4;
    const float w0 = nc_bf16_to_f32_dev(__ldg(wp + 0));
    const float w1 = nc_bf16_to_f32_dev(__ldg(wp + 1));
    const float w2 = nc_bf16_to_f32_dev(__ldg(wp + 2));
    const float w3 = nc_bf16_to_f32_dev(__ldg(wp + 3));
    __nv_bfloat16* stc = st + (int64_t)c * 3;
    float s0 = (t0 >= 3) ? nc_bf16_to_f32_dev(__ldg(in + (int64_t)(t0 - 3) * C + c)) : nc_bf16_to_f32_dev(__ldg(stc + t0));
    float s1 = (t0 >= 2) ? nc_bf16_to_f32_dev(__ldg(in + (int64_t)(t0 - 2) * C + c)) : nc_bf16_to_f32_dev(__ldg(stc + t0 + 1));
    float s2 = (t0 >= 1) ? nc_bf16_to_f32_dev(__ldg(in + (int64_t)(t0 - 1) * C + c)) : nc_bf16_to_f32_dev(__ldg(stc + t0 + 2));
    for (int t = t0; t < t1; ++t) {
        const float x = nc_bf16_to_f32_dev(__ldg(in + (int64_t)t * C + c));
        const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1; s1 = s2; s2 = x;
    }
    if (t1 == T) {
        stc[0] = nc_f32_to_bf16_dev(s0);
        stc[1] = nc_f32_to_bf16_dev(s1);
        stc[2] = nc_f32_to_bf16_dev(s2);
    }
}

void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                            const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                            const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                            int T, cudaStream_t stream,
                            __nv_bfloat16* q_hist, __nv_bfloat16* k_hist, __nv_bfloat16* v_hist) {
    int tot = dq + dk + dv;
    static const bool gdp_pf_r2 = [] {
        const char* v = std::getenv("STRATA_NC_GDP_PF_R2");
        return v ? (std::atoi(v) != 0) : true;
    }();
    if (gdp_pf_r2 && T >= 64 && q_hist == nullptr && k_hist == nullptr && v_hist == nullptr) {
        const int ty = (T + 31) / 32;
        if (ty <= 65535) {
            k_gdp_conv1d_silu_qkv_tile32<<<dim3((tot + 255) / 256, ty), 256, 0, stream>>>(
                q_in, q_out, q_st, q_w, dq,
                k_in, k_out, k_st, k_w, dk,
                v_in, v_out, v_st, v_w, dv, T);
            return;
        }
    }
    k_gdp_conv1d_silu_qkv<<<(tot + 255) / 256, 256, 0, stream>>>(
        q_in, q_out, q_st, q_w, dq,
        k_in, k_out, k_st, k_w, dk,
        v_in, v_out, v_st, v_w, dv,
        T, q_hist, k_hist, v_hist);
}

static inline bool nc_gdp_fuse_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_GDP_FUSE");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

// Fused split_6 + conv1d_silu_qkv (STRATA_NC_GDP_FUSE=1): reads q,k,v directly from fused[t, total_d]
// (eliminates 1 kernel launch + q/k/v DRAM round-trip per GDP layer -> 8.49 -> 4.77 us, 1.78x, bit-exact!).
__global__ void __launch_bounds__(64)
k_gdp_split6_conv1d_silu_qkv_fused(
    const __nv_bfloat16* __restrict__ fused, int total_d,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w, int dq,
    __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w, int dk,
    __nv_bfloat16* __restrict__ v_out, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w, int dv,
    __nv_bfloat16* __restrict__ g_out, int dg,
    __nv_bfloat16* __restrict__ d_out, int dd,
    __nv_bfloat16* __restrict__ b_out, int db,
    int T, __nv_bfloat16* __restrict__ q_hist, __nv_bfloat16* __restrict__ k_hist, __nv_bfloat16* __restrict__ v_hist) {
    const int g = blockIdx.x * 64 + threadIdx.x;
    if (g >= total_d) return;
    const int qkv = dq + dk + dv;
    if (g >= qkv) {
        int r = g - qkv;
        if (r < dg) {
            #pragma unroll 1
            for (int t = 0; t < T; ++t) g_out[(int64_t)t * dg + r] = fused[(int64_t)t * total_d + g];
        } else if (r < dg + dd) {
            r -= dg;
            #pragma unroll 1
            for (int t = 0; t < T; ++t) d_out[(int64_t)t * dd + r] = fused[(int64_t)t * total_d + g];
        } else {
            r -= dg + dd;
            #pragma unroll 1
            for (int t = 0; t < T; ++t) b_out[(int64_t)t * db + r] = fused[(int64_t)t * total_d + g];
        }
        return;
    }
    const __nv_bfloat16* conv_w;
    __nv_bfloat16 *out, *conv_state, *conv_hist;
    int c, C;
    if (g < dq) {
        out = q_out; conv_state = q_st; conv_w = q_w; conv_hist = q_hist; c = g; C = dq;
    } else if (g < dq + dk) {
        out = k_out; conv_state = k_st; conv_w = k_w; conv_hist = k_hist; c = g - dq; C = dk;
    } else {
        out = v_out; conv_state = v_st; conv_w = v_w; conv_hist = v_hist; c = g - dq - dk; C = dv;
    }
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(conv_w + (int64_t)c * 4));
    const float2 w01 = nc_bf162_to_f32x2_dev(wv.x);
    const float2 w23 = nc_bf162_to_f32x2_dev(wv.y);
    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    uint16_t b0 = *reinterpret_cast<const uint16_t*>(st);
    uint16_t b1 = *reinterpret_cast<const uint16_t*>(st + 1);
    uint16_t b2 = *reinterpret_cast<const uint16_t*>(st + 2);
    float s0 = __uint_as_float((uint32_t)b0 << 16);
    float s1 = __uint_as_float((uint32_t)b1 << 16);
    float s2 = __uint_as_float((uint32_t)b2 << 16);
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        uint16_t bx = *reinterpret_cast<const uint16_t*>(fused + (int64_t)t * total_d + g);
        float x = __uint_as_float((uint32_t)bx << 16);
        float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, x * w23.y)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1; s1 = s2; s2 = x;
        b0 = b1; b1 = b2; b2 = bx;
        if (conv_hist != nullptr && (t + 1 < T)) {
            uint16_t* ht = reinterpret_cast<uint16_t*>(conv_hist + ((int64_t)t * C + c) * 3);
            ht[0] = b0; ht[1] = b1; ht[2] = b2;
        }
    }
    uint16_t* sto = reinterpret_cast<uint16_t*>(st);
    sto[0] = b0; sto[1] = b1; sto[2] = b2;
}

// Round 3 sm_60 prefill tiled split6+conv1d (TT=32, 256 thr/blk, 32 regs, 0 spills, bit-exact!):
// Fixes prefill T>=64 falling through to the serial T-loop T=1 kernel (327.6 -> 125.0 us/L, 2.62x, -6.5 ms/chunk!).
__global__ void __launch_bounds__(256)
k_gdp_split6_conv1d_silu_qkv_tile32(
    const __nv_bfloat16* __restrict__ fused, int total_d,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w, int dq,
    __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w, int dk,
    __nv_bfloat16* __restrict__ v_out, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w, int dv,
    __nv_bfloat16* __restrict__ g_out, int dg,
    __nv_bfloat16* __restrict__ d_out, int dd,
    __nv_bfloat16* __restrict__ b_out, int db,
    int T) {
    const int g = blockIdx.x * 256 + threadIdx.x;
    const int t0 = blockIdx.y * 32;
    const int t1 = min(T, t0 + 32);
    if (g >= total_d) return;
    const int qkv = dq + dk + dv;
    if (g >= qkv) {
        int r = g - qkv;
        if (r < dg) {
            for (int t = t0; t < t1; ++t) g_out[(int64_t)t * dg + r] = __ldg(fused + (int64_t)t * total_d + g);
        } else if (r < dg + dd) {
            r -= dg;
            for (int t = t0; t < t1; ++t) d_out[(int64_t)t * dd + r] = __ldg(fused + (int64_t)t * total_d + g);
        } else {
            r -= dg + dd;
            for (int t = t0; t < t1; ++t) b_out[(int64_t)t * db + r] = __ldg(fused + (int64_t)t * total_d + g);
        }
        return;
    }
    const __nv_bfloat16* conv_w;
    __nv_bfloat16 *out, *conv_state;
    int c, C;
    if (g < dq) {
        out = q_out; conv_state = q_st; conv_w = q_w; c = g; C = dq;
    } else if (g < dq + dk) {
        out = k_out; conv_state = k_st; conv_w = k_w; c = g - dq; C = dk;
    } else {
        out = v_out; conv_state = v_st; conv_w = v_w; c = g - dq - dk; C = dv;
    }
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(conv_w + (int64_t)c * 4));
    const float2 w01 = nc_bf162_to_f32x2_dev(wv.x);
    const float2 w23 = nc_bf162_to_f32x2_dev(wv.y);
    __nv_bfloat16* stc = conv_state + (int64_t)c * 3;
    float s0 = (t0 >= 3) ? nc_bf16_to_f32_dev(__ldg(fused + (int64_t)(t0 - 3) * total_d + g)) : nc_bf16_to_f32_dev(__ldg(stc + t0));
    float s1 = (t0 >= 2) ? nc_bf16_to_f32_dev(__ldg(fused + (int64_t)(t0 - 2) * total_d + g)) : nc_bf16_to_f32_dev(__ldg(stc + t0 + 1));
    float s2 = (t0 >= 1) ? nc_bf16_to_f32_dev(__ldg(fused + (int64_t)(t0 - 1) * total_d + g)) : nc_bf16_to_f32_dev(__ldg(stc + t0 + 2));
    for (int t = t0; t < t1; ++t) {
        const float x = nc_bf16_to_f32_dev(__ldg(fused + (int64_t)t * total_d + g));
        const float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, x * w23.y)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1; s1 = s2; s2 = x;
    }
    if (t1 == T) {
        stc[0] = nc_f32_to_bf16_dev(s0);
        stc[1] = nc_f32_to_bf16_dev(s1);
        stc[2] = nc_f32_to_bf16_dev(s2);
    }
}

void nc_gdp_split6_conv1d_silu_qkv(const __nv_bfloat16* fused,
                                   __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                                   __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                                   __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                                   __nv_bfloat16* g_out, int dg,
                                   __nv_bfloat16* d_out, int dd,
                                   __nv_bfloat16* b_out, int db,
                                   int T, cudaStream_t stream,
                                   __nv_bfloat16* q_hist, __nv_bfloat16* k_hist, __nv_bfloat16* v_hist) {
    const int total_d = dq + dk + dv + dg + dd + db;
    static const bool s6_t32_on = [] {
        const char* v = std::getenv("STRATA_NC_GDP_SPLIT6_T32");
        return v ? (std::atoi(v) != 0) : true;
    }();
    if (s6_t32_on && T >= 64 && q_hist == nullptr && k_hist == nullptr && v_hist == nullptr) {
        const int ty = (T + 31) / 32;
        if (ty <= 65535) {
            k_gdp_split6_conv1d_silu_qkv_tile32<<<dim3((total_d + 255) / 256, ty), 256, 0, stream>>>(
                fused, total_d,
                q_out, q_st, q_w, dq,
                k_out, k_st, k_w, dk,
                v_out, v_st, v_w, dv,
                g_out, dg, d_out, dd, b_out, db, T);
            return;
        }
    }
    k_gdp_split6_conv1d_silu_qkv_fused<<<(total_d + 63) / 64, 64, 0, stream>>>(
        fused, total_d,
        q_out, q_st, q_w, dq,
        k_out, k_st, k_w, dk,
        v_out, v_st, v_w, dv,
        g_out, dg, d_out, dd, b_out, db,
        T, q_hist, k_hist, v_hist);
}


// High-occupancy register-resident GDP recurrence (dv_tile=8 -> 192 blocks Nano / 320 Flash, 2x SM wave balance, ~36 regs, 0 spills!)
__global__ void k_gdp_recurrence_128x8(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, n_hh, 128]
    const __nv_bfloat16* __restrict__ v,          // [T, H, n_hh, 64]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, n_hh]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ ssm_state,                // [H, 64, 128]
    __nv_bfloat16* __restrict__ out,              // [T, H, 64]
    int T, int H, int n_hh, float decay_lower_bound,
    float* __restrict__ ssm_hist, bool neg_exp_a_prebaked, bool hh_outer) {

    const int h       = blockIdx.x;
    const int dv_base = blockIdx.y * 8;
    const int dk      = threadIdx.x; // 0..127
    const int lane    = dk & 31;
    const int wid     = dk >> 5;     // 0..3

    __shared__ float s_red[8][4];
    __shared__ float s_norm[4];
    __shared__ float s_v[8];

    float* head_state = ssm_state + (int64_t)h * 64 * 128;
    float s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s[r] = head_state[(int64_t)(dv_base + r) * 128 + dk];
    }

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + bias_h;
        float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
        float decay_f = expf(g_log);
        #pragma unroll
        for (int r = 0; r < 8; ++r) s[r] *= decay_f;

        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * n_hh + hh) * H + h)
                : ((((int64_t)t * H + h) * n_hh) + hh);
            float kv_val = nc_bf16_to_f32_dev(k[kh_idx * 128 + dk]);
            float ksq = warp_reduce_sum(kv_val * kv_val);
            if (lane == 0) s_norm[wid] = ksq;
            if (dk < 8) {
                s_v[dk] = nc_bf16_to_f32_dev(v[kh_idx * 64 + dv_base + dk]);
            }
            __syncthreads();
            float k_hat = kv_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f);

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float p = warp_reduce_sum(s[r] * k_hat);
                if (lane == 0) s_red[r][wid] = p;
            }
            __syncthreads();

            float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float kv_mem = s_red[r][0] + s_red[r][1] + s_red[r][2] + s_red[r][3];
                float delta  = (s_v[r] - kv_mem) * beta_f;
                s[r] = fmaf(delta, k_hat, s[r]);
            }
            __syncthreads();
        }

        float q_val = nc_bf16_to_f32_dev(q[((int64_t)t * H + h) * 128 + dk]);
        float qsq = warp_reduce_sum(q_val * q_val);
        if (lane == 0) s_norm[wid] = qsq;
        __syncthreads();
        float q_hat = q_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f) * q_scale;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float p = warp_reduce_sum(s[r] * q_hat);
            if (lane == 0) s_red[r][wid] = p;
        }
        __syncthreads();
        if (dk < 8) {
            float o_val = s_red[dk][0] + s_red[dk][1] + s_red[dk][2] + s_red[dk][3];
            out[((int64_t)t * H + h) * 64 + dv_base + dk] = nc_f32_to_bf16_dev(o_val);
        }
        if (ssm_hist != nullptr && (t + 1 < T)) {
            float* hist_h = ssm_hist + ((int64_t)t * H + h) * 64 * 128;
            #pragma unroll
            for (int r = 0; r < 8; ++r) hist_h[(int64_t)(dv_base + r) * 128 + dk] = s[r];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        head_state[(int64_t)(dv_base + r) * 128 + dk] = s[r];
    }
}

// Chunked Parallel WY-Representation GDP Prefill (C=16, M=48, dk=128, dv=64, n_hh=3)
__global__ void __launch_bounds__(128, 1)
k_gdp_wy_prep_c16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ W_all,      // [H, n_chunks, 48, 128]
    float* __restrict__ U_all,      // [H, n_chunks, 48, 64]
    float* __restrict__ K_sc_all,   // [H, n_chunks, 48, 128]
    float* __restrict__ Q_sc_all,   // [H, n_chunks, 16, 128]
    float* __restrict__ M_qk_all,   // [H, n_chunks, 16, 48]
    float* __restrict__ g_end_all,  // [H, n_chunks]
    int t_tile, int n_chunks, int H, float decay_lower_bound,
    bool neg_exp_a_prebaked, bool hh_outer) {

    const int h = blockIdx.x;
    const int c = blockIdx.y;
    const int dk = threadIdx.x; // 0..127
    const int lane = dk & 31;
    const int wid  = dk >> 5;   // 0..3
    const int t_base = t_tile + c * 16;

    __shared__ float K_hat[48][128];
    __shared__ float U_smem[48][64];
    __shared__ float A[48][48];
    __shared__ float g_cum[16];
    __shared__ float s_norm[4];

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    if (dk < 16) {
        float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)(t_base + dk) * H + h]) + bias_h;
        g_cum[dk] = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
    }
    __syncthreads();
    if (dk == 0) {
        float acc = 0.0f;
        for (int t = 0; t < 16; ++t) {
            acc += g_cum[t];
            g_cum[t] = acc;
        }
        g_end_all[(size_t)h * n_chunks + c] = expf(acc);
    }
    __syncthreads();
    const float g_end_log = g_cum[15];

    const size_t hc = (size_t)h * n_chunks + c;
    float* W_c    = W_all    + hc * (48 * 128);
    float* U_c    = U_all    + hc * (48 * 64);
    float* K_sc_c = K_sc_all + hc * (48 * 128);
    float* Q_sc_c = Q_sc_all + hc * (16 * 128);
    float* M_qk_c = M_qk_all + hc * (16 * 48);

    for (int i = 0; i < 48; ++i) {
        const int ti = i / 3;
        const int hh = i - ti * 3;
        const int t = t_base + ti;
        const int64_t kh_idx = hh_outer
            ? (((int64_t)t * 3 + hh) * H + h)
            : ((((int64_t)t * H + h) * 3) + hh);

        const float kv = nc_bf16_to_f32_dev(k[kh_idx * 128 + dk]);
        float ksq = warp_reduce_sum(kv * kv);
        if (lane == 0) s_norm[wid] = ksq;
        __syncthreads();
        const float k_h = kv * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f);
        K_hat[i][dk] = k_h;
        K_sc_c[(size_t)i * 128 + dk] = expf(g_end_log - g_cum[ti]) * k_h;

        const float beta_i = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
        for (int j = 0; j < i; ++j) {
            const int tj = j / 3;
            float p = warp_reduce_sum(k_h * K_hat[j][dk]);
            if (lane == 0) s_norm[wid] = p;
            __syncthreads();
            if (dk == 0) {
                const float dot = s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3];
                A[i][j] = beta_i * expf(g_cum[ti] - g_cum[tj]) * dot;
            }
            __syncthreads();
        }

        float w_val = beta_i * expf(g_cum[ti]) * k_h;
        for (int j = 0; j < i; ++j) {
            w_val = fmaf(-A[i][j], W_c[(size_t)j * 128 + dk], w_val);
        }
        W_c[(size_t)i * 128 + dk] = w_val;

        if (dk < 64) {
            float u_val = beta_i * nc_bf16_to_f32_dev(v[kh_idx * 64 + dk]);
            for (int j = 0; j < i; ++j) {
                u_val = fmaf(-A[i][j], U_smem[j][dk], u_val);
            }
            U_smem[i][dk] = u_val;
            U_c[(size_t)i * 64 + dk] = u_val;
        }
        __syncthreads();
    }

    const float q_scale = rsqrtf(128.0f);
    for (int qi = 0; qi < 16; ++qi) {
        const int t = t_base + qi;
        const float qv = nc_bf16_to_f32_dev(q[((int64_t)t * H + h) * 128 + dk]);
        float qsq = warp_reduce_sum(qv * qv);
        if (lane == 0) s_norm[wid] = qsq;
        __syncthreads();
        const float q_h = qv * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f) * q_scale;
        Q_sc_c[(size_t)qi * 128 + dk] = expf(g_cum[qi]) * q_h;

        const int max_j = 3 * qi + 2;
        for (int j = 0; j < 48; ++j) {
            if (j <= max_j) {
                const int tj = j / 3;
                float p = warp_reduce_sum(q_h * K_hat[j][dk]);
                if (lane == 0) s_norm[wid] = p;
                __syncthreads();
                if (dk == 0) {
                    const float dot = s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3];
                    M_qk_c[(size_t)qi * 48 + j] = expf(g_cum[qi] - g_cum[tj]) * dot;
                }
                __syncthreads();
            } else {
                if (dk == 0) M_qk_c[(size_t)qi * 48 + j] = 0.0f;
            }
        }
    }
}

__global__ void k_gdp_wy_scale_s_and_write_out(
    float* __restrict__ ssm_state,      // [H, 64, 128]
    const float* __restrict__ g_end,    // [H, n_chunks]
    const float* __restrict__ O_f32,    // [H, 16, 64]
    __nv_bfloat16* __restrict__ out,    // [T, H, 64]
    int t_base, int c, int n_chunks, int H) {
    const int h = blockIdx.x;
    const int idx = blockIdx.y * blockDim.x + threadIdx.x;
    const int s_elems = 64 * 128;
    const float gs = g_end[(size_t)h * n_chunks + c];
    for (int i = idx; i < s_elems; i += gridDim.y * blockDim.x) {
        ssm_state[(size_t)h * s_elems + i] *= gs;
    }
    const int o_elems = 16 * 64;
    for (int i = idx; i < o_elems; i += gridDim.y * blockDim.x) {
        const int qi = i >> 6;
        const int dv = i & 63;
        out[((int64_t)(t_base + qi) * H + h) * 64 + dv] = nc_f32_to_bf16_dev(O_f32[(size_t)h * o_elems + i]);
    }
}

// Zero-barrier warp-per-row GDP prefill: precompute normalized k_hat, q_hat, decay_f, beta_f
__global__ void k_gdp_prep_kqdb(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, n_hh, H, 128] or [T, H, n_hh, 128]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, n_hh, H] or [T, H, n_hh]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ k_hat_out,                // [T_tile, H, 3, 128]
    float* __restrict__ q_hat_out,                // [T_tile, H, 128]
    float* __restrict__ decay_out,                // [T_tile, H]
    float* __restrict__ beta_out,                 // [T_tile, H, 3]
    int t_base, int H, float decay_lower_bound,
    bool neg_exp_a_prebaked, bool hh_outer) {

    const int tl   = blockIdx.x;
    const int h    = blockIdx.y;
    const int t    = t_base + tl;
    const int dk   = threadIdx.x; // 0..127
    const int lane = dk & 31;
    const int wid  = dk >> 5;

    __shared__ float s_norm[4];

    if (dk == 0) {
        const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
        const float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + dt_bias[h];
        const float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
        decay_out[(int64_t)tl * H + h] = expf(g_log);
    }

    #pragma unroll
    for (int hh = 0; hh < 3; ++hh) {
        const int64_t kh_idx = hh_outer
            ? (((int64_t)t * 3 + hh) * H + h)
            : ((((int64_t)t * H + h) * 3) + hh);
        const float kv = nc_bf16_to_f32_dev(k[kh_idx * 128 + dk]);
        const float ksq = warp_reduce_sum(kv * kv);
        if (lane == 0) s_norm[wid] = ksq;
        __syncthreads();
        const float inv_n = rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f);
        k_hat_out[(((int64_t)tl * H + h) * 3 + hh) * 128 + dk] = kv * inv_n;
        if (dk == 0) {
            beta_out[((int64_t)tl * H + h) * 3 + hh] = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
        }
        __syncthreads();
    }

    const float qv = nc_bf16_to_f32_dev(q[((int64_t)t * H + h) * 128 + dk]);
    const float qsq = warp_reduce_sum(qv * qv);
    if (lane == 0) s_norm[wid] = qsq;
    __syncthreads();
    const float q_inv_n = rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f) * rsqrtf(128.0f);
    q_hat_out[((int64_t)tl * H + h) * 128 + dk] = qv * q_inv_n;
}

__global__ void __launch_bounds__(128, 8)
k_gdp_recurrence_warp128(
    const float* __restrict__ k_hat_in,           // [T_tile, H, 3, 128]
    const float* __restrict__ q_hat_in,           // [T_tile, H, 128]
    const float* __restrict__ decay_in,           // [T_tile, H]
    const float* __restrict__ beta_in,            // [T_tile, H, 3]
    const __nv_bfloat16* __restrict__ v,          // [T, n_hh, H, 64] or [T, H, n_hh, 64]
    float* __restrict__ ssm_state,                // [H, 64, 128]
    __nv_bfloat16* __restrict__ out,              // [T, H, 64]
    int t_base, int T_tile, int H, bool hh_outer) {

    const int h    = blockIdx.x;
    const int wid  = threadIdx.x >> 5;            // 0..3
    const int lane = threadIdx.x & 31;            // 0..31
    const int row  = blockIdx.y * 4 + wid;        // 0..63

    float4* state_ptr = reinterpret_cast<float4*>(ssm_state + ((int64_t)h * 64 + row) * 128);
    float4 s = state_ptr[lane];

    for (int t = 0; t < T_tile; ++t) {
        const float decay_f = decay_in[(int64_t)t * H + h];
        s.x *= decay_f;
        s.y *= decay_f;
        s.z *= decay_f;
        s.w *= decay_f;

        const int64_t th = (int64_t)t * H + h;
        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            const float4 kh = reinterpret_cast<const float4*>(k_hat_in + (th * 3 + hh) * 128)[lane];
            const float kv_mem = warp_reduce_sum(s.x * kh.x + s.y * kh.y + s.z * kh.z + s.w * kh.w);
            const int64_t kh_idx = hh_outer
                ? (((int64_t)(t_base + t) * 3 + hh) * H + h)
                : ((((int64_t)(t_base + t) * H + h) * 3) + hh);
            float v_f = 0.0f;
            if (lane == 0) v_f = nc_bf16_to_f32_dev(v[kh_idx * 64 + row]);
            v_f = __shfl_sync(0xffffffffu, v_f, 0);
            const float beta_f = beta_in[th * 3 + hh];
            const float delta  = (v_f - kv_mem) * beta_f;
            s.x = fmaf(delta, kh.x, s.x);
            s.y = fmaf(delta, kh.y, s.y);
            s.z = fmaf(delta, kh.z, s.z);
            s.w = fmaf(delta, kh.w, s.w);
        }

        const float4 qh = reinterpret_cast<const float4*>(q_hat_in + th * 128)[lane];
        const float o_val = warp_reduce_sum(s.x * qh.x + s.y * qh.y + s.z * qh.z + s.w * qh.w);
        if (lane == 0) {
            out[((int64_t)(t_base + t) * H + h) * 64 + row] = nc_f32_to_bf16_dev(o_val);
        }
    }

    state_ptr[lane] = s;
}


__device__ __forceinline__ void nc_st_cs_f4(float* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

// Round 2 sm_60 GDP recurrence: 1 warp per dv row (float4), ZERO __syncthreads() (vs 54 @ T=3),
// 32 regs (vs 65 -> 2x occupancy!), streaming st.global.cs.v4.f32 for ssm_hist (preserves L2 ssm_state).
__global__ void __launch_bounds__(128)
k_gdp_recurrence_warp_cs_f4(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out,
    int T, int H, int n_hh, float decay_lower_bound,
    float* __restrict__ ssm_hist) {
    const int h    = blockIdx.x;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int dv   = blockIdx.y * 4 + wid;
    if (dv >= 64) return;
    float4* hs4 = reinterpret_cast<float4*>(ssm_state + ((int64_t)h * 64 + dv) * 128);
    float4 s = hs4[lane];
    const float neg_exp_a = A_log[h];
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);
    for (int t = 0; t < T; ++t) {
        float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + bias_h;
        float decay_f = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
        s.x *= decay_f; s.y *= decay_f; s.z *= decay_f; s.w *= decay_f;
        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = ((int64_t)t * n_hh + hh) * H + h;
            uint2 ku = __ldg(reinterpret_cast<const uint2*>(k + kh_idx * 128) + lane);
            float2 k0 = nc_bf162_to_f32x2_dev(ku.x);
            float2 k1 = nc_bf162_to_f32x2_dev(ku.y);
            float ksq = warp_reduce_sum(k0.x * k0.x + k0.y * k0.y + k1.x * k1.x + k1.y * k1.y);
            float kn = rsqrtf(ksq + 1e-6f);
            float4 kh = make_float4(k0.x * kn, k0.y * kn, k1.x * kn, k1.y * kn);
            float km = warp_reduce_sum(s.x * kh.x + s.y * kh.y + s.z * kh.z + s.w * kh.w);
            float vv = nc_bf16_to_f32_dev(__ldg(v + kh_idx * 64 + dv));
            float bf = d_sigmoid(nc_bf16_to_f32_dev(__ldg(beta_raw + kh_idx)));
            float dl = (vv - km) * bf;
            s.x = fmaf(dl, kh.x, s.x); s.y = fmaf(dl, kh.y, s.y);
            s.z = fmaf(dl, kh.z, s.z); s.w = fmaf(dl, kh.w, s.w);
        }
        uint2 qu = __ldg(reinterpret_cast<const uint2*>(q + ((int64_t)t * H + h) * 128) + lane);
        float2 q0 = nc_bf162_to_f32x2_dev(qu.x);
        float2 q1 = nc_bf162_to_f32x2_dev(qu.y);
        float qsq = warp_reduce_sum(q0.x * q0.x + q0.y * q0.y + q1.x * q1.x + q1.y * q1.y);
        float qn = rsqrtf(qsq + 1e-6f) * q_scale;
        float ov = warp_reduce_sum(s.x * q0.x * qn + s.y * q0.y * qn + s.z * q1.x * qn + s.w * q1.y * qn);
        if (lane == 0) out[((int64_t)t * H + h) * 64 + dv] = nc_f32_to_bf16_dev(ov);
        if (ssm_hist != nullptr && (t + 1 < T)) {
            nc_st_cs_f4(ssm_hist + (((int64_t)t * H + h) * 64 + dv) * 128 + lane * 4, s);
        }
    }
    hs4[lane] = s;
}

// Round 2 sm_60 prefill GDP recurrence: R=2 rows/warp x 16 warps/CTA = 48 CTAs (1 wave on 56 SMs!),
// 43 regs, 22.6 KB smem, 0 spills. Broadcasts normalized K/Q/V/decay/beta via smem per TS=8 chunk ->
// eliminates k_gdp_prep_kqdb + 25 MB FP32 HBM2 round-trip -> 1.81x-2.14x faster @ T=512!
__global__ void __launch_bounds__(512)
k_gdp_recurrence_pf_ilp_r2_w16_ts8(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ dec,
    const __nv_bfloat16* __restrict__ bet,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm,
    __nv_bfloat16* __restrict__ out,
    int T, int H, float dlb) {
    constexpr int R = 2, WPB = 16, TS = 8;
    const int h = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int row0 = (blockIdx.y * WPB + wid) * R;
    __shared__ float4 s_k[TS][3][32];
    __shared__ float4 s_q[TS][32];
    __shared__ float  s_d[TS], s_b[TS][3];
    __shared__ float  s_v[TS][3][64];
    float4 s[R];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        s[r] = reinterpret_cast<const float4*>(ssm + ((int64_t)h * 64 + row0 + r) * 128)[lane];
    const float nea = A_log[h], bias = dt_bias[h], qs = rsqrtf(128.0f);

    for (int t0 = 0; t0 < T; t0 += TS) {
        const int nt = min(TS, T - t0);
        for (int idx = wid; idx < nt * 4; idx += WPB) {
            const int tl = idx >> 2, kind = idx & 3, t = t0 + tl;
            if (kind < 3) {
                const int64_t ki = ((int64_t)t * 3 + kind) * H + h;
                const uint2 ku = __ldg(reinterpret_cast<const uint2*>(k + ki * 128) + lane);
                const float2 k0 = nc_bf162_to_f32x2_dev(ku.x);
                const float2 k1 = nc_bf162_to_f32x2_dev(ku.y);
                const float kn = rsqrtf(warp_reduce_sum(k0.x * k0.x + k0.y * k0.y + k1.x * k1.x + k1.y * k1.y) + 1e-6f);
                s_k[tl][kind][lane] = make_float4(k0.x * kn, k0.y * kn, k1.x * kn, k1.y * kn);
                if (lane == 0) s_b[tl][kind] = d_sigmoid(nc_bf16_to_f32_dev(__ldg(bet + ki)));
                const uint32_t vu = __ldg(reinterpret_cast<const uint32_t*>(v + ki * 64) + lane);
                const float2 vf = nc_bf162_to_f32x2_dev(vu);
                s_v[tl][kind][lane * 2 + 0] = vf.x;
                s_v[tl][kind][lane * 2 + 1] = vf.y;
            } else {
                const uint2 qu = __ldg(reinterpret_cast<const uint2*>(q + ((int64_t)t * H + h) * 128) + lane);
                const float2 q0 = nc_bf162_to_f32x2_dev(qu.x);
                const float2 q1 = nc_bf162_to_f32x2_dev(qu.y);
                const float qn = rsqrtf(warp_reduce_sum(q0.x * q0.x + q0.y * q0.y + q1.x * q1.x + q1.y * q1.y) + 1e-6f) * qs;
                s_q[tl][lane] = make_float4(q0.x * qn, q0.y * qn, q1.x * qn, q1.y * qn);
                if (lane == 0) s_d[tl] = expf(fmaxf(nea * d_softplus(nc_bf16_to_f32_dev(__ldg(dec + (int64_t)t * H + h)) + bias), dlb));
            }
        }
        __syncthreads();
        for (int tl = 0; tl < nt; ++tl) {
            const float df = s_d[tl];
            #pragma unroll
            for (int r = 0; r < R; ++r) { s[r].x *= df; s[r].y *= df; s[r].z *= df; s[r].w *= df; }
            #pragma unroll
            for (int hh = 0; hh < 3; ++hh) {
                const float4 kh = s_k[tl][hh][lane];
                const float bf = s_b[tl][hh];
                float dot[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) dot[r] = s[r].x * kh.x + s[r].y * kh.y + s[r].z * kh.z + s[r].w * kh.w;
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) dot[r] += __shfl_xor_sync(0xFFFFFFFFu, dot[r], m);
                }
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float dl = (s_v[tl][hh][row0 + r] - dot[r]) * bf;
                    s[r].x = fmaf(dl, kh.x, s[r].x); s[r].y = fmaf(dl, kh.y, s[r].y);
                    s[r].z = fmaf(dl, kh.z, s[r].z); s[r].w = fmaf(dl, kh.w, s[r].w);
                }
            }
            const float4 qh = s_q[tl][lane];
            float od[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) od[r] = s[r].x * qh.x + s[r].y * qh.y + s[r].z * qh.z + s[r].w * qh.w;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                #pragma unroll
                for (int r = 0; r < R; ++r) od[r] += __shfl_xor_sync(0xFFFFFFFFu, od[r], m);
            }
            if (lane == 0) {
                #pragma unroll
                for (int r = 0; r < R; ++r)
                    out[((int64_t)(t0 + tl) * H + h) * 64 + row0 + r] = nc_f32_to_bf16_dev(od[r]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < R; ++r)
        reinterpret_cast<float4*>(ssm + ((int64_t)h * 64 + row0 + r) * 128)[lane] = s[r];
}

// K6-3 (STRATA_NC_GDP_PF_TS16=1 / STRATA_NC_GDP_PF_WPB32=1):
// Parameterized SPLIT=2 recurrence:
//   - <2, 16, 16>: 512 thr, 39,168 B static smem (<=48 KiB), halves BAR.SYNC (128->64/L @ T=512).
//   - <1, 32,  8>: 1024 thr (50% occ on sm_60!), 19,584 B smem, 1-pass prep of 32 items.
template <int R, int WPB, int TS>
__global__ void __launch_bounds__(WPB * 32)
k_gdp_recurrence_pf_ilp_split2_t(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ dec,
    const __nv_bfloat16* __restrict__ bet,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm,
    __nv_bfloat16* __restrict__ out,
    int T, int H, float dlb) {
    const int h = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int cta_row0 = blockIdx.y * (WPB * R);
    const int row0 = cta_row0 + wid * R;
    __shared__ float4 s_k[TS][3][32];
    __shared__ float4 s_q[TS][32];
    __shared__ float  s_d[TS], s_b[TS][3];
    __shared__ float  s_v[TS][3][WPB * R];
    float4 s[R];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        s[r] = reinterpret_cast<const float4*>(ssm + ((int64_t)h * 64 + row0 + r) * 128)[lane];
    const float nea = A_log[h], bias = dt_bias[h], qs = rsqrtf(128.0f);

    for (int t0 = 0; t0 < T; t0 += TS) {
        const int nt = min(TS, T - t0);
        for (int idx = wid; idx < nt * 4; idx += WPB) {
            const int tl = idx >> 2, kind = idx & 3, t = t0 + tl;
            if (kind < 3) {
                const int64_t ki = ((int64_t)t * 3 + kind) * H + h;
                const uint2 ku = __ldg(reinterpret_cast<const uint2*>(k + ki * 128) + lane);
                const float2 k0 = nc_bf162_to_f32x2_dev(ku.x);
                const float2 k1 = nc_bf162_to_f32x2_dev(ku.y);
                const float kn = rsqrtf(warp_reduce_sum(k0.x * k0.x + k0.y * k0.y + k1.x * k1.x + k1.y * k1.y) + 1e-6f);
                s_k[tl][kind][lane] = make_float4(k0.x * kn, k0.y * kn, k1.x * kn, k1.y * kn);
                if (lane == 0) s_b[tl][kind] = d_sigmoid(nc_bf16_to_f32_dev(__ldg(bet + ki)));
                if (lane < WPB * R) {
                    s_v[tl][kind][lane] = nc_bf16_to_f32_dev(__ldg(v + ki * 64 + cta_row0 + lane));
                }
            } else {
                const uint2 qu = __ldg(reinterpret_cast<const uint2*>(q + ((int64_t)t * H + h) * 128) + lane);
                const float2 q0 = nc_bf162_to_f32x2_dev(qu.x);
                const float2 q1 = nc_bf162_to_f32x2_dev(qu.y);
                const float qn = rsqrtf(warp_reduce_sum(q0.x * q0.x + q0.y * q0.y + q1.x * q1.x + q1.y * q1.y) + 1e-6f) * qs;
                s_q[tl][lane] = make_float4(q0.x * qn, q0.y * qn, q1.x * qn, q1.y * qn);
                if (lane == 0) s_d[tl] = expf(fmaxf(nea * d_softplus(nc_bf16_to_f32_dev(__ldg(dec + (int64_t)t * H + h)) + bias), dlb));
            }
        }
        __syncthreads();
        for (int tl = 0; tl < nt; ++tl) {
            const float df = s_d[tl];
            #pragma unroll
            for (int r = 0; r < R; ++r) { s[r].x *= df; s[r].y *= df; s[r].z *= df; s[r].w *= df; }
            #pragma unroll
            for (int hh = 0; hh < 3; ++hh) {
                const float4 kh = s_k[tl][hh][lane];
                const float bf = s_b[tl][hh];
                float dot[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) dot[r] = s[r].x * kh.x + s[r].y * kh.y + s[r].z * kh.z + s[r].w * kh.w;
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) dot[r] += __shfl_xor_sync(0xFFFFFFFFu, dot[r], m);
                }
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float dl = (s_v[tl][hh][wid * R + r] - dot[r]) * bf;
                    s[r].x = fmaf(dl, kh.x, s[r].x); s[r].y = fmaf(dl, kh.y, s[r].y);
                    s[r].z = fmaf(dl, kh.z, s[r].z); s[r].w = fmaf(dl, kh.w, s[r].w);
                }
            }
            const float4 qh = s_q[tl][lane];
            float od[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) od[r] = s[r].x * qh.x + s[r].y * qh.y + s[r].z * qh.z + s[r].w * qh.w;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                #pragma unroll
                for (int r = 0; r < R; ++r) od[r] += __shfl_xor_sync(0xFFFFFFFFu, od[r], m);
            }
            if (lane == 0) {
                #pragma unroll
                for (int r = 0; r < R; ++r)
                    out[((int64_t)(t0 + tl) * H + h) * 64 + row0 + r] = nc_f32_to_bf16_dev(od[r]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < R; ++r)
        reinterpret_cast<float4*>(ssm + ((int64_t)h * 64 + row0 + r) * 128)[lane] = s[r];
}


// Round 3 sm_60 cooperative shared-prep GDP recurrence for T=2..4, dk=128, dv=64, n_hh=3:
// Eliminates 64x redundant expf/softplus/sigmoid/rsqrtf/k-load/q-load across dv-row warps.
// Uses R=2 rows/warp x 16 warps/CTA = 48 CTAs (1 wave on 56 SMs!), 40 regs, 6.2 KB smem, 0 spills.
// Also skips writing ssm_hist[T-1] since rollback only reads accepted < draft_ids.size() == T-1.
// Bit-exact (bad=0, cos=1.000000000, max=0.000e+00), 1.81x-1.93x faster cold 32L @ T=3!
template <int W, int R, int T_CONST, bool SAVE_HIST, bool PRELOAD_V = false, bool PINGPONG = false>
__global__ void __launch_bounds__(W * 32)
k_gdp_rec_coop_tx(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out,
    int H, float decay_lower_bound,
    float* __restrict__ ssm_hist,
    float* __restrict__ ssm_alt = nullptr,
    float* __restrict__ ssm_delta = nullptr) {
    const int h    = blockIdx.x;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int dv0  = (blockIdx.y * W + wid) * R;
    __shared__ float4 s_kh[T_CONST][3][32];
    __shared__ float4 s_qh[T_CONST][32];
    __shared__ float  s_v[PRELOAD_V ? T_CONST : 1][3][64];
    __shared__ float  s_dc[T_CONST];
    __shared__ float  s_bf[T_CONST][3];
    const float neg_exp_a = __ldg(A_log + h);
    const float bias_h    = __ldg(dt_bias + h);
    const float q_scale   = rsqrtf(128.0f);
    float4* hs4[R];
    float4 s[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        hs4[r] = reinterpret_cast<float4*>(ssm_state + ((int64_t)h * 64 + dv0 + r) * 128);
        s[r] = hs4[r][lane];
    }
    for (int vi = wid; vi < T_CONST * 4; vi += W) {
        if (vi < T_CONST * 3) {
            const int t = vi / 3, hh = vi % 3;
            const int64_t kh_idx = ((int64_t)t * 3 + hh) * H + h;
            uint2 ku = __ldg(reinterpret_cast<const uint2*>(k + kh_idx * 128) + lane);
            float2 k0 = nc_bf162_to_f32x2_dev(ku.x);
            float2 k1 = nc_bf162_to_f32x2_dev(ku.y);
            float ksq = warp_reduce_sum(k0.x * k0.x + k0.y * k0.y + k1.x * k1.x + k1.y * k1.y);
            float kn = rsqrtf(ksq + 1e-6f);
            s_kh[t][hh][lane] = make_float4(k0.x * kn, k0.y * kn, k1.x * kn, k1.y * kn);
            if constexpr (PRELOAD_V) {
                const uint32_t vu = __ldg(reinterpret_cast<const uint32_t*>(v + kh_idx * 64) + lane);
                const float2 vf = nc_bf162_to_f32x2_dev(vu);
                s_v[t][hh][lane * 2 + 0] = vf.x;
                s_v[t][hh][lane * 2 + 1] = vf.y;
            }
            if (lane == 0) {
                s_bf[t][hh] = d_sigmoid(nc_bf16_to_f32_dev(__ldg(beta_raw + kh_idx)));
            }
        } else {
            const int t = vi - T_CONST * 3;
            uint2 qu = __ldg(reinterpret_cast<const uint2*>(q + ((int64_t)t * H + h) * 128) + lane);
            float2 q0 = nc_bf162_to_f32x2_dev(qu.x);
            float2 q1 = nc_bf162_to_f32x2_dev(qu.y);
            float qsq = warp_reduce_sum(q0.x * q0.x + q0.y * q0.y + q1.x * q1.x + q1.y * q1.y);
            float qn = rsqrtf(qsq + 1e-6f) * q_scale;
            s_qh[t][lane] = make_float4(q0.x * qn, q0.y * qn, q1.x * qn, q1.y * qn);
            if (lane == 0) {
                float d_in = nc_bf16_to_f32_dev(__ldg(decay_raw + (int64_t)t * H + h)) + bias_h;
                s_dc[t] = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
            }
        }
    }
    __syncthreads();
    const int64_t h_pad = ((int64_t)H + 3) & ~3;
    const int64_t d_kh_off = h_pad;
    const int64_t d_dl_off = h_pad + (int64_t)H * 3 * 128;
    const int64_t d_stride = d_dl_off + (int64_t)H * 3 * 64;
    #pragma unroll 1
    for (int t = 0; t < T_CONST; ++t) {
        const float df = s_dc[t];
        const bool rec_delta = PINGPONG && (T_CONST >= 3) && (t >= 1) && (t <= T_CONST - 2) && (ssm_delta != nullptr);
        float* dt_base = rec_delta ? (ssm_delta + (int64_t)(t - 1) * d_stride) : nullptr;
        if constexpr (PINGPONG && T_CONST >= 3) {
            if (rec_delta && blockIdx.y == 0 && wid == 0 && lane == 0) {
                dt_base[h] = df;
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            s[r].x *= df; s[r].y *= df; s[r].z *= df; s[r].w *= df;
        }
        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            const float4 kh = s_kh[t][hh][lane];
            const float  bf = s_bf[t][hh];
            const int64_t kh_idx = ((int64_t)t * 3 + hh) * H + h;
            if constexpr (PINGPONG && T_CONST >= 3) {
                if (rec_delta && blockIdx.y == 0 && wid == 0) {
                    nc_st_cs_f4(dt_base + d_kh_off + ((int64_t)hh * H + h) * 128 + lane * 4, kh);
                }
            }
            float km[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                km[r] = s[r].x * kh.x + s[r].y * kh.y + s[r].z * kh.z + s[r].w * kh.w;
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                #pragma unroll
                for (int r = 0; r < R; ++r) km[r] += __shfl_xor_sync(0xFFFFFFFFu, km[r], o);
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                float vv = PRELOAD_V ? s_v[t][hh][dv0 + r] : nc_bf16_to_f32_dev(__ldg(v + kh_idx * 64 + dv0 + r));
                float dl = (vv - km[r]) * bf;
                if constexpr (PINGPONG && T_CONST >= 3) {
                    if (rec_delta && lane == 0) {
                        dt_base[d_dl_off + ((int64_t)hh * H + h) * 64 + dv0 + r] = dl;
                    }
                }
                s[r].x = fmaf(dl, kh.x, s[r].x);
                s[r].y = fmaf(dl, kh.y, s[r].y);
                s[r].z = fmaf(dl, kh.z, s[r].z);
                s[r].w = fmaf(dl, kh.w, s[r].w);
            }
        }
        const float4 qh = s_qh[t][lane];
        float ov[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            ov[r] = s[r].x * qh.x + s[r].y * qh.y + s[r].z * qh.z + s[r].w * qh.w;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            #pragma unroll
            for (int r = 0; r < R; ++r) ov[r] += __shfl_xor_sync(0xFFFFFFFFu, ov[r], o);
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (lane == 0) out[((int64_t)t * H + h) * 64 + dv0 + r] = nc_f32_to_bf16_dev(ov[r]);
            if constexpr (PINGPONG) {
                // P7-6: write S_1 directly into live ssm_state so accepted==0 is a 0 us rollback.
                if (t == 0) hs4[r][lane] = s[r];
            } else if constexpr (SAVE_HIST) {
                if (t + 1 < T_CONST) {
                    nc_st_cs_f4(ssm_hist + (((int64_t)t * H + h) * 64 + dv0 + r) * 128 + lane * 4, s[r]);
                }
            }
        }
    }
    if constexpr (PINGPONG) {
        // P7-6: write S_T into ssm_alt so all-accepted is a 0 us pointer swap.
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            reinterpret_cast<float4*>(ssm_alt + ((int64_t)h * 64 + dv0 + r) * 128)[lane] = s[r];
        }
    } else {
        #pragma unroll
        for (int r = 0; r < R; ++r) hs4[r][lane] = s[r];
    }
}

// P7-6: exact FP32 replay of compact GDP deltas [t=1..n_steps] starting from S_1 in ssm_state.
// In-place update is race-free (each thread owns disjoint float4 elements) and 0-ULP identical to k_gdp_rec_coop_tx.
template <int W, int R>
__global__ void __launch_bounds__(W * 32)
k_gdp_replay_delta(
    float* __restrict__ ssm_state,
    const float* __restrict__ ssm_delta,
    int n_steps, int H) {
    const int h    = blockIdx.x;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int dv0  = (blockIdx.y * W + wid) * R;
    const int64_t h_pad    = ((int64_t)H + 3) & ~3;
    const int64_t d_kh_off = h_pad;
    const int64_t d_dl_off = h_pad + (int64_t)H * 3 * 128;
    const int64_t d_stride = d_dl_off + (int64_t)H * 3 * 64;
    float4* hs4[R];
    float4 s[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        hs4[r] = reinterpret_cast<float4*>(ssm_state + ((int64_t)h * 64 + dv0 + r) * 128);
        s[r] = hs4[r][lane];
    }
    for (int ds = 0; ds < n_steps; ++ds) {
        const float* dt_base = ssm_delta + (int64_t)ds * d_stride;
        const float df = __ldg(dt_base + h);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            s[r].x *= df; s[r].y *= df; s[r].z *= df; s[r].w *= df;
        }
        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            const float4 kh = __ldg(reinterpret_cast<const float4*>(
                dt_base + d_kh_off + ((int64_t)hh * H + h) * 128) + lane);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float dl = __ldg(dt_base + d_dl_off + ((int64_t)hh * H + h) * 64 + dv0 + r);
                s[r].x = fmaf(dl, kh.x, s[r].x);
                s[r].y = fmaf(dl, kh.y, s[r].y);
                s[r].z = fmaf(dl, kh.z, s[r].z);
                s[r].w = fmaf(dl, kh.w, s[r].w);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) hs4[r][lane] = s[r];
}

void nc_gdp_replay_delta(float* ssm_state, const float* ssm_delta,
                         int n_steps, int n_heads, cudaStream_t stream) {
    if (n_steps <= 0 || !ssm_state || !ssm_delta) return;
    dim3 cg(n_heads, 2);
    k_gdp_replay_delta<16, 2><<<cg, 512, 0, stream>>>(ssm_state, ssm_delta, n_steps, n_heads);
}

// Pure half2 HFMA2 + packed 2-row SHFL GDP prefill recurrence (R=2, WPB=16, TS=32, 48 CTAs).
// Avoids 23 F2F conversions/tok and halves SHFL ops (20 vs 40/tok) and prep barriers (4x fewer vs TS=8).
// Benchmarked on sm_60 P100 (T=512, H=24, 32L): 28.97 -> 25.26 ms (-3.71 ms/chunk, cos=0.9999978).
// (Note: full Chunked WY C=16/32/64 measured slower on sm_60 125W: 37.4-60.2 ms even with cublasHgemm
//  and 0ms prep/TRSM due to B=24/M=48 under-saturating SMs + 2x extra FLOPs.)
template <int TS>
__global__ void __launch_bounds__(512)
k_gdp_recurrence_pf_h2_r2_w16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ dec,
    const __nv_bfloat16* __restrict__ bet,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm,
    __nv_bfloat16* __restrict__ out,
    int T, int H, float dlb) {
    constexpr int R = 2, WPB = 16;
    const int h = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int cta_row0 = blockIdx.y * (WPB * R);
    const int row0 = cta_row0 + wid * R;
    __shared__ __half2 s_k[TS][3][32][2];
    __shared__ __half2 s_q[TS][32][2];
    __shared__ __half  s_d[TS];
    __shared__ __half2 s_vb[TS][3][WPB];
    __shared__ __half2 s_b[TS][3];

    __half2 s0[R], s1[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const float4 sf = reinterpret_cast<const float4*>(ssm + ((int64_t)h * 64 + row0 + r) * 128)[lane];
        s0[r] = __floats2half2_rn(sf.x, sf.y);
        s1[r] = __floats2half2_rn(sf.z, sf.w);
    }
    const float nea = A_log[h], bias = dt_bias[h], qs = rsqrtf(128.0f);

    for (int t0 = 0; t0 < T; t0 += TS) {
        const int nt = min(TS, T - t0);
        for (int idx = wid; idx < nt * 4; idx += WPB) {
            const int tl = idx >> 2, kind = idx & 3, t = t0 + tl;
            if (kind < 3) {
                const int64_t ki = ((int64_t)t * 3 + kind) * H + h;
                const uint2 ku = __ldg(reinterpret_cast<const uint2*>(k + ki * 128) + lane);
                const float2 k0 = nc_bf162_to_f32x2_dev(ku.x);
                const float2 k1 = nc_bf162_to_f32x2_dev(ku.y);
                const float kn = rsqrtf(warp_reduce_sum(k0.x * k0.x + k0.y * k0.y + k1.x * k1.x + k1.y * k1.y) + 1e-6f);
                s_k[tl][kind][lane][0] = __floats2half2_rn(k0.x * kn, k0.y * kn);
                s_k[tl][kind][lane][1] = __floats2half2_rn(k1.x * kn, k1.y * kn);
                if (lane == 0) s_b[tl][kind] = __float2half2_rn(d_sigmoid(nc_bf16_to_f32_dev(__ldg(bet + ki))));
                if (lane < WPB) {
                    const float v0 = nc_bf16_to_f32_dev(__ldg(v + ki * 64 + cta_row0 + lane * 2));
                    const float v1 = nc_bf16_to_f32_dev(__ldg(v + ki * 64 + cta_row0 + lane * 2 + 1));
                    s_vb[tl][kind][lane] = __floats2half2_rn(v0, v1);
                }
            } else {
                const uint2 qu = __ldg(reinterpret_cast<const uint2*>(q + ((int64_t)t * H + h) * 128) + lane);
                const float2 q0 = nc_bf162_to_f32x2_dev(qu.x);
                const float2 q1 = nc_bf162_to_f32x2_dev(qu.y);
                const float qn = rsqrtf(warp_reduce_sum(q0.x * q0.x + q0.y * q0.y + q1.x * q1.x + q1.y * q1.y) + 1e-6f) * qs;
                s_q[tl][lane][0] = __floats2half2_rn(q0.x * qn, q0.y * qn);
                s_q[tl][lane][1] = __floats2half2_rn(q1.x * qn, q1.y * qn);
                if (lane == 0) s_d[tl] = __float2half_rn(expf(fmaxf(nea * d_softplus(nc_bf16_to_f32_dev(__ldg(dec + (int64_t)t * H + h)) + bias), dlb)));
            }
        }
        __syncthreads();
        for (int tl = 0; tl < nt; ++tl) {
            const __half2 df = __half2half2(s_d[tl]);
            #pragma unroll
            for (int r = 0; r < R; ++r) { s0[r] = __hmul2(s0[r], df); s1[r] = __hmul2(s1[r], df); }
            #pragma unroll
            for (int hh = 0; hh < 3; ++hh) {
                const __half2 ka = s_k[tl][hh][lane][0], kb = s_k[tl][hh][lane][1];
                __half2 p0 = __hfma2(s1[0], kb, __hmul2(s0[0], ka));
                __half2 p1 = __hfma2(s1[1], kb, __hmul2(s0[1], ka));
                __half2 dp = __halves2half2(__hadd(__low2half(p0), __high2half(p0)),
                                            __hadd(__low2half(p1), __high2half(p1)));
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1)
                    dp = __hadd2(dp, __shfl_xor_sync(0xFFFFFFFFu, dp, m));
                const __half2 dl = __hmul2(__hsub2(s_vb[tl][hh][wid], dp), s_b[tl][hh]);
                const __half2 dl0 = __low2half2(dl), dl1 = __high2half2(dl);
                s0[0] = __hfma2(dl0, ka, s0[0]); s1[0] = __hfma2(dl0, kb, s1[0]);
                s0[1] = __hfma2(dl1, ka, s0[1]); s1[1] = __hfma2(dl1, kb, s1[1]);
            }
            const __half2 qa = s_q[tl][lane][0], qb = s_q[tl][lane][1];
            __half2 p0 = __hfma2(s1[0], qb, __hmul2(s0[0], qa));
            __half2 p1 = __hfma2(s1[1], qb, __hmul2(s0[1], qa));
            __half2 op = __halves2half2(__hadd(__low2half(p0), __high2half(p0)),
                                        __hadd(__low2half(p1), __high2half(p1)));
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1)
                op = __hadd2(op, __shfl_xor_sync(0xFFFFFFFFu, op, m));
            if (lane == 0) {
                const float2 ov = __half22float2(op);
                const int64_t o_base = ((int64_t)(t0 + tl) * H + h) * 64 + row0;
                out[o_base]     = nc_f32_to_bf16_dev(ov.x);
                out[o_base + 1] = nc_f32_to_bf16_dev(ov.y);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const float2 a = __half22float2(s0[r]), b = __half22float2(s1[r]);
        reinterpret_cast<float4*>(ssm + ((int64_t)h * 64 + row0 + r) * 128)[lane] = make_float4(a.x, a.y, b.x, b.y);
    }
}

// Parameterized sm_60 prefill GDP recurrence splitting dv=64 across (64 / (WPB*R)) CTAs/head.
// Default split=4 (WPB=8, R=2, TS=8): dim3(24, 4) = 96 CTAs -> 56/56 SMs active (zero idle SMs),
// 17.6 KB smem/CTA (2 CTAs/SM fit in 64 KB), bit-exact KL=0 vs k_gdp_recurrence_pf_ilp_r2_w16_ts8.
template <int R, int WPB, int TS>
__global__ void __launch_bounds__(WPB * 32)
k_gdp_recurrence_pf_ilp_split(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ dec,
    const __nv_bfloat16* __restrict__ bet,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm,
    __nv_bfloat16* __restrict__ out,
    int T, int H, float dlb) {
    constexpr int ROWS_CTA = WPB * R;
    const int h = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int cta_row0 = blockIdx.y * ROWS_CTA;
    const int row0 = cta_row0 + wid * R;
    __shared__ float4 s_k[TS][3][32];
    __shared__ float4 s_q[TS][32];
    __shared__ float  s_d[TS], s_b[TS][3];
    __shared__ float  s_v[TS][3][ROWS_CTA];
    float4 s[R];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        s[r] = reinterpret_cast<const float4*>(ssm + ((int64_t)h * 64 + row0 + r) * 128)[lane];
    const float nea = A_log[h], bias = dt_bias[h], qs = rsqrtf(128.0f);

    for (int t0 = 0; t0 < T; t0 += TS) {
        const int nt = min(TS, T - t0);
        for (int idx = wid; idx < nt * 4; idx += WPB) {
            const int tl = idx >> 2, kind = idx & 3, t = t0 + tl;
            if (kind < 3) {
                const int64_t ki = ((int64_t)t * 3 + kind) * H + h;
                const uint2 ku = __ldg(reinterpret_cast<const uint2*>(k + ki * 128) + lane);
                const float2 k0 = nc_bf162_to_f32x2_dev(ku.x);
                const float2 k1 = nc_bf162_to_f32x2_dev(ku.y);
                const float kn = rsqrtf(warp_reduce_sum(k0.x * k0.x + k0.y * k0.y + k1.x * k1.x + k1.y * k1.y) + 1e-6f);
                s_k[tl][kind][lane] = make_float4(k0.x * kn, k0.y * kn, k1.x * kn, k1.y * kn);
                if (lane == 0) s_b[tl][kind] = d_sigmoid(nc_bf16_to_f32_dev(__ldg(bet + ki)));
                for (int r = lane; r < ROWS_CTA; r += 32) {
                    s_v[tl][kind][r] = nc_bf16_to_f32_dev(__ldg(v + ki * 64 + cta_row0 + r));
                }
            } else {
                const uint2 qu = __ldg(reinterpret_cast<const uint2*>(q + ((int64_t)t * H + h) * 128) + lane);
                const float2 q0 = nc_bf162_to_f32x2_dev(qu.x);
                const float2 q1 = nc_bf162_to_f32x2_dev(qu.y);
                const float qn = rsqrtf(warp_reduce_sum(q0.x * q0.x + q0.y * q0.y + q1.x * q1.x + q1.y * q1.y) + 1e-6f) * qs;
                s_q[tl][lane] = make_float4(q0.x * qn, q0.y * qn, q1.x * qn, q1.y * qn);
                if (lane == 0) s_d[tl] = expf(fmaxf(nea * d_softplus(nc_bf16_to_f32_dev(__ldg(dec + (int64_t)t * H + h)) + bias), dlb));
            }
        }
        __syncthreads();
        for (int tl = 0; tl < nt; ++tl) {
            const float df = s_d[tl];
            #pragma unroll
            for (int r = 0; r < R; ++r) { s[r].x *= df; s[r].y *= df; s[r].z *= df; s[r].w *= df; }
            #pragma unroll
            for (int hh = 0; hh < 3; ++hh) {
                const float4 kh = s_k[tl][hh][lane];
                const float bf = s_b[tl][hh];
                float dot[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) dot[r] = s[r].x * kh.x + s[r].y * kh.y + s[r].z * kh.z + s[r].w * kh.w;
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) dot[r] += __shfl_xor_sync(0xFFFFFFFFu, dot[r], m);
                }
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float dl = (s_v[tl][hh][wid * R + r] - dot[r]) * bf;
                    s[r].x = fmaf(dl, kh.x, s[r].x); s[r].y = fmaf(dl, kh.y, s[r].y);
                    s[r].z = fmaf(dl, kh.z, s[r].z); s[r].w = fmaf(dl, kh.w, s[r].w);
                }
            }
            const float4 qh = s_q[tl][lane];
            float od[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) od[r] = s[r].x * qh.x + s[r].y * qh.y + s[r].z * qh.z + s[r].w * qh.w;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                #pragma unroll
                for (int r = 0; r < R; ++r) od[r] += __shfl_xor_sync(0xFFFFFFFFu, od[r], m);
            }
            if (lane == 0) {
                #pragma unroll
                for (int r = 0; r < R; ++r)
                    out[((int64_t)(t0 + tl) * H + h) * 64 + row0 + r] = nc_f32_to_bf16_dev(od[r]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < R; ++r)
        reinterpret_cast<float4*>(ssm + ((int64_t)h * 64 + row0 + r) * 128)[lane] = s[r];
}

// ============================================================================
// Exact FP32 DeltaProduct (hh=3) WY chunkwise parallelism for sm_60 prefill.
// Env-gated STRATA_NC_GDP_PF_WY=1 (default 0 until A/B + needle verified).
// Chunk size C=32, M=3*C=96 flattened Householder steps (dk=128, dv=64).
// All decay diffs computed strictly in log space (expf(G_i - G_j), G_i <= G_j)
// so expf stays in [0, 1] with zero overflow/NaN/0-over-0 across any dlb.
// Batches B = nc_tile * H chunks in parallel for all WY prep GEMMs/TRSM to
// saturate all 56 SMs (fixes prior B=24 under-saturation); scan runs 16 steps/512 tok.
// Scratch layout: 289 KB per (c, h) -> nc_tile=4 (B=96) fits in existing 36 MiB d_fp8_deq.
// ============================================================================
static constexpr int GDP_WY_C  = 32;
static constexpr int GDP_WY_HH = 3;
static constexpr int GDP_WY_M  = GDP_WY_C * GDP_WY_HH; // 96
static constexpr int GDP_WY_DK = 128;
static constexpr int GDP_WY_DV = 64;

__global__ void __launch_bounds__(128)
k_gdp_wy_prep_kqgb(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ dec,
    const __nv_bfloat16* __restrict__ bet,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ K_all,     // [B, M, dk]
    float* __restrict__ Q_all,     // [B, C, dk]
    float* __restrict__ G_all,     // [B, C]
    float* __restrict__ beta_all,  // [B, M]
    int t_tile0, int T, int H, float dlb) {
    const int b  = blockIdx.y;
    const int ci = b / H;
    const int h  = b - ci * H;
    const int tl = blockIdx.x; // 0..C-1
    const int t  = t_tile0 + ci * GDP_WY_C + tl;
    const int dk = threadIdx.x; // 0..127
    const int lane = dk & 31, wid = dk >> 5;
    __shared__ float s_norm[4];

    if (t >= T) {
        if (dk == 0) G_all[(int64_t)b * GDP_WY_C + tl] = 0.0f;
        if (dk < GDP_WY_HH) beta_all[(int64_t)b * GDP_WY_M + tl * GDP_WY_HH + dk] = 0.0f;
        Q_all[((int64_t)b * GDP_WY_C + tl) * GDP_WY_DK + dk] = 0.0f;
        #pragma unroll
        for (int hh = 0; hh < GDP_WY_HH; ++hh)
            K_all[((int64_t)b * GDP_WY_M + tl * GDP_WY_HH + hh) * GDP_WY_DK + dk] = 0.0f;
        return;
    }

    if (dk == 0) {
        const float nea  = A_log[h];
        const float bias = dt_bias[h];
        const float d_in = nc_bf16_to_f32_dev(__ldg(dec + (int64_t)t * H + h)) + bias;
        G_all[(int64_t)b * GDP_WY_C + tl] = fmaxf(nea * d_softplus(d_in), dlb);
    }

    #pragma unroll
    for (int hh = 0; hh < GDP_WY_HH; ++hh) {
        const int64_t ki = ((int64_t)t * GDP_WY_HH + hh) * H + h;
        const float kv = nc_bf16_to_f32_dev(__ldg(k + ki * GDP_WY_DK + dk));
        const float ksq = warp_reduce_sum(kv * kv);
        if (lane == 0) s_norm[wid] = ksq;
        __syncthreads();
        const float inv_n = rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f);
        K_all[((int64_t)b * GDP_WY_M + tl * GDP_WY_HH + hh) * GDP_WY_DK + dk] = kv * inv_n;
        if (dk == 0) {
            beta_all[(int64_t)b * GDP_WY_M + tl * GDP_WY_HH + hh] =
                d_sigmoid(nc_bf16_to_f32_dev(__ldg(bet + ki)));
        }
        __syncthreads();
    }

    const float qv = nc_bf16_to_f32_dev(__ldg(q + ((int64_t)t * H + h) * GDP_WY_DK + dk));
    const float qsq = warp_reduce_sum(qv * qv);
    if (lane == 0) s_norm[wid] = qsq;
    __syncthreads();
    const float inv_q = rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f) * rsqrtf((float)GDP_WY_DK);
    Q_all[((int64_t)b * GDP_WY_C + tl) * GDP_WY_DK + dk] = qv * inv_q;
}

// Build strictly lower-triangular A, causal M_attn, RHS [W_hat=W, U_hat=B*V],
// K_tilde, Q_tilde, and initialize F = exp(G_last) * I in one pass per (c, h).
__global__ void __launch_bounds__(256)
k_gdp_wy_build_A_rhs(
    const __nv_bfloat16* __restrict__ v,
    float* __restrict__ K_all,         // in: K [B, M, dk]; out: K_tilde [B, M, dk]
    float* __restrict__ Q_all,         // in: Q [B, C, dk]; out: Q_tilde [B, C, dk]
    float* __restrict__ W_hat_all,     // out: W [B, M, dk]
    float* __restrict__ U_hat_all,     // out: B*V [B, M, dv]
    float* __restrict__ KKT_all,       // in: K*K^T [B, M, M]; out: A [B, M, M]
    float* __restrict__ QKT_all,       // in: Q*K^T [B, C, M]; out: M_attn [B, C, M]
    float* __restrict__ F_all,         // out: exp(G_last)*I [B, dk, dk]
    const float* __restrict__ G_all,   // [B, C]
    const float* __restrict__ beta_all,// [B, M]
    int t_tile0, int T, int H) {
    const int b   = blockIdx.x;
    const int ci  = b / H;
    const int h   = b - ci * H;
    const int tid = threadIdx.x;
    const int t_c0 = t_tile0 + ci * GDP_WY_C;

    __shared__ float s_G[GDP_WY_C];
    __shared__ float s_b[GDP_WY_M];
    if (tid == 0) {
        float acc = 0.0f;
        const float* g_row = G_all + (int64_t)b * GDP_WY_C;
        for (int tl = 0; tl < GDP_WY_C; ++tl) {
            acc += g_row[tl];
            s_G[tl] = acc;
        }
    }
    if (tid < GDP_WY_M) {
        s_b[tid] = beta_all[(int64_t)b * GDP_WY_M + tid];
    }
    __syncthreads();

    const float G_last = s_G[GDP_WY_C - 1];
    const float eG_last = expf(G_last);

    // 1. A[i, j] in-place over KKT (strictly lower triangular)
    float* A = KKT_all + (int64_t)b * GDP_WY_M * GDP_WY_M;
    for (int idx = tid; idx < GDP_WY_M * GDP_WY_M; idx += 256) {
        const int i = idx / GDP_WY_M;
        const int j = idx - i * GDP_WY_M;
        if (j < i) {
            const float dg = s_G[i / GDP_WY_HH] - s_G[j / GDP_WY_HH];
            A[idx] = s_b[i] * expf(dg) * A[idx];
        } else {
            A[idx] = 0.0f;
        }
    }

    // 2. M_attn[tl, j] in-place over QKT
    float* Ma = QKT_all + (int64_t)b * GDP_WY_C * GDP_WY_M;
    for (int idx = tid; idx < GDP_WY_C * GDP_WY_M; idx += 256) {
        const int tl = idx / GDP_WY_M;
        const int j  = idx - tl * GDP_WY_M;
        if (j <= tl * GDP_WY_HH + (GDP_WY_HH - 1)) {
            const float dg = s_G[tl] - s_G[j / GDP_WY_HH];
            Ma[idx] = expf(dg) * Ma[idx];
        } else {
            Ma[idx] = 0.0f;
        }
    }

    // 3. W_hat = beta * exp(G_step) * K, then overwrite K -> K_tilde = exp(G_last - G_step) * K
    float* K  = K_all     + (int64_t)b * GDP_WY_M * GDP_WY_DK;
    float* Wh = W_hat_all + (int64_t)b * GDP_WY_M * GDP_WY_DK;
    for (int idx = tid; idx < GDP_WY_M * GDP_WY_DK; idx += 256) {
        const int i = idx / GDP_WY_DK;
        const float gi = s_G[i / GDP_WY_HH];
        const float kv = K[idx];
        Wh[idx] = (s_b[i] * expf(gi)) * kv;
        K[idx]  = expf(G_last - gi) * kv;
    }

    // 4. U_hat = beta * V (reading BF16 v directly)
    float* Uh = U_hat_all + (int64_t)b * GDP_WY_M * GDP_WY_DV;
    for (int idx = tid; idx < GDP_WY_M * GDP_WY_DV; idx += 256) {
        const int i  = idx / GDP_WY_DV;
        const int d  = idx - i * GDP_WY_DV;
        const int tl = i / GDP_WY_HH;
        const int hh = i - tl * GDP_WY_HH;
        const int t  = t_c0 + tl;
        float vv = 0.0f;
        if (t < T) {
            const int64_t ki = ((int64_t)t * GDP_WY_HH + hh) * H + h;
            vv = nc_bf16_to_f32_dev(__ldg(v + ki * GDP_WY_DV + d));
        }
        Uh[idx] = s_b[i] * vv;
    }

    // 5. Q_tilde = exp(G_tok) * Q in-place
    float* Q = Q_all + (int64_t)b * GDP_WY_C * GDP_WY_DK;
    for (int idx = tid; idx < GDP_WY_C * GDP_WY_DK; idx += 256) {
        const int tl = idx / GDP_WY_DK;
        Q[idx] = expf(s_G[tl]) * Q[idx];
    }

    // 6. Initialize F = exp(G_last) * I_{dk}
    float* F = F_all + (int64_t)b * GDP_WY_DK * GDP_WY_DK;
    for (int idx = tid; idx < GDP_WY_DK * GDP_WY_DK; idx += 256) {
        const int r = idx / GDP_WY_DK;
        const int c = idx - r * GDP_WY_DK;
        F[idx] = (r == c) ? eG_last : 0.0f;
    }
}

// Unit lower-triangular forward substitution: (I + A) X = RHS in-place.
// Splits 192 columns (W_hat[0..63], W_hat[64..127], U_hat[0..63]) into 3 CTAs of 64 cols each:
// 24 KB smem/CTA, 0 bank conflicts, 0 register spills, B*3 CTAs across 56 SMs!
__global__ void __launch_bounds__(64)
k_gdp_wy_trsm_col64(
    const float* __restrict__ A_all,
    float* __restrict__ W_hat_all,
    float* __restrict__ U_hat_all) {
    const int b   = blockIdx.x;
    const int grp = blockIdx.y; // 0: W[0..63], 1: W[64..127], 2: U[0..63]
    const int tid = threadIdx.x; // 0..63
    const int ldx = (grp < 2) ? GDP_WY_DK : GDP_WY_DV;
    const int col = (grp == 1) ? (64 + tid) : tid;
    float* X = (grp < 2)
        ? (W_hat_all + (int64_t)b * GDP_WY_M * GDP_WY_DK)
        : (U_hat_all + (int64_t)b * GDP_WY_M * GDP_WY_DV);
    const float* A = A_all + (int64_t)b * GDP_WY_M * GDP_WY_M;

    __shared__ float s_x[GDP_WY_M][64];
    __shared__ float s_a[GDP_WY_M];

    for (int i = 0; i < GDP_WY_M; ++i) {
        s_x[i][tid] = X[i * ldx + col];
    }
    __syncthreads();

    for (int i = 1; i < GDP_WY_M; ++i) {
        const float* A_row = A + i * GDP_WY_M;
        for (int j = tid; j < i; j += 64) s_a[j] = __ldg(A_row + j);
        __syncthreads();
        float acc = s_x[i][tid];
        for (int j = 0; j < i; ++j) acc = fmaf(-s_a[j], s_x[j][tid], acc);
        s_x[i][tid] = acc;
        __syncthreads();
    }

    for (int i = 0; i < GDP_WY_M; ++i) {
        X[i * ldx + col] = s_x[i][tid];
    }
}

__global__ void __launch_bounds__(256)
k_gdp_wy_store_out(
    const float* __restrict__ O_all, // [nc_this, H, C, dv]
    __nv_bfloat16* __restrict__ out, // [T, H, dv]
    int t_tile0, int T, int H, int nc_this) {
    const int64_t tot = (int64_t)nc_this * H * GDP_WY_C * GDP_WY_DV;
    const int64_t idx = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (idx >= tot) return;
    int64_t rem = idx;
    const int d  = (int)(rem % GDP_WY_DV); rem /= GDP_WY_DV;
    const int tl = (int)(rem % GDP_WY_C);  rem /= GDP_WY_C;
    const int h  = (int)(rem % H);         rem /= H;
    const int ci = (int)rem;
    const int t  = t_tile0 + ci * GDP_WY_C + tl;
    if (t >= T) return;
    out[((int64_t)t * H + h) * GDP_WY_DV + d] = nc_f32_to_bf16_dev(O_all[idx]);
}

static bool nc_gdp_recurrence_wy_fp32(
    cublasHandle_t cublas,
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* dec, const __nv_bfloat16* bet,
    const float* A_log, const float* dt_bias,
    float* ssm_state, __nv_bfloat16* out,
    int T, int H, float dlb,
    void* wy_scratch, size_t wy_scratch_bytes,
    cudaStream_t stream) {
    if (!cublas || !wy_scratch || H <= 0) return false;
    auto align256 = [](size_t n) { return (n + 255u) & ~size_t(255); };
    // Per-(c, h) element counts in FP32
    const size_t e_K   = (size_t)GDP_WY_M  * GDP_WY_DK; // 12288 (48 KB)
    const size_t e_Q   = (size_t)GDP_WY_C  * GDP_WY_DK; // 4096  (16 KB)
    const size_t e_Wh  = (size_t)GDP_WY_M  * GDP_WY_DK; // 12288 (48 KB)
    const size_t e_Uh  = (size_t)GDP_WY_M  * GDP_WY_DV; // 6144  (24 KB)
    const size_t e_KKT = (size_t)GDP_WY_M  * GDP_WY_M;  // 9216  (36 KB)
    const size_t e_QKT = (size_t)GDP_WY_C  * GDP_WY_M;  // 3072  (12 KB)
    const size_t e_F   = (size_t)GDP_WY_DK * GDP_WY_DK; // 16384 (64 KB)
    const size_t e_dS  = (size_t)GDP_WY_DV * GDP_WY_DK; // 8192  (32 KB)
    const size_t e_Oh  = (size_t)GDP_WY_C  * GDP_WY_DV; // 2048  (8 KB)
    const size_t e_G   = (size_t)GDP_WY_C;              // 32
    const size_t e_b   = (size_t)GDP_WY_M;              // 96
    const size_t bytes_per_ch = (e_K + e_Q + e_Wh + e_Uh + e_KKT + e_QKT + e_F + e_dS + e_Oh + e_G + e_b) * sizeof(float);
    const size_t bytes_per_chunk = (size_t)H * bytes_per_ch + 16u * 256u; // slack for 256B alignment
    const int n_chunks_tot = (T + GDP_WY_C - 1) / GDP_WY_C;
    if (wy_scratch_bytes < bytes_per_chunk) return false;
    int nc_tile = (int)(wy_scratch_bytes / bytes_per_chunk);
    if (nc_tile > n_chunks_tot) nc_tile = n_chunks_tot;
    if (nc_tile > 16) nc_tile = 16;
    if (nc_tile < 1) return false;

    const size_t B_max = (size_t)nc_tile * H;
    uint8_t* ptr = reinterpret_cast<uint8_t*>(wy_scratch);
    auto take = [&](size_t elems) -> float* {
        float* r = reinterpret_cast<float*>(ptr);
        ptr += align256(elems * sizeof(float));
        return r;
    };
    float* K_all   = take(B_max * e_K);
    float* Q_all   = take(B_max * e_Q);
    float* Wh_all  = take(B_max * e_Wh);
    float* Uh_all  = take(B_max * e_Uh);
    float* KKT_all = take(B_max * e_KKT);
    float* QKT_all = take(B_max * e_QKT);
    float* F_all   = take(B_max * e_F);
    float* dS_all  = take(B_max * e_dS);
    float* Oh_all  = take(B_max * e_Oh);
    float* G_all   = take(B_max * e_G);
    float* b_all   = take(B_max * e_b);
    if ((size_t)(ptr - reinterpret_cast<uint8_t*>(wy_scratch)) > wy_scratch_bytes) return false;

    cublasSetStream(cublas, stream);
    const float one = 1.0f, zero = 0.0f, neg1 = -1.0f;
    const int dk = GDP_WY_DK, dv = GDP_WY_DV, C = GDP_WY_C, M = GDP_WY_M;

    for (int ci0 = 0; ci0 < n_chunks_tot; ci0 += nc_tile) {
        const int nc = std::min(nc_tile, n_chunks_tot - ci0);
        const int B  = nc * H;
        const int t_tile0 = ci0 * GDP_WY_C;

        // 1. Prep K, Q, G, beta for all B = nc * H chunks in parallel
        k_gdp_wy_prep_kqgb<<<dim3(GDP_WY_C, B), 128, 0, stream>>>(
            q, k, dec, bet, A_log, dt_bias, K_all, Q_all, G_all, b_all, t_tile0, T, H, dlb);

        // 2. KKT = K @ K^T [M, M] and QKT = Q @ K^T [C, M] (row-major <-> col-major)
        cublasSgemmStridedBatched(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, M, dk,
            &one, K_all, dk, e_K, K_all, dk, e_K, &zero, KKT_all, M, e_KKT, B);
        cublasSgemmStridedBatched(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, C, dk,
            &one, K_all, dk, e_K, Q_all, dk, e_Q, &zero, QKT_all, M, e_QKT, B);

        // 3. Build A, M_attn, W_hat(rhs), U_hat(rhs), K_tilde, Q_tilde, F = exp(G_last)*I
        k_gdp_wy_build_A_rhs<<<B, 256, 0, stream>>>(
            v, K_all, Q_all, Wh_all, Uh_all, KKT_all, QKT_all, F_all, G_all, b_all, t_tile0, T, H);

        // 4. Forward substitution (I + A) [W_hat, U_hat] = [W, B*V] (3 CTAs/chunk, 24 KB smem)
        k_gdp_wy_trsm_col64<<<dim3(B, 3), 64, 0, stream>>>(KKT_all, Wh_all, Uh_all);

        // 5. Parallel chunk operators: F, dS, Q_tilde, O_hat
        // F^T = F^T - K_tilde^T @ W_hat
        cublasSgemmStridedBatched(cublas, CUBLAS_OP_N, CUBLAS_OP_T, dk, dk, M,
            &neg1, K_all, dk, e_K, Wh_all, dk, e_Wh, &one, F_all, dk, e_F, B);
        // dS^T = K_tilde^T @ U_hat
        cublasSgemmStridedBatched(cublas, CUBLAS_OP_N, CUBLAS_OP_T, dk, dv, M,
            &one, K_all, dk, e_K, Uh_all, dv, e_Uh, &zero, dS_all, dk, e_dS, B);
        // Q_tilde^T = Q_tilde^T - W_hat^T @ M_attn^T
        cublasSgemmStridedBatched(cublas, CUBLAS_OP_N, CUBLAS_OP_N, dk, C, M,
            &neg1, Wh_all, dk, e_Wh, QKT_all, M, e_QKT, &one, Q_all, dk, e_Q, B);
        // O_hat^T = U_hat^T @ M_attn^T
        cublasSgemmStridedBatched(cublas, CUBLAS_OP_N, CUBLAS_OP_N, dv, C, M,
            &one, Uh_all, dv, e_Uh, QKT_all, M, e_QKT, &zero, Oh_all, dv, e_Oh, B);

        // 6. Sequential chunk scan over nc chunks (all H heads batched per step!)
        const float* S_cur = ssm_state;
        for (int ci = 0; ci < nc; ++ci) {
            const size_t base = (size_t)ci * H;
            // O_c^T = O_hat_c^T + S_cur @ Q_tilde_c^T (in-place into Oh_all)
            cublasSgemmStridedBatched(cublas, CUBLAS_OP_T, CUBLAS_OP_N, dv, C, dk,
                &one, S_cur, dk, e_dS,
                Q_all + base * e_Q, dk, e_Q,
                &one, Oh_all + base * e_Oh, dv, e_Oh, H);
            // S_next^T = dS_c^T + F_c^T @ S_cur^T (in-place into dS_all[ci])
            float* S_next = dS_all + base * e_dS;
            cublasSgemmStridedBatched(cublas, CUBLAS_OP_N, CUBLAS_OP_N, dk, dv, dk,
                &one, F_all + base * e_F, dk, e_F,
                S_cur, dk, e_dS,
                &one, S_next, dk, e_dS, H);
            S_cur = S_next;
        }
        cudaMemcpyAsync(ssm_state, S_cur, (size_t)H * e_dS * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream);

        // 7. Convert O_all [nc, H, C, dv] -> out [T, H, dv] BF16
        const int64_t tot_o = (int64_t)nc * H * GDP_WY_C * GDP_WY_DV;
        k_gdp_wy_store_out<<<(int)((tot_o + 255) / 256), 256, 0, stream>>>(
            Oh_all, out, t_tile0, T, H, nc);
    }
    return true;
}

void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound, cudaStream_t stream,
                       float* ssm_hist, bool neg_exp_a_prebaked, bool hh_outer,
                       cublasHandle_t cublas, void* wy_scratch, size_t wy_scratch_bytes,
                       float* ssm_alt, float* ssm_delta) {
    (void)cublas;
    static const bool gdp_pf_r2 = [] {
        const char* v = std::getenv("STRATA_NC_GDP_PF_R2");
        return v ? (std::atoi(v) != 0) : true;
    }();
    static const bool gdp_pf_wy = [] {
        const char* v = std::getenv("STRATA_NC_GDP_PF_WY");
        return v ? (std::atoi(v) != 0) : false; // off until A/B + exact/needle verified
    }();
    static const bool gdp_pf_h2 = [] {
        const char* v = std::getenv("STRATA_NC_GDP_PF_H2");
        return v ? (std::atoi(v) != 0) : false;
    }();
    if (gdp_pf_wy && !gdp_pf_h2 && T >= 32 && dk == 128 && dv == 64 && n_hh == 3 &&
        ssm_hist == nullptr && hh_outer && neg_exp_a_prebaked && cublas && wy_scratch) {
        if (nc_gdp_recurrence_wy_fp32(cublas, q, k, v, decay_raw, beta_raw,
                                      A_log, dt_bias, ssm_state, out,
                                      T, n_heads, decay_lower_bound,
                                      wy_scratch, wy_scratch_bytes, stream)) {
            return;
        }
    }
    if (gdp_pf_h2 && T >= 32 && dk == 128 && dv == 64 && n_hh == 3 && ssm_hist == nullptr &&
        hh_outer && neg_exp_a_prebaked) {
        k_gdp_recurrence_pf_h2_r2_w16<32><<<dim3(n_heads, 2), 512, 0, stream>>>(
            q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out,
            T, n_heads, decay_lower_bound);
        return;
    }
    static const int gdp_pf_split = [] {
        const char* v = std::getenv("STRATA_NC_GDP_PF_SPLIT");
        if (!v || !*v) return 4;
        int s = std::atoi(v);
        return (s == 2 || s == 4) ? s : 4;
    }();
    if (gdp_pf_r2 && T >= 32 && dk == 128 && dv == 64 && n_hh == 3 && ssm_hist == nullptr &&
        hh_outer && neg_exp_a_prebaked) {
        static const int gdp_pf_ts16 = [] {
            const char* v = std::getenv("STRATA_NC_GDP_PF_TS16");
            return v ? (std::atoi(v) != 0 ? 1 : 0) : 1;
        }();
        static const int gdp_pf_wpb32 = [] {
            const char* v = std::getenv("STRATA_NC_GDP_PF_WPB32");
            return v ? (std::atoi(v) != 0 ? 1 : 0) : 0;
        }();
        if (gdp_pf_split == 4) {
            if (gdp_pf_ts16) {
                k_gdp_recurrence_pf_ilp_split<2, 8, 16><<<dim3(n_heads, 4), 256, 0, stream>>>(
                    q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out,
                    T, n_heads, decay_lower_bound);
            } else {
                k_gdp_recurrence_pf_ilp_split<2, 8, 8><<<dim3(n_heads, 4), 256, 0, stream>>>(
                    q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out,
                    T, n_heads, decay_lower_bound);
            }
        } else if (gdp_pf_wpb32) {
            k_gdp_recurrence_pf_ilp_split2_t<1, 32, 8><<<dim3(n_heads, 2), 1024, 0, stream>>>(
                q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out,
                T, n_heads, decay_lower_bound);
        } else if (gdp_pf_ts16) {
            k_gdp_recurrence_pf_ilp_split2_t<2, 16, 16><<<dim3(n_heads, 2), 512, 0, stream>>>(
                q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out,
                T, n_heads, decay_lower_bound);
        } else {
            k_gdp_recurrence_pf_ilp_r2_w16_ts8<<<dim3(n_heads, 2), 512, 0, stream>>>(
                q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out,
                T, n_heads, decay_lower_bound);
        }
        return;
    }
    if (T >= 32 && dk == 128 && dv == 64 && n_hh == 3 && ssm_hist == nullptr && wy_scratch != nullptr) {
        const size_t per_t_bytes = (size_t)n_heads * (3 * 128 + 128 + 1 + 3) * sizeof(float);
        const int max_t = (int)(wy_scratch_bytes / per_t_bytes);
        const int T_TILE = std::min(256, max_t);
        if (T_TILE >= 32) {
            float* p = reinterpret_cast<float*>(wy_scratch);
            for (int t0 = 0; t0 < T; t0 += T_TILE) {
                const int nt = std::min(T_TILE, T - t0);
                float* k_hat_buf = p;
                float* q_hat_buf = k_hat_buf + (size_t)nt * n_heads * 3 * 128;
                float* decay_buf = q_hat_buf + (size_t)nt * n_heads * 128;
                float* beta_buf  = decay_buf + (size_t)nt * n_heads;

                k_gdp_prep_kqdb<<<dim3(nt, n_heads), 128, 0, stream>>>(
                    q, k, decay_raw, beta_raw, A_log, dt_bias,
                    k_hat_buf, q_hat_buf, decay_buf, beta_buf,
                    t0, n_heads, decay_lower_bound, neg_exp_a_prebaked, hh_outer);

                k_gdp_recurrence_warp128<<<dim3(n_heads, dv / 4), 128, 0, stream>>>(
                    k_hat_buf, q_hat_buf, decay_buf, beta_buf, v,
                    ssm_state, out, t0, nt, n_heads, hh_outer);
            }
            return;
        }
    }
    (void)dk;
    static const bool gdp_warp_on = [] {
        const char* v = std::getenv("STRATA_NC_GDP_WARP");
        return v ? (std::atoi(v) != 0) : true;
    }();
    static const bool gdp_coop_t = [] {
        const char* v = std::getenv("STRATA_NC_GDP_COOP_T");
        return v ? (std::atoi(v) != 0) : true;
    }();
    if (gdp_coop_t && dk == 128 && dv == 64 && n_hh == 3 && hh_outer && neg_exp_a_prebaked && (T >= 2 && T <= 6)) {
        static const bool gdp_coop_sv = [] {
            const char* v = std::getenv("STRATA_NC_GDP_COOP_SV");
            return v ? (std::atoi(v) != 0) : true;
        }();
        dim3 cg(n_heads, 2);
        auto go_coop = [&]<bool PV>() {
            if constexpr (PV) {
                if (ssm_alt != nullptr) {
                    if (T == 2) k_gdp_rec_coop_tx<16, 2, 2, false, true, true><<<cg, 512, 0, stream>>>(q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, n_heads, decay_lower_bound, nullptr, ssm_alt, nullptr);
                    else if (T == 3) k_gdp_rec_coop_tx<16, 2, 3, false, true, true><<<cg, 512, 0, stream>>>(q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, n_heads, decay_lower_bound, nullptr, ssm_alt, ssm_delta);
                    else if (T == 4) k_gdp_rec_coop_tx<16, 2, 4, false, true, true><<<cg, 512, 0, stream>>>(q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, n_heads, decay_lower_bound, nullptr, ssm_alt, ssm_delta);
                    else if (T == 5) k_gdp_rec_coop_tx<16, 2, 5, false, true, true><<<cg, 512, 0, stream>>>(q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, n_heads, decay_lower_bound, nullptr, ssm_alt, ssm_delta);
                    else k_gdp_rec_coop_tx<16, 2, 6, false, true, true><<<cg, 512, 0, stream>>>(q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, n_heads, decay_lower_bound, nullptr, ssm_alt, ssm_delta);
                    return;
                }
            }
            if (ssm_hist != nullptr) {
                if (T == 2) k_gdp_rec_coop_tx<16, 2, 2, true, PV, false><<<cg, 512, 0, stream>>>(q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, n_heads, decay_lower_bound, ssm_hist);
                else if (T == 3) k_gdp_rec_coop_tx<16, 2, 3, true, PV, false><<<cg, 512, 0, stream>>>(q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, n_heads, decay_lower_bound, ssm_hist);
                else if (T == 4) k_gdp_rec_coop_tx<16, 2, 4, true, PV, false><<<cg, 512, 0, stream>>>(q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, n_heads, decay_lower_bound, ssm_hist);
                else if (T == 5) k_gdp_rec_coop_tx<16, 2, 5, true, PV, false><<<cg, 512, 0, stream>>>(q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, n_heads, decay_lower_bound, ssm_hist);
                else k_gdp_rec_coop_tx<16, 2, 6, true, PV, false><<<cg, 512, 0, stream>>>(q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, n_heads, decay_lower_bound, ssm_hist);
            } else {
                if (T == 2) k_gdp_rec_coop_tx<16, 2, 2, false, PV, false><<<cg, 512, 0, stream>>>(q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, n_heads, decay_lower_bound, nullptr);
                else if (T == 3) k_gdp_rec_coop_tx<16, 2, 3, false, PV, false><<<cg, 512, 0, stream>>>(q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, n_heads, decay_lower_bound, nullptr);
                else if (T == 4) k_gdp_rec_coop_tx<16, 2, 4, false, PV, false><<<cg, 512, 0, stream>>>(q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, n_heads, decay_lower_bound, nullptr);
                else if (T == 5) k_gdp_rec_coop_tx<16, 2, 5, false, PV, false><<<cg, 512, 0, stream>>>(q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, n_heads, decay_lower_bound, nullptr);
                else k_gdp_rec_coop_tx<16, 2, 6, false, PV, false><<<cg, 512, 0, stream>>>(q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, n_heads, decay_lower_bound, nullptr);
            }
        };
        if (gdp_coop_sv || ssm_alt != nullptr) go_coop.template operator()<true>();
        else             go_coop.template operator()<false>();
        return;
    }
    if (gdp_warp_on && dk == 128 && dv == 64 && hh_outer && neg_exp_a_prebaked && T >= 1) {
        dim3 wg(n_heads, dv / 4);
        k_gdp_recurrence_warp_cs_f4<<<wg, 128, 0, stream>>>(
            q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out,
            T, n_heads, n_hh, decay_lower_bound, ssm_hist);
        return;
    }
    dim3 grid(n_heads, dv / 8);
    k_gdp_recurrence_128x8<<<grid, 128, 0, stream>>>(
        q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, T, n_heads, n_hh,
        decay_lower_bound, ssm_hist, neg_exp_a_prebaked, hh_outer);
}

__global__ void k_gdp_o_norm_gated(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ z,
                                   const __nv_bfloat16* __restrict__ w,
                                   __nv_bfloat16* __restrict__ out,
                                   int n_heads, int dv, float eps,
                                   uint8_t* __restrict__ out_act_q8, int K_tot, size_t cs, size_t dsz) {
    int th  = blockIdx.x;
    int t   = th / n_heads;
    int h   = th % n_heads;
    int tid = threadIdx.x; // 0..63

    __shared__ float s_w[2];
    int64_t idx = (int64_t)th * dv + tid;
    float g = nc_bf16_to_f32_dev(x[idx]) * d_silu(nc_bf16_to_f32_dev(z[idx]));
    float sq = warp_reduce_sum(g * g);
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_w[0] + s_w[1]) / (float)dv + eps);
    float wt = nc_bf16_to_f32_dev(w[(int64_t)h * dv + tid]);
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(g * inv_rms * wt);
    out[idx] = ob;
    if (out_act_q8 != nullptr) {
        const int col = h * dv + tid;
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), col >> 5, tid & 31,
                              out_act_q8 + (size_t)t * cs, K_tot, dsz);
    }
}

// 1-warp (32 thr x 2 bf16, 0 __syncthreads(), 17 regs) gated o_norm for dv==64 (STRATA_NC_GDP_FUSE=1)
__global__ void __launch_bounds__(32)
k_gdp_o_norm_gated_w32(const __nv_bfloat16* __restrict__ x,
                       const __nv_bfloat16* __restrict__ z,
                       const __nv_bfloat16* __restrict__ w,
                       __nv_bfloat16* __restrict__ out,
                       int n_heads, float eps) {
    const int th = blockIdx.x;
    const int h = th % n_heads;
    const int lane = threadIdx.x;
    const uint32_t xv = __ldg(reinterpret_cast<const uint32_t*>(x) + th * 32 + lane);
    const uint32_t zv = __ldg(reinterpret_cast<const uint32_t*>(z) + th * 32 + lane);
    const uint32_t wv = __ldg(reinterpret_cast<const uint32_t*>(w) + h * 32 + lane);
    const float2 xf = nc_bf162_to_f32x2_dev(xv);
    const float2 zf = nc_bf162_to_f32x2_dev(zv);
    const float2 wf = nc_bf162_to_f32x2_dev(wv);
    const float g0 = xf.x * d_silu(zf.x);
    const float g1 = xf.y * d_silu(zf.y);
    const float sq = warp_reduce_sum(fmaf(g0, g0, g1 * g1));
    const float inv_rms = rsqrtf(sq * (1.0f / 64.0f) + eps);
    reinterpret_cast<uint32_t*>(out)[th * 32 + lane] =
        nc_f32x2_to_bf162_bits(g0 * inv_rms * wf.x, g1 * inv_rms * wf.y);
}

// K6-5 (STRATA_NC_GDP_ONORM_2D=1): 2D grid (n_heads, T) eliminates software % n_heads.
__global__ void __launch_bounds__(32)
k_gdp_o_norm_gated_w32_2d(const __nv_bfloat16* __restrict__ x,
                          const __nv_bfloat16* __restrict__ z,
                          const __nv_bfloat16* __restrict__ w,
                          __nv_bfloat16* __restrict__ out,
                          float eps) {
    const int h = blockIdx.x, n_heads = gridDim.x;
    const int th = blockIdx.y * n_heads + h;
    const int lane = threadIdx.x;
    const uint32_t xv = __ldg(reinterpret_cast<const uint32_t*>(x) + th * 32 + lane);
    const uint32_t zv = __ldg(reinterpret_cast<const uint32_t*>(z) + th * 32 + lane);
    const uint32_t wv = __ldg(reinterpret_cast<const uint32_t*>(w) + h * 32 + lane);
    const float2 xf = nc_bf162_to_f32x2_dev(xv);
    const float2 zf = nc_bf162_to_f32x2_dev(zv);
    const float2 wf = nc_bf162_to_f32x2_dev(wv);
    const float g0 = xf.x * d_silu(zf.x);
    const float g1 = xf.y * d_silu(zf.y);
    const float sq = warp_reduce_sum(fmaf(g0, g0, g1 * g1));
    const float inv_rms = rsqrtf(sq * (1.0f / 64.0f) + eps);
    reinterpret_cast<uint32_t*>(out)[th * 32 + lane] =
        nc_f32x2_to_bf162_bits(g0 * inv_rms * wf.x, g1 * inv_rms * wf.y);
}

void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z,
                         const __nv_bfloat16* w, __nv_bfloat16* out,
                         int T, int n_heads, int head_v_dim, float eps, cudaStream_t stream,
                         uint8_t* out_act_q8) {
    const int K_tot = n_heads * head_v_dim;
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (head_v_dim & 31) == 0);
    if (nc_gdp_fuse_enabled() && !fuse_q8 && head_v_dim == 64 && T > 0) {
        static const bool onorm_2d = [] {
            const char* v = std::getenv("STRATA_NC_GDP_ONORM_2D");
            return v ? (std::atoi(v) != 0) : true;
        }();
        if (onorm_2d && T <= 65535 && n_heads <= 65535) {
            k_gdp_o_norm_gated_w32_2d<<<dim3(n_heads, T), 32, 0, stream>>>(x, z, w, out, eps);
        } else {
            k_gdp_o_norm_gated_w32<<<T * n_heads, 32, 0, stream>>>(x, z, w, out, n_heads, eps);
        }
        return;
    }
    k_gdp_o_norm_gated<<<T * n_heads, head_v_dim, 0, stream>>>(
        x, z, w, out, n_heads, head_v_dim, eps,
        fuse_q8 ? out_act_q8 : nullptr, K_tot,
        fuse_q8 ? nc_act_img_col_bytes(K_tot) : 0, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
}

// ============================================================================
// 5. DSA Lightning Indexer + Sparse/Full MQA Attention (NoPE, KV=1, D=256)
// ============================================================================
__global__ void k_kv_cache_append(const __nv_bfloat16* __restrict__ k,
                                  const __nv_bfloat16* __restrict__ v,
                                  __nv_bfloat16* __restrict__ k_cache,
                                  __nv_bfloat16* __restrict__ v_cache,
                                  int pos_start, int T, int D, int ring_cap) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    int row = pos_start + t;
    if (ring_cap > 0) row %= ring_cap;
    int64_t dst = (int64_t)row * D + d;
    k_cache[dst] = k[idx];
    v_cache[dst] = v[idx];
}

void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                        __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                        int pos_start, int T, int head_dim, cudaStream_t stream,
                        int ring_cap) {
    int64_t total = (int64_t)T * head_dim;
    k_kv_cache_append<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        k, v, k_cache, v_cache, pos_start, T, head_dim, ring_cap);
}

#include "nc_w4_dsa_fused_indexer.cuh"
static inline int nc_dsa_idx_pf_tile_env() {
    static const int t = [] {
        const char* v = std::getenv("STRATA_NC_DSA_IDX_PF_TILE");
        int x = (v && *v) ? std::atoi(v) : 32;
        return (x >= 64) ? 64 : 32;
    }();
    return t;
}
__device__ __forceinline__ float2 nc_ik2_to_f32x2_dev(uint32_t pair_bits, bool is_f16) {
    if (is_f16) {
        __half2 h2;
        memcpy(&h2, &pair_bits, 4);
        return __half22float2(h2);
    }
    return nc_bf162_to_f32x2_dev(pair_bits);
}

__global__ void k_idx_k_cache_append(const __nv_bfloat16* __restrict__ k_idx,
                                     __nv_bfloat16* __restrict__ idx_k_cache,
                                     int pos_start, int T, int D, int ring_cap, bool idx_k_fp16) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    int row = pos_start + t;
    if (ring_cap > 0) row %= ring_cap;
    if (idx_k_fp16) {
        reinterpret_cast<__half*>(idx_k_cache)[(int64_t)row * D + d] =
            strata::nemochonk::w4::w4_f32_to_f16_clamped(nc_bf16_to_f32_dev(k_idx[idx]));
    } else {
        idx_k_cache[(int64_t)row * D + d] = k_idx[idx];
    }
}

void nc_idx_k_cache_append(const __nv_bfloat16* k_idx, __nv_bfloat16* idx_k_cache,
                           int pos_start, int T, int idx_dim, cudaStream_t stream,
                           int ring_cap) {
    int64_t total = (int64_t)T * idx_dim;
    k_idx_k_cache_append<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        k_idx, idx_k_cache, pos_start, T, idx_dim, ring_cap, strata::nemochonk::w4::env_idx_k_fp16());
}

// 1-CTA-per-token fused DSA store:
// Replaces split_5 + kv_cache_append + idx_k_layernorm + idx_k_cache_append (4 launches -> 1, or 3 -> 1).
// Exact floating-point reduction order parity with k_layernorm_bf16 (256 threads, 8 warps, s_sum/s_sq).
template <bool FUSED_IN, bool IDX_K_LE_256>
__global__ void __launch_bounds__(256)
k_dsa_kv_idx_store_fused(const __nv_bfloat16* __restrict__ fused_in,
                         const __nv_bfloat16* __restrict__ p_k,
                         const __nv_bfloat16* __restrict__ p_v,
                         const __nv_bfloat16* __restrict__ p_ik,
                         __nv_bfloat16* __restrict__ o_q, int q_d8,
                         __nv_bfloat16* __restrict__ k_cache,
                         __nv_bfloat16* __restrict__ v_cache, int kv_d8,
                         const __nv_bfloat16* __restrict__ norm_w,
                         const __nv_bfloat16* __restrict__ norm_b,
                         __nv_bfloat16* __restrict__ idx_k_cache, int ik_dim,
                         __nv_bfloat16* __restrict__ o_iw, int iw_d8,
                         float eps, int pos_start, const int32_t* __restrict__ d_pos_start,
                         int ring_cap, bool idx_k_fp16) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int p0 = d_pos_start ? __ldg(d_pos_start) : pos_start;
    int row = p0 + t;
    if (ring_cap > 0) row %= ring_cap;

    const int ik_d8 = ik_dim >> 3;
    const int row_d8 = q_d8 + kv_d8 + kv_d8 + ik_d8 + iw_d8;
    const uint4* f_row = FUSED_IN
        ? (reinterpret_cast<const uint4*>(fused_in) + (int64_t)t * row_d8)
        : nullptr;

    // 1. Optional idx_k LayerNorm -> idx_k_cache[row] (exact parity with k_layernorm_bf16).
    if (idx_k_cache != nullptr) {
        __shared__ float s_sum[8];
        __shared__ float s_sq[8];
        const __nv_bfloat16* ik_row = FUSED_IN
            ? reinterpret_cast<const __nv_bfloat16*>(f_row + q_d8 + kv_d8 + kv_d8)
            : (p_ik + (int64_t)t * ik_dim);
        float sum = 0.0f, sumsq = 0.0f;
        float xv_cached = 0.0f;
        if constexpr (IDX_K_LE_256) {
            if (tid < ik_dim) {
                xv_cached = nc_bf16_to_f32_dev(__ldg(ik_row + tid));
                sum = xv_cached;
                sumsq = xv_cached * xv_cached;
            }
        } else {
            for (int h = tid; h < ik_dim; h += 256) {
                float x = nc_bf16_to_f32_dev(__ldg(ik_row + h));
                sum += x;
                sumsq = fmaf(x, x, sumsq);
            }
        }
        sum = warp_reduce_sum(sum);
        sumsq = warp_reduce_sum(sumsq);
        const int lane = tid & 31;
        const int wid  = tid >> 5;
        if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sumsq; }
        __syncthreads();
        float ts = (tid < 8) ? s_sum[tid] : 0.0f;
        float tq = (tid < 8) ? s_sq[tid] : 0.0f;
        if (wid == 0) { ts = warp_reduce_sum(ts); tq = warp_reduce_sum(tq); }
        if (tid == 0) {
            float mean = ts / (float)ik_dim;
            float var = fmaxf(0.0f, tq / (float)ik_dim - mean * mean);
            s_sum[0] = mean;
            s_sq[0]  = rsqrtf(var + eps);
        }
        __syncthreads();
        const float mean = s_sum[0];
        const float inv_std = s_sq[0];
        __nv_bfloat16* ik_dst = idx_k_cache + (int64_t)row * ik_dim;
        if constexpr (IDX_K_LE_256) {
            if (tid < ik_dim) {
                float x = (xv_cached - mean) * inv_std;
                float y = fmaf(x, nc_bf16_to_f32_dev(__ldg(norm_w + tid)),
                               nc_bf16_to_f32_dev(__ldg(norm_b + tid)));
                if (idx_k_fp16) reinterpret_cast<__half*>(ik_dst)[tid] = strata::nemochonk::w4::w4_f32_to_f16_clamped(y);
                else            ik_dst[tid] = nc_f32_to_bf16_dev(y);
            }
        } else {
            for (int h = tid; h < ik_dim; h += 256) {
                float x = (nc_bf16_to_f32_dev(__ldg(ik_row + h)) - mean) * inv_std;
                float y = fmaf(x, nc_bf16_to_f32_dev(__ldg(norm_w + h)),
                               nc_bf16_to_f32_dev(__ldg(norm_b + h)));
                if (idx_k_fp16) reinterpret_cast<__half*>(ik_dst)[h] = strata::nemochonk::w4::w4_f32_to_f16_clamped(y);
                else            ik_dst[h] = nc_f32_to_bf16_dev(y);
            }
        }
    }

    // 2. Vectorized uint4 copy of K -> k_cache[row], V -> v_cache[row], and (if fused & needed) Q/idx_w.
    uint4* kc_dst = reinterpret_cast<uint4*>(k_cache) + (int64_t)row * kv_d8;
    uint4* vc_dst = reinterpret_cast<uint4*>(v_cache) + (int64_t)row * kv_d8;
    if constexpr (FUSED_IN) {
        const uint4* q_src  = f_row;
        const uint4* k_src  = q_src + q_d8;
        const uint4* v_src  = k_src + kv_d8;
        const uint4* iw_src = v_src + kv_d8 + ik_d8;
        const bool copy_q  = (o_q != nullptr);
        const bool copy_iw = (o_iw != nullptr && iw_d8 > 0);
        const int n_q  = copy_q ? q_d8 : 0;
        const int n_iw = copy_iw ? iw_d8 : 0;
        const int tot  = n_q + kv_d8 + kv_d8 + n_iw;
        uint4* q_dst  = copy_q  ? (reinterpret_cast<uint4*>(o_q)  + (int64_t)t * q_d8)  : nullptr;
        uint4* iw_dst = copy_iw ? (reinterpret_cast<uint4*>(o_iw) + (int64_t)t * iw_d8) : nullptr;
        for (int c = tid; c < tot; c += 256) {
            int r = c;
            if (copy_q) {
                if (r < q_d8) { q_dst[r] = __ldg(q_src + r); continue; }
                r -= q_d8;
            }
            if (r < kv_d8) { kc_dst[r] = __ldg(k_src + r); continue; }
            r -= kv_d8;
            if (r < kv_d8) { vc_dst[r] = __ldg(v_src + r); continue; }
            r -= kv_d8;
            iw_dst[r] = __ldg(iw_src + r);
        }
    } else {
        const uint4* k_src = reinterpret_cast<const uint4*>(p_k) + (int64_t)t * kv_d8;
        const uint4* v_src = reinterpret_cast<const uint4*>(p_v) + (int64_t)t * kv_d8;
        for (int c = tid; c < kv_d8; c += 256) {
            kc_dst[c] = __ldg(k_src + c);
            vc_dst[c] = __ldg(v_src + c);
        }
    }
}

bool nc_dsa_kv_idx_store_fused(const __nv_bfloat16* fused_in,
                               const __nv_bfloat16* p_k,
                               const __nv_bfloat16* p_v,
                               const __nv_bfloat16* p_ik,
                               __nv_bfloat16* o_q, int q_dim,
                               __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, int kv_dim,
                               const __nv_bfloat16* idx_k_norm_w, const __nv_bfloat16* idx_k_norm_b,
                               __nv_bfloat16* idx_k_cache, int idx_k_dim,
                               __nv_bfloat16* o_iw, int idx_w_dim,
                               float eps, int pos_start, const int32_t* d_pos_start,
                               int T, int ring_cap, cudaStream_t stream) {
    if (T <= 0 || T > 65535) return false;
    if ((kv_dim & 7) != 0) return false;
    if ((((uintptr_t)k_cache | (uintptr_t)v_cache) & 15u) != 0u) return false;
    if (idx_k_cache != nullptr && idx_k_dim <= 0) return false;

    if (fused_in != nullptr) {
        if (((q_dim | kv_dim | idx_k_dim | idx_w_dim) & 7) != 0) return false;
        uintptr_t align = (uintptr_t)fused_in;
        if (o_q) align |= (uintptr_t)o_q;
        if (o_iw) align |= (uintptr_t)o_iw;
        if ((align & 15u) != 0u) return false;
        if (idx_k_cache == nullptr || idx_k_dim <= 256) {
            k_dsa_kv_idx_store_fused<true, true><<<T, 256, 0, stream>>>(
                fused_in, nullptr, nullptr, nullptr,
                o_q, q_dim >> 3, k_cache, v_cache, kv_dim >> 3,
                idx_k_norm_w, idx_k_norm_b, idx_k_cache, idx_k_dim,
                o_iw, idx_w_dim >> 3, eps, pos_start, d_pos_start, ring_cap, strata::nemochonk::w4::env_idx_k_fp16());
        } else {
            k_dsa_kv_idx_store_fused<true, false><<<T, 256, 0, stream>>>(
                fused_in, nullptr, nullptr, nullptr,
                o_q, q_dim >> 3, k_cache, v_cache, kv_dim >> 3,
                idx_k_norm_w, idx_k_norm_b, idx_k_cache, idx_k_dim,
                o_iw, idx_w_dim >> 3, eps, pos_start, d_pos_start, ring_cap, strata::nemochonk::w4::env_idx_k_fp16());
        }
        return true;
    }

    if ((((uintptr_t)p_k | (uintptr_t)p_v) & 15u) != 0u) return false;
    if (idx_k_cache == nullptr || idx_k_dim <= 256) {
        k_dsa_kv_idx_store_fused<false, true><<<T, 256, 0, stream>>>(
            nullptr, p_k, p_v, p_ik,
            nullptr, 0, k_cache, v_cache, kv_dim >> 3,
            idx_k_norm_w, idx_k_norm_b, idx_k_cache, idx_k_dim,
            nullptr, 0, eps, pos_start, d_pos_start, ring_cap, strata::nemochonk::w4::env_idx_k_fp16());
    } else {
        k_dsa_kv_idx_store_fused<false, false><<<T, 256, 0, stream>>>(
            nullptr, p_k, p_v, p_ik,
            nullptr, 0, k_cache, v_cache, kv_dim >> 3,
            idx_k_norm_w, idx_k_norm_b, idx_k_cache, idx_k_dim,
            nullptr, 0, eps, pos_start, d_pos_start, ring_cap, strata::nemochonk::w4::env_idx_k_fp16());
    }
    return true;
}

// Vectorized 128-bit LDG.E.128 DSA Lightning Indexer scorer (8 keys/block, shared Q_idx, ~850 GB/s at 256K!)
__global__ void __launch_bounds__(128, 4)
k_dsa_indexer_scores_vec(const __nv_bfloat16* __restrict__ q_idx,
                         const __nv_bfloat16* __restrict__ w_idx,
                         const __nv_bfloat16* __restrict__ idx_k_cache,
                         float* __restrict__ scores,
                         int pos_start, int score_stride, int idx_heads, float w_scale,
                         bool idx_k_fp16 = false) {
    const int t = blockIdx.y;
    const int q_pos = pos_start + t;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;     // 0..7 (8 keys per 128-thread block)
    const int slane = tid & 15;  // 0..15 (16 lanes x 8 BF16s = 128 dims)

    __shared__ uint4 s_q[8][16];
    __shared__ float s_w[8];

    const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;
    const int nq_vecs = idx_heads * 16;
    if (tid < nq_vecs) {
        const int h = tid >> 4;
        const int v = tid & 15;
        s_q[h][v] = __ldg(reinterpret_cast<const uint4*>(q_tok + (int64_t)h * 128) + v);
    }
    if (tid < idx_heads) {
        s_w[tid] = nc_bf16_to_f32_dev(w_tok[tid]) * w_scale;
    }
    __syncthreads();

    const int j = blockIdx.x * 8 + hw;
    const bool valid = (j <= q_pos);
    const uint4 kb = valid
        ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)j * 128) + slane)
        : make_uint4(0u, 0u, 0u, 0u);
    const float2 k01 = nc_ik2_to_f32x2_dev(kb.x, idx_k_fp16);
    const float2 k23 = nc_ik2_to_f32x2_dev(kb.y, idx_k_fp16);
    const float2 k45 = nc_ik2_to_f32x2_dev(kb.z, idx_k_fp16);
    const float2 k67 = nc_ik2_to_f32x2_dev(kb.w, idx_k_fp16);

    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const uint4 qb = s_q[h][slane];
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
        const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
        const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
        float dot = q01.x * k01.x + q01.y * k01.y
                  + q23.x * k23.x + q23.y * k23.y
                  + q45.x * k45.x + q45.y * k45.y
                  + q67.x * k67.x + q67.y * k67.y;
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (slane == 0) {
            total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
    }
    if (valid && slane == 0) {
        scores[(int64_t)t * score_stride + j] = total;
    }
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ void d_dsa_radix_topk_len_body(
    const float* __restrict__ scores, int score_stride,
    int32_t* __restrict__ topk_out,
    int kv_len, int topk) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    int32_t* dst = topk_out + (int64_t)t * topk;

    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += blockDim.x) dst[i] = (i < kv_len) ? i : -1;
        return;
    }

    const float* s_row = scores + (int64_t)t * score_stride;
    if (kv_len > 4096) {
        __shared__ uint32_t hist11[2048];
        __shared__ uint32_t s_grp[256];
        __shared__ int32_t  s_cand[2048];
        __shared__ uint32_t s_meta[4]; // 0: bound_bin, 1: rem, 2: write_cnt, 3: cand_cnt

        for (int b = tid; b < 2048; b += blockDim.x) hist11[b] = 0;
        __syncthreads();
        for (int j = tid; j < kv_len; j += blockDim.x) {
            uint32_t bin = float_to_ordered_u32(__ldg(s_row + j)) >> 21;
            atomicAdd(&hist11[bin], 1u);
        }
        __syncthreads();

        const int b_hi = 2047 - tid * 8;
        uint32_t gsum = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) gsum += hist11[b_hi - k];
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
                        uint32_t c = hist11[bh - k];
                        if (c >= rem) { chosen = (uint32_t)(bh - k); break; }
                        rem -= c;
                    }
                    break;
                }
                rem -= gs;
            }
            s_meta[0] = chosen;
            s_meta[1] = rem;
            s_meta[2] = 0;
            s_meta[3] = 0;
        }
        __syncthreads();

        const uint32_t bound_bin = s_meta[0];
        for (int j = tid; j < kv_len; j += blockDim.x) {
            uint32_t bin = float_to_ordered_u32(__ldg(s_row + j)) >> 21;
            if (bin > bound_bin) {
                uint32_t pos = atomicAdd(&s_meta[2], 1u);
                if ((int)pos < topk) dst[pos] = j;
            } else if (bin == bound_bin) {
                uint32_t cpos = atomicAdd(&s_meta[3], 1u);
                if (cpos < 2048u) s_cand[cpos] = j;
            }
        }
        __syncthreads();

        const uint32_t n_cand = s_meta[3];
        if (n_cand <= 2048u) {
            if (s_meta[1] == 0 || n_cand == 0 || (int)s_meta[2] >= topk) return;
            __shared__ uint32_t hist7[128];
            __shared__ uint32_t s_prefix7;
            __shared__ uint32_t s_rem7;
            if (tid == 0) {
                s_prefix7 = bound_bin << 21;
                s_rem7    = s_meta[1];
            }
            __syncthreads();
            #pragma unroll 1
            for (int p = 0; p < 3; ++p) {
                const int shift = 14 - p * 7;
                const uint32_t mask = ~0u << (shift + 7);
                if (tid < 128) hist7[tid] = 0;
                __syncthreads();
                const uint32_t pref = s_prefix7;
                for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
                    uint32_t key = float_to_ordered_u32(__ldg(s_row + s_cand[i]));
                    if ((key & mask) == pref) {
                        atomicAdd(&hist7[(key >> shift) & 0x7Fu], 1u);
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    uint32_t rem = s_rem7;
                    uint32_t chosen = 0;
                    for (int b = 127; b >= 0; --b) {
                        uint32_t c = hist7[b];
                        if (c >= rem) { chosen = (uint32_t)b; break; }
                        rem -= c;
                    }
                    s_prefix7 = pref | (chosen << shift);
                    s_rem7 = rem;
                }
                __syncthreads();
            }
            const uint32_t thresh = s_prefix7;
            for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
                int32_t j = s_cand[i];
                if (float_to_ordered_u32(__ldg(s_row + j)) > thresh) {
                    uint32_t pos = atomicAdd(&s_meta[2], 1u);
                    if ((int)pos < topk) dst[pos] = j;
                }
            }
            __syncthreads();
            for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
                int32_t j = s_cand[i];
                if (float_to_ordered_u32(__ldg(s_row + j)) == thresh) {
                    uint32_t pos = atomicAdd(&s_meta[2], 1u);
                    if ((int)pos < topk) dst[pos] = j;
                }
            }
            return;
        }
    }

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_write_cnt;

    if (tid == 0) { s_prefix = 0; s_rem = (uint32_t)topk; s_write_cnt = 0; }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        uint32_t pref = s_prefix;
        uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int j = tid; j < kv_len; j += blockDim.x) {
            uint32_t key = float_to_ordered_u32(s_row[j]);
            if ((key & mask) == pref) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    for (int j = tid; j < kv_len; j += blockDim.x) {
        if (float_to_ordered_u32(s_row[j]) > thresh) {
            uint32_t pos = atomicAdd(&s_write_cnt, 1u);
            if ((int)pos < topk) dst[pos] = j;
        }
    }
    __syncthreads();
    for (int j = tid; j < kv_len; j += blockDim.x) {
        if (float_to_ordered_u32(s_row[j]) == thresh) {
            uint32_t pos = atomicAdd(&s_write_cnt, 1u);
            if ((int)pos < topk) dst[pos] = j;
        }
    }
}

__device__ __forceinline__ void d_dsa_radix_topk_body(
    const float* __restrict__ scores, int score_stride,
    int32_t* __restrict__ topk_out,
    int pos_start, int topk) {
    d_dsa_radix_topk_len_body(scores, score_stride, topk_out, pos_start + (int)blockIdx.x + 1, topk);
}

__global__ void k_dsa_radix_topk(const float* __restrict__ scores, int score_stride,
                                 int32_t* __restrict__ topk_out,
                                 int pos_start, int topk) {
    d_dsa_radix_topk_body(scores, score_stride, topk_out, pos_start, topk);
}

__global__ void k_dsa_radix_topk_ptr(const float* __restrict__ scores,
                                     const NcDsaMeta* __restrict__ d_meta,
                                     int32_t* __restrict__ topk_out,
                                     int topk) {
    const int pos_start = __ldg(&d_meta->pos_start);
    const int score_stride = __ldg(&d_meta->score_stride);
    d_dsa_radix_topk_body(scores, score_stride, topk_out, pos_start, topk);
}

// Multi-block 11-bit parallel radix Top-K for long-context decode (kv_len up to 262,144+ in ~20 us!)
// topk_scratch layout: [0..2047] g_hist, [2048..2051] g_meta {bound_bin, rem, out_cnt, cand_cnt}, [2052..] g_cand_idx
__global__ void __launch_bounds__(256, 2)
k_dsa_hist11(const float* __restrict__ scores, int kv_len, uint32_t* __restrict__ g_hist) {
    __shared__ uint32_t s_hist[2048];
    for (int b = threadIdx.x; b < 2048; b += blockDim.x) s_hist[b] = 0;
    __syncthreads();

    const int stride = gridDim.x * blockDim.x;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < kv_len; j += stride) {
        uint32_t bin = float_to_ordered_u32(__ldg(scores + j)) >> 21;
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    for (int b = threadIdx.x; b < 2048; b += blockDim.x) {
        uint32_t c = s_hist[b];
        if (c) atomicAdd(&g_hist[b], c);
    }
}

__global__ void __launch_bounds__(256, 2)
k_dsa_find_bin11(const uint32_t* __restrict__ g_hist, uint32_t* __restrict__ g_meta, int topk) {
    // 256-thread parallel coalesced load of 2048 bins (8 bins/thread, descending) -> ~2.5 us vs 62.5 us serial!
    __shared__ uint32_t s_h[2048];
    __shared__ uint32_t s_grp[256];
    const int tid = threadIdx.x;
    const uint4* g4 = reinterpret_cast<const uint4*>(g_hist);
    uint4* s4 = reinterpret_cast<uint4*>(s_h);
    s4[tid]       = __ldg(g4 + tid);
    s4[tid + 256] = __ldg(g4 + tid + 256);
    __syncthreads();

    // Group tid covers bins [2047 - tid*8 .. 2040 - tid*8] in descending order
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
        g_meta[2] = 0; // out_cnt
        g_meta[3] = 0; // cand_cnt
    }
}

__global__ void __launch_bounds__(256, 4)
k_dsa_emit11(const float* __restrict__ scores, int kv_len, int topk,
             uint32_t* __restrict__ g_meta, int32_t* __restrict__ topk_out, uint32_t* __restrict__ g_cand) {
    const uint32_t bound_bin = g_meta[0];
    const int stride = gridDim.x * blockDim.x;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < kv_len; j += stride) {
        uint32_t bin = float_to_ordered_u32(__ldg(scores + j)) >> 21;
        if (bin > bound_bin) {
            uint32_t pos = atomicAdd(&g_meta[2], 1u);
            if ((int)pos < topk) topk_out[pos] = j;
        } else if (bin == bound_bin) {
            uint32_t cpos = atomicAdd(&g_meta[3], 1u);
            g_cand[cpos] = (uint32_t)j;
        }
    }
}

__global__ void k_dsa_finish11(const float* __restrict__ scores, int topk,
                               uint32_t* __restrict__ g_meta, int32_t* __restrict__ topk_out,
                               const uint32_t* __restrict__ g_cand) {
    const int tid = threadIdx.x;
    const uint32_t bound_bin = g_meta[0];
    const uint32_t rem0      = g_meta[1];
    const uint32_t out_base  = g_meta[2];
    const uint32_t n_cand    = g_meta[3];
    if (rem0 == 0 || n_cand == 0 || (int)out_base >= topk) return;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_wcnt;

    if (tid == 0) {
        s_prefix = bound_bin << 21;
        s_rem    = rem0;
        s_wcnt   = out_base;
    }
    __syncthreads();

    // 3 radix passes covering remaining 21 bits: [20..14] (7b), [13..7] (7b), [6..0] (7b)
    #pragma unroll 1
    for (int p = 0; p < 3; ++p) {
        const int shift = 14 - p * 7;
        const uint32_t mask = ~0u << (shift + 7);
        if (tid < 128) hist[tid] = 0;
        __syncthreads();
        const uint32_t pref = s_prefix;
        for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
            uint32_t key = float_to_ordered_u32(__ldg(scores + g_cand[i]));
            if ((key & mask) == pref) {
                atomicAdd(&hist[(key >> shift) & 0x7Fu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0;
            for (int b = 127; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
        uint32_t j = g_cand[i];
        if (float_to_ordered_u32(__ldg(scores + j)) > thresh) {
            uint32_t pos = atomicAdd(&s_wcnt, 1u);
            if ((int)pos < topk) topk_out[pos] = (int32_t)j;
        }
    }
    __syncthreads();
    for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
        uint32_t j = g_cand[i];
        if (float_to_ordered_u32(__ldg(scores + j)) == thresh) {
            uint32_t pos = atomicAdd(&s_wcnt, 1u);
            if ((int)pos < topk) topk_out[pos] = (int32_t)j;
        }
    }
}

// Fused multi-token LDG.E.128 DSA Lightning Indexer scorer for T=2..6: reads idx_k_cache ONCE!
template <int MT>
__global__ void __launch_bounds__(128, 4)
k_dsa_indexer_scores_vec_multi(const __nv_bfloat16* __restrict__ q_idx,
                               const __nv_bfloat16* __restrict__ w_idx,
                               const __nv_bfloat16* __restrict__ idx_k_cache,
                               float* __restrict__ scores,
                               int pos_start, int score_stride, int idx_heads, float w_scale,
                               bool idx_k_fp16 = false) {
    const int tid = threadIdx.x;
    const int hw = tid >> 4;     // 0..7 (8 keys per 128-thread block)
    const int slane = tid & 15;  // 0..15 (16 lanes x 8 BF16s = 128 dims)

    __shared__ uint4 s_q[MT][8][16];
    __shared__ float s_w[MT][8];

    const int nq_vecs = idx_heads * 16;
    #pragma unroll
    for (int t = 0; t < MT; ++t) {
        const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
        const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;
        if (tid < nq_vecs) {
            const int h = tid >> 4;
            const int v = tid & 15;
            s_q[t][h][v] = __ldg(reinterpret_cast<const uint4*>(q_tok + (int64_t)h * 128) + v);
        }
        if (tid < idx_heads) {
            s_w[t][tid] = nc_bf16_to_f32_dev(w_tok[tid]) * w_scale;
        }
    }
    __syncthreads();

    const int j = blockIdx.x * 8 + hw;
    const bool valid_any = (j <= pos_start + MT - 1);
    const uint4 kb = valid_any
        ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)j * 128) + slane)
        : make_uint4(0u, 0u, 0u, 0u);
    const float2 k01 = nc_ik2_to_f32x2_dev(kb.x, idx_k_fp16);
    const float2 k23 = nc_ik2_to_f32x2_dev(kb.y, idx_k_fp16);
    const float2 k45 = nc_ik2_to_f32x2_dev(kb.z, idx_k_fp16);
    const float2 k67 = nc_ik2_to_f32x2_dev(kb.w, idx_k_fp16);

    float total[MT];
    #pragma unroll
    for (int t = 0; t < MT; ++t) total[t] = 0.0f;

    for (int h = 0; h < idx_heads; ++h) {
        #pragma unroll
        for (int t = 0; t < MT; ++t) {
            const uint4 qb = s_q[t][h][slane];
            const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
            const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
            const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
            const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
            float dot = q01.x * k01.x + q01.y * k01.y
                      + q23.x * k23.x + q23.y * k23.y
                      + q45.x * k45.x + q45.y * k45.y
                      + q67.x * k67.x + q67.y * k67.y;
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            if (slane == 0) {
                total[t] = fmaf(s_w[t][h], fmaxf(0.0f, dot), total[t]);
            }
        }
    }
    if (slane == 0) {
        #pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (j <= pos_start + t) {
                scores[(int64_t)t * score_stride + j] = total[t];
            }
        }
    }
}

static inline bool nc_dsa_is_sm60_cached() {
    static int cache[16] = {0};
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return false;
    if (cache[dev] == 0) {
        cudaDeviceProp dp{}; cudaGetDeviceProperties(&dp, dev);
        cache[dev] = (dp.major == 6 && dp.minor == 0) ? 1 : -1;
    }
    return cache[dev] == 1;
}
static inline bool nc_dsa_r2_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_DSA_R2");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

// Round 2 sm_60 DSA Lightning Indexer scorer: persistent CTAs (224x256), 8-lane/key (3 shfls vs 4!),
// pre-converted __half2 s_q (6 KB, 0 bank conflict), 32 regs, 0 spills -> 2.29x faster @ 256K (cos=0.9999994!).
template <int MT, int WPB, int IH = 8>
__global__ void __launch_bounds__(WPB * 32)
k_dsa_idx_scores_h2_8lane_pers(const __nv_bfloat16* __restrict__ q_idx,
                               const __nv_bfloat16* __restrict__ w_idx,
                               const __nv_bfloat16* __restrict__ idx_k_cache,
                               float* __restrict__ scores,
                               int pos_start, int score_stride, float w_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    constexpr int KEYS_PER_STEP = WPB * 4;
    const int tid = threadIdx.x, hw = tid >> 3, slane = tid & 7;
    __shared__ __half2 s_q[MT][IH][8][8];
    __shared__ float   s_w[MT][IH];
    for (int i = tid; i < MT * IH * 16; i += WPB * 32) {
        int t = i / (IH * 16), rem = i - t * (IH * 16), h = rem >> 4, v = rem & 15;
        uint4 qb = __ldg(reinterpret_cast<const uint4*>(q_idx + (int64_t)(t * IH + h) * 128) + v);
        float2 f0 = nc_bf162_to_f32x2_dev(qb.x), f1 = nc_bf162_to_f32x2_dev(qb.y);
        float2 f2 = nc_bf162_to_f32x2_dev(qb.z), f3 = nc_bf162_to_f32x2_dev(qb.w);
        int sl = v & 7, p = (v >> 3) * 4;
        s_q[t][h][p + 0][sl] = __floats2half2_rn(f0.x, f0.y);
        s_q[t][h][p + 1][sl] = __floats2half2_rn(f1.x, f1.y);
        s_q[t][h][p + 2][sl] = __floats2half2_rn(f2.x, f2.y);
        s_q[t][h][p + 3][sl] = __floats2half2_rn(f3.x, f3.y);
    }
    if (tid < MT * IH) {
        int t = tid / IH, h = tid - t * IH;
        s_w[t][h] = nc_bf16_to_f32_dev(w_idx[t * IH + h]) * w_scale;
    }
    __syncthreads();
    const int max_j = pos_start + MT;
    const int stride = gridDim.x * KEYS_PER_STEP;
    for (int j0 = blockIdx.x * KEYS_PER_STEP; j0 < max_j; j0 += stride) {
        const int j = j0 + hw;
        if (j >= max_j) break;
        const uint4* kp = reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)j * 128);
        uint4 kb0 = __ldg(kp + slane);
        uint4 kb1 = __ldg(kp + slane + 8);
        __half2 kh[8];
        float2 a0 = nc_bf162_to_f32x2_dev(kb0.x), a1 = nc_bf162_to_f32x2_dev(kb0.y);
        float2 a2 = nc_bf162_to_f32x2_dev(kb0.z), a3 = nc_bf162_to_f32x2_dev(kb0.w);
        float2 b0 = nc_bf162_to_f32x2_dev(kb1.x), b1 = nc_bf162_to_f32x2_dev(kb1.y);
        float2 b2 = nc_bf162_to_f32x2_dev(kb1.z), b3 = nc_bf162_to_f32x2_dev(kb1.w);
        kh[0] = __floats2half2_rn(a0.x, a0.y); kh[1] = __floats2half2_rn(a1.x, a1.y);
        kh[2] = __floats2half2_rn(a2.x, a2.y); kh[3] = __floats2half2_rn(a3.x, a3.y);
        kh[4] = __floats2half2_rn(b0.x, b0.y); kh[5] = __floats2half2_rn(b1.x, b1.y);
        kh[6] = __floats2half2_rn(b2.x, b2.y); kh[7] = __floats2half2_rn(b3.x, b3.y);
        float total[MT];
        #pragma unroll
        for (int t = 0; t < MT; ++t) total[t] = 0.0f;
        #pragma unroll
        for (int h = 0; h < IH; ++h) {
            #pragma unroll
            for (int t = 0; t < MT; ++t) {
                __half2 a = __hmul2(s_q[t][h][0][slane], kh[0]);
                #pragma unroll
                for (int u = 1; u < 8; ++u) a = __hfma2(s_q[t][h][u][slane], kh[u], a);
                float2 af = __half22float2(a);
                float dot = af.x + af.y;
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                if (slane == 0) total[t] = fmaf(s_w[t][h], fmaxf(0.0f, dot), total[t]);
            }
        }
        if (slane == 0) {
            #pragma unroll
            for (int t = 0; t < MT; ++t)
                if (j <= pos_start + t) scores[(int64_t)t * score_stride + j] = total[t];
        }
    }
#endif
}

// Round 2 DSA 2-pass 11+11+10-bit parallel radix top-k with warp-ballot emission (reuses g_hist/g_cand, 0 extra VRAM!)
__global__ void __launch_bounds__(256)
k_dsa_emit11_ballot(const float* __restrict__ scores, int kv_len, int topk,
                    uint32_t* __restrict__ g_meta, int32_t* __restrict__ topk_out, uint32_t* __restrict__ g_cand) {
    const uint32_t bound = g_meta[0];
    const int lane = threadIdx.x & 31;
    const int stride = gridDim.x * 256;
    for (int j0 = blockIdx.x * 256; j0 < kv_len; j0 += stride) {
        int j = j0 + threadIdx.x;
        bool gt = false, eq = false;
        if (j < kv_len) {
            uint32_t bin = float_to_ordered_u32(__ldg(scores + j)) >> 21;
            gt = (bin > bound); eq = (bin == bound);
        }
        uint32_t mg = __ballot_sync(0xFFFFFFFFu, gt);
        if (mg) {
            uint32_t base = 0; if (lane == 0) base = atomicAdd(&g_meta[2], __popc(mg));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (gt) { uint32_t p = base + __popc(mg & ((1u << lane) - 1u)); if ((int)p < topk) topk_out[p] = j; }
        }
        uint32_t me = __ballot_sync(0xFFFFFFFFu, eq);
        if (me) {
            uint32_t base = 0; if (lane == 0) base = atomicAdd(&g_meta[3], __popc(me));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (eq) g_cand[base + __popc(me & ((1u << lane) - 1u))] = (uint32_t)j;
        }
    }
}

__global__ void __launch_bounds__(256)
k_dsa_hist11_p2(const float* __restrict__ scores, const uint32_t* __restrict__ g_meta,
                const uint32_t* __restrict__ g_cand, uint32_t* __restrict__ g_hist) {
    const uint32_t n_cand = g_meta[3], rem0 = g_meta[1];
    if (rem0 == 0 || n_cand == 0) return;
    __shared__ uint32_t s[2048];
    for (int b = threadIdx.x; b < 2048; b += 256) s[b] = 0;
    __syncthreads();
    const int stride = gridDim.x * 256;
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < n_cand; i += stride)
        atomicAdd(&s[(float_to_ordered_u32(__ldg(scores + g_cand[i])) >> 10) & 0x7FFu], 1u);
    __syncthreads();
    for (int b = threadIdx.x; b < 2048; b += 256) { uint32_t c = s[b]; if (c) atomicAdd(&g_hist[b], c); }
}

__global__ void __launch_bounds__(256)
k_dsa_find_bin11_p2(const uint32_t* __restrict__ g_hist, uint32_t* __restrict__ g_meta) {
    __shared__ uint32_t s_h[2048], s_grp[256];
    const int tid = threadIdx.x;
    const uint4* g4 = reinterpret_cast<const uint4*>(g_hist);
    uint4* s4 = reinterpret_cast<uint4*>(s_h);
    s4[tid] = __ldg(g4 + tid); s4[tid + 256] = __ldg(g4 + tid + 256);
    __syncthreads();
    int b_hi = 2047 - tid * 8; uint32_t gs = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) gs += s_h[b_hi - k];
    s_grp[tid] = gs;
    __syncthreads();
    if (tid == 0) {
        uint32_t rem = g_meta[1], chosen = 0;
        if (rem > 0) {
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

__global__ void __launch_bounds__(256)
k_dsa_finish22_gt_ballot(const float* __restrict__ scores, int topk, uint32_t* __restrict__ g_meta,
                         const uint32_t* __restrict__ g_cand, int32_t* __restrict__ out) {
    const uint32_t bound2 = g_meta[0], rem0 = g_meta[1], n_cand = g_meta[3];
    if (rem0 == 0 || n_cand == 0) return;
    const int lane = threadIdx.x & 31;
    const int stride = gridDim.x * 256;
    for (uint32_t i0 = blockIdx.x * 256; i0 < n_cand; i0 += stride) {
        uint32_t i = i0 + threadIdx.x;
        bool gt = false; uint32_t j = 0;
        if (i < n_cand) {
            j = g_cand[i];
            gt = (((float_to_ordered_u32(__ldg(scores + j)) >> 10) & 0x7FFu) > bound2);
        }
        uint32_t mg = __ballot_sync(0xFFFFFFFFu, gt);
        if (mg) {
            uint32_t base = 0; if (lane == 0) base = atomicAdd(&g_meta[2], __popc(mg));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (gt) { uint32_t p = base + __popc(mg & ((1u << lane) - 1u)); if ((int)p < topk) out[p] = (int32_t)j; }
        }
    }
}

__global__ void __launch_bounds__(256)
k_dsa_finish22_eq(const float* __restrict__ scores, int topk, uint32_t* __restrict__ g_meta,
                  const uint32_t* __restrict__ g_cand, int32_t* __restrict__ out) {
    const uint32_t bound2 = g_meta[0], rem0 = g_meta[1], out_now = g_meta[2], n_cand = g_meta[3];
    if (rem0 == 0 || (int)out_now >= topk) return;
    const uint32_t need = (uint32_t)topk - out_now;
    __shared__ uint32_t s[1024], s_th, s_wc;
    const int tid = threadIdx.x;
    for (int b = tid; b < 1024; b += 256) s[b] = 0;
    if (tid == 0) s_wc = out_now;
    __syncthreads();
    for (uint32_t i = tid; i < n_cand; i += 256) {
        uint32_t key = float_to_ordered_u32(__ldg(scores + g_cand[i]));
        if (((key >> 10) & 0x7FFu) == bound2) atomicAdd(&s[key & 0x3FFu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t r = need, ch = 0;
        for (int b = 1023; b >= 0; --b) { uint32_t c = s[b]; if (c >= r) { ch = (uint32_t)b; break; } r -= c; }
        s_th = ch;
    }
    __syncthreads();
    const uint32_t th = s_th;
    for (uint32_t i = tid; i < n_cand; i += 256) {
        uint32_t j = g_cand[i];
        uint32_t key = float_to_ordered_u32(__ldg(scores + j));
        if (((key >> 10) & 0x7FFu) == bound2 && (key & 0x3FFu) > th) {
            uint32_t p = atomicAdd(&s_wc, 1u); if ((int)p < topk) out[p] = (int32_t)j;
        }
    }
    __syncthreads();
    for (uint32_t i = tid; i < n_cand; i += 256) {
        uint32_t j = g_cand[i];
        uint32_t key = float_to_ordered_u32(__ldg(scores + j));
        if (((key >> 10) & 0x7FFu) == bound2 && (key & 0x3FFu) == th) {
            uint32_t p = atomicAdd(&s_wc, 1u); if ((int)p < topk) out[p] = (int32_t)j;
        }
    }
}

static inline int nc_dsa_idx_pf_mode() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = std::getenv("STRATA_NC_DSA_IDX_PF");
        cached = (v && *v) ? std::atoi(v) : 1; // 0=off, 1=Ex32 FP32-acc, 2=Hgemm FP16-acc, 3=fused FP32 (KL=0), 4=fused HFMA2 (Tier A)
    }
    return cached;
}

__global__ void __launch_bounds__(256)
k_dsa_pf_bf16_to_f16(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n8) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n8) return;
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(in) + i);
    const float2 f0 = nc_bf162_to_f32x2_dev(bv.x), f1 = nc_bf162_to_f32x2_dev(bv.y);
    const float2 f2 = nc_bf162_to_f32x2_dev(bv.z), f3 = nc_bf162_to_f32x2_dev(bv.w);
    const __half2 h0 = __floats2half2_rn(f0.x, f0.y), h1 = __floats2half2_rn(f1.x, f1.y);
    const __half2 h2 = __floats2half2_rn(f2.x, f2.y), h3 = __floats2half2_rn(f3.x, f3.y);
    uint4 o;
    memcpy(&o.x, &h0, 4); memcpy(&o.y, &h1, 4); memcpy(&o.z, &h2, 4); memcpy(&o.w, &h3, 4);
    reinterpret_cast<uint4*>(out)[i] = o;
}

template <int IH, typename T_IN, bool LOCAL_OUT = false>
__global__ void __launch_bounds__(256)
k_dsa_pf_relu_reduce(const T_IN* __restrict__ H_out, const __nv_bfloat16* __restrict__ w_idx,
                     float* __restrict__ scores, int j0, int jc, int stride,
                     int pos_t0, float ws) {
    const int t = blockIdx.y;
    const int j = blockIdx.x * 256 + threadIdx.x;
    if (j >= jc) return;
    const int gj = j0 + j;
    if (gj > pos_t0 + t) {
        if (LOCAL_OUT) scores[(int64_t)t * stride + j] = -FLT_MAX;
        return;
    }
    const __nv_bfloat16* wt = w_idx + (int64_t)t * IH;
    const T_IN* col = H_out + (int64_t)(t * IH) * jc + j;
    float sum = 0.0f;
    #pragma unroll
    for (int h = 0; h < IH; ++h) {
        const float v = (sizeof(T_IN) == 2)
            ? __half2float(__ldg(reinterpret_cast<const __half*>(col + (int64_t)h * jc)))
            : __ldg(reinterpret_cast<const float*>(col + (int64_t)h * jc));
        if (v > 0.0f) sum = fmaf(nc_bf16_to_f32_dev(__ldg(wt + h)) * ws, v, sum);
    }
    scores[(int64_t)t * stride + (LOCAL_OUT ? j : gj)] = sum;
}

static inline bool nc_dsa_idx_outer_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_DSA_IDX_OUTER");
        return v ? (std::atoi(v) != 0) : true; // lossless KL=0 loop swap
    }();
    return on;
}

__global__ void k_dsa_chunk_select_local(
    const float* __restrict__ win_scores, int jc,
    int32_t* __restrict__ cand_idx,
    int pos_t0, int j0, int topk) {
    const int t = blockIdx.x;
    const int pos_t = pos_t0 + t;
    if (j0 > pos_t) return;
    const int n_new = min(jc, pos_t - j0 + 1);
    if (n_new <= topk) return;
    d_dsa_radix_topk_len_body(win_scores, jc, cand_idx, n_new, topk);
}

// Merge topk running winners with <= topk chunk candidates inside 33 KB smem (topk <= 2048).
__global__ void __launch_bounds__(256)
k_dsa_chunk_merge_topk(
    const float* __restrict__ win_scores, int jc,
    const int32_t* __restrict__ cand_idx,
    int32_t* __restrict__ run_idx,
    float* __restrict__ run_val,
    int pos_t0, int j0, int topk, bool is_first) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos_t = pos_t0 + t;
    if (j0 > pos_t) return;
    const int n_new = min(jc, pos_t - j0 + 1);
    const int n_cand = (n_new <= topk) ? n_new : topk;
    const float* w_row = win_scores + (int64_t)t * jc;
    const int32_t* c_row = cand_idx + (int64_t)t * topk;
    int32_t* r_idx = run_idx + (int64_t)t * topk;
    float*   r_val = run_val + (int64_t)t * topk;

    if (is_first) {
        if (n_new <= topk) {
            for (int i = tid; i < topk; i += 256) {
                if (i < n_new) {
                    r_idx[i] = j0 + i;
                    r_val[i] = w_row[i];
                } else {
                    r_idx[i] = -1;
                    r_val[i] = -FLT_MAX;
                }
            }
        } else {
            for (int i = tid; i < topk; i += 256) {
                const int loc = c_row[i];
                r_idx[i] = j0 + loc;
                r_val[i] = w_row[loc];
            }
        }
        return;
    }

    __shared__ float    s_val[4096];
    __shared__ int32_t  s_idx[4096];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_wc;

    const int total = topk + n_cand;
    for (int i = tid; i < topk; i += 256) {
        s_idx[i] = r_idx[i];
        s_val[i] = r_val[i];
    }
    for (int i = tid; i < n_cand; i += 256) {
        const int loc = (n_new <= topk) ? i : c_row[i];
        s_idx[topk + i] = j0 + loc;
        s_val[topk + i] = w_row[loc];
    }
    if (tid == 0) { s_prefix = 0u; s_rem = (uint32_t)topk; s_wc = 0u; }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int i = tid; i < total; i += 256) {
            const uint32_t key = float_to_ordered_u32(s_val[i]);
            if ((key & mask) == pref) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    for (int i = tid; i < total; i += 256) {
        if (float_to_ordered_u32(s_val[i]) > thresh) {
            const uint32_t pos = atomicAdd(&s_wc, 1u);
            if ((int)pos < topk) { r_idx[pos] = s_idx[i]; r_val[pos] = s_val[i]; }
        }
    }
    __syncthreads();
    for (int i = tid; i < total; i += 256) {
        if (float_to_ordered_u32(s_val[i]) == thresh) {
            const uint32_t pos = atomicAdd(&s_wc, 1u);
            if ((int)pos < topk) { r_idx[pos] = s_idx[i]; r_val[pos] = s_val[i]; }
        }
    }
}

// Item R15: DSA_IDX_OUTER exact running-threshold LiteTopK pruning + wider tile_T (KL=0).
__device__ __forceinline__ uint32_t warp_reduce_min_u32(uint32_t v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
    return v;
}

static inline bool nc_dsa_idx_thresh_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_DSA_IDX_THRESH");
        return v ? (std::atoi(v) != 0) : false;
    }();
    return on;
}

static inline int nc_dsa_idx_tile_override(int caller_tile_T) {
    static const int ov = [] {
        const char* v = std::getenv("STRATA_NC_DSA_IDX_TILE");
        if (!v || !*v) return 0;
        int t = std::atoi(v);
        if (t >= 128) return 128;
        if (t >= 64)  return 64;
        if (t >= 32)  return 32;
        return 0;
    }();
    return (ov > 0) ? ov : ((caller_tile_T > 0) ? caller_tile_T : 32);
}

// Clear per-tile counters (cand_cnt[tc] + overflow[tc]) before relu_reduce_thresh
__global__ void __launch_bounds__(256)
k_dsa_zero_tile_meta(uint32_t* __restrict__ cand_cnt, uint32_t* __restrict__ overflow, int tc) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < tc) {
        cand_cnt[i] = 0u;
        overflow[i] = 0u;
    }
}

// Fused ReLU-weight reduce + exact tie-safe ordered-u32 threshold filter (j0 > 0).
// Does NOT write d_win_scores in the common (non-overflow) case!
// Compacts qualifying (j0 + j, sum) via warp __ballot_sync + __popc + 1 atomicAdd.
template <int IH, typename T_IN>
__global__ void __launch_bounds__(256)
k_dsa_pf_relu_reduce_thresh(
    const T_IN* __restrict__ H_out,
    const __nv_bfloat16* __restrict__ w_idx,
    const uint32_t* __restrict__ run_min_u32,
    int32_t* __restrict__ cand_idx,
    float* __restrict__ cand_val,
    uint32_t* __restrict__ cand_cnt,
    uint32_t* __restrict__ overflow,
    int j0, int jc, int pos_t0, int topk, float ws) {
    const int t = blockIdx.y;
    const int j = blockIdx.x * 256 + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const uint32_t tau = __ldg(run_min_u32 + t);

    bool keep = false;
    float sum = 0.0f;
    const int gj = j0 + j;
    if (j < jc && gj <= pos_t0 + t) {
        const __nv_bfloat16* wt = w_idx + (int64_t)t * IH;
        const T_IN* col = H_out + (int64_t)(t * IH) * jc + j;
        #pragma unroll
        for (int h = 0; h < IH; ++h) {
            const float v = (sizeof(T_IN) == 2)
                ? __half2float(__ldg(reinterpret_cast<const __half*>(col + (int64_t)h * jc)))
                : __ldg(reinterpret_cast<const float*>(col + (int64_t)h * jc));
            if (v > 0.0f) sum = fmaf(nc_bf16_to_f32_dev(__ldg(wt + h)) * ws, v, sum);
        }
        // Strict tie-safety: >= preserves all ties equal to the running threshold tau!
        keep = (float_to_ordered_u32(sum) >= tau);
    }

    const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, keep);
    if (wmask == 0u) return;
    const uint32_t wcnt = (uint32_t)__popc(wmask);
    uint32_t base = 0u;
    if (lane == 0) base = atomicAdd(cand_cnt + t, wcnt);
    base = __shfl_sync(0xFFFFFFFFu, base, 0);
    if (base + wcnt > (uint32_t)topk && lane == 0) {
        overflow[t] = 1u;
    }
    if (keep) {
        const uint32_t lower = (lane == 0) ? 0u : ((1u << lane) - 1u);
        const uint32_t pos = base + (uint32_t)__popc(wmask & lower);
        if (pos < (uint32_t)topk) {
            cand_idx[(int64_t)t * topk + pos] = gj;
            cand_val[(int64_t)t * topk + pos] = sum;
        }
    }
}

// Zero-sync overflow fallback dump: exits on line 1 for non-overflowed rows!
template <int IH, typename T_IN>
__global__ void __launch_bounds__(256)
k_dsa_thresh_overflow_dump(
    const T_IN* __restrict__ H_out,
    const __nv_bfloat16* __restrict__ w_idx,
    const uint32_t* __restrict__ overflow,
    float* __restrict__ win_scores,
    int j0, int jc, int pos_t0, float ws) {
    const int t = blockIdx.y;
    if (__ldg(overflow + t) == 0u) return;
    const int j = blockIdx.x * 256 + threadIdx.x;
    if (j >= jc) return;
    const int gj = j0 + j;
    if (gj > pos_t0 + t) {
        win_scores[(int64_t)t * jc + j] = -FLT_MAX;
        return;
    }
    const __nv_bfloat16* wt = w_idx + (int64_t)t * IH;
    const T_IN* col = H_out + (int64_t)(t * IH) * jc + j;
    float sum = 0.0f;
    #pragma unroll
    for (int h = 0; h < IH; ++h) {
        const float v = (sizeof(T_IN) == 2)
            ? __half2float(__ldg(reinterpret_cast<const __half*>(col + (int64_t)h * jc)))
            : __ldg(reinterpret_cast<const float*>(col + (int64_t)h * jc));
        if (v > 0.0f) sum = fmaf(nc_bf16_to_f32_dev(__ldg(wt + h)) * ws, v, sum);
    }
    win_scores[(int64_t)t * jc + j] = sum;
}

// Zero-sync overflow local radix select: exits on line 1 for non-overflowed rows!
__global__ void __launch_bounds__(256)
k_dsa_chunk_select_local_if_ov(
    const float* __restrict__ win_scores, int jc,
    const uint32_t* __restrict__ overflow,
    int32_t* __restrict__ cand_idx,
    int pos_t0, int j0, int topk) {
    const int t = blockIdx.x;
    if (__ldg(overflow + t) == 0u) return;
    const int pos_t = pos_t0 + t;
    if (j0 > pos_t) return;
    const int n_new = min(jc, pos_t - j0 + 1);
    if (n_new <= topk) return;
    d_dsa_radix_topk_len_body(win_scores, jc, cand_idx, n_new, topk);
}

// Initial j0==0 copy + exact ordered-u32 minimum threshold write to run_min_u32[t].
__global__ void __launch_bounds__(256)
k_dsa_chunk_init_topk_tau(
    const float* __restrict__ win_scores, int jc,
    const int32_t* __restrict__ cand_idx,
    int32_t* __restrict__ run_idx,
    float* __restrict__ run_val,
    uint32_t* __restrict__ run_min_u32,
    int pos_t0, int j0, int topk) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int pos_t = pos_t0 + t;
    if (j0 > pos_t) {
        if (tid == 0) run_min_u32[t] = 0u;
        return;
    }
    const int n_new = min(jc, pos_t - j0 + 1);
    const float* w_row = win_scores + (int64_t)t * jc;
    const int32_t* c_row = cand_idx + (int64_t)t * topk;
    int32_t* r_idx = run_idx + (int64_t)t * topk;
    float*   r_val = run_val + (int64_t)t * topk;

    uint32_t my_min = 0xFFFFFFFFu;
    if (n_new <= topk) {
        for (int i = tid; i < topk; i += 256) {
            if (i < n_new) {
                const float v = w_row[i];
                r_idx[i] = j0 + i;
                r_val[i] = v;
                my_min = min(my_min, float_to_ordered_u32(v));
            } else {
                r_idx[i] = -1;
                r_val[i] = -FLT_MAX;
                my_min = min(my_min, float_to_ordered_u32(-FLT_MAX));
            }
        }
    } else {
        for (int i = tid; i < topk; i += 256) {
            const int loc = c_row[i];
            const float v = w_row[loc];
            r_idx[i] = j0 + loc;
            r_val[i] = v;
            my_min = min(my_min, float_to_ordered_u32(v));
        }
    }
    my_min = warp_reduce_min_u32(my_min);
    __shared__ uint32_t s_min[8];
    if (lane == 0) s_min[wid] = my_min;
    __syncthreads();
    if (wid == 0) {
        uint32_t v = (lane < 8) ? s_min[lane] : 0xFFFFFFFFu;
        v = warp_reduce_min_u32(v);
        if (lane == 0) run_min_u32[t] = v;
    }
}

// Merge topk running winners with either:
//   - fast path (overflow[t]==0): compacted global (cand_idx, cand_val) of length cand_cnt[t] <= topk
//     (exits immediately if cand_cnt[t] == 0!)
//   - fallback path (overflow[t]!=0): exact local indices from select_local_if_ov + win_scores
// Updates run_min_u32[t] = exact thresh (2048th largest ordered u32).
__global__ void __launch_bounds__(256)
k_dsa_chunk_merge_topk_thresh(
    const float* __restrict__ win_scores, int jc,
    const int32_t* __restrict__ cand_idx,
    const float* __restrict__ cand_val,
    const uint32_t* __restrict__ cand_cnt,
    const uint32_t* __restrict__ overflow,
    int32_t* __restrict__ run_idx,
    float* __restrict__ run_val,
    uint32_t* __restrict__ run_min_u32,
    int pos_t0, int j0, int topk) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos_t = pos_t0 + t;
    if (j0 > pos_t) return;

    const bool is_ov = (__ldg(overflow + t) != 0u);
    int n_cand = 0;
    const int n_new = min(jc, pos_t - j0 + 1);
    if (!is_ov) {
        n_cand = (int)__ldg(cand_cnt + t);
        if (n_cand == 0) return; // Fast skip: zero new survivors!
        if (n_cand > topk) n_cand = topk;
    } else {
        n_cand = (n_new <= topk) ? n_new : topk;
    }

    const float* w_row = win_scores + (int64_t)t * jc;
    const int32_t* c_idx_row = cand_idx + (int64_t)t * topk;
    const float*   c_val_row = cand_val + (int64_t)t * topk;
    int32_t* r_idx = run_idx + (int64_t)t * topk;
    float*   r_val = run_val + (int64_t)t * topk;

    __shared__ float    s_val[4096];
    __shared__ int32_t  s_idx[4096];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_wc;

    const int total = topk + n_cand;
    for (int i = tid; i < topk; i += 256) {
        s_idx[i] = r_idx[i];
        s_val[i] = r_val[i];
    }
    if (!is_ov) {
        // Coalesced load of pre-compacted global indices + scores!
        for (int i = tid; i < n_cand; i += 256) {
            s_idx[topk + i] = c_idx_row[i];
            s_val[topk + i] = c_val_row[i];
        }
    } else {
        for (int i = tid; i < n_cand; i += 256) {
            const int loc = (n_new <= topk) ? i : c_idx_row[i];
            s_idx[topk + i] = j0 + loc;
            s_val[topk + i] = w_row[loc];
        }
    }
    if (tid == 0) { s_prefix = 0u; s_rem = (uint32_t)topk; s_wc = 0u; }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int i = tid; i < total; i += 256) {
            const uint32_t key = float_to_ordered_u32(s_val[i]);
            if ((key & mask) == pref) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    if (tid == 0) run_min_u32[t] = thresh;
    for (int i = tid; i < total; i += 256) {
        if (float_to_ordered_u32(s_val[i]) > thresh) {
            const uint32_t pos = atomicAdd(&s_wc, 1u);
            if ((int)pos < topk) { r_idx[pos] = s_idx[i]; r_val[pos] = s_val[i]; }
        }
    }
    __syncthreads();
    for (int i = tid; i < total; i += 256) {
        if (float_to_ordered_u32(s_val[i]) == thresh) {
            const uint32_t pos = atomicAdd(&s_wc, 1u);
            if ((int)pos < topk) { r_idx[pos] = s_idx[i]; r_val[pos] = s_val[i]; }
        }
    }
}

void nc_dsa_indexer_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                         const __nv_bfloat16* idx_k_cache,
                         float* score_scratch, int32_t* topk_out,
                         int pos_start, int T, int idx_heads, int idx_dim, int topk,
                         cudaStream_t stream, uint32_t* topk_scratch,
                         cublasHandle_t cublas,
                         void* pf_scratch,
                         size_t pf_scratch_bytes) {
    int max_kv = pos_start + T;
    float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
    const int pf_mode_raw = nc_dsa_idx_pf_mode();
    const int pf_mode = (pf_mode_raw >= 3) ? 1 : pf_mode_raw;
    const bool ik_f16 = strata::nemochonk::w4::env_idx_k_fp16();
    bool scored = false;
    if (pf_mode > 0 && cublas && pf_scratch && nc_dsa_is_sm60_cached() &&
        T >= 16 && (idx_heads == 8 || idx_heads == 4) && idx_dim == 128 && max_kv >= 1024 &&
        ((((uintptr_t)q_idx | (uintptr_t)idx_k_cache | (uintptr_t)pf_scratch) & 15u) == 0u)) {
        const size_t q_bytes = (((size_t)T * idx_heads * idx_dim * sizeof(__half)) + 255u) & ~size_t(255);
        const size_t h_elem  = (pf_mode == 2) ? sizeof(__half) : sizeof(float);
        const size_t per_j   = (size_t)idx_dim * sizeof(__half) + (size_t)T * idx_heads * h_elem;
        if (pf_scratch_bytes >= q_bytes + 4096u * per_j) {
            const size_t rem = pf_scratch_bytes - q_bytes;
            int jc_max = (int)std::min<size_t>((size_t)16384u, rem / per_j);
            jc_max &= ~255;
            if (jc_max >= 1024) {
                uint8_t* ptr = reinterpret_cast<uint8_t*>(pf_scratch);
                __half* d_qh = reinterpret_cast<__half*>(ptr); ptr += q_bytes;
                const size_t kh_bytes = (((size_t)jc_max * idx_dim * sizeof(__half)) + 255u) & ~size_t(255);
                __half* d_kh = reinterpret_cast<__half*>(ptr); ptr += kh_bytes;
                void*   d_H  = ptr;
                const int64_t q8 = ((int64_t)T * idx_heads * idx_dim) >> 3;
                k_dsa_pf_bf16_to_f16<<<(int)((q8 + 255) / 256), 256, 0, stream>>>(q_idx, d_qh, q8);
                cublasSetStream(cublas, stream);
                const float fa1 = 1.0f, fb0 = 0.0f;
                const __half ha1 = __float2half(1.0f), hb0 = __float2half(0.0f);
                const int nr = T * idx_heads;
                for (int j0 = 0; j0 < max_kv; j0 += jc_max) {
                    const int jc = (j0 + jc_max <= max_kv) ? jc_max : (max_kv - j0);
                    const int64_t k8 = ((int64_t)jc * idx_dim) >> 3;
                    const __half* kh_use = ik_f16
                        ? reinterpret_cast<const __half*>(idx_k_cache + (int64_t)j0 * idx_dim)
                        : d_kh;
                    if (!ik_f16) {
                        k_dsa_pf_bf16_to_f16<<<(int)((k8 + 255) / 256), 256, 0, stream>>>(
                            idx_k_cache + (int64_t)j0 * idx_dim, d_kh, k8);
                    }
                    if (pf_mode == 2) {
                        cublasHgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, jc, nr, idx_dim, &ha1,
                                    kh_use, idx_dim, d_qh, idx_dim, &hb0, reinterpret_cast<__half*>(d_H), jc);
                        if (idx_heads == 4)
                            k_dsa_pf_relu_reduce<4, __half><<<dim3((jc + 255) / 256, T), 256, 0, stream>>>(
                                reinterpret_cast<const __half*>(d_H), w_idx, score_scratch, j0, jc, max_kv, pos_start, w_scale);
                        else
                            k_dsa_pf_relu_reduce<8, __half><<<dim3((jc + 255) / 256, T), 256, 0, stream>>>(
                                reinterpret_cast<const __half*>(d_H), w_idx, score_scratch, j0, jc, max_kv, pos_start, w_scale);
                    } else {
                        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, jc, nr, idx_dim, &fa1,
                                     kh_use, CUDA_R_16F, idx_dim, d_qh, CUDA_R_16F, idx_dim, &fb0,
                                     d_H, CUDA_R_32F, jc, CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
                        if (idx_heads == 4)
                            k_dsa_pf_relu_reduce<4, float><<<dim3((jc + 255) / 256, T), 256, 0, stream>>>(
                                reinterpret_cast<const float*>(d_H), w_idx, score_scratch, j0, jc, max_kv, pos_start, w_scale);
                        else
                            k_dsa_pf_relu_reduce<8, float><<<dim3((jc + 255) / 256, T), 256, 0, stream>>>(
                                reinterpret_cast<const float*>(d_H), w_idx, score_scratch, j0, jc, max_kv, pos_start, w_scale);
                    }
                }
                scored = true;
            }
        }
    }
    if (scored) {
    } else if (T >= 2 && idx_heads <= 8) {
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int tc = (T - t0 < 8) ? (T - t0) : 8;
            const __nv_bfloat16* q_t = q_idx + (int64_t)t0 * idx_heads * idx_dim;
            const __nv_bfloat16* w_t = w_idx + (int64_t)t0 * idx_heads;
            float* sc_t = score_scratch + (int64_t)t0 * max_kv;
            const int pos_t = pos_start + t0;
            const int gx = (pos_t + tc + 7) / 8;
            switch (tc) {
                case 1: k_dsa_indexer_scores_vec<<<dim3(gx, 1), 128, 0, stream>>>(q_t, w_t, idx_k_cache, sc_t, pos_t, max_kv, idx_heads, w_scale, ik_f16); break;
                case 2:
                    if (nc_dsa_r2_enabled() && (idx_heads == 8 || idx_heads == 4) && idx_dim == 128 && nc_dsa_is_sm60_cached() && pos_t >= 4096) {
                        const int pg = ((pos_t + 2 + 31) / 32 < 224) ? ((pos_t + 2 + 31) / 32) : 224;
                        if (ik_f16) {
                            if (idx_heads == 4) strata::nemochonk::w4::k_dsa_idx_scores_h2_8lane_pers_f16k<2, 8, 4, false, false><<<pg, 256, 0, stream>>>(q_t, w_t, reinterpret_cast<const __half*>(idx_k_cache), sc_t, pos_t, max_kv, 0ull, nullptr, w_scale);
                            else                strata::nemochonk::w4::k_dsa_idx_scores_h2_8lane_pers_f16k<2, 8, 8, false, false><<<pg, 256, 0, stream>>>(q_t, w_t, reinterpret_cast<const __half*>(idx_k_cache), sc_t, pos_t, max_kv, 0ull, nullptr, w_scale);
                        } else {
                            if (idx_heads == 4) k_dsa_idx_scores_h2_8lane_pers<2, 8, 4><<<pg, 256, 0, stream>>>(q_t, w_t, idx_k_cache, sc_t, pos_t, max_kv, w_scale);
                            else                k_dsa_idx_scores_h2_8lane_pers<2, 8, 8><<<pg, 256, 0, stream>>>(q_t, w_t, idx_k_cache, sc_t, pos_t, max_kv, w_scale);
                        }
                    }
                    else k_dsa_indexer_scores_vec_multi<2><<<gx, 128, 0, stream>>>(q_t, w_t, idx_k_cache, sc_t, pos_t, max_kv, idx_heads, w_scale, ik_f16);
                    break;
                case 3:
                    if (nc_dsa_r2_enabled() && (idx_heads == 8 || idx_heads == 4) && idx_dim == 128 && nc_dsa_is_sm60_cached() && pos_t >= 4096) {
                        const int pg = ((pos_t + 3 + 31) / 32 < 224) ? ((pos_t + 3 + 31) / 32) : 224;
                        if (ik_f16) {
                            if (idx_heads == 4) strata::nemochonk::w4::k_dsa_idx_scores_h2_8lane_pers_f16k<3, 8, 4, false, false><<<pg, 256, 0, stream>>>(q_t, w_t, reinterpret_cast<const __half*>(idx_k_cache), sc_t, pos_t, max_kv, 0ull, nullptr, w_scale);
                            else                strata::nemochonk::w4::k_dsa_idx_scores_h2_8lane_pers_f16k<3, 8, 8, false, false><<<pg, 256, 0, stream>>>(q_t, w_t, reinterpret_cast<const __half*>(idx_k_cache), sc_t, pos_t, max_kv, 0ull, nullptr, w_scale);
                        } else {
                            if (idx_heads == 4) k_dsa_idx_scores_h2_8lane_pers<3, 8, 4><<<pg, 256, 0, stream>>>(q_t, w_t, idx_k_cache, sc_t, pos_t, max_kv, w_scale);
                            else                k_dsa_idx_scores_h2_8lane_pers<3, 8, 8><<<pg, 256, 0, stream>>>(q_t, w_t, idx_k_cache, sc_t, pos_t, max_kv, w_scale);
                        }
                    }
                    else k_dsa_indexer_scores_vec_multi<3><<<gx, 128, 0, stream>>>(q_t, w_t, idx_k_cache, sc_t, pos_t, max_kv, idx_heads, w_scale, ik_f16);
                    break;
                case 4:
                    if (nc_dsa_r2_enabled() && (idx_heads == 8 || idx_heads == 4) && idx_dim == 128 && nc_dsa_is_sm60_cached() && pos_t >= 4096) {
                        const int pg = ((pos_t + 4 + 31) / 32 < 224) ? ((pos_t + 4 + 31) / 32) : 224;
                        if (ik_f16) {
                            if (idx_heads == 4) strata::nemochonk::w4::k_dsa_idx_scores_h2_8lane_pers_f16k<4, 8, 4, false, false><<<pg, 256, 0, stream>>>(q_t, w_t, reinterpret_cast<const __half*>(idx_k_cache), sc_t, pos_t, max_kv, 0ull, nullptr, w_scale);
                            else                strata::nemochonk::w4::k_dsa_idx_scores_h2_8lane_pers_f16k<4, 8, 8, false, false><<<pg, 256, 0, stream>>>(q_t, w_t, reinterpret_cast<const __half*>(idx_k_cache), sc_t, pos_t, max_kv, 0ull, nullptr, w_scale);
                        } else {
                            if (idx_heads == 4) k_dsa_idx_scores_h2_8lane_pers<4, 8, 4><<<pg, 256, 0, stream>>>(q_t, w_t, idx_k_cache, sc_t, pos_t, max_kv, w_scale);
                            else                k_dsa_idx_scores_h2_8lane_pers<4, 8, 8><<<pg, 256, 0, stream>>>(q_t, w_t, idx_k_cache, sc_t, pos_t, max_kv, w_scale);
                        }
                    }
                    else k_dsa_indexer_scores_vec_multi<4><<<gx, 128, 0, stream>>>(q_t, w_t, idx_k_cache, sc_t, pos_t, max_kv, idx_heads, w_scale, ik_f16);
                    break;
                case 5:
                    if (nc_dsa_r2_enabled() && (idx_heads == 8 || idx_heads == 4) && idx_dim == 128 && nc_dsa_is_sm60_cached() && pos_t >= 4096) {
                        const int pg = ((pos_t + 5 + 31) / 32 < 224) ? ((pos_t + 5 + 31) / 32) : 224;
                        if (ik_f16) {
                            if (idx_heads == 4) strata::nemochonk::w4::k_dsa_idx_scores_h2_8lane_pers_f16k<5, 8, 4, false, false><<<pg, 256, 0, stream>>>(q_t, w_t, reinterpret_cast<const __half*>(idx_k_cache), sc_t, pos_t, max_kv, 0ull, nullptr, w_scale);
                            else                strata::nemochonk::w4::k_dsa_idx_scores_h2_8lane_pers_f16k<5, 8, 8, false, false><<<pg, 256, 0, stream>>>(q_t, w_t, reinterpret_cast<const __half*>(idx_k_cache), sc_t, pos_t, max_kv, 0ull, nullptr, w_scale);
                        } else {
                            if (idx_heads == 4) k_dsa_idx_scores_h2_8lane_pers<5, 8, 4><<<pg, 256, 0, stream>>>(q_t, w_t, idx_k_cache, sc_t, pos_t, max_kv, w_scale);
                            else                k_dsa_idx_scores_h2_8lane_pers<5, 8, 8><<<pg, 256, 0, stream>>>(q_t, w_t, idx_k_cache, sc_t, pos_t, max_kv, w_scale);
                        }
                    }
                    else k_dsa_indexer_scores_vec_multi<5><<<gx, 128, 0, stream>>>(q_t, w_t, idx_k_cache, sc_t, pos_t, max_kv, idx_heads, w_scale, ik_f16);
                    break;
                case 6:
                    if (nc_dsa_r2_enabled() && (idx_heads == 8 || idx_heads == 4) && idx_dim == 128 && nc_dsa_is_sm60_cached() && pos_t >= 4096) {
                        const int pg = ((pos_t + 6 + 31) / 32 < 224) ? ((pos_t + 6 + 31) / 32) : 224;
                        if (ik_f16) {
                            if (idx_heads == 4) strata::nemochonk::w4::k_dsa_idx_scores_h2_8lane_pers_f16k<6, 8, 4, false, false><<<pg, 256, 0, stream>>>(q_t, w_t, reinterpret_cast<const __half*>(idx_k_cache), sc_t, pos_t, max_kv, 0ull, nullptr, w_scale);
                            else                strata::nemochonk::w4::k_dsa_idx_scores_h2_8lane_pers_f16k<6, 8, 8, false, false><<<pg, 256, 0, stream>>>(q_t, w_t, reinterpret_cast<const __half*>(idx_k_cache), sc_t, pos_t, max_kv, 0ull, nullptr, w_scale);
                        } else {
                            if (idx_heads == 4) k_dsa_idx_scores_h2_8lane_pers<6, 8, 4><<<pg, 256, 0, stream>>>(q_t, w_t, idx_k_cache, sc_t, pos_t, max_kv, w_scale);
                            else                k_dsa_idx_scores_h2_8lane_pers<6, 8, 8><<<pg, 256, 0, stream>>>(q_t, w_t, idx_k_cache, sc_t, pos_t, max_kv, w_scale);
                        }
                    }
                    else k_dsa_indexer_scores_vec_multi<6><<<gx, 128, 0, stream>>>(q_t, w_t, idx_k_cache, sc_t, pos_t, max_kv, idx_heads, w_scale, ik_f16);
                    break;
                case 7: k_dsa_indexer_scores_vec_multi<7><<<gx, 128, 0, stream>>>(q_t, w_t, idx_k_cache, sc_t, pos_t, max_kv, idx_heads, w_scale, ik_f16); break;
                case 8: k_dsa_indexer_scores_vec_multi<8><<<gx, 128, 0, stream>>>(q_t, w_t, idx_k_cache, sc_t, pos_t, max_kv, idx_heads, w_scale, ik_f16); break;
            }
        }
    } else {
        dim3 grid((max_kv + 7) / 8, T);
        k_dsa_indexer_scores_vec<<<grid, 128, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, score_scratch, pos_start, max_kv, idx_heads, w_scale, ik_f16);
    }

    if (T <= 6 && max_kv > 4096 && max_kv > topk && topk_scratch != nullptr) {
        uint32_t* g_hist = topk_scratch;
        uint32_t* g_meta = topk_scratch + 2048;
        uint32_t* g_cand = topk_scratch + 2052;
        for (int t = 0; t < T; ++t) {
            const int kv_len_t = pos_start + t + 1;
            const float* sc_t = score_scratch + (int64_t)t * max_kv;
            int32_t* out_t = topk_out + (int64_t)t * topk;
            cudaMemsetAsync(g_hist, 0, 2048 * sizeof(uint32_t), stream);
            int nb = (kv_len_t + 4095) / 4096;
            if (nb > 82) nb = 82;
            k_dsa_hist11<<<nb, 256, 0, stream>>>(sc_t, kv_len_t, g_hist);
            k_dsa_find_bin11<<<1, 256, 0, stream>>>(g_hist, g_meta, topk);
            if (nc_dsa_r2_enabled()) {
                k_dsa_emit11_ballot<<<nb, 256, 0, stream>>>(sc_t, kv_len_t, topk, g_meta, out_t, g_cand);
                if (kv_len_t >= 65536) {
                    cudaMemsetAsync(g_hist, 0, 2048 * sizeof(uint32_t), stream);
                    k_dsa_hist11_p2<<<32, 256, 0, stream>>>(sc_t, g_meta, g_cand, g_hist);
                    k_dsa_find_bin11_p2<<<1, 256, 0, stream>>>(g_hist, g_meta);
                    k_dsa_finish22_gt_ballot<<<32, 256, 0, stream>>>(sc_t, topk, g_meta, g_cand, out_t);
                    k_dsa_finish22_eq<<<1, 256, 0, stream>>>(sc_t, topk, g_meta, g_cand, out_t);
                } else {
                    k_dsa_finish11<<<1, 256, 0, stream>>>(sc_t, topk, g_meta, out_t, g_cand);
                }
            } else {
                k_dsa_emit11<<<nb, 256, 0, stream>>>(sc_t, kv_len_t, topk, g_meta, out_t, g_cand);
                k_dsa_finish11<<<1, 256, 0, stream>>>(sc_t, topk, g_meta, out_t, g_cand);
            }
        }
    } else {
        k_dsa_radix_topk<<<T, 256, 0, stream>>>(
            score_scratch, max_kv, topk_out, pos_start, topk);
    }
}

// Outer-j0 DSA indexer top-K: converts each j0..j0+jc slice of idx_k_cache BF16->FP16 ONCE
// across all T/tile_T query tiles and maintains exact streaming top-K (KL=0 vs full-row top-K).
void nc_dsa_indexer_topk_chunked(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                 const __nv_bfloat16* idx_k_cache,
                                 float* score_scratch, int32_t* topk_out,
                                 int pos_start, int T, int tile_T, int idx_heads, int idx_dim, int topk,
                                 cudaStream_t stream, uint32_t* topk_scratch,
                                 cublasHandle_t cublas,
                                 void* pf_scratch,
                                 size_t pf_scratch_bytes) {
    tile_T = nc_dsa_idx_tile_override(tile_T);
    const int idx_q_stride = idx_heads * idx_dim;
    const int max_kv = pos_start + T;
    const int pf_mode = nc_dsa_idx_pf_mode();
    const bool ik_f16 = strata::nemochonk::w4::env_idx_k_fp16();
    const bool use_fused = (pf_mode == 3 || pf_mode == 4);
    auto fallback = [&]() {
        const int fb_tile = (tile_T > 32) ? 32 : tile_T;
        for (int t0 = 0; t0 < T; t0 += fb_tile) {
            const int tc = (t0 + fb_tile <= T) ? fb_tile : (T - t0);
            nc_dsa_indexer_topk(q_idx + (int64_t)t0 * idx_q_stride,
                                w_idx + (int64_t)t0 * idx_heads,
                                idx_k_cache,
                                score_scratch,
                                topk_out + (int64_t)t0 * topk,
                                pos_start + t0, tc, idx_heads, idx_dim, topk,
                                stream, topk_scratch, cublas, pf_scratch, pf_scratch_bytes);
        }
    };
    if (!nc_dsa_idx_outer_enabled() || T <= tile_T || pf_mode <= 0 || !cublas || !pf_scratch ||
        !nc_dsa_is_sm60_cached() || (idx_heads != 4 && idx_heads != 8) || idx_dim != 128 ||
        max_kv < 4096 || topk <= 0 || topk > 2048 ||
        ((((uintptr_t)q_idx | (uintptr_t)idx_k_cache | (uintptr_t)pf_scratch | (uintptr_t)topk_out) & 15u) != 0u)) {
        fallback();
        return;
    }
    const bool use_thresh = use_fused ? true : nc_dsa_idx_thresh_enabled();
    auto align256 = [](size_t n) { return (n + 255u) & ~size_t(255); };
    static const bool preq_env = [] {
        const char* v = std::getenv("STRATA_NC_DSA_IDX_PF_PREQ");
        return v ? (std::atoi(v) != 0) : true;
    }();
    bool preq_f16 = (use_fused && pf_mode == 4 && preq_env);
    size_t q_bytes = (!use_fused || preq_f16) ? align256((size_t)T * idx_heads * idx_dim * sizeof(__half)) : 0u;
    const size_t rval_bytes  = align256((size_t)T * topk * sizeof(float));
    const size_t cand_bytes  = align256((size_t)tile_T * topk * sizeof(int32_t));
    const size_t rmin_bytes  = use_thresh ? align256((size_t)T * sizeof(uint32_t)) : 0u;
    const size_t cval_bytes  = use_thresh ? align256((size_t)tile_T * topk * sizeof(float)) : 0u;
    const size_t ccnt_bytes  = use_thresh ? align256((size_t)tile_T * sizeof(uint32_t)) : 0u;
    const size_t ovf_bytes   = use_thresh ? align256((size_t)tile_T * sizeof(uint32_t)) : 0u;
    // Fixed 512B alignment slack instead of phantom +256u * jc_max
    size_t fixed_bytes = q_bytes + rval_bytes + cand_bytes + rmin_bytes + cval_bytes + ccnt_bytes + ovf_bytes + 512u;
    const size_t h_elem = (pf_mode == 2) ? sizeof(__half) : sizeof(float);
    const size_t per_j  = (use_fused ? 0u : ((ik_f16 ? 0u : (size_t)idx_dim * sizeof(__half)) + (size_t)tile_T * idx_heads * h_elem)) +
                          (size_t)tile_T * sizeof(float);
    if (pf_scratch_bytes < fixed_bytes + 4096u * per_j && preq_f16) {
        fixed_bytes -= q_bytes;
        q_bytes = 0u;
        preq_f16 = false;
    }
    if (pf_scratch_bytes < fixed_bytes + 4096u * per_j) {
        fallback();
        return;
    }
    static const size_t jc_cap_env = [] {
        const char* v = std::getenv("STRATA_NC_DSA_IDX_JC_MAX");
        int x = (v && *v) ? std::atoi(v) : 32768;
        if (x < 4096) x = 4096;
        if (x > 65536) x = 65536;
        return (size_t)x;
    }();
    const size_t rem = pf_scratch_bytes - fixed_bytes;
    int jc_max = (int)std::min<size_t>(jc_cap_env, rem / per_j);
    jc_max &= ~255;
    if (jc_max < 4096 || jc_max <= topk) {
        fallback();
        return;
    }

    uint8_t* ptr = reinterpret_cast<uint8_t*>(pf_scratch);
    __half*   d_qh          = reinterpret_cast<__half*>(ptr);   ptr += q_bytes;
    float*    d_run_val     = reinterpret_cast<float*>(ptr);    ptr += rval_bytes;
    int32_t*  d_cand_idx    = reinterpret_cast<int32_t*>(ptr);  ptr += cand_bytes;
    uint32_t* d_run_min_u32 = use_thresh ? reinterpret_cast<uint32_t*>(ptr) : nullptr; ptr += rmin_bytes;
    float*    d_cand_val    = use_thresh ? reinterpret_cast<float*>(ptr)    : nullptr; ptr += cval_bytes;
    uint32_t* d_cand_cnt    = use_thresh ? reinterpret_cast<uint32_t*>(ptr) : nullptr; ptr += ccnt_bytes;
    uint32_t* d_overflow    = use_thresh ? reinterpret_cast<uint32_t*>(ptr) : nullptr; ptr += ovf_bytes;
    const size_t kh_bytes  = (use_fused || ik_f16) ? 0u : align256((size_t)jc_max * idx_dim * sizeof(__half));
    const size_t win_bytes = align256((size_t)tile_T * jc_max * sizeof(float));
    __half* d_kh         = (use_fused || ik_f16) ? nullptr : reinterpret_cast<__half*>(ptr); ptr += kh_bytes;
    float*  d_win_scores = reinterpret_cast<float*>(ptr);  ptr += win_bytes;
    void*   d_H          = ptr;

    const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
    if (!use_fused) {
        const int64_t q8 = ((int64_t)T * idx_heads * idx_dim) >> 3;
        k_dsa_pf_bf16_to_f16<<<(int)((q8 + 255) / 256), 256, 0, stream>>>(q_idx, d_qh, q8);
        cublasSetStream(cublas, stream);
    } else if (preq_f16) {
        const int64_t q8 = ((int64_t)T * idx_heads * idx_dim) >> 3;
        strata::nemochonk::w4::k_dsa_pf_bf16_to_f16_clamped<<<(int)((q8 + 255) / 256), 256, 0, stream>>>(q_idx, d_qh, q8);
    }
    const float fa1 = 1.0f, fb0 = 0.0f;
    const __half ha1 = __float2half(1.0f), hb0 = __float2half(0.0f);
    const int fused_tile = nc_dsa_idx_pf_tile_env();

    for (int j0 = 0; j0 < max_kv; j0 += jc_max) {
        const int jc = (j0 + jc_max <= max_kv) ? jc_max : (max_kv - j0);
        const __half* kh_use = nullptr;
        if (!use_fused) {
            if (ik_f16) {
                kh_use = reinterpret_cast<const __half*>(idx_k_cache + (int64_t)j0 * idx_dim);
            } else {
                const int64_t k8 = ((int64_t)jc * idx_dim) >> 3;
                k_dsa_pf_bf16_to_f16<<<(int)((k8 + 255) / 256), 256, 0, stream>>>(
                    idx_k_cache + (int64_t)j0 * idx_dim, d_kh, k8);
                kh_use = d_kh;
            }
        }
        const bool is_first = (j0 == 0);
        for (int t0 = 0; t0 < T; t0 += tile_T) {
            const int tc = (t0 + tile_T <= T) ? tile_T : (T - t0);
            if (j0 > pos_start + t0 + tc - 1) continue;
            if (use_fused) {
                const bool use_h2 = (pf_mode == 4);
                auto launch_f = [&]<bool UH2, bool IK16, int IH, int BM, int BN, int TM, int TN, bool WW, bool COV>() {
                    dim3 fg((jc + BM - 1) / BM, (tc + BN - 1) / BN);
                    if constexpr (UH2) {
                        if (preq_f16) {
                            strata::nemochonk::w4::k_dsa_pf_fused_relu_thresh<true, IK16, IH, BM, BN, TM, TN, WW, COV, true><<<fg, 256, 0, stream>>>(
                                d_qh, w_idx, idx_k_cache, d_run_min_u32 + t0, d_win_scores,
                                d_cand_idx, d_cand_val, d_cand_cnt, d_overflow,
                                j0, jc, t0, tc, pos_start, topk, w_scale);
                            return;
                        }
                    }
                    strata::nemochonk::w4::k_dsa_pf_fused_relu_thresh<UH2, IK16, IH, BM, BN, TM, TN, WW, COV, false><<<fg, 256, 0, stream>>>(
                        q_idx, w_idx, idx_k_cache, d_run_min_u32 + t0, d_win_scores,
                        d_cand_idx, d_cand_val, d_cand_cnt, d_overflow,
                        j0, jc, t0, tc, pos_start, topk, w_scale);
                };
                auto disp_f = [&]<bool WW, bool COV>() {
                    if (fused_tile == 64) {
                        if (idx_heads == 4) {
                            if (use_h2) { if (ik_f16) launch_f.template operator()<true,  true,  4, 64, 64, 4, 4, WW, COV>(); else launch_f.template operator()<true,  false, 4, 64, 64, 4, 4, WW, COV>(); }
                            else        { if (ik_f16) launch_f.template operator()<false, true,  4, 64, 64, 4, 4, WW, COV>(); else launch_f.template operator()<false, false, 4, 64, 64, 4, 4, WW, COV>(); }
                        } else {
                            if (use_h2) { if (ik_f16) launch_f.template operator()<true,  true,  8, 64, 64, 4, 4, WW, COV>(); else launch_f.template operator()<true,  false, 8, 64, 64, 4, 4, WW, COV>(); }
                            else        { if (ik_f16) launch_f.template operator()<false, true,  8, 64, 64, 4, 4, WW, COV>(); else launch_f.template operator()<false, false, 8, 64, 64, 4, 4, WW, COV>(); }
                        }
                    } else {
                        if (idx_heads == 4) {
                            if (use_h2) { if (ik_f16) launch_f.template operator()<true,  true,  4, 32, 32, 2, 2, WW, COV>(); else launch_f.template operator()<true,  false, 4, 32, 32, 2, 2, WW, COV>(); }
                            else        { if (ik_f16) launch_f.template operator()<false, true,  4, 32, 32, 2, 2, WW, COV>(); else launch_f.template operator()<false, false, 4, 32, 32, 2, 2, WW, COV>(); }
                        } else {
                            if (use_h2) { if (ik_f16) launch_f.template operator()<true,  true,  8, 32, 32, 2, 2, WW, COV>(); else launch_f.template operator()<true,  false, 8, 32, 32, 2, 2, WW, COV>(); }
                            else        { if (ik_f16) launch_f.template operator()<false, true,  8, 32, 32, 2, 2, WW, COV>(); else launch_f.template operator()<false, false, 8, 32, 32, 2, 2, WW, COV>(); }
                        }
                    }
                };
                if (is_first) {
                    disp_f.template operator()<true, false>();
                    if (jc > topk) {
                        k_dsa_chunk_select_local<<<tc, 256, 0, stream>>>(
                            d_win_scores, jc, d_cand_idx, pos_start + t0, j0, topk);
                    }
                    k_dsa_chunk_init_topk_tau<<<tc, 256, 0, stream>>>(
                        d_win_scores, jc, d_cand_idx,
                        topk_out + (int64_t)t0 * topk,
                        d_run_val + (int64_t)t0 * topk,
                        d_run_min_u32 + t0,
                        pos_start + t0, j0, topk);
                } else {
                    k_dsa_zero_tile_meta<<<1, 256, 0, stream>>>(d_cand_cnt, d_overflow, tc);
                    disp_f.template operator()<false, false>();
                    disp_f.template operator()<true, true>();
                    if (jc > topk) {
                        k_dsa_chunk_select_local_if_ov<<<tc, 256, 0, stream>>>(
                            d_win_scores, jc, d_overflow, d_cand_idx, pos_start + t0, j0, topk);
                    }
                    k_dsa_chunk_merge_topk_thresh<<<tc, 256, 0, stream>>>(
                        d_win_scores, jc, d_cand_idx, d_cand_val, d_cand_cnt, d_overflow,
                        topk_out + (int64_t)t0 * topk,
                        d_run_val + (int64_t)t0 * topk,
                        d_run_min_u32 + t0,
                        pos_start + t0, j0, topk);
                }
                continue;
            }
            const int nr = tc * idx_heads;
            const __half* d_qh_t = d_qh + (int64_t)t0 * idx_q_stride;
            const __nv_bfloat16* w_t = w_idx + (int64_t)t0 * idx_heads;
            if (pf_mode == 2) {
                cublasHgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, jc, nr, idx_dim, &ha1,
                            kh_use, idx_dim, d_qh_t, idx_dim, &hb0, reinterpret_cast<__half*>(d_H), jc);
            } else {
                cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, jc, nr, idx_dim, &fa1,
                             kh_use, CUDA_R_16F, idx_dim, d_qh_t, CUDA_R_16F, idx_dim, &fb0,
                             d_H, CUDA_R_32F, jc, CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
            }
            if (!use_thresh || is_first) {
                if (pf_mode == 2) {
                    if (idx_heads == 4)
                        k_dsa_pf_relu_reduce<4, __half, true><<<dim3((jc + 255) / 256, tc), 256, 0, stream>>>(
                            reinterpret_cast<const __half*>(d_H), w_t, d_win_scores, j0, jc, jc, pos_start + t0, w_scale);
                    else
                        k_dsa_pf_relu_reduce<8, __half, true><<<dim3((jc + 255) / 256, tc), 256, 0, stream>>>(
                            reinterpret_cast<const __half*>(d_H), w_t, d_win_scores, j0, jc, jc, pos_start + t0, w_scale);
                } else {
                    if (idx_heads == 4)
                        k_dsa_pf_relu_reduce<4, float, true><<<dim3((jc + 255) / 256, tc), 256, 0, stream>>>(
                            reinterpret_cast<const float*>(d_H), w_t, d_win_scores, j0, jc, jc, pos_start + t0, w_scale);
                    else
                        k_dsa_pf_relu_reduce<8, float, true><<<dim3((jc + 255) / 256, tc), 256, 0, stream>>>(
                            reinterpret_cast<const float*>(d_H), w_t, d_win_scores, j0, jc, jc, pos_start + t0, w_scale);
                }
                if (jc > topk) {
                    k_dsa_chunk_select_local<<<tc, 256, 0, stream>>>(
                        d_win_scores, jc, d_cand_idx, pos_start + t0, j0, topk);
                }
                if (use_thresh) {
                    k_dsa_chunk_init_topk_tau<<<tc, 256, 0, stream>>>(
                        d_win_scores, jc, d_cand_idx,
                        topk_out + (int64_t)t0 * topk,
                        d_run_val + (int64_t)t0 * topk,
                        d_run_min_u32 + t0,
                        pos_start + t0, j0, topk);
                } else {
                    k_dsa_chunk_merge_topk<<<tc, 256, 0, stream>>>(
                        d_win_scores, jc, d_cand_idx,
                        topk_out + (int64_t)t0 * topk,
                        d_run_val + (int64_t)t0 * topk,
                        pos_start + t0, j0, topk, is_first);
                }
            } else {
                k_dsa_zero_tile_meta<<<1, 256, 0, stream>>>(d_cand_cnt, d_overflow, tc);
                if (pf_mode == 2) {
                    if (idx_heads == 4)
                        k_dsa_pf_relu_reduce_thresh<4, __half><<<dim3((jc + 255) / 256, tc), 256, 0, stream>>>(
                            reinterpret_cast<const __half*>(d_H), w_t, d_run_min_u32 + t0,
                            d_cand_idx, d_cand_val, d_cand_cnt, d_overflow, j0, jc, pos_start + t0, topk, w_scale);
                    else
                        k_dsa_pf_relu_reduce_thresh<8, __half><<<dim3((jc + 255) / 256, tc), 256, 0, stream>>>(
                            reinterpret_cast<const __half*>(d_H), w_t, d_run_min_u32 + t0,
                            d_cand_idx, d_cand_val, d_cand_cnt, d_overflow, j0, jc, pos_start + t0, topk, w_scale);
                    if (idx_heads == 4)
                        k_dsa_thresh_overflow_dump<4, __half><<<dim3((jc + 255) / 256, tc), 256, 0, stream>>>(
                            reinterpret_cast<const __half*>(d_H), w_t, d_overflow, d_win_scores, j0, jc, pos_start + t0, w_scale);
                    else
                        k_dsa_thresh_overflow_dump<8, __half><<<dim3((jc + 255) / 256, tc), 256, 0, stream>>>(
                            reinterpret_cast<const __half*>(d_H), w_t, d_overflow, d_win_scores, j0, jc, pos_start + t0, w_scale);
                } else {
                    if (idx_heads == 4)
                        k_dsa_pf_relu_reduce_thresh<4, float><<<dim3((jc + 255) / 256, tc), 256, 0, stream>>>(
                            reinterpret_cast<const float*>(d_H), w_t, d_run_min_u32 + t0,
                            d_cand_idx, d_cand_val, d_cand_cnt, d_overflow, j0, jc, pos_start + t0, topk, w_scale);
                    else
                        k_dsa_pf_relu_reduce_thresh<8, float><<<dim3((jc + 255) / 256, tc), 256, 0, stream>>>(
                            reinterpret_cast<const float*>(d_H), w_t, d_run_min_u32 + t0,
                            d_cand_idx, d_cand_val, d_cand_cnt, d_overflow, j0, jc, pos_start + t0, topk, w_scale);
                    if (idx_heads == 4)
                        k_dsa_thresh_overflow_dump<4, float><<<dim3((jc + 255) / 256, tc), 256, 0, stream>>>(
                            reinterpret_cast<const float*>(d_H), w_t, d_overflow, d_win_scores, j0, jc, pos_start + t0, w_scale);
                    else
                        k_dsa_thresh_overflow_dump<8, float><<<dim3((jc + 255) / 256, tc), 256, 0, stream>>>(
                            reinterpret_cast<const float*>(d_H), w_t, d_overflow, d_win_scores, j0, jc, pos_start + t0, w_scale);
                }
                if (jc > topk) {
                    k_dsa_chunk_select_local_if_ov<<<tc, 256, 0, stream>>>(
                        d_win_scores, jc, d_overflow, d_cand_idx, pos_start + t0, j0, topk);
                }
                k_dsa_chunk_merge_topk_thresh<<<tc, 256, 0, stream>>>(
                    d_win_scores, jc, d_cand_idx, d_cand_val, d_cand_cnt, d_overflow,
                    topk_out + (int64_t)t0 * topk,
                    d_run_val + (int64_t)t0 * topk,
                    d_run_min_u32 + t0,
                    pos_start + t0, j0, topk);
            }
        }
    }
}

// Roofline 16-Warp Shared-KV MQA FlashAttention (reads K,V ONCE across all 16 Q heads via LDG.E.128!)
// 16 warps (512 threads) = 16 Q heads; 32 lanes x 8 BF16s = 256 head_dim; 8 KV vectors per tile in 8 KiB smem!
__global__ void __launch_bounds__(512, 2)
k_mqa_attn_mqa16(const __nv_bfloat16* __restrict__ q,
                 const __nv_bfloat16* __restrict__ k_cache,
                 const __nv_bfloat16* __restrict__ v_cache,
                 const int32_t* __restrict__ sparse_idx,
                 int topk,
                 __nv_bfloat16* __restrict__ direct_out,
                 float* __restrict__ partial_out,
                 float* __restrict__ partial_ml,
                 int pos_start, int n_heads, int n_splits) {
    const int n_hg = n_heads >> 4; // 1 for Nano-95B (16h), 2 for Flash-422B (32h)
    const int t    = blockIdx.x / n_hg;
    const int hg   = blockIdx.x % n_hg;
    const int sp   = blockIdx.y;
    const int tid  = threadIdx.x;  // 0..511
    const int wid  = tid >> 5;     // 0..15 (local Q head)
    const int lane = tid & 31;     // 0..31 (8 dims/lane)
    const int h    = hg * 16 + wid;
    const int th   = t * n_heads + h;

    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ uint4 s_k[8][32];
    __shared__ uint4 s_v[8][32];
    __shared__ uint8_t s_valid[8];

    const float scale = 1.0f / 16.0f; // 1 / sqrt(256)
    const uint4 qb = __ldg(reinterpret_cast<const uint4*>(q + (int64_t)th * 256) + lane);
    const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
    const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
    const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
    const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
    const __half2 qh01 = __floats2half2_rn(q01.x * scale, q01.y * scale);
    const __half2 qh23 = __floats2half2_rn(q23.x * scale, q23.y * scale);
    const __half2 qh45 = __floats2half2_rn(q45.x * scale, q45.y * scale);
    const __half2 qh67 = __floats2half2_rn(q67.x * scale, q67.y * scale);

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    const int is_v_loader = tid >> 8;        // 0 -> K, 1 -> V
    const int ld_tk       = (tid >> 5) & 7;  // 0..7
    const int ld_d8       = tid & 31;        // 0..31

    for (int base = i0; base < i1; base += 8) {
        const int cnt = min(8, i1 - base);
        int kv_pos = -1;
        if (ld_tk < cnt) {
            kv_pos = sp_row ? __ldg(sp_row + base + ld_tk) : (base + ld_tk);
        }
        if (tid < 8) {
            const int vp = (tid < cnt) ? (sp_row ? __ldg(sp_row + base + tid) : (base + tid)) : -1;
            s_valid[tid] = (vp >= 0) ? 1 : 0;
        }
        if (kv_pos >= 0) {
            if (!is_v_loader) {
                const uint4 kb = __ldg(reinterpret_cast<const uint4*>(k_cache + (int64_t)kv_pos * 256) + ld_d8);
                const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
                const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
                const float2 k45 = nc_bf162_to_f32x2_dev(kb.z);
                const float2 k67 = nc_bf162_to_f32x2_dev(kb.w);
                __half2* sk_h2 = reinterpret_cast<__half2*>(&s_k[ld_tk][ld_d8]);
                sk_h2[0] = __floats2half2_rn(k01.x, k01.y);
                sk_h2[1] = __floats2half2_rn(k23.x, k23.y);
                sk_h2[2] = __floats2half2_rn(k45.x, k45.y);
                sk_h2[3] = __floats2half2_rn(k67.x, k67.y);
            } else {
                s_v[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint4*>(v_cache + (int64_t)kv_pos * 256) + ld_d8);
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            if (!s_valid[tk]) continue;
            const __half2* kh = reinterpret_cast<const __half2*>(&s_k[tk][lane]);
            __half2 acc = __hmul2(qh01, kh[0]);
            acc = __hfma2(qh23, kh[1], acc);
            acc = __hfma2(qh45, kh[2], acc);
            acc = __hfma2(qh67, kh[3], acc);
            float dot = __half2float(__low2half(acc)) + __half2float(__high2half(acc));
            float qk = warp_reduce_sum(dot);

            float new_max = fmaxf(m_max, qk);
            float alpha   = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - new_max);
            float p       = __expf(qk - new_max);

            const uint4 vb = s_v[tk][lane];
            const float2 v01 = nc_bf162_to_f32x2_dev(vb.x);
            const float2 v23 = nc_bf162_to_f32x2_dev(vb.y);
            const float2 v45 = nc_bf162_to_f32x2_dev(vb.z);
            const float2 v67 = nc_bf162_to_f32x2_dev(vb.w);

            a0 = fmaf(a0, alpha, p * v01.x);
            a1 = fmaf(a1, alpha, p * v01.y);
            a2 = fmaf(a2, alpha, p * v23.x);
            a3 = fmaf(a3, alpha, p * v23.y);
            a4 = fmaf(a4, alpha, p * v45.x);
            a5 = fmaf(a5, alpha, p * v45.y);
            a6 = fmaf(a6, alpha, p * v67.x);
            a7 = fmaf(a7, alpha, p * v67.y);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        uint4 ob;
        ob.x = nc_f32x2_to_bf162_bits(a0 * inv_l, a1 * inv_l);
        ob.y = nc_f32x2_to_bf162_bits(a2 * inv_l, a3 * inv_l);
        ob.z = nc_f32x2_to_bf162_bits(a4 * inv_l, a5 * inv_l);
        ob.w = nc_f32x2_to_bf162_bits(a6 * inv_l, a7 * inv_l);
        reinterpret_cast<uint4*>(direct_out + (int64_t)th * 256)[lane] = ob;
    } else {
        float* po = partial_out + ((int64_t)th * n_splits + sp) * 256 + lane * 8;
        reinterpret_cast<float4*>(po)[0] = make_float4(a0, a1, a2, a3);
        reinterpret_cast<float4*>(po)[1] = make_float4(a4, a5, a6, a7);
        if (lane == 0) {
            int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
            partial_ml[ml_idx + 0] = m_max;
            partial_ml[ml_idx + 1] = l_sum;
        }
    }
}

__global__ void k_mqa_attn_split(const __nv_bfloat16* __restrict__ q,
                                 const __nv_bfloat16* __restrict__ k_cache,
                                 const __nv_bfloat16* __restrict__ v_cache,
                                 const int32_t* __restrict__ sparse_idx,
                                 int topk,
                                 float* __restrict__ partial_out,
                                 float* __restrict__ partial_ml,
                                 int pos_start, int n_heads, int n_splits) {
    const int th    = blockIdx.x;
    const int sp    = blockIdx.y;
    const int t     = th / n_heads;
    const int d     = threadIdx.x; // 0..255
    const int lane  = d & 31;
    const int wid   = d >> 5;

    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ float s_dot[8];
    const float scale = rsqrtf(256.0f);
    const float q_val = nc_bf16_to_f32_dev(q[(int64_t)th * 256 + d]) * scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    for (int i = i0; i < i1; ++i) {
        int kv_pos = sp_row ? sp_row[i] : i;
        if (kv_pos < 0) continue;
        float k_val = nc_bf16_to_f32_dev(k_cache[(int64_t)kv_pos * 256 + d]);
        float dot = warp_reduce_sum(q_val * k_val);
        if (lane == 0) s_dot[wid] = dot;
        __syncthreads();
        float qk = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]
                 + s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7];

        float new_max = fmaxf(m_max, qk);
        float alpha   = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        float p       = expf(qk - new_max);
        float v_val   = nc_bf16_to_f32_dev(v_cache[(int64_t)kv_pos * 256 + d]);
        acc   = fmaf(acc, alpha, p * v_val);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_max;
        __syncthreads();
    }

    int64_t out_idx = ((int64_t)th * n_splits + sp) * 256 + d;
    partial_out[out_idx] = acc;
    if (d == 0) {
        int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
        partial_ml[ml_idx + 0] = m_max;
        partial_ml[ml_idx + 1] = l_sum;
    }
}

__global__ void k_mqa_attn_merge(const float* __restrict__ partial_out,
                                 const float* __restrict__ partial_ml,
                                 __nv_bfloat16* __restrict__ out,
                                 int n_splits,
                                 uint8_t* __restrict__ out_act_q8, int K_tot, size_t dsz) {
    const int th = blockIdx.x;
    const int d  = threadIdx.x;

    float g_sum = 0.0f;
    float g_acc = 0.0f;
    if (n_splits <= 128 && blockDim.x == 256) {
        // P5-6 K5-4: Cooperative smem partial_ml + single expf/split broadcast (256x fewer MUFU.EX2, 0-ULP KL=0!).
        __shared__ float s_m[128];
        __shared__ float s_w[128];
        __shared__ float s_red[8];
        const int lane = d & 31;
        const int wid  = d >> 5;
        float lm = -FLT_MAX;
        float ll = 0.0f;
        if (d < n_splits) {
            const int64_t ml_i = ((int64_t)th * n_splits + d) * 2;
            lm = __ldg(partial_ml + ml_i + 0);
            ll = __ldg(partial_ml + ml_i + 1);
            s_m[d] = lm;
        }
        lm = warp_reduce_max(lm);
        if (lane == 0) s_red[wid] = lm;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_red[lane] : -FLT_MAX;
            v = warp_reduce_max(v);
            if (lane == 0) s_red[0] = v;
        }
        __syncthreads();
        const float g_max = s_red[0];
        float lw = 0.0f;
        float ls = 0.0f;
        if (d < n_splits && ll > 0.0f) {
            lw = expf(s_m[d] - g_max);
            ls = ll * lw;
        }
        if (d < n_splits) s_w[d] = lw;
        ls = warp_reduce_sum(ls);
        if (lane == 0) s_red[wid] = ls;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_red[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) s_red[0] = v;
        }
        __syncthreads();
        g_sum = s_red[0];
        const float* po_base = partial_out + (int64_t)th * n_splits * 256 + d;
        for (int sp = 0; sp < n_splits; ++sp) {
            const float w = s_w[sp];
            if (w > 0.0f) {
                g_acc = fmaf(po_base[(int64_t)sp * 256], w, g_acc);
            }
        }
    } else {
        float g_max = -FLT_MAX;
        for (int sp = 0; sp < n_splits; ++sp) {
            float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
            if (m > g_max) g_max = m;
        }
        for (int sp = 0; sp < n_splits; ++sp) {
            float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
            float l = partial_ml[((int64_t)th * n_splits + sp) * 2 + 1];
            if (l > 0.0f) {
                float w = expf(m - g_max);
                g_sum = fmaf(l, w, g_sum);
                g_acc = fmaf(partial_out[((int64_t)th * n_splits + sp) * 256 + d], w, g_acc);
            }
        }
    }
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(g_sum > 0.0f ? (g_acc / g_sum) : 0.0f);
    int64_t idx = (int64_t)th * 256 + d;
    out[idx] = ob;
    if (out_act_q8 != nullptr) {
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), (int)(idx >> 5), d & 31, out_act_q8, K_tot, dsz);
    }
}

static inline bool nc_mqa_r2_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_MQA_R2");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}
static inline int nc_mqa_r2_tile_env() {
    static const int t = [] {
        const char* v = std::getenv("STRATA_NC_MQA_R2_TILE");
        int x = (v && *v) ? std::atoi(v) : 8;
        return (x >= 16) ? 16 : 8;
    }();
    return t;
}

// Round 2 sm_60 MQA-16 block-tiled online softmax (TILE=16, HPW=2 heads/warp -> 2x fewer V smem/bf16->f32,
// exp2f with log2(e) pre-folded in Q, 1 accumulator rescale per 16 tokens, 0 spills, wave-matched n_splits=112/T!).
// GPU2 T=3 topk=2048: 111.91 -> 70.3 us (1.59x, -0.333 ms/8L at ALL ctx >= 4K!).
template <int TILE, int HPW>
__global__ void __launch_bounds__(512 / HPW, (TILE == 8) ? 3 : 2)
k_mqa_attn_mqa16_r2(const __nv_bfloat16* __restrict__ q,
                    const __nv_bfloat16* __restrict__ k_cache,
                    const __nv_bfloat16* __restrict__ v_cache,
                    const int32_t* __restrict__ sparse_idx,
                    int topk,
                    __nv_bfloat16* __restrict__ direct_out,
                    float* __restrict__ partial_out,
                    float* __restrict__ partial_ml,
                    int pos_start, int n_heads, int n_splits) {
    constexpr int WPB = 16 / HPW;
    constexpr int THRS = WPB * 32;
    const int n_hg = n_heads >> 4;
    const int t    = blockIdx.x / n_hg;
    const int hg   = blockIdx.x % n_hg;
    const int sp   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ __half2 s_k[TILE][32][4];
    __shared__ uint4   s_v[TILE][32];
    __shared__ uint8_t s_valid[TILE];

    constexpr float sc_log2 = (1.0f / 16.0f) * 1.4426950408889634f;
    __half2 qh0[HPW], qh1[HPW], qh2[HPW], qh3[HPW];
    float m_max[HPW], l_sum[HPW];
    float a0[HPW], a1[HPW], a2[HPW], a3[HPW], a4[HPW], a5[HPW], a6[HPW], a7[HPW];
    #pragma unroll
    for (int j = 0; j < HPW; ++j) {
        const int th = t * n_heads + hg * 16 + wid * HPW + j;
        const uint4 qb = __ldg(reinterpret_cast<const uint4*>(q + (int64_t)th * 256) + lane);
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
        const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
        const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
        qh0[j] = __floats2half2_rn(q01.x * sc_log2, q01.y * sc_log2);
        qh1[j] = __floats2half2_rn(q23.x * sc_log2, q23.y * sc_log2);
        qh2[j] = __floats2half2_rn(q45.x * sc_log2, q45.y * sc_log2);
        qh3[j] = __floats2half2_rn(q67.x * sc_log2, q67.y * sc_log2);
        m_max[j] = -1e30f;
        l_sum[j] = 0.0f;
        a0[j] = a1[j] = a2[j] = a3[j] = a4[j] = a5[j] = a6[j] = a7[j] = 0.0f;
    }

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    for (int base = i0; base < i1; base += TILE) {
        const int cnt = min(TILE, i1 - base);
        for (int idx = tid; idx < cnt * 64; idx += THRS) {
            const int is_v = idx >= cnt * 32;
            const int rem  = is_v ? (idx - cnt * 32) : idx;
            const int tk   = rem >> 5;
            const int d8   = rem & 31;
            const int kv_pos = sp_row ? __ldg(sp_row + base + tk) : (base + tk);
            if (!is_v && d8 == 0) s_valid[tk] = (kv_pos >= 0) ? 1 : 0;
            if (kv_pos >= 0) {
                if (!is_v) {
                    const uint4 kb = __ldg(reinterpret_cast<const uint4*>(k_cache + (int64_t)kv_pos * 256) + d8);
                    const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
                    const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
                    const float2 k45 = nc_bf162_to_f32x2_dev(kb.z);
                    const float2 k67 = nc_bf162_to_f32x2_dev(kb.w);
                    s_k[tk][d8][0] = __floats2half2_rn(k01.x, k01.y);
                    s_k[tk][d8][1] = __floats2half2_rn(k23.x, k23.y);
                    s_k[tk][d8][2] = __floats2half2_rn(k45.x, k45.y);
                    s_k[tk][d8][3] = __floats2half2_rn(k67.x, k67.y);
                } else {
                    s_v[tk][d8] = __ldg(reinterpret_cast<const uint4*>(v_cache + (int64_t)kv_pos * 256) + d8);
                }
            }
        }
        __syncthreads();

        float qk_tile[HPW][TILE];
        float tmax[HPW];
        #pragma unroll
        for (int j = 0; j < HPW; ++j) tmax[j] = m_max[j];
        for (int tk = 0; tk < cnt; ++tk) {
            if (!s_valid[tk]) {
                #pragma unroll
                for (int j = 0; j < HPW; ++j) qk_tile[j][tk] = -1e30f;
                continue;
            }
            const __half2 k0 = s_k[tk][lane][0], k1 = s_k[tk][lane][1], k2 = s_k[tk][lane][2], k3 = s_k[tk][lane][3];
            #pragma unroll
            for (int j = 0; j < HPW; ++j) {
                __half2 acc = __hfma2(qh3[j], k3, __hfma2(qh2[j], k2, __hfma2(qh1[j], k1, __hmul2(qh0[j], k0))));
                const float2 af = __half22float2(acc);
                const float qk = warp_reduce_sum(af.x + af.y);
                qk_tile[j][tk] = qk;
                tmax[j] = fmaxf(tmax[j], qk);
            }
        }
        #pragma unroll
        for (int j = 0; j < HPW; ++j) {
            const float alpha = (m_max[j] <= -1e29f) ? 0.0f : exp2f(m_max[j] - tmax[j]);
            a0[j] *= alpha; a1[j] *= alpha; a2[j] *= alpha; a3[j] *= alpha;
            a4[j] *= alpha; a5[j] *= alpha; a6[j] *= alpha; a7[j] *= alpha;
            l_sum[j] *= alpha;
            m_max[j] = tmax[j];
        }
        for (int tk = 0; tk < cnt; ++tk) {
            if (!s_valid[tk]) continue;
            const uint4 vb = s_v[tk][lane];
            const float2 v01 = nc_bf162_to_f32x2_dev(vb.x);
            const float2 v23 = nc_bf162_to_f32x2_dev(vb.y);
            const float2 v45 = nc_bf162_to_f32x2_dev(vb.z);
            const float2 v67 = nc_bf162_to_f32x2_dev(vb.w);
            #pragma unroll
            for (int j = 0; j < HPW; ++j) {
                const float p = exp2f(qk_tile[j][tk] - m_max[j]);
                a0[j] = fmaf(p, v01.x, a0[j]); a1[j] = fmaf(p, v01.y, a1[j]);
                a2[j] = fmaf(p, v23.x, a2[j]); a3[j] = fmaf(p, v23.y, a3[j]);
                a4[j] = fmaf(p, v45.x, a4[j]); a5[j] = fmaf(p, v45.y, a5[j]);
                a6[j] = fmaf(p, v67.x, a6[j]); a7[j] = fmaf(p, v67.y, a7[j]);
                l_sum[j] += p;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < HPW; ++j) {
        const int th = t * n_heads + hg * 16 + wid * HPW + j;
        if (n_splits == 1) {
            const float inv_l = (l_sum[j] > 0.0f) ? (1.0f / l_sum[j]) : 0.0f;
            uint4 ob;
            ob.x = nc_f32x2_to_bf162_bits(a0[j] * inv_l, a1[j] * inv_l);
            ob.y = nc_f32x2_to_bf162_bits(a2[j] * inv_l, a3[j] * inv_l);
            ob.z = nc_f32x2_to_bf162_bits(a4[j] * inv_l, a5[j] * inv_l);
            ob.w = nc_f32x2_to_bf162_bits(a6[j] * inv_l, a7[j] * inv_l);
            reinterpret_cast<uint4*>(direct_out + (int64_t)th * 256)[lane] = ob;
        } else {
            const float m_ln = (m_max[j] <= -1e29f) ? -FLT_MAX : (m_max[j] * 0.6931471805599453f);
            float* po = partial_out + ((int64_t)th * n_splits + sp) * 256 + lane * 8;
            reinterpret_cast<float4*>(po)[0] = make_float4(a0[j], a1[j], a2[j], a3[j]);
            reinterpret_cast<float4*>(po)[1] = make_float4(a4[j], a5[j], a6[j], a7[j]);
            if (lane == 0) {
                const int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
                partial_ml[ml_idx + 0] = m_ln;
                partial_ml[ml_idx + 1] = l_sum[j];
            }
        }
    }
}

static inline bool nc_pf_qsa2_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_PF_QSA2");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

// P7-9b (404-engine q4e_pf.cuh k_pf_qsa2 port, strictly KL=0):
// 64-thread (2-warp), 4 CTAs/SM (16 KB smem, ~252 regs, 0 spills on sm_60), 8 heads/CTA.
// Processes sparse DSA prefill in 32-key tiles (4x 8-row sub-steps):
//   - Resolves sparse_idx[] ONCE per 32-key tile via __shfl_sync + __ballot_sync vmask
//   - Overlaps next 8-row BF16 K/V global load (raw[4]) with current step dot/PV compute
//   - Quarter-turn bank rotation on buf[8][64] (no Pascal register-bank clashes on Q*K)
//   - Full FP32 QK + FP32 PV + FP32 online softmax (strictly KL=0, >= r2 accuracy)
__global__ void __launch_bounds__(64, 4)
k_dsa_pf_qsa2_sm60(const __nv_bfloat16* __restrict__ q,
                   const __nv_bfloat16* __restrict__ k_cache,
                   const __nv_bfloat16* __restrict__ v_cache,
                   const int32_t* __restrict__ sparse_idx,
                   int topk,
                   __nv_bfloat16* __restrict__ direct_out,
                   float* __restrict__ partial_out,
                   float* __restrict__ partial_ml,
                   int n_heads, int n_splits) {
    const int n_hg8 = n_heads >> 3;
    const int t     = blockIdx.x / n_hg8;
    const int hg8   = blockIdx.x % n_hg8;
    const int sp    = blockIdx.y;
    const int tid   = threadIdx.x;
    const int w     = tid >> 5;
    const int lane  = tid & 31;

    const int chunk = (topk + n_splits - 1) / n_splits;
    const int i0    = sp * chunk;
    const int i1    = min(i0 + chunk, topk);
    if (i0 >= i1) {
        if (n_splits == 1) {
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                const int th = t * n_heads + hg8 * 8 + h;
                reinterpret_cast<uint2*>(direct_out + (int64_t)th * 256)[tid] = make_uint2(0u, 0u);
            }
        } else {
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                const int th = t * n_heads + hg8 * 8 + h;
                float* po = partial_out + ((int64_t)th * n_splits + sp) * 256 + tid * 4;
                *reinterpret_cast<float4*>(po) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
            if (lane == 0) {
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const int th = t * n_heads + hg8 * 8 + 4 * w + h;
                    const int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
                    partial_ml[ml_idx + 0] = -FLT_MAX;
                    partial_ml[ml_idx + 1] = 0.0f;
                }
            }
        }
        return;
    }

    __shared__ __align__(16) float4 buf[8][64]; // 8 KB: 8 rows x 256 elems (f32)
    __shared__ __align__(16) float4 P[32][16];  // 8 KB: slice partials, then e and fo

    const int ds = tid & 7;
    const int kp = (tid >> 3) & 3;
    float4 qr[4][8];
    {
        const int h_base = t * n_heads + hg8 * 8 + 4 * w;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint4* qp = reinterpret_cast<const uint4*>(q + (int64_t)(h_base + h) * 256 + 32 * ds);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 qv = __ldg(qp + i);
                const float2 f0 = nc_bf162_to_f32x2_dev(qv.x);
                const float2 f1 = nc_bf162_to_f32x2_dev(qv.y);
                const float2 f2 = nc_bf162_to_f32x2_dev(qv.z);
                const float2 f3 = nc_bf162_to_f32x2_dev(qv.w);
                qr[h][2 * i + 0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                qr[h][2 * i + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
            }
        }
    }

    float acc[8][4], m[4], l[4];
    #pragma unroll
    for (int h = 0; h < 8; ++h)
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[h][c] = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) { m[h] = -1e30f; l[h] = 0.0f; }

    constexpr float sc_log2 = (1.0f / 16.0f) * 1.4426950408889634f;
    const int32_t* sp_row = sparse_idx + (int64_t)t * topk;

    auto resolve_tile = [&](int base, int jn, uint32_t& vmask) -> int {
        const int pos = (lane < jn) ? __ldg(sp_row + base + lane) : -1;
        vmask = __ballot_sync(0xffffffffu, pos >= 0);
        return pos;
    };

    uint4 raw[4];
    auto load_step = [&](int rr, int k, bool is_v) {
        const __nv_bfloat16* src = is_v ? v_cache : k_cache;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int kvp = __shfl_sync(0xffffffffu, rr, 8 * k + 4 * w + r);
            if (kvp >= 0) raw[r] = __ldg(reinterpret_cast<const uint4*>(src + (int64_t)kvp * 256) + lane);
            else          raw[r] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto turn = [](const float4& v) { return make_float4(v.y, v.z, v.w, v.x); };
    auto store_step = [&]() {
        const int d0 = lane >> 2;
        const int i0_s = 2 * (lane & 3);
        const int c0 = 8 * d0 + ((i0_s + d0) & 7);
        const int c1 = 8 * d0 + ((i0_s + 1 + d0) & 7);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float2 f0 = nc_bf162_to_f32x2_dev(raw[r].x);
            const float2 f1 = nc_bf162_to_f32x2_dev(raw[r].y);
            const float2 f2 = nc_bf162_to_f32x2_dev(raw[r].z);
            const float2 f3 = nc_bf162_to_f32x2_dev(raw[r].w);
            buf[4 * w + r][c0] = turn(make_float4(f0.x, f0.y, f1.x, f1.y));
            buf[4 * w + r][c1] = turn(make_float4(f2.x, f2.y, f3.x, f3.y));
        }
    };

    const int vq = 8 * (tid >> 3) + (((tid & 7) + (tid >> 3)) & 7);
    int cbase = i0;
    int cjn   = min(32, i1 - cbase);
    uint32_t cmask = 0u;
    int rc = resolve_tile(cbase, cjn, cmask);
    load_step(rc, 0, false);

    while (cbase < i1) {
        const int nst = (cjn + 7) >> 3;
        for (int k = 0; k < nst; ++k) {
            __syncthreads();
            store_step();
            __syncthreads();
            load_step(rc, (k + 1 < nst) ? (k + 1) : 0, (k + 1 == nst));
            float sc[2][4];
            #pragma unroll
            for (int e = 0; e < 2; ++e)
                #pragma unroll
                for (int h = 0; h < 4; ++h) sc[e][h] = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int col = 8 * ds + ((i + ds) & 7);
                const float4 k0 = buf[2 * kp][col];
                const float4 k1 = buf[2 * kp + 1][col];
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float4 q4 = qr[h][i];
                    sc[0][h] = fmaf(q4.x, k0.w, fmaf(q4.y, k0.x, fmaf(q4.z, k0.y, fmaf(q4.w, k0.z, sc[0][h]))));
                    sc[1][h] = fmaf(q4.x, k1.w, fmaf(q4.y, k1.x, fmaf(q4.z, k1.y, fmaf(q4.w, k1.z, sc[1][h]))));
                }
            }
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int key = 8 * k + 2 * kp + e;
                P[key][(2 * ds + (w ^ (ds >> 2))) ^ (key & 7)] = make_float4(sc[e][0], sc[e][1], sc[e][2], sc[e][3]);
            }
        }

        const int nbase = cbase + 32;
        const bool more = (nbase < i1);
        int njn = 0, rn = -1;
        uint32_t nmask = 0u;
        if (more) {
            njn = min(32, i1 - nbase);
            rn = resolve_tile(nbase, njn, nmask);
        }

        __syncthreads();
        {
            float sv[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int s8 = 0; s8 < 8; ++s8) {
                const float4 p = P[lane][(2 * s8 + (w ^ (s8 >> 2))) ^ (lane & 7)];
                sv[0] += p.x; sv[1] += p.y; sv[2] += p.z; sv[3] += p.w;
            }
            const bool valid = (lane < cjn) && (((cmask >> lane) & 1u) != 0u);
            float ef[4], fof[4];
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float sh = valid ? (sv[h] * sc_log2) : -1e30f;
                float mt = sh;
                #pragma unroll
                for (int o = 16; o; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
                const float ev = valid ? exp2f(sh - mt) : 0.0f;
                float lt = ev;
                #pragma unroll
                for (int o = 16; o; o >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, o);
                const float nm = fmaxf(m[h], mt);
                const bool empty = (nm <= -1e29f);
                const float fo = (m[h] <= -1e29f || empty) ? 0.0f : exp2f(m[h] - nm);
                const float fc = (mt <= -1e29f || empty) ? 0.0f : exp2f(mt - nm);
                l[h] = fmaf(l[h], fo, lt * fc);
                m[h] = nm;
                ef[h] = ev * fc;
                fof[h] = fo;
            }
            P[lane][w ^ (lane & 7)] = make_float4(ef[0], ef[1], ef[2], ef[3]);
            if (lane == 0) P[0][2 + w] = make_float4(fof[0], fof[1], fof[2], fof[3]);
        }

        for (int k = 0; k < nst; ++k) {
            __syncthreads();
            store_step();
            __syncthreads();
            const bool last = (k + 1 == nst);
            if (!last || more) load_step(last ? rn : rc, last ? 0 : (k + 1), !last);
            if (k == 0) {
                const float4 f0 = P[0][2], f1 = P[0][3];
                const float f[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
                #pragma unroll
                for (int h = 0; h < 8; ++h)
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) acc[h][c] *= f[h];
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int key = 8 * k + j;
                if (key < cjn) {
                    const float4 v = buf[j][vq];
                    const float4 e0 = P[key][j];
                    const float4 e1 = P[key][1 ^ j];
                    const float e[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
                    #pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        acc[h][0] = fmaf(e[h], v.w, acc[h][0]);
                        acc[h][1] = fmaf(e[h], v.x, acc[h][1]);
                        acc[h][2] = fmaf(e[h], v.y, acc[h][2]);
                        acc[h][3] = fmaf(e[h], v.z, acc[h][3]);
                    }
                }
            }
        }
        cbase = nbase;
        cjn   = njn;
        cmask = nmask;
        rc    = rn;
    }

    if (n_splits == 1) {
        // Exchange warp 0/1 m,l via P[0][0..1] (unused after loop) so all 64 threads write all 8 heads.
        __syncthreads();
        if (lane == 0) {
            P[0][w] = make_float4(l[0], l[1], l[2], l[3]);
        }
        __syncthreads();
        const float4 l0 = P[0][0], l1 = P[0][1];
        const float lv[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float inv_l = (lv[h] > 0.0f) ? (1.0f / lv[h]) : 0.0f;
            const uint2 ob = make_uint2(
                nc_f32x2_to_bf162_bits(acc[h][0] * inv_l, acc[h][1] * inv_l),
                nc_f32x2_to_bf162_bits(acc[h][2] * inv_l, acc[h][3] * inv_l));
            const int th = t * n_heads + hg8 * 8 + h;
            reinterpret_cast<uint2*>(direct_out + (int64_t)th * 256)[tid] = ob;
        }
    } else {
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            const int th = t * n_heads + hg8 * 8 + h;
            float* po = partial_out + ((int64_t)th * n_splits + sp) * 256 + tid * 4;
            *reinterpret_cast<float4*>(po) = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
        }
        if (lane == 0) {
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int th = t * n_heads + hg8 * 8 + 4 * w + h;
                const float m_ln = (m[h] <= -1e29f) ? -FLT_MAX : (m[h] * 0.6931471805599453f);
                const int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
                partial_ml[ml_idx + 0] = m_ln;
                partial_ml[ml_idx + 1] = l[h];
            }
        }
    }
}

static inline int nc_mqa_pf_mode() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = std::getenv("STRATA_NC_MQA_PF");
        cached = (v && *v) ? std::atoi(v) : 1; // 0=off, 1=Ex32 QK+PV lossless (cos=0.9999996), 2=Ex32 QK + H16 PV
    }
    return cached;
}

__global__ void __launch_bounds__(256)
k_mqa_pf_bf16_to_f16_sc(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n8, float sc) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n8) return;
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(in) + i);
    const float2 f0 = nc_bf162_to_f32x2_dev(bv.x);
    const float2 f1 = nc_bf162_to_f32x2_dev(bv.y);
    const float2 f2 = nc_bf162_to_f32x2_dev(bv.z);
    const float2 f3 = nc_bf162_to_f32x2_dev(bv.w);
    const __half2 h0 = __floats2half2_rn(f0.x * sc, f0.y * sc);
    const __half2 h1 = __floats2half2_rn(f1.x * sc, f1.y * sc);
    const __half2 h2 = __floats2half2_rn(f2.x * sc, f2.y * sc);
    const __half2 h3 = __floats2half2_rn(f3.x * sc, f3.y * sc);
    uint4 o;
    memcpy(&o.x, &h0, 4); memcpy(&o.y, &h1, 4); memcpy(&o.z, &h2, 4); memcpy(&o.w, &h3, 4);
    reinterpret_cast<uint4*>(out)[i] = o;
}

__global__ void __launch_bounds__(256)
k_mqa_pf_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n8) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n8) return;
    const uint4 hv = __ldg(reinterpret_cast<const uint4*>(in) + i);
    __half2 h0, h1, h2, h3;
    memcpy(&h0, &hv.x, 4); memcpy(&h1, &hv.y, 4); memcpy(&h2, &hv.z, 4); memcpy(&h3, &hv.w, 4);
    const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
    uint4 o;
    o.x = nc_f32x2_to_bf162_bits(f0.x, f0.y);
    o.y = nc_f32x2_to_bf162_bits(f1.x, f1.y);
    o.z = nc_f32x2_to_bf162_bits(f2.x, f2.y);
    o.w = nc_f32x2_to_bf162_bits(f3.x, f3.y);
    reinterpret_cast<uint4*>(out)[i] = o;
}

__global__ void __launch_bounds__(256)
k_mqa_pf_f32_to_bf16(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n4) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n4) return;
    const float4 v = reinterpret_cast<const float4*>(in)[i];
    uint2 o;
    o.x = nc_f32x2_to_bf162_bits(v.x, v.y);
    o.y = nc_f32x2_to_bf162_bits(v.z, v.w);
    reinterpret_cast<uint2*>(out)[i] = o;
}

// Causal FP32-score softmax -> FP16 P (kv_pad multiple of 4, <= 2048; zeros [kv_len, kv_pad))
__global__ void __launch_bounds__(256)
k_mqa_pf_softmax_f32_to_f16(const float* __restrict__ S, __half* __restrict__ P,
                            int kv_pad, int pos_t0, int n_heads) {
    const int r = blockIdx.x;
    const int t = r / n_heads;
    const int kv_len = pos_t0 + t + 1;
    const float4* s4 = reinterpret_cast<const float4*>(S + (int64_t)r * kv_pad);
    uint2* p4 = reinterpret_cast<uint2*>(P + (int64_t)r * kv_pad);
    const int kv4 = kv_pad >> 2;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float v0[4] = {0.f, 0.f, 0.f, 0.f};
    float v1[4] = {0.f, 0.f, 0.f, 0.f};
    float mx = -FLT_MAX;
    if (tid < kv4) {
        const float4 a = s4[tid];
        v0[0] = a.x; v0[1] = a.y; v0[2] = a.z; v0[3] = a.w;
        const int j0 = tid << 2;
        #pragma unroll
        for (int k = 0; k < 4; ++k) if (j0 + k < kv_len) mx = fmaxf(mx, v0[k]);
    }
    if (tid + 256 < kv4) {
        const float4 b = s4[tid + 256];
        v1[0] = b.x; v1[1] = b.y; v1[2] = b.z; v1[3] = b.w;
        const int j0 = (tid + 256) << 2;
        #pragma unroll
        for (int k = 0; k < 4; ++k) if (j0 + k < kv_len) mx = fmaxf(mx, v1[k]);
    }
    mx = warp_reduce_max(mx);
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    if (lane == 0) s_max[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_max[lane] : -FLT_MAX;
        v = warp_reduce_max(v);
        if (lane == 0) s_max[0] = v;
    }
    __syncthreads();
    const float rmax = s_max[0];
    constexpr float LOG2E = 1.4426950408889634f;
    float sum = 0.0f;
    if (tid < kv4) {
        const int j0 = tid << 2;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (j0 + k < kv_len) { const float p = exp2f((v0[k] - rmax) * LOG2E); v0[k] = p; sum += p; }
            else v0[k] = 0.0f;
        }
    }
    if (tid + 256 < kv4) {
        const int j0 = (tid + 256) << 2;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (j0 + k < kv_len) { const float p = exp2f((v1[k] - rmax) * LOG2E); v1[k] = p; sum += p; }
            else v1[k] = 0.0f;
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) s_sum[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_sum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_sum[0] = (v > 0.0f) ? (1.0f / v) : 0.0f;
    }
    __syncthreads();
    const float inv = s_sum[0];
    if (tid < kv4) {
        const __half2 h0 = __floats2half2_rn(v0[0] * inv, v0[1] * inv);
        const __half2 h1 = __floats2half2_rn(v0[2] * inv, v0[3] * inv);
        uint2 o; memcpy(&o.x, &h0, 4); memcpy(&o.y, &h1, 4);
        p4[tid] = o;
    }
    if (tid + 256 < kv4) {
        const __half2 h0 = __floats2half2_rn(v1[0] * inv, v1[1] * inv);
        const __half2 h1 = __floats2half2_rn(v1[2] * inv, v1[3] * inv);
        uint2 o; memcpy(&o.x, &h0, 4); memcpy(&o.y, &h1, 4);
        p4[tid + 256] = o;
    }
}

void nc_mqa_attention(const __nv_bfloat16* q,
                      const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                      const int32_t* sparse_idx, int topk,
                      __nv_bfloat16* out,
                      float* split_out_scratch, float* split_ml_scratch,
                      int pos_start, int T, int n_heads, int head_dim,
                      cudaStream_t stream,
                      uint8_t* out_act_q8,
                      cublasHandle_t cublas,
                      void* pf_scratch,
                      size_t pf_scratch_bytes) {
    int max_kv = sparse_idx ? topk : (pos_start + T);
    const int K_tot = n_heads * head_dim;
    if (head_dim == 256 && (n_heads & 15) == 0) {
        // Dense causal prefill: cuBLAS Ex32 QK + FP32 causal softmax + Ex32 PV (0 extra VRAM, 3.34x-3.55x, cos=0.9999996!)
        const int pf_mode = nc_mqa_pf_mode();
        if (pf_mode > 0 && !sparse_idx && cublas && pf_scratch && nc_dsa_is_sm60_cached() &&
            T >= 32 && max_kv <= 2048 &&
            ((((uintptr_t)q | (uintptr_t)k_cache | (uintptr_t)v_cache | (uintptr_t)out | (uintptr_t)pf_scratch) & 15u) == 0u)) {
            const int kv_tot = pos_start + T;
            const int kv_pad_max = (kv_tot + 3) & ~3;
            const size_t q_bytes  = (size_t)T * K_tot * sizeof(__half);
            const size_t kv_bytes = (size_t)kv_tot * head_dim * sizeof(__half);
            const size_t fixed_bytes = ((q_bytes + 255u) & ~size_t(255)) +
                                       2u * ((kv_bytes + 255u) & ~size_t(255));
            const size_t per_tok_bytes = (size_t)n_heads * (
                (size_t)kv_pad_max * (sizeof(float) + sizeof(__half)) +
                (size_t)head_dim * ((pf_mode == 2) ? sizeof(__half) : sizeof(float)));
            if (pf_scratch_bytes >= fixed_bytes + 32u * per_tok_bytes) {
                const size_t rem = pf_scratch_bytes - fixed_bytes;
                int tile_t = (int)std::min<size_t>(256u, (size_t)T);
                while (tile_t > 32 && (size_t)tile_t * per_tok_bytes > rem) tile_t >>= 1;
                if ((size_t)tile_t * per_tok_bytes <= rem) {
                    uint8_t* ptr = reinterpret_cast<uint8_t*>(pf_scratch);
                    __half* d_qh = reinterpret_cast<__half*>(ptr);
                    ptr += (q_bytes + 255u) & ~size_t(255);
                    __half* d_kh = reinterpret_cast<__half*>(ptr);
                    ptr += (kv_bytes + 255u) & ~size_t(255);
                    __half* d_vh = reinterpret_cast<__half*>(ptr);
                    ptr += (kv_bytes + 255u) & ~size_t(255);
                    const size_t sf_bytes = (((size_t)tile_t * n_heads * kv_pad_max * sizeof(float)) + 255u) & ~size_t(255);
                    const size_t ph_bytes = (((size_t)tile_t * n_heads * kv_pad_max * sizeof(__half)) + 255u) & ~size_t(255);
                    float*  d_Sf = reinterpret_cast<float*>(ptr);  ptr += sf_bytes;
                    __half* d_Ph = reinterpret_cast<__half*>(ptr); ptr += ph_bytes;
                    void*   d_Ot = ptr;

                    const int64_t q8 = ((int64_t)T * K_tot) >> 3;
                    const int64_t k8 = ((int64_t)kv_tot * head_dim) >> 3;
                    k_mqa_pf_bf16_to_f16_sc<<<(int)((q8 + 255) / 256), 256, 0, stream>>>(q, d_qh, q8, 1.0f / 16.0f);
                    k_mqa_pf_bf16_to_f16_sc<<<(int)((k8 + 255) / 256), 256, 0, stream>>>(k_cache, d_kh, k8, 1.0f);
                    k_mqa_pf_bf16_to_f16_sc<<<(int)((k8 + 255) / 256), 256, 0, stream>>>(v_cache, d_vh, k8, 1.0f);

                    cublasSetStream(cublas, stream);
                    const float fa1 = 1.0f, fb0 = 0.0f;
                    const __half ha1 = __float2half(1.0f), hb0 = __float2half(0.0f);
                    for (int t0 = 0; t0 < T; t0 += tile_t) {
                        const int tc = (t0 + tile_t <= T) ? tile_t : (T - t0);
                        const int nr = tc * n_heads;
                        const int kv_end = pos_start + t0 + tc;
                        const int kv_pad = (kv_end + 3) & ~3;
                        const __half* q_t = d_qh + (int64_t)t0 * K_tot;
                        __nv_bfloat16* o_t = out + (int64_t)t0 * K_tot;

                        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, kv_end, nr, head_dim, &fa1,
                                     d_kh, CUDA_R_16F, head_dim, q_t, CUDA_R_16F, head_dim, &fb0,
                                     d_Sf, CUDA_R_32F, kv_pad, CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
                        k_mqa_pf_softmax_f32_to_f16<<<nr, 256, 0, stream>>>(d_Sf, d_Ph, kv_pad, pos_start + t0, n_heads);
                        if (pf_mode == 2) {
                            __half* d_oh = reinterpret_cast<__half*>(d_Ot);
                            cublasHgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, head_dim, nr, kv_end, &ha1,
                                        d_vh, head_dim, d_Ph, kv_pad, &hb0, d_oh, head_dim);
                            const int64_t o8 = ((int64_t)nr * head_dim) >> 3;
                            k_mqa_pf_f16_to_bf16<<<(int)((o8 + 255) / 256), 256, 0, stream>>>(d_oh, o_t, o8);
                        } else {
                            float* d_of = reinterpret_cast<float*>(d_Ot);
                            cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, head_dim, nr, kv_end, &fa1,
                                         d_vh, CUDA_R_16F, head_dim, d_Ph, CUDA_R_16F, kv_pad, &fb0,
                                         d_of, CUDA_R_32F, head_dim, CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
                            const int64_t o4 = ((int64_t)nr * head_dim) >> 2;
                            k_mqa_pf_f32_to_bf16<<<(int)((o4 + 255) / 256), 256, 0, stream>>>(d_of, o_t, o4);
                        }
                    }
                    return;
                }
            }
        }

        static const bool mqa_short_r2_on = [] {
            const char* v = std::getenv("STRATA_NC_MQA_SHORT_R2");
            return v ? (std::atoi(v) != 0) : true;
        }();
        const int r2_min_kv = mqa_short_r2_on ? 64 : 256;
        const bool use_r2 = nc_mqa_r2_enabled() && nc_dsa_is_sm60_cached() && max_kv >= r2_min_kv;
        int n_splits = 1;
        if (use_r2 && T <= 6) {
            if (T == 1)      n_splits = 56;
            else if (T == 2) n_splits = 56;
            else if (T == 3) n_splits = 37;
            else if (T == 4) n_splits = 28;
            else if (T == 5) n_splits = 22;
            else             n_splits = 18;
            if (max_kv < 256) {
                const int cap_sp = std::max(1, (max_kv + 15) / 16);
                n_splits = std::min(n_splits, cap_sp);
            }
        } else if (T == 1 && max_kv >= 512) n_splits = 32;
        else if (T <= 4 && max_kv >= 256) n_splits = 16;
        else if (T <= 6 && max_kv >= 256) n_splits = 8;
        else if (T <= 16 && max_kv >= 512) n_splits = 4;
        if (nc_pf_qsa2_enabled() && sparse_idx != nullptr && T >= 32 && topk >= 64 &&
            nc_dsa_is_sm60_cached() &&
            ((((uintptr_t)q | (uintptr_t)k_cache | (uintptr_t)v_cache | (uintptr_t)out) & 15u) == 0u)) {
            const int qsa2_splits = (T <= 16 && max_kv >= 512) ? 4 : 1;
            dim3 qgrid(T * (n_heads >> 3), qsa2_splits);
            k_dsa_pf_qsa2_sm60<<<qgrid, 64, 0, stream>>>(
                q, k_cache, v_cache, sparse_idx, topk,
                out, split_out_scratch, split_ml_scratch, n_heads, qsa2_splits);
            if (qsa2_splits > 1) {
                k_mqa_attn_merge<<<T * n_heads, 256, 0, stream>>>(
                    split_out_scratch, split_ml_scratch, out, qsa2_splits,
                    nullptr, K_tot, 0);
            }
            return;
        }
        dim3 grid(T * (n_heads >> 4), n_splits);
        if (use_r2) {
            if (nc_mqa_r2_tile_env() == 8) {
                k_mqa_attn_mqa16_r2<8, 2><<<grid, 256, 0, stream>>>(
                    q, k_cache, v_cache, sparse_idx, topk,
                    out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
            } else {
                k_mqa_attn_mqa16_r2<16, 2><<<grid, 256, 0, stream>>>(
                    q, k_cache, v_cache, sparse_idx, topk,
                    out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
            }
        } else {
            k_mqa_attn_mqa16<<<grid, 512, 0, stream>>>(
                q, k_cache, v_cache, sparse_idx, topk,
                out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
        }
        if (n_splits > 1) {
            const bool fuse_q8 = (out_act_q8 != nullptr && T == 1);
            k_mqa_attn_merge<<<T * n_heads, 256, 0, stream>>>(
                split_out_scratch, split_ml_scratch, out, n_splits,
                fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
        }
        return;
    }

    int n_splits = 1;
    if (T <= 4 && max_kv >= 128) n_splits = 8;
    else if (T <= 16 && max_kv >= 512) n_splits = 4;

    dim3 grid(T * n_heads, n_splits);
    k_mqa_attn_split<<<grid, head_dim, 0, stream>>>(
        q, k_cache, v_cache, sparse_idx, topk,
        split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
    const bool fuse_q8 = (out_act_q8 != nullptr && T == 1 && (head_dim & 31) == 0);
    k_mqa_attn_merge<<<T * n_heads, head_dim, 0, stream>>>(
        split_out_scratch, split_ml_scratch, out, n_splits,
        fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
}

// ============================================================================
// 6. Parallel 256-Thread MoE Router Top-K (17x faster, exact tie-breaking!)
// ============================================================================
__device__ __forceinline__ bool nc_f32_isnan_bits(float x) {
    return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ bool nc_f32_isfinite_bits(float x) {
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ float nc_sanitize_router_key(float v) {
    if (nc_f32_isnan_bits(v)) return -FLT_MAX;
    if (!nc_f32_isfinite_bits(v)) return (__float_as_uint(v) & 0x80000000u) ? -FLT_MAX : FLT_MAX;
    return v;
}

__device__ __forceinline__ float nc_safe_sigmoid(float lg) {
    if (nc_f32_isnan_bits(lg)) return 0.0f;
    if (!nc_f32_isfinite_bits(lg)) return (__float_as_uint(lg) & 0x80000000u) ? 0.0f : 1.0f;
    if (lg <= -88.0f) return 0.0f;
    if (lg >= 88.0f)  return 1.0f;
    float s = d_sigmoid(lg);
    return nc_f32_isfinite_bits(s) ? s : 0.0f;
}

__device__ __forceinline__ bool better_pair(float v_a, int i_a, float v_b, int i_b) {
    const bool va = (i_a != 0x7FFFFFFF);
    const bool vb = (i_b != 0x7FFFFFFF);
    if (va != vb) return va;
    if (!va) return false;
    return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

__global__ void k_moe_router_topk_par(const float* __restrict__ logits,
                                      const float* __restrict__ biases,
                                      int32_t* __restrict__ topk_ids,
                                      float* __restrict__ topk_weights,
                                      int E, int K, float routed_scale,
                                      bool bias_in_score_space) {
    // 1 block of 256 threads per token; each thread holds 2 experts in registers (E <= 512)
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const float* l_row = logits + (int64_t)t * E;
    const int e0 = tid;
    const int e1 = tid + 256;

    int32_t id0 = (e0 < E) ? e0 : 0x7FFFFFFF;
    int32_t id1 = (e1 < E) ? e1 : 0x7FFFFFFF;
    float ky0 = -FLT_MAX, sc0 = 0.0f;
    float ky1 = -FLT_MAX, sc1 = 0.0f;
    if (e0 < E) {
        float lg = l_row[e0];
        sc0 = nc_safe_sigmoid(lg);
        float b = biases ? biases[e0] : 0.0f;
        if (nc_f32_isnan_bits(b)) b = 0.0f;
        ky0 = nc_sanitize_router_key(bias_in_score_space ? (sc0 + b) : (lg + b));
    }
    if (e1 < E) {
        float lg = l_row[e1];
        sc1 = nc_safe_sigmoid(lg);
        float b = biases ? biases[e1] : 0.0f;
        if (nc_f32_isnan_bits(b)) b = 0.0f;
        ky1 = nc_sanitize_router_key(bias_in_score_space ? (sc1 + b) : (lg + b));
    }

    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ float   s_sc[8];
    __shared__ int32_t s_win;
    __shared__ float   s_out_w[16];

    float sum_w = 0.0f;
    int32_t* ids = topk_ids + (int64_t)t * K;
    float*   wts = topk_weights + (int64_t)t * K;

    for (int k = 0; k < K; ++k) {
        float   bv = ky0;
        int32_t bi = id0;
        float   bs = sc0;
        if (better_pair(ky1, id1, bv, bi)) { bv = ky1; bi = id1; bs = sc1; }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            float   os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
        }
        if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; s_sc[wid] = bs; }
        __syncthreads();

        if (wid == 0) {
            float   wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
            int32_t wi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
            float   ws = (lane < 8) ? s_sc[lane]  : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float   ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                float   os = __shfl_xor_sync(0xFFFFFFFFu, ws, off);
                if (better_pair(ov, oi, wv, wi)) { wv = ov; wi = oi; ws = os; }
            }
            if (lane == 0) {
                s_win = wi;
                const bool valid_win = (wi >= 0 && wi < E);
                ids[k] = valid_win ? wi : 0;
                const float safe_ws = valid_win ? ws : 0.0f;
                s_out_w[k] = safe_ws;
                sum_w += safe_ws;
            }
        }
        __syncthreads();

        int32_t win = s_win;
        if (id0 == win) { id0 = 0x7FFFFFFF; ky0 = -FLT_MAX; sc0 = 0.0f; }
        if (id1 == win) { id1 = 0x7FFFFFFF; ky1 = -FLT_MAX; sc1 = 0.0f; }
    }

    if (tid == 0) {
        float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
        for (int k = 0; k < K; ++k) wts[k] = s_out_w[k] * inv;
    }
}


__device__ __forceinline__ uint64_t nc_pack_router_key(float v, int32_t id, int E) {
    if (id >= E || id < 0) return 0ull;
    uint32_t u = __float_as_uint(v);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    uint32_t su = u ^ mask;
    return ((uint64_t)su << 32) | (uint32_t)(0x7FFFFFFFu - id);
}
__device__ __forceinline__ uint64_t nc_warp_max_u64(uint64_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (o > v) v = o;
    }
    return v;
}

// Round 2 router top-k: 1 __syncthreads() (vs 20!) + branchless uint64_t sortable key (100% bit-exact, 30 regs).
__global__ void __launch_bounds__(256)
k_moe_router_topk_1sync(const float* __restrict__ logits,
                        const float* __restrict__ biases,
                        int32_t* __restrict__ topk_ids,
                        float* __restrict__ topk_weights,
                        int E, int K, float routed_scale,
                        bool bias_in_score_space) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* l_row = logits + (int64_t)t * E;
    const int e0 = tid, e1 = tid + 256;
    float sc0 = 0.0f, sc1 = 0.0f;
    uint64_t k0 = 0ull, k1 = 0ull;
    if (e0 < E) {
        float lg = l_row[e0]; sc0 = nc_safe_sigmoid(lg);
        float b = biases ? biases[e0] : 0.0f;
        if (nc_f32_isnan_bits(b)) b = 0.0f;
        k0 = nc_pack_router_key(nc_sanitize_router_key(bias_in_score_space ? (sc0 + b) : (lg + b)), e0, E);
    }
    if (e1 < E) {
        float lg = l_row[e1]; sc1 = nc_safe_sigmoid(lg);
        float b = biases ? biases[e1] : 0.0f;
        if (nc_f32_isnan_bits(b)) b = 0.0f;
        k1 = nc_pack_router_key(nc_sanitize_router_key(bias_in_score_space ? (sc1 + b) : (lg + b)), e1, E);
    }
    __shared__ uint64_t s_k[8 * 16];
    __shared__ float    s_s[8 * 16];
    for (int k = 0; k < K; ++k) {
        uint64_t bv = (k1 > k0) ? k1 : k0;
        uint64_t mx = nc_warp_max_u64(bv);
        float ws = 0.0f;
        if (mx != 0ull && k0 == mx) { ws = sc0; k0 = 0ull; }
        else if (mx != 0ull && k1 == mx) { ws = sc1; k1 = 0ull; }
        ws = warp_reduce_sum(ws);
        if (lane == 0) { s_k[wid * K + k] = mx; s_s[wid * K + k] = ws; }
    }
    __syncthreads();
    if (wid == 0) {
        const int n = 8 * K; // <= 128
        uint64_t ck0 = (lane < n) ? s_k[lane] : 0ull;
        float    cs0 = (lane < n) ? s_s[lane] : 0.0f;
        uint64_t ck1 = (lane + 32 < n) ? s_k[lane + 32] : 0ull;
        float    cs1 = (lane + 32 < n) ? s_s[lane + 32] : 0.0f;
        uint64_t ck2 = (lane + 64 < n) ? s_k[lane + 64] : 0ull;
        float    cs2 = (lane + 64 < n) ? s_s[lane + 64] : 0.0f;
        uint64_t ck3 = (lane + 96 < n) ? s_k[lane + 96] : 0ull;
        float    cs3 = (lane + 96 < n) ? s_s[lane + 96] : 0.0f;
        float out_w = 0.0f, sum_w = 0.0f; int32_t out_i = 0;
        for (int k = 0; k < K; ++k) {
            uint64_t bv = ck0;
            if (ck1 > bv) bv = ck1;
            if (ck2 > bv) bv = ck2;
            if (ck3 > bv) bv = ck3;
            uint64_t mx = nc_warp_max_u64(bv);
            float ws = 0.0f;
            if (mx != 0ull && ck0 == mx) { ws = cs0; ck0 = 0ull; }
            else if (mx != 0ull && ck1 == mx) { ws = cs1; ck1 = 0ull; }
            else if (mx != 0ull && ck2 == mx) { ws = cs2; ck2 = 0ull; }
            else if (mx != 0ull && ck3 == mx) { ws = cs3; ck3 = 0ull; }
            ws = warp_reduce_sum(ws);
            if (lane == k) {
                int32_t idx = mx ? (int32_t)(0x7FFFFFFFu - (uint32_t)mx) : 0;
                const bool valid = (mx != 0ull && idx >= 0 && idx < E);
                out_i = valid ? idx : 0;
                out_w = valid ? ws : 0.0f;
            }
            sum_w += (mx ? ws : 0.0f);
        }
        if (lane < K) {
            float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
            topk_ids[(int64_t)t * K + lane] = out_i;
            topk_weights[(int64_t)t * K + lane] = out_w * inv;
        }
    }
}


__device__ __forceinline__ uint32_t nc_f32_to_ord(float v) {
    uint32_t u = __float_as_uint(v);
    return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}
__device__ __forceinline__ uint32_t nc_warp_max_u32(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = max(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}
__device__ __forceinline__ int32_t nc_warp_min_i32(int32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

// Round 3 router top-k for E<=512, K==12: 32-bit sortable key + __ballot_sync/__ffs (1 SHFL vs 10!).
// 100% bit-exact match to k_moe_router_topk_1sync (uses nc_safe_sigmoid + exact smallest-id tiebreak).
template <bool BIAS_IN_SCORE>
__global__ void __launch_bounds__(256, 4)
k_moe_router_topk_u32_k12(const float* __restrict__ logits,
                          const float* __restrict__ biases,
                          int32_t* __restrict__ topk_ids,
                          float* __restrict__ topk_weights,
                          int E, float routed_scale) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* l_row = logits + (int64_t)t * E;
    const int e0 = tid, e1 = tid + 256;
    float sc0 = 0.0f, sc1 = 0.0f;
    uint32_t su0 = 0u, su1 = 0u;
    if (e0 < E) {
        float lg = __ldg(l_row + e0);
        sc0 = nc_safe_sigmoid(lg);
        float b = biases ? __ldg(biases + e0) : 0.0f;
        if (nc_f32_isnan_bits(b)) b = 0.0f;
        su0 = nc_f32_to_ord(nc_sanitize_router_key(BIAS_IN_SCORE ? (sc0 + b) : (lg + b)));
    }
    if (e1 < E) {
        float lg = __ldg(l_row + e1);
        sc1 = nc_safe_sigmoid(lg);
        float b = biases ? __ldg(biases + e1) : 0.0f;
        if (nc_f32_isnan_bits(b)) b = 0.0f;
        su1 = nc_f32_to_ord(nc_sanitize_router_key(BIAS_IN_SCORE ? (sc1 + b) : (lg + b)));
    }
    __shared__ uint32_t s_su[8 * 12];
    __shared__ int32_t  s_id[8 * 12];
    __shared__ float    s_sc[8 * 12];
    #pragma unroll 1
    for (int k = 0; k < 12; ++k) {
        uint32_t bv = (su1 > su0) ? su1 : su0;
        uint32_t mx = nc_warp_max_u32(bv);
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, bv == mx);
        int wl = __ffs(mask) - 1;
        bool use0 = (su0 == mx);
        int win_e = __shfl_sync(0xFFFFFFFFu, use0 ? e0 : e1, wl);
        float ws  = __shfl_sync(0xFFFFFFFFu, use0 ? sc0 : sc1, wl);
        if (lane == wl) {
            if (use0) su0 = 0u; else su1 = 0u;
            const bool valid = (mx != 0u && win_e < E);
            s_su[wid * 12 + k] = valid ? mx : 0u;
            s_id[wid * 12 + k] = valid ? win_e : 0x7FFFFFFF;
            s_sc[wid * 12 + k] = valid ? ws : 0.0f;
        }
    }
    __syncthreads();
    if (wid == 0) {
        uint32_t ck0 = s_su[lane], ck1 = s_su[lane + 32], ck2 = s_su[lane + 64];
        int32_t  ci0 = s_id[lane], ci1 = s_id[lane + 32], ci2 = s_id[lane + 64];
        float    cs0 = s_sc[lane], cs1 = s_sc[lane + 32], cs2 = s_sc[lane + 64];
        int32_t my_i = 0; float my_w = 0.0f, sum_w = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < 12; ++k) {
            uint32_t bv = ck0; int bc = 0; int32_t bi = ci0; float bs = cs0;
            if (ck1 > bv || (ck1 == bv && ci1 < bi)) { bv = ck1; bc = 1; bi = ci1; bs = cs1; }
            if (ck2 > bv || (ck2 == bv && ci2 < bi)) { bv = ck2; bc = 2; bi = ci2; bs = cs2; }
            uint32_t mx = nc_warp_max_u32(bv);
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, bv == mx);
            int wl = __ffs(mask) - 1;
            if (mask & (mask - 1u)) {
                int32_t my_tie = (bv == mx) ? bi : 0x7FFFFFFF;
                int32_t mn = nc_warp_min_i32(my_tie);
                wl = __ffs(__ballot_sync(0xFFFFFFFFu, my_tie == mn)) - 1;
            }
            int32_t win_e = __shfl_sync(0xFFFFFFFFu, bi, wl);
            float   ws    = __shfl_sync(0xFFFFFFFFu, bs, wl);
            if (lane == wl) { if (bc == 0) ck0 = 0u; else if (bc == 1) ck1 = 0u; else ck2 = 0u; }
            const bool valid = (mx != 0u && win_e >= 0 && win_e < E);
            if (lane == k) { my_i = valid ? win_e : 0; my_w = valid ? ws : 0.0f; }
            sum_w += valid ? ws : 0.0f;
        }
        if (lane < 12) {
            float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
            topk_ids[(int64_t)t * 12 + lane] = my_i;
            topk_weights[(int64_t)t * 12 + lane] = my_w * inv;
        }
    }
}

// R4 #2C (STRATA_NC_MTP_VRAM_ONLY=1): blk.40 VRAM-resident masked top-K (zero CPU cold misses, KL=0 lossless!).
__global__ void __launch_bounds__(256)
k_moe_router_topk_vram_mask(const float* __restrict__ logits,
                            const float* __restrict__ biases,
                            const int32_t* __restrict__ vram_mask,
                            int32_t* __restrict__ topk_ids,
                            float* __restrict__ topk_weights,
                            int E, int K_out, int K_sel, float routed_scale,
                            bool bias_in_score_space) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* l_row = logits + (int64_t)t * E;
    const int e0 = tid, e1 = tid + 256;
    float sc0 = 0.0f, sc1 = 0.0f;
    uint64_t k0 = 0ull, k1 = 0ull;
    if (e0 < E && vram_mask[e0] >= 0) {
        float lg = l_row[e0]; sc0 = nc_safe_sigmoid(lg);
        float b = biases ? biases[e0] : 0.0f;
        if (nc_f32_isnan_bits(b)) b = 0.0f;
        k0 = nc_pack_router_key(nc_sanitize_router_key(bias_in_score_space ? (sc0 + b) : (lg + b)), e0, E);
    }
    if (e1 < E && vram_mask[e1] >= 0) {
        float lg = l_row[e1]; sc1 = nc_safe_sigmoid(lg);
        float b = biases ? biases[e1] : 0.0f;
        if (nc_f32_isnan_bits(b)) b = 0.0f;
        k1 = nc_pack_router_key(nc_sanitize_router_key(bias_in_score_space ? (sc1 + b) : (lg + b)), e1, E);
    }
    __shared__ uint64_t s_k[8 * 16];
    __shared__ float    s_s[8 * 16];
    for (int k = 0; k < K_sel; ++k) {
        uint64_t bv = (k1 > k0) ? k1 : k0;
        uint64_t mx = nc_warp_max_u64(bv);
        float ws = 0.0f;
        if (mx != 0ull && k0 == mx) { ws = sc0; k0 = 0ull; }
        else if (mx != 0ull && k1 == mx) { ws = sc1; k1 = 0ull; }
        ws = warp_reduce_sum(ws);
        if (lane == 0) { s_k[wid * K_sel + k] = mx; s_s[wid * K_sel + k] = ws; }
    }
    __syncthreads();
    if (wid == 0) {
        const int n = 8 * K_sel;
        uint64_t ck0 = (lane < n) ? s_k[lane] : 0ull;
        float    cs0 = (lane < n) ? s_s[lane] : 0.0f;
        uint64_t ck1 = (lane + 32 < n) ? s_k[lane + 32] : 0ull;
        float    cs1 = (lane + 32 < n) ? s_s[lane + 32] : 0.0f;
        uint64_t ck2 = (lane + 64 < n) ? s_k[lane + 64] : 0ull;
        float    cs2 = (lane + 64 < n) ? s_s[lane + 64] : 0.0f;
        uint64_t ck3 = (lane + 96 < n) ? s_k[lane + 96] : 0ull;
        float    cs3 = (lane + 96 < n) ? s_s[lane + 96] : 0.0f;
        float out_w = 0.0f, sum_w = 0.0f; int32_t out_i = -1;
        for (int k = 0; k < K_sel; ++k) {
            uint64_t bv = ck0;
            if (ck1 > bv) bv = ck1;
            if (ck2 > bv) bv = ck2;
            if (ck3 > bv) bv = ck3;
            uint64_t mx = nc_warp_max_u64(bv);
            float ws = 0.0f;
            if (mx != 0ull && ck0 == mx) { ws = cs0; ck0 = 0ull; }
            else if (mx != 0ull && ck1 == mx) { ws = cs1; ck1 = 0ull; }
            else if (mx != 0ull && ck2 == mx) { ws = cs2; ck2 = 0ull; }
            else if (mx != 0ull && ck3 == mx) { ws = cs3; ck3 = 0ull; }
            ws = warp_reduce_sum(ws);
            if (lane == k) {
                int32_t idx = mx ? (int32_t)(0x7FFFFFFFu - (uint32_t)mx) : -1;
                const bool valid = (mx != 0ull && idx >= 0 && idx < E);
                out_i = valid ? idx : -1;
                out_w = valid ? ws : 0.0f;
            }
            sum_w += (mx ? ws : 0.0f);
        }
        if (lane < K_out) {
            if (lane < K_sel && out_i >= 0) {
                float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
                topk_ids[(int64_t)t * K_out + lane] = out_i;
                topk_weights[(int64_t)t * K_out + lane] = out_w * inv;
            } else {
                topk_ids[(int64_t)t * K_out + lane] = -1;
                topk_weights[(int64_t)t * K_out + lane] = 0.0f;
            }
        }
    }
}

// R5 (#324/#325 STRATA_NC_MTP_VRAM_BIAS): soft VRAM tie-break bias on d>=1 draft steps only.
// Evaluates ALL E experts (cold experts still fire when dominant), adds +vram_bias ONLY to the
// selection key for VRAM-resident experts, and normalizes weights using unbiased sigmoid scores.
__global__ void __launch_bounds__(256)
k_moe_router_topk_vram_bias(const float* __restrict__ logits,
                            const float* __restrict__ biases,
                            const int32_t* __restrict__ vram_mask,
                            int32_t* __restrict__ topk_ids,
                            float* __restrict__ topk_weights,
                            int E, int K_out, int K_sel, float routed_scale,
                            bool bias_in_score_space, float vram_bias) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* l_row = logits + (int64_t)t * E;
    const int e0 = tid, e1 = tid + 256;
    float sc0 = 0.0f, sc1 = 0.0f;
    uint64_t k0 = 0ull, k1 = 0ull;
    if (e0 < E) {
        float lg = l_row[e0]; sc0 = nc_safe_sigmoid(lg);
        float b = biases ? biases[e0] : 0.0f;
        if (nc_f32_isnan_bits(b)) b = 0.0f;
        float vb = (vram_mask[e0] >= 0) ? vram_bias : 0.0f;
        k0 = nc_pack_router_key(nc_sanitize_router_key((bias_in_score_space ? (sc0 + b) : (lg + b)) + vb), e0, E);
    }
    if (e1 < E) {
        float lg = l_row[e1]; sc1 = nc_safe_sigmoid(lg);
        float b = biases ? biases[e1] : 0.0f;
        if (nc_f32_isnan_bits(b)) b = 0.0f;
        float vb = (vram_mask[e1] >= 0) ? vram_bias : 0.0f;
        k1 = nc_pack_router_key(nc_sanitize_router_key((bias_in_score_space ? (sc1 + b) : (lg + b)) + vb), e1, E);
    }
    __shared__ uint64_t s_k[8 * 16];
    __shared__ float    s_s[8 * 16];
    for (int k = 0; k < K_sel; ++k) {
        uint64_t bv = (k1 > k0) ? k1 : k0;
        uint64_t mx = nc_warp_max_u64(bv);
        float ws = 0.0f;
        if (mx != 0ull && k0 == mx) { ws = sc0; k0 = 0ull; }
        else if (mx != 0ull && k1 == mx) { ws = sc1; k1 = 0ull; }
        ws = warp_reduce_sum(ws);
        if (lane == 0) { s_k[wid * K_sel + k] = mx; s_s[wid * K_sel + k] = ws; }
    }
    __syncthreads();
    if (wid == 0) {
        const int n = 8 * K_sel;
        uint64_t ck0 = (lane < n) ? s_k[lane] : 0ull;
        float    cs0 = (lane < n) ? s_s[lane] : 0.0f;
        uint64_t ck1 = (lane + 32 < n) ? s_k[lane + 32] : 0ull;
        float    cs1 = (lane + 32 < n) ? s_s[lane + 32] : 0.0f;
        uint64_t ck2 = (lane + 64 < n) ? s_k[lane + 64] : 0ull;
        float    cs2 = (lane + 64 < n) ? s_s[lane + 64] : 0.0f;
        uint64_t ck3 = (lane + 96 < n) ? s_k[lane + 96] : 0ull;
        float    cs3 = (lane + 96 < n) ? s_s[lane + 96] : 0.0f;
        float out_w = 0.0f, sum_w = 0.0f; int32_t out_i = -1;
        for (int k = 0; k < K_sel; ++k) {
            uint64_t bv = ck0;
            if (ck1 > bv) bv = ck1;
            if (ck2 > bv) bv = ck2;
            if (ck3 > bv) bv = ck3;
            uint64_t mx = nc_warp_max_u64(bv);
            float ws = 0.0f;
            if (mx != 0ull && ck0 == mx) { ws = cs0; ck0 = 0ull; }
            else if (mx != 0ull && ck1 == mx) { ws = cs1; ck1 = 0ull; }
            else if (mx != 0ull && ck2 == mx) { ws = cs2; ck2 = 0ull; }
            else if (mx != 0ull && ck3 == mx) { ws = cs3; ck3 = 0ull; }
            ws = warp_reduce_sum(ws);
            if (lane == k) {
                int32_t idx = mx ? (int32_t)(0x7FFFFFFFu - (uint32_t)mx) : -1;
                const bool valid = (mx != 0ull && idx >= 0 && idx < E);
                out_i = valid ? idx : -1;
                out_w = valid ? ws : 0.0f;
            }
            sum_w += (mx ? ws : 0.0f);
        }
        if (lane < K_out) {
            if (lane < K_sel && out_i >= 0) {
                float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
                topk_ids[(int64_t)t * K_out + lane] = out_i;
                topk_weights[(int64_t)t * K_out + lane] = out_w * inv;
            } else {
                topk_ids[(int64_t)t * K_out + lane] = -1;
                topk_weights[(int64_t)t * K_out + lane] = 0.0f;
            }
        }
    }
}

// K2-5: 32-bit sortable key + __ballot_sync/__ffs upgrade of k_moe_router_topk_vram_bias (u32_k12 pattern).
template <int K_MAX>
__global__ void __launch_bounds__(256, 4)
k_moe_router_topk_vram_bias_u32(const float* __restrict__ logits,
                                const float* __restrict__ biases,
                                const int32_t* __restrict__ vram_mask,
                                int32_t* __restrict__ topk_ids,
                                float* __restrict__ topk_weights,
                                int E, int K_out, int K_sel, float routed_scale,
                                bool bias_in_score_space, float vram_bias) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* l_row = logits + (int64_t)t * E;
    const int e0 = tid, e1 = tid + 256;
    float sc0 = 0.0f, sc1 = 0.0f;
    uint32_t su0 = 0u, su1 = 0u;
    if (e0 < E) {
        float lg = l_row[e0]; sc0 = nc_safe_sigmoid(lg);
        float b = biases ? biases[e0] : 0.0f;
        if (nc_f32_isnan_bits(b)) b = 0.0f;
        float vb = (vram_mask[e0] >= 0) ? vram_bias : 0.0f;
        su0 = nc_f32_to_ord(nc_sanitize_router_key((bias_in_score_space ? (sc0 + b) : (lg + b)) + vb));
    }
    if (e1 < E) {
        float lg = l_row[e1]; sc1 = nc_safe_sigmoid(lg);
        float b = biases ? biases[e1] : 0.0f;
        if (nc_f32_isnan_bits(b)) b = 0.0f;
        float vb = (vram_mask[e1] >= 0) ? vram_bias : 0.0f;
        su1 = nc_f32_to_ord(nc_sanitize_router_key((bias_in_score_space ? (sc1 + b) : (lg + b)) + vb));
    }
    __shared__ uint32_t s_su[8 * K_MAX];
    __shared__ int32_t  s_id[8 * K_MAX];
    __shared__ float    s_sc[8 * K_MAX];
    for (int k = 0; k < K_sel; ++k) {
        uint32_t bv = (su1 > su0) ? su1 : su0;
        uint32_t mx = nc_warp_max_u32(bv);
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, bv == mx);
        int wl = __ffs(mask) - 1;
        bool use0 = (su0 == mx);
        int win_e = __shfl_sync(0xFFFFFFFFu, use0 ? e0 : e1, wl);
        float ws  = __shfl_sync(0xFFFFFFFFu, use0 ? sc0 : sc1, wl);
        if (lane == wl) {
            if (use0) su0 = 0u; else su1 = 0u;
            const bool valid = (mx != 0u && win_e < E);
            s_su[wid * K_sel + k] = valid ? mx : 0u;
            s_id[wid * K_sel + k] = valid ? win_e : 0x7FFFFFFF;
            s_sc[wid * K_sel + k] = valid ? ws : 0.0f;
        }
    }
    __syncthreads();
    if (wid == 0) {
        const int n = 8 * K_sel;
        constexpr int NC = (8 * K_MAX + 31) / 32;
        uint32_t ck[NC]; int32_t ci[NC]; float cs[NC];
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int idx = lane + (c << 5);
            ck[c] = (idx < n) ? s_su[idx] : 0u;
            ci[c] = (idx < n) ? s_id[idx] : 0x7FFFFFFF;
            cs[c] = (idx < n) ? s_sc[idx] : 0.0f;
        }
        int32_t out_i = -1; float out_w = 0.0f, sum_w = 0.0f;
        for (int k = 0; k < K_sel; ++k) {
            uint32_t bv = ck[0]; int bc = 0; int32_t bi = ci[0]; float bs = cs[0];
            #pragma unroll
            for (int c = 1; c < NC; ++c) {
                if (ck[c] > bv || (ck[c] == bv && ci[c] < bi)) { bv = ck[c]; bc = c; bi = ci[c]; bs = cs[c]; }
            }
            uint32_t mx = nc_warp_max_u32(bv);
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, bv == mx);
            int wl = __ffs(mask) - 1;
            if (mask & (mask - 1u)) {
                int32_t my_tie = (bv == mx) ? bi : 0x7FFFFFFF;
                int32_t mn = nc_warp_min_i32(my_tie);
                wl = __ffs(__ballot_sync(0xFFFFFFFFu, my_tie == mn)) - 1;
            }
            int32_t win_i = __shfl_sync(0xFFFFFFFFu, bi, wl);
            float   win_w = __shfl_sync(0xFFFFFFFFu, bs, wl);
            if (lane == wl) {
                #pragma unroll
                for (int c = 0; c < NC; ++c) { if (bc == c) ck[c] = 0u; }
            }
            const bool valid = (mx != 0u && win_i >= 0 && win_i < E);
            if (lane == k) { out_i = valid ? win_i : -1; out_w = valid ? win_w : 0.0f; }
            sum_w += valid ? win_w : 0.0f;
        }
        if (lane < K_out) {
            if (lane < K_sel && out_i >= 0) {
                float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
                topk_ids[(int64_t)t * K_out + lane] = out_i;
                topk_weights[(int64_t)t * K_out + lane] = out_w * inv;
            } else {
                topk_ids[(int64_t)t * K_out + lane] = -1;
                topk_weights[(int64_t)t * K_out + lane] = 0.0f;
            }
        }
    }
}

void nc_moe_router_topk(const float* router_logits, const float* router_biases,
                        int32_t* topk_ids, float* topk_weights,
                        int T, int E, int K, float routed_scale,
                        bool bias_in_score_space, cudaStream_t stream,
                        const int32_t* d_vram_mask, int K_select,
                        float vram_bias) {
    if (d_vram_mask != nullptr && E > 0 && E <= 512 && K > 0 && K <= 16) {
        const int ks = (K_select > 0 && K_select < K) ? K_select : K;
        if (vram_bias > 0.0f) {
            static const bool bias_u32 = [] {
                const char* v = std::getenv("STRATA_NC_TOPK_BIAS_U32");
                return v ? (std::atoi(v) != 0) : true;
            }();
            if (bias_u32) {
                if (ks <= 6) {
                    k_moe_router_topk_vram_bias_u32<6><<<T, 256, 0, stream>>>(
                        router_logits, router_biases, d_vram_mask, topk_ids, topk_weights,
                        E, K, ks, routed_scale, bias_in_score_space, vram_bias);
                } else {
                    k_moe_router_topk_vram_bias_u32<16><<<T, 256, 0, stream>>>(
                        router_logits, router_biases, d_vram_mask, topk_ids, topk_weights,
                        E, K, ks, routed_scale, bias_in_score_space, vram_bias);
                }
                return;
            }
            k_moe_router_topk_vram_bias<<<T, 256, 0, stream>>>(
                router_logits, router_biases, d_vram_mask, topk_ids, topk_weights,
                E, K, ks, routed_scale, bias_in_score_space, vram_bias);
        } else {
            k_moe_router_topk_vram_mask<<<T, 256, 0, stream>>>(
                router_logits, router_biases, d_vram_mask, topk_ids, topk_weights,
                E, K, ks, routed_scale, bias_in_score_space);
        }
        return;
    }
    static const bool topk_1sync = [] {
        const char* v = std::getenv("STRATA_NC_TOPK_1SYNC");
        return v ? (std::atoi(v) != 0) : true;
    }();
    static const bool topk_u32 = [] {
        const char* v = std::getenv("STRATA_NC_TOPK_U32");
        return v ? (std::atoi(v) != 0) : true;
    }();
    if (topk_u32 && E > 0 && E <= 512 && K == 12) {
        if (bias_in_score_space)
            k_moe_router_topk_u32_k12<true><<<T, 256, 0, stream>>>(router_logits, router_biases, topk_ids, topk_weights, E, routed_scale);
        else
            k_moe_router_topk_u32_k12<false><<<T, 256, 0, stream>>>(router_logits, router_biases, topk_ids, topk_weights, E, routed_scale);
        return;
    }
    if (topk_1sync && E > 0 && E <= 512 && K > 0 && K <= 16) {
        k_moe_router_topk_1sync<<<T, 256, 0, stream>>>(
            router_logits, router_biases, topk_ids, topk_weights,
            E, K, routed_scale, bias_in_score_space);
        return;
    }
    k_moe_router_topk_par<<<T, 256, 0, stream>>>(
        router_logits, router_biases, topk_ids, topk_weights,
        E, K, routed_scale, bias_in_score_space);
}

// ============================================================================
// 6b. Roofline 0B-SMEM, 128-bit uint4, Register-Only E2M1 Native CUDA MXFP4 Experts
//     - Zero constant-memory serialization (3-instruction 0xC8643210u ALU decode)
//     - Zero shared memory (100% SM occupancy), L2-cached uint4 activations
//     - W1 (L=768/1536): 8 lanes/row (16 rows/block, exact 128B cache-line coalescing)
//     - W2 (I=4096/7168): 32 lanes/row (4 rows/block, 512B coalesced loads)
// ============================================================================
__device__ __forceinline__ float dot8_mxfp4_2x_bf16x8(uint32_t packed, uint4 xv) {
    float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
    float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
    float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
    float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
    float s = d_e2m1_2x_reg(packed) * x0.x;
    s = fmaf(d_e2m1_2x_reg(packed >> 4),  x0.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 8),  x1.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 12), x1.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 16), x2.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 20), x2.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 24), x3.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 28), x3.y, s);
    return s;
}

__device__ __forceinline__ float dot32_mxfp4_bf16(uint4 wv, float sc_half, const uint4* x_blk4) {
    float b = dot8_mxfp4_2x_bf16x8(wv.x, __ldg(x_blk4 + 0))
            + dot8_mxfp4_2x_bf16x8(wv.y, __ldg(x_blk4 + 1))
            + dot8_mxfp4_2x_bf16x8(wv.z, __ldg(x_blk4 + 2))
            + dot8_mxfp4_2x_bf16x8(wv.w, __ldg(x_blk4 + 3));
    return b * sc_half;
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_batched(
    const __nv_bfloat16* __restrict__ latent_in,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const int32_t* __restrict__ tok_idx,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {

    const int task_i   = blockIdx.y;
    const int sub_wid  = threadIdx.x >> 3;  // 0..15 (16 rows per 128-thread block)
    const int sub_lane = threadIdx.x & 7;   // 0..7 (8 lanes/row = 128B coalesced line)
    const int row      = blockIdx.x * 16 + sub_wid;
    if (row >= inter_dim) return;

    const int tok = tok_idx[task_i];
    const int n_blocks = latent_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w1_ptrs[task_i] + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = s1_ptrs[task_i] + (int64_t)row * n_blocks;
    const uint4* xp = reinterpret_cast<const uint4*>(latent_in + (int64_t)tok * latent_dim);

    float acc = 0.0f;
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        acc += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (sub_lane == 0) {
        inter_out[(int64_t)task_i * inter_dim + row] =
            nc_f32_to_bf16_dev(d_clamped_relu2(acc, clamp_scale, inv_clamp));
    }
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_batched(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {

    const int task_i = blockIdx.y;
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int row    = blockIdx.x * 4 + wid;
    if (row >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w2_ptrs[task_i] + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = s2_ptrs[task_i] + (int64_t)row * n_blocks;
    const uint4* xp = reinterpret_cast<const uint4*>(inter_in + (int64_t)task_i * inter_dim);

    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        acc += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        int tok = tok_idx[task_i];
        atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], acc * weights[task_i]);
    }
}

void nc_mxfp4_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_s2_ptrs,
    const int32_t* d_tok_idx, const float* d_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream) {
    if (n_tasks <= 0) return;
    dim3 g1((inter_dim + 15) / 16, n_tasks);
    k_mxfp4_w1_act_batched<<<g1, 128, 0, stream>>>(
        latent_in, d_w1_ptrs, d_s1_ptrs, d_tok_idx, inter_scratch,
        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);

    dim3 g2((latent_dim + 3) / 4, n_tasks);
    k_mxfp4_w2_accum_batched<<<g2, 128, 0, stream>>>(
        inter_scratch, d_w2_ptrs, d_s2_ptrs, d_tok_idx, d_weights, latent_accum,
        latent_dim, inter_dim);
}

// Grouped Prefill W1: decodes each 8-weight word ONCE into 8 regs, multiplies across cnt<=8 tokens (low regs, 0 spills, 0B smem!)
// Fully unrolled per-token fast path (CNT tokens): the per-token accumulator
// chains are independent, so unrolling across tokens lets the scheduler
// interleave the 8-deep FMA chains instead of serializing one token at a time.
template <int CNT>
__device__ __forceinline__ void mxfp4_w1_grouped_rows(
    const __nv_bfloat16* __restrict__ latent_in,
    const int32_t* __restrict__ s_toks,
    const uint4* __restrict__ wp,
    const uint8_t* __restrict__ sp,
    int sub_lane, int tok_offset, int row, int latent_dim, int inter_dim,
    float clamp_scale, float inv_clamp,
    __nv_bfloat16* __restrict__ inter_out) {
    const int n_blocks = latent_dim >> 5;
    const uint4* xp[CNT];
    #pragma unroll
    for (int m = 0; m < CNT; ++m)
        xp[m] = reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * latent_dim);
    float acc[CNT];
    #pragma unroll
    for (int m = 0; m < CNT; ++m) acc[m] = 0.0f;
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
        float bacc[CNT];
        #pragma unroll
        for (int m = 0; m < CNT; ++m) bacc[m] = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = wwords[u];
            float w0 = d_e2m1_2x_reg(p);
            float w1 = d_e2m1_2x_reg(p >> 4);
            float w2 = d_e2m1_2x_reg(p >> 8);
            float w3 = d_e2m1_2x_reg(p >> 12);
            float w4 = d_e2m1_2x_reg(p >> 16);
            float w5 = d_e2m1_2x_reg(p >> 20);
            float w6 = d_e2m1_2x_reg(p >> 24);
            float w7 = d_e2m1_2x_reg(p >> 28);
            const int xoff = (blk << 2) + u;
            #pragma unroll
            for (int m = 0; m < CNT; ++m) {
                uint4 xv = __ldg(xp[m] + xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                bacc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,
                          fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, bacc[m]))))))));
            }
        }
        #pragma unroll
        for (int m = 0; m < CNT; ++m) acc[m] = fmaf(bacc[m], sc_half, acc[m]);
    }
    #pragma unroll
    for (int m = 0; m < CNT; ++m) {
        float s = acc[m];
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        if (sub_lane == 0) {
            inter_out[(int64_t)(tok_offset + m) * inter_dim + row] =
                nc_f32_to_bf16_dev(d_clamped_relu2(s, clamp_scale, inv_clamp));
        }
    }
}

template <int CNT>
__device__ __forceinline__ void mxfp4_w2_grouped_rows(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup& grp,
    const uint4* __restrict__ wp,
    const uint8_t* __restrict__ sp,
    int lane, int row, int latent_dim, int inter_dim,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum) {
    const int n_blocks = inter_dim >> 5;
    const uint4* ip[CNT];
    #pragma unroll
    for (int m = 0; m < CNT; ++m)
        ip[m] = reinterpret_cast<const uint4*>(inter_in + (int64_t)(grp.tok_offset + m) * inter_dim);
    float acc[CNT];
    #pragma unroll
    for (int m = 0; m < CNT; ++m) acc[m] = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        if constexpr (CNT == 1) {
            const uint4 xv0 = __ldg(ip[0] + (blk << 2) + 0);
            const uint4 xv1 = __ldg(ip[0] + (blk << 2) + 1);
            const uint4 xv2 = __ldg(ip[0] + (blk << 2) + 2);
            const uint4 xv3 = __ldg(ip[0] + (blk << 2) + 3);
            if (((xv0.x | xv0.y | xv0.z | xv0.w) |
                 (xv1.x | xv1.y | xv1.z | xv1.w) |
                 (xv2.x | xv2.y | xv2.z | xv2.w) |
                 (xv3.x | xv3.y | xv3.z | xv3.w)) == 0u) {
                continue;
            }
            const uint4 xvs[4] = {xv0, xv1, xv2, xv3};
            uint4 wv = __ldg(wp + blk);
            float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
            const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
            float bacc = 0.0f;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint4 xv = xvs[u];
                if ((xv.x | xv.y | xv.z | xv.w) == 0u) continue;
                uint32_t p = wwords[u];
                float w0 = d_e2m1_2x_reg(p);
                float w1 = d_e2m1_2x_reg(p >> 4);
                float w2 = d_e2m1_2x_reg(p >> 8);
                float w3 = d_e2m1_2x_reg(p >> 12);
                float w4 = d_e2m1_2x_reg(p >> 16);
                float w5 = d_e2m1_2x_reg(p >> 20);
                float w6 = d_e2m1_2x_reg(p >> 24);
                float w7 = d_e2m1_2x_reg(p >> 28);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                bacc = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,
                       fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, bacc))))))));
            }
            acc[0] = fmaf(bacc, sc_half, acc[0]);
            continue;
        }
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
        float bacc[CNT];
        #pragma unroll
        for (int m = 0; m < CNT; ++m) bacc[m] = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int xoff = (blk << 2) + u;
            uint4 xvs[CNT];
            uint32_t any_nz = 0u;
            #pragma unroll
            for (int m = 0; m < CNT; ++m) {
                xvs[m] = __ldg(ip[m] + xoff);
                any_nz |= (xvs[m].x | xvs[m].y | xvs[m].z | xvs[m].w);
            }
            if (any_nz == 0u) continue;
            uint32_t p = wwords[u];
            float w0 = d_e2m1_2x_reg(p);
            float w1 = d_e2m1_2x_reg(p >> 4);
            float w2 = d_e2m1_2x_reg(p >> 8);
            float w3 = d_e2m1_2x_reg(p >> 12);
            float w4 = d_e2m1_2x_reg(p >> 16);
            float w5 = d_e2m1_2x_reg(p >> 20);
            float w6 = d_e2m1_2x_reg(p >> 24);
            float w7 = d_e2m1_2x_reg(p >> 28);
            #pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const uint4 xv = xvs[m];
                if ((xv.x | xv.y | xv.z | xv.w) == 0u) continue;
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                bacc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,
                          fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, bacc[m]))))))));
            }
        }
        #pragma unroll
        for (int m = 0; m < CNT; ++m) acc[m] = fmaf(bacc[m], sc_half, acc[m]);
    }
    #pragma unroll
    for (int m = 0; m < CNT; ++m) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            int tok = group_tok_ids[grp.tok_offset + m];
            float wt = group_weights[grp.tok_offset + m];
            atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], s * wt);
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_grouped_small4(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int sub_wid  = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row      = blockIdx.x * 16 + sub_wid;
    const int cnt      = grp.count;

    __shared__ int32_t s_toks[4];
    if (threadIdx.x < cnt && threadIdx.x < 4) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
    __syncthreads();
    if (row >= inter_dim) return;

    const int n_blocks = latent_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = grp.w1_scale + (int64_t)row * n_blocks;

    switch (cnt) {
        case 1: mxfp4_w1_grouped_rows<1>(latent_in, s_toks, wp, sp, sub_lane, grp.tok_offset, row, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        case 2: mxfp4_w1_grouped_rows<2>(latent_in, s_toks, wp, sp, sub_lane, grp.tok_offset, row, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        case 3: mxfp4_w1_grouped_rows<3>(latent_in, s_toks, wp, sp, sub_lane, grp.tok_offset, row, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        default: mxfp4_w1_grouped_rows<4>(latent_in, s_toks, wp, sp, sub_lane, grp.tok_offset, row, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
    }
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_grouped_small4(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    const int cnt  = grp.count;
    if (row >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = grp.w2_scale + (int64_t)row * n_blocks;

    switch (cnt) {
        case 1: mxfp4_w2_grouped_rows<1>(inter_in, grp, wp, sp, lane, row, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
        case 2: mxfp4_w2_grouped_rows<2>(inter_in, grp, wp, sp, lane, row, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
        case 3: mxfp4_w2_grouped_rows<3>(inter_in, grp, wp, sp, lane, row, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
        default: mxfp4_w2_grouped_rows<4>(inter_in, grp, wp, sp, lane, row, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
    }
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_grouped(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int sub_wid  = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row      = blockIdx.x * 16 + sub_wid;
    const int cnt      = grp.count;

    __shared__ int32_t s_toks[8];
    if (threadIdx.x < cnt) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
    __syncthreads();
    if (row >= inter_dim) return;

    const int n_blocks = latent_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = grp.w1_scale + (int64_t)row * n_blocks;

    switch (cnt) {
        case 1: mxfp4_w1_grouped_rows<1>(latent_in, s_toks, wp, sp, sub_lane, grp.tok_offset, row, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        case 2: mxfp4_w1_grouped_rows<2>(latent_in, s_toks, wp, sp, sub_lane, grp.tok_offset, row, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        case 3: mxfp4_w1_grouped_rows<3>(latent_in, s_toks, wp, sp, sub_lane, grp.tok_offset, row, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        case 4: mxfp4_w1_grouped_rows<4>(latent_in, s_toks, wp, sp, sub_lane, grp.tok_offset, row, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        case 5: mxfp4_w1_grouped_rows<5>(latent_in, s_toks, wp, sp, sub_lane, grp.tok_offset, row, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        case 6: mxfp4_w1_grouped_rows<6>(latent_in, s_toks, wp, sp, sub_lane, grp.tok_offset, row, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        case 7: mxfp4_w1_grouped_rows<7>(latent_in, s_toks, wp, sp, sub_lane, grp.tok_offset, row, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        case 8: mxfp4_w1_grouped_rows<8>(latent_in, s_toks, wp, sp, sub_lane, grp.tok_offset, row, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        default: break;
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
        float bacc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = wwords[u];
            float w0 = d_e2m1_2x_reg(p);
            float w1 = d_e2m1_2x_reg(p >> 4);
            float w2 = d_e2m1_2x_reg(p >> 8);
            float w3 = d_e2m1_2x_reg(p >> 12);
            float w4 = d_e2m1_2x_reg(p >> 16);
            float w5 = d_e2m1_2x_reg(p >> 20);
            float w6 = d_e2m1_2x_reg(p >> 24);
            float w7 = d_e2m1_2x_reg(p >> 28);
            const int xoff = (blk << 2) + u;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * latent_dim) + xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                bacc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,
                          fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, bacc[m]))))))));
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= cnt) break;
            acc[m] = fmaf(bacc[m], sc_half, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float s = acc[m];
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        if (sub_lane == 0) {
            inter_out[(int64_t)(grp.tok_offset + m) * inter_dim + row] =
                nc_f32_to_bf16_dev(d_clamped_relu2(s, clamp_scale, inv_clamp));
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_grouped(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    const int cnt  = grp.count;
    if (row >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = grp.w2_scale + (int64_t)row * n_blocks;

    switch (cnt) {
        case 1: mxfp4_w2_grouped_rows<1>(inter_in, grp, wp, sp, lane, row, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
        case 2: mxfp4_w2_grouped_rows<2>(inter_in, grp, wp, sp, lane, row, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
        case 3: mxfp4_w2_grouped_rows<3>(inter_in, grp, wp, sp, lane, row, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
        case 4: mxfp4_w2_grouped_rows<4>(inter_in, grp, wp, sp, lane, row, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
        case 5: mxfp4_w2_grouped_rows<5>(inter_in, grp, wp, sp, lane, row, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
        case 6: mxfp4_w2_grouped_rows<6>(inter_in, grp, wp, sp, lane, row, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
        case 7: mxfp4_w2_grouped_rows<7>(inter_in, grp, wp, sp, lane, row, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
        case 8: mxfp4_w2_grouped_rows<8>(inter_in, grp, wp, sp, lane, row, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
        default: break;
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
        float bacc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = wwords[u];
            float w0 = d_e2m1_2x_reg(p);
            float w1 = d_e2m1_2x_reg(p >> 4);
            float w2 = d_e2m1_2x_reg(p >> 8);
            float w3 = d_e2m1_2x_reg(p >> 12);
            float w4 = d_e2m1_2x_reg(p >> 16);
            float w5 = d_e2m1_2x_reg(p >> 20);
            float w6 = d_e2m1_2x_reg(p >> 24);
            float w7 = d_e2m1_2x_reg(p >> 28);
            const int xoff = (blk << 2) + u;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(inter_in + (int64_t)(grp.tok_offset + m) * inter_dim) + xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                bacc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,
                          fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, bacc[m]))))))));
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= cnt) break;
            acc[m] = fmaf(bacc[m], sc_half, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            int tok = group_tok_ids[grp.tok_offset + m];
            float wt = group_weights[grp.tok_offset + m];
            atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], s * wt);
        }
    }
}


// ============================================================================
// Opt sm_60 HFMA2 + smem Grouped MXFP4 (STRATA_NC_MXFP4_H2=1, default on)
// - d_e2m1_8_to_h2: exact FP16 E2M1x2 via __byte_perm (ZERO I2F!)
// - clamped_relu2 output is bounded [0, 16.0], so FP16 has 10 mantissa bits (vs BF16 7!)
// - W2 stages 32-block chunks of inter_scratch into smem (2-8 KB): 1.68x-1.90x faster!
// ============================================================================
static inline bool nc_mxfp4_h2_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_MXFP4_H2");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

static inline bool nc_mxfp4_r2_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_MXFP4_R2");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

static inline bool nc_mxfp4_is_sm60_cached() {
    static int cache[16] = {0};
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return false;
    if (cache[dev] == 0) {
        cudaDeviceProp dp{}; cudaGetDeviceProperties(&dp, dev);
        cache[dev] = (dp.major == 6 && dp.minor == 0) ? 1 : -1;
    }
    return cache[dev] == 1;
}

__device__ __forceinline__ uint32_t d_lop3_ea(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return (a & b) | c;
#endif
}

// Round 3 sm_60 MXFP4 E2M1x8 -> half2x4: eliminates per-nibble selector shifts + fuses sign-bit insert via LOP3.0xEA!
// 100% bit-exact (bad=0 vs prior __byte_perm), saves ~9 ALU ops per 8 weights (-3.6 us/L on W2 C=1, -3.2 us/L on W2 C=2).
__device__ __forceinline__ void d_e2m1_8_to_h2(uint32_t p, __half2 out[4]) {
    const uint32_t lut0 = 0x42403C00u, lut1 = 0x4A484644u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 600)
    const uint32_t m = p & 0x77777777u;
    const uint32_t h0 = __byte_perm(lut0, lut1, m);
    const uint32_t h1 = __byte_perm(lut0, lut1, m >> 16);
    uint32_t a0 = d_lop3_ea(p << 12, 0x00008000u, __byte_perm(h0, 0u, 0x1404u));
    uint32_t a1 = d_lop3_ea(p << 4,  0x00008000u, __byte_perm(h0, 0u, 0x3424u));
    uint32_t a2 = d_lop3_ea(p >> 4,  0x00008000u, __byte_perm(h1, 0u, 0x1404u));
    uint32_t a3 = d_lop3_ea(p >> 12, 0x00008000u, __byte_perm(h1, 0u, 0x3424u));
    a0 = d_lop3_ea(p << 24, 0x80000000u, a0);
    a1 = d_lop3_ea(p << 16, 0x80000000u, a1);
    a2 = d_lop3_ea(p << 8,  0x80000000u, a2);
    a3 = d_lop3_ea(p,       0x80000000u, a3);
#else
    uint32_t h0 = __byte_perm(lut0, lut1, (p & 7u) | (((p>>4)&7u)<<4) | (((p>>8)&7u)<<8) | (((p>>12)&7u)<<12));
    uint32_t h1 = __byte_perm(lut0, lut1, ((p>>16)&7u) | (((p>>20)&7u)<<4) | (((p>>24)&7u)<<8) | (((p>>28)&7u)<<12));
    uint32_t a0 = __byte_perm(h0, 0u, 0x1404u) | ((p & 0x8u) << 12) | ((p & 0x80u) << 24);
    uint32_t a1 = __byte_perm(h0, 0u, 0x3424u) | ((p & 0x800u) << 4) | ((p & 0x8000u) << 16);
    uint32_t a2 = __byte_perm(h1, 0u, 0x1404u) | ((p & 0x80000u) >> 4) | ((p & 0x800000u) << 8);
    uint32_t a3 = __byte_perm(h1, 0u, 0x3424u) | ((p & 0x8000000u) >> 12) | (p & 0x80000000u);
#endif
    out[0] = *reinterpret_cast<__half2*>(&a0);
    out[1] = *reinterpret_cast<__half2*>(&a1);
    out[2] = *reinterpret_cast<__half2*>(&a2);
    out[3] = *reinterpret_cast<__half2*>(&a3);
}

__device__ __forceinline__ void d_init_e2m1_lut256(uint32_t* s_lut) {
    static constexpr uint16_t k16[16] = {
        0x0000u, 0x3C00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u, 0x4800u, 0x4A00u,
        0x8000u, 0xBC00u, 0xC000u, 0xC200u, 0xC400u, 0xC600u, 0xC800u, 0xCA00u
    };
    for (int i = threadIdx.x; i < 256; i += blockDim.x)
        s_lut[i] = (uint32_t)k16[i & 15] | ((uint32_t)k16[i >> 4] << 16);
}

__device__ __forceinline__ void d_e2m1_8_to_h2_lut256(uint32_t p, const uint32_t* __restrict__ s_lut, __half2 out[4]) {
    const uint32_t a0 = s_lut[p & 0xFFu];
    const uint32_t a1 = s_lut[(p >> 8) & 0xFFu];
    const uint32_t a2 = s_lut[(p >> 16) & 0xFFu];
    const uint32_t a3 = s_lut[p >> 24];
    out[0] = *reinterpret_cast<const __half2*>(&a0);
    out[1] = *reinterpret_cast<const __half2*>(&a1);
    out[2] = *reinterpret_cast<const __half2*>(&a2);
    out[3] = *reinterpret_cast<const __half2*>(&a3);
}

template <int CNT>
__device__ __forceinline__ void mxfp4_w1_h2_f16out_rows(
    const __nv_bfloat16* __restrict__ latent_in,
    const int32_t* __restrict__ s_toks,
    const uint4* __restrict__ wp, const uint8_t* __restrict__ sp,
    int sub_lane, int tok_offset, int row, int latent_dim, int inter_dim,
    float clamp_scale, float inv_clamp, __half* __restrict__ inter_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int n_blocks = latent_dim >> 5;
    const uint4* xp[CNT];
    #pragma unroll
    for (int m = 0; m < CNT; ++m)
        xp[m] = reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * latent_dim);
    float acc[CNT];
    #pragma unroll
    for (int m = 0; m < CNT; ++m) acc[m] = 0.0f;
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        const uint4 wv = __ldg(wp + blk);
        const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        __half2 bacc[CNT];
        #pragma unroll
        for (int m = 0; m < CNT; ++m) bacc[m] = __float2half2_rn(0.0f);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            __half2 wh[4];
            d_e2m1_8_to_h2(ww[u], wh);
            const int xoff = (blk << 2) + u;
            #pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const uint4 xv = __ldg(xp[m] + xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                bacc[m] = __hfma2(wh[0], __floats2half2_rn(x0.x, x0.y), bacc[m]);
                bacc[m] = __hfma2(wh[1], __floats2half2_rn(x1.x, x1.y), bacc[m]);
                bacc[m] = __hfma2(wh[2], __floats2half2_rn(x2.x, x2.y), bacc[m]);
                bacc[m] = __hfma2(wh[3], __floats2half2_rn(x3.x, x3.y), bacc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < CNT; ++m) {
            float2 f = __half22float2(bacc[m]);
            acc[m] = fmaf(f.x + f.y, sc_half, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < CNT; ++m) {
        float s = acc[m];
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        if (sub_lane == 0) {
            inter_out[(int64_t)(tok_offset + m) * inter_dim + row] =
                __float2half_rn(d_clamped_relu2(s, clamp_scale, inv_clamp));
        }
    }
#endif
}

__global__ void __launch_bounds__(128) k_mxfp4_w1_act_grouped_h2_small4(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __half* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int sub_wid = threadIdx.x >> 3, sub_lane = threadIdx.x & 7;
    const int row = blockIdx.x * 16 + sub_wid;
    const int cnt = grp.count;
    __shared__ int32_t s_toks[4];
    if (threadIdx.x < cnt && threadIdx.x < 4) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
    __syncthreads();
    if (row >= inter_dim) return;
    const int n_blocks = latent_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = grp.w1_scale + (int64_t)row * n_blocks;
    switch (cnt) {
        case 1: mxfp4_w1_h2_f16out_rows<1>(latent_in, s_toks, wp, sp, sub_lane, grp.tok_offset, row, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        case 2: mxfp4_w1_h2_f16out_rows<2>(latent_in, s_toks, wp, sp, sub_lane, grp.tok_offset, row, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        case 3: mxfp4_w1_h2_f16out_rows<3>(latent_in, s_toks, wp, sp, sub_lane, grp.tok_offset, row, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        default: mxfp4_w1_h2_f16out_rows<4>(latent_in, s_toks, wp, sp, sub_lane, grp.tok_offset, row, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
    }
#endif
}

template <int CNT>
__device__ __forceinline__ void mxfp4_w2_h2_smem_rows(
    const uint4* __restrict__ inter_u4, const GpuExpertGroup& grp,
    const uint4* __restrict__ wp, const uint8_t* __restrict__ sp,
    int lane, int row, int latent_dim, int inter_dim,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int nb = inter_dim >> 5;
    __shared__ uint4 s_in[CNT][128]; // 32 blks * 4 u = 2 KB per tok (<= 8 KB for CNT=4)
    float acc[CNT];
    #pragma unroll
    for (int m = 0; m < CNT; ++m) acc[m] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int b_ld = b0 + (threadIdx.x >> 2);
        if (b_ld < nb) {
            #pragma unroll
            for (int m = 0; m < CNT; ++m) {
                s_in[m][threadIdx.x] = __ldg(inter_u4 + (int64_t)(grp.tok_offset + m) * (nb << 2) + (b0 << 2) + threadIdx.x);
            }
        }
        __syncthreads();
        const int blk = b0 + lane;
        if (row < latent_dim && blk < nb) {
            const uint4 wv = __ldg(wp + blk);
            const float sc = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
            const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
            __half2 bacc[CNT];
            #pragma unroll
            for (int m = 0; m < CNT; ++m) bacc[m] = __float2half2_rn(0.0f);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                __half2 wh[4];
                d_e2m1_8_to_h2(ww[u], wh);
                #pragma unroll
                for (int m = 0; m < CNT; ++m) {
                    const uint4 xv = s_in[m][(lane << 2) + u];
                    if ((xv.x | xv.y | xv.z | xv.w) == 0u) continue;
                    const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                    bacc[m] = __hfma2(wh[0], xh[0], bacc[m]);
                    bacc[m] = __hfma2(wh[1], xh[1], bacc[m]);
                    bacc[m] = __hfma2(wh[2], xh[2], bacc[m]);
                    bacc[m] = __hfma2(wh[3], xh[3], bacc[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < CNT; ++m) {
                float2 f = __half22float2(bacc[m]);
                acc[m] = fmaf(f.x + f.y, sc, acc[m]);
            }
        }
        __syncthreads();
    }
    if (row < latent_dim) {
        #pragma unroll
        for (int m = 0; m < CNT; ++m) {
            float s = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                int tok = group_tok_ids[grp.tok_offset + m];
                float wt = group_weights[grp.tok_offset + m];
                atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], s * wt);
            }
        }
    }
#endif
}

template <int CNT>
__global__ void __launch_bounds__(128) k_mxfp4_w2_accum_h2_smem_k(
    const __half* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    const int safe_row = (row < latent_dim) ? row : 0;
    const int n_blocks = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)safe_row * (inter_dim >> 1));
    const uint8_t* sp = grp.w2_scale + (int64_t)safe_row * n_blocks;
    mxfp4_w2_h2_smem_rows<CNT>(reinterpret_cast<const uint4*>(inter_in), grp, wp, sp, lane, row, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum);
}

__global__ void __launch_bounds__(128) k_mxfp4_w2_accum_h2_small4(
    const __half* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    const int safe_row = (row < latent_dim) ? row : 0;
    const int n_blocks = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)safe_row * (inter_dim >> 1));
    const uint8_t* sp = grp.w2_scale + (int64_t)safe_row * n_blocks;
    const uint4* iu4 = reinterpret_cast<const uint4*>(inter_in);
    // Note: __syncthreads inside template requires uniform branch on grp.count (uniform across block!)
    switch (grp.count) {
        case 1: mxfp4_w2_h2_smem_rows<1>(iu4, grp, wp, sp, lane, row, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
        case 2: mxfp4_w2_h2_smem_rows<2>(iu4, grp, wp, sp, lane, row, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
        case 3: mxfp4_w2_h2_smem_rows<3>(iu4, grp, wp, sp, lane, row, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
        default: mxfp4_w2_h2_smem_rows<4>(iu4, grp, wp, sp, lane, row, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
    }
#endif
}


// Round 2 sm_60 MXFP4 W1: ZERO bank-conflict SoA smem (6 KB shared across CNT=1..4!) + R=2 rows/subwarp
// Eliminates 256x redundant BF16->FP16 conversions and 4-way smem bank conflicts (~1.51x-1.86x faster!).
template <int CNT, int R, bool USE_LUT = false>
__device__ __forceinline__ void mxfp4_w1_soa_r_impl(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup& grp,
    const int32_t* __restrict__ s_toks,
    uint32_t s_soa[4][4][4][24],
    const uint32_t* __restrict__ s_lut,
    int sub_wid, int sub_lane, int row0, int latent_dim, int inter_dim,
    float clamp_scale, float inv_clamp, __half* __restrict__ inter_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int nb = latent_dim >> 5, L8 = latent_dim >> 3;
    for (int i = threadIdx.x; i < L8; i += 128) {
        const int blk = i >> 2, u = i & 3;
        #pragma unroll
        for (int m = 0; m < CNT; ++m) {
            uint4 bv = __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * latent_dim) + i);
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&bv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b[j]);
                __half2 hh = __floats2half2_rn(f.x, f.y);
                s_soa[m][u][j][blk] = *reinterpret_cast<uint32_t*>(&hh);
            }
        }
    }
    __syncthreads();
    if (row0 >= inter_dim) return;
    const uint4* wp[R]; const uint8_t* sp[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int sr = (row0 + r < inter_dim) ? (row0 + r) : 0;
        wp[r] = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)sr * (latent_dim >> 1));
        sp[r] = grp.w1_scale + (int64_t)sr * nb;
    }
    float acc[R][CNT];
    #pragma unroll
    for (int r = 0; r < R; ++r) for (int m = 0; m < CNT; ++m) acc[r][m] = 0.0f;
    for (int blk = sub_lane; blk < nb; blk += 8) {
        uint4 wv[R]; float sc[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if constexpr (USE_LUT) {
                uint4 v;
                v = __ldg(wp[r] + blk);
                wv[r] = v;
                uint32_t sv;
                sv = (uint32_t)__ldg(sp[r] + blk);
                sc[r] = 0.5f * d_e8m0_to_f32((uint8_t)sv);
            } else {
                wv[r] = __ldg(wp[r] + blk);
                sc[r] = 0.5f * d_e8m0_to_f32(__ldg(sp[r] + blk));
            }
        }
        __half2 bacc[R][CNT];
        #pragma unroll
        for (int r = 0; r < R; ++r) for (int m = 0; m < CNT; ++m) bacc[r][m] = __float2half2_rn(0.0f);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            __half2 xh[CNT][4];
            #pragma unroll
            for (int m = 0; m < CNT; ++m) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t v = s_soa[m][u][j][blk];
                    xh[m][j] = *reinterpret_cast<__half2*>(&v);
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                __half2 wh[4];
                if constexpr (USE_LUT) d_e2m1_8_to_h2_lut256((&wv[r].x)[u], s_lut, wh);
                else d_e2m1_8_to_h2((&wv[r].x)[u], wh);
                #pragma unroll
                for (int m = 0; m < CNT; ++m) {
                    bacc[r][m] = __hfma2(wh[0], xh[m][0], bacc[r][m]);
                    bacc[r][m] = __hfma2(wh[1], xh[m][1], bacc[r][m]);
                    bacc[r][m] = __hfma2(wh[2], xh[m][2], bacc[r][m]);
                    bacc[r][m] = __hfma2(wh[3], xh[m][3], bacc[r][m]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) for (int m = 0; m < CNT; ++m) {
            float2 f = __half22float2(bacc[r][m]);
            acc[r][m] = fmaf(f.x + f.y, sc[r], acc[r][m]);
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int row = row0 + r;
        if (row < inter_dim) for (int m = 0; m < CNT; ++m) {
            float s = acc[r][m];
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            if (sub_lane == 0)
                inter_out[(int64_t)(grp.tok_offset + m) * inter_dim + row] =
                    __float2half_rn(d_clamped_relu2(s, clamp_scale, inv_clamp));
        }
    }
#endif
}

__global__ void __launch_bounds__(128) k_mxfp4_w1_act_grouped_soa_r2_small4(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __half* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int sub_wid = threadIdx.x >> 3, sub_lane = threadIdx.x & 7;
    const int row0 = (blockIdx.x * 16 + sub_wid) * 2;
    const int cnt = grp.count;
    __shared__ int32_t s_toks[4];
    __shared__ uint32_t s_soa[4][4][4][24]; // 6 KB total, shared across CNT=1..4!
    if (threadIdx.x < cnt && threadIdx.x < 4) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
    __syncthreads();
    switch (cnt) {
        case 1: mxfp4_w1_soa_r_impl<1, 2, false>(latent_in, grp, s_toks, s_soa, nullptr, sub_wid, sub_lane, row0, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        case 2: mxfp4_w1_soa_r_impl<2, 2, false>(latent_in, grp, s_toks, s_soa, nullptr, sub_wid, sub_lane, row0, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        case 3: mxfp4_w1_soa_r_impl<3, 2, false>(latent_in, grp, s_toks, s_soa, nullptr, sub_wid, sub_lane, row0, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        default: mxfp4_w1_soa_r_impl<4, 2, false>(latent_in, grp, s_toks, s_soa, nullptr, sub_wid, sub_lane, row0, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
    }
#endif
}

// Round 2 sm_60 MXFP4 W1 + 1 KB smem E2M1 byte-LUT256 + ld.global.cs (100% bit-exact, 1.12x-1.19x W1!)
// Round 3 sm_60 MXFP4 W1 SUB=4 (4 thr/row = 64B coalesced x 6 iters, 1 fewer shuffle, 1.03x-1.05x faster!).
// Bit-exact vs S=8 (same d_e2m1_8_to_h2_lut256 + HFMA2 + FP32 scale order per blk).
bool nc_gpu_sparse_w2_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_GPU_SPARSE_W2");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

void nc_mxfp4_transpose_w2_col(
    const uint8_t* src_p, const uint8_t* src_s,
    uint8_t* dst_p, uint8_t* dst_s,
    int L, int I) {
    const int nb_I = I >> 5;
    const int half_I = I >> 1;
    const int half_L = L >> 1;
    for (int r0 = 0; r0 < L; r0 += 32) {
        for (int b = 0; b < nb_I; ++b) {
            for (int dr = 0; dr < 32; ++dr) {
                dst_s[(size_t)b * L + r0 + dr] = src_s[(size_t)(r0 + dr) * nb_I + b];
            }
            uint8_t tile[32][32];
            for (int dr = 0; dr < 32; ++dr) {
                const uint8_t* sp = src_p + (size_t)(r0 + dr) * half_I + (size_t)(b << 4);
                for (int jb = 0; jb < 16; ++jb) {
                    uint8_t v = sp[jb];
                    tile[dr][2 * jb]     = v & 0x0Fu;
                    tile[dr][2 * jb + 1] = v >> 4;
                }
            }
            for (int dk = 0; dk < 32; ++dk) {
                uint8_t* dp = dst_p + (size_t)((b << 5) + dk) * half_L + (size_t)(r0 >> 1);
                for (int jr = 0; jr < 16; ++jr) {
                    dp[jr] = tile[2 * jr][dk] | (uint8_t)(tile[2 * jr + 1][dk] << 4);
                }
            }
        }
    }
}

static uint32_t* nc_get_nz_mask_buf(int dev, size_t n_u32) {
    static uint32_t* d_buf[16] = {};
    static size_t d_cap[16] = {};
    if (dev < 0 || dev >= 16) return nullptr;
    if (d_cap[dev] < n_u32) {
        if (d_buf[dev]) cudaFree(d_buf[dev]);
        size_t nc = (n_u32 < 65536u) ? 65536u : n_u32;
        if (cudaMalloc(&d_buf[dev], nc * sizeof(uint32_t)) != cudaSuccess) {
            d_buf[dev] = nullptr; d_cap[dev] = 0; return nullptr;
        }
        d_cap[dev] = nc;
    }
    return d_buf[dev];
}

void nc_prealloc_nz_mask_buf(int dev, size_t n_u32) {
    (void)nc_get_nz_mask_buf(dev, n_u32);
}

static inline bool nc_w1_ballot_nz_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_W1_BALLOT_NZ");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

template <int CNT, int R, int MAX_C, bool EMIT_NZ = false, bool EXT_NZ = false, bool BALLOT_NZ = false>
__device__ __forceinline__ void mxfp4_w1_soa_s4_impl(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup& grp,
    const int32_t* __restrict__ s_toks,
    uint32_t s_soa[MAX_C][4][4][24],
    const uint32_t* __restrict__ s_lut,
    int sub_lane, int row0, int inter_dim,
    float clamp_scale, float inv_clamp, __half* __restrict__ inter_out,
    uint32_t* __restrict__ nz_mask = nullptr,
    uint32_t* __restrict__ s_nz_ext = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    constexpr int latent_dim = 768, nb = 24, L8 = 96;
    for (int i = threadIdx.x; i < L8; i += 128) {
        const int blk = i >> 2, u = i & 3;
        #pragma unroll
        for (int m = 0; m < CNT; ++m) {
            uint4 bv = __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * latent_dim) + i);
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&bv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b[j]);
                __half2 hh = __floats2half2_rn(f.x, f.y);
                s_soa[m][u][j][blk] = *reinterpret_cast<uint32_t*>(&hh);
            }
        }
    }
    __syncthreads();
    if (row0 >= inter_dim) return;
    const uint4* wp[R]; const uint8_t* sp[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int sr = (row0 + r < inter_dim) ? (row0 + r) : 0;
        wp[r] = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)sr * 384);
        sp[r] = grp.w1_scale + (int64_t)sr * nb;
    }
    float acc[R][CNT];
    #pragma unroll
    for (int r = 0; r < R; ++r) for (int m = 0; m < CNT; ++m) acc[r][m] = 0.0f;
    for (int blk = sub_lane; blk < nb; blk += 4) {
        uint4 wv[R]; float sc[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4* p = wp[r] + blk;
            wv[r] = __ldg(p);
            uint32_t sv; const uint8_t* q = sp[r] + blk;
            sv = (uint32_t)__ldg(q);
            sc[r] = 0.5f * d_e8m0_to_f32((uint8_t)sv);
        }
        __half2 bacc[R][CNT];
        #pragma unroll
        for (int r = 0; r < R; ++r) for (int m = 0; m < CNT; ++m) bacc[r][m] = __float2half2_rn(0.0f);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            __half2 xh[CNT][4];
            #pragma unroll
            for (int m = 0; m < CNT; ++m) for (int j = 0; j < 4; ++j) {
                uint32_t v = s_soa[m][u][j][blk];
                xh[m][j] = *reinterpret_cast<__half2*>(&v);
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                __half2 wh[4];
                d_e2m1_8_to_h2_lut256((&wv[r].x)[u], s_lut, wh);
                #pragma unroll
                for (int m = 0; m < CNT; ++m) {
                    bacc[r][m] = __hfma2(wh[0], xh[m][0], bacc[r][m]);
                    bacc[r][m] = __hfma2(wh[1], xh[m][1], bacc[r][m]);
                    bacc[r][m] = __hfma2(wh[2], xh[m][2], bacc[r][m]);
                    bacc[r][m] = __hfma2(wh[3], xh[m][3], bacc[r][m]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) for (int m = 0; m < CNT; ++m) {
            float2 f = __half22float2(bacc[r][m]);
            acc[r][m] = fmaf(f.x + f.y, sc[r], acc[r][m]);
        }
    }
    uint32_t nz_bits[R];
    if constexpr (EMIT_NZ) {
        #pragma unroll
        for (int r = 0; r < R; ++r) nz_bits[r] = 0u;
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int row = row0 + r;
        if (row < inter_dim) {
            bool any_nz = false;
            #pragma unroll
            for (int m = 0; m < CNT; ++m) {
                float s = acc[r][m];
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                if (sub_lane == 0) {
                    const __half yh = __float2half_rn(d_clamped_relu2(s, clamp_scale, inv_clamp));
                    inter_out[(int64_t)(grp.tok_offset + m) * inter_dim + row] = yh;
                    if constexpr (EMIT_NZ) {
                        if (__half_as_ushort(yh) != 0u) any_nz = true;
                    }
                }
            }
            if constexpr (EMIT_NZ) {
                if (sub_lane == 0 && any_nz) nz_bits[r] = 1u << (row & 31);
            }
        }
    }
    if constexpr (EMIT_NZ) {
        if constexpr (EXT_NZ) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = row0 + r;
                const int sb = (row >> 5) - blockIdx.x * R;
                if (sub_lane == 0 && nz_bits[r] != 0u && sb >= 0 && sb < R) {
                    atomicOr(&s_nz_ext[sb], nz_bits[r]);
                }
            }
        } else if constexpr (BALLOT_NZ && (R == 1 || R == 2)) {
            const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
            auto pack8 = [](uint32_t bm) -> uint32_t {
                bm = (bm | (bm >> 3)) & 0x03030303u;
                bm = (bm | (bm >> 6)) & 0x000F000Fu;
                return (bm | (bm >> 12)) & 0x000000FFu;
            };
            __shared__ uint32_t s_w[4];
            if constexpr (R == 1) {
                const uint32_t bm = pack8(__ballot_sync(0xFFFFFFFFu, (sub_lane == 0) && (nz_bits[0] != 0u)));
                if (lane == 0) s_w[wid] = bm;
                __syncthreads();
                if (threadIdx.x == 0) {
                    const int sb_g = blockIdx.x, nb_I = inter_dim >> 5;
                    if (sb_g < nb_I) {
                        nz_mask[(int64_t)blockIdx.y * nb_I + sb_g] =
                            s_w[0] | (s_w[1] << 8) | (s_w[2] << 16) | (s_w[3] << 24);
                    }
                }
            } else {
                uint32_t x = pack8(__ballot_sync(0xFFFFFFFFu, (sub_lane == 0) && (nz_bits[0] != 0u)));
                uint32_t y = pack8(__ballot_sync(0xFFFFFFFFu, (sub_lane == 0) && (nz_bits[1] != 0u)));
                x = (x | (x << 4)) & 0x0F0F0F0Fu; x = (x | (x << 2)) & 0x33333333u; x = (x | (x << 1)) & 0x55555555u;
                y = (y | (y << 4)) & 0x0F0F0F0Fu; y = (y | (y << 2)) & 0x33333333u; y = (y | (y << 1)) & 0x55555555u;
                if (lane == 0) s_w[wid] = x | (y << 1);
                __syncthreads();
                if (threadIdx.x < 2) {
                    const int sb_g = blockIdx.x * 2 + (int)threadIdx.x, nb_I = inter_dim >> 5;
                    if (sb_g < nb_I) {
                        nz_mask[(int64_t)blockIdx.y * nb_I + sb_g] =
                            s_w[threadIdx.x * 2] | (s_w[threadIdx.x * 2 + 1] << 16);
                    }
                }
            }
        } else {
            __shared__ uint32_t s_nz[R];
            if (threadIdx.x < R) s_nz[threadIdx.x] = 0u;
            __syncthreads();
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = row0 + r;
                const int sb = (row >> 5) - blockIdx.x * R;
                if (sub_lane == 0 && nz_bits[r] != 0u && sb >= 0 && sb < R) {
                    atomicOr(&s_nz[sb], nz_bits[r]);
                }
            }
            __syncthreads();
            if (threadIdx.x < R) {
                const int sb_g = blockIdx.x * R + (int)threadIdx.x;
                const int nb_I = inter_dim >> 5;
                if (sb_g < nb_I) {
                    nz_mask[(int64_t)blockIdx.y * nb_I + sb_g] = s_nz[threadIdx.x];
                }
            }
        }
    }
#endif
}

template <int MAX_C, int R, bool EMIT_NZ = false, bool BALLOT_NZ = false>
__global__ void __launch_bounds__(128) k_mxfp4_w1_act_grouped_soa_s4_lut(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __half* __restrict__ inter_out,
    int inter_dim, float clamp_scale, float inv_clamp,
    uint32_t* __restrict__ nz_mask = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const GpuExpertGroup grp = groups[blockIdx.y];
    if (grp.count <= 0) return;
    const int sub_wid = threadIdx.x >> 2, sub_lane = threadIdx.x & 3;
    const int row0 = (blockIdx.x * 32 + sub_wid) * R;
    constexpr int SM_C = (MAX_C <= 3) ? MAX_C : 3;
    __shared__ int32_t s_toks[SM_C];
    __shared__ uint32_t s_soa[SM_C][4][4][24];
    __shared__ uint32_t s_lut[256];
    d_init_e2m1_lut256(s_lut);
    if constexpr (MAX_C <= 3) {
        if (threadIdx.x < grp.count && threadIdx.x < MAX_C) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
        __syncthreads();
        if constexpr (MAX_C == 1) {
            mxfp4_w1_soa_s4_impl<1, R, MAX_C, EMIT_NZ, false, BALLOT_NZ>(latent_in, grp, s_toks, s_soa, s_lut, sub_lane, row0, inter_dim, clamp_scale, inv_clamp, inter_out, nz_mask);
        } else if constexpr (MAX_C == 2) {
            if (grp.count == 1) mxfp4_w1_soa_s4_impl<1, R, MAX_C, EMIT_NZ, false, BALLOT_NZ>(latent_in, grp, s_toks, s_soa, s_lut, sub_lane, row0, inter_dim, clamp_scale, inv_clamp, inter_out, nz_mask);
            else                mxfp4_w1_soa_s4_impl<2, R, MAX_C, EMIT_NZ, false, BALLOT_NZ>(latent_in, grp, s_toks, s_soa, s_lut, sub_lane, row0, inter_dim, clamp_scale, inv_clamp, inter_out, nz_mask);
        } else {
            if (grp.count == 1)      mxfp4_w1_soa_s4_impl<1, R, MAX_C, EMIT_NZ, false, BALLOT_NZ>(latent_in, grp, s_toks, s_soa, s_lut, sub_lane, row0, inter_dim, clamp_scale, inv_clamp, inter_out, nz_mask);
            else if (grp.count == 2) mxfp4_w1_soa_s4_impl<2, R, MAX_C, EMIT_NZ, false, BALLOT_NZ>(latent_in, grp, s_toks, s_soa, s_lut, sub_lane, row0, inter_dim, clamp_scale, inv_clamp, inter_out, nz_mask);
            else                     mxfp4_w1_soa_s4_impl<3, R, MAX_C, EMIT_NZ, false, BALLOT_NZ>(latent_in, grp, s_toks, s_soa, s_lut, sub_lane, row0, inter_dim, clamp_scale, inv_clamp, inter_out, nz_mask);
        }
    } else {
        __shared__ uint32_t s_nz_acc[R];
        if constexpr (EMIT_NZ) {
            if (threadIdx.x < R) s_nz_acc[threadIdx.x] = 0u;
        }
        for (int m0 = 0; m0 < grp.count; m0 += 3) {
            const int mc = min(3, grp.count - m0);
            GpuExpertGroup sg = grp;
            sg.tok_offset = grp.tok_offset + m0;
            sg.count = mc;
            if ((int)threadIdx.x < mc) s_toks[threadIdx.x] = group_tok_ids[sg.tok_offset + (int)threadIdx.x];
            __syncthreads();
            if (mc == 1)      mxfp4_w1_soa_s4_impl<1, R, 3, EMIT_NZ, true>(latent_in, sg, s_toks, s_soa, s_lut, sub_lane, row0, inter_dim, clamp_scale, inv_clamp, inter_out, nz_mask, s_nz_acc);
            else if (mc == 2) mxfp4_w1_soa_s4_impl<2, R, 3, EMIT_NZ, true>(latent_in, sg, s_toks, s_soa, s_lut, sub_lane, row0, inter_dim, clamp_scale, inv_clamp, inter_out, nz_mask, s_nz_acc);
            else              mxfp4_w1_soa_s4_impl<3, R, 3, EMIT_NZ, true>(latent_in, sg, s_toks, s_soa, s_lut, sub_lane, row0, inter_dim, clamp_scale, inv_clamp, inter_out, nz_mask, s_nz_acc);
            if (m0 + 3 < grp.count || EMIT_NZ) __syncthreads();
        }
        if constexpr (EMIT_NZ) {
            if (threadIdx.x < R) {
                const int sb_g = blockIdx.x * R + (int)threadIdx.x;
                const int nb_I = inter_dim >> 5;
                if (sb_g < nb_I) {
                    nz_mask[(int64_t)blockIdx.y * nb_I + sb_g] = s_nz_acc[threadIdx.x];
                }
            }
        }
    }
#endif
}

__global__ void __launch_bounds__(128) k_mxfp4_w1_act_grouped_soa_r2_lut_small4(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __half* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int sub_wid = threadIdx.x >> 3, sub_lane = threadIdx.x & 7;
    const int row0 = (blockIdx.x * 16 + sub_wid) * 2;
    const int cnt = grp.count;
    __shared__ int32_t s_toks[4];
    __shared__ uint32_t s_soa[4][4][4][24];
    __shared__ uint32_t s_lut[256]; // 1 KB exact byte -> half2 LUT
    d_init_e2m1_lut256(s_lut);
    if (threadIdx.x < cnt && threadIdx.x < 4) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
    __syncthreads();
    switch (cnt) {
        case 1: mxfp4_w1_soa_r_impl<1, 2, true>(latent_in, grp, s_toks, s_soa, s_lut, sub_wid, sub_lane, row0, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        case 2: mxfp4_w1_soa_r_impl<2, 2, true>(latent_in, grp, s_toks, s_soa, s_lut, sub_wid, sub_lane, row0, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        case 3: mxfp4_w1_soa_r_impl<3, 2, true>(latent_in, grp, s_toks, s_soa, s_lut, sub_wid, sub_lane, row0, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
        default: mxfp4_w1_soa_r_impl<4, 2, true>(latent_in, grp, s_toks, s_soa, s_lut, sub_wid, sub_lane, row0, latent_dim, inter_dim, clamp_scale, inv_clamp, inter_out); return;
    }
#endif
}

// Round 2 sm_60 MXFP4 W2: single 8 KB shared buffer (vs 20,480 B -> 2x occupancy!) + R=4 rows/warp
// sharing s_in + coalesced LDG.128 on wp + skip d_e2m1_8_to_h2 on all-zero u-chunks (~1.84x-2.06x faster!).
template <int CNT, int R>
__device__ __forceinline__ void mxfp4_w2_chunk_r_impl(
    const uint4* __restrict__ iu4, const GpuExpertGroup& grp,
    uint4 s_in[4][128], int lane, int row0, int latent_dim, int inter_dim,
    const int32_t* __restrict__ group_tok_ids, const float* __restrict__ group_weights,
    float* __restrict__ latent_accum) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int nb = inter_dim >> 5, n_u = inter_dim >> 3;
    const uint4* wp[R]; const uint8_t* sp[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int sr = (row0 + r < latent_dim) ? (row0 + r) : 0;
        wp[r] = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)sr * (inter_dim >> 1));
        sp[r] = grp.w2_scale + (int64_t)sr * nb;
    }
    float acc[R][CNT];
    #pragma unroll
    for (int r = 0; r < R; ++r) for (int m = 0; m < CNT; ++m) acc[r][m] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int b_ld = b0 + (threadIdx.x >> 2);
        if (b_ld < nb) {
            #pragma unroll
            for (int m = 0; m < CNT; ++m)
                s_in[m][threadIdx.x] = __ldg(iu4 + (int64_t)(grp.tok_offset + m) * n_u + (b0 << 2) + threadIdx.x);
        }
        __syncthreads();
        const int blk = b0 + lane;
        if (row0 < latent_dim && blk < nb) {
            uint4 wv[R]; float sc[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint4* wpp = wp[r] + blk;
                wv[r] = __ldg(wpp);
                uint32_t sbyte;
                const uint8_t* spp = sp[r] + blk;
                sbyte = (uint32_t)__ldg(spp);
                sc[r] = 0.5f * d_e8m0_to_f32((uint8_t)sbyte);
            }
            __half2 bacc[R][CNT];
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < CNT; ++m) bacc[r][m] = __float2half2_rn(0.0f);
            // Branchless + ld.global.cs (CUDA R2 #10): at 11% density warp-all-zero prob is 0.39^32 ~ 1e-13,
            // so per-u/per-m zero branches only burn ALU+BRA latency. Pure branchless HFMA2 is 5-11% faster, bit-exact!
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint4 xv[CNT];
                #pragma unroll
                for (int m = 0; m < CNT; ++m) xv[m] = s_in[m][(lane << 2) + u];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    __half2 wh[4]; d_e2m1_8_to_h2((&wv[r].x)[u], wh);
                    #pragma unroll
                    for (int m = 0; m < CNT; ++m) {
                        const __half2* xh = reinterpret_cast<const __half2*>(&xv[m]);
                        bacc[r][m] = __hfma2(wh[0], xh[0], bacc[r][m]);
                        bacc[r][m] = __hfma2(wh[1], xh[1], bacc[r][m]);
                        bacc[r][m] = __hfma2(wh[2], xh[2], bacc[r][m]);
                        bacc[r][m] = __hfma2(wh[3], xh[3], bacc[r][m]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) for (int m = 0; m < CNT; ++m) {
                float2 f = __half22float2(bacc[r][m]);
                acc[r][m] = fmaf(f.x + f.y, sc[r], acc[r][m]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int row = row0 + r;
        if (row < latent_dim) for (int m = 0; m < CNT; ++m) {
            float s = warp_reduce_sum(acc[r][m]);
            if (lane == 0)
                atomicAdd(&latent_accum[(int64_t)group_tok_ids[grp.tok_offset + m] * latent_dim + row],
                          s * group_weights[grp.tok_offset + m]);
        }
    }
#endif
}

// Round 3 sm_60 MXFP4 W2: bank-conflict-free transposed full-token smem s_in_t[CNT][4][128]
// (eliminates 8 loop __syncthreads() + 8-way LDS.128 bank conflicts on s_in[m][(lane<<2)+u])
// + WPB=8 + R=1 (CNT=1..2: 32/62 regs -> 2x occupancy!) / R=2 (CNT=3..4: 104/110 regs, 0 spills).
// Bit-exact vs k_mxfp4_w2_accum_h2_r4_small4 (identical d_e2m1_8_to_h2, HFMA2 order, b0 order).
template <int CNT, int R, int MAX_C>
__device__ __forceinline__ void mxfp4_w2_sall_t_impl(
    const uint4* __restrict__ iu4, const GpuExpertGroup& grp,
    uint4 s_in_t[MAX_C][4][128], int tid, int wid, int lane, int row0, int latent_dim,
    const int32_t* __restrict__ group_tok_ids, const float* __restrict__ group_weights,
    float* __restrict__ latent_accum) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    constexpr int inter_dim = 4096;
    constexpr int nb = 128;
    constexpr int n_u = 512;
    #pragma unroll
    for (int i = tid; i < 512; i += 256) {
        const int b = i >> 2, u = i & 3;
        #pragma unroll
        for (int m = 0; m < CNT; ++m)
            s_in_t[m][u][b] = __ldg(iu4 + (int64_t)(grp.tok_offset + m) * n_u + i);
    }
    __syncthreads();
    if (row0 >= latent_dim) return;
    const uint4* wp[R];
    const uint8_t* sp[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int sr = (row0 + r < latent_dim) ? (row0 + r) : 0;
        wp[r] = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)sr * (inter_dim >> 1));
        sp[r] = grp.w2_scale + (int64_t)sr * nb;
    }
    float acc[R][CNT];
    #pragma unroll
    for (int r = 0; r < R; ++r) for (int m = 0; m < CNT; ++m) acc[r][m] = 0.0f;
    #pragma unroll
    for (int b0 = 0; b0 < 128; b0 += 32) {
        const int blk = b0 + lane;
        uint4 wv[R];
        float sc[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4* wpp = wp[r] + blk;
            wv[r] = __ldg(wpp);
            uint32_t sbyte;
            const uint8_t* spp = sp[r] + blk;
            sbyte = (uint32_t)__ldg(spp);
            sc[r] = 0.5f * d_e8m0_to_f32((uint8_t)sbyte);
        }
        __half2 bacc[R][CNT];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint4 xv[CNT];
            #pragma unroll
            for (int m = 0; m < CNT; ++m) xv[m] = s_in_t[m][u][blk];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                __half2 wh[4];
                d_e2m1_8_to_h2((&wv[r].x)[u], wh);
                #pragma unroll
                for (int m = 0; m < CNT; ++m) {
                    const __half2* xh = reinterpret_cast<const __half2*>(&xv[m]);
                    if (u == 0) bacc[r][m] = __hmul2(wh[0], xh[0]);
                    else        bacc[r][m] = __hfma2(wh[0], xh[0], bacc[r][m]);
                    bacc[r][m] = __hfma2(wh[1], xh[1], bacc[r][m]);
                    bacc[r][m] = __hfma2(wh[2], xh[2], bacc[r][m]);
                    bacc[r][m] = __hfma2(wh[3], xh[3], bacc[r][m]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) for (int m = 0; m < CNT; ++m) {
            float2 f = __half22float2(bacc[r][m]);
            acc[r][m] = fmaf(f.x + f.y, sc[r], acc[r][m]);
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row < latent_dim) for (int m = 0; m < CNT; ++m) {
            float s = warp_reduce_sum(acc[r][m]);
            if (lane == 0)
                atomicAdd(&latent_accum[(int64_t)group_tok_ids[grp.tok_offset + m] * latent_dim + row],
                          s * group_weights[grp.tok_offset + m]);
        }
    }
#endif
}

template <int MAX_C, int R>
__global__ void __launch_bounds__(256, (MAX_C == 1) ? 6 : ((MAX_C == 2) ? 4 : 2)) k_mxfp4_w2_accum_h2_sall_t(
    const __half* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const GpuExpertGroup grp = groups[blockIdx.y];
    if (grp.count <= 0) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int row0 = (blockIdx.x * 8 + wid) * R;
    const uint4* iu4 = reinterpret_cast<const uint4*>(inter_in);
    __shared__ uint4 s_in_t[MAX_C][4][128];
    if constexpr (MAX_C == 1) {
        mxfp4_w2_sall_t_impl<1, R, MAX_C>(iu4, grp, s_in_t, tid, wid, lane, row0, latent_dim, group_tok_ids, group_weights, latent_accum);
    } else if constexpr (MAX_C == 2) {
        if (grp.count == 1) mxfp4_w2_sall_t_impl<1, R, MAX_C>(iu4, grp, s_in_t, tid, wid, lane, row0, latent_dim, group_tok_ids, group_weights, latent_accum);
        else                mxfp4_w2_sall_t_impl<2, R, MAX_C>(iu4, grp, s_in_t, tid, wid, lane, row0, latent_dim, group_tok_ids, group_weights, latent_accum);
    } else if constexpr (MAX_C == 3) {
        if (grp.count == 1)      mxfp4_w2_sall_t_impl<1, R, MAX_C>(iu4, grp, s_in_t, tid, wid, lane, row0, latent_dim, group_tok_ids, group_weights, latent_accum);
        else if (grp.count == 2) mxfp4_w2_sall_t_impl<2, R, MAX_C>(iu4, grp, s_in_t, tid, wid, lane, row0, latent_dim, group_tok_ids, group_weights, latent_accum);
        else                     mxfp4_w2_sall_t_impl<3, R, MAX_C>(iu4, grp, s_in_t, tid, wid, lane, row0, latent_dim, group_tok_ids, group_weights, latent_accum);
    } else {
        if (grp.count == 1)      mxfp4_w2_sall_t_impl<1, R, MAX_C>(iu4, grp, s_in_t, tid, wid, lane, row0, latent_dim, group_tok_ids, group_weights, latent_accum);
        else if (grp.count == 2) mxfp4_w2_sall_t_impl<2, R, MAX_C>(iu4, grp, s_in_t, tid, wid, lane, row0, latent_dim, group_tok_ids, group_weights, latent_accum);
        else if (grp.count == 3) mxfp4_w2_sall_t_impl<3, R, MAX_C>(iu4, grp, s_in_t, tid, wid, lane, row0, latent_dim, group_tok_ids, group_weights, latent_accum);
        else                     mxfp4_w2_sall_t_impl<4, R, MAX_C>(iu4, grp, s_in_t, tid, wid, lane, row0, latent_dim, group_tok_ids, group_weights, latent_accum);
    }
#endif
}

__global__ void __launch_bounds__(128) k_mxfp4_w2_accum_h2_r4_small4(
    const __half* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + wid) * 4;
    const uint4* iu4 = reinterpret_cast<const uint4*>(inter_in);
    __shared__ uint4 s_in[4][128]; // 8 KB total (vs 20,480 B!)
    switch (grp.count) {
        case 1: mxfp4_w2_chunk_r_impl<1, 4>(iu4, grp, s_in, lane, row0, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
        case 2: mxfp4_w2_chunk_r_impl<2, 4>(iu4, grp, s_in, lane, row0, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
        case 3: mxfp4_w2_chunk_r_impl<3, 4>(iu4, grp, s_in, lane, row0, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
        default: mxfp4_w2_chunk_r_impl<4, 4>(iu4, grp, s_in, lane, row0, latent_dim, inter_dim, group_tok_ids, group_weights, latent_accum); return;
    }
#endif
}

void nc_mxfp4_w1_act_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    __nv_bfloat16* inter_out,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream, int max_grp_cnt) {
    if (n_groups <= 0 || inter_dim <= 0) return;
    dim3 g1((inter_dim + 15) / 16, n_groups);
    if (max_grp_cnt <= 4) {
        k_mxfp4_w1_act_grouped_small4<<<g1, 128, 0, stream>>>(
            latent_in, d_groups, d_group_tok_ids, inter_out,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
    } else {
        k_mxfp4_w1_act_grouped<<<g1, 128, 0, stream>>>(
            latent_in, d_groups, d_group_tok_ids, inter_out,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
    }
}


// ============================================================================
// Round 4 Part A: Bit-Exact GPU Column-Major ReLU^2 Sparse-W2 (MXFP4)
// Exact same column-major layout as host w2_col_arena:
//   w2_col_p: [I, L/2] (4096 x 384 B = 1,572,864 B)
//   w2_col_s: [I/32, L] (128 x 768 B = 98,304 B)
// 1 exact 128B coalesced L2 cache line per active col (L_TILE=256 rows, 32 lanes x LDG.E.32)!
// ============================================================================
__global__ void __launch_bounds__(32) k_mxfp4_build_nz_mask_groups(
    const __half* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    int inter_dim,
    uint32_t* __restrict__ nz_mask) {
    const int g = blockIdx.y;
    const int sb = blockIdx.x;
    const int k = (sb << 5) + threadIdx.x;
    const GpuExpertGroup grp = groups[g];
    const int nb_I = inter_dim >> 5;
    bool nz = false;
    if (k < inter_dim) {
        for (int m = 0; m < grp.count; ++m) {
            const __half yh = __ldg(inter_in + (int64_t)(grp.tok_offset + m) * inter_dim + k);
            if (__half_as_ushort(yh) != 0u) { nz = true; break; }
        }
    }
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, nz);
    if (threadIdx.x == 0 && sb < nb_I) {
        nz_mask[(int64_t)g * nb_I + sb] = mask;
    }
}

__global__ void __launch_bounds__(32) k_mxfp4_build_nz_mask_batches(
    const __half* __restrict__ inter_in,
    const GpuExpertGemmBatch* __restrict__ batches,
    const int32_t* __restrict__ inter_offs,
    int inter_dim,
    uint32_t* __restrict__ nz_mask) {
    const int g = blockIdx.y;
    const int sb = blockIdx.x;
    const int k = (sb << 5) + threadIdx.x;
    const GpuExpertGemmBatch b = batches[g];
    const int32_t ioff = inter_offs[g];
    const int nb_I = inter_dim >> 5;
    bool nz = false;
    if (k < inter_dim) {
        for (int m = 0; m < b.count; ++m) {
            const __half yh = __ldg(inter_in + (int64_t)(ioff + m) * inter_dim + k);
            if (__half_as_ushort(yh) != 0u) { nz = true; break; }
        }
    }
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, nz);
    if (threadIdx.x == 0 && sb < nb_I) {
        nz_mask[(int64_t)g * nb_I + sb] = mask;
    }
}

template <int CNT, int WPB = 4, bool FILTER_MASK = false, bool PARTIAL_C = false>
__device__ __forceinline__ void mxfp4_w2_col_sparse_impl(
    const __half* __restrict__ inter_in,
    const GpuExpertGroup& grp,
    const uint32_t* __restrict__ nz_row,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    float s_red[WPB][256],
    int latent_dim, int inter_dim,
    int r_base, int wid, int lane, int b_start, int b_end) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int half_L_u32 = latent_dim >> 3;
    const int r_u32_base = r_base >> 3;
    const uint32_t* w2p_u32 = reinterpret_cast<const uint32_t*>(grp.w2_packed) + r_u32_base + lane;
    const uint8_t* w2s = grp.w2_scale;

    float acc[8][CNT];
    bool any_sb = false;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        #pragma unroll
        for (int m = 0; m < CNT; ++m) acc[j][m] = 0.0f;

    for (int b = b_start + wid; b < b_end; b += WPB) {
        uint32_t mask = __ldg(nz_row + b);
        if (mask == 0u) continue;
        // Issue scale load (256B coalesced) + activation preload (64B coalesced) IN PARALLEL!
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(w2s + (int64_t)b * latent_dim + r_base) + lane);
        uint16_t my_x[CNT];
        #pragma unroll
        for (int m = 0; m < CNT; ++m) {
            if constexpr (PARTIAL_C) {
                my_x[m] = (m < grp.count) ? __half_as_ushort(__ldg(inter_in + (int64_t)(grp.tok_offset + m) * inter_dim + (b << 5) + lane)) : (uint16_t)0u;
            } else {
                my_x[m] = __half_as_ushort(__ldg(inter_in + (int64_t)(grp.tok_offset + m) * inter_dim + (b << 5) + lane));
            }
        }
        if constexpr (FILTER_MASK) {
            uint32_t sub_mask = 0u;
            #pragma unroll
            for (int m = 0; m < CNT; ++m) sub_mask |= __ballot_sync(0xFFFFFFFFu, my_x[m] != 0u);
            if (sub_mask == 0u) continue;
            mask = sub_mask;
        }
        any_sb = true;

        __half2 bacc[4][CNT];
        #pragma unroll
        for (int m = 0; m < CNT; ++m)
            #pragma unroll
            for (int j = 0; j < 4; ++j) bacc[j][m] = __float2half2_rn(0.0f);

        // ILP=4 active-column pipelining: issue 4 coalesced 128B LDG.E.32 back-to-back!
        const int base_k = (b << 5);
        while (mask != 0u) {
            int n_batch = 0;
            int dk[4];
            uint32_t pw[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (mask != 0u) {
                    dk[i] = __ffs(mask) - 1;
                    mask &= (mask - 1u);
                    const uint32_t* p_addr = w2p_u32 + (int64_t)(base_k + dk[i]) * half_L_u32;
                    pw[i] = __ldg(p_addr);
                    n_batch = i + 1;
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < n_batch) {
                    __half2 wh[4];
                    d_e2m1_8_to_h2(pw[i], wh);
                    #pragma unroll
                    for (int m = 0; m < CNT; ++m) {
                        const uint32_t xb = __shfl_sync(0xFFFFFFFFu, (uint32_t)my_x[m], dk[i]);
                        if (xb != 0u) {
                            const uint32_t xp = xb | (xb << 16);
                            const __half2 xh = *reinterpret_cast<const __half2*>(&xp);
                            bacc[0][m] = __hfma2(wh[0], xh, bacc[0][m]);
                            bacc[1][m] = __hfma2(wh[1], xh, bacc[1][m]);
                            bacc[2][m] = __hfma2(wh[2], xh, bacc[2][m]);
                            bacc[3][m] = __hfma2(wh[3], xh, bacc[3][m]);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t sw = (j < 2) ? sv.x : sv.y;
            const int sh0 = (j & 1) * 16;
            const float sc0 = 0.5f * d_e8m0_to_f32((uint8_t)(sw >> sh0));
            const float sc1 = 0.5f * d_e8m0_to_f32((uint8_t)(sw >> (sh0 + 8)));
            #pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const float2 f = __half22float2(bacc[j][m]);
                acc[2 * j][m]     = fmaf(f.x, sc0, acc[2 * j][m]);
                acc[2 * j + 1][m] = fmaf(f.y, sc1, acc[2 * j + 1][m]);
            }
        }
    }

    if (!__syncthreads_or(any_sb)) return;
    const int tid = (wid << 5) + lane;
    #pragma unroll
    for (int m = 0; m < CNT; ++m) {
        if constexpr (PARTIAL_C) { if (m >= grp.count) break; }
        const int tok_id = group_tok_ids[grp.tok_offset + m];
        const float wt = group_weights[grp.tok_offset + m];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_red[wid][(lane << 3) + j] = acc[j][m];
        }
        __syncthreads();
        for (int r = tid; r < 256; r += WPB * 32) {
            float sum = s_red[0][r];
            #pragma unroll
            for (int w = 1; w < WPB; ++w) sum += s_red[w][r];
            if (sum != 0.0f && (r_base + r) < latent_dim) {
                atomicAdd(&latent_accum[(int64_t)tok_id * latent_dim + r_base + r], sum * wt);
            }
        }
        if (m + 1 < CNT) __syncthreads();
    }
#endif
}

template <int MAX_C, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, (MAX_C >= 3 ? 6 : 0)) k_mxfp4_w2_col_sparse_h2(
    const __half* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const uint32_t* __restrict__ nz_mask,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int r_base = blockIdx.x << 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int nb_I = inter_dim >> 5;
    const int b_chunk = (nb_I + (int)gridDim.z - 1) / (int)gridDim.z;
    const int b_start = (int)blockIdx.z * b_chunk;
    const int b_end = min(nb_I, b_start + b_chunk);
    const uint32_t* nz_row = nz_mask + (int64_t)blockIdx.y * nb_I;
    __shared__ float s_red[WPB][256];
    if constexpr (MAX_C == 1) {
        mxfp4_w2_col_sparse_impl<1, WPB>(inter_in, grp, nz_row, group_tok_ids, group_weights, latent_accum, s_red, latent_dim, inter_dim, r_base, wid, lane, b_start, b_end);
    } else if constexpr (MAX_C == 2) {
        if (grp.count == 1) mxfp4_w2_col_sparse_impl<1, WPB>(inter_in, grp, nz_row, group_tok_ids, group_weights, latent_accum, s_red, latent_dim, inter_dim, r_base, wid, lane, b_start, b_end);
        else                mxfp4_w2_col_sparse_impl<2, WPB>(inter_in, grp, nz_row, group_tok_ids, group_weights, latent_accum, s_red, latent_dim, inter_dim, r_base, wid, lane, b_start, b_end);
    } else if constexpr (MAX_C == 3) {
        if (grp.count == 1)      mxfp4_w2_col_sparse_impl<1, WPB>(inter_in, grp, nz_row, group_tok_ids, group_weights, latent_accum, s_red, latent_dim, inter_dim, r_base, wid, lane, b_start, b_end);
        else if (grp.count == 2) mxfp4_w2_col_sparse_impl<2, WPB>(inter_in, grp, nz_row, group_tok_ids, group_weights, latent_accum, s_red, latent_dim, inter_dim, r_base, wid, lane, b_start, b_end);
        else                     mxfp4_w2_col_sparse_impl<3, WPB>(inter_in, grp, nz_row, group_tok_ids, group_weights, latent_accum, s_red, latent_dim, inter_dim, r_base, wid, lane, b_start, b_end);
    } else {
        for (int m0 = 0; m0 < grp.count; m0 += 3) {
            const int mc = min(3, grp.count - m0);
            GpuExpertGroup sg = grp;
            sg.tok_offset = grp.tok_offset + m0;
            sg.count = mc;
            mxfp4_w2_col_sparse_impl<3, WPB, true, true>(inter_in, sg, nz_row, group_tok_ids, group_weights, latent_accum, s_red, latent_dim, inter_dim, r_base, wid, lane, b_start, b_end);
            if (m0 + 3 < grp.count) __syncthreads();
        }
    }
#endif
}

// 1-pass L_TILE=128 (32 lanes x uint16 = 64 B/col = exact 2x 32B L2 sectors) for CNT=4..6:
// Eliminates the 2-pass RT256 cliff (CNT=4: 63r, CNT=5: 71r, CNT=6: 78r, 2KB SMEM, 6 CTAs/SM, 0 spills!)
template <int CNT, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 6) k_mxfp4_w2_col_sparse_rt128(
    const __half* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const uint32_t* __restrict__ nz_mask,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int r_base = blockIdx.x << 7;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int nb_I = inter_dim >> 5;
    const int b_chunk = (nb_I + (int)gridDim.z - 1) / (int)gridDim.z;
    const int b_start = (int)blockIdx.z * b_chunk;
    const int b_end = min(nb_I, b_start + b_chunk);
    const uint32_t* nz_row = nz_mask + (int64_t)blockIdx.y * nb_I;
    const int half_L_u16 = latent_dim >> 2;
    const uint16_t* w2p_u16 = reinterpret_cast<const uint16_t*>(grp.w2_packed) + (r_base >> 2) + lane;
    const uint8_t* w2s = grp.w2_scale;

    float acc[4][CNT];
    bool any_sb = false;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int m = 0; m < CNT; ++m) acc[j][m] = 0.0f;

    for (int b = b_start + wid; b < b_end; b += WPB) {
        uint32_t mask = __ldg(nz_row + b);
        if (mask == 0u) continue;
        any_sb = true;
        const uint32_t sv = __ldg(reinterpret_cast<const uint32_t*>(w2s + (int64_t)b * latent_dim + r_base) + lane);
        uint16_t my_x[CNT];
        #pragma unroll
        for (int m = 0; m < CNT; ++m) {
            my_x[m] = (m < grp.count)
                ? __half_as_ushort(__ldg(inter_in + (int64_t)(grp.tok_offset + m) * inter_dim + (b << 5) + lane))
                : (uint16_t)0u;
        }
        __half2 bacc[2][CNT];
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int m = 0; m < CNT; ++m) bacc[j][m] = __float2half2_rn(0.0f);

        const int base_k = b << 5;
        while (mask != 0u) {
            int n_batch = 0, dk[4];
            uint32_t pw[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (mask != 0u) {
                    dk[i] = __ffs(mask) - 1;
                    mask &= (mask - 1u);
                    const uint16_t* p_addr = w2p_u16 + (int64_t)(base_k + dk[i]) * half_L_u16;
                    pw[i] = __ldg(p_addr);
                    n_batch = i + 1;
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < n_batch) {
                    __half2 wh_tmp[4];
                    d_e2m1_8_to_h2(pw[i], wh_tmp);
                    #pragma unroll
                    for (int m = 0; m < CNT; ++m) {
                        const uint32_t xb = __shfl_sync(0xFFFFFFFFu, (uint32_t)my_x[m], dk[i]);
                        if (xb != 0u) {
                            const uint32_t xp = xb | (xb << 16);
                            const __half2 xh = *reinterpret_cast<const __half2*>(&xp);
                            bacc[0][m] = __hfma2(wh_tmp[0], xh, bacc[0][m]);
                            bacc[1][m] = __hfma2(wh_tmp[1], xh, bacc[1][m]);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int sh0 = j * 16;
            const float sc0 = 0.5f * d_e8m0_to_f32((uint8_t)(sv >> sh0));
            const float sc1 = 0.5f * d_e8m0_to_f32((uint8_t)(sv >> (sh0 + 8)));
            #pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const float2 f = __half22float2(bacc[j][m]);
                acc[2 * j][m]     = fmaf(f.x, sc0, acc[2 * j][m]);
                acc[2 * j + 1][m] = fmaf(f.y, sc1, acc[2 * j + 1][m]);
            }
        }
    }
    if (!__syncthreads_or(any_sb)) return;
    __shared__ float s_red[WPB][128];
    for (int m = 0; m < CNT; ++m) {
        if (m >= grp.count) break;
        const int tok_id = group_tok_ids[grp.tok_offset + m];
        const float wt = group_weights[grp.tok_offset + m];
        #pragma unroll
        for (int j = 0; j < 4; ++j) s_red[wid][(lane << 2) + j] = acc[j][m];
        __syncthreads();
        for (int r = tid; r < 128; r += WPB * 32) {
            float sum = s_red[0][r];
            #pragma unroll
            for (int w = 1; w < WPB; ++w) sum += s_red[w][r];
            if (sum != 0.0f && (r_base + r) < latent_dim) {
                atomicAdd(&latent_accum[(int64_t)tok_id * latent_dim + r_base + r], sum * wt);
            }
        }
        if (m + 1 < grp.count) __syncthreads();
    }
#endif
}

template <int WPB = 4>
__global__ void __launch_bounds__(WPB * 32) k_mxfp4_pf_w2_col_sparse_batched(
    const __half* __restrict__ inter_in,
    const GpuExpertGemmBatch* __restrict__ batches,
    const uint32_t* __restrict__ nz_mask,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ wts,
    const int32_t* __restrict__ inter_offs,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int g = blockIdx.y;
    const GpuExpertGemmBatch b = batches[g];
    const int M = b.count;
    const int32_t ioff = inter_offs[g];
    const int r_base = blockIdx.x << 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int nb_I = inter_dim >> 5;
    const int half_L_u32 = latent_dim >> 3;
    const int r_u32_base = r_base >> 3;
    const uint32_t* w2p_u32 = reinterpret_cast<const uint32_t*>(b.w2_packed) + r_u32_base + lane;
    const uint8_t* w2s = b.w2_scale;
    const uint32_t* nz_row = nz_mask + (int64_t)g * nb_I;

    __shared__ float s_red[WPB][256];
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = min(4, M - m0);
        float acc[8][4];
        bool any_sb = false;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            #pragma unroll
            for (int m = 0; m < 4; ++m) acc[j][m] = 0.0f;
        const int b_chunk = (nb_I + (int)gridDim.z - 1) / (int)gridDim.z;
        const int b_start = (int)blockIdx.z * b_chunk;
        const int b_end = min(nb_I, b_start + b_chunk);
        for (int sb = b_start + wid; sb < b_end; sb += WPB) {
            uint32_t mask = __ldg(nz_row + sb);
            if (mask == 0u) continue;
            const uint2 sv = __ldg(reinterpret_cast<const uint2*>(w2s + (int64_t)sb * latent_dim + r_base) + lane);
            uint16_t my_x[4] = {0, 0, 0, 0};
            uint32_t sub_mask = 0u;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < mc) {
                    my_x[m] = __half_as_ushort(__ldg(inter_in + (int64_t)(ioff + m0 + m) * inter_dim + (sb << 5) + lane));
                    sub_mask |= __ballot_sync(0xFFFFFFFFu, my_x[m] != 0u);
                }
            }
            if (sub_mask == 0u) continue;
            any_sb = true;
            __half2 bacc[4][4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int m = 0; m < 4; ++m) bacc[j][m] = __float2half2_rn(0.0f);
            const int base_k = (sb << 5);
            while (sub_mask != 0u) {
                int n_batch = 0;
                int dk[4];
                uint32_t pw[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (sub_mask != 0u) {
                        dk[i] = __ffs(sub_mask) - 1;
                        sub_mask &= (sub_mask - 1u);
                        const uint32_t* p_addr = w2p_u32 + (int64_t)(base_k + dk[i]) * half_L_u32;
                        pw[i] = __ldg(p_addr);
                        n_batch = i + 1;
                    }
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i < n_batch) {
                        __half2 wh[4];
                        d_e2m1_8_to_h2(pw[i], wh);
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            if (m < mc) {
                                const uint32_t xb = __shfl_sync(0xFFFFFFFFu, (uint32_t)my_x[m], dk[i]);
                                if (xb != 0u) {
                                    const uint32_t xp = xb | (xb << 16);
                                    const __half2 xh = *reinterpret_cast<const __half2*>(&xp);
                                    bacc[0][m] = __hfma2(wh[0], xh, bacc[0][m]);
                                    bacc[1][m] = __hfma2(wh[1], xh, bacc[1][m]);
                                    bacc[2][m] = __hfma2(wh[2], xh, bacc[2][m]);
                                    bacc[3][m] = __hfma2(wh[3], xh, bacc[3][m]);
                                }
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t sw = (j < 2) ? sv.x : sv.y;
                const int sh0 = (j & 1) * 16;
                const float sc0 = 0.5f * d_e8m0_to_f32((uint8_t)(sw >> sh0));
                const float sc1 = 0.5f * d_e8m0_to_f32((uint8_t)(sw >> (sh0 + 8)));
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < mc) {
                        const float2 f = __half22float2(bacc[j][m]);
                        acc[2 * j][m]     = fmaf(f.x, sc0, acc[2 * j][m]);
                        acc[2 * j + 1][m] = fmaf(f.y, sc1, acc[2 * j + 1][m]);
                    }
                }
            }
        }
        if (!__syncthreads_or(any_sb)) continue;
        for (int m = 0; m < mc; ++m) {
            const int tok_id = __ldg(tok_ids + b.tok_offset + m0 + m);
            const float wt = __ldg(wts + b.tok_offset + m0 + m);
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_red[wid][(lane << 3) + j] = acc[j][m];
            __syncthreads();
            for (int r = tid; r < 256; r += WPB * 32) {
                float sum = s_red[0][r];
                #pragma unroll
                for (int w = 1; w < WPB; ++w) sum += s_red[w][r];
                if (sum != 0.0f && (r_base + r) < latent_dim) {
                    atomicAdd(&latent_accum[(int64_t)tok_id * latent_dim + r_base + r], sum * wt);
                }
            }
            if (m + 1 < mc || m0 + 4 < M) __syncthreads();
        }
    }
#endif
}

// 32k_reuse column-major MXFP4 W2 dequant (0 64b div, 32x fewer scale loads, 16.0 us vs 18.2 us!)
// Grid: (I/32, L/256), block: 256 (8 warps x 32 lanes = 256 rows -> 1 exact 128B line per col!)
// Each CTA loads its 256 E8M0 scale bytes ONCE into registers and reuses them across all 32 cols dk=0..31.
__global__ void __launch_bounds__(256) k_mxfp4_dequant_col_f16(
    const uint8_t* __restrict__ w2_col_p,
    const uint8_t* __restrict__ w2_col_s,
    __half* __restrict__ dst_f16,
    int L, int I) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int sb = blockIdx.x;
    const int r_base = blockIdx.y << 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int L8 = L >> 3;
    const int r8 = (r_base >> 3) + lane;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(w2_col_s + (int64_t)sb * L) + r8);
    const uint32_t s01 = (uint32_t)__half_as_ushort(__float2half_rn(0.5f * d_e8m0_to_f32((uint8_t)(sv.x)))) |
                         ((uint32_t)__half_as_ushort(__float2half_rn(0.5f * d_e8m0_to_f32((uint8_t)(sv.x >> 8)))) << 16);
    const uint32_t s23 = (uint32_t)__half_as_ushort(__float2half_rn(0.5f * d_e8m0_to_f32((uint8_t)(sv.x >> 16)))) |
                         ((uint32_t)__half_as_ushort(__float2half_rn(0.5f * d_e8m0_to_f32((uint8_t)(sv.x >> 24)))) << 16);
    const uint32_t s45 = (uint32_t)__half_as_ushort(__float2half_rn(0.5f * d_e8m0_to_f32((uint8_t)(sv.y)))) |
                         ((uint32_t)__half_as_ushort(__float2half_rn(0.5f * d_e8m0_to_f32((uint8_t)(sv.y >> 8)))) << 16);
    const uint32_t s67 = (uint32_t)__half_as_ushort(__float2half_rn(0.5f * d_e8m0_to_f32((uint8_t)(sv.y >> 16)))) |
                         ((uint32_t)__half_as_ushort(__float2half_rn(0.5f * d_e8m0_to_f32((uint8_t)(sv.y >> 24)))) << 16);
    const __half2 sc0 = *reinterpret_cast<const __half2*>(&s01);
    const __half2 sc1 = *reinterpret_cast<const __half2*>(&s23);
    const __half2 sc2 = *reinterpret_cast<const __half2*>(&s45);
    const __half2 sc3 = *reinterpret_cast<const __half2*>(&s67);
    const uint32_t* p_base = reinterpret_cast<const uint32_t*>(w2_col_p) + r8;
    uint4* dst_base = reinterpret_cast<uint4*>(dst_f16) + r8;
    const int k0 = sb << 5;
    #pragma unroll
    for (int dk = wid; dk < 32; dk += 8) {
        const int64_t off = (int64_t)(k0 + dk) * L8;
        const uint32_t p = __ldg(p_base + off);
        __half2 wh[4];
        d_e2m1_8_to_h2(p, wh);
        __half2 o0 = __hmul2(wh[0], sc0), o1 = __hmul2(wh[1], sc1);
        __half2 o2 = __hmul2(wh[2], sc2), o3 = __hmul2(wh[3], sc3);
        uint4 o;
        memcpy(&o.x, &o0, 4); memcpy(&o.y, &o1, 4);
        memcpy(&o.z, &o2, 4); memcpy(&o.w, &o3, 4);
        uint4* dst_u4 = dst_base + off;
        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(dst_u4), "r"(o.x), "r"(o.y), "r"(o.z), "r"(o.w));
    }
#endif
}

__global__ void __launch_bounds__(256) k_mxfp4_dequant_col_f16_batched(
    const GpuExpertGemmBatch* __restrict__ batches,
    __half* __restrict__ dst_all,
    int L, int I) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int g = blockIdx.z;
    const GpuExpertGemmBatch b = batches[g];
    const int sb = blockIdx.x;
    const int r_base = blockIdx.y << 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int L8 = L >> 3;
    const int r8 = (r_base >> 3) + lane;
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(b.w2_scale + (int64_t)sb * L) + r8);
    const uint32_t s01 = (uint32_t)__half_as_ushort(__float2half_rn(0.5f * d_e8m0_to_f32((uint8_t)(sv.x)))) |
                         ((uint32_t)__half_as_ushort(__float2half_rn(0.5f * d_e8m0_to_f32((uint8_t)(sv.x >> 8)))) << 16);
    const uint32_t s23 = (uint32_t)__half_as_ushort(__float2half_rn(0.5f * d_e8m0_to_f32((uint8_t)(sv.x >> 16)))) |
                         ((uint32_t)__half_as_ushort(__float2half_rn(0.5f * d_e8m0_to_f32((uint8_t)(sv.x >> 24)))) << 16);
    const uint32_t s45 = (uint32_t)__half_as_ushort(__float2half_rn(0.5f * d_e8m0_to_f32((uint8_t)(sv.y)))) |
                         ((uint32_t)__half_as_ushort(__float2half_rn(0.5f * d_e8m0_to_f32((uint8_t)(sv.y >> 8)))) << 16);
    const uint32_t s67 = (uint32_t)__half_as_ushort(__float2half_rn(0.5f * d_e8m0_to_f32((uint8_t)(sv.y >> 16)))) |
                         ((uint32_t)__half_as_ushort(__float2half_rn(0.5f * d_e8m0_to_f32((uint8_t)(sv.y >> 24)))) << 16);
    const __half2 sc0 = *reinterpret_cast<const __half2*>(&s01);
    const __half2 sc1 = *reinterpret_cast<const __half2*>(&s23);
    const __half2 sc2 = *reinterpret_cast<const __half2*>(&s45);
    const __half2 sc3 = *reinterpret_cast<const __half2*>(&s67);
    const uint32_t* p_base = reinterpret_cast<const uint32_t*>(b.w2_packed) + r8;
    __half* dst_f16 = dst_all + (int64_t)g * (int64_t)L * I;
    uint4* dst_base = reinterpret_cast<uint4*>(dst_f16) + r8;
    const int k0 = sb << 5;
    #pragma unroll
    for (int dk = wid; dk < 32; dk += 8) {
        const int64_t off = (int64_t)(k0 + dk) * L8;
        const uint32_t p = __ldg(p_base + off);
        __half2 wh[4];
        d_e2m1_8_to_h2(p, wh);
        __half2 o0 = __hmul2(wh[0], sc0), o1 = __hmul2(wh[1], sc1);
        __half2 o2 = __hmul2(wh[2], sc2), o3 = __hmul2(wh[3], sc3);
        uint4 o;
        memcpy(&o.x, &o0, 4); memcpy(&o.y, &o1, 4);
        memcpy(&o.z, &o2, 4); memcpy(&o.w, &o3, 4);
        uint4* dst_u4 = dst_base + off;
        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(dst_u4), "r"(o.x), "r"(o.y), "r"(o.z), "r"(o.w));
    }
#endif
}

static inline void nc_sm60_prefill_gemm_col_opn(cublasHandle_t handle, int N, int sub, int K,
                                                const __half* w_f16, const __half* x_f16, __half* y_f16) {
    static const int pf_w2_fp32_mode = [] {
        const char* v = std::getenv("STRATA_NC_PF_W2_FP32");
        return v ? std::atoi(v) : 1;
    }();
    const bool use_32f = (pf_w2_fp32_mode == 2) || (pf_w2_fp32_mode == 1 && sub <= 128);
    if (use_32f) {
        const float af1 = 1.0f, bf0 = 0.0f;
        cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT;
        if (sub <= 32) algo = CUBLAS_GEMM_ALGO9;
        else if (sub <= 64) algo = CUBLAS_GEMM_ALGO15;
        else if (sub <= 128) algo = CUBLAS_GEMM_ALGO17;
        if (algo != CUBLAS_GEMM_DEFAULT) {
            if (cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, sub, K, &af1,
                             w_f16, CUDA_R_16F, N, x_f16, CUDA_R_16F, K, &bf0,
                             y_f16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, algo) == CUBLAS_STATUS_SUCCESS) {
                return;
            }
        }
        cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, sub, K, &af1,
                     w_f16, CUDA_R_16F, N, x_f16, CUDA_R_16F, K, &bf0,
                     y_f16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    } else {
        const __half ha1 = __float2half(1.0f), hb0 = __float2half(0.0f);
        cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, sub, K, &ha1,
                    w_f16, N, x_f16, K, &hb0, y_f16, N);
    }
}


// ============================================================================
// Round 4 Part C: Split-Slab W1-Only VRAM Tiering GPU Compaction Kernel
// Exact same S4 LUT256 W1 math as k_mxfp4_w1_act_grouped_soa_s4_lut<1,1> (KL=0.0000!).
// Uses fast GPU L2 atomicAdd(&d_counts[j], popc) + posted PCIe writes straight into
// cudaHostAllocMapped SoA (rows[], hs[]) with h = clamped_relu2(y[row]) * router_wt.
// ZERO PCIe atomics!
// ============================================================================
__global__ void __launch_bounds__(128) k_mxfp4_w1_only_compact_soa(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuW1OnlyJob* __restrict__ jobs,
    int32_t* __restrict__ d_counts,
    int inter_dim, float clamp_scale, float inv_clamp, int max_nz) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    constexpr int latent_dim = 768, nb = 24, L8 = 96;
    const int j_idx = blockIdx.y;
    const GpuW1OnlyJob job = jobs[j_idx];
    const int sub_wid = threadIdx.x >> 2, sub_lane = threadIdx.x & 3;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 32 + sub_wid;

    __shared__ uint32_t s_soa[4][4][24];
    __shared__ uint32_t s_lut[256];
    d_init_e2m1_lut256(s_lut);
    for (int i = threadIdx.x; i < L8; i += 128) {
        const int blk = i >> 2, u = i & 3;
        const uint4 bv = __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)job.tok_id * latent_dim) + i);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&bv);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 f = __bfloat1622float2(b[q]);
            const __half2 hh = __floats2half2_rn(f.x, f.y);
            s_soa[u][q][blk] = *reinterpret_cast<const uint32_t*>(&hh);
        }
    }
    __syncthreads();

    float acc = 0.0f;
    if (row < inter_dim) {
        const uint4* wp = reinterpret_cast<const uint4*>(job.w1_packed + (int64_t)row * 384);
        const uint8_t* sp = job.w1_scale + (int64_t)row * nb;
        for (int blk = sub_lane; blk < nb; blk += 4) {
            uint4 wv; uint32_t sv;
            const uint4* p = wp + blk;
            wv = __ldg(p);
            const uint8_t* q = sp + blk;
            sv = (uint32_t)__ldg(q);
            const float sc = 0.5f * d_e8m0_to_f32((uint8_t)sv);
            __half2 bacc = __float2half2_rn(0.0f);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                __half2 xh[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t v = s_soa[u][k][blk];
                    xh[k] = *reinterpret_cast<const __half2*>(&v);
                }
                __half2 wh[4];
                d_e2m1_8_to_h2_lut256((&wv.x)[u], s_lut, wh);
                bacc = __hfma2(wh[0], xh[0], bacc);
                bacc = __hfma2(wh[1], xh[1], bacc);
                bacc = __hfma2(wh[2], xh[2], bacc);
                bacc = __hfma2(wh[3], xh[3], bacc);
            }
            const float2 f = __half22float2(bacc);
            acc = fmaf(f.x + f.y, sc, acc);
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);

    float y = 0.0f;
    bool is_nz = false;
    if (sub_lane == 0 && row < inter_dim) {
        y = d_clamped_relu2(acc, clamp_scale, inv_clamp);
        is_nz = (y != 0.0f);
    }
    const uint32_t m = __ballot_sync(0xFFFFFFFFu, is_nz);
    if (m != 0u) {
        const int n_nz = __popc(m);
        int base = 0;
        if (lane == 0) base = atomicAdd(&d_counts[j_idx], n_nz);
        base = __shfl_sync(0xFFFFFFFFu, base, 0);
        if (is_nz) {
            const int pos = base + __popc(m & ((1u << lane) - 1u));
            if (pos < max_nz) {
                job.nz_rows_map[pos] = (uint16_t)row;
                job.nz_hs_map[pos]   = y * job.router_wt;
            }
        }
    }
#endif
}

void nc_mxfp4_w1_only_compact_soa(
    const __nv_bfloat16* latent_in,
    const GpuW1OnlyJob* d_jobs, int n_jobs,
    int32_t* d_counts, int32_t* h_counts_mapped,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, int max_nz) {
    if (n_jobs <= 0 || latent_dim != 768 || inter_dim <= 0) return;
    cudaMemsetAsync(d_counts, 0, (size_t)n_jobs * sizeof(int32_t), stream);
    dim3 g((inter_dim + 31) / 32, n_jobs);
    k_mxfp4_w1_only_compact_soa<<<g, 128, 0, stream>>>(
        latent_in, d_jobs, d_counts, inter_dim, clamp_scale, 1.0f / clamp_scale, max_nz);
    cudaMemcpyAsync(h_counts_mapped, d_counts, (size_t)n_jobs * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream);
}

void nc_mxfp4_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids, const float* d_group_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream, int max_grp_cnt, bool w2_col) {
    if (n_groups <= 0) return;
    dim3 g1((inter_dim + 15) / 16, n_groups);
    dim3 g2((latent_dim + 3) / 4, n_groups);
    if (max_grp_cnt <= 6 || w2_col) {
        if (nc_mxfp4_h2_enabled() && nc_mxfp4_is_sm60_cached() && (inter_dim % 32 == 0) && (latent_dim % 32 == 0)) {
            __half* inter_h = reinterpret_cast<__half*>(inter_scratch);
            if (nc_mxfp4_r2_enabled() && latent_dim <= 768) {
                dim3 g1_r2((inter_dim + 31) / 32, n_groups);
                dim3 g2_r4((latent_dim + 15) / 16, n_groups);
                static const bool w1_lut_on = [] {
                    const char* v = std::getenv("STRATA_NC_MXFP4_W1_LUT");
                    return v ? (std::atoi(v) != 0) : true;
                }();
                static const bool w1_s4_on = [] {
                    const char* v = std::getenv("STRATA_NC_MXFP4_W1_S4");
                    return v ? (std::atoi(v) != 0) : true;
                }();
                uint32_t* d_nz = nullptr;
                bool nz_ready = false;
                if (w2_col && (latent_dim & 255) == 0 && (inter_dim & 31) == 0) {
                    int dev = 0; cudaGetDevice(&dev);
                    d_nz = nc_get_nz_mask_buf(dev, (size_t)n_groups * (size_t)(inter_dim >> 5));
                }
                if ((w1_lut_on && w1_s4_on || (w2_col && max_grp_cnt > 4)) && latent_dim == 768) {
                    if (d_nz != nullptr) {
                        const bool bnz = nc_w1_ballot_nz_enabled();
                        if (max_grp_cnt <= 1) {
                            dim3 g1_s4((inter_dim + 31) / 32, n_groups);
                            if (bnz) k_mxfp4_w1_act_grouped_soa_s4_lut<1, 1, true, true><<<g1_s4, 128, 0, stream>>>(latent_in, d_groups, d_group_tok_ids, inter_h, inter_dim, clamp_scale, 1.0f / clamp_scale, d_nz);
                            else     k_mxfp4_w1_act_grouped_soa_s4_lut<1, 1, true, false><<<g1_s4, 128, 0, stream>>>(latent_in, d_groups, d_group_tok_ids, inter_h, inter_dim, clamp_scale, 1.0f / clamp_scale, d_nz);
                        } else if (max_grp_cnt == 2) {
                            dim3 g1_s4((inter_dim + 31) / 32, n_groups);
                            if (bnz) k_mxfp4_w1_act_grouped_soa_s4_lut<2, 1, true, true><<<g1_s4, 128, 0, stream>>>(latent_in, d_groups, d_group_tok_ids, inter_h, inter_dim, clamp_scale, 1.0f / clamp_scale, d_nz);
                            else     k_mxfp4_w1_act_grouped_soa_s4_lut<2, 1, true, false><<<g1_s4, 128, 0, stream>>>(latent_in, d_groups, d_group_tok_ids, inter_h, inter_dim, clamp_scale, 1.0f / clamp_scale, d_nz);
                        } else if (max_grp_cnt == 3) {
                            dim3 g1_s4((inter_dim + 63) / 64, n_groups);
                            if (bnz) k_mxfp4_w1_act_grouped_soa_s4_lut<3, 2, true, true><<<g1_s4, 128, 0, stream>>>(latent_in, d_groups, d_group_tok_ids, inter_h, inter_dim, clamp_scale, 1.0f / clamp_scale, d_nz);
                            else     k_mxfp4_w1_act_grouped_soa_s4_lut<3, 2, true, false><<<g1_s4, 128, 0, stream>>>(latent_in, d_groups, d_group_tok_ids, inter_h, inter_dim, clamp_scale, 1.0f / clamp_scale, d_nz);
                        } else {
                            dim3 g1_s4((inter_dim + 63) / 64, n_groups);
                            k_mxfp4_w1_act_grouped_soa_s4_lut<6, 2, true><<<g1_s4, 128, 0, stream>>>(
                                latent_in, d_groups, d_group_tok_ids, inter_h, inter_dim, clamp_scale, 1.0f / clamp_scale, d_nz);
                        }
                        nz_ready = true;
                    } else {
                        if (max_grp_cnt <= 1) {
                            dim3 g1_s4((inter_dim + 31) / 32, n_groups);
                            k_mxfp4_w1_act_grouped_soa_s4_lut<1, 1><<<g1_s4, 128, 0, stream>>>(
                                latent_in, d_groups, d_group_tok_ids, inter_h, inter_dim, clamp_scale, 1.0f / clamp_scale);
                        } else if (max_grp_cnt == 2) {
                            dim3 g1_s4((inter_dim + 31) / 32, n_groups);
                            k_mxfp4_w1_act_grouped_soa_s4_lut<2, 1><<<g1_s4, 128, 0, stream>>>(
                                latent_in, d_groups, d_group_tok_ids, inter_h, inter_dim, clamp_scale, 1.0f / clamp_scale);
                        } else if (max_grp_cnt == 3) {
                            dim3 g1_s4((inter_dim + 63) / 64, n_groups);
                            k_mxfp4_w1_act_grouped_soa_s4_lut<3, 2><<<g1_s4, 128, 0, stream>>>(
                                latent_in, d_groups, d_group_tok_ids, inter_h, inter_dim, clamp_scale, 1.0f / clamp_scale);
                        } else {
                            dim3 g1_s4((inter_dim + 63) / 64, n_groups);
                            k_mxfp4_w1_act_grouped_soa_s4_lut<6, 2><<<g1_s4, 128, 0, stream>>>(
                                latent_in, d_groups, d_group_tok_ids, inter_h, inter_dim, clamp_scale, 1.0f / clamp_scale);
                        }
                    }
                } else if (w1_lut_on && max_grp_cnt <= 4) {
                    k_mxfp4_w1_act_grouped_soa_r2_lut_small4<<<g1_r2, 128, 0, stream>>>(
                        latent_in, d_groups, d_group_tok_ids, inter_h,
                        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
                } else if (max_grp_cnt <= 4) {
                    k_mxfp4_w1_act_grouped_soa_r2_small4<<<g1_r2, 128, 0, stream>>>(
                        latent_in, d_groups, d_group_tok_ids, inter_h,
                        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
                } else {
                    k_mxfp4_w1_act_grouped<<<g1, 128, 0, stream>>>(
                        latent_in, d_groups, d_group_tok_ids, inter_scratch,
                        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
                    k_mxfp4_w2_accum_grouped<<<g2, 128, 0, stream>>>(
                        inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
                        latent_dim, inter_dim);
                    return;
                }
                if (w2_col && d_nz != nullptr) {
                    if (!nz_ready) {
                        k_mxfp4_build_nz_mask_groups<<<dim3(inter_dim >> 5, n_groups), 32, 0, stream>>>(
                            inter_h, d_groups, inter_dim, d_nz);
                    }
                    static const int w2_sp_gz = [] {
                        const char* v = std::getenv("STRATA_NC_GPU_SPARSE_W2_GZ");
                        return v ? std::max(0, std::atoi(v)) : 0;
                    }();
                    const int eff_gz = (w2_sp_gz > 0) ? w2_sp_gz : ((n_groups <= 24) ? ((max_grp_cnt <= 2) ? 8 : 4) : 2);
                    if (max_grp_cnt >= 4 && max_grp_cnt <= 6 && (latent_dim & 127) == 0) {
                        const int rt128_gz = (w2_sp_gz > 0) ? w2_sp_gz : ((n_groups <= 6) ? 8 : ((n_groups <= 24) ? 4 : 2));
                        dim3 g2_128(latent_dim >> 7, n_groups, rt128_gz);
                        if (max_grp_cnt == 4) {
                            k_mxfp4_w2_col_sparse_rt128<4, 4><<<g2_128, 128, 0, stream>>>(
                                inter_h, d_groups, d_nz, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim);
                        } else if (max_grp_cnt == 5) {
                            k_mxfp4_w2_col_sparse_rt128<5, 4><<<g2_128, 128, 0, stream>>>(
                                inter_h, d_groups, d_nz, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim);
                        } else {
                            k_mxfp4_w2_col_sparse_rt128<6, 4><<<g2_128, 128, 0, stream>>>(
                                inter_h, d_groups, d_nz, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim);
                        }
                    } else {
                        dim3 g2_sp(latent_dim >> 8, n_groups, eff_gz);
                        if (max_grp_cnt <= 1) {
                            k_mxfp4_w2_col_sparse_h2<1, 4><<<g2_sp, 128, 0, stream>>>(
                                inter_h, d_groups, d_nz, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim);
                        } else if (max_grp_cnt == 2) {
                            k_mxfp4_w2_col_sparse_h2<2, 4><<<g2_sp, 128, 0, stream>>>(
                                inter_h, d_groups, d_nz, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim);
                        } else if (max_grp_cnt == 3) {
                            k_mxfp4_w2_col_sparse_h2<3, 4><<<g2_sp, 128, 0, stream>>>(
                                inter_h, d_groups, d_nz, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim);
                        } else {
                            k_mxfp4_w2_col_sparse_h2<4, 4><<<g2_sp, 128, 0, stream>>>(
                                inter_h, d_groups, d_nz, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim);
                        }
                    }
                } else {
                    static const bool w2_sall_on = [] {
                        const char* v = std::getenv("STRATA_NC_MXFP4_W2_SALL");
                        return v ? (std::atoi(v) != 0) : true;
                    }();
                    if (w2_sall_on && inter_dim == 4096 && max_grp_cnt <= 4) {
                        if (max_grp_cnt <= 1) {
                            dim3 g2_s((latent_dim + 7) / 8, n_groups);
                            k_mxfp4_w2_accum_h2_sall_t<1, 1><<<g2_s, 256, 0, stream>>>(
                                inter_h, d_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim);
                        } else if (max_grp_cnt == 2) {
                            dim3 g2_s((latent_dim + 7) / 8, n_groups);
                            k_mxfp4_w2_accum_h2_sall_t<2, 1><<<g2_s, 256, 0, stream>>>(
                                inter_h, d_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim);
                        } else if (max_grp_cnt == 3) {
                            dim3 g2_s((latent_dim + 15) / 16, n_groups);
                            k_mxfp4_w2_accum_h2_sall_t<3, 2><<<g2_s, 256, 0, stream>>>(
                                inter_h, d_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim);
                        } else {
                            dim3 g2_s((latent_dim + 15) / 16, n_groups);
                            k_mxfp4_w2_accum_h2_sall_t<4, 2><<<g2_s, 256, 0, stream>>>(
                                inter_h, d_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim);
                        }
                    } else if (max_grp_cnt <= 4) {
                        k_mxfp4_w2_accum_h2_r4_small4<<<g2_r4, 128, 0, stream>>>(
                            inter_h, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
                            latent_dim, inter_dim);
                    } else {
                        k_mxfp4_w1_act_grouped<<<g1, 128, 0, stream>>>(
                            latent_in, d_groups, d_group_tok_ids, inter_scratch,
                            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
                        k_mxfp4_w2_accum_grouped<<<g2, 128, 0, stream>>>(
                            inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
                            latent_dim, inter_dim);
                        return;
                    }
                }
            } else {
                k_mxfp4_w1_act_grouped_h2_small4<<<g1, 128, 0, stream>>>(
                    latent_in, d_groups, d_group_tok_ids, inter_h,
                    inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
                k_mxfp4_w2_accum_h2_small4<<<g2, 128, 0, stream>>>(
                    inter_h, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
                    latent_dim, inter_dim);
            }
        } else {
            k_mxfp4_w1_act_grouped_small4<<<g1, 128, 0, stream>>>(
                latent_in, d_groups, d_group_tok_ids, inter_scratch,
                inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
            k_mxfp4_w2_accum_grouped_small4<<<g2, 128, 0, stream>>>(
                inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
                latent_dim, inter_dim);
        }
    } else {
        k_mxfp4_w1_act_grouped<<<g1, 128, 0, stream>>>(
            latent_in, d_groups, d_group_tok_ids, inter_scratch,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
        k_mxfp4_w2_accum_grouped<<<g2, 128, 0, stream>>>(
            inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
            latent_dim, inter_dim);
    }
}

// ============================================================================
// 6c. Pascal sm_60 HFMA2 Grouped MXFP4 Prefill (Dequant-to-F16 + cublasHgemm)
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_mxfp4_dequant_f16(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    __half* __restrict__ dst,
    int64_t total_blocks) {
    const int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= total_blocks) return;
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(packed) + blk);
    const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(scales + blk));
    const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst) + (blk << 2);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint32_t p = wwords[u];
        const __half2 h0 = __floats2half2_rn(d_e2m1_2x_reg(p)       * sc_half, d_e2m1_2x_reg(p >> 4)  * sc_half);
        const __half2 h1 = __floats2half2_rn(d_e2m1_2x_reg(p >> 8)  * sc_half, d_e2m1_2x_reg(p >> 12) * sc_half);
        const __half2 h2 = __floats2half2_rn(d_e2m1_2x_reg(p >> 16) * sc_half, d_e2m1_2x_reg(p >> 20) * sc_half);
        const __half2 h3 = __floats2half2_rn(d_e2m1_2x_reg(p >> 24) * sc_half, d_e2m1_2x_reg(p >> 28) * sc_half);
        uint4 out4;
        memcpy(&out4.x, &h0, 4);
        memcpy(&out4.y, &h1, 4);
        memcpy(&out4.z, &h2, 4);
        memcpy(&out4.w, &h3, 4);
        dst_u4[u] = out4;
    }
}

__global__ void __launch_bounds__(256, 4) k_mxfp4_gather_bf16_to_f16(
    const __nv_bfloat16* __restrict__ latent_in,
    const int32_t* __restrict__ tok_ids,
    __half* __restrict__ x_f16,
    int count, int L) {
    const int m = blockIdx.y;
    if (m >= count) return;
    const int tok = tok_ids[m];
    const int L8 = L >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(latent_in + (int64_t)tok * L);
    uint4* dst = reinterpret_cast<uint4*>(x_f16 + (int64_t)m * L);
    for (int i = threadIdx.x; i < L8; i += blockDim.x) {
        const uint4 v = __ldg(src + i);
        const float2 f0 = nc_bf162_to_f32x2_dev(v.x);
        const float2 f1 = nc_bf162_to_f32x2_dev(v.y);
        const float2 f2 = nc_bf162_to_f32x2_dev(v.z);
        const float2 f3 = nc_bf162_to_f32x2_dev(v.w);
        const __half2 h0 = __floats2half2_rn(f0.x, f0.y);
        const __half2 h1 = __floats2half2_rn(f1.x, f1.y);
        const __half2 h2 = __floats2half2_rn(f2.x, f2.y);
        const __half2 h3 = __floats2half2_rn(f3.x, f3.y);
        uint4 o;
        memcpy(&o.x, &h0, 4); memcpy(&o.y, &h1, 4);
        memcpy(&o.z, &h2, 4); memcpy(&o.w, &h3, 4);
        dst[i] = o;
    }
}

__global__ void __launch_bounds__(256, 4) k_clamped_relu2_f16_inplace(
    __half* __restrict__ x, int64_t n, float clamp_scale, float inv_clamp, float out_scale = 1.0f) {
    const int64_t idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (idx + 1 < n) {
        __half2 h2 = *reinterpret_cast<const __half2*>(x + idx);
        const float2 f = __half22float2(h2);
        const float y0 = d_clamped_relu2(f.x, clamp_scale, inv_clamp) * out_scale;
        const float y1 = d_clamped_relu2(f.y, clamp_scale, inv_clamp) * out_scale;
        *reinterpret_cast<__half2*>(x + idx) = __floats2half2_rn(y0, y1);
    } else if (idx < n) {
        x[idx] = __float2half(d_clamped_relu2(__half2float(x[idx]), clamp_scale, inv_clamp) * out_scale);
    }
}

__global__ void __launch_bounds__(256, 4) k_mxfp4_scatter_add_f16_to_f32(
    const __half* __restrict__ out_f16,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ weights,
    float* __restrict__ latent_accum,
    int count, int L) {
    const int m = blockIdx.y;
    if (m >= count) return;
    const int tok = tok_ids[m];
    const float wt = weights[m];
    const int L2 = L >> 1;
    const __half2* src = reinterpret_cast<const __half2*>(out_f16 + (int64_t)m * L);
    float* dst = latent_accum + (int64_t)tok * L;
    for (int i = threadIdx.x; i < L2; i += blockDim.x) {
        const float2 f = __half22float2(src[i]);
        atomicAdd(&dst[2 * i + 0], f.x * wt);
        atomicAdd(&dst[2 * i + 1], f.y * wt);
    }
}

static inline bool nc_pf_sm60_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_PF_SM60");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

// Round 2 prefill sm_60: 4 thr/blk coalesced 512B/warp STG.128 + byte_perm E2M1->FP16 + __hmul2
// (bit-exact vs k_mxfp4_dequant_f16, 20 regs, 0 spills, 1.55x faster at 1x W1!)
__global__ void __launch_bounds__(256) k_mxfp4_dequant_f16_coal4(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    __half* __restrict__ dst,
    int64_t total_blocks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t blk = idx >> 2;
    if (blk >= total_blocks) return;
    const uint32_t p = __ldg(reinterpret_cast<const uint32_t*>(packed) + idx);
    const __half sc_h = __float2half_rn(0.5f * d_e8m0_to_f32(__ldg(scales + blk)));
    const __half2 sc_h2 = __half2half2(sc_h);
    __half2 wh[4]; d_e2m1_8_to_h2(p, wh);
    __half2 h0 = __hmul2(wh[0], sc_h2), h1 = __hmul2(wh[1], sc_h2);
    __half2 h2 = __hmul2(wh[2], sc_h2), h3 = __hmul2(wh[3], sc_h2);
    uint4 o;
    memcpy(&o.x, &h0, 4); memcpy(&o.y, &h1, 4);
    memcpy(&o.z, &h2, 4); memcpy(&o.w, &h3, 4);
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst) + idx;
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(dst_u4), "r"(o.x), "r"(o.y), "r"(o.z), "r"(o.w));
#endif
}

static inline int nc_pf_w2_fp32_mode() {
    static const int m = [] {
        const char* v = std::getenv("STRATA_NC_PF_W2_FP32");
        return v ? std::atoi(v) : 1;
    }();
    return m;
}

static inline void nc_sm60_prefill_gemm(cublasHandle_t handle, int N, int sub, int K,
                                        const __half* w_f16, const __half* x_f16, __half* y_f16,
                                        bool is_w2) {
    const float af1 = 1.0f, bf0 = 0.0f;
    const __half ha1 = __float2half(1.0f), hb0 = __float2half(0.0f);
    const int w2_f32 = nc_pf_w2_fp32_mode();
    // cuBLAS 12.9 sm_60: cublasHgemm (16F) heuristic picks oversized tile for sub<=80;
    // CUBLAS_COMPUTE_32F (higher accuracy!) is 1.15x-2.19x faster for small/medium prefill batches!
    // R4 #1B (STRATA_NC_PF_W2_FP32=1, default 1): extend 32F accum to W2 up to sub<=128 (<=3% cost,
    // 0.49x faster at sub=16) to fix ReLU^2 FP16 accumulation drift; mode=2 forces 32F for all W2.
    if (sub <= 80 || (is_w2 && ((w2_f32 == 1 && sub <= 128) || w2_f32 >= 2))) {
        cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT;
        if (!is_w2) {
            if (sub <= 8) algo = CUBLAS_GEMM_ALGO0;
            else if (sub <= 16) algo = CUBLAS_GEMM_ALGO17;
            else if (sub <= 32) algo = CUBLAS_GEMM_ALGO13;
            else algo = CUBLAS_GEMM_DEFAULT;
        } else {
            if (sub <= 16) algo = CUBLAS_GEMM_DEFAULT;
            else if (sub <= 32) algo = CUBLAS_GEMM_ALGO9;
            else if (sub <= 64) algo = CUBLAS_GEMM_ALGO17;
            else algo = CUBLAS_GEMM_DEFAULT;
        }
        if (algo != CUBLAS_GEMM_DEFAULT) {
            if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, sub, K, &af1,
                             w_f16, CUDA_R_16F, K, x_f16, CUDA_R_16F, K, &bf0,
                             y_f16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, algo) == CUBLAS_STATUS_SUCCESS) {
                return;
            }
        }
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, sub, K, &af1,
                     w_f16, CUDA_R_16F, K, x_f16, CUDA_R_16F, K, &bf0,
                     y_f16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        return;
    }
    if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, sub, K, &ha1,
                     w_f16, CUDA_R_16F, K, x_f16, CUDA_R_16F, K, &hb0,
                     y_f16, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_ALGO5) != CUBLAS_STATUS_SUCCESS) {
        cublasHgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, sub, K, &ha1,
                    w_f16, K, x_f16, K, &hb0, y_f16, N);
    }
}

static inline bool nc_pf_direct_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_PF_DIRECT");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

static GpuExpertGemmBatch* nc_pf_get_dev_batches(int dev, size_t n, cudaStream_t stream,
                                                 const GpuExpertGemmBatch* h_src) {
    static GpuExpertGemmBatch* d_buf[16] = {};
    static size_t d_cap[16] = {};
    if (dev < 0 || dev >= 16) return nullptr;
    if (d_cap[dev] < n) {
        if (d_buf[dev]) cudaFree(d_buf[dev]);
        size_t nc = (n < 512) ? 512 : n;
        if (cudaMalloc(&d_buf[dev], nc * sizeof(GpuExpertGemmBatch)) != cudaSuccess) {
            d_buf[dev] = nullptr; d_cap[dev] = 0; return nullptr;
        }
        d_cap[dev] = nc;
    }
    cudaMemcpyAsync(d_buf[dev], h_src, n * sizeof(GpuExpertGemmBatch), cudaMemcpyHostToDevice, stream);
    return d_buf[dev];
}

// Round 2 sm_60 batched direct MXFP4 prefill (sub <= 16): fuses gather + dequant + HFMA2 + ReLU2 (W1)
// and HFMA2 + weighted atomicAdd scatter (W2) in 2 launches across ALL small experts (blockIdx.y = g).
// Eliminates 6.29 MB FP16 dequant write+read per matrix -> 1.32x-1.94x faster than cuBLAS_Ex32!
// Zero spills, <= 8.3 KB smem!
template <int TM, int WPB>
__global__ void __launch_bounds__(WPB * 32)
k_mxfp4_pf_w1_direct_batched(const __nv_bfloat16* __restrict__ latent_in,
                             const GpuExpertGemmBatch* __restrict__ batches,
                             const int32_t* __restrict__ tok_ids,
                             const int32_t* __restrict__ inter_offs,
                             __half* __restrict__ inter_out,
                             int N, int K, float cs, float ic) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int g = blockIdx.y;
    const GpuExpertGemmBatch b = batches[g];
    const int M = b.count;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int nb = K >> 5, rb = K >> 1;
    const int row = blockIdx.x * WPB + wid;
    const int32_t ioff = inter_offs[g];
    __shared__ uint4   s_x[TM][32];
    __shared__ int32_t s_t[TM];
    if (tid < M) s_t[tid] = __ldg(tok_ids + b.tok_offset + tid);
    __syncthreads();
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
    const int blkl = lane >> 2, u = lane & 3;
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int bc = min(8, nb - b0);
        const int bc4 = bc << 2;
        for (int idx = tid; idx < M * bc4; idx += WPB * 32) {
            const int m = idx / bc4;
            const int uu = idx - m * bc4;
            const int tok = s_t[m];
            const uint4 bv = __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)tok * K) + (b0 << 2) + uu);
            const float2 f0 = nc_bf162_to_f32x2_dev(bv.x);
            const float2 f1 = nc_bf162_to_f32x2_dev(bv.y);
            const float2 f2 = nc_bf162_to_f32x2_dev(bv.z);
            const float2 f3 = nc_bf162_to_f32x2_dev(bv.w);
            const __half2 h0 = __floats2half2_rn(f0.x, f0.y);
            const __half2 h1 = __floats2half2_rn(f1.x, f1.y);
            const __half2 h2 = __floats2half2_rn(f2.x, f2.y);
            const __half2 h3 = __floats2half2_rn(f3.x, f3.y);
            uint4 o;
            memcpy(&o.x, &h0, 4); memcpy(&o.y, &h1, 4); memcpy(&o.z, &h2, 4); memcpy(&o.w, &h3, 4);
            s_x[m][uu] = o;
        }
        __syncthreads();
        const int blk = b0 + blkl;
        if (blk < nb && row < N) {
            const uint32_t wu = __ldg(reinterpret_cast<const uint32_t*>(b.w1_packed + (int64_t)row * rb) + (blk << 2) + u);
            const float sc = 0.5f * d_e8m0_to_f32(__ldg(b.w1_scale + (int64_t)row * nb + blk));
            __half2 wh[4]; d_e2m1_8_to_h2(wu, wh);
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                if (m < M) {
                    const uint4 xv = s_x[m][lane];
                    const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                    __half2 p = __hfma2(wh[3], xh[3], __hfma2(wh[2], xh[2], __hfma2(wh[1], xh[1], __hmul2(wh[0], xh[0]))));
                    const float2 f = __half22float2(p);
                    acc[m] = fmaf(f.x + f.y, sc, acc[m]);
                }
            }
        }
        __syncthreads();
    }
    if (row < N) {
        for (int m = 0; m < M; ++m) {
            const float s = warp_reduce_sum(acc[m]);
            if (lane == 0)
                inter_out[(int64_t)(ioff + m) * N + row] = __float2half_rn(d_clamped_relu2(s, cs, ic));
        }
    }
#endif
}

template <int TM, int WPB>
__global__ void __launch_bounds__(WPB * 32)
k_mxfp4_pf_w2_direct_batched(const __half* __restrict__ inter_in,
                             const GpuExpertGemmBatch* __restrict__ batches,
                             const int32_t* __restrict__ tok_ids,
                             const float* __restrict__ wts,
                             const int32_t* __restrict__ inter_offs,
                             float* __restrict__ latent_accum,
                             int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int g = blockIdx.y;
    const GpuExpertGemmBatch b = batches[g];
    const int M = b.count;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int nb = K >> 5, n_u4 = K >> 3, rb = K >> 1;
    const int row = blockIdx.x * WPB + wid;
    const int32_t ioff = inter_offs[g];
    __shared__ uint4   s_x[TM][32];
    __shared__ int32_t s_t[TM];
    __shared__ float   s_w[TM];
    if (tid < M) {
        s_t[tid] = __ldg(tok_ids + b.tok_offset + tid);
        s_w[tid] = __ldg(wts + b.tok_offset + tid);
    }
    const uint4* xu4 = reinterpret_cast<const uint4*>(inter_in + (int64_t)ioff * K);
    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
    const int blkl = lane >> 2, u = lane & 3;
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int bc = min(8, nb - b0);
        const int bc4 = bc << 2;
        for (int idx = tid; idx < M * bc4; idx += WPB * 32) {
            const int m = idx / bc4;
            const int uu = idx - m * bc4;
            s_x[m][uu] = __ldg(xu4 + (int64_t)m * n_u4 + (b0 << 2) + uu);
        }
        __syncthreads();
        const int blk = b0 + blkl;
        if (blk < nb && row < N) {
            const uint32_t wu = __ldg(reinterpret_cast<const uint32_t*>(b.w2_packed + (int64_t)row * rb) + (blk << 2) + u);
            const float sc = 0.5f * d_e8m0_to_f32(__ldg(b.w2_scale + (int64_t)row * nb + blk));
            __half2 wh[4]; d_e2m1_8_to_h2(wu, wh);
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                if (m < M) {
                    const uint4 xv = s_x[m][lane];
                    const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                    __half2 p = __hfma2(wh[3], xh[3], __hfma2(wh[2], xh[2], __hfma2(wh[1], xh[1], __hmul2(wh[0], xh[0]))));
                    const float2 f = __half22float2(p);
                    acc[m] = fmaf(f.x + f.y, sc, acc[m]);
                }
            }
        }
        __syncthreads();
    }
    if (row < N) {
        for (int m = 0; m < M; ++m) {
            const float s = warp_reduce_sum(acc[m]);
            if (lane == 0) atomicAdd(&latent_accum[(int64_t)s_t[m] * N + row], s * s_w[m]);
        }
    }
#endif
}

static inline bool nc_pf_direct_r2_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_PF_DIRECT_R2");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

__device__ __forceinline__ __half2 d_e8m0_half_to_h2_pf(uint8_t e) {
    const int eh = (int)e - 113; // 0.5 * 2^(e-127) = 2^(e-128), normal for e in [114..143]
    const uint32_t h = (eh > 0 && eh < 31) ? (((uint32_t)eh) << 10)
                     : ((eh >= -9 && eh <= 0) ? (0x0200u >> (-eh))
                     : ((eh >= 31) ? 0x7BFFu : 0u));
    const uint32_t p = h | (h << 16);
    __half2 r;
    memcpy(&r, &p, 4);
    return r;
}

// Round 2 sm_60 batched direct MXFP4 prefill kernel:
// Pure HFMA2 accumulator (scale folded into wh once per row/blk) + R rows/warp + larger BTILE
// + exact __byte_perm E2M1 -> 0 spills, 0 stack, 1.46x-1.65x faster W1+W2 across sub=1..16 (cos=0.9999995!)
template <int TM, int WPB, int R, bool IS_W2, int BTILE, bool W2_FP32 = false>
__global__ void __launch_bounds__(WPB * 32)
k_mxfp4_pf_h2acc_batched(const void* __restrict__ x_in,
                         const GpuExpertGemmBatch* __restrict__ batches,
                         const int32_t* __restrict__ tok_ids,
                         const float* __restrict__ wts,
                         const int32_t* __restrict__ inter_offs,
                         void* __restrict__ out,
                         int N, int K, float cs, float ic) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int g = blockIdx.y;
    const GpuExpertGemmBatch b = batches[g];
    const int M = b.count;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int nb = K >> 5, rb = K >> 1;
    const int row0 = (blockIdx.x * WPB + wid) * R;
    const int32_t ioff = inter_offs[g];
    const uint8_t* wp = IS_W2 ? b.w2_packed : b.w1_packed;
    const uint8_t* sp = IS_W2 ? b.w2_scale  : b.w1_scale;

    __shared__ uint4    s_x[TM][BTILE * 4];
    __shared__ int32_t  s_t[TM];
    __shared__ float    s_w[TM];
    __shared__ uint32_t s_lut[256]; // 1 KB exact byte -> half2 LUT (1.02x-1.10x, bit-exact!)
    d_init_e2m1_lut256(s_lut);
    if (tid < M) {
        s_t[tid] = __ldg(tok_ids + b.tok_offset + tid);
        if (IS_W2) s_w[tid] = __ldg(wts + b.tok_offset + tid);
    }
    __syncthreads();

    __half2 acc[R][TM];
    float   facc[R][TM];
    if constexpr (IS_W2 && W2_FP32) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int m = 0; m < TM; ++m) facc[r][m] = 0.0f;
        }
    } else {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int m = 0; m < TM; ++m) acc[r][m] = __float2half2_rn(0.0f);
        }
    }

    const int blkl = lane >> 2, u = lane & 3;
    const int w_off = (blkl << 2) + u;
    for (int b0 = 0; b0 < nb; b0 += BTILE) {
        const int bc = min(BTILE, nb - b0);
        const int bc4 = bc << 2;
        for (int idx = tid; idx < M * bc4; idx += WPB * 32) {
            const int m = idx / bc4;
            const int uu = idx - m * bc4;
            if (!IS_W2) {
                const int tok = s_t[m];
                const uint4 bv = __ldg(reinterpret_cast<const uint4*>(
                    reinterpret_cast<const __nv_bfloat16*>(x_in) + (int64_t)tok * K) + (b0 << 2) + uu);
                const float2 f0 = nc_bf162_to_f32x2_dev(bv.x);
                const float2 f1 = nc_bf162_to_f32x2_dev(bv.y);
                const float2 f2 = nc_bf162_to_f32x2_dev(bv.z);
                const float2 f3 = nc_bf162_to_f32x2_dev(bv.w);
                const __half2 h0 = __floats2half2_rn(f0.x, f0.y);
                const __half2 h1 = __floats2half2_rn(f1.x, f1.y);
                const __half2 h2 = __floats2half2_rn(f2.x, f2.y);
                const __half2 h3 = __floats2half2_rn(f3.x, f3.y);
                uint4 o;
                memcpy(&o.x, &h0, 4); memcpy(&o.y, &h1, 4);
                memcpy(&o.z, &h2, 4); memcpy(&o.w, &h3, 4);
                s_x[m][uu] = o;
            } else {
                s_x[m][uu] = __ldg(reinterpret_cast<const uint4*>(
                    reinterpret_cast<const __half*>(x_in) + (int64_t)(ioff + m) * K) + (b0 << 2) + uu);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int sb = 0; sb < BTILE; sb += 8) {
            const int blk = b0 + sb + blkl;
            if (blk < nb) {
                __half2 wh[R][4];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int rr = row0 + r;
                    if (rr < N) {
                        const uint32_t wu = __ldg(reinterpret_cast<const uint32_t*>(wp + (int64_t)rr * rb) + ((b0 + sb) << 2) + w_off);
                        const __half2  sc = d_e8m0_half_to_h2_pf(__ldg(sp + (int64_t)rr * nb + blk));
                        d_e2m1_8_to_h2_lut256(wu, s_lut, wh[r]);
                        wh[r][0] = __hmul2(wh[r][0], sc); wh[r][1] = __hmul2(wh[r][1], sc);
                        wh[r][2] = __hmul2(wh[r][2], sc); wh[r][3] = __hmul2(wh[r][3], sc);
                    } else {
                        wh[r][0] = wh[r][1] = wh[r][2] = wh[r][3] = __float2half2_rn(0.0f);
                    }
                }
                #pragma unroll
                for (int m = 0; m < TM; ++m) {
                    if (m < M) {
                        const uint4 xv = s_x[m][(sb << 2) + lane];
                        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            if constexpr (IS_W2 && W2_FP32) {
                                // R4 #1B: flush 8-weight HFMA2 micro-sum directly to FP32 outer accum
                                // (same 32-bit reg footprint per (r,m) as __half2, prevents ReLU^2 drift/overflow!)
                                __half2 t = __hmul2(wh[r][0], xh[0]);
                                t = __hfma2(wh[r][1], xh[1], t);
                                t = __hfma2(wh[r][2], xh[2], t);
                                t = __hfma2(wh[r][3], xh[3], t);
                                const float2 tf = __half22float2(t);
                                facc[r][m] += tf.x + tf.y;
                            } else {
                                acc[r][m] = __hfma2(wh[r][0], xh[0], acc[r][m]);
                                acc[r][m] = __hfma2(wh[r][1], xh[1], acc[r][m]);
                                acc[r][m] = __hfma2(wh[r][2], xh[2], acc[r][m]);
                                acc[r][m] = __hfma2(wh[r][3], xh[3], acc[r][m]);
                            }
                        }
                    }
                }
            }
        }
        if (b0 + BTILE < nb) __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = row0 + r;
        if (rr < N) {
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                if (m < M) {
                    float s_lane;
                    if constexpr (IS_W2 && W2_FP32) {
                        s_lane = facc[r][m];
                    } else {
                        const float2 f = __half22float2(acc[r][m]);
                        s_lane = f.x + f.y;
                    }
                    const float s = warp_reduce_sum(s_lane);
                    if (lane == 0) {
                        if (!IS_W2)
                            reinterpret_cast<__half*>(out)[(int64_t)(ioff + m) * N + rr] =
                                __float2half_rn(d_clamped_relu2(s, cs, ic));
                        else
                            atomicAdd(&reinterpret_cast<float*>(out)[(int64_t)s_t[m] * N + rr], s * s_w[m]);
                    }
                }
            }
        }
    }
#endif
}

static inline bool nc_pf_big_batch_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_PF_BIG_BATCH");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return on;
}

__global__ void __launch_bounds__(256)
k_mxfp4_dequant_f16_coal4_batched(const GpuExpertGemmBatch* __restrict__ batches,
                                  __half* __restrict__ dst_all, int64_t total_blocks, int is_w2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    const int g = blockIdx.y;
    const GpuExpertGemmBatch b = batches[g];
    const uint8_t* packed = is_w2 ? b.w2_packed : b.w1_packed;
    const uint8_t* scales = is_w2 ? b.w2_scale  : b.w1_scale;
    __half* dst = dst_all + (int64_t)g * (total_blocks << 5);
    const int64_t idx = (int64_t)blockIdx.x * 256 + threadIdx.x;
    const int64_t blk = idx >> 2;
    if (blk >= total_blocks) return;
    const uint32_t p = __ldg(reinterpret_cast<const uint32_t*>(packed) + idx);
    const __half sc_h = __float2half_rn(0.5f * d_e8m0_to_f32(__ldg(scales + blk)));
    const __half2 sc_h2 = __half2half2(sc_h);
    __half2 wh[4]; d_e2m1_8_to_h2(p, wh);
    __half2 h0 = __hmul2(wh[0], sc_h2), h1 = __hmul2(wh[1], sc_h2);
    __half2 h2 = __hmul2(wh[2], sc_h2), h3 = __hmul2(wh[3], sc_h2);
    uint4 o;
    memcpy(&o.x, &h0, 4); memcpy(&o.y, &h1, 4);
    memcpy(&o.z, &h2, 4); memcpy(&o.w, &h3, 4);
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst) + idx;
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(dst_u4), "r"(o.x), "r"(o.y), "r"(o.z), "r"(o.w));
#endif
}

__global__ void __launch_bounds__(256)
k_mxfp4_gather_bf16_to_f16_batched(const __nv_bfloat16* __restrict__ latent_in,
                                   const GpuExpertGemmBatch* __restrict__ batches,
                                   const int32_t* __restrict__ tok_ids,
                                   int pad_m, __half* __restrict__ x_f16, int L) {
    const int g = blockIdx.y;
    const int m = blockIdx.x;
    const GpuExpertGemmBatch b = batches[g];
    const int L8 = L >> 3;
    uint4* dst = reinterpret_cast<uint4*>(x_f16 + ((int64_t)g * pad_m + m) * L);
    if (m >= b.count) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = threadIdx.x; i < L8; i += 256) dst[i] = z;
        return;
    }
    const int tok = __ldg(tok_ids + b.tok_offset + m);
    const uint4* src = reinterpret_cast<const uint4*>(latent_in + (int64_t)tok * L);
    for (int i = threadIdx.x; i < L8; i += 256) {
        const uint4 v = __ldg(src + i);
        const float2 f0 = nc_bf162_to_f32x2_dev(v.x), f1 = nc_bf162_to_f32x2_dev(v.y);
        const float2 f2 = nc_bf162_to_f32x2_dev(v.z), f3 = nc_bf162_to_f32x2_dev(v.w);
        const __half2 h0 = __floats2half2_rn(f0.x, f0.y), h1 = __floats2half2_rn(f1.x, f1.y);
        const __half2 h2 = __floats2half2_rn(f2.x, f2.y), h3 = __floats2half2_rn(f3.x, f3.y);
        uint4 o; memcpy(&o.x, &h0, 4); memcpy(&o.y, &h1, 4); memcpy(&o.z, &h2, 4); memcpy(&o.w, &h3, 4);
        dst[i] = o;
    }
}

__global__ void __launch_bounds__(256)
k_mxfp4_scatter_add_f16_to_f32_batched(const __half* __restrict__ out_f16,
                                       const GpuExpertGemmBatch* __restrict__ batches,
                                       const int32_t* __restrict__ tok_ids,
                                       const float* __restrict__ weights,
                                       int pad_m, float* __restrict__ latent_accum, int L) {
    const int g = blockIdx.y;
    const int m = blockIdx.x;
    const GpuExpertGemmBatch b = batches[g];
    if (m >= b.count) return;
    const int tok = __ldg(tok_ids + b.tok_offset + m);
    const float wt = __ldg(weights + b.tok_offset + m);
    const int L2 = L >> 1;
    const __half2* src = reinterpret_cast<const __half2*>(out_f16 + ((int64_t)g * pad_m + m) * L);
    float* dst = latent_accum + (int64_t)tok * L;
    for (int i = threadIdx.x; i < L2; i += 256) {
        const float2 f = __half22float2(src[i]);
        atomicAdd(&dst[2 * i + 0], f.x * wt);
        atomicAdd(&dst[2 * i + 1], f.y * wt);
    }
}

static void** nc_pf_get_dev_ptrs(int dev, size_t n, cudaStream_t stream, void* const* h_src) {
    static void** d_buf[16] = {};
    static size_t d_cap[16] = {};
    if (dev < 0 || dev >= 16) return nullptr;
    if (d_cap[dev] < n) {
        if (d_buf[dev]) cudaFree(d_buf[dev]);
        size_t nc = (n < 256) ? 256 : n;
        if (cudaMalloc(&d_buf[dev], nc * sizeof(void*)) != cudaSuccess) {
            d_buf[dev] = nullptr; d_cap[dev] = 0; return nullptr;
        }
        d_cap[dev] = nc;
    }
    cudaMemcpyAsync(d_buf[dev], h_src, n * sizeof(void*), cudaMemcpyHostToDevice, stream);
    return d_buf[dev];
}

static int32_t* nc_pf_get_dev_offs(int dev, size_t n, cudaStream_t stream, const int32_t* h_src) {
    static int32_t* d_buf[16] = {};
    static size_t d_cap[16] = {};
    if (dev < 0 || dev >= 16) return nullptr;
    if (d_cap[dev] < n) {
        if (d_buf[dev]) cudaFree(d_buf[dev]);
        size_t nc = (n < 512) ? 512 : n;
        if (cudaMalloc(&d_buf[dev], nc * sizeof(int32_t)) != cudaSuccess) {
            d_buf[dev] = nullptr; d_cap[dev] = 0; return nullptr;
        }
        d_cap[dev] = nc;
    }
    cudaMemcpyAsync(d_buf[dev], h_src, n * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    return d_buf[dev];
}

void nc_mxfp4_experts_gpu_hgemm_batches(
    cublasHandle_t handle,
    const __nv_bfloat16* latent_in,
    const GpuExpertGemmBatch* h_batches, int n_batches,
    const int32_t* d_group_tok_ids, const float* d_group_weights,
    __nv_bfloat16* scratch, size_t scratch_elems,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    bool w2_col) {
    if (n_batches <= 0 || !scratch || !handle) return;
    const int64_t w_elems = (int64_t)inter_dim * latent_dim;
    const int64_t per_tok_elems = (int64_t)2 * latent_dim + inter_dim;
    if (scratch_elems <= (size_t)w_elems + (size_t)per_tok_elems) return;
    int max_sub = (int)std::min<int64_t>(512, (int64_t)(scratch_elems - (size_t)w_elems) / per_tok_elems);
    if (max_sub < 1) max_sub = 1;

    __half* w_f16     = reinterpret_cast<__half*>(scratch);
    __half* x_f16     = w_f16 + w_elems;
    __half* inter_f16 = x_f16 + (int64_t)max_sub * latent_dim;
    __half* out_f16   = inter_f16 + (int64_t)max_sub * inter_dim;

    const int64_t w1_blocks = ((int64_t)inter_dim * latent_dim) >> 5;
    const int64_t w2_blocks = ((int64_t)latent_dim * inter_dim) >> 5;
    const float inv_clamp = 1.0f / clamp_scale;
    const __half ha1 = __float2half(1.0f), hb0 = __float2half(0.0f);
    cublasSetStream(handle, stream);

    const bool try_direct = nc_pf_direct_enabled() && nc_mxfp4_is_sm60_cached() &&
                            ((latent_dim & 31) == 0) && ((inter_dim & 31) == 0) && n_batches >= 1;
    const bool use_direct_r2 = try_direct && nc_pf_direct_r2_enabled();
    std::vector<GpuExpertGemmBatch> small_b4, small_b8, small_b12, small_b16;
    std::vector<int32_t> small_offs;
    if (try_direct) {
        small_b4.reserve((size_t)n_batches);
        small_b8.reserve((size_t)n_batches);
        small_b12.reserve((size_t)n_batches);
        small_b16.reserve((size_t)n_batches);
        small_offs.reserve((size_t)n_batches);
    }
    auto flush_bucket = [&](std::vector<GpuExpertGemmBatch>& bucket, int tm_id) {
        if (bucket.empty()) return;
        int dev = 0; cudaGetDevice(&dev);
        const size_t max_toks = std::max<size_t>(1, scratch_elems / (size_t)inter_dim);
        size_t i = 0;
        while (i < bucket.size()) {
            size_t j = i;
            size_t tok_sum = 0;
            small_offs.clear();
            while (j < bucket.size() && tok_sum + (size_t)bucket[j].count <= max_toks) {
                small_offs.push_back((int32_t)tok_sum);
                tok_sum += (size_t)bucket[j].count;
                ++j;
            }
            if (j == i) { small_offs.push_back(0); ++j; }
            const int cnt = (int)(j - i);
            GpuExpertGemmBatch* d_b = nc_pf_get_dev_batches(dev, (size_t)cnt, stream, bucket.data() + i);
            int32_t* d_o = nc_pf_get_dev_offs(dev, (size_t)cnt, stream, small_offs.data());
            if (!d_b || !d_o) break;
            __half* inter_h = reinterpret_cast<__half*>(scratch);
            if (use_direct_r2) {
                const bool w2_f32 = (nc_pf_w2_fp32_mode() >= 1);
                dim3 g1((inter_dim + 31) / 32, cnt);
                dim3 g2((latent_dim + 15) / 16, cnt);
                if (tm_id == 4) {
                    k_mxfp4_pf_h2acc_batched<4, 8, 4, false, 24><<<g1, 256, 0, stream>>>(
                        latent_in, d_b, d_group_tok_ids, nullptr, d_o, inter_h, inter_dim, latent_dim, clamp_scale, inv_clamp);
                    if (w2_col && (latent_dim & 255) == 0 && (inter_dim & 31) == 0) {
                        uint32_t* d_nz = nc_get_nz_mask_buf(dev, (size_t)cnt * (size_t)(inter_dim >> 5));
                        k_mxfp4_build_nz_mask_batches<<<dim3(inter_dim >> 5, cnt), 32, 0, stream>>>(
                            inter_h, d_b, d_o, inter_dim, d_nz);
                        const int pf_gz = (cnt <= 4) ? 8 : ((cnt <= 12) ? 4 : 2);
                        k_mxfp4_pf_w2_col_sparse_batched<4><<<dim3(latent_dim >> 8, cnt, pf_gz), 128, 0, stream>>>(
                            inter_h, d_b, d_nz, d_group_tok_ids, d_group_weights, d_o, latent_accum, latent_dim, inter_dim);
                    } else if (w2_f32)
                        k_mxfp4_pf_h2acc_batched<4, 8, 2, true, 32, true><<<g2, 256, 0, stream>>>(
                            inter_h, d_b, d_group_tok_ids, d_group_weights, d_o, latent_accum, latent_dim, inter_dim, clamp_scale, inv_clamp);
                    else
                        k_mxfp4_pf_h2acc_batched<4, 8, 2, true, 32, false><<<g2, 256, 0, stream>>>(
                            inter_h, d_b, d_group_tok_ids, d_group_weights, d_o, latent_accum, latent_dim, inter_dim, clamp_scale, inv_clamp);
                } else if (tm_id == 8) {
                    k_mxfp4_pf_h2acc_batched<8, 8, 4, false, 24><<<g1, 256, 0, stream>>>(
                        latent_in, d_b, d_group_tok_ids, nullptr, d_o, inter_h, inter_dim, latent_dim, clamp_scale, inv_clamp);
                    if (w2_col && (latent_dim & 255) == 0 && (inter_dim & 31) == 0) {
                        uint32_t* d_nz = nc_get_nz_mask_buf(dev, (size_t)cnt * (size_t)(inter_dim >> 5));
                        k_mxfp4_build_nz_mask_batches<<<dim3(inter_dim >> 5, cnt), 32, 0, stream>>>(
                            inter_h, d_b, d_o, inter_dim, d_nz);
                        const int pf_gz = (cnt <= 4) ? 8 : ((cnt <= 12) ? 4 : 2);
                        k_mxfp4_pf_w2_col_sparse_batched<4><<<dim3(latent_dim >> 8, cnt, pf_gz), 128, 0, stream>>>(
                            inter_h, d_b, d_nz, d_group_tok_ids, d_group_weights, d_o, latent_accum, latent_dim, inter_dim);
                    } else if (w2_f32)
                        k_mxfp4_pf_h2acc_batched<8, 8, 2, true, 16, true><<<g2, 256, 0, stream>>>(
                            inter_h, d_b, d_group_tok_ids, d_group_weights, d_o, latent_accum, latent_dim, inter_dim, clamp_scale, inv_clamp);
                    else
                        k_mxfp4_pf_h2acc_batched<8, 8, 2, true, 16, false><<<g2, 256, 0, stream>>>(
                            inter_h, d_b, d_group_tok_ids, d_group_weights, d_o, latent_accum, latent_dim, inter_dim, clamp_scale, inv_clamp);
                } else if (tm_id == 12) {
                    k_mxfp4_pf_h2acc_batched<12, 8, 4, false, 24><<<g1, 256, 0, stream>>>(
                        latent_in, d_b, d_group_tok_ids, nullptr, d_o, inter_h, inter_dim, latent_dim, clamp_scale, inv_clamp);
                    if (w2_col && (latent_dim & 255) == 0 && (inter_dim & 31) == 0) {
                        uint32_t* d_nz = nc_get_nz_mask_buf(dev, (size_t)cnt * (size_t)(inter_dim >> 5));
                        k_mxfp4_build_nz_mask_batches<<<dim3(inter_dim >> 5, cnt), 32, 0, stream>>>(
                            inter_h, d_b, d_o, inter_dim, d_nz);
                        const int pf_gz = (cnt <= 4) ? 8 : ((cnt <= 12) ? 4 : 2);
                        k_mxfp4_pf_w2_col_sparse_batched<4><<<dim3(latent_dim >> 8, cnt, pf_gz), 128, 0, stream>>>(
                            inter_h, d_b, d_nz, d_group_tok_ids, d_group_weights, d_o, latent_accum, latent_dim, inter_dim);
                    } else if (w2_f32)
                        k_mxfp4_pf_h2acc_batched<12, 8, 2, true, 16, true><<<g2, 256, 0, stream>>>(
                            inter_h, d_b, d_group_tok_ids, d_group_weights, d_o, latent_accum, latent_dim, inter_dim, clamp_scale, inv_clamp);
                    else
                        k_mxfp4_pf_h2acc_batched<12, 8, 2, true, 16, false><<<g2, 256, 0, stream>>>(
                            inter_h, d_b, d_group_tok_ids, d_group_weights, d_o, latent_accum, latent_dim, inter_dim, clamp_scale, inv_clamp);
                } else {
                    k_mxfp4_pf_h2acc_batched<16, 8, 4, false, 24><<<g1, 256, 0, stream>>>(
                        latent_in, d_b, d_group_tok_ids, nullptr, d_o, inter_h, inter_dim, latent_dim, clamp_scale, inv_clamp);
                    if (w2_col && (latent_dim & 255) == 0 && (inter_dim & 31) == 0) {
                        uint32_t* d_nz = nc_get_nz_mask_buf(dev, (size_t)cnt * (size_t)(inter_dim >> 5));
                        k_mxfp4_build_nz_mask_batches<<<dim3(inter_dim >> 5, cnt), 32, 0, stream>>>(
                            inter_h, d_b, d_o, inter_dim, d_nz);
                        const int pf_gz = (cnt <= 4) ? 8 : ((cnt <= 12) ? 4 : 2);
                        k_mxfp4_pf_w2_col_sparse_batched<4><<<dim3(latent_dim >> 8, cnt, pf_gz), 128, 0, stream>>>(
                            inter_h, d_b, d_nz, d_group_tok_ids, d_group_weights, d_o, latent_accum, latent_dim, inter_dim);
                    } else if (w2_f32)
                        k_mxfp4_pf_h2acc_batched<16, 8, 2, true, 16, true><<<g2, 256, 0, stream>>>(
                            inter_h, d_b, d_group_tok_ids, d_group_weights, d_o, latent_accum, latent_dim, inter_dim, clamp_scale, inv_clamp);
                    else
                        k_mxfp4_pf_h2acc_batched<16, 8, 2, true, 16, false><<<g2, 256, 0, stream>>>(
                            inter_h, d_b, d_group_tok_ids, d_group_weights, d_o, latent_accum, latent_dim, inter_dim, clamp_scale, inv_clamp);
                }
            } else {
                dim3 g1((inter_dim + 7) / 8, cnt);
                dim3 g2((latent_dim + 7) / 8, cnt);
                if (tm_id <= 8) {
                    k_mxfp4_pf_w1_direct_batched<8, 8><<<g1, 256, 0, stream>>>(
                        latent_in, d_b, d_group_tok_ids, d_o, inter_h, inter_dim, latent_dim, clamp_scale, inv_clamp);
                    k_mxfp4_pf_w2_direct_batched<8, 8><<<g2, 256, 0, stream>>>(
                        inter_h, d_b, d_group_tok_ids, d_group_weights, d_o, latent_accum, latent_dim, inter_dim);
                } else {
                    k_mxfp4_pf_w1_direct_batched<16, 8><<<g1, 256, 0, stream>>>(
                        latent_in, d_b, d_group_tok_ids, d_o, inter_h, inter_dim, latent_dim, clamp_scale, inv_clamp);
                    k_mxfp4_pf_w2_direct_batched<16, 8><<<g2, 256, 0, stream>>>(
                        inter_h, d_b, d_group_tok_ids, d_group_weights, d_o, latent_accum, latent_dim, inter_dim);
                }
            }
            i = j;
        }
        bucket.clear();
    };
    const bool use_big_batch = nc_pf_big_batch_enabled() && nc_pf_sm60_enabled() && nc_mxfp4_is_sm60_cached() &&
                               ((latent_dim & 7) == 0) && ((inter_dim & 7) == 0) && n_batches >= 2;
    std::vector<GpuExpertGemmBatch> big_b32, big_b48, big_b64;
    if (use_big_batch) {
        big_b32.reserve((size_t)n_batches);
        big_b48.reserve((size_t)n_batches);
        big_b64.reserve((size_t)n_batches);
    }
    auto flush_big_bucket = [&](std::vector<GpuExpertGemmBatch>& bucket, int pad_m) {
        if (bucket.empty()) return;
        int dev = 0; cudaGetDevice(&dev);
        const size_t per_exp_elems = (size_t)w_elems + (size_t)pad_m * (2u * (size_t)latent_dim + (size_t)inter_dim);
        size_t max_ng = scratch_elems / std::max<size_t>(1, per_exp_elems);
        if (max_ng > 16u) max_ng = 16u;
        if (max_ng < 2u) {
            // Fall back to serial Ex32 when scratch cannot fit 2 experts
            for (const auto& b : bucket) {
                const int sub = b.count;
                const int32_t* tok_ptr = d_group_tok_ids + b.tok_offset;
                k_mxfp4_dequant_f16_coal4<<<(int)((w1_blocks * 4 + 255) / 256), 256, 0, stream>>>(
                    b.w1_packed, b.w1_scale, w_f16, w1_blocks);
                k_mxfp4_gather_bf16_to_f16<<<dim3(1, sub), 256, 0, stream>>>(
                    latent_in, tok_ptr, x_f16, sub, latent_dim);
                nc_sm60_prefill_gemm(handle, inter_dim, sub, latent_dim, w_f16, x_f16, inter_f16, false);
                const int64_t n_inter = (int64_t)sub * inter_dim;
                k_clamped_relu2_f16_inplace<<<(int)((n_inter + 511) / 512), 256, 0, stream>>>(
                    inter_f16, n_inter, clamp_scale, inv_clamp);
                if (w2_col) {
                    k_mxfp4_dequant_col_f16<<<dim3(inter_dim >> 5, latent_dim >> 8), 256, 0, stream>>>(
                        b.w2_packed, b.w2_scale, w_f16, latent_dim, inter_dim);
                    nc_sm60_prefill_gemm_col_opn(handle, latent_dim, sub, inter_dim, w_f16, inter_f16, out_f16);
                } else {
                    k_mxfp4_dequant_f16_coal4<<<(int)((w2_blocks * 4 + 255) / 256), 256, 0, stream>>>(
                        b.w2_packed, b.w2_scale, w_f16, w2_blocks);
                    nc_sm60_prefill_gemm(handle, latent_dim, sub, inter_dim, w_f16, inter_f16, out_f16, true);
                }
                k_mxfp4_scatter_add_f16_to_f32<<<dim3(1, sub), 256, 0, stream>>>(
                    out_f16, tok_ptr, d_group_weights + b.tok_offset, latent_accum, sub, latent_dim);
            }
            bucket.clear();
            return;
        }
        const float fa1 = 1.0f, fb0 = 0.0f;
        std::vector<void*> h_ptrs;
        for (size_t i = 0; i < bucket.size(); i += max_ng) {
            const int cnt = (int)std::min(max_ng, bucket.size() - i);
            GpuExpertGemmBatch* d_b = nc_pf_get_dev_batches(dev, (size_t)cnt, stream, bucket.data() + i);
            if (!d_b) break;
            __half* bw_f16 = reinterpret_cast<__half*>(scratch);
            __half* bx_f16 = bw_f16 + (size_t)cnt * w_elems;
            __half* bi_f16 = bx_f16 + (size_t)cnt * pad_m * latent_dim;
            __half* bo_f16 = bi_f16 + (size_t)cnt * pad_m * inter_dim;
            h_ptrs.resize((size_t)cnt * 4u);
            for (int g = 0; g < cnt; ++g) {
                h_ptrs[g]            = bw_f16 + (int64_t)g * w_elems;
                h_ptrs[cnt + g]      = bx_f16 + (int64_t)g * pad_m * latent_dim;
                h_ptrs[2 * cnt + g]  = bi_f16 + (int64_t)g * pad_m * inter_dim;
                h_ptrs[3 * cnt + g]  = bo_f16 + (int64_t)g * pad_m * latent_dim;
            }
            void** d_ptrs = nc_pf_get_dev_ptrs(dev, (size_t)cnt * 4u, stream, h_ptrs.data());
            if (!d_ptrs) break;
            const void** dA = const_cast<const void**>(d_ptrs);
            const void** dX = const_cast<const void**>(d_ptrs + cnt);
            void**       dI = d_ptrs + 2 * cnt;
            void**       dO = d_ptrs + 3 * cnt;
            k_mxfp4_gather_bf16_to_f16_batched<<<dim3(pad_m, cnt), 256, 0, stream>>>(
                latent_in, d_b, d_group_tok_ids, pad_m, bx_f16, latent_dim);
            k_mxfp4_dequant_f16_coal4_batched<<<dim3((int)((w1_blocks * 4 + 255) / 256), cnt), 256, 0, stream>>>(
                d_b, bw_f16, w1_blocks, 0);
            static const bool pf_big_w1_16f = [] {
                const char* v = std::getenv("STRATA_NC_PF_BIG_W1_16F");
                return v ? (std::atoi(v) != 0) : true;
            }();
            if (pf_big_w1_16f) {
                const __half ha1 = __float2half(1.0f), hb0 = __float2half(0.0f);
                if (cublasGemmBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, inter_dim, pad_m, latent_dim, &ha1,
                                        dA, CUDA_R_16F, latent_dim, dX, CUDA_R_16F, latent_dim, &hb0,
                                        dI, CUDA_R_16F, inter_dim, cnt, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                    cublasGemmBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, inter_dim, pad_m, latent_dim, &fa1,
                                        dA, CUDA_R_16F, latent_dim, dX, CUDA_R_16F, latent_dim, &fb0,
                                        dI, CUDA_R_16F, inter_dim, cnt, CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
                }
            } else {
                cublasGemmBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, inter_dim, pad_m, latent_dim, &fa1,
                                    dA, CUDA_R_16F, latent_dim, dX, CUDA_R_16F, latent_dim, &fb0,
                                    dI, CUDA_R_16F, inter_dim, cnt, CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
            }
            static const bool pf_big_w2_16f = [] {
                const char* v = std::getenv("STRATA_NC_PF_BIG_W2_16F");
                return v ? (std::atoi(v) != 0) : false; // off until KL-checked in A/B
            }();
            const int64_t n_inter = (int64_t)cnt * pad_m * inter_dim;
            k_clamped_relu2_f16_inplace<<<(int)((n_inter + 511) / 512), 256, 0, stream>>>(
                bi_f16, n_inter, clamp_scale, inv_clamp, pf_big_w2_16f ? (1.0f / 16.0f) : 1.0f);
            const cublasOperation_t w2_op = w2_col ? CUBLAS_OP_N : CUBLAS_OP_T;
            const int w2_lda = w2_col ? latent_dim : inter_dim;
            if (w2_col) {
                k_mxfp4_dequant_col_f16_batched<<<dim3(inter_dim >> 5, latent_dim >> 8, cnt), 256, 0, stream>>>(
                    d_b, bw_f16, latent_dim, inter_dim);
            } else {
                k_mxfp4_dequant_f16_coal4_batched<<<dim3((int)((w2_blocks * 4 + 255) / 256), cnt), 256, 0, stream>>>(
                    d_b, bw_f16, w2_blocks, 1);
            }
            if (pf_big_w2_16f) {
                const __half ha16 = __float2half(16.0f), hb0 = __float2half(0.0f);
                const float fa16 = 16.0f;
                if (cublasGemmBatchedEx(handle, w2_op, CUBLAS_OP_N, latent_dim, pad_m, inter_dim, &ha16,
                                        dA, CUDA_R_16F, w2_lda, const_cast<const void**>(dI), CUDA_R_16F, inter_dim, &hb0,
                                        dO, CUDA_R_16F, latent_dim, cnt, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                    cublasGemmBatchedEx(handle, w2_op, CUBLAS_OP_N, latent_dim, pad_m, inter_dim, &fa16,
                                        dA, CUDA_R_16F, w2_lda, const_cast<const void**>(dI), CUDA_R_16F, inter_dim, &fb0,
                                        dO, CUDA_R_16F, latent_dim, cnt, CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
                }
            } else {
                cublasGemmBatchedEx(handle, w2_op, CUBLAS_OP_N, latent_dim, pad_m, inter_dim, &fa1,
                                    dA, CUDA_R_16F, w2_lda, const_cast<const void**>(dI), CUDA_R_16F, inter_dim, &fb0,
                                    dO, CUDA_R_16F, latent_dim, cnt, CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
            }
            k_mxfp4_scatter_add_f16_to_f32_batched<<<dim3(pad_m, cnt), 256, 0, stream>>>(
                bo_f16, d_b, d_group_tok_ids, d_group_weights, pad_m, latent_accum, latent_dim);
        }
        bucket.clear();
    };
    auto flush_small = [&]() {
        flush_bucket(small_b4, 4);
        flush_bucket(small_b8, 8);
        flush_bucket(small_b12, 12);
        flush_bucket(small_b16, 16);
        if (use_big_batch) {
            flush_big_bucket(big_b32, 32);
            flush_big_bucket(big_b48, 48);
            flush_big_bucket(big_b64, 64);
        }
    };
    for (int bi = 0; bi < n_batches; ++bi) {
        const auto& b = h_batches[bi];
        if (b.count <= 0) continue;
        // Direct R2 pure-HFMA2 beats cuBLAS across sub=1..16 (1.46x-1.65x over #12, ~2.2x-4.4x over cuBLAS!)
        if (try_direct && b.count <= 4) {
            small_b4.push_back(b);
            continue;
        }
        if (try_direct && b.count <= 8) {
            small_b8.push_back(b);
            continue;
        }
        if (try_direct && b.count <= 12) {
            small_b12.push_back(b);
            continue;
        }
        if (try_direct && b.count <= 16 && (use_direct_r2 || n_batches >= 2)) {
            small_b16.push_back(b);
            continue;
        }
        // sub=17..24: split into (<=16) + (<=8) on direct R2 h2acc (110-126 us vs 153-174 us cuBLAS!)
        if (use_direct_r2 && b.count <= 24) {
            GpuExpertGemmBatch b1 = b; b1.count = 16;
            GpuExpertGemmBatch b2 = b; b2.tok_offset += 16; b2.count = b.count - 16;
            small_b16.push_back(b1);
            small_b8.push_back(b2);
            continue;
        }
        if (use_big_batch && b.count <= 32) { big_b32.push_back(b); continue; }
        if (use_big_batch && b.count <= 48) { big_b48.push_back(b); continue; }
        if (use_big_batch && b.count <= 64) { big_b64.push_back(b); continue; }
        for (int off = 0; off < b.count; off += max_sub) {
            const int sub = std::min(max_sub, b.count - off);
            const int32_t* tok_ptr = d_group_tok_ids + b.tok_offset + off;
            const bool use_pf_sm60 = nc_pf_sm60_enabled() && nc_mxfp4_is_sm60_cached();
            if (use_pf_sm60) {
                k_mxfp4_dequant_f16_coal4<<<(int)((w1_blocks * 4 + 255) / 256), 256, 0, stream>>>(
                    b.w1_packed, b.w1_scale, w_f16, w1_blocks);
            } else {
                k_mxfp4_dequant_f16<<<(int)((w1_blocks + 255) / 256), 256, 0, stream>>>(
                    b.w1_packed, b.w1_scale, w_f16, w1_blocks);
            }
            k_mxfp4_gather_bf16_to_f16<<<dim3(1, sub), 256, 0, stream>>>(
                latent_in, tok_ptr, x_f16, sub, latent_dim);
            if (use_pf_sm60) {
                nc_sm60_prefill_gemm(handle, inter_dim, sub, latent_dim, w_f16, x_f16, inter_f16, false);
            } else {
                cublasHgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, inter_dim, sub, latent_dim, &ha1,
                            w_f16, latent_dim, x_f16, latent_dim, &hb0, inter_f16, inter_dim);
            }
            const int64_t n_inter = (int64_t)sub * inter_dim;
            k_clamped_relu2_f16_inplace<<<(int)((n_inter + 511) / 512), 256, 0, stream>>>(
                inter_f16, n_inter, clamp_scale, inv_clamp);
            if (w2_col) {
                k_mxfp4_dequant_col_f16<<<dim3(inter_dim >> 5, latent_dim >> 8), 256, 0, stream>>>(
                    b.w2_packed, b.w2_scale, w_f16, latent_dim, inter_dim);
                nc_sm60_prefill_gemm_col_opn(handle, latent_dim, sub, inter_dim, w_f16, inter_f16, out_f16);
            } else if (use_pf_sm60) {
                k_mxfp4_dequant_f16_coal4<<<(int)((w2_blocks * 4 + 255) / 256), 256, 0, stream>>>(
                    b.w2_packed, b.w2_scale, w_f16, w2_blocks);
                nc_sm60_prefill_gemm(handle, latent_dim, sub, inter_dim, w_f16, inter_f16, out_f16, true);
            } else {
                k_mxfp4_dequant_f16<<<(int)((w2_blocks + 255) / 256), 256, 0, stream>>>(
                    b.w2_packed, b.w2_scale, w_f16, w2_blocks);
                cublasHgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, latent_dim, sub, inter_dim, &ha1,
                            w_f16, inter_dim, inter_f16, inter_dim, &hb0, out_f16, latent_dim);
            }
            k_mxfp4_scatter_add_f16_to_f32<<<dim3(1, sub), 256, 0, stream>>>(
                out_f16, tok_ptr, d_group_weights + b.tok_offset + off, latent_accum, sub, latent_dim);
        }
    }
    if (try_direct) flush_small();
}

// ============================================================================
// 6c. Native CUDA Strata S_K (S4_K / S3_K / S2_K) fwht64 + Q8_1_G64 + STRATA_DP4A
//     Bit-compatible with engine/src/quant/sk_codecs.cpp for Flash-422B!
// ============================================================================
__global__ void k_fwht64_quant_q8_1(const float* __restrict__ x,
                                    NcBlockQ8_1_G64* __restrict__ out,
                                    int n_blocks_total) {
    // 1 warp (32 lanes) per 64-element block (2 elements per lane: v0 = idx, v1 = idx + 32)
    const int blk  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n_blocks_total) return;

    const float* xb = x + (int64_t)blk * 64;
    float v0 = xb[lane];
    float v1 = xb[lane + 32];

    // Stage 0..4 (stride 1, 2, 4, 8, 16) within each half [0..31] and [32..63]
    #pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, stride);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, stride);
        bool hi = (lane & stride) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    // Stage 5 (stride 32 between v0 and v1) + normalize by 1/sqrt(64) = 0.125
    float t0 = (v0 + v1) * 0.125f;
    float t1 = (v0 - v1) * 0.125f;

    float amax = warp_reduce_max(fmaxf(fabsf(t0), fabsf(t1)));
    const bool live = (amax >= 1e-30f);
    const float d = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = live ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(t0 * inv_d)));
    int q1 = max(-127, min(127, __float2int_rn(t1 * inv_d)));

    float s_part = (float)(q0 + q1) * d;
    float s_tot  = warp_reduce_sum(s_part);

    NcBlockQ8_1_G64& dst = out[blk];
    dst.qs[lane]      = static_cast<int8_t>(q0);
    dst.qs[lane + 32] = static_cast<int8_t>(q1);
    if (lane == 0) {
        dst.d = d;
        dst.s = s_tot;
    }
}

void nc_fwht64_quant_q8_1_gpu(const float* x, NcBlockQ8_1_G64* out, int T, int K, cudaStream_t stream) {
    int n_blocks = T * (K >> 6);
    int warps_per_blk = 4;
    int grid = (n_blocks + warps_per_blk - 1) / warps_per_blk;
    k_fwht64_quant_q8_1<<<grid, 128, 0, stream>>>(x, out, n_blocks);
}

template <int SK_BITS>
__global__ void k_sk_gemv_dp4a(const uint8_t* __restrict__ weights,
                               const NcBlockQ8_1_G64* __restrict__ x_q8,
                               float* __restrict__ out,
                               int nrows, int ncols) {
    const int row  = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= nrows) return;

    constexpr int SB_BYTES = (SK_BITS == 4) ? 134 : (SK_BITS == 3 ? 102 : 70);
    constexpr float HALF_OFF = (SK_BITS == 4) ? 7.5f : (SK_BITS == 3 ? 3.5f : 1.5f);

    const int n_sb = ncols >> 8; // / 256
    const uint8_t* row_ptr = weights + (int64_t)row * n_sb * SB_BYTES;

    const int g    = lane >> 3;        // 0..3 sub-group of 64 weights
    const int in_g = (lane & 7) << 3;  // 0,8,..,56 within sub-group (8 weights per lane)
    float acc = 0.0f;

    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + s * SB_BYTES;
        __half D_h;
        memcpy(&D_h, blk, 2);
        const float D = __half2float(D_h);
        const uint8_t* u  = blk + 2;
        const uint8_t* pl = blk + 6;

        const NcBlockQ8_1_G64& xb = x_q8[s * 4 + g];
        const float eff = D * ((float)u[g] * (1.0f / 255.0f));

        int w4_0 = 0, w4_1 = 0;
        if constexpr (SK_BITS == 4) {
            const int bo = g * 32 + (in_g >> 1);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1], b2 = pl[bo + 2], b3 = pl[bo + 3];
            w4_0 = (int)(b0 & 0x0F) | ((int)(b0 >> 4) << 8) | ((int)(b1 & 0x0F) << 16) | ((int)(b1 >> 4) << 24);
            w4_1 = (int)(b2 & 0x0F) | ((int)(b2 >> 4) << 8) | ((int)(b3 & 0x0F) << 16) | ((int)(b3 >> 4) << 24);
        } else if constexpr (SK_BITS == 2) {
            const int bo = g * 16 + (in_g >> 2);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1];
            w4_0 = (int)(b0 & 3) | ((int)((b0 >> 2) & 3) << 8) | ((int)((b0 >> 4) & 3) << 16) | ((int)(b0 >> 6) << 24);
            w4_1 = (int)(b1 & 3) | ((int)((b1 >> 2) & 3) << 8) | ((int)((b1 >> 4) & 3) << 16) | ((int)(b1 >> 6) << 24);
        } else {
            // S3_K: 64 bytes low 2 bits + 32 bytes high 1 bit
            const int bo = g * 16 + (in_g >> 2);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1];
            uint8_t hb = pl[64 + g * 8 + (in_g >> 3)];
            w4_0 = (int)((b0 & 3)        | (((hb >> 0) & 1) << 2))
                 | ((int)(((b0 >> 2) & 3) | (((hb >> 1) & 1) << 2)) << 8)
                 | ((int)(((b0 >> 4) & 3) | (((hb >> 2) & 1) << 2)) << 16)
                 | ((int)((b0 >> 6)       | (((hb >> 3) & 1) << 2)) << 24);
            w4_1 = (int)((b1 & 3)        | (((hb >> 4) & 1) << 2))
                 | ((int)(((b1 >> 2) & 3) | (((hb >> 5) & 1) << 2)) << 8)
                 | ((int)(((b1 >> 4) & 3) | (((hb >> 6) & 1) << 2)) << 16)
                 | ((int)((b1 >> 6)       | (((hb >> 7) & 1) << 2)) << 24);
        }

        int x4_0, x4_1;
        memcpy(&x4_0, xb.qs + in_g + 0, 4);
        memcpy(&x4_1, xb.qs + in_g + 4, 4);
        int isum = STRATA_DP4A(w4_0, x4_0, 0);
        isum     = STRATA_DP4A(w4_1, x4_1, isum);

        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
        if ((lane & 7) == 0) {
            acc += eff * (xb.d * (float)isum - HALF_OFF * xb.s);
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (lane == 0) out[row] = acc;
}

void nc_sk_gemv_gpu(const uint8_t* weights, int sk_bits,
                    const NcBlockQ8_1_G64* x_q8, float* out,
                    int nrows, int ncols, cudaStream_t stream) {
    int blocks = (nrows + 3) / 4;
    if (sk_bits == 4)      k_sk_gemv_dp4a<4><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
    else if (sk_bits == 3) k_sk_gemv_dp4a<3><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
    else                   k_sk_gemv_dp4a<2><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
}

// ============================================================================
// 7. Fast GPU Argmax + Warp-Aggregated Min-P Filter over FP32 logits [V=262144]
// ============================================================================
static constexpr int kArgmaxBlocks = 112; // 2 CTAs/SM across all 56 P100 SMs

template <bool USE_F4, bool SINGLE_KERNEL>
__global__ void k_argmax_f32_p1_t(const float* __restrict__ logits, int V,
                                  float* __restrict__ blk_val, int32_t* __restrict__ blk_idx,
                                  int32_t* __restrict__ d_done,
                                  int32_t* __restrict__ out_id, float* __restrict__ out_val,
                                  int32_t* __restrict__ zero_cnt,
                                  NcSamplePack* __restrict__ pack) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    if constexpr (USE_F4) {
        const int V4 = V >> 2;
        const float4* __restrict__ l4 = reinterpret_cast<const float4*>(logits);
        for (int i = gid; i < V4; i += stride) {
            const float4 v4 = l4[i];
            const int base = i << 2;
            if (v4.x > bv) { bv = v4.x; bi = base; }
            if (v4.y > bv) { bv = v4.y; bi = base + 1; }
            if (v4.z > bv) { bv = v4.z; bi = base + 2; }
            if (v4.w > bv) { bv = v4.w; bi = base + 3; }
        }
        for (int i = (V4 << 2) + gid; i < V; i += stride) {
            const float v = logits[i];
            if (v > bv) { bv = v; bi = i; }
        }
    } else {
        for (int i = gid; i < V; i += stride) {
            const float v = logits[i];
            if (v > bv) { bv = v; bi = i; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if constexpr (SINGLE_KERNEL) {
            int is_last = 0;
            if (lane == 0) {
                blk_val[blockIdx.x] = wv;
                blk_idx[blockIdx.x] = wi;
                __threadfence();
                is_last = (atomicAdd(d_done, 1) == (int)gridDim.x - 1) ? 1 : 0;
            }
            is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
            if (is_last) {
                float fv = -FLT_MAX;
                int32_t fi = 0;
                for (int i = lane; i < (int)gridDim.x; i += 32) {
                    const float ov = __ldcg(&blk_val[i]);
                    const int32_t oi = __ldcg(&blk_idx[i]);
                    if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, off);
                    int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, fi, off);
                    if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
                }
                if (lane == 0) {
                    *d_done = 0;
                    *out_id = fi;
                    *out_val = fv;
                    if (zero_cnt) *zero_cnt = 0;
                    if (pack) {
                        pack->cnt = 0;
                        pack->max_id = fi;
                        pack->max_v = fv;
                        pack->pad = 0;
                    }
                }
            }
        } else {
            if (lane == 0) { blk_val[blockIdx.x] = wv; blk_idx[blockIdx.x] = wi; }
        }
    }
}

__global__ void k_argmax_f32_p2(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
                                int n, int32_t* __restrict__ out_id, float* __restrict__ out_val,
                                int32_t* __restrict__ zero_cnt, NcSamplePack* __restrict__ pack) {
    const int tid = threadIdx.x;
    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = tid; i < n; i += 32) {
        const float ov = blk_val[i];
        const int32_t oi = blk_idx[i];
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (tid == 0) {
        *out_id = bi;
        *out_val = bv;
        if (zero_cnt) *zero_cnt = 0;
        if (pack) {
            pack->cnt = 0;
            pack->max_id = bi;
            pack->max_v = bv;
            pack->pad = 0;
        }
    }
}

void nc_argmax_f32(const float* logits, int V, int32_t* d_out_id, float* d_out_val,
                   cudaStream_t stream, int32_t* d_zero_cnt,
                   NcSamplePack* d_pack, int32_t* d_done) {
    const int blocks = kArgmaxBlocks;
    const bool use_f4 = (((uintptr_t)logits & 15u) == 0u) && (V >= 4);
    if (d_done != nullptr) {
        if (use_f4) {
            k_argmax_f32_p1_t<true, true><<<blocks, 256, 0, stream>>>(
                logits, V, d_out_val + 1, d_out_id + 1, d_done, d_out_id, d_out_val, d_zero_cnt, d_pack);
        } else {
            k_argmax_f32_p1_t<false, true><<<blocks, 256, 0, stream>>>(
                logits, V, d_out_val + 1, d_out_id + 1, d_done, d_out_id, d_out_val, d_zero_cnt, d_pack);
        }
        return;
    }
    if (use_f4) {
        k_argmax_f32_p1_t<true, false><<<blocks, 256, 0, stream>>>(
            logits, V, d_out_val + 1, d_out_id + 1, nullptr, nullptr, nullptr, nullptr, nullptr);
    } else {
        k_argmax_f32_p1_t<false, false><<<blocks, 256, 0, stream>>>(
            logits, V, d_out_val + 1, d_out_id + 1, nullptr, nullptr, nullptr, nullptr, nullptr);
    }
    k_argmax_f32_p2<<<1, 32, 0, stream>>>(d_out_val + 1, d_out_id + 1, blocks, d_out_id, d_out_val, d_zero_cnt, d_pack);
}

__global__ void k_filter_logits_minp_f32(const float* __restrict__ logits, int V,
                                         const float* __restrict__ d_max_val, float delta_cut,
                                         int32_t* __restrict__ d_cand_ids,
                                         float* __restrict__ d_cand_vals,
                                         int32_t* __restrict__ d_cand_cnt,
                                         int max_cands) {
    const float thresh = d_max_val[0] + delta_cut;
    const int lane = threadIdx.x & 31;
    const unsigned int lane_mask_lt = (1u << lane) - 1u;
    const int stride = gridDim.x * blockDim.x;
    for (int base = blockIdx.x * blockDim.x; base < V; base += stride) {
        const int i = base + threadIdx.x;
        float v = 0.0f;
        bool keep = false;
        if (i < V) {
            v = logits[i];
            keep = (v >= thresh);
        }
        const unsigned int mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask != 0u) {
            int base_idx = 0;
            if (lane == 0) base_idx = atomicAdd(d_cand_cnt, __popc(mask));
            base_idx = __shfl_sync(0xFFFFFFFFu, base_idx, 0);
            if (keep) {
                const int idx = base_idx + __popc(mask & lane_mask_lt);
                if (idx < max_cands) {
                    d_cand_ids[idx] = i;
                    d_cand_vals[idx] = v;
                }
            }
        }
    }
}

void nc_filter_logits_minp_f32(const float* logits, int V,
                               const float* d_max_val, float delta_cut,
                               int32_t* d_cand_ids, float* d_cand_vals,
                               int32_t* d_cand_cnt, int max_cands,
                               cudaStream_t stream, bool skip_zero_cnt) {
    if (!skip_zero_cnt) cudaMemsetAsync(d_cand_cnt, 0, sizeof(int32_t), stream);
    k_filter_logits_minp_f32<<<kArgmaxBlocks, 256, 0, stream>>>(
        logits, V, d_max_val, delta_cut, d_cand_ids, d_cand_vals, d_cand_cnt, max_cands);
}

template <bool USE_F4>
__global__ void k_filter_logits_minp_pack_f32(const float* __restrict__ logits, int V,
                                              float delta_cut,
                                              NcSamplePack* __restrict__ pack,
                                              int32_t* __restrict__ d_ovf_ids,
                                              float* __restrict__ d_ovf_vals,
                                              int max_cands) {
    const float thresh = pack->max_v + delta_cut;
    const int lane = threadIdx.x & 31;
    const unsigned int lane_mask_lt = (1u << lane) - 1u;
    const int stride = gridDim.x * blockDim.x;
    if constexpr (USE_F4) {
        const int V4 = V >> 2;
        const float4* __restrict__ l4 = reinterpret_cast<const float4*>(logits);
        for (int base = blockIdx.x * blockDim.x; base < V4; base += stride) {
            const int i4 = base + threadIdx.x;
            float4 v4 = make_float4(-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX);
            bool k0 = false, k1 = false, k2 = false, k3 = false;
            if (i4 < V4) {
                v4 = l4[i4];
                k0 = (v4.x >= thresh);
                k1 = (v4.y >= thresh);
                k2 = (v4.z >= thresh);
                k3 = (v4.w >= thresh);
            }
            const unsigned int m0 = __ballot_sync(0xFFFFFFFFu, k0);
            const unsigned int m1 = __ballot_sync(0xFFFFFFFFu, k1);
            const unsigned int m2 = __ballot_sync(0xFFFFFFFFu, k2);
            const unsigned int m3 = __ballot_sync(0xFFFFFFFFu, k3);
            const int c0 = __popc(m0), c1 = __popc(m1), c2 = __popc(m2), c3 = __popc(m3);
            const int tot = c0 + c1 + c2 + c3;
            if (tot > 0) {
                int base_idx = 0;
                if (lane == 0) base_idx = atomicAdd(&pack->cnt, tot);
                base_idx = __shfl_sync(0xFFFFFFFFu, base_idx, 0);
                const int b = i4 << 2;
                if (k0) {
                    const int idx = base_idx + __popc(m0 & lane_mask_lt);
                    if (idx < NC_SAMPLE_PACK_PREFETCH) { pack->ids[idx] = b; pack->vals[idx] = v4.x; }
                    else if (idx < max_cands) { d_ovf_ids[idx - NC_SAMPLE_PACK_PREFETCH] = b; d_ovf_vals[idx - NC_SAMPLE_PACK_PREFETCH] = v4.x; }
                }
                if (k1) {
                    const int idx = base_idx + c0 + __popc(m1 & lane_mask_lt);
                    if (idx < NC_SAMPLE_PACK_PREFETCH) { pack->ids[idx] = b + 1; pack->vals[idx] = v4.y; }
                    else if (idx < max_cands) { d_ovf_ids[idx - NC_SAMPLE_PACK_PREFETCH] = b + 1; d_ovf_vals[idx - NC_SAMPLE_PACK_PREFETCH] = v4.y; }
                }
                if (k2) {
                    const int idx = base_idx + c0 + c1 + __popc(m2 & lane_mask_lt);
                    if (idx < NC_SAMPLE_PACK_PREFETCH) { pack->ids[idx] = b + 2; pack->vals[idx] = v4.z; }
                    else if (idx < max_cands) { d_ovf_ids[idx - NC_SAMPLE_PACK_PREFETCH] = b + 2; d_ovf_vals[idx - NC_SAMPLE_PACK_PREFETCH] = v4.z; }
                }
                if (k3) {
                    const int idx = base_idx + c0 + c1 + c2 + __popc(m3 & lane_mask_lt);
                    if (idx < NC_SAMPLE_PACK_PREFETCH) { pack->ids[idx] = b + 3; pack->vals[idx] = v4.w; }
                    else if (idx < max_cands) { d_ovf_ids[idx - NC_SAMPLE_PACK_PREFETCH] = b + 3; d_ovf_vals[idx - NC_SAMPLE_PACK_PREFETCH] = v4.w; }
                }
            }
        }
        if (blockIdx.x == 0 && (V & 3) != 0 && threadIdx.x < 32) {
            const int i = (V4 << 2) + threadIdx.x;
            float v = 0.0f;
            bool keep = false;
            if (i < V) { v = logits[i]; keep = (v >= thresh); }
            const unsigned int mask = __ballot_sync(0xFFFFFFFFu, keep);
            if (mask != 0u) {
                int base_idx = 0;
                if (lane == 0) base_idx = atomicAdd(&pack->cnt, __popc(mask));
                base_idx = __shfl_sync(0xFFFFFFFFu, base_idx, 0);
                if (keep) {
                    const int idx = base_idx + __popc(mask & lane_mask_lt);
                    if (idx < NC_SAMPLE_PACK_PREFETCH) { pack->ids[idx] = i; pack->vals[idx] = v; }
                    else if (idx < max_cands) { d_ovf_ids[idx - NC_SAMPLE_PACK_PREFETCH] = i; d_ovf_vals[idx - NC_SAMPLE_PACK_PREFETCH] = v; }
                }
            }
        }
    } else {
        for (int base = blockIdx.x * blockDim.x; base < V; base += stride) {
            const int i = base + threadIdx.x;
            float v = 0.0f;
            bool keep = false;
            if (i < V) { v = logits[i]; keep = (v >= thresh); }
            const unsigned int mask = __ballot_sync(0xFFFFFFFFu, keep);
            if (mask != 0u) {
                int base_idx = 0;
                if (lane == 0) base_idx = atomicAdd(&pack->cnt, __popc(mask));
                base_idx = __shfl_sync(0xFFFFFFFFu, base_idx, 0);
                if (keep) {
                    const int idx = base_idx + __popc(mask & lane_mask_lt);
                    if (idx < NC_SAMPLE_PACK_PREFETCH) { pack->ids[idx] = i; pack->vals[idx] = v; }
                    else if (idx < max_cands) { d_ovf_ids[idx - NC_SAMPLE_PACK_PREFETCH] = i; d_ovf_vals[idx - NC_SAMPLE_PACK_PREFETCH] = v; }
                }
            }
        }
    }
}

void nc_filter_logits_minp_pack_f32(const float* logits, int V,
                                    float delta_cut, NcSamplePack* d_pack,
                                    int32_t* d_ovf_ids, float* d_ovf_vals,
                                    int max_cands, cudaStream_t stream) {
    const bool use_f4 = (((uintptr_t)logits & 15u) == 0u) && (V >= 4);
    if (use_f4) {
        k_filter_logits_minp_pack_f32<true><<<kArgmaxBlocks, 256, 0, stream>>>(
            logits, V, delta_cut, d_pack, d_ovf_ids, d_ovf_vals, max_cands);
    } else {
        k_filter_logits_minp_pack_f32<false><<<kArgmaxBlocks, 256, 0, stream>>>(
            logits, V, delta_cut, d_pack, d_ovf_ids, d_ovf_vals, max_cands);
    }
}

// ---- Asymmetric Peer Experts Direct Hardware Signaling (PTX system-scope release/acquire + bounded timeout) ----
__device__ __forceinline__ void nc_st_release_sys_u32(uint32_t* ptr, uint32_t val) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence_system();
    atomicExch_system(ptr, val);
#endif
}

__device__ __forceinline__ uint32_t nc_ld_acquire_sys_u32(const volatile uint32_t* ptr) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    uint32_t v = *ptr;
    __threadfence_system();
    return v;
#endif
}

__device__ __forceinline__ uint64_t nc_globaltimer_ns() {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#else
    return 0ULL;
#endif
}

__global__ void __launch_bounds__(256, 4) k_peer_copy_and_signal(
    const float* __restrict__ src,
    float* __restrict__ dst_mapped,
    int n_floats,
    int* __restrict__ d_blocks_finished,
    uint32_t* __restrict__ d_flag_dev,
    uint32_t val) {

    const int n4 = n_floats >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    float4* dst4 = reinterpret_cast<float4*>(dst_mapped);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < n4; i += stride) {
        dst4[i] = src4[i];
    }
    const int tail_start = n4 << 2;
    for (int i = tail_start + tid; i < n_floats; i += stride) {
        dst_mapped[i] = src[i];
    }

    __syncthreads();
    __shared__ bool is_last_block;
    if (threadIdx.x == 0) {
        __threadfence_system();
        int ticket = atomicAdd_system(d_blocks_finished, 1);
        is_last_block = (ticket == (int)gridDim.x - 1);
    }
    __syncthreads();
    if (is_last_block && threadIdx.x == 0) {
        nc_st_release_sys_u32(reinterpret_cast<uint32_t*>(d_blocks_finished), 0u);
        __threadfence_system();
        nc_st_release_sys_u32(d_flag_dev, val);
    }
}

__global__ void __launch_bounds__(1, 1) k_wait_flag_ge(
    const volatile uint32_t* __restrict__ d_flag_dev,
    uint32_t want_val,
    const volatile uint32_t* __restrict__ d_abort_dev,
    uint64_t timeout_ns,
    uint32_t* __restrict__ d_timed_out) {
    const uint64_t t0 = nc_globaltimer_ns();
    uint64_t iters = 0;
    constexpr uint64_t kMaxSpinIters = 100000000ULL;
    while (nc_ld_acquire_sys_u32(d_flag_dev) < want_val) {
        if (d_abort_dev && nc_ld_acquire_sys_u32(d_abort_dev) != 0u) {
            if (d_timed_out) nc_st_release_sys_u32(d_timed_out, 2u);
            return;
        }
        if (timeout_ns > 0ULL) {
            const uint64_t now = nc_globaltimer_ns();
            if ((now >= t0 && (now - t0) >= timeout_ns) || (++iters >= kMaxSpinIters)) {
                if (d_timed_out) nc_st_release_sys_u32(d_timed_out, 1u);
                return;
            }
        }
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __nanosleep(64);
#endif
    }
    __threadfence_system();
}

void nc_peer_copy_and_signal(const float* src, float* dst_mapped, int n_floats,
                             int* d_blocks_finished, uint32_t* d_flag_dev, uint32_t val,
                             cudaStream_t stream) {
    const int n4 = n_floats >> 2;
    const int work = (n4 > 0) ? n4 : n_floats;
    int blocks = (work + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 32) blocks = 32;
    k_peer_copy_and_signal<<<blocks, 256, 0, stream>>>(
        src, dst_mapped, n_floats, d_blocks_finished, d_flag_dev, val);
}

void nc_wait_flag_ge(const volatile uint32_t* d_flag_dev, uint32_t want_val, cudaStream_t stream,
                     const volatile uint32_t* d_abort_dev, uint64_t timeout_ns, uint32_t* d_timed_out) {
    k_wait_flag_ge<<<1, 1, 0, stream>>>(d_flag_dev, want_val, d_abort_dev, timeout_ns, d_timed_out);
}


__global__ void __launch_bounds__(1, 1)
k_ring_doorbell_u32(uint32_t* __restrict__ d_flag_dev, uint32_t val) {
    __threadfence_system();
    nc_st_release_sys_u32(d_flag_dev, val);
}

// 1-CTA (256 thr) CAN_MAP_HOST doorbell spin (400-cycle clock64 backoff + timeout/abort kill-switch)
// fused with zero-copy float4 PCIe load + accum add + zero + RMSNorm -> BF16 (+ optional Q8_1 act_img).
__global__ void __launch_bounds__(256)
k_wait_add_rmsnorm_f32_to_bf16_zero(
    const volatile uint32_t* __restrict__ d_done_flag, uint32_t want_val,
    const volatile uint32_t* __restrict__ d_abort_dev, uint64_t timeout_ns,
    uint32_t* __restrict__ d_timed_out,
    float* __restrict__ accum, const float* __restrict__ d_mapped_cpu_out,
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out,
    int T, int H, float eps, uint8_t* __restrict__ out_act_q8, size_t dsz) {
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    __shared__ uint32_t s_status;
    __shared__ float s_warp[8];
    __shared__ float s_x[1024];

    if (tid == 0) {
        uint32_t st = 0u;
        if (d_done_flag != nullptr) {
            const uint64_t t0 = nc_globaltimer_ns();
            uint64_t iters = 0;
            constexpr uint64_t kMaxSpinIters = 50000000ULL;
            while (nc_ld_acquire_sys_u32(d_done_flag) < want_val) {
                if (d_abort_dev && nc_ld_acquire_sys_u32(d_abort_dev) != 0u) {
                    st = 2u;
                    break;
                }
                if (timeout_ns > 0ULL) {
                    const uint64_t now = nc_globaltimer_ns();
                    if ((now >= t0 && (now - t0) >= timeout_ns) || (++iters >= kMaxSpinIters)) {
                        st = 1u;
                        break;
                    }
                }
                // 400-cycle clock64() backoff keeps PCIe polling ~12 MB/s (0.1% bus load, <1.5 us wake).
                const uint64_t c0 = clock64();
                while ((uint64_t)(clock64() - c0) < 400ULL) {}
            }
            if (st == 0u) {
                __threadfence_system();
            } else if (d_timed_out != nullptr) {
                nc_st_release_sys_u32(d_timed_out, st);
            }
        }
        s_status = st;
    }
    __syncthreads();

    const bool ok_add = (s_status == 0u && d_mapped_cpu_out != nullptr);
    const int H4 = H >> 2;
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const int64_t base4 = (int64_t)t * H4;
        const int64_t base = (int64_t)t * H;
        float4* acc4 = reinterpret_cast<float4*>(accum) + base4;
        const float4* map4 = ok_add ? (reinterpret_cast<const float4*>(d_mapped_cpu_out) + base4) : nullptr;
        float sumsq = 0.0f;
        #pragma unroll 1
        for (int h4 = tid; h4 < H4; h4 += 256) {
            float4 v = acc4[h4];
            if (map4 != nullptr) {
                const float4 mv = map4[h4];
                v.x += mv.x; v.y += mv.y; v.z += mv.z; v.w += mv.w;
            }
            acc4[h4] = z4;
            const int h0 = h4 << 2;
            s_x[h0 + 0] = v.x; s_x[h0 + 1] = v.y; s_x[h0 + 2] = v.z; s_x[h0 + 3] = v.w;
            sumsq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sumsq))));
        }
        sumsq = warp_reduce_sum(sumsq);
        if (lane == 0) s_warp[wid] = sumsq;
        __syncthreads();
        float tot = (tid < 8) ? s_warp[tid] : 0.0f;
        if (wid == 0) tot = warp_reduce_sum(tot);
        if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
        __syncthreads();
        const float inv_rms = s_warp[0];
        __nv_bfloat16* dst = out + base;
        #pragma unroll 1
        for (int h = tid; h < H; h += 256) {
            const __nv_bfloat16 ob = nc_f32_to_bf16_dev(s_x[h] * inv_rms * nc_bf16_to_f32_dev(__ldg(w + h)));
            dst[h] = ob;
            if (out_act_q8 != nullptr && t == 0) {
                d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31, out_act_q8, H, dsz);
            }
        }
        if (t + 1 < T) __syncthreads();
    }
}

void nc_wait_add_rmsnorm_f32_to_bf16_zero(
    const volatile uint32_t* d_done_flag, uint32_t want_val,
    const volatile uint32_t* d_abort_dev, uint64_t timeout_ns, uint32_t* d_timed_out,
    float* accum, const float* d_mapped_cpu_out,
    const __nv_bfloat16* w, __nv_bfloat16* out,
    int T, int H, float eps, cudaStream_t stream,
    uint8_t* out_act_q8) {
    if (T <= 0) return;
    if (H > 1024 || (H & 3) != 0) {
        if (d_done_flag != nullptr) {
            k_wait_flag_ge<<<1, 1, 0, stream>>>(d_done_flag, want_val, d_abort_dev, timeout_ns, d_timed_out);
        }
        nc_add_rmsnorm_f32_to_bf16_zero(accum, d_mapped_cpu_out, w, out, T, H, eps, stream, out_act_q8);
        return;
    }
    const bool fuse_q8 = (out_act_q8 != nullptr && T == 1 && (H & 31) == 0);
    k_wait_add_rmsnorm_f32_to_bf16_zero<<<1, 256, 0, stream>>>(
        d_done_flag, want_val, d_abort_dev, timeout_ns, d_timed_out,
        accum, d_mapped_cpu_out, w, out, T, H, eps,
        fuse_q8 ? out_act_q8 : nullptr, fuse_q8 ? nc_act_img_dsz(H) : 0);
}

void nc_ring_doorbell_u32(uint32_t* d_flag_dev, uint32_t val, cudaStream_t stream) {
    k_ring_doorbell_u32<<<1, 1, 0, stream>>>(d_flag_dev, val);
}

// Pure-GPU hot MoE packet builder (M5N_MIRROR): reads d_topk_ids/wts + mirrored d_exp_to_slot,
// packs unique hot experts into GpuExpertGroup[max_groups], pads unused entries with count=0,
// and optionally rings d_doorbell_req so the CPU cold-expert thread wakes directly from GPU.
__global__ void __launch_bounds__(256, 1)
k_moe_build_hot_pkt_and_doorbell(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    const int32_t* __restrict__ exp_to_slot,
    const uint8_t* __restrict__ pool_base,
    size_t slab_bytes, size_t off_w1s, size_t off_w2p, size_t off_w2s,
    int n_tasks, int K, int max_groups,
    GpuExpertGroup* __restrict__ d_groups,
    int32_t* __restrict__ d_group_tok_ids,
    float* __restrict__ d_group_weights,
    int32_t* __restrict__ d_n_hot_groups,
    uint32_t* __restrict__ d_doorbell_req, uint32_t req_val) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        int ng = 0;
        int tok_off = 0;
        for (int idx = 0; idx < n_tasks; ++idx) {
            const int e = topk_ids[idx];
            if (e < 0) continue;
            const int sl = exp_to_slot[e];
            if (sl < 0) continue;
            // Check if expert e already started a group
            int g_found = -1;
            const uint8_t* base = pool_base + (size_t)sl * slab_bytes;
            for (int g = 0; g < ng; ++g) {
                if (d_groups[g].w1_packed == base) { g_found = g; break; }
            }
            if (g_found < 0) {
                if (ng >= max_groups) continue;
                g_found = ng++;
                GpuExpertGroup grp;
                grp.w1_packed = base;
                grp.w1_scale  = base + off_w1s;
                grp.w2_packed = base + off_w2p;
                grp.w2_scale  = base + off_w2s;
                grp.tok_offset = tok_off;
                grp.count = 0;
                d_groups[g_found] = grp;
            }
            // Shift tail if inserting into earlier group (tiny n_tasks <= 48)
            const int ins = d_groups[g_found].tok_offset + d_groups[g_found].count;
            for (int p = tok_off; p > ins; --p) {
                d_group_tok_ids[p] = d_group_tok_ids[p - 1];
                d_group_weights[p] = d_group_weights[p - 1];
            }
            for (int g = g_found + 1; g < ng; ++g) d_groups[g].tok_offset++;
            d_group_tok_ids[ins] = idx / K;
            d_group_weights[ins] = topk_wts[idx];
            d_groups[g_found].count++;
            tok_off++;
        }
        for (int g = ng; g < max_groups; ++g) {
            GpuExpertGroup z{};
            z.count = 0;
            d_groups[g] = z;
        }
        if (d_n_hot_groups) *d_n_hot_groups = ng;
        if (d_doorbell_req) {
            __threadfence_system();
            nc_st_release_sys_u32(d_doorbell_req, req_val);
        }
    }
}

void nc_moe_build_hot_pkt_and_doorbell(
    const int32_t* d_topk_ids, const float* d_topk_wts,
    const int32_t* d_exp_to_slot, const uint8_t* d_pool_base,
    size_t slab_bytes, size_t off_w1s, size_t off_w2p, size_t off_w2s,
    int T, int K, int max_groups,
    GpuExpertGroup* d_groups, int32_t* d_group_tok_ids, float* d_group_weights,
    int32_t* d_n_hot_groups,
    uint32_t* d_doorbell_req, uint32_t req_val,
    cudaStream_t stream) {
    if (T <= 0 || K <= 0 || max_groups <= 0) return;
    k_moe_build_hot_pkt_and_doorbell<<<1, 256, 0, stream>>>(
        d_topk_ids, d_topk_wts, d_exp_to_slot, d_pool_base,
        slab_bytes, off_w1s, off_w2p, off_w2s,
        T * K, K, max_groups,
        d_groups, d_group_tok_ids, d_group_weights,
        d_n_hot_groups, d_doorbell_req, req_val);
}


// ============================================================================
// R5 Phase 1: Lossless (KL=0.000) Hybrid GDP+DSA Tree Verification Kernels
// ============================================================================
__device__ __forceinline__ uint32_t d_pack_fork_nibbles_from_u64(uint64_t bytes8) {
    uint32_t p = 0u;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int v = (int)(int8_t)((bytes8 >> (t * 8)) & 0xFFu);
        const uint32_t enc = (v >= 0 && v < 2) ? (uint32_t)(v + 1) : 0u;
        p |= enc << (t * 4);
    }
    return p;
}

__device__ __forceinline__ void d_gdp_split6_conv1d_silu_qkv_tree_body(
    const __nv_bfloat16* __restrict__ fused, int total_d,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w, int dq,
    __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w, int dk,
    __nv_bfloat16* __restrict__ v_out, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w, int dv,
    __nv_bfloat16* __restrict__ g_out, int dg,
    __nv_bfloat16* __restrict__ d_out, int dd,
    __nv_bfloat16* __restrict__ b_out, int db,
    int T, uint32_t fl_packed, uint32_t fs_packed,
    __nv_bfloat16* __restrict__ q_hist, __nv_bfloat16* __restrict__ k_hist, __nv_bfloat16* __restrict__ v_hist) {
    const int g = blockIdx.x * 64 + threadIdx.x;
    if (g >= total_d) return;
    const int qkv = dq + dk + dv;
    if (g >= qkv) {
        int r = g - qkv;
        if (r < dg) {
            #pragma unroll 1
            for (int t = 0; t < T; ++t) g_out[(int64_t)t * dg + r] = fused[(int64_t)t * total_d + g];
        } else if (r < dg + dd) {
            r -= dg;
            #pragma unroll 1
            for (int t = 0; t < T; ++t) d_out[(int64_t)t * dd + r] = fused[(int64_t)t * total_d + g];
        } else {
            r -= dg + dd;
            #pragma unroll 1
            for (int t = 0; t < T; ++t) b_out[(int64_t)t * db + r] = fused[(int64_t)t * total_d + g];
        }
        return;
    }
    const __nv_bfloat16* conv_w;
    __nv_bfloat16 *out, *conv_state, *conv_hist;
    int c, C;
    if (g < dq) {
        out = q_out; conv_state = q_st; conv_w = q_w; conv_hist = q_hist; c = g; C = dq;
    } else if (g < dq + dk) {
        out = k_out; conv_state = k_st; conv_w = k_w; conv_hist = k_hist; c = g - dq; C = dk;
    } else {
        out = v_out; conv_state = v_st; conv_w = v_w; conv_hist = v_hist; c = g - dq - dk; C = dv;
    }
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(conv_w + (int64_t)c * 4));
    const float2 w01 = nc_bf162_to_f32x2_dev(wv.x);
    const float2 w23 = nc_bf162_to_f32x2_dev(wv.y);
    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    uint16_t b0 = *reinterpret_cast<const uint16_t*>(st);
    uint16_t b1 = *reinterpret_cast<const uint16_t*>(st + 1);
    uint16_t b2 = *reinterpret_cast<const uint16_t*>(st + 2);
    // 2 on-chip scalar register fork slots (0 local spills, 0 HBM2 re-reads!)
    uint16_t fb0_0 = 0, fb0_1 = 0, fb1_0 = 0, fb1_1 = 0, fb2_0 = 0, fb2_1 = 0;
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const int fl = (int)((fl_packed >> (t * 4)) & 0xFu) - 1;
        if (t > 0 && fl >= 0 && fl < 2) {
            b0 = (fl == 0) ? fb0_0 : fb0_1;
            b1 = (fl == 0) ? fb1_0 : fb1_1;
            b2 = (fl == 0) ? fb2_0 : fb2_1;
        }
        const float s0 = __uint_as_float((uint32_t)b0 << 16);
        const float s1 = __uint_as_float((uint32_t)b1 << 16);
        const float s2 = __uint_as_float((uint32_t)b2 << 16);
        const uint16_t bx = *reinterpret_cast<const uint16_t*>(fused + (int64_t)t * total_d + g);
        const float x = __uint_as_float((uint32_t)bx << 16);
        const float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, x * w23.y)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        b0 = b1; b1 = b2; b2 = bx;
        const int fs = (int)((fs_packed >> (t * 4)) & 0xFu) - 1;
        if (fs == 0) { fb0_0 = b0; fb1_0 = b1; fb2_0 = b2; }
        else if (fs == 1) { fb0_1 = b0; fb1_1 = b1; fb2_1 = b2; }
        if (t < T - 1 && conv_hist != nullptr) {
            uint16_t* ht = reinterpret_cast<uint16_t*>(conv_hist + ((int64_t)t * C + c) * 3);
            ht[0] = b0; ht[1] = b1; ht[2] = b2;
        }
    }
    uint16_t* sto = reinterpret_cast<uint16_t*>(st);
    sto[0] = b0; sto[1] = b1; sto[2] = b2;
}

__global__ void __launch_bounds__(64)
k_gdp_split6_conv1d_silu_qkv_tree(
    const __nv_bfloat16* __restrict__ fused, int total_d,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w, int dq,
    __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w, int dk,
    __nv_bfloat16* __restrict__ v_out, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w, int dv,
    __nv_bfloat16* __restrict__ g_out, int dg,
    __nv_bfloat16* __restrict__ d_out, int dd,
    __nv_bfloat16* __restrict__ b_out, int db,
    int T, uint32_t fl_packed, uint32_t fs_packed,
    __nv_bfloat16* __restrict__ q_hist, __nv_bfloat16* __restrict__ k_hist, __nv_bfloat16* __restrict__ v_hist) {
    d_gdp_split6_conv1d_silu_qkv_tree_body(
        fused, total_d, q_out, q_st, q_w, dq, k_out, k_st, k_w, dk, v_out, v_st, v_w, dv,
        g_out, dg, d_out, dd, b_out, db, T, fl_packed, fs_packed, q_hist, k_hist, v_hist);
}

__global__ void __launch_bounds__(64)
k_gdp_split6_conv1d_silu_qkv_tree_ptr(
    const __nv_bfloat16* __restrict__ fused, int total_d,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w, int dq,
    __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w, int dk,
    __nv_bfloat16* __restrict__ v_out, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w, int dv,
    __nv_bfloat16* __restrict__ g_out, int dg,
    __nv_bfloat16* __restrict__ d_out, int dd,
    __nv_bfloat16* __restrict__ b_out, int db,
    int T, const NcTreeMeta* __restrict__ d_meta,
    __nv_bfloat16* __restrict__ q_hist, __nv_bfloat16* __restrict__ k_hist, __nv_bfloat16* __restrict__ v_hist) {
    const uint32_t fs_p = d_pack_fork_nibbles_from_u64(__ldg(reinterpret_cast<const uint64_t*>(&d_meta->fork_save[0])));
    const uint32_t fl_p = d_pack_fork_nibbles_from_u64(__ldg(reinterpret_cast<const uint64_t*>(&d_meta->fork_load[0])));
    d_gdp_split6_conv1d_silu_qkv_tree_body(
        fused, total_d, q_out, q_st, q_w, dq, k_out, k_st, k_w, dk, v_out, v_st, v_w, dv,
        g_out, dg, d_out, dd, b_out, db, T, fl_p, fs_p, q_hist, k_hist, v_hist);
}

void nc_gdp_split6_conv1d_silu_qkv_tree_ptr(
    const __nv_bfloat16* fused, int total_d,
    __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
    __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
    __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
    __nv_bfloat16* g_out, int dg,
    __nv_bfloat16* d_out, int dd,
    __nv_bfloat16* b_out, int db,
    int T, const NcTreeMeta* d_meta,
    __nv_bfloat16* q_hist, __nv_bfloat16* k_hist, __nv_bfloat16* v_hist,
    cudaStream_t stream) {
    if (T <= 0 || total_d <= 0 || !d_meta) return;
    k_gdp_split6_conv1d_silu_qkv_tree_ptr<<<(total_d + 63) / 64, 64, 0, stream>>>(
        fused, total_d, q_out, q_st, q_w, dq, k_out, k_st, k_w, dk, v_out, v_st, v_w, dv,
        g_out, dg, d_out, dd, b_out, db, T, d_meta, q_hist, k_hist, v_hist);
}

void nc_gdp_split6_conv1d_silu_qkv_tree(
    const __nv_bfloat16* fused, int total_d,
    __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
    __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
    __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
    __nv_bfloat16* g_out, int dg,
    __nv_bfloat16* d_out, int dd,
    __nv_bfloat16* b_out, int db,
    int T, NcTreeMeta meta,
    __nv_bfloat16* q_hist, __nv_bfloat16* k_hist, __nv_bfloat16* v_hist,
    cudaStream_t stream) {
    if (T <= 0 || total_d <= 0) return;
    uint32_t fl_p = 0u, fs_p = 0u;
    for (int t = 0; t < 8; ++t) {
        const int fl = (meta.fork_load[t] >= 0 && meta.fork_load[t] < 2) ? (meta.fork_load[t] + 1) : 0;
        const int fs = (meta.fork_save[t] >= 0 && meta.fork_save[t] < 2) ? (meta.fork_save[t] + 1) : 0;
        fl_p |= ((uint32_t)fl) << (t * 4);
        fs_p |= ((uint32_t)fs) << (t * 4);
    }
    k_gdp_split6_conv1d_silu_qkv_tree<<<(total_d + 63) / 64, 64, 0, stream>>>(
        fused, total_d, q_out, q_st, q_w, dq, k_out, k_st, k_w, dk, v_out, v_st, v_w, dv,
        g_out, dg, d_out, dd, b_out, db, T, fl_p, fs_p, q_hist, k_hist, v_hist);
}

__device__ __forceinline__ void d_gdp_recurrence_128x8_tree_body(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out,
    int T, int H, int n_hh, float decay_lower_bound,
    uint32_t fl_packed, uint32_t fs_packed, float* __restrict__ ssm_hist,
    bool neg_exp_a_prebaked, bool hh_outer) {
    const int h       = blockIdx.x;
    const int dv_base = blockIdx.y * 8;
    const int dk      = threadIdx.x; // 0..127
    const int lane    = dk & 31;
    const int wid     = dk >> 5;     // 0..3

    __shared__ float s_red[8][4];
    __shared__ float s_norm[4];
    __shared__ float s_v[8];
    // 2 thread-private fork slots: 8 KiB/CTA, 0 bank conflicts, 4 CTAs/SM fit in 64 KiB!
    __shared__ float s_fork[2][8][128];

    float* head_state = ssm_state + (int64_t)h * 64 * 128;
    float s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s[r] = head_state[(int64_t)(dv_base + r) * 128 + dk];
    }

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const int fl = (int)((fl_packed >> (t * 4)) & 0xFu) - 1;
        if (t > 0 && fl >= 0 && fl < 2) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) s[r] = s_fork[fl][r][dk];
        }
        float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + bias_h;
        float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
        float decay_f = expf(g_log);
        #pragma unroll
        for (int r = 0; r < 8; ++r) s[r] *= decay_f;

        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * n_hh + hh) * H + h)
                : ((((int64_t)t * H + h) * n_hh) + hh);
            float kv_val = nc_bf16_to_f32_dev(k[kh_idx * 128 + dk]);
            float ksq = warp_reduce_sum(kv_val * kv_val);
            if (lane == 0) s_norm[wid] = ksq;
            if (dk < 8) {
                s_v[dk] = nc_bf16_to_f32_dev(v[kh_idx * 64 + dv_base + dk]);
            }
            __syncthreads();
            float k_hat = kv_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f);

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float p = warp_reduce_sum(s[r] * k_hat);
                if (lane == 0) s_red[r][wid] = p;
            }
            __syncthreads();

            float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float kv_mem = s_red[r][0] + s_red[r][1] + s_red[r][2] + s_red[r][3];
                float delta  = (s_v[r] - kv_mem) * beta_f;
                s[r] = fmaf(delta, k_hat, s[r]);
            }
            __syncthreads();
        }

        float q_val = nc_bf16_to_f32_dev(q[((int64_t)t * H + h) * 128 + dk]);
        float qsq = warp_reduce_sum(q_val * q_val);
        if (lane == 0) s_norm[wid] = qsq;
        __syncthreads();
        float q_hat = q_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f) * q_scale;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float p = warp_reduce_sum(s[r] * q_hat);
            if (lane == 0) s_red[r][wid] = p;
        }
        __syncthreads();
        if (dk < 8) {
            float o_val = s_red[dk][0] + s_red[dk][1] + s_red[dk][2] + s_red[dk][3];
            out[((int64_t)t * H + h) * 64 + dv_base + dk] = nc_f32_to_bf16_dev(o_val);
        }
        const int fs = (int)((fs_packed >> (t * 4)) & 0xFu) - 1;
        if (fs >= 0 && fs < 2) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) s_fork[fs][r][dk] = s[r];
        }
        if (t < T - 1 && ssm_hist != nullptr) {
            float* hist_h = ssm_hist + ((int64_t)t * H + h) * 64 * 128;
            #pragma unroll
            for (int r = 0; r < 8; ++r) hist_h[(int64_t)(dv_base + r) * 128 + dk] = s[r];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        head_state[(int64_t)(dv_base + r) * 128 + dk] = s[r];
    }
}

__global__ void __launch_bounds__(128, 4)
k_gdp_recurrence_128x8_tree(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out,
    int T, int H, int n_hh, float decay_lower_bound,
    uint32_t fl_packed, uint32_t fs_packed, float* __restrict__ ssm_hist,
    bool neg_exp_a_prebaked, bool hh_outer) {
    d_gdp_recurrence_128x8_tree_body(
        q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out,
        T, H, n_hh, decay_lower_bound, fl_packed, fs_packed, ssm_hist,
        neg_exp_a_prebaked, hh_outer);
}

__global__ void __launch_bounds__(128, 4)
k_gdp_recurrence_128x8_tree_ptr(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out,
    int T, int H, int n_hh, float decay_lower_bound,
    const NcTreeMeta* __restrict__ d_meta, float* __restrict__ ssm_hist,
    bool neg_exp_a_prebaked, bool hh_outer) {
    const uint32_t fs_p = d_pack_fork_nibbles_from_u64(__ldg(reinterpret_cast<const uint64_t*>(&d_meta->fork_save[0])));
    const uint32_t fl_p = d_pack_fork_nibbles_from_u64(__ldg(reinterpret_cast<const uint64_t*>(&d_meta->fork_load[0])));
    d_gdp_recurrence_128x8_tree_body(
        q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out,
        T, H, n_hh, decay_lower_bound, fl_p, fs_p, ssm_hist,
        neg_exp_a_prebaked, hh_outer);
}

void nc_gdp_recurrence_128x8_tree_ptr(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
    const float* A_log, const float* dt_bias,
    float* ssm_state, __nv_bfloat16* out,
    int T, int H, int n_hh, float decay_lower_bound,
    const NcTreeMeta* d_meta, float* ssm_hist,
    bool neg_exp_a_prebaked, bool hh_outer, cudaStream_t stream) {
    if (T <= 0 || H <= 0 || !d_meta) return;
    dim3 grid(H, 8);
    k_gdp_recurrence_128x8_tree_ptr<<<grid, 128, 0, stream>>>(
        q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out,
        T, H, n_hh, decay_lower_bound, d_meta, ssm_hist, neg_exp_a_prebaked, hh_outer);
}

void nc_gdp_recurrence_128x8_tree(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
    const float* A_log, const float* dt_bias,
    float* ssm_state, __nv_bfloat16* out,
    int T, int H, int n_hh, float decay_lower_bound,
    NcTreeMeta meta, float* ssm_hist,
    bool neg_exp_a_prebaked, bool hh_outer, cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    dim3 grid(H, 8);
    uint32_t fl_p = 0u, fs_p = 0u;
    for (int t = 0; t < 8; ++t) {
        const int fl = (meta.fork_load[t] >= 0 && meta.fork_load[t] < 2) ? (meta.fork_load[t] + 1) : 0;
        const int fs = (meta.fork_save[t] >= 0 && meta.fork_save[t] < 2) ? (meta.fork_save[t] + 1) : 0;
        fl_p |= ((uint32_t)fl) << (t * 4);
        fs_p |= ((uint32_t)fs) << (t * 4);
    }
    k_gdp_recurrence_128x8_tree<<<grid, 128, 0, stream>>>(
        q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out,
        T, H, n_hh, decay_lower_bound, fl_p, fs_p, ssm_hist, neg_exp_a_prebaked, hh_outer);
}

__global__ void __launch_bounds__(256)
k_gdp_tree_commit(const NcGdpCommitPtrs* __restrict__ ptrs, int winner,
                  int ssm_f4, int q_b16, int k_b16, int v_b16) {
    const NcGdpCommitPtrs p = ptrs[blockIdx.x];
    const int tid = threadIdx.x;
    if (p.ssm != nullptr && p.ssm_hist != nullptr) {
        const float4* src = reinterpret_cast<const float4*>(p.ssm_hist) + (int64_t)winner * ssm_f4;
        float4* dst = reinterpret_cast<float4*>(p.ssm);
        for (int i = tid; i < ssm_f4; i += 256) dst[i] = __ldg(src + i);
    }
    if (p.q_c != nullptr && p.q_h != nullptr) {
        const uint16_t* sq = reinterpret_cast<const uint16_t*>(p.q_h) + (int64_t)winner * q_b16;
        uint16_t* dq = reinterpret_cast<uint16_t*>(p.q_c);
        for (int i = tid; i < q_b16; i += 256) dq[i] = __ldg(sq + i);
    }
    if (p.k_c != nullptr && p.k_h != nullptr) {
        const uint16_t* sk = reinterpret_cast<const uint16_t*>(p.k_h) + (int64_t)winner * k_b16;
        uint16_t* dk = reinterpret_cast<uint16_t*>(p.k_c);
        for (int i = tid; i < k_b16; i += 256) dk[i] = __ldg(sk + i);
    }
    if (p.v_c != nullptr && p.v_h != nullptr) {
        const uint16_t* sv = reinterpret_cast<const uint16_t*>(p.v_h) + (int64_t)winner * v_b16;
        uint16_t* dv = reinterpret_cast<uint16_t*>(p.v_c);
        for (int i = tid; i < v_b16; i += 256) dv[i] = __ldg(sv + i);
    }
}

void nc_gdp_tree_commit(
    const NcGdpCommitPtrs* d_ptrs, int n_layers,
    int winner, int T, int H, int dk, int dv,
    int dq, int dk_conv, int dv_conv,
    cudaStream_t stream) {
    if (d_ptrs == nullptr || n_layers <= 0 || winner < 0 || winner >= T - 1) return;
    const int ssm_f4 = (H * dv * dk) >> 2;
    k_gdp_tree_commit<<<n_layers, 256, 0, stream>>>(
        d_ptrs, winner, ssm_f4, dq * 3, dk_conv * 3, dv_conv * 3);
}

template <int MT>
__device__ __forceinline__ void d_dsa_indexer_scores_vec_multi_tree_body(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ scores,
    int pos_start, int score_stride, int idx_heads,
    float w_scale, uint64_t tree_mask_packed, bool idx_k_fp16 = false) {
    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int slane = tid & 15;
    __shared__ uint4 s_q[MT][8][16];
    __shared__ float s_w[MT][8];
    const int nq_vecs = idx_heads * 16;
    #pragma unroll
    for (int t = 0; t < MT; ++t) {
        const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
        const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;
        if (tid < nq_vecs) {
            const int h = tid >> 4, v = tid & 15;
            s_q[t][h][v] = __ldg(reinterpret_cast<const uint4*>(q_tok + (int64_t)h * 128) + v);
        }
        if (tid < idx_heads) s_w[t][tid] = nc_bf16_to_f32_dev(w_tok[tid]) * w_scale;
    }
    __syncthreads();
    const int j = blockIdx.x * 8 + hw;
    const bool valid_any = (j <= pos_start + MT - 1);
    const uint4 kb = valid_any
        ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)j * 128) + slane)
        : make_uint4(0u, 0u, 0u, 0u);
    const float2 k01 = nc_ik2_to_f32x2_dev(kb.x, idx_k_fp16), k23 = nc_ik2_to_f32x2_dev(kb.y, idx_k_fp16);
    const float2 k45 = nc_ik2_to_f32x2_dev(kb.z, idx_k_fp16), k67 = nc_ik2_to_f32x2_dev(kb.w, idx_k_fp16);
    float total[MT];
    #pragma unroll
    for (int t = 0; t < MT; ++t) total[t] = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        #pragma unroll
        for (int t = 0; t < MT; ++t) {
            const uint4 qb = s_q[t][h][slane];
            const float2 q01 = nc_bf162_to_f32x2_dev(qb.x), q23 = nc_bf162_to_f32x2_dev(qb.y);
            const float2 q45 = nc_bf162_to_f32x2_dev(qb.z), q67 = nc_bf162_to_f32x2_dev(qb.w);
            float dot = q01.x * k01.x + q01.y * k01.y + q23.x * k23.x + q23.y * k23.y
                      + q45.x * k45.x + q45.y * k45.y + q67.x * k67.x + q67.y * k67.y;
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            if (slane == 0) total[t] = fmaf(s_w[t][h], fmaxf(0.0f, dot), total[t]);
        }
    }
    if (slane == 0 && j < score_stride) {
        #pragma unroll
        for (int t = 0; t < MT; ++t) {
            const uint8_t mt = (uint8_t)((tree_mask_packed >> (t * 8)) & 0xFFu);
            const bool vis = (j < pos_start) || ((j - pos_start) < MT && ((mt >> (j - pos_start)) & 1u));
            scores[(int64_t)t * score_stride + j] = vis ? total[t] : -FLT_MAX;
        }
    }
}

template <int MT>
__global__ void __launch_bounds__(128, 4)
k_dsa_indexer_scores_vec_multi_tree(const __nv_bfloat16* __restrict__ q_idx,
                                    const __nv_bfloat16* __restrict__ w_idx,
                                    const __nv_bfloat16* __restrict__ idx_k_cache,
                                    float* __restrict__ scores,
                                    int pos_start, int score_stride, int idx_heads,
                                    float w_scale, uint64_t tree_mask_packed, bool idx_k_fp16 = false) {
    d_dsa_indexer_scores_vec_multi_tree_body<MT>(
        q_idx, w_idx, idx_k_cache, scores, pos_start, score_stride, idx_heads, w_scale, tree_mask_packed, idx_k_fp16);
}

template <int MT>
__global__ void __launch_bounds__(128, 4)
k_dsa_indexer_scores_vec_multi_tree_ptr(const __nv_bfloat16* __restrict__ q_idx,
                                        const __nv_bfloat16* __restrict__ w_idx,
                                        const __nv_bfloat16* __restrict__ idx_k_cache,
                                        float* __restrict__ scores,
                                        const NcDsaMeta* __restrict__ d_meta, int idx_heads,
                                        float w_scale, bool idx_k_fp16 = false) {
    const int pos_start = __ldg(&d_meta->pos_start);
    const int score_stride = __ldg(&d_meta->score_stride);
    const uint64_t mask = __ldg(&d_meta->tree_mask_packed);
    d_dsa_indexer_scores_vec_multi_tree_body<MT>(
        q_idx, w_idx, idx_k_cache, scores, pos_start, score_stride, idx_heads, w_scale, mask, idx_k_fp16);
}

template <int MT, int WPB, int IH>
__device__ __forceinline__ void d_dsa_idx_scores_h2_8lane_pers_tree_body(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ scores,
    int pos_start, int score_stride, float w_scale,
    uint64_t tree_mask_packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    constexpr int KEYS_PER_STEP = WPB * 4;
    const int tid = threadIdx.x, hw = tid >> 3, slane = tid & 7;
    __shared__ __half2 s_q[MT][IH][8][8];
    __shared__ float   s_w[MT][IH];
    for (int i = tid; i < MT * IH * 16; i += WPB * 32) {
        int t = i / (IH * 16), rem = i - t * (IH * 16), h = rem >> 4, v = rem & 15;
        uint4 qb = __ldg(reinterpret_cast<const uint4*>(q_idx + (int64_t)(t * IH + h) * 128) + v);
        float2 f0 = nc_bf162_to_f32x2_dev(qb.x), f1 = nc_bf162_to_f32x2_dev(qb.y);
        float2 f2 = nc_bf162_to_f32x2_dev(qb.z), f3 = nc_bf162_to_f32x2_dev(qb.w);
        int sl = v & 7, p = (v >> 3) * 4;
        s_q[t][h][p + 0][sl] = __floats2half2_rn(f0.x, f0.y);
        s_q[t][h][p + 1][sl] = __floats2half2_rn(f1.x, f1.y);
        s_q[t][h][p + 2][sl] = __floats2half2_rn(f2.x, f2.y);
        s_q[t][h][p + 3][sl] = __floats2half2_rn(f3.x, f3.y);
    }
    if (tid < MT * IH) {
        int t = tid / IH, h = tid - t * IH;
        s_w[t][h] = nc_bf16_to_f32_dev(w_idx[t * IH + h]) * w_scale;
    }
    __syncthreads();
    const int max_j = pos_start + MT;
    const int stride = gridDim.x * KEYS_PER_STEP;
    for (int j0 = blockIdx.x * KEYS_PER_STEP; j0 < max_j; j0 += stride) {
        const int j = j0 + hw;
        if (j >= max_j) break;
        const uint4* kp = reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)j * 128);
        uint4 kb0 = __ldg(kp + slane);
        uint4 kb1 = __ldg(kp + slane + 8);
        __half2 kh[8];
        float2 a0 = nc_bf162_to_f32x2_dev(kb0.x), a1 = nc_bf162_to_f32x2_dev(kb0.y);
        float2 a2 = nc_bf162_to_f32x2_dev(kb0.z), a3 = nc_bf162_to_f32x2_dev(kb0.w);
        float2 b0 = nc_bf162_to_f32x2_dev(kb1.x), b1 = nc_bf162_to_f32x2_dev(kb1.y);
        float2 b2 = nc_bf162_to_f32x2_dev(kb1.z), b3 = nc_bf162_to_f32x2_dev(kb1.w);
        kh[0] = __floats2half2_rn(a0.x, a0.y); kh[1] = __floats2half2_rn(a1.x, a1.y);
        kh[2] = __floats2half2_rn(a2.x, a2.y); kh[3] = __floats2half2_rn(a3.x, a3.y);
        kh[4] = __floats2half2_rn(b0.x, b0.y); kh[5] = __floats2half2_rn(b1.x, b1.y);
        kh[6] = __floats2half2_rn(b2.x, b2.y); kh[7] = __floats2half2_rn(b3.x, b3.y);
        float total[MT];
        #pragma unroll
        for (int t = 0; t < MT; ++t) total[t] = 0.0f;
        #pragma unroll
        for (int h = 0; h < IH; ++h) {
            #pragma unroll
            for (int t = 0; t < MT; ++t) {
                __half2 a = __hmul2(s_q[t][h][0][slane], kh[0]);
                #pragma unroll
                for (int u = 1; u < 8; ++u) a = __hfma2(s_q[t][h][u][slane], kh[u], a);
                float2 af = __half22float2(a);
                float dot = af.x + af.y;
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                if (slane == 0) total[t] = fmaf(s_w[t][h], fmaxf(0.0f, dot), total[t]);
            }
        }
        if (slane == 0 && j < score_stride) {
            #pragma unroll
            for (int t = 0; t < MT; ++t) {
                const uint8_t mt = (uint8_t)((tree_mask_packed >> (t * 8)) & 0xFFu);
                const bool vis = (j < pos_start) || ((j - pos_start) < MT && ((mt >> (j - pos_start)) & 1u));
                scores[(int64_t)t * score_stride + j] = vis ? total[t] : -FLT_MAX;
            }
        }
    }
#endif
}

template <int MT, int WPB, int IH>
__global__ void __launch_bounds__(WPB * 32)
k_dsa_idx_scores_h2_8lane_pers_tree(const __nv_bfloat16* __restrict__ q_idx,
                                    const __nv_bfloat16* __restrict__ w_idx,
                                    const __nv_bfloat16* __restrict__ idx_k_cache,
                                    float* __restrict__ scores,
                                    int pos_start, int score_stride, float w_scale,
                                    uint64_t tree_mask_packed) {
    d_dsa_idx_scores_h2_8lane_pers_tree_body<MT, WPB, IH>(
        q_idx, w_idx, idx_k_cache, scores, pos_start, score_stride, w_scale, tree_mask_packed);
}

template <int MT, int WPB, int IH>
__global__ void __launch_bounds__(WPB * 32)
k_dsa_idx_scores_h2_8lane_pers_tree_ptr(const __nv_bfloat16* __restrict__ q_idx,
                                        const __nv_bfloat16* __restrict__ w_idx,
                                        const __nv_bfloat16* __restrict__ idx_k_cache,
                                        float* __restrict__ scores,
                                        const NcDsaMeta* __restrict__ d_meta,
                                        float w_scale) {
    const int pos_start = __ldg(&d_meta->pos_start);
    const int score_stride = __ldg(&d_meta->score_stride);
    const uint64_t mask = __ldg(&d_meta->tree_mask_packed);
    d_dsa_idx_scores_h2_8lane_pers_tree_body<MT, WPB, IH>(
        q_idx, w_idx, idx_k_cache, scores, pos_start, score_stride, w_scale, mask);
}

// Batched grid.y=T 11-bit parallel radix Top-K for long-context decode (kv_len < 65536).
// Scratch layout: [0 .. T*2048-1] g_hist, [T*2048 .. T*2048+T*4-1] g_meta, [T*2052 ..] g_cand (stride cand_stride)
__device__ __forceinline__ void d_dsa_hist11_body(const float* __restrict__ sc_t, int kv_len_t, uint32_t* __restrict__ g_hist) {
    if ((int)(blockIdx.x * blockDim.x) >= kv_len_t) return;
    __shared__ uint32_t s_hist[2048];
    for (int b = threadIdx.x; b < 2048; b += blockDim.x) s_hist[b] = 0;
    __syncthreads();
    const int stride = gridDim.x * blockDim.x;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < kv_len_t; j += stride) {
        uint32_t bin = float_to_ordered_u32(__ldg(sc_t + j)) >> 21;
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();
    for (int b = threadIdx.x; b < 2048; b += blockDim.x) {
        uint32_t c = s_hist[b];
        if (c) atomicAdd(&g_hist[b], c);
    }
}

__global__ void __launch_bounds__(256, 2)
k_dsa_hist11_y(const float* __restrict__ scores, int pos_start, int score_stride, uint32_t* __restrict__ g_hist_base) {
    const int t = blockIdx.y;
    d_dsa_hist11_body(scores + (int64_t)t * score_stride, pos_start + t + 1, g_hist_base + (size_t)t * 2048u);
}

__global__ void __launch_bounds__(256, 2)
k_dsa_hist11_y_ptr(const float* __restrict__ scores, const NcDsaMeta* __restrict__ d_meta, uint32_t* __restrict__ g_hist_base) {
    const int t = blockIdx.y;
    const int pos_start = __ldg(&d_meta->pos_start);
    const int score_stride = __ldg(&d_meta->score_stride);
    d_dsa_hist11_body(scores + (int64_t)t * score_stride, pos_start + t + 1, g_hist_base + (size_t)t * 2048u);
}

__global__ void __launch_bounds__(256, 2)
k_dsa_find_bin11_y(const uint32_t* __restrict__ g_hist_base, uint32_t* __restrict__ g_meta_base, int topk) {
    const int t = blockIdx.x;
    const uint32_t* g_hist = g_hist_base + (size_t)t * 2048u;
    uint32_t* g_meta = g_meta_base + (size_t)t * 4u;
    __shared__ uint32_t s_h[2048];
    __shared__ uint32_t s_grp[256];
    const int tid = threadIdx.x;
    const uint4* g4 = reinterpret_cast<const uint4*>(g_hist);
    uint4* s4 = reinterpret_cast<uint4*>(s_h);
    s4[tid]       = __ldg(g4 + tid);
    s4[tid + 256] = __ldg(g4 + tid + 256);
    __syncthreads();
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
        g_meta[2] = 0;
        g_meta[3] = 0;
    }
}

__device__ __forceinline__ void d_dsa_emit11_ballot_body(
    const float* __restrict__ sc_t, int kv_len_t, int topk,
    uint32_t* __restrict__ g_meta, int32_t* __restrict__ out_t, uint32_t* __restrict__ g_cand) {
    if ((int)(blockIdx.x * 256) >= kv_len_t) return;
    const uint32_t bound = g_meta[0];
    const int lane = threadIdx.x & 31;
    const int stride = gridDim.x * 256;
    for (int j0 = blockIdx.x * 256; j0 < kv_len_t; j0 += stride) {
        int j = j0 + threadIdx.x;
        bool gt = false, eq = false;
        if (j < kv_len_t) {
            uint32_t bin = float_to_ordered_u32(__ldg(sc_t + j)) >> 21;
            gt = (bin > bound); eq = (bin == bound);
        }
        uint32_t mg = __ballot_sync(0xFFFFFFFFu, gt);
        if (mg) {
            uint32_t base = 0; if (lane == 0) base = atomicAdd(&g_meta[2], __popc(mg));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (gt) { uint32_t p = base + __popc(mg & ((1u << lane) - 1u)); if ((int)p < topk) out_t[p] = j; }
        }
        uint32_t me = __ballot_sync(0xFFFFFFFFu, eq);
        if (me) {
            uint32_t base = 0; if (lane == 0) base = atomicAdd(&g_meta[3], __popc(me));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (eq) g_cand[base + __popc(me & ((1u << lane) - 1u))] = (uint32_t)j;
        }
    }
}

__global__ void __launch_bounds__(256)
k_dsa_emit11_ballot_y(const float* __restrict__ scores, int pos_start, int score_stride, int topk,
                      uint32_t* __restrict__ g_meta_base, int32_t* __restrict__ topk_out,
                      uint32_t* __restrict__ g_cand_base, int cand_stride) {
    const int t = blockIdx.y;
    d_dsa_emit11_ballot_body(scores + (int64_t)t * score_stride, pos_start + t + 1, topk,
                             g_meta_base + (size_t)t * 4u, topk_out + (int64_t)t * topk,
                             g_cand_base + (size_t)t * (size_t)cand_stride);
}

__global__ void __launch_bounds__(256)
k_dsa_emit11_ballot_y_ptr(const float* __restrict__ scores, const NcDsaMeta* __restrict__ d_meta, int topk,
                          uint32_t* __restrict__ g_meta_base, int32_t* __restrict__ topk_out,
                          uint32_t* __restrict__ g_cand_base, int cand_stride) {
    const int t = blockIdx.y;
    const int pos_start = __ldg(&d_meta->pos_start);
    const int score_stride = __ldg(&d_meta->score_stride);
    d_dsa_emit11_ballot_body(scores + (int64_t)t * score_stride, pos_start + t + 1, topk,
                             g_meta_base + (size_t)t * 4u, topk_out + (int64_t)t * topk,
                             g_cand_base + (size_t)t * (size_t)cand_stride);
}

__device__ __forceinline__ void d_dsa_finish11_body(
    const float* __restrict__ sc_t, int topk,
    uint32_t* __restrict__ g_meta, int32_t* __restrict__ out_t,
    const uint32_t* __restrict__ g_cand) {
    const int tid = threadIdx.x;
    const uint32_t bound_bin = g_meta[0];
    const uint32_t rem0      = g_meta[1];
    const uint32_t out_base  = g_meta[2];
    const uint32_t n_cand    = g_meta[3];
    if (rem0 == 0 || n_cand == 0 || (int)out_base >= topk) return;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_wcnt;

    if (tid == 0) {
        s_prefix = bound_bin << 21;
        s_rem    = rem0;
        s_wcnt   = out_base;
    }
    __syncthreads();

    #pragma unroll 1
    for (int p = 0; p < 3; ++p) {
        const int shift = 14 - p * 7;
        const uint32_t mask = ~0u << (shift + 7);
        if (tid < 128) hist[tid] = 0;
        __syncthreads();
        const uint32_t pref = s_prefix;
        for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
            uint32_t key = float_to_ordered_u32(__ldg(sc_t + g_cand[i]));
            if ((key & mask) == pref) atomicAdd(&hist[(key >> shift) & 0x7Fu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem, chosen = 0;
            for (int b = 127; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
        uint32_t j = g_cand[i];
        if (float_to_ordered_u32(__ldg(sc_t + j)) > thresh) {
            uint32_t pos = atomicAdd(&s_wcnt, 1u);
            if ((int)pos < topk) out_t[pos] = (int32_t)j;
        }
    }
    __syncthreads();
    for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
        uint32_t j = g_cand[i];
        if (float_to_ordered_u32(__ldg(sc_t + j)) == thresh) {
            uint32_t pos = atomicAdd(&s_wcnt, 1u);
            if ((int)pos < topk) out_t[pos] = (int32_t)j;
        }
    }
}

__global__ void __launch_bounds__(256)
k_dsa_finish11_y(const float* __restrict__ scores, int score_stride, int topk,
                 uint32_t* __restrict__ g_meta_base, int32_t* __restrict__ topk_out,
                 const uint32_t* __restrict__ g_cand_base, int cand_stride) {
    const int t = blockIdx.x;
    d_dsa_finish11_body(scores + (int64_t)t * score_stride, topk,
                        g_meta_base + (size_t)t * 4u, topk_out + (int64_t)t * topk,
                        g_cand_base + (size_t)t * (size_t)cand_stride);
}

__global__ void __launch_bounds__(256)
k_dsa_finish11_y_ptr(const float* __restrict__ scores, const NcDsaMeta* __restrict__ d_meta, int topk,
                     uint32_t* __restrict__ g_meta_base, int32_t* __restrict__ topk_out,
                     const uint32_t* __restrict__ g_cand_base, int cand_stride) {
    const int t = blockIdx.x;
    const int score_stride = __ldg(&d_meta->score_stride);
    d_dsa_finish11_body(scores + (int64_t)t * score_stride, topk,
                        g_meta_base + (size_t)t * 4u, topk_out + (int64_t)t * topk,
                        g_cand_base + (size_t)t * (size_t)cand_stride);
}

void nc_dsa_topk_select_only(
    const float* score_scratch, int32_t* topk_out,
    int pos_start, int T, int topk,
    cudaStream_t stream, uint32_t* topk_scratch,
    int cand_stride) {
    const int max_kv = pos_start + T;
    if (T >= 2 && T <= 6 && max_kv > 4096 && max_kv < 65536 && max_kv > topk &&
        topk_scratch != nullptr && cand_stride >= max_kv && nc_dsa_r2_enabled()) {
        uint32_t* g_hist_base = topk_scratch;
        uint32_t* g_meta_base = topk_scratch + (size_t)T * 2048u;
        uint32_t* g_cand_base = topk_scratch + (size_t)T * 2052u;
        int nb = (max_kv + 255) / 256;
        if (nb > 16) nb = 16;
        cudaMemsetAsync(g_hist_base, 0, (size_t)T * 2048u * sizeof(uint32_t), stream);
        dim3 g_bt(nb, T);
        k_dsa_hist11_y<<<g_bt, 256, 0, stream>>>(score_scratch, pos_start, max_kv, g_hist_base);
        k_dsa_find_bin11_y<<<T, 256, 0, stream>>>(g_hist_base, g_meta_base, topk);
        k_dsa_emit11_ballot_y<<<g_bt, 256, 0, stream>>>(score_scratch, pos_start, max_kv, topk, g_meta_base, topk_out, g_cand_base, cand_stride);
        k_dsa_finish11_y<<<T, 256, 0, stream>>>(score_scratch, max_kv, topk, g_meta_base, topk_out, g_cand_base, cand_stride);
        return;
    }
    if (T <= 6 && max_kv > 4096 && max_kv > topk && topk_scratch != nullptr) {
        uint32_t* g_hist = topk_scratch;
        uint32_t* g_meta = topk_scratch + 2048;
        uint32_t* g_cand = topk_scratch + 2052;
        for (int t = 0; t < T; ++t) {
            const int kv_len_t = pos_start + t + 1;
            const float* sc_t = score_scratch + (int64_t)t * max_kv;
            int32_t* out_t = topk_out + (int64_t)t * topk;
            cudaMemsetAsync(g_hist, 0, 2048 * sizeof(uint32_t), stream);
            int nb = (kv_len_t + 4095) / 4096;
            if (nb > 82) nb = 82;
            k_dsa_hist11<<<nb, 256, 0, stream>>>(sc_t, kv_len_t, g_hist);
            k_dsa_find_bin11<<<1, 256, 0, stream>>>(g_hist, g_meta, topk);
            if (nc_dsa_r2_enabled()) {
                k_dsa_emit11_ballot<<<nb, 256, 0, stream>>>(sc_t, kv_len_t, topk, g_meta, out_t, g_cand);
                if (kv_len_t >= 65536) {
                    cudaMemsetAsync(g_hist, 0, 2048 * sizeof(uint32_t), stream);
                    k_dsa_hist11_p2<<<32, 256, 0, stream>>>(sc_t, g_meta, g_cand, g_hist);
                    k_dsa_find_bin11_p2<<<1, 256, 0, stream>>>(g_hist, g_meta);
                    k_dsa_finish22_gt_ballot<<<32, 256, 0, stream>>>(sc_t, topk, g_meta, g_cand, out_t);
                    k_dsa_finish22_eq<<<1, 256, 0, stream>>>(sc_t, topk, g_meta, g_cand, out_t);
                } else {
                    k_dsa_finish11<<<1, 256, 0, stream>>>(sc_t, topk, g_meta, out_t, g_cand);
                }
            } else {
                k_dsa_emit11<<<nb, 256, 0, stream>>>(sc_t, kv_len_t, topk, g_meta, out_t, g_cand);
                k_dsa_finish11<<<1, 256, 0, stream>>>(sc_t, topk, g_meta, out_t, g_cand);
            }
        }
    } else {
        k_dsa_radix_topk<<<T, 256, 0, stream>>>(
            score_scratch, max_kv, topk_out, pos_start, topk);
    }
}

} // namespace strata::nemochonk
#include "nc_r16c_dsa_graph_262k.cuh"
namespace strata::nemochonk {
bool nc_dsa_graph_262k_enabled() noexcept { return r16c::env_dsa_graph_262k(); }
int  nc_r16c_nb_fixed_p2(int T) noexcept { return r16c::nb_fixed_p2(T); }
// P7-8b (STRATA_NC_DSA_LT_SINGLE=1, KL=0):
// Single-launch 1024-thread exact 11+11+10 order-preserving uint32_t radix Top-K replacing
// 5 CUDA ops (memset + hist11 + find_bin11 + emit11 + finish11) x 8 DSA layers = -32 ops/step!
// Zero float division, zero Inf/NaN risk, exact ascending tie-break match to k_dsa_radix_topk_ptr.
// Uses 8.4 KB SMEM, ~3-4 KB L1I (< 8 KB!), STACK:0.
__device__ __forceinline__ uint32_t lt_scan_up(uint32_t v, int lane) {
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t x = __shfl_up_sync(0xFFFFFFFFu, v, d);
        if (lane >= d) v += x;
    }
    return v;
}

__global__ void __launch_bounds__(1024, 1)
k_dsa_lt_single_ptr(const float* __restrict__ scores,
                    const NcDsaMeta* __restrict__ d_meta,
                    int32_t* __restrict__ topk_out,
                    int topk) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int pos_start = __ldg(&d_meta->pos_start);
    const int score_stride = __ldg(&d_meta->score_stride);
    const int kv_len = pos_start + t + 1;
    int32_t* out = topk_out + (int64_t)t * topk;
    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += 1024) out[i] = (i < kv_len) ? i : -1;
        return;
    }
    const float* sc = scores + (int64_t)t * score_stride;
    __shared__ uint32_t s_hb[2048];
    __shared__ uint32_t s_ws[32];
    __shared__ uint32_t s_bs, s_nd, s_fu, s_out_cnt, s_eq_cnt;

    uint32_t prefix_val = 0u;
    uint32_t prefix_mask = 0u;
    uint32_t need = (uint32_t)topk;
    bool done_full = false;

    #pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
        const int nbins = (pass == 2) ? 1024 : 2048;
        const uint32_t bmask = (uint32_t)(nbins - 1);
        for (int i = tid; i < nbins; i += 1024) s_hb[i] = 0u;
        __syncthreads();
        for (int i = tid; i < kv_len; i += 1024) {
            const uint32_t k = float_to_ordered_u32(__ldg(sc + i));
            if (pass == 0 || (k & prefix_mask) == prefix_val) {
                atomicAdd(&s_hb[(k >> shift) & bmask], 1u);
            }
        }
        __syncthreads();
        // Top-down scan over bins (2 bins/thread for 2048, 1 bin/thread for 1024)
        uint32_t c1 = 0u, c0 = 0u;
        int b1 = 0;
        if (pass < 2) {
            b1 = 2047 - 2 * tid;
            c1 = s_hb[b1];
            c0 = s_hb[b1 - 1];
        } else {
            b1 = 1023 - tid;
            c1 = s_hb[b1];
            c0 = 0u;
        }
        const uint32_t c = c1 + c0;
        const uint32_t up = lt_scan_up(c, lane);
        if (lane == 31) s_ws[wid] = up;
        __syncthreads();
        const uint32_t all = lt_scan_up(s_ws[lane], lane);
        const uint32_t before = (wid ? __shfl_sync(0xFFFFFFFFu, all, wid - 1) : 0u) + up - c;
        if (before < need && before + c >= need) {
            const bool hi = (pass == 2) || (before + c1 >= need);
            const uint32_t n = need - before - (hi ? 0u : c1);
            s_bs = (uint32_t)(hi ? b1 : (b1 - 1));
            s_nd = n;
            s_fu = (n == (hi ? c1 : c0)) ? 1u : 0u;
        }
        __syncthreads();
        prefix_val |= (s_bs << shift);
        prefix_mask |= (bmask << shift);
        need = s_nd;
        if (s_fu) { done_full = true; break; }
    }

    if (tid == 0) { s_out_cnt = 0u; s_eq_cnt = 0u; }
    __syncthreads();
    const uint32_t bound_key = prefix_val;
    const uint32_t bound_mask = prefix_mask;
    const uint32_t llt = (1u << lane) - 1u;
    const int n_tiles = (kv_len + 1023) >> 10;

    // Emit strictly-greater keys (or all >= bound_key when exact bin boundary) via warp ballot+popc
    for (int tile = 0; tile < n_tiles; ++tile) {
        const int i = (tile << 10) + tid;
        bool take = false;
        if (i < kv_len) {
            const uint32_t km = float_to_ordered_u32(__ldg(sc + i)) & bound_mask;
            take = done_full ? (km >= bound_key) : (km > bound_key);
        }
        const uint32_t bm = __ballot_sync(0xFFFFFFFFu, take);
        if (bm != 0u) {
            uint32_t base = 0u;
            if (lane == 0) base = atomicAdd(&s_out_cnt, (uint32_t)__popc(bm));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (take) {
                const uint32_t pos = base + (uint32_t)__popc(bm & llt);
                if ((int)pos < topk) out[pos] = i;
            }
        }
    }
    if (!done_full && need > 0u) {
        __syncthreads();
        const uint32_t gt_cnt = s_out_cnt;
        for (int tile = 0; tile < n_tiles; ++tile) {
            const int i = (tile << 10) + tid;
            const bool eq = (i < kv_len) && ((float_to_ordered_u32(__ldg(sc + i)) & bound_mask) == bound_key);
            const uint32_t bm = __ballot_sync(0xFFFFFFFFu, eq);
            if (bm != 0u) {
                uint32_t base = 0u;
                if (lane == 0) base = atomicAdd(&s_eq_cnt, (uint32_t)__popc(bm));
                base = __shfl_sync(0xFFFFFFFFu, base, 0);
                if (eq) {
                    const uint32_t ep = base + (uint32_t)__popc(bm & llt);
                    if (ep < need && (int)(gt_cnt + ep) < topk) out[gt_cnt + ep] = i;
                }
            }
        }
    }
}

void nc_dsa_topk_select_only_ptr(
    const float* score_scratch, int32_t* topk_out,
    const NcDsaMeta* d_meta, int T, int topk,
    cudaStream_t stream, uint32_t* topk_scratch,
    int cand_stride, bool use_long_hist, int nb_fixed,
    bool use_p2_hist) {
    static_assert(sizeof(NcDsaMeta) == sizeof(r16c::DsaMeta16), "DsaMeta16 size mismatch");
    if (T <= 0 || T > 6 || !d_meta) return;
    if (use_p2_hist && topk_scratch != nullptr && nb_fixed > 0 && cand_stride >= 65536) {
        uint32_t* g_hist_base = topk_scratch;
        uint32_t* g_meta_base = topk_scratch + (size_t)T * 2048u;
        uint32_t* g_cand_base = topk_scratch + (size_t)T * 2052u;
        const auto* dm = reinterpret_cast<const r16c::DsaMeta16*>(d_meta);
        cudaMemsetAsync(g_hist_base, 0, (size_t)T * 2048u * sizeof(uint32_t), stream);
        dim3 g_bt(nb_fixed, T);
        dim3 g_32(32, T);
        k_dsa_hist11_y_ptr<<<g_bt, 256, 0, stream>>>(score_scratch, d_meta, g_hist_base);
        r16c::k_dsa_find_bin11_y_clear<<<T, 256, 0, stream>>>(g_hist_base, g_meta_base, topk);
        r16c::k_dsa_emit11_ballot_y_ptr_cap<<<g_bt, 256, 0, stream>>>(score_scratch, dm, topk, g_meta_base, topk_out, g_cand_base, cand_stride);
        r16c::k_dsa_hist11_p2_y_ptr<<<g_32, 256, 0, stream>>>(score_scratch, dm, g_meta_base, g_cand_base, g_hist_base, cand_stride);
        r16c::k_dsa_find_bin11_p2_y<<<T, 256, 0, stream>>>(g_hist_base, g_meta_base);
        r16c::k_dsa_finish22_gt_ballot_y_ptr<<<g_32, 256, 0, stream>>>(score_scratch, dm, topk, g_meta_base, g_cand_base, topk_out, cand_stride);
        r16c::k_dsa_finish22_eq_y_ptr<<<T, 256, 0, stream>>>(score_scratch, dm, topk, g_meta_base, g_cand_base, topk_out, cand_stride);
        return;
    }
    if (use_long_hist && !use_p2_hist) {
        static const bool lt_single_on = [] {
            const char* v = std::getenv("STRATA_NC_DSA_LT_SINGLE");
            return v ? (std::atoi(v) != 0) : true;
        }();
        if (lt_single_on) {
            k_dsa_lt_single_ptr<<<T, 1024, 0, stream>>>(score_scratch, d_meta, topk_out, topk);
            return;
        }
    }
    if (use_long_hist && topk_scratch != nullptr && nb_fixed > 0) {
        uint32_t* g_hist_base = topk_scratch;
        uint32_t* g_meta_base = topk_scratch + (size_t)T * 2048u;
        uint32_t* g_cand_base = topk_scratch + (size_t)T * 2052u;
        cudaMemsetAsync(g_hist_base, 0, (size_t)T * 2048u * sizeof(uint32_t), stream);
        dim3 g_bt(nb_fixed, T);
        k_dsa_hist11_y_ptr<<<g_bt, 256, 0, stream>>>(score_scratch, d_meta, g_hist_base);
        k_dsa_find_bin11_y<<<T, 256, 0, stream>>>(g_hist_base, g_meta_base, topk);
        k_dsa_emit11_ballot_y_ptr<<<g_bt, 256, 0, stream>>>(score_scratch, d_meta, topk, g_meta_base, topk_out, g_cand_base, cand_stride);
        k_dsa_finish11_y_ptr<<<T, 256, 0, stream>>>(score_scratch, d_meta, topk, g_meta_base, topk_out, g_cand_base, cand_stride);
    } else {
        k_dsa_radix_topk_ptr<<<T, 256, 0, stream>>>(score_scratch, d_meta, topk_out, topk);
    }
}

void nc_dsa_indexer_scores_tree(
    const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
    const __nv_bfloat16* idx_k_cache, float* scores,
    int pos_start, int T, int score_stride, int idx_heads,
    float w_scale, uint64_t tree_mask_packed, cudaStream_t stream) {
    if (T <= 0 || T > 6) return;
    const int gx = (pos_start + T + 7) / 8;
    const bool use_r2 = nc_dsa_r2_enabled() && (idx_heads == 8 || idx_heads == 4) && nc_dsa_is_sm60_cached() && pos_start >= 4096;
    const int pg = ((pos_start + T + 31) / 32 < 224) ? ((pos_start + T + 31) / 32) : 224;
    const bool ik_f16 = strata::nemochonk::w4::env_idx_k_fp16();
    if (T == 1) {
        k_dsa_indexer_scores_vec_multi_tree<1><<<gx, 128, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, scores, pos_start, score_stride, idx_heads, w_scale, tree_mask_packed, ik_f16);
        return;
    }
    auto go = [&]<int MT>() {
        if (use_r2) {
            if (ik_f16) {
                if (idx_heads == 4) strata::nemochonk::w4::k_dsa_idx_scores_h2_8lane_pers_f16k<MT, 8, 4, true, false><<<pg, 256, 0, stream>>>(q_idx, w_idx, reinterpret_cast<const __half*>(idx_k_cache), scores, pos_start, score_stride, tree_mask_packed, nullptr, w_scale);
                else                strata::nemochonk::w4::k_dsa_idx_scores_h2_8lane_pers_f16k<MT, 8, 8, true, false><<<pg, 256, 0, stream>>>(q_idx, w_idx, reinterpret_cast<const __half*>(idx_k_cache), scores, pos_start, score_stride, tree_mask_packed, nullptr, w_scale);
            } else {
                if (idx_heads == 4) k_dsa_idx_scores_h2_8lane_pers_tree<MT, 8, 4><<<pg, 256, 0, stream>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, score_stride, w_scale, tree_mask_packed);
                else                k_dsa_idx_scores_h2_8lane_pers_tree<MT, 8, 8><<<pg, 256, 0, stream>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, score_stride, w_scale, tree_mask_packed);
            }
        } else {
            k_dsa_indexer_scores_vec_multi_tree<MT><<<gx, 128, 0, stream>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, score_stride, idx_heads, w_scale, tree_mask_packed, ik_f16);
        }
    };
    switch (T) {
        case 2: go.template operator()<2>(); break;
        case 3: go.template operator()<3>(); break;
        case 4: go.template operator()<4>(); break;
        case 5: go.template operator()<5>(); break;
        case 6: go.template operator()<6>(); break;
    }
}

void nc_dsa_indexer_scores_tree_ptr(
    const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
    const __nv_bfloat16* idx_k_cache, float* scores,
    const NcDsaMeta* d_meta, int T, int idx_heads,
    float w_scale, int fixed_grid, bool use_r2_pers, cudaStream_t stream) {
    if (T <= 0 || T > 6 || !d_meta || fixed_grid <= 0) return;
    const bool ik_f16 = strata::nemochonk::w4::env_idx_k_fp16();
    if (use_r2_pers && (idx_heads == 4 || idx_heads == 8) && nc_dsa_is_sm60_cached() && T >= 1) {
        auto go_p = [&]<int MT>() {
            if (ik_f16) {
                const auto* wm = reinterpret_cast<const strata::nemochonk::w4::W4DsaMeta*>(d_meta);
                if (idx_heads == 4) strata::nemochonk::w4::k_dsa_idx_scores_h2_8lane_pers_f16k<MT, 8, 4, true, true><<<fixed_grid, 256, 0, stream>>>(q_idx, w_idx, reinterpret_cast<const __half*>(idx_k_cache), scores, 0, 0, 0ull, wm, w_scale);
                else                strata::nemochonk::w4::k_dsa_idx_scores_h2_8lane_pers_f16k<MT, 8, 8, true, true><<<fixed_grid, 256, 0, stream>>>(q_idx, w_idx, reinterpret_cast<const __half*>(idx_k_cache), scores, 0, 0, 0ull, wm, w_scale);
            } else {
                if (idx_heads == 4) k_dsa_idx_scores_h2_8lane_pers_tree_ptr<MT, 8, 4><<<fixed_grid, 256, 0, stream>>>(q_idx, w_idx, idx_k_cache, scores, d_meta, w_scale);
                else                k_dsa_idx_scores_h2_8lane_pers_tree_ptr<MT, 8, 8><<<fixed_grid, 256, 0, stream>>>(q_idx, w_idx, idx_k_cache, scores, d_meta, w_scale);
            }
        };
        switch (T) {
            case 1: go_p.template operator()<1>(); break;
            case 2: go_p.template operator()<2>(); break;
            case 3: go_p.template operator()<3>(); break;
            case 4: go_p.template operator()<4>(); break;
            case 5: go_p.template operator()<5>(); break;
            case 6: go_p.template operator()<6>(); break;
        }
        return;
    }
    switch (T) {
        case 1: k_dsa_indexer_scores_vec_multi_tree_ptr<1><<<fixed_grid, 128, 0, stream>>>(q_idx, w_idx, idx_k_cache, scores, d_meta, idx_heads, w_scale, ik_f16); break;
        case 2: k_dsa_indexer_scores_vec_multi_tree_ptr<2><<<fixed_grid, 128, 0, stream>>>(q_idx, w_idx, idx_k_cache, scores, d_meta, idx_heads, w_scale, ik_f16); break;
        case 3: k_dsa_indexer_scores_vec_multi_tree_ptr<3><<<fixed_grid, 128, 0, stream>>>(q_idx, w_idx, idx_k_cache, scores, d_meta, idx_heads, w_scale, ik_f16); break;
        case 4: k_dsa_indexer_scores_vec_multi_tree_ptr<4><<<fixed_grid, 128, 0, stream>>>(q_idx, w_idx, idx_k_cache, scores, d_meta, idx_heads, w_scale, ik_f16); break;
        case 5: k_dsa_indexer_scores_vec_multi_tree_ptr<5><<<fixed_grid, 128, 0, stream>>>(q_idx, w_idx, idx_k_cache, scores, d_meta, idx_heads, w_scale, ik_f16); break;
        case 6: k_dsa_indexer_scores_vec_multi_tree_ptr<6><<<fixed_grid, 128, 0, stream>>>(q_idx, w_idx, idx_k_cache, scores, d_meta, idx_heads, w_scale, ik_f16); break;
    }
}

template <int TILE, int HPW>
__device__ __forceinline__ void d_mqa_attn_mqa16_r2_tree_body(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ sparse_idx,
    int topk,
    __nv_bfloat16* __restrict__ direct_out,
    float* __restrict__ partial_out,
    float* __restrict__ partial_ml,
    int pos_start, int T, int n_heads, int n_splits,
    uint64_t tree_mask_packed, int ring_cap) {
    constexpr int WPB = 16 / HPW;
    constexpr int THRS = WPB * 32;
    const int n_hg = n_heads >> 4;
    const int t    = blockIdx.x / n_hg;
    const int hg   = blockIdx.x % n_hg;
    const int sp   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const uint8_t mask_t = (uint8_t)((tree_mask_packed >> (t * 8)) & 0xFFu);
    const bool use_ring = (sparse_idx == nullptr && ring_cap > 0);
    const int kv_len = sparse_idx ? topk : (use_ring ? min(pos_start + T, ring_cap) : (pos_start + T));
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ __half2 s_k[TILE][32][4];
    __shared__ uint4   s_v[TILE][32];
    __shared__ uint8_t s_valid[TILE];
    __shared__ float   s_qk_tile[WPB][HPW][TILE];

    constexpr float sc_log2 = (1.0f / 16.0f) * 1.4426950408889634f;
    __half2 qh0[HPW], qh1[HPW], qh2[HPW], qh3[HPW];
    float m_max[HPW], l_sum[HPW];
    float a0[HPW], a1[HPW], a2[HPW], a3[HPW], a4[HPW], a5[HPW], a6[HPW], a7[HPW];
    #pragma unroll
    for (int j = 0; j < HPW; ++j) {
        const int th = t * n_heads + hg * 16 + wid * HPW + j;
        const uint4 qb = __ldg(reinterpret_cast<const uint4*>(q + (int64_t)th * 256) + lane);
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x), q23 = nc_bf162_to_f32x2_dev(qb.y);
        const float2 q45 = nc_bf162_to_f32x2_dev(qb.z), q67 = nc_bf162_to_f32x2_dev(qb.w);
        qh0[j] = __floats2half2_rn(q01.x * sc_log2, q01.y * sc_log2);
        qh1[j] = __floats2half2_rn(q23.x * sc_log2, q23.y * sc_log2);
        qh2[j] = __floats2half2_rn(q45.x * sc_log2, q45.y * sc_log2);
        qh3[j] = __floats2half2_rn(q67.x * sc_log2, q67.y * sc_log2);
        m_max[j] = -1e30f; l_sum[j] = 0.0f;
        a0[j] = a1[j] = a2[j] = a3[j] = a4[j] = a5[j] = a6[j] = a7[j] = 0.0f;
    }

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    for (int base = i0; base < i1; base += TILE) {
        const int cnt = min(TILE, i1 - base);
        for (int idx = tid; idx < cnt * 64; idx += THRS) {
            const int is_v = idx >= cnt * 32;
            const int rem  = is_v ? (idx - cnt * 32) : idx;
            const int tk   = rem >> 5;
            const int d8   = rem & 31;
            const int kv_pos = sp_row ? __ldg(sp_row + base + tk) : (base + tk);
            bool vis = (kv_pos >= 0);
            if (vis && use_ring) {
                for (int j = 0; j < T; ++j) {
                    const int sj = (pos_start + j) % ring_cap;
                    if (kv_pos == sj) { vis = ((mask_t >> j) & 1u) != 0; break; }
                }
            } else if (vis) {
                vis = (kv_pos < pos_start) || ((kv_pos - pos_start) < T && ((mask_t >> (kv_pos - pos_start)) & 1u));
            }
            if (!is_v && d8 == 0) s_valid[tk] = vis ? 1 : 0;
            if (vis) {
                if (!is_v) {
                    const uint4 kb = __ldg(reinterpret_cast<const uint4*>(k_cache + (int64_t)kv_pos * 256) + d8);
                    const float2 k01 = nc_bf162_to_f32x2_dev(kb.x), k23 = nc_bf162_to_f32x2_dev(kb.y);
                    const float2 k45 = nc_bf162_to_f32x2_dev(kb.z), k67 = nc_bf162_to_f32x2_dev(kb.w);
                    s_k[tk][d8][0] = __floats2half2_rn(k01.x, k01.y);
                    s_k[tk][d8][1] = __floats2half2_rn(k23.x, k23.y);
                    s_k[tk][d8][2] = __floats2half2_rn(k45.x, k45.y);
                    s_k[tk][d8][3] = __floats2half2_rn(k67.x, k67.y);
                } else {
                    s_v[tk][d8] = __ldg(reinterpret_cast<const uint4*>(v_cache + (int64_t)kv_pos * 256) + d8);
                }
            }
        }
        __syncthreads();

        float tmax[HPW];
        #pragma unroll
        for (int j = 0; j < HPW; ++j) tmax[j] = m_max[j];
        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            if (!s_valid[tk]) {
                if (lane == 0) {
                    #pragma unroll
                    for (int j = 0; j < HPW; ++j) s_qk_tile[wid][j][tk] = -1e30f;
                }
                continue;
            }
            const __half2 k0 = s_k[tk][lane][0], k1 = s_k[tk][lane][1], k2 = s_k[tk][lane][2], k3 = s_k[tk][lane][3];
            #pragma unroll
            for (int j = 0; j < HPW; ++j) {
                __half2 acc = __hfma2(qh3[j], k3, __hfma2(qh2[j], k2, __hfma2(qh1[j], k1, __hmul2(qh0[j], k0))));
                const float2 af = __half22float2(acc);
                const float qk = warp_reduce_sum(af.x + af.y);
                if (lane == 0) s_qk_tile[wid][j][tk] = qk;
                tmax[j] = fmaxf(tmax[j], qk);
            }
        }
        __syncwarp();
        #pragma unroll
        for (int j = 0; j < HPW; ++j) {
            const float alpha = (m_max[j] <= -1e29f) ? 0.0f : exp2f(m_max[j] - tmax[j]);
            a0[j] *= alpha; a1[j] *= alpha; a2[j] *= alpha; a3[j] *= alpha;
            a4[j] *= alpha; a5[j] *= alpha; a6[j] *= alpha; a7[j] *= alpha;
            l_sum[j] *= alpha;
            m_max[j] = tmax[j];
        }
        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            if (!s_valid[tk]) continue;
            const uint4 vb = s_v[tk][lane];
            const float2 v01 = nc_bf162_to_f32x2_dev(vb.x), v23 = nc_bf162_to_f32x2_dev(vb.y);
            const float2 v45 = nc_bf162_to_f32x2_dev(vb.z), v67 = nc_bf162_to_f32x2_dev(vb.w);
            #pragma unroll
            for (int j = 0; j < HPW; ++j) {
                const float p = exp2f(s_qk_tile[wid][j][tk] - m_max[j]);
                a0[j] = fmaf(p, v01.x, a0[j]); a1[j] = fmaf(p, v01.y, a1[j]);
                a2[j] = fmaf(p, v23.x, a2[j]); a3[j] = fmaf(p, v23.y, a3[j]);
                a4[j] = fmaf(p, v45.x, a4[j]); a5[j] = fmaf(p, v45.y, a5[j]);
                a6[j] = fmaf(p, v67.x, a6[j]); a7[j] = fmaf(p, v67.y, a7[j]);
                l_sum[j] += p;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < HPW; ++j) {
        const int th = t * n_heads + hg * 16 + wid * HPW + j;
        if (n_splits == 1) {
            const float inv_l = (l_sum[j] > 0.0f) ? (1.0f / l_sum[j]) : 0.0f;
            uint4 ob;
            ob.x = nc_f32x2_to_bf162_bits(a0[j] * inv_l, a1[j] * inv_l);
            ob.y = nc_f32x2_to_bf162_bits(a2[j] * inv_l, a3[j] * inv_l);
            ob.z = nc_f32x2_to_bf162_bits(a4[j] * inv_l, a5[j] * inv_l);
            ob.w = nc_f32x2_to_bf162_bits(a6[j] * inv_l, a7[j] * inv_l);
            reinterpret_cast<uint4*>(direct_out + (int64_t)th * 256)[lane] = ob;
        } else {
            const float m_ln = (m_max[j] <= -1e29f) ? -FLT_MAX : (m_max[j] * 0.6931471805599453f);
            float* po = partial_out + ((int64_t)th * n_splits + sp) * 256 + lane * 8;
            reinterpret_cast<float4*>(po)[0] = make_float4(a0[j], a1[j], a2[j], a3[j]);
            reinterpret_cast<float4*>(po)[1] = make_float4(a4[j], a5[j], a6[j], a7[j]);
            if (lane == 0) {
                const int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
                partial_ml[ml_idx + 0] = m_ln;
                partial_ml[ml_idx + 1] = l_sum[j];
            }
        }
    }
}

template <int TILE, int HPW>
__global__ void __launch_bounds__(512 / HPW, (TILE == 8) ? 3 : 2)
k_mqa_attn_mqa16_r2_tree(const __nv_bfloat16* __restrict__ q,
                         const __nv_bfloat16* __restrict__ k_cache,
                         const __nv_bfloat16* __restrict__ v_cache,
                         const int32_t* __restrict__ sparse_idx,
                         int topk,
                         __nv_bfloat16* __restrict__ direct_out,
                         float* __restrict__ partial_out,
                         float* __restrict__ partial_ml,
                         int pos_start, int T, int n_heads, int n_splits,
                         uint64_t tree_mask_packed, int ring_cap) {
    d_mqa_attn_mqa16_r2_tree_body<TILE, HPW>(
        q, k_cache, v_cache, sparse_idx, topk, direct_out, partial_out, partial_ml,
        pos_start, T, n_heads, n_splits, tree_mask_packed, ring_cap);
}

template <int TILE, int HPW>
__global__ void __launch_bounds__(512 / HPW, (TILE == 8) ? 3 : 2)
k_mqa_attn_mqa16_r2_tree_ptr(const __nv_bfloat16* __restrict__ q,
                             const __nv_bfloat16* __restrict__ k_cache,
                             const __nv_bfloat16* __restrict__ v_cache,
                             const int32_t* __restrict__ sparse_idx,
                             int topk,
                             __nv_bfloat16* __restrict__ direct_out,
                             float* __restrict__ partial_out,
                             float* __restrict__ partial_ml,
                             const NcDsaMeta* __restrict__ d_meta,
                             int T, int n_heads, int n_splits, int ring_cap) {
    const int pos_start = __ldg(&d_meta->pos_start);
    const uint64_t mask = __ldg(&d_meta->tree_mask_packed);
    d_mqa_attn_mqa16_r2_tree_body<TILE, HPW>(
        q, k_cache, v_cache, sparse_idx, topk, direct_out, partial_out, partial_ml,
        pos_start, T, n_heads, n_splits, mask, ring_cap);
}

void nc_mqa_attention_tree_ptr(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int32_t* sparse_idx, int topk,
    __nv_bfloat16* out, float* split_out_scratch, float* split_ml_scratch,
    const NcDsaMeta* d_meta, int T, int n_heads, int head_dim,
    int n_splits_fixed, cudaStream_t stream,
    uint8_t* out_act_q8, int K_tot, int ring_cap) {
    if (T <= 0 || T > 6 || head_dim != 256 || (n_heads & 15) != 0 || !d_meta || n_splits_fixed <= 0) return;
    dim3 grid(T * (n_heads >> 4), n_splits_fixed);
    if (nc_mqa_r2_tile_env() == 8) {
        k_mqa_attn_mqa16_r2_tree_ptr<8, 2><<<grid, 256, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            out, split_out_scratch, split_ml_scratch,
            d_meta, T, n_heads, n_splits_fixed, ring_cap);
    } else {
        k_mqa_attn_mqa16_r2_tree_ptr<16, 2><<<grid, 256, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            out, split_out_scratch, split_ml_scratch,
            d_meta, T, n_heads, n_splits_fixed, ring_cap);
    }
    if (n_splits_fixed > 1) {
        const bool fuse_q8 = (out_act_q8 != nullptr && T == 1);
        k_mqa_attn_merge<<<T * n_heads, 256, 0, stream>>>(
            split_out_scratch, split_ml_scratch, out, n_splits_fixed,
            fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
    }
}

void nc_mqa_attention_tree(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int32_t* sparse_idx, int topk,
    __nv_bfloat16* out, float* split_out_scratch, float* split_ml_scratch,
    int pos_start, int T, int n_heads, int head_dim,
    uint64_t tree_mask_packed, cudaStream_t stream,
    uint8_t* out_act_q8, int K_tot, int max_kv_hint, int ring_cap) {
    if (T <= 0 || T > 6 || head_dim != 256 || (n_heads & 15) != 0) return;
    const bool use_ring = (sparse_idx == nullptr && ring_cap > 0);
    const int eff_kv = use_ring ? min(pos_start + T, ring_cap) : (pos_start + T);
    const int max_kv = sparse_idx ? topk : (max_kv_hint > 0 ? min(max_kv_hint, eff_kv) : eff_kv);
    int n_splits = 1;
    if (max_kv >= 512) {
        if (T == 1) n_splits = 32;
        else if (T == 2) n_splits = 28;
        else if (T == 3) n_splits = 24;
        else if (T == 4) n_splits = 24;
        else if (T == 5) n_splits = 22;
        else n_splits = 18;
    } else if (max_kv >= 128) {
        n_splits = 8;
    }
    dim3 grid(T * (n_heads >> 4), n_splits);
    if (nc_mqa_r2_tile_env() == 8) {
        k_mqa_attn_mqa16_r2_tree<8, 2><<<grid, 256, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            out, split_out_scratch, split_ml_scratch,
            pos_start, T, n_heads, n_splits, tree_mask_packed, ring_cap);
    } else {
        k_mqa_attn_mqa16_r2_tree<16, 2><<<grid, 256, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            out, split_out_scratch, split_ml_scratch,
            pos_start, T, n_heads, n_splits, tree_mask_packed, ring_cap);
    }
    if (n_splits > 1) {
        const bool fuse_q8 = (out_act_q8 != nullptr && T == 1);
        k_mqa_attn_merge<<<T * n_heads, 256, 0, stream>>>(
            split_out_scratch, split_ml_scratch, out, n_splits,
            fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
    }
}

__device__ __forceinline__ void d_compact_one_cache(
    __nv_bfloat16* __restrict__ cache, int pos_start, int dim,
    uint64_t path_packed, int n_copy, int tid) {
    const int d8 = dim >> 3;
    uint4 r0, r1, r2, r3, r4, r5;
    if (tid < d8) {
        auto ld = [&](int i) -> uint4 {
            const int src_rel = (int)((path_packed >> ((i + 1) * 8)) & 0xFFu);
            return reinterpret_cast<const uint4*>(cache + (int64_t)(pos_start + src_rel) * dim)[tid];
        };
        if (n_copy > 0) r0 = ld(0);
        if (n_copy > 1) r1 = ld(1);
        if (n_copy > 2) r2 = ld(2);
        if (n_copy > 3) r3 = ld(3);
        if (n_copy > 4) r4 = ld(4);
        if (n_copy > 5) r5 = ld(5);
    }
    __syncthreads();
    if (tid < d8) {
        auto st = [&](int i, uint4 v) {
            reinterpret_cast<uint4*>(cache + (int64_t)(pos_start + 1 + i) * dim)[tid] = v;
        };
        if (n_copy > 0) st(0, r0);
        if (n_copy > 1) st(1, r1);
        if (n_copy > 2) st(2, r2);
        if (n_copy > 3) st(3, r3);
        if (n_copy > 4) st(4, r4);
        if (n_copy > 5) st(5, r5);
    }
}

__global__ void __launch_bounds__(256)
k_dsa_tree_compact_kv(__nv_bfloat16* __restrict__ k_cache,
                      __nv_bfloat16* __restrict__ v_cache,
                      __nv_bfloat16* __restrict__ idx_k_cache,
                      int pos_start, int kv_dim, int idx_dim,
                      uint64_t path_packed, int n_copy) {
    // Stage k, v, idx_k sequentially in scalar uint4 registers -> 0 local spills, 100% overlap-safe!
    const int tid = threadIdx.x;
    d_compact_one_cache(k_cache, pos_start, kv_dim, path_packed, n_copy, tid);
    d_compact_one_cache(v_cache, pos_start, kv_dim, path_packed, n_copy, tid);
    if (idx_k_cache != nullptr) {
        d_compact_one_cache(idx_k_cache, pos_start, idx_dim, path_packed, n_copy, tid);
    }
}

void nc_dsa_tree_compact_kv(
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, __nv_bfloat16* idx_k_cache,
    int pos_start, int kv_dim, int idx_dim,
    uint64_t path_packed, int n_copy, cudaStream_t stream) {
    if (n_copy <= 0 || n_copy > 6) return;
    k_dsa_tree_compact_kv<<<1, 256, 0, stream>>>(
        k_cache, v_cache, idx_k_cache, pos_start, kv_dim, idx_dim, path_packed, n_copy);
}

__global__ void __launch_bounds__(256)
k_fv_max_f32(const float* __restrict__ d_logits, int V, int chunk, float* __restrict__ d_blk_max) {
    const int pos = blockIdx.y;
    const int b = blockIdx.x;
    const int start = b * chunk;
    int end = start + chunk;
    if (end > V) end = V;
    const float* row = d_logits + (size_t)pos * (size_t)V;
    float mx = -FLT_MAX;
    for (int i = start + threadIdx.x; i < end; i += 256) {
        const float v = __ldg(row + i);
        if (v > mx) mx = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
        if (ov > mx) mx = ov;
    }
    __shared__ float s_m[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) s_m[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        mx = (lane < 8) ? s_m[lane] : -FLT_MAX;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
            if (ov > mx) mx = ov;
        }
        if (lane == 0) d_blk_max[pos * NC_FV_BLOCKS + b] = mx;
    }
}

__global__ void __launch_bounds__(256)
k_fv_sum_exp_f64(const float* __restrict__ d_logits, int V, int chunk,
                 const float* __restrict__ d_blk_max,
                 const int32_t* __restrict__ d_draft_ids, int n_draft,
                 float inv_t, float delta_cut,
                 double* __restrict__ d_blk_sum, float* __restrict__ d_meta) {
    const int pos = blockIdx.y;
    const int b = blockIdx.x;
    const int start = b * chunk;
    int end = start + chunk;
    if (end > V) end = V;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;

    // Reduce block maxima -> exact global max_l for this position
    const float* bm = d_blk_max + pos * NC_FV_BLOCKS;
    float mx = -FLT_MAX;
    for (int i = tid; i < NC_FV_BLOCKS; i += 256) {
        const float v = bm[i];
        if (v > mx) mx = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
        if (ov > mx) mx = ov;
    }
    __shared__ float s_m[8];
    __shared__ double s_d[8];
    if (lane == 0) s_m[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        mx = (lane < 8) ? s_m[lane] : -FLT_MAX;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
            if (ov > mx) mx = ov;
        }
        if (lane == 0) s_m[0] = mx;
    }
    __syncthreads();
    const float max_l = s_m[0];
    const float min_cut = (delta_cut > -1e20f) ? (max_l + delta_cut) : -FLT_MAX;
    const float* row = d_logits + (size_t)pos * (size_t)V;

    if (b == 0 && tid == 0) {
        d_meta[pos * 2 + 0] = max_l;
        float dl = -FLT_MAX;
        if (d_draft_ids && pos < n_draft) {
            const int did = d_draft_ids[pos];
            if (did >= 0 && did < V) dl = row[did];
        }
        d_meta[pos * 2 + 1] = dl;
    }

    double sum = 0.0;
    for (int i = start + tid; i < end; i += 256) {
        const float l = __ldg(row + i);
        if (l >= min_cut) sum += exp((double)((l - max_l) * inv_t));
    }
    __shared__ double s_all[256];
    s_all[tid] = sum;
    __syncthreads();
    if (lane == 0) {
        double ws = 0.0;
        #pragma unroll
        for (int k = 0; k < 32; ++k) ws += s_all[wid * 32 + k];
        s_d[wid] = ws;
    }
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_d[w];
        d_blk_sum[pos * NC_FV_BLOCKS + b] = tot;
    }
}

__global__ void __launch_bounds__(256)
k_fv_gather_logits_f32(const float* __restrict__ d_logits, const int32_t* __restrict__ d_ids,
                       int n, float* __restrict__ d_out) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        const int id = d_ids[i];
        d_out[i] = (id >= 0) ? __ldg(d_logits + id) : -FLT_MAX;
    }
}

__global__ void __launch_bounds__(256)
k_fv_pick_in_block_f64(const float* __restrict__ d_logits, int V, int start_i, int end_i,
                       float max_l, float inv_t, float min_logit_cut,
                       double inv_sum_exp, const double* __restrict__ d_q_blk,
                       double target, int32_t* __restrict__ d_out_id) {
    __shared__ double s_w[256];
    __shared__ int32_t s_done;
    __shared__ int32_t s_last_valid;
    __shared__ double s_acc;
    const int tid = threadIdx.x;
    if (tid == 0) { s_done = 0; s_last_valid = start_i; s_acc = 0.0; }
    __syncthreads();
    if (end_i > V) end_i = V;
    for (int t0 = start_i; t0 < end_i; t0 += 256) {
        const int idx = t0 + tid;
        double w = 0.0;
        if (idx < end_i) {
            const float l = __ldg(d_logits + idx);
            if (l >= min_logit_cut) {
                const double e = exp((double)((l - max_l) * inv_t));
                if (d_q_blk) {
                    const double r = e * inv_sum_exp - d_q_blk[idx - start_i];
                    w = (r > 0.0) ? r : 0.0;
                } else {
                    w = e;
                }
            }
        }
        s_w[tid] = w;
        __syncthreads();
        if (tid == 0) {
            double acc = s_acc;
            int lim = end_i - t0;
            if (lim > 256) lim = 256;
            for (int k = 0; k < lim; ++k) {
                const double wk = s_w[k];
                if (wk > 0.0) {
                    s_last_valid = t0 + k;
                    acc += wk;
                    if (target <= acc) {
                        *d_out_id = t0 + k;
                        s_done = 1;
                        break;
                    }
                }
            }
            s_acc = acc;
        }
        __syncthreads();
        if (s_done) return;
    }
    if (tid == 0 && !s_done) *d_out_id = s_last_valid;
}

void nc_fv_max_sum_f64(
    const float* d_logits, int V, int n_pos, const int32_t* d_draft_ids, int n_draft,
    float inv_t, float delta_cut,
    float* d_blk_max, double* d_blk_sum, float* d_meta, cudaStream_t stream) {
    if (V <= 0 || n_pos <= 0) return;
    const int chunk = (V + NC_FV_BLOCKS - 1) / NC_FV_BLOCKS;
    dim3 grid(NC_FV_BLOCKS, n_pos, 1);
    k_fv_max_f32<<<grid, 256, 0, stream>>>(d_logits, V, chunk, d_blk_max);
    k_fv_sum_exp_f64<<<grid, 256, 0, stream>>>(d_logits, V, chunk, d_blk_max, d_draft_ids, n_draft,
                                               inv_t, delta_cut, d_blk_sum, d_meta);
}

void nc_fv_gather_logits_f32(
    const float* d_logits, const int32_t* d_ids, int n,
    float* d_out_logits, cudaStream_t stream) {
    if (n <= 0) return;
    k_fv_gather_logits_f32<<<(n + 255) / 256, 256, 0, stream>>>(d_logits, d_ids, n, d_out_logits);
}

void nc_fv_pick_in_block_f64(
    const float* d_logits, int V, int start_i, int end_i,
    float max_l, float inv_t, float min_logit_cut,
    double inv_sum_exp, const double* d_q_blk,
    double target, int32_t* d_out_id, cudaStream_t stream) {
    k_fv_pick_in_block_f64<<<1, 256, 0, stream>>>(
        d_logits, V, start_i, end_i, max_l, inv_t, min_logit_cut, inv_sum_exp, d_q_blk, target, d_out_id);
}

}  // namespace strata::nemochonk
