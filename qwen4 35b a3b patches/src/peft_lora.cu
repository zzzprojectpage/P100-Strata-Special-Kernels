// src/kernels/cuda/peft_lora.cu - Hugging Face PEFT LoRA safetensors loader & CUDA kernels (sm_60+ optimized).
//
// Weight layout & precision:
//   - A_f16:   [rank, in_dim]  row-major __half, prescaled by `a_scale` (power-of-2 up to 64.0) to preserve small
//              LoRA weights in FP16 with zero underflow.
//   - B_t_f16: [rank, out_dim] row-major __half (transposed from [out_dim, rank]), pre-multiplied by
//              `(lora_alpha / r) * scale_mul * b_scale` -> 100% coalesced 128B warp reads on GP100.
//   - Decode (n_tok = 1..8): multi-token register-batched kernels read weights ONCE per speculative window,
//              accumulating in FP32. Per-target scratch slice eliminates any stream race in `verify.cpp`.
//   - Prefill (n_tok >= 8): cublasGemmEx(CUDA_R_16F, CUDA_R_16F -> CUDA_R_32F, CUBLAS_COMPUTE_32F) in chunks.
#include "strata/kernels/peft_lora.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int kMaxDevices = 16;
constexpr int kMaxDecodeTok = 8;
constexpr int kChunkTok = 512;
constexpr int kCublasMinTok = 8;
constexpr int kNumTargets = static_cast<int>(PeftLoraTarget::Count);

// ============================================================================
// Minimal zero-dependency JSON & safetensors host loader
// ============================================================================

struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool parse_str(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                switch (*p) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(*p); break;
                }
                ++p;
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str);
        }
        if (*p == '{') {
            out.type = JsonVal::kObj;
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            for (;;) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal v;
                if (!parse_val(v)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
        }
        if (*p == '[') {
            out.type = JsonVal::kArr;
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            for (;;) {
                JsonVal v;
                if (!parse_val(v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            out.type = JsonVal::kBool; out.b = true; p += 4; return true;
        }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            out.type = JsonVal::kBool; out.b = false; p += 5; return true;
        }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            out.type = JsonVal::kNull; p += 4; return true;
        }
        char* ep = nullptr;
        out.type = JsonVal::kNum;
        out.num = std::strtod(p, &ep);
        if (ep == p) return false;
        p = ep;
        return true;
    }
};

bool parse_json(const std::string& text, JsonVal& root) {
    JsonParser jp{text.data(), text.data() + text.size()};
    return jp.parse_val(root);
}

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

bool read_file_text(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streamoff sz = f.tellg();
    if (sz < 0 || sz > (64ll << 20)) return false;
    f.seekg(0, std::ios::beg);
    out.resize((size_t) sz);
    if (sz > 0) f.read(&out[0], sz);
    return (bool) f;
}

bool file_exists(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return (bool) f;
}

std::string join_path(const std::string& dir, const std::string& name) {
    if (dir.empty()) return name;
    const char back = dir.back();
    if (back == '/' || back == '\\') return dir + name;
    return dir + "/" + name;
}

std::string dirname_of(const std::string& path) {
    const size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? std::string(".") : path.substr(0, pos);
}

bool load_safetensors_f32(const std::string& path, std::map<std::string, HostTensor>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "peft_lora: cannot open " + path;
        return false;
    }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (64ull << 20)) {
        err = "peft_lora: invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr((size_t) hdr_len, '\0');
    f.read(&hdr[0], (std::streamsize) hdr_len);
    if (!f) {
        err = "peft_lora: truncated safetensors header in " + path;
        return false;
    }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        err = "peft_lora: malformed safetensors JSON header in " + path;
        return false;
    }

    const uint64_t data_base = 8ull + hdr_len;
    std::vector<uint8_t> raw;
    for (const auto& kv : root.obj) {
        if (kv.first == "__metadata__") continue;
        if (kv.second.type != JsonVal::kObj) continue;
        const auto& m = kv.second.obj;
        auto it_dt = m.find("dtype");
        auto it_sh = m.find("shape");
        auto it_of = m.find("data_offsets");
        if (it_dt == m.end() || it_sh == m.end() || it_of == m.end()) continue;
        if (it_dt->second.type != JsonVal::kStr || it_sh->second.type != JsonVal::kArr ||
            it_of->second.type != JsonVal::kArr || it_of->second.arr.size() != 2) {
            continue;
        }
        const std::string& dt = it_dt->second.str;
        const uint64_t b0 = (uint64_t) it_of->second.arr[0].num;
        const uint64_t b1 = (uint64_t) it_of->second.arr[1].num;
        if (b1 < b0) {
            err = "peft_lora: bad data_offsets for " + kv.first;
            return false;
        }
        const uint64_t nbytes = b1 - b0;
        HostTensor t;
        int64_t nelem = 1;
        for (const auto& d : it_sh->second.arr) {
            const int64_t dim = (int64_t) d.num;
            t.shape.push_back(dim);
            nelem *= dim;
        }
        raw.resize((size_t) nbytes);
        f.seekg((std::streamoff) (data_base + b0), std::ios::beg);
        if (nbytes > 0) {
            f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) nbytes);
            if (!f) {
                err = "peft_lora: truncated tensor data for " + kv.first;
                return false;
            }
        }
        t.data.resize((size_t) nelem);
        if (dt == "F32") {
            if (nbytes != (uint64_t) nelem * 4ull) {
                err = "peft_lora: F32 byte size mismatch for " + kv.first;
                return false;
            }
            std::memcpy(t.data.data(), raw.data(), (size_t) nbytes);
        } else if (dt == "BF16") {
            if (nbytes != (uint64_t) nelem * 2ull) {
                err = "peft_lora: BF16 byte size mismatch for " + kv.first;
                return false;
            }
            const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (int64_t i = 0; i < nelem; ++i) t.data[(size_t) i] = f32_from_bf16(src[i]);
        } else if (dt == "F16") {
            if (nbytes != (uint64_t) nelem * 2ull) {
                err = "peft_lora: F16 byte size mismatch for " + kv.first;
                return false;
            }
            const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (int64_t i = 0; i < nelem; ++i) t.data[(size_t) i] = f32_from_f16(src[i]);
        } else {
            err = "peft_lora: unsupported tensor dtype " + dt + " for " + kv.first;
            return false;
        }
        out.emplace(kv.first, std::move(t));
    }
    return true;
}

uint64_t fnv1a_mix(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ull;
    }
    return h;
}

float choose_f16_prescale(const float* data, size_t n, float extra_mul) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float v = std::fabs(data[i] * extra_mul);
        if (v > mx) mx = v;
    }
    if (mx <= 0.0f) return 1.0f;
    float s = 64.0f;
    while (s > 1.0f && mx * s > 32768.0f) s *= 0.5f;
    while (mx * s > 32768.0f && s > 1e-4f) s *= 0.5f;
    return s;
}

// Parse names like:
//   base_model.model.model.language_model.layers.11.self_attn.q_proj.lora_A.weight
//   base_model.model.model.layers.11.self_attn.o_proj.lora_B.weight
bool parse_peft_qsa_name(const std::string& name, int& layer, PeftLoraTarget& target, bool& is_b) {
    const std::string marker = ".layers.";
    const size_t pos = name.find(marker);
    if (pos == std::string::npos) return false;
    size_t p = pos + marker.size();
    if (p >= name.size() || name[p] < '0' || name[p] > '9') return false;
    int l = 0;
    while (p < name.size() && name[p] >= '0' && name[p] <= '9') {
        l = l * 10 + (name[p] - '0');
        ++p;
    }
    if (p >= name.size() || name[p] != '.') return false;
    const std::string rest = name.substr(p + 1);

    if (rest == "self_attn.q_proj.lora_A.weight" || rest == "self_attn.q_proj.lora_A.default.weight") {
        layer = l; target = PeftLoraTarget::Q; is_b = false; return true;
    }
    if (rest == "self_attn.q_proj.lora_B.weight" || rest == "self_attn.q_proj.lora_B.default.weight") {
        layer = l; target = PeftLoraTarget::Q; is_b = true; return true;
    }
    if (rest == "self_attn.k_proj.lora_A.weight" || rest == "self_attn.k_proj.lora_A.default.weight") {
        layer = l; target = PeftLoraTarget::K; is_b = false; return true;
    }
    if (rest == "self_attn.k_proj.lora_B.weight" || rest == "self_attn.k_proj.lora_B.default.weight") {
        layer = l; target = PeftLoraTarget::K; is_b = true; return true;
    }
    if (rest == "self_attn.v_proj.lora_A.weight" || rest == "self_attn.v_proj.lora_A.default.weight") {
        layer = l; target = PeftLoraTarget::V; is_b = false; return true;
    }
    if (rest == "self_attn.v_proj.lora_B.weight" || rest == "self_attn.v_proj.lora_B.default.weight") {
        layer = l; target = PeftLoraTarget::V; is_b = true; return true;
    }
    if (rest == "self_attn.o_proj.lora_A.weight" || rest == "self_attn.o_proj.lora_A.default.weight") {
        layer = l; target = PeftLoraTarget::O; is_b = false; return true;
    }
    if (rest == "self_attn.o_proj.lora_B.weight" || rest == "self_attn.o_proj.lora_B.default.weight") {
        layer = l; target = PeftLoraTarget::O; is_b = true; return true;
    }
    return false;
}

// ============================================================================
// Host & per-device state
// ============================================================================

struct HostLoraPair {
    bool present = false;
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    float a_inv_scale = 1.0f;
    float b_inv_scale = 1.0f;
    std::vector<uint16_t> a_f16;    // [rank, in_dim]
    std::vector<uint16_t> b_t_f16;  // [rank, out_dim]
};

struct DevLoraPair {
    __half* a_f16 = nullptr;    // [rank, in_dim]
    __half* b_t_f16 = nullptr;  // [rank, out_dim]
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    float a_inv_scale = 1.0f;
    float b_inv_scale = 1.0f;
};

struct DevState {
    bool uploaded = false;
    std::vector<DevLoraPair> pairs;  // [n_layers * kNumTargets]
    __half* d_arena = nullptr;
    float* d_tmp_f32 = nullptr;      // [kNumTargets * kChunkTok * max_rank]
    __half* d_tmp_f16 = nullptr;     // [kNumTargets * kChunkTok * max_rank]
    cublasHandle_t blas = nullptr;
};

struct GlobalState {
    bool loaded = false;
    int64_t n_layers = 0;
    int max_rank = 0;
    int n_pairs = 0;
    int n_active_layers = 0;
    float alpha = 0.0f;
    float scale_mul = 1.0f;
    uint64_t digest = 0;
    std::string summary = "0";
    std::vector<HostLoraPair> host_pairs;  // [n_layers * kNumTargets]
    DevState devs[kMaxDevices];
};

GlobalState g_lora;

inline size_t slot_idx(int64_t layer, PeftLoraTarget target) {
    return (size_t) layer * (size_t) kNumTargets + (size_t) static_cast<int>(target);
}

// ============================================================================
// CUDA kernels (sm_60+ optimized, coalesced B_t_f16, multi-token register batched)
// ============================================================================

__device__ __forceinline__ float warp_sum_f32(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

// Multi-token proj_a (FP32 input x -> FP32 tmp[t, r]):
//   tmp[t, r] = inv_scale * sum_{k=0..in_dim-1} x[t * x_ld + k] * half2float(a_f16[r * in_dim + k])
// Launch: grid(rank, 1), block(256). Reads a_f16 ONCE across all NT tokens.
template <int NT>
__global__ void peft_proj_a_f32_nt_kernel(const float* __restrict__ x, int x_ld, const __half* __restrict__ a_f16,
                                          float* __restrict__ tmp, int rank, int in_dim, float inv_scale) {
    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const __half* ar = a_f16 + (size_t) r * (size_t) in_dim;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    const int n4 = in_dim >> 2;
    const uint2* ar4 = reinterpret_cast<const uint2*>(ar);
    for (int i = tid; i < n4; i += (int) blockDim.x) {
        const uint2 p = ar4[i];
        const __half2 h0 = *reinterpret_cast<const __half2*>(&p.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&p.y);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const int k = i << 2;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 xv = *reinterpret_cast<const float4*>(x + (size_t) t * (size_t) x_ld + k);
            acc[t] = fmaf(xv.x, f0.x, acc[t]);
            acc[t] = fmaf(xv.y, f0.y, acc[t]);
            acc[t] = fmaf(xv.z, f1.x, acc[t]);
            acc[t] = fmaf(xv.w, f1.y, acc[t]);
        }
    }
    const int tail_start = n4 << 2;
    for (int k = tail_start + tid; k < in_dim; k += (int) blockDim.x) {
        const float av = __half2float(ar[k]);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] = fmaf(x[(size_t) t * (size_t) x_ld + k], av, acc[t]);
        }
    }

    __shared__ float smem[NT][8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float s = warp_sum_f32(acc[t]);
        if (lane == 0) smem[t][warp] = s;
    }
    __syncthreads();

    if (warp == 0 && lane < NT) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem[lane][w];
        tmp[(size_t) lane * (size_t) rank + r] = tot * inv_scale;
    }
}

// Multi-token proj_a (FP16 input x_f16 -> FP32 tmp[t, r]) for small prefill chunks (n_tok < 8).
template <int NT>
__global__ void peft_proj_a_f16_nt_kernel(const __half* __restrict__ x_f16, int x_ld, const __half* __restrict__ a_f16,
                                          float* __restrict__ tmp, int rank, int in_dim, float inv_scale) {
    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const __half* ar = a_f16 + (size_t) r * (size_t) in_dim;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    const int n4 = in_dim >> 2;
    const uint2* ar4 = reinterpret_cast<const uint2*>(ar);
    for (int i = tid; i < n4; i += (int) blockDim.x) {
        const uint2 pa = ar4[i];
        const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&pa.x));
        const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&pa.y));
        const int k = i << 2;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint2 px = *reinterpret_cast<const uint2*>(x_f16 + (size_t) t * (size_t) x_ld + k);
            const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&px.x));
            const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&px.y));
            acc[t] = fmaf(x0.x, a0.x, acc[t]);
            acc[t] = fmaf(x0.y, a0.y, acc[t]);
            acc[t] = fmaf(x1.x, a1.x, acc[t]);
            acc[t] = fmaf(x1.y, a1.y, acc[t]);
        }
    }
    const int tail_start = n4 << 2;
    for (int k = tail_start + tid; k < in_dim; k += (int) blockDim.x) {
        const float av = __half2float(ar[k]);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] = fmaf(__half2float(x_f16[(size_t) t * (size_t) x_ld + k]), av, acc[t]);
        }
    }

    __shared__ float smem[NT][8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float s = warp_sum_f32(acc[t]);
        if (lane == 0) smem[t][warp] = s;
    }
    __syncthreads();

    if (warp == 0 && lane < NT) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem[lane][w];
        tmp[(size_t) lane * (size_t) rank + r] = tot * inv_scale;
    }
}

// Multi-token proj_b_add (coalesced B_t_f16 [rank, out_dim]):
//   y[t * y_ld + o] += inv_scale * sum_{r=0..rank-1} tmp[t * rank + r] * half2float(b_t_f16[r * out_dim + o])
// Launch: grid((out_dim + 255) / 256, 1), block(256). Reads B_t_f16 ONCE across all NT tokens.
template <int NT>
__global__ void peft_proj_b_add_nt_kernel(const float* __restrict__ tmp, const __half* __restrict__ b_t_f16,
                                          float* __restrict__ y, int y_ld, int rank, int out_dim, float inv_scale) {
    const int o = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (o >= out_dim) return;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int r = 0; r < rank; ++r) {
        const float bv = __half2float(b_t_f16[(size_t) r * (size_t) out_dim + o]);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] = fmaf(tmp[(size_t) t * (size_t) rank + r], bv, acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        y[(size_t) t * (size_t) y_ld + o] += acc[t] * inv_scale;
    }
}

__global__ void f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

void launch_proj_a_f32(const float* x, int x_ld, const __half* a_f16, float* tmp, int rank, int in_dim,
                       float inv_scale, int nt, cudaStream_t cs) {
    const dim3 grid((unsigned) rank, 1u);
    switch (nt) {
        case 1: peft_proj_a_f32_nt_kernel<1><<<grid, 256, 0, cs>>>(x, x_ld, a_f16, tmp, rank, in_dim, inv_scale); break;
        case 2: peft_proj_a_f32_nt_kernel<2><<<grid, 256, 0, cs>>>(x, x_ld, a_f16, tmp, rank, in_dim, inv_scale); break;
        case 3: peft_proj_a_f32_nt_kernel<3><<<grid, 256, 0, cs>>>(x, x_ld, a_f16, tmp, rank, in_dim, inv_scale); break;
        case 4: peft_proj_a_f32_nt_kernel<4><<<grid, 256, 0, cs>>>(x, x_ld, a_f16, tmp, rank, in_dim, inv_scale); break;
        case 5: peft_proj_a_f32_nt_kernel<5><<<grid, 256, 0, cs>>>(x, x_ld, a_f16, tmp, rank, in_dim, inv_scale); break;
        case 6: peft_proj_a_f32_nt_kernel<6><<<grid, 256, 0, cs>>>(x, x_ld, a_f16, tmp, rank, in_dim, inv_scale); break;
        case 7: peft_proj_a_f32_nt_kernel<7><<<grid, 256, 0, cs>>>(x, x_ld, a_f16, tmp, rank, in_dim, inv_scale); break;
        default: peft_proj_a_f32_nt_kernel<8><<<grid, 256, 0, cs>>>(x, x_ld, a_f16, tmp, rank, in_dim, inv_scale); break;
    }
}

void launch_proj_a_f16(const __half* x_f16, int x_ld, const __half* a_f16, float* tmp, int rank, int in_dim,
                       float inv_scale, int nt, cudaStream_t cs) {
    const dim3 grid((unsigned) rank, 1u);
    switch (nt) {
        case 1: peft_proj_a_f16_nt_kernel<1><<<grid, 256, 0, cs>>>(x_f16, x_ld, a_f16, tmp, rank, in_dim, inv_scale); break;
        case 2: peft_proj_a_f16_nt_kernel<2><<<grid, 256, 0, cs>>>(x_f16, x_ld, a_f16, tmp, rank, in_dim, inv_scale); break;
        case 3: peft_proj_a_f16_nt_kernel<3><<<grid, 256, 0, cs>>>(x_f16, x_ld, a_f16, tmp, rank, in_dim, inv_scale); break;
        case 4: peft_proj_a_f16_nt_kernel<4><<<grid, 256, 0, cs>>>(x_f16, x_ld, a_f16, tmp, rank, in_dim, inv_scale); break;
        case 5: peft_proj_a_f16_nt_kernel<5><<<grid, 256, 0, cs>>>(x_f16, x_ld, a_f16, tmp, rank, in_dim, inv_scale); break;
        case 6: peft_proj_a_f16_nt_kernel<6><<<grid, 256, 0, cs>>>(x_f16, x_ld, a_f16, tmp, rank, in_dim, inv_scale); break;
        case 7: peft_proj_a_f16_nt_kernel<7><<<grid, 256, 0, cs>>>(x_f16, x_ld, a_f16, tmp, rank, in_dim, inv_scale); break;
        default: peft_proj_a_f16_nt_kernel<8><<<grid, 256, 0, cs>>>(x_f16, x_ld, a_f16, tmp, rank, in_dim, inv_scale); break;
    }
}

void launch_proj_b_add(const float* tmp, const __half* b_t_f16, float* y, int y_ld, int rank, int out_dim,
                       float inv_scale, int nt, cudaStream_t cs) {
    const dim3 grid((unsigned) ((out_dim + 255) / 256), 1u);
    switch (nt) {
        case 1: peft_proj_b_add_nt_kernel<1><<<grid, 256, 0, cs>>>(tmp, b_t_f16, y, y_ld, rank, out_dim, inv_scale); break;
        case 2: peft_proj_b_add_nt_kernel<2><<<grid, 256, 0, cs>>>(tmp, b_t_f16, y, y_ld, rank, out_dim, inv_scale); break;
        case 3: peft_proj_b_add_nt_kernel<3><<<grid, 256, 0, cs>>>(tmp, b_t_f16, y, y_ld, rank, out_dim, inv_scale); break;
        case 4: peft_proj_b_add_nt_kernel<4><<<grid, 256, 0, cs>>>(tmp, b_t_f16, y, y_ld, rank, out_dim, inv_scale); break;
        case 5: peft_proj_b_add_nt_kernel<5><<<grid, 256, 0, cs>>>(tmp, b_t_f16, y, y_ld, rank, out_dim, inv_scale); break;
        case 6: peft_proj_b_add_nt_kernel<6><<<grid, 256, 0, cs>>>(tmp, b_t_f16, y, y_ld, rank, out_dim, inv_scale); break;
        case 7: peft_proj_b_add_nt_kernel<7><<<grid, 256, 0, cs>>>(tmp, b_t_f16, y, y_ld, rank, out_dim, inv_scale); break;
        default: peft_proj_b_add_nt_kernel<8><<<grid, 256, 0, cs>>>(tmp, b_t_f16, y, y_ld, rank, out_dim, inv_scale); break;
    }
}

void free_dev(DevState& ds) {
    if (ds.d_arena) { cudaFree(ds.d_arena); ds.d_arena = nullptr; }
    if (ds.d_tmp_f32) { cudaFree(ds.d_tmp_f32); ds.d_tmp_f32 = nullptr; }
    if (ds.d_tmp_f16) { cudaFree(ds.d_tmp_f16); ds.d_tmp_f16 = nullptr; }
    if (ds.blas) { cublasDestroy(ds.blas); ds.blas = nullptr; }
    ds.pairs.clear();
    ds.uploaded = false;
}

bool upload_current_device(std::string& err) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) {
        err = "peft_lora: invalid CUDA device";
        return false;
    }
    DevState& ds = g_lora.devs[dev];
    if (ds.uploaded) return true;

    // Pack all FP16 weights into one contiguous device arena (aligned to 128 bytes = 64 halfs).
    size_t total_halfs = 0;
    for (const auto& hp : g_lora.host_pairs) {
        if (!hp.present) continue;
        total_halfs += (hp.a_f16.size() + 63u) & ~63ull;
        total_halfs += (hp.b_t_f16.size() + 63u) & ~63ull;
    }

    std::vector<uint16_t> host_arena(total_halfs, 0);
    ds.pairs.assign(g_lora.host_pairs.size(), DevLoraPair{});

    if (cudaMalloc(&ds.d_arena, total_halfs * sizeof(__half)) != cudaSuccess) {
        err = "peft_lora: cudaMalloc(arena) failed";
        free_dev(ds);
        return false;
    }

    size_t off = 0;
    for (size_t i = 0; i < g_lora.host_pairs.size(); ++i) {
        const auto& hp = g_lora.host_pairs[i];
        if (!hp.present) continue;
        DevLoraPair& dp = ds.pairs[i];
        dp.rank = hp.rank;
        dp.in_dim = hp.in_dim;
        dp.out_dim = hp.out_dim;
        dp.a_inv_scale = hp.a_inv_scale;
        dp.b_inv_scale = hp.b_inv_scale;

        std::memcpy(host_arena.data() + off, hp.a_f16.data(), hp.a_f16.size() * sizeof(uint16_t));
        dp.a_f16 = ds.d_arena + off;
        off += (hp.a_f16.size() + 63u) & ~63ull;

        std::memcpy(host_arena.data() + off, hp.b_t_f16.data(), hp.b_t_f16.size() * sizeof(uint16_t));
        dp.b_t_f16 = ds.d_arena + off;
        off += (hp.b_t_f16.size() + 63u) & ~63ull;
    }

    if (total_halfs > 0 &&
        cudaMemcpy(ds.d_arena, host_arena.data(), total_halfs * sizeof(__half), cudaMemcpyHostToDevice) !=
            cudaSuccess) {
        err = "peft_lora: cudaMemcpy(arena) failed";
        free_dev(ds);
        return false;
    }

    const size_t tmp_elems = (size_t) kNumTargets * (size_t) kChunkTok * (size_t) std::max(g_lora.max_rank, 1);
    if (cudaMalloc(&ds.d_tmp_f32, tmp_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ds.d_tmp_f16, tmp_elems * sizeof(__half)) != cudaSuccess) {
        err = "peft_lora: cudaMalloc(scratch) failed";
        free_dev(ds);
        return false;
    }

    if (cublasCreate(&ds.blas) != CUBLAS_STATUS_SUCCESS) {
        err = "peft_lora: cublasCreate failed";
        free_dev(ds);
        return false;
    }

    ds.uploaded = true;
    return true;
}

}  // namespace

bool peft_lora_loaded() { return g_lora.loaded; }

bool peft_lora_has(int64_t layer, PeftLoraTarget target) {
    if (!g_lora.loaded || layer < 0 || layer >= g_lora.n_layers) return false;
    return g_lora.host_pairs[slot_idx(layer, target)].present;
}

uint64_t peft_lora_digest() { return g_lora.digest; }

std::string peft_lora_summary() { return g_lora.summary; }

void peft_lora_free() {
    int prev_dev = 0;
    const bool have_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    for (int d = 0; d < kMaxDevices; ++d) {
        if (!g_lora.devs[d].uploaded) continue;
        if (cudaSetDevice(d) == cudaSuccess) free_dev(g_lora.devs[d]);
    }
    if (have_dev) (void) cudaSetDevice(prev_dev);
    g_lora = GlobalState{};
}

bool peft_lora_load(const std::string& path, float scale_mul, int64_t n_layers, int64_t n_embd, std::string& err) {
    peft_lora_free();
    if (path.empty()) {
        err = "peft_lora: empty path";
        return false;
    }

    std::string st_path = path;
    std::string cfg_path;
    const std::string ext = ".safetensors";
    if (path.size() >= ext.size() && path.compare(path.size() - ext.size(), ext.size(), ext) == 0) {
        cfg_path = join_path(dirname_of(path), "adapter_config.json");
    } else {
        st_path = join_path(path, "adapter_model.safetensors");
        cfg_path = join_path(path, "adapter_config.json");
    }

    if (!file_exists(st_path)) {
        err = "peft_lora: safetensors file not found at " + st_path;
        return false;
    }

    int cfg_r = 0;
    float cfg_alpha = 0.0f;
    bool use_rslora = false;
    if (file_exists(cfg_path)) {
        std::string cfg_text;
        JsonVal cfg_root;
        if (!read_file_text(cfg_path, cfg_text) || !parse_json(cfg_text, cfg_root) ||
            cfg_root.type != JsonVal::kObj) {
            err = "peft_lora: failed to parse " + cfg_path;
            return false;
        }
        auto it_r = cfg_root.obj.find("r");
        if (it_r != cfg_root.obj.end() && it_r->second.type == JsonVal::kNum) cfg_r = (int) it_r->second.num;
        auto it_a = cfg_root.obj.find("lora_alpha");
        if (it_a != cfg_root.obj.end() && it_a->second.type == JsonVal::kNum) cfg_alpha = (float) it_a->second.num;
        auto it_rs = cfg_root.obj.find("use_rslora");
        if (it_rs != cfg_root.obj.end() && it_rs->second.type == JsonVal::kBool) use_rslora = it_rs->second.b;
    }

    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_f32(st_path, tensors, err)) return false;

    struct RawPair {
        const HostTensor* a = nullptr;
        const HostTensor* b = nullptr;
    };
    std::vector<RawPair> raw((size_t) n_layers * (size_t) kNumTargets);
    int ignored = 0;

    for (const auto& kv : tensors) {
        int layer = -1;
        PeftLoraTarget target = PeftLoraTarget::Q;
        bool is_b = false;
        if (!parse_peft_qsa_name(kv.first, layer, target, is_b)) {
            ++ignored;
            continue;
        }
        if (layer < 0 || layer >= n_layers) {
            err = "peft_lora: layer index " + std::to_string(layer) + " out of range [0, " +
                  std::to_string(n_layers) + ")";
            return false;
        }
        RawPair& rp = raw[slot_idx(layer, target)];
        if (is_b) rp.b = &kv.second;
        else rp.a = &kv.second;
    }

    g_lora.n_layers = n_layers;
    g_lora.scale_mul = scale_mul;
    g_lora.host_pairs.assign((size_t) n_layers * (size_t) kNumTargets, HostLoraPair{});

    uint64_t digest = 14695981039346656037ull;
    digest = fnv1a_mix(digest, st_path.data(), st_path.size());
    digest = fnv1a_mix(digest, &scale_mul, sizeof(scale_mul));
    digest = fnv1a_mix(digest, &cfg_alpha, sizeof(cfg_alpha));

    size_t total_params = 0;
    std::vector<bool> layer_seen((size_t) n_layers, false);

    for (int64_t l = 0; l < n_layers; ++l) {
        for (int ti = 0; ti < kNumTargets; ++ti) {
            const PeftLoraTarget target = static_cast<PeftLoraTarget>(ti);
            const RawPair& rp = raw[slot_idx(l, target)];
            if (!rp.a && !rp.b) continue;
            if (!rp.a || !rp.b) {
                err = "peft_lora: incomplete A/B pair at layer " + std::to_string(l);
                peft_lora_free();
                return false;
            }
            if (rp.a->shape.size() != 2 || rp.b->shape.size() != 2) {
                err = "peft_lora: non-2D LoRA tensor at layer " + std::to_string(l);
                peft_lora_free();
                return false;
            }
            const int rank = (int) rp.a->shape[0];
            const int in_dim = (int) rp.a->shape[1];
            const int out_dim = (int) rp.b->shape[0];
            const int b_rank = (int) rp.b->shape[1];
            if (rank <= 0 || rank != b_rank) {
                err = "peft_lora: rank mismatch at layer " + std::to_string(l);
                peft_lora_free();
                return false;
            }
            if ((target == PeftLoraTarget::Q || target == PeftLoraTarget::K || target == PeftLoraTarget::V) &&
                in_dim != (int) n_embd) {
                err = "peft_lora: input dim " + std::to_string(in_dim) + " != n_embd " + std::to_string(n_embd);
                peft_lora_free();
                return false;
            }
            if (target == PeftLoraTarget::O && out_dim != (int) n_embd) {
                err = "peft_lora: o_proj out_dim " + std::to_string(out_dim) + " != n_embd " + std::to_string(n_embd);
                peft_lora_free();
                return false;
            }

            const float alpha = (cfg_alpha > 0.0f) ? cfg_alpha : (float) rank;
            const float denom = use_rslora ? std::sqrt((float) rank) : (float) rank;
            const float eff_scale = (alpha / denom) * scale_mul;

            const float a_scale = choose_f16_prescale(rp.a->data.data(), rp.a->data.size(), 1.0f);
            const float b_scale = choose_f16_prescale(rp.b->data.data(), rp.b->data.size(), eff_scale);

            HostLoraPair& hp = g_lora.host_pairs[slot_idx(l, target)];
            hp.present = true;
            hp.rank = rank;
            hp.in_dim = in_dim;
            hp.out_dim = out_dim;
            hp.a_inv_scale = 1.0f / a_scale;
            hp.b_inv_scale = 1.0f / b_scale;

            hp.a_f16.resize((size_t) rank * (size_t) in_dim);
            for (size_t i = 0; i < hp.a_f16.size(); ++i) {
                hp.a_f16[i] = f16_from_f32(rp.a->data[i] * a_scale);
            }

            // Transpose B [out_dim, rank] -> B_t [rank, out_dim] with pre-folded eff_scale * b_scale.
            hp.b_t_f16.resize((size_t) rank * (size_t) out_dim);
            const float b_mul = eff_scale * b_scale;
            for (int r = 0; r < rank; ++r) {
                for (int o = 0; o < out_dim; ++o) {
                    const float v = rp.b->data[(size_t) o * (size_t) rank + (size_t) r] * b_mul;
                    hp.b_t_f16[(size_t) r * (size_t) out_dim + (size_t) o] = f16_from_f32(v);
                }
            }

            g_lora.max_rank = std::max(g_lora.max_rank, rank);
            ++g_lora.n_pairs;
            if (!layer_seen[(size_t) l]) {
                layer_seen[(size_t) l] = true;
                ++g_lora.n_active_layers;
            }
            total_params += hp.a_f16.size() + hp.b_t_f16.size();
            digest = fnv1a_mix(digest, &l, sizeof(l));
            digest = fnv1a_mix(digest, &ti, sizeof(ti));
            digest = fnv1a_mix(digest, &rank, sizeof(rank));
            digest = fnv1a_mix(digest, hp.a_f16.data(), std::min<size_t>(hp.a_f16.size(), 64) * sizeof(uint16_t));
            digest = fnv1a_mix(digest, hp.b_t_f16.data(), std::min<size_t>(hp.b_t_f16.size(), 64) * sizeof(uint16_t));
        }
    }

    if (g_lora.n_pairs == 0) {
        err = "peft_lora: no supported QSA (q/k/v/o_proj) LoRA pairs found in " + st_path;
        peft_lora_free();
        return false;
    }

    g_lora.alpha = (cfg_alpha > 0.0f) ? cfg_alpha : (float) g_lora.max_rank;
    g_lora.digest = digest ? digest : 1ull;
    g_lora.loaded = true;

    if (!upload_current_device(err)) {
        peft_lora_free();
        return false;
    }

    const double vram_mib = (double) (total_params * 2ull) / (1024.0 * 1024.0);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "peft:r=%d,alpha=%.4g,scale=%.4g,layers=%d,pairs=%d,vram=%.1fMiB",
                  cfg_r > 0 ? cfg_r : g_lora.max_rank, g_lora.alpha, scale_mul, g_lora.n_active_layers, g_lora.n_pairs,
                  vram_mib);
    g_lora.summary = buf;
    std::fprintf(stderr, "strata: loaded PEFT LoRA (%s)%s\n", g_lora.summary.c_str(),
                 ignored > 0 ? " [non-QSA tensors ignored]" : "");
    return true;
}

bool peft_lora_replicate(std::string& err) {
    if (!g_lora.loaded) return true;
    return upload_current_device(err);
}

void peft_lora_add_f32(const float* x, int x_ld, float* y, int y_ld, int64_t layer, PeftLoraTarget target, int n_tok,
                       void* stream) {
    if (!g_lora.loaded || n_tok <= 0 || layer < 0 || layer >= g_lora.n_layers) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) return;
    const DevState& ds = g_lora.devs[dev];
    if (!ds.uploaded) return;
    const DevLoraPair& dp = ds.pairs[slot_idx(layer, target)];
    if (!dp.a_f16 || !dp.b_t_f16) return;
    if (x_ld <= 0) x_ld = dp.in_dim;
    if (y_ld <= 0) y_ld = dp.out_dim;

    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const size_t t_stride = (size_t) kChunkTok * (size_t) std::max(g_lora.max_rank, 1);
    float* tmp = ds.d_tmp_f32 + (size_t) static_cast<int>(target) * t_stride;

    for (int t0 = 0; t0 < n_tok; t0 += kMaxDecodeTok) {
        const int nt = std::min(kMaxDecodeTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        launch_proj_a_f32(xp, x_ld, dp.a_f16, tmp, dp.rank, dp.in_dim, dp.a_inv_scale, nt, cs);
        launch_proj_b_add(tmp, dp.b_t_f16, yp, y_ld, dp.rank, dp.out_dim, dp.b_inv_scale, nt, cs);
    }
}

void peft_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int64_t layer, PeftLoraTarget target,
                       int n_tok, void* stream) {
    if (!g_lora.loaded || n_tok <= 0 || layer < 0 || layer >= g_lora.n_layers) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) return;
    const DevState& ds = g_lora.devs[dev];
    if (!ds.uploaded) return;
    const DevLoraPair& dp = ds.pairs[slot_idx(layer, target)];
    if (!dp.a_f16 || !dp.b_t_f16) return;
    if (x_ld <= 0) x_ld = dp.in_dim;
    if (y_ld <= 0) y_ld = dp.out_dim;

    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const size_t t_stride = (size_t) kChunkTok * (size_t) std::max(g_lora.max_rank, 1);
    float* tmp_f32 = ds.d_tmp_f32 + (size_t) static_cast<int>(target) * t_stride;
    __half* tmp_f16 = ds.d_tmp_f16 + (size_t) static_cast<int>(target) * t_stride;
    const __half* xh = reinterpret_cast<const __half*>(x_f16);

    if (n_tok < kCublasMinTok) {
        launch_proj_a_f16(xh, x_ld, dp.a_f16, tmp_f32, dp.rank, dp.in_dim, dp.a_inv_scale, n_tok, cs);
        launch_proj_b_add(tmp_f32, dp.b_t_f16, y, y_ld, dp.rank, dp.out_dim, dp.b_inv_scale, n_tok, cs);
        return;
    }

    cublasSetStream(ds.blas, cs);
    const float zero = 0.0f;
    const float one = 1.0f;
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const __half* xp = xh + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;

        // 1. tmp_f32 [rank, nt] (col-major) = a_inv_scale * A_f16^T [rank, in_dim] * x_f16 [in_dim, nt]
        cublasGemmEx(ds.blas, CUBLAS_OP_T, CUBLAS_OP_N, dp.rank, nt, dp.in_dim, &dp.a_inv_scale, dp.a_f16, CUDA_R_16F,
                     dp.in_dim, xp, CUDA_R_16F, x_ld, &zero, tmp_f32, CUDA_R_32F, dp.rank, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT);

        // 2. Narrow tmp_f32 -> tmp_f16
        const int ne = nt * dp.rank;
        f32_to_f16_kernel<<<(ne + 255) / 256, 256, 0, cs>>>(tmp_f32, tmp_f16, ne);

        // 3. y [out_dim, nt] (col-major, ld=y_ld) += b_inv_scale * B_t_f16 [out_dim, rank] * tmp_f16 [rank, nt]
        cublasGemmEx(ds.blas, CUBLAS_OP_N, CUBLAS_OP_N, dp.out_dim, nt, dp.rank, &dp.b_inv_scale, dp.b_t_f16,
                     CUDA_R_16F, dp.out_dim, tmp_f16, CUDA_R_16F, dp.rank, &one, yp, CUDA_R_32F, y_ld,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
}

}  // namespace strata::kernels
