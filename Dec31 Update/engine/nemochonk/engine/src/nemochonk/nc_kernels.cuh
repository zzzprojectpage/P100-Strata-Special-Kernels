// engine/src/nemochonk/nc_kernels.cuh - Native multi-SM (sm_75..sm_120) CUDA kernel interface for Mistral 5 NemoChonk.
#pragma once

#include "nc_gguf.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::nemochonk {

// Runtime SM capability query (cached per device): true on sm_80+ (Ampere/Ada/Hopper/Blackwell), false on sm_75 (Turing)
bool nc_device_has_bf16_tc(int dev_id);
int  nc_device_sm_version(int dev_id);

// Decode Q8_1 activation image geometry (16-byte aligned: int8 q[K], float d[K/32], float s[K/32])
inline size_t nc_act_img_dsz(int K) noexcept {
    return ((((size_t)(K >> 5)) * 4u) + 15u) & ~size_t(15);
}
inline size_t nc_act_img_col_bytes(int K) noexcept {
    return (size_t)K + 2u * nc_act_img_dsz(K);
}

// Planar Q8_P weight geometry: 256B-aligned int8 qs[N*K] followed by fp16 d[N*(K/32)]
inline size_t nc_q8p_qs_bytes(int N, int K) noexcept {
    return (((size_t)N * (size_t)K) + 255u) & ~size_t(255);
}
inline size_t nc_q8p_total_bytes(int N, int K) noexcept {
    return nc_q8p_qs_bytes(N, K) + (size_t)N * (size_t)(K >> 5) * sizeof(uint16_t);
}

// Planar Q4_P weight geometry: 256B-aligned split-half 4-bit qs[N*(K/2)] followed by fp16 d[N*(K/32)]
inline size_t nc_q4p_qs_bytes(int N, int K) noexcept {
    return (((size_t)N * (size_t)(K >> 1)) + 255u) & ~size_t(255);
}
inline size_t nc_q4p_total_bytes(int N, int K) noexcept {
    return nc_q4p_qs_bytes(N, K) + (size_t)N * (size_t)(K >> 5) * sizeof(uint16_t);
}

// Planar Q6_P weight geometry (6.50 bpw G32): 256B-aligned 4-bit lo[N*(K/2)] + 2-bit hi[N*(K/4)] + fp16 d[N*(K/32)]
inline size_t nc_q6p_lo_bytes(int N, int K) noexcept {
    return (((size_t)N * (size_t)(K >> 1)) + 255u) & ~size_t(255);
}
inline size_t nc_q6p_hi_bytes(int N, int K) noexcept {
    return (((size_t)N * (size_t)(K >> 2)) + 255u) & ~size_t(255);
}
inline size_t nc_q6p_qs_bytes(int N, int K) noexcept {
    return nc_q6p_lo_bytes(N, K) + nc_q6p_hi_bytes(N, K);
}
inline size_t nc_q6p_total_bytes(int N, int K) noexcept {
    return nc_q6p_qs_bytes(N, K) + (size_t)N * (size_t)(K >> 5) * sizeof(uint16_t);
}

// ---- Wide Residual (3 FP32 streams) ----
void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams,
                              int T, int H, int R, cudaStream_t stream);

void nc_wide_read_rmsnorm(const float* streams, const float* d_read_param,
                          const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                          int T, int H, int R, float eps, cudaStream_t stream,
                          bool prebaked = false, uint8_t* out_act_q8 = nullptr);

void nc_wide_write(float* streams, const __nv_bfloat16* update,
                   const __nv_bfloat16* extra_update,
                   const float* d_write_param, const float* d_ret_param,
                   float max_forget, int T, int H, int R, cudaStream_t stream,
                   bool prebaked = false);

// ---- Norms, Activations, Elementwise & Fused Projection Splitters ----
void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                     __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream);

void nc_rmsnorm_bf16_strided(const __nv_bfloat16* in, const __nv_bfloat16* w,
                             __nv_bfloat16* out, int T, int H, int out_stride,
                             float eps, cudaStream_t stream);

void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w,
                            __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                            uint8_t* out_act_q8 = nullptr);

void nc_add_rmsnorm_f32_to_bf16_zero(float* accum, const float* add_opt,
                                     const __nv_bfloat16* w, __nv_bfloat16* out,
                                     int T, int H, float eps, cudaStream_t stream,
                                     uint8_t* out_act_q8 = nullptr);

void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                       const __nv_bfloat16* b, __nv_bfloat16* out,
                       int T, int H, float eps, cudaStream_t stream,
                       uint8_t* out_act_q8 = nullptr);

void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream,
                              uint8_t* out_act_q8 = nullptr, int K_per_tok = 0,
                              uint32_t* out_nz_mask = nullptr);

void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                 __nv_bfloat16* out, int64_t n, cudaStream_t stream);

void nc_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream);

void nc_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, cudaStream_t stream,
                    uint8_t* out_act_q8 = nullptr);

void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                    __nv_bfloat16* out, int T, int H, cudaStream_t stream);

void nc_mtp_norm_concat_bf16(const __nv_bfloat16* emb, const __nv_bfloat16* norm_e,
                             const __nv_bfloat16* prev_h, const __nv_bfloat16* norm_h,
                             __nv_bfloat16* out_concat, int T, int H, float eps,
                             cudaStream_t stream);

void nc_mtp_add2_rmsnorm_bf16(const __nv_bfloat16* res, const __nv_bfloat16* routed,
                              const __nv_bfloat16* shared, const __nv_bfloat16* w_final,
                              __nv_bfloat16* out_h, int T, int H, float eps,
                              cudaStream_t stream);

// Deinterleave fused [T, N_total] into contiguous output buffers (used for T>1 prefill; T=1 is zero-copy!)
void nc_split_6_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4,
                     __nv_bfloat16* o5, int d5,
                     int T, cudaStream_t stream);

void nc_split_5_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4,
                     int T, cudaStream_t stream);

void nc_split_4_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     int T, cudaStream_t stream);

void nc_split_2_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     int T, cudaStream_t stream);

// ---- BF16 Linear Projections (Vectorized GEMV for M<=4, cuBLAS BF16-TC on sm_80+ / FP16-TC on sm_75 for M>4) ----
void nc_bf16_linear(cublasHandle_t handle,
                    const __nv_bfloat16* A, const __nv_bfloat16* W,
                    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream,
                    __nv_bfloat16* sm75_scratch = nullptr);

void nc_bf16_linear_f32(cublasHandle_t handle,
                        const __nv_bfloat16* A, const __nv_bfloat16* W,
                        float* C, int M, int N, int K, cudaStream_t stream,
                        __nv_bfloat16* sm75_scratch = nullptr);

// Unified dense linear weight: supports BF16, FP8-E4M3 block-32, F16, F32, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K
struct NcLinearWeight {
    NcQuantType    qtype  = NcQuantType::BF16;
    __nv_bfloat16* bf16   = nullptr;      // [N, K] BF16 when qtype == BF16
    union {
        uint8_t*   raw    = nullptr;      // [N, row_bytes] for FP8_B32 / F16 / F32 / Q*_K / Q8_0
        uint8_t*   fp8;                   // alias for FP8_B32 callers
    };
    uint8_t*       e8m0   = nullptr;      // [N, K/32] UE8M0 block scales when qtype == FP8_B32
    int            N      = 0;
    int            K      = 0;
    bool           is_fp8 = false;        // kept in sync with qtype == FP8_B32 for unit tests
    bool           is_col = false;        // true when Q8_P is stored column-major [K,N]+[K/32,N] for sparse-W2
    bool           is_q44 = false;        // P6-12: true when Q8_P is repacked in-place as [hi4|lo4|d16] 4+4C split-plane
    uint16_t*      q44_wln = nullptr;     // [N] strict round-UP FP16 >= ||w_lo[r]||_2
    uint8_t*       q44_scr = nullptr;     // scratch: surv_ids[16384] + surv_cnt + xnorm[6] + gmax_lb[6]
};

bool nc_shared_sparse_w2_enabled();
uint32_t* nc_get_shared_nz_mask_buf(int dev, int nb_cols);
void nc_prealloc_nz_mask_buf(int dev, size_t n_u32);
void nc_prealloc_shared_w2_f32_buf(int dev, size_t n_floats);
void nc_prealloc_q8p_ah_scratch(int dev, size_t need_halves);
bool nc_q8p_to_col_inplace(NcLinearWeight& w, cudaStream_t stream = 0);

// Dispatch ANY NcLinearWeight type (optional pre-quantized Q8_1 activation image A_act_img + scratch act_scratch)
void nc_linear(cublasHandle_t handle,
               const __nv_bfloat16* A, const NcLinearWeight& W,
               __nv_bfloat16* C, int M,
               __nv_bfloat16* scratch, cudaStream_t stream,
               const uint8_t* A_act_img = nullptr, uint8_t* act_scratch = nullptr,
               size_t scratch_elems = 0);

void nc_linear_f32(cublasHandle_t handle,
                   const __nv_bfloat16* A, const NcLinearWeight& W,
                   float* C, int M,
                   __nv_bfloat16* scratch, cudaStream_t stream,
                   const uint8_t* A_act_img = nullptr, uint8_t* act_scratch = nullptr,
                   size_t scratch_elems = 0);

// ---- K-Quant DP4A / Prefill Dequant / MoE K-Quant CUDA API (nc_kquant_kernels.cu) ----
void nc_quant_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img,
                              int M, int K, cudaStream_t stream);

void nc_dequant_to_bf16(NcQuantType qt, const uint8_t* src, __nv_bfloat16* dst,
                        int64_t total_elems, cudaStream_t stream);

void nc_dequant_to_f16(NcQuantType qt, const uint8_t* src, __half* dst,
                       int64_t total_elems, cudaStream_t stream);

// Fused sm_60 HFMA2 2D-tiled short-M (M=17..64) GEMM for planar Q8_P / Q4_P (avoids HBM2 dequant bloat).
// Returns true if launched, false if alignment/dim/range falls back to dequant + cublasHgemm.
bool nc_q8p_gemm_short_sm60(const __nv_bfloat16* A, const uint8_t* W_raw, __nv_bfloat16* C,
                            int M, int N, int K, cudaStream_t stream);
bool nc_q4p_gemm_short_sm60(const __nv_bfloat16* A, const uint8_t* W_raw, __nv_bfloat16* C,
                            int M, int N, int K, cudaStream_t stream);

void nc_kquant_linear(cublasHandle_t handle,
                      const __nv_bfloat16* A, const uint8_t* A_act_img,
                      const NcLinearWeight& W, __nv_bfloat16* C, int M,
                      __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                      cudaStream_t stream, size_t scratch_elems = 0);

void nc_kquant_linear_f32(cublasHandle_t handle,
                          const __nv_bfloat16* A, const uint8_t* A_act_img,
                          const NcLinearWeight& W, float* C, int M,
                          __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                          cudaStream_t stream, size_t scratch_elems = 0);

// Indexed Q8_P GEMV (for draft-vocab shortlist lm_head: computes logits only for N_sub row_ids)
void nc_q8p_indexed_linear_f32(const __nv_bfloat16* A, const NcLinearWeight& W,
                               const int32_t* d_row_ids, int N_sub, float* C,
                               int M, cudaStream_t stream);

// Fused persistent sm_60 Q8_P lm_head + argmax (M=1..4, optional indexed shortlist & optional max_prob for adaptive MTP).
// Writes ZERO full logits to HBM2 (uses scratch_logits for <=8 KB CTA partials). 577-585 GB/s, 0 spills, bit-exact!
bool nc_q8p_lmhead_argmax_f32(const __nv_bfloat16* A, const NcLinearWeight& W,
                              const int32_t* d_row_ids, int N_sub, int M,
                              float* scratch_logits, int32_t* d_out_ids, float* d_out_vals,
                              float* d_out_probs, cudaStream_t stream);

// Fused zero-logits-write sm_60 Q8_P lm_head + exact min_p candidate compaction into NcSamplePack.
// For M=1..3 (K%512==0): eliminates ALL d_logits HBM2 writes + ALL nc_argmax_f32 + ALL nc_filter_logits_minp_pack_f32!
// d_meta_scratch >= 6*256*2 + 12 floats; d_sup_{ids,vals} hold 3*sup_cap elems (e.g. inside d_cand_{ids,vals}+16384).
// On rare overflow (sup_cnt > sup_cap), writes d_out_pack[m].cnt = -1 for lossless host fallback.
struct NcSamplePack;
bool nc_q8p_lmhead_minp_f32(const __nv_bfloat16* A, const NcLinearWeight& W,
                            int M, float delta_cut,
                            float* d_meta_scratch,
                            int32_t* d_sup_ids, float* d_sup_vals, int sup_cap,
                            int32_t* d_ovf_ids, float* d_ovf_vals, int max_cands,
                            NcSamplePack* d_out_pack, cudaStream_t stream,
                            float* d_dot_hi_buf = nullptr);

// ---- GDP (Gated Delta Product, num_householder=3, conv_k=4, mamba2 output gate) ----
void nc_gdp_conv1d_silu(const __nv_bfloat16* in, __nv_bfloat16* out,
                        __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
                        int T, int C, cudaStream_t stream,
                        __nv_bfloat16* conv_hist = nullptr);

void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                            const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                            const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                            int T, cudaStream_t stream,
                            __nv_bfloat16* q_hist = nullptr, __nv_bfloat16* k_hist = nullptr, __nv_bfloat16* v_hist = nullptr);

void nc_gdp_split6_conv1d_silu_qkv(const __nv_bfloat16* fused,
                                   __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                                   __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                                   __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                                   __nv_bfloat16* g_out, int dg,
                                   __nv_bfloat16* d_out, int dd,
                                   __nv_bfloat16* b_out, int db,
                                   int T, cudaStream_t stream,
                                   __nv_bfloat16* q_hist = nullptr, __nv_bfloat16* k_hist = nullptr, __nv_bfloat16* v_hist = nullptr);

// P7-6: compact FP32 delta layout per token per GDP layer (dk=128, dv=64, n_hh=3):
//   dc[H_pad] + kh[3 * H * 128] + dl[3 * H * 64], 16B-aligned when H_pad = (H + 3) & ~3.
inline size_t nc_gdp_pp_delta_floats(int H) {
    const size_t h_pad = ((size_t)H + 3u) & ~3u;
    return h_pad + (size_t)H * 3u * 128u + (size_t)H * 3u * 64u;
}

void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound, cudaStream_t stream,
                       float* ssm_hist = nullptr, bool neg_exp_a_prebaked = false, bool hh_outer = false,
                       cublasHandle_t cublas = nullptr, void* wy_scratch = nullptr, size_t wy_scratch_bytes = 0,
                       float* ssm_alt = nullptr, float* ssm_delta = nullptr);

void nc_gdp_replay_delta(float* ssm_state, const float* ssm_delta,
                         int n_steps, int n_heads, cudaStream_t stream);

void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z,
                         const __nv_bfloat16* w, __nv_bfloat16* out,
                         int T, int n_heads, int head_v_dim, float eps, cudaStream_t stream,
                         uint8_t* out_act_q8 = nullptr);

// ---- DSA Lightning Indexer + Sparse/Full MQA Attention (NoPE, n_kv=1, d=256) ----
void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                        __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                        int pos_start, int T, int head_dim, cudaStream_t stream,
                        int ring_cap = 0);

void nc_idx_k_cache_append(const __nv_bfloat16* k_idx, __nv_bfloat16* idx_k_cache,
                           int pos_start, int T, int idx_dim, cudaStream_t stream,
                           int ring_cap = 0);

// Fused 1-CTA DSA split + KV cache append + idx_k LayerNorm + idx_k cache append.
// When fused_in != nullptr (fused_in_mode == 5, T > 1 or T == 1): reads [q, k, v, ik, iw]
// from fused_in and writes o_q (optional), k_cache, v_cache, idx_k_cache (optional), o_iw (optional).
// When fused_in == nullptr: reads separate p_k, p_v, p_ik and writes k_cache, v_cache, idx_k_cache.
// Optional d_pos_start overrides pos_start on device for static CUDA Graph capture.
// Returns true if fused kernel was launched, false if alignment/dim requirements fell back.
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
                               int T, int ring_cap, cudaStream_t stream);

void nc_dsa_indexer_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                         const __nv_bfloat16* idx_k_cache,
                         float* score_scratch, int32_t* topk_out,
                         int pos_start, int T, int idx_heads, int idx_dim, int topk,
                         cudaStream_t stream, uint32_t* topk_scratch = nullptr,
                         cublasHandle_t cublas = nullptr,
                         void* pf_scratch = nullptr,
                         size_t pf_scratch_bytes = 0);

void nc_dsa_indexer_topk_chunked(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                 const __nv_bfloat16* idx_k_cache,
                                 float* score_scratch, int32_t* topk_out,
                                 int pos_start, int T, int tile_T, int idx_heads, int idx_dim, int topk,
                                 cudaStream_t stream, uint32_t* topk_scratch = nullptr,
                                 cublasHandle_t cublas = nullptr,
                                 void* pf_scratch = nullptr,
                                 size_t pf_scratch_bytes = 0);

void nc_mqa_attention(const __nv_bfloat16* q,
                      const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                      const int32_t* sparse_idx, int topk,
                      __nv_bfloat16* out,
                      float* split_out_scratch, float* split_ml_scratch,
                      int pos_start, int T, int n_heads, int head_dim,
                      cudaStream_t stream,
                      uint8_t* out_act_q8 = nullptr,
                      cublasHandle_t cublas = nullptr,
                      void* pf_scratch = nullptr,
                      size_t pf_scratch_bytes = 0);

// ---- Latent Shortcut MoE Router & Native CUDA MXFP4 / K-Quant / Strata S_K Routed Experts ----
void nc_moe_router_topk(const float* router_logits, const float* router_biases,
                        int32_t* topk_ids, float* topk_weights,
                        int T, int E, int K, float routed_scale,
                        bool bias_in_score_space, cudaStream_t stream,
                        const int32_t* d_vram_mask = nullptr, int K_select = 0,
                        float vram_bias = 0.0f);

void nc_mxfp4_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const uint8_t* const* d_s2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream);

struct GpuExpertGroup {
    const uint8_t* w1_packed;
    const uint8_t* w1_scale;
    const uint8_t* w2_packed;
    const uint8_t* w2_scale;
    int32_t tok_offset;
    int32_t count;        // 1..8 tokens in this group
};

void nc_mxfp4_w1_act_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    __nv_bfloat16* inter_out,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream,
    int max_grp_cnt = 8);

bool nc_gpu_sparse_w2_enabled();

void nc_mxfp4_transpose_w2_col(
    const uint8_t* src_p, const uint8_t* src_s,
    uint8_t* dst_p, uint8_t* dst_s,
    int L, int I);

struct GpuW1OnlyJob {
    const uint8_t* w1_packed;
    const uint8_t* w1_scale;
    uint16_t*      nz_rows_map;
    float*         nz_hs_map;
    int32_t        tok_id;
    float          router_wt;
};

void nc_mxfp4_w1_only_compact_soa(
    const __nv_bfloat16* latent_in,
    const GpuW1OnlyJob* d_jobs, int n_jobs,
    int32_t* d_counts, int32_t* h_counts_mapped,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, int max_nz = 4096);

void nc_mxfp4_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    int max_grp_cnt = 8,
    bool w2_col = false);

struct GpuExpertGemmBatch {
    const uint8_t* w1_packed;
    const uint8_t* w1_scale;
    const uint8_t* w2_packed;
    const uint8_t* w2_scale;
    int32_t tok_offset;
    int32_t count;
};

void nc_mxfp4_experts_gpu_hgemm_batches(
    cublasHandle_t handle,
    const __nv_bfloat16* latent_in,
    const GpuExpertGemmBatch* h_batches, int n_batches,
    const int32_t* d_group_tok_ids, const float* d_group_weights,
    __nv_bfloat16* scratch, size_t scratch_elems,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    bool w2_col = false);

void nc_kquant_experts_gpu_batched(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    const uint8_t* latent_act_pre = nullptr);

void nc_kquant_experts_gpu_grouped(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream);

// ---- Native CUDA Strata S_K (S4_K / S3_K / S2_K) fwht64 + Q8_1_G64 + DP4A GEMV ----
struct NcBlockQ8_1_G64 {
    int8_t qs[64];
    float d;
    float s;
};

void nc_fwht64_quant_q8_1_gpu(const float* x, NcBlockQ8_1_G64* out, int T, int K, cudaStream_t stream);

void nc_sk_gemv_gpu(const uint8_t* weights, int sk_bits,
                    const NcBlockQ8_1_G64* x_q8, float* out,
                    int nrows, int ncols, cudaStream_t stream);

// Packed contiguous D2H struct for lossless min_p sampling (1 DMA descriptor instead of 5)
static constexpr int NC_SAMPLE_PACK_PREFETCH = 384;
struct alignas(16) NcSamplePack {
    int32_t cnt;
    int32_t max_id;
    float   max_v;
    int32_t pad;
    int32_t ids[NC_SAMPLE_PACK_PREFETCH];
    float   vals[NC_SAMPLE_PACK_PREFETCH];
};

// Fast GPU argmax for greedy decoding.
// Note: d_out_id/d_out_val must hold >= 113 elements (scratch at +1..+112).
// Optional d_zero_cnt is zeroed in the epilogue; optional d_pack gets {cnt=0, max_id, max_v, pad=0}.
// Optional d_done (must start at 0, self-resets to 0) fuses reduction into a single kernel launch.
void nc_argmax_f32(const float* logits, int V, int32_t* d_out_id, float* d_out_val,
                   cudaStream_t stream, int32_t* d_zero_cnt = nullptr,
                   NcSamplePack* d_pack = nullptr, int32_t* d_done = nullptr);

// Fast GPU min_p candidate compaction for lossless speculative sampling (warp-aggregated atomic)
void nc_filter_logits_minp_f32(const float* logits, int V,
                               const float* d_max_val, float delta_cut,
                               int32_t* d_cand_ids, float* d_cand_vals,
                               int32_t* d_cand_cnt, int max_cands,
                               cudaStream_t stream, bool skip_zero_cnt = false);

// Warp-aggregated min_p compaction into NcSamplePack (idx < 384) + overflow buffer (idx >= 384).
// Expects d_pack->{cnt=0, max_id, max_v} to be populated by nc_argmax_f32(..., d_pack).
void nc_filter_logits_minp_pack_f32(const float* logits, int V,
                                    float delta_cut, NcSamplePack* d_pack,
                                    int32_t* d_ovf_ids, float* d_ovf_vals,
                                    int max_cands, cudaStream_t stream);

// Asymmetric Peer Experts direct hardware signaling (mapped portable host flags, zero host sync)
void nc_peer_copy_and_signal(const float* src, float* dst_mapped, int n_floats,
                             int* d_blocks_finished, uint32_t* d_flag_dev, uint32_t val,
                             cudaStream_t stream);

// CAN_MAP_HOST zero-copy doorbell + fused add + RMSNorm + zero(accum) for T<=4, H<=1024.
// Polls d_done_flag >= want_val with 400-cycle clock64() backoff, honors d_abort_dev & timeout_ns,
// then float4 zero-copy loads d_mapped_cpu_out straight over PCIe into accum + RMSNorm -> BF16.
void nc_wait_add_rmsnorm_f32_to_bf16_zero(
    const volatile uint32_t* d_done_flag, uint32_t want_val,
    const volatile uint32_t* d_abort_dev, uint64_t timeout_ns, uint32_t* d_timed_out,
    float* accum, const float* d_mapped_cpu_out,
    const __nv_bfloat16* w, __nv_bfloat16* out,
    int T, int H, float eps, cudaStream_t stream,
    uint8_t* out_act_q8 = nullptr);

void nc_ring_doorbell_u32(uint32_t* d_flag_dev, uint32_t val, cudaStream_t stream);

// Pure-GPU M5N_MIRROR hot MoE packet builder + optional doorbell ring for static CUDA Graph capture.
// Packs hot (expert, tok) pairs into d_groups[0..max_groups-1], sets count=0 for idle slots so
// static grid.y=max_groups kernels early-exit in 2 cycles.
void nc_moe_build_hot_pkt_and_doorbell(
    const int32_t* d_topk_ids, const float* d_topk_wts,
    const int32_t* d_exp_to_slot, const uint8_t* d_pool_base,
    size_t slab_bytes, size_t off_w1s, size_t off_w2p, size_t off_w2s,
    int T, int K, int max_groups,
    GpuExpertGroup* d_groups, int32_t* d_group_tok_ids, float* d_group_weights,
    int32_t* d_n_hot_groups,
    uint32_t* d_doorbell_req, uint32_t req_val,
    cudaStream_t stream);

void nc_wait_flag_ge(const volatile uint32_t* d_flag_dev, uint32_t want_val, cudaStream_t stream,
                     const volatile uint32_t* d_abort_dev = nullptr,
                     uint64_t timeout_ns = 5000000000ULL,
                     uint32_t* d_timed_out = nullptr);


// ============================================================================
// R5 Phase 1: Lossless (KL=0.000) Hybrid GDP+DSA Tree Verification + Top-3 LM-Head
// ============================================================================
struct alignas(16) NcTreeMeta {
    int8_t  parent[8];     // parent[0] = -1, topological parent[t] < t
    uint8_t tree_mask[8];  // bit j = node t attends to tree node j (0 <= j < T)
    int8_t  fork_save[8];  // 0..1 to snapshot post-node-t state, -1 otherwise
    int8_t  fork_load[8];  // 0..1 to load pre-node-t state (parent), -1 otherwise
};
static_assert(sizeof(NcTreeMeta) == 32, "NcTreeMeta must be 32 bytes");

struct NcGdpCommitPtrs {
    float* ssm;
    float* ssm_hist;
    __nv_bfloat16* q_c;
    __nv_bfloat16* q_h;
    __nv_bfloat16* k_c;
    __nv_bfloat16* k_h;
    __nv_bfloat16* v_c;
    __nv_bfloat16* v_h;
};

static inline uint64_t nc_pack_tree_mask_u64(const uint8_t tree_mask[8]) {
    uint64_t m = 0ull;
    for (int t = 0; t < 8; ++t) m |= ((uint64_t)tree_mask[t]) << (t * 8);
    return m;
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
    cudaStream_t stream);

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
    cudaStream_t stream);

void nc_gdp_recurrence_128x8_tree(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
    const float* A_log, const float* dt_bias,
    float* ssm_state, __nv_bfloat16* out,
    int T, int H, int n_hh, float decay_lower_bound,
    NcTreeMeta meta, float* ssm_hist,
    bool neg_exp_a_prebaked, bool hh_outer, cudaStream_t stream);

void nc_gdp_recurrence_128x8_tree_ptr(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
    const float* A_log, const float* dt_bias,
    float* ssm_state, __nv_bfloat16* out,
    int T, int H, int n_hh, float decay_lower_bound,
    const NcTreeMeta* d_meta, float* ssm_hist,
    bool neg_exp_a_prebaked, bool hh_outer, cudaStream_t stream);

void nc_gdp_tree_commit(
    const NcGdpCommitPtrs* d_ptrs, int n_layers,
    int winner, int T, int H, int dk, int dv,
    int dq, int dk_conv, int dv_conv,
    cudaStream_t stream);

void nc_dsa_topk_select_only(
    const float* score_scratch, int32_t* topk_out,
    int pos_start, int T, int topk,
    cudaStream_t stream, uint32_t* topk_scratch,
    int cand_stride = 0);

struct alignas(16) NcDsaMeta {
    int32_t  pos_start;
    int32_t  score_stride;
    uint64_t tree_mask_packed;
};
static_assert(sizeof(NcDsaMeta) == 16, "NcDsaMeta must be 16 bytes");

bool nc_dsa_graph_262k_enabled() noexcept;
int  nc_r16c_nb_fixed_p2(int T) noexcept;
void nc_dsa_topk_select_only_ptr(
    const float* score_scratch, int32_t* topk_out,
    const NcDsaMeta* d_meta, int T, int topk,
    cudaStream_t stream, uint32_t* topk_scratch,
    int cand_stride, bool use_long_hist, int nb_fixed,
    bool use_p2_hist = false);

void nc_dsa_indexer_scores_tree(
    const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
    const __nv_bfloat16* idx_k_cache, float* scores,
    int pos_start, int T, int score_stride, int idx_heads,
    float w_scale, uint64_t tree_mask_packed, cudaStream_t stream);

void nc_dsa_indexer_scores_tree_ptr(
    const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
    const __nv_bfloat16* idx_k_cache, float* scores,
    const NcDsaMeta* d_meta, int T, int idx_heads,
    float w_scale, int fixed_grid, bool use_r2_pers, cudaStream_t stream);

void nc_mqa_attention_tree(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int32_t* sparse_idx, int topk,
    __nv_bfloat16* out, float* split_out_scratch, float* split_ml_scratch,
    int pos_start, int T, int n_heads, int head_dim,
    uint64_t tree_mask_packed, cudaStream_t stream,
    uint8_t* out_act_q8 = nullptr, int K_tot = 0, int max_kv_hint = 0, int ring_cap = 0);

void nc_mqa_attention_tree_ptr(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int32_t* sparse_idx, int topk,
    __nv_bfloat16* out, float* split_out_scratch, float* split_ml_scratch,
    const NcDsaMeta* d_meta, int T, int n_heads, int head_dim,
    int n_splits_fixed, cudaStream_t stream,
    uint8_t* out_act_q8 = nullptr, int K_tot = 0, int ring_cap = 0);

void nc_dsa_tree_compact_kv(
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, __nv_bfloat16* idx_k_cache,
    int pos_start, int kv_dim, int idx_dim,
    uint64_t path_packed, int n_copy, cudaStream_t stream);

bool nc_q8p_lmhead_top3_f32(
    const __nv_bfloat16* A, const NcLinearWeight& W,
    const int32_t* d_row_ids, int N_sub, int M,
    float* scratch_logits, int32_t* d_out_ids, float* d_out_probs,
    float* d_out_vals, cudaStream_t stream, float inv_temp = 1.0f);

bool nc_q4p_lmhead_top3_tail_q8p_f32(
    const __nv_bfloat16* A, const NcLinearWeight& W_q4p,
    const NcLinearWeight* W_q8p_tail, const int32_t* d_tail_row_ids, int n_tail,
    int N_base, int M,
    float* scratch_logits, int32_t* d_out_ids, float* d_out_probs,
    float* d_out_vals, cudaStream_t stream, float inv_temp = 1.0f);

// Exact [KL=0] double-precision full-vocab softmax + chunked residual sampling
// (eliminates 3 MiB D2H + CPU std::sort(262,144) on min_p==0.0 or Q44 overflow).
static constexpr int NC_FV_BLOCKS = 112;
void nc_fv_max_sum_f64(
    const float* d_logits, int V, int n_pos, const int32_t* d_draft_ids, int n_draft,
    float inv_t, float delta_cut,
    float* d_blk_max, double* d_blk_sum, float* d_meta, cudaStream_t stream);
void nc_fv_gather_logits_f32(
    const float* d_logits, const int32_t* d_ids, int n,
    float* d_out_logits, cudaStream_t stream);
void nc_fv_pick_in_block_f64(
    const float* d_logits, int V, int start_i, int end_i,
    float max_l, float inv_t, float min_logit_cut,
    double inv_sum_exp, const double* d_q_blk,
    double target, int32_t* d_out_id, cudaStream_t stream);

}  // namespace strata::nemochonk
