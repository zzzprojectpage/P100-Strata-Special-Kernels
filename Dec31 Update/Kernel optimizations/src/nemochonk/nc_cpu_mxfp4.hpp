// engine/src/nemochonk/nc_cpu_mxfp4.hpp - Runtime-dispatched AVX2+FMA / ARM64 NEON / scalar MXFP4 + K-quant + Strata S_K CPU expert engine.
#pragma once

#include "nc_gguf.hpp"
#include "strata/quant/sk_codecs.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::nemochonk {

enum class ExpertFmt : uint8_t {
    MXFP4 = 0, // Official OCP MXFP4 (E2M1 nibbles + UE8M0/32w scales)
    S4_K  = 1, // Strata S4_K (134 B / 256w, fwht64)
    S3_K  = 2, // Strata S3_K (102 B / 256w, fwht64)
    S2_K  = 3, // Strata S2_K (70  B / 256w, fwht64)
    KQUANT = 4, // Native GGUF K-quant / Q8_0 (see w1_qtype / w2_qtype)
};

// 40-byte CPU activation Q8_1 block (32 signed int8 quants + float scale d + exact float sum s = d * sum(qs))
struct NcCpuActQ8_1 {
    float d;
    float s;
    int8_t qs[32];
};

// 68-byte near-lossless CPU activation Q16 block (32 signed int16 quants in [-32767,32767] + float scale d).
// Enables Broadwell AVX2 vpmaddwd (16x16->32 int, zero overflow) with cos=0.9999999998 vs F32!
struct NcCpuActQ16 {
    float d;
    int16_t qs[32];
};

// Pre-packed 64-elem pair (b, b+1) exact hi/lo byte-split activation for Broadwell vpmaddubsw Q16 M=1.
struct alignas(64) NcCpuActQ16B2Pair {
    uint8_t xlo_l[32];  // [b.lo0..15, b+1.lo0..15]
    uint8_t xlo_h[32];  // [b.lo16..31, b+1.lo16..31]
    int8_t  xhi_l[32];  // [b.hi0..15, b+1.hi0..15]
    int8_t  xhi_h[32];  // [b.hi16..31, b+1.hi16..31]
    float   xd[8];      // [d_b x4, d_{b+1} x4]
    int32_t ch[8];      // [12*256*sum_hi_b, 0,0,0, 12*256*sum_hi_{b+1}, 0,0,0]
};

// A grouped CPU expert job: ONE expert evaluated across `count` (1..8) tokens in one pass over weight bytes!
struct CpuExpertGroup {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    const uint8_t* w1_packed = nullptr;  // MXFP4 w1, K-quant w1, or S_K w1 bytes
    const uint8_t* w1_scale  = nullptr;  // MXFP4 w1 UE8M0 scales (null for K-quant / S_K)
    const uint8_t* w2_packed = nullptr;  // MXFP4 w2, K-quant w2, or S_K w2 bytes
    const uint8_t* w2_scale  = nullptr;  // MXFP4 w2 UE8M0 scales (null for K-quant / S_K)
    const uint8_t* w2_col_packed = nullptr; // Optional column-major MXFP4 W2[k, r/2] for sparse decode
    const uint8_t* w2_col_scale  = nullptr; // Optional column-major MXFP4 W2_scale[k/32, r]
    int count = 0;                       // 1..8 tokens hitting this expert
    int8_t numa_node = -1;               // -1=unsharded, 0/1=NUMA node holding primary copy
    int8_t alt_node  = -1;               // -1=no replica, 0/1=NUMA node holding CPU-only W1+W2_col replica
    const uint8_t* w1_packed_alt = nullptr;
    const uint8_t* w1_scale_alt  = nullptr;
    const uint8_t* w2_col_packed_alt = nullptr;
    const uint8_t* w2_col_scale_alt  = nullptr;
    // Round 4 #4: optional 2-stage MXFP4 W1 bit-plane cascade pointers (STRATA_NC_W1_CASCADE=1)
    const uint8_t* w1_cas_hi = nullptr;
    const uint8_t* w1_cas_lo = nullptr;
    const uint8_t* w1_cas_sc = nullptr;
    const float*   w1_cas_alpha = nullptr;
    const float*   w1_cas_sigma = nullptr;
    const uint8_t* w1_cas_hi_alt = nullptr;
    const uint8_t* w1_cas_lo_alt = nullptr;
    const uint8_t* w1_cas_sc_alt = nullptr;
    const float*   w1_cas_alpha_alt = nullptr;
    const float*   w1_cas_sigma_alt = nullptr;
    int token_idx[8] = {};
    float weight[8]  = {};
};

// Round 4 #3: Split-Slab W1-Only VRAM tiering SoA D2H packet (#241 #1, #251).
// Matches GPU compaction kernel: h = clamped_relu2(y[row]) * router_wt pre-scaled on GPU.
struct CpuSparseW2Job {
    const uint8_t* w2_col_packed = nullptr;
    const uint8_t* w2_col_scale  = nullptr;
    const uint8_t* w2_col_packed_alt = nullptr;
    const uint8_t* w2_col_scale_alt  = nullptr;
    int8_t numa_node = -1;
    int8_t alt_node  = -1;
    int32_t token_idx = 0;
    const int32_t* nz_count = nullptr;   // mapped host count (read AFTER ev_w1_only!)
    const uint16_t* nz_rows = nullptr;   // unsorted row indices in [0, inter_dim)
    const float* nz_hs = nullptr;        // pre-scaled clamped_relu2(y[row]) * router_wt
    int32_t max_nz = 4096;               // capacity clamp
};

// Backwards-compatible single-token task helper (used by unit tests)
struct CpuExpertTask {
    const uint8_t* w1_packed = nullptr;
    const uint8_t* w1_scale  = nullptr;
    const uint8_t* w2_packed = nullptr;
    const uint8_t* w2_scale  = nullptr;
    const float*   latent_in = nullptr;
    float          weight    = 1.0f;
    int            token_idx = 0;
};

// Active CPU ISA name ("avx2-fma", "neon", or "scalar")
const char* active_mxfp4_cpu_isa() noexcept;
bool nc_cpu_has_avx2() noexcept;

// Round 4 #4: pack one MXFP4 W1 row (H % 128 == 0) into 2-stage bit-planes (408 B/row + 8 B meta).
void nc_mxfp4_repack_w1_cascade_row(const uint8_t* pb, const uint8_t* sb, int H,
                                    uint8_t* p_hi, uint8_t* p_lo, uint8_t* p_sc,
                                    float* alpha, float* sigma) noexcept;

// Runtime-dispatched K-quant CPU activation quantizer & dot products (used by CpuMxfp4Pool & unit tests)
void nc_quant_f32_to_q8_1_cpu(const float* x, NcCpuActQ8_1* out, int K) noexcept;
float nc_kquant_dot_q8_1_cpu(NcQuantType qt, const uint8_t* row, const NcCpuActQ8_1* act, int K) noexcept;
void nc_kquant_row_multi_tok_cpu(NcQuantType qt, const uint8_t* row,
                                 const NcCpuActQ8_1* const* act_ptrs, int cnt, int K, float* out_m) noexcept;

class CpuMxfp4Pool {
public:
    explicit CpuMxfp4Pool(int num_threads = 0);
    ~CpuMxfp4Pool();

    CpuMxfp4Pool(const CpuMxfp4Pool&) = delete;
    CpuMxfp4Pool& operator=(const CpuMxfp4Pool&) = delete;

    int num_threads() const { return num_threads_; }
    int primary_thread_cpu() const noexcept { return thread_cpu_.empty() ? -1 : thread_cpu_[0]; }

    // Fast grouped execution (1..8 tokens per expert read): supports MXFP4 + K-quants + S4_K + S3_K + S2_K!
    void run_groups(const CpuExpertGroup* groups, int n_groups,
                    const float* latent_in_all, float* out_accum, int n_tokens,
                    int latent_dim, int inter_dim, float clamp_scale, bool out_already_zeroed = true);

    // Zero-syscall async dispatch on persistent coordinator thread
    void start_groups_async(const CpuExpertGroup* groups, int n_groups,
                            const float* latent_in_all, float* out_accum, int n_tokens,
                            int latent_dim, int inter_dim, float clamp_scale, bool out_already_zeroed = true);
    void wait_groups_async();

    // Round 4 #2: preemptible idle-spin L3 prefetch (STRATA_NC_L3_SPIN_PREF=1, KL=0.0000).
    // Workers stream NUMA-local W1 bytes via _MM_HINT_T2 while spinning between layers,
    // checking epoch_ every 256 B (<100 ns preemption).
    void submit_l3_prefetch(const uint8_t* const* w1_n0, const uint8_t* const* w1_n1,
                            int n_exps, size_t w1_bytes) noexcept;
    void clear_l3_prefetch() noexcept;
    bool l3_spin_pref_enabled() const noexcept { return l3_spin_pref_; }

    // Round 4 #3: Split-Slab W1-Only sparse W2-only execution (reads ~184 KB/exp vs 1.855 MB).
    // When accumulate=false, out_accum is overwritten cleanly (zero caller memset needed).
    void run_sparse_w2_only(const CpuSparseW2Job* jobs, int n_jobs,
                            float* out_accum, int n_tokens,
                            int latent_dim, int inter_dim,
                            bool accumulate = false);
    void start_sparse_w2_only_async(const CpuSparseW2Job* jobs, int n_jobs,
                                    float* out_accum, int n_tokens,
                                    int latent_dim, int inter_dim,
                                    bool accumulate = false);
    void wait_sparse_w2_only_async() { wait_groups_async(); }

    // Single-task convenience wrapper (unit tests)
    void run_tasks(const CpuExpertTask* tasks, int n_tasks,
                   float* out_accum, int n_tokens,
                   int latent_dim, int inter_dim, float clamp_scale);

private:
    void worker_loop(int tid);
    void async_loop();
    void run_single_range(int tid);

    int num_threads_ = 1;
    bool use_avx2_ = false;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<int> done_count_{0};
    std::atomic<int> sleeping_workers_{0};
    std::mutex worker_mu_;
    std::condition_variable worker_cv_;

    const CpuExpertGroup* cur_groups_ = nullptr;
    int cur_n_groups_ = 0;
    const float* cur_latent_all_ = nullptr;
    float* cur_out_ = nullptr;
    int cur_n_tokens_ = 0;
    int cur_latent_dim_ = 768;
    int cur_inter_dim_ = 4096;
    float cur_clamp_ = 16.0f;

    // Pre-transformed activation caches
    bool has_sk_groups_ = false;
    bool has_kq_groups_ = false;
    int  cur_total_group_toks_ = 0;
    std::vector<strata::quant::sk::BlockQ8_1_G64> sk_x_q8_;
    std::vector<NcCpuActQ8_1> kq_x_q8_;
    std::vector<NcCpuActQ8_1> kq_inter_q8_;
    std::vector<int> grp_inter_off_;
    std::vector<float> inter_buf_;
    std::vector<float> x_de_buf_;
    std::vector<NcCpuActQ8_1> kq_x_q8_de_;
    std::vector<NcCpuActQ16> q16_x_de_;
    std::vector<NcCpuActQ16B2Pair> q16_b2_x_de_;
    int q16_b2_toks_ = 0;
    bool cpu_q16_ = false;
    bool q16_maddubs_ = true;
    // Round 4 #4: opt-in 2-stage MXFP4 W1 bit-plane cascade (STRATA_NC_W1_CASCADE=1, default 0).
    bool w1_cascade_ = false;
    float w1_cascade_z_ = 3.0f;
    bool w1_cascade_stats_ = false;
    struct CasAct {
        std::vector<int8_t>  x_q8;
        std::vector<int32_t> x_sum4_blk;
        std::vector<int8_t>  x_hi;
        std::vector<uint8_t> x_lo;
        std::vector<float>   xd16;
        std::vector<int32_t> xsum16;
        int32_t x_sum4 = 0;
        float xd8 = 0.0f;
        float x_rms = 0.0f;
    };
    std::vector<CasAct> cas_acts_;
    bool cas_active_this_call_ = false;
    std::atomic<uint64_t> cas_rows_total_{0};
    std::atomic<uint64_t> cas_rows_fetched_{0};
    std::atomic<uint64_t> cas_calls_{0};
    std::vector<float> tls_out_;
    std::vector<uint8_t> tls_used_;
    alignas(64) std::atomic<int> phase_{0};
    bool async_out_zeroed_ = true;
    bool cur_out_already_zeroed_ = true;
    bool prep_do_q16_ = false;
    bool prep_do_b2_ = false;
    alignas(64) std::atomic<int> next_work_{0};

    // Dual-socket NUMA-sharded dispatch (STRATA_NC_NUMA_SHARD=1)
    bool numa_shard_ = false;
    bool numa_steal_ = true;
    int pool_spin_us_ = 0;
    int pool_yield_us_ = 5000;
    bool fast_avx2_ = false;
    bool single_barrier_reduce_ = false;
    int w1_prefetch_mode_ = 0;
    std::vector<int> thread_node_;
    std::vector<int> thread_cpu_;
    struct NumaWorkItem { int g_i; int b_start; int b_end; };
    std::vector<NumaWorkItem> node_work_[2];
    std::vector<int> node_groups_[2];
    std::vector<std::pair<int, int>> p6_ranges_[2];
    std::vector<std::pair<int, int>> p6_ranges_all_;
    struct alignas(64) PaddedAtomicInt { std::atomic<int> v{0}; };
    struct alignas(64) PaddedAtomicU64 { std::atomic<uint64_t> v{0}; };
    PaddedAtomicInt next_work_n_[2];
    // Round 3 #2: 2-level zero-QPI dynamic work queue for NUMA_REPLICA=1 (STRATA_NC_NUMA_2LVL=1)
    bool numa_2lvl_ = false;
    PaddedAtomicU64 rep_head_tail_;     // lo32 = head (Node 0 ++), hi32 = tail (Node 1 --)
    PaddedAtomicU64 sock_cursor_[2];    // (cur_g << 32) | next_chunk, socket-local cache line
    PaddedAtomicInt sock_claiming_[2];  // socket-local spin flag (1 claiming thread per expert)
    // Round 4 #2: lock-free double-buffered idle-spin L3 prefetch state.
    static constexpr int kMaxL3Pref = 12;
    struct PrefBatch {
        const uint8_t* n0[kMaxL3Pref];
        const uint8_t* n1[kMaxL3Pref];
        int count;
        size_t bytes;
    };
    bool l3_spin_pref_ = false;
    bool fast_tanh_ = false;
    bool p5_lpt_ = true;
    // Round 6 #2: 2-socket hierarchical tls_out_ reduction (zero extra barrier!)
    PaddedAtomicInt sock_done_p5_[2];
    int sock_thr_total_[2] = {0, 0};
    bool sock_reduce_on_ = false;
    bool sock_buf_used_[2] = {false, false};
    std::vector<float> sock_out_[2];
    PrefBatch pref_buf_[2] = {};
    PaddedAtomicU64 pref_gen_;
    PaddedAtomicInt pref_active_[2];
    std::vector<int> worker_node_ord_;
    int worker_node_cnt_[2] = {0, 0};

    // Persistent async coordinator thread for GPU/CPU overlap
    std::thread async_thread_;
    std::atomic<uint64_t> async_epoch_{0};
    std::atomic<bool> async_done_{true};
    std::atomic<int> async_sleeping_{0};
    std::mutex async_mu_;
    std::condition_variable async_cv_;
    int async_mode_ = 0;  // 0 = run_groups, 1 = run_sparse_w2_only
    const CpuExpertGroup* async_groups_ = nullptr;
    int async_n_groups_ = 0;
    const CpuSparseW2Job* cur_w2_jobs_ = nullptr;
    int cur_n_w2_jobs_ = 0;
    const CpuSparseW2Job* async_w2_jobs_ = nullptr;
    int async_n_w2_jobs_ = 0;
    bool async_w2_accum_ = false;
    const float* async_latent_all_ = nullptr;
    float* async_out_ = nullptr;
    int async_n_tokens_ = 0;
    int async_latent_dim_ = 768;
    int async_inter_dim_ = 4096;
    float async_clamp_ = 16.0f;
};

// Runtime-dispatched single-row MXFP4 dot product (AVX2+FMA -> ARM64 NEON -> scalar)
float mxfp4_dot_f32_avx2(const uint8_t* packed_row, const uint8_t* scale_row,
                         const float* x, int K) noexcept;

// Internal AVX2+FMA hooks (compiled in nc_cpu_mxfp4_avx2.cpp, called only when nc_cpu_has_avx2())
#if defined(NC_HAVE_AVX2_TU)
float nc_mxfp4_dot_f32_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                 const float* x, int K) noexcept;
void nc_mxfp4_gemv_4rows_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                   const uint8_t* scale_base,  size_t scale_stride,
                                   const float* x, int K, float out4[4]) noexcept;
void nc_mxfp4_row_multi_tok_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                      const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept;
void nc_mxfp4_2rows_multi_tok_avx2_impl(const uint8_t* w_p0, const uint8_t* w_s0,
                                        const uint8_t* w_p1, const uint8_t* w_s1,
                                        const float* const* x_ptrs, int cnt, int K,
                                        float* out0, float* out1) noexcept;
void nc_mxfp4_row_multi_tok_q8_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                         const NcCpuActQ8_1* const* act_ptrs, int cnt, int K, float* out_m) noexcept;
void nc_mxfp4_2rows_multi_tok_q8_avx2_impl(const uint8_t* w_p0, const uint8_t* w_s0,
                                           const uint8_t* w_p1, const uint8_t* w_s1,
                                           const NcCpuActQ8_1* const* act_ptrs, int cnt, int K,
                                           float* out0, float* out1) noexcept;
void nc_mxfp4_gemv_4rows_q8_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                      const uint8_t* scale_base,  size_t scale_stride,
                                      const NcCpuActQ8_1* act, int K, float out4[4]) noexcept;
void nc_mxfp4_col_axpy_avx2_impl(const uint8_t* col_packed, const uint8_t* blk_scale,
                                 float h_scaled, float* acc, int L) noexcept;
void nc_mxfp4_col_axpy_multi_avx2_impl(const uint8_t* col_packed, const uint8_t* blk_scale,
                                       const float* h_scaled, float* const* acc_ptrs,
                                       int n_act, int L) noexcept;
void nc_deinterleave_f32_avx2_impl(const float* x, float* x_de, int K) noexcept;
void nc_deinterleave_u8_block32_avx2_impl(const uint8_t* s, uint8_t* s_de, int L) noexcept;
void nc_interleave_add_f32_avx2_impl(const float* src_de, float* dst, int L) noexcept;
void nc_interleave_store_f32_avx2_impl(const float* src_de, float* dst, int L) noexcept;
void nc_deinterleave_q8_avx2_impl(const NcCpuActQ8_1* in, NcCpuActQ8_1* out, int K) noexcept;
void nc_reduce_add_f32_avx2_impl(float* dst, const float* src, size_t n) noexcept;
void nc_mxfp4_gemv_4rows_deint_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                         const uint8_t* scale_base,  size_t scale_stride,
                                         const float* x_de, int K, float out4[4], int pref_mode) noexcept;
void nc_mxfp4_2rows_multi_tok_deint_avx2_impl(const uint8_t* p0, const uint8_t* s0,
                                              const uint8_t* p1, const uint8_t* s1,
                                              const float* const* x_de_ptrs, int cnt, int K,
                                              float* out0, float* out1, int pref_mode) noexcept;
void nc_mxfp4_1row_multi_tok_deint_avx2_impl(const uint8_t* p0, const uint8_t* s0,
                                             const float* const* x_de_ptrs, int cnt, int K,
                                             float* out0, int pref_mode) noexcept;
void nc_mxfp4_gemv_4rows_q8_deint_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                            const uint8_t* scale_base,  size_t scale_stride,
                                            const NcCpuActQ8_1* act_de, int K, float out4[4], int pref_mode) noexcept;
void nc_mxfp4_multi_tok_q8_deint_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                           const uint8_t* scale_base,  size_t scale_stride,
                                           const NcCpuActQ8_1* const* act_de_ptrs, int cnt, int nrows, int K,
                                           float* out_base, int out_stride, int pref_mode) noexcept;
void nc_mxfp4_col_axpy_b4_avx2_impl(const uint8_t* const cp[4], const uint8_t* blk_scale,
                                    const float h4[4], float* acc, int L) noexcept;
void nc_mxfp4_col_axpy_b2_avx2_impl(const uint8_t* cp0, const uint8_t* cp1, const uint8_t* blk_scale,
                                    float h0, float h1, float* acc, int L) noexcept;
void nc_mxfp4_col_axpy_b4_deint_avx2_impl(const uint8_t* const cp[4], const uint8_t* blk_s_de,
                                          const float h4[4], float* acc_de, int L) noexcept;
void nc_deinterleave_u8_to_f32_block32_avx2_impl(const uint8_t* s, float* s_sf_de, int L) noexcept;
void nc_mxfp4_col_axpy_b4_deint_sf_avx2_impl(const uint8_t* const cp[4], const float* blk_sf_de,
                                             const float h4[4], float* acc_de, int L) noexcept;
void nc_mxfp4_col_axpy_b2_deint_sf_avx2_impl(const uint8_t* cp0, const uint8_t* cp1, const float* blk_sf_de,
                                             float h0, float h1, float* acc_de, int L) noexcept;
void nc_mxfp4_col_axpy_deint_sf_avx2_impl(const uint8_t* cp, const float* blk_sf_de,
                                          float h_scaled, float* acc_de, int L) noexcept;
void nc_mxfp4_col_axpy_b2_deint_avx2_impl(const uint8_t* cp0, const uint8_t* cp1, const uint8_t* blk_s_de,
                                          float h0, float h1, float* acc_de, int L) noexcept;
void nc_mxfp4_col_axpy_deint_avx2_impl(const uint8_t* cp, const uint8_t* blk_s_de,
                                       float h_scaled, float* acc_de, int L) noexcept;
void nc_mxfp4_col_axpy_multi_deint_avx2_impl(const uint8_t* cp, const uint8_t* blk_s_de,
                                             const float* h_scaled, float* const* acc_de_ptrs,
                                             int n_act, int L) noexcept;
void nc_mxfp4_col_axpy_multi_deint_sf_avx2_impl(const uint8_t* cp, const float* blk_sf_de,
                                                const float* h_scaled, float* const* acc_de_ptrs,
                                                int n_act, int L) noexcept;
void nc_mxfp4_w1_block32_f32_deint_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                             const float* const* x_de_ptrs, int cnt, int K,
                                             float* out_base, int out_stride, int pref_mode) noexcept;
void nc_mxfp4_w1_block32_f32_l1_sgemm_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                                const float* const* x_de_ptrs, int cnt, int K,
                                                float* out_base, int out_stride, int pref_mode) noexcept;
void nc_mxfp4_w1_block32_q8_deint_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                            const NcCpuActQ8_1* const* act_de_ptrs, int cnt, int K,
                                            float* out_base, int out_stride, int pref_mode) noexcept;
void nc_quant_f32_deint_to_q16_avx2_impl(const float* x_de, NcCpuActQ16* out, int K) noexcept;
void nc_mxfp4_w1_block32_q16_deint_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                             const NcCpuActQ16* const* act_de_ptrs, int cnt, int K,
                                             float* out_base, int out_stride, int pref_mode) noexcept;
uint32_t nc_nz_mask32_f32_avx2_impl(const float* v) noexcept;
void nc_pack_q16_to_b2_pairs_avx2_impl(const NcCpuActQ16* in, NcCpuActQ16B2Pair* out, int K) noexcept;
void nc_mxfp4_w1_block32_cascade_avx2_impl(const uint8_t* p_hi, const uint8_t* p_lo, const uint8_t* p_sc,
                                           const float* alpha, const float* sigma,
                                           const int8_t* x_q8, const int32_t* x_sum4_blk, float xd8, float x_rms,
                                           const uint8_t* xlo, const int8_t* xhi,
                                           const float* xd16, const int32_t* xsum16,
                                           int H, float z, float* out_blk, int* out_fetched) noexcept;
void nc_mxfp4_w1_block32_cascade_m_avx2_impl(const uint8_t* p_hi, const uint8_t* p_lo, const uint8_t* p_sc,
                                             const float* alpha, const float* sigma,
                                             const int8_t* const* x_q8, const int32_t* const* x_sum4_blk,
                                             const float* xd8, const float* x_rms,
                                             const uint8_t* const* xlo, const int8_t* const* xhi,
                                             const float* const* xd16, const int32_t* const* xsum16,
                                             int M, int H, float z, float* out_blk, int out_stride,
                                             int* out_fetched) noexcept;
void nc_mxfp4_w1_block32_q16_b2_m1_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                             const NcCpuActQ16B2Pair* act_b2, int K,
                                             float* out_base, int out_stride, int pref_mode) noexcept;
void nc_mxfp4_w1_block32_q16_b2_m2_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                             const NcCpuActQ16B2Pair* a0, const NcCpuActQ16B2Pair* a1, int K,
                                             float* out_base, int out_stride, int pref_mode) noexcept;
void nc_mxfp4_w1_block32_q16_b2_m3_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                             const NcCpuActQ16B2Pair* act0, const NcCpuActQ16B2Pair* act1,
                                             const NcCpuActQ16B2Pair* act2, int K,
                                             float* out_base, int out_stride, int pref_mode) noexcept;
void nc_mxfp4_w1_block32_q16_b2_m4_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss,
                                             const NcCpuActQ16B2Pair* const* acts, int K,
                                             float* out_base, int out_stride, int pref_mode) noexcept;

void nc_quant_f32_to_q8_1_avx2_impl(const float* x, NcCpuActQ8_1* out, int K) noexcept;
void nc_q4k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q6k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q5k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q3k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q8_0_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                     int cnt, int K, float* out_m) noexcept;
#endif

}  // namespace strata::nemochonk
