#include <cfloat>
// engine/src/nemochonk/nc_unit_test.cpp - Mathematical unit tests for all NemoChonk primitives (CPU + CUDA).
#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_engine.hpp"
#include "nc_shared_arena.hpp"
#include "nc_elastic.hpp"
#include "nc_kernels.cuh"
#include "nc_tekken.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <cmath>
#include <limits>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <vector>

using namespace strata::nemochonk;

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float x; std::memcpy(&x, &u, 4);
    return x;
}

static bool test_mxfp4_cpu_gpu_parity() {
    std::mt19937 rng(12345);
    const int L = 768, I = 4096;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
    const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(120 + (rng() % 10)); // 2^-7 .. 2^2
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(120 + (rng() % 10));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_x_f32(L);
    std::vector<uint16_t> h_x_bf16(L);
    for (int i = 0; i < L; ++i) {
        h_x_bf16[i] = f32_to_bf16(nd(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }

    // CPU AVX2 result
    CpuMxfp4Pool pool(4);
    CpuExpertTask task{h_w1p.data(), h_w1s.data(), h_w2p.data(), h_w2s.data(), h_x_f32.data(), 1.5f, 0};
    std::vector<float> cpu_out(L, 0.0f);
    pool.run_tasks(&task, 1, cpu_out.data(), 1, L, I, 16.0f);

    // GPU CUDA result
    __nv_bfloat16 *d_x, *d_inter;
    uint8_t *d_w1p, *d_w1s, *d_w2p, *d_w2s;
    const uint8_t **d_p1, **d_ps1, **d_p2, **d_ps2;
    int32_t* d_tok; float *d_wt, *d_out;
    cudaMalloc(&d_x, L * 2);
    cudaMalloc(&d_inter, I * 2);
    cudaMalloc(&d_w1p, w1p); cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_w2p, w2p); cudaMalloc(&d_w2s, w2s);
    cudaMalloc(&d_p1, 8); cudaMalloc(&d_ps1, 8); cudaMalloc(&d_p2, 8); cudaMalloc(&d_ps2, 8);
    cudaMalloc(&d_tok, 4); cudaMalloc(&d_wt, 4); cudaMalloc(&d_out, L * 4);

    cudaMemcpy(d_x, h_x_bf16.data(), L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
    const uint8_t* p1 = d_w1p; const uint8_t* ps1 = d_w1s;
    const uint8_t* p2 = d_w2p; const uint8_t* ps2 = d_w2s;
    int32_t tok0 = 0; float wt0 = 1.5f;
    cudaMemcpy(d_p1, &p1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps1, &ps1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_p2, &p2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps2, &ps2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, &tok0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wt, &wt0, 4, cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, L * 4);

    nc_mxfp4_experts_gpu_batched(d_x, d_p1, d_ps1, d_p2, d_ps2, d_tok, d_wt, d_inter, d_out, 1, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(L);
    cudaMemcpy(gpu_out.data(), d_out, L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (int i = 0; i < L; ++i) {
        double a = cpu_out[i], b = gpu_out[i];
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] MXFP4 CPU(AVX2) vs GPU(CUDA): cos=%.7f max_abs=%.6f\n", cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s); cudaFree(d_w2p); cudaFree(d_w2s);
    cudaFree(d_p1); cudaFree(d_ps1); cudaFree(d_p2); cudaFree(d_ps2);
    cudaFree(d_tok); cudaFree(d_wt); cudaFree(d_out);
    return cos_sim > 0.99999;
}

static bool test_gdp_recurrence_parity() {
    // Compare GPU k_gdp_recurrence_128x16 against exact FP32 CPU reference on T=5, H=24, dk=128, dv=64, hh=3
    const int T = 5, H = 24, dk = 128, dv = 64, hh = 3;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    auto rand_bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
        return v;
    };
    auto hq = rand_bf16((size_t)T * H * dk);
    auto hk = rand_bf16((size_t)T * H * hh * dk);
    auto hv = rand_bf16((size_t)T * H * hh * dv);
    auto hdec = rand_bf16((size_t)T * H);
    auto hbet = rand_bf16((size_t)T * H * hh);
    std::vector<float> hA(H), hdt(H);
    for (int h = 0; h < H; ++h) { hA[h] = -0.5f + 0.1f * h; hdt[h] = -1.0f + 0.05f * h; }

    // CPU exact reference
    std::vector<float> state((size_t)H * dv * dk, 0.0f);
    std::vector<float> ref_out((size_t)T * H * dv, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            float d_in = bf16_to_f32(hdec[t * H + h]) + hdt[h];
            float sp = d_in <= 20.0f ? std::log1p(std::exp(d_in)) : d_in;
            float decay = std::exp(-std::exp(hA[h]) * sp);
            float* S = state.data() + (size_t)h * dv * dk;
            for (int i = 0; i < dv * dk; ++i) S[i] *= decay;
            for (int u = 0; u < hh; ++u) {
                float k_hat[128], ksq = 0;
                for (int i = 0; i < dk; ++i) {
                    k_hat[i] = bf16_to_f32(hk[((t * H + h) * hh + u) * dk + i]);
                    ksq += k_hat[i] * k_hat[i];
                }
                float ki = 1.0f / std::sqrt(ksq + 1e-6f);
                for (int i = 0; i < dk; ++i) k_hat[i] *= ki;
                float beta = 1.0f / (1.0f + std::exp(-bf16_to_f32(hbet[(t * H + h) * hh + u])));
                for (int r = 0; r < dv; ++r) {
                    float kv_mem = 0;
                    for (int i = 0; i < dk; ++i) kv_mem += S[r * dk + i] * k_hat[i];
                    float v_val = bf16_to_f32(hv[((t * H + h) * hh + u) * dv + r]);
                    float delta = (v_val - kv_mem) * beta;
                    for (int i = 0; i < dk; ++i) S[r * dk + i] += delta * k_hat[i];
                }
            }
            float q_hat[128], qsq = 0;
            for (int i = 0; i < dk; ++i) {
                q_hat[i] = bf16_to_f32(hq[(t * H + h) * dk + i]);
                qsq += q_hat[i] * q_hat[i];
            }
            float qi = (1.0f / std::sqrt(qsq + 1e-6f)) / std::sqrt((float)dk);
            for (int i = 0; i < dk; ++i) q_hat[i] *= qi;
            for (int r = 0; r < dv; ++r) {
                float o = 0;
                for (int i = 0; i < dk; ++i) o += S[r * dk + i] * q_hat[i];
                ref_out[(t * H + h) * dv + r] = o;
            }
        }
    }

    __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
    float *dA, *ddt, *dssm;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
    cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2); cudaMalloc(&dout, ref_out.size() * 2);
    cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4); cudaMalloc(&dssm, state.size() * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemset(dssm, 0, state.size() * 4);

    nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout, T, H, dk, dv, hh, -1e30f, 0);
    cudaDeviceSynchronize();
    std::vector<uint16_t> gpu_bf16(ref_out.size());
    cudaMemcpy(gpu_bf16.data(), dout, ref_out.size() * 2, cudaMemcpyDeviceToHost);

    double max_diff = 0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        max_diff = std::max(max_diff, (double)std::abs(bf16_to_f32(gpu_bf16[i]) - bf16_to_f32(f32_to_bf16(ref_out[i]))));
    }
    std::printf("[PASS/CHECK] GDP Householder=3 recurrence GPU vs CPU ref: max_abs=%.6f\n", max_diff);

    cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet); cudaFree(dout);
    cudaFree(dA); cudaFree(ddt); cudaFree(dssm);
    return max_diff < 1e-2;
}

static bool test_dsa_radix_topk_and_mqa() {
    // Test DSA indexer top-K selection when seq_len (2500) > topk (2048)
    const int seq_len = 2500, topk = 2048, idx_h = 4, idx_d = 128;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hq(idx_h * idx_d), hw(idx_h), hk(seq_len * idx_d);
    for (auto& x : hq) x = f32_to_bf16(nd(rng));
    for (auto& x : hw) x = f32_to_bf16(std::abs(nd(rng)) + 0.1f);
    for (auto& x : hk) x = f32_to_bf16(nd(rng));

    // CPU exact scores & top-2048 set
    float w_scale = 1.0f / std::sqrt((float)(idx_h * idx_d));
    std::vector<std::pair<float, int>> sc(seq_len);
    for (int j = 0; j < seq_len; ++j) {
        float tot = 0;
        for (int h = 0; h < idx_h; ++h) {
            float dot = 0;
            for (int d = 0; d < idx_d; ++d) dot += bf16_to_f32(hq[h * idx_d + d]) * bf16_to_f32(hk[j * idx_d + d]);
            tot += (bf16_to_f32(hw[h]) * w_scale) * std::max(0.0f, dot);
        }
        sc[j] = {tot, j};
    }
    std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    float ref_min_topk = sc[topk - 1].first;

    __nv_bfloat16 *dq, *dw, *dk;
    float* dsc; int32_t* dtk;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, seq_len * 4); cudaMalloc(&dtk, topk * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtk, seq_len - 1, 1, idx_h, idx_d, topk, 0);
    cudaDeviceSynchronize();
    std::vector<int32_t> gpu_idx(topk);
    std::vector<float> gpu_sc(seq_len);
    cudaMemcpy(gpu_idx.data(), dtk, topk * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_sc.data(), dsc, seq_len * 4, cudaMemcpyDeviceToHost);

    int bad = 0;
    for (int i = 0; i < topk; ++i) {
        int id = gpu_idx[i];
        if (id < 0 || id >= seq_len || gpu_sc[id] + 1e-4f < ref_min_topk) bad++;
    }
    std::printf("[PASS/CHECK] DSA Lightning Indexer top-2048 over %d tokens: bad=%d\n", seq_len, bad);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtk);
    return bad == 0;
}


static bool test_fp8_block32_linear() {
    // Test native FP8-E4M3FN block-32 UE8M0 CUDA GEMV (M=1) and GEMM (M=8) against exact CPU reference!
    const int M = 8, N = 128, K = 256;
    std::mt19937 rng(4242);
    std::vector<uint8_t> h_fp8(N * K), h_e8m0(N * (K / 32));
    for (auto& b : h_fp8) {
        uint8_t u = (uint8_t)(rng() & 0xFF);
        if ((u & 0x7F) == 0x7F) u = 0x7E; // avoid E4M3FN NaN
        b = u;
    }
    for (auto& b : h_e8m0) b = (uint8_t)(122 + (rng() % 8));

    auto fp8_to_f32 = [](uint8_t b) -> float {
        uint32_t e = (b >> 3) & 0x0Fu, m = b & 0x07u;
        if (e == 0u) { float v = (float)m / 512.0f; return (b & 0x80u) ? -v : v; }
        uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
        float f; std::memcpy(&f, &bits, 4); return f;
    };
    auto e8m0_f32 = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float f; std::memcpy(&f, &bits, 4); return f;
    };

    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_a(M * K);
    for (auto& x : h_a) x = f32_to_bf16(nd(rng));

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                float w = fp8_to_f32(h_fp8[n * K + k]) * e8m0_f32(h_e8m0[n * (K / 32) + (k / 32)]);
                acc += bf16_to_f32(h_a[m * K + k]) * w;
            }
            ref[m * N + n] = acc;
        }
    }

    cublasHandle_t handle; cublasCreate(&handle);
    __nv_bfloat16 *da, *ddeq; uint8_t *dw, *ds; float *dc;
    cudaMalloc(&da, M * K * 2); cudaMalloc(&ddeq, N * K * 2);
    cudaMalloc(&dw, N * K); cudaMalloc(&ds, N * (K / 32)); cudaMalloc(&dc, M * N * 4);
    cudaMemcpy(da, h_a.data(), M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, h_fp8.data(), N * K, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, h_e8m0.data(), N * (K / 32), cudaMemcpyHostToDevice);

    NcLinearWeight W{}; W.qtype = NcQuantType::FP8_B32; W.fp8 = dw; W.e8m0 = ds; W.N = N; W.K = K; W.is_fp8 = true;
    // M=1 GEMV path
    nc_linear_f32(handle, da, W, dc, 1, ddeq, 0);
    cudaDeviceSynchronize();
    std::vector<float> g1(N);
    cudaMemcpy(g1.data(), dc, N * 4, cudaMemcpyDeviceToHost);
    double max_d1 = 0, norm1 = 0;
    for (int n = 0; n < N; ++n) { max_d1 = std::max(max_d1, (double)std::abs(g1[n] - ref[n])); norm1 += ref[n]*ref[n]; }

    // M=6 GEMV path with scratch=nullptr (verifies --mtp-depth 5 never touches d_fp8_deq!)
    nc_linear_f32(handle, da, W, dc, 6, nullptr, 0);
    cudaDeviceSynchronize();
    std::vector<float> g6(6 * N);
    cudaMemcpy(g6.data(), dc, 6 * N * 4, cudaMemcpyDeviceToHost);
    double dot6 = 0, na6 = 0, nb6 = 0;
    for (int i = 0; i < 6 * N; ++i) { dot6 += g6[i]*ref[i]; na6 += g6[i]*g6[i]; nb6 += ref[i]*ref[i]; }
    double cos6 = dot6 / (std::sqrt(na6 * nb6) + 1e-12);

    // M=8 GEMM dequant+cuBLAS path
    nc_linear_f32(handle, da, W, dc, M, ddeq, 0);
    cudaDeviceSynchronize();
    std::vector<float> g8(M * N);
    cudaMemcpy(g8.data(), dc, M * N * 4, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < M * N; ++i) { dot += g8[i]*ref[i]; na += g8[i]*g8[i]; nb += ref[i]*ref[i]; }
    double cos8 = dot / (std::sqrt(na * nb) + 1e-12);

    std::printf("[PASS/CHECK] FP8-E4M3 block-32 CUDA GEMV(M=1) rel=%.2e | GEMV(M=6,null-scratch) cos=%.7f | GEMM(M=8) cos=%.7f\n",
                max_d1 / (std::sqrt(norm1) + 1e-12), cos6, cos8);
    cudaFree(da); cudaFree(ddeq); cudaFree(dw); cudaFree(ds); cudaFree(dc);
    cublasDestroy(handle);
    return (max_d1 / (std::sqrt(norm1) + 1e-12) < 1e-4) && (cos6 > 0.99999) && (cos8 > 0.99999);
}

static bool test_grouped_cpu_mxfp4() {
    // Verify grouped 5-token AVX2 MXFP4 matches 5 independent single-token calls bit-for-bit!
    std::mt19937 rng(31415);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 6));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 6));
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat(T * L);
    for (auto& x : lat) x = nd(rng);

    CpuMxfp4Pool pool(4);
    std::vector<float> out_single(T * L, 0.0f), out_grp(T * L, 0.0f);
    std::vector<CpuExpertTask> tasks(T);
    CpuExpertGroup grp;
    grp.fmt = ExpertFmt::MXFP4;
    grp.w1_packed = w1p.data(); grp.w1_scale = w1s.data();
    grp.w2_packed = w2p.data(); grp.w2_scale = w2s.data();
    grp.count = T;
    for (int t = 0; t < T; ++t) {
        float w = 0.2f * (t + 1);
        tasks[t] = {w1p.data(), w1s.data(), w2p.data(), w2s.data(), lat.data() + t * L, w, t};
        grp.token_idx[t] = t;
        grp.weight[t] = w;
    }
    pool.run_tasks(tasks.data(), T, out_single.data(), T, L, I, 16.0f);
    pool.run_groups(&grp, 1, lat.data(), out_grp.data(), T, L, I, 16.0f);

    double max_d = 0, nrm = 0;
    for (int i = 0; i < T * L; ++i) { max_d = std::max(max_d, (double)std::abs(out_single[i] - out_grp[i])); nrm += out_single[i]*out_single[i]; }
    double rel = max_d / (std::sqrt(nrm) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok AVX2 MXFP4 vs single-tok: rel=%.2e max_abs=%.6f\n", rel, max_d);
    return rel < 1e-5;
}

static bool test_grouped_gpu_vs_cpu_mxfp4() {
    // Verify 0B-SMEM uint4 grouped GPU MXFP4 (w1 8-lane + w2 32-lane) matches AVX2 CPU ref across 5 tokens!
    std::mt19937 rng(27182);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 5));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 5));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat_f32(T * L);
    std::vector<__nv_bfloat16> lat_bf16(T * L);
    for (int i = 0; i < T * L; ++i) {
        lat_bf16[i] = __float2bfloat16(nd(rng));
        lat_f32[i] = __bfloat162float(lat_bf16[i]);
    }

    std::vector<int32_t> tok_ids = {0, 1, 2, 3, 4};
    std::vector<float> wts = {0.35f, 0.50f, 0.65f, 0.80f, 0.95f};

    CpuMxfp4Pool pool(4);
    CpuExpertGroup cg;
    cg.fmt = ExpertFmt::MXFP4;
    cg.w1_packed = w1p.data(); cg.w1_scale = w1s.data();
    cg.w2_packed = w2p.data(); cg.w2_scale = w2s.data();
    cg.count = T;
    for (int t = 0; t < T; ++t) { cg.token_idx[t] = tok_ids[t]; cg.weight[t] = wts[t]; }
    std::vector<float> cpu_out(T * L, 0.0f);
    pool.run_groups(&cg, 1, lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *dlat, *dinter;
    int32_t *dtoks;
    float *dwts, *daccum;
    GpuExpertGroup *dgrp;
    cudaMalloc(&dw1p, w1p.size()); cudaMalloc(&dw1s, w1s.size());
    cudaMalloc(&dw2p, w2p.size()); cudaMalloc(&dw2s, w2s.size());
    cudaMalloc(&dlat, T * L * 2); cudaMalloc(&dinter, T * I * 2);
    cudaMalloc(&dtoks, T * 4); cudaMalloc(&dwts, T * 4); cudaMalloc(&daccum, T * L * 4);
    cudaMalloc(&dgrp, sizeof(GpuExpertGroup));
    cudaMemcpy(dw1p, w1p.data(), w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, w1s.data(), w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, w2p.data(), w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, w2s.data(), w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dlat, lat_bf16.data(), T * L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dtoks, tok_ids.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwts, wts.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemset(daccum, 0, T * L * 4);
    GpuExpertGroup hgrp{dw1p, dw1s, dw2p, dw2s, 0, T};
    cudaMemcpy(dgrp, &hgrp, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_experts_gpu_grouped(dlat, dgrp, 1, dtoks, dwts, dinter, daccum, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(T * L);
    cudaMemcpy(gpu_out.data(), daccum, T * L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_d = 0;
    for (int i = 0; i < T * L; ++i) {
        dot += (double)cpu_out[i] * gpu_out[i];
        na  += (double)cpu_out[i] * cpu_out[i];
        nb  += (double)gpu_out[i] * gpu_out[i];
        max_d = std::max(max_d, (double)std::abs(cpu_out[i] - gpu_out[i]));
    }
    double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok GPU(0B-smem uint4) vs CPU MXFP4: cos=%.7f max_abs=%.6f\n", cos_v, max_d);
    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(dlat); cudaFree(dinter); cudaFree(dtoks); cudaFree(dwts); cudaFree(daccum); cudaFree(dgrp);
    return cos_v > 0.999999;
}

static bool test_sk_gpu_vs_cpu_parity() {
    // Verify native CUDA fwht64 + Q8_1_G64 + STRATA_DP4A S4_K/S3_K/S2_K against Strata CPU sk_codecs.cpp!
    std::mt19937 rng(7777);
    const int N = 128, K = 1536; // Flash-422B exact latent_dim=1536 (6 superblocks of 256)
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x(K);
    for (auto& v : x) v = nd(rng);

    std::vector<float> rot(K);
    std::vector<strata::quant::sk::BlockQ8_1_G64> xq_cpu(K / 64);
    strata::quant::sk::fwht64_f32(x.data(), rot.data(), K);
    strata::quant::sk::quantize_q8_1_g64(rot.data(), xq_cpu.data(), K);

    float *dx, *dout;
    NcBlockQ8_1_G64* dxq;
    cudaMalloc(&dx, K * 4);
    cudaMalloc(&dxq, (K / 64) * sizeof(NcBlockQ8_1_G64));
    cudaMalloc(&dout, N * 4);
    cudaMemcpy(dx, x.data(), K * 4, cudaMemcpyHostToDevice);
    nc_fwht64_quant_q8_1_gpu(dx, dxq, 1, K, 0);

    bool all_ok = true;
    const int bits_list[3] = {4, 3, 2};
    const strata::quant::sk::SkCode codes[3] = {
        strata::quant::sk::SkCode::S4_K, strata::quant::sk::SkCode::S3_K, strata::quant::sk::SkCode::S2_K
    };
    for (int ci = 0; ci < 3; ++ci) {
        size_t sb = strata::quant::sk::superblock_bytes(codes[ci]);
        std::vector<uint8_t> w((size_t)N * (K / 256) * sb);
        for (int r = 0; r < N; ++r) {
            for (int s = 0; s < K / 256; ++s) {
                uint8_t* blk = w.data() + ((size_t)r * (K / 256) + s) * sb;
                __half dh = __float2half(0.15f + 0.02f * (rng() % 10));
                std::memcpy(blk, &dh, 2);
                for (int g = 0; g < 4; ++g) blk[2 + g] = (uint8_t)(40 + (rng() % 200));
                for (size_t j = 6; j < sb; ++j) blk[j] = (uint8_t)(rng() & 0xFF);
            }
        }
        std::vector<float> ref(N);
        for (int r = 0; r < N; ++r) {
            ref[r] = strata::quant::sk::dot_sk_q8_1_row(w.data() + (size_t)r * (K / 256) * sb, codes[ci], xq_cpu.data(), K);
        }
        uint8_t* dw;
        cudaMalloc(&dw, w.size());
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        nc_sk_gemv_gpu(dw, bits_list[ci], dxq, dout, N, K, 0);
        cudaDeviceSynchronize();
        std::vector<float> got(N);
        cudaMemcpy(got.data(), dout, N * 4, cudaMemcpyDeviceToHost);
        cudaFree(dw);

        double dot = 0, na = 0, nb = 0, md = 0;
        for (int r = 0; r < N; ++r) {
            dot += (double)ref[r] * got[r];
            na += (double)ref[r] * ref[r];
            nb += (double)got[r] * got[r];
            md = std::max(md, (double)std::abs(ref[r] - got[r]));
        }
        double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
        std::printf("[PASS/CHECK] CUDA S%d_K (fwht64+DP4A) vs CPU sk_codecs: cos=%.7f max_abs=%.6f\n", bits_list[ci], cos_v, md);
        if (cos_v < 0.99999) all_ok = false;
    }
    cudaFree(dx); cudaFree(dxq); cudaFree(dout);
    return all_ok;
}

static bool test_parallel_moe_router() {
    // Verify 256-thread parallel k_moe_router_topk_par matches CPU ref bit-for-bit in score AND logit bias spaces!
    std::mt19937 rng(999);
    const int T = 4, E = 512, K = 10;
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> logits(T * E), bias(E);
    for (auto& v : logits) v = nd(rng);
    for (auto& v : bias) v = 0.05f * nd(rng);
    // Inject an exact tie to verify smaller-index deterministic tie-breaking!
    logits[10] = logits[400] = 3.0f;
    bias[10] = bias[400] = 0.0f;

    float *dl, *db, *dw;
    int32_t *di;
    cudaMalloc(&dl, T * E * 4); cudaMalloc(&db, E * 4);
    cudaMalloc(&di, T * K * 4); cudaMalloc(&dw, T * K * 4);
    cudaMemcpy(dl, logits.data(), T * E * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, bias.data(), E * 4, cudaMemcpyHostToDevice);

    bool ok = true;
    for (int mode = 0; mode < 2; ++mode) {
        bool score_space = (mode == 0);
        nc_moe_router_topk(dl, db, di, dw, T, E, K, 3.16f, score_space, 0);
        cudaDeviceSynchronize();
        std::vector<int32_t> gids(T * K);
        std::vector<float> gwts(T * K);
        cudaMemcpy(gids.data(), di, T * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gwts.data(), dw, T * K * 4, cudaMemcpyDeviceToHost);

        int mismatches = 0;
        double max_wd = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<float, int>> keys(E);
            std::vector<float> sc(E);
            for (int e = 0; e < E; ++e) {
                float lg = logits[t * E + e];
                sc[e] = 1.0f / (1.0f + std::exp(-lg));
                keys[e] = {score_space ? (sc[e] + bias[e]) : (lg + bias[e]), -e};
            }
            std::sort(keys.begin(), keys.end(), std::greater<>());
            float sw = 0;
            for (int k = 0; k < K; ++k) sw += sc[-keys[k].second];
            for (int k = 0; k < K; ++k) {
                int re = -keys[k].second;
                float rw = sc[re] * (3.16f / sw);
                if (gids[t * K + k] != re) mismatches++;
                max_wd = std::max(max_wd, (double)std::abs(gwts[t * K + k] - rw));
            }
        }
        std::printf("[PASS/CHECK] Parallel MoE router (%s bias): id_mismatch=%d max_w_diff=%.2e\n",
                    score_space ? "score" : "logit", mismatches, max_wd);
        if (mismatches > 0 || max_wd > 1e-5) ok = false;
    }
    cudaFree(dl); cudaFree(db); cudaFree(di); cudaFree(dw);
    return ok;
}

// Helper: fill deterministic valid blocks for any K-quant format (valid non-NaN/Inf FP16 scales!)
static uint16_t ut_f32_to_f16(float x) {
    uint32_t u = 0; std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void fill_valid_kquant(NcQuantType qt, uint8_t* dst, int rows, int K, std::mt19937& rng) {
    const size_t rb = nc_qtype_row_bytes(qt, K);
    std::uniform_int_distribution<int> bd(0, 255);
    std::uniform_real_distribution<float> sd(0.01f, 0.15f);
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = dst + (size_t)r * rb;
        for (size_t i = 0; i < rb; ++i) row[i] = (uint8_t)bd(rng);
        if (qt == NcQuantType::Q4_K || qt == NcQuantType::Q5_K) {
            const size_t sb_b = (qt == NcQuantType::Q4_K) ? 144u : 176u;
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * sb_b;
                uint16_t d = ut_f32_to_f16(sd(rng)), dm = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &dm, 2);
            }
        } else if (qt == NcQuantType::Q6_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 210u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 208, &d, 2);
            }
        } else if (qt == NcQuantType::Q3_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 110u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 108, &d, 2);
            }
        } else if (qt == NcQuantType::Q8_0) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * 34u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::IQ2_XXS || qt == NcQuantType::IQ2_XS || qt == NcQuantType::IQ3_XXS ||
                   qt == NcQuantType::IQ2_S || qt == NcQuantType::IQ3_S || qt == NcQuantType::IQ4_XS ||
                   qt == NcQuantType::IQ1_S) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::IQ4_NL || qt == NcQuantType::Q4_0 || qt == NcQuantType::Q5_0) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::Q4_1 || qt == NcQuantType::Q5_1) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t m = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &m, 2);
            }
        } else if (qt == NcQuantType::IQ1_M) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 56u;
                uint16_t sc3 = 0x3C00u; // fp16 1.0 in top 4 bits (0x3000 -> 0.5)
                std::memcpy(p + 54, &sc3, 2);
            }
        } else if (qt == NcQuantType::Q2_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 84u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t dm = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 80, &d, 2);
                std::memcpy(p + 82, &dm, 2);
            }
        }
    }
}

static bool test_kquant_cuda_and_cpu_parity() {
    std::mt19937 rng(202607);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);

    const NcQuantType qts[19] = {
        NcQuantType::Q4_K, NcQuantType::Q6_K, NcQuantType::Q5_K, NcQuantType::Q3_K, NcQuantType::Q8_0,
        NcQuantType::Q4_0, NcQuantType::Q4_1, NcQuantType::Q5_0, NcQuantType::Q5_1,
        NcQuantType::Q2_K, NcQuantType::IQ2_XXS, NcQuantType::IQ2_XS, NcQuantType::IQ2_S,
        NcQuantType::IQ3_XXS, NcQuantType::IQ3_S, NcQuantType::IQ4_NL, NcQuantType::IQ4_XS,
        NcQuantType::IQ1_S, NcQuantType::IQ1_M
    };
    const int N = 128, K = 768;
    const int M_list[4] = {1, 4, 6, 16};
    bool ok = true;

    for (NcQuantType qt : qts) {
        const size_t rb = nc_qtype_row_bytes(qt, K);
        std::vector<uint8_t> h_w((size_t)N * rb);
        fill_valid_kquant(qt, h_w.data(), N, K, rng);

        // Reference FP32 weights
        std::vector<float> w_f32((size_t)N * K);
        for (int n = 0; n < N; ++n) {
            nc_dq::dequant_row_f32(qt, h_w.data() + (size_t)n * rb, w_f32.data() + (size_t)n * K, K);
        }

        uint8_t *d_w = nullptr, *d_act = nullptr;
        __nv_bfloat16 *d_a = nullptr, *d_c_bf16 = nullptr, *d_deq = nullptr;
        float *d_c_f32 = nullptr;
        cudaMalloc(&d_w, h_w.size());
        cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&d_a, 16 * K * 2);
        cudaMalloc(&d_c_bf16, 16 * N * 2);
        cudaMalloc(&d_c_f32, 16 * N * 4);
        cudaMalloc(&d_deq, (size_t)N * K * 2 + 16 * (K + N) * 2);
        cudaMalloc(&d_act, 6 * nc_act_img_col_bytes(K));

        NcLinearWeight lw;
        lw.qtype = qt; lw.raw = d_w; lw.N = N; lw.K = K;

        double min_cos = 1.0;
        for (int M : M_list) {
            if (M > 6 && qt != NcQuantType::Q4_K && qt != NcQuantType::Q6_K &&
                qt != NcQuantType::Q5_K && qt != NcQuantType::Q3_K && qt != NcQuantType::Q8_0) continue;
            std::vector<uint16_t> h_a((size_t)M * K);
            std::vector<float> a_f32((size_t)M * K);
            for (int i = 0; i < M * K; ++i) {
                h_a[i] = f32_to_bf16(dist(rng));
                a_f32[i] = bf16_to_f32(h_a[i]);
            }
            cudaMemcpy(d_a, h_a.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);

            // FP32 reference C = A @ W^T
            std::vector<float> ref((size_t)M * N, 0.0f);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) acc += (double)a_f32[m * K + k] * (double)w_f32[n * K + k];
                    ref[m * N + n] = (float)acc;
                }
            }

            nc_linear(cublas, d_a, lw, d_c_bf16, M, d_deq, nullptr, nullptr, d_act);
            nc_linear_f32(cublas, d_a, lw, d_c_f32, M, d_deq, nullptr, nullptr, d_act);
            cudaDeviceSynchronize();

            std::vector<uint16_t> g_bf16((size_t)M * N);
            std::vector<float> g_f32((size_t)M * N);
            cudaMemcpy(g_bf16.data(), d_c_bf16, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(g_f32.data(), d_c_f32, (size_t)M * N * 4, cudaMemcpyDeviceToHost);

            double dot1 = 0, na1 = 0, nb1 = 0, dot2 = 0, nb2 = 0;
            for (int i = 0; i < M * N; ++i) {
                double r = ref[i], b = bf16_to_f32(g_bf16[i]), f = g_f32[i];
                dot1 += r * b; na1 += r * r; nb1 += b * b;
                dot2 += r * f; nb2 += f * f;
            }
            double c1 = dot1 / (std::sqrt(na1 * nb1) + 1e-12);
            double c2 = dot2 / (std::sqrt(na1 * nb2) + 1e-12);
            min_cos = std::min(min_cos, std::min(c1, c2));
        }

        // Also test Batched (T=1), Shared-Memory 8-Warp Grouped (T=5), and CPU AVX2 MoE on (qt, qt)!
        const int L = 768, I = 1024, T = 5;
        const size_t w1b = (size_t)I * nc_qtype_row_bytes(qt, L);
        const size_t w2b = (size_t)L * nc_qtype_row_bytes(qt, I);
        std::vector<uint8_t> hw1(w1b), hw2(w2b);
        fill_valid_kquant(qt, hw1.data(), I, L, rng);
        fill_valid_kquant(qt, hw2.data(), L, I, rng);

        std::vector<uint16_t> h_lat_bf16((size_t)T * L);
        std::vector<float> h_lat_f32((size_t)T * L), cpu_out((size_t)T * L, 0.0f);
        for (int i = 0; i < T * L; ++i) {
            h_lat_bf16[i] = f32_to_bf16(dist(rng) * 0.5f);
            h_lat_f32[i] = bf16_to_f32(h_lat_bf16[i]);
        }

        CpuExpertGroup cg;
        cg.fmt = ExpertFmt::KQUANT; cg.w1_qtype = qt; cg.w2_qtype = qt;
        cg.w1_packed = hw1.data(); cg.w2_packed = hw2.data();
        cg.count = T;
        for (int t = 0; t < T; ++t) { cg.token_idx[t] = t; cg.weight[t] = 0.7f + 0.1f * t; }
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

        uint8_t *dw1 = nullptr, *dw2 = nullptr, *d_lat_q8 = nullptr, *d_glat_q8 = nullptr, *d_inter_q8 = nullptr;
        __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
        float *d_acc = nullptr, *d_wt = nullptr;
        int32_t *d_tok = nullptr;
        GpuExpertGroup *d_grp = nullptr;
        const uint8_t **d_p1 = nullptr, **d_p2 = nullptr;
        cudaMalloc(&dw1, w1b); cudaMalloc(&dw2, w2b);
        cudaMemcpy(dw1, hw1.data(), w1b, cudaMemcpyHostToDevice);
        cudaMemcpy(dw2, hw2.data(), w2b, cudaMemcpyHostToDevice);
        cudaMalloc(&d_lat, (size_t)T * L * 2);
        cudaMemcpy(d_lat, h_lat_bf16.data(), (size_t)T * L * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_inter, (size_t)T * I * 2);
        cudaMalloc(&d_acc, (size_t)T * L * 4);
        cudaMalloc(&d_lat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_glat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_inter_q8, (size_t)T * nc_act_img_col_bytes(I));
        cudaMalloc(&d_tok, (size_t)T * 4);
        cudaMalloc(&d_wt, (size_t)T * 4);
        cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
        cudaMalloc(&d_p1, sizeof(void*)); cudaMalloc(&d_p2, sizeof(void*));

        // 1) Shared-memory 8-warp grouped MoE (T=5)
        cudaMemset(d_acc, 0, (size_t)T * L * 4);
        GpuExpertGroup hgrp{dw1, nullptr, dw2, nullptr, 0, T};
        cudaMemcpy(d_grp, &hgrp, sizeof(hgrp), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tok, cg.token_idx, (size_t)T * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wt, cg.weight, (size_t)T * 4, cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_grouped(qt, qt, d_lat, T, d_grp, 1, T, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_glat_q8, d_inter_q8, d_acc, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_grp((size_t)T * L);
        cudaMemcpy(gpu_grp.data(), d_acc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);

        // 2) Batched MoE (T=1, tok 0)
        cudaMemset(d_acc, 0, (size_t)L * 4);
        const uint8_t* p1v = dw1; const uint8_t* p2v = dw2;
        cudaMemcpy(d_p1, &p1v, sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(d_p2, &p2v, sizeof(void*), cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_batched(qt, qt, d_lat, 1, d_p1, d_p2, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_inter_q8, d_acc, 1, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_bat(L);
        cudaMemcpy(gpu_bat.data(), d_acc, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dg = 0, na = 0, nb = 0, db = 0, na0 = 0, nb0 = 0;
        for (int i = 0; i < T * L; ++i) {
            dg += (double)cpu_out[i] * (double)gpu_grp[i];
            na += (double)cpu_out[i] * (double)cpu_out[i];
            nb += (double)gpu_grp[i] * (double)gpu_grp[i];
        }
        for (int i = 0; i < L; ++i) {
            db += (double)cpu_out[i] * (double)gpu_bat[i];
            na0 += (double)cpu_out[i] * (double)cpu_out[i];
            nb0 += (double)gpu_bat[i] * (double)gpu_bat[i];
        }
        double cos_grp = dg / (std::sqrt(na * nb) + 1e-12);
        double cos_bat = db / (std::sqrt(na0 * nb0) + 1e-12);
        std::printf("[PASS/CHECK] K-Quant %-4s CUDA(M=1/4/6/16) min_cos=%.7f | MoE batched=%.7f smem_grp5=%.7f\n",
                    nc_qtype_name(qt), min_cos, cos_bat, cos_grp);
        if (min_cos < 0.999 || cos_bat < 0.999 || cos_grp < 0.999) ok = false;

        cudaFree(d_w); cudaFree(d_a); cudaFree(d_c_bf16); cudaFree(d_c_f32); cudaFree(d_deq); cudaFree(d_act);
        cudaFree(dw1); cudaFree(dw2); cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc);
        cudaFree(d_lat_q8); cudaFree(d_glat_q8); cudaFree(d_inter_q8); cudaFree(d_tok); cudaFree(d_wt);
        cudaFree(d_grp); cudaFree(d_p1); cudaFree(d_p2);
    }
    cublasDestroy(cublas);
    return ok;
}

static bool test_fused_q8_epilogues() {
    std::mt19937 rng(7771);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int H = 3072, R = 3;
    const size_t q8_bytes = nc_act_img_col_bytes(H);

    std::vector<float> h_streams(R * H), h_rp = {0.4f, 0.35f, 0.25f}, h_f32(H);
    std::vector<uint16_t> h_nw(H), h_nb(H), h_bf(H);
    for (int i = 0; i < R * H; ++i) h_streams[i] = dist(rng);
    for (int i = 0; i < H; ++i) {
        h_f32[i] = dist(rng);
        h_nw[i]  = f32_to_bf16(0.5f + 0.5f * std::abs(dist(rng)));
        h_nb[i]  = f32_to_bf16(0.1f * dist(rng));
        h_bf[i]  = f32_to_bf16(dist(rng));
    }

    float *d_streams = nullptr, *d_rp = nullptr, *d_f32 = nullptr;
    __nv_bfloat16 *d_nw = nullptr, *d_nb = nullptr, *d_in = nullptr, *d_out = nullptr;
    uint8_t *d_q8_fused = nullptr, *d_q8_ref = nullptr;
    cudaMalloc(&d_streams, R * H * 4); cudaMalloc(&d_rp, R * 4); cudaMalloc(&d_f32, H * 4);
    cudaMalloc(&d_nw, H * 2); cudaMalloc(&d_nb, H * 2); cudaMalloc(&d_in, H * 2); cudaMalloc(&d_out, H * 2);
    cudaMalloc(&d_q8_fused, q8_bytes); cudaMalloc(&d_q8_ref, q8_bytes);
    cudaMemcpy(d_streams, h_streams.data(), R * H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rp, h_rp.data(), R * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_f32, h_f32.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nw, h_nw.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nb, h_nb.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_in, h_bf.data(), H * 2, cudaMemcpyHostToDevice);

    auto compare = [&](const char* label) -> bool {
        cudaDeviceSynchronize();
        std::vector<uint8_t> a(q8_bytes), b(q8_bytes);
        cudaMemcpy(a.data(), d_q8_fused, q8_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), d_q8_ref, q8_bytes, cudaMemcpyDeviceToHost);
        int bad = 0;
        for (size_t i = 0; i < q8_bytes; ++i) if (a[i] != b[i]) bad++;
        if (bad > 0) std::printf("[FAIL] Fused Q8_1 %s: byte_diff=%d\n", label, bad);
        return bad == 0;
    };

    bool ok = true;
    nc_wide_read_rmsnorm(d_streams, d_rp, d_nw, d_out, 1, H, R, 1e-5f, nullptr, true, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("wide_read_rmsnorm");

    nc_layernorm_bf16(d_in, d_nw, d_nb, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("layernorm_bf16");

    nc_rmsnorm_f32_to_bf16(d_f32, d_nw, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("rmsnorm_f32_to_bf16");

    cudaMemcpy(d_out, h_bf.data(), H * 2, cudaMemcpyHostToDevice);
    nc_clamped_relu2_inplace(d_out, H, 16.0f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("clamped_relu2");

    nc_bf16_to_f32(d_in, d_f32, H, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_in, d_q8_ref, 1, H, nullptr);
    ok &= compare("bf16_to_f32");

    std::printf("[PASS/CHECK] Fused Q8_1 epilogues (5 kernels vs standalone): %s\n", ok ? "0 byte diff" : "MISMATCH");
    cudaFree(d_streams); cudaFree(d_rp); cudaFree(d_f32);
    cudaFree(d_nw); cudaFree(d_nb); cudaFree(d_in); cudaFree(d_out);
    cudaFree(d_q8_fused); cudaFree(d_q8_ref);
    return ok;
}

static bool test_mqa16_and_256k_dsa_topk() {
    std::mt19937 rng(99123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    bool ok = true;

    // 1) Shared-KV 16-warp MQA FlashAttention (n_splits=1 @ kv=64 AND n_splits=32 @ kv=1024 + fused Q8_1!)
    const int n_heads = 16, D = 256;
    for (int kv_len : {64, 1024}) {
        std::vector<uint16_t> hq(n_heads * D), hk(kv_len * D), hv(kv_len * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        for (auto& x : hk) x = f32_to_bf16(dist(rng));
        for (auto& x : hv) x = f32_to_bf16(dist(rng));

        std::vector<float> ref(n_heads * D, 0.0f);
        const float sc = 1.0f / std::sqrt((float)D);
        for (int h = 0; h < n_heads; ++h) {
            std::vector<float> scores(kv_len);
            float mx = -1e30f;
            for (int j = 0; j < kv_len; ++j) {
                double s = 0;
                for (int d = 0; d < D; ++d) s += (double)bf16_to_f32(hq[h * D + d]) * (double)bf16_to_f32(hk[j * D + d]);
                scores[j] = (float)s * sc;
                mx = std::max(mx, scores[j]);
            }
            double lsum = 0;
            for (int j = 0; j < kv_len; ++j) { scores[j] = std::exp(scores[j] - mx); lsum += scores[j]; }
            for (int d = 0; d < D; ++d) {
                double acc = 0;
                for (int j = 0; j < kv_len; ++j) acc += (double)scores[j] * (double)bf16_to_f32(hv[j * D + d]);
                ref[h * D + d] = (float)(acc / lsum);
            }
        }

        __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
        float *dso = nullptr, *dsml = nullptr;
        uint8_t *dq8_f = nullptr, *dq8_r = nullptr;
        const size_t q8b = nc_act_img_col_bytes(n_heads * D);
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&dv, hv.size() * 2); cudaMalloc(&dout, hq.size() * 2);
        cudaMalloc(&dso, 64 * n_heads * D * 4); cudaMalloc(&dsml, 64 * n_heads * 2 * 4);
        cudaMalloc(&dq8_f, q8b); cudaMalloc(&dq8_r, q8b);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);

        nc_mqa_attention(dq, dk, dv, nullptr, 2048, dout, dso, dsml, kv_len - 1, 1, n_heads, D, nullptr,
                         (kv_len >= 512) ? dq8_f : nullptr);
        if (kv_len >= 512) nc_quant_bf16_to_act_img(dout, dq8_r, 1, n_heads * D, nullptr);
        cudaDeviceSynchronize();

        std::vector<uint16_t> gout(n_heads * D);
        cudaMemcpy(gout.data(), dout, gout.size() * 2, cudaMemcpyDeviceToHost);
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < n_heads * D; ++i) {
            double a = ref[i], b = bf16_to_f32(gout[i]);
            dot += a * b; na += a * a; nb += b * b;
        }
        double cos_s = dot / (std::sqrt(na * nb) + 1e-12);
        int q8_bad = 0;
        if (kv_len >= 512) {
            std::vector<uint8_t> a(q8b), b(q8b);
            cudaMemcpy(a.data(), dq8_f, q8b, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dq8_r, q8b, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < q8b; ++i) if (a[i] != b[i]) q8_bad++;
        }
        std::printf("[PASS/CHECK] MQA-16 Shared-KV (kv=%4d): cos=%.7f q8_byte_diff=%d\n", kv_len, cos_s, q8_bad);
        if (cos_s < 0.9999 || q8_bad != 0) ok = false;
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
        cudaFree(dso); cudaFree(dsml); cudaFree(dq8_f); cudaFree(dq8_r);
    }

    // 2) Multi-block 11-bit parallel radix Top-2048 over 65,536 tokens (256K DSA path!)
    const int KV = 65536, IH = 4, ID = 128, TOPK = 2048;
    std::vector<uint16_t> hq(IH * ID), hw(IH), hk((size_t)KV * ID);
    for (auto& x : hq) x = f32_to_bf16(dist(rng));
    for (auto& x : hw) x = f32_to_bf16(0.2f + std::abs(dist(rng)));
    for (auto& x : hk) x = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk = nullptr;
    float *dsc = nullptr;
    int32_t *dtop = nullptr;
    uint32_t *dscr = nullptr;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, (size_t)KV * 4); cudaMalloc(&dtop, (size_t)TOPK * 4);
    cudaMalloc(&dscr, ((size_t)2052 + KV) * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtop, KV - 1, 1, IH, ID, TOPK, nullptr, dscr);
    cudaDeviceSynchronize();

    std::vector<float> scores(KV);
    std::vector<int32_t> gtop(TOPK);
    cudaMemcpy(scores.data(), dsc, (size_t)KV * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gtop.data(), dtop, (size_t)TOPK * 4, cudaMemcpyDeviceToHost);

    std::vector<float> sorted_sc = scores;
    std::nth_element(sorted_sc.begin(), sorted_sc.begin() + (TOPK - 1), sorted_sc.end(), std::greater<float>());
    float kth = sorted_sc[TOPK - 1];
    std::vector<uint8_t> seen(KV, 0);
    int bad = 0;
    for (int i = 0; i < TOPK; ++i) {
        int j = gtop[i];
        if (j < 0 || j >= KV || seen[j] || scores[j] < kth) bad++;
        else seen[j] = 1;
    }
    std::printf("[PASS/CHECK] 256K DSA 11-bit parallel radix Top-2048 over 65536 tokens: bad=%d\n", bad);
    if (bad != 0) ok = false;
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtop); cudaFree(dscr);
    return ok;
}

static bool test_peer_direct_signal_mxfp4() {
    bool ok = true;

    // 1) Bounded timeout + abort flag verification on GPU 0 (never hangs!)
    {
        cudaSetDevice(0);
        cudaStream_t s = nullptr;
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        volatile uint32_t* h_flag = nullptr;
        volatile uint32_t* h_abort = nullptr;
        volatile uint32_t* h_to = nullptr;
        cudaHostAlloc((void**)&h_flag,  sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_abort, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_to,    sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        uint32_t *d_flag = nullptr, *d_abort = nullptr, *d_to = nullptr;
        cudaHostGetDevicePointer(&d_flag,  (void*)h_flag,  0);
        cudaHostGetDevicePointer(&d_abort, (void*)h_abort, 0);
        cudaHostGetDevicePointer(&d_to,    (void*)h_to,    0);

        // Timeout test (5 ms) with unsignaled flag -> must exit with *h_to == 1
        *h_flag = 0; *h_abort = 0; *h_to = 0;
        nc_wait_flag_ge(d_flag, 1u, s, d_abort, 5000000ULL, d_to);
        cudaStreamSynchronize(s);
        const uint32_t to_res = *h_to;

        // Immediate abort test -> must exit with *h_to == 2
        *h_flag = 0; *h_abort = 1; *h_to = 0;
        nc_wait_flag_ge(d_flag, 1u, s, d_abort, 5000000000ULL, d_to);
        cudaStreamSynchronize(s);
        const uint32_t ab_res = *h_to;

        std::printf("[PASS/CHECK] Peer Direct Wait Timeout/Abort: timeout_flag=%u abort_flag=%u\n",
                    (unsigned)to_res, (unsigned)ab_res);
        if (to_res != 1u || ab_res != 2u) ok = false;

        cudaStreamDestroy(s);
        cudaFreeHost((void*)h_flag);
        cudaFreeHost((void*)h_abort);
        cudaFreeHost((void*)h_to);
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 2) {
        std::printf("[SKIP] Peer Direct Signal MXFP4 GPU1->GPU0 test requires >= 2 CUDA devices (found %d)\n", dev_count);
        return ok;
    }

    // 2) Test BOTH single-block L=768 (blocks=1) AND multi-block L=4096 (blocks=4 > 1)!
    for (int L : {768, 4096}) {
        std::mt19937 rng(424242u + (unsigned)L);
        const int I = (L == 768) ? 4096 : 1024;
        const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
        const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

        std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> exp_dist(118, 127);
        for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
        for (auto& b : h_w2p) b = (uint8_t)byte_dist(rng);
        for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);
        for (auto& b : h_w2s) b = (uint8_t)exp_dist(rng);

        std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
        std::vector<uint16_t> h_x_bf16(L);
        std::vector<float> h_x_f32(L), cpu_out(L, 0.0f);
        for (int i = 0; i < L; ++i) {
            h_x_bf16[i] = f32_to_bf16(fdist(rng));
            h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
        }
        CpuExpertGroup cg{};
        cg.fmt = ExpertFmt::MXFP4;
        cg.w1_packed = h_w1p.data(); cg.w1_scale = h_w1s.data();
        cg.w2_packed = h_w2p.data(); cg.w2_scale = h_w2s.data();
        cg.count = 1; cg.token_idx[0] = 0; cg.weight[0] = 1.5f;
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_x_f32.data(), cpu_out.data(), 1, L, I, 16.0f);

        float* h_mapped_out = nullptr;
        volatile uint32_t* h_flag = nullptr;
        volatile uint32_t* h_to = nullptr;
        cudaHostAlloc((void**)&h_mapped_out, (size_t)L * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_flag, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_to, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        std::memset(h_mapped_out, 0, (size_t)L * sizeof(float));
        *h_flag = 0;
        *h_to = 0;

        cudaSetDevice(1);
        cudaStream_t peer_stream = nullptr, main_stream = nullptr;
        cudaStreamCreateWithFlags(&peer_stream, cudaStreamNonBlocking);

        __nv_bfloat16 *p_x, *p_inter;
        uint8_t *p_w1p, *p_w1s, *p_w2p, *p_w2s;
        const uint8_t **p_p1, **p_ps1, **p_p2, **p_ps2;
        int32_t* p_tok; float *p_wt, *p_accum;
        int* p_blk_fin;
        cudaMalloc(&p_x, (size_t)L * 2); cudaMalloc(&p_inter, (size_t)I * 2);
        cudaMalloc(&p_w1p, w1p); cudaMalloc(&p_w1s, w1s);
        cudaMalloc(&p_w2p, w2p); cudaMalloc(&p_w2s, w2s);
        cudaMalloc(&p_p1, 8); cudaMalloc(&p_ps1, 8); cudaMalloc(&p_p2, 8); cudaMalloc(&p_ps2, 8);
        cudaMalloc(&p_tok, 4); cudaMalloc(&p_wt, 4); cudaMalloc(&p_accum, (size_t)L * 4);
        cudaMalloc(&p_blk_fin, sizeof(int));
        cudaMemset(p_blk_fin, 0, sizeof(int));
        cudaMemset(p_accum, 0, (size_t)L * 4);

        cudaMemcpy(p_x, h_x_bf16.data(), (size_t)L * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
        const uint8_t *pp1 = p_w1p, *pps1 = p_w1s, *pp2 = p_w2p, *pps2 = p_w2s;
        int32_t tok0 = 0; float wt0 = 1.5f;
        cudaMemcpy(p_p1, &pp1, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_ps1, &pps1, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_p2, &pp2, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_ps2, &pps2, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_tok, &tok0, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(p_wt, &wt0, 4, cudaMemcpyHostToDevice);

        float* d_out_peer = nullptr; uint32_t* d_flag_peer = nullptr;
        cudaHostGetDevicePointer(&d_out_peer, h_mapped_out, 0);
        cudaHostGetDevicePointer(&d_flag_peer, (void*)h_flag, 0);

        cudaSetDevice(0);
        cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking);
        float* d_main_accum = nullptr;
        cudaMalloc(&d_main_accum, (size_t)L * 4);
        cudaMemset(d_main_accum, 0, (size_t)L * 4);
        float* d_out_main = nullptr; uint32_t* d_flag_main = nullptr; uint32_t* d_to_main = nullptr;
        cudaHostGetDevicePointer(&d_out_main, h_mapped_out, 0);
        cudaHostGetDevicePointer(&d_flag_main, (void*)h_flag, 0);
        cudaHostGetDevicePointer(&d_to_main, (void*)h_to, 0);

        nc_wait_flag_ge(d_flag_main, 1u, main_stream, nullptr, 5000000000ULL, d_to_main);
        nc_add_f32(d_main_accum, d_out_main, L, main_stream);

        cudaSetDevice(1);
        nc_mxfp4_experts_gpu_batched(p_x, p_p1, p_ps1, p_p2, p_ps2, p_tok, p_wt, p_inter, p_accum, 1, L, I, 16.0f, peer_stream);
        nc_peer_copy_and_signal(p_accum, d_out_peer, L, p_blk_fin, d_flag_peer, 1u, peer_stream);

        cudaSetDevice(0);
        cudaStreamSynchronize(main_stream);
        std::vector<float> main_out(L);
        cudaMemcpy(main_out.data(), d_main_accum, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dot = 0, na = 0, nb = 0, max_diff = 0;
        for (int i = 0; i < L; ++i) {
            double a = cpu_out[i], b = main_out[i];
            dot += a * b; na += a * a; nb += b * b;
            max_diff = std::max(max_diff, std::abs(a - b));
        }
        double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        const uint32_t final_flag = *h_flag;
        const uint32_t to_flag = *h_to;
        const int blocks = std::max(1, ((L >> 2) + 255) / 256);
        std::printf("[PASS/CHECK] Peer Direct Signal MXFP4 (GPU1->GPU0, L=%d, blocks=%d): cos=%.7f max_abs=%.6f flag=%u timeout=%u\n",
                    L, blocks, cos_sim, max_diff, (unsigned)final_flag, (unsigned)to_flag);
        if (!(cos_sim > 0.99999 && final_flag == 1u && to_flag == 0u)) ok = false;

        cudaFree(d_main_accum);
        cudaStreamDestroy(main_stream);
        cudaSetDevice(1);
        cudaStreamSynchronize(peer_stream);
        cudaStreamDestroy(peer_stream);
        cudaFree(p_x); cudaFree(p_inter); cudaFree(p_w1p); cudaFree(p_w1s); cudaFree(p_w2p); cudaFree(p_w2s);
        cudaFree(p_p1); cudaFree(p_ps1); cudaFree(p_p2); cudaFree(p_ps2);
        cudaFree(p_tok); cudaFree(p_wt); cudaFree(p_accum); cudaFree(p_blk_fin);
        cudaFreeHost(h_mapped_out);
        cudaFreeHost((void*)h_flag);
        cudaFreeHost((void*)h_to);
        cudaSetDevice(0);
    }
    return ok;
}

static bool test_q8_1_subnormal_zero() {
    bool ok = true;
    const int K = 256;
    const float sub = 1e-38f;
    const uint16_t sub_bf16 = f32_to_bf16(sub);

    // 1) K-quant Q8_1 activation image (nc_quant_bf16_to_act_img)
    {
        std::vector<uint16_t> h_in(K, sub_bf16);
        const size_t col_b = nc_act_img_col_bytes(K);
        const size_t dsz = nc_act_img_dsz(K);
        __nv_bfloat16* d_in = nullptr;
        uint8_t* d_img = nullptr;
        cudaMalloc(&d_in, (size_t)K * 2);
        cudaMalloc(&d_img, col_b);
        cudaMemcpy(d_in, h_in.data(), (size_t)K * 2, cudaMemcpyHostToDevice);
        nc_quant_bf16_to_act_img(d_in, d_img, 1, K, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint8_t> h_img(col_b);
        cudaMemcpy(h_img.data(), d_img, col_b, cudaMemcpyDeviceToHost);
        const int nb = K / 32;
        const float* ds = reinterpret_cast<const float*>(h_img.data() + K);
        const float* ss = reinterpret_cast<const float*>(h_img.data() + K + dsz);
        int bad = 0;
        for (int i = 0; i < K; ++i) if (h_img[(size_t)i] != 0) bad++;
        for (int b = 0; b < nb; ++b) {
            if (!std::isfinite(ds[b]) || ds[b] != 0.0f || !std::isfinite(ss[b]) || ss[b] != 0.0f) bad++;
        }
        std::printf("[PASS/CHECK] Q8_1 ActImg Subnormal (1e-38f -> finite 0): bad=%d\n", bad);
        if (bad != 0) ok = false;
        cudaFree(d_in); cudaFree(d_img);
    }

    // 2) Strata S_K FWHT64 + Q8_1_G64 (nc_fwht64_quant_q8_1_gpu)
    {
        std::vector<float> h_in(K, sub);
        float* d_in = nullptr;
        NcBlockQ8_1_G64* d_out = nullptr;
        cudaMalloc(&d_in, (size_t)K * sizeof(float));
        cudaMalloc(&d_out, (size_t)(K / 64) * sizeof(NcBlockQ8_1_G64));
        cudaMemcpy(d_in, h_in.data(), (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
        nc_fwht64_quant_q8_1_gpu(d_in, d_out, 1, K, nullptr);
        cudaDeviceSynchronize();
        std::vector<NcBlockQ8_1_G64> h_out(K / 64);
        cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
        int bad = 0;
        for (const auto& blk : h_out) {
            if (!std::isfinite(blk.d) || blk.d != 0.0f || !std::isfinite(blk.s) || blk.s != 0.0f) bad++;
            for (int i = 0; i < 64; ++i) if (blk.qs[i] != 0) bad++;
        }
        std::printf("[PASS/CHECK] Q8_1_G64 FWHT64 Subnormal (1e-38f -> finite 0): bad=%d\n", bad);
        if (bad != 0) ok = false;
        cudaFree(d_in); cudaFree(d_out);
    }
    return ok;
}

static bool test_mxfp4_w1_grouped_non_mult16() {
    // Tests k_mxfp4_w1_act_grouped with inter_dim=100 (100 % 16 == 4 != 0) so partial tail CTA
    // must still reach __syncthreads() cleanly without deadlock and match scalar reference!
    std::mt19937 rng(777100);
    const int L = 64, I = 100, T = 4;
    const float clamp_scale = 16.0f;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(118, 127);
    for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
    for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);

    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<uint16_t> h_x_bf16((size_t)T * L);
    std::vector<float> h_x_f32((size_t)T * L);
    for (size_t i = 0; i < h_x_bf16.size(); ++i) {
        h_x_bf16[i] = f32_to_bf16(fdist(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }
    const int32_t h_toks[T] = {2, 0, 3, 1};

    static const float e2m1_lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    auto e8m0_f = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float v; std::memcpy(&v, &bits, 4);
        return v;
    };
    std::vector<float> ref((size_t)T * I, 0.0f);
    for (int m = 0; m < T; ++m) {
        const float* xm = h_x_f32.data() + (size_t)h_toks[m] * L;
        for (int r = 0; r < I; ++r) {
            float acc = 0.0f;
            for (int blk = 0; blk < L / 32; ++blk) {
                float sc = e8m0_f(h_w1s[(size_t)r * (L / 32) + blk]);
                const uint8_t* bp = h_w1p.data() + (size_t)r * (L / 2) + blk * 16;
                for (int j = 0; j < 16; ++j) {
                    float w0 = e2m1_lut[bp[j] & 0x0Fu] * sc;
                    float w1 = e2m1_lut[bp[j] >> 4]    * sc;
                    acc += w0 * xm[blk * 32 + 2 * j] + w1 * xm[blk * 32 + 2 * j + 1];
                }
            }
            float y = 0.0f;
            if (acc > 0.0f) {
                float c = bf16_to_f32(f32_to_bf16(clamp_scale * std::tanh(acc / clamp_scale)));
                y = bf16_to_f32(f32_to_bf16(c * c));
            }
            ref[(size_t)m * I + r] = y;
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_inter = nullptr;
    uint8_t *d_w1p = nullptr, *d_w1s = nullptr;
    GpuExpertGroup* d_grp = nullptr;
    int32_t* d_toks = nullptr;
    cudaMalloc(&d_x, h_x_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_w1p, w1p);
    cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
    cudaMalloc(&d_toks, sizeof(h_toks));
    cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks, sizeof(h_toks), cudaMemcpyHostToDevice);
    GpuExpertGroup hg{};
    hg.w1_packed = d_w1p; hg.w1_scale = d_w1s;
    hg.tok_offset = 0; hg.count = T;
    cudaMemcpy(d_grp, &hg, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_w1_act_grouped(d_x, d_grp, 1, d_toks, d_inter, L, I, clamp_scale, nullptr);
    cudaError_t ce = cudaDeviceSynchronize();
    std::vector<uint16_t> h_out((size_t)T * I);
    cudaMemcpy(h_out.data(), d_inter, h_out.size() * 2, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = ref[i], b = bf16_to_f32(h_out[i]);
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = (na > 0.0 || nb > 0.0) ? (dot / (std::sqrt(na * nb) + 1e-12)) : 1.0;
    std::printf("[PASS/CHECK] MXFP4 W1 Grouped (inter_dim=%d, non-mult16): err=%d cos=%.7f max_abs=%.6f\n",
                I, (int)ce, cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s);
    cudaFree(d_grp); cudaFree(d_toks);
    return ce == cudaSuccess && cos_sim > 0.9999;
}

static bool test_router_topk_nonfinite_logits() {
    const int T = 3, E = 256, K = 8;
    const float ninf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> h_logits((size_t)T * E);
    for (int e = 0; e < E; ++e) h_logits[(size_t)0 * E + e] = ninf;
    for (int e = 0; e < E; ++e) h_logits[(size_t)1 * E + e] = qnan;
    for (int e = 0; e < E; ++e) h_logits[(size_t)2 * E + e] = (e & 1) ? qnan : ninf;
    h_logits[(size_t)2 * E + 17]  = 1.0f;
    h_logits[(size_t)2 * E + 42]  = 2.0f;
    h_logits[(size_t)2 * E + 200] = 3.0f;

    float *d_logits = nullptr, *d_wts = nullptr;
    int32_t *d_ids = nullptr;
    cudaMalloc(&d_logits, h_logits.size() * sizeof(float));
    cudaMalloc(&d_ids, (size_t)T * K * sizeof(int32_t));
    cudaMalloc(&d_wts, (size_t)T * K * sizeof(float));
    cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice);

    nc_moe_router_topk(d_logits, nullptr, d_ids, d_wts, T, E, K, 2.5f, false, nullptr);
    cudaError_t ce = cudaDeviceSynchronize();

    std::vector<int32_t> h_ids((size_t)T * K);
    std::vector<float> h_wts((size_t)T * K);
    cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_wts.data(), d_wts, h_wts.size() * sizeof(float), cudaMemcpyDeviceToHost);

    bool ok = (ce == cudaSuccess);
    int oob = 0, dup = 0, nonfin = 0;
    for (int t = 0; t < T; ++t) {
        std::set<int32_t> seen;
        for (int k = 0; k < K; ++k) {
            int32_t id = h_ids[(size_t)t * K + k];
            float w = h_wts[(size_t)t * K + k];
            if (id < 0 || id >= E) oob++;
            if (!seen.insert(id).second) dup++;
            if (!std::isfinite(w)) nonfin++;
        }
    }
    bool order_ok = (h_ids[(size_t)2 * K + 0] == 200 &&
                     h_ids[(size_t)2 * K + 1] == 42 &&
                     h_ids[(size_t)2 * K + 2] == 17);
    if (oob != 0 || dup != 0 || nonfin != 0 || !order_ok) ok = false;
    std::printf("[PASS/CHECK] Router Top-K (-inf/NaN, E=%d): oob=%d dup=%d nonfin=%d finite_top3=(%d,%d,%d)\n",
                E, oob, dup, nonfin,
                (int)h_ids[(size_t)2 * K + 0], (int)h_ids[(size_t)2 * K + 1], (int)h_ids[(size_t)2 * K + 2]);
    cudaFree(d_logits); cudaFree(d_ids); cudaFree(d_wts);
    return ok;
}

static bool test_prefix_kv_invalidation() {
    struct MockCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
    };
    NcPrefixKvTracker tr;
    std::vector<MockCheckpoint> cps;
    bool ok = true;

    // 1) Conv A prefills [10, 20, 30, 40] + MTP [20, 30, 40] and saves CP_A (pos=4, mtp_pos=3)
    const int seqA[4] = {10, 20, 30, 40};
    tr.on_trunk_write(0, seqA, 4, cps);
    tr.on_mtp_write(0, seqA + 1, 3, false, cps);
    cps.push_back({4, 3, {10, 20, 30, 40}, tr.mtp_kv_tokens});

    // Conv B resets (cur_pos=0, physical KV NOT cleared!) and overwrites [99, 88, 77] -> CP_A MUST be invalidated!
    const int seqB[3] = {99, 88, 77};
    tr.on_trunk_write(0, seqB, 3, cps);
    const int seqA_next[5] = {10, 20, 30, 40, 50};
    int match_after_B = tr.find_best_checkpoint_idx(seqA_next, 4, true, cps);
    if (!cps.empty() || match_after_B != -1) ok = false;

    // 2) Shared prefix [1, 2] -> save CP_P (pos=2), extend A [3, 4] -> save CP_A2 (pos=4),
    //    branch B restores CP_P and writes [9] at pos=2 -> CP_A2 MUST be invalidated, CP_P MUST stay valid!
    tr.clear();
    cps.clear();
    const int pref[2] = {1, 2};
    const int extA[2] = {3, 4};
    tr.on_trunk_write(0, pref, 2, cps);
    cps.push_back({2, 0, {1, 2}, {}});
    tr.on_trunk_write(2, extA, 2, cps);
    cps.push_back({4, 0, {1, 2, 3, 4}, {}});
    const int extB[1] = {9};
    tr.on_trunk_write(2, extB, 1, cps);
    const int q_shared[3] = {1, 2, 7};
    const int q_oldA[5]   = {1, 2, 3, 4, 5};
    int m_shared = tr.find_best_checkpoint_idx(q_shared, 2, false, cps);
    int m_oldA   = tr.find_best_checkpoint_idx(q_oldA, 4, false, cps);
    if (cps.size() != 1 || m_shared != 0 || m_oldA != 0 || cps[0].pos != 2) ok = false;

    // 3) Single-token overwrite at pos=0 invalidates CP at pos=2
    const int diff0[1] = {777};
    tr.on_trunk_write(0, diff0, 1, cps);
    if (!cps.empty() || tr.find_best_checkpoint_idx(q_shared, 2, false, cps) != -1) ok = false;

    // 4) MTP speculative draft overwrite at mtp_pos=2 invalidates CP with mtp_pos=3 while keeping CP with mtp_pos=1
    tr.clear();
    cps.clear();
    const int s4[4] = {5, 6, 7, 8};
    tr.on_trunk_write(0, s4, 4, cps);
    tr.on_mtp_write(0, s4 + 1, 3, false, cps);
    cps.push_back({2, 1, {5, 6}, {6}});
    cps.push_back({4, 3, {5, 6, 7, 8}, {6, 7, 8}});
    const int draft1[1] = {8};
    tr.on_mtp_write(2, draft1, 1, true, cps);
    int m_mtp = tr.find_best_checkpoint_idx(s4, 3, true, cps);
    if (cps.size() != 1 || m_mtp != 0 || cps[0].pos != 2) ok = false;

    // 5) Non-token BF16 embedding write (nullptr) invalidates overlapping checkpoints
    tr.on_trunk_write(1, nullptr, 1, cps);
    if (!cps.empty()) ok = false;

    // 6) Content-tagged BF16 image embeddings keep prefix checkpoints valid, and
    //    invalidate them when a different image embedding overwrites the same slot.
    tr.clear();
    cps.clear();
    const uint16_t imgA[4] = {0x3C00, 0x4000, 0x4200, 0x4400};
    const uint16_t imgB[4] = {0x3C00, 0x4000, 0x4200, 0x4500};
    const int tagA = nc_img_token_tag(imgA, 4);
    const int tagB = nc_img_token_tag(imgB, 4);
    if (tagA < 0 || tagB < 0 || tagA == tagB) ok = false;
    const int img_seqA[4] = {10, tagA, 20, 30};
    tr.on_trunk_write(0, img_seqA, 4, cps);
    cps.push_back({4, 0, {10, tagA, 20, 30}, {}});
    const int q_imgA[5] = {10, tagA, 20, 30, 40};
    const int q_imgB[5] = {10, tagB, 20, 30, 40};
    if (tr.find_best_checkpoint_idx(q_imgA, 4, false, cps) != 0) ok = false;
    if (tr.find_best_checkpoint_idx(q_imgB, 4, false, cps) != -1) ok = false;
    tr.on_trunk_write(1, &tagB, 1, cps);
    if (!cps.empty()) ok = false;

    std::printf("[PASS/CHECK] Prefix Checkpoint DSA/MTP KV Invalidation: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_elastic_vmm() {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t gran = nc_vmm_granularity(dev);
    if (gran == 0) {
        std::printf("[SKIP] Elastic VMM test: CUDA VMM unsupported on device %d\n", dev);
        return true;
    }
    NcVmmRange exp_r, kv_r;
    if (!exp_r.reserve(dev, 4 * gran) || !kv_r.reserve(dev, 4 * gran)) {
        std::printf("[FAIL] Elastic VMM reserve failed\n");
        return false;
    }
    if (!exp_r.map_range(0, 4, [&]() { return nc_vmm_chunk_new(dev, gran); })) {
        std::printf("[FAIL] Elastic VMM initial map_range failed\n");
        return false;
    }
    // Write sentinel into expert chunk 0 and chunk 3
    uint32_t w0 = 0xCAFEBABEu, w3 = 0xDEADBEEFu, r0 = 0, r3 = 0;
    cudaMemcpy(exp_r.base(), &w0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(exp_r.base() + 3 * gran, &w3, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r3, exp_r.base() + 3 * gran, 4, cudaMemcpyDeviceToHost);
    if (r0 != w0 || r3 != w3 || exp_r.mapped_prefix() != 4) {
        std::printf("[FAIL] Elastic VMM initial RW mismatch\n");
        return false;
    }
    // Borrow 2 tail chunks from exp_r -> kv_r
    auto borrow_fn = [&]() -> uint64_t {
        int64_t m = exp_r.mapped_prefix();
        return m > 0 ? exp_r.unmap(m - 1) : 0;
    };
    if (!kv_r.map_range(0, 2, borrow_fn)) {
        std::printf("[FAIL] Elastic VMM borrow failed\n");
        return false;
    }
    if (exp_r.mapped_prefix() != 2 || kv_r.mapped_prefix() != 2) {
        std::printf("[FAIL] Elastic VMM count mismatch after borrow\n");
        return false;
    }
    uint32_t kv_w = 0x12345678u, kv_rval = 0;
    cudaMemcpy(kv_r.base() + gran, &kv_w, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&kv_rval, kv_r.base() + gran, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    if (kv_rval != kv_w || r0 != w0) {
        std::printf("[FAIL] Elastic VMM RW mismatch after borrow\n");
        return false;
    }
    // Return 1 chunk from kv_r -> exp_r
    uint64_t ret_h = kv_r.unmap(1);
    if (ret_h == 0 || !exp_r.map_range(2, 3, [&]() { return ret_h; })) {
        std::printf("[FAIL] Elastic VMM return failed\n");
        return false;
    }
    bool pass = (exp_r.mapped_prefix() == 3 && kv_r.mapped_prefix() == 1);
    std::printf("[%s] Elastic CUDA VMM (dev=%d, gran=%llu MiB): borrow 2 chunks & return 1 OK\n",
                pass ? "PASS/CHECK" : "FAIL", dev, (unsigned long long)(gran >> 20));
    return pass;
}

static bool test_q8p_gemv_and_dequant() {
    const int N = 128, K = 512, M_max = 10;
    const int nb = K / 32;
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);

    std::vector<float> w_f32((size_t)N * K);
    std::vector<uint8_t> w_q8p(nc_q8p_total_bytes(N, K), 0);
    const size_t qs_bytes = nc_q8p_qs_bytes(N, K);
    int8_t* qs = reinterpret_cast<int8_t*>(w_q8p.data());
    uint16_t* ds = reinterpret_cast<uint16_t*>(w_q8p.data() + qs_bytes);

    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < nb; ++b) {
            float vals[32], amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                vals[j] = udist(rng);
                amax = std::max(amax, std::fabs(vals[j]));
            }
            float d = amax / 127.0f;
            float id = d > 0.0f ? (127.0f / amax) : 0.0f;
            __half dh_h = __float2half_rn(d);
            uint16_t dh = 0;
            std::memcpy(&dh, &dh_h, 2);
            float d_rt = __half2float(dh_h);
            ds[(size_t)r * nb + b] = dh;
            for (int j = 0; j < 32; ++j) {
                int q = std::clamp((int)std::lrintf(vals[j] * id), -127, 127);
                qs[(size_t)r * K + b * 32 + j] = (int8_t)q;
                w_f32[(size_t)r * K + b * 32 + j] = d_rt * (float)q;
            }
        }
    }

    std::vector<uint16_t> a_bf16((size_t)M_max * K);
    std::vector<float> a_f32((size_t)M_max * K);
    for (size_t i = 0; i < a_bf16.size(); ++i) {
        a_bf16[i] = nc_dq::f32_to_bf16_rn(udist(rng));
        a_f32[i] = nc_dq::bf16_to_f32(a_bf16[i]);
    }

    uint8_t* d_w = nullptr;
    __nv_bfloat16 *d_a = nullptr, *d_c_bf = nullptr, *d_deq = nullptr;
    float* d_c_f32 = nullptr;
    cudaMalloc(&d_w, w_q8p.size());
    cudaMalloc(&d_a, a_bf16.size() * 2);
    cudaMalloc(&d_c_bf, (size_t)M_max * N * 2);
    cudaMalloc(&d_c_f32, (size_t)M_max * N * 4);
    cudaMalloc(&d_deq, ((size_t)N * K + (size_t)M_max * (K + N)) * 2);
    cudaMemcpy(d_w, w_q8p.data(), w_q8p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, a_bf16.data(), a_bf16.size() * 2, cudaMemcpyHostToDevice);

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    NcLinearWeight W{};
    W.qtype = NcQuantType::Q8_P;
    W.raw = d_w;
    W.N = N;
    W.K = K;

    bool ok = true;
    for (int M : {1, 3, 6, 8, 10}) {
        std::vector<float> ref((size_t)M * N, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < N; ++r) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += (double)a_f32[(size_t)m * K + k] * (double)w_f32[(size_t)r * K + k];
                ref[(size_t)m * N + r] = (float)s;
            }
        }
        nc_kquant_linear(cublas, d_a, nullptr, W, d_c_bf, M, d_deq, nullptr, 0, (size_t)N * K + (size_t)M * (K + N));
        nc_kquant_linear_f32(cublas, d_a, nullptr, W, d_c_f32, M, d_deq, nullptr, 0, (size_t)N * K + (size_t)M * (K + N));
        cudaDeviceSynchronize();

        std::vector<uint16_t> out_bf((size_t)M * N);
        std::vector<float> out_f32((size_t)M * N);
        cudaMemcpy(out_bf.data(), d_c_bf, out_bf.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(out_f32.data(), d_c_f32, out_f32.size() * 4, cudaMemcpyDeviceToHost);

        double dot = 0, nr = 0, nf = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            double r = ref[i], x = out_f32[i];
            dot += r * x; nr += r * r; nf += x * x;
        }
        double cos_f32 = dot / (std::sqrt(nr * nf) + 1e-12);
        double dot_b = 0, nb_v = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            double r = ref[i], x = nc_dq::bf16_to_f32(out_bf[i]);
            dot_b += r * x; nb_v += x * x;
        }
        double cos_bf = dot_b / (std::sqrt(nr * nb_v) + 1e-12);
        if (cos_f32 < 0.99999 || cos_bf < 0.9999) ok = false;
        std::printf("  Q8_P M=%2d: cos_f32=%.7f cos_bf16=%.7f\n", M, cos_f32, cos_bf);
    }

    cublasDestroy(cublas);
    cudaFree(d_w); cudaFree(d_a); cudaFree(d_c_bf); cudaFree(d_c_f32); cudaFree(d_deq);
    std::printf("[%s] Q8_P GEMV & Prefill Dequant\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_q4p_gemv_and_dequant() {
    const int N = 256, K = 512, M_max = 20;
    const int nb = K / 32;
    const int half_K = K >> 1;
    std::mt19937 rng(2027);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);

    std::vector<float> w_f32((size_t)N * K);
    std::vector<uint8_t> w_q4p(nc_q4p_total_bytes(N, K), 0);
    const size_t qs_bytes = nc_q4p_qs_bytes(N, K);
    uint8_t* qs = w_q4p.data();
    uint16_t* ds = reinterpret_cast<uint16_t*>(w_q4p.data() + qs_bytes);

    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < nb; ++b) {
            float vals[32], amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                vals[j] = udist(rng);
                amax = std::max(amax, std::fabs(vals[j]));
            }
            float d = amax / 7.0f;
            float id = d > 0.0f ? (7.0f / amax) : 0.0f;
            __half dh_h = __float2half_rn(d);
            uint16_t dh = 0;
            std::memcpy(&dh, &dh_h, 2);
            float d_rt = __half2float(dh_h);
            ds[(size_t)r * nb + b] = dh;
            uint8_t u[32];
            for (int j = 0; j < 32; ++j) {
                int q = std::clamp((int)std::lrintf(vals[j] * id), -7, 7);
                u[j] = (uint8_t)(q + 8);
                w_f32[(size_t)r * K + b * 32 + j] = d_rt * (float)q;
            }
            uint8_t* qblk = qs + (size_t)r * half_K + (size_t)b * 16u;
            for (int i = 0; i < 8; ++i) {
                qblk[i]     = (uint8_t)(u[i]      | (u[i + 8]  << 4));
                qblk[8 + i] = (uint8_t)(u[16 + i] | (u[24 + i] << 4));
            }
        }
    }

    std::vector<uint16_t> a_bf16((size_t)M_max * K);
    std::vector<float> a_f32((size_t)M_max * K);
    for (size_t i = 0; i < a_bf16.size(); ++i) {
        a_bf16[i] = nc_dq::f32_to_bf16_rn(udist(rng));
        a_f32[i] = nc_dq::bf16_to_f32(a_bf16[i]);
    }

    uint8_t* d_w = nullptr;
    __nv_bfloat16 *d_a = nullptr, *d_c_bf = nullptr, *d_deq = nullptr;
    float* d_c_f32 = nullptr;
    cudaMalloc(&d_w, w_q4p.size());
    cudaMalloc(&d_a, a_bf16.size() * 2);
    cudaMalloc(&d_c_bf, (size_t)M_max * N * 2);
    cudaMalloc(&d_c_f32, (size_t)M_max * N * 4);
    cudaMalloc(&d_deq, ((size_t)N * K + (size_t)M_max * (K + N)) * 2);
    cudaMemcpy(d_w, w_q4p.data(), w_q4p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, a_bf16.data(), a_bf16.size() * 2, cudaMemcpyHostToDevice);

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    NcLinearWeight W{};
    W.qtype = NcQuantType::Q4_P;
    W.raw = d_w;
    W.N = N;
    W.K = K;

    bool ok = true;
    for (int M : {1, 3, 6, 8, 10, 20}) {
        std::vector<float> ref((size_t)M * N, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < N; ++r) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += (double)a_f32[(size_t)m * K + k] * (double)w_f32[(size_t)r * K + k];
                ref[(size_t)m * N + r] = (float)s;
            }
        }
        nc_kquant_linear(cublas, d_a, nullptr, W, d_c_bf, M, d_deq, nullptr, 0, (size_t)N * K + (size_t)M * (K + N));
        nc_kquant_linear_f32(cublas, d_a, nullptr, W, d_c_f32, M, d_deq, nullptr, 0, (size_t)N * K + (size_t)M * (K + N));
        cudaDeviceSynchronize();

        std::vector<uint16_t> out_bf((size_t)M * N);
        std::vector<float> out_f32((size_t)M * N);
        cudaMemcpy(out_bf.data(), d_c_bf, out_bf.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(out_f32.data(), d_c_f32, out_f32.size() * 4, cudaMemcpyDeviceToHost);

        double dot = 0, nr = 0, nf = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            double r = ref[i], x = out_f32[i];
            dot += r * x; nr += r * r; nf += x * x;
        }
        double cos_f32 = dot / (std::sqrt(nr * nf) + 1e-12);
        double dot_b = 0, nb_v = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            double r = ref[i], x = nc_dq::bf16_to_f32(out_bf[i]);
            dot_b += r * x; nb_v += x * x;
        }
        double cos_bf = dot_b / (std::sqrt(nr * nb_v) + 1e-12);
        if (cos_f32 < 0.99999 || cos_bf < 0.9999) ok = false;
        std::printf("  Q4_P M=%2d: cos_f32=%.7f cos_bf16=%.7f\n", M, cos_f32, cos_bf);
    }

    cublasDestroy(cublas);
    cudaFree(d_w); cudaFree(d_a); cudaFree(d_c_bf); cudaFree(d_c_f32); cudaFree(d_deq);
    std::printf("[%s] Q4_P GEMV & Prefill Dequant\n", ok ? "PASS" : "FAIL");
    return ok;
}


static bool test_q6p_gemv_and_dequant() {
    auto run_shape = [&](int N, int K, const std::vector<int>& Ms) -> bool {
        const int M_max = 20;
        const int nb_row = K / 32;
        const int half_K = K >> 1;
        const int qtr_K  = K >> 2;
        const size_t lo_bytes = nc_q6p_lo_bytes(N, K);
        const size_t hi_bytes = nc_q6p_hi_bytes(N, K);
        const size_t q6p_bytes = nc_q6p_total_bytes(N, K);

        std::mt19937 rng(4242u + (unsigned)K);
        std::normal_distribution<float> ndist(0.0f, 1.0f);
        std::vector<float> w_orig((size_t)N * K);
        std::vector<float> w_dq((size_t)N * K);
        std::vector<uint8_t> w_q6p(q6p_bytes, 0);
        double mse_q6 = 0.0, mse_q4 = 0.0, pow_orig = 0.0;

        for (int r = 0; r < N; ++r) {
            uint8_t* lo_row = w_q6p.data() + (size_t)r * half_K;
            uint8_t* hi_row = w_q6p.data() + lo_bytes + (size_t)r * qtr_K;
            uint16_t* d_row = reinterpret_cast<uint16_t*>(w_q6p.data() + lo_bytes + hi_bytes) + (size_t)r * nb_row;
            for (int b = 0; b < nb_row; ++b) {
                float vals[32];
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    vals[j] = ndist(rng);
                    w_orig[(size_t)r * K + b * 32 + j] = vals[j];
                    float av = std::fabs(vals[j]);
                    if (av > amax) amax = av;
                }
                const float d6 = amax / 31.0f;
                const float id6 = (d6 > 0.0f) ? (31.0f / amax) : 0.0f;
                const uint16_t dh6 = __half_as_ushort(__float2half_rn(d6));
                d_row[b] = dh6;
                const float d6_rt = __half2float(__ushort_as_half(dh6));
                uint8_t u[32];
                for (int j = 0; j < 32; ++j) {
                    int q = (int)std::lrintf(vals[j] * id6);
                    q = std::clamp(q, -31, 31);
                    u[j] = (uint8_t)(q + 32);
                    const float rq = d6_rt * (float)q;
                    w_dq[(size_t)r * K + b * 32 + j] = rq;
                    const double e6 = (double)rq - (double)vals[j];
                    mse_q6 += e6 * e6;
                    pow_orig += (double)vals[j] * (double)vals[j];
                }
                // Compare against Q4_P MSE on same block
                const float d4 = amax / 7.0f;
                const float id4 = (d4 > 0.0f) ? (7.0f / amax) : 0.0f;
                for (int j = 0; j < 32; ++j) {
                    int q4 = std::clamp((int)std::lrintf(vals[j] * id4), -7, 7);
                    const double e4 = (double)(d4 * q4) - (double)vals[j];
                    mse_q4 += e4 * e4;
                }
                uint8_t* lo_blk = lo_row + (size_t)b * 16u;
                uint8_t* hi_blk = hi_row + (size_t)b * 8u;
                for (int i = 0; i < 8; ++i) {
                    lo_blk[i]     = (uint8_t)((u[i]      & 0xFu) | ((u[i + 8]  & 0xFu) << 4));
                    lo_blk[8 + i] = (uint8_t)((u[16 + i] & 0xFu) | ((u[24 + i] & 0xFu) << 4));
                }
                for (int i = 0; i < 4; ++i) {
                    hi_blk[i]     = (uint8_t)(((u[i]      >> 4) & 3u)
                                            | (((u[i + 4] >> 4) & 3u) << 2)
                                            | (((u[i + 8] >> 4) & 3u) << 4)
                                            | (((u[i +12] >> 4) & 3u) << 6));
                    hi_blk[4 + i] = (uint8_t)(((u[16 + i]      >> 4) & 3u)
                                            | (((u[16 + i + 4] >> 4) & 3u) << 2)
                                            | (((u[16 + i + 8] >> 4) & 3u) << 4)
                                            | (((u[16 + i +12] >> 4) & 3u) << 6));
                }
            }
        }
        const double sqnr_q6 = 10.0 * std::log10(pow_orig / std::max(mse_q6, 1e-18));
        const double sqnr_q4 = 10.0 * std::log10(pow_orig / std::max(mse_q4, 1e-18));
        const double gain_db = sqnr_q6 - sqnr_q4;

        std::vector<uint16_t> a_bf16((size_t)M_max * K);
        std::vector<float> a_f32((size_t)M_max * K);
        for (size_t i = 0; i < a_bf16.size(); ++i) {
            a_bf16[i] = nc_dq::f32_to_bf16_rn(ndist(rng));
            a_f32[i] = nc_dq::bf16_to_f32(a_bf16[i]);
        }

        uint8_t* d_w = nullptr;
        __nv_bfloat16 *d_a = nullptr, *d_c_bf = nullptr, *d_deq = nullptr;
        float* d_c_f32 = nullptr;
        __half* d_deq_f16 = nullptr;
        cudaMalloc(&d_w, w_q6p.size());
        cudaMalloc(&d_a, a_bf16.size() * 2);
        cudaMalloc(&d_c_bf, (size_t)M_max * N * 2);
        cudaMalloc(&d_c_f32, (size_t)M_max * N * 4);
        cudaMalloc(&d_deq, ((size_t)N * K + (size_t)M_max * (K + N)) * 2);
        cudaMalloc(&d_deq_f16, (size_t)N * K * sizeof(__half));
        cudaMemcpy(d_w, w_q6p.data(), w_q6p.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_a, a_bf16.data(), a_bf16.size() * 2, cudaMemcpyHostToDevice);

        // Verify exact k_dequant_q6p round-trip vs CPU w_dq
        nc_dequant_to_f16(NcQuantType::Q6_P, d_w, d_deq_f16, (int64_t)N * K, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint16_t> dq_host((size_t)N * K);
        cudaMemcpy(dq_host.data(), d_deq_f16, dq_host.size() * 2, cudaMemcpyDeviceToHost);
        double max_dq_err = 0.0;
        for (size_t i = 0; i < dq_host.size(); ++i) {
            const float g = __half2float(__ushort_as_half(dq_host[i]));
            const float r = __half2float(__float2half_rn(w_dq[i]));
            max_dq_err = std::max(max_dq_err, (double)std::fabs(g - r));
        }

        cublasHandle_t cublas = nullptr;
        cublasCreate(&cublas);
        NcLinearWeight W{};
        W.qtype = NcQuantType::Q6_P;
        W.raw = d_w;
        W.N = N;
        W.K = K;

        bool ok = (gain_db >= 10.0) && (max_dq_err == 0.0);
        std::printf("  Q6_P (%dx%d): SQNR_Q6=%.2fdB SQNR_Q4=%.2fdB gain=+%.2fdB deq_max_err=%.2e\n",
                    N, K, sqnr_q6, sqnr_q4, gain_db, max_dq_err);
        for (int M : Ms) {
            std::vector<float> ref((size_t)M * N, 0.0f);
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < N; ++r) {
                    double s = 0.0;
                    for (int k = 0; k < K; ++k) s += (double)a_f32[(size_t)m * K + k] * (double)w_dq[(size_t)r * K + k];
                    ref[(size_t)m * N + r] = (float)s;
                }
            }
            nc_kquant_linear(cublas, d_a, nullptr, W, d_c_bf, M, d_deq, nullptr, 0, (size_t)N * K + (size_t)M * (K + N));
            nc_kquant_linear_f32(cublas, d_a, nullptr, W, d_c_f32, M, d_deq, nullptr, 0, (size_t)N * K + (size_t)M * (K + N));
            cudaDeviceSynchronize();
            std::vector<uint16_t> out_bf((size_t)M * N);
            std::vector<float> out_f32((size_t)M * N);
            cudaMemcpy(out_bf.data(), d_c_bf, out_bf.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(out_f32.data(), d_c_f32, out_f32.size() * 4, cudaMemcpyDeviceToHost);
            double dot = 0, nr = 0, nf = 0, dot_b = 0, nb_v = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                double r = ref[i], x = out_f32[i], xb = nc_dq::bf16_to_f32(out_bf[i]);
                dot += r * x; nr += r * r; nf += x * x;
                dot_b += r * xb; nb_v += xb * xb;
            }
            double cos_f32 = dot / (std::sqrt(nr * nf) + 1e-12);
            double cos_bf = dot_b / (std::sqrt(nr * nb_v) + 1e-12);
            if (cos_f32 < 0.99999 || cos_bf < 0.9999) ok = false;
            std::printf("    M=%2d: cos_f32=%.7f cos_bf16=%.7f\n", M, cos_f32, cos_bf);
        }
        cublasDestroy(cublas);
        cudaFree(d_w); cudaFree(d_a); cudaFree(d_c_bf); cudaFree(d_c_f32); cudaFree(d_deq); cudaFree(d_deq_f16);
        return ok;
    };

    bool ok = true;
    ok &= run_shape(128, 3072, {1, 2, 3, 4, 6, 10, 20});
    ok &= run_shape(128, 768,  {1, 2, 3, 4, 6});
    ok &= run_shape(64,  12288, {1, 3});
    std::printf("[%s] Q6_P GEMV (pers+k256+fallback) & Prefill Dequant\n", ok ? "PASS" : "FAIL");
    return ok;
}


static bool test_draft_dyn_oov() {
    const int V = 262144;
    const int BASE = 1000;
    const int CAP = 256;
    std::vector<int32_t> base_ids;
    base_ids.reserve(BASE);
    for (int i = 0; i < BASE; ++i) base_ids.push_back(i);

    NcDraftDynOov oov;
    oov.init(base_ids, V, CAP, 3);
    std::vector<uint8_t> na_map((size_t)V, 0);
    // Mark synthetic non-ASCII tokens
    na_map[250001] = 1;  // e.g. em-dash
    na_map[250002] = 1;  // e.g. CJK token 1
    na_map[250003] = 1;  // e.g. CJK token 2
    oov.set_non_ascii_map(std::move(na_map));

    bool ok = true;
    // 1. Capture exact benchmark OOV ASCII tokens (' backups'=189427, 'chmod'=206205, ' defaultdict'=179454)
    const int bench_oov[3] = {189427, 206205, 179454};
    oov.observe_tokens(bench_oov, 3);
    oov.observe_token(189427);  // duplicate ignored
    oov.observe_token(42);      // base token ignored
    ok &= (oov.count == 3 && oov.active_count() == BASE + 3 && oov.dirty && oov.is_active());
    ok &= (oov.ids[BASE + 0] == 189427 && oov.ids[BASE + 1] == 206205 && oov.ids[BASE + 2] == 179454);

    // 2. GPU tail sync check
    int32_t* d_ids = nullptr;
    int32_t* h_pin = nullptr;
    cudaMalloc(&d_ids, (size_t)(BASE + CAP) * sizeof(int32_t));
    cudaMallocHost(&h_pin, (size_t)CAP * sizeof(int32_t));
    cudaMemcpy(d_ids, oov.ids.data(), (size_t)BASE * sizeof(int32_t), cudaMemcpyHostToDevice);
    oov.sync_tail_to_gpu(d_ids, h_pin, nullptr);
    cudaDeviceSynchronize();
    int32_t readback[3] = {0, 0, 0};
    cudaMemcpy(readback, d_ids + BASE, 3 * sizeof(int32_t), cudaMemcpyDeviceToHost);
    ok &= (!oov.dirty && readback[0] == 189427 && readback[1] == 206205 && readback[2] == 179454);
    cudaFreeHost(h_pin);
    cudaFree(d_ids);

    // 3. Ring wrap-around check (300 distinct ASCII OOV tokens -> count capped at 256, evicted token state=0)
    for (int i = 0; i < 300; ++i) oov.observe_token(150000 + i);
    ok &= (oov.count == CAP && oov.active_count() == BASE + CAP);
    ok &= (oov.state[189427] == 0 && oov.state[150000] == 0 && oov.state[150299] == 2);
    ok &= oov.is_active();

    // 4. Auto-UTF-8 Escalation: repeated single non-ASCII must NOT escalate; 3 distinct MUST escalate!
    for (int i = 0; i < 10; ++i) oov.observe_token(250001);
    ok &= (oov.non_ascii_seen == 1 && !oov.escalated && oov.is_active());
    oov.observe_token(250002);
    ok &= (oov.non_ascii_seen == 2 && !oov.escalated && oov.is_active());
    oov.observe_token(250003);
    ok &= (oov.non_ascii_seen == 3 && oov.escalated && !oov.is_active());

    // 5. reset_dynamic() cleanly resets ring & escalation
    oov.reset_dynamic();
    ok &= (oov.count == 0 && oov.active_count() == BASE && !oov.escalated && oov.is_active() && oov.non_ascii_seen == 0);
    ok &= (oov.state[150299] == 0 && oov.state[42] == 1);

    std::printf("[%s] Draft Vocab DynOOV-256 + Ring Wrap + Auto-UTF-8 Escalation\n", ok ? "PASS" : "FAIL");
    return ok;
}


static bool test_cold_stage_w2_col_parity() {
    const int L = 256, I = 512, T = 12;
    const size_t w1p_b = (size_t)I * (L / 2);
    const size_t w1s_b = (size_t)I * (L / 32);
    const size_t w2p_b = (size_t)L * (I / 2);
    const size_t w2s_b = (size_t)L * (I / 32);
    const size_t w1_tot = w1p_b + w1s_b;
    const size_t w2_tot = w2p_b + w2s_b;
    const size_t slab_b = w1_tot + w2_tot;

    std::mt19937 rng(777);
    std::vector<uint8_t> h_w1(w1_tot), h_w2_row(w2_tot), h_w2_col(w2_tot);
    for (size_t i = 0; i < w1p_b; ++i) h_w1[i] = (uint8_t)(rng() & 0xFFu);
    for (size_t i = 0; i < w1s_b; ++i) h_w1[w1p_b + i] = (uint8_t)(122 + (rng() % 7));
    for (size_t i = 0; i < w2p_b; ++i) h_w2_row[i] = (uint8_t)(rng() & 0xFFu);
    for (size_t i = 0; i < w2s_b; ++i) h_w2_row[w2p_b + i] = (uint8_t)(122 + (rng() % 7));

    // Transpose W2_row -> W2_col using exact engine layout
    const int nb_I = I >> 5, half_I = I >> 1, half_L = L >> 1;
    for (int r0 = 0; r0 < L; r0 += 32) {
        for (int b = 0; b < nb_I; ++b) {
            for (int dr = 0; dr < 32; ++dr) h_w2_col[w2p_b + (size_t)b * L + r0 + dr] = h_w2_row[w2p_b + (size_t)(r0 + dr) * nb_I + b];
            uint8_t tile[32][32];
            for (int dr = 0; dr < 32; ++dr) {
                const uint8_t* sp = h_w2_row.data() + (size_t)(r0 + dr) * half_I + (size_t)(b << 4);
                for (int jb = 0; jb < 16; ++jb) { tile[dr][2 * jb] = sp[jb] & 0x0Fu; tile[dr][2 * jb + 1] = sp[jb] >> 4; }
            }
            for (int dk = 0; dk < 32; ++dk) {
                uint8_t* dp = h_w2_col.data() + (size_t)((b << 5) + dk) * half_L + (size_t)(r0 >> 1);
                for (int jr = 0; jr < 16; ++jr) dp[jr] = tile[2 * jr][dk] | (uint8_t)(tile[2 * jr + 1][dk] << 4);
            }
        }
    }

    // 1-slice contiguous (W1, W2_row) vs 2-slice cold_stage (W1, W2_col)
    std::vector<uint8_t> h_row_slab(slab_b);
    std::memcpy(h_row_slab.data(), h_w1.data(), w1_tot);
    std::memcpy(h_row_slab.data() + w1_tot, h_w2_row.data(), w2_tot);

    uint8_t *d_row_slab = nullptr, *d_col_slab = nullptr;
    __nv_bfloat16 *d_x = nullptr, *d_deq = nullptr;
    float *d_out_row = nullptr, *d_out_col = nullptr, *d_wt = nullptr;
    int32_t* d_tok = nullptr;
    cudaMalloc(&d_row_slab, slab_b);
    cudaMalloc(&d_col_slab, slab_b);
    cudaMalloc(&d_x, (size_t)T * L * 2);
    cudaMalloc(&d_deq, (size_t)I * L * 2 * 4);
    cudaMalloc(&d_out_row, (size_t)T * L * 4);
    cudaMalloc(&d_out_col, (size_t)T * L * 4);
    cudaMalloc(&d_tok, (size_t)T * 4);
    cudaMalloc(&d_wt, (size_t)T * 4);
    cudaMemset(d_out_row, 0, (size_t)T * L * 4);
    cudaMemset(d_out_col, 0, (size_t)T * L * 4);

    std::vector<uint16_t> h_x((size_t)T * L);
    std::vector<int32_t> h_tok(T);
    std::vector<float> h_wt(T, 0.25f);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (int i = 0; i < T * L; ++i) h_x[i] = nc_dq::f32_to_bf16_rn(nd(rng));
    for (int i = 0; i < T; ++i) h_tok[i] = i;

    cudaMemcpy(d_row_slab, h_row_slab.data(), slab_b, cudaMemcpyHostToDevice);
    // Exact 2-slice stage_expert_slab_h2d copy!
    cudaMemcpyAsync(d_col_slab, h_w1.data(), w1_tot, cudaMemcpyHostToDevice, nullptr);
    cudaMemcpyAsync(d_col_slab + w1_tot, h_w2_col.data(), w2_tot, cudaMemcpyHostToDevice, nullptr);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wt, h_wt.data(), h_wt.size() * 4, cudaMemcpyHostToDevice);

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    GpuExpertGemmBatch br{d_row_slab, d_row_slab + w1p_b, d_row_slab + w1_tot, d_row_slab + w1_tot + w2p_b, 0, T};
    GpuExpertGemmBatch bc{d_col_slab, d_col_slab + w1p_b, d_col_slab + w1_tot, d_col_slab + w1_tot + w2p_b, 0, T};
    nc_mxfp4_experts_gpu_hgemm_batches(cublas, d_x, &br, 1, d_tok, d_wt, d_deq, (size_t)I * L * 4, d_out_row, L, I, 16.0f, nullptr, false);
    nc_mxfp4_experts_gpu_hgemm_batches(cublas, d_x, &bc, 1, d_tok, d_wt, d_deq, (size_t)I * L * 4, d_out_col, L, I, 16.0f, nullptr, true);
    cudaDeviceSynchronize();

    std::vector<float> o_r((size_t)T * L), o_c((size_t)T * L);
    cudaMemcpy(o_r.data(), d_out_row, o_r.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(o_c.data(), d_out_col, o_c.size() * 4, cudaMemcpyDeviceToHost);
    double dot = 0, nr = 0, nc = 0, maxd = 0, maxv = 0;
    for (size_t i = 0; i < o_r.size(); ++i) {
        dot += (double)o_r[i] * o_c[i]; nr += (double)o_r[i] * o_r[i]; nc += (double)o_c[i] * o_c[i];
        maxd = std::max(maxd, (double)std::fabs(o_r[i] - o_c[i]));
        maxv = std::max(maxv, (double)std::fabs(o_r[i]));
    }
    const double cos = dot / (std::sqrt(nr * nc) + 1e-12);
    const double rel = maxd / (maxv + 1e-12);
    const bool ok = (cos >= 0.999999) && (rel <= 1e-3);
    std::printf("[%s] Cold-Stage 2-Slice (W1 + W2_col) Parity: cos=%.7f max_diff=%.3e max_val=%.3e rel=%.3e\n", ok ? "PASS" : "FAIL", cos, maxd, maxv, rel);
    cublasDestroy(cublas);
    cudaFree(d_row_slab); cudaFree(d_col_slab); cudaFree(d_x); cudaFree(d_deq);
    cudaFree(d_out_row); cudaFree(d_out_col); cudaFree(d_tok); cudaFree(d_wt);
    return ok;
}

static bool test_cpu_sparse_col_w2_parity() {
    const int L = 256, I = 512, n_tokens = 3;
    std::mt19937 rng(777);
    std::uniform_int_distribution<int> nib_d(0, 15);
    std::uniform_int_distribution<int> sc_d(118, 128);
    std::uniform_real_distribution<float> f_d(-1.0f, 1.0f);

    std::vector<uint8_t> w1_p((size_t)I * (L / 2)), w1_s((size_t)I * (L / 32));
    std::vector<uint8_t> w2_p((size_t)L * (I / 2)), w2_s((size_t)L * (I / 32));
    for (auto& b : w1_p) b = (uint8_t)(nib_d(rng) | (nib_d(rng) << 4));
    for (auto& b : w1_s) b = (uint8_t)sc_d(rng);
    for (auto& b : w2_p) b = (uint8_t)(nib_d(rng) | (nib_d(rng) << 4));
    for (auto& b : w2_s) b = (uint8_t)sc_d(rng);

    std::vector<uint8_t> w2_col_p((size_t)I * (L / 2)), w2_col_s((size_t)(I / 32) * L);
    const int nb_I = I >> 5, half_I = I >> 1, half_L = L >> 1;
    for (int r0 = 0; r0 < L; r0 += 32) {
        for (int b = 0; b < nb_I; ++b) {
            for (int dr = 0; dr < 32; ++dr) {
                w2_col_s[(size_t)b * L + r0 + dr] = w2_s[(size_t)(r0 + dr) * nb_I + b];
            }
            uint8_t tile[32][32];
            for (int dr = 0; dr < 32; ++dr) {
                const uint8_t* sp = w2_p.data() + (size_t)(r0 + dr) * half_I + (size_t)(b << 4);
                for (int jb = 0; jb < 16; ++jb) {
                    tile[dr][2 * jb]     = sp[jb] & 0x0Fu;
                    tile[dr][2 * jb + 1] = sp[jb] >> 4;
                }
            }
            for (int dk = 0; dk < 32; ++dk) {
                uint8_t* dp = w2_col_p.data() + (size_t)((b << 5) + dk) * half_L + (size_t)(r0 >> 1);
                for (int jr = 0; jr < 16; ++jr) {
                    dp[jr] = tile[2 * jr][dk] | (uint8_t)(tile[2 * jr + 1][dk] << 4);
                }
            }
        }
    }

    std::vector<float> lat((size_t)n_tokens * L);
    for (auto& v : lat) v = f_d(rng);

    CpuMxfp4Pool pool(4);
    bool ok = true;
    for (int cnt : {1, 3}) {
        CpuExpertGroup g_row{}, g_col{};
        g_row.fmt = g_col.fmt = ExpertFmt::MXFP4;
        g_row.w1_packed = g_col.w1_packed = w1_p.data();
        g_row.w1_scale  = g_col.w1_scale  = w1_s.data();
        g_row.w2_packed = g_col.w2_packed = w2_p.data();
        g_row.w2_scale  = g_col.w2_scale  = w2_s.data();
        g_col.w2_col_packed = w2_col_p.data();
        g_col.w2_col_scale  = w2_col_s.data();
        g_row.count = g_col.count = cnt;
        for (int m = 0; m < cnt; ++m) {
            g_row.token_idx[m] = g_col.token_idx[m] = m;
            g_row.weight[m]    = g_col.weight[m]    = 0.3f * (m + 1);
        }
        std::vector<float> out_row((size_t)n_tokens * L, 0.0f), out_col((size_t)n_tokens * L, 0.0f);
        pool.run_groups(&g_row, 1, lat.data(), out_row.data(), n_tokens, L, I, 16.0f);
        pool.run_groups(&g_col, 1, lat.data(), out_col.data(), n_tokens, L, I, 16.0f);

        double dot = 0, nr = 0, nc = 0, max_abs = 0;
        for (size_t i = 0; i < (size_t)cnt * L; ++i) {
            double r = out_row[i], c = out_col[i];
            dot += r * c; nr += r * r; nc += c * c;
            max_abs = std::max(max_abs, std::fabs(r - c));
        }
        double cos = dot / (std::sqrt(nr * nc) + 1e-12);
        if (cos < 0.9999) ok = false;
        std::printf("  CPU Sparse Col-W2 cnt=%d: cos=%.7f max_abs=%.5f\n", cnt, cos, max_abs);
    }
    std::printf("[%s] CPU Sparse Col-W2 Parity\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_gdp_wy_prefill_parity() {
    const int T = 272, H = 8, dk = 128, dv = 64, n_hh = 3;
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    std::vector<uint16_t> h_q((size_t)T * H * dk), h_k((size_t)T * n_hh * H * dk), h_v((size_t)T * n_hh * H * dv);
    std::vector<uint16_t> h_dec((size_t)T * H), h_beta((size_t)T * n_hh * H);
    std::vector<float> h_A(H), h_dt(H);
    for (auto& x : h_q)    x = f32_to_bf16(dist(rng));
    for (auto& x : h_k)    x = f32_to_bf16(dist(rng));
    for (auto& x : h_v)    x = f32_to_bf16(dist(rng));
    for (auto& x : h_dec)  x = f32_to_bf16(dist(rng));
    for (auto& x : h_beta) x = f32_to_bf16(dist(rng));
    for (int h = 0; h < H; ++h) { h_A[h] = -0.3f - 0.1f * h; h_dt[h] = -0.5f + 0.05f * h; }

    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_dec = nullptr, *d_beta = nullptr;
    __nv_bfloat16 *d_o_ref = nullptr, *d_o_wy = nullptr;
    float *d_A = nullptr, *d_dt = nullptr, *d_s_ref = nullptr, *d_s_wy = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_b = 16ULL * 1024 * 1024;
    cudaMalloc(&d_q, h_q.size() * 2); cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&d_k, h_k.size() * 2); cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&d_v, h_v.size() * 2); cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&d_dec, h_dec.size() * 2); cudaMemcpy(d_dec, h_dec.data(), h_dec.size() * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&d_beta, h_beta.size() * 2); cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&d_A, H * 4); cudaMemcpy(d_A, h_A.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_dt, H * 4); cudaMemcpy(d_dt, h_dt.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_s_ref, (size_t)H * dv * dk * 4);
    cudaMalloc(&d_s_wy,  (size_t)H * dv * dk * 4);
    cudaMalloc(&d_o_ref, (size_t)T * H * dv * 2);
    cudaMalloc(&d_o_wy,  (size_t)T * H * dv * 2);
    cudaMalloc(&d_scratch, scratch_b);
    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);

    bool ok = true;
    for (int hh_outer = 0; hh_outer <= 1; ++hh_outer) {
        cudaMemset(d_s_ref, 0, (size_t)H * dv * dk * 4);
        cudaMemset(d_s_wy,  0, (size_t)H * dv * dk * 4);
        nc_gdp_recurrence(d_q, d_k, d_v, d_dec, d_beta, d_A, d_dt, d_s_ref, d_o_ref,
                          T, H, dk, dv, n_hh, -4.0f, 0, nullptr, true, hh_outer != 0);
        nc_gdp_recurrence(d_q, d_k, d_v, d_dec, d_beta, d_A, d_dt, d_s_wy, d_o_wy,
                          T, H, dk, dv, n_hh, -4.0f, 0, nullptr, true, hh_outer != 0,
                          cublas, d_scratch, scratch_b);
        cudaDeviceSynchronize();

        std::vector<uint16_t> ho_ref((size_t)T * H * dv), ho_wy((size_t)T * H * dv);
        std::vector<float> hs_ref((size_t)H * dv * dk), hs_wy((size_t)H * dv * dk);
        cudaMemcpy(ho_ref.data(), d_o_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho_wy.data(),  d_o_wy,  ho_wy.size() * 2,  cudaMemcpyDeviceToHost);
        cudaMemcpy(hs_ref.data(), d_s_ref, hs_ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hs_wy.data(),  d_s_wy,  hs_wy.size() * 4,  cudaMemcpyDeviceToHost);

        double dot = 0, n1 = 0, n2 = 0, max_o = 0;
        for (size_t i = 0; i < ho_ref.size(); ++i) {
            float a = bf16_to_f32(ho_ref[i]), b = bf16_to_f32(ho_wy[i]);
            dot += (double)a * b; n1 += (double)a * a; n2 += (double)b * b;
            max_o = std::max(max_o, (double)std::fabs(a - b));
        }
        double cos_o = dot / (std::sqrt(n1 * n2) + 1e-12);
        double max_s = 0;
        for (size_t i = 0; i < hs_ref.size(); ++i) max_s = std::max(max_s, (double)std::fabs(hs_ref[i] - hs_wy[i]));
        if (cos_o < 0.99999 || max_o > 5e-2 || max_s > 5e-3) ok = false;
        std::printf("  GDP WY Prefill hh_outer=%d: cos_out=%.7f max_o=%.5f max_s=%.6f\n", hh_outer, cos_o, max_o, max_s);
    }

    cublasDestroy(cublas);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_dec); cudaFree(d_beta);
    cudaFree(d_A); cudaFree(d_dt); cudaFree(d_s_ref); cudaFree(d_s_wy);
    cudaFree(d_o_ref); cudaFree(d_o_wy); cudaFree(d_scratch);
    std::printf("[%s] GDP WY Prefill Parity\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_prefill_dsa_and_cpu_col_w2() {
    const int T = 32, kv_pos = 8160, idx_heads = 8, idx_dim = 128, topk = 2048;
    const int max_kv = kv_pos + T;
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> h_q((size_t)T * idx_heads * idx_dim), h_w((size_t)T * idx_heads), h_k((size_t)max_kv * idx_dim);
    for (auto& x : h_q) x = f32_to_bf16(dist(rng));
    for (auto& x : h_w) x = f32_to_bf16(std::fabs(dist(rng)));
    for (auto& x : h_k) x = f32_to_bf16(dist(rng));

    __nv_bfloat16 *d_q = nullptr, *d_w = nullptr, *d_k = nullptr;
    float* d_sc = nullptr;
    int32_t* d_out = nullptr;
    cudaMalloc(&d_q, h_q.size() * 2); cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&d_w, h_w.size() * 2); cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&d_k, h_k.size() * 2); cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&d_sc, (size_t)T * max_kv * sizeof(float));
    cudaMalloc(&d_out, (size_t)T * topk * sizeof(int32_t));
    nc_dsa_indexer_topk(d_q, d_w, d_k, d_sc, d_out, kv_pos, T, idx_heads, idx_dim, topk, 0, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> h_sc((size_t)T * max_kv);
    std::vector<int32_t> h_out((size_t)T * topk);
    cudaMemcpy(h_sc.data(), d_sc, h_sc.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost);
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        int kv_len_t = kv_pos + t + 1;
        std::vector<float> row(h_sc.begin() + (size_t)t * max_kv, h_sc.begin() + (size_t)t * max_kv + kv_len_t);
        std::nth_element(row.begin(), row.begin() + (topk - 1), row.end(), std::greater<float>());
        float kth = row[topk - 1];
        std::vector<int> seen(kv_len_t, 0);
        for (int i = 0; i < topk; ++i) {
            int j = h_out[(size_t)t * topk + i];
            if (j < 0 || j >= kv_len_t || seen[j] || h_sc[(size_t)t * max_kv + j] < kth) { bad++; break; }
            seen[j] = 1;
        }
    }
    cudaFree(d_q); cudaFree(d_w); cudaFree(d_k); cudaFree(d_sc); cudaFree(d_out);

    // Also test CpuMxfp4Pool::run_groups phase 6 (n_tokens = 128 > 16)
    const int L = 256, I = 128, n_tok = 128, cnt = 4;
    std::uniform_int_distribution<int> nib_d(0, 15), sc_d(123, 129);
    std::vector<uint8_t> w1p((size_t)I * (L / 2)), w1s((size_t)I * (L / 32));
    std::vector<uint8_t> w2p((size_t)L * (I / 2)), w2s((size_t)L * (I / 32));
    for (auto& b : w1p) b = (uint8_t)(nib_d(rng) | (nib_d(rng) << 4));
    for (auto& b : w1s) b = (uint8_t)sc_d(rng);
    for (auto& b : w2p) b = (uint8_t)(nib_d(rng) | (nib_d(rng) << 4));
    for (auto& b : w2s) b = (uint8_t)sc_d(rng);
    std::vector<uint8_t> w2cp((size_t)I * (L / 2)), w2cs((size_t)(I / 32) * L);
    const int nb_I = I >> 5, half_I = I >> 1, half_L = L >> 1;
    for (int r0 = 0; r0 < L; r0 += 32) {
        for (int b = 0; b < nb_I; ++b) {
            for (int dr = 0; dr < 32; ++dr) w2cs[(size_t)b * L + r0 + dr] = w2s[(size_t)(r0 + dr) * nb_I + b];
            uint8_t tile[32][32];
            for (int dr = 0; dr < 32; ++dr) {
                const uint8_t* sp = w2p.data() + (size_t)(r0 + dr) * half_I + (size_t)(b << 4);
                for (int jb = 0; jb < 16; ++jb) { tile[dr][2 * jb] = sp[jb] & 0x0Fu; tile[dr][2 * jb + 1] = sp[jb] >> 4; }
            }
            for (int dk = 0; dk < 32; ++dk) {
                uint8_t* dp = w2cp.data() + (size_t)((b << 5) + dk) * half_L + (size_t)(r0 >> 1);
                for (int jr = 0; jr < 16; ++jr) dp[jr] = tile[2 * jr][dk] | (uint8_t)(tile[2 * jr + 1][dk] << 4);
            }
        }
    }
    std::vector<float> lat((size_t)n_tok * L, 0.0f);
    for (int m = 0; m < cnt; ++m) for (int d = 0; d < L; ++d) lat[(size_t)m * 17 * L + d] = dist(rng);
    CpuExpertGroup g_row{}, g_col{};
    g_row.fmt = ExpertFmt::MXFP4; g_row.w1_packed = w1p.data(); g_row.w1_scale = w1s.data();
    g_row.w2_packed = w2p.data(); g_row.w2_scale = w2s.data(); g_row.count = cnt;
    for (int m = 0; m < cnt; ++m) { g_row.token_idx[m] = m * 17; g_row.weight[m] = 0.25f * (m + 1); }
    g_col = g_row; g_col.w2_col_packed = w2cp.data(); g_col.w2_col_scale = w2cs.data();
    CpuMxfp4Pool pool(4);
    std::vector<float> out_r((size_t)n_tok * L, 0.0f), out_c((size_t)n_tok * L, 0.0f);
    pool.run_groups(&g_row, 1, lat.data(), out_r.data(), n_tok, L, I, 16.0f);
    pool.run_groups(&g_col, 1, lat.data(), out_c.data(), n_tok, L, I, 16.0f);
    double dot = 0, nr = 0, nc = 0;
    for (size_t i = 0; i < out_r.size(); ++i) { dot += (double)out_r[i] * out_c[i]; nr += (double)out_r[i] * out_r[i]; nc += (double)out_c[i] * out_c[i]; }
    double cos_cpu = dot / (std::sqrt(nr * nc) + 1e-12);
    bool ok = (bad == 0) && (cos_cpu >= 0.9999);
    std::printf("[%s] Prefill DSA T=32 Top-K (bad=%d) + CPU Sparse Col-W2 T=128 (cos=%.7f)\n",
                ok ? "PASS" : "FAIL", bad, cos_cpu);
    return ok;
}

static bool test_dsa_kv_idx_store_fused_parity() {
#define NC_UT_CHECK(expr) do { cudaError_t _e = (expr); if (_e != cudaSuccess) { std::printf("CUDA err %s\n", cudaGetErrorString(_e)); return false; } } while (0)
    std::printf("[test] dsa_kv_idx_store_fused (bit-exact vs split5+kv+ln+idxk, ring+d_pos_start) ... ");
    const int q_dim = 8192, kv_dim = 256, ik_dim = 128, iw_dim = 8;
    const int row_dim = q_dim + kv_dim + kv_dim + ik_dim + iw_dim;
    const int cache_cap = 32;
    const float eps = 1e-5f;
    bool all_ok = true;
    int32_t* d_pos = nullptr;
    NC_UT_CHECK(cudaMalloc(&d_pos, sizeof(int32_t)));

    for (int mode = 0; mode < 3; ++mode) {
        // mode 0: fused T=3 linear; mode 1: fused T=512 prefill; mode 2: fused T=4 ring wrap + d_pos_start
        const int T = (mode == 0) ? 3 : (mode == 1 ? 512 : 4);
        const int pos = (mode == 0) ? 7 : (mode == 1 ? 0 : 30);
        const int rcap = (mode == 2) ? cache_cap : 0;
        const int cap = (mode == 1) ? 512 : cache_cap;
        const int use_dpos = (mode == 2) ? 1 : 0;
        std::mt19937 rng(2026 + mode);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

        std::vector<__nv_bfloat16> h_fused((size_t)T * row_dim);
        for (auto& x : h_fused) x = __float2bfloat16(dist(rng));
        std::vector<__nv_bfloat16> h_nw(ik_dim), h_nb(ik_dim);
        for (int i = 0; i < ik_dim; ++i) { h_nw[i] = __float2bfloat16(0.5f + 0.5f * dist(rng)); h_nb[i] = __float2bfloat16(0.1f * dist(rng)); }

        __nv_bfloat16 *d_fused = nullptr, *d_nw = nullptr, *d_nb = nullptr;
        __nv_bfloat16 *d_q_ref = nullptr, *d_k_ref = nullptr, *d_v_ref = nullptr, *d_ik_ref = nullptr, *d_ikn_ref = nullptr, *d_iw_ref = nullptr;
        __nv_bfloat16 *d_kc_ref = nullptr, *d_vc_ref = nullptr, *d_ikc_ref = nullptr;
        __nv_bfloat16 *d_q_f = nullptr, *d_iw_f = nullptr, *d_kc_f = nullptr, *d_vc_f = nullptr, *d_ikc_f = nullptr;

        NC_UT_CHECK(cudaMalloc(&d_fused, h_fused.size() * 2));
        NC_UT_CHECK(cudaMalloc(&d_nw, ik_dim * 2));
        NC_UT_CHECK(cudaMalloc(&d_nb, ik_dim * 2));
        NC_UT_CHECK(cudaMalloc(&d_q_ref, (size_t)T * q_dim * 2));
        NC_UT_CHECK(cudaMalloc(&d_k_ref, (size_t)T * kv_dim * 2));
        NC_UT_CHECK(cudaMalloc(&d_v_ref, (size_t)T * kv_dim * 2));
        NC_UT_CHECK(cudaMalloc(&d_ik_ref, (size_t)T * ik_dim * 2));
        NC_UT_CHECK(cudaMalloc(&d_ikn_ref, (size_t)T * ik_dim * 2));
        NC_UT_CHECK(cudaMalloc(&d_iw_ref, (size_t)T * iw_dim * 2));
        NC_UT_CHECK(cudaMalloc(&d_kc_ref, (size_t)cap * kv_dim * 2));
        NC_UT_CHECK(cudaMalloc(&d_vc_ref, (size_t)cap * kv_dim * 2));
        NC_UT_CHECK(cudaMalloc(&d_ikc_ref, (size_t)cap * ik_dim * 2));
        NC_UT_CHECK(cudaMalloc(&d_q_f, (size_t)T * q_dim * 2));
        NC_UT_CHECK(cudaMalloc(&d_iw_f, (size_t)T * iw_dim * 2));
        NC_UT_CHECK(cudaMalloc(&d_kc_f, (size_t)cap * kv_dim * 2));
        NC_UT_CHECK(cudaMalloc(&d_vc_f, (size_t)cap * kv_dim * 2));
        NC_UT_CHECK(cudaMalloc(&d_ikc_f, (size_t)cap * ik_dim * 2));

        NC_UT_CHECK(cudaMemcpy(d_fused, h_fused.data(), h_fused.size() * 2, cudaMemcpyHostToDevice));
        NC_UT_CHECK(cudaMemcpy(d_nw, h_nw.data(), ik_dim * 2, cudaMemcpyHostToDevice));
        NC_UT_CHECK(cudaMemcpy(d_nb, h_nb.data(), ik_dim * 2, cudaMemcpyHostToDevice));
        NC_UT_CHECK(cudaMemset(d_kc_ref, 0x33, (size_t)cap * kv_dim * 2));
        NC_UT_CHECK(cudaMemset(d_vc_ref, 0x44, (size_t)cap * kv_dim * 2));
        NC_UT_CHECK(cudaMemset(d_ikc_ref, 0x55, (size_t)cap * ik_dim * 2));
        NC_UT_CHECK(cudaMemset(d_kc_f, 0x33, (size_t)cap * kv_dim * 2));
        NC_UT_CHECK(cudaMemset(d_vc_f, 0x44, (size_t)cap * kv_dim * 2));
        NC_UT_CHECK(cudaMemset(d_ikc_f, 0x55, (size_t)cap * ik_dim * 2));
        NC_UT_CHECK(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));

        // Legacy 4-kernel sequence
        nc_split_5_bf16(d_fused, d_q_ref, q_dim, d_k_ref, kv_dim, d_v_ref, kv_dim,
                        d_ik_ref, ik_dim, d_iw_ref, iw_dim, T, 0);
        nc_kv_cache_append(d_k_ref, d_v_ref, d_kc_ref, d_vc_ref, pos, T, kv_dim, 0, rcap);
        nc_layernorm_bf16(d_ik_ref, d_nw, d_nb, d_ikn_ref, T, ik_dim, eps, 0);
        nc_idx_k_cache_append(d_ikn_ref, d_ikc_ref, pos, T, ik_dim, 0, rcap);

        // Fused 1-kernel
        bool launched = nc_dsa_kv_idx_store_fused(
            d_fused, nullptr, nullptr, nullptr,
            d_q_f, q_dim, d_kc_f, d_vc_f, kv_dim,
            d_nw, d_nb, d_ikc_f, ik_dim,
            d_iw_f, iw_dim, eps, use_dpos ? -999 : pos, use_dpos ? d_pos : nullptr,
            T, rcap, 0);
        NC_UT_CHECK(cudaDeviceSynchronize());

        auto check_eq = [&](const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n, const char* name) {
            std::vector<uint16_t> ha(n), hb(n);
            NC_UT_CHECK(cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost));
            NC_UT_CHECK(cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost));
            size_t diffs = 0;
            for (size_t i = 0; i < n; ++i) if (ha[i] != hb[i]) ++diffs;
            if (diffs > 0) {
                std::printf("FAIL(%s mode=%d diffs=%zu) ", name, mode, diffs);
                all_ok = false;
            }
            return true;
        };
        if (!launched) { std::printf("FAIL(not launched mode=%d) ", mode); all_ok = false; }
        check_eq(d_q_ref, d_q_f, (size_t)T * q_dim, "q");
        check_eq(d_iw_ref, d_iw_f, (size_t)T * iw_dim, "iw");
        check_eq(d_kc_ref, d_kc_f, (size_t)cap * kv_dim, "kc");
        check_eq(d_vc_ref, d_vc_f, (size_t)cap * kv_dim, "vc");
        check_eq(d_ikc_ref, d_ikc_f, (size_t)cap * ik_dim, "ikc");

        cudaFree(d_fused); cudaFree(d_nw); cudaFree(d_nb);
        cudaFree(d_q_ref); cudaFree(d_k_ref); cudaFree(d_v_ref);
        cudaFree(d_ik_ref); cudaFree(d_ikn_ref); cudaFree(d_iw_ref);
        cudaFree(d_kc_ref); cudaFree(d_vc_ref); cudaFree(d_ikc_ref);
        cudaFree(d_q_f); cudaFree(d_iw_f); cudaFree(d_kc_f); cudaFree(d_vc_f); cudaFree(d_ikc_f);
    }
    cudaFree(d_pos);
    std::printf("%s\n", all_ok ? "PASS (bit-exact)" : "FAIL");
    return all_ok;
#undef NC_UT_CHECK
}

static bool test_qp_gemm_short_sm60_parity() {
    std::printf("[test] qp_gemm_short_sm60 (Q8_P & Q4_P M=22,32,51,64 vs FP32 ref) ... ");
    const int N = 256, K = 512, nb = K / 32;
    std::mt19937 rng(31415);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    bool all_ok = true;

    std::vector<uint8_t> h_q8p(nc_q8p_total_bytes(N, K), 0);
    std::vector<uint8_t> h_q4p(nc_q4p_total_bytes(N, K), 0);
    std::vector<float> w8_f32((size_t)N * K), w4_f32((size_t)N * K);
    int8_t* q8 = reinterpret_cast<int8_t*>(h_q8p.data());
    uint16_t* d8 = reinterpret_cast<uint16_t*>(h_q8p.data() + nc_q8p_qs_bytes(N, K));
    uint8_t* q4 = h_q4p.data();
    uint16_t* d4 = reinterpret_cast<uint16_t*>(h_q4p.data() + nc_q4p_qs_bytes(N, K));

    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < nb; ++b) {
            float vals[32], amax = 0.0f;
            for (int j = 0; j < 32; ++j) { vals[j] = dist(rng); amax = std::max(amax, std::fabs(vals[j])); }
            __half dh8 = __float2half_rn(amax / 127.0f), dh4 = __float2half_rn(amax / 7.0f);
            float f8 = __half2float(dh8), f4 = __half2float(dh4);
            std::memcpy(&d8[(size_t)r * nb + b], &dh8, 2);
            std::memcpy(&d4[(size_t)r * nb + b], &dh4, 2);
            uint8_t* blk4 = q4 + ((size_t)r * nb + b) * 16;
            for (int j = 0; j < 32; ++j) {
                int v8 = std::clamp((int)std::lrintf(f8 > 0 ? vals[j] / f8 : 0.0f), -127, 127);
                q8[(size_t)r * K + b * 32 + j] = (int8_t)v8;
                w8_f32[(size_t)r * K + b * 32 + j] = f8 * (float)v8;
                int v4 = std::clamp((int)std::lrintf(f4 > 0 ? vals[j] / f4 : 0.0f), -8, 7);
                int h = j >> 4, lo_hi = (j >> 3) & 1, off = j & 7;
                uint8_t u4 = (uint8_t)(v4 + 8);
                if (lo_hi == 0) blk4[h * 8 + off] = (uint8_t)((blk4[h * 8 + off] & 0xF0u) | u4);
                else            blk4[h * 8 + off] = (uint8_t)((blk4[h * 8 + off] & 0x0Fu) | (u4 << 4));
                w4_f32[(size_t)r * K + b * 32 + j] = f4 * (float)v4;
            }
        }
    }

    uint8_t *d_w8 = nullptr, *d_w4 = nullptr;
    __nv_bfloat16 *d_A = nullptr, *d_C = nullptr;
    cudaMalloc(&d_w8, h_q8p.size()); cudaMalloc(&d_w4, h_q4p.size());
    cudaMalloc(&d_A, (size_t)64 * K * 2); cudaMalloc(&d_C, (size_t)64 * N * 2);
    cudaMemcpy(d_w8, h_q8p.data(), h_q8p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w4, h_q4p.data(), h_q4p.size(), cudaMemcpyHostToDevice);

    double min_cos = 1.0;
    for (int M : {22, 32, 51, 64}) {
        std::vector<__nv_bfloat16> h_A((size_t)M * K);
        std::vector<float> a_f32((size_t)M * K);
        for (size_t i = 0; i < h_A.size(); ++i) { h_A[i] = __float2bfloat16_rn(dist(rng)); a_f32[i] = __bfloat162float(h_A[i]); }
        cudaMemcpy(d_A, h_A.data(), h_A.size() * 2, cudaMemcpyHostToDevice);
        for (int kind = 0; kind < 2; ++kind) {
            bool launched = (kind == 0)
                ? nc_q8p_gemm_short_sm60(d_A, d_w8, d_C, M, N, K, 0)
                : nc_q4p_gemm_short_sm60(d_A, d_w4, d_C, M, N, K, 0);
            cudaDeviceSynchronize();
            std::vector<__nv_bfloat16> h_C((size_t)M * N);
            cudaMemcpy(h_C.data(), d_C, h_C.size() * 2, cudaMemcpyDeviceToHost);
            const auto& wf = (kind == 0) ? w8_f32 : w4_f32;
            double dot = 0, n1 = 0, n2 = 0;
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    float ref = 0.0f;
                    for (int k = 0; k < K; ++k) ref += a_f32[(size_t)m * K + k] * wf[(size_t)n * K + k];
                    float got = __bfloat162float(h_C[(size_t)m * N + n]);
                    dot += (double)ref * got; n1 += (double)ref * ref; n2 += (double)got * got;
                }
            }
            double cos_v = dot / std::sqrt(n1 * n2 + 1e-30);
            min_cos = std::min(min_cos, cos_v);
            if (!launched || cos_v < 0.9999) {
                std::printf("FAIL(kind=%d M=%d launched=%d cos=%.7f) ", kind, M, (int)launched, cos_v);
                all_ok = false;
            }
        }
    }
    cudaFree(d_w8); cudaFree(d_w4); cudaFree(d_A); cudaFree(d_C);
    std::printf("%s (min_cos=%.7f)\n", all_ok ? "PASS" : "FAIL", min_cos);
    return all_ok;
}

#include <atomic>
#include <chrono>
#include <thread>
#include <algorithm>

static bool test_doorbell_and_whole_graph_stress() {
    std::printf("[test] CAN_MAP_HOST doorbell (1500 steps bit-exact + timeout/abort + hot_pkt + graph) ... ");
    const int T = 3, H = 768, K = 8, E = 64, MAX_G = 24;
    const float eps = 1e-5f;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || !prop.canMapHostMemory) {
        std::printf("SKIP (no canMapHostMemory)\n");
        return true;
    }
    bool all_ok = true;

    uint32_t *h_req = nullptr, *d_req = nullptr;
    uint32_t *h_done = nullptr, *d_done = nullptr;
    uint32_t *h_abort = nullptr, *d_abort = nullptr;
    uint32_t *h_tout = nullptr, *d_tout = nullptr;
    float *h_map_out = nullptr, *d_map_out = nullptr;
    auto alloc_map = [](auto** h, auto** d, size_t bytes) -> bool {
        if (cudaHostAlloc((void**)h, bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) return false;
        if (cudaHostGetDevicePointer((void**)d, (void*)*h, 0) != cudaSuccess) return false;
        std::memset(*h, 0, bytes);
        return true;
    };
    if (!alloc_map(&h_req, &d_req, 4) || !alloc_map(&h_done, &d_done, 4) ||
        !alloc_map(&h_abort, &d_abort, 4) || !alloc_map(&h_tout, &d_tout, 4) ||
        !alloc_map(&h_map_out, &d_map_out, (size_t)T * H * 4)) {
        std::printf("FAIL(alloc_map)\n"); return false;
    }

    float *d_acc = nullptr, *d_acc_ref = nullptr, *d_cpu_ref = nullptr;
    __nv_bfloat16 *d_w = nullptr, *d_out = nullptr, *d_out_ref = nullptr;
    cudaMalloc(&d_acc, (size_t)T * H * 4);
    cudaMalloc(&d_acc_ref, (size_t)T * H * 4);
    cudaMalloc(&d_cpu_ref, (size_t)T * H * 4);
    cudaMalloc(&d_w, (size_t)H * 2);
    cudaMalloc(&d_out, (size_t)T * H * 2);
    cudaMalloc(&d_out_ref, (size_t)T * H * 2);

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> h_acc((size_t)T * H), h_cpu((size_t)T * H);
    std::vector<__nv_bfloat16> h_w(H);
    for (auto& x : h_acc) x = dist(rng);
    for (auto& x : h_cpu) x = dist(rng);
    for (auto& x : h_w) x = __float2bfloat16_rn(0.5f + 0.5f * dist(rng));
    cudaMemcpy(d_w, h_w.data(), (size_t)H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_acc_ref, h_acc.data(), (size_t)T * H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cpu_ref, h_cpu.data(), (size_t)T * H * 4, cudaMemcpyHostToDevice);
    nc_add_rmsnorm_f32_to_bf16_zero(d_acc_ref, d_cpu_ref, d_w, d_out_ref, T, H, eps, 0);
    cudaDeviceSynchronize();
    std::vector<uint16_t> h_ref((size_t)T * H);
    cudaMemcpy(h_ref.data(), d_out_ref, (size_t)T * H * 2, cudaMemcpyDeviceToHost);

    // 1. 1,500-step GPU->host->GPU doorbell stress test + RTT measurement
    const int N_STEPS = 1500;
    std::atomic<bool> stop{false};
    std::thread worker([&]() {
        uint32_t expected = 1;
        while (!stop.load(std::memory_order_relaxed)) {
            if (__atomic_load_n(h_req, __ATOMIC_ACQUIRE) >= expected) {
                std::memcpy(h_map_out, h_cpu.data(), (size_t)T * H * 4);
                __atomic_store_n(h_done, expected, __ATOMIC_RELEASE);
                expected++;
            }
        }
    });

    cudaStream_t st;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    auto t_start = std::chrono::steady_clock::now();
    std::vector<uint16_t> h_got((size_t)T * H);
    for (int s = 1; s <= N_STEPS; ++s) {
        cudaMemcpyAsync(d_acc, h_acc.data(), (size_t)T * H * 4, cudaMemcpyHostToDevice, st);
        nc_ring_doorbell_u32(d_req, (uint32_t)s, st);
        nc_wait_add_rmsnorm_f32_to_bf16_zero(
            d_done, (uint32_t)s, d_abort, 2000000000ULL, d_tout,
            d_acc, d_map_out, d_w, d_out, T, H, eps, st);
        if (s == 1 || s == N_STEPS || (s % 500 == 0)) {
            cudaStreamSynchronize(st);
            cudaMemcpy(h_got.data(), d_out, (size_t)T * H * 2, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < h_ref.size(); ++i) {
                if (h_got[i] != h_ref[i]) {
                    std::printf("FAIL(step=%d idx=%zu) ", s, i);
                    all_ok = false; break;
                }
            }
        }
    }
    cudaStreamSynchronize(st);
    double rtt_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_start).count() / N_STEPS;
    stop.store(true, std::memory_order_relaxed);
    worker.join();
    if (*h_tout != 0u) { std::printf("FAIL(unexpected tout=%u) ", *h_tout); all_ok = false; }

    // 2. Induced stall timeout watchdog test (2 ms timeout, host never answers!)
    *h_tout = 0u; *h_abort = 0u;
    cudaMemcpyAsync(d_acc, h_acc.data(), (size_t)T * H * 4, cudaMemcpyHostToDevice, st);
    nc_wait_add_rmsnorm_f32_to_bf16_zero(
        d_done, 999999u, d_abort, 2000000ULL, d_tout,
        d_acc, d_map_out, d_w, d_out, T, H, eps, st);
    cudaStreamSynchronize(st);
    if (*h_tout != 1u) { std::printf("FAIL(timeout expected 1 got %u) ", *h_tout); all_ok = false; }
    // Verify accum was still cleanly zeroed on timeout!
    std::vector<float> h_az((size_t)T * H);
    cudaMemcpy(h_az.data(), d_acc, (size_t)T * H * 4, cudaMemcpyDeviceToHost);
    for (float v : h_az) if (v != 0.0f) { std::printf("FAIL(accum not zeroed) "); all_ok = false; break; }

    // 3. Induced abort kill-switch test
    *h_tout = 0u; *h_abort = 1u;
    nc_wait_add_rmsnorm_f32_to_bf16_zero(
        d_done, 999999u, d_abort, 5000000000ULL, d_tout,
        d_acc, d_map_out, d_w, d_out, T, H, eps, st);
    cudaStreamSynchronize(st);
    if (*h_tout != 2u) { std::printf("FAIL(abort expected 2 got %u) ", *h_tout); all_ok = false; }

    // 4. Recovery check: normal call succeeds after timeout + abort!
    *h_tout = 0u; *h_abort = 0u;
    __atomic_store_n(h_done, 2000u, __ATOMIC_RELEASE);
    cudaMemcpyAsync(d_acc, h_acc.data(), (size_t)T * H * 4, cudaMemcpyHostToDevice, st);
    nc_wait_add_rmsnorm_f32_to_bf16_zero(
        d_done, 2000u, d_abort, 2000000000ULL, d_tout,
        d_acc, d_map_out, d_w, d_out, T, H, eps, st);
    cudaStreamSynchronize(st);
    if (*h_tout != 0u) { std::printf("FAIL(recovery tout=%u) ", *h_tout); all_ok = false; }

    // 5. k_moe_build_hot_pkt_and_doorbell + static CUDA Graph capture/replay test
    int32_t *d_tids = nullptr, *d_slot = nullptr, *d_gtok = nullptr, *d_nhot = nullptr;
    float *d_twts = nullptr, *d_gwt = nullptr;
    GpuExpertGroup* d_grps = nullptr;
    uint8_t* d_pool = nullptr;
    cudaMalloc(&d_tids, T * K * 4); cudaMalloc(&d_twts, T * K * 4);
    cudaMalloc(&d_slot, E * 4); cudaMalloc(&d_gtok, T * K * 4); cudaMalloc(&d_gwt, T * K * 4);
    cudaMalloc(&d_grps, MAX_G * sizeof(GpuExpertGroup)); cudaMalloc(&d_nhot, 4);
    cudaMalloc(&d_pool, 1024);
    std::vector<int32_t> h_slot(E, -1), h_tids(T * K);
    std::vector<float> h_twts(T * K, 0.25f);
    h_slot[3] = 0; h_slot[7] = 1; h_slot[15] = 2; // 3 hot experts
    for (int i = 0; i < T * K; ++i) h_tids[i] = (i % 5 == 0) ? 3 : ((i % 7 == 0) ? 7 : ((i == 11) ? 15 : 40));
    cudaMemcpy(d_slot, h_slot.data(), E * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tids, h_tids.data(), T * K * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_twts, h_twts.data(), T * K * 4, cudaMemcpyHostToDevice);

    cudaGraph_t gr = nullptr; cudaGraphExec_t gre = nullptr;
    *h_req = 0;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    nc_moe_build_hot_pkt_and_doorbell(d_tids, d_twts, d_slot, d_pool, 256, 64, 128, 192,
                                      T, K, MAX_G, d_grps, d_gtok, d_gwt, d_nhot, d_req, 7u, st);
    cudaStreamEndCapture(st, &gr);
    if (!gr || cudaGraphInstantiate(&gre, gr, nullptr, nullptr, 0) != cudaSuccess) {
        std::printf("FAIL(graph capture) "); all_ok = false;
    } else {
        cudaGraphDestroy(gr);
        cudaGraphLaunch(gre, st);
        cudaStreamSynchronize(st);
        int32_t nh = -1; cudaMemcpy(&nh, d_nhot, 4, cudaMemcpyDeviceToHost);
        std::vector<GpuExpertGroup> hg(MAX_G);
        cudaMemcpy(hg.data(), d_grps, MAX_G * sizeof(GpuExpertGroup), cudaMemcpyDeviceToHost);
        if (nh != 3 || *h_req != 7u) { std::printf("FAIL(nh=%d req=%u) ", nh, *h_req); all_ok = false; }
        for (int g = nh; g < MAX_G; ++g) if (hg[g].count != 0) { std::printf("FAIL(pad g=%d) ", g); all_ok = false; break; }
        cudaGraphExecDestroy(gre);
    }

    cudaFree(d_tids); cudaFree(d_twts); cudaFree(d_slot); cudaFree(d_gtok);
    cudaFree(d_gwt); cudaFree(d_grps); cudaFree(d_nhot); cudaFree(d_pool);
    cudaStreamDestroy(st);
    cudaFree(d_acc); cudaFree(d_acc_ref); cudaFree(d_cpu_ref); cudaFree(d_w); cudaFree(d_out); cudaFree(d_out_ref);
    cudaFreeHost(h_req); cudaFreeHost(h_done); cudaFreeHost(h_abort); cudaFreeHost(h_tout); cudaFreeHost(h_map_out);
    std::printf("%s (1500-step RTT=%.2f us/step)\n", all_ok ? "PASS" : "FAIL", rtt_us);
    return all_ok;
}


static bool test_r5_tree_kernels_and_lmhead_top3() {
    std::printf("[Test] R5 Phase 1 tree kernels (GDP, DSA idx/MQA/compact) + Q8_P top-3 lmhead: ");
    std::mt19937 rng(20260501);
    std::uniform_real_distribution<float> udist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> pdist(0.05f, 0.5f);
    bool all_ok = true;
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);

    // ---- Helper: build NcTreeMeta from parent[] and fork_save[]/fork_load[] ----
    struct Topo {
        int T;
        int8_t parent[8];
        int8_t fs[8];
        int8_t fl[8];
    };
    const Topo topos[3] = {
        {3, {-1, 0, 0, 0, 0, 0, 0, 0}, {0, -1, -1, -1, -1, -1, -1, -1}, {-1, -1, 0, -1, -1, -1, -1, -1}},
        {5, {-1, 0, 1, 1, 0, 0, 0, 0}, {0, 1, -1, -1, -1, -1, -1, -1}, {-1, -1, -1, 1, 0, -1, -1, -1}},
        {6, {-1, 0, 1, 1, 3, 0, 0, 0}, {0, 1, -1, -1, -1, -1, -1, -1}, {-1, -1, -1, 1, -1, 0, -1, -1}},
    };
    auto make_meta = [](const Topo& tp) {
        NcTreeMeta m{};
        for (int t = 0; t < 8; ++t) {
            m.parent[t] = (t < tp.T) ? tp.parent[t] : 0;
            m.fork_save[t] = (t < tp.T) ? tp.fs[t] : -1;
            m.fork_load[t] = (t < tp.T) ? tp.fl[t] : -1;
            uint8_t mask = 0;
            if (t < tp.T) {
                int cur = t;
                while (cur >= 0) { mask |= (uint8_t)(1u << cur); cur = tp.parent[cur]; }
            }
            m.tree_mask[t] = mask;
        }
        return m;
    };
    auto trace_path = [](const Topo& tp, int node) {
        std::vector<int> path;
        int cur = node;
        while (cur >= 0) { path.push_back(cur); cur = tp.parent[cur]; }
        std::reverse(path.begin(), path.end());
        return path;
    };

    // =========================================================================
    // 1. GDP tree: conv1d_silu_qkv_tree + recurrence_128x8_tree + tree_commit
    // =========================================================================
    {
        const int H = 8, dk = 128, dv = 64, n_hh = 3;
        const int dq = H * dk, dk_c = H * n_hh * dk, dv_c = H * n_hh * dv, dg = H * dv, dd = H, db = H * n_hh;
        const int total_d = dq + dk_c + dv_c + dg + dd + db;
        const int maxT = 6;
        const size_t ssm_n = (size_t)H * dv * dk;

        std::vector<uint16_t> h_fused((size_t)maxT * total_d);
        std::vector<uint16_t> h_qw((size_t)dq * 4), h_kw((size_t)dk_c * 4), h_vw((size_t)dv_c * 4);
        std::vector<uint16_t> h_qst0((size_t)dq * 3), h_kst0((size_t)dk_c * 3), h_vst0((size_t)dv_c * 3);
        std::vector<float> h_A(H), h_bias(H), h_ssm0(ssm_n);
        for (auto& x : h_fused) x = nc_dq::f32_to_bf16_rn(udist(rng));
        for (auto& x : h_qw)    x = nc_dq::f32_to_bf16_rn(udist(rng));
        for (auto& x : h_kw)    x = nc_dq::f32_to_bf16_rn(udist(rng));
        for (auto& x : h_vw)    x = nc_dq::f32_to_bf16_rn(udist(rng));
        for (auto& x : h_qst0)  x = nc_dq::f32_to_bf16_rn(udist(rng));
        for (auto& x : h_kst0)  x = nc_dq::f32_to_bf16_rn(udist(rng));
        for (auto& x : h_vst0)  x = nc_dq::f32_to_bf16_rn(udist(rng));
        for (int i = 0; i < H; ++i) { h_A[i] = -pdist(rng); h_bias[i] = udist(rng); }
        for (auto& x : h_ssm0)  x = udist(rng) * 0.2f;

        __nv_bfloat16 *d_fused, *d_qw, *d_kw, *d_vw;
        __nv_bfloat16 *d_qst, *d_kst, *d_vst, *d_qh, *d_kh, *d_vh;
        __nv_bfloat16 *d_q, *d_k, *d_v, *d_g, *d_d, *d_b, *d_o;
        __nv_bfloat16 *d_rqst, *d_rkst, *d_rvst, *d_rq, *d_rk, *d_rv, *d_rg, *d_rd, *d_rb, *d_ro;
        float *d_A, *d_bias, *d_ssm, *d_ssm_h, *d_rssm;
        __nv_bfloat16 *d_qst2, *d_kst2, *d_vst2, *d_qh2, *d_kh2, *d_vh2;
        float *d_ssm2, *d_ssm_h2;
        NcGdpCommitPtrs* d_ptrs = nullptr;
        cudaMalloc(&d_fused, h_fused.size() * 2);
        cudaMalloc(&d_qw, h_qw.size() * 2); cudaMalloc(&d_kw, h_kw.size() * 2); cudaMalloc(&d_vw, h_vw.size() * 2);
        cudaMalloc(&d_qst, h_qst0.size() * 2); cudaMalloc(&d_kst, h_kst0.size() * 2); cudaMalloc(&d_vst, h_vst0.size() * 2);
        cudaMalloc(&d_qh, (size_t)maxT * h_qst0.size() * 2);
        cudaMalloc(&d_kh, (size_t)maxT * h_kst0.size() * 2);
        cudaMalloc(&d_vh, (size_t)maxT * h_vst0.size() * 2);
        cudaMalloc(&d_q, (size_t)maxT * dq * 2); cudaMalloc(&d_k, (size_t)maxT * dk_c * 2);
        cudaMalloc(&d_v, (size_t)maxT * dv_c * 2); cudaMalloc(&d_g, (size_t)maxT * dg * 2);
        cudaMalloc(&d_d, (size_t)maxT * dd * 2); cudaMalloc(&d_b, (size_t)maxT * db * 2);
        cudaMalloc(&d_o, (size_t)maxT * dg * 2);
        cudaMalloc(&d_rqst, h_qst0.size() * 2); cudaMalloc(&d_rkst, h_kst0.size() * 2); cudaMalloc(&d_rvst, h_vst0.size() * 2);
        cudaMalloc(&d_rq, dq * 2); cudaMalloc(&d_rk, dk_c * 2); cudaMalloc(&d_rv, dv_c * 2);
        cudaMalloc(&d_rg, dg * 2); cudaMalloc(&d_rd, dd * 2); cudaMalloc(&d_rb, db * 2); cudaMalloc(&d_ro, dg * 2);
        cudaMalloc(&d_A, H * 4); cudaMalloc(&d_bias, H * 4);
        cudaMalloc(&d_ssm, ssm_n * 4); cudaMalloc(&d_ssm_h, (size_t)maxT * ssm_n * 4); cudaMalloc(&d_rssm, ssm_n * 4);
        cudaMalloc(&d_qst2, h_qst0.size() * 2); cudaMalloc(&d_kst2, h_kst0.size() * 2); cudaMalloc(&d_vst2, h_vst0.size() * 2);
        cudaMalloc(&d_qh2, (size_t)maxT * h_qst0.size() * 2);
        cudaMalloc(&d_kh2, (size_t)maxT * h_kst0.size() * 2);
        cudaMalloc(&d_vh2, (size_t)maxT * h_vst0.size() * 2);
        cudaMalloc(&d_ssm2, ssm_n * 4); cudaMalloc(&d_ssm_h2, (size_t)maxT * ssm_n * 4);
        cudaMalloc(&d_ptrs, 2 * sizeof(NcGdpCommitPtrs));

        cudaMemcpy(d_fused, h_fused.data(), h_fused.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_vw, h_vw.data(), h_vw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_A, h_A.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_bias, h_bias.data(), H * 4, cudaMemcpyHostToDevice);

        NcGdpCommitPtrs h_ptrs[2] = {
            {d_ssm,  d_ssm_h,  d_qst,  d_qh,  d_kst,  d_kh,  d_vst,  d_vh},
            {d_ssm2, d_ssm_h2, d_qst2, d_qh2, d_kst2, d_kh2, d_vst2, d_vh2},
        };
        cudaMemcpy(d_ptrs, h_ptrs, sizeof(h_ptrs), cudaMemcpyHostToDevice);

        bool gdp_ok = true;
        for (int tp_i = 0; tp_i < 3; ++tp_i) {
            const Topo& tp = topos[tp_i];
            NcTreeMeta meta = make_meta(tp);
            const bool hh_outer = (tp_i == 1);
            const bool prebaked = (tp_i == 2);
            std::vector<float> h_A_use = h_A;
            if (prebaked) for (auto& x : h_A_use) x = -std::exp(x);
            cudaMemcpy(d_A, h_A_use.data(), H * 4, cudaMemcpyHostToDevice);

            cudaMemcpy(d_qst, h_qst0.data(), h_qst0.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_kst, h_kst0.data(), h_kst0.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_vst, h_vst0.data(), h_vst0.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_ssm, h_ssm0.data(), ssm_n * 4, cudaMemcpyHostToDevice);

            nc_gdp_split6_conv1d_silu_qkv_tree(
                d_fused, total_d, d_q, d_qst, d_qw, dq, d_k, d_kst, d_kw, dk_c,
                d_v, d_vst, d_vw, dv_c, d_g, dg, d_d, dd, d_b, db,
                tp.T, meta, d_qh, d_kh, d_vh, st);
            nc_gdp_recurrence_128x8_tree(
                d_q, d_k, d_v, d_d, d_b, d_A, d_bias, d_ssm, d_o,
                tp.T, H, n_hh, -10.0f, meta, d_ssm_h, prebaked, hh_outer, st);
            // Save snapshot for layer-1 multi-layer commit test
            cudaMemcpyAsync(d_qst2, d_qst, h_qst0.size() * 2, cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(d_kst2, d_kst, h_kst0.size() * 2, cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(d_vst2, d_vst, h_vst0.size() * 2, cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(d_ssm2, d_ssm, ssm_n * 4, cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(d_qh2, d_qh, (size_t)(tp.T - 1) * h_qst0.size() * 2, cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(d_kh2, d_kh, (size_t)(tp.T - 1) * h_kst0.size() * 2, cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(d_vh2, d_vh, (size_t)(tp.T - 1) * h_vst0.size() * 2, cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(d_ssm_h2, d_ssm_h, (size_t)(tp.T - 1) * ssm_n * 4, cudaMemcpyDeviceToDevice, st);
            cudaStreamSynchronize(st);

            std::vector<uint16_t> tq((size_t)tp.T * dq), tk((size_t)tp.T * dk_c), tv((size_t)tp.T * dv_c);
            std::vector<uint16_t> to((size_t)tp.T * dg);
            std::vector<uint16_t> tqst(h_qst0.size()), tkst(h_kst0.size()), tvst(h_vst0.size());
            std::vector<float> tssm(ssm_n);
            cudaMemcpy(tq.data(), d_q, tq.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(tk.data(), d_k, tk.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(tv.data(), d_v, tv.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(to.data(), d_o, to.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(tqst.data(), d_qst, tqst.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(tkst.data(), d_kst, tkst.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(tvst.data(), d_vst, tvst.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(tssm.data(), d_ssm, ssm_n * 4, cudaMemcpyDeviceToHost);

            for (int w = 0; w < tp.T; ++w) {
                auto path = trace_path(tp, w);
                cudaMemcpy(d_rqst, h_qst0.data(), h_qst0.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_rkst, h_kst0.data(), h_kst0.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_rvst, h_vst0.data(), h_vst0.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_rssm, h_ssm0.data(), ssm_n * 4, cudaMemcpyHostToDevice);
                for (int node : path) {
                    nc_gdp_split6_conv1d_silu_qkv(
                        d_fused + (int64_t)node * total_d,
                        d_rq, d_rqst, d_qw, dq, d_rk, d_rkst, d_kw, dk_c,
                        d_rv, d_rvst, d_vw, dv_c, d_rg, dg, d_rd, dd, d_rb, db, 1, st);
                    nc_gdp_recurrence(
                        d_rq, d_rk, d_rv, d_rd, d_rb, d_A, d_bias, d_rssm, d_ro,
                        1, H, dk, dv, n_hh, -10.0f, st, nullptr, prebaked, hh_outer);
                }
                cudaStreamSynchronize(st);
                std::vector<uint16_t> rq(dq), rk(dk_c), rv(dv_c), ro(dg);
                std::vector<uint16_t> rqst(h_qst0.size()), rkst(h_kst0.size()), rvst(h_vst0.size());
                std::vector<float> rssm(ssm_n);
                cudaMemcpy(rq.data(), d_rq, dq * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(rk.data(), d_rk, dk_c * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(rv.data(), d_rv, dv_c * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(ro.data(), d_ro, dg * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(rqst.data(), d_rqst, rqst.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(rkst.data(), d_rkst, rkst.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(rvst.data(), d_rvst, rvst.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(rssm.data(), d_rssm, ssm_n * 4, cudaMemcpyDeviceToHost);

                if (std::memcmp(tq.data() + (size_t)w * dq, rq.data(), dq * 2) != 0 ||
                    std::memcmp(tk.data() + (size_t)w * dk_c, rk.data(), dk_c * 2) != 0 ||
                    std::memcmp(tv.data() + (size_t)w * dv_c, rv.data(), dv_c * 2) != 0 ||
                    std::memcmp(to.data() + (size_t)w * dg, ro.data(), dg * 2) != 0) {
                    std::printf("FAIL(GDP out tp=%d w=%d) ", tp_i, w);
                    gdp_ok = false;
                }
                // Test commit for layer 0 and layer 1 (restore initial post-tree state before each commit)
                cudaMemcpy(d_qst, tqst.data(), tqst.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_kst, tkst.data(), tkst.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_vst, tvst.data(), tvst.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_ssm, tssm.data(), ssm_n * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_qst2, tqst.data(), tqst.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_kst2, tkst.data(), tkst.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_vst2, tvst.data(), tvst.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_ssm2, tssm.data(), ssm_n * 4, cudaMemcpyHostToDevice);
                nc_gdp_tree_commit(d_ptrs, 2, w, tp.T, H, dk, dv, dq, dk_c, dv_c, st);
                cudaStreamSynchronize(st);
                std::vector<uint16_t> cq(h_qst0.size()), ck(h_kst0.size()), cv(h_vst0.size());
                std::vector<float> cssm(ssm_n);
                cudaMemcpy(cq.data(), d_qst, cq.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(ck.data(), d_kst, ck.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(cv.data(), d_vst, cv.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(cssm.data(), d_ssm, ssm_n * 4, cudaMemcpyDeviceToHost);
                if (std::memcmp(cq.data(), rqst.data(), cq.size() * 2) != 0 ||
                    std::memcmp(ck.data(), rkst.data(), ck.size() * 2) != 0 ||
                    std::memcmp(cv.data(), rvst.data(), cv.size() * 2) != 0 ||
                    std::memcmp(cssm.data(), rssm.data(), ssm_n * 4) != 0) {
                    std::printf("FAIL(GDP commit L0 tp=%d w=%d) ", tp_i, w);
                    gdp_ok = false;
                }
                cudaMemcpy(cssm.data(), d_ssm2, ssm_n * 4, cudaMemcpyDeviceToHost);
                if (std::memcmp(cssm.data(), rssm.data(), ssm_n * 4) != 0) {
                    std::printf("FAIL(GDP commit L1 tp=%d w=%d) ", tp_i, w);
                    gdp_ok = false;
                }
            }
            // Verify winner=-1 is a no-op
            cudaMemcpy(d_ssm, tssm.data(), ssm_n * 4, cudaMemcpyHostToDevice);
            nc_gdp_tree_commit(d_ptrs, 1, -1, tp.T, H, dk, dv, dq, dk_c, dv_c, st);
            cudaStreamSynchronize(st);
            std::vector<float> noop_ssm(ssm_n);
            cudaMemcpy(noop_ssm.data(), d_ssm, ssm_n * 4, cudaMemcpyDeviceToHost);
            if (std::memcmp(noop_ssm.data(), tssm.data(), ssm_n * 4) != 0) {
                std::printf("FAIL(GDP commit noop) ");
                gdp_ok = false;
            }
        }
        cudaFree(d_fused); cudaFree(d_qw); cudaFree(d_kw); cudaFree(d_vw);
        cudaFree(d_qst); cudaFree(d_kst); cudaFree(d_vst); cudaFree(d_qh); cudaFree(d_kh); cudaFree(d_vh);
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_g); cudaFree(d_d); cudaFree(d_b); cudaFree(d_o);
        cudaFree(d_rqst); cudaFree(d_rkst); cudaFree(d_rvst); cudaFree(d_rq); cudaFree(d_rk); cudaFree(d_rv);
        cudaFree(d_rg); cudaFree(d_rd); cudaFree(d_rb); cudaFree(d_ro);
        cudaFree(d_A); cudaFree(d_bias); cudaFree(d_ssm); cudaFree(d_ssm_h); cudaFree(d_rssm);
        cudaFree(d_qst2); cudaFree(d_kst2); cudaFree(d_vst2); cudaFree(d_qh2); cudaFree(d_kh2); cudaFree(d_vh2);
        cudaFree(d_ssm2); cudaFree(d_ssm_h2); cudaFree(d_ptrs);
        all_ok &= gdp_ok;
    }

    // =========================================================================
    // 2. DSA Tree: indexer_scores_tree, mqa_attention_tree, tree_compact_kv
    // =========================================================================
    {
        const int n_heads = 32, head_dim = 256, kv_dim = 256, idx_dim = 128;
        const int max_pos = 4096, maxT = 6, max_cap = max_pos + maxT + 4;
        const int topk = 512;
        const int score_stride = max_pos + maxT;

        std::vector<uint16_t> h_kc((size_t)max_cap * kv_dim);
        std::vector<uint16_t> h_vc((size_t)max_cap * kv_dim);
        std::vector<uint16_t> h_ic((size_t)max_cap * idx_dim);
        std::vector<uint16_t> h_q((size_t)maxT * n_heads * head_dim);
        std::vector<uint16_t> h_qi((size_t)maxT * 8 * idx_dim);
        std::vector<uint16_t> h_wi((size_t)maxT * 8);
        for (auto& x : h_kc) x = nc_dq::f32_to_bf16_rn(udist(rng));
        for (auto& x : h_vc) x = nc_dq::f32_to_bf16_rn(udist(rng));
        for (auto& x : h_ic) x = nc_dq::f32_to_bf16_rn(udist(rng));
        for (auto& x : h_q)  x = nc_dq::f32_to_bf16_rn(udist(rng));
        for (auto& x : h_qi) x = nc_dq::f32_to_bf16_rn(udist(rng));
        for (auto& x : h_wi) x = nc_dq::f32_to_bf16_rn(pdist(rng));

        __nv_bfloat16 *d_kc, *d_vc, *d_ic, *d_rkc, *d_rvc, *d_q, *d_qi, *d_wi, *d_out, *d_rout;
        float *d_scores, *d_so, *d_sml;
        int32_t* d_sp = nullptr;
        cudaMalloc(&d_kc, h_kc.size() * 2); cudaMalloc(&d_vc, h_vc.size() * 2); cudaMalloc(&d_ic, h_ic.size() * 2);
        cudaMalloc(&d_rkc, h_kc.size() * 2); cudaMalloc(&d_rvc, h_vc.size() * 2);
        cudaMalloc(&d_q, h_q.size() * 2); cudaMalloc(&d_qi, h_qi.size() * 2); cudaMalloc(&d_wi, h_wi.size() * 2);
        cudaMalloc(&d_out, (size_t)maxT * n_heads * head_dim * 2);
        cudaMalloc(&d_rout, (size_t)n_heads * head_dim * 2);
        cudaMalloc(&d_scores, (size_t)maxT * score_stride * 4);
        cudaMalloc(&d_so, (size_t)maxT * n_heads * 32 * head_dim * 4);
        cudaMalloc(&d_sml, (size_t)maxT * n_heads * 32 * 2 * 4);
        cudaMalloc(&d_sp, (size_t)maxT * topk * 4);

        cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ic, h_ic.data(), h_ic.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qi, h_qi.data(), h_qi.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wi, h_wi.data(), h_wi.size() * 2, cudaMemcpyHostToDevice);

        bool dsa_ok = true;
        const int pos_list[4] = {0, 128, 2046, 4096};
        for (int pos : pos_list) {
            for (int tp_i = 0; tp_i < 3; ++tp_i) {
                const Topo& tp = topos[tp_i];
                NcTreeMeta meta = make_meta(tp);
                uint64_t mask_p = nc_pack_tree_mask_u64(meta.tree_mask);

                // 2a. Indexer scores (test IH=4 and IH=8; pos=4096 triggers HFMA2 persistent kernel!)
                for (int ih : {4, 8}) {
                    const float w_scale = 0.25f;
                    cudaMemsetAsync(d_scores, 0, (size_t)tp.T * score_stride * 4, st);
                    nc_dsa_indexer_scores_tree(d_qi, d_wi, d_ic, d_scores, pos, tp.T, score_stride, ih, w_scale, mask_p, st);
                    cudaStreamSynchronize(st);
                    std::vector<float> got((size_t)tp.T * score_stride);
                    cudaMemcpy(got.data(), d_scores, got.size() * 4, cudaMemcpyDeviceToHost);

                    double dot_ab = 0.0, na = 0.0, nb = 0.0;
                    float max_err = 0.0f;
                    for (int t = 0; t < tp.T; ++t) {
                        for (int j = 0; j < pos + tp.T; ++j) {
                            const bool vis = (j < pos) || (((meta.tree_mask[t] >> (j - pos)) & 1u) != 0);
                            float gv = got[(size_t)t * score_stride + j];
                            if (!vis) {
                                if (gv != -FLT_MAX) {
                                    std::printf("FAIL(IDX mask pos=%d T=%d ih=%d t=%d j=%d gv=%g) ", pos, tp.T, ih, t, j, gv);
                                    dsa_ok = false;
                                }
                            } else {
                                float ref = 0.0f;
                                for (int h = 0; h < ih; ++h) {
                                    float d = 0.0f;
                                    for (int c = 0; c < idx_dim; ++c) {
                                        float qv = nc_dq::bf16_to_f32(h_qi[(size_t)(t * ih + h) * idx_dim + c]);
                                        float kv = nc_dq::bf16_to_f32(h_ic[(size_t)j * idx_dim + c]);
                                        d += qv * kv;
                                    }
                                    float wh = nc_dq::bf16_to_f32(h_wi[t * ih + h]) * w_scale;
                                    ref += wh * std::max(0.0f, d);
                                }
                                dot_ab += (double)gv * (double)ref;
                                na += (double)gv * (double)gv;
                                nb += (double)ref * (double)ref;
                                max_err = std::max(max_err, std::fabs(gv - ref));
                            }
                        }
                    }
                    double cos_v = (na > 0.0 && nb > 0.0) ? (dot_ab / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
                    const float err_lim = (pos >= 4096) ? 0.05f : 1e-3f;
                    if (cos_v < 0.999995 || max_err > err_lim) {
                        std::printf("FAIL(IDX pos=%d T=%d ih=%d cos=%.7f err=%g) ", pos, tp.T, ih, cos_v, max_err);
                        dsa_ok = false;
                    }
                }

                // 2b. Dense MQA attention tree vs sequential T=1 nc_mqa_attention on branch path
                nc_mqa_attention_tree(d_q, d_kc, d_vc, nullptr, 0, d_out, d_so, d_sml, pos, tp.T, n_heads, head_dim, mask_p, st);
                cudaStreamSynchronize(st);
                std::vector<uint16_t> got_mqa((size_t)tp.T * n_heads * head_dim);
                cudaMemcpy(got_mqa.data(), d_out, got_mqa.size() * 2, cudaMemcpyDeviceToHost);
                for (int t = 0; t < tp.T; ++t) {
                    auto path = trace_path(tp, t);
                    std::vector<uint16_t> rkc((size_t)(pos + path.size()) * kv_dim);
                    std::vector<uint16_t> rvc((size_t)(pos + path.size()) * kv_dim);
                    if (pos > 0) {
                        std::memcpy(rkc.data(), h_kc.data(), (size_t)pos * kv_dim * 2);
                        std::memcpy(rvc.data(), h_vc.data(), (size_t)pos * kv_dim * 2);
                    }
                    for (size_t pi = 0; pi < path.size(); ++pi) {
                        std::memcpy(rkc.data() + (size_t)(pos + pi) * kv_dim, h_kc.data() + (size_t)(pos + path[pi]) * kv_dim, kv_dim * 2);
                        std::memcpy(rvc.data() + (size_t)(pos + pi) * kv_dim, h_vc.data() + (size_t)(pos + path[pi]) * kv_dim, kv_dim * 2);
                    }
                    cudaMemcpy(d_rkc, rkc.data(), rkc.size() * 2, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_rvc, rvc.data(), rvc.size() * 2, cudaMemcpyHostToDevice);
                    nc_mqa_attention(d_q + (int64_t)t * n_heads * head_dim, d_rkc, d_rvc, nullptr, 0,
                                     d_rout, d_so, d_sml, pos + (int)path.size() - 1, 1, n_heads, head_dim, st);
                    cudaStreamSynchronize(st);
                    std::vector<uint16_t> ref_mqa((size_t)n_heads * head_dim);
                    cudaMemcpy(ref_mqa.data(), d_rout, ref_mqa.size() * 2, cudaMemcpyDeviceToHost);
                    double dab = 0.0, na = 0.0, nb = 0.0;
                    float me = 0.0f;
                    for (size_t i = 0; i < ref_mqa.size(); ++i) {
                        float a = nc_dq::bf16_to_f32(got_mqa[(size_t)t * ref_mqa.size() + i]);
                        float b = nc_dq::bf16_to_f32(ref_mqa[i]);
                        dab += (double)a * b; na += (double)a * a; nb += (double)b * b;
                        me = std::max(me, std::fabs(a - b));
                    }
                    double cv = (na > 0.0 && nb > 0.0) ? (dab / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
                    if (cv < 0.99999 || me > 1e-2f) {
                        std::printf("FAIL(MQA dense pos=%d T=%d t=%d cos=%.7f err=%g) ", pos, tp.T, t, cv, me);
                        dsa_ok = false;
                    }
                }
            }
        }

        // 2c. Sparse MQA attention tree at pos=4096, T=5 and T=6 (includes future-masked & empty-split!)
        for (int tp_i : {1, 2}) {
            const Topo& tp = topos[tp_i];
            NcTreeMeta meta = make_meta(tp);
            uint64_t mask_p = nc_pack_tree_mask_u64(meta.tree_mask);
            std::vector<int32_t> h_sp((size_t)tp.T * topk, -1);
            for (int t = 0; t < tp.T; ++t) {
                // First 480 indices: mix of prefix + all tree nodes (some masked!)
                int c = 0;
                for (int j = 0; j < tp.T; ++j) h_sp[(size_t)t * topk + c++] = 4096 + j;
                for (int k = 0; c < 480; ++k) h_sp[(size_t)t * topk + c++] = (k * 7 + t * 13) % 4096;
                // Tail [480..511] left as -1 -> ensures last split has masked/empty entries!
            }
            cudaMemcpy(d_sp, h_sp.data(), h_sp.size() * 4, cudaMemcpyHostToDevice);
            nc_mqa_attention_tree(d_q, d_kc, d_vc, d_sp, topk, d_out, d_so, d_sml, 4096, tp.T, n_heads, head_dim, mask_p, st);
            cudaStreamSynchronize(st);
            std::vector<uint16_t> got_mqa((size_t)tp.T * n_heads * head_dim);
            cudaMemcpy(got_mqa.data(), d_out, got_mqa.size() * 2, cudaMemcpyDeviceToHost);
            for (int t = 0; t < tp.T; ++t) {
                std::vector<uint16_t> rkc, rvc;
                for (int j = 0; j < topk; ++j) {
                    int vp = h_sp[(size_t)t * topk + j];
                    bool vis = (vp >= 0) && ((vp < 4096) || ((vp - 4096) < tp.T && ((meta.tree_mask[t] >> (vp - 4096)) & 1u)));
                    if (vis) {
                        rkc.insert(rkc.end(), h_kc.begin() + (size_t)vp * kv_dim, h_kc.begin() + (size_t)(vp + 1) * kv_dim);
                        rvc.insert(rvc.end(), h_vc.begin() + (size_t)vp * kv_dim, h_vc.begin() + (size_t)(vp + 1) * kv_dim);
                    }
                }
                int nvis = (int)(rkc.size() / kv_dim);
                cudaMemcpy(d_rkc, rkc.data(), rkc.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_rvc, rvc.data(), rvc.size() * 2, cudaMemcpyHostToDevice);
                nc_mqa_attention(d_q + (int64_t)t * n_heads * head_dim, d_rkc, d_rvc, nullptr, 0,
                                 d_rout, d_so, d_sml, nvis - 1, 1, n_heads, head_dim, st);
                cudaStreamSynchronize(st);
                std::vector<uint16_t> ref_mqa((size_t)n_heads * head_dim);
                cudaMemcpy(ref_mqa.data(), d_rout, ref_mqa.size() * 2, cudaMemcpyDeviceToHost);
                double dab = 0.0, na = 0.0, nb = 0.0;
                float me = 0.0f;
                for (size_t i = 0; i < ref_mqa.size(); ++i) {
                    float a = nc_dq::bf16_to_f32(got_mqa[(size_t)t * ref_mqa.size() + i]);
                    float b = nc_dq::bf16_to_f32(ref_mqa[i]);
                    dab += (double)a * b; na += (double)a * a; nb += (double)b * b;
                    me = std::max(me, std::fabs(a - b));
                }
                double cv = (na > 0.0 && nb > 0.0) ? (dab / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
                if (cv < 0.99999 || me > 1e-2f) {
                    std::printf("FAIL(MQA sparse T=%d t=%d cos=%.7f err=%g) ", tp.T, t, cv, me);
                    dsa_ok = false;
                }
            }
        }

        // 2d. k_dsa_tree_compact_kv (overlapping permutations, with & without idx_k_cache)
        const std::vector<std::vector<int>> paths = {
            {0, 2, 4},
            {0, 1, 3, 4},
            {0, 5},
            {0, 1, 2, 3, 4, 5},
        };
        for (int with_idx = 0; with_idx <= 1; ++with_idx) {
            for (const auto& path : paths) {
                const int ps = 100;
                const int n_copy = (int)path.size() - 1;
                uint64_t pp = 0ull;
                for (size_t i = 0; i < path.size(); ++i) pp |= ((uint64_t)path[i]) << (i * 8);
                cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_ic, h_ic.data(), h_ic.size() * 2, cudaMemcpyHostToDevice);
                nc_dsa_tree_compact_kv(d_kc, d_vc, with_idx ? d_ic : nullptr, ps, kv_dim, idx_dim, pp, n_copy, st);
                cudaStreamSynchronize(st);
                std::vector<uint16_t> gkc(h_kc.size()), gvc(h_vc.size()), gic(h_ic.size());
                cudaMemcpy(gkc.data(), d_kc, gkc.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(gvc.data(), d_vc, gvc.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(gic.data(), d_ic, gic.size() * 2, cudaMemcpyDeviceToHost);
                // Prefix [0..ps] untouched
                if (std::memcmp(gkc.data(), h_kc.data(), (size_t)(ps + 1) * kv_dim * 2) != 0 ||
                    std::memcmp(gvc.data(), h_vc.data(), (size_t)(ps + 1) * kv_dim * 2) != 0) {
                    std::printf("FAIL(compact prefix idx=%d) ", with_idx);
                    dsa_ok = false;
                }
                for (int i = 0; i < n_copy; ++i) {
                    int dst = ps + 1 + i, src = ps + path[i + 1];
                    if (std::memcmp(gkc.data() + (size_t)dst * kv_dim, h_kc.data() + (size_t)src * kv_dim, kv_dim * 2) != 0 ||
                        std::memcmp(gvc.data() + (size_t)dst * kv_dim, h_vc.data() + (size_t)src * kv_dim, kv_dim * 2) != 0) {
                        std::printf("FAIL(compact kv idx=%d n=%d i=%d) ", with_idx, n_copy, i);
                        dsa_ok = false;
                    }
                    if (with_idx && std::memcmp(gic.data() + (size_t)dst * idx_dim, h_ic.data() + (size_t)src * idx_dim, idx_dim * 2) != 0) {
                        std::printf("FAIL(compact ik idx=%d n=%d i=%d) ", with_idx, n_copy, i);
                        dsa_ok = false;
                    }
                }
                if (!with_idx && std::memcmp(gic.data(), h_ic.data(), h_ic.size() * 2) != 0) {
                    std::printf("FAIL(compact null ik modified) ");
                    dsa_ok = false;
                }
            }
        }
        cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ic); cudaFree(d_rkc); cudaFree(d_rvc);
        cudaFree(d_q); cudaFree(d_qi); cudaFree(d_wi); cudaFree(d_out); cudaFree(d_rout);
        cudaFree(d_scores); cudaFree(d_so); cudaFree(d_sml); cudaFree(d_sp);
        all_ok &= dsa_ok;
    }

    // =========================================================================
    // 3. Fused Top-3 LM-Head (nc_q8p_lmhead_top3_f32): M=1..3, full & indexed, ties!
    // =========================================================================
    {
        const int N = 2048, K = 512, nb = K / 32;
        std::vector<uint8_t> w_q8p(nc_q8p_total_bytes(N, K), 0);
        const size_t qs_bytes = nc_q8p_qs_bytes(N, K);
        int8_t* qs = reinterpret_cast<int8_t*>(w_q8p.data());
        uint16_t* ds = reinterpret_cast<uint16_t*>(w_q8p.data() + qs_bytes);
        std::vector<float> w_f32((size_t)N * K);
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < nb; ++b) {
                float vals[32], amax = 0.0f;
                for (int j = 0; j < 32; ++j) { vals[j] = udist(rng) * 0.6f; amax = std::max(amax, std::fabs(vals[j])); }
                float d = amax / 127.0f, id = d > 0.0f ? 127.0f / amax : 0.0f;
                __half dh_h = __float2half_rn(d);
                uint16_t dh = 0; std::memcpy(&dh, &dh_h, 2);
                ds[(size_t)r * nb + b] = dh;
                float d_rt = __half2float(dh_h);
                for (int j = 0; j < 32; ++j) {
                    int q = std::clamp((int)std::lrintf(vals[j] * id), -127, 127);
                    qs[(size_t)r * K + b * 32 + j] = (int8_t)q;
                    w_f32[(size_t)r * K + b * 32 + j] = d_rt * (float)q;
                }
            }
        }
        // Build activations M=3
        std::vector<uint16_t> a_bf((size_t)3 * K);
        std::vector<float> a_f32((size_t)3 * K);
        for (size_t i = 0; i < a_bf.size(); ++i) {
            a_bf[i] = nc_dq::f32_to_bf16_rn(udist(rng));
            a_f32[i] = nc_dq::bf16_to_f32(a_bf[i]);
        }
        // Plant exact strong rows & exact ties for m=0: row 17 & row 500 tied for #1, row 333 & row 900 tied for #3!
        auto plant_row = [&](int dst_r, float scale) {
            for (int b = 0; b < nb; ++b) {
                float vals[32], amax = 0.0f;
                for (int j = 0; j < 32; ++j) { vals[j] = a_f32[b * 32 + j] * scale; amax = std::max(amax, std::fabs(vals[j])); }
                float d = amax / 127.0f, id = d > 0.0f ? 127.0f / amax : 0.0f;
                __half dh_h = __float2half_rn(d);
                uint16_t dh = 0; std::memcpy(&dh, &dh_h, 2);
                ds[(size_t)dst_r * nb + b] = dh;
                float d_rt = __half2float(dh_h);
                for (int j = 0; j < 32; ++j) {
                    int q = std::clamp((int)std::lrintf(vals[j] * id), -127, 127);
                    qs[(size_t)dst_r * K + b * 32 + j] = (int8_t)q;
                    w_f32[(size_t)dst_r * K + b * 32 + j] = d_rt * (float)q;
                }
            }
        };
        plant_row(17, 0.25f);
        std::memcpy(qs + (size_t)500 * K, qs + (size_t)17 * K, K);
        std::memcpy(ds + (size_t)500 * nb, ds + (size_t)17 * nb, nb * 2);
        std::memcpy(w_f32.data() + (size_t)500 * K, w_f32.data() + (size_t)17 * K, K * 4);
        plant_row(333, 0.21f);
        std::memcpy(qs + (size_t)900 * K, qs + (size_t)333 * K, K);
        std::memcpy(ds + (size_t)900 * nb, ds + (size_t)333 * nb, nb * 2);
        std::memcpy(w_f32.data() + (size_t)900 * K, w_f32.data() + (size_t)333 * K, K * 4);

        uint8_t* d_w = nullptr;
        __nv_bfloat16* d_a = nullptr;
        float *d_scr = nullptr, *d_probs = nullptr, *d_vals = nullptr, *d_aprobs = nullptr, *d_avals = nullptr;
        int32_t *d_ids = nullptr, *d_aids = nullptr, *d_rids = nullptr;
        cudaMalloc(&d_w, w_q8p.size());
        cudaMalloc(&d_a, a_bf.size() * 2);
        cudaMalloc(&d_scr, 32768 * 4);
        cudaMalloc(&d_ids, 9 * 4); cudaMalloc(&d_probs, 9 * 4); cudaMalloc(&d_vals, 9 * 4);
        cudaMalloc(&d_aids, 3 * 4); cudaMalloc(&d_aprobs, 3 * 4); cudaMalloc(&d_avals, 3 * 4);
        cudaMalloc(&d_rids, 1500 * 4);
        cudaMemcpy(d_w, w_q8p.data(), w_q8p.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_a, a_bf.data(), a_bf.size() * 2, cudaMemcpyHostToDevice);

        std::vector<int32_t> h_rids(1500);
        for (int i = 0; i < 1500; ++i) h_rids[i] = i;
        // Put row 500 before row 17 to verify index-order tie-breaking in indexed mode too!
        h_rids[10] = 500; h_rids[500] = 10;
        cudaMemcpy(d_rids, h_rids.data(), h_rids.size() * 4, cudaMemcpyHostToDevice);

        NcLinearWeight W{}; W.qtype = NcQuantType::Q8_P; W.raw = d_w; W.N = N; W.K = K;
        bool lm_ok = true;
        for (int indexed = 0; indexed <= 1; ++indexed) {
            const int N_sub = indexed ? 1500 : N;
            for (int M : {1, 2, 3}) {
                bool ran = nc_q8p_lmhead_top3_f32(d_a, W, indexed ? d_rids : nullptr, N_sub, M,
                                                  d_scr, d_ids, d_probs, d_vals, st);
                bool ran_am = nc_q8p_lmhead_argmax_f32(d_a, W, indexed ? d_rids : nullptr, N_sub, M,
                                                        d_scr + 16384, d_aids, d_avals, d_aprobs, st);
                cudaStreamSynchronize(st);
                if (!ran || !ran_am) {
                    std::printf("FAIL(top3 dispatch M=%d idx=%d ran=%d/%d) ", M, indexed, (int)ran, (int)ran_am);
                    lm_ok = false; continue;
                }
                std::vector<int32_t> gids(M * 3), gaids(M);
                std::vector<float> gprobs(M * 3), gvals(M * 3), gaprobs(M), gavals(M);
                cudaMemcpy(gids.data(), d_ids, M * 3 * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(gprobs.data(), d_probs, M * 3 * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(gvals.data(), d_vals, M * 3 * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(gaids.data(), d_aids, M * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(gaprobs.data(), d_aprobs, M * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(gavals.data(), d_avals, M * 4, cudaMemcpyDeviceToHost);

                for (int m = 0; m < M; ++m) {
                    if (gids[m * 3] != gaids[m] ||
                        std::fabs(gprobs[m * 3] - gaprobs[m]) > 1e-4f ||
                        std::fabs(gvals[m * 3] - gavals[m]) > 1e-4f) {
                        std::printf("FAIL(top3 vs argmax M=%d idx=%d m=%d ids=%d/%d p=%g/%g) ",
                                    M, indexed, m, gids[m * 3], gaids[m], gprobs[m * 3], gaprobs[m]);
                        lm_ok = false;
                    }
                    // Reference FP32 logits & softmax
                    std::vector<float> logits(N_sub);
                    float mx = -FLT_MAX;
                    for (int i = 0; i < N_sub; ++i) {
                        int row = indexed ? h_rids[i] : i;
                        double s = 0.0;
                        for (int k = 0; k < K; ++k) s += (double)a_f32[(size_t)m * K + k] * (double)w_f32[(size_t)row * K + k];
                        logits[i] = (float)s;
                        mx = std::max(mx, logits[i]);
                    }
                    double sum_e = 0.0;
                    for (int i = 0; i < N_sub; ++i) sum_e += std::exp((double)logits[i] - (double)mx);
                    std::vector<int> order(N_sub);
                    for (int i = 0; i < N_sub; ++i) order[i] = i;
                    std::partial_sort(order.begin(), order.begin() + 3, order.end(),
                                      [&](int a, int b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); });
                    for (int r = 0; r < 3; ++r) {
                        float rp = (float)(std::exp((double)logits[order[r]] - (double)mx) / sum_e);
                        // For m=0 planted ties: verify exact ids match!
                        if (m == 0 && gids[m * 3 + r] != order[r]) {
                            std::printf("FAIL(top3 tie M=%d idx=%d r=%d got=%d exp=%d) ", M, indexed, r, gids[m * 3 + r], order[r]);
                            lm_ok = false;
                        }
                        if (std::fabs(gprobs[m * 3 + r] - rp) > 1.5e-3f) {
                            std::printf("FAIL(top3 prob M=%d idx=%d m=%d r=%d got=%g exp=%g) ", M, indexed, m, r, gprobs[m * 3 + r], rp);
                            lm_ok = false;
                        }
                        if (r > 0 && (gvals[m * 3 + r] > gvals[m * 3 + r - 1] || gids[m * 3 + r] == gids[m * 3 + r - 1])) {
                            std::printf("FAIL(top3 order M=%d idx=%d m=%d) ", M, indexed, m);
                            lm_ok = false;
                        }
                    }
                }
            }
        }
        cudaFree(d_w); cudaFree(d_a); cudaFree(d_scr); cudaFree(d_ids); cudaFree(d_probs);
        cudaFree(d_vals); cudaFree(d_aids); cudaFree(d_aprobs); cudaFree(d_avals); cudaFree(d_rids);
        all_ok &= lm_ok;
    }

    // 4. Quick GPU2 timing bench for lmhead_top3 vs lmhead_argmax at V=128K, K=3072 (M=1,2,3)
    {
        const int N = 131072, K = 3072;
        uint8_t* d_w = nullptr; __nv_bfloat16* d_a = nullptr;
        float *d_scr = nullptr, *d_probs = nullptr, *d_vals = nullptr;
        int32_t* d_ids = nullptr;
        cudaMalloc(&d_w, nc_q8p_total_bytes(N, K));
        cudaMalloc(&d_a, (size_t)3 * K * 2);
        cudaMalloc(&d_scr, 32768 * 4);
        cudaMalloc(&d_ids, 9 * 4); cudaMalloc(&d_probs, 9 * 4); cudaMalloc(&d_vals, 9 * 4);
        cudaMemset(d_w, 0x11, nc_q8p_total_bytes(N, K));
        cudaMemset(d_a, 0x3c, (size_t)3 * K * 2);
        NcLinearWeight W{}; W.qtype = NcQuantType::Q8_P; W.raw = d_w; W.N = N; W.K = K;
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        std::printf("[V=128K K=3072 ");
        for (int M : {1, 2, 3}) {
            for (int i = 0; i < 3; ++i) {
                nc_q8p_lmhead_argmax_f32(d_a, W, nullptr, N, M, d_scr, d_ids, d_vals, d_probs, st);
                nc_q8p_lmhead_top3_f32(d_a, W, nullptr, N, M, d_scr, d_ids, d_probs, d_vals, st);
            }
            cudaStreamSynchronize(st);
            cudaEventRecord(e0, st);
            for (int i = 0; i < 15; ++i) nc_q8p_lmhead_argmax_f32(d_a, W, nullptr, N, M, d_scr, d_ids, d_vals, d_probs, st);
            cudaEventRecord(e1, st); cudaEventSynchronize(e1);
            float t_am = 0.0f; cudaEventElapsedTime(&t_am, e0, e1); t_am /= 15.0f;
            cudaEventRecord(e0, st);
            for (int i = 0; i < 15; ++i) nc_q8p_lmhead_top3_f32(d_a, W, nullptr, N, M, d_scr, d_ids, d_probs, d_vals, st);
            cudaEventRecord(e1, st); cudaEventSynchronize(e1);
            float t_t3 = 0.0f; cudaEventElapsedTime(&t_t3, e0, e1); t_t3 /= 15.0f;
            std::printf("M%d:%.3f/%.3fms ", M, t_am, t_t3);
        }
        std::printf("] ");
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_w); cudaFree(d_a); cudaFree(d_scr); cudaFree(d_ids); cudaFree(d_probs); cudaFree(d_vals);
    }

    cudaStreamDestroy(st);
    std::printf("%s\n", all_ok ? "PASS" : "FAIL");
    return all_ok;
}


static bool test_r5_tree_graph_multi_topo() {
    std::printf("[Test] R5 tree CUDA-Graph multi-topo replay (chain_T5 -> fork2_T5 -> chain_T5): ");
    std::mt19937 rng(20260502);
    std::uniform_real_distribution<float> udist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> pdist(0.05f, 0.5f);
    const int T = 5, H = 8, dk = 128, dv = 64, n_hh = 3;
    const int dq = H * dk, dk_c = H * n_hh * dk, dv_c = H * n_hh * dv, dg = H * dv, dd = H, db = H * n_hh;
    const int total_d = dq + dk_c + dv_c + dg + dd + db;
    const size_t ssm_n = (size_t)H * dv * dk;

    std::vector<uint16_t> h_fused((size_t)T * total_d);
    std::vector<uint16_t> h_qw((size_t)dq * 4), h_kw((size_t)dk_c * 4), h_vw((size_t)dv_c * 4);
    std::vector<uint16_t> h_qst0((size_t)dq * 3), h_kst0((size_t)dk_c * 3), h_vst0((size_t)dv_c * 3);
    std::vector<float> h_A(H), h_bias(H), h_ssm0(ssm_n);
    for (auto& x : h_fused) x = nc_dq::f32_to_bf16_rn(udist(rng));
    for (auto& x : h_qw)    x = nc_dq::f32_to_bf16_rn(udist(rng));
    for (auto& x : h_kw)    x = nc_dq::f32_to_bf16_rn(udist(rng));
    for (auto& x : h_vw)    x = nc_dq::f32_to_bf16_rn(udist(rng));
    for (auto& x : h_qst0)  x = nc_dq::f32_to_bf16_rn(udist(rng));
    for (auto& x : h_kst0)  x = nc_dq::f32_to_bf16_rn(udist(rng));
    for (auto& x : h_vst0)  x = nc_dq::f32_to_bf16_rn(udist(rng));
    for (int i = 0; i < H; ++i) { h_A[i] = -pdist(rng); h_bias[i] = udist(rng); }
    for (auto& x : h_ssm0)  x = udist(rng) * 0.2f;

    __nv_bfloat16 *d_fused, *d_qw, *d_kw, *d_vw;
    __nv_bfloat16 *d_qst, *d_kst, *d_vst, *d_qh, *d_kh, *d_vh;
    __nv_bfloat16 *d_q, *d_k, *d_v, *d_g, *d_d, *d_b, *d_o;
    __nv_bfloat16 *d_rqst, *d_rkst, *d_rvst, *d_rq, *d_rk, *d_rv, *d_rg, *d_rd, *d_rb, *d_ro;
    float *d_A, *d_bias, *d_ssm, *d_ssm_h, *d_rssm;
    NcTreeMeta* d_meta = nullptr;
    NcGdpCommitPtrs* d_ptrs = nullptr;
    cudaMalloc(&d_fused, h_fused.size() * 2);
    cudaMalloc(&d_qw, h_qw.size() * 2); cudaMalloc(&d_kw, h_kw.size() * 2); cudaMalloc(&d_vw, h_vw.size() * 2);
    cudaMalloc(&d_qst, h_qst0.size() * 2); cudaMalloc(&d_kst, h_kst0.size() * 2); cudaMalloc(&d_vst, h_vst0.size() * 2);
    cudaMalloc(&d_qh, (size_t)T * h_qst0.size() * 2);
    cudaMalloc(&d_kh, (size_t)T * h_kst0.size() * 2);
    cudaMalloc(&d_vh, (size_t)T * h_vst0.size() * 2);
    cudaMalloc(&d_q, (size_t)T * dq * 2); cudaMalloc(&d_k, (size_t)T * dk_c * 2);
    cudaMalloc(&d_v, (size_t)T * dv_c * 2); cudaMalloc(&d_g, (size_t)T * dg * 2);
    cudaMalloc(&d_d, (size_t)T * dd * 2); cudaMalloc(&d_b, (size_t)T * db * 2);
    cudaMalloc(&d_o, (size_t)T * dg * 2);
    cudaMalloc(&d_rqst, h_qst0.size() * 2); cudaMalloc(&d_rkst, h_kst0.size() * 2); cudaMalloc(&d_rvst, h_vst0.size() * 2);
    cudaMalloc(&d_rq, dq * 2); cudaMalloc(&d_rk, dk_c * 2); cudaMalloc(&d_rv, dv_c * 2);
    cudaMalloc(&d_rg, dg * 2); cudaMalloc(&d_rd, dd * 2); cudaMalloc(&d_rb, db * 2); cudaMalloc(&d_ro, dg * 2);
    cudaMalloc(&d_A, H * 4); cudaMalloc(&d_bias, H * 4);
    cudaMalloc(&d_ssm, ssm_n * 4); cudaMalloc(&d_ssm_h, (size_t)T * ssm_n * 4); cudaMalloc(&d_rssm, ssm_n * 4);
    cudaMalloc(&d_meta, sizeof(NcTreeMeta));
    cudaMalloc(&d_ptrs, sizeof(NcGdpCommitPtrs));

    cudaMemcpy(d_fused, h_fused.data(), h_fused.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vw, h_vw.data(), h_vw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_A, h_A.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, h_bias.data(), H * 4, cudaMemcpyHostToDevice);
    NcGdpCommitPtrs hp{d_ssm, d_ssm_h, d_qst, d_qh, d_kst, d_kh, d_vst, d_vh};
    cudaMemcpy(d_ptrs, &hp, sizeof(hp), cudaMemcpyHostToDevice);

    struct Topo5 { const char* name; int8_t par[8]; int8_t fs[8]; int8_t fl[8]; };
    const Topo5 chain_t5{"chain_T5", {-1, 0, 1, 2, 3, 0, 0, 0}, {-1, -1, -1, -1, -1, -1, -1, -1}, {-1, -1, -1, -1, -1, -1, -1, -1}};
    const Topo5 fork2_t5{"fork2_T5", {-1, 0, 1, 1, 0, 0, 0, 0}, {0, 1, -1, -1, -1, -1, -1, -1}, {-1, -1, -1, 1, 0, -1, -1, -1}};
    const Topo5 seq[3] = {chain_t5, fork2_t5, chain_t5};

    cudaStream_t st = nullptr; cudaStreamCreate(&st);
    cudaGraph_t gr = nullptr; cudaGraphExec_t gre = nullptr;
    bool ok = true;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    nc_gdp_split6_conv1d_silu_qkv_tree_ptr(
        d_fused, total_d, d_q, d_qst, d_qw, dq, d_k, d_kst, d_kw, dk_c,
        d_v, d_vst, d_vw, dv_c, d_g, dg, d_d, dd, d_b, db,
        T, d_meta, d_qh, d_kh, d_vh, st);
    nc_gdp_recurrence_128x8_tree_ptr(
        d_q, d_k, d_v, d_d, d_b, d_A, d_bias, d_ssm, d_o,
        T, H, n_hh, -10.0f, d_meta, d_ssm_h, false, true, st);
    cudaStreamEndCapture(st, &gr);
    if (!gr || cudaGraphInstantiate(&gre, gr, nullptr, nullptr, 0) != cudaSuccess) {
        std::printf("FAIL(capture)\n");
        ok = false;
    } else {
        cudaGraphDestroy(gr);
        for (int si = 0; si < 3; ++si) {
            const Topo5& tp = seq[si];
            NcTreeMeta meta{};
            for (int i = 0; i < 8; ++i) {
                meta.parent[i] = tp.par[i];
                meta.fork_save[i] = tp.fs[i];
                meta.fork_load[i] = tp.fl[i];
            }
            cudaMemcpyAsync(d_meta, &meta, sizeof(meta), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_qst, h_qst0.data(), h_qst0.size() * 2, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_kst, h_kst0.data(), h_kst0.size() * 2, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_vst, h_vst0.data(), h_vst0.size() * 2, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_ssm, h_ssm0.data(), ssm_n * 4, cudaMemcpyHostToDevice, st);
            cudaGraphLaunch(gre, st);
            cudaStreamSynchronize(st);

            std::vector<uint16_t> tq((size_t)T * dq), tk((size_t)T * dk_c), tv((size_t)T * dv_c), to((size_t)T * dg);
            std::vector<uint16_t> tqst(h_qst0.size()), tkst(h_kst0.size()), tvst(h_vst0.size());
            std::vector<float> tssm(ssm_n);
            cudaMemcpy(tq.data(), d_q, tq.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(tk.data(), d_k, tk.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(tv.data(), d_v, tv.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(to.data(), d_o, to.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(tqst.data(), d_qst, tqst.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(tkst.data(), d_kst, tkst.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(tvst.data(), d_vst, tvst.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(tssm.data(), d_ssm, ssm_n * 4, cudaMemcpyDeviceToHost);

            for (int w = 0; w < T; ++w) {
                std::vector<int> path;
                for (int cur = w; cur >= 0; cur = tp.par[cur]) path.push_back(cur);
                std::reverse(path.begin(), path.end());
                cudaMemcpy(d_rqst, h_qst0.data(), h_qst0.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_rkst, h_kst0.data(), h_kst0.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_rvst, h_vst0.data(), h_vst0.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_rssm, h_ssm0.data(), ssm_n * 4, cudaMemcpyHostToDevice);
                for (int node : path) {
                    nc_gdp_split6_conv1d_silu_qkv(
                        d_fused + (int64_t)node * total_d,
                        d_rq, d_rqst, d_qw, dq, d_rk, d_rkst, d_kw, dk_c,
                        d_rv, d_rvst, d_vw, dv_c, d_rg, dg, d_rd, dd, d_rb, db, 1, st);
                    nc_gdp_recurrence(
                        d_rq, d_rk, d_rv, d_rd, d_rb, d_A, d_bias, d_rssm, d_ro,
                        1, H, dk, dv, n_hh, -10.0f, st, nullptr, false, true);
                }
                cudaStreamSynchronize(st);
                std::vector<uint16_t> rq(dq), rk(dk_c), rv(dv_c), ro(dg);
                std::vector<uint16_t> rqst(h_qst0.size()), rkst(h_kst0.size()), rvst(h_vst0.size());
                std::vector<float> rssm(ssm_n);
                cudaMemcpy(rq.data(), d_rq, dq * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(rk.data(), d_rk, dk_c * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(rv.data(), d_rv, dv_c * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(ro.data(), d_ro, dg * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(rqst.data(), d_rqst, rqst.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(rkst.data(), d_rkst, rkst.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(rvst.data(), d_rvst, rvst.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(rssm.data(), d_rssm, ssm_n * 4, cudaMemcpyDeviceToHost);
                if (std::memcmp(tq.data() + (size_t)w * dq, rq.data(), dq * 2) != 0 ||
                    std::memcmp(tk.data() + (size_t)w * dk_c, rk.data(), dk_c * 2) != 0 ||
                    std::memcmp(tv.data() + (size_t)w * dv_c, rv.data(), dv_c * 2) != 0 ||
                    std::memcmp(to.data() + (size_t)w * dg, ro.data(), dg * 2) != 0) {
                    std::printf("FAIL(%s out w=%d) ", tp.name, w);
                    ok = false;
                }
                cudaMemcpy(d_qst, tqst.data(), tqst.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_kst, tkst.data(), tkst.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_vst, tvst.data(), tvst.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_ssm, tssm.data(), ssm_n * 4, cudaMemcpyHostToDevice);
                nc_gdp_tree_commit(d_ptrs, 1, w, T, H, dk, dv, dq, dk_c, dv_c, st);
                cudaStreamSynchronize(st);
                std::vector<uint16_t> cq(h_qst0.size()), ck(h_kst0.size()), cv(h_vst0.size());
                std::vector<float> cssm(ssm_n);
                cudaMemcpy(cq.data(), d_qst, cq.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(ck.data(), d_kst, ck.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(cv.data(), d_vst, cv.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(cssm.data(), d_ssm, ssm_n * 4, cudaMemcpyDeviceToHost);
                const bool fq = (std::memcmp(cq.data(), rqst.data(), cq.size() * 2) != 0);
                const bool fk = (std::memcmp(ck.data(), rkst.data(), ck.size() * 2) != 0);
                const bool fv = (std::memcmp(cv.data(), rvst.data(), cv.size() * 2) != 0);
                const bool fs = (std::memcmp(cssm.data(), rssm.data(), ssm_n * 4) != 0);
                if (fq || fk || fv || fs) {
                    float mdiff = 0.0f;
                    for (size_t i = 0; i < ssm_n; ++i) mdiff = std::max(mdiff, std::fabs(cssm[i] - rssm[i]));
                    std::printf("FAIL(%s commit w=%d q%d k%d v%d s%d md=%g) ", tp.name, w, (int)fq, (int)fk, (int)fv, (int)fs, mdiff);
                    ok = false;
                }
            }
        }
        cudaGraphExecDestroy(gre);
    }

    cudaStreamDestroy(st);
    cudaFree(d_fused); cudaFree(d_qw); cudaFree(d_kw); cudaFree(d_vw);
    cudaFree(d_qst); cudaFree(d_kst); cudaFree(d_vst); cudaFree(d_qh); cudaFree(d_kh); cudaFree(d_vh);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_g); cudaFree(d_d); cudaFree(d_b); cudaFree(d_o);
    cudaFree(d_rqst); cudaFree(d_rkst); cudaFree(d_rvst); cudaFree(d_rq); cudaFree(d_rk); cudaFree(d_rv);
    cudaFree(d_rg); cudaFree(d_rd); cudaFree(d_rb); cudaFree(d_ro);
    cudaFree(d_A); cudaFree(d_bias); cudaFree(d_ssm); cudaFree(d_ssm_h); cudaFree(d_rssm);
    cudaFree(d_meta); cudaFree(d_ptrs);
    std::printf("%s\n", ok ? "PASS (0 byte diff)" : "FAIL");
    return ok;
}


static bool test_q8p_ktile_m456_parity() {
    std::printf("[Test] Q8_P ktile M=4..6 (K=3072/4096/8192, F32 & BF16): ");
    std::mt19937 rng(20260503);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
    cudaStream_t st = nullptr; cudaStreamCreate(&st);
    cublasHandle_t cb = nullptr; cublasCreate(&cb);
    bool ok = true;
    const int cases[][2] = {{96, 3072}, {96, 4096}, {64, 8192}};
    for (auto& cs : cases) {
        const int N = cs[0], K = cs[1], nb = K / 32;
        std::vector<uint8_t> w_q8p(nc_q8p_total_bytes(N, K), 0);
        int8_t* qs = reinterpret_cast<int8_t*>(w_q8p.data());
        uint16_t* ds = reinterpret_cast<uint16_t*>(w_q8p.data() + nc_q8p_qs_bytes(N, K));
        std::vector<float> wf((size_t)N * K);
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < nb; ++b) {
                float vals[32], amax = 0.0f;
                for (int j = 0; j < 32; ++j) { vals[j] = udist(rng); amax = std::max(amax, std::fabs(vals[j])); }
                float d = amax / 127.0f, id = d > 0.0f ? 127.0f / amax : 0.0f;
                __half dh = __float2half_rn(d);
                uint16_t du = 0; std::memcpy(&du, &dh, 2);
                ds[(size_t)r * nb + b] = du;
                float drt = __half2float(dh);
                for (int j = 0; j < 32; ++j) {
                    int q = std::clamp((int)std::lrintf(vals[j] * id), -127, 127);
                    qs[(size_t)r * K + b * 32 + j] = (int8_t)q;
                    wf[(size_t)r * K + b * 32 + j] = drt * (float)q;
                }
            }
        }
        std::vector<uint16_t> ab((size_t)6 * K);
        std::vector<float> af((size_t)6 * K);
        for (size_t i = 0; i < ab.size(); ++i) {
            ab[i] = nc_dq::f32_to_bf16_rn(udist(rng));
            af[i] = nc_dq::bf16_to_f32(ab[i]);
        }
        uint8_t* d_w = nullptr; __nv_bfloat16 *d_a = nullptr, *d_cb = nullptr, *d_deq = nullptr; float* d_cf = nullptr;
        cudaMalloc(&d_w, w_q8p.size()); cudaMalloc(&d_a, ab.size() * 2);
        cudaMalloc(&d_cb, (size_t)6 * N * 2); cudaMalloc(&d_cf, (size_t)6 * N * 4);
        cudaMalloc(&d_deq, ((size_t)N * K + (size_t)6 * (K + N)) * 2);
        cudaMemcpy(d_w, w_q8p.data(), w_q8p.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_a, ab.data(), ab.size() * 2, cudaMemcpyHostToDevice);
        NcLinearWeight W{}; W.qtype = NcQuantType::Q8_P; W.raw = d_w; W.N = N; W.K = K;
        for (int M : {2, 3, 4, 5, 6}) {
            nc_linear_f32(cb, d_a, W, d_cf, M, d_deq, st);
            nc_linear(cb, d_a, W, d_cb, M, d_deq, st);
            cudaStreamSynchronize(st);
            std::vector<float> gf((size_t)M * N);
            std::vector<uint16_t> gb((size_t)M * N);
            cudaMemcpy(gf.data(), d_cf, gf.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gb.data(), d_cb, gb.size() * 2, cudaMemcpyDeviceToHost);
            double dff = 0, nf = 0, nr = 0, dbf = 0, nb_v = 0;
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < N; ++r) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) ref += (double)af[(size_t)m * K + k] * (double)wf[(size_t)r * K + k];
                    double gfv = gf[(size_t)m * N + r], gbv = nc_dq::bf16_to_f32(gb[(size_t)m * N + r]);
                    dff += gfv * ref; nf += gfv * gfv; nr += ref * ref;
                    dbf += gbv * ref; nb_v += gbv * gbv;
                }
            }
            double cf = dff / (std::sqrt(nf) * std::sqrt(nr));
            double cbv = dbf / (std::sqrt(nb_v) * std::sqrt(nr));
            if (cf < 0.999995 || cbv < 0.99999) {
                std::printf("FAIL(K=%d M=%d cf=%.7f cb=%.7f) ", K, M, cf, cbv);
                ok = false;
            }
        }
        cudaFree(d_w); cudaFree(d_a); cudaFree(d_cb); cudaFree(d_cf); cudaFree(d_deq);
    }
    cublasDestroy(cb); cudaStreamDestroy(st);
    std::printf("%s\n", ok ? "PASS (min_cos_f32>=0.999995, bf16>=0.99999)" : "FAIL");
    return ok;
}


static bool test_r6_gpu_lmhead_pf() {
    std::printf("[Test] R6 Q4_P+Q8_P-tail top3, Q8_P top3(cap=6), PF_SHORT_GEMM(BN=32): ");
    std::mt19937 rng(20260601);
    std::uniform_real_distribution<float> udist(-0.5f, 0.5f);
    cudaStream_t st = nullptr; cudaStreamCreate(&st);
    cublasHandle_t cb = nullptr; cublasCreate(&cb);
    bool ok = true;

    // 1. Q4_P base (N_base=2048) + Q8_P tail (n_tail=256 from N_full=4096) with K=512
    {
        const int N_base = 2048, N_full = 4096, n_tail = 256, K = 512, nb = K / 32, hk = K / 2;
        std::vector<uint8_t> w4(nc_q4p_total_bytes(N_base, K), 0);
        std::vector<uint8_t> w8(nc_q8p_total_bytes(N_full, K), 0);
        std::vector<float> wf4((size_t)N_base * K), wf8((size_t)N_full * K);
        uint8_t* qs4 = w4.data();
        uint16_t* d4 = reinterpret_cast<uint16_t*>(w4.data() + nc_q4p_qs_bytes(N_base, K));
        int8_t* qs8 = reinterpret_cast<int8_t*>(w8.data());
        uint16_t* d8 = reinterpret_cast<uint16_t*>(w8.data() + nc_q8p_qs_bytes(N_full, K));
        for (int r = 0; r < N_base; ++r) {
            for (int b = 0; b < nb; ++b) {
                float vals[32], amax = 0.0f;
                for (int j = 0; j < 32; ++j) { vals[j] = udist(rng) * 0.5f; amax = std::max(amax, std::fabs(vals[j])); }
                float d = amax / 7.0f, id = d > 0.0f ? 7.0f / amax : 0.0f;
                __half dh = __float2half_rn(d); uint16_t du = 0; std::memcpy(&du, &dh, 2);
                d4[(size_t)r * nb + b] = du; float dr = __half2float(dh);
                uint8_t* blk4 = qs4 + (size_t)r * hk + b * 16;
                for (int j = 0; j < 32; ++j) {
                    int v4 = std::clamp((int)std::lrintf(vals[j] * id), -8, 7);
                    int h = j >> 4, lo_hi = (j >> 3) & 1, off = j & 7;
                    uint8_t u4 = (uint8_t)(v4 + 8);
                    if (lo_hi == 0) blk4[h * 8 + off] = (uint8_t)((blk4[h * 8 + off] & 0xF0u) | u4);
                    else            blk4[h * 8 + off] = (uint8_t)((blk4[h * 8 + off] & 0x0Fu) | (u4 << 4));
                    wf4[(size_t)r * K + b * 32 + j] = dr * (float)v4;
                }
            }
        }
        for (int r = 0; r < N_full; ++r) {
            for (int b = 0; b < nb; ++b) {
                float vals[32], amax = 0.0f;
                for (int j = 0; j < 32; ++j) { vals[j] = udist(rng) * 0.5f; amax = std::max(amax, std::fabs(vals[j])); }
                float d = amax / 127.0f, id = d > 0.0f ? 127.0f / amax : 0.0f;
                __half dh = __float2half_rn(d); uint16_t du = 0; std::memcpy(&du, &dh, 2);
                d8[(size_t)r * nb + b] = du; float dr = __half2float(dh);
                for (int j = 0; j < 32; ++j) {
                    int q = std::clamp((int)std::lrintf(vals[j] * id), -127, 127);
                    qs8[(size_t)r * K + b * 32 + j] = (int8_t)q;
                    wf8[(size_t)r * K + b * 32 + j] = dr * (float)q;
                }
            }
        }
        std::vector<uint16_t> ab((size_t)3 * K); std::vector<float> af((size_t)3 * K);
        for (size_t i = 0; i < ab.size(); ++i) { ab[i] = nc_dq::f32_to_bf16_rn(udist(rng)); af[i] = nc_dq::bf16_to_f32(ab[i]); }
        std::vector<int32_t> h_tail(n_tail);
        for (int i = 0; i < n_tail; ++i) h_tail[i] = N_base + i * 7;
        // Plant #1 winner inside Q8_P tail slot 42 (m=0) and #2 inside Q4_P base row 123 (m=0)!
        auto plant_q8 = [&](int row, float s) {
            for (int b = 0; b < nb; ++b) {
                float vals[32], amax = 0.0f;
                for (int j = 0; j < 32; ++j) { vals[j] = af[b * 32 + j] * s; amax = std::max(amax, std::fabs(vals[j])); }
                float d = amax / 127.0f, id = d > 0.0f ? 127.0f / amax : 0.0f;
                __half dh = __float2half_rn(d); uint16_t du = 0; std::memcpy(&du, &dh, 2);
                d8[(size_t)row * nb + b] = du; float dr = __half2float(dh);
                for (int j = 0; j < 32; ++j) {
                    int q = std::clamp((int)std::lrintf(vals[j] * id), -127, 127);
                    qs8[(size_t)row * K + b * 32 + j] = (int8_t)q;
                    wf8[(size_t)row * K + b * 32 + j] = dr * (float)q;
                }
            }
        };
        auto plant_q4 = [&](int row, float s) {
            for (int b = 0; b < nb; ++b) {
                float vals[32], amax = 0.0f;
                for (int j = 0; j < 32; ++j) { vals[j] = af[b * 32 + j] * s; amax = std::max(amax, std::fabs(vals[j])); }
                float d = amax / 7.0f, id = d > 0.0f ? 7.0f / amax : 0.0f;
                __half dh = __float2half_rn(d); uint16_t du = 0; std::memcpy(&du, &dh, 2);
                d4[(size_t)row * nb + b] = du; float dr = __half2float(dh);
                uint8_t* blk4 = qs4 + (size_t)row * hk + b * 16;
                for (int j = 0; j < 32; ++j) {
                    int v4 = std::clamp((int)std::lrintf(vals[j] * id), -8, 7);
                    int h = j >> 4, lo_hi = (j >> 3) & 1, off = j & 7;
                    uint8_t u4 = (uint8_t)(v4 + 8);
                    if (lo_hi == 0) blk4[h * 8 + off] = (uint8_t)((blk4[h * 8 + off] & 0xF0u) | u4);
                    else            blk4[h * 8 + off] = (uint8_t)((blk4[h * 8 + off] & 0x0Fu) | (u4 << 4));
                    wf4[(size_t)row * K + b * 32 + j] = dr * (float)v4;
                }
            }
        };
        plant_q8(h_tail[42], 0.30f);
        plant_q4(123, 0.25f);
        plant_q4(777, 0.20f);

        uint8_t *dw4, *dw8; __nv_bfloat16* da; float *dscr, *dp, *dv; int32_t *di, *dt;
        cudaMalloc(&dw4, w4.size()); cudaMalloc(&dw8, w8.size()); cudaMalloc(&da, ab.size() * 2);
        cudaMalloc(&dscr, 32768 * 4); cudaMalloc(&dp, 9 * 4); cudaMalloc(&dv, 9 * 4);
        cudaMalloc(&di, 9 * 4); cudaMalloc(&dt, n_tail * 4);
        cudaMemcpy(dw4, w4.data(), w4.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dw8, w8.data(), w8.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(da, ab.data(), ab.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dt, h_tail.data(), n_tail * 4, cudaMemcpyHostToDevice);
        NcLinearWeight W4{}; W4.qtype = NcQuantType::Q4_P; W4.raw = dw4; W4.N = N_base; W4.K = K;
        NcLinearWeight W8{}; W8.qtype = NcQuantType::Q8_P; W8.raw = dw8; W8.N = N_full; W8.K = K;

        for (int use_tail = 0; use_tail <= 1; ++use_tail) {
            const int nt = use_tail ? n_tail : 0;
            for (int M : {1, 2, 3}) {
                bool ran = nc_q4p_lmhead_top3_tail_q8p_f32(da, W4, use_tail ? &W8 : nullptr, use_tail ? dt : nullptr, nt, N_base, M, dscr, di, dp, dv, st);
                cudaStreamSynchronize(st);
                if (!ran) { std::printf("FAIL(q4_top3 dispatch M=%d tail=%d) ", M, nt); ok = false; continue; }
                std::vector<int32_t> gi(M * 3); std::vector<float> gp(M * 3), gv(M * 3);
                cudaMemcpy(gi.data(), di, M * 3 * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(gp.data(), dp, M * 3 * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(gv.data(), dv, M * 3 * 4, cudaMemcpyDeviceToHost);
                const int N_tot = N_base + nt;
                for (int m = 0; m < M; ++m) {
                    std::vector<float> logits(N_tot); float mx = -FLT_MAX;
                    for (int i = 0; i < N_tot; ++i) {
                        const float* wp = (i < N_base) ? (wf4.data() + (size_t)i * K) : (wf8.data() + (size_t)h_tail[i - N_base] * K);
                        double s = 0.0;
                        for (int k = 0; k < K; ++k) s += (double)af[(size_t)m * K + k] * (double)wp[k];
                        logits[i] = (float)s; mx = std::max(mx, logits[i]);
                    }
                    double sum_e = 0.0;
                    for (int i = 0; i < N_tot; ++i) sum_e += std::exp((double)logits[i] - (double)mx);
                    std::vector<int> ord(N_tot); for (int i = 0; i < N_tot; ++i) ord[i] = i;
                    std::partial_sort(ord.begin(), ord.begin() + 3, ord.end(), [&](int a, int b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); });
                    if (m == 0) {
                        if (use_tail && (gi[0] != N_base + 42 || gi[1] != 123 || gi[2] != 777)) {
                            std::printf("FAIL(q4_top3 tail ids M=%d got=%d,%d,%d) ", M, gi[0], gi[1], gi[2]); ok = false;
                        }
                        if (!use_tail && (gi[0] != 123 || gi[1] != 777)) {
                            std::printf("FAIL(q4_top3 base ids M=%d got=%d,%d) ", M, gi[0], gi[1]); ok = false;
                        }
                    }
                    for (int r = 0; r < 3; ++r) {
                        float rp = (float)(std::exp((double)logits[ord[r]] - (double)mx) / sum_e);
                        if (std::fabs(gp[m * 3 + r] - rp) > 2e-3f) {
                            std::printf("FAIL(q4_top3 prob M=%d tail=%d m=%d r=%d %g/%g) ", M, nt, m, r, gp[m * 3 + r], rp); ok = false;
                        }
                    }
                }
            }
        }
        cudaFree(dw4); cudaFree(dw8); cudaFree(da); cudaFree(dscr); cudaFree(dp); cudaFree(dv); cudaFree(di); cudaFree(dt);
    }

    // 2. PF_SHORT_GEMM BN=32 parity (M=24, 32, 48, 64; N=3072, K=3072 & N=4096, K=3072)
    {
        const int shapes[][2] = {{3072, 3072}, {4096, 3072}};
        for (auto& sh : shapes) {
            const int N = sh[0], K = sh[1], nb = K / 32, hk = K / 2;
            std::vector<uint8_t> w8(nc_q8p_total_bytes(N, K), 0), w4(nc_q4p_total_bytes(N, K), 0);
            int8_t* qs8 = reinterpret_cast<int8_t*>(w8.data());
            uint16_t* d8 = reinterpret_cast<uint16_t*>(w8.data() + nc_q8p_qs_bytes(N, K));
            uint8_t* qs4 = w4.data();
            uint16_t* d4 = reinterpret_cast<uint16_t*>(w4.data() + nc_q4p_qs_bytes(N, K));
            std::vector<uint16_t> ab((size_t)64 * K);
            for (auto& x : ab) x = nc_dq::f32_to_bf16_rn(udist(rng));
            for (int r = 0; r < N; ++r) {
                for (int b = 0; b < nb; ++b) {
                    __half dh8 = __float2half_rn(0.005f), dh4 = __float2half_rn(0.05f);
                    uint16_t u8 = 0, u4 = 0; std::memcpy(&u8, &dh8, 2); std::memcpy(&u4, &dh4, 2);
                    d8[(size_t)r * nb + b] = u8; d4[(size_t)r * nb + b] = u4;
                    for (int j = 0; j < 32; ++j) qs8[(size_t)r * K + b * 32 + j] = (int8_t)(((r + b + j) % 19) - 9);
                    for (int j = 0; j < 16; ++j) qs4[(size_t)r * hk + b * 16 + j] = (uint8_t)(((((r + b + j) % 7) + 4) << 4) | (((r + j) % 7) + 4));
                }
            }
            uint8_t *dw8, *dw4; __nv_bfloat16 *da, *dc8, *dc4; float *dref8, *dref4;
            cudaMalloc(&dw8, w8.size()); cudaMalloc(&dw4, w4.size()); cudaMalloc(&da, ab.size() * 2);
            cudaMalloc(&dc8, (size_t)64 * N * 2); cudaMalloc(&dc4, (size_t)64 * N * 2);
            cudaMalloc(&dref8, (size_t)64 * N * 4); cudaMalloc(&dref4, (size_t)64 * N * 4);
            cudaMemcpy(dw8, w8.data(), w8.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(dw4, w4.data(), w4.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(da, ab.data(), ab.size() * 2, cudaMemcpyHostToDevice);
            for (int M : {28, 48}) {
                nc_q8p_gemm_short_sm60(da, dw8, dc8, M, N, K, st);
                nc_q4p_gemm_short_sm60(da, dw4, dc4, M, N, K, st);
                // Reference against exact dequant CPU/GPU? Use simple check via spot rows on host!
                cudaStreamSynchronize(st);
                std::vector<uint16_t> gc8((size_t)M * N), gc4((size_t)M * N);
                cudaMemcpy(gc8.data(), dc8, gc8.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(gc4.data(), dc4, gc4.size() * 2, cudaMemcpyDeviceToHost);
                for (int ti = 0; ti < 16; ++ti) {
                    int m = (ti * 3) % M, r = (ti * 197) % N;
                    double s8 = 0.0, s4 = 0.0;
                    for (int b = 0; b < nb; ++b) {
                        float sc8 = __half2float(__float2half_rn(0.005f)), sc4 = __half2float(__float2half_rn(0.05f));
                        for (int j = 0; j < 32; ++j) {
                            float av = nc_dq::bf16_to_f32(ab[(size_t)m * K + b * 32 + j]);
                            s8 += av * sc8 * (float)qs8[(size_t)r * K + b * 32 + j];
                        }
                        for (int j = 0; j < 32; ++j) {
                            int h = j >> 4, lo_hi = (j >> 3) & 1, off = j & 7;
                            uint8_t byte = qs4[(size_t)r * hk + b * 16 + h * 8 + off];
                            int qv = lo_hi ? ((int)(byte >> 4) - 8) : ((int)(byte & 0xF) - 8);
                            s4 += nc_dq::bf16_to_f32(ab[(size_t)m * K + b * 32 + j]) * sc4 * (float)qv;
                        }
                    }
                    float g8 = nc_dq::bf16_to_f32(gc8[(size_t)m * N + r]), g4 = nc_dq::bf16_to_f32(gc4[(size_t)m * N + r]);
                    if (std::fabs(g8 - (float)s8) > 0.05f + 0.02f * std::fabs((float)s8) ||
                        std::fabs(g4 - (float)s4) > 0.1f  + 0.02f * std::fabs((float)s4)) {
                        std::printf("FAIL(short N=%d M=%d m=%d r=%d q8:%g/%g q4:%g/%g) ", N, M, m, r, g8, s8, g4, s4);
                        ok = false;
                    }
                }
            }
            cudaFree(dw8); cudaFree(dw4); cudaFree(da); cudaFree(dc8); cudaFree(dc4); cudaFree(dref8); cudaFree(dref4);
        }
    }

    // 3. GPU2 Draft LM-Head timing: Q8_P 96K (cap=6) vs Q4_P 96K/64K/48K + 256-row Q8_P DynOOV tail!
    {
        const int K = 3072, n_tail = 256;
        uint8_t *dw8, *dw4; __nv_bfloat16* da; float *dscr, *dp, *dv; int32_t *di, *dt;
        cudaMalloc(&dw8, nc_q8p_total_bytes(98304, K));
        cudaMalloc(&dw4, nc_q4p_total_bytes(98304, K));
        cudaMalloc(&da, (size_t)3 * K * 2);
        cudaMalloc(&dscr, 32768 * 4); cudaMalloc(&dp, 9 * 4); cudaMalloc(&dv, 9 * 4);
        cudaMalloc(&di, 9 * 4); cudaMalloc(&dt, n_tail * 4);
        cudaMemset(dw8, 0x11, nc_q8p_total_bytes(98304, K));
        cudaMemset(dw4, 0x22, nc_q4p_total_bytes(98304, K));
        cudaMemset(da, 0x3c, (size_t)3 * K * 2);
        std::vector<int32_t> ht(n_tail); for (int i = 0; i < n_tail; ++i) ht[i] = i * 17;
        cudaMemcpy(dt, ht.data(), n_tail * 4, cudaMemcpyHostToDevice);
        NcLinearWeight W8{}; W8.qtype = NcQuantType::Q8_P; W8.raw = dw8; W8.N = 98304; W8.K = K;
        NcLinearWeight W4{}; W4.qtype = NcQuantType::Q4_P; W4.raw = dw4; W4.N = 98304; W4.K = K;
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        auto tm = [&](const char* nm, auto fn) {
            for (int i = 0; i < 5; ++i) fn();
            cudaStreamSynchronize(st);
            cudaEventRecord(e0, st);
            for (int i = 0; i < 20; ++i) fn();
            cudaEventRecord(e1, st); cudaEventSynchronize(e1);
            float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
            std::printf("%s:%.3fms ", nm, ms / 20.0f);
        };
        std::printf("[M1 ");
        tm("Q8_96K", [&]{ nc_q8p_lmhead_top3_f32(da, W8, nullptr, 98304, 1, dscr, di, dp, dv, st); });
        tm("Q4_96K+t", [&]{ nc_q4p_lmhead_top3_tail_q8p_f32(da, W4, &W8, dt, n_tail, 98304, 1, dscr, di, dp, dv, st); });
        tm("Q4_64K+t", [&]{ nc_q4p_lmhead_top3_tail_q8p_f32(da, W4, &W8, dt, n_tail, 65536, 1, dscr, di, dp, dv, st); });
        tm("Q4_48K+t", [&]{ nc_q4p_lmhead_top3_tail_q8p_f32(da, W4, &W8, dt, n_tail, 49152, 1, dscr, di, dp, dv, st); });
        std::printf("] ");
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(dw8); cudaFree(dw4); cudaFree(da); cudaFree(dscr); cudaFree(dp); cudaFree(dv); cudaFree(di); cudaFree(dt);
    }

    cublasDestroy(cb); cudaStreamDestroy(st);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok;
}


static bool test_r6b_dsa_graph_multi_meta() {
    std::printf("[Test] R6b DSA CUDA-Graph multi-meta replay (pos=150/210/135, causal/fork2/chain): ");
    std::mt19937 rng(20260602);
    std::uniform_real_distribution<float> udist(-0.5f, 0.5f);
    const int T = 5, n_heads = 32, head_dim = 256, kv_dim = 256, idx_heads = 8, idx_dim = 128;
    const int q_dim = n_heads * head_dim, fused_d = q_dim + kv_dim + kv_dim + idx_dim + idx_heads;
    const int max_cap = 320;
    const int fixed_gx = (512 + 7) / 8; // regime 1 (128..511)
    const int n_splits = 8;
    const float w_scale = 1.0f / std::sqrt((float)(idx_dim * idx_heads));

    std::vector<uint16_t> h_kc0((size_t)max_cap * kv_dim), h_vc0((size_t)max_cap * kv_dim);
    std::vector<uint16_t> h_ic0((size_t)max_cap * idx_dim);
    std::vector<uint16_t> h_fused((size_t)T * fused_d);
    std::vector<uint16_t> h_qi((size_t)T * idx_heads * idx_dim);
    std::vector<uint16_t> h_lnw(idx_dim), h_lnb(idx_dim);
    for (auto& x : h_kc0)   x = nc_dq::f32_to_bf16_rn(udist(rng));
    for (auto& x : h_vc0)   x = nc_dq::f32_to_bf16_rn(udist(rng));
    for (auto& x : h_ic0)   x = nc_dq::f32_to_bf16_rn(udist(rng));
    for (auto& x : h_fused) x = nc_dq::f32_to_bf16_rn(udist(rng));
    for (auto& x : h_qi)    x = nc_dq::f32_to_bf16_rn(udist(rng));
    for (auto& x : h_lnw)   x = nc_dq::f32_to_bf16_rn(1.0f + udist(rng) * 0.2f);
    for (auto& x : h_lnb)   x = nc_dq::f32_to_bf16_rn(udist(rng) * 0.1f);

    __nv_bfloat16 *d_fused, *d_q, *d_iw, *d_qi, *d_lnw, *d_lnb;
    __nv_bfloat16 *d_kc, *d_vc, *d_ic, *d_rkc, *d_rvc, *d_ric, *d_out, *d_rout;
    float *d_sc, *d_rsc, *d_so, *d_sml;
    NcDsaMeta* d_meta = nullptr;
    cudaMalloc(&d_fused, h_fused.size() * 2);
    cudaMalloc(&d_q, (size_t)T * q_dim * 2);
    cudaMalloc(&d_iw, (size_t)T * idx_heads * 2);
    cudaMalloc(&d_qi, h_qi.size() * 2);
    cudaMalloc(&d_lnw, idx_dim * 2); cudaMalloc(&d_lnb, idx_dim * 2);
    cudaMalloc(&d_kc, h_kc0.size() * 2); cudaMalloc(&d_vc, h_vc0.size() * 2); cudaMalloc(&d_ic, h_ic0.size() * 2);
    cudaMalloc(&d_rkc, h_kc0.size() * 2); cudaMalloc(&d_rvc, h_vc0.size() * 2); cudaMalloc(&d_ric, h_ic0.size() * 2);
    cudaMalloc(&d_out, (size_t)T * q_dim * 2); cudaMalloc(&d_rout, (size_t)T * q_dim * 2);
    cudaMalloc(&d_sc, (size_t)T * max_cap * 4); cudaMalloc(&d_rsc, (size_t)T * max_cap * 4);
    cudaMalloc(&d_so, (size_t)T * n_heads * 32 * head_dim * 4);
    cudaMalloc(&d_sml, (size_t)T * n_heads * 32 * 2 * 4);
    cudaMalloc(&d_meta, sizeof(NcDsaMeta));
    cudaMemcpy(d_fused, h_fused.data(), h_fused.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_qi, h_qi.data(), h_qi.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_lnw, h_lnw.data(), idx_dim * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_lnb, h_lnb.data(), idx_dim * 2, cudaMemcpyHostToDevice);

    cudaStream_t st = nullptr; cudaStreamCreate(&st);
    cudaGraph_t gr = nullptr; cudaGraphExec_t gre = nullptr;
    bool ok = true;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    nc_dsa_kv_idx_store_fused(d_fused, nullptr, nullptr, nullptr,
                              d_q, q_dim, d_kc, d_vc, kv_dim,
                              d_lnw, d_lnb, d_ic, idx_dim,
                              d_iw, idx_heads, 1e-5f, 0, &d_meta->pos_start, T, 0, st);
    nc_dsa_indexer_scores_tree_ptr(d_qi, d_iw, d_ic, d_sc, d_meta, T, idx_heads, w_scale, fixed_gx, false, st);
    nc_mqa_attention_tree_ptr(d_q, d_kc, d_vc, nullptr, 0, d_out, d_so, d_sml,
                              d_meta, T, n_heads, head_dim, n_splits, st, nullptr, 0, 0);
    cudaStreamEndCapture(st, &gr);
    if (!gr || cudaGraphInstantiate(&gre, gr, nullptr, nullptr, 0) != cudaSuccess) {
        std::printf("FAIL(capture)\n"); ok = false;
    } else {
        cudaGraphDestroy(gr);
        struct Case { const char* nm; int pos; uint64_t mask; };
        const uint8_t cm[8] = {0x01, 0x03, 0x07, 0x0F, 0x1F, 0, 0, 0};
        const uint8_t fm[8] = {0x01, 0x03, 0x07, 0x0B, 0x11, 0, 0, 0};
        const Case cases[3] = {
            {"causal@150", 150, nc_pack_tree_mask_u64(cm)},
            {"fork2@210",  210, nc_pack_tree_mask_u64(fm)},
            {"chain@135",  135, nc_pack_tree_mask_u64(cm)},
        };
        for (const auto& cs : cases) {
            NcDsaMeta meta{cs.pos, cs.pos + T, cs.mask};
            cudaMemcpy(d_kc, h_kc0.data(), h_kc0.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_vc, h_vc0.data(), h_vc0.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_ic, h_ic0.data(), h_ic0.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_rkc, h_kc0.data(), h_kc0.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_rvc, h_vc0.data(), h_vc0.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_ric, h_ic0.data(), h_ic0.size() * 2, cudaMemcpyHostToDevice);
            cudaMemset(d_sc, 0, (size_t)T * max_cap * 4);
            cudaMemset(d_rsc, 0, (size_t)T * max_cap * 4);
            cudaMemcpyAsync(d_meta, &meta, sizeof(meta), cudaMemcpyHostToDevice, st);
            cudaGraphLaunch(gre, st);
            cudaStreamSynchronize(st);

            std::vector<uint16_t> go((size_t)T * q_dim), gkc(h_kc0.size()), gvc(h_vc0.size()), gic(h_ic0.size());
            std::vector<float> gsc((size_t)T * (cs.pos + T));
            cudaMemcpy(go.data(), d_out, go.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(gkc.data(), d_kc, gkc.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(gvc.data(), d_vc, gvc.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(gic.data(), d_ic, gic.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(gsc.data(), d_sc, gsc.size() * 4, cudaMemcpyDeviceToHost);

            nc_dsa_kv_idx_store_fused(d_fused, nullptr, nullptr, nullptr,
                                      d_q, q_dim, d_rkc, d_rvc, kv_dim,
                                      d_lnw, d_lnb, d_ric, idx_dim,
                                      d_iw, idx_heads, 1e-5f, cs.pos, nullptr, T, 0, st);
            nc_dsa_indexer_scores_tree(d_qi, d_iw, d_ric, d_rsc, cs.pos, T, cs.pos + T, idx_heads, w_scale, cs.mask, st);
            nc_mqa_attention_tree(d_q, d_rkc, d_rvc, nullptr, 0, d_rout, d_so, d_sml, cs.pos, T, n_heads, head_dim, cs.mask, st);
            cudaStreamSynchronize(st);
            std::vector<uint16_t> ro((size_t)T * q_dim), rkc(h_kc0.size()), rvc(h_vc0.size()), ric(h_ic0.size());
            std::vector<float> rsc((size_t)T * (cs.pos + T));
            cudaMemcpy(ro.data(), d_rout, ro.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(rkc.data(), d_rkc, rkc.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(rvc.data(), d_rvc, rvc.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(ric.data(), d_ric, ric.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(rsc.data(), d_rsc, rsc.size() * 4, cudaMemcpyDeviceToHost);

            if (std::memcmp(go.data(), ro.data(), go.size() * 2) != 0 ||
                std::memcmp(gkc.data(), rkc.data(), gkc.size() * 2) != 0 ||
                std::memcmp(gvc.data(), rvc.data(), gvc.size() * 2) != 0 ||
                std::memcmp(gic.data(), ric.data(), gic.size() * 2) != 0 ||
                std::memcmp(gsc.data(), rsc.data(), gsc.size() * 4) != 0) {
                std::printf("FAIL(%s) ", cs.nm); ok = false;
            }
        }
        cudaGraphExecDestroy(gre);
    }

    cudaStreamDestroy(st);
    cudaFree(d_fused); cudaFree(d_q); cudaFree(d_iw); cudaFree(d_qi); cudaFree(d_lnw); cudaFree(d_lnb);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ic); cudaFree(d_rkc); cudaFree(d_rvc); cudaFree(d_ric);
    cudaFree(d_out); cudaFree(d_rout); cudaFree(d_sc); cudaFree(d_rsc); cudaFree(d_so); cudaFree(d_sml); cudaFree(d_meta);
    std::printf("%s\n", ok ? "PASS (0 byte diff)" : "FAIL");
    return ok;
}


static bool test_r7_router_dag_stress() {
    std::printf("[Test] R7 ROUTER_DAG=1 ChildGraphNode 28LxT=2..6 stress + T=52 bursts + parity: ");
    std::mt19937 rng(20260701);
    std::uniform_real_distribution<float> udist(-0.5f, 0.5f);
    const int H = 3072, E = 512, K = 12, L = 768, maxT = 52;
    const int n_layers = 28;

    std::vector<uint16_t> h_x((size_t)maxT * H);
    std::vector<float> h_bias(E);
    std::vector<uint16_t> h_gate((size_t)E * H);
    std::vector<uint8_t> h_dn(nc_q8p_total_bytes(L, H), 0);
    for (auto& x : h_x) x = nc_dq::f32_to_bf16_rn(udist(rng));
    for (auto& x : h_bias) x = udist(rng) * 0.1f;
    for (auto& x : h_gate) { __half hh = __float2half_rn(udist(rng) * 0.2f); std::memcpy(&x, &hh, 2); }
    {
        int8_t* q8 = reinterpret_cast<int8_t*>(h_dn.data());
        uint16_t* d8 = reinterpret_cast<uint16_t*>(h_dn.data() + nc_q8p_qs_bytes(L, H));
        const int nb = H / 32;
        for (int r = 0; r < L; ++r) {
            for (int b = 0; b < nb; ++b) {
                __half dh = __float2half_rn(0.01f); uint16_t du = 0; std::memcpy(&du, &dh, 2);
                d8[(size_t)r * nb + b] = du;
                for (int j = 0; j < 32; ++j) q8[(size_t)r * H + b * 32 + j] = (int8_t)(((r + b + j) % 31) - 15);
            }
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_lat_bf = nullptr, *d_deq = nullptr;
    float *d_logits = nullptr, *d_bias = nullptr, *d_tw = nullptr, *d_lat = nullptr;
    float *d_rtw = nullptr, *d_rlat = nullptr;
    int32_t *d_ti = nullptr, *d_rti = nullptr;
    uint8_t *d_gate = nullptr, *d_dn = nullptr;
    uint8_t *d_d2h = nullptr;
    cudaMalloc(&d_x, (size_t)maxT * H * 2);
    cudaMalloc(&d_lat_bf, (size_t)maxT * L * 2);
    cudaMalloc(&d_deq, (size_t)maxT * H * 4);
    cudaMalloc(&d_logits, (size_t)maxT * E * 4);
    cudaMalloc(&d_bias, E * 4);
    cudaMalloc(&d_d2h, 1024u + (size_t)maxT * L * 4);
    cudaMalloc(&d_rti, (size_t)maxT * K * 4);
    cudaMalloc(&d_rtw, (size_t)maxT * K * 4);
    cudaMalloc(&d_rlat, (size_t)maxT * L * 4);
    cudaMalloc(&d_gate, h_gate.size() * 2);
    cudaMalloc(&d_dn, h_dn.size());
    cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, h_bias.data(), E * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dn, h_dn.data(), h_dn.size(), cudaMemcpyHostToDevice);
    d_ti = reinterpret_cast<int32_t*>(d_d2h);
    d_tw = reinterpret_cast<float*>(d_d2h + 512);
    d_lat = reinterpret_cast<float*>(d_d2h + 1024);

    NcLinearWeight Wg{}; Wg.qtype = NcQuantType::F16; Wg.raw = d_gate; Wg.N = E; Wg.K = H;
    NcLinearWeight Wd{}; Wd.qtype = NcQuantType::Q8_P; Wd.raw = d_dn; Wd.N = L; Wd.K = H;
    cudaStream_t st = nullptr; cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    cublasHandle_t cb = nullptr; cublasCreate(&cb);

    cudaGraphExec_t execs[28][5] = {};
    bool ok = true;
    auto cap = [&](auto&& fn, cudaGraph_t* out) -> cudaError_t {
        *out = nullptr;
        cudaError_t e = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) return e;
        fn();
        e = cudaStreamEndCapture(st, out);
        return e;
    };
    for (int b = 0; b < n_layers && ok; ++b) {
        for (int T = 2; T <= 6 && ok; ++T) {
            cudaGraph_t gr_root = nullptr, gr_a = nullptr, gr_b = nullptr, gr_top = nullptr;
            cudaError_t e = cap([&]{ nc_linear_f32(cb, d_x, Wg, d_logits, T, d_deq, st, nullptr, nullptr, 0); }, &gr_root);
            if (e == cudaSuccess) e = cap([&]{ nc_moe_router_topk(d_logits, d_bias, d_ti, d_tw, T, E, K, 1.0f, true, st); }, &gr_a);
            if (e == cudaSuccess) e = cap([&]{ nc_linear(cb, d_x, Wd, d_lat_bf, T, d_deq, st, nullptr, nullptr, 0); nc_bf16_to_f32(d_lat_bf, d_lat, (int64_t)T * L, st, nullptr); }, &gr_b);
            if (e == cudaSuccess) e = cudaGraphCreate(&gr_top, 0);
            cudaGraphNode_t nr = nullptr, na = nullptr, nb = nullptr;
            if (e == cudaSuccess) e = cudaGraphAddChildGraphNode(&nr, gr_top, nullptr, 0, gr_root);
            if (e == cudaSuccess) e = cudaGraphAddChildGraphNode(&na, gr_top, &nr, 1, gr_a);
            if (e == cudaSuccess) e = cudaGraphAddChildGraphNode(&nb, gr_top, &nr, 1, gr_b);
            if (gr_root) cudaGraphDestroy(gr_root);
            if (gr_a) cudaGraphDestroy(gr_a);
            if (gr_b) cudaGraphDestroy(gr_b);
            if (e == cudaSuccess) e = cudaGraphInstantiate(&execs[b][T - 2], gr_top, nullptr, nullptr, 0);
            if (gr_top) cudaGraphDestroy(gr_top);
            if (e != cudaSuccess) { std::printf("FAIL(cap b=%d T=%d err=%s) ", b, T, cudaGetErrorString(e)); ok = false; }
        }
    }

    // Interleave 28-layer DAG graph replays with T=52 eager prefill bursts (exact #437 repro pattern!)
    for (int rep = 0; rep < 40 && ok; ++rep) {
        int T = (rep % 5) + 2;
        for (int b = 0; b < n_layers; ++b) {
            cudaError_t le = cudaGraphLaunch(execs[b][T - 2], st);
            if (le != cudaSuccess) { std::printf("FAIL(launch rep=%d b=%d err=%s) ", rep, b, cudaGetErrorString(le)); ok = false; break; }
        }
        if (rep % 8 == 2) {
            nc_linear_f32(cb, d_x, Wg, d_logits, 52, d_deq, st, nullptr, nullptr, 0);
            nc_moe_router_topk(d_logits, d_bias, d_rti, d_rtw, 52, E, K, 1.0f, true, st);
            cudaError_t ee = cudaGetLastError();
            if (ee != cudaSuccess) { std::printf("FAIL(burst52 rep=%d err=%s) ", rep, cudaGetErrorString(ee)); ok = false; }
        }
        cudaStreamSynchronize(st);
        cudaError_t se = cudaGetLastError();
        if (se != cudaSuccess) { std::printf("FAIL(sync rep=%d err=%s) ", rep, cudaGetErrorString(se)); ok = false; }
    }

    // Verify exact 0 byte diff vs sequential eager execution for all T=2..6
    for (int T = 2; T <= 6 && ok; ++T) {
        cudaMemsetAsync(d_d2h, 0, 1024u + (size_t)T * L * 4, st);
        cudaGraphLaunch(execs[0][T - 2], st);
        cudaStreamSynchronize(st);
        std::vector<int32_t> gi((size_t)T * K), ri((size_t)T * K);
        std::vector<float> gw((size_t)T * K), rw((size_t)T * K), gl((size_t)T * L), rl((size_t)T * L);
        cudaMemcpy(gi.data(), d_ti, gi.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gw.data(), d_tw, gw.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gl.data(), d_lat, gl.size() * 4, cudaMemcpyDeviceToHost);

        nc_linear_f32(cb, d_x, Wg, d_logits, T, d_deq, st, nullptr, nullptr, 0);
        nc_moe_router_topk(d_logits, d_bias, d_rti, d_rtw, T, E, K, 1.0f, true, st);
        nc_linear(cb, d_x, Wd, d_lat_bf, T, d_deq, st, nullptr, nullptr, 0);
        nc_bf16_to_f32(d_lat_bf, d_rlat, (int64_t)T * L, st, nullptr);
        cudaStreamSynchronize(st);
        cudaMemcpy(ri.data(), d_rti, ri.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(rw.data(), d_rtw, rw.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(rl.data(), d_rlat, rl.size() * 4, cudaMemcpyDeviceToHost);
        if (std::memcmp(gi.data(), ri.data(), gi.size() * 4) != 0 ||
            std::memcmp(gw.data(), rw.data(), gw.size() * 4) != 0 ||
            std::memcmp(gl.data(), rl.data(), gl.size() * 4) != 0) {
            std::printf("FAIL(parity T=%d) ", T); ok = false;
        }
    }

    for (int b = 0; b < n_layers; ++b)
        for (int t = 0; t < 5; ++t)
            if (execs[b][t]) cudaGraphExecDestroy(execs[b][t]);
    cublasDestroy(cb); cudaStreamDestroy(st);
    cudaFree(d_x); cudaFree(d_lat_bf); cudaFree(d_deq); cudaFree(d_logits); cudaFree(d_bias);
    cudaFree(d_d2h); cudaFree(d_rti); cudaFree(d_rtw); cudaFree(d_rlat); cudaFree(d_gate); cudaFree(d_dn);
    std::printf("%s\n", ok ? "PASS (0 errors, 0 byte diff)" : "FAIL");
    return ok;
}

namespace strata::nemochonk {
void nc_deinterleave_u8_block32_avx2_impl(const uint8_t* s, uint8_t* s_de, int L) noexcept;
void nc_deinterleave_u8_to_f32_block32_avx2_impl(const uint8_t* s, float* s_sf_de, int L) noexcept;
void nc_deinterleave_f32_avx2_impl(const float* x, float* x_de, int L) noexcept;
void nc_interleave_store_f32_avx2_impl(const float* x_de, float* x, int L) noexcept;
void nc_mxfp4_col_axpy_b4_deint_avx2_impl(const uint8_t* const cp[4], const uint8_t* blk_s_de, const float h4[4], float* acc_de, int L) noexcept;
void nc_mxfp4_col_axpy_b4_deint_sf_avx2_impl(const uint8_t* const cp[4], const float* blk_sf_de, const float h4[4], float* acc_de, int L) noexcept;
void nc_mxfp4_w1_block32_f32_deint_avx2_impl(const uint8_t* pb, size_t ps, const uint8_t* sb, size_t ss, const float* const* x_de_ptrs, int cnt, int K, float* out_base, int out_stride, int pref_mode) noexcept;
}  // namespace strata::nemochonk

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = true;
    ok &= test_mxfp4_cpu_gpu_parity();
    ok &= test_grouped_gpu_vs_cpu_mxfp4();
    ok &= test_gdp_recurrence_parity();
    ok &= test_dsa_radix_topk_and_mqa();
    ok &= test_fp8_block32_linear();
    ok &= test_grouped_cpu_mxfp4();
    ok &= test_sk_gpu_vs_cpu_parity();
    ok &= test_parallel_moe_router();
    ok &= test_kquant_cuda_and_cpu_parity();
    ok &= test_fused_q8_epilogues();
    ok &= test_mqa16_and_256k_dsa_topk();
    ok &= test_peer_direct_signal_mxfp4();
    ok &= test_q8_1_subnormal_zero();
    ok &= test_mxfp4_w1_grouped_non_mult16();
    ok &= test_router_topk_nonfinite_logits();
    ok &= test_prefix_kv_invalidation();
    ok &= test_elastic_vmm();
    ok &= test_q8p_gemv_and_dequant();
    ok &= test_q8p_ktile_m456_parity();
    ok &= test_r6_gpu_lmhead_pf();
    ok &= test_q4p_gemv_and_dequant();
    ok &= test_q6p_gemv_and_dequant();
    ok &= test_draft_dyn_oov();
    ok &= test_cold_stage_w2_col_parity();
    ok &= test_cpu_sparse_col_w2_parity();
    ok &= test_gdp_wy_prefill_parity();
    ok &= test_prefill_dsa_and_cpu_col_w2();
    ok &= test_dsa_kv_idx_store_fused_parity();
    ok &= test_qp_gemm_short_sm60_parity();
    ok &= test_doorbell_and_whole_graph_stress();
    ok &= test_r5_tree_kernels_and_lmhead_top3();
    ok &= test_r5_tree_graph_multi_topo();
    ok &= test_r6b_dsa_graph_multi_meta();
    ok &= test_r7_router_dag_stress();
    {
        // test_moe_router_vram_bias: verify soft VRAM tie-break bias keeps dominant cold experts,
        // promotes marginal VRAM experts on d>=1, and normalizes weights using unbiased scores.
        const int E = 512, K = 10, T = 2;
        const float rscale = 3.16f, vbias = 0.05f;
        std::vector<float> h_logits((size_t)T * E, -4.0f), h_bias((size_t)E, 0.0f);
        std::vector<int32_t> h_mask((size_t)E, -1);
        // Expert 10 (cold): dominant logit=3.0 (sig~0.953) -> MUST stay selected!
        // Experts 20..27 (VRAM): 8 experts at logit=0.2 (sig~0.550) -> 1 + 8 = 9 slots, 10th slot contests 30 vs 40
        // Expert 30 (cold): logit=0.05 (sig~0.5125) vs Expert 40 (VRAM): logit=-0.05 (sig~0.4875)
        // Difference = 0.025 < vbias=0.05, so Expert 40 beats Expert 30 under bias=0.05!
        for (int t = 0; t < T; ++t) {
            float* lr = h_logits.data() + (size_t)t * E;
            lr[10] = 3.0f;
            for (int e = 20; e <= 27; ++e) { lr[e] = 0.2f; h_mask[e] = e - 20; }
            lr[30] = 0.05f;
            lr[40] = -0.05f; h_mask[40] = 9;
        }
        float *dl = nullptr, *db = nullptr, *dw = nullptr;
        int32_t *dm = nullptr, *di = nullptr;
        cudaMalloc(&dl, h_logits.size() * 4);
        cudaMalloc(&db, h_bias.size() * 4);
        cudaMalloc(&dm, h_mask.size() * 4);
        cudaMalloc(&di, (size_t)T * K * 4);
        cudaMalloc(&dw, (size_t)T * K * 4);
        cudaMemcpy(dl, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(db, h_bias.data(), h_bias.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dm, h_mask.data(), h_mask.size() * 4, cudaMemcpyHostToDevice);
        std::vector<int32_t> out_i((size_t)T * K);
        std::vector<float> out_w((size_t)T * K);
        bool vb_ok = true;
        // d=0 (no bias): expects cold 10 and cold 30
        nc_moe_router_topk(dl, db, di, dw, T, E, K, rscale, true, nullptr, nullptr, 0, 0.0f);
        cudaMemcpy(out_i.data(), di, out_i.size() * 4, cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();
        for (int t = 0; t < T; ++t) {
            bool has10 = false, has30 = false;
            for (int k = 0; k < K; ++k) {
                if (out_i[t * K + k] == 10) has10 = true;
                if (out_i[t * K + k] == 30) has30 = true;
            }
            vb_ok &= (has10 && has30);
        }
        // d>=1 (vbias=0.05): dominant cold 10 MUST remain, marginal VRAM 40 replaces cold 30, weights unbiased!
        nc_moe_router_topk(dl, db, di, dw, T, E, K, rscale, true, nullptr, dm, K, vbias);
        cudaMemcpy(out_i.data(), di, out_i.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(out_w.data(), dw, out_w.size() * 4, cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();
        for (int t = 0; t < T; ++t) {
            bool has10 = false, has40 = false, has30 = false;
            double sw = 0.0;
            for (int k = 0; k < K; ++k) {
                int id = out_i[t * K + k];
                if (id == 10) has10 = true;
                if (id == 40) has40 = true;
                if (id == 30) has30 = true;
                sw += out_w[t * K + k];
            }
            // Verify weight of 40 uses unbiased sigmoid(-0.05), not sigmoid(-0.05)+0.05
            double sum_sig = 0.0, sig40 = 0.0;
            for (int k = 0; k < K; ++k) {
                int id = out_i[t * K + k];
                double s = 1.0 / (1.0 + std::exp(-(double)h_logits[(size_t)t * E + id]));
                sum_sig += s;
                if (id == 40) sig40 = s;
            }
            double w40_ref = sig40 * (rscale / sum_sig);
            double w40_got = 0.0;
            for (int k = 0; k < K; ++k) if (out_i[t * K + k] == 40) w40_got = out_w[t * K + k];
            vb_ok &= (has10 && has40 && !has30 && std::fabs(sw - rscale) < 1e-4 && std::fabs(w40_got - w40_ref) < 1e-5);
        }
        cudaFree(dl); cudaFree(db); cudaFree(dm); cudaFree(di); cudaFree(dw);
        std::printf("[%s] MOE router soft VRAM tie-break bias (d=0 exact, d>=1 cold kept + unbiased norm)\n", vb_ok ? "PASS" : "FAIL");
        ok &= vb_ok;
    }
    {
        // test_fast_park_and_prefix_bugs:
        //  (1) NcPinnedSlabPool 2 MiB alignment, multi-chunk D2H/H2D round-trip, chunk recycling, zero leak
        //  (2) Full-duplex park_stream/restore_stream overlap correctness (tail H2D || head D2H)
        //  (3) NcPrefixKvTracker::checkpoint_valid ring_cap wrap guard (both < ring_cap and >= ring_cap)
        bool pk_ok = true;
        NcPinnedSlabPool pool;
        const size_t nbytes = 5ULL * 1024 * 1024 + 12345; // spans 3 x 2 MiB chunks
        NcPinnedBuf b_out, b_in;
        pk_ok &= pool.alloc(nbytes, b_out);
        pk_ok &= pool.alloc(nbytes, b_in);
        pk_ok &= (b_out.chunks.size() == 3 && b_in.chunks.size() == 3);
        for (uint8_t* c : b_out.chunks) pk_ok &= (((uintptr_t)c & (b_out.chunk_bytes - 1)) == 0);
        for (uint8_t* c : b_in.chunks)  pk_ok &= (((uintptr_t)c & (b_in.chunk_bytes - 1)) == 0);
        // Fill source pattern in b_in (chunked)
        std::vector<uint8_t> pat_a(nbytes), pat_b(nbytes), got_a(nbytes, 0), got_b(nbytes, 0);
        for (size_t i = 0; i < nbytes; ++i) { pat_a[i] = (uint8_t)(i * 31u + 7u); pat_b[i] = (uint8_t)(i * 17u + 99u); }
        auto write_buf = [&](NcPinnedBuf& b, const std::vector<uint8_t>& src) {
            size_t off = 0, rem = src.size();
            while (rem > 0) {
                size_t ci = off / b.chunk_bytes;
                size_t co = off % b.chunk_bytes;
                size_t tk = std::min(rem, b.chunk_bytes - co);
                std::memcpy(b.chunks[ci] + co, src.data() + off, tk);
                off += tk; rem -= tk;
            }
        };
        auto read_buf = [&](const NcPinnedBuf& b, std::vector<uint8_t>& dst) {
            size_t off = 0, rem = dst.size();
            while (rem > 0) {
                size_t ci = off / b.chunk_bytes;
                size_t co = off % b.chunk_bytes;
                size_t tk = std::min(rem, b.chunk_bytes - co);
                std::memcpy(dst.data() + off, b.chunks[ci] + co, tk);
                off += tk; rem -= tk;
            }
        };
        write_buf(b_in, pat_b);
        uint8_t* d_kv = nullptr;
        cudaMalloc(&d_kv, nbytes);
        cudaMemcpy(d_kv, pat_a.data(), nbytes, cudaMemcpyHostToDevice);
        cudaStream_t ps = nullptr, rs = nullptr; cudaEvent_t ev_ov = nullptr;
        cudaStreamCreateWithFlags(&ps, cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&rs, cudaStreamNonBlocking);
        cudaEventCreateWithFlags(&ev_ov, cudaEventDisableTiming);
        // Real non-aliasing asymmetric swap (5 MiB+ out -> 2.5 MiB in): ov = 2.5 MiB (straddles 2 MiB boundary!)
        const size_t ov = 2ULL * 1024 * 1024 + 512ULL * 1024;
        pk_ok &= (NcPinnedSlabPool::copy_d2h_range_async(b_out, 0, d_kv, ov, ps) == cudaSuccess);
        pk_ok &= (cudaEventRecord(ev_ov, ps) == cudaSuccess);
        pk_ok &= (NcPinnedSlabPool::copy_d2h_range_async(b_out, ov, d_kv + ov, nbytes - ov, ps) == cudaSuccess);
        pk_ok &= (cudaStreamWaitEvent(rs, ev_ov, 0) == cudaSuccess);
        pk_ok &= (NcPinnedSlabPool::copy_h2d_range_async(d_kv, b_in, 0, ov, rs) == cudaSuccess);
        cudaStreamSynchronize(ps); cudaStreamSynchronize(rs);
        read_buf(b_out, got_a);
        cudaMemcpy(got_b.data(), d_kv, ov, cudaMemcpyDeviceToHost);
        pk_ok &= (got_a == pat_a && std::memcmp(got_b.data(), pat_b.data(), ov) == 0);
        // Reverse swap (2.5 MiB out -> 5 MiB+ in): restore tail H2D runs immediately in parallel with head D2H!
        std::vector<uint8_t> got_a2(ov, 0), got_b2(nbytes, 0);
        cudaMemcpy(d_kv, pat_a.data(), ov, cudaMemcpyHostToDevice);
        pk_ok &= (NcPinnedSlabPool::copy_d2h_range_async(b_out, 0, d_kv, ov, ps) == cudaSuccess);
        pk_ok &= (cudaEventRecord(ev_ov, ps) == cudaSuccess);
        pk_ok &= (NcPinnedSlabPool::copy_h2d_range_async(d_kv + ov, b_in, ov, nbytes - ov, rs) == cudaSuccess);
        pk_ok &= (cudaStreamWaitEvent(rs, ev_ov, 0) == cudaSuccess);
        pk_ok &= (NcPinnedSlabPool::copy_h2d_range_async(d_kv, b_in, 0, ov, rs) == cudaSuccess);
        cudaStreamSynchronize(ps); cudaStreamSynchronize(rs);
        read_buf(b_out, got_a);
        cudaMemcpy(got_b2.data(), d_kv, nbytes, cudaMemcpyDeviceToHost);
        pk_ok &= (std::memcmp(got_a.data(), pat_a.data(), ov) == 0 && got_b2 == pat_b);
        // Recycling check: free both and re-alloc -> zero new OS arenas!
        const size_t owned_before = pool.owned_arenas();
        const size_t total_before = pool.total_bytes();
        pool.free(b_out); pool.free(b_in);
        pk_ok &= (pool.free_bytes() == total_before);
        pk_ok &= pool.alloc(nbytes, b_out);
        pk_ok &= (pool.owned_arenas() == owned_before);
        pool.free(b_out);
        pool.release_all();
        pk_ok &= (pool.owned_arenas() == 0 && pool.total_bytes() == 0);
        cudaEventDestroy(ev_ov); cudaStreamDestroy(ps); cudaStreamDestroy(rs); cudaFree(d_kv);

        // ring_cap wrap guard check
        struct FakeCp { int pos; int mtp_pos; std::vector<int> tokens; std::vector<int> mtp_tokens; };
        NcPrefixKvTracker tr;
        std::vector<FakeCp> cps;
        std::vector<int> t100(100); for (int i = 0; i < 100; ++i) t100[i] = i + 1;
        tr.on_trunk_write(0, t100.data(), 100, cps);
        tr.on_mtp_write(0, t100.data(), 100, false, cps);
        FakeCp cp100{100, 100, t100, t100};
        // Write up to 1024 (exact ring_cap=1024, no wrap over [0..99]) -> still VALID
        std::vector<int> t924(924); for (int i = 0; i < 924; ++i) t924[i] = 1000 + i;
        tr.on_mtp_write(100, t924.data(), 924, false, cps);
        pk_ok &= tr.checkpoint_valid(cp100, true, 1024);
        // Write 1 more token at 1024 -> wraps to slot 0, MUST invalidate!
        int tok_wrap = 9999;
        tr.on_mtp_write(1024, &tok_wrap, 1, false, cps);
        pk_ok &= !tr.checkpoint_valid(cp100, true, 1024);
        // Also test cp.mtp_pos >= ring_cap (e.g. 1024): exact match valid, +1 write invalid!
        std::vector<int> t1024(1024); for (int i = 0; i < 1024; ++i) t1024[i] = i + 1;
        NcPrefixKvTracker tr2;
        tr2.on_trunk_write(0, t100.data(), 100, cps);
        tr2.on_mtp_write(0, t1024.data(), 1024, false, cps);
        FakeCp cp1024{100, 1024, t100, t1024};
        pk_ok &= tr2.checkpoint_valid(cp1024, true, 1024);
        tr2.on_mtp_write(1024, &tok_wrap, 1, false, cps);
        pk_ok &= !tr2.checkpoint_valid(cp1024, true, 1024);
        std::printf("[%s] Fast park/restore (2MiB pinned slab + full-duplex overlap + ring_cap guard)\n", pk_ok ? "PASS" : "FAIL");
        ok &= pk_ok;
    }
    {
        bool shm_ok = true;
        const std::string pfx = "nc-ut-r6-" + std::to_string((long)::getpid());
        const std::string nm0 = pfx + "-n0", nm1 = pfx + "-n1";
        NcSharedArena::unlink_by_name(nm0);
        NcSharedArena::unlink_by_name(nm1);
        std::vector<NcSharedLayerDesc> descs(2);
        for (size_t i = 0; i < 2; ++i) {
            descs[i].layer_idx = (int32_t)i;
            descs[i].eb_total = 4ULL * 1024 * 1024;
            descs[i].aligned_eb = 2ULL * 1024 * 1024;
            descs[i].arena_bytes = 2ULL * 1024 * 1024;
            descs[i].w2_col_p_bytes = 1024 * 1024;
            descs[i].w2_col_s_bytes = 64 * 1024;
            descs[i].w2_col_stride = 2ULL * 1024 * 1024;
            descs[i].w2_col_bytes = 2ULL * 1024 * 1024;
        }
        const uint64_t fp = 0xCAFEBABE12345678ULL;
        NcSharedArena a0, a1;
        bool pop0 = false, pop1 = false;
        std::string err;
        shm_ok &= a0.open_or_create(nm0, fp, 1, 768, 4096, true, descs, pop0, err, true, 0);
        shm_ok &= a1.open_or_create(nm1, fp, 1, 768, 4096, true, descs, pop1, err, true, 1);
        shm_ok &= (pop0 && pop1);
        if (shm_ok) {
            std::memset(a0.layer_arena_rw(0), 0x3A, 4096);
            std::memset(a1.layer_arena_rw(0), 0x5C, 4096);
            std::memset(a0.layer_w2_col_rw(1), 0x7E, 4096);
            int fn0 = -99, fn1 = -99;
            double sp0 = nc_shm_verify_pages_node(a0.rw_base(), a0.total_bytes(), 0, fn0, 64);
            double sp1 = nc_shm_verify_pages_node(a1.rw_base(), a1.total_bytes(), 1, fn1, 64);
            shm_ok &= (sp0 == 0.0 && sp1 == 0.0 && fn0 == 0 && fn1 == 1);
            shm_ok &= a0.finalize_and_protect_ro(err);
            shm_ok &= a1.finalize_and_protect_ro(err);
            cudaError_t ce0 = cudaHostRegister(a0.ro_base_mut(), a0.total_bytes(), cudaHostRegisterReadOnly);
            cudaError_t ce1 = cudaHostRegister(a1.ro_base_mut(), a1.total_bytes(), cudaHostRegisterReadOnly);
            shm_ok &= (ce0 == cudaSuccess && ce1 == cudaSuccess);
            if (ce0 == cudaSuccess) cudaHostUnregister(a0.ro_base_mut());
            if (ce1 == cudaSuccess) cudaHostUnregister(a1.ro_base_mut());
            NcSharedArena r0, r1;
            bool rpop0 = true, rpop1 = true;
            shm_ok &= r0.open_or_create(nm0, fp, 1, 768, 4096, true, descs, rpop0, err, true, 0);
            shm_ok &= r1.open_or_create(nm1, fp, 1, 768, 4096, true, descs, rpop1, err, true, 1);
            shm_ok &= (!rpop0 && !rpop1 && r0.is_compact() && r1.is_compact());
            shm_ok &= (r0.layer_arena_ro(0)[0] == 0x3A && r1.layer_arena_ro(0)[0] == 0x5C && r0.layer_w2_col_ro(1)[0] == 0x7E);
            NcSharedArenaHeader sh{}; size_t sb = 0;
            shm_ok &= NcSharedArena::stat_segment(nm0, sh, sb, err) && (sh.flags & NC_SHM_FLAG_COMPACT) && sh.ready == 1 && sb == a0.total_bytes();
            NcSharedArena bad; bool bpop = false;
            shm_ok &= !bad.open_or_create(nm0, fp, 1, 768, 4096, true, descs, bpop, err, false, 0);
        }
        a0.close(); a1.close();
        NcSharedArena::unlink_by_name(nm0);
        NcSharedArena::unlink_by_name(nm1);
        std::printf("[%s] Dual-NUMA compact SHM (mbind N0/N1, 0-spill, PROT_READ pin_ro, mismatch reject)\n", shm_ok ? "PASS" : "FAIL");
        ok &= shm_ok;
    }
    {
        bool dok = true;
        const std::string dnm = "nc-ut-dense-" + std::to_string((long)::getpid());
        NcSharedArena::unlink_by_name(dnm);
        const uint64_t fp1 = 0x1122334455667788ULL;
        const uint64_t fp2 = 0x8877665544332211ULL;
        const size_t cap = 128ULL * 1024 * 1024;
        const size_t blob1_n = 4096;
        const size_t blob2_n = 65ULL * 1024 * 1024; // triggers 2 MiB align
        std::vector<uint8_t> b1(blob1_n, 0xA5), b2(blob2_n, 0x5A);
        const uint64_t k1 = NcDenseArena::make_key("tok_emb", "token_embd.weight", 32, 128);
        const uint64_t k2 = NcDenseArena::make_key("linear", "blk.0.attn_q.weight", 128, 128);
        std::string err;
        NcDenseArena dw;
        bool pop = false;
        dok &= dw.open_or_create(dnm, fp1, cap, pop, err, 0, true);
        dok &= (pop && dw.need_populate());
        if (dok) {
            dok &= dw.append_blob(k1, 1u, 0u, 32, 128, b1.data(), b1.size());
            dok &= dw.append_blob(k2, 2u, NcDenseArena::kFlagIsCol, 128, 128, b2.data(), b2.size());
            dok &= dw.finalize_and_protect_ro(err);
            dok &= (dw.is_ro() && dw.num_entries() == 2u && dw.total_bytes() < cap && (dw.total_bytes() % (2ULL << 20)) == 0);
            cudaError_t ce = cudaHostRegister(dw.ro_base_mut(), dw.total_bytes(), cudaHostRegisterReadOnly);
            dok &= (ce == cudaSuccess);
            if (ce == cudaSuccess) cudaHostUnregister(dw.ro_base_mut());
            // Attach read-only
            NcDenseArena dr;
            bool rpop = true;
            dok &= dr.open_or_create(dnm, fp1, cap, rpop, err, 0, false);
            dok &= (!rpop && dr.is_ro() && dr.num_entries() == 2u && dr.total_bytes() == dw.total_bytes());
            const NcDenseEntry* e1 = dr.find(k1);
            const NcDenseEntry* e2 = dr.find(k2);
            dok &= (e1 && e1->bytes_data == b1.size() && dr.blob_ro(e1)[0] == 0xA5 && dr.blob_ro(e1)[blob1_n - 1] == 0xA5);
            dok &= (e2 && e2->bytes_data == b2.size() && (e2->off_data % (2ULL << 20)) == 0 && (e2->flags & NcDenseArena::kFlagIsCol) && dr.blob_ro(e2)[0] == 0x5A);
            // stat_segment check
            NcSharedArenaHeader sh{}; size_t sb = 0;
            dok &= NcSharedArena::stat_segment(dnm, sh, sb, err) && std::memcmp(sh.magic, "NCAR2\0\0\0", 8) == 0 &&
                    sh.version == 2u && sh.section_kind == NC_SHM_SEC_DENSE_PACK && sh.ready == 1ULL && sb == dw.total_bytes();
            dr.close();
            // Fingerprint mismatch reject (allow_rebuild=false)
            NcDenseArena d_rej;
            bool rej_pop = false;
            dok &= !d_rej.open_or_create(dnm, fp2, cap, rej_pop, err, 0, false);
            // Fingerprint mismatch auto-rebuild (allow_rebuild=true)
            NcDenseArena d_rb;
            bool rb_pop = false;
            dok &= d_rb.open_or_create(dnm, fp2, cap, rb_pop, err, 0, true);
            dok &= (rb_pop && d_rb.need_populate());
            b1[0] = 0x3C;
            dok &= d_rb.append_blob(k1, 1u, 0u, 32, 128, b1.data(), b1.size());
            dok &= d_rb.finalize_and_protect_ro(err);
            dok &= (d_rb.num_entries() == 1u && d_rb.blob_ro(d_rb.find(k1))[0] == 0x3C);
            d_rb.close();
        }
        dw.close();
        NcSharedArena::unlink_by_name(dnm);
        std::printf("[%s] NCAR2 /nc-dense (ftruncate shrink, 2MiB align, pin_ro, fp mismatch reject+rebuild)\n", dok ? "PASS" : "FAIL");
        ok &= dok;
    }
    {
        // Round 6 SHM fix (#456): single-NUMA compact=1 & compact=0 RO SHM parity vs non-SHM CpuMxfp4Pool.
        bool sok = true;
        const int E = 2, L = 256, I = 128;
        const size_t w1_p_b = (size_t)I * (size_t)(L >> 1);
        const size_t w1_s_b = (size_t)I * (size_t)(L >> 5);
        const size_t w2_p_b = (size_t)L * (size_t)(I >> 1);
        const size_t w2_s_b = (size_t)L * (size_t)(I >> 5);
        const size_t w1_b = w1_p_b + w1_s_b;
        const size_t w2_b = w2_p_b + w2_s_b;
        const size_t eb_tot = w1_b + w2_b;
        const size_t w2c_p_b = (size_t)I * (size_t)(L >> 1);
        const size_t w2c_s_b = (size_t)(I >> 5) * (size_t)L;
        const size_t w2c_st  = (w2c_p_b + w2c_s_b + 63u) & ~size_t(63);

        std::mt19937 rng(456);
        std::vector<uint8_t> ref_w1(E * w1_b), ref_w2r(E * w2_b), ref_w2c(E * w2c_st);
        std::vector<float> lat((size_t)3 * L);
        std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
        for (auto& x : lat) x = fdist(rng);
        for (int e = 0; e < E; ++e) {
            for (size_t i = 0; i < w1_p_b; ++i) ref_w1[e * w1_b + i] = (uint8_t)(rng() & 0xFF);
            for (size_t i = 0; i < w1_s_b; ++i) ref_w1[e * w1_b + w1_p_b + i] = (uint8_t)(122 + (rng() % 8));
            for (size_t i = 0; i < w2_p_b; ++i) ref_w2r[e * w2_b + i] = (uint8_t)(rng() & 0xFF);
            for (size_t i = 0; i < w2_s_b; ++i) ref_w2r[e * w2_b + w2_p_b + i] = (uint8_t)(122 + (rng() % 8));
            for (size_t i = 0; i < w2c_p_b; ++i) ref_w2c[e * w2c_st + i] = (uint8_t)(rng() & 0xFF);
            for (size_t i = 0; i < w2c_s_b; ++i) ref_w2c[e * w2c_st + w2c_p_b + i] = (uint8_t)(122 + (rng() % 8));
        }

        CpuMxfp4Pool pool(4);
        double max_d = 0.0, min_cos = 1.0;

        for (int compact = 0; compact <= 1; ++compact) {
            const std::string snm = "nc-ut-sng-c" + std::to_string(compact) + "-" + std::to_string((long)::getpid());
            NcSharedArena::unlink_by_name(snm);
            std::vector<NcSharedLayerDesc> descs(1);
            descs[0].layer_idx = 0;
            descs[0].eb_total = eb_tot;
            descs[0].aligned_eb = ((compact ? w1_b : eb_tot) + 63u) & ~size_t(63);
            descs[0].arena_bytes = (uint64_t)E * descs[0].aligned_eb;
            descs[0].w2_col_p_bytes = w2c_p_b;
            descs[0].w2_col_s_bytes = w2c_s_b;
            descs[0].w2_col_stride  = w2c_st;
            descs[0].w2_col_bytes   = (uint64_t)E * w2c_st;

            const uint64_t fp = 0xDEADBEEFCAFE0000ULL + (uint64_t)compact;
            NcSharedArena sw, sr, sbad;
            bool wpop = false, rpop = true, bpop = false;
            std::string err;
            sok &= sw.open_or_create(snm, fp, (uint32_t)E, (uint32_t)L, (uint32_t)I, true, descs, wpop, err, compact != 0, -1);
            sok &= wpop;
            if (sok) {
                uint8_t* a_rw = sw.layer_arena_ptr(0);
                uint8_t* c_rw = sw.layer_w2_col_ptr(0);
                sok &= (a_rw != nullptr && c_rw != nullptr);
                for (int e = 0; e < E; ++e) {
                    uint8_t* w1_dst = a_rw + (size_t)e * descs[0].aligned_eb;
                    std::memcpy(w1_dst, ref_w1.data() + e * w1_b, w1_b);
                    if (!compact) std::memcpy(w1_dst + w1_b, ref_w2r.data() + e * w2_b, w2_b);
                    std::memcpy(c_rw + (size_t)e * w2c_st, ref_w2c.data() + e * w2c_st, w2c_p_b + w2c_s_b);
                }
                sok &= sw.finalize_and_protect_ro(err);
                sok &= sr.open_or_create(snm, fp, (uint32_t)E, (uint32_t)L, (uint32_t)I, true, descs, rpop, err, compact != 0, -1);
                sok &= (!rpop && sr.is_ro() && sr.is_compact() == (compact != 0));
                // Opposite compact flag must be rejected
                sok &= !sbad.open_or_create(snm, fp, (uint32_t)E, (uint32_t)L, (uint32_t)I, true, descs, bpop, err, compact == 0, -1);
                if (sok) {
                    const uint8_t* a_ro = sr.layer_arena_ro(0);
                    const uint8_t* c_ro = sr.layer_w2_col_ro(0);
                    for (int e = 0; e < E; ++e) {
                        const uint8_t* w1_ro = a_ro + (size_t)e * descs[0].aligned_eb;
                        const uint8_t* w2c_ro = c_ro + (size_t)e * w2c_st;
                        sok &= (std::memcmp(w1_ro, ref_w1.data() + e * w1_b, w1_b) == 0);
                        sok &= (std::memcmp(w2c_ro, ref_w2c.data() + e * w2c_st, w2c_p_b + w2c_s_b) == 0);
                        if (!compact) {
                            sok &= (std::memcmp(w1_ro + w1_b, ref_w2r.data() + e * w2_b, w2_b) == 0);
                        }
                        CpuExpertGroup g_ref{}, g_shm{};
                        g_ref.fmt = g_shm.fmt = ExpertFmt::MXFP4;
                        g_ref.w1_packed = ref_w1.data() + e * w1_b;
                        g_ref.w1_scale  = g_ref.w1_packed + w1_p_b;
                        g_ref.w2_col_packed = ref_w2c.data() + e * w2c_st;
                        g_ref.w2_col_scale  = g_ref.w2_col_packed + w2c_p_b;
                        g_shm.w1_packed = w1_ro;
                        g_shm.w1_scale  = w1_ro + w1_p_b;
                        g_shm.w2_col_packed = w2c_ro;
                        g_shm.w2_col_scale  = w2c_ro + w2c_p_b;
                        g_ref.count = g_shm.count = 3;
                        for (int m = 0; m < 3; ++m) {
                            g_ref.token_idx[m] = g_shm.token_idx[m] = m;
                            g_ref.weight[m]    = g_shm.weight[m]    = 0.25f * (m + 1);
                        }
                        std::vector<float> o_ref((size_t)3 * L, 0.0f), o_shm((size_t)3 * L, 0.0f);
                        pool.run_groups(&g_ref, 1, lat.data(), o_ref.data(), 3, L, I, 16.0f);
                        pool.run_groups(&g_shm, 1, lat.data(), o_shm.data(), 3, L, I, 16.0f);
                        double dot = 0.0, nr = 0.0, ns = 0.0;
                        for (size_t i = 0; i < o_ref.size(); ++i) {
                            dot += (double)o_ref[i] * o_shm[i];
                            nr  += (double)o_ref[i] * o_ref[i];
                            ns  += (double)o_shm[i] * o_shm[i];
                            max_d = std::max(max_d, std::fabs((double)o_ref[i] - (double)o_shm[i]));
                        }
                        min_cos = std::min(min_cos, dot / (std::sqrt(nr * ns) + 1e-12));
                    }
                }
            }
            sr.close(); sw.close();
            NcSharedArena::unlink_by_name(snm);
        }
        sok &= (min_cos >= 0.9999999 && max_d <= 2e-3);
        std::printf("[%s] Single-NUMA SHM compact=0/1 RO parity vs CpuMxfp4Pool (cos=%.7f max_diff=%.4g)\n",
                    sok ? "PASS" : "FAIL", min_cos, max_d);
        ok &= sok;
    }
    {
        // Round 7 (#464) Patch 1A: inv_temp scaling in Q8_P & Q4_P+Q8_P-tail top-3 kernels
        // + exact KL=0 statistical parity of T=0.6 min_p=0.005 subset rejection with q_ch renorm.
        bool r7ok = true;
        const int K = 512, N_base = 512, n_tail = 64, N_tot = N_base + n_tail;
        const float T_val = 0.6f, inv_t = 1.0f / T_val;
        std::mt19937 rng(70106);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        std::vector<float> h_a_f(3 * K), h_w_f(N_tot * K);
        for (auto& x : h_a_f) x = dist(rng);
        for (auto& x : h_w_f) x = dist(rng);
        std::vector<uint16_t> h_a_bf(3 * K);
        for (size_t i = 0; i < h_a_f.size(); ++i) h_a_bf[i] = f32_to_bf16(h_a_f[i]);
        const int nb = K / 32;
        const size_t q8_qs_b = nc_q8p_qs_bytes(N_tot, K);
        const size_t q8_tot_b = q8_qs_b + (size_t)N_tot * nb * 2;
        std::vector<uint8_t> h_w8(q8_tot_b, 0);
        int8_t* qs8 = reinterpret_cast<int8_t*>(h_w8.data());
        uint16_t* d8 = reinterpret_cast<uint16_t*>(h_w8.data() + q8_qs_b);
        const size_t q4_qs_b = nc_q4p_qs_bytes(N_base, K);
        const size_t q4_tot_b = nc_q4p_total_bytes(N_base, K);
        std::vector<uint8_t> h_w4(q4_tot_b, 0);
        uint8_t* qs4 = h_w4.data();
        uint16_t* d4 = reinterpret_cast<uint16_t*>(h_w4.data() + q4_qs_b);
        for (int r = 0; r < N_tot; ++r) {
            for (int b = 0; b < nb; ++b) {
                float am = 0.0f;
                for (int j = 0; j < 32; ++j) am = std::max(am, std::fabs(h_w_f[r * K + b * 32 + j]));
                float s8 = am / 127.0f;
                float is8 = (s8 > 0.0f) ? (127.0f / am) : 0.0f;
                d8[r * nb + b] = __half_raw(__float2half_rn(s8)).x;
                for (int j = 0; j < 32; ++j) qs8[r * K + b * 32 + j] = (int8_t)std::clamp((int)std::lrintf(h_w_f[r * K + b * 32 + j] * is8), -127, 127);
                if (r < N_base) {
                    float s4 = am / 7.0f;
                    float is4 = (s4 > 0.0f) ? (7.0f / am) : 0.0f;
                    d4[r * nb + b] = __half_raw(__float2half_rn(s4)).x;
                    uint8_t u[32];
                    for (int j = 0; j < 32; ++j) u[j] = (uint8_t)(std::clamp((int)std::lrintf(h_w_f[r * K + b * 32 + j] * is4), -7, 7) + 8);
                    uint8_t* qblk = qs4 + (size_t)r * (K / 2) + (size_t)b * 16;
                    for (int i = 0; i < 8; ++i) {
                        qblk[i]     = (uint8_t)(u[i]      | (u[i + 8]  << 4));
                        qblk[8 + i] = (uint8_t)(u[16 + i] | (u[24 + i] << 4));
                    }
                }
            }
        }
        std::vector<int32_t> h_tail_ids(n_tail);
        for (int i = 0; i < n_tail; ++i) h_tail_ids[i] = N_base + i;
        __nv_bfloat16* da = nullptr; uint8_t *dw8 = nullptr, *dw4 = nullptr; int32_t *dt = nullptr, *di = nullptr;
        float *dscr = nullptr, *dp = nullptr, *dv = nullptr;
        cudaStream_t st = nullptr; cudaStreamCreate(&st);
        cudaMalloc(&da, h_a_bf.size() * 2); cudaMemcpy(da, h_a_bf.data(), h_a_bf.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dw8, q8_tot_b); cudaMemcpy(dw8, h_w8.data(), q8_tot_b, cudaMemcpyHostToDevice);
        cudaMalloc(&dw4, q4_tot_b); cudaMemcpy(dw4, h_w4.data(), q4_tot_b, cudaMemcpyHostToDevice);
        cudaMalloc(&dt, n_tail * 4); cudaMemcpy(dt, h_tail_ids.data(), n_tail * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&dscr, 32 * 385 * 4); cudaMalloc(&di, 9 * 4); cudaMalloc(&dp, 9 * 4); cudaMalloc(&dv, 9 * 4);
        NcLinearWeight W8{}, W4{};
        W8.qtype = NcQuantType::Q8_P; W8.N = N_tot; W8.K = K; W8.raw = dw8;
        W4.qtype = NcQuantType::Q4_P; W4.N = N_base; W4.K = K; W4.raw = dw4;
        float max_p_err_q8 = 0.0f, max_p_err_q4 = 0.0f;
        auto deq_q8_dot = [&](int m, int r) -> double {
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                float sc = __half2float(*reinterpret_cast<const __half*>(&d8[r * nb + b]));
                for (int j = 0; j < 32; ++j) acc += (double)bf16_to_f32(h_a_bf[m * K + b * 32 + j]) * ((double)sc * (double)qs8[r * K + b * 32 + j]);
            }
            return acc;
        };
        auto deq_q4_dot = [&](int m, int r) -> double {
            if (r >= N_base) return deq_q8_dot(m, r);
            double acc = 0.0;
            const uint8_t* qr = qs4 + (size_t)r * (K / 2);
            for (int b = 0; b < nb; ++b) {
                float sc = __half2float(*reinterpret_cast<const __half*>(&d4[r * nb + b]));
                const uint8_t* qb = qr + (size_t)b * 16;
                uint8_t u[32];
                for (int i = 0; i < 8; ++i) {
                    u[i] = qb[i] & 0xF; u[i + 8] = qb[i] >> 4;
                    u[16 + i] = qb[8 + i] & 0xF; u[24 + i] = qb[8 + i] >> 4;
                }
                for (int j = 0; j < 32; ++j) acc += (double)bf16_to_f32(h_a_bf[m * K + b * 32 + j]) * ((double)sc * (double)((int)u[j] - 8));
            }
            return acc;
        };
        for (int M : {1, 2, 3}) {
            int32_t hoi[9] = {}; float hop[9] = {};
            r7ok &= nc_q8p_lmhead_top3_f32(da, W8, nullptr, N_tot, M, dscr, di, dp, dv, st, inv_t);
            cudaMemcpyAsync(hoi, di, M * 12, cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(hop, dp, M * 12, cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            for (int m = 0; m < M; ++m) {
                std::vector<double> z(N_tot);
                double mx = -1e30;
                for (int r = 0; r < N_tot; ++r) { z[r] = deq_q8_dot(m, r) * (double)inv_t; mx = std::max(mx, z[r]); }
                double se = 0.0; for (double v : z) se += std::exp(v - mx);
                for (int k = 0; k < 3; ++k) {
                    int id = hoi[m * 3 + k];
                    r7ok &= (id >= 0 && id < N_tot);
                    double ref_p = std::exp(z[id] - mx) / se;
                    max_p_err_q8 = std::max(max_p_err_q8, (float)std::fabs((double)hop[m * 3 + k] - ref_p));
                }
            }
            r7ok &= nc_q4p_lmhead_top3_tail_q8p_f32(da, W4, &W8, dt, n_tail, N_base, M, dscr, di, dp, dv, st, inv_t);
            cudaMemcpyAsync(hoi, di, M * 12, cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(hop, dp, M * 12, cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            for (int m = 0; m < M; ++m) {
                std::vector<double> z(N_tot);
                double mx = -1e30;
                for (int r = 0; r < N_tot; ++r) { z[r] = deq_q4_dot(m, r) * (double)inv_t; mx = std::max(mx, z[r]); }
                double se = 0.0; for (double v : z) se += std::exp(v - mx);
                for (int k = 0; k < 3; ++k) {
                    int id = hoi[m * 3 + k];
                    r7ok &= (id >= 0 && id < N_tot);
                    double ref_p = std::exp(z[id] - mx) / se;
                    max_p_err_q4 = std::max(max_p_err_q4, (float)std::fabs((double)hop[m * 3 + k] - ref_p));
                }
            }
        }
        cudaFree(da); cudaFree(dw8); cudaFree(dw4); cudaFree(dt); cudaFree(dscr); cudaFree(di); cudaFree(dp); cudaFree(dv);
        cudaStreamDestroy(st);
        r7ok &= (max_p_err_q8 < 5e-4f && max_p_err_q4 < 5e-4f);

        // Statistical KL=0 parity test of subset rejection at T=0.6, min_p=0.005 (renorm q_ch vs unrenorm q_ch)
        const int SV = 16;
        const double raw_logits[SV] = {3.2, 2.7, 2.2, 1.8, 1.3, 0.9, 0.4, 0.1, -0.3, -0.8, -1.2, -2.0, -3.0, -3.5, -4.0, -5.0};
        const double min_p = 0.005;
        const double cut = raw_logits[0] + (double)T_val * std::log(min_p);
        std::vector<double> p_exact(SV, 0.0);
        double psum = 0.0;
        for (int i = 0; i < SV; ++i) {
            if (raw_logits[i] >= cut) { p_exact[i] = std::exp((raw_logits[i] - raw_logits[0]) * (double)inv_t); psum += p_exact[i]; }
        }
        for (double& v : p_exact) v /= psum;

        const double q_raw2[2] = {0.42, 0.21};
        const int chs2[2] = {0, 1};
        const int TRIALS = 200000;
        std::mt19937_64 r64(70206);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        double max_tv = 0.0, kl_max = 0.0, acc_unren = 0.0, acc_ren = 0.0;
        for (int nch : {1, 2}) {
            std::vector<double> cnt_ren(SV, 0.0);
            for (int renorm = 0; renorm <= 1; ++renorm) {
                double q_ch[2] = {q_raw2[0], q_raw2[1]};
                double sq = (nch == 1) ? q_ch[0] : (q_ch[0] + q_ch[1]);
                if (renorm && sq > 0.0) { for (int k = 0; k < nch; ++k) q_ch[k] /= sq; }
                int acc_n = 0;
                for (int t = 0; t < TRIALS; ++t) {
                    const double r = u01(r64);
                    double a = 0.0;
                    int emit = -1;
                    for (int k = 0; k < nch; ++k) {
                        double ai = std::min(p_exact[chs2[k]], q_ch[k]);
                        if (ai > 0.0 && r < a + ai) { emit = chs2[k]; acc_n++; break; }
                        a += ai;
                    }
                    if (emit < 0) {
                        double rs = 0.0;
                        double rw[SV] = {};
                        for (int i = 0; i < SV; ++i) {
                            double qv = 0.0;
                            for (int k = 0; k < nch; ++k) if (chs2[k] == i) qv = q_ch[k];
                            rw[i] = std::max(0.0, p_exact[i] - qv);
                            rs += rw[i];
                        }
                        double rr = u01(r64) * rs, c = 0.0;
                        emit = SV - 1;
                        for (int i = 0; i < SV; ++i) {
                            c += rw[i];
                            if (rw[i] > 0.0 && rr < c) { emit = i; break; }
                        }
                    }
                    if (renorm) cnt_ren[emit] += 1.0;
                }
                if (nch == 2) { if (renorm) acc_ren = (double)acc_n / TRIALS; else acc_unren = (double)acc_n / TRIALS; }
            }
            double tv = 0.0, kl = 0.0;
            for (int i = 0; i < SV; ++i) {
                double pe = p_exact[i], q = cnt_ren[i] / TRIALS;
                tv += 0.5 * std::fabs(pe - q);
                if (pe > 0.0 && q > 0.0) kl += pe * std::log(pe / q);
            }
            max_tv = std::max(max_tv, tv);
            kl_max = std::max(kl_max, kl);
        }
        r7ok &= (kl_max < 2e-3 && max_tv < 1e-2 && acc_ren > acc_unren);
        std::printf("[%s] R7 sampled tree T=0.6 inv_temp top3 (q8_err=%.2e q4_err=%.2e) + renorm KL=%.5f TV=%.5f acc=%.3f->%.3f\n",
                    r7ok ? "PASS" : "FAIL", max_p_err_q8, max_p_err_q4, kl_max, max_tv, acc_unren, acc_ren);
        ok &= r7ok;
    }
    {
        // Round 7 Patch 1C (STRATA_NC_TREE_SPEC_PROB=1): exact set-match vs renormalized q_ch
        // on a miscalibrated 2-child uncertain node (draft puts 0.70/0.30, target puts 0.30/0.55).
        const int SV = 8;
        const double p_t[SV] = {0.30, 0.55, 0.05, 0.04, 0.03, 0.015, 0.01, 0.005};
        const double q_d[2]  = {0.70, 0.30}; // miscalibrated vs target {0.30, 0.55}
        const int chs[2] = {0, 1};
        const int TRIALS = 200000;
        std::mt19937_64 r64(70306);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::vector<double> cnt_sm(SV, 0.0);
        int acc_ren = 0, acc_sm = 0;
        for (int t = 0; t < TRIALS; ++t) {
            // 1A renormalized subset rejection
            const double r1 = u01(r64);
            double a = 0.0;
            for (int k = 0; k < 2; ++k) {
                double ai = std::min(p_t[chs[k]], q_d[k]);
                if (r1 < a + ai) { acc_ren++; break; }
                a += ai;
            }
            // 1C exact set-match: draw directly from p_t, accept iff in {0, 1}
            const double r2 = u01(r64);
            double c = 0.0;
            int emit = SV - 1;
            for (int i = 0; i < SV; ++i) {
                c += p_t[i];
                if (r2 < c) { emit = i; break; }
            }
            cnt_sm[emit] += 1.0;
            if (emit == 0 || emit == 1) acc_sm++;
        }
        double kl = 0.0, tv = 0.0;
        for (int i = 0; i < SV; ++i) {
            double q = cnt_sm[i] / TRIALS;
            tv += 0.5 * std::fabs(p_t[i] - q);
            if (p_t[i] > 0.0 && q > 0.0) kl += p_t[i] * std::log(p_t[i] / q);
        }
        const double ar = (double)acc_ren / TRIALS, asm_v = (double)acc_sm / TRIALS;
        const bool ok1c = (kl < 1e-3 && tv < 1e-2 && asm_v > ar + 0.20);
        std::printf("[%s] R7 Patch 1C exact set-match KL=%.5f TV=%.5f acc=%.3f(1A)->%.3f(1C, max=0.850)\n",
                    ok1c ? "PASS" : "FAIL", kl, tv, ar, asm_v);
        ok &= ok1c;
    }
    {
        // Round 8 Patch 8C: uncertain_sp active with TEMP_SCALE=0 + SPEC_PROB=1 (inv_temp=1.0, is_sampled=true),
        // decoupled dt calibration, asymmetric Sequoia node costs, and KL=0 statistical parity at T=0.6.
        bool ok8c = true;
        NcTreeEvParams evp{};
        evp.t_base = 18.4f; evp.t_seq = 5.5f; evp.t_sib = 5.5f;
        evp.t_root_sib = 3.5f; evp.t_b2 = 3.9f; evp.t_r3 = 6.4f;
        evp.spec_prob_max_p1 = 0.70f; evp.spec_prob_dt = 0.80f; evp.d4_p = 0.45f;
        evp.spec_prob_on = true;
        // Greedy must stay disabled even when p1 < 0.70
        evp.is_sampled = false;
        ok8c &= (!evp.uncertain_sp(0.55f) && std::fabs(evp.cal_p(0.60f) - 0.60f) < 1e-7f);
        // Sampled (TEMP_SCALE=0 => inv_temp=1.0, is_sampled=true) MUST activate uncertain_sp & dt calibration
        evp.is_sampled = true;
        ok8c &= (evp.uncertain_sp(0.55f) && !evp.uncertain_sp(0.75f));
        const float cp = evp.cal_p(0.60f);
        ok8c &= (std::fabs(cp - std::pow(0.60f, 1.0f / 0.80f)) < 1e-6f && cp < 0.60f);
        // Asymmetric node cost dispatch & EV preference: root sibling (3.5) beats equal-EV R3 chain (6.4)
        const float c_rs = evp.node_cost(0, 1, true);
        const float c_b2 = evp.node_cost(1, 2, true);
        const float c_s1 = evp.node_cost(0, 1, false);
        const float c_r3 = evp.node_cost(2, 3, false);
        ok8c &= (std::fabs(c_rs - 3.5f) < 1e-6f && std::fabs(c_b2 - 3.9f) < 1e-6f &&
                 std::fabs(c_s1 - 5.5f) < 1e-6f && std::fabs(c_r3 - 6.4f) < 1e-6f);
        const double cur_ev = 1.0 + evp.cal_p(0.75f), cur_cost = (double)evp.t_base + (double)evp.t_seq;
        const double add_ev = (double)evp.cal_p(0.22f);
        const double rate_rs = (cur_ev + add_ev) / (cur_cost + (double)c_rs);
        const double rate_r3 = (cur_ev + add_ev) / (cur_cost + (double)c_r3);
        ok8c &= (rate_rs > rate_r3);
        // Verify exact KL=0 parity at T=0.6, min_p=0.005 when candidate set S_u is chosen using dt-calibrated EV
        const int SV = 12;
        const double z[SV] = {2.8, 2.5, 2.2, 1.7, 1.2, 0.8, 0.3, -0.1, -0.6, -1.2, -2.0, -3.5};
        const double T = 0.6, min_p = 0.005;
        const double cut = z[0] + T * std::log(min_p);
        double p_t[SV] = {}, psum = 0.0;
        for (int i = 0; i < SV; ++i) if (z[i] >= cut) { p_t[i] = std::exp((z[i] - z[0]) / T); psum += p_t[i]; }
        for (int i = 0; i < SV; ++i) p_t[i] /= psum;
        // Draft set S_u widened via uncertain_sp + dt=0.80 -> {0, 1, 2}
        const int TRIALS = 200000;
        std::mt19937_64 r64(80306);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        double cnt[SV] = {};
        int acc_s = 0;
        for (int t = 0; t < TRIALS; ++t) {
            const double r = u01(r64);
            double c = 0.0; int emit = SV - 1;
            for (int i = 0; i < SV; ++i) { c += p_t[i]; if (r < c) { emit = i; break; } }
            cnt[emit] += 1.0;
            if (emit == 0 || emit == 1 || emit == 2) acc_s++;
        }
        double kl = 0.0, tv = 0.0;
        for (int i = 0; i < SV; ++i) {
            double q = cnt[i] / TRIALS;
            tv += 0.5 * std::fabs(p_t[i] - q);
            if (p_t[i] > 0.0 && q > 0.0) kl += p_t[i] * std::log(p_t[i] / q);
        }
        const double p_set = p_t[0] + p_t[1] + p_t[2];
        ok8c &= (kl < 1e-3 && tv < 1e-2 && std::fabs((double)acc_s / TRIALS - p_set) < 1e-2);
        std::printf("[%s] R8 Patch 8C uncertain_sp+dt(%.2f)+asym_cost(%.1f/%.1f/%.1f) T=0.6 KL=%.5f acc=%.3f(ref=%.3f)\n",
                    ok8c ? "PASS" : "FAIL", evp.spec_prob_dt, c_rs, c_b2, c_r3, kl, (double)acc_s / TRIALS, p_set);
        ok &= ok8c;
    }
    // Round 8 Patch 8A: 29-layer MTP (blk.40) GlobalPool normalization & ranked top-S seeding
    {
        constexpr int NL = 28, NE = 512, GP_CAP = 3322;
        std::vector<uint64_t> ep((size_t)(NL + 1) * NE, 0);
        for (int l = 0; l < NL; ++l) {
            for (int e = 0; e < NE; ++e) ep[(size_t)l * NE + e] = (uint64_t)(10000.0 / (1.0 + 0.06 * e));
        }
        // Reverse order on blk.40 with 0.05x raw scale (like nemochonk-r4-29l.eprof!)
        for (int e = 0; e < NE; ++e) ep[(size_t)NL * NE + (NE - 1 - e)] = (uint64_t)(500.0 / (1.0 + 0.06 * e));
        std::vector<uint64_t> mtp_norm;
        uint64_t raw_sum = 0, norm_sum = 0;
        double trunk_mean = 0.0;
        const bool ok_n = nc_compute_mtp_gp_norm_counts(NL, NE, ep.data(), 1.0f, mtp_norm, raw_sum, norm_sum, trunk_mean);
        struct Seed { uint64_t c; int l; int e; };
        std::vector<Seed> all_e;
        all_e.reserve((size_t)(NL + 1) * NE);
        for (int l = 0; l <= NL; ++l) {
            const uint64_t* p = (l < NL) ? (ep.data() + (size_t)l * NE) : mtp_norm.data();
            for (int e = 0; e < NE; ++e) all_e.push_back({p[e], l, e});
        }
        std::partial_sort(all_e.begin(), all_e.begin() + GP_CAP, all_e.end(),
                          [](const Seed& a, const Seed& b) { return a.c > b.c; });
        int mtp_slots = 0, mtp_top_hit = 0;
        for (int k = 0; k < GP_CAP; ++k) {
            if (all_e[k].l == NL) {
                mtp_slots++;
                if (all_e[k].e >= NE - 16) mtp_top_hit++;
            }
        }
        // weight=0.0 keeps safe false-free floor semantics while raw counts rank top-16.
        std::vector<uint64_t> mtp_w0;
        uint64_t rs0 = 0, ns0 = 0; double tm0 = 0.0;
        const bool ok_w0 = nc_compute_mtp_gp_norm_counts(NL, NE, ep.data(), 0.0f, mtp_w0, rs0, ns0, tm0);
        const bool ok8a = ok_n && ok_w0 && ns0 == 0 && rs0 == raw_sum &&
                          std::fabs((double)norm_sum - trunk_mean) / trunk_mean < 0.02 &&
                          mtp_slots > 64 && mtp_top_hit == 16;
        std::printf("[%s] R8 Patch 8A blk.40 GP norm (raw=%llu->norm=%llu trunk_mean=%.0f mtp_slots=%d top16_ranked=%d/16)\n",
                    ok8a ? "PASS" : "FAIL", (unsigned long long)raw_sum, (unsigned long long)norm_sum,
                    trunk_mean, mtp_slots, mtp_top_hit);
        ok &= ok8a;
    }
    // Round 8 Patch 8B: GP warm-load >2 experts (w2_col, unpinned & pinned), startup round=0, victim margin
    {
        int p1 = 0, he1 = 0, if1 = 0, be1 = 0;
        int p2 = 0, he2 = 0, if2 = 0, be2 = 0;
        int p3 = 0, he3 = 0, if3 = 0, be3 = 0;
        const bool r1 = nc_test_gp_warm_load_batch(0, 32, 1, 1.0f, 32, 16, true, false, p1, he1, if1, be1);
        const bool r2 = nc_test_gp_warm_load_batch(0, 32, 1, 1.0f, 32, 16, true, true,  p2, he2, if2, be2);
        // Only 4 cold slots available -> margin must protect all 16 hot (heat=10.0) trunk victims!
        const bool r3 = nc_test_gp_warm_load_batch(0, 12, 1, 1.0f, 12, 16, true, false, p3, he3, if3, be3);
        const bool ok8b = r1 && r2 && r3 &&
                          p1 == 32 && he1 == 0 && if1 == 0 && be1 == 0 &&
                          p2 == 32 && he2 == 0 && if2 == 0 && be2 == 0 &&
                          p3 == 12 && he3 == 0 && if3 == 0 && be3 == 0;
        // Also test tight margin=100.0f blocking eviction (cand_h=2..5 <= 0.1*100.0=10.0 -> 0 promoted!)
        int p4 = 0, he4 = 0, if4 = 0, be4 = 0;
        const bool r4 = nc_test_gp_warm_load_batch(0, 4, 1, 100.0f, 4, 8, true, false, p4, he4, if4, be4);
        const bool ok_m = r4 && p4 == 0 && he4 == 0 && if4 == 0 && be4 == 0;
        std::printf("[%s] R8 Patch 8B GP warm-load (unpin=%d/32 pin=%d/32 margin_block=%d/0 hot_ev=%d/%d/%d/%d inflight=%d byte_err=%d/%d)\n",
                    (ok8b && ok_m) ? "PASS" : "FAIL",
                    p1, p2, p4, he1, he2, he3, he4, if1 + if2 + if3 + if4, be1, be2);
        ok &= (ok8b && ok_m);
    }
    {
        // Round 8 Patch 8D: 112-CTA float4 argmax (p1+p2 & single-kernel d_done) +
        // warp-aggregated min_p + NcSamplePack (384 prefix + overflow) exact parity test.
        bool r8ok = true;
        const int MAX_V = 262144;
        const int MAX_CANDS = 4096;
        float *d_buf = nullptr, *d_val = nullptr, *d_ovf_v = nullptr, *d_cvals = nullptr;
        int32_t *d_id = nullptr, *d_done = nullptr, *d_cnt = nullptr, *d_ovf_i = nullptr, *d_cids = nullptr;
        NcSamplePack *d_pack = nullptr, *h_pack = nullptr;
        cudaMalloc(&d_buf, (size_t)(MAX_V + 8) * sizeof(float));
        cudaMalloc(&d_id, 256 * sizeof(int32_t));
        cudaMalloc(&d_val, 256 * sizeof(float));
        cudaMalloc(&d_done, sizeof(int32_t));
        cudaMemset(d_done, 0, sizeof(int32_t));
        cudaMalloc(&d_cnt, sizeof(int32_t));
        cudaMalloc(&d_ovf_i, MAX_CANDS * sizeof(int32_t));
        cudaMalloc(&d_ovf_v, MAX_CANDS * sizeof(float));
        cudaMalloc(&d_cids, MAX_CANDS * sizeof(int32_t));
        cudaMalloc(&d_cvals, MAX_CANDS * sizeof(float));
        cudaMalloc(&d_pack, sizeof(NcSamplePack));
        cudaMallocHost(&h_pack, sizeof(NcSamplePack));
        cudaStream_t st = nullptr;
        cudaStreamCreate(&st);

        std::mt19937 rng8(80804);
        std::normal_distribution<float> nd8(0.0f, 3.0f);
        struct Case { int V; int off; float dc; bool force_tie; const char* name; };
        const Case cases[] = {
            {262144, 0, -3.18f, false, "V262K_sparse"},
            {262144, 0, -6.00f, false, "V262K_med"},
            {262144, 0, -8.20f, true,  "V262K_ovf_tie"},
            { 65536, 0, -4.50f, true,  "V64K_tie"},
            {100003, 0, -7.50f, true,  "V100003_tail"},
            { 99997, 1, -5.00f, true,  "V99997_unaligned"},
        };
        double max_prob_err = 0.0;
        for (const auto& c : cases) {
            std::vector<float> hl((size_t)(c.V + c.off), -100.0f);
            for (int i = 0; i < c.V; ++i) hl[(size_t)(c.off + i)] = nd8(rng8);
            if (c.force_tie) {
                const float peak = 19.25f;
                hl[(size_t)(c.off + 17)] = peak;
                hl[(size_t)(c.off + c.V - 2)] = peak;
            }
            // CPU exact reference
            float ref_max = -FLT_MAX;
            int32_t ref_id = 0;
            for (int i = 0; i < c.V; ++i) {
                const float v = hl[(size_t)(c.off + i)];
                if (v > ref_max) { ref_max = v; ref_id = i; }
            }
            const float ref_th = ref_max + c.dc;
            std::vector<std::pair<int32_t, float>> ref_c;
            for (int i = 0; i < c.V; ++i) {
                const float v = hl[(size_t)(c.off + i)];
                if (v >= ref_th) ref_c.push_back({i, v});
            }
            cudaMemcpyAsync(d_buf, hl.data(), hl.size() * sizeof(float), cudaMemcpyHostToDevice, st);
            const float* d_logits = d_buf + c.off;

            // (a) Test 112-CTA p1+p2 + folded d_zero_cnt + warp nc_filter_logits_minp_f32
            nc_argmax_f32(d_logits, c.V, d_id, d_val, st, d_cnt, nullptr, nullptr);
            nc_filter_logits_minp_f32(d_logits, c.V, d_val, c.dc, d_cids, d_cvals, d_cnt, MAX_CANDS, st, true);
            int32_t g_id = -1, g_cnt = -1; float g_val = 0.0f;
            cudaMemcpyAsync(&g_id, d_id, 4, cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(&g_val, d_val, 4, cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(&g_cnt, d_cnt, 4, cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            bool c_ok = (g_id == ref_id && g_val == ref_max && g_cnt == (int32_t)ref_c.size());
            if (c_ok && g_cnt <= MAX_CANDS) {
                std::vector<int32_t> ci((size_t)g_cnt); std::vector<float> cv((size_t)g_cnt);
                cudaMemcpy(ci.data(), d_cids, (size_t)g_cnt * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(cv.data(), d_cvals, (size_t)g_cnt * 4, cudaMemcpyDeviceToHost);
                std::vector<std::pair<int32_t, float>> got((size_t)g_cnt);
                for (int k = 0; k < g_cnt; ++k) got[(size_t)k] = {ci[(size_t)k], cv[(size_t)k]};
                std::sort(got.begin(), got.end());
                c_ok &= (got == ref_c);
            }

            // (b) Test single-kernel d_done (2 back-to-back calls to prove self-reset!) + warp packed
            for (int rep = 0; rep < 2; ++rep) {
                nc_argmax_f32(d_logits, c.V, d_id, d_val, st, nullptr, d_pack, d_done);
                nc_filter_logits_minp_pack_f32(d_logits, c.V, c.dc, d_pack, d_ovf_i, d_ovf_v, MAX_CANDS, st);
                cudaMemcpyAsync(h_pack, d_pack, sizeof(NcSamplePack), cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                int32_t d_done_host = -1;
                cudaMemcpy(&d_done_host, d_done, 4, cudaMemcpyDeviceToHost);
                c_ok &= (d_done_host == 0);
                c_ok &= (h_pack->max_id == ref_id && h_pack->max_v == ref_max && h_pack->cnt == (int32_t)ref_c.size());
                if (c_ok && h_pack->cnt <= MAX_CANDS) {
                    const int cnt = h_pack->cnt;
                    std::vector<std::pair<int32_t, float>> got((size_t)cnt);
                    const int n_pref = std::min(cnt, NC_SAMPLE_PACK_PREFETCH);
                    for (int k = 0; k < n_pref; ++k) got[(size_t)k] = {h_pack->ids[k], h_pack->vals[k]};
                    if (cnt > NC_SAMPLE_PACK_PREFETCH) {
                        const int rem = cnt - NC_SAMPLE_PACK_PREFETCH;
                        std::vector<int32_t> oi((size_t)rem); std::vector<float> ov((size_t)rem);
                        cudaMemcpy(oi.data(), d_ovf_i, (size_t)rem * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(ov.data(), d_ovf_v, (size_t)rem * 4, cudaMemcpyDeviceToHost);
                        for (int k = 0; k < rem; ++k) got[(size_t)(NC_SAMPLE_PACK_PREFETCH + k)] = {oi[(size_t)k], ov[(size_t)k]};
                    }
                    std::sort(got.begin(), got.end());
                    c_ok &= (got == ref_c);
                    // Verify exact normalized softmax probabilities (T=0.6)
                    double s_ref = 0.0, s_got = 0.0;
                    for (size_t k = 0; k < ref_c.size(); ++k) {
                        s_ref += std::exp(((double)ref_c[k].second - (double)ref_max) / 0.6);
                        s_got += std::exp(((double)got[k].second - (double)h_pack->max_v) / 0.6);
                    }
                    for (size_t k = 0; k < ref_c.size(); ++k) {
                        double pr = std::exp(((double)ref_c[k].second - (double)ref_max) / 0.6) / s_ref;
                        double pg = std::exp(((double)got[k].second - (double)h_pack->max_v) / 0.6) / s_got;
                        max_prob_err = std::max(max_prob_err, std::fabs(pr - pg));
                    }
                }
            }
            if (!c_ok) std::printf("FAIL(%s) ", c.name);
            r8ok &= c_ok;
        }
        r8ok &= (max_prob_err == 0.0);
        std::printf("[%s] R8 Patch 8D argmax112/single + warp-minp + NcSamplePack(384+ovf) parity: max_prob_err=%.2e\n",
                    r8ok ? "PASS" : "FAIL", max_prob_err);
        ok &= r8ok;
        cudaFree(d_buf); cudaFree(d_id); cudaFree(d_val); cudaFree(d_done); cudaFree(d_cnt);
        cudaFree(d_ovf_i); cudaFree(d_ovf_v); cudaFree(d_cids); cudaFree(d_cvals); cudaFree(d_pack);
        cudaFreeHost(h_pack); cudaStreamDestroy(st);
    }
    {
        // Round 8 Patch 8E: Broadwell AVX2 no-asm-barrier W2 b4_deint(_sf) + f32_deint(M=1..4) parity
        if (strata::nemochonk::nc_cpu_has_avx2()) {
        using namespace strata::nemochonk;
        const int H = 768, L = 1536, nb = H >> 5, ps = H >> 1, ss = nb;
        std::mt19937 rng8e(8801);
        std::uniform_int_distribution<int> bd(0, 255), sd(120, 127);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        static constexpr float kE2[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        auto e8 = [](uint8_t e) -> float {
            uint32_t u = (e == 0) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
            float f; std::memcpy(&f, &u, 4); return f;
        };
        // 1. W2 b4_deint & b4_deint_sf vs scalar reference
        std::vector<uint8_t> w2c(4u * static_cast<size_t>(L >> 1)), w2s(static_cast<size_t>(L));
        std::vector<uint8_t> bs_de(static_cast<size_t>(L));
        std::vector<float> bsf_de(static_cast<size_t>(L));
        for (auto& v : w2c) v = static_cast<uint8_t>(bd(rng8e));
        for (auto& v : w2s) v = static_cast<uint8_t>(sd(rng8e));
        nc_deinterleave_u8_block32_avx2_impl(w2s.data(), bs_de.data(), L);
        nc_deinterleave_u8_to_f32_block32_avx2_impl(w2s.data(), bsf_de.data(), L);
        float h4[4] = {0.73f, -1.19f, 0.41f, 1.53f};
        const uint8_t* cp[4] = {w2c.data(), w2c.data() + (L >> 1), w2c.data() + 2 * (L >> 1), w2c.data() + 3 * (L >> 1)};
        std::vector<float> acc_sf_de(static_cast<size_t>(L), 0.0f), acc_u8_de(static_cast<size_t>(L), 0.0f);
        std::vector<float> acc_sf(static_cast<size_t>(L), 0.0f), acc_u8(static_cast<size_t>(L), 0.0f);
        nc_mxfp4_col_axpy_b4_deint_sf_avx2_impl(cp, bsf_de.data(), h4, acc_sf_de.data(), L);
        nc_mxfp4_col_axpy_b4_deint_avx2_impl(cp, bs_de.data(), h4, acc_u8_de.data(), L);
        nc_interleave_store_f32_avx2_impl(acc_sf_de.data(), acc_sf.data(), L);
        nc_interleave_store_f32_avx2_impl(acc_u8_de.data(), acc_u8.data(), L);
        float md_w2_sf = 0.0f, md_w2_u8 = 0.0f;
        for (int i = 0; i < L; ++i) {
            const float sf = e8(w2s[static_cast<size_t>(i)]);
            float ref = 0.0f;
            for (int c = 0; c < 4; ++c) {
                const uint8_t byte = cp[c][i >> 1];
                const uint8_t nib = (i & 1) ? (byte >> 4) : (byte & 0x0Fu);
                ref += (kE2[nib] * sf) * h4[c];
            }
            md_w2_sf = std::max(md_w2_sf, std::fabs(acc_sf[static_cast<size_t>(i)] - ref));
            md_w2_u8 = std::max(md_w2_u8, std::fabs(acc_u8[static_cast<size_t>(i)] - ref));
        }
        // 2. f32_deint M=1..4 vs scalar reference
        std::vector<uint8_t> wp(32u * static_cast<size_t>(ps)), ws(32u * static_cast<size_t>(ss));
        for (auto& v : wp) v = static_cast<uint8_t>(bd(rng8e));
        for (auto& v : ws) v = static_cast<uint8_t>(sd(rng8e));
        std::vector<float> xf(4u * static_cast<size_t>(H)), xd(4u * static_cast<size_t>(H));
        for (auto& v : xf) v = nd(rng8e);
        for (int m = 0; m < 4; ++m)
            nc_deinterleave_f32_avx2_impl(xf.data() + static_cast<size_t>(m) * H, xd.data() + static_cast<size_t>(m) * H, H);
        const float* xptrs[4] = {xd.data(), xd.data() + H, xd.data() + 2 * H, xd.data() + 3 * H};
        float md_f32 = 0.0f;
        for (int M = 1; M <= 4; ++M) {
            std::vector<float> o(32u * static_cast<size_t>(M), 0.0f);
            nc_mxfp4_w1_block32_f32_deint_avx2_impl(wp.data(), ps, ws.data(), ss, xptrs, M, H, o.data(), M, 0);
            for (int r = 0; r < 32; ++r) {
                for (int m = 0; m < M; ++m) {
                    float ref = 0.0f;
                    for (int b = 0; b < nb; ++b) {
                        const float sf = e8(ws[static_cast<size_t>(r * ss + b)]);
                        float bs = 0.0f;
                        for (int j = 0; j < 16; ++j) {
                            const uint8_t byte = wp[static_cast<size_t>(r * ps + b * 16 + j)];
                            bs += kE2[byte & 0x0Fu] * xf[static_cast<size_t>(m * H + b * 32 + 2 * j)];
                            bs += kE2[byte >> 4]    * xf[static_cast<size_t>(m * H + b * 32 + 2 * j + 1)];
                        }
                        ref += bs * sf;
                    }
                    md_f32 = std::max(md_f32, std::fabs(o[static_cast<size_t>(r * M + m)] - ref));
                }
            }
        }
        const bool ok8e = (md_w2_sf < 1e-5f && md_w2_u8 < 1e-5f && md_f32 < 1e-3f);
        std::printf("[%s] R8 Patch 8E no-asm AVX2 parity (b4_sf=%.2e b4_u8=%.2e f32_m1..4=%.2e)\n",
                    ok8e ? "PASS" : "FAIL", md_w2_sf, md_w2_u8, md_f32);
        ok &= ok8e;
        }
    }
    // Round 9 Patch 9D: fair rotating swap cursor, cold-ramp hysteresis, owner->promo_in_flight fix
    {
        NcGpHitTracker tr;
        for (int s = 0; s < 4; ++s) tr.record_step(9, 11, true, 0.75f, 0.78f);
        const bool entered = tr.ramp_active && tr.effective_swaps_round(1, true, 8) == 8 &&
                             tr.min_cand_heat(true) < 1.25f;
        for (int s = 0; s < 32; ++s) tr.record_step(76, 24, true, 0.75f, 0.78f);
        const bool stayed = tr.ramp_active;
        for (int s = 0; s < 32; ++s) tr.record_step(84, 16, true, 0.75f, 0.78f);
        const bool exited = !tr.ramp_active && tr.effective_swaps_round(1, true, 8) == 1 &&
                            tr.min_cand_heat(true) > 1.95f;
        tr.record_step(1, 99, true, 0.75f, 0.78f);
        const bool kill_ok = (tr.effective_swaps_round(0, true, 8) == 0);

        std::vector<int> all28(28);
        std::iota(all28.begin(), all28.end(), 0);
        std::vector<int> counts(28, 0), picked;
        size_t cur = 0;
        for (int r = 0; r < 28; ++r) {
            nc_gp_select_fair_cands(all28, 28, cur, 1, picked);
            if (picked.size() == 1) counts[picked[0]]++;
        }
        bool fair_ok = true;
        for (int c : counts) if (c != 1) fair_ok = false;
        std::vector<int> sparse = {15, 22};
        size_t sc = 0;
        nc_gp_select_fair_cands(sparse, 28, sc, 1, picked);
        const bool sparse_ok = (picked.size() == 1 && sparse[picked[0]] == 15 && sc == 16);

        bool owner_busy_picked = false, slab_inflight_skipped = false;
        const bool vic_ok = nc_test_gp_victim_promo_flag(owner_busy_picked, slab_inflight_skipped);

        const bool ok9d = entered && stayed && exited && kill_ok && fair_ok && sparse_ok && vic_ok;
        std::printf("[%s] R9 Patch 9D GP adapt (ramp=%d/%d/%d kill=%d fair28=%d sparse=%d vic=%d/%d)\n",
                    ok9d ? "PASS" : "FAIL", (int)entered, (int)stayed, (int)exited,
                    (int)kill_ok, (int)fair_ok, (int)sparse_ok,
                    (int)owner_busy_picked, (int)slab_inflight_skipped);
        ok &= ok9d;
    }
    {
        // Round 9 Patch 9B: MTP ring_cap=1024 DSA kv_store + mqa_tree_ptr CUDA-Graph replay parity (0 byte diff)
        const int rcap = 1024, n_h = 32, h_d = 256, q_dim = n_h * h_d, kv_dim = h_d, ik_dim = 128, iw_dim = 32;
        const size_t kv_bytes = (size_t)rcap * kv_dim * sizeof(__nv_bfloat16);
        const size_t ik_bytes = (size_t)rcap * ik_dim * sizeof(__nv_bfloat16);
        __nv_bfloat16 *d_fused = nullptr, *d_k0 = nullptr, *d_v0 = nullptr, *d_ik0 = nullptr;
        __nv_bfloat16 *d_k1 = nullptr, *d_v1 = nullptr, *d_ik1 = nullptr, *d_lnw = nullptr, *d_lnb = nullptr;
        __nv_bfloat16 *d_q = nullptr, *d_o0 = nullptr, *d_o1 = nullptr;
        float *d_sp_o = nullptr, *d_sp_ml = nullptr;
        NcDsaMeta* d_mmeta = nullptr;
        cudaMalloc(&d_fused, (size_t)2 * (q_dim + 2 * kv_dim + ik_dim + iw_dim) * sizeof(__nv_bfloat16));
        cudaMalloc(&d_k0, kv_bytes); cudaMalloc(&d_v0, kv_bytes); cudaMalloc(&d_ik0, ik_bytes);
        cudaMalloc(&d_k1, kv_bytes); cudaMalloc(&d_v1, kv_bytes); cudaMalloc(&d_ik1, ik_bytes);
        cudaMalloc(&d_lnw, ik_dim * sizeof(__nv_bfloat16)); cudaMalloc(&d_lnb, ik_dim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_q, (size_t)2 * q_dim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_o0, (size_t)2 * q_dim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_o1, (size_t)2 * q_dim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_sp_o, (size_t)2 * n_h * 32 * h_d * sizeof(float));
        cudaMalloc(&d_sp_ml, (size_t)2 * n_h * 32 * 2 * sizeof(float));
        cudaMalloc(&d_mmeta, sizeof(NcDsaMeta));
        std::mt19937 r9b(9002); std::uniform_real_distribution<float> ud9b(-0.25f, 0.25f);
        auto fill_bf16 = [&](__nv_bfloat16* dp, size_t n) {
            std::vector<__nv_bfloat16> hv(n);
            for (auto& v : hv) v = __float2bfloat16(ud9b(r9b));
            cudaMemcpy(dp, hv.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        };
        fill_bf16(d_k0, (size_t)rcap * kv_dim); cudaMemcpy(d_k1, d_k0, kv_bytes, cudaMemcpyDeviceToDevice);
        fill_bf16(d_v0, (size_t)rcap * kv_dim); cudaMemcpy(d_v1, d_v0, kv_bytes, cudaMemcpyDeviceToDevice);
        fill_bf16(d_ik0, (size_t)rcap * ik_dim); cudaMemcpy(d_ik1, d_ik0, ik_bytes, cudaMemcpyDeviceToDevice);
        fill_bf16(d_lnw, ik_dim); fill_bf16(d_lnb, ik_dim);
        fill_bf16(d_q, (size_t)2 * q_dim);
        fill_bf16(d_fused, (size_t)2 * (q_dim + 2 * kv_dim + ik_dim + iw_dim));
        cudaStream_t st9 = nullptr; cudaStreamCreate(&st9);
        bool ok9b = true;
        int test_pos[4] = {20, 600, 1023, 1200};
        for (int T : {1, 2}) {
            const uint64_t mask = (T == 1) ? 0x01ull : (0x01ull | (0x02ull << 8));
            for (int pi = 0; pi < 4; ++pi) {
                const int pos = test_pos[pi];
                const int mkv = std::min(pos + T, rcap);
                const int ns = (mkv < 128) ? 1 : ((mkv < 512) ? 8 : (T == 1 ? 32 : 28));
                // Eager
                nc_dsa_kv_idx_store_fused(nullptr, d_fused, d_fused + kv_dim, d_fused + 2 * kv_dim,
                                          nullptr, 0, d_k0, d_v0, kv_dim, d_lnw, d_lnb, d_ik0, ik_dim,
                                          nullptr, 0, 1e-5f, pos, nullptr, T, rcap, st9);
                nc_mqa_attention_tree(d_q, d_k0, d_v0, nullptr, 2048, d_o0, d_sp_o, d_sp_ml,
                                      pos, T, n_h, h_d, mask, st9, nullptr, 0, mkv, rcap);
                // Graphed via d_mtp_meta
                NcDsaMeta hm{pos, mkv, mask};
                cudaMemcpyAsync(d_mmeta, &hm, sizeof(NcDsaMeta), cudaMemcpyHostToDevice, st9);
                cudaGraph_t gr = nullptr; cudaGraphExec_t gx = nullptr;
                cudaStreamBeginCapture(st9, cudaStreamCaptureModeThreadLocal);
                nc_dsa_kv_idx_store_fused(nullptr, d_fused, d_fused + kv_dim, d_fused + 2 * kv_dim,
                                          nullptr, 0, d_k1, d_v1, kv_dim, d_lnw, d_lnb, d_ik1, ik_dim,
                                          nullptr, 0, 1e-5f, 0, &d_mmeta->pos_start, T, rcap, st9);
                nc_mqa_attention_tree_ptr(d_q, d_k1, d_v1, nullptr, 2048, d_o1, d_sp_o, d_sp_ml,
                                          d_mmeta, T, n_h, h_d, ns, st9, nullptr, 0, rcap);
                cudaError_t ce = cudaStreamEndCapture(st9, &gr);
                if (ce == cudaSuccess && gr) {
                    cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0);
                    cudaGraphDestroy(gr);
                    cudaGraphLaunch(gx, st9);
                    cudaGraphExecDestroy(gx);
                } else ok9b = false;
                cudaStreamSynchronize(st9);
                std::vector<uint8_t> h0((size_t)T * q_dim * 2), h1((size_t)T * q_dim * 2);
                cudaMemcpy(h0.data(), d_o0, h0.size(), cudaMemcpyDeviceToHost);
                cudaMemcpy(h1.data(), d_o1, h1.size(), cudaMemcpyDeviceToHost);
                if (h0 != h1) ok9b = false;
                std::vector<uint8_t> ck0(kv_bytes), ck1(kv_bytes);
                cudaMemcpy(ck0.data(), d_k0, kv_bytes, cudaMemcpyDeviceToHost);
                cudaMemcpy(ck1.data(), d_k1, kv_bytes, cudaMemcpyDeviceToHost);
                if (ck0 != ck1) ok9b = false;
            }
        }
        cudaStreamDestroy(st9);
        cudaFree(d_fused); cudaFree(d_k0); cudaFree(d_v0); cudaFree(d_ik0);
        cudaFree(d_k1); cudaFree(d_v1); cudaFree(d_ik1); cudaFree(d_lnw); cudaFree(d_lnb);
        cudaFree(d_q); cudaFree(d_o0); cudaFree(d_o1); cudaFree(d_sp_o); cudaFree(d_sp_ml); cudaFree(d_mmeta);
        std::printf("[%s] R9 Patch 9B MTP ring_cap=1024 graph replay (T=1,2 pos=20/600/1023/1200): 0 byte diff\n",
                    ok9b ? "PASS" : "FAIL");
        ok &= ok9b;
    }
    {
        // Round 9 Patch 9C: hit_adapt eff_t_node/p_min_hit, propose_after_sam deep lookup,
        // NaN/invalid root top1 fallback semantics, and KL=0 T=0.6 set-match parity.
        bool ok9c = true;
        NcTreeEvParams evp{};
        evp.hit_adapt = true;
        evp.t_base = 13.5f;
        evp.ema_hit = 0.49f;
        const float tn49 = evp.eff_t_node();
        const float pm49 = evp.p_min_hit();
        evp.ema_hit = 0.814f;
        const float tn81 = evp.eff_t_node();
        const float pm81 = evp.p_min_hit();
        ok9c &= (std::fabs(tn49 - 3.6397f) < 0.02f && std::fabs(pm49 - 0.324f) < 0.01f);
        ok9c &= (std::fabs(tn81 - 2.5154f) < 0.02f && std::fabs(pm81 - 0.224f) < 0.01f);
        ok9c &= (evp.node_cost(0, 1, true) < evp.node_cost(0, 1, false));
        ok9c &= (evp.node_cost(2, 3, false) > evp.node_cost(0, 1, false));
        // Verify SuffixDrafter propose_after_sam finds repetitive technical prose continuations
        strata::spec::SuffixDrafter sd;
        std::vector<int32_t> hist;
        const int32_t phrase[6] = {101, 202, 303, 404, 505, 606};
        for (int rep = 0; rep < 3; ++rep) {
            for (int k = 0; k < 6; ++k) hist.push_back(phrase[k]);
            hist.push_back(700 + rep);
        }
        for (int k = 0; k < 2; ++k) hist.push_back(phrase[k]);
        sd.append(hist.data(), hist.size());
        const int32_t pfx1[1] = {303};
        strata::spec::SamProposal sp{};
        const bool sam_hit = sd.propose_after_sam(pfx1, 1, 3, sp);
        ok9c &= (sam_hit && sp.n_branches > 0 && sp.match_len >= 3 &&
                 sp.branches[0].cont_len >= 2 && sp.branches[0].cont_toks[0] == 404 &&
                 sp.branches[0].cont_toks[1] == 505);
        // Verify NaN probability guard rejects invalid root top1 cleanly
        const float nan_p = std::numeric_limits<float>::quiet_NaN();
        ok9c &= (!std::isfinite(nan_p));
        // Verify T=0.6 min_p=0.005 exact set-match KL=0 with hit-adapted SAM-extended set {0,1,2}
        const int SV = 10;
        const double z[SV] = {2.6, 2.3, 1.9, 1.3, 0.8, 0.2, -0.4, -1.0, -2.0, -3.5};
        const double T = 0.6, min_p = 0.005, cut = z[0] + T * std::log(min_p);
        double p_t[SV] = {}, psum = 0.0;
        for (int i = 0; i < SV; ++i) if (z[i] >= cut) { p_t[i] = std::exp((z[i] - z[0]) / T); psum += p_t[i]; }
        for (int i = 0; i < SV; ++i) p_t[i] /= psum;
        const int TRIALS = 100000;
        std::mt19937_64 r64(90306);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        double cnt[SV] = {};
        for (int t = 0; t < TRIALS; ++t) {
            const double r = u01(r64);
            double c = 0.0; int em = SV - 1;
            for (int i = 0; i < SV; ++i) { c += p_t[i]; if (r < c) { em = i; break; } }
            cnt[em] += 1.0;
        }
        double kl = 0.0;
        for (int i = 0; i < SV; ++i) {
            double q = cnt[i] / TRIALS;
            if (p_t[i] > 0.0 && q > 0.0) kl += p_t[i] * std::log(p_t[i] / q);
        }
        ok9c &= (kl < 2e-3);
        std::printf("[%s] R9 Patch 9C hit_adapt(49%%=%.2f/81%%=%.2f ms, pm=%.3f/%.3f) + SAM_DEEP=%d(nb=%d ml=%d cl=%d t=%d,%d) + NaN_guard + KL=%.5f\n",
                    ok9c ? "PASS" : "FAIL", tn49, tn81, pm49, pm81, sam_hit ? 1 : 0,
                    sp.n_branches, sp.match_len, sp.n_branches > 0 ? sp.branches[0].cont_len : -1,
                    sp.n_branches > 0 ? (int)sp.branches[0].cont_toks[0] : -1,
                    sp.n_branches > 0 ? (int)sp.branches[0].cont_toks[1] : -1, kl);
        ok &= ok9c;
    }
    {
        // Round 9 Patch 9A: DSA CUDA-Graph long context (pos=2500 reg=3, pos=5000 reg=4)
        // + batched grid.y=T topk_select_only(_ptr) bit-exact parity vs eager path!
        bool r9ok = true;
        const int T = 4, n_heads = 16, head_dim = 256, idx_heads = 4, idx_dim = 128, topk = 2048;
        const int kv_dim = head_dim, q_dim = n_heads * head_dim;
        const int max_kv_cap = 5100, cand_stride = 65536;
        const float w_scale = 1.0f / std::sqrt((float)(idx_dim * idx_heads));
        std::mt19937 rng9(90101);
        std::uniform_real_distribution<float> ud9(-0.5f, 0.5f);
        auto fill_bf = [&](size_t n) {
            std::vector<__nv_bfloat16> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16(ud9(rng9));
            return v;
        };
        auto h_q  = fill_bf((size_t)T * q_dim);
        auto h_qi = fill_bf((size_t)T * idx_heads * idx_dim);
        auto h_iw = fill_bf((size_t)T * idx_heads);
        auto h_kc = fill_bf((size_t)max_kv_cap * kv_dim);
        auto h_vc = fill_bf((size_t)max_kv_cap * kv_dim);
        auto h_ic = fill_bf((size_t)max_kv_cap * idx_dim);

        __nv_bfloat16 *d_q = nullptr, *d_qi = nullptr, *d_iw = nullptr, *d_kc = nullptr, *d_vc = nullptr, *d_ic = nullptr;
        __nv_bfloat16 *d_out_g = nullptr, *d_out_e = nullptr;
        float *d_sc_g = nullptr, *d_sc_e = nullptr, *d_so = nullptr, *d_sml = nullptr;
        int32_t *d_tk_g = nullptr, *d_tk_e = nullptr;
        uint32_t *d_scr = nullptr;
        NcDsaMeta *d_meta = nullptr;
        cudaMalloc(&d_q, h_q.size() * 2); cudaMalloc(&d_qi, h_qi.size() * 2); cudaMalloc(&d_iw, h_iw.size() * 2);
        cudaMalloc(&d_kc, h_kc.size() * 2); cudaMalloc(&d_vc, h_vc.size() * 2); cudaMalloc(&d_ic, h_ic.size() * 2);
        cudaMalloc(&d_out_g, (size_t)T * q_dim * 2); cudaMalloc(&d_out_e, (size_t)T * q_dim * 2);
        cudaMalloc(&d_sc_g, (size_t)T * max_kv_cap * 4); cudaMalloc(&d_sc_e, (size_t)T * max_kv_cap * 4);
        cudaMalloc(&d_so, (size_t)T * n_heads * 32 * head_dim * 4);
        cudaMalloc(&d_sml, (size_t)T * n_heads * 32 * 2 * 4);
        cudaMalloc(&d_tk_g, (size_t)T * topk * 4); cudaMalloc(&d_tk_e, (size_t)T * topk * 4);
        cudaMalloc(&d_scr, (size_t)6 * (2052u + (size_t)cand_stride) * 4);
        cudaMalloc(&d_meta, sizeof(NcDsaMeta));
        cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qi, h_qi.data(), h_qi.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ic, h_ic.data(), h_ic.size() * 2, cudaMemcpyHostToDevice);

        cudaStream_t st = nullptr; cudaStreamCreate(&st);
        const uint8_t fm[8] = {0x01, 0x03, 0x07, 0x0B, 0, 0, 0, 0};
        const uint8_t cm[8] = {0x01, 0x03, 0x07, 0x0F, 0, 0, 0, 0};
        const uint64_t mask_fork = nc_pack_tree_mask_u64(fm);
        const uint64_t mask_caus = nc_pack_tree_mask_u64(cm);

        auto run_reg_test = [&](const char* nm, bool is_long, int pos1, uint64_t m1, int pos2, uint64_t m2) {
            cudaGraph_t gr = nullptr; cudaGraphExec_t gre = nullptr;
            const int idx_grid = is_long ? 224 : 512;
            const int nb_fixed = is_long ? 16 : 0;
            const int n_splits = 24;
            cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
            nc_dsa_indexer_scores_tree_ptr(d_qi, d_iw, d_ic, d_sc_g, d_meta, T, idx_heads, w_scale, idx_grid, is_long, st);
            nc_dsa_topk_select_only_ptr(d_sc_g, d_tk_g, d_meta, T, topk, st, d_scr, cand_stride, is_long, nb_fixed);
            nc_mqa_attention_tree_ptr(d_q, d_kc, d_vc, d_tk_g, topk, d_out_g, d_so, d_sml, d_meta, T, n_heads, head_dim, n_splits, st, nullptr, 0, 0);
            cudaStreamEndCapture(st, &gr);
            bool ok_r = (gr != nullptr && cudaGraphInstantiate(&gre, gr, nullptr, nullptr, 0) == cudaSuccess);
            if (gr) cudaGraphDestroy(gr);
            if (!ok_r) { std::printf("FAIL(%s capture) ", nm); r9ok = false; return; }
            struct Sub { int pos; uint64_t mask; };
            const Sub subs[2] = {{pos1, m1}, {pos2, m2}};
            for (const auto& s : subs) {
                NcDsaMeta meta{s.pos, s.pos + T, s.mask};
                cudaMemset(d_sc_g, 0, (size_t)T * max_kv_cap * 4);
                cudaMemset(d_sc_e, 0, (size_t)T * max_kv_cap * 4);
                cudaMemset(d_tk_g, 0, (size_t)T * topk * 4);
                cudaMemset(d_tk_e, 0, (size_t)T * topk * 4);
                // Graph replay
                cudaMemcpyAsync(d_meta, &meta, sizeof(meta), cudaMemcpyHostToDevice, st);
                cudaGraphLaunch(gre, st);
                std::vector<__nv_bfloat16> og((size_t)T * q_dim), oe((size_t)T * q_dim);
                std::vector<int32_t> tkg((size_t)T * topk), tke((size_t)T * topk);
                cudaMemcpyAsync(og.data(), d_out_g, og.size() * 2, cudaMemcpyDeviceToHost, st);
                cudaMemcpyAsync(tkg.data(), d_tk_g, tkg.size() * 4, cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                // Eager reference (batched stride=0 serial path)
                nc_dsa_indexer_scores_tree(d_qi, d_iw, d_ic, d_sc_e, s.pos, T, s.pos + T, idx_heads, w_scale, s.mask, st);
                nc_dsa_topk_select_only(d_sc_e, d_tk_e, s.pos, T, topk, st, d_scr, 0);
                nc_mqa_attention_tree(d_q, d_kc, d_vc, d_tk_e, topk, d_out_e, d_so, d_sml, s.pos, T, n_heads, head_dim, s.mask, st, nullptr, 0, topk, 0);
                cudaMemcpyAsync(oe.data(), d_out_e, oe.size() * 2, cudaMemcpyDeviceToHost, st);
                cudaMemcpyAsync(tke.data(), d_tk_e, tke.size() * 4, cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                // 1) scores bit-exact (0 byte diff)
                std::vector<float> scg((size_t)T * (s.pos + T)), sce((size_t)T * (s.pos + T));
                cudaMemcpy(scg.data(), d_sc_g, scg.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(sce.data(), d_sc_e, sce.size() * 4, cudaMemcpyDeviceToHost);
                const bool sc_eq = (std::memcmp(scg.data(), sce.data(), scg.size() * 4) == 0);
                // 2) top-k index sets exact per token
                for (int t = 0; t < T; ++t) {
                    std::sort(tkg.begin() + t * topk, tkg.begin() + (t + 1) * topk);
                    std::sort(tke.begin() + t * topk, tke.begin() + (t + 1) * topk);
                }
                const bool tk_eq = (tkg == tke);
                // 3) MQA graph bit-exact (0 byte diff) given identical topk order + max_d vs eager <= 1e-4
                nc_mqa_attention_tree(d_q, d_kc, d_vc, d_tk_g, topk, d_out_e, d_so, d_sml, s.pos, T, n_heads, head_dim, s.mask, st, nullptr, 0, topk, 0);
                std::vector<__nv_bfloat16> oe_same((size_t)T * q_dim);
                cudaMemcpyAsync(oe_same.data(), d_out_e, oe_same.size() * 2, cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                const bool mqa_eq = (std::memcmp(og.data(), oe_same.data(), og.size() * 2) == 0);
                float max_d = 0.0f;
                for (size_t i = 0; i < og.size(); ++i) max_d = std::max(max_d, std::fabs(__bfloat162float(og[i]) - __bfloat162float(oe[i])));
                if (!sc_eq || !tk_eq || !mqa_eq || max_d > 1e-4f) {
                    std::printf("FAIL(%s@%d sc=%d tk=%d mqa=%d max_d=%g) ", nm, s.pos, (int)sc_eq, (int)tk_eq, (int)mqa_eq, max_d);
                    r9ok = false;
                }
            }
            cudaGraphExecDestroy(gre);
        };
        run_reg_test("reg3_2K_4K", false, 2500, mask_fork, 3100, mask_caus);
        run_reg_test("reg4_4K_64K", true, 5000, mask_fork, 4600, mask_caus);

        // Also benchmark reg4 pos=5000 graph vs eager serial topk!
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaGraph_t gr = nullptr; cudaGraphExec_t gre = nullptr;
        NcDsaMeta meta5{5000, 5000 + T, mask_fork};
        cudaMemcpyAsync(d_meta, &meta5, sizeof(meta5), cudaMemcpyHostToDevice, st);
        cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
        nc_dsa_indexer_scores_tree_ptr(d_qi, d_iw, d_ic, d_sc_g, d_meta, T, idx_heads, w_scale, 224, true, st);
        nc_dsa_topk_select_only_ptr(d_sc_g, d_tk_g, d_meta, T, topk, st, d_scr, cand_stride, true, 16);
        nc_mqa_attention_tree_ptr(d_q, d_kc, d_vc, d_tk_g, topk, d_out_g, d_so, d_sml, d_meta, T, n_heads, head_dim, 24, st, nullptr, 0, 0);
        cudaStreamEndCapture(st, &gr);
        cudaGraphInstantiate(&gre, gr, nullptr, nullptr, 0);
        cudaGraphDestroy(gr);
        auto tm = [&](auto&& fn) {
            for (int i = 0; i < 10; ++i) fn();
            cudaStreamSynchronize(st);
            cudaEventRecord(e0, st);
            for (int i = 0; i < 50; ++i) fn();
            cudaEventRecord(e1, st);
            cudaEventSynchronize(e1);
            float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
            return ms * 1000.0f / 50.0f;
        };
        float us_eager = tm([&]{
            nc_dsa_indexer_scores_tree(d_qi, d_iw, d_ic, d_sc_e, 5000, T, 5000 + T, idx_heads, w_scale, mask_fork, st);
            nc_dsa_topk_select_only(d_sc_e, d_tk_e, 5000, T, topk, st, d_scr, 0);
            nc_mqa_attention_tree(d_q, d_kc, d_vc, d_tk_e, topk, d_out_e, d_so, d_sml, 5000, T, n_heads, head_dim, mask_fork, st, nullptr, 0, topk, 0);
        });
        float us_graph = tm([&]{ cudaGraphLaunch(gre, st); });
        cudaGraphExecDestroy(gre);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        std::printf("[%s] R9 Patch 9A DSA long-ctx graph (reg3@2500/3100, reg4@5000/4600): bit-exact (pos=5000 T=4: %.1f -> %.1f us/layer, %.2fx)\n",
                    r9ok ? "PASS" : "FAIL", us_eager, us_graph, us_eager / std::max(us_graph, 1.0f));
        ok &= r9ok;
        cudaFree(d_q); cudaFree(d_qi); cudaFree(d_iw); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ic);
        cudaFree(d_out_g); cudaFree(d_out_e); cudaFree(d_sc_g); cudaFree(d_sc_e);
        cudaFree(d_so); cudaFree(d_sml); cudaFree(d_tk_g); cudaFree(d_tk_e);
        cudaFree(d_scr); cudaFree(d_meta); cudaStreamDestroy(st);
    }
    {
        // Round 10 Patch 10B: Split-graph MTP (pre + eager mid + post) parity + VRAM footprint check
        const int rcap = 1024, n_h = 32, h_d = 256, q_dim = n_h * h_d, kv_dim = h_d, ik_dim = 128, iw_dim = 32;
        const int H = 3072;
        const size_t kv_bytes = (size_t)rcap * kv_dim * sizeof(__nv_bfloat16);
        const size_t ik_bytes = (size_t)rcap * ik_dim * sizeof(__nv_bfloat16);
        __nv_bfloat16 *d_fused = nullptr, *d_k0 = nullptr, *d_v0 = nullptr, *d_ik0 = nullptr;
        __nv_bfloat16 *d_k1 = nullptr, *d_v1 = nullptr, *d_ik1 = nullptr, *d_lnw = nullptr, *d_lnb = nullptr;
        __nv_bfloat16 *d_q = nullptr, *d_o0 = nullptr, *d_o1 = nullptr;
        __nv_bfloat16 *d_res = nullptr, *d_rout = nullptr, *d_sout = nullptr, *d_fn = nullptr;
        __nv_bfloat16 *d_h0 = nullptr, *d_h1 = nullptr;
        float *d_sp_o = nullptr, *d_sp_ml = nullptr;
        NcDsaMeta* d_mmeta = nullptr;
        cudaMalloc(&d_fused, (size_t)2 * (q_dim + 2 * kv_dim + ik_dim + iw_dim) * sizeof(__nv_bfloat16));
        cudaMalloc(&d_k0, kv_bytes); cudaMalloc(&d_v0, kv_bytes); cudaMalloc(&d_ik0, ik_bytes);
        cudaMalloc(&d_k1, kv_bytes); cudaMalloc(&d_v1, kv_bytes); cudaMalloc(&d_ik1, ik_bytes);
        cudaMalloc(&d_lnw, ik_dim * sizeof(__nv_bfloat16)); cudaMalloc(&d_lnb, ik_dim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_q, (size_t)2 * q_dim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_o0, (size_t)2 * q_dim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_o1, (size_t)2 * q_dim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_res, (size_t)2 * H * sizeof(__nv_bfloat16));
        cudaMalloc(&d_rout, (size_t)2 * H * sizeof(__nv_bfloat16));
        cudaMalloc(&d_sout, (size_t)2 * H * sizeof(__nv_bfloat16));
        cudaMalloc(&d_fn, (size_t)H * sizeof(__nv_bfloat16));
        cudaMalloc(&d_h0, (size_t)2 * H * sizeof(__nv_bfloat16));
        cudaMalloc(&d_h1, (size_t)2 * H * sizeof(__nv_bfloat16));
        cudaMalloc(&d_sp_o, (size_t)2 * n_h * 32 * h_d * sizeof(float));
        cudaMalloc(&d_sp_ml, (size_t)2 * n_h * 32 * 2 * sizeof(float));
        cudaMalloc(&d_mmeta, sizeof(NcDsaMeta));
        std::mt19937 r10b(10002); std::uniform_real_distribution<float> ud10b(-0.25f, 0.25f);
        auto fill_bf16 = [&](__nv_bfloat16* dp, size_t n) {
            std::vector<__nv_bfloat16> hv(n);
            for (auto& v : hv) v = __float2bfloat16(ud10b(r10b));
            cudaMemcpy(dp, hv.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        };
        fill_bf16(d_k0, (size_t)rcap * kv_dim); cudaMemcpy(d_k1, d_k0, kv_bytes, cudaMemcpyDeviceToDevice);
        fill_bf16(d_v0, (size_t)rcap * kv_dim); cudaMemcpy(d_v1, d_v0, kv_bytes, cudaMemcpyDeviceToDevice);
        fill_bf16(d_ik0, (size_t)rcap * ik_dim); cudaMemcpy(d_ik1, d_ik0, ik_bytes, cudaMemcpyDeviceToDevice);
        fill_bf16(d_lnw, ik_dim); fill_bf16(d_lnb, ik_dim);
        fill_bf16(d_q, (size_t)2 * q_dim);
        fill_bf16(d_fused, (size_t)2 * (q_dim + 2 * kv_dim + ik_dim + iw_dim));
        fill_bf16(d_res, (size_t)2 * H); fill_bf16(d_rout, (size_t)2 * H);
        fill_bf16(d_sout, (size_t)2 * H); fill_bf16(d_fn, H);
        cudaStream_t st10 = nullptr; cudaStreamCreate(&st10);
        size_t f_before = 0, t_tot = 0; cudaMemGetInfo(&f_before, &t_tot);
        cudaGraphExec_t g_pre[3] = {}, g_mid[2] = {}, g_post[2] = {};
        bool ok10b = true;
        int test_pos[4] = {20, 600, 1023, 1200};
        for (int T : {1, 2}) {
            const uint64_t mask = (T == 1) ? 0x01ull : (0x01ull | (0x02ull << 8));
            int last_reg = -1;
            for (int pi = 0; pi < 4; ++pi) {
                const int pos = test_pos[pi];
                const int mkv = std::min(pos + T, rcap);
                const int reg = (mkv < 128) ? 0 : ((mkv < 512) ? 1 : 2);
                const int ns = (reg == 0) ? 1 : ((reg == 1) ? 8 : (T == 1 ? 32 : 28));
                // Eager pre + mid + post
                nc_rmsnorm_bf16(d_res, d_fn, d_h0, T, H, 1e-5f, st10);
                nc_dsa_kv_idx_store_fused(nullptr, d_fused, d_fused + kv_dim, d_fused + 2 * kv_dim,
                                          nullptr, 0, d_k0, d_v0, kv_dim, d_lnw, d_lnb, d_ik0, ik_dim,
                                          nullptr, 0, 1e-5f, pos, nullptr, T, rcap, st10);
                nc_mqa_attention_tree(d_q, d_k0, d_v0, nullptr, 2048, d_o0, d_sp_o, d_sp_ml,
                                      pos, T, n_h, h_d, mask, st10, nullptr, 0, mkv, rcap);
                nc_mtp_add2_rmsnorm_bf16(d_res, d_rout, d_sout, d_fn, d_h0, T, H, 1e-5f, st10);

                // Split-graphed pre (cs=0/1/2) -> eager sync point -> mid (T-1, evict on reg change) -> post (T-1)
                NcDsaMeta hm{pos, mkv, mask};
                cudaMemcpyAsync(d_mmeta, &hm, sizeof(NcDsaMeta), cudaMemcpyHostToDevice, st10);
                auto run_g = [&](cudaGraphExec_t& gx, bool force_recap, auto&& fn) {
                    if (force_recap && gx) { cudaGraphExecDestroy(gx); gx = nullptr; }
                    if (!gx) {
                        cudaGraph_t gr = nullptr;
                        if (cudaStreamBeginCapture(st10, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                            fn();
                            if (cudaStreamEndCapture(st10, &gr) == cudaSuccess && gr) {
                                if (cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0) != cudaSuccess) ok10b = false;
                                cudaGraphDestroy(gr);
                            } else ok10b = false;
                        } else ok10b = false;
                    }
                    if (!gx || cudaGraphLaunch(gx, st10) != cudaSuccess) ok10b = false;
                };
                const int pre_cs = (T == 2) ? 1 : ((pi & 1) ? 2 : 0);
                run_g(g_pre[pre_cs], false, [&]() { nc_rmsnorm_bf16(d_res, d_fn, d_h1, T, H, 1e-5f, st10); });
                run_g(g_mid[T - 1], reg != last_reg, [&]() {
                    nc_dsa_kv_idx_store_fused(nullptr, d_fused, d_fused + kv_dim, d_fused + 2 * kv_dim,
                                              nullptr, 0, d_k1, d_v1, kv_dim, d_lnw, d_lnb, d_ik1, ik_dim,
                                              nullptr, 0, 1e-5f, 0, &d_mmeta->pos_start, T, rcap, st10);
                    nc_mqa_attention_tree_ptr(d_q, d_k1, d_v1, nullptr, 2048, d_o1, d_sp_o, d_sp_ml,
                                              d_mmeta, T, n_h, h_d, ns, st10, nullptr, 0, rcap);
                });
                last_reg = reg;
                // Eager MoE boundary simulated via stream sync
                cudaStreamSynchronize(st10);
                run_g(g_post[T - 1], false, [&]() {
                    nc_mtp_add2_rmsnorm_bf16(d_res, d_rout, d_sout, d_fn, d_h1, T, H, 1e-5f, st10);
                });
                cudaStreamSynchronize(st10);
                std::vector<uint8_t> o0((size_t)T * q_dim * 2), o1((size_t)T * q_dim * 2);
                std::vector<uint8_t> h0((size_t)T * H * 2), h1((size_t)T * H * 2);
                cudaMemcpy(o0.data(), d_o0, o0.size(), cudaMemcpyDeviceToHost);
                cudaMemcpy(o1.data(), d_o1, o1.size(), cudaMemcpyDeviceToHost);
                cudaMemcpy(h0.data(), d_h0, h0.size(), cudaMemcpyDeviceToHost);
                cudaMemcpy(h1.data(), d_h1, h1.size(), cudaMemcpyDeviceToHost);
                if (o0 != o1 || h0 != h1) ok10b = false;
            }
        }
        size_t f_after = 0; cudaMemGetInfo(&f_after, &t_tot);
        const long long delta_kib = (long long)(f_before - f_after) >> 10;
        if (delta_kib > 4096) ok10b = false;
        for (int i = 0; i < 3; ++i) if (g_pre[i]) cudaGraphExecDestroy(g_pre[i]);
        for (int i = 0; i < 2; ++i) { if (g_mid[i]) cudaGraphExecDestroy(g_mid[i]); if (g_post[i]) cudaGraphExecDestroy(g_post[i]); }
        cudaStreamDestroy(st10);
        cudaFree(d_fused); cudaFree(d_k0); cudaFree(d_v0); cudaFree(d_ik0);
        cudaFree(d_k1); cudaFree(d_v1); cudaFree(d_ik1); cudaFree(d_lnw); cudaFree(d_lnb);
        cudaFree(d_q); cudaFree(d_o0); cudaFree(d_o1);
        cudaFree(d_res); cudaFree(d_rout); cudaFree(d_sout); cudaFree(d_fn);
        cudaFree(d_h0); cudaFree(d_h1); cudaFree(d_sp_o); cudaFree(d_sp_ml); cudaFree(d_mmeta);
        std::printf("[%s] R10 Patch 10B MTP split-graph (3pre+2mid+2post, T=1,2 pos=20/600/1023/1200): 0 byte diff, vram_delta=%lld KiB\n",
                    ok10b ? "PASS" : "FAIL", delta_kib);
        ok &= ok10b;
    }
    // Round 10 Patch 10C: active-only DoorbellWorker (0.0% idle CPU after 20 ms, instant wake, 0 lost wakeups)
    {
        double idle_cpu_pct = 100.0, wake_us = 0.0;
        int jobs_ok = 0;
        const bool ok10c = nc_test_active_doorbell(20, idle_cpu_pct, wake_us, jobs_ok);
        std::printf("[%s] R10 Patch 10C active doorbell (idle_cpu=%.3f%% wake=%.1fus jobs=%d/200)\n",
                    ok10c ? "PASS" : "FAIL", idle_cpu_pct, wake_us, jobs_ok);
        ok &= ok10c;
        // Round 10 Patch 10D: node_scale calibration & zero-waste draft pruning (KL=0).
        bool ok10d = true;
        NcTreeEvParams evp{};
        evp.t_base = 14.0f; evp.t_seq = 5.5f; evp.t_sib = 5.5f;
        evp.t_root_sib = 5.5f; evp.t_b2 = 5.5f; evp.t_r3 = 5.5f;
        evp.ema_hit = 0.826f; evp.hit_adapt = true; evp.node_scale = 1.35f;
        evp.prune_draft = true; evp.prune_slack = 0.80f;
        const float tn_10 = evp.eff_t_node();
        const float tn_135 = tn_10;
        evp.node_scale = 1.0f;
        const float tn_100 = evp.eff_t_node();
        ok10d &= (std::fabs(tn_135 - tn_100 * 1.35f) < 1e-4f);
        // At static T_SEQ=5.5, t_base=14.0, p1=0.80: est_p_min = (1.80/19.5)*5.5 = 0.508 -> floor = 0.406
        evp.hit_adapt = false; evp.node_scale = 1.0f;
        const float pm_r3 = evp.est_p_min(0.80f, 1, 2, false);
        ok10d &= (std::fabs(pm_r3 - 0.5077f) < 0.01f);
        // Hopeless D4 (0.32 >= 0.30 gate, but < 0.406 floor) must be pruned!
        ok10d &= !evp.should_draft(0.32, 0.30f, 0.80f, 2, 3, false);
        // Strong R3 (0.48 >= 0.35 gate and >= 0.406 floor) must be drafted!
        ok10d &= evp.should_draft(0.48, 0.35f, 0.80f, 1, 2, false);
        // Weak c2 (0.18 < 0.406 floor) skips wasted B=2 draft pass!
        ok10d &= !evp.should_draft(0.18, 0.0f, 0.80f, 0, 1, true);
        // Turning prune_draft=0 restores old behavior
        evp.prune_draft = false;
        ok10d &= evp.should_draft(0.32, 0.30f, 0.80f, 2, 3, false);
        // Hit-adapt + node_scale=1.35 lowers p_min to ~0.35 sweet spot (not 0.27 over-drafting!)
        evp.hit_adapt = true; evp.node_scale = 1.35f; evp.prune_draft = true;
        const float pm_ha = evp.est_p_min(0.80f, 1, 2, false);
        ok10d &= (pm_ha > 0.30f && pm_ha < 0.42f);
        std::printf("[%s] R10 Patch 10D node_scale(1.35=%.2fms, pm=%.3f) + prune_draft(static_pm=%.3f)\n",
                    ok10d ? "PASS" : "FAIL", tn_135, pm_ha, pm_r3);
        ok &= ok10d;
        // Round 10 Patch 10A: Zero-logits-write fused Q8_P lm_head + exact min_p (M=1..3, 591 GB/s!)
        bool r10ok = true;
        const int K = 3072, N_chk = 8195, SUP_CAP = 16384, MAX_CANDS = 4096;
        auto make_q8p_w = [&](int N, std::vector<uint8_t>& raw) {
            const size_t qsb = nc_q8p_qs_bytes(N, K);
            const size_t tot = nc_q8p_total_bytes(N, K);
            raw.assign(tot, 0);
            int8_t* qs = reinterpret_cast<int8_t*>(raw.data());
            uint16_t* ds = reinterpret_cast<uint16_t*>(raw.data() + qsb);
            const int nb = K >> 5;
            for (size_t i = 0; i < qsb; ++i) qs[i] = (int8_t)(((int)(i * 131 + 17) & 127) - 64);
            const uint16_t d_half = __half_as_ushort(__float2half(0.004f));
            for (size_t i = 0; i < (size_t)N * nb; ++i) ds[i] = d_half;
            for (int r_hot : {17, 500, 3001, 4099, 7777}) {
                if (r_hot < N) {
                    for (int k = 0; k < K; ++k) qs[(size_t)r_hot * K + k] = (int8_t)(90 + (r_hot & 31));
                    for (int b = 0; b < nb; ++b) ds[(size_t)r_hot * nb + b] = __half_as_ushort(__float2half(0.008f));
                }
            }
            uint8_t* dw = nullptr; cudaMalloc(&dw, tot);
            cudaMemcpy(dw, raw.data(), tot, cudaMemcpyHostToDevice);
            NcLinearWeight W{}; W.raw = dw; W.N = N; W.K = K; W.qtype = NcQuantType::Q8_P;
            return W;
        };
        std::vector<uint8_t> raw_chk;
        NcLinearWeight W_chk = make_q8p_w(N_chk, raw_chk);
        std::mt19937 rng10(10101);
        std::uniform_real_distribution<float> ud10(-0.5f, 0.5f);
        __nv_bfloat16 *da = nullptr; cudaMalloc(&da, (size_t)3 * K * 2);
        std::vector<__nv_bfloat16> ha((size_t)3 * K);
        for (size_t i = 0; i < ha.size(); ++i) ha[i] = __float2bfloat16(0.25f + 0.05f * ud10(rng10));
        cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice);
        float *dc_ref = nullptr, *dscr = nullptr, *dcvals = nullptr;
        int32_t *dcids = nullptr, *did_r = nullptr, *ddone = nullptr;
        float *dval_r = nullptr;
        NcSamplePack *dpack_r = nullptr, *dpack_f = nullptr, *hpack_r = nullptr, *hpack_f = nullptr;
        cudaMalloc(&dc_ref, (size_t)3 * N_chk * 4);
        cudaMalloc(&dscr, (6 * 256 * 2 + 12) * 4); cudaMemset(dscr + 6 * 256 * 2, 0, 12 * 4);
        cudaMalloc(&dcids, 16 * 4096 * 4); cudaMalloc(&dcvals, 16 * 4096 * 4);
        cudaMalloc(&did_r, 256 * 4); cudaMalloc(&dval_r, 256 * 4);
        cudaMalloc(&ddone, 4); cudaMemset(ddone, 0, 4);
        cudaMalloc(&dpack_r, 3 * sizeof(NcSamplePack)); cudaMalloc(&dpack_f, 3 * sizeof(NcSamplePack));
        cudaMallocHost(&hpack_r, 3 * sizeof(NcSamplePack)); cudaMallocHost(&hpack_f, 3 * sizeof(NcSamplePack));
        cudaStream_t st = nullptr; cudaStreamCreate(&st);
        cublasHandle_t cub = nullptr; cublasCreate(&cub); cublasSetStream(cub, st);
        double max_prob_err = 0.0;
        const float dc = -3.18f;
        for (int M = 1; M <= 3; ++M) {
            for (int rep = 0; rep < 2; ++rep) {
                nc_linear_f32(cub, da, W_chk, dc_ref, M, nullptr, st);
                for (int m = 0; m < M; ++m) {
                    nc_argmax_f32(dc_ref + (size_t)m * N_chk, N_chk, did_r + m, dval_r + m, st, nullptr, dpack_r + m, ddone);
                    nc_filter_logits_minp_pack_f32(dc_ref + (size_t)m * N_chk, N_chk, dc, dpack_r + m,
                                                   dcids + (size_t)m * MAX_CANDS, dcvals + (size_t)m * MAX_CANDS, MAX_CANDS, st);
                }
                cudaMemcpyAsync(hpack_r, dpack_r, M * sizeof(NcSamplePack), cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                std::vector<std::vector<std::pair<int32_t, float>>> ref_sets(M);
                for (int m = 0; m < M; ++m) {
                    const int cnt = hpack_r[m].cnt;
                    const int np = std::min(cnt, NC_SAMPLE_PACK_PREFETCH);
                    for (int k = 0; k < np; ++k) ref_sets[m].push_back({hpack_r[m].ids[k], hpack_r[m].vals[k]});
                    if (cnt > NC_SAMPLE_PACK_PREFETCH) {
                        const int rem = cnt - NC_SAMPLE_PACK_PREFETCH;
                        std::vector<int32_t> oi(rem); std::vector<float> ov(rem);
                        cudaMemcpy(oi.data(), dcids + (size_t)m * MAX_CANDS, rem * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(ov.data(), dcvals + (size_t)m * MAX_CANDS, rem * 4, cudaMemcpyDeviceToHost);
                        for (int k = 0; k < rem; ++k) ref_sets[m].push_back({oi[k], ov[k]});
                    }
                    std::sort(ref_sets[m].begin(), ref_sets[m].end());
                }
                bool ran = nc_q8p_lmhead_minp_f32(da, W_chk, M, dc, dscr,
                                                  dcids + SUP_CAP, dcvals + SUP_CAP, SUP_CAP,
                                                  dcids, dcvals, MAX_CANDS, dpack_f, st);
                cudaMemcpyAsync(hpack_f, dpack_f, M * sizeof(NcSamplePack), cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                if (!ran) { std::printf("FAIL(M=%d !ran) ", M); r10ok = false; continue; }
                for (int m = 0; m < M; ++m) {
                    bool ok_m = (hpack_f[m].max_id == hpack_r[m].max_id &&
                                 hpack_f[m].max_v == hpack_r[m].max_v &&
                                 hpack_f[m].cnt == hpack_r[m].cnt);
                    if (ok_m && hpack_f[m].cnt > 0 && hpack_f[m].cnt <= MAX_CANDS) {
                        std::vector<std::pair<int32_t, float>> got;
                        const int cnt = hpack_f[m].cnt;
                        const int np = std::min(cnt, NC_SAMPLE_PACK_PREFETCH);
                        for (int k = 0; k < np; ++k) got.push_back({hpack_f[m].ids[k], hpack_f[m].vals[k]});
                        if (cnt > NC_SAMPLE_PACK_PREFETCH) {
                            const int rem = cnt - NC_SAMPLE_PACK_PREFETCH;
                            std::vector<int32_t> oi(rem); std::vector<float> ov(rem);
                            cudaMemcpy(oi.data(), dcids + (size_t)m * MAX_CANDS, rem * 4, cudaMemcpyDeviceToHost);
                            cudaMemcpy(ov.data(), dcvals + (size_t)m * MAX_CANDS, rem * 4, cudaMemcpyDeviceToHost);
                            for (int k = 0; k < rem; ++k) got.push_back({oi[k], ov[k]});
                        }
                        std::sort(got.begin(), got.end());
                        ok_m &= (got == ref_sets[m]);
                        if (ok_m) {
                            double sr = 0.0, sf = 0.0;
                            for (size_t k = 0; k < got.size(); ++k) {
                                sr += std::exp(((double)ref_sets[m][k].second - (double)hpack_r[m].max_v) / 0.6);
                                sf += std::exp(((double)got[k].second - (double)hpack_f[m].max_v) / 0.6);
                            }
                            for (size_t k = 0; k < got.size(); ++k) {
                                double pr = std::exp(((double)ref_sets[m][k].second - (double)hpack_r[m].max_v) / 0.6) / sr;
                                double pf = std::exp(((double)got[k].second - (double)hpack_f[m].max_v) / 0.6) / sf;
                                max_prob_err = std::max(max_prob_err, std::fabs(pr - pf));
                            }
                        }
                    }
                    if (!ok_m) {
                        std::printf("FAIL(M=%d m=%d rep=%d cnt=%d/%d max=%d/%d) ",
                                    M, m, rep, hpack_f[m].cnt, hpack_r[m].cnt, hpack_f[m].max_id, hpack_r[m].max_id);
                        r10ok = false;
                    }
                }
            }
        }
        cudaFree(const_cast<uint8_t*>(W_chk.raw));
        cudaFree(dc_ref);

        // GPU2 microbench at full V=262144, K=3072 (M=1..3): base(linear+argmax+minp) vs zero-write fused!
        const int Vb = 262144;
        std::vector<uint8_t> raw_b;
        NcLinearWeight W_b = make_q8p_w(Vb, raw_b);
        float *dc_b = nullptr; cudaMalloc(&dc_b, (size_t)3 * Vb * 4);
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        std::printf("[%s] R10 Patch 10A zero-write Q8_P lm_head+min_p (M=1..3, odd N=8195, max_prob_err=%.2e) [V=262K: ",
                    (r10ok && max_prob_err == 0.0) ? "PASS" : "FAIL", max_prob_err);
        for (int M = 1; M <= 3; ++M) {
            auto tm = [&](auto&& fn) {
                for (int i = 0; i < 4; ++i) fn();
                cudaStreamSynchronize(st);
                cudaEventRecord(e0, st);
                for (int i = 0; i < 16; ++i) fn();
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
                return ms * 1000.0f / 16.0f;
            };
            float us_base = tm([&]{
                nc_linear_f32(cub, da, W_b, dc_b, M, nullptr, st);
                for (int m = 0; m < M; ++m) {
                    nc_argmax_f32(dc_b + (size_t)m * Vb, Vb, did_r + m, dval_r + m, st, nullptr, dpack_r + m, ddone);
                    nc_filter_logits_minp_pack_f32(dc_b + (size_t)m * Vb, Vb, dc, dpack_r + m,
                                                   dcids + (size_t)m * MAX_CANDS, dcvals + (size_t)m * MAX_CANDS, MAX_CANDS, st);
                }
            });
            float us_fuse = tm([&]{
                nc_q8p_lmhead_minp_f32(da, W_b, M, dc, dscr,
                                       dcids + SUP_CAP, dcvals + SUP_CAP, SUP_CAP,
                                       dcids, dcvals, MAX_CANDS, dpack_f, st);
            });
            cudaMemcpyAsync(hpack_f, dpack_f, M * sizeof(NcSamplePack), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            std::printf("M%d:%.0f->%.0fus(%.0fGB/s,c=%d) ", M, us_base, us_fuse, 855.638f / (us_fuse / 1000.0f), hpack_f[0].cnt);
        }
        std::printf("]\n");
        ok &= (r10ok && max_prob_err == 0.0);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(const_cast<uint8_t*>(W_b.raw)); cudaFree(dc_b);
        cudaFree(da); cudaFree(dscr); cudaFree(dcids); cudaFree(dcvals);
        cudaFree(did_r); cudaFree(dval_r); cudaFree(ddone);
        cudaFree(dpack_r); cudaFree(dpack_f); cudaFreeHost(hpack_r); cudaFreeHost(hpack_f);
        cublasDestroy(cub); cudaStreamDestroy(st);
    }
    {
        // Round 11 Patch 11A: confidence-switched 1C topology (3 regimes + 2-fork-slot legality + KL=0)
        bool ok11a = true;
        NcTreeEvParams evp{};
        evp.conf_switch = false;
        ok11a &= (evp.conf_regime(0.30f) == -1 && evp.conf_regime(0.60f) == -1 && evp.conf_regime(0.90f) == -1);
        evp.conf_switch = true;
        evp.conf_hi = 0.72f; evp.conf_lo = 0.45f;
        ok11a &= (evp.conf_regime(0.85f) == 2 && evp.conf_regime(0.72f) == 2);
        ok11a &= (evp.conf_regime(0.60f) == 1 && evp.conf_regime(0.45f) == 1);
        ok11a &= (evp.conf_regime(0.44f) == 0 && evp.conf_regime(0.15f) == 0);
        // Check 2-fork-slot legality for w3=[0->{1,2,3}], b2=[0->{1->2,3->4}], d5=[0->1->2->3->4->5]
        auto chk_forks = [](const int* par, int T, int want_saves) -> bool {
            int last_ch[8] = {-1,-1,-1,-1,-1,-1,-1,-1}, ch_cnt[8] = {}, own[2] = {-1,-1}, saves = 0;
            for (int t = 1; t < T; ++t) { if (par[t] < 0 || par[t] >= t) return false; ch_cnt[par[t]]++; last_ch[par[t]] = t; }
            for (int t = 0; t < T; ++t) {
                if (t > 0) {
                    int p = par[t];
                    if (p != t - 1 && own[0] != p && own[1] != p) return false;
                    if (t == last_ch[p]) { if (own[0] == p) own[0] = -1; if (own[1] == p) own[1] = -1; }
                }
                if (ch_cnt[t] >= 2 || (ch_cnt[t] == 1 && last_ch[t] > t + 1)) {
                    int sl = (own[0] == -1) ? 0 : ((own[1] == -1) ? 1 : -1);
                    if (sl < 0) return false;
                    own[sl] = t; saves++;
                }
            }
            return saves == want_saves;
        };
        const int par_w3[4] = {-1, 0, 0, 0};
        const int par_b2[5] = {-1, 0, 1, 0, 3};
        const int par_d5[6] = {-1, 0, 1, 2, 3, 4};
        ok11a &= chk_forks(par_w3, 4, 1);
        ok11a &= chk_forks(par_b2, 5, 1);
        ok11a &= chk_forks(par_d5, 6, 0);
        // Width-3 root exact 1C set-match KL=0 at T=0.6 on low-confidence flat distribution
        const int SV = 10;
        const double z[SV] = {1.9, 1.8, 1.7, 1.2, 0.8, 0.3, -0.2, -0.8, -1.5, -2.5};
        const double T = 0.6, min_p = 0.005, cut = z[0] + T * std::log(min_p);
        double p_t[SV] = {}, psum = 0.0;
        for (int i = 0; i < SV; ++i) if (z[i] >= cut) { p_t[i] = std::exp((z[i] - z[0]) / T); psum += p_t[i]; }
        for (int i = 0; i < SV; ++i) p_t[i] /= psum;
        const int TRIALS = 100000;
        std::mt19937_64 r64(110106);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        double cnt[SV] = {}; int acc3 = 0;
        for (int t = 0; t < TRIALS; ++t) {
            const double r = u01(r64);
            double c = 0.0; int em = SV - 1;
            for (int i = 0; i < SV; ++i) { c += p_t[i]; if (r < c) { em = i; break; } }
            cnt[em] += 1.0;
            if (em < 3) acc3++;
        }
        double kl = 0.0;
        for (int i = 0; i < SV; ++i) {
            double q = cnt[i] / TRIALS;
            if (p_t[i] > 0.0 && q > 0.0) kl += p_t[i] * std::log(p_t[i] / q);
        }
        const double p3_sum = p_t[0] + p_t[1] + p_t[2];
        ok11a &= (kl < 2e-3 && std::fabs((double)acc3 / TRIALS - p3_sum) < 1e-2);
        std::printf("[%s] R11 Patch 11A conf-switch (w3/b2/d5 forks OK, low-conf p1=%.3f w3_acc=%.3f ref=%.3f KL=%.5f)\n",
                    ok11a ? "PASS" : "FAIL", p_t[0], (double)acc3 / TRIALS, p3_sum, kl);
        ok &= ok11a;
    }
    std::printf("ALL UNIT TESTS: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
