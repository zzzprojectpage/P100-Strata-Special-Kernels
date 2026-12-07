# Qwen4-35B-A3B (`UD-Q4_K_XL` & `UD-Q6_K_XL`) + DFlash2 + `Q8_0` Engram on Tesla P100 (`sm_60`) — Engineering & Benchmark Report

Date: 2026-12-04  
Hardware: 1× NVIDIA Tesla P100-PCIE-16GB (`sm_60`, 1328/715 MHz locked), Intel Xeon E5-2697 v3 (14C/28T Haswell AVX2), 125 GiB RAM, CUDA 12.9 (`/home/test/cuda-12.9`).

---

## 1. Installed Assets & Build
- **Models**: `unsloth/Qwen4-35B-A3B-GGUF`
  - `UD-Q4_K_XL`: 40-layer trunk `/mnt/models/strata-data/qwen4-35b-q4kxl/models/qwen4-35b-a3b-ud-q4kxl-trunk40.gguf`, native pack `/mnt/models/strata-data/qwen4-35b-q4kxl/packs/ud-q4kxl`
  - `UD-Q6_K_XL` (all 40 layers `Q6_K/Q6_K` experts): 40-layer trunk `/mnt/models/strata-data/qwen4-35b-q6kxl/models/qwen4-35b-a3b-ud-q6kxl-trunk40.gguf`, native pack `/mnt/models/strata-data/qwen4-35b-q6kxl/packs/ud-q6kxl`
  - **Shared `Q8_0` Engram (PLE) locked in RAM (`--ple-io ram`)**: `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` (`21.76 GB`, 160,003,584 rows, locks in 0.6 s; replaces shard-2's lower-precision engram for both Q4 and Q6)
  - **Shared DFlash2 drafter**: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), packed via `dflash2_pack.py --q4_0 --q4_0-selector` into `qwen4-35b-a3b-dflash2.q4_0-selq4.pack` (`213 MiB`; `281 MiB` total VRAM incl. buffers + `44.5 MiB` `Q4_0` 40,525-token draft head)
  - **Shared own-tower CPU vision**: `mmproj-F16.gguf` + `/mnt/models/strata/Strata-qwen4/build-vision/bin/strata-vision`
  - **Trained 40×256 expert routing profile**: `expert-profile-qwen4-40x256.bin` (82 KB)
- **Strata `v0.2.25` tree**: `/mnt/models/strata/Strata-qwen4` (branch `qwen4-p100`, upstream PRs `#7774`, `#7782`, `#7783`, `#7786` + custom `sm_60` / DFlash2 / AVX2 `Q6_K` commits)
  - Tuned P100 binary: `/mnt/models/strata/Strata-qwen4/build-q4lite-sm60/strata` (`-DSTRATA_GEOMETRY=q4_lite -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_Q6K_EXPERTS=ON`)

---

## 2. Custom Tesla P100 (`sm_60`), Qwen4 DFlash2, & AVX2 `Q6_K` Optimizations

### Phase A: Base Pascal `sm_60` `q4_lite` Kernels (14 files)
1. **Full-rate XMAD `dp4a` (`dp4a.hpp`)**: bit-exact replacement for slow VMAD emulation on `sm_60`.
2. **XMAD K-quant / `Q4_0` / `Q8_0` / `IQ4_NL` dense MMVQ (`kq_dense_sm60.cuh`, `native_mmvq.cu`)**: covers all dense `Q8_0` projections, `Q6_K` LM head, and `Q4_0` projections (`native_dense_parity` & `native_dense_types_parity`: 0 failures).
3. **XMAD grouped MoE experts (`kq_expert_sm60.cuh`, `iq_kernels.cu`)**: fused `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_NL` gate+up+SwiGLU+`q8_1` and `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_NL` down kernels (+8% to +29% micro-bench speedup, 0 of 6,144 floats differ vs reference).
4. **Generalized Pascal `HC_Q8` kernels (`fused_gr.cu`, `STRATA_GR_Q8_SM60=3`)**: generalized to `(LR % 64) == 0` (`q4_lite` `LR=256`, `N=2048`), 2-launch `down` (136 CTAs) + `up` (128 CTAs).
5. **Warp-level 256×8 MoE router (`verify.cpp`, `layer.cpp`, `mtp.cpp`)**: wired `native_router_topk(256, 8)` (router overhead `3.20 ms → 1.00 ms/window`, unlocks `STRATA_LFUSE=1`).
6. **Fixed upstream `G=8` bug in `qsa_pattn.cu` (`STRATA_PATTN_SM60=1`)**: exact `G=8` XOR butterfly reduction (`qsa_pattn_parity` 468/468 cases, 0 bits differ across 19.6M outputs).
7. **GP100 18.7 TFLOPS HFMA2 prefill GEMM & QSA block scorers (`gemm.cu`, `qsa_select.cu`, `verify_kernels.cu`)**: `STRATA_HGEMM_SM60=3` (dense + DMA-free Split-K MoE), `STRATA_SELECT_SIMT=3` (6.3× faster, 256/256 identical selections), `STRATA_SCORES_DX_HFMA2=1`, `STRATA_ARGMAX_ROWS_SM70=1`.

### Phase B: Qwen4 DFlash2 Port + GP100 `HFMA2` + `Q4_0` Draft Head + AVX2 `Q6_K` + `Q6_K NCM=4` (15 files, `03-qwen4-dflash2-hfma2-avx2-q6k.patch`)
8. **Qwen4 DFlash2 engine port & prompt `block-input` taps (`dflash2.hpp`, `dflash2.cpp`, `dflash2.cu`, `prefill.hpp`, `prefill.cpp`, `generate.cpp`)**:
   - Extended DFlash2 geometry & dynamic ring log/rebuild to support Qwen4 (`N=2048, NH=16, NKV=2, GQA=8, I=6144, dyn_stride=512`).
   - Wired missing `block-input` prompt-path tap writes in `prefill.cpp` (`run_impl` and `lm_run`), raising Qwen4 DFlash2 draft acceptance from broken ~5% to ~70–87%.
9. **GP100 18.7 TFLOPS FP16 `HFMA2` DFlash2 `Q4_0` GEMM (`dflash2.cu`, `STRATA_DF2_HFMA2=1`)**:
   - Added `gemm4_sm60_smem_kernel` (bit-exact XMAD default, replaces `REG:128` kernel) and `gemm4_sm60_hfma2_kernel` (`STRATA_DF2_HFMA2=1`) using IEEE-754 FP16 bit-packing (`0x6400 | q - 1032.0h` for nibbles, `0x4800 | (x ^ 0x80) - 9.0h` for `q8_1` activations).
   - Compiled to `REG:64, STACK:0, SHARED:8704` (50% occupancy on GP100), cutting DFlash2 GEMM latency by **-31.5%** (`dflash2_parity` total forward: `2.242 ms → 1.988 ms`, 7/7 exact token match, `cos = 0.999`).
10. **`Q4_0` DFlash2 draft head (`dflash2.cpp`, `STRATA_DF2_HEAD_Q4=1`)**:
    - Re-quantizes the 40,525 gathered `Q8_0` draft head rows (`draft_vocab_en.bin`) to `Q4_0` at bind time, halving draft head VRAM (`84.1 MiB → 44.5 MiB`, freeing ~16–20 extra VRAM expert cache slots) and reducing head latency to `0.308 ms`.
11. **Bit-exact multi-token AVX2 `Q6_K` CPU kernels (`kq_dots_avx2.{hpp,cpp}`, `kq_avx2.cpp`, `native_expert.cpp`, `dot_avx2.cpp`, `STRATA_KQ256=1`)**:
    - Added multi-token `M=1..8` fused `Q6_K` gate+up and down AVX2 kernels (1.54–1.63× single-thread speedup on Haswell Xeon E5-2697 v3, 0 of 36 token-sets differ vs scalar/reference) plus 4-row `dot_q6_K_q8_K_x4_avx2`.
12. **GPU `Q6_K` gate+up `NCM=4` for `n_embd <= 2048` (`kq_expert_sm60.cuh`)**:
    - Compiles at `REG:80` (3 CTAs/SM) with `#pragma unroll` loop cleanup for faster resident `Q6_K` experts on P100.
13. **Single-chunk 16K prefill (`--prefill auto:16384`) & VRAM reserve (`--vram-reserve-mib 448`)**:
    - Eliminated multi-chunk overhead on ~10K and ~18K prompts, boosting prefill from `977 / 1,084` to **`1,078–1,085 tok/s` (~10K)** and **`1,181–1,186 tok/s` (~18K)** on BOTH `UD-Q6_K_XL` and `UD-Q4_K_XL` (`STRATA_PREFILL_LAYER_MAJOR=1` was tested and rejected at `929 / 1,012 tok/s`).

---

## 3. Unit Parity Verification (All 100% PASS)
- `dflash2_q4_parity`: **40/40 PASS**
- `dflash2_parity` (XMAD default `2.242 ms` & `STRATA_DF2_HFMA2=1` `1.988 ms`): **7/7 exact token matches (`cos 0.999`)**
- `dflash2_ring_test`: **5/5 scenarios bit-for-bit identical**
- `native_expert_parity` (`q6_K/q6_K`, `q4_K/q6_K`, `q5_K/q5_K`, `q4_K/q5_K`, `iq4_nl/iq4_nl`): **0 failures**
- `native_dense_parity` & `native_dense_types_parity`: **0 failures**
- `qsa_pattn_parity`: **468/468 cases, 0 bit diffs across 19.6M outputs**

---

## 4. Measured 6-Case 256K-Context Benchmarks (`bench_qwen4.py`)
All runs use `--max-context 262144 --kv int8 --kv-resident 20480`, `Q8_0` engram locked in RAM (`--ple-io ram`), CPU vision loaded, and P100 locked at `1328/715 MHz`.

### 4.1 Final Side-by-Side: `UD-Q4_K_XL` vs `UD-Q6_K_XL` (Identical Session Fine-Tunes)

| Benchmark Case | `UD-Q4_K_XL` (Prior MTP + Q8 engram) | **`UD-Q4_K_XL` (DFlash2 + Full Fine-Tunes)** | **`UD-Q6_K_XL` (DFlash2 + Full Fine-Tunes)** | Q6 vs Q4 Gap |
| --- | ---: | ---: | ---: | ---: |
| First answer, code (500 tok) | `104.2 tok/s` | **`131.3 tok/s`** (`376/526`) | **`119.1 tok/s`** (`375/524`) | -9.3% |
| Code (500 tok) | `103.8 tok/s` | **`118.0 tok/s`** (`349/539`) | **`132.9 tok/s`** (`386/524`) | +12.6% |
| Creative prose — floor (500 tok) | `82.5 tok/s` | **`81.0 tok/s`** (`190/343`) | **`74.5 tok/s`** (`177/320`) | -8.0% |
| Thinking ON, code (700 tok) | `106.7 tok/s` | **`117.0 tok/s`** (`481/710`) | **`124.0 tok/s`** (`519/670`) | +6.0% |
| ~10K-token prompt (8,982 tok / 400 dec) | `95.3` dec (`1,010.1` pp) | **`95.1` dec (`1,085.1` pp)** | **`90.4` dec (`1,078.1` pp)** | **-0.6% pp** |
| ~18K-token prompt (16,049 tok / 400 dec) | `101.6` dec (`1,083.8` pp) | **`110.0` dec (`1,186.0` pp)** | **`106.3` dec (`1,180.7` pp)** | **-0.4% pp** |
| **6-Case Summary** | **82.5 floor / 103.8 med / 99.0 avg / 106.7 max** | **81.0 floor / 117.0 med / 108.7 avg / 131.3 max** | **74.5 floor / 119.1 med / 107.9 avg / 132.9 max** | **-0.7% avg (tied)** |
| Resident VRAM Expert Cache | `5,435 / 10,240` (53.1%) | `5,548 / 10,240` (54.2%, 93.2–95.5% hit) | `4,428 / 10,240` (43.2%, 86.8–92.4% hit) | — |
| VRAM Free After 8-Tok Graph Capture | `674 MiB` | `608 MiB` | `622 MiB` | — |

### 4.2 Optimization Progression on `UD-Q6_K_XL` (Closing the Gap vs `UD-Q4_K_XL`)

| Stage / Label | Floor | Median | Avg | Max | ~10K Prefill | ~18K Prefill | Key Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `q6kxl-df2-base` | `62.8` | `65.7` | `65.8` | `70.9` | `991.3` | `1,087.3` | Initial Q6_K_XL before `block-input` prompt tap fix |
| `q6kxl-df2-s8c35` | `75.5` | `113.4` | `102.6` | `119.4` | `977.2` | `1,084.1` | Fixed `prefill.cpp` `block-input` taps + `q8_0.pack` DFlash2 |
| `p2-q4selq4-c50` | `74.3` | `117.1` | `105.2` | `132.5` | `977.4` | `1,080.6` | Switched to `q4_0-selq4.pack` (`213 MiB`) + `STRATA_DF2_HEAD_Q4=1` (`44.5 MiB`) |
| `p5-hfma2-c45` (**Final Q6**) | **`74.5`** | **`119.1`** | **`107.9`** | **`132.9`** | **`1,078.1`** | **`1,180.7`** | + `STRATA_DF2_HFMA2=1` + `STRATA_KQ256=1` + `Q6_K NCM=4` + `--prefill auto:16384` + `--draft-conf 0.45` |
| `p5-hfma2-c50-vr384` (alt reserve) | **`77.5`** | **`123.1`** | `106.8` | `129.8` | `1,077.1` | `1,180.5` | Same with `--vram-reserve-mib 384 --draft-conf 0.50` (+3 tok/s floor) |
| `q4kxl-df2-hfma2-c45` (**Final Q4**) | **`81.0`** | **`117.0`** | **`108.7`** | **`131.3`** | **`1,085.1`** | **`1,186.0`** | Exact same fine-tunes applied to `UD-Q4_K_XL` |

### Rejected Experiments (Kept Off)
- `STRATA_PREFILL_LAYER_MAJOR=1` at `--prefill 4096`: **slower** (`929 / 1,012 tok/s` vs `1,078 / 1,181 tok/s` for `--prefill auto:16384`).
- `--pcie-frac 0.35` on Q6: **slower** (`89.0 avg` vs `107.9 avg` at `--pcie-frac 0` with `STRATA_VERIFY_DEVICE_HITS=1`).
- `--draft-conf 0.15`: **slower** (`93.8 avg, 67.6 floor`); `--draft-conf 0.45` won.
- `q4_0.pack` (BF16 selector, `103.1 avg`) and `q8_0.pack` (`101.6 avg`) both lost to `q4_0-selq4.pack` (`107.9 avg`) due to VRAM slots and GEMM latency.

---

## 5. Quality & Live Serving Verification
- **Earlier `quant_quality.py` decode & prompt parity (4,995 positions, 5 domains)**:
  - P100 `sm_60` kernels vs stock GPU: `top-1 93.19%`, `KL 0.04123` (inside GPU/CPU MoE router noise `0.04751`), `PPL 6.264` vs `6.344` stock GPU / `6.374` stock CPU.
  - Exact switches + `STRATA_VERIFY_DEVICE_HITS=1`: `100.00%` top-1, `KL 0.00000`.
  - Batched prompt path (`HGEMM_SM60=3 + SELECT_SIMT=3 + PATTN_SM60=1`): median `KL 0.00101`.
- **Live through `strata.service` / `llama-swap` (`http://127.0.0.1:8080/v1`)**:
  - `/v1/models`: `['qwen4', 'qwen4-q6', 'smart', 'smart-ista']`
  - `qwen4` (`UD-Q4_K_XL` + DFlash2 + `Q8_0` engram in RAM): **`147.8 tok/s`** (`175/201` drafts accepted = `87.1%`)
  - `qwen4-q6` (`UD-Q6_K_XL` + DFlash2 + `Q8_0` engram in RAM): **`123.6–140.7 tok/s`** (`166/212` and `107/121` drafts accepted), valid OpenAI XML `tool_calls` (`get_weather`), accurate factual + greedy code replies.
  - 39,129-token needle test (exceeds 20,480 resident KV window, exercises 256K RAM KV streaming): **`1,075.5 tok/s` prefill**, **`94.4 tok/s` decode**, exact passkey retrieved (`PASS`).

---

## 6. 2026-12-07 Update: Full Lossless `Q8_0` Optimization + `IQ2`/`IQ3` `sm_60` Support (`04-qwen4-q8-iq-sm60-avx2.patch`)

### 6.1 Kernel & Config Additions
14. **Bit-exact AVX2 multi-token `Q8_0` CPU kernels (`kq_dots_avx2.{hpp,cpp}`, `kq_avx2.cpp`, `native_expert.cpp`, `STRATA_KQ256=1`)**:
    - Wired `Q8_0` gate+up (`f.gu_type == 8`, previously missing) into `STRATA_KQ256` and enabled `nt >= 1` for both gate+up and down.
    - Replaced the `t0 += 4` double-read loop with single-pass templated `NT=1..8` kernels using L1D-aligned interleaved activation packing, 2-row activation reuse (`NT <= 4`), software prefetching, and Haswell vectorized scale multiply + memory-operand `vbroadcastss`.
    - **`kq_cpu_bench` (`q8_0/q8_0`, 13 threads, `512 MB` blobs):** `nt=1`: **`56.6 GB/s`** (1T `8.4 → 11.2 GB/s`, +33%), `nt=2`: **`55.3 GB/s`** (1T `5.2 → 8.4 GB/s`, +62%), `nt=4`: **`49.4 GB/s`** (1T `3.2 → 6.0 GB/s`, +88%, 13T +52%), `nt=8`: **`18.7 → 38.7 GB/s` (+107%)**.
15. **Pascal `sm_60` XMAD `Q8_0` fused gate+up GPU kernel (`kq_expert_sm60.cuh`)**:
    - Added `eval_q8_0_row` and `gu_kernel_xmad<8, FUSED, 4>` with XOR-swizzled `s16x2` shared memory (`REG:79, STACK:0`).
    - **Result:** **28% faster per GPU hit** vs stock CUDA (`0.179` vs `0.230 ms/hit`) and **37% faster GPU resident expert time** than `UD-Q6_K_XL` (`6.89 ms` vs `9.06 ms/window`).
16. **Coalesced FP16 `Q8_0` prefill dequant (`iq_kernels.cu`, `dq_q8_0`)**:
    - 4 consecutive threads per 32-weight block with vectorized `__half2` stores (`0 / 4,915,200` dequant bit diffs vs `ggml to_float`, `0 ulp`).
17. **Pascal `sm_60` XMAD `IQ2`/`IQ3` expert kernels (`kq_expert_sm60.cuh`, `iq_kernels.cu`, `q36_types.py`, `qwen4_intake.py`)**:
    - Added `gu_iq_kernel_xmad` and `down_iq_kernel_xmad` for `IQ2_XXS` (`16`), `IQ2_XS` (`17`), `IQ3_XXS` (`18`), `IQ3_S` (`21`), and `IQ2_S` (`22`) + LDS down support.
18. **VRAM budget tuning (`--vram-reserve-mib 192`)**:
    - Raises `Q8_0` resident VRAM expert cache to `3,498 / 10,240` slots (`34.2%`) while preserving `223 MiB` free VRAM and zero CUDA graph evictions past 60K+ context (`--vram-reserve-mib 32` gave `3,549` slots and `104.4 tok/s` greedy avg, but evicted 1 graph at `77,670` tokens).

### 6.2 `Q8_0` Parity & 6-Case 256K Benchmark Results (BF16 Engram in RAM)
- **Unit parity:** `kq_dots_avx2_test`: **0 / 11,825** mismatches; `native_expert_parity --synthetic q8_0/q8_0`: **0 failures** (`0 / 7,680` float diffs vs v1, `0 / 4,915,200` dequant bit diffs, `cpu-gpu 9.91e-08`); `native_dense_parity` & `native_dense_types_parity`: **0 failures**.
- **Deterministic Greedy (`temperature=0`) 6-Case 256K Suite:**
  - `UD-Q6_K_XL` (baseline): **77.8 floor / 120.3 med / 109.5 avg / 130.4 max** (`1,078.4` 10K pp / `1,180.9` 18K pp)
  - `Q8_0` Stock (no new Q8 kernels): **76.2 floor / 109.2 med / 101.0 avg / 115.6 max** (`1,069.4` / `1,178.7` pp)
  - **`Q8_0` Optimized (`vr32`)**: **79.7 floor / 113.2 med / 104.4 avg / 121.8 max** (`1,072.9` / `1,179.6` pp, **+2.4% floor** and **-4.6% avg** vs `UD-Q6_K_XL`)
- **Live serving (`qwen4-q8`, `--vram-reserve-mib 192`):** `102.7–116.1 tok/s` greedy code decode, valid OpenAI `tool_calls` (`get_weather`), **61,961-token** (`1,184.6 tok/s` pp) and **77,670-token** (`1,179.6 tok/s` pp) needle tests passed (`PASS`).

---

## 7. 2026-12-07 Session 2 Update: Dec 7 Unsloth MTP (`IQ4_NL`) + `Q8_0` In-Place & GP100 `HFMA2` FlashDecoding (`05-qwen4-q8-mtp1207-sm60-hfma2-flashattn.patch`)

### 7.1 Dec 7 MTP Source & Format (`rt-iq4nl`)
- **Weights source:** [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (Unsloth's Dec 7 official MTP update, matching `Qwen/Qwen4-35B-A3B` Dec 7 commit `e45bb952`).
- **Quantization:** Packed with `terminal/tools/qwen4_mtp_rt.py --experts iq4_nl` into **`rt-iq4nl/`** (**`IQ4_NL` (`gu_type=20, d_type=20`, 432 MiB)** routed experts) paired with `--mtp-q4 all` (**`Q4_0`** 9 dense projections + 40K draft head, `44.5 MiB` read per draft step) and `--spec 6 --spec-min-p 0.70`, `STRATA_SPEC_COST=0`.

### 7.2 New Pascal `sm_60` Kernels
19. **Zero-VRAM `Q8_0` in-place `[qs | d]` packing + `LDG.128` XMAD dense/LM-head GEMV (`q8_sm60.cuh`, `native_mmvq.cu`, `native_head.cpp`, `mtp.cpp`, `dflash2.cpp`, `generate.cpp`, `STRATA_Q8_INPLACE=1`):**
    - Repacks `Q8_0` matrices in-place (`+0.0 MiB` VRAM, preserving 515.3 MiB output head and dense weights) into 16B-aligned `[qs | d]` layout for `LDG.128` XMAD GEMV (+31% LM head speedup, up to `582 GB/s`).
20. **Packed `HFMA2` `Q8_0` Hyper-Connection kernels (`fused_gr.cu`, `native_dense.cpp`, `STRATA_GR_Q8_SM60=12`):**
    - Host `[qs | d]` in-place repacking + `LDG.128` + `HFMA2` Hyper-Connection read/write (`1.4–2.04×` faster, `rel_rms = 8.9e-6`).
21. **Software-pipelined `LDG.128` `Q8_0` GPU expert kernels (`kq_expert_sm60.cuh`, `STRATA_KQ_EXPERT_SM60=1`):**
    - 544B `LDG.128` + `XMAD` pipeline with 0 spills (`474 GB/s` gate/up, `410 GB/s` down).
22. **Pascal `sm_60` `HFMA2` FlashDecoding Split-K `int8` decode attention (`qsa_attn_sm60.cuh`, `qsa_decode_attn.cu`, `STRATA_ATTN_SM60_HFMA2=1`):**
    - Half-warp (`LDG.128`) Q·K with 5-inst `PRMT+HADD2` `int8->half2` dequant + `HFMA2`, split-K online softmax keeping partials in L2 (`<= 128` splits), 1 warp/cell (`LDG.64`) `HFMA2` P·V folded to FP32 per tile, and 8-block/head coalesced merge.
    - **`qsa_rows_bench` (P100, uncontended):** MTP dense `cap=32768` `T=1`: `307.9 → 134.7 µs` (**2.29×**), `T=4`: `995.3 → 433.4 µs` (**2.30×**); QSA sparse `cap=2051` `T=1`: `35.8 → 27.0 µs` (**1.33×**), `T=4`: `76.6 → 45.9 µs` (**1.67×**).
23. **Always-on multi-CTA QSA selection (`STRATA_SELECT_LONG_AT=0`) + `--vram-reserve-mib 256`:**
    - `LONG` selection beats `OLD` starting at 8K (`0.87` vs `2.02 ms` at 64K; `1.12` vs `3.42 ms` at 128K; `1.61` vs `6.04 ms` at 256K) and captures only a single CUDA graph set (~90 MiB VRAM saved, **0 recaptures** through 128K+ ctx).

### 7.3 Original MTP (Dec 4) vs RadixArk DFlash2 vs Dec 7 Unsloth MTP & Long-Context Results

#### Apples-to-Apples 6-Case 256K Suite (`bench_mtp1207.py` + `REPORT.md` §4.1 `Prior MTP` reference)

| Setup | Quant / Mode | Case 1 (Code) | Case 2 (Code) | Case 3 (Prose) | Case 4 (Think+Code) | Case 5 (~10K) | Case 6 (~18K) | Floor / Med / Avg / Max | Draft Acc |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| **Original MTP (Dec 4, Q8 engram)** | `UD-Q4_K_XL`, sampled | `103.8` | `106.7` | `82.5` | `106.3` | `90.8` | `103.7` | `82.5 / 103.8 / 99.0 / 106.7` | `73.2%` |
| **RadixArk DFlash2 (Q8 engram)** | `UD-Q4_K_XL`, sampled | `131.3` | `118.0` | `81.0` | `117.0` | `95.1` | `110.0` | `81.0 / 117.0 / 108.7 / 131.3` | `66.7%` |
| **RadixArk DFlash2 (`04`+`05` kernels, BF16 engram)** | `Q8_0`, greedy | `122.4` | `115.5` | `81.1` | `114.6` | `93.1` | `102.3` | `81.1 / 114.6 / 104.8 / 122.4` | `71.9%` |
| **RadixArk DFlash2 (`04`+`05` kernels, BF16 engram)** | `Q8_0`, sampled | `118.9` | `121.6` | `80.4` | `116.6` | `90.4` | `97.5` | `80.4 / 116.6 / 104.2 / 121.6` | `69.8%` |
| **Dec 7 Unsloth MTP `rt-iq4nl` (`--spec 6 --spec-min-p 0.70`)** | **`Q8_0`, greedy** | `110.8` | `118.0` | **`82.8`** | `108.1` | **`105.9`** | **`119.9`** | **`82.8 / 110.8 / 107.6 / 119.9`** | `71.7%` |
| **Dec 7 Unsloth MTP `rt-iq4nl` (`--spec 6 --spec-min-p 0.70`)** | **`Q8_0`, sampled** | `116.6` | `118.7` | **`82.2`** | `104.2` | **`98.9`** | **`120.1`** | **`82.2 / 116.6 / 106.8 / 120.1`** | `71.9%` |

#### Long-Context & Attention Parity (`qwen4-q8` + Dec 7 MTP)
- **Parity:** `kv_stream_parity` (**PASS**, 0 failures), `kv_window_parity` (**PASS**, 11,402 CUDA graph windows, 0 failures), `batch_rows_parity` (**PASS** across 1/3/8 rows), standalone FP32 check `rel_rms = 9.5e-4 – 1.1e-3` (`2.65e-3` stress).
- **Short code / prose sanity (`attn_sm60_check`, with `STRATA_ATTN_SM60_HFMA2=1` + `STRATA_SELECT_LONG_AT=0`):** `102.8 tok/s avg` (`118.6` / `111.6` code, `78.2` prose).
- **64K → 70K (`64,121` in + `6,144` out):** `1,179.8 tok/s` prefill, **`95.2 tok/s`** decode (`94.4` thinking / `97.6` answer, up from `92.3` before `HFMA2` attention & `SELECT_LONG_AT=0`).
- **64K → 97K (`64,250` in + `32,768` out):** `1,177.0 tok/s` prefill, **`95.7 tok/s`** decode (`93.0` thinking / `105.0` answer, `70.7%` draft acc, `94.7%` KV VRAM hits).
- **128K → 130K (`128,229` in + `2,048` out):** `1,125.1 tok/s` prefill, **`95.4 tok/s`** decode (`96.9` thinking with `72.8%` draft acc / `91.1` answer, `93.4%` KV VRAM hits, `3,430` cached experts, 0 recaptures).
