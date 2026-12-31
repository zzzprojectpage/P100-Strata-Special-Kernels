# Optimization Architecture Summary (`KL=0` Lossless + Tier-A)

Key optimizations included in this release for **Tesla P100 (`sm_60`, `125 W`) + AVX2-only CPUs** (`ZMM_COUNT=0`):

## 1. Pascal `sm_60` GPU Kernels
- **Global `128 KB` I-cache / `8 KB` SM L1I Diet:** `#pragma unroll 1` across hot decode kernels (`-165.5 KB` `.text`, zero new spills; `mqa16_r2_tree` `REG 98/80→64`, `router 48→23`, `gdp_rec<4> 63→32`) + stride-33 shared-memory swizzle eliminating bank conflicts in `k_q8p_col_sparse_t*`.
- **Replace `ld.global.cs` with `__ldg()`:** Eliminates non-caching penalty across hot MoE, sparse `Q8_P` W2, and `Q44` paths (`LDG.E.CI`).
- **`32× GDP` Ping-Pong `ssm_state` + Compact `[dc, kh, dl]` Delta Log:** `14.2×` smaller rollback log (`55.4 KB/tok/L`), `0.000 µs` `accepted==0` rollback and `accepted==draft` pointer swap, `-22.3 MiB/step` HBM2 writes at `T=3`, `+7` hot VRAM expert slabs.
- **Exact Bijective `4+4C CS_glob` Split-Plane `Q8_P` `lm_head` + `nc_fv_*` Full-Vocab GPU Sampler:** Cuts `lm_head` latency (`~0.9–1.0 ms` vs `1.44 ms` stock `Q8_P`), with exact double-precision GPU softmax + block-residual sampler eliminating the `min_p=0.0` / `temp=1.0` CPU fallback cliff (`29.6 → 99–102 tok/s`, `3.4×` faster).
- **Single-Launch `11+11+10` DSA Radix Top-K (`4K < kv_len < 64K`):** `k_dsa_lt_single_ptr` (`REG:28, STACK:0`) removes `32` CUDA launches/step across all 8 DSA layers.
- **Sparse DSA Prefill Attention (`k_dsa_pf_qsa2_sm60`):** 64-thr/4-blk kernel (`REG:243`, `4` CTAs/SM, `STACK:0`, `0 B` VRAM) boosting `8K–24K` cold prefill by `+10–14 tok/s`.
- **`DSA_GRAPH_262K` + `DSA_NS_FIX` + `GpuGroupPacket`:** Full CUDA-graph coverage from `<2K` through `262K` context.

## 2. Speculation & Serving (`KL=0`)
- **Logit-Calibrated Online `tok/ms` `ADAPTIVE_D2` + Greedy `AD2`:** Strictly pre-sample `p2_max` gating (`KL=0`) dynamically balancing `d=1↔d=2` with online step-time tracking (`code` `+12.9%`, `greedy` `+20 tok/s`).
- **Fixed Hybrid `MTP + EAGLE-3 Q8 + SAM` (`--lookup 3`, `LOOKUP_MAX_T=2`):** Zero-overhead suffix chaining (`164–166 tok/s` on JSON/edits).
- **MTP During Thinking for `tool_choice="required"`:** Safe `stop_at_id=ID_THINK_END` clamp keeps speculation running during thinking traces (`80.6–93.9 → 113.5–124.9 tok/s`, `+20–44 tok/s`).
- **Zero-Tool SSE Guard:** Ignores stray `ID_TOOL_CALLS`/`ID_ARGS` outside thinking when `tools=[]`, preventing buffering stalls and spurious `finish_reason="tool_calls"`.
- **Active-Only `DoorbellWorker` (`DOORBELL_PIN=1`, `DOORBELL_IDLE_MS=20`):** Zero-copy job dispatch with `0.1–0.3%` idle CPU.

## 3. Broadwell-EP AVX2 CPU MoE & Memory
- **Strictly Zero AVX-512 (`ZMM_COUNT=0`):** All SIMD isolated to `-mavx2 -mfma -mf16c` TUs.
- **`W1` `kc=64` L1d-Tiled `4×3` Outer-Product + Compact `M=1..64` BF16-Exact AVX2 `clamped_relu2`.**
- **`G0_FAST_LOAD` Adaptive THP Bypass + `RAW_BUF_NOHUGEPAGE`:** Eliminates Linux THP direct-compaction storms on dual-socket startup (`~879s → ~100–114s`, `7.7–8.8×` faster).

## 4. VRAM Recovery & 3-Tier Caching
- **`2 MiB`-Granular `NcVmmRange` Dense Arena (`99.95%` packed) + Packed `2 MiB` DSA KV Head + Liveness Scratch Aliasing + `COLD_STAGE_BORROW`:** Recovers `+236` to `+262` permanent hot expert slabs (`3,456` with `0.30 GiB` reserve and `0` graph warnings).
- **Layer-Streamed Exact FP32 GPU Pixtral Vision (`0 B` permanent VRAM):** `1120×700` OCR in `3.42s` cold / `0.19s` cached (`NCB2`).
- **3-Tier Prefix Cache:** `64 MiB` NUMA-local pinned arenas (`C3a`), non-destructive sub-checkpoint restore + incremental delta-parking (`C5`), warm `NCKC` RAM pool (`C6`), `32K` periodic exact GDP anchors, and `4 GiB`-queue async compressed SSD spill (`NCKC` / Tier-A `NGF1` FP16 GDP + `NKI8` INT8 parked KV).
