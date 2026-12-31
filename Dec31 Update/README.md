# Dec 31 Update — Combined Pascal `sm_60` Engine & Long-Context Optimizations (NemoChonk 95B `UD-Q4_K_XL` & `UD-Q8_K_XL` + Qwen4 35B `Q6_K`)

Lossless (`KL = 0`) Pascal (`sm_60`) CUDA + Haswell AVX2 engine, kernel, speculation, and 256K long-context upgrades for **Mistral 5 NemoChonk Nano 95B (`UD-Q4_K_XL` & `UD-Q8_K_XL`)** and **Qwen4-35B-A3B (`QUASAR-QAT Q6_K`)** on a single stock-clock Tesla P100 (`1328 MHz / 715 MHz / 250 W`), combining the decode/speculation breakthroughs of **[@Clinton-Baptiste/Not-Another-P100-Engine](https://github.com/Clinton-Baptiste/Not-Another-P100-Engine)** with our P100 prefill, elastic VRAM scratch borrowing, merged native `mtp-Q8_0` catchup, `UD-Q8_K_XL` prefill parity, and 230K long-context decode fixes — plus ready-to-use multi-GPU parallel configs for **2+ P100s** and **P100 + V100** rigs.

> **Major Credits & Attribution:**
> - **[@Clinton-Baptiste](https://github.com/Clinton-Baptiste)** ([`Clinton-Baptiste/Not-Another-P100-Engine`](https://github.com/Clinton-Baptiste/Not-Another-P100-Engine)) — Author of the `Not-Another-P100-Engine` NemoChonk `sm_60` architecture imported directly into [`engine/nemochonk/`](engine/nemochonk/) with full upstream git history preserved (global VRAM expert pool, dense VMM slab arena, fused `Q8_P`/`MXFP4` decode graphs, adaptive depth-2/suffix speculation, FP16 indexer keys, `Q16` MADDUBS AVX2 CPU experts, and `Q4` draft LM head). Please visit [Clinton-Baptiste/Not-Another-P100-Engine](https://github.com/Clinton-Baptiste/Not-Another-P100-Engine) as well, and if you find his work useful, consider giving his repository a star!
> - **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — Core Strata engine and Qwen4 `q4_lite` geometry.
> - **[RubenTorney/Strata](https://github.com/RubenTorney/Strata)** — Original NemoChonk bring-up for Strata.
> - **[@cdimauro](https://github.com/cdimauro)** — PR #12 OOM fallback for Qwen4 window-graph capture and MTP draft graphs (merged into this repo alongside Dec 31).
> - **Unsloth / QUASAR-QAT / Mistral AI / Qwen** — GGUF weights and MTP drafters.

---

## Folder Layout

- **[`engine/`](engine/)** — Complete, pre-patched, self-contained source snapshots of both Dec 31 optimized engines (`engine/nemochonk/` and `engine/qwen4/`), ready to download and compile without hunting for upstream commits.
  - `engine/nemochonk/` preserves the authentic upstream commit history of `Clinton-Baptiste/Not-Another-P100-Engine` + our 5-file Dec 31 upgrade overlay + `terminal/serve/` Python server.
  - `engine/qwen4/` is the full Dec 31 `q4_lite` snapshot with `p100_moe_hfma2`, `vhead_bitplane` updates, and long-context OpenCode checkpointing.
- **[`Kernel optimizations/`](Kernel%20optimizations/)** — All custom kernels, clean `-p1` patches, standalone modified source files, build/patch scripts, and tuned single-GPU & multi-GPU run configs:
  - `patches/` — 4 `git apply --check`-verified `-p1` patches:
    - `nemochonk-dec31-over-not-another-p100-engine.patch` (clean 5-file incremental patch directly over `Clinton-Baptiste/Not-Another-P100-Engine`)
    - `nemochonk-dec31-over-dec29.patch` (full upgrade over `Dec29 Update/engine/nemochonk/`)
    - `qwen4-dec31-incremental-over-dec29.patch` (13-file incremental upgrade over `Dec29 Update/engine/qwen4/`)
    - `qwen4-dec31-full.patch` (complete `-p1` patch against upstream `Niko1221/Strata` `c84775f`)
  - `src/nemochonk/` & `src/qwen4/` — standalone copies of every modified kernel and engine source file
  - `run/1x-p100/` — live single-P100 production configs (`nemochonk-nano-95b-ud-q4-k-xl.json`, `nemochonk-nano-95b-ud-q8-k-xl.json`, `qwen4-35b-q6_k.json`)
  - `run/multi-gpu-2x-p100/` — ready-to-use **2+ Tesla P100** parallel configs (pipeline & peer modes for both `UD-Q4_K_XL` and `UD-Q8_K_XL`, plus Qwen4 `Q6_K`)
  - `run/multi-gpu-p100-v100/` — ready-to-use **Tesla P100 + V100** parallel configs (pipeline & V100-main/P100-peer modes for both `UD-Q4_K_XL` and `UD-Q8_K_XL`, plus Qwen4 `Q6_K`)
  - `scripts/apply-dec31-optimizations.sh` — plug-and-play patcher for existing `Not-Another-P100-Engine` / `Strata-nemochonk` / `Strata-qwen4` checkouts
  - `scripts/build-engines.sh` — one-command builder supporting `--target p100`, `--target 2xp100`, and `--target p100+v100` (with automatic `ZMM_COUNT=0` AVX2 verification)
  - `build-flags.txt` — exact CMake flags for single-GPU and multi-GPU builds

---

## Performance Benchmarks (Single Stock-Clock Tesla P100, `KL = 0`)

All measurements below were taken on the **same single-P100 reference machine**:
- **GPU:** 1× Tesla P100-PCIE-16GB (`sm_60`, 1328 MHz / 715 MHz / 250 W)
- **CPU & RAM:** 1× Intel Xeon E5-2697 v3 (14C/28T Haswell-EP, AVX2-only, `ZMM_COUNT=0`), 125 GiB DDR4
- **Software:** Ubuntu 24.04, CUDA 12.9

### 1. Mistral 5 NemoChonk Nano 95B — `UD-Q4_K_XL` (256K Elastic VMM, `3,451` VRAM slabs, `128k` Q4 draft vocab, strictly `KL = 0`)

| Benchmark | Pre-Dec31 Baseline (`Not-Another-P100-Engine` on 1× Xeon E5 v3) | **Dec 31 Combined Update** | Speedup |
| --- | ---: | ---: | ---: |
| **Greedy decode (`T = 0`)** | `88.7 tok/s` | **`111.3 tok/s`** (`110.8–111.8`, peak `115.3` w/ 64k) | **+25.5%** |
| **Prose 4.5K (`5.9K` prompt, `T = 0.6`)** | `73.7 tok/s` | **`87.0 tok/s`** (`85.5–88.4`, peak `93.8`) | **+18.0% to +27.3%** |
| **JSON / Tools (`3.3K` prompt, `T = 0.6`)** | `85.0 tok/s` | **`116.0 tok/s`** (`108.4–123.6`) | **+36.5%** (peak **+45.4%**) |
| **Cold Prefill 8K (`9.36K` cold code)** | `388.3 tok/s` | **`705.5 tok/s`** (`704.7–706.2`; `720.8` @ `3.3K`) | **+81.7%** |
| **230K Context Decode (`sync_suffix_and_append` fix)** | `11.1 tok/s` | **`116.4 tok/s`** | **10.5×** |
| **65K + 230K Long-Context Stress (`295K` total tok)** | — | **`rc=0`, 0 OOM, `~665 tok/s` avg prefill** | Rock-solid 256K |

### 2. Mistral 5 NemoChonk Nano 95B — `UD-Q8_K_XL` (256K Elastic VMM, `3,371` VRAM slabs, `blk.0`/`blk.39` `F16` protected, `128k` Q4 draft vocab, strictly `KL = 0`)

| Benchmark | Pre-Dec31 Baseline (on 1× Xeon E5 v3) | **Dec 31 Combined Update** | Speedup | Gap vs `UD-Q4_K_XL` |
| --- | ---: | ---: | ---: | ---: |
| **Greedy decode (`T = 0`)** | `85.9 tok/s` | **`105.0 tok/s`** (`104.5–105.5`, peak `107.8`) | **+22.2% to +25.5%** | `-5.7%` |
| **Prose 4.5K (`5.9K` prompt, `T = 0.6`)** | `73.2 tok/s` | **`86.0 tok/s`** (`85.3–86.7`, peak `89.2`) | **+17.5% to +21.9%** | **`-1.1%`** |
| **JSON / Tools (`3.3K` prompt, `T = 0.6`)** | `94.4 tok/s` | **`113.1 tok/s`** (`108.5–117.6`, peak `118.4`) | **+19.8% to +25.4%** | **`-2.5%`** |
| **Cold Prefill 8K (`9.36K` cold code)** | `376.1 tok/s` | **`702.8 tok/s`** (`702.7–702.8`; `716.2` @ `3.3K`) | **+86.9%** | **`-0.4%`** |
| **230K Context Decode (`sync_suffix_and_append` fix)** | `12.0 tok/s` | **`110.9 tok/s`** | **9.2×** | `-4.7%` |
| **65K + 230K Long-Context Stress (`295K` total tok)** | — | **`rc=0`, 0 OOM, `~656 tok/s` avg prefill** | Rock-solid 256K | `-1.4%` |

*(Compare to `Dec29 Update/` on `UD-Q8_K_XL`: coding/sampled decode jumped from `61.2–72.3 tok/s` to **`86.0–116.0 tok/s`** — **+40% to +60% faster decode** — while cold prefill rose to **`702.8 tok/s`** and `UD-Q8_K_XL` prefill now matches `UD-Q4_K_XL` within `0.4%`!)*

### 3. Qwen4-35B-A3B — `QUASAR-QAT Q6_K` (+ Dec 7 MTP, 256K Context)

| Benchmark | Dec 29 Update | **Dec 31 Update** | Notes |
| --- | ---: | ---: | --- |
| **Long prompt prefill (`8.5K–27K` tok)** | `1,467–1,736 tok/s` | **`1,467–1,736+ tok/s`** | `STRATA_P100_MOE_HFMA2=1`, `STRATA_PREFILL_STREAM_MIN=2048` |
| **Live sampled decode** | `117.5–125.0 tok/s` | **`117.5–125.0 tok/s`** (`122.1` live smoke) | `STRATA_ADAPT_ASYNC=1`, `STRATA_VHEAD_BITPLANE=0` |
| **Long OpenCode session checkpoints** | `--prompt-cache-every 2048` | **`--prompt-cache-every 16384 --prompt-cache-root 8192 --prompt-cache-spread --prompt-cache-tail`** | Spreads 8 KV checkpoints across 256K sessions + preserves 9K system prompt root |

---

## What Was Optimized (Zero Quality Loss, `KL = 0`)

### A. NemoChonk Base from [@Clinton-Baptiste/Not-Another-P100-Engine](https://github.com/Clinton-Baptiste/Not-Another-P100-Engine)
- Global VRAM expert pool (`STRATA_NC_GLOBAL_POOL=1`) with warm-load candidate ranking, dense VMM slab arena (`STRATA_NC_DENSE_VMM_ARENA=1`), and packed VMM KV (`STRATA_NC_KV_PACK_VMM=1`).
- CUDA decode graphs (`STRATA_NC_DECODE_GRAPH=1`, `STRATA_NC_MTP_SPLIT_GRAPH=1`, `STRATA_NC_MTP_D1_Q4_GRAPH=2`, `STRATA_NC_DSA_GRAPH_262K=1`) + `Q4` draft LM head (`STRATA_NC_DRAFT_LMHEAD_Q4=1`) with dynamic OOV cache (`STRATA_NC_DRAFT_DYNOOV=256`).
- Adaptive calibrated depth-2 + suffix/tree speculation (`STRATA_NC_ADAPTIVE_D2=1`, `STRATA_NC_TREE_SAM=1`, `STRATA_NC_TREE_LAZY_VERIFY=1`, `STRATA_NC_CHAIN_SUFFIX=1`).
- `Q16` MADDUBS AVX2 CPU cold experts (`STRATA_NC_CPU_Q16=1`, `STRATA_NC_Q16_MADDUBS=1`, `STRATA_NC_PF_W1_3X4=1`, `STRATA_NC_PF_W1_KTILED=1`), FP16 indexer keys (`STRATA_NC_IDX_K_FP16=1`), and async compressed KV spill (`STRATA_NC_KV_SPILL_ASYNC=1`).

### B. Our Dec 31 Upgrades Layered on Top (`nemochonk-dec31-over-not-another-p100-engine.patch`, 5 Files)
1. **P2 Elastic VMM Prefill Scratch Borrowing (`STRATA_NC_PF_SCRATCH_BORROW=1`, `nc_engine.cu`):**
   - Permanently drops `kv+scratch` overhead down to `0.01 GiB`, reclaiming **~200 permanent VRAM slabs** for the global expert pool (`3,451` slabs on `UD-Q4_K_XL`, `3,371` slabs on `UD-Q8_K_XL`) while borrowing slabs elastically only during large prefill chunks and aliasing `d_gdp_stage -> d_fp8_deq`.
   - Stress-tested cleanly across `65K + 230K` consecutive prefill chunks (`295K` tokens total, `rc=0`, 0 OOM).
2. **Closing the `UD-Q8_K_XL` vs. `UD-Q4_K_XL` Prefill Gap to `0.4%` (`nc_kquant_kernels.cu`, `nc_engine.cu`):**
   - Fixed `F16`/`F32` `M`-tiling and balanced `Q8_P` column/row prefill tiling in `nc_kquant_kernels.cu`, lifting cold 8K `UD-Q8_K_XL` prefill from `376.1 tok/s` to **`702.8 tok/s`** (within `0.4%` of `UD-Q4_K_XL`'s `705.5 tok/s`), while keeping `STRATA_NC_TRUNK_Q8=4` with `blk.0`/`blk.39` protected in `F16` (`STRATA_NC_TRUNK_Q8_PROTECT_EDGES=2`).
   - Kept `STRATA_NC_GDP_PF_H2=0` for strict `KL = 0` numerical accuracy during long prefills.
3. **Native `mtp-Q8_0` `P6-6` Merged `T=2` Catchup (`STRATA_NC_MTP_MERGE_CATCHUP=1`, `nc_engine.cu`):**
   - Fuses the `T=2` MTP catchup step in both greedy and sampled decode paths (`KL = 0`), delivering major gains on JSON/tool-calling (`+36.5%` / up to `123.6 tok/s`) and greedy decode (`+25.5%` / `111.3 tok/s`).
   - Added split sampled adaptive-d2 thresholds (`STRATA_NC_AD2_B0_S`, `STRATA_NC_AD2_MARGIN_S`) and optional `STRATA_NC_AD3_CALIBRATED`.
4. **230K Long-Context Decode Fix (`sync_suffix_and_append` + HTTP Slice Matching, `nc_engine.cu`, `nc_engine.hpp`, `nc_http_server.hpp`):**
   - Replaced per-token suffix synchronization with contiguous batching in `sync_suffix_and_append`, fixing a catastrophic 10× decode slowdown at 230K context (`11.1 -> 116.4 tok/s` on Q4, `12.0 -> 110.9 tok/s` on Q8).
   - Updated `nc_http_server.hpp` to slice incoming HTTP prefills at `std::max(512, eng.max_chunk())` (`4096`) instead of forcing 512-token micro-chunks.
5. **Strict AVX2-Only Portability (`ZMM_COUNT=0`):**
   - Verified zero AVX-512 `%zmm` instructions emitted (`ZMM_COUNT=0`), guaranteeing crash-free execution on Haswell/Broadwell Xeon E5 v3/v4 hosts.

### C. Qwen4-35B-A3B (`QUASAR-QAT Q6_K`) Dec 31 Updates (`qwen4-dec31-incremental-over-dec29.patch`, 13 Files)
1. **Prefill `HFMA2` MoE Kernels & Streaming Thresholds (`p100_moe_hfma2.{hpp,cu}`, `prefill.cpp`, `iq_kernels.cu`):**
   - Added `STRATA_P100_MOE_HFMA2=1` and tuned `STRATA_PREFILL_STREAM_MIN=2048` so medium and long OpenCode prompt prefills saturate P100 `HFMA2` throughput cleanly.
2. **Decode & MTP Refinements (`mtp.cpp`, `native_head.cpp`, `verify.cpp`, `kq_dense_sm60.cuh`, `q8_sm60.cuh`, `vhead_bitplane.{hpp,cu}`, `generate.cpp`):**
   - Added `STRATA_ADAPT_ASYNC=1` and kept `STRATA_VHEAD_BITPLANE=0` for optimal live `Q6_K` throughput (`117.5–125.0 tok/s`).
3. **256K OpenCode Session Checkpoint Tuning (`qwen4-35b-q6_k.json`):**
   - Configured `--prompt-cache-every 16384 --prompt-cache 8 --prompt-cache-root 8192 --prompt-cache-spread --prompt-cache-tail` to preserve the ~9K OpenCode system prompt root while spreading checkpoints across long 200K+ agentic sessions.

---

## Option A — Plug-and-Play Upgrade (If You Already Run `Not-Another-P100-Engine` or `Strata`)

Use this if you already have `Not-Another-P100-Engine` / `Strata-nemochonk` and/or `Strata-qwen4` checked out and want to apply the Dec 31 optimizations cleanly.

### 1. Apply the Verified `-p1` Patches
```bash
git clone --depth 1 https://github.com/zzzprojectpage/P100-Strata-Special-Kernels.git
cd "P100-Strata-Special-Kernels/Dec31 Update/Kernel optimizations/scripts"

# Dry-run check first:
./apply-dec31-optimizations.sh --check \
  --nemochonk /path/to/your/Not-Another-P100-Engine \
  --qwen4     /path/to/your/Strata-qwen4

# Apply cleanly:
./apply-dec31-optimizations.sh \
  --nemochonk /path/to/your/Not-Another-P100-Engine \
  --qwen4     /path/to/your/Strata-qwen4
```
*(The patcher automatically tries `nemochonk-dec31-over-not-another-p100-engine.patch` first and falls back to `nemochonk-dec31-over-dec29.patch`; for Qwen4 it tries `qwen4-dec31-incremental-over-dec29.patch` first and falls back to `qwen4-dec31-full.patch`. You can also copy standalone files from `Kernel optimizations/src/` directly.)*

### 2. Rebuild
```bash
export PATH="/usr/local/cuda-12.9/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-12.9/lib64:${LD_LIBRARY_PATH:-}"

# NemoChonk (1x or 2+ P100; use "60;70" for P100+V100):
cmake --build /path/to/your/Strata-nemochonk/build-nemochonk-sm60 --target strata-nemochonk nc_unit_test -j $(nproc)

# Qwen4 (1x or 2+ P100; use "60;70" for P100+V100):
cmake --build /path/to/your/Strata-qwen4/build-q4lite-sm60 --target strata -j $(nproc)
```

### 3. Update Your Run Config JSONs
- Copy the matching live config from `Kernel optimizations/run/1x-p100/` (`nemochonk-nano-95b-ud-q4-k-xl.json`, `nemochonk-nano-95b-ud-q8-k-xl.json`, or `qwen4-35b-q6_k.json`) and adjust file paths and `--cpu-threads` to your machine's **physical core count**.

---

## Option B — All-in-One Download & Build (Engines + Optimizations Together)

Use this to download the complete pre-patched engines and all Dec 31 configs in one go.

### 1. Clone and Build Both Engines
```bash
git clone --depth 1 https://github.com/zzzprojectpage/P100-Strata-Special-Kernels.git
cd "P100-Strata-Special-Kernels/Dec31 Update"

# Pick ONE target matching your hardware:
#   --target p100        (1x Tesla P100, sm_60)
#   --target 2xp100      (2 or more Tesla P100s, sm_60)
#   --target p100+v100   (Mixed Tesla P100 sm_60 + Tesla V100 sm_70 fatbinary)
bash "Kernel optimizations/scripts/build-engines.sh" --target p100 --cuda /usr/local/cuda-12.9
```
This builds:
- `Dec31 Update/build-nemochonk-sm60/strata-nemochonk` (and `nc_unit_test`, automatically checking `ZMM_COUNT=0`)
- `Dec31 Update/build-q4lite-sm60/strata`

*(For `--target p100+v100`, the output directories are `build-nemochonk-sm60-sm70/` and `build-q4lite-sm60-sm70/`.)*

### 2. Sanity-Check the Unit Tests
```bash
CUDA_VISIBLE_DEVICES=0 ./build-nemochonk-sm60/nc_unit_test | tail -n 10
# Expect: ALL UNIT TESTS: PASS
```

### 3. Pick a Run Config and Launch
1. Copy the matching config from `Kernel optimizations/run/<your-gpu-setup>/` and update `"exe"`, `"cwd"`, and model/draft-vocab paths to match your machine.
2. Ensure `LimitMEMLOCK=infinity` is set in your systemd unit (or `ulimit -l unlimited`) so NemoChonk can pin its host expert arena (`STRATA_NC_PIN_HOST_ARENA=1`).
3. Serve via `llama-swap` or directly with the included Python server:
   - NemoChonk: `PYTHONPATH="engine/nemochonk/terminal" python3 engine/nemochonk/terminal/serve/server.py --config /path/to/nemochonk.json`
   - Qwen4: `PYTHONPATH="engine/qwen4/terminal" python3 engine/qwen4/terminal/serve/server.py --config /path/to/qwen4.json`

---

## Multi-GPU Parallel Configurations (`2+ P100` & `P100 + V100`)

> **Important:** Multi-GPU configs live in `Kernel optimizations/run/multi-gpu-*` for both **NemoChonk `UD-Q4_K_XL`**, **NemoChonk `UD-Q8_K_XL`**, and **Qwen4 `Q6_K`**. Adjust GPU indices (`0`, `1`, ...) to match `nvidia-smi` on your machine (`CUDA_DEVICE_ORDER=PCI_BUS_ID` is set in every config).

### Setup 1: 2 or More Tesla P100s in Parallel (`sm_60`)
Build with `--target 2xp100` (`-DCMAKE_CUDA_ARCHITECTURES=60`):
- **NemoChonk Pipeline Split:** `run/multi-gpu-2x-p100/nemochonk-nano-95b-ud-{q4,q8}-k-xl-2xp100.json` (`--gpus 2 --gpu-ids 0,1 --split 21`; for 3+ P100s remove `--split` for automatic VRAM-proportional placement).
- **NemoChonk 3-Way Peer Expert Pool:** `run/multi-gpu-2x-p100/nemochonk-nano-95b-ud-{q4,q8}-k-xl-2xp100-peer.json` (`--gpus 1 --gpu-ids 0 --peer-device 1 --peer-direct 1` + `STRATA_PEER_DIRECT_SIGNAL=1`).
- **Qwen4 `Q6_K`:** `run/multi-gpu-2x-p100/qwen4-35b-q6_k-2xp100.json` (`"layer_split": "auto"`, `--trim-stage-weights`, `--pipeline-windows 2`, `STRATA_SPLIT_MTP_BATCH=1`, `STRATA_SPLIT_CHUNK16K=1`).

### Setup 2: Tesla P100 (`sm_60`) + Tesla V100 (`sm_70`) in Parallel
Build a fatbinary with `--target p100+v100` (`-DCMAKE_CUDA_ARCHITECTURES="60;70"`). Always place the **V100 LAST** in pipeline splits so the faster V100 runs the output head and MTP drafter:
- **NemoChonk Pipeline Split:** `run/multi-gpu-p100-v100/nemochonk-nano-95b-ud-{q4,q8}-k-xl-p100-v100-pipeline.json` (`--gpus 2 --gpu-ids 0,1`, automatic VRAM-proportional block split).
- **NemoChonk V100 Main + P100 Peer Pool:** `run/multi-gpu-p100-v100/nemochonk-nano-95b-ud-{q4,q8}-k-xl-v100-p100-peer.json` (`--gpus 1 --gpu-ids 1 --peer-device 0 --peer-direct 1` + `STRATA_PEER_DIRECT_SIGNAL=1`).
- **Qwen4 `Q6_K`:** `run/multi-gpu-p100-v100/qwen4-35b-q6_k-p100-v100.json` (P100 helper `0` + V100 main `1`, `"STRATA_PREFILL_MMQ": "0"` to keep unified FP16 prefill active on both `sm_60` and `sm_70`).

---

## Troubleshooting Quick Checks
- **`SIGILL` on Haswell/Broadwell CPUs:** Verify `objdump -d build-nemochonk-sm60/strata-nemochonk | grep -c '%zmm'` returns `0`. Never add `-mavx512f` globally when building for AVX2-only Xeon E5 v3/v4 hosts.
- **`pinned=0` in NemoChonk startup log:** Add `LimitMEMLOCK=infinity` to your systemd unit (`systemctl --user daemon-reload && systemctl --user restart strata.service`).
- **Slow decode above 100K context:** Ensure you built with the Dec 31 `nc_engine.cu` (`sync_suffix_and_append` contiguous batching fix) and kept `STRATA_NC_PF_SCRATCH_BORROW=1`.
- **`No CUDA kernel image compiled for GPU ... sm_70`:** Rebuild with `--target p100+v100` (`-DCMAKE_CUDA_ARCHITECTURES="60;70"`).

## License
Licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](../LICENSE)** — `Copyright (c) 2026 zzzprojectpage`; portions `Copyright (c) 2026 Clinton-Baptiste` ([`Clinton-Baptiste/Not-Another-P100-Engine`](https://github.com/Clinton-Baptiste/Not-Another-P100-Engine)), licensed under `MITNC-1.0`.
