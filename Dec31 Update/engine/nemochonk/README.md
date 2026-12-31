# Not Another P100 Engine

![Strata NemoChonk-Nano-95B on 1x Tesla P100 (125 W)](./docs/hero.png)

A strictly lossless (`KL=0`) **Strata hybrid CPU+GPU inference engine** and custom **Pascal `sm_60` CUDA + AVX2** kernel stack tuned specifically for **`NemoChonk-Nano-95B-A7B-Preview` (`UD-Q4_K_XL`)** on a **single 16 GB NVIDIA Tesla P100 (125 W)** paired with **AVX2-only x86-64 CPUs** (zero AVX-512 required, verified `ZMM_COUNT=0`).

Built on and extending [zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels) (see [`LICENSE`](./LICENSE) — `MITNC-1.0`).

---

## Highlights

- **Single-GPU `1× P100` (`16 GB HBM2`, `125 W`):** Runs a 95B MoE model (`~51 GiB` Q4 weights) at **`100–138+ tok/s`** (`164+ tok/s` on JSON/edits) by keeping dense layers + the **`~3,456` hottest MoE experts** in VRAM while running rare misses in parallel on CPU DDR4.
- **Strictly Lossless (`KL=0`):** Exact Leviathan rejection sampling with inline logit-calibrated adaptive `d=1↔d=2`, hybrid `MTP + EAGLE-3 Q8 + --lookup 3` suffix speculation, and exact double-precision GPU full-vocab sampling for `min_p=0.0`.
- **Fast `sm_60` + Broadwell-EP AVX2 Kernels:** Zero `zmm`/AVX-512 instructions; `128 KB` I-cache / `8 KB` SM L1I diet (`-165.5 KB` `.text`), `4+4C` split-plane `Q8_P` `lm_head`, ping-pong GDP `ssm_state` delta log, single-launch `11+11+10` DSA radix Top-K, and 64-thr/4-blk sparse DSA prefill attention (`k_dsa_pf_qsa2_sm60`).
- **Exact FP32 GPU-Streamed Pixtral Vision:** `0 B` permanent VRAM (`3.42s` cold / `0.19s` cached on `1120×700` OCR).
- **3-Tier Prefix Caching:** Pinned NUMA-local host-RAM arenas → optional `/dev/shm` pool → async compressed SSD spill (`99.9%+` multi-turn / `99.5%+` restart retention).
- **262K Elastic Context:** Packed `2 MiB` VMM KV head + `64K–262K` DSA CUDA graphs.

---

## Benchmarks (`1× Tesla P100-PCIE-16GB`, Locked `125.00 W`)

| Metric / Workload | Day-1 Stock (`exp01`) | **Final Release (`KL=0`)** | Gain |
|---|---:|---:|---:|
| **Greedy Decode (`fib(n)`)** | `35.70 tok/s` (`31–42`) | **`132.40 tok/s`** *(code: `137.68`)* | **`3.71×`** |
| **`4.5K` `temp=0.6` High-Reasoning Prose** | `~31–38 tok/s` | **`100.7–107.9 tok/s`** | **`~3.0×`** |
| **JSON / Code-Edit Decode (`--lookup 3`)** | `36.9–43.9 tok/s` | **`164.3–166.3 tok/s`** | **`~4.0×`** |
| **`tool_choice="required"` (`high` / `low`)** | — | **`113.5–124.9 tok/s`** *(matches `auto`)* | MTP active in think |
| **`min_p=0.0, temp>0` Decode** | — | **`99.4–101.6 tok/s`** *(exact GPU FV)* | **`3.4×`** vs CPU fallback |
| **Deep-Context Decode (`12K` / `24K`)** | `~28–35 tok/s` | **`134.7` (`12K`) / `131.9` (`24K`) tok/s** | **`~4.0×`** |
| **Cold Prefill (`2K` → `8K` / `12K` / `24K`)** | `247.9` (`564t`) / `379.1` (`2K`) | **`556.7` (`8K`) · `544.1` (`12K`) · `546.1` (`24K`) tok/s** | **`+44–47%`** vs `2K` |
| **Hot VRAM Expert Slabs** | `3,220` *(no MTP/EAGLE-3)* | **`3,456`** *(with MTP + EAGLE-3 Q8 + reserve `0.30G`)* | **`+236`** slabs |
| **Vision OCR (`1120×700` cold / warm)** | `39.4–56.4s` *(CPU)* | **`3.42s`** *(FP32 GPU)* / **`0.19s`** warm | **`11.5–16.5×`** cold |
| **Chat Switch / Restart Cache Hit** | `0%` *(cold re-prefill)* | **`99.91%`** (`0.43s`) / **`99.5%+`** SSD (`6–35 ms`) | Zero cold re-prefill |
| **Idle CPU Usage** | `100%` busy-spin | **`0.1–0.3%`** (`99.7–99.9%` idle) | Silent at idle |

**Full 261-Task Evaluation (`temp=0.6`, `reasoning_effort=high`, 2h11m continuous run):**
- **Reliability:** `0` errors, `0` warnings, `0` graph-capture skips, `0` OOMs.
- **Throughput:** **`105.86 tok/s`** weighted avg decode (**`126.91 tok/s`** on tool calling).
- **Accuracy:** **`224/261` (`85.8%`)** raw — `coding 5/5`, `longctx 6/6` (up to `165K`), `caching 2/3` (`99.6%` hit on park+restore; isolated single-GPU routing check), `tools 8/8`, `vision 3/3`, `polyglot 34/34`, `ifeval 25/25`, `math 57/60`, `livecodebench 19/25` (`19/20` on non-truncated), `humaneval 21/25`, `subjects 44/67`.

---

## Requirements

- **GPU / VRAM:** `1× NVIDIA Tesla P100 (16 GB HBM2, sm_60)`. Uses `~15.9 GiB` VRAM (`~3.6 GiB` dense/KV/scratch + `~11.8 GiB` hot MoE expert slabs; `0 B` permanent VRAM for Vision). Tested locked at **`125 W`**.
- **System RAM:**
  - **Minimum (`NUMA_REPLICA=0`):** `64 GiB` DDR4/DDR5 (`~51 GiB` model weights + conversation cache + OS).
  - **Recommended (`NUMA_REPLICA=1`, dual-socket):** `128 GiB+` DDR4/DDR5 (`~95 GiB` replicated host expert arena for zero cross-socket spill).
- **CPU:** Any x86-64 CPU with **AVX2 + FMA + F16C** (**zero AVX-512 required**).
- **Storage:** `~60 GiB` SSD/NVMe for model files (`UD-Q4_K_XL` `~50.6 GiB`, `mtp-Q8_0` `~3.3 GiB`, `mmproj-BF16` `~3.2 GiB`, optional `eagle3_v10_crown.safetensors` `~210 MiB`), plus up to `32 GiB` optional compressed SSD KV spill cache.
- **Software:** Linux, CUDA `12.x` (`sm_60`), CMake `>= 3.24`, GCC `14` (or C++20 compiler), `LimitMEMLOCK=infinity` (`ulimit -l unlimited`) for pinned host arenas.

### Exact Test System Used
- **GPU:** `1× Tesla P100-PCIE-16GB` (`sm_60`, power-capped at `125.00 W`)
- **CPU:** `2× Intel Xeon E5-2690 v4` (Broadwell-EP, 28C/56T, AVX2+FMA+F16C, no AVX-512)
- **RAM:** `184 GiB` DDR4 (dual-socket NUMA, `NUMA_REPLICA=1`)
- **Toolchain:** CUDA `12.9`, GCC `14.3`, `-DCMAKE_CUDA_ARCHITECTURES=60`, `ZMM_COUNT=0`

---

## Build from Source

```bash
# 1. Build strata-nemochonk + nc_unit_test (standalone — zero llama.cpp/GGML dependencies)
# Note: Pass -DCMAKE_CUDA_HOST_COMPILER if your system default gcc is newer than CUDA supports (e.g. gcc 15 with CUDA 12.x).
cmake -S engine/src/nemochonk -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-14
cmake --build build -j"$(nproc)"

# Verify zero AVX-512 instructions
objdump -d build/strata-nemochonk | grep -c zmm   # expected: 0

# 2. (Optional) Build the lightweight Vision frontend (requires a llama.cpp checkout for mtmd)
cmake -S vision-pixtral -B build-vision \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=/path/to/llama.cpp
cmake --build build-vision -j"$(nproc)"
```

---

## Model Downloads

Download from Hugging Face: [`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) into a single folder (e.g. `./models/nemochonk-nano-ud-q4kxl/`):

- **Main model (`UD-Q4_K_XL`, `~50.6 GiB`):** `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` + `...-00002-of-00002.gguf`
- **MTP draft head (`~3.3 GiB`, required for `100+ tok/s`):** `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`
- **Vision projector (`~3.2 GiB`, optional):** `mmproj-BF16.gguf`

*(No starter `.eprof` file is required — `nemochonk-live.eprof` starts cold and warms up automatically over your first few chats, flushing updated expert heat counts on shutdown. Optional `DRAFT_VOCAB` and `STRATA_NC_EAGLE3` are off/commented out by default so first launch works out of the box.)*

---

## Quick Start (`1× P100`)

```bash
cp configs/single-gpu.env.example configs/single-gpu.env
# Edit configs/single-gpu.env and replace <YOUR_MODEL_DIR> / <YOUR_CACHE_DIR>
# On single-socket / 64 GiB RAM hosts, set STRATA_NC_NUMA_REPLICA=0 and STRATA_NC_NUMA_REPLICA_SYM=0

MODEL_DIR=/path/to/nemochonk-nano-ud-q4kxl \
BIN_DIR=./build \
ENV_FILE=./configs/single-gpu.env \
PORT=8080 \
./scripts/launch-single-gpu.sh
```

> **Note:** Point `--expert-profile` at a **writable per-instance copy** — on `SIGTERM`, the engine flushes updated expert heat statistics back to that file.

### Recommended Sampling Settings
- **Everyday (Balanced & snappy):** `temperature=0.6`, `top_p=1.0`, `min_p=0.005`, `reasoning_effort="medium"`
- **Hard Coding / Math:** `temperature=0.6`, `top_p=1.0`, `min_p=0.005`, `reasoning_effort="high"` *(note: `high` thinking can occasionally over-verify past the right answer on long MCQs/hard problems)*
- **Zero-filter Sampling:** `min_p=0.0` is fully accelerated on GPU (`~100 tok/s`, exact `KL=0`).

---

## Repository Layout

```text
engine/src/nemochonk/      Standalone C++/CUDA/AVX2 engine & custom sm_60 kernels
engine/include/, src/      Minimal 9 reachable Strata headers/sources (dp4a, sk_codecs, suffix_drafter, safetensors_lite)
vision-pixtral/            Optional --pixels-only Pixtral frontend (+ standalone mmproj_to_q8.cpp helper)
configs/                   Sanitized single-GPU env template (single-gpu.env.example)
scripts/                   Portable single-GPU launcher (launch-single-gpu.sh)
docs/hero.png              Single-GPU benchmark hero banner
docs/ARCHITECTURE.md       Summary of all lossless (KL=0) & Tier-A optimizations
THIRD_PARTY_NOTICES.md     Upstream & optional dependency notices
LICENSE                    MIT + NO CLAUDE License (MITNC-1.0)
```

---

## Quant & Model Compatibility

- **Other GGUF quant sizes (`Q2_K..Q8_0`, `IQ1..IQ4`, `FP8`, `BF16`):** Supported via `nc_gguf.hpp` / `nc_kquant_kernels.cu`. Peak custom kernels (`MXFP4` `s_lut`, Broadwell AVX2 `W1`/`W2`, `4+4C` `Q44` `lm_head`) target `UD-Q4_K_XL` (`MXFP4` experts + `Q8_P`/`Q4_P` dense).
- **Architecture:** `strata-nemochonk` targets `nemochonk` / `mistral5` (32 DeltaProduct GDP + 8 sparse DSA 16:1 MQA layers + Tekken tokenizer). Core techniques (I-cache diet, `Q44` `lm_head`, full-vocab GPU sampler, ping-pong SSM delta log, `ADAPTIVE_D2`, `GlobalPool`, 3-tier caching) are architecture-agnostic.

---

## License & Attribution

Licensed under **`MIT + NO CLAUDE License (MITNC-1.0)`** — see [`LICENSE`](./LICENSE). Original upstream base: [`zzzprojectpage/P100-Strata-Special-Kernels`](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels). Model weights are **not** included.
