# Qwen4-35B-A3B (`UD-Q4_K_XL` & `UD-Q6_K_XL`) + DFlash2 + `Q8_0` Engram on Tesla P100 (`sm_60`) — Plug-and-Play Strata Patch Bundle

Custom Tesla P100 (`sm_60`, Pascal GP100) CUDA kernels, Qwen4 DFlash2 engine port + GP100 18.7-TFLOPS `HFMA2` DFlash2 GEMM, `Q4_0` 44.5 MiB draft head, bit-exact multi-token AVX2 `Q6_K` CPU kernels, pre-trained 40×256 expert routing profile, tuned runtime configs for **both `UD-Q4_K_XL` and `UD-Q6_K_XL`**, and a one-command plug-and-play installer for **[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)** on **[Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.25`, `q4_lite`)** at **full 256K context (`262,144` tokens)** with **`Q8_0` engram locked in RAM**, **[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** speculative drafting, and **CPU vision** — reaching **~108–109 tok/s average (~117–119 tok/s median, ~131–133 tok/s peak) decode** and **~1,078–1,186 tok/s long-context prefill** on a single 16 GB Tesla P100 for **both Q4 and Q6**!

> **Credits & Acknowledgments**
>
> - **All core engine architecture, `q4_lite` geometry, KV streaming, DFlash2 runtime, own-tower CPU vision, and Qwen4-35B-A3B support are built by Niko ([Niko1221/Strata](https://github.com/Niko1221/Strata))** — including upstream PRs `#7774`, `#7782`, `#7783`, and `#7786` bundled cleanly here for `v0.2.25`. This repository adds Pascal `sm_60` XMAD/HFMA2 kernels, the Qwen4 DFlash2 port + `prefill.cpp` `block-input` prompt taps, `STRATA_DF2_HFMA2=1` GP100 FP16 GEMM, `STRATA_DF2_HEAD_Q4=1` `Q4_0` draft head, bit-exact multi-token AVX2 `Q6_K` (`STRATA_KQ256=1`), GPU `Q6_K NCM=4`, the `G=8` `qsa_pattn.cu` fix, `native_router_topk(256, 8)` wiring, and tuned P100 presets on top of Niko's Strata engine.
> - **Quantized GGUF weights, standalone `Q8_0` engram table, and `mmproj-F16.gguf`:** [Unsloth (`unsloth/Qwen4-35B-A3B-GGUF`)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
> - **Qwen4-35B-A3B DFlash2 drafter weights:** [RadixArk (`RadixArk/Qwen4-35B-A3B-Dflash2`)](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
> - **Base model:** Qwen Team (`Qwen4-35B-A3B`).

---

## Headline Results (1× Tesla P100-PCIE-16GB + Xeon E5-2697 v3, 256K Context)

Measured on the same 6-case 256K-context suite (`--max-context 262144 --kv int8 --kv-resident 20480`, `Q8_0` engram locked in RAM via `--ple-io ram`, CPU vision loaded, `1328/715 MHz` locked clocks). Both `UD-Q4_K_XL` and `UD-Q6_K_XL` share the exact same fine-tunes (`q4_0-selq4.pack`, `--spec 8 --draft-conf 0.45`, `STRATA_DF2_HFMA2=1`, `STRATA_DF2_HEAD_Q4=1`, `STRATA_KQ256=1`, `--prefill auto:16384`, `--vram-reserve-mib 448`):

| Benchmark Case | Stock Strata `q4_lite` (`UD-Q4_K_XL`) | **`UD-Q4_K_XL` + DFlash2 + Q8 Engram (this bundle)** | **`UD-Q6_K_XL` + DFlash2 + Q8 Engram (this bundle)** |
| --- | ---: | ---: | ---: |
| First answer, code (500 tok) | `65.7 tok/s` | **`131.3 tok/s`** | **`119.1 tok/s`** |
| Code (500 tok) | `66.0 tok/s` | **`118.0 tok/s`** | **`132.9 tok/s`** |
| Creative prose — floor (500 tok) | `54.9 tok/s` | **`81.0 tok/s`** | **`74.5 tok/s`** (`77.5` @ 384 MiB reserve) |
| Thinking ON, code (700 tok) | `63.2 tok/s` | **`117.0 tok/s`** | **`124.0 tok/s`** |
| ~10K-token prompt (8,982 tok / 400 dec) | `60.5` dec (`741` pp) | **`95.1` dec (`1,085.1` pp)** | **`90.4` dec (`1,078.1` pp)** |
| ~18K-token prompt (16,049 tok / 400 dec) | `64.3` dec (`766` pp) | **`110.0` dec (`1,186.0` pp)** | **`106.3` dec (`1,180.7` pp)** |
| **6-Case Summary** | **54.9 floor / 64.3 med / 62.4 avg** | **81.0 floor / 117.0 med / 108.7 avg / 131.3 max** | **74.5 floor / 119.1 med / 107.9 avg / 132.9 max** |
| Resident VRAM Expert Cache | — | `5,548 / 10,240` (54.2%, 93.2–95.5% hit) | `4,428 / 10,240` (43.2%, 86.8–92.4% hit) |
| System RAM Used (with `Q8_0` engram in RAM) | ~44 GiB | ~55 GiB | ~63 GiB |

### Quality, Parity & Live Functional Verification
- **Unit parity tests (100% PASS):**
  - `dflash2_q4_parity`: **40/40 PASS**
  - `dflash2_parity` (XMAD `2.242 ms` & `STRATA_DF2_HFMA2=1` `1.988 ms`, **-31.5% DFlash2 GEMM latency**): **7/7 exact token match (`cos 0.999`)**
  - `dflash2_ring_test`: **5/5 scenarios bit-for-bit identical**
  - `native_expert_parity` (`q6_K/q6_K`, `q4_K/q6_K`, `q5_K/q5_K`, `q4_K/q5_K`, `iq4_nl/iq4_nl`): **0 failures** (AVX2 `Q6_K` `STRATA_KQ256=1` is 1.54–1.63× faster single-thread with 0 of 36 token-sets differing)
  - `native_dense_parity`, `native_dense_types_parity`, and `qsa_pattn_parity` (468/468 cases, 0 bit diffs across 19.6M outputs): **0 failures**
- **Decode & prompt KL/PPL (`quant_quality.py`, 4,995 positions):**
  - P100 `sm_60` kernels vs stock GPU: **top-1 `93.19%`**, **KL `0.04123`**, **`PPL 6.264`** (vs `6.344` stock GPU / `6.374` stock CPU); exact decode switches `KL 0.00000`; batched prompt path median **`KL 0.00101`**.
- **Live verified through `llama-swap` OpenAI API (`/v1/chat/completions`):**
  - **`qwen4` (`UD-Q4_K_XL` + DFlash2 + `Q8_0` engram):** `147.8 tok/s` (`175/201` drafts accepted)
  - **`qwen4-q6` (`UD-Q6_K_XL` + DFlash2 + `Q8_0` engram):** `123.6–140.7 tok/s` (`166/212` and `107/121` drafts accepted), valid OpenAI XML `tool_calls` (`get_weather`), accurate factual + code outputs
  - **CPU Vision (`mmproj-F16.gguf` + own-tower `strata-vision`):** `120.9 tok/s`, 4-quadrant color test passed
  - **39,129-token needle test (beyond 20,480 resident KV window, exercising 256K RAM KV streaming):** `1,075.5 tok/s` prefill, `94.4 tok/s` decode, exact passkey retrieved (`PASS`)

---

## Requirements

- **GPU:** 1× NVIDIA Tesla P100 16 GB (`sm_60`, Pascal GP100).
- **CUDA Toolkit:** **CUDA 12.x** (tested on **CUDA 12.9**). **Do NOT use CUDA 13+** — NVIDIA dropped `sm_60` support in CUDA 13.
- **CPU & System RAM:** Any AVX2 (or AVX-512) x86_64 Linux CPU with **>= 64 GiB RAM** for `UD-Q4_K_XL` (`~55 GiB` used) or **>= 80–96 GiB RAM** for `UD-Q6_K_XL` (`~63 GiB` used) with the `21.8 GB` `Q8_0` engram locked in RAM + 256K int8 KV + 16 GiB conversation cache. (If you have less RAM, pass `--ple-io ssd` or point `--ple-gguf` at a smaller engram file.)
- **Disk space:** **~70–85 GB free** on SSD/NVMe (`UD-Q4_K_XL` shard 1 is 24 GB, `UD-Q6_K_XL` shard 1 is 30.5 GB, shared `Q8_0` engram is 21.8 GB, `RadixArk` DFlash2 pack is 213 MiB, plus split trunk & native pack; you do **not** need shard 2 when using the standalone `Q8_0` engram!).
- **OS packages (Ubuntu/Debian):** `git build-essential python3 python3-venv`.

---

## Quickstart: One-Command Plug-and-Play Setup

```bash
git clone https://github.com/zzzprojectpage/P100-Strata-Special-Kernels.git
cd "P100-Strata-Special-Kernels/qwen4 35b a3b patches"

# Install UD-Q4_K_XL + Q8_0 Engram in RAM + RadixArk DFlash2:
./setup_qwen4_p100.sh \
  --quant q4 \
  --strata-dir "$HOME/Strata-qwen4" \
  --data-dir "/mnt/models/qwen4-35b-q4kxl" \
  --cuda-dir "/usr/local/cuda-12.9"

# Or install UD-Q6_K_XL + Q8_0 Engram in RAM + RadixArk DFlash2 (reuses built engine!):
./setup_qwen4_p100.sh \
  --quant q6 \
  --strata-dir "$HOME/Strata-qwen4" \
  --data-dir "/mnt/models/qwen4-35b-q6kxl" \
  --cuda-dir "/usr/local/cuda-12.9"
```

Useful optional flags for `setup_qwen4_p100.sh`:
- `--quant q4|q6` — select `UD-Q4_K_XL` (`q4`, default) or `UD-Q6_K_XL` (`q6`).
- `--gpu 0` — GPU index under `CUDA_DEVICE_ORDER=PCI_BUS_ID` (important if you also have a display GPU like a GTX 750 Ti!).
- `--port 8081` — default port written into the generated config and `start_qwen4_<quant>.sh`.
- `--skip-download` — skip Hugging Face downloads if files are already placed under `<data-dir>/models/` and `<data-dir>/dflash2/hf/`.
- `--no-vision` — skip `mmproj-F16.gguf` and `strata-vision` if you only want text.
- `--with-tests` — also compile all CUDA & CPU kernel parity test binaries (including `dflash2_q4_parity`, `dflash2_parity`, `dflash2_ring_test`).

> **Tip when installing both Q4 and Q6:** You can symlink `<q6-data-dir>/models/engram`, `<q6-data-dir>/dflash2`, and `<q6-data-dir>/models/mmproj-F16.gguf` to your Q4 directory to avoid storing two copies of the 21.8 GB `Q8_0` engram, 213 MiB DFlash2 pack, and vision mmproj.

Start the generated standalone server:

```bash
/mnt/models/qwen4-35b-q4kxl/start_qwen4_q4.sh
# or:
/mnt/models/qwen4-35b-q6kxl/start_qwen4_q6.sh
```

> **Strongly recommended on Tesla P100:** Lock SM and HBM2 clocks once per boot (or via a systemd service) so the card never downclocks during CPU expert offload:
> ```bash
> sudo nvidia-smi -i 0 -pm 1
> sudo nvidia-smi -i 0 -ac 715,1328
> ```

---

## Manual Step-by-Step Guide

### Step 1: Clone & Patch Strata

- **Option A — Fresh `Niko1221/Strata` `v0.2.25` (commit `781d7d5`):**
  ```bash
  git clone --depth 1 --branch v0.2.25 https://github.com/Niko1221/Strata.git Strata-qwen4
  cd Strata-qwen4
  git apply "/path/to/P100-Strata-Special-Kernels/qwen4 35b a3b patches/patches/strata-0.2.25-qwen4-p100-full.patch"
  ```
- **Option B — Newer `Niko1221/Strata` that already includes Qwen4-35B-A3B (`q4_lite`):**
  Apply ONLY the 28-file P100 + DFlash2 + AVX2 `Q6_K` patch:
  ```bash
  cd Strata-qwen4
  git apply "/path/to/P100-Strata-Special-Kernels/qwen4 35b a3b patches/patches/02-p100-sm60-q4lite-kernels.patch"
  ```
- **Option C — Upgrading an existing checkout that already applied the earlier 14-file `02` patch:**
  Apply ONLY the 15-file incremental patch:
  ```bash
  cd Strata-qwen4
  git apply "/path/to/P100-Strata-Special-Kernels/qwen4 35b a3b patches/patches/03-qwen4-dflash2-hfma2-avx2-q6k.patch"
  ```

### Step 2: Create Python Venv & Build (`sm_60`, CUDA 12.x)

```bash
cd Strata-qwen4
python3 -m venv .venv
.venv/bin/pip install -r terminal/requirements.txt cmake ninja pyyaml huggingface_hub

export PATH="/path/to/cuda-12.9/bin:$PATH"
.venv/bin/cmake -S engine -B build-q4lite-sm60 -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$PWD/.venv/bin/ninja" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="/path/to/cuda-12.9/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_GEOMETRY=q4_lite
.venv/bin/ninja -C build-q4lite-sm60 strata -j "$(nproc)"

# Own-tower CPU vision encoder (needed for Qwen4's qwen4 pre-tokenizer):
.venv/bin/cmake -S terminal/tools/vision -B build-vision -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$PWD/.venv/bin/ninja" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_PORTABLE=OFF
.venv/bin/ninja -C build-vision strata-vision -j "$(nproc)"
```

### Step 3: Download & Convert Model Weights + `Q8_0` Engram + DFlash2 Pack

```bash
# Example for UD-Q6_K_XL (replace UD-Q6_K_XL / ud-q6kxl / q6kxl with UD-Q4_K_XL / ud-q4kxl / q4kxl for Q4)
DATA_DIR="/mnt/models/qwen4-35b-q6kxl"
mkdir -p "$DATA_DIR/models" "$DATA_DIR/packs" "$DATA_DIR/dflash2/hf"

# 1) Download shard 1 (shard 2 is NOT needed when using the standalone Q8_0 engram!), Q8_0 engram, and mmproj
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  mmproj-F16.gguf \
  --local-dir "$DATA_DIR/models"

# 2) Download RadixArk Qwen4 DFlash2 drafter
.venv/bin/hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  config.json model.safetensors \
  --local-dir "$DATA_DIR/dflash2/hf"

# 3) Split 40-layer trunk view (byte-exact slices, no re-quantization)
.venv/bin/python terminal/tools/qwen4_split_gguf.py \
  --gguf "$DATA_DIR/models/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf" \
  --out  "$DATA_DIR/models/qwen4-35b-a3b-ud-q6kxl-trunk40.gguf"

# 4) Pack native weights & tokenizer
.venv/bin/python terminal/tools/iq_pack.py \
  --gguf "$DATA_DIR/models/qwen4-35b-a3b-ud-q6kxl-trunk40.gguf" \
  --out  "$DATA_DIR/packs/ud-q6kxl" --compat-bf16

# 5) Pack DFlash2 into Q4_0 weights + Q4_0 selector codebooks (213 MiB, fastest & lowest VRAM on P100)
.venv/bin/python terminal/tools/dflash2_pack.py \
  "$DATA_DIR/dflash2/hf/model.safetensors" \
  "$DATA_DIR/dflash2/hf/config.json" \
  "$DATA_DIR/dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack" \
  --q4_0 --q4_0-selector

# 6) Copy the included pre-trained 40x256 expert routing profile
cp "/path/to/P100-Strata-Special-Kernels/qwen4 35b a3b patches/profiles/expert-profile-qwen4-40x256.bin" \
   "$DATA_DIR/packs/expert-profile-qwen4-40x256.bin"
```

### Step 4: Configure & Serve

Copy `run/qwen4-35b-q4kxl.json` and/or `run/qwen4-35b-q6kxl.json` and replace `/path/to/Strata-qwen4`, `/path/to/qwen4-35b-q4kxl` (or `q6kxl`), and `/path/to/cuda-12.9` with your paths.

> **Important for custom DFlash2 packs:** Keep `"arch": "qwen4exp"`, `"drafting": "dflash2"`, `"dflash2": {"pack": "...", "family": "qwen4", "tap": "block-input"}`, and `"user_args": ["--spec", "8", "--draft-conf", "0.45"]` in the JSON config so Strata's `terminal/serve/server.py` (`drafting.apply()`) preserves your custom pack path and drafting flags.

- **Under `llama-swap`:**
  1. Copy `bin/strata-launch-qwen4` and `bin/strata-drop-cache` into `~/.local/bin/` and `chmod +x` them.
  2. Add the `qwen4` and/or `qwen4-q6` blocks from `llama-swap/qwen4-entry.yaml` into your `~/.config/llama-swap/config.yaml`.
  3. Restart `llama-swap`.
- **In OpenCode (`~/.config/opencode/opencode.json`):**
  Merge `opencode/qwen4-opencode-snippet.json` under `provider.strata.models` (includes both `qwen4` and `qwen4-q6`, 256K context, text + image, `off`/`low`/`high`/`xhigh`).

---

## What's Inside This Folder

| Path | Description |
| --- | --- |
| `setup_qwen4_p100.sh` | One-command plug-and-play installer supporting `--quant q4` and `--quant q6` (clone, patch, build, download, split, pack DFlash2, generate config & start script) |
| `patches/strata-0.2.25-qwen4-p100-full.patch` | Single combined `-p1` patch against pristine `Niko1221/Strata` `v0.2.25` (`781d7d5`) |
| `patches/01-qwen4-upstream-prs-7774-7782-7783-7786.patch` | Upstream Niko Strata Qwen4 PRs (`#7774`, `#7782`, `#7783`, `#7786`) cleanly bundled |
| `patches/02-p100-sm60-q4lite-kernels.patch` | Complete 28-file P100 `sm_60` kernel + Qwen4 DFlash2 + GP100 `HFMA2` + `Q4_0` head + AVX2 `Q6_K` patch |
| `patches/03-qwen4-dflash2-hfma2-avx2-q6k.patch` | Incremental 15-file patch adding Qwen4 DFlash2 + GP100 `HFMA2` + `Q4_0` head + AVX2 `Q6_K` + `Q6_K NCM=4` on top of the earlier 14-file P100 patch |
| `src/dflash2.cu`, `src/kq_dots_avx2.cpp`, `src/kq_dense_sm60.cuh`, `src/kq_expert_sm60.cuh` | Standalone readable copies of the custom Pascal `sm_60` CUDA and Haswell AVX2 `Q6_K` kernel sources |
| `profiles/expert-profile-qwen4-40x256.bin` | Pre-trained 40×256 Qwen4 expert routing profile (82 KB) |
| `run/qwen4-35b-q4kxl.json`, `run/qwen4-35b-q6kxl.json` | Tuned 256K-context config templates (identical DFlash2 + `HFMA2` + `HEAD_Q4` + `KQ256` + `auto:16384` + `Q8_0` engram in RAM) |
| `bin/strata-launch-qwen4`, `bin/strata-drop-cache` | Portable `llama-swap` launcher (waits for VRAM/RAM release) and rootless page-cache dropper |
| `llama-swap/qwen4-entry.yaml` | Drop-in `llama-swap` entries for both `qwen4` (`UD-Q4_K_XL`) and `qwen4-q6` (`UD-Q6_K_XL`) |
| `opencode/qwen4-opencode-snippet.json` | Drop-in OpenCode entries for `qwen4` and `qwen4-q6` (256K context, text+image, `off`/`low`/`high`/`xhigh`) |
| `tools/bench_qwen4.py`, `tools/collect_profile.py` | Portable 6-case 256K benchmark harness (supports DFlash2 overrides) & expert-profile collector |
| `BASE-COMMIT.txt`, `CHANGED-FILES.txt`, `build-flags.txt` | Exact upstream base commit, file inventory, and CMake/Ninja build flags |
| `REPORT.md` | Full kernel design, Q6-vs-Q4 progression tables, unit parity results, and live serving verification |

---

## Optional: Verify Kernel Parity & Benchmark on Your Machine

If you built with `--with-tests` (or `-DSTRATA_BUILD_TESTS=ON`):

```bash
cd /path/to/Strata-qwen4
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="/path/to/cuda-12.9/lib64:$LD_LIBRARY_PATH"

# 1) DFlash2 Q4_0 parity, full forward parity (XMAD + GP100 HFMA2), and ring rebuild parity
./build-q4lite-sm60/dflash2_q4_parity
./build-q4lite-sm60/dflash2_parity
STRATA_DF2_HFMA2=1 ./build-q4lite-sm60/dflash2_parity
./build-q4lite-sm60/dflash2_ring_test

# 2) All Qwen4 UD-Q4_K_XL & UD-Q6_K_XL GPU + AVX2 CPU expert pairs (2048x512): 0 failures
for pair in q6_K/q6_K q4_K/q6_K q4_K/q5_K q5_K/q5_K q5_K/q6_K iq4_nl/iq4_nl; do
  Q4KQ_PARITY_EMBD=2048 Q4KQ_PARITY_FF=512 STRATA_KQ_EXPERT_SM60=1 STRATA_KQ256=1 \
    ./build-q4lite-sm60/native_expert_parity --synthetic --bench "$pair"
done

# 3) Dense XMAD MMVQ & G=8 qsa_pattn fix: 0 failures
STRATA_KQ_DENSE_SM60=1 ./build-q4lite-sm60/native_dense_parity
STRATA_KQ_DENSE_SM60=1 ./build-q4lite-sm60/native_dense_types_parity
STRATA_PATTN_SM60=1 ./build-q4lite-sm60/qsa_pattn_parity

# 4) 6-case 256K floor/median/avg benchmark
python3 tools/bench_qwen4.py /path/to/qwen4-35b-q6kxl.json p100-q6-df2
```
