# Strata / PolyStrata on one Tesla P100: settings, kernels and patches

Everything here was measured on one machine:
- **GPU:** Tesla P100-PCIE-16GB (GP100, sm_60: no dp4a, no tensor cores). A GTX 750 Ti in the same box is display only.
- **CPU and RAM:** Xeon E5-2697 v3 (14 cores), 125 GiB RAM.
- **Software:** Ubuntu 24.04, CUDA 12.9.
- **Serving:** the models are served one at a time through llama-swap.

There are four setups (Strata setups built on top of [Niko1221/Strata](https://github.com/Niko1221/Strata) — full credit to Niko for the Strata engine and Qwen4 `q4_lite` support):

| Folder | Model | Engine | Speed on this machine |
| --- | --- | --- | --- |
| `qwen4 35b a3b patches/` | **Qwen4-35B-A3B `UD-Q4_K_XL`, `UD-Q6_K_XL`, & `Q8_0`** (Unsloth + Engram in RAM + Dec 7 Unsloth MTP `IQ4_NL` or RadixArk DFlash2 + CPU vision) | Strata `0.2.25` (`q4_lite`) + custom `sm_60` XMAD/HFMA2, `Q8_0` in-place, `HFMA2` FlashDecoding int8 attn, & AVX2 `Q6_K`/`Q8_0` kernels | **Q4/Q6: 108–109 tok/s avg**, **Q8 + Dec 7 MTP: ~103–119 tok/s short/code & ~95–96 tok/s sustained at 64K–128K ctx**, **1,125–1,186 tok/s long prompt** (256K ctx) |
| `inkling2/` | Inkling-2-Mini, ISTA-DASLab GSQ-RCO IQ3_S (+ DFlash 2) | PolyStrata fork + P100 kernels & FP16 prefill | 55–80 tok/s decode, 378–532 tok/s prompt reading (5.6K–90K) |
| `smart-iq3s/` | Swift 1.5 Qwen3.8-Flash-Next IQ3_S_G8 (UkisAI GSQ-RCO) & UD-Q5_K_XL | Strata 0.2.11 + sm_60 kernels | ~46–80 tok/s decode (62.3 median across tasks with DFlash 2), ~660 tok/s prompt |
| `looped-qwen38-iq3s/` | **Looped-Qwen3.8-Flash-Next (`T=2`)** IQ3_S (ISTA-DASLab GSQ-RCO + `alesha-pro` 268 MB adapter + DFlash 2) | Strata 0.2.11 + custom `sm_60` FP16 loop kernels | 33.2–51.5 tok/s decode (40.8 median / 41.6 avg), ~410–414 tok/s prompt (10K–18K) |

`llama-swap-config.yaml` is the whole llama-swap config these are served from (`smart`, `smart-ista`, `smart-q5`, `smart-abliterated`, `inkling`, `qwen4`, `qwen4-q6`, and `qwen4-q8`). The API key is not in it: it is read from the environment (`${env.STRATA_KEY}`).

## `qwen4 35b a3b patches/` - Qwen4-35B-A3B `UD-Q4_K_XL`, `UD-Q6_K_XL`, & `Q8_0` + Dec 7 MTP / DFlash2 on Strata 0.2.25 (Plug-and-Play)

Plug-and-play Tesla P100 (`sm_60`) bundle for **[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-Q4_K_XL`, `UD-Q6_K_XL`, & `Q8_0`)** paired with the standalone **engram table locked in RAM** (`--ple-io ram`) and either **[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** (`q4_0-selq4.pack`, 213 MiB) or **Unsloth's Dec 7 updated MTP (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` -> `rt-iq4nl`: `IQ4_NL` experts + `--mtp-q4 all` `Q4_0` dense/head)** on **[Niko1221/Strata](https://github.com/Niko1221/Strata) `v0.2.25`** at full 256K context (`262,144` tokens, `int8` KV streaming, and own-tower CPU vision):

- **`setup_qwen4_p100.sh`** & **`README.md`**: one-command plug-and-play installer supporting `--quant q4|q6|q8` and `--drafter auto|mtp|dflash2` (automatically defaults `q8` to Unsloth's Dec 7 MTP `IQ4_NL` + `Q4_0`, upgrades existing P100 checkouts cleanly, and writes ready-to-run JSON configs) + full manual guide with credits to Niko (`Niko1221/Strata`), Unsloth, RadixArk, and Qwen.
- **`patches/`**: `strata-0.2.25-qwen4-p100-full.patch` (single-shot patch against `Niko1221/Strata` `v0.2.25` `781d7d5`), `01-qwen4-upstream-prs-7774-7782-7783-7786.patch`, complete 32-file `02-p100-sm60-q4lite-kernels.patch`, plus incremental patches `03` (DFlash2 + `HFMA2` + AVX2 `Q6_K`), `04` (AVX2 `Q8_0` + `sm_60` `Q8_0`/`IQ2`/`IQ3`), and **`05-qwen4-q8-mtp1207-sm60-hfma2-flashattn.patch`** (zero-VRAM in-place `[qs|d]` `Q8_0` dense & LM/draft head `LDG.128` GEMV `STRATA_Q8_INPLACE=1`, packed `HFMA2` `Q8_0` Hyper-Connections `STRATA_GR_Q8_SM60=12`, software-pipelined `LDG.128` `Q8_0` GPU experts `STRATA_KQ_EXPERT_SM60=1`, and **Pascal `sm_60` `HFMA2` FlashDecoding Split-K `int8` decode attention `STRATA_ATTN_SM60_HFMA2=1`**, reaching **~95.2–95.7 tok/s** sustained decode at **64K–128K context**).
- **`profiles/expert-profile-qwen4-40x256.bin`**: pre-trained 40×256 expert routing profile (82 KB).
- **`run/qwen4-35b-q4kxl.json`**, **`run/qwen4-35b-q6kxl.json`**, **`run/qwen4-35b-q8_0.json`**, **`bin/`**, **`llama-swap/qwen4-entry.yaml`**, **`opencode/qwen4-opencode-snippet.json`**, **`tools/`**, and **`REPORT.md`**: tuned P100 configs (`q8_0.json` pre-configured for Dec 7 Unsloth MTP `rt-iq4nl`, `STRATA_ATTN_SM60_HFMA2=1`, `STRATA_SELECT_LONG_AT=0`, `STRATA_Q8_INPLACE=1`, `STRATA_GR_Q8_SM60=12`, and `--vram-reserve-mib 256` for 0 graph recaptures through 128K–256K ctx).

## `inkling2/` - Inkling-2-Mini IQ3_S on the P100

Updated from the earlier UD-Q8_K_XL setup to **ISTA-DASLab GSQ-RCO IQ3_S** with **DFlash 2** speculative decoding, **FP16 split-K prefill (`cublasHgemmStridedBatched`)**, and **long-context `q8_0` decode attention (`inkling_attend_fd_q8_kernel`)**.

- `polystrata-inkling2-p100.patch`: every change to
  [KurrynDev13/PolyStrata-Inkling2](https://github.com/KurrynDev13/PolyStrata-Inkling2) at `fb9880ff` (see `BASE-COMMITS.txt`). Apply it with `git apply` from the repo root. Includes:
  - `src/kernels/cuda/slots_sm60.cuh` and `src/kernels/cuda/kq_dense_sm60.cuh` (Pascal XMAD/shared-memory kernels + column-group fix).
  - `src/poly/hgemm_sm60.{hpp,cu}` (`STRATA_POLY_HGEMM_SM60=1`: FP16 prompt prefill via `cublasHgemmStridedBatched` for batches `>= 896` tokens).
  - `inkling_attend_fd_q8_kernel` (`STRATA_INK_ATTN_FD=1`) and `STRATA_INK_ATTN_ROWS=256` for long-context decode and prompt attention.
  - DFlash 2 drafter support (`STRATA_INK_DF2_FULL=1`, `STRATA_INK_DF2_SPLIT=0`) and Inkling 2 reasoning effort levels (`off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`).
- `llama.cpp-sm60-xmad-dp4a.patch`: sm_60 `ggml_cuda_dp4a` using PRMT sign-extension + four `XMAD.S16` instructions on the pinned llama.cpp commit (`3cf03257f2`).
- `llama-dflash2-inkling.patch`: llama.cpp DFlash 2 patch for Inkling 2.
- `build-flags.txt`: CMake cache entries (`CMAKE_CUDA_ARCHITECTURES=60`, `STRATA_EXPERIMENTAL_SM60=ON`).
- `run/inkling-iq3s.json`: current served run config (`--max-context 131072 --kv q8_0 --prompt-batch 2048 --window 4` with `inkling2-dflash2-Q8_0.gguf`). `run/inkling-q8.json` is kept from the earlier Q8 setup.
- `bin/inkling-launch`: llama-swap launcher script.
- `llama-swap/inkling-entry.yaml`: the `inkling` model entry.
- `tools/`: `cli.sh`, `forced.sh`, `tok.py`, `topk_compare.py`, `fix_dflash2_vocab.py`, `requant_p100.py`, `gguf_summary.py`, `apply_overlays.sh`, `job-lib.sh`.
- `REPORT.md` and `NOTES-2026-11-29-prefill.md`: full IQ3_S, DFlash 2, and FP16 prefill benchmarks and KL parity measurements.

## `smart-iq3s/` - Swift 1.5 Qwen3.8-Flash-Next IQ3_S_G8 & Q5 on Strata 0.2.11

Updated from ISTA-DASLab Qwen3.8-Flash-Next IQ3_S to **UkisAI Swift 1.5 Qwen3.8-Flash-Next IQ3_S_G8** (with linear-attention matrices in `Q8_0` and DFlash 2 drafting at `--draft-conf 0.8`), plus updated P100 optimizations across `smart`, `smart-q5`, and `smart-abliterated`:

- `strata-0.2.11-p100.patch`: full `diff -ruN` against the pristine Strata 0.2.11 release tree. Includes:
  - sm_60 kernels: `iq_gu_sm60.cuh`, `kq_sm60.cuh`, `kq_dense_sm60.cuh` (with column-group fix), `kq_expert_sm60.cuh`, and `ds4_q5k_sm60.cuh`.
  - Prefill & attention updates: `src/prefill/gemm.cu`, `src/prefill/prefill.cpp`, `src/kernels/cuda/qsa_pattn.cu`, `src/kernels/cuda/dflash2.cu`, `src/kernels/cuda/fused_gr.cu`, `src/kernels/cuda/verify_kernels.cu`.
  - Parity & benchmark tools under `tools/` and `serve/` updates.
  - `CHANGED-FILES.txt` lists all added/modified files.
- `build-flags.txt`: CMake cache entries of `build-sm60` (`CMAKE_CUDA_ARCHITECTURES=60`, `STRATA_EXPERIMENTAL_SM60=ON`).
- `run/swift-iq3s-g8.json`: current served `smart` config (Swift 1.5 IQ3_S_G8, `--kv int8 --kv-resident 32768 --spec 6 --draft dflash2 --draft-conf 0.8 --pcie-frac 0.22 --pool-workers 13`, `STRATA_HGEMM_SM60=3`, `STRATA_GR_V3=1`, `STRATA_PATTN_SM60=1`, `STRATA_QFUSE=1`, `STRATA_SELECT_SIMT=2`, etc.).
- `run/smart-q5.json` and `run/smart-q5-abl.json`: updated `UD-Q5_K_XL` configs (`STRATA_KQ_EXPERT_SM60=1`, `STRATA_KQ256=1`, `STRATA_HGEMM_SM60=2`, `--pcie-frac 0.08`, `--pool-workers 13`). `run/smart-iq3s-0211-kvres.json` is kept from the earlier ISTA IQ3_S setup.
- `llama-swap/smart-entry.yaml`: the `smart` model entry.
- `bin/strata-launch-0211` and `bin/strata-p100-os-tune.sh`: launcher and Linux/PCIe/sysctl tuning helper.
- `notes/`: `Swift-1.5-G8-REPORT.md` (quality & speed vs Smart IQ3_S), `Swift-1.5-DFlash2-AB.md` (drafter A/B sweep), plus earlier `Strata-P100-speedups.md` and `Strata-smart-Q4-notes.md`.

## `looped-qwen38-iq3s/` - Looped-Qwen3.8-Flash-Next (`T=2`) IQ3_S on Strata 0.2.11

Adds [alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) (268 MB recurrent-depth adapter running 2 passes over core layers `[16, 32)` + coda LoRAs on `[32, 40)`) to `smart-ista` with custom Tesla P100 (`sm_60`) loop-adapter kernels and zero quality loss vs the FP32 looped reference. Completely opt-in behind `--loop-adapter` so stock `smart` is unaffected.

- **`README.md`**: step-by-step instructions to download the adapter, patch Strata 0.2.11, build for `sm_60`, configure standalone or `llama-swap`, and verify parity.
- **`strata-0.2.11-p100-looped-full.patch`**: complete `-p1` patch against pristine Strata 0.2.11 (all P100 kernels + loop adapter).
- **`looped-adapter-sm60.patch`**: incremental `-p1` patch on top of `smart-iq3s/strata-0.2.11-p100.patch` (includes `src/kernels/cuda/loop_adapter_sm60.cuh`, `src/kernels/cuda/loop_adapter.cu`, `include/strata/kernels/loop_adapter.hpp`, `STRATA_LOOP_PROFILE_WEIGHT`, plus the Dec 1 `dp4a.hpp` XMAD / `qsa_select.cu` HFMA2 `STRATA_SELECT_SIMT=3` / `iq_gu_sm60.cuh` updates).
- **`src/`**: standalone copies of `loop_adapter.hpp`, `loop_adapter.cu`, and `loop_adapter_sm60.cuh` (11.2× faster CrossPassMixer on P100, prescaled FP16 2D adapter weights saving 123 MiB VRAM, fused multi-target LoRAs, cached unit `m_prev`, `cublasGemmEx` prefill).
- **`run/ista-iq3s-looped.json`** & **`llama-swap/smart-ista-entry.yaml`**: served `smart-ista` config (`STRATA_LOOP_SM60=1`, `STRATA_LOOP_FP16=1`, `STRATA_LOOP_PROFILE_WEIGHT=1.8`, `--vram-reserve-mib 448` → `4,607` VRAM expert cache slots).
- **`tools/`**: `loop_adapter_sm60_check.cu` (P100 microbenchmark & parity), `loop_bench.py`, and `compare_runs.py`.
- **`REPORT.md`**: full P100 kernel design notes, `quant_quality.py` prefill/decode KL & PPL parity proof (`100.00%` prefill top-1 `KL 0.00267`; `97.08%` decode top-1 `KL 0.00717`, `PPL 4.071` vs ref `4.080`), 6-case floor speedups (`30.9 → 33.2` floor, `36.2 → 40.8` median, `38.3 → 41.6` avg tok/s), and ablations.

Paths in the configs are this machine's (`/home/test/...`, `/mnt/models/...`); change them for yours.
