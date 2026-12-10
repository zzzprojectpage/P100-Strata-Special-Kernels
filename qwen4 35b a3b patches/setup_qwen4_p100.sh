#!/usr/bin/env bash
# =============================================================================
# Plug-and-play Tesla P100 (sm_60) installer for Qwen4-35B-A3B (UD-Q4_K_XL,
# UD-Q6_K_XL, or Q8_0) + Q8_0 Engram in RAM + Dec 7 Unsloth MTP (IQ4_NL + Q4_0)
# or RadixArk DFlash2 on Niko1221/Strata v0.2.25.
#
# Credits:
#   - Strata engine & Qwen4 q4_lite support: Niko (https://github.com/Niko1221/Strata)
#   - GGUF quants, Dec 7 MTP & Q8_0 engram:  Unsloth (https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
#   - Qwen4-35B-A3B DFlash2 drafter:         RadixArk (https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
#   - Base model & Dec 7 MTP weights:        Qwen Team (https://huggingface.co/Qwen/Qwen4-35B-A3B)
#
# Usage:
#   ./setup_qwen4_p100.sh [options]
#
# Options:
#   --quant q4|q6|q8         Unsloth quant: q4 (UD-Q4_K_XL, default), q6 (UD-Q6_K_XL), or q8 (Q8_0)
#   --drafter auto|mtp|dflash2  Draft model: auto (mtp for q8, dflash2 for q4/q6), mtp (Dec 7 Unsloth IQ4_NL+Q4_0), or dflash2
#   --strata-dir DIR         Where to clone & build Strata (default: ~/Strata-qwen4)
#   --data-dir DIR           Where to store model/pack/drafter/config (default: ~/strata-data/qwen4-35b-<quant>)
#   --cuda-dir DIR           Path to CUDA 12.x toolkit root (auto-detected if omitted)
#   --gpu INDEX              CUDA GPU index under PCI_BUS_ID order (default: 0)
#   --port PORT              Default server port for generated config (default: 8081)
#   --jobs N                 Parallel build jobs (default: nproc)
#   --skip-download          Skip Hugging Face download (use existing files in --data-dir)
#   --no-vision              Skip building strata-vision & downloading mmproj-F16.gguf
#   --with-tests             Also build CUDA & CPU kernel parity test targets
#   -h, --help               Show this help
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

QUANT="${QUANT:-q4}"
DRAFTER="${DRAFTER:-auto}"
STRATA_DIR="${STRATA_DIR:-$HOME/Strata-qwen4}"
DATA_DIR="${DATA_DIR:-}"
CUDA_DIR="${CUDA_DIR:-}"
GPU_IDX="${GPU_IDX:-0}"
PORT="${PORT:-8081}"
JOBS="${JOBS:-$(nproc)}"
SKIP_DOWNLOAD=0
WITH_VISION=1
WITH_TESTS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quant)         QUANT="$2"; shift 2 ;;
    --drafter)       DRAFTER="$2"; shift 2 ;;
    --strata-dir)    STRATA_DIR="$2"; shift 2 ;;
    --data-dir)      DATA_DIR="$2"; shift 2 ;;
    --cuda-dir)      CUDA_DIR="$2"; shift 2 ;;
    --gpu)           GPU_IDX="$2"; shift 2 ;;
    --port)          PORT="$2"; shift 2 ;;
    --jobs)          JOBS="$2"; shift 2 ;;
    --skip-download) SKIP_DOWNLOAD=1; shift ;;
    --no-vision)     WITH_VISION=0; shift ;;
    --with-tests)    WITH_TESTS=1; shift ;;
    -h|--help)
      sed -n '2,30p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1 (try --help)" >&2
      exit 1
      ;;
  esac
done

case "$QUANT" in
  q4|Q4|q4_k_xl|ud-q4_k_xl|UD-Q4_K_XL)
    QUANT_TAG="q4"
    DEFAULT_SUBDIR="qwen4-35b-q4kxl"
    HF_DIR="UD-Q4_K_XL"
    SHARD1_REL="UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    TRUNK_NAME="qwen4-35b-a3b-ud-q4kxl-trunk40.gguf"
    PACK_SUB="ud-q4kxl"
    TPL_NAME="qwen4-35b-q4kxl.json"
    TPL_PLACEHOLDER="/path/to/qwen4-35b-q4kxl"
    ;;
  q6|Q6|q6_k_xl|ud-q6_k_xl|UD-Q6_K_XL)
    QUANT_TAG="q6"
    DEFAULT_SUBDIR="qwen4-35b-q6kxl"
    HF_DIR="UD-Q6_K_XL"
    SHARD1_REL="UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
    TRUNK_NAME="qwen4-35b-a3b-ud-q6kxl-trunk40.gguf"
    PACK_SUB="ud-q6kxl"
    TPL_NAME="qwen4-35b-q6kxl.json"
    TPL_PLACEHOLDER="/path/to/qwen4-35b-q6kxl"
    ;;
  q8|Q8|q8_0|Q8_0)
    QUANT_TAG="q8"
    DEFAULT_SUBDIR="qwen4-35b-q8_0"
    HF_DIR="Q8_0"
    SHARD1_REL="Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
    TRUNK_NAME="qwen4-35b-a3b-q8_0-trunk40.gguf"
    PACK_SUB="q8_0"
    TPL_NAME="qwen4-35b-q8_0.json"
    TPL_PLACEHOLDER="/path/to/qwen4-35b-q8_0"
    ;;
  *)
    echo "ERROR: Unsupported --quant '$QUANT'. Use 'q4' (UD-Q4_K_XL), 'q6' (UD-Q6_K_XL), or 'q8' (Q8_0)." >&2
    exit 1
    ;;
esac

if [[ "$DRAFTER" == "auto" ]]; then
  if [[ "$QUANT_TAG" == "q8" ]]; then
    DRAFTER="mtp"
  else
    DRAFTER="dflash2"
  fi
fi
case "$DRAFTER" in
  mtp|MTP)         DRAFTER="mtp"; DRAFTER_DESC="Dec 7 Unsloth MTP (IQ4_NL + Q4_0)" ;;
  dflash2|DFLASH2) DRAFTER="dflash2"; DRAFTER_DESC="RadixArk DFlash2 (Q4_0-selQ4)" ;;
  *)
    echo "ERROR: Unsupported --drafter '$DRAFTER'. Use 'auto', 'mtp', or 'dflash2'." >&2
    exit 1
    ;;
esac

[[ -z "$DATA_DIR" ]] && DATA_DIR="$HOME/strata-data/$DEFAULT_SUBDIR"
STRATA_DIR="$(realpath -m "$STRATA_DIR")"
DATA_DIR="$(realpath -m "$DATA_DIR")"

echo "==================================================================="
echo " Qwen4-35B-A3B $HF_DIR + $DRAFTER_DESC + Engram (Tesla P100 sm_60)"
echo "==================================================================="
echo " Patch bundle: $SCRIPT_DIR"
echo " Quantization: $HF_DIR (--quant $QUANT_TAG)"
echo " Drafter:      $DRAFTER_DESC (--drafter $DRAFTER)"
echo " Strata dir:   $STRATA_DIR"
echo " Data dir:     $DATA_DIR"
echo " GPU index:    $GPU_IDX (CUDA_DEVICE_ORDER=PCI_BUS_ID)"
echo " Vision:       $([[ $WITH_VISION -eq 1 ]] && echo enabled || echo disabled)"
echo " Build jobs:   $JOBS"
echo ""

# ---------------------------------------------------------------------------
# 1. Detect CUDA 12.x (CUDA 13+ dropped sm_60!)
# ---------------------------------------------------------------------------
detect_cuda12() {
  local cand nvcc_bin ver major
  local candidates=()
  [[ -n "$CUDA_DIR" ]] && candidates+=("$CUDA_DIR")
  candidates+=(
    "$HOME/cuda-12.9" "$HOME/cuda-12.8" "$HOME/cuda-12.6" "$HOME/cuda-12"
    /usr/local/cuda-12.9 /usr/local/cuda-12.8 /usr/local/cuda-12.6 /usr/local/cuda-12 /usr/local/cuda
  )
  if command -v nvcc >/dev/null 2>&1; then
    candidates+=("$(dirname "$(dirname "$(command -v nvcc)")")")
  fi
  for cand in "${candidates[@]}"; do
    nvcc_bin="$cand/bin/nvcc"
    if [[ -x "$nvcc_bin" ]]; then
      ver="$("$nvcc_bin" --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1.\2/p' | head -n1)"
      major="${ver%%.*}"
      if [[ "$major" == "12" ]]; then
        CUDA_DIR="$cand"
        echo "[1/7] Found CUDA $ver at $CUDA_DIR"
        return 0
      fi
    fi
  done
  echo "ERROR: Could not find CUDA 12.x (nvcc). Tesla P100 (sm_60) requires CUDA 12.x (CUDA 13 dropped sm_60)." >&2
  echo "Install CUDA 12.6-12.9 and re-run with: --cuda-dir /path/to/cuda-12.9" >&2
  exit 1
}
detect_cuda12
export PATH="$CUDA_DIR/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_DIR/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

for tool in git python3 g++ gcc; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: Missing required tool '$tool'. Install build-essential git python3 python3-venv." >&2
    exit 1
  fi
done

# ---------------------------------------------------------------------------
# 2. Clone Niko1221/Strata at v0.2.25 and apply P100 Qwen4 patches cleanly
# ---------------------------------------------------------------------------
FULL_PATCH="$SCRIPT_DIR/patches/strata-0.2.25-qwen4-p100-full.patch"
INCR_PATCH3="$SCRIPT_DIR/patches/03-qwen4-dflash2-hfma2-avx2-q6k.patch"
INCR_PATCH4="$SCRIPT_DIR/patches/04-qwen4-q8-iq-sm60-avx2.patch"
INCR_PATCH5="$SCRIPT_DIR/patches/05-qwen4-q8-mtp1207-sm60-hfma2-flashattn.patch"
INCR_PATCH7="$SCRIPT_DIR/patches/07-p100-sm60-zen3-optin.patch"
if [[ ! -f "$FULL_PATCH" ]]; then
  echo "ERROR: Patch not found at $FULL_PATCH" >&2
  exit 1
fi

echo "[2/7] Preparing Niko1221/Strata v0.2.25 in $STRATA_DIR ..."
if [[ ! -d "$STRATA_DIR/.git" ]]; then
  git clone --depth 1 --branch v0.2.25 https://github.com/Niko1221/Strata.git "$STRATA_DIR"
fi

cd "$STRATA_DIR"
if [[ -f "engine/src/kernels/cuda/qsa_attn_sm60.cuh" ]] && grep -q "native_q8_0_inplace_enabled" engine/src/kernels/cuda/native_mmvq.cu 2>/dev/null; then
  echo "      Full P100 + MTP1207 + HFMA2 FlashDecoding int8 attn + Q8_0 in-place patch already applied — skipping."
elif grep -q "q8_0_gu_rows_avx2" engine/src/kernels/cpu/kq_dots_avx2.cpp 2>/dev/null && [[ -f "$INCR_PATCH5" ]]; then
  git apply --whitespace=nowarn "$INCR_PATCH5"
  echo "      Upgraded existing P100 checkout with 05-qwen4-q8-mtp1207-sm60-hfma2-flashattn.patch."
elif grep -q "gemm4_sm60_hfma2_kernel" engine/src/kernels/cuda/dflash2.cu 2>/dev/null && [[ -f "$INCR_PATCH4" && -f "$INCR_PATCH5" ]]; then
  git apply --whitespace=nowarn "$INCR_PATCH4"
  git apply --whitespace=nowarn "$INCR_PATCH5"
  echo "      Upgraded existing P100 checkout with 04 + 05 patches."
elif [[ -f "engine/src/kernels/cuda/kq_expert_sm60.cuh" && -f "$INCR_PATCH3" && -f "$INCR_PATCH4" && -f "$INCR_PATCH5" ]]; then
  git apply --whitespace=nowarn "$INCR_PATCH3"
  git apply --whitespace=nowarn "$INCR_PATCH4"
  git apply --whitespace=nowarn "$INCR_PATCH5"
  echo "      Upgraded existing P100 checkout with 03 + 04 + 05 patches."
else
  git checkout -B qwen4-p100
  git apply --whitespace=nowarn "$FULL_PATCH"
  echo "      Applied strata-0.2.25-qwen4-p100-full.patch cleanly."
fi
if [[ -f "$INCR_PATCH7" ]] && ! grep -q "STRATA_POOL_CCD_LOCAL" engine/src/kernels/cpu/pool.cpp 2>/dev/null; then
  git apply --whitespace=nowarn "$INCR_PATCH7"
  echo "      Applied 07-p100-sm60-zen3-optin.patch (opt-in sm_60 & Zen 3 / dual-CCD switches)."
fi

# ---------------------------------------------------------------------------
# 3. Create Python venv (with cmake, ninja, huggingface_hub, Strata reqs)
# ---------------------------------------------------------------------------
echo "[3/7] Setting up Python virtual environment ($STRATA_DIR/.venv) ..."
if [[ ! -x "$STRATA_DIR/.venv/bin/python" ]]; then
  python3 -m venv "$STRATA_DIR/.venv"
fi
"$STRATA_DIR/.venv/bin/pip" install -q --upgrade pip
"$STRATA_DIR/.venv/bin/pip" install -q -r "$STRATA_DIR/terminal/requirements.txt" cmake ninja pyyaml huggingface_hub

CMAKE="$STRATA_DIR/.venv/bin/cmake"
NINJA="$STRATA_DIR/.venv/bin/ninja"
PY="$STRATA_DIR/.venv/bin/python"

# ---------------------------------------------------------------------------
# 4. Build Strata q4_lite P100 sm_60 engine (+ optional strata-vision)
# ---------------------------------------------------------------------------
echo "[4/7] Building Strata q4_lite engine for Tesla P100 (sm_60) ..."
TEST_FLAG=OFF
[[ $WITH_TESTS -eq 1 ]] && TEST_FLAG=ON

"$CMAKE" -S "$STRATA_DIR/engine" -B "$STRATA_DIR/build-q4lite-sm60" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$NINJA" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDA_DIR/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS="$TEST_FLAG" \
  -DSTRATA_GEOMETRY=q4_lite
"$NINJA" -C "$STRATA_DIR/build-q4lite-sm60" strata -j "$JOBS"

if [[ $WITH_TESTS -eq 1 ]]; then
  "$NINJA" -C "$STRATA_DIR/build-q4lite-sm60" \
    native_expert_parity native_dense_parity native_dense_types_parity \
    qsa_pattn_parity qsa_select_long_parity qsa_select_bench \
    kv_stream_parity kv_window_parity batch_rows_parity qsa_rows_bench \
    dflash2_q4_parity dflash2_parity dflash2_ring_test \
    kq_dots_avx2_test kq_cpu_bench -j "$JOBS"
fi

if [[ $WITH_VISION -eq 1 ]]; then
  echo "      Building own-tower CPU strata-vision ..."
  "$CMAKE" -S "$STRATA_DIR/terminal/tools/vision" -B "$STRATA_DIR/build-vision" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$NINJA" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_PORTABLE=OFF
  "$NINJA" -C "$STRATA_DIR/build-vision" strata-vision -j "$JOBS"
fi

# ---------------------------------------------------------------------------
# 5. Download Unsloth GGUF shard 1 + Q8_0 engram + mmproj + Drafter (MTP or DFlash2)
# ---------------------------------------------------------------------------
MODEL_DIR="$DATA_DIR/models"
PACK_DIR="$DATA_DIR/packs/$PACK_SUB"
DF2_HF_DIR="$DATA_DIR/dflash2/hf"
DF2_PACK="$DATA_DIR/dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack"
MTP_DIR="$DATA_DIR/mtp-1207"
MTP_GGUF="$MTP_DIR/mtp-Qwen4-35B-A3B-Q8_0.gguf"
MTP_RT_DIR="$MTP_DIR/rt-iq4nl"
PROF_PATH="$DATA_DIR/packs/expert-profile-qwen4-40x256.bin"
TRUNK_GGUF="$MODEL_DIR/$TRUNK_NAME"
SHARD1="$MODEL_DIR/$SHARD1_REL"
ENGRAM_Q8="$MODEL_DIR/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
MMPROJ="$MODEL_DIR/mmproj-F16.gguf"

mkdir -p "$MODEL_DIR" "$DATA_DIR/packs" "$DF2_HF_DIR" "$MTP_DIR"

if [[ $SKIP_DOWNLOAD -eq 0 ]]; then
  echo "[5/7] Downloading $HF_DIR shard 1 + Q8_0 engram + $DRAFTER_DESC ..."
  HF_FILES=(
    "$SHARD1_REL"
    "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
  )
  [[ $WITH_VISION -eq 1 ]] && HF_FILES+=("mmproj-F16.gguf")
  [[ "$DRAFTER" == "mtp" ]] && HF_FILES+=("MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf")
  "$PY" - "$MODEL_DIR" "$DF2_HF_DIR" "$MTP_DIR" "$DRAFTER" "${HF_FILES[@]}" <<'PYEOF'
import shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

model_dir, df2_dir, mtp_dir, drafter = sys.argv[1:5]
for fname in sys.argv[5:]:
    print(f"  -> unsloth/Qwen4-35B-A3B-GGUF: {fname} ...", flush=True)
    p = hf_hub_download(repo_id="unsloth/Qwen4-35B-A3B-GGUF", filename=fname, local_dir=model_dir)
    if fname == "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf":
        dst = Path(mtp_dir) / "mtp-Qwen4-35B-A3B-Q8_0.gguf"
        if not dst.exists():
            shutil.copy2(p, dst)
if drafter == "dflash2":
    for fname in ("config.json", "model.safetensors"):
        print(f"  -> RadixArk/Qwen4-35B-A3B-Dflash2: {fname} ...", flush=True)
        hf_hub_download(repo_id="RadixArk/Qwen4-35B-A3B-Dflash2", filename=fname, local_dir=df2_dir)
PYEOF
else
  echo "[5/7] Skipping download (--skip-download)."
  if [[ "$DRAFTER" == "mtp" && ! -f "$MTP_GGUF" && -f "$MODEL_DIR/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" ]]; then
    ln -sf "$MODEL_DIR/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" "$MTP_GGUF"
  fi
fi

for req_file in "$SHARD1" "$ENGRAM_Q8"; do
  if [[ ! -f "$req_file" ]]; then
    echo "ERROR: Expected model file missing: $req_file" >&2
    exit 1
  fi
done
if [[ "$DRAFTER" == "dflash2" ]]; then
  for req_file in "$DF2_HF_DIR/config.json" "$DF2_HF_DIR/model.safetensors"; do
    if [[ ! -f "$req_file" ]]; then
      echo "ERROR: Expected DFlash2 file missing: $req_file" >&2
      exit 1
    fi
  done
elif [[ ! -f "$MTP_GGUF" && ! -f "$MTP_RT_DIR/experts.bin" ]]; then
  echo "ERROR: Expected MTP file missing: $MTP_GGUF" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# 6. Split trunk GGUF, build native pack, pack drafter (MTP IQ4_NL or DFlash2), copy profile
# ---------------------------------------------------------------------------
echo "[6/7] Converting GGUF -> trunk40, native pack, $DRAFTER_DESC pack, and 40x256 profile ..."
if [[ ! -f "$TRUNK_GGUF" ]]; then
  "$PY" "$STRATA_DIR/terminal/tools/qwen4_split_gguf.py" \
    --gguf "$SHARD1" --out "$TRUNK_GGUF"
else
  echo "      trunk40 already exists: $TRUNK_GGUF"
fi

if [[ ! -f "$PACK_DIR/dense.bin" ]]; then
  "$PY" "$STRATA_DIR/terminal/tools/iq_pack.py" \
    --gguf "$TRUNK_GGUF" --out "$PACK_DIR" --compat-bf16
else
  echo "      pack already exists: $PACK_DIR"
fi

if [[ "$DRAFTER" == "mtp" ]]; then
  if [[ ! -f "$MTP_RT_DIR/experts.bin" || ! -f "$MTP_RT_DIR/dense.bin" ]]; then
    "$PY" "$STRATA_DIR/terminal/tools/qwen4_mtp_rt.py" \
      --gguf "$MTP_GGUF" --out "$MTP_RT_DIR" --experts iq4_nl
  else
    echo "      MTP IQ4_NL runtime pack already exists: $MTP_RT_DIR"
  fi
else
  if [[ ! -f "$DF2_PACK" ]]; then
    "$PY" "$STRATA_DIR/terminal/tools/dflash2_pack.py" \
      "$DF2_HF_DIR/model.safetensors" "$DF2_HF_DIR/config.json" "$DF2_PACK" \
      --q4_0 --q4_0-selector
  else
    echo "      DFlash2 pack already exists: $DF2_PACK"
  fi
fi

if [[ ! -f "$PROF_PATH" ]]; then
  cp "$SCRIPT_DIR/profiles/expert-profile-qwen4-40x256.bin" "$PROF_PATH"
  cp "$SCRIPT_DIR/profiles/expert-profile-qwen4-40x256.bin" "${PROF_PATH%.bin}.seed.bin"
  echo "      Installed pre-trained 40x256 expert profile -> $PROF_PATH"
else
  echo "      Expert profile already exists: $PROF_PATH"
fi

# ---------------------------------------------------------------------------
# 7. Render ready-to-run config JSON + launcher script
# ---------------------------------------------------------------------------
CFG_OUT="$DATA_DIR/$TPL_NAME"
START_SCRIPT="$DATA_DIR/start_qwen4_${QUANT_TAG}.sh"
PHYS_CORES="$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l || nproc)"
[[ -z "$PHYS_CORES" || "$PHYS_CORES" -lt 1 ]] && PHYS_CORES="$(nproc)"

echo "[7/7] Writing ready-to-run config ($CFG_OUT) and launcher ($START_SCRIPT) ..."
"$PY" - "$SCRIPT_DIR/run/$TPL_NAME" "$CFG_OUT" \
  "$STRATA_DIR" "$DATA_DIR" "$TPL_PLACEHOLDER" "$CUDA_DIR" "$GPU_IDX" "$PORT" "$WITH_VISION" "$PHYS_CORES" "$DRAFTER" "$MTP_RT_DIR" "$DF2_PACK" <<'PYEOF'
import json, sys
from pathlib import Path

(tpl_path, out_path, strata_dir, data_dir, data_ph, cuda_dir, gpu_idx, port,
 with_vision, cores, drafter, mtp_rt_dir, df2_pack) = sys.argv[1:14]
cfg = json.loads(Path(tpl_path).read_text())

def sub(s):
    return (s.replace("/path/to/Strata-qwen4", strata_dir)
             .replace(data_ph, data_dir)
             .replace("/path/to/cuda-12.9", cuda_dir))

def del_flag(lst, flag, has_val=True):
    while flag in lst:
        i = lst.index(flag)
        del lst[i : i + (2 if has_val else 1)]

def set_flag(lst, flag, val):
    if flag in lst:
        lst[lst.index(flag) + 1] = val
    else:
        lst.extend([flag, val])

cfg["exe"] = sub(cfg["exe"])
if "dflash2" in cfg and "pack" in cfg["dflash2"]:
    cfg["dflash2"]["pack"] = sub(cfg["dflash2"]["pack"])
cfg["args"] = [sub(a) for a in cfg["args"]]
cfg["cwd"] = sub(cfg["cwd"])
cfg["tokenizer"] = sub(cfg["tokenizer"])
cfg["log"] = sub(cfg["log"])
cfg["lib_dirs"] = [sub(d) for d in cfg["lib_dirs"]]
cfg["gpu"] = int(gpu_idx)
cfg["port"] = int(port)

args = cfg["args"]
if drafter == "mtp":
    cfg["drafting"] = "mtp"
    cfg.pop("dflash2", None)
    for fl in ("--draft", "--draft-model", "--draft-tap", "--draft-fallback", "--draft-conf"):
        del_flag(args, fl, True)
    set_flag(args, "--mtp", mtp_rt_dir)
    set_flag(args, "--mtp-hnorm", "stream")
    set_flag(args, "--mtp-q4", "all")
    set_flag(args, "--mtp-draft-vocab", f"{strata_dir}/terminal/data/draft_vocab_en.bin")
    set_flag(args, "--spec", "6")
    set_flag(args, "--spec-min-p", "0.70")
    cfg["user_args"] = ["--spec", "6", "--spec-min-p", "0.70"]
    cfg.setdefault("env", {}).update({
        "STRATA_ATTN_SM60_HFMA2": "1",
        "STRATA_SELECT_LONG_AT": "0",
        "STRATA_SPEC_COST": "0",
    })
else:
    cfg["drafting"] = "dflash2"
    cfg["dflash2"] = {"pack": df2_pack, "family": "qwen4", "tap": "block-input"}
    for fl in ("--mtp", "--mtp-hnorm", "--mtp-q4", "--spec-min-p"):
        del_flag(args, fl, True)
    set_flag(args, "--draft", "dflash2")
    set_flag(args, "--draft-model", df2_pack)
    set_flag(args, "--draft-tap", "block-input")
    set_flag(args, "--draft-fallback", "none")
    set_flag(args, "--mtp-draft-vocab", f"{strata_dir}/terminal/data/draft_vocab_en.bin")
    set_flag(args, "--spec", "8")
    set_flag(args, "--draft-conf", "0.45")
    cfg["user_args"] = ["--spec", "8", "--draft-conf", "0.45"]

if int(with_vision) == 1:
    cfg["vision"]["exe"] = sub(cfg["vision"]["exe"])
    cfg["vision"]["mmproj"] = sub(cfg["vision"]["mmproj"])
    cfg["vision"]["model"] = sub(cfg["vision"]["model"])
    cfg["vision"]["threads"] = int(cores)
else:
    cfg.pop("vision", None)
    cfg["args"] = [a for a in cfg["args"] if a != "--vision"]

Path(out_path).write_text(json.dumps(cfg, indent=1) + "\n")
PYEOF

cat > "$START_SCRIPT" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$STRATA_DIR/terminal\${PYTHONPATH:+:\$PYTHONPATH}"
cd "$STRATA_DIR"
exec "$STRATA_DIR/.venv/bin/python" "$STRATA_DIR/terminal/serve/server.py" \\
  --engine strata --config "$CFG_OUT" --port "\${1:-$PORT}"
EOF
chmod +x "$START_SCRIPT"

echo ""
echo "==================================================================="
echo " DONE! Qwen4-35B-A3B $HF_DIR + $DRAFTER_DESC is ready on your Tesla P100."
echo "==================================================================="
echo " Start standalone server:"
echo "   $START_SCRIPT"
echo ""
echo " API endpoint (OpenAI-compatible):"
echo "   http://127.0.0.1:$PORT/v1/chat/completions"
echo ""
echo " Tip: lock P100 clocks for max stable throughput:"
echo "   sudo nvidia-smi -i $GPU_IDX -pm 1 && sudo nvidia-smi -i $GPU_IDX -ac 715,1328"
echo "==================================================================="
