#!/usr/bin/env bash
# Build the Dec31 Update optimized Strata engines (NemoChonk + Qwen4).
# Usage:
#   ./build-engines.sh --target p100          # 1x or 2+ Tesla P100 (sm_60)
#   ./build-engines.sh --target 2xp100        # 2+ Tesla P100 (sm_60)
#   ./build-engines.sh --target p100+v100     # Mixed P100 (sm_60) + V100 (sm_70) fatbinary
# Optional:
#   --engine all|nemochonk|qwen4              # default: all
#   --cuda /path/to/cuda-12.9                 # default: auto-detect nvcc on PATH or /usr/local/cuda-12.9
#   --jobs N                                  # default: $(nproc)
set -euo pipefail

TARGET="p100"
ENGINE="all"
CUDA_HOME=""
JOBS="$(nproc)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target) TARGET="$2"; shift 2 ;;
    --engine) ENGINE="$2"; shift 2 ;;
    --cuda)   CUDA_HOME="$2"; shift 2 ;;
    --jobs)   JOBS="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEC31_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

if [[ -n "$CUDA_HOME" ]]; then
  export PATH="$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
elif ! command -v nvcc >/dev/null 2>&1; then
  for d in /usr/local/cuda-12.9 /usr/local/cuda-12 /usr/local/cuda "$HOME/cuda-12.9"; do
    if [[ -x "$d/bin/nvcc" ]]; then
      export PATH="$d/bin:$PATH"
      export LD_LIBRARY_PATH="$d/lib64:${LD_LIBRARY_PATH:-}"
      break
    fi
  done
fi

if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: nvcc not found. Install CUDA 12.9 (CUDA 13+ dropped sm_60) or pass --cuda /path/to/cuda-12.9" >&2
  exit 1
fi

case "$TARGET" in
  p100|2xp100|sm60)
    CUDA_ARCHS="60"
    SUFFIX="sm60"
    ;;
  p100+v100|v100+p100|sm60+sm70)
    CUDA_ARCHS="60;70"
    SUFFIX="sm60-sm70"
    ;;
  *)
    echo "ERROR: unsupported --target '$TARGET' (use p100, 2xp100, or p100+v100)" >&2
    exit 1
    ;;
esac

echo "[build-engines] target=$TARGET CUDA_ARCHITECTURES=$CUDA_ARCHS jobs=$JOBS nvcc=$(which nvcc)"

if [[ "$ENGINE" == "all" || "$ENGINE" == "nemochonk" ]]; then
  NC_SRC="$DEC31_DIR/engine/nemochonk/engine/src/nemochonk"
  NC_BLD="$DEC31_DIR/build-nemochonk-$SUFFIX"
  echo "[build-engines] Building strata-nemochonk -> $NC_BLD"
  cmake -S "$NC_SRC" -B "$NC_BLD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS"
  cmake --build "$NC_BLD" --target strata-nemochonk nc_unit_test -j "$JOBS"
  if command -v objdump >/dev/null 2>&1; then
    ZMM_COUNT=$(objdump -d "$NC_BLD/strata-nemochonk" | grep -c '%zmm' || true)
    echo "[build-engines] Built: $NC_BLD/strata-nemochonk (ZMM_COUNT=$ZMM_COUNT)"
  else
    echo "[build-engines] Built: $NC_BLD/strata-nemochonk"
  fi
fi

if [[ "$ENGINE" == "all" || "$ENGINE" == "qwen4" ]]; then
  Q4_SRC="$DEC31_DIR/engine/qwen4/engine"
  Q4_BLD="$DEC31_DIR/build-q4lite-$SUFFIX"
  echo "[build-engines] Building Qwen4 strata -> $Q4_BLD"
  cmake -S "$Q4_SRC" -B "$Q4_BLD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" \
    -DSTRATA_EXPERIMENTAL_SM60=ON \
    -DSTRATA_GEOMETRY=q4_lite
  cmake --build "$Q4_BLD" --target strata -j "$JOBS"
  echo "[build-engines] Built: $Q4_BLD/strata"
fi

echo "[build-engines] Done."
