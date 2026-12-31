#!/usr/bin/env bash
set -euo pipefail

# Single-GPU launcher for strata-nemochonk on 1x Tesla P100 (16 GB, sm_60).
# Usage:
#   MODEL_DIR=/path/to/nemochonk-nano-ud-q4kxl \
#   BIN_DIR=/path/to/build \
#   ENV_FILE=./configs/single-gpu.env \
#   ./scripts/launch-single-gpu.sh

: "${MODEL_DIR:?MODEL_DIR required (folder containing UD-Q4_K_XL GGUFs, mtp-Q8_0, mmproj-BF16)}"
: "${BIN_DIR:=./build}"
: "${ENV_FILE:=./configs/single-gpu.env}"
: "${GPU_ID:=0}"
: "${HOST:=127.0.0.1}"
: "${PORT:=8080}"
: "${CPU_THREADS:=$(nproc)}"
: "${VISION_THREADS:=${CPU_THREADS}}"
: "${EPROF_PATH:=./nemochonk-live.eprof}"
: "${MTP_GGUF:=${MODEL_DIR}/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf}"
: "${MMPROJ_GGUF:=${MODEL_DIR}/mmproj-BF16.gguf}"
: "${VISION_EXE:=}"
if [ -z "${VISION_EXE}" ]; then
  if [ -x "${BIN_DIR}/strata-vision-pixtral" ]; then
    VISION_EXE="${BIN_DIR}/strata-vision-pixtral"
  elif [ -x "./build-vision/strata-vision-pixtral" ]; then
    VISION_EXE="./build-vision/strata-vision-pixtral"
  fi
fi
: "${DRAFT_VOCAB:=}"
: "${SERVED_NAME:=nemochonk-nano-95b-ud-q4-k-xl}"

if [ -f "${ENV_FILE}" ]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

ARGS=(
  --model "${MODEL_DIR}"
  --gpus 1
  --gpu-ids "${GPU_ID}"
  --ctx 262144
  --elastic 1
  --kv-init 2048
  --promote 0
  --chunk 512
  --vram-reserve-gb 0.30
  --cpu-threads "${CPU_THREADS}"
  --expert-profile "${EPROF_PATH}"
  --lookup "${LOOKUP_MIN_MATCH:-3}"
  --mtp 1
  --mtp-dir "${MTP_GGUF}"
  --mtp-depth 1
  --port "${PORT}"
  --host "${HOST}"
  --served-model-name "${SERVED_NAME}"
  --conversation-cache-mib 4096
  --conversation-cache-slots 6
  --conversation-cache-min-tokens 1024
)

if [ -n "${DRAFT_VOCAB}" ] && [ -f "${DRAFT_VOCAB}" ]; then
  ARGS+=(--draft-vocab "${DRAFT_VOCAB}")
fi

if [ -x "${VISION_EXE}" ] && [ -f "${MMPROJ_GGUF}" ]; then
  ARGS+=(--vision-exe "${VISION_EXE}" --vision-mmproj "${MMPROJ_GGUF}" --vision-threads "${VISION_THREADS}")
fi

exec "${BIN_DIR}/strata-nemochonk" "${ARGS[@]}"
