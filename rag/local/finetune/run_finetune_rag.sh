#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../config" && pwd)/env.sh"

: "${DATA_DIR:?Set DATA_DIR to the folder with train/val/test files.}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a writable directory for checkpoints.}"

MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-facebook/rag-sequence-base}"
MODEL_TYPE="${MODEL_TYPE:-rag_sequence}"
GPU_COUNT="${GPU_COUNT:-0}"
USE_FP16="${USE_FP16:-0}"

FP16_FLAG=()
if [[ "${USE_FP16}" == "1" ]]; then
  FP16_FLAG=(--fp16)
fi

if [[ -x "${VENV_PY}" ]]; then
  "${VENV_PY}" "${ROOT_DIR}/finetune_rag.py" \
    --data_dir "${DATA_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --model_name_or_path "${MODEL_NAME_OR_PATH}" \
    --model_type "${MODEL_TYPE}" \
    --gpus "${GPU_COUNT}" \
    --do_train \
    --do_predict \
    "${FP16_FLAG[@]}" \
    "$@"
else
  python "${ROOT_DIR}/finetune_rag.py" \
    --data_dir "${DATA_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --model_name_or_path "${MODEL_NAME_OR_PATH}" \
    --model_type "${MODEL_TYPE}" \
    --gpus "${GPU_COUNT}" \
    --do_train \
    --do_predict \
    "${FP16_FLAG[@]}" \
    "$@"
fi
