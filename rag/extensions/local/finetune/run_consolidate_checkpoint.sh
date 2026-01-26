#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../config" && pwd)/env.sh"

: "${MODEL_TYPE:?Set MODEL_TYPE to rag_sequence or rag_token.}"
: "${DEST:?Set DEST to output checkpoint directory.}"
: "${GENERATOR_NAME_OR_PATH:?Set GENERATOR_NAME_OR_PATH.}"
: "${QUESTION_ENCODER_NAME_OR_PATH:?Set QUESTION_ENCODER_NAME_OR_PATH.}"

EXTRA_ARGS=()
if [[ -n "${CONFIG_NAME_OR_PATH:-}" ]]; then
  EXTRA_ARGS+=(--config_name_or_path "${CONFIG_NAME_OR_PATH}")
fi
if [[ -n "${GENERATOR_TOKENIZER_NAME_OR_PATH:-}" ]]; then
  EXTRA_ARGS+=(--generator_tokenizer_name_or_path "${GENERATOR_TOKENIZER_NAME_OR_PATH}")
fi
if [[ -n "${QUESTION_ENCODER_TOKENIZER_NAME_OR_PATH:-}" ]]; then
  EXTRA_ARGS+=(--question_encoder_tokenizer_name_or_path "${QUESTION_ENCODER_TOKENIZER_NAME_OR_PATH}")
fi

if [[ -x "${VENV_PY}" ]]; then
  "${VENV_PY}" "${ROOT_DIR}/consolidate_rag_checkpoint.py" \
    --model_type "${MODEL_TYPE}" \
    --dest "${DEST}" \
    --generator_name_or_path "${GENERATOR_NAME_OR_PATH}" \
    --question_encoder_name_or_path "${QUESTION_ENCODER_NAME_OR_PATH}" \
    "${EXTRA_ARGS[@]}" \
    "$@"
else
  python "${ROOT_DIR}/consolidate_rag_checkpoint.py" \
    --model_type "${MODEL_TYPE}" \
    --dest "${DEST}" \
    --generator_name_or_path "${GENERATOR_NAME_OR_PATH}" \
    --question_encoder_name_or_path "${QUESTION_ENCODER_NAME_OR_PATH}" \
    "${EXTRA_ARGS[@]}" \
    "$@"
fi
