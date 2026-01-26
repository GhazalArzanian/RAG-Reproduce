#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../config" && pwd)/env.sh"

DPR_DATA_DIR="${DPR_DATA_DIR:-${LOCAL_DIR}/data/dpr_data}"
DPR_DATASET_NAME="${DPR_DATASET_NAME:-biencoder-nq-dev}"
GOLD_DATA_MODE="${GOLD_DATA_MODE:-qa}"

EVAL_SET="${EVAL_SET:-${DPR_DATA_DIR}/${DPR_DATASET_NAME}.questions}"

# Default to answer files based on gold_data_mode
if [[ -z "${GOLD_DATA_PATH:-}" ]]; then
  if [[ "${GOLD_DATA_MODE}" == "qa" ]]; then
    GOLD_DATA_PATH="${DPR_DATA_DIR}/${DPR_DATASET_NAME}.answers_qa"
  else
    GOLD_DATA_PATH="${DPR_DATA_DIR}/${DPR_DATASET_NAME}.answers_ans"
  fi
fi

PREDICTIONS_PATH="${PREDICTIONS_PATH:-${DPR_DATA_DIR}/${DPR_DATASET_NAME}.e2e_preds.txt}"

if [[ ! -f "${EVAL_SET}" ]]; then
  echo "Missing evaluation questions file: ${EVAL_SET}" >&2
  echo "Run: ./extensions/local/data/prepare_dpr_eval.sh --name ${DPR_DATASET_NAME}" >&2
  exit 1
fi

if [[ ! -f "${GOLD_DATA_PATH}" ]]; then
  echo "Missing gold answers file: ${GOLD_DATA_PATH}" >&2
  echo "Run: ./extensions/local/data/create_answer_files.sh" >&2
  echo "  (or set DPR_DATASET_NAME=${DPR_DATASET_NAME} before running)" >&2
  exit 1
fi

mkdir -p "$(dirname "${PREDICTIONS_PATH}")"

MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-facebook/rag-sequence-nq}"
MODEL_TYPE="${MODEL_TYPE:-rag_sequence}"
INDEX_NAME="${INDEX_NAME:-exact}"
N_DOCS="${N_DOCS:-5}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-8}"
NUM_BEAMS="${NUM_BEAMS:-4}"
MIN_LENGTH="${MIN_LENGTH:-1}"
MAX_LENGTH="${MAX_LENGTH:-50}"

EXTRA_ARGS=(--index_name "${INDEX_NAME}")
if [[ -n "${INDEX_PATH:-}" ]]; then
  EXTRA_ARGS+=(--index_path "${INDEX_PATH}")
fi
if [[ "${PRINT_PREDICTIONS:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--print_predictions)
fi
if [[ "${PRINT_DOCS:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--print_docs)
fi
if [[ "${RECALCULATE:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--recalculate)
fi

if [[ -x "${VENV_PY}" ]]; then
  "${VENV_PY}" "${ROOT_DIR}/eval_rag.py" \
    --model_name_or_path "${MODEL_NAME_OR_PATH}" \
    --model_type "${MODEL_TYPE}" \
    --evaluation_set "${EVAL_SET}" \
    --gold_data_path "${GOLD_DATA_PATH}" \
    --predictions_path "${PREDICTIONS_PATH}" \
    --eval_mode e2e \
    --gold_data_mode "${GOLD_DATA_MODE}" \
    --n_docs "${N_DOCS}" \
    --eval_batch_size "${EVAL_BATCH_SIZE}" \
    --num_beams "${NUM_BEAMS}" \
    --min_length "${MIN_LENGTH}" \
    --max_length "${MAX_LENGTH}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    "$@"
else
  python "${ROOT_DIR}/eval_rag.py" \
    --model_name_or_path "${MODEL_NAME_OR_PATH}" \
    --model_type "${MODEL_TYPE}" \
    --evaluation_set "${EVAL_SET}" \
    --gold_data_path "${GOLD_DATA_PATH}" \
    --predictions_path "${PREDICTIONS_PATH}" \
    --eval_mode e2e \
    --gold_data_mode "${GOLD_DATA_MODE}" \
    --n_docs "${N_DOCS}" \
    --eval_batch_size "${EVAL_BATCH_SIZE}" \
    --num_beams "${NUM_BEAMS}" \
    --min_length "${MIN_LENGTH}" \
    --max_length "${MAX_LENGTH}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    "$@"
fi
