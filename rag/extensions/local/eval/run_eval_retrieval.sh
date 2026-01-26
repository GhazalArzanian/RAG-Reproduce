#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../config" && pwd)/env.sh"

# Force use of local datasets cache
export HF_DATASETS_CACHE="${LOCAL_DIR}/datasets_cache"
echo "Using datasets cache: $HF_DATASETS_CACHE"

DPR_DATA_DIR="${DPR_DATA_DIR:-${LOCAL_DIR}/data/dpr_data}"
DPR_DATASET_NAME="${DPR_DATASET_NAME:-biencoder-nq-dev}"

EVAL_SET="${EVAL_SET:-${DPR_DATA_DIR}/${DPR_DATASET_NAME}.questions}"
GOLD_DATA_PATH="${GOLD_DATA_PATH:-${DPR_DATA_DIR}/${DPR_DATASET_NAME}.pages}"
PREDICTIONS_PATH="${PREDICTIONS_PATH:-${DPR_DATA_DIR}/${DPR_DATASET_NAME}.retrieval_preds.tsv}"

if [[ ! -f "${EVAL_SET}" || ! -f "${GOLD_DATA_PATH}" ]]; then
  echo "Missing evaluation files under ${DPR_DATA_DIR}." >&2
  echo "Run: ./extensions/local/data/prepare_dpr_eval.sh --name ${DPR_DATASET_NAME}" >&2
  exit 1
fi

mkdir -p "$(dirname "${PREDICTIONS_PATH}")"

MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-facebook/rag-sequence-nq}"
MODEL_TYPE="${MODEL_TYPE:-rag_sequence}"
INDEX_NAME="${INDEX_NAME:-exact}"
USE_DUMMY_DATASET="${USE_DUMMY_DATASET:-0}"
N_DOCS="${N_DOCS:-5}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-8}"
K="${K:-1}"

EXTRA_ARGS=(--index_name "${INDEX_NAME}")
if [[ -n "${INDEX_PATH:-}" ]]; then
  EXTRA_ARGS+=(--index_path "${INDEX_PATH}")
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
    --eval_mode retrieval \
    --n_docs "${N_DOCS}" \
    --eval_batch_size "${EVAL_BATCH_SIZE}" \
    --k "${K}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    "$@"
else
  python "${ROOT_DIR}/eval_rag.py" \
    --model_name_or_path "${MODEL_NAME_OR_PATH}" \
    --model_type "${MODEL_TYPE}" \
    --evaluation_set "${EVAL_SET}" \
    --gold_data_path "${GOLD_DATA_PATH}" \
    --predictions_path "${PREDICTIONS_PATH}" \
    --eval_mode retrieval \
    --n_docs "${N_DOCS}" \
    --eval_batch_size "${EVAL_BATCH_SIZE}" \
    --k "${K}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    "$@"
fi
