#!/usr/bin/env bash
set -euo pipefail

# Run RAG evaluation with dataset subset for local testing
# This uses only 10 of 161 Arrow files (~1.3M passages instead of 21M)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
EXT_DIR="${ROOT_DIR}/extensions"

source "${EXT_DIR}/local/config/env.sh"
cd "${ROOT_DIR}"

# Force use of local datasets cache
export HF_DATASETS_CACHE="${LOCAL_DIR}/datasets_cache"
echo "Using datasets cache: $HF_DATASETS_CACHE"

DPR_DATA_DIR="${DPR_DATA_DIR:-${LOCAL_DIR}/data/dpr_data}"
DPR_DATASET_NAME="${DPR_DATASET_NAME:-test_subset/test-100}"

EVAL_MODE="${EVAL_MODE:-retrieval}"  # retrieval or e2e

if [[ "${EVAL_MODE}" == "retrieval" ]]; then
  EVAL_SET="${EVAL_SET:-${DPR_DATA_DIR}/test_subset/test-100.questions}"
  GOLD_DATA_PATH="${GOLD_DATA_PATH:-${DPR_DATA_DIR}/test_subset/test-100.pages}"
  PREDICTIONS_PATH="${PREDICTIONS_PATH:-${DPR_DATA_DIR}/test_subset/test-100.subset_retrieval_preds.tsv}"
  GOLD_DATA_MODE="ans"
  K="${K:-1}"
else
  EVAL_SET="${EVAL_SET:-${DPR_DATA_DIR}/test_subset/test-100.questions}"
  GOLD_DATA_PATH="${GOLD_DATA_PATH:-${DPR_DATA_DIR}/test_subset/test-100.answers_qa}"
  PREDICTIONS_PATH="${PREDICTIONS_PATH:-${DPR_DATA_DIR}/test_subset/test-100.subset_e2e_preds.txt}"
  GOLD_DATA_MODE="qa"
fi

if [[ ! -f "${EVAL_SET}" || ! -f "${GOLD_DATA_PATH}" ]]; then
  echo "Missing evaluation files." >&2
  echo "EVAL_SET: ${EVAL_SET}" >&2
  echo "GOLD_DATA_PATH: ${GOLD_DATA_PATH}" >&2
  exit 1
fi

mkdir -p "$(dirname "${PREDICTIONS_PATH}")"

MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-facebook/rag-sequence-nq}"
MODEL_TYPE="${MODEL_TYPE:-rag_sequence}"
N_DOCS="${N_DOCS:-5}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-8}"

# E2E specific parameters
NUM_BEAMS="${NUM_BEAMS:-4}"
MIN_LENGTH="${MIN_LENGTH:-1}"
MAX_LENGTH="${MAX_LENGTH:-50}"

EXTRA_ARGS=()
if [[ "${PRINT_DOCS:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--print_docs)
fi
if [[ "${PRINT_PREDICTIONS:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--print_predictions)
fi
if [[ "${RECALCULATE:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--recalculate)
fi

echo ""
echo "=========================================="
echo "RAG SUBSET EVALUATION"
echo "=========================================="
echo "Mode: ${EVAL_MODE}"
echo "Model: ${MODEL_NAME_OR_PATH}"
echo "Evaluation set: ${EVAL_SET}"
echo "Gold data: ${GOLD_DATA_PATH}"
echo "Predictions: ${PREDICTIONS_PATH}"
echo "Dataset: SUBSET (10/161 files, ~1.3M passages)"
echo "=========================================="
echo ""

if [[ "${EVAL_MODE}" == "retrieval" ]]; then
  if [[ -x "${VENV_PY}" ]]; then
    "${VENV_PY}" "${EXT_DIR}/tools/eval_rag_subset.py" \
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
    python "${EXT_DIR}/tools/eval_rag_subset.py" \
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
else
  if [[ -x "${VENV_PY}" ]]; then
    "${VENV_PY}" "${EXT_DIR}/tools/eval_rag_subset.py" \
      --model_name_or_path "${MODEL_NAME_OR_PATH}" \
      --model_type "${MODEL_TYPE}" \
      --evaluation_set "${EVAL_SET}" \
      --gold_data_path "${GOLD_DATA_PATH}" \
      --gold_data_mode "${GOLD_DATA_MODE}" \
      --predictions_path "${PREDICTIONS_PATH}" \
      --eval_mode e2e \
      --n_docs "${N_DOCS}" \
      --eval_batch_size "${EVAL_BATCH_SIZE}" \
      --num_beams "${NUM_BEAMS}" \
      --min_length "${MIN_LENGTH}" \
      --max_length "${MAX_LENGTH}" \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
      "$@"
  else
    python "${EXT_DIR}/tools/eval_rag_subset.py" \
      --model_name_or_path "${MODEL_NAME_OR_PATH}" \
      --model_type "${MODEL_TYPE}" \
      --evaluation_set "${EVAL_SET}" \
      --gold_data_path "${GOLD_DATA_PATH}" \
      --gold_data_mode "${GOLD_DATA_MODE}" \
      --predictions_path "${PREDICTIONS_PATH}" \
      --eval_mode e2e \
      --n_docs "${N_DOCS}" \
      --eval_batch_size "${EVAL_BATCH_SIZE}" \
      --num_beams "${NUM_BEAMS}" \
      --min_length "${MIN_LENGTH}" \
      --max_length "${MAX_LENGTH}" \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
      "$@"
  fi
fi
