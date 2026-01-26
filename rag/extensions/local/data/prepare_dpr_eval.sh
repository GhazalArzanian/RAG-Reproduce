#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../config" && pwd)/env.sh"

DPR_DATA_DIR="${DPR_DATA_DIR:-${LOCAL_DIR}/data/dpr_data}"
DPR_DATASET_NAME="${DPR_DATASET_NAME:-biencoder-nq-dev}"

DATASET_NAME="${DPR_DATASET_NAME}"
URL=""
OUT_DIR="${DPR_DATA_DIR}"
LIST_ONLY=0
PASS_THROUGH=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name)
      DATASET_NAME="$2"
      PASS_THROUGH+=("$1" "$2")
      shift 2
      ;;
    --url)
      URL="$2"
      PASS_THROUGH+=("$1" "$2")
      shift 2
      ;;
    --out_dir)
      OUT_DIR="$2"
      PASS_THROUGH+=("$1" "$2")
      shift 2
      ;;
    --list)
      LIST_ONLY=1
      PASS_THROUGH+=("$1")
      shift
      ;;
    *)
      PASS_THROUGH+=("$1")
      shift
      ;;
  esac
done

if [[ "${LIST_ONLY}" -eq 1 ]]; then
  "${LOCAL_DIR}/download/download_dpr_eval.sh" "${PASS_THROUGH[@]}"
  exit 0
fi

mkdir -p "${OUT_DIR}"

"${LOCAL_DIR}/download/download_dpr_eval.sh" "${PASS_THROUGH[@]}"

if [[ -n "${URL}" ]]; then
  filename="$(basename "${URL}")"
  src_file="${filename%.gz}"
  dataset_base="${src_file%.json}"
else
  dataset_base="${DATASET_NAME}"
  src_file="${DATASET_NAME}.json"
fi

SRC_PATH="${OUT_DIR}/${src_file}"
if [[ ! -f "${SRC_PATH}" ]]; then
  echo "Missing source file: ${SRC_PATH}" >&2
  exit 1
fi

EVAL_SET="${OUT_DIR}/${dataset_base}.questions"
GOLD_DATA_PATH="${OUT_DIR}/${dataset_base}.pages"

if [[ -x "${VENV_PY}" ]]; then
  "${VENV_PY}" "${ROOT_DIR}/parse_dpr_relevance_data.py" \
    --src_path "${SRC_PATH}" \
    --evaluation_set "${EVAL_SET}" \
    --gold_data_path "${GOLD_DATA_PATH}"
else
  python "${ROOT_DIR}/parse_dpr_relevance_data.py" \
    --src_path "${SRC_PATH}" \
    --evaluation_set "${EVAL_SET}" \
    --gold_data_path "${GOLD_DATA_PATH}"
fi

echo "Created: ${EVAL_SET}"
echo "Created: ${GOLD_DATA_PATH}"
