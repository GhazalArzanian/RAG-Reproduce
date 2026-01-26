#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../config" && pwd)/env.sh"

DPR_DATA_DIR="${DPR_DATA_DIR:-${LOCAL_DIR}/data/dpr_data}"
DPR_DATASET_NAME="${DPR_DATASET_NAME:-biencoder-nq-dev}"

DATASET_NAME="${DPR_DATASET_NAME}"
NAME_SET=0
SRC_PATH=""
OUT_DIR="${DPR_DATA_DIR}"
OUTPUT_QA=""
OUTPUT_ANS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name)
      DATASET_NAME="$2"
      NAME_SET=1
      shift 2
      ;;
    --src_path)
      SRC_PATH="$2"
      shift 2
      ;;
    --out_dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --output_qa)
      OUTPUT_QA="$2"
      shift 2
      ;;
    --output_ans)
      OUTPUT_ANS="$2"
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done

if [[ -n "${SRC_PATH}" && "${NAME_SET}" -eq 0 ]]; then
  base="$(basename "${SRC_PATH}")"
  base="${base%.gz}"
  DATASET_NAME="${base%.json}"
fi

if [[ -z "${SRC_PATH}" ]]; then
  SRC_PATH="${OUT_DIR}/${DATASET_NAME}.json"
fi

if [[ "${SRC_PATH}" == *.gz ]]; then
  echo "Expected an uncompressed .json file, got: ${SRC_PATH}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

if [[ -z "${OUTPUT_QA}" && -z "${OUTPUT_ANS}" ]]; then
  OUTPUT_QA="${OUT_DIR}/${DATASET_NAME}.answers_qa"
  OUTPUT_ANS="${OUT_DIR}/${DATASET_NAME}.answers_ans"
fi

if [[ ! -f "${SRC_PATH}" ]]; then
  echo "Missing source file: ${SRC_PATH}" >&2
  echo "Run: ./local/data/prepare_dpr_eval.sh --name ${DATASET_NAME}" >&2
  exit 1
fi

PARSE_ARGS=(--src_path "${SRC_PATH}")
if [[ -n "${OUTPUT_QA}" ]]; then
  PARSE_ARGS+=(--output_qa "${OUTPUT_QA}")
fi
if [[ -n "${OUTPUT_ANS}" ]]; then
  PARSE_ARGS+=(--output_ans "${OUTPUT_ANS}")
fi

if [[ -x "${VENV_PY}" ]]; then
  "${VENV_PY}" "${ROOT_DIR}/parse_dpr_answers.py" "${PARSE_ARGS[@]}"
else
  python "${ROOT_DIR}/parse_dpr_answers.py" "${PARSE_ARGS[@]}"
fi
