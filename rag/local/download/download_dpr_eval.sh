#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../config" && pwd)/env.sh"

OUT_DIR_ARG=()
if [[ -n "${DPR_DATA_DIR:-}" ]]; then
  OUT_DIR_ARG=(--out_dir "${DPR_DATA_DIR}")
fi

HAS_SOURCE=0
for arg in "$@"; do
  if [[ "${arg}" == "--name" || "${arg}" == "--url" || "${arg}" == "--list" ]]; then
    HAS_SOURCE=1
    break
  fi
done

DEFAULT_SOURCE_ARG=()
if [[ "${HAS_SOURCE}" -eq 0 ]]; then
  DEFAULT_SOURCE_ARG=(--name "${DPR_DATASET_NAME}")
fi

# Try original DPR download first
if [[ -x "${VENV_PY}" ]]; then
  PYTHON_CMD="${VENV_PY}"
else
  PYTHON_CMD="python"
fi

# Attempt download
if ! "${PYTHON_CMD}" "${LOCAL_DIR}/download/download_dpr_eval.py" ${OUT_DIR_ARG[@]+"${OUT_DIR_ARG[@]}"} ${DEFAULT_SOURCE_ARG[@]+"${DEFAULT_SOURCE_ARG[@]}"} "$@"; then
  echo ""
  echo "⚠️  Original DPR download failed (likely HTTP 403 error)"
  echo "   Attempting fallback download from Hugging Face..."
  echo ""

  # Extract dataset name from arguments
  DATASET_NAME=""
  for arg in "$@"; do
    if [[ "${arg}" == "--name" ]]; then
      shift
      DATASET_NAME="$1"
      break
    fi
  done

  # Map DPR dataset names to HF names
  HF_DATASET=""
  case "${DATASET_NAME}" in
    biencoder-nq-dev)
      HF_DATASET="nq"
      ;;
    biencoder-trivia-dev)
      HF_DATASET="trivia"
      ;;
    biencoder-webq-dev)
      HF_DATASET="webq"
      ;;
    biencoder-curated-dev)
      echo "⚠️  CuratedTrec not available on Hugging Face"
      exit 1
      ;;
    *)
      echo "⚠️  Unknown dataset: ${DATASET_NAME}"
      exit 1
      ;;
  esac

  # Download from Hugging Face
  "${PYTHON_CMD}" "${LOCAL_DIR}/download/download_from_huggingface.py" \
    --dataset "${HF_DATASET}" \
    --output_dir "${DPR_DATA_DIR}"
fi
