#!/usr/bin/env bash
set -euo pipefail

LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT_DIR="$(cd "${LOCAL_DIR}/.." && pwd)"
ROOT_DIR="$(cd "${EXT_DIR}/.." && pwd)"
VENV_PY="${LOCAL_DIR}/venv/bin/python"

cache_non_empty() {
  local dir="$1"
  [[ -d "${dir}" ]] && [[ -n "$(ls -A "${dir}" 2>/dev/null)" ]]
}

export KMP_DUPLICATE_LIB_OK="${KMP_DUPLICATE_LIB_OK:-TRUE}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HF_DATASETS_TRUST_REMOTE_CODE="${HF_DATASETS_TRUST_REMOTE_CODE:-1}"
DEFAULT_HF_HOME="${LOCAL_DIR}/hf_cache"
DEFAULT_DATASETS_CACHE="${LOCAL_DIR}/datasets_cache"
GLOBAL_HF_HOME="${HOME}/.cache/huggingface"
GLOBAL_DATASETS_CACHE="${GLOBAL_HF_HOME}/datasets"

if [[ -z "${HF_HOME:-}" ]]; then
  if cache_non_empty "${DEFAULT_HF_HOME}"; then
    HF_HOME="${DEFAULT_HF_HOME}"
  elif cache_non_empty "${GLOBAL_HF_HOME}"; then
    HF_HOME="${GLOBAL_HF_HOME}"
  else
    HF_HOME="${DEFAULT_HF_HOME}"
  fi
fi

if [[ -z "${HF_DATASETS_CACHE:-}" ]]; then
  if cache_non_empty "${DEFAULT_DATASETS_CACHE}"; then
    HF_DATASETS_CACHE="${DEFAULT_DATASETS_CACHE}"
  elif cache_non_empty "${GLOBAL_DATASETS_CACHE}"; then
    HF_DATASETS_CACHE="${GLOBAL_DATASETS_CACHE}"
  else
    HF_DATASETS_CACHE="${DEFAULT_DATASETS_CACHE}"
  fi
fi

export HF_HOME
export HF_DATASETS_CACHE
export DPR_DATA_DIR="${DPR_DATA_DIR:-${LOCAL_DIR}/data/dpr_data}"
export DPR_DATASET_NAME="${DPR_DATASET_NAME:-biencoder-nq-dev}"
