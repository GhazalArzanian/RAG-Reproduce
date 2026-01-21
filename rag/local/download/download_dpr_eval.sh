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

if [[ -x "${VENV_PY}" ]]; then
  "${VENV_PY}" "${LOCAL_DIR}/download/download_dpr_eval.py" "${OUT_DIR_ARG[@]}" "${DEFAULT_SOURCE_ARG[@]}" "$@"
else
  python "${LOCAL_DIR}/download/download_dpr_eval.py" "${OUT_DIR_ARG[@]}" "${DEFAULT_SOURCE_ARG[@]}" "$@"
fi
