#!/usr/bin/env bash
set -euo pipefail

LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT_DIR="$(cd "${LOCAL_DIR}/.." && pwd)"
VENV_DIR="${LOCAL_DIR}/venv"

if [[ -d "${VENV_DIR}" ]]; then
  echo "Using existing venv at ${VENV_DIR}"
else
  python3 -m venv "${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip setuptools wheel

if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
  python -m pip install torch torchvision torchaudio --index-url "${TORCH_INDEX_URL}"
else
  python -m pip install torch torchvision torchaudio
fi

python -m pip install -r "${ROOT_DIR}/requirements.txt" -c "${LOCAL_DIR}/constraints.txt"

mkdir -p "${LOCAL_DIR}/hf_cache" "${LOCAL_DIR}/datasets_cache"

cat <<EOF
Setup complete.
Activate with: source "${VENV_DIR}/bin/activate"
Caches:
  HF_HOME=${LOCAL_DIR}/hf_cache
  HF_DATASETS_CACHE=${LOCAL_DIR}/datasets_cache
EOF
