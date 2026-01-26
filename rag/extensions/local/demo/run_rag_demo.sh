#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../config" && pwd)/env.sh"

if [[ -x "${VENV_PY}" ]]; then
  "${VENV_PY}" "${LOCAL_DIR}/demo/run_rag_demo.py"
else
  python "${LOCAL_DIR}/demo/run_rag_demo.py"
fi
