#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../config" && pwd)/env.sh"

if [[ -x "${VENV_PY}" ]]; then
  "${VENV_PY}" "${LOCAL_DIR}/download/download_wiki_dpr.py" "$@"
else
  python "${LOCAL_DIR}/download/download_wiki_dpr.py" "$@"
fi
