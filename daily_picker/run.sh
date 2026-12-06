#!/usr/bin/env bash
set -euo pipefail

PICKER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$PICKER_DIR/.." && pwd)"

if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PYTHON="$REPO_ROOT/.venv/bin/python"
elif [[ -x "$HOME/code/qlib/.venv/bin/python" ]]; then
  PYTHON="$HOME/code/qlib/.venv/bin/python"
else
  echo "Error: 未找到 Qlib .venv Python 环境" >&2
  exit 1
fi

export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1

exec "$PYTHON" "$PICKER_DIR/csi300_recommend.py" "$@"
