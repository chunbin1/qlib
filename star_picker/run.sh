#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${QLIB_PYTHON:-/Users/lee/code/qlib/.venv/bin/python}"
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1
exec "$PY" "$ROOT/star_picker/star_recommend.py" "$@"
