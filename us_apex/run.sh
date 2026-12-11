#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -x "$DIR/../.venv/bin/python" ]; then
  PY="$DIR/../.venv/bin/python"
else
  PY="/Users/lee/code/qlib/.venv/bin/python"
fi
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 "$PY" "$DIR/us_apex_recommend.py" "$@"
