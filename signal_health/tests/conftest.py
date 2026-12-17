"""确保直接运行 `pytest signal_health/tests/test_signal_health.py` 时仓库根路径在 sys.path 中。"""

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
