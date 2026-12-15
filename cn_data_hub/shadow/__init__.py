"""Shadow-mode sandbox, rewind, replay, and diff verification harness for cn_data_hub."""
from __future__ import annotations

from .diff import (
    DEFAULT_CSI300_CORP_ACTIONS,
    DEFAULT_STAR_CORP_ACTIONS,
    diff_csi300_store,
    diff_full_store,
    render_report,
    verify_corp_action_replay,
)
from .sandbox import (
    DEFAULT_SHADOW_ROOT,
    build_sandbox,
    rewind_csi300_store,
    rewind_full_store,
)

__all__ = [
    "DEFAULT_CSI300_CORP_ACTIONS",
    "DEFAULT_SHADOW_ROOT",
    "DEFAULT_STAR_CORP_ACTIONS",
    "build_sandbox",
    "diff_csi300_store",
    "diff_full_store",
    "render_report",
    "rewind_csi300_store",
    "rewind_full_store",
    "verify_corp_action_replay",
]
