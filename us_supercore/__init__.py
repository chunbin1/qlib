"""US SuperCore 100 (`us_supercore`) isolated data installation & daily incremental inference package."""

from __future__ import annotations

from typing import Any

__all__ = [
    "FUNDAMENTAL_SIGNAL_COLS",
    "INTRADAY_SIGNAL_COLS",
    "MACRO_GATE_COLS",
    "OVERNIGHT_SIGNAL_COLS",
    "SuperCoreRefreshError",
    "install_supercore_from_stage4",
    "run_fundamental_refresh",
    "run_overnight_refresh",
    "run_post_close_refresh",
    "verify_pt_checkpoint_finite",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from us_supercore import daily_refresh

        return getattr(daily_refresh, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
