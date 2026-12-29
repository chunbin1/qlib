"""Shared constants, exception types, and atomic I/O helpers for US Apex daily refresh."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

US_APEX_DIR = Path(__file__).resolve().parent
QLIB_REPO_ROOT = US_APEX_DIR.parent
CACHE_DIR = Path(os.environ.get("CBQ_US_APEX_CACHE_DIR", "~/.qlib/us_apex_cache")).expanduser()
MODELS_DIR = Path(os.environ.get("CBQ_US_APEX_MODELS_DIR", "~/.qlib/us_apex_models")).expanduser()
CBQ_ROOT = Path(os.environ.get("CBQ_ROOT", str(Path.home() / "code" / "cb-quant"))).expanduser()
CBQ_PYTHON = CBQ_ROOT / ".venv" / "bin" / "python"
RETRAIN_MAX_DAYS = 180
LOCK_FILE = CACHE_DIR / ".daily_refresh.lock"
LOCK_WAIT_TIMEOUT_SEC = max(30, int(os.environ.get("CBQ_US_APEX_LOCK_WAIT_SEC", "1200")))
PEER_TRANSIENT_FAILURE_COOLDOWN_SEC = max(0, int(os.environ.get("CBQ_US_APEX_PEER_FAIL_COOLDOWN_SEC", "45")))
ET = ZoneInfo("America/New_York")

CORE_MACRO_ETFS: tuple[str, ...] = ("SPY", "QQQ", "SPMO", "BIL", "TLT", "GLD", "IWM")
LEVERAGED_ETFS: tuple[str, ...] = ("UGL", "QLD", "SSO", "TQQQ", "UPRO", "TNA")
MACRO_ETFS: tuple[str, ...] = (*CORE_MACRO_ETFS, *LEVERAGED_ETFS)

CBOE_IV_URLS: dict[str, str] = {
    "VIX": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
    "VIX3M": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv",
    "VIX9D": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX9D_History.csv",
    "VVIX": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VVIX_History.csv",
    "SKEW": "https://cdn.cboe.com/api/global/us_indices/daily_prices/SKEW_History.csv",
}
OPT_IV_MODEL_FILES: tuple[str, ...] = (
    "opt_iv_lgb.txt",
    "opt_iv_cat.cbm",
    "opt_iv_master_gate_5s.pt",
    "opt_iv_meta.json",
)
OPT_IV_PRED_COLS: tuple[str, ...] = (
    "date",
    "symbol",
    "pred_opt_iv_lgb",
    "pred_opt_iv_cat",
    "pred_opt_iv_mg5",
)
OPT_IV_STOCK_COLS: tuple[str, ...] = (
    "opt_beta_dvix_60",
    "opt_beta_vrp_60",
    "opt_beta_term_60",
    "opt_beta_skew_60",
    "opt_beta_dvix_x_vrp",
    "opt_beta_dvix_x_term",
)
OPT_IV_MKT_COLS: tuple[str, ...] = (
    "opt_vix",
    "opt_vix3m",
    "opt_vix_term_ratio",
    "opt_vix_short_slope",
    "opt_vvix",
    "opt_skew",
    "opt_vrp",
    "opt_vrp_z60",
    "opt_vix_z60",
)
OPT_IV_EXCLUDED_ETFS: frozenset[str] = frozenset(MACRO_ETFS)
OPT_IV_STATUS_FILENAME = "opt_iv_refresh_status.json"
OPT_IV_MIN_LATEST_COVERAGE = 0.80

DAILY_SYNC_CLIENT_ID_DEFAULT = 28
DAILY_SYNC_PAUSE_SEC_DEFAULT = max(0.0, float(os.environ.get("IB_QLIB_US_REFRESH_PAUSE_SEC", "0.03")))
MAX_STALE_ACTIVE_SYMS_DEFAULT = max(0, int(os.environ.get("CBQ_US_APEX_MAX_STALE_SYMS", "10")))
MAX_STALE_ACTIVE_RATIO_DEFAULT = max(0.0, float(os.environ.get("CBQ_US_APEX_MAX_STALE_RATIO", "0.02")))
MAX_SIGNAL_COVERAGE_DROP_RATIO = max(0.0, float(os.environ.get("CBQ_US_APEX_MAX_COVERAGE_DROP_RATIO", "0.03")))
IB_CONNECTIVITY_AND_COLLISION_CODES: frozenset[int] = frozenset({326, 502, 504, 1100, 1101, 1300})


class StaleSignalError(RuntimeError):
    """盘后刷新完成后最新信号日仍滞后于目标已收盘交易日，或因 IB 326/断连导致大面积个股未更新。"""

    def __init__(self, message: str, *, transient_ib: bool = False) -> None:
        super().__init__(message)
        self.transient_ib = transient_ib


def _atomic_to_parquet(df: pd.DataFrame, path: Path, *, index: bool = False) -> None:
    import threading

    target = path.resolve() if path.is_symlink() else path
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        df.to_parquet(tmp, index=index)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_bytes(data: bytes, path: Path) -> None:
    target = path.resolve() if path.is_symlink() else path
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _has_opt_iv_models(models_dir: Path | None = None) -> bool:
    mdir = Path(models_dir or MODELS_DIR).expanduser()
    return all((mdir / fn).is_file() for fn in OPT_IV_MODEL_FILES)


def _write_opt_iv_status(cache_dir: Path, payload: dict[str, Any]) -> None:
    rec = {
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **payload,
    }
    _atomic_write_bytes(
        (json.dumps(rec, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        cache_dir / OPT_IV_STATUS_FILENAME,
    )


def _merge_predictions(
    old_df: pd.DataFrame,
    new_df: pd.DataFrame,
    *,
    keep_cols: list[str],
    preserve_nonnull_cols: tuple[str, ...] = (),
    allow_overwrite: bool = False,
) -> pd.DataFrame:
    """Append-Only prediction merge (default keep='first' preserves frozen historical live scores)."""
    old = old_df.copy()
    new = new_df.copy()
    old["date"] = pd.to_datetime(old["date"])
    new["date"] = pd.to_datetime(new["date"])
    if new.empty:
        merged = old.sort_values(["date", "symbol"]).drop_duplicates(subset=["date", "symbol"], keep="first")
    elif allow_overwrite:
        if preserve_nonnull_cols:
            old_idx = old.drop_duplicates(subset=["date", "symbol"], keep="last").set_index(["date", "symbol"])
            new_idx = new.set_index(["date", "symbol"])
            for col in preserve_nonnull_cols:
                if col in new_idx.columns and col in old_idx.columns:
                    missing = new_idx[col].isna()
                    if missing.any():
                        new_idx.loc[missing, col] = old_idx[col].reindex(new_idx.index[missing])
            new = new_idx.reset_index()
        min_new_date = new["date"].min()
        head = old[old["date"] < min_new_date]
        merged = pd.concat([head, new], ignore_index=True)
        merged = merged.sort_values(["date", "symbol"]).drop_duplicates(subset=["date", "symbol"], keep="last")
    else:
        # Append-Only: existing (date, symbol) rows are immutable; only truly new dates/rows append
        merged = pd.concat([old, new], ignore_index=True)
        merged = merged.drop_duplicates(subset=["date", "symbol"], keep="first").sort_values(["date", "symbol"])
    for c in keep_cols:
        if c not in merged.columns:
            merged[c] = float("nan")
    return merged[keep_cols].reset_index(drop=True)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["OMP_NUM_THREADS"] = "1"
    qlib_root = str(QLIB_REPO_ROOT)
    pp_parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    if qlib_root not in pp_parts:
        env["PYTHONPATH"] = os.pathsep.join([qlib_root, *pp_parts]) if pp_parts else qlib_root
    return env


def _run_py(
    py: Path,
    script: Path,
    args: Sequence[str] = (),
    *,
    cwd: Path | None = None,
    timeout: float | None = 1800.0,
) -> None:
    cmd = [str(py), str(script), *args]
    print(f"[Refresh] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=_env(), check=True, timeout=timeout)
