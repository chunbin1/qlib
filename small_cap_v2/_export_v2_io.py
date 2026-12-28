"""Constants, atomic I/O, and CLI parser helpers for `small_cap_v2.export_v2_live`."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCHEMA_VERSION = "small_cap_v2_live_v1"

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_CACHE_DIR = Path(
    os.environ.get("CBQ_QLIB_MICRO_CACHE_DIR", "").strip()
    or (Path.home() / ".qlib" / "qlib_data" / "cn_data_full" / "small_cap_cache")
).expanduser()
DEFAULT_V2_CACHE_DIR = Path(
    os.environ.get("CBQ_QLIB_MICRO_V2_CACHE_DIR", "").strip()
    or os.environ.get("CBQ_SMALL_CAP_V2_CACHE_DIR", "").strip()
    or (Path.home() / ".qlib" / "small_cap_v2_cache")
).expanduser()
DEFAULT_MODELS_DIR = Path(
    os.environ.get("CBQ_QLIB_MICRO_V2_MODELS_DIR", "").strip()
    or os.environ.get("CBQ_SMALL_CAP_V2_MODELS_DIR", "").strip()
    or (Path.home() / ".qlib" / "small_cap_v2_models")
).expanduser()
DEFAULT_PICKS_DIR = REPO_ROOT / "outputs" / "micro_picks"
MAIN_PICKS_DIR = Path("~/code/qlib/outputs/micro_picks").expanduser()
NAMES_FILENAME = "cn_stock_names.json"
ANCHOR_DATE = pd.Timestamp("2019-01-02")

TARGET_STRICT_TD_BETWEEN = 16
MIN_STRICT_TD_BETWEEN = 16
MIN_PURGE_CAL_DAYS = 22
DEFAULT_MIN_VALID_IC = 0.03
FEATURE_LOOKBACK_DAYS = 160  # >= 60 trading days for roc_60/vol_60/ma_bias_60/turn_60 with wide margin

SEEDS: tuple[int, ...] = (42, 2024)

LGB_MODELS: tuple[str, ...] = (
    "lgb_open_1d",
    "lgb_open_3d",
    "lgb_open_5d",
    "lgb_szneut_3d",
)
CAT_MODELS: tuple[str, ...] = (
    "cat_open_3d",
    "cat_szneut_3d",
)
CLEAN_BASE_MODELS: tuple[str, ...] = LGB_MODELS + CAT_MODELS
CLEAN_OPEN_COMPONENTS: tuple[str, ...] = ("lgb_open_1d", "lgb_open_3d", "lgb_open_5d", "cat_open_3d")
CLEAN_SZNEUT_COMPONENTS: tuple[str, ...] = ("lgb_szneut_3d", "cat_szneut_3d")

SIGNAL_PARQUET_COLS: tuple[str, ...] = (
    "date",
    "code",
    "lgb_open_1d",
    "lgb_open_3d",
    "lgb_open_5d",
    "lgb_szneut_3d",
    "cat_open_3d",
    "cat_szneut_3d",
    "gbdt_clean_open",
    "gbdt_clean_szneut",
    "source",
)

# Exact 42 legacy base features matching `small_cap_v2_meta.json["schema"]["legacy_base42_features"]`
LEGACY_BASE42_FEATURES: tuple[str, ...] = (
    "roc_1",
    "roc_2",
    "roc_3",
    "roc_5",
    "roc_10",
    "roc_20",
    "roc_40",
    "roc_60",
    "vol_5",
    "vol_10",
    "vol_20",
    "vol_60",
    "ma_bias_5",
    "ma_bias_10",
    "ma_bias_20",
    "ma_bias_60",
    "max_dd_20",
    "max_dd_60",
    "pos_in_hl_5",
    "pos_in_hl_20",
    "pos_in_hl_60",
    "skew_20",
    "pos_days_20",
    "intraday_ret_1d",
    "hl_range_1d",
    "upper_shadow_1d",
    "lower_shadow_1d",
    "log_mv",
    "log_price",
    "log_amt_20",
    "turn_1",
    "turn_5",
    "turn_20",
    "turn_60",
    "turn_ratio_5_20",
    "amt_ratio_5_20",
    "illiq_5",
    "illiq_20",
    "vol_ret_corr_20",
    "pit_roe_val",
    "pit_sp",
    "pit_bp",
)

_ST_NAME_RE = re.compile(r"(^\*?ST|^S\*?ST|退市|退$)", re.IGNORECASE)


def is_st_name(name: str | None) -> bool:
    if not name:
        return False
    return bool(_ST_NAME_RE.search(str(name).strip()))


def _feature_hash(cols: list[str] | tuple[str, ...]) -> str:
    return hashlib.sha256("|".join(cols).encode("utf-8")).hexdigest()[:16]


def _safe_round(val: Any, digits: int = 4) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _unique_tmp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}")


def _atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(path)
    try:
        tmp.write_text(text, encoding=encoding)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(_sanitize_for_json(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    _atomic_write_text(path, text)


def _atomic_write_parquet(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(path)
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(path)
    try:
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _mirror_files(files: list[Path], target_dir: Path) -> list[Path]:
    dest = Path(target_dir).expanduser()
    if not dest.parent.is_dir():
        return []
    copied: list[Path] = []
    for src in files:
        dst = dest / src.name
        try:
            if src.resolve() == dst.resolve():
                continue
        except OSError:
            pass
        dest.mkdir(parents=True, exist_ok=True)
        tmp = _unique_tmp_path(dst)
        try:
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        copied.append(dst)
    return copied


def _load_stock_names_local(names_path: Path) -> dict[str, str]:
    if names_path.is_file():
        try:
            data = json.loads(names_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k).upper(): str(v).strip() for k, v in data.items() if v}
        except Exception as exc:
            print(f"[export_v2_live][WARN] failed to read stock names cache {names_path}: {exc}", file=sys.stderr)
    return {}


def build_arg_parser() -> argparse.ArgumentParser:
    default_jobs = min(os.cpu_count() or 4, 8)
    parser = argparse.ArgumentParser(description="SmallCap V2 Live-Fold Trainer & Daily CPU Exporter (Qlib-Free)")
    parser.add_argument("--train-live-fold", action="store_true", help="Train single purged live fold (GPU required unless --allow-cpu)")
    parser.add_argument("--bootstrap-signals", action="store_true", help="Bootstrap v2_live_signals.parquet from pred_gbdt_oof.parquet")
    parser.add_argument("--infer", action="store_true", help="Run fast local CPU daily inference & export v2_picks")
    parser.add_argument("--update-data", action="store_true", help="Call cn_data_hub.pipelines.micro_panels before --infer")
    parser.add_argument("--skip-fetch", action="store_true", help="Do not fetch network data during --infer")
    parser.add_argument("--date", type=str, default=None, help="Target signal date YYYY-MM-DD (clamped to latest panel date)")
    parser.add_argument("--live-start", type=str, default=None, help="Optional live_start YYYY-MM-DD for --train-live-fold")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_V2_CACHE_DIR, help="small_cap_v2_cache directory")
    parser.add_argument("--raw-cache-dir", type=Path, default=DEFAULT_RAW_CACHE_DIR, help="small_cap_cache directory")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="small_cap_v2_models directory")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_PICKS_DIR, help="outputs/micro_picks directory")
    parser.add_argument("--mirror-main", action="store_true", help="Mirror v2_picks files to main outputs/micro_picks")
    parser.add_argument("--n-jobs", type=int, default=default_jobs, help="CPU thread count for LGB/CatBoost")
    parser.add_argument("--use-gpu", action="store_true", help="Enable CatBoost CUDA GPU training")
    parser.add_argument("--allow-cpu", action="store_true", help="Explicitly allow CPU training (overrides GEMINI.md guard)")
    parser.add_argument("--min-valid-ic", type=float, default=DEFAULT_MIN_VALID_IC, help="Minimum validation Rank IC gate per model")
    parser.add_argument("--smoke", action="store_true", help="Tiny smoke mode for unit tests")
    return parser
