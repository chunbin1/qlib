"""SmallCap V2 Production Live-Fold Trainer & Daily CPU Signal Exporter (100% Qlib-Free).

Standalone pure-Python + Parquet + LightGBM/CatBoost module (ZERO `import qlib`).
Implements the audited SmallCap V2 Champion (`micro_v2_bot800_k20_open_v3rot` & companions):
  - Clean `base42` ensemble: 6 model families x 2 seeds `[42, 2024]` = 12 boosters (NO `lgb_rank_3d`):
      1. `lgb_open_1d`   : LightGBM Huber on cs_demean(y_1d_open), cs_ic early stop
      2. `lgb_open_3d`   : LightGBM Huber on cs_demean(y_3d_open), cs_ic early stop
      3. `lgb_open_5d`   : LightGBM Huber on cs_demean(y_5d_open), cs_ic early stop
      4. `lgb_szneut_3d` : LightGBM Huber on y_3d_open_szneut, cs_ic early stop
      5. `cat_open_3d`   : CatBoost RMSE on cs_z(y_3d_open) (GPU when --use-gpu & CUDA available)
      6. `cat_szneut_3d` : CatBoost RMSE on cs_z(y_3d_open_szneut)
  - Composite signals (per-date cross-sectional z-score within `in_train2000`):
      * `gbdt_clean_open   = mean(cs_z(lgb_open_1d), cs_z(lgb_open_3d), cs_z(lgb_open_5d), cs_z(cat_open_3d))`
      * `gbdt_clean_szneut = mean(cs_z(lgb_szneut_3d), cs_z(cat_szneut_3d))`

Modes:
  1. `--train-live-fold`   : Trains single live fold with >= 16 trading days (>= 22 cal days) purge gaps
                             (`train -> valid ~1y -> live`), validates valid Rank IC > 0.03 per model,
                             and atomically saves 12 boosters + `v2_live_meta.json` to `--models-dir`.
                             Refuses local Mac / non-CUDA CPU unless `--allow-cpu` is explicitly passed!
  2. `--bootstrap-signals` : Bootstraps `~/.qlib/small_cap_v2_cache/v2_live_signals.parquet` from
                             audited 14-fold OOS `pred_gbdt_oof.parquet` (preserving any newer live_fold rows).
  3. `--infer`             : Fast local CPU daily inference (< 5s). Computes exact `base42` features
                             (bit-for-bit parity with `build_dataset.py`), `elig_safe`/`Bot800`/`in_train2000`,
                             exact `SlowMA60/120` regime (`overlay_legacy_slow_ma` parity: 1.0/0.70/0.35),
                             atomically writes `outputs/micro_picks/v2_picks_YYYY-MM-DD.{csv,meta.json}`
                             and upserts `v2_live_signals.parquet`. Refuses silent degradation if models missing.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa  # noqa: F401 - explicit standalone parquet dependency
from catboost import CatBoostRegressor
from catboost.utils import get_gpu_device_count
from scipy.stats import rankdata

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
MAIN_PICKS_DIR = Path("/Users/lee/code/qlib/outputs/micro_picks")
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


def _atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding=encoding)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(_sanitize_for_json(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    _atomic_write_text(path, text)


def _atomic_write_parquet(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _atomic_write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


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
        tmp = dest / f".{dst.name}.tmp.{os.getpid()}"
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        copied.append(dst)
    return copied


def _date_group_slices(dates_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    n = len(dates_ns)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), None
    if bool(np.all(dates_ns[:-1] <= dates_ns[1:])):
        chg = np.flatnonzero(dates_ns[1:] != dates_ns[:-1]) + 1
        return np.concatenate(([0], chg)), np.concatenate((chg, [n])), None
    order = np.argsort(dates_ns, kind="mergesort")
    sd = dates_ns[order]
    chg = np.flatnonzero(sd[1:] != sd[:-1]) + 1
    return np.concatenate(([0], chg)), np.concatenate((chg, [n])), order


def rank_normalize_matrix_per_date(
    X: np.ndarray,
    dates: np.ndarray | pd.DatetimeIndex,
    *,
    inplace: bool = False,
) -> np.ndarray:
    """Strictly per-date cross-sectional percentile rank normalization in `(0, 1]`."""
    out = X if inplace else np.array(X, dtype=np.float32, copy=True)
    if len(out) == 0:
        return out
    out[~np.isfinite(out)] = np.nan
    dates_ns = pd.DatetimeIndex(dates).asi8
    starts, ends, order = _date_group_slices(dates_ns)
    if order is None:
        for s, e in zip(starts, ends):
            blk = out[s:e]
            r = rankdata(blk, axis=0, method="average", nan_policy="omit")
            cnt = np.sum(np.isfinite(blk), axis=0, keepdims=True)
            out[s:e] = np.where(cnt > 0, r / np.maximum(cnt, 1), np.nan).astype(np.float32)
    else:
        work = out[order]
        for s, e in zip(starts, ends):
            blk = work[s:e]
            r = rankdata(blk, axis=0, method="average", nan_policy="omit")
            cnt = np.sum(np.isfinite(blk), axis=0, keepdims=True)
            work[s:e] = np.where(cnt > 0, r / np.maximum(cnt, 1), np.nan).astype(np.float32)
        out[order] = work
    return out


def cs_demean_array(dates_ns: np.ndarray, values: np.ndarray) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float64)
    out = np.full_like(vals, np.nan)
    starts, ends, order = _date_group_slices(dates_ns)
    if order is None:
        for s, e in zip(starts, ends):
            v = vals[s:e]
            fin = np.isfinite(v)
            if fin.any():
                out[s:e] = np.where(fin, v - np.mean(v[fin]), np.nan)
    else:
        vo = vals[order]
        oo = np.full_like(vo, np.nan)
        for s, e in zip(starts, ends):
            v = vo[s:e]
            fin = np.isfinite(v)
            if fin.any():
                oo[s:e] = np.where(fin, v - np.mean(v[fin]), np.nan)
        out[order] = oo
    return out


def cs_zscore_array(
    dates_ns: np.ndarray,
    values: np.ndarray,
    *,
    clip: float = 3.0,
    preserve_nan: bool = True,
) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float64)
    out = np.full_like(vals, np.nan if preserve_nan else 0.0)
    starts, ends, order = _date_group_slices(dates_ns)

    def _z(v: np.ndarray) -> np.ndarray:
        fin = np.isfinite(v)
        n_fin = int(fin.sum())
        res = np.full_like(v, np.nan if preserve_nan else 0.0)
        if n_fin == 0:
            return res
        vf = v[fin]
        mu = float(np.mean(vf))
        sd = float(np.std(vf, ddof=1)) if n_fin > 1 else 0.0
        if not math.isfinite(sd) or sd <= 1e-12:
            res[fin] = 0.0
        else:
            res[fin] = np.clip((vf - mu) / sd, -clip, clip)
        return res

    if order is None:
        for s, e in zip(starts, ends):
            out[s:e] = _z(vals[s:e])
    else:
        vo = vals[order]
        oo = np.empty_like(vo)
        for s, e in zip(starts, ends):
            oo[s:e] = _z(vo[s:e])
        out[order] = oo
    return out


def compute_clean_blends(
    dates_ns: np.ndarray,
    preds: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute clean per-date z-score blends (NO lgb_rank_3d)."""
    z = {k: cs_zscore_array(dates_ns, preds[k], clip=3.0, preserve_nan=False) for k in CLEAN_BASE_MODELS}
    clean_open = sum(z[k] for k in CLEAN_OPEN_COMPONENTS) / float(len(CLEAN_OPEN_COMPONENTS))
    clean_szneut = sum(z[k] for k in CLEAN_SZNEUT_COMPONENTS) / float(len(CLEAN_SZNEUT_COMPONENTS))
    return clean_open, clean_szneut


def _per_date_rank_pct_1d(dates_ns: np.ndarray, y: np.ndarray) -> np.ndarray:
    vals = np.asarray(y, dtype=np.float64)
    out = np.empty_like(vals)
    starts, ends, order = _date_group_slices(dates_ns)
    if order is None:
        for s, e in zip(starts, ends):
            out[s:e] = rankdata(vals[s:e], method="average") / float(e - s)
    else:
        vo = vals[order]
        ro = np.empty_like(vo)
        for s, e in zip(starts, ends):
            ro[s:e] = rankdata(vo[s:e], method="average") / float(e - s)
        out[order] = ro
    return out


def make_fast_cs_ic_feval(dates_ns: np.ndarray, y_true_rank: np.ndarray):
    """Vectorized daily cross-sectional Pearson IC on pre-ranked validation target."""
    _, inv = np.unique(dates_ns, return_inverse=True)
    n_groups = int(inv.max()) + 1
    counts = np.bincount(inv, minlength=n_groups).astype(np.float64)
    valid_g = counts >= 10

    y_sum = np.bincount(inv, weights=y_true_rank, minlength=n_groups)
    y_mean = y_sum / np.maximum(counts, 1.0)
    y_c = y_true_rank - y_mean[inv]
    y_norm = np.sqrt(np.bincount(inv, weights=y_c * y_c, minlength=n_groups))
    valid_g = valid_g & (y_norm > 1e-12)
    y_unit = np.where(valid_g[inv], y_c / np.maximum(y_norm[inv], 1e-12), 0.0)

    def _feval(_y_unused: np.ndarray, y_pred: np.ndarray) -> tuple[str, float, bool]:
        p_sum = np.bincount(inv, weights=y_pred, minlength=n_groups)
        p_mean = p_sum / np.maximum(counts, 1.0)
        p_c = y_pred - p_mean[inv]
        p_norm = np.sqrt(np.bincount(inv, weights=p_c * p_c, minlength=n_groups))
        ok = valid_g & (p_norm > 1e-12)
        if not ok.any():
            return ("cs_ic", 0.0, True)
        dots = np.bincount(inv, weights=p_c * y_unit, minlength=n_groups)
        return ("cs_ic", float(np.mean(dots[ok] / p_norm[ok])), True)

    return _feval


def daily_rank_ic(dates_ns: np.ndarray, pred: np.ndarray, label: np.ndarray, *, min_stocks: int = 10) -> float:
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(label, dtype=np.float64)
    fin = np.isfinite(p) & np.isfinite(y)
    if not fin.any():
        return float("nan")
    d_f, p_f, y_f = dates_ns[fin], p[fin], y[fin]
    starts, ends, order = _date_group_slices(d_f)
    if order is not None:
        p_f = p_f[order]
        y_f = y_f[order]
    rics: list[float] = []
    for s, e in zip(starts, ends):
        if (e - s) < min_stocks:
            continue
        pr = rankdata(p_f[s:e], method="average")
        yr = rankdata(y_f[s:e], method="average")
        prc = pr - np.mean(pr)
        yrc = yr - np.mean(yr)
        prn = float(np.sqrt(np.dot(prc, prc)))
        yrn = float(np.sqrt(np.dot(yrc, yrc)))
        if prn > 1e-12 and yrn > 1e-12:
            rics.append(float(np.dot(prc, yrc) / (prn * yrn)))
    return float(np.mean(rics)) if rics else float("nan")


# ---------------------------------------------------------------------------
# Strict Purged Live-Fold Split Construction
# ---------------------------------------------------------------------------
def compute_live_fold_splits(
    cal: pd.DatetimeIndex,
    *,
    live_start_str: str | None = None,
    valid_years: int = 1,
) -> dict[str, Any]:
    """Compute strictly purged train/valid splits prior to `live_start` (>= 16 td & >= 22 cal days).

    If `live_start_str` is None, sets `live_start` to `cal[-1] + 1 day` so ALL data in `cal` is eligible
    subject to a strict >= 16 trading days (>= 22 cal days) purge gap before live production inference.
    """
    cal = pd.DatetimeIndex(sorted(pd.DatetimeIndex(cal).unique()))
    if len(cal) < 120:
        raise ValueError(f"Insufficient calendar length ({len(cal)}) for purged live fold.")

    if live_start_str is None:
        live_start_ts = cal[-1] + pd.Timedelta(days=1)
        pre_cal = cal
    else:
        live_start_ts = pd.Timestamp(live_start_str)
        pre_cal = cal[cal < live_start_ts]

    if len(pre_cal) < 120:
        raise ValueError(f"Insufficient calendar history before {live_start_ts.date()}: {len(pre_cal)}")

    # Strict >= 16 trading days AND >= 22 calendar days between valid_end and live_start
    va_last_idx = len(pre_cal) - 1 - TARGET_STRICT_TD_BETWEEN
    while va_last_idx > 0 and (live_start_ts - pre_cal[va_last_idx]).days < MIN_PURGE_CAL_DAYS:
        va_last_idx -= 1
    if va_last_idx <= 40:
        raise ValueError(f"Insufficient history before live_start={live_start_ts.date()} for valid_end")
    va_last_ts = pre_cal[va_last_idx]

    # Target ~1 year valid window (adapts cleanly for compact synthetic calendars)
    nom_va_start = va_last_ts - pd.DateOffset(years=valid_years)
    va_cands = pre_cal[(pre_cal >= nom_va_start) & (pre_cal <= va_last_ts)]
    va_first_ts = va_cands[0]
    va_first_idx = int(pre_cal.get_loc(va_first_ts))

    # Ensure sufficient expanding train history on short synthetic calendars
    min_tr_room = TARGET_STRICT_TD_BETWEEN + 45
    if va_first_idx < min_tr_room:
        va_len = max(25, (va_last_idx - min_tr_room) // 2)
        va_first_idx = max(min_tr_room, va_last_idx - va_len + 1)
        va_first_ts = pre_cal[va_first_idx]

    # Strict >= 16 trading days AND >= 22 calendar days between train_end and valid_start
    tr_last_idx = va_first_idx - (TARGET_STRICT_TD_BETWEEN + 1)
    while tr_last_idx > 0 and (va_first_ts - pre_cal[tr_last_idx]).days < MIN_PURGE_CAL_DAYS:
        tr_last_idx -= 1
    if tr_last_idx < 25:
        raise ValueError(f"Insufficient train trading days ({tr_last_idx + 1}) before valid_start={va_first_ts.date()}")

    tr_first_ts = pre_cal[0]
    tr_last_ts = pre_cal[tr_last_idx]

    tv_td_gap = va_first_idx - tr_last_idx - 1
    vl_td_gap = len(pre_cal) - 1 - va_last_idx
    tv_cal_gap = int((va_first_ts - tr_last_ts).days)
    vl_cal_gap = int((live_start_ts - va_last_ts).days)

    assert tr_first_ts < tr_last_ts < va_first_ts <= va_last_ts < live_start_ts
    assert tv_td_gap >= MIN_STRICT_TD_BETWEEN, f"train->valid td gap {tv_td_gap} < {MIN_STRICT_TD_BETWEEN}"
    assert vl_td_gap >= MIN_STRICT_TD_BETWEEN, f"valid->live td gap {vl_td_gap} < {MIN_STRICT_TD_BETWEEN}"
    assert tv_cal_gap >= MIN_PURGE_CAL_DAYS, f"train->valid cal gap {tv_cal_gap} < {MIN_PURGE_CAL_DAYS}"
    assert vl_cal_gap >= MIN_PURGE_CAL_DAYS, f"valid->live cal gap {vl_cal_gap} < {MIN_PURGE_CAL_DAYS}"

    return {
        "train_start": str(tr_first_ts.date()),
        "train_end": str(tr_last_ts.date()),
        "valid_start": str(va_first_ts.date()),
        "valid_end": str(va_last_ts.date()),
        "live_start": str(live_start_ts.date()),
        "dataset_max_date": str(cal[-1].date()),
        "train_valid_strict_td_gap": int(tv_td_gap),
        "valid_live_strict_td_gap": int(vl_td_gap),
        "train_valid_cal_gap": int(tv_cal_gap),
        "valid_live_cal_gap": int(vl_cal_gap),
        "train_days": int(tr_last_idx + 1),
        "valid_days": int(va_last_idx - va_first_idx + 1),
    }


def _assert_actual_live_gaps(
    tr_dts: pd.DatetimeIndex,
    va_dts: pd.DatetimeIndex,
    splits: dict[str, Any],
    cal_map: dict[pd.Timestamp, int],
) -> None:
    assert len(tr_dts) > 0 and len(va_dts) > 0, "Empty train or valid rows!"
    tr_max, va_min, va_max = tr_dts.max(), va_dts.min(), va_dts.max()
    live_ts = pd.Timestamp(splits["live_start"])
    assert tr_max <= pd.Timestamp(splits["train_end"])
    assert va_min >= pd.Timestamp(splits["valid_start"]) and va_max <= pd.Timestamp(splits["valid_end"])
    tv_td = cal_map[va_min] - cal_map[tr_max] - 1
    tv_cal = int((va_min - tr_max).days)
    vl_cal = int((live_ts - va_max).days)
    assert tv_td >= MIN_STRICT_TD_BETWEEN, f"Actual train->valid td gap {tv_td} < {MIN_STRICT_TD_BETWEEN}"
    assert tv_cal >= MIN_PURGE_CAL_DAYS, f"Actual train->valid cal gap {tv_cal} < {MIN_PURGE_CAL_DAYS}"
    assert vl_cal >= MIN_PURGE_CAL_DAYS, f"Actual valid->live cal gap {vl_cal} < {MIN_PURGE_CAL_DAYS}"


# ---------------------------------------------------------------------------
# Mode 1: Single Live-Fold Training (6 clean base42 models x 2 seeds)
# ---------------------------------------------------------------------------
def _detect_cuda_gpu() -> bool:
    try:
        return int(get_gpu_device_count()) > 0
    except Exception:
        return False


def enforce_compute_guard(*, use_gpu: bool, allow_cpu: bool) -> bool:
    """Enforce qlib/GEMINI.md compute rule: refuse local Mac / bare CPU training unless `--allow-cpu`."""
    has_cuda = _detect_cuda_gpu()
    if has_cuda:
        return bool(use_gpu)
    if allow_cpu:
        if use_gpu:
            print("[export_v2_live] --use-gpu requested but 0 CUDA GPUs detected; proceeding on CPU (--allow-cpu).", flush=True)
        return False
    raise SystemExit(
        "ERROR [GEMINI.md Compute Guard]: Refusing to run SmallCap V2 live-fold training on local Mac / non-CUDA CPU!\n"
        "Run on `win-gpu` (`ssh win-gpu` via `small_cap_v2/retrain_v2.sh`) or Colab A100 with `--use-gpu`.\n"
        "Only pass `--allow-cpu` explicitly for synthetic tests or intentional CPU overrides."
    )


def _resolve_base42_features(df_cols: list[str], meta: dict[str, Any] | None) -> list[str]:
    candidates: list[str] = []
    if isinstance(meta, dict):
        schema = meta.get("schema") if isinstance(meta.get("schema"), dict) else {}
        for src in (schema, meta):
            for key in ("legacy_base42_features", "base42_features"):
                if isinstance(src.get(key), list):
                    candidates = [str(c) for c in src[key]]
                    break
            if candidates:
                break
    if not candidates:
        candidates = list(LEGACY_BASE42_FEATURES)
    missing = [c for c in candidates if c not in set(df_cols)]
    if missing:
        raise ValueError(f"Dataset missing {len(missing)} required base42 features: {missing[:10]}")
    if len(candidates) != 42:
        raise ValueError(f"Expected exactly 42 base42 features, got {len(candidates)}")
    return candidates


def _fit_lgb_huber_model(
    X_tr: np.ndarray,
    y_tr_fit: np.ndarray,
    X_va: np.ndarray,
    y_va_fit: np.ndarray,
    y_va_eval: np.ndarray,
    va_dates_ns: np.ndarray,
    *,
    seed: int,
    n_jobs: int,
    smoke: bool,
) -> tuple[lgb.Booster, np.ndarray, dict[str, Any]]:
    y_tr_64 = np.asarray(y_tr_fit, dtype=np.float64)
    y_va_64 = np.asarray(y_va_fit, dtype=np.float64)
    mad = float(np.nanmedian(np.abs(y_tr_64 - np.nanmedian(y_tr_64))))
    huber_alpha = float(np.clip(1.5 * 1.4826 * mad, 0.01, 0.15))

    va_y_rank = _per_date_rank_pct_1d(va_dates_ns, y_va_eval)
    ic_feval = make_fast_cs_ic_feval(va_dates_ns, va_y_rank)

    n_estimators = 30 if smoke else 1000
    early_stop = 10 if smoke else 60
    min_child = max(5, min(20, len(X_tr) // 20)) if smoke else 200

    model = lgb.LGBMRegressor(
        objective="huber",
        alpha=huber_alpha,
        metric="None",
        learning_rate=0.05 if smoke else 0.035,
        num_leaves=15 if smoke else 31,
        max_depth=5 if smoke else 6,
        min_child_samples=min_child,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.65,
        reg_alpha=5.0 if smoke else 15.0,
        reg_lambda=20.0 if smoke else 80.0,
        n_estimators=n_estimators,
        random_state=seed,
        n_jobs=n_jobs,
        force_col_wise=True,
        verbose=-1,
    )
    model.fit(
        X_tr,
        y_tr_64,
        eval_set=[(X_va, y_va_64)],
        eval_metric=ic_feval,
        callbacks=[lgb.early_stopping(stopping_rounds=early_stop, verbose=False)],
    )
    va_pred = np.asarray(model.predict(X_va), dtype=np.float64)
    best_iter = int(model.best_iteration_) if (model.best_iteration_ and model.best_iteration_ > 0) else n_estimators
    return model.booster_, va_pred, {"huber_alpha": round(huber_alpha, 5), "best_iter": best_iter}


def _fit_catboost_model(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    seed: int,
    thread_count: int,
    use_gpu: bool,
    smoke: bool,
) -> tuple[CatBoostRegressor, np.ndarray, dict[str, Any]]:
    iterations = 30 if smoke else 1200
    early_stop = 10 if smoke else 80
    cb_kwargs: dict[str, Any] = {
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "iterations": iterations,
        "learning_rate": 0.06 if smoke else 0.04,
        "depth": 4 if smoke else 6,
        "l2_leaf_reg": 15.0,
        "random_strength": 1.5,
        "bootstrap_type": "Bernoulli",
        "subsample": 0.8,
        "random_seed": seed,
        "allow_writing_files": False,
        "verbose": False,
    }
    if use_gpu:
        cb_kwargs["task_type"] = "GPU"
    else:
        cb_kwargs["task_type"] = "CPU"
        cb_kwargs["rsm"] = 0.7
        cb_kwargs["thread_count"] = thread_count

    model = CatBoostRegressor(**cb_kwargs)
    model.fit(
        X_tr,
        np.asarray(y_tr, dtype=np.float32),
        eval_set=(X_va, np.asarray(y_va, dtype=np.float32)),
        early_stopping_rounds=early_stop,
        verbose=False,
    )
    va_pred = np.asarray(model.predict(X_va), dtype=np.float64)
    bi = model.get_best_iteration()
    best_iter = int(bi) if bi is not None else iterations
    return model, va_pred, {"best_iter": best_iter, "task_type": "GPU" if use_gpu else "CPU"}


def train_live_fold(
    *,
    data_dir: Path = DEFAULT_V2_CACHE_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    live_start: str | None = None,
    n_jobs: int = 8,
    use_gpu: bool = False,
    allow_cpu: bool = False,
    min_valid_ic: float = DEFAULT_MIN_VALID_IC,
    smoke: bool = False,
) -> dict[str, Any]:
    """Train the 6 clean base42 models x 2 seeds on a strictly purged live fold and save atomically."""
    cat_gpu = enforce_compute_guard(use_gpu=use_gpu, allow_cpu=allow_cpu)

    t0 = time.time()
    data_dir = Path(data_dir).expanduser()
    models_dir = Path(models_dir).expanduser()
    ds_path = data_dir / "small_cap_v2_dataset.parquet"
    meta_path = data_dir / "small_cap_v2_meta.json"
    if not ds_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {ds_path}")
    ds_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else None

    # Read only required columns (date, in_train2000, 42 features, 4 targets) -> minimal RAM!
    import pyarrow.parquet as pq

    avail_cols = pq.read_schema(ds_path).names
    base42_cols = _resolve_base42_features(avail_cols, ds_meta)
    req_targets = ["y_1d_open", "y_3d_open", "y_5d_open", "y_3d_open_szneut"]
    for t in req_targets:
        if t not in avail_cols:
            raise ValueError(f"Required target '{t}' missing from {ds_path}")
    read_cols = ["date"] + (["in_train2000"] if "in_train2000" in avail_cols else []) + base42_cols + req_targets

    print(
        f"=== SmallCap V2 Live-Fold Trainer | data={ds_path} | models_dir={models_dir} | "
        f"n_jobs={n_jobs} | cat_gpu={cat_gpu} | smoke={smoke} ===",
        flush=True,
    )
    df = pd.read_parquet(ds_path, columns=read_cols)
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    if "in_train2000" in df.columns:
        mask_u = df["in_train2000"].fillna(False).astype(bool)
        if not mask_u.all():
            df = df.loc[mask_u].copy()
    df = df.sort_values("date", kind="mergesort").reset_index(drop=True)

    dates_dt = pd.DatetimeIndex(df["date"])
    dates_ns = dates_dt.asi8
    cal = pd.DatetimeIndex(dates_dt.unique()).sort_values()
    cal_map = {ts: i for i, ts in enumerate(cal)}
    splits = compute_live_fold_splits(cal, live_start_str=live_start)

    print(
        f"Splits: train={splits['train_start']}..{splits['train_end']} ({splits['train_days']}d) | "
        f"gap={splits['train_valid_strict_td_gap']}td/{splits['train_valid_cal_gap']}cal | "
        f"valid={splits['valid_start']}..{splits['valid_end']} ({splits['valid_days']}d) | "
        f"gap={splits['valid_live_strict_td_gap']}td/{splits['valid_live_cal_gap']}cal -> live={splits['live_start']}",
        flush=True,
    )

    targets = {
        "y_1d_open": df["y_1d_open"].to_numpy(dtype=np.float64),
        "y_3d_open": df["y_3d_open"].to_numpy(dtype=np.float64),
        "y_5d_open": df["y_5d_open"].to_numpy(dtype=np.float64),
        "y_3d_open_szneut": df["y_3d_open_szneut"].to_numpy(dtype=np.float64),
    }
    targets["y_1d_open_xs"] = cs_demean_array(dates_ns, targets["y_1d_open"])
    targets["y_3d_open_xs"] = cs_demean_array(dates_ns, targets["y_3d_open"])
    targets["y_5d_open_xs"] = cs_demean_array(dates_ns, targets["y_5d_open"])
    targets["y_3d_open_csz"] = cs_zscore_array(dates_ns, targets["y_3d_open"], clip=3.0, preserve_nan=True)
    targets["y_3d_open_szneut_csz"] = cs_zscore_array(
        dates_ns, targets["y_3d_open_szneut"], clip=3.0, preserve_nan=True
    )

    X_all = df[base42_cols].to_numpy(dtype=np.float32, copy=True)
    del df
    gc.collect()
    rank_normalize_matrix_per_date(X_all, dates_dt, inplace=True)

    tr_m = (dates_ns >= pd.Timestamp(splits["train_start"]).value) & (
        dates_ns <= pd.Timestamp(splits["train_end"]).value
    )
    va_m = (dates_ns >= pd.Timestamp(splits["valid_start"]).value) & (
        dates_ns <= pd.Timestamp(splits["valid_end"]).value
    )

    seeds_used = SEEDS
    model_specs: list[tuple[str, str, str, str]] = [
        ("lgb_open_1d", "lgb", "y_1d_open_xs", "y_1d_open"),
        ("lgb_open_3d", "lgb", "y_3d_open_xs", "y_3d_open"),
        ("lgb_open_5d", "lgb", "y_5d_open_xs", "y_5d_open"),
        ("lgb_szneut_3d", "lgb", "y_3d_open_szneut", "y_3d_open_szneut"),
        ("cat_open_3d", "cat", "y_3d_open_csz", "y_3d_open"),
        ("cat_szneut_3d", "cat", "y_3d_open_szneut_csz", "y_3d_open_szneut"),
    ]

    valid_ic_report: dict[str, float] = {}
    model_info_report: dict[str, Any] = {}
    model_files_map: dict[str, list[str]] = {}

    with tempfile.TemporaryDirectory(prefix="v2_live_stage_") as tmp_dir_str:
        stage_dir = Path(tmp_dir_str)

        for mname, kind, fit_key, eval_key in model_specs:
            tm = time.time()
            tr_idx = np.flatnonzero(tr_m & np.isfinite(targets[fit_key]))
            va_idx = np.flatnonzero(va_m & np.isfinite(targets[fit_key]) & np.isfinite(targets[eval_key]))
            _assert_actual_live_gaps(dates_dt[tr_idx], dates_dt[va_idx], splits, cal_map)

            X_tr, X_va = X_all[tr_idx], X_all[va_idx]
            va_preds_ens = np.zeros(len(va_idx), dtype=np.float64)
            seed_infos: list[dict[str, Any]] = []
            saved_names: list[str] = []

            for seed in seeds_used:
                if kind == "lgb":
                    booster, vp, info = _fit_lgb_huber_model(
                        X_tr,
                        targets[fit_key][tr_idx],
                        X_va,
                        targets[fit_key][va_idx],
                        targets[eval_key][va_idx],
                        dates_ns[va_idx],
                        seed=seed,
                        n_jobs=n_jobs,
                        smoke=smoke,
                    )
                    fname = f"{mname}_seed{seed}.txt"
                    booster.save_model(str(stage_dir / fname))
                    del booster
                else:
                    cb_model, vp, info = _fit_catboost_model(
                        X_tr,
                        targets[fit_key][tr_idx],
                        X_va,
                        targets[fit_key][va_idx],
                        seed=seed,
                        thread_count=n_jobs,
                        use_gpu=cat_gpu,
                        smoke=smoke,
                    )
                    fname = f"{mname}_seed{seed}.cbm"
                    cb_model.save_model(str(stage_dir / fname))
                    del cb_model

                va_preds_ens += vp / float(len(seeds_used))
                seed_infos.append({"seed": seed, **info})
                saved_names.append(fname)

            ric = daily_rank_ic(dates_ns[va_idx], va_preds_ens, targets[eval_key][va_idx])
            valid_ic_report[mname] = round(ric, 5) if math.isfinite(ric) else float("nan")
            model_info_report[mname] = {
                "kind": kind,
                "fit_target": fit_key,
                "eval_target": eval_key,
                "train_rows": int(len(tr_idx)),
                "valid_rows": int(len(va_idx)),
                "valid_rank_ic": valid_ic_report[mname],
                "seeds": seed_infos,
                "elapsed_sec": round(time.time() - tm, 2),
            }
            model_files_map[mname] = saved_names
            print(
                f"  [{mname:14s}] {time.time() - tm:5.1f}s | tr={len(tr_idx):,} va={len(va_idx):,} | "
                f"valid Rank IC ({eval_key}) = {ric:+.5f}",
                flush=True,
            )

            if (not math.isfinite(ric)) or (ric <= min_valid_ic):
                raise RuntimeError(
                    f"Validation IC gate FAILED for {mname}: valid Rank IC = {ric:.5f} <= {min_valid_ic:.4f}! "
                    "Aborting before touching production models directory."
                )

        meta_payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "feature_set": "legacy_base42",
            "feature_cols": base42_cols,
            "feature_count": len(base42_cols),
            "feature_hash": _feature_hash(base42_cols),
            "seeds": list(seeds_used),
            "models": list(CLEAN_BASE_MODELS),
            "model_files": model_files_map,
            "splits": splits,
            "valid_rank_ic": valid_ic_report,
            "min_valid_ic_gate": float(min_valid_ic),
            "model_info": model_info_report,
            "catboost_gpu_active": bool(cat_gpu),
            "smoke": bool(smoke),
            "elapsed_sec": round(time.time() - t0, 2),
        }

        # Atomically install all 12 boosters first, then `v2_live_meta.json` LAST
        models_dir.mkdir(parents=True, exist_ok=True)
        for fnames in model_files_map.values():
            for fn in fnames:
                src = stage_dir / fn
                dst = models_dir / fn
                tmp_dst = models_dir / f".{fn}.tmp.{os.getpid()}"
                shutil.copy2(src, tmp_dst)
                os.replace(tmp_dst, dst)
        _atomic_write_json(models_dir / "v2_live_meta.json", meta_payload)

    print(
        f"=== Live-Fold Training Complete in {time.time() - t0:.1f}s -> {models_dir} ===",
        flush=True,
    )
    return meta_payload


# ---------------------------------------------------------------------------
# Exact Base42 Feature Computation (Bit-for-Bit Parity with build_dataset.py)
# ---------------------------------------------------------------------------
def _rolling_corr_fast(a: pd.DataFrame, b: pd.DataFrame, window: int, min_periods: int) -> pd.DataFrame:
    valid = a.notna() & b.notna()
    av = a.where(valid).astype("float64")
    bv = b.where(valid).astype("float64")
    cnt = valid.astype("float64").rolling(window, min_periods=min_periods).sum()
    sx = av.rolling(window, min_periods=min_periods).sum()
    sy = bv.rolling(window, min_periods=min_periods).sum()
    sxx = (av * av).rolling(window, min_periods=min_periods).sum()
    syy = (bv * bv).rolling(window, min_periods=min_periods).sum()
    sxy = (av * bv).rolling(window, min_periods=min_periods).sum()

    cov_num = sxy - (sx * sy) / cnt
    var_x = (sxx - (sx * sx) / cnt).clip(lower=0.0)
    var_y = (syy - (sy * sy) / cnt).clip(lower=0.0)
    denom = np.sqrt(var_x * var_y)
    corr = cov_num / denom.where(denom > 1e-12)
    return corr.clip(-1.0, 1.0).replace([np.inf, -np.inf], np.nan).astype("float32")


def _statutory_pit_date(q: str) -> pd.Timestamp:
    yr, mmdd = int(q[:4]), q[4:]
    if mmdd == "1231":
        return pd.Timestamp(f"{yr + 1}-05-01")
    if mmdd == "0331":
        return pd.Timestamp(f"{yr}-05-01")
    if mmdd == "0630":
        return pd.Timestamp(f"{yr}-09-01")
    if mmdd == "0930":
        return pd.Timestamp(f"{yr}-11-01")
    raise ValueError(f"Unknown quarter {q}")


def _annualize_mult(mmdd: str) -> float:
    return {"0331": 4.0, "0630": 2.0, "0930": 4.0 / 3.0, "1231": 1.0}[mmdd]


def _code6_to_qlib(raw_code: str) -> str | None:
    s = str(raw_code).strip().zfill(6)
    if s.startswith(("60", "68")):
        return f"SH{s}"
    if s.startswith(("00", "30")):
        return f"SZ{s}"
    return None


def _compute_exact_pit_base3_for_date(
    yjbb_dir: Path,
    target_dt: pd.Timestamp,
    codes: pd.Index,
    raw_close_row: pd.Series,
    circ_mv_row: pd.Series,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute exact-PIT TTM `(pit_roe_val, pit_sp, pit_bp)` on `target_dt` matching `build_dataset.py`."""
    q_files = sorted(yjbb_dir.glob("*.parquet"))
    # Only need quarters within the last ~3 years before target_dt (plus +1yr comparative file if present)
    min_q_year = target_dt.year - 3
    q_tables: dict[str, pd.DataFrame] = {}
    for fp in q_files:
        q = fp.stem
        if len(q) != 8 or not q.isdigit():
            continue
        if int(q[:4]) < min_q_year:
            continue
        qdf = pd.read_parquet(fp)
        if "股票代码" not in qdf.columns:
            continue
        qdf = qdf.copy()
        qdf["code"] = qdf["股票代码"].map(_code6_to_qlib)
        qdf = qdf[qdf["code"].notna()].drop_duplicates(subset=["code"], keep="last")
        q_tables[q] = qdf

    # Recover exact NOTICE_DATE using the exact same comparative-overwrite rule as build_dataset.py
    prev_q_lookup: dict[str, dict[str, pd.Timestamp]] = {}
    for q, qdf in q_tables.items():
        if "最新公告日期" in qdf.columns:
            dt_s = pd.to_datetime(qdf["最新公告日期"], errors="coerce")
            prev_q_lookup[q] = {c: d for c, d in zip(qdf["code"], dt_s) if pd.notna(d)}

    # Optional append-only first_notice_dates.parquet ledger (maintained by cn_data_hub/pipelines/micro_panels.py)
    ledger_map: dict[tuple[str, str], pd.Timestamp] = {}
    ledger_path = yjbb_dir / "first_notice_dates.parquet"
    if ledger_path.is_file():
        try:
            ldf = pd.read_parquet(ledger_path)
            nd_col = "first_notice_date" if "first_notice_date" in ldf.columns else (
                "notice_date" if "notice_date" in ldf.columns else None
            )
            if nd_col is not None and {"code", "quarter"}.issubset(ldf.columns):
                for code_v, q_v, nd_v in zip(ldf["code"], ldf["quarter"], ldf[nd_col]):
                    nd_l = pd.to_datetime(nd_v, errors="coerce")
                    if pd.notna(nd_l):
                        ledger_map[(str(code_v), str(q_v))] = pd.Timestamp(nd_l).tz_localize(None)
        except Exception:
            pass

    code_set = set(codes)
    # code -> {report_date: {rev, bps, roe}}
    avail_by_code: dict[str, dict[pd.Timestamp, dict[str, float]]] = {}

    for q, qdf in sorted(q_tables.items()):
        yr, mmdd = int(q[:4]), q[4:]
        rep_dt = pd.Timestamp(f"{yr}-{mmdd[:2]}-{mmdd[2:]}")
        if rep_dt >= target_dt:
            continue
        stat_dt = _statutory_pit_date(q)
        max_valid_nd = stat_dt + pd.Timedelta(days=60)
        prev_q_key = f"{yr - 1}{mmdd}"
        prev_map = prev_q_lookup.get(prev_q_key, {})

        nd_curr_arr = (
            pd.to_datetime(qdf["最新公告日期"], errors="coerce").to_numpy()
            if "最新公告日期" in qdf.columns
            else np.full(len(qdf), np.datetime64("NaT"))
        )
        rev_arr = (
            pd.to_numeric(qdf["营业总收入-营业总收入"], errors="coerce").to_numpy(dtype=np.float64)
            if "营业总收入-营业总收入" in qdf.columns
            else np.full(len(qdf), np.nan)
        )
        bps_arr = (
            pd.to_numeric(qdf["每股净资产"], errors="coerce").to_numpy(dtype=np.float64)
            if "每股净资产" in qdf.columns
            else np.full(len(qdf), np.nan)
        )
        roe_arr = (
            pd.to_numeric(qdf["净资产收益率"], errors="coerce").to_numpy(dtype=np.float64)
            if "净资产收益率" in qdf.columns
            else np.full(len(qdf), np.nan)
        )

        for i, code in enumerate(qdf["code"].to_numpy()):
            if code not in code_set:
                continue
            nd = ledger_map.get((code, q))
            if nd is None or not (rep_dt < nd <= max_valid_nd):
                nd_c = pd.Timestamp(nd_curr_arr[i]) if not pd.isna(nd_curr_arr[i]) else None
                if nd_c is not None and rep_dt < nd_c <= max_valid_nd:
                    nd = nd_c
                else:
                    nd_p = prev_map.get(code)
                    if nd_p is not None and rep_dt < nd_p <= max_valid_nd:
                        nd = nd_p
                    else:
                        nd = stat_dt
            # Strict PIT gate: NOTICE_DATE < target_dt
            if nd >= target_dt:
                continue
            avail_by_code.setdefault(code, {})[rep_dt] = {
                "rev": float(rev_arr[i]),
                "bps": float(bps_arr[i]),
                "roe": float(roe_arr[i]),
            }

    ann_rev = pd.Series(np.nan, index=codes, dtype="float64")
    bps = pd.Series(np.nan, index=codes, dtype="float64")
    roe_ttm = pd.Series(np.nan, index=codes, dtype="float64")

    for code, rmap in avail_by_code.items():
        active_rd = max(rmap.keys())
        cur = rmap[active_rd]
        bps.loc[code] = cur["bps"]
        mmdd = active_rd.strftime("%m%d")
        yr = active_rd.year
        mult = _annualize_mult(mmdd)
        if mmdd == "1231":
            ann_rev.loc[code] = cur["rev"]
            roe_ttm.loc[code] = cur["roe"] / 100.0 if math.isfinite(cur["roe"]) else np.nan
        else:
            prev_q4 = rmap.get(pd.Timestamp(f"{yr - 1}-12-31"))
            prev_same = rmap.get(pd.Timestamp(f"{yr - 1}-{mmdd[:2]}-{mmdd[2:]}"))
            if (
                prev_q4 is not None
                and prev_same is not None
                and math.isfinite(cur["rev"])
                and math.isfinite(prev_q4["rev"])
                and math.isfinite(prev_same["rev"])
            ):
                ann_rev.loc[code] = cur["rev"] + prev_q4["rev"] - prev_same["rev"]
            else:
                ann_rev.loc[code] = cur["rev"] * mult if math.isfinite(cur["rev"]) else np.nan

            if (
                prev_q4 is not None
                and prev_same is not None
                and math.isfinite(cur["roe"])
                and math.isfinite(prev_q4["roe"])
                and math.isfinite(prev_same["roe"])
            ):
                roe_ttm.loc[code] = (cur["roe"] + prev_q4["roe"] - prev_same["roe"]) / 100.0
            else:
                roe_ttm.loc[code] = (cur["roe"] * mult) / 100.0 if math.isfinite(cur["roe"]) else np.nan

    mv_pos = circ_mv_row.where(circ_mv_row > 0)
    rc_pos = raw_close_row.where(raw_close_row > 0)
    pit_roe_val = roe_ttm.clip(-2.0, 2.0).astype("float32")
    pit_sp = (ann_rev / mv_pos).replace([np.inf, -np.inf], np.nan).clip(0.0, 50.0).astype("float32")
    pit_bp = (bps / rc_pos).replace([np.inf, -np.inf], np.nan).clip(-5.0, 10.0).astype("float32")
    return pit_roe_val, pit_sp, pit_bp


def compute_base42_features_for_date(
    *,
    adj_close: pd.DataFrame,
    raw_open: pd.DataFrame,
    raw_high: pd.DataFrame,
    raw_low: pd.DataFrame,
    raw_close: pd.DataFrame,
    circ_mv: pd.DataFrame,
    amount_yuan: pd.DataFrame,
    vol_shares: pd.DataFrame,
    turn_pct: pd.DataFrame,
    target_dt: pd.Timestamp,
    pit_bps: pd.DataFrame | None = None,
    pit_ann_rev: pd.DataFrame | None = None,
    pit_roe: pd.DataFrame | None = None,
    yjbb_dir: Path | None = None,
) -> pd.DataFrame:
    """Compute exact `base42` feature vector on `target_dt` (bit-for-bit parity with `build_dataset.py`).

    Returns DataFrame indexed by `codes` with columns `LEGACY_BASE42_FEATURES` (`float32`).
    """
    pos = int(adj_close.index.get_loc(target_dt))
    s_pos = max(0, pos - FEATURE_LOOKBACK_DAYS + 1)
    sl = slice(s_pos, pos + 1)

    c = adj_close.iloc[sl].where(adj_close.iloc[sl] > 0)
    ro = raw_open.iloc[sl].where(raw_open.iloc[sl] > 0)
    rh = raw_high.iloc[sl].where(raw_high.iloc[sl] > 0)
    rl = raw_low.iloc[sl].where(raw_low.iloc[sl] > 0)
    rc = raw_close.iloc[sl].where(raw_close.iloc[sl] > 0)
    mv = circ_mv.iloc[sl]
    amt = amount_yuan.iloc[sl]
    vol = vol_shares.iloc[sl]
    turn = turn_pct.iloc[sl]

    ret1 = (c / c.shift(1) - 1.0).replace([np.inf, -np.inf], np.nan)

    row: dict[str, pd.Series] = {}

    # Price / Momentum / Volatility / MA / DD / HL / Dist (23)
    for w in (1, 2, 3, 5, 10, 20, 40, 60):
        row[f"roc_{w}"] = (c / c.shift(w) - 1.0).replace([np.inf, -np.inf], np.nan).iloc[-1].astype("float32")
    for w in (5, 10, 20, 60):
        mp = max(3, w // 2)
        row[f"vol_{w}"] = ret1.rolling(w, min_periods=mp).std().iloc[-1].astype("float32")
        ma = c.rolling(w, min_periods=mp).mean()
        row[f"ma_bias_{w}"] = (c / ma.where(ma > 0) - 1.0).replace([np.inf, -np.inf], np.nan).iloc[-1].astype("float32")
    for w in (20, 60):
        mp = max(3, w // 2)
        rmax = c.rolling(w, min_periods=mp).max()
        row[f"max_dd_{w}"] = (c / rmax.where(rmax > 0) - 1.0).replace([np.inf, -np.inf], np.nan).iloc[-1].astype("float32")
    for w in (5, 20, 60):
        mp = max(3, w // 2)
        rmax = c.rolling(w, min_periods=mp).max()
        rmin = c.rolling(w, min_periods=mp).min()
        span = (rmax - rmin).replace(0.0, np.nan)
        row[f"pos_in_hl_{w}"] = ((c - rmin) / span).clip(0.0, 1.0).iloc[-1].astype("float32")

    row["skew_20"] = ret1.rolling(20, min_periods=10).skew().replace([np.inf, -np.inf], np.nan).iloc[-1].astype("float32")
    pos_flag = (ret1 > 0.0).where(ret1.notna()).astype("float32")
    row["pos_days_20"] = pos_flag.rolling(20, min_periods=10).mean().iloc[-1].astype("float32")

    # Candlestick structure (4)
    rc_last, ro_last, rh_last, rl_last = rc.iloc[-1], ro.iloc[-1], rh.iloc[-1], rl.iloc[-1]
    row["intraday_ret_1d"] = (rc_last / ro_last - 1.0).replace([np.inf, -np.inf], np.nan).astype("float32")
    hl_abs = (rh_last - rl_last).clip(lower=0.0)
    row["hl_range_1d"] = (hl_abs / rc_last).replace([np.inf, -np.inf], np.nan).astype("float32")
    max_oc = pd.Series(np.maximum(ro_last.values, rc_last.values), index=rc_last.index)
    min_oc = pd.Series(np.minimum(ro_last.values, rc_last.values), index=rc_last.index)
    valid_oc = rc_last.notna() & ro_last.notna()
    row["upper_shadow_1d"] = ((rh_last - max_oc).clip(lower=0.0) / (hl_abs + 1e-6)).where(valid_oc).astype("float32")
    row["lower_shadow_1d"] = ((min_oc - rl_last).clip(lower=0.0) / (hl_abs + 1e-6)).where(valid_oc).astype("float32")

    # Liquidity, Turnover, Volume-Price & Size (12)
    amt_pos = amt.where(amt > 0)
    vol_pos = vol.where(vol > 0)
    turn_pos = turn.where(amt > 0)
    amt_5 = amt_pos.rolling(5, min_periods=2).mean()
    amt_20 = amt_pos.rolling(20, min_periods=5).mean()
    turn_5 = turn_pos.rolling(5, min_periods=2).mean()
    turn_20 = turn_pos.rolling(20, min_periods=5).mean()
    turn_60 = turn_pos.rolling(60, min_periods=15).mean()
    illiq_1d = ret1.abs() / (amt_pos / 1e8).clip(lower=0.05)

    row["log_mv"] = np.log(mv.iloc[-1].where(mv.iloc[-1] > 0).clip(lower=1e7)).astype("float32")
    row["log_price"] = np.log(rc_last.clip(lower=0.1)).astype("float32")
    row["log_amt_20"] = np.log(amt_20.iloc[-1].clip(lower=1e4)).astype("float32")
    row["turn_1"] = turn_pos.iloc[-1].astype("float32")
    row["turn_5"] = turn_5.iloc[-1].astype("float32")
    row["turn_20"] = turn_20.iloc[-1].astype("float32")
    row["turn_60"] = turn_60.iloc[-1].astype("float32")
    row["turn_ratio_5_20"] = (turn_5.iloc[-1] / (turn_20.iloc[-1] + 0.05)).replace([np.inf, -np.inf], np.nan).astype("float32")
    row["amt_ratio_5_20"] = (amt_5.iloc[-1] / (amt_20.iloc[-1] + 1e5)).replace([np.inf, -np.inf], np.nan).astype("float32")
    row["illiq_5"] = illiq_1d.rolling(5, min_periods=2).mean().replace([np.inf, -np.inf], np.nan).iloc[-1].astype("float32")
    row["illiq_20"] = illiq_1d.rolling(20, min_periods=5).mean().replace([np.inf, -np.inf], np.nan).iloc[-1].astype("float32")
    row["vol_ret_corr_20"] = _rolling_corr_fast(
        ret1, np.log(vol_pos.clip(lower=1.0)), window=20, min_periods=10
    ).iloc[-1].astype("float32")

    # Exact-PIT Fundamentals (3): prefer yjbb TTM for 100% parity with build_dataset.py, else panels
    if yjbb_dir is not None and yjbb_dir.is_dir() and any(yjbb_dir.glob("*.parquet")):
        p_roe, p_sp, p_bp = _compute_exact_pit_base3_for_date(
            yjbb_dir, target_dt, adj_close.columns, raw_close.loc[target_dt], circ_mv.loc[target_dt]
        )
    else:
        mv_pos = circ_mv.loc[target_dt].where(circ_mv.loc[target_dt] > 0)
        rc_pos = raw_close.loc[target_dt].where(raw_close.loc[target_dt] > 0)
        p_roe = (
            (pit_roe.loc[target_dt] / 100.0).clip(-2.0, 2.0).astype("float32")
            if pit_roe is not None
            else pd.Series(np.nan, index=adj_close.columns, dtype="float32")
        )
        p_sp = (
            (pit_ann_rev.loc[target_dt] / mv_pos).replace([np.inf, -np.inf], np.nan).clip(0.0, 50.0).astype("float32")
            if pit_ann_rev is not None
            else pd.Series(np.nan, index=adj_close.columns, dtype="float32")
        )
        p_bp = (
            (pit_bps.loc[target_dt] / rc_pos).replace([np.inf, -np.inf], np.nan).clip(-5.0, 10.0).astype("float32")
            if pit_bps is not None
            else pd.Series(np.nan, index=adj_close.columns, dtype="float32")
        )

    row["pit_roe_val"] = p_roe
    row["pit_sp"] = p_sp
    row["pit_bp"] = p_bp

    return pd.DataFrame({c_name: row[c_name] for c_name in LEGACY_BASE42_FEATURES}, index=adj_close.columns, dtype="float32")


# ---------------------------------------------------------------------------
# Exact SlowMA60/120 Regime (100% Parity with backtest_engine.overlay_legacy_slow_ma)
# ---------------------------------------------------------------------------
def _slow_ma_sample_mask(
    index: pd.DatetimeIndex,
    rebal_freq: int,
    anchor_date: pd.Timestamp = ANCHOR_DATE,
) -> np.ndarray:
    """Anchor periodic sampling to fixed `ANCHOR_DATE` (100% parity with backtest_engine.py)."""
    n = len(index)
    if n == 0 or rebal_freq <= 1:
        return np.ones(n, dtype=bool)
    idx = pd.DatetimeIndex(index)
    if idx[0] <= anchor_date <= idx[-1]:
        anchor_pos = int(idx.searchsorted(anchor_date))
        offsets = np.arange(n, dtype=np.int64) - anchor_pos
    elif idx[0] > anchor_date:
        base_offset = int(np.busday_count(anchor_date.date(), idx[0].date()))
        offsets = base_offset + np.arange(n, dtype=np.int64)
    else:
        base_offset = -int(np.busday_count(idx[0].date(), anchor_date.date()))
        offsets = base_offset + np.arange(n, dtype=np.int64)
    return (offsets % rebal_freq) == 0


def compute_slow_ma_regime(
    adj_close: pd.DataFrame,
    pool_bot400: pd.DataFrame,
    *,
    ma_fast: int = 60,
    ma_slow: int = 120,
    rebal_freq: int = 5,
    mid_exp: float = 0.70,
    bear_exp: float = 0.35,
) -> pd.DataFrame:
    """Compute strictly causal Bot400 EW index and SlowMA60/120 target exposure matching `backtest_engine.py`."""
    ac = adj_close.where(adj_close > 0)
    adj_ret = (ac / ac.shift(1) - 1.0).replace([np.inf, -np.inf], np.nan)
    ew_ret = adj_ret.where(pool_bot400.shift(1, fill_value=False)).mean(axis=1).fillna(0.0)
    micro_ew = (1.0 + ew_ret).cumprod()
    ma60 = micro_ew.rolling(ma_fast, min_periods=ma_fast).mean()
    ma120 = micro_ew.rolling(ma_slow, min_periods=ma_slow).mean()

    raw = pd.Series(mid_exp, index=micro_ew.index, dtype="float64")
    raw[micro_ew > ma60] = 1.0
    raw[micro_ew <= ma120] = bear_exp
    raw[ma120.isna()] = 1.0

    if rebal_freq > 1:
        sample_mask = _slow_ma_sample_mask(pd.DatetimeIndex(micro_ew.index), rebal_freq)
        sampled = pd.Series(np.nan, index=micro_ew.index, dtype="float64")
        sampled.loc[sample_mask] = raw.loc[sample_mask]
        target_exp = sampled.ffill().fillna(1.0)
    else:
        target_exp = raw.fillna(1.0)

    return pd.DataFrame(
        {
            "micro_ew": micro_ew,
            "ma60": ma60,
            "ma120": ma120,
            "raw_exposure": raw,
            "target_exposure": target_exp,
            "def_target_exposure": (1.0 - target_exp).clip(lower=0.0).round(4),
        },
        index=micro_ew.index,
    )


# ---------------------------------------------------------------------------
# Mode 2: Bootstrap `v2_live_signals.parquet` from Audited 14-Fold OOS
# ---------------------------------------------------------------------------
def bootstrap_v2_live_signals(
    *,
    v2_cache_dir: Path = DEFAULT_V2_CACHE_DIR,
    oof_path: Path | None = None,
) -> Path:
    """Initialize `v2_live_signals.parquet` from audited 14-fold `pred_gbdt_oof.parquet` (preserving live rows)."""
    v2_cache_dir = Path(v2_cache_dir).expanduser()
    src_oof = Path(oof_path).expanduser() if oof_path is not None else (v2_cache_dir / "pred_gbdt_oof.parquet")
    if not src_oof.is_file():
        raise FileNotFoundError(f"14-fold OOS predictions not found: {src_oof}")

    oof = pd.read_parquet(src_oof)
    oof["date"] = pd.to_datetime(oof["date"]).dt.tz_localize(None)
    oof["code"] = oof["code"].astype(str)
    oof = oof.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)

    missing = [c for c in CLEAN_BASE_MODELS if c not in oof.columns]
    if missing:
        raise ValueError(f"pred_gbdt_oof.parquet missing required columns: {missing}")

    dates_ns = pd.DatetimeIndex(oof["date"]).asi8
    preds = {c: oof[c].to_numpy(dtype=np.float64) for c in CLEAN_BASE_MODELS}
    clean_open, clean_sz = compute_clean_blends(dates_ns, preds)

    out_oof = pd.DataFrame(
        {
            "date": oof["date"],
            "code": oof["code"],
            **{c: oof[c].astype(np.float32) for c in CLEAN_BASE_MODELS},
            "gbdt_clean_open": clean_open.astype(np.float32),
            "gbdt_clean_szneut": clean_sz.astype(np.float32),
            "source": "oof_14fold",
        }
    )

    sig_path = v2_cache_dir / "v2_live_signals.parquet"
    max_oof_dt = out_oof["date"].max()
    if sig_path.is_file():
        existing = pd.read_parquet(sig_path)
        if not existing.empty and "date" in existing.columns and "source" in existing.columns:
            existing["date"] = pd.to_datetime(existing["date"]).dt.tz_localize(None)
            live_tail = existing[(existing["source"] == "live_fold") & (existing["date"] > max_oof_dt)]
            if not live_tail.empty and set(SIGNAL_PARQUET_COLS).issubset(live_tail.columns):
                out_oof = pd.concat([out_oof, live_tail[list(SIGNAL_PARQUET_COLS)]], ignore_index=True)

    out_oof = out_oof.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
    _atomic_write_parquet(sig_path, out_oof)

    sig_meta = {
        "schema_version": SCHEMA_VERSION,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "signals_path": str(sig_path),
        "rows": int(len(out_oof)),
        "unique_dates": int(out_oof["date"].nunique()),
        "min_date": str(out_oof["date"].min().date()),
        "max_date": str(out_oof["date"].max().date()),
        "oof_max_date": str(max_oof_dt.date()),
        "source_counts": out_oof["source"].value_counts().to_dict(),
        "columns": list(out_oof.columns),
    }
    _atomic_write_json(v2_cache_dir / "v2_live_signals_meta.json", sig_meta)
    print(
        f"[export_v2_live] Bootstrapped {sig_path} | rows={len(out_oof):,} | "
        f"dates={sig_meta['min_date']}..{sig_meta['max_date']}",
        flush=True,
    )
    return sig_path


def _upsert_live_signal_rows(
    v2_cache_dir: Path,
    new_rows: pd.DataFrame,
    target_dt: pd.Timestamp | None = None,
    *,
    allow_overwrite_live: bool = False,
) -> Path:
    """Atomically append new dates of `new_rows` into `v2_live_signals.parquet` (Append-Only: preserves OOS & frozen live history)."""
    sig_path = v2_cache_dir / "v2_live_signals.parquet"
    oof_path = v2_cache_dir / "pred_gbdt_oof.parquet"
    if not sig_path.is_file() and oof_path.is_file():
        bootstrap_v2_live_signals(v2_cache_dir=v2_cache_dir, oof_path=oof_path)

    add_df = new_rows[list(SIGNAL_PARQUET_COLS)].copy()
    add_df["date"] = pd.to_datetime(add_df["date"]).dt.tz_localize(None)

    if sig_path.is_file():
        cur = pd.read_parquet(sig_path)
        cur["date"] = pd.to_datetime(cur["date"]).dt.tz_localize(None)
        oof_dates = cur.loc[cur["source"] == "oof_14fold", "date"]
        if len(oof_dates) > 0:
            max_oof_dt = oof_dates.max()
            # Preserve audited 14-fold OOS history untouched for historical dates <= max_oof_dt
            add_df = add_df[add_df["date"] > max_oof_dt]
            if add_df.empty:
                return sig_path
        if allow_overwrite_live:
            upsert_dts = set(add_df["date"].unique())
            cur = cur[~cur["date"].isin(upsert_dts)]
            merged = pd.concat([cur, add_df], ignore_index=True)
        else:
            # Append-Only: freeze existing live_fold dates so retrains never rewrite past live signals
            frozen_live_dts = set(cur.loc[cur["source"] == "live_fold", "date"].unique())
            add_df = add_df[~add_df["date"].isin(frozen_live_dts)]
            if add_df.empty:
                return sig_path
            merged = pd.concat([cur, add_df], ignore_index=True)
    else:
        merged = add_df

    merged = merged.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
    _atomic_write_parquet(sig_path, merged)
    sig_meta = {
        "schema_version": SCHEMA_VERSION,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "signals_path": str(sig_path),
        "rows": int(len(merged)),
        "unique_dates": int(merged["date"].nunique()),
        "min_date": str(merged["date"].min().date()),
        "max_date": str(merged["date"].max().date()),
        "source_counts": merged["source"].value_counts().to_dict(),
        "columns": list(merged.columns),
    }
    _atomic_write_json(v2_cache_dir / "v2_live_signals_meta.json", sig_meta)
    return sig_path


# ---------------------------------------------------------------------------
# Mode 3: Daily CPU Inference & Atomic Picks Export (< 5s)
# ---------------------------------------------------------------------------
def _load_live_models(models_dir: Path) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    """Load and strictly verify all 12 boosters + `v2_live_meta.json`. NEVER silently degrades."""
    models_dir = Path(models_dir).expanduser()
    meta_path = models_dir / "v2_live_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"SmallCap V2 live model metadata missing: {meta_path}. "
            "Refusing silent degradation to V1 — run `small_cap_v2/retrain_v2.sh` on GPU first."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feat_cols = meta.get("feature_cols")
    if not isinstance(feat_cols, list) or len(feat_cols) != 42:
        raise ValueError(f"Corrupt v2_live_meta.json: expected 42 feature_cols, got {feat_cols}")

    model_files = meta.get("model_files")
    if not isinstance(model_files, dict):
        raise ValueError("Corrupt v2_live_meta.json: missing model_files mapping")

    loaded: dict[str, list[Any]] = {}
    for mname in CLEAN_BASE_MODELS:
        fnames = model_files.get(mname)
        if not isinstance(fnames, list) or not fnames:
            raise ValueError(f"Corrupt v2_live_meta.json: missing files for model '{mname}'")
        boosters: list[Any] = []
        for fn in fnames:
            fp = models_dir / fn
            if not fp.is_file():
                raise FileNotFoundError(f"Missing SmallCap V2 model weight file: {fp}")
            if mname.startswith("lgb_"):
                boosters.append(lgb.Booster(model_file=str(fp)))
            else:
                cb = CatBoostRegressor()
                cb.load_model(str(fp))
                boosters.append(cb)
        loaded[mname] = boosters
    return loaded, meta


def _load_stock_names_local(names_path: Path) -> dict[str, str]:
    if names_path.is_file():
        try:
            data = json.loads(names_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k).upper(): str(v).strip() for k, v in data.items() if v}
        except Exception:
            pass
    return {}


def generate_v2_picks(
    *,
    target_date: str | None = None,
    skip_fetch: bool = True,
    update_data: bool = False,
    raw_cache_dir: Path = DEFAULT_RAW_CACHE_DIR,
    v2_cache_dir: Path = DEFAULT_V2_CACHE_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    out_dir: Path = DEFAULT_PICKS_DIR,
    mirror_main: bool = False,
    main_out_dir: Path = MAIN_PICKS_DIR,
    min_universe_rows: int = 100,
    allow_insample: bool = False,
) -> Path:
    """Run fast local CPU daily inference and atomically emit `v2_picks_YYYY-MM-DD.{csv,meta.json}`."""
    t0 = time.time()
    raw_cache_dir = Path(raw_cache_dir).expanduser()
    v2_cache_dir = Path(v2_cache_dir).expanduser()
    models_dir = Path(models_dir).expanduser()
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Hard model integrity check BEFORE doing any work (refuses silent degradation!)
    loaded_models, model_meta = _load_live_models(models_dir)
    feat_cols: list[str] = list(model_meta["feature_cols"])

    # 2. Optional cn_data_hub panel update
    update_info: dict[str, Any] = {"skipped": bool(skip_fetch and not update_data)}
    if update_data and not skip_fetch:
        from cn_data_hub.pipelines.micro_panels import update_micro_panels

        update_info = update_micro_panels(
            target_date=target_date,
            cache_dir=raw_cache_dir,
            v2_cache_dir=v2_cache_dir,
        )

    # 3. Load panels & exec_aux_panels
    pdir = raw_cache_dir / "panels"
    aux_dir = v2_cache_dir / "exec_aux_panels"
    req_panels = [
        "adj_close", "raw_open", "raw_high", "raw_low", "raw_close",
        "circ_mv", "amount_yuan", "vol_shares", "turn_pct",
        "is_st", "listed_days", "limit_up", "limit_down",
    ]
    panels: dict[str, pd.DataFrame] = {}
    for name in req_panels:
        fp = pdir / f"{name}.parquet"
        if not fp.is_file():
            raise FileNotFoundError(f"Required panel missing: {fp}")
        df_p = pd.read_parquet(fp)
        df_p.index = pd.to_datetime(df_p.index).tz_localize(None)
        panels[name] = df_p

    cal = pd.DatetimeIndex(panels["adj_close"].index).sort_values()
    codes = panels["adj_close"].columns
    if len(cal) == 0:
        raise RuntimeError(f"Empty calendar in {pdir}")

    if target_date:
        req_ts = pd.Timestamp(target_date)
        valid_cal = cal[cal <= req_ts]
        if len(valid_cal) == 0:
            raise ValueError(f"No trading dates <= {target_date} in {pdir}")
        target_dt = valid_cal[-1]
    else:
        target_dt = cal[-1]
    date_str = target_dt.strftime("%Y-%m-%d")

    # Prefer exact_pit_fin_risk from exec_aux_panels; track degraded flag whenever falling back to legacy pit_fin_risk
    degraded_reasons: list[str] = []
    exact_fin_p = aux_dir / "exact_pit_fin_risk.parquet"
    if exact_fin_p.is_file():
        fin_risk_df = pd.read_parquet(exact_fin_p)
        fin_risk_df.index = pd.to_datetime(fin_risk_df.index).tz_localize(None)
        missing_dts = cal.difference(fin_risk_df.index)
        missing_cols = pd.Index(codes).difference(fin_risk_df.columns)
        aligned_pfr = fin_risk_df.reindex(index=cal, columns=codes, fill_value=False).eq(True).astype(bool)
        if len(missing_dts) > 0 or len(missing_cols) > 0:
            if target_dt in missing_dts:
                degraded_reasons.append(f"exact_pit_fin_risk_missing_target_date:{date_str}")
            elif len(missing_cols) > 0:
                degraded_reasons.append(f"exact_pit_fin_risk_missing_cols:{len(missing_cols)}")
            fb_pfr = pd.read_parquet(pdir / "pit_fin_risk.parquet")
            fb_pfr.index = pd.to_datetime(fb_pfr.index).tz_localize(None)
            fb_pfr = fb_pfr.reindex(index=cal, columns=codes, fill_value=False).eq(True).astype(bool)
            if len(missing_dts) > 0:
                aligned_pfr.loc[missing_dts] = fb_pfr.loc[missing_dts]
            if len(missing_cols) > 0:
                aligned_pfr[missing_cols] = fb_pfr[missing_cols]
        pit_fin_risk = aligned_pfr.astype(bool)
    else:
        degraded_reasons.append("missing_exact_pit_fin_risk:fallback_to_v1_pit_fin_risk")
        fb_pfr = pd.read_parquet(pdir / "pit_fin_risk.parquet")
        fb_pfr.index = pd.to_datetime(fb_pfr.index).tz_localize(None)
        pit_fin_risk = fb_pfr.reindex(index=cal, columns=codes, fill_value=False).eq(True).astype(bool)

    # Optional fallback PIT panels (for synthetic tests without yjbb/ and for CSV pit_pb/pit_roe display)
    pit_bps = pd.read_parquet(pdir / "pit_bps.parquet") if (pdir / "pit_bps.parquet").is_file() else None
    pit_ann_rev = pd.read_parquet(pdir / "pit_ann_rev.parquet") if (pdir / "pit_ann_rev.parquet").is_file() else None
    pit_roe = pd.read_parquet(pdir / "pit_roe.parquet") if (pdir / "pit_roe.parquet").is_file() else None
    for opt_df in (pit_bps, pit_ann_rev, pit_roe):
        if opt_df is not None:
            opt_df.index = pd.to_datetime(opt_df.index).tz_localize(None)

    names_map = _load_stock_names_local(raw_cache_dir.parent / NAMES_FILENAME)

    # 4. Compute elig_safe, Bot400, Bot800, Bot1500, in_train2000 & SlowMA60/120 regime
    eff_is_st = panels["is_st"].fillna(False).astype(bool).copy()
    if target_dt == cal[-1] and names_map:
        live_st = pd.Series([is_st_name(names_map.get(c)) for c in codes], index=codes, dtype=bool)
        eff_is_st.loc[target_dt] = eff_is_st.loc[target_dt] | live_st

    amt = panels["amount_yuan"]
    rc = panels["raw_close"]
    ac = panels["adj_close"]
    mv = panels["circ_mv"]
    ldays = panels["listed_days"]
    amt_med20 = amt.rolling(20, min_periods=5).median()

    base_elig = (amt > 0) & (~eff_is_st) & (ldays >= 60) & mv.notna() & ac.notna()
    elig_safe = (
        (amt > 0)
        & (~eff_is_st)
        & (ldays >= 1095)
        & (rc >= 2.0)
        & (amt_med20 >= 2e7)
        & (~pit_fin_risk)
        & mv.notna()
        & ac.notna()
    )
    mv_rk_safe = mv.where(elig_safe).rank(axis=1, ascending=True, method="first")
    pool_bot400 = elig_safe & (mv_rk_safe <= 400)

    # Exact SlowMA60/120 regime (parity with backtest_engine.overlay_legacy_slow_ma)
    regime_df = compute_slow_ma_regime(ac, pool_bot400)
    reg_row = regime_df.loc[target_dt]
    target_exp = round(float(reg_row["target_exposure"]), 4)
    def_target_exp = round(float(reg_row["def_target_exposure"]), 4)
    regime_label = "bull" if target_exp >= 0.99 else ("neutral" if target_exp >= 0.50 else "bear")

    # 5-6. Helper to score any single trading date inside its causal in_train2000 universe
    yjbb_dir = raw_cache_dir / "yjbb"
    yjbb_dir_opt = yjbb_dir if yjbb_dir.is_dir() else None

    def _infer_signal_for_date(dt_ts: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
        dt_label = dt_ts.strftime("%Y-%m-%d")
        if not allow_insample:
            splits_meta = model_meta.get("splits") or {}
            min_live_raw = splits_meta.get("live_start") or splits_meta.get("first_valid_live_score_date")
            if min_live_raw:
                min_live_ts = pd.Timestamp(min_live_raw).tz_localize(None)
                if dt_ts < min_live_ts:
                    raise ValueError(
                        f"Anti-backfill hard guard blocked SmallCap V2 live inference on {dt_label} "
                        f"(< model live_start={min_live_ts.strftime('%Y-%m-%d')})"
                    )
        b_row = base_elig.loc[dt_ts]
        s_row = elig_safe.loc[dt_ts]
        m_row = mv.loc[dt_ts]
        m_rk_base = m_row.where(b_row).rank(ascending=True, method="first")
        m_rk_safe = mv_rk_safe.loc[dt_ts]
        in_b1500 = s_row & (m_rk_safe <= 1500)
        in_t2000 = b_row & ((m_rk_base <= 2000) | in_b1500)
        t2000_codes = in_t2000[in_t2000].index
        if len(t2000_codes) < min_universe_rows:
            raise RuntimeError(
                f"Insufficient in_train2000 coverage on {dt_label}: {len(t2000_codes)} < {min_universe_rows}"
            )
        f_df = compute_base42_features_for_date(
            adj_close=ac,
            raw_open=panels["raw_open"],
            raw_high=panels["raw_high"],
            raw_low=panels["raw_low"],
            raw_close=rc,
            circ_mv=mv,
            amount_yuan=amt,
            vol_shares=panels["vol_shares"],
            turn_pct=panels["turn_pct"],
            target_dt=dt_ts,
            pit_bps=pit_bps,
            pit_ann_rev=pit_ann_rev,
            pit_roe=pit_roe,
            yjbb_dir=yjbb_dir_opt,
        )
        x_mat = f_df.loc[t2000_codes, feat_cols].to_numpy(dtype=np.float32, copy=True)
        d_ns = np.full(len(t2000_codes), dt_ts.value, dtype=np.int64)
        rank_normalize_matrix_per_date(x_mat, pd.DatetimeIndex(d_ns), inplace=True)

        fin_frac = float(np.mean(np.isfinite(x_mat).any(axis=0)))
        if fin_frac < 0.80:
            raise RuntimeError(f"Feature coverage check failed on {dt_label}: only {fin_frac:.1%} cols finite!")

        p_map: dict[str, np.ndarray] = {}
        for mname in CLEAN_BASE_MODELS:
            boosters = loaded_models[mname]
            p_acc = np.zeros(len(t2000_codes), dtype=np.float64)
            for b in boosters:
                p_acc += np.asarray(b.predict(x_mat), dtype=np.float64) / float(len(boosters))
            if not np.isfinite(p_acc).all():
                raise RuntimeError(f"Non-finite predictions produced by {mname} on {dt_label}!")
            p_map[mname] = p_acc

        c_open, c_sz = compute_clean_blends(d_ns, p_map)
        s_df = pd.DataFrame(
            {
                "date": dt_ts,
                "code": t2000_codes.astype(str),
                **{m: p_map[m].astype(np.float32) for m in CLEAN_BASE_MODELS},
                "gbdt_clean_open": c_open.astype(np.float32),
                "gbdt_clean_szneut": c_sz.astype(np.float32),
                "source": "live_fold",
            }
        )
        return s_df, f_df

    # Target-date masks
    base_row = base_elig.loc[target_dt]
    safe_row = elig_safe.loc[target_dt]
    mv_row = mv.loc[target_dt]
    mv_rk_base_row = mv_row.where(base_row).rank(ascending=True, method="first")
    mv_rk_safe_row = mv_rk_safe.loc[target_dt]

    in_bot400_row = safe_row & (mv_rk_safe_row <= 400)
    in_bot800_row = safe_row & (mv_rk_safe_row <= 800)
    in_bot1500_row = safe_row & (mv_rk_safe_row <= 1500)
    in_train2000_row = base_row & ((mv_rk_base_row <= 2000) | in_bot1500_row)
    train2000_codes = in_train2000_row[in_train2000_row].index

    sig_df, feat_df = _infer_signal_for_date(target_dt)

    # Backfill any missing intermediate trading dates between existing v2_live_signals.parquet and target_dt
    sig_frames_to_upsert: list[pd.DataFrame] = []
    sig_path_probe = v2_cache_dir / "v2_live_signals.parquet"
    oof_path_probe = v2_cache_dir / "pred_gbdt_oof.parquet"
    if not sig_path_probe.is_file() and oof_path_probe.is_file():
        bootstrap_v2_live_signals(v2_cache_dir=v2_cache_dir, oof_path=oof_path_probe)
    if sig_path_probe.is_file():
        try:
            existing_meta_df = pd.read_parquet(sig_path_probe, columns=["date", "source"])
            if not existing_meta_df.empty:
                ex_dts = pd.to_datetime(existing_meta_df["date"]).dt.tz_localize(None)
                ex_dt_set = set(ex_dts.unique())
                max_ex_dt = ex_dts.max()
                oof_sub = ex_dts[existing_meta_df["source"] == "oof_14fold"]
                max_oof_dt = oof_sub.max() if len(oof_sub) > 0 else None
                if max_ex_dt < target_dt:
                    missing_mid_dts = [
                        d for d in cal
                        if max_ex_dt < d < target_dt
                        and d not in ex_dt_set
                        and (max_oof_dt is None or d > max_oof_dt)
                    ]
                    for mid_dt in missing_mid_dts:
                        try:
                            mid_sig_df, _ = _infer_signal_for_date(mid_dt)
                            sig_frames_to_upsert.append(mid_sig_df)
                        except Exception as mid_exc:
                            print(
                                f"[export_v2_live][警告] 补算缺失中间交易日 {mid_dt.date()} 信号失败：{mid_exc}",
                                file=sys.stderr,
                                flush=True,
                            )
        except Exception as probe_exc:
            print(
                f"[export_v2_live][警告] 读取已有 v2_live_signals.parquet 检测缺失日失败：{probe_exc}",
                file=sys.stderr,
                flush=True,
            )
    sig_frames_to_upsert.append(sig_df)
    sig_df_all = pd.concat(sig_frames_to_upsert, ignore_index=True)

    # 7. Build Bot800 picks table: MineSweep 25% on gbdt_clean_open + Size rank (`v2_rank`)
    bot800_codes = mv_rk_safe_row[in_bot800_row].sort_values().index.tolist()
    if not bot800_codes:
        raise RuntimeError(f"Empty Bot800 pool on {date_str}!")

    sig_indexed = sig_df.set_index("code")
    open_bot800 = sig_indexed.loc[bot800_codes, "gbdt_clean_open"].astype(np.float64)
    v2_open_pct = open_bot800.rank(pct=True, method="average")
    is_mine_25 = v2_open_pct <= 0.25

    # v2_rank: 1..M among non-mine Bot800 sorted ascending by circ_mv (bot800_codes is already sorted by circ_mv!)
    v2_rank_map: dict[str, int | None] = {}
    rk_cur = 0
    for c in bot800_codes:
        if bool(is_mine_25.loc[c]):
            v2_rank_map[c] = None
        else:
            rk_cur += 1
            v2_rank_map[c] = rk_cur

    rc_row = rc.loc[target_dt]
    amt_row = amt.loc[target_dt]
    amt_med20_row = amt_med20.loc[target_dt]
    lu_row = panels["limit_up"].loc[target_dt]
    ld_row = panels["limit_down"].loc[target_dt]
    turn20_row = feat_df["turn_20"]
    vol20_row = feat_df["vol_20"]
    pb_row = (1.0 / feat_df["pit_bp"].where(feat_df["pit_bp"] > 1e-4)).clip(0.0, 100.0)
    roe_pct_row = feat_df["pit_roe_val"] * 100.0

    rows: list[dict[str, Any]] = []
    for mv_rk_i, code in enumerate(bot800_codes, start=1):
        board = "主板" if code.startswith(("SH60", "SZ00")) else ("创业板" if code.startswith("SZ30") else "科创板")
        is_susp = pd.isna(rc_row.loc[code]) or pd.isna(amt_row.loc[code]) or float(amt_row.loc[code]) <= 0.0
        if is_susp:
            limit_flag = "停牌"
        elif bool(lu_row.loc[code]):
            limit_flag = "涨停"
        elif bool(ld_row.loc[code]):
            limit_flag = "跌停"
        else:
            limit_flag = ""

        srow = sig_indexed.loc[code]
        rows.append(
            {
                "code": code,
                "name": names_map.get(code, code),
                "board": board,
                "raw_close": _safe_round(rc_row.loc[code], 2),
                "circ_mv_yi": _safe_round(float(mv_row.loc[code]) / 1e8, 2),
                "amt_med20_wan": _safe_round(float(amt_med20_row.loc[code]) / 1e4, 1),
                "turn_20d": _safe_round(turn20_row.loc[code], 2),
                "vol_20d": _safe_round(float(vol20_row.loc[code]) * 100.0, 2) if pd.notna(vol20_row.loc[code]) else None,
                "pit_pb": _safe_round(pb_row.loc[code], 2),
                "pit_roe": _safe_round(roe_pct_row.loc[code], 2),
                "mv_rank": mv_rk_i,
                "in_bot400": bool(in_bot400_row.loc[code]),
                "in_bot800": True,
                "in_main_chinext": bool(code.startswith(("SH60", "SZ00", "SZ30"))),
                "score_lgb_open_1d": round(float(srow["lgb_open_1d"]), 5),
                "score_lgb_open_3d": round(float(srow["lgb_open_3d"]), 5),
                "score_lgb_open_5d": round(float(srow["lgb_open_5d"]), 5),
                "score_lgb_szneut_3d": round(float(srow["lgb_szneut_3d"]), 5),
                "score_cat_open_3d": round(float(srow["cat_open_3d"]), 5),
                "score_cat_szneut_3d": round(float(srow["cat_szneut_3d"]), 5),
                "score_gbdt_clean_open": round(float(srow["gbdt_clean_open"]), 5),
                "score_gbdt_clean_szneut": round(float(srow["gbdt_clean_szneut"]), 5),
                "v2_open_pct": round(float(v2_open_pct.loc[code]), 4),
                "is_v2_mine_25": bool(is_mine_25.loc[code]),
                "v2_rank": v2_rank_map[code],
                "limit_flag": limit_flag,
            }
        )

    df_out = pd.DataFrame(rows)
    top20_codes = [r["code"] for r in rows if r["v2_rank"] is not None][:20]

    # 8. Atomically write v2_picks_YYYY-MM-DD.{csv,meta.json} & upsert v2_live_signals.parquet
    csv_path = out_dir / f"v2_picks_{date_str}.csv"
    meta_path = out_dir / f"v2_picks_{date_str}.meta.json"
    _atomic_write_csv(csv_path, df_out)

    meta_out: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "version": "v2",
        "degraded": bool(degraded_reasons),
        "degraded_reasons": degraded_reasons,
        "date": date_str,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "execution_timing": "next_open",
        "rebalance_time": "09:35",
        "pool_size": 800,
        "pool_count": int(len(df_out)),
        "bot400_count": int(in_bot400_row.sum()),
        "in_train2000_count": int(len(train2000_codes)),
        "non_mine_count": int(rk_cur),
        "mine_drop_pct": 0.25,
        "regime": regime_label,
        "ew_close": _safe_round(reg_row["micro_ew"], 4),
        "ma60": _safe_round(reg_row["ma60"], 4),
        "ma120": _safe_round(reg_row["ma120"], 4),
        "regime_raw_exposure": _safe_round(reg_row["raw_exposure"], 2),
        "regime_rebal_freq": 5,
        "target_exposure": target_exp,
        "def_target_exposure": def_target_exp,
        "defensive_mode": "csi300_v3v1_k20",
        "top20_codes": top20_codes,
        "model_meta": {
            "trained_at_utc": model_meta.get("trained_at_utc"),
            "feature_hash": model_meta.get("feature_hash"),
            "splits": model_meta.get("splits"),
            "valid_rank_ic": model_meta.get("valid_rank_ic"),
        },
        "update_info": update_info,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    _atomic_write_json(meta_path, meta_out)

    sig_path = _upsert_live_signal_rows(v2_cache_dir, sig_df_all, target_dt)

    if mirror_main:
        _mirror_files([csv_path, meta_path], main_out_dir)

    print(
        f"[export_v2_live] Saved {csv_path.name} ({len(df_out)} Bot800 / {rk_cur} non-mine) | "
        f"regime={regime_label} (micro={int(target_exp * 100)}%, def={int(def_target_exp * 100)}%) | "
        f"signals={sig_path.name} ({time.time() - t0:.2f}s)",
        flush=True,
    )
    return csv_path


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


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not (args.train_live_fold or args.bootstrap_signals or args.infer):
        parser.error("Specify at least one mode: --train-live-fold, --bootstrap-signals, or --infer")

    if args.train_live_fold:
        train_live_fold(
            data_dir=args.data_dir,
            models_dir=args.models_dir,
            live_start=args.live_start,
            n_jobs=args.n_jobs,
            use_gpu=args.use_gpu,
            allow_cpu=args.allow_cpu,
            min_valid_ic=args.min_valid_ic,
            smoke=args.smoke,
        )

    if args.bootstrap_signals:
        bootstrap_v2_live_signals(v2_cache_dir=args.data_dir)

    if args.infer:
        generate_v2_picks(
            target_date=args.date,
            skip_fetch=args.skip_fetch or (not args.update_data),
            update_data=args.update_data,
            raw_cache_dir=args.raw_cache_dir,
            v2_cache_dir=args.data_dir,
            models_dir=args.models_dir,
            out_dir=args.out_dir,
            mirror_main=args.mirror_main,
        )


if __name__ == "__main__":
    main()
