"""14-Fold Expanding Walk-Forward SmallCap V2 GBDT Suite (Standalone / Colab-Ready).

100% standalone — imports ONLY Python stdlib, numpy, pandas, pyarrow, scipy, lightgbm, catboost.
ZERO qlib or local-package imports so this file can be uploaded and executed standalone on Colab A100/CPU.

Pipeline overview:
  1. Loads `small_cap_v2_dataset.parquet` (+ optional `small_cap_v2_meta.json`) from `--data-dir`.
  2. Filters to `in_train2000` (if column present) and enforces strict NON_FEATURE exclusion guard
     (matching Spec Section 2: preserves all 16 `pit_*` fundamental features while strictly excluding
     `pit_fin_risk`, `pit_notice_date`, `pit_report_date`, all `y_*` targets, masks, raw/adj prices, etc.).
  3. Computes strict per-date cross-sectional percentile rank normalization in `(0, 1]` independently
     per date inside `in_train2000` (zero cross-date leakage; preserves NaN for native tree splits).
  4. Builds strict 14-fold expanding walk-forward splits (`2020H1`..`2026H2`) with hard assertions
     enforcing >= 15 trading days AND >= 22 calendar days strictly between `max(train)` & `min(valid)`
     and between `max(valid)` & `min(test)` — verified both on calendar spec and on actual non-NaN rows.
  5. Runs strict IS-only (`2020-2022`, Folds 1..6) feature ablation (`Base42` vs `Full105`) on
     `lgb_open_3d` and `lgb_szneut_3d` (unless `--skip-ablation` is set).
  6. Trains all 7 models across the 14 folds with per-fold resumable checkpointing:
       - lgb_open_1d   : LightGBM Huber on cs_demean(y_1d_open), 2 seeds, cs_ic early stopping
       - lgb_open_3d   : LightGBM Huber on cs_demean(y_3d_open), 2 seeds, cs_ic early stopping
       - lgb_open_5d   : LightGBM Huber on cs_demean(y_5d_open), 2 seeds, cs_ic early stopping
       - lgb_szneut_3d : LightGBM Huber on y_3d_open_szneut, 2 seeds, cs_ic early stopping
       - lgb_rank_3d   : LightGBM LambdaRank with Top-Tail relevance grades 0..5, eval_at=[20, 50],
                         on y_3d_open_soft, 2 seeds
       - cat_open_3d   : CatBoost RMSE on cs_z(y_3d_open), GPU if --use-gpu & CUDA available else CPU
       - cat_szneut_3d : CatBoost RMSE on cs_z(y_3d_open_szneut), GPU if --use-gpu & CUDA available else CPU
     Plus fixed per-date z-score blends within `in_train2000`:
       - gbdt_open_blend   = mean z-score of (lgb_open_1d, lgb_open_3d, lgb_open_5d, lgb_rank_3d, cat_open_3d)
       - gbdt_szneut_blend = mean z-score of (lgb_szneut_3d, lgb_rank_3d, cat_szneut_3d)
  7. Computes comprehensive IC/ICIR and decile monotonicity diagnostics (`D1..D10` + `Top5%`)
     inside `in_bot400`, `in_bot800`, and `in_bot1500` for IS (`2020-2022`) & OOS (`2023-2026`).
  8. Atomically writes `pred_gbdt_oof.parquet` and `gbdt_metrics.json` to `--out-dir`.

Usage (Colab A100):
    pip install -q lightgbm catboost pyarrow scipy
    python train_gbdt.py --data-dir /content/small_cap_v2_data --out-dir /content/small_cap_v2_out --n-jobs 8 --use-gpu
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
import warnings
from dataclasses import asdict, dataclass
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
import pyarrow as pa  # noqa: F401 - explicit contract import for parquet I/O
from catboost import CatBoostRegressor
from catboost.utils import get_gpu_device_count
from scipy.stats import rankdata, spearmanr

SCHEMA_VERSION = "small_cap_v2_gbdt_v1"
DEFAULT_DATA_DIR = Path("~/.qlib/small_cap_v2_cache").expanduser()

# Strict purge gap constants (Spec Section 3)
MIN_STRICT_TD_BETWEEN = 15
TARGET_STRICT_TD_BETWEEN = 16
MIN_PURGE_CAL_DAYS = 22

# 14 semi-annual folds: (fold_id, name, target_valid_trading_days, test_start, test_end)
NOMINAL_TEST_WINDOWS: list[tuple[int, str, int, str, str]] = [
    (1, "2020H1", 40, "2020-01-01", "2020-06-30"),
    (2, "2020H2", 50, "2020-07-01", "2020-12-31"),
    (3, "2021H1", 105, "2021-01-01", "2021-06-30"),
    (4, "2021H2", 105, "2021-07-01", "2021-12-31"),
    (5, "2022H1", 105, "2022-01-01", "2022-06-30"),
    (6, "2022H2", 105, "2022-07-01", "2022-12-31"),
    (7, "2023H1", 105, "2023-01-01", "2023-06-30"),
    (8, "2023H2", 105, "2023-07-01", "2023-12-31"),
    (9, "2024H1", 105, "2024-01-01", "2024-06-30"),
    (10, "2024H2", 105, "2024-07-01", "2024-12-31"),
    (11, "2025H1", 105, "2025-01-01", "2025-06-30"),
    (12, "2025H2", 105, "2025-07-01", "2025-12-31"),
    (13, "2026H1", 105, "2026-01-01", "2026-06-30"),
    (14, "2026H2", 105, "2026-07-01", "2026-12-31"),
]

IS_FOLD_IDS = {1, 2, 3, 4, 5, 6}  # 2020-2022 IS
OOS_FOLD_IDS = {7, 8, 9, 10, 11, 12, 13, 14}  # 2023-2026 Pure OOS

BASE_MODEL_COLS = [
    "lgb_open_1d",
    "lgb_open_3d",
    "lgb_open_5d",
    "lgb_szneut_3d",
    "lgb_rank_3d",
    "cat_open_3d",
    "cat_szneut_3d",
]
BLEND_MODEL_COLS = [
    "gbdt_open_blend",
    "gbdt_szneut_blend",
]
ALL_PRED_COLS = BASE_MODEL_COLS + BLEND_MODEL_COLS

OPEN_BLEND_COMPONENTS = (
    "lgb_open_1d",
    "lgb_open_3d",
    "lgb_open_5d",
    "lgb_rank_3d",
    "cat_open_3d",
)
SZNEUT_BLEND_COMPONENTS = (
    "lgb_szneut_3d",
    "lgb_rank_3d",
    "cat_szneut_3d",
)

# Strict NON_FEATURE guard matching Spec Section 2.
# NOTE: Do NOT put "pit_" in NON_FEATURE_PREFIXES because Spec Section 2 defines 16 valid
# PIT fundamental features (`pit_ep`, `pit_bp`, `pit_sp`, `pit_roe_val`, etc.). Only specific
# non-feature PIT metadata/flags (`pit_fin_risk`, `pit_notice_date`, `pit_report_date`) are blocked.
NON_FEATURE_PREFIXES: tuple[str, ...] = (
    "y_",
    "is_limit",
    "is_suspend",
    "limit_up",
    "limit_down",
    "in_bot",
    "in_train",
    "mv_rank",
    "elig_",
    "raw_",
    "adj_",
    "bench_",
    "fwd_",
    "ret_fwd",
    "label_",
    "target_",
    "next_",
    "pred_",
)

NON_FEATURE_EXACT: frozenset[str] = frozenset(
    {
        "date",
        "datetime",
        "code",
        "instrument",
        "symbol",
        "fold",
        "board",
        "industry_id",
        "industry",
        "sector",
        "sw_industry",
        "circ_mv",
        "amount_yuan",
        "vol_shares",
        "volume",
        "open",
        "high",
        "low",
        "close",
        "vwap",
        "factor",
        "float_shares",
        "listed_days",
        "is_st",
        "pit_fin_risk",
        "pit_notice_date",
        "pit_report_date",
        "ann_date",
        "report_date",
        "最新公告日期",
        "elig_safe",
        "base_elig",
        "tradable",
        "suspended",
        "is_suspended",
        "is_suspended_t1",
        "mv_rank_base",
        "mv_rank_safe",
        "in_bot400",
        "in_bot800",
        "in_bot1500",
        "in_train2000",
        "is_limit_up_t1_open",
        "is_limit_down_t1_open",
        "has_intraday",
        "intraday_bar_count",
    }
)

# Legacy V1 (~42 features) mapped to SmallCap V2 feature names for IS ablation (Base42 vs Full105)
BASE42_CANDIDATE_FEATURES: tuple[str, ...] = (
    # Price / momentum / volatility / MA / DD / HL (21)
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
    # Basic candlestick structure (4)
    "intraday_ret_1d",
    "hl_range_1d",
    "upper_shadow_1d",
    "lower_shadow_1d",
    # Liquidity, turnover, volume-price & size (11)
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
    # Distribution & correlation (3)
    "vol_ret_corr_20",
    "skew_20",
    "pos_days_20",
    # Basic legacy PIT fundamentals (3)
    "pit_roe_val",
    "pit_bp",
    "pit_sp",
)

# Top-Tail LambdaRank NDCG gains for grades 0..5 (2^g - 1 focuses gradient on Top-5% / Top-10%)
TOP_TAIL_LABEL_GAIN: list[int] = [0, 1, 3, 7, 15, 31]


@dataclass(frozen=True)
class FoldSpec:
    fold_id: int
    name: str
    train_start: str
    train_end: str
    valid_start: str
    valid_end: str
    test_start: str
    test_end: str
    train_valid_strict_td_gap: int
    valid_test_strict_td_gap: int
    train_valid_cal_gap: int
    valid_test_cal_gap: int
    train_trading_days: int
    valid_trading_days: int
    test_trading_days: int


def is_valid_feature_col(df: pd.DataFrame, col: str) -> bool:
    """Return True iff `col` is a numeric non-boolean feature passing the NON_FEATURE guard."""
    if col not in df.columns:
        return False
    if col in NON_FEATURE_EXACT or col.startswith(NON_FEATURE_PREFIXES):
        return False
    dtype = df[col].dtype
    if pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_datetime64_any_dtype(dtype):
        return False
    return bool(pd.api.types.is_numeric_dtype(dtype))


def extract_feature_sets(
    df: pd.DataFrame,
    meta: dict[str, Any] | None = None,
) -> tuple[list[str], list[str]]:
    """Resolve `(base42_features, full_features)` strictly filtered through NON_FEATURE guard."""
    meta_candidates: list[str] = []
    meta_base_candidates: list[str] = []

    if isinstance(meta, dict):
        # Support multiple plausible meta JSON layouts from build_dataset.py
        if isinstance(meta.get("feature_groups"), dict):
            for grp_cols in meta["feature_groups"].values():
                if isinstance(grp_cols, list):
                    meta_candidates.extend(str(c) for c in grp_cols)
        elif isinstance(meta.get("features"), dict):
            for grp_cols in meta["features"].values():
                if isinstance(grp_cols, list):
                    meta_candidates.extend(str(c) for c in grp_cols)
        elif isinstance(meta.get("feature_cols"), list):
            meta_candidates.extend(str(c) for c in meta["feature_cols"])
        elif isinstance(meta.get("features"), list):
            meta_candidates.extend(str(c) for c in meta["features"])
        elif isinstance(meta.get("schema"), dict) and isinstance(meta["schema"].get("feature_cols"), list):
            meta_candidates.extend(str(c) for c in meta["schema"]["feature_cols"])

        schema_obj = meta.get("schema") if isinstance(meta.get("schema"), dict) else {}
        for src in (meta, schema_obj):
            for key in ("legacy_base42_features", "base42_features", "legacy_features", "base_features"):
                if isinstance(src.get(key), list):
                    meta_base_candidates = [str(c) for c in src[key]]
                    break
            if meta_base_candidates:
                break

    if meta_candidates:
        seen: set[str] = set()
        full_feats = []
        for c in meta_candidates:
            if c not in seen and is_valid_feature_col(df, c):
                full_feats.append(c)
                seen.add(c)
        # Also include any valid numeric feature columns present in df not explicitly listed in meta
        for c in df.columns:
            if c not in seen and is_valid_feature_col(df, c):
                full_feats.append(c)
                seen.add(c)
    else:
        full_feats = [c for c in df.columns if is_valid_feature_col(df, c)]

    if not full_feats:
        raise ValueError("No valid feature columns discovered after NON_FEATURE filtering!")

    # Double-assert zero leakage of forbidden columns into full_feats
    for c in full_feats:
        assert c not in NON_FEATURE_EXACT and not c.startswith(NON_FEATURE_PREFIXES), (
            f"Forbidden non-feature column leaked into feature set: {c}"
        )

    full_set = set(full_feats)
    if meta_base_candidates:
        base_feats = [c for c in meta_base_candidates if c in full_set]
    else:
        base_feats = [c for c in BASE42_CANDIDATE_FEATURES if c in full_set]

    # Fallback for tiny synthetic datasets with custom column names (e.g., feat_0..feat_19)
    if len(base_feats) < min(4, len(full_feats)):
        half = max(1, len(full_feats) // 2)
        base_feats = full_feats[:half]

    return base_feats, full_feats


def _feature_list_hash(feats: list[str]) -> str:
    return hashlib.sha256("|".join(feats).encode("utf-8")).hexdigest()[:16]


def build_strict_14_folds(
    cal: pd.DatetimeIndex,
    *,
    allow_partial_years: bool = False,
) -> list[FoldSpec]:
    """Derive 14 expanding walk-forward folds on the actual trading calendar with strict purge gaps.

    Enforces:
      - `train_valid_strict_td_gap >= 15` trading days strictly between max(train) & min(valid)
      - `valid_test_strict_td_gap >= 15` trading days strictly between max(valid) & min(test)
      - `train_valid_cal_gap >= 22` calendar days AND `valid_test_cal_gap >= 22` calendar days
      - Expanding train window from `cal[0]`
      - Exact non-overlapping contiguous test coverage of `[2020-01-01, cal[-1]]` when full 14 folds
    """
    cal = pd.DatetimeIndex(sorted(pd.DatetimeIndex(cal).unique()))
    if len(cal) < 100:
        raise ValueError(f"Trading calendar too short ({len(cal)} days) to construct strict purged folds.")
    cal_map = {ts: i for i, ts in enumerate(cal)}
    train_first_ts = cal[0]

    windows = list(NOMINAL_TEST_WINDOWS)
    if len(cal) > 0 and cal[-1] > pd.Timestamp("2026-12-31"):
        next_fid = windows[-1][0] + 1
        for yr in range(2027, int(cal[-1].year) + 1):
            windows.append((next_fid, f"{yr}H1", 105, f"{yr}-01-01", f"{yr}-06-30"))
            next_fid += 1
            windows.append((next_fid, f"{yr}H2", 105, f"{yr}-07-01", f"{yr}-12-31"))
            next_fid += 1

    folds: list[FoldSpec] = []
    for fold_id, name, target_va_td, nom_te_s, nom_te_e in windows:
        te_dates = cal[(cal >= pd.Timestamp(nom_te_s)) & (cal <= pd.Timestamp(nom_te_e))]
        if len(te_dates) == 0:
            if allow_partial_years or fold_id > 14:
                continue
            raise ValueError(f"Fold {name}: no test trading dates in [{nom_te_s}, {nom_te_e}]")

        te_first_ts, te_last_ts = te_dates[0], te_dates[-1]
        te_first_idx = cal_map[te_first_ts]

        # Step 1: find va_last_idx enforcing >= TARGET_STRICT_TD_BETWEEN strict trading days
        # AND >= MIN_PURGE_CAL_DAYS calendar days before te_first_ts.
        va_last_idx = te_first_idx - (TARGET_STRICT_TD_BETWEEN + 1)
        while va_last_idx > 0 and (te_first_ts - cal[va_last_idx]).days < MIN_PURGE_CAL_DAYS:
            va_last_idx -= 1
        if va_last_idx <= 0:
            raise ValueError(f"Fold {name}: insufficient history before test_start={te_first_ts.date()}")
        va_last_ts = cal[va_last_idx]

        # Step 2: size valid window to `target_va_td` trading days (~40 for 2020H1, ~50 for 2020H2, ~105 for 2021H1+).
        va_first_idx = va_last_idx - target_va_td + 1
        if va_first_idx <= TARGET_STRICT_TD_BETWEEN + 10:
            raise ValueError(f"Fold {name}: insufficient pre-valid history (va_first_idx={va_first_idx})")
        va_first_ts = cal[va_first_idx]
        va_dates = cal[va_first_idx : va_last_idx + 1]

        # Step 3: find tr_last_idx enforcing >= TARGET_STRICT_TD_BETWEEN strict trading days
        # AND >= MIN_PURGE_CAL_DAYS calendar days before va_first_ts.
        tr_last_idx = va_first_idx - (TARGET_STRICT_TD_BETWEEN + 1)
        while tr_last_idx > 0 and (va_first_ts - cal[tr_last_idx]).days < MIN_PURGE_CAL_DAYS:
            tr_last_idx -= 1
        if tr_last_idx < 30:
            raise ValueError(f"Fold {name}: insufficient train trading days ({tr_last_idx + 1})")
        tr_last_ts = cal[tr_last_idx]
        tr_dates = cal[: tr_last_idx + 1]

        # Hard anti-leakage gap assertions
        tv_strict_td = va_first_idx - tr_last_idx - 1
        vt_strict_td = te_first_idx - va_last_idx - 1
        tv_cal = int((va_first_ts - tr_last_ts).days)
        vt_cal = int((te_first_ts - va_last_ts).days)

        assert tr_last_ts < va_first_ts <= va_last_ts < te_first_ts <= te_last_ts, (
            f"Fold {name}: split dates not strictly ordered"
        )
        assert tv_strict_td >= MIN_STRICT_TD_BETWEEN, (
            f"Fold {name}: train->valid strict trading-day gap {tv_strict_td} < {MIN_STRICT_TD_BETWEEN}"
        )
        assert vt_strict_td >= MIN_STRICT_TD_BETWEEN, (
            f"Fold {name}: valid->test strict trading-day gap {vt_strict_td} < {MIN_STRICT_TD_BETWEEN}"
        )
        assert tv_cal >= MIN_PURGE_CAL_DAYS, (
            f"Fold {name}: train->valid calendar gap {tv_cal} < {MIN_PURGE_CAL_DAYS}"
        )
        assert vt_cal >= MIN_PURGE_CAL_DAYS, (
            f"Fold {name}: valid->test calendar gap {vt_cal} < {MIN_PURGE_CAL_DAYS}"
        )
        assert len(tr_dates) >= 120 or allow_partial_years, (
            f"Fold {name}: too few train dates ({len(tr_dates)})"
        )
        assert len(va_dates) >= 30, f"Fold {name}: too few valid dates ({len(va_dates)})"

        folds.append(
            FoldSpec(
                fold_id=fold_id,
                name=name,
                train_start=str(train_first_ts.date()),
                train_end=str(tr_last_ts.date()),
                valid_start=str(va_first_ts.date()),
                valid_end=str(va_last_ts.date()),
                test_start=str(te_first_ts.date()),
                test_end=str(te_last_ts.date()),
                train_valid_strict_td_gap=int(tv_strict_td),
                valid_test_strict_td_gap=int(vt_strict_td),
                train_valid_cal_gap=tv_cal,
                valid_test_cal_gap=vt_cal,
                train_trading_days=int(len(tr_dates)),
                valid_trading_days=int(len(va_dates)),
                test_trading_days=int(len(te_dates)),
            )
        )

    if not folds:
        raise ValueError("No folds constructed from calendar!")

    oos_all: list[pd.Timestamp] = []
    for i, f in enumerate(folds):
        if i > 0:
            assert pd.Timestamp(folds[i - 1].test_end) < pd.Timestamp(f.test_start), (
                f"Overlapping test windows between {folds[i - 1].name} and {f.name}"
            )
        d = cal[(cal >= pd.Timestamp(f.test_start)) & (cal <= pd.Timestamp(f.test_end))]
        oos_all.extend(d.tolist())

    oos_idx = pd.DatetimeIndex(oos_all)
    assert not oos_idx.has_duplicates, "Duplicate dates found across fold test windows!"
    if not allow_partial_years:
        assert len(folds) >= 14, f"Expected >= 14 semi-annual folds, got {len(folds)}"
        expected = cal[(cal >= pd.Timestamp("2020-01-01")) & (cal <= cal[-1])]
        assert oos_idx.equals(expected), "14-fold test windows do not exactly cover [2020-01-01, cal[-1]]!"

    return folds


def assert_actual_split_gaps(
    tr_dts: pd.DatetimeIndex | np.ndarray,
    va_dts: pd.DatetimeIndex | np.ndarray,
    te_dts: pd.DatetimeIndex | np.ndarray,
    fold: FoldSpec,
    cal_map: dict[pd.Timestamp, int],
) -> dict[str, Any]:
    """Assert actual non-empty row timestamps strictly honor >=15 trading days and >=22 cal days."""
    tr_idx = pd.DatetimeIndex(tr_dts)
    va_idx = pd.DatetimeIndex(va_dts)
    te_idx = pd.DatetimeIndex(te_dts)

    assert len(tr_idx) > 0, f"{fold.name}: empty actual train dates"
    assert len(va_idx) > 0, f"{fold.name}: empty actual valid dates"
    assert len(te_idx) > 0, f"{fold.name}: empty actual test dates"

    tr_min, tr_max = tr_idx.min(), tr_idx.max()
    va_min, va_max = va_idx.min(), va_idx.max()
    te_min, te_max = te_idx.min(), te_idx.max()

    assert tr_max <= pd.Timestamp(fold.train_end), f"{fold.name}: train max {tr_max} > {fold.train_end}"
    assert va_min >= pd.Timestamp(fold.valid_start) and va_max <= pd.Timestamp(fold.valid_end), (
        f"{fold.name}: valid bounds [{va_min}, {va_max}] outside [{fold.valid_start}, {fold.valid_end}]"
    )
    assert te_min >= pd.Timestamp(fold.test_start) and te_max <= pd.Timestamp(fold.test_end), (
        f"{fold.name}: test bounds [{te_min}, {te_max}] outside [{fold.test_start}, {fold.test_end}]"
    )

    tv_td = cal_map[va_min] - cal_map[tr_max] - 1
    vt_td = cal_map[te_min] - cal_map[va_max] - 1
    tv_cal = int((va_min - tr_max).days)
    vt_cal = int((te_min - va_max).days)

    assert tv_td >= MIN_STRICT_TD_BETWEEN, (
        f"{fold.name}: actual train->valid strict td gap {tv_td} < {MIN_STRICT_TD_BETWEEN}"
    )
    assert vt_td >= MIN_STRICT_TD_BETWEEN, (
        f"{fold.name}: actual valid->test strict td gap {vt_td} < {MIN_STRICT_TD_BETWEEN}"
    )
    assert tv_cal >= MIN_PURGE_CAL_DAYS, (
        f"{fold.name}: actual train->valid cal gap {tv_cal} < {MIN_PURGE_CAL_DAYS}"
    )
    assert vt_cal >= MIN_PURGE_CAL_DAYS, (
        f"{fold.name}: actual valid->test cal gap {vt_cal} < {MIN_PURGE_CAL_DAYS}"
    )

    return {
        "actual_train_min": str(tr_min.date()),
        "actual_train_max": str(tr_max.date()),
        "actual_valid_min": str(va_min.date()),
        "actual_valid_max": str(va_max.date()),
        "actual_test_min": str(te_min.date()),
        "actual_test_max": str(te_max.date()),
        "actual_train_valid_strict_td": int(tv_td),
        "actual_valid_test_strict_td": int(vt_td),
        "actual_train_valid_cal_days": tv_cal,
        "actual_valid_test_cal_days": vt_cal,
    }


def _date_group_slices(dates_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return contiguous (starts, ends, inv_order) for dates_ns.

    If `dates_ns` is already non-decreasing, returns `inv_order=None` for zero-copy slicing.
    """
    n = len(dates_ns)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), None

    is_sorted = bool(np.all(dates_ns[:-1] <= dates_ns[1:]))
    if is_sorted:
        change = np.flatnonzero(dates_ns[1:] != dates_ns[:-1]) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [n]))
        return starts, ends, None

    order = np.argsort(dates_ns, kind="mergesort")
    sorted_d = dates_ns[order]
    change = np.flatnonzero(sorted_d[1:] != sorted_d[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))
    return starts, ends, order


def rank_normalize_matrix_per_date(
    X: np.ndarray,
    dates: np.ndarray | pd.DatetimeIndex,
    *,
    universe_mask: np.ndarray | None = None,
    inplace: bool = False,
) -> np.ndarray:
    """Strictly per-date cross-sectional percentile rank normalization in `(0, 1]`.

    Each date slice is ranked completely independently (zero cross-date leakage):
      - `+/-inf` values are converted to `np.nan` before ranking.
      - Ranks are computed strictly across rows with `universe_mask == True` on that date
        using `scipy.stats.rankdata(..., method='average', nan_policy='omit') / n_valid`.
      - Rows with `universe_mask == False` or originally non-finite entries receive `np.nan`.
    """
    out = X if inplace else np.array(X, dtype=np.float32, copy=True)
    if out.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got shape {out.shape}")
    if len(out) == 0:
        return out

    # Replace +/-inf with NaN without allocating a full float64 copy
    out[~np.isfinite(out)] = np.nan

    dates_ns = pd.DatetimeIndex(dates).asi8
    if len(dates_ns) != len(out):
        raise ValueError(f"dates length ({len(dates_ns)}) != X rows ({len(out)})")

    if universe_mask is not None:
        mask_arr = np.asarray(universe_mask, dtype=bool)
        if len(mask_arr) != len(out):
            raise ValueError(f"universe_mask length ({len(mask_arr)}) != X rows ({len(out)})")
    else:
        mask_arr = None

    starts, ends, order = _date_group_slices(dates_ns)
    if order is None:
        for s, e in zip(starts, ends):
            if mask_arr is None:
                blk = out[s:e]
                ranks = rankdata(blk, axis=0, method="average", nan_policy="omit")
                cnt = np.sum(np.isfinite(blk), axis=0, keepdims=True)
                out[s:e] = np.where(cnt > 0, ranks / np.maximum(cnt, 1), np.nan).astype(np.float32)
            else:
                m_slice = mask_arr[s:e]
                blk = np.full((e - s, out.shape[1]), np.nan, dtype=np.float32)
                if m_slice.any():
                    sub = out[s:e][m_slice]
                    ranks = rankdata(sub, axis=0, method="average", nan_policy="omit")
                    cnt = np.sum(np.isfinite(sub), axis=0, keepdims=True)
                    blk[m_slice] = np.where(cnt > 0, ranks / np.maximum(cnt, 1), np.nan).astype(np.float32)
                out[s:e] = blk
    else:
        work = out[order]
        m_work = mask_arr[order] if mask_arr is not None else None
        for s, e in zip(starts, ends):
            if m_work is None:
                blk = work[s:e]
                ranks = rankdata(blk, axis=0, method="average", nan_policy="omit")
                cnt = np.sum(np.isfinite(blk), axis=0, keepdims=True)
                work[s:e] = np.where(cnt > 0, ranks / np.maximum(cnt, 1), np.nan).astype(np.float32)
            else:
                m_slice = m_work[s:e]
                blk = np.full((e - s, work.shape[1]), np.nan, dtype=np.float32)
                if m_slice.any():
                    sub = work[s:e][m_slice]
                    ranks = rankdata(sub, axis=0, method="average", nan_policy="omit")
                    cnt = np.sum(np.isfinite(sub), axis=0, keepdims=True)
                    blk[m_slice] = np.where(cnt > 0, ranks / np.maximum(cnt, 1), np.nan).astype(np.float32)
                work[s:e] = blk
        out[order] = work

    return out


def rank_normalize_per_date_df(
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    date_col: str = "date",
    universe_mask_col: str | None = "in_train2000",
) -> pd.DataFrame:
    """DataFrame wrapper for strict per-date cross-sectional percentile rank normalization."""
    dates = df[date_col] if date_col in df.columns else df.index.get_level_values(0)
    mask = (
        df[universe_mask_col].to_numpy(dtype=bool)
        if (universe_mask_col is not None and universe_mask_col in df.columns)
        else None
    )
    X = df[feature_cols].to_numpy(dtype=np.float32, copy=True)
    X_norm = rank_normalize_matrix_per_date(X, dates, universe_mask=mask, inplace=True)
    return pd.DataFrame(X_norm, index=df.index, columns=feature_cols, dtype=np.float32)


def cs_demean_array(dates_ns: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Strictly per-date cross-sectional demean (preserves NaN; zero cross-date leakage)."""
    vals = np.asarray(values, dtype=np.float64)
    out = np.full_like(vals, np.nan, dtype=np.float64)
    starts, ends, order = _date_group_slices(dates_ns)

    if order is None:
        for s, e in zip(starts, ends):
            v = vals[s:e]
            fin = np.isfinite(v)
            if fin.any():
                out[s:e] = np.where(fin, v - np.mean(v[fin]), np.nan)
    else:
        v_ord = vals[order]
        o_ord = np.full_like(v_ord, np.nan)
        for s, e in zip(starts, ends):
            v = v_ord[s:e]
            fin = np.isfinite(v)
            if fin.any():
                o_ord[s:e] = np.where(fin, v - np.mean(v[fin]), np.nan)
        out[order] = o_ord
    return out


def cs_zscore_array(
    dates_ns: np.ndarray,
    values: np.ndarray,
    *,
    clip: float = 3.0,
    preserve_nan: bool = True,
) -> np.ndarray:
    """Strictly per-date cross-sectional z-score (ddof=1, clipped to [-clip, clip]).

    When `preserve_nan=True`, NaN inputs stay NaN while constant-std finite days map to 0.0.
    """
    vals = np.asarray(values, dtype=np.float64)
    out = np.full_like(vals, np.nan if preserve_nan else 0.0, dtype=np.float64)
    starts, ends, order = _date_group_slices(dates_ns)

    def _z_slice(v: np.ndarray) -> np.ndarray:
        fin = np.isfinite(v)
        n_fin = int(fin.sum())
        res = np.full_like(v, np.nan if preserve_nan else 0.0)
        if n_fin == 0:
            return res
        vf = v[fin]
        mu = float(np.mean(vf))
        sd = float(np.std(vf, ddof=1)) if n_fin > 1 else 0.0
        if not np.isfinite(sd) or sd <= 1e-12:
            res[fin] = 0.0
        else:
            res[fin] = np.clip((vf - mu) / sd, -clip, clip)
        return res

    if order is None:
        for s, e in zip(starts, ends):
            out[s:e] = _z_slice(vals[s:e])
    else:
        v_ord = vals[order]
        o_ord = np.empty_like(v_ord)
        for s, e in zip(starts, ends):
            o_ord[s:e] = _z_slice(v_ord[s:e])
        out[order] = o_ord
    return out


def build_lambdarank_groups(dates: np.ndarray | pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Return `(sort_order, group_sizes)` with guaranteed contiguous single-date groups."""
    dates_ns = pd.DatetimeIndex(dates).asi8
    n = len(dates_ns)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int32)

    order = np.argsort(dates_ns, kind="mergesort")
    sorted_d = dates_ns[order]
    change = np.flatnonzero(sorted_d[1:] != sorted_d[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))
    groups = (ends - starts).astype(np.int32)

    assert int(groups.sum()) == n, f"LambdaRank group sum {groups.sum()} != n {n}"
    assert len(groups) == len(np.unique(sorted_d)), "LambdaRank groups do not match unique dates!"
    return order, groups


def discretize_top_tail_relevance(
    dates: np.ndarray | pd.DatetimeIndex,
    y: np.ndarray,
) -> np.ndarray:
    """Map per-date cross-sectional `y` to exact Top-Tail relevance grades `0..5` (Spec Section 4.1).

    Per-date percentile rank `pct` in `(0, 1]`:
      - Top 5%  (`pct > 0.95`)           -> 5
      - Top 10% (`0.90 < pct <= 0.95`)   -> 4
      - Top 20% (`0.80 < pct <= 0.90`)   -> 3
      - Top 40% (`0.60 < pct <= 0.80`)   -> 2
      - Mid     (`0.25 < pct <= 0.60`)   -> 1
      - Bot 25% (`pct <= 0.25`)          -> 0
    """
    vals = np.asarray(y, dtype=np.float64)
    if not np.isfinite(vals).all():
        raise ValueError("discretize_top_tail_relevance requires finite target values (drop NaNs first)")
    dates_ns = pd.DatetimeIndex(dates).asi8
    if len(dates_ns) != len(vals):
        raise ValueError("dates and y must have identical lengths")

    rel = np.zeros(len(vals), dtype=np.int32)
    starts, ends, order = _date_group_slices(dates_ns)

    def _grade_slice(v: np.ndarray) -> np.ndarray:
        pct = rankdata(v, method="average") / float(len(v))
        g = np.zeros(len(v), dtype=np.int32)
        g[pct > 0.25] = 1
        g[pct > 0.60] = 2
        g[pct > 0.80] = 3
        g[pct > 0.90] = 4
        g[pct > 0.95] = 5
        return g

    if order is None:
        for s, e in zip(starts, ends):
            rel[s:e] = _grade_slice(vals[s:e])
    else:
        v_ord = vals[order]
        r_ord = np.zeros(len(vals), dtype=np.int32)
        for s, e in zip(starts, ends):
            r_ord[s:e] = _grade_slice(v_ord[s:e])
        rel[order] = r_ord

    return rel


def make_fast_cs_ic_feval(dates_ns: np.ndarray, y_true_rank: np.ndarray):
    """Vectorized daily cross-sectional Pearson IC on pre-ranked validation target (<1ms/iter)."""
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
        mean_ic = float(np.mean(dots[ok] / p_norm[ok]))
        return ("cs_ic", mean_ic, True)

    return _feval


def _per_date_rank_pct_1d(dates_ns: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-date percentile rank in (0, 1] for finite 1D target array."""
    vals = np.asarray(y, dtype=np.float64)
    out = np.empty_like(vals)
    starts, ends, order = _date_group_slices(dates_ns)
    if order is None:
        for s, e in zip(starts, ends):
            out[s:e] = rankdata(vals[s:e], method="average") / float(e - s)
    else:
        v_ord = vals[order]
        r_ord = np.empty_like(v_ord)
        for s, e in zip(starts, ends):
            r_ord[s:e] = rankdata(v_ord[s:e], method="average") / float(e - s)
        out[order] = r_ord
    return out


def compute_daily_ic_series(
    dates_ns: np.ndarray,
    pred: np.ndarray,
    label: np.ndarray,
    *,
    min_stocks: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized per-date Pearson IC and Spearman Rank IC arrays."""
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(label, dtype=np.float64)
    fin = np.isfinite(p) & np.isfinite(y)
    if not fin.any():
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    d_f = dates_ns[fin]
    p_f = p[fin]
    y_f = y[fin]
    starts, ends, order = _date_group_slices(d_f)
    if order is not None:
        p_f = p_f[order]
        y_f = y_f[order]

    ics: list[float] = []
    rics: list[float] = []
    for s, e in zip(starts, ends):
        if (e - s) < min_stocks:
            continue
        ps = p_f[s:e]
        ys = y_f[s:e]
        pc = ps - np.mean(ps)
        yc = ys - np.mean(ys)
        pn = float(np.sqrt(np.dot(pc, pc)))
        yn = float(np.sqrt(np.dot(yc, yc)))
        if pn > 1e-12 and yn > 1e-12:
            ics.append(float(np.dot(pc, yc) / (pn * yn)))

        pr = rankdata(ps, method="average")
        yr = rankdata(ys, method="average")
        prc = pr - np.mean(pr)
        yrc = yr - np.mean(yr)
        prn = float(np.sqrt(np.dot(prc, prc)))
        yrn = float(np.sqrt(np.dot(yrc, yrc)))
        if prn > 1e-12 and yrn > 1e-12:
            rics.append(float(np.dot(prc, yrc) / (prn * yrn)))

    return np.asarray(ics, dtype=np.float64), np.asarray(rics, dtype=np.float64)


def daily_rank_ic_from_arrays(dates_ns: np.ndarray, pred: np.ndarray, label: np.ndarray) -> float:
    _, rics = compute_daily_ic_series(dates_ns, pred, label)
    return float(np.mean(rics)) if len(rics) > 0 else float("nan")


def resolve_catboost_gpu(use_gpu: bool) -> bool:
    """Return True iff `--use-gpu` was requested AND a CUDA GPU is detected by CatBoost."""
    if not use_gpu:
        return False
    try:
        cnt = int(get_gpu_device_count())
    except Exception:
        cnt = 0
    if cnt > 0:
        return True
    print("[WARN] --use-gpu requested, but CatBoost detected 0 GPUs. Falling back to CPU.", flush=True)
    return False


def train_predict_lgb_huber(
    X_tr: np.ndarray,
    y_tr_fit: np.ndarray,
    X_va: np.ndarray,
    y_va_fit: np.ndarray,
    y_va_eval: np.ndarray,
    va_dates_ns: np.ndarray,
    X_te: np.ndarray,
    *,
    seeds: tuple[int, ...] = (42, 2024),
    n_jobs: int = 8,
    smoke: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train LightGBM Huber regressor with smooth vectorized cs_ic early stopping."""
    y_tr_64 = np.asarray(y_tr_fit, dtype=np.float64)
    y_va_64 = np.asarray(y_va_fit, dtype=np.float64)
    mad = float(np.nanmedian(np.abs(y_tr_64 - np.nanmedian(y_tr_64))))
    huber_alpha = float(np.clip(1.5 * 1.4826 * mad, 0.01, 0.15))

    va_y_rank = _per_date_rank_pct_1d(va_dates_ns, y_va_eval)
    ic_feval = make_fast_cs_ic_feval(va_dates_ns, va_y_rank)

    n_estimators = 25 if smoke else 1000
    early_stop = 8 if smoke else 60
    min_child = max(5, min(20, len(X_tr) // 20)) if smoke else 200
    num_leaves = 15 if smoke else 31
    eff_n_jobs = 1 if (sys.platform == "darwin" and "torch" in sys.modules) else n_jobs

    preds = np.zeros(len(X_te), dtype=np.float64)
    best_iters: list[int] = []

    for seed in seeds:
        model = lgb.LGBMRegressor(
            objective="huber",
            alpha=huber_alpha,
            metric="None",
            learning_rate=0.05 if smoke else 0.035,
            num_leaves=num_leaves,
            max_depth=5 if smoke else 6,
            min_child_samples=min_child,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.65,
            reg_alpha=5.0 if smoke else 15.0,
            reg_lambda=20.0 if smoke else 80.0,
            n_estimators=n_estimators,
            random_state=seed,
            n_jobs=eff_n_jobs,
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
        preds += model.predict(X_te) / float(len(seeds))
        bi = int(model.best_iteration_) if (model.best_iteration_ and model.best_iteration_ > 0) else n_estimators
        best_iters.append(bi)
        del model

    return preds, {"huber_alpha": round(huber_alpha, 5), "best_iters": best_iters}


def train_predict_lgb_rank_3d(
    X_tr: np.ndarray,
    tr_dates_ns: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    va_dates_ns: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    *,
    seeds: tuple[int, ...] = (42, 2024),
    n_jobs: int = 8,
    smoke: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train LightGBM LambdaRank with Top-Tail relevance grades 0..5 and eval_at=[20, 50]."""
    tr_order, tr_groups = build_lambdarank_groups(tr_dates_ns)
    va_order, va_groups = build_lambdarank_groups(va_dates_ns)

    X_tr_s = X_tr[tr_order]
    tr_dates_s = tr_dates_ns[tr_order]
    y_tr_rel = discretize_top_tail_relevance(tr_dates_s, y_tr[tr_order])

    X_va_s = X_va[va_order]
    va_dates_s = va_dates_ns[va_order]
    y_va_rel = discretize_top_tail_relevance(va_dates_s, y_va[va_order])

    n_estimators = 25 if smoke else 800
    early_stop = 8 if smoke else 60
    min_child = max(5, min(20, len(X_tr_s) // 20)) if smoke else 200
    num_leaves = 15 if smoke else 31

    preds = np.zeros(len(X_te), dtype=np.float64)
    best_iters: list[int] = []
    eff_n_jobs = 1 if (sys.platform == "darwin" and "torch" in sys.modules) else n_jobs

    for seed in seeds:
        model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            lambdarank_truncation_level=50,
            lambdarank_norm=True,
            label_gain=TOP_TAIL_LABEL_GAIN,
            learning_rate=0.05 if smoke else 0.035,
            num_leaves=num_leaves,
            max_depth=4 if smoke else 5,
            min_child_samples=min_child,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.65,
            reg_alpha=5.0 if smoke else 15.0,
            reg_lambda=20.0 if smoke else 100.0,
            n_estimators=n_estimators,
            random_state=seed,
            n_jobs=eff_n_jobs,
            force_col_wise=True,
            verbose=-1,
        )
        model.fit(
            X_tr_s,
            y_tr_rel,
            group=tr_groups,
            eval_set=[(X_va_s, y_va_rel)],
            eval_group=[va_groups],
            eval_at=[20, 50],
            callbacks=[lgb.early_stopping(stopping_rounds=early_stop, verbose=False)],
        )
        preds += model.predict(X_te) / float(len(seeds))
        bi = int(model.best_iteration_) if (model.best_iteration_ and model.best_iteration_ > 0) else n_estimators
        best_iters.append(bi)
        del model

    return preds, {
        "best_iters": best_iters,
        "tr_n_groups": int(len(tr_groups)),
        "va_n_groups": int(len(va_groups)),
        "eval_at": [20, 50],
        "label_gain": TOP_TAIL_LABEL_GAIN,
    }


def train_predict_catboost(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    *,
    seeds: tuple[int, ...] = (42, 2024),
    thread_count: int = 8,
    use_gpu: bool = False,
    smoke: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train CatBoost RMSE regressor on per-date z-scored target (GPU if enabled, else CPU)."""
    y_tr_32 = np.asarray(y_tr, dtype=np.float32)
    y_va_32 = np.asarray(y_va, dtype=np.float32)

    iterations = 25 if smoke else 1200
    early_stop = 8 if smoke else 80

    preds = np.zeros(len(X_te), dtype=np.float64)
    best_iters: list[int] = []

    for seed in seeds:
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
            y_tr_32,
            eval_set=(X_va, y_va_32),
            early_stopping_rounds=early_stop,
            verbose=False,
        )
        preds += np.asarray(model.predict(X_te), dtype=np.float64) / float(len(seeds))
        bi = model.get_best_iteration()
        best_iters.append(int(bi) if bi is not None else iterations)
        del model

    return preds, {"best_iters": best_iters, "task_type": "GPU" if use_gpu else "CPU"}


def compute_fixed_blends(
    dates_ns: np.ndarray,
    preds_dict: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute fixed per-date cross-sectional z-score blends (Spec Section 4.1)."""
    z_map = {
        k: cs_zscore_array(dates_ns, preds_dict[k], clip=3.0, preserve_nan=False)
        for k in BASE_MODEL_COLS
    }
    open_blend = sum(z_map[k] for k in OPEN_BLEND_COMPONENTS) / float(len(OPEN_BLEND_COMPONENTS))
    szneut_blend = sum(z_map[k] for k in SZNEUT_BLEND_COMPONENTS) / float(len(SZNEUT_BLEND_COMPONENTS))
    return open_blend, szneut_blend


def compute_decile_monotonicity(
    dates_ns: np.ndarray,
    scores: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    min_daily_n: int = 20,
) -> dict[str, Any]:
    """Compute per-date D1..D10 + Top5% equal-weight mean returns and monotonicity diagnostics."""
    sc = np.asarray(scores, dtype=np.float64)
    tg = np.asarray(targets, dtype=np.float64)
    keep = np.isfinite(sc) & np.isfinite(tg)
    if mask is not None:
        keep &= np.asarray(mask, dtype=bool)

    if not keep.any():
        return {"days": 0, "avg_daily_n": 0.0}

    d_k = dates_ns[keep]
    s_k = sc[keep]
    t_k = tg[keep]

    starts, ends, order = _date_group_slices(d_k)
    if order is not None:
        s_k = s_k[order]
        t_k = t_k[order]

    dec_sums = np.zeros(10, dtype=np.float64)
    top5_sum = 0.0
    ew_sum = 0.0
    n_days = 0
    total_n = 0
    rics: list[float] = []

    for s, e in zip(starts, ends):
        n = e - s
        if n < min_daily_n:
            continue
        ss = s_k[s:e]
        ts = t_k[s:e]

        # Exact equal-sized deciles D1 (lowest) .. D10 (highest) using stable sort
        ord_s = np.argsort(ss, kind="mergesort")
        t_sorted = ts[ord_s]
        idx0 = np.arange(n, dtype=np.int64)
        dec_idx = np.minimum((idx0 * 10) // n, 9)
        dec_counts = np.bincount(dec_idx, minlength=10)
        dec_vals = np.bincount(dec_idx, weights=t_sorted, minlength=10) / np.maximum(dec_counts, 1)
        dec_sums += dec_vals

        k5 = max(1, int(math.ceil(0.05 * n)))
        top5_sum += float(np.mean(t_sorted[-k5:]))
        ew_sum += float(np.mean(ts))
        n_days += 1
        total_n += n

        # Spearman rank IC on this day
        pr = rankdata(ss, method="average")
        yr = rankdata(ts, method="average")
        prc = pr - np.mean(pr)
        yrc = yr - np.mean(yr)
        prn = float(np.sqrt(np.dot(prc, prc)))
        yrn = float(np.sqrt(np.dot(yrc, yrc)))
        if prn > 1e-12 and yrn > 1e-12:
            rics.append(float(np.dot(prc, yrc) / (prn * yrn)))

    if n_days == 0:
        return {"days": 0, "avg_daily_n": 0.0}

    dec_means = dec_sums / float(n_days)
    top5_mean = top5_sum / float(n_days)
    ew_mean = ew_sum / float(n_days)

    mono_rho, _ = spearmanr(np.arange(1, 11, dtype=np.float64), dec_means)
    ric_arr = np.asarray(rics, dtype=np.float64)
    ric_mean = float(np.mean(ric_arr)) if len(ric_arr) else float("nan")
    ric_std = float(np.std(ric_arr, ddof=1)) if len(ric_arr) > 1 else float("nan")
    d_icir = float(ric_mean / ric_std) if (np.isfinite(ric_std) and ric_std > 1e-12) else float("nan")
    a_icir = float(d_icir * math.sqrt(252.0)) if np.isfinite(d_icir) else float("nan")

    out: dict[str, Any] = {
        "days": int(n_days),
        "avg_daily_n": round(total_n / float(n_days), 1),
    }
    for i in range(10):
        out[f"D{i + 1}"] = round(float(dec_means[i]), 6)
    out["Top5pct"] = round(float(top5_mean), 6)
    out["pool_ew"] = round(float(ew_mean), 6)
    out["D10_minus_D1"] = round(float(dec_means[9] - dec_means[0]), 6)
    out["D10_minus_D8"] = round(float(dec_means[9] - dec_means[7]), 6)
    out["Top5pct_minus_D10"] = round(float(top5_mean - dec_means[9]), 6)
    out["Top5pct_minus_ew"] = round(float(top5_mean - ew_mean), 6)
    out["monotonicity_spearman"] = round(float(mono_rho), 4) if np.isfinite(mono_rho) else None
    out["rank_ic"] = round(ric_mean, 5) if np.isfinite(ric_mean) else None
    out["daily_icir"] = round(d_icir, 4) if np.isfinite(d_icir) else None
    out["ann_icir"] = round(a_icir, 4) if np.isfinite(a_icir) else None
    return out


def evaluate_signal_summary(
    dates_dt: pd.DatetimeIndex,
    scores: np.ndarray,
    targets_dict: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compute IC / Rank IC / Daily ICIR / Ann ICIR across IS, OOS, Full, and yearly slices."""
    dates_ns = dates_dt.asi8
    years = dates_dt.year.to_numpy()
    unique_years = sorted(int(y) for y in np.unique(years))

    max_yr = int(max(unique_years)) if unique_years else 2026
    full_key = f"2020-{max_yr}"
    oos_key = f"2023-{max_yr}_OOS"
    slices: list[tuple[str, np.ndarray]] = [
        (full_key, np.ones(len(years), dtype=bool)),
        ("2020-2022_IS", (years >= 2020) & (years <= 2022)),
        (oos_key, years >= 2023),
    ]
    if full_key != "2020-2026":
        slices.append(("full_from_2020", np.ones(len(years), dtype=bool)))
        slices.append(("oos_from_2023", years >= 2023))
    for yr in unique_years:
        slices.append((str(yr), years == yr))

    out: dict[str, Any] = {}
    for pname, pmask in slices:
        if not pmask.any():
            continue
        d_sub = dates_ns[pmask]
        s_sub = scores[pmask]
        rec: dict[str, Any] = {
            "days": int(len(np.unique(d_sub))),
            "rows": int(pmask.sum()),
        }
        for tname, tarr in targets_dict.items():
            ics, rics = compute_daily_ic_series(d_sub, s_sub, tarr[pmask])
            ic_m = float(np.mean(ics)) if len(ics) else float("nan")
            ric_m = float(np.mean(rics)) if len(rics) else float("nan")
            ric_s = float(np.std(rics, ddof=1)) if len(rics) > 1 else float("nan")
            d_ir = float(ric_m / ric_s) if (np.isfinite(ric_s) and ric_s > 1e-12) else float("nan")
            a_ir = float(d_ir * math.sqrt(252.0)) if np.isfinite(d_ir) else float("nan")
            rec[f"{tname}_ic"] = round(ic_m, 5) if np.isfinite(ic_m) else None
            rec[f"{tname}_rank_ic"] = round(ric_m, 5) if np.isfinite(ric_m) else None
            rec[f"{tname}_daily_icir"] = round(d_ir, 4) if np.isfinite(d_ir) else None
            rec[f"{tname}_ann_icir"] = round(a_ir, 4) if np.isfinite(a_ir) else None
        out[pname] = rec
    return out


def compute_cross_model_spearman(
    dates_ns: np.ndarray,
    pred_df: pd.DataFrame,
    cols: list[str],
) -> dict[str, dict[str, float | None]]:
    """Average per-date cross-sectional Spearman correlation matrix across models."""
    starts, ends, order = _date_group_slices(dates_ns)
    mat = pred_df[cols].to_numpy(dtype=np.float64)
    if order is not None:
        mat = mat[order]
    k = len(cols)
    corr_sum = np.zeros((k, k), dtype=np.float64)
    corr_cnt = np.zeros((k, k), dtype=np.int64)

    for s, e in zip(starts, ends):
        if (e - s) < 10:
            continue
        blk = mat[s:e]
        ranks = np.column_stack([rankdata(blk[:, j], method="average") for j in range(k)])
        rc = ranks - np.mean(ranks, axis=0, keepdims=True)
        norms = np.sqrt(np.sum(rc * rc, axis=0))
        valid = norms > 1e-12
        if valid.sum() < 2:
            continue
        unit = np.zeros_like(rc)
        unit[:, valid] = rc[:, valid] / norms[valid]
        c_day = unit.T @ unit
        pair_ok = np.outer(valid, valid)
        corr_sum[pair_ok] += c_day[pair_ok]
        corr_cnt[pair_ok] += 1

    out: dict[str, dict[str, float | None]] = {}
    for i, c1 in enumerate(cols):
        out[c1] = {}
        for j, c2 in enumerate(cols):
            if i == j:
                out[c1][c2] = 1.0
            elif corr_cnt[i, j] > 0:
                out[c1][c2] = round(float(corr_sum[i, j] / corr_cnt[i, j]), 4)
            else:
                out[c1][c2] = None
    return out


def sanitize_for_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) and numpy scalars for strict JSON output."""
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    text = json.dumps(sanitize_for_json(payload), ensure_ascii=False, indent=2, allow_nan=False)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_parquet(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def parse_folds_arg(folds_arg: str | None, all_folds: list[FoldSpec]) -> list[FoldSpec]:
    """Parse `--folds` specification supporting IDs (`1,2`), ranges (`1-6`), or names (`2020H1,2020H2`)."""
    if not folds_arg:
        return list(all_folds)
    by_id = {f.fold_id: f for f in all_folds}
    by_name = {f.name.upper(): f for f in all_folds}
    chosen_ids: list[int] = []

    for tok in folds_arg.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok and all(p.strip().isdigit() for p in tok.split("-", 1)):
            lo, hi = (int(p.strip()) for p in tok.split("-", 1))
            for fid in range(lo, hi + 1):
                if fid not in by_id:
                    raise ValueError(f"Unknown fold id {fid} in --folds '{folds_arg}'")
                if fid not in chosen_ids:
                    chosen_ids.append(fid)
        elif tok.isdigit():
            fid = int(tok)
            if fid not in by_id:
                raise ValueError(f"Unknown fold id {fid} in --folds '{folds_arg}'")
            if fid not in chosen_ids:
                chosen_ids.append(fid)
        else:
            key = tok.upper()
            if key not in by_name:
                raise ValueError(f"Unknown fold name '{tok}' in --folds '{folds_arg}'")
            fid = by_name[key].fold_id
            if fid not in chosen_ids:
                chosen_ids.append(fid)

    chosen_ids.sort()
    return [by_id[fid] for fid in chosen_ids]


def load_dataset_and_meta(
    data_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any] | None, Path]:
    """Load `small_cap_v2_dataset.parquet` and optional `small_cap_v2_meta.json`, normalized & sorted."""
    ds_path = data_dir / "small_cap_v2_dataset.parquet"
    if not ds_path.exists():
        raise FileNotFoundError(f"Dataset parquet not found: {ds_path}")

    meta_path = data_dir / "small_cap_v2_meta.json"
    meta: dict[str, Any] | None = None
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    df = pd.read_parquet(ds_path)

    # Normalize index/columns to flat [date, code, ...]
    if isinstance(df.index, pd.MultiIndex):
        df = df.reset_index()
    if "datetime" in df.columns and "date" not in df.columns:
        df = df.rename(columns={"datetime": "date"})
    if "instrument" in df.columns and "code" not in df.columns:
        df = df.rename(columns={"instrument": "code"})

    if not {"date", "code"}.issubset(df.columns):
        raise ValueError(f"Dataset must contain 'date' and 'code' columns. Found: {list(df.columns[:10])}")

    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df["code"] = df["code"].astype(str)

    # Enforce in_train2000 universe if column exists
    if "in_train2000" in df.columns:
        mask_u = df["in_train2000"].fillna(False).astype(bool)
        if not mask_u.all():
            df = df.loc[mask_u].copy()

    df = df.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
    return df, meta, ds_path


def run_is_feature_ablation(
    X_all: np.ndarray,
    full_feats: list[str],
    base_feats: list[str],
    dates_dt: pd.DatetimeIndex,
    targets: dict[str, np.ndarray],
    pool_masks: dict[str, np.ndarray],
    folds: list[FoldSpec],
    cal_map: dict[pd.Timestamp, int],
    *,
    n_jobs: int,
    smoke: bool,
) -> dict[str, Any]:
    """Strict IS-only (2020-2022, Folds 1..6) ablation: Base42 vs Full105 on lgb_open_3d & lgb_szneut_3d."""
    is_folds = [f for f in folds if f.fold_id in IS_FOLD_IDS]
    if not is_folds:
        is_folds = folds[: min(2, len(folds))]

    feat_to_col = {c: i for i, c in enumerate(full_feats)}
    base_idx = np.asarray([feat_to_col[c] for c in base_feats], dtype=np.int64)
    full_idx = np.arange(len(full_feats), dtype=np.int64)

    dates_ns = dates_dt.asi8
    y3_open = targets["y_3d_open"]
    y3_open_xs = targets["y_3d_open_xs"]
    y3_sz = targets["y_3d_open_szneut"]

    results: dict[str, Any] = {}
    is_scores: dict[str, float] = {}

    for set_name, col_idx in (("base42", base_idx), ("full105", full_idx)):
        t_ab = time.time()
        te_pos_list: list[np.ndarray] = []
        p_open_list: list[np.ndarray] = []
        p_sz_list: list[np.ndarray] = []

        for fold in is_folds:
            tr_start_ns = pd.Timestamp(fold.train_start).value
            tr_end_ns = pd.Timestamp(fold.train_end).value
            va_start_ns = pd.Timestamp(fold.valid_start).value
            va_end_ns = pd.Timestamp(fold.valid_end).value
            te_start_ns = pd.Timestamp(fold.test_start).value
            te_end_ns = pd.Timestamp(fold.test_end).value

            tr_m = (dates_ns >= tr_start_ns) & (dates_ns <= tr_end_ns)
            va_m = (dates_ns >= va_start_ns) & (dates_ns <= va_end_ns)
            te_m = (dates_ns >= te_start_ns) & (dates_ns <= te_end_ns)
            te_pos = np.flatnonzero(te_m)
            X_te = X_all[te_pos][:, col_idx]

            # lgb_open_3d
            tr_o = np.flatnonzero(tr_m & np.isfinite(y3_open_xs))
            va_o = np.flatnonzero(va_m & np.isfinite(y3_open_xs) & np.isfinite(y3_open))
            assert_actual_split_gaps(dates_dt[tr_o], dates_dt[va_o], dates_dt[te_pos], fold, cal_map)
            p_o, _ = train_predict_lgb_huber(
                X_all[tr_o][:, col_idx],
                y3_open_xs[tr_o],
                X_all[va_o][:, col_idx],
                y3_open_xs[va_o],
                y3_open[va_o],
                dates_ns[va_o],
                X_te,
                seeds=(42,),
                n_jobs=n_jobs,
                smoke=smoke,
            )

            # lgb_szneut_3d
            tr_s = np.flatnonzero(tr_m & np.isfinite(y3_sz))
            va_s = np.flatnonzero(va_m & np.isfinite(y3_sz))
            assert_actual_split_gaps(dates_dt[tr_s], dates_dt[va_s], dates_dt[te_pos], fold, cal_map)
            p_s, _ = train_predict_lgb_huber(
                X_all[tr_s][:, col_idx],
                y3_sz[tr_s],
                X_all[va_s][:, col_idx],
                y3_sz[va_s],
                y3_sz[va_s],
                dates_ns[va_s],
                X_te,
                seeds=(42,),
                n_jobs=n_jobs,
                smoke=smoke,
            )

            te_pos_list.append(te_pos)
            p_open_list.append(p_o)
            p_sz_list.append(p_s)

        all_pos = np.concatenate(te_pos_list)
        p_open_all = np.concatenate(p_open_list)
        p_sz_all = np.concatenate(p_sz_list)
        d_is = dates_ns[all_pos]

        ric_open = daily_rank_ic_from_arrays(d_is, p_open_all, y3_open[all_pos])
        ric_sz = daily_rank_ic_from_arrays(d_is, p_sz_all, y3_sz[all_pos])
        comp = 0.5 * ric_open + 0.5 * ric_sz
        is_scores[set_name] = comp

        pool_diag: dict[str, Any] = {}
        for pname, pmask in pool_masks.items():
            pm_is = pmask[all_pos]
            pool_diag[pname] = {
                "lgb_open_3d_y3d_open": compute_decile_monotonicity(d_is, p_open_all, y3_open[all_pos], pm_is),
                "lgb_szneut_3d_y3d_szneut": compute_decile_monotonicity(d_is, p_sz_all, y3_sz[all_pos], pm_is),
            }

        elapsed = time.time() - t_ab
        results[set_name] = {
            "n_features": int(len(col_idx)),
            "is_folds": [f.name for f in is_folds],
            "is_lgb_open_3d_rank_ic": round(ric_open, 5) if np.isfinite(ric_open) else None,
            "is_lgb_szneut_3d_rank_ic": round(ric_sz, 5) if np.isfinite(ric_sz) else None,
            "is_selection_score": round(comp, 6) if np.isfinite(comp) else None,
            "pool_diagnostics": pool_diag,
            "elapsed_sec": round(elapsed, 2),
        }
        print(
            f"  [Ablation IS | {set_name:7s} ({len(col_idx):3d} feats) | {elapsed:5.1f}s] "
            f"lgb_open_3d(y3o)={ric_open:+.4f} | lgb_szneut_3d(y3sz)={ric_sz:+.4f} | comp={comp:+.5f}",
            flush=True,
        )

    winner = "full105" if (is_scores.get("full105", -999.0) >= is_scores.get("base42", -999.0)) else "base42"
    return {
        "rule": "strictly_IS_2020_2022_composite_0.5*lgb_open_3d(y_3d_open)+0.5*lgb_szneut_3d(y_3d_open_szneut)",
        "is_folds": [f.name for f in is_folds],
        "winner": winner,
        "is_scores": {k: (round(v, 6) if np.isfinite(v) else None) for k, v in is_scores.items()},
        "sets": results,
    }


def _try_load_ablation_cache(
    cache_path: Path,
    *,
    full_hash: str,
    base_hash: str,
) -> dict[str, Any] | None:
    """Load production IS ablation cache only if non-smoke and feature hashes match."""
    if not cache_path.exists():
        return None
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(cached, dict):
            return None
        if bool(cached.get("smoke", False)):
            return None
        if cached.get("full_hash") != full_hash or cached.get("base_hash") != base_hash:
            return None
        if cached.get("winner") not in ("base42", "full105"):
            return None
        return cached
    except Exception:
        return None


def _checkpoint_paths(checkpoint_dir: Path, fold: FoldSpec) -> tuple[Path, Path]:
    stem = f"fold_{fold.fold_id:02d}_{fold.name}"
    return checkpoint_dir / f"{stem}_pred.parquet", checkpoint_dir / f"{stem}_audit.json"


def _try_load_fold_checkpoint(
    checkpoint_dir: Path,
    fold: FoldSpec,
    *,
    expected_rows: int,
    expected_feat_hash: str,
    expected_seeds: list[int],
    expected_smoke: bool,
) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    pred_p, audit_p = _checkpoint_paths(checkpoint_dir, fold)
    if not (pred_p.exists() and audit_p.exists()):
        return None
    try:
        audit = json.loads(audit_p.read_text(encoding="utf-8"))
        if audit.get("schema_version") != SCHEMA_VERSION:
            return None
        if audit.get("feature_cols_hash") != expected_feat_hash:
            return None
        if audit.get("seeds") != expected_seeds:
            return None
        if bool(audit.get("smoke", False)) != expected_smoke:
            return None
        df_p = pd.read_parquet(pred_p)
        req_cols = ["date", "code", "fold"] + ALL_PRED_COLS
        if len(df_p) != expected_rows or not set(req_cols).issubset(df_p.columns):
            return None
        for c in ALL_PRED_COLS:
            arr = df_p[c].to_numpy()
            if not np.isfinite(arr).all():
                return None
        df_p["date"] = pd.to_datetime(df_p["date"])
        df_p["code"] = df_p["code"].astype(str)
        return df_p[req_cols], audit
    except Exception:
        return None


def train_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the full SmallCap V2 GBDT training, checkpointing, and diagnostics pipeline."""
    t_global = time.time()
    data_dir = Path(args.data_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser() if args.out_dir is not None else data_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = (
        Path(args.checkpoint_dir).expanduser()
        if args.checkpoint_dir is not None
        else (out_dir / "gbdt_checkpoints")
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    use_gpu = resolve_catboost_gpu(bool(args.use_gpu))
    seeds: tuple[int, ...] = (42,) if args.smoke else (42, 2024)

    print(
        f"=== SmallCap V2 GBDT Trainer | data_dir={data_dir} | out_dir={out_dir} | "
        f"n_jobs={args.n_jobs} | cat_gpu={use_gpu} | smoke={args.smoke} ===",
        flush=True,
    )

    # 1. Load dataset & discover feature sets
    df, meta, ds_path = load_dataset_and_meta(data_dir)
    base_feats, full_feats = extract_feature_sets(df, meta)
    print(
        f"Loaded {ds_path.name} | shape={df.shape} | dates={df['date'].nunique()} "
        f"({df['date'].min().date()}..{df['date'].max().date()}) | "
        f"base42={len(base_feats)} | full={len(full_feats)}",
        flush=True,
    )

    # Verify required targets
    for req_t in ("y_1d_open", "y_3d_open", "y_5d_open", "y_3d_open_szneut"):
        if req_t not in df.columns:
            raise ValueError(
                f"Required target '{req_t}' missing! Available targets: {[c for c in df.columns if c.startswith('y_')]}"
            )

    dates_dt = pd.DatetimeIndex(df["date"])
    dates_ns = dates_dt.asi8
    codes_arr = df["code"].to_numpy()

    # Extract targets and compute strictly per-date cross-sectional training targets
    targets: dict[str, np.ndarray] = {
        "y_1d_open": df["y_1d_open"].to_numpy(dtype=np.float64),
        "y_3d_open": df["y_3d_open"].to_numpy(dtype=np.float64),
        "y_5d_open": df["y_5d_open"].to_numpy(dtype=np.float64),
        "y_3d_open_szneut": df["y_3d_open_szneut"].to_numpy(dtype=np.float64),
    }
    if "y_3d_open_soft" in df.columns:
        targets["y_3d_open_soft"] = df["y_3d_open_soft"].to_numpy(dtype=np.float64)
    else:
        z_o = cs_zscore_array(dates_ns, targets["y_3d_open"], clip=3.0, preserve_nan=True)
        z_s = cs_zscore_array(dates_ns, targets["y_3d_open_szneut"], clip=3.0, preserve_nan=True)
        soft = 0.5 * z_o + 0.5 * z_s
        soft[~(np.isfinite(targets["y_3d_open"]) & np.isfinite(targets["y_3d_open_szneut"]))] = np.nan
        targets["y_3d_open_soft"] = soft

    targets["y_1d_open_xs"] = cs_demean_array(dates_ns, targets["y_1d_open"])
    targets["y_3d_open_xs"] = cs_demean_array(dates_ns, targets["y_3d_open"])
    targets["y_5d_open_xs"] = cs_demean_array(dates_ns, targets["y_5d_open"])
    targets["y_3d_open_csz"] = cs_zscore_array(dates_ns, targets["y_3d_open"], clip=3.0, preserve_nan=True)
    targets["y_3d_open_szneut_csz"] = cs_zscore_array(
        dates_ns, targets["y_3d_open_szneut"], clip=3.0, preserve_nan=True
    )

    pool_masks: dict[str, np.ndarray] = {}
    for pcol in ("in_bot400", "in_bot800", "in_bot1500"):
        if pcol in df.columns:
            pool_masks[pcol] = df[pcol].fillna(False).to_numpy(dtype=bool)

    # 2. Extract feature matrix & perform strict per-date percentile rank normalization in-place
    t_rn = time.time()
    X_all = df[full_feats].to_numpy(dtype=np.float32, copy=True)
    rank_normalize_matrix_per_date(X_all, dates_dt, inplace=True)
    print(
        f"Per-date cross-sectional rank normalization complete in {time.time() - t_rn:.2f}s | "
        f"X_all={X_all.shape} ({X_all.nbytes / 1e6:.1f} MB float32)",
        flush=True,
    )

    # Release raw DataFrame memory early (critical for Colab RAM efficiency!)
    del df
    gc.collect()

    # 3. Build strict 14-fold expanding walk-forward splits
    cal = pd.DatetimeIndex(dates_dt.unique()).sort_values()
    cal_map = {ts: i for i, ts in enumerate(cal)}
    allow_partial = bool(args.smoke or args.allow_partial_years)
    all_folds = build_strict_14_folds(cal, allow_partial_years=allow_partial)

    if args.folds:
        selected_folds = parse_folds_arg(args.folds, all_folds)
    elif args.smoke:
        selected_folds = all_folds[: min(2, len(all_folds))]
    else:
        selected_folds = list(all_folds)

    print(
        f"Built {len(all_folds)} strict folds (running {len(selected_folds)}: {[f.name for f in selected_folds]}) | "
        f"min_strict_td={MIN_STRICT_TD_BETWEEN}, min_cal_days={MIN_PURGE_CAL_DAYS}",
        flush=True,
    )

    # 4. IS-only feature ablation (2020-2022)
    ablation_cache_path = checkpoint_dir / "ablation_result.json"
    full_hash = _feature_list_hash(full_feats)
    base_hash = _feature_list_hash(base_feats)
    ablation_result: dict[str, Any]
    cached_ab = (
        None
        if (args.no_resume or args.smoke)
        else _try_load_ablation_cache(ablation_cache_path, full_hash=full_hash, base_hash=base_hash)
    )
    if args.skip_ablation:
        if cached_ab is not None:
            ablation_result = cached_ab
            print(f"Loaded cached IS ablation result (winner={ablation_result.get('winner')})", flush=True)
        else:
            ablation_result = {"skipped": True, "smoke": bool(args.smoke), "winner": "full105"}
            print("Skipping IS feature ablation (--skip-ablation) -> using Full feature set.", flush=True)
    elif cached_ab is not None:
        ablation_result = cached_ab
        print(f"Resumed cached IS feature ablation (winner={ablation_result['winner']})", flush=True)
    else:
        print("\n=== Phase 1: IS-Only (2020-2022) Feature Ablation (Base42 vs Full105) ===", flush=True)
        ablation_result = run_is_feature_ablation(
            X_all, full_feats, base_feats, dates_dt, targets, pool_masks, all_folds, cal_map,
            n_jobs=args.n_jobs, smoke=args.smoke,
        )
        ablation_result["smoke"] = bool(args.smoke)
        ablation_result["full_hash"] = full_hash
        ablation_result["base_hash"] = base_hash
        # Never persist smoke ablation to production ablation_result.json (prevents cache poisoning)
        if not args.smoke:
            atomic_write_json(ablation_cache_path, ablation_result)

    if args.force_feature_set != "auto_is":
        selected_set_name = args.force_feature_set
    else:
        selected_set_name = str(ablation_result.get("winner", "full105"))

    selected_feats = full_feats if selected_set_name == "full105" else base_feats
    feat_to_col = {c: i for i, c in enumerate(full_feats)}
    sel_col_idx = np.asarray([feat_to_col[c] for c in selected_feats], dtype=np.int64)
    sel_feat_hash = _feature_list_hash(selected_feats)

    print(
        f"\n>>> Selected feature set: '{selected_set_name}' ({len(selected_feats)} features, hash={sel_feat_hash})",
        flush=True,
    )

    # Slice X_sel once to reduce slicing cost across all 14 folds x 7 models
    X_sel = X_all if len(sel_col_idx) == X_all.shape[1] else np.ascontiguousarray(X_all[:, sel_col_idx])
    if X_sel is not X_all:
        del X_all
        gc.collect()

    # 5. Train all 7 models across selected folds (with resumable per-fold checkpointing)
    print(f"\n=== Phase 2: Training 7 GBDT Models x {len(selected_folds)} Folds (seeds={list(seeds)}) ===", flush=True)
    fold_pred_frames: list[pd.DataFrame] = []
    fold_audit_records: list[dict[str, Any]] = []
    te_positions_all: list[np.ndarray] = []

    for fold in selected_folds:
        t0 = time.time()
        tr_m = (dates_ns >= pd.Timestamp(fold.train_start).value) & (dates_ns <= pd.Timestamp(fold.train_end).value)
        va_m = (dates_ns >= pd.Timestamp(fold.valid_start).value) & (dates_ns <= pd.Timestamp(fold.valid_end).value)
        te_m = (dates_ns >= pd.Timestamp(fold.test_start).value) & (dates_ns <= pd.Timestamp(fold.test_end).value)
        te_pos = np.flatnonzero(te_m)
        te_positions_all.append(te_pos)

        # Check resumable fold checkpoint
        if not args.no_resume:
            loaded = _try_load_fold_checkpoint(
                checkpoint_dir,
                fold,
                expected_rows=len(te_pos),
                expected_feat_hash=sel_feat_hash,
                expected_seeds=list(seeds),
                expected_smoke=bool(args.smoke),
            )
            if loaded is not None:
                fold_df, fold_audit = loaded
                fold_pred_frames.append(fold_df)
                fold_audit_records.append(fold_audit)
                ics = fold_audit.get("fold_oos_rank_ic", {})
                print(
                    f"[Fold {fold.fold_id:2d}/{len(all_folds)} {fold.name}] RESUMED checkpoint | "
                    f"open3d={ics.get('lgb_open_3d_vs_y3d_open', float('nan')):+.4f} "
                    f"rk3={ics.get('lgb_rank_3d_vs_y3d_open', float('nan')):+.4f} "
                    f"open_bl={ics.get('gbdt_open_blend_vs_y3d_open', float('nan')):+.4f}",
                    flush=True,
                )
                continue

        X_te = X_sel[te_pos]
        te_dates_dt = dates_dt[te_pos]
        te_dates_ns = dates_ns[te_pos]

        def _split_indices(
            fit_key: str,
            eval_key: str,
            _tr_m: np.ndarray = tr_m,
            _va_m: np.ndarray = va_m,
            _te_dates_dt: np.ndarray = te_dates_dt,
            _fold: dict[str, Any] = fold,
        ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
            tr_idx = np.flatnonzero(_tr_m & np.isfinite(targets[fit_key]))
            va_idx = np.flatnonzero(_va_m & np.isfinite(targets[fit_key]) & np.isfinite(targets[eval_key]))
            sp = assert_actual_split_gaps(dates_dt[tr_idx], dates_dt[va_idx], _te_dates_dt, _fold, cal_map)
            return tr_idx, va_idx, sp

        # Model 1: lgb_open_1d
        tr_1, va_1, sp_1 = _split_indices("y_1d_open_xs", "y_1d_open")
        p_lgb_1d, info_lgb_1d = train_predict_lgb_huber(
            X_sel[tr_1], targets["y_1d_open_xs"][tr_1],
            X_sel[va_1], targets["y_1d_open_xs"][va_1], targets["y_1d_open"][va_1], dates_ns[va_1],
            X_te, seeds=seeds, n_jobs=args.n_jobs, smoke=args.smoke,
        )

        # Model 2: lgb_open_3d
        tr_3, va_3, sp_3 = _split_indices("y_3d_open_xs", "y_3d_open")
        p_lgb_3d, info_lgb_3d = train_predict_lgb_huber(
            X_sel[tr_3], targets["y_3d_open_xs"][tr_3],
            X_sel[va_3], targets["y_3d_open_xs"][va_3], targets["y_3d_open"][va_3], dates_ns[va_3],
            X_te, seeds=seeds, n_jobs=args.n_jobs, smoke=args.smoke,
        )

        # Model 3: lgb_open_5d
        tr_5, va_5, sp_5 = _split_indices("y_5d_open_xs", "y_5d_open")
        p_lgb_5d, info_lgb_5d = train_predict_lgb_huber(
            X_sel[tr_5], targets["y_5d_open_xs"][tr_5],
            X_sel[va_5], targets["y_5d_open_xs"][va_5], targets["y_5d_open"][va_5], dates_ns[va_5],
            X_te, seeds=seeds, n_jobs=args.n_jobs, smoke=args.smoke,
        )

        # Model 4: lgb_szneut_3d
        tr_sz, va_sz, sp_sz = _split_indices("y_3d_open_szneut", "y_3d_open_szneut")
        p_lgb_sz, info_lgb_sz = train_predict_lgb_huber(
            X_sel[tr_sz], targets["y_3d_open_szneut"][tr_sz],
            X_sel[va_sz], targets["y_3d_open_szneut"][va_sz], targets["y_3d_open_szneut"][va_sz], dates_ns[va_sz],
            X_te, seeds=seeds, n_jobs=args.n_jobs, smoke=args.smoke,
        )

        # Model 5: lgb_rank_3d (LambdaRank with Top-Tail relevance 0..5, eval_at=[20, 50], on y_3d_open_soft)
        tr_rk, va_rk, sp_rk = _split_indices("y_3d_open_soft", "y_3d_open_soft")
        p_lgb_rk, info_lgb_rk = train_predict_lgb_rank_3d(
            X_sel[tr_rk], dates_ns[tr_rk], targets["y_3d_open_soft"][tr_rk],
            X_sel[va_rk], dates_ns[va_rk], targets["y_3d_open_soft"][va_rk],
            X_te, seeds=seeds, n_jobs=args.n_jobs, smoke=args.smoke,
        )

        # Model 6: cat_open_3d (CatBoost RMSE on cs_z(y_3d_open))
        tr_c3, va_c3, sp_c3 = _split_indices("y_3d_open_csz", "y_3d_open_csz")
        p_cat_3d, info_cat_3d = train_predict_catboost(
            X_sel[tr_c3], targets["y_3d_open_csz"][tr_c3],
            X_sel[va_c3], targets["y_3d_open_csz"][va_c3],
            X_te, seeds=seeds, thread_count=args.n_jobs, use_gpu=use_gpu, smoke=args.smoke,
        )

        # Model 7: cat_szneut_3d (CatBoost RMSE on cs_z(y_3d_open_szneut))
        tr_csz, va_csz, sp_csz = _split_indices("y_3d_open_szneut_csz", "y_3d_open_szneut_csz")
        p_cat_sz, info_cat_sz = train_predict_catboost(
            X_sel[tr_csz], targets["y_3d_open_szneut_csz"][tr_csz],
            X_sel[va_csz], targets["y_3d_open_szneut_csz"][va_csz],
            X_te, seeds=seeds, thread_count=args.n_jobs, use_gpu=use_gpu, smoke=args.smoke,
        )

        preds_dict = {
            "lgb_open_1d": p_lgb_1d,
            "lgb_open_3d": p_lgb_3d,
            "lgb_open_5d": p_lgb_5d,
            "lgb_szneut_3d": p_lgb_sz,
            "lgb_rank_3d": p_lgb_rk,
            "cat_open_3d": p_cat_3d,
            "cat_szneut_3d": p_cat_sz,
        }
        p_open_bl, p_sz_bl = compute_fixed_blends(te_dates_ns, preds_dict)

        fold_df = pd.DataFrame(
            {
                "date": te_dates_dt,
                "code": codes_arr[te_pos],
                "fold": fold.name,
                "lgb_open_1d": p_lgb_1d.astype(np.float32),
                "lgb_open_3d": p_lgb_3d.astype(np.float32),
                "lgb_open_5d": p_lgb_5d.astype(np.float32),
                "lgb_szneut_3d": p_lgb_sz.astype(np.float32),
                "lgb_rank_3d": p_lgb_rk.astype(np.float32),
                "cat_open_3d": p_cat_3d.astype(np.float32),
                "cat_szneut_3d": p_cat_sz.astype(np.float32),
                "gbdt_open_blend": p_open_bl.astype(np.float32),
                "gbdt_szneut_blend": p_sz_bl.astype(np.float32),
            }
        )

        for c in ALL_PRED_COLS:
            assert np.isfinite(fold_df[c].to_numpy()).all(), f"Non-finite prediction in {fold.name}:{c}!"

        y_te_1o = targets["y_1d_open"][te_pos]
        y_te_3o = targets["y_3d_open"][te_pos]
        y_te_5o = targets["y_5d_open"][te_pos]
        y_te_sz = targets["y_3d_open_szneut"][te_pos]

        ic_map = {
            "lgb_open_1d_vs_y1d_open": daily_rank_ic_from_arrays(te_dates_ns, p_lgb_1d, y_te_1o),
            "lgb_open_3d_vs_y3d_open": daily_rank_ic_from_arrays(te_dates_ns, p_lgb_3d, y_te_3o),
            "lgb_open_5d_vs_y5d_open": daily_rank_ic_from_arrays(te_dates_ns, p_lgb_5d, y_te_5o),
            "lgb_szneut_3d_vs_y3d_szneut": daily_rank_ic_from_arrays(te_dates_ns, p_lgb_sz, y_te_sz),
            "lgb_rank_3d_vs_y3d_open": daily_rank_ic_from_arrays(te_dates_ns, p_lgb_rk, y_te_3o),
            "cat_open_3d_vs_y3d_open": daily_rank_ic_from_arrays(te_dates_ns, p_cat_3d, y_te_3o),
            "cat_szneut_3d_vs_y3d_szneut": daily_rank_ic_from_arrays(te_dates_ns, p_cat_sz, y_te_sz),
            "gbdt_open_blend_vs_y3d_open": daily_rank_ic_from_arrays(te_dates_ns, p_open_bl, y_te_3o),
            "gbdt_szneut_blend_vs_y3d_szneut": daily_rank_ic_from_arrays(te_dates_ns, p_sz_bl, y_te_sz),
        }

        elapsed = time.time() - t0
        print(
            f"[Fold {fold.fold_id:2d}/{len(all_folds)} {fold.name}] {elapsed:5.1f}s | "
            f"o1d={ic_map['lgb_open_1d_vs_y1d_open']:+.4f} o3d={ic_map['lgb_open_3d_vs_y3d_open']:+.4f} "
            f"o5d={ic_map['lgb_open_5d_vs_y5d_open']:+.4f} sz3={ic_map['lgb_szneut_3d_vs_y3d_szneut']:+.4f} "
            f"rk3={ic_map['lgb_rank_3d_vs_y3d_open']:+.4f} c3={ic_map['cat_open_3d_vs_y3d_open']:+.4f} "
            f"csz={ic_map['cat_szneut_3d_vs_y3d_szneut']:+.4f} | "
            f"OPEN_BL={ic_map['gbdt_open_blend_vs_y3d_open']:+.4f} SZ_BL={ic_map['gbdt_szneut_blend_vs_y3d_szneut']:+.4f}",
            flush=True,
        )

        fold_audit: dict[str, Any] = {
            **asdict(fold),
            "schema_version": SCHEMA_VERSION,
            "feature_set_name": selected_set_name,
            "feature_cols_hash": sel_feat_hash,
            "seeds": list(seeds),
            "smoke": bool(args.smoke),
            "test_rows": int(len(te_pos)),
            "actual_splits": {
                "lgb_open_1d": sp_1,
                "lgb_open_3d": sp_3,
                "lgb_open_5d": sp_5,
                "lgb_szneut_3d": sp_sz,
                "lgb_rank_3d": sp_rk,
                "cat_open_3d": sp_c3,
                "cat_szneut_3d": sp_csz,
            },
            "row_counts": {
                "tr_1d": int(len(tr_1)), "va_1d": int(len(va_1)),
                "tr_3d": int(len(tr_3)), "va_3d": int(len(va_3)),
                "tr_5d": int(len(tr_5)), "va_5d": int(len(va_5)),
                "tr_sz": int(len(tr_sz)), "va_sz": int(len(va_sz)),
                "tr_rk": int(len(tr_rk)), "va_rk": int(len(va_rk)),
                "tr_c3": int(len(tr_c3)), "va_c3": int(len(va_c3)),
                "tr_csz": int(len(tr_csz)), "va_csz": int(len(va_csz)),
            },
            "model_info": {
                "lgb_open_1d": info_lgb_1d,
                "lgb_open_3d": info_lgb_3d,
                "lgb_open_5d": info_lgb_5d,
                "lgb_szneut_3d": info_lgb_sz,
                "lgb_rank_3d": info_lgb_rk,
                "cat_open_3d": info_cat_3d,
                "cat_szneut_3d": info_cat_sz,
            },
            "fold_oos_rank_ic": {k: (round(v, 5) if np.isfinite(v) else None) for k, v in ic_map.items()},
            "elapsed_sec": round(elapsed, 2),
        }

        # Atomic per-fold checkpoint write
        ck_pred_p, ck_audit_p = _checkpoint_paths(checkpoint_dir, fold)
        atomic_write_parquet(ck_pred_p, fold_df)
        atomic_write_json(ck_audit_p, fold_audit)

        fold_pred_frames.append(fold_df)
        fold_audit_records.append(fold_audit)
        gc.collect()

    # 6. Concatenate, validate, and save `pred_gbdt_oof.parquet` atomically
    pred_oof = pd.concat(fold_pred_frames, ignore_index=True)
    pred_oof = pred_oof.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)

    assert not pred_oof.duplicated(subset=["date", "code"]).any(), "Duplicate (date, code) rows in pred_gbdt_oof!"
    assert pred_oof["fold"].nunique() == len(selected_folds), (
        f"Expected {len(selected_folds)} unique folds in pred_gbdt_oof, got {pred_oof['fold'].nunique()}"
    )
    for c in ALL_PRED_COLS:
        arr = pred_oof[c].to_numpy()
        assert np.isfinite(arr).all(), f"Non-finite values in final pred_gbdt_oof[{c}]!"

    out_pred = out_dir / "pred_gbdt_oof.parquet"
    atomic_write_parquet(out_pred, pred_oof)
    print(f"\nSaved GBDT OOS predictions atomically -> {out_pred} | shape={pred_oof.shape}", flush=True)

    # 7. Diagnostics: IC/ICIR + Decile Monotonicity (D1..D10 + Top5%) across Bot400 / Bot800 / Bot1500
    t_diag = time.time()
    all_te_pos = np.concatenate(te_positions_all)
    # Align diagnostics strictly with pred_oof row order (all_te_pos sorted by date, code matches pred_oof)
    all_te_pos.sort()
    oof_dates_dt = dates_dt[all_te_pos]
    oof_dates_ns = oof_dates_dt.asi8
    assert len(oof_dates_dt) == len(pred_oof), "Row alignment mismatch between pred_oof and targets!"
    assert (pred_oof["date"].to_numpy() == oof_dates_dt.to_numpy()).all(), "Date alignment mismatch in pred_oof!"
    assert (pred_oof["code"].to_numpy() == codes_arr[all_te_pos]).all(), "Code alignment mismatch in pred_oof!"

    eval_targets = {
        "y_1d_open": targets["y_1d_open"][all_te_pos],
        "y_3d_open": targets["y_3d_open"][all_te_pos],
        "y_5d_open": targets["y_5d_open"][all_te_pos],
        "y_3d_open_szneut": targets["y_3d_open_szneut"][all_te_pos],
    }

    model_metrics: dict[str, Any] = {}
    for m in ALL_PRED_COLS:
        model_metrics[m] = evaluate_signal_summary(oof_dates_dt, pred_oof[m].to_numpy(dtype=np.float64), eval_targets)

    oof_years = oof_dates_dt.year.to_numpy()
    max_oof_yr = int(oof_years.max()) if len(oof_years) else 2026
    period_masks: dict[str, np.ndarray] = {
        "2020-2022_IS": (oof_years >= 2020) & (oof_years <= 2022),
        f"2023-{max_oof_yr}_OOS": oof_years >= 2023,
        f"2020-{max_oof_yr}": np.ones(len(oof_years), dtype=bool),
    }

    decile_monotonicity: dict[str, Any] = {}
    for m in ALL_PRED_COLS:
        m_scores = pred_oof[m].to_numpy(dtype=np.float64)
        decile_monotonicity[m] = {}
        for pname, pmask_full in pool_masks.items():
            pmask_oof = pmask_full[all_te_pos]
            decile_monotonicity[m][pname] = {}
            for per_name, per_mask in period_masks.items():
                comb_mask = pmask_oof & per_mask
                if not comb_mask.any():
                    continue
                decile_monotonicity[m][pname][per_name] = {
                    "y_3d_open": compute_decile_monotonicity(
                        oof_dates_ns, m_scores, eval_targets["y_3d_open"], comb_mask
                    ),
                    "y_3d_open_szneut": compute_decile_monotonicity(
                        oof_dates_ns, m_scores, eval_targets["y_3d_open_szneut"], comb_mask
                    ),
                }

    corr_matrix = compute_cross_model_spearman(oof_dates_ns, pred_oof, ALL_PRED_COLS)
    print(f"Diagnostics computed in {time.time() - t_diag:.2f}s", flush=True)

    # Print concise headline summary
    print("\n=== SmallCap V2 GBDT Headline Diagnostics (y_3d_open Rank IC & Bot400 Monotonicity) ===", flush=True)
    for m in ALL_PRED_COLS:
        mm = model_metrics[m]
        is_ric = mm.get("2020-2022_IS", {}).get("y_3d_open_rank_ic")
        oos_ric = mm.get("2023-2026_OOS", {}).get("y_3d_open_rank_ic")
        b4_oos = decile_monotonicity.get(m, {}).get("in_bot400", {}).get("2023-2026_OOS", {}).get("y_3d_open", {})
        mono = b4_oos.get("monotonicity_spearman")
        d10_d8 = b4_oos.get("D10_minus_D8")
        t5_ew = b4_oos.get("Top5pct_minus_ew")
        print(
            f"  {m:18s} | IS_RIC={str(is_ric):>8s} | OOS_RIC={str(oos_ric):>8s} | "
            f"Bot400 OOS mono={str(mono):>7s} D10-D8={str(d10_d8):>9s} Top5-EW={str(t5_ew):>9s}",
            flush=True,
        )

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data_dir),
        "dataset_path": str(ds_path),
        "pred_oof_path": str(out_pred),
        "total_elapsed_sec": round(time.time() - t_global, 2),
        "config": {
            "n_jobs": int(args.n_jobs),
            "use_gpu_requested": bool(args.use_gpu),
            "catboost_gpu_active": bool(use_gpu),
            "smoke": bool(args.smoke),
            "skip_ablation": bool(args.skip_ablation),
            "seeds": list(seeds),
            "n_folds_total": len(all_folds),
            "folds_run": [f.name for f in selected_folds],
            "min_strict_td_between": MIN_STRICT_TD_BETWEEN,
            "min_purge_cal_days": MIN_PURGE_CAL_DAYS,
        },
        "feature_selection": {
            "selected_set": selected_set_name,
            "selected_feature_count": len(selected_feats),
            "selected_feature_hash": sel_feat_hash,
            "base42_feature_count": len(base_feats),
            "full_feature_count": len(full_feats),
            "base42_features": base_feats,
            "selected_features": selected_feats,
        },
        "ablation": ablation_result,
        "oof_summary": {
            "rows": int(len(pred_oof)),
            "unique_dates": int(pred_oof["date"].nunique()),
            "unique_codes": int(pred_oof["code"].nunique()),
            "min_date": str(pred_oof["date"].min().date()),
            "max_date": str(pred_oof["date"].max().date()),
            "folds": sorted(pred_oof["fold"].unique().tolist()),
            "columns": list(pred_oof.columns),
        },
        "folds": fold_audit_records,
        "model_metrics": model_metrics,
        "decile_monotonicity": decile_monotonicity,
        "cross_model_spearman_corr": corr_matrix,
    }

    out_metrics = out_dir / "gbdt_metrics.json"
    atomic_write_json(out_metrics, payload)
    print(f"Saved GBDT metrics JSON atomically -> {out_metrics} (total {time.time() - t_global:.1f}s)", flush=True)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    default_jobs = min(os.cpu_count() or 4, 8)
    parser = argparse.ArgumentParser(
        description="SmallCap V2 14-Fold Expanding Walk-Forward GBDT Suite (Standalone / Colab-Ready)"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing small_cap_v2_dataset.parquet and optional small_cap_v2_meta.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for pred_gbdt_oof.parquet, gbdt_metrics.json, and checkpoints (defaults to --data-dir)",
    )
    parser.add_argument("--n-jobs", type=int, default=default_jobs, help="CPU threads for LightGBM / CatBoost CPU")
    parser.add_argument("--use-gpu", action="store_true", help="Enable CatBoost GPU task_type='GPU' when CUDA available")
    parser.add_argument(
        "--folds",
        type=str,
        default=None,
        help="Optional subset of folds (e.g. '1,2', '1-6', or '2020H1,2020H2')",
    )
    parser.add_argument(
        "--skip-ablation",
        action="store_true",
        help="Skip IS 2020-2022 Base42 vs Full105 feature ablation and use full feature set",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast tiny smoke mode (1 seed, few trees, first 2 folds unless --folds specified)",
    )
    parser.add_argument(
        "--force-feature-set",
        choices=("auto_is", "base42", "full105"),
        default="auto_is",
        help="Override IS ablation feature set selection (default: auto_is)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional custom directory for per-fold resumable checkpoints",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore any existing fold checkpoints and retrain from scratch",
    )
    parser.add_argument(
        "--allow-partial-years",
        action="store_true",
        help="Allow calendars shorter than full 2020H1..2026H2 (for synthetic tests)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    train_pipeline(args)


if __name__ == "__main__":
    main()
