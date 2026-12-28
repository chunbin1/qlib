"""Semi-annual expanding-window rolling retrain vs static training backtest on dynamic CSI300.

Implements strict leakage-free semi-annual rolling retraining (8 folds covering 2023-01-01 ~ 2026-11-26)
for both LightGBM (Alpha158, 158 features) and Transformer (Alpha158 top-20 features, step_len=20, seed=0),
and compares full-period (2023-2026) and annual (2023/2024/2025/2026) out-of-sample backtest performance
against the static baseline trained on 2015-2021 / validated on 2022.

Usage:
    # 1) Train 8-fold LightGBM locally (macOS: set KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1)
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 python backtest_rolling.py --mode train-lgb

    # 2) Train 8-fold Transformer on GPU host
    python backtest_rolling.py --mode train-transformer --output-dir ~/.qlib/models/rolling_2023_2026

    # 3) Run strict static vs rolling comparison backtest & write JSON summary
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 python backtest_rolling.py --mode backtest
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import qlib
from qlib.backtest import backtest, executor
from qlib.constant import REG_CN
from qlib.contrib.evaluate import risk_analysis
from qlib.contrib.strategy import TopkDropoutStrategy
from qlib.data import D
from qlib.data.dataset.handler import DataHandlerLP
from qlib.utils import init_instance_by_config

REPO_ROOT = Path(__file__).resolve().parent.parent
QLIB_DATA_DIR = Path("~/.qlib/qlib_data/cn_data_csi300").expanduser()
DEFAULT_ROLLING_DIR = Path("~/.qlib/models/rolling_2023_2026").expanduser()
DEFAULT_SUMMARY_JSON = REPO_ROOT / "outputs" / "daily_picks" / "rolling_semi_annual_summary.json"

STATIC_TRANSFORMER_PRED = Path("~/.qlib/models/csi300_transformer/ref_pred.pkl").expanduser()
STATIC_LIGHTGBM_PRED = Path("~/.qlib/models/csi300_lightgbm/ref_pred.pkl").expanduser()
STATIC_LABEL_PKL = (
    REPO_ROOT / "mlruns" / "800841511939606181" / "1e06e7f599e04a088081c7bc2cce8296" / "artifacts" / "label.pkl"
)

OOS_START = "2023-01-01"
MIN_PURGE_CALENDAR_DAYS = 7
MIN_PURGE_TRADING_DAYS = 3  # Label is Ref($close, -2)/Ref($close, -1) - 1 => depends on T+1, T+2


def resolve_oos_end(
    rolling_dir: Path | None = None,
    qlib_dir: Path = QLIB_DATA_DIR,
    explicit_end: str | None = None,
) -> str:
    """Resolve effective OOS end date dynamically from rolling predictions & Qlib calendar."""
    candidates: list[pd.Timestamp] = []
    cal_path = qlib_dir / "calendars" / "day.txt"
    if cal_path.is_file():
        cal_lines = [d.strip() for d in cal_path.read_text(encoding="utf-8").splitlines() if d.strip()]
        if cal_lines:
            candidates.append(pd.Timestamp(cal_lines[-1]))
    if rolling_dir is not None:
        for fname in ("pred_transformer.pkl", "pred_lightgbm.pkl"):
            p = rolling_dir / fname
            if p.is_file():
                df = load_pred_df(p)
                if not df.empty:
                    candidates.append(df.index.get_level_values(0).max())
    if explicit_end is not None:
        candidates.append(pd.Timestamp(explicit_end))
    if not candidates:
        raise RuntimeError(f"Cannot resolve OOS end date from {qlib_dir} / {rolling_dir}")
    return min(candidates).strftime("%Y-%m-%d")


def build_annual_windows(start_date: str = OOS_START, end_date: str | None = None) -> list[tuple[str, str, str]]:
    eff_end = end_date or resolve_oos_end()
    start_year = int(start_date[:4])
    end_year = int(eff_end[:4])
    windows: list[tuple[str, str, str]] = [(f"{start_year}-{end_year}", start_date, eff_end)]
    for yr in range(start_year, end_year + 1):
        s_dt = start_date if yr == start_year else f"{yr}-01-01"
        e_dt = eff_end if yr == end_year else f"{yr}-12-31"
        windows.append((str(yr), s_dt, e_dt))
    return windows


@dataclass(frozen=True)
class RollingFold:
    fold_id: int
    name: str
    train_start: str
    train_end: str
    valid_start: str
    valid_end: str
    test_start: str
    test_end: str


ROLLING_FOLDS_2020_2022: tuple[RollingFold, ...] = (
    RollingFold(-5, "2020H1", "2015-01-01", "2018-12-20", "2019-01-01", "2019-12-20", "2020-01-01", "2020-06-30"),
    RollingFold(-4, "2020H2", "2015-01-01", "2019-06-20", "2019-07-01", "2020-06-20", "2020-07-01", "2020-12-31"),
    RollingFold(-3, "2021H1", "2015-01-01", "2019-12-20", "2020-01-01", "2020-12-20", "2021-01-01", "2021-06-30"),
    RollingFold(-2, "2021H2", "2015-01-01", "2020-06-20", "2020-07-01", "2021-06-20", "2021-07-01", "2021-12-31"),
    RollingFold(-1, "2022H1", "2015-01-01", "2020-12-20", "2021-01-01", "2021-12-20", "2022-01-01", "2022-06-30"),
    RollingFold(0, "2022H2", "2015-01-01", "2021-06-20", "2021-07-01", "2022-06-20", "2022-07-01", "2022-12-31"),
)

ROLLING_FOLDS: tuple[RollingFold, ...] = (
    RollingFold(1, "2023H1", "2015-01-01", "2021-12-20", "2022-01-01", "2022-12-20", "2023-01-01", "2023-06-30"),
    RollingFold(2, "2023H2", "2015-01-01", "2022-06-20", "2022-07-01", "2023-06-20", "2023-07-01", "2023-12-31"),
    RollingFold(3, "2024H1", "2015-01-01", "2022-12-20", "2023-01-01", "2023-12-20", "2024-01-01", "2024-06-30"),
    RollingFold(4, "2024H2", "2015-01-01", "2023-06-20", "2023-07-01", "2024-06-20", "2024-07-01", "2024-12-31"),
    RollingFold(5, "2025H1", "2015-01-01", "2023-12-20", "2024-01-01", "2024-12-20", "2025-01-01", "2025-06-30"),
    RollingFold(6, "2025H2", "2015-01-01", "2024-06-20", "2024-07-01", "2025-06-20", "2025-07-01", "2025-12-31"),
    RollingFold(7, "2026H1", "2015-01-01", "2024-12-20", "2025-01-01", "2025-12-20", "2026-01-01", "2026-06-30"),
    RollingFold(8, "2026H2", "2015-01-01", "2025-06-20", "2025-07-01", "2026-06-20", "2026-07-01", "2026-11-26"),
)

ROLLING_FOLDS_2020_2026: tuple[RollingFold, ...] = ROLLING_FOLDS_2020_2022 + ROLLING_FOLDS

FOLD_SETS: dict[str, tuple[RollingFold, ...]] = {
    "2020-2022": ROLLING_FOLDS_2020_2022,
    "2023-2026": ROLLING_FOLDS,
    "2020-2026": ROLLING_FOLDS_2020_2026,
}


def build_dynamic_rolling_folds(
    base_folds: tuple[RollingFold, ...] = ROLLING_FOLDS_2020_2026,
    *,
    end_date: str | None = None,
) -> tuple[RollingFold, ...]:
    """Preserve all pre-2027 historical rolling folds verbatim and dynamically extend semi-annually beyond 2026-12-31."""
    if not end_date or str(end_date) <= "2026-12-31":
        return tuple(base_folds)
    out = list(base_folds)
    max_yr = int(str(end_date)[:4])
    next_id = max(f.fold_id for f in out) + 1 if out else 1
    for yr in range(2027, max_yr + 1):
        out.append(
            RollingFold(
                next_id,
                f"{yr}H1",
                "2015-01-01",
                f"{yr - 2}-12-20",
                f"{yr - 1}-01-01",
                f"{yr - 1}-12-20",
                f"{yr}-01-01",
                min(f"{yr}-06-30", str(end_date)),
            )
        )
        next_id += 1
        if str(end_date) >= f"{yr}-07-01":
            out.append(
                RollingFold(
                    next_id,
                    f"{yr}H2",
                    "2015-01-01",
                    f"{yr - 1}-06-20",
                    f"{yr - 1}-07-01",
                    f"{yr}-06-20",
                    f"{yr}-07-01",
                    min(f"{yr}-12-31", str(end_date)),
                )
            )
            next_id += 1
    return tuple(out)

# Hyperparameters strictly matching:
# - examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158_2023_2026.yaml
# - examples/benchmarks/Transformer/workflow_config_transformer_Alpha158_2023_2026.yaml
LGB_MODEL_KWARGS: dict[str, Any] = {
    "loss": "mse",
    "colsample_bytree": 0.8879,
    "learning_rate": 0.2,
    "subsample": 0.8789,
    "lambda_l1": 205.6999,
    "lambda_l2": 580.9768,
    "max_depth": 8,
    "num_leaves": 210,
    "num_threads": 8,
}

TRANSFORMER_FEATURES: list[str] = [
    "RESI5",
    "WVMA5",
    "RSQR5",
    "KLEN",
    "RSQR10",
    "CORR5",
    "CORD5",
    "CORR10",
    "ROC60",
    "RESI10",
    "VSTD5",
    "RSQR60",
    "CORR60",
    "WVMA60",
    "STD5",
    "RSQR20",
    "CORD60",
    "CORD10",
    "CORR20",
    "KLOW",
]

TRANSFORMER_MODEL_KWARGS: dict[str, Any] = {
    "seed": 0,
    "n_jobs": 8,
}


def get_trading_calendar() -> tuple[pd.DatetimeIndex, dict[pd.Timestamp, int]]:
    cal = pd.DatetimeIndex(D.calendar(freq="day"))
    cal_map = {ts: i for i, ts in enumerate(cal)}
    return cal, cal_map


def assert_fold_schedule_no_leakage(
    folds: tuple[RollingFold, ...],
    cal: pd.DatetimeIndex,
    cal_map: dict[pd.Timestamp, int],
) -> list[dict[str, Any]]:
    """Explicitly assert all schedule-level anti-leakage redlines across the given semi-annual folds."""
    assert len(folds) >= 1, "Fold schedule must not be empty"
    oos_start = folds[0].test_start
    oos_end = folds[-1].test_end

    audit_rows: list[dict[str, Any]] = []
    covered_dates: list[pd.Timestamp] = []

    for i, f in enumerate(folds):
        tr_s, tr_e = pd.Timestamp(f.train_start), pd.Timestamp(f.train_end)
        va_s, va_e = pd.Timestamp(f.valid_start), pd.Timestamp(f.valid_end)
        te_s, te_e = pd.Timestamp(f.test_start), pd.Timestamp(f.test_end)

        assert tr_s < tr_e, f"Fold {f.name}: invalid train range"
        assert va_s < va_e, f"Fold {f.name}: invalid valid range"
        assert te_s < te_e, f"Fold {f.name}: invalid test range"

        # Redline 1: Calendar purge gap >= 7 days
        tv_cal_gap = (va_s - tr_e).days
        vt_cal_gap = (te_s - va_e).days
        assert tv_cal_gap >= MIN_PURGE_CALENDAR_DAYS, (
            f"Fold {f.name}: train->valid calendar gap {tv_cal_gap}d < {MIN_PURGE_CALENDAR_DAYS}d"
        )
        assert vt_cal_gap >= MIN_PURGE_CALENDAR_DAYS, (
            f"Fold {f.name}: valid->test calendar gap {vt_cal_gap}d < {MIN_PURGE_CALENDAR_DAYS}d"
        )

        # Redline 1b: Trading-day purge gap >= 3 trading days (so T+2 label never touches next split)
        tr_dates = cal[(cal >= tr_s) & (cal <= tr_e)]
        va_dates = cal[(cal >= va_s) & (cal <= va_e)]
        te_dates = cal[(cal >= te_s) & (cal <= te_e)]
        assert len(tr_dates) > 0 and len(va_dates) > 0 and len(te_dates) > 0

        tv_td_gap = cal_map[va_dates[0]] - cal_map[tr_dates[-1]]
        vt_td_gap = cal_map[te_dates[0]] - cal_map[va_dates[-1]]
        assert tv_td_gap >= MIN_PURGE_TRADING_DAYS, (
            f"Fold {f.name}: train->valid trading-day gap {tv_td_gap} < {MIN_PURGE_TRADING_DAYS}"
        )
        assert vt_td_gap >= MIN_PURGE_TRADING_DAYS, (
            f"Fold {f.name}: valid->test trading-day gap {vt_td_gap} < {MIN_PURGE_TRADING_DAYS}"
        )

        # Non-overlapping test windows
        if i > 0:
            prev_te_e = pd.Timestamp(folds[i - 1].test_end)
            assert prev_te_e < te_s, f"Fold {f.name} overlaps previous fold {folds[i - 1].name}"

        covered_dates.extend(te_dates.tolist())
        audit_rows.append(
            {
                "fold_id": f.fold_id,
                "name": f.name,
                "train_range": [f.train_start, f.train_end],
                "valid_range": [f.valid_start, f.valid_end],
                "test_range": [f.test_start, f.test_end],
                "train_last_td": str(tr_dates[-1].date()),
                "valid_first_td": str(va_dates[0].date()),
                "valid_last_td": str(va_dates[-1].date()),
                "test_first_td": str(te_dates[0].date()),
                "test_last_td": str(te_dates[-1].date()),
                "train_to_valid_calendar_days": tv_cal_gap,
                "valid_to_test_calendar_days": vt_cal_gap,
                "train_to_valid_trading_days": tv_td_gap,
                "valid_to_test_trading_days": vt_td_gap,
                "test_trading_days": int(len(te_dates)),
            }
        )

    expected_oos_dates = cal[(cal >= pd.Timestamp(oos_start)) & (cal <= pd.Timestamp(oos_end))]
    covered_idx = pd.DatetimeIndex(covered_dates)
    assert not covered_idx.has_duplicates, "Duplicate trading dates across rolling fold test windows!"
    assert covered_idx.equals(expected_oos_dates), (
        f"Fold test dates ({len(covered_idx)}) do not exactly cover OOS trading calendar ({len(expected_oos_dates)})"
    )
    return audit_rows


def assert_handler_no_leakage(dataset: Any, fold: RollingFold, expect_robust_norm: bool) -> dict[str, Any]:
    """Redline 3: Assert per-fold handler end_time and normalizer fit window strictly respect fold boundaries."""
    handler = dataset.handler
    assert pd.Timestamp(handler.start_time) == pd.Timestamp(fold.train_start), (
        f"Fold {fold.name}: handler.start_time={handler.start_time} != {fold.train_start}"
    )
    assert pd.Timestamp(handler.end_time) == pd.Timestamp(fold.test_end), (
        f"Fold {fold.name}: handler.end_time={handler.end_time} != {fold.test_end}"
    )

    fitted_procs: list[dict[str, Any]] = []
    saw_robust_norm = False
    for proc in list(handler.infer_processors) + list(handler.learn_processors):
        cls_name = proc.__class__.__name__
        if cls_name == "RobustZScoreNorm":
            saw_robust_norm = True
        if hasattr(proc, "fit_start_time") and hasattr(proc, "fit_end_time"):
            assert proc.fit_start_time is not None and proc.fit_end_time is not None, (
                f"Fold {fold.name}: processor {cls_name} missing fit bounds"
            )
            assert pd.Timestamp(proc.fit_start_time) == pd.Timestamp(fold.train_start), (
                f"Fold {fold.name}: {cls_name}.fit_start_time={proc.fit_start_time} != {fold.train_start}"
            )
            assert pd.Timestamp(proc.fit_end_time) == pd.Timestamp(fold.train_end), (
                f"Fold {fold.name}: {cls_name}.fit_end_time={proc.fit_end_time} != {fold.train_end}"
            )
            fitted_procs.append(
                {
                    "class": cls_name,
                    "fit_start_time": str(pd.Timestamp(proc.fit_start_time).date()),
                    "fit_end_time": str(pd.Timestamp(proc.fit_end_time).date()),
                }
            )

    if expect_robust_norm:
        assert saw_robust_norm, f"Fold {fold.name}: expected RobustZScoreNorm in Transformer infer_processors"

    return {
        "handler_start_time": str(pd.Timestamp(handler.start_time).date()),
        "handler_end_time": str(pd.Timestamp(handler.end_time).date()),
        "fitted_processors": fitted_procs,
    }


def assert_split_dates_no_leakage(
    train_idx: pd.MultiIndex,
    valid_idx: pd.MultiIndex,
    test_idx: pd.MultiIndex,
    fold: RollingFold,
    cal_map: dict[pd.Timestamp, int],
) -> dict[str, Any]:
    """Assert actual prepared train/valid/test indices respect fold boundaries and label purge gaps."""
    tr_dts = pd.DatetimeIndex(train_idx.get_level_values("datetime").unique()).sort_values()
    va_dts = pd.DatetimeIndex(valid_idx.get_level_values("datetime").unique()).sort_values()
    te_dts = pd.DatetimeIndex(test_idx.get_level_values("datetime").unique()).sort_values()

    assert len(tr_dts) > 0 and len(va_dts) > 0 and len(te_dts) > 0
    assert tr_dts.max() <= pd.Timestamp(fold.train_end), f"Fold {fold.name}: train max {tr_dts.max()} > {fold.train_end}"
    assert va_dts.min() >= pd.Timestamp(fold.valid_start), (
        f"Fold {fold.name}: valid min {va_dts.min()} < {fold.valid_start}"
    )
    assert va_dts.max() <= pd.Timestamp(fold.valid_end), f"Fold {fold.name}: valid max {va_dts.max()} > {fold.valid_end}"
    assert te_dts.min() >= pd.Timestamp(fold.test_start), (
        f"Fold {fold.name}: test min {te_dts.min()} < {fold.test_start}"
    )
    assert te_dts.max() <= pd.Timestamp(fold.test_end), f"Fold {fold.name}: test max {te_dts.max()} > {fold.test_end}"

    tv_gap = cal_map[va_dts.min()] - cal_map[tr_dts.max()]
    vt_gap = cal_map[te_dts.min()] - cal_map[va_dts.max()]
    assert tv_gap >= MIN_PURGE_TRADING_DAYS, (
        f"Fold {fold.name}: actual train->valid trading-day gap {tv_gap} < {MIN_PURGE_TRADING_DAYS}"
    )
    assert vt_gap >= MIN_PURGE_TRADING_DAYS, (
        f"Fold {fold.name}: actual valid->test trading-day gap {vt_gap} < {MIN_PURGE_TRADING_DAYS}"
    )

    return {
        "train_rows": int(len(train_idx)),
        "valid_rows": int(len(valid_idx)),
        "test_rows": int(len(test_idx)),
        "actual_train_range": [str(tr_dts.min().date()), str(tr_dts.max().date())],
        "actual_valid_range": [str(va_dts.min().date()), str(va_dts.max().date())],
        "actual_test_range": [str(te_dts.min().date()), str(te_dts.max().date())],
        "actual_train_to_valid_td_gap": int(tv_gap),
        "actual_valid_to_test_td_gap": int(vt_gap),
    }


def assert_stitched_predictions(
    pred_df: pd.DataFrame,
    fold_audits: list[dict[str, Any]],
    cal: pd.DatetimeIndex,
    model_name: str,
    folds: tuple[RollingFold, ...] = ROLLING_FOLDS,
) -> dict[str, Any]:
    """Assert stitched OOS predictions have zero duplicates, zero NaNs, and exact fold coverage."""
    oos_start = folds[0].test_start
    oos_end = folds[-1].test_end
    expected_folds = len(folds)

    assert isinstance(pred_df, pd.DataFrame), f"{model_name}: pred must be a DataFrame"
    assert list(pred_df.columns) == ["score"], f"{model_name}: expected ['score'], got {list(pred_df.columns)}"
    assert list(pred_df.index.names) == ["datetime", "instrument"], (
        f"{model_name}: unexpected index names {pred_df.index.names}"
    )
    assert not pred_df.index.has_duplicates, f"{model_name}: duplicate (datetime, instrument) entries found!"
    assert not pred_df["score"].isna().any(), f"{model_name}: NaN scores found in stitched predictions!"
    assert np.isfinite(pred_df["score"].to_numpy()).all(), f"{model_name}: non-finite scores found!"

    dts = pd.DatetimeIndex(pred_df.index.get_level_values("datetime").unique()).sort_values()
    assert dts.min() >= pd.Timestamp(oos_start), f"{model_name}: min date {dts.min()} < {oos_start}"
    assert dts.max() <= pd.Timestamp(oos_end), f"{model_name}: max date {dts.max()} > {oos_end}"

    expected_oos_dates = cal[(cal >= pd.Timestamp(oos_start)) & (cal <= pd.Timestamp(oos_end))]
    assert dts.equals(expected_oos_dates), (
        f"{model_name}: prediction dates ({len(dts)}) != expected OOS dates ({len(expected_oos_dates)})"
    )

    if fold_audits:
        assert len(fold_audits) == expected_folds, (
            f"{model_name}: expected {expected_folds} fold audits, got {len(fold_audits)}"
        )
        fold_row_sum = sum(int(r["test_rows"]) for r in fold_audits)
        assert fold_row_sum == len(pred_df), (
            f"{model_name}: sum of fold rows ({fold_row_sum}) != stitched rows ({len(pred_df)})"
        )

    return {
        "model": model_name,
        "total_rows": int(len(pred_df)),
        "unique_dates": int(len(dts)),
        "min_date": str(dts.min().date()),
        "max_date": str(dts.max().date()),
        "folds_covered": len(fold_audits) if fold_audits else expected_folds,
        "has_duplicates": False,
        "has_nans": False,
    }


def load_feature_list_json(
    path: Path,
    folds: tuple[RollingFold, ...],
    cal_map: dict[pd.Timestamp, int],
    allow_unsafe: bool = False,
) -> tuple[list[str], dict[str, Any] | None]:
    """Load feature names and enforce fail-closed anti-leakage / horizon alignment."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if allow_unsafe:
        print(
            f"[WARNING] --allow-unsafe-feature-eval is enabled for {path}. "
            "Results may suffer from feature selection bias or horizon mismatch!",
            flush=True,
        )

    if isinstance(raw, list):
        if not allow_unsafe:
            raise ValueError(
                f"Plain factor list {path} lacks evaluation metadata (horizon/end_date). "
                "Pass a factor_eval_1d.json report or --allow-unsafe-feature-eval for exploratory runs."
            )
        return [str(x) for x in raw], None

    if isinstance(raw, dict) and isinstance(raw.get("factors"), list):
        meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
        horizon = meta.get("horizon")
        end_date = meta.get("end_date")
        earliest_test_start = min(pd.Timestamp(f.test_start) for f in folds)

        if not allow_unsafe:
            if horizon is None or end_date is None:
                raise ValueError(
                    f"Feature report {path} is missing required meta.horizon or meta.end_date (fail-closed). "
                    "Pass --allow-unsafe-feature-eval to override."
                )
            if int(horizon) != 1:
                raise ValueError(
                    f"Feature report {path} uses horizon={horizon}d, which mismatches LightGBM 1d label. "
                    "Pass a 1d report or --allow-unsafe-feature-eval to override."
                )
            end_ts = pd.Timestamp(end_date)
            # Enforce purge gap of MIN_PURGE_TRADING_DAYS (1d label Ref($close,-2)/Ref($close,-1)-1 uses T+1, T+2)
            cal_dates = sorted(cal_map.keys())
            end_candidates = [d for d in cal_dates if d <= end_ts]
            test_candidates = [d for d in cal_dates if d >= earliest_test_start]
            if not end_candidates or not test_candidates:
                raise ValueError(f"Cannot align end_date={end_date} or test_start={earliest_test_start.date()} to calendar.")
            td_gap = cal_map[test_candidates[0]] - cal_map[end_candidates[-1]]
            if td_gap < MIN_PURGE_TRADING_DAYS:
                raise ValueError(
                    f"Feature report {path} end_date={end_date} leaves only {td_gap} trading days before "
                    f"test_start={earliest_test_start.date()} (requires >= {MIN_PURGE_TRADING_DAYS} for 1d label purge). "
                    "Pass --allow-unsafe-feature-eval for exploratory runs."
                )

        keep = [
            str(f["name"])
            for f in raw["factors"]
            if f.get("status") == "effective" and f.get("redundant_of") is None
        ]
        if not keep:
            raise ValueError(f"No recommended effective non-redundant factors found in {path}")
        return keep, meta
    raise ValueError(f"Unsupported feature JSON format in {path}")


def build_lgb_dataset_config(fold: RollingFold, feature_list: list[str] | None = None) -> dict[str, Any]:
    handler_kwargs: dict[str, Any] = {
        "start_time": fold.train_start,
        "end_time": fold.test_end,
        "fit_start_time": fold.train_start,
        "fit_end_time": fold.train_end,
        "instruments": "csi300",
    }
    if feature_list:
        handler_kwargs["infer_processors"] = [
            {
                "class": "FilterCol",
                "kwargs": {
                    "fields_group": "feature",
                    "col_list": list(feature_list),
                },
            }
        ]
    return {
        "class": "DatasetH",
        "module_path": "qlib.data.dataset",
        "kwargs": {
            "handler": {
                "class": "Alpha158",
                "module_path": "qlib.contrib.data.handler",
                "kwargs": handler_kwargs,
            },
            "segments": {
                "train": [fold.train_start, fold.train_end],
                "valid": [fold.valid_start, fold.valid_end],
                "test": [fold.test_start, fold.test_end],
            },
        },
    }


def build_transformer_dataset_config(fold: RollingFold) -> dict[str, Any]:
    return {
        "class": "TSDatasetH",
        "module_path": "qlib.data.dataset",
        "kwargs": {
            "handler": {
                "class": "Alpha158",
                "module_path": "qlib.contrib.data.handler",
                "kwargs": {
                    "start_time": fold.train_start,
                    "end_time": fold.test_end,
                    "fit_start_time": fold.train_start,
                    "fit_end_time": fold.train_end,
                    "instruments": "csi300",
                    "infer_processors": [
                        {
                            "class": "FilterCol",
                            "kwargs": {
                                "fields_group": "feature",
                                "col_list": list(TRANSFORMER_FEATURES),
                            },
                        },
                        {
                            "class": "RobustZScoreNorm",
                            "kwargs": {
                                "fields_group": "feature",
                                "clip_outlier": True,
                            },
                        },
                        {
                            "class": "Fillna",
                            "kwargs": {
                                "fields_group": "feature",
                            },
                        },
                    ],
                    "learn_processors": [
                        {"class": "DropnaLabel"},
                        {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
                    ],
                    "label": ["Ref($close, -2) / Ref($close, -1) - 1"],
                },
            },
            "segments": {
                "train": [fold.train_start, fold.train_end],
                "valid": [fold.valid_start, fold.valid_end],
                "test": [fold.test_start, fold.test_end],
            },
            "step_len": 20,
        },
    }


def train_rolling_lightgbm(
    output_dir: Path,
    folds: tuple[RollingFold, ...] = ROLLING_FOLDS,
    feature_list: list[str] | None = None,
    feature_report_meta: dict[str, Any] | None = None,
) -> Path:
    cal, cal_map = get_trading_calendar()
    schedule_audit = assert_fold_schedule_no_leakage(folds, cal, cal_map)

    output_dir.mkdir(parents=True, exist_ok=True)
    fold_preds: list[pd.Series] = []
    fold_audits: list[dict[str, Any]] = []

    t_total = time.time()
    n_folds = len(folds)
    for idx, (fold, sched) in enumerate(zip(folds, schedule_audit), start=1):
        t0 = time.time()
        print(
            f"[LightGBM][Fold {idx}/{n_folds} (id={fold.fold_id}) {fold.name}] "
            f"train={fold.train_start}~{fold.train_end}, "
            f"valid={fold.valid_start}~{fold.valid_end}, "
            f"test={fold.test_start}~{fold.test_end}"
        )
        dataset = init_instance_by_config(build_lgb_dataset_config(fold, feature_list=feature_list))
        handler_audit = assert_handler_no_leakage(dataset, fold, expect_robust_norm=False)

        tr_df = dataset.prepare("train", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
        va_df = dataset.prepare("valid", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
        te_df = dataset.prepare("test", col_set="feature", data_key=DataHandlerLP.DK_I)
        split_audit = assert_split_dates_no_leakage(tr_df.index, va_df.index, te_df.index, fold, cal_map)
        del tr_df, va_df, te_df

        model = init_instance_by_config(
            {
                "class": "LGBModel",
                "module_path": "qlib.contrib.model.gbdt",
                "kwargs": copy.deepcopy(LGB_MODEL_KWARGS),
            }
        )
        model.fit(dataset)
        pred = model.predict(dataset)
        if isinstance(pred, pd.DataFrame):
            pred = pred.squeeze()
        pred = pred.rename("score")
        pred.index.names = ["datetime", "instrument"]

        assert len(pred) == split_audit["test_rows"], (
            f"Fold {fold.name}: pred rows {len(pred)} != test rows {split_audit['test_rows']}"
        )
        fold_preds.append(pred)

        elapsed = time.time() - t0
        best_iter = getattr(model.model, "best_iteration", None)
        print(
            f"  -> done in {elapsed:.1f}s | rows={len(pred)} | "
            f"best_iter={best_iter} | gaps(td): tr->va={split_audit['actual_train_to_valid_td_gap']}, "
            f"va->te={split_audit['actual_valid_to_test_td_gap']}"
        )
        fold_audits.append(
            {
                **sched,
                **handler_audit,
                **split_audit,
                "best_iteration": int(best_iter) if best_iter is not None else None,
                "elapsed_sec": round(elapsed, 2),
            }
        )

        del model, dataset
        gc.collect()

    stitched = pd.concat(fold_preds).sort_index().to_frame("score")
    stitched.index.names = ["datetime", "instrument"]
    stitch_audit = assert_stitched_predictions(stitched, fold_audits, cal, "rolling_lightgbm", folds=folds)

    out_pkl = output_dir / "pred_lightgbm.pkl"
    stitched.to_pickle(out_pkl)

    audit_path = output_dir / "audit_lightgbm.json"
    audit_payload = {
        "model": "LightGBM",
        "hyperparameters": LGB_MODEL_KWARGS,
        "feature_count": len(feature_list) if feature_list else 158,
        "feature_list": feature_list,
        "feature_report_meta": feature_report_meta,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_sec": round(time.time() - t_total, 2),
        "stitched_verification": stitch_audit,
        "folds": fold_audits,
    }
    audit_path.write_text(json.dumps(audit_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[LightGBM] Saved stitched predictions to {out_pkl} "
        f"(rows={len(stitched)}, dates={stitch_audit['unique_dates']}, elapsed={time.time() - t_total:.1f}s)"
    )
    return out_pkl


def train_rolling_transformer(
    output_dir: Path,
    filename: str = "pred_transformer.pkl",
    n_jobs: int = 8,
    folds: tuple[RollingFold, ...] = ROLLING_FOLDS,
) -> Path:
    import torch

    cal, cal_map = get_trading_calendar()
    schedule_audit = assert_fold_schedule_no_leakage(folds, cal, cal_map)

    output_dir.mkdir(parents=True, exist_ok=True)
    fold_preds: list[pd.Series] = []
    fold_audits: list[dict[str, Any]] = []

    t_total = time.time()
    print(f"[Transformer] torch={torch.__version__}, cuda_available={torch.cuda.is_available()}, n_jobs={n_jobs}")

    n_folds = len(folds)
    for idx, (fold, sched) in enumerate(zip(folds, schedule_audit), start=1):
        t0 = time.time()
        print(
            f"[Transformer][Fold {idx}/{n_folds} (id={fold.fold_id}) {fold.name}] "
            f"train={fold.train_start}~{fold.train_end}, "
            f"valid={fold.valid_start}~{fold.valid_end}, "
            f"test={fold.test_start}~{fold.test_end}"
        )
        dataset = init_instance_by_config(build_transformer_dataset_config(fold))
        handler_audit = assert_handler_no_leakage(dataset, fold, expect_robust_norm=True)

        dl_train = dataset.prepare("train", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
        dl_valid = dataset.prepare("valid", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
        dl_test = dataset.prepare("test", col_set=["feature", "label"], data_key=DataHandlerLP.DK_I)
        split_audit = assert_split_dates_no_leakage(
            dl_train.get_index(), dl_valid.get_index(), dl_test.get_index(), fold, cal_map
        )
        del dl_train, dl_valid, dl_test

        model_kwargs = copy.deepcopy(TRANSFORMER_MODEL_KWARGS)
        model_kwargs["n_jobs"] = n_jobs
        model = init_instance_by_config(
            {
                "class": "TransformerModel",
                "module_path": "qlib.contrib.model.pytorch_transformer_ts",
                "kwargs": model_kwargs,
            }
        )

        evals_result: dict[str, Any] = {}
        ckpt_path = output_dir / f"transformer_fold{fold.fold_id}_{fold.name}.pt"
        model.fit(dataset, evals_result=evals_result, save_path=str(ckpt_path))
        pred = model.predict(dataset)
        if isinstance(pred, pd.DataFrame):
            pred = pred.squeeze()
        pred = pred.rename("score")
        pred.index.names = ["datetime", "instrument"]

        assert len(pred) == split_audit["test_rows"], (
            f"Fold {fold.name}: pred rows {len(pred)} != test rows {split_audit['test_rows']}"
        )
        fold_preds.append(pred)

        elapsed = time.time() - t0
        val_hist = evals_result.get("valid", [])
        best_epoch = int(np.argmax(val_hist)) if val_hist else None
        best_val = float(np.max(val_hist)) if val_hist else None
        print(
            f"  -> done in {elapsed:.1f}s | device={model.device} | rows={len(pred)} | "
            f"epochs={len(val_hist)} | best_epoch={best_epoch} | "
            f"gaps(td): tr->va={split_audit['actual_train_to_valid_td_gap']}, "
            f"va->te={split_audit['actual_valid_to_test_td_gap']}"
        )
        fold_audits.append(
            {
                **sched,
                **handler_audit,
                **split_audit,
                "device": str(model.device),
                "epochs_run": int(len(val_hist)),
                "best_epoch": best_epoch,
                "best_val_score": best_val,
                "elapsed_sec": round(elapsed, 2),
            }
        )

        del model, dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    stitched = pd.concat(fold_preds).sort_index().to_frame("score")
    stitched.index.names = ["datetime", "instrument"]
    stitch_audit = assert_stitched_predictions(stitched, fold_audits, cal, "rolling_transformer", folds=folds)

    out_pkl = output_dir / filename
    stitched.to_pickle(out_pkl)

    audit_path = output_dir / "audit_transformer.json"
    audit_payload = {
        "model": "Transformer",
        "hyperparameters": {**TRANSFORMER_MODEL_KWARGS, "n_jobs": n_jobs, "step_len": 20, "d_feat": 20},
        "features": TRANSFORMER_FEATURES,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_sec": round(time.time() - t_total, 2),
        "stitched_verification": stitch_audit,
        "folds": fold_audits,
    }
    audit_path.write_text(json.dumps(audit_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[Transformer] Saved stitched predictions to {out_pkl} "
        f"(rows={len(stitched)}, dates={stitch_audit['unique_dates']}, elapsed={time.time() - t_total:.1f}s)"
    )
    return out_pkl


def cs_zscore(s: pd.Series) -> pd.Series:
    def _z(x: pd.Series) -> pd.Series:
        std = x.std()
        if pd.isna(std) or std == 0:
            return x * 0.0
        return ((x - x.mean()) / std).clip(-3.0, 3.0)

    return s.groupby(level=0, group_keys=False).apply(_z)


def cs_rank_pct(s: pd.Series) -> pd.Series:
    return s.groupby(level=0, group_keys=False).rank(pct=True)


def calc_rank_ic(signal: pd.Series, label: pd.Series) -> float:
    df = pd.concat([signal.rename("s"), label.rename("y")], axis=1).dropna()
    if df.empty:
        return float("nan")
    ics = df.groupby(level=0).apply(lambda g: g["s"].corr(g["y"], method="spearman"))
    return float(ics.mean())


def compute_metrics_from_report(report_slice: pd.DataFrame, signal_slice: pd.Series, label_slice: pd.Series) -> dict[str, Any]:
    net_ret = (report_slice["return"] - report_slice["cost"]).fillna(0.0)
    bench_ret = report_slice["bench"].fillna(0.0)
    excess_ret = net_ret - bench_ret

    strat_nav = (1.0 + net_ret).cumprod()
    bench_nav = (1.0 + bench_ret).cumprod()
    mdd = float((strat_nav / strat_nav.cummax() - 1.0).min())

    ra = risk_analysis(excess_ret, freq="day")
    ann_excess = float(ra.loc["annualized_return", "risk"])
    ir = float(ra.loc["information_ratio", "risk"])
    ex_mdd = float(ra.loc["max_drawdown", "risk"])

    return {
        "trading_days": int(len(report_slice)),
        "tot_ret": float(strat_nav.iloc[-1] - 1.0),
        "bench_ret": float(bench_nav.iloc[-1] - 1.0),
        "ann_excess": ann_excess,
        "ir": ir,
        "mdd": mdd,
        "ex_mdd": ex_mdd,
        "turnover": float(report_slice["turnover"].mean()),
        "rank_ic": calc_rank_ic(signal_slice, label_slice),
    }


def run_continuous_bt_with_annual_breakdown(
    signal: pd.Series,
    label: pd.Series,
    topk: int,
    n_drop: int,
    hold_thresh: int = 1,
    oos_end: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Run one continuous OOS backtest (matching backtest_ensemble.py exactly) and decompose by year."""
    eff_end = oos_end or signal.index.get_level_values(0).max().strftime("%Y-%m-%d")
    annual_windows = build_annual_windows(OOS_START, eff_end)
    strategy = TopkDropoutStrategy(
        signal=signal,
        topk=topk,
        n_drop=n_drop,
        hold_thresh=hold_thresh,
    )
    exec_obj = executor.SimulatorExecutor(time_per_step="day", generate_portfolio_metrics=True)
    portfolio_metric_dict, _ = backtest(
        start_time=OOS_START,
        end_time=eff_end,
        strategy=strategy,
        executor=exec_obj,
        benchmark="SH000300",
        account=100_000_000,
        exchange_kwargs={
            "limit_threshold": 0.095,
            "deal_price": "close",
            "open_cost": 0.00011,
            "close_cost": 0.00061,
            "min_cost": 0,
        },
    )
    report, _ = portfolio_metric_dict["1day"]
    sig_sorted = signal.sort_index()
    lbl_sorted = label.sort_index()

    results: dict[str, dict[str, Any]] = {}
    for win_name, s_dt, e_dt in annual_windows:
        rep_slice = report.loc[s_dt:e_dt]
        sig_slice = sig_sorted.loc[s_dt:e_dt]
        lbl_slice = lbl_sorted.loc[s_dt:e_dt]
        results[win_name] = compute_metrics_from_report(rep_slice, sig_slice, lbl_slice)
    return results


def load_pred_df(path: Path) -> pd.DataFrame:
    from cn_data_hub.io import read_pickle_compat

    obj = read_pickle_compat(path)
    if isinstance(obj, pd.Series):
        df = obj.to_frame("score")
    else:
        df = obj.copy()
        df.columns = ["score"]
    df.index.names = ["datetime", "instrument"]
    return df.sort_index()


def run_comparison_backtest(rolling_dir: Path, summary_json: Path) -> dict[str, Any]:
    cal, cal_map = get_trading_calendar()
    schedule_audit = assert_fold_schedule_no_leakage(ROLLING_FOLDS, cal, cal_map)

    roll_tr_path = rolling_dir / "pred_transformer.pkl"
    roll_lgb_path = rolling_dir / "pred_lightgbm.pkl"
    assert roll_tr_path.exists(), f"Missing rolling transformer predictions: {roll_tr_path}"
    assert roll_lgb_path.exists(), f"Missing rolling lightgbm predictions: {roll_lgb_path}"

    # Load and strictly assert rolling predictions
    roll_tr_df = load_pred_df(roll_tr_path)
    roll_lgb_df = load_pred_df(roll_lgb_path)

    lgb_audit_path = rolling_dir / "audit_lightgbm.json"
    tr_audit_path = rolling_dir / "audit_transformer.json"
    lgb_audit = json.loads(lgb_audit_path.read_text(encoding="utf-8")) if lgb_audit_path.exists() else {}
    tr_audit = json.loads(tr_audit_path.read_text(encoding="utf-8")) if tr_audit_path.exists() else {}

    roll_tr_ver = assert_stitched_predictions(roll_tr_df, tr_audit.get("folds", []), cal, "rolling_transformer")
    roll_lgb_ver = assert_stitched_predictions(roll_lgb_df, lgb_audit.get("folds", []), cal, "rolling_lightgbm")

    # Load static baseline predictions & labels, restricted to exact same OOS range
    oos_end = resolve_oos_end(rolling_dir=rolling_dir)
    annual_windows = build_annual_windows(OOS_START, oos_end)
    stat_tr_df = load_pred_df(STATIC_TRANSFORMER_PRED).loc[OOS_START:oos_end]
    stat_lgb_df = load_pred_df(STATIC_LIGHTGBM_PRED).loc[OOS_START:oos_end]
    if STATIC_LABEL_PKL.is_file():
        from cn_data_hub.io import read_pickle_compat

        lbl_s = read_pickle_compat(STATIC_LABEL_PKL).squeeze().sort_index().loc[OOS_START:oos_end].dropna()
    else:
        print(
            f"[backtest] STATIC_LABEL_PKL not found at {STATIC_LABEL_PKL}; "
            "computing 1d label from current qlib provider...",
            flush=True,
        )
        cal_full = pd.DatetimeIndex(D.calendar(start_time=OOS_START, end_time=None))
        oos_ts = pd.Timestamp(oos_end)
        after_oos = cal_full[cal_full > oos_ts]
        if len(after_oos) < 2:
            print(
                f"[WARNING] Only {len(after_oos)} trading day(s) available after oos_end={oos_end}; "
                "tail 1-2 days of fallback label may be NaN.",
                flush=True,
            )
        fetch_end = (
            str(after_oos[min(MIN_PURGE_TRADING_DAYS - 1, len(after_oos) - 1)].date())
            if len(after_oos) > 0
            else oos_end
        )
        lbl_df = D.features(
            D.instruments("csi300"),
            ["Ref($close, -2)/Ref($close, -1) - 1"],
            start_time=OOS_START,
            end_time=fetch_end,
        )
        lbl_s = lbl_df.swaplevel().sort_index().squeeze()
        lbl_s.index.names = ["datetime", "instrument"]
        lbl_s = lbl_s.loc[OOS_START:oos_end].dropna()
    lbl_s.index.names = ["datetime", "instrument"]

    # Assert exact index alignment across all 4 prediction series
    assert roll_tr_df.index.equals(roll_lgb_df.index), (
        f"Rolling Transformer ({len(roll_tr_df)}) and LightGBM ({len(roll_lgb_df)}) indices differ!"
    )
    assert stat_tr_df.index.equals(stat_lgb_df.index), "Static Transformer and LightGBM indices differ!"
    common_idx = roll_tr_df.index.intersection(stat_tr_df.index)
    assert len(common_idx) == len(roll_tr_df) == len(stat_tr_df), (
        f"Rolling ({len(roll_tr_df)}) vs Static ({len(stat_tr_df)}) index mismatch; common={len(common_idx)}"
    )

    def build_signals(tr_s: pd.Series, lgb_s: pd.Series) -> dict[str, tuple[str, pd.Series, int, int, int]]:
        tr_z, lgb_z = cs_zscore(tr_s), cs_zscore(lgb_s)
        tr_r, lgb_r = cs_rank_pct(tr_s), cs_rank_pct(lgb_s)
        return {
            "transformer_top50": ("Transformer 单模型 (Top50, Drop5)", tr_s, 50, 5, 1),
            "lightgbm_top50": ("LightGBM 单模型 (Top50, Drop5)", lgb_s, 50, 5, 1),
            "zscore70_top50": ("双模型 ZScore 70/30 (Top50, Drop5)", 0.7 * tr_z + 0.3 * lgb_z, 50, 5, 1),
            "rank50_top50": ("双模型 Rank 50/50 (Top50, Drop5)", 0.5 * tr_r + 0.5 * lgb_r, 50, 5, 1),
            "rank50_top20": ("双模型 Rank 50/50 (Top20, Drop2)", 0.5 * tr_r + 0.5 * lgb_r, 20, 2, 1),
        }

    stat_signals = build_signals(stat_tr_df["score"].loc[common_idx], stat_lgb_df["score"].loc[common_idx])
    roll_signals = build_signals(roll_tr_df["score"].loc[common_idx], roll_lgb_df["score"].loc[common_idx])

    comparison: dict[str, Any] = {}
    for key in stat_signals:
        label_name, stat_sig, topk, n_drop, hold_thresh = stat_signals[key]
        _, roll_sig, _, _, _ = roll_signals[key]

        print(f"[Backtest] Running {label_name} (static vs rolling)...")
        stat_res = run_continuous_bt_with_annual_breakdown(stat_sig, lbl_s, topk=topk, n_drop=n_drop, hold_thresh=hold_thresh, oos_end=oos_end)
        roll_res = run_continuous_bt_with_annual_breakdown(roll_sig, lbl_s, topk=topk, n_drop=n_drop, hold_thresh=hold_thresh, oos_end=oos_end)

        delta_res: dict[str, dict[str, float]] = {}
        for win_name, _, _ in annual_windows:
            delta_res[win_name] = {
                m: float(roll_res[win_name][m] - stat_res[win_name][m])
                for m in ("tot_ret", "ann_excess", "ir", "mdd", "ex_mdd", "turnover", "rank_ic")
            }

        comparison[key] = {
            "name": label_name,
            "topk": topk,
            "n_drop": n_drop,
            "hold_thresh": hold_thresh,
            "static": stat_res,
            "rolling": roll_res,
            "delta_rolling_minus_static": delta_res,
        }

    # Fold-level Rank IC breakdown (static vs rolling for both models)
    fold_ic_breakdown: list[dict[str, Any]] = []
    for f in ROLLING_FOLDS:
        l_slice = lbl_s.loc[f.test_start : f.test_end]
        fold_ic_breakdown.append(
            {
                "fold_id": f.fold_id,
                "name": f.name,
                "test_range": [f.test_start, f.test_end],
                "static_transformer_rank_ic": calc_rank_ic(stat_tr_df["score"].loc[f.test_start : f.test_end], l_slice),
                "rolling_transformer_rank_ic": calc_rank_ic(roll_tr_df["score"].loc[f.test_start : f.test_end], l_slice),
                "static_lightgbm_rank_ic": calc_rank_ic(stat_lgb_df["score"].loc[f.test_start : f.test_end], l_slice),
                "rolling_lightgbm_rank_ic": calc_rank_ic(roll_lgb_df["score"].loc[f.test_start : f.test_end], l_slice),
            }
        )

    # Dynamic CSI300 pool stats
    inst_lines = (QLIB_DATA_DIR / "instruments" / "csi300.txt").read_text(encoding="utf-8").strip().splitlines()
    unique_codes = {line.split("\t")[0] for line in inst_lines if line.strip()}

    summary_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "oos_window": {"start": OOS_START, "end": oos_end, "common_rows": int(len(common_idx))},
        "pool": {
            "name": "csi300_dynamic",
            "unique_historical_stocks": len(unique_codes),
            "intervals": len(inst_lines),
        },
        "backtest_config": {
            "benchmark": "SH000300",
            "account": 100_000_000,
            "limit_threshold": 0.095,
            "deal_price": "close",
            "open_cost": 0.00011,
            "close_cost": 0.00061,
            "min_cost": 0,
            "annual_breakdown_method": "continuous_portfolio_calendar_year_slice",
        },
        "anti_leakage_audit": {
            "label_expression": "Ref($close, -2) / Ref($close, -1) - 1",
            "min_purge_calendar_days": MIN_PURGE_CALENDAR_DAYS,
            "min_purge_trading_days": MIN_PURGE_TRADING_DAYS,
            "all_assertions_passed": True,
            "schedule": schedule_audit,
            "rolling_transformer_verification": roll_tr_ver,
            "rolling_lightgbm_verification": roll_lgb_ver,
            "transformer_fold_audits": tr_audit.get("folds", []),
            "lightgbm_fold_audits": lgb_audit.get("folds", []),
        },
        "fold_rank_ic": fold_ic_breakdown,
        "strategies": comparison,
    }

    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Backtest] Wrote summary JSON to {summary_json}\n")
    print_summary_tables(summary_payload)
    return summary_payload


def print_summary_tables(summary: dict[str, Any]) -> None:
    strategies = summary["strategies"]
    oos_win = summary.get("oos_window") or {}
    annual_windows = build_annual_windows(
        str(oos_win.get("start") or OOS_START),
        str(oos_win.get("end") or resolve_oos_end()),
    )
    for win_name, s_dt, e_dt in annual_windows:
        print(f"=== Window: {win_name} ({s_dt} ~ {e_dt}) ===")
        print(
            f"{'策略':<36} | {'模式':<6} | {'总收益':>8} | {'基准':>7} | {'年化超额':>8} | "
            f"{'IR':>6} | {'最大回撤':>8} | {'日均换手':>7} | {'RankIC':>7}"
        )
        print("-" * 118)
        for _key, item in strategies.items():
            for mode_key, mode_lbl in (("static", "静态"), ("rolling", "半年滚")):
                m = item[mode_key][win_name]
                print(
                    f"{item['name']:<36} | {mode_lbl:<6} | {m['tot_ret']*100:+7.2f}% | "
                    f"{m['bench_ret']*100:+6.2f}% | {m['ann_excess']*100:+7.2f}% | {m['ir']:6.2f} | "
                    f"{m['mdd']*100:+7.2f}% | {m['turnover']*100:6.1f}% | {m['rank_ic']:7.4f}"
                )
            d = item["delta_rolling_minus_static"][win_name]
            print(
                f"{'  Δ (半年滚动 - 静态)':<36} | {'差值':<6} | {d['tot_ret']*100:+7.2f}% | {'':>7} | "
                f"{d['ann_excess']*100:+7.2f}% | {d['ir']:+6.2f} | {d['mdd']*100:+7.2f}% | "
                f"{d['turnover']*100:+6.1f}% | {d['rank_ic']:+7.4f}"
            )
        print()


def stitch_14fold_predictions(dir_early: Path, dir_late: Path, out_dir: Path) -> dict[str, Any]:
    """Seamlessly stitch 2020-2022 (6 folds) + 2023-2026 (8 folds) into 14-fold 2020-2026 predictions."""
    cal, cal_map = get_trading_calendar()
    assert_fold_schedule_no_leakage(ROLLING_FOLDS_2020_2026, cal, cal_map)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    stitched_dfs: dict[str, pd.DataFrame] = {}

    for model_key, pkl_name, audit_name in (
        ("lightgbm", "pred_lightgbm.pkl", "audit_lightgbm.json"),
        ("transformer", "pred_transformer.pkl", "audit_transformer.json"),
    ):
        df_early = load_pred_df(dir_early / pkl_name)
        df_late = load_pred_df(dir_late / pkl_name)

        audit_early = json.loads((dir_early / audit_name).read_text(encoding="utf-8"))
        audit_late = json.loads((dir_late / audit_name).read_text(encoding="utf-8"))
        folds_early = audit_early.get("folds", [])
        folds_late = audit_late.get("folds", [])

        assert_stitched_predictions(df_early, folds_early, cal, f"{model_key}_2020_2022", folds=ROLLING_FOLDS_2020_2022)
        assert_stitched_predictions(df_late, folds_late, cal, f"{model_key}_2023_2026", folds=ROLLING_FOLDS)

        # Ensure strict chronological non-overlap at the 2022/2023 seam
        early_max = df_early.index.get_level_values("datetime").max()
        late_min = df_late.index.get_level_values("datetime").min()
        assert early_max < late_min, f"{model_key}: seam overlap {early_max} >= {late_min}"

        combined = pd.concat([df_early, df_late]).sort_index()
        combined.index.names = ["datetime", "instrument"]
        combined_folds = list(folds_early) + list(folds_late)
        ver = assert_stitched_predictions(
            combined, combined_folds, cal, f"rolling_{model_key}_2020_2026", folds=ROLLING_FOLDS_2020_2026
        )

        out_pkl = out_dir / pkl_name
        combined.to_pickle(out_pkl)
        stitched_dfs[model_key] = combined

        out_audit = {
            "model": audit_late.get("model", model_key),
            "hyperparameters": audit_late.get("hyperparameters", {}),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_dirs": [str(dir_early), str(dir_late)],
            "stitched_verification": ver,
            "folds": combined_folds,
        }
        (out_dir / audit_name).write_text(json.dumps(out_audit, ensure_ascii=False, indent=2), encoding="utf-8")
        results[model_key] = ver
        print(
            f"[Stitch-14Fold][{model_key}] Saved {out_pkl} | rows={ver['total_rows']}, "
            f"dates={ver['unique_dates']} ({ver['min_date']} ~ {ver['max_date']}), folds={ver['folds_covered']}"
        )

    assert stitched_dfs["lightgbm"].index.equals(stitched_dfs["transformer"].index), (
        "14-fold LightGBM and Transformer indices do not match identically!"
    )
    print("[Stitch-14Fold] All 14-fold anti-leakage, continuity, and cross-model index assertions PASSED.")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Semi-annual rolling retrain vs static training backtest.")
    parser.add_argument(
        "--mode",
        choices=["train-lgb", "train-transformer", "backtest", "verify-schedule", "stitch-14fold"],
        required=True,
        help="Execution mode.",
    )
    parser.add_argument(
        "--folds-set",
        choices=["2020-2022", "2023-2026", "2020-2026"],
        default="2023-2026",
        help="Which fold set to verify or train (default: 2023-2026).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_ROLLING_DIR,
        help="Directory for rolling predictions and fold audit JSONs.",
    )
    parser.add_argument(
        "--early-dir",
        type=Path,
        default=Path("~/.qlib/models/rolling_2020_2022"),
        help="Directory containing 2020-2022 (6-fold) predictions for stitch-14fold.",
    )
    parser.add_argument(
        "--late-dir",
        type=Path,
        default=Path("~/.qlib/models/rolling_2023_2026"),
        help="Directory containing 2023-2026 (8-fold) predictions for stitch-14fold.",
    )
    parser.add_argument(
        "--transformer-filename",
        type=str,
        default="pred_transformer.pkl",
        help="Output filename for stitched Transformer predictions.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=8,
        help="PyTorch DataLoader num_workers for Transformer (use 8 on Linux GPU, 0 on macOS).",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=DEFAULT_SUMMARY_JSON,
        help="Output path for rolling comparison summary JSON.",
    )
    parser.add_argument(
        "--lgb-features-json",
        type=Path,
        default=None,
        help="Optional factor_eval_1d.json report (with meta.horizon=1 and meta.end_date purged before test_start) to filter Alpha158 features for LightGBM.",
    )
    parser.add_argument(
        "--allow-unsafe-feature-eval",
        action="store_true",
        help="Allow using a plain factor list, missing meta, horizon!=1, or end_date within MIN_PURGE_TRADING_DAYS of test_start (exploratory only).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN)
    folds = FOLD_SETS[args.folds_set]

    if args.mode == "verify-schedule":
        cal, cal_map = get_trading_calendar()
        rows = assert_fold_schedule_no_leakage(folds, cal, cal_map)
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    elif args.mode == "train-lgb":
        feat_list: list[str] | None = None
        feat_meta: dict[str, Any] | None = None
        if args.lgb_features_json:
            _, cal_map = get_trading_calendar()
            feat_list, feat_meta = load_feature_list_json(
                args.lgb_features_json.expanduser(),
                folds=folds,
                cal_map=cal_map,
                allow_unsafe=args.allow_unsafe_feature_eval,
            )
            print(f"[train-lgb] Filtering Alpha158 to {len(feat_list)} features: {feat_list}", flush=True)
        train_rolling_lightgbm(
            args.output_dir.expanduser(),
            folds=folds,
            feature_list=feat_list,
            feature_report_meta=feat_meta,
        )
    elif args.mode == "train-transformer":
        train_rolling_transformer(
            args.output_dir.expanduser(),
            filename=args.transformer_filename,
            n_jobs=args.n_jobs,
            folds=folds,
        )
    elif args.mode == "stitch-14fold":
        stitch_14fold_predictions(
            dir_early=args.early_dir.expanduser(),
            dir_late=args.late_dir.expanduser(),
            out_dir=args.output_dir.expanduser(),
        )
    elif args.mode == "backtest":
        run_comparison_backtest(args.output_dir.expanduser(), args.summary_json.expanduser())


if __name__ == "__main__":
    main()
