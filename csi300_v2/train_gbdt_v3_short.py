"""14-fold Expanding Walk-Forward V3 Short-Horizon Raw & NextOpen GBDT Pipeline (CSI 300 V3).

100% self-contained for both Colab GPU/CPU and local execution.
Trains 5 return-seeking short-horizon tabular models across 14 semi-annual folds (2020H1–2026H2)
with STRICT purge gaps (>= 15 trading days strictly between splits and >= 22 calendar days):
  1. lgb_raw_1d      : LightGBM Huber on cross-sectionally demeaned raw y_1d (cs_ic early stop)
  2. lgb_open_1d     : LightGBM Huber on cross-sectionally demeaned raw y_1d_open (NextOpen alpha)
  3. lgb_soft_3d     : LightGBM Huber on y_3d_soft (3-day half-neutralized sweet spot)
  4. cat_raw_1d3d    : CatBoost RMSE on composite 0.5*cs_z(y_1d) + 0.5*cs_z(y_3d)
  5. lgb_rank_3d_raw : LightGBM LambdaRank (symmetric linear decile gains 0..9, zero convex-gain bias) on y_3d_soft
  + gbdt_v3_blend      : Strict OOS equal-weight cross-sectional z-score blend of all 5 models
  + gbdt_v3_open_blend : Fixed NextOpen-focused blend (0.50*lgb_open_1d + 0.25*lgb_soft_3d + 0.25*cat_raw_1d3d)

First runs a strict IS-only feature-set ablation (V2 82 feats vs V2 + V3 intraday/overnight/sector feats)
on lgb_raw_1d & lgb_soft_3d; selects the winning feature set STRICTLY on 2020–2022 IS Rank IC (zero OOS peeking),
then trains all 5 models across all 14 folds.

Usage (Colab):
    pip install -q catboost lightgbm pyarrow
    python /content/csi300_v3_data/train_gbdt_v3_short.py \
        --data-dir /content/csi300_v3_data --out-dir /content/csi300_v3_out --n-jobs 8
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

CACHE_DIR = Path("~/.qlib/csi300_v2_cache").expanduser()
V1_MODELS_DIR = Path("~/.qlib/models/rolling_2020_2026").expanduser()

# Strict purge gap requirements (>= 15 trading days strictly between splits and >= 22 cal days)
MIN_STRICT_TD_BETWEEN = 15
TARGET_STRICT_TD_BETWEEN = 16
MIN_PURGE_CAL_DAYS = 22

NOMINAL_TEST_WINDOWS: list[tuple[int, str, str, str, str]] = [
    (1, "2020H1", "2019-01-01", "2020-01-01", "2020-06-30"),
    (2, "2020H2", "2019-07-01", "2020-07-01", "2020-12-31"),
    (3, "2021H1", "2020-01-01", "2021-01-01", "2021-06-30"),
    (4, "2021H2", "2020-07-01", "2021-07-01", "2021-12-31"),
    (5, "2022H1", "2021-01-01", "2022-01-01", "2022-06-30"),
    (6, "2022H2", "2021-07-01", "2022-07-01", "2022-12-31"),
    (7, "2023H1", "2022-01-01", "2023-01-01", "2023-06-30"),
    (8, "2023H2", "2022-07-01", "2023-07-01", "2023-12-31"),
    (9, "2024H1", "2023-01-01", "2024-01-01", "2024-06-30"),
    (10, "2024H2", "2023-07-01", "2024-07-01", "2024-12-31"),
    (11, "2025H1", "2024-01-01", "2025-01-01", "2025-06-30"),
    (12, "2025H2", "2024-07-01", "2025-07-01", "2025-12-31"),
    (13, "2026H1", "2025-01-01", "2026-01-01", "2026-06-30"),
    (14, "2026H2", "2025-07-01", "2026-07-01", "2026-12-31"),
]

NON_FEATURE_PREFIXES = ("y_", "is_limit", "is_suspend", "pit_", "raw_", "adj_", "bench_")
NON_FEATURE_EXACT = {
    "open",
    "high",
    "low",
    "close",
    "vwap",
    "volume",
    "factor",
    "industry",
    "fold",
    "circ_mv",
    "amount_yuan",
    "float_shares",
    "is_st",
    "suspended",
    "is_suspended",
    "is_suspended_t1",
    "listed_days",
    "pit_notice_date",
    "pit_report_date",
    "has_intraday",
    "intraday_bar_count",
}


def _is_valid_feature_col(df: pd.DataFrame, col: str) -> bool:
    return (
        col in df.columns
        and pd.api.types.is_numeric_dtype(df[col])
        and not pd.api.types.is_bool_dtype(df[col])
        and col not in NON_FEATURE_EXACT
        and not col.startswith(NON_FEATURE_PREFIXES)
    )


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


def build_strict_14_folds(cal: pd.DatetimeIndex) -> list[FoldSpec]:
    """Derive 14 expanding walk-forward folds directly on the actual trading calendar."""
    cal = pd.DatetimeIndex(sorted(cal.unique()))
    cal_map = {ts: i for i, ts in enumerate(cal)}
    train_first_ts = cal[0]

    windows = list(NOMINAL_TEST_WINDOWS)
    if len(cal) > 0 and cal[-1] > pd.Timestamp("2026-12-31"):
        next_fid = windows[-1][0] + 1
        for yr in range(2027, int(cal[-1].year) + 1):
            windows.append((next_fid, f"{yr}H1", f"{yr - 1}-01-01", f"{yr}-01-01", f"{yr}-06-30"))
            next_fid += 1
            windows.append((next_fid, f"{yr}H2", f"{yr - 1}-07-01", f"{yr}-07-01", f"{yr}-12-31"))
            next_fid += 1

    folds: list[FoldSpec] = []
    for fold_id, name, nom_va_s, nom_te_s, nom_te_e in windows:
        te_dates = cal[(cal >= pd.Timestamp(nom_te_s)) & (cal <= pd.Timestamp(nom_te_e))]
        if len(te_dates) == 0:
            if fold_id > 14:
                continue
            raise ValueError(f"Fold {name}: no test trading dates in [{nom_te_s}, {nom_te_e}]")

        te_first_ts, te_last_ts = te_dates[0], te_dates[-1]
        te_first_idx = cal_map[te_first_ts]

        va_last_idx = te_first_idx - (TARGET_STRICT_TD_BETWEEN + 1)
        while va_last_idx > 0 and (te_first_ts - cal[va_last_idx]).days < MIN_PURGE_CAL_DAYS:
            va_last_idx -= 1
        va_last_ts = cal[va_last_idx]

        va_candidates = cal[(cal >= pd.Timestamp(nom_va_s)) & (cal <= va_last_ts)]
        if len(va_candidates) < 60:
            raise ValueError(f"Fold {name}: insufficient valid dates ({len(va_candidates)})")
        va_first_ts = va_candidates[0]
        va_first_idx = cal_map[va_first_ts]

        tr_last_idx = va_first_idx - (TARGET_STRICT_TD_BETWEEN + 1)
        while tr_last_idx > 0 and (va_first_ts - cal[tr_last_idx]).days < MIN_PURGE_CAL_DAYS:
            tr_last_idx -= 1
        tr_last_ts = cal[tr_last_idx]

        tr_dates = cal[(cal >= train_first_ts) & (cal <= tr_last_ts)]
        assert len(tr_dates) >= 200, f"Fold {name}: too few train dates ({len(tr_dates)})"

        tv_strict_td = va_first_idx - tr_last_idx - 1
        vt_strict_td = te_first_idx - va_last_idx - 1
        tv_cal = int((va_first_ts - tr_last_ts).days)
        vt_cal = int((te_first_ts - va_last_ts).days)

        assert tv_strict_td >= MIN_STRICT_TD_BETWEEN
        assert vt_strict_td >= MIN_STRICT_TD_BETWEEN
        assert tv_cal >= MIN_PURGE_CAL_DAYS
        assert vt_cal >= MIN_PURGE_CAL_DAYS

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
                valid_trading_days=int(len(va_candidates)),
                test_trading_days=int(len(te_dates)),
            )
        )

    oos_all = []
    for i, f in enumerate(folds):
        if i > 0:
            assert pd.Timestamp(folds[i - 1].test_end) < pd.Timestamp(f.test_start)
        d = cal[(cal >= pd.Timestamp(f.test_start)) & (cal <= pd.Timestamp(f.test_end))]
        oos_all.extend(d.tolist())
    oos_idx = pd.DatetimeIndex(oos_all)
    expected = cal[(cal >= pd.Timestamp("2020-01-01")) & (cal <= cal[-1])]
    assert not oos_idx.has_duplicates
    assert oos_idx.equals(expected)
    return folds


def assert_actual_split_gaps(
    tr_dts: pd.DatetimeIndex,
    va_dts: pd.DatetimeIndex,
    te_dts: pd.DatetimeIndex,
    fold: FoldSpec,
    cal_map: dict[pd.Timestamp, int],
) -> dict[str, Any]:
    """Assert actual non-empty row indices strictly honor >=15 trading days and >=22 cal days."""
    tr_max, va_min, va_max, te_min = tr_dts.max(), va_dts.min(), va_dts.max(), te_dts.min()
    assert tr_max <= pd.Timestamp(fold.train_end)
    assert va_min >= pd.Timestamp(fold.valid_start) and va_max <= pd.Timestamp(fold.valid_end)
    assert te_min >= pd.Timestamp(fold.test_start) and te_dts.max() <= pd.Timestamp(fold.test_end)

    tv_td = cal_map[va_min] - cal_map[tr_max] - 1
    vt_td = cal_map[te_min] - cal_map[va_max] - 1
    tv_cal = int((va_min - tr_max).days)
    vt_cal = int((te_min - va_max).days)

    assert tv_td >= MIN_STRICT_TD_BETWEEN, f"{fold.name}: actual tr->va strict td {tv_td} < {MIN_STRICT_TD_BETWEEN}"
    assert vt_td >= MIN_STRICT_TD_BETWEEN, f"{fold.name}: actual va->te strict td {vt_td} < {MIN_STRICT_TD_BETWEEN}"
    assert tv_cal >= MIN_PURGE_CAL_DAYS, f"{fold.name}: actual tr->va cal {tv_cal} < {MIN_PURGE_CAL_DAYS}"
    assert vt_cal >= MIN_PURGE_CAL_DAYS, f"{fold.name}: actual va->te cal {vt_cal} < {MIN_PURGE_CAL_DAYS}"

    return {
        "actual_train_min": str(tr_dts.min().date()),
        "actual_train_max": str(tr_max.date()),
        "actual_valid_min": str(va_min.date()),
        "actual_valid_max": str(va_max.date()),
        "actual_test_min": str(te_min.date()),
        "actual_test_max": str(te_dts.max().date()),
        "actual_train_valid_strict_td": int(tv_td),
        "actual_valid_test_strict_td": int(vt_td),
        "actual_train_valid_cal_days": tv_cal,
        "actual_valid_test_cal_days": vt_cal,
    }


def cs_zscore(s: pd.Series, clip: float = 3.0) -> pd.Series:
    """Strictly per-date cross-sectional z-score (zero cross-time leakage)."""
    grp = s.groupby(level=0)
    mean = grp.transform("mean")
    std = grp.transform("std")
    z = (s - mean) / std.replace(0.0, np.nan)
    return z.clip(-clip, clip).fillna(0.0)


def discretize_daily_relevance(y: pd.Series, n_bins: int = 10) -> pd.Series:
    """Map daily cross-sectional target y to symmetric equal-frequency decile labels 0..(n_bins-1)."""
    pct = y.groupby(level=0).rank(pct=True, method="first")
    rel = np.floor(pct.to_numpy() * n_bins).astype(np.int32)
    rel = np.clip(rel, 0, n_bins - 1)
    return pd.Series(rel, index=y.index, dtype=np.int32)


def daily_rank_ic_from_arrays(dates: np.ndarray, pred: np.ndarray, label: np.ndarray) -> float:
    df_tmp = pd.DataFrame({"d": dates, "p": pred, "y": label}).dropna()
    if df_tmp.empty:
        return float("nan")
    ics = df_tmp.groupby("d", sort=False).apply(lambda g: g["p"].corr(g["y"], method="spearman"))
    return float(ics.mean())


def make_fast_cs_ic_feval(dates: np.ndarray, y_true: np.ndarray):
    """Vectorized daily cross-sectional Pearson IC on pre-standardized y_true (<1ms/iter)."""
    _, inv = np.unique(dates, return_inverse=True)
    n_groups = int(inv.max()) + 1
    counts = np.bincount(inv, minlength=n_groups).astype(np.float64)
    valid_g = counts >= 10

    y_sum = np.bincount(inv, weights=y_true, minlength=n_groups)
    y_mean = y_sum / np.maximum(counts, 1.0)
    y_c = y_true - y_mean[inv]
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


def train_predict_lgb_huber_csic(
    X_tr: pd.DataFrame,
    y_tr_fit: pd.Series,
    X_va: pd.DataFrame,
    y_va_fit: pd.Series,
    y_va_eval: pd.Series,
    X_te: pd.DataFrame,
    seeds: tuple[int, ...] = (42, 2024),
    n_jobs: int = 8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train LightGBM Huber loss on cross-sectionally demeaned target with smooth cs_ic early stop."""
    y_tr_np = y_tr_fit.to_numpy(dtype=np.float64)
    mad = float(np.nanmedian(np.abs(y_tr_np - np.nanmedian(y_tr_np))))
    huber_alpha = float(np.clip(1.5 * 1.4826 * mad, 0.01, 0.12))

    va_dates = X_va.index.get_level_values(0).to_numpy()
    va_y_rank = y_va_eval.groupby(level=0).rank(pct=True).to_numpy(dtype=np.float64)
    ic_feval = make_fast_cs_ic_feval(va_dates, va_y_rank)

    preds = np.zeros(len(X_te), dtype=np.float64)
    best_iters: list[int] = []

    for seed in seeds:
        model = lgb.LGBMRegressor(
            objective="huber",
            alpha=huber_alpha,
            metric="None",
            learning_rate=0.04,
            num_leaves=31,
            max_depth=6,
            min_child_samples=120,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=10.0,
            reg_lambda=50.0,
            n_estimators=1200,
            random_state=seed,
            n_jobs=n_jobs,
            force_col_wise=True,
            verbose=-1,
        )
        model.fit(
            X_tr,
            y_tr_np,
            eval_set=[(X_va, y_va_fit.to_numpy(dtype=np.float64))],
            eval_metric=ic_feval,
            callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
        )
        preds += model.predict(X_te) / len(seeds)
        best_iters.append(int(model.best_iteration_ or 1200))
        del model

    return preds, {"huber_alpha": round(huber_alpha, 5), "best_iters": best_iters}


def train_predict_catboost_short(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
    X_te: pd.DataFrame,
    seeds: tuple[int, ...] = (42, 2024),
    thread_count: int = 8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train CatBoost RMSE on composite 0.5*cs_z(y_1d) + 0.5*cs_z(y_3d)."""
    preds = np.zeros(len(X_te), dtype=np.float64)
    best_iters: list[int] = []

    X_tr_np = X_tr.to_numpy(dtype=np.float32)
    y_tr_np = y_tr.to_numpy(dtype=np.float32)
    X_va_np = X_va.to_numpy(dtype=np.float32)
    y_va_np = y_va.to_numpy(dtype=np.float32)
    X_te_np = X_te.to_numpy(dtype=np.float32)

    for seed in seeds:
        model = CatBoostRegressor(
            loss_function="RMSE",
            eval_metric="RMSE",
            iterations=1200,
            learning_rate=0.04,
            depth=5,
            l2_leaf_reg=15.0,
            random_strength=1.5,
            subsample=0.8,
            rsm=0.7,
            bootstrap_type="Bernoulli",
            random_seed=seed,
            thread_count=thread_count,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(
            X_tr_np,
            y_tr_np,
            eval_set=(X_va_np, y_va_np),
            early_stopping_rounds=80,
            verbose=False,
        )
        preds += model.predict(X_te_np) / len(seeds)
        best_iters.append(int(model.get_best_iteration()))
        del model

    return preds, {"best_iters": best_iters}


def train_predict_lgb_rank_3d(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
    X_te: pd.DataFrame,
    seeds: tuple[int, ...] = (42, 2024),
    n_jobs: int = 8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train LightGBM LambdaRank with symmetric linear deciles (0..9) + smooth cs_ic early stop."""
    tr_order = np.argsort(X_tr.index.get_level_values(0).to_numpy(), kind="mergesort")
    va_order = np.argsort(X_va.index.get_level_values(0).to_numpy(), kind="mergesort")

    X_tr_s = X_tr.iloc[tr_order]
    y_tr_rel = discretize_daily_relevance(y_tr.iloc[tr_order], n_bins=10)
    tr_groups = X_tr_s.groupby(level=0, sort=False).size().to_numpy(dtype=np.int32)

    X_va_s = X_va.iloc[va_order]
    y_va_s = y_va.iloc[va_order]
    y_va_rel = discretize_daily_relevance(y_va_s, n_bins=10)
    va_groups = X_va_s.groupby(level=0, sort=False).size().to_numpy(dtype=np.int32)

    va_dates = X_va_s.index.get_level_values(0).to_numpy()
    va_y_rank = y_va_s.groupby(level=0).rank(pct=True).to_numpy(dtype=np.float64)
    ic_feval = make_fast_cs_ic_feval(va_dates, va_y_rank)

    preds = np.zeros(len(X_te), dtype=np.float64)
    best_iters: list[int] = []

    for seed in seeds:
        model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="None",
            lambdarank_truncation_level=50,
            lambdarank_norm=True,
            label_gain=list(range(10)),
            learning_rate=0.035,
            num_leaves=15,
            max_depth=4,
            min_child_samples=200,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=15.0,
            reg_lambda=100.0,
            n_estimators=700,
            random_state=seed,
            n_jobs=n_jobs,
            force_col_wise=True,
            verbose=-1,
        )
        model.fit(
            X_tr_s,
            y_tr_rel.to_numpy(),
            group=tr_groups,
            eval_set=[(X_va_s, y_va_rel.to_numpy())],
            eval_group=[va_groups],
            eval_metric=ic_feval,
            callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
        )
        preds += model.predict(X_te) / len(seeds)
        best_iters.append(int(model.best_iteration_ or 700))
        del model

    return preds, {"best_iters": best_iters}


def load_benchmark_fwd_returns_v3(bench_path: Path) -> dict[str, pd.Series | None]:
    if not bench_path.exists():
        return {"1d": None, "1d_open": None, "3d": None}
    bdf = pd.read_parquet(bench_path)
    if "datetime" in bdf.columns:
        bdf = bdf.set_index("datetime")
    bdf.index = pd.DatetimeIndex(bdf.index)
    bdf = bdf.sort_index()
    close_col = next((c for c in ("close", "bench_close", "csi300_close", "SH000300_close") if c in bdf.columns), None)
    open_col = next((c for c in ("open", "bench_open", "csi300_open") if c in bdf.columns), None)
    out: dict[str, pd.Series | None] = {"1d": None, "1d_open": None, "3d": None}
    if close_col is not None:
        c = bdf[close_col].astype(float)
        out["1d"] = c.shift(-2) / c.shift(-1) - 1.0
        out["3d"] = c.shift(-4) / c.shift(-1) - 1.0
    if open_col is not None:
        o = bdf[open_col].astype(float)
        out["1d_open"] = o.shift(-2) / o.shift(-1) - 1.0
    else:
        out["1d_open"] = out["1d"]
    return out


def evaluate_signal_v3(
    pred_s: pd.Series,
    df_eval: pd.DataFrame,
    bench_rets: dict[str, pd.Series | None],
) -> dict[str, Any]:
    """Compute IC, Rank IC, daily/ann ICIR, and Top20-Bench spreads on y_1d, y_1d_open, y_3d, y_3d_soft, y_5d_neut."""
    eval_cols = [c for c in ("y_1d", "y_1d_open", "y_3d", "y_3d_soft", "y_5d_neut") if c in df_eval.columns]
    merged = pd.DataFrame({"score": pred_s}).join(df_eval[eval_cols], how="inner")
    dts = merged.index.get_level_values(0)
    merged["year"] = dts.year
    merged["half"] = np.where(dts.month <= 6, "H1", "H2")
    merged["period"] = merged["year"].astype(str) + merged["half"]

    slices: list[tuple[str, pd.Series]] = [
        ("2020-2026", pd.Series(True, index=merged.index)),
        ("2020-2022_IS", merged["year"].isin([2020, 2021, 2022])),
        ("2023-2026_OOS", merged["year"].isin([2023, 2024, 2025, 2026])),
    ]
    for yr in sorted(merged["year"].unique()):
        slices.append((str(yr), merged["year"] == yr))
    slices.append(("2025H1", merged["period"] == "2025H1"))
    slices.append(("2025H2", merged["period"] == "2025H2"))

    out: dict[str, Any] = {}
    for label, mask in slices:
        sub = merged[mask]
        if sub.empty:
            continue
        rec: dict[str, Any] = {"days": int(sub.index.get_level_values(0).nunique()), "rows": int(len(sub))}

        for tgt in eval_cols:
            s_sub = sub[["score", tgt]].dropna()
            if s_sub.empty:
                continue
            by_d = s_sub.groupby(level=0, sort=False)
            ic_ser = by_d.apply(
                lambda g, _t=tgt: g["score"].corr(g[_t], method="pearson") if len(g) >= 10 else np.nan
            ).dropna()
            ric_ser = by_d.apply(
                lambda g, _t=tgt: g["score"].corr(g[_t], method="spearman") if len(g) >= 10 else np.nan
            ).dropna()
            ic_m = float(ic_ser.mean()) if len(ic_ser) else float("nan")
            ric_m = float(ric_ser.mean()) if len(ric_ser) else float("nan")
            ric_s = float(ric_ser.std()) if len(ric_ser) > 1 else float("nan")
            d_icir = float(ric_m / ric_s) if (np.isfinite(ric_s) and ric_s > 1e-12) else float("nan")
            a_icir = float(d_icir * np.sqrt(252.0)) if np.isfinite(d_icir) else float("nan")
            rec[f"{tgt}_ic"] = round(ic_m, 5)
            rec[f"{tgt}_rank_ic"] = round(ric_m, 5)
            rec[f"{tgt}_daily_icir"] = round(d_icir, 4)
            rec[f"{tgt}_ann_icir"] = round(a_icir, 4)

        s_t = sub[["score"] + [c for c in ("y_1d", "y_1d_open", "y_3d") if c in sub.columns]].dropna(subset=["score"]).copy()
        s_t["rk"] = s_t.groupby(level=0)["score"].rank(ascending=False, method="first")
        top20 = s_t[s_t["rk"] <= 20]

        for col, bkey, ann_mult in (("y_1d", "1d", 252.0), ("y_1d_open", "1d_open", 252.0), ("y_3d", "3d", 84.0)):
            if col not in s_t.columns:
                continue
            t20 = top20.groupby(level=0)[col].mean().dropna()
            ew = s_t.groupby(level=0)[col].mean().dropna()
            b = bench_rets.get(bkey)
            b_al = b.reindex(t20.index).fillna(ew) if b is not None else ew.reindex(t20.index)
            rec[f"top20_minus_bench_{col}_ann"] = round(float((t20 - b_al).mean() * ann_mult), 4)
        out[label] = rec

    return out


def run_ablation_pair(
    df: pd.DataFrame,
    folds: list[FoldSpec],
    cal_map: dict[pd.Timestamp, int],
    feature_cols: list[str],
    tag: str,
    n_jobs: int = 8,
) -> tuple[pd.Series, pd.Series]:
    """Run 14-fold 1-seed lgb_raw_1d and lgb_soft_3d on a feature subset for fast ablation."""
    dts_all = df.index.get_level_values(0)
    p1_list: list[pd.Series] = []
    p3_list: list[pd.Series] = []

    for fold in folds:
        tr_m = (dts_all >= pd.Timestamp(fold.train_start)) & (dts_all <= pd.Timestamp(fold.train_end))
        va_m = (dts_all >= pd.Timestamp(fold.valid_start)) & (dts_all <= pd.Timestamp(fold.valid_end))
        te_m = (dts_all >= pd.Timestamp(fold.test_start)) & (dts_all <= pd.Timestamp(fold.test_end))

        te_X = df.loc[te_m, feature_cols]

        tr_1 = df.loc[tr_m, feature_cols + ["y_1d_xs"]].dropna(subset=["y_1d_xs"])
        va_1 = df.loc[va_m, feature_cols + ["y_1d_xs", "y_1d"]].dropna(subset=["y_1d_xs", "y_1d"])
        assert_actual_split_gaps(
            tr_1.index.get_level_values(0), va_1.index.get_level_values(0), te_X.index.get_level_values(0), fold, cal_map
        )
        p1, _ = train_predict_lgb_huber_csic(
            tr_1[feature_cols], tr_1["y_1d_xs"], va_1[feature_cols], va_1["y_1d_xs"], va_1["y_1d"], te_X, seeds=(42,), n_jobs=n_jobs
        )
        p1_list.append(pd.Series(p1, index=te_X.index, name=f"{tag}_raw1d"))

        tr_3 = df.loc[tr_m, feature_cols + ["y_3d_soft_xs"]].dropna(subset=["y_3d_soft_xs"])
        va_3 = df.loc[va_m, feature_cols + ["y_3d_soft_xs", "y_3d_soft"]].dropna(subset=["y_3d_soft_xs", "y_3d_soft"])
        assert_actual_split_gaps(
            tr_3.index.get_level_values(0), va_3.index.get_level_values(0), te_X.index.get_level_values(0), fold, cal_map
        )
        p3, _ = train_predict_lgb_huber_csic(
            tr_3[feature_cols], tr_3["y_3d_soft_xs"], va_3[feature_cols], va_3["y_3d_soft_xs"], va_3["y_3d_soft"], te_X, seeds=(42,), n_jobs=n_jobs
        )
        p3_list.append(pd.Series(p3, index=te_X.index, name=f"{tag}_soft3d"))

    return pd.concat(p1_list).sort_index(), pd.concat(p3_list).sort_index()


def load_v1_baseline_signals(target_index: pd.MultiIndex) -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    tr_p = V1_MODELS_DIR / "pred_transformer.pkl"
    lg_p = V1_MODELS_DIR / "pred_lightgbm.pkl"
    if tr_p.exists() and lg_p.exists():
        s_tr = pd.read_pickle(tr_p)["score"].reindex(target_index)
        s_lg = pd.read_pickle(lg_p)["score"].reindex(target_index)
        out["v1_transformer"] = s_tr
        out["v1_lightgbm"] = s_lg
        out["v1_rank50"] = 0.5 * s_tr.groupby(level=0).rank(pct=True) + 0.5 * s_lg.groupby(level=0).rank(pct=True)
    return out


def _normalize_multiindex(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.index, pd.MultiIndex):
        if {"datetime", "instrument"}.issubset(df.columns):
            df["datetime"] = pd.to_datetime(df["datetime"])
            df = df.set_index(["datetime", "instrument"])
        else:
            raise ValueError("DataFrame must have MultiIndex (datetime, instrument) or matching columns")
    df.index = pd.MultiIndex.from_arrays(
        [pd.DatetimeIndex(df.index.get_level_values(0)), df.index.get_level_values(1).astype(str)],
        names=["datetime", "instrument"],
    )
    return df.sort_index()


def load_merged_dataset(args: argparse.Namespace) -> tuple[pd.DataFrame, list[str], list[str], Path, str]:
    """Load either Colab merged bundle (csi300_v3_merged.parquet) or local V2 + V3 pair."""
    data_dir: Path | None = args.data_dir
    if data_dir is not None:
        merged_p = data_dir / "csi300_v3_merged.parquet"
        bundle_meta_p = data_dir / "csi300_v3_bundle_meta.json"
        bench_p = data_dir / "benchmark_regime.parquet"
        if merged_p.exists() and bundle_meta_p.exists():
            df = _normalize_multiindex(pd.read_parquet(merged_p))
            bm = json.loads(bundle_meta_p.read_text(encoding="utf-8"))
            v2_feats = [c for c in bm["v2_feature_cols"] if _is_valid_feature_col(df, c)]
            v3_feats = [c for c in bm["v3_feature_cols"] if _is_valid_feature_col(df, c) and c not in set(v2_feats)]
            return df, v2_feats, v3_feats, bench_p, str(merged_p)

    # Local V2 + V3 separate files
    v2_p = args.v2_dataset
    v2_meta_p = args.v2_meta
    v3_p = args.v3_extra
    v3_meta_p = args.v3_meta
    bench_p = args.bench

    df_v2 = _normalize_multiindex(pd.read_parquet(v2_p))
    m2 = json.loads(v2_meta_p.read_text(encoding="utf-8"))
    v2_feats = [c for c in m2["schema"]["feature_cols"] if _is_valid_feature_col(df_v2, c)]

    df_v3 = _normalize_multiindex(pd.read_parquet(v3_p))
    assert df_v3.index.equals(df_v2.index), "Index mismatch between V2 and V3 extra!"
    m3 = json.loads(v3_meta_p.read_text(encoding="utf-8"))
    v3_feats = [c for c in m3["schema"]["feature_cols"] if _is_valid_feature_col(df_v3, c) and c not in set(v2_feats)]

    v3_new = [c for c in df_v3.columns if c not in df_v2.columns]
    df = pd.concat([df_v2, df_v3[v3_new]], axis=1)
    del df_v2, df_v3
    gc.collect()
    return df, v2_feats, v3_feats, bench_p, f"{v2_p} + {v3_p}"


def main() -> None:
    default_jobs = min(os.cpu_count() or 4, 8)
    parser = argparse.ArgumentParser(description="CSI 300 V3 Short-Horizon Raw & NextOpen GBDT Trainer")
    parser.add_argument("--data-dir", type=Path, default=None, help="Colab bundle directory (csi300_v3_merged.parquet)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for pred_gbdt_v3_oof.parquet & gbdt_v3_metrics.json")
    parser.add_argument("--v2-dataset", type=Path, default=CACHE_DIR / "csi300_v2_dataset.parquet")
    parser.add_argument("--v2-meta", type=Path, default=CACHE_DIR / "csi300_v2_meta.json")
    parser.add_argument("--v3-extra", type=Path, default=CACHE_DIR / "csi300_v3_extra_features.parquet")
    parser.add_argument("--v3-meta", type=Path, default=CACHE_DIR / "csi300_v3_meta.json")
    parser.add_argument("--bench", type=Path, default=CACHE_DIR / "benchmark_regime.parquet")
    parser.add_argument("--out-pred", type=Path, default=None)
    parser.add_argument("--out-metrics", type=Path, default=None)
    parser.add_argument("--n-jobs", type=int, default=default_jobs)
    parser.add_argument("--force-feature-set", choices=("auto_is", "v2_82", "v2_plus_v3"), default="auto_is")
    args = parser.parse_args()

    out_dir = args.out_dir or CACHE_DIR
    out_pred = args.out_pred or (out_dir / "pred_gbdt_v3_oof.parquet")
    out_metrics = args.out_metrics or (out_dir / "gbdt_v3_metrics.json")

    t_global = time.time()
    print(f"=== CSI 300 V3 Short-Horizon GBDT Trainer (n_jobs={args.n_jobs}) ===", flush=True)
    df, v2_feats, v3_feats, bench_path, source_desc = load_merged_dataset(args)
    all_feats = v2_feats + v3_feats
    print(f"Loaded: {source_desc} | shape={df.shape} | v2_82={len(v2_feats)} | v3_extra={len(v3_feats)} | total={len(all_feats)}", flush=True)

    for col in ("y_1d", "y_1d_open", "y_3d", "y_3d_soft", "y_5d_neut"):
        if col not in df.columns:
            raise ValueError(f"Required label '{col}' missing! Available: {[c for c in df.columns if c.startswith('y_')]}")

    # Clean +/-inf to NaN across all numeric features
    fb = df[all_feats].to_numpy(dtype=np.float32, copy=True)
    fb[~np.isfinite(fb)] = np.nan
    df[all_feats] = fb
    del fb

    # Strictly same-day cross-sectional training targets (zero cross-time leakage)
    df["y_1d_xs"] = df["y_1d"] - df.groupby(level=0)["y_1d"].transform("mean")
    df["y_1d_open_xs"] = df["y_1d_open"] - df.groupby(level=0)["y_1d_open"].transform("mean")
    df["y_3d_soft_xs"] = df["y_3d_soft"] - df.groupby(level=0)["y_3d_soft"].transform("mean")
    df["y_raw_1d3d"] = 0.5 * cs_zscore(df["y_1d"]) + 0.5 * cs_zscore(df["y_3d"])
    df.loc[df["y_1d"].isna() | df["y_3d"].isna(), "y_raw_1d3d"] = np.nan

    cal = pd.DatetimeIndex(df.index.get_level_values(0).unique()).sort_values()
    cal_map = {ts: i for i, ts in enumerate(cal)}
    folds = build_strict_14_folds(cal)
    print(f"Built {len(folds)} strict folds (min strict_td_between={MIN_STRICT_TD_BETWEEN}, min cal_gap={MIN_PURGE_CAL_DAYS})", flush=True)

    bench_rets = load_benchmark_fwd_returns_v3(bench_path)
    oos_idx = df.loc[df.index.get_level_values(0) >= pd.Timestamp("2020-01-01")].index
    df_eval = df.loc[oos_idx, [c for c in ("y_1d", "y_1d_open", "y_3d", "y_3d_soft", "y_5d_neut") if c in df.columns]]

    # Phase 2.1: Feature Ablation (V2 82 vs V2+V3) — STRICT IS-ONLY SELECTION
    print("\n=== Phase 2.1: Feature Ablation (V2 82 vs V2+V3 on lgb_raw_1d & lgb_soft_3d) ===", flush=True)
    ablation_results: dict[str, Any] = {}
    is_scores: dict[str, float] = {}

    for set_name, feat_list in (("v2_82", v2_feats), ("v2_plus_v3", all_feats)):
        t_ab = time.time()
        p1, p3 = run_ablation_pair(df, folds, cal_map, feat_list, set_name, n_jobs=args.n_jobs)
        ev1 = evaluate_signal_v3(p1, df_eval, bench_rets)
        ev3 = evaluate_signal_v3(p3, df_eval, bench_rets)

        is_1d = float(ev1["2020-2022_IS"]["y_1d_rank_ic"])
        is_3d = float(ev3["2020-2022_IS"]["y_3d_soft_rank_ic"])
        is_comp = 0.5 * is_1d + 0.5 * is_3d
        is_scores[set_name] = is_comp

        ablation_results[set_name] = {
            "n_features": len(feat_list),
            "is_selection_score": round(is_comp, 6),
            "is_lgb_raw_1d_y1d_ric": round(is_1d, 5),
            "is_lgb_soft_3d_y3dsoft_ric": round(is_3d, 5),
            "lgb_raw_1d": ev1,
            "lgb_soft_3d": ev3,
            "elapsed_sec": round(time.time() - t_ab, 2),
        }
        print(
            f"  [{set_name:10s} | {len(feat_list):3d} feats | {time.time() - t_ab:5.1f}s]\n"
            f"    lgb_raw_1d  : IS(20-22) y1d={ev1['2020-2022_IS']['y_1d_rank_ic']:+.4f} | "
            f"OOS(23-26) y1d={ev1['2023-2026_OOS']['y_1d_rank_ic']:+.4f} y1d_open={ev1['2023-2026_OOS']['y_1d_open_rank_ic']:+.4f} "
            f"2025={ev1['2025']['y_1d_rank_ic']:+.4f} (25H2={ev1['2025H2']['y_1d_rank_ic']:+.4f})\n"
            f"    lgb_soft_3d : IS(20-22) y3ds={ev3['2020-2022_IS']['y_3d_soft_rank_ic']:+.4f} | "
            f"OOS(23-26) y3ds={ev3['2023-2026_OOS']['y_3d_soft_rank_ic']:+.4f} y3d={ev3['2023-2026_OOS']['y_3d_rank_ic']:+.4f} "
            f"2025={ev3['2025']['y_3d_soft_rank_ic']:+.4f} (25H2={ev3['2025H2']['y_3d_soft_rank_ic']:+.4f})\n"
            f"    -> IS-only composite selection score = {is_comp:+.5f}",
            flush=True,
        )

    if args.force_feature_set == "auto_is":
        selected_set_name = "v2_plus_v3" if is_scores["v2_plus_v3"] >= is_scores["v2_82"] else "v2_82"
    else:
        selected_set_name = args.force_feature_set
    selected_feats = all_feats if selected_set_name == "v2_plus_v3" else v2_feats
    print(
        f"\n>>> STRICT IS-ONLY FEATURE SELECTION: '{selected_set_name}' ({len(selected_feats)} feats) "
        f"[IS scores: v2_82={is_scores['v2_82']:+.5f} vs v2_plus_v3={is_scores['v2_plus_v3']:+.5f}]\n",
        flush=True,
    )

    # Phase 2.2: Full 14-Fold Training of All 5 Short-Horizon Models
    print(f"=== Phase 2.2: Full 14-Fold Training (5 models × 2 seeds on {selected_set_name}) ===", flush=True)
    dts_all = df.index.get_level_values(0)
    fold_pred_frames: list[pd.DataFrame] = []
    fold_audit_records: list[dict[str, Any]] = []

    for fold in folds:
        t0 = time.time()
        tr_m = (dts_all >= pd.Timestamp(fold.train_start)) & (dts_all <= pd.Timestamp(fold.train_end))
        va_m = (dts_all >= pd.Timestamp(fold.valid_start)) & (dts_all <= pd.Timestamp(fold.valid_end))
        te_m = (dts_all >= pd.Timestamp(fold.test_start)) & (dts_all <= pd.Timestamp(fold.test_end))

        te_X = df.loc[te_m, selected_feats]

        # 1. lgb_raw_1d
        tr_1 = df.loc[tr_m, selected_feats + ["y_1d_xs"]].dropna(subset=["y_1d_xs"])
        va_1 = df.loc[va_m, selected_feats + ["y_1d_xs", "y_1d"]].dropna(subset=["y_1d_xs", "y_1d"])
        sp_1 = assert_actual_split_gaps(
            tr_1.index.get_level_values(0), va_1.index.get_level_values(0), te_X.index.get_level_values(0), fold, cal_map
        )
        p_raw_1d, info_raw_1d = train_predict_lgb_huber_csic(
            tr_1[selected_feats], tr_1["y_1d_xs"], va_1[selected_feats], va_1["y_1d_xs"], va_1["y_1d"], te_X, n_jobs=args.n_jobs
        )

        # 2. lgb_open_1d
        tr_op = df.loc[tr_m, selected_feats + ["y_1d_open_xs"]].dropna(subset=["y_1d_open_xs"])
        va_op = df.loc[va_m, selected_feats + ["y_1d_open_xs", "y_1d_open"]].dropna(subset=["y_1d_open_xs", "y_1d_open"])
        sp_op = assert_actual_split_gaps(
            tr_op.index.get_level_values(0), va_op.index.get_level_values(0), te_X.index.get_level_values(0), fold, cal_map
        )
        p_open_1d, info_open_1d = train_predict_lgb_huber_csic(
            tr_op[selected_feats], tr_op["y_1d_open_xs"], va_op[selected_feats], va_op["y_1d_open_xs"], va_op["y_1d_open"], te_X, n_jobs=args.n_jobs
        )

        # 3. lgb_soft_3d
        tr_3s = df.loc[tr_m, selected_feats + ["y_3d_soft_xs"]].dropna(subset=["y_3d_soft_xs"])
        va_3s = df.loc[va_m, selected_feats + ["y_3d_soft_xs", "y_3d_soft"]].dropna(subset=["y_3d_soft_xs", "y_3d_soft"])
        sp_3s = assert_actual_split_gaps(
            tr_3s.index.get_level_values(0), va_3s.index.get_level_values(0), te_X.index.get_level_values(0), fold, cal_map
        )
        p_soft_3d, info_soft_3d = train_predict_lgb_huber_csic(
            tr_3s[selected_feats], tr_3s["y_3d_soft_xs"], va_3s[selected_feats], va_3s["y_3d_soft_xs"], va_3s["y_3d_soft"], te_X, n_jobs=args.n_jobs
        )

        # 4. cat_raw_1d3d
        tr_cat = df.loc[tr_m, selected_feats + ["y_raw_1d3d"]].dropna(subset=["y_raw_1d3d"])
        va_cat = df.loc[va_m, selected_feats + ["y_raw_1d3d"]].dropna(subset=["y_raw_1d3d"])
        sp_cat = assert_actual_split_gaps(
            tr_cat.index.get_level_values(0), va_cat.index.get_level_values(0), te_X.index.get_level_values(0), fold, cal_map
        )
        p_cat, info_cat = train_predict_catboost_short(
            tr_cat[selected_feats], tr_cat["y_raw_1d3d"], va_cat[selected_feats], va_cat["y_raw_1d3d"], te_X, thread_count=args.n_jobs
        )

        # 5. lgb_rank_3d_raw
        p_rank_3d, info_rank_3d = train_predict_lgb_rank_3d(
            tr_3s[selected_feats], tr_3s["y_3d_soft_xs"], va_3s[selected_feats], va_3s["y_3d_soft"], te_X, n_jobs=args.n_jobs
        )

        fold_df = pd.DataFrame(
            {
                "lgb_raw_1d": p_raw_1d,
                "lgb_open_1d": p_open_1d,
                "lgb_soft_3d": p_soft_3d,
                "cat_raw_1d3d": p_cat,
                "lgb_rank_3d_raw": p_rank_3d,
                "fold": fold.name,
            },
            index=te_X.index,
        )

        z_raw1 = cs_zscore(fold_df["lgb_raw_1d"])
        z_open1 = cs_zscore(fold_df["lgb_open_1d"])
        z_soft3 = cs_zscore(fold_df["lgb_soft_3d"])
        z_cat = cs_zscore(fold_df["cat_raw_1d3d"])
        z_rank3 = cs_zscore(fold_df["lgb_rank_3d_raw"])

        fold_df["gbdt_v3_blend"] = 0.20 * (z_raw1 + z_open1 + z_soft3 + z_cat + z_rank3)
        fold_df["gbdt_v3_open_blend"] = 0.50 * z_open1 + 0.25 * z_soft3 + 0.25 * z_cat

        te_dts_arr = te_X.index.get_level_values(0).to_numpy()
        y_te_1d = df.loc[te_X.index, "y_1d"].to_numpy()
        y_te_op = df.loc[te_X.index, "y_1d_open"].to_numpy()
        y_te_3d = df.loc[te_X.index, "y_3d"].to_numpy()

        ic_raw1 = daily_rank_ic_from_arrays(te_dts_arr, p_raw_1d, y_te_1d)
        ic_op1 = daily_rank_ic_from_arrays(te_dts_arr, p_open_1d, y_te_op)
        ic_s3 = daily_rank_ic_from_arrays(te_dts_arr, p_soft_3d, y_te_3d)
        ic_cat = daily_rank_ic_from_arrays(te_dts_arr, p_cat, y_te_3d)
        ic_rk3 = daily_rank_ic_from_arrays(te_dts_arr, p_rank_3d, y_te_3d)
        ic_bl_1d = daily_rank_ic_from_arrays(te_dts_arr, fold_df["gbdt_v3_blend"].to_numpy(), y_te_1d)
        ic_bl_op = daily_rank_ic_from_arrays(te_dts_arr, fold_df["gbdt_v3_open_blend"].to_numpy(), y_te_op)

        elapsed = time.time() - t0
        print(
            f"[Fold {fold.fold_id:2d}/14 {fold.name}] {elapsed:5.1f}s | "
            f"raw1d(y1)={ic_raw1:+.4f} open1d(y1o)={ic_op1:+.4f} soft3d(y3)={ic_s3:+.4f} "
            f"cat(y3)={ic_cat:+.4f} rk3(y3)={ic_rk3:+.4f} | BLEND(y1)={ic_bl_1d:+.4f} OPEN_BL(y1o)={ic_bl_op:+.4f}",
            flush=True,
        )

        fold_pred_frames.append(fold_df)
        fold_audit_records.append(
            {
                **asdict(fold),
                "train_rows_1d": int(len(tr_1)),
                "valid_rows_1d": int(len(va_1)),
                "train_rows_3d": int(len(tr_3s)),
                "valid_rows_3d": int(len(va_3s)),
                "test_rows": int(len(te_X)),
                "actual_split_1d": sp_1,
                "actual_split_open_1d": sp_op,
                "actual_split_3d_soft": sp_3s,
                "actual_split_cat_1d3d": sp_cat,
                "model_info": {
                    "lgb_raw_1d": info_raw_1d,
                    "lgb_open_1d": info_open_1d,
                    "lgb_soft_3d": info_soft_3d,
                    "cat_raw_1d3d": info_cat,
                    "lgb_rank_3d_raw": info_rank_3d,
                },
                "fold_oos_rank_ic": {
                    "lgb_raw_1d_vs_y1d": round(ic_raw1, 5),
                    "lgb_open_1d_vs_y1d_open": round(ic_op1, 5),
                    "lgb_soft_3d_vs_y3d": round(ic_s3, 5),
                    "cat_raw_1d3d_vs_y3d": round(ic_cat, 5),
                    "lgb_rank_3d_raw_vs_y3d": round(ic_rk3, 5),
                    "gbdt_v3_blend_vs_y1d": round(ic_bl_1d, 5),
                    "gbdt_v3_open_blend_vs_y1d_open": round(ic_bl_op, 5),
                },
                "elapsed_sec": round(elapsed, 2),
            }
        )
        del tr_1, va_1, tr_op, va_op, tr_3s, va_3s, tr_cat, va_cat, te_X
        gc.collect()

    pred_oof = pd.concat(fold_pred_frames).sort_index()
    pred_oof.index.names = ["datetime", "instrument"]

    model_cols = [
        "lgb_raw_1d",
        "lgb_open_1d",
        "lgb_soft_3d",
        "cat_raw_1d3d",
        "lgb_rank_3d_raw",
        "gbdt_v3_blend",
        "gbdt_v3_open_blend",
    ]
    assert not pred_oof.index.has_duplicates
    for c in model_cols:
        assert not pred_oof[c].isna().any(), f"NaN found in {c}!"
        assert np.isfinite(pred_oof[c].to_numpy()).all(), f"Non-finite values in {c}!"
    assert pred_oof["fold"].nunique() == 14

    out_pred.parent.mkdir(parents=True, exist_ok=True)
    pred_oof.to_parquet(out_pred)
    print(f"\nSaved V3 GBDT OOS predictions to {out_pred} | shape={pred_oof.shape}", flush=True)

    model_metrics: dict[str, Any] = {}
    for m in model_cols:
        model_metrics[m] = evaluate_signal_v3(pred_oof[m], df_eval, bench_rets)

    v1_signals = load_v1_baseline_signals(pred_oof.index)
    v1_metrics: dict[str, Any] = {}
    for k, s in v1_signals.items():
        v1_metrics[k] = evaluate_signal_v3(s, df_eval, bench_rets)

    base_models = ["lgb_raw_1d", "lgb_open_1d", "lgb_soft_3d", "cat_raw_1d3d", "lgb_rank_3d_raw"]
    corr_df = pred_oof[base_models + ["gbdt_v3_blend", "gbdt_v3_open_blend"]].copy()
    if "v1_rank50" in v1_signals:
        corr_df["v1_rank50"] = v1_signals["v1_rank50"]
    corr_cols = list(corr_df.columns)
    corr_matrix: dict[str, dict[str, float]] = {}
    for c1 in corr_cols:
        corr_matrix[c1] = {}
        for c2 in corr_cols:
            if c1 == c2:
                corr_matrix[c1][c2] = 1.0
            else:
                cs_c = (
                    corr_df[[c1, c2]]
                    .dropna()
                    .groupby(level=0, sort=False)
                    .apply(lambda g, _c1=c1, _c2=c2: g[_c1].corr(g[_c2], method="spearman"))
                )
                corr_matrix[c1][c2] = round(float(cs_c.mean()), 4)

    print("\n=== V3 Short-Horizon GBDT Headline Metrics ===", flush=True)
    for m in model_cols + list(v1_metrics.keys()):
        mm = model_metrics[m] if m in model_metrics else v1_metrics[m]
        print(f"\nSignal: {m}")
        for p in ("2020-2026", "2020-2022_IS", "2023-2026_OOS", "2020", "2021", "2022", "2023", "2024", "2025", "2025H1", "2025H2", "2026"):
            r = mm.get(p)
            if not r:
                continue
            print(
                f"  {p:13s} | y1d={r['y_1d_rank_ic']:+.4f} (dIR={r['y_1d_daily_icir']:+.3f}) | "
                f"y1d_op={r['y_1d_open_rank_ic']:+.4f} (dIR={r['y_1d_open_daily_icir']:+.3f}) | "
                f"y3d={r['y_3d_rank_ic']:+.4f} | y5n={r['y_5d_neut_rank_ic']:+.4f} | "
                f"Top20-B(1d/1do/3d)={r['top20_minus_bench_y_1d_ann']:+5.1%}/{r['top20_minus_bench_y_1d_open_ann']:+5.1%}/{r['top20_minus_bench_y_3d_ann']:+5.1%}"
            )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": source_desc,
        "pred_oof_path": str(out_pred),
        "total_elapsed_sec": round(time.time() - t_global, 2),
        "n_folds": len(folds),
        "min_strict_td_between": MIN_STRICT_TD_BETWEEN,
        "min_purge_cal_days": MIN_PURGE_CAL_DAYS,
        "feature_selection": {
            "rule": "strictly_2020_2022_IS_composite_0.5*lgb_raw_1d(y_1d)+0.5*lgb_soft_3d(y_3d_soft)",
            "selected_set": selected_set_name,
            "is_scores": {k: round(v, 6) for k, v in is_scores.items()},
            "v2_feature_count": len(v2_feats),
            "v3_extra_feature_count": len(v3_feats),
            "selected_feature_count": len(selected_feats),
            "v3_extra_features": v3_feats,
            "selected_features": selected_feats,
        },
        "ablation": ablation_results,
        "oof_summary": {
            "rows": int(len(pred_oof)),
            "unique_dates": int(pred_oof.index.get_level_values(0).nunique()),
            "unique_instruments": int(pred_oof.index.get_level_values(1).nunique()),
            "min_date": str(pred_oof.index.get_level_values(0).min().date()),
            "max_date": str(pred_oof.index.get_level_values(0).max().date()),
            "columns": list(pred_oof.columns),
        },
        "folds": fold_audit_records,
        "model_metrics": model_metrics,
        "v1_baseline_metrics": v1_metrics,
        "cross_model_spearman_corr": corr_matrix,
    }
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    out_metrics.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved V3 GBDT metrics JSON to {out_metrics} (total {time.time() - t_global:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
