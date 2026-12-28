"""14-fold Expanding Walk-Forward GBDT & Linear Alpha Pipeline for CSI 300 V2 Steady Alpha.

Trains 4 diverse, style-resilient tabular models across 14 semi-annual folds (2020H1–2026H2)
with STRICT purge gaps (>= 15 trading days strictly between splits and >= 22 calendar days):
  1. lgb_huber_5d_neut : LightGBM Huber loss on y_5d_neut (industry+size neutralized 5d return)
  2. lgb_rank_5d       : LightGBM LambdaRank (top-heavy NDCG weights) on daily discretized y_5d_neut
  3. cat_rmse_multi    : CatBoost RMSE on composite multi-horizon neutralized target (1d/5d/10d)
  4. ridge_neut        : Fold-standardized, cross-sectionally neutralized Ridge on y_5d_neut
  + gbdt_blend         : Strict OOS equal-weight cross-sectional z-score blend of all 4 models

Also runs feature-group ablations (OHLCV-only vs OHLCV+Liquidity vs Full OHLCV+Liq+PIT)
using lgb_huber_5d_neut across all 14 folds.

Usage:
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 ~/code/qlib/.venv/bin/python \
        ~/code/qlib/csi300_v2/train_gbdt.py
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
from sklearn.linear_model import Ridge

CACHE_DIR = Path("~/.qlib/csi300_v2_cache").expanduser()
DEFAULT_DATASET = CACHE_DIR / "csi300_v2_dataset.parquet"
DEFAULT_META = CACHE_DIR / "csi300_v2_meta.json"
DEFAULT_BENCH = CACHE_DIR / "benchmark_regime.parquet"
DEFAULT_OUT_PRED = CACHE_DIR / "pred_gbdt_oof.parquet"
DEFAULT_OUT_METRICS = CACHE_DIR / "gbdt_metrics.json"

# Strict purge gap requirements (y_10d uses T+1..T+11 -> >= 15 trading days strictly between splits)
MIN_STRICT_TD_BETWEEN = 15  # #trading_days strictly between max(split_a) and min(split_b) >= 15
TARGET_STRICT_TD_BETWEEN = 16  # 1-day safety margin above 15
MIN_PURGE_CAL_DAYS = 22

# Nominal 14 semi-annual test windows covering 2020H1–2026H2
NOMINAL_TEST_WINDOWS: list[tuple[int, str, str, str, str]] = [
    # (fold_id, name, nominal_valid_start, test_start, test_end)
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

# Non-feature columns (labels, execution fields, metadata)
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
}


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
    """Derive 14 expanding walk-forward folds directly on the actual trading calendar.

    Guarantees for every fold:
      - #trading_days strictly between max(train) and min(valid) >= MIN_STRICT_TD_BETWEEN (15)
      - #trading_days strictly between max(valid) and min(test)  >= MIN_STRICT_TD_BETWEEN (15)
      - calendar gap >= MIN_PURGE_CAL_DAYS (22) on both boundaries
    """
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

        # Step back valid_end from te_first_idx until strictly >= TARGET_STRICT_TD_BETWEEN AND >= 22 cal days
        va_last_idx = te_first_idx - (TARGET_STRICT_TD_BETWEEN + 1)
        while va_last_idx > 0 and (te_first_ts - cal[va_last_idx]).days < MIN_PURGE_CAL_DAYS:
            va_last_idx -= 1
        va_last_ts = cal[va_last_idx]

        # Valid starts at first trading day >= nominal_valid_start
        va_candidates = cal[(cal >= pd.Timestamp(nom_va_s)) & (cal <= va_last_ts)]
        if len(va_candidates) < 60:
            raise ValueError(f"Fold {name}: insufficient valid dates ({len(va_candidates)})")
        va_first_ts = va_candidates[0]
        va_first_idx = cal_map[va_first_ts]

        # Step back train_end from va_first_idx until strictly >= TARGET_STRICT_TD_BETWEEN AND >= 22 cal days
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

        assert tv_strict_td >= MIN_STRICT_TD_BETWEEN, f"Fold {name}: tr->va strict td {tv_strict_td} < {MIN_STRICT_TD_BETWEEN}"
        assert vt_strict_td >= MIN_STRICT_TD_BETWEEN, f"Fold {name}: va->te strict td {vt_strict_td} < {MIN_STRICT_TD_BETWEEN}"
        assert tv_cal >= MIN_PURGE_CAL_DAYS, f"Fold {name}: tr->va cal {tv_cal} < {MIN_PURGE_CAL_DAYS}"
        assert vt_cal >= MIN_PURGE_CAL_DAYS, f"Fold {name}: va->te cal {vt_cal} < {MIN_PURGE_CAL_DAYS}"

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

    # Verify non-overlapping, contiguous OOS coverage
    oos_all = []
    for i, f in enumerate(folds):
        if i > 0:
            assert pd.Timestamp(folds[i - 1].test_end) < pd.Timestamp(f.test_start), f"Overlap at {f.name}"
        d = cal[(cal >= pd.Timestamp(f.test_start)) & (cal <= pd.Timestamp(f.test_end))]
        oos_all.extend(d.tolist())
    oos_idx = pd.DatetimeIndex(oos_all)
    expected = cal[(cal >= pd.Timestamp("2020-01-01")) & (cal <= cal[-1])]
    assert not oos_idx.has_duplicates, "Duplicate OOS test dates!"
    assert oos_idx.equals(expected), f"OOS dates ({len(oos_idx)}) != expected ({len(expected)})"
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


def cs_ols_neutralize_series(
    y: pd.Series,
    log_mv: pd.Series | None,
    industry: pd.Series | None,
) -> pd.Series:
    """Strictly per-date cross-sectional OLS neutralization on log_circ_mv + industry."""
    idx = y.index
    df_tmp = pd.DataFrame({"y": y.to_numpy(dtype=float)}, index=idx)
    if log_mv is not None:
        df_tmp["lmv"] = log_mv.reindex(idx).to_numpy(dtype=float)
    if industry is not None:
        df_tmp["ind"] = industry.reindex(idx).fillna("OTHER").astype(str).to_numpy()

    out = np.full(len(df_tmp), np.nan, dtype=np.float64)
    dts = idx.get_level_values(0)
    # Fast positional grouping by date
    _, group_starts = np.unique(dts, return_index=True)
    # Use pandas groupby indices (works even if unsorted)
    pos_groups = df_tmp.groupby(level=0, sort=False).indices
    yv_all = df_tmp["y"].to_numpy()
    lmv_all = df_tmp["lmv"].to_numpy() if "lmv" in df_tmp else None
    ind_all = df_tmp["ind"].to_numpy() if "ind" in df_tmp else None

    for _, pos in pos_groups.items():
        yv = yv_all[pos]
        valid_mask = np.isfinite(yv)
        if lmv_all is not None:
            lmv = lmv_all[pos]
            valid_mask = valid_mask & np.isfinite(lmv)
        else:
            lmv = None

        n_valid = int(valid_mask.sum())
        if n_valid < 15:
            if np.isfinite(yv).sum() >= 5:
                m = np.nanmean(yv)
                out[pos] = yv - m
            continue

        vp = pos[valid_mask]
        yv_v = yv[valid_mask]
        cols = [np.ones(n_valid, dtype=np.float64)]
        if lmv is not None:
            lv = lmv[valid_mask]
            lv_std = lv.std()
            if lv_std > 1e-8:
                cols.append((lv - lv.mean()) / lv_std)
        if ind_all is not None:
            iv = ind_all[vp]
            uniq_ind, inv = np.unique(iv, return_inverse=True)
            if len(uniq_ind) > 1:
                dum = np.zeros((n_valid, len(uniq_ind) - 1), dtype=np.float64)
                for k in range(1, len(uniq_ind)):
                    dum[inv == k, k - 1] = 1.0
                cols.append(dum)
        X = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X, yv_v, rcond=None)
        out[vp] = yv_v - X @ beta
    return pd.Series(out, index=idx, dtype=np.float64)


def _is_valid_feature_col(df: pd.DataFrame, col: str) -> bool:
    return (
        col in df.columns
        and pd.api.types.is_numeric_dtype(df[col])
        and not pd.api.types.is_bool_dtype(df[col])
        and col not in NON_FEATURE_EXACT
        and not col.startswith(NON_FEATURE_PREFIXES)
    )


def discover_feature_groups(df: pd.DataFrame, meta_path: Path) -> tuple[list[str], dict[str, list[str]]]:
    """Read feature list and groups from csi300_v2_meta.json, with robust fallback."""
    numeric_cols = [c for c in df.columns if _is_valid_feature_col(df, c)]

    meta_groups: dict[str, list[str]] = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        schema = meta.get("schema") if isinstance(meta.get("schema"), dict) else {}
        fg = (
            schema.get("feature_groups")
            or meta.get("feature_groups")
            or meta.get("features_by_group")
        )
        if isinstance(fg, dict):
            for k, v in fg.items():
                if isinstance(v, list):
                    valid_cols = [c for c in v if _is_valid_feature_col(df, c)]
                    if valid_cols:
                        meta_groups[str(k)] = valid_cols
        elif isinstance(schema.get("feature_cols"), list):
            numeric_cols = [c for c in schema["feature_cols"] if _is_valid_feature_col(df, c)]
        elif isinstance(meta.get("feature_columns"), list):
            numeric_cols = [c for c in meta["feature_columns"] if _is_valid_feature_col(df, c)]

    if meta_groups:
        all_feats: list[str] = []
        seen: set[str] = set()
        for cols in meta_groups.values():
            for c in cols:
                if c not in seen and c not in NON_FEATURE_EXACT and not c.startswith(NON_FEATURE_PREFIXES):
                    all_feats.append(c)
                    seen.add(c)
    else:
        all_feats = numeric_cols

    # Construct ablation groups cleanly: ohlcv, ohlcv_liq, full
    pit_keywords = (
        "ep_", "bp", "roe", "gross_margin", "ocf_", "rev_", "np_", "earnings_",
        "days_since_ann", "post_ann", "pead", "pit_", "pb", "pe", "ps", "profit",
        "growth", "accrual", "sue", "ann_",
    )
    liq_keywords = ("turn", "amount", "amihud", "illig", "illiq", "circ_mv", "mv", "liq", "vol_ratio")

    ohlcv_cols: list[str] = []
    liq_cols: list[str] = []
    pit_cols: list[str] = []

    if meta_groups:
        for gname, cols in meta_groups.items():
            gl = gname.lower()
            valid = [c for c in cols if c in all_feats]
            if any(k in gl for k in ("fund", "pit", "pead", "val", "earn", "fin")):
                pit_cols.extend(valid)
            elif any(k in gl for k in ("liq", "turn", "size", "cap", "micro")):
                liq_cols.extend(valid)
            else:
                ohlcv_cols.extend(valid)
        # If meta lumped price_volume + liquidity together, split liquidity keywords out for ablation
        if not liq_cols:
            new_ohlcv = []
            for c in ohlcv_cols:
                if any(k in c.lower() for k in liq_keywords):
                    liq_cols.append(c)
                else:
                    new_ohlcv.append(c)
            ohlcv_cols = new_ohlcv
    else:
        for c in all_feats:
            cl = c.lower()
            if any(k in cl for k in pit_keywords):
                pit_cols.append(c)
            elif any(k in cl for k in liq_keywords):
                liq_cols.append(c)
            else:
                ohlcv_cols.append(c)

    # Deduplicate preserving order
    def _dedup(xs: list[str]) -> list[str]:
        seen_s: set[str] = set()
        res = []
        for x in xs:
            if x not in seen_s:
                res.append(x)
                seen_s.add(x)
        return res

    ohlcv_cols = _dedup(ohlcv_cols)
    liq_cols = _dedup(liq_cols)
    pit_cols = _dedup(pit_cols)

    ablation_sets = {
        "ohlcv_only": ohlcv_cols if ohlcv_cols else all_feats,
        "ohlcv_liq": _dedup(ohlcv_cols + liq_cols) if (ohlcv_cols or liq_cols) else all_feats,
        "full": all_feats,
    }
    return all_feats, ablation_sets


def discretize_daily_relevance(y: pd.Series, n_bins: int = 10) -> pd.Series:
    """Map daily cross-sectional target y to symmetric equal-frequency decile labels 0..(n_bins-1).

    Uses symmetric equal-width quantile bins + linear label_gain so E[gain(y)] has zero
    convexity (Jensen's inequality) bias toward high-volatility lottery stocks; top-heavy
    Top20/Top50 focus comes purely from LambdaRank's logarithmic NDCG rank discount.
    """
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


def train_predict_lgb_huber(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
    X_te: pd.DataFrame,
    seeds: tuple[int, ...] = (42, 2024),
    n_jobs: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train LightGBM with Huber loss on y_5d_neut, averaging across seeds."""
    # Set Huber delta strictly from training target scale (1.5 * robust std)
    y_tr_np = y_tr.to_numpy(dtype=np.float64)
    mad = float(np.nanmedian(np.abs(y_tr_np - np.nanmedian(y_tr_np))))
    huber_alpha = float(np.clip(1.5 * 1.4826 * mad, 0.02, 0.15))

    preds = np.zeros(len(X_te), dtype=np.float64)
    best_iters: list[int] = []

    for seed in seeds:
        params = {
            "objective": "huber",
            "alpha": huber_alpha,
            "metric": "huber",
            "learning_rate": 0.03,
            "num_leaves": 31,
            "max_depth": 6,
            "min_child_samples": 120,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.7,
            "reg_alpha": 10.0,
            "reg_lambda": 50.0,
            "n_estimators": 1200,
            "random_state": seed,
            "n_jobs": n_jobs,
            "force_col_wise": True,
            "verbose": -1,
        }
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_tr,
            y_tr_np,
            eval_set=[(X_va, y_va.to_numpy(dtype=np.float64))],
            callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)],
        )
        preds += model.predict(X_te) / len(seeds)
        best_iters.append(int(model.best_iteration_ or params["n_estimators"]))
        del model

    return preds, {"huber_alpha": round(huber_alpha, 5), "best_iters": best_iters}


def make_fast_cs_ic_feval(dates: np.ndarray, y_true: np.ndarray):
    """Vectorized daily cross-sectional Pearson IC on pre-standardized y_true (<1ms/iter)."""
    _, inv = np.unique(dates, return_inverse=True)
    n_groups = int(inv.max()) + 1
    counts = np.bincount(inv, minlength=n_groups).astype(np.float64)
    valid_g = counts >= 10

    # Pre-demean and unit-normalize y per date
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


def train_predict_lgb_rank(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
    X_te: pd.DataFrame,
    seeds: tuple[int, ...] = (42, 2024),
    n_jobs: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train LightGBM LambdaRank with symmetric linear decile gains + smooth IC early stopping."""
    # Ensure strict chronological grouping by date
    tr_order = np.argsort(X_tr.index.get_level_values(0).to_numpy(), kind="mergesort")
    va_order = np.argsort(X_va.index.get_level_values(0).to_numpy(), kind="mergesort")

    X_tr_s = X_tr.iloc[tr_order]
    y_tr_rel = discretize_daily_relevance(y_tr.iloc[tr_order], n_bins=10)
    tr_groups = X_tr_s.groupby(level=0, sort=False).size().to_numpy(dtype=np.int32)

    X_va_s = X_va.iloc[va_order]
    y_va_s = y_va.iloc[va_order]
    y_va_rel = discretize_daily_relevance(y_va_s, n_bins=10)
    va_groups = X_va_s.groupby(level=0, sort=False).size().to_numpy(dtype=np.int32)

    # Smooth cross-sectional IC on validation y_5d_neut ranks for stable early stopping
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
        best_iters.append(int(model.best_iteration_ or 1000))
        del model

    return preds, {"best_iters": best_iters}


def train_predict_catboost(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
    X_te: pd.DataFrame,
    seeds: tuple[int, ...] = (42, 2024),
    thread_count: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train CatBoost RMSE on multi-horizon composite neutralized target."""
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


def train_predict_ridge_neut(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
    X_te: pd.DataFrame,
    log_mv: pd.Series | None,
    industry: pd.Series | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fold-standardized Ridge regression on y_5d_neut with strictly train-fitted preprocessing.

    All clipping quantiles, medians, means, and stds are fit STRICTLY on X_tr (never valid/test).
    Ridge alpha is chosen strictly on valid daily Rank IC.
    Test predictions are cross-sectionally neutralized on log_mv + industry per date (zero time leakage).
    """
    X_tr_np = X_tr.to_numpy(dtype=np.float64, copy=True)
    X_va_np = X_va.to_numpy(dtype=np.float64, copy=True)
    X_te_np = X_te.to_numpy(dtype=np.float64, copy=True)

    # Replace inf with NaN
    X_tr_np[~np.isfinite(X_tr_np)] = np.nan
    X_va_np[~np.isfinite(X_va_np)] = np.nan
    X_te_np[~np.isfinite(X_te_np)] = np.nan

    # Fit robust clip bounds, medians, means, stds STRICTLY on training split
    q01 = np.nanpercentile(X_tr_np, 1, axis=0)
    q99 = np.nanpercentile(X_tr_np, 99, axis=0)
    medians = np.nanmedian(X_tr_np, axis=0)

    # Handle any all-NaN column in early folds cleanly
    all_nan = ~np.isfinite(medians)
    q01[all_nan] = 0.0
    q99[all_nan] = 0.0
    medians[all_nan] = 0.0

    def _transform_clip_impute(arr: np.ndarray) -> np.ndarray:
        out = np.clip(arr, q01, q99)
        nan_mask = ~np.isfinite(out)
        if nan_mask.any():
            col_idx = np.where(nan_mask)[1]
            out[nan_mask] = medians[col_idx]
        return out

    X_tr_c = _transform_clip_impute(X_tr_np)
    mean_tr = X_tr_c.mean(axis=0)
    std_tr = X_tr_c.std(axis=0)
    std_tr[std_tr < 1e-8] = 1.0

    X_tr_z = np.clip((X_tr_c - mean_tr) / std_tr, -5.0, 5.0)
    X_va_z = np.clip((_transform_clip_impute(X_va_np) - mean_tr) / std_tr, -5.0, 5.0)
    X_te_z = np.clip((_transform_clip_impute(X_te_np) - mean_tr) / std_tr, -5.0, 5.0)

    # Zero out columns that were all-NaN in train
    if all_nan.any():
        X_tr_z[:, all_nan] = 0.0
        X_va_z[:, all_nan] = 0.0
        X_te_z[:, all_nan] = 0.0

    y_tr_np = y_tr.to_numpy(dtype=np.float64)
    y_va_np = y_va.to_numpy(dtype=np.float64)
    va_dates = X_va.index.get_level_values(0).to_numpy()

    best_alpha = 1e4
    best_ic = -np.inf
    best_model: Ridge | None = None

    for alpha in (1e2, 1e3, 1e4, 1e5, 1e6):
        m = Ridge(alpha=alpha, fit_intercept=True, random_state=42)
        m.fit(X_tr_z, y_tr_np)
        va_pred = m.predict(X_va_z)
        ic = daily_rank_ic_from_arrays(va_dates, va_pred, y_va_np)
        if np.isfinite(ic) and ic > best_ic:
            best_ic = ic
            best_alpha = alpha
            best_model = m

    if best_model is None:
        best_alpha = 1e4
        best_model = Ridge(alpha=best_alpha, fit_intercept=True, random_state=42)
        best_model.fit(X_tr_z, y_tr_np)
    raw_te_pred = pd.Series(best_model.predict(X_te_z), index=X_te.index)
    # Cross-sectionally neutralize Ridge predictions on same-day size & industry
    neut_te_pred = cs_ols_neutralize_series(raw_te_pred, log_mv, industry).fillna(raw_te_pred)
    return neut_te_pred.to_numpy(dtype=np.float64), {
        "best_alpha": float(best_alpha),
        "valid_rank_ic": round(float(best_ic), 5) if np.isfinite(best_ic) else None,
        "all_nan_train_cols": int(all_nan.sum()),
    }


def evaluate_signal_table(
    pred_s: pd.Series,
    df_eval: pd.DataFrame,
    bench_ret_1d: pd.Series | None,
    bench_ret_5d: pd.Series | None,
) -> dict[str, Any]:
    """Compute IC, Rank IC, ICIR, and Top20-minus-benchmark spread by period & calendar year."""
    merged = pd.DataFrame({"score": pred_s}).join(
        df_eval[["y_1d", "y_5d", "y_5d_neut", "y_10d"]], how="inner"
    )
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

        for tgt in ("y_5d", "y_5d_neut", "y_1d"):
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

            ic_mean = float(ic_ser.mean()) if len(ic_ser) else float("nan")
            ric_mean = float(ric_ser.mean()) if len(ric_ser) else float("nan")
            ric_std = float(ric_ser.std()) if len(ric_ser) > 1 else float("nan")
            # Daily ICIR and annualized ICIR (for 1d use sqrt(252); for 5d overlap also report daily ICIR)
            daily_icir = float(ric_mean / ric_std) if (np.isfinite(ric_std) and ric_std > 1e-12) else float("nan")
            ann_icir = float(daily_icir * np.sqrt(252.0)) if np.isfinite(daily_icir) else float("nan")

            rec[f"{tgt}_ic"] = round(ic_mean, 5)
            rec[f"{tgt}_rank_ic"] = round(ric_mean, 5)
            rec[f"{tgt}_daily_icir"] = round(daily_icir, 4)
            rec[f"{tgt}_ann_icir"] = round(ann_icir, 4)

        # Top20 minus benchmark spread (1d & 5d daily average and annualized)
        s_t = sub[["score", "y_1d", "y_5d"]].dropna(subset=["score", "y_1d"]).copy()
        s_t["rk"] = s_t.groupby(level=0)["score"].rank(ascending=False, method="first")
        top20 = s_t[s_t["rk"] <= 20]
        top50 = s_t[s_t["rk"] <= 50]

        t20_1d = top20.groupby(level=0)["y_1d"].mean()
        t50_1d = top50.groupby(level=0)["y_1d"].mean()
        ew_1d = s_t.groupby(level=0)["y_1d"].mean()
        if bench_ret_1d is not None:
            b1 = bench_ret_1d.reindex(t20_1d.index).fillna(ew_1d)
        else:
            b1 = ew_1d
        ex20_1d = t20_1d - b1
        ex50_1d = t50_1d - b1

        rec["top20_minus_bench_1d_ann"] = round(float(ex20_1d.mean() * 252.0), 4)
        rec["top50_minus_bench_1d_ann"] = round(float(ex50_1d.mean() * 252.0), 4)
        rec["top20_minus_ew_1d_ann"] = round(float((t20_1d - ew_1d).mean() * 252.0), 4)

        t20_5d = top20.groupby(level=0)["y_5d"].mean().dropna()
        ew_5d = s_t.groupby(level=0)["y_5d"].mean().dropna()
        if bench_ret_5d is not None:
            b5 = bench_ret_5d.reindex(t20_5d.index).fillna(ew_5d)
        else:
            b5 = ew_5d
        rec["top20_minus_bench_5d_mean"] = round(float((t20_5d - b5).mean()), 5)
        rec["top20_minus_bench_5d_ann"] = round(float((t20_5d - b5).mean() * 50.4), 4)
        out[label] = rec

    return out


def run_ablation_lgb_huber(
    df: pd.DataFrame,
    folds: list[FoldSpec],
    cal_map: dict[pd.Timestamp, int],
    feature_cols: list[str],
    ablation_name: str,
    n_jobs: int = 4,
) -> pd.Series:
    """Run 14-fold lgb_huber_5d_neut on a given feature subset for clean ablation."""
    dts_all = df.index.get_level_values(0)
    preds_list: list[pd.Series] = []
    for fold in folds:
        tr_mask = (dts_all >= pd.Timestamp(fold.train_start)) & (dts_all <= pd.Timestamp(fold.train_end))
        va_mask = (dts_all >= pd.Timestamp(fold.valid_start)) & (dts_all <= pd.Timestamp(fold.valid_end))
        te_mask = (dts_all >= pd.Timestamp(fold.test_start)) & (dts_all <= pd.Timestamp(fold.test_end))

        tr_df = df.loc[tr_mask, feature_cols + ["y_5d_neut"]].dropna(subset=["y_5d_neut"])
        va_df = df.loc[va_mask, feature_cols + ["y_5d_neut"]].dropna(subset=["y_5d_neut"])
        te_df = df.loc[te_mask, feature_cols]

        assert_actual_split_gaps(
            tr_df.index.get_level_values(0),
            va_df.index.get_level_values(0),
            te_df.index.get_level_values(0),
            fold,
            cal_map,
        )
        p, _ = train_predict_lgb_huber(
            tr_df[feature_cols],
            tr_df["y_5d_neut"],
            va_df[feature_cols],
            va_df["y_5d_neut"],
            te_df,
            seeds=(42,),
            n_jobs=n_jobs,
        )
        preds_list.append(pd.Series(p, index=te_df.index, name=ablation_name))
    return pd.concat(preds_list).sort_index()


def load_benchmark_fwd_returns(bench_path: Path) -> tuple[pd.Series | None, pd.Series | None]:
    if not bench_path.exists():
        return None, None
    bdf = pd.read_parquet(bench_path)
    if "datetime" in bdf.columns:
        bdf = bdf.set_index("datetime")
    bdf.index = pd.DatetimeIndex(bdf.index)
    bdf = bdf.sort_index()
    close_col = None
    for c in ("close", "bench_close", "csi300_close", "SH000300_close"):
        if c in bdf.columns:
            close_col = c
            break
    if close_col is None:
        return None, None
    c = bdf[close_col].astype(float)
    # T+1 close -> T+2 close and T+1 close -> T+6 close
    return c.shift(-2) / c.shift(-1) - 1.0, c.shift(-6) / c.shift(-1) - 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description="CSI 300 V2 14-fold GBDT + Linear Alpha Trainer")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META)
    parser.add_argument("--bench", type=Path, default=DEFAULT_BENCH)
    parser.add_argument("--out-pred", type=Path, default=DEFAULT_OUT_PRED)
    parser.add_argument("--out-metrics", type=Path, default=DEFAULT_OUT_METRICS)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--skip-ablation", action="store_true")
    args = parser.parse_args()

    t_global = time.time()
    print(f"=== CSI 300 V2 GBDT + Linear Trainer ===")
    print(f"Loading dataset: {args.dataset}")
    df = pd.read_parquet(args.dataset)
    if not isinstance(df.index, pd.MultiIndex):
        if {"datetime", "instrument"}.issubset(df.columns):
            df["datetime"] = pd.to_datetime(df["datetime"])
            df = df.set_index(["datetime", "instrument"])
        else:
            raise ValueError("Dataset must have MultiIndex (datetime, instrument) or matching columns")
    df.index = pd.MultiIndex.from_arrays(
        [pd.DatetimeIndex(df.index.get_level_values(0)), df.index.get_level_values(1).astype(str)],
        names=["datetime", "instrument"],
    )
    df = df.sort_index()
    print(f"Dataset shape: {df.shape} | dates: {df.index.get_level_values(0).min().date()} ~ {df.index.get_level_values(0).max().date()}")

    # Verify required labels exist
    for col in ("y_1d", "y_5d", "y_10d", "y_1d_neut", "y_5d_neut"):
        if col not in df.columns:
            raise ValueError(f"Required label column '{col}' missing from dataset! Available: {list(df.columns)}")

    # Build strictly same-day neutralized 10d label and composite multi-horizon target
    log_mv_s = df["log_circ_mv"] if "log_circ_mv" in df.columns else None
    ind_s = df["industry"] if "industry" in df.columns else None

    if "y_10d_neut" in df.columns:
        y_10d_neut = df["y_10d_neut"]
    else:
        print("Computing strictly same-day cross-sectionally neutralized y_10d_neut...")
        y_10d_neut = cs_ols_neutralize_series(df["y_10d"], log_mv_s, ind_s)
    df["y_multi_neut"] = (
        0.20 * cs_zscore(df["y_1d_neut"])
        + 0.50 * cs_zscore(df["y_5d_neut"])
        + 0.30 * cs_zscore(y_10d_neut)
    )
    # Mask where any constituent target is NaN so we don't train on partial future targets
    valid_multi = df["y_1d_neut"].notna() & df["y_5d_neut"].notna() & y_10d_neut.notna()
    df.loc[~valid_multi, "y_multi_neut"] = np.nan

    all_feats, ablation_sets = discover_feature_groups(df, args.meta)
    print(
        f"Features discovered: full={len(all_feats)} | "
        f"ohlcv_only={len(ablation_sets['ohlcv_only'])} | ohlcv_liq={len(ablation_sets['ohlcv_liq'])}"
    )

    # Replace +/- inf in features with NaN
    feat_block = df[all_feats].to_numpy(dtype=np.float32, copy=True)
    feat_block[~np.isfinite(feat_block)] = np.nan
    df[all_feats] = feat_block

    cal = pd.DatetimeIndex(df.index.get_level_values(0).unique()).sort_values()
    cal_map = {ts: i for i, ts in enumerate(cal)}
    folds = build_strict_14_folds(cal)
    print(f"Built {len(folds)} strict folds (all strict_td_between >= {MIN_STRICT_TD_BETWEEN}, cal_gap >= {MIN_PURGE_CAL_DAYS}):")
    for f in folds:
        print(
            f"  Fold {f.fold_id:2d} {f.name}: tr={f.train_start}~{f.train_end} "
            f"(gap {f.train_valid_strict_td_gap}td/{f.train_valid_cal_gap}d) "
            f"va={f.valid_start}~{f.valid_end} "
            f"(gap {f.valid_test_strict_td_gap}td/{f.valid_test_cal_gap}d) "
            f"te={f.test_start}~{f.test_end} ({f.test_trading_days}d)"
        )

    dts_all = df.index.get_level_values(0)
    fold_pred_frames: list[pd.DataFrame] = []
    fold_audit_records: list[dict[str, Any]] = []

    for fold in folds:
        t0 = time.time()
        tr_mask = (dts_all >= pd.Timestamp(fold.train_start)) & (dts_all <= pd.Timestamp(fold.train_end))
        va_mask = (dts_all >= pd.Timestamp(fold.valid_start)) & (dts_all <= pd.Timestamp(fold.valid_end))
        te_mask = (dts_all >= pd.Timestamp(fold.test_start)) & (dts_all <= pd.Timestamp(fold.test_end))

        # For 5d models (lgb_huber, lgb_rank, ridge_neut)
        tr_5d = df.loc[tr_mask, all_feats + ["y_5d_neut"]].dropna(subset=["y_5d_neut"])
        va_5d = df.loc[va_mask, all_feats + ["y_5d_neut"]].dropna(subset=["y_5d_neut"])

        # For multi-horizon CatBoost (y_1d_neut, y_5d_neut, y_10d_neut)
        tr_mh = df.loc[tr_mask, all_feats + ["y_multi_neut"]].dropna(subset=["y_multi_neut"])
        va_mh = df.loc[va_mask, all_feats + ["y_multi_neut"]].dropna(subset=["y_multi_neut"])

        te_X = df.loc[te_mask, all_feats]

        # Strict runtime leakage assertions on actual rows fed to models
        split_5d = assert_actual_split_gaps(
            tr_5d.index.get_level_values(0),
            va_5d.index.get_level_values(0),
            te_X.index.get_level_values(0),
            fold,
            cal_map,
        )
        split_mh = assert_actual_split_gaps(
            tr_mh.index.get_level_values(0),
            va_mh.index.get_level_values(0),
            te_X.index.get_level_values(0),
            fold,
            cal_map,
        )

        # 1. LightGBM Huber on y_5d_neut
        p_huber, info_huber = train_predict_lgb_huber(
            tr_5d[all_feats], tr_5d["y_5d_neut"], va_5d[all_feats], va_5d["y_5d_neut"], te_X, n_jobs=args.n_jobs
        )

        # 2. LightGBM LambdaRank on discretized y_5d_neut
        p_rank, info_rank = train_predict_lgb_rank(
            tr_5d[all_feats], tr_5d["y_5d_neut"], va_5d[all_feats], va_5d["y_5d_neut"], te_X, n_jobs=args.n_jobs
        )

        # 3. CatBoost RMSE on y_multi_neut
        p_cat, info_cat = train_predict_catboost(
            tr_mh[all_feats], tr_mh["y_multi_neut"], va_mh[all_feats], va_mh["y_multi_neut"], te_X, thread_count=args.n_jobs
        )

        # 4. Fold-standardized Ridge on y_5d_neut
        p_ridge, info_ridge = train_predict_ridge_neut(
            tr_5d[all_feats], tr_5d["y_5d_neut"], va_5d[all_feats], va_5d["y_5d_neut"], te_X, log_mv_s, ind_s
        )

        fold_df = pd.DataFrame(
            {
                "lgb_huber_5d_neut": p_huber,
                "lgb_rank_5d": p_rank,
                "cat_rmse_multi": p_cat,
                "ridge_neut": p_ridge,
                "fold": fold.name,
            },
            index=te_X.index,
        )

        # Strict OOS equal-weight cross-sectional z-score blend (per date, zero lookahead)
        fold_df["gbdt_blend"] = 0.25 * (
            cs_zscore(fold_df["lgb_huber_5d_neut"])
            + cs_zscore(fold_df["lgb_rank_5d"])
            + cs_zscore(fold_df["cat_rmse_multi"])
            + cs_zscore(fold_df["ridge_neut"])
        )

        # Quick fold OOS Rank IC readout
        y_te_5d_neut = df.loc[te_X.index, "y_5d_neut"]
        te_dts_arr = te_X.index.get_level_values(0).to_numpy()
        fold_ics = {
            m: round(daily_rank_ic_from_arrays(te_dts_arr, fold_df[m].to_numpy(), y_te_5d_neut.to_numpy()), 5)
            for m in ("lgb_huber_5d_neut", "lgb_rank_5d", "cat_rmse_multi", "ridge_neut", "gbdt_blend")
        }
        elapsed = time.time() - t0
        print(
            f"[Fold {fold.fold_id:2d}/14 {fold.name}] {elapsed:5.1f}s | rows={len(te_X):5d} | "
            f"OOS y_5d_neut RankIC: huber={fold_ics['lgb_huber_5d_neut']:+.4f} "
            f"rank={fold_ics['lgb_rank_5d']:+.4f} cat={fold_ics['cat_rmse_multi']:+.4f} "
            f"ridge={fold_ics['ridge_neut']:+.4f} | BLEND={fold_ics['gbdt_blend']:+.4f}",
            flush=True,
        )

        fold_pred_frames.append(fold_df)
        fold_audit_records.append(
            {
                **asdict(fold),
                "train_rows_5d": int(len(tr_5d)),
                "valid_rows_5d": int(len(va_5d)),
                "train_rows_mh": int(len(tr_mh)),
                "valid_rows_mh": int(len(va_mh)),
                "test_rows": int(len(te_X)),
                "actual_split_5d": split_5d,
                "actual_split_mh": split_mh,
                "model_info": {
                    "lgb_huber_5d_neut": info_huber,
                    "lgb_rank_5d": info_rank,
                    "cat_rmse_multi": info_cat,
                    "ridge_neut": info_ridge,
                },
                "fold_oos_y5d_neut_rank_ic": fold_ics,
                "elapsed_sec": round(elapsed, 2),
            }
        )
        del tr_5d, va_5d, tr_mh, va_mh, te_X
        gc.collect()

    pred_oof = pd.concat(fold_pred_frames).sort_index()
    pred_oof.index.names = ["datetime", "instrument"]

    # Strict OOS integrity assertions
    assert not pred_oof.index.has_duplicates, "Duplicate (datetime, instrument) in OOS predictions!"
    model_cols = ["lgb_huber_5d_neut", "lgb_rank_5d", "cat_rmse_multi", "ridge_neut", "gbdt_blend"]
    for c in model_cols:
        assert not pred_oof[c].isna().any(), f"NaN found in {c}!"
        assert np.isfinite(pred_oof[c].to_numpy()).all(), f"Non-finite values in {c}!"
    assert pred_oof["fold"].nunique() == 14, f"Expected 14 folds, got {pred_oof['fold'].nunique()}"

    args.out_pred.parent.mkdir(parents=True, exist_ok=True)
    pred_oof.to_parquet(args.out_pred)
    print(f"\nSaved OOS predictions to {args.out_pred} | shape={pred_oof.shape}")

    # Evaluate full metrics across all models
    bench_1d, bench_5d = load_benchmark_fwd_returns(args.bench)
    df_eval = df.loc[pred_oof.index, ["y_1d", "y_5d", "y_5d_neut", "y_10d"]]

    model_metrics: dict[str, Any] = {}
    for m in model_cols:
        model_metrics[m] = evaluate_signal_table(pred_oof[m], df_eval, bench_1d, bench_5d)

    # Cross-model OOS prediction correlation (daily mean Spearman corr)
    corr_matrix: dict[str, dict[str, float]] = {}
    base_models = ["lgb_huber_5d_neut", "lgb_rank_5d", "cat_rmse_multi", "ridge_neut"]
    for m1 in base_models:
        corr_matrix[m1] = {}
        for m2 in base_models:
            if m1 == m2:
                corr_matrix[m1][m2] = 1.0
            else:
                cs_corrs = pred_oof[[m1, m2]].groupby(level=0, sort=False).apply(
                    lambda g, _m1=m1, _m2=m2: g[_m1].corr(g[_m2], method="spearman")
                )
                corr_matrix[m1][m2] = round(float(cs_corrs.mean()), 4)

    # Feature-group ablations (OHLCV-only vs OHLCV+Liquidity vs Full)
    ablation_metrics: dict[str, Any] = {}
    if not args.skip_ablation:
        print("\n=== Running Feature-Group Ablations (lgb_huber_5d_neut, 14 folds) ===")
        for ab_name in ("ohlcv_only", "ohlcv_liq", "full"):
            t_ab = time.time()
            cols = ablation_sets[ab_name]
            ab_pred = run_ablation_lgb_huber(df, folds, cal_map, cols, ab_name, n_jobs=args.n_jobs)
            ab_eval = evaluate_signal_table(ab_pred, df_eval, bench_1d, bench_5d)
            ablation_metrics[ab_name] = {
                "n_features": len(cols),
                "metrics": ab_eval,
                "elapsed_sec": round(time.time() - t_ab, 2),
            }
            m_all = ab_eval["2020-2026"]
            m_oos = ab_eval["2023-2026_OOS"]
            m_25 = ab_eval.get("2025", {})
            print(
                f"  Ablation {ab_name:10s} ({len(cols):3d} feats) | "
                f"20-26 y5d_neut RIC={m_all['y_5d_neut_rank_ic']:+.4f} | "
                f"23-26 y5d_neut RIC={m_oos['y_5d_neut_rank_ic']:+.4f} y5d RIC={m_oos['y_5d_rank_ic']:+.4f} | "
                f"2025 y5d_neut RIC={m_25.get('y_5d_neut_rank_ic', float('nan')):+.4f} | "
                f"{time.time() - t_ab:.1f}s"
            )

    # Print headline summary table
    print("\n=== Headline OOS Rank IC (y_5d_neut / y_5d / y_1d) & Top20-Bench Spread ===")
    for m in model_cols:
        print(f"\nModel: {m}")
        for p in ("2020-2026", "2020-2022_IS", "2023-2026_OOS", "2020", "2021", "2022", "2023", "2024", "2025", "2025H1", "2025H2", "2026"):
            r = model_metrics[m].get(p)
            if not r:
                continue
            print(
                f"  {p:13s} | y5d_neut RIC={r['y_5d_neut_rank_ic']:+.4f} (dICIR={r['y_5d_neut_daily_icir']:+.3f}) | "
                f"y5d RIC={r['y_5d_rank_ic']:+.4f} | y1d RIC={r['y_1d_rank_ic']:+.4f} | "
                f"Top20-B(1d_ann)={r['top20_minus_bench_1d_ann']:+6.1%} Top20-B(5d_ann)={r['top20_minus_bench_5d_ann']:+6.1%}"
            )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(args.dataset),
        "pred_oof_path": str(args.out_pred),
        "total_elapsed_sec": round(time.time() - t_global, 2),
        "n_folds": len(folds),
        "min_strict_td_between": MIN_STRICT_TD_BETWEEN,
        "min_purge_cal_days": MIN_PURGE_CAL_DAYS,
        "feature_count": len(all_feats),
        "features": all_feats,
        "ablation_feature_counts": {k: len(v) for k, v in ablation_sets.items()},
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
        "cross_model_spearman_corr": corr_matrix,
        "ablations": ablation_metrics,
    }
    args.out_metrics.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved GBDT metrics JSON to {args.out_metrics} (total {time.time() - t_global:.1f}s)")


if __name__ == "__main__":
    main()
