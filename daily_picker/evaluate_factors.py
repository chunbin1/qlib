"""Evaluate Alpha158 factors on CSI300: Rank IC, ICIR, yearly decay, redundancy clusters, and LightGBM OOS permutation importance.

Usage:
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 /Users/lee/code/qlib/.venv/bin/python \
        daily_picker/evaluate_factors.py --horizon 5
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
import qlib
from qlib.constant import REG_CN
from qlib.contrib.data.loader import Alpha158DL
from qlib.data import D

QLIB_DATA_DIR = Path("~/.qlib/qlib_data/cn_data_csi300").expanduser()
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "daily_picks"

TRANSFORMER_FEATURES = {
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
}

_KBAR_NAMES = {"KMID", "KLEN", "KMID2", "KUP", "KUP2", "KLOW", "KLOW2", "KSFT", "KSFT2"}
_OP_RE = re.compile(r"^([A-Z]+?)(\d+)$")


def infer_factor_group(name: str) -> str:
    if name in _KBAR_NAMES:
        return "KBAR"
    m = _OP_RE.match(name)
    if m:
        op = m.group(1)
        if op in {"OPEN", "HIGH", "LOW", "CLOSE", "VWAP"}:
            return "PRICE"
        return op
    return "OTHER"


def _fast_cross_sectional_rank_ic(factor_df: pd.DataFrame, label_s: pd.Series) -> pd.DataFrame:
    """Compute daily cross-sectional pairwise-complete Spearman Rank IC for all factor columns.

    Returns DataFrame indexed by datetime with columns = factor_df.columns.
    """
    common_idx = factor_df.index.intersection(label_s.index)
    f_df = factor_df.loc[common_idx]
    y = label_s.loc[common_idx]
    valid_y = y.notna()
    f_df = f_df.loc[valid_y]
    y = y.loc[valid_y]

    # Fast vectorized path for columns with no missing values
    has_nan = f_df.isna().any(axis=0)
    complete_cols = list(has_nan[~has_nan].index)
    nan_cols = list(has_nan[has_nan].index)

    parts: list[pd.DataFrame] = []
    if complete_cols:
        sub_f = f_df[complete_cols]
        y_rank = y.groupby(level="datetime").rank(pct=False)
        f_rank = sub_f.groupby(level="datetime").rank(pct=False)
        y_dm = y_rank - y_rank.groupby(level="datetime").transform("mean")
        f_dm = f_rank - f_rank.groupby(level="datetime").transform("mean")
        cov = f_dm.mul(y_dm, axis=0).groupby(level="datetime").sum()
        y_ss = (y_dm ** 2).groupby(level="datetime").sum()
        f_ss = (f_dm ** 2).groupby(level="datetime").sum()
        denom = np.sqrt(f_ss.mul(y_ss, axis=0))
        parts.append(cov.div(denom).replace([np.inf, -np.inf], np.nan))

    # Exact pairwise-complete path for columns containing NaNs (e.g., ROC60/STD60 warm-up)
    if nan_cols:
        nan_ics: dict[str, pd.Series] = {}
        for col in nan_cols:
            s = f_df[col]
            mask = s.notna()
            if not mask.any():
                nan_ics[col] = pd.Series(dtype=float)
                continue
            sc = s.loc[mask]
            yc = y.loc[mask]
            yr = yc.groupby(level="datetime").rank(pct=False)
            fr = sc.groupby(level="datetime").rank(pct=False)
            yd = yr - yr.groupby(level="datetime").transform("mean")
            fd = fr - fr.groupby(level="datetime").transform("mean")
            cov_c = (fd * yd).groupby(level="datetime").sum()
            denom_c = np.sqrt((fd ** 2).groupby(level="datetime").sum() * (yd ** 2).groupby(level="datetime").sum())
            nan_ics[col] = cov_c.div(denom_c).replace([np.inf, -np.inf], np.nan)
        parts.append(pd.DataFrame(nan_ics))

    ic_df = pd.concat(parts, axis=1) if len(parts) > 1 else parts[0]
    return ic_df.reindex(columns=factor_df.columns)


def _compute_quantile_returns(
    factor_s: pd.Series,
    label_s: pd.Series,
    direction: float,
    quantile: float = 0.2,
) -> tuple[float, float]:
    """Return (mean_period_long_excess, mean_period_long_short) aligned to factor direction."""
    df = pd.DataFrame({"f": factor_s * direction, "y": label_s}).dropna()
    if df.empty:
        return 0.0, 0.0

    # Group rank pct
    df["rk"] = df.groupby(level="datetime")["f"].rank(pct=True)
    univ_mean = df.groupby(level="datetime")["y"].mean()
    top_mean = df[df["rk"] >= (1.0 - quantile)].groupby(level="datetime")["y"].mean()
    bot_mean = df[df["rk"] <= quantile].groupby(level="datetime")["y"].mean()

    aligned = pd.DataFrame({"univ": univ_mean, "top": top_mean, "bot": bot_mean}).dropna()
    if aligned.empty:
        return 0.0, 0.0
    long_excess = float((aligned["top"] - aligned["univ"]).mean())
    long_short = float((aligned["top"] - aligned["bot"]).mean())
    return long_excess, long_short


def _compute_autocorr_1d(factor_df: pd.DataFrame) -> dict[str, float]:
    """Compute average 1-day cross-sectional Spearman autocorrelation per factor."""
    ranks = factor_df.groupby(level="datetime").rank(pct=True)
    # Shift by 1 trading day per instrument
    shifted = ranks.groupby(level="instrument").shift(1)
    r_dm = ranks - ranks.groupby(level="datetime").transform("mean")
    s_dm = shifted - shifted.groupby(level="datetime").transform("mean")
    cov = (r_dm * s_dm).groupby(level="datetime").sum()
    denom = np.sqrt((r_dm ** 2).groupby(level="datetime").sum() * (s_dm ** 2).groupby(level="datetime").sum())
    ac = cov.div(denom).replace([np.inf, -np.inf], np.nan).mean()
    return {col: (float(val) if pd.notna(val) else 0.0) for col, val in ac.items()}


def _build_redundancy_clusters(
    factor_df: pd.DataFrame,
    icir_map: dict[str, float],
    threshold: float = 0.85,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Cluster factors with |Spearman corr| >= threshold using connected components."""
    # Sample every 5th trading day to keep rank-correlation matrix fast & accurate
    dates = factor_df.index.get_level_values("datetime").unique().sort_values()
    sampled_dates = dates[::5]
    sub = factor_df.loc[factor_df.index.get_level_values("datetime").isin(sampled_dates)]
    # Cross-sectional rank first so correlation is Spearman-like across cross-sections
    sub_rank = sub.groupby(level="datetime").rank(pct=True)
    corr = sub_rank.corr().abs().fillna(0.0)

    cols = list(corr.columns)
    n = len(cols)
    visited = [False] * n
    clusters: list[dict[str, Any]] = []
    factor_cluster_info: dict[str, dict[str, Any]] = {}

    cluster_idx = 0
    for i in range(n):
        if visited[i]:
            continue
        # BFS
        queue = [i]
        visited[i] = True
        comp: list[str] = []
        while queue:
            cur = queue.pop(0)
            comp.append(cols[cur])
            neighbors = np.where(corr.iloc[cur].values >= threshold)[0]
            for nb in neighbors:
                if not visited[nb]:
                    visited[nb] = True
                    queue.append(int(nb))
        if len(comp) > 1:
            cluster_idx += 1
            # Representative = highest |ICIR|
            rep = max(comp, key=lambda name: abs(icir_map.get(name, 0.0)))
            comp_sorted = sorted(comp, key=lambda name: abs(icir_map.get(name, 0.0)), reverse=True)
            clusters.append(
                {
                    "cluster_id": cluster_idx,
                    "representative": rep,
                    "members": comp_sorted,
                    "size": len(comp_sorted),
                }
            )
            for name in comp_sorted:
                factor_cluster_info[name] = {
                    "cluster_id": cluster_idx,
                    "redundant_of": None if name == rep else rep,
                }
    return clusters, factor_cluster_info


def _compute_lgb_permutation_importance(
    factor_df: pd.DataFrame,
    label_s: pd.Series,
    horizon: int = 5,
    split_date: str = "2024-01-01",
    seed: int = 42,
) -> tuple[dict[str, float], float]:
    """Train LightGBM before split_date (with purge gap), compute within-day OOS Rank IC drop."""
    common_idx = factor_df.index.intersection(label_s.index)
    X = factor_df.loc[common_idx]
    y = label_s.loc[common_idx]
    valid = y.notna()
    X = X.loc[valid]
    y = y.loc[valid]

    dt_vals = X.index.get_level_values("datetime")
    unique_dts = dt_vals.unique().sort_values()
    split_ts = pd.Timestamp(split_date)
    test_dts = unique_dts[unique_dts >= split_ts]
    pre_dts = unique_dts[unique_dts < split_ts]

    purge_td = horizon + 1
    if len(pre_dts) <= purge_td + 60 or len(test_dts) < 60:
        cutoff_idx = int(len(unique_dts) * 0.7)
        train_cutoff_idx = max(1, cutoff_idx - purge_td)
        train_mask = dt_vals <= unique_dts[train_cutoff_idx - 1]
        test_mask = dt_vals >= unique_dts[cutoff_idx]
    else:
        train_end_dt = pre_dts[-(purge_td + 1)]
        train_mask = dt_vals <= train_end_dt
        test_mask = dt_vals >= split_ts

    X_train, y_train = X.loc[train_mask], y.loc[train_mask]
    X_test, y_test = X.loc[test_mask], y.loc[test_mask]

    # Cross-sectional rank-normalise label for cleaner LightGBM regression
    y_train_cs = y_train.groupby(level="datetime").transform(lambda s: (s - s.mean()) / (s.std() + 1e-12))

    model = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(X_train, y_train_cs)

    base_pred = pd.Series(model.predict(X_test), index=X_test.index)
    base_ic = float(_fast_cross_sectional_rank_ic(base_pred.to_frame("pred"), y_test)["pred"].mean())

    # Pre-compute contiguous date slices (X_test is sorted by datetime) for fast within-day permutation
    test_dt_codes = X_test.index.get_level_values("datetime").to_numpy()
    _, group_starts = np.unique(test_dt_codes, return_index=True)
    group_slices = [
        slice(int(group_starts[i]), int(group_starts[i + 1]) if i + 1 < len(group_starts) else len(test_dt_codes))
        for i in range(len(group_starts))
    ]

    rng = np.random.default_rng(seed)
    X_perm = X_test.copy()
    perm_drops: dict[str, float] = {}

    for col in X_test.columns:
        orig_col = X_perm[col].to_numpy().copy()
        shuffled = orig_col.copy()
        for sl in group_slices:
            rng.shuffle(shuffled[sl])
        X_perm[col] = shuffled
        perm_pred = pd.Series(model.predict(X_perm), index=X_test.index)
        perm_ic = float(_fast_cross_sectional_rank_ic(perm_pred.to_frame("pred"), y_test)["pred"].mean())
        perm_drops[col] = round(base_ic - perm_ic, 6)
        X_perm[col] = orig_col

    return perm_drops, round(base_ic, 6)


def evaluate_alpha158(
    horizon: int = 5,
    instruments: str = "csi300",
    start_date: str = "2020-01-01",
    end_date: str | None = None,
    corr_threshold: float = 0.85,
    data_dir: Path = QLIB_DATA_DIR,
) -> dict[str, Any]:
    t0 = time.time()
    qlib.init(provider_uri=str(data_dir), region=REG_CN)

    cal_full = D.calendar(start_time=start_date, end_time=None)
    cal = D.calendar(start_time=start_date, end_time=end_date)
    if len(cal) == 0:
        raise RuntimeError(f"No trading calendar found for {start_date} ~ {end_date}")
    actual_start = str(pd.Timestamp(cal[0]).date())
    actual_end = str(pd.Timestamp(cal[-1]).date())

    # Extend fetch window by horizon + 2 trading days so Ref($close, -(horizon+1)) isn't truncated at actual_end
    end_idx = int(np.searchsorted(cal_full, cal[-1]))
    fetch_end_idx = min(end_idx + horizon + 2, len(cal_full) - 1)
    fetch_end = str(pd.Timestamp(cal_full[fetch_end_idx]).date())

    print(f"[evaluate_factors] Loading Alpha158 for {instruments} ({actual_start} ~ {actual_end}), horizon={horizon}d...", flush=True)
    fields, names = Alpha158DL.get_feature_config()
    label_expr = f"Ref($close, -{horizon + 1}) / Ref($close, -1) - 1"

    inst_list = D.instruments(instruments)
    raw_df = D.features(inst_list, fields + [label_expr], start_time=actual_start, end_time=fetch_end)
    # D.features returns MultiIndex (instrument, datetime); swap to (datetime, instrument)
    raw_df = raw_df.swaplevel().sort_index()
    raw_df.index.names = ["datetime", "instrument"]
    raw_df.columns = list(names) + ["__label__"]
    raw_df = raw_df.loc[raw_df.index.get_level_values("datetime") <= pd.Timestamp(actual_end)]

    label_s = raw_df["__label__"]
    factor_df = raw_df[list(names)]

    print("[evaluate_factors] Computing daily Rank IC across 158 factors...", flush=True)
    ic_df = _fast_cross_sectional_rank_ic(factor_df, label_s)

    print("[evaluate_factors] Computing 1-day autocorrelation...", flush=True)
    autocorr_map = _compute_autocorr_1d(factor_df)

    # Compute IC stats & yearly breakdown
    ic_years = sorted({int(dt.year) for dt in ic_df.index.get_level_values("datetime")})
    icir_map: dict[str, float] = {}
    for col in names:
        s = ic_df[col].dropna()
        mean_ic = float(s.mean()) if not s.empty else 0.0
        std_ic = float(s.std()) if len(s) > 1 else 0.0
        icir_map[col] = (mean_ic / std_ic) if std_ic > 1e-12 else 0.0

    print(f"[evaluate_factors] Clustering redundant factors (|corr| >= {corr_threshold})...", flush=True)
    clusters, cluster_info = _build_redundancy_clusters(factor_df, icir_map, threshold=corr_threshold)

    print("[evaluate_factors] Computing LightGBM OOS permutation importance...", flush=True)
    perm_drops, lgb_oos_ic = _compute_lgb_permutation_importance(factor_df, label_s, horizon=horizon)

    ann_scale = 252.0 / float(horizon)
    recent_years = [y for y in ic_years if y >= max(ic_years) - 1]
    early_years = [y for y in ic_years if y <= min(ic_years) + 2]

    print("[evaluate_factors] Computing quantile excess returns & classifying factors...", flush=True)
    factor_rows: list[dict[str, Any]] = []
    dt_years = ic_df.index.get_level_values("datetime").year

    for col in names:
        s = ic_df[col].dropna()
        mean_ic = float(s.mean()) if not s.empty else 0.0
        std_ic = float(s.std()) if len(s) > 1 else 0.0
        icir = icir_map[col]
        direction = 1.0 if mean_ic >= 0 else -1.0
        win_rate = float(((s * direction) > 0).mean()) if not s.empty else 0.0

        yearly_ic: dict[str, float | None] = {}
        for yr in ic_years:
            yr_s = ic_df.loc[dt_years == yr, col].dropna()
            yearly_ic[str(yr)] = round(float(yr_s.mean()), 5) if not yr_s.empty else None

        early_s = ic_df.loc[dt_years.isin(early_years), col].dropna()
        recent_s = ic_df.loc[dt_years.isin(recent_years), col].dropna()
        early_ic = float(early_s.mean()) if not early_s.empty else 0.0
        recent_ic = float(recent_s.mean()) if not recent_s.empty else 0.0

        long_ex_p, ls_p = _compute_quantile_returns(factor_df[col], label_s, direction=direction)
        long_ex_ann = long_ex_p * ann_scale
        ls_ann = ls_p * ann_scale

        perm_drop = perm_drops.get(col, 0.0)
        c_info = cluster_info.get(col, {})
        redundant_of = c_info.get("redundant_of")
        cluster_id = c_info.get("cluster_id")

        # Classification
        nonlinear_only = False
        if abs(early_ic) >= 0.015 and (abs(recent_ic) < 0.008 or (early_ic * recent_ic < 0)):
            status = "decayed"
        elif abs(mean_ic) >= 0.015 and abs(recent_ic) >= 0.008:
            status = "effective"
        elif perm_drop >= 0.0015:
            status = "effective"
            nonlinear_only = True
        else:
            status = "ineffective"

        factor_rows.append(
            {
                "name": col,
                "group": infer_factor_group(col),
                "in_transformer_20": col in TRANSFORMER_FEATURES,
                "status": status,
                "nonlinear_only": nonlinear_only,
                "rank_ic_mean": round(mean_ic, 5),
                "abs_rank_ic": round(abs(mean_ic), 5),
                "rank_ic_std": round(std_ic, 5),
                "icir": round(icir, 4),
                "abs_icir": round(abs(icir), 4),
                "ic_win_rate": round(win_rate, 4),
                "long_excess_annual": round(long_ex_ann, 4),
                "long_short_annual": round(ls_ann, 4),
                "autocorr_1d": round(autocorr_map.get(col, 0.0), 4),
                "early_ic": round(early_ic, 5),
                "recent_ic": round(recent_ic, 5),
                "perm_ic_drop": round(perm_drop, 6),
                "cluster_id": cluster_id,
                "redundant_of": redundant_of,
                "yearly_ic": yearly_ic,
            }
        )

    factor_rows.sort(key=lambda r: r["abs_icir"], reverse=True)

    counts = {
        "total": len(factor_rows),
        "effective": sum(1 for r in factor_rows if r["status"] == "effective"),
        "decayed": sum(1 for r in factor_rows if r["status"] == "decayed"),
        "ineffective": sum(1 for r in factor_rows if r["status"] == "ineffective"),
        "redundant": sum(1 for r in factor_rows if r["redundant_of"] is not None),
        "recommended_keep": sum(
            1 for r in factor_rows if r["status"] == "effective" and r["redundant_of"] is None
        ),
    }

    elapsed = round(time.time() - t0, 2)
    return {
        "meta": {
            "instruments": instruments,
            "horizon": horizon,
            "start_date": actual_start,
            "end_date": actual_end,
            "years": ic_years,
            "early_years": early_years,
            "recent_years": recent_years,
            "corr_threshold": corr_threshold,
            "lgb_oos_base_ic": lgb_oos_ic,
            "elapsed_sec": elapsed,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        },
        "summary": counts,
        "factors": factor_rows,
        "clusters": clusters,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Alpha158 factors on CSI300.")
    parser.add_argument("--horizon", type=int, default=5, choices=[1, 5], help="Forward return horizon in trading days")
    parser.add_argument("--instruments", type=str, default="csi300")
    parser.add_argument("--start", type=str, default="2020-01-01")
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--corr-threshold", type=float, default=0.85)
    parser.add_argument("--data-dir", type=str, default=str(QLIB_DATA_DIR))
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    result = evaluate_alpha158(
        horizon=args.horizon,
        instruments=args.instruments,
        start_date=args.start,
        end_date=args.end,
        corr_threshold=args.corr_threshold,
        data_dir=Path(args.data_dir).expanduser(),
    )

    out_path = (
        Path(args.output).expanduser()
        if args.output
        else DEFAULT_OUTPUT_DIR / f"factor_eval_{args.horizon}d.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[evaluate_factors] Done in {result['meta']['elapsed_sec']}s -> {out_path}", flush=True)
    print(f"[evaluate_factors] Summary: {result['summary']}", flush=True)


if __name__ == "__main__":
    main()
