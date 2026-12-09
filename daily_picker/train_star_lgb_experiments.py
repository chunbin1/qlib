"""Model-layer improvement experiments (LightGBM family) for STAR Market (科创板).

Strictly leakage-free 8-fold semi-annual expanding-window validation (OOS: 2023-01-01 ~ 2026-11-26)
with hard trading-day purge gap assertions:
  - 1d label (Ref($close,-2)/Ref($close,-1)-1): purge gap >= 3 trading days & >= 7 calendar days
  - 5d label (Ref($close,-6)/Ref($close,-1)-1): purge gap >= 7 trading days & >= 12 calendar days

Experiments trained & evaluated strictly on STAR Market (`star_market`, 621 stocks incl. delisted):
  1. lgb_star_tuned_1d   : STAR-native Alpha158, tuned LGB + CSRankNorm 1d label
  2. lgb_star_tuned_5d   : STAR-native Alpha158, tuned LGB + CSRankNorm 5d label
  3. lgb_dual20_1d       : Dual-20cm (ChiNext+STAR) train -> STAR valid/test, 1d CSRankNorm
  4. lgb_dual20_5d       : Dual-20cm (ChiNext+STAR) train -> STAR valid/test, 5d CSRankNorm
  5. lgb_allcn_5d        : All-A-share (2018+) train -> STAR valid/test, 5d CSRankNorm
  6. lgb_star_plus_5d    : STAR-native Alpha158 + STAR custom microstructure/regime features, 5d
  7. lgb_dual20_plus_5d  : Dual-20cm Alpha158 + custom microstructure/regime features, 5d
"""
from __future__ import annotations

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

import lightgbm as lgb
import numpy as np
import pandas as pd
import qlib
from qlib.constant import REG_CN
from qlib.contrib.data.loader import Alpha158DL
from qlib.data import D

QLIB_DATA_DIR = Path("~/.qlib/qlib_data/cn_data_full").expanduser()
OUTPUT_DIR = Path("~/.qlib/models/rolling_star_v2").expanduser()


@dataclass(frozen=True)
class RollingFold:
    fold_id: int
    name: str
    train_end: str
    valid_start: str
    valid_end: str
    test_start: str
    test_end: str


# 1d folds: >= 7 calendar days & >= 3 trading days gap
FOLDS_1D: tuple[RollingFold, ...] = (
    RollingFold(1, "2023H1", "2021-12-20", "2022-01-01", "2022-12-20", "2023-01-01", "2023-06-30"),
    RollingFold(2, "2023H2", "2022-06-20", "2022-07-01", "2023-06-20", "2023-07-01", "2023-12-31"),
    RollingFold(3, "2024H1", "2022-12-20", "2023-01-01", "2023-12-20", "2024-01-01", "2024-06-30"),
    RollingFold(4, "2024H2", "2023-06-20", "2023-07-01", "2024-06-20", "2024-07-01", "2024-12-31"),
    RollingFold(5, "2025H1", "2023-12-20", "2024-01-01", "2024-12-20", "2025-01-01", "2025-06-30"),
    RollingFold(6, "2025H2", "2024-06-20", "2024-07-01", "2025-06-20", "2025-07-01", "2025-12-31"),
    RollingFold(7, "2026H1", "2024-12-20", "2025-01-01", "2025-12-20", "2026-01-01", "2026-06-30"),
    RollingFold(8, "2026H2", "2025-06-20", "2025-07-01", "2026-06-20", "2026-07-01", "2026-11-26"),
)

# 5d folds: >= 12 calendar days & >= 7 trading days gap (label uses T+1..T+6)
FOLDS_5D: tuple[RollingFold, ...] = (
    RollingFold(1, "2023H1", "2021-12-10", "2022-01-01", "2022-12-10", "2023-01-01", "2023-06-30"),
    RollingFold(2, "2023H2", "2022-06-10", "2022-07-01", "2023-06-10", "2023-07-01", "2023-12-31"),
    RollingFold(3, "2024H1", "2022-12-10", "2023-01-01", "2023-12-10", "2024-01-01", "2024-06-30"),
    RollingFold(4, "2024H2", "2023-06-10", "2023-07-01", "2024-06-10", "2024-07-01", "2024-12-31"),
    RollingFold(5, "2025H1", "2023-12-10", "2024-01-01", "2024-12-10", "2025-01-01", "2025-06-30"),
    RollingFold(6, "2025H2", "2024-06-10", "2024-07-01", "2025-06-10", "2025-07-01", "2025-12-31"),
    RollingFold(7, "2026H1", "2024-12-10", "2025-01-01", "2025-12-10", "2026-01-01", "2026-06-30"),
    RollingFold(8, "2026H2", "2025-06-10", "2025-07-01", "2026-06-10", "2026-07-01", "2026-11-26"),
)

# Extra causal microstructure & volatility-adjusted features tailored for 20cm growth stocks
CUSTOM_FEATURES: list[tuple[str, str]] = [
    # Overnight gap vs intraday return decomposition (classic A-share strong alpha)
    ("($open / (Ref($close, 1) + 1e-12) - 1)", "GAP_1D"),
    ("Mean($open / (Ref($close, 1) + 1e-12) - 1, 5)", "GAP_5D"),
    ("Mean($open / (Ref($close, 1) + 1e-12) - 1, 20)", "GAP_20D"),
    ("($close / ($open + 1e-12) - 1)", "INTRA_1D"),
    ("Mean($close / ($open + 1e-12) - 1, 5)", "INTRA_5D"),
    ("Mean($close / ($open + 1e-12) - 1, 20)", "INTRA_20D"),
    # Overnight minus intraday spread (smart-money vs retail momentum)
    ("Mean(($open / (Ref($close, 1) + 1e-12) - 1) - ($close / ($open + 1e-12) - 1), 10)", "GAP_MINUS_INTRA_10D"),
    # Volatility-adjusted momentum (Sharpe-like price momentum for 20cm stocks)
    ("($close / (Ref($close, 5) + 1e-12) - 1) / (Std($close / (Ref($close, 1) + 1e-12) - 1, 5) + 1e-4)", "SHARPE_MOM_5D"),
    ("($close / (Ref($close, 20) + 1e-12) - 1) / (Std($close / (Ref($close, 1) + 1e-12) - 1, 20) + 1e-4)", "SHARPE_MOM_20D"),
    ("($close / (Ref($close, 60) + 1e-12) - 1) / (Std($close / (Ref($close, 1) + 1e-12) - 1, 60) + 1e-4)", "SHARPE_MOM_60D"),
    # Volatility contraction / expansion ratio
    ("Std($close / (Ref($close, 1) + 1e-12) - 1, 5) / (Std($close / (Ref($close, 1) + 1e-12) - 1, 20) + 1e-4)", "VOL_RATIO_5_20"),
    ("Std($close / (Ref($close, 1) + 1e-12) - 1, 20) / (Std($close / (Ref($close, 1) + 1e-12) - 1, 60) + 1e-4)", "VOL_RATIO_20_60"),
    # Amount / liquidity momentum & surprise
    ("Log($amount + 1)", "LOG_AMT_1D"),
    ("Mean(Log($amount + 1), 20)", "LOG_AMT_20D"),
    ("$amount / (Mean($amount, 20) + 1e-12)", "AMT_SURGE_20D"),
    ("Mean($amount, 5) / (Mean($amount, 20) + 1e-12)", "AMT_TREND_5_20"),
    ("Mean($amount, 20) / (Mean($amount, 60) + 1e-12)", "AMT_TREND_20_60"),
    ("Std(Log($amount + 1), 20)", "AMT_STD_20D"),
    # Amihud-like illiquidity (abs return per unit dollar volume)
    ("Mean(Abs($close / (Ref($close, 1) + 1e-12) - 1) / ($amount + 1.0), 10)", "AMIHUD_10D"),
    ("Mean(Abs($close / (Ref($close, 1) + 1e-12) - 1) / ($amount + 1.0), 20)", "AMIHUD_20D"),
    # Close location value (buying pressure)
    ("Mean(($close - $low) / ($high - $low + 1e-12), 5)", "CLV_5D"),
    ("Mean(($close - $low) / ($high - $low + 1e-12), 20)", "CLV_20D"),
    # High-low amplitude
    ("Mean(($high - $low) / (Ref($close, 1) + 1e-12), 5)", "AMP_5D"),
    ("Mean(($high - $low) / (Ref($close, 1) + 1e-12), 20)", "AMP_20D"),
    # Volume-weighted price deviation (VWAP bias)
    ("($close / ($vwap + 1e-12) - 1)", "VWAP_BIAS_1D"),
    ("Mean($close / ($vwap + 1e-12) - 1, 5)", "VWAP_BIAS_5D"),
    ("Mean($close / ($vwap + 1e-12) - 1, 20)", "VWAP_BIAS_20D"),
    # Downside vs Upside volatility asymmetry (skew proxy)
    ("Max($close / (Ref($close, 1) + 1e-12) - 1, 20)", "MAX_RET_20D"),
    ("Min($close / (Ref($close, 1) + 1e-12) - 1, 20)", "MIN_RET_20D"),
    ("Max($close / (Ref($close, 1) + 1e-12) - 1, 20) + Min($close / (Ref($close, 1) + 1e-12) - 1, 20)", "RET_ASYM_20D"),
]

LGB_TUNED_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "metric": "l2",
    "boosting_type": "gbdt",
    "learning_rate": 0.03,
    "num_leaves": 63,
    "max_depth": 6,
    "min_child_samples": 60,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.65,
    "reg_alpha": 50.0,
    "reg_lambda": 200.0,
    "n_jobs": 8,
    "verbose": -1,
    "seed": 42,
}


def verify_purge_gaps(folds: tuple[RollingFold, ...], min_td: int, min_cal: int) -> None:
    cal = pd.DatetimeIndex(D.calendar(freq="day"))
    cal_map = {ts: i for i, ts in enumerate(cal)}
    for f in folds:
        tr_e, va_s, va_e, te_s = (
            pd.Timestamp(f.train_end),
            pd.Timestamp(f.valid_start),
            pd.Timestamp(f.valid_end),
            pd.Timestamp(f.test_start),
        )
        assert (va_s - tr_e).days >= min_cal, f"{f.name}: cal gap tv < {min_cal}"
        assert (te_s - va_e).days >= min_cal, f"{f.name}: cal gap vt < {min_cal}"
        tr_last = cal[cal <= tr_e][-1]
        va_first = cal[cal >= va_s][0]
        va_last = cal[cal <= va_e][-1]
        te_first = cal[cal >= te_s][0]
        gap_tv = cal_map[va_first] - cal_map[tr_last] - 1
        gap_vt = cal_map[te_first] - cal_map[va_last] - 1
        assert gap_tv >= min_td, f"{f.name}: td gap tv={gap_tv} < {min_td}"
        assert gap_vt >= min_td, f"{f.name}: td gap vt={gap_vt} < {min_td}"


def load_panel(
    universe: str,
    start_time: str,
    end_time: str,
    include_custom: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    fields, names = Alpha158DL.get_feature_config()
    fields = list(fields)
    names = list(names)
    if include_custom:
        for expr, nm in CUSTOM_FEATURES:
            fields.append(expr)
            names.append(nm)

    label_exprs = [
        "Ref($close, -2) / Ref($close, -1) - 1",
        "Ref($close, -6) / Ref($close, -1) - 1",
    ]
    label_names = ["LABEL_1D", "LABEL_5D"]

    t0 = time.time()
    print(f"[Load] Fetching {universe} ({len(fields)} features + 2 labels, {start_time}~{end_time})...", flush=True)
    df = D.features(
        D.instruments(universe),
        fields + label_exprs,
        start_time=start_time,
        end_time=end_time,
    )
    df.columns = names + label_names
    # Swap index to (datetime, instrument) and sort
    df = df.swaplevel().sort_index()
    df.index.names = ["datetime", "instrument"]
    # Convert to float32 to save RAM & speed up LightGBM
    for c in df.columns:
        df[c] = df[c].astype(np.float32)

    # Cross-sectional rank-normalized labels (strictly per date, zero time leakage)
    for raw_col, rank_col in [("LABEL_1D", "Y_1D_RANK"), ("LABEL_5D", "Y_5D_RANK")]:
        # Rank within each day to [-1, 1] centered normal-like uniform rank
        r = df[raw_col].groupby(level=0).rank(pct=True)
        df[rank_col] = ((r - 0.5) * 3.4641016).astype(np.float32)  # unit std ~1.0

    # If include_custom, add cross-sectional relative features (strictly per date, causal!)
    if include_custom:
        extra_cs_cols = []
        for col in ["ROC5", "ROC20", "AMT_SURGE_20D", "LOG_AMT_20D", "SHARPE_MOM_20D", "GAP_5D", "INTRA_5D"]:
            if col in df.columns:
                cs_nm = f"CS_RANK_{col}"
                df[cs_nm] = df[col].groupby(level=0).rank(pct=True).astype(np.float32)
                extra_cs_cols.append(cs_nm)
        names = names + extra_cs_cols

    print(f"[Load] Done {universe} in {time.time() - t0:.1f}s | shape={df.shape}", flush=True)
    return df, names


def run_rolling_lgb(
    exp_name: str,
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    raw_label_col: str,
    folds: tuple[RollingFold, ...],
    train_start: str,
    valid_star_only: bool = True,
    params: dict[str, Any] | None = None,
) -> Path:
    lgb_params = dict(LGB_TUNED_PARAMS if params is None else params)
    dates = df.index.get_level_values(0)
    insts = df.index.get_level_values(1)
    is_star = insts.str.upper().str.startswith("SH688")

    fold_preds: list[pd.Series] = []
    fold_audits: list[dict[str, Any]] = []
    t_total = time.time()

    for idx, f in enumerate(folds, start=1):
        t0 = time.time()
        tr_mask = (dates >= pd.Timestamp(train_start)) & (dates <= pd.Timestamp(f.train_end)) & df[target_col].notna()
        va_mask = (dates >= pd.Timestamp(f.valid_start)) & (dates <= pd.Timestamp(f.valid_end)) & df[target_col].notna()
        te_mask = (dates >= pd.Timestamp(f.test_start)) & (dates <= pd.Timestamp(f.test_end)) & is_star
        if valid_star_only:
            va_mask = va_mask & is_star

        X_tr = df.loc[tr_mask, feature_cols]
        y_tr = df.loc[tr_mask, target_col]
        X_va = df.loc[va_mask, feature_cols]
        y_va = df.loc[va_mask, target_col]
        X_te = df.loc[te_mask, feature_cols]

        dtrain = lgb.Dataset(X_tr, label=y_tr, free_raw_data=True)
        dvalid = lgb.Dataset(X_va, label=y_va, reference=dtrain, free_raw_data=True)

        booster = lgb.train(
            lgb_params,
            dtrain,
            num_boost_round=1000,
            valid_sets=[dtrain, dvalid],
            valid_names=["train", "valid"],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        pred_vals = booster.predict(X_te, num_iteration=booster.best_iteration)
        pred_s = pd.Series(pred_vals, index=X_te.index, name="score", dtype=np.float32)
        fold_preds.append(pred_s)

        # Quick fold Rank IC on STAR test
        y_te_raw = df.loc[te_mask, raw_label_col]
        tmp = pd.concat([pred_s.rename("s"), y_te_raw.rename("y")], axis=1).dropna()
        ic = float(tmp.groupby(level=0).apply(lambda g: g["s"].corr(g["y"], method="spearman")).mean())

        elapsed = time.time() - t0
        print(
            f"  [{exp_name}][Fold {idx}/8 {f.name}] tr={len(X_tr):,} va={len(X_va):,} te={len(X_te):,} "
            f"| best_iter={booster.best_iteration:3d} | test_IC={ic:+.4f} | {elapsed:.1f}s",
            flush=True,
        )
        fold_audits.append(
            {
                "fold_id": f.fold_id,
                "name": f.name,
                "train_rows": int(len(X_tr)),
                "valid_rows": int(len(X_va)),
                "test_rows": int(len(X_te)),
                "best_iteration": int(booster.best_iteration),
                "test_rank_ic": ic,
                "elapsed_sec": round(elapsed, 2),
            }
        )
        del dtrain, dvalid, booster, X_tr, X_va, X_te
        gc.collect()

    stitched = pd.concat(fold_preds).sort_index().to_frame("score")
    stitched.index.names = ["datetime", "instrument"]
    assert not stitched.index.duplicated().any(), f"Duplicate index in {exp_name}"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pkl = OUTPUT_DIR / f"pred_{exp_name}.pkl"
    stitched.to_pickle(out_pkl)
    avg_ic = float(np.mean([r["test_rank_ic"] for r in fold_audits]))
    (OUTPUT_DIR / f"audit_{exp_name}.json").write_text(
        json.dumps(
            {
                "exp_name": exp_name,
                "feature_count": len(feature_cols),
                "target_col": target_col,
                "train_start": train_start,
                "valid_star_only": valid_star_only,
                "params": lgb_params,
                "mean_fold_rank_ic": avg_ic,
                "total_rows": int(len(stitched)),
                "total_elapsed_sec": round(time.time() - t_total, 2),
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "folds": fold_audits,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[{exp_name}] DONE in {time.time() - t_total:.1f}s | mean_fold_IC={avg_ic:+.4f} -> {out_pkl}\n", flush=True)
    return out_pkl


def main() -> None:
    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN)
    verify_purge_gaps(FOLDS_1D, min_td=3, min_cal=7)
    verify_purge_gaps(FOLDS_5D, min_td=7, min_cal=12)
    print("Purge gap assertions PASSED for both 1d and 5d folds.\n", flush=True)

    # ---- Group A: STAR-native (Alpha158 + Custom) ----
    star_df, star_plus_cols = load_panel("star_market", "2019-07-29", "2026-11-30", include_custom=True)
    alpha158_cols = star_plus_cols[:158]

    run_rolling_lgb("lgb_star_tuned_1d", star_df, alpha158_cols, "Y_1D_RANK", "LABEL_1D", FOLDS_1D, "2019-07-29")
    run_rolling_lgb("lgb_star_tuned_5d", star_df, alpha158_cols, "Y_5D_RANK", "LABEL_5D", FOLDS_5D, "2019-07-29")
    run_rolling_lgb("lgb_star_plus_5d", star_df, star_plus_cols, "Y_5D_RANK", "LABEL_5D", FOLDS_5D, "2019-07-29")
    del star_df
    gc.collect()

    # ---- Group B: Dual-20cm (ChiNext + STAR, 2018+) ----
    dual_df, dual_plus_cols = load_panel("dual20", "2018-01-01", "2026-11-30", include_custom=True)
    dual_a158_cols = dual_plus_cols[:158]

    run_rolling_lgb("lgb_dual20_1d", dual_df, dual_a158_cols, "Y_1D_RANK", "LABEL_1D", FOLDS_1D, "2018-01-01")
    run_rolling_lgb("lgb_dual20_5d", dual_df, dual_a158_cols, "Y_5D_RANK", "LABEL_5D", FOLDS_5D, "2018-01-01")
    run_rolling_lgb("lgb_dual20_plus_5d", dual_df, dual_plus_cols, "Y_5D_RANK", "LABEL_5D", FOLDS_5D, "2018-01-01")
    del dual_df
    gc.collect()

    # ---- Group C: All A-shares (2018+) -> STAR valid/test ----
    all_df, all_a158_cols = load_panel("cn_stocks_no_ipo5", "2018-01-01", "2026-11-30", include_custom=False)
    run_rolling_lgb("lgb_allcn_5d", all_df, all_a158_cols, "Y_5D_RANK", "LABEL_5D", FOLDS_5D, "2018-01-01")
    del all_df
    gc.collect()

    print("ALL 7 LIGHTGBM MODEL EXPERIMENTS COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
