"""Targeted breakthrough models addressing STAR Market structural diagnostics:
1. lgb_star_lambdarank_5d  : LambdaRank (NDCG@20) on STAR custom features -> forces pure long-tail precision
2. lgb_liq50_lambdarank_5d : LambdaRank (NDCG@20) trained specifically on Top-50% liquid STAR+Dual20 stocks
3. lgb_dual20_plus_20d     : 20-day forward trend label (purge gap >= 22 trading days!) -> captures institutional trends
"""
from __future__ import annotations

import gc
import json
import os
import sys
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_star_lgb_experiments as base_exp

QLIB_DATA_DIR = base_exp.QLIB_DATA_DIR
OUTPUT_DIR = base_exp.OUTPUT_DIR


@dataclass(frozen=True)
class RollingFold:
    fold_id: int
    name: str
    train_end: str
    valid_start: str
    valid_end: str
    test_start: str
    test_end: str


# 20d label uses T+1..T+21 => strict >= 22 trading days (~35 calendar days) purge gap!
FOLDS_20D: tuple[RollingFold, ...] = (
    RollingFold(1, "2023H1", "2021-11-20", "2022-01-01", "2022-11-20", "2023-01-01", "2023-06-30"),
    RollingFold(2, "2023H2", "2022-05-20", "2022-07-01", "2023-05-20", "2023-07-01", "2023-12-31"),
    RollingFold(3, "2024H1", "2022-11-20", "2023-01-01", "2023-11-20", "2024-01-01", "2024-06-30"),
    RollingFold(4, "2024H2", "2023-05-20", "2023-07-01", "2024-05-20", "2024-07-01", "2024-12-31"),
    RollingFold(5, "2025H1", "2023-11-20", "2024-01-01", "2024-11-20", "2025-01-01", "2025-06-30"),
    RollingFold(6, "2025H2", "2024-05-20", "2024-07-01", "2025-05-20", "2025-07-01", "2025-12-31"),
    RollingFold(7, "2026H1", "2024-11-20", "2025-01-01", "2025-11-20", "2026-01-01", "2026-06-30"),
    RollingFold(8, "2026H2", "2025-05-20", "2025-07-01", "2026-05-20", "2026-07-01", "2026-11-26"),
)


def make_relevance_grades(raw_y: pd.Series) -> pd.Series:
    """Convert daily cross-sectional returns into 0..4 integer relevance grades emphasizing top winners."""
    pct = raw_y.groupby(level=0).rank(pct=True)
    # 0: bottom 50%, 1: 50-75%, 2: 75-90%, 3: 90-96%, 4: top 4% (strong top-heavy emphasis!)
    bins = np.zeros(len(pct), dtype=np.int32)
    vals = pct.to_numpy()
    bins[vals >= 0.50] = 1
    bins[vals >= 0.75] = 2
    bins[vals >= 0.90] = 3
    bins[vals >= 0.96] = 4
    return pd.Series(bins, index=raw_y.index, dtype=np.int32)


def run_lambdarank_rolling(
    exp_name: str,
    df: pd.DataFrame,
    feature_cols: list[str],
    raw_label_col: str,
    folds: tuple[Any, ...],
    train_start: str,
    liq_top50_only_train_val: bool = False,
) -> Path:
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [10, 20, 30],
        "lambdarank_truncation_level": 30,
        "learning_rate": 0.03,
        "num_leaves": 47,
        "max_depth": 6,
        "min_child_samples": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.65,
        "reg_alpha": 30.0,
        "reg_lambda": 150.0,
        "n_jobs": 8,
        "verbose": -1,
        "seed": 42,
    }
    dates = df.index.get_level_values(0)
    insts = df.index.get_level_values(1)
    is_star = insts.str.upper().str.startswith("SH688")

    # Compute causal 20d avg amount percentile within STAR (or universe) for liq filtering
    liq_mask = pd.Series(True, index=df.index)
    if liq_top50_only_train_val:
        amt_pct = df["LOG_AMT_20D"].groupby(level=0).rank(pct=True)
        liq_mask = amt_pct >= 0.50

    fold_preds: list[pd.Series] = []
    t_total = time.time()

    for idx, f in enumerate(folds, start=1):
        t0 = time.time()
        tr_mask = (dates >= pd.Timestamp(train_start)) & (dates <= pd.Timestamp(f.train_end)) & df[raw_label_col].notna() & liq_mask
        va_mask = (dates >= pd.Timestamp(f.valid_start)) & (dates <= pd.Timestamp(f.valid_end)) & df[raw_label_col].notna() & is_star & liq_mask
        te_mask = (dates >= pd.Timestamp(f.test_start)) & (dates <= pd.Timestamp(f.test_end)) & is_star

        X_tr = df.loc[tr_mask, feature_cols]
        y_tr = make_relevance_grades(df.loc[tr_mask, raw_label_col])
        g_tr = X_tr.groupby(level=0, sort=False).size().to_numpy()

        X_va = df.loc[va_mask, feature_cols]
        y_va = make_relevance_grades(df.loc[va_mask, raw_label_col])
        g_va = X_va.groupby(level=0, sort=False).size().to_numpy()

        X_te = df.loc[te_mask, feature_cols]

        dtr = lgb.Dataset(X_tr, label=y_tr, group=g_tr, free_raw_data=True)
        dva = lgb.Dataset(X_va, label=y_va, group=g_va, reference=dtr, free_raw_data=True)

        bst = lgb.train(
            params,
            dtr,
            num_boost_round=600,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        preds = pd.Series(bst.predict(X_te, num_iteration=bst.best_iteration), index=X_te.index, name="score", dtype=np.float32)
        fold_preds.append(preds)

        y_te = df.loc[te_mask, raw_label_col]
        tmp = pd.concat([preds.rename("s"), y_te.rename("y")], axis=1).dropna()
        ic = float(tmp.groupby(level=0).apply(lambda g: g["s"].corr(g["y"], method="spearman")).mean())
        print(
            f"  [{exp_name}][Fold {idx}/8 {f.name}] tr={len(X_tr):,} va={len(X_va):,} | iter={bst.best_iteration:3d} | test_IC={ic:+.4f} | {time.time()-t0:.1f}s",
            flush=True,
        )
        del dtr, dva, bst, X_tr, X_va, X_te
        gc.collect()

    stitched = pd.concat(fold_preds).sort_index().to_frame("score")
    stitched.index.names = ["datetime", "instrument"]
    out_pkl = OUTPUT_DIR / f"pred_{exp_name}.pkl"
    stitched.to_pickle(out_pkl)
    print(f"[{exp_name}] DONE in {time.time() - t_total:.1f}s -> {out_pkl}\n", flush=True)
    return out_pkl


def main() -> None:
    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN)
    base_exp.verify_purge_gaps(FOLDS_20D, min_td=21, min_cal=30)
    print("Purge gap assertion PASSED for 20d folds (>=21 trading days)!\n", flush=True)

    # 1. STAR-native LambdaRank 5d (pure long-tail optimization!)
    star_df, star_plus_cols = base_exp.load_panel("star_market", "2019-07-29", "2026-11-30", include_custom=True)
    run_lambdarank_rolling("lgb_star_lambdarank_5d", star_df, star_plus_cols, "LABEL_5D", base_exp.FOLDS_5D, "2019-07-29", liq_top50_only_train_val=False)
    del star_df
    gc.collect()

    # 2. Dual20 panel with 20d label added + Liq50 LambdaRank 5d + 20d Trend model
    dual_df, dual_plus_cols = base_exp.load_panel("dual20", "2018-01-01", "2026-11-30", include_custom=True)
    # Add 20d forward label strictly from D.features
    l20 = D.features(
        D.instruments("dual20"),
        ["Ref($close, -21) / Ref($close, -1) - 1"],
        start_time="2018-01-01",
        end_time="2026-11-30",
    ).swaplevel().sort_index().squeeze()
    l20.index.names = ["datetime", "instrument"]
    dual_df["LABEL_20D"] = l20.reindex(dual_df.index).astype(np.float32)
    r20 = dual_df["LABEL_20D"].groupby(level=0).rank(pct=True)
    dual_df["Y_20D_RANK"] = ((r20 - 0.5) * 3.4641016).astype(np.float32)

    # 2a. High-liquidity Top-50% specialized LambdaRank 5d (no size proxies!)
    drop_size = {"LOG_AMT_1D", "LOG_AMT_20D", "CS_RANK_LOG_AMT_20D", "AMIHUD_10D", "AMIHUD_20D"}
    pure_cols = [c for c in dual_plus_cols if c not in drop_size]
    run_lambdarank_rolling("lgb_liq50_lambdarank_5d", dual_df, pure_cols, "LABEL_5D", base_exp.FOLDS_5D, "2018-01-01", liq_top50_only_train_val=True)

    # 2b. 20d institutional trend model (pure microstructure + trend, no size bias!)
    base_exp.run_rolling_lgb("lgb_dual20_pure_20d", dual_df, pure_cols, "Y_20D_RANK", "LABEL_20D", FOLDS_20D, "2018-01-01")
    # 2c. 20d institutional trend model with full custom features
    base_exp.run_rolling_lgb("lgb_dual20_plus_20d", dual_df, dual_plus_cols, "Y_20D_RANK", "LABEL_20D", FOLDS_20D, "2018-01-01")

    print("ALL 4 BREAKTHROUGH MODELS COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
