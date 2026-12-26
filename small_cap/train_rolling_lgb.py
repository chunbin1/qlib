"""Step 3B: Leakage-Free 14-Fold Rolling LightGBM on All-A Small/Micro-Cap Alpha + Evaluation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
import pandas as pd

from small_cap.engine import PanelStore, load_panels, run_backtest
from small_cap.research_v1_baseline import build_buffer_weights
from small_cap.research_v2_factors import compute_pool_ic, cs_rank_pct

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path("~/.qlib/models/rolling_small_cap").expanduser()
OUT_DIR = REPO_ROOT / "outputs" / "small_cap"


def build_rolling_fold_bounds(cal: pd.DatetimeIndex, start_year: int = 2020) -> list[tuple[str, str]]:
    """Dynamically build semi-annual rolling test folds from `start_year-01-01` through `cal[-1]`."""
    if len(cal) == 0:
        return []
    last_ts = pd.Timestamp(cal[-1])
    last_str = last_ts.strftime("%Y-%m-%d")
    bounds: list[tuple[str, str]] = []
    for yr in range(start_year, last_ts.year + 1):
        for s_mmdd, e_mmdd in (("01-01", "06-30"), ("07-01", "12-31")):
            s_str = f"{yr}-{s_mmdd}"
            e_str = f"{yr}-{e_mmdd}"
            if s_str > last_str:
                break
            clamped_end = min(e_str, last_str)
            # Only include fold if calendar actually has dates inside [s_str, clamped_end]
            has_dates = ((cal >= pd.Timestamp(s_str)) & (cal <= pd.Timestamp(clamped_end))).any()
            if has_dates:
                bounds.append((s_str, clamped_end))
    return bounds


def build_feature_dict(panels: PanelStore) -> dict[str, pd.DataFrame]:
    """Compute ~42 strictly causal vectorized features from panels."""
    c = panels.adj_close
    o = panels.raw_open
    h = panels.raw_high
    l = panels.raw_low
    rc = panels.raw_close
    v = panels.vol_shares.replace(0, np.nan)
    amt = panels.amount_yuan.replace(0, np.nan)
    turn = panels.turn_pct
    mv = panels.circ_mv
    ret1 = panels.adj_ret

    feats: dict[str, pd.DataFrame] = {}
    # Multi-horizon returns & volatility
    for w in [1, 3, 5, 10, 20, 40, 60]:
        feats[f"roc_{w}"] = c / c.shift(w) - 1.0
    for w in [5, 10, 20, 60]:
        feats[f"vol_{w}"] = ret1.rolling(w, min_periods=max(3, w // 2)).std()
        ma = c.rolling(w, min_periods=max(3, w // 2)).mean()
        feats[f"ma_bias_{w}"] = c / ma - 1.0
        feats[f"max_dd_{w}"] = c / c.rolling(w, min_periods=max(3, w // 2)).max() - 1.0
        feats[f"pos_in_hl_{w}"] = (c - c.rolling(w, min_periods=max(3, w // 2)).min()) / (
            (c.rolling(w, min_periods=max(3, w // 2)).max() - c.rolling(w, min_periods=max(3, w // 2)).min()).replace(0, np.nan)
        )

    # Intraday candlestick & gap structure (using raw prices for exact ratios)
    feats["intraday_ret"] = rc / o.replace(0, np.nan) - 1.0
    feats["hl_range"] = (h - l) / rc.replace(0, np.nan)
    feats["upper_shadow"] = (h - np.maximum(o, rc)) / (h - l + 1e-6)
    feats["lower_shadow"] = (np.minimum(o, rc) - l) / (h - l + 1e-6)

    # Liquidity, turnover & Amihud illiquidity
    feats["log_mv"] = np.log(mv.clip(lower=1e7))
    feats["log_amt_20"] = np.log(amt.rolling(20, min_periods=5).mean().clip(lower=1e4))
    feats["turn_5"] = turn.rolling(5, min_periods=2).mean()
    feats["turn_20"] = turn.rolling(20, min_periods=5).mean()
    feats["turn_ratio_5_20"] = feats["turn_5"] / (feats["turn_20"] + 0.05)
    feats["amt_ratio_5_20"] = amt.rolling(5, min_periods=2).mean() / (amt.rolling(20, min_periods=5).mean() + 1e5)
    illiq = ret1.abs() / (amt / 1e8).clip(lower=0.05)
    feats["illiq_5"] = illiq.rolling(5, min_periods=2).mean()
    feats["illiq_20"] = illiq.rolling(20, min_periods=5).mean()

    # Volume-price correlation & up/down asymmetry
    feats["vol_ret_corr_20"] = ret1.rolling(20, min_periods=10).corr(np.log(v.clip(lower=1.0)))
    feats["skew_20"] = ret1.rolling(20, min_periods=10).skew()
    feats["pos_days_20"] = (ret1 > 0).astype("float32").rolling(20, min_periods=10).mean()

    # PIT fundamentals
    feats["pit_roe"] = panels.pit_roe.clip(-100, 100)
    feats["log_ps"] = np.log((mv / panels.pit_ann_rev.clip(lower=1e6)).clip(lower=0.05, upper=500.0))
    feats["log_pb"] = np.log((rc / panels.pit_bps.clip(lower=0.05)).clip(lower=0.05, upper=100.0))
    return feats


def run_rolling_lgb(
    panels: PanelStore,
    feats: dict[str, pd.DataFrame],
    horizon: int = 5,
    universe_mode: str = "small2000",
) -> pd.DataFrame:
    """Train semi-annual rolling LightGBM folds dynamically covering 2020-01-02 ~ cal[-1]."""
    cal = panels.cal
    codes = panels.codes
    feat_names = sorted(feats.keys())

    # Training universe filter: tradable, non-ST, listed>=60
    base_elig = (
        (panels.amount_yuan > 0)
        & (~panels.is_st)
        & (panels.listed_days >= 60)
        & panels.circ_mv.notna()
        & panels.adj_close.notna()
    )
    if universe_mode == "small2000":
        mv_rk = panels.circ_mv.where(base_elig).rank(axis=1, ascending=True, method="first")
        train_elig = base_elig & (mv_rk <= 2000)
    else:
        train_elig = base_elig

    # Forward return label (T+1 close -> T+1+horizon close), CSRankNorm per date
    fwd_ret = panels.adj_close.shift(-(horizon + 1)) / panels.adj_close.shift(-1) - 1.0
    y_norm = fwd_ret.where(train_elig).rank(axis=1, pct=True) - 0.5

    # Cross-sectional rank-normalize all features across train_elig (or base_elig) for robustness
    print(f"[lgb_{horizon}d] Stacking features for {universe_mode} ...")
    # Build long DataFrame only for eligible rows to keep memory compact and training super fast
    # First stack base_elig mask
    elig_stack = train_elig.stack()
    elig_idx = elig_stack[elig_stack].index

    # Pre-compute cross-sectional percentile rank on base_elig for each feature
    X_cols = {}
    for fn in feat_names:
        ranked = feats[fn].where(base_elig).rank(axis=1, pct=True).astype("float32")
        X_cols[fn] = ranked.stack().reindex(elig_idx).values
    X_df = pd.DataFrame(X_cols, index=elig_idx)
    y_ser = y_norm.stack().reindex(elig_idx).astype("float32")

    dates_col = elig_idx.get_level_values(0)

    # Dynamic semi-annual test folds: 2020-01-01 ~ cal[-1]
    fold_bounds = build_rolling_fold_bounds(cal, start_year=2020)
    n_folds = len(fold_bounds)

    purge_days = horizon + 2
    preds_all = pd.Series(np.nan, index=elig_idx, dtype="float32")

    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.03,
        "max_depth": 6,
        "num_leaves": 63,
        "min_child_samples": 100,
        "colsample_bytree": 0.65,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_alpha": 50.0,
        "reg_lambda": 200.0,
        "n_jobs": 4,
        "verbose": -1,
        "seed": 42,
    }

    for f_i, (t_start, t_end) in enumerate(fold_bounds):
        ts = pd.Timestamp(t_start)
        te = pd.Timestamp(t_end)
        # Valid = preceding ~3 months (with purge gap before test)
        cal_pos = cal.searchsorted(ts)
        val_end_pos = max(0, cal_pos - purge_days - 1)
        val_start_pos = max(0, val_end_pos - 60)
        tr_end_pos = max(0, val_start_pos - purge_days - 1)
        tr_start_pos = max(0, tr_end_pos - 750)  # ~3 years sliding window (or from 2019-01)

        if tr_end_pos < 40:
            # First fold (2020-H1): 2019-01 ~ 2019-10 train, 2019-10 ~ 2019-12 valid
            tr_start_pos = 0
            tr_end_pos = max(60, val_start_pos - purge_days - 1)

        tr_mask = (dates_col >= cal[tr_start_pos]) & (dates_col <= cal[tr_end_pos]) & y_ser.notna().values
        va_mask = (dates_col >= cal[val_start_pos]) & (dates_col <= cal[val_end_pos]) & y_ser.notna().values
        te_mask = (dates_col >= ts) & (dates_col <= te)

        dtrain = lgb.Dataset(X_df.loc[tr_mask], label=y_ser.loc[tr_mask])
        dval = lgb.Dataset(X_df.loc[va_mask], label=y_ser.loc[va_mask], reference=dtrain)

        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=600,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        fold_pred = booster.predict(X_df.loc[te_mask], num_iteration=booster.best_iteration)
        preds_all.loc[te_mask] = fold_pred.astype("float32")
        print(
            f"  [fold {f_i+1:02d}/{n_folds}] {t_start}~{t_end}: tr={int(tr_mask.sum()):,}, va={int(va_mask.sum()):,}, "
            f"te={int(te_mask.sum()):,}, best_iter={booster.best_iteration}"
        )

    pred_mat = preds_all.unstack(level=-1).reindex(index=cal, columns=codes).astype("float32")
    return pred_mat


def main() -> None:
    t0 = time.time()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panels = load_panels()
    feats = build_feature_dict(panels)

    p5_path = MODEL_DIR / "pred_lgb_5d.parquet"
    p10_path = MODEL_DIR / "pred_lgb_10d.parquet"
    if not p5_path.exists():
        pred_5d = run_rolling_lgb(panels, feats, horizon=5, universe_mode="small2000")
        pred_5d.to_parquet(p5_path)
    else:
        pred_5d = pd.read_parquet(p5_path)

    if not p10_path.exists():
        pred_10d = run_rolling_lgb(panels, feats, horizon=10, universe_mode="small2000")
        pred_10d.to_parquet(p10_path)
    else:
        pred_10d = pd.read_parquet(p10_path)

    # Evaluate inside F3 Safe Bottom-400 Pool
    tradable = (panels.amount_yuan > 0) & panels.circ_mv.notna() & panels.adj_close.notna()
    amt_med20 = panels.amount_yuan.rolling(20, min_periods=5).median()
    safe_elig = (
        tradable
        & (~panels.is_st)
        & (panels.listed_days >= 60)
        & (panels.raw_close >= 2.0)
        & (amt_med20 >= 2e7)
        & (~panels.pit_fin_risk)
    )
    mv_rank = panels.circ_mv.where(safe_elig).rank(axis=1, ascending=True, method="first")
    pool_400 = safe_elig & (mv_rank <= 400)
    pool_500 = safe_elig & (mv_rank <= 500)

    fwd_5d = panels.adj_close.shift(-6) / panels.adj_close.shift(-1) - 1.0
    fwd_10d = panels.adj_close.shift(-11) / panels.adj_close.shift(-1) - 1.0
    ic_5 = compute_pool_ic(pred_5d, fwd_5d, pool_400)
    ic_10 = compute_pool_ic(pred_10d, fwd_10d, pool_400)
    print(f"\n=== Rolling LightGBM OOS IC inside Safe Bottom-400 ===")
    print(f"  LGB_5d  -> 5d IC={ic_5['ic_mean']:+.4f} (IR={ic_5['icir']:+.3f}, Pos={ic_5['ic_pos_rate']:.2f})")
    print(f"  LGB_10d -> 10d IC={ic_10['ic_mean']:+.4f} (IR={ic_10['icir']:+.3f}, Pos={ic_10['ic_pos_rate']:.2f})")

    # Build 3 ways of using ML in micro-cap pool (30bps RT slippage)
    pred_blend = 0.5 * cs_rank_pct(pred_5d, pool_400).fillna(0.5) + 0.5 * cs_rank_pct(pred_10d, pool_400).fillna(0.5)
    size_rk = cs_rank_pct(-panels.circ_mv, pool_400).fillna(0.5)
    turn_rk = cs_rank_pct(-panels.turn_pct.rolling(20, min_periods=5).mean(), pool_400).fillna(0.5)
    vol_rk = cs_rank_pct(-panels.adj_ret.rolling(20, min_periods=10).std(), pool_400).fillna(0.5)
    ps_rk = cs_rank_pct(-(panels.circ_mv / panels.pit_ann_rev.where(panels.pit_ann_rev > 1e6)).clip(0, 200), pool_400).fillna(0.5)
    mf_score = 0.35 * size_rk + 0.25 * turn_rk + 0.20 * vol_rk + 0.20 * ps_rk

    # Mine-sweeper masks
    ml_rk_400 = cs_rank_pct(pred_blend, pool_400)
    sweep_25 = pool_400 & (ml_rk_400 > 0.25)
    sweep_35 = pool_400 & (ml_rk_400 > 0.35)
    sweep_50 = pool_400 & (ml_rk_400 > 0.50)

    # Pool 500 mine-sweep
    pred_blend_500 = 0.5 * cs_rank_pct(pred_5d, pool_500).fillna(0.5) + 0.5 * cs_rank_pct(pred_10d, pool_500).fillna(0.5)
    sweep_500_35 = pool_500 & (pred_blend_500 > 0.35)

    configs = [
        ("ML_Pure_LGB5d_Pool400_K30_R5", pred_5d, pool_400, 30, 100, 5),
        ("ML_Pure_LGB10d_Pool400_K30_R10", pred_10d, pool_400, 30, 100, 10),
        ("ML_Pure_Blend_Pool400_K30_R5", pred_blend, pool_400, 30, 100, 5),
        ("ML_Sweep25_Size_Pool400_K30_R5", -panels.circ_mv, sweep_25, 30, 100, 5),
        ("ML_Sweep35_Size_Pool400_K30_R5", -panels.circ_mv, sweep_35, 30, 100, 5),
        ("ML_Sweep50_Size_Pool400_K30_R5", -panels.circ_mv, sweep_50, 30, 100, 5),
        ("ML_Sweep35_MF_Pool400_K30_R5", mf_score, sweep_35, 30, 100, 5),
        ("ML_Sweep35_MF_Pool400_K30_R10", mf_score, sweep_35, 30, 100, 10),
        ("ML_RankFusion_50MF_50ML_K30_R5", 0.5 * mf_score + 0.5 * pred_blend, pool_400, 30, 100, 5),
        ("ML_RankFusion_50MF_50ML_K30_R10", 0.5 * mf_score + 0.5 * pred_blend, pool_400, 30, 100, 10),
        ("ML_RankFusion_50MF_50ML_K50_R10", 0.5 * mf_score + 0.5 * pred_blend, pool_400, 50, 150, 10),
        ("ML_Sweep35_Size_Pool500_K30_R5", -panels.circ_mv, sweep_500_35, 30, 100, 5),
    ]

    print("\n=== Rolling LightGBM Micro-Cap Backtests (30bps RT Slippage) ===")
    res = {"ic_5d": ic_5, "ic_10d": ic_10, "experiments": {}}
    for name, sc, elig, top_k, buf, freq in configs:
        w = build_buffer_weights(sc, elig, top_k=top_k, hold_buffer=buf, rebal_freq=freq)
        bt = run_backtest(panels, w, slip_rt_bps=30.0)
        res["experiments"][name] = {
            "full": bt["metrics_full"],
            "2023_2026": bt["metrics_2023_2026"],
        }
        mf = bt["metrics_full"]
        m4 = bt["metrics_2023_2026"]
        print(
            f"  {name:<34s} | 7y: Tot={mf['total_ret_pct']:+7.2f}% CAGR={mf['cagr_252_pct']:+6.2f}% "
            f"Sh={mf['sharpe']:5.2f} MDD={mf['mdd_pct']:6.2f}% Turn={mf.get('ann_turnover',0):4.1f}x | "
            f"4y: CAGR={m4['cagr_252_pct']:+6.2f}% MDD={m4['mdd_pct']:6.2f}%"
        )

    out_path = OUT_DIR / "v2_lgb_results.json"
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\nSaved V2 LGB results to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
