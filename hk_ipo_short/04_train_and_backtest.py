#!/usr/bin/env python3
"""
Step 4: Rolling Walk-Forward Training & Realistic HKEX Long-Short Backtest
directly reading features from the Qlib binary database (~/.qlib/qlib_data/hk_ipo_short).

Compares:
  1. Rule-Based Event Scorecard (transparent cb-quant baseline)
  2. Ridge Linear Model (cross-sectional baseline)
  3. Shallow LightGBM (primary alpha ranker)
  4. Shallow LightGBM + Squeeze-Guard Classifier (blocks high squeeze-risk shorts)
"""
import argparse
import datetime
import json
import os
import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import qlib
from qlib.data import D

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUT_DIR, exist_ok=True)
QLIB_URI = os.path.expanduser("~/.qlib/qlib_data/hk_ipo_short")

FEATURES = [
    "is_shortable", "is_consumer",
    "days_since_ipo", "days_to_unlock_6m", "in_unlock_window", "days_since_shortable",
    "days_to_cover", "sfc_si_chg_4w", "sfc_si_to_turn20",
    "rev_yoy", "ni_yoy", "gpm", "roe", "ep_ttm", "bp_ttm", "ni_yoy_accel", "rev_yoy_accel",
    "ret_vs_d1", "dd_from_ath", "ret_5d", "ret_20d", "ret_60d", "vol_20d",
    "ma20_ratio", "ma60_ratio", "ma_bear_align", "log_turnover_20d",
    "vol_ratio_5_20", "rel_ret_20d_hsi",
]

# Realistic HKEX friction parameters
ONE_WAY_TX_COST = 0.0025       # 0.25% per side (0.10% HK stamp duty + ~0.15% commission & slippage = 0.50% round-trip)
BORROW_FEE_ANNUAL = 0.08       # 8.0% annualized borrow fee on short leg
HOLDING_DAYS = 20              # 20 trading days (~1 month) rebalance
MIN_TURNOVER_HKD = 5_000_000.0 # >= 5M HKD 20-day average daily turnover


def load_from_qlib(as_of: str | None = None):
    end_dt = as_of or datetime.date.today().isoformat()
    qlib.init(provider_uri=QLIB_URI)
    instruments = D.instruments("hk_ipo_all")
    raw_fields = [f"${c}" for c in FEATURES + ["close", "high", "turnover_20d_hkd", "is_food18", "is_traded"]]
    df = D.features(instruments, raw_fields, start_time="2018-01-01", end_time=end_dt)
    col_names = FEATURES + ["close", "high", "turnover_20d_hkd", "is_food18", "is_traded"]
    df.columns = col_names
    df = df.reset_index().rename(columns={"instrument": "symbol", "datetime": "date"})
    df["date"] = pd.to_datetime(df["date"])

    # Merge calendar-aligned, survivorship-safe forward labels & metadata from PIT panel
    panel = pd.read_parquet(
        os.path.join(DATA_DIR, "hk_ipo_panel.parquet"),
        columns=[
            "symbol", "date", "code", "industry",
            "bench_fwd_20d", "fwd_ret_20d", "fwd_excess_20d",
            "early_exit_20d", "fwd_max_squeeze_20d", "squeeze_label_15pct",
        ],
    )
    panel["date"] = pd.to_datetime(panel["date"])
    df = df.merge(panel, on=["symbol", "date"], how="left")

    univ = pd.read_csv(os.path.join(DATA_DIR, "universe_ipos.csv"), dtype={"code": str})
    name_map = dict(zip("HK" + univ["code"], univ["name"]))
    df["name"] = df["symbol"].map(name_map).fillna(df["symbol"])
    return df


def cs_rank_pct(series):
    return series.rank(pct=True) - 0.5


def cs_zscore(df_sub, cols):
    out = pd.DataFrame(index=df_sub.index)
    for c in cols:
        s = df_sub[c]
        med = s.median()
        std = s.std()
        if pd.isna(std) or std < 1e-8:
            out[c] = 0.0
        else:
            out[c] = ((s.fillna(med) - med) / std).clip(-3.0, 3.0)
    return out


def compute_rule_score(df):
    """Transparent 5-factor scorecard usable directly inside cb-quant."""
    # Positive score = bullish (Long), Negative score = bearish (Short)
    def _day_score(g):
        z = cs_zscore(g, ["ep_ttm", "ni_yoy", "ret_vs_d1", "ma60_ratio", "sfc_si_chg_4w"])
        # High earnings yield + strong profit growth + NOT overextended vs IPO + strong trend - unlock overhang - short crowding
        score = (
            0.30 * z["ep_ttm"]
            + 0.25 * z["ni_yoy"]
            - 0.20 * z["ret_vs_d1"]
            + 0.15 * z["ma60_ratio"]
            - 0.10 * z["sfc_si_chg_4w"]
            - 0.35 * g["in_unlock_window"].fillna(0.0)
            - 0.25 * g["ma_bear_align"].fillna(0.0)
        )
        return score
    return df.groupby("date", group_keys=False).apply(_day_score)


def fit_predict_walk_forward(df):
    df = df.sort_values(["date", "symbol"]).reset_index(drop=True)
    # Causal liquid & actively traded universe filter on decision day t
    df["liquid"] = (
        (df["turnover_20d_hkd"].fillna(0) >= MIN_TURNOVER_HKD)
        & (df["days_since_ipo"] >= 20)
        & (df["is_traded"].fillna(1.0) >= 0.5)
    )

    # Cross-sectional rank target for alpha models (computed only on realized horizons)
    df["target_rank"] = df.groupby("date")["fwd_excess_20d"].transform(cs_rank_pct)

    df["pred_rule"] = compute_rule_score(df)
    df["pred_ridge"] = np.nan
    df["pred_lgb"] = np.nan
    df["prob_squeeze"] = np.nan

    feat_importances = []
    max_yr = int(df["date"].dt.year.max())
    test_years = list(range(2021, max_yr + 1))

    for yr in test_years:
        # Strict 45-calendar-day embargo before Jan 1 of test year so 20-trading-day labels never leak
        train_end = pd.Timestamp(f"{yr - 1}-11-15")
        test_start = pd.Timestamp(f"{yr}-01-01")
        test_end = pd.Timestamp(f"{yr}-12-31")

        tr_mask = (df["date"] <= train_end) & df["liquid"] & df["target_rank"].notna()
        te_mask = (df["date"] >= test_start) & (df["date"] <= test_end) & df["liquid"]

        tr = df.loc[tr_mask]
        te = df.loc[te_mask]
        if len(tr) < 500 or len(te) == 0:
            continue

        # 1. Ridge Baseline (cross-sectional standardized features per day)
        X_tr_lin = tr.groupby("date", group_keys=False).apply(lambda g: cs_zscore(g, FEATURES))
        X_te_lin = te.groupby("date", group_keys=False).apply(lambda g: cs_zscore(g, FEATURES))
        ridge = Ridge(alpha=500.0)
        ridge.fit(X_tr_lin.values, tr["target_rank"].values)
        df.loc[te_mask, "pred_ridge"] = ridge.predict(X_te_lin.values)

        # 2. Shallow Regularized LightGBM (Alpha Ranker)
        X_tr = tr[FEATURES].values
        y_tr = tr["target_rank"].values
        X_te = te[FEATURES].values

        lgb_alpha = lgb.LGBMRegressor(
            n_estimators=160,
            learning_rate=0.03,
            max_depth=3,
            num_leaves=8,
            min_child_samples=100,
            subsample=0.7,
            subsample_freq=1,
            colsample_bytree=0.6,
            reg_alpha=5.0,
            reg_lambda=25.0,
            random_state=42 + yr,
            n_jobs=1,
            verbose=-1,
        )
        lgb_alpha.fit(X_tr, y_tr)
        df.loc[te_mask, "pred_lgb"] = lgb_alpha.predict(X_te)
        feat_importances.append(pd.Series(lgb_alpha.feature_importances_, index=FEATURES, name=str(yr)))

        # 3. Squeeze-Guard Classifier (predicts P(max upward move > 15% in next 20d) on shortable stocks)
        sq_mask = tr_mask & (df["is_shortable"] == 1) & df["squeeze_label_15pct"].notna()
        tr_sq = df.loc[sq_mask]
        if len(tr_sq) >= 200 and tr_sq["squeeze_label_15pct"].nunique() == 2:
            lgb_sq = lgb.LGBMClassifier(
                n_estimators=120,
                learning_rate=0.03,
                max_depth=3,
                num_leaves=7,
                min_child_samples=60,
                subsample=0.7,
                subsample_freq=1,
                colsample_bytree=0.6,
                reg_lambda=20.0,
                random_state=100 + yr,
                n_jobs=1,
                verbose=-1,
            )
            lgb_sq.fit(tr_sq[FEATURES].values, tr_sq["squeeze_label_15pct"].values.astype(int))
            df.loc[te_mask, "prob_squeeze"] = lgb_sq.predict_proba(X_te)[:, 1]

        # Compute year OOS Rank IC for quick log
        eval_te = df.loc[te_mask & df["fwd_excess_20d"].notna()]
        ic_lgb = eval_te.groupby("date").apply(
            lambda g: spearmanr(g["pred_lgb"], g["fwd_excess_20d"])[0] if len(g) >= 10 else np.nan
        ).mean()
        ic_rid = eval_te.groupby("date").apply(
            lambda g: spearmanr(g["pred_ridge"], g["fwd_excess_20d"])[0] if len(g) >= 10 else np.nan
        ).mean()
        print(f"  OOS {yr}: train_rows={len(tr):,} test_rows={len(te):,} | RankIC Ridge={ic_rid:+.4f}, LGB={ic_lgb:+.4f}")

    imp_df = pd.concat(feat_importances, axis=1)
    imp_df["mean_imp"] = imp_df.mean(axis=1)
    imp_df = imp_df.sort_values("mean_imp", ascending=False)
    return df, imp_df


def run_rebalance_backtest(df, score_col, top_k=10, use_squeeze_guard=False, sub_filter=None):
    """
    Non-overlapping 20-trading-day rebalance backtest (2021-present OOS).
    CRITICAL (No survivorship bias): Decision-day universe NEVER filters on `fwd_ret_20d.notna()`.
    Only rebalance dates whose 20D benchmark horizon falls within the sample are evaluated;
    stocks that suspend/delist during [t+1..t+21] exit at their last observable traded price
    (already computed in `fwd_ret_20d`), and any stock suspended on t+1 (unexecutable entry)
    earns 0.0 cash return for that slot.
    """
    sub = df[(df["date"] >= "2021-01-01") & df["liquid"] & df[score_col].notna()].copy()
    if sub_filter is not None:
        sub = sub[sub_filter(sub)]

    # Only step over calendar dates where the 20-day future benchmark horizon completes in-sample
    valid_horizon_dates = sorted(sub.loc[sub["bench_fwd_20d"].notna(), "date"].unique())
    rebal_dates = valid_horizon_dates[::HOLDING_DAYS]

    period_borrow = BORROW_FEE_ANNUAL * (HOLDING_DAYS / 252.0)
    rt_cost = 2.0 * ONE_WAY_TX_COST

    records = []
    for dt in rebal_dates:
        g = sub[sub["date"] == dt]
        if len(g) < max(6, top_k):
            continue
        k = min(top_k, max(3, len(g) // 4))

        # Long leg: top-k highest scores selected purely from day-t causal features
        long_df = g.nlargest(k, score_col)
        long_exec = long_df["fwd_ret_20d"].notna()
        long_slot_rets = long_df["fwd_ret_20d"].fillna(0.0)
        long_gross = long_slot_rets.mean()
        # Only pay tx cost on executed slots
        long_net = (long_slot_rets - np.where(long_exec, rt_cost, 0.0)).mean()

        # Short leg: ONLY officially shortable stocks on day t!
        short_pool = g[g["is_shortable"] == 1].copy()
        if use_squeeze_guard and "prob_squeeze" in short_pool.columns and short_pool["prob_squeeze"].notna().sum() >= k + 2:
            # Drop only extreme top 15% highest squeeze-risk tail before picking bottom-k
            thresh = short_pool["prob_squeeze"].quantile(0.85)
            filtered = short_pool[short_pool["prob_squeeze"] <= thresh]
            if len(filtered) >= k:
                short_pool = filtered

        if len(short_pool) >= 3:
            ks = min(k, len(short_pool))
            short_df = short_pool.nsmallest(ks, score_col)
            short_exec = short_df["fwd_ret_20d"].notna()
            short_slot_rets = -short_df["fwd_ret_20d"].fillna(0.0)
            short_gross = short_slot_rets.mean()
            short_net = (short_slot_rets - np.where(short_exec, rt_cost + period_borrow, 0.0)).mean()
            sq_vals = short_df["fwd_max_squeeze_20d"]
            max_squeeze_hit = (sq_vals > 0.15).mean() if sq_vals.notna().any() else 0.0
            n_early_exit = int(short_df["early_exit_20d"].fillna(0).sum() + long_df["early_exit_20d"].fillna(0).sum())
        else:
            short_gross = short_net = max_squeeze_hit = 0.0
            n_early_exit = int(long_df["early_exit_20d"].fillna(0).sum())

        ls_gross = 0.5 * long_gross + 0.5 * short_gross
        ls_net = 0.5 * long_net + 0.5 * short_net
        bench_r = g["bench_fwd_20d"].dropna().iloc[0]

        records.append({
            "date": dt,
            "year": dt.year,
            "n_univ": len(g),
            "n_short_pool": len(short_pool),
            "n_early_exit": n_early_exit,
            "long_gross": long_gross,
            "long_net": long_net,
            "short_gross": short_gross,
            "short_net": short_net,
            "ls_gross": ls_gross,
            "ls_net": ls_net,
            "bench": bench_r,
            "short_squeeze_rate": max_squeeze_hit,
        })

    return pd.DataFrame(records)


def perf_stats(ret_series, periods_per_year=252.0 / HOLDING_DAYS):
    r = ret_series.dropna()
    if len(r) == 0:
        return {}
    nav = (1.0 + r).cumprod()
    total_ret = nav.iloc[-1] - 1.0
    n_years = len(r) / periods_per_year
    ann_ret = (1.0 + total_ret) ** (1.0 / max(n_years, 0.1)) - 1.0
    ann_vol = r.std() * np.sqrt(periods_per_year)
    sharpe = ann_ret / ann_vol if ann_vol > 1e-8 else 0.0
    dd = (nav / nav.cummax() - 1.0).min()
    win_rate = (r > 0).mean()
    return {
        "total_ret_pct": round(total_ret * 100, 1),
        "ann_ret_pct": round(ann_ret * 100, 1),
        "ann_vol_pct": round(ann_vol * 100, 1),
        "sharpe": round(sharpe, 2),
        "max_dd_pct": round(dd * 100, 1),
        "win_rate_pct": round(win_rate * 100, 1),
        "n_periods": int(len(r)),
    }


def generate_live_signals(df):
    """
    Train on all data up to (latest_dt - 45d embargo) and score strictly on
    the single aligned trading date `latest_dt` (no mixed stale dates across stocks).
    """
    latest_dt = df["date"].max()
    train_cutoff = latest_dt - pd.Timedelta(days=45)
    tr_mask = (df["date"] <= train_cutoff) & df["liquid"] & df["target_rank"].notna()
    tr = df.loc[tr_mask]

    # Align strictly to latest_dt so every stock in the cross-section shares the exact same as-of date
    recent = df[df["date"] == latest_dt].copy()
    recent["is_stale_quote"] = (recent["is_traded"].fillna(0.0) < 0.5).astype(int)

    lgb_alpha = lgb.LGBMRegressor(
        n_estimators=160, learning_rate=0.03, max_depth=3, num_leaves=8,
        min_child_samples=100, subsample=0.7, subsample_freq=1, colsample_bytree=0.6,
        reg_alpha=5.0, reg_lambda=25.0, random_state=int(latest_dt.year), n_jobs=1, verbose=-1,
    )
    lgb_alpha.fit(tr[FEATURES].values, tr["target_rank"].values)
    recent["live_score_lgb"] = lgb_alpha.predict(recent[FEATURES].values)

    tr_sq = tr[(tr["is_shortable"] == 1) & tr["squeeze_label_15pct"].notna()]
    lgb_sq = lgb.LGBMClassifier(
        n_estimators=120, learning_rate=0.03, max_depth=3, num_leaves=7,
        min_child_samples=60, subsample=0.7, subsample_freq=1, colsample_bytree=0.6,
        reg_lambda=20.0, random_state=int(latest_dt.year), n_jobs=1, verbose=-1,
    )
    lgb_sq.fit(tr_sq[FEATURES].values, tr_sq["squeeze_label_15pct"].values.astype(int))
    recent["live_prob_squeeze"] = lgb_sq.predict_proba(recent[FEATURES].values)[:, 1]
    return recent, latest_dt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", default=datetime.date.today().isoformat(), help="As-of date YYYY-MM-DD")
    args = parser.parse_args()

    print("Loading Qlib binary dataset from:", QLIB_URI)
    df = load_from_qlib(as_of=args.as_of)
    print(f"Loaded {len(df):,} rows, {df['symbol'].nunique()} symbols ({df['date'].min().date()} to {df['date'].max().date()})")

    print("\nRunning Strict Rolling Walk-Forward Training (2021-2026 OOS)...")
    df, imp_df = fit_predict_walk_forward(df)

    # Overall OOS Rank IC table
    oos = df[(df["date"] >= "2021-01-01") & df["liquid"] & df["fwd_excess_20d"].notna()]
    ic_summary = {}
    for col, label in [("pred_rule", "Rule Scorecard"), ("pred_ridge", "Ridge Linear"), ("pred_lgb", "Shallow LightGBM")]:
        daily_ic = oos.groupby("date").apply(
            lambda g: spearmanr(g[col], g["fwd_excess_20d"])[0] if g[col].notna().sum() >= 10 else np.nan
        ).dropna()
        ic_summary[label] = {
            "mean_ic": round(daily_ic.mean(), 4),
            "icir": round(daily_ic.mean() / (daily_ic.std() + 1e-8), 3),
            "pos_ic_pct": round((daily_ic > 0).mean() * 100, 1),
        }

    print("\n=== Out-of-Sample Rank IC (2021-2026, 20D Excess Return) ===")
    for k, v in ic_summary.items():
        print(f"  {k:18s}: RankIC={v['mean_ic']:+.4f} | ICIR={v['icir']:+.3f} | PosIC={v['pos_ic_pct']:.1f}%")

    # Backtest all 4 strategies on Full Universe & Consumer Sub-Universe
    configs = [
        ("Rule Scorecard (All)", "pred_rule", 10, False, None),
        ("Ridge Linear (All)", "pred_ridge", 10, False, None),
        ("LightGBM (All)", "pred_lgb", 10, False, None),
        ("LightGBM + SqueezeGuard (All)", "pred_lgb", 10, True, None),
        ("LightGBM + SqueezeGuard (Consumer)", "pred_lgb", 5, True, lambda d: d["is_consumer"] == 1),
    ]

    summary_rows = []
    bt_tables = {}
    print("\n=== Realistic 20D Rebalance Backtest (Net of 0.50% RT Cost + 8% Annual Borrow Fee) ===")
    for label, col, k, sq, flt in configs:
        bt = run_rebalance_backtest(df, col, top_k=k, use_squeeze_guard=sq, sub_filter=flt)
        bt_tables[label] = bt
        s_ls = perf_stats(bt["ls_net"])
        s_ls_g = perf_stats(bt["ls_gross"])
        s_long = perf_stats(bt["long_net"])
        s_short = perf_stats(bt["short_net"])
        s_bench = perf_stats(bt["bench"])
        sq_hit = round(bt["short_squeeze_rate"].mean() * 100, 1)
        row = {
            "strategy": label,
            "ls_net": s_ls,
            "ls_gross": s_ls_g,
            "long_net": s_long,
            "short_net": s_short,
            "bench": s_bench,
            "avg_short_squeeze_hit_pct": sq_hit,
        }
        summary_rows.append(row)
        print(
            f"  {label:35s} | L/S Net: Ann={s_ls['ann_ret_pct']:+5.1f}% Sh={s_ls['sharpe']:+4.2f} DD={s_ls['max_dd_pct']:+5.1f}% Win={s_ls['win_rate_pct']:4.1f}% "
            f"| LongNet={s_long['ann_ret_pct']:+5.1f}% ShortNet={s_short['ann_ret_pct']:+5.1f}% | Bench={s_bench['ann_ret_pct']:+5.1f}% | SqHit={sq_hit}%"
        )

    # Year-by-year breakdown for LightGBM (All) and LightGBM + SqueezeGuard (All)
    best_bt = bt_tables["LightGBM (All)"]
    yearly = {}
    print("\n=== Year-by-Year OOS Breakdown: LightGBM (All) ===")
    for yr, g in best_bt.groupby("year"):
        y_ls = (1 + g["ls_net"]).prod() - 1
        y_l = (1 + g["long_net"]).prod() - 1
        y_s = (1 + g["short_net"]).prod() - 1
        y_b = (1 + g["bench"]).prod() - 1
        yearly[int(yr)] = {
            "ls_net_pct": round(float(y_ls * 100), 1),
            "long_net_pct": round(float(y_l * 100), 1),
            "short_net_pct": round(float(y_s * 100), 1),
            "bench_pct": round(float(y_b * 100), 1),
        }
        print(f"  {yr}: L/S Net={y_ls*100:+6.1f}% | Long Net={y_l*100:+6.1f}% | Short Net={y_s*100:+6.1f}% | 2800.HK Bench={y_b*100:+6.1f}%")

    print("\n=== Top 12 LightGBM Feature Importances ===")
    print(imp_df[["mean_imp"]].head(12).to_string())

    # Generate live signals strictly aligned on latest_dt (exclude suspended/stale quotes from Top-15 ranks)
    live, latest_dt = generate_live_signals(df)
    live_liq = live[(live["turnover_20d_hkd"] >= MIN_TURNOVER_HKD) & (live["is_stale_quote"] == 0)].copy()
    live_short_cand = live_liq[live_liq["is_shortable"] == 1].sort_values("live_score_lgb")
    live_long_cand = live_liq.sort_values("live_score_lgb", ascending=False)
    live_food = live[live["is_food18"] == 1].sort_values("live_score_lgb")

    print(f"\n=== Live Signals as of {latest_dt.date()} : Food18 Universe ===")
    cols_show = ["symbol", "name", "close", "is_shortable", "days_to_unlock_6m", "live_score_lgb", "live_prob_squeeze", "ma_bear_align"]
    print(live_food[cols_show].to_string(index=False))

    # Save structured results
    bt_tables["LightGBM (All)"].to_csv(os.path.join(OUT_DIR, "backtest_lgb_all.csv"), index=False)
    bt_tables["LightGBM + SqueezeGuard (All)"].to_csv(os.path.join(OUT_DIR, "backtest_lgb_squeezeguard_all.csv"), index=False)
    bt_tables["LightGBM + SqueezeGuard (Consumer)"].to_csv(os.path.join(OUT_DIR, "backtest_lgb_squeezeguard_consumer.csv"), index=False)
    imp_df.to_csv(os.path.join(OUT_DIR, "feature_importance.csv"))
    live_food.to_csv(os.path.join(OUT_DIR, "live_signals_food18.csv"), index=False)
    live_long_cand.head(15).to_csv(os.path.join(OUT_DIR, "live_top15_long.csv"), index=False)
    live_short_cand.head(15).to_csv(os.path.join(OUT_DIR, "live_top15_short.csv"), index=False)

    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump({
            "latest_date": str(latest_dt.date()),
            "ic_summary": ic_summary,
            "strategies": summary_rows,
            "yearly_best": yearly,
            "top_features": {k: round(float(v), 2) for k, v in imp_df["mean_imp"].head(15).items()},
        }, f, ensure_ascii=False, indent=2, default=float)
    print("\nAll outputs saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
