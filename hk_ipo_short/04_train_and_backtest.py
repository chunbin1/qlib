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
from typing import Any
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

# V2 Strategy Parameters (2800.HK Index-Hedged Young-IPO Short Alpha)
YOUNG_IPO_MAX_DAYS = 900       # Focus short pool on IPOs <= ~2.5 years old (falls back if < top_k)
DEFAULT_SHORT_K = 15           # Diversified short basket size
HOLD_BUFFER_MULT = 1.5         # Hysteresis buffer: retain shorts still in bottom 1.5*K to slash turnover
TARGET_CLIP = 0.35             # Winsorize 20D excess return target to suppress squeeze outliers
SHARPE_TARGET_CLIP = 0.40      # Clipped excess numerator for volatility-adjusted Sharpe target
LIVE_SHORT_EXPORT_N = 30       # Export Top-30 short candidates for IB SLB inventory filtering


def load_from_qlib(as_of: str | None = None):
    from zoneinfo import ZoneInfo

    end_dt = as_of or datetime.datetime.now(ZoneInfo("Asia/Hong_Kong")).date().isoformat()
    qlib.init(provider_uri=QLIB_URI, kernels=1)
    instruments = D.instruments("hk_ipo_all")
    raw_fields = [f"${c}" for c in FEATURES + ["close", "high", "turnover_20d_hkd", "is_food18", "is_traded"]]
    df = D.features(instruments, raw_fields, start_time="2018-01-01", end_time=end_dt)
    col_names = FEATURES + ["close", "high", "turnover_20d_hkd", "is_food18", "is_traded"]
    df.columns = col_names
    df = df.reset_index().rename(columns={"instrument": "symbol", "datetime": "date"})
    df["date"] = pd.to_datetime(df["date"])

    # Merge calendar-aligned, survivorship-safe forward labels & metadata from PIT panel
    import pyarrow.parquet as pq

    panel_path = os.path.join(DATA_DIR, "hk_ipo_panel.parquet")
    want_cols = [
        "symbol", "date", "code", "industry",
        "bench_fwd_20d", "fwd_ret_20d", "fwd_excess_20d",
        "early_exit_20d", "actual_hold_days", "exit_date_20d",
        "fwd_max_squeeze_20d", "squeeze_label_15pct",
    ]
    avail_panel_cols = set(pq.read_schema(panel_path).names)
    panel = pd.read_parquet(panel_path, columns=[c for c in want_cols if c in avail_panel_cols])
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


def add_causal_targets(df):
    """Add causal liquidity mask and V1/V2 training targets without future leakage."""
    df = df.sort_values(["date", "symbol"]).reset_index(drop=True)
    df["liquid"] = (
        (df["turnover_20d_hkd"].fillna(0) >= MIN_TURNOVER_HKD)
        & (df["days_since_ipo"] >= 20)
        & (df["is_traded"].fillna(1.0) >= 0.5)
    )
    df["target_rank"] = df.groupby("date")["fwd_excess_20d"].transform(cs_rank_pct)
    df["target_clip"] = df["fwd_excess_20d"].clip(-TARGET_CLIP, TARGET_CLIP)
    df["target_sharpe"] = df["fwd_excess_20d"].clip(-SHARPE_TARGET_CLIP, SHARPE_TARGET_CLIP) / df["vol_20d"].clip(0.25, 1.50)
    return df


def _fit_ridge_pair(tr, te, target_col):
    med = tr[FEATURES].median()
    std = tr[FEATURES].std().replace(0, 1.0)
    X_tr = ((tr[FEATURES].fillna(med) - med) / std).clip(-3.0, 3.0)
    X_te = ((te[FEATURES].fillna(med) - med) / std).clip(-3.0, 3.0)
    ridge = Ridge(alpha=500.0)
    ridge.fit(X_tr.values, tr[target_col].values)
    return ridge.predict(X_te.values)


def _fit_lgb_pair(tr, te, target_col, seed):
    model = lgb.LGBMRegressor(
        n_estimators=160,
        learning_rate=0.03,
        max_depth=3,
        num_leaves=8,
        min_child_samples=80,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_alpha=5.0,
        reg_lambda=25.0,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(tr[FEATURES].values, tr[target_col].values)
    return model.predict(te[FEATURES].values), model


def fit_predict_walk_forward(df):
    df = add_causal_targets(df)

    df["pred_rule"] = compute_rule_score(df)
    df["pred_ridge"] = np.nan
    df["pred_lgb"] = np.nan
    df["pred_ridge_shrp"] = np.nan
    df["pred_lgb_shrp"] = np.nan
    df["pred_tab_v2"] = np.nan
    df["prob_squeeze"] = np.nan

    feat_importances = []
    max_yr = int(df["date"].dt.year.max())
    test_years = list(range(2021, max_yr + 1))

    for yr in test_years:
        # Strict 45-calendar-day embargo before Jan 1 of test year so 20-trading-day labels never leak
        train_end = pd.Timestamp(f"{yr - 1}-11-15")
        test_start = pd.Timestamp(f"{yr}-01-01")
        test_end = pd.Timestamp(f"{yr}-12-31")

        # V2: Train strictly on shortable liquid universe to avoid non-shortable noise,
        # and purge any long-suspended training row whose actual resumption/settlement date >= test_start!
        base_tr = (df["date"] <= train_end) & df["liquid"] & (df["is_shortable"] == 1)
        if "exit_date_20d" in df.columns:
            exit_ts = pd.to_datetime(df["exit_date_20d"].replace("", pd.NA), errors="coerce")
            base_tr = base_tr & (exit_ts.isna() | (exit_ts < test_start))
        tr_clip = df.loc[base_tr & df["target_clip"].notna()]
        tr_shrp = df.loc[base_tr & df["target_sharpe"].notna()]
        te_mask = (df["date"] >= test_start) & (df["date"] <= test_end) & df["liquid"]
        te = df.loc[te_mask]
        if len(tr_clip) < 400 or len(te) == 0:
            continue

        # 1. Shortable Clipped-Excess Ridge + LightGBM
        df.loc[te_mask, "pred_ridge"] = _fit_ridge_pair(tr_clip, te, "target_clip")
        lgb_clip_pred, lgb_alpha = _fit_lgb_pair(tr_clip, te, "target_clip", seed=42 + yr)
        df.loc[te_mask, "pred_lgb"] = lgb_clip_pred
        feat_importances.append(pd.Series(lgb_alpha.feature_importances_, index=FEATURES, name=str(yr)))

        # 2. Shortable Risk-Adjusted (Sharpe) Ridge + LightGBM
        if len(tr_shrp) >= 400:
            df.loc[te_mask, "pred_ridge_shrp"] = _fit_ridge_pair(tr_shrp, te, "target_sharpe")
            lgb_shrp_pred, _ = _fit_lgb_pair(tr_shrp, te, "target_sharpe", seed=142 + yr)
            df.loc[te_mask, "pred_lgb_shrp"] = lgb_shrp_pred

        # 3. Squeeze-Guard Classifier (predicts P(max upward move > 15% in next 20d) on shortable stocks)
        sq_mask = base_tr & df["squeeze_label_15pct"].notna()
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
            df.loc[te_mask, "prob_squeeze"] = lgb_sq.predict_proba(te[FEATURES].values)[:, 1]

        # Compute year OOS Rank IC for quick log
        eval_te = df.loc[te_mask & df["fwd_excess_20d"].notna()]
        ic_lgb = eval_te.groupby("date").apply(
            lambda g: spearmanr(g["pred_lgb"], g["fwd_excess_20d"])[0] if len(g) >= 10 else np.nan
        ).mean()
        ic_rid = eval_te.groupby("date").apply(
            lambda g: spearmanr(g["pred_ridge"], g["fwd_excess_20d"])[0] if len(g) >= 10 else np.nan
        ).mean()
        print(f"  OOS {yr}: train_rows={len(tr_clip):,} test_rows={len(te):,} | RankIC Ridge={ic_rid:+.4f}, LGB={ic_lgb:+.4f}")

    # 4-way equal cross-sectional rank blend for V2 Tabular Champion (NaN-safe if an early fold skipped Sharpe)
    rk = lambda c: df.groupby("date")[c].transform(cs_rank_pct)
    comp_df = pd.concat([rk("pred_lgb"), rk("pred_ridge"), rk("pred_lgb_shrp"), rk("pred_ridge_shrp")], axis=1)
    df["pred_tab_v2"] = comp_df.mean(axis=1)

    imp_df = pd.concat(feat_importances, axis=1)
    imp_df["mean_imp"] = imp_df.mean(axis=1)
    imp_df = imp_df.sort_values("mean_imp", ascending=False)
    return df, imp_df


def _load_2800_close_map() -> dict[pd.Timestamp, float]:
    bench_path = os.path.join(DATA_DIR, "benchmark_2800.parquet")
    if not os.path.isfile(bench_path):
        return {}
    try:
        bdf = pd.read_parquet(bench_path, columns=["date", "close"])
        bdf["date"] = pd.to_datetime(bdf["date"])
        return dict(zip(bdf["date"], bdf["close"].astype(float)))
    except Exception:
        return {}


def run_rebalance_backtest(
    df,
    score_col,
    top_k=10,
    use_squeeze_guard=False,
    sub_filter=None,
    *,
    long_mode="ipo_topk",
    max_ipo_days=None,
    buffer_mult=1.0,
    real_turnover=False,
    borrow_fee_annual=BORROW_FEE_ANNUAL,
    start_offset=0,
    return_trades=False,
):
    """
    Non-overlapping 20-trading-day rebalance backtest (2021-present OOS).
    CRITICAL (No survivorship bias): Decision-day universe NEVER filters on `fwd_ret_20d.notna()`.
    Only rebalance dates whose 20D benchmark horizon falls within the sample are evaluated;
    stocks that suspend/delist during [t+1..t+21] exit at their last observable traded price
    (already computed in `fwd_ret_20d`), and any stock suspended on t+1 (unexecutable entry)
    earns 0.0 cash return for that slot.
    """
    work_df = df
    all_dates = sorted(pd.to_datetime(work_df["date"]).unique())
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    bench_close_map: dict[pd.Timestamp, float] = {}
    if return_trades:
        if "close" in df.columns:
            px_tmp = df[["symbol", "date", "close"]].sort_values(["symbol", "date"]).copy()
            px_tmp["_bt_entry_price"] = px_tmp.groupby("symbol")["close"].shift(-1)
            work_df = df.merge(px_tmp[["symbol", "date", "_bt_entry_price"]], on=["symbol", "date"], how="left")
        else:
            work_df = df.copy()
            work_df["_bt_entry_price"] = np.nan
        bench_close_map = _load_2800_close_map()

    sub = work_df[(work_df["date"] >= "2021-01-01") & work_df["liquid"] & work_df[score_col].notna()].copy()
    if sub_filter is not None:
        sub = sub[sub_filter(sub)]

    # Only step over calendar dates where the 20-day future benchmark horizon completes in-sample
    valid_horizon_dates = sorted(sub.loc[sub["bench_fwd_20d"].notna(), "date"].unique())
    rebal_dates = valid_horizon_dates[start_offset::HOLDING_DAYS]

    rt_cost = 2.0 * ONE_WAY_TX_COST

    prev_longs = {}
    prev_shorts = {}
    prev_short_meta: dict[str, dict[str, Any]] = {}
    frozen_shorts: list[dict[str, Any]] = []
    records = []
    trade_rows: list[dict[str, Any]] = []
    for dt in rebal_dates:
        g = sub[sub["date"] == dt]
        if len(g) < max(6, top_k):
            continue
        k = min(top_k, max(3, len(g) // 4))
        bench_r = float(g["bench_fwd_20d"].dropna().iloc[0])

        dt_ts = pd.Timestamp(dt)
        entry_dt_str = ""
        exit_dt_str = ""
        e_ts = None
        x_ts = None
        if dt_ts in date_to_idx:
            d_idx = date_to_idx[dt_ts]
            e_ts = all_dates[d_idx + 1] if d_idx + 1 < len(all_dates) else None
            x_ts = all_dates[d_idx + 1 + HOLDING_DAYS] if d_idx + 1 + HOLDING_DAYS < len(all_dates) else None
        rebal_exec_ts = e_ts if e_ts is not None else dt_ts
        if return_trades:
            entry_dt_str = str(e_ts.date()) if e_ts is not None else ""
            exit_dt_str = str(x_ts.date()) if x_ts is not None else ""
            b_entry_px = bench_close_map.get(e_ts) if e_ts is not None else None
            b_exit_px = bench_close_map.get(x_ts) if x_ts is not None else None
        else:
            b_entry_px = None
            b_exit_px = None

        # Long leg: either 2800.HK index hedge (near-zero turnover) or top-k IPOs
        if long_mode == "bench":
            had_prev_long = bool(prev_longs)
            long_gross = bench_r
            long_net = bench_r - (0.0005 if not had_prev_long else 0.0)
            prev_longs = {"2800.HK": 1.0}
            long_early_exit = 0
            if return_trades:
                trade_rows.append({
                    "rebal_date": str(dt_ts.date()),
                    "entry_date": entry_dt_str,
                    "exit_date": exit_dt_str,
                    "year": int(dt_ts.year),
                    "side": "long",
                    "action": "持有对冲" if had_prev_long else "开仓对冲",
                    "symbol": "HK02800",
                    "code": "02800",
                    "name": "盈富基金",
                    "industry": "恒指ETF",
                    "weight_pct": 100.0,
                    "days_since_ipo": None,
                    "score": None,
                    "entry_price": round(float(b_entry_px), 3) if b_entry_px is not None else None,
                    "exit_price": round(float(b_exit_px), 3) if b_exit_px is not None else None,
                    "stock_ret_pct": round(bench_r * 100.0, 2),
                    "leg_gross_pct": round(bench_r * 100.0, 2),
                    "max_squeeze_pct": None,
                    "hit_squeeze_15": False,
                    "early_exit": False,
                    "executable": True,
                })
        else:
            long_df = g.nlargest(k, score_col)
            long_exec = long_df["fwd_ret_20d"].notna()
            long_slot_rets = long_df["fwd_ret_20d"].fillna(0.0)
            long_gross = float(long_slot_rets.mean())
            prev_long_keys = set(prev_longs.keys())
            if real_turnover:
                cur_longs = {s: 1.0 / len(long_df) for s in long_df["symbol"]}
                all_l = set(prev_longs) | set(cur_longs)
                l_turn = 0.5 * sum(abs(cur_longs.get(s, 0.0) - prev_longs.get(s, 0.0)) for s in all_l) if prev_longs else 1.0
                prev_longs = cur_longs
                long_net = long_gross - l_turn * rt_cost
            else:
                long_net = float((long_slot_rets - np.where(long_exec, rt_cost, 0.0)).mean())
            long_early_exit = int(long_df["early_exit_20d"].fillna(0).sum())
            if return_trades and len(long_df) > 0:
                w_l = round(100.0 / len(long_df), 2)
                for _, row in long_df.iterrows():
                    sym = str(row["symbol"])
                    epx = row.get("_bt_entry_price")
                    fr = row.get("fwd_ret_20d")
                    is_exec = bool(pd.notna(fr))
                    xpx = epx * (1.0 + fr) if is_exec and pd.notna(epx) else np.nan
                    trade_rows.append({
                        "rebal_date": str(dt_ts.date()),
                        "entry_date": entry_dt_str,
                        "exit_date": exit_dt_str,
                        "year": int(dt_ts.year),
                        "side": "long",
                        "action": "续持多" if sym in prev_long_keys else "新开多",
                        "symbol": sym,
                        "code": str(row.get("code") or sym.replace("HK", "")).zfill(5),
                        "name": str(row.get("name") or sym),
                        "industry": str(row.get("industry") or ""),
                        "weight_pct": w_l,
                        "days_since_ipo": round(float(row["days_since_ipo"]), 0) if pd.notna(row.get("days_since_ipo")) else None,
                        "score": round(float(row[score_col]), 4) if pd.notna(row.get(score_col)) else None,
                        "entry_price": round(float(epx), 3) if is_exec and pd.notna(epx) else None,
                        "exit_price": round(float(xpx), 3) if is_exec and pd.notna(xpx) else None,
                        "stock_ret_pct": round(float(fr) * 100.0, 2) if is_exec else None,
                        "leg_gross_pct": round(float(fr) * 100.0, 2) if is_exec else 0.0,
                        "max_squeeze_pct": None,
                        "hit_squeeze_15": False,
                        "early_exit": bool(pd.notna(row.get("early_exit_20d")) and row.get("early_exit_20d") > 0.5),
                        "executable": is_exec,
                    })

        # Track in-flight frozen short slots whose deferred exit_date_20d extends strictly past
        # this rebalance's T+1 entry execution date (`rebal_exec_ts`). Normal 20D trades exit on
        # `rebal_exec_ts` (t_prev + 21 == t_cur + 1) and free their slot cleanly; suspended shorts
        # whose resumption occurs later (`exit_ts > rebal_exec_ts`) remain frozen and tie up capital.
        frozen_shorts = [item for item in frozen_shorts if item["exit_ts"] > rebal_exec_ts]
        n_frozen = len(frozen_shorts)
        frozen_weight = min(1.0, sum(float(item["weight"]) for item in frozen_shorts))
        frozen_syms = {str(item["symbol"]) for item in frozen_shorts}
        avail_slots = max(0, k - n_frozen)
        avail_weight = max(0.0, 1.0 - frozen_weight)

        # Short leg: ONLY officially shortable stocks on day t (excluding still-frozen suspended shorts)!
        short_pool = g[(g["is_shortable"] == 1) & (~g["symbol"].astype(str).isin(frozen_syms))].copy()
        if max_ipo_days is not None and "days_since_ipo" in short_pool.columns:
            young_pool = short_pool[short_pool["days_since_ipo"] <= max_ipo_days]
            if len(young_pool) >= max(8, avail_slots):
                short_pool = young_pool
        if use_squeeze_guard and "prob_squeeze" in short_pool.columns and short_pool["prob_squeeze"].notna().sum() >= max(avail_slots, 1) + 2:
            # Drop only extreme top 15% highest squeeze-risk tail before picking bottom-k
            thresh = short_pool["prob_squeeze"].quantile(0.85)
            filtered = short_pool[short_pool["prob_squeeze"] <= thresh]
            if len(filtered) >= max(avail_slots, 1):
                short_pool = filtered

        s_turn = 1.0
        min_pool_req = 3 if n_frozen == 0 else 1
        if avail_slots > 0 and avail_weight > 1e-9 and len(short_pool) >= min_pool_req:
            ks = min(avail_slots, len(short_pool))
            short_pool = short_pool.sort_values(score_col)
            if buffer_mult > 1.0 and prev_shorts:
                keep_pool = set(short_pool.head(int(round(ks * buffer_mult)))["symbol"])
                kept = [s for s in prev_shorts if s in keep_pool][:ks]
                added = [s for s in short_pool["symbol"] if s not in kept][:ks - len(kept)]
                short_df = short_pool[short_pool["symbol"].isin(kept + added)]
            else:
                short_df = short_pool.head(ks)

            slot_w = avail_weight / float(len(short_df))
            short_exec = short_df["fwd_ret_20d"].notna()
            short_slot_rets = -short_df["fwd_ret_20d"].fillna(0.0)
            short_gross = float((short_slot_rets * slot_w).sum())
            if "actual_hold_days" in short_df.columns:
                short_hold_days = (
                    pd.to_numeric(short_df["actual_hold_days"], errors="coerce")
                    .fillna(float(HOLDING_DAYS))
                    .clip(lower=float(HOLDING_DAYS))
                    .to_numpy(dtype=np.float64)
                )
            else:
                short_hold_days = np.full(len(short_df), float(HOLDING_DAYS), dtype=np.float64)
            short_slot_borrow = np.where(short_exec.to_numpy(dtype=bool), borrow_fee_annual * (short_hold_days / 252.0), 0.0)
            short_borrow_cost = float(np.sum(short_slot_borrow * slot_w))

            prev_short_keys = set(prev_shorts.keys())
            cur_short_keys = set(short_df["symbol"].astype(str))
            if real_turnover:
                cur_shorts = {s: slot_w for s in short_df["symbol"]}
                for f_item in frozen_shorts:
                    f_sym = str(f_item["symbol"])
                    cur_shorts[f_sym] = cur_shorts.get(f_sym, 0.0) + float(f_item["weight"])
                all_s = set(prev_shorts) | set(cur_shorts)
                s_turn = 0.5 * sum(abs(cur_shorts.get(s, 0.0) - prev_shorts.get(s, 0.0)) for s in all_s) if prev_shorts else float(sum(cur_shorts.values()))
                prev_shorts = cur_shorts
                short_net = short_gross - s_turn * rt_cost - short_borrow_cost
            else:
                short_net = float(np.sum((short_slot_rets.to_numpy(dtype=np.float64) - np.where(short_exec.to_numpy(dtype=bool), rt_cost, 0.0) - short_slot_borrow) * slot_w))

            # Register any executable newly opened short whose exit_date_20d extends beyond this rebalance
            # (on the next rebalance date next_dt_ts, those with exit_ts > next_dt_ts stay frozen and occupy slots!)
            for _, row_f in short_df.iterrows():
                if pd.notna(row_f.get("fwd_ret_20d")):
                    raw_f_xdt = str(row_f.get("exit_date_20d") or "").strip()[:10]
                    if raw_f_xdt:
                        f_xts = pd.Timestamp(raw_f_xdt)
                        if pd.notna(f_xts) and f_xts > rebal_exec_ts:
                            frozen_shorts.append({"symbol": str(row_f["symbol"]), "exit_ts": f_xts, "weight": slot_w})

            sq_vals = short_df["fwd_max_squeeze_20d"]
            max_squeeze_hit = (sq_vals > 0.15).mean() if sq_vals.notna().any() else 0.0
            n_early_exit = int(short_df["early_exit_20d"].fillna(0).sum() + long_early_exit)

            if return_trades:
                w_s = round(slot_w * 100.0, 2)
                for row_pos, (_, row) in enumerate(short_df.iterrows()):
                    sym = str(row["symbol"])
                    epx = row.get("_bt_entry_price")
                    fr = row.get("fwd_ret_20d")
                    sq = row.get("fwd_max_squeeze_20d")
                    is_exec = bool(pd.notna(fr))
                    xpx = epx * (1.0 + fr) if is_exec and pd.notna(epx) else np.nan
                    raw_xdt = str(row.get("exit_date_20d") or "").strip()[:10] if is_exec else ""
                    row_exit_dt = raw_xdt if raw_xdt else exit_dt_str
                    row_hd = float(short_hold_days[row_pos]) if is_exec else None
                    trade_rows.append({
                        "rebal_date": str(dt_ts.date()),
                        "entry_date": entry_dt_str,
                        "exit_date": row_exit_dt,
                        "year": int(dt_ts.year),
                        "side": "short",
                        "action": "续持空" if sym in prev_short_keys else "新开空",
                        "symbol": sym,
                        "code": str(row.get("code") or sym.replace("HK", "")).zfill(5),
                        "name": str(row.get("name") or sym),
                        "industry": str(row.get("industry") or ""),
                        "weight_pct": w_s,
                        "days_since_ipo": round(float(row["days_since_ipo"]), 0) if pd.notna(row.get("days_since_ipo")) else None,
                        "score": round(float(row[score_col]), 4) if pd.notna(row.get(score_col)) else None,
                        "entry_price": round(float(epx), 3) if is_exec and pd.notna(epx) else None,
                        "exit_price": round(float(xpx), 3) if is_exec and pd.notna(xpx) else None,
                        "stock_ret_pct": round(float(fr) * 100.0, 2) if is_exec else None,
                        "leg_gross_pct": round(-float(fr) * 100.0, 2) if is_exec else 0.0,
                        "actual_hold_days": round(row_hd, 1) if row_hd is not None else None,
                        "borrow_fee_pct": round(float(short_slot_borrow[row_pos]) * 100.0, 4) if is_exec else 0.0,
                        "max_squeeze_pct": round(float(sq) * 100.0, 2) if pd.notna(sq) else None,
                        "hit_squeeze_15": bool(pd.notna(sq) and sq > 0.15),
                        "early_exit": bool(pd.notna(row.get("early_exit_20d")) and row.get("early_exit_20d") > 0.5),
                        "executable": is_exec,
                    })
                for sym in sorted(prev_short_meta.keys() - cur_short_keys):
                    meta = prev_short_meta[sym]
                    trade_rows.append({
                        "rebal_date": str(dt_ts.date()),
                        "entry_date": entry_dt_str,
                        "exit_date": exit_dt_str,
                        "year": int(dt_ts.year),
                        "side": "short_close",
                        "action": "平空",
                        "symbol": sym,
                        "code": meta["code"],
                        "name": meta["name"],
                        "industry": meta["industry"],
                        "weight_pct": 0.0,
                        "days_since_ipo": None,
                        "score": None,
                        "entry_price": None,
                        "exit_price": None,
                        "stock_ret_pct": None,
                        "leg_gross_pct": None,
                        "max_squeeze_pct": None,
                        "hit_squeeze_15": False,
                        "early_exit": False,
                        "executable": True,
                    })
                prev_short_meta = {
                    str(r["symbol"]): {
                        "code": str(r.get("code") or str(r["symbol"]).replace("HK", "")).zfill(5),
                        "name": str(r.get("name") or r["symbol"]),
                        "industry": str(r.get("industry") or ""),
                    }
                    for _, r in short_df.iterrows()
                }
        else:
            short_gross = short_net = max_squeeze_hit = short_borrow_cost = 0.0
            n_early_exit = long_early_exit
            if return_trades and prev_short_meta:
                for sym in sorted(prev_short_meta.keys()):
                    meta = prev_short_meta[sym]
                    trade_rows.append({
                        "rebal_date": str(dt_ts.date()),
                        "entry_date": entry_dt_str,
                        "exit_date": exit_dt_str,
                        "year": int(dt_ts.year),
                        "side": "short_close",
                        "action": "平空",
                        "symbol": sym,
                        "code": meta["code"],
                        "name": meta["name"],
                        "industry": meta["industry"],
                        "weight_pct": 0.0,
                        "days_since_ipo": None,
                        "score": None,
                        "entry_price": None,
                        "exit_price": None,
                        "stock_ret_pct": None,
                        "leg_gross_pct": None,
                        "max_squeeze_pct": None,
                        "hit_squeeze_15": False,
                        "early_exit": False,
                        "executable": True,
                    })
                prev_short_meta = {}

        ls_gross = 0.5 * long_gross + 0.5 * short_gross
        ls_net = 0.5 * long_net + 0.5 * short_net

        records.append({
            "date": dt,
            "year": int(dt_ts.year),
            "n_univ": len(g),
            "n_short_pool": len(short_pool),
            "n_early_exit": n_early_exit,
            "long_gross": long_gross,
            "long_net": long_net,
            "short_gross": short_gross,
            "short_net": short_net,
            "short_borrow_cost": short_borrow_cost,
            "ls_gross": ls_gross,
            "ls_net": ls_net,
            "bench": bench_r,
            "short_squeeze_rate": max_squeeze_hit,
            "short_turnover": s_turn,
        })

    if return_trades:
        return pd.DataFrame(records), pd.DataFrame(trade_rows)
    return pd.DataFrame(records)


def eval_20_phases(df, score_col, **bt_kwargs):
    """Evaluate a strategy across all 20 trading-day rebalance start offsets to prove phase robustness."""
    all_stats = []
    p2125_stats = []
    yr_returns = {}
    turns = []
    for off in range(HOLDING_DAYS):
        bt = run_rebalance_backtest(df, score_col, start_offset=off, **bt_kwargs)
        if len(bt) == 0:
            continue
        all_stats.append(perf_stats(bt["ls_net"]))
        bt_2125 = bt[bt["year"] <= 2025]
        if len(bt_2125) > 0:
            p2125_stats.append(perf_stats(bt_2125["ls_net"]))
        if "short_turnover" in bt.columns:
            turns.append(float(bt["short_turnover"].mean()))
        for yr, grp in bt.groupby("year"):
            yr_returns.setdefault(int(yr), []).append(float(((1.0 + grp["ls_net"]).prod() - 1.0) * 100.0))

    if not all_stats:
        return {}
    return {
        "ann_ret_pct": round(float(np.mean([s["ann_ret_pct"] for s in all_stats])), 1),
        "sharpe": round(float(np.mean([s["sharpe"] for s in all_stats])), 2),
        "min_sharpe": round(float(np.min([s["sharpe"] for s in all_stats])), 2),
        "max_dd_pct": round(float(np.mean([s["max_dd_pct"] for s in all_stats])), 1),
        "win_rate_pct": round(float(np.mean([s["win_rate_pct"] for s in all_stats])), 1),
        "avg_turnover_pct": round(float(np.mean(turns) * 100.0), 1) if turns else None,
        "ann_2021_2025_pct": round(float(np.mean([s["ann_ret_pct"] for s in p2125_stats])), 1) if p2125_stats else None,
        "sharpe_2021_2025": round(float(np.mean([s["sharpe"] for s in p2125_stats])), 2) if p2125_stats else None,
        "min_sharpe_2021_2025": round(float(np.min([s["sharpe"] for s in p2125_stats])), 2) if p2125_stats else None,
        "max_dd_2021_2025_pct": round(float(np.mean([s["max_dd_pct"] for s in p2125_stats])), 1) if p2125_stats else None,
        "yearly_mean": {str(yr): round(float(np.mean(vs)), 1) for yr, vs in sorted(yr_returns.items())},
    }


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


LIVE_SIGNAL_EXPORT_COLS = [
    "symbol",
    "code",
    "name",
    "industry",
    "date",
    "close",
    "is_shortable",
    "is_consumer",
    "is_food18",
    "is_traded",
    "is_stale_quote",
    "days_since_ipo",
    "days_to_unlock_6m",
    "days_since_shortable",
    "ret_vs_d1",
    "dd_from_ath",
    "ret_20d",
    "vol_20d",
    "turnover_20d_hkd",
    "rev_yoy",
    "ni_yoy",
    "roe",
    "gpm",
    "ep_ttm",
    "ma_bear_align",
    "days_to_cover",
    "live_score_lgb",
    "live_score_tf",
    "live_ens_rank",
    "live_prob_squeeze",
]


def export_live_signals_all(
    live_df: pd.DataFrame,
    out_dir: str,
    filename: str = "live_signals_all.csv",
    sort_col: str = "live_score_lgb",
) -> pd.DataFrame:
    """Export fixed-schema cross-sectional live signals without future labels or walk-forward pred_* columns."""
    out = live_df.copy()
    for col in LIVE_SIGNAL_EXPORT_COLS:
        if col not in out.columns:
            out[col] = np.nan
    if sort_col in out.columns:
        out = out.sort_values(sort_col, ascending=True, na_position="last")
    out = out[LIVE_SIGNAL_EXPORT_COLS]
    out.to_csv(os.path.join(out_dir, filename), index=False)
    return out


def select_live_short_candidates(
    live_liq,
    score_col,
    n=LIVE_SHORT_EXPORT_N,
    max_ipo_days=YOUNG_IPO_MAX_DAYS,
    min_young_pool=DEFAULT_SHORT_K,
):
    """Select bottom-N shortable candidates using the exact same young-IPO & fallback rule as backtest."""
    sp = live_liq[live_liq["is_shortable"] == 1]
    if max_ipo_days is not None and "days_since_ipo" in sp.columns:
        young = sp[sp["days_since_ipo"] <= max_ipo_days]
        if len(young) >= min_young_pool:
            sp = young
    return sp.sort_values(score_col).head(n)


def generate_live_signals(df):
    """
    Train V2 shortable-only dual-target models up to (latest_dt - 45d embargo)
    and score strictly on the single aligned trading date `latest_dt`.
    """
    df = add_causal_targets(df)
    latest_dt = df["date"].max()
    train_cutoff = latest_dt - pd.Timedelta(days=45)
    base_tr = (df["date"] <= train_cutoff) & df["liquid"] & (df["is_shortable"] == 1)
    if "exit_date_20d" in df.columns:
        exit_ts = pd.to_datetime(df["exit_date_20d"].replace("", pd.NA), errors="coerce")
        base_tr = base_tr & exit_ts.notna() & (exit_ts <= latest_dt)

    # Align strictly to latest_dt so every stock in the cross-section shares the exact same as-of date
    recent = df[df["date"] == latest_dt].copy()
    recent["is_stale_quote"] = (recent["is_traded"].fillna(0.0) < 0.5).astype(int)
    active_m = recent["is_stale_quote"] == 0

    tr_clip = df.loc[base_tr & df["target_clip"].notna()]
    tr_shrp = df.loc[base_tr & df["target_sharpe"].notna()]

    p_rid_clip = _fit_ridge_pair(tr_clip, recent, "target_clip")
    p_lgb_clip, _ = _fit_lgb_pair(tr_clip, recent, "target_clip", seed=int(latest_dt.year))
    p_rid_shrp = _fit_ridge_pair(tr_shrp, recent, "target_sharpe")
    p_lgb_shrp, _ = _fit_lgb_pair(tr_shrp, recent, "target_sharpe", seed=int(latest_dt.year) + 100)

    # Compute cross-sectional percentile rank strictly on active tradable stocks (exclude ffill delisted/halted zombies!)
    recent["live_score_lgb"] = np.nan
    if bool(active_m.any()):
        recent.loc[active_m, "live_score_lgb"] = (
            0.25 * cs_rank_pct(pd.Series(p_lgb_clip, index=recent.index).loc[active_m])
            + 0.25 * cs_rank_pct(pd.Series(p_rid_clip, index=recent.index).loc[active_m])
            + 0.25 * cs_rank_pct(pd.Series(p_lgb_shrp, index=recent.index).loc[active_m])
            + 0.25 * cs_rank_pct(pd.Series(p_rid_shrp, index=recent.index).loc[active_m])
        )

    tr_sq = df.loc[base_tr & df["squeeze_label_15pct"].notna()]
    lgb_sq = lgb.LGBMClassifier(
        n_estimators=120, learning_rate=0.03, max_depth=3, num_leaves=7,
        min_child_samples=60, subsample=0.7, subsample_freq=1, colsample_bytree=0.6,
        reg_lambda=20.0, random_state=int(latest_dt.year), n_jobs=1, verbose=-1,
    )
    lgb_sq.fit(tr_sq[FEATURES].values, tr_sq["squeeze_label_15pct"].values.astype(int))
    recent["live_prob_squeeze"] = lgb_sq.predict_proba(recent[FEATURES].values)[:, 1]
    return recent, latest_dt


def main():
    from zoneinfo import ZoneInfo

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--as-of",
        default=datetime.datetime.now(ZoneInfo("Asia/Hong_Kong")).date().isoformat(),
        help="As-of date YYYY-MM-DD",
    )
    args = parser.parse_args()

    print("Loading Qlib binary dataset from:", QLIB_URI)
    df = load_from_qlib(as_of=args.as_of)
    print(f"Loaded {len(df):,} rows, {df['symbol'].nunique()} symbols ({df['date'].min().date()} to {df['date'].max().date()})")

    print("\nRunning Strict Rolling Walk-Forward Training (2021-2026 OOS)...")
    df, imp_df = fit_predict_walk_forward(df)

    # Overall OOS Rank IC table
    oos = df[(df["date"] >= "2021-01-01") & df["liquid"] & df["fwd_excess_20d"].notna()]
    ic_summary = {}
    for col, label in [
        ("pred_rule", "Rule Scorecard"),
        ("pred_ridge", "Ridge (Shortable Clipped)"),
        ("pred_lgb", "Shallow LightGBM (Shortable)"),
        ("pred_tab_v2", "V2 Tabular Dual-Target"),
    ]:
        daily_ic = oos.groupby("date").apply(
            lambda g, _c=col: spearmanr(g[_c], g["fwd_excess_20d"])[0] if g[_c].notna().sum() >= 10 else np.nan
        ).dropna()
        ic_summary[label] = {
            "mean_ic": round(daily_ic.mean(), 4),
            "icir": round(daily_ic.mean() / (daily_ic.std() + 1e-8), 3),
            "pos_ic_pct": round((daily_ic > 0).mean() * 100, 1),
        }

    print("\n=== Out-of-Sample Rank IC (2021-2026, 20D Excess Return) ===")
    for k, v in ic_summary.items():
        print(f"  {k:28s}: RankIC={v['mean_ic']:+.4f} | ICIR={v['icir']:+.3f} | PosIC={v['pos_ic_pct']:.1f}%")

    v2_kw = dict(
        top_k=DEFAULT_SHORT_K,
        long_mode="bench",
        max_ipo_days=YOUNG_IPO_MAX_DAYS,
        buffer_mult=HOLD_BUFFER_MULT,
        real_turnover=True,
    )
    configs = [
        ("Rule Scorecard (2800.HK Hedge)", "pred_rule", False, None, {**v2_kw, "borrow_fee_annual": 0.08}),
        ("V2 Tabular + 2800.HK Hedge (8% Fee)", "pred_tab_v2", False, None, {**v2_kw, "borrow_fee_annual": 0.08}),
        ("V2 Tabular + 2800.HK (12% Stress)", "pred_tab_v2", False, None, {**v2_kw, "borrow_fee_annual": 0.12}),
        ("Legacy: IPO Top-K L/S (No 2800.HK)", "pred_tab_v2", False, None, {"top_k": 10, "long_mode": "ipo_topk", "real_turnover": True}),
    ]

    summary_rows = []
    bt_tables = {}
    print("\n=== Realistic V2 20D Rebalance Backtest (2800.HK Hedge + Real Turnover + Borrow Fee) ===")
    for label, col, sq, flt, kw in configs:
        bt = run_rebalance_backtest(df, col, use_squeeze_guard=sq, sub_filter=flt, **kw)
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
            f"  {label:38s} | L/S Net: Ann={s_ls['ann_ret_pct']:+5.1f}% Sh={s_ls['sharpe']:+4.2f} DD={s_ls['max_dd_pct']:+5.1f}% Win={s_ls['win_rate_pct']:4.1f}% "
            f"| LongNet={s_long['ann_ret_pct']:+5.1f}% ShortNet={s_short['ann_ret_pct']:+5.1f}% | SqHit={sq_hit}%"
        )

    best_bt = bt_tables["V2 Tabular + 2800.HK Hedge (8% Fee)"]
    yearly = {}
    print("\n=== Year-by-Year OOS Breakdown: V2 Tabular + 2800.HK Hedge (8% Fee) ===")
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
        print(f"  {yr}: L/S Net={y_ls*100:+6.1f}% | Long(2800)={y_l*100:+6.1f}% | ShortNet={y_s*100:+6.1f}% | 2800.HK Bench={y_b*100:+6.1f}%")

    phase20_8 = eval_20_phases(df, "pred_tab_v2", **{**v2_kw, "borrow_fee_annual": 0.08})
    phase20_12 = eval_20_phases(df, "pred_tab_v2", **{**v2_kw, "borrow_fee_annual": 0.12})
    print(f"\n=== 20-Phase Stability (V2 Tabular): 8% Fee -> Ann={phase20_8.get('ann_ret_pct')}% Sh={phase20_8.get('sharpe')} (21-25: Ann={phase20_8.get('ann_2021_2025_pct')}% Sh={phase20_8.get('sharpe_2021_2025')}) ===")

    print("\n=== Top 12 LightGBM Feature Importances ===")
    print(imp_df[["mean_imp"]].head(12).to_string())

    # Generate live signals strictly aligned on latest_dt (export Top-30 young short candidates for IB SLB filtering)
    live, latest_dt = generate_live_signals(df)
    live_liq = live[
        (live["turnover_20d_hkd"] >= MIN_TURNOVER_HKD)
        & (live["days_since_ipo"] >= 20)
        & (live["is_stale_quote"] == 0)
    ].copy()
    live_short_cand = select_live_short_candidates(live_liq, "live_score_lgb", n=LIVE_SHORT_EXPORT_N)
    live_long_cand = live_liq.sort_values("live_score_lgb", ascending=False)
    live_food = live[live["is_food18"] == 1].sort_values("live_score_lgb")

    print(f"\n=== Live Signals as of {latest_dt.date()} : Food18 Universe ===")
    cols_show = ["symbol", "name", "close", "is_shortable", "days_to_unlock_6m", "live_score_lgb", "live_prob_squeeze", "ma_bear_align"]
    print(live_food[cols_show].to_string(index=False))

    # Save structured results atomically (keep CSV filenames compatible with cb-quant)
    from cn_data_hub import io as hub_io

    hub_io.write_csv_atomic(os.path.join(OUT_DIR, "backtest_lgb_all.csv"), bt_tables["V2 Tabular + 2800.HK Hedge (8% Fee)"], index=False)
    _, lgb_trades = run_rebalance_backtest(
        df,
        "pred_tab_v2",
        use_squeeze_guard=False,
        sub_filter=None,
        return_trades=True,
        **{**v2_kw, "borrow_fee_annual": 0.08},
    )
    hub_io.write_csv_atomic(os.path.join(OUT_DIR, "backtest_trades_lgb.csv"), lgb_trades, index=False)
    hub_io.write_csv_atomic(os.path.join(OUT_DIR, "backtest_lgb_squeezeguard_all.csv"), bt_tables["V2 Tabular + 2800.HK (12% Stress)"], index=False)
    hub_io.write_csv_atomic(os.path.join(OUT_DIR, "backtest_lgb_squeezeguard_consumer.csv"), bt_tables["Legacy: IPO Top-K L/S (No 2800.HK)"], index=False)
    hub_io.write_csv_atomic(os.path.join(OUT_DIR, "feature_importance.csv"), imp_df, index=True)
    hub_io.write_csv_atomic(os.path.join(OUT_DIR, "live_signals_food18.csv"), live_food, index=False)
    hub_io.write_csv_atomic(os.path.join(OUT_DIR, "live_top15_long.csv"), live_long_cand.head(15), index=False)
    hub_io.write_csv_atomic(os.path.join(OUT_DIR, "live_top15_short.csv"), live_short_cand, index=False)
    export_live_signals_all(live, OUT_DIR, filename="live_signals_all.csv", sort_col="live_score_lgb")

    summary_payload = {
        "strategy_version": "v2_2800_hedge",
        "latest_date": str(latest_dt.date()),
        "live_latest_date": str(latest_dt.date()),
        "ic_summary": ic_summary,
        "strategies": summary_rows,
        "yearly_best": yearly,
        "phase20_v2_8pct": phase20_8,
        "phase20_v2_12pct": phase20_12,
        "top_features": {k: round(float(v), 2) for k, v in imp_df["mean_imp"].head(15).items()},
    }
    hub_io.write_text_atomic(
        os.path.join(OUT_DIR, "summary.json"),
        json.dumps(summary_payload, ensure_ascii=False, indent=2, default=float) + "\n",
    )
    print("\nAll outputs saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
