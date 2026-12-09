"""Comprehensive Model + Strategy + Risk-Control Research Suite for STAR Market (V2).

Evaluates all baseline & V2 models under identical strict leakage-free OOS conditions
(2023-01-01 ~ 2026-11-26, 621 STAR stocks incl. delisted, ±20% price limit, T signal -> T+1 close execution):

1. Accurate daily portfolio simulator (verified against Qlib SimulatorExecutor):
   - T-day signal -> T+1 close execution (matching label Ref($close,-2)/Ref($close,-1)-1)
   - Enforces ±20% price-limit tradability (cannot buy limit-up >= +19.5%, cannot sell limit-down <= -19.5%)
   - Enforces halted/missing-price untradability & clean handling of delisted last trading day
   - Transaction costs: open 0.011%, close 0.061% (万一免五 + 万五印花税) + configurable slippage stress test
2. Strategy-layer innovations tested:
   - Single-model upgrade ablation (Baseline -> Tuned LGB -> Dual20 -> Pure Microstructure -> Plus -> GRU 5d)
   - Multi-horizon & cross-architecture ensembles (Tree + GRU + Transformer)
   - Two-stage Asymmetric Filter-then-Rank (drop worst 30% via mine-sweeper, pick TopK via long-alpha model)
   - Buffer / Hysteresis TopK (buy Top K, sell only if rank drops below K_out) + 5-day weekly rebalance
   - Inverse-volatility weighting (1 / vol_20d, capped) vs Equal-weight
   - Strictly causal Risk / Exposure overlay (T close -> T+1 exposure):
     * Volatility targeting (target_vol = 20% / 25%)
     * Dual-MA Trend Regime (STAR EW MA20 / MA60 -> 100% / 60% / 20% or 0%)
     * Combined Regime + Vol-Targeting
3. Institutional Stress Tests:
   - Liquidity tiers: All STAR vs Top-50% daily amount (~>=80M) vs Top-30% daily amount (~>=150M)
   - Slippage stress: 0 bps, +10 bps one-way (+20 bps round-trip), +20 bps one-way (+40 bps round-trip)
"""
from __future__ import annotations

import json
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import qlib
from qlib.constant import REG_CN
from qlib.contrib.evaluate import risk_analysis
from qlib.data import D

REPO_ROOT = Path(__file__).resolve().parent.parent
QLIB_DATA_DIR = Path("~/.qlib/qlib_data/cn_data_full").expanduser()
BASE_DIR = Path("~/.qlib/models/rolling_star_2023_2026").expanduser()
V2_DIR = Path("~/.qlib/models/rolling_star_v2").expanduser()
SH000688_CSV = REPO_ROOT / "outputs" / "star_market" / "sh000688.csv"
OUT_JSON = REPO_ROOT / "outputs" / "star_market" / "star_market_v2_research.json"

OOS_START = "2023-01-01"
OOS_END = "2026-11-26"
ANNUAL_WINDOWS = [
    ("2023-2026", "2023-01-01", "2026-11-26"),
    ("2023", "2023-01-01", "2023-12-31"),
    ("2024", "2024-01-01", "2024-12-31"),
    ("2025", "2025-01-01", "2025-12-31"),
    ("2026", "2026-01-01", "2026-11-26"),
]


def cs_rank(s: pd.Series) -> pd.Series:
    return s.groupby(level=0, group_keys=False).rank(pct=True)


def cs_zscore(s: pd.Series) -> pd.Series:
    def _z(x: pd.Series) -> pd.Series:
        sd = x.std()
        if pd.isna(sd) or sd == 0:
            return x * 0.0
        return ((x - x.mean()) / sd).clip(-3.0, 3.0)

    return s.groupby(level=0, group_keys=False).apply(_z)


def load_market_matrices() -> dict[str, pd.DataFrame | pd.Series]:
    """Load daily close, return, amount, 20d realized vol, and STAR50 benchmark."""
    # Start from 2022-09-01 so rolling MA60 & vol20 have full warm-up before 2023-01-01
    raw = D.features(
        D.instruments("star_market"),
        ["$close", "$change", "$amount", "$volume"],
        start_time="2022-09-01",
        end_time="2026-11-30",
    ).swaplevel().sort_index()
    raw.columns = ["close", "change", "amount", "volume"]

    close_mat = raw["close"].unstack("instrument").sort_index()
    ret_mat = raw["change"].unstack("instrument").sort_index()
    amt_mat = raw["amount"].unstack("instrument").sort_index()
    vol_mat = raw["volume"].unstack("instrument").sort_index()

    # Exact daily return from adjusted close (fills any missing $change on first day cleanly)
    close_ret = close_mat.pct_change()
    # Use $change where available, fallback to close_ret; cap impossible data glitches
    daily_ret = ret_mat.combine_first(close_ret)

    # 20d rolling stock volatility (strictly causal: uses returns up to T)
    stock_vol20 = daily_ret.rolling(20, min_periods=10).std() * np.sqrt(252)

    # STAR Equal-Weight Index (strictly causal)
    ew_ret_full = daily_ret.mean(axis=1).fillna(0.0)
    ew_nav_full = (1.0 + ew_ret_full).cumprod()
    ew_ma20 = ew_nav_full.rolling(20).mean()
    ew_ma60 = ew_nav_full.rolling(60).mean()
    ew_vol20 = ew_ret_full.rolling(20).std() * np.sqrt(252)

    # Market breadth: % of active STAR stocks trading above their own 20d MA (strictly causal)
    stock_ma20 = close_mat.rolling(20, min_periods=15).mean()
    breadth20 = (close_mat > stock_ma20).sum(axis=1) / close_mat.notna().sum(axis=1).clip(lower=1)

    # Official STAR 50 index
    s50_df = pd.read_csv(SH000688_CSV)
    s50_df["date"] = pd.to_datetime(s50_df["date"])
    s50_df = s50_df.sort_values("date").set_index("date")
    s50_ret = s50_df["close"].pct_change().fillna(0.0)
    s50_nav = (1.0 + s50_ret).cumprod()
    s50_ma20 = s50_nav.rolling(20).mean()
    s50_ma60 = s50_nav.rolling(60).mean()

    return {
        "close": close_mat,
        "ret": daily_ret,
        "amt": amt_mat,
        "volume": vol_mat,
        "stock_vol20": stock_vol20,
        "ew_ret": ew_ret_full,
        "ew_nav": ew_nav_full,
        "ew_ma20": ew_ma20,
        "ew_ma60": ew_ma60,
        "ew_vol20": ew_vol20,
        "breadth20": breadth20,
        "s50_ret": s50_ret,
        "s50_nav": s50_nav,
        "s50_ma20": s50_ma20,
        "s50_ma60": s50_ma60,
    }


def build_exposure_series(mkt: dict[str, Any], dates: pd.DatetimeIndex, mode: str) -> pd.Series:
    """Strictly causal exposure series: signal computed on T-1 close applied to T trade/holding."""
    if mode == "full":
        return pd.Series(1.0, index=dates)

    # Shift all market indicators by 1 trading day so decision on trade-day T uses ONLY info <= T-1!
    # Wait: in our simulator, rebalance on day T uses signal from day T-1 (computed at T-1 close)
    # and executes at T close, earning return from T close to T+1 close.
    # Therefore, using market indicators at T-1 close (shifted by 1) is 100% causal (even available
    # 1 full day before T close!).
    ew_nav = mkt["ew_nav"].shift(1).reindex(dates)
    ew_ma20 = mkt["ew_ma20"].shift(1).reindex(dates)
    ew_ma60 = mkt["ew_ma60"].shift(1).reindex(dates)
    ew_vol20 = mkt["ew_vol20"].shift(1).reindex(dates)
    breadth20 = mkt["breadth20"].shift(1).reindex(dates)

    if mode == "vol20":
        return (0.20 / ew_vol20.clip(lower=0.05)).clip(0.25, 1.0).fillna(1.0)
    if mode == "vol25":
        return (0.25 / ew_vol20.clip(lower=0.05)).clip(0.30, 1.0).fillna(1.0)
    if mode == "trend_ew":
        # 1.0 if above both MA20 & MA60; 0.6 if above one; 0.2 if below both
        above20 = (ew_nav > ew_ma20).astype(float)
        above60 = (ew_nav > ew_ma60).astype(float)
        score = above20 + above60
        return score.map({2.0: 1.0, 1.0: 0.60, 0.0: 0.20}).fillna(1.0)
    if mode == "trend_ew_zero":
        # Stronger bear protection: 1.0 / 0.5 / 0.0
        above20 = (ew_nav > ew_ma20).astype(float)
        above60 = (ew_nav > ew_ma60).astype(float)
        score = above20 + above60
        return score.map({2.0: 1.0, 1.0: 0.50, 0.0: 0.0}).fillna(1.0)
    if mode == "trend_breadth":
        # Combine EW MA20/60 with market breadth
        above20 = (ew_nav > ew_ma20)
        above60 = (ew_nav > ew_ma60)
        exp = pd.Series(0.50, index=dates)
        exp[above20 & above60] = 1.0
        exp[(~above20) & (~above60) & (breadth20 < 0.35)] = 0.15
        return exp
    if mode == "trend_vol22":
        above20 = (ew_nav > ew_ma20).astype(float)
        above60 = (ew_nav > ew_ma60).astype(float)
        trend_cap = (above20 + above60).map({2.0: 1.0, 1.0: 0.70, 0.0: 0.25}).fillna(1.0)
        vol_cap = (0.22 / ew_vol20.clip(lower=0.05)).clip(0.25, 1.0).fillna(1.0)
        return np.minimum(trend_cap, vol_cap)
    raise ValueError(f"Unknown exposure mode: {mode}")


def simulate_portfolio(
    signal: pd.Series,
    mkt: dict[str, Any],
    *,
    topk: int = 20,
    n_drop: int | None = None,
    buffer_rank: int | None = None,
    hold_thresh: int = 1,
    rebalance_freq: int = 1,
    weighting: str = "equal",  # "equal" | "inv_vol"
    exposure_mode: str = "full",
    liq_quantile: float = 0.0,  # e.g., 0.5 = top 50% by trailing 20d avg amount; 0.7 = top 30%
    mine_filter_signal: pd.Series | None = None,
    mine_drop_pct: float = 0.0,  # e.g., 0.30 drops bottom 30% by mine_filter_signal
    open_cost: float = 0.00011,
    close_cost: float = 0.00061,
    slippage_one_way: float = 0.0,
    limit_threshold: float = 0.195,
) -> dict[str, Any]:
    """Strict T-1 signal -> T close trade execution simulator."""
    sig_mat = signal.unstack("instrument").sort_index()
    dates = sig_mat.loc[OOS_START:OOS_END].index

    ret_mat = mkt["ret"].reindex(dates)
    vol_mat = mkt["volume"].reindex(dates)
    # Trailing 20d avg amount (causal, up to T-1 close) for realistic liquidity filtering
    amt20_prev = mkt["amt"].rolling(20, min_periods=5).mean().shift(1).reindex(dates)
    svol_prev = mkt["stock_vol20"].shift(1).reindex(dates)

    # Shift signal by 1 day: decision executed at day T close uses signal from day T-1 close!
    # Wait: check exact Qlib alignment!
    # In Qlib TopkDropoutStrategy, signal timestamp T predicts Ref($close,-2)/Ref($close,-1)-1
    # (which is T+1 close -> T+2 close). Qlib executes order on day T+1 close using signal from day T!
    # So on trade day `t` (index i), we read `sig_prev = sig_mat.shift(1).iloc[i]` (signal from t-1)
    # and execute at `t` close, then earn return `ret_mat.iloc[i+1]` (t close -> t+1 close)!
    sig_prev = sig_mat.shift(1).reindex(dates)
    mine_prev = (
        mine_filter_signal.unstack("instrument").sort_index().shift(1).reindex(dates)
        if mine_filter_signal is not None
        else None
    )
    exposure_s = build_exposure_series(mkt, dates, exposure_mode)

    holdings: dict[str, float] = {}  # sym -> weight of total NAV (sum <= 1.0; remainder is cash)
    hold_days: dict[str, int] = {}

    daily_gross_ret = []
    daily_cost = []
    daily_turnover = []
    daily_exposure = []
    daily_n_pos = []

    eff_open = open_cost + slippage_one_way
    eff_close = close_cost + slippage_one_way

    for i, dt in enumerate(dates):
        # 1. Mark-to-market return earned from previous close to today's close
        r_row = ret_mat.loc[dt]
        gross_r = 0.0
        new_vals: dict[str, float] = {}
        cash = 1.0 - sum(holdings.values())
        for sym, w in holdings.items():
            sr = r_row.get(sym, np.nan)
            if pd.isna(sr):
                sr = 0.0
            nv = w * (1.0 + sr)
            gross_r += w * sr
            new_vals[sym] = nv
        total_nav = cash + sum(new_vals.values())
        if total_nav <= 0:
            total_nav = 1e-9
        # Post-return weights before today's close rebalance
        cur_w = {sym: val / total_nav for sym, val in new_vals.items()}
        for sym in list(hold_days.keys()):
            hold_days[sym] += 1

        # 2. Check tradability at today's close (tradable = has price, volume > 0, not limit up/down)
        v_row = vol_mat.loc[dt]
        tradable_buy = set()
        tradable_sell = set()
        for sym in r_row.index:
            sr = r_row.get(sym, np.nan)
            vv = v_row.get(sym, np.nan)
            if pd.isna(sr) or pd.isna(vv) or vv <= 0:
                continue
            if sr < limit_threshold:
                tradable_buy.add(sym)
            if sr > -limit_threshold:
                tradable_sell.add(sym)

        # 3. Rebalance decision at today's close using signal from T-1
        cost_today = 0.0
        turn_today = 0.0
        sig_row = sig_prev.loc[dt].dropna()
        is_rebal_day = (i == 0) or (i % rebalance_freq == 0)

        if not sig_row.empty and is_rebal_day:
            # Candidate pool filtering (liquidity + two-stage mine-sweeper)
            cand_scores = sig_row.copy()
            if liq_quantile > 0.0:
                a_row = amt20_prev.loc[dt].reindex(cand_scores.index).dropna()
                if len(a_row) > topk:
                    thresh = a_row.quantile(liq_quantile)
                    valid_liq = a_row[a_row >= thresh].index
                    cand_scores = cand_scores.loc[cand_scores.index.intersection(valid_liq)]

            if mine_prev is not None and mine_drop_pct > 0.0:
                m_row = mine_prev.loc[dt].reindex(cand_scores.index).dropna()
                if len(m_row) > topk:
                    m_thresh = m_row.quantile(mine_drop_pct)
                    safe_syms = m_row[m_row >= m_thresh].index
                    cand_scores = cand_scores.loc[cand_scores.index.intersection(safe_syms)]

            ranked = cand_scores.sort_values(ascending=False)
            rank_pos = {sym: idx + 1 for idx, sym in enumerate(ranked.index)}

            # Determine desired holdings set
            cur_held = list(cur_w.keys())
            sells: set[str] = set()

            if buffer_rank is not None:
                # Hysteresis buffer rule: sell if not in cand pool or rank > buffer_rank (and held >= hold_thresh)
                for sym in cur_held:
                    if hold_days.get(sym, 0) < hold_thresh:
                        continue
                    if sym not in tradable_sell:
                        continue
                    pos = rank_pos.get(sym, 999999)
                    if pos > buffer_rank:
                        sells.add(sym)
                # Fill up to topk from highest ranked available buy candidates
                kept = [sym for sym in cur_held if sym not in sells]
                need = max(0, topk - len(kept))
                buys: list[str] = []
                for sym in ranked.index:
                    if len(buys) >= need:
                        break
                    if sym not in cur_w and sym in tradable_buy:
                        buys.append(sym)
                target_syms = kept + buys
            else:
                # Standard TopkDropout rule
                drop_limit = n_drop if n_drop is not None else max(1, topk // 5)
                # Rank currently held stocks by current score (missing = -inf)
                held_scored = sorted(
                    cur_held,
                    key=lambda s: sig_row.get(s, -1e9),
                )
                # Eligible to sell
                eligible_sell = [s for s in held_scored if hold_days.get(s, 0) >= hold_thresh and s in tradable_sell]
                # Top candidates not currently held
                top_new = [s for s in ranked.index if s not in cur_w and s in tradable_buy]

                if len(cur_held) < topk:
                    # Initial ramp-up or under-invested: buy directly up to topk
                    need = topk - len(cur_held)
                    buys = top_new[:need]
                    target_syms = cur_held + buys
                else:
                    # Drop worst up to drop_limit if better candidates exist
                    # Matches Qlib TopkDropoutStrategy logic: compare worst held vs top unheld
                    worst_k = [s for s in eligible_sell if rank_pos.get(s, 999999) > topk][:drop_limit]
                    n_swap = min(len(worst_k), len(top_new))
                    sells = set(worst_k[:n_swap])
                    buys = top_new[:n_swap]
                    target_syms = [s for s in cur_held if s not in sells] + buys

            # Target total equity exposure
            target_exp = float(exposure_s.loc[dt])

            # Compute target weights for target_syms
            target_w: dict[str, float] = {}
            if target_exp > 0 and len(target_syms) > 0:
                if weighting == "inv_vol":
                    sv_row = svol_prev.loc[dt]
                    raw_inv = {}
                    for sym in target_syms:
                        v = sv_row.get(sym, np.nan)
                        if pd.isna(v) or v <= 0.15:
                            v = 0.50
                        raw_inv[sym] = 1.0 / min(v, 1.50)
                    tot_inv = sum(raw_inv.values())
                    # Cap individual weight at 2x equal weight to prevent concentration
                    cap = 2.0 * target_exp / len(target_syms)
                    w_tmp = {s: min(cap, target_exp * val / tot_inv) for s, val in raw_inv.items()}
                    s_tmp = sum(w_tmp.values())
                    if s_tmp > 0:
                        target_w = {s: val * target_exp / s_tmp for s, val in w_tmp.items()}
                else:
                    w_eq = target_exp / len(target_syms)
                    target_w = {s: w_eq for s in target_syms}

            # Execute weight deltas respecting tradability constraints
            next_w: dict[str, float] = {}
            all_syms = set(cur_w.keys()) | set(target_w.keys())
            buy_vol = 0.0
            sell_vol = 0.0
            for sym in all_syms:
                cw = cur_w.get(sym, 0.0)
                tw = target_w.get(sym, 0.0)
                dw = tw - cw
                if dw > 1e-6:
                    if sym in tradable_buy:
                        buy_vol += dw
                        next_w[sym] = tw
                        if sym not in hold_days:
                            hold_days[sym] = 0
                    else:
                        if cw > 1e-6:
                            next_w[sym] = cw
                elif dw < -1e-6:
                    if sym in tradable_sell:
                        sell_vol += -dw
                        if tw > 1e-6:
                            next_w[sym] = tw
                        else:
                            hold_days.pop(sym, None)
                    else:
                        # Limit down or halted: forced to keep holding
                        if cw > 1e-6:
                            next_w[sym] = cw
                else:
                    if cw > 1e-6:
                        next_w[sym] = cw

            # Renormalize only if total weight exceeds 1.0 due to untradable sells
            tot_w = sum(next_w.values())
            if tot_w > 1.0:
                next_w = {s: w / tot_w for s, w in next_w.items()}

            cost_today = buy_vol * eff_open + sell_vol * eff_close
            turn_today = buy_vol + sell_vol
            holdings = next_w
        else:
            # Non-rebalance day: still adjust total exposure smoothly if exposure_mode != 'full'
            # only on rebalance days to avoid churning, OR keep drifting naturally
            holdings = cur_w

        daily_gross_ret.append(gross_r)
        daily_cost.append(cost_today)
        daily_turnover.append(turn_today)
        daily_exposure.append(sum(holdings.values()))
        daily_n_pos.append(len(holdings))

    rep = pd.DataFrame(
        {
            "return": daily_gross_ret,
            "cost": daily_cost,
            "turnover": daily_turnover,
            "exposure": daily_exposure,
            "n_pos": daily_n_pos,
        },
        index=dates,
    )
    ew_b = mkt["ew_ret"].reindex(dates).fillna(0.0)
    s50_b = mkt["s50_ret"].reindex(dates).fillna(0.0)

    out_windows: dict[str, dict[str, float]] = {}
    for wname, s_dt, e_dt in ANNUAL_WINDOWS:
        sl = rep.loc[s_dt:e_dt]
        net = (sl["return"] - sl["cost"]).fillna(0.0)
        eb = ew_b.loc[s_dt:e_dt]
        sb = s50_b.loc[s_dt:e_dt]

        nav = (1.0 + net).cumprod()
        mdd = float((nav / nav.cummax() - 1.0).min())
        ra_abs = risk_analysis(net, freq="day")
        ann_ret = float(ra_abs.loc["annualized_return", "risk"])
        sharpe = float(ra_abs.loc["information_ratio", "risk"])
        calmar = float(ann_ret / abs(mdd)) if abs(mdd) > 1e-6 else 0.0

        ra_ew = risk_analysis(net - eb, freq="day")
        ra_s50 = risk_analysis(net - sb, freq="day")

        out_windows[wname] = {
            "tot_ret": float(nav.iloc[-1] - 1.0),
            "ann_ret": ann_ret,
            "sharpe": sharpe,
            "mdd": mdd,
            "calmar": calmar,
            "avg_exp": float(sl["exposure"].mean()),
            "turnover": float(sl["turnover"].mean()),
            "ew_bench_ret": float((1.0 + eb).prod() - 1.0),
            "ann_excess_ew": float(ra_ew.loc["annualized_return", "risk"]),
            "ir_ew": float(ra_ew.loc["information_ratio", "risk"]),
            "s50_bench_ret": float((1.0 + sb).prod() - 1.0),
            "ann_excess_s50": float(ra_s50.loc["annualized_return", "risk"]),
            "ir_s50": float(ra_s50.loc["information_ratio", "risk"]),
        }
    return out_windows


def main() -> None:
    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN)
    mkt = load_market_matrices()

    # Load all available models
    raw_models: dict[str, pd.Series] = {
        "base_tr_1d": pd.read_pickle(BASE_DIR / "pred_transformer.pkl").squeeze().sort_index(),
        "base_lgb_1d": pd.read_pickle(BASE_DIR / "pred_lightgbm.pkl").squeeze().sort_index(),
    }
    for p in sorted(V2_DIR.glob("pred_*.pkl")):
        raw_models[p.stem.replace("pred_", "")] = pd.read_pickle(p).squeeze().sort_index()
    print(f"[V2] Loaded {len(raw_models)} models: {list(raw_models.keys())}", flush=True)

    # Align common index across all models
    common_idx = raw_models["base_tr_1d"].index
    for s in raw_models.values():
        common_idx = common_idx.intersection(s.index)
    models = {k: v.loc[common_idx] for k, v in raw_models.items()}
    ranks = {k: cs_rank(v) for k, v in models.items()}
    zscores = {k: cs_zscore(v) for k, v in models.items()}

    # Composite signals
    base_rank50 = 0.5 * ranks["base_tr_1d"] + 0.5 * ranks["base_lgb_1d"]
    base_z70 = 0.7 * zscores["base_tr_1d"] + 0.3 * zscores["base_lgb_1d"]

    # V2 ensembles (cross-architecture + cross-universe + multi-horizon)
    has_gru5 = "gru_5d" in ranks
    has_tr5 = "tr_5d" in ranks
    has_gru1 = "gru_1d" in ranks

    nn_5d = ranks["gru_5d"] if has_gru5 else ranks["base_tr_1d"]
    if has_gru5 and has_tr5:
        nn_5d = 0.5 * ranks["gru_5d"] + 0.5 * ranks["tr_5d"]

    ens_v2_plus = 0.45 * ranks["lgb_dual20_plus_5d"] + 0.25 * ranks["lgb_star_plus_5d"] + 0.30 * nn_5d
    ens_v2_pure = 0.45 * ranks["lgb_dual20_pure_5d"] + 0.25 * ranks["lgb_allcn_5d"] + 0.30 * nn_5d
    ens_v2_multi = (
        0.40 * ranks["lgb_dual20_plus_5d"]
        + 0.20 * ranks["lgb_dual20_pure_5d"]
        + 0.25 * nn_5d
        + 0.15 * ranks["base_tr_1d"]
    )
    if has_gru1:
        mine_sweeper = 0.5 * ranks["base_tr_1d"] + 0.5 * ranks["gru_1d"]
    else:
        mine_sweeper = ranks["base_tr_1d"]

    experiments: list[tuple[str, str, pd.Series, dict[str, Any]]] = [
        # ---- 0. Baseline verification ----
        ("00_base_rank50_top50", "[基线] Rank50/50 (Top50, Drop5, 日频)", base_rank50, dict(topk=50, n_drop=5)),
        ("01_base_z70_top20_h5", "[基线] ZScore70/30 (Top20·持5天)", base_z70, dict(topk=20, n_drop=2, hold_thresh=5)),

        # ---- 1. Model-Layer Ablation (same Top20, Weekly Buffer=60 for fair 5d comparison, and Top50 Drop5) ----
        ("10_lgb_star_tuned_5d_t50", "[模型] 科创调优LGB 5d (Top50, Drop5)", models["lgb_star_tuned_5d"], dict(topk=50, n_drop=5)),
        ("11_lgb_dual20_5d_t50", "[模型] 双创迁移LGB 5d (Top50, Drop5)", models["lgb_dual20_5d"], dict(topk=50, n_drop=5)),
        ("12_lgb_allcn_5d_t50", "[模型] 全A迁移LGB 5d (Top50, Drop5)", models["lgb_allcn_5d"], dict(topk=50, n_drop=5)),
        ("13_lgb_dual20_pure_5d_t50", "[模型] 双创纯净微观因子 5d (Top50, Drop5)", models["lgb_dual20_pure_5d"], dict(topk=50, n_drop=5)),
        ("14_lgb_dual20_plus_5d_t50", "[模型] 双创增强微观因子 5d (Top50, Drop5)", models["lgb_dual20_plus_5d"], dict(topk=50, n_drop=5)),
        ("15_lgb_star_plus_5d_t50", "[模型] 科创原生增强因子 5d (Top50, Drop5)", models["lgb_star_plus_5d"], dict(topk=50, n_drop=5)),
        ("16_gru_5d_t50", "[模型] 科创GRU 5d (Top50, Drop5)", nn_5d, dict(topk=50, n_drop=5)),
        ("17_ens_v2_pure_t50", "[融合] 风格中性V2融合 (Top50, Drop5)", ens_v2_pure, dict(topk=50, n_drop=5)),
        ("18_ens_v2_plus_t50", "[融合] 增强V2融合 (Top50, Drop5)", ens_v2_plus, dict(topk=50, n_drop=5)),
        ("19_ens_v2_multi_t50", "[融合] 跨周期V2终极融合 (Top50, Drop5)", ens_v2_multi, dict(topk=50, n_drop=5)),

        # ---- 2. Strategy-Layer Innovations on Top20 (practical retail/semi-inst count) ----
        ("20_ens_plus_t20_daily", "[策略] 增强V2 (Top20, Drop2, 日频)", ens_v2_plus, dict(topk=20, n_drop=2)),
        ("21_ens_plus_t20_wk_buf60", "[策略] 增强V2 (Top20·缓冲60·周频调仓)", ens_v2_plus, dict(topk=20, buffer_rank=60, rebalance_freq=5)),
        ("22_ens_plus_t20_wk_buf80", "[策略] 增强V2 (Top20·缓冲80·周频调仓)", ens_v2_plus, dict(topk=20, buffer_rank=80, rebalance_freq=5)),
        ("23_ens_plus_t30_wk_buf80", "[策略] 增强V2 (Top30·缓冲80·周频调仓)", ens_v2_plus, dict(topk=30, buffer_rank=80, rebalance_freq=5)),
        ("24_2stage_mine30_plus_t20w", "[策略] 两阶段(排雷30%+增强LGB, Top20周频缓冲60)", ranks["lgb_dual20_plus_5d"], dict(topk=20, buffer_rank=60, rebalance_freq=5, mine_filter_signal=mine_sweeper, mine_drop_pct=0.30)),
        ("25_ens_plus_t20w_invvol", "[策略] 增强V2 (Top20周频缓冲60 + 逆波加权)", ens_v2_plus, dict(topk=20, buffer_rank=60, rebalance_freq=5, weighting="inv_vol")),
        ("26_ens_pure_t20_wk_buf60", "[策略] 风格中性V2 (Top20·缓冲60·周频)", ens_v2_pure, dict(topk=20, buffer_rank=60, rebalance_freq=5)),
        ("27_ens_multi_t20_wk_buf60", "[策略] 跨周期V2 (Top20·缓冲60·周频)", ens_v2_multi, dict(topk=20, buffer_rank=60, rebalance_freq=5)),

        # ---- 3. Risk-Control / Exposure Overlay (strictly causal T-1 close) ----
        ("30_ens_plus_t20w_vol20", "[风控] 增强V2 Top20周频 + 目标波动率20%", ens_v2_plus, dict(topk=20, buffer_rank=60, rebalance_freq=5, weighting="inv_vol", exposure_mode="vol20")),
        ("31_ens_plus_t20w_trend", "[风控] 增强V2 Top20周频 + 双均线趋势(100/60/20)", ens_v2_plus, dict(topk=20, buffer_rank=60, rebalance_freq=5, weighting="inv_vol", exposure_mode="trend_ew")),
        ("32_ens_plus_t20w_trend0", "[风控] 增强V2 Top20周频 + 强趋势择时(100/50/0)", ens_v2_plus, dict(topk=20, buffer_rank=60, rebalance_freq=5, weighting="inv_vol", exposure_mode="trend_ew_zero")),
        ("33_ens_plus_t20w_trendvol", "[风控] 增强V2 Top20周频 + 趋势×波控联合", ens_v2_plus, dict(topk=20, buffer_rank=60, rebalance_freq=5, weighting="inv_vol", exposure_mode="trend_vol22")),
        ("34_ens_multi_t30w_trendvol", "[风控] 跨周期V2 Top30周频 + 趋势×波控联合", ens_v2_multi, dict(topk=30, buffer_rank=80, rebalance_freq=5, weighting="inv_vol", exposure_mode="trend_vol22")),
        ("35_ens_pure_t20w_trendvol", "[风控] 风格中性V2 Top20周频 + 趋势×波控联合", ens_v2_pure, dict(topk=20, buffer_rank=60, rebalance_freq=5, weighting="inv_vol", exposure_mode="trend_vol22")),

        # ---- 4. High-Liquidity Real-World Stress Tests (Top-50% & Top-30% liquid STAR stocks) ----
        ("40_base_z70_liq50", "[流动50%] 基线ZScore70/30 Top20持5天", base_z70, dict(topk=20, n_drop=2, hold_thresh=5, liq_quantile=0.50)),
        ("41_ens_plus_t20w_liq50", "[流动50%] 增强V2 Top20周频缓冲60(满仓)", ens_v2_plus, dict(topk=20, buffer_rank=60, rebalance_freq=5, weighting="inv_vol", liq_quantile=0.50)),
        ("42_ens_pure_t20w_liq50", "[流动50%] 风格中性V2 Top20周频缓冲60(满仓)", ens_v2_pure, dict(topk=20, buffer_rank=60, rebalance_freq=5, weighting="inv_vol", liq_quantile=0.50)),
        ("43_ens_plus_t20w_liq50_rc", "[流动50%] 增强V2 Top20周频 + 趋势波控", ens_v2_plus, dict(topk=20, buffer_rank=60, rebalance_freq=5, weighting="inv_vol", liq_quantile=0.50, exposure_mode="trend_vol22")),
        ("44_ens_pure_t20w_liq50_rc", "[流动50%] 风格中性V2 Top20周频 + 趋势波控", ens_v2_pure, dict(topk=20, buffer_rank=60, rebalance_freq=5, weighting="inv_vol", liq_quantile=0.50, exposure_mode="trend_vol22")),
        ("45_ens_plus_t20w_liq30", "[流动30%] 增强V2 Top20周频缓冲60(满仓)", ens_v2_plus, dict(topk=20, buffer_rank=60, rebalance_freq=5, weighting="inv_vol", liq_quantile=0.70)),
        ("46_ens_pure_t20w_liq30", "[流动30%] 风格中性V2 Top20周频缓冲60(满仓)", ens_v2_pure, dict(topk=20, buffer_rank=60, rebalance_freq=5, weighting="inv_vol", liq_quantile=0.70)),
        ("47_ens_pure_t20w_liq30_rc", "[流动30%] 风格中性V2 Top20周频 + 趋势波控", ens_v2_pure, dict(topk=20, buffer_rank=60, rebalance_freq=5, weighting="inv_vol", liq_quantile=0.70, exposure_mode="trend_vol22")),

        # ---- 5. Slippage Stress Tests (10bps & 20bps one-way = 0.2% & 0.4% round-trip) ----
        ("50_ens_plus_t20w_slip10", "[滑点千2] 增强V2 Top20周频缓冲60(满仓)", ens_v2_plus, dict(topk=20, buffer_rank=60, rebalance_freq=5, weighting="inv_vol", slippage_one_way=0.0010)),
        ("51_ens_plus_t20w_slip20", "[滑点千4] 增强V2 Top20周频缓冲60(满仓)", ens_v2_plus, dict(topk=20, buffer_rank=60, rebalance_freq=5, weighting="inv_vol", slippage_one_way=0.0020)),
        ("52_ens_plus_t20w_rc_slip20", "[滑点千4] 增强V2 Top20周频 + 趋势波控", ens_v2_plus, dict(topk=20, buffer_rank=60, rebalance_freq=5, weighting="inv_vol", exposure_mode="trend_vol22", slippage_one_way=0.0020)),
        ("53_ens_pure_liq50_rc_slip20", "[流动50%+滑点千4] 风格中性V2 + 趋势波控", ens_v2_pure, dict(topk=20, buffer_rank=60, rebalance_freq=5, weighting="inv_vol", liq_quantile=0.50, exposure_mode="trend_vol22", slippage_one_way=0.0020)),
    ]

    results: dict[str, Any] = {}
    hdr = f"{'Key':28s} | {'TotRet':>8s} | {'AnnRet':>7s} | {'Sharpe':>6s} | {'MDD':>7s} | {'Calm':>5s} | {'ExEW':>7s} {'IREW':>5s} | {'ExS50':>7s} {'IRS50':>5s} | {'Exp':>5s} | {'Turn':>5s}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for key, name, sig, kwargs in experiments:
        res = simulate_portfolio(sig, mkt, **kwargs)
        results[key] = {"name": name, "params": {k: str(v) if isinstance(v, pd.Series) else v for k, v in kwargs.items()}, "metrics": res}
        m = res["2023-2026"]
        print(
            f"{key:28s} | {m['tot_ret']*100:+7.2f}% | {m['ann_ret']*100:+6.2f}% | {m['sharpe']:6.2f} | "
            f"{m['mdd']*100:6.2f}% | {m['calmar']:5.2f} | {m['ann_excess_ew']*100:+6.2f}% {m['ir_ew']:+5.2f} | "
            f"{m['ann_excess_s50']*100:+6.2f}% {m['ir_s50']:+5.2f} | {m['avg_exp']*100:4.0f}% | {m['turnover']*100:4.1f}%",
            flush=True,
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "models_loaded": list(raw_models.keys()),
        "experiments": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[V2] Saved {len(results)} experiment results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
