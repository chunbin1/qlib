"""Qlib-aligned V3 Research & Strategy Suite for STAR Market (科创板).

Fixes both subtle simulator divergences identified during V2 calibration:
  1. Natural weight drift (Let Winners Run): only allocates freed cash to newly bought stocks
     (instead of daily forcing all held winners down to equal weight), matching Qlib's TopkDropoutStrategy.
  2. Exact `hold_thresh` semantics: only considers the bottom `n_drop` held stocks; if a stock
     is younger than `hold_thresh`, skip selling it rather than force-selling healthy older holdings.
  3. Exposure overlay (causal T-1 indicators -> T close target exposure) scales cleanly via cash buffer.

Covers 4 strategic tracks:
  Track 1: Model Upgrade Ablation (Baseline -> Tuned -> Dual20 -> Pure/Plus -> LambdaRank -> 20d Trend -> GRU/TR)
  Track 2: Retail High-Alpha Flagship (STAR full pool, Top20/Top30, low turnover, multi-model ensembles)
  Track 3: Institutional High-Liquidity Solutions (Top-50% & Top-30% liquid STAR stocks):
           - Mine-Sweeping Index Enhancement (drop worst 35-40% "crash zone" stocks, hold healthy pool)
           - Two-Stage Mine-Sweep + LambdaRank/20d-Trend Large-Cap Selection (Top30/Top50)
  Track 4: Causal Risk-Control Overlays & Real-World Stress Tests (Trend Regime, Vol-Target, Slippage 0/20/40bps)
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
OUT_JSON = REPO_ROOT / "outputs" / "star_market" / "star_market_v3_research.json"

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


def load_market_matrices() -> dict[str, Any]:
    raw = D.features(
        D.instruments("star_market"),
        ["$close", "$change", "$amount", "$volume"],
        start_time="2022-09-01",
        end_time="2026-11-30",
    ).swaplevel().sort_index()
    raw.columns = ["close", "change", "amount", "volume"]

    close_mat = raw["close"].unstack("instrument").sort_index()
    _ret_mat = raw["change"].unstack("instrument").sort_index()
    amt_mat = raw["amount"].unstack("instrument").sort_index()
    vol_mat = raw["volume"].unstack("instrument").sort_index()

    # CRITICAL: Always compute daily return from adjusted $close (NOT raw $change, which is
    # unadjusted on split/dividend ex-dates in cn_data_full!). Matches Qlib SimulatorExecutor.
    daily_ret = close_mat.pct_change(fill_method=None)
    stock_vol20 = daily_ret.rolling(20, min_periods=10).std() * np.sqrt(252)

    ew_ret_full = daily_ret.mean(axis=1).fillna(0.0)
    ew_nav_full = (1.0 + ew_ret_full).cumprod()
    ew_ma20 = ew_nav_full.rolling(20).mean()
    ew_ma60 = ew_nav_full.rolling(60).mean()
    ew_vol20 = ew_ret_full.rolling(20).std() * np.sqrt(252)

    stock_ma20 = close_mat.rolling(20, min_periods=15).mean()
    breadth20 = (close_mat > stock_ma20).sum(axis=1) / close_mat.notna().sum(axis=1).clip(lower=1)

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
    """Strictly causal exposure series: indicators from T-1 close applied to trade day T."""
    if mode == "full":
        return pd.Series(0.95, index=dates)  # Matches Qlib default risk_degree=0.95

    ew_nav = mkt["ew_nav"].shift(1).reindex(dates)
    ew_ma20 = mkt["ew_ma20"].shift(1).reindex(dates)
    ew_ma60 = mkt["ew_ma60"].shift(1).reindex(dates)
    ew_vol20 = mkt["ew_vol20"].shift(1).reindex(dates)
    _breadth20 = mkt["breadth20"].shift(1).reindex(dates)
    s50_nav = mkt["s50_nav"].shift(1).reindex(dates)
    s50_ma20 = mkt["s50_ma20"].shift(1).reindex(dates)
    s50_ma60 = mkt["s50_ma60"].shift(1).reindex(dates)

    if mode == "vol22":
        return (0.22 / ew_vol20.clip(lower=0.05)).clip(0.25, 0.95).fillna(0.95)
    if mode == "trend_ew":
        score = (ew_nav > ew_ma20).astype(float) + (ew_nav > ew_ma60).astype(float)
        return score.map({2.0: 0.95, 1.0: 0.55, 0.0: 0.20}).fillna(0.95)
    if mode == "trend_ew_zero":
        score = (ew_nav > ew_ma20).astype(float) + (ew_nav > ew_ma60).astype(float)
        return score.map({2.0: 0.95, 1.0: 0.50, 0.0: 0.00}).fillna(0.95)
    if mode == "trend_dual":
        # Both STAR EW and STAR 50 trend consensus (reduces whipsaw & handles large-cap divergence)
        s_ew = (ew_nav > ew_ma20).astype(float) + (ew_nav > ew_ma60).astype(float)
        s_50 = (s50_nav > s50_ma20).astype(float) + (s50_nav > s50_ma60).astype(float)
        tot = s_ew + s_50  # 0..4
        return tot.map({4.0: 0.95, 3.0: 0.80, 2.0: 0.55, 1.0: 0.25, 0.0: 0.05}).fillna(0.95)
    if mode == "trend_ew_vol24":
        score = (ew_nav > ew_ma20).astype(float) + (ew_nav > ew_ma60).astype(float)
        t_cap = score.map({2.0: 0.95, 1.0: 0.65, 0.0: 0.15}).fillna(0.95)
        v_cap = (0.24 / ew_vol20.clip(lower=0.05)).clip(0.20, 0.95).fillna(0.95)
        return np.minimum(t_cap, v_cap)
    raise ValueError(f"Unknown exposure mode: {mode}")


def simulate_qlib_aligned(
    signal: pd.Series,
    mkt: dict[str, Any],
    *,
    mode: str = "topk_dropout",  # "topk_dropout" | "buffer" | "mine_sweep_pool"
    topk: int = 20,
    n_drop: int = 2,
    buffer_rank: int = 60,
    hold_thresh: int = 1,
    rebalance_freq: int = 1,
    exposure_mode: str = "full",
    liq_quantile: float = 0.0,
    mine_filter_signal: pd.Series | None = None,
    mine_drop_pct: float = 0.0,
    top_trim_pct: float = 0.0,  # Optionally skip extreme top-X% reversal trap in large-cap pool
    weighting: str = "equal",  # "equal" | "inv_vol" (used for mine_sweep_pool & initial/new buys)
    open_cost: float = 0.00011,
    close_cost: float = 0.00061,
    slippage_one_way: float = 0.0,
    limit_threshold: float = 0.195,
) -> dict[str, Any]:
    """Qlib-aligned daily portfolio simulator with natural drift (Let Winners Run)."""
    sig_mat = signal.unstack("instrument").sort_index()
    dates = sig_mat.loc[OOS_START:OOS_END].index

    ret_mat = mkt["ret"].reindex(dates)
    vol_mat = mkt["volume"].reindex(dates)
    amt20_prev = mkt["amt"].rolling(20, min_periods=5).mean().shift(1).reindex(dates)
    svol_prev = mkt["stock_vol20"].shift(1).reindex(dates)

    # T-1 close signal executed at T close -> earns return on T+1
    sig_prev = sig_mat.shift(1).reindex(dates)
    mine_prev = (
        mine_filter_signal.unstack("instrument").sort_index().shift(1).reindex(dates)
        if mine_filter_signal is not None
        else None
    )
    exposure_s = build_exposure_series(mkt, dates, exposure_mode)

    holdings: dict[str, float] = {}  # sym -> weight of NAV
    hold_days: dict[str, int] = {}

    eff_open = open_cost + slippage_one_way
    eff_close = close_cost + slippage_one_way

    daily_gross = []
    daily_cost = []
    daily_turn = []
    daily_exp = []
    daily_npos = []

    first_valid_day = True

    for i, dt in enumerate(dates):
        # 1. Mark-to-market overnight/daily return
        r_row = ret_mat.loc[dt]
        gross_r = 0.0
        new_vals: dict[str, float] = {}
        cash = max(0.0, 1.0 - sum(holdings.values()))
        for sym, w in holdings.items():
            sr = r_row.get(sym, np.nan)
            if pd.isna(sr):
                sr = 0.0
            gross_r += w * sr
            new_vals[sym] = w * (1.0 + sr)
        nav = cash + sum(new_vals.values())
        if nav <= 1e-9:
            nav = 1e-9
        cur_w = {s: v / nav for s, v in new_vals.items()}
        cur_cash = cash / nav
        for s in list(hold_days.keys()):
            hold_days[s] += 1

        # 2. Tradability check at today's close
        v_row = vol_mat.loc[dt]
        can_buy = set()
        can_sell = set()
        for sym in r_row.index:
            sr = r_row.get(sym, np.nan)
            vv = v_row.get(sym, np.nan)
            if pd.isna(sr) or pd.isna(vv) or vv <= 0:
                continue
            if sr < limit_threshold:
                can_buy.add(sym)
            if sr > -limit_threshold:
                can_sell.add(sym)

        sig_row = sig_prev.loc[dt].dropna()
        cost_today = 0.0
        turn_today = 0.0

        is_rebal = first_valid_day or (i % rebalance_freq == 0)
        if not sig_row.empty and is_rebal:
            first_valid_day = False
            target_exp = float(exposure_s.loc[dt])

            # Build candidate pool (liquidity filter + mine-sweeper + optional top-trim)
            cand = sig_row.copy()
            if liq_quantile > 0.0:
                a_row = amt20_prev.loc[dt].reindex(cand.index).dropna()
                if len(a_row) > max(topk, 20):
                    cand = cand.loc[cand.index.intersection(a_row[a_row >= a_row.quantile(liq_quantile)].index)]

            if mine_prev is not None and mine_drop_pct > 0.0:
                m_row = mine_prev.loc[dt].reindex(cand.index).dropna()
                if len(m_row) > max(topk, 20):
                    cand = cand.loc[cand.index.intersection(m_row[m_row >= m_row.quantile(mine_drop_pct)].index)]

            if top_trim_pct > 0.0 and len(cand) > max(topk, 30):
                # Drop extreme top-X% reversal trap if requested
                hi = cand.quantile(1.0 - top_trim_pct)
                cand = cand[cand <= hi]

            ranked = cand.sort_values(ascending=False)
            buy_vol = 0.0
            sell_vol = 0.0
            next_w = dict(cur_w)

            if mode == "mine_sweep_pool":
                # Broad index-enhancement: hold ALL surviving healthy stocks (after mine_drop_pct & liq_quantile)
                # Rebalance cleanly toward target weights (equal or inv_vol)
                target_syms = list(ranked.index)
                target_w: dict[str, float] = {}
                if target_exp > 0 and target_syms:
                    if weighting == "inv_vol":
                        sv = svol_prev.loc[dt]
                        invs = {s: 1.0 / min(max(float(sv.get(s, 0.5)) if pd.notna(sv.get(s, np.nan)) else 0.5, 0.18), 1.5) for s in target_syms}
                        tot = sum(invs.values())
                        target_w = {s: target_exp * v / tot for s, v in invs.items()}
                    else:
                        w0 = target_exp / len(target_syms)
                        target_w = {s: w0 for s in target_syms}
                next_w = {}
                for sym in set(cur_w.keys()) | set(target_w.keys()):
                    cw = cur_w.get(sym, 0.0)
                    tw = target_w.get(sym, 0.0)
                    dw = tw - cw
                    if dw > 1e-4:
                        if sym in can_buy:
                            buy_vol += dw
                            next_w[sym] = tw
                            hold_days.setdefault(sym, 0)
                        elif cw > 1e-6:
                            next_w[sym] = cw
                    elif dw < -1e-4:
                        if sym in can_sell:
                            sell_vol += -dw
                            if tw > 1e-6:
                                next_w[sym] = tw
                            else:
                                hold_days.pop(sym, None)
                        elif cw > 1e-6:
                            next_w[sym] = cw
                    elif cw > 1e-6:
                        next_w[sym] = cw

            else:
                # Natural-drift stock selection (matches Qlib TopkDropoutStrategy!)
                cur_held = list(cur_w.keys())
                # If exposure target == 0, liquidate all tradable holdings
                if target_exp <= 1e-6:
                    for sym in list(next_w.keys()):
                        if sym in can_sell:
                            sell_vol += next_w.pop(sym)
                            hold_days.pop(sym, None)
                else:
                    # Determine sells & buys
                    if mode == "topk_dropout":
                        # Exact Qlib TopkDropoutStrategy logic
                        last_sorted = sig_row.reindex(cur_held).sort_values(ascending=False).index.tolist()
                        unheld_ranked = [s for s in ranked.index if s not in cur_w]
                        n_today = max(0, n_drop + topk - len(last_sorted))
                        today_cands = unheld_ranked[:n_today]
                        comb_idx = list(dict.fromkeys(last_sorted + today_cands))
                        comb_sorted = sig_row.reindex(comb_idx).sort_values(ascending=False).index.tolist()
                        bottom_set = set(comb_sorted[-n_drop:]) if n_drop > 0 else set()
                        # Stocks outside candidate pool (e.g., failed liquidity or mine filter) also eligible to drop
                        sell_candidates = [s for s in last_sorted if (s in bottom_set) or (s not in cand.index)]
                        # Strictly respect hold_thresh: skip young stocks without force-selling older healthy ones!
                        to_sell = [s for s in sell_candidates if hold_days.get(s, 0) >= hold_thresh and s in can_sell]
                        # Cap drops to n_drop unless kicked out by filter
                        n_buy_slots = max(0, len(to_sell) + topk - len(last_sorted))
                        to_buy = [s for s in today_cands[:n_buy_slots] if s in can_buy]
                    elif mode == "buffer":
                        rank_map = {s: idx + 1 for idx, s in enumerate(ranked.index)}
                        to_sell = [
                            s for s in cur_held
                            if hold_days.get(s, 0) >= hold_thresh
                            and s in can_sell
                            and rank_map.get(s, 999999) > buffer_rank
                        ]
                        need = max(0, topk - (len(cur_held) - len(to_sell)))
                        to_buy = [s for s in ranked.index if s not in cur_w and s in can_buy][:need]
                    else:
                        raise ValueError(f"Unknown mode: {mode}")

                    # Execute sells first (freeing cash)
                    freed_cash = cur_cash
                    for s in to_sell:
                        w_sold = next_w.pop(s, 0.0)
                        sell_vol += w_sold
                        freed_cash += w_sold * (1.0 - eff_close)
                        hold_days.pop(s, None)

                    # Trim excess equity exposure if exposure overlay demands lower total exposure
                    rem_exp = sum(next_w.values())
                    if rem_exp > target_exp + 0.05:
                        scale = target_exp / rem_exp
                        for s in list(next_w.keys()):
                            if s in can_sell:
                                cut = next_w[s] * (1.0 - scale)
                                next_w[s] -= cut
                                sell_vol += cut
                                freed_cash += cut * (1.0 - eff_close)

                    # Budget available for new buys respecting target_exp
                    rem_exp = sum(next_w.values())
                    buy_budget = max(0.0, min(freed_cash, target_exp - rem_exp))

                    if to_buy and buy_budget > 1e-4:
                        if weighting == "inv_vol":
                            sv = svol_prev.loc[dt]
                            invs = {s: 1.0 / min(max(float(sv.get(s, 0.5)) if pd.notna(sv.get(s, np.nan)) else 0.5, 0.18), 1.5) for s in to_buy}
                            tot = sum(invs.values())
                            for s in to_buy:
                                alloc = buy_budget * invs[s] / tot
                                next_w[s] = alloc
                                buy_vol += alloc
                                hold_days[s] = 0
                        else:
                            alloc = buy_budget / len(to_buy)
                            for s in to_buy:
                                next_w[s] = alloc
                                buy_vol += alloc
                                hold_days[s] = 0
                    elif (not to_buy) and (target_exp - rem_exp > 0.08) and next_w:
                        # Exposure increased (e.g. exiting bear regime) with existing holdings: scale up held positions
                        tradable_held = [s for s in next_w if s in can_buy]
                        if tradable_held:
                            add_each = buy_budget / len(tradable_held)
                            for s in tradable_held:
                                next_w[s] += add_each
                                buy_vol += add_each

            tot_w = sum(next_w.values())
            if tot_w > 1.0:
                next_w = {s: w / tot_w for s, w in next_w.items()}
            cost_today = buy_vol * eff_open + sell_vol * eff_close
            turn_today = buy_vol + sell_vol
            holdings = next_w
        else:
            # On non-rebalance days, still apply exposure reduction immediately if trend breaks down!
            if exposure_mode != "full" and holdings:
                target_exp = float(exposure_s.loc[dt])
                rem_exp = sum(cur_w.values())
                if rem_exp > target_exp + 0.10:
                    scale = target_exp / rem_exp
                    sell_vol = 0.0
                    next_w = dict(cur_w)
                    for s in list(next_w.keys()):
                        if s in can_sell:
                            cut = next_w[s] * (1.0 - scale)
                            next_w[s] -= cut
                            sell_vol += cut
                            if next_w[s] <= 1e-6:
                                next_w.pop(s, None)
                                hold_days.pop(s, None)
                    cost_today = sell_vol * eff_close
                    turn_today = sell_vol
                    holdings = next_w
                else:
                    holdings = cur_w
            else:
                holdings = cur_w

        daily_gross.append(gross_r)
        daily_cost.append(cost_today)
        daily_turn.append(turn_today)
        daily_exp.append(sum(holdings.values()))
        daily_npos.append(len(holdings))

    rep = pd.DataFrame(
        {
            "return": daily_gross,
            "cost": daily_cost,
            "turnover": daily_turn,
            "exposure": daily_exp,
            "n_pos": daily_npos,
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
            "avg_npos": float(sl["n_pos"].mean()),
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

    raw_models: dict[str, pd.Series] = {
        "base_tr_1d": pd.read_pickle(BASE_DIR / "pred_transformer.pkl").squeeze().sort_index(),
        "base_lgb_1d": pd.read_pickle(BASE_DIR / "pred_lightgbm.pkl").squeeze().sort_index(),
    }
    for p in sorted(V2_DIR.glob("pred_*.pkl")):
        raw_models[p.stem.replace("pred_", "")] = pd.read_pickle(p).squeeze().sort_index()
    print(f"[V3] Loaded {len(raw_models)} models: {list(raw_models.keys())}", flush=True)

    common_idx = raw_models["base_tr_1d"].index
    for s in raw_models.values():
        common_idx = common_idx.intersection(s.index)
    models = {k: v.loc[common_idx] for k, v in raw_models.items()}
    ranks = {k: cs_rank(v) for k, v in models.items()}
    zscores = {k: cs_zscore(v) for k, v in models.items()}

    # ---- Calibration Check against Qlib Official Engine ----
    base_rank50 = 0.5 * ranks["base_tr_1d"] + 0.5 * ranks["base_lgb_1d"]
    base_z70 = 0.7 * zscores["base_tr_1d"] + 0.3 * zscores["base_lgb_1d"]

    # Composite V3 signals
    has_lr_star = "lgb_star_lambdarank_5d" in ranks
    has_lr_liq = "lgb_liq50_lambdarank_5d" in ranks
    has_20d_pure = "lgb_dual20_pure_20d" in ranks
    has_20d_plus = "lgb_dual20_plus_20d" in ranks
    has_gru1 = "gru_1d" in ranks
    has_tr5 = "tr_5d" in ranks

    # Mine-sweeper ensemble (strongest Bot-30 crash detectors!)
    mine_parts = [ranks["lgb_dual20_pure_5d"], ranks["base_tr_1d"], ranks["lgb_star_plus_5d"]]
    if has_20d_pure:
        mine_parts.append(ranks["lgb_dual20_pure_20d"])
    if has_gru1:
        mine_parts.append(ranks["gru_1d"])
    mine_sweeper = sum(mine_parts) / len(mine_parts)

    # Retail high-alpha flagship ensemble (multi-horizon 5d + 20d + 1d, excludes failed LambdaRank!)
    retail_ens = 0.50 * ranks["lgb_star_plus_5d"] + 0.30 * ranks["lgb_dual20_plus_5d"] + 0.20 * ranks["lgb_dual20_pure_5d"]
    if has_20d_plus and has_20d_pure:
        retail_ens_lr = (
            0.40 * ranks["lgb_star_plus_5d"]
            + 0.30 * ranks["lgb_dual20_plus_20d"]
            + 0.15 * ranks["lgb_dual20_pure_20d"]
            + 0.15 * ranks["base_tr_1d"]
        )
    else:
        retail_ens_lr = retail_ens

    # Large-cap / high-liquidity institutional ensemble (size-neutral 20d trend + 5d pure + GRU)
    inst_parts = [ranks["lgb_dual20_pure_5d"], ranks["gru_5d"], ranks["base_lgb_1d"]]
    if has_20d_pure:
        inst_parts = [
            0.45 * ranks["lgb_dual20_pure_20d"],
            0.25 * ranks["lgb_dual20_pure_5d"],
            0.15 * ranks["gru_5d"],
            0.15 * ranks["base_tr_1d"],
        ]
        inst_ens = sum(inst_parts)
    else:
        inst_ens = sum(inst_parts) / len(inst_parts)

    experiments: list[tuple[str, str, pd.Series, dict[str, Any]]] = [
        # === 0. Calibration vs Qlib Official ===
        ("00_cal_base_r50_t50", "[校准] 基线 Rank50 Top50 (Qlib=+56.88%)", base_rank50, dict(mode="topk_dropout", topk=50, n_drop=5, hold_thresh=1)),
        ("01_cal_base_z70_t20h5", "[校准] 基线 Z70 Top20持5天 (Qlib=+42.77%)", base_z70, dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)),
        ("02_cal_star_plus_t20h5", "[校准] 科创增强5d Top20持5天 (Qlib=+154.18%)", models["lgb_star_plus_5d"], dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)),

        # === 1. Track A: Single New Models (Top20, Drop2, Hold5 - same rule as current flagship!) ===
        ("10_lgb_star_tuned_5d", "[单模] 科创调优5d (Top20·持5天)", models["lgb_star_tuned_5d"], dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)),
        ("11_lgb_dual20_pure_5d", "[单模] 双创纯净微观5d (Top20·持5天)", models["lgb_dual20_pure_5d"], dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)),
        ("12_lgb_dual20_plus_5d", "[单模] 双创增强微观5d (Top20·持5天)", models["lgb_dual20_plus_5d"], dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)),
        ("13_lgb_star_plus_5d", "[单模] 科创原生增强5d (Top20·持5天)", models["lgb_star_plus_5d"], dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)),
        ("14_gru_5d", "[单模] 科创GRU 5d (Top20·持5天)", models["gru_5d"], dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)),
    ]
    if has_lr_star:
        experiments.append(("15_lgb_star_lr_5d", "[单模] 科创LambdaRank 5d (Top20·持5天)", models["lgb_star_lambdarank_5d"], dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)))
    if has_lr_liq:
        experiments.append(("16_lgb_liq50_lr_5d", "[单模] 高流LambdaRank 5d (Top20·持5天)", models["lgb_liq50_lambdarank_5d"], dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)))
    if has_20d_pure:
        experiments.append(("17_lgb_dual20_pure_20d", "[单模] 双创纯净趋势20d (Top20·持5天)", models["lgb_dual20_pure_20d"], dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)))
    if has_20d_plus:
        experiments.append(("18_lgb_dual20_plus_20d", "[单模] 双创增强趋势20d (Top20·持5天)", models["lgb_dual20_plus_20d"], dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)))
    if has_gru1:
        experiments.append(("19_gru_1d", "[单模] 科创GRU 1d (Top20·持5天)", models["gru_1d"], dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)))
    if has_tr5:
        experiments.append(("19b_tr_5d", "[单模] 科创Transformer 5d (Top20·持5天)", models["tr_5d"], dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)))

    experiments.extend([
        # === 2. Track B: Retail High-Alpha Flagship (Ensembles + Low-Turnover + Causal Risk Control) ===
        ("20_retail_ens_t20h5", "[个人旗舰] 科创V3融合 (Top20·持5天·满仓)", retail_ens, dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)),
        ("21_retail_lr_t20h5", "[个人旗舰] 科创V3+LR融合 (Top20·持5天·满仓)", retail_ens_lr, dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)),
        ("22_retail_lr_t30h5", "[个人旗舰] 科创V3+LR融合 (Top30·持5天·满仓)", retail_ens_lr, dict(mode="topk_dropout", topk=30, n_drop=3, hold_thresh=5)),
        ("23_retail_lr_buf60_wk", "[个人低换手] 科创V3+LR (Top20·缓冲60·周频)", retail_ens_lr, dict(mode="buffer", topk=20, buffer_rank=60, hold_thresh=5, rebalance_freq=5)),
        ("24_retail_lr_2stage", "[个人两阶段] 排雷30%+科创增强5d (Top20·持5天)", ranks["lgb_star_plus_5d"], dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5, mine_filter_signal=mine_sweeper, mine_drop_pct=0.30)),
        ("25_retail_lr_t20h5_vol22", "[个人风控] 科创V3+LR Top20持5天 + 目标波控22%", retail_ens_lr, dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5, exposure_mode="vol22")),
        ("26_retail_lr_t20h5_trend", "[个人风控] 科创V3+LR Top20持5天 + 双均线趋势(95/55/20)", retail_ens_lr, dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5, exposure_mode="trend_ew")),
        ("27_retail_lr_t20h5_trend0", "[个人风控] 科创V3+LR Top20持5天 + 强趋势择时(95/50/0)", retail_ens_lr, dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5, exposure_mode="trend_ew_zero")),
        ("28_retail_lr_t20h5_tdual", "[个人风控] 科创V3+LR Top20持5天 + 双指趋势共识", retail_ens_lr, dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5, exposure_mode="trend_dual")),
        ("29_retail_lr_buf60_trend0", "[个人低换手+风控] V3+LR 周频缓冲60 + 强趋势择时", retail_ens_lr, dict(mode="buffer", topk=20, buffer_rank=60, hold_thresh=5, rebalance_freq=5, exposure_mode="trend_ew_zero")),

        # === 3. Track C: Institutional High-Liquidity (Top-50% >=80M & Top-30% >=150M) ===
        ("30_liq50_minesweep35_wk", "[大资金指增] 流动前50%·周频排雷35%等权持有", mine_sweeper, dict(mode="mine_sweep_pool", liq_quantile=0.50, mine_filter_signal=mine_sweeper, mine_drop_pct=0.35, rebalance_freq=5)),
        ("31_liq50_minesweep40_iv", "[大资金指增] 流动前50%·周频排雷40%逆波持有", mine_sweeper, dict(mode="mine_sweep_pool", liq_quantile=0.50, mine_filter_signal=mine_sweeper, mine_drop_pct=0.40, rebalance_freq=5, weighting="inv_vol")),
        ("32_liq30_minesweep40_iv", "[超大资金指增] 流动前30%·周频排雷40%逆波持有", mine_sweeper, dict(mode="mine_sweep_pool", liq_quantile=0.70, mine_filter_signal=mine_sweeper, mine_drop_pct=0.40, rebalance_freq=5, weighting="inv_vol")),
        ("33_liq50_ms40_trend0", "[大资金指增+风控] 流动前50%排雷40% + 强趋势择时", mine_sweeper, dict(mode="mine_sweep_pool", liq_quantile=0.50, mine_filter_signal=mine_sweeper, mine_drop_pct=0.40, rebalance_freq=5, weighting="inv_vol", exposure_mode="trend_ew_zero")),
        ("34_liq30_ms40_trend0", "[超大资金指增+风控] 流动前30%排雷40% + 强趋势择时", mine_sweeper, dict(mode="mine_sweep_pool", liq_quantile=0.70, mine_filter_signal=mine_sweeper, mine_drop_pct=0.40, rebalance_freq=5, weighting="inv_vol", exposure_mode="trend_ew_zero")),
        ("35_liq50_inst_t30h5", "[大资金精选] 流动前50%·排雷35%+机构趋势LR Top30", inst_ens, dict(mode="topk_dropout", topk=30, n_drop=3, hold_thresh=5, liq_quantile=0.50, mine_filter_signal=mine_sweeper, mine_drop_pct=0.35)),
        ("36_liq50_inst_t30_trend0", "[大资金精选+风控] 流动前50%·排雷35%+机构Top30+强趋势", inst_ens, dict(mode="topk_dropout", topk=30, n_drop=3, hold_thresh=5, liq_quantile=0.50, mine_filter_signal=mine_sweeper, mine_drop_pct=0.35, exposure_mode="trend_ew_zero")),
        ("37_liq50_retail_t30h5", "[大资金对照] 流动前50%·V3+LR Top30持5天", retail_ens_lr, dict(mode="topk_dropout", topk=30, n_drop=3, hold_thresh=5, liq_quantile=0.50)),
        ("38_liq50_trim15_t30h5", "[大资金去反转陷阱] 流动前50%·去顶15%排雷35% Top30", inst_ens, dict(mode="topk_dropout", topk=30, n_drop=3, hold_thresh=5, liq_quantile=0.50, mine_filter_signal=mine_sweeper, mine_drop_pct=0.35, top_trim_pct=0.15)),

        # === 4. Track D: Real-World Slippage Stress Tests (20bps & 40bps round-trip) ===
        ("40_retail_lr_t20h5_slip20", "[滑点千2] 个人旗舰 V3+LR Top20持5天(满仓)", retail_ens_lr, dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5, slippage_one_way=0.0010)),
        ("41_retail_lr_t20h5_slip40", "[滑点千4] 个人旗舰 V3+LR Top20持5天(满仓)", retail_ens_lr, dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5, slippage_one_way=0.0020)),
        ("42_retail_buf_t0_slip40", "[滑点千4] 个人低换手+风控 周频缓冲60+强趋势", retail_ens_lr, dict(mode="buffer", topk=20, buffer_rank=60, hold_thresh=5, rebalance_freq=5, exposure_mode="trend_ew_zero", slippage_one_way=0.0020)),
        ("43_liq50_ms40_t0_slip40", "[大资金+滑点千4] 流动前50%排雷40%+强趋势", mine_sweeper, dict(mode="mine_sweep_pool", liq_quantile=0.50, mine_filter_signal=mine_sweeper, mine_drop_pct=0.40, rebalance_freq=5, weighting="inv_vol", exposure_mode="trend_ew_zero", slippage_one_way=0.0020)),
    ])

    results: dict[str, Any] = {}
    hdr = f"{'Key':28s} | {'TotRet':>8s} | {'AnnRet':>7s} | {'Sharpe':>6s} | {'MDD':>7s} | {'Calm':>5s} | {'ExEW':>7s} {'IREW':>5s} | {'ExS50':>7s} {'IRS50':>5s} | {'Exp':>4s} | {'Pos':>4s} | {'Turn':>5s}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for key, name, sig, kwargs in experiments:
        res = simulate_qlib_aligned(sig, mkt, **kwargs)
        results[key] = {"name": name, "metrics": res}
        m = res["2023-2026"]
        print(
            f"{key:28s} | {m['tot_ret']*100:+7.2f}% | {m['ann_ret']*100:+6.2f}% | {m['sharpe']:6.2f} | "
            f"{m['mdd']*100:6.2f}% | {m['calmar']:5.2f} | {m['ann_excess_ew']*100:+6.2f}% {m['ir_ew']:+5.2f} | "
            f"{m['ann_excess_s50']*100:+6.2f}% {m['ir_s50']:+5.2f} | {m['avg_exp']*100:3.0f}% | {m['avg_npos']:4.0f} | {m['turnover']*100:4.1f}%",
            flush=True,
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "models_loaded": list(raw_models.keys()),
        "experiments": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[V3] Saved {len(results)} experiments to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
