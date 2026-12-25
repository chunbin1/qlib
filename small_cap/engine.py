"""Realistic A-share micro-cap / small-cap backtest engine.

Strictly causal execution:
  - Signal & weights computed from close of day T (no look-ahead).
  - Executed on close of day T+1 (or optional T+1 open sensitivity test).
  - Natural weight drift ('Let Winners Run') between rebalance days.
  - Hard tradability locks:
      * Cannot BUY suspended (amount <= 0 or NaN) or limit-up stocks on T+1.
      * Cannot SELL suspended or limit-down stocks on T+1 (locked until tradable).
      * Strictly causal delisting settlement after `max_consec_halted_days` (default 45)
        consecutive halted trading days (zero look-ahead on final valid bar).
  - Supports daily risk-overlay target_exposure (e.g. 95%/50%/0%) and optional
    defensive rotation into CSI300 ETF proxy (SH000300) when micro-cap exposure < 1.0.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CACHE_DIR = Path("/Users/lee/.qlib/qlib_data/cn_data_full/small_cap_cache")
PANELS_DIR = CACHE_DIR / "panels"


@dataclass
class PanelStore:
    cal: pd.DatetimeIndex
    codes: list[str]
    raw_open: pd.DataFrame
    raw_close: pd.DataFrame
    raw_high: pd.DataFrame
    raw_low: pd.DataFrame
    adj_close: pd.DataFrame
    adj_ret: pd.DataFrame
    vol_shares: pd.DataFrame
    turn_pct: pd.DataFrame
    amount_yuan: pd.DataFrame
    float_shares: pd.DataFrame
    circ_mv: pd.DataFrame
    is_st: pd.DataFrame
    limit_up: pd.DataFrame
    limit_down: pd.DataFrame
    listed_days: pd.DataFrame
    pit_bps: pd.DataFrame
    pit_roe: pd.DataFrame
    pit_ann_rev: pd.DataFrame
    pit_ann_np: pd.DataFrame
    pit_fin_risk: pd.DataFrame
    pit_has_fin: pd.DataFrame
    benchmarks: pd.DataFrame


def load_panels(cache_dir: Path | str | None = None) -> PanelStore:
    cdir = Path(cache_dir).expanduser() if cache_dir is not None else CACHE_DIR
    pdir = cdir / "panels"
    adj_close = pd.read_parquet(pdir / "adj_close.parquet")
    adj_ret = adj_close.pct_change(fill_method=None)
    bench_raw = pd.read_parquet(cdir / "benchmarks.parquet")
    bench_raw["date"] = pd.to_datetime(bench_raw["date"])
    bench_piv = bench_raw.pivot(index="date", columns="code", values="close").reindex(adj_close.index).ffill()
    return PanelStore(
        cal=adj_close.index,
        codes=list(adj_close.columns),
        raw_open=pd.read_parquet(pdir / "raw_open.parquet"),
        raw_close=pd.read_parquet(pdir / "raw_close.parquet"),
        raw_high=pd.read_parquet(pdir / "raw_high.parquet"),
        raw_low=pd.read_parquet(pdir / "raw_low.parquet"),
        adj_close=adj_close,
        adj_ret=adj_ret,
        vol_shares=pd.read_parquet(pdir / "vol_shares.parquet"),
        turn_pct=pd.read_parquet(pdir / "turn_pct.parquet"),
        amount_yuan=pd.read_parquet(pdir / "amount_yuan.parquet"),
        float_shares=pd.read_parquet(pdir / "float_shares.parquet"),
        circ_mv=pd.read_parquet(pdir / "circ_mv.parquet"),
        is_st=pd.read_parquet(pdir / "is_st.parquet"),
        limit_up=pd.read_parquet(pdir / "limit_up.parquet"),
        limit_down=pd.read_parquet(pdir / "limit_down.parquet"),
        listed_days=pd.read_parquet(pdir / "listed_days.parquet"),
        pit_bps=pd.read_parquet(pdir / "pit_bps.parquet"),
        pit_roe=pd.read_parquet(pdir / "pit_roe.parquet"),
        pit_ann_rev=pd.read_parquet(pdir / "pit_ann_rev.parquet"),
        pit_ann_np=pd.read_parquet(pdir / "pit_ann_np.parquet"),
        pit_fin_risk=pd.read_parquet(pdir / "pit_fin_risk.parquet"),
        pit_has_fin=pd.read_parquet(pdir / "pit_has_fin.parquet"),
        benchmarks=bench_piv,
    )


def compute_metrics(
    nav: pd.Series,
    turnover: pd.Series | None = None,
    exposure: pd.Series | None = None,
    start: str | None = None,
    end: str | None = None,
) -> dict[str, Any]:
    s = nav.copy()
    if start:
        s = s[s.index >= pd.Timestamp(start)]
    if end:
        s = s[s.index <= pd.Timestamp(end)]
    s = s / s.iloc[0]
    n_days = len(s)
    daily_ret = s.pct_change().fillna(0.0)
    total_ret = float(s.iloc[-1] - 1.0)
    cagr_252 = float((1.0 + total_ret) ** (252.0 / max(n_days - 1, 1)) - 1.0)
    cal_days = max((s.index[-1] - s.index[0]).days, 1)
    cagr_cal = float((1.0 + total_ret) ** (365.25 / cal_days) - 1.0)
    vol = float(daily_ret.std() * np.sqrt(252.0))
    sharpe = float((daily_ret.mean() * 252.0) / vol) if vol > 1e-12 else 0.0
    roll_max = s.cummax()
    dd = s / roll_max - 1.0
    mdd = float(dd.min())
    calmar = float(cagr_252 / abs(mdd)) if mdd < -1e-9 else 0.0
    win_rate = float((daily_ret > 0).mean())

    # Calendar year returns
    ann_rets: dict[str, float] = {}
    for yr, grp in s.groupby(s.index.year):
        if len(grp) < 5:
            continue
        prev_idx = s.index.get_loc(grp.index[0]) - 1
        base = float(s.iloc[prev_idx]) if prev_idx >= 0 else float(grp.iloc[0])
        ann_rets[str(yr)] = round(float(grp.iloc[-1] / base - 1.0) * 100.0, 2)

    # Specific stress windows: Jan-Feb 2024 Quant-Quake & Apr 2024 New-Nine-Articles
    def window_ret(d0: str, d1: str) -> float | None:
        sub = s[(s.index >= pd.Timestamp(d0)) & (s.index <= pd.Timestamp(d1))]
        if len(sub) < 2:
            return None
        prev_i = s.index.get_loc(sub.index[0]) - 1
        base = float(s.iloc[prev_i]) if prev_i >= 0 else float(sub.iloc[0])
        return round(float(sub.iloc[-1] / base - 1.0) * 100.0, 2)

    out: dict[str, Any] = {
        "total_ret_pct": round(total_ret * 100.0, 2),
        "cagr_252_pct": round(cagr_252 * 100.0, 2),
        "cagr_cal_pct": round(cagr_cal * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "calmar": round(calmar, 2),
        "win_rate_pct": round(win_rate * 100.0, 2),
        "n_days": n_days,
        "annual_returns_pct": ann_rets,
        "quake_2024_jf_pct": window_ret("2024-01-02", "2024-02-08"),
        "apr_2024_pct": window_ret("2024-04-01", "2024-04-30"),
    }
    if turnover is not None:
        t_sub = turnover.reindex(s.index).fillna(0.0)
        out["ann_turnover"] = round(float(t_sub.mean() * 252.0), 2)
    if exposure is not None:
        e_sub = exposure.reindex(s.index).fillna(0.0)
        out["avg_exposure_pct"] = round(float(e_sub.mean() * 100.0), 1)
    return out


def run_backtest(
    panels: PanelStore,
    target_weights: pd.DataFrame,
    start_date: str = "2020-01-02",
    end_date: str = "2026-11-26",
    slip_rt_bps: float = 30.0,
    delist_haircut: float = 0.0,
    defensive_weights: pd.Series | None = None,
    defensive_ret: pd.Series | None = None,
    defensive_cost: float = 0.0005,
    max_consec_halted_days: int = 45,
) -> dict[str, Any]:
    """Simulate causal T-close -> T+1-close portfolio with limit-up/down & suspension locks.

    Args:
        target_weights: DataFrame (index=cal, columns=codes) of desired portfolio weights
            computed strictly from information available at close of day T.
            Note: target_weights on day T are executed at close of day T+1!
        slip_rt_bps: round-trip slippage in bps (split half buy / half sell).
        delist_haircut: optional extra loss (e.g. 0.20) when a held stock is settled after
            being consecutively halted for `max_consec_halted_days` trading days.
        defensive_weights: optional Series of weight in defensive ETF (e.g. CSI300) computed on day T.
        defensive_ret: optional daily return Series of defensive ETF.
        max_consec_halted_days: strictly causal consecutive halted trading days before settling
            a held position as delisted (default 45; zero look-ahead scanning of future bars).
    """
    cal = panels.cal
    codes = panels.codes

    # Signal shift: target computed at close of T executes at close of T+1
    exec_target = target_weights.shift(1).reindex(index=cal, columns=codes).fillna(0.0)
    exec_def = (
        defensive_weights.shift(1).reindex(cal).fillna(0.0)
        if defensive_weights is not None
        else pd.Series(0.0, index=cal)
    )

    mask = (cal >= pd.Timestamp(start_date)) & (cal <= pd.Timestamp(end_date))
    dates = cal[mask]
    start_i = cal.get_loc(dates[0])
    end_i = cal.get_loc(dates[-1])

    adj_ret_np = panels.adj_ret.values
    amt_np = panels.amount_yuan.values
    lim_up_np = panels.limit_up.values
    lim_dn_np = panels.limit_down.values
    adj_close_np = panels.adj_close.values
    tgt_np = exec_target.values
    def_tgt_np = exec_def.values
    def_ret_np = defensive_ret.reindex(cal).fillna(0.0).values if defensive_ret is not None else np.zeros(len(cal))

    halted_thresh = max(1, int(max_consec_halted_days))

    slip_oneway = (slip_rt_bps / 10000.0) * 0.5
    buy_fee = 0.00011 + slip_oneway
    sell_fee = 0.00061 + slip_oneway

    n_stocks = len(codes)
    w_hold = np.zeros(n_stocks, dtype=np.float64)
    w_def = 0.0
    nav = 1.0

    # Strictly causal consecutive-halted counter (warmed up strictly before start_i)
    has_seen_valid = np.zeros(n_stocks, dtype=bool)
    consec_halted = np.zeros(n_stocks, dtype=np.int32)
    for t_pre in range(start_i):
        trad_pre = np.isfinite(adj_close_np[t_pre]) & (adj_close_np[t_pre] > 0) & np.isfinite(amt_np[t_pre]) & (amt_np[t_pre] > 0)
        has_seen_valid |= trad_pre
        consec_halted = np.where(trad_pre, 0, np.where(has_seen_valid, consec_halted + 1, 0))

    nav_arr = np.ones(end_i - start_i + 1, dtype=np.float64)
    turn_arr = np.zeros(end_i - start_i + 1, dtype=np.float64)
    exp_arr = np.zeros(end_i - start_i + 1, dtype=np.float64)

    for k, t in enumerate(range(start_i, end_i + 1)):
        # 1. Mark-to-market drift from t-1 close to t close
        if k > 0:
            r_stock = adj_ret_np[t]
            r_stock = np.where(np.isfinite(r_stock), r_stock, 0.0)
            stock_pnl = float(np.dot(w_hold, r_stock))
            def_pnl = w_def * float(def_ret_np[t])
            nav = nav * (1.0 + stock_pnl + def_pnl)

            # Update drifted weights
            gross = 1.0 + stock_pnl + def_pnl
            if gross > 1e-12:
                w_hold = w_hold * (1.0 + r_stock) / gross
                w_def = w_def * (1.0 + float(def_ret_np[t])) / gross

        tradable = np.isfinite(amt_np[t]) & (amt_np[t] > 0) & np.isfinite(adj_close_np[t]) & (adj_close_np[t] > 0)
        has_seen_valid |= tradable
        consec_halted = np.where(tradable, 0, np.where(has_seen_valid, consec_halted + 1, 0))

        # 2. Strictly causal delisting settlement after >= max_consec_halted_days consecutive halted days
        delist_cost = 0.0
        held_idx = np.where(w_hold > 1e-8)[0]
        for j in held_idx:
            if consec_halted[j] >= halted_thresh:
                delist_cost += w_hold[j] * (sell_fee + delist_haircut)
                w_hold[j] = 0.0

        # 3. Execute target rebalance at close of day t with A-share tradability locks (no future last_valid_idx peek!)
        w_tgt = tgt_np[t]
        can_buy = tradable & (~lim_up_np[t])
        can_sell = tradable & (~lim_dn_np[t])

        # Compute locked positions (cannot sell today)
        locked_sell = (w_hold > 1e-8) & (w_tgt < w_hold - 1e-8) & (~can_sell)
        w_next = w_hold.copy()

        # Process sells that CAN execute
        sell_mask = (w_hold > 1e-8) & (w_tgt < w_hold - 1e-8) & can_sell
        w_next[sell_mask] = w_tgt[sell_mask]

        # Compute available cash budget for buys (respecting locked positions)
        total_tgt_exp = float(np.sum(w_tgt))
        locked_weight = float(np.sum(w_next[locked_sell]))
        keep_weight = float(np.sum(w_next[~((w_tgt > w_hold + 1e-8) & can_buy)]))
        # Budget left for buys
        buy_candidates = (w_tgt > w_hold + 1e-8) & can_buy
        desired_buy_add = float(np.sum(w_tgt[buy_candidates] - w_hold[buy_candidates]))
        max_add = max(0.0, min(1.0 - keep_weight, total_tgt_exp - keep_weight))
        if desired_buy_add > 1e-9 and max_add > 1e-9:
            scale = min(1.0, max_add / desired_buy_add)
            w_next[buy_candidates] = w_hold[buy_candidates] + scale * (w_tgt[buy_candidates] - w_hold[buy_candidates])

        dw = w_next - w_hold
        buy_val = float(np.sum(np.maximum(dw, 0.0)))
        sell_val = float(np.sum(np.maximum(-dw, 0.0)))

        # Defensive ETF rebalance (within remaining cash budget)
        cur_stock_exp = float(np.sum(w_next))
        w_def_next = min(float(def_tgt_np[t]), max(0.0, 1.0 - cur_stock_exp))
        def_turn = abs(w_def_next - w_def)

        cost = buy_val * buy_fee + sell_val * sell_fee + delist_cost + def_turn * defensive_cost
        nav = nav * (1.0 - cost)
        w_hold = w_next
        w_def = w_def_next

        nav_arr[k] = nav
        turn_arr[k] = 0.5 * (buy_val + sell_val + def_turn)
        exp_arr[k] = cur_stock_exp + w_def

    nav_s = pd.Series(nav_arr, index=dates)
    turn_s = pd.Series(turn_arr, index=dates)
    exp_s = pd.Series(exp_arr, index=dates)

    return {
        "nav": nav_s,
        "turnover": turn_s,
        "exposure": exp_s,
        "metrics_full": compute_metrics(nav_s, turn_s, exp_s),
        "metrics_2023_2026": compute_metrics(nav_s, turn_s, exp_s, start="2023-01-03", end=end_date),
    }
