"""Shared Exact RMB Integer-Lot Execution Primitives, Metrics & Anti-Leakage Self-Tests for `t0_multi`."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def calc_lot_buy_qty(
    budget: float,
    unit_raw_px_with_slip: float,
    lot_size: int,
    buy_comm_rate: float = 0.00011,
    min_comm: float = 5.0,
    is_star: bool = False,
) -> tuple[int, float, float]:
    """Compute maximum affordable integer-lot quantity `(qty, notional, commission)` strictly <= `budget`."""
    if budget <= 1e-6 or not (math.isfinite(unit_raw_px_with_slip) and unit_raw_px_with_slip > 0.0):
        return 0, 0.0, 0.0
    # Upper bound before commission
    max_units = int(math.floor(budget / unit_raw_px_with_slip))
    if is_star:
        if max_units < 200:
            return 0, 0.0, 0.0
        qty = max_units
        while qty >= 200:
            notl = float(qty) * unit_raw_px_with_slip
            comm = max(min_comm, notl * buy_comm_rate)
            if notl + comm <= budget + 1e-9:
                return qty, notl, comm
            qty -= 1
        return 0, 0.0, 0.0

    if max_units < lot_size:
        return 0, 0.0, 0.0
    qty = (max_units // lot_size) * lot_size
    while qty >= lot_size:
        notl = float(qty) * unit_raw_px_with_slip
        comm = max(min_comm, notl * buy_comm_rate)
        if notl + comm <= budget + 1e-9:
            return qty, notl, comm
        qty -= lot_size
    return 0, 0.0, 0.0


def calc_lot_sell_qty(desired_raw_sell: float, cur_raw_qty: float, lot_size: int, is_star: bool = False) -> int:
    """Round desired partial trim to valid exchange sell lot without leaving an odd-lot stub."""
    cur_int = int(round(cur_raw_qty))
    if desired_raw_sell <= 0 or cur_int <= 0:
        return 0
    if is_star:
        q = min(cur_int, int(math.floor(desired_raw_sell)))
        if q <= 0:
            return 0
        rem = cur_int - q
        if 0 < rem < 200:
            return cur_int
        return q
    q = min(cur_int, (int(math.floor(desired_raw_sell)) // lot_size) * lot_size)
    if q <= 0:
        return 0
    rem = cur_int - q
    if 0 < rem < lot_size:
        return cur_int
    return q


def compute_perf_metrics(
    nav_s: pd.Series,
    turn_s: pd.Series | None = None,
    exp_s: pd.Series | None = None,
    start: str | None = None,
    end: str | None = None,
    rf_annual: float = 0.0,
) -> dict[str, Any]:
    """Compute standardized IS/OOS/Full performance metrics (CAGR, Sharpe, Sortino, MaxDD, Calmar, Annual Turnover)."""
    s = nav_s.dropna().sort_index()
    if start is not None:
        # Include 1 anchor bar immediately prior to `start` so day-1 return inside [start, end] is captured!
        prev_idx = s.index[s.index < pd.Timestamp(start)]
        if len(prev_idx) > 0:
            anchor = prev_idx[-1]
            s = s.loc[(s.index >= anchor) & (s.index <= pd.Timestamp(end or "2099-12-31"))]
        else:
            s = s.loc[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end or "2099-12-31"))]
    elif end is not None:
        s = s.loc[s.index <= pd.Timestamp(end)]

    if len(s) < 2:
        return {
            "total_ret_pct": 0.0,
            "cagr_pct": 0.0,
            "vol_pct": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_dd_pct": 0.0,
            "calmar": 0.0,
            "ann_turnover_x": 0.0,
            "avg_exposure_pct": 0.0,
            "n_days": int(len(s)),
        }

    s_norm = s / float(s.iloc[0])
    rets = s_norm.pct_change().iloc[1:].fillna(0.0)
    n_days = len(rets)
    years = n_days / 252.0
    tot_ret = float(s_norm.iloc[-1] - 1.0)
    cagr = float(s_norm.iloc[-1] ** (1.0 / years) - 1.0) if (years > 0 and s_norm.iloc[-1] > 0) else -1.0

    vol = float(rets.std(ddof=0) * math.sqrt(252.0))
    rf_d = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    ex_rets = rets - rf_d
    sharpe = float((ex_rets.mean() * 252.0) / vol) if vol > 1e-12 else 0.0
    dn = ex_rets[ex_rets < 0.0]
    dn_vol = float(math.sqrt(float((dn * dn).mean()) * 252.0)) if len(dn) > 0 else 0.0
    sortino = float((ex_rets.mean() * 252.0) / dn_vol) if dn_vol > 1e-12 else 0.0

    run_max = s_norm.cummax()
    dd = s_norm / run_max - 1.0
    mdd = float(dd.min())
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-12 else 0.0

    mask_win = rets.index
    ann_turn = float(turn_s.reindex(mask_win).fillna(0.0).mean() * 252.0) if turn_s is not None else 0.0
    avg_exp = float(exp_s.reindex(mask_win).fillna(0.0).mean() * 100.0) if exp_s is not None else 0.0

    return {
        "total_ret_pct": round(tot_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "vol_pct": round(vol * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_dd_pct": round(mdd * 100.0, 2),
        "calmar": round(calmar, 3),
        "ann_turnover_x": round(ann_turn, 2),
        "avg_exposure_pct": round(avg_exp, 1),
        "n_days": int(n_days),
    }


def compute_yearly_breakdown(
    nav_s: pd.Series,
    turn_s: pd.Series | None = None,
    exp_s: pd.Series | None = None,
    years: tuple[int, ...] = (2020, 2021, 2022, 2023, 2024, 2025, 2026),
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for y in years:
        m = compute_perf_metrics(nav_s, turn_s, exp_s, start=f"{y}-01-01", end=f"{y}-12-31")
        if m["n_days"] > 0:
            out[str(y)] = m
    return out
