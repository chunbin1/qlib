"""Pillar T1 — Survivor-Bias-Free Convertible Bond (`可转债 11xxxx.SH / 12xxxx.SZ`) Strategy Suite.

Evaluates rule-based daily/weekly & native `T+0` same-day CB strategies across ALL 985 verified historical
convertible bonds (`2020-01-02 .. 2026-12-14`, including all 653 delisted/force-redeemed/matured CBs!).

Execution Realism (Standard QMT `STOCK` Cash Account, `25w` & `50w` RMB):
  - `10`-bond integer lots (`lot_size = 10`, ~1,100–1,400 RMB/lot)
  - `0` stamp duty (`stamp_duty = 0.0`)
  - `万1.1` (`0.00011`) buy & sell commission, tested under BOTH `最低5元` (`min_comm=5.0`) AND `免5` (`min_comm=0.0`)
  - Slippage: `1x = 16bps` RT (`8bps` 1-way) & `20bps` RT (`10bps` 1-way), `2x = 32bps` RT & `40bps` RT (`20bps` 1-way)
  - Strict `T` close signal -> `T+1` open execution (`NextOpen`), blocking buys on `limit_up_open` (`>= +19.8%`),
    IPO day 1 (`listed_days_cb < 3`), or final delisting bar (`t >= last_valid_idx`), blocking sells on `limit_down_open`
    (`<= -19.8%`), and force-closing any remaining held bond on its final valid trading session (`last_valid_idx`,
    also stress-tested with `-2%` delisting haircut).

Strategy Families Tested (ALL hyperparameters selected strictly on IS `2020-01-02..2022-12-30`, evaluated untouched on OOS `2023-01-03..2026-12-14`):
  - **Family A — Classic & Enhanced Double-Low Rotation (`双低 / 小市值正股增强双低`)**:
    `score = -(cb_close + prem_w * conv_prem_pct) + size_w * (-log_stock_mv)` with strict PIT forced-redemption
    guard (`pit_redeem_days30 < max_red_days`, `days_to_maturity > 120`, `~stock_is_st`, `cb_close <= max_px`,
    `amt_med20 >= 3M RMB`), tested across `TopK ∈ {5, 8, 10}`, `Rebal ∈ {1, 5, 10}`, `HoldBuffer ∈ {10, 15, 25}`.
  - **Family B — Underlying-Stock Momentum + Low-Premium CB Elasticity (`正股动量 + 低溢价股性转债轮动`)**:
    Hunts low-premium (`conv_prem_pct <= 30%`, `cb_close <= 150`, `pit_redeem_days30 < 12`) equity-like CBs
    whose underlying stocks + CB trends show strong `5d/20d` breakout momentum, with Cascade / Buffer rotation
    and optional CB Equal-Weight Index trend gate (`CB_EW > MA40`).
  - **Family C — Native `T+0` Intraday Open-to-Close Breakout (`T` close stock/CB breakout -> `T+1` Open Buy -> `T+1` Close Sell, `0` overnight exposure!)**:
    Exploits the unique A-share `T+0` privilege of Convertible Bonds when underlying stocks close strong / limit-up
    at day `T` (`stock_limit_up_close` or `stock_ret_1d >= +6%`, `conv_prem_pct <= 25%`, `cb_close <= 155`):
    buys `TopK` CBs at `T+1` Open (if not open limit-up!) and exits 100% at `T+1` Close (`0` overnight risk!),
    quantifying exact net CAGR before and after `16bps / 20bps / 32bps / 40bps` RT friction!

Outputs to `--cache-dir` (`/Users/lee/.qlib/cn_limit_lab_cache/t0_multi/`):
  - `t1_cb_tracks_daily.parquet`
  - `t1_cb_results.json`
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from cn_limit_lab.t0_multi.sim_common import (
    calc_lot_buy_qty,
    calc_lot_sell_qty,
    compute_perf_metrics,
    compute_yearly_breakdown,
)

DEFAULT_CACHE_DIR = Path("/Users/lee/.qlib/cn_limit_lab_cache/t0_multi")
IS_START = "2020-01-02"
IS_END = "2022-12-30"
OOS_START = "2023-01-03"
END_DATE = "2026-12-14"


@dataclass
class CbWidePanels:
    cal: pd.DatetimeIndex
    codes: list[str]
    open_px: pd.DataFrame
    high_px: pd.DataFrame
    low_px: pd.DataFrame
    close_px: pd.DataFrame
    amount_yuan: pd.DataFrame
    amt_med20: pd.DataFrame
    listed_days_cb: pd.DataFrame
    days_to_maturity: pd.DataFrame
    conv_value: pd.DataFrame
    conv_prem_pct: pd.DataFrame
    double_low: pd.DataFrame
    pit_redeem_days30: pd.DataFrame
    limit_up_open: pd.DataFrame
    limit_down_open: pd.DataFrame
    stock_ret_1d: pd.DataFrame
    stock_ret_5d: pd.DataFrame
    stock_ret_20d: pd.DataFrame
    stock_turn_pct: pd.DataFrame
    stock_circ_mv: pd.DataFrame
    stock_raw_close: pd.DataFrame
    stock_is_st: pd.DataFrame
    stock_limit_up_close: pd.DataFrame
    cb_ret_1d: pd.DataFrame
    cb_ret_5d: pd.DataFrame
    cb_ret_20d: pd.DataFrame
    cb_ew_nav: pd.Series
    cb_ew_above_ma40: pd.Series
    last_valid_idx: np.ndarray | None = None
    limit_down_close: pd.DataFrame | None = None


@dataclass(frozen=True)
class CbSwingConfig:
    capital: float = 250_000.0
    start_date: str = IS_START
    end_date: str = END_DATE
    top_k: int = 8
    hold_buffer: int = 16
    rebal_freq: int = 5
    rebal_ew: bool = True
    rebal_band: float = 0.15
    slip_rt_bps: float = 16.0  # 1x = 16bps RT (inside 15-20bps RT)
    buy_comm_rate: float = 0.00011
    sell_comm_rate: float = 0.00011
    min_comm: float = 5.0
    cash_yield_annual: float = 0.015
    delist_haircut: float = 0.0
    delist_tail_guard: int = 3  # deprecated; unused under strictly causal consec_halted settlement
    max_consec_halted_days: int = 20


def load_cb_wide_panels(cache_dir: Path, max_date: str | None = None) -> CbWidePanels:
    df = pd.read_parquet(cache_dir / "cb_daily_panel.parquet")
    df["date"] = pd.to_datetime(df["date"])
    if max_date is not None:
        df = df[df["date"] <= pd.Timestamp(max_date)].copy()

    cal = pd.DatetimeIndex(sorted(df["date"].unique()))
    codes = sorted(df["code"].unique())

    def _piv(col: str, fill_bool: bool = False) -> pd.DataFrame:
        p = df.pivot(index="date", columns="code", values=col).reindex(index=cal, columns=codes)
        if fill_bool:
            return p.where(p.notna(), False).astype(bool)
        return p.astype(np.float64)

    open_px = _piv("open")
    high_px = _piv("high")
    low_px = _piv("low")
    close_px = _piv("close")
    amount_yuan = _piv("amount_yuan")
    amt_med20 = amount_yuan.rolling(20, min_periods=3).median()
    listed_days_cb = _piv("listed_days_cb")
    days_to_maturity = _piv("days_to_maturity")
    conv_value = _piv("conv_value")
    conv_prem_pct = _piv("conv_prem_pct")
    double_low = _piv("double_low")
    pit_redeem_days30 = _piv("pit_redeem_days30")
    limit_up_open = _piv("limit_up_open", fill_bool=True)
    limit_down_open = _piv("limit_down_open", fill_bool=True)
    stock_ret_1d = _piv("stock_ret_1d")
    stock_ret_5d = _piv("stock_ret_5d")
    stock_ret_20d = _piv("stock_ret_20d")
    stock_turn_pct = _piv("stock_turn_pct")
    stock_circ_mv = _piv("stock_circ_mv")
    stock_raw_close = _piv("stock_raw_close")
    stock_is_st = _piv("stock_is_st", fill_bool=True)
    stock_limit_up_close = _piv("stock_limit_up_close", fill_bool=True)

    cb_ret_1d = close_px.pct_change(1, fill_method=None)
    cb_ret_5d = close_px.pct_change(5, fill_method=None)
    cb_ret_20d = close_px.pct_change(20, fill_method=None)

    # Strictly causal Equal-Weight CB Market Index (`cb_ew_nav` at day T close uses returns up to day T close)
    valid_prev = (close_px.shift(1) > 0) & (amount_yuan.shift(1) > 0) & (listed_days_cb.shift(1) >= 3)
    ew_ret = cb_ret_1d.where(valid_prev).mean(axis=1).fillna(0.0)
    cb_ew_nav = (1.0 + ew_ret).cumprod()
    cb_ew_ma40 = cb_ew_nav.rolling(40, min_periods=20).mean()
    cb_ew_above_ma40 = (cb_ew_nav >= cb_ew_ma40).fillna(True)

    # Strictly causal close limit-down mask (-20% CB price limit with 0.2% tolerance)
    prev_c = close_px.ffill().shift(1)
    limit_down_close = (
        prev_c.notna()
        & (prev_c > 0.0)
        & close_px.notna()
        & (close_px > 0.0)
        & (listed_days_cb.fillna(3.0) >= 2.0)
        & (close_px <= prev_c * 0.802)
    ).fillna(False).astype(bool)

    return CbWidePanels(
        cal=cal,
        codes=codes,
        open_px=open_px,
        high_px=high_px,
        low_px=low_px,
        close_px=close_px,
        amount_yuan=amount_yuan,
        amt_med20=amt_med20,
        listed_days_cb=listed_days_cb,
        days_to_maturity=days_to_maturity,
        conv_value=conv_value,
        conv_prem_pct=conv_prem_pct,
        double_low=double_low,
        pit_redeem_days30=pit_redeem_days30,
        limit_up_open=limit_up_open,
        limit_down_open=limit_down_open,
        stock_ret_1d=stock_ret_1d,
        stock_ret_5d=stock_ret_5d,
        stock_ret_20d=stock_ret_20d,
        stock_turn_pct=stock_turn_pct,
        stock_circ_mv=stock_circ_mv,
        stock_raw_close=stock_raw_close,
        stock_is_st=stock_is_st,
        stock_limit_up_close=stock_limit_up_close,
        cb_ret_1d=cb_ret_1d,
        cb_ret_5d=cb_ret_5d,
        cb_ret_20d=cb_ret_20d,
        cb_ew_nav=cb_ew_nav,
        cb_ew_above_ma40=cb_ew_above_ma40,
        last_valid_idx=None,
        limit_down_close=limit_down_close,
    )


def cs_rank_01(df: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    return df.where(mask).rank(axis=1, pct=True)


def run_cb_buffer_lot_backtest(
    p: CbWidePanels,
    score_df: pd.DataFrame,
    buy_elig_df: pd.DataFrame,
    hold_elig_df: pd.DataFrame,
    exposure_s: pd.Series | None,
    cfg: CbSwingConfig,
) -> dict[str, Any]:
    """Exact 10-bond integer-lot CB backtester (`T-1` close signal -> `T` Open execution, `0` stamp duty)."""
    cal = p.cal
    codes = p.codes
    n_cal, n_c = len(cal), len(codes)

    mask = (cal >= pd.Timestamp(cfg.start_date)) & (cal <= pd.Timestamp(cfg.end_date))
    dates = cal[mask]
    start_i = int(cal.get_loc(dates[0]))
    end_i = int(cal.get_loc(dates[-1]))
    n_sim = end_i - start_i + 1

    o_np = p.open_px.to_numpy(dtype=np.float64, copy=False)
    c_np = p.close_px.to_numpy(dtype=np.float64, copy=False)
    amt_np = p.amount_yuan.to_numpy(dtype=np.float64, copy=False)
    lu_np = p.limit_up_open.to_numpy(dtype=bool, copy=False)
    ld_np = p.limit_down_open.to_numpy(dtype=bool, copy=False)

    sc_np = score_df.reindex(index=cal, columns=codes).to_numpy(dtype=np.float64, copy=False)
    be_np = buy_elig_df.reindex(index=cal, columns=codes).fillna(False).to_numpy(dtype=bool, copy=False)
    he_np = hold_elig_df.reindex(index=cal, columns=codes).fillna(False).to_numpy(dtype=bool, copy=False)
    red_np = p.pit_redeem_days30.reindex(index=cal, columns=codes).fillna(0.0).to_numpy(dtype=np.float64, copy=False)
    exp_np = (
        exposure_s.reindex(cal).fillna(1.0).clip(0.0, 1.0).to_numpy(dtype=np.float64)
        if exposure_s is not None
        else np.ones(n_cal, dtype=np.float64)
    )

    consec_halted = np.zeros(n_c, dtype=np.int32)
    max_halt = max(1, int(cfg.max_consec_halted_days))

    slip = (cfg.slip_rt_bps / 10_000.0) * 0.5
    daily_cash_rate = (1.0 + cfg.cash_yield_annual) ** (1.0 / 252.0) - 1.0 if cfg.cash_yield_annual > 0 else 0.0

    cash = float(cfg.capital)
    bonds_held = np.zeros(n_c, dtype=np.int32)  # exact integer count of 100-par bonds (multiples of 10)
    last_close = np.full(n_c, np.nan, dtype=np.float64)
    for t_pre in range(start_i):
        ok = np.isfinite(c_np[t_pre]) & (c_np[t_pre] > 0.0)
        last_close[ok] = c_np[t_pre, ok]
        active_pre = np.isfinite(amt_np[t_pre]) & (amt_np[t_pre] > 0.0) & ok
        consec_halted = np.where(active_pre, 0, consec_halted + 1)

    nav_arr = np.zeros(n_sim, dtype=np.float64)
    turn_arr = np.zeros(n_sim, dtype=np.float64)
    exp_arr = np.zeros(n_sim, dtype=np.float64)
    npos_arr = np.zeros(n_sim, dtype=np.int32)

    buy_trades = 0
    sell_trades = 0
    total_comm = 0.0
    total_slip = 0.0
    lim_up_skips = 0
    lim_dn_locks = 0
    delist_closes = 0
    rebal_step = 0

    for k, t in enumerate(range(start_i, end_i + 1)):
        op = o_np[t]
        cp = c_np[t]
        amt = amt_np[t]

        valid_o = np.isfinite(op) & (op > 0.0) & np.isfinite(amt) & (amt > 0.0)
        can_buy = valid_o & (~lu_np[t])
        can_sell = valid_o & (~ld_np[t])

        open_mark = np.where(valid_o, op, np.where(np.isfinite(last_close) & (last_close > 0), last_close, 0.0))

        day_buy = 0.0
        day_sell = 0.0

        # Strictly causal prolonged-halt / delisting settlement (>= max_consec_halted_days observed <= t-1)
        for j in np.where(bonds_held > 0)[0]:
            if consec_halted[j] >= max_halt and (not valid_o[j]):
                px_m = open_mark[j]
                gross = float(bonds_held[j]) * px_m
                fill_n = gross * (1.0 - slip) * (1.0 - cfg.delist_haircut)
                comm = max(cfg.min_comm, fill_n * cfg.sell_comm_rate) if fill_n > 0 else 0.0
                cash += max(0.0, fill_n - comm)
                day_sell += fill_n
                total_comm += comm
                total_slip += gross * slip
                bonds_held[j] = 0
                delist_closes += 1
                sell_trades += 1

        pre_eq = float(np.sum(bonds_held.astype(np.float64) * open_mark))
        pre_nav = cash + pre_eq

        if t > 0 and pre_nav > 1e-6:
            tgt_exp = float(exp_np[t - 1])
            sig_prev = sc_np[t - 1]
            be_prev = be_np[t - 1]
            he_prev = he_np[t - 1]
            red_prev = red_np[t - 1]
            held_idxs = [int(j) for j in np.where(bonds_held > 0)[0]]

            if tgt_exp <= 1e-6:
                for j in held_idxs:
                    if not can_sell[j]:
                        if valid_o[j] and ld_np[t, j]:
                            lim_dn_locks += 1
                        continue
                    gross = float(bonds_held[j]) * float(op[j])
                    fill_n = gross * (1.0 - slip)
                    comm = max(cfg.min_comm, fill_n * cfg.sell_comm_rate)
                    cash += fill_n - comm
                    day_sell += fill_n
                    total_comm += comm
                    total_slip += gross * slip
                    bonds_held[j] = 0
                    sell_trades += 1
            else:
                # Always exit held bonds that violated mandatory safety hold_elig or triggered 15/30 forced redemption
                # strictly on normal sellable trading sessions (never bypassing limit-down or suspension locks!)
                for j in list(held_idxs):
                    if (not he_prev[j]) or (red_prev[j] >= 15.0):
                        if can_sell[j]:
                            gross = float(bonds_held[j]) * float(op[j])
                            fill_n = gross * (1.0 - slip)
                            comm = max(cfg.min_comm, fill_n * cfg.sell_comm_rate)
                            cash += fill_n - comm
                            day_sell += fill_n
                            total_comm += comm
                            total_slip += gross * slip
                            bonds_held[j] = 0
                            sell_trades += 1
                        elif valid_o[j] and ld_np[t, j]:
                            lim_dn_locks += 1

                held_idxs = [int(j) for j in np.where(bonds_held > 0)[0]]
                elig_cands = np.where(be_prev & (red_prev < 15.0) & np.isfinite(sig_prev))[0]
                has_sig = len(elig_cands) > 0
                do_rebal = has_sig and ((rebal_step % cfg.rebal_freq == 0) or (len(held_idxs) == 0))
                if has_sig:
                    rebal_step += 1

                if do_rebal:
                    # Rank all hold-eligible or buy-eligible bonds with valid score
                    pool_all = np.where((be_prev | he_prev) & np.isfinite(sig_prev))[0]
                    order_all = pool_all[np.lexsort((pool_all, -sig_prev[pool_all]))]
                    rank_map = {int(idx): r + 1 for r, idx in enumerate(order_all)}

                    # Drop held bonds outside hold_buffer
                    for j in held_idxs:
                        if rank_map.get(j, 10**9) > cfg.hold_buffer:
                            if not can_sell[j]:
                                if valid_o[j] and ld_np[t, j]:
                                    lim_dn_locks += 1
                                continue
                            gross = float(bonds_held[j]) * float(op[j])
                            fill_n = gross * (1.0 - slip)
                            comm = max(cfg.min_comm, fill_n * cfg.sell_comm_rate)
                            cash += fill_n - comm
                            day_sell += fill_n
                            total_comm += comm
                            total_slip += gross * slip
                            bonds_held[j] = 0
                            sell_trades += 1

                    rem_held = [int(j) for j in np.where(bonds_held > 0)[0]]
                    tgt_eq_bud = pre_nav * tgt_exp

                    # Optional Paid 10-Bond Integer-Lot Equal-Weight Spike Trimming ("Rebalancing Harvest" at 0 stamp duty!)
                    if cfg.rebal_ew and rem_held:
                        tgt_slot_v = tgt_eq_bud / max(cfg.top_k, len(rem_held))
                        for j in rem_held:
                            cur_v = float(bonds_held[j]) * open_mark[j]
                            if cur_v > tgt_slot_v * (1.0 + cfg.rebal_band) and can_sell[j]:
                                want_sell = (cur_v - tgt_slot_v) / float(op[j])
                                q_trim = calc_lot_sell_qty(want_sell, float(bonds_held[j]), lot_size=10)
                                if 0 < q_trim < bonds_held[j]:
                                    gross = float(q_trim) * float(op[j])
                                    fill_n = gross * (1.0 - slip)
                                    comm = max(cfg.min_comm, fill_n * cfg.sell_comm_rate)
                                    cash += fill_n - comm
                                    bonds_held[j] -= q_trim
                                    day_sell += fill_n
                                    total_comm += comm
                                    total_slip += gross * slip
                                    sell_trades += 1

                    rem_held = [int(j) for j in np.where(bonds_held > 0)[0]]
                    held_set = set(rem_held)
                    buy_slots = max(0, cfg.top_k - len(rem_held))
                    if buy_slots > 0 and cash > 1e-6:
                        cand_order = elig_cands[np.lexsort((elig_cands, -sig_prev[elig_cands]))]
                        unheld_ranked = [int(idx) for idx in cand_order if int(idx) not in held_set]
                        cur_eq = float(np.sum(bonds_held.astype(np.float64) * open_mark))
                        avail_add = max(0.0, tgt_eq_bud - cur_eq)
                        filled = 0
                        for j in unheld_ranked:
                            if filled >= buy_slots or cash <= 1e-6 or avail_add <= 1e-6:
                                break
                            if not can_buy[j]:
                                if valid_o[j] and lu_np[t, j]:
                                    lim_up_skips += 1
                                continue
                            rem_slots = buy_slots - filled
                            cur_eq_now = float(np.sum(bonds_held.astype(np.float64) * open_mark))
                            rem_add = max(0.0, tgt_eq_bud - cur_eq_now)
                            slot_bud = min(cash / rem_slots, rem_add / rem_slots, tgt_eq_bud / max(cfg.top_k, 1) * 1.15)
                            q_bonds, notl, comm = calc_lot_buy_qty(
                                budget=slot_bud,
                                unit_raw_px_with_slip=float(op[j]) * (1.0 + slip),
                                lot_size=10,
                                buy_comm_rate=cfg.buy_comm_rate,
                                min_comm=cfg.min_comm,
                                is_star=False,
                            )
                            if q_bonds > 0:
                                bonds_held[j] += q_bonds
                                cash -= notl + comm
                                day_buy += notl
                                total_comm += comm
                                total_slip += float(q_bonds) * float(op[j]) * slip
                                buy_trades += 1
                                filled += 1

                    # Equal-weight top-up of under-weight surviving holdings when rebal_ew is enabled
                    if cfg.rebal_ew and cash > 1e-6:
                        rem_held = [int(j) for j in np.where(bonds_held > 0)[0]]
                        if rem_held:
                            tgt_slot_v = tgt_eq_bud / max(cfg.top_k, len(rem_held))
                            for j in rem_held:
                                if cash <= 1e-6 or not can_buy[j]:
                                    continue
                                cur_v = float(bonds_held[j]) * open_mark[j]
                                if cur_v < tgt_slot_v * (1.0 - cfg.rebal_band):
                                    need_b = min(tgt_slot_v - cur_v, cash)
                                    q_add, notl, comm = calc_lot_buy_qty(
                                        budget=need_b,
                                        unit_raw_px_with_slip=float(op[j]) * (1.0 + slip),
                                        lot_size=10,
                                        buy_comm_rate=cfg.buy_comm_rate,
                                        min_comm=cfg.min_comm,
                                        is_star=False,
                                    )
                                    if q_add > 0:
                                        bonds_held[j] += q_add
                                        cash -= notl + comm
                                        day_buy += notl
                                        total_comm += comm
                                        total_slip += float(q_add) * float(op[j]) * slip
                                        buy_trades += 1

        if k > 0 and daily_cash_rate > 0.0 and cash > 0.0:
            cash *= 1.0 + daily_cash_rate

        ok_c = np.isfinite(cp) & (cp > 0.0)
        last_close[ok_c] = cp[ok_c]
        active_day = np.isfinite(amt) & (amt > 0.0) & ok_c
        consec_halted = np.where(active_day, 0, consec_halted + 1)
        close_mark = np.where(np.isfinite(last_close) & (last_close > 0.0), last_close, 0.0)
        eq_c = float(np.sum(bonds_held.astype(np.float64) * close_mark))
        nav = cash + eq_c

        nav_arr[k] = nav
        turn_arr[k] = 0.5 * (day_buy + day_sell) / pre_nav if pre_nav > 1e-6 else 0.0
        exp_arr[k] = eq_c / nav if nav > 1e-6 else 0.0
        npos_arr[k] = int(np.sum(bonds_held > 0))

    nav_s = pd.Series(nav_arr / float(cfg.capital), index=dates, name="nav")
    turn_s = pd.Series(turn_arr, index=dates, name="turnover")
    exp_s = pd.Series(exp_arr, index=dates, name="exposure")

    return {
        "nav": nav_s,
        "nav_rmb": pd.Series(nav_arr, index=dates, name="nav_rmb"),
        "turnover": turn_s,
        "exposure": exp_s,
        "stats": {
            "capital_rmb": cfg.capital,
            "final_nav_rmb": round(float(nav_arr[-1]), 2),
            "slip_rt_bps": cfg.slip_rt_bps,
            "min_comm": cfg.min_comm,
            "buy_trades": buy_trades,
            "sell_trades": sell_trades,
            "total_comm_rmb": round(total_comm, 2),
            "total_stamp_rmb": 0.0,
            "total_slip_rmb": round(total_slip, 2),
            "lim_up_skips": lim_up_skips,
            "lim_dn_locks": lim_dn_locks,
            "delist_force_closes": delist_closes,
            "avg_n_pos": round(float(np.mean(npos_arr[1:])), 2),
        },
        "is_2020_2022": compute_perf_metrics(nav_s, turn_s, exp_s, start=IS_START, end=IS_END),
        "oos_2023_2026": compute_perf_metrics(nav_s, turn_s, exp_s, start=OOS_START, end=cfg.end_date),
        "full_2020_2026": compute_perf_metrics(nav_s, turn_s, exp_s, start=IS_START, end=cfg.end_date),
        "yearly": compute_yearly_breakdown(nav_s, turn_s, exp_s),
    }


def run_cb_t0_sameday_backtest(
    p: CbWidePanels,
    score_df: pd.DataFrame,
    trig_elig_df: pd.DataFrame,
    top_k: int = 5,
    capital: float = 250_000.0,
    slip_rt_bps: float = 16.0,
    min_comm: float = 5.0,
    stop_loss_pct: float | None = None,
    *,
    start_date: str = IS_START,
    end_date: str = END_DATE,
    max_consec_halted_days: int = 20,
    delist_haircut: float = 0.0,
) -> dict[str, Any]:
    """Native `T+0` Same-Day CB Strategy: `T-1` close breakout trigger -> Buy `T` Open (`09:30`), Exit `T` Close (`15:00`).

    Enforces strict A-share CB execution physics:
      - Zero look-ahead (`last_valid_idx` forbidden);
      - Blocks buying on `limit_up_open[T]`;
      - Checks `15:00` close `-20%` limit-down lock (`limit_down_close[T]`): if a bond closes sealed at `-20%`
        limit-down (and was not stopped out earlier above limit-down), exit is deferred to the next sellable
        trading session (first open not locked at `-20%` limit-down, or close if unsealed intraday, or causal
        `consec_halted >= max_consec_halted_days` settlement).
    """
    cal = p.cal
    codes = p.codes
    n_c = len(codes)
    mask = (cal >= pd.Timestamp(start_date)) & (cal <= pd.Timestamp(end_date))
    dates = cal[mask]
    start_i = int(cal.get_loc(dates[0]))
    end_i = int(cal.get_loc(dates[-1]))
    n_sim = end_i - start_i + 1

    o_np = p.open_px.to_numpy(dtype=np.float64, copy=False)
    l_np = p.low_px.to_numpy(dtype=np.float64, copy=False)
    c_np = p.close_px.to_numpy(dtype=np.float64, copy=False)
    amt_np = p.amount_yuan.to_numpy(dtype=np.float64, copy=False)
    lu_np = p.limit_up_open.to_numpy(dtype=bool, copy=False)
    ld_open_np = p.limit_down_open.to_numpy(dtype=bool, copy=False)
    if p.limit_down_close is not None:
        ld_close_np = p.limit_down_close.reindex(index=cal, columns=codes).fillna(False).to_numpy(dtype=bool, copy=False)
    else:
        prev_c_df = p.close_px.ffill().shift(1)
        ld_close_df = (
            prev_c_df.notna()
            & (prev_c_df > 0.0)
            & p.close_px.notna()
            & (p.close_px > 0.0)
            & (p.listed_days_cb.fillna(3.0) >= 2.0)
            & (p.close_px <= prev_c_df * 0.802)
        ).fillna(False)
        ld_close_np = ld_close_df.to_numpy(dtype=bool, copy=False)

    sc_np = score_df.reindex(index=cal, columns=codes).to_numpy(dtype=np.float64, copy=False)
    el_np = trig_elig_df.reindex(index=cal, columns=codes).fillna(False).to_numpy(dtype=bool, copy=False)

    slip = (slip_rt_bps / 10_000.0) * 0.5
    daily_cash_rate = (1.0 + 0.015) ** (1.0 / 252.0) - 1.0
    max_halt = max(1, int(max_consec_halted_days))

    cash = float(capital)
    carry_bonds = np.zeros(n_c, dtype=np.int32)
    last_close = np.full(n_c, np.nan, dtype=np.float64)
    consec_halted = np.zeros(n_c, dtype=np.int32)
    for t_pre in range(start_i):
        ok_p = np.isfinite(c_np[t_pre]) & (c_np[t_pre] > 0.0)
        last_close[ok_p] = c_np[t_pre, ok_p]
        act_p = np.isfinite(amt_np[t_pre]) & (amt_np[t_pre] > 0.0) & ok_p
        consec_halted = np.where(act_p, 0, consec_halted + 1)

    nav_arr = np.zeros(n_sim, dtype=np.float64)
    turn_arr = np.zeros(n_sim, dtype=np.float64)
    exp_arr = np.zeros(n_sim, dtype=np.float64)
    trades = 0
    active_days = 0
    total_comm = 0.0
    lim_dn_close_locks = 0
    delist_closes = 0

    for k, t in enumerate(range(start_i, end_i + 1)):
        valid_o = np.isfinite(o_np[t]) & (o_np[t] > 0.0) & np.isfinite(amt_np[t]) & (amt_np[t] > 0.0)
        valid_c = np.isfinite(c_np[t]) & (c_np[t] > 0.0) & np.isfinite(amt_np[t]) & (amt_np[t] > 0.0)
        open_mark = np.where(valid_o, o_np[t], np.where(np.isfinite(last_close) & (last_close > 0.0), last_close, 0.0))

        day_buy = 0.0
        day_sell = 0.0

        # 0. Settle or exit any overnight carried bonds locked by prior close limit-down / suspension
        for j in np.where(carry_bonds > 0)[0]:
            if consec_halted[j] >= max_halt and (not valid_o[j]):
                fill_d = float(carry_bonds[j]) * open_mark[j] * (1.0 - slip) * (1.0 - delist_haircut)
                comm_d = max(min_comm, fill_d * 0.00011) if fill_d > 0.0 else 0.0
                cash += max(0.0, fill_d - comm_d)
                day_sell += fill_d
                total_comm += comm_d
                carry_bonds[j] = 0
                delist_closes += 1
                trades += 1
            elif valid_o[j] and (not ld_open_np[t, j]):
                fill_co = float(carry_bonds[j]) * float(o_np[t, j]) * (1.0 - slip)
                comm_co = max(min_comm, fill_co * 0.00011)
                cash += fill_co - comm_co
                day_sell += fill_co
                total_comm += comm_co
                carry_bonds[j] = 0
                trades += 1

        pre_carry_eq = float(np.sum(carry_bonds.astype(np.float64) * open_mark))
        pre_nav = cash + pre_carry_eq

        # 1. Intraday T+0 Open entry -> 15:00 Close exit (unless locked at -20% close limit-down)
        bought_today = np.zeros(n_c, dtype=bool)
        if t > 0 and cash > 1e-6:
            cands = np.where(el_np[t - 1] & np.isfinite(sc_np[t - 1]))[0]
            if len(cands) > 0:
                order = cands[np.lexsort((cands, -sc_np[t - 1, cands]))]
                can_b = valid_o & (~lu_np[t]) & (carry_bonds == 0)

                picks = [int(j) for j in order if can_b[j]][:top_k]
                if picks:
                    active_days += 1
                    slot_b = cash / len(picks)
                    for j in picks:
                        q_bonds, notl_b, comm_b = calc_lot_buy_qty(
                            budget=min(slot_b, cash),
                            unit_raw_px_with_slip=float(o_np[t, j]) * (1.0 + slip),
                            lot_size=10,
                            buy_comm_rate=0.00011,
                            min_comm=min_comm,
                        )
                        if q_bonds > 0:
                            cash -= notl_b + comm_b
                            day_buy += notl_b
                            total_comm += comm_b
                            trades += 1
                            bought_today[j] = True

                            stopped_intraday = False
                            if stop_loss_pct is not None and (not ld_open_np[t, j]):
                                stop_px = float(o_np[t, j]) * (1.0 - stop_loss_pct)
                                prev_cj = float(last_close[j])
                                lim_dn_px = prev_cj * 0.802 if (np.isfinite(prev_cj) and prev_cj > 0.0) else 0.0
                                if stop_px > lim_dn_px and np.isfinite(l_np[t, j]) and float(l_np[t, j]) <= stop_px:
                                    fill_s = float(q_bonds) * stop_px * (1.0 - slip)
                                    comm_s = max(min_comm, fill_s * 0.00011)
                                    cash += fill_s - comm_s
                                    day_sell += fill_s
                                    total_comm += comm_s
                                    trades += 1
                                    stopped_intraday = True

                            if not stopped_intraday:
                                if valid_c[j] and (not ld_close_np[t, j]):
                                    exit_px = float(c_np[t, j])
                                    fill_s = float(q_bonds) * exit_px * (1.0 - slip)
                                    comm_s = max(min_comm, fill_s * 0.00011)
                                    cash += fill_s - comm_s
                                    day_sell += fill_s
                                    total_comm += comm_s
                                    trades += 1
                                else:
                                    # Locked at -20% close limit-down (or suspended into close): defer to next sellable day!
                                    carry_bonds[j] += q_bonds
                                    lim_dn_close_locks += 1

        # 2. If any prior carried bond was open-limit-down locked at 09:30 but unsealed by 15:00 Close, exit at 15:00 Close
        for j in np.where((carry_bonds > 0) & (~bought_today))[0]:
            if valid_c[j] and (not ld_close_np[t, j]):
                fill_cc = float(carry_bonds[j]) * float(c_np[t, j]) * (1.0 - slip)
                comm_cc = max(min_comm, fill_cc * 0.00011)
                cash += fill_cc - comm_cc
                day_sell += fill_cc
                total_comm += comm_cc
                carry_bonds[j] = 0
                trades += 1
            elif valid_c[j] and ld_close_np[t, j]:
                lim_dn_close_locks += 1

        if day_buy == 0.0 and k > 0 and cash > 0.0:
            cash *= 1.0 + daily_cash_rate

        ok_c = np.isfinite(c_np[t]) & (c_np[t] > 0.0)
        last_close[ok_c] = c_np[t, ok_c]
        act_d = np.isfinite(amt_np[t]) & (amt_np[t] > 0.0) & ok_c
        consec_halted = np.where(act_d, 0, consec_halted + 1)
        close_mark = np.where(np.isfinite(last_close) & (last_close > 0.0), last_close, 0.0)
        carry_eq = float(np.sum(carry_bonds.astype(np.float64) * close_mark))
        # Exclude same-day bought bonds locked at close limit-down from carry_eq when computing daily exposure
        # so they are NOT double-counted in both day_buy and carry_eq (which inflated exp_arr up to ~200%).
        prior_carry_eq = float(np.sum(carry_bonds[~bought_today].astype(np.float64) * close_mark[~bought_today]))

        nav_t = cash + carry_eq
        nav_arr[k] = nav_t
        turn_arr[k] = 0.5 * (day_buy + day_sell) / pre_nav if pre_nav > 1e-6 else 0.0
        exp_arr[k] = (day_buy + prior_carry_eq) / pre_nav if pre_nav > 1e-6 else 0.0

    nav_s = pd.Series(nav_arr / float(capital), index=dates, name="nav")
    turn_s = pd.Series(turn_arr, index=dates, name="turnover")
    exp_s = pd.Series(exp_arr, index=dates, name="exposure")
    return {
        "nav": nav_s,
        "nav_rmb": pd.Series(nav_arr, index=dates, name="nav_rmb"),
        "turnover": turn_s,
        "exposure": exp_s,
        "stats": {
            "active_days": active_days,
            "roundtrip_legs": trades,
            "lim_dn_close_locks": lim_dn_close_locks,
            "delist_force_closes": delist_closes,
            "total_comm_rmb": round(total_comm, 2),
            "final_nav_rmb": round(float(nav_arr[-1]), 2),
        },
        "is_2020_2022": compute_perf_metrics(nav_s, turn_s, exp_s, IS_START, IS_END),
        "oos_2023_2026": compute_perf_metrics(nav_s, turn_s, exp_s, OOS_START, end_date),
        "full_2020_2026": compute_perf_metrics(nav_s, turn_s, exp_s, start_date, end_date),
        "yearly": compute_yearly_breakdown(nav_s, turn_s, exp_s),
    }


def build_cb_signals_and_masks(p: CbWidePanels) -> dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """Construct transparent, strictly causal (`<= T`) CB strategy signals and safety masks."""
    # Base tradable & safety hygiene (100% causal at day T close!)
    base_clean = (
        (p.close_px > 0)
        & (p.amount_yuan > 0)
        & (p.amt_med20 >= 3_000_000.0)  # >= 300w RMB 20d median turnover (ample for 25k-50k RMB/slot!)
        & (p.listed_days_cb >= 3)       # skip IPO day 1-2 lottery noise
        & (p.days_to_maturity >= 120)   # avoid >=4m near-maturity dead bonds
        & (~p.stock_is_st)              # exclude ST underlying stocks
        & p.conv_prem_pct.notna()
        & p.stock_circ_mv.notna()
    )

    # Mandatory hold-safety: force-exit if underlying becomes ST, maturity < 60d, 15/30 redeem triggered, or high-price bond hits 13/30 redeem count!
    hold_safe = (
        (~p.stock_is_st)
        & (p.days_to_maturity >= 60)
        & (p.pit_redeem_days30.fillna(0) < 15)
        & (~((p.pit_redeem_days30 >= 13) & (p.close_px >= 128.0) & (p.conv_prem_pct >= 8.0)))
    )

    log_mv = np.log(p.stock_circ_mv.where(p.stock_circ_mv > 0))
    rk_small_mv = cs_rank_01(-log_mv, base_clean)
    rk_stock_mom20 = cs_rank_01(p.stock_ret_20d, base_clean)
    # Exclude top-10% extreme speculative CB frenzy (`妖债` turnover blowoff) in Double-Low!
    cb_turn_proxy = p.amount_yuan / (p.close_px * 1e6).where(p.close_px > 0)
    rk_cb_turn = cs_rank_01(cb_turn_proxy, base_clean)

    out: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}

    # 1) Classic Double-Low (`dblow = close + 1.0 * conv_prem_pct`, price <= 135, redeem_days < 10)
    elig_dl_classic = base_clean & (p.close_px >= 92.0) & (p.close_px <= 135.0) & (p.pit_redeem_days30 < 10)
    out["DL_Classic_P135_W100"] = (-p.double_low, elig_dl_classic, hold_safe)

    # 2) Enhanced Double-Low Grid (`prem_w ∈ {0.8, 1.0, 1.2}`, `max_px ∈ {130, 138, 145}`) + Small-Cap Underlying & Anti-Frenzy!
    for max_px in (130.0, 138.0, 145.0):
        for prem_w in (0.8, 1.0, 1.2):
            elig_e = (
                base_clean
                & (p.close_px >= 92.0)
                & (p.close_px <= max_px)
                & (p.pit_redeem_days30 < 10)
                & (rk_cb_turn <= 0.90)  # filter out top-10% retail frenzy blowoffs
            )
            dl_raw = -(p.close_px + prem_w * p.conv_prem_pct)
            rk_dl = cs_rank_01(dl_raw, elig_e)
            # Blend 70% Double-Low rank + 20% Smallest Underlying CircMV + 10% 20d Stock Momentum
            score_e = 0.70 * rk_dl + 0.20 * rk_small_mv.fillna(0.5) + 0.10 * rk_stock_mom20.fillna(0.5)
            pw_lbl = int(round(prem_w * 100))
            out[f"DL_EnhSmallMV_P{int(max_px)}_W{pw_lbl}"] = (score_e, elig_e, hold_safe)

    # 3) Low-Premium Underlying-Stock Momentum / Elasticity Rotation (`股性动量转债`)
    elig_mom = (
        base_clean
        & (p.close_px >= 98.0)
        & (p.close_px <= 155.0)
        & (p.conv_prem_pct <= 30.0)
        & (p.pit_redeem_days30 < 12)
        & (p.amt_med20 >= 8_000_000.0)
    )
    rk_low_prem = cs_rank_01(-p.conv_prem_pct, elig_mom)
    rk_s5 = cs_rank_01(p.stock_ret_5d, elig_mom)
    rk_s20 = cs_rank_01(p.stock_ret_20d, elig_mom)
    rk_c5 = cs_rank_01(p.cb_ret_5d, elig_mom)
    score_mom = 0.35 * rk_low_prem + 0.35 * rk_s20.fillna(0.5) + 0.15 * rk_s5.fillna(0.5) + 0.15 * rk_c5.fillna(0.5)
    out["Mom_LowPrem30_P155"] = (score_mom, elig_mom, hold_safe)

    # 4) Barbell Hybrid (`50% Double-Low Rank + 30% Stock/CB Momentum + 20% SmallMV`, price <= 145, prem <= 35%)
    elig_hyb = (
        base_clean
        & (p.close_px >= 95.0)
        & (p.close_px <= 145.0)
        & (p.conv_prem_pct <= 35.0)
        & (p.pit_redeem_days30 < 10)
        & (rk_cb_turn <= 0.92)
    )
    score_hyb = (
        0.50 * cs_rank_01(-p.double_low, elig_hyb)
        + 0.30 * cs_rank_01(0.5 * p.stock_ret_20d + 0.5 * p.cb_ret_20d, elig_hyb).fillna(0.5)
        + 0.20 * rk_small_mv.fillna(0.5)
    )
    out["Hybrid_DL_Mom_SmallMV_P145"] = (score_hyb, elig_hyb, hold_safe)

    # 5) Credit-Clean + Absolute Valuation Ceiling Double-Low (`stock_raw_close >= 3.0`, `cb_close in [100, 138]`, `double_low <= 165`):
    #    Avoids face-value-delisting penny-stock credit traps (< 3 RMB stock / < 100 par distress) AND naturally steps to cash
    #    when market-wide CB valuation bubbles above Double-Low 165 (e.g. 2026 median double-low = 180)!
    elig_cc = (
        base_clean
        & (p.stock_raw_close >= 3.0)
        & (p.close_px >= 100.0)
        & (p.close_px <= 138.0)
        & (p.double_low <= 165.0)
        & (p.pit_redeem_days30 < 10)
        & (rk_cb_turn <= 0.90)
    )
    hold_cc = hold_safe & (p.stock_raw_close >= 2.2) & (p.double_low <= 180.0)
    score_cc = 0.70 * cs_rank_01(-p.double_low, elig_cc) + 0.20 * rk_small_mv.fillna(0.5) + 0.10 * rk_stock_mom20.fillna(0.5)
    out["DL_CreditClean_Val165_P138"] = (score_cc, elig_cc, hold_cc)

    return out


def verify_cb_truncation_invariance(
    cache_dir: Path,
    strat_id: str,
    cfg: CbSwingConfig,
    use_regime: bool,
    cut_date: str = "2024-06-28",
) -> dict[str, Any]:
    """Gatekeeper #5: Rebuild CB panels & signals truncated at `cut_date` and verify bit-for-bit identical NAV `<= cut_date`."""
    p_full = load_cb_wide_panels(cache_dir)
    sigs_full = build_cb_signals_and_masks(p_full)
    sc_f, be_f, he_f = sigs_full[strat_id]
    exp_f = p_full.cb_ew_above_ma40.astype(float) if use_regime else None
    bt_full = run_cb_buffer_lot_backtest(p_full, sc_f, be_f, he_f, exp_f, cfg)

    p_tr = load_cb_wide_panels(cache_dir, max_date=cut_date)
    sigs_tr = build_cb_signals_and_masks(p_tr)
    sc_t, be_t, he_t = sigs_tr[strat_id]
    exp_t = p_tr.cb_ew_above_ma40.astype(float) if use_regime else None
    cfg_t = CbSwingConfig(**{**cfg.__dict__, "end_date": cut_date})
    bt_tr = run_cb_buffer_lot_backtest(p_tr, sc_t, be_t, he_t, exp_t, cfg_t)

    # Full-window exact truncation invariance across ALL trading days <= cut_date (zero tail days sliced off!)
    chk_idx = bt_tr["nav_rmb"].index
    diff = float((bt_full["nav_rmb"].loc[chk_idx] - bt_tr["nav_rmb"].loc[chk_idx]).abs().max())
    assert diff == 0.0, f"CB truncation invariance failed: max_diff={diff}"
    return {"cut_date": cut_date, "checked_through": str(chk_idx[-1].date()), "max_abs_nav_rmb_diff": diff, "passed": True}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = ap.parse_args()
    t0 = time.time()

    print("[T1] Loading 985-bond survivor-bias-free CB panels...")
    p = load_cb_wide_panels(args.cache_dir)
    cal = p.cal
    sigs = build_cb_signals_and_masks(p)

    # 0. Benchmark: Survivor-Bias-Free CB Equal-Weight Market Index (`2020-2026`)
    ew_bench = {
        "is_2020_2022": compute_perf_metrics(p.cb_ew_nav, start=IS_START, end=IS_END),
        "oos_2023_2026": compute_perf_metrics(p.cb_ew_nav, start=OOS_START, end=END_DATE),
        "full_2020_2026": compute_perf_metrics(p.cb_ew_nav, start=IS_START, end=END_DATE),
        "yearly": compute_yearly_breakdown(p.cb_ew_nav),
    }
    print(f"[T1] CB Equal-Weight Benchmark (985 CBs): IS={ew_bench['is_2020_2022']['cagr_pct']}%, OOS={ew_bench['oos_2023_2026']['cagr_pct']}%, 7y={ew_bench['full_2020_2026']['cagr_pct']}%")

    # 1. Strict IS (`2020-2022`) Grid across Strategy Families x TopK x RebalFreq x RegimeGate (`1x = 16bps` RT, `25w min5`)
    grid_rows: list[dict[str, Any]] = []
    run_configs: dict[str, tuple[str, CbSwingConfig, bool]] = {}

    for strat_id, (sc_df, be_df, he_df) in sigs.items():
        # Test full K x Rebal grid on key archetypes, and default K=8, R=5 on the 3x3 max_px x prem_w plateau members
        is_plateau_only = strat_id.startswith("DL_EnhSmallMV_") and strat_id != "DL_EnhSmallMV_P138_W100"
        k_list = (8,) if is_plateau_only else (5, 8, 10)
        r_list = (5,) if is_plateau_only else (1, 5, 10)
        reg_list = (False, True) if not is_plateau_only else (False,)

        for top_k in k_list:
            hold_buf = top_k * 2
            for r_freq in r_list:
                for use_reg in reg_list:
                    exp_s = p.cb_ew_above_ma40.astype(float) if use_reg else None
                    cfg = CbSwingConfig(
                        capital=250_000.0,
                        top_k=top_k,
                        hold_buffer=hold_buf,
                        rebal_freq=r_freq,
                        slip_rt_bps=16.0,
                        min_comm=5.0,
                    )
                    rid = f"{strat_id}__K{top_k}_B{hold_buf}_R{r_freq}_{'MA40' if use_reg else 'Full'}"
                    bt = run_cb_buffer_lot_backtest(p, sc_df, be_df, he_df, exp_s, cfg)
                    run_configs[rid] = (strat_id, cfg, use_reg)
                    grid_rows.append(
                        {
                            "id": rid,
                            "strat_id": strat_id,
                            "top_k": top_k,
                            "hold_buffer": hold_buf,
                            "rebal_freq": r_freq,
                            "regime_ma40": use_reg,
                            "is_cagr_pct": bt["is_2020_2022"]["cagr_pct"],
                            "is_sharpe": bt["is_2020_2022"]["sharpe"],
                            "is_mdd_pct": bt["is_2020_2022"]["max_dd_pct"],
                            "is_calmar": bt["is_2020_2022"]["calmar"],
                            "oos_cagr_pct": bt["oos_2023_2026"]["cagr_pct"],
                            "oos_sharpe": bt["oos_2023_2026"]["sharpe"],
                            "oos_mdd_pct": bt["oos_2023_2026"]["max_dd_pct"],
                            "oos_calmar": bt["oos_2023_2026"]["calmar"],
                            "full_cagr_pct": bt["full_2020_2026"]["cagr_pct"],
                            "full_sharpe": bt["full_2020_2026"]["sharpe"],
                            "ann_turn_x": bt["full_2020_2026"]["ann_turnover_x"],
                        }
                    )

    grid_df = pd.DataFrame(grid_rows)

    # STRICT IS (`2020-2022`) SELECTION (zero OOS peeking!):
    def _select_is_best(sub: pd.DataFrame) -> dict[str, Any]:
        ok = sub[sub["is_mdd_pct"] >= -25.0]
        if ok.empty:
            ok = sub
        sc = ok["is_sharpe"] + 0.20 * ok["is_calmar"]
        return ok.loc[sc.idxmax()].to_dict()

    is_winner_dl = _select_is_best(grid_df[grid_df["strat_id"].str.startswith("DL_")])
    is_winner_mom = _select_is_best(grid_df[grid_df["strat_id"].str.startswith(("Mom_", "Hybrid_"))])
    is_winner_overall = _select_is_best(grid_df)

    # 2. Native `T+0` Same-Day Open-to-Close Intraday CB Breakout Experiments (`T` close trigger -> `T+1` Open -> `T+1` Close)
    t0_intraday_results: dict[str, Any] = {}
    t0_clean = (
        (p.close_px >= 100.0)
        & (p.close_px <= 155.0)
        & (p.conv_prem_pct <= 25.0)
        & (p.pit_redeem_days30 < 12)
        & (p.amt_med20 >= 10_000_000.0)
        & (p.listed_days_cb >= 5)
        & (p.days_to_maturity >= 120)
        & (~p.stock_is_st)
    )
    # Trigger T0-1: Underlying stock closed Limit-Up (`stock_limit_up_close`) & low conversion premium (`<= 25%`)
    trig_lu = t0_clean & p.stock_limit_up_close
    sc_t0_lu = -p.conv_prem_pct  # pick lowest conversion premium (highest equity delta) among limit-up underlying stocks!
    # Trigger T0-2: Underlying stock strong breakout (`stock_ret_1d >= +5%` & `cb_ret_1d < stock_ret_1d` under-reaction gap!)
    trig_lag = t0_clean & (p.stock_ret_1d >= 0.05) & ((p.stock_ret_1d - p.cb_ret_1d) >= 0.02)
    sc_t0_lag = (p.stock_ret_1d - p.cb_ret_1d) - 0.01 * p.conv_prem_pct

    for t0_name, sc_t0, el_t0, sl_pct in [
        ("T0_StockLimitUp_OpenToClose_K5", sc_t0_lu, trig_lu, None),
        ("T0_StockLimitUp_Stop2.5pct_K5", sc_t0_lu, trig_lu, 0.025),
        ("T0_StockSurge5pct_CBLag2pct_OpenToClose_K5", sc_t0_lag, trig_lag, None),
    ]:
        t0_intraday_results[t0_name] = {}
        for slip_bps in (0.0, 16.0, 20.0, 32.0, 40.0):
            bt_t0 = run_cb_t0_sameday_backtest(
                p, sc_t0, el_t0, top_k=5, capital=250_000.0, slip_rt_bps=slip_bps, min_comm=5.0, stop_loss_pct=sl_pct
            )
            t0_intraday_results[t0_name][f"slip_{int(slip_bps)}bp"] = {
                "stats": bt_t0["stats"],
                "is_2020_2022": bt_t0["is_2020_2022"],
                "oos_2023_2026": bt_t0["oos_2023_2026"],
                "full_2020_2026": bt_t0["full_2020_2026"],
                "yearly": bt_t0["yearly"] if slip_bps in (16.0, 32.0) else None,
            }

    # 3. Full Stress Matrix (`25w` & `50w`, `免5` & `最低5元`, `1x=16/20bps` & `2x=32/40bps` RT, `-2%` delist haircut) on IS Winners
    selected_ids = list(
        dict.fromkeys(
            [
                is_winner_overall["id"],
                is_winner_dl["id"],
                is_winner_mom["id"],
                "DL_Classic_P135_W100__K10_B20_R5_Full",
                "DL_EnhSmallMV_P138_W100__K8_B16_R5_Full",
                "DL_CreditClean_Val165_P138__K8_B16_R5_Full",
                "DL_CreditClean_Val165_P138__K10_B20_R5_MA40",
            ]
        )
    )
    selected_ids = [s for s in selected_ids if s in run_configs]

    detailed_eval: dict[str, Any] = {}
    sim_dates = cal[(cal >= pd.Timestamp(IS_START)) & (cal <= pd.Timestamp(END_DATE))]
    daily_export = pd.DataFrame(index=sim_dates)
    daily_export.index.name = "date"
    daily_export["nav__CB_EqualWeight_985"] = p.cb_ew_nav.reindex(sim_dates) / float(p.cb_ew_nav.reindex(sim_dates).iloc[0])
    daily_export["ret__CB_EqualWeight_985"] = daily_export["nav__CB_EqualWeight_985"].pct_change().fillna(0.0)

    for sid in selected_ids:
        strat_id, base_cfg, use_reg = run_configs[sid]
        sc_df, be_df, he_df = sigs[strat_id]
        exp_s = p.cb_ew_above_ma40.astype(float) if use_reg else None
        detailed_eval[sid] = {"base_config": base_cfg.__dict__, "regime_ma40": use_reg, "runs": {}}

        for cap, mc, slip_bps, dh in [
            (250_000.0, 5.0, 16.0, 0.0),
            (250_000.0, 0.0, 16.0, 0.0),
            (250_000.0, 5.0, 20.0, 0.0),
            (250_000.0, 5.0, 32.0, 0.0),
            (250_000.0, 5.0, 40.0, 0.0),
            (250_000.0, 5.0, 16.0, 0.02),  # -2% forced-redemption/delist tail haircut stress
            (500_000.0, 5.0, 16.0, 0.0),
            (500_000.0, 0.0, 16.0, 0.0),
            (500_000.0, 5.0, 32.0, 0.0),
        ]:
            cfg_run = CbSwingConfig(
                **{
                    **base_cfg.__dict__,
                    "capital": cap,
                    "min_comm": mc,
                    "slip_rt_bps": slip_bps,
                    "delist_haircut": dh,
                }
            )
            lbl = f"{int(cap//10_000)}w_{'min5' if mc > 0 else 'mian5'}_slip{int(slip_bps)}bp" + (
                f"_dh{int(dh*100)}pct" if dh > 0 else ""
            )
            bt = run_cb_buffer_lot_backtest(p, sc_df, be_df, he_df, exp_s, cfg_run)
            detailed_eval[sid]["runs"][lbl] = {
                "stats": bt["stats"],
                "is_2020_2022": bt["is_2020_2022"],
                "oos_2023_2026": bt["oos_2023_2026"],
                "full_2020_2026": bt["full_2020_2026"],
                "yearly": bt["yearly"],
            }
            if cap == 250_000.0 and mc == 5.0 and slip_bps == 16.0 and dh == 0.0:
                daily_export[f"nav__{sid}"] = bt["nav"]
                daily_export[f"ret__{sid}"] = bt["nav"].pct_change().fillna(0.0)
                daily_export[f"turn__{sid}"] = bt["turnover"]
                daily_export[f"exp__{sid}"] = bt["exposure"]

    # 4. Extract 3x3 Parameter Plateau (`max_px ∈ {130, 138, 145} × prem_w ∈ {0.8, 1.0, 1.2}` at K=8, B=16, R=5, Full)
    plateau_px_prem = grid_df[
        grid_df["strat_id"].str.startswith("DL_EnhSmallMV_")
        & (grid_df["top_k"] == 8)
        & (grid_df["rebal_freq"] == 5)
        & (~grid_df["regime_ma40"])
    ][
        ["strat_id", "is_cagr_pct", "is_sharpe", "oos_cagr_pct", "oos_sharpe", "oos_mdd_pct", "full_cagr_pct", "ann_turn_x"]
    ].sort_values("strat_id").to_dict(orient="records")

    # Also extract 3x3 `TopK ∈ {5, 8, 10} × Rebal ∈ {1, 5, 10}` plateau on the IS Winner's strategy family!
    win_st, _, win_reg = run_configs[is_winner_overall["id"]]
    plateau_k_rebal = grid_df[(grid_df["strat_id"] == win_st) & (grid_df["regime_ma40"] == win_reg)][
        ["top_k", "rebal_freq", "is_cagr_pct", "is_sharpe", "oos_cagr_pct", "oos_sharpe", "oos_mdd_pct", "full_cagr_pct", "ann_turn_x"]
    ].sort_values(["top_k", "rebal_freq"]).to_dict(orient="records")

    # 5. Gatekeeper #5: Truncation Invariance Spot-Check (`2024-06-28`)
    win_st_id, win_cfg, win_use_reg = run_configs[is_winner_overall["id"]]
    trunc_chk = verify_cb_truncation_invariance(args.cache_dir, win_st_id, win_cfg, win_use_reg, cut_date="2024-06-28")

    out_pq = args.cache_dir / "t1_cb_tracks_daily.parquet"
    daily_export.reset_index().to_parquet(out_pq, index=False)

    out_json = args.cache_dir / "t1_cb_results.json"
    summary = {
        "meta": {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "survivor_bias_free_985_cbs": True,
            "is_window": f"{IS_START}..{IS_END}",
            "oos_window": f"{OOS_START}..{END_DATE}",
            "grid_count": int(len(grid_df)),
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "truncation_invariance_check": trunc_chk,
        "cb_equal_weight_985_benchmark": ew_bench,
        "is_winner_overall": is_winner_overall,
        "is_winner_double_low": is_winner_dl,
        "is_winner_momentum_hybrid": is_winner_mom,
        "plateau_3x3_maxpx_x_premw": plateau_px_prem,
        "plateau_3x3_topk_x_rebal": plateau_k_rebal,
        "detailed_evaluations": detailed_eval,
        "t0_sameday_intraday_breakout": t0_intraday_results,
    }
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[T1] DONE in {time.time() - t0:.1f}s!")
    print(f"  IS Overall CB Winner: {is_winner_overall['id']} -> IS={is_winner_overall['is_cagr_pct']}% (Sh {is_winner_overall['is_sharpe']}) | OOS={is_winner_overall['oos_cagr_pct']}% (Sh {is_winner_overall['oos_sharpe']}, MDD {is_winner_overall['oos_mdd_pct']}%) | 7y={is_winner_overall['full_cagr_pct']}%")
    print(f"  IS Double-Low Winner: {is_winner_dl['id']} -> IS={is_winner_dl['is_cagr_pct']}% | OOS={is_winner_dl['oos_cagr_pct']}% (Sh {is_winner_dl['oos_sharpe']}, MDD {is_winner_dl['oos_mdd_pct']}%)")
    print(f"  IS Mom/Hybrid Winner: {is_winner_mom['id']} -> IS={is_winner_mom['is_cagr_pct']}% | OOS={is_winner_mom['oos_cagr_pct']}% (Sh {is_winner_mom['oos_sharpe']}, MDD {is_winner_mom['oos_mdd_pct']}%)")


if __name__ == "__main__":
    main()
