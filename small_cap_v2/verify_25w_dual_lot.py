"""Exact Dual-Sleeve RMB Integer-Lot Verification (25w & 50w) for SmallCap V2 Track B.

Simulates a SINGLE real RMB cash account holding real integer shares of BOTH:
  1. Small-Cap Sleeve: V2 GBDT (`gbdt_clean_open`) Bot800_AllA MineSweep25 + Size,
     Cascade K=20 / D=2 / H=5, NextOpen, 30 bps RT slip, 0.00011 comm (¥5 min & 免5),
     0.0005 sell stamp duty, Main/ChiNext 100-share lots, STAR 200-share min + 1-share increment.
  2. Defensive CSI300 V3+V1 Stock Sleeve: real integer 100-share lots (STAR 200-share min)
     selected strictly causally from `v3_live_signals.parquet` (`v3_v1_open_50_50`, T close -> T+1 Open),
     10 bps RT slip (5 bps 1-way), 0.00011 comm (¥5 min & 免5), 0.0005 sell stamp duty,
     skipping unaffordable high-price blue chips (e.g. Moutai on 25w) to next ranked candidate!

Compares on 25w & 50w (¥5 min & 免5) for both B0 (SlowMA60/120) and B3 (Composite):
  - Fractional NAV proxy baseline (from gbdt_stage1)
  - Real Dual-Lot CSI300 V3+V1 (K_def = 4, 6, 8, 10, 20, dynamic_20k_slot)
  - Real Dual-Lot CSI300 ETF (SH000300, 5 bps RT slip)
  - Real Dual-Lot Cash / 2% MMF

Outputs:
  - ~/code/qlib/outputs/small_cap_v2/dual_lot_25w_report.json
  - ~/code/qlib/outputs/small_cap_v2/dual_lot_25w_report.md
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Literal

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from small_cap_v2.backtest_engine import (
    RAW_CACHE_DIR,
    V2_CACHE_DIR,
    CascadeConfig,
    CashLotSimConfig,
    V2PanelStore,
    build_causal_regime_frame,
    build_defensive_sleeve,
    calc_buy_lot_order,
    calc_sell_lot_order,
    cascade_step_decision,
    compute_eligibility_masks,
    compute_metrics,
    cs_rank_pct,
    cs_zscore_panel,
    is_star_code,
    load_v2_panels,
    overlay_composite_brake_trend,
    overlay_legacy_slow_ma,
    pivot_flat_predictions,
    run_cash_lot_backtest,
)
from small_cap_v2.run_evaluation import load_external_strategy_navs

CSI300_V3_SIGNALS_PATH = Path("~/.qlib/csi300_v2_cache/v3_live_signals.parquet").expanduser()
OUT_DIR = REPO_ROOT / "outputs" / "small_cap_v2"


@dataclass(frozen=True)
class DualLotConfig:
    capital: float = 250_000.0
    start_date: str = "2020-01-02"
    end_date: str = "2026-12-14"
    # Small-cap sleeve params
    sc_top_k: int = 20
    sc_n_drop: int = 2
    sc_hold_thresh: int = 5
    sc_slip_rt_bps: float = 30.0
    # Defensive CSI300 stock sleeve params
    def_k_mode: int | Literal["dynamic_20k_slot"] = "dynamic_20k_slot"
    def_hold_thresh: int = 5
    def_slip_rt_bps: float = 10.0  # 5 bps 1-way for liquid CSI300
    # Shared A-share fee params
    buy_comm_rate: float = 0.00011
    sell_comm_rate: float = 0.00011
    min_comm: float = 5.0
    stamp_duty: float = 0.0005
    cash_yield_annual: float = 0.02
    exposure_deadband: float = 0.05
    delist_haircut: float = 0.0
    delist_tail_guard: int = 5  # Deprecated/unused: retained for backward-compatible signature
    max_consec_halted_days: int = 45


def _resolve_def_k(def_k_mode: int | str, def_budget: float) -> int:
    if def_k_mode == "dynamic_20k_slot":
        return max(3, min(10, int(def_budget // 20_000.0)))
    return int(def_k_mode)


def run_dual_lot_backtest(
    panels: V2PanelStore,
    sc_score_df: pd.DataFrame,
    sc_buy_elig_df: pd.DataFrame,
    sc_hold_elig_df: pd.DataFrame,
    def_score_df: pd.DataFrame,
    exposure_s: pd.Series,
    cfg: DualLotConfig,
) -> dict[str, Any]:
    """Single-account dual-sleeve exact RMB integer-lot simulator (NextOpen, T close -> T+1 Open).

    Both sleeves share ONE RMB `cash` balance and hold real integer lots (Main/ChiNext 100sh,
    STAR 200+1sh), with strict T+1, open limit-up/limit-down locks, exact ¥5/免5 commission +
    0.05% sell stamp duty, and end-of-day idle cash MMF accrual (zero look-ahead).
    """
    cal = panels.cal
    codes = panels.codes
    n_stocks = len(codes)

    mask = (cal >= pd.Timestamp(cfg.start_date)) & (cal <= pd.Timestamp(cfg.end_date))
    dates = cal[mask]
    if len(dates) == 0:
        raise ValueError(f"No trading dates in [{cfg.start_date}, {cfg.end_date}]")
    start_i = int(cal.get_loc(dates[0]))
    end_i = int(cal.get_loc(dates[-1]))
    n_sim = end_i - start_i + 1

    sc_score_np = sc_score_df.reindex(index=cal, columns=codes).to_numpy(dtype=np.float64, copy=False)
    sc_buy_elig_np = sc_buy_elig_df.reindex(index=cal, columns=codes).fillna(False).to_numpy(dtype=bool, copy=False)
    sc_hold_elig_np = sc_hold_elig_df.reindex(index=cal, columns=codes).fillna(False).to_numpy(dtype=bool, copy=False)
    def_score_np = def_score_df.reindex(index=cal, columns=codes).to_numpy(dtype=np.float64, copy=False)
    def_elig_np = np.isfinite(def_score_np)
    exp_np = exposure_s.reindex(cal).fillna(1.0).clip(0.0, 1.0).to_numpy(dtype=np.float64)

    amt_np = panels.amount_yuan.to_numpy(dtype=np.float64, copy=False)
    adj_close_np = panels.adj_close.to_numpy(dtype=np.float64, copy=False)
    adj_open_np = panels.adj_open.to_numpy(dtype=np.float64, copy=False)
    raw_close_np = panels.raw_close.to_numpy(dtype=np.float64, copy=False)
    raw_open_np = panels.raw_open.to_numpy(dtype=np.float64, copy=False)
    lim_up_np = panels.limit_up_open.to_numpy(dtype=bool, copy=False)
    lim_dn_np = panels.limit_down_open.to_numpy(dtype=bool, copy=False)

    halted_thresh = max(1, int(cfg.max_consec_halted_days))

    sc_slip = (cfg.sc_slip_rt_bps / 10_000.0) * 0.5
    def_slip = (cfg.def_slip_rt_bps / 10_000.0) * 0.5
    daily_cash_rate = (1.0 + cfg.cash_yield_annual) ** (1.0 / 252.0) - 1.0 if cfg.cash_yield_annual > 0.0 else 0.0

    sc_ctor = CascadeConfig(top_k=cfg.sc_top_k, n_drop=cfg.sc_n_drop, hold_thresh=cfg.sc_hold_thresh)

    # Single RMB cash balance + separate real-share ledgers for small-cap & defensive CSI300 sleeves
    cash = float(cfg.capital)
    sc_shares = np.zeros(n_stocks, dtype=np.float64)
    sc_hold_days = np.zeros(n_stocks, dtype=np.int32)
    def_shares = np.zeros(n_stocks, dtype=np.float64)
    def_hold_days = np.zeros(n_stocks, dtype=np.int32)

    last_adj_close = np.full(n_stocks, np.nan, dtype=np.float64)
    last_raw_close = np.full(n_stocks, np.nan, dtype=np.float64)
    has_seen_valid = np.zeros(n_stocks, dtype=bool)
    consec_halted = np.zeros(n_stocks, dtype=np.int32)
    for t_pre in range(start_i):
        c_p = adj_close_np[t_pre]
        ok_c = np.isfinite(c_p) & (c_p > 0.0)
        last_adj_close[ok_c] = c_p[ok_c]
        r_p = raw_close_np[t_pre]
        ok_r = np.isfinite(r_p) & (r_p > 0.0)
        last_raw_close[ok_r] = r_p[ok_r]
        trad_pre = np.isfinite(amt_np[t_pre]) & (amt_np[t_pre] > 0.0) & ok_c
        has_seen_valid |= trad_pre
        consec_halted = np.where(trad_pre, 0, np.where(has_seen_valid, consec_halted + 1, 0))

    nav_arr = np.ones(n_sim, dtype=np.float64) * float(cfg.capital)
    turn_arr = np.zeros(n_sim, dtype=np.float64)
    exp_arr = np.zeros(n_sim, dtype=np.float64)
    sc_exp_arr = np.zeros(n_sim, dtype=np.float64)
    def_exp_arr = np.zeros(n_sim, dtype=np.float64)
    cash_ratio_arr = np.ones(n_sim, dtype=np.float64)
    sc_npos_arr = np.zeros(n_sim, dtype=np.int32)
    def_npos_arr = np.zeros(n_sim, dtype=np.int32)
    def_active_days = 0

    # Counters
    sc_buy_trades = 0
    sc_sell_trades = 0
    def_buy_trades = 0
    def_sell_trades = 0
    total_comm_rmb = 0.0
    total_stamp_rmb = 0.0
    total_slip_rmb = 0.0
    sc_star_skips = 0
    sc_main_skips = 0
    def_high_price_skips = 0
    def_star_skips = 0
    lim_up_skips = 0
    lim_dn_locks = 0
    delist_closes = 0

    for k, t in enumerate(range(start_i, end_i + 1)):
        ao = adj_open_np[t]
        ro = raw_open_np[t]
        ac = adj_close_np[t]
        rc = raw_close_np[t]
        amt_t = amt_np[t]

        valid_open = np.isfinite(ao) & (ao > 0.0) & np.isfinite(ro) & (ro > 0.0)
        tradable = np.isfinite(amt_t) & (amt_t > 0.0) & valid_open
        has_seen_valid |= tradable
        consec_halted = np.where(tradable, 0, np.where(has_seen_valid, consec_halted + 1, 0))
        can_buy = tradable & (~lim_up_np[t])
        can_sell = tradable & (~lim_dn_np[t])

        open_mark = np.where(valid_open, ao, last_adj_close)
        open_mark = np.where(np.isfinite(open_mark) & (open_mark > 0.0), open_mark, 0.0)

        day_buy_notl = 0.0
        day_sell_notl = 0.0
        sc_bought_today = np.zeros(n_stocks, dtype=bool)
        def_bought_today = np.zeros(n_stocks, dtype=bool)

        def _force_delist(
            sh_arr: np.ndarray,
            hd_arr: np.ndarray,
            slip: float,
            is_sc: bool,
            _consec_halted: np.ndarray = consec_halted,
            _open_mark: np.ndarray = open_mark,
        ) -> None:
            nonlocal cash, day_sell_notl, total_comm_rmb, total_stamp_rmb, total_slip_rmb, delist_closes, sc_sell_trades, def_sell_trades
            for j in np.where(sh_arr > 1e-12)[0]:
                if _consec_halted[j] >= halted_thresh:
                    gross = sh_arr[j] * _open_mark[j]
                    fill_g = gross * (1.0 - slip) * (1.0 - cfg.delist_haircut)
                    comm = max(cfg.min_comm, fill_g * cfg.sell_comm_rate) if fill_g > 0 else 0.0
                    stamp = fill_g * cfg.stamp_duty if fill_g > 0 else 0.0
                    cash += max(0.0, fill_g - comm - stamp)
                    day_sell_notl += fill_g
                    total_comm_rmb += comm
                    total_stamp_rmb += stamp
                    total_slip_rmb += gross * slip
                    sh_arr[j] = 0.0
                    hd_arr[j] = 0
                    delist_closes += 1
                    if is_sc:
                        sc_sell_trades += 1
                    else:
                        def_sell_trades += 1

        _force_delist(sc_shares, sc_hold_days, sc_slip, True)
        _force_delist(def_shares, def_hold_days, def_slip, False)

        pre_sc_eq = float(np.sum(sc_shares[sc_shares > 1e-12] * open_mark[sc_shares > 1e-12]))
        pre_def_eq = float(np.sum(def_shares[def_shares > 1e-12] * open_mark[def_shares > 1e-12]))
        pre_nav = cash + pre_sc_eq + pre_def_eq

        def _sell_shares(
            sh_arr: np.ndarray,
            hd_arr: np.ndarray,
            j: int,
            qty_adj: float,
            slip: float,
            is_sc: bool,
            _ao: np.ndarray = ao,
        ) -> bool:
            nonlocal cash, day_sell_notl, total_comm_rmb, total_stamp_rmb, total_slip_rmb, sc_sell_trades, def_sell_trades
            if qty_adj <= 1e-12:
                return False
            gross_mid = qty_adj * float(_ao[j])
            fill_notl = gross_mid * (1.0 - slip)
            comm = max(cfg.min_comm, fill_notl * cfg.sell_comm_rate)
            stamp = fill_notl * cfg.stamp_duty
            cash += fill_notl - comm - stamp
            sh_arr[j] -= qty_adj
            if sh_arr[j] <= 1e-12:
                sh_arr[j] = 0.0
                hd_arr[j] = 0
            day_sell_notl += fill_notl
            total_comm_rmb += comm
            total_stamp_rmb += stamp
            total_slip_rmb += gross_mid * slip
            if is_sc:
                sc_sell_trades += 1
            else:
                def_sell_trades += 1
            return True

        def _buy_shares(
            sh_arr: np.ndarray,
            bought_arr: np.ndarray,
            j: int,
            budget: float,
            slip: float,
            is_sc: bool,
            _ro: np.ndarray = ro,
            _ao: np.ndarray = ao,
        ) -> bool:
            nonlocal cash, day_buy_notl, total_comm_rmb, total_slip_rmb
            nonlocal sc_buy_trades, def_buy_trades, sc_star_skips, sc_main_skips, def_star_skips, def_high_price_skips
            bud = min(budget, cash)
            if bud <= 1e-6:
                return False
            raw_p = float(_ro[j])
            adj_p = float(_ao[j])
            n_raw, notl, comm = calc_buy_lot_order(
                code=codes[j],
                budget=bud,
                unit_raw_px=raw_p * (1.0 + slip),
                buy_comm_rate=cfg.buy_comm_rate,
                min_comm=cfg.min_comm,
            )
            if n_raw <= 0:
                if is_sc:
                    if is_star_code(codes[j]):
                        sc_star_skips += 1
                    else:
                        sc_main_skips += 1
                else:
                    if is_star_code(codes[j]):
                        def_star_skips += 1
                    else:
                        def_high_price_skips += 1
                return False
            eff_factor = adj_p / raw_p
            qty_adj = float(n_raw) / eff_factor
            cash -= notl + comm
            if sh_arr[j] <= 1e-12:
                bought_arr[j] = True
            sh_arr[j] += qty_adj
            day_buy_notl += notl
            total_comm_rmb += comm
            total_slip_rmb += float(n_raw) * raw_p * slip
            if is_sc:
                sc_buy_trades += 1
            else:
                def_buy_trades += 1
            return True

        # Strictly causal T-1 close signals -> execute at day t Open
        if t > 0 and pre_nav > 1e-6:
            target_sc_exp = float(exp_np[t - 1])
            target_def_exp = max(0.0, 1.0 - target_sc_exp)
            target_sc_budget = pre_nav * target_sc_exp
            target_def_budget = pre_nav * target_def_exp

            prev_rc = raw_close_np[t - 1]
            causal_rc = np.where(np.isfinite(prev_rc) & (prev_rc > 0.0), prev_rc, last_raw_close)

            sc_sig_prev = sc_score_np[t - 1]
            sc_elig_prev = sc_buy_elig_np[t - 1]
            sc_hold_prev = sc_hold_elig_np[t - 1]
            has_sc_sig = bool(np.any(sc_elig_prev & np.isfinite(sc_sig_prev)))

            def_sig_prev = def_score_np[t - 1]
            def_elig_prev = def_elig_np[t - 1]
            has_def_sig = bool(np.any(def_elig_prev))

            if target_def_exp > 1e-6 and has_def_sig:
                def_active_days += 1

            # --- PHASE A: ALL SELLS & TRIMS FIRST (both sleeves) to free RMB cash ---
            # A1. Small-cap sells (full liquidation if target_sc_exp == 0, else Cascade drops + exposure step-down trims)
            sc_held_idxs = [int(j) for j in np.where(sc_shares > 1e-12)[0]]
            sc_unheld_ranked: list[int] = []
            if target_sc_exp <= 1e-6:
                for j in sc_held_idxs:
                    if sc_hold_days[j] < 1:
                        continue
                    if not can_sell[j]:
                        lim_dn_locks += 1
                        continue
                    _sell_shares(sc_shares, sc_hold_days, j, sc_shares[j], sc_slip, True)
            elif has_sc_sig:
                slot_sc_est = target_sc_budget / max(cfg.sc_top_k, 1)
                sc_elig_eff = sc_elig_prev.copy()
                sc_held_set = set(sc_held_idxs)
                cand_sc = np.where(sc_elig_prev & np.isfinite(sc_sig_prev))[0]
                if len(cand_sc) > 0:
                    sc_vals = sc_sig_prev[cand_sc]
                    top_n = min(len(cand_sc), cfg.sc_top_k + cfg.sc_n_drop + 20)
                    for j_c in cand_sc[np.lexsort((cand_sc, -sc_vals))[:top_n]]:
                        j_ci = int(j_c)
                        if j_ci in sc_held_set:
                            continue
                        px_e = float(causal_rc[j_ci])
                        if not (np.isfinite(px_e) and px_e > 0.0):
                            continue
                        min_sh = 200.0 if is_star_code(codes[j_ci]) else 100.0
                        min_n = min_sh * px_e * (1.0 + sc_slip)
                        if min_n + max(cfg.min_comm, min_n * cfg.buy_comm_rate) > slot_sc_est + 1e-9:
                            sc_elig_eff[j_ci] = False
                sc_sells, _ = cascade_step_decision(
                    sc_held_idxs, sc_hold_days, sc_sig_prev, sc_elig_eff, sc_hold_prev, codes, sc_ctor
                )
                # Full ranked unheld list for actual slot filling
                sc_unheld_all = [int(j) for j in cand_sc if int(j) not in sc_held_set]
                sc_unheld_ranked = sorted(sc_unheld_all, key=lambda j: (-float(sc_sig_prev[j]), codes[j]))
                for j in sc_sells:
                    if sc_hold_days[j] < 1:
                        continue
                    if not can_sell[j]:
                        lim_dn_locks += 1
                        continue
                    _sell_shares(sc_shares, sc_hold_days, j, sc_shares[j], sc_slip, True)

                # Proportional integer-lot trim if small-cap exposure stepped down
                rem_sc = [int(j) for j in np.where(sc_shares > 1e-12)[0]]
                cur_sc_eq = float(np.sum(sc_shares[rem_sc] * open_mark[rem_sc])) if rem_sc else 0.0
                if cur_sc_eq > target_sc_budget * (1.0 + cfg.exposure_deadband) and rem_sc:
                    ratio = target_sc_budget / cur_sc_eq
                    for j in rem_sc:
                        if sc_hold_days[j] < 1:
                            continue
                        if not can_sell[j]:
                            lim_dn_locks += 1
                            continue
                        eff_f = float(ao[j] / ro[j])
                        cur_raw = sc_shares[j] * eff_f
                        raw_sell = calc_sell_lot_order(codes[j], cur_raw * (1.0 - ratio), cur_raw, sell_all=False)
                        if raw_sell > 0.0:
                            _sell_shares(sc_shares, sc_hold_days, j, min(sc_shares[j], raw_sell / eff_f), sc_slip, True)

            # A2. Defensive CSI300 V3+V1 sells (liquidate when target_def_exp == 0, else Cascade + trims)
            def_held_idxs = [int(j) for j in np.where(def_shares > 1e-12)[0]]
            def_unheld_ranked: list[int] = []
            k_def = _resolve_def_k(cfg.def_k_mode, target_def_budget) if target_def_exp > 1e-6 else 0
            if target_def_exp <= 1e-6 or not has_def_sig:
                for j in def_held_idxs:
                    if def_hold_days[j] < 1:
                        continue
                    if not can_sell[j]:
                        lim_dn_locks += 1
                        continue
                    _sell_shares(def_shares, def_hold_days, j, def_shares[j], def_slip, False)
            else:
                n_drop_def = max(1, k_def // 5)
                def_ctor = CascadeConfig(top_k=k_def, n_drop=n_drop_def, hold_thresh=cfg.def_hold_thresh)
                slot_def_est = target_def_budget / max(k_def, 1)
                def_elig_eff = def_elig_prev.copy()
                def_held_set = set(def_held_idxs)
                cand_def = np.where(def_elig_prev)[0]
                if len(cand_def) > 0:
                    d_vals = def_sig_prev[cand_def]
                    top_dn = min(len(cand_def), k_def + n_drop_def + 30)
                    for j_c in cand_def[np.lexsort((cand_def, -d_vals))[:top_dn]]:
                        j_ci = int(j_c)
                        if j_ci in def_held_set:
                            continue
                        px_e = float(causal_rc[j_ci])
                        if not (np.isfinite(px_e) and px_e > 0.0):
                            continue
                        min_sh = 200.0 if is_star_code(codes[j_ci]) else 100.0
                        min_n = min_sh * px_e * (1.0 + def_slip)
                        if min_n + max(cfg.min_comm, min_n * cfg.buy_comm_rate) > slot_def_est + 1e-9:
                            def_elig_eff[j_ci] = False
                def_sells, _ = cascade_step_decision(
                    def_held_idxs, def_hold_days, def_sig_prev, def_elig_eff, def_elig_prev, codes, def_ctor
                )
                def_unheld_all = [int(j) for j in cand_def if int(j) not in def_held_set]
                def_unheld_ranked = sorted(def_unheld_all, key=lambda j: (-float(def_sig_prev[j]), codes[j]))
                for j in def_sells:
                    if def_hold_days[j] < 1:
                        continue
                    if not can_sell[j]:
                        lim_dn_locks += 1
                        continue
                    _sell_shares(def_shares, def_hold_days, j, def_shares[j], def_slip, False)

                # If defensive budget stepped down (e.g. 65% -> 30%), trim remaining defensive holdings in 100-share lots
                rem_def = [int(j) for j in np.where(def_shares > 1e-12)[0]]
                cur_def_eq = float(np.sum(def_shares[rem_def] * open_mark[rem_def])) if rem_def else 0.0
                if cur_def_eq > target_def_budget * (1.0 + cfg.exposure_deadband) and rem_def:
                    # If dynamic K_def shrank below len(rem_def), drop worst-ranked unlocked holdings first
                    if len(rem_def) > k_def:
                        rem_sorted_worst = sorted(
                            rem_def,
                            key=lambda j: (float(def_sig_prev[j]) if np.isfinite(def_sig_prev[j]) else -1e9, -int(def_hold_days[j])),
                        )
                        for j in rem_sorted_worst[: len(rem_def) - k_def]:
                            if def_hold_days[j] >= 1 and can_sell[j]:
                                _sell_shares(def_shares, def_hold_days, j, def_shares[j], def_slip, False)
                        rem_def = [int(j) for j in np.where(def_shares > 1e-12)[0]]
                        cur_def_eq = float(np.sum(def_shares[rem_def] * open_mark[rem_def])) if rem_def else 0.0
                    if cur_def_eq > target_def_budget * (1.0 + cfg.exposure_deadband) and rem_def:
                        ratio = target_def_budget / cur_def_eq
                        for j in rem_def:
                            if def_hold_days[j] < 1 or not can_sell[j]:
                                continue
                            eff_f = float(ao[j] / ro[j])
                            cur_raw = def_shares[j] * eff_f
                            raw_sell = calc_sell_lot_order(codes[j], cur_raw * (1.0 - ratio), cur_raw, sell_all=False)
                            if raw_sell > 0.0:
                                _sell_shares(def_shares, def_hold_days, j, min(def_shares[j], raw_sell / eff_f), def_slip, False)

            # --- PHASE B: ALL BUYS & TOP-UPS (strictly within available RMB cash) ---
            # B1. Small-cap buys & top-ups
            if target_sc_exp > 1e-6 and cash > 1e-6:
                rem_sc = [int(j) for j in np.where(sc_shares > 1e-12)[0]]
                cur_sc_eq = float(np.sum(sc_shares[rem_sc] * open_mark[rem_sc])) if rem_sc else 0.0
                sc_buy_slots = max(0, cfg.sc_top_k - len(rem_sc))
                if sc_buy_slots > 0 and sc_unheld_ranked:
                    avail_sc = max(0.0, target_sc_budget - cur_sc_eq)
                    base_sc_slot = min(target_sc_budget / max(cfg.sc_top_k, 1), avail_sc / sc_buy_slots)
                    filled = 0
                    for j in sc_unheld_ranked:
                        if filled >= sc_buy_slots or cash <= 1e-6:
                            break
                        if not can_buy[j]:
                            lim_up_skips += 1
                            continue
                        cur_sc_tmp = float(np.sum(sc_shares[sc_shares > 1e-12] * open_mark[sc_shares > 1e-12]))
                        rem_sc_add = max(0.0, target_sc_budget - cur_sc_tmp)
                        slot_b = min(base_sc_slot, rem_sc_add / (sc_buy_slots - filled), cash)
                        if slot_b <= 1e-6:
                            break
                        if _buy_shares(sc_shares, sc_bought_today, j, slot_b, sc_slip, True):
                            filled += 1

                # Top up existing small-cap holdings if exposure stepped up
                rem_sc = [int(j) for j in np.where(sc_shares > 1e-12)[0]]
                cur_sc_eq = float(np.sum(sc_shares[rem_sc] * open_mark[rem_sc])) if rem_sc else 0.0
                if (target_sc_budget - cur_sc_eq) > pre_nav * cfg.exposure_deadband and rem_sc and cash > 1e-6:
                    tgt_each = target_sc_budget / len(rem_sc)
                    for j in rem_sc:
                        if not can_buy[j] or cash <= 1e-6:
                            continue
                        need_v = tgt_each - sc_shares[j] * open_mark[j]
                        if need_v > 1e-6:
                            _buy_shares(sc_shares, sc_bought_today, j, min(need_v, cash), sc_slip, True)

            # B2. Defensive CSI300 V3+V1 buys & top-ups (real 100-share integer lots!)
            if target_def_exp > 1e-6 and has_def_sig and k_def > 0 and cash > 1e-6:
                rem_def = [int(j) for j in np.where(def_shares > 1e-12)[0]]
                cur_def_eq = float(np.sum(def_shares[rem_def] * open_mark[rem_def])) if rem_def else 0.0
                def_buy_slots = max(0, k_def - len(rem_def))
                if def_buy_slots > 0 and def_unheld_ranked:
                    avail_def = max(0.0, target_def_budget - cur_def_eq)
                    base_def_slot = min(target_def_budget / max(k_def, 1), avail_def / def_buy_slots)
                    filled_d = 0
                    for j in def_unheld_ranked:
                        if filled_d >= def_buy_slots or cash <= 1e-6:
                            break
                        if not can_buy[j]:
                            lim_up_skips += 1
                            continue
                        cur_def_tmp = float(np.sum(def_shares[def_shares > 1e-12] * open_mark[def_shares > 1e-12]))
                        rem_def_add = max(0.0, target_def_budget - cur_def_tmp)
                        slot_d = min(max(base_def_slot, rem_def_add / (def_buy_slots - filled_d)), cash)
                        if slot_d <= 1e-6:
                            break
                        if _buy_shares(def_shares, def_bought_today, j, slot_d, def_slip, False):
                            filled_d += 1

                # Top up existing defensive CSI300 holdings if defensive budget stepped up
                rem_def = [int(j) for j in np.where(def_shares > 1e-12)[0]]
                cur_def_eq = float(np.sum(def_shares[rem_def] * open_mark[rem_def])) if rem_def else 0.0
                if (target_def_budget - cur_def_eq) > pre_nav * cfg.exposure_deadband and rem_def and cash > 1e-6:
                    tgt_each_d = target_def_budget / len(rem_def)
                    for j in rem_def:
                        if not can_buy[j] or cash <= 1e-6:
                            continue
                        need_v = tgt_each_d - def_shares[j] * open_mark[j]
                        if need_v > 1e-6:
                            _buy_shares(def_shares, def_bought_today, j, min(need_v, cash), def_slip, False)

        # --- Close-of-Day Mark-to-Market, Idle Cash MMF Yield & Hold-Days Update ---
        if k > 0 and daily_cash_rate > 0.0 and cash > 0.0:
            cash *= 1.0 + daily_cash_rate

        valid_c = np.isfinite(ac) & (ac > 0.0)
        last_adj_close[valid_c] = ac[valid_c]
        valid_rc = np.isfinite(rc) & (rc > 0.0)
        last_raw_close[valid_rc] = rc[valid_rc]

        close_mark = np.where(np.isfinite(last_adj_close) & (last_adj_close > 0.0), last_adj_close, 0.0)
        sc_pos = sc_shares > 1e-12
        def_pos = def_shares > 1e-12
        sc_eq = float(np.sum(sc_shares[sc_pos] * close_mark[sc_pos])) if np.any(sc_pos) else 0.0
        def_eq = float(np.sum(def_shares[def_pos] * close_mark[def_pos])) if np.any(def_pos) else 0.0
        nav = cash + sc_eq + def_eq

        sc_hold_days = np.where(sc_pos, np.where(sc_bought_today, 1, sc_hold_days + 1), 0)
        def_hold_days = np.where(def_pos, np.where(def_bought_today, 1, def_hold_days + 1), 0)

        nav_arr[k] = nav
        turn_arr[k] = 0.5 * (day_buy_notl + day_sell_notl) / pre_nav if pre_nav > 1e-6 else 0.0
        sc_exp_arr[k] = sc_eq / nav if nav > 1e-6 else 0.0
        def_exp_arr[k] = def_eq / nav if nav > 1e-6 else 0.0
        exp_arr[k] = (sc_eq + def_eq) / nav if nav > 1e-6 else 0.0
        cash_ratio_arr[k] = cash / nav if nav > 1e-6 else 1.0
        sc_npos_arr[k] = int(np.sum(sc_pos))
        def_npos_arr[k] = int(np.sum(def_pos))

    nav_norm = pd.Series(nav_arr / float(cfg.capital), index=dates, name="nav")
    nav_rmb = pd.Series(nav_arr, index=dates, name="nav_rmb")
    turn_s = pd.Series(turn_arr, index=dates, name="turnover")
    exp_s = pd.Series(exp_arr, index=dates, name="exposure")
    sc_exp_s = pd.Series(sc_exp_arr, index=dates, name="sc_exposure")

    def_days_mask = def_npos_arr > 0
    avg_def_npos = float(np.mean(def_npos_arr[def_days_mask])) if np.any(def_days_mask) else 0.0
    avg_def_cash_pct = (
        float(np.mean(cash_ratio_arr[def_days_mask]) * 100.0) if np.any(def_days_mask) else float(np.mean(cash_ratio_arr) * 100.0)
    )

    stats = {
        "capital_rmb": cfg.capital,
        "final_nav_rmb": round(float(nav_arr[-1]), 2),
        "def_k_mode": str(cfg.def_k_mode),
        "min_comm": cfg.min_comm,
        "sc_buy_trades": sc_buy_trades,
        "sc_sell_trades": sc_sell_trades,
        "def_buy_trades": def_buy_trades,
        "def_sell_trades": def_sell_trades,
        "total_comm_rmb": round(total_comm_rmb, 2),
        "total_stamp_rmb": round(total_stamp_rmb, 2),
        "total_fees_rmb": round(total_comm_rmb + total_stamp_rmb, 2),
        "total_slip_rmb": round(total_slip_rmb, 2),
        "sc_star_skips": sc_star_skips,
        "sc_main_skips": sc_main_skips,
        "def_high_price_skips": def_high_price_skips,
        "def_star_skips": def_star_skips,
        "lim_up_skips": lim_up_skips,
        "lim_dn_locks": lim_dn_locks,
        "delist_closes": delist_closes,
        "avg_sc_npos": round(float(np.mean(sc_npos_arr[1:])), 2),
        "avg_def_npos_when_active": round(avg_def_npos, 2),
        "def_active_days": int(def_active_days),
        "avg_cash_pct": round(float(np.mean(cash_ratio_arr) * 100.0), 2),
        "avg_cash_pct_when_def_active": round(avg_def_cash_pct, 2),
    }

    return {
        "nav": nav_norm,
        "nav_rmb": nav_rmb,
        "turnover": turn_s,
        "exposure": exp_s,
        "stats": stats,
        "full": compute_metrics(nav_norm, turn_s, exp_s, stock_exposure=sc_exp_s),
        "is_2020_2022": compute_metrics(nav_norm, turn_s, exp_s, start="2020-01-02", end="2022-12-30", stock_exposure=sc_exp_s),
        "oos_2023_2026": compute_metrics(
            nav_norm, turn_s, exp_s, start="2023-01-03", end=cfg.end_date, stock_exposure=sc_exp_s
        ),
    }


# ---------------------------------------------------------------------------
# Built-in Causality, Lot-Skip & Cash-Conservation Self-Tests
# ---------------------------------------------------------------------------


def run_self_tests() -> None:
    """Verify strict T->T+1 causality, Moutai high-price skip, STAR 200-share rule, T+1 & ¥5 min math."""
    from small_cap_v2.tests.test_backtest_engine import make_synthetic_panels

    # 1. Moutai high-price skip + cash conservation + ¥5 min commission math
    codes = ["SH600001", "SH600519", "SH601318", "SH688001"]
    panels = make_synthetic_panels(n_days=12, codes=codes, flat_prices=True, base_price=10.0)
    # SH600519 (Moutai) = 1500 RMB (100sh = 150,000 RMB > 50,000 defensive slot -> MUST SKIP!)
    # SH601318 (PingAn) = 50 RMB (100sh = 5,000 RMB -> AFFORDABLE!)
    # SH688001 (STAR)   = 200 RMB (200sh = 40,000 RMB -> affordable if slot >= 40k, else skipped!)
    for c, px in [("SH600001", 10.0), ("SH600519", 1500.0), ("SH601318", 50.0), ("SH688001", 200.0)]:
        panels.raw_open[c] = px
        panels.raw_close[c] = px
        panels.adj_open[c] = px
        panels.adj_close[c] = px
    panels.adj_ret = panels.adj_close.pct_change(fill_method=None)

    sc_score = pd.DataFrame({"SH600001": 10.0, "SH600519": np.nan, "SH601318": np.nan, "SH688001": np.nan}, index=panels.cal)
    sc_elig = sc_score.notna()
    # Defensive ranks Moutai (#1) > SH688001 (#2) > PingAn (#3)
    def_score = pd.DataFrame({"SH600001": np.nan, "SH600519": 10.0, "SH688001": 8.0, "SH601318": 5.0}, index=panels.cal)

    # Exposure: 100% SC on Days 0..2, drops to 50% SC / 50% Def on Days 3..6, back to 100% SC on Days 7..11
    exp_s = pd.Series(1.0, index=panels.cal)
    exp_s.iloc[3:7] = 0.50

    cap = 50_000.0  # 50% def = 25,000 RMB (K_def=1 -> 25k slot -> skips Moutai 150k & STAR 40k, buys PingAn 5k lots!)
    cfg = DualLotConfig(
        capital=cap,
        start_date=str(panels.cal[0].date()),
        end_date=str(panels.cal[-1].date()),
        sc_top_k=1,
        sc_n_drop=1,
        sc_hold_thresh=1,
        sc_slip_rt_bps=0.0,
        def_k_mode=1,
        def_hold_thresh=1,
        def_slip_rt_bps=0.0,
        min_comm=5.0,
        cash_yield_annual=0.0,
    )
    r1 = run_dual_lot_backtest(panels, sc_score, sc_elig, sc_elig, def_score, exp_s, cfg)
    st = r1["stats"]
    assert st["def_high_price_skips"] >= 1, f"Expected Moutai skip, got {st}"
    assert st["def_star_skips"] >= 1, f"Expected STAR 200-share skip, got {st}"
    assert st["def_buy_trades"] >= 1, "Expected fallback buy of SH601318"
    # Exact cash conservation on zero-return flat prices: initial_cash - final_nav == exact total fees!
    assert abs((cap - st["final_nav_rmb"]) - st["total_fees_rmb"]) < 1e-4, (
        f"Cash conservation violated: cap-nav={cap - st['final_nav_rmb']} vs fees={st['total_fees_rmb']}"
    )

    # 2. Strict T -> T+1 causality check (mutate all prices/signals strictly AFTER day T=5)
    panels_a = make_synthetic_panels(n_days=20, codes=codes, seed=101)
    panels_b = make_synthetic_panels(n_days=20, codes=codes, seed=101)
    rng = np.random.default_rng(102)
    sc_s_a = pd.DataFrame(rng.normal(size=(20, 4)), index=panels_a.cal, columns=codes)
    def_s_a = pd.DataFrame(rng.normal(size=(20, 4)), index=panels_a.cal, columns=codes)
    sc_s_b, def_s_b = sc_s_a.copy(), def_s_a.copy()
    exp_a = pd.Series(np.where(np.arange(20) % 6 < 3, 0.35, 1.0), index=panels_a.cal)
    exp_b = exp_a.copy()

    cut = 10
    sc_s_b.iloc[cut + 1 :] *= -5.0
    def_s_b.iloc[cut + 1 :] *= -5.0
    exp_b.iloc[cut + 1 :] = 0.35
    for attr in ("raw_open", "raw_close", "adj_open", "adj_close"):
        getattr(panels_b, attr).iloc[cut + 1 :] *= 1.6
    panels_b.adj_ret = panels_b.adj_close.pct_change(fill_method=None)
    panels_b._last_valid_idx = None

    elig_all = pd.DataFrame(True, index=panels_a.cal, columns=codes)
    cfg_c = DualLotConfig(
        capital=250_000.0,
        start_date=str(panels_a.cal[0].date()),
        end_date=str(panels_a.cal[-1].date()),
        sc_top_k=2,
        sc_n_drop=1,
        sc_hold_thresh=2,
        def_k_mode=2,
        def_hold_thresh=2,
        min_comm=5.0,
    )
    ra = run_dual_lot_backtest(panels_a, sc_s_a, elig_all, elig_all, def_s_a, exp_a, cfg_c)
    rb = run_dual_lot_backtest(panels_b, sc_s_b, elig_all, elig_all, def_s_b, exp_b, cfg_c)
    np.testing.assert_allclose(ra["nav_rmb"].iloc[: cut + 1].to_numpy(), rb["nav_rmb"].iloc[: cut + 1].to_numpy(), rtol=0, atol=1e-9)
    print("[self-test] PASS: strict T->T+1 causality, Moutai/STAR lot skips, cash conservation, ¥5 min math verified.")


# ---------------------------------------------------------------------------
# Full 25w & 50w Verification Matrix
# ---------------------------------------------------------------------------


def _fmt_pct(v: Any) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{float(v):+.2f}%"


def _fmt_num(v: Any, d: int = 2) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{float(v):.{d}f}"


def main() -> None:
    t0 = time.time()
    run_self_tests()

    print("[dual-lot] Loading V2 panels, GBDT OOF predictions & CSI300 V3+V1 live signals...")
    panels = load_v2_panels(raw_cache_dir=RAW_CACHE_DIR, v2_cache_dir=V2_CACHE_DIR)
    cal = panels.cal
    codes = panels.codes
    end_date = str(cal[-1].date())

    masks = compute_eligibility_masks(panels)
    regime_df = build_causal_regime_frame(panels, pool_bot400=masks["pool_bot400"])
    ext_navs = load_external_strategy_navs()

    # Reconstruct exact Stage-1 GBDT Track A signal: gbdt_clean_open -> Bot800_AllA MineSweep25 + Size
    gdf = pd.read_parquet(V2_CACHE_DIR / "pred_gbdt_oof.parquet", columns=["date", "code", "lgb_open_3d", "cat_open_3d"])
    lgb_3d = pivot_flat_predictions(gdf, "lgb_open_3d", cal, codes)
    cat_3d = pivot_flat_predictions(gdf, "cat_open_3d", cal, codes)
    gbdt_clean_open = (
        0.5 * cs_zscore_panel(lgb_3d, masks["tradable"]).fillna(0.0)
        + 0.5 * cs_zscore_panel(cat_3d, masks["tradable"]).fillna(0.0)
    ).where(lgb_3d.notna() & cat_3d.notna())

    pool800 = (masks["pool_bot800"] & gbdt_clean_open.notna()).fillna(False)
    rk800 = cs_rank_pct(gbdt_clean_open, pool800)
    sc_score_df = (-panels.circ_mv).where(pool800)
    sc_buy_elig_df = (pool800 & (rk800 > 0.25)).fillna(False)
    sc_hold_elig_df = masks["hold_safe"]

    # Load real per-stock CSI300 V3+V1 OOS signals
    csi_sig_raw = pd.read_parquet(CSI300_V3_SIGNALS_PATH, columns=["v3_v1_open_50_50"])
    def_score_df = pivot_flat_predictions(csi_sig_raw, "v3_v1_open_50_50", cal, codes)

    overlays = {
        "B0_SlowMA60_120": overlay_legacy_slow_ma(regime_df),
        "B3_Composite": overlay_composite_brake_trend(regime_df),
    }

    results: dict[str, Any] = {
        "meta": {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "start_date": "2020-01-02",
            "end_date": end_date,
            "small_cap_strategy": "V2_GBDT_clean_open Bot800_AllA MineSweep25+Size Cascade_K20_D2_H5 (NextOpen, 30bps RT)",
            "defensive_csi300_strategy": "CSI300 V3+V1 real 100-share lots from v3_live_signals.parquet (v3_v1_open_50_50, NextOpen, 10bps RT)",
            "cash_mmf_annual": 0.02,
        },
        "experiments": {},
    }

    sc_ctor = CascadeConfig(top_k=20, n_drop=2, hold_thresh=5)

    for ov_name, exp_s in overlays.items():
        results["experiments"][ov_name] = {}
        for cap in (250_000.0, 500_000.0):
            cap_lbl = f"{int(cap // 10_000)}w"
            for mc in (5.0, 0.0):
                mc_lbl = "min5" if mc > 0 else "mian5"
                bucket = f"{cap_lbl}_{mc_lbl}"
                results["experiments"][ov_name][bucket] = {}
                print(f"[dual-lot] Running {ov_name} | {bucket} ...")

                # 1. Baseline: Fractional NAV proxy for CSI300 V3+V1 (gbdt_stage1 setup)
                sl_v3_proxy = build_defensive_sleeve(
                    exp_s, "csi300_v3v1", panels, csi300_v3v1_nav=ext_navs["csi300_v3v1_full"], mmf_annual=0.02
                )
                bt_proxy = run_cash_lot_backtest(
                    panels=panels,
                    score_df=sc_score_df,
                    elig_df=sc_buy_elig_df,
                    ctor=sc_ctor,
                    cfg=CashLotSimConfig(
                        capital=cap,
                        exec_mode="NextOpen",
                        start_date="2020-01-02",
                        end_date=end_date,
                        slip_rt_bps=30.0,
                        min_comm=mc,
                        defensive_cost=sl_v3_proxy["defensive_cost"],
                        cash_yield_annual=sl_v3_proxy["cash_yield_annual"],
                    ),
                    hold_elig_df=sc_hold_elig_df,
                    exposure_s=exp_s,
                    defensive_weights=sl_v3_proxy["defensive_weights"],
                    defensive_ret=sl_v3_proxy["defensive_ret"],
                )
                results["experiments"][ov_name][bucket]["1_Proxy_CSI300_V3V1_NAV"] = {
                    "full": bt_proxy["metrics_full"],
                    "is_2020_2022": bt_proxy["metrics_is_2020_2022"],
                    "oos_2023_2026": bt_proxy["metrics_oos_2023_2026"],
                    "stats": bt_proxy["stats"],
                }

                # 2. Real Dual-Lot CSI300 V3+V1 across K_def = 4, 6, 8, 10, 20, dynamic_20k_slot
                for k_def in (4, 6, 8, 10, 20, "dynamic_20k_slot"):
                    lbl = f"2_RealLot_V3V1_K{k_def}" if isinstance(k_def, int) else "2_RealLot_V3V1_Dyn20k"
                    bt_dl = run_dual_lot_backtest(
                        panels=panels,
                        sc_score_df=sc_score_df,
                        sc_buy_elig_df=sc_buy_elig_df,
                        sc_hold_elig_df=sc_hold_elig_df,
                        def_score_df=def_score_df,
                        exposure_s=exp_s,
                        cfg=DualLotConfig(
                            capital=cap,
                            start_date="2020-01-02",
                            end_date=end_date,
                            def_k_mode=k_def,  # type: ignore[arg-type]
                            min_comm=mc,
                        ),
                    )
                    results["experiments"][ov_name][bucket][lbl] = {
                        "full": bt_dl["full"],
                        "is_2020_2022": bt_dl["is_2020_2022"],
                        "oos_2023_2026": bt_dl["oos_2023_2026"],
                        "stats": bt_dl["stats"],
                    }

                # 3. Real Dual-Lot CSI300 ETF (SH000300, 5 bps RT slip, bull-gated + 2% MMF idle)
                sl_etf = build_defensive_sleeve(exp_s, "csi300_index", panels, mmf_annual=0.02, gate_csi300_bull=True)
                bt_etf = run_cash_lot_backtest(
                    panels=panels,
                    score_df=sc_score_df,
                    elig_df=sc_buy_elig_df,
                    ctor=sc_ctor,
                    cfg=CashLotSimConfig(
                        capital=cap,
                        exec_mode="NextOpen",
                        start_date="2020-01-02",
                        end_date=end_date,
                        slip_rt_bps=30.0,
                        min_comm=mc,
                        defensive_cost=0.00025 + 0.00011,  # 2.5bps 1-way slip (5bps RT) + 1.1bps ETF comm
                        cash_yield_annual=0.02,
                    ),
                    hold_elig_df=sc_hold_elig_df,
                    exposure_s=exp_s,
                    defensive_weights=sl_etf["defensive_weights"],
                    defensive_ret=sl_etf["defensive_ret"],
                )
                results["experiments"][ov_name][bucket]["3_RealLot_CSI300_ETF"] = {
                    "full": bt_etf["metrics_full"],
                    "is_2020_2022": bt_etf["metrics_is_2020_2022"],
                    "oos_2023_2026": bt_etf["metrics_oos_2023_2026"],
                    "stats": bt_etf["stats"],
                }

                # 4. Real Dual-Lot Cash / 2% MMF
                sl_mmf = build_defensive_sleeve(exp_s, "cash_mmf", panels, mmf_annual=0.02)
                bt_mmf = run_cash_lot_backtest(
                    panels=panels,
                    score_df=sc_score_df,
                    elig_df=sc_buy_elig_df,
                    ctor=sc_ctor,
                    cfg=CashLotSimConfig(
                        capital=cap,
                        exec_mode="NextOpen",
                        start_date="2020-01-02",
                        end_date=end_date,
                        slip_rt_bps=30.0,
                        min_comm=mc,
                        defensive_cost=0.0,
                        cash_yield_annual=0.02,
                    ),
                    hold_elig_df=sc_hold_elig_df,
                    exposure_s=exp_s,
                    defensive_weights=sl_mmf["defensive_weights"],
                    defensive_ret=sl_mmf["defensive_ret"],
                )
                results["experiments"][ov_name][bucket]["4_RealLot_Cash_2pctMMF"] = {
                    "full": bt_mmf["metrics_full"],
                    "is_2020_2022": bt_mmf["metrics_is_2020_2022"],
                    "oos_2023_2026": bt_mmf["metrics_oos_2023_2026"],
                    "stats": bt_mmf["stats"],
                }

    results["meta"]["elapsed_sec"] = round(time.time() - t0, 2)

    # Render Markdown report
    md_lines: list[str] = [
        "# 25w & 50w Exact Dual-Sleeve RMB Integer-Lot Verification Report",
        "",
        f"- **Generated (UTC)**: `{results['meta']['generated_at_utc']}` (`elapsed={results['meta']['elapsed_sec']}s`)",
        f"- **Small-Cap Sleeve**: `{results['meta']['small_cap_strategy']}`",
        f"- **Defensive CSI300 Stock Sleeve**: `{results['meta']['defensive_csi300_strategy']}`",
        "- **Self-Tests**: Passed strict `T -> T+1` causality, Moutai 150k high-price skip, STAR 200-share skip, cash conservation & ¥5 min commission math.",
        "",
    ]
    for ov_name, buckets in results["experiments"].items():
        md_lines.append(f"## Overlay: `{ov_name}`")
        md_lines.append("")
        for bucket, variants in buckets.items():
            md_lines.append(f"### Account: `{bucket}`")
            md_lines.append("")
            md_lines.append(
                "| Defensive Sleeve Variant | 7y CAGR | 7y Sh | OOS CAGR | OOS Sh | OOS MDD | OOS Cal | Q24 JF | Turn | Cash% | Avg Def Pos | Def Price Skips | Fees (RMB) |"
            )
            md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for v_name, v_data in variants.items():
                mf = v_data["full"]
                m4 = v_data["oos_2023_2026"]
                st = v_data["stats"]
                avg_dp = st.get("avg_def_npos_when_active", "—")
                avg_dp_s = _fmt_num(avg_dp, 1) if isinstance(avg_dp, (int, float)) else "—"
                skips = st.get("def_high_price_skips", "—")
                md_lines.append(
                    f"| `{v_name}` | {_fmt_pct(mf.get('cagr_252_pct'))} | {_fmt_num(mf.get('sharpe'))} "
                    f"| {_fmt_pct(m4.get('cagr_252_pct'))} | {_fmt_num(m4.get('sharpe'))} | {_fmt_pct(m4.get('mdd_pct'))} "
                    f"| {_fmt_num(m4.get('calmar'))} | {_fmt_pct(m4.get('quake_2024_jf_pct'))} | {_fmt_num(mf.get('ann_turnover'), 1)}x "
                    f"| {_fmt_num(st.get('avg_cash_pct'), 1)}% | {avg_dp_s} | {skips} | {st.get('total_fees_rmb', 0):,.0f} |"
                )
            md_lines.append("")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "dual_lot_25w_report.json"
    md_path = OUT_DIR / "dual_lot_25w_report.md"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text("\n".join(md_lines).rstrip() + "\n", encoding="utf-8")
    print(f"[dual-lot] Saved {json_path} & {md_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
