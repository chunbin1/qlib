"""Single-Account Shared-Cash Multi-Pillar Integer-Lot Engine (`CN SuperCore Stage 6`).

Simulates up to 4 A-share pillars simultaneously inside ONE RMB cash account (`50w` / `100w`):
  1. `M3 SuperMicro` (`K=6`, `100sh`/`200+1sh`, `30bp`/`60bp`/`20bp` RT, `5bp` sell stamp)
  2. `C4 SuperCatalyst` (`Dual20_3y` / `STAR`, `100sh`/`200+1sh`, `30bp`/`60bp`/`20bp` RT, `5bp` sell stamp)
  3. `CSI300 V4` (`V3+V1 + Stage 6 AlphaPilot`, Cascade, `10bp`/`20bp` RT, `5bp` sell stamp)
  4. `T2 CoreMacro_5` (`518880/513100/513500/513180/511260`, `100`-unit lots, `0` stamp, `10bp`/`20bp` RT)

Supports dynamic Margin/Macro Deleveraging Risk Budget (`macro_risk_mult[t-1]`) that scales down
equity sleeves during deleveraging/stress regimes and seamlessly rotates freed cash into `T2 CoreMacro_5`
with ZERO dead cash and strict `<= T-1` close -> `T` Open causality.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from cn_limit_lab.micro_limit.micro_limit_engine import (
    ANCHOR_DATE,
    FastMarketStore,
    calc_buy_lot_qty,
    calc_sell_lot_qty,
    precompute_daily_orders,
)
from cn_limit_lab.stage6.engine import (
    IS_START,
    OOS_END,
    Stage6PortfolioSpec,
    compute_nav_metrics,
    compute_yearly_breakdown,
)


@dataclass
class EquitySleeveInput:
    name: str
    score_np: np.ndarray
    buy_elig_np: np.ndarray
    hold_elig_np: np.ndarray
    pspec: Stage6PortfolioSpec
    exposure_s: pd.Series | np.ndarray
    slip_rt_bps: float = 30.0
    veto_mask_np: np.ndarray | None = None
    pre_ord: list[np.ndarray] | None = None


@dataclass(frozen=True)
class MultiPillarSimConfig:
    capital: float = 500_000.0
    start_date: str = IS_START
    end_date: str = OOS_END
    etf_slip_rt_bps: float = 10.0
    buy_comm_rate: float = 0.00011
    sell_comm_rate: float = 0.00011
    min_comm: float = 0.0  # 0.0 for 50w/100w mian5; 5.0 for min5
    stamp_duty: float = 0.0005
    cash_yield_annual: float = 0.02
    rebal_deadband: float = 0.06
    delist_haircut: float = 0.0
    max_consec_halted_days: int = 45
    phase_offset: int = 0


def run_supercore_multi_pillar_lot_sim(
    store: FastMarketStore,
    equity_sleeves: list[EquitySleeveInput],
    base_sleeve_weights: dict[str, float],
    t2_etf_weights_np: np.ndarray,
    cfg: MultiPillarSimConfig,
    *,
    macro_risk_mult_s: pd.Series | np.ndarray | None = None,
) -> dict[str, Any]:
    """Run exact single-account shared-cash multi-sleeve RMB integer-lot simulation.

    `base_sleeve_weights` maps each equity sleeve's `name` plus `"t2_macro"` to strategic weights
    summing to 1.0. On each day `t`, using strictly `t-1` signals:
      - Effective equity sleeve weight = `base_w[s] * sleeve_exp[s, t-1] * macro_risk_mult[t-1]`
      - Effective T2 Macro ETF weight = `1.0 - sum(effective_equity_weights)` (all idle/defensive capital
        flows automatically into T2 CoreMacro_5 100-unit integer lots!).
    """
    cal = store.cal
    codes = store.codes
    is_star = store.is_star
    ind_map = store.industry_map
    etf_st = store.etfs
    assert etf_st is not None, "Multi-pillar sim requires ETFPanelStore"

    n_cal = len(cal)
    n_stocks = len(codes)
    n_etfs = len(etf_st.codes)
    n_slv = len(equity_sleeves)

    mask = (cal >= pd.Timestamp(cfg.start_date)) & (cal <= pd.Timestamp(cfg.end_date))
    dates = cal[mask]
    if len(dates) == 0:
        raise ValueError(f"No trading dates in [{cfg.start_date}, {cfg.end_date}]")
    start_i = int(cal.get_loc(dates[0]))
    end_i = int(cal.get_loc(dates[-1]))
    n_sim = end_i - start_i + 1

    if macro_risk_mult_s is None:
        risk_mult = np.ones(n_cal, dtype=np.float64)
    elif isinstance(macro_risk_mult_s, pd.Series):
        risk_mult = macro_risk_mult_s.reindex(cal).fillna(1.0).clip(0.0, 1.0).to_numpy(dtype=np.float64)
    else:
        risk_mult = np.clip(np.asarray(macro_risk_mult_s, dtype=np.float64), 0.0, 1.0)

    slv_exps: list[np.ndarray] = []
    slv_base_w: list[float] = []
    slv_ords: list[list[np.ndarray]] = []
    for slv in equity_sleeves:
        if isinstance(slv.exposure_s, pd.Series):
            slv_exps.append(slv.exposure_s.reindex(cal).fillna(1.0).clip(0.0, 1.0).to_numpy(dtype=np.float64))
        else:
            slv_exps.append(np.clip(np.asarray(slv.exposure_s, dtype=np.float64), 0.0, 1.0))
        slv_base_w.append(float(base_sleeve_weights.get(slv.name, 0.0)))
        if slv.pre_ord is not None:
            slv_ords.append(slv.pre_ord)
        else:
            eff_el = slv.buy_elig_np & (~slv.veto_mask_np) if slv.veto_mask_np is not None else slv.buy_elig_np
            slv_ords.append(precompute_daily_orders(slv.score_np, eff_el))

    amt_np = store.amount_yuan
    adj_close_np = store.adj_close
    adj_open_np = store.adj_open
    raw_open_np = store.raw_open
    lim_up_np = store.limit_up_open
    lim_dn_np = store.limit_down_open
    consec_halted = np.zeros(n_stocks, dtype=np.int32)
    max_halt = max(1, int(cfg.max_consec_halted_days))

    etf_slip = (cfg.etf_slip_rt_bps / 10_000.0) * 0.5
    daily_cash_rate = (1.0 + cfg.cash_yield_annual) ** (1.0 / 252.0) - 1.0 if cfg.cash_yield_annual > 0.0 else 0.0
    anchor_pos = int(pd.DatetimeIndex(cal).searchsorted(ANCHOR_DATE))

    cash = float(cfg.capital)
    sh_ledgers = [np.zeros(n_stocks, dtype=np.float64) for _ in range(n_slv)]
    hd_ledgers = [np.zeros(n_stocks, dtype=np.int32) for _ in range(n_slv)]
    reb_steps = [0 for _ in range(n_slv)]
    etf_shares = np.zeros(n_etfs, dtype=np.float64)
    etf_hold_days = np.zeros(n_etfs, dtype=np.int32)

    last_adj_close = np.full(n_stocks, np.nan, dtype=np.float64)
    for t_pre in range(start_i):
        c_p = adj_close_np[t_pre]
        ok_c = np.isfinite(c_p) & (c_p > 0.0)
        last_adj_close[ok_c] = c_p[ok_c]
        amt_pre = amt_np[t_pre]
        active_pre = np.isfinite(amt_pre) & (amt_pre > 0.0) & ok_c
        consec_halted = np.where(active_pre, 0, consec_halted + 1)

    last_etf_adj = np.full(n_etfs, np.nan, dtype=np.float64)
    for t_pre in range(start_i):
        ec_p = etf_st.adj_close[t_pre]
        ok_e = np.isfinite(ec_p) & (ec_p > 0.0)
        last_etf_adj[ok_e] = ec_p[ok_e]

    nav_arr = np.ones(n_sim, dtype=np.float64) * float(cfg.capital)
    turn_arr = np.zeros(n_sim, dtype=np.float64)
    eq_exp_arr = np.zeros(n_sim, dtype=np.float64)
    etf_exp_arr = np.zeros(n_sim, dtype=np.float64)
    total_comm = 0.0
    total_stamp = 0.0
    total_slip = 0.0
    delist_closes = 0

    def _ind_of(t_sig: int, j: int) -> int:
        if ind_map is None:
            return -1
        v = float(ind_map[t_sig, j])
        return int(v) if math.isfinite(v) and v >= 0.0 else -1

    for k, t in enumerate(range(start_i, end_i + 1)):
        ao = adj_open_np[t]
        ro = raw_open_np[t]
        ac = adj_close_np[t]
        amt_t = amt_np[t]
        valid_open = np.isfinite(ao) & (ao > 0.0) & np.isfinite(ro) & (ro > 0.0)
        tradable = np.isfinite(amt_t) & (amt_t > 0.0) & valid_open
        can_buy = tradable & (~lim_up_np[t])
        can_sell = tradable & (~lim_dn_np[t])
        open_mark = np.where(valid_open, ao.astype(np.float64), last_adj_close)
        open_mark = np.where(np.isfinite(open_mark) & (open_mark > 0.0), open_mark, 0.0)

        e_ao = etf_st.adj_open[t]
        e_ro = etf_st.raw_open[t]
        e_ac = etf_st.adj_close[t]
        e_valid = np.isfinite(e_ao) & (e_ao > 0.0) & np.isfinite(e_ro) & (e_ro > 0.0)
        e_open_mark = np.where(e_valid, e_ao, last_etf_adj)
        e_open_mark = np.where(np.isfinite(e_open_mark) & (e_open_mark > 0.0), e_open_mark, 0.0)

        day_buy = 0.0
        day_sell = 0.0

        def _sell_s(
            s_i: int,
            j: int,
            qty_adj: float,
            slip_side: float,
            *,
            exec_adj_px: float | None = None,
            _ao: np.ndarray = ao,
        ) -> bool:
            nonlocal cash, day_sell, total_comm, total_stamp, total_slip
            if qty_adj <= 1e-12:
                return False
            px = float(_ao[j]) if exec_adj_px is None else float(exec_adj_px)
            if not (math.isfinite(px) and px > 0.0):
                return False
            gross = qty_adj * px
            fill = gross * (1.0 - slip_side)
            comm = max(cfg.min_comm, fill * cfg.sell_comm_rate)
            stamp = fill * cfg.stamp_duty
            cash += fill - comm - stamp
            sh_ledgers[s_i][j] -= qty_adj
            if sh_ledgers[s_i][j] <= 1e-12:
                sh_ledgers[s_i][j] = 0.0
                hd_ledgers[s_i][j] = 0
            day_sell += fill
            total_comm += comm
            total_stamp += stamp
            total_slip += gross * slip_side
            return True

        def _buy_s(
            s_i: int,
            j: int,
            budget: float,
            slip_side: float,
            _ro: np.ndarray = ro,
            _ao: np.ndarray = ao,
        ) -> bool:
            nonlocal cash, day_buy, total_comm, total_slip
            bud = min(budget, cash)
            if bud <= 1e-6:
                return False
            raw_p = float(_ro[j])
            adj_p = float(_ao[j])
            n_raw, notl, comm = calc_buy_lot_qty(
                is_star=bool(is_star[j]),
                budget=bud,
                unit_raw_px=raw_p * (1.0 + slip_side),
                buy_comm_rate=cfg.buy_comm_rate,
                min_comm=cfg.min_comm,
            )
            if n_raw <= 0:
                return False
            qty_adj = float(n_raw) / (adj_p / raw_p)
            cash -= notl + comm
            sh_ledgers[s_i][j] += qty_adj
            day_buy += notl
            total_comm += comm
            total_slip += float(n_raw) * raw_p * slip_side
            return True

        def _sell_e(
            e_i: int,
            qty_adj: float,
            _e_valid: np.ndarray = e_valid,
            _e_ao: np.ndarray = e_ao,
        ) -> bool:
            nonlocal cash, day_sell, total_comm, total_slip
            if qty_adj <= 1e-12 or not bool(_e_valid[e_i]):
                return False
            gross = qty_adj * float(_e_ao[e_i])
            fill = gross * (1.0 - etf_slip)
            comm = max(cfg.min_comm, fill * cfg.sell_comm_rate)
            cash += fill - comm
            etf_shares[e_i] -= qty_adj
            if etf_shares[e_i] <= 1e-12:
                etf_shares[e_i] = 0.0
                etf_hold_days[e_i] = 0
            day_sell += fill
            total_comm += comm
            total_slip += gross * etf_slip
            return True

        def _buy_e(
            e_i: int,
            budget: float,
            _e_valid: np.ndarray = e_valid,
            _e_ro: np.ndarray = e_ro,
            _e_ao: np.ndarray = e_ao,
        ) -> bool:
            nonlocal cash, day_buy, total_comm, total_slip
            bud = min(budget, cash)
            if bud <= 1e-6 or not bool(_e_valid[e_i]):
                return False
            raw_p = float(_e_ro[e_i])
            adj_p = float(_e_ao[e_i])
            n_raw, notl, comm = calc_buy_lot_qty(
                is_star=False,
                budget=bud,
                unit_raw_px=raw_p * (1.0 + etf_slip),
                buy_comm_rate=cfg.buy_comm_rate,
                min_comm=cfg.min_comm,
            )
            if n_raw <= 0:
                return False
            qty_adj = float(n_raw) / (adj_p / raw_p)
            cash -= notl + comm
            etf_shares[e_i] += qty_adj
            day_buy += notl
            total_comm += comm
            total_slip += float(n_raw) * raw_p * etf_slip
            return True

        # Strictly causal delisting / prolonged-halt settlement (>= max_consec_halted_days observed <= t-1)
        for s_i, slv in enumerate(equity_sleeves):
            slip_s = (slv.slip_rt_bps / 10_000.0) * 0.5
            for j in np.flatnonzero(sh_ledgers[s_i] > 1e-12):
                if consec_halted[j] >= max_halt and (not tradable[j]):
                    gross = sh_ledgers[s_i][j] * float(open_mark[j])
                    fill_g = gross * (1.0 - slip_s) * (1.0 - cfg.delist_haircut)
                    comm = max(cfg.min_comm, fill_g * cfg.sell_comm_rate) if fill_g > 0 else 0.0
                    stamp = fill_g * cfg.stamp_duty if fill_g > 0 else 0.0
                    cash += max(0.0, fill_g - comm - stamp)
                    day_sell += fill_g
                    total_comm += comm
                    total_stamp += stamp
                    total_slip += gross * slip_s
                    sh_ledgers[s_i][j] = 0.0
                    hd_ledgers[s_i][j] = 0
                    delist_closes += 1

        pre_eq = sum(
            float(np.sum(sh_ledgers[s_i] * open_mark)) for s_i in range(n_slv)
        )
        pre_etf = float(np.sum(etf_shares * e_open_mark))
        pre_nav = cash + pre_eq + pre_etf

        if t > 0 and pre_nav > 1e-6:
            rm_prev = float(risk_mult[t - 1])
            slv_targets = [
                pre_nav * slv_base_w[s_i] * float(slv_exps[s_i][t - 1]) * rm_prev
                for s_i in range(n_slv)
            ]
            tot_eq_target = sum(slv_targets)
            etf_total_budget = max(0.0, pre_nav - tot_eq_target)

            # PHASE A: ALL SELLS FIRST
            slv_unheld: list[list[int]] = [[] for _ in range(n_slv)]
            slv_do_reb: list[bool] = [False for _ in range(n_slv)]

            for s_i, slv in enumerate(equity_sleeves):
                pspec = slv.pspec
                slip_s = (slv.slip_rt_bps / 10_000.0) * 0.5
                tgt_b = slv_targets[s_i]
                held_idx = [int(j) for j in np.flatnonzero(sh_ledgers[s_i] > 1e-12)]
                ord_full = slv_ords[s_i][t - 1]
                hold_prev = slv.hold_elig_np[t - 1]
                sig_prev = slv.score_np[t - 1]
                veto_prev = slv.veto_mask_np[t - 1] if slv.veto_mask_np is not None else None
                has_sig = len(ord_full) > 0

                if tgt_b <= 1e-6:
                    for j in held_idx:
                        if hd_ledgers[s_i][j] >= 1 and can_sell[j]:
                            _sell_s(s_i, j, sh_ledgers[s_i][j], slip_s)
                    continue

                if pspec.mode == "buffer":
                    do_reb = has_sig and ((reb_steps[s_i] % max(1, pspec.rebal_freq) == 0) or (len(held_idx) == 0))
                    if has_sig:
                        reb_steps[s_i] += 1
                    slv_do_reb[s_i] = do_reb
                    if do_reb:
                        rk_map = {int(idx): r + 1 for r, idx in enumerate(ord_full)}
                        h_set = set(held_idx)
                        for j in held_idx:
                            is_v = bool(veto_prev[j]) if (veto_prev is not None and pspec.force_exit_vetoed) else False
                            if rk_map.get(j, 10**9) > pspec.hold_buffer or (pspec.force_exit_ineligible and not bool(hold_prev[j])) or is_v:
                                if hd_ledgers[s_i][j] >= 1 and can_sell[j]:
                                    _sell_s(s_i, j, sh_ledgers[s_i][j], slip_s)
                        slv_unheld[s_i] = [int(idx) for idx in ord_full if int(idx) not in h_set]
                else:
                    slv_do_reb[s_i] = has_sig
                    if has_sig:
                        h_set = set(held_idx)
                        forced = []
                        valid_h = []
                        for j in held_idx:
                            is_v = bool(veto_prev[j]) if (veto_prev is not None and pspec.force_exit_vetoed) else False
                            if (pspec.force_exit_ineligible and (not math.isfinite(float(sig_prev[j])) or not bool(hold_prev[j]))) or is_v:
                                forced.append(j)
                            else:
                                valid_h.append(j)
                        unlk = [j for j in valid_h if int(hd_ledgers[s_i][j]) >= pspec.hold_thresh]
                        unlk.sort(key=lambda j: (float(sig_prev[j]) if math.isfinite(float(sig_prev[j])) else -1e9, -int(hd_ledgers[s_i][j]), j))
                        sell_l = list(forced)
                        h_cnt = len(valid_h)
                        if h_cnt > pspec.top_k:
                            ex = h_cnt - pspec.top_k
                            sell_l.extend(unlk[:ex])
                            unlk = unlk[ex:]
                            h_cnt -= ex
                        unheld_all = [int(j) for j in ord_full if int(j) not in h_set]
                        rem_cap = max(0, pspec.n_drop - len(sell_l))
                        open_sl = max(0, pspec.top_k - h_cnt)
                        if rem_cap > 0 and unlk and len(unheld_all) > open_sl:
                            for u_j, c_j in zip(unlk, unheld_all[open_sl : open_sl + rem_cap]):
                                if float(sig_prev[c_j]) > (float(sig_prev[u_j]) if math.isfinite(float(sig_prev[u_j])) else -1e9):
                                    sell_l.append(u_j)
                                else:
                                    break
                        for j in sell_l:
                            if hd_ledgers[s_i][j] >= 1 and can_sell[j]:
                                _sell_s(s_i, j, sh_ledgers[s_i][j], slip_s)
                        slv_unheld[s_i] = unheld_all

                # Sleeve exposure / harvest trim
                rem = np.flatnonzero(sh_ledgers[s_i] > 1e-12)
                cur_eq = float(np.sum(sh_ledgers[s_i][rem] * open_mark[rem])) if len(rem) else 0.0
                if cur_eq > tgt_b * (1.0 + cfg.rebal_deadband) and len(rem):
                    ratio = tgt_b / cur_eq
                    for j_np in rem:
                        j = int(j_np)
                        if hd_ledgers[s_i][j] < 1 or not can_sell[j]:
                            continue
                        eff_f = float(ao[j] / ro[j])
                        cur_raw = sh_ledgers[s_i][j] * eff_f
                        raw_sell = calc_sell_lot_qty(bool(is_star[j]), cur_raw * (1.0 - ratio), cur_raw, sell_all=False)
                        if raw_sell > 0.0:
                            _sell_s(s_i, j, min(sh_ledgers[s_i][j], raw_sell / eff_f), slip_s)

                is_harv = (pspec.rebal_harvest_band > 0.0) and (((t - 1 - anchor_pos - int(cfg.phase_offset)) % max(1, pspec.rebal_harvest_freq)) == 0)
                if is_harv:
                    rem_h = np.flatnonzero(sh_ledgers[s_i] > 1e-12)
                    if len(rem_h) > 0:
                        slot_h = tgt_b / max(pspec.top_k, len(rem_h))
                        hi_h = slot_h * (1.0 + pspec.rebal_harvest_band)
                        for j_np in rem_h:
                            j = int(j_np)
                            if hd_ledgers[s_i][j] < 1 or not can_sell[j]:
                                continue
                            cv = sh_ledgers[s_i][j] * open_mark[j]
                            if cv > hi_h:
                                eff_f = float(ao[j] / ro[j])
                                cur_raw = sh_ledgers[s_i][j] * eff_f
                                raw_sell = calc_sell_lot_qty(bool(is_star[j]), cur_raw * ((cv - slot_h) / cv), cur_raw, sell_all=False)
                                if raw_sell > 0.0:
                                    _sell_s(s_i, j, min(sh_ledgers[s_i][j], raw_sell / eff_f), slip_s)

            # T2 Macro ETF sells/trims (conservative T+1 hold lock)
            etf_w_prev = t2_etf_weights_np[t - 1]
            for e_i in range(n_etfs):
                if etf_shares[e_i] <= 1e-12 or etf_hold_days[e_i] < 1 or not bool(e_valid[e_i]):
                    continue
                tgt_e = etf_total_budget * float(max(0.0, etf_w_prev[e_i]))
                cur_e = etf_shares[e_i] * e_open_mark[e_i]
                if tgt_e <= 1e-6:
                    _sell_e(e_i, etf_shares[e_i])
                elif cur_e > tgt_e * (1.0 + cfg.rebal_deadband):
                    eff_fe = float(e_ao[e_i] / e_ro[e_i])
                    cur_raw_e = etf_shares[e_i] * eff_fe
                    raw_sell_e = calc_sell_lot_qty(False, cur_raw_e * (1.0 - tgt_e / cur_e), cur_raw_e, sell_all=False)
                    if raw_sell_e > 0.0:
                        _sell_e(e_i, min(etf_shares[e_i], raw_sell_e / eff_fe))

            # PHASE B: ALL BUYS
            for s_i, slv in enumerate(equity_sleeves):
                tgt_b = slv_targets[s_i]
                if tgt_b <= 1e-6 or cash <= 1e-6:
                    continue
                pspec = slv.pspec
                slip_s = (slv.slip_rt_bps / 10_000.0) * 0.5
                rem = np.flatnonzero(sh_ledgers[s_i] > 1e-12)
                cur_eq = float(np.sum(sh_ledgers[s_i][rem] * open_mark[rem])) if len(rem) else 0.0
                buy_slots = max(0, pspec.top_k - len(rem))
                if slv_do_reb[s_i] and buy_slots > 0 and slv_unheld[s_i]:
                    avail = max(0.0, tgt_b - cur_eq)
                    if avail > 1e-6:
                        ind_counts: dict[int, int] = {}
                        if pspec.max_per_ind > 0:
                            for j_h in rem:
                                iid = _ind_of(t - 1, int(j_h))
                                if iid >= 0:
                                    ind_counts[iid] = ind_counts.get(iid, 0) + 1
                        base_slot = min(tgt_b / max(pspec.top_k, 1), avail / buy_slots)
                        filled = 0
                        for j in slv_unheld[s_i]:
                            if filled >= buy_slots or cash <= 1e-6:
                                break
                            if not can_buy[j]:
                                continue
                            if pspec.max_per_ind > 0:
                                iid = _ind_of(t - 1, j)
                                if iid >= 0 and ind_counts.get(iid, 0) >= pspec.max_per_ind:
                                    continue
                            rem_sl = buy_slots - filled
                            pos_now = np.flatnonzero(sh_ledgers[s_i] > 1e-12)
                            cur_tmp = float(np.sum(sh_ledgers[s_i][pos_now] * open_mark[pos_now])) if len(pos_now) else 0.0
                            slot_b = min(base_slot, max(0.0, tgt_b - cur_tmp) / rem_sl, cash)
                            if slot_b <= 1e-6:
                                break
                            if _buy_s(s_i, j, slot_b, slip_s):
                                filled += 1
                                if pspec.max_per_ind > 0:
                                    iid = _ind_of(t - 1, j)
                                    if iid >= 0:
                                        ind_counts[iid] = ind_counts.get(iid, 0) + 1

                # Top-up existing sleeve holdings if sleeve scaled up
                rem = np.flatnonzero(sh_ledgers[s_i] > 1e-12)
                cur_eq = float(np.sum(sh_ledgers[s_i][rem] * open_mark[rem])) if len(rem) else 0.0
                if (tgt_b - cur_eq) > pre_nav * cfg.rebal_deadband and len(rem) and cash > 1e-6:
                    tgt_per = tgt_b / len(rem)
                    for j_np in rem:
                        j = int(j_np)
                        if not can_buy[j]:
                            continue
                        need = tgt_per - sh_ledgers[s_i][j] * open_mark[j]
                        if need > 1e-6:
                            _buy_s(s_i, j, min(need, cash), slip_s)

            # T2 Macro ETF buys
            if etf_total_budget > 1e-6 and cash > 1e-6:
                sfs: list[tuple[float, int]] = []
                for e_i in range(n_etfs):
                    w_e = float(max(0.0, etf_w_prev[e_i]))
                    if w_e <= 1e-6 or not bool(e_valid[e_i]):
                        continue
                    sf = etf_total_budget * w_e - etf_shares[e_i] * e_open_mark[e_i]
                    if sf > max(500.0, pre_nav * 0.02):
                        sfs.append((sf, e_i))
                sfs.sort(key=lambda x: (-x[0], x[1]))
                for sf_v, e_i in sfs:
                    if cash <= 1e-6:
                        break
                    _buy_e(e_i, min(sf_v, cash))

        # CLOSE MTM & MMF
        if k > 0 and daily_cash_rate > 0.0 and cash > 0.0:
            cash *= 1.0 + daily_cash_rate

        vc = np.isfinite(ac) & (ac > 0.0)
        last_adj_close[vc] = ac[vc]
        cm = np.where(np.isfinite(last_adj_close) & (last_adj_close > 0.0), last_adj_close, 0.0)

        evc = np.isfinite(e_ac) & (e_ac > 0.0)
        last_etf_adj[evc] = e_ac[evc]
        ecm = np.where(np.isfinite(last_etf_adj) & (last_etf_adj > 0.0), last_etf_adj, 0.0)

        eq_val = sum(float(np.sum(sh_ledgers[s_i] * cm)) for s_i in range(n_slv))
        etf_val = float(np.sum(etf_shares * ecm))
        nav_t = cash + eq_val + etf_val
        nav_arr[k] = nav_t
        turn_arr[k] = 0.5 * (day_buy + day_sell) / max(pre_nav, 1.0)
        eq_exp_arr[k] = eq_val / max(nav_t, 1.0)
        etf_exp_arr[k] = etf_val / max(nav_t, 1.0)

        for s_i in range(n_slv):
            hd_ledgers[s_i][sh_ledgers[s_i] > 1e-12] += 1
            hd_ledgers[s_i][sh_ledgers[s_i] <= 1e-12] = 0
        etf_hold_days[etf_shares > 1e-12] += 1
        etf_hold_days[etf_shares <= 1e-12] = 0
        active_day = np.isfinite(amt_t) & (amt_t > 0.0) & vc
        consec_halted = np.where(active_day, 0, consec_halted + 1)

    nav_s = pd.Series(nav_arr, index=dates, name="nav")
    turn_s = pd.Series(turn_arr, index=dates, name="turnover")
    return {
        "nav": nav_s,
        "ret": nav_s.pct_change().fillna(0.0),
        "turnover": turn_s,
        "eq_exposure": pd.Series(eq_exp_arr, index=dates),
        "etf_exposure": pd.Series(etf_exp_arr, index=dates),
        "metrics": compute_nav_metrics(nav_s, turn_s),
        "yearly": compute_yearly_breakdown(nav_s),
        "stats": {
            "total_comm_rmb": round(total_comm, 2),
            "total_stamp_rmb": round(total_stamp, 2),
            "total_slip_rmb": round(total_slip, 2),
            "delist_closes": delist_closes,
            "final_nav_rmb": round(float(nav_arr[-1]), 2),
        },
    }


def run_supercore_5phase(
    store: FastMarketStore,
    equity_sleeves: list[EquitySleeveInput],
    base_sleeve_weights: dict[str, float],
    t2_etf_weights_np: np.ndarray,
    base_cfg: MultiPillarSimConfig,
    *,
    macro_risk_mult_s: pd.Series | np.ndarray | None = None,
    n_phases: int = 5,
) -> dict[str, Any]:
    """5-phase anti-noise wrapper for single-account multi-pillar CN SuperCore Stage 6."""
    cal = store.cal
    win_dates = cal[(cal >= pd.Timestamp(base_cfg.start_date)) & (cal <= pd.Timestamp(base_cfg.end_date))]
    phase_res: list[dict[str, Any]] = []
    phase_navs: list[pd.Series] = []
    for p in range(n_phases):
        cfg_p = MultiPillarSimConfig(
            capital=base_cfg.capital,
            start_date=win_dates[p].strftime("%Y-%m-%d"),
            end_date=base_cfg.end_date,
            etf_slip_rt_bps=base_cfg.etf_slip_rt_bps,
            buy_comm_rate=base_cfg.buy_comm_rate,
            sell_comm_rate=base_cfg.sell_comm_rate,
            min_comm=base_cfg.min_comm,
            stamp_duty=base_cfg.stamp_duty,
            cash_yield_annual=base_cfg.cash_yield_annual,
            rebal_deadband=base_cfg.rebal_deadband,
            delist_haircut=base_cfg.delist_haircut,
            max_consec_halted_days=base_cfg.max_consec_halted_days,
            phase_offset=p,
        )
        r_p = run_supercore_multi_pillar_lot_sim(
            store, equity_sleeves, base_sleeve_weights, t2_etf_weights_np, cfg_p,
            macro_risk_mult_s=macro_risk_mult_s,
        )
        phase_res.append(r_p)
        phase_navs.append(r_p["nav"] / float(r_p["nav"].iloc[0]))

    def _ms(key: str) -> tuple[float, float]:
        vals = [float(r["metrics"][key]) for r in phase_res]
        return round(float(np.mean(vals)), 3), round(float(np.std(vals, ddof=0)), 3)

    cagr_m, cagr_s = _ms("cagr_pct")
    sh_m, sh_s = _ms("sharpe")
    mdd_m, mdd_s = _ms("maxdd_pct")
    cal_m, cal_s = _ms("calmar")
    turn_m, turn_s = _ms("ann_turn")

    common_idx = phase_navs[-1].index
    blend_nav = sum(n.reindex(common_idx) / float(n.reindex(common_idx).iloc[0]) for n in phase_navs) / float(n_phases)
    blend_nav = pd.Series(blend_nav, index=common_idx, name="supercore_5p_blend")

    return {
        "n_phases": n_phases,
        "cagr_mean": round(cagr_m, 2),
        "cagr_std": round(cagr_s, 2),
        "sharpe_mean": sh_m,
        "sharpe_std": sh_s,
        "maxdd_mean": round(mdd_m, 2),
        "maxdd_std": round(mdd_s, 2),
        "calmar_mean": cal_m,
        "calmar_std": cal_s,
        "turn_mean": round(turn_m, 2),
        "turn_std": round(turn_s, 2),
        "phase_cagrs": [round(float(r["metrics"]["cagr_pct"]), 2) for r in phase_res],
        "phase0_nav": phase_res[0]["nav"],
        "phase0_stats": phase_res[0]["stats"],
        "blend_nav": blend_nav,
        "yearly": compute_yearly_breakdown(blend_nav),
    }
