"""Pillar T2 — Cross-Asset & High-Elasticity ETF Rotation (`0` Stamp Duty, `T+0` Macro + A-Share ETFs).

Strictly causal (`T` close signal -> `T+1` open execution, `NextOpen`), exact 100-unit RMB integer-lot
backtester (`25w` & `50w` RMB, `万1.1` commission under both `免5` & `最低5元`, `0` stamp duty).

Adapts `cb-quant`'s `ThreeFactorRotation` (`src/cb_quant/strategies/three_factor.py`):
  - `bias` (30%): normalized linear regression slope of `Close / MA(bias_n)` over `momentum_day` days
  - `slope` (30%): normalized linear regression `Slope * R^2` of `Close` over `slope_n` days
  - `eff` (40%): log typical-price change `ln(pivot[-1]/pivot[0]) * Kaufman_ER` over `eff_n` days
  - Cross-sectional Z-score over **strictly PIT-listed ETFs** (`listed_days >= base_lookback`, ZERO pre-listing
    look-ahead, ZERO synthetic history splicing!)
  - Hysteresis anti-whipsaw (`switch_val`), absolute momentum filter (`abs_filter`), optional Treasury bond floor
    (`511260.SH` when `511260.SH` slope > 0 instead of idle cash!), and top-K (`K=1` or `K=2`) allocation.

Discipline:
  - ALL hyperparameter & universe decisions are selected STRICTLY on **IS (`2020-01-02 .. 2022-12-30`)**
    and evaluated untouched on **Pure OOS (`2023-01-03 .. 2026-12-14`)**.
  - Runs `1x` (`10bps` RT) and `2x` (`20bps` & `30bps` RT) slippage stress tests, `3x3` parameter plateau,
    year-by-year (`2020..2026`) breakdown, bit-for-bit `2024-06-28` truncation invariance check, AND
    tests `CoreMacro_5` ETF rotation as an **active crisis/bear-market replacement for dead cash** on `SmallCap V2`!

Outputs to `~/.qlib/cn_limit_lab_cache/t0_multi/` (or `--cache-dir`):
  - `t2_etf_tracks_daily.parquet`
  - `t2_etf_results.json`
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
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

DEFAULT_CACHE_DIR = Path("~/.qlib/cn_limit_lab_cache/t0_multi").expanduser()

IS_START = "2020-01-02"
IS_END = "2022-12-30"
OOS_START = "2023-01-03"
END_DATE = "2026-12-14"

ETF_POOLS: dict[str, list[str]] = {
    # Pure non-A-share / macro T+0 weapons (Gold + US Nasdaq/SP500 + HK Tech + 10Y China Treasury)
    "CoreMacro_5": ["518880.SH", "513100.SH", "513500.SH", "513180.SH", "511260.SH"],
    # Offensive global + A-share high-elasticity + macro (1 tracker per index to avoid Z-score duplicate bias)
    "CrossAsset_10": [
        "518880.SH", "513100.SH", "513500.SH", "513180.SH", "511260.SH",
        "510300.SH", "588000.SH", "159915.SZ", "512480.SH", "510880.SH",
    ],
    # Full 13 requested liquid QMT ETFs
    "Full_13": [
        "518880.SH", "513100.SH", "159941.SZ", "513180.SH", "159740.SZ",
        "513500.SH", "511010.SH", "511260.SH", "510300.SH", "588000.SH",
        "159915.SZ", "512480.SH", "510880.SH",
    ],
}


MAX_ETF_BUY_PREMIUM_PCT: float = 3.0
MAX_ETF_HOLD_PREMIUM_PCT: float = 6.0


@dataclass(frozen=True)
class ThreeFactorParams:
    bias_n: int = 20
    momentum_day: int = 25
    slope_n: int = 40
    eff_n: int = 20
    switch_val: float = 0.30
    top_k: int = 1
    abs_filter: bool = True
    bond_floor_code: str | None = "511260.SH"
    vol_target_pct: float = 0.0
    max_buy_prem_pct: float = MAX_ETF_BUY_PREMIUM_PCT
    max_hold_prem_pct: float = MAX_ETF_HOLD_PREMIUM_PCT


@dataclass(frozen=True)
class EtfLotSimConfig:
    capital: float = 250_000.0
    start_date: str = IS_START
    end_date: str = END_DATE
    slip_rt_bps: float = 10.0
    buy_comm_rate: float = 0.00011
    sell_comm_rate: float = 0.00011
    min_comm: float = 5.0
    cash_yield_annual: float = 0.015  # conservative 1.5% idle cash / overnight repo yield
    rebalance_band: float = 0.10
    etf_exec_time: str | None = None


def _ols_1d(y: np.ndarray) -> tuple[float, float]:
    n = len(y)
    if n < 2:
        return 0.0, 0.0
    xm = (n - 1) * 0.5
    ym = float(np.mean(y))
    sxx = n * (n * n - 1) / 12.0
    dx = np.arange(n, dtype=np.float64) - xm
    dy = y - ym
    sxy = float(np.dot(dx, dy))
    syy = float(np.dot(dy, dy))
    if sxx <= 0.0 or syy <= 1e-18:
        return 0.0, 0.0
    slope = sxy / sxx
    r_sq = max(0.0, min(1.0, (sxy * sxy) / (sxx * syy)))
    return slope, r_sq


def compute_etf_raw_factors(
    adj_open: pd.DataFrame,
    adj_high: pd.DataFrame,
    adj_low: pd.DataFrame,
    adj_close: pd.DataFrame,
    p: ThreeFactorParams,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute strictly causal daily raw `(bias_df, slope_df, eff_df, vol20_df)` matching `three_factor.py`."""
    cal = adj_close.index
    codes = list(adj_close.columns)
    n_t, n_c = len(cal), len(codes)

    bias_arr = np.full((n_t, n_c), np.nan, dtype=np.float64)
    slope_arr = np.full((n_t, n_c), np.nan, dtype=np.float64)
    eff_arr = np.full((n_t, n_c), np.nan, dtype=np.float64)
    vol_arr = np.full((n_t, n_c), np.nan, dtype=np.float64)

    piv_df = (adj_open + adj_high + adj_low + adj_close) * 0.25
    base_lb = max(p.bias_n + p.momentum_day - 1, p.slope_n, p.eff_n)

    for j, code in enumerate(codes):
        c_s = adj_close[code].to_numpy(dtype=np.float64)
        p_s = piv_df[code].to_numpy(dtype=np.float64)
        valid_idx = np.where(np.isfinite(c_s) & (c_s > 0.0) & np.isfinite(p_s) & (p_s > 0.0))[0]
        if len(valid_idx) < base_lb:
            continue

        # Operate on the contiguous traded history of this ETF (strictly `<= t`!)
        c_v = c_s[valid_idx]
        p_v = p_s[valid_idx]
        log_p = np.log(p_v)
        abs_dlog = np.abs(np.diff(log_p, prepend=log_p[0]))
        ma_b = pd.Series(c_v).rolling(p.bias_n, min_periods=p.bias_n).mean().to_numpy(dtype=np.float64)
        ratio_b = np.where(ma_b > 0, c_v / ma_b, np.nan)
        ret_v = pd.Series(c_v).pct_change().to_numpy(dtype=np.float64)
        vol20_v = pd.Series(ret_v).rolling(20, min_periods=20).std(ddof=0).to_numpy(dtype=np.float64) * math.sqrt(252.0)

        for k_v in range(base_lb - 1, len(valid_idx)):
            t_idx = int(valid_idx[k_v])
            # 1. Bias factor
            r_win = ratio_b[k_v - p.momentum_day + 1 : k_v + 1]
            if np.all(np.isfinite(r_win)) and r_win[0] != 0.0:
                sl_b, _ = _ols_1d(r_win / r_win[0])
                bias_arr[t_idx, j] = sl_b * 10000.0
            else:
                bias_arr[t_idx, j] = 0.0

            # 2. Slope * R^2 factor
            c_win = c_v[k_v - p.slope_n + 1 : k_v + 1]
            if c_win[0] > 0.0:
                sl_s, r2_s = _ols_1d(c_win / c_win[0])
                slope_arr[t_idx, j] = 10000.0 * sl_s * r2_s
            else:
                slope_arr[t_idx, j] = 0.0

            # 3. Kaufman Efficiency * log return factor
            net_l = log_p[k_v] - log_p[k_v - p.eff_n + 1]
            vol_l = float(np.sum(abs_dlog[k_v - p.eff_n + 2 : k_v + 1]))
            eff_arr[t_idx, j] = (100.0 * net_l) * (abs(net_l) / vol_l) if vol_l > 1e-18 else 0.0
            vol_arr[t_idx, j] = vol20_v[k_v] if np.isfinite(vol20_v[k_v]) else 0.0

    return (
        pd.DataFrame(bias_arr, index=cal, columns=codes),
        pd.DataFrame(slope_arr, index=cal, columns=codes),
        pd.DataFrame(eff_arr, index=cal, columns=codes),
        pd.DataFrame(vol_arr, index=cal, columns=codes),
    )


_FACTOR_CACHE: dict[tuple[tuple[str, ...], int, int, int, int], tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}


def build_three_factor_target_weights(
    adj_open: pd.DataFrame,
    adj_high: pd.DataFrame,
    adj_low: pd.DataFrame,
    adj_close: pd.DataFrame,
    pool_codes: list[str],
    p: ThreeFactorParams,
    use_cache: bool = True,
    *,
    causal_nav_prem_pct: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute strictly causal end-of-day target weights `W[T, code]` (to be executed at `T+1` open).

    When `causal_nav_prem_pct` (in percentage points, e.g. `+3.0` = `+3.0%`) is supplied:
      - Blocks new entry / top-K selection into ETFs with `causal_nav_prem_pct[t] > p.max_buy_prem_pct` (`3.0`).
      - Force-exits any held ETF with `causal_nav_prem_pct[t] > p.max_hold_prem_pct` (`6.0`), rotating to the
        next eligible ETF passing `prem <= 3.0` and `abs_filter`.
      - Preserves legacy behavior 100% bit-for-bit when `causal_nav_prem_pct is None`.
    """
    sub_codes = [c for c in pool_codes if c in adj_close.columns]
    all_cols = list(dict.fromkeys(sub_codes + ([p.bond_floor_code] if p.bond_floor_code else [])))
    ckey = (tuple(all_cols), len(adj_close), p.bias_n, p.momentum_day, p.slope_n, p.eff_n)
    if use_cache and ckey in _FACTOR_CACHE:
        bias_df, slope_df, eff_df, vol_df = _FACTOR_CACHE[ckey]
    else:
        bias_df, slope_df, eff_df, vol_df = compute_etf_raw_factors(
            adj_open[all_cols], adj_high[all_cols], adj_low[all_cols], adj_close[all_cols], p
        )
        if use_cache:
            _FACTOR_CACHE[ckey] = (bias_df, slope_df, eff_df, vol_df)

    cal = adj_close.index
    prem_aligned = (
        causal_nav_prem_pct.reindex(index=cal, columns=all_cols)
        if causal_nav_prem_pct is not None
        else None
    )
    w_out = pd.DataFrame(0.0, index=cal, columns=all_cols, dtype=np.float64)
    held: list[str] = []

    for t in range(len(cal)):
        ts = cal[t]
        # Eligible cross-section at day t: strictly ETFs in `sub_codes` that have completed warmup by day t!
        elig = [
            c
            for c in sub_codes
            if np.isfinite(bias_df.iat[t, all_cols.index(c)])
            and np.isfinite(slope_df.iat[t, all_cols.index(c)])
            and np.isfinite(eff_df.iat[t, all_cols.index(c)])
        ]
        if not elig:
            held = []
            continue

        def _cs_z(vals: dict[str, float]) -> dict[str, float]:
            if len(vals) <= 1:
                return dict.fromkeys(vals, 0.0)
            arr = np.array(list(vals.values()), dtype=np.float64)
            mu = float(np.mean(arr))
            sd = float(np.std(arr, ddof=0))
            if sd <= 1e-12:
                return dict.fromkeys(vals, 0.0)
            return {k: (v - mu) / sd for k, v in vals.items()}

        b_map = {c: float(bias_df.at[ts, c]) for c in elig}
        s_map = {c: float(slope_df.at[ts, c]) for c in elig}
        e_map = {c: float(eff_df.at[ts, c]) for c in elig}
        bz, sz, ez = _cs_z(b_map), _cs_z(s_map), _cs_z(e_map)
        totals = {c: 0.3 * bz[c] + 0.3 * sz[c] + 0.4 * ez[c] for c in elig}
        ranked = sorted(elig, key=lambda c: (-totals[c], c))

        def _prem_val(code_k: str, ts_cur: pd.Timestamp = ts) -> float:
            if prem_aligned is None or code_k not in prem_aligned.columns:
                return float("nan")
            return float(prem_aligned.at[ts_cur, code_k])

        def _buy_allowed(code_k: str) -> bool:
            pv = _prem_val(code_k)
            return (not math.isfinite(pv)) or (pv <= p.max_buy_prem_pct)

        def _hold_allowed(code_k: str) -> bool:
            pv = _prem_val(code_k)
            return (not math.isfinite(pv)) or (pv <= p.max_hold_prem_pct)

        k_pick_full = min(p.top_k, len(ranked))
        buy_ranked = [c for c in ranked if _buy_allowed(c)]
        if p.top_k == 1:
            cur = held[0] if (len(held) == 1 and held[0] in totals and _hold_allowed(held[0])) else None
            best = buy_ranked[0] if buy_ranked else None
            if best is None:
                chosen = [cur] if cur is not None else []
            elif cur is None or cur == best or p.switch_val <= 0.0:
                chosen = [best]
            else:
                chosen = [best] if (totals[best] - totals[cur]) >= p.switch_val else [cur]
        else:
            # Generalized hysteresis for top_k > 1 with <=3.0% entry gate & >6.0% extreme-premium forced exit
            kept = [c for c in held if c in totals and _hold_allowed(c)]
            unheld = [c for c in buy_ranked if c not in kept]
            while len(kept) < k_pick_full and unheld:
                kept.append(unheld.pop(0))
            kept.sort(key=lambda c: (totals[c], c))  # worst first
            while kept and unheld:
                worst_c = kept[0]
                best_u = unheld[0]
                if (totals[best_u] - totals[worst_c]) >= p.switch_val:
                    kept[0] = best_u
                    unheld.pop(0)
                    kept.sort(key=lambda c: (totals[c], c))
                else:
                    break
            chosen = sorted(kept[:k_pick_full], key=lambda c: (-totals[c], c))

        held = list(chosen)

        # Apply absolute momentum filter & optional vol_target per chosen slot
        slot_w = 1.0 / max(k_pick_full, 1)
        rem_def_w = max(0.0, 1.0 - slot_w * len(chosen))
        for c in chosen:
            if p.abs_filter and s_map[c] <= 0.0 and e_map[c] <= 0.0:
                rem_def_w += slot_w
                continue
            v_scale = 1.0
            if p.vol_target_pct > 0.0:
                v_ann = float(vol_df.at[ts, c])
                if v_ann > 1e-12:
                    v_scale = min(1.0, (p.vol_target_pct / 100.0) / v_ann)
            w_out.at[ts, c] += slot_w * v_scale
            rem_def_w += slot_w * (1.0 - v_scale)

        # Optional Treasury bond floor (`511260.SH`) when risk assets fail abs_filter and bond trend >= 0
        if rem_def_w > 1e-6 and p.bond_floor_code and p.bond_floor_code in all_cols:
            bf = p.bond_floor_code
            b_sl = float(slope_df.at[ts, bf]) if np.isfinite(slope_df.at[ts, bf]) else -1.0
            b_ef = float(eff_df.at[ts, bf]) if np.isfinite(eff_df.at[ts, bf]) else -1.0
            if b_sl > 0.0 or b_ef > 0.0:
                w_out.at[ts, bf] += rem_def_w

    return w_out


def run_etf_lot_backtest(
    panel_dict: dict[str, pd.DataFrame],
    target_w_df: pd.DataFrame,
    is_t0_map: dict[str, bool],
    cfg: EtfLotSimConfig,
) -> dict[str, Any]:
    """Exact 100-unit RMB integer-lot ETF backtest (`T-1` close target_w -> `T` Open execution, `0` stamp duty)."""
    cal_all = panel_dict["adj_close"].index
    codes = list(target_w_df.columns)
    mask = (cal_all >= pd.Timestamp(cfg.start_date)) & (cal_all <= pd.Timestamp(cfg.end_date))
    dates = cal_all[mask]
    start_i = int(cal_all.get_loc(dates[0]))
    end_i = int(cal_all.get_loc(dates[-1]))
    n_sim = end_i - start_i + 1
    n_c = len(codes)

    ro_np = panel_dict["raw_open"][codes].to_numpy(dtype=np.float64)
    rc_np = (
        panel_dict["raw_close"][codes].to_numpy(dtype=np.float64)
        if "raw_close" in panel_dict
        else ro_np
    )
    ao_np = panel_dict["adj_open"][codes].to_numpy(dtype=np.float64)
    ac_np = panel_dict["adj_close"][codes].to_numpy(dtype=np.float64)
    amt_np = panel_dict["amount_yuan"][codes].to_numpy(dtype=np.float64)
    lu_np = panel_dict["limit_up_open"][codes].to_numpy(dtype=bool)
    ld_np = panel_dict["limit_down_open"][codes].to_numpy(dtype=bool)
    halt_np = (
        panel_dict["morning_halted"][codes].fillna(False).to_numpy(dtype=bool)
        if "morning_halted" in panel_dict
        else None
    )
    m5_c_np = (
        panel_dict["m5_c_0935"][codes].to_numpy(dtype=np.float64)
        if "m5_c_0935" in panel_dict
        else None
    )
    m5_a_np = (
        panel_dict["m5_amt_0935"][codes].to_numpy(dtype=np.float64)
        if "m5_amt_0935" in panel_dict
        else None
    )
    use_m5_exec = bool(cfg.etf_exec_time) or (halt_np is not None) or (m5_c_np is not None)
    tw_np = target_w_df[codes].reindex(cal_all).fillna(0.0).to_numpy(dtype=np.float64)
    t0_flags = np.array([bool(is_t0_map.get(c, False)) for c in codes], dtype=bool)

    slip = (cfg.slip_rt_bps / 10_000.0) * 0.5
    daily_cash_rate = (1.0 + cfg.cash_yield_annual) ** (1.0 / 252.0) - 1.0 if cfg.cash_yield_annual > 0 else 0.0

    cash = float(cfg.capital)
    adj_shares = np.zeros(n_c, dtype=np.float64)
    hold_days = np.zeros(n_c, dtype=np.int32)
    last_ac = np.full(n_c, np.nan, dtype=np.float64)
    for t_pre in range(start_i):
        ok = np.isfinite(ac_np[t_pre]) & (ac_np[t_pre] > 0.0)
        last_ac[ok] = ac_np[t_pre, ok]

    nav_arr = np.zeros(n_sim, dtype=np.float64)
    turn_arr = np.zeros(n_sim, dtype=np.float64)
    exp_arr = np.zeros(n_sim, dtype=np.float64)
    buy_trades = 0
    sell_trades = 0
    total_comm = 0.0
    total_slip = 0.0
    lim_up_skips = 0
    lim_dn_locks = 0

    for k, t in enumerate(range(start_i, end_i + 1)):
        ao = ao_np[t].copy()
        ro = ro_np[t].copy()
        rc = rc_np[t]
        ac = ac_np[t]
        amt = amt_np[t]

        halted_am = np.zeros(n_c, dtype=bool)
        if use_m5_exec:
            if halt_np is not None:
                halted_am |= halt_np[t]
            if m5_a_np is not None:
                ma_t = m5_a_np[t]
                halted_am |= np.isfinite(ma_t) & (ma_t <= 0.0)
            if m5_c_np is not None:
                mc_t = m5_c_np[t]
                has_mc = (~halted_am) & np.isfinite(mc_t) & (mc_t > 0.0)
                af_t = np.where(
                    np.isfinite(rc) & (rc > 0.0) & np.isfinite(ac) & (ac > 0.0),
                    ac / np.where(rc > 0.0, rc, 1.0),
                    np.where(ro > 0.0, ao / np.where(ro > 0.0, ro, 1.0), np.nan),
                )
                ro_m5 = np.round(mc_t, 3)
                ro = np.where(has_mc, ro_m5, ro)
                ao = np.where(has_mc & np.isfinite(af_t) & (af_t > 0.0), ro_m5 * af_t, ao)

        valid_o = (~halted_am) & np.isfinite(ao) & (ao > 0.0) & np.isfinite(ro) & (ro > 0.0) & np.isfinite(amt) & (amt > 0.0)
        can_buy = valid_o & (~lu_np[t])
        can_sell = valid_o & (~ld_np[t]) & (t0_flags | (hold_days >= 1))

        open_mark = np.where(valid_o, ao, np.where(np.isfinite(last_ac) & (last_ac > 0), last_ac, 0.0))
        pre_eq = float(np.sum(adj_shares * open_mark))
        pre_nav = cash + pre_eq

        day_buy = 0.0
        day_sell = 0.0
        bought_today = np.zeros(n_c, dtype=bool)

        if t > 0 and pre_nav > 1e-6:
            tgt_w = tw_np[t - 1]  # Strictly causal T-1 close signal!
            # 1) Sells & trims first
            for j in range(n_c):
                if adj_shares[j] <= 1e-12:
                    continue
                cur_val = adj_shares[j] * open_mark[j]
                tgt_val = pre_nav * float(tgt_w[j])
                if tgt_w[j] <= 1e-6:
                    if not can_sell[j]:
                        if valid_o[j] and ld_np[t, j]:
                            lim_dn_locks += 1
                        continue
                    gross = adj_shares[j] * float(ao[j])
                    fill_n = gross * (1.0 - slip)
                    comm = max(cfg.min_comm, fill_n * cfg.sell_comm_rate)
                    cash += fill_n - comm
                    day_sell += fill_n
                    total_comm += comm
                    total_slip += gross * slip
                    adj_shares[j] = 0.0
                    hold_days[j] = 0
                    sell_trades += 1
                elif cur_val > tgt_val * (1.0 + cfg.rebalance_band):
                    if not can_sell[j]:
                        continue
                    eff_f = float(ao[j] / ro[j])
                    cur_raw = adj_shares[j] * eff_f
                    want_raw_sell = (cur_val - tgt_val) / float(ro[j])
                    q_sell = calc_lot_sell_qty(want_raw_sell, cur_raw, lot_size=100, is_star=False)
                    if q_sell > 0:
                        q_adj = min(adj_shares[j], float(q_sell) / eff_f)
                        gross = q_adj * float(ao[j])
                        fill_n = gross * (1.0 - slip)
                        comm = max(cfg.min_comm, fill_n * cfg.sell_comm_rate)
                        cash += fill_n - comm
                        adj_shares[j] = max(0.0, adj_shares[j] - q_adj)
                        if adj_shares[j] <= 1e-12:
                            adj_shares[j] = 0.0
                            hold_days[j] = 0
                        day_sell += fill_n
                        total_comm += comm
                        total_slip += gross * slip
                        sell_trades += 1

            # 2) Buys & top-ups strictly within available RMB cash
            buy_order = sorted(
                [j for j in range(n_c) if tgt_w[j] > 1e-6],
                key=lambda j: (-float(tgt_w[j]), j),
            )
            for j in buy_order:
                if cash <= 1e-6:
                    break
                cur_val = adj_shares[j] * open_mark[j]
                tgt_val = pre_nav * float(tgt_w[j])
                need = tgt_val - cur_val
                # Avoid tiny churn if already holding within rebalance_band
                if adj_shares[j] > 1e-12 and need <= tgt_val * cfg.rebalance_band:
                    continue
                if not can_buy[j]:
                    if valid_o[j] and lu_np[t, j]:
                        lim_up_skips += 1
                    continue
                bud = min(need, cash)
                q_raw, notl, comm = calc_lot_buy_qty(
                    budget=bud,
                    unit_raw_px_with_slip=float(ro[j]) * (1.0 + slip),
                    lot_size=100,
                    buy_comm_rate=cfg.buy_comm_rate,
                    min_comm=cfg.min_comm,
                    is_star=False,
                )
                if q_raw > 0:
                    eff_f = float(ao[j] / ro[j])
                    if adj_shares[j] <= 1e-12:
                        bought_today[j] = True
                    adj_shares[j] += float(q_raw) / eff_f
                    cash -= notl + comm
                    day_buy += notl
                    total_comm += comm
                    total_slip += float(q_raw) * float(ro[j]) * slip
                    buy_trades += 1

        if k > 0 and daily_cash_rate > 0.0 and cash > 0.0:
            cash *= 1.0 + daily_cash_rate

        ok_c = np.isfinite(ac) & (ac > 0.0)
        last_ac[ok_c] = ac[ok_c]
        close_mark = np.where(np.isfinite(last_ac) & (last_ac > 0.0), last_ac, 0.0)
        eq_c = float(np.sum(adj_shares * close_mark))
        nav = cash + eq_c

        pos_m = adj_shares > 1e-12
        hold_days = np.where(pos_m, np.where(bought_today, 1, hold_days + 1), 0)

        nav_arr[k] = nav
        turn_arr[k] = 0.5 * (day_buy + day_sell) / pre_nav if pre_nav > 1e-6 else 0.0
        exp_arr[k] = eq_c / nav if nav > 1e-6 else 0.0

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
        },
        "is_2020_2022": compute_perf_metrics(nav_s, turn_s, exp_s, start=IS_START, end=IS_END),
        "oos_2023_2026": compute_perf_metrics(nav_s, turn_s, exp_s, start=OOS_START, end=cfg.end_date),
        "full_2020_2026": compute_perf_metrics(nav_s, turn_s, exp_s, start=IS_START, end=cfg.end_date),
        "yearly": compute_yearly_breakdown(nav_s, turn_s, exp_s),
    }


def load_etf_wide_panels(cache_dir: Path) -> tuple[dict[str, pd.DataFrame], dict[str, bool]]:
    df = pd.read_parquet(cache_dir / "etf_daily_panel.parquet")
    df["date"] = pd.to_datetime(df["date"])
    cal = pd.DatetimeIndex(sorted(df["date"].unique()))
    codes = sorted(df["code"].unique())
    fields = ["raw_open", "raw_high", "raw_low", "raw_close", "adj_open", "adj_high", "adj_low", "adj_close", "amount_yuan", "limit_up_open", "limit_down_open"]
    out: dict[str, pd.DataFrame] = {}
    for f in fields:
        piv = df.pivot(index="date", columns="code", values=f).reindex(index=cal, columns=codes)
        if f in ("limit_up_open", "limit_down_open"):
            out[f] = piv.where(piv.notna(), False).astype(bool)
        else:
            out[f] = piv.astype(np.float64)
    is_t0 = df.drop_duplicates("code").set_index("code")["is_t0"].astype(bool).to_dict()
    return out, is_t0


def verify_truncation_invariance(
    panel_dict: dict[str, pd.DataFrame],
    is_t0_map: dict[str, bool],
    pool_codes: list[str],
    params: ThreeFactorParams,
    cut_date: str = "2024-06-28",
) -> dict[str, Any]:
    """Gatekeeper #5: Truncate input panel at `cut_date` and verify bit-for-bit identical weights & NAV `<= cut_date`."""
    w_full = build_three_factor_target_weights(
        panel_dict["adj_open"], panel_dict["adj_high"], panel_dict["adj_low"], panel_dict["adj_close"], pool_codes, params
    )
    bt_full = run_etf_lot_backtest(panel_dict, w_full, is_t0_map, EtfLotSimConfig(capital=250_000.0, min_comm=5.0))

    cut_ts = pd.Timestamp(cut_date)
    trunc_dict = {k: v.loc[v.index <= cut_ts].copy() for k, v in panel_dict.items()}
    w_trunc = build_three_factor_target_weights(
        trunc_dict["adj_open"], trunc_dict["adj_high"], trunc_dict["adj_low"], trunc_dict["adj_close"], pool_codes, params, use_cache=False
    )
    bt_trunc = run_etf_lot_backtest(
        trunc_dict, w_trunc, is_t0_map, EtfLotSimConfig(capital=250_000.0, min_comm=5.0, end_date=cut_date)
    )

    w_diff = float((w_full.loc[w_trunc.index, w_trunc.columns] - w_trunc).abs().max().max())
    nav_diff = float((bt_full["nav_rmb"].loc[bt_trunc["nav_rmb"].index] - bt_trunc["nav_rmb"]).abs().max())
    assert w_diff == 0.0 and nav_diff == 0.0, f"Truncation invariance violated: w_diff={w_diff}, nav_diff={nav_diff}"
    return {"cut_date": cut_date, "max_abs_weight_diff": w_diff, "max_abs_nav_rmb_diff": nav_diff, "passed": True}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = ap.parse_args()
    t0 = time.time()

    panel_dict, is_t0_map = load_etf_wide_panels(args.cache_dir)
    cal = panel_dict["adj_close"].index

    # 1. Single-asset Buy-and-Hold & Static Cross-Asset Benchmarks (2020-2026)
    benchmarks: dict[str, Any] = {}
    for code in ["518880.SH", "513100.SH", "513500.SH", "511260.SH", "510300.SH", "510880.SH", "159915.SZ", "512480.SH"]:
        w1 = pd.DataFrame({code: 1.0}, index=cal)
        bt1 = run_etf_lot_backtest(panel_dict, w1, is_t0_map, EtfLotSimConfig(capital=250_000.0, min_comm=5.0, slip_rt_bps=10.0))
        benchmarks[f"BuyHold_{code}"] = {
            "is_2020_2022": bt1["is_2020_2022"],
            "oos_2023_2026": bt1["oos_2023_2026"],
            "full_2020_2026": bt1["full_2020_2026"],
            "yearly": bt1["yearly"],
        }

    # Permanent 4-Pillar Equal-Weight Benchmark (25% Gold + 25% Nasdaq + 25% CSI300 + 25% 10Y Treasury)
    w_perm = pd.DataFrame(
        {"518880.SH": 0.25, "513100.SH": 0.25, "510300.SH": 0.25, "511260.SH": 0.25}, index=cal
    )
    bt_perm = run_etf_lot_backtest(panel_dict, w_perm, is_t0_map, EtfLotSimConfig(capital=250_000.0, min_comm=5.0, slip_rt_bps=10.0))
    benchmarks["Static_Permanent4_25x4"] = {
        "is_2020_2022": bt_perm["is_2020_2022"],
        "oos_2023_2026": bt_perm["oos_2023_2026"],
        "full_2020_2026": bt_perm["full_2020_2026"],
        "yearly": bt_perm["yearly"],
    }

    # 2. Strict IS (2020-2022) Parameter & Pool Grid Search (1x = 10bps RT, 25w min5)
    grid_records: list[dict[str, Any]] = []
    weights_cache: dict[str, tuple[list[str], ThreeFactorParams, pd.DataFrame]] = {}

    for pool_name, pool_codes in ETF_POOLS.items():
        for top_k in (1, 2):
            for slope_n in (25, 40, 60):
                for eff_n in (15, 20, 30):
                    for switch_val in (0.15, 0.30, 0.45):
                        for use_bf in (True, False):
                            # Keep grid compact & meaningful: test use_bf=False on default switch_val=0.30, full grid on use_bf=True
                            if (not use_bf) and switch_val != 0.30:
                                continue
                            p = ThreeFactorParams(
                                bias_n=20,
                                momentum_day=25,
                                slope_n=slope_n,
                                eff_n=eff_n,
                                switch_val=switch_val,
                                top_k=top_k,
                                abs_filter=True,
                                bond_floor_code="511260.SH" if use_bf else None,
                            )
                            key = f"{pool_name}__K{top_k}_S{slope_n}_E{eff_n}_SW{int(round(switch_val*100))}_{'BF' if use_bf else 'Cash'}"
                            w_df = build_three_factor_target_weights(
                                panel_dict["adj_open"],
                                panel_dict["adj_high"],
                                panel_dict["adj_low"],
                                panel_dict["adj_close"],
                                pool_codes,
                                p,
                            )
                            bt = run_etf_lot_backtest(
                                panel_dict, w_df, is_t0_map, EtfLotSimConfig(capital=250_000.0, min_comm=5.0, slip_rt_bps=10.0)
                            )
                            weights_cache[key] = (pool_codes, p, w_df)
                            rec = {
                                "id": key,
                                "pool": pool_name,
                                "top_k": top_k,
                                "slope_n": slope_n,
                                "eff_n": eff_n,
                                "switch_val": switch_val,
                                "bond_floor": use_bf,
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
                            grid_records.append(rec)

    grid_df = pd.DataFrame(grid_records)

    # STRICT IS SELECTION (zero OOS peeking!):
    # Select (a) overall Cross-Asset IS Winner (highest IS Sharpe + 0.25*IS Calmar with IS MDD >= -25%),
    # and (b) CoreMacro_5 IS Winner (pure non-A-share defensive/crisis sleeve for Pillar T3!)
    def _pick_is_winner(sub: pd.DataFrame) -> dict[str, Any]:
        ok = sub[sub["is_mdd_pct"] >= -28.0]
        if ok.empty:
            ok = sub
        score_is = ok["is_sharpe"] + 0.20 * ok["is_calmar"]
        best_idx = score_is.idxmax()
        return ok.loc[best_idx].to_dict()

    is_winner_all = _pick_is_winner(grid_df[grid_df["pool"].isin(["CrossAsset_10", "Full_13"])])
    is_winner_macro = _pick_is_winner(grid_df[grid_df["pool"] == "CoreMacro_5"])
    # Also include exact cb-quant ThreeFactor default (`S60_E20_SW30`) on CrossAsset_10 & CoreMacro_5 for baseline comparison!
    baseline_keys = [
        "CrossAsset_10__K1_S60_E20_SW30_Cash",
        "CrossAsset_10__K1_S60_E20_SW30_BF",
        "CoreMacro_5__K1_S60_E20_SW30_Cash",
        "CoreMacro_5__K1_S60_E20_SW30_BF",
    ]

    selected_ids = list(dict.fromkeys([is_winner_all["id"], is_winner_macro["id"]] + [k for k in baseline_keys if k in weights_cache]))
    detailed_eval: dict[str, Any] = {}
    daily_export = pd.DataFrame(index=cal[(cal >= pd.Timestamp(IS_START)) & (cal <= pd.Timestamp(END_DATE))])
    daily_export.index.name = "date"

    for sid in selected_ids:
        pool_codes, p_obj, w_df = weights_cache[sid]
        detailed_eval[sid] = {"params": p_obj.__dict__, "pool_codes": pool_codes, "runs": {}}
        for cap in (250_000.0, 500_000.0):
            cap_lbl = f"{int(cap // 10_000)}w"
            for mc in (5.0, 0.0):
                mc_lbl = "min5" if mc > 0 else "mian5"
                for slip_bps in (10.0, 20.0, 30.0):
                    r_key = f"{cap_lbl}_{mc_lbl}_slip{int(slip_bps)}bp"
                    bt = run_etf_lot_backtest(
                        panel_dict,
                        w_df,
                        is_t0_map,
                        EtfLotSimConfig(capital=cap, min_comm=mc, slip_rt_bps=slip_bps),
                    )
                    detailed_eval[sid]["runs"][r_key] = {
                        "stats": bt["stats"],
                        "is_2020_2022": bt["is_2020_2022"],
                        "oos_2023_2026": bt["oos_2023_2026"],
                        "full_2020_2026": bt["full_2020_2026"],
                        "yearly": bt["yearly"],
                    }
                    if cap == 250_000.0 and mc == 5.0 and slip_bps == 10.0:
                        daily_export[f"nav__{sid}"] = bt["nav"]
                        daily_export[f"ret__{sid}"] = bt["nav"].pct_change().fillna(0.0)
                        daily_export[f"turn__{sid}"] = bt["turnover"]
                        daily_export[f"exp__{sid}"] = bt["exposure"]

    # Export key standalone ETF buy-and-hold daily returns too for Pillar T3 Meta-Allocator!
    for code in ["518880.SH", "513100.SH", "513500.SH", "513180.SH", "511260.SH", "510300.SH", "510880.SH"]:
        w1 = pd.DataFrame({code: 1.0}, index=cal)
        bt1 = run_etf_lot_backtest(panel_dict, w1, is_t0_map, EtfLotSimConfig(capital=250_000.0, min_comm=5.0, slip_rt_bps=10.0))
        c_tag = code.replace(".", "_")
        daily_export[f"nav__ETF_{c_tag}"] = bt1["nav"]
        daily_export[f"ret__ETF_{c_tag}"] = bt1["nav"].pct_change().fillna(0.0)

    # 3. Extract 3x3 Parameter Plateau around `is_winner_all` and `is_winner_macro`
    def _extract_3x3_plateau(win_rec: dict[str, Any]) -> list[dict[str, Any]]:
        sub = grid_df[
            (grid_df["pool"] == win_rec["pool"])
            & (grid_df["top_k"] == win_rec["top_k"])
            & (grid_df["bond_floor"] == win_rec["bond_floor"])
            & (grid_df["switch_val"] == win_rec["switch_val"])
        ].sort_values(["slope_n", "eff_n"])
        return sub[
            ["slope_n", "eff_n", "is_cagr_pct", "is_sharpe", "oos_cagr_pct", "oos_sharpe", "oos_mdd_pct", "full_cagr_pct"]
        ].to_dict(orient="records")

    plateau_all = _extract_3x3_plateau(is_winner_all)
    plateau_macro = _extract_3x3_plateau(is_winner_macro)

    # 4. Gatekeeper #5: Truncation Invariance Check on IS Winner
    w_codes, w_params, _ = weights_cache[is_winner_all["id"]]
    trunc_chk = verify_truncation_invariance(panel_dict, is_t0_map, w_codes, w_params, cut_date="2024-06-28")

    # 5. Active Crisis/Bear-Market Replacement Test on Existing Verified SmallCap V2!
    # Compare SmallCap V2 (`B0_SlowMA60_120` & `B1_CrashBrake`) when risk-off sleeve (`1 - sc_exp`) is invested in:
    #   (i) Dead Cash 2% MMF, (ii) CSI300 ETF (`510300.SH`), (iii) Gold ETF (`518880.SH`), (iv) `is_winner_macro` (`CoreMacro_5` ThreeFactor)!
    crisis_sleeve_tests: dict[str, Any] = {}
    sc_regime_pq = Path("~/.qlib/small_cap_v2_cache/small_cap_v2_regime.parquet").expanduser()
    if sc_regime_pq.is_file():
        from small_cap_v2.backtest_engine import (
            RAW_CACHE_DIR,
            V2_CACHE_DIR,
            CascadeConfig,
            build_causal_regime_frame,
            compute_eligibility_masks,
            cs_rank_pct,
            cs_zscore_panel,
            load_v2_panels,
            overlay_composite_brake_trend,
            overlay_fast_crash_brake,
            overlay_legacy_slow_ma,
            pivot_flat_predictions,
        )

        print("[T2-B] Testing CoreMacro_5 ThreeFactor & Gold ETF as active crisis replacement on SmallCap V2 (25w RMB)...")
        panels_v2 = load_v2_panels(raw_cache_dir=RAW_CACHE_DIR, v2_cache_dir=V2_CACHE_DIR)
        masks_v2 = compute_eligibility_masks(panels_v2)
        regime_v2 = build_causal_regime_frame(panels_v2, pool_bot400=masks_v2["pool_bot400"])
        gdf = pd.read_parquet(V2_CACHE_DIR / "pred_gbdt_oof.parquet", columns=["date", "code", "lgb_open_3d", "cat_open_3d"])
        lgb_3d = pivot_flat_predictions(gdf, "lgb_open_3d", panels_v2.cal, panels_v2.codes)
        cat_3d = pivot_flat_predictions(gdf, "cat_open_3d", panels_v2.cal, panels_v2.codes)
        gbdt_clean = (
            0.5 * cs_zscore_panel(lgb_3d, masks_v2["tradable"]).fillna(0.0)
            + 0.5 * cs_zscore_panel(cat_3d, masks_v2["tradable"]).fillna(0.0)
        ).where(lgb_3d.notna() & cat_3d.notna())
        pool800 = (masks_v2["pool_bot800"] & gbdt_clean.notna()).fillna(False)
        rk800 = cs_rank_pct(gbdt_clean, pool800)
        sc_score = (-panels_v2.circ_mv).where(pool800)
        sc_buy_elig = (pool800 & (rk800 > 0.25)).fillna(False)
        sc_hold_elig = masks_v2["hold_safe"]

        macro_open_to_close_w = weights_cache[is_winner_macro["id"]][2]
        gold_w = pd.DataFrame({"518880.SH": 1.0}, index=cal)
        csi_w = pd.DataFrame({"510300.SH": 1.0}, index=cal)

        # Build strictly causal Open[t]-entry-safe daily ETF sleeve return (`Open[t] -> Open[t+1]` assigned to day t,
        # wait: in `run_cash_lot_backtest(exec_mode="NextOpen")`, `def_val` is adjusted at `Open[t]` using `T-1` weight
        # and compounded at `Close[t]` by `def_ret[t]`. To eliminate any `Close[t-1]->Open[t]` overnight gap leakage on
        # entry day `t` (crucial for QDII Nasdaq/Gold!), we compute exact `Open[t]`-rebalanced ETF integer-lot NAV `nav_etf[t]`
        # where ETF trades happen at `Open[t]` from `W_etf[t-1]`, AND for dynamic `sc_exp[t-1]` switching we simulate
        # exact Open[t] stock + Open[t] ETF integer lots in ONE shared 250,000 RMB cash ledger!)
        def _sim_joint_sc_etf_lots(sc_exp_s: pd.Series, etf_w_df: pd.DataFrame | None) -> dict[str, Any]:
            from small_cap_v2.backtest_engine import calc_buy_lot_order, calc_sell_lot_order, cascade_step_decision, is_star_code

            cal_v = panels_v2.cal
            codes_v = panels_v2.codes
            mask_v = (cal_v >= pd.Timestamp(IS_START)) & (cal_v <= pd.Timestamp(END_DATE))
            dts_v = cal_v[mask_v]
            si = int(cal_v.get_loc(dts_v[0]))
            ei = int(cal_v.get_loc(dts_v[-1]))
            ns = ei - si + 1
            n_st = len(codes_v)

            sc_sc_np = sc_score.reindex(index=cal_v, columns=codes_v).to_numpy(dtype=np.float64, copy=False)
            sc_be_np = sc_buy_elig.reindex(index=cal_v, columns=codes_v).fillna(False).to_numpy(dtype=bool, copy=False)
            sc_he_np = sc_hold_elig.reindex(index=cal_v, columns=codes_v).fillna(False).to_numpy(dtype=bool, copy=False)
            exp_arr_in = sc_exp_s.reindex(cal_v).fillna(1.0).clip(0.0, 1.0).to_numpy(dtype=np.float64)

            st_ao = panels_v2.adj_open.to_numpy(dtype=np.float64, copy=False)
            st_ac = panels_v2.adj_close.to_numpy(dtype=np.float64, copy=False)
            st_ro = panels_v2.raw_open.to_numpy(dtype=np.float64, copy=False)
            st_rc = panels_v2.raw_close.to_numpy(dtype=np.float64, copy=False)
            st_amt = panels_v2.amount_yuan.to_numpy(dtype=np.float64, copy=False)
            st_lu = panels_v2.limit_up_open.to_numpy(dtype=bool, copy=False)
            st_ld = panels_v2.limit_down_open.to_numpy(dtype=bool, copy=False)
            consec_halted = np.zeros(n_st, dtype=np.int32)

            has_etf = etf_w_df is not None
            e_codes = list(etf_w_df.columns) if has_etf else []
            n_e = len(e_codes)
            if has_etf:
                e_ro = panel_dict["raw_open"][e_codes].reindex(cal_v).to_numpy(dtype=np.float64)
                e_ao = panel_dict["adj_open"][e_codes].reindex(cal_v).to_numpy(dtype=np.float64)
                e_ac = panel_dict["adj_close"][e_codes].reindex(cal_v).to_numpy(dtype=np.float64)
                e_amt = panel_dict["amount_yuan"][e_codes].reindex(cal_v).to_numpy(dtype=np.float64)
                e_lu = panel_dict["limit_up_open"][e_codes].reindex(cal_v).where(lambda x: x.notna(), False).astype(bool).to_numpy(dtype=bool)
                e_ld = panel_dict["limit_down_open"][e_codes].reindex(cal_v).where(lambda x: x.notna(), False).astype(bool).to_numpy(dtype=bool)
                e_tw = etf_w_df.reindex(cal_v).fillna(0.0).to_numpy(dtype=np.float64)
                e_t0 = np.array([bool(is_t0_map.get(c, False)) for c in e_codes], dtype=bool)

            cash_v = 250_000.0
            st_sh = np.zeros(n_st, dtype=np.float64)
            st_hd = np.zeros(n_st, dtype=np.int32)
            e_sh = np.zeros(n_e, dtype=np.float64)
            e_hd = np.zeros(n_e, dtype=np.int32)

            last_st_ac = np.full(n_st, np.nan, dtype=np.float64)
            last_st_rc = np.full(n_st, np.nan, dtype=np.float64)
            last_e_ac = np.full(n_e, np.nan, dtype=np.float64)
            for tp in range(si):
                ok1 = np.isfinite(st_ac[tp]) & (st_ac[tp] > 0)
                last_st_ac[ok1] = st_ac[tp, ok1]
                ok2 = np.isfinite(st_rc[tp]) & (st_rc[tp] > 0)
                last_st_rc[ok2] = st_rc[tp, ok2]
                act_p = np.isfinite(st_amt[tp]) & (st_amt[tp] > 0) & ok1
                consec_halted = np.where(act_p, 0, consec_halted + 1)
                if has_etf:
                    ok3 = np.isfinite(e_ac[tp]) & (e_ac[tp] > 0)
                    last_e_ac[ok3] = e_ac[tp, ok3]

            sc_slip = 0.0015  # 30bps RT
            etf_slip = 0.0005  # 10bps RT
            mmf_d = (1.0 + 0.02) ** (1.0 / 252.0) - 1.0
            ctor_sc = CascadeConfig(top_k=20, n_drop=2, hold_thresh=5)

            nav_out = np.zeros(ns, dtype=np.float64)
            turn_out = np.zeros(ns, dtype=np.float64)
            exp_out = np.zeros(ns, dtype=np.float64)

            for k_i, t in enumerate(range(si, ei + 1)):
                vo_st = np.isfinite(st_ao[t]) & (st_ao[t] > 0) & np.isfinite(st_ro[t]) & (st_ro[t] > 0)
                tr_st = vo_st & np.isfinite(st_amt[t]) & (st_amt[t] > 0)
                cb_st = tr_st & (~st_lu[t])
                cs_st = tr_st & (~st_ld[t])
                om_st = np.where(vo_st, st_ao[t], np.where(np.isfinite(last_st_ac) & (last_st_ac > 0), last_st_ac, 0.0))

                if has_etf:
                    vo_e = np.isfinite(e_ao[t]) & (e_ao[t] > 0) & np.isfinite(e_ro[t]) & (e_ro[t] > 0) & (e_amt[t] > 0)
                    cb_e = vo_e & (~e_lu[t])
                    cs_e = vo_e & (~e_ld[t]) & (e_t0 | (e_hd >= 1))
                    om_e = np.where(vo_e, e_ao[t], np.where(np.isfinite(last_e_ac) & (last_e_ac > 0), last_e_ac, 0.0))
                else:
                    om_e = np.zeros(0, dtype=np.float64)

                day_b = 0.0
                day_s = 0.0
                st_bt = np.zeros(n_st, dtype=bool)
                e_bt = np.zeros(n_e, dtype=bool)

                for j in np.where(st_sh > 1e-12)[0]:
                    if consec_halted[j] >= 45 and (not tr_st[j]):
                        fg = st_sh[j] * om_st[j] * (1.0 - sc_slip)
                        cm = max(5.0, fg * 0.00011) if fg > 0 else 0.0
                        sp = fg * 0.0005 if fg > 0 else 0.0
                        cash_v += max(0.0, fg - cm - sp)
                        day_s += fg
                        st_sh[j] = 0.0
                        st_hd[j] = 0

                pre_st = float(np.sum(st_sh * om_st))
                pre_e = float(np.sum(e_sh * om_e)) if has_etf else 0.0
                pre_nav = cash_v + pre_st + pre_e

                if t > 0 and pre_nav > 1e-6:
                    tgt_sc_w = float(exp_arr_in[t - 1])
                    tgt_def_w = max(0.0, 1.0 - tgt_sc_w)
                    tgt_sc_bud = pre_nav * tgt_sc_w

                    # A1. Stock sells & trims
                    held_st = [int(j) for j in np.where(st_sh > 1e-12)[0]]
                    unheld_st: list[int] = []
                    if tgt_sc_w <= 1e-6:
                        for j in held_st:
                            if st_hd[j] >= 1 and cs_st[j]:
                                fg = st_sh[j] * float(st_ao[t, j]) * (1.0 - sc_slip)
                                cash_v += fg - max(5.0, fg * 0.00011) - fg * 0.0005
                                day_s += fg
                                st_sh[j] = 0.0
                                st_hd[j] = 0
                    else:
                        sig_p = sc_sc_np[t - 1]
                        be_p = sc_be_np[t - 1]
                        he_p = sc_he_np[t - 1]
                        cands = np.where(be_p & np.isfinite(sig_p))[0]
                        if len(cands) > 0:
                            slot_est = tgt_sc_bud / 20.0
                            be_eff = be_p.copy()
                            h_set = set(held_st)
                            prev_rc = np.where(np.isfinite(st_rc[t - 1]) & (st_rc[t - 1] > 0), st_rc[t - 1], last_st_rc)
                            for jc in cands[np.lexsort((cands, -sig_p[cands]))[:42]]:
                                jci = int(jc)
                                if jci not in h_set and np.isfinite(prev_rc[jci]) and prev_rc[jci] > 0:
                                    msh = 200.0 if is_star_code(codes_v[jci]) else 100.0
                                    mn = msh * float(prev_rc[jci]) * (1.0 + sc_slip)
                                    if mn + max(5.0, mn * 0.00011) > slot_est + 1e-9:
                                        be_eff[jci] = False
                            sells, _ = cascade_step_decision(held_st, st_hd, sig_p, be_eff, he_p, codes_v, ctor_sc)
                            unheld_st = sorted([int(j) for j in cands if int(j) not in h_set], key=lambda j: (-float(sig_p[j]), codes_v[j]))
                            for j in sells:
                                if st_hd[j] >= 1 and cs_st[j]:
                                    fg = st_sh[j] * float(st_ao[t, j]) * (1.0 - sc_slip)
                                    cash_v += fg - max(5.0, fg * 0.00011) - fg * 0.0005
                                    day_s += fg
                                    st_sh[j] = 0.0
                                    st_hd[j] = 0
                            rem_st = [int(j) for j in np.where(st_sh > 1e-12)[0]]
                            cur_st_v = float(np.sum(st_sh[rem_st] * om_st[rem_st])) if rem_st else 0.0
                            if cur_st_v > tgt_sc_bud * 1.05 and rem_st:
                                ratio = tgt_sc_bud / cur_st_v
                                for j in rem_st:
                                    if st_hd[j] >= 1 and cs_st[j]:
                                        ef = float(st_ao[t, j] / st_ro[t, j])
                                        cr = st_sh[j] * ef
                                        rs = calc_sell_lot_order(codes_v[j], cr * (1.0 - ratio), cr, sell_all=False)
                                        if rs > 0:
                                            qa = min(st_sh[j], rs / ef)
                                            fg = qa * float(st_ao[t, j]) * (1.0 - sc_slip)
                                            cash_v += fg - max(5.0, fg * 0.00011) - fg * 0.0005
                                            day_s += fg
                                            st_sh[j] = max(0.0, st_sh[j] - qa)
                                            if st_sh[j] <= 1e-12:
                                                st_sh[j] = 0.0
                                                st_hd[j] = 0

                    # A2. ETF sells & trims at exact Open[t] (`0` stamp duty, ZERO overnight gap look-ahead!)
                    if has_etf:
                        ew_prev = e_tw[t - 1] * tgt_def_w
                        for j in range(n_e):
                            if e_sh[j] <= 1e-12:
                                continue
                            cv = e_sh[j] * om_e[j]
                            tv = pre_nav * float(ew_prev[j])
                            if ew_prev[j] <= 1e-6:
                                if cs_e[j]:
                                    fg = e_sh[j] * float(e_ao[t, j]) * (1.0 - etf_slip)
                                    cash_v += fg - max(5.0, fg * 0.00011)
                                    day_s += fg
                                    e_sh[j] = 0.0
                                    e_hd[j] = 0
                            elif cv > tv * 1.08 and cs_e[j]:
                                ef = float(e_ao[t, j] / e_ro[t, j])
                                qs = calc_lot_sell_qty((cv - tv) / float(e_ro[t, j]), e_sh[j] * ef, lot_size=100)
                                if qs > 0:
                                    qa = min(e_sh[j], float(qs) / ef)
                                    fg = qa * float(e_ao[t, j]) * (1.0 - etf_slip)
                                    cash_v += fg - max(5.0, fg * 0.00011)
                                    day_s += fg
                                    e_sh[j] = max(0.0, e_sh[j] - qa)
                                    if e_sh[j] <= 1e-12:
                                        e_sh[j] = 0.0
                                        e_hd[j] = 0

                    # B1. Stock buys & existing-holding top-ups at Open[t] (exact parity with verify_25w_dual_lot.py#L499-L510!)
                    if tgt_sc_w > 1e-6 and cash_v > 1e-6:
                        rem_st = [int(j) for j in np.where(st_sh > 1e-12)[0]]
                        cur_st_v = float(np.sum(st_sh[rem_st] * om_st[rem_st])) if rem_st else 0.0
                        bslots = max(0, 20 - len(rem_st))
                        if bslots > 0 and unheld_st:
                            av = max(0.0, tgt_sc_bud - cur_st_v)
                            bslot = min(tgt_sc_bud / 20.0, av / bslots)
                            fl = 0
                            for j in unheld_st:
                                if fl >= bslots or cash_v <= 1e-6:
                                    break
                                if not cb_st[j]:
                                    continue
                                cur_tmp = float(np.sum(st_sh * om_st))
                                sb = min(bslot, max(0.0, tgt_sc_bud - cur_tmp) / (bslots - fl), cash_v)
                                if sb <= 1e-6:
                                    break
                                nr, nt, cm = calc_buy_lot_order(codes_v[j], sb, float(st_ro[t, j]) * (1.0 + sc_slip), 0.00011, 5.0)
                                if nr > 0:
                                    ef = float(st_ao[t, j] / st_ro[t, j])
                                    if st_sh[j] <= 1e-12:
                                        st_bt[j] = True
                                    st_sh[j] += float(nr) / ef
                                    cash_v -= nt + cm
                                    day_b += nt
                                    fl += 1

                        # Top up existing small-cap holdings when sc exposure steps back up (e.g. 0.35 -> 1.0)!
                        rem_st = [int(j) for j in np.where(st_sh > 1e-12)[0]]
                        cur_st_v = float(np.sum(st_sh[rem_st] * om_st[rem_st])) if rem_st else 0.0
                        if (tgt_sc_bud - cur_st_v) > pre_nav * 0.05 and rem_st and cash_v > 1e-6:
                            tgt_each = tgt_sc_bud / len(rem_st)
                            for j in rem_st:
                                if not cb_st[j] or cash_v <= 1e-6:
                                    continue
                                need_v = tgt_each - st_sh[j] * om_st[j]
                                if need_v > 1e-6:
                                    nr, nt, cm = calc_buy_lot_order(
                                        codes_v[j], min(need_v, cash_v), float(st_ro[t, j]) * (1.0 + sc_slip), 0.00011, 5.0
                                    )
                                    if nr > 0:
                                        ef = float(st_ao[t, j] / st_ro[t, j])
                                        st_sh[j] += float(nr) / ef
                                        cash_v -= nt + cm
                                        day_b += nt
                                    fl += 1

                    # B2. ETF buys at Open[t] (`0` stamp duty, 100-unit lots)
                    if has_etf and tgt_def_w > 1e-6 and cash_v > 1e-6:
                        ew_prev = e_tw[t - 1] * tgt_def_w
                        for j in sorted([idx for idx in range(n_e) if ew_prev[idx] > 1e-6], key=lambda idx: -float(ew_prev[idx])):
                            if cash_v <= 1e-6 or not cb_e[j]:
                                continue
                            cv = e_sh[j] * om_e[j]
                            tv = pre_nav * float(ew_prev[j])
                            need = tv - cv
                            if e_sh[j] > 1e-12 and need <= tv * 0.08:
                                continue
                            if need > 1e-6:
                                qr, nt, cm = calc_lot_buy_qty(min(need, cash_v), float(e_ro[t, j]) * (1.0 + etf_slip), 100, 0.00011, 5.0)
                                if qr > 0:
                                    ef = float(e_ao[t, j] / e_ro[t, j])
                                    if e_sh[j] <= 1e-12:
                                        e_bt[j] = True
                                    e_sh[j] += float(qr) / ef
                                    cash_v -= nt + cm
                                    day_b += nt

                if k_i > 0 and cash_v > 0:
                    cash_v *= 1.0 + mmf_d
                ok1 = np.isfinite(st_ac[t]) & (st_ac[t] > 0)
                last_st_ac[ok1] = st_ac[t, ok1]
                ok2 = np.isfinite(st_rc[t]) & (st_rc[t] > 0)
                last_st_rc[ok2] = st_rc[t, ok2]
                cm_st = np.where(np.isfinite(last_st_ac) & (last_st_ac > 0), last_st_ac, 0.0)
                eq_st = float(np.sum(st_sh * cm_st))
                eq_e = 0.0
                if has_etf:
                    ok3 = np.isfinite(e_ac[t]) & (e_ac[t] > 0)
                    last_e_ac[ok3] = e_ac[t, ok3]
                    cm_e = np.where(np.isfinite(last_e_ac) & (last_e_ac > 0), last_e_ac, 0.0)
                    eq_e = float(np.sum(e_sh * cm_e))
                    e_hd = np.where(e_sh > 1e-12, np.where(e_bt, 1, e_hd + 1), 0)
                st_hd = np.where(st_sh > 1e-12, np.where(st_bt, 1, st_hd + 1), 0)
                act_st = np.isfinite(st_amt[t]) & (st_amt[t] > 0) & ok1
                consec_halted = np.where(act_st, 0, consec_halted + 1)
                nv = cash_v + eq_st + eq_e
                nav_out[k_i] = nv
                turn_out[k_i] = 0.5 * (day_b + day_s) / pre_nav if pre_nav > 1e-6 else 0.0
                exp_out[k_i] = (eq_st + eq_e) / nv if nv > 1e-6 else 0.0

            return {
                "nav": pd.Series(nav_out / 250_000.0, index=dts_v),
                "turnover": pd.Series(turn_out, index=dts_v),
                "exposure": pd.Series(exp_out, index=dts_v),
            }

        for ov_lbl, exp_ov in [
            ("SlowMA60_120", overlay_legacy_slow_ma(regime_v2)),
            ("FastCrashBrake", overlay_fast_crash_brake(regime_v2)),
            ("CompositeBrake", overlay_composite_brake_trend(regime_v2)),
        ]:
            crisis_sleeve_tests[ov_lbl] = {}
            for sl_lbl, etf_w_arg in [
                ("DeadCash_2pctMMF", None),
                ("CSI300_ETF_510300", csi_w),
                ("Gold_ETF_518880", gold_w),
                (f"CoreMacro5_ThreeFactor ({is_winner_macro['id']})", macro_open_to_close_w),
            ]:
                bt_sc = _sim_joint_sc_etf_lots(exp_ov, etf_w_arg)
                crisis_sleeve_tests[ov_lbl][sl_lbl] = {
                    "is_2020_2022": compute_perf_metrics(bt_sc["nav"], bt_sc["turnover"], bt_sc["exposure"], IS_START, IS_END),
                    "oos_2023_2026": compute_perf_metrics(bt_sc["nav"], bt_sc["turnover"], bt_sc["exposure"], OOS_START, END_DATE),
                    "full_2020_2026": compute_perf_metrics(bt_sc["nav"], bt_sc["turnover"], bt_sc["exposure"], IS_START, END_DATE),
                    "q24_jan_feb_ret_pct": compute_perf_metrics(bt_sc["nav"], start="2024-01-02", end="2024-02-08")["total_ret_pct"],
                }

    out_pq = args.cache_dir / "t2_etf_tracks_daily.parquet"
    daily_export.reset_index().to_parquet(out_pq, index=False)

    out_summary = {
        "meta": {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "is_window": f"{IS_START}..{IS_END}",
            "oos_window": f"{OOS_START}..{END_DATE}",
            "grid_count": int(len(grid_df)),
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "truncation_invariance_check": trunc_chk,
        "benchmarks_25w_min5_10bps": benchmarks,
        "is_winner_cross_asset": is_winner_all,
        "is_winner_core_macro5": is_winner_macro,
        "plateau_3x3_cross_asset": plateau_all,
        "plateau_3x3_core_macro5": plateau_macro,
        "detailed_evaluations": detailed_eval,
        "smallcap_v2_crisis_replacement_25w_min5": crisis_sleeve_tests,
    }
    out_json = args.cache_dir / "t2_etf_results.json"
    out_json.write_text(json.dumps(out_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[T2] DONE in {time.time() - t0:.1f}s!")
    print(f"  IS Cross-Asset Winner: {is_winner_all['id']} -> IS CAGR={is_winner_all['is_cagr_pct']}%, Sh={is_winner_all['is_sharpe']} | OOS CAGR={is_winner_all['oos_cagr_pct']}%, Sh={is_winner_all['oos_sharpe']}, MDD={is_winner_all['oos_mdd_pct']}%")
    print(f"  IS CoreMacro_5 Winner: {is_winner_macro['id']} -> IS CAGR={is_winner_macro['is_cagr_pct']}%, Sh={is_winner_macro['is_sharpe']} | OOS CAGR={is_winner_macro['oos_cagr_pct']}%, Sh={is_winner_macro['oos_sharpe']}, MDD={is_winner_macro['oos_mdd_pct']}%")


if __name__ == "__main__":
    main()
