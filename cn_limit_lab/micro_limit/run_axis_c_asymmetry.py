"""Axis C — Solving the Micro-Cap Stampede Asymmetry:
Two-Stage Panic Brake + Capitulation V-Bottom Re-entry + Active Offensive Defensive Sleeves.

Strictly IS-calibrated & IS-selected (`2020-01-02 .. 2022-12-30`) on exact `25w` `最低5元` `30bps` RT
single-account integer lots, then evaluated untouched on Pure OOS (`2023-01-03 .. 2026-12-14`) across:
  - Both the Axis A Pure-Rule Champion (Zero ML!) AND the Axis B ML+Rule Hybrid Champion;
  - `25w` (250,000 RMB) and `50w` (500,000 RMB), `免5` & `最低5元`;
  - `1x` (`30bps` RT micro-cap / `10bps` RT ETF & CSI300) and `2x` (`60bps` RT micro-cap / `20bps` RT ETF & CSI300);
  - `3x3` Parameter Plateau on the Crash-Brake & V-Bottom Re-entry thresholds!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd

from cn_limit_lab.micro_limit.micro_limit_engine import (
    ANCHOR_DATE,
    AccountSimConfig,
    FastMarketStore,
    PortfolioSpec,
    build_causal_micro_regime,
    build_eligibility_and_pools,
    build_pure_panel_factors,
    cs_rank_pct_np,
    load_fast_market_store,
    precompute_daily_orders,
    run_account_lot_sim,
)
from cn_limit_lab.micro_limit.run_axis_a_rules import build_pit_hygiene_rank, build_rule_family_signals, pack_row, print_table
from cn_limit_lab.micro_limit.run_axis_b_hybrid import load_v2_ml_signals, pivot_pred_col


# ---------------------------------------------------------------------------
# Strictly Causal Exposure Overlays (Row T uses <= T close ONLY -> executes T+1 Open)
# ---------------------------------------------------------------------------


def overlay_legacy_slow_ma60_120(regime_df: pd.DataFrame, bear_exp: float = 0.35) -> pd.Series:
    ew = regime_df["micro_ew"]
    f = regime_df["micro_ma60"]
    s = regime_df["micro_ma120"]
    raw = pd.Series(0.70, index=ew.index, dtype="float64")
    raw[ew > f] = 1.0
    raw[ew <= s] = bear_exp
    raw[s.isna()] = 1.0
    idx = pd.DatetimeIndex(ew.index)
    anchor_pos = int(idx.searchsorted(ANCHOR_DATE))
    sample_mask = ((np.arange(len(idx), dtype=np.int64) - anchor_pos) % 5) == 0
    sampled = pd.Series(np.nan, index=ew.index, dtype="float64")
    sampled.loc[sample_mask] = raw.loc[sample_mask]
    return sampled.ffill().fillna(1.0)


def overlay_medium_trend_ma20_60(regime_df: pd.DataFrame, bear_exp: float = 0.0) -> pd.Series:
    ew = regime_df["micro_ew"]
    m20 = regime_df["micro_ma20"]
    m60 = regime_df["micro_ma60"]
    raw = pd.Series(0.50, index=ew.index, dtype="float64")
    raw[ew > m20] = 1.0
    raw[(ew <= m20) & (ew <= m60)] = bear_exp
    raw[m60.isna()] = 1.0
    idx = pd.DatetimeIndex(ew.index)
    anchor_pos = int(idx.searchsorted(ANCHOR_DATE))
    sample_mask = ((np.arange(len(idx), dtype=np.int64) - anchor_pos) % 3) == 0
    sampled = pd.Series(np.nan, index=ew.index, dtype="float64")
    sampled.loc[sample_mask] = raw.loc[sample_mask]
    return sampled.ffill().fillna(1.0)


def overlay_twostage_panic_vbottom(
    regime_df: pd.DataFrame,
    *,
    brake_exp: float = 0.0,
    dd10_trig: float = -0.075,
    limdn_trig: float = 0.045,
    limdn_ma3_trig: float = 0.030,
    breadth_trig: float = 0.22,
    climax_dd20: float = -0.12,
    climax_limdn10: float = 0.05,
    v_bounce_trig: float = 0.045,
    trend_reentry_breadth: float = 0.38,
    use_rel_strength_bleed: bool = False,
    bleed_exp: float = 0.25,
    use_crowding_trim: bool = False,
) -> pd.Series:
    """Strictly causal Two-Stage Panic Brake + Capitulation Exhaustion V-Bottom Re-entry.

    States:
      0 = NORMAL (1.0, or `bleed_exp` during slow structural blue-chip divergence if enabled)
      1 = BRAKED (`brake_exp`, typically 0.0 -> 100% in offensive defensive sleeve)
      2 = V_REBOUND_LOCK (1.0 -> holds V-bottom thrust from MA5 back above MA20 without whipsaw,
          guarded by V-bottom anchor low and fresh limit-down panic stop)
    """
    ew = regime_df["micro_ew"].to_numpy(dtype=np.float64)
    ma5 = regime_df["micro_ma5"].to_numpy(dtype=np.float64)
    ma10 = regime_df["micro_ma10"].to_numpy(dtype=np.float64)
    ma20 = regime_df["micro_ma20"].to_numpy(dtype=np.float64)
    ma40 = regime_df["micro_ma40"].to_numpy(dtype=np.float64)
    r1 = regime_df["micro_ret_1d"].to_numpy(dtype=np.float64)
    r3 = regime_df["micro_ret_3d"].to_numpy(dtype=np.float64)
    r5 = regime_df["micro_ret_5d"].to_numpy(dtype=np.float64)
    dd10 = regime_df["micro_dd_10d"].to_numpy(dtype=np.float64)
    dd20 = regime_df["micro_dd_20d"].to_numpy(dtype=np.float64)
    b5 = regime_df["micro_bounce_5d"].to_numpy(dtype=np.float64)
    br20 = regime_df["bot400_breadth_ma20"].to_numpy(dtype=np.float64)
    ld = regime_df["bot400_limdn_ratio"].to_numpy(dtype=np.float64)
    ld3 = regime_df["bot400_limdn_ma3"].to_numpy(dtype=np.float64)
    ld_max10 = regime_df["bot400_limdn_max10"].to_numpy(dtype=np.float64)
    illiq_z = regime_df["bot400_illiq_z60"].to_numpy(dtype=np.float64)
    crowd_z = regime_df["bot400_amt_share_z60"].to_numpy(dtype=np.float64)
    rel_csi20 = (
        regime_df["micro_vs_csi300_20d"].to_numpy(dtype=np.float64)
        if "micro_vs_csi300_20d" in regime_df.columns
        else np.zeros(len(ew), dtype=np.float64)
    )

    ew_min5 = pd.Series(ew).rolling(5, min_periods=1).min().to_numpy(dtype=np.float64)
    dd20_min15 = pd.Series(dd20).rolling(15, min_periods=1).min().to_numpy(dtype=np.float64)
    br20_min10 = pd.Series(br20).rolling(10, min_periods=1).min().to_numpy(dtype=np.float64)

    n = len(ew)
    out = np.ones(n, dtype=np.float64)
    state = 0  # 0=NORMAL, 1=BRAKED, 2=V_REBOUND_LOCK
    days_in_state = 0
    v_anchor_low = 0.0

    for i in range(n):
        below_ma20 = np.isfinite(ma20[i]) and (ew[i] < ma20[i])
        above_ma20 = np.isfinite(ma20[i]) and (ew[i] > ma20[i])
        above_ma5 = np.isfinite(ma5[i]) and (ew[i] > ma5[i])

        limdn_panic = (np.isfinite(ld[i]) and ld[i] >= limdn_trig) or (np.isfinite(ld3[i]) and ld3[i] >= limdn_ma3_trig)
        vel_crash = below_ma20 and (
            (np.isfinite(dd10[i]) and dd10[i] <= dd10_trig)
            or (np.isfinite(illiq_z[i]) and illiq_z[i] >= 1.6 and np.isfinite(r5[i]) and r5[i] <= -0.05)
        )
        breadth_collapse = below_ma20 and np.isfinite(br20[i]) and (br20[i] <= breadth_trig)

        if state == 0:
            if limdn_panic or vel_crash or breadth_collapse:
                state = 1
                days_in_state = 1
                out[i] = brake_exp
            else:
                base_e = 1.0
                if use_rel_strength_bleed:
                    below_ma40 = np.isfinite(ma40[i]) and (ew[i] < ma40[i])
                    if below_ma40 and np.isfinite(rel_csi20[i]) and (rel_csi20[i] <= -0.06) and (br20[i] < 0.35):
                        base_e = bleed_exp
                if use_crowding_trim:
                    if np.isfinite(crowd_z[i]) and (crowd_z[i] > 2.2) and np.isfinite(r1[i]) and (r1[i] < -0.015):
                        base_e = min(base_e, 0.50)
                days_in_state += 1
                out[i] = base_e

        elif state == 1:
            # While braked: check either Capitulation V-Bottom Thrust OR Clean Trend Recovery
            calm_no_limdn = (not np.isfinite(ld[i])) or (ld[i] < 0.020)
            had_climax = (
                (np.isfinite(dd20_min15[i]) and dd20_min15[i] <= climax_dd20)
                or (np.isfinite(ld_max10[i]) and ld_max10[i] >= climax_limdn10)
                or (np.isfinite(br20_min10[i]) and br20_min10[i] <= 0.14)
            )
            v_thrust = (
                days_in_state >= 2
                and had_climax
                and calm_no_limdn
                and np.isfinite(r1[i])
                and (r1[i] > 0.005)
                and above_ma5
                and np.isfinite(b5[i])
                and (b5[i] >= v_bounce_trig)
            )
            clean_trend_ok = (
                days_in_state >= 3
                and calm_no_limdn
                and above_ma20
                and np.isfinite(br20[i])
                and (br20[i] >= trend_reentry_breadth)
            )

            if v_thrust:
                state = 2
                days_in_state = 1
                v_anchor_low = float(ew_min5[i])
                out[i] = 1.0
            elif clean_trend_ok:
                state = 0
                days_in_state = 1
                out[i] = 1.0
            else:
                days_in_state += 1
                out[i] = brake_exp

        else:
            # state == 2: V_REBOUND_LOCK
            failed_v = (
                limdn_panic
                or (ew[i] <= v_anchor_low * 1.005)
                or (
                    days_in_state >= 5
                    and np.isfinite(ma10[i])
                    and (ew[i] < ma10[i])
                    and np.isfinite(r3[i])
                    and (r3[i] < -0.035)
                )
            )
            graduated = above_ma20 and np.isfinite(br20[i]) and (br20[i] >= trend_reentry_breadth) and (not limdn_panic)
            if failed_v:
                state = 1
                days_in_state = 1
                out[i] = brake_exp
            elif graduated:
                state = 0
                days_in_state = 1
                out[i] = 1.0
            else:
                days_in_state += 1
                out[i] = 1.0

    return pd.Series(out, index=regime_df.index, dtype="float64")


# ---------------------------------------------------------------------------
# Strictly Causal Cross-Asset ETF Target Weights (0 Stamp Duty, Real 100-unit Lots)
# ---------------------------------------------------------------------------


MAX_ETF_BUY_PREMIUM_PCT: float = 3.0


def build_causal_etf_sleeve_weights(
    store: FastMarketStore,
    mode: str,
    rebal_freq: int = 5,
    *,
    max_buy_prem_pct: float = MAX_ETF_BUY_PREMIUM_PCT,
) -> np.ndarray:
    """Build strictly causal `(n_cal, n_etfs)` target ETF weights at day T close (executes T+1 Open).

    Enforces QDII/ETF causal NAV premium buy gate (`causal_nav_prem_pct <= max_buy_prem_pct = 3.0%`)
    both at 5-day sampling AND as a daily causal post-sample safety cap (rerouting overpriced ETFs to
    `SH511260` 10Y Treasury Bond). Preserves legacy behavior 100% when `causal_nav_prem_pct is None`.
    """
    assert store.etfs is not None, "ETFPanelStore missing!"
    etfs = store.etfs
    cal = store.cal
    ecodes = etfs.codes
    n_cal, n_etfs = len(cal), len(ecodes)
    c_idx = {c: i for i, c in enumerate(ecodes)}

    ac_df = etfs.adj_close_df.astype(np.float64)
    ret1 = ac_df.pct_change(fill_method=None)
    ret20 = ac_df / ac_df.shift(20) - 1.0
    ret60 = ac_df / ac_df.shift(60) - 1.0
    vol20 = ret1.rolling(20, min_periods=10).std().replace(0.0, np.nan)
    vol60 = ret1.rolling(60, min_periods=20).std().replace(0.0, np.nan)
    ma40 = ac_df.rolling(40, min_periods=15).mean()
    ma60 = ac_df.rolling(60, min_periods=20).mean()
    mom_score = 0.5 * (ret20 / (vol20 + 1e-4)) + 0.5 * (ret60 / (vol60 + 1e-4))

    bond_i = c_idx["SH511260"]
    gold_i = c_idx["SH518880"]
    nas_i = c_idx["SH513100"]
    risk_pool = [c for c in ("SH518880", "SH513100", "SH510880", "SH510300") if c in c_idx]

    w_raw = np.zeros((n_cal, n_etfs), dtype=np.float64)
    ac_np = ac_df.to_numpy()
    ma40_np = ma40.to_numpy()
    ma60_np = ma60.to_numpy()
    r20_np = ret20.to_numpy()
    ms_np = mom_score.to_numpy()
    prem_np = getattr(etfs, "causal_nav_prem_pct", None)

    def _prem_ok(t_i: int, col_i: int) -> bool:
        if prem_np is None:
            return True
        pv = float(prem_np[t_i, col_i])
        return (not np.isfinite(pv)) or (pv <= max_buy_prem_pct)

    for t in range(n_cal):
        if mode == "pure_gold_518880":
            if (
                np.isfinite(ac_np[t, gold_i])
                and (not np.isfinite(ma60_np[t, gold_i]) or ac_np[t, gold_i] > ma60_np[t, gold_i])
                and _prem_ok(t, gold_i)
            ):
                w_raw[t, gold_i] = 1.0
            else:
                w_raw[t, bond_i] = 1.0
        elif mode == "gold_nasdaq_trend_bond":
            rem = 1.0
            for idx_e in (gold_i, nas_i):
                ok = (
                    np.isfinite(ac_np[t, idx_e])
                    and (not np.isfinite(ma40_np[t, idx_e]) or ac_np[t, idx_e] > ma40_np[t, idx_e])
                    and _prem_ok(t, idx_e)
                )
                if ok:
                    w_raw[t, idx_e] = 0.50
                    rem -= 0.50
            if rem > 1e-6:
                w_raw[t, bond_i] += rem
        elif mode == "multi_etf_top2_bond":
            cands: list[tuple[float, int]] = []
            for rc in risk_pool:
                ri = c_idx[rc]
                if (
                    np.isfinite(ac_np[t, ri])
                    and np.isfinite(ma40_np[t, ri])
                    and (ac_np[t, ri] > ma40_np[t, ri])
                    and np.isfinite(r20_np[t, ri])
                    and (r20_np[t, ri] > 0.0)
                    and np.isfinite(ms_np[t, ri])
                    and _prem_ok(t, ri)
                ):
                    cands.append((float(ms_np[t, ri]), ri))
            cands.sort(key=lambda x: (-x[0], x[1]))
            rem = 1.0
            for _, ri in cands[:2]:
                w_raw[t, ri] = 0.50
                rem -= 0.50
            if rem > 1e-6:
                w_raw[t, bond_i] += rem
        else:
            raise ValueError(f"Unknown ETF mode: {mode}")

    if rebal_freq > 1:
        anchor_pos = int(pd.DatetimeIndex(cal).searchsorted(ANCHOR_DATE))
        sample_mask = ((np.arange(n_cal, dtype=np.int64) - anchor_pos) % rebal_freq) == 0
        w_out = np.zeros_like(w_raw)
        cur = w_raw[0].copy()
        for t in range(n_cal):
            if sample_mask[t]:
                cur = w_raw[t].copy()
            elif prem_np is not None:
                # Daily causal post-sample safety cap: mid-week premium spike > max_buy_prem_pct latches into SH511260 until next sample!
                for e_i in range(n_etfs):
                    if e_i != bond_i and cur[e_i] > 1e-9 and not _prem_ok(t, e_i):
                        cur[bond_i] += cur[e_i]
                        cur[e_i] = 0.0
            w_out[t] = cur
        return w_out
    return w_raw


def is_asymmetry_objective(m_is: dict[str, Any]) -> float:
    """Pre-committed IS Selection Objective for Axis C (Timed Compounding + Drawdown Control):
    Rewards high IS Net CAGR, high IS Calmar & Sharpe, and caps IS MaxDD tightly!
    """
    cagr = float(m_is.get("cagr_252_pct", -999.0))
    sh = float(m_is.get("sharpe", -99.0))
    cal = min(float(m_is.get("calmar", 0.0)), 5.0)
    mdd = abs(float(m_is.get("mdd_pct", -100.0)))
    turn = float(m_is.get("ann_turnover", 999.0))
    mdd_pen = max(0.0, mdd - 22.0) * 0.8 + 0.4 * mdd
    turn_pen = max(0.0, turn - 28.0) * 0.5
    return cagr + 12.0 * sh + 4.0 * cal - mdd_pen - turn_pen


def reconstruct_axis_a_champion(
    store: FastMarketStore,
    facs: dict[str, np.ndarray],
    axis_a_json: dict[str, Any],
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, PortfolioSpec]:
    c = axis_a_json["is_champion"]
    ucfg = c["universe_cfg"]
    p_dict = build_eligibility_and_pools(
        store,
        min_listed_days=ucfg["min_listed_days"],
        min_price=ucfg["min_price"],
        min_amt_med20=ucfg["min_amt_med20"],
        boards=ucfg["boards"],
    )
    pm = p_dict[ucfg["pool"]]
    hm = p_dict["hold_safe"]
    if c.get("spike_harvest", False):
        spike = np.isfinite(facs["roc5"]) & (facs["roc5"] > 0.20) & np.isfinite(facs["turn_ratio_1_20"]) & (facs["turn_ratio_1_20"] > 2.8)
        hm = hm & (~spike)
    rsigs = build_rule_family_signals(store, facs, pm)
    sc_np, el_np = rsigs[c["rule"]]
    ps = PortfolioSpec(**c["pspec"])
    return c["name"], sc_np, el_np, hm, ps


def reconstruct_axis_b_champion(
    store: FastMarketStore,
    facs: dict[str, np.ndarray],
    v2_dir: Path,
    axis_b_json: dict[str, Any],
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, PortfolioSpec]:
    c = axis_b_json["is_champion"]
    hfam = c["hybrid_family"]
    is_10m = "_10M_" in hfam
    pool_key = "bot400" if hfam.startswith("B400_") else "bot800"
    p_dict = build_eligibility_and_pools(
        store,
        min_listed_days=1095,
        min_price=2.5 if is_10m else 2.0,
        min_amt_med20=1.0e7 if is_10m else 2.0e7,
        boards="all",
    )
    sigs = load_v2_ml_signals(store, v2_dir, p_dict["tradable"])

    pm = p_dict[pool_key]
    hm = p_dict["hold_safe"]
    if c.get("spike_harvest", False):
        spike = np.isfinite(facs["roc5"]) & (facs["roc5"] > 0.20) & np.isfinite(facs["turn_ratio_1_20"]) & (facs["turn_ratio_1_20"] > 2.8)
        hm = hm & (~spike)

    pm_ml = pm & np.isfinite(sigs["v2_fusion_open"])

    def _rk(arr: np.ndarray) -> np.ndarray:
        return np.nan_to_num(cs_rank_pct_np(arr, pm_ml), nan=0.5).astype(np.float32)

    rk_sz = _rk(facs["neg_mv"])
    rk_lt20 = _rk(-facs["turn20"])
    rk_lv20 = _rk(-facs["vol20"])
    rk_imo20 = _rk(facs["intra_minus_over_20d"])
    rk_vwap20 = _rk(facs["close_vs_vwap_20d"])
    rk_rev5 = _rk(-facs["roc5"])
    rk_pit = np.nan_to_num(build_pit_hygiene_rank(facs, pm_ml), nan=0.5).astype(np.float32)
    rk_gbdt = _rk(sigs["gbdt_clean_open"])
    rk_mono = _rk(sigs["mono_deep_cat"])
    rk_delot = _rk(sigs["delottery_fusion"])

    rule_clean = (
        pm_ml
        & (rk_lt20 >= 0.20)
        & (rk_lv20 >= 0.15)
        & (rk_imo20 >= 0.15)
        & (rk_pit >= 0.15)
        & (~np.isfinite(facs["roc5"]) | (facs["roc5"] <= 0.16))
    )

    if "_H1_" in hfam:
        el = pm_ml & (rk_gbdt > 0.25)
        sc = np.where(el, facs["neg_mv"], np.nan)
    elif "_H2_" in hfam:
        el = rule_clean
        sc = np.where(el, sigs["delottery_fusion"], np.nan)
    elif "_H3_" in hfam:
        el = rule_clean
        sc = np.where(el, 0.50 * rk_delot + 0.50 * rk_sz, np.nan)
    elif "_H4_" in hfam:
        el = rule_clean & (rk_delot >= 0.40)
        sc = np.where(el, facs["neg_mv"], np.nan)
    elif "_H5_" in hfam:
        el = rule_clean & (rk_delot >= 0.35)
        sc = np.where(el, 0.45 * rk_sz + 0.35 * rk_mono + 0.10 * rk_lt20 + 0.10 * rk_imo20, np.nan)
    elif "_H6_" in hfam:
        el = rule_clean & (rk_delot >= 0.35)
        sc = np.where(el, 0.60 * rk_delot + 0.25 * rk_sz + 0.08 * rk_imo20 + 0.07 * rk_vwap20, np.nan)
    elif "_H7_" in hfam:
        el = rule_clean & (rk_lt20 >= 0.35) & (rk_delot >= 0.35)
        sc = np.where(el, 0.40 * rk_sz + 0.30 * rk_delot + 0.15 * rk_lt20 + 0.15 * rk_rev5, np.nan)
    else:
        raise ValueError(f"Unknown hybrid family: {hfam}")

    ps = PortfolioSpec(**c["pspec"])
    return c["name"], sc, el, hm, ps


def export_standard_parquet(bt: dict[str, Any], path: Path, strategy_id: str) -> None:
    df = pd.DataFrame(
        {
            "date": bt["nav"].index,
            "strategy_id": strategy_id,
            "nav": bt["nav"].values,
            "nav_rmb": bt["nav_rmb"].values,
            "daily_ret": bt["nav"].pct_change().fillna(0.0).values,
            "turnover": bt["turnover"].values,
            "exposure": bt["exposure"].values,
            "sc_exposure": bt["sc_exposure"].values,
            "def_exposure": bt["def_exposure"].values,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, compression="zstd")


def main() -> None:
    t0 = time.time()
    data_dir_env = os.environ.get("MICRO_DATA_DIR")
    data_dir = Path(data_dir_env).expanduser() if data_dir_env else None
    v2_dir = data_dir if (data_dir and (data_dir / "pred_gbdt_oof.parquet").is_file()) else Path("~/.qlib/small_cap_v2_cache").expanduser()
    csi_path = (data_dir / "v3_live_signals.parquet") if (data_dir and (data_dir / "v3_live_signals.parquet").is_file()) else Path("~/.qlib/csi300_v2_cache/v3_live_signals.parquet").expanduser()
    out_dir = Path(os.environ.get("MICRO_OUT_DIR", "~/.qlib/cn_limit_lab_cache/micro_limit")).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    axis_a_json = json.loads((out_dir / "axis_a_results.json").read_text(encoding="utf-8"))
    axis_b_json = json.loads((out_dir / "axis_b_results.json").read_text(encoding="utf-8"))

    store = load_fast_market_store(data_dir)
    facs = build_pure_panel_factors(store)
    base_pools = build_eligibility_and_pools(store)
    regime_df = build_causal_micro_regime(store, pool_bot400=base_pools["bot400"])

    csi_raw = pd.read_parquet(csi_path, columns=["v3_v1_open_50_50"])
    def_csi_score = pivot_pred_col(csi_raw, "v3_v1_open_50_50", store.cal, store.codes)

    etf_w_gn_bond = build_causal_etf_sleeve_weights(store, "gold_nasdaq_trend_bond", rebal_freq=5)
    etf_w_multi2 = build_causal_etf_sleeve_weights(store, "multi_etf_top2_bond", rebal_freq=5)
    etf_w_gold = build_causal_etf_sleeve_weights(store, "pure_gold_518880", rebal_freq=5)

    # Causal hybrid defensive share: 50% CSI300 V3+V1 when SH000300 > MA60, else 0% (100% Gold/Nasdaq/Bond ETFs)
    csi_bull = (regime_df["csi300_vs_ma60"] > 0.0).astype(float) * 0.50

    a_name, a_sc, a_el, a_hm, a_ps = reconstruct_axis_a_champion(store, facs, axis_a_json)
    b_name, b_sc, b_el, b_hm, b_ps = reconstruct_axis_b_champion(store, facs, v2_dir, axis_b_json)
    a_ord = precompute_daily_orders(a_sc, a_el)
    b_ord = precompute_daily_orders(b_sc, b_el)

    print(f"[Axis-C] Reconstructed Axis-A ({a_name}) & Axis-B ({b_name}) in {time.time() - t0:.2f}s")

    # Candidate Overlays (all evaluated strictly on IS 2020-2022 first!)
    overlays: dict[str, pd.Series | None] = {
        "C0_Untimed_100": None,
        "C1_Legacy_SlowMA60_120": overlay_legacy_slow_ma60_120(regime_df, bear_exp=0.35),
        "C2_MedTrend_MA20_60": overlay_medium_trend_ma20_60(regime_df, bear_exp=0.0),
        "C3_PanicBrake_VBottom": overlay_twostage_panic_vbottom(
            regime_df, brake_exp=0.0, dd10_trig=-0.075, limdn_trig=0.045, breadth_trig=0.22, v_bounce_trig=0.045
        ),
        "C4_PanicVBot_RelStrBleed0": overlay_twostage_panic_vbottom(
            regime_df, brake_exp=0.0, dd10_trig=-0.075, limdn_trig=0.045, breadth_trig=0.22, v_bounce_trig=0.045,
            use_rel_strength_bleed=True, bleed_exp=0.0,
        ),
        "C5_PanicVBot_RelStrBleed25": overlay_twostage_panic_vbottom(
            regime_df, brake_exp=0.0, dd10_trig=-0.075, limdn_trig=0.045, breadth_trig=0.22, v_bounce_trig=0.045,
            use_rel_strength_bleed=True, bleed_exp=0.25,
        ),
        "C6_PanicVBot_CrowdTrim": overlay_twostage_panic_vbottom(
            regime_df, brake_exp=0.0, dd10_trig=-0.075, limdn_trig=0.045, breadth_trig=0.22, v_bounce_trig=0.045,
            use_rel_strength_bleed=True, bleed_exp=0.25, use_crowding_trim=True,
        ),
    }

    sleeves: list[tuple[str, str, np.ndarray | None, Any]] = [
        ("S0_CashMMF", "none_cash", None, 0.0),
        ("S1_CSI300_V3V1_Lot", "csi300_v3v1_lot", None, 1.0),
        ("S2_GoldNasdaqBond_ETF", "etf_lot", etf_w_gn_bond, 0.0),
        ("S3_MultiTop2Bond_ETF", "etf_lot", etf_w_multi2, 0.0),
        ("S4_PureGoldBond_ETF", "etf_lot", etf_w_gold, 0.0),
        ("S5_Hybrid_V3V1_GoldNas_Lot", "hybrid_v3v1_etf_lot", etf_w_gn_bond, csi_bull),
    ]

    all_results: dict[str, Any] = {"pure_rule": {}, "ml_hybrid": {}}

    for track_key, t_lbl, sc_np, el_np, hm_np, pspec, pre_ord in [
        ("pure_rule", f"PureRule({a_name})", a_sc, a_el, a_hm, a_ps, a_ord),
        ("ml_hybrid", f"MLHybrid({b_name})", b_sc, b_el, b_hm, b_ps, b_ord),
    ]:
        rows: list[dict[str, Any]] = []
        bt_cache: dict[str, tuple[dict[str, Any], str, str]] = {}

        for ov_name, exp_s in overlays.items():
            for sl_name, def_mode, etf_w, def_st_sh in sleeves:
                if ov_name == "C0_Untimed_100" and sl_name != "S0_CashMMF":
                    continue
                cfg = AccountSimConfig(
                    capital=250_000.0,
                    min_comm=5.0,
                    sc_slip_rt_bps=30.0,
                    def_stock_slip_rt_bps=10.0,
                    etf_slip_rt_bps=10.0,
                    def_mode=def_mode,  # type: ignore[arg-type]
                    def_stock_k_mode="dynamic_20k_slot",
                )
                bt = run_account_lot_sim(
                    store=store,
                    sc_score_np=sc_np,
                    sc_buy_elig_np=el_np,
                    sc_hold_elig_np=hm_np,
                    pspec=pspec,
                    cfg=cfg,
                    exposure_s=exp_s,
                    def_stock_score_np=def_csi_score,
                    etf_target_weights_np=etf_w,
                    def_stock_share_of_def=def_st_sh,
                    sc_pre_ord=pre_ord,
                )
                comb_name = f"{ov_name}__{sl_name}" if ov_name != "C0_Untimed_100" else "C0_Untimed_100"
                row = pack_row(comb_name, bt, {"overlay": ov_name, "sleeve": sl_name})
                row["is_score"] = round(is_asymmetry_objective(bt["is"]), 2)
                row["rebound_24fm"] = bt["full"]["rebound_2024_fm_pct"]
                row["may_jun_26"] = bt["full"]["may_jun_2026_pct"]
                row["annual_mdd"] = bt["full"]["annual_mdd_pct"]
                rows.append(row)
                bt_cache[comb_name] = (bt, ov_name, sl_name)

        print_table(f"Axis C Overlay x Defensive Sleeve Matrix — {t_lbl} (25w min5 30bps)", rows)

        # Strictly IS-selected Timed Champion (excluding C0 untimed to pick best risk-managed system, and compare vs C0!)
        timed_rows = [r for r in rows if r["name"] != "C0_Untimed_100"]
        champ_c_row = max(timed_rows, key=lambda r: r["is_score"])
        champ_c_name = champ_c_row["name"]
        _, best_ov_name, best_sl_name = bt_cache[champ_c_name]
        best_exp_s = overlays[best_ov_name]
        best_sl_tuple = [s for s in sleeves if s[0] == best_sl_name][0]
        _, best_def_mode, best_etf_w, best_def_sh = best_sl_tuple

        print(
            f"\n[{track_key.upper()} TIMED IS CHAMPION]: {champ_c_name}\n"
            f"  IS:  CAGR={champ_c_row['is_cagr']:+.2f}% | Sh={champ_c_row['is_sh']:.2f} | MDD={champ_c_row['is_mdd']:.2f}%\n"
            f"  OOS: CAGR={champ_c_row['oos_cagr']:+.2f}% | Sh={champ_c_row['oos_sh']:.2f} | MDD={champ_c_row['oos_mdd']:.2f}% | Cal={champ_c_row['oos_cal']:.2f}\n"
            f"  7y:  CAGR={champ_c_row['full_cagr']:+.2f}% | Q24_JF={champ_c_row['q24_jf']:+.2f}% | Reb24_FM={champ_c_row['rebound_24fm']:+.2f}%"
        )

        # Full 25w/50w x 免5/最低5元 x 1x(30/10bps)/2x(60/20bps) Stress Matrix + Standardized Parquet Export
        stress_rows: list[dict[str, Any]] = []
        for cap in (250_000.0, 500_000.0):
            for mc in (0.0, 5.0):
                for slip_mult in (1, 2):
                    lbl = f"{int(cap//10000)}w_{'mian5' if mc==0 else 'min5'}_{slip_mult}xslip"
                    cfg_s = AccountSimConfig(
                        capital=cap,
                        min_comm=mc,
                        sc_slip_rt_bps=30.0 * slip_mult,
                        def_stock_slip_rt_bps=10.0 * slip_mult,
                        etf_slip_rt_bps=10.0 * slip_mult,
                        def_mode=best_def_mode,  # type: ignore[arg-type]
                        def_stock_k_mode="dynamic_20k_slot",
                    )
                    bt_s = run_account_lot_sim(
                        store=store,
                        sc_score_np=sc_np,
                        sc_buy_elig_np=el_np,
                        sc_hold_elig_np=hm_np,
                        pspec=pspec,
                        cfg=cfg_s,
                        exposure_s=best_exp_s,
                        def_stock_score_np=def_csi_score,
                        etf_target_weights_np=best_etf_w,
                        def_stock_share_of_def=best_def_sh,
                        sc_pre_ord=pre_ord,
                    )
                    sr = pack_row(lbl, bt_s, {"capital": cap, "min_comm": mc, "slip_mult": slip_mult})
                    sr["annual_mdd"] = bt_s["full"]["annual_mdd_pct"]
                    stress_rows.append(sr)

                    # Export standardized daily NAV/return parquets for 25w & 50w (1x slip, min5 & mian5)
                    if slip_mult == 1:
                        pq_name = f"nav_{track_key}_timed_{lbl}.parquet"
                        export_standard_parquet(bt_s, out_dir / pq_name, f"micro_limit_{track_key}_timed_{lbl}")

        # Also export untimed 25w_min5_1xslip parquet so @t0-multi has both untimed & crash-braked streams!
        bt_untimed = bt_cache["C0_Untimed_100"][0]
        export_standard_parquet(
            bt_untimed,
            out_dir / f"nav_{track_key}_untimed_25w_min5_1xslip.parquet",
            f"micro_limit_{track_key}_untimed_25w_min5_1xslip",
        )

        print_table(f"Stress Matrix ({t_lbl} + {champ_c_name})", stress_rows, sort_by_is=False)

        # 3x3 Parameter Plateau on Crash-Brake Trigger (`dd10_trig`) x V-Bottom Bounce (`v_bounce_trig`)
        plateau_rows: list[dict[str, Any]] = []
        use_rs = "RelStrBleed" in best_ov_name or "CrowdTrim" in best_ov_name
        bleed_e = 0.0 if "Bleed0" in best_ov_name else 0.25
        use_ct = "CrowdTrim" in best_ov_name
        for dd_v in (-0.060, -0.075, -0.090):
            for vb_v in (0.035, 0.045, 0.055):
                exp_p = overlay_twostage_panic_vbottom(
                    regime_df,
                    brake_exp=0.0,
                    dd10_trig=dd_v,
                    limdn_trig=0.045,
                    breadth_trig=0.22,
                    v_bounce_trig=vb_v,
                    use_rel_strength_bleed=use_rs,
                    bleed_exp=bleed_e,
                    use_crowding_trim=use_ct,
                )
                cfg_p = AccountSimConfig(
                    capital=250_000.0,
                    min_comm=5.0,
                    sc_slip_rt_bps=30.0,
                    def_stock_slip_rt_bps=10.0,
                    etf_slip_rt_bps=10.0,
                    def_mode=best_def_mode,  # type: ignore[arg-type]
                    def_stock_k_mode="dynamic_20k_slot",
                )
                bt_p = run_account_lot_sim(
                    store=store,
                    sc_score_np=sc_np,
                    sc_buy_elig_np=el_np,
                    sc_hold_elig_np=hm_np,
                    pspec=pspec,
                    cfg=cfg_p,
                    exposure_s=exp_p,
                    def_stock_score_np=def_csi_score,
                    etf_target_weights_np=best_etf_w,
                    def_stock_share_of_def=best_def_sh,
                    sc_pre_ord=pre_ord,
                )
                nm_p = f"Brake_dd{int(abs(dd_v)*1000)}bp__VBot_{int(vb_v*1000)}bp"
                pr = pack_row(nm_p, bt_p, {"dd10_trig": dd_v, "v_bounce_trig": vb_v})
                pr["is_score"] = round(is_asymmetry_objective(bt_p["is"]), 2)
                plateau_rows.append(pr)

        print_table(f"3x3 Brake x V-Bottom Plateau ({t_lbl})", plateau_rows, sort_by_is=False)

        all_results[track_key] = {
            "base_alpha_champion": t_lbl,
            "is_timed_champion": champ_c_row,
            "untimed_baseline": [r for r in rows if r["name"] == "C0_Untimed_100"][0],
            "overlay_sleeve_matrix": rows,
            "stress_matrix": stress_rows,
            "brake_vbottom_plateau_3x3": plateau_rows,
        }

    all_results["elapsed_sec"] = round(time.time() - t0, 2)
    out_json = out_dir / "axis_c_results.json"
    out_json.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Axis-C] Saved full summary & standardized parquets to {out_dir} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
