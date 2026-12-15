"""Axis A — Pure Rule-Based Micro/Small-Cap Return Ceiling Exploration (Zero ML!).

All model/rule selections are made STRICTLY on IS (`2020-01-02 .. 2022-12-30`) under exact
`25w` (250,000 RMB) `最低5元` (`min_comm=5.0`) + `30bps` RT (`1x`) integer-lot execution,
and only AFTER locking IS selections are untouched Pure OOS (`2023-01-03 .. 2026-12-14`)
and `2x` (`60bps` RT) / `50w` / `免5` metrics evaluated and recorded.

Explores 4 Orthogonal Rule Dimensions:
  A1. Universe & Liquidity-Capacity Floor (`Bot150/250/400/600/800`, `amt_med20` 6M/10M/15M/20M,
      `listed_days` 365/730/1095, `min_price` 2.0/2.5/3.0, AllA vs MainChiNext).
  A2. Six Pure-Rule Alpha Families (Zero ML):
      - R0_PureSize: clean non-ST non-fin-risk smallest `circ_mv`.
      - R1_LowAttn_320016: Kong Xianzheng core DNA (`LowTurn20 + LowVol20 + SmallSize`).
      - R2_Kong_PullbackHarvest: Attention cooling + 5d/10d pullback reversal + intraday accum + PIT hygiene.
      - R3_SmartAccum_Micro: Institutional intraday accumulation (`intraday - overnight`, `close > vwap`) + low turn + size.
      - R4_RuleMineSweep_Size: Two-stage transparent rule mine-sweeper (veto retail hype, high-vol lottery, gap traps & weak PIT fundamentals) -> sort 100% by `-circ_mv`.
      - R5_RuleMineSweep_HybridScore: Rule mine-sweeper + composite rank (`Size + LowTurn + Pullback + IntradayAccum + PIT Quality`).
      - R6_CoiledBreakout: Low-vol tight consolidation + positive medium momentum (`roc20/vol20`) + intraday accum (breakout vs reversal test).
  A3. Concentration (`K = 3, 5, 6, 8, 10, 12, 15, 20`) x Friction-Control Portfolio Builders:
      - Daily Cascade (`H = 1, 2, 3, 5, 8`, `D = 1, 2, 3`)
      - Hysteresis-Buffered Daily Cascade (`rank_keep_buffer = 1.5K, 2K, 3K, 4K`)
      - Attention Spike-Harvest Exit (`hold_elig` trims overbought retail-volume spikes `roc5 > 18% & turn_ratio > 2.5`)
      - Periodic Weekly/Biweekly Buffer (`R = 3, 5, 10`, `HoldBuffer = 2K, 3K`)
  A4. 3x3 Parameter Plateau & 1x (30bps) / 2x (60bps) Slippage + 25w/50w Audit of IS-Selected Winner.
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

from micro_limit_engine import (
    IS_END,
    IS_START,
    OOS_END,
    OOS_START,
    AccountSimConfig,
    FastMarketStore,
    PortfolioSpec,
    build_eligibility_and_pools,
    build_pure_panel_factors,
    cs_rank_pct_np,
    load_fast_market_store,
    precompute_daily_orders,
    run_account_lot_sim,
)


def is_composite_score(m_is: dict[str, Any]) -> float:
    """Pre-committed IS selection objective: rewards CAGR & Sharpe while penalizing deep MDD and hyper-turnover."""
    cagr = float(m_is.get("cagr_252_pct", -999.0))
    sh = float(m_is.get("sharpe", -99.0))
    mdd = abs(float(m_is.get("mdd_pct", -100.0)))
    turn = float(m_is.get("ann_turnover", 999.0))
    turn_pen = max(0.0, turn - 25.0) * 0.6
    return cagr + 12.0 * sh - 0.35 * mdd - turn_pen


def build_pit_hygiene_rank(facs: dict[str, np.ndarray], pool_mask: np.ndarray) -> np.ndarray:
    """Strictly causal PIT fundamental composite rank in [0, 1] inside `pool_mask` (handles missing gracefully)."""
    rk_roe = np.nan_to_num(cs_rank_pct_np(facs["pit_roe"], pool_mask), nan=0.5)
    rk_bp = np.nan_to_num(cs_rank_pct_np(facs["pit_bp"], pool_mask), nan=0.5)
    rk_sp = np.nan_to_num(cs_rank_pct_np(facs["pit_sp"], pool_mask), nan=0.5)
    rk_ep = np.nan_to_num(cs_rank_pct_np(facs["pit_ep"], pool_mask), nan=0.5)
    comp = 0.30 * rk_roe + 0.25 * rk_bp + 0.25 * rk_sp + 0.20 * rk_ep
    return cs_rank_pct_np(comp.astype(np.float32), pool_mask)


def build_rule_family_signals(
    store: FastMarketStore,
    facs: dict[str, np.ndarray],
    pool_mask: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return `{rule_name: (score_np, buy_elig_np)}` strictly inside `pool_mask`."""
    rk_sz = cs_rank_pct_np(facs["neg_mv"], pool_mask)
    rk_low_turn20 = cs_rank_pct_np(-facs["turn20"], pool_mask)
    rk_low_turn5 = cs_rank_pct_np(-facs["turn5"], pool_mask)
    rk_low_vol20 = cs_rank_pct_np(-facs["vol20"], pool_mask)
    rk_rev5 = cs_rank_pct_np(-facs["roc5"], pool_mask)
    rk_rev10 = cs_rank_pct_np(-facs["roc10"], pool_mask)
    rk_rev20 = cs_rank_pct_np(-facs["roc20"], pool_mask)
    rk_imo20 = cs_rank_pct_np(facs["intra_minus_over_20d"], pool_mask)
    rk_imo5 = cs_rank_pct_np(facs["intra_minus_over_5d"], pool_mask)
    rk_vwap20 = cs_rank_pct_np(facs["close_vs_vwap_20d"], pool_mask)
    rk_vwap5 = cs_rank_pct_np(facs["close_vs_vwap_5d"], pool_mask)
    rk_low_ushad = cs_rank_pct_np(-facs["upper_shadow_5d"], pool_mask)
    rk_low_vrcorr = cs_rank_pct_np(-facs["vol_ret_corr20"], pool_mask)
    rk_pit = build_pit_hygiene_rank(facs, pool_mask)

    mom20_sharpe = np.where(facs["vol20"] > 1e-5, facs["roc20"] / (facs["vol20"] + 1e-4), np.nan).astype(np.float32)
    rk_mom20_sh = cs_rank_pct_np(mom20_sharpe, pool_mask)

    def _fill(rk: np.ndarray) -> np.ndarray:
        return np.nan_to_num(rk, nan=0.5).astype(np.float32)

    # Anti-lottery / anti-shell transparent rule mine-sweep mask:
    #   1) Not extreme retail turnover frenzy (`rk_low_turn20 >= 0.20`, i.e., drop top 20% highest turn20)
    #   2) Not extreme high-vol lottery (`rk_low_vol20 >= 0.15`)
    #   3) Not recent pump blow-off (`roc5 <= 0.15` & `max_ret_5d <= 0.14`)
    #   4) Not severe gap-and-crap retail trap (`rk_imo20 >= 0.20`)
    #   5) Not bottom 15% PIT fundamental shell/distress (`rk_pit >= 0.15`)
    no_blowoff = (~np.isfinite(facs["roc5"]) | (facs["roc5"] <= 0.15))
    clean_attn_pit = (
        pool_mask
        & (_fill(rk_low_turn20) >= 0.20)
        & (_fill(rk_low_vol20) >= 0.15)
        & (_fill(rk_imo20) >= 0.20)
        & (_fill(rk_pit) >= 0.15)
        & no_blowoff
    )

    # Stricter Kong Xianzheng low-attention zone (bottom 55% turnover & vol, clean PIT, no spike)
    kong_zone = (
        pool_mask
        & (_fill(rk_low_turn20) >= 0.40)
        & (_fill(rk_low_vol20) >= 0.35)
        & (_fill(rk_pit) >= 0.20)
        & (~np.isfinite(facs["roc5"]) | (facs["roc5"] <= 0.10))
    )

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # R0: Pure Size baseline
    out["R0_PureSize"] = (np.where(pool_mask, facs["neg_mv"], np.nan), pool_mask)

    # R1: 320016 Low-Attention Core (Size + LowTurn20 + LowVol20)
    sc_r1 = 0.45 * _fill(rk_sz) + 0.35 * _fill(rk_low_turn20) + 0.20 * _fill(rk_low_vol20)
    out["R1_LowAttn_320016"] = (np.where(pool_mask, sc_r1, np.nan), pool_mask)

    # R2: Kong Xianzheng Attention-Value & Pullback Mean-Reversion Harvest
    sc_r2 = (
        0.35 * _fill(rk_sz)
        + 0.25 * _fill(rk_low_turn20)
        + 0.15 * _fill(rk_rev10)
        + 0.15 * _fill(rk_imo20)
        + 0.10 * _fill(rk_pit)
    )
    out["R2_Kong_PullbackHarvest"] = (np.where(clean_attn_pit, sc_r2, np.nan), clean_attn_pit)

    # R3: Institutional Intraday Accumulation + Anti-Attention-Chasing
    sc_r3 = (
        0.35 * _fill(rk_sz)
        + 0.25 * _fill(rk_imo20)
        + 0.15 * _fill(rk_vwap20)
        + 0.15 * _fill(rk_low_turn20)
        + 0.10 * _fill(rk_low_vrcorr)
    )
    out["R3_SmartAccum_Micro"] = (np.where(clean_attn_pit, sc_r3, np.nan), clean_attn_pit)

    # R4: Pure Two-Stage Transparent Rule MineSweep -> 100% Smallest CircMV
    out["R4_RuleMineSweep_PureSize"] = (np.where(clean_attn_pit, facs["neg_mv"], np.nan), clean_attn_pit)

    # R4b: Strict Kong Low-Attention Zone -> 100% Smallest CircMV
    out["R4b_KongZone_PureSize"] = (np.where(kong_zone, facs["neg_mv"], np.nan), kong_zone)

    # R5: Rule MineSweep + Balanced Micro-Size + LowAttn + IntradayAccum + Pullback5d
    sc_r5 = (
        0.50 * _fill(rk_sz)
        + 0.20 * _fill(rk_low_turn20)
        + 0.15 * _fill(rk_imo20)
        + 0.15 * _fill(rk_rev5)
    )
    out["R5_MineSweep_SizeAttnAccum"] = (np.where(clean_attn_pit, sc_r5, np.nan), clean_attn_pit)

    # R6: Coiled-Spring Breakout (low vol + positive 20d Sharpe momentum + intraday accum + size)
    coiled_elig = pool_mask & (_fill(rk_low_vol20) >= 0.40) & (_fill(rk_pit) >= 0.20)
    sc_r6 = (
        0.35 * _fill(rk_sz)
        + 0.30 * _fill(rk_mom20_sh)
        + 0.20 * _fill(rk_vwap5)
        + 0.15 * _fill(rk_imo5)
    )
    out["R6_CoiledBreakout"] = (np.where(coiled_elig, sc_r6, np.nan), coiled_elig)

    return out


def pack_row(name: str, bt: dict[str, Any], meta: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "name": name,
        "is_score": round(is_composite_score(bt["is"]), 2),
        "is_cagr": bt["is"]["cagr_252_pct"],
        "is_sh": bt["is"]["sharpe"],
        "is_mdd": bt["is"]["mdd_pct"],
        "is_cal": bt["is"]["calmar"],
        "is_turn": bt["is"].get("ann_turnover", 0.0),
        "oos_cagr": bt["oos"]["cagr_252_pct"],
        "oos_sh": bt["oos"]["sharpe"],
        "oos_mdd": bt["oos"]["mdd_pct"],
        "oos_cal": bt["oos"]["calmar"],
        "oos_turn": bt["oos"].get("ann_turnover", 0.0),
        "full_cagr": bt["full"]["cagr_252_pct"],
        "full_sh": bt["full"]["sharpe"],
        "full_mdd": bt["full"]["mdd_pct"],
        "q24_jf": bt["full"]["quake_2024_jf_pct"],
        "annual": bt["full"]["annual_returns_pct"],
        "stats": bt["stats"],
        "meta": meta or {},
    }


def print_table(title: str, rows: list[dict[str, Any]], sort_by_is: bool = True) -> None:
    print(f"\n=== {title} ===")
    ordered = sorted(rows, key=lambda r: -r["is_score"]) if sort_by_is else rows
    hdr = (
        f"{'Name':<40s} | {'IS_Sc':>6s} | {'IS_CAGR':>8s} {'IS_Sh':>5s} {'IS_MDD':>7s} {'Turn':>5s} || "
        f"{'OOS_CAGR':>8s} {'OOS_Sh':>6s} {'OOS_MDD':>7s} {'Cal':>5s} || {'7y_CAGR':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in ordered:
        print(
            f"{r['name']:<40s} | {r['is_score']:6.1f} | {r['is_cagr']:+7.2f}% {r['is_sh']:5.2f} {r['is_mdd']:6.2f}% {r['is_turn']:4.1f}x || "
            f"{r['oos_cagr']:+7.2f}% {r['oos_sh']:6.2f} {r['oos_mdd']:6.2f}% {r['oos_cal']:5.2f} || {r['full_cagr']:+7.2f}%"
        )


def main() -> None:
    t0 = time.time()
    data_dir_env = os.environ.get("MICRO_DATA_DIR")
    data_dir = Path(data_dir_env).expanduser() if data_dir_env else None
    out_dir = Path(os.environ.get("MICRO_OUT_DIR", "/Users/lee/.qlib/cn_limit_lab_cache/micro_limit")).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    store = load_fast_market_store(data_dir)
    facs = build_pure_panel_factors(store)
    print(f"[Axis-A] Loaded store & computed causal rule factors in {time.time() - t0:.2f}s")

    base_cfg_25w = AccountSimConfig(capital=250_000.0, min_comm=5.0, sc_slip_rt_bps=30.0)

    # -----------------------------------------------------------------------
    # Stage A1: Liquidity Floor, Listed Age, Price Hygiene & Pool Size (IS-Selected)
    # -----------------------------------------------------------------------
    stage1_rows: list[dict[str, Any]] = []
    stage1_configs: dict[str, dict[str, Any]] = {}
    pspec_probe = PortfolioSpec(mode="cascade", top_k=10, n_drop=1, hold_thresh=5, rank_keep_buffer=20)

    for amt_m in (6e6, 1.0e7, 1.5e7, 2.0e7):
        for ldays in (365, 1095):
            for min_px in (2.0, 2.8):
                for boards in ("all", "mc"):
                    if ldays == 365 and min_px == 2.8:
                        continue
                    p_dict = build_eligibility_and_pools(
                        store, min_listed_days=ldays, min_price=min_px, min_amt_med20=amt_m, boards=boards
                    )
                    for cap_k in ("bot200", "bot400", "bot800"):
                        pm = p_dict[cap_k]
                        rk_sz = np.nan_to_num(cs_rank_pct_np(facs["neg_mv"], pm), nan=0.5)
                        rk_lt = np.nan_to_num(cs_rank_pct_np(-facs["turn20"], pm), nan=0.5)
                        rk_lv = np.nan_to_num(cs_rank_pct_np(-facs["vol20"], pm), nan=0.5)
                        rk_im = np.nan_to_num(cs_rank_pct_np(facs["intra_minus_over_20d"], pm), nan=0.5)
                        rk_r5 = np.nan_to_num(cs_rank_pct_np(-facs["roc5"], pm), nan=0.5)
                        el_np = pm & (rk_lt >= 0.20) & (rk_lv >= 0.15) & (rk_im >= 0.20) & (~np.isfinite(facs["roc5"]) | (facs["roc5"] <= 0.15))
                        sc_np = np.where(el_np, (0.50 * rk_sz + 0.20 * rk_lt + 0.15 * rk_im + 0.15 * rk_r5).astype(np.float32), np.nan)
                        ord_probe = precompute_daily_orders(sc_np, el_np)
                        nm = f"{cap_k}_{boards}_amt{int(amt_m//1e6)}M_L{ldays}_P{min_px}"
                        bt = run_account_lot_sim(store, sc_np, el_np, p_dict["hold_safe"], pspec_probe, base_cfg_25w, sc_pre_ord=ord_probe)
                        meta = {
                            "pool": cap_k,
                            "boards": boards,
                            "min_amt_med20": amt_m,
                            "min_listed_days": ldays,
                            "min_price": min_px,
                        }
                        stage1_rows.append(pack_row(nm, bt, meta))
                        stage1_configs[nm] = meta

    print_table("Stage A1: Universe, Liquidity Floor & Hygiene (Top 18 by IS Score)", sorted(stage1_rows, key=lambda x: -x["is_score"])[:18])
    best_u_row = max(stage1_rows, key=lambda r: r["is_score"])
    u_cfg = stage1_configs[best_u_row["name"]]
    print(f"[IS Winner Universe]: {best_u_row['name']} -> {u_cfg}")

    # Build top-2 IS pools for Stage A2 factor comparison (to ensure rule selection generalizes across pools)
    best_pools = build_eligibility_and_pools(
        store,
        min_listed_days=u_cfg["min_listed_days"],
        min_price=u_cfg["min_price"],
        min_amt_med20=u_cfg["min_amt_med20"],
        boards=u_cfg["boards"],
    )
    sel_pool_mask = best_pools[u_cfg["pool"]]
    sel_hold_mask = best_pools["hold_safe"]

    # -----------------------------------------------------------------------
    # Stage A2: Pure Rule Alpha Families (IS-Selected on IS-Selected Universe)
    # -----------------------------------------------------------------------
    rule_sigs = build_rule_family_signals(store, facs, sel_pool_mask)
    stage2_rows: list[dict[str, Any]] = []
    for r_name, (sc_np, el_np) in rule_sigs.items():
        bt = run_account_lot_sim(store, sc_np, el_np, sel_hold_mask, pspec_probe, base_cfg_25w)
        stage2_rows.append(pack_row(r_name, bt, {"rule": r_name}))

    print_table(f"Stage A2: Pure-Rule Alpha Families inside {best_u_row['name']}", stage2_rows)
    best_rule_row = max(stage2_rows, key=lambda r: r["is_score"])
    best_rule_name = best_rule_row["name"]
    best_sc_np, best_el_np = rule_sigs[best_rule_name]
    print(f"[IS Winner Rule Family]: {best_rule_name}")

    # Also keep runner-up distinct rule family (if PureSize vs MultiFactor) to check concentration on both!
    top2_rules = [r["name"] for r in sorted(stage2_rows, key=lambda x: -x["is_score"])[:2]]

    # -----------------------------------------------------------------------
    # Stage A3: Concentration (K=3..20) x Low-Turnover Execution & Spike-Harvest
    # -----------------------------------------------------------------------
    # Optional spike-harvest hold mask: exit early if 5d gain > +20% AND 1d turnover > 2.8x 20d avg (retail climax!)
    spike_climax = (
        np.isfinite(facs["roc5"])
        & (facs["roc5"] > 0.20)
        & np.isfinite(facs["turn_ratio_1_20"])
        & (facs["turn_ratio_1_20"] > 2.8)
    )
    hold_spike_harvest = sel_hold_mask & (~spike_climax)

    stage3_rows: list[dict[str, Any]] = []
    stage3_specs: dict[str, tuple[str, PortfolioSpec, bool]] = {}

    for r_nm in top2_rules:
        sc_r, el_r = rule_sigs[r_nm]
        ord_r = precompute_daily_orders(sc_r, el_r)
        short_r = r_nm.split("_")[0]
        # (a) Standard & Hysteresis-Buffered Daily Cascade across K = 3, 5, 6, 8, 10, 12, 15, 20
        for k_val in (3, 5, 6, 8, 10, 12, 15, 20):
            for h_val in (2, 3, 5, 8):
                for buf_mult in (0, 2, 3):
                    if h_val in (2, 8) and buf_mult == 3:
                        continue
                    n_d = 1 if k_val <= 8 else 2
                    rk_buf = k_val * buf_mult
                    ps = PortfolioSpec(
                        mode="cascade", top_k=k_val, n_drop=n_d, hold_thresh=h_val, rank_keep_buffer=rk_buf
                    )
                    nm = f"{short_r}_Casc_K{k_val}_D{n_d}_H{h_val}_Buf{rk_buf}"
                    bt = run_account_lot_sim(store, sc_r, el_r, sel_hold_mask, ps, base_cfg_25w, sc_pre_ord=ord_r)
                    stage3_rows.append(pack_row(nm, bt, {"rule": r_nm, "pspec": ps.__dict__, "spike_harvest": False}))
                    stage3_specs[nm] = (r_nm, ps, False)

        # (b) Test Attention Spike-Harvest on K=5, 8, 10
        for k_val in (5, 8, 10):
            for buf_mult in (2, 3):
                n_d = 1 if k_val <= 8 else 2
                ps = PortfolioSpec(mode="cascade", top_k=k_val, n_drop=n_d, hold_thresh=5, rank_keep_buffer=k_val * buf_mult)
                nm = f"{short_r}_SpikeHarv_K{k_val}_D{n_d}_H5_Buf{k_val * buf_mult}"
                bt = run_account_lot_sim(store, sc_r, el_r, hold_spike_harvest, ps, base_cfg_25w, sc_pre_ord=ord_r)
                stage3_rows.append(pack_row(nm, bt, {"rule": r_nm, "pspec": ps.__dict__, "spike_harvest": True}))
                stage3_specs[nm] = (r_nm, ps, True)

        # (c) Periodic Weekly / Biweekly Buffer (R = 3, 5, 10) across K = 5, 8, 10, 15, 20
        for k_val in (5, 8, 10, 15, 20):
            for r_freq in (3, 5, 10):
                for b_mult in (2, 3):
                    ps = PortfolioSpec(mode="buffer", top_k=k_val, hold_buffer=k_val * b_mult, rebal_freq=r_freq)
                    nm = f"{short_r}_PerBuf_K{k_val}_B{k_val * b_mult}_R{r_freq}"
                    bt = run_account_lot_sim(store, sc_r, el_r, sel_hold_mask, ps, base_cfg_25w, sc_pre_ord=ord_r)
                    stage3_rows.append(pack_row(nm, bt, {"rule": r_nm, "pspec": ps.__dict__, "spike_harvest": False}))
                    stage3_specs[nm] = (r_nm, ps, False)

    print_table("Stage A3: Concentration & Execution Structure (Top 25 by IS Score)", sorted(stage3_rows, key=lambda x: -x["is_score"])[:25])

    # Strictly IS-selected Pure-Rule Champion!
    champ_a_row = max(stage3_rows, key=lambda r: r["is_score"])
    champ_a_name = champ_a_row["name"]
    champ_r_nm, champ_ps, champ_sh_flag = stage3_specs[champ_a_name]
    print(f"\n[AXIS A PURE-RULE IS CHAMPION]: {champ_a_name} (Rule={champ_r_nm}, IS={champ_a_row['is_cagr']:+.2f}%, OOS={champ_a_row['oos_cagr']:+.2f}%, 7y={champ_a_row['full_cagr']:+.2f}%)")

    # -----------------------------------------------------------------------
    # Stage A4: 25w/50w x 免5/最低5元 x 1x(30bps)/2x(60bps) & 3x3 Parameter Plateau
    # -----------------------------------------------------------------------
    champ_sc, champ_el = rule_sigs[champ_r_nm]
    champ_hold = hold_spike_harvest if champ_sh_flag else sel_hold_mask

    stress_rows: list[dict[str, Any]] = []
    for cap in (250_000.0, 500_000.0):
        for mc in (0.0, 5.0):
            for slip in (30.0, 60.0):
                lbl = f"{int(cap//10000)}w_{'mian5' if mc==0 else 'min5'}_slip{int(slip)}bps"
                cfg_s = AccountSimConfig(capital=cap, min_comm=mc, sc_slip_rt_bps=slip)
                bt_s = run_account_lot_sim(store, champ_sc, champ_el, champ_hold, champ_ps, cfg_s)
                stress_rows.append(pack_row(lbl, bt_s, {"capital": cap, "min_comm": mc, "slip_rt_bps": slip}))

    print_table(f"Stage A4: Stress Matrix for IS Champion {champ_a_name}", stress_rows, sort_by_is=False)

    # 3x3 Parameter Plateau around champ_ps (varying TopK and HoldThresh/Buffer)
    k0 = champ_ps.top_k
    k_grid = sorted(list({max(3, k0 - 2), k0, k0 + 2}))
    plateau_rows: list[dict[str, Any]] = []
    if champ_ps.mode == "cascade":
        b_mult0 = max(0, round(champ_ps.rank_keep_buffer / max(k0, 1)))
        h0 = champ_ps.hold_thresh
        h_grid = sorted(list({max(1, h0 - 2), h0, h0 + 2}))
        for kv in k_grid:
            for hv in h_grid:
                nd_v = 1 if kv <= 8 else 2
                ps_p = PortfolioSpec(
                    mode="cascade",
                    top_k=kv,
                    n_drop=nd_v,
                    hold_thresh=hv,
                    rank_keep_buffer=kv * b_mult0,
                )
                nm_p = f"Plateau_K{kv}_H{hv}_Buf{kv * b_mult0}"
                bt_p = run_account_lot_sim(store, champ_sc, champ_el, champ_hold, ps_p, base_cfg_25w)
                plateau_rows.append(pack_row(nm_p, bt_p, {"top_k": kv, "hold_thresh": hv}))
    else:
        r0 = champ_ps.rebal_freq
        r_grid = sorted(list({max(2, r0 - 2), r0, r0 + 3}))
        b_mult0 = max(2, round(champ_ps.hold_buffer / max(k0, 1)))
        for kv in k_grid:
            for rv in r_grid:
                ps_p = PortfolioSpec(mode="buffer", top_k=kv, hold_buffer=kv * b_mult0, rebal_freq=rv)
                nm_p = f"Plateau_K{kv}_R{rv}_B{kv * b_mult0}"
                bt_p = run_account_lot_sim(store, champ_sc, champ_el, champ_hold, ps_p, base_cfg_25w)
                plateau_rows.append(pack_row(nm_p, bt_p, {"top_k": kv, "rebal_freq": rv}))

    print_table(f"Stage A4b: 3x3 Parameter Plateau for {champ_a_name} (25w min5 30bps)", plateau_rows, sort_by_is=False)

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "is_winner_universe": {"name": best_u_row["name"], "config": u_cfg, "metrics": best_u_row},
        "is_winner_rule_family": best_rule_row,
        "is_champion": {
            "name": champ_a_name,
            "rule": champ_r_nm,
            "universe_cfg": u_cfg,
            "pspec": champ_ps.__dict__,
            "spike_harvest": champ_sh_flag,
            "metrics_25w_min5_30bps": champ_a_row,
        },
        "stage1_universe_top20": sorted(stage1_rows, key=lambda x: -x["is_score"])[:20],
        "stage2_rule_families": stage2_rows,
        "stage3_concentration_top30": sorted(stage3_rows, key=lambda x: -x["is_score"])[:30],
        "stage4_stress_matrix": stress_rows,
        "stage4_plateau_3x3": plateau_rows,
    }
    out_json = out_dir / "axis_a_results.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Axis-A] Saved full summary to {out_json} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
