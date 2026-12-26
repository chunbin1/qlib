"""Stage 2 `cn_data_hub` v2 Convergence & Parity Audit for `cn_limit_lab/micro_limit`.

Per `@hub-verifier` (#42):
  1. Loads ALL inputs (`equities`, `benchmarks`, `etfs`, `market_regime`, `fg_pit_fundamental`)
     exclusively from `~/.qlib/hub_v2` via `load_fast_market_store_from_hub` (clipped to
     legacy end date `2026-12-14`) and audits column-by-column parity against legacy `FastMarketStore`.
  2. Reruns Track R1 (`pure_rule_k6_etfsleeve`) and Track M1 (`focal_twostage_ms_etfsleeve`) across
     `{25w min5, 50w mian5}` x `{1x slip (30/10bps), 2x slip (60/20bps)}` (`8` runs), reporting
     `max_abs_nav_rmb_diff`, IS/OOS/7y CAGR (`hub` vs `legacy`), trade-count / trade-day diffs,
     and exact controlled column-swap attribution (`etfs.adj_open/adj_close` vs `fg_pit_fundamental`).
  3. Runs the `2024-06-28` truncation invariance check (`1,087` days) directly through
     `load_fast_market_store_from_hub(truncate_end_date="2024-06-28")` on both M1 and R1.
"""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import time
from typing import Any
import warnings

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd

import sys
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from cn_limit_lab.micro_limit.hub_v2_loader import load_fast_market_store_from_hub
from cn_limit_lab.micro_limit.micro_limit_engine import (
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
from cn_limit_lab.micro_limit.run_axis_a_rules import build_rule_family_signals
from cn_limit_lab.micro_limit.run_axis_b_hybrid import pivot_pred_col
from cn_limit_lab.micro_limit.run_axis_c_asymmetry import build_causal_etf_sleeve_weights, overlay_twostage_panic_vbottom


def _compare_numeric_arrays(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    fin_a = np.isfinite(a)
    fin_b = np.isfinite(b)
    nan_mismatch = int(np.sum(fin_a != fin_b))
    both = fin_a & fin_b
    max_diff = float(np.max(np.abs(a[both].astype(np.float64) - b[both].astype(np.float64)))) if np.any(both) else 0.0
    return {"checked_cells": int(np.sum(both)), "nan_mismatch_cells": nan_mismatch, "max_abs_diff": max_diff}


def _compare_bool_arrays(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    mism = int(np.sum(a.astype(bool) != b.astype(bool)))
    return {"total_cells": int(a.size), "mismatch_cells": mism}


def run_track_on_store(
    track_id: str,
    store: FastMarketStore,
    fdf: pd.DataFrame,
    *,
    capital: float,
    min_comm: float,
    slip_mult: int,
    end_date: str = "2026-12-14",
) -> dict[str, Any]:
    """Execute M1 (`focal_twostage_ms_etfsleeve`) or R1 (`pure_rule_k6_etfsleeve`) on any `FastMarketStore`."""
    facs = build_pure_panel_factors(store)
    pools_10m = build_eligibility_and_pools(store, min_listed_days=1095, min_price=2.0, min_amt_med20=1.0e7, boards="all")
    pools_20m = build_eligibility_and_pools(store, min_listed_days=1095, min_price=2.0, min_amt_med20=2.0e7, boards="all")
    regime_df = build_causal_micro_regime(store, pool_bot400=pools_20m["bot400"])
    etf_w = build_causal_etf_sleeve_weights(store, "gold_nasdaq_trend_bond", rebal_freq=5)

    if track_id == "M1_focal_twostage_ms":
        fms = pivot_pred_col(fdf, "focal_minesweep_blend", store.cal, store.codes)
        pm = pools_20m["bot400"] & np.isfinite(fms)
        rk_fms = np.nan_to_num(cs_rank_pct_np(fms, pm), nan=0.5).astype(np.float32)
        el_np = pm & (rk_fms >= 0.45)
        sc_np = np.where(el_np, facs["neg_mv"], np.nan).astype(np.float32)
        hm_np = pools_20m["hold_safe"]
        pspec = PortfolioSpec(mode="buffer", top_k=8, hold_buffer=24, rebal_freq=5, rebal_harvest_band=0.20, rebal_harvest_freq=5)
        exp_s = overlay_twostage_panic_vbottom(
            regime_df, brake_exp=0.0, dd10_trig=-0.075, limdn_trig=0.045, breadth_trig=0.22, v_bounce_trig=0.045,
            use_rel_strength_bleed=True, bleed_exp=0.0,
        )
    elif track_id == "R1_pure_rule_k6":
        sc_np, el_np = build_rule_family_signals(store, facs, pools_10m["bot400"])["R4b_KongZone_PureSize"]
        hm_np = pools_10m["hold_safe"]
        pspec = PortfolioSpec(mode="cascade", top_k=6, n_drop=1, hold_thresh=5, rank_keep_buffer=18, rebal_harvest_band=0.0, rebal_harvest_freq=5)
        exp_s = overlay_twostage_panic_vbottom(
            regime_df, brake_exp=0.0, dd10_trig=-0.075, limdn_trig=0.045, breadth_trig=0.22, v_bounce_trig=0.045,
        )
    else:
        raise ValueError(f"Unknown track_id: {track_id}")

    cfg = AccountSimConfig(
        capital=capital,
        end_date=end_date,
        min_comm=min_comm,
        sc_slip_rt_bps=30.0 * slip_mult,
        def_stock_slip_rt_bps=10.0 * slip_mult,
        etf_slip_rt_bps=10.0 * slip_mult,
        def_mode="etf_lot",
        def_stock_k_mode="dynamic_20k_slot",
    )
    return run_account_lot_sim(
        store=store,
        sc_score_np=sc_np,
        sc_buy_elig_np=el_np,
        sc_hold_elig_np=hm_np,
        pspec=pspec,
        cfg=cfg,
        exposure_s=exp_s,
        etf_target_weights_np=etf_w,
        def_stock_share_of_def=0.0,
        sc_pre_ord=precompute_daily_orders(sc_np, el_np),
    )


def summarize_pair(bt_hub: dict[str, Any], bt_leg: dict[str, Any]) -> dict[str, Any]:
    nav_h = bt_hub["nav_rmb"].to_numpy(dtype=np.float64)
    nav_l = bt_leg["nav_rmb"].to_numpy(dtype=np.float64)
    turn_h = bt_hub["turnover"].to_numpy(dtype=np.float64)
    turn_l = bt_leg["turnover"].to_numpy(dtype=np.float64)
    max_nav_rmb_diff = float(np.max(np.abs(nav_h - nav_l)))
    max_rel_nav_bps = float(np.max(np.abs(nav_h / np.maximum(nav_l, 1.0) - 1.0)) * 1e4)
    turn_diff_days = int(np.sum(np.abs(turn_h - turn_l) > 1e-4))
    sh_h, sh_l = bt_hub["stats"], bt_leg["stats"]
    trades_h = int(sh_h["sc_buy_trades"] + sh_h["sc_sell_trades"] + sh_h["etf_buy_trades"] + sh_h["etf_sell_trades"])
    trades_l = int(sh_l["sc_buy_trades"] + sh_l["sc_sell_trades"] + sh_l["etf_buy_trades"] + sh_l["etf_sell_trades"])

    return {
        "max_abs_nav_rmb_diff": round(max_nav_rmb_diff, 4),
        "max_rel_nav_diff_bps": round(max_rel_nav_bps, 2),
        "hub_is_cagr_pct": bt_hub["is"]["cagr_252_pct"],
        "leg_is_cagr_pct": bt_leg["is"]["cagr_252_pct"],
        "delta_is_cagr_pct": round(bt_hub["is"]["cagr_252_pct"] - bt_leg["is"]["cagr_252_pct"], 2),
        "hub_oos_cagr_pct": bt_hub["oos"]["cagr_252_pct"],
        "leg_oos_cagr_pct": bt_leg["oos"]["cagr_252_pct"],
        "delta_oos_cagr_pct": round(bt_hub["oos"]["cagr_252_pct"] - bt_leg["oos"]["cagr_252_pct"], 2),
        "hub_oos_sharpe": bt_hub["oos"]["sharpe"],
        "leg_oos_sharpe": bt_leg["oos"]["sharpe"],
        "hub_oos_mdd_pct": bt_hub["oos"]["mdd_pct"],
        "leg_oos_mdd_pct": bt_leg["oos"]["mdd_pct"],
        "hub_full_cagr_pct": bt_hub["full"]["cagr_252_pct"],
        "leg_full_cagr_pct": bt_leg["full"]["cagr_252_pct"],
        "delta_full_cagr_pct": round(bt_hub["full"]["cagr_252_pct"] - bt_leg["full"]["cagr_252_pct"], 2),
        "hub_total_trades": trades_h,
        "leg_total_trades": trades_l,
        "trade_count_diff": trades_h - trades_l,
        "hub_trade_breakdown": {
            "sc_buy": int(sh_h["sc_buy_trades"]),
            "sc_sell": int(sh_h["sc_sell_trades"]),
            "etf_buy": int(sh_h["etf_buy_trades"]),
            "etf_sell": int(sh_h["etf_sell_trades"]),
        },
        "leg_trade_breakdown": {
            "sc_buy": int(sh_l["sc_buy_trades"]),
            "sc_sell": int(sh_l["sc_sell_trades"]),
            "etf_buy": int(sh_l["etf_buy_trades"]),
            "etf_sell": int(sh_l["etf_sell_trades"]),
        },
        "turnover_diff_days_out_of_1684": turn_diff_days,
    }


def main() -> None:
    t0 = time.time()
    out_dir = Path("~/.qlib/cn_limit_lab_cache/micro_limit").expanduser()
    fdf = pd.read_parquet(out_dir / "pred_focal_full105_oof.parquet", columns=["date", "code", "focal_minesweep_blend"])

    t_h0 = time.time()
    hub_store = load_fast_market_store_from_hub(truncate_end_date="2026-12-14")
    hub_load_sec = round(time.time() - t_h0, 2)

    t_l0 = time.time()
    leg_store = load_fast_market_store(None, truncate_end_date="2026-12-14")
    leg_load_sec = round(time.time() - t_l0, 2)

    assert hub_store.cal.equals(leg_store.cal), "Calendar mismatch!"
    assert hub_store.codes == leg_store.codes, "Codes mismatch!"
    print(f"[Load] hub_v2={hub_load_sec:.2f}s vs legacy={leg_load_sec:.2f}s | shape=({len(hub_store.cal)}, {len(hub_store.codes)})")

    # 1. Column-level audit
    col_audit: dict[str, Any] = {"equities_numeric": {}, "equities_bool": {}, "benchmarks": {}, "etfs": {}, "regime_ext": {}, "pit_ratios": {}}
    for fn in ("raw_open", "raw_high", "raw_low", "raw_close", "adj_open", "adj_close", "vol_shares", "turn_pct", "amount_yuan", "circ_mv", "listed_days"):
        col_audit["equities_numeric"][fn] = _compare_numeric_arrays(getattr(hub_store, fn), getattr(leg_store, fn))
    # industry_map: hub uses -1 for missing while legacy uses NaN or -1; compare valid >=0
    ind_h = np.where((hub_store.industry_map is not None) & (hub_store.industry_map >= 0), hub_store.industry_map, np.nan)
    ind_l = np.where((leg_store.industry_map is not None) & (leg_store.industry_map >= 0), leg_store.industry_map, np.nan)
    col_audit["equities_numeric"]["industry_id_valid"] = _compare_numeric_arrays(ind_h, ind_l)

    for bn in ("is_st", "pit_fin_risk", "limit_up_close", "limit_down_close", "limit_up_open", "limit_down_open"):
        col_audit["equities_bool"][bn] = _compare_bool_arrays(getattr(hub_store, bn), getattr(leg_store, bn))

    for bc in leg_store.benchmarks.columns:
        if bc in hub_store.benchmarks.columns:
            col_audit["benchmarks"][bc] = _compare_numeric_arrays(
                hub_store.benchmarks[bc].to_numpy(dtype=np.float64),
                leg_store.benchmarks[bc].to_numpy(dtype=np.float64),
            )

    # Regime comparison (both internal causal micro regime AND external `store.load_regime()` 32-col table)
    reg_int_h = build_causal_micro_regime(
        hub_store,
        pool_bot400=build_eligibility_and_pools(hub_store, min_listed_days=1095, min_price=2.0, min_amt_med20=2.0e7, boards="all")["bot400"],
    )
    reg_int_l = build_causal_micro_regime(
        leg_store,
        pool_bot400=build_eligibility_and_pools(leg_store, min_listed_days=1095, min_price=2.0, min_amt_med20=2.0e7, boards="all")["bot400"],
    )
    col_audit["internal_causal_micro_regime_max_diff"] = float(
        np.nanmax(np.abs(reg_int_h.to_numpy(dtype=np.float64) - reg_int_l.to_numpy(dtype=np.float64)))
    )

    if hub_store.regime_ext is not None and leg_store.regime_ext is not None:
        shared_rcols = [c for c in hub_store.regime_ext.columns if c in leg_store.regime_ext.columns]
        for rc in shared_rcols:
            col_audit["regime_ext"][rc] = _compare_numeric_arrays(
                hub_store.regime_ext[rc].to_numpy(dtype=np.float64),
                leg_store.regime_ext[rc].to_numpy(dtype=np.float64),
            )

    # ETF raw vs adj return comparison on active sleeve ETFs
    assert hub_store.etfs is not None and leg_store.etfs is not None
    assert hub_store.etfs.codes == leg_store.etfs.codes
    for idx_e, ec in enumerate(hub_store.etfs.codes):
        ro_d = _compare_numeric_arrays(hub_store.etfs.raw_open[:, idx_e], leg_store.etfs.raw_open[:, idx_e])
        rc_d = _compare_numeric_arrays(hub_store.etfs.raw_close[:, idx_e], leg_store.etfs.raw_close[:, idx_e])
        ret_ac_h = pd.Series(hub_store.etfs.adj_close[:, idx_e]).pct_change(fill_method=None).to_numpy(dtype=np.float64)
        ret_ac_l = pd.Series(leg_store.etfs.adj_close[:, idx_e]).pct_change(fill_method=None).to_numpy(dtype=np.float64)
        ret_ao_h = pd.Series(hub_store.etfs.adj_open[:, idx_e]).pct_change(fill_method=None).to_numpy(dtype=np.float64)
        ret_ao_l = pd.Series(leg_store.etfs.adj_open[:, idx_e]).pct_change(fill_method=None).to_numpy(dtype=np.float64)
        col_audit["etfs"][ec] = {
            "raw_open_max_diff": ro_d["max_abs_diff"],
            "raw_close_max_diff": rc_d["max_abs_diff"],
            "adj_open_ret_max_diff": _compare_numeric_arrays(ret_ao_h, ret_ao_l)["max_abs_diff"],
            "adj_close_ret_max_diff": _compare_numeric_arrays(ret_ac_h, ret_ac_l)["max_abs_diff"],
        }

    # PIT fundamental factor comparison
    fac_h = build_pure_panel_factors(hub_store)
    fac_l = build_pure_panel_factors(leg_store)
    for p_col in ("pit_bp", "pit_sp", "pit_ep", "pit_roe"):
        col_audit["pit_ratios"][p_col] = _compare_numeric_arrays(fac_h[p_col], fac_l[p_col])

    print("\n=== 1. Column Parity Summary (hub_v2 vs legacy, 2019-01-02..2026-12-14) ===")
    eq_num_max = max(v["max_abs_diff"] for v in col_audit["equities_numeric"].values())
    eq_nan_mis = sum(v["nan_mismatch_cells"] for v in col_audit["equities_numeric"].values() if v != col_audit["equities_numeric"]["industry_id_valid"])
    eq_bool_mis = sum(v["mismatch_cells"] for v in col_audit["equities_bool"].values())
    bench_max = max(v["max_abs_diff"] for v in col_audit["benchmarks"].values())
    reg_ext_max = max(v["max_abs_diff"] for v in col_audit["regime_ext"].values()) if col_audit["regime_ext"] else 0.0
    print(f"  Equities 11 numeric cols max_abs_diff={eq_num_max:.3e}, nan_mismatch={eq_nan_mis}")
    print(f"  Equities 6 bool/limit/risk cols total mismatches={eq_bool_mis}")
    print(f"  Benchmarks (SH000300/SH000852/SZ399303) max_abs_diff={bench_max:.3e}")
    print(f"  Internal causal micro regime max_abs_diff={col_audit['internal_causal_micro_regime_max_diff']:.3e}")
    print(f"  Hub load_regime() (32 cols) vs small_cap_v2_regime max_abs_diff={reg_ext_max:.3e}")
    for ec in ("SH518880", "SH513100", "SH511260"):
        ed = col_audit["etfs"][ec]
        print(f"  ETF {ec}: raw_open_diff={ed['raw_open_max_diff']:.2e}, raw_close_diff={ed['raw_close_max_diff']:.2e}, adj_close_1d_ret_max_diff={ed['adj_close_ret_max_diff']:.3e}")

    # 2. Full 8-Run Parity Matrix (M1 & R1 x {25w min5, 50w mian5} x {1x, 2x})
    print("\n=== 2. Track M1 & R1 HubStore vs Legacy Backtest Parity (25w min5 & 50w mian5, 1x & 2x Slippage) ===")
    strategy_runs: dict[str, Any] = {}
    for tr_id in ("M1_focal_twostage_ms", "R1_pure_rule_k6"):
        strategy_runs[tr_id] = {}
        for acct_lbl, cap_v, mc_v in [("25w_min5", 250_000.0, 5.0), ("50w_mian5", 500_000.0, 0.0)]:
            for sm in (1, 2):
                run_key = f"{acct_lbl}_{sm}xslip"
                bt_h = run_track_on_store(tr_id, hub_store, fdf, capital=cap_v, min_comm=mc_v, slip_mult=sm)
                bt_l = run_track_on_store(tr_id, leg_store, fdf, capital=cap_v, min_comm=mc_v, slip_mult=sm)
                comp = summarize_pair(bt_h, bt_l)
                strategy_runs[tr_id][run_key] = comp
                print(
                    f"  {tr_id:<21s} | {run_key:<15s} | max_nav_diff={comp['max_abs_nav_rmb_diff']:9.2f} RMB ({comp['max_rel_nav_diff_bps']:5.1f}bp) | "
                    f"OOS: hub={comp['hub_oos_cagr_pct']:+6.2f}% vs leg={comp['leg_oos_cagr_pct']:+6.2f}% (d={comp['delta_oos_cagr_pct']:+5.2f}%) | "
                    f"7y: hub={comp['hub_full_cagr_pct']:+6.2f}% vs leg={comp['leg_full_cagr_pct']:+6.2f}% (d={comp['delta_full_cagr_pct']:+5.2f}%) | "
                    f"trades: {comp['hub_total_trades']} vs {comp['leg_total_trades']} (diff={comp['trade_count_diff']:+d}, turn_diff_days={comp['turnover_diff_days_out_of_1684']})"
                )

    # 2b. Controlled Single-Column Swap Attribution on 25w_min5_1xslip
    print("\n=== 2b. Controlled Column-Swap Attribution (25w_min5_1xslip) ===")
    # Swap 1: Hub equities/benchmarks/regime/PIT + Legacy ETFs -> isolates `etfs.adj_open/adj_close` vs `fg_pit_fundamental`
    hub_with_leg_etf = replace(hub_store, etfs=leg_store.etfs)
    bt_m1_leg_ref = run_track_on_store("M1_focal_twostage_ms", leg_store, fdf, capital=250_000.0, min_comm=5.0, slip_mult=1)
    bt_m1_hub_legetf = run_track_on_store("M1_focal_twostage_ms", hub_with_leg_etf, fdf, capital=250_000.0, min_comm=5.0, slip_mult=1)
    m1_eq_only_comp = summarize_pair(bt_m1_hub_legetf, bt_m1_leg_ref)
    print(
        f"  M1 (Hub Equities/Limits/Regime + Legacy ETF): max_abs_nav_rmb_diff = {m1_eq_only_comp['max_abs_nav_rmb_diff']:.6f} RMB, "
        f"trade_count_diff = {m1_eq_only_comp['trade_count_diff']}"
    )

    # Swap 2 on R1: (a) Hub Equities + Legacy PIT + Legacy ETF; (b) Hub Equities + Hub PIT + Legacy ETF; (c) Full Hub
    hub_with_leg_pit_and_etf = replace(
        hub_store,
        etfs=leg_store.etfs,
        pit_bps=leg_store.pit_bps,
        pit_roe=leg_store.pit_roe,
        pit_ann_rev=leg_store.pit_ann_rev,
        pit_ann_np=leg_store.pit_ann_np,
    )
    bt_r1_leg_ref = run_track_on_store("R1_pure_rule_k6", leg_store, fdf, capital=250_000.0, min_comm=5.0, slip_mult=1)
    bt_r1_eq_only = run_track_on_store("R1_pure_rule_k6", hub_with_leg_pit_and_etf, fdf, capital=250_000.0, min_comm=5.0, slip_mult=1)
    bt_r1_hub_pit_only = run_track_on_store("R1_pure_rule_k6", hub_with_leg_etf, fdf, capital=250_000.0, min_comm=5.0, slip_mult=1)
    r1_eq_only_comp = summarize_pair(bt_r1_eq_only, bt_r1_leg_ref)
    r1_pit_only_comp = summarize_pair(bt_r1_hub_pit_only, bt_r1_leg_ref)
    print(
        f"  R1 (Hub Equities/Limits/Regime + Legacy PIT + Legacy ETF): max_abs_nav_rmb_diff = {r1_eq_only_comp['max_abs_nav_rmb_diff']:.6f} RMB, "
        f"trade_count_diff = {r1_eq_only_comp['trade_count_diff']}"
    )
    print(
        f"  R1 (Hub Bitemporal PIT Upgrade Only, Legacy ETF): OOS hub={r1_pit_only_comp['hub_oos_cagr_pct']:+.2f}% vs leg={r1_pit_only_comp['leg_oos_cagr_pct']:+.2f}% "
        f"(d={r1_pit_only_comp['delta_oos_cagr_pct']:+.2f}%), 7y d={r1_pit_only_comp['delta_full_cagr_pct']:+.2f}%"
    )

    # 3. 2024-06-28 Truncation Invariance Directly Through `load_fast_market_store_from_hub`
    print("\n=== 3. 2024-06-28 Truncation Invariance Directly Through HubStore Loader ===")
    cut_dt = "2024-06-28"
    hub_cut = load_fast_market_store_from_hub(truncate_end_date=cut_dt)
    fdf_cut = fdf[pd.to_datetime(fdf["date"]) <= pd.Timestamp(cut_dt)].copy()
    trunc_hub_audit: dict[str, Any] = {}
    for tr_id in ("M1_focal_twostage_ms", "R1_pure_rule_k6"):
        bt_full_h = run_track_on_store(tr_id, hub_store, fdf, capital=250_000.0, min_comm=5.0, slip_mult=1, end_date="2026-12-14")
        bt_cut_h = run_track_on_store(tr_id, hub_cut, fdf_cut, capital=250_000.0, min_comm=5.0, slip_mult=1, end_date=cut_dt)
        sub_full = bt_full_h["nav_rmb"].loc[: pd.Timestamp(cut_dt)]
        max_tr_diff = float(np.max(np.abs(sub_full.to_numpy(dtype=np.float64) - bt_cut_h["nav_rmb"].to_numpy(dtype=np.float64))))
        trunc_hub_audit[tr_id] = {
            "n_days_checked": int(len(bt_cut_h["nav_rmb"])),
            "max_abs_nav_rmb_diff": max_tr_diff,
            "pass": bool(max_tr_diff < 1e-6),
        }
        print(f"  [Hub Truncation <= {cut_dt}] {tr_id}: days={len(bt_cut_h['nav_rmb'])}, max_abs_nav_rmb_diff = {max_tr_diff:.3e}")
        assert max_tr_diff < 1e-6, f"Hub truncation invariance failed on {tr_id}: {max_tr_diff}"

    out_report = {
        "hub_load_sec": hub_load_sec,
        "legacy_load_sec": leg_load_sec,
        "column_parity": col_audit,
        "strategy_runs": strategy_runs,
        "ablation_attribution_25w_min5_1xslip": {
            "M1_hub_equities_with_legacy_etf": m1_eq_only_comp,
            "R1_hub_equities_with_legacy_pit_and_etf": r1_eq_only_comp,
            "R1_hub_pit_upgrade_with_legacy_etf": r1_pit_only_comp,
        },
        "hub_truncation_invariance_2024_06_28": trunc_hub_audit,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = out_dir / "hub_v2_parity_audit.json"
    out_json.write_text(json.dumps(out_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[HUB V2 PARITY AUDIT COMPLETE] Saved {out_json} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
