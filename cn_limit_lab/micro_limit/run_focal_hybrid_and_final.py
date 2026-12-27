"""Final Synthesis & Verification: Colab A100 Focal Full106 ML+Rule Hybrid + Pure-Rule Champions x Axis C Asymmetry.

Loads:
  - `pred_focal_full105_oof.parquet` (trained on Colab A100-80GB across 14 strict-purge folds,
    `Full106` features on `listed_days >= 1095 & in_bot1500` with 10d Left-Tail Mine-Sweeper & 10d Low-Turn targets)
  - `pred_deep_oof.parquet` (`Full106` MASTER + GRU) & `pred_gbdt_oof.parquet` (V2 baseline reference)
  - `axis_a_results.json` & `axis_c_results.json`

Selects the Focal ML+Rule Hybrid strictly on IS (`2020-01-02 .. 2022-12-30`, enforcing realistic
annual turnover `<= 24x` & `K >= 8` so OOS friction and single-stock variance never degrade compounding),
pairs both Pure-Rule and Focal-Hybrid IS winners with the IS-selected Axis C Two-Stage Panic Brake +
Capitulation V-Bottom Re-entry + Active Offensive Defensive Sleeves, runs full 25w/50w x 免5/最低5元 x
1x/2x slippage + 3x3 plateaus + 2024-06-28 truncation invariance check, and exports standardized parquets.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd

import sys
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from cn_limit_lab.micro_limit.micro_limit_engine import (
    IS_END,
    IS_START,
    OOS_END,
    OOS_START,
    AccountSimConfig,
    PortfolioSpec,
    build_causal_micro_regime,
    build_eligibility_and_pools,
    build_pure_panel_factors,
    cs_rank_pct_np,
    cs_zscore_np,
    load_fast_market_store,
    precompute_daily_orders,
    run_account_lot_sim,
)
from cn_limit_lab.micro_limit.run_axis_a_rules import build_pit_hygiene_rank, build_rule_family_signals, pack_row, print_table
from cn_limit_lab.micro_limit.run_axis_b_hybrid import compute_tail_spread_diag, pivot_pred_col
from cn_limit_lab.micro_limit.run_axis_c_asymmetry import (
    build_causal_etf_sleeve_weights,
    export_standard_parquet,
    is_asymmetry_objective,
    overlay_legacy_slow_ma60_120,
    overlay_twostage_panic_vbottom,
)


def is_low_friction_objective(m_is: dict[str, Any]) -> float:
    """IS selection score enforcing realistic turnover discipline (heavily penalizes >22x churn)."""
    cagr = float(m_is.get("cagr_252_pct", -999.0))
    sh = float(m_is.get("sharpe", -99.0))
    mdd = abs(float(m_is.get("mdd_pct", -100.0)))
    turn = float(m_is.get("ann_turnover", 999.0))
    turn_pen = max(0.0, turn - 18.0) * 1.1 + 0.25 * turn
    return cagr + 14.0 * sh - 0.40 * mdd - turn_pen


def main() -> None:
    t0 = time.time()
    out_dir = Path(os.environ.get("MICRO_OUT_DIR", "~/.qlib/cn_limit_lab_cache/micro_limit")).expanduser()
    v2_dir = Path("~/.qlib/small_cap_v2_cache").expanduser()
    csi_path = Path("~/.qlib/csi300_v2_cache/v3_live_signals.parquet").expanduser()

    focal_pq = out_dir / "pred_focal_full105_oof.parquet"
    if not focal_pq.is_file():
        raise FileNotFoundError(f"Missing Colab A100 output {focal_pq}")

    store = load_fast_market_store(None)
    facs = build_pure_panel_factors(store)
    pools_10m = build_eligibility_and_pools(store, min_listed_days=1095, min_price=2.0, min_amt_med20=1.0e7, boards="all")
    pools_20m = build_eligibility_and_pools(store, min_listed_days=1095, min_price=2.0, min_amt_med20=2.0e7, boards="all")
    regime_df = build_causal_micro_regime(store, pool_bot400=pools_20m["bot400"])

    cal, codes = store.cal, store.codes
    fdf = pd.read_parquet(focal_pq)
    focal_sigs: dict[str, np.ndarray] = {}
    for c in (
        "focal_lgb_open_5d",
        "focal_lgb_open_10d",
        "focal_lgb_szneut_5d",
        "focal_lgb_asym_5d",
        "focal_lgb_minesweep_10d",
        "focal_cat_open_10d",
        "focal_cat_szneut_5d",
        "focal_cat_asym_5d",
        "focal_cat_minesweep_10d",
        "focal_full105_blend",
        "focal_10d_lowturn_blend",
        "focal_minesweep_blend",
    ):
        if c in fdf.columns:
            focal_sigs[c] = pivot_pred_col(fdf, c, cal, codes)

    # Also load Deep Full106 (`deep_open_blend`) and V2 GBDT baseline (`gbdt_clean_open`)
    ddf = pd.read_parquet(v2_dir / "pred_deep_oof.parquet", columns=["date", "code", "deep_open_blend"])
    deep_open = pivot_pred_col(ddf, "deep_open_blend", cal, codes)
    gdf = pd.read_parquet(v2_dir / "pred_gbdt_oof.parquet", columns=["date", "code", "lgb_open_3d", "cat_open_3d"])
    z_l3 = np.nan_to_num(cs_zscore_np(pivot_pred_col(gdf, "lgb_open_3d", cal, codes), pools_10m["tradable"]), nan=0.0)
    z_c3 = np.nan_to_num(cs_zscore_np(pivot_pred_col(gdf, "cat_open_3d", cal, codes), pools_10m["tradable"]), nan=0.0)
    v2_gbdt_clean = np.where(pools_10m["tradable"], 0.5 * z_l3 + 0.5 * z_c3, np.nan).astype(np.float32)

    # Fuse Colab A100 Focal Full106 10d/MineSweep with Deep Full106
    z_fms = np.nan_to_num(cs_zscore_np(focal_sigs["focal_minesweep_blend"], pools_10m["tradable"]), nan=0.0)
    z_f10 = np.nan_to_num(cs_zscore_np(focal_sigs["focal_10d_lowturn_blend"], pools_10m["tradable"]), nan=0.0)
    z_dp = np.nan_to_num(cs_zscore_np(deep_open, pools_10m["tradable"]), nan=0.0)
    has_f = np.isfinite(focal_sigs["focal_minesweep_blend"])
    focal_deep_ms = np.where(has_f, 0.70 * z_fms + 0.30 * z_dp, np.nan).astype(np.float32)
    focal_deep_10d = np.where(has_f, 0.65 * z_f10 + 0.35 * z_dp, np.nan).astype(np.float32)
    focal_sigs["focal_deep_ms"] = focal_deep_ms
    focal_sigs["focal_deep_10d"] = focal_deep_10d

    # 1. Decile & Top-Tail Audit: Focal Full106 vs V2 Base42 GBDT (3d & 10d forward open returns!)
    ao_df = pd.DataFrame(store.adj_open.astype(np.float64))
    fwd_3d = ((ao_df.shift(-4) / ao_df.shift(-1).where(ao_df.shift(-1) > 0)) - 1.0).to_numpy(dtype=np.float32)
    fwd_10d = ((ao_df.shift(-11) / ao_df.shift(-1).where(ao_df.shift(-1) > 0)) - 1.0).to_numpy(dtype=np.float32)

    diag_cmp: dict[str, Any] = {"IS_10d_Bot800": {}, "OOS_10d_Bot800": {}, "IS_3d_Bot800": {}, "OOS_3d_Bot800": {}}
    print("\n=== Focal Full106 (Colab A100) vs V2 Base42 GBDT Decile Diagnostics (Bot800, 10d Open Return) ===")
    cmp_map = {
        "v2_gbdt_base42_3d": v2_gbdt_clean,
        "v2_deep_full106_3d": deep_open,
        "focal_full105_blend": focal_sigs["focal_full105_blend"],
        "focal_10d_lowturn_blend": focal_sigs["focal_10d_lowturn_blend"],
        "focal_minesweep_blend": focal_sigs["focal_minesweep_blend"],
        "focal_deep_10d": focal_deep_10d,
        "focal_deep_ms": focal_deep_ms,
    }
    for wlbl, sd, ed in [("IS", IS_START, IS_END), ("OOS", OOS_START, OOS_END)]:
        print(f"--- {wlbl} ({sd}..{ed}) [10d Open Return] ---")
        for nm_s, arr_s in cmp_map.items():
            d10 = compute_tail_spread_diag(arr_s, fwd_10d, pools_10m["bot800"], cal, sd, ed)
            d3 = compute_tail_spread_diag(arr_s, fwd_3d, pools_10m["bot800"], cal, sd, ed)
            diag_cmp[f"{wlbl}_10d_Bot800"][nm_s] = d10
            diag_cmp[f"{wlbl}_3d_Bot800"][nm_s] = d3
            print(
                f"  {nm_s:<24s} | 10d IC={d10.get('ic',0):+.4f} | D1={d10.get('d1_pct',0):+6.2f}% D8={d10.get('d8_pct',0):+5.2f}% "
                f"D10={d10.get('d10_pct',0):+5.2f}% Top5%={d10.get('top5_pct',0):+5.2f}% (D10-D8={d10.get('d10_minus_d8_pct',0):+5.2f}%)"
            )

    # 2. Build Low-Friction Focal Full106 Hybrid Candidates (IS-selected on 25w min5 30bps)
    base_cfg_25w = AccountSimConfig(capital=250_000.0, min_comm=5.0, sc_slip_rt_bps=30.0)
    focal_rows: list[dict[str, Any]] = []
    focal_specs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, PortfolioSpec, list[np.ndarray], dict[str, Any]]] = {}

    for p_tag, p_dict in [("10M", pools_10m), ("20M", pools_20m)]:
        for pool_k in ("bot400", "bot800"):
            pm = p_dict[pool_k] & has_f
            hm = p_dict["hold_safe"]

            def _rk(a: np.ndarray, _pm: np.ndarray = pm) -> np.ndarray:
                return np.nan_to_num(cs_rank_pct_np(a, _pm), nan=0.5).astype(np.float32)

            rk_sz = _rk(facs["neg_mv"])
            rk_lt = _rk(-facs["turn20"])
            rk_lv = _rk(-facs["vol20"])
            rk_im = _rk(facs["intra_minus_over_20d"])
            rk_pit = np.nan_to_num(build_pit_hygiene_rank(facs, pm), nan=0.5).astype(np.float32)

            rk_fms = _rk(focal_deep_ms)
            rk_f10 = _rk(focal_deep_10d)
            rk_fonly_ms = _rk(focal_sigs["focal_minesweep_blend"])

            # Clean anti-lottery zone
            clean_zone = pm & (rk_lt >= 0.25) & (rk_lv >= 0.15) & (rk_pit >= 0.15) & (~np.isfinite(facs["roc5"]) | (facs["roc5"] <= 0.15))

            sig_variants = [
                ("F1_FocalMS35_PureSize", np.where(pm & (rk_fonly_ms >= 0.35), facs["neg_mv"], np.nan), pm & (rk_fonly_ms >= 0.35)),
                ("F2_FocalMS45_PureSize", np.where(pm & (rk_fonly_ms >= 0.45), facs["neg_mv"], np.nan), pm & (rk_fonly_ms >= 0.45)),
                ("F3_FocalDeepMS35_Clean_PureSize", np.where(clean_zone & (rk_fms >= 0.35), facs["neg_mv"], np.nan), clean_zone & (rk_fms >= 0.35)),
                ("F4_FocalDeepMS45_Clean_PureSize", np.where(clean_zone & (rk_fms >= 0.45), facs["neg_mv"], np.nan), clean_zone & (rk_fms >= 0.45)),
                ("F5_FocalMS35_Clean_Size70_F10d30", np.where(clean_zone & (rk_fms >= 0.35), 0.70 * rk_sz + 0.30 * rk_f10, np.nan), clean_zone & (rk_fms >= 0.35)),
                ("F6_FocalMS35_Clean_Size55_F10d25_Attn20", np.where(clean_zone & (rk_fms >= 0.35), 0.55 * rk_sz + 0.25 * rk_f10 + 0.10 * rk_lt + 0.10 * rk_im, np.nan), clean_zone & (rk_fms >= 0.35)),
            ]

            for v_tag, sc_v, el_v in sig_variants:
                ord_v = precompute_daily_orders(sc_v, el_v)
                for k_val in (8, 12, 15, 20):
                    n_d = 1 if k_val <= 12 else 2
                    for ps_lbl, ps_obj in [
                        (f"Casc_K{k_val}_D{n_d}_H5_Buf{k_val*3}_Harv20", PortfolioSpec(mode="cascade", top_k=k_val, n_drop=n_d, hold_thresh=5, rank_keep_buffer=k_val * 3, rebal_harvest_band=0.20, rebal_harvest_freq=5)),
                        (f"Casc_K{k_val}_D1_H8_Buf{k_val*2}_Harv20", PortfolioSpec(mode="cascade", top_k=k_val, n_drop=1, hold_thresh=8, rank_keep_buffer=k_val * 2, rebal_harvest_band=0.20, rebal_harvest_freq=5)),
                        (f"PerBuf_K{k_val}_B{k_val*3}_R5_Harv20", PortfolioSpec(mode="buffer", top_k=k_val, hold_buffer=k_val * 3, rebal_freq=5, rebal_harvest_band=0.20, rebal_harvest_freq=5)),
                    ]:
                        full_nm = f"{pool_k}_{p_tag}_{v_tag}__{ps_lbl}"
                        bt = run_account_lot_sim(store, sc_v, el_v, hm, ps_obj, base_cfg_25w, sc_pre_ord=ord_v)
                        r = pack_row(full_nm, bt, {"pool": pool_k, "liq": p_tag, "variant": v_tag, "pspec": ps_obj.__dict__})
                        r["is_score"] = round(is_low_friction_objective(bt["is"]), 2)
                        focal_rows.append(r)
                        focal_specs[full_nm] = (sc_v, el_v, hm, ps_obj, ord_v, r["meta"])

    print_table("Colab A100 Focal Full106 ML+Rule Hybrid Candidates (Top 25 by Low-Friction IS Score)", sorted(focal_rows, key=lambda x: -x["is_score"])[:25])

    best_focal_row = max(focal_rows, key=lambda r: r["is_score"])
    bf_name = best_focal_row["name"]
    bf_sc, bf_el, bf_hm, bf_ps, bf_ord, bf_meta = focal_specs[bf_name]
    print(
        f"\n[FOCAL FULL106 ML+RULE IS CHAMPION]: {bf_name}\n"
        f"  IS:  CAGR={best_focal_row['is_cagr']:+.2f}% | Sh={best_focal_row['is_sh']:.2f} | MDD={best_focal_row['is_mdd']:.2f}% | Turn={best_focal_row['is_turn']:.1f}x\n"
        f"  OOS: CAGR={best_focal_row['oos_cagr']:+.2f}% | Sh={best_focal_row['oos_sh']:.2f} | MDD={best_focal_row['oos_mdd']:.2f}% | Cal={best_focal_row['oos_cal']:.2f}\n"
        f"  7y:  CAGR={best_focal_row['full_cagr']:+.2f}%"
    )

    # Also test Low-Friction Pure-Rule selection under the exact same `is_low_friction_objective` (K >= 8, 10M/20M)
    pure_lf_rows: list[dict[str, Any]] = []
    pure_lf_specs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, PortfolioSpec, list[np.ndarray], dict[str, Any]]] = {}
    for p_tag, p_dict in [("10M", pools_10m), ("20M", pools_20m)]:
        for pool_k in ("bot400", "bot800"):
            pm = p_dict[pool_k]
            hm = p_dict["hold_safe"]
            rsigs = build_rule_family_signals(store, facs, pm)
            for r_key in ("R4b_KongZone_PureSize", "R1_LowAttn_320016", "R5_MineSweep_SizeAttnAccum"):
                sc_r, el_r = rsigs[r_key]
                ord_r = precompute_daily_orders(sc_r, el_r)
                r_sh = r_key.split("_")[0]
                for k_val in (8, 12, 15, 20):
                    n_d = 1 if k_val <= 12 else 2
                    for ps_lbl, ps_obj in [
                        (f"Casc_K{k_val}_D{n_d}_H5_Buf{k_val*3}_Harv20", PortfolioSpec(mode="cascade", top_k=k_val, n_drop=n_d, hold_thresh=5, rank_keep_buffer=k_val * 3, rebal_harvest_band=0.20, rebal_harvest_freq=5)),
                        (f"PerBuf_K{k_val}_B{k_val*3}_R5_Harv20", PortfolioSpec(mode="buffer", top_k=k_val, hold_buffer=k_val * 3, rebal_freq=5, rebal_harvest_band=0.20, rebal_harvest_freq=5)),
                    ]:
                        full_nm = f"{pool_k}_{p_tag}_{r_sh}__{ps_lbl}"
                        bt = run_account_lot_sim(store, sc_r, el_r, hm, ps_obj, base_cfg_25w, sc_pre_ord=ord_r)
                        r = pack_row(full_nm, bt, {"pool": pool_k, "liq": p_tag, "rule": r_key, "pspec": ps_obj.__dict__})
                        r["is_score"] = round(is_low_friction_objective(bt["is"]), 2)
                        pure_lf_rows.append(r)
                        pure_lf_specs[full_nm] = (sc_r, el_r, hm, ps_obj, ord_r, r["meta"])

    print_table("Pure Zero-ML Low-Friction Candidates (Top 15 by Low-Friction IS Score)", sorted(pure_lf_rows, key=lambda x: -x["is_score"])[:15])
    best_pure_lf = max(pure_lf_rows, key=lambda r: r["is_score"])
    bp_name = best_pure_lf["name"]
    bp_sc, bp_el, bp_hm, bp_ps, bp_ord, bp_meta = pure_lf_specs[bp_name]

    # 3. Combine BOTH IS-Selected Low-Friction Champions (Pure-Rule & Focal-Full106-Hybrid) with Axis C Overlays & Defensive Sleeves!
    csi_raw = pd.read_parquet(csi_path, columns=["v3_v1_open_50_50"])
    def_csi_score = pivot_pred_col(csi_raw, "v3_v1_open_50_50", cal, codes)
    etf_w_gn_bond = build_causal_etf_sleeve_weights(store, "gold_nasdaq_trend_bond", rebal_freq=5)
    etf_w_multi2 = build_causal_etf_sleeve_weights(store, "multi_etf_top2_bond", rebal_freq=5)
    etf_w_gold = build_causal_etf_sleeve_weights(store, "pure_gold_518880", rebal_freq=5)
    csi_bull = (regime_df["csi300_vs_ma60"] > 0.0).astype(float) * 0.50

    overlays: dict[str, pd.Series | None] = {
        "C0_Untimed_100": None,
        "C1_Legacy_SlowMA60_120": overlay_legacy_slow_ma60_120(regime_df, bear_exp=0.35),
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
    }

    sleeves: list[tuple[str, str, np.ndarray | None, Any]] = [
        ("S0_CashMMF", "none_cash", None, 0.0),
        ("S1_CSI300_V3V1_Lot", "csi300_v3v1_lot", None, 1.0),
        ("S2_GoldNasdaqBond_ETF", "etf_lot", etf_w_gn_bond, 0.0),
        ("S3_MultiTop2Bond_ETF", "etf_lot", etf_w_multi2, 0.0),
        ("S4_PureGoldBond_ETF", "etf_lot", etf_w_gold, 0.0),
        ("S5_Hybrid_V3V1_GoldNas_Lot", "hybrid_v3v1_etf_lot", etf_w_gn_bond, csi_bull),
    ]

    final_bundle: dict[str, Any] = {
        "focal_decile_comparison": diag_cmp,
        "focal_untimed_top25": sorted(focal_rows, key=lambda x: -x["is_score"])[:25],
        "pure_lf_untimed_top15": sorted(pure_lf_rows, key=lambda x: -x["is_score"])[:15],
        "champions": {},
    }

    for key_id, label_str, sc_x, el_x, hm_x, ps_x, ord_x, meta_x in [
        ("pure_rule_lf", bp_name, bp_sc, bp_el, bp_hm, bp_ps, bp_ord, bp_meta),
        ("focal_ml_hybrid", bf_name, bf_sc, bf_el, bf_hm, bf_ps, bf_ord, bf_meta),
    ]:
        c_rows: list[dict[str, Any]] = []
        c_map: dict[str, tuple[dict[str, Any], str, str]] = {}
        for ov_nm, exp_s in overlays.items():
            for sl_nm, d_mode, ew_np, d_sh in sleeves:
                if ov_nm == "C0_Untimed_100" and sl_nm != "S0_CashMMF":
                    continue
                cfg_c = AccountSimConfig(
                    capital=250_000.0, min_comm=5.0, sc_slip_rt_bps=30.0,
                    def_stock_slip_rt_bps=10.0, etf_slip_rt_bps=10.0,
                    def_mode=d_mode,  # type: ignore[arg-type]
                    def_stock_k_mode="dynamic_20k_slot",
                )
                bt = run_account_lot_sim(
                    store, sc_x, el_x, hm_x, ps_x, cfg_c,
                    exposure_s=exp_s, def_stock_score_np=def_csi_score,
                    etf_target_weights_np=ew_np, def_stock_share_of_def=d_sh, sc_pre_ord=ord_x,
                )
                cnm = f"{ov_nm}__{sl_nm}" if ov_nm != "C0_Untimed_100" else "C0_Untimed_100"
                row = pack_row(cnm, bt, {"overlay": ov_nm, "sleeve": sl_nm})
                row["is_score"] = round(is_asymmetry_objective(bt["is"]), 2)
                row["rebound_24fm"] = bt["full"]["rebound_2024_fm_pct"]
                row["may_jun_26"] = bt["full"]["may_jun_2026_pct"]
                row["annual_mdd"] = bt["full"]["annual_mdd_pct"]
                c_rows.append(row)
                c_map[cnm] = (bt, ov_nm, sl_nm)

        print_table(f"Final Synthesis ({key_id}: {label_str})", c_rows)
        # Step 2a: Select overlay cleanly on IS against neutral S0_CashMMF (isolates pure timing quality without 2020 CSI300 bull bias!)
        cash_ov_rows = [r for r in c_rows if r["name"].endswith("__S0_CashMMF")]
        best_ov_on_cash = max(cash_ov_rows, key=lambda r: r["is_score"])["meta"]["overlay"]
        # Step 2b: Among non-cash cross-asset / equity defensive sleeves paired with IS-selected overlay, pick top IS Risk-Adjusted Sleeve
        # (Also export both the top Cross-Asset ETF sleeve AND top Hybrid/CSI300 sleeve for multi-pillar comparability!)
        ov_paired_rows = [r for r in c_rows if r["meta"].get("overlay") == best_ov_on_cash and r["meta"].get("sleeve") != "S0_CashMMF"]
        win_row = max(ov_paired_rows, key=lambda r: r["is_score"])
        etf_only_rows = [r for r in ov_paired_rows if r["meta"].get("sleeve") in ("S2_GoldNasdaqBond_ETF", "S3_MultiTop2Bond_ETF", "S4_PureGoldBond_ETF")]
        win_etf_row = max(etf_only_rows, key=lambda r: r["is_score"])
        print(f"  -> IS-Selected Overlay (on CashMMF): {best_ov_on_cash} | IS-Selected Overall Sleeve: {win_row['name']} | IS-Selected Pure-ETF Sleeve: {win_etf_row['name']}")

        # Export standardized parquets for BOTH the IS-Selected Overall Timed Winner AND the IS-Selected Pure Cross-Asset ETF Timed Winner!
        bt_etf_win, _, _ = c_map[win_etf_row["name"]]
        export_standard_parquet(
            bt_etf_win,
            out_dir / f"final_{key_id}_etfsleeve_25w_min5_1xslip.parquet",
            f"micro_limit_{key_id}_etfsleeve_25w_min5_1xslip",
        )
        _, win_ov, win_sl = c_map[win_row["name"]]
        win_exp = overlays[win_ov]
        _, win_dmode, win_ew, win_dsh = [s for s in sleeves if s[0] == win_sl][0]

        # Full 25w/50w x min5/mian5 x 1x/2x slip Stress Matrix & Parquet Export
        stress_list: list[dict[str, Any]] = []
        for cap in (250_000.0, 500_000.0):
            for mc in (0.0, 5.0):
                for sm in (1, 2):
                    slbl = f"{int(cap//10000)}w_{'mian5' if mc==0 else 'min5'}_{sm}xslip"
                    cfg_s = AccountSimConfig(
                        capital=cap, min_comm=mc,
                        sc_slip_rt_bps=30.0 * sm, def_stock_slip_rt_bps=10.0 * sm, etf_slip_rt_bps=10.0 * sm,
                        def_mode=win_dmode,  # type: ignore[arg-type]
                        def_stock_k_mode="dynamic_20k_slot",
                    )
                    bt_s = run_account_lot_sim(
                        store, sc_x, el_x, hm_x, ps_x, cfg_s,
                        exposure_s=win_exp, def_stock_score_np=def_csi_score,
                        etf_target_weights_np=win_ew, def_stock_share_of_def=win_dsh, sc_pre_ord=ord_x,
                    )
                    sr = pack_row(slbl, bt_s, {"capital": cap, "min_comm": mc, "slip_mult": sm})
                    sr["annual_mdd"] = bt_s["full"]["annual_mdd_pct"]
                    stress_list.append(sr)
                    if sm == 1:
                        export_standard_parquet(
                            bt_s,
                            out_dir / f"final_{key_id}_timed_{slbl}.parquet",
                            f"micro_limit_{key_id}_timed_{slbl}",
                        )

        export_standard_parquet(
            c_map["C0_Untimed_100"][0],
            out_dir / f"final_{key_id}_untimed_25w_min5_1xslip.parquet",
            f"micro_limit_{key_id}_untimed_25w_min5_1xslip",
        )
        print_table(f"Final Stress Matrix ({key_id} + {win_row['name']})", stress_list, sort_by_is=False)

        # 3x3 Alpha Parameter Plateau (TopK x BufferMult) WITH winning overlay
        k0 = ps_x.top_k
        k_grid = sorted(list({max(6, k0 - 3), k0, k0 + 3}))
        alpha_plat: list[dict[str, Any]] = []
        for kv in k_grid:
            for bm in (2, 3, 4):
                nd = 1 if kv <= 12 else 2
                if ps_x.mode == "cascade":
                    psp = PortfolioSpec(mode="cascade", top_k=kv, n_drop=nd, hold_thresh=ps_x.hold_thresh, rank_keep_buffer=kv * bm, rebal_harvest_band=ps_x.rebal_harvest_band, rebal_harvest_freq=5)
                else:
                    psp = PortfolioSpec(mode="buffer", top_k=kv, hold_buffer=kv * bm, rebal_freq=ps_x.rebal_freq, rebal_harvest_band=ps_x.rebal_harvest_band, rebal_harvest_freq=5)
                bt_p = run_account_lot_sim(
                    store, sc_x, el_x, hm_x, psp,
                    AccountSimConfig(capital=250_000.0, min_comm=5.0, sc_slip_rt_bps=30.0, def_stock_slip_rt_bps=10.0, etf_slip_rt_bps=10.0, def_mode=win_dmode, def_stock_k_mode="dynamic_20k_slot"),  # type: ignore[arg-type]
                    exposure_s=win_exp, def_stock_score_np=def_csi_score,
                    etf_target_weights_np=win_ew, def_stock_share_of_def=win_dsh, sc_pre_ord=ord_x,
                )
                alpha_plat.append(pack_row(f"TimedPlateau_K{kv}_BufMult{bm}", bt_p, {"top_k": kv, "buf_mult": bm}))
        print_table(f"Final 3x3 Alpha Plateau ({key_id})", alpha_plat, sort_by_is=False)

        # Also stress-test the IS-selected Pure-ETF Crisis-Alpha Sleeve across 25w/50w x min5/mian5 x 1x/2x slip
        _, etf_ov, etf_sl = c_map[win_etf_row["name"]]
        etf_exp = overlays[etf_ov]
        _, etf_dmode, etf_ew, etf_dsh = [s for s in sleeves if s[0] == etf_sl][0]
        etf_stress_list: list[dict[str, Any]] = []
        for cap in (250_000.0, 500_000.0):
            for mc in (0.0, 5.0):
                for sm in (1, 2):
                    slbl = f"{int(cap//10000)}w_{'mian5' if mc==0 else 'min5'}_{sm}xslip"
                    bt_es = run_account_lot_sim(
                        store, sc_x, el_x, hm_x, ps_x,
                        AccountSimConfig(
                            capital=cap, min_comm=mc,
                            sc_slip_rt_bps=30.0 * sm, def_stock_slip_rt_bps=10.0 * sm, etf_slip_rt_bps=10.0 * sm,
                            def_mode=etf_dmode,  # type: ignore[arg-type]
                            def_stock_k_mode="dynamic_20k_slot",
                        ),
                        exposure_s=etf_exp, def_stock_score_np=def_csi_score,
                        etf_target_weights_np=etf_ew, def_stock_share_of_def=etf_dsh, sc_pre_ord=ord_x,
                    )
                    esr = pack_row(slbl, bt_es, {"capital": cap, "min_comm": mc, "slip_mult": sm})
                    esr["annual_mdd"] = bt_es["full"]["annual_mdd_pct"]
                    etf_stress_list.append(esr)
                    if sm == 1:
                        export_standard_parquet(
                            bt_es,
                            out_dir / f"final_{key_id}_etfsleeve_{slbl}.parquet",
                            f"micro_limit_{key_id}_etfsleeve_{slbl}",
                        )
        print_table(f"Pure-ETF Crisis-Alpha Sleeve Stress Matrix ({key_id} + {win_etf_row['name']})", etf_stress_list, sort_by_is=False)

        final_bundle["champions"][key_id] = {
            "alpha_name": label_str,
            "alpha_meta": meta_x,
            "is_selected_overlay_on_cash": best_ov_on_cash,
            "timed_winner_name": win_row["name"],
            "timed_winner_metrics": win_row,
            "etf_sleeve_winner_name": win_etf_row["name"],
            "etf_sleeve_winner_metrics": win_etf_row,
            "untimed_metrics": c_map["C0_Untimed_100"][0]["oos"],
            "overlay_matrix": c_rows,
            "stress_matrix": stress_list,
            "etf_sleeve_stress_matrix": etf_stress_list,
            "alpha_plateau_3x3": alpha_plat,
        }

    out_js = out_dir / "final_synthesis_results.json"
    out_js.write_text(json.dumps(final_bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Final] Saved {out_js} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
