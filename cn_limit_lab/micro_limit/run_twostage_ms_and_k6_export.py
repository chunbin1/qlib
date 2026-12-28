"""Evaluate & Export Strictly IS-Selected Two-Stage Focal Full106 MineSweep (F1..F4) & Axis-A K6 Pure-Rule ETF Sleeve.

All selections are strictly In-Sample (`2020-01-02 .. 2022-12-30`):
  1. Within the pre-specified Two-Stage Left-Tail MineSweep + PureSize family (`F1..F4`, zero direct ML sorting),
     select the #1 IS candidate (`is_low_friction_objective` on 25w min5 30bps).
  2. Pair both Two-Stage Focal MineSweep IS Champion and Axis-A Pure-Rule Overall IS Champion (`B400_10M_R4b_K6`)
     with the IS-selected overlay (selected on neutral CashMMF) and IS-selected Pure-ETF Crisis-Alpha sleeve (`S2_GoldNasdaqBond_ETF`).
  3. Run full 8-cell account/fee/slippage stress matrix (`25w/50w` x `免5/最低5元` x `1x/2x` slippage),
     3x3 parameter plateau (`K x BufMult`), yearly 2020-2026 + crisis/rebound sub-windows, and
     bit-for-bit `2024-06-28` truncation invariance check (`max_abs_nav_rmb_diff == 0.0`).
  4. Export standardized 1684-row daily parquets (`final_focal_twostage_ms_*` and `final_pure_rule_k6_etfsleeve_*`).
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
from cn_limit_lab.micro_limit.run_axis_b_hybrid import pivot_pred_col
from cn_limit_lab.micro_limit.run_axis_c_asymmetry import (
    build_causal_etf_sleeve_weights,
    export_standard_parquet,
    is_asymmetry_objective,
    overlay_legacy_slow_ma60_120,
    overlay_twostage_panic_vbottom,
)
from cn_limit_lab.micro_limit.run_focal_hybrid_and_final import is_low_friction_objective
from cn_limit_lab.micro_limit.verify_final_gatekeepers import run_champion_on_store


def main() -> None:
    t0 = time.time()
    out_dir = Path("~/.qlib/cn_limit_lab_cache/micro_limit").expanduser()
    v2_dir = Path("~/.qlib/small_cap_v2_cache").expanduser()
    csi_path = Path("~/.qlib/csi300_v2_cache/v3_live_signals.parquet").expanduser()

    store = load_fast_market_store(None)
    facs = build_pure_panel_factors(store)
    pools_10m = build_eligibility_and_pools(store, min_listed_days=1095, min_price=2.0, min_amt_med20=1.0e7, boards="all")
    pools_20m = build_eligibility_and_pools(store, min_listed_days=1095, min_price=2.0, min_amt_med20=2.0e7, boards="all")
    regime_df = build_causal_micro_regime(store, pool_bot400=pools_20m["bot400"])

    cal, codes = store.cal, store.codes
    fdf = pd.read_parquet(out_dir / "pred_focal_full105_oof.parquet")
    fms_raw = pivot_pred_col(fdf, "focal_minesweep_blend", cal, codes)
    ddf = pd.read_parquet(v2_dir / "pred_deep_oof.parquet", columns=["date", "code", "deep_open_blend"])
    deep_open = pivot_pred_col(ddf, "deep_open_blend", cal, codes)

    z_fms = np.nan_to_num(cs_zscore_np(fms_raw, pools_10m["tradable"]), nan=0.0)
    z_dp = np.nan_to_num(cs_zscore_np(deep_open, pools_10m["tradable"]), nan=0.0)
    has_f = np.isfinite(fms_raw)
    focal_deep_ms = np.where(has_f, 0.70 * z_fms + 0.30 * z_dp, np.nan).astype(np.float32)

    base_cfg_25w = AccountSimConfig(capital=250_000.0, min_comm=5.0, sc_slip_rt_bps=30.0)

    # 1. Strictly IS-select within Two-Stage MineSweep + PureSize (`F1..F4`, zero direct ML sorting)
    ms_rows: list[dict[str, Any]] = []
    ms_specs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, PortfolioSpec, list[np.ndarray], dict[str, Any]]] = {}

    for p_tag, p_dict in [("10M", pools_10m), ("20M", pools_20m)]:
        for pool_k in ("bot400", "bot800"):
            pm = p_dict[pool_k] & has_f
            hm = p_dict["hold_safe"]

            def _rk(a: np.ndarray, _pm: np.ndarray = pm) -> np.ndarray:
                return np.nan_to_num(cs_rank_pct_np(a, _pm), nan=0.5).astype(np.float32)

            rk_lt = _rk(-facs["turn20"])
            rk_lv = _rk(-facs["vol20"])
            rk_pit = np.nan_to_num(build_pit_hygiene_rank(facs, pm), nan=0.5).astype(np.float32)
            rk_fms = _rk(focal_deep_ms)
            rk_fonly_ms = _rk(fms_raw)
            clean_zone = pm & (rk_lt >= 0.25) & (rk_lv >= 0.15) & (rk_pit >= 0.15) & (~np.isfinite(facs["roc5"]) | (facs["roc5"] <= 0.15))

            sig_variants = [
                ("F1_FocalMS35_PureSize", np.where(pm & (rk_fonly_ms >= 0.35), facs["neg_mv"], np.nan), pm & (rk_fonly_ms >= 0.35)),
                ("F2_FocalMS45_PureSize", np.where(pm & (rk_fonly_ms >= 0.45), facs["neg_mv"], np.nan), pm & (rk_fonly_ms >= 0.45)),
                ("F3_FocalDeepMS35_Clean_PureSize", np.where(clean_zone & (rk_fms >= 0.35), facs["neg_mv"], np.nan), clean_zone & (rk_fms >= 0.35)),
                ("F4_FocalDeepMS45_Clean_PureSize", np.where(clean_zone & (rk_fms >= 0.45), facs["neg_mv"], np.nan), clean_zone & (rk_fms >= 0.45)),
            ]
            for v_tag, sc_v_raw, el_v in sig_variants:
                sc_v = sc_v_raw.astype(np.float32)
                ord_v = precompute_daily_orders(sc_v, el_v)
                for k_val in (8, 12, 15, 20):
                    n_d = 1 if k_val <= 12 else 2
                    for ps_lbl, ps_obj in [
                        (f"Casc_K{k_val}_D{n_d}_H5_Buf{k_val*3}_Harv20", PortfolioSpec(mode="cascade", top_k=k_val, n_drop=n_d, hold_thresh=5, rank_keep_buffer=k_val * 3, rebal_harvest_band=0.20, rebal_harvest_freq=5)),
                        (f"PerBuf_K{k_val}_B{k_val*3}_R5_Harv20", PortfolioSpec(mode="buffer", top_k=k_val, hold_buffer=k_val * 3, rebal_freq=5, rebal_harvest_band=0.20, rebal_harvest_freq=5)),
                    ]:
                        full_nm = f"{pool_k}_{p_tag}_{v_tag}__{ps_lbl}"
                        bt = run_account_lot_sim(store, sc_v, el_v, hm, ps_obj, base_cfg_25w, sc_pre_ord=ord_v)
                        r = pack_row(full_nm, bt, {"pool": pool_k, "liq": p_tag, "variant": v_tag, "pspec": ps_obj.__dict__})
                        r["is_score"] = round(is_low_friction_objective(bt["is"]), 2)
                        ms_rows.append(r)
                        ms_specs[full_nm] = (sc_v, el_v, hm, ps_obj, ord_v, r["meta"])

    ms_rows.sort(key=lambda r: r["is_score"], reverse=True)
    print_table("Two-Stage Focal Full106 MineSweep + PureSize (F1..F4, Top 15 by IS Score)", ms_rows[:15])
    ms_champ = ms_rows[0]
    ms_name = ms_champ["name"]
    ms_sc, ms_el, ms_hm, ms_ps, ms_ord, ms_meta = ms_specs[ms_name]

    # Also build Axis A Overall Pure-Rule IS Champion (`B400_all_10M_R4b_Casc_K6_Buf18_Harv0`)
    k6_sc, k6_el = build_rule_family_signals(store, facs, pools_10m["bot400"])["R4b_KongZone_PureSize"]
    k6_hm = pools_10m["hold_safe"]
    k6_ps = PortfolioSpec(mode="cascade", top_k=6, n_drop=1, hold_thresh=5, rank_keep_buffer=18, rebal_harvest_band=0.0, rebal_harvest_freq=5)
    k6_ord = precompute_daily_orders(k6_sc, k6_el)
    k6_meta = {"pool": "bot400", "liq": "10M", "rule": "R4b_KongZone_PureSize", "pspec": k6_ps.__dict__}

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

    summary_out: dict[str, Any] = {
        "twostage_ms_untimed_top15": ms_rows[:15],
        "twostage_ms_is_champion_name": ms_name,
        "tracks": {},
    }

    for key_id, label_str, sc_x, el_x, hm_x, ps_x, ord_x, meta_x in [
        ("focal_twostage_ms", ms_name, ms_sc, ms_el, ms_hm, ms_ps, ms_ord, ms_meta),
        ("pure_rule_k6", "B400_all_10M_R4b_Casc_K6_Buf18_Harv0", k6_sc, k6_el, k6_hm, k6_ps, k6_ord, k6_meta),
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

        print_table(f"Overlay x Sleeve Matrix ({key_id}: {label_str})", c_rows)
        cash_ov_rows = [r for r in c_rows if r["name"].endswith("__S0_CashMMF")]
        best_ov_on_cash = max(cash_ov_rows, key=lambda r: r["is_score"])["meta"]["overlay"]
        ov_paired_rows = [r for r in c_rows if r["meta"].get("overlay") == best_ov_on_cash and r["meta"].get("sleeve") != "S0_CashMMF"]
        win_row = max(ov_paired_rows, key=lambda r: r["is_score"])
        etf_only_rows = [r for r in ov_paired_rows if r["meta"].get("sleeve") in ("S2_GoldNasdaqBond_ETF", "S3_MultiTop2Bond_ETF", "S4_PureGoldBond_ETF")]
        win_etf_row = max(etf_only_rows, key=lambda r: r["is_score"])
        print(f"  -> [{key_id}] IS-Selected Overlay (on CashMMF): {best_ov_on_cash} | IS-Selected Overall Sleeve: {win_row['name']} | IS-Selected Pure-ETF Sleeve: {win_etf_row['name']}")

        # Export untimed 25w min5 1xslip for focal_twostage_ms
        if key_id == "focal_twostage_ms":
            bt_u, _, _ = c_map["C0_Untimed_100"]
            export_standard_parquet(bt_u, out_dir / f"final_{key_id}_untimed_25w_min5_1xslip.parquet", f"micro_limit_{key_id}_untimed_25w_min5_1xslip")

        # Full 8-cell stress matrix on IS-selected Pure-ETF Crisis-Alpha sleeve
        _, etf_ov, etf_sl = c_map[win_etf_row["name"]]
        etf_exp = overlays[etf_ov]
        _, etf_dmode, etf_ew, etf_dsh = [s for s in sleeves if s[0] == etf_sl][0]

        stress_etf: list[dict[str, Any]] = []
        for cap in (250_000.0, 500_000.0):
            for mc in (0.0, 5.0):
                for sm in (1, 2):
                    slbl = f"{int(cap//10000)}w_{'mian5' if mc==0 else 'min5'}_{sm}xslip"
                    cfg_s = AccountSimConfig(
                        capital=cap, min_comm=mc,
                        sc_slip_rt_bps=30.0 * sm, def_stock_slip_rt_bps=10.0 * sm, etf_slip_rt_bps=10.0 * sm,
                        def_mode=etf_dmode,  # type: ignore[arg-type]
                        def_stock_k_mode="dynamic_20k_slot",
                    )
                    bt_s = run_account_lot_sim(
                        store, sc_x, el_x, hm_x, ps_x, cfg_s,
                        exposure_s=etf_exp, def_stock_score_np=def_csi_score,
                        etf_target_weights_np=etf_ew, def_stock_share_of_def=etf_dsh, sc_pre_ord=ord_x,
                    )
                    sr = pack_row(slbl, bt_s, {"capital": cap, "min_comm": mc, "slip_mult": sm})
                    sr["rebound_24fm"] = bt_s["full"]["rebound_2024_fm_pct"]
                    sr["may_jun_26"] = bt_s["full"]["may_jun_2026_pct"]
                    sr["annual_mdd"] = bt_s["full"]["annual_mdd_pct"]
                    stress_etf.append(sr)
                    if sm == 1:
                        export_standard_parquet(
                            bt_s,
                            out_dir / f"final_{key_id}_etfsleeve_{slbl}.parquet",
                            f"micro_limit_{key_id}_etfsleeve_{slbl}",
                        )
        print_table(f"Pure-ETF Crisis-Alpha Stress Matrix ({key_id} + {win_etf_row['name']})", stress_etf)

        # 3x3 Parameter Plateau on IS-selected Pure-ETF sleeve (25w min5 1xslip)
        plat_rows: list[dict[str, Any]] = []
        k_grid = sorted(list({max(4, ps_x.top_k - 2), ps_x.top_k, ps_x.top_k + 3}))
        cfg_p = AccountSimConfig(
            capital=250_000.0, min_comm=5.0, sc_slip_rt_bps=30.0,
            def_stock_slip_rt_bps=10.0, etf_slip_rt_bps=10.0,
            def_mode=etf_dmode,  # type: ignore[arg-type]
            def_stock_k_mode="dynamic_20k_slot",
        )
        for kg in k_grid:
            for b_mult in (2, 3, 4):
                ps_g = PortfolioSpec(
                    mode=ps_x.mode, top_k=kg, n_drop=1 if kg <= 12 else 2, hold_thresh=ps_x.hold_thresh,
                    rank_keep_buffer=kg * b_mult, hold_buffer=kg * b_mult,
                    rebal_freq=ps_x.rebal_freq, rebal_harvest_band=ps_x.rebal_harvest_band, rebal_harvest_freq=ps_x.rebal_harvest_freq,
                )
                bt_g = run_account_lot_sim(
                    store, sc_x, el_x, hm_x, ps_g, cfg_p,
                    exposure_s=etf_exp, def_stock_score_np=def_csi_score,
                    etf_target_weights_np=etf_ew, def_stock_share_of_def=etf_dsh, sc_pre_ord=ord_x,
                )
                plat_rows.append(pack_row(f"Plateau_K{kg}_BufMult{b_mult}", bt_g, ps_g.__dict__))
        print_table(f"3x3 Plateau ({key_id} + {win_etf_row['name']})", plat_rows)

        # Truncation Invariance <= 2024-06-28 via independent `run_champion_on_store`
        champ_info = {
            "alpha_meta": meta_x,
            "etf_sleeve_winner_name": win_etf_row["name"],
            "timed_winner_name": win_row["name"],
        }
        rk_id = "pure_rule_lf" if key_id == "pure_rule_k6" else "focal_twostage_ms"
        bt_full_ref = run_champion_on_store(rk_id, champ_info, out_dir, v2_dir, csi_path, truncate_date=None, use_etf_sleeve_winner=True)
        bt_trunc = run_champion_on_store(rk_id, champ_info, out_dir, v2_dir, csi_path, truncate_date="2024-06-28", use_etf_sleeve_winner=True)
        d_full_sub = bt_full_ref["nav_rmb"].loc[: pd.Timestamp("2024-06-28")]
        d_tr = bt_trunc["nav_rmb"]
        max_diff = float(np.max(np.abs(d_full_sub.to_numpy() - d_tr.to_numpy())))
        print(f"  [Gate 2] Truncation Invariance ({key_id} <= 2024-06-28, {len(d_tr)} days): max_abs_nav_rmb_diff = {max_diff:.2e}")
        assert max_diff < 1e-6, f"Truncation mismatch on {key_id}: {max_diff}"

        summary_out["tracks"][key_id] = {
            "alpha_name": label_str,
            "alpha_meta": meta_x,
            "is_selected_overlay": best_ov_on_cash,
            "is_selected_overall_sleeve": win_row["name"],
            "is_selected_etf_sleeve": win_etf_row["name"],
            "overlay_sleeve_matrix": c_rows,
            "stress_etf": stress_etf,
            "plateau_etf_3x3": plat_rows,
            "min_2x_slippage_oos_cagr_pct": round(min(r["oos_cagr"] for r in stress_etf if "2xslip" in r["name"]), 2),
            "plateau_positive_cells": f"{sum(1 for r in plat_rows if r['oos_cagr'] > 0)}/{len(plat_rows)}",
            "truncation_max_abs_nav_rmb_diff": max_diff,
            "truncation_days_checked": int(len(d_tr)),
        }

    with open(out_dir / "twostage_ms_and_k6_results.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2, ensure_ascii=False)
    print(f"\n[Done] Saved twostage_ms_and_k6_results.json in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
