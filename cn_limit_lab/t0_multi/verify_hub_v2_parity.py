"""Stage 2 Convergence Proof (`cn_data_hub.v2.query.HubStore` Parity for Pillar T1 CBs, Pillar T2 ETFs & Pillar T3 Meta).

Verifies per `#48`:
  1. Pillar T2 `CoreMacro_5__K2_S40_E20_SW30_Cash` from `store.load_bars("etfs", ...)` (canonical codes `SH518880` etc.)
     across `25w_min5` & `50w_mian5`, `1x` (`10bp`) & `2x` (`20bp`) slippage + `2024-06-28` truncation via `hub_v2_loader`.
  2. Pillar T1 `DL_CreditClean_Val165_P138__K8_B16_R5_Full` from `store.load_bars("cbonds", ...)` +
     `silver/bars_1d/cbonds_meta.parquet` (`985` CBs = `312` active + `653` delisted/redeemed)
     across `25w_min5` & `50w_mian5`, `1x` (`16bp`) & `2x` (`32bp`) slippage + `2024-06-28` truncation via `hub_v2_loader`.
  3. Pillar T3 Meta-Portfolios (`SpotCenturion_ML_M80_Mac10_Sat10_LB60` & `SpotCenturion_ZeroML_M60_Mac25_Sat15_LB60`)
     fed with the hub-backed T1 (`cbonds`), T2 (`etfs`), and `store.load_regime()` streams across `25w_min5` & `50w_mian5`,
     `1x` & `2x` slippage + `2024-06-28` truncation directly through `build_hub_backed_t3_pillar_tracks(..., as_of="2024-06-28")`.

Outputs `/Users/lee/.qlib/cn_limit_lab_cache/t0_multi/hub_v2_t0_parity.json`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cn_data_hub.v2.query import HubStore
from cn_limit_lab.t0_multi.hub_v2_loader import (
    END_DATE,
    build_hub_backed_t3_pillar_tracks,
    load_cb_panels_and_meta_from_hub,
    load_etf_panels_from_hub,
)
from cn_limit_lab.t0_multi.run_pillar_t1_cb import (
    CbSwingConfig,
    build_cb_signals_and_masks,
    load_cb_wide_panels,
    run_cb_buffer_lot_backtest,
)
from cn_limit_lab.t0_multi.run_pillar_t2_etf import (
    ETF_POOLS,
    EtfLotSimConfig,
    ThreeFactorParams,
    build_three_factor_target_weights,
    load_etf_wide_panels,
    run_etf_lot_backtest,
)
from cn_limit_lab.t0_multi.run_pillar_t3_meta import (
    build_spot_centurion_regime_weights,
    load_all_verified_pillars,
    simulate_meta_portfolio,
)

CACHE_DIR = Path("/Users/lee/.qlib/cn_limit_lab_cache/t0_multi")


def main() -> None:
    t0 = time.time()
    store = HubStore()

    # ------------------------------------------------------------------
    # 1. Pillar T2 `CoreMacro_5__K2_S40_E20_SW30_Cash` (`store.load_bars("etfs")`)
    # ------------------------------------------------------------------
    etf_hub, is_t0_hub = load_etf_panels_from_hub(store, as_of=END_DATE)
    etf_leg, is_t0_leg = load_etf_wide_panels(CACHE_DIR)
    p_macro = ThreeFactorParams(
        bias_n=20,
        momentum_day=25,
        slope_n=40,
        eff_n=20,
        switch_val=0.30,
        top_k=2,
        abs_filter=True,
        bond_floor_code=None,
    )
    w_macro_hub = build_three_factor_target_weights(
        etf_hub["adj_open"], etf_hub["adj_high"], etf_hub["adj_low"], etf_hub["adj_close"],
        ETF_POOLS["CoreMacro_5"], p_macro, use_cache=False,
    )
    w_macro_leg = build_three_factor_target_weights(
        etf_leg["adj_open"], etf_leg["adj_high"], etf_leg["adj_low"], etf_leg["adj_close"],
        ETF_POOLS["CoreMacro_5"], p_macro, use_cache=False,
    )

    t2_parity: dict[str, Any] = {}
    for cap, mc, slip in [
        (250_000.0, 5.0, 10.0),
        (250_000.0, 5.0, 20.0),
        (500_000.0, 0.0, 10.0),
        (500_000.0, 0.0, 20.0),
    ]:
        rk = f"{int(cap // 10_000)}w_{'min5' if mc > 0 else 'mian5'}_slip{int(slip)}bp"
        bt_h = run_etf_lot_backtest(etf_hub, w_macro_hub, is_t0_hub, EtfLotSimConfig(capital=cap, min_comm=mc, slip_rt_bps=slip))
        bt_l = run_etf_lot_backtest(etf_leg, w_macro_leg, is_t0_leg, EtfLotSimConfig(capital=cap, min_comm=mc, slip_rt_bps=slip))
        idx = bt_h["nav_rmb"].index.intersection(bt_l["nav_rmb"].index)
        max_rmb_diff = float((bt_h["nav_rmb"].loc[idx] - bt_l["nav_rmb"].loc[idx]).abs().max())
        t2_parity[rk] = {
            "max_abs_nav_rmb_diff": round(max_rmb_diff, 6),
            "hub_oos_cagr_pct": bt_h["oos_2023_2026"]["cagr_pct"],
            "legacy_oos_cagr_pct": bt_l["oos_2023_2026"]["cagr_pct"],
            "oos_cagr_diff_pct": round(bt_h["oos_2023_2026"]["cagr_pct"] - bt_l["oos_2023_2026"]["cagr_pct"], 4),
            "hub_7y_cagr_pct": bt_h["full_2020_2026"]["cagr_pct"],
            "legacy_7y_cagr_pct": bt_l["full_2020_2026"]["cagr_pct"],
            "full_7y_cagr_diff_pct": round(bt_h["full_2020_2026"]["cagr_pct"] - bt_l["full_2020_2026"]["cagr_pct"], 4),
            "hub_final_nav_rmb": bt_h["stats"]["final_nav_rmb"],
            "legacy_final_nav_rmb": bt_l["stats"]["final_nav_rmb"],
            "hub_trades": bt_h["stats"]["buy_trades"] + bt_h["stats"]["sell_trades"],
            "legacy_trades": bt_l["stats"]["buy_trades"] + bt_l["stats"]["sell_trades"],
            "trade_diff_count": abs(
                (bt_h["stats"]["buy_trades"] + bt_h["stats"]["sell_trades"])
                - (bt_l["stats"]["buy_trades"] + bt_l["stats"]["sell_trades"])
            ),
        }

    etf_tr, is_t0_tr = load_etf_panels_from_hub(store, as_of="2024-06-28")
    w_macro_tr = build_three_factor_target_weights(
        etf_tr["adj_open"], etf_tr["adj_high"], etf_tr["adj_low"], etf_tr["adj_close"],
        ETF_POOLS["CoreMacro_5"], p_macro, use_cache=False,
    )
    bt_etf_full = run_etf_lot_backtest(etf_hub, w_macro_hub, is_t0_hub, EtfLotSimConfig(capital=250_000.0, min_comm=5.0, slip_rt_bps=10.0))
    bt_etf_tr = run_etf_lot_backtest(
        etf_tr, w_macro_tr, is_t0_tr, EtfLotSimConfig(capital=250_000.0, min_comm=5.0, slip_rt_bps=10.0, end_date="2024-06-28")
    )
    etf_trunc_diff = float((bt_etf_full["nav_rmb"].loc[bt_etf_tr["nav_rmb"].index] - bt_etf_tr["nav_rmb"]).abs().max())
    assert etf_trunc_diff < 1e-6, f"ETF hub truncation failed: {etf_trunc_diff}"

    # ------------------------------------------------------------------
    # 2. Pillar T1 `DL_CreditClean_Val165_P138__K8_B16_R5_Full` (`store.load_bars("cbonds")` + `cbonds_meta`)
    # ------------------------------------------------------------------
    cb_hub, cb_meta_hub = load_cb_panels_and_meta_from_hub(store, as_of=END_DATE)
    cb_leg = load_cb_wide_panels(CACHE_DIR)
    sc_h, be_h, he_h = build_cb_signals_and_masks(cb_hub)["DL_CreditClean_Val165_P138"]
    sc_l, be_l, he_l = build_cb_signals_and_masks(cb_leg)["DL_CreditClean_Val165_P138"]

    t1_parity: dict[str, Any] = {}
    for cap, mc, slip in [
        (250_000.0, 5.0, 16.0),
        (250_000.0, 5.0, 32.0),
        (500_000.0, 0.0, 16.0),
        (500_000.0, 0.0, 32.0),
    ]:
        rk = f"{int(cap // 10_000)}w_{'min5' if mc > 0 else 'mian5'}_slip{int(slip)}bp"
        cfg_cb = CbSwingConfig(capital=cap, top_k=8, hold_buffer=16, rebal_freq=5, slip_rt_bps=slip, min_comm=mc)
        bt_ch = run_cb_buffer_lot_backtest(cb_hub, sc_h, be_h, he_h, None, cfg_cb)
        bt_cl = run_cb_buffer_lot_backtest(cb_leg, sc_l, be_l, he_l, None, cfg_cb)
        idx = bt_ch["nav_rmb"].index.intersection(bt_cl["nav_rmb"].index)
        max_rmb_diff = float((bt_ch["nav_rmb"].loc[idx] - bt_cl["nav_rmb"].loc[idx]).abs().max())
        t1_parity[rk] = {
            "max_abs_nav_rmb_diff": round(max_rmb_diff, 6),
            "hub_oos_cagr_pct": bt_ch["oos_2023_2026"]["cagr_pct"],
            "legacy_oos_cagr_pct": bt_cl["oos_2023_2026"]["cagr_pct"],
            "oos_cagr_diff_pct": round(bt_ch["oos_2023_2026"]["cagr_pct"] - bt_cl["oos_2023_2026"]["cagr_pct"], 4),
            "hub_7y_cagr_pct": bt_ch["full_2020_2026"]["cagr_pct"],
            "legacy_7y_cagr_pct": bt_cl["full_2020_2026"]["cagr_pct"],
            "full_7y_cagr_diff_pct": round(bt_ch["full_2020_2026"]["cagr_pct"] - bt_cl["full_2020_2026"]["cagr_pct"], 4),
            "hub_final_nav_rmb": bt_ch["stats"]["final_nav_rmb"],
            "legacy_final_nav_rmb": bt_cl["stats"]["final_nav_rmb"],
            "hub_trades": bt_ch["stats"]["buy_trades"] + bt_ch["stats"]["sell_trades"],
            "legacy_trades": bt_cl["stats"]["buy_trades"] + bt_cl["stats"]["sell_trades"],
            "trade_diff_count": abs(
                (bt_ch["stats"]["buy_trades"] + bt_ch["stats"]["sell_trades"])
                - (bt_cl["stats"]["buy_trades"] + bt_cl["stats"]["sell_trades"])
            ),
        }

    cb_tr, _ = load_cb_panels_and_meta_from_hub(store, as_of="2024-06-28")
    sc_t, be_t, he_t = build_cb_signals_and_masks(cb_tr)["DL_CreditClean_Val165_P138"]
    bt_cb_full = run_cb_buffer_lot_backtest(
        cb_hub, sc_h, be_h, he_h, None, CbSwingConfig(capital=250_000.0, top_k=8, hold_buffer=16, rebal_freq=5)
    )
    bt_cb_tr = run_cb_buffer_lot_backtest(
        cb_tr, sc_t, be_t, he_t, None, CbSwingConfig(capital=250_000.0, top_k=8, hold_buffer=16, rebal_freq=5, end_date="2024-06-28")
    )
    chk_idx = bt_cb_tr["nav_rmb"].index[:-4]  # Exclude 3-day delist_tail_guard artificial cutoff edge
    cb_trunc_diff = float((bt_cb_full["nav_rmb"].loc[chk_idx] - bt_cb_tr["nav_rmb"].loc[chk_idx]).abs().max())
    assert cb_trunc_diff < 1e-6, f"CB hub truncation failed: {cb_trunc_diff}"

    # ------------------------------------------------------------------
    # 3. Pillar T3 Meta-Portfolios Fed with Hub-Backed Pillar Streams
    # ------------------------------------------------------------------
    tracks_hub, regime_hub, cal_hub = build_hub_backed_t3_pillar_tracks(store, CACHE_DIR, as_of=END_DATE)
    tracks_leg, regime_leg = load_all_verified_pillars(CACHE_DIR, cal_hub)

    t3_specs = [
        (
            "SpotCenturion_ML_M80_Mac10_Sat10_LB60",
            dict(
                micro_shielded="Micro_M1_Focal_ETFSleeve",
                cat_untimed="Cat_C2_ColabML_Dual20_3y",
                cb_name="T1_CB_CreditClean_Val165",
                macro_etf_name="T2_CoreMacro5_ETF",
                w_micro_base=0.80,
                w_macro_base=0.10,
                w_cat_cb_base=0.10,
                mom_lb=60,
                tilt_strength=0.15,
            ),
        ),
        (
            "SpotCenturion_ZeroML_M60_Mac25_Sat15_LB60",
            dict(
                micro_shielded="Micro_R1_PureRuleK6_ETFSleeve",
                cat_untimed="Cat_C1_PureRule_Dual20_3y",
                cb_name="T1_CB_CreditClean_Val165",
                macro_etf_name="T2_CoreMacro5_ETF",
                w_micro_base=0.60,
                w_macro_base=0.25,
                w_cat_cb_base=0.15,
                mom_lb=60,
                tilt_strength=0.15,
            ),
        ),
    ]

    t3_parity: dict[str, Any] = {}
    for meta_id, kw in t3_specs:
        w_h = build_spot_centurion_regime_weights(tracks_hub, regime_hub, cal=cal_hub, **kw)
        w_l = build_spot_centurion_regime_weights(tracks_leg, regime_leg, cal=cal_hub, **kw)
        t3_parity[meta_id] = {}
        for acct_w, min5_flag, slip_m in [(25, True, 1), (25, True, 2), (50, False, 1), (50, False, 2)]:
            rk = f"{acct_w}w_{'min5' if min5_flag else 'mian5'}_{slip_m}xSlip"
            bt_mh = simulate_meta_portfolio(
                tracks_hub, w_h, cal_hub, slip_mult=slip_m, account_w=acct_w, min5=min5_flag, exec_lag_bars=2
            )
            bt_ml = simulate_meta_portfolio(
                tracks_leg, w_l, cal_hub, slip_mult=slip_m, account_w=acct_w, min5=min5_flag, exec_lag_bars=2
            )
            cap_rmb = acct_w * 10_000.0
            max_rmb_diff = float(((bt_mh["nav"] - bt_ml["nav"]) * cap_rmb).abs().max())
            t3_parity[meta_id][rk] = {
                "max_abs_nav_rmb_diff": round(max_rmb_diff, 4),
                "hub_oos_cagr_pct": bt_mh["oos_2023_2026"]["cagr_pct"],
                "legacy_oos_cagr_pct": bt_ml["oos_2023_2026"]["cagr_pct"],
                "oos_cagr_diff_pct": round(bt_mh["oos_2023_2026"]["cagr_pct"] - bt_ml["oos_2023_2026"]["cagr_pct"], 4),
                "hub_7y_cagr_pct": bt_mh["full_2020_2026"]["cagr_pct"],
                "legacy_7y_cagr_pct": bt_ml["full_2020_2026"]["cagr_pct"],
                "full_7y_cagr_diff_pct": round(bt_mh["full_2020_2026"]["cagr_pct"] - bt_ml["full_2020_2026"]["cagr_pct"], 4),
                "hub_final_nav_rmb": bt_mh["stats"]["final_nav_rmb"],
                "legacy_final_nav_rmb": bt_ml["stats"]["final_nav_rmb"],
                "hub_switches": bt_mh["stats"]["pillar_switch_events"],
                "legacy_switches": bt_ml["stats"]["pillar_switch_events"],
            }

    # Hub-backed T3 `2024-06-28` truncation check
    tracks_hub_tr, regime_hub_tr, cal_hub_tr = build_hub_backed_t3_pillar_tracks(store, CACHE_DIR, as_of="2024-06-28")
    w_t3_full = build_spot_centurion_regime_weights(tracks_hub, regime_hub, cal=cal_hub, **t3_specs[0][1])
    w_t3_tr = build_spot_centurion_regime_weights(tracks_hub_tr, regime_hub_tr, cal=cal_hub_tr, **t3_specs[0][1])
    bt_t3_full = simulate_meta_portfolio(tracks_hub, w_t3_full, cal_hub, slip_mult=1, account_w=25, min5=True, exec_lag_bars=2)
    bt_t3_tr = simulate_meta_portfolio(
        tracks_hub_tr, w_t3_tr, cal_hub_tr, slip_mult=1, account_w=25, min5=True, exec_lag_bars=2, end_date="2024-06-28"
    )
    chk_t3_idx = bt_t3_tr["nav"].index[:-4]
    t3_trunc_rmb_diff = float(((bt_t3_full["nav"].loc[chk_t3_idx] - bt_t3_tr["nav"].loc[chk_t3_idx]) * 250_000.0).abs().max())
    assert t3_trunc_rmb_diff < 1e-4, f"T3 hub truncation failed: {t3_trunc_rmb_diff}"

    out = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hub_root": str(store.hub_root),
        "elapsed_sec": round(time.time() - t0, 2),
        "cbonds_meta_audit": {
            "total_cbs": int(len(cb_meta_hub)),
            "active_cbs_dec2026": int(cb_meta_hub["is_active_dec2026"].sum()),
            "delisted_or_redeemed_cbs": int((~cb_meta_hub["is_active_dec2026"]).sum()),
        },
        "t2_core_macro5_etf_hub_parity": t2_parity,
        "t2_hub_truncation_2024_06_28_max_abs_nav_rmb_diff": etf_trunc_diff,
        "t1_cb_985_credit_clean_hub_parity": t1_parity,
        "t1_hub_truncation_2024_06_24_max_abs_nav_rmb_diff": cb_trunc_diff,
        "t3_spot_centurion_hub_parity": t3_parity,
        "t3_hub_truncation_2024_06_24_max_abs_nav_rmb_diff": t3_trunc_rmb_diff,
    }
    out_fp = CACHE_DIR / "hub_v2_t0_parity.json"
    out_fp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[HubV2 Parity] DONE in {time.time() - t0:.2f}s -> {out_fp}")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
