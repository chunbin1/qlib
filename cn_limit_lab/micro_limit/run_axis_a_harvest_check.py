"""Fast (~20s) Axis A Part 2: Capacity-Safe Diversified (`K >= 6`, `amt_med20 >= 10M`) Pure-Rule
& Integer-Lot Rebalancing Harvest (`±20%` weekly winner-trim / pullback-topup) IS Selection.

Preserves the unconstrained `K=3` diagnostic from `axis_a_results.json` while selecting the
production Capacity-Safe Pure-Rule IS Champion (`K >= 6`, `amt_med20 >= 10M`, `Pos/ADV < 0.8%` on 50w)
strictly by IS (`2020-2022`) Sharpe-weighted score!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore", category=RuntimeWarning)


import sys
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from cn_limit_lab.micro_limit.micro_limit_engine import (
    AccountSimConfig,
    PortfolioSpec,
    build_eligibility_and_pools,
    build_pure_panel_factors,
    load_fast_market_store,
    precompute_daily_orders,
    run_account_lot_sim,
)
from cn_limit_lab.micro_limit.run_axis_a_rules import build_rule_family_signals, pack_row, print_table


def main() -> None:
    t0 = time.time()
    out_dir = Path(os.environ.get("MICRO_OUT_DIR", "~/.qlib/cn_limit_lab_cache/micro_limit")).expanduser()
    store = load_fast_market_store(None)
    facs = build_pure_panel_factors(store)
    base_cfg_25w = AccountSimConfig(capital=250_000.0, min_comm=5.0, sc_slip_rt_bps=30.0)

    # Test capacity-safe 10M and 20M universes (listed >= 1095d = 3y true micro-cap) across Bot400 & Bot800
    u_specs = [
        ("B400_all_10M", {"pool": "bot400", "boards": "all", "min_amt_med20": 1.0e7, "min_listed_days": 1095, "min_price": 2.0}),
        ("B800_all_10M", {"pool": "bot800", "boards": "all", "min_amt_med20": 1.0e7, "min_listed_days": 1095, "min_price": 2.0}),
        ("B400_mc_20M", {"pool": "bot400", "boards": "mc", "min_amt_med20": 2.0e7, "min_listed_days": 1095, "min_price": 2.0}),
        ("B800_mc_20M", {"pool": "bot800", "boards": "mc", "min_amt_med20": 2.0e7, "min_listed_days": 1095, "min_price": 2.0}),
    ]

    rows = []
    specs = {}
    for u_tag, u_cfg in u_specs:
        pd_u = build_eligibility_and_pools(
            store,
            min_listed_days=u_cfg["min_listed_days"],
            min_price=u_cfg["min_price"],
            min_amt_med20=u_cfg["min_amt_med20"],
            boards=u_cfg["boards"],
        )
        pm = pd_u[u_cfg["pool"]]
        hm = pd_u["hold_safe"]
        rsigs = build_rule_family_signals(store, facs, pm)
        for r_key in ("R4b_KongZone_PureSize", "R5_MineSweep_SizeAttnAccum", "R1_LowAttn_320016"):
            sc, el = rsigs[r_key]
            pre_o = precompute_daily_orders(sc, el)
            r_short = r_key.split("_")[0]
            for k_val in (6, 8, 10, 12, 15, 20):
                n_d = 1 if k_val <= 10 else 2
                for rh_band in (0.0, 0.20):
                    # Hysteresis Cascade
                    ps_c = PortfolioSpec(
                        mode="cascade", top_k=k_val, n_drop=n_d, hold_thresh=5, rank_keep_buffer=k_val * 3,
                        rebal_harvest_band=rh_band, rebal_harvest_freq=5,
                    )
                    nm_c = f"{u_tag}_{r_short}_Casc_K{k_val}_Buf{k_val*3}_Harv{int(rh_band*100)}"
                    bt_c = run_account_lot_sim(store, sc, el, hm, ps_c, base_cfg_25w, sc_pre_ord=pre_o)
                    rows.append(pack_row(nm_c, bt_c, {"u_cfg": u_cfg, "rule": r_key, "pspec": ps_c.__dict__}))
                    specs[nm_c] = (u_cfg, r_key, ps_c, sc, el, hm, pre_o)

                    # Weekly Periodic Buffer
                    if k_val in (10, 15, 20):
                        ps_b = PortfolioSpec(
                            mode="buffer", top_k=k_val, hold_buffer=k_val * 3, rebal_freq=5,
                            rebal_harvest_band=rh_band, rebal_harvest_freq=5,
                        )
                        nm_b = f"{u_tag}_{r_short}_PerBuf_K{k_val}_B{k_val*3}_R5_Harv{int(rh_band*100)}"
                        bt_b = run_account_lot_sim(store, sc, el, hm, ps_b, base_cfg_25w, sc_pre_ord=pre_o)
                        rows.append(pack_row(nm_b, bt_b, {"u_cfg": u_cfg, "rule": r_key, "pspec": ps_b.__dict__}))
                        specs[nm_b] = (u_cfg, r_key, ps_b, sc, el, hm, pre_o)

    print_table("Axis A Part 2: Capacity-Safe Diversified (K>=6, amt>=10M) Pure Rules + Rebalancing Harvest (Top 25 by IS)", sorted(rows, key=lambda x: -x["is_score"])[:25])

    best_cap_row = max(rows, key=lambda r: r["is_score"])
    u_cfg_w, r_key_w, ps_w, sc_w, el_w, hm_w, ord_w = specs[best_cap_row["name"]]
    print(f"\n[CAPACITY-SAFE PURE-RULE IS CHAMPION]: {best_cap_row['name']}")
    print(f"  IS={best_cap_row['is_cagr']:+.2f}% (Sh {best_cap_row['is_sh']:.2f}, MDD {best_cap_row['is_mdd']:.2f}%, Turn {best_cap_row['is_turn']:.1f}x) | OOS={best_cap_row['oos_cagr']:+.2f}% (Sh {best_cap_row['oos_sh']:.2f}, MDD {best_cap_row['oos_mdd']:.2f}%) | 7y={best_cap_row['full_cagr']:+.2f}%")

    # Stress matrix & 3x3 plateau for Capacity-Safe Pure-Rule IS Champion
    stress_rows = []
    for cap in (250_000.0, 500_000.0):
        for mc in (0.0, 5.0):
            for slip in (30.0, 60.0):
                lbl = f"{int(cap//10000)}w_{'mian5' if mc==0 else 'min5'}_slip{int(slip)}bps"
                bt_s = run_account_lot_sim(store, sc_w, el_w, hm_w, ps_w, AccountSimConfig(capital=cap, min_comm=mc, sc_slip_rt_bps=slip), sc_pre_ord=ord_w)
                stress_rows.append(pack_row(lbl, bt_s, {"capital": cap, "min_comm": mc, "slip_rt_bps": slip}))
    print_table(f"Stress Matrix for {best_cap_row['name']}", stress_rows, sort_by_is=False)

    k0 = ps_w.top_k
    k_grid = sorted(list({max(6, k0 - 2), k0, k0 + 2}))
    plateau_rows = []
    for kv in k_grid:
        for bm in (2, 3, 4):
            nd = 1 if kv <= 10 else 2
            if ps_w.mode == "cascade":
                psp = PortfolioSpec(mode="cascade", top_k=kv, n_drop=nd, hold_thresh=ps_w.hold_thresh, rank_keep_buffer=kv * bm, rebal_harvest_band=ps_w.rebal_harvest_band, rebal_harvest_freq=5)
            else:
                psp = PortfolioSpec(mode="buffer", top_k=kv, hold_buffer=kv * bm, rebal_freq=ps_w.rebal_freq, rebal_harvest_band=ps_w.rebal_harvest_band, rebal_harvest_freq=5)
            bt_p = run_account_lot_sim(store, sc_w, el_w, hm_w, psp, base_cfg_25w, sc_pre_ord=ord_w)
            plateau_rows.append(pack_row(f"Plateau_K{kv}_BufMult{bm}", bt_p, {"top_k": kv, "buf_mult": bm}))
    print_table(f"3x3 Plateau for {best_cap_row['name']}", plateau_rows, sort_by_is=False)

    # Update axis_a_results.json cleanly (keeping unconstrained_k3_diagnostic + setting capacity_safe is_champion)
    ax_a_path = out_dir / "axis_a_results.json"
    ax_a = json.loads(ax_a_path.read_text(encoding="utf-8"))
    ax_a["unconstrained_k3_is_diagnostic"] = ax_a["is_champion"]
    ax_a["is_champion"] = {
        "name": best_cap_row["name"],
        "rule": r_key_w,
        "universe_cfg": u_cfg_w,
        "pspec": ps_w.__dict__,
        "spike_harvest": False,
        "metrics_25w_min5_30bps": best_cap_row,
    }
    ax_a["capacity_safe_top25"] = sorted(rows, key=lambda x: -x["is_score"])[:25]
    ax_a["capacity_safe_stress_matrix"] = stress_rows
    ax_a["capacity_safe_plateau_3x3"] = plateau_rows
    ax_a_path.write_text(json.dumps(ax_a, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Axis-A2] Updated {ax_a_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
