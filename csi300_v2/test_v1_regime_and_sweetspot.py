"""Follow-up experiment (strictly reusing audited backtest_dual_track.py engine, zero OOS tuning):

1. Baseline v1 + Track B Regime Overlay (`trend_breadth_step` & `trend_vol_light`, 0% & 2% cash)
   - v1_rank50 Top50/Drop5/h1, Top20/Drop2/h5, CVXPY(ind±5%, λ=1.0)
   - Side-by-side vs Baseline v1 (100% invested) and Track B Pure V2 / Hybrid CVXPY + trend_breadth_step
   - Full stress tests (Close+0bp, Close+5bp, Close+10bp 2x, NextOpen+5bp, 50万 & 100万 Open+5bp)
2. Sweet-Spot CVXPY Check (`v2_hybrid_50_50` and `v1_rank50`):
   - Grid: λ ∈ {0.3, 0.5, 1.0} × ind_cap ∈ {0.05, 0.10}
   - Strictly IS-only selection on 2020–2022 (at realistic 5bp slip), then OOS 2023–2026 & 2025 evaluation
     under 0bp, 5bp, 10bp (2x slip), NextOpen+5bp, plus Track B trend_breadth_step (2% cash).

Outputs:
  - outputs/csi300_v2/v1_regime_followup.json
  - outputs/csi300_v2/v1_regime_followup.md
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest_dual_track import (
    CVXPYConfig,
    ExecutionConfig,
    IS_END_DATE,
    OUTPUT_DIR,
    TopKConfig,
    V2_CACHE_DIR,
    build_v2_ensembles,
    compute_regime_exposures,
    cs_rank_pct,
    load_market_data,
    load_v1_baseline_signals,
    run_simulation,
    signal_series_to_matrix,
)

OUT_JSON = OUTPUT_DIR / "v1_regime_followup.json"
OUT_MD = OUTPUT_DIR / "v1_regime_followup.md"


def _fmt_pct(val: float | None, signed: bool = True, decimals: int = 1) -> str:
    if val is None or not isinstance(val, (int, float)) or not math.isfinite(val):
        return "—"
    return f"{val * 100.0:{'+' if signed else ''}.{decimals}f}%"


def _fmt_num(val: float | None, decimals: int = 2) -> str:
    if val is None or not isinstance(val, (int, float)) or not math.isfinite(val):
        return "—"
    return f"{val:.{decimals}f}"


def _md_table(headers: list[str], rows: list[list[str]], align: list[str] | None = None) -> str:
    if align is None:
        align = [":---"] + ["---:"] * (len(headers) - 1)
    def _c(x: str) -> str:
        return str(x).replace("|", "/")
    out = [
        "| " + " | ".join(_c(h) for h in headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for r in rows:
        out.append("| " + " | ".join(_c(v) for v in r) + " |")
    return "\n".join(out)


def main() -> None:
    t0 = time.time()
    print("[Followup] Loading market data & signals (reusing audited backtest_dual_track.py)...", flush=True)
    market = load_market_data(
        v2_dataset_path=V2_CACHE_DIR / "csi300_v2_dataset.parquet",
        bench_regime_path=V2_CACHE_DIR / "benchmark_regime.parquet",
    )
    regimes = compute_regime_exposures(market.bench_regime)
    v1_sigs = load_v1_baseline_signals()
    ic_label = market.labels.get("y_5d_neut", market.labels["y_5d"])
    v2_sigs, _ = build_v2_ensembles(
        V2_CACHE_DIR / "pred_gbdt_oof.parquet",
        V2_CACHE_DIR / "pred_deep_oof.parquet",
        label_5d=ic_label,
    )

    hybrid_common = v1_sigs["v1_rank50"].index.intersection(v2_sigs["v2_eq_rank"].index)
    v2_hybrid = 0.5 * cs_rank_pct(v1_sigs["v1_rank50"].loc[hybrid_common]) + 0.5 * cs_rank_pct(
        v2_sigs["v2_eq_rank"].loc[hybrid_common]
    )

    sig_mats = {
        "v1_rank50": signal_series_to_matrix(v1_sigs["v1_rank50"], market),
        "v2_eq_rank": signal_series_to_matrix(v2_sigs["v2_eq_rank"], market),
        "v2_hybrid_50_50": signal_series_to_matrix(v2_hybrid, market),
    }

    _base_exec = ExecutionConfig(
        start_date="2020-01-02",
        end_date="2026-11-26",
        initial_cash=100_000_000.0,
        deal_price="close",
        open_cost=0.00011,
        close_cost=0.00061,
        slippage_bps=0.0,
        lot_mode="none",
        cash_yield_annual=0.0,
        forbid_all_limit=False,
        risk_degree=0.98,
    )

    # ==================================================================
    # Part 1: Baseline v1 + Track B Regime Overlay vs 100% v1 & Track B V2
    # ==================================================================
    print("\n[Part 1] Running Baseline v1 + Track B Regime Overlays...", flush=True)
    part1_runs: dict[str, dict[str, Any]] = {}

    p1_specs: list[tuple[str, str, str, TopKConfig | CVXPYConfig, str | None, float]] = [
        # 100% invested references
        ("v1_top50_h1_full", "Baseline v1 Top50/Drop5/h1 (100%)", "v1_rank50", TopKConfig(topk=50, n_drop=5, hold_thresh=1, rebalance_period=1), None, 0.0),
        ("v1_top20_h5_full", "Baseline v1 Top20/Drop2/h5 (100%)", "v1_rank50", TopKConfig(topk=20, n_drop=2, hold_thresh=5, rebalance_period=1), None, 0.0),
        ("v1_cvxpy_lam1_full", "Baseline v1 CVXPY(±5%, λ=1.0) (100%)", "v1_rank50", CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=1.0, gamma=6.0), None, 0.0),
        # v1 + trend_breadth_step (0% & 2% cash)
        ("v1_top50_h1_step_cy0", "v1 Top50/h1 + trend_breadth_step (0%)", "v1_rank50", TopKConfig(topk=50, n_drop=5, hold_thresh=1, rebalance_period=1), "trend_breadth_step", 0.0),
        ("v1_top50_h1_step_cy2", "v1 Top50/h1 + trend_breadth_step (2%)", "v1_rank50", TopKConfig(topk=50, n_drop=5, hold_thresh=1, rebalance_period=1), "trend_breadth_step", 0.02),
        ("v1_top20_h5_step_cy0", "v1 Top20/h5 + trend_breadth_step (0%)", "v1_rank50", TopKConfig(topk=20, n_drop=2, hold_thresh=5, rebalance_period=1), "trend_breadth_step", 0.0),
        ("v1_top20_h5_step_cy2", "v1 Top20/h5 + trend_breadth_step (2%)", "v1_rank50", TopKConfig(topk=20, n_drop=2, hold_thresh=5, rebalance_period=1), "trend_breadth_step", 0.02),
        ("v1_cvxpy_step_cy0", "v1 CVXPY(±5%,λ=1) + trend_breadth_step (0%)", "v1_rank50", CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=1.0, gamma=6.0), "trend_breadth_step", 0.0),
        ("v1_cvxpy_step_cy2", "v1 CVXPY(±5%,λ=1) + trend_breadth_step (2%)", "v1_rank50", CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=1.0, gamma=6.0), "trend_breadth_step", 0.02),
        # v1 + trend_vol_light (0% & 2% cash)
        ("v1_top50_h1_vol_cy0", "v1 Top50/h1 + trend_vol_light (0%)", "v1_rank50", TopKConfig(topk=50, n_drop=5, hold_thresh=1, rebalance_period=1), "trend_vol_light", 0.0),
        ("v1_top50_h1_vol_cy2", "v1 Top50/h1 + trend_vol_light (2%)", "v1_rank50", TopKConfig(topk=50, n_drop=5, hold_thresh=1, rebalance_period=1), "trend_vol_light", 0.02),
        ("v1_top20_h5_vol_cy0", "v1 Top20/h5 + trend_vol_light (0%)", "v1_rank50", TopKConfig(topk=20, n_drop=2, hold_thresh=5, rebalance_period=1), "trend_vol_light", 0.0),
        ("v1_top20_h5_vol_cy2", "v1 Top20/h5 + trend_vol_light (2%)", "v1_rank50", TopKConfig(topk=20, n_drop=2, hold_thresh=5, rebalance_period=1), "trend_vol_light", 0.02),
        ("v1_cvxpy_vol_cy0", "v1 CVXPY(±5%,λ=1) + trend_vol_light (0%)", "v1_rank50", CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=1.0, gamma=6.0), "trend_vol_light", 0.0),
        ("v1_cvxpy_vol_cy2", "v1 CVXPY(±5%,λ=1) + trend_vol_light (2%)", "v1_rank50", CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=1.0, gamma=6.0), "trend_vol_light", 0.02),
        # V2 & Hybrid Track B references for exact side-by-side comparison
        ("v2_cvxpy_step_cy0", "Pure V2 CVXPY(±5%,λ=1) + trend_breadth_step (0%)", "v2_eq_rank", CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=1.0, gamma=6.0), "trend_breadth_step", 0.0),
        ("v2_cvxpy_step_cy2", "Pure V2 CVXPY(±5%,λ=1) + trend_breadth_step (2%)", "v2_eq_rank", CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=1.0, gamma=6.0), "trend_breadth_step", 0.02),
        ("hyb_cvxpy_step_cy2", "Hybrid50/50 CVXPY(±5%,λ=1) + trend_breadth_step (2%)", "v2_hybrid_50_50", CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=1.0, gamma=6.0), "trend_breadth_step", 0.02),
    ]

    for key, label, skey, ctor, rname, cy in p1_specs:
        ec = ExecutionConfig(
            start_date="2020-01-02",
            end_date="2026-11-26",
            open_cost=0.00011,
            close_cost=0.00061,
            slippage_bps=0.0,
            lot_mode="none",
            cash_yield_annual=cy,
            forbid_all_limit=False,
            risk_degree=0.98,
        )
        reg_arr = regimes[rname][0] if rname is not None else None
        res = run_simulation(label, market, sig_mats[skey], ctor, ec, regime_exposure=reg_arr)
        part1_runs[key] = {
            "label": label,
            "signal": skey,
            "regime": rname,
            "cash_yield": cy,
            "ctor": asdict(ctor),
            "windows": res.metrics_by_window,
        }
        m23 = res.metrics_by_window["2023-2026"]
        m20 = res.metrics_by_window["2020-2026"]
        m25 = res.metrics_by_window["2025"]
        print(
            f"  {key:<24s} | 23-26: ret={m23['tot_ret']*100:+6.1f}% ex={m23['ann_excess']*100:+5.1f}% sh={m23['sharpe']:.2f} "
            f"mdd={m23['mdd']*100:+5.1f}% cal={m23['calmar']:.2f} to={m23['turnover_daily_2way']*100:4.1f}% | "
            f"20-26: ret={m20['tot_ret']*100:+6.1f}% mdd={m20['mdd']*100:+5.1f}% | 25ex={m25['ann_excess']*100:+5.1f}%",
            flush=True,
        )

    # Mandatory stress tests for Part 1 key strategies
    print("\n[Part 1 Stress] Running 6 stress scenarios on v1 + regime vs Pure V2 + regime...", flush=True)
    p1_stress_scenarios = [
        ("close_0bp", {"deal_price": "close", "slippage_bps": 0.0, "lot_mode": "none", "initial_cash": 100_000_000.0}),
        ("close_5bp", {"deal_price": "close", "slippage_bps": 5.0, "lot_mode": "none", "initial_cash": 100_000_000.0}),
        ("close_10bp_2x", {"deal_price": "close", "slippage_bps": 10.0, "lot_mode": "none", "initial_cash": 100_000_000.0}),
        ("open_5bp", {"deal_price": "open", "slippage_bps": 5.0, "lot_mode": "none", "initial_cash": 100_000_000.0}),
        ("lot_50w_open_5bp", {"deal_price": "open", "slippage_bps": 5.0, "lot_mode": "real_100", "initial_cash": 500_000.0}),
        ("lot_100w_open_5bp", {"deal_price": "open", "slippage_bps": 5.0, "lot_mode": "real_100", "initial_cash": 1_000_000.0}),
    ]
    p1_stress_targets = [
        ("v1_top50_h1_full", "Baseline v1 Top50/h1 (100%)", "v1_rank50", TopKConfig(topk=50, n_drop=5, hold_thresh=1, rebalance_period=1), None, 0.0),
        ("v1_top50_h1_step_cy2", "v1 Top50/h1 + trend_breadth_step (2%)", "v1_rank50", TopKConfig(topk=50, n_drop=5, hold_thresh=1, rebalance_period=1), "trend_breadth_step", 0.02),
        ("v1_top20_h5_step_cy2", "v1 Top20/h5 + trend_breadth_step (2%)", "v1_rank50", TopKConfig(topk=20, n_drop=2, hold_thresh=5, rebalance_period=1), "trend_breadth_step", 0.02),
        ("v1_cvxpy_step_cy2", "v1 CVXPY(±5%,λ=1) + trend_breadth_step (2%)", "v1_rank50", CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=1.0, gamma=6.0), "trend_breadth_step", 0.02),
        ("v2_cvxpy_step_cy2", "Pure V2 CVXPY(±5%,λ=1) + trend_breadth_step (2%)", "v2_eq_rank", CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=1.0, gamma=6.0), "trend_breadth_step", 0.02),
    ]
    p1_stress: dict[str, dict[str, Any]] = {}
    for cid, clabel, skey, ctor, rname, cy in p1_stress_targets:
        p1_stress[cid] = {"label": clabel, "scenarios": {}}
        reg_arr = regimes[rname][0] if rname is not None else None
        for sname, skw in p1_stress_scenarios:
            ec = ExecutionConfig(
                start_date="2020-01-02",
                end_date="2026-11-26",
                open_cost=0.00011,
                close_cost=0.00061,
                cash_yield_annual=cy,
                forbid_all_limit=False,
                risk_degree=0.98,
                **skw,
            )
            res = run_simulation(f"{clabel} [{sname}]", market, sig_mats[skey], ctor, ec, regime_exposure=reg_arr)
            p1_stress[cid]["scenarios"][sname] = {"exec": asdict(ec), "windows": res.metrics_by_window}
            m23 = res.metrics_by_window["2023-2026"]
            print(
                f"  [stress] {cid:<22s} | {sname:<17s} | 23-26: ret={m23['tot_ret']*100:+6.1f}% sh={m23['sharpe']:.2f} "
                f"mdd={m23['mdd']*100:+5.1f}% cal={m23['calmar']:.2f} to={m23['turnover_daily_2way']*100:4.1f}%",
                flush=True,
            )

    # ==================================================================
    # Part 2: Sweet-Spot CVXPY Check (IS-only selection on 2020-2022!)
    # ==================================================================
    print("\n[Part 2] Running Sweet-Spot CVXPY Grid (IS 2020-2022 selection -> OOS 2023-2026 eval)...", flush=True)
    lam_grid = (0.3, 0.5, 1.0)
    cap_grid = (0.05, 0.10)
    gamma = 6.0

    part2_grid: dict[str, dict[str, Any]] = {}
    for skey in ("v2_hybrid_50_50", "v1_rank50"):
        is_rows: list[dict[str, Any]] = []
        best_pair = (1.0, 0.05)
        best_is_ir = -1e9

        # Step 2a: Select strictly on 2020-2022 IS at realistic 5bp slip
        is_exec = ExecutionConfig(start_date="2020-01-02", end_date=IS_END_DATE, deal_price="close", slippage_bps=5.0)
        for lam in lam_grid:
            for ind_cap in cap_grid:
                ctor = CVXPYConfig(max_weight=0.05, ind_active_cap=ind_cap, lam=lam, gamma=gamma)
                res_is = run_simulation(f"{skey}_is_l{lam}_c{ind_cap}", market, sig_mats[skey], ctor, is_exec)
                m_is = res_is.metrics_by_window["2020-2022"]
                ir_is = float(m_is["ir"])
                if ir_is > best_is_ir:
                    best_is_ir = ir_is
                    best_pair = (lam, ind_cap)
                is_rows.append(
                    {
                        "lam": lam,
                        "ind_cap": ind_cap,
                        "is_ir_5bp": round(ir_is, 4),
                        "is_ann_ex_5bp": round(float(m_is["ann_excess"]), 4),
                        "is_sharpe_5bp": round(float(m_is["sharpe"]), 4),
                        "is_mdd_5bp": round(float(m_is["mdd"]), 4),
                        "is_to_2way": round(float(m_is["turnover_daily_2way"]), 4),
                        "is_n_eff": round(float(m_is["avg_n_eff"]), 2),
                    }
                )

        print(f"  -> [{skey}] Strictly IS-selected sweet spot (2020-2022, 5bp slip): λ*={best_pair[0]}, ind_cap*={best_pair[1]} (IS IR={best_is_ir:.3f})", flush=True)

        # Step 2b: Evaluate full grid transparently on 2020-2026 & 2023-2026 across 0bp, 5bp, 10bp (2x), Open+5bp
        grid_evals: list[dict[str, Any]] = []
        for lam in lam_grid:
            for ind_cap in cap_grid:
                ctor = CVXPYConfig(max_weight=0.05, ind_active_cap=ind_cap, lam=lam, gamma=gamma)
                scen_out: dict[str, Any] = {}
                for sname, skw in [
                    ("close_0bp", {"deal_price": "close", "slippage_bps": 0.0}),
                    ("close_5bp", {"deal_price": "close", "slippage_bps": 5.0}),
                    ("close_10bp_2x", {"deal_price": "close", "slippage_bps": 10.0}),
                    ("open_5bp", {"deal_price": "open", "slippage_bps": 5.0}),
                ]:
                    ec = ExecutionConfig(start_date="2020-01-02", end_date="2026-11-26", **skw)
                    res = run_simulation(f"{skey}_l{lam}_c{ind_cap}_{sname}", market, sig_mats[skey], ctor, ec)
                    scen_out[sname] = {
                        "2020-2022": res.metrics_by_window["2020-2022"],
                        "2023-2026": res.metrics_by_window["2023-2026"],
                        "2020-2026": res.metrics_by_window["2020-2026"],
                        "2025": res.metrics_by_window["2025"],
                    }
                # Also run Track B trend_breadth_step (2% cash) for IS-selected winner (and λ=0.5, ±5% reference)
                tb_step_out: dict[str, Any] | None = None
                if (lam, ind_cap) == best_pair or (lam == 0.5 and ind_cap == 0.05):
                    tb_step_out = {}
                    for sname, skw in [
                        ("close_0bp", {"deal_price": "close", "slippage_bps": 0.0}),
                        ("close_5bp", {"deal_price": "close", "slippage_bps": 5.0}),
                        ("close_10bp_2x", {"deal_price": "close", "slippage_bps": 10.0}),
                        ("open_5bp", {"deal_price": "open", "slippage_bps": 5.0}),
                    ]:
                        ec = ExecutionConfig(start_date="2020-01-02", end_date="2026-11-26", cash_yield_annual=0.02, **skw)
                        res_b = run_simulation(f"{skey}_l{lam}_c{ind_cap}_step_{sname}", market, sig_mats[skey], ctor, ec, regime_exposure=regimes["trend_breadth_step"][0])
                        tb_step_out[sname] = {
                            "2023-2026": res_b.metrics_by_window["2023-2026"],
                            "2020-2026": res_b.metrics_by_window["2020-2026"],
                            "2025": res_b.metrics_by_window["2025"],
                        }

                is_sel = (lam, ind_cap) == best_pair
                m5 = scen_out["close_5bp"]["2023-2026"]
                m10 = scen_out["close_10bp_2x"]["2023-2026"]
                m25_5 = scen_out["close_5bp"]["2025"]
                print(
                    f"  [grid] {skey:<16s} λ={lam:.1f} cap=±{int(ind_cap*100):2d}% {'★IS' if is_sel else '   '} | "
                    f"5bp 23-26: ret={m5['tot_ret']*100:+6.1f}% ex={m5['ann_excess']*100:+5.1f}% ir={m5['ir']:.2f} mdd={m5['mdd']*100:+5.1f}% to={m5['turnover_daily_2way']*100:4.1f}% | "
                    f"10bp: ret={m10['tot_ret']*100:+6.1f}% ir={m10['ir']:.2f} | 25ex(5bp)={m25_5['ann_excess']*100:+5.1f}%",
                    flush=True,
                )
                grid_evals.append(
                    {
                        "lam": lam,
                        "ind_cap": ind_cap,
                        "selected_on_is": is_sel,
                        "track_a": scen_out,
                        "track_b_step_cy2": tb_step_out,
                    }
                )

        part2_grid[skey] = {
            "is_selected": {"lam": best_pair[0], "ind_cap": best_pair[1], "is_ir_5bp": round(best_is_ir, 4)},
            "is_selection_table": is_rows,
            "grid_evaluations": grid_evals,
        }

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "engine": "csi300_v2/backtest_dual_track.py (audited Stage 3, 32/32 pytest pass)",
        "part1_v1_regime": part1_runs,
        "part1_stress": p1_stress,
        "part2_sweetspot_cvxpy": part2_grid,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    # ==================================================================
    # Generate Markdown Summary Report
    # ==================================================================
    md: list[str] = []
    md.append("# CSI 300 V2 Follow-Up Experiment: Baseline v1 + Regime Overlay & CVXPY Sweet Spot")
    md.append("")
    md.append(
        f"> Generated at `{payload['generated_at_utc']}` | Runtime: `{payload['elapsed_sec']}s` | "
        f"Engine: `backtest_dual_track.py` (strictly causal T-1 -> T+1, zero OOS tuning)"
    )
    md.append("")

    md.append("## 1. Baseline v1 + Track B Regime Overlay (`trend_breadth_step` & `trend_vol_light`)")
    md.append("")
    p1_rows = []
    for _k, item in part1_runs.items():
        m23 = item["windows"]["2023-2026"]
        m20 = item["windows"]["2020-2026"]
        m25 = item["windows"]["2025"]
        p1_rows.append([
            item["label"],
            _fmt_pct(m23["tot_ret"]),
            _fmt_pct(m23["ann_excess"]),
            _fmt_num(m23["sharpe"]),
            _fmt_num(m23["ir"]),
            _fmt_pct(m23["mdd"]),
            _fmt_num(m23["calmar"]),
            _fmt_pct(m23["turnover_daily_2way"], False),
            _fmt_pct(m20["tot_ret"]),
            _fmt_pct(m20["mdd"]),
            _fmt_pct(m25["ann_excess"]),
        ])
    md.append(_md_table(
        ["Strategy (Close, 0bp slip)", "23-26 Ret", "23-26 AnnEx", "Sharpe", "IR", "23-26 MDD", "Calmar", "2-Way TO", "20-26 Ret", "20-26 MDD", "2025 AnnEx"],
        p1_rows,
    ))
    md.append("")

    md.append("### 1.1 Mandatory Stress Tests (2023–2026 OOS: Close 0/5/10bp, Open+5bp, 50万/100万 Whole-Lot Open+5bp)")
    md.append("")
    s_labels = [
        ("close_0bp", "Close 0bp"),
        ("close_5bp", "Close +5bp"),
        ("close_10bp_2x", "Close +10bp (2×)"),
        ("open_5bp", "Open +5bp"),
        ("lot_50w_open_5bp", "50万 Open+5bp"),
        ("lot_100w_open_5bp", "100万 Open+5bp"),
    ]
    for _cid, cdata in p1_stress.items():
        md.append(f"**{cdata['label']}**")
        md.append("")
        srows = []
        for skey, slbl in s_labels:
            m23 = cdata["scenarios"][skey]["windows"]["2023-2026"]
            m20 = cdata["scenarios"][skey]["windows"]["2020-2026"]
            m25 = cdata["scenarios"][skey]["windows"]["2025"]
            srows.append([
                slbl,
                _fmt_pct(m23["tot_ret"]),
                _fmt_pct(m23["ann_excess"]),
                _fmt_num(m23["sharpe"]),
                _fmt_num(m23["ir"]),
                _fmt_pct(m23["mdd"]),
                _fmt_num(m23["calmar"]),
                _fmt_pct(m23["turnover_daily_2way"], False),
                _fmt_pct(m25["ann_excess"]),
                _fmt_pct(m20["tot_ret"]),
            ])
        md.append(_md_table(
            ["Scenario", "23-26 Ret", "23-26 AnnEx", "Sharpe", "IR", "MDD", "Calmar", "2-Way TO", "2025 AnnEx", "20-26 Ret"],
            srows,
        ))
        md.append("")

    md.append("## 2. Sweet-Spot CVXPY Check (`λ ∈ {0.3, 0.5, 1.0}`, `ind_cap ∈ {±5%, ±10%}`)")
    md.append("")
    md.append("Selection rule: maximize **2020–2022 IS IR** at realistic `5bp` slip (OOS 2023–2026 untouched; full grid shown transparently for sensitivity).")
    md.append("")

    for skey, sdata in part2_grid.items():
        sel = sdata["is_selected"]
        md.append(f"### 2.{1 if skey == 'v2_hybrid_50_50' else 2} Signal: `{skey}` (IS-Selected Winner: `λ*={sel['lam']}, ind_cap*=±{int(sel['ind_cap']*100)}%`, IS IR=`{sel['is_ir_5bp']}`)")
        md.append("")
        grows = []
        for g in sdata["grid_evaluations"]:
            tag = " ★IS" if g["selected_on_is"] else ""
            m_is = g["track_a"]["close_5bp"]["2020-2022"]
            m0 = g["track_a"]["close_0bp"]["2023-2026"]
            m5 = g["track_a"]["close_5bp"]["2023-2026"]
            m10 = g["track_a"]["close_10bp_2x"]["2023-2026"]
            mo5 = g["track_a"]["open_5bp"]["2023-2026"]
            m25_5 = g["track_a"]["close_5bp"]["2025"]
            grows.append([
                f"λ={g['lam']:.1f}, ±{int(g['ind_cap']*100)}%{tag}",
                _fmt_num(m_is["ir"]),
                _fmt_pct(m5["turnover_daily_2way"], False),
                _fmt_pct(m0["tot_ret"]),
                f"{_fmt_pct(m5['tot_ret'])} / {_fmt_num(m5['ir'])}",
                f"{_fmt_pct(m10['tot_ret'])} / {_fmt_num(m10['ir'])}",
                f"{_fmt_pct(mo5['tot_ret'])} / {_fmt_num(mo5['ir'])}",
                _fmt_pct(m5["mdd"]),
                _fmt_pct(m25_5["ann_excess"]),
            ])
        md.append(_md_table(
            ["Config", "IS IR (5bp)", "2-Way TO", "0bp Ret", "5bp Ret / IR", "10bp(2×) Ret / IR", "Open+5bp Ret / IR", "5bp MDD", "2025 AnnEx (5bp)"],
            grows,
        ))
        md.append("")

        # Track B step(2%) table for IS winner / λ=0.5
        tb_rows = []
        for g in sdata["grid_evaluations"]:
            if not g.get("track_b_step_cy2"):
                continue
            tag = " ★IS" if g["selected_on_is"] else ""
            for sname, slbl in [("close_0bp", "Close 0bp"), ("close_5bp", "Close +5bp"), ("close_10bp_2x", "Close +10bp (2×)"), ("open_5bp", "Open +5bp")]:
                m23 = g["track_b_step_cy2"][sname]["2023-2026"]
                m20 = g["track_b_step_cy2"][sname]["2020-2026"]
                m25 = g["track_b_step_cy2"][sname]["2025"]
                tb_rows.append([
                    f"λ={g['lam']:.1f}, ±{int(g['ind_cap']*100)}%{tag} · {slbl}",
                    _fmt_pct(m23["tot_ret"]),
                    _fmt_num(m23["sharpe"]),
                    _fmt_pct(m23["mdd"]),
                    _fmt_num(m23["calmar"]),
                    _fmt_pct(m23["turnover_daily_2way"], False),
                    _fmt_pct(m25["ann_excess"]),
                    _fmt_pct(m20["tot_ret"]),
                ])
        if tb_rows:
            md.append(f"**Track B (`trend_breadth_step`, 2% cash) on `{skey}` Sweet-Spot CVXPY:**")
            md.append("")
            md.append(_md_table(
                ["Config · Scenario", "23-26 Ret", "Sharpe", "MDD", "Calmar", "2-Way TO", "2025 AnnEx", "20-26 Ret"],
                tb_rows,
            ))
            md.append("")

    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"\n[Followup] Wrote {OUT_JSON} and {OUT_MD} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
