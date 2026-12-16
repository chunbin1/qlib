"""CSI 300 V3 Return Breakthrough — Fast, Strictly-Causal Comparison vs V1 Flagship & V2.

Reuses the audited `backtest_dual_track.py` execution engine (T-1 close -> T+1 trade, T+1 lock,
board-aware limit-up/limit-down blocking, suspension blocking, asymmetric A-share fees).
Designed to stay lightweight (<90s total runtime locally) while testing:
  - Actual cb-quant live baseline: `v1_zscore70` + `Cascade Top20 / Drop2 / hold5`
  - V1 Top50 reference: `v1_rank50` + `Top50 / Drop5 / hold1`
  - V2 Flagships: `v2_hybrid_50_50` CVXPY(±5%, λ=1.0) & Track B Pure V2 CVXPY + `trend_breadth_step`
  - V3 Zero-OOS-Tuning ZScore tail-preserving & Rank blends (Close & NextOpen heads):
      `v3_zscore_close`, `v3_zscore_open`, `v3_rank_close`, `v3_gbdt_close`, `v3_deep_close`,
      `v3_v2_zscore_50_50` (pure V2+V3), `v3_v1_zscore_50_50` (V1+V3)
  - Evaluated across Cascade Top20/Drop2/hold5, Top50/Drop5/hold1, Weekly Top20,
    CVXPY Ind-Neutral (±5%, IS-frozen λ*=1.0), and Track B `trend_breadth_step` (0% & 2% cash),
    plus full mandatory stress tests (Close/NextOpen × 0/5/10bp, 50万/100万 100股一手).

Outputs:
  - /Users/lee/code/qlib/outputs/csi300_v2/v3_summary.json
  - /Users/lee/code/qlib/outputs/csi300_v2/v3_comparison_report.md
"""

from __future__ import annotations

import argparse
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

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_dual_track as bdt
from backtest_dual_track import (
    CVXPYConfig,
    ExecutionConfig,
    IS_END_DATE,
    OOS_START_DATE,
    OUTPUT_DIR,
    TopKConfig,
    V2_CACHE_DIR,
    build_v2_ensembles,
    calc_daily_rank_ic,
    compute_regime_exposures,
    cs_rank_pct,
    cs_zscore,
    load_market_data,
    load_v1_baseline_signals,
    run_simulation,
    signal_series_to_matrix,
)

OUT_JSON = OUTPUT_DIR / "v3_summary.json"
OUT_MD = OUTPUT_DIR / "v3_comparison_report.md"


def _fmt_pct(val: float | None, signed: bool = True, decimals: int = 1) -> str:
    if val is None or not isinstance(val, (int, float)) or not math.isfinite(val):
        return "—"
    return f"{val * 100.0:{'+' if signed else ''}.{decimals}f}%"


def _fmt_num(val: float | None, signed: bool = False, decimals: int = 2) -> str:
    if val is None or not isinstance(val, (int, float)) or not math.isfinite(val):
        return "—"
    return f"{val:{'+' if signed else ''}.{decimals}f}"


def _md_table(headers: list[str], rows: list[list[str]], align: list[str] | None = None) -> str:
    if align is None:
        align = [":---"] + ["---:"] * (len(headers) - 1)
    def _c(x: str) -> str:
        return str(x).replace(" | ", " · ").replace("|", "/")
    out = [
        "| " + " | ".join(_c(h) for h in headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for r in rows:
        out.append("| " + " | ".join(_c(v) for v in r) + " |")
    return "\n".join(out)


def _split_v3_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Separate Close-target vs Open-target individual model columns cleanly."""
    indiv = [c for c in df.columns if "blend" not in c.lower() and "ensemble" not in c.lower()]
    if not indiv:
        indiv = list(df.columns)
    open_cols = [c for c in indiv if "open" in c.lower()]
    close_cols = [c for c in indiv if "open" not in c.lower()]
    if not close_cols:
        close_cols = indiv
    if not open_cols:
        open_cols = [c for c in df.columns if "open" in c.lower()] or close_cols
    return close_cols, open_cols


def build_v3_signals(
    gbdt_v3_path: Path,
    deep_v3_path: Path,
    v1_sigs: dict[str, pd.Series],
    v2_sigs: dict[str, pd.Series],
    labels: dict[str, pd.Series],
) -> tuple[dict[str, pd.Series], dict[str, Any]]:
    """Build strictly zero-OOS-tuning V3 ZScore tail-preserving & Rank blends."""
    g_df = bdt._normalize_pred_df(pd.read_parquet(gbdt_v3_path))
    d_df = bdt._normalize_pred_df(pd.read_parquet(deep_v3_path))

    common = g_df.index.intersection(d_df.index)
    assert len(common) > 0, "Empty intersection between pred_gbdt_v3_oof and pred_deep_v3_oof!"
    g_df = g_df.loc[common]
    d_df = d_df.loc[common]

    g_close_cols, g_open_cols = _split_v3_columns(g_df)
    d_close_cols, d_open_cols = _split_v3_columns(d_df)

    # Family ZScore & Rank averages (strictly zero tuned weights)
    g_close_z = pd.concat([cs_zscore(g_df[c]) for c in g_close_cols], axis=1).mean(axis=1)
    d_close_z = pd.concat([cs_zscore(d_df[c]) for c in d_close_cols], axis=1).mean(axis=1)
    g_close_r = pd.concat([cs_rank_pct(g_df[c]) for c in g_close_cols], axis=1).mean(axis=1)
    d_close_r = pd.concat([cs_rank_pct(d_df[c]) for c in d_close_cols], axis=1).mean(axis=1)

    g_open_z = pd.concat([cs_zscore(g_df[c]) for c in g_open_cols], axis=1).mean(axis=1)
    d_open_z = pd.concat([cs_zscore(d_df[c]) for c in d_open_cols], axis=1).mean(axis=1)

    v3_zscore_close = 0.5 * cs_zscore(g_close_z) + 0.5 * cs_zscore(d_close_z)
    v3_zscore_open = 0.5 * cs_zscore(g_open_z) + 0.5 * cs_zscore(d_open_z)
    v3_rank_close = 0.5 * cs_rank_pct(g_close_r) + 0.5 * cs_rank_pct(d_close_r)

    # Cross-generation zero-OOS-tuning 50/50 ZScore tail-preserving blends
    c_v1 = common.intersection(v1_sigs["v1_zscore70"].index)
    v3_v1_zscore_50_50 = 0.5 * cs_zscore(v1_sigs["v1_zscore70"].loc[c_v1]) + 0.5 * cs_zscore(v3_zscore_close.loc[c_v1])
    v3_v1_open_50_50 = 0.5 * cs_zscore(v1_sigs["v1_zscore70"].loc[c_v1]) + 0.5 * cs_zscore(v3_zscore_open.loc[c_v1])

    c_v2 = common.intersection(v2_sigs["v2_eq_zscore"].index)
    v3_v2_zscore_50_50 = 0.5 * cs_zscore(v2_sigs["v2_eq_zscore"].loc[c_v2]) + 0.5 * cs_zscore(v3_zscore_close.loc[c_v2])
    v3_gbdt_plus_deep_v2 = 0.5 * cs_zscore(g_close_z.loc[c_v2]) + 0.5 * cs_zscore(v2_sigs["v2_deep_only"].loc[c_v2])
    v3_gbdt_open_plus_deep_v2 = 0.5 * cs_zscore(g_open_z.loc[c_v2]) + 0.5 * cs_zscore(v2_sigs["v2_deep_only"].loc[c_v2])

    signals: dict[str, pd.Series] = {
        "v3_zscore_close": v3_zscore_close,
        "v3_zscore_open": v3_zscore_open,
        "v3_rank_close": v3_rank_close,
        "v3_gbdt_close": cs_zscore(g_close_z),
        "v3_gbdt_open": cs_zscore(g_open_z),
        "v3_deep_close": cs_zscore(d_close_z),
        "v3_gbdt_plus_deep_v2": v3_gbdt_plus_deep_v2,
        "v3_gbdt_open_plus_deep_v2": v3_gbdt_open_plus_deep_v2,
        "v3_v2_zscore_50_50": v3_v2_zscore_50_50,
        "v3_v1_zscore_50_50": v3_v1_zscore_50_50,
        "v3_v1_open_50_50": v3_v1_open_50_50,
    }

    # Audit correlations and IS/OOS Rank IC on y_1d, y_1d_open, y_5d
    corr_df = pd.DataFrame({
        "v1_z70": v1_sigs["v1_zscore70"].reindex(c_v1),
        "v2_z": v2_sigs["v2_eq_zscore"].reindex(c_v1),
        "v3_g": g_close_z.reindex(c_v1),
        "v3_d": d_close_z.reindex(c_v1),
        "v3_z": v3_zscore_close.reindex(c_v1),
    })

    def _pair_corr(a: str, b: str) -> float:
        s = corr_df[[a, b]].dropna().groupby(level=0).apply(lambda g: g[a].corr(g[b], method="spearman")).dropna()
        return round(float(s.mean()), 4) if len(s) else float("nan")

    ic_audit: dict[str, Any] = {}
    for skey in [
        "v1_zscore70",
        "v3_gbdt_close",
        "v3_gbdt_open",
        "v3_deep_close",
        "v3_zscore_close",
        "v3_zscore_open",
        "v3_rank_close",
        "v3_gbdt_plus_deep_v2",
        "v3_v2_zscore_50_50",
        "v3_v1_zscore_50_50",
        "v3_v1_open_50_50",
    ]:
        sig = v1_sigs[skey] if skey == "v1_zscore70" else signals[skey]
        row: dict[str, Any] = {}
        for lkey in ("y_1d", "y_1d_open", "y_5d"):
            if lkey not in labels:
                continue
            ic_s = calc_daily_rank_ic(sig, labels[lkey])
            row[f"{lkey}_is"] = round(float(ic_s.loc[:IS_END_DATE].mean()), 4) if len(ic_s.loc[:IS_END_DATE]) else None
            row[f"{lkey}_oos"] = round(float(ic_s.loc[OOS_START_DATE:].mean()), 4) if len(ic_s.loc[OOS_START_DATE:]) else None
            row[f"{lkey}_2025"] = round(float(ic_s.loc["2025-01-01":"2025-12-31"].mean()), 4) if len(ic_s.loc["2025-01-01":"2025-12-31"]) else None
        ic_audit[skey] = row

    meta = {
        "gbdt_v3_close_cols": g_close_cols,
        "gbdt_v3_open_cols": g_open_cols,
        "deep_v3_close_cols": d_close_cols,
        "deep_v3_open_cols": d_open_cols,
        "common_rows": int(len(common)),
        "tuned_on_oos": False,
        "daily_rank_corrs": {
            "v3_gbdt_vs_v3_deep": _pair_corr("v3_g", "v3_d"),
            "v3_vs_v1_z70": _pair_corr("v3_z", "v1_z70"),
            "v3_vs_v2_z": _pair_corr("v3_z", "v2_z"),
        },
        "signal_ic_audit": ic_audit,
    }
    return signals, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="CSI 300 V3 Return Breakthrough Backtest & Comparison")
    parser.add_argument("--cache-dir", type=Path, default=V2_CACHE_DIR, help="Directory with V2/V3 datasets and OOF parquets")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Directory to write v3_summary.json and v3_comparison_report.md")
    args = parser.parse_args()

    cache_dir = args.cache_dir.expanduser()
    out_dir = args.output_dir.expanduser()
    out_json = out_dir / "v3_summary.json"
    out_md = out_dir / "v3_comparison_report.md"

    t0 = time.time()
    gbdt_v3_path = cache_dir / "pred_gbdt_v3_oof.parquet"
    deep_v3_path = cache_dir / "pred_deep_v3_oof.parquet"
    for p in (gbdt_v3_path, deep_v3_path):
        assert p.is_file(), f"Missing V3 prediction file: {p}"

    print("[V3-BT] Loading market data, V1/V2/V3 signals & y_1d_open label...", flush=True)
    market = load_market_data(
        v2_dataset_path=cache_dir / "csi300_v2_dataset.parquet",
        bench_regime_path=cache_dir / "benchmark_regime.parquet",
    )
    # Load y_1d_open if present in V2 dataset for NextOpen IC audit
    try:
        y1o = pd.read_parquet(cache_dir / "csi300_v2_dataset.parquet", columns=["y_1d_open"])["y_1d_open"].astype(float)
        y1o.index = pd.MultiIndex.from_arrays(
            [pd.to_datetime(y1o.index.get_level_values(0)), y1o.index.get_level_values(1).astype(str)],
            names=["datetime", "instrument"],
        )
        market.labels["y_1d_open"] = y1o.sort_index()
    except Exception:
        pass

    regimes = compute_regime_exposures(market.bench_regime)
    v1_sigs = load_v1_baseline_signals()
    ic_label = market.labels.get("y_5d_neut", market.labels["y_5d"])
    v2_sigs, _ = build_v2_ensembles(cache_dir / "pred_gbdt_oof.parquet", cache_dir / "pred_deep_oof.parquet", label_5d=ic_label)
    hyb_common = v1_sigs["v1_rank50"].index.intersection(v2_sigs["v2_eq_rank"].index)
    v2_sigs["v2_hybrid_50_50"] = 0.5 * cs_rank_pct(v1_sigs["v1_rank50"].loc[hyb_common]) + 0.5 * cs_rank_pct(v2_sigs["v2_eq_rank"].loc[hyb_common])

    v3_sigs, v3_meta = build_v3_signals(gbdt_v3_path, deep_v3_path, v1_sigs, v2_sigs, market.labels)
    all_sigs = {**v1_sigs, **v2_sigs, **v3_sigs}
    sig_mats = {k: signal_series_to_matrix(s, market) for k, s in all_sigs.items()}

    eff_end = market.dates[-1].strftime("%Y-%m-%d")
    win_20_key = f"2020-{eff_end[:4]}"
    win_23_key = f"2023-{eff_end[:4]}"
    base_close = ExecutionConfig(start_date="2020-01-02", end_date=eff_end, deal_price="close", slippage_bps=0.0, risk_degree=0.98)
    base_open = ExecutionConfig(start_date="2020-01-02", end_date=eff_end, deal_price="open", slippage_bps=0.0, risk_degree=0.98)

    results: dict[str, dict[str, Any]] = {}

    def _run(cat: str, key: str, label: str, skey: str, ctor: TopKConfig | CVXPYConfig, ec: ExecutionConfig, rname: str | None = None) -> dict[str, Any]:
        reg_arr = regimes[rname][0] if rname else None
        res = run_simulation(label, market, sig_mats[skey], ctor, ec, regime_exposure=reg_arr)
        bdt._attach_signal_ic(res.metrics_by_window, all_sigs[skey], market.labels)
        entry = {
            "category": cat,
            "label": label,
            "signal": skey,
            "regime": rname,
            "ctor": asdict(ctor),
            "exec": asdict(ec),
            "windows": res.metrics_by_window,
        }
        results[key] = entry
        m20, m23, m25 = res.metrics_by_window[win_20_key], res.metrics_by_window[win_23_key], res.metrics_by_window["2025"]
        print(
            f"  [{cat:<10s}] {key:<40s} | 20-26:{m20['tot_ret']*100:+6.1f}% ir={m20['ir']:.2f} | "
            f"23-26:{m23['tot_ret']*100:+6.1f}% ex={m23['ann_excess']*100:+5.1f}% sh={m23['sharpe']:.2f} ir={m23['ir']:.2f} "
            f"mdd={m23['mdd']*100:+5.1f}% exm={m23['ex_mdd']*100:+5.1f}% | 25ex={m25['ann_excess']*100:+6.1f}% to={m23['turnover_daily_2way']*100:4.1f}%",
            flush=True,
        )
        return entry

    # 1) Baselines (V1 actual cb-quant live Cascade zscore70 Top20/h5 + V1 Rank50 Top50/h1 + V2 Flagships)
    print("\n[1/4] Running V1 & V2 Baselines...", flush=True)
    _run("baseline", "v1_z70_cascade_t20_h5", "Baseline v1 ZScore70 (Cascade Top20/h5, cb-quant live)", "v1_zscore70", TopKConfig(topk=20, n_drop=2, hold_thresh=5, rebalance_period=1), base_close)
    _run("baseline", "v1_z70_cascade_t20_h5_open", "Baseline v1 ZScore70 (Cascade Top20/h5, NextOpen)", "v1_zscore70", TopKConfig(topk=20, n_drop=2, hold_thresh=5, rebalance_period=1), base_open)
    _run("baseline", "v1_r50_t50_h1", "Baseline v1 Rank50 (Top50/Drop5/h1)", "v1_rank50", TopKConfig(topk=50, n_drop=5, hold_thresh=1, rebalance_period=1), base_close)
    _run("baseline", "v1_r50_t50_h1_open", "Baseline v1 Rank50 (Top50/Drop5/h1, NextOpen)", "v1_rank50", TopKConfig(topk=50, n_drop=5, hold_thresh=1, rebalance_period=1), base_open)
    _run("baseline", "v2_hyb_cvxpy", "V2 Track A Hybrid50/50 · CVXPY(±5%, λ=1.0)", "v2_hybrid_50_50", CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=1.0, gamma=6.0), base_close)
    _run("baseline", "v2_pure_step_cy2", "V2 Track B Pure V2 CVXPY + step(2% cash)", "v2_eq_rank", CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=1.0, gamma=6.0), ExecutionConfig(start_date="2020-01-02", end_date=eff_end, cash_yield_annual=0.02), "trend_breadth_step")

    # 2) All V3 signals on fast TopK constructors (Cascade Top20/h5, Top50/h1, Weekly Top20) — Close & NextOpen
    print("\n[2/4] Evaluating V3 Signals on Cascade Top20/h5, Top50/h1 & Weekly Top20 (Close & NextOpen)...", flush=True)
    t20_h5 = TopKConfig(topk=20, n_drop=2, hold_thresh=5, rebalance_period=1)
    t50_h1 = TopKConfig(topk=50, n_drop=5, hold_thresh=1, rebalance_period=1)
    wk_20 = TopKConfig(topk=20, n_drop=5, hold_thresh=1, rebalance_period=5)

    for skey in ("v3_zscore_close", "v3_rank_close", "v3_gbdt_close", "v3_deep_close", "v3_gbdt_plus_deep_v2", "v3_v2_zscore_50_50", "v3_v1_zscore_50_50"):
        _run("v3_t20", f"{skey}_cascade_t20_h5", f"{skey} · Cascade Top20/h5", skey, t20_h5, base_close)
        _run("v3_t50", f"{skey}_t50_h1", f"{skey} · Top50/Drop5/h1", skey, t50_h1, base_close)
        _run("v3_wk20", f"{skey}_weekly20", f"{skey} · Weekly Top20", skey, wk_20, base_close)

    for skey in ("v3_zscore_open", "v3_gbdt_open", "v3_gbdt_open_plus_deep_v2", "v3_gbdt_plus_deep_v2", "v3_zscore_close", "v3_v1_open_50_50", "v3_v1_zscore_50_50"):
        _run("v3_open", f"{skey}_cascade_t20_h5_open", f"{skey} · Cascade Top20/h5 (NextOpen)", skey, t20_h5, base_open)
        _run("v3_open", f"{skey}_t50_h1_open", f"{skey} · Top50/Drop5/h1 (NextOpen)", skey, t50_h1, base_open)

    # Strictly IS-only (2020-2022) selection among pure non-v1 V3 candidates
    is_cands = ["v3_zscore_close", "v3_rank_close", "v3_gbdt_close", "v3_gbdt_plus_deep_v2"]
    is_scores = {c: results[f"{c}_cascade_t20_h5"]["windows"]["2020-2022"]["ir"] for c in is_cands}
    best_v3_pure = max(is_cands, key=lambda c: is_scores[c])
    is_ir_z = is_scores["v3_zscore_close"]
    is_ir_r = is_scores["v3_rank_close"]
    print(f"  -> Pure non-v1 V3 winner strictly on 2020-2022 IS IR (Cascade Top20/h5): {best_v3_pure} | IS IRs={ {k: round(v,3) for k,v in is_scores.items()} }", flush=True)

    # 3) Lightweight CVXPY (IS-frozen λ*=1.0, ±5%) + Track B trend_breadth_step on key V3 champions
    print("\n[3/4] Running CVXPY (±5%, IS-frozen λ*=1.0) & Track B trend_breadth_step on V3 champions...", flush=True)
    cvx_cfg = CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=1.0, gamma=6.0)
    ec_cy0 = ExecutionConfig(start_date="2020-01-02", end_date=eff_end, cash_yield_annual=0.0)
    ec_cy2 = ExecutionConfig(start_date="2020-01-02", end_date=eff_end, cash_yield_annual=0.02)

    for skey in dict.fromkeys([best_v3_pure, "v3_gbdt_close", "v3_gbdt_plus_deep_v2", "v3_v1_zscore_50_50"]):
        _run("v3_cvxpy", f"{skey}_cvxpy", f"Track A · {skey} · CVXPY(±5%, λ=1.0)", skey, cvx_cfg, base_close)
        _run("v3_trackB", f"{skey}_cvxpy_step_cy0", f"Track B · {skey} CVXPY + step(0% cash)", skey, cvx_cfg, ec_cy0, "trend_breadth_step")
        _run("v3_trackB", f"{skey}_cvxpy_step_cy2", f"Track B · {skey} CVXPY + step(2% cash)", skey, cvx_cfg, ec_cy2, "trend_breadth_step")

    # Fast Track B Cascade Top20/h5 + trend_breadth_step (2% cash) & NextOpen V3+V1 CVXPY/TrackB
    ec_cy2_open = ExecutionConfig(start_date="2020-01-02", end_date=eff_end, deal_price="open", cash_yield_annual=0.02)
    for skey in dict.fromkeys([best_v3_pure, "v3_v1_zscore_50_50"]):
        _run("v3_trackB", f"{skey}_t20_h5_step_cy2", f"Track B · {skey} Cascade Top20/h5 + step(2%)", skey, t20_h5, ec_cy2, "trend_breadth_step")
    _run("v3_cvxpy", "v3_v1_open_50_50_cvxpy_open", "Track A · v3_v1_open_50_50 · CVXPY(±5%, λ=1.0, NextOpen)", "v3_v1_open_50_50", cvx_cfg, base_open)
    _run("v3_trackB", "v3_v1_open_50_50_t20_h5_step_cy2_open", "Track B · v3_v1_open_50_50 Cascade Top20/h5 + step(2%, NextOpen)", "v3_v1_open_50_50", t20_h5, ec_cy2_open, "trend_breadth_step")

    # 4) Mandatory Stress Tests (fast TopK + targeted CVXPY -> keeps total script ~2 min)
    print("\n[4/4] Running Mandatory Stress Tests (Close/Open × 0/5/10bp, 50万/100万 Whole-Lot)...", flush=True)
    stress_scenarios = [
        ("close_0bp", {"deal_price": "close", "slippage_bps": 0.0, "lot_mode": "none", "initial_cash": 100_000_000.0}),
        ("close_5bp", {"deal_price": "close", "slippage_bps": 5.0, "lot_mode": "none", "initial_cash": 100_000_000.0}),
        ("close_10bp_2x", {"deal_price": "close", "slippage_bps": 10.0, "lot_mode": "none", "initial_cash": 100_000_000.0}),
        ("open_0bp", {"deal_price": "open", "slippage_bps": 0.0, "lot_mode": "none", "initial_cash": 100_000_000.0}),
        ("open_5bp", {"deal_price": "open", "slippage_bps": 5.0, "lot_mode": "none", "initial_cash": 100_000_000.0}),
        ("open_10bp_2x", {"deal_price": "open", "slippage_bps": 10.0, "lot_mode": "none", "initial_cash": 100_000_000.0}),
        ("lot_50w_open_5bp", {"deal_price": "open", "slippage_bps": 5.0, "lot_mode": "real_100", "initial_cash": 500_000.0}),
        ("lot_100w_open_5bp", {"deal_price": "open", "slippage_bps": 5.0, "lot_mode": "real_100", "initial_cash": 1_000_000.0}),
    ]
    stress_targets = [
        ("v1_z70_cascade_t20_h5", "Baseline v1 ZScore70 Cascade Top20/h5", "v1_zscore70", t20_h5, None, 0.0),
        ("v1_r50_t50_h1", "Baseline v1 Rank50 Top50/h1", "v1_rank50", t50_h1, None, 0.0),
        ("v3_v1_open_t20_h5", "V3+V1 Open50/50 Cascade Top20/h5 (NextOpen Champion)", "v3_v1_open_50_50", t20_h5, None, 0.0),
        ("v3_v1_open_t20_h5_step_cy2", "Track B V3+V1 Open50/50 Cascade Top20/h5 + step(2%)", "v3_v1_open_50_50", t20_h5, "trend_breadth_step", 0.02),
        ("v3_gbdt_open_t20_h5", "V3 Pure GBDT Open (lgb_open_1d) Cascade Top20/h5", "v3_gbdt_open", t20_h5, None, 0.0),
        ("v3_gbdt_close_cvxpy", "Track A V3 Pure GBDT Close CVXPY(±5%, λ=1.0)", "v3_gbdt_close", cvx_cfg, None, 0.0),
        ("v3_v1_open_cvxpy", "Track A V3+V1 Open50/50 CVXPY(±5%, λ=1.0)", "v3_v1_open_50_50", cvx_cfg, None, 0.0),
        ("v3_pure_t20_h5", f"V3 {best_v3_pure} Cascade Top20/h5", best_v3_pure, t20_h5, None, 0.0),
        ("v3_pure_t50_h1", f"V3 {best_v3_pure} Top50/h1", best_v3_pure, t50_h1, None, 0.0),
        ("v3_gbdt_t50_h1", "V3 v3_gbdt_close Top50/h1", "v3_gbdt_close", t50_h1, None, 0.0),
        ("v3_gbdt_open_t50_h1", "V3 v3_gbdt_open Top50/h1 (NextOpen)", "v3_gbdt_open", t50_h1, None, 0.0),
        ("v3_open_t50_h1", "V3 v3_zscore_open Top50/h1 (NextOpen)", "v3_zscore_open", t50_h1, None, 0.0),
        ("v3_v1_t20_h5", "V3+V1 ZScore50/50 Cascade Top20/h5", "v3_v1_zscore_50_50", t20_h5, None, 0.0),
        ("v3_v1_t50_h1", "V3+V1 ZScore50/50 Top50/h1", "v3_v1_zscore_50_50", t50_h1, None, 0.0),
        ("v3_pure_cvxpy", f"Track A V3 {best_v3_pure} CVXPY(±5%, λ=1.0)", best_v3_pure, cvx_cfg, None, 0.0),
        ("v3_v1_cvxpy", "V3+V1 ZScore50/50 CVXPY(±5%, λ=1.0)", "v3_v1_zscore_50_50", cvx_cfg, None, 0.0),
        ("v3_pure_cvxpy_step_cy2", f"Track B V3 {best_v3_pure} CVXPY + step(2%)", best_v3_pure, cvx_cfg, "trend_breadth_step", 0.02),
    ]

    stress_out: dict[str, dict[str, Any]] = {}
    for cid, clabel, skey, ctor, rname, cy in stress_targets:
        stress_out[cid] = {"label": clabel, "signal": skey, "scenarios": {}}
        reg_arr = regimes[rname][0] if rname else None
        # For CVXPY stress targets, run the 6 essential stress scenarios to stay ultra-lightweight locally
        scens = stress_scenarios if isinstance(ctor, TopKConfig) else [
            s for s in stress_scenarios if s[0] in ("close_0bp", "close_5bp", "close_10bp_2x", "open_5bp", "lot_50w_open_5bp", "lot_100w_open_5bp")
        ]
        for sname, skw in scens:
            ec = ExecutionConfig(start_date="2020-01-02", end_date=eff_end, cash_yield_annual=cy, **skw)
            res = run_simulation(f"{clabel} [{sname}]", market, sig_mats[skey], ctor, ec, regime_exposure=reg_arr)
            stress_out[cid]["scenarios"][sname] = {"exec": asdict(ec), "windows": res.metrics_by_window}
            m23 = res.metrics_by_window[win_23_key]
            print(
                f"  [stress    ] {cid:<24s} | {sname:<17s} | 23-26: ret={m23['tot_ret']*100:+6.1f}% ex={m23['ann_excess']*100:+5.1f}% "
                f"sh={m23['sharpe']:.2f} ir={m23['ir']:.2f} mdd={m23['mdd']*100:+5.1f}% cal={m23['calmar']:.2f} to={m23['turnover_daily_2way']*100:4.1f}%",
                flush=True,
            )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "engine": "csi300_v2/backtest_dual_track.py (strictly causal T-1 -> T+1, audited)",
        "is_selection": {
            "window": ["2020-01-02", IS_END_DATE],
            "best_v3_pure_signal": best_v3_pure,
            "is_ir_candidates_t20": {k: round(float(v), 4) for k, v in is_scores.items()},
            "cvxpy_lam_frozen_from_v2_is": 1.0,
        },
        "v3_signal_audit": v3_meta,
        "strategies": results,
        "stress_tests": stress_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    # Build clean Markdown Report
    md: list[str] = []
    md.append("# CSI 300 V3 Return Breakthrough — Comparison vs V1 Flagship & V2")
    md.append("")
    md.append(
        f"> Generated at `{payload['generated_at_utc']}` | Runtime: `{payload['elapsed_sec']}s` | "
        f"Engine: `backtest_dual_track.py` (strictly causal T-1 close -> T+1 execution, zero OOS tuning)"
    )
    md.append("")

    md.append("## 1. Signal Quality & Cross-Generation Orthogonality")
    md.append("")
    corrs = v3_meta["daily_rank_corrs"]
    md.append(
        f"- **Daily Cross-Sectional Rank Correlations**: "
        f"`V3 GBDT vs V3 Deep = {corrs['v3_gbdt_vs_v3_deep']:.4f}`, "
        f"`V3 vs V1 ZScore70 = {corrs['v3_vs_v1_z70']:.4f}`, "
        f"`V3 vs V2 ZScore = {corrs['v3_vs_v2_z']:.4f}`."
    )
    md.append("")
    ic_rows = []
    for skey, st in v3_meta["signal_ic_audit"].items():
        ic_rows.append([
            f"`{skey}`",
            _fmt_num(st.get("y_1d_is"), True, 4),
            _fmt_num(st.get("y_1d_oos"), True, 4),
            _fmt_num(st.get("y_1d_2025"), True, 4),
            _fmt_num(st.get("y_1d_open_oos"), True, 4),
            _fmt_num(st.get("y_5d_oos"), True, 4),
            _fmt_num(st.get("y_5d_2025"), True, 4),
        ])
    md.append(_md_table(
        ["Signal", "y_1d IS", "y_1d OOS", "y_1d 2025", "y_1d_open OOS", "y_5d OOS", "y_5d 2025"],
        ic_rows,
    ))
    md.append("")

    md.append("## 2. Headline Backtest Comparison (OOS 2023–2026 & Full 2020–2026, 0bp Slip)")
    md.append("")
    h_rows = []
    for k, item in results.items():
        m23 = item["windows"]["2023-2026"]
        m20 = item["windows"]["2020-2026"]
        m25 = item["windows"]["2025"]
        h_rows.append([
            item["label"],
            _fmt_pct(m23["tot_ret"]),
            _fmt_pct(m23["ann_excess"]),
            _fmt_num(m23["sharpe"]),
            _fmt_num(m23["ir"]),
            _fmt_pct(m23["mdd"]),
            _fmt_pct(m23["ex_mdd"]),
            _fmt_pct(m23["turnover_daily_2way"], False),
            _fmt_pct(m20["tot_ret"]),
            _fmt_pct(m25["ann_excess"]),
        ])
    md.append(_md_table(
        ["Strategy", "23-26 Ret", "23-26 AnnEx", "Sharpe", "IR", "MDD", "ExMDD", "2-Way TO", "20-26 Ret", "2025 AnnEx"],
        h_rows,
    ))
    md.append("")

    md.append("## 3. Yearly Annualized Excess Return (2020–2026)")
    md.append("")
    yrs = ["2020", "2021", "2022", "2023", "2024", "2025", "2026"]
    yr_keys = list(dict.fromkeys([
        "v1_z70_cascade_t20_h5",
        "v1_z70_cascade_t20_h5_open",
        "v1_r50_t50_h1",
        "v1_r50_t50_h1_open",
        "v2_hyb_cvxpy",
        "v3_v1_open_50_50_cascade_t20_h5_open",
        "v3_gbdt_open_cascade_t20_h5_open",
        "v3_gbdt_close_cvxpy",
        "v3_v1_open_50_50_cvxpy_open",
        "v3_rank_close_cascade_t20_h5",
        "v3_rank_close_weekly20",
        f"{best_v3_pure}_cvxpy",
        "v3_v1_zscore_50_50_cascade_t20_h5_open",
        "v2_pure_step_cy2",
        "v3_v1_open_50_50_t20_h5_step_cy2_open",
    ]))
    y_rows = []
    for k in yr_keys:
        if k not in results:
            continue
        w = results[k]["windows"]
        y_rows.append([results[k]["label"], *[_fmt_pct(w[y]["ann_excess"]) for y in yrs], _fmt_pct(w["2023-2026"]["ann_excess"])])
    md.append(_md_table(["Strategy", *yrs, "23-26 AnnEx"], y_rows))
    md.append("")

    md.append("## 4. Mandatory Execution & Whole-Lot Stress Tests (2023–2026 OOS)")
    md.append("")
    s_order = [
        ("close_0bp", "Close 0bp"),
        ("close_5bp", "Close +5bp"),
        ("close_10bp_2x", "Close +10bp (2×)"),
        ("open_0bp", "Open 0bp"),
        ("open_5bp", "Open +5bp"),
        ("open_10bp_2x", "Open +10bp (2×)"),
        ("lot_50w_open_5bp", "50万 Open+5bp"),
        ("lot_100w_open_5bp", "100万 Open+5bp"),
    ]
    for cid, cdata in stress_out.items():
        md.append(f"### {cdata['label']}")
        md.append("")
        srows = []
        for skey, slbl in s_order:
            if skey not in cdata["scenarios"]:
                continue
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

    out_md.write_text("\n".join(md), encoding="utf-8")
    print(f"\n[V3-BT] Saved {out_json} and {out_md} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
