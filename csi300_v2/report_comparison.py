"""Generate publication-grade Markdown comparison report for CSI 300 V2 Steady Alpha.

Reads `outputs/csi300_v2/summary.json` and writes `outputs/csi300_v2/comparison_report.md`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(os.environ.get("QLIB_REPO_ROOT", str(Path(__file__).resolve().parent.parent)))
OUTPUT_DIR = REPO_ROOT / "outputs" / "csi300_v2"
V2_CACHE_DIR = Path(os.environ.get("QLIB_V2_CACHE_DIR", str(Path.home() / ".qlib" / "csi300_v2_cache"))).expanduser()


def _fmt_pct(val: float | None, signed: bool = True, decimals: int = 2) -> str:
    if val is None or not isinstance(val, (int, float)) or not math.isfinite(val):
        return "—"
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}%"
    return fmt.format(val * 100.0)


def _fmt_num(val: float | None, signed: bool = False, decimals: int = 2) -> str:
    if val is None or not isinstance(val, (int, float)) or not math.isfinite(val):
        return "—"
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}"
    return fmt.format(val)


def _md_table(headers: list[str], rows: list[list[str]], align: list[str] | None = None) -> str:
    if align is None:
        align = ["---"] * len(headers)
    def _clean(cell: str) -> str:
        return str(cell).replace(" | ", " · ").replace("|", "/")
    lines = [
        "| " + " | ".join(_clean(h) for h in headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(_clean(c) for c in r) + " |")
    return "\n".join(lines)


def _strategy_row(label: str, m: dict[str, Any], include_ind: bool = False) -> list[str]:
    base = [
        label,
        _fmt_pct(m.get("tot_ret"), True, 1),
        _fmt_pct(m.get("ann_ret"), True, 1),
        _fmt_pct(m.get("ann_excess"), True, 1),
        _fmt_num(m.get("sharpe"), False, 2),
        _fmt_num(m.get("ir"), False, 2),
        _fmt_pct(m.get("mdd"), True, 1),
        _fmt_num(m.get("calmar"), False, 2),
        _fmt_pct(m.get("turnover_daily_2way"), False, 1),
        _fmt_pct(m.get("avg_exposure"), False, 0),
    ]
    if include_ind:
        base.extend([
            _fmt_num(m.get("avg_n_eff"), False, 1),
            _fmt_pct(m.get("p95_ind_active"), False, 1),
        ])
    return base


def generate_report(
    summary_path: Path = OUTPUT_DIR / "summary.json",
    output_md_path: Path = OUTPUT_DIR / "comparison_report.md",
    cache_dir: Path = V2_CACHE_DIR,
) -> Path:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    strategies: dict[str, dict[str, Any]] = summary["strategies"]
    stress: dict[str, dict[str, Any]] = summary["stress_tests"]
    audit = summary["causality_and_anti_leakage"]
    ens_audit = summary["ensemble_audit"]
    regime_stats = summary["regime_overlays"]

    best_blend = audit["primary_v2_blend_selected_on_is"]
    lam_star = audit["cvxpy_lambda_selected_on_is"]
    best_regime = audit["primary_track_b_regime_selected_on_is"]

    # Helper to safely pull strategy metrics
    def _m(key: str, win: str) -> dict[str, Any]:
        return strategies.get(key, {}).get("windows", {}).get(win, {})

    v1_ref_key = "v1_rank50_top50_h1"
    v1_h5_key = "v1_rank50_top50_h5"
    v1_t20_key = "v1_rank50_top20_h5"
    v1_cvx_key = "v1_rank50_cvxpy_ind_neut"

    ta_cvx_key = f"trackA_{best_blend}_cvxpy_ind_neut"
    ta_t50_key = f"trackA_{best_blend}_top50_h5"
    ta_t20_key = f"trackA_{best_blend}_top20_h5"
    ta_wk20_key = f"trackA_{best_blend}_weekly_top20"
    ta_hyb_cvx_key = "trackA_v2_hybrid_50_50_cvxpy_ind_neut"
    ta_hyb_t50_key = "trackA_v2_hybrid_50_50_top50_h5"
    ta_hyb_t20_key = "trackA_v2_hybrid_50_50_top20_h5"

    other_regime = "trend_breadth_step" if best_regime != "trend_breadth_step" else "trend_vol_light"
    tb_cvx_cy2_key = f"trackB_{best_blend}_cvxpy_ind_neut_{best_regime}_cy2"
    tb_cvx_cy0_key = f"trackB_{best_blend}_cvxpy_ind_neut_{best_regime}_cy0"
    tb_cvx_alt_cy2_key = f"trackB_{best_blend}_cvxpy_ind_neut_{other_regime}_cy2"
    tb_cvx_alt_cy0_key = f"trackB_{best_blend}_cvxpy_ind_neut_{other_regime}_cy0"
    tb_hyb_vol_cy0_key = "trackB_v2_hybrid_50_50_cvxpy_ind_neut_trend_vol_light_cy0"
    tb_hyb_vol_cy2_key = "trackB_v2_hybrid_50_50_cvxpy_ind_neut_trend_vol_light_cy2"
    tb_hyb_step_cy0_key = "trackB_v2_hybrid_50_50_cvxpy_ind_neut_trend_breadth_step_cy0"
    tb_hyb_step_cy2_key = "trackB_v2_hybrid_50_50_cvxpy_ind_neut_trend_breadth_step_cy2"
    tb_t20_cy2_key = f"trackB_{best_blend}_top20_h5_{best_regime}_cy2"
    tb_wk_cy2_key = f"trackB_{best_blend}_weekly_top20_{best_regime}_cy2"

    bench_20_26 = _m(v1_ref_key, "2020-2026").get("bench_ret")
    bench_23_26 = _m(v1_ref_key, "2023-2026").get("bench_ret")
    bench_2025 = _m(v1_ref_key, "2025").get("bench_ret")

    lines: list[str] = []
    lines.append("# CSI 300 V2 Steady Alpha — Dual-Track Backtest & Stress-Test Report")
    lines.append("")
    lines.append(
        f"> Generated at `{summary['generated_at_utc']}` | Runtime: `{summary['elapsed_sec']}s` | "
        f"Benchmark: `SH000300` (2020–2026: `{_fmt_pct(bench_20_26)}`, 2023–2026 OOS: `{_fmt_pct(bench_23_26)}`, 2025: `{_fmt_pct(bench_2025)}`)"
    )
    lines.append("")

    # ------------------------------------------------------------------
    # Section 1: Executive Summary
    # ------------------------------------------------------------------
    lines.append("## 1. Executive Summary")
    lines.append("")
    lines.append(
        f"- **Zero-OOS-Tuning Discipline**: Primary V2 ensemble (`{best_blend}`), CVXPY turnover penalty (`λ* = {lam_star}`), "
        f"ICIR frozen weights (cutoff `{ens_audit.get('icir_frozen_last_ic_date')}`), and primary Track B overlay (`{best_regime}`) "
        f"were all frozen strictly on **2020–2022 IS** (or fixed textbook rules). The **2023–2026 (8 folds)** OOS period was never used for tuning."
    )
    lines.append(
        "- **Strict Execution Causality**: Every trade on day `T+1` uses only `T`-day close signals and `T`-day close regime state, "
        "enforcing A-share `T+1` sell lock, board-aware limit-up/limit-down blocking (`±9.5%` main board / `±19.5%` STAR & ChiNext), "
        "suspension blocking, and asymmetric A-share fees (`0.011%` buy, `0.061%` sell incl. stamp duty)."
    )
    lines.append("")

    headline_keys = [
        ("Baseline v1 Rank50 (Top50/Drop5/h1)", v1_ref_key),
        ("Baseline v1 Rank50 (Top20/Drop2/h5)", v1_t20_key),
        ("Track A · Hybrid50/50 · CVXPY Ind-Neutral", ta_hyb_cvx_key),
        ("Track A · Hybrid50/50 · Top50/Drop5/h5", ta_hyb_t50_key),
        ("Track A · Hybrid50/50 · Top20/Drop2/h5", ta_hyb_t20_key),
        (f"Track A · V2 {best_blend} · CVXPY Ind-Neutral", ta_cvx_key),
        (f"Track A · V2 {best_blend} · Top50/Drop5/h5", ta_t50_key),
        (f"Track A · V2 {best_blend} · Top20/Drop2/h5", ta_t20_key),
        (f"Track A · V2 {best_blend} · Weekly Top20", ta_wk20_key),
        ("Track B · Hybrid50/50 CVXPY + trend_vol_light (0% cash)", tb_hyb_vol_cy0_key),
        ("Track B · Hybrid50/50 CVXPY + trend_vol_light (2% cash)", tb_hyb_vol_cy2_key),
        ("Track B · Hybrid50/50 CVXPY + trend_breadth_step (0% cash)", tb_hyb_step_cy0_key),
        ("Track B · Hybrid50/50 CVXPY + trend_breadth_step (2% cash)", tb_hyb_step_cy2_key),
        (f"Track B · V2 CVXPY + {best_regime} (0% cash)", tb_cvx_cy0_key),
        (f"Track B · V2 CVXPY + {best_regime} (2% cash)", tb_cvx_cy2_key),
        (f"Track B · V2 CVXPY + {other_regime} (0% cash)", tb_cvx_alt_cy0_key),
        (f"Track B · V2 CVXPY + {other_regime} (2% cash)", tb_cvx_alt_cy2_key),
        (f"Track B · V2 Top20/h5 + {best_regime} (2% cash)", tb_t20_cy2_key),
    ]

    for win_title, win_key in [
        ("### 1.1 Strict Out-of-Sample Headline Comparison (**2023–2026, 8 Folds**)", "2023-2026"),
        ("### 1.2 Full 14-Fold Comparison (**2020–2026**)", "2020-2026"),
        ("### 1.3 In-Sample Selection Period (**2020–2022, 6 Folds**)", "2020-2022"),
    ]:
        lines.append(win_title)
        lines.append("")
        hdr = ["Strategy", "Tot Ret", "CAGR", "Ann Excess", "Sharpe", "IR", "MDD", "Calmar", "2-Way TO", "Exp", "N_eff", "P95 IndAct"]
        al = [":---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]
        rows = []
        for lbl, k in headline_keys:
            if k in strategies:
                rows.append(_strategy_row(lbl, _m(k, win_key), include_ind=True))
        lines.append(_md_table(hdr, rows, al))
        lines.append("")

    # ------------------------------------------------------------------
    # Section 2: V2 Ensemble Blending & Model IC Audit
    # ------------------------------------------------------------------
    lines.append("## 2. Signal & Zero-Lookahead Ensemble Audit")
    lines.append("")
    lines.append(
        f"Common OOS intersection: **{ens_audit['common_rows']:,} rows** "
        f"(`{ens_audit['date_range'][0]} ~ {ens_audit['date_range'][1]}`). "
        f"GBDT models: `{', '.join(ens_audit['gbdt_individual_models'])}`; "
        f"Deep models: `{', '.join(ens_audit['deep_individual_models'])}`."
    )
    lines.append("")

    ic_rows = []
    for mname, st in ens_audit.get("model_ic_audit", {}).items():
        ic_rows.append([
            f"`{mname}`",
            _fmt_pct(st.get("frozen_oos_weight"), False, 1),
            _fmt_num(st.get("is_mean_rank_ic"), True, 4),
            _fmt_num(st.get("is_icir"), True, 3),
            _fmt_num(st.get("oos_mean_rank_ic"), True, 4),
            _fmt_num(st.get("oos_icir"), True, 3),
        ])
    lines.append(_md_table(
        ["Model", "Frozen OOS Weight (IS-only)", "IS RankIC (5d neut)", "IS ICIR", "OOS RankIC (5d neut)", "OOS ICIR"],
        ic_rows,
        [":---", "---:", "---:", "---:", "---:", "---:"],
    ))
    lines.append("")

    hyb_audit = ens_audit.get("hybrid_50_50_audit")
    if hyb_audit:
        lines.append(
            f"- **Zero-OOS-Tuning Hybrid (`v2_hybrid_50_50` = 50% `v1_rank50` + 50% `v2_eq_rank`)**: "
            f"mean daily Spearman rank correlation `v1 vs v2 = {hyb_audit['mean_daily_rank_corr_v1_vs_v2']:.4f}` "
            f"(IS `{hyb_audit['mean_daily_rank_corr_v1_vs_v2_is']:.4f}`, OOS `{hyb_audit['mean_daily_rank_corr_v1_vs_v2_oos']:.4f}`); "
            f"`hybrid vs v1 = {hyb_audit['mean_daily_rank_corr_hybrid_vs_v1']:.4f}`, "
            f"`hybrid vs v2 = {hyb_audit['mean_daily_rank_corr_hybrid_vs_v2']:.4f}`."
        )
        lines.append("")

    # Compare all blends on Top50/Drop5/h5
    lines.append("### 2.1 Ensemble Blend Comparison (Identical `Top50 / Drop5 / hold5` Constructor)")
    lines.append("")
    blend_rows = []
    for bkey in ("v2_hybrid_50_50", "v2_eq_rank", "v2_eq_zscore", "v2_icir_is_only", "v2_gbdt_only", "v2_deep_only"):
        sk = f"trackA_{bkey}_top50_h5"
        if sk not in strategies:
            continue
        m_is = _m(sk, "2020-2022")
        m_oos = _m(sk, "2023-2026")
        m_25 = _m(sk, "2025")
        blend_rows.append([
            f"`{bkey}`" + (" ★" if bkey == best_blend else ""),
            _fmt_pct(m_is.get("ann_excess"), True, 1),
            _fmt_num(m_is.get("ir"), False, 2),
            _fmt_pct(m_oos.get("tot_ret"), True, 1),
            _fmt_pct(m_oos.get("ann_excess"), True, 1),
            _fmt_num(m_oos.get("ir"), False, 2),
            _fmt_pct(m_oos.get("mdd"), True, 1),
            _fmt_pct(m_25.get("ann_excess"), True, 1),
            _fmt_num(m_oos.get("rank_ic_5d"), True, 4),
        ])
    lines.append(_md_table(
        ["Signal", "IS AnnEx", "IS IR", "OOS TotRet", "OOS AnnEx", "OOS IR", "OOS MDD", "2025 AnnEx", "OOS 5d IC"],
        blend_rows,
        [":---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
    ))
    lines.append("")

    # ------------------------------------------------------------------
    # Section 3: Track A Detailed Comparison (All Constructors + Alpha vs Construction Attribution)
    # ------------------------------------------------------------------
    lines.append("## 3. Track A — Pure Index Enhancement (100% Invested)")
    lines.append("")
    ta_all_keys = [
        ("Baseline v1 Rank50 | Top50/Drop5/h1", v1_ref_key),
        ("Baseline v1 Rank50 | Top50/Drop5/h5", v1_h5_key),
        ("Baseline v1 Rank50 | Top20/Drop2/h5", v1_t20_key),
        ("Baseline v1 Rank50 | CVXPY Ind-Neutral", v1_cvx_key),
    ]
    for k, item in strategies.items():
        if k.startswith("trackA_") and k not in dict(ta_all_keys).values():
            ta_all_keys.append((item["name"], k))

    ta_rows = []
    for lbl, k in ta_all_keys:
        if k in strategies:
            ta_rows.append(_strategy_row(lbl, _m(k, "2023-2026"), include_ind=True))
    lines.append("### 3.1 Track A OOS (2023–2026) — Alpha Upgrade vs Portfolio Construction Upgrade")
    lines.append("")
    lines.append(_md_table(
        ["Strategy", "Tot Ret", "CAGR", "Ann Excess", "Sharpe", "IR", "MDD", "Calmar", "2-Way TO", "Exp", "N_eff", "P95 IndAct"],
        ta_rows,
        [":---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
    ))
    lines.append("")

    # ------------------------------------------------------------------
    # Section 4: Track B — Absolute-Return Steady Alpha (All 3 Overlays × Cash 0% vs 2%)
    # ------------------------------------------------------------------
    lines.append("## 4. Track B — Absolute-Return Steady Alpha (Track A + Causal Regime Overlay)")
    lines.append("")
    lines.append("### 4.1 Regime Overlay Exposure Profile (Strictly T-1 Close -> T+1 Exposure)")
    lines.append("")
    reg_rows = []
    for rname, rst in regime_stats.items():
        yr_exp = rst.get("yearly_avg_exposure", {})
        reg_rows.append([
            f"`{rname}`" + (" ★" if rname == best_regime else ""),
            rst.get("rule", ""),
            _fmt_pct(rst.get("avg_exposure_2020_2026"), False, 0),
            _fmt_pct(rst.get("avg_exposure_2023_2026"), False, 0),
            _fmt_pct(rst.get("pct_cash_full_2023_2026"), False, 0),
            _fmt_pct(yr_exp.get("2022"), False, 0),
            _fmt_pct(yr_exp.get("2023"), False, 0),
            _fmt_pct(yr_exp.get("2024"), False, 0),
            _fmt_pct(yr_exp.get("2025"), False, 0),
            _fmt_pct(yr_exp.get("2026"), False, 0),
        ])
    lines.append(_md_table(
        ["Overlay", "Rule (Zero OOS Tuning)", "Avg 20-26", "Avg 23-26", "FullCash 23-26", "2022", "2023", "2024", "2025", "2026"],
        reg_rows,
        [":---", ":---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
    ))
    lines.append("")

    lines.append("### 4.2 Track B Performance Across Overlays & Cash Yield (0% Pure Risk-Off vs 2.0%/yr CGB/MMF)")
    lines.append("")
    tb_rows_oos = []
    tb_rows_full = []
    for k, item in strategies.items():
        if item.get("category") != "track_b":
            continue
        tb_rows_oos.append(_strategy_row(item["name"], _m(k, "2023-2026"), include_ind=False))
        tb_rows_full.append(_strategy_row(item["name"], _m(k, "2020-2026"), include_ind=False))

    lines.append("**OOS (2023–2026):**")
    lines.append("")
    lines.append(_md_table(
        ["Track B Strategy", "Tot Ret", "CAGR", "Ann Excess", "Sharpe", "IR", "MDD", "Calmar", "2-Way TO", "Avg Exp"],
        tb_rows_oos,
        [":---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
    ))
    lines.append("")
    lines.append("**Full 14-Fold (2020–2026):**")
    lines.append("")
    lines.append(_md_table(
        ["Track B Strategy", "Tot Ret", "CAGR", "Ann Excess", "Sharpe", "IR", "MDD", "Calmar", "2-Way TO", "Avg Exp"],
        tb_rows_full,
        [":---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
    ))
    lines.append("")

    # ------------------------------------------------------------------
    # Section 5: Calendar Year Breakdown (2020..2026, Spotlight on 2025!)
    # ------------------------------------------------------------------
    lines.append("## 5. Calendar Year Breakdown (2020–2026, Spotlight on 2025)")
    lines.append("")
    years = ["2020", "2021", "2022", "2023", "2024", "2025", "2026"]
    yr_strategies = [
        ("CSI 300 Benchmark", "__BENCH__"),
        ("Baseline v1 Rank50 (Top50/h1)", v1_ref_key),
        ("Baseline v1 Rank50 (Top20/h5)", v1_t20_key),
        ("Baseline v1 Rank50 (CVXPY)", v1_cvx_key),
        ("Track A · Hybrid50/50 · CVXPY", ta_hyb_cvx_key),
        ("Track A · Hybrid50/50 · Top50/h5", ta_hyb_t50_key),
        ("Track A · Hybrid50/50 · Top20/h5", ta_hyb_t20_key),
        (f"Track A · V2 {best_blend} · CVXPY", ta_cvx_key),
        (f"Track A · V2 {best_blend} · Top50/h5", ta_t50_key),
        (f"Track A · V2 {best_blend} · Top20/h5", ta_t20_key),
        (f"Track A · V2 {best_blend} · Weekly20", ta_wk20_key),
        ("Track B · Hybrid50/50 CVXPY + trend_vol_light (2% cash)", tb_hyb_vol_cy2_key),
        ("Track B · Hybrid50/50 CVXPY + trend_breadth_step (0% cash)", tb_hyb_step_cy0_key),
        ("Track B · Hybrid50/50 CVXPY + trend_breadth_step (2% cash)", tb_hyb_step_cy2_key),
        (f"Track B · V2 CVXPY + {best_regime} (0% cash)", tb_cvx_cy0_key),
        (f"Track B · V2 CVXPY + {best_regime} (2% cash)", tb_cvx_cy2_key),
        (f"Track B · V2 CVXPY + {other_regime} (2% cash)", tb_cvx_alt_cy2_key),
        (f"Track B · V2 Top20/h5 + {best_regime} (2% cash)", tb_t20_cy2_key),
    ]

    lines.append("### 5.1 Annual Net Return (%)")
    lines.append("")
    yr_ret_rows = []
    for lbl, k in yr_strategies:
        if k == "__BENCH__":
            vals = [_fmt_pct(_m(v1_ref_key, y).get("bench_ret"), True, 1) for y in years]
            vals.append(_fmt_pct(_m(v1_ref_key, "2023-2026").get("bench_ret"), True, 1))
            vals.append(_fmt_pct(_m(v1_ref_key, "2020-2026").get("bench_ret"), True, 1))
        elif k in strategies:
            vals = [_fmt_pct(_m(k, y).get("tot_ret"), True, 1) for y in years]
            vals.append(_fmt_pct(_m(k, "2023-2026").get("tot_ret"), True, 1))
            vals.append(_fmt_pct(_m(k, "2020-2026").get("tot_ret"), True, 1))
        else:
            continue
        yr_ret_rows.append([lbl, *vals])
    lines.append(_md_table(["Strategy", *years, "2023-26", "2020-26"], yr_ret_rows, [":---"] + ["---:"] * (len(years) + 2)))
    lines.append("")

    lines.append("### 5.2 Annualized Excess Return vs CSI 300 (%) & Max Drawdown (%)")
    lines.append("")
    yr_ex_rows = []
    for lbl, k in yr_strategies:
        if k == "__BENCH__" or k not in strategies:
            continue
        vals = [
            f"{_fmt_pct(_m(k, y).get('ann_excess'), True, 1)} / {_fmt_pct(_m(k, y).get('mdd'), True, 1)}"
            for y in years
        ]
        vals.append(f"{_fmt_pct(_m(k, '2023-2026').get('ann_excess'), True, 1)} / {_fmt_pct(_m(k, '2023-2026').get('mdd'), True, 1)}")
        yr_ex_rows.append([lbl, *vals])
    lines.append(_md_table(["Strategy (AnnEx / MDD)", *years, "2023-26"], yr_ex_rows, [":---"] + ["---:"] * (len(years) + 1)))
    lines.append("")

    # ------------------------------------------------------------------
    # Section 6: Mandatory Stress Tests
    # ------------------------------------------------------------------
    lines.append("## 6. Mandatory Execution & Capacity Stress Tests (2023–2026 OOS)")
    lines.append("")
    lines.append(
        "Evaluates `deal_price = close` vs `next_open`, `0bp` (1× fees only) vs `5bp` (1× realistic slip) vs `10bp` (2× slip = 20bp RT on top of fees), "
        "and real unadjusted `100 股一手` whole-lot rounding at `50万` and `100万` RMB capital."
    )
    lines.append("")

    scen_order = [
        ("close_0bp", "Close, 0bp (1× fee)"),
        ("close_5bp", "Close, +5bp (1× slip)"),
        ("close_10bp_2x", "Close, +10bp (2× slip)"),
        ("open_0bp", "NextOpen, 0bp"),
        ("open_5bp", "NextOpen, +5bp"),
        ("open_10bp_2x", "NextOpen, +10bp (2×)"),
        ("lot_50w_close_5bp", "50万 100股一手 (Close+5bp)"),
        ("lot_100w_close_5bp", "100万 100股一手 (Close+5bp)"),
        ("lot_50w_open_5bp", "50万 100股一手 (Open+5bp)"),
        ("lot_100w_open_5bp", "100万 100股一手 (Open+5bp)"),
    ]

    for cid, cdata in stress.items():
        lines.append(f"### 6.{list(stress.keys()).index(cid) + 1} {cdata['label']}")
        lines.append("")
        srows = []
        for skey, slbl in scen_order:
            sc = cdata["scenarios"].get(skey)
            if not sc:
                continue
            m23 = sc["windows"].get("2023-2026", {})
            m20 = sc["windows"].get("2020-2026", {})
            m25 = sc["windows"].get("2025", {})
            srows.append([
                slbl,
                _fmt_pct(m23.get("tot_ret"), True, 1),
                _fmt_pct(m23.get("ann_excess"), True, 1),
                _fmt_num(m23.get("sharpe"), False, 2),
                _fmt_num(m23.get("ir"), False, 2),
                _fmt_pct(m23.get("mdd"), True, 1),
                _fmt_num(m23.get("calmar"), False, 2),
                _fmt_pct(m23.get("turnover_daily_2way"), False, 1),
                _fmt_pct(m25.get("ann_excess"), True, 1),
                _fmt_pct(m20.get("tot_ret"), True, 1),
            ])
        lines.append(_md_table(
            ["Scenario", "23-26 Ret", "23-26 AnnEx", "Sharpe", "IR", "MDD", "Calmar", "2-Way TO", "2025 AnnEx", "20-26 Ret"],
            srows,
            [":---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        ))
        lines.append("")

    # ------------------------------------------------------------------
    # Section 7: Anti-Leakage & IS-Only Selection Transparency
    # ------------------------------------------------------------------
    lines.append("## 7. Anti-Leakage & IS-Only Selection Audit Trail")
    lines.append("")
    lines.append(f"- **IS Selection Window**: `{audit['is_window_for_all_selection'][0]} ~ {audit['is_window_for_all_selection'][1]}`")
    lines.append(f"- **Untouched OOS Window**: `{audit['oos_window_strictly_untouched'][0]} ~ {audit['oos_window_strictly_untouched'][1]}`")
    lines.append(f"- **CVXPY `λ*` IS Sweep (`2020–2022`, close + 5bp slip)**: selected `λ* = {lam_star}`")
    lines.append("")

    cvx_rows = []
    for r in audit.get("cvxpy_is_selection_table", []):
        cvx_rows.append([
            _fmt_num(r["lam"], False, 2) + (" ★" if r["lam"] == lam_star else ""),
            _fmt_num(r["is_2020_2022_ir"], False, 3),
            _fmt_pct(r["is_2020_2022_ann_excess"], True, 1),
            _fmt_num(r["is_2020_2022_sharpe"], False, 2),
            _fmt_pct(r["is_2020_2022_mdd"], True, 1),
            _fmt_pct(r["is_2020_2022_turnover_2way"], False, 1),
            _fmt_num(r["is_2020_2022_avg_n_eff"], False, 1),
            "Yes" if r["feasible"] else "No",
        ])
    lines.append(_md_table(
        ["λ", "IS IR", "IS AnnEx", "IS Sharpe", "IS MDD", "IS 2-Way TO", "IS N_eff", "Feasible"],
        cvx_rows,
        ["---:", "---:", "---:", "---:", "---:", "---:", "---:", ":---:"],
    ))
    lines.append("")

    output_md_path.parent.mkdir(parents=True, exist_ok=True)
    output_md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[Report] Wrote comparison report to {output_md_path}", flush=True)
    return output_md_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate CSI 300 V2 comparison markdown report")
    p.add_argument("--summary-json", type=Path, default=OUTPUT_DIR / "summary.json")
    p.add_argument("--output-md", type=Path, default=OUTPUT_DIR / "comparison_report.md")
    p.add_argument("--cache-dir", type=Path, default=V2_CACHE_DIR)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    generate_report(args.summary_json.expanduser(), args.output_md.expanduser(), args.cache_dir.expanduser())


if __name__ == "__main__":
    main()
