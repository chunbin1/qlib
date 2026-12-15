"""Programmatic Markdown Table & Scorecard Builder for `REPORT_MICRO_LIMIT.md`.

Eliminates any risk of manual transcription typos by rendering verified JSON metrics directly
from `/Users/lee/.qlib/cn_limit_lab_cache/micro_limit/*.json`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CACHE_DIR = Path("/Users/lee/.qlib/cn_limit_lab_cache/micro_limit")


def fmt_pct(v: Any) -> str:
    return "—" if v is None else f"{float(v):+.2f}%"


def fmt_num(v: Any, d: int = 2) -> str:
    return "—" if v is None else f"{float(v):.{d}f}"


def render_stress_md(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Account / Fee / Slippage | IS CAGR | IS Sh | IS MDD | OOS CAGR | OOS Sh | OOS MDD | OOS Cal | 7y CAGR | 7y Sh | Turn | Fees (RMB) | LimUp Skips | LimDn Locks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        st = r.get("stats", {})
        lines.append(
            f"| `{r['name']}` | {fmt_pct(r['is_cagr'])} | {fmt_num(r['is_sh'])} | {fmt_pct(r['is_mdd'])} | "
            f"**{fmt_pct(r['oos_cagr'])}** | {fmt_num(r['oos_sh'])} | {fmt_pct(r['oos_mdd'])} | {fmt_num(r['oos_cal'])} | "
            f"{fmt_pct(r['full_cagr'])} | {fmt_num(r['full_sh'])} | {fmt_num(r['oos_turn'], 1)}x | "
            f"{st.get('total_fees_rmb', 0):,.0f} | {st.get('lim_up_skips', 0)} | {st.get('lim_dn_locks', 0)} |"
        )
    return "\n".join(lines)


def render_yearly_md(named_rows: list[tuple[str, dict[str, Any]]]) -> str:
    years = ["2020", "2021", "2022", "2023", "2024", "2025", "2026"]
    hdr = "| Strategy | " + " | ".join(years) + " | Q24 Jan-Feb | Reb24 Feb-Mar | May-Jun 26 |"
    sep = "|---|" + "---:|" * (len(years) + 3)
    lines = [hdr, sep]
    for lbl, r in named_rows:
        ann = r.get("annual", {})
        mdd = r.get("annual_mdd", {})
        cells = []
        for y in years:
            rv = ann.get(y)
            mv = mdd.get(y)
            if rv is None:
                cells.append("—")
            elif mv is not None:
                cells.append(f"{rv:+.1f}% ({mv:.1f}%)")
            else:
                cells.append(f"{rv:+.1f}%")
        lines.append(
            f"| `{lbl}` | "
            + " | ".join(cells)
            + f" | {fmt_pct(r.get('q24_jf'))} | {fmt_pct(r.get('rebound_24fm'))} | {fmt_pct(r.get('may_jun_26'))} |"
        )
    return "\n".join(lines)


def render_plateau_md(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Grid Cell | IS CAGR | IS Sh | OOS CAGR | OOS Sh | OOS MDD | OOS Cal | 7y CAGR | Turn |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['name']}` | {fmt_pct(r['is_cagr'])} | {fmt_num(r['is_sh'])} | "
            f"**{fmt_pct(r['oos_cagr'])}** | {fmt_num(r['oos_sh'])} | {fmt_pct(r['oos_mdd'])} | "
            f"{fmt_num(r['oos_cal'])} | {fmt_pct(r['full_cagr'])} | {fmt_num(r['oos_turn'], 1)}x |"
        )
    return "\n".join(lines)


def main() -> None:
    final_js = json.loads((CACHE_DIR / "final_synthesis_results.json").read_text(encoding="utf-8"))
    axis_a = json.loads((CACHE_DIR / "axis_a_results.json").read_text(encoding="utf-8"))
    axis_b = json.loads((CACHE_DIR / "axis_b_results.json").read_text(encoding="utf-8"))
    axis_c = json.loads((CACHE_DIR / "axis_c_results.json").read_text(encoding="utf-8"))
    audit = json.loads((CACHE_DIR / "gatekeeper_self_audit.json").read_text(encoding="utf-8"))

    pure_c = final_js["champions"]["pure_rule_lf"]
    focal_c = final_js["champions"]["focal_ml_hybrid"]

    out_md = []
    out_md.append("## Verified Summary Tables Snapshot\n")
    out_md.append("### 1. Pure-Rule Low-Friction Timed Stress Matrix (ETF Crisis-Alpha Sleeve)")
    out_md.append(render_stress_md(pure_c["etf_sleeve_stress_matrix"]))
    out_md.append("\n### 2. Pure-Rule Low-Friction Timed Stress Matrix (Overall IS Sleeve)")
    out_md.append(render_stress_md(pure_c["stress_matrix"]))
    out_md.append("\n### 3. Focal Full106 ML+Rule Timed Stress Matrix (ETF Crisis-Alpha Sleeve)")
    out_md.append(render_stress_md(focal_c["etf_sleeve_stress_matrix"]))
    out_md.append("\n### 4. Focal Full106 ML+Rule Timed Stress Matrix (Overall IS Sleeve)")
    out_md.append(render_stress_md(focal_c["stress_matrix"]))

    yearly_list = [
        ("PureRule_Untimed", [r for r in pure_c["overlay_matrix"] if r["name"] == "C0_Untimed_100"][0]),
        (f"PureRule_Timed_ETF ({pure_c['etf_sleeve_winner_name']})", pure_c["etf_sleeve_winner_metrics"]),
        (f"PureRule_Timed_IS ({pure_c['timed_winner_name']})", pure_c["timed_winner_metrics"]),
        ("FocalFull106_Untimed", [r for r in focal_c["overlay_matrix"] if r["name"] == "C0_Untimed_100"][0]),
        (f"FocalFull106_Timed_ETF ({focal_c['etf_sleeve_winner_name']})", focal_c["etf_sleeve_winner_metrics"]),
        (f"FocalFull106_Timed_IS ({focal_c['timed_winner_name']})", focal_c["timed_winner_metrics"]),
        ("PureRule_K6_Timed_GoldBond", [r for r in axis_c["pure_rule"]["overlay_sleeve_matrix"] if r["name"] == "C4_PanicVBot_RelStrBleed0__S4_PureGoldBond_ETF"][0]),
    ]
    out_md.append("\n### 5. Yearly Returns & (Yearly MaxDD) + Crisis/Rebound Sub-Windows (25w min5 30bps)")
    out_md.append(render_yearly_md(yearly_list))

    out_md.append("\n### 6. Pure-Rule 3x3 Alpha Plateau")
    out_md.append(render_plateau_md(pure_c["alpha_plateau_3x3"]))
    out_md.append("\n### 7. Focal Full106 ML+Rule 3x3 Alpha Plateau")
    out_md.append(render_plateau_md(focal_c["alpha_plateau_3x3"]))
    out_md.append("\n### 8. Axis C Crash-Brake x V-Bottom 3x3 Plateau")
    out_md.append(render_plateau_md(axis_c["pure_rule"]["brake_vbottom_plateau_3x3"]))

    out_md.append("\n### 9. Gatekeeper Self-Audit JSON")
    out_md.append("```json\n" + json.dumps(audit, indent=2, ensure_ascii=False) + "\n```")

    snap_path = CACHE_DIR / "_verified_tables_snapshot.md"
    snap_path.write_text("\n\n".join(out_md), encoding="utf-8")
    print(f"Wrote {snap_path} ({snap_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
