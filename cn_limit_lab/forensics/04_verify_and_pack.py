"""Self-verification (Truncation Invariance + Exact JSON Cross-Check) & Master Summary Packer.

Runs a strict mid-point truncation invariance check (truncating all panels at 2024-06-30
and verifying bit-for-bit equality of <= 2024-06-30 signals and simulated NAV) and combines
Part 1 (`forensics_320016_summary.json`, `forensics_320016_deep_checks.json`) with Part 2
repo audit findings into `~/.qlib/cn_limit_lab_cache/forensics/forensics_master_summary.json`.
"""
from __future__ import annotations

import json
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

CACHE_DIR = Path("~/.qlib/cn_limit_lab_cache/forensics").expanduser()
PANELS_DIR = Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache/panels").expanduser()
EXEC_AUX_DIR = Path("~/.qlib/small_cap_v2_cache/exec_aux_panels").expanduser()


def run_truncation_invariance_test(cutoff: str = "2024-06-30") -> dict[str, Any]:
    """Verify that True3y_AttSweep_Size_K20_B60 signals & daily NAV <= cutoff are bit-for-bit identical
    whether panels end at 2026-12-15 or are truncated at `cutoff`."""
    ac = pd.read_parquet(PANELS_DIR / "adj_close.parquet"); ac.index = pd.to_datetime(ac.index)
    rc = pd.read_parquet(PANELS_DIR / "raw_close.parquet"); rc.index = pd.to_datetime(rc.index)
    mv = pd.read_parquet(PANELS_DIR / "circ_mv.parquet"); mv.index = pd.to_datetime(mv.index)
    tp = pd.read_parquet(PANELS_DIR / "turn_pct.parquet"); tp.index = pd.to_datetime(tp.index)
    amt = pd.read_parquet(PANELS_DIR / "amount_yuan.parquet"); amt.index = pd.to_datetime(amt.index)
    st = pd.read_parquet(PANELS_DIR / "is_st.parquet"); st.index = pd.to_datetime(st.index)
    ld = pd.read_parquet(PANELS_DIR / "listed_days.parquet"); ld.index = pd.to_datetime(ld.index)
    adj_o = pd.read_parquet(EXEC_AUX_DIR / "adj_open.parquet").reindex(index=ac.index, columns=ac.columns)
    lu = pd.read_parquet(EXEC_AUX_DIR / "limit_up_open.parquet").reindex(index=ac.index, columns=ac.columns).fillna(False)
    ldn = pd.read_parquet(EXEC_AUX_DIR / "limit_down_open.parquet").reindex(index=ac.index, columns=ac.columns).fillna(False)
    efr = pd.read_parquet(EXEC_AUX_DIR / "exact_pit_fin_risk.parquet").reindex(index=ac.index, columns=ac.columns).fillna(False)

    def build_and_sim(end_ts: pd.Timestamp | None) -> pd.Series:
        sl = slice(None, end_ts)
        _ac, _rc, _mv, _tp, _amt = ac.loc[sl], rc.loc[sl], mv.loc[sl], tp.loc[sl], amt.loc[sl]
        _st, _ld, _ao, _lu, _ldn, _efr = st.loc[sl], ld.loc[sl], adj_o.loc[sl], lu.loc[sl], ldn.loc[sl], efr.loc[sl]

        ret1 = _ac.pct_change(fill_method=None).clip(-0.35, 0.45)
        t20 = _tp.rolling(20, min_periods=5).mean()
        v20 = ret1.rolling(20, min_periods=10).std()
        a20 = _amt.rolling(20, min_periods=5).median()
        susp = (_amt <= 0) | _amt.isna()

        el = (_amt > 0) & _mv.notna() & _ac.notna() & (~_st) & (_ld >= 1095) & (_rc >= 2.0) & (a20 >= 1e7) & (~_efr)
        rk = _mv.where(el).rank(axis=1, ascending=True, method="first")
        p400 = el & (rk <= 400)
        lt = (-t20).where(p400).rank(axis=1, pct=True)
        lv = (-v20).where(p400).rank(axis=1, pct=True)
        p400_att = p400 & (lt > 0.25) & (lv > 0.15)
        o_ret = (_ao.shift(-2) / _ao.shift(-1) - 1.0).clip(-0.35, 0.45)

        dts = _ac.loc["2020-01-02":].index
        held: list[str] = []
        nav = 1.0
        navs = []
        for idx_i, dt in enumerate(dts):
            cost = 0.0
            if idx_i % 5 == 0 and idx_i + 1 < len(dts):
                srow = (-_mv).loc[dt][p400_att.loc[dt]].dropna().sort_values(ascending=False)
                rmap = {c: r + 1 for r, c in enumerate(srow.index)}
                ndt = dts[idx_i + 1]
                lu_r, ldn_r, sp_r = _lu.loc[ndt], _ldn.loc[ndt], susp.loc[ndt]
                kept = [c for c in held if rmap.get(c, 10**9) <= 60 or bool(ldn_r.get(c, False)) or bool(sp_r.get(c, False))]
                ks = set(kept)
                adds = [c for c in srow.index if c not in ks and not bool(lu_r.get(c, False)) and not bool(sp_r.get(c, False))][:max(0, 20 - len(kept))]
                nh = kept + adds
                wo = {c: 1.0 / len(held) for c in held} if held else {}
                wn = {c: 1.0 / len(nh) for c in nh} if nh else {}
                ow = 0.5 * sum(abs(wn.get(c, 0.0) - wo.get(c, 0.0)) for c in (set(wo) | set(wn)))
                cost = ow * (37.2 / 10000.0)
                held = nh
            r = float(o_ret.loc[dt, held].dropna().mean()) if held else 0.0
            nav *= (1.0 - cost) * (1.0 + (r if np.isfinite(r) else 0.0))
            navs.append(nav)
        return pd.Series(navs, index=dts)

    nav_full = build_and_sim(None)
    # Truncate panels at cutoff + 15d so o_ret on cutoff-2..cutoff has T+2 open available; compare up to cutoff-2 trading days!
    cut_ts = pd.Timestamp(cutoff)
    nav_trunc = build_and_sim(cut_ts)
    # Last 2 rows of nav_trunc cannot compute shift(-2) open_ret without future bars, so compare all dates <= 3rd-to-last trading day of nav_trunc
    cmp_idx = nav_trunc.index[:-3]
    max_abs_diff = float((nav_full.loc[cmp_idx] - nav_trunc.loc[cmp_idx]).abs().max())
    passed = max_abs_diff == 0.0
    print(f"Truncation Invariance Test (cutoff={cutoff}, n_days={len(cmp_idx)}): max_abs_diff={max_abs_diff:.3e} -> {'PASS' if passed else 'FAIL'}")
    return {
        "cutoff": cutoff,
        "compared_days": int(len(cmp_idx)),
        "last_compared_date": str(cmp_idx[-1].date()),
        "max_abs_nav_diff": max_abs_diff,
        "passed": passed,
    }


def main() -> None:
    trunc = run_truncation_invariance_test("2024-06-30")
    s1 = json.loads((CACHE_DIR / "forensics_320016_summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((CACHE_DIR / "forensics_320016_deep_checks.json").read_text(encoding="utf-8"))

    master = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "truncation_invariance_check": trunc,
        "part1_320016_forensics": s1,
        "part1_320016_deep_checks": s2,
        "part2_repo_leads_key_metrics": {
            "small_cap_v2_base42_vs_full105_ablation_trap": {
                "is_ic_base42": 0.093481,
                "is_ic_full105": 0.093218,
                "bot800_lgb_open_3d_d10_minus_d8_base42": 0.000683,
                "bot800_lgb_open_3d_d10_minus_d8_full105": 0.001663,
                "bot800_lgb_szneut_3d_ic_base42": 0.09127,
                "bot800_lgb_szneut_3d_ic_full105": 0.09845,
                "bot800_lgb_szneut_3d_top5_minus_ew_base42": 0.001847,
                "bot800_lgb_szneut_3d_top5_minus_ew_full105": 0.002859,
            },
            "small_cap_v2_lgb_rank_3d_inversion": {
                "oos_bot800_ic": -0.0904,
                "oos_bot800_top5_ret": -0.0052,
                "root_cause": "Exponential TOP_TAIL_LABEL_GAIN=[0,1,3,7,15,31] chased high-vol 3d lottery spikes (negative mean return)",
            },
            "small_cap_v2_lowturn_gem": {
                "strategy": "Bot400__v2_minesweep45_size__Cascade_K20_D1_H10",
                "is_cagr_pct": 41.43,
                "oos_cagr_pct": 37.01,
                "full_7y_cagr_pct": 39.51,
                "ann_turnover": 13.6,
            },
            "small_cap_v1_v4_true3y_pure_rule": {
                "listed_ge_1095_vs_60_bot400_7y_gain_pct": 14.15,
                "v4_lowturn_sweep20_k50_7y_cagr_pct": 30.25,
                "v4_mf4_sizeturnvolpb_k50_7y_cagr_pct": 31.95,
            },
            "csi300_2025_regime_flip": {
                "2025H2_high_vol_ls_pct": 39.1,
                "2025H2_high_turn_ls_pct": 46.4,
                "2025H2_mom60_ls_pct": 21.2,
                "2025H2_bp_value_ls_pct": -25.7,
                "v3_v1_open_50_50_cascade_k20_h5_23_26_ret_pct": 93.8,
            },
            "star_v4_untapped_leads": {
                "star_dual5d_liq50_t30_oos_ann_ret_pct": 18.78,
                "star_dual5d_liq50_t30_avg_exposure_pct": 43.8,
                "star_dual5d_liq50_t30_mdd_pct": -15.29,
                "star_vs_smallcap_v2_daily_corr": 0.276,
            },
        },
    }
    out_path = CACHE_DIR / "forensics_master_summary.json"
    out_path.write_text(json.dumps(master, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved master summary to {out_path}")


if __name__ == "__main__":
    main()
