"""Independent Gatekeeper Audit for @t0-multi Pillar T3 (CN Spot-Centurion) & Full Report."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import pandas as pd

REPO = Path("/Users/lee/.gemini/antigravity/worktrees/qlib/new_data_base_strategy")
T0_CODE = REPO / "cn_limit_lab/t0_multi"
T0_CACHE = Path("/Users/lee/.qlib/cn_limit_lab_cache/t0_multi")
ML_CACHE = Path("/Users/lee/.qlib/cn_limit_lab_cache/micro_limit")
OUT_JSON = Path("/Users/lee/.qlib/cn_limit_lab_cache/audit/audit_t0_multi_final.json")

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "cn_limit_lab/audit"))

import audit_utils as au
from cn_limit_lab.t0_multi import run_pillar_t3_meta as t3


def scan_security_and_static() -> dict[str, Any]:
    sec_patterns = [
        ("sk_key", re.compile(r"sk-[A-Za-z0-9]{16,}")),
        ("token_eq", re.compile(r"(?i)(api_key|apikey|secret|token|bearer)\s*[:=]\s*['\"][A-Za-z0-9_\-\.]{16,}['\"]")),
        ("presigned", re.compile(r"(?i)(X-Amz-Signature|Signature=[A-Za-z0-9%]{16,}|access_token=[A-Za-z0-9_\-]{12,})")),
        ("colab_url", re.compile(r"https?://[^\s'\"]*(colab|ngrok|trycloudflare|googleusercontent)[^\s'\"]*")),
    ]
    sec_hits = []
    files_scanned = 0
    for root in (T0_CODE, T0_CACHE):
        for p in root.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in {".py", ".md", ".json", ".txt", ".sh"}:
                continue
            files_scanned += 1
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pname, rx in sec_patterns:
                for m in rx.finditer(txt):
                    sec_hits.append({"file": str(p), "pattern": pname, "len": len(m.group(0))})

    red_flags = au.scan_directory_red_flags(T0_CODE)
    return {
        "files_scanned": files_scanned,
        "secret_hits_count": len(sec_hits),
        "secret_hits": sec_hits[:10],
        "static_red_flags": red_flags,
    }


def main() -> None:
    t0 = time.time()
    sec = scan_security_and_static()
    print("[1/5] Security & static scan:", {k: (len(v) if isinstance(v, list) else v) for k, v in sec.items()})
    if sec["static_red_flags"]:
        print("  Red flags:", sec["static_red_flags"])

    res_doc = json.loads((T0_CACHE / "t3_spot_centurion_results.json").read_text(encoding="utf-8"))
    pq_df = pd.read_parquet(T0_CACHE / "t3_spot_centurion_daily.parquet")
    pq_df["date"] = pd.to_datetime(pq_df["date"]).dt.tz_localize(None)
    pq_df = pq_df.set_index("date").sort_index()

    # 2. Independent parquet recomputation & JSON reconciliation
    nav_cols = [c for c in pq_df.columns if c.startswith("nav__")]
    reconciliations = []
    anomalies = []
    for col in nav_cols:
        mid = col.replace("nav__", "")
        nav = pq_df[col]
        ret = pq_df[f"ret__{mid}"]
        turn = pq_df[f"turn__{mid}"]
        n_nan = int(nav.isna().sum() + ret.isna().sum())
        max_1d = float(ret.max() * 100.0)
        min_1d = float(ret.min() * 100.0)
        if n_nan > 0 or max_1d > 21.0 or min_1d < -21.0:
            anomalies.append({"id": mid, "n_nan": n_nan, "max_1d": max_1d, "min_1d": min_1d})
        m_is = au.compute_window_metrics(nav, turn, start="2020-01-02", end="2022-12-30")
        m_oos = au.compute_window_metrics(nav, turn, start="2023-01-03", end="2026-12-14")
        m_full = au.compute_window_metrics(nav, turn, start="2020-01-02", end="2026-12-14")
        yearly = au.compute_yearly_breakdown(nav, turn)
        stress = au.compute_stress_windows(nav)
        j_det = res_doc["detailed_meta_portfolios"][mid]["25w_min5_1xSlip"]
        reconciliations.append({
            "id": mid,
            "n_days": int(len(nav)),
            "n_nan": n_nan,
            "max_1d_pct": round(max_1d, 2),
            "min_1d_pct": round(min_1d, 2),
            "json_is_cagr": j_det["is_2020_2022"]["cagr_pct"],
            "ind_is_cagr": m_is["cagr_252_pct"],
            "json_oos_cagr": j_det["oos_2023_2026"]["cagr_pct"],
            "ind_oos_cagr": m_oos["cagr_252_pct"],
            "json_oos_mdd": j_det["oos_2023_2026"]["max_dd_pct"],
            "ind_oos_mdd": m_oos["mdd_pct"],
            "json_oos_sharpe": j_det["oos_2023_2026"]["sharpe"],
            "ind_oos_sharpe": m_oos["sharpe"],
            "json_7y_cagr": j_det["full_2020_2026"]["cagr_pct"],
            "ind_7y_cagr": m_full["cagr_252_pct"],
            "exact_match_1bp": (
                abs(j_det["is_2020_2022"]["cagr_pct"] - m_is["cagr_252_pct"]) <= 0.02
                and abs(j_det["oos_2023_2026"]["cagr_pct"] - m_oos["cagr_252_pct"]) <= 0.02
                and abs(j_det["full_2020_2026"]["cagr_pct"] - m_full["cagr_252_pct"]) <= 0.02
            ),
            "yearly_ret_pct": {k: v["ret_pct"] for k, v in yearly.items()},
            "stress": stress,
        })
    print(f"[2/5] Parquet reconciliation: {len(reconciliations)} tracks, anomalies={len(anomalies)}, all_match={all(r['exact_match_1bp'] for r in reconciliations)}")

    # 3. Independent rerun + EXACT 2x micro-limit integer-lot parquet check + Lag1 vs Lag2 check!
    etf_df = pd.read_parquet(T0_CACHE / "etf_daily_panel.parquet", columns=["date"])
    cal = pd.DatetimeIndex(sorted(pd.to_datetime(etf_df["date"]).unique()))
    tracks, regime_df = t3.load_all_verified_pillars(T0_CACHE, cal)

    # Check how closely _read_micro_pq's approximated 2x matches @micro-limit's ACTUAL 2xslip parquets!
    def _load_exact_2x(fname: str) -> pd.Series:
        d = pd.read_parquet(ML_CACHE / fname)
        d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None)
        d = d.set_index("date").sort_index()
        return t3._nav_to_ret(d["nav"], cal).fillna(0.0)

    exact_2x_checks = {}
    tracks_exact2x = dict(tracks)
    for tk, fn25, fn50 in [
        ("Micro_M1_Focal_ETFSleeve", "final_focal_twostage_ms_etfsleeve_25w_min5_2xslip.parquet", "final_focal_twostage_ms_etfsleeve_50w_mian5_2xslip.parquet"),
        ("Micro_R1_PureRuleK6_ETFSleeve", "final_pure_rule_k6_etfsleeve_25w_min5_2xslip.parquet", "final_pure_rule_k6_etfsleeve_50w_mian5_2xslip.parquet"),
        ("Micro_M1_Focal_Untimed", "final_focal_twostage_ms_untimed_25w_min5_2xslip.parquet", None),
    ]:
        p25 = ML_CACHE / fn25
        if p25.is_file():
            r2_exact_25 = _load_exact_2x(fn25)
            r2_exact_50 = _load_exact_2x(fn50) if (fn50 and (ML_CACHE / fn50).is_file()) else None
            tr = tracks[tk]
            nav_approx = (1.0 + tr.ret_2x.loc["2023-01-03":"2026-12-14"]).cumprod()
            nav_exact = (1.0 + r2_exact_25.loc["2023-01-03":"2026-12-14"]).cumprod()
            exact_2x_checks[tk] = {
                "approx_2x_oos_cagr": au.compute_window_metrics(nav_approx)["cagr_252_pct"],
                "exact_2x_oos_cagr": au.compute_window_metrics(nav_exact)["cagr_252_pct"],
                "diff_pct": round(au.compute_window_metrics(nav_exact)["cagr_252_pct"] - au.compute_window_metrics(nav_approx)["cagr_252_pct"], 2),
            }
            tracks_exact2x[tk] = t3.PillarTrack(
                name=tr.name, asset_class=tr.asset_class, ret_1x=tr.ret_1x, ret_2x=r2_exact_25,
                source=tr.source, ret_50w_mian5_1x=tr.ret_50w_mian5_1x, ret_50w_mian5_2x=r2_exact_50,
            )

    # Re-run IS winners on both approx2x and exact2x, plus check Lag1 vs Lag2 on UntimedM1_Plus_CoreMacro5
    w_ml = t3.build_spot_centurion_regime_weights(
        tracks, regime_df, "Micro_M1_Focal_ETFSleeve", "Cat_C2_ColabML_Dual20_3y",
        "T1_CB_CreditClean_Val165", "T2_CoreMacro5_ETF", cal, 0.80, 0.10, 0.10, 60, 0.15
    )
    w_zml = t3.build_spot_centurion_regime_weights(
        tracks, regime_df, "Micro_R1_PureRuleK6_ETFSleeve", "Cat_C1_PureRule_Dual20_3y",
        "T1_CB_CreditClean_Val165", "T2_CoreMacro5_ETF", cal, 0.60, 0.25, 0.15, 60, 0.15
    )
    m1_pq = pd.read_parquet(ML_CACHE / "final_focal_twostage_ms_etfsleeve_25w_min5_1xslip.parquet")
    m1_pq["date"] = pd.to_datetime(m1_pq["date"]).dt.tz_localize(None)
    m1_pq = m1_pq.set_index("date").reindex(cal)
    sc_exp = pd.to_numeric(m1_pq["sc_exposure"], errors="coerce").fillna(1.0).clip(0.0, 1.0)
    w_upg = pd.DataFrame({"Micro_M1_Focal_Untimed": sc_exp, "T2_CoreMacro5_ETF": 1.0 - sc_exp}, index=cal)

    # Exact rerun match vs parquet
    bt_ml_1x = t3.simulate_meta_portfolio(tracks, w_ml, cal, slip_mult=1, account_w=25, min5=True, exec_lag_bars=2)
    bt_zml_1x = t3.simulate_meta_portfolio(tracks, w_zml, cal, slip_mult=1, account_w=25, min5=True, exec_lag_bars=2)
    bt_upg_lag1 = t3.simulate_meta_portfolio(tracks, w_upg, cal, slip_mult=1, account_w=25, min5=True, exec_lag_bars=1)
    bt_upg_lag2 = t3.simulate_meta_portfolio(tracks, w_upg, cal, slip_mult=1, account_w=25, min5=True, exec_lag_bars=2)

    rerun_diffs = {
        "SpotCenturion_ML_1x_max_abs_nav_diff": float((bt_ml_1x["nav"] - pq_df["nav__SpotCenturion_ML_M80_Mac10_Sat10_LB60"]).abs().max()),
        "SpotCenturion_ZeroML_1x_max_abs_nav_diff": float((bt_zml_1x["nav"] - pq_df["nav__SpotCenturion_ZeroML_M60_Mac25_Sat15_LB60"]).abs().max()),
        "UntimedM1_CoreMacro5_Lag1_max_abs_nav_diff": float((bt_upg_lag1["nav"] - pq_df["nav__SpotCenturion_UntimedM1_Plus_CoreMacro5_Lag1"]).abs().max()),
    }

    # Exact 2x meta comparison
    meta_2x_comparison = {}
    for label, w_df, lag_b in [
        ("SpotCenturion_ML_25w_min5", w_ml, 2),
        ("SpotCenturion_ZeroML_25w_min5", w_zml, 2),
        ("UntimedM1_CoreMacro5_Lag1_25w_min5", w_upg, 1),
    ]:
        b_app = t3.simulate_meta_portfolio(tracks, w_df, cal, slip_mult=2, account_w=25, min5=True, exec_lag_bars=lag_b)
        b_ex = t3.simulate_meta_portfolio(tracks_exact2x, w_df, cal, slip_mult=2, account_w=25, min5=True, exec_lag_bars=lag_b)
        meta_2x_comparison[label] = {
            "reported_approx2x_oos_cagr": b_app["oos_2023_2026"]["cagr_pct"],
            "exact_lot_2x_oos_cagr": b_ex["oos_2023_2026"]["cagr_pct"],
            "reported_approx2x_7y_cagr": b_app["full_2020_2026"]["cagr_pct"],
            "exact_lot_2x_7y_cagr": b_ex["full_2020_2026"]["cagr_pct"],
            "oos_diff_pct": round(b_ex["oos_2023_2026"]["cagr_pct"] - b_app["oos_2023_2026"]["cagr_pct"], 2),
        }

    # Check Lag1 vs Lag2 on UntimedM1_Plus_CoreMacro5 AND inspect sc_exposure regime step timing!
    lag_audit = {
        "lag1_is_cagr": bt_upg_lag1["is_2020_2022"]["cagr_pct"],
        "lag1_oos_cagr": bt_upg_lag1["oos_2023_2026"]["cagr_pct"],
        "lag1_7y_cagr": bt_upg_lag1["full_2020_2026"]["cagr_pct"],
        "lag1_oos_mdd": bt_upg_lag1["oos_2023_2026"]["max_dd_pct"],
        "lag2_is_cagr": bt_upg_lag2["is_2020_2022"]["cagr_pct"],
        "lag2_oos_cagr": bt_upg_lag2["oos_2023_2026"]["cagr_pct"],
        "lag2_7y_cagr": bt_upg_lag2["full_2020_2026"]["cagr_pct"],
        "lag2_oos_mdd": bt_upg_lag2["oos_2023_2026"]["max_dd_pct"],
        "note": "sc_exposure[t-1] in micro_limit parquet was already executed at Open[t-1] from Close[t-2] regime signal (effective 1-bar signal->open + 1-bar open->close lag before earning ret[t]); Lag2 adds an extra full day delay.",
    }
    print("[3/5] Exact 2x & Lag audit:", json.dumps({"exact_2x_pillars": exact_2x_checks, "meta_2x_cmp": meta_2x_comparison, "lag_audit": lag_audit}, indent=2))

    # 4. Independent Adversarial Future-Mutation Test at 2024-06-28!
    cut = pd.Timestamp("2024-06-28")
    post = cal > cut
    tracks_mut = {}
    for k, tr in tracks.items():
        r1m = tr.ret_1x.copy()
        r2m = tr.ret_2x.copy()
        r1m.loc[post] = (-2.5 * r1m.loc[post].fillna(0.0) + 0.015).clip(-0.18, 0.18)
        r2m.loc[post] = (-2.5 * r2m.loc[post].fillna(0.0) + 0.015).clip(-0.18, 0.18)
        tracks_mut[k] = t3.PillarTrack(k, tr.asset_class, r1m, r2m, tr.source, tr.ret_50w_mian5_1x, tr.ret_50w_mian5_2x)

    w_ml_m = t3.build_spot_centurion_regime_weights(
        tracks_mut, regime_df, "Micro_M1_Focal_ETFSleeve", "Cat_C2_ColabML_Dual20_3y",
        "T1_CB_CreditClean_Val165", "T2_CoreMacro5_ETF", cal, 0.80, 0.10, 0.10, 60, 0.15
    )
    w_zml_m = t3.build_spot_centurion_regime_weights(
        tracks_mut, regime_df, "Micro_R1_PureRuleK6_ETFSleeve", "Cat_C1_PureRule_Dual20_3y",
        "T1_CB_CreditClean_Val165", "T2_CoreMacro5_ETF", cal, 0.60, 0.25, 0.15, 60, 0.15
    )
    tf_pillars_ml = ["Micro_M1_Focal_Untimed", "Cat_C2_ColabML_Dual20_3y", "Cat_C3_STAR_K6_OOS", "Base_CSI300_V3V1", "T1_CB_CreditClean_Val165", "T2_CoreMacro5_ETF"]
    cfg_tf1 = t3.MetaThreeFactorCfg(bias_n=15, mom_day=20, slope_n=25, eff_n=20, switch_val=0.35, top_n=1, rebal_freq=5)
    w_tf_orig = t3.compute_meta_three_factor_weights(tracks, tf_pillars_ml, "T2_CoreMacro5_ETF", cfg_tf1, cal)
    w_tf_mut = t3.compute_meta_three_factor_weights(tracks_mut, tf_pillars_ml, "T2_CoreMacro5_ETF", cfg_tf1, cal)

    bt_ml_m = t3.simulate_meta_portfolio(tracks_mut, w_ml_m, cal, slip_mult=1, account_w=25, min5=True, exec_lag_bars=2)
    bt_zml_m = t3.simulate_meta_portfolio(tracks_mut, w_zml_m, cal, slip_mult=1, account_w=25, min5=True, exec_lag_bars=2)
    bt_tf_orig = t3.simulate_meta_portfolio(tracks, w_tf_orig, cal, slip_mult=1, account_w=25, min5=True, exec_lag_bars=2)
    bt_tf_mut = t3.simulate_meta_portfolio(tracks_mut, w_tf_mut, cal, slip_mult=1, account_w=25, min5=True, exec_lag_bars=2)

    adv_mut = {}
    for name, b0, b1 in [
        ("SpotCenturion_ML", bt_ml_1x, bt_ml_m),
        ("SpotCenturion_ZeroML", bt_zml_1x, bt_zml_m),
        ("MetaTF_ML_Top1", bt_tf_orig, bt_tf_mut),
    ]:
        pre = b0["nav"].index <= cut
        pre_diff = float((b0["nav"].loc[pre] - b1["nav"].loc[pre]).abs().max())
        post_diff = float((b0["nav"].loc[~pre] - b1["nav"].loc[~pre]).abs().max())
        adv_mut[name] = {
            "pre_cut_days": int(pre.sum()),
            "pre_cut_max_abs_nav_diff": pre_diff,
            "post_cut_max_abs_nav_diff": round(post_diff, 4),
            "passed": bool(pre_diff == 0.0 and post_diff > 0.5),
        }
    print("[4/5] Adversarial future-mutation 2024-06-28:", json.dumps(adv_mut, indent=2))

    # 5. Check IS selection discipline (verify _pick_is_best genuinely picked IS max, not OOS!)
    is_sel_audit = {}
    for grid_key, win_key in [
        ("plateau_3x3_spot_centurion_ml", "is_winner_spot_centurion_ml"),
        ("plateau_3x3_spot_centurion_zeroml", "is_winner_spot_centurion_zeroml"),
    ]:
        g = pd.DataFrame(res_doc[grid_key])
        ok = g[g["is_mdd_pct"] >= -25.0]
        sc = ok["is_sharpe"] + 0.02 * ok["is_cagr_pct"] + 0.15 * ok["is_calmar"]
        best_id = str(ok.loc[sc.idxmax(), "id"])
        rep_id = str(res_doc[win_key]["id"])
        is_sel_audit[grid_key] = {
            "recomputed_is_winner": best_id,
            "reported_is_winner": rep_id,
            "matches": best_id == rep_id,
            "n_grid_positive_oos": int((g["oos_cagr_pct"] > 0).sum()),
            "n_grid_total": int(len(g)),
            "oos_cagr_range": [float(g["oos_cagr_pct"].min()), float(g["oos_cagr_pct"].max())],
            "oos_sharpe_range": [float(g["oos_sharpe"].min()), float(g["oos_sharpe"].max())],
        }
    print("[5/5] IS selection & plateau audit:", json.dumps(is_sel_audit, indent=2))

    report = {
        "audited_at_utc": pd.Timestamp.utcnow().isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "security_and_static": sec,
        "anomalies": anomalies,
        "reconciliations": reconciliations,
        "rerun_exact_diffs": rerun_diffs,
        "exact_2x_pillars": exact_2x_checks,
        "meta_2x_approx_vs_exact": meta_2x_comparison,
        "lag1_vs_lag2_audit": lag_audit,
        "adversarial_future_mutation_20240628": adv_mut,
        "is_selection_and_plateau": is_sel_audit,
        "hub_v2_parity_exists": (T0_CACHE / "hub_v2_t0_parity.json").is_file(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
