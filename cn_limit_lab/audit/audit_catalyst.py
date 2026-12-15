"""Independent Gatekeeper Audit for Track 4 (@catalyst).

Verifies all 6 Hard Quant Gatekeepers independently from source code, raw parquets,
Colab metrics, Hithink assets, ETF cross-checks, STAR V4 provenance, and adversarial
future-mutation invariance at 2024-06-28.
"""
from __future__ import annotations

import gc
import json
import math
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
CAT_CODE = REPO / "cn_limit_lab/catalyst"
CAT_CACHE = Path("/Users/lee/.qlib/cn_limit_lab_cache/catalyst")
T0_CACHE = Path("/Users/lee/.qlib/cn_limit_lab_cache/t0_multi")
ML_CACHE = Path("/Users/lee/.qlib/cn_limit_lab_cache/micro_limit")
RAW_DIR = Path("/Users/lee/.qlib/qlib_data/cn_data_full/small_cap_cache")
OUT_JSON = Path("/Users/lee/.qlib/cn_limit_lab_cache/audit/audit_catalyst.json")

sys.path.insert(0, str(REPO / "cn_limit_lab/audit"))
sys.path.insert(0, str(CAT_CODE))

import audit_utils as au
import catalyst_engine as ce
import evaluate_catalyst_final as ecf


def scan_security() -> dict[str, Any]:
    patterns = [
        ("sk_key", re.compile(r"sk-[A-Za-z0-9]{16,}")),
        ("token_eq", re.compile(r"(?i)(api_key|apikey|secret|token|bearer)\s*[:=]\s*['\"][A-Za-z0-9_\-\.]{16,}['\"]")),
        ("presigned", re.compile(r"(?i)(X-Amz-Signature|Signature=[A-Za-z0-9%]{16,}|access_token=[A-Za-z0-9_\-]{12,})")),
        ("colab_url", re.compile(r"https?://[^\s'\"]*(colab|ngrok|trycloudflare|googleusercontent)[^\s'\"]*")),
    ]
    hits: list[dict[str, Any]] = []
    files_scanned = 0
    for root in (CAT_CODE, CAT_CACHE):
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix.lower() not in {".py", ".md", ".json", ".txt", ".sh", ".yaml", ".yml", ".log"}:
                continue
            files_scanned += 1
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pname, rx in patterns:
                for m in rx.finditer(txt):
                    hits.append({"file": str(p), "pattern": pname, "snippet_len": len(m.group(0))})
    return {"files_scanned": files_scanned, "secret_hits_count": len(hits), "hits": hits[:20]}


def audit_colab_oof() -> dict[str, Any]:
    mpath = CAT_CACHE / "catalyst_colab_metrics.json"
    opath = CAT_CACHE / "pred_catalyst_colab_oof.parquet"
    metrics = json.loads(mpath.read_text(encoding="utf-8"))
    oof = pd.read_parquet(opath)
    oof["date"] = pd.to_datetime(oof["date"]).dt.tz_localize(None)

    cal = pd.to_datetime(pd.read_parquet(RAW_DIR / "panels/adj_close.parquet", columns=[]).index).tz_localize(None)
    cal = cal[cal <= pd.Timestamp("2026-12-14")]
    cal_pos = {d: i for i, d in enumerate(cal)}

    fold_audit = metrics.get("purge_gap_audit", [])
    min_gap1 = min((int(x["train_valid_td_gap"]) for x in fold_audit), default=999)
    min_gap2 = min((int(x["valid_test_td_gap"]) for x in fold_audit), default=999)
    # Also independently cross-verify fold date ranges in OOF parquet
    fold_ranges = {}
    for fnm, grp in oof.groupby("fold", sort=True):
        fold_ranges[str(fnm)] = {
            "rows": int(len(grp)),
            "start": str(grp["date"].min().date()),
            "end": str(grp["date"].max().date()),
            "n_dates": int(grp["date"].nunique()),
        }

    # Verify OOF integrity
    n_rows = int(len(oof))
    n_dups = int(oof.duplicated(subset=["date", "code"]).sum())
    nan_counts = {c: int(oof[c].isna().sum()) for c in oof.columns}
    u_dates = sorted(oof["date"].unique())
    date_gaps = pd.Series(u_dates).diff().dt.days.dropna()

    model_ic_summary = {
        k: metrics[k]
        for k in ("device", "cuda_enabled", "elapsed_sec", "selected_is_blend", "blend_is_calibration", "model_summary")
        if k in metrics
    }

    return {
        "n_folds": len(fold_audit),
        "min_td_gap1": min_gap1,
        "min_td_gap2": min_gap2,
        "all_folds_ge_12td": bool(len(fold_audit) == 14 and min_gap1 >= 12 and min_gap2 >= 12),
        "oof_rows": n_rows,
        "oof_cols": list(oof.columns),
        "oof_dups": n_dups,
        "oof_nans": nan_counts,
        "oof_unique_dates": len(u_dates),
        "oof_date_min": str(pd.Timestamp(u_dates[0]).date()),
        "oof_date_max": str(pd.Timestamp(u_dates[-1]).date()),
        "oof_median_cal_day_step": float(date_gaps.median()) if len(date_gaps) else None,
        "metrics_summary": model_ic_summary,
        "purge_gap_audit": fold_audit,
        "oof_fold_ranges": fold_ranges,
    }


def audit_etf_and_hithink() -> dict[str, Any]:
    out: dict[str, Any] = {}
    etf_df = pd.read_parquet(CAT_CACHE / "hithink/defensive_etfs_2019_2026.parquet")
    etf_df["date"] = pd.to_datetime(etf_df["date"]).dt.tz_localize(None)

    # Cross-check vs @t0-multi verified xtdata ETFs
    xt_path = T0_CACHE / "etf_daily_panel.parquet"
    xt_df = pd.read_parquet(xt_path) if xt_path.is_file() else None
    if xt_df is not None and "date" in xt_df.columns:
        xt_df["date"] = pd.to_datetime(xt_df["date"]).dt.tz_localize(None)

    etf_audit = {}
    for tc, g in etf_df.groupby("thscode"):
        g = g.sort_values("date").drop_duplicates("date")
        r_adj = g["adj_close"].pct_change().dropna()
        r_raw = g["raw_close"].pct_change().dropna()
        # Check open vs prev close extreme gaps (limit-up / split check)
        o_gap = (g["adj_open"] / g["adj_close"].shift(1) - 1.0).dropna()
        extreme_gaps = g.loc[o_gap[o_gap.abs() > 0.05].index, ["date", "source", "raw_open", "raw_close", "adj_open", "adj_close"]].copy()
        extreme_gaps["gap_pct"] = (o_gap.loc[extreme_gaps.index] * 100.0).round(2)
        src_counts = g["source"].value_counts().to_dict() if "source" in g.columns else {}
        rec: dict[str, Any] = {
            "n_bars": int(len(g)),
            "start": str(g["date"].min().date()),
            "end": str(g["date"].max().date()),
            "sources": src_counts,
            "max_abs_adj_1d_pct": round(float(r_adj.abs().max() * 100.0), 2),
            "max_abs_raw_1d_pct": round(float(r_raw.abs().max() * 100.0), 2),
            "max_abs_adj_open_gap_pct": round(float(o_gap.abs().max() * 100.0), 2),
            "days_abs_open_gap_gt_9pct": int((o_gap.abs() > 0.09).sum()),
            "zero_amount_days": int((g["amount"].fillna(0) <= 0).sum()),
            "top_open_gaps": [
                {"date": str(r.date.date()), "src": r.source, "gap_pct": float(r.gap_pct), "ro": round(float(r.raw_open), 4), "ao": round(float(r.adj_open), 4)}
                for r in extreme_gaps.reindex(extreme_gaps["gap_pct"].abs().sort_values(ascending=False).index).head(5).itertuples(index=False)
            ],
        }
        # Compare with xtdata if available
        if xt_df is not None:
            sym6 = tc.split(".")[0]
            col_id = "code" if "code" in xt_df.columns else ("symbol" if "symbol" in xt_df.columns else "thscode")
            sub_x = xt_df[xt_df[col_id].astype(str).str.contains(sym6, na=False)].sort_values("date").drop_duplicates("date")
            if not sub_x.empty:
                ao_col = "adj_open" if "adj_open" in sub_x.columns else "open"
                ac_col = "adj_close" if "adj_close" in sub_x.columns else "close"
                ro_col = "raw_open" if "raw_open" in sub_x.columns else ao_col
                m = g.set_index("date")[["adj_close", "adj_open", "raw_open"]].join(
                    sub_x.set_index("date")[[ac_col, ao_col, ro_col]].rename(columns={ac_col: "ac_xt", ao_col: "ao_xt", ro_col: "ro_xt"}),
                    how="inner"
                )
                rc_cat = m["adj_close"].pct_change().dropna()
                rc_xt = m["ac_xt"].pct_change().dropna()
                ro_cat = m["adj_open"].pct_change().dropna()
                ro_xt = m["ao_xt"].pct_change().dropna()
                ov_c = rc_cat.index.intersection(rc_xt.index)
                ov_o = ro_cat.index.intersection(ro_xt.index)
                rec["xt_overlap_days"] = int(len(m))
                rec["xt_adj_close_ret_corr"] = round(float(rc_cat.loc[ov_c].corr(rc_xt.loc[ov_c])), 6)
                rec["xt_adj_close_ret_mad_bps"] = round(float((rc_cat.loc[ov_c] - rc_xt.loc[ov_c]).abs().mean() * 10000.0), 3)
                rec["xt_adj_close_ret_maxdiff_bps"] = round(float((rc_cat.loc[ov_c] - rc_xt.loc[ov_c]).abs().max() * 10000.0), 2)
                rec["xt_adj_open_ret_corr"] = round(float(ro_cat.loc[ov_o].corr(ro_xt.loc[ov_o])), 6)
                rec["xt_adj_open_ret_mad_bps"] = round(float((ro_cat.loc[ov_o] - ro_xt.loc[ov_o]).abs().mean() * 10000.0), 3)
        etf_audit[str(tc)] = rec
    out["etfs"] = etf_audit

    # Inspect Hithink auction parquets & notice audit
    for name in (
        "hithink_auction_opps_202512_202612.parquet",
        "hithink_auction_bench_2024_2026.parquet",
        "hithink_limit_stats_202512_202612.parquet",
        "ths_industry_bars_5y.parquet",
        "ths_stock_industry_snapshot_202612.parquet",
    ):
        p = CAT_CACHE / "hithink" / name
        if p.is_file():
            df = pd.read_parquet(p)
            info: dict[str, Any] = {"rows": int(len(df)), "cols": list(df.columns)}
            if "date" in df.columns:
                dt = pd.to_datetime(df["date"]).dt.tz_localize(None)
                info["date_min"] = str(dt.min().date())
                info["date_max"] = str(dt.max().date())
                info["n_dates"] = int(dt.nunique())
            if "is_before_092505" in df.columns:
                info["pre_092505_pct"] = round(float(df["is_before_092505"].mean() * 100.0), 3)
                info["warn_time_max_pre"] = str(df.loc[df["is_before_092505"], "warn_time_cst"].max())
                info["warn_time_min_post"] = str(df.loc[~df["is_before_092505"], "warn_time_cst"].min()) if (~df["is_before_092505"]).any() else None
            if "tags" in df.columns:
                info["sample_tags"] = df["tags"].value_counts().head(8).to_dict()
            out[name] = info

    na_p = CAT_CACHE / "hithink/hithink_notice_timestamp_audit.json"
    if na_p.is_file():
        out["notice_timestamp_audit"] = json.loads(na_p.read_text(encoding="utf-8"))

    # Inspect STAR V4 pre-trained pkl dates & provenance
    star_dir = Path("/Users/lee/.qlib/models/rolling_star_v2")
    star_info = {}
    if star_dir.is_dir():
        star_info["files"] = sorted(p.name for p in star_dir.iterdir())
        for fn in ("pred_lgb_star_plus_5d.pkl", "pred_lgb_dual20_plus_20d.pkl", "pred_lgb_dual20_pure_5d.pkl"):
            fp = star_dir / fn
            if fp.is_file():
                s = pd.read_pickle(fp).squeeze()
                idx_dt = pd.to_datetime(s.index.get_level_values(0)).tz_localize(None)
                codes_u = s.index.get_level_values(1).unique()
                star_info[fn] = {
                    "rows": int(len(s)),
                    "date_min": str(idx_dt.min().date()),
                    "date_max": str(idx_dt.max().date()),
                    "n_dates": int(idx_dt.nunique()),
                    "n_codes": int(len(codes_u)),
                    "star_code_frac": round(float(sum(str(c).startswith("SH68") for c in codes_u) / max(len(codes_u), 1)), 4),
                    "nan_cnt": int(s.isna().sum()),
                }
    out["star_v4_pkls"] = star_info
    return out


def audit_all_parquets() -> dict[str, Any]:
    pqs = sorted(CAT_CACHE.glob("nav_*.parquet"))
    summary_doc = json.loads((CAT_CACHE / "catalyst_final_summary.json").read_text(encoding="utf-8"))

    rows = []
    anomalies = []
    for p in pqs:
        df = pd.read_parquet(p)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        nav = df["nav"]
        ret = df["ret"]
        n_nan = int(df.isna().sum().sum())
        max_1d = float(ret.max() * 100.0)
        min_1d = float(ret.min() * 100.0)
        is_c3 = p.name.startswith("nav_c3_star")
        m_full = au.compute_window_metrics(nav, df["turnover"], df["exposure"])
        m_oos = au.compute_window_metrics(nav, df["turnover"], df["exposure"], start="2023-01-03", end="2026-12-14")
        m_is = None if is_c3 else au.compute_window_metrics(nav, df["turnover"], df["exposure"], start="2020-01-02", end="2022-12-30")
        yearly = au.compute_yearly_breakdown(nav, df["turnover"], df["exposure"])
        stress = au.compute_stress_windows(nav)
        if n_nan > 0 or max_1d > 21.0 or min_1d < -21.0:
            anomalies.append({"file": p.name, "n_nan": n_nan, "max_1d": max_1d, "min_1d": min_1d})
        rows.append({
            "file": p.name,
            "n_days": int(len(df)),
            "start": str(df.index[0].date()),
            "end": str(df.index[-1].date()),
            "n_nan": n_nan,
            "max_1d_pct": round(max_1d, 2),
            "min_1d_pct": round(min_1d, 2),
            "is_cagr": m_is["cagr_252_pct"] if m_is else None,
            "oos_cagr": m_oos["cagr_252_pct"],
            "oos_mdd": m_oos["mdd_pct"],
            "oos_sharpe": m_oos["sharpe"],
            "oos_calmar": m_oos["calmar"],
            "oos_turn": m_oos.get("ann_turnover"),
            "full_cagr": m_full["cagr_252_pct"],
            "full_mdd": m_full["mdd_pct"],
            "full_sharpe": m_full["sharpe"],
            "annual_returns": {k: v["ret_pct"] for k, v in yearly.items()},
            "stress": stress,
            "avg_stock_exp_pct": round(float(df["stock_exposure"].mean() * 100.0), 1) if "stock_exposure" in df.columns else None,
            "avg_def_exp_pct": round(float(df["def_exposure"].mean() * 100.0), 1) if "def_exposure" in df.columns else None,
            "avg_npos": round(float(df["n_pos"].iloc[1:].mean()), 2) if "n_pos" in df.columns else None,
        })

    # Cross-check key summary JSON numbers vs parquet recomputation
    rec_checks = []
    for t_id, w in summary_doc["track_winners"].items():
        pq_path = CAT_CACHE / f"nav_{t_id.lower()}_25w_1x_30bps.parquet"
        if pq_path.is_file():
            df = pd.read_parquet(pq_path)
            df.index = pd.to_datetime(df.index).tz_localize(None)
            m_oos = ce.compute_metrics(df["nav"], df["turnover"], df["exposure"], start="2023-01-03", end="2026-12-14")
            m_is = ce.compute_metrics(df["nav"], df["turnover"], df["exposure"], start="2020-01-02", end="2022-12-30")
            m_full = ce.compute_metrics(df["nav"], df["turnover"], df["exposure"])
            rec_checks.append({
                "track": t_id,
                "regime": w["regime"],
                "K": w["top_k"],
                "B": w["hold_buffer"],
                "EW": w["ew_harvest_band"],
                "json_is_cagr": w["is_cagr"],
                "pq_is_cagr": m_is["cagr_252_pct"],
                "json_oos_cagr": w["oos_cagr"],
                "pq_oos_cagr": m_oos["cagr_252_pct"],
                "json_7y_cagr": w["full_7y_cagr"],
                "pq_7y_cagr": m_full["cagr_252_pct"],
                "exact_match": (
                    abs(w["is_cagr"] - m_is["cagr_252_pct"]) < 1e-6
                    and abs(w["oos_cagr"] - m_oos["cagr_252_pct"]) < 1e-6
                    and abs(w["full_7y_cagr"] - m_full["cagr_252_pct"]) < 1e-6
                ),
            })

    # Check cross-correlation against @micro-limit M1/R1 and @t0-multi T1/T2
    cross_corr = {}
    ref_curves: dict[str, pd.Series] = {}
    for label, path, col_hint in [
        ("micro_M1_etf", ML_CACHE / "final_m1_focal_twostage_ms_etfsleeve_25w_min5_1x.parquet", "ret"),
        ("micro_M1_untimed", ML_CACHE / "final_m1_focal_twostage_ms_untimed_25w_min5_1x.parquet", "ret"),
        ("micro_R1_etf", ML_CACHE / "final_r1_pure_rule_k6_etfsleeve_25w_min5_1x.parquet", "ret"),
        ("t0_T2_etf", T0_CACHE / "t2_etf_tracks_daily.parquet", None),
        ("t0_T1_cb", T0_CACHE / "t1_cb_tracks_daily.parquet", None),
    ]:
        if path.is_file():
            d = pd.read_parquet(path)
            if "date" in d.columns:
                d = d.set_index(pd.to_datetime(d["date"]).dt.tz_localize(None))
            else:
                d.index = pd.to_datetime(d.index).tz_localize(None)
            if col_hint and col_hint in d.columns:
                ref_curves[label] = d[col_hint].loc["2023-01-03":"2026-12-14"]
            elif "nav" in d.columns:
                ref_curves[label] = d["nav"].pct_change().loc["2023-01-03":"2026-12-14"]
            else:
                for cc in d.columns:
                    if ("CoreMacro_5__K2_S40_E20_SW30_Cash" in cc or "DL_CreditClean_Val165_P138__K8_B16_R5_Full" in cc) and ("25w" in cc or "nav" in cc.lower() or len(d.columns) < 20):
                        ref_curves[label] = d[cc].pct_change().loc["2023-01-03":"2026-12-14"]
                        break

    for fn in [
        "nav_c2_colabml_dual20_3y_25w_1x_30bps.parquet",
        "nav_c2_colabml_dual20_3y_pure_equity_untimed_25w_1x_30bps.parquet",
        "nav_c1_purerule_dual20_3y_25w_1x_30bps.parquet",
        "nav_c1_purerule_dual20_3y_pure_equity_untimed_25w_1x_30bps.parquet",
        "nav_c2_colabml_exmicro_25w_1x_30bps.parquet",
        "nav_c2_colabml_exmicro_pure_equity_untimed_25w_1x_30bps.parquet",
        "nav_c3_star_k6_catalyst_thermometer_goldnasdaq_25w_1x_30bps.parquet",
        "nav_c3_star_k6_catalyst_pure_equity_untimed_25w_1x_30bps.parquet",
    ]:
        fp = CAT_CACHE / fn
        if fp.is_file():
            d = pd.read_parquet(fp)
            d.index = pd.to_datetime(d.index).tz_localize(None)
            r = d["ret"].loc["2023-01-03":"2026-12-14"]
            cm = {}
            for rn, rs in ref_curves.items():
                ov = r.index.intersection(rs.dropna().index)
                if len(ov) >= 60:
                    cm[rn] = round(float(r.loc[ov].corr(rs.loc[ov])), 4)
            cross_corr[fn] = cm

    return {
        "n_parquets": len(pqs),
        "anomalies": anomalies,
        "reconciliations": rec_checks,
        "cross_correlations_oos": cross_corr,
        "summary_doc_highlights": {
            "primary_id": summary_doc["primary_is_selected_champion_id"],
            "pit_audit": summary_doc["pit_audit"],
            "plateau_3x3": summary_doc["plateau_3x3"],
            "star_v4_uncapping_ablation": summary_doc["star_v4_uncapping_ablation"],
            "hithink_5y_ths_320": summary_doc["hithink_5y_ths_320_industry_comparison"],
            "hithink_auction": summary_doc["hithink_morning_auction_and_seal_rate"],
            "truncation_reported": summary_doc["truncation_invariance_check"],
        },
        "all_parquets": rows,
    }


def audit_independent_rerun_and_adversarial_mutation() -> dict[str, Any]:
    """Independently re-run C1 & C2 (plus 2x ETF slip sensitivity & Bot800 overlap check),
    verify 0.000e+00 match to exported parquets, AND mutate all store prices/volumes/ETFs
    strictly AFTER 2024-06-28 to prove zero future leakage!"""
    t0 = time.time()
    hdir = CAT_CACHE / "hithink"
    oof_path = CAT_CACHE / "pred_catalyst_colab_oof.parquet"
    summary_doc = json.loads((CAT_CACHE / "catalyst_final_summary.json").read_text(encoding="utf-8"))

    store = ce.load_catalyst_store(CAT_CACHE, raw_cache_dir=RAW_DIR, hithink_dir=hdir)
    fw = ce.build_feature_workspace(store)
    etf_ch = ce.build_causal_defensive_etf_choice(store)
    exp_therm = ce.build_sentiment_thermometer_exposure(fw["sentiment"], mode="thermometer_weekly_panic")
    exp_full = ce.build_sentiment_thermometer_exposure(fw["sentiment"], mode="full")
    regimes = {
        "Untimed_Full": (exp_full, None),
        "Thermometer_PureCash": (exp_therm, None),
        "Thermometer_GoldNasdaqETF": (exp_therm, etf_ch),
    }

    ml_b1 = ecf.pivot_colab_oof(oof_path, "catalyst_ml_blend", store.cal, store.codes)
    ml_c10 = ecf.pivot_colab_oof(oof_path, "cat_gpu_10d", store.cal, store.codes)
    ml_piv = (0.50 * ml_b1 + 0.50 * ml_c10).astype("float32")

    # 1) Exact rerun check for C1_PureRule_Dual20_3y, C2_ColabML_Dual20_3y, C2_ColabML_ExMicro
    rerun_checks = {}
    etf_2x_checks = {}
    baseline_daily = {}
    for t_id in ("C1_PureRule_Dual20_3y", "C2_ColabML_Dual20_3y", "C2_ColabML_ExMicro"):
        w = summary_doc["track_winners"][t_id]
        pool_name = w["pool"]
        pm = fw["pools"][pool_name]
        if w["kind"] == "pure_rule":
            sc, el, hd = ecf.build_pure_rule_catalyst_score(store, fw, pm, top_m_ind=40, pool_name=pool_name)
        else:
            sc, el, hd = ecf.build_ml_catalyst_score(store, fw, ml_piv, pm, top_m_ind=40, rule_blend_w=0.20, pool_name=pool_name)
        pc = ce.PortfolioConfig(
            top_k=w["top_k"], n_drop=max(1, w["top_k"] // 4), hold_thresh=5, rebal_freq=5,
            max_per_ind=2 if w["top_k"] <= 10 else 3, hold_buffer=w["hold_buffer"], ew_harvest_band=w["ew_harvest_band"],
        )
        exp_u, def_u = regimes[w["regime"]]
        cfg_1x = ce.AccountSimConfig(capital=250_000.0, start_date="2020-01-02", end_date="2026-12-14", slip_rt_bps=30.0, etf_slip_rt_bps=10.0, min_comm=5.0)
        r_1x = ce.run_catalyst_lot_backtest(store, sc, el, hd, pc, cfg_1x, exp_u, def_u)
        baseline_daily[t_id] = r_1x["daily"].copy()

        exp_pq = pd.read_parquet(CAT_CACHE / f"nav_{t_id.lower()}_25w_1x_30bps.parquet")
        exp_pq.index = pd.to_datetime(exp_pq.index).tz_localize(None)
        max_nav_diff = float(np.max(np.abs(r_1x["daily"]["nav_rmb"].to_numpy() - exp_pq["nav_rmb"].to_numpy())))
        rerun_checks[t_id] = {
            "max_abs_nav_rmb_diff": max_nav_diff,
            "stats_1x": r_1x["stats"],
        }

        # Check 2x slippage WITH BOTH stock=60bps AND ETF=20bps (vs reported ETF=10bps)
        cfg_2x_etf10 = ce.AccountSimConfig(capital=250_000.0, start_date="2020-01-02", end_date="2026-12-14", slip_rt_bps=60.0, etf_slip_rt_bps=10.0, min_comm=5.0)
        cfg_2x_etf20 = ce.AccountSimConfig(capital=250_000.0, start_date="2020-01-02", end_date="2026-12-14", slip_rt_bps=60.0, etf_slip_rt_bps=20.0, min_comm=5.0)
        cfg_2x_etf30 = ce.AccountSimConfig(capital=250_000.0, start_date="2020-01-02", end_date="2026-12-14", slip_rt_bps=60.0, etf_slip_rt_bps=30.0, min_comm=5.0)
        r2_10 = ce.run_catalyst_lot_backtest(store, sc, el, hd, pc, cfg_2x_etf10, exp_u, def_u)
        r2_20 = ce.run_catalyst_lot_backtest(store, sc, el, hd, pc, cfg_2x_etf20, exp_u, def_u)
        r2_30 = ce.run_catalyst_lot_backtest(store, sc, el, hd, pc, cfg_2x_etf30, exp_u, def_u)
        etf_2x_checks[t_id] = {
            "stock60_etf10_oos_cagr": r2_10["metrics_oos_2023_2026"]["cagr_252_pct"],
            "stock60_etf20_oos_cagr": r2_20["metrics_oos_2023_2026"]["cagr_252_pct"],
            "stock60_etf30_oos_cagr": r2_30["metrics_oos_2023_2026"]["cagr_252_pct"],
            "stock60_etf20_7y_cagr": r2_20["metrics_full"]["cagr_252_pct"],
            "etf_trades": r2_20["stats"]["etf_trades"],
        }

    # Check Bot800 overlap & median circ_mv of top-K picks for C1/C2 Dual20_3y vs ExMicro!
    mv_rank = fw["mv_rank_asc"]
    pool_profiles = {}
    for t_id in ("C1_PureRule_Dual20_3y", "C2_ColabML_Dual20_3y", "C2_ColabML_Dual20_1y", "C2_ColabML_ExMicro"):
        w = summary_doc["track_winners"][t_id]
        pm = fw["pools"][w["pool"]]
        if w["kind"] == "pure_rule":
            sc, el, _ = ecf.build_pure_rule_catalyst_score(store, fw, pm, top_m_ind=40, pool_name=w["pool"])
        else:
            sc, el, _ = ecf.build_ml_catalyst_score(store, fw, ml_piv, pm, top_m_ind=40, rule_blend_w=0.20, pool_name=w["pool"])
        oos_dates = store.cal[(store.cal >= "2023-01-03") & (store.cal <= "2026-12-14")][::5]
        k = w["top_k"]
        mvs = []
        amts = []
        bot400_hits = 0
        bot800_hits = 0
        star_hits = 0
        tot_picks = 0
        for dt in oos_dates:
            s_row = sc.loc[dt].where(el.loc[dt]).dropna().sort_values(ascending=False).head(k)
            for c in s_row.index:
                tot_picks += 1
                mvs.append(float(store.circ_mv.loc[dt, c]) / 1e8)
                amts.append(float(fw["amt_med20"].loc[dt, c]) / 1e6)
                rk = mv_rank.loc[dt, c]
                if pd.notna(rk) and rk <= 400:
                    bot400_hits += 1
                if pd.notna(rk) and rk <= 800:
                    bot800_hits += 1
                if c.startswith("SH68"):
                    star_hits += 1
        pool_profiles[t_id] = {
            "top_k": k,
            "sampled_oos_picks": tot_picks,
            "median_circ_mv_yi": round(float(np.nanmedian(mvs)), 2) if mvs else None,
            "p25_circ_mv_yi": round(float(np.nanpercentile(mvs, 25)), 2) if mvs else None,
            "median_amt20_m_rmb": round(float(np.nanmedian(amts)), 1) if amts else None,
            "p10_amt20_m_rmb": round(float(np.nanpercentile(amts, 10)), 1) if amts else None,
            "bot400_overlap_pct": round(100.0 * bot400_hits / max(tot_picks, 1), 2),
            "bot800_overlap_pct": round(100.0 * bot800_hits / max(tot_picks, 1), 2),
            "star_share_pct": round(100.0 * star_hits / max(tot_picks, 1), 2),
        }

    # Check delist_haircut=0.50 sensitivity on C2_ColabML_Dual20_3y
    w_c2 = summary_doc["track_winners"]["C2_ColabML_Dual20_3y"]
    sc_c2, el_c2, hd_c2 = ecf.build_ml_catalyst_score(store, fw, ml_piv, fw["pools"][w_c2["pool"]], top_m_ind=40, rule_blend_w=0.20, pool_name=w_c2["pool"])
    pc_c2 = ce.PortfolioConfig(top_k=w_c2["top_k"], n_drop=max(1, w_c2["top_k"] // 4), hold_thresh=5, rebal_freq=5, max_per_ind=2, hold_buffer=w_c2["hold_buffer"], ew_harvest_band=w_c2["ew_harvest_band"])
    cfg_dl = ce.AccountSimConfig(capital=250_000.0, start_date="2020-01-02", end_date="2026-12-14", slip_rt_bps=30.0, min_comm=5.0, delist_haircut=0.50)
    r_dl = ce.run_catalyst_lot_backtest(store, sc_c2, el_c2, hd_c2, pc_c2, cfg_dl, *regimes[w_c2["regime"]])

    # 2) Independent ADVERSARIAL FUTURE-MUTATION TEST strictly after 2024-06-28!
    cut = pd.Timestamp("2024-06-28")
    post = store.cal > cut
    # Mutate all stock prices, volumes, market caps, ETF prices, and ML OOF scores after 2024-06-28!
    store.adj_close.loc[post] *= 2.7
    store.adj_open.loc[post] *= 2.7
    store.raw_close.loc[post] *= 2.7
    store.raw_open.loc[post] *= 2.7
    store.raw_high.loc[post] *= 2.9
    store.raw_low.loc[post] *= 2.4
    store.amount_yuan.loc[post] *= 0.35
    store.turn_pct.loc[post] *= 1.9
    store.circ_mv.loc[post] *= 3.1
    store.adj_ret = store.adj_close.astype("float32").pct_change(fill_method=None)
    for ec, edf in store.etfs.items():
        m_ep = edf.index > cut
        for col in ("raw_open", "raw_close", "adj_open", "adj_close"):
            if col in edf.columns:
                edf.loc[m_ep, col] *= 0.42
    ml_piv_mut = ml_piv.copy()
    ml_piv_mut.loc[post] = -5.0 * ml_piv_mut.loc[post]

    # Recompute entire feature workspace, ETF choice, sentiment exposure, scores, and backtests on MUTATED store!
    fw_m = ce.build_feature_workspace(store)
    etf_m = ce.build_causal_defensive_etf_choice(store)
    exp_therm_m = ce.build_sentiment_thermometer_exposure(fw_m["sentiment"], mode="thermometer_weekly_panic")
    reg_m = {
        "Untimed_Full": (ce.build_sentiment_thermometer_exposure(fw_m["sentiment"], mode="full"), None),
        "Thermometer_PureCash": (exp_therm_m, None),
        "Thermometer_GoldNasdaqETF": (exp_therm_m, etf_m),
    }

    adv_results = {}
    for t_id in ("C1_PureRule_Dual20_3y", "C2_ColabML_Dual20_3y", "C2_ColabML_ExMicro"):
        w = summary_doc["track_winners"][t_id]
        pm_m = fw_m["pools"][w["pool"]]
        if w["kind"] == "pure_rule":
            sc_m, el_m, hd_m = ecf.build_pure_rule_catalyst_score(store, fw_m, pm_m, top_m_ind=40, pool_name=w["pool"])
        else:
            sc_m, el_m, hd_m = ecf.build_ml_catalyst_score(store, fw_m, ml_piv_mut, pm_m, top_m_ind=40, rule_blend_w=0.20, pool_name=w["pool"])
        pc = ce.PortfolioConfig(
            top_k=w["top_k"], n_drop=max(1, w["top_k"] // 4), hold_thresh=5, rebal_freq=5,
            max_per_ind=2 if w["top_k"] <= 10 else 3, hold_buffer=w["hold_buffer"], ew_harvest_band=w["ew_harvest_band"],
        )
        cfg_1x = ce.AccountSimConfig(capital=250_000.0, start_date="2020-01-02", end_date="2026-12-14", slip_rt_bps=30.0, etf_slip_rt_bps=10.0, min_comm=5.0)
        r_m = ce.run_catalyst_lot_backtest(store, sc_m, el_m, hd_m, pc, cfg_1x, *reg_m[w["regime"]])
        pre_idx = baseline_daily[t_id].index <= cut
        diff_nav_rmb = float(np.max(np.abs(baseline_daily[t_id].loc[pre_idx, "nav_rmb"].to_numpy() - r_m["daily"].loc[pre_idx, "nav_rmb"].to_numpy())))
        diff_npos = int(np.max(np.abs(baseline_daily[t_id].loc[pre_idx, "n_pos"].to_numpy() - r_m["daily"].loc[pre_idx, "n_pos"].to_numpy())))
        post_diff = float(np.max(np.abs(baseline_daily[t_id].loc[~pre_idx, "nav_rmb"].to_numpy() - r_m["daily"].loc[~pre_idx, "nav_rmb"].to_numpy())))
        adv_results[t_id] = {
            "pre_cut_days": int(pre_idx.sum()),
            "pre_cut_max_abs_nav_rmb_diff": diff_nav_rmb,
            "pre_cut_max_abs_npos_diff": diff_npos,
            "post_cut_max_abs_nav_rmb_diff": round(post_diff, 2),
            "passed": bool(diff_nav_rmb == 0.0 and diff_npos == 0 and post_diff > 1000.0),
        }

    del store, fw, fw_m
    gc.collect()
    return {
        "elapsed_s": round(time.time() - t0, 1),
        "rerun_exact_match": rerun_checks,
        "etf_2x_slip_sensitivity": etf_2x_checks,
        "pool_profiles_oos": pool_profiles,
        "c2_delist_haircut_50pct": {
            "delist_force_closes": r_dl["stats"]["delist_force_closes"],
            "oos_cagr": r_dl["metrics_oos_2023_2026"]["cagr_252_pct"],
            "full_7y_cagr": r_dl["metrics_full"]["cagr_252_pct"],
        },
        "adversarial_future_mutation_20240628": adv_results,
    }


def main() -> None:
    t0 = time.time()
    sec = scan_security()
    print("[1/4] Security scan:", sec)
    colab = audit_colab_oof()
    print("[2/4] Colab OOF audit:", {k: v for k, v in colab.items() if k != "folds"})
    ht = audit_etf_and_hithink()
    print("[3/4] ETF & Hithink audit:", json.dumps(ht["etfs"], indent=2))
    pqs = audit_all_parquets()
    print("[4a/4] Parquets:", pqs["n_parquets"], "anomalies:", len(pqs["anomalies"]), "reconciliations:", pqs["reconciliations"])
    adv = audit_independent_rerun_and_adversarial_mutation()
    print("[4b/4] Adversarial & rerun:", json.dumps(adv, indent=2))

    report = {
        "audited_at_utc": pd.Timestamp.utcnow().isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "security": sec,
        "colab_oof": colab,
        "etf_and_hithink": ht,
        "parquets": pqs,
        "independent_rerun_and_adversarial": adv,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
