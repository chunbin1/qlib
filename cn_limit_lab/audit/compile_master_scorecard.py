"""Compile unified apples-to-apples metrics across ALL 4 independently verified tracks
for cn_limit_lab/audit/MASTER_VERIFICATION_REPORT.md."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import pandas as pd

AUDIT_CACHE = Path("/Users/lee/.qlib/cn_limit_lab_cache/audit")
ML_CACHE = Path("/Users/lee/.qlib/cn_limit_lab_cache/micro_limit")
CAT_CACHE = Path("/Users/lee/.qlib/cn_limit_lab_cache/catalyst")
T0_CACHE = Path("/Users/lee/.qlib/cn_limit_lab_cache/t0_multi")
FOR_CACHE = Path("/Users/lee/.qlib/cn_limit_lab_cache/forensics")


def chained_window_metrics(
    nav: pd.Series,
    turn: pd.Series | None = None,
    exp: pd.Series | None = None,
    start: str | None = None,
    end: str | None = None,
) -> dict[str, Any]:
    """Compute exact metrics chaining from previous trading day's close when `start` > first date,
    so Day-1 of OOS (2023-01-03) and Day-1 of each calendar year are NEVER dropped."""
    s_all = pd.to_numeric(nav, errors="coerce").dropna().sort_index()
    if len(s_all) < 2:
        return {"n_days": int(len(s_all))}
    sub = s_all.copy()
    if start:
        sub = sub[sub.index >= pd.Timestamp(start)]
    if end:
        sub = sub[sub.index <= pd.Timestamp(end)]
    if len(sub) < 2:
        return {"n_days": int(len(sub))}

    pos0 = s_all.index.get_loc(sub.index[0])
    if isinstance(pos0, slice):
        pos0 = pos0.start
    elif isinstance(pos0, np.ndarray):
        pos0 = int(np.flatnonzero(pos0)[0])
    prev_i = int(pos0) - 1
    if prev_i >= 0:
        s_ch = pd.concat([s_all.iloc[prev_i : prev_i + 1], sub])
        n_ret_days = len(sub)
    else:
        s_ch = sub
        n_ret_days = len(sub) - 1

    s_norm = s_ch / float(s_ch.iloc[0])
    dr = s_norm.pct_change().iloc[1:].fillna(0.0)
    tot_ret = float(s_norm.iloc[-1] - 1.0)
    cagr_252 = float((1.0 + tot_ret) ** (252.0 / max(n_ret_days, 1)) - 1.0) if tot_ret > -1.0 else -1.0
    vol = float(dr.std(ddof=1) * math.sqrt(252.0)) if len(dr) > 1 else 0.0
    sharpe = float((dr.mean() * 252.0) / vol) if vol > 1e-12 else 0.0
    dd = s_norm / s_norm.cummax() - 1.0
    mdd = float(dd.min())
    calmar = float(cagr_252 / abs(mdd)) if mdd < -1e-9 else 0.0
    out: dict[str, Any] = {
        "n_days": int(len(sub)),
        "cagr": round(cagr_252 * 100.0, 2),
        "tot_ret": round(tot_ret * 100.0, 2),
        "vol": round(vol * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "mdd": round(mdd * 100.0, 2),
        "calmar": round(calmar, 2),
        "max_1d": round(float(dr.max() * 100.0), 2),
        "min_1d": round(float(dr.min() * 100.0), 2),
    }
    if turn is not None:
        out["turn"] = round(float(turn.reindex(sub.index).fillna(0.0).mean() * 252.0), 2)
    if exp is not None:
        out["exp"] = round(float(exp.reindex(sub.index).fillna(0.0).mean() * 100.0), 1)
    return out


def yearly_rets(nav: pd.Series) -> dict[str, float]:
    s = pd.to_numeric(nav, errors="coerce").dropna().sort_index()
    out = {}
    for yr, grp in s.groupby(s.index.year):
        if len(grp) < 5:
            continue
        pos0 = s.index.get_loc(grp.index[0])
        if isinstance(pos0, slice):
            pos0 = pos0.start
        elif isinstance(pos0, np.ndarray):
            pos0 = int(np.flatnonzero(pos0)[0])
        base = float(s.iloc[int(pos0) - 1]) if int(pos0) > 0 else float(grp.iloc[0])
        out[str(yr)] = round(float(grp.iloc[-1] / base - 1.0) * 100.0, 2)
    return out


def stress_win(nav: pd.Series) -> dict[str, float | None]:
    s = pd.to_numeric(nav, errors="coerce").dropna().sort_index()
    def _w(d0: str, d1: str) -> float | None:
        sub = s[(s.index >= pd.Timestamp(d0)) & (s.index <= pd.Timestamp(d1))]
        if len(sub) < 2:
            return None
        pos0 = s.index.get_loc(sub.index[0])
        if isinstance(pos0, slice):
            pos0 = pos0.start
        elif isinstance(pos0, np.ndarray):
            pos0 = int(np.flatnonzero(pos0)[0])
        base = float(s.iloc[int(pos0) - 1]) if int(pos0) > 0 else float(sub.iloc[0])
        return round(float(sub.iloc[-1] / base - 1.0) * 100.0, 2)
    return {
        "covid_20q1": _w("2020-01-20", "2020-03-23"),
        "bear_22h1": _w("2022-01-04", "2022-04-26"),
        "quake_24jf": _w("2024-01-02", "2024-02-08"),
        "st_24apr": _w("2024-04-12", "2024-04-19"),
        "rot_26mj": _w("2026-05-01", "2026-06-30"),
    }


def load_pq_series(path: Path, nav_col: str = "nav", turn_col: str | None = "turnover", exp_col: str | None = "exposure") -> tuple[pd.Series, pd.Series | None, pd.Series | None]:
    df = pd.read_parquet(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df = df.set_index("date").sort_index()
    else:
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df.sort_index()
    nav = df[nav_col].astype(float)
    nav = nav / float(nav.dropna().iloc[0])
    turn = df[turn_col].astype(float) if (turn_col and turn_col in df.columns) else None
    exp = df[exp_col].astype(float) if (exp_col and exp_col in df.columns) else None
    return nav, turn, exp


def main() -> None:
    # Load all canonical verified tracks (25w min5 1x)
    t1_df = pd.read_parquet(T0_CACHE / "t1_cb_tracks_daily.parquet")
    t1_df["date"] = pd.to_datetime(t1_df["date"]).dt.tz_localize(None)
    t1_df = t1_df.set_index("date").sort_index()

    t2_df = pd.read_parquet(T0_CACHE / "t2_etf_tracks_daily.parquet")
    t2_df["date"] = pd.to_datetime(t2_df["date"]).dt.tz_localize(None)
    t2_df = t2_df.set_index("date").sort_index()

    t3_df = pd.read_parquet(T0_CACHE / "t3_spot_centurion_daily.parquet")
    t3_df["date"] = pd.to_datetime(t3_df["date"]).dt.tz_localize(None)
    t3_df = t3_df.set_index("date").sort_index()

    # Load audit JSONs for exact 2x / 50w numbers & notes
    a_for = json.loads((AUDIT_CACHE / "audit_forensics.json").read_text(encoding="utf-8"))
    a_ml = json.loads((AUDIT_CACHE / "audit_micro_limit.json").read_text(encoding="utf-8"))
    a_cat = json.loads((AUDIT_CACHE / "audit_catalyst.json").read_text(encoding="utf-8"))
    a_t12 = json.loads((AUDIT_CACHE / "audit_t0_multi_t1_t2.json").read_text(encoding="utf-8"))
    a_t3 = json.loads((AUDIT_CACHE / "audit_t0_multi_final.json").read_text(encoding="utf-8"))
    t2_res = json.loads((T0_CACHE / "t2_etf_results.json").read_text(encoding="utf-8"))
    t3_res = json.loads((T0_CACHE / "t3_spot_centurion_results.json").read_text(encoding="utf-8"))

    series_map: dict[str, tuple[pd.Series, pd.Series | None, pd.Series | None, bool]] = {}
    # (nav, turn, exp, has_is)
    series_map["Micro_M1_ETFSleeve"] = (*load_pq_series(ML_CACHE / "final_focal_twostage_ms_etfsleeve_25w_min5_1xslip.parquet"), True)
    series_map["Micro_M1_Untimed"] = (*load_pq_series(ML_CACHE / "final_focal_twostage_ms_untimed_25w_min5_1xslip.parquet"), True)
    series_map["Micro_R1_PureRule_ETFSleeve"] = (*load_pq_series(ML_CACHE / "final_pure_rule_k6_etfsleeve_25w_min5_1xslip.parquet"), True)
    series_map["Micro_R2_LF_ETFSleeve"] = (*load_pq_series(ML_CACHE / "final_pure_rule_lf_etfsleeve_25w_min5_1xslip.parquet"), True)
    series_map["Cat_C1_PureRule_Dual20_3y"] = (*load_pq_series(CAT_CACHE / "nav_c1_purerule_dual20_3y_25w_1x_30bps.parquet"), True)
    series_map["Cat_C2_ColabML_Dual20_3y"] = (*load_pq_series(CAT_CACHE / "nav_c2_colabml_dual20_3y_25w_1x_30bps.parquet"), True)
    series_map["Cat_C2_Dual20_GoldNasdaq"] = (*load_pq_series(CAT_CACHE / "nav_c2_colabml_dual20_3y_thermometer_goldnasdaq_25w_1x_30bps.parquet"), True)
    series_map["Cat_C3_STAR_K6_GoldNasdaq"] = (*load_pq_series(CAT_CACHE / "nav_c3_star_k6_catalyst_thermometer_goldnasdaq_25w_1x_30bps.parquet"), False)
    series_map["Cat_C1_ExMicro_0Bot800"] = (*load_pq_series(CAT_CACHE / "nav_c1_purerule_exmicro_25w_1x_30bps.parquet"), True)
    series_map["T1_CB_CreditClean_K8"] = (t1_df["nav__DL_CreditClean_Val165_P138__K8_B16_R5_Full"], t1_df.get("turn__DL_CreditClean_Val165_P138__K8_B16_R5_Full"), None, True)
    series_map["T1_CB_Winner_MA40"] = (t1_df["nav__DL_CreditClean_Val165_P138__K10_B20_R10_MA40"], t1_df.get("turn__DL_CreditClean_Val165_P138__K10_B20_R10_MA40"), None, True)
    series_map["T2_CoreMacro5_ETF"] = (t2_df["nav__CoreMacro_5__K2_S40_E20_SW30_Cash"], t2_df.get("turn__CoreMacro_5__K2_S40_E20_SW30_Cash"), None, True)
    series_map["T3_SpotCenturion_ML"] = (t3_df["nav__SpotCenturion_ML_M80_Mac10_Sat10_LB60"], t3_df["turn__SpotCenturion_ML_M80_Mac10_Sat10_LB60"], None, True)
    series_map["T3_SpotCenturion_ZeroML"] = (t3_df["nav__SpotCenturion_ZeroML_M60_Mac25_Sat15_LB60"], t3_df["turn__SpotCenturion_ZeroML_M60_Mac25_Sat15_LB60"], None, True)
    series_map["T3_UntimedM1_CoreMacro5"] = (t3_df["nav__SpotCenturion_UntimedM1_Plus_CoreMacro5_Lag1"], t3_df["turn__SpotCenturion_UntimedM1_Plus_CoreMacro5_Lag1"], None, True)
    series_map["Bench_CSI300_ETF"] = (t2_df["nav__ETF_510300_SH"], None, None, True)
    series_map["Bench_Gold_ETF"] = (t2_df["nav__ETF_518880_SH"], None, None, True)
    series_map["Bench_Nasdaq_ETF"] = (t2_df["nav__ETF_513100_SH"], None, None, True)

    summary = {}
    ret_oos_dict = {}
    for name, (nav, turn, exp, has_is) in series_map.items():
        m_is = chained_window_metrics(nav, turn, exp, "2020-01-02", "2022-12-30") if has_is else None
        m_oos = chained_window_metrics(nav, turn, exp, "2023-01-03", "2026-12-14")
        m_7y = chained_window_metrics(nav, turn, exp, "2020-01-02", "2026-12-14") if has_is else None
        yr = yearly_rets(nav)
        st = stress_win(nav)
        summary[name] = {
            "is": m_is,
            "oos": m_oos,
            "full_7y": m_7y,
            "yearly": yr,
            "pos_yrs": f"{sum(v > 0 for v in yr.values())}/{len(yr)}",
            "stress": st,
        }
        r = nav.pct_change().dropna()
        ret_oos_dict[name] = r[(r.index >= "2023-01-03") & (r.index <= "2026-12-14")]

    corr_keys = [
        "Micro_M1_ETFSleeve",
        "Micro_R1_PureRule_ETFSleeve",
        "Cat_C2_ColabML_Dual20_3y",
        "Cat_C3_STAR_K6_GoldNasdaq",
        "T1_CB_CreditClean_K8",
        "T2_CoreMacro5_ETF",
        "T3_SpotCenturion_ML",
        "T3_SpotCenturion_ZeroML",
        "Bench_CSI300_ETF",
    ]
    corr_df = pd.DataFrame({k: ret_oos_dict[k] for k in corr_keys}).corr().round(3)

    # Also grab T2-B joint lot results & forensics reference
    t2b = t2_res.get("joint_sc_etf_crisis_replacement_25w", t2_res.get("joint_crisis_replacement", {}))
    out = {
        "compiled_at_utc": pd.Timestamp.utcnow().isoformat(),
        "tracks": summary,
        "oos_corr_matrix": corr_df.to_dict(),
        "t2b_keys": list(t2b.keys()) if isinstance(t2b, dict) else [],
        "t3_detailed_2x_50w": {
            mid: {
                k: {
                    "oos_cagr": v["oos_2023_2026"]["cagr_pct"],
                    "oos_sh": v["oos_2023_2026"]["sharpe"],
                    "oos_mdd": v["oos_2023_2026"]["max_dd_pct"],
                    "full_cagr": v["full_2020_2026"]["cagr_pct"],
                }
                for k, v in mdict.items()
                if k in ("25w_min5_1xSlip", "25w_min5_2xSlip", "50w_mian5_1xSlip", "50w_mian5_2xSlip")
            }
            for mid, mdict in t3_res["detailed_meta_portfolios"].items()
            if mid in (
                "SpotCenturion_ML_M80_Mac10_Sat10_LB60",
                "SpotCenturion_ZeroML_M60_Mac25_Sat15_LB60",
                "SpotCenturion_UntimedM1_Plus_CoreMacro5_Lag1",
                "M1_MetaTF_ML_Top1_S25_SW35",
            )
        },
        "forensics_audit_highlights": {
            "fund_320016_kong_cagr_pct": a_for.get("raw_nav_check", {}).get("kong_cagr_pct"),
            "fund_320016_kong_mdd_pct": a_for.get("raw_nav_check", {}).get("kong_mdd_pct"),
            "ols_2025_alpha_pct": a_for.get("ols_alpha_2025", {}).get("ann_alpha_pct"),
        },
    }
    out_p = AUDIT_CACHE / "master_scorecard_data.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED {out_p}")
    for k, v in summary.items():
        o = v["oos"]
        f7 = v["full_7y"]
        is_c = v["is"]["cagr"] if v["is"] else None
        f7_c = f7["cagr"] if f7 else None
        print(f"{k:30s} | IS={str(is_c):>6s}% | OOS={o['cagr']:+6.2f}% Sh={o['sharpe']:4.2f} MDD={o['mdd']:+6.2f}% Cal={o['calmar']:4.2f} | 7y={str(f7_c):>6s}% | {v['pos_yrs']} | 24JF={v['stress']['quake_24jf']} 26YTD={v['yearly'].get('2026')}")
    print("\nOOS CORR MATRIX:\n", corr_df.to_string())


if __name__ == "__main__":
    main()
