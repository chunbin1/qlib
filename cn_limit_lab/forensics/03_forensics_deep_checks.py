"""Deep-dive forensic checks for 320016 (Part 1B):
1. Board composition of 320016 vs All-A Bot400/Bot800 + 2025 board attribution (Main vs ChiNext vs STAR).
2. Buffered Kong-style pure-rule concentration sweep (K=5, 10, 20, 50, 250; Buffer=3K; Weekly R5/R10)
   strictly split IS (2020-2022) vs OOS (2023-2026), with 30bps & 60bps RT slippage.
3. Exact 320016 unshackling counterfactual with real CSI300 V3+V1 & Gold/Cash defensive sleeve.
4. Exact 2025 month-by-month attribution of 320016 vs Bot400/Bot800 (why +13.6% alpha & -13.7% MDD).
"""
from __future__ import annotations

import json
import math
import os
import warnings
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
DAILY_CURVES = CACHE_DIR / "daily_aligned_curves.parquet"
HOLDINGS_ENRICHED = CACHE_DIR / "holdings_enriched.parquet"
CSI300_V3_JSON = Path("/Users/lee/code/qlib/outputs/csi300_v2/v3_summary.json")


def perf_metrics(nav: pd.Series, start: str | None = None, end: str | None = None) -> dict[str, Any]:
    s = nav.dropna().sort_index()
    if start:
        s = s.loc[s.index >= pd.Timestamp(start)]
    if end:
        s = s.loc[s.index <= pd.Timestamp(end)]
    if len(s) < 2:
        return {"n_days": len(s)}
    s = s / float(s.iloc[0])
    rets = s.pct_change().dropna()
    tot = float(s.iloc[-1] - 1.0)
    n_days = len(rets)
    cagr = float((s.iloc[-1]) ** (252.0 / n_days) - 1.0) if n_days > 0 and s.iloc[-1] > 0 else float("nan")
    vol = float(rets.std() * math.sqrt(252.0)) if n_days > 1 else float("nan")
    sharpe = float((rets.mean() * 252.0) / (vol + 1e-12)) if np.isfinite(vol) and vol > 0 else float("nan")
    dd = s / s.cummax() - 1.0
    mdd = float(dd.min())
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-9 and np.isfinite(cagr) else float("nan")
    return {
        "total_ret_pct": round(tot * 100.0, 2),
        "cagr_252_pct": round(cagr * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "calmar": round(calmar, 2),
    }


def board_of_qlib(code: str) -> str:
    if code.startswith(("SH688", "SH689")):
        return "STAR_688"
    if code.startswith("SZ30"):
        return "ChiNext_30"
    if code.startswith(("SH60", "SZ00")):
        return "Main"
    return "Other"


def main() -> None:
    curves = pd.read_parquet(DAILY_CURVES)
    hold = pd.read_parquet(HOLDINGS_ENRICHED)

    ac = pd.read_parquet(PANELS_DIR / "adj_close.parquet")
    ac.index = pd.to_datetime(ac.index)
    raw_o = pd.read_parquet(PANELS_DIR / "raw_open.parquet")
    raw_o.index = pd.to_datetime(raw_o.index)
    raw_c = pd.read_parquet(PANELS_DIR / "raw_close.parquet")
    raw_c.index = pd.to_datetime(raw_c.index)
    circ_mv = pd.read_parquet(PANELS_DIR / "circ_mv.parquet")
    circ_mv.index = pd.to_datetime(circ_mv.index)
    turn_pct = pd.read_parquet(PANELS_DIR / "turn_pct.parquet")
    turn_pct.index = pd.to_datetime(turn_pct.index)
    amt = pd.read_parquet(PANELS_DIR / "amount_yuan.parquet")
    amt.index = pd.to_datetime(amt.index)
    is_st = pd.read_parquet(PANELS_DIR / "is_st.parquet")
    is_st.index = pd.to_datetime(is_st.index)
    listed = pd.read_parquet(PANELS_DIR / "listed_days.parquet")
    listed.index = pd.to_datetime(listed.index)
    fin_risk = pd.read_parquet(PANELS_DIR / "pit_fin_risk.parquet")
    fin_risk.index = pd.to_datetime(fin_risk.index)

    # 1. Board Mix of 320016 vs All-A Bot800 & 2025 Board Returns inside Bot800
    print("=== 1. BOARD OVERWEIGHT CHECK (320016 vs All-A Bot800) ===")
    ret1 = ac.pct_change(fill_method=None).clip(-0.35, 0.45)
    base_elig = (amt > 0) & circ_mv.notna() & ac.notna() & (~is_st) & (listed >= 60)
    mv_rk = circ_mv.where(base_elig).rank(axis=1, ascending=True, method="first")
    bot800_mask = mv_rk <= 800

    board_map = {c: board_of_qlib(c) for c in ac.columns}
    board_series = pd.Series(board_map)
    board_compare = {}
    for q in ("2023Q2", "2023Q4", "2024Q2", "2024Q4", "2025Q2", "2025Q4", "2026Q2"):
        sub = hold[hold["quarter"] == q]
        tdt = pd.Timestamp(sub["trade_date"].iloc[0])
        b800_cols = bot800_mask.loc[tdt]
        b800_codes = b800_cols[b800_cols].index
        b800_dist = (board_series.reindex(b800_codes).value_counts(normalize=True) * 100.0).round(1).to_dict()
        f_dist = (sub["board"].value_counts(normalize=True) * 100.0).round(1).to_dict()
        # Also weight-based board share for 320016
        f_wdist = (sub.groupby("board")["hold_ratio_pct"].sum() / sub["hold_ratio_pct"].sum() * 100.0).round(1).to_dict()
        board_compare[q] = {"fund_cnt_pct": f_dist, "fund_wt_pct": f_wdist, "bot800_cnt_pct": b800_dist}
        f_20cm = f_wdist.get("ChiNext_30", 0) + f_wdist.get("STAR_688", 0)
        b_20cm = b800_dist.get("ChiNext_30", 0) + b800_dist.get("STAR_688", 0)
        print(f"  {q}: 320016 20cm(Wt)={f_20cm:5.1f}% (Chi={f_wdist.get('ChiNext_30',0):4.1f}% STAR={f_wdist.get('STAR_688',0):4.1f}%) vs Bot800 20cm={b_20cm:5.1f}% (Chi={b800_dist.get('ChiNext_30',0):4.1f}% STAR={b800_dist.get('STAR_688',0):4.1f}%) | OW={f_20cm-b_20cm:+5.1f}%")

    # 2023-2026 yearly return by board inside Bot800 (strictly causal T-1 -> T)
    print("\n=== 2. YEARLY RETURN INSIDE BOT800 BY BOARD & BY LOW-TURNOVER/LOW-VOL ===")
    bot800_lag = bot800_mask.shift(1, fill_value=False)
    turn20 = turn_pct.rolling(20, min_periods=5).mean()
    vol20 = ret1.rolling(20, min_periods=10).std()
    turn_rk_800 = turn20.where(bot800_mask).rank(axis=1, pct=True)
    vol_rk_800 = vol20.where(bot800_mask).rank(axis=1, pct=True)

    sub_curves = {}
    for bname in ("Main", "ChiNext_30", "STAR_688"):
        bcols = [c for c in ac.columns if board_map[c] == bname]
        r_b = ret1[bcols].where(bot800_lag[bcols]).mean(axis=1).fillna(0.0)
        sub_curves[f"Bot800_{bname}"] = (1.0 + r_b).cumprod()
    # LowTurn (<=40%ile) & LowVol (<=40%ile) vs HighTurn (>=60%ile) inside Bot800
    m_lt = (turn_rk_800 <= 0.40).shift(1, fill_value=False)
    m_ht = (turn_rk_800 >= 0.60).shift(1, fill_value=False)
    m_lv = (vol_rk_800 <= 0.40).shift(1, fill_value=False)
    m_lt_lv = ((turn_rk_800 <= 0.50) & (vol_rk_800 <= 0.50)).shift(1, fill_value=False)
    sub_curves["Bot800_LowTurn40"] = (1.0 + ret1.where(m_lt).mean(axis=1).fillna(0.0)).cumprod()
    sub_curves["Bot800_HighTurn40"] = (1.0 + ret1.where(m_ht).mean(axis=1).fillna(0.0)).cumprod()
    sub_curves["Bot800_LowVol40"] = (1.0 + ret1.where(m_lv).mean(axis=1).fillna(0.0)).cumprod()
    sub_curves["Bot800_LowTurn50_LowVol50"] = (1.0 + ret1.where(m_lt_lv).mean(axis=1).fillna(0.0)).cumprod()

    board_yearly = {}
    for nm, nav_s in sub_curves.items():
        board_yearly[nm] = {}
        row_str = f"  {nm:<26s}"
        for yr, s_dt, e_dt in [
            ("2023", "2023-02-21", "2023-12-29"),
            ("2024", "2024-01-02", "2024-12-31"),
            ("2025", "2025-01-02", "2025-12-31"),
            ("2026", "2026-01-05", "2026-12-14"),
        ]:
            m = perf_metrics(nav_s, s_dt, e_dt)
            board_yearly[nm][yr] = m
            row_str += f" | {yr}:{m['total_ret_pct']:+6.1f}%(DD{m['mdd_pct']:5.1f}%)"
        print(row_str)

    # 3. 2025 Month-by-Month 320016 vs Bot400 & Bot800 & LowTurn_LowVol
    print("\n=== 3. 2025 MONTHLY ATTRIBUTION (320016 vs Bot400 vs Bot800_LowTurn50_LowVol50) ===")
    m_df = pd.DataFrame(
        {
            "F320016": curves["F320016"],
            "Bot400": curves["Bot400_EW"],
            "Bot800": curves["Bot800_EW"],
            "LowTurn_LowVol": sub_curves["Bot800_LowTurn50_LowVol50"],
            "STAR_800": sub_curves["Bot800_STAR_688"],
            "ChiNext_800": sub_curves["Bot800_ChiNext_30"],
            "Main_800": sub_curves["Bot800_Main"],
        }
    ).loc["2024-12-31":"2025-12-31"].dropna()
    monthly_2025 = {}
    m_end = m_df.resample("ME").last().pct_change().dropna() * 100.0
    for dt, row in m_end.iterrows():
        ym = dt.strftime("%Y-%m")
        monthly_2025[ym] = {k: round(float(v), 2) for k, v in row.items()}
        diff = row["F320016"] - row["Bot400"]
        print(
            f"  {ym} | 320016={row['F320016']:+6.2f}% Bot400={row['Bot400']:+6.2f}% (α={diff:+5.2f}%) | "
            f"LT+LV={row['LowTurn_LowVol']:+6.2f}% Main={row['Main_800']:+6.2f}% Chi={row['ChiNext_800']:+6.2f}% STAR={row['STAR_800']:+6.2f}%"
        )

    # 4. Buffered Pure-Rule Kong Concentration Sweep (Hold Buffer B = 3*K, Weekly R5 & Biweekly R10, 30bps & 60bps RT)
    print("\n=== 4. BUFFERED PURE-RULE KONG-STYLE CONCENTRATION SWEEP (ZERO ML, NextOpen, Exact ±10%/±20% Exec Aux) ===")
    adj_o = pd.read_parquet(EXEC_AUX_DIR / "adj_open.parquet").reindex(index=ac.index, columns=ac.columns)
    lim_up_open = pd.read_parquet(EXEC_AUX_DIR / "limit_up_open.parquet").reindex(index=ac.index, columns=ac.columns).fillna(False)
    lim_dn_open = pd.read_parquet(EXEC_AUX_DIR / "limit_down_open.parquet").reindex(index=ac.index, columns=ac.columns).fillna(False)
    exact_fin_risk = pd.read_parquet(EXEC_AUX_DIR / "exact_pit_fin_risk.parquet").reindex(index=ac.index, columns=ac.columns).fillna(False)
    susp_panel = (amt <= 0) | amt.isna()
    open_ret = (adj_o.shift(-2) / adj_o.shift(-1) - 1.0).clip(-0.35, 0.45)

    amt_med20 = amt.rolling(20, min_periods=5).median()
    safe_elig = (
        (amt > 0) & circ_mv.notna() & ac.notna() & (~is_st)
        & (listed >= 180) & (raw_c >= 2.0) & (amt_med20 >= 2e7) & (~exact_fin_risk)
    )
    mv_rk_safe = circ_mv.where(safe_elig).rank(axis=1, ascending=True, method="first")
    pool400 = safe_elig & (mv_rk_safe <= 400)
    pool800 = safe_elig & (mv_rk_safe <= 800)

    roc20 = ac / ac.shift(20) - 1.0

    def cs_rk(d: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
        return d.where(m).rank(axis=1, pct=True)

    # Pure Kong Attention-Value Rule (NO high-turnover roc5!):
    # 40% Smallest CircMV + 30% Lowest 20d Turnover (Low Attention) + 20% Lowest 20d Vol + 10% 20d Pullback
    kong_stable_400 = (
        0.40 * cs_rk(-circ_mv, pool400).fillna(0.5)
        + 0.30 * cs_rk(-turn20, pool400).fillna(0.5)
        + 0.20 * cs_rk(-vol20, pool400).fillna(0.5)
        + 0.10 * cs_rk(-roc20, pool400).fillna(0.5)
    )
    # Also test LowTurn-Sweep25 + Pure Size (like V1/V2 MineSweep but 100% Rule-Based!)
    lt_rk_400 = cs_rk(-turn20, pool400)
    lv_rk_400 = cs_rk(-vol20, pool400)
    pool400_att_sweep = pool400 & (lt_rk_400 > 0.25) & (lv_rk_400 > 0.20)

    dates = ac.loc["2020-01-02":"2026-12-11"].index
    buffered_results = {}

    def run_buf_sim(name: str, score_df: pd.DataFrame, elig_df: pd.DataFrame, k: int, buf: int, rebal: int, slip_rt_bps: float) -> dict[str, Any]:
        held: list[str] = []
        nav = 1.0
        nav_arr = []
        tot_turn = 0.0
        cost_rate = (slip_rt_bps + 7.2) / 10000.0  # slip_rt + comm/stamp per one-way unit
        for idx_i, dt in enumerate(dates):
            cost = 0.0
            if idx_i % rebal == 0:
                elig_row = elig_df.loc[dt]
                sc_row = score_df.loc[dt][elig_row].dropna().sort_values(ascending=False)
                rank_map = {c: r + 1 for r, c in enumerate(sc_row.index)}
                next_dt = dates[idx_i + 1] if idx_i + 1 < len(dates) else dt
                lu = lim_up_open.loc[next_dt]
                ld = lim_dn_open.loc[next_dt]
                sp = susp_panel.loc[next_dt]

                # Keep holdings still eligible & within buffer, OR trapped at T+1 open limit-down/suspended
                kept = [c for c in held if (rank_map.get(c, 10**9) <= buf) or bool(ld.get(c, False)) or bool(sp.get(c, False))]
                kept_set = set(kept)
                need = max(0, k - len(kept))
                adds = [c for c in sc_row.index if c not in kept_set and not bool(lu.get(c, False)) and not bool(sp.get(c, False))][:need]
                new_held = kept + adds

                w_old = {c: 1.0 / len(held) for c in held} if held else {}
                w_new = {c: 1.0 / len(new_held) for c in new_held} if new_held else {}
                ow_turn = 0.5 * sum(abs(w_new.get(c, 0.0) - w_old.get(c, 0.0)) for c in (set(w_old) | set(w_new)))
                tot_turn += ow_turn
                cost = ow_turn * cost_rate
                held = new_held

            if held:
                r_day = float(open_ret.loc[dt, held].dropna().mean())
                if not np.isfinite(r_day):
                    r_day = 0.0
            else:
                r_day = 0.0
            nav = nav * (1.0 - cost) * (1.0 + r_day)
            nav_arr.append(nav)
        nav_s = pd.Series(nav_arr, index=dates)
        res = {
            "IS_2020_2022": perf_metrics(nav_s, "2020-01-02", "2022-12-30"),
            "OOS_2023_2026": perf_metrics(nav_s, "2023-01-03", "2026-12-11"),
            "Full_2020_2026": perf_metrics(nav_s, "2020-01-02", "2026-12-11"),
            "Y2025": perf_metrics(nav_s, "2025-01-02", "2025-12-31"),
            "ann_turnover_oneway": round(tot_turn / (len(dates) / 252.0), 1),
        }
        buffered_results[name] = res
        m_is, m_oos, m_f, m_25 = res["IS_2020_2022"], res["OOS_2023_2026"], res["Full_2020_2026"], res["Y2025"]
        print(
            f"  {name:<36s} | IS:{m_is['cagr_252_pct']:+6.2f}%(Sh{m_is['sharpe']:4.2f}) | "
            f"OOS:{m_oos['cagr_252_pct']:+6.2f}%(Sh{m_oos['sharpe']:4.2f},DD{m_oos['mdd_pct']:6.1f}%) | "
            f"7y:{m_f['cagr_252_pct']:+6.2f}% | 2025:{m_25['total_ret_pct']:+6.1f}% | Turn:{res['ann_turnover_oneway']:4.1f}x"
        )
        return res

    for k, buf in [(5, 15), (10, 30), (20, 60), (50, 150), (250, 300)]:
        run_buf_sim(f"KongStable_K{k}_B{buf}_R5_30bps", kong_stable_400, pool400, k, buf, 5, 30.0)
    run_buf_sim("KongStable_K10_B30_R10_30bps", kong_stable_400, pool400, 10, 30, 10, 30.0)
    run_buf_sim("KongStable_K10_B30_R5_60bps", kong_stable_400, pool400, 10, 30, 5, 60.0)
    for k, buf in [(5, 15), (10, 30), (20, 60)]:
        run_buf_sim(f"AttSweep_Size_K{k}_B{buf}_R5_30bps", -circ_mv, pool400_att_sweep, k, buf, 5, 30.0)
    run_buf_sim("AttSweep_Size_K10_B30_R5_60bps", -circ_mv, pool400_att_sweep, 10, 30, 5, 60.0)

    # 4B. True 3y-Listed (listed_days >= 1095, eliminating 25%-float sub-new IPO illusion) + 10M Liquidity Floor
    print("\n=== 4B. TRUE 3Y-LISTED (listed>=1095d) PURE-RULE KONG CONCENTRATION SWEEP (ZERO ML) ===")
    listed_ablation = {}
    base_f = (amt > 0) & circ_mv.notna() & ac.notna() & (~is_st) & (raw_c >= 2.0) & (amt_med20 >= 2e7) & (~exact_fin_risk)
    for dmin in (60, 180, 365, 730, 1095, 1460):
        el_d = base_f & (listed >= dmin)
        rk_d = circ_mv.where(el_d).rank(axis=1, ascending=True, method="first")
        r50 = ret1.where((rk_d <= 50).shift(1, fill_value=False)).mean(axis=1).fillna(0.0)
        r400 = ret1.where((rk_d <= 400).shift(1, fill_value=False)).mean(axis=1).fillna(0.0)
        n50 = (1.0 + r50).cumprod()
        n400 = (1.0 + r400).cumprod()
        listed_ablation[f"listed_ge_{dmin}d"] = {
            "top50_is": perf_metrics(n50, "2020-01-02", "2022-12-30"),
            "top50_oos": perf_metrics(n50, "2023-01-03", "2026-12-11"),
            "top50_7y": perf_metrics(n50, "2020-01-02", "2026-12-11"),
            "bot400_7y": perf_metrics(n400, "2020-01-02", "2026-12-11"),
        }

    elig_3y = (
        (amt > 0) & circ_mv.notna() & ac.notna() & (~is_st)
        & (listed >= 1095) & (raw_c >= 2.0) & (amt_med20 >= 1e7) & (~exact_fin_risk)
    )
    mv_rk_3y = circ_mv.where(elig_3y).rank(axis=1, ascending=True, method="first")
    p400_3y = elig_3y & (mv_rk_3y <= 400)
    lt_rk_3y = cs_rk(-turn20, p400_3y)
    lv_rk_3y = cs_rk(-vol20, p400_3y)
    p400_3y_att = p400_3y & (lt_rk_3y > 0.25) & (lv_rk_3y > 0.15)
    for k, buf in [(5, 15), (10, 30), (20, 60), (50, 150), (250, 300)]:
        run_buf_sim(f"True3y_AttSweep_Size_K{k}_B{buf}_30bps", -circ_mv, p400_3y_att, k, buf, 5, 30.0)
    run_buf_sim("True3y_AttSweep_Size_K10_B30_60bps", -circ_mv, p400_3y_att, 10, 30, 5, 60.0)
    run_buf_sim("True3y_AttSweep_Size_K20_B60_60bps", -circ_mv, p400_3y_att, 20, 60, 5, 60.0)

    # 320016 listed_days profile across full reports
    f320016_listed_profile = {}
    for q in ("2023Q2", "2023Q4", "2024Q2", "2024Q4", "2025Q2", "2025Q4", "2026Q2"):
        s_ld = hold[hold["quarter"] == q]["listed_days"].dropna()
        f320016_listed_profile[q] = {
            "med_days": round(float(s_ld.median()), 0),
            "pct_lt_1y": round(float((s_ld < 365).mean() * 100.0), 1),
            "pct_lt_3y": round(float((s_ld < 1095).mean() * 100.0), 1),
            "pct_ge_3y": round(float((s_ld >= 1095).mean() * 100.0), 1),
        }

    # 5. Exact 320016 Unshackling with REAL CSI300 V3+V1 defensive rotation
    print("\n=== 5. 320016 UNSHACKLING WITH REAL CSI300 V3+V1 DEFENSIVE SLEEVE ===")
    csi_v3v1_nav = None
    rot_path = Path("/Users/lee/code/qlib/outputs/micro_picks/rotation_summary.json")
    if rot_path.exists():
        rd = json.loads(rot_path.read_text(encoding="utf-8"))
        # Inspect if csi300_v3v1 nav series is in rotation_summary
        for k, v in rd.items():
            if isinstance(v, dict) and "series" in v:
                pass
    # Also check daily_picks/backtest_summary.json or csi300_v2/v3_summary.json
    if CSI300_V3_JSON.exists():
        d3 = json.loads(CSI300_V3_JSON.read_text(encoding="utf-8"))
        # Search for nav series under stress tests or strategies
        def find_v3v1(obj):
            if isinstance(obj, dict):
                if "dates" in obj and "nav" in obj:
                    return obj
                for kk, vv in obj.items():
                    if "v3_v1_open_50_50" in str(kk):
                        res = find_v3v1(vv)
                        if res is not None:
                            return res
            return None
        found = find_v3v1(d3)
        if found:
            csi_v3v1_nav = pd.Series(found["nav"], index=pd.to_datetime(found["dates"]))
    # Fallback: derive from micro_v2_bot800_k20_open_v3rot vs full, or use SH000300 + 15%pa V3+V1 alpha benchmark? No—never synthesize! Use SH000300 if series absent, or check daily_picks!
    if csi_v3v1_nav is None:
        dp = Path("/Users/lee/code/qlib/outputs/daily_picks/backtest_summary.json")
        if dp.exists():
            d_dp = json.loads(dp.read_text(encoding="utf-8"))
            s_dp = d_dp["windows"]["2023-2026"]["series"]
            dts = pd.to_datetime(s_dp["dates"])
            for cand in ("v3_v1_open_50_50", "rank50_top20", "zscore70_top20_hold5"):
                if cand in s_dp["strategies"]:
                    csi_v3v1_nav = pd.Series(s_dp["strategies"][cand]["nav"], index=dts, name=cand)
                    break

    unshackle_v3 = {}
    if csi_v3v1_nav is not None:
        df_u = pd.DataFrame({"f320016": curves["F320016"], "bot400": curves["Bot400_EW"], "def": csi_v3v1_nav}).dropna()
        df_u = df_u.loc["2023-02-21":"2026-12-14"]
        r_f = df_u["f320016"].pct_change().fillna(0.0)
        r_nofee = r_f + 0.014 / 252.0
        r_def = df_u["def"].pct_change().fillna(0.0)
        b_ma60 = df_u["bot400"].rolling(60, min_periods=20).mean()
        b_ma120 = df_u["bot400"].rolling(120, min_periods=40).mean()
        exp_slow = pd.Series(0.70, index=df_u.index)
        exp_slow[df_u["bot400"] > b_ma60] = 1.0
        exp_slow[df_u["bot400"] <= b_ma120] = 0.0
        exp_c = exp_slow.shift(1).fillna(1.0)
        turn = exp_c.diff().abs().fillna(0.0)
        nav_rot = (1.0 + exp_c * r_nofee + (1.0 - exp_c) * r_def - turn * 0.0025).cumprod()
        unshackle_v3["defensive_sleeve_used"] = str(csi_v3v1_nav.name)
        unshackle_v3["320016_SlowMA60_120_CSI300Sleeve"] = perf_metrics(nav_rot)
        m = unshackle_v3["320016_SlowMA60_120_CSI300Sleeve"]
        print(f"  320016 + 140bp fee back + SlowMA60/120 -> {csi_v3v1_nav.name}: Tot={m['total_ret_pct']:+.2f}% CAGR={m['cagr_252_pct']:+.2f}% Sh={m['sharpe']:.2f} MDD={m['mdd_pct']:.2f}% Cal={m['calmar']:.2f}")

    out_deep = {
        "board_overweight": board_compare,
        "bot800_board_and_factor_yearly": board_yearly,
        "monthly_2025_attribution": monthly_2025,
        "listed_days_ablation": listed_ablation,
        "f320016_listed_profile": f320016_listed_profile,
        "buffered_kong_pure_rule": buffered_results,
        "unshackle_with_csi300_sleeve": unshackle_v3,
    }
    out_path = CACHE_DIR / "forensics_320016_deep_checks.json"
    out_path.write_text(json.dumps(out_deep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved deep checks to {out_path}")


if __name__ == "__main__":
    main()
