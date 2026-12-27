"""Optimize True-Total-MV Safe_K50 Micro-Cap Strategy & 3-Strategy Dynamic Rotation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from small_cap.engine import PanelStore, compute_metrics, load_panels, run_backtest
from small_cap.research_v1_baseline import build_buffer_weights
from small_cap.research_v2_factors import cs_rank_pct
from small_cap.research_v3_timing_and_final import build_timed_weights, load_other_strategies_2023_2026

MODEL_DIR = Path("~/.qlib/models/rolling_small_cap").expanduser()
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "small_cap"


def exp_vol_target(micro_ew: pd.Series, target_vol: float = 0.22, min_exp: float = 0.25, rebal_freq: int = 5) -> pd.Series:
    """Weekly-updated volatility targeting exposure."""
    ret = micro_ew.pct_change().fillna(0.0)
    rvol = (ret.rolling(20, min_periods=10).std() * np.sqrt(252.0)).clip(lower=0.05)
    raw_exp = (target_vol / rvol).clip(lower=min_exp, upper=1.0)
    # Sample only on rebalance days (every rebal_freq) so exposure doesn't whip daily
    sampled = pd.Series(np.nan, index=micro_ew.index, dtype="float64")
    sampled.iloc[::rebal_freq] = raw_exp.iloc[::rebal_freq]
    return sampled.ffill().fillna(1.0)


def exp_slow_trend(micro_ew: pd.Series, ma_fast: int = 60, ma_slow: int = 120, rebal_freq: int = 5) -> pd.Series:
    """Weekly-checked slow partial de-risking (never 0% to avoid missing V-rebound)."""
    f = micro_ew.rolling(ma_fast, min_periods=ma_fast).mean()
    s = micro_ew.rolling(ma_slow, min_periods=ma_slow).mean()
    raw = pd.Series(0.70, index=micro_ew.index, dtype="float64")
    raw[micro_ew > f] = 1.0
    raw[micro_ew <= s] = 0.35
    sampled = pd.Series(np.nan, index=micro_ew.index, dtype="float64")
    sampled.iloc[::rebal_freq] = raw.iloc[::rebal_freq]
    return sampled.ffill().fillna(1.0)


def exp_asymmetric_crash_brake(micro_ew: pd.Series, def_exp: float = 0.25) -> pd.Series:
    """Normally 100%; cut to def_exp on 10d crash < -10% & EW < MA20; fast V-reentry when EW > MA10 or 5d > +4%."""
    ret10 = micro_ew / micro_ew.shift(10) - 1.0
    ret5 = micro_ew / micro_ew.shift(5) - 1.0
    ma10 = micro_ew.rolling(10, min_periods=10).mean()
    ma20 = micro_ew.rolling(20, min_periods=20).mean()

    vals = np.ones(len(micro_ew), dtype=np.float64)
    ew_v = micro_ew.values
    r10_v = ret10.values
    r5_v = ret5.values
    m10_v = ma10.values
    m20_v = ma20.values

    braked = False
    for i in range(len(vals)):
        if not braked:
            if np.isfinite(r10_v[i]) and np.isfinite(m20_v[i]) and r10_v[i] < -0.10 and ew_v[i] < m20_v[i]:
                braked = True
                vals[i] = def_exp
        else:
            if (np.isfinite(m10_v[i]) and ew_v[i] > m10_v[i]) or (np.isfinite(r5_v[i]) and r5_v[i] > 0.04):
                braked = False
                vals[i] = 1.0
            else:
                vals[i] = def_exp
    return pd.Series(vals, index=micro_ew.index, dtype="float64")


def sim_portfolio_allocator(
    ret_df: pd.DataFrame,
    target_weights_t: pd.DataFrame,
    switch_cost_oneway: float = 0.0015,
) -> dict:
    """Strictly causal portfolio allocator: weights computed at T close execute at T+1 close."""
    exec_w = target_weights_t.shift(1).reindex(ret_df.index).fillna(0.0)
    r_np = ret_df.values
    w_np = exec_w.values
    n_days, n_strats = r_np.shape

    w_hold = np.zeros(n_strats, dtype=np.float64)
    nav = 1.0
    nav_arr = np.ones(n_days, dtype=np.float64)
    turn_arr = np.zeros(n_days, dtype=np.float64)

    for t in range(n_days):
        if t > 0:
            pnl = float(np.dot(w_hold, r_np[t]))
            nav = nav * (1.0 + pnl)
            gross = 1.0 + pnl
            if gross > 1e-12:
                w_hold = w_hold * (1.0 + r_np[t]) / gross
        dw = w_np[t] - w_hold
        turn = 0.5 * float(np.sum(np.abs(dw)))
        cost = float(np.sum(np.abs(dw))) * switch_cost_oneway
        nav = nav * (1.0 - cost)
        w_hold = w_np[t].copy()
        nav_arr[t] = nav
        turn_arr[t] = turn

    nav_s = pd.Series(nav_arr, index=ret_df.index)
    turn_s = pd.Series(turn_arr, index=ret_df.index)
    m = compute_metrics(nav_s, turn_s)
    return {"nav": nav_s, "metrics": m}


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panels: PanelStore = load_panels()
    cal = panels.cal
    codes = panels.codes

    pred_5d = pd.read_parquet(MODEL_DIR / "pred_lgb_5d.parquet")
    pred_10d = pd.read_parquet(MODEL_DIR / "pred_lgb_10d.parquet")

    trad = (panels.amount_yuan > 0) & panels.circ_mv.notna() & panels.adj_close.notna() & (~panels.is_st)
    amt_med20 = panels.amount_yuan.rolling(20, min_periods=5).median()
    elig_safe_all = trad & (panels.listed_days >= 1095) & (panels.raw_close >= 2.0) & (amt_med20 >= 2e7) & (~panels.pit_fin_risk)

    mc_cols = [c for c in codes if c.startswith(("SH60", "SZ00", "SZ30"))]
    main_cols = [c for c in codes if c.startswith(("SH60", "SZ00"))]
    mc_mask = pd.DataFrame(False, index=cal, columns=codes)
    mc_mask[mc_cols] = True
    main_mask = pd.DataFrame(False, index=cal, columns=codes)
    main_mask[main_cols] = True

    elig_safe_mc = elig_safe_all & mc_mask
    elig_safe_main = elig_safe_all & main_mask

    # Candidate Bottom-400 Pool inside elig_safe_all
    mv_rk_all = panels.circ_mv.where(elig_safe_all).rank(axis=1, ascending=True, method="first")
    pool400_all = elig_safe_all & (mv_rk_all <= 400)

    turn20 = panels.turn_pct.rolling(20, min_periods=5).mean()
    vol20 = panels.adj_ret.rolling(20, min_periods=10).std()
    pb_ratio = (panels.raw_close / panels.pit_bps.where(panels.pit_bps > 0.05)).clip(0.0, 100.0)

    turn_rk_400 = cs_rank_pct(-turn20, pool400_all)  # higher = lower turnover
    ml_blend_400 = 0.5 * cs_rank_pct(pred_5d, pool400_all).fillna(0.5) + 0.5 * cs_rank_pct(pred_10d, pool400_all).fillna(0.5)
    ml_rk_400 = cs_rank_pct(ml_blend_400, pool400_all)

    mf4_score = (
        0.50 * cs_rank_pct(-panels.circ_mv, pool400_all).fillna(0.5)
        + 0.25 * turn_rk_400.fillna(0.5)
        + 0.15 * cs_rank_pct(-vol20, pool400_all).fillna(0.5)
        + 0.10 * cs_rank_pct(-pb_ratio, pool400_all).fillna(0.5)
    )
    fusion_ml_size = 0.50 * cs_rank_pct(-panels.circ_mv, pool400_all).fillna(0.5) + 0.50 * ml_rk_400.fillna(0.5)

    out: dict = {"part_a_selection": {}, "part_b_timing": {}, "part_b_stress": {}, "part_c_rotation": {}}
    bt_cache: dict[str, dict] = {}

    def eval_and_log(bucket: str, name: str, w: pd.DataFrame, slip: float = 30.0, def_w: pd.Series | None = None, delist_haircut: float = 0.0) -> dict:
        bt = run_backtest(
            panels,
            w,
            slip_rt_bps=slip,
            delist_haircut=delist_haircut,
            defensive_weights=def_w,
            defensive_ret=csi300_ret if def_w is not None else None,
        )
        m6 = compute_metrics(bt["nav"], bt["turnover"], bt["exposure"], start="2020-01-02", end="2025-12-31")
        m7 = bt["metrics_full"]
        m4 = bt["metrics_2023_2026"]
        out[bucket][name] = {"slip_bps": slip, "2020_2025": m6, "2020_2026": m7, "2023_2026": m4}
        bt_cache[name] = bt
        print(
            f"  {name:<36s} | 6y(20-25): CAGR={m6['cagr_252_pct']:+6.2f}% Tot={m6['total_ret_pct']:+6.1f}% Sh={m6['sharpe']:4.2f} | "
            f"7y: CAGR={m7['cagr_252_pct']:+6.2f}% MDD={m7['mdd_pct']:6.2f}% Q24={m7['quake_2024_jf_pct']:+6.2f}% | "
            f"4y(23-26): CAGR={m4['cagr_252_pct']:+6.2f}% Turn={m7.get('ann_turnover',0):4.1f}x"
        )
        return bt

    csi300_px = panels.benchmarks["SH000300"].reindex(cal).ffill()
    csi300_ret = csi300_px.pct_change().fillna(0.0)
    csi300_bull = csi300_px > csi300_px.rolling(60, min_periods=30).mean()

    print("\n=== Part A1: Board Scope, Practical K (15/20/30/50) & Listing Age Plateau (30bps) ===")
    a1_specs = [
        ("Safe_K50_B150_R5d_All", -panels.circ_mv, elig_safe_all, 50, 150, 5),
        ("Safe_K50_B150_R5d_MainChiNext", -panels.circ_mv, elig_safe_mc, 50, 150, 5),
        ("Safe_K50_B150_R5d_MainOnly", -panels.circ_mv, elig_safe_main, 50, 150, 5),
        ("Safe_K30_B100_R5d_All", -panels.circ_mv, elig_safe_all, 30, 100, 5),
        ("Safe_K30_B100_R5d_MainChiNext", -panels.circ_mv, elig_safe_mc, 30, 100, 5),
        ("Safe_K20_B70_R5d_All", -panels.circ_mv, elig_safe_all, 20, 70, 5),
        ("Safe_K20_B70_R5d_MainChiNext", -panels.circ_mv, elig_safe_mc, 20, 70, 5),
        ("Safe_K15_B50_R5d_All", -panels.circ_mv, elig_safe_all, 15, 50, 5),
        ("Safe_K50_Days730", -panels.circ_mv, trad & (panels.listed_days >= 730) & (panels.raw_close >= 2.0) & (amt_med20 >= 2e7) & (~panels.pit_fin_risk), 50, 150, 5),
        ("Safe_K50_Days1460", -panels.circ_mv, trad & (panels.listed_days >= 1460) & (panels.raw_close >= 2.0) & (amt_med20 >= 2e7) & (~panels.pit_fin_risk), 50, 150, 5),
    ]
    for nm, sc, el, k, buf, rq in a1_specs:
        eval_and_log("part_a_selection", nm, build_buffer_weights(sc, el, k, buf, rq))

    print("\n=== Part A2: Alpha Enhancement on True-Total-MV Safe Bottom-400 (30bps) ===")
    a2_specs = [
        ("LowTurnSweep20_Size_K50_B150", -panels.circ_mv, pool400_all & (turn_rk_400 > 0.20), 50, 150, 5),
        ("LowTurnSweep30_Size_K50_B150", -panels.circ_mv, pool400_all & (turn_rk_400 > 0.30), 50, 150, 5),
        ("LowTurnSweep20_Size_K30_B100", -panels.circ_mv, pool400_all & (turn_rk_400 > 0.20), 30, 100, 5),
        ("MLSweep20_Size_K50_B150", -panels.circ_mv, pool400_all & (ml_rk_400 > 0.20), 50, 150, 5),
        ("MLSweep25_Size_K50_B150", -panels.circ_mv, pool400_all & (ml_rk_400 > 0.25), 50, 150, 5),
        ("MLSweep35_Size_K50_B150", -panels.circ_mv, pool400_all & (ml_rk_400 > 0.35), 50, 150, 5),
        ("MLSweep25_Size_K30_B100", -panels.circ_mv, pool400_all & (ml_rk_400 > 0.25), 30, 100, 5),
        ("HybridSweep15T20ML_Size_K50", -panels.circ_mv, pool400_all & (turn_rk_400 > 0.15) & (ml_rk_400 > 0.20), 50, 150, 5),
        ("HybridSweep15T20ML_Size_K30", -panels.circ_mv, pool400_all & (turn_rk_400 > 0.15) & (ml_rk_400 > 0.20), 30, 100, 5),
        ("MF4_SizeTurnVolPB_K50_B150", mf4_score, pool400_all, 50, 150, 5),
        ("MF4_SizeTurnVolPB_K30_B100", mf4_score, pool400_all, 30, 100, 5),
        ("Fusion50_SizeML_K50_B150", fusion_ml_size, pool400_all, 50, 150, 5),
        ("Fusion50_SizeML_K30_B100", fusion_ml_size, pool400_all, 30, 100, 5),
    ]
    for nm, sc, el, k, buf, rq in a2_specs:
        eval_and_log("part_a_selection", nm, build_buffer_weights(sc, el, k, buf, rq))

    # Pick top Part A alpha engines for Part B
    ew_ret_1095 = panels.adj_ret.where(pool400_all.shift(1)).mean(axis=1).fillna(0.0)
    micro_ew_1095 = (1.0 + ew_ret_1095).cumprod()

    exp_vt20 = exp_vol_target(micro_ew_1095, target_vol=0.20, min_exp=0.25, rebal_freq=5)
    exp_vt25 = exp_vol_target(micro_ew_1095, target_vol=0.25, min_exp=0.25, rebal_freq=5)
    exp_slow = exp_slow_trend(micro_ew_1095, ma_fast=60, ma_slow=120, rebal_freq=5)
    exp_brake25 = exp_asymmetric_crash_brake(micro_ew_1095, def_exp=0.25)
    exp_brake0 = exp_asymmetric_crash_brake(micro_ew_1095, def_exp=0.0)
    exp_combo = (exp_vt25 * 0.5 + exp_slow * 0.5).clip(lower=0.25, upper=1.0)

    # Identify best enhanced engine by 6y CAGR
    best_a2 = max(
        [(k, v["2020_2025"]["cagr_252_pct"]) for k, v in out["part_a_selection"].items() if k != "Safe_K50_B150_R5d_All"],
        key=lambda x: x[1],
    )[0]
    print(f"\n=== Part B: Non-Whipsaw Anti-Stampede Risk Controls (on Safe_K50 & {best_a2}, 30bps) ===")

    # Map engine specs for Part B
    eng_map = {
        "Safe_K50": (-panels.circ_mv, elig_safe_all, 50, 150, 5),
        "MLSweep25_K50": (-panels.circ_mv, pool400_all & (ml_rk_400 > 0.25), 50, 150, 5),
        "LowTurnSweep20_K50": (-panels.circ_mv, pool400_all & (turn_rk_400 > 0.20), 50, 150, 5),
    }
    timing_weights_map = {}
    for ename, (sc, el, k, buf, rq) in eng_map.items():
        for tname, ex_s, rot_csi in [
            ("R0_Untimed", pd.Series(1.0, index=cal), False),
            ("R1_VolTgt20", exp_vt20, False),
            ("R1_VolTgt25", exp_vt25, False),
            ("R1_VolTgt25_RotCSI", exp_vt25, True),
            ("R2_SlowMA60_120", exp_slow, False),
            ("R2_SlowMA60_120_RotCSI", exp_slow, True),
            ("R3_CrashBrake25", exp_brake25, False),
            ("R3_CrashBrake0", exp_brake0, False),
            ("R4_VT25_Slow_RotCSI", exp_combo, True),
        ]:
            full_nm = f"{ename}__{tname}"
            w_t = build_timed_weights(sc, el, ex_s, k, buf, rq)
            def_w = ((1.0 - ex_s).clip(lower=0.0)).where(csi300_bull, 0.0) if rot_csi else None
            eval_and_log("part_b_timing", full_nm, w_t, slip=30.0, def_w=def_w)
            timing_weights_map[full_nm] = (w_t, def_w)

    print("\n=== Part B Stress: 0 / 20 / 30 / 50 bps & -20% Delisting Haircut ===")
    stress_targets = [
        "Safe_K50__R0_Untimed",
        "MLSweep25_K50__R0_Untimed",
        "MLSweep25_K50__R2_SlowMA60_120_RotCSI",
        "MLSweep25_K50__R3_CrashBrake25",
    ]
    for st_nm in stress_targets:
        w_t, def_w = timing_weights_map[st_nm]
        for sbps in [0.0, 20.0, 30.0, 50.0]:
            eval_and_log("part_b_stress", f"{st_nm}_slip{int(sbps)}bps", w_t, slip=sbps, def_w=def_w)
        eval_and_log("part_b_stress", f"{st_nm}_slip30bps_delist20", w_t, slip=30.0, def_w=def_w, delist_haircut=0.20)

    print("\n=== Part C: 3-Strategy Dynamic Rotation Portfolio (2023-01-03 ~ 2026-11-26) ===")
    csi_nav, star_nav = load_other_strategies_2023_2026()
    for micro_label, micro_key in [
        ("Base_SafeK50", "Safe_K50__R0_Untimed"),
        ("Opt_MLSweep25_K50", "MLSweep25_K50__R0_Untimed"),
        ("Opt_MLSweep25_SlowRot", "MLSweep25_K50__R2_SlowMA60_120_RotCSI"),
    ]:
        m_nav = bt_cache[micro_key]["nav"].reindex(csi_nav.index).ffill()
        nav_df = pd.DataFrame({
            "CSI300": csi_nav / csi_nav.iloc[0],
            "STAR": star_nav / star_nav.iloc[0],
            "Micro": m_nav / m_nav.iloc[0],
        }).dropna()
        ret_df = nav_df.pct_change().fillna(0.0)
        idx = nav_df.index

        # 1. Static Equal Weight (rebalanced every 20d)
        w_ew = pd.DataFrame(1.0 / 3.0, index=idx, columns=nav_df.columns)
        # 2. Static 50w Practical (40% CSI300, 30% STAR, 30% Micro)
        w_50w = pd.DataFrame({"CSI300": 0.40, "STAR": 0.30, "Micro": 0.30}, index=idx)
        # 3. Inverse-Vol Risk Parity (strictly causal trailing 60d vol, zero .bfill() lookahead)
        rvol = ret_df.rolling(60, min_periods=20).std().shift(1).clip(lower=1e-4)
        inv_v = 1.0 / rvol
        w_rp_raw = inv_v.div(inv_v.sum(axis=1), axis=0)
        w_rp = pd.DataFrame(np.nan, index=idx, columns=nav_df.columns)
        w_rp.iloc[::10] = w_rp_raw.iloc[::10]
        w_rp = w_rp.ffill().fillna(1.0 / 3.0)

        # 4. Core (50% EW) + Mobile (50% top-1 by 40d Sharpe mom, cash if top mom < 0)
        def make_core_rot(
            mom_win: int = 40,
            rebal_d: int = 10,
            _nav_df: pd.DataFrame = nav_df,
            _ret_df: pd.DataFrame = ret_df,
            _idx: pd.Index = idx,
        ) -> pd.DataFrame:
            mom = _nav_df / _nav_df.shift(mom_win) - 1.0
            vol = _ret_df.rolling(mom_win, min_periods=15).std().clip(lower=1e-4)
            sh_mom = mom / vol
            w_out = pd.DataFrame(np.nan, index=_idx, columns=_nav_df.columns)
            for i in range(0, len(_idx), rebal_d):
                row_w = np.array([0.5 / 3.0, 0.5 / 3.0, 0.5 / 3.0])
                scores = sh_mom.iloc[i].values
                raw_m = mom.iloc[i].values
                if np.all(np.isfinite(scores)):
                    best_j = int(np.argmax(scores))
                    if raw_m[best_j] > 0:
                        row_w[best_j] += 0.5
                w_out.iloc[i] = row_w
            return w_out.ffill().fillna(1.0 / 3.0)

        # 5. Full Dynamic Positive Sharpe-Momentum Rotation
        def make_full_rot(
            mom_win: int = 40,
            rebal_d: int = 10,
            _nav_df: pd.DataFrame = nav_df,
            _ret_df: pd.DataFrame = ret_df,
            _idx: pd.Index = idx,
        ) -> pd.DataFrame:
            mom = _nav_df / _nav_df.shift(mom_win) - 1.0
            vol = _ret_df.rolling(mom_win, min_periods=15).std().clip(lower=1e-4)
            sh_mom = mom / vol
            w_out = pd.DataFrame(np.nan, index=_idx, columns=_nav_df.columns)
            for i in range(0, len(_idx), rebal_d):
                scores = np.maximum(sh_mom.iloc[i].values, 0.0)
                if np.nansum(scores) > 1e-6:
                    row_w = np.nan_to_num(scores) / np.nansum(scores)
                else:
                    row_w = np.zeros(3)
                w_out.iloc[i] = row_w
            return w_out.ffill().fillna(1.0 / 3.0)

        # 6. Trend-Overlaid Rotation (cut weight in half if < MA60 and redistribute to > MA60, else cash)
        ma60 = nav_df.rolling(60, min_periods=30).mean()
        w_trend = pd.DataFrame(np.nan, index=idx, columns=nav_df.columns)
        for i in range(0, len(idx), 10):
            above = (nav_df.iloc[i] > ma60.iloc[i]).values
            if not np.any(np.isfinite(ma60.iloc[i].values)):
                row_w = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
            else:
                base = np.where(above, 1.0 / 3.0, 1.0 / 6.0)
                idle = 1.0 - float(np.sum(base))
                n_up = int(np.sum(above))
                if n_up > 0:
                    base[above] += idle / n_up
                row_w = base
            w_trend.iloc[i] = row_w
        w_trend = w_trend.ffill().fillna(1.0 / 3.0)

        print(f"\n  --- Rotation Suite ({micro_label}) [15bps switch cost] ---")
        out["part_c_rotation"][micro_label] = {}
        for rname, w_alloc in [
            ("Static_EqualWeight_1_3", w_ew),
            ("Static_50w_40_30_30", w_50w),
            ("RiskParity_InvVol60_10d", w_rp),
            ("Core50_Rot50_Mom40_10d", make_core_rot(40, 10)),
            ("Core50_Rot50_Mom20_10d", make_core_rot(20, 10)),
            ("Core50_Rot50_Mom40_20d", make_core_rot(40, 20)),
            ("FullDyn_PosSharpeMom40_10d", make_full_rot(40, 10)),
            ("FullDyn_PosSharpeMom40_20d", make_full_rot(40, 20)),
            ("TrendMA60_Redist_10d", w_trend),
        ]:
            sim = sim_portfolio_allocator(ret_df, w_alloc, switch_cost_oneway=0.0015)
            m = sim["metrics"]
            out["part_c_rotation"][micro_label][rname] = m
            print(
                f"    {rname:<28s} | Tot={m['total_ret_pct']:+7.2f}% CAGR={m['cagr_252_pct']:+6.2f}% "
                f"Sh={m['sharpe']:4.2f} MDD={m['mdd_pct']:6.2f}% Cal={m['calmar']:4.2f} "
                f"Q24={m['quake_2024_jf_pct']:+6.2f}% Ann={m['annual_returns_pct']}"
            )

    out_path = OUT_DIR / "v4_safe_k50_opt.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nSaved V4 results to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
