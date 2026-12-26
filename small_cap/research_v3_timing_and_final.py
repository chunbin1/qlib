"""Step 4: Upgraded Alpha Ablation, Stampede Risk Control, Stress/Plateau/Capacity Tests & 3-Strategy Synergy."""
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

MODEL_DIR = Path("/Users/lee/.qlib/models/rolling_small_cap")
OUT_DIR = Path("/Users/lee/.gemini/antigravity/worktrees/qlib/star_market_strategy_backtest/outputs/small_cap")
CSI300_SUMMARY = Path("/Users/lee/code/qlib/outputs/daily_picks/backtest_summary.json")
STAR_SUMMARY = Path("/Users/lee/code/qlib/outputs/star_picks/backtest_summary.json")


def compute_regime_exposure(
    micro_ew: pd.Series,
    breadth_20: pd.Series,
    ma_fast: int = 20,
    ma_slow: int = 60,
    use_crash_brake: bool = False,
) -> pd.Series:
    """Strictly causal exposure series (computed at close of day T, applied at T+1 by engine)."""
    f = micro_ew.rolling(ma_fast, min_periods=ma_fast).mean()
    s = micro_ew.rolling(ma_slow, min_periods=ma_slow).mean()
    ret5 = micro_ew / micro_ew.shift(5) - 1.0

    exp = pd.Series(0.50, index=micro_ew.index, dtype="float64")
    bull = (micro_ew > f) & (f > s)
    bear = (micro_ew < f) & (micro_ew < s)
    exp[bull] = 0.95
    exp[bear] = 0.0

    if use_crash_brake:
        # Hysteresis crash brake: trigger 0% if 5d crash < -8% or breadth < 15%; recover when EW > MA_fast or breadth > 35%
        vals = exp.values.copy()
        ew_v = micro_ew.values
        f_v = f.values
        r5_v = ret5.values
        br_v = breadth_20.values
        braked = False
        for i in range(len(vals)):
            if not braked:
                if (np.isfinite(r5_v[i]) and r5_v[i] < -0.08) or (np.isfinite(br_v[i]) and br_v[i] < 0.15):
                    braked = True
                    vals[i] = 0.0
            else:
                if (np.isfinite(ew_v[i]) and np.isfinite(f_v[i]) and ew_v[i] > f_v[i]) or (
                    np.isfinite(br_v[i]) and br_v[i] > 0.35
                ):
                    braked = False
                else:
                    vals[i] = 0.0
        exp = pd.Series(vals, index=micro_ew.index, dtype="float64")
    return exp


def build_timed_weights(
    score_df: pd.DataFrame,
    eligible_df: pd.DataFrame,
    exposure_s: pd.Series,
    top_k: int = 30,
    hold_buffer: int = 100,
    rebal_freq: int = 5,
    april_mode: str = "none",  # none | cash | quality
    april_qual_mask: pd.DataFrame | None = None,
    end_date: str = "2026-11-26",
) -> pd.DataFrame:
    """Build causal target weights with daily exposure scaling (including non-rebalance days)."""
    cal = score_df.index
    codes = list(score_df.columns)
    n_days, n_stocks = score_df.shape

    score_np = score_df.values
    elig_np = eligible_df.values
    exp_np = exposure_s.reindex(cal).fillna(0.0).values
    if april_mode == "quality" and april_qual_mask is not None:
        aq_np = april_qual_mask.reindex(index=cal, columns=codes).fillna(False).values
    else:
        aq_np = None

    w_mat = np.zeros((n_days, n_stocks), dtype=np.float32)
    mask = (cal >= pd.Timestamp("2019-12-20")) & (cal <= pd.Timestamp(end_date))
    active_indices = np.where(mask)[0]

    held: set[int] = set()
    base_w = np.zeros(n_stocks, dtype=np.float32)  # normalized to sum=1.0

    for step_i, t in enumerate(active_indices):
        cur_dt = cal[t]
        cur_exp = float(exp_np[t])
        if april_mode == "cash" and cur_dt.month == 4:
            cur_exp = 0.0

        cur_elig = elig_np[t]
        if aq_np is not None and cur_dt.month == 4:
            cur_elig = cur_elig & aq_np[t]

        if step_i % rebal_freq == 0:
            elig_idx = np.where(cur_elig & np.isfinite(score_np[t]))[0]
            if len(elig_idx) == 0:
                held = set()
                base_w = np.zeros(n_stocks, dtype=np.float32)
            else:
                sc = score_np[t, elig_idx]
                order = elig_idx[np.argsort(-sc, kind="mergesort")]
                rank_map = {int(idx): r + 1 for r, idx in enumerate(order)}
                kept = [idx for idx in held if rank_map.get(idx, 10**9) <= hold_buffer]
                kept_set = set(kept)
                needed = max(0, top_k - len(kept))
                adds = [int(idx) for idx in order if int(idx) not in kept_set][:needed]
                sel = kept + adds
                held = set(sel)
                base_w = np.zeros(n_stocks, dtype=np.float32)
                if sel:
                    base_w[sel] = 1.0 / len(sel)

        w_mat[t] = base_w * np.float32(cur_exp)

    return pd.DataFrame(w_mat, index=cal, columns=codes)


def load_other_strategies_2023_2026() -> tuple[pd.Series, pd.Series]:
    """Load CSI300 (rank50_top20) and STAR Market (star_dual5d_liq30_t20) OOS NAVs (2023-present)."""
    from cn_limit_lab._live_signals_common import resolve_summary_window

    d_csi = json.loads(CSI300_SUMMARY.read_text())
    _, win_csi = resolve_summary_window(d_csi, prefer="oos")
    s_csi = win_csi["series"]
    csi_dates = pd.to_datetime(s_csi["dates"])
    csi_nav = pd.Series(s_csi["strategies"]["rank50_top20"]["nav"], index=csi_dates, name="CSI300_Rank50_T20")

    d_star = json.loads(STAR_SUMMARY.read_text())
    _, win_star = resolve_summary_window(d_star, prefer="oos")
    s_star = win_star["strategies"]["star_dual5d_liq30_t20"]["series"]
    star_dates = pd.to_datetime([x["date"] for x in s_star])
    star_nav = pd.Series([x["nav"] for x in s_star], index=star_dates, name="STAR_Dual5d_T20")
    return csi_nav, star_nav


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panels: PanelStore = load_panels()
    cal = panels.cal
    codes = panels.codes

    pred_5d = pd.read_parquet(MODEL_DIR / "pred_lgb_5d.parquet")
    pred_10d = pd.read_parquet(MODEL_DIR / "pred_lgb_10d.parquet")

    # Common safety filter F3
    tradable = (panels.amount_yuan > 0) & panels.circ_mv.notna() & panels.adj_close.notna()
    amt_med20 = panels.amount_yuan.rolling(20, min_periods=5).median()
    safe_all = (
        tradable
        & (~panels.is_st)
        & (panels.listed_days >= 60)
        & (panels.raw_close >= 2.0)
        & (amt_med20 >= 2e7)
        & (~panels.pit_fin_risk)
    )
    main_chi_mask = pd.DataFrame(False, index=cal, columns=codes)
    mc_cols = [c for c in codes if c.startswith(("SH60", "SZ00", "SZ30"))]
    main_chi_mask[mc_cols] = True
    safe_mc = safe_all & main_chi_mask

    # Pools
    mv_rk_all = panels.circ_mv.where(safe_all).rank(axis=1, ascending=True, method="first")
    mv_rk_mc = panels.circ_mv.where(safe_mc).rank(axis=1, ascending=True, method="first")
    pool_all_400 = safe_all & (mv_rk_all <= 400)
    pool_mc_400 = safe_mc & (mv_rk_mc <= 400)
    pool_mc_300 = safe_mc & (mv_rk_mc <= 300)
    pool_mc_500 = safe_mc & (mv_rk_mc <= 500)

    # Upgraded V2 factors (using LowTurn20, LowVol20, Rev20, LowPB, Size)
    turn20 = panels.turn_pct.rolling(20, min_periods=5).mean()
    vol20 = panels.adj_ret.rolling(20, min_periods=10).std()
    roc20 = panels.adj_close / panels.adj_close.shift(20) - 1.0
    pb_ratio = (panels.raw_close / panels.pit_bps.where(panels.pit_bps > 0.05)).clip(0.0, 100.0)

    def make_mf5_v2(pool: pd.DataFrame) -> pd.DataFrame:
        return (
            0.25 * cs_rank_pct(-panels.circ_mv, pool).fillna(0.5)
            + 0.25 * cs_rank_pct(-turn20, pool).fillna(0.5)
            + 0.20 * cs_rank_pct(-vol20, pool).fillna(0.5)
            + 0.15 * cs_rank_pct(-roc20, pool).fillna(0.5)
            + 0.15 * cs_rank_pct(-pb_ratio, pool).fillna(0.5)
        )

    mf5_all = make_mf5_v2(pool_all_400)
    mf5_mc = make_mf5_v2(pool_mc_400)
    ml_blend_mc = 0.5 * cs_rank_pct(pred_5d, pool_mc_400).fillna(0.5) + 0.5 * cs_rank_pct(pred_10d, pool_mc_400).fillna(0.5)
    ml_blend_all = 0.5 * cs_rank_pct(pred_5d, pool_all_400).fillna(0.5) + 0.5 * cs_rank_pct(pred_10d, pool_all_400).fillna(0.5)

    # Causal Micro-Cap EW Index (from safe Bottom-400) & Breadth (% > MA20)
    ew_ret = panels.adj_ret.where(pool_mc_400.shift(1)).mean(axis=1).fillna(0.0)
    micro_ew = (1.0 + ew_ret).cumprod()
    above_ma20 = panels.adj_close > panels.adj_close.rolling(20, min_periods=10).mean()
    breadth_20 = above_ma20.where(pool_mc_400).mean(axis=1).fillna(0.5)

    # CSI300 defensive rotation series
    csi300_px = panels.benchmarks["SH000300"].reindex(cal).ffill()
    csi300_ret = csi300_px.pct_change().fillna(0.0)
    csi300_bull = csi300_px > csi300_px.rolling(60, min_periods=30).mean()

    results: dict = {"alpha_ablation": {}, "timing_ablation": {}, "stress_tests": {}, "plateau": {}, "capacity": {}, "synergy": {}}

    def run_and_log(bucket: str, name: str, w: pd.DataFrame, slip: float = 30.0, def_w: pd.Series | None = None, delist_haircut: float = 0.0) -> dict:
        bt = run_backtest(
            panels,
            w,
            slip_rt_bps=slip,
            delist_haircut=delist_haircut,
            defensive_weights=def_w,
            defensive_ret=csi300_ret if def_w is not None else None,
        )
        results[bucket][name] = {
            "slip_rt_bps": slip,
            "full": bt["metrics_full"],
            "2023_2026": bt["metrics_2023_2026"],
        }
        mf = bt["metrics_full"]
        m4 = bt["metrics_2023_2026"]
        print(
            f"  {name:<40s} | 7y: Tot={mf['total_ret_pct']:+7.2f}% CAGR={mf['cagr_252_pct']:+6.2f}% "
            f"Sh={mf['sharpe']:5.2f} MDD={mf['mdd_pct']:6.2f}% Cal={mf['calmar']:4.2f} "
            f"Q24={mf['quake_2024_jf_pct']:+6.2f}% | 4y: CAGR={m4['cagr_252_pct']:+6.2f}% MDD={m4['mdd_pct']:6.2f}%"
        )
        return bt

    print("\n=== 1. Upgraded Alpha Ablation (Untimed, K=30, B=100, R=5d, 30bps RT) ===")
    run_and_log("alpha_ablation", "MF5v2_AllSHSZ_K30_R5", build_buffer_weights(mf5_all, pool_all_400, 30, 100, 5))
    run_and_log("alpha_ablation", "MF5v2_MainChiNext_K30_R5", build_buffer_weights(mf5_mc, pool_mc_400, 30, 100, 5))
    run_and_log("alpha_ablation", "MF5v2_Sweep30LGB_MainChiNext", build_buffer_weights(mf5_mc, pool_mc_400 & (ml_blend_mc > 0.30), 30, 100, 5))
    run_and_log("alpha_ablation", "MF5v2_Sweep35LGB_MainChiNext", build_buffer_weights(mf5_mc, pool_mc_400 & (ml_blend_mc > 0.35), 30, 100, 5))
    run_and_log("alpha_ablation", "Fusion_60MF5v2_40LGB_MainChiNext", build_buffer_weights(0.6 * mf5_mc + 0.4 * ml_blend_mc, pool_mc_400, 30, 100, 5))
    run_and_log("alpha_ablation", "Fusion_50MF5v2_50LGB_MainChiNext", build_buffer_weights(0.5 * mf5_mc + 0.5 * ml_blend_mc, pool_mc_400, 30, 100, 5))
    run_and_log("alpha_ablation", "Fusion_50MF5v2_50LGB_AllSHSZ", build_buffer_weights(0.5 * mf5_all + 0.5 * ml_blend_all, pool_all_400, 30, 100, 5))
    run_and_log("alpha_ablation", "Pure_LGB_Blend_MainChiNext", build_buffer_weights(ml_blend_mc, pool_mc_400, 30, 100, 5))

    print("\n=== 2. Stampede & Bear-Market Risk Control Ablation (MainChiNext, 30bps RT) ===")
    exp_ma20_60 = compute_regime_exposure(micro_ew, breadth_20, 20, 60, use_crash_brake=False)
    exp_brake = compute_regime_exposure(micro_ew, breadth_20, 20, 60, use_crash_brake=True)
    def_w_csi = ((0.95 - exp_ma20_60).clip(lower=0.0)).where(csi300_bull, 0.0)
    april_qual = (panels.pit_ann_np > 0) & (panels.pit_roe > 0)

    fusion_score = 0.5 * mf5_mc + 0.5 * ml_blend_mc
    champ_engines = {
        "Sweep25_Size": (-panels.circ_mv, pool_mc_400 & (ml_blend_mc > 0.25)),
        "Sweep35_Size": (-panels.circ_mv, pool_mc_400 & (ml_blend_mc > 0.35)),
        "MF5v2": (mf5_mc, pool_mc_400),
        "Fusion50": (fusion_score, pool_mc_400),
    }
    bt_candidates = {}
    for eng_name, (sc, pl) in champ_engines.items():
        # Untimed
        w_u = build_buffer_weights(sc, pl, 30, 100, 5)
        run_and_log("timing_ablation", f"{eng_name}_Untimed", w_u)
        # T1: MA20/60
        w_t1 = build_timed_weights(sc, pl, exp_ma20_60, 30, 100, 5)
        bt_t1 = run_and_log("timing_ablation", f"{eng_name}_T1_MA20_60", w_t1)
        bt_candidates[f"{eng_name}_T1_MA20_60"] = (bt_t1, w_t1, None)
        # T2: MA20/60 + CSI300 Rotation
        bt_t2 = run_and_log("timing_ablation", f"{eng_name}_T2_MA20_60_RotCSI300", w_t1, def_w=def_w_csi)
        bt_candidates[f"{eng_name}_T2_MA20_60_RotCSI300"] = (bt_t2, w_t1, def_w_csi)
        # T3: MA20/60 + Crash Brake
        w_t3 = build_timed_weights(sc, pl, exp_brake, 30, 100, 5)
        bt_t3 = run_and_log("timing_ablation", f"{eng_name}_T3_MA20_60_CrashBrake", w_t3)
        bt_candidates[f"{eng_name}_T3_MA20_60_CrashBrake"] = (bt_t3, w_t3, None)

    # T4: April rule on Fusion50 + T1
    w_apr_cash = build_timed_weights(fusion_score, pool_mc_400, exp_ma20_60, 30, 100, 5, april_mode="cash")
    run_and_log("timing_ablation", "Fusion50_T1_AprCash", w_apr_cash)
    w_apr_qual = build_timed_weights(fusion_score, pool_mc_400, exp_ma20_60, 30, 100, 5, april_mode="quality", april_qual_mask=april_qual)
    run_and_log("timing_ablation", "Fusion50_T1_AprQuality", w_apr_qual)

    print("\n=== 3. Slippage & Delisting Stress Tests on Top Candidates ===")
    top_names = [
        "Sweep25_Size_T1_MA20_60",
        "Sweep25_Size_T2_MA20_60_RotCSI300",
        "Fusion50_T1_MA20_60",
        "MF5v2_T1_MA20_60",
    ]
    for cname in top_names:
        _, w_c, dw_c = bt_candidates[cname]
        for sbps in [0.0, 20.0, 30.0, 50.0]:
            run_and_log("stress_tests", f"{cname}_slip{int(sbps)}bps", w_c, slip=sbps, def_w=dw_c)
        run_and_log("stress_tests", f"{cname}_slip30bps_delist20pct", w_c, slip=30.0, def_w=dw_c, delist_haircut=0.20)

    print("\n=== 4. Parameter Plateau Grid (Sweep25_Size & Fusion50 + T1 MA) ===")
    sweep25_pool = pool_mc_400 & (ml_blend_mc > 0.25)
    for ma_f, ma_s in [(15, 50), (20, 60), (20, 80), (25, 60), (30, 90)]:
        ex = compute_regime_exposure(micro_ew, breadth_20, ma_f, ma_s, False)
        w_p = build_timed_weights(-panels.circ_mv, sweep25_pool, ex, 30, 100, 5)
        run_and_log("plateau", f"Sweep25_MA_{ma_f}_{ma_s}_Pool400_K30_R5", w_p)
    for pl_sz, pl_df in [(300, pool_mc_300), (400, pool_mc_400), (500, pool_mc_500)]:
        ml_p = 0.5 * cs_rank_pct(pred_5d, pl_df).fillna(0.5) + 0.5 * cs_rank_pct(pred_10d, pl_df).fillna(0.5)
        w_p = build_timed_weights(-panels.circ_mv, pl_df & (ml_p > 0.25), exp_ma20_60, 30, 100, 5)
        run_and_log("plateau", f"Sweep25_MA20_60_Pool{pl_sz}_K30_R5", w_p)
    for k_sz, buf_sz, r_fq in [(20, 70, 5), (30, 100, 5), (30, 100, 10), (50, 150, 5), (50, 150, 10)]:
        w_p = build_timed_weights(-panels.circ_mv, sweep25_pool, exp_ma20_60, k_sz, buf_sz, r_fq)
        run_and_log("plateau", f"Sweep25_MA20_60_Pool400_K{k_sz}_B{buf_sz}_R{r_fq}", w_p)

    print("\n=== 5. Capital Capacity Estimate (Sweep25_Size_T1_MA20_60, K=30) ===")
    _, w_cap, _ = bt_candidates["Sweep25_Size_T1_MA20_60"]
    held_mask = (w_cap > 0) & (w_cap.index.to_series().values[:, None] >= pd.Timestamp("2023-01-03"))
    held_amt = amt_med20.where(held_mask).stack().dropna()
    p10_amt = float(held_amt.quantile(0.10))
    med_amt = float(held_amt.median())
    k_avg = 30.0
    cap_2pct_p10 = (p10_amt * 0.02) * k_avg
    cap_5pct_p10 = (p10_amt * 0.05) * k_avg
    cap_2pct_med = (med_amt * 0.02) * k_avg
    cap_info = {
        "held_20d_amt_p10_wan": round(p10_amt / 1e4, 1),
        "held_20d_amt_median_wan": round(med_amt / 1e4, 1),
        "max_cap_2pct_p10_wan": round(cap_2pct_p10 / 1e4, 1),
        "max_cap_5pct_p10_wan": round(cap_5pct_p10 / 1e4, 1),
        "max_cap_2pct_med_wan": round(cap_2pct_med / 1e4, 1),
        "account_impact_at_p10_pct": {
            f"{acct_w}w": round((acct_w * 1e4 / k_avg) / p10_amt * 100.0, 2)
            for acct_w in [50, 200, 500, 1000]
        },
    }
    results["capacity"] = cap_info
    print(" ", cap_info)

    print("\n=== 6. 3-Strategy Portfolio Synergy (2023-01-03 ~ 2026-11-26) ===")
    csi_nav, star_nav = load_other_strategies_2023_2026()
    champ_key = "Sweep25_Size_T1_MA20_60"
    micro_nav_4y = bt_candidates[champ_key][0]["nav"].reindex(csi_nav.index).ffill()
    micro_nav_4y = micro_nav_4y / micro_nav_4y.iloc[0]

    # Also evaluate T2 rotation synergy
    micro_rot_4y = bt_candidates["Sweep25_Size_T2_MA20_60_RotCSI300"][0]["nav"].reindex(csi_nav.index).ffill()
    micro_rot_4y = micro_rot_4y / micro_rot_4y.iloc[0]

    nav_df = pd.DataFrame({
        "CSI300": csi_nav / csi_nav.iloc[0],
        "STAR": star_nav / star_nav.iloc[0],
        "MicroCap": micro_nav_4y,
    }).dropna()
    ret_df = nav_df.pct_change().dropna()
    corr = ret_df.corr().round(3)
    print("  Daily Return Correlation Matrix:")
    print(corr.to_string())

    # Equal-weight (1/3 each, daily rebalanced proxy) and Inverse-Vol (60d trailing vol parity)
    ew_combo_ret = ret_df.mean(axis=1)
    ew_combo_nav = (1.0 + ew_combo_ret).cumprod()
    ew_combo_nav = pd.concat([pd.Series([1.0], index=[nav_df.index[0]]), ew_combo_nav])

    # Strictly causal trailing volatility (zero .bfill(); warm-up rows fall back to equal weight 1/3)
    inv_vol = 1.0 / ret_df.rolling(60, min_periods=20).std().shift(1).clip(lower=1e-4)
    rp_w = inv_vol.div(inv_vol.sum(axis=1), axis=0).fillna(1.0 / len(ret_df.columns))
    rp_combo_ret = (ret_df * rp_w).sum(axis=1)
    rp_combo_nav = (1.0 + rp_combo_ret).cumprod()
    rp_combo_nav = pd.concat([pd.Series([1.0], index=[nav_df.index[0]]), rp_combo_nav])

    syn_metrics = {
        "CSI300_Rank50_T20": compute_metrics(nav_df["CSI300"]),
        "STAR_Dual5d_T20": compute_metrics(nav_df["STAR"]),
        "MicroCap_Fusion50_T1": compute_metrics(nav_df["MicroCap"]),
        "Combo_EqualWeight_1_3": compute_metrics(ew_combo_nav),
        "Combo_InvVol_RiskParity": compute_metrics(rp_combo_nav),
        "correlation": corr.to_dict(),
    }
    results["synergy"] = syn_metrics
    for k in ["CSI300_Rank50_T20", "STAR_Dual5d_T20", "MicroCap_Fusion50_T1", "Combo_EqualWeight_1_3", "Combo_InvVol_RiskParity"]:
        m = syn_metrics[k]
        print(
            f"  {k:<26s} | 4y: Tot={m['total_ret_pct']:+7.2f}% CAGR={m['cagr_252_pct']:+6.2f}% "
            f"Sh={m['sharpe']:5.2f} MDD={m['mdd_pct']:6.2f}% Cal={m['calmar']:4.2f} Q24={m['quake_2024_jf_pct']:+6.2f}%"
        )

    out_path = OUT_DIR / "v3_champions.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved V3 champion & synergy results to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
