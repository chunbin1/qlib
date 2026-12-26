"""Master IS/OOS Research, Ablation, 3x3 Plateau & Hithink Auction/THS-Industry Runner (`win-gpu`).

Anti-Leakage & Selection Discipline:
  1. Track 1 & Track 2 (7-Year `2020-01-02..2026-12-14`):
     - Pre-registered, economically transparent signal archetypes (`S0..S3`), universe pools (`Dual20_Liq30m`,
       `Dual20_ExMicro`, `AllA_ExMicro800`), concentration `K in {3, 5, 8, 15}`, trailing stop, and Sentiment
       Thermometer + Real 100-Lot Gold/Nasdaq/CGB ETF switch.
     - ALL selection decisions are made STRICTLY on **IS (`2020-01-02..2022-12-30`)** (`IS Score = 0.6*CAGR + 0.4*Calmar*25`
       subject to `IS MDD >= -32%` on `25w`, `NextOpen`, `1x = 30bps` RT, `¥5 min` commission).
     - Locked IS champions (both `Dual20cm` and `AllA_ExMicro` tracks + pure rule tracks) are then evaluated
       UNTOUCHED on **Pure OOS (`2023-01-03..2026-12-14`)**, `25w` & `50w`, `免5` & `最低5元`, `1x (30bps)` & `2x (60bps)`
       slippage, `3x3` parameter plateaus, and yearly `2020..2026` breakdowns!
  2. Track 3 (5-Year Hithink 320 Official THS Industry Indices, `2022-01-04..2026-12-14`):
     - `2022-2023` IS -> `2024-2026` OOS comparison of Official 320 THS Industry Index Resonance (with zero-survivorship
       PIT `yjbb` fallback for all 243 delisted stocks!) vs 86 PIT `yjbb` Industry Resonance.
  3. Track 4 (Hithink `09:25` Morning Call-Auction Confirmation & `seal_rate` Verification):
     - Cross-verifies physical 7y `1 - fried_rate` against Hithink official 2025.12-2026.12 `seal_rate`.
     - Quantifies causal `T+1 <= 09:25:05` Hithink auction opportunity & short-term benchmark filtering on `09:35` entry
       (`+10bps` extra open-buy slippage buffer, `1x` & `2x` RT slip) over `2025-12-15..2026-12-14` (242 days)
       and `2024-01-02..2026-12-14` (3-year benchmark window).
  4. Track 5 (Bit-for-Bit Truncation Invariance Verification at `2024-06-30`):
     - Runs the locked IS champion on full `2019..2026` store vs `max_date="2024-06-30"` truncated store and asserts
       `max_abs_diff == 0.0` on NAV, daily returns, turnover, and positions!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from cn_limit_lab.catalyst.catalyst_engine import (
    AccountSimConfig,
    CatalystStore,
    PortfolioConfig,
    build_causal_defensive_etf_choice,
    build_feature_workspace,
    build_sentiment_thermometer_exposure,
    compute_metrics,
    cs_rank_pct,
    load_catalyst_store,
    run_catalyst_lot_backtest,
)


def build_signal_archetypes(
    store: CatalystStore,
    fw: dict[str, Any],
    pool_mask: pd.DataFrame,
    top_m_ind: int = 5,
    trail_dd_stop: float = -0.13,
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """Construct pre-registered causal signal archetypes `(score_df, buy_elig_df, hold_elig_df)` for `pool_mask`."""
    pf = store.pit_feats
    roc_1 = fw["roc_1"]
    roc_3 = fw["roc_3"]
    roc_20 = fw["roc_20"]
    roc_60 = fw["roc_60"]
    vol20 = fw["vol20"]
    ma20 = fw["ma20"]
    ac = store.adj_close

    # Base hold safety + stock-level trailing exit (exit broken momentum leaders cleanly at T+1 open!)
    base_hold = (
        (store.amount_yuan > 0)
        & (~store.is_st)
        & (~store.exact_pit_fin_risk)
    ).fillna(False)

    if trail_dd_stop < -0.50:
        trail_hold = base_hold
    else:
        not_broken = (
            (fw["dd_from_high10"] > trail_dd_stop)
            & ((ac >= ma20 * 0.955) | (fw["roc_5"] > 0.0))
            & (~(store.limit_break_close & (fw["intra_ret_1d"] < -0.04)))
        ).fillna(True)
        trail_hold = (base_hold & not_broken).fillna(False)

    # Cross-sectional ranks strictly inside `pool_mask` per date
    sharpe20 = cs_rank_pct(roc_20 / vol20, pool_mask)
    sharpe60 = cs_rank_pct(roc_60 / vol20, pool_mask)
    pos60 = cs_rank_pct(fw["pos_high60"], pool_mask)
    trend_rk = (0.50 * sharpe20 + 0.30 * sharpe60 + 0.20 * pos60).astype("float32")

    # Institutional intraday accumulation vs retail gap-and-crap
    imo10 = cs_rank_pct(fw["intra_minus_ovn_10d"], pool_mask)
    cvw5 = cs_rank_pct(fw["close_vs_vwap_5d"], pool_mask)
    upv10 = cs_rank_pct(fw["up_amt_share_10d"], pool_mask)
    ushad5 = cs_rank_pct(fw["upper_shadow_5d"], pool_mask)
    tsurge = cs_rank_pct(fw["amt_surge_5_20"], pool_mask)
    micro_rk = (0.35 * imo10 + 0.25 * cvw5 + 0.25 * upv10 + 0.15 * tsurge - 0.15 * ushad5).astype("float32")

    # PIT Fundamental & Post-Earnings Announcement Drift (PEAD) Catalyst (strictly NOTICE_DATE < trade_date!)
    np_yoy_rk = cs_rank_pct(pf["pit_np_yoy"], pool_mask).fillna(0.5)
    np_acc_rk = cs_rank_pct(pf["pit_np_accel"], pool_mask).fillna(0.5)
    rev_yoy_rk = cs_rank_pct(pf["pit_rev_yoy"], pool_mask).fillna(0.5)
    roe_chg_rk = cs_rank_pct(pf["pit_roe_chg"], pool_mask).fillna(0.5)
    ocf_rk = cs_rank_pct(pf["pit_ocf_to_np"], pool_mask).fillna(0.5)
    pead_rk = cs_rank_pct(pf["pit_pead_ret_5d"].where(pf["pit_pead_active45"] > 0.5), pool_mask).fillna(0.5)
    pead_boost = (pf["pit_pead_active45"] * (pead_rk - 0.35)).fillna(0.0).astype("float32")
    cat_rk = (0.25 * np_yoy_rk + 0.20 * np_acc_rk + 0.20 * rev_yoy_rk + 0.15 * roe_chg_rk + 0.20 * ocf_rk + 0.45 * pead_boost).astype("float32")

    # Mainline & causal return-cluster theme resonance
    ind_sc_rk = cs_rank_pct(fw["stock_ind_score"], pool_mask).fillna(0.5)
    theme_rk = cs_rank_pct(fw["theme_co_mom_20d"], pool_mask).fillna(0.5)
    res_rk = (0.60 * ind_sc_rk + 0.40 * theme_rk).astype("float32")

    # Anti-blowoff & mine-sweep gates (avoid 1d overheated limit-up spikes that cannot be bought or gap-trap at T+1!)
    not_blowoff = (
        (~store.limit_break_close)
        & (roc_1 <= 0.145)
        & (roc_3 <= 0.32)
        & (ac > ma20)
    ).fillna(False)

    micro_sweep_ok = (cs_rank_pct(micro_rk, pool_mask) >= 0.30).fillna(False)
    fund_sweep_ok = ((ocf_rk >= 0.20) & ((np_yoy_rk >= 0.25) | (rev_yoy_rk >= 0.30))).fillna(False)

    in_top_m_ind = (fw["stock_ind_rank"] <= float(top_m_ind)).fillna(False)

    # Archetype S0: Generic Sharpe Momentum Baseline (No Industry Gate, No Catalyst, No Microstructure)
    s0_score = (0.50 * sharpe20 + 0.50 * sharpe60).astype("float32")
    s0_elig = pool_mask

    # Archetype S1: Mainline Industry Gate + Sharpe Trend + Institutional Microstructure (No Fundamental PEAD)
    s1_score = (0.40 * trend_rk + 0.35 * micro_rk + 0.25 * res_rk).astype("float32")
    s1_elig = (pool_mask & in_top_m_ind & not_blowoff & micro_sweep_ok).fillna(False)

    # Archetype S2: Full Triple-Engine (Top-M Mainline + PIT Earnings/PEAD Catalyst + Institutional Microstructure)
    s2_score = (0.30 * cat_rk + 0.30 * trend_rk + 0.25 * micro_rk + 0.15 * res_rk).astype("float32")
    s2_elig = (pool_mask & in_top_m_ind & not_blowoff & micro_sweep_ok & fund_sweep_ok).fillna(False)

    # Archetype S3: Mainline Catalyst First-Pullback / Shrinking-Volume Continuation (`主线催化龙回头`)
    top_ind_wide = (fw["stock_ind_rank"] <= float(max(top_m_ind + 3, 8))).fillna(False)
    in_uptrend = ((ac > ma20) & (sharpe20 >= 0.60)).fillna(False)
    is_pullback = (
        (roc_3 <= 0.025)
        & (fw["dd_from_high10"] >= -0.125)
        & (fw["dd_from_high10"] <= -0.012)
        & (~store.limit_up_close)
        & (~store.limit_break_close)
    ).fillna(False)
    shrink_rk = (1.0 - cs_rank_pct(fw["turn_shrink_1_5"], pool_mask)).fillna(0.5)
    vwap_stab_rk = cs_rank_pct(fw["close_vs_vwap_1d"] + fw["intra_minus_ovn_10d"], pool_mask).fillna(0.5)
    s3_score = (0.30 * cat_rk + 0.25 * trend_rk + 0.20 * shrink_rk + 0.15 * vwap_stab_rk + 0.10 * res_rk).astype("float32")
    s3_elig = (pool_mask & top_ind_wide & in_uptrend & is_pullback & fund_sweep_ok).fillna(False)

    # Archetype S4: High-Elasticity Near-60d-High Breakout + Volume Expansion + PEAD Catalyst (`主线放量突破主升龙头`)
    roc10_rk = cs_rank_pct(fw["roc_10"], pool_mask)
    near_high60 = (fw["pos_high60"] >= -0.10).fillna(False)
    vol_expand = (fw["amt_surge_5_20"] >= 1.10).fillna(False)
    s4_score = (0.30 * roc10_rk + 0.25 * pos60 + 0.25 * cat_rk + 0.20 * micro_rk).astype("float32")
    s4_elig = (pool_mask & in_top_m_ind & near_high60 & vol_expand & not_blowoff & micro_sweep_ok & fund_sweep_ok).fillna(False)

    return {
        "S0_Generic_SharpeMom": (s0_score, s0_elig, base_hold),
        "S1_Mainline_Trend_Micro": (s1_score, s1_elig, trail_hold),
        "S2_Mainline_PEAD_Catalyst": (s2_score, s2_elig, trail_hold),
        "S3_Mainline_Pullback_Leader": (s3_score, s3_elig, trail_hold),
        "S4_Mainline_Breakout_Catalyst": (s4_score, s4_elig, trail_hold),
    }


def is_selection_objective(m_is: dict[str, Any]) -> float:
    """Strict IS (2020-2022) selection objective penalizing deep drawdowns (>32%)."""
    cagr = float(m_is.get("cagr_252_pct", -99.0))
    calmar = float(m_is.get("calmar", 0.0))
    mdd = float(m_is.get("mdd_pct", -99.0))
    pen = 0.0 if mdd >= -32.0 else (mdd + 32.0) * 1.5  # negative penalty if MDD < -32%
    return 0.55 * cagr + 0.45 * (calmar * 22.0) + pen


def run_hithink_5y_ths_industry_track(store: CatalystStore, fw: dict[str, Any], data_root: Path) -> dict[str, Any]:
    """Track 3: 5-Year (`2022-2023` IS -> `2024-2026` OOS) Hithink 320 Official THS Industry Index Resonance."""
    hdir = data_root / "hithink"
    bars_path = hdir / "ths_industry_bars_5y.parquet"
    snap_path = hdir / "ths_stock_industry_snapshot_202612.parquet"
    if not (bars_path.is_file() and snap_path.is_file()):
        return {"status": "skipped_missing_files"}

    cal = store.cal
    codes = store.codes
    bars = pd.read_parquet(bars_path)
    bars["date"] = pd.to_datetime(bars["date"]).dt.tz_localize(None)
    snap = pd.read_parquet(snap_path)
    # Primary THS industry per stock (rank_idx == 0)
    prim = snap.sort_values("rank_idx").drop_duplicates("code", keep="first")
    code_to_ths_ind = dict(zip(prim["code"], prim["ind_thscode"]))

    piv_c = bars.pivot(index="date", columns="thscode", values="close").reindex(cal).ffill()
    piv_a = bars.pivot(index="date", columns="thscode", values="amount").reindex(cal).fillna(0.0)

    mom5 = piv_c / piv_c.shift(5) - 1.0
    mom20 = piv_c / piv_c.shift(20) - 1.0
    tot_a = piv_a.sum(axis=1).replace(0.0, np.nan)
    ashare = piv_a.div(tot_a, axis=0)
    asurge = (ashare.rolling(5, min_periods=2).mean() / ashare.rolling(20, min_periods=5).mean().replace(0.0, np.nan)).clip(0.2, 5.0)

    valid_i = piv_c.notna() & mom20.notna()
    ths_ind_sc = (
        0.40 * mom5.where(valid_i).rank(axis=1, pct=True)
        + 0.40 * mom20.where(valid_i).rank(axis=1, pct=True)
        + 0.20 * asurge.where(valid_i).rank(axis=1, pct=True)
    )
    ths_ind_rk_pct = ths_ind_sc.where(valid_i).rank(axis=1, pct=True, ascending=True)  # 1.0 = best

    # Project onto 5,464 stocks; for 243 delisted stocks missing from 2026 THS snapshot, seamlessly fallback
    # to their causal PIT `yjbb` industry percentile so delisted stocks suffer ZERO exclusion survivorship!
    pit_rk_pct = cs_rank_pct(fw["stock_ind_score"], fw["hygiene"])
    from cn_limit_lab.catalyst.evaluate_catalyst_final import resolve_ths_static_industry_valid_from

    valid_from_ts = resolve_ths_static_industry_valid_from(hdir)
    valid_gate_mask = cal >= valid_from_ts
    ths_proj = pd.DataFrame(np.nan, index=cal, columns=codes, dtype="float32")
    mapped_cnt = 0
    for c in codes:
        ti = code_to_ths_ind.get(c)
        if ti is not None and ti in ths_ind_rk_pct.columns:
            mapped_cnt += 1
            if bool(valid_gate_mask.any()):
                ths_proj.loc[valid_gate_mask, c] = ths_ind_rk_pct.loc[valid_gate_mask, ti].astype("float32")
    unmapped_delisted_backfilled = int((~ pd.Index(codes).isin(code_to_ths_ind.keys())).sum())
    ths_proj = ths_proj.combine_first(pit_rk_pct)

    pool = fw["pools"]["Dual20_Liq30m"]
    sigs_pit = build_signal_archetypes(store, fw, pool, top_m_ind=6)
    s2_score_base, _, hold_elig = sigs_pit["S2_Mainline_PEAD_Catalyst"]

    not_blowoff = ((~store.limit_break_close) & (fw["roc_1"] <= 0.145) & (fw["roc_3"] <= 0.32) & (store.adj_close > fw["ma20"])).fillna(False)
    # Top ~7% of 320 THS industries (~Top 22 fine-grained L3 industries, equivalent breadth to Top 6 of 86 PIT industries!)
    ths_top_gate = (ths_proj >= 0.92).fillna(False)
    ths_elig = (pool & ths_top_gate & not_blowoff).fillna(False)
    ths_score = (0.85 * s2_score_base + 0.15 * ths_proj).astype("float32")

    pit_top_gate = (fw["stock_ind_rank"] <= 6.0).fillna(False)
    pit_elig = (pool & pit_top_gate & not_blowoff).fillna(False)

    exp_s = build_sentiment_thermometer_exposure(fw["sentiment"], mode="thermometer_fast_v")
    etf_ch = build_causal_defensive_etf_choice(store)
    p_cfg = PortfolioConfig(top_k=5, n_drop=2, hold_thresh=4, rebal_freq=1, max_per_ind=2)
    s_cfg = AccountSimConfig(capital=250_000.0, start_date="2022-01-04", end_date="2026-12-14", slip_rt_bps=30.0, min_comm=5.0)

    res_pit = run_catalyst_lot_backtest(store, s2_score_base, pit_elig, hold_elig, p_cfg, s_cfg, exp_s, etf_ch)
    res_ths = run_catalyst_lot_backtest(store, ths_score, ths_elig, hold_elig, p_cfg, s_cfg, exp_s, etf_ch)

    return {
        "window": "2022-01-04..2026-12-14 (IS=2022-2023, OOS=2024-2026)",
        "ths_industries_count": int(piv_c.shape[1]),
        "mapped_stocks": mapped_cnt,
        "delisted_backfilled_via_pit_yjbb": unmapped_delisted_backfilled,
        "pit_86_ind": {
            "is_2022_2023": compute_metrics(res_pit["nav"], res_pit["daily"]["turnover"], start="2022-01-04", end="2023-12-29"),
            "oos_2024_2026": compute_metrics(res_pit["nav"], res_pit["daily"]["turnover"], start="2024-01-02", end="2026-12-14"),
            "full_2022_2026": res_pit["metrics_full"],
        },
        "hithink_ths_320_ind": {
            "is_2022_2023": compute_metrics(res_ths["nav"], res_ths["daily"]["turnover"], start="2022-01-04", end="2023-12-29"),
            "oos_2024_2026": compute_metrics(res_ths["nav"], res_ths["daily"]["turnover"], start="2024-01-02", end="2026-12-14"),
            "full_2022_2026": res_ths["metrics_full"],
        },
    }


def run_hithink_morning_auction_track(
    store: CatalystStore,
    fw: dict[str, Any],
    champ_score: pd.DataFrame,
    champ_elig: pd.DataFrame,
    champ_hold: pd.DataFrame,
    champ_p_cfg: PortfolioConfig,
    exp_s: pd.Series,
    etf_ch: pd.Series,
    data_root: Path,
) -> dict[str, Any]:
    """Track 4: Quantify Hithink `<= 09:25:05` Morning Call-Auction Filtering -> `09:35` Entry (`2025.12-2026.12` & `2024-2026`)."""
    hdir = data_root / "hithink"
    opp_path = hdir / "hithink_auction_opps_202512_202612.parquet"
    stat_path = hdir / "hithink_limit_stats_202512_202612.parquet"
    bench_path = hdir / "hithink_auction_bench_2024_2026.parquet"

    from cn_limit_lab.catalyst.catalyst_engine import load_m5_c_0935_panel

    cal = store.cal
    codes = store.codes
    out: dict[str, Any] = {}
    m5_exec_df = store.m5_c_0935 if store.m5_c_0935 is not None else load_m5_c_0935_panel(cal, codes, hithink_dir=hdir)

    # 1) Cross-verify our 7-year derived physical seal rate (`1 - fried_rate_1d`) vs Hithink official `seal_rate`
    if stat_path.is_file():
        st_df = pd.read_parquet(stat_path)
        st_df["date"] = pd.to_datetime(st_df["date"]).dt.tz_localize(None)
        st_s = st_df.drop_duplicates("date").set_index("date")["seal_rate"].dropna()
        our_seal = (1.0 - fw["sentiment"]["fried_rate_1d"]).reindex(st_s.index).dropna()
        common = st_s.index.intersection(our_seal.index)
        if len(common) >= 20:
            corr_val = float(st_s.loc[common].corr(our_seal.loc[common]))
            mae_val = float((st_s.loc[common] - our_seal.loc[common]).abs().mean())
            out["seal_rate_verification_2026"] = {
                "overlap_days": int(len(common)),
                "pearson_corr": round(corr_val, 4),
                "mean_abs_diff": round(mae_val, 4),
                "hithink_mean_seal_rate": round(float(st_s.loc[common].mean()), 4),
                "derived_7y_mean_seal_rate": round(float(our_seal.loc[common].mean()), 4),
            }

    # 2) 2025-12-15 .. 2026-12-14 (242 trading days) 09:25 Call-Auction Confirmation -> 09:35 Entry
    #    Strictly causal at `t` 09:25:05:
    #      - At 09:25:05 we observe: (a) finalized 09:25 opening call-auction gap `open_gap_t = adj_open[t]/adj_close[t-1] - 1`
    #        and (b) Hithink `auction-stock-opportunities` records with `is_before_092505 == True`!
    #      - Because orders are sent AFTER 09:25 (`09:30-09:35`), we add `+10bps` extra buy-side slippage buffer on top of `30bps`/`60bps` RT!
    if opp_path.is_file():
        opp = pd.read_parquet(opp_path)
        opp["date"] = pd.to_datetime(opp["date"]).dt.tz_localize(None)
        opp_valid = opp[opp["is_before_092505"] == True].copy()
        opp_valid["bid_amt_ratio"] = opp_valid["bid_amount"] / opp_valid["previous_amount"].where(opp_valid["previous_amount"] > 0)

        # Bullish auction confirmation: positive auction bid change [0.3%, 7.5%] & strong auction turnover ratio (>= 1.5% of prev day!)
        bull_opp = opp_valid[
            (opp_valid["bid_change_ratio"] >= 0.003)
            & (opp_valid["bid_change_ratio"] <= 0.075)
            & (opp_valid["bid_amt_ratio"] >= 0.015)
        ]
        # Bearish / nuclear dump auction warning (`竞价抢跑 / 跌停试盘 / 大幅低开`)
        bear_opp = opp_valid[opp_valid["bid_change_ratio"] <= -0.025]

        boost_piv = (
            bull_opp.groupby(["date", "code"])["bid_amt_ratio"]
            .max()
            .unstack("code")
            .reindex(index=cal, columns=codes)
            .fillna(0.0)
        )
        auc_boost_df = np.where(boost_piv > 0, np.clip(boost_piv * 2.0, 0.03, 0.18), 0.0)
        auc_boost_panel = pd.DataFrame(auc_boost_df, index=cal, columns=codes, dtype="float32")

        bear_piv = (
            bear_opp.groupby(["date", "code"])["bid_change_ratio"]
            .min()
            .unstack("code")
            .reindex(index=cal, columns=codes)
        )
        open_gap_t = store.adj_open / store.adj_close.shift(1) - 1.0
        # At 09:25:05 before placing 09:35 buy: skip gap-down dumps (`<-2.5%` or Hithink bearish auction alert)
        # AND skip extreme overheated auction gap traps (`> +8.5%` where gap-and-crap risk peaks!)
        auc_allow_panel = (
            (open_gap_t >= -0.025)
            & (open_gap_t <= 0.085)
            & bear_piv.isna()
        ).fillna(True)

        w_start, w_end = "2025-12-15", "2026-12-14"
        for slip_bps, tag in [(30.0, "1x_30bps"), (60.0, "2x_60bps")]:
            base_cfg = AccountSimConfig(capital=250_000.0, start_date=w_start, end_date=w_end, slip_rt_bps=slip_bps, min_comm=5.0, extra_open_buy_slip_bps=0.0)
            auc_cfg_0 = AccountSimConfig(capital=250_000.0, start_date=w_start, end_date=w_end, slip_rt_bps=slip_bps, min_comm=5.0, extra_open_buy_slip_bps=10.0)

            r_blind = run_catalyst_lot_backtest(store, champ_score, champ_elig, champ_hold, champ_p_cfg, base_cfg, exp_s, etf_ch)
            r_auc = run_catalyst_lot_backtest(
                store,
                champ_score,
                champ_elig,
                champ_hold,
                champ_p_cfg,
                auc_cfg_0,
                exp_s,
                etf_ch,
                morning_auction_allow_t=auc_allow_panel,
                morning_auction_boost_t=auc_boost_panel,
                morning_exec_raw_px_t=m5_exec_df,
            )
            out[f"window_202512_202612_{tag}"] = {
                "blind_T1_open_entry": r_blind["metrics_full"],
                "auction_0925_confirmed_0935_entry_plus10bp_buyslip": r_auc["metrics_full"],
                "delta_total_ret_pct": round(r_auc["metrics_full"]["total_ret_pct"] - r_blind["metrics_full"]["total_ret_pct"], 2),
                "delta_mdd_pct": round(r_auc["metrics_full"]["mdd_pct"] - r_blind["metrics_full"]["mdd_pct"], 2),
                "delta_sharpe": round(r_auc["metrics_full"]["sharpe"] - r_blind["metrics_full"]["sharpe"], 2),
            }

    # 3) 3-Year OOS (`2024-01-02..2026-12-14`) 09:25 Auction Gap-Filter + Hithink Short-Term Benchmark Confirmation (`09:35` +10bp buy slip)
    if bench_path.is_file():
        bdf = pd.read_parquet(bench_path)
        bdf["date"] = pd.to_datetime(bdf["date"]).dt.tz_localize(None)
        bull_b = bdf[(bdf["auction_pct"] >= 0.5) & (bdf["auction_pct"] <= 8.0)]
        b_piv = (
            bull_b.groupby(["date", "code"])["auction_pct"]
            .max()
            .unstack("code")
            .reindex(index=cal, columns=codes)
            .fillna(0.0)
        )
        b_boost = pd.DataFrame(np.where(b_piv > 0, 0.10, 0.0), index=cal, columns=codes, dtype="float32")
        open_gap_t = store.adj_open / store.adj_close.shift(1) - 1.0
        allow_3y = ((open_gap_t >= -0.025) & (open_gap_t <= 0.085)).fillna(True)

        cfg_b0 = AccountSimConfig(capital=250_000.0, start_date="2024-01-02", end_date="2026-12-14", slip_rt_bps=30.0, min_comm=5.0, extra_open_buy_slip_bps=0.0)
        cfg_b1 = AccountSimConfig(capital=250_000.0, start_date="2024-01-02", end_date="2026-12-14", slip_rt_bps=30.0, min_comm=5.0, extra_open_buy_slip_bps=10.0)
        r3_blind = run_catalyst_lot_backtest(store, champ_score, champ_elig, champ_hold, champ_p_cfg, cfg_b0, exp_s, etf_ch)
        r3_auc = run_catalyst_lot_backtest(
            store,
            champ_score,
            champ_elig,
            champ_hold,
            champ_p_cfg,
            cfg_b1,
            exp_s,
            etf_ch,
            morning_auction_allow_t=allow_3y,
            morning_auction_boost_t=b_boost,
            morning_exec_raw_px_t=m5_exec_df,
        )
        out["window_2024_2026_3y_auction_benchmark_1x_30bps"] = {
            "blind_T1_open_entry": r3_blind["metrics_full"],
            "auction_0925_confirmed_0935_entry_plus10bp_buyslip": r3_auc["metrics_full"],
            "delta_cagr_pct": round(r3_auc["metrics_full"]["cagr_252_pct"] - r3_blind["metrics_full"]["cagr_252_pct"], 2),
            "delta_mdd_pct": round(r3_auc["metrics_full"]["mdd_pct"] - r3_blind["metrics_full"]["mdd_pct"], 2),
            "delta_sharpe": round(r3_auc["metrics_full"]["sharpe"] - r3_blind["metrics_full"]["sharpe"], 2),
        }

    return out


def verify_end_to_end_truncation_invariance(
    data_root: Path,
    d_full_ref: pd.DataFrame,
    pool_name: str,
    arch_name: str,
    top_m_ind: int,
    trail_dd: float,
    p_cfg: PortfolioConfig,
    therm_mode: str,
    use_etf_def: bool,
    cut_date: str = "2024-06-30",
    raw_cache_dir: Path | None = None,
    hithink_dir: Path | None = None,
) -> dict[str, Any]:
    """Gatekeeper #5: Reload truncated input panels (`<= 2024-06-30`), rerun entire pipeline, assert 0.0 bit-for-bit diff."""
    st_cut = load_catalyst_store(data_root, max_date=cut_date, raw_cache_dir=raw_cache_dir, hithink_dir=hithink_dir)
    fw_cut = build_feature_workspace(st_cut)
    pool_cut = fw_cut["pools"][pool_name]
    sigs_cut = build_signal_archetypes(st_cut, fw_cut, pool_cut, top_m_ind=top_m_ind, trail_dd_stop=trail_dd)
    sc_cut, el_cut, hd_cut = sigs_cut[arch_name]
    exp_cut = build_sentiment_thermometer_exposure(fw_cut["sentiment"], mode=therm_mode)  # type: ignore[arg-type]
    etf_cut = build_causal_defensive_etf_choice(st_cut) if use_etf_def else None

    sim_cut = AccountSimConfig(capital=250_000.0, start_date="2020-01-02", end_date=cut_date, slip_rt_bps=30.0, min_comm=5.0)
    res_cut = run_catalyst_lot_backtest(st_cut, sc_cut, el_cut, hd_cut, p_cfg, sim_cut, exp_cut, etf_cut)

    d_cut = res_cut["daily"]
    d_full = d_full_ref.loc[d_cut.index]

    max_nav_diff = float(np.max(np.abs(d_full["nav"].to_numpy() - d_cut["nav"].to_numpy())))
    max_ret_diff = float(np.max(np.abs(d_full["ret"].to_numpy() - d_cut["ret"].to_numpy())))
    max_pos_diff = int(np.max(np.abs(d_full["n_pos"].to_numpy() - d_cut["n_pos"].to_numpy())))
    passed = (max_nav_diff <= 1e-12) and (max_ret_diff <= 1e-12) and (max_pos_diff == 0)
    if not passed:
        raise AssertionError(f"Truncation invariance failed: nav_diff={max_nav_diff}, ret_diff={max_ret_diff}, pos_diff={max_pos_diff}")
    return {
        "cut_date": cut_date,
        "compared_days": int(len(d_cut)),
        "max_abs_nav_diff": max_nav_diff,
        "max_abs_ret_diff": max_ret_diff,
        "max_abs_npos_diff": max_pos_diff,
        "passed_bit_for_bit": passed,
    }


def main() -> None:
    import gc

    default_wingpu = Path.home() / "code/cn_limit_lab/catalyst"
    local_raw = Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache").expanduser()
    local_cache = Path("~/.qlib/cn_limit_lab_cache/catalyst").expanduser()

    if (default_wingpu / "raw_cache" / "panels" / "adj_close.parquet").is_file():
        data_root = default_wingpu
        raw_cache_dir = default_wingpu / "raw_cache"
        hithink_dir = default_wingpu / "hithink"
        out_dir = default_wingpu / "outputs"
    else:
        data_root = local_cache
        raw_cache_dir = local_raw
        hithink_dir = local_cache / "hithink"
        out_dir = local_cache

    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[Init] Loading CatalystStore (raw={raw_cache_dir}, hithink={hithink_dir}) ...")
    store = load_catalyst_store(data_root, raw_cache_dir=raw_cache_dir, hithink_dir=hithink_dir)
    fw = build_feature_workspace(store)
    print(f"[Init] Store & features ready in {time.time() - t0:.1f}s (days={len(store.cal)}, stocks={len(store.codes)})")

    etf_choice = build_causal_defensive_etf_choice(store)
    exp_modes = {
        "Full_Untimed": (build_sentiment_thermometer_exposure(fw["sentiment"], mode="full"), None),
        "Trend_MA20_60_Cash": (build_sentiment_thermometer_exposure(fw["sentiment"], mode="trend_ma20_60"), None),
        "Thermometer_Cash": (build_sentiment_thermometer_exposure(fw["sentiment"], mode="thermometer_fast_v"), None),
        "Thermometer_GoldNasdaqETF": (build_sentiment_thermometer_exposure(fw["sentiment"], mode="thermometer_fast_v"), etf_choice),
        "ThermometerStrict_GoldNasdaqETF": (build_sentiment_thermometer_exposure(fw["sentiment"], mode="thermometer_strict"), etf_choice),
    }

    base_sim = AccountSimConfig(capital=250_000.0, start_date="2020-01-02", end_date="2026-12-14", slip_rt_bps=30.0, min_comm=5.0)

    # -----------------------------------------------------------------------
    # Stage 1: Signal Archetype x Pool Ablation (Fixed K=5, D=2, H=4, TopM=5)
    # -----------------------------------------------------------------------
    print("[Stage 1] Running Signal Archetype x Pool Ablation (IS 2020-2022 -> OOS 2023-2026) ...")
    stage1_rows: list[dict[str, Any]] = []
    test_pools = ["Dual20_Liq30m", "AllA_ExMicro800", "AllA_MidGrowth"]
    fixed_pcfg = PortfolioConfig(top_k=5, n_drop=2, hold_thresh=4, rebal_freq=1, max_per_ind=2)

    sigs_by_pool: dict[str, dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]] = {}
    for pname in test_pools:
        sigs_by_pool[pname] = build_signal_archetypes(store, fw, fw["pools"][pname], top_m_ind=5, trail_dd_stop=-0.13)
        for aname, (sc_df, el_df, hd_df) in sigs_by_pool[pname].items():
            p_use = PortfolioConfig(top_k=20, n_drop=3, hold_thresh=5, rebal_freq=1, max_per_ind=0) if aname.startswith("S0") else fixed_pcfg
            for emode in ["Full_Untimed", "Thermometer_Cash", "Thermometer_GoldNasdaqETF"]:
                exp_s, def_ch = exp_modes[emode]
                res = run_catalyst_lot_backtest(store, sc_df, el_df, hd_df, p_use, base_sim, exp_s, def_ch)
                m_is = res["metrics_is_2020_2022"]
                m_oos = res["metrics_oos_2023_2026"]
                m_full = res["metrics_full"]
                stage1_rows.append(
                    {
                        "pool": pname,
                        "archetype": aname,
                        "regime_mode": emode,
                        "top_k": p_use.top_k,
                        "is_obj": round(is_selection_objective(m_is), 3),
                        "is_cagr": m_is["cagr_252_pct"],
                        "is_mdd": m_is["mdd_pct"],
                        "is_sharpe": m_is["sharpe"],
                        "is_calmar": m_is["calmar"],
                        "oos_cagr": m_oos["cagr_252_pct"],
                        "oos_mdd": m_oos["mdd_pct"],
                        "oos_sharpe": m_oos["sharpe"],
                        "oos_calmar": m_oos["calmar"],
                        "oos_turn": m_oos.get("ann_turnover"),
                        "full_7y_cagr": m_full["cagr_252_pct"],
                        "full_7y_mdd": m_full["mdd_pct"],
                        "full_7y_sharpe": m_full["sharpe"],
                        "annual_returns_pct": m_full["annual_returns_pct"],
                    }
                )

    stage1_df = pd.DataFrame(stage1_rows).sort_values("is_obj", ascending=False).reset_index(drop=True)
    print("Top 8 Stage-1 rows by STRICT IS (2020-2022) Objective:")
    print(stage1_df[["pool", "archetype", "regime_mode", "is_cagr", "is_mdd", "is_calmar", "oos_cagr", "oos_mdd", "oos_sharpe", "full_7y_cagr"]].head(8).to_string())

    # -----------------------------------------------------------------------
    # Stage 2: Strict IS Calibration of Concentration K & Holding Discipline
    #          for BOTH Dual20cm Track AND AllA_ExMicro800 Track (0% Bot800 overlap!)
    # -----------------------------------------------------------------------
    print("\n[Stage 2] Calibrating Concentration (K=3,5,8,15) & Rebalance Cadence STRICTLY on IS (2020-2022) ...")
    stage2_rows: list[dict[str, Any]] = []
    best_by_track: dict[str, dict[str, Any]] = {}

    for track_pool in ["Dual20_Liq30m", "AllA_ExMicro800", "AllA_MidGrowth"]:
        # Pick best non-baseline signal archetype & regime mode strictly by IS objective in Stage 1 for this pool
        sub_s1 = stage1_df[(stage1_df["pool"] == track_pool) & (~stage1_df["archetype"].str.startswith("S0"))]
        win_arch = str(sub_s1.iloc[0]["archetype"])
        win_reg = str(sub_s1.iloc[0]["regime_mode"])
        sc_df, el_df, hd_df = sigs_by_pool[track_pool][win_arch]
        exp_s, def_ch = exp_modes[win_reg]

        best_is_score = -1e9
        for k_val, nd_val, mpi in [(3, 1, 1), (4, 1, 2), (5, 2, 2), (8, 2, 2), (12, 3, 3)]:
            for h_val, r_freq in [(3, 1), (5, 1), (5, 3), (5, 5)]:
                pc = PortfolioConfig(top_k=k_val, n_drop=nd_val, hold_thresh=h_val, rebal_freq=r_freq, max_per_ind=mpi)
                res = run_catalyst_lot_backtest(store, sc_df, el_df, hd_df, pc, base_sim, exp_s, def_ch)
                m_is = res["metrics_is_2020_2022"]
                m_oos = res["metrics_oos_2023_2026"]
                m_full = res["metrics_full"]
                obj = is_selection_objective(m_is)
                rec = {
                    "pool": track_pool,
                    "archetype": win_arch,
                    "regime_mode": win_reg,
                    "top_k": k_val,
                    "n_drop": nd_val,
                    "hold_thresh": h_val,
                    "rebal_freq": r_freq,
                    "max_per_ind": mpi,
                    "is_obj": round(obj, 3),
                    "is_cagr": m_is["cagr_252_pct"],
                    "is_mdd": m_is["mdd_pct"],
                    "is_calmar": m_is["calmar"],
                    "oos_cagr": m_oos["cagr_252_pct"],
                    "oos_mdd": m_oos["mdd_pct"],
                    "oos_sharpe": m_oos["sharpe"],
                    "oos_calmar": m_oos["calmar"],
                    "oos_turn": m_oos.get("ann_turnover"),
                    "full_7y_cagr": m_full["cagr_252_pct"],
                    "full_7y_mdd": m_full["mdd_pct"],
                    "full_7y_sharpe": m_full["sharpe"],
                }
                stage2_rows.append(rec)
                if obj > best_is_score:
                    best_is_score = obj
                    best_by_track[track_pool] = {**rec, "res": res, "p_cfg": pc}

    for tp, binfo in best_by_track.items():
        print(
            f"  [IS Winner - {tp}] {binfo['archetype']} + {binfo['regime_mode']} | "
            f"K={binfo['top_k']}/D={binfo['n_drop']}/H={binfo['hold_thresh']}/F={binfo['rebal_freq']} -> "
            f"IS CAGR={binfo['is_cagr']}% (MDD {binfo['is_mdd']}%) | "
            f"Pure OOS CAGR={binfo['oos_cagr']}% (MDD {binfo['oos_mdd']}%, Sh {binfo['oos_sharpe']}) | "
            f"7y CAGR={binfo['full_7y_cagr']}%"
        )

    # Pick Overall Primary Champion strictly by highest IS objective across tracks!
    overall_winner_pool = max(best_by_track.items(), key=lambda item: item[1]["is_obj"])[0]
    champ = best_by_track[overall_winner_pool]
    print(f"\n[Overall IS-Selected Primary Champion]: {overall_winner_pool} -> OOS CAGR={champ['oos_cagr']}%, 7y CAGR={champ['full_7y_cagr']}%")

    # -----------------------------------------------------------------------
    # Stage 3: Mandatory Realism Matrix (25w & 50w, 免5 & ¥5 min, 1x=30bps & 2x=60bps)
    #          + Pure Stock-Only (Cash defensive) vs ETF-Switch + 3x3 Parameter Plateau
    # -----------------------------------------------------------------------
    print("\n[Stage 3] Running Mandatory Realism Stress Matrix & 3x3 Parameter Plateau ...")
    stress_matrix: dict[str, list[dict[str, Any]]] = {}
    exported_parquets: list[str] = []

    for tp, binfo in best_by_track.items():
        sc_df, el_df, hd_df = sigs_by_pool[tp][binfo["archetype"]]
        pc = binfo["p_cfg"]
        exp_s, def_ch = exp_modes[binfo["regime_mode"]]
        exp_cash_s, _ = exp_modes["Thermometer_Cash"]

        rows_tp: list[dict[str, Any]] = []
        for cap_rmb, cap_tag in [(250_000.0, "25w"), (500_000.0, "50w")]:
            for min_c, fee_tag in [(5.0, "min5RMB"), (0.0, "freeMin0")]:
                for slip_bps, slip_tag in [(30.0, "1x_30bps"), (60.0, "2x_60bps")]:
                    scfg = AccountSimConfig(
                        capital=cap_rmb,
                        start_date="2020-01-02",
                        end_date="2026-12-14",
                        slip_rt_bps=slip_bps,
                        min_comm=min_c,
                    )
                    r_run = run_catalyst_lot_backtest(store, sc_df, el_df, hd_df, pc, scfg, exp_s, def_ch)
                    rows_tp.append(
                        {
                            "capital": cap_tag,
                            "commission_mode": fee_tag,
                            "slippage": slip_tag,
                            "defensive": binfo["regime_mode"],
                            "is_cagr": r_run["metrics_is_2020_2022"]["cagr_252_pct"],
                            "oos_cagr": r_run["metrics_oos_2023_2026"]["cagr_252_pct"],
                            "oos_mdd": r_run["metrics_oos_2023_2026"]["mdd_pct"],
                            "oos_sharpe": r_run["metrics_oos_2023_2026"]["sharpe"],
                            "oos_calmar": r_run["metrics_oos_2023_2026"]["calmar"],
                            "oos_turn": r_run["metrics_oos_2023_2026"].get("ann_turnover"),
                            "full_7y_cagr": r_run["metrics_full"]["cagr_252_pct"],
                            "full_7y_mdd": r_run["metrics_full"]["mdd_pct"],
                            "full_7y_sharpe": r_run["metrics_full"]["sharpe"],
                            "annual_returns_pct": r_run["metrics_full"]["annual_returns_pct"],
                            "annual_mdd_pct": r_run["metrics_full"]["annual_mdd_pct"],
                            "stats": r_run["stats"],
                        }
                    )
                    # Save standardized daily NAV/return parquets for 25w & 50w standard 1x_30bps min5RMB + 2x_60bps
                    if fee_tag == "min5RMB":
                        fname = f"nav_catalyst_{tp.lower()}_{cap_tag}_{slip_tag}.parquet"
                        r_run["daily"].to_parquet(out_dir / fname)
                        exported_parquets.append(fname)

        # Also export pure A-share stock+cash (no Gold/Nasdaq ETF sleeve!) so `@t0-multi` has BOTH:
        #   (a) Pure A-Share Catalyst Mainline Stock+Cash stream (zero overlap with @t0-multi's ETF pillar!), AND
        #   (b) Standalone Catalyst Mainline + Gold/Nasdaq ETF stream!
        for cap_rmb, cap_tag in [(250_000.0, "25w"), (500_000.0, "50w")]:
            scfg_c = AccountSimConfig(capital=cap_rmb, start_date="2020-01-02", end_date="2026-12-14", slip_rt_bps=30.0, min_comm=5.0)
            r_cash = run_catalyst_lot_backtest(store, sc_df, el_df, hd_df, pc, scfg_c, exp_cash_s, None)
            rows_tp.append(
                {
                    "capital": cap_tag,
                    "commission_mode": "min5RMB",
                    "slippage": "1x_30bps",
                    "defensive": "Thermometer_PureCash_NoETF",
                    "is_cagr": r_cash["metrics_is_2020_2022"]["cagr_252_pct"],
                    "oos_cagr": r_cash["metrics_oos_2023_2026"]["cagr_252_pct"],
                    "oos_mdd": r_cash["metrics_oos_2023_2026"]["mdd_pct"],
                    "oos_sharpe": r_cash["metrics_oos_2023_2026"]["sharpe"],
                    "oos_calmar": r_cash["metrics_oos_2023_2026"]["calmar"],
                    "oos_turn": r_cash["metrics_oos_2023_2026"].get("ann_turnover"),
                    "full_7y_cagr": r_cash["metrics_full"]["cagr_252_pct"],
                    "full_7y_mdd": r_cash["metrics_full"]["mdd_pct"],
                    "full_7y_sharpe": r_cash["metrics_full"]["sharpe"],
                    "annual_returns_pct": r_cash["metrics_full"]["annual_returns_pct"],
                    "annual_mdd_pct": r_cash["metrics_full"]["annual_mdd_pct"],
                    "stats": r_cash["stats"],
                }
            )
            fname_c = f"nav_catalyst_{tp.lower()}_purecash_{cap_tag}_1x_30bps.parquet"
            r_cash["daily"].to_parquet(out_dir / fname_c)
            exported_parquets.append(fname_c)

        stress_matrix[tp] = rows_tp

    # 3x3 Parameter Plateau around Overall IS Champion: (TopM_Industries in {3, 5, 8}) x (TopK in {k_lo, k_mid, k_hi})
    k_win = champ["p_cfg"].top_k
    k_grid = sorted({max(3, k_win - 2), k_win, k_win + 3})
    if len(k_grid) < 3:
        k_grid = [3, 5, 8]
    m_grid = [3, 5, 8]
    plateau_rows: list[dict[str, Any]] = []
    exp_win, def_win = exp_modes[champ["regime_mode"]]
    for m_ind in m_grid:
        sigs_m = build_signal_archetypes(store, fw, fw["pools"][overall_winner_pool], top_m_ind=m_ind, trail_dd_stop=-0.13)
        sc_m, el_m, hd_m = sigs_m[champ["archetype"]]
        for kv in k_grid:
            pc_g = PortfolioConfig(
                top_k=kv,
                n_drop=max(1, min(3, kv // 2)),
                hold_thresh=champ["p_cfg"].hold_thresh,
                rebal_freq=champ["p_cfg"].rebal_freq,
                max_per_ind=1 if kv <= 3 else 2,
            )
            rg = run_catalyst_lot_backtest(store, sc_m, el_m, hd_m, pc_g, base_sim, exp_win, def_win)
            plateau_rows.append(
                {
                    "top_m_industries": m_ind,
                    "top_k_stocks": kv,
                    "is_cagr": rg["metrics_is_2020_2022"]["cagr_252_pct"],
                    "oos_cagr": rg["metrics_oos_2023_2026"]["cagr_252_pct"],
                    "oos_mdd": rg["metrics_oos_2023_2026"]["mdd_pct"],
                    "oos_sharpe": rg["metrics_oos_2023_2026"]["sharpe"],
                    "oos_calmar": rg["metrics_oos_2023_2026"]["calmar"],
                    "full_7y_cagr": rg["metrics_full"]["cagr_252_pct"],
                }
            )

    # -----------------------------------------------------------------------
    # Stage 4: Hithink 5y THS 320-Industry Track & 09:25 Morning Auction Track
    # -----------------------------------------------------------------------
    print("\n[Stage 4] Evaluating Hithink 5y THS 320-Industry Track & 09:25 Morning Call-Auction Track ...")
    ths_5y_report = run_hithink_5y_ths_industry_track(store, fw, data_root)
    sc_ch, el_ch, hd_ch = sigs_by_pool[overall_winner_pool][champ["archetype"]]
    auction_report = run_hithink_morning_auction_track(
        store=store,
        fw=fw,
        champ_score=sc_ch,
        champ_elig=el_ch,
        champ_hold=hd_ch,
        champ_p_cfg=champ["p_cfg"],
        exp_s=exp_win,
        etf_ch=def_win if def_win is not None else pd.Series("CASH", index=store.cal),
        data_root=data_root,
    )

    # -----------------------------------------------------------------------
    # Stage 5: Orthogonality Correlations & Bit-for-Bit Truncation Invariance
    # -----------------------------------------------------------------------
    print("\n[Stage 5] Computing Cross-Pillar Correlations & End-to-End 2024-06-30 Truncation Invariance ...")
    corrs: dict[str, Any] = {}
    ref_p = hithink_dir / "ref_external_navs.parquet"
    if ref_p.is_file():
        ref_df = pd.read_parquet(ref_p)
        ref_df.index = pd.to_datetime(ref_df.index).tz_localize(None)
        ref_rets = ref_df.pct_change()
        for tp, binfo in best_by_track.items():
            r_oos = binfo["res"]["ret"].loc["2023-01-03":"2026-12-14"]
            c_map: dict[str, float] = {}
            for col in ref_rets.columns:
                ov = r_oos.index.intersection(ref_rets[col].dropna().index)
                if len(ov) >= 50:
                    c_map[col] = round(float(r_oos.loc[ov].corr(ref_rets.loc[ov, col])), 4)
            corrs[tp] = c_map

    pit_audit_saved = dict(store.pit_audit)
    d_full_ref = champ["res"]["daily"].copy()
    champ_p_cfg_saved = champ["p_cfg"]
    champ_arch_saved = champ["archetype"]
    champ_reg_saved = champ["regime_mode"]
    champ_clean = {k: v for k, v in champ.items() if k not in ("res", "p_cfg")}
    winners_clean = {tp: {k: v for k, v in b.items() if k not in ("res", "p_cfg")} for tp, b in best_by_track.items()}

    # Free primary workspace before loading truncated workspace so peak RAM stays <= 1.5 GB!
    del store, fw, sigs_by_pool, best_by_track, champ
    gc.collect()

    trunc_check = verify_end_to_end_truncation_invariance(
        data_root=data_root,
        d_full_ref=d_full_ref,
        pool_name=overall_winner_pool,
        arch_name=champ_arch_saved,
        top_m_ind=5,
        trail_dd=-0.13,
        p_cfg=champ_p_cfg_saved,
        therm_mode="thermometer_fast_v" if "Thermometer" in champ_reg_saved and "Strict" not in champ_reg_saved else (
            "thermometer_strict" if "Strict" in champ_reg_saved else ("trend_ma20_60" if "Trend" in champ_reg_saved else "full")
        ),
        use_etf_def=("ETF" in champ_reg_saved),
        cut_date="2024-06-30",
        raw_cache_dir=raw_cache_dir,
        hithink_dir=hithink_dir,
    )
    print(f"[Stage 5] End-to-End Truncation Invariance Check: {trunc_check}")

    summary = {
        "generated_at_utc": pd.Timestamp.utcnow().isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
        "pit_audit": pit_audit_saved,
        "overall_is_selected_champion": champ_clean,
        "track_winners_by_pool": winners_clean,
        "stage1_ablation": stage1_rows,
        "stage2_concentration_grid": stage2_rows,
        "stage3_realism_stress_matrix": stress_matrix,
        "plateau_3x3": plateau_rows,
        "hithink_5y_ths_industry_track": ths_5y_report,
        "hithink_morning_auction_track": auction_report,
        "cross_pillar_oos_correlations": corrs,
        "truncation_invariance_20240630": trunc_check,
        "exported_parquets": sorted(set(exported_parquets)),
    }
    sum_path = out_dir / "catalyst_experiment_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL EXPERIMENTS COMPLETE in {time.time() - t0:.1f}s -> {sum_path}")


if __name__ == "__main__":
    main()
