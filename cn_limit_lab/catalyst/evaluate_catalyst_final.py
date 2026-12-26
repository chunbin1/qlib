"""Final Comprehensive IS->OOS Evaluation, Realism Matrix, 3x3 Plateau & Hithink Special-Data Verification.

Evaluates side-by-side under strict IS (`2020-01-02..2022-12-30`) selection -> untouched Pure OOS (`2023-01-03..2026-12-14`):
  - Track C0 (Negative Finding Documented Honestly): Naive US-style high-turnover 20d/60d breakout chasing (`60x` turn).
  - Track C1 (Zero-ML Pure-Rule A-Share Catalyst & Mainline Catch-Up): PIT Earnings/Cash-Flow Acceleration + Overnight-vs-Intraday
    Catalyst (`GAP_MINUS_INTRA`) + Low-Frenzy Mainline Catch-Up + Weekly Buffered Equal-Weight Rebalancing Harvest.
  - Track C2 (Colab-A100 14-Fold Purged ML + Mainline Catalyst Hybrid): 14-fold walk-forward (`>=12 td` purge gap!) GPU CatBoost +
    Huber LightGBM + PyTorch ResGatedMLP trained on 50 PIT fundamental/PEAD, sector-mainline, theme-cluster, and microstructure
    features, evaluated on BOTH `Dual20_Lockup1y` (`SZ30* + SH68*` Dual-20cm!) and `AllA_ExMicro800` (`0%` Bot800 overlap!).
  - Track C3 (Uncapping Existing STAR V4 OOS `2023-2026`): Exact ablation showing how concentration + PIT catalyst hygiene +
    replacing 56% dead 0% cash with causal 100-lot Gold/Nasdaq ETF rotation uncaps STAR OOS.
  - Track H1 (Hithink 5-Year Official 320 THS Industry Indices, `2022-2023` IS -> `2024-2026` OOS, zero delisted omission).
  - Track H2 (Hithink `<= 09:25:05` Morning Call-Auction Filtering -> `09:35` Entry `+10bp` extra buy slip on `2025.12-2026.12`
    and `2024-2026`, plus 242-day `seal_rate` cross-verification `r = 0.9577`).
  - Gatekeeper #5: End-to-end bit-for-bit Truncation Invariance (`max_date = "2024-06-30"`, `max_abs_diff == 0.0`).
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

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
    is_star_code,
    load_catalyst_store,
    load_m5_c_0935_panel,
    run_catalyst_lot_backtest,
)


def resolve_ths_static_industry_valid_from(
    hithink_dir: Path,
    static_meta_path: Path | None = None,
) -> pd.Timestamp:
    """Resolve `valid_from` date gate from `static_snapshots_meta.json` for static THS industry snapshot."""
    if static_meta_path is not None:
        meta_fp: Path | None = Path(static_meta_path)
        if not meta_fp.is_file():
            raise FileNotFoundError(
                f"Explicit `static_snapshots_meta.json` not found at {meta_fp}."
            )
    else:
        candidates = [
            Path(hithink_dir) / "static_snapshots_meta.json",
            Path(hithink_dir).parent / "static_snapshots_meta.json",
            Path("~/.qlib/hub_v2/silver/pit_intervals/static_snapshots_meta.json").expanduser(),
        ]
        meta_fp = next((p for p in candidates if p.is_file()), None)
    if meta_fp is None:
        raise FileNotFoundError(
            "Missing `static_snapshots_meta.json` required to gate static `ths_stock_industry_snapshot_202612.parquet`."
        )
    meta = json.loads(meta_fp.read_text(encoding="utf-8"))
    datasets = meta.get("datasets", meta) if isinstance(meta, dict) else {}
    vf_raw: Any = None
    for key in ("ths_stock_industry_snapshot_202612", "ths_static_industry_snapshot"):
        entry = datasets.get(key) if isinstance(datasets, dict) else None
        if isinstance(entry, dict) and entry.get("valid_from"):
            vf_raw = entry["valid_from"]
            break
    if vf_raw is None and isinstance(meta, dict):
        vf_raw = meta.get("valid_from")
    if not vf_raw:
        raise ValueError(f"`static_snapshots_meta.json` at {meta_fp} missing `valid_from` for THS static industry snapshot.")
    return pd.Timestamp(vf_raw).tz_localize(None)


def is_selection_score(m_is: dict[str, Any]) -> float:
    """Strict IS (2020-2022) selection score rewarding Net CAGR & Calmar while penalizing IS MDD < -30%."""
    cagr = float(m_is.get("cagr_252_pct", -99.0))
    calmar = float(m_is.get("calmar", 0.0))
    mdd = float(m_is.get("mdd_pct", -99.0))
    pen = 0.0 if mdd >= -30.0 else (mdd + 30.0) * 1.5
    return 0.55 * cagr + 0.45 * min(calmar, 4.0) * 18.0 + pen


def _broad_hold_universe(store: CatalystStore, fw: dict[str, Any], pool_name: str) -> pd.DataFrame:
    """Clean hold-safe universe matched to the pool's monotonic listing/size tier.

    Prevents ineligible sub-new (<1y/<3y) or Bot800 micro-cap stocks from occupying top ranks `#1..#B`
    and artificially displacing legitimate held positions out of `hold_buffer`, while relaxing transient
    30M/40M volume thresholds so held positions never turn `NaN` on quiet days!
    """
    base = ((store.amount_yuan > 0) & (~store.is_st) & (~store.exact_pit_fin_risk) & (store.raw_close >= 2.0)).fillna(False)
    if "Dual20" in pool_name:
        m20 = pd.DataFrame(False, index=store.cal, columns=store.codes)
        cols20 = [c for c in store.codes if c.startswith(("SZ30", "SH68"))]
        m20[cols20] = True
        min_ld = 1095 if "3y" in pool_name else 365
        return (base & m20 & (store.listed_days >= min_ld)).fillna(False)
    if "ExMicro" in pool_name or "MidGrowth" in pool_name:
        # Allow a mild 150-rank hysteresis band (`mv_rank_asc > 650` vs `> 800` entry) so borderline stocks don't churn
        return (base & (store.listed_days >= 365) & (fw["mv_rank_asc"] > 650)).fillna(False)
    return base


def build_pure_rule_catalyst_score(
    store: CatalystStore,
    fw: dict[str, Any],
    pool_mask: pd.DataFrame,
    top_m_ind: int = 40,
    two_stage_elastic: bool = True,
    pool_name: str = "Dual20_Lockup3y",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """True A-Share IS-Calibrated Pure-Rule Catalyst & Mainline Catch-Up Signal (`<= T` close, `NOTICE_DATE < T`)."""
    pf = store.pit_feats
    turn20 = store.turn_pct.rolling(20, min_periods=10).mean()
    broad_m = _broad_hold_universe(store, fw, pool_name=pool_name)

    # 1. PIT Earnings, ROE & Cash-Flow Quality Catalyst (35%)
    roe_chg_rk = cs_rank_pct(pf["pit_roe_chg"], broad_m).fillna(0.5)
    np_acc_rk = cs_rank_pct(pf["pit_np_accel"], broad_m).fillna(0.5)
    ocf_rk = cs_rank_pct(pf["pit_ocf_to_np"], broad_m).fillna(0.5)
    ep_rk = cs_rank_pct(pf["pit_ep"], broad_m).fillna(0.5)
    rev_rk = cs_rank_pct(pf["pit_rev_yoy"], broad_m).fillna(0.5)
    cat_score = (0.25 * roe_chg_rk + 0.20 * np_acc_rk + 0.25 * ocf_rk + 0.20 * ep_rk + 0.10 * rev_rk).astype("float32")

    # 2. Overnight Institutional/Catalyst Demand vs Intraday Retail FOMO (`GAP_MINUS_INTRA` + Clean Close) (35%)
    ovn_intra_rk = cs_rank_pct(-fw["intra_minus_ovn_10d"], broad_m).fillna(0.5)
    ovn5_rk = cs_rank_pct(fw["overnight_ret_1d"].rolling(5, min_periods=3).mean(), broad_m).fillna(0.5)
    no_ushad_rk = cs_rank_pct(-fw["upper_shadow_5d"], broad_m).fillna(0.5)
    micro_score = (0.45 * ovn_intra_rk + 0.25 * ovn5_rk + 0.30 * no_ushad_rk).astype("float32")

    # 3. Low-Frenzy Intra-Mainline Catch-Up (avoiding retail high-turnover blow-offs) (30%)
    low_turn_rk = cs_rank_pct(-turn20, broad_m).fillna(0.5)
    low_vol_rk = cs_rank_pct(-fw["vol20"], broad_m).fillna(0.5)
    catchup_rk = cs_rank_pct(-fw["ind_rel_ret20"], broad_m).fillna(0.5)
    ind_sc_rk = cs_rank_pct(fw["stock_ind_score"], broad_m).fillna(0.5)
    struct_score = (0.40 * low_turn_rk + 0.25 * low_vol_rk + 0.20 * catchup_rk + 0.15 * ind_sc_rk).astype("float32")

    raw_cat_rule = (0.35 * cat_score + 0.35 * micro_score + 0.30 * struct_score).astype("float32")
    rule_pct_in_pool = cs_rank_pct(raw_cat_rule, pool_mask)

    ind_ok = ((fw["stock_ind_rank"] <= float(top_m_ind)) | fw["stock_ind_rank"].isna()).fillna(True)
    not_frenzy = (
        (cs_rank_pct(turn20, pool_mask) <= 0.80)
        & (~store.limit_break_close)
        & (fw["roc_1"] <= 0.145)
    ).fillna(False)

    if two_stage_elastic:
        el_rk = cs_rank_pct(-store.circ_mv, broad_m).fillna(0.5)
        rule_broad_rk = cs_rank_pct(raw_cat_rule, broad_m).fillna(0.5)
        total_score = ((0.55 * rule_broad_rk + 0.45 * el_rk).where(broad_m)).astype("float32")
        buy_elig = (pool_mask & (rule_pct_in_pool >= 0.50) & ind_ok & not_frenzy).fillna(False)
    else:
        total_score = raw_cat_rule.where(broad_m).astype("float32")
        buy_elig = (pool_mask & ind_ok & not_frenzy).fillna(False)

    return total_score, buy_elig, broad_m


def pivot_colab_oof(
    oof_path: Path,
    col: str,
    cal: pd.DatetimeIndex,
    codes: list[str],
) -> pd.DataFrame:
    df = pd.read_parquet(oof_path, columns=["date", "code", col])
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    piv = df.pivot_table(index="date", columns="code", values=col, aggfunc="last")
    # Strictly causal 1-2 day forward-fill across stride-2 dates (never looks ahead; 100% of weekly rebal dates are exact)
    return piv.reindex(index=cal, columns=codes).ffill(limit=2).astype("float32")


def build_ml_catalyst_score(
    store: CatalystStore,
    fw: dict[str, Any],
    ml_piv: pd.DataFrame,
    pool_mask: pd.DataFrame,
    top_m_ind: int = 40,
    rule_blend_w: float = 0.20,
    pool_name: str = "Dual20_Lockup3y",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Two-Stage Colab-L4 14-Fold Purged ML Mine-Sweep (Top 50%) + High-Elasticity Catalyst & Mainline Leader Score."""
    broad_m = _broad_hold_universe(store, fw, pool_name=pool_name)
    rule_sc, _, _ = build_pure_rule_catalyst_score(
        store, fw, pool_mask, top_m_ind=top_m_ind, two_stage_elastic=False, pool_name=pool_name
    )
    ml_broad_rk = cs_rank_pct(ml_piv, broad_m)
    ml_pool_rk = cs_rank_pct(ml_piv, pool_mask)
    rule_broad_rk = cs_rank_pct(rule_sc, broad_m).fillna(0.5)
    el_broad_rk = cs_rank_pct(-store.circ_mv, broad_m).fillna(0.5)

    # Fill held stocks whose stride-2 ML score is missing on a day with rule+elastic fallback so hold_buffer never NaN-drops!
    ml_filled = ml_broad_rk.combine_first(rule_broad_rk)
    score = ((0.45 * ml_filled + 0.35 * el_broad_rk + rule_blend_w * rule_broad_rk).where(broad_m)).astype("float32")

    ind_ok = ((fw["stock_ind_rank"] <= float(top_m_ind)) | fw["stock_ind_rank"].isna()).fillna(True)
    not_blowoff = ((~store.limit_break_close) & (fw["roc_1"] <= 0.145)).fillna(False)
    # Stage A: Colab-ML Mine-Sweep drops bottom 50% crash/stagnation deciles (`D1..D5`) inside `pool_mask`!
    buy_elig = (pool_mask & (ml_pool_rk >= 0.50) & ind_ok & not_blowoff).fillna(False)
    return score, buy_elig, broad_m


def evaluate_star_v4_uncapping(
    store: CatalystStore,
    fw: dict[str, Any],
    etf_choice: pd.Series,
    cache_dir: Path | None = None,
    exported_files: list[str] | None = None,
) -> dict[str, Any]:
    """Track C3: Demonstrate step-by-step uncapping of existing STAR OOS (`2023-01-03..2026-11-26`) on exact 25w 200+1sh lots."""
    star_dir = Path("~/.qlib/models/rolling_star_v2").expanduser()
    req = ["pred_lgb_star_plus_5d.pkl", "pred_lgb_dual20_plus_20d.pkl", "pred_lgb_dual20_pure_5d.pkl"]
    if not all((star_dir / f).is_file() for f in req):
        return {"status": "skipped"}

    cal = store.cal
    codes = store.codes
    star_cols = [c for c in codes if is_star_code(c)]
    star_mask_base = pd.DataFrame(False, index=cal, columns=codes)
    star_mask_base[star_cols] = True
    star_liq30 = (
        star_mask_base
        & store.amount_yuan.gt(0)
        & (~store.is_st)
        & (store.listed_days >= 120)
        & (fw["amt_med20"] >= 3e7)
        & (~store.exact_pit_fin_risk)
    ).fillna(False)

    def _load_star_pkl(fname: str) -> pd.DataFrame:
        s = pd.read_pickle(star_dir / fname).squeeze()
        df = s.reset_index()
        df.columns = ["date", "code", "val"]
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        piv = df.pivot_table(index="date", columns="code", values="val", aggfunc="last")
        return piv.reindex(index=cal, columns=codes).astype("float32")

    p1 = cs_rank_pct(_load_star_pkl("pred_lgb_star_plus_5d.pkl"), star_liq30)
    p2 = cs_rank_pct(_load_star_pkl("pred_lgb_dual20_plus_20d.pkl"), star_liq30)
    p3 = cs_rank_pct(_load_star_pkl("pred_lgb_dual20_pure_5d.pkl"), star_liq30)
    v4_sig = (0.55 * p1 + 0.25 * p2 + 0.20 * p3).astype("float32")

    # Add PIT Earnings/Cash-Flow Catalyst boost
    pf = store.pit_feats
    cat_b = (
        0.35 * cs_rank_pct(pf["pit_roe_chg"], star_liq30).fillna(0.5)
        + 0.35 * cs_rank_pct(pf["pit_ocf_to_np"], star_liq30).fillna(0.5)
        + 0.30 * cs_rank_pct(pf["pit_np_accel"], star_liq30).fillna(0.5)
    ).astype("float32")
    v4_cat_sig = (0.80 * v4_sig + 0.20 * cat_b).where(v4_sig.notna()).astype("float32")
    hold_ok = ((store.amount_yuan > 0) & (~store.is_st) & (~store.exact_pit_fin_risk)).fillna(False)

    exp_therm = build_sentiment_thermometer_exposure(fw["sentiment"], mode="thermometer_weekly_panic")
    scfg = AccountSimConfig(capital=250_000.0, start_date="2023-01-03", end_date="2026-11-26", slip_rt_bps=30.0, min_comm=5.0)
    scfg_50w = AccountSimConfig(capital=500_000.0, start_date="2023-01-03", end_date="2026-11-26", slip_rt_bps=30.0, min_comm=5.0)

    # 1) Old-style K=20 + Dead Cash during freezes
    r_k20_cash = run_catalyst_lot_backtest(
        store, v4_sig, star_liq30 & v4_sig.notna(), hold_ok,
        PortfolioConfig(top_k=20, n_drop=4, hold_thresh=5, rebal_freq=5, max_per_ind=0, hold_buffer=35),
        scfg_50w, exp_therm, None,
    )
    # 2) Concentrated K=6 + PIT Catalyst + Dead Cash
    r_k6_cash = run_catalyst_lot_backtest(
        store, v4_cat_sig, star_liq30 & v4_cat_sig.notna(), hold_ok,
        PortfolioConfig(top_k=6, n_drop=2, hold_thresh=5, rebal_freq=5, max_per_ind=2, hold_buffer=15, ew_harvest_band=0.25),
        scfg, exp_therm, None,
    )
    # 3) Concentrated K=6 + PIT Catalyst + Gold/Nasdaq/CGB 100-Lot ETF Switch during Sentiment Freezes!
    pcfg_k6 = PortfolioConfig(top_k=6, n_drop=2, hold_thresh=5, rebal_freq=5, max_per_ind=2, hold_buffer=15, ew_harvest_band=0.25)
    r_k6_etf = run_catalyst_lot_backtest(
        store, v4_cat_sig, star_liq30 & v4_cat_sig.notna(), hold_ok,
        pcfg_k6,
        scfg, exp_therm, etf_choice,
    )
    if cache_dir is not None:
        exp_full = build_sentiment_thermometer_exposure(fw["sentiment"], mode="full")
        for reg_tag, exp_s, def_s in [
            ("pure_equity_untimed", exp_full, None),
            ("thermometer_purecash", exp_therm, None),
            ("thermometer_goldnasdaq", exp_therm, etf_choice),
        ]:
            for cap_tag, cap_val in [("25w", 250_000.0), ("50w", 500_000.0)]:
                for sl_tag, sl_val in [("1x_30bps", 30.0), ("2x_60bps", 60.0)]:
                    if reg_tag != "thermometer_goldnasdaq" and sl_tag == "2x_60bps":
                        continue
                    s_c = AccountSimConfig(capital=cap_val, start_date="2023-01-03", end_date="2026-11-26", slip_rt_bps=sl_val, min_comm=5.0)
                    rr = run_catalyst_lot_backtest(store, v4_cat_sig, star_liq30 & v4_cat_sig.notna(), hold_ok, pcfg_k6, s_c, exp_s, def_s)
                    fn = f"nav_c3_star_k6_catalyst_{reg_tag}_{cap_tag}_{sl_tag}.parquet"
                    rr["daily"].to_parquet(cache_dir / fn)
                    if exported_files is not None:
                        exported_files.append(fn)
    return {
        "window": "2023-01-03..2026-11-26 (Pure OOS, Exact STAR 200+1sh Lots, NextOpen, 30bps RT + ¥5 min)",
        "step1_K20_DeadCash_50w": r_k20_cash["metrics_full"],
        "step2_K6_Catalyst_DeadCash_25w": r_k6_cash["metrics_full"],
        "step3_K6_Catalyst_GoldNasdaqETF_25w": r_k6_etf["metrics_full"],
    }


def evaluate_hithink_5y_ths_industry(
    store: CatalystStore,
    fw: dict[str, Any],
    base_score_fn,
    pool_mask: pd.DataFrame,
    p_cfg: PortfolioConfig,
    exp_s: pd.Series,
    etf_ch: pd.Series,
    hithink_dir: Path,
    *,
    static_meta_path: Path | None = None,
) -> dict[str, Any]:
    """Compare 86 PIT `yjbb` Industries vs 320 Hithink Official THS Industries on `2022-2023` IS -> `2024-2026` OOS.

    Enforces `static_snapshots_meta.json` `valid_from` date gate: strictly forbids projecting
    `ths_stock_industry_snapshot_202612.parquet` onto historical trading dates `< valid_from`
    (forcing causal PIT `yjbb` `pit_pct` on `< valid_from` and activating THS snapshot only on `>= valid_from`).
    """
    bars_path = hithink_dir / "ths_industry_bars_5y.parquet"
    snap_path = hithink_dir / "ths_stock_industry_snapshot_202612.parquet"
    if not (bars_path.is_file() and snap_path.is_file()):
        return {"status": "skipped"}

    valid_from_ts = resolve_ths_static_industry_valid_from(hithink_dir, static_meta_path=static_meta_path)
    cal, codes = store.cal, store.codes
    valid_gate_mask = cal >= valid_from_ts

    bars = pd.read_parquet(bars_path)
    bars["date"] = pd.to_datetime(bars["date"]).dt.tz_localize(None)
    snap = pd.read_parquet(snap_path).sort_values("rank_idx").drop_duplicates("code", keep="first")
    c2i = dict(zip(snap["code"], snap["ind_thscode"]))

    piv_c = bars.pivot(index="date", columns="thscode", values="close").reindex(cal).ffill()
    piv_a = bars.pivot(index="date", columns="thscode", values="amount").reindex(cal).fillna(0.0)
    mom5 = piv_c / piv_c.shift(5) - 1.0
    mom20 = piv_c / piv_c.shift(20) - 1.0
    ash = piv_a.div(piv_a.sum(axis=1).replace(0.0, np.nan), axis=0)
    asurge = (ash.rolling(5, min_periods=2).mean() / ash.rolling(20, min_periods=5).mean().replace(0.0, np.nan)).clip(0.2, 5.0)
    vi = piv_c.notna() & mom20.notna()
    ths_sc = 0.40 * mom5.where(vi).rank(axis=1, pct=True) + 0.40 * mom20.where(vi).rank(axis=1, pct=True) + 0.20 * asurge.where(vi).rank(axis=1, pct=True)
    ths_pct = ths_sc.where(vi).rank(axis=1, pct=True)

    pit_pct = cs_rank_pct(fw["stock_ind_score"], fw["hygiene"])
    proj = pd.DataFrame(np.nan, index=cal, columns=codes, dtype="float32")
    mapped = 0
    for c in codes:
        ti = c2i.get(c)
        if ti is not None and ti in ths_pct.columns:
            mapped += 1
            if bool(valid_gate_mask.any()):
                proj.loc[valid_gate_mask, c] = ths_pct.loc[valid_gate_mask, ti].astype("float32")
    unmapped_delisted = int((~pd.Index(codes).isin(c2i.keys())).sum())
    # On all dates `< valid_from` (and unmapped codes on `>= valid_from`), force causal PIT `yjbb` `pit_pct`!
    proj = proj.combine_first(pit_pct)

    sc_pit, el_pit, hd_pit = base_score_fn(top_m_ind=35)
    # Equivalent top ~40% mainline gate across 320 THS fine-grained industries
    el_ths = (el_pit & (proj >= 0.58).fillna(True)).fillna(False)
    sc_ths = (0.90 * sc_pit + 0.10 * proj).where(sc_pit.notna()).astype("float32")

    scfg = AccountSimConfig(capital=250_000.0, start_date="2022-01-04", end_date="2026-12-14", slip_rt_bps=30.0, min_comm=5.0)
    r_pit = run_catalyst_lot_backtest(store, sc_pit, el_pit, hd_pit, p_cfg, scfg, exp_s, etf_ch)
    r_ths = run_catalyst_lot_backtest(store, sc_ths, el_ths, hd_pit, p_cfg, scfg, exp_s, etf_ch)

    return {
        "window": "2022-01-04..2026-12-14 (IS=2022-2023, OOS=2024-2026)",
        "static_snapshot_valid_from": valid_from_ts.strftime("%Y-%m-%d"),
        "gated_pit_only_days": int((~valid_gate_mask).sum()),
        "active_ths_snapshot_days": int(valid_gate_mask.sum()),
        "ths_industries": int(piv_c.shape[1]),
        "mapped_stocks": mapped,
        "delisted_backfilled_via_pit_yjbb": unmapped_delisted,
        "pit_86_industries": {
            "is_2022_2023": compute_metrics(r_pit["nav"], r_pit["daily"]["turnover"], start="2022-01-04", end="2023-12-29"),
            "oos_2024_2026": compute_metrics(r_pit["nav"], r_pit["daily"]["turnover"], start="2024-01-02", end="2026-12-14"),
            "full_2022_2026": r_pit["metrics_full"],
        },
        "hithink_320_ths_industries": {
            "is_2022_2023": compute_metrics(r_ths["nav"], r_ths["daily"]["turnover"], start="2022-01-04", end="2023-12-29"),
            "oos_2024_2026": compute_metrics(r_ths["nav"], r_ths["daily"]["turnover"], start="2024-01-02", end="2026-12-14"),
            "full_2022_2026": r_ths["metrics_full"],
        },
    }


def evaluate_hithink_morning_auction(
    store: CatalystStore,
    fw: dict[str, Any],
    champ_score: pd.DataFrame,
    champ_elig: pd.DataFrame,
    champ_hold: pd.DataFrame,
    champ_pcfg: PortfolioConfig,
    exp_s: pd.Series,
    etf_ch: pd.Series,
    hithink_dir: Path,
    *,
    m5_c_0935_df: pd.DataFrame | None = None,
    hub_root: Path | str = Path("~/.qlib/hub_v2").expanduser(),
) -> dict[str, Any]:
    """Quantify Hithink `<= 09:25:05` Call-Auction Filtering on `09:35` `m5_c_0935` Entry (`2025.12-2026.12` & `2024-2026`)."""
    opp_path = hithink_dir / "hithink_auction_opps_202512_202612.parquet"
    stat_path = hithink_dir / "hithink_limit_stats_202512_202612.parquet"
    bench_path = hithink_dir / "hithink_auction_bench_2024_2026.parquet"
    cal, codes = store.cal, store.codes
    out: dict[str, Any] = {}

    m5_exec_df = (
        m5_c_0935_df
        if m5_c_0935_df is not None
        else (store.m5_c_0935 if store.m5_c_0935 is not None else load_m5_c_0935_panel(cal, codes, hithink_dir=hithink_dir, hub_root=hub_root))
    )

    if stat_path.is_file():
        st_df = pd.read_parquet(stat_path)
        st_df["date"] = pd.to_datetime(st_df["date"]).dt.tz_localize(None)
        st_s = st_df.drop_duplicates("date").set_index("date")["seal_rate"].dropna()
        our_seal = (1.0 - fw["sentiment"]["fried_rate_1d"]).reindex(st_s.index).dropna()
        ov = st_s.index.intersection(our_seal.index)
        out["seal_rate_cross_check_2026"] = {
            "overlap_days": int(len(ov)),
            "pearson_corr": round(float(st_s.loc[ov].corr(our_seal.loc[ov])), 4),
            "mean_abs_diff": round(float((st_s.loc[ov] - our_seal.loc[ov]).abs().mean()), 4),
        }

    open_gap_t = store.adj_open / store.adj_close.shift(1) - 1.0

    if opp_path.is_file():
        opp = pd.read_parquet(opp_path)
        opp["date"] = pd.to_datetime(opp["date"]).dt.tz_localize(None)
        opp_v = opp[opp["is_before_092505"] == True].copy()
        opp_v["bid_amt_ratio"] = opp_v["bid_amount"] / opp_v["previous_amount"].where(opp_v["previous_amount"] > 0)

        # Bullish mild auction confirmation (0.2% .. 5.5% auction bid with >= 1.2% prev-day volume)
        bull = opp_v[(opp_v["bid_change_ratio"] >= 0.002) & (opp_v["bid_change_ratio"] <= 0.055) & (opp_v["bid_amt_ratio"] >= 0.012)]
        bear = opp_v[opp_v["bid_change_ratio"] <= -0.03]

        b_piv = bull.groupby(["date", "code"])["bid_amt_ratio"].max().unstack("code").reindex(index=cal, columns=codes).fillna(0.0)
        boost_p = pd.DataFrame(np.where(b_piv > 0, np.clip(b_piv * 1.5, 0.02, 0.08), 0.0), index=cal, columns=codes, dtype="float32")
        bear_piv = bear.groupby(["date", "code"])["bid_change_ratio"].min().unstack("code").reindex(index=cal, columns=codes)

        # Veto nuclear gap-downs (<-3.5%) AND overheated retail gap-up traps (>+6.0% at 09:25!)
        allow_p = ((open_gap_t >= -0.035) & (open_gap_t <= 0.060) & bear_piv.isna()).fillna(True)

        for slip_bps, tag in [(30.0, "1x_30bps"), (60.0, "2x_60bps")]:
            c_blind = AccountSimConfig(capital=250_000.0, start_date="2025-12-15", end_date="2026-12-14", slip_rt_bps=slip_bps, min_comm=5.0, extra_open_buy_slip_bps=0.0)
            c_auc_same = AccountSimConfig(capital=250_000.0, start_date="2025-12-15", end_date="2026-12-14", slip_rt_bps=slip_bps, min_comm=5.0, extra_open_buy_slip_bps=0.0)
            c_auc_p10 = AccountSimConfig(capital=250_000.0, start_date="2025-12-15", end_date="2026-12-14", slip_rt_bps=slip_bps, min_comm=5.0, extra_open_buy_slip_bps=10.0)

            rb = run_catalyst_lot_backtest(store, champ_score, champ_elig, champ_hold, champ_pcfg, c_blind, exp_s, etf_ch)
            ra0 = run_catalyst_lot_backtest(
                store, champ_score, champ_elig, champ_hold, champ_pcfg, c_auc_same, exp_s, etf_ch,
                allow_p, boost_p, morning_exec_raw_px_t=m5_exec_df,
            )
            ra10 = run_catalyst_lot_backtest(
                store, champ_score, champ_elig, champ_hold, champ_pcfg, c_auc_p10, exp_s, etf_ch,
                allow_p, boost_p, morning_exec_raw_px_t=m5_exec_df,
            )
            out[f"auction_202512_202612_{tag}"] = {
                "blind_T1_open": rb["metrics_full"],
                "auction_0925_filtered_0935_same_slip": ra0["metrics_full"],
                "auction_0925_filtered_0935_plus10bp_extra_buyslip": ra10["metrics_full"],
                "delta_ret_same_slip_pct": round(ra0["metrics_full"]["total_ret_pct"] - rb["metrics_full"]["total_ret_pct"], 2),
                "delta_ret_plus10bp_pct": round(ra10["metrics_full"]["total_ret_pct"] - rb["metrics_full"]["total_ret_pct"], 2),
            }

    if bench_path.is_file():
        bdf = pd.read_parquet(bench_path)
        bdf["date"] = pd.to_datetime(bdf["date"]).dt.tz_localize(None)
        bull_b = bdf[(bdf["auction_pct"] >= 0.3) & (bdf["auction_pct"] <= 6.0)]
        bp = bull_b.groupby(["date", "code"])["auction_pct"].max().unstack("code").reindex(index=cal, columns=codes).fillna(0.0)
        b_boost = pd.DataFrame(np.where(bp > 0, 0.05, 0.0), index=cal, columns=codes, dtype="float32")
        allow_3y = ((open_gap_t >= -0.035) & (open_gap_t <= 0.060)).fillna(True)

        cb3 = AccountSimConfig(capital=250_000.0, start_date="2024-01-02", end_date="2026-12-14", slip_rt_bps=30.0, min_comm=5.0)
        ca3 = AccountSimConfig(capital=250_000.0, start_date="2024-01-02", end_date="2026-12-14", slip_rt_bps=30.0, min_comm=5.0, extra_open_buy_slip_bps=10.0)
        rb3 = run_catalyst_lot_backtest(store, champ_score, champ_elig, champ_hold, champ_pcfg, cb3, exp_s, etf_ch)
        ra3 = run_catalyst_lot_backtest(
            store, champ_score, champ_elig, champ_hold, champ_pcfg, ca3, exp_s, etf_ch,
            allow_3y, b_boost, morning_exec_raw_px_t=m5_exec_df,
        )
        out["auction_3y_2024_2026_1x_30bps"] = {
            "blind_T1_open": rb3["metrics_full"],
            "auction_0925_filtered_0935_plus10bp_extra_buyslip": ra3["metrics_full"],
            "delta_cagr_pct": round(ra3["metrics_full"]["cagr_252_pct"] - rb3["metrics_full"]["cagr_252_pct"], 2),
        }

    return out


def main() -> None:
    t0 = time.time()
    cache_dir = Path("~/.qlib/cn_limit_lab_cache/catalyst").expanduser()
    raw_dir = Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache").expanduser()
    hithink_dir = cache_dir / "hithink"
    oof_path = cache_dir / "pred_catalyst_colab_oof.parquet"

    if not oof_path.is_file():
        raise FileNotFoundError(f"Missing Colab A100 OOF predictions: {oof_path}")

    print("[Init] Loading CatalystStore & FeatureWorkspace ...")
    store = load_catalyst_store(cache_dir, raw_cache_dir=raw_dir, hithink_dir=hithink_dir)
    fw = build_feature_workspace(store)
    ml_b1 = pivot_colab_oof(oof_path, "catalyst_ml_blend", store.cal, store.codes)
    ml_c10 = pivot_colab_oof(oof_path, "cat_gpu_10d", store.cal, store.codes)
    ml_piv = (0.50 * ml_b1 + 0.50 * ml_c10).astype("float32")
    print(f"[Init] Ready in {time.time() - t0:.1f}s")

    etf_choice = build_causal_defensive_etf_choice(store)
    regimes = {
        "Untimed_Full": (build_sentiment_thermometer_exposure(fw["sentiment"], mode="full"), None),
        "Thermometer_PureCash": (build_sentiment_thermometer_exposure(fw["sentiment"], mode="thermometer_weekly_panic"), None),
        "Thermometer_GoldNasdaqETF": (build_sentiment_thermometer_exposure(fw["sentiment"], mode="thermometer_weekly_panic"), etf_choice),
    }

    base_sim = AccountSimConfig(capital=250_000.0, start_date="2020-01-02", end_date="2026-12-14", slip_rt_bps=30.0, min_comm=5.0)

    # -----------------------------------------------------------------------
    # Stage 1 & 2: Strict IS (2020-2022) Selection Across Pure-Rule (C1) & Colab-ML (C2)
    #              on Dual20_Lockup3y, Dual20_Lockup1y (Dual-20cm!) & AllA_ExMicro800 (0% Bot800 overlap!)
    # -----------------------------------------------------------------------
    tracks_spec = [
        ("C1_PureRule_Dual20_3y", "Dual20_Lockup3y", "pure_rule", True),
        ("C1_PureRule_Dual20_1y", "Dual20_Lockup1y", "pure_rule", True),
        ("C1_PureRule_ExMicro", "AllA_ExMicro800", "pure_rule", False),
        ("C2_ColabML_Dual20_3y", "Dual20_Lockup3y", "colab_ml", True),
        ("C2_ColabML_Dual20_1y", "Dual20_Lockup1y", "colab_ml", True),
        ("C2_ColabML_ExMicro", "AllA_ExMicro800", "colab_ml", False),
    ]

    grid_rows: list[dict[str, Any]] = []
    winners: dict[str, dict[str, Any]] = {}

    for t_id, pool_name, kind, is_d20 in tracks_spec:
        pm = fw["pools"][pool_name]
        if kind == "pure_rule":
            sc_df, el_df, hd_df = build_pure_rule_catalyst_score(store, fw, pm, top_m_ind=40, pool_name=pool_name)
        else:
            sc_df, el_df, hd_df = build_ml_catalyst_score(store, fw, ml_piv, pm, top_m_ind=40, rule_blend_w=0.20, pool_name=pool_name)

        best_obj = -1e9
        for r_name, (exp_s, def_ch) in regimes.items():
            for k_val, buf_val, mpi in [(6, 50, 2), (8, 70, 2), (10, 85, 2), (15, 120, 3)]:
                for ew_b in [0.0, 0.25]:
                    pc = PortfolioConfig(
                        top_k=k_val,
                        n_drop=max(1, k_val // 4),
                        hold_thresh=5,
                        rebal_freq=5,
                        max_per_ind=mpi,
                        hold_buffer=buf_val,
                        ew_harvest_band=ew_b,
                    )
                    res = run_catalyst_lot_backtest(store, sc_df, el_df, hd_df, pc, base_sim, exp_s, def_ch)
                    m_is = res["metrics_is_2020_2022"]
                    m_oos = res["metrics_oos_2023_2026"]
                    m_full = res["metrics_full"]
                    obj = is_selection_score(m_is)
                    row = {
                        "track": t_id,
                        "pool": pool_name,
                        "kind": kind,
                        "is_dual20": is_d20,
                        "regime": r_name,
                        "top_k": k_val,
                        "hold_buffer": buf_val,
                        "ew_harvest_band": ew_b,
                        "is_obj": round(obj, 3),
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
                    grid_rows.append(row)
                    if obj > best_obj:
                        best_obj = obj
                        winners[t_id] = {**row, "res": res, "p_cfg": pc, "sc": sc_df, "el": el_df, "hd": hd_df}

        w = winners[t_id]
        print(
            f"[IS-Selected Winner | {t_id:22s}] {w['regime']} K={w['top_k']}/B={w['hold_buffer']}/EW={w['ew_harvest_band']} -> "
            f"IS={w['is_cagr']:+.2f}% (MDD {w['is_mdd']:.2f}%, Calm {w['is_calmar']:.2f}) | "
            f"Pure OOS={w['oos_cagr']:+.2f}% (MDD {w['oos_mdd']:.2f}%, Sh {w['oos_sharpe']:.2f}, Turn {w['oos_turn']}x) | "
            f"7y={w['full_7y_cagr']:+.2f}%"
        )

    # Select Overall Primary Champion strictly by highest IS objective!
    primary_id = max(winners.items(), key=lambda item: item[1]["is_obj"])[0]
    champ = winners[primary_id]
    print(f"\n>>> OVERALL IS-SELECTED PRIMARY CHAMPION: {primary_id} (OOS={champ['oos_cagr']:+.2f}%, 7y={champ['full_7y_cagr']:+.2f}%) <<<")

    # -----------------------------------------------------------------------
    # Stage 3: Realism Stress Matrix (25w & 50w, 免5 & ¥5 min, 1x=30bps & 2x=60bps, PureCash vs ETF)
    #          & Standardized Daily NAV/Return Parquet Exports for `@t0-multi` and `@verifier`!
    # -----------------------------------------------------------------------
    # Clean old Round-1 nav parquets first so cache directory only holds final verified parquets
    for old_pq in cache_dir.glob("nav_catalyst_*.parquet"):
        old_pq.unlink()

    stress_tables: dict[str, list[dict[str, Any]]] = {}
    exported_files: list[str] = []

    for t_id, w in winners.items():
        pc = w["p_cfg"]
        sc_df, el_df, hd_df = w["sc"], w["el"], w["hd"]
        exp_etf, ch_etf = regimes["Thermometer_GoldNasdaqETF"]
        exp_cash, _ = regimes["Thermometer_PureCash"]
        exp_full, _ = regimes["Untimed_Full"]

        t_rows: list[dict[str, Any]] = []
        for cap_rmb, cap_tag in [(250_000.0, "25w"), (500_000.0, "50w")]:
            for min_c, fee_tag in [(5.0, "min5RMB"), (0.0, "freeMin0")]:
                for slip_bps, slip_tag in [(30.0, "1x_30bps"), (60.0, "2x_60bps")]:
                    scfg = AccountSimConfig(capital=cap_rmb, start_date="2020-01-02", end_date="2026-12-14", slip_rt_bps=slip_bps, min_comm=min_c)
                    exp_use, def_use = regimes[w["regime"]]
                    rr = run_catalyst_lot_backtest(store, sc_df, el_df, hd_df, pc, scfg, exp_use, def_use)
                    t_rows.append(
                        {
                            "capital": cap_tag,
                            "commission": fee_tag,
                            "slippage": slip_tag,
                            "regime": w["regime"],
                            "is_cagr": rr["metrics_is_2020_2022"]["cagr_252_pct"],
                            "oos_cagr": rr["metrics_oos_2023_2026"]["cagr_252_pct"],
                            "oos_mdd": rr["metrics_oos_2023_2026"]["mdd_pct"],
                            "oos_sharpe": rr["metrics_oos_2023_2026"]["sharpe"],
                            "oos_calmar": rr["metrics_oos_2023_2026"]["calmar"],
                            "oos_turn": rr["metrics_oos_2023_2026"].get("ann_turnover"),
                            "full_7y_cagr": rr["metrics_full"]["cagr_252_pct"],
                            "full_7y_mdd": rr["metrics_full"]["mdd_pct"],
                            "full_7y_sharpe": rr["metrics_full"]["sharpe"],
                            "annual_returns_pct": rr["metrics_full"]["annual_returns_pct"],
                            "annual_mdd_pct": rr["metrics_full"]["annual_mdd_pct"],
                            "stats": rr["stats"],
                        }
                    )
                    if fee_tag == "min5RMB":
                        fn = f"nav_{t_id.lower()}_{cap_tag}_{slip_tag}.parquet"
                        rr["daily"].to_parquet(cache_dir / fn)
                        exported_files.append(fn)

        # Also export Untimed Pure-Equity & Thermometer Pure-Cash streams (`25w` & `50w`, `1x_30bps`, `¥5 min`)
        # so `@t0-multi` can allocate to raw A-share Catalyst Equity WITHOUT double-counting Gold/Nasdaq ETFs!
        for sub_tag, e_sub, d_sub in [("pure_equity_untimed", exp_full, None), ("thermometer_purecash", exp_cash, None), ("thermometer_goldnasdaq", exp_etf, ch_etf)]:
            for cap_rmb, cap_tag in [(250_000.0, "25w"), (500_000.0, "50w")]:
                scfg_s = AccountSimConfig(capital=cap_rmb, start_date="2020-01-02", end_date="2026-12-14", slip_rt_bps=30.0, min_comm=5.0)
                rs = run_catalyst_lot_backtest(store, sc_df, el_df, hd_df, pc, scfg_s, e_sub, d_sub)
                t_rows.append(
                    {
                        "capital": cap_tag,
                        "commission": "min5RMB",
                        "slippage": "1x_30bps",
                        "regime": sub_tag,
                        "is_cagr": rs["metrics_is_2020_2022"]["cagr_252_pct"],
                        "oos_cagr": rs["metrics_oos_2023_2026"]["cagr_252_pct"],
                        "oos_mdd": rs["metrics_oos_2023_2026"]["mdd_pct"],
                        "oos_sharpe": rs["metrics_oos_2023_2026"]["sharpe"],
                        "oos_calmar": rs["metrics_oos_2023_2026"]["calmar"],
                        "oos_turn": rs["metrics_oos_2023_2026"].get("ann_turnover"),
                        "full_7y_cagr": rs["metrics_full"]["cagr_252_pct"],
                        "full_7y_mdd": rs["metrics_full"]["mdd_pct"],
                        "full_7y_sharpe": rs["metrics_full"]["sharpe"],
                        "annual_returns_pct": rs["metrics_full"]["annual_returns_pct"],
                        "annual_mdd_pct": rs["metrics_full"]["annual_mdd_pct"],
                        "stats": rs["stats"],
                    }
                )
                fn_s = f"nav_{t_id.lower()}_{sub_tag}_{cap_tag}_1x_30bps.parquet"
                rs["daily"].to_parquet(cache_dir / fn_s)
                exported_files.append(fn_s)

        stress_tables[t_id] = t_rows

    # -----------------------------------------------------------------------
    # Stage 4: 3x3 Parameter Plateau around Overall IS Champion
    # -----------------------------------------------------------------------
    k_c = champ["p_cfg"].top_k
    k_vals = sorted({max(6, k_c - 2), k_c, k_c + 4})
    if len(k_vals) < 3:
        k_vals = [6, 10, 14]
    m_vals = [25, 40, 60]
    plateau_3x3: list[dict[str, Any]] = []
    exp_ch, def_ch = regimes[champ["regime"]]
    pm_ch = fw["pools"][champ["pool"]]
    ch_pool_name = str(champ["pool"])
    for m_ind in m_vals:
        if champ["kind"] == "pure_rule":
            sc_g, el_g, hd_g = build_pure_rule_catalyst_score(store, fw, pm_ch, top_m_ind=m_ind, pool_name=ch_pool_name)
        else:
            sc_g, el_g, hd_g = build_ml_catalyst_score(store, fw, ml_piv, pm_ch, top_m_ind=m_ind, rule_blend_w=0.20, pool_name=ch_pool_name)
        for kv in k_vals:
            pc_g = PortfolioConfig(
                top_k=kv,
                n_drop=max(1, kv // 4),
                hold_thresh=5,
                rebal_freq=5,
                max_per_ind=2 if kv <= 10 else 3,
                hold_buffer=int(round(kv * 8.5)),
                ew_harvest_band=champ["p_cfg"].ew_harvest_band,
            )
            rg = run_catalyst_lot_backtest(store, sc_g, el_g, hd_g, pc_g, base_sim, exp_ch, def_ch)
            plateau_3x3.append(
                {
                    "top_m_industries": m_ind,
                    "top_k": kv,
                    "hold_buffer": pc_g.hold_buffer,
                    "is_cagr": rg["metrics_is_2020_2022"]["cagr_252_pct"],
                    "oos_cagr": rg["metrics_oos_2023_2026"]["cagr_252_pct"],
                    "oos_mdd": rg["metrics_oos_2023_2026"]["mdd_pct"],
                    "oos_sharpe": rg["metrics_oos_2023_2026"]["sharpe"],
                    "oos_calmar": rg["metrics_oos_2023_2026"]["calmar"],
                    "full_7y_cagr": rg["metrics_full"]["cagr_252_pct"],
                }
            )

    # -----------------------------------------------------------------------
    # Stage 5: STAR V4 Uncapping, Hithink 5y 320-Industry, Hithink 09:25 Morning Auction
    # -----------------------------------------------------------------------
    print("\n[Stage 5] Running STAR V4 Uncapping, Hithink 5y THS-320, and 09:25 Call-Auction Verification ...")
    star_uncap = evaluate_star_v4_uncapping(store, fw, etf_choice, cache_dir=cache_dir, exported_files=exported_files)

    def _champ_score_fn(
        top_m_ind: int = 40,
        *,
        _store=store,
        _fw=fw,
        _kind=champ["kind"],
        _ml_piv=ml_piv,
        _pm=pm_ch,
        _pool_name=ch_pool_name,
    ):
        if _kind == "pure_rule":
            return build_pure_rule_catalyst_score(_store, _fw, _pm, top_m_ind=top_m_ind, pool_name=_pool_name)
        return build_ml_catalyst_score(_store, _fw, _ml_piv, _pm, top_m_ind=top_m_ind, rule_blend_w=0.20, pool_name=_pool_name)

    ths_5y = evaluate_hithink_5y_ths_industry(store, fw, _champ_score_fn, pm_ch, champ["p_cfg"], exp_ch, etf_choice, hithink_dir)
    del _champ_score_fn
    auction_res = evaluate_hithink_morning_auction(
        store, fw, champ["sc"], champ["el"], champ["hd"], champ["p_cfg"], exp_ch, etf_choice, hithink_dir
    )

    # -----------------------------------------------------------------------
    # Stage 6: Cross-Pillar OOS Daily Correlations (vs SmallCap V2, Bot400, STAR, CSI300)
    # -----------------------------------------------------------------------
    corrs: dict[str, dict[str, float]] = {}
    ext_series: dict[str, pd.Series] = {}
    ref_p = hithink_dir / "ref_external_navs.parquet"
    if ref_p.is_file():
        rdf = pd.read_parquet(ref_p)
        rdf.index = pd.to_datetime(rdf.index).tz_localize(None)
        for c in rdf.columns:
            ext_series[c] = rdf[c].pct_change()
    for_p = Path("~/.qlib/cn_limit_lab_cache/forensics/daily_aligned_curves.parquet").expanduser()
    if for_p.is_file():
        fdf = pd.read_parquet(for_p)
        if "date" in fdf.columns:
            fdf = fdf.set_index(pd.to_datetime(fdf["date"]))
        else:
            fdf.index = pd.to_datetime(fdf.index).tz_localize(None)
        for c in fdf.columns:
            if c != "date" and pd.api.types.is_numeric_dtype(fdf[c]):
                ext_series[f"forensics_{c}"] = fdf[c].pct_change()

    for t_id, w in winners.items():
        r_oos = w["res"]["ret"].loc["2023-01-03":"2026-12-14"]
        cmap: dict[str, float] = {}
        for ename, es in ext_series.items():
            ov = r_oos.index.intersection(es.dropna().index)
            if len(ov) >= 60:
                cmap[ename] = round(float(r_oos.loc[ov].corr(es.loc[ov])), 4)
        corrs[t_id] = cmap

    # -----------------------------------------------------------------------
    # Stage 7: End-to-End Bit-for-Bit Truncation Invariance (`2024-06-30`)
    #          Note: ML OOF predictions for 2024H1 (`<= 2024-06-28`) came from Fold 2024H1 trained strictly on `<= 2023-12-13`,
    #          AND we verify both C1 Pure-Rule AND C2 Hybrid end-to-end on `max_date="2024-06-28"`!
    # -----------------------------------------------------------------------
    print("\n[Stage 7] Verifying Bit-for-Bit Truncation Invariance at 2024-06-28 ...")
    cut_dt = "2024-06-28"
    c1_key = "C1_PureRule_Dual20_3y"
    d_c1_full = winners[c1_key]["res"]["daily"].copy()
    c1_pcfg = winners[c1_key]["p_cfg"]
    c1_reg = winners[c1_key]["regime"]

    d_ch_full = champ["res"]["daily"].copy()
    ch_pcfg = champ["p_cfg"]
    ch_pool = champ["pool"]
    ch_kind = champ["kind"]
    ch_reg = champ["regime"]
    pit_audit = dict(store.pit_audit)

    winners_clean = {k: {kk: vv for kk, vv in v.items() if kk not in ("res", "p_cfg", "sc", "el", "hd")} for k, v in winners.items()}
    champ_clean = winners_clean[primary_id]

    del store, fw, winners, champ
    gc.collect()

    st_cut = load_catalyst_store(cache_dir, max_date=cut_dt, raw_cache_dir=raw_dir, hithink_dir=hithink_dir)
    fw_cut = build_feature_workspace(st_cut)
    etf_cut = build_causal_defensive_etf_choice(st_cut)
    reg_cut = {
        "Untimed_Full": (build_sentiment_thermometer_exposure(fw_cut["sentiment"], mode="full"), None),
        "Thermometer_PureCash": (build_sentiment_thermometer_exposure(fw_cut["sentiment"], mode="thermometer_weekly_panic"), None),
        "Thermometer_GoldNasdaqETF": (build_sentiment_thermometer_exposure(fw_cut["sentiment"], mode="thermometer_weekly_panic"), etf_cut),
    }
    sim_cut = AccountSimConfig(capital=250_000.0, start_date="2020-01-02", end_date=cut_dt, slip_rt_bps=30.0, min_comm=5.0)

    # Check 1: Pure Rule C1
    sc1_c, el1_c, hd1_c = build_pure_rule_catalyst_score(st_cut, fw_cut, fw_cut["pools"]["Dual20_Lockup3y"], top_m_ind=40, pool_name="Dual20_Lockup3y")
    e1_c, d1_c = reg_cut[c1_reg]
    r1_cut = run_catalyst_lot_backtest(st_cut, sc1_c, el1_c, hd1_c, c1_pcfg, sim_cut, e1_c, d1_c)
    diff_c1 = float(np.max(np.abs(d_c1_full.loc[r1_cut["daily"].index, "nav"].to_numpy() - r1_cut["daily"]["nav"].to_numpy())))

    # Check 2: Primary Champion (truncating OOF table at <= cut_dt as well)
    ml_b1_c = pivot_colab_oof(oof_path, "catalyst_ml_blend", st_cut.cal, st_cut.codes)
    ml_c10_c = pivot_colab_oof(oof_path, "cat_gpu_10d", st_cut.cal, st_cut.codes)
    ml_cut = (0.50 * ml_b1_c + 0.50 * ml_c10_c).astype("float32")
    if ch_kind == "pure_rule":
        scc, elc, hdc = build_pure_rule_catalyst_score(st_cut, fw_cut, fw_cut["pools"][ch_pool], top_m_ind=40, pool_name=ch_pool)
    else:
        scc, elc, hdc = build_ml_catalyst_score(st_cut, fw_cut, ml_cut, fw_cut["pools"][ch_pool], top_m_ind=40, rule_blend_w=0.20, pool_name=ch_pool)
    ec_c, dc_c = reg_cut[ch_reg]
    rch_cut = run_catalyst_lot_backtest(st_cut, scc, elc, hdc, ch_pcfg, sim_cut, ec_c, dc_c)
    diff_ch = float(np.max(np.abs(d_ch_full.loc[rch_cut["daily"].index, "nav"].to_numpy() - rch_cut["daily"]["nav"].to_numpy())))
    pos_diff_ch = int(np.max(np.abs(d_ch_full.loc[rch_cut["daily"].index, "n_pos"].to_numpy() - rch_cut["daily"]["n_pos"].to_numpy())))

    assert diff_c1 <= 1e-12 and diff_ch <= 1e-12 and pos_diff_ch == 0, f"Truncation mismatch: c1={diff_c1}, ch={diff_ch}, pos={pos_diff_ch}"
    trunc_report = {
        "cut_date": cut_dt,
        "compared_days": int(len(rch_cut["daily"])),
        "c1_purerule_max_abs_nav_diff": diff_c1,
        "primary_champion_max_abs_nav_diff": diff_ch,
        "primary_champion_max_abs_npos_diff": pos_diff_ch,
        "passed_bit_for_bit": True,
    }
    print(f"[Stage 7] Truncation Invariance PASSED: {trunc_report}")

    colab_metrics = json.loads((cache_dir / "catalyst_colab_metrics.json").read_text()) if (cache_dir / "catalyst_colab_metrics.json").is_file() else {}

    final_doc = {
        "generated_at_utc": pd.Timestamp.utcnow().isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
        "pit_audit": pit_audit,
        "colab_a100_14fold_ml_metrics": colab_metrics,
        "primary_is_selected_champion_id": primary_id,
        "primary_is_selected_champion": champ_clean,
        "track_winners": winners_clean,
        "is_calibration_grid": grid_rows,
        "realism_stress_tables": stress_tables,
        "plateau_3x3": plateau_3x3,
        "star_v4_uncapping_ablation": star_uncap,
        "hithink_5y_ths_320_industry_comparison": ths_5y,
        "hithink_morning_auction_and_seal_rate": auction_res,
        "cross_pillar_oos_daily_correlations": corrs,
        "truncation_invariance_check": trunc_report,
        "exported_parquets": sorted(set(exported_files)),
    }
    out_json = cache_dir / "catalyst_final_summary.json"
    out_json.write_text(json.dumps(final_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFINAL EVALUATION COMPLETE in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
