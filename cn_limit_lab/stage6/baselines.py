"""Phase 1: HubStore Baseline Builders & Strict IS-Only (`2020-01-02..2022-12-30`) 5-Phase Reproduction.

Reproduces all online A-share baseline engines strictly from read-only `HubStore` + existing
cached OOF predictions (ZERO writes to production caches; ZERO OOS inspection during Phase 1):
  1. `M1` (`FocalMS45 + C4 + S2 ETF`)
  2. `M2 MicroSoft` (`85% FocalMS + 15% ZeroML 8-factor 5m + C4 + S2 ETF`)
  3. Phase 1 Zero-New-Data Micro Wins: `SW/PIT Ind <= 1` soft cap & `14:30` `Bot400_LimDn_1430 >= 4.5%` fuse
  4. `C2 Dual20_3y` (`ColabML Dual20_Lockup3y`, Untimed & Gold/Nasdaq Thermometer)
  5. `C3 STAR K6` (signal builder ready; OOF starts 2023-01-03 -> strictly blind until Phase 3!)
  6. `CSI300 V3+V1` (`v3_v1_open_50_50` Cascade Top20/Drop2/Hold5)
  7. `T2 CoreMacro_5` (`ThreeFactor K=2/S=40/E=20/SW=0.30/Cash` on 5 `T+0` cross-asset ETFs)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

_QLIB_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    _QLIB_ROOT,
    _QLIB_ROOT / "cn_limit_lab" / "micro_limit",
    _QLIB_ROOT / "cn_limit_lab" / "catalyst",
    _QLIB_ROOT / "cn_limit_lab" / "t0_multi",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cn_data_hub.v2.micro_5m import MICRO_5M_CORE8_COLS
from cn_data_hub.v2.query import HubStore
from cn_limit_lab._live_signals_micro import blend_m2_microsoft_signal, build_m2_zero_ml_5m_composite
from cn_limit_lab.micro_limit.micro_limit_engine import cs_rank_pct_np, cs_zscore_np
from cn_limit_lab.micro_limit.run_axis_c_asymmetry import (
    build_causal_etf_sleeve_weights,
    overlay_twostage_panic_vbottom,
)
from cn_limit_lab.t0_multi.run_pillar_t2_etf import (
    EtfLotSimConfig,
    ThreeFactorParams,
    build_three_factor_target_weights,
    run_etf_lot_backtest,
)
from cn_limit_lab.stage6.engine import (
    DEFAULT_HUB_ROOT,
    IS_END,
    IS_START,
    OOS_END,
    STAGE6_EXP_DIR,
    Stage6MarketBundle,
    Stage6PortfolioSpec,
    Stage6SimConfig,
    compute_nav_metrics,
    load_stage6_market_bundle,
    run_5phase_eval,
    run_stage6_lot_sim,
    scatter_panel_f32,
)

DEFAULT_M1_OOF_PQ = Path("~/.qlib/cn_limit_lab_cache/micro_limit/pred_focal_full105_oof.parquet").expanduser()
DEFAULT_M1_LIVE_PQ = Path("~/.qlib/hub_v2/models/micro_m1_focal_live/live_focal_preds.parquet").expanduser()
DEFAULT_CAT_OOF_PQ = Path("~/.qlib/cn_limit_lab_cache/catalyst/pred_catalyst_colab_oof.parquet").expanduser()
DEFAULT_CSI300_V3_PQ = Path("~/.qlib/csi300_v2_cache/v3_live_signals.parquet").expanduser()
DEFAULT_STAR_OOF_DIR = Path("~/.qlib/models/rolling_star_v2").expanduser()


def load_m1_focal_matrix(
    cal: pd.DatetimeIndex,
    codes: list[str],
    *,
    truncate_end_date: str | None = None,
) -> np.ndarray:
    """Load strictly causal M1 `focal_minesweep_blend` OOF + live predictions up to `truncate_end_date`."""
    oof_df = pd.read_parquet(DEFAULT_M1_OOF_PQ, columns=["date", "code", "focal_minesweep_blend"])
    oof_df["date"] = pd.to_datetime(oof_df["date"]).dt.tz_localize(None)
    parts = [oof_df]
    if DEFAULT_M1_LIVE_PQ.is_file():
        live_df = pd.read_parquet(DEFAULT_M1_LIVE_PQ, columns=["date", "code", "focal_minesweep_blend"])
        live_df["date"] = pd.to_datetime(live_df["date"]).dt.tz_localize(None)
        parts.append(live_df)
    all_df = pd.concat(parts, ignore_index=True)
    if truncate_end_date is not None:
        all_df = all_df[all_df["date"] <= pd.Timestamp(truncate_end_date)]
    all_df = all_df.dropna(subset=["focal_minesweep_blend"]).drop_duplicates(["date", "code"], keep="last")
    return scatter_panel_f32(all_df, "focal_minesweep_blend", cal, codes)


def load_m2_zero_ml_5m_matrix(
    cal: pd.DatetimeIndex,
    codes: list[str],
    bot400_mask: np.ndarray,
    *,
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    truncate_end_date: str | None = None,
) -> np.ndarray:
    """Load HubStore `fg_micro_5m` Core8 zero-ML 5m composite strictly truncated to `truncate_end_date`."""
    hs = HubStore(hub_root)
    eff_end = truncate_end_date or cal[-1].strftime("%Y-%m-%d")
    fg_5m = hs.load_features(groups=["fg_micro_5m"], columns=list(MICRO_5M_CORE8_COLS), end=eff_end)
    assert isinstance(fg_5m, pd.DataFrame)
    return build_m2_zero_ml_5m_composite(fg_5m, cal, codes, bot400_mask)


def build_micro_m1_m2_signals(
    bundle: Stage6MarketBundle,
    *,
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    truncate_end_date: str | None = None,
    w_5m: float = 0.15,
    sweep_cut: float = 0.45,
) -> dict[str, Any]:
    """Construct M1 & M2 signals, C4 exposure, S2 ETF weights, and 14:30 fuse."""
    store = bundle.store
    pm = bundle.pools_20m["bot400"]
    fms = load_m1_focal_matrix(store.cal, store.codes, truncate_end_date=truncate_end_date)
    score_5m = load_m2_zero_ml_5m_matrix(
        store.cal, store.codes, pm, hub_root=hub_root, truncate_end_date=truncate_end_date
    )
    m2_sig, m2_diag = blend_m2_microsoft_signal(fms, score_5m, pm, w_daily=1.0 - w_5m, w_5m=w_5m, min_coverage=0.80)

    def _to_twostage(sig_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_ok = pm & np.isfinite(sig_mat)
        rk = np.nan_to_num(cs_rank_pct_np(sig_mat, p_ok), nan=0.5).astype(np.float32)
        el = p_ok & (rk >= float(sweep_cut))
        sc = np.where(el, bundle.facs["neg_mv"], np.nan).astype(np.float32)
        return sc, el

    m1_sc, m1_el = _to_twostage(fms)
    m2_sc, m2_el = _to_twostage(m2_sig)

    exp_c4 = overlay_twostage_panic_vbottom(
        bundle.regime_df,
        brake_exp=0.0,
        dd10_trig=-0.075,
        limdn_trig=0.045,
        breadth_trig=0.22,
        v_bounce_trig=0.045,
        use_rel_strength_bleed=True,
        bleed_exp=0.0,
    )
    etf_s2 = build_causal_etf_sleeve_weights(store, "gold_nasdaq_trend_bond", rebal_freq=5)
    fuse_1430 = (
        (bundle.bot400_limdn_1430 >= 0.045).to_numpy(dtype=bool)
        if bundle.bot400_limdn_1430 is not None
        else None
    )
    return {
        "fms": fms,
        "score_5m": score_5m,
        "m2_sig": m2_sig,
        "m2_diag": m2_diag,
        "m1_score": m1_sc,
        "m1_elig": m1_el,
        "m2_score": m2_sc,
        "m2_elig": m2_el,
        "hold_safe": bundle.pools_20m["hold_safe"],
        "exp_c4": exp_c4,
        "etf_s2": etf_s2,
        "fuse_1430": fuse_1430,
    }


def build_catalyst_dual20_baseline(
    bundle: Stage6MarketBundle,
    *,
    truncate_end_date: str | None = None,
) -> dict[str, Any]:
    """Build C2 Dual20_3y baseline signal, pools, and Gold/Nasdaq thermometer using HubStore."""
    store = bundle.store
    cal, codes = store.cal, store.codes
    is_20cm = np.array([c.startswith(("SZ30", "SH68")) for c in codes], dtype=bool)
    tradable = (
        (store.amount_yuan > 0.0)
        & np.isfinite(store.circ_mv)
        & (store.circ_mv > 0.0)
        & np.isfinite(store.adj_close)
        & (store.adj_close > 0.0)
        & np.isfinite(store.raw_close)
        & (store.raw_close > 0.0)
    )
    amt_med20 = bundle.pools_20m["amt_med20"]
    hygiene = (
        tradable
        & (~store.is_st)
        & (store.listed_days >= 1095.0)
        & (store.raw_close >= 3.0)
        & (~store.pit_fin_risk)
        & is_20cm[None, :]
    )
    dual20_3y_pool = hygiene & (amt_med20 >= 2e7)
    hold_safe = tradable & (~store.is_st) & (~store.pit_fin_risk) & (store.raw_close >= 2.0) & is_20cm[None, :] & (store.listed_days >= 1095.0)

    # Load C2 Colab OOF predictions (forward-filled up to 2 days causally across stride-2 dates)
    cat_df = pd.read_parquet(DEFAULT_CAT_OOF_PQ, columns=["date", "code", "catalyst_ml_blend"])
    cat_df["date"] = pd.to_datetime(cat_df["date"]).dt.tz_localize(None)
    if truncate_end_date is not None:
        cat_df = cat_df[cat_df["date"] <= pd.Timestamp(truncate_end_date)]
    piv = cat_df.pivot_table(index="date", columns="code", values="catalyst_ml_blend", aggfunc="last")
    ml_mat = piv.reindex(index=cal, columns=codes).ffill(limit=2).to_numpy(dtype=np.float32)

    # Causal pure-rule anchor inside Dual20_3y
    facs = bundle.facs
    ovn_intra_rk = np.nan_to_num(cs_rank_pct_np(-facs["intra_minus_over_5d"], hold_safe), nan=0.5)
    no_ushad_rk = np.nan_to_num(cs_rank_pct_np(-facs["upper_shadow_5d"], hold_safe), nan=0.5)
    low_turn_rk = np.nan_to_num(cs_rank_pct_np(-facs["turn20"], hold_safe), nan=0.5)
    low_vol_rk = np.nan_to_num(cs_rank_pct_np(-facs["vol20"], hold_safe), nan=0.5)
    ep_rk = np.nan_to_num(cs_rank_pct_np(facs["pit_ep"], hold_safe), nan=0.5)
    roe_rk = np.nan_to_num(cs_rank_pct_np(facs["pit_roe"], hold_safe), nan=0.5)
    rule_rk = (0.20 * ovn_intra_rk + 0.15 * no_ushad_rk + 0.25 * low_turn_rk + 0.15 * low_vol_rk + 0.15 * ep_rk + 0.10 * roe_rk).astype(np.float32)

    ml_broad_rk = cs_rank_pct_np(ml_mat, hold_safe)
    ml_pool_rk = cs_rank_pct_np(ml_mat, dual20_3y_pool)
    el_rk = np.nan_to_num(cs_rank_pct_np(-store.circ_mv, hold_safe), nan=0.5)
    ml_fill = np.where(np.isfinite(ml_broad_rk), ml_broad_rk, rule_rk)
    c2_score = np.where(hold_safe, 0.45 * ml_fill + 0.35 * el_rk + 0.20 * rule_rk, np.nan).astype(np.float32)

    # Exact fried-board (`炸板`) mask: touched limit-up intraday but failed to close at limit-up
    n_cal_c, n_st_c = store.raw_close.shape
    lim_pct_c = np.full((n_cal_c, n_st_c), 0.10, dtype=np.float32)
    lim_pct_c[:, store.is_star] = 0.20
    is_cn_c = np.array([c.startswith("SZ30") for c in codes], dtype=bool)
    cn20_c = np.asarray(cal >= pd.Timestamp("2020-08-24"), dtype=bool)
    lim_pct_c[np.ix_(cn20_c, is_cn_c)] = 0.20
    prev_rc_c = pd.DataFrame(store.raw_close).ffill().shift(1).to_numpy(dtype=np.float32)
    touched_up = (store.raw_high >= prev_rc_c * (1.0 + lim_pct_c - 0.002)) & (store.amount_yuan > 0.0)
    limit_break_close = touched_up & (~store.limit_up_close)
    not_blowoff = (facs["ret1"] <= 0.145) & (~limit_break_close)
    c2_elig = dual20_3y_pool & (np.nan_to_num(ml_pool_rk, nan=0.0) >= 0.50) & not_blowoff

    # Causal Dual20 / A-share thermometer exposure (weekly breadth + limit-down panic brake)
    ac_df = pd.DataFrame(store.adj_close.astype(np.float64), index=cal, columns=codes)
    ma20 = ac_df.rolling(20, min_periods=10).mean()
    d20_df = pd.DataFrame(dual20_3y_pool, index=cal, columns=codes)
    br20 = (ac_df > ma20).astype(float).where(d20_df).mean(axis=1).fillna(0.5)
    ld_df = pd.DataFrame(store.limit_down_close, index=cal, columns=codes)
    ld_ratio = ld_df.astype(float).where(d20_df).mean(axis=1).fillna(0.0)
    raw_exp = pd.Series(1.0, index=cal, dtype=np.float64)
    raw_exp[br20 < 0.30] = 0.5
    raw_exp[(br20 < 0.18) | (ld_ratio >= 0.04)] = 0.0
    # Weekly sampled thermometer with instant panic exit
    wk_mask = (np.arange(len(cal)) % 5) == 0
    exp_wk = raw_exp.where(wk_mask).ffill().fillna(1.0)
    exp_therm = np.minimum(exp_wk, np.where((br20 < 0.18) | (ld_ratio >= 0.04), 0.0, 1.0))
    exp_therm_s = pd.Series(exp_therm, index=cal, dtype=np.float64)

    etf_s2 = build_causal_etf_sleeve_weights(store, "gold_nasdaq_trend_bond", rebal_freq=5)
    return {
        "dual20_3y_pool": dual20_3y_pool,
        "hold_safe": hold_safe,
        "c2_ml_mat": ml_mat,
        "c2_score": c2_score,
        "c2_elig": c2_elig,
        "exp_therm": exp_therm_s,
        "etf_s2": etf_s2,
    }


def build_csi300_v3v1_baseline(
    bundle: Stage6MarketBundle,
    *,
    truncate_end_date: str | None = None,
) -> dict[str, Any]:
    """Build CSI300 V3+V1 baseline signal matrix aligned to HubStore."""
    store = bundle.store
    df = pd.read_parquet(DEFAULT_CSI300_V3_PQ).reset_index()
    dcol = "datetime" if "datetime" in df.columns else "date"
    scol = "instrument" if "instrument" in df.columns else "code"
    df[dcol] = pd.to_datetime(df[dcol]).dt.tz_localize(None)
    if truncate_end_date is not None:
        df = df[df[dcol] <= pd.Timestamp(truncate_end_date)]
    score_mat = scatter_panel_f32(df, "v3_v1_open_50_50", store.cal, store.codes, date_col=dcol, code_col=scol)
    v3_mat = scatter_panel_f32(df, "v3_zscore_open", store.cal, store.codes, date_col=dcol, code_col=scol)
    v1_mat = scatter_panel_f32(df, "v1_zscore70", store.cal, store.codes, date_col=dcol, code_col=scol)
    tradable = (store.amount_yuan > 0.0) & np.isfinite(store.raw_close) & (store.raw_close > 0.0)
    elig = tradable & np.isfinite(score_mat)
    return {
        "v3_v1_score": score_mat,
        "v3_score": v3_mat,
        "v1_score": v1_mat,
        "elig": elig,
        "hold_safe": elig,
    }


def build_t2_coremacro5_baseline(
    bundle: Stage6MarketBundle,
    *,
    capital: float = 250_000.0,
    start_date: str = IS_START,
    end_date: str = IS_END,
    slip_rt_bps: float = 10.0,
    min_comm: float = 5.0,
) -> dict[str, Any]:
    """Run exact T2 CoreMacro_5 ThreeFactor 100-unit ETF lot backtest from HubStore."""
    store = bundle.store
    assert store.etfs is not None
    pool_qlib = ["SH518880", "SH513100", "SH513500", "SH513180", "SH511260"]
    params = ThreeFactorParams(
        bias_n=20, momentum_day=25, slope_n=40, eff_n=20,
        switch_val=0.30, top_k=2, abs_filter=True, bond_floor_code=None,
    )
    w_df = build_three_factor_target_weights(
        bundle.etf_adj_open_df[pool_qlib],
        bundle.etf_adj_high_df[pool_qlib],
        bundle.etf_adj_low_df[pool_qlib],
        bundle.etf_adj_close_df[pool_qlib],
        pool_qlib,
        params,
        use_cache=False,
    )
    etf_codes = store.etfs.codes
    panel_dict = {
        "raw_open": pd.DataFrame(store.etfs.raw_open, index=store.cal, columns=etf_codes),
        "raw_close": pd.DataFrame(store.etfs.raw_close, index=store.cal, columns=etf_codes),
        "adj_open": pd.DataFrame(store.etfs.adj_open, index=store.cal, columns=etf_codes),
        "adj_close": pd.DataFrame(store.etfs.adj_close, index=store.cal, columns=etf_codes),
        "amount_yuan": pd.DataFrame(store.etfs.amount_yuan, index=store.cal, columns=etf_codes),
        "limit_up_open": pd.DataFrame(False, index=store.cal, columns=etf_codes),
        "limit_down_open": pd.DataFrame(False, index=store.cal, columns=etf_codes),
    }
    is_t0_map = dict.fromkeys(etf_codes, True)
    bt = run_etf_lot_backtest(
        panel_dict,
        w_df,
        is_t0_map,
        EtfLotSimConfig(
            capital=capital,
            start_date=start_date,
            end_date=end_date,
            slip_rt_bps=slip_rt_bps,
            min_comm=min_comm,
        ),
    )
    return {
        "weights_df": w_df,
        "nav": bt["nav"],
        "turnover": bt["turnover"],
        "exposure": bt["exposure"],
        "metrics": compute_nav_metrics(bt["nav"], bt["turnover"]),
    }


def run_phase1_is_baseline_audit() -> dict[str, Any]:
    """Run Phase 1 strictly on IS (`2020-01-02 .. 2022-12-30`) — ZERO OOS (`2023-2026`) touched!"""
    t0 = time.time()
    STAGE6_EXP_DIR.mkdir(parents=True, exist_ok=True)

    # Load HubStore truncated strictly at IS_END so Phase 1 physically cannot see any OOS bar!
    bundle = load_stage6_market_bundle(truncate_end_date=IS_END, end_date=IS_END, load_silver_1430=True)
    store = bundle.store
    micro = build_micro_m1_m2_signals(bundle, truncate_end_date=IS_END)
    cat = build_catalyst_dual20_baseline(bundle, truncate_end_date=IS_END)
    csi = build_csi300_v3v1_baseline(bundle, truncate_end_date=IS_END)

    cfg_25_1x = Stage6SimConfig(capital=250_000.0, start_date=IS_START, end_date=IS_END, stock_slip_rt_bps=30.0, etf_slip_rt_bps=10.0, min_comm=5.0, def_mode="etf_lot")
    cfg_50_1x = Stage6SimConfig(capital=500_000.0, start_date=IS_START, end_date=IS_END, stock_slip_rt_bps=30.0, etf_slip_rt_bps=10.0, min_comm=0.0, def_mode="etf_lot")
    cfg_25_2x = Stage6SimConfig(capital=250_000.0, start_date=IS_START, end_date=IS_END, stock_slip_rt_bps=60.0, etf_slip_rt_bps=20.0, min_comm=5.0, def_mode="etf_lot")

    pspec_m = Stage6PortfolioSpec(mode="buffer", top_k=6, hold_buffer=18, rebal_freq=5, rebal_harvest_band=0.20, rebal_harvest_freq=5, max_per_ind=0)
    pspec_m_ind1 = Stage6PortfolioSpec(mode="buffer", top_k=6, hold_buffer=18, rebal_freq=5, rebal_harvest_band=0.20, rebal_harvest_freq=5, max_per_ind=1)
    pspec_c2 = Stage6PortfolioSpec(mode="buffer", top_k=10, hold_buffer=85, rebal_freq=5, rebal_harvest_band=0.25, rebal_harvest_freq=5, max_per_ind=2)
    pspec_csi = Stage6PortfolioSpec(mode="cascade", top_k=20, n_drop=2, hold_thresh=5, rebal_harvest_band=0.0, max_per_ind=0)

    def _pack(res: dict[str, Any]) -> dict[str, Any]:
        return {
            "cagr_mean": res["cagr_mean"],
            "cagr_std": res["cagr_std"],
            "sharpe_mean": res["sharpe_mean"],
            "maxdd_mean": res["maxdd_mean"],
            "calmar_mean": res["calmar_mean"],
            "turn_mean": res["turn_mean"],
            "phase_cagrs": res["phase_cagrs"],
        }

    results: dict[str, Any] = {
        "schema_version": "cn_stage6.phase1_is_baselines.v1",
        "window": [IS_START, IS_END],
        "oos_touched": False,
        "baselines_is_5phase": {},
    }

    # 1. M1 Baseline
    results["baselines_is_5phase"]["M1_Base_25w_1x"] = _pack(
        run_5phase_eval(store, micro["m1_score"], micro["m1_elig"], micro["hold_safe"], pspec_m, cfg_25_1x, exposure_s=micro["exp_c4"], etf_target_weights_np=micro["etf_s2"])
    )
    results["baselines_is_5phase"]["M1_Base_50w_1x"] = _pack(
        run_5phase_eval(store, micro["m1_score"], micro["m1_elig"], micro["hold_safe"], pspec_m, cfg_50_1x, exposure_s=micro["exp_c4"], etf_target_weights_np=micro["etf_s2"])
    )
    results["baselines_is_5phase"]["M1_Base_25w_2x"] = _pack(
        run_5phase_eval(store, micro["m1_score"], micro["m1_elig"], micro["hold_safe"], pspec_m, cfg_25_2x, exposure_s=micro["exp_c4"], etf_target_weights_np=micro["etf_s2"])
    )

    # 2. M2 MicroSoft Baseline + Phase 1 Zero-New-Data Wins (Ind <= 1, 14:30 Fuse)
    results["baselines_is_5phase"]["M2_MicroSoft_25w_1x"] = _pack(
        run_5phase_eval(store, micro["m2_score"], micro["m2_elig"], micro["hold_safe"], pspec_m, cfg_25_1x, exposure_s=micro["exp_c4"], etf_target_weights_np=micro["etf_s2"])
    )
    results["baselines_is_5phase"]["M2_MicroSoft_Ind1_25w_1x"] = _pack(
        run_5phase_eval(store, micro["m2_score"], micro["m2_elig"], micro["hold_safe"], pspec_m_ind1, cfg_25_1x, exposure_s=micro["exp_c4"], etf_target_weights_np=micro["etf_s2"])
    )
    results["baselines_is_5phase"]["M2_MicroSoft_Ind1_Fuse1430_25w_1x"] = _pack(
        run_5phase_eval(
            store, micro["m2_score"], micro["m2_elig"], micro["hold_safe"], pspec_m_ind1, cfg_25_1x,
            exposure_s=micro["exp_c4"], etf_target_weights_np=micro["etf_s2"],
            circuit_breaker_1430_np=micro["fuse_1430"],
            m5_c_1430_np=bundle.m5_c_1430,
            m5_vwap_1430_1455_np=bundle.m5_vwap_1430_1455,
        )
    )

    # 3. C2 Dual20_3y Baseline (Untimed & GoldNasdaq)
    cfg_c2_unt = Stage6SimConfig(capital=250_000.0, start_date=IS_START, end_date=IS_END, stock_slip_rt_bps=30.0, etf_slip_rt_bps=10.0, min_comm=5.0, def_mode="none_cash")
    results["baselines_is_5phase"]["C2_Dual20_3y_Untimed_25w_1x"] = _pack(
        run_5phase_eval(store, cat["c2_score"], cat["c2_elig"], cat["hold_safe"], pspec_c2, cfg_c2_unt)
    )
    results["baselines_is_5phase"]["C2_Dual20_3y_ThermETF_25w_1x"] = _pack(
        run_5phase_eval(store, cat["c2_score"], cat["c2_elig"], cat["hold_safe"], pspec_c2, cfg_25_1x, exposure_s=cat["exp_therm"], etf_target_weights_np=cat["etf_s2"])
    )

    # 4. CSI300 V3+V1 Baseline (50w mian5, 10bp liquid stock slip)
    cfg_csi = Stage6SimConfig(capital=500_000.0, start_date=IS_START, end_date=IS_END, stock_slip_rt_bps=10.0, etf_slip_rt_bps=10.0, min_comm=0.0, def_mode="none_cash")
    csi_res = run_stage6_lot_sim(store, csi["v3_v1_score"], csi["elig"], csi["hold_safe"], pspec_csi, cfg_csi)
    results["baselines_is_5phase"]["CSI300_V3V1_50w_10bp"] = csi_res["metrics"]

    # 5. T2 CoreMacro_5 Baseline
    t2_25 = build_t2_coremacro5_baseline(bundle, capital=250_000.0, start_date=IS_START, end_date=IS_END, slip_rt_bps=10.0, min_comm=5.0)
    t2_50 = build_t2_coremacro5_baseline(bundle, capital=500_000.0, start_date=IS_START, end_date=IS_END, slip_rt_bps=10.0, min_comm=0.0)
    results["baselines_is_5phase"]["T2_CoreMacro5_25w_10bp"] = t2_25["metrics"]
    results["baselines_is_5phase"]["T2_CoreMacro5_50w_10bp"] = t2_50["metrics"]

    results["elapsed_sec"] = round(time.time() - t0, 2)
    out_p = STAGE6_EXP_DIR / "phase1_is_baselines.json"
    out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)
    return results


if __name__ == "__main__":
    run_phase1_is_baseline_audit()
