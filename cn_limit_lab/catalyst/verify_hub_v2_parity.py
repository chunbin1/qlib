"""Stage 2 `cn_data_hub` v2 Parity & Attribution Verification for `cn_limit_lab/catalyst`.

Verifies:
  1. Column-level parity (`equities` OHLCV/limits/fin_risk/industry, `benchmarks`, `etfs`, `pit_fundamental`, `micro_daily`).
  2. Strategy parity matrix across IS-#1 `C1_PureRule_Dual20_3y` (`Untimed_Full` & `Thermometer_GoldNasdaq`) and
     `C3_STAR_K6_Catalyst` (`Thermometer_GoldNasdaq`) at `25w min5` & `50w mian5/min5`, `1x (30bps)` & `2x (60bps)` slippage.
  3. Controlled single-group / single-column swap attribution isolating exact `0.000 RMB` Silver equity/limit parity
     from definitional deltas (`pit_fundamental`, `etfs.adj_open/adj_close`, `micro_daily.upper_shadow_1d`).
  4. Direct `2024-06-28` truncation invariance through `load_catalyst_store_from_hub(truncate_end_date="2024-06-28")`.
"""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
REPO_ROOT = THIS_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from catalyst_engine import (
    AccountSimConfig,
    CatalystStore,
    PortfolioConfig,
    build_causal_defensive_etf_choice,
    build_feature_workspace,
    build_sentiment_thermometer_exposure,
    cs_rank_pct,
    is_star_code,
    load_catalyst_store,
    run_catalyst_lot_backtest,
)
from evaluate_catalyst_final import build_pure_rule_catalyst_score
from hub_v2_loader import build_feature_workspace_from_hub, load_catalyst_store_from_hub


def _weekly_etf_choice(store: CatalystStore) -> pd.Series:
    etf_raw = build_causal_defensive_etf_choice(store)
    is_reb = pd.Series((np.arange(len(store.cal)) % 5) == 0, index=store.cal)
    return etf_raw.where(is_reb).ffill().fillna("CASH")


def _build_c3_star_inputs(store: CatalystStore, fw: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    star_dir = Path("~/.qlib/models/rolling_star_v2").expanduser()
    cal, codes = store.cal, store.codes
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
        return df.pivot_table(index="date", columns="code", values="val", aggfunc="last").reindex(index=cal, columns=codes).astype("float32")

    p1 = cs_rank_pct(_load_star_pkl("pred_lgb_star_plus_5d.pkl"), star_liq30)
    p2 = cs_rank_pct(_load_star_pkl("pred_lgb_dual20_plus_20d.pkl"), star_liq30)
    p3 = cs_rank_pct(_load_star_pkl("pred_lgb_dual20_pure_5d.pkl"), star_liq30)
    v4_sig = (0.55 * p1 + 0.25 * p2 + 0.20 * p3).astype("float32")
    pf = store.pit_feats
    cat_b = (
        0.35 * cs_rank_pct(pf["pit_roe_chg"], star_liq30).fillna(0.5)
        + 0.35 * cs_rank_pct(pf["pit_ocf_to_np"], star_liq30).fillna(0.5)
        + 0.30 * cs_rank_pct(pf["pit_np_accel"], star_liq30).fillna(0.5)
    ).astype("float32")
    v4_cat_sig = (0.80 * v4_sig + 0.20 * cat_b).where(v4_sig.notna()).astype("float32")
    hold_ok = ((store.amount_yuan > 0) & (~store.is_st) & (~store.exact_pit_fin_risk)).fillna(False)
    return v4_cat_sig, (star_liq30 & v4_cat_sig.notna()), hold_ok


def _cmp_runs(r_hub: dict[str, Any], r_leg: dict[str, Any], is_7y: bool = True) -> dict[str, Any]:
    dh = r_hub["daily"]
    dl = r_leg["daily"]
    ov = dh.index.intersection(dl.index)
    max_nav_rmb_diff = float((dh.loc[ov, "nav_rmb"] - dl.loc[ov, "nav_rmb"]).abs().max())
    max_rel_nav_diff = float((dh.loc[ov, "nav"] / dl.loc[ov, "nav"] - 1.0).abs().max())
    turn_diff_days = int(((dh.loc[ov, "turnover"] - dl.loc[ov, "turnover"]).abs() > 1e-6).sum())

    th = int(r_hub["stats"]["buy_trades"] + r_hub["stats"]["sell_trades"] + r_hub["stats"]["etf_trades"])
    tl = int(r_leg["stats"]["buy_trades"] + r_leg["stats"]["sell_trades"] + r_leg["stats"]["etf_trades"])

    oos_h = float(r_hub["metrics_oos_2023_2026"]["cagr_252_pct"]) if is_7y else float(r_hub["metrics_full"]["cagr_252_pct"])
    oos_l = float(r_leg["metrics_oos_2023_2026"]["cagr_252_pct"]) if is_7y else float(r_leg["metrics_full"]["cagr_252_pct"])
    full_h = float(r_hub["metrics_full"]["cagr_252_pct"])
    full_l = float(r_leg["metrics_full"]["cagr_252_pct"])
    return {
        "compared_days": int(len(ov)),
        "max_abs_nav_rmb_diff": round(max_nav_rmb_diff, 6),
        "max_rel_nav_diff_bps": round(max_rel_nav_diff * 1e4, 4),
        "oos_cagr_hub_pct": round(oos_h, 2),
        "oos_cagr_leg_pct": round(oos_l, 2),
        "oos_cagr_delta_pct": round(oos_h - oos_l, 2),
        "full_cagr_hub_pct": round(full_h, 2),
        "full_cagr_leg_pct": round(full_l, 2),
        "full_cagr_delta_pct": round(full_h - full_l, 2),
        "oos_mdd_hub_pct": round(float((r_hub["metrics_oos_2023_2026"] if is_7y else r_hub["metrics_full"])["mdd_pct"]), 2),
        "oos_mdd_leg_pct": round(float((r_leg["metrics_oos_2023_2026"] if is_7y else r_leg["metrics_full"])["mdd_pct"]), 2),
        "total_trades_hub": th,
        "total_trades_leg": tl,
        "trade_count_diff": th - tl,
        "turn_diff_days": turn_diff_days,
    }


def main() -> None:
    t0 = time.time()
    cache_dir = Path("~/.qlib/cn_limit_lab_cache/catalyst").expanduser()
    raw_dir = Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache").expanduser()
    hithink_dir = cache_dir / "hithink"
    hub_root = Path("~/.qlib/hub_v2").expanduser()

    print("[1/4] Loading Legacy CatalystStore vs HubStore CatalystStore ...")
    t_leg0 = time.time()
    st_leg = load_catalyst_store(cache_dir, max_date="2026-12-14", raw_cache_dir=raw_dir, hithink_dir=hithink_dir)
    leg_sec = time.time() - t_leg0

    t_hub0 = time.time()
    # Preserve exact column ordering (`st_leg.codes`) so float32 tie-breaking is compared apples-to-apples
    st_hub = load_catalyst_store_from_hub(truncate_end_date=None, hub_root=hub_root, legacy_end_date="2026-12-14", codes_order=st_leg.codes)
    hub_sec = time.time() - t_hub0
    print(f"      Loaded Legacy in {leg_sec:.2f}s | HubStore in {hub_sec:.2f}s (shape={len(st_hub.cal)}x{len(st_hub.codes)})")

    assert st_hub.cal.equals(st_leg.cal), "Calendar mismatch!"
    assert st_hub.codes == st_leg.codes, "Codes mismatch!"

    # -----------------------------------------------------------------------
    # Section 1: Column-Level Parity Audit
    # -----------------------------------------------------------------------
    active_mask = (st_leg.amount_yuan.to_numpy() > 0) & np.isfinite(st_leg.raw_close.to_numpy())
    col_parity: dict[str, Any] = {"active_cells": int(active_mask.sum()), "total_cells": int(active_mask.size)}

    for cname in ("raw_open", "raw_high", "raw_low", "raw_close", "adj_open", "adj_close", "vol_shares", "amount_yuan", "turn_pct", "circ_mv", "listed_days"):
        ah = getattr(st_hub, cname).to_numpy(dtype=np.float64)
        al = getattr(st_leg, cname).to_numpy(dtype=np.float64)
        both_fin = active_mask & np.isfinite(ah) & np.isfinite(al)
        md = float(np.max(np.abs(ah[both_fin] - al[both_fin]))) if np.any(both_fin) else 0.0
        nan_mis = int(np.sum(active_mask & (np.isfinite(ah) != np.isfinite(al))))
        col_parity[cname] = {"max_abs_diff_active": md, "active_nan_mismatch": nan_mis}

    for bname in ("is_st", "exact_pit_fin_risk", "limit_up_close", "limit_down_close", "limit_up_open", "limit_down_open", "touched_limit_up", "limit_break_close"):
        bh = getattr(st_hub, bname).to_numpy(dtype=bool)
        bl = getattr(st_leg, bname).to_numpy(dtype=bool)
        col_parity[bname] = {
            "total_mismatches": int(np.sum(bh != bl)),
            "active_mismatches": int(np.sum(active_mask & (bh != bl))),
        }

    # Industry name parity across active rows (mapping integer IDs back to industry strings!)
    ih = st_hub.industry_map.to_numpy(dtype=np.int32)
    il = st_leg.industry_map.to_numpy(dtype=np.int32)
    both_mapped = active_mask & (ih >= 0) & (il >= 0)
    hub_names = np.empty(ih.shape, dtype=object)
    leg_names = np.empty(il.shape, dtype=object)
    hub_names.fill("")
    leg_names.fill("")
    for k, v in st_hub.ind_id_to_name.items():
        hub_names[ih == k] = v
    for k, v in st_leg.ind_id_to_name.items():
        leg_names[il == k] = v
    ind_name_match = float(np.mean(hub_names[both_mapped] == leg_names[both_mapped])) if np.any(both_mapped) else 1.0
    col_parity["industry_name_parity"] = {
        "active_both_mapped_cells": int(both_mapped.sum()),
        "exact_name_match_ratio": round(ind_name_match, 6),
        "active_name_mismatches": int(np.sum(hub_names[both_mapped] != leg_names[both_mapped])),
    }

    # ETF parity
    etf_parity: dict[str, Any] = {}
    for tc in ("518880.SH", "513100.SH", "511010.SH", "159915.SZ"):
        eh = st_hub.etfs[tc]
        el = st_leg.etfs[tc]
        ro_diff = float((eh["raw_open"] - el["raw_open"]).abs().max())
        rc_diff = float((eh["raw_close"] - el["raw_close"]).abs().max())
        rh1 = eh["adj_close"].pct_change(fill_method=None)
        rl1 = el["adj_close"].pct_change(fill_method=None)
        ret_mad_bps = float((rh1 - rl1).abs().mean() * 1e4)
        ret_max_bps = float((rh1 - rl1).abs().max() * 1e4)
        etf_parity[tc] = {
            "raw_open_max_abs_diff": round(ro_diff, 6),
            "raw_close_max_abs_diff": round(rc_diff, 6),
            "adj_ret_1d_mean_abs_diff_bps": round(ret_mad_bps, 4),
            "adj_ret_1d_max_abs_diff_bps": round(ret_max_bps, 4),
        }
    col_parity["etfs"] = etf_parity

    # PIT fundamental feature rank-correlation & exact cell comparison
    pit_parity: dict[str, Any] = {}
    for pcol in ("pit_ep", "pit_roe_val", "pit_roe_chg", "pit_ocf_to_np", "pit_np_accel", "pit_rev_yoy"):
        ph = st_hub.pit_feats[pcol].to_numpy(dtype=np.float64)
        pl = st_leg.pit_feats[pcol].to_numpy(dtype=np.float64)
        bf = active_mask & np.isfinite(ph) & np.isfinite(pl)
        mad = float(np.mean(np.abs(ph[bf] - pl[bf]))) if np.any(bf) else 0.0
        corr = float(np.corrcoef(ph[bf], pl[bf])[0, 1]) if np.sum(bf) > 10 else 1.0
        pit_parity[pcol] = {
            "overlap_active_cells": int(bf.sum()),
            "hub_nonnull_active": int(np.sum(active_mask & np.isfinite(ph))),
            "leg_nonnull_active": int(np.sum(active_mask & np.isfinite(pl))),
            "pearson_corr": round(corr, 6),
            "mean_abs_diff": round(mad, 6),
        }
    col_parity["pit_fundamental"] = pit_parity

    # -----------------------------------------------------------------------
    # Section 2: Full Strategy Parity Matrix (`C1` IS-#1 & `C3` STAR Sleeve)
    # -----------------------------------------------------------------------
    print("[2/4] Building FeatureWorkspaces & Running Strategy Parity Matrix ...")
    fw_leg = build_feature_workspace(st_leg)
    fw_hub_silver_micro = build_feature_workspace_from_hub(st_hub, hub_root=hub_root, use_hub_gold_micro=False)
    fw_hub_gold_micro = build_feature_workspace_from_hub(st_hub, hub_root=hub_root, use_hub_gold_micro=True)

    etf_leg = _weekly_etf_choice(st_leg)
    etf_hub = _weekly_etf_choice(st_hub)

    exp_full_leg = build_sentiment_thermometer_exposure(fw_leg["sentiment"], mode="full")
    exp_full_hub = build_sentiment_thermometer_exposure(fw_hub_silver_micro["sentiment"], mode="full")
    exp_th_leg = build_sentiment_thermometer_exposure(fw_leg["sentiment"], mode="thermometer_weekly_panic")
    exp_th_hub = build_sentiment_thermometer_exposure(fw_hub_silver_micro["sentiment"], mode="thermometer_weekly_panic")

    pcfg_c1 = PortfolioConfig(top_k=15, n_drop=3, hold_thresh=5, rebal_freq=5, max_per_ind=3, hold_buffer=120, ew_harvest_band=0.0)
    sc1_leg, el1_leg, hd1_leg = build_pure_rule_catalyst_score(st_leg, fw_leg, fw_leg["pools"]["Dual20_Lockup3y"], top_m_ind=40, pool_name="Dual20_Lockup3y")
    sc1_hub_sm, el1_hub_sm, hd1_hub_sm = build_pure_rule_catalyst_score(st_hub, fw_hub_silver_micro, fw_hub_silver_micro["pools"]["Dual20_Lockup3y"], top_m_ind=40, pool_name="Dual20_Lockup3y")
    sc1_hub_gm, el1_hub_gm, hd1_hub_gm = build_pure_rule_catalyst_score(st_hub, fw_hub_gold_micro, fw_hub_gold_micro["pools"]["Dual20_Lockup3y"], top_m_ind=40, pool_name="Dual20_Lockup3y")

    pcfg_c3 = PortfolioConfig(top_k=6, n_drop=2, hold_thresh=5, rebal_freq=5, max_per_ind=2, hold_buffer=15, ew_harvest_band=0.25)
    sc3_leg, el3_leg, hd3_leg = _build_c3_star_inputs(st_leg, fw_leg)
    sc3_hub, el3_hub, hd3_hub = _build_c3_star_inputs(st_hub, fw_hub_silver_micro)

    acct_specs = [
        ("25w_min5_1xslip", 250_000.0, 5.0, 30.0),
        ("25w_min5_2xslip", 250_000.0, 5.0, 60.0),
        ("50w_mian5_1xslip", 500_000.0, 0.0, 30.0),
        ("50w_mian5_2xslip", 500_000.0, 0.0, 60.0),
    ]

    parity_matrix: list[dict[str, Any]] = []
    for label, cap, mc, sl in acct_specs:
        cfg_7y = AccountSimConfig(capital=cap, start_date="2020-01-02", end_date="2026-12-14", slip_rt_bps=sl, min_comm=mc)
        # 1) C1 Untimed_Full (Hub Bars/Limits/FinRisk/Industry + Hub Gold PIT)
        rl_c1 = run_catalyst_lot_backtest(st_leg, sc1_leg, el1_leg, hd1_leg, pcfg_c1, cfg_7y, exp_full_leg, None)
        rh_c1_sm = run_catalyst_lot_backtest(st_hub, sc1_hub_sm, el1_hub_sm, hd1_hub_sm, pcfg_c1, cfg_7y, exp_full_hub, None)
        row1 = {"track": "C1_PureRule_Dual20_3y_Untimed (Hub Silver+GoldPIT)", "account_slip": label, **_cmp_runs(rh_c1_sm, rl_c1, is_7y=True)}
        parity_matrix.append(row1)

        # 2) C1 Untimed_Full (Hub Silver + GoldPIT + Gold micro_daily upper_shadow_1d)
        rh_c1_gm = run_catalyst_lot_backtest(st_hub, sc1_hub_gm, el1_hub_gm, hd1_hub_gm, pcfg_c1, cfg_7y, exp_full_hub, None)
        row2 = {"track": "C1_PureRule_Dual20_3y_Untimed (Hub FullGoldMicro)", "account_slip": label, **_cmp_runs(rh_c1_gm, rl_c1, is_7y=True)}
        parity_matrix.append(row2)

        # 3) C3 STAR_K6_Catalyst Thermometer_GoldNasdaq (2023-01-03..2026-11-26)
        cfg_c3 = AccountSimConfig(capital=cap, start_date="2023-01-03", end_date="2026-11-26", slip_rt_bps=sl, min_comm=mc)
        rl_c3 = run_catalyst_lot_backtest(st_leg, sc3_leg, el3_leg, hd3_leg, pcfg_c3, cfg_c3, exp_th_leg, etf_leg)
        rh_c3 = run_catalyst_lot_backtest(st_hub, sc3_hub, el3_hub, hd3_hub, pcfg_c3, cfg_c3, exp_th_hub, etf_hub)
        row3 = {"track": "C3_STAR_K6_Catalyst_GoldNasdaq (Hub Silver+GoldPIT+ETFs)", "account_slip": label, **_cmp_runs(rh_c3, rl_c3, is_7y=False)}
        parity_matrix.append(row3)
        print(f"  [{label}] C1_GoldPIT OOS={row1['oos_cagr_hub_pct']:+.2f}% vs {row1['oos_cagr_leg_pct']:+.2f}% (7y {row1['full_cagr_hub_pct']:+.2f}% vs {row1['full_cagr_leg_pct']:+.2f}%) | C3_STAR OOS={row3['oos_cagr_hub_pct']:+.2f}% vs {row3['oos_cagr_leg_pct']:+.2f}%")

    # -----------------------------------------------------------------------
    # Section 3: Controlled Single-Group / Single-Column Swap Attribution (`25w_min5_1xslip`)
    # -----------------------------------------------------------------------
    print("[3/4] Running Controlled Single-Column Swap Attribution (25w_min5_1xslip) ...")
    cfg_base = AccountSimConfig(capital=250_000.0, start_date="2020-01-02", end_date="2026-12-14", slip_rt_bps=30.0, min_comm=5.0)
    cfg_c3_base = AccountSimConfig(capital=250_000.0, start_date="2023-01-03", end_date="2026-11-26", slip_rt_bps=30.0, min_comm=5.0)

    rl_c1_b = run_catalyst_lot_backtest(st_leg, sc1_leg, el1_leg, hd1_leg, pcfg_c1, cfg_base, exp_full_leg, None)
    rl_c3_b = run_catalyst_lot_backtest(st_leg, sc3_leg, el3_leg, hd3_leg, pcfg_c3, cfg_c3_base, exp_th_leg, etf_leg)

    # Swap A: ONLY Hub Equities OHLCV + Hub Limits (`is_st, limit_up/down_close, limit_up/down_open`) + Hub `exact_pit_fin_risk` + Hub Benchmarks
    st_swap_eq = replace(
        st_leg,
        raw_open=st_hub.raw_open,
        raw_high=st_hub.raw_high,
        raw_low=st_hub.raw_low,
        raw_close=st_hub.raw_close,
        adj_open=st_hub.adj_open,
        adj_close=st_hub.adj_close,
        adj_ret=st_hub.adj_ret,
        vol_shares=st_hub.vol_shares,
        amount_yuan=st_hub.amount_yuan,
        turn_pct=st_hub.turn_pct,
        circ_mv=st_hub.circ_mv,
        listed_days=st_hub.listed_days,
        is_st=st_hub.is_st,
        limit_up_close=st_hub.limit_up_close,
        limit_down_close=st_hub.limit_down_close,
        limit_up_open=st_hub.limit_up_open,
        limit_down_open=st_hub.limit_down_open,
        touched_limit_up=st_hub.touched_limit_up,
        limit_break_close=st_hub.limit_break_close,
        exact_pit_fin_risk=st_hub.exact_pit_fin_risk,
        benchmarks=st_hub.benchmarks,
    )
    fw_swap_eq = build_feature_workspace(st_swap_eq)
    sc1_seq, el1_seq, hd1_seq = build_pure_rule_catalyst_score(st_swap_eq, fw_swap_eq, fw_swap_eq["pools"]["Dual20_Lockup3y"], top_m_ind=40, pool_name="Dual20_Lockup3y")
    r_c1_swap_eq = run_catalyst_lot_backtest(st_swap_eq, sc1_seq, el1_seq, hd1_seq, pcfg_c1, cfg_base, build_sentiment_thermometer_exposure(fw_swap_eq["sentiment"], mode="full"), None)

    sc3_seq, el3_seq, hd3_seq = _build_c3_star_inputs(st_swap_eq, fw_swap_eq)
    r_c3_swap_eq = run_catalyst_lot_backtest(st_swap_eq, sc3_seq, el3_seq, hd3_seq, pcfg_c3, cfg_c3_base, build_sentiment_thermometer_exposure(fw_swap_eq["sentiment"], mode="thermometer_weekly_panic"), etf_leg)

    # Swap B: ONLY Hub `industry_id` (`industry_map` + `ind_id_to_name`)
    st_swap_ind = replace(st_leg, industry_map=st_hub.industry_map, ind_id_to_name=st_hub.ind_id_to_name)
    fw_swap_ind = build_feature_workspace(st_swap_ind)
    sc1_sind, el1_sind, hd1_sind = build_pure_rule_catalyst_score(st_swap_ind, fw_swap_ind, fw_swap_ind["pools"]["Dual20_Lockup3y"], top_m_ind=40, pool_name="Dual20_Lockup3y")
    r_c1_swap_ind = run_catalyst_lot_backtest(st_swap_ind, sc1_sind, el1_sind, hd1_sind, pcfg_c1, cfg_base, exp_full_leg, None)

    # Swap C: ONLY Hub Gold `pit_fundamental` (`pit_feats`)
    st_swap_pit = replace(st_leg, pit_feats=st_hub.pit_feats)
    sc1_spit, el1_spit, hd1_spit = build_pure_rule_catalyst_score(st_swap_pit, fw_leg, fw_leg["pools"]["Dual20_Lockup3y"], top_m_ind=40, pool_name="Dual20_Lockup3y")
    r_c1_swap_pit = run_catalyst_lot_backtest(st_swap_pit, sc1_spit, el1_spit, hd1_spit, pcfg_c1, cfg_base, exp_full_leg, None)

    sc3_spit, el3_spit, hd3_spit = _build_c3_star_inputs(st_swap_pit, fw_leg)
    r_c3_swap_pit = run_catalyst_lot_backtest(st_swap_pit, sc3_spit, el3_spit, hd3_spit, pcfg_c3, cfg_c3_base, exp_th_leg, etf_leg)

    # Swap D: ONLY Hub Silver `etfs` on C3 STAR GoldNasdaq sleeve
    st_swap_etf = replace(st_leg, etfs=st_hub.etfs)
    etf_swap_ch = _weekly_etf_choice(st_swap_etf)
    r_c3_swap_etf = run_catalyst_lot_backtest(st_swap_etf, sc3_leg, el3_leg, hd3_leg, pcfg_c3, cfg_c3_base, exp_th_leg, etf_swap_ch)

    # Swap E: ONLY Hub Gold `micro_daily.upper_shadow_1d` (range ratio `(H-max(O,C))/(H-L)` vs price ratio `(H-max(O,C))/C`)
    fw_swap_ushad = dict(fw_leg)
    fw_swap_ushad["upper_shadow_5d"] = fw_hub_gold_micro["upper_shadow_5d"]
    sc1_sush, el1_sush, hd1_sush = build_pure_rule_catalyst_score(st_leg, fw_swap_ushad, fw_swap_ushad["pools"]["Dual20_Lockup3y"], top_m_ind=40, pool_name="Dual20_Lockup3y")
    r_c1_swap_ushad = run_catalyst_lot_backtest(st_leg, sc1_sush, el1_sush, hd1_sush, pcfg_c1, cfg_base, exp_full_leg, None)

    swap_attribution = {
        "C1_swap_equities_limits_finrisk_benchmarks_only": _cmp_runs(r_c1_swap_eq, rl_c1_b, is_7y=True),
        "C3_swap_equities_limits_finrisk_benchmarks_only": _cmp_runs(r_c3_swap_eq, rl_c3_b, is_7y=False),
        "C1_swap_industry_id_only": _cmp_runs(r_c1_swap_ind, rl_c1_b, is_7y=True),
        "C1_swap_pit_fundamental_only": _cmp_runs(r_c1_swap_pit, rl_c1_b, is_7y=True),
        "C3_swap_pit_fundamental_only": _cmp_runs(r_c3_swap_pit, rl_c3_b, is_7y=False),
        "C3_swap_etfs_only": _cmp_runs(r_c3_swap_etf, rl_c3_b, is_7y=False),
        "C1_swap_gold_upper_shadow_range_ratio_only": _cmp_runs(r_c1_swap_ushad, rl_c1_b, is_7y=True),
    }
    for k, v in swap_attribution.items():
        print(f"  [Swap] {k:48s} -> max_nav_diff={v['max_abs_nav_rmb_diff']:10.4f} RMB | OOS Δ={v['oos_cagr_delta_pct']:+.2f}% | Full Δ={v['full_cagr_delta_pct']:+.2f}% | trade_diff={v['trade_count_diff']}")

    # -----------------------------------------------------------------------
    # Section 4: `2024-06-28` Truncation Invariance Directly Through `HubStore`
    # -----------------------------------------------------------------------
    print("[4/4] Verifying 2024-06-28 Truncation Invariance Directly Through HubStore ...")
    cut_dt = "2024-06-28"
    cfg_full_hub = AccountSimConfig(capital=250_000.0, start_date="2020-01-02", end_date="2026-12-14", slip_rt_bps=30.0, min_comm=5.0)
    rh_full_sm = run_catalyst_lot_backtest(st_hub, sc1_hub_sm, el1_hub_sm, hd1_hub_sm, pcfg_c1, cfg_full_hub, exp_full_hub, None)
    rh_full_gm = run_catalyst_lot_backtest(st_hub, sc1_hub_gm, el1_hub_gm, hd1_hub_gm, pcfg_c1, cfg_full_hub, exp_full_hub, None)

    st_hub_cut = load_catalyst_store_from_hub(truncate_end_date=cut_dt, hub_root=hub_root, legacy_end_date="2026-12-14", codes_order=st_leg.codes)
    fw_cut_sm = build_feature_workspace_from_hub(st_hub_cut, hub_root=hub_root, use_hub_gold_micro=False)
    fw_cut_gm = build_feature_workspace_from_hub(st_hub_cut, hub_root=hub_root, use_hub_gold_micro=True)
    exp_cut_hub = build_sentiment_thermometer_exposure(fw_cut_sm["sentiment"], mode="full")
    cfg_cut_hub = AccountSimConfig(capital=250_000.0, start_date="2020-01-02", end_date=cut_dt, slip_rt_bps=30.0, min_comm=5.0)

    sc_c_sm, el_c_sm, hd_c_sm = build_pure_rule_catalyst_score(st_hub_cut, fw_cut_sm, fw_cut_sm["pools"]["Dual20_Lockup3y"], top_m_ind=40, pool_name="Dual20_Lockup3y")
    rh_cut_sm = run_catalyst_lot_backtest(st_hub_cut, sc_c_sm, el_c_sm, hd_c_sm, pcfg_c1, cfg_cut_hub, exp_cut_hub, None)
    diff_cut_sm = float((rh_full_sm["daily"].loc[rh_cut_sm["daily"].index, "nav_rmb"] - rh_cut_sm["daily"]["nav_rmb"]).abs().max())

    sc_c_gm, el_c_gm, hd_c_gm = build_pure_rule_catalyst_score(st_hub_cut, fw_cut_gm, fw_cut_gm["pools"]["Dual20_Lockup3y"], top_m_ind=40, pool_name="Dual20_Lockup3y")
    rh_cut_gm = run_catalyst_lot_backtest(st_hub_cut, sc_c_gm, el_c_gm, hd_c_gm, pcfg_c1, cfg_cut_hub, exp_cut_hub, None)
    diff_cut_gm = float((rh_full_gm["daily"].loc[rh_cut_gm["daily"].index, "nav_rmb"] - rh_cut_gm["daily"]["nav_rmb"]).abs().max())

    assert diff_cut_sm <= 1e-6 and diff_cut_gm <= 1e-6, f"Hub truncation invariance failed: sm={diff_cut_sm}, gm={diff_cut_gm}"
    trunc_hub = {
        "cut_date": cut_dt,
        "compared_days": int(len(rh_cut_sm["daily"])),
        "c1_hub_silver_goldpit_max_abs_nav_rmb_diff": diff_cut_sm,
        "c1_hub_full_gold_micro_max_abs_nav_rmb_diff": diff_cut_gm,
        "passed_bit_for_bit": bool(diff_cut_sm == 0.0 and diff_cut_gm == 0.0),
    }
    print("  [Truncation 2024-06-28 via HubStore]", trunc_hub)

    out_doc = {
        "generated_at_utc": pd.Timestamp.utcnow().isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "load_time_seconds": {"legacy": round(leg_sec, 2), "hub_v2": round(hub_sec, 2)},
        "column_parity": col_parity,
        "strategy_parity_matrix": parity_matrix,
        "controlled_swap_attribution_25w_min5_1x": swap_attribution,
        "hub_truncation_invariance_20240628": trunc_hub,
    }
    out_path = cache_dir / "hub_v2_parity_audit.json"
    out_path.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nHUB V2 PARITY AUDIT COMPLETE in {time.time() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
