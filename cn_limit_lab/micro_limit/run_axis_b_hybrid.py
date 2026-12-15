"""Axis B — ML + Rule Hybrid Sharpening & Anti-Lottery Concentration Exploration.

Strictly IS-selected (`2020-01-02 .. 2022-12-30`) on `25w` `最低5元` `30bps` RT exact integer lots,
evaluated untouched on Pure OOS (`2023-01-03 .. 2026-12-14`) across `1x` (`30bps`) & `2x` (`60bps`)
slippage and `25w`/`50w` `免5`/`最低5元`.

Key Hypotheses Tested:
  B1. Diagnosing & Fixing V2 Top-Decile Inversion:
      - Compare V2 individual & fusion OOF predictions (`lgb_open_3d`, `lgb_open_5d`, `lgb_szneut_3d`,
        `lgb_rank_3d` [inverted lottery detector], `cat_open_3d`, `cat_szneut_3d`, `master_open`,
        `gru_open`, `deep_open_blend` [Full106], `v2_clean_fusion`).
      - Test De-Skewed Monotonic Blends (`Mono_DeepCat`, `DeLottery_Fusion = v2_clean_fusion - 0.25*z(lgb_rank_3d)`)
        and Rule-Gated Anti-Lottery Filtering (`LowTurn + NoBlowoff + IntradayAccum`).
  B2. Dual-Stage ML+Rule Hybrid Families (inside capacity-scaled clean micro/small-cap pools):
      - H0_Baseline_V2Champ: Bot800 + GBDT_clean MineSweep25 + Size (K20/D2/H5 reference).
      - H1_PureMonoML: Monotonic `Deep(Full106) + CatSzNeut` direct ranking.
      - H2_DeLotteryML_Size50: De-skewed ML (`v2_clean - 0.25*lgb_rank`) + Size 50/50 inside Rule-Clean pool.
      - H3_DualSweep_PureSize: ML MineSweep40 + Rule Anti-Lottery Sweep -> 100% Smallest `circ_mv`.
      - H4_DualSweep_MLSizeAttn: ML MineSweep35 + Rule Anti-Lottery Sweep -> `45% Size + 35% MonoML + 20% LowTurnAccum`.
      - H5_HighOctane_DeepRule: `Deep_Open_Blend (Full106) + Cat_SzNeut + IntradayAccum + LowTurn + Size` inside Clean pool.
  B3. Top-K Concentration (`K = 4, 5, 6, 8, 10, 12, 15, 20`) x Conviction Sizing (`0.0, 0.5, 0.8`)
      x Low-Friction Hysteresis Cascade / Periodic Buffer / Spike-Harvest.
  B4. Stress Matrix (`25w/50w`, `免5/最低5元`, `30bps/60bps` RT) & `3x3` Parameter Plateau.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from typing import Any
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd

from micro_limit_engine import (
    IS_END,
    IS_START,
    OOS_END,
    OOS_START,
    AccountSimConfig,
    FastMarketStore,
    PortfolioSpec,
    build_eligibility_and_pools,
    build_pure_panel_factors,
    cs_rank_pct_np,
    cs_zscore_np,
    load_fast_market_store,
    precompute_daily_orders,
    run_account_lot_sim,
)
from run_axis_a_rules import build_pit_hygiene_rank, is_composite_score, pack_row, print_table


def pivot_pred_col(df: pd.DataFrame, col: str, cal: pd.DatetimeIndex, codes: list[str]) -> np.ndarray:
    if isinstance(df.index, pd.MultiIndex):
        tmp = df[[col]].reset_index()
        dcol, ccol = tmp.columns[0], tmp.columns[1]
    else:
        dcol = "date" if "date" in df.columns else "datetime"
        ccol = "code" if "code" in df.columns else "instrument"
        tmp = df[[dcol, ccol, col]].copy()
    tmp[dcol] = pd.to_datetime(tmp[dcol])
    piv = tmp.pivot_table(index=dcol, columns=ccol, values=col, aggfunc="last")
    return np.ascontiguousarray(piv.reindex(index=cal, columns=codes).to_numpy(dtype=np.float32))


def load_v2_ml_signals(store: FastMarketStore, v2_dir: Path, univ_mask: np.ndarray) -> dict[str, np.ndarray]:
    cal, codes = store.cal, store.codes
    gdf = pd.read_parquet(v2_dir / "pred_gbdt_oof.parquet")
    sigs: dict[str, np.ndarray] = {}
    for c in ("lgb_open_1d", "lgb_open_3d", "lgb_open_5d", "lgb_szneut_3d", "lgb_rank_3d", "cat_open_3d", "cat_szneut_3d"):
        if c in gdf.columns:
            sigs[c] = pivot_pred_col(gdf, c, cal, codes)

    dp_path = v2_dir / "pred_deep_oof.parquet"
    if dp_path.is_file():
        ddf = pd.read_parquet(dp_path)
        for c in ("master_open", "master_szneut", "gru_open", "gru_szneut", "deep_open_blend", "deep_szneut_blend"):
            if c in ddf.columns:
                sigs[c] = pivot_pred_col(ddf, c, cal, codes)

    def _zb(items: list[tuple[str, float]]) -> np.ndarray:
        acc = np.zeros_like(store.adj_close, dtype=np.float32)
        valid_any = np.zeros_like(univ_mask, dtype=bool)
        w_tot = 0.0
        for col, w in items:
            if col not in sigs:
                continue
            arr = sigs[col]
            z = np.nan_to_num(cs_zscore_np(arr, univ_mask), nan=0.0)
            acc += np.float32(w) * z
            valid_any |= np.isfinite(arr)
            w_tot += w
        return np.where(valid_any & univ_mask, acc / max(w_tot, 1e-6), np.nan).astype(np.float32)

    sigs["gbdt_clean_open"] = _zb([("lgb_open_3d", 0.5), ("cat_open_3d", 0.5)])
    sigs["gbdt_clean_5d_cat"] = _zb([("lgb_open_5d", 0.35), ("lgb_szneut_3d", 0.25), ("cat_szneut_3d", 0.40)])
    if "deep_open_blend" in sigs:
        sigs["v2_fusion_open"] = _zb([("gbdt_clean_open", 0.5), ("deep_open_blend", 0.5)])
        # Top-decile monotonic specialist blend (Full106 MASTER/GRU + CatBoost SzNeut, zero inverted rank!)
        sigs["mono_deep_cat"] = _zb([("master_open", 0.35), ("gru_open", 0.25), ("cat_szneut_3d", 0.40)])
        # Anti-lottery de-skewed fusion: penalize right-tail lottery chasers captured by lgb_rank_3d
        if "lgb_rank_3d" in sigs:
            sigs["delottery_fusion"] = _zb([
                ("master_open", 0.30),
                ("gru_open", 0.20),
                ("cat_szneut_3d", 0.30),
                ("lgb_open_5d", 0.20),
                ("lgb_rank_3d", -0.25),
            ])
        else:
            sigs["delottery_fusion"] = sigs["mono_deep_cat"]
    else:
        sigs["v2_fusion_open"] = sigs["gbdt_clean_open"]
        sigs["mono_deep_cat"] = sigs["gbdt_clean_5d_cat"]
        sigs["delottery_fusion"] = sigs["gbdt_clean_5d_cat"]

    return sigs


def compute_tail_spread_diag(
    score_np: np.ndarray,
    fwd_3d_np: np.ndarray,
    pool_mask: np.ndarray,
    cal: pd.DatetimeIndex,
    start: str,
    end: str,
) -> dict[str, float]:
    """Fast cross-sectional Top2%, Top5%, D10, D1 mean 3d open return & Rank IC inside `pool_mask`."""
    dmask = (cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end))
    idxs = np.flatnonzero(dmask)
    d1_list, d8_list, d10_list, top5_list, top2_list, ic_list = [], [], [], [], [], []
    for t in idxs:
        v = pool_mask[t] & np.isfinite(score_np[t]) & np.isfinite(fwd_3d_np[t])
        nv = int(np.sum(v))
        if nv < 40:
            continue
        s = score_np[t, v].astype(np.float64)
        y = fwd_3d_np[t, v].astype(np.float64)
        sr = pd.Series(s).rank().to_numpy()
        yr = pd.Series(y).rank().to_numpy()
        sc = sr - sr.mean()
        yc = yr - yr.mean()
        den = math.sqrt(float(np.dot(sc, sc) * np.dot(yc, yc)))
        if den > 1e-12:
            ic_list.append(float(np.dot(sc, yc) / den))
        ord_i = np.argsort(s, kind="mergesort")
        ys = y[ord_i]
        bins = np.clip(np.floor(np.arange(nv) * 10.0 / nv).astype(np.int32), 0, 9)
        d1_list.append(float(ys[bins == 0].mean()))
        d8_list.append(float(ys[bins == 7].mean()))
        d10_list.append(float(ys[bins == 9].mean()))
        top5_list.append(float(ys[-max(1, int(round(nv * 0.05))) :].mean()))
        top2_list.append(float(ys[-max(1, int(round(nv * 0.02))) :].mean()))
    if not ic_list:
        return {}
    return {
        "ic": round(float(np.mean(ic_list)), 4),
        "d1_pct": round(float(np.mean(d1_list)) * 100.0, 3),
        "d8_pct": round(float(np.mean(d8_list)) * 100.0, 3),
        "d10_pct": round(float(np.mean(d10_list)) * 100.0, 3),
        "top5_pct": round(float(np.mean(top5_list)) * 100.0, 3),
        "top2_pct": round(float(np.mean(top2_list)) * 100.0, 3),
        "d10_minus_d8_pct": round(float(np.mean(d10_list) - np.mean(d8_list)) * 100.0, 3),
    }


def main() -> None:
    t0 = time.time()
    data_dir_env = os.environ.get("MICRO_DATA_DIR")
    data_dir = Path(data_dir_env).expanduser() if data_dir_env else None
    v2_dir = data_dir if (data_dir and (data_dir / "pred_gbdt_oof.parquet").is_file()) else Path("/Users/lee/.qlib/small_cap_v2_cache")
    out_dir = Path(os.environ.get("MICRO_OUT_DIR", "/Users/lee/.qlib/cn_limit_lab_cache/micro_limit")).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    store = load_fast_market_store(data_dir)
    facs = build_pure_panel_factors(store)

    # Capacity-safe pools: 10M floor (safe up to 50w K>=6 -> <=83k RMB slot = 0.8% ADV) & 20M floor (baseline)
    pools_10m = build_eligibility_and_pools(store, min_listed_days=1095, min_price=2.5, min_amt_med20=1.0e7, boards="all")
    pools_20m = build_eligibility_and_pools(store, min_listed_days=1095, min_price=2.0, min_amt_med20=2.0e7, boards="all")

    sigs = load_v2_ml_signals(store, v2_dir, pools_10m["tradable"])
    print(f"[Axis-B] Loaded store, rule factors & {len(sigs)} ML OOF signals in {time.time() - t0:.2f}s")

    # -----------------------------------------------------------------------
    # Stage B1: Top-Tail Monotonicity & De-Lottery Diagnostics (IS vs OOS)
    # -----------------------------------------------------------------------
    ao_df = pd.DataFrame(store.adj_open.astype(np.float64))
    fwd_3d = ((ao_df.shift(-4) / ao_df.shift(-1).where(ao_df.shift(-1) > 0)) - 1.0).to_numpy(dtype=np.float32)

    diag_signals = [
        "lgb_open_3d",
        "lgb_rank_3d",
        "cat_szneut_3d",
        "gbdt_clean_open",
        "deep_open_blend",
        "v2_fusion_open",
        "mono_deep_cat",
        "delottery_fusion",
    ]
    diag_table: dict[str, Any] = {"IS_Bot400": {}, "OOS_Bot400": {}, "IS_Bot800": {}, "OOS_Bot800": {}}
    print("\n=== Stage B1: Top-Tail (D1, D8, D10, Top5%, Top2%) 3d Open Return Diagnostics (Bot400, 10M) ===")
    for win_lbl, s_dt, e_dt in [("IS", IS_START, IS_END), ("OOS", OOS_START, OOS_END)]:
        print(f"--- {win_lbl} ({s_dt}..{e_dt}) ---")
        for sn in diag_signals:
            if sn not in sigs:
                continue
            d4 = compute_tail_spread_diag(sigs[sn], fwd_3d, pools_10m["bot400"], store.cal, s_dt, e_dt)
            d8 = compute_tail_spread_diag(sigs[sn], fwd_3d, pools_10m["bot800"], store.cal, s_dt, e_dt)
            diag_table[f"{win_lbl}_Bot400"][sn] = d4
            diag_table[f"{win_lbl}_Bot800"][sn] = d8
            print(
                f"  {sn:<20s} | IC={d4.get('ic',0):+.4f} | D1={d4.get('d1_pct',0):+6.2f}% D8={d4.get('d8_pct',0):+5.2f}% "
                f"D10={d4.get('d10_pct',0):+5.2f}% Top5%={d4.get('top5_pct',0):+5.2f}% Top2%={d4.get('top2_pct',0):+5.2f}% "
                f"(D10-D8={d4.get('d10_minus_d8_pct',0):+5.2f}%)"
            )

    # -----------------------------------------------------------------------
    # Stage B2: ML + Rule Hybrid Signal Families (IS-Selected)
    # -----------------------------------------------------------------------
    base_cfg_25w = AccountSimConfig(capital=250_000.0, min_comm=5.0, sc_slip_rt_bps=30.0)
    pspec_probe = PortfolioSpec(mode="cascade", top_k=10, n_drop=1, hold_thresh=5, rank_keep_buffer=20)

    def build_hybrid_candidates(p_dict: dict[str, np.ndarray], pool_key: str, tag: str) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        pm = p_dict[pool_key]
        hm = p_dict["hold_safe"]
        has_ml = np.isfinite(sigs["v2_fusion_open"])
        pm_ml = pm & has_ml

        def _rk(arr: np.ndarray) -> np.ndarray:
            return np.nan_to_num(cs_rank_pct_np(arr, pm_ml), nan=0.5).astype(np.float32)

        rk_sz = _rk(facs["neg_mv"])
        rk_lt20 = _rk(-facs["turn20"])
        rk_lv20 = _rk(-facs["vol20"])
        rk_imo20 = _rk(facs["intra_minus_over_20d"])
        rk_vwap20 = _rk(facs["close_vs_vwap_20d"])
        rk_rev5 = _rk(-facs["roc5"])
        rk_pit = np.nan_to_num(build_pit_hygiene_rank(facs, pm_ml), nan=0.5).astype(np.float32)

        rk_v2 = _rk(sigs["v2_fusion_open"])
        rk_gbdt = _rk(sigs["gbdt_clean_open"])
        rk_mono = _rk(sigs["mono_deep_cat"])
        rk_delot = _rk(sigs["delottery_fusion"])

        # Rule anti-lottery & PIT hygiene gate
        rule_clean = (
            pm_ml
            & (rk_lt20 >= 0.20)
            & (rk_lv20 >= 0.15)
            & (rk_imo20 >= 0.15)
            & (rk_pit >= 0.15)
            & (~np.isfinite(facs["roc5"]) | (facs["roc5"] <= 0.16))
        )

        cands: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        # H1: V2 Baseline MineSweep25 + Size
        el_h1 = pm_ml & (rk_gbdt > 0.25)
        cands[f"{tag}_H1_GBDTMineSweep25_Size"] = (np.where(el_h1, facs["neg_mv"], np.nan), el_h1, hm)

        # H2: Pure De-Lottery ML (`delottery_fusion`) inside Rule-Clean Pool
        cands[f"{tag}_H2_DeLotteryML_RuleClean"] = (np.where(rule_clean, sigs["delottery_fusion"], np.nan), rule_clean, hm)

        # H3: De-Lottery ML 50% + Micro-Size 50% inside Rule-Clean Pool
        sc_h3 = 0.50 * rk_delot + 0.50 * rk_sz
        cands[f"{tag}_H3_DeLotML50_Size50_Clean"] = (np.where(rule_clean, sc_h3, np.nan), rule_clean, hm)

        # H4: Dual Mine-Sweeper (ML top 60% + Rule Anti-Lottery) -> 100% Smallest CircMV
        el_h4 = rule_clean & (rk_delot >= 0.40)
        cands[f"{tag}_H4_DualSweep40_PureSize"] = (np.where(el_h4, facs["neg_mv"], np.nan), el_h4, hm)

        # H5: Dual Mine-Sweeper (ML top 65% + Rule Anti-Lottery) -> Size 45% + MonoML 35% + LowTurnAccum 20%
        el_h5 = rule_clean & (rk_delot >= 0.35)
        sc_h5 = 0.45 * rk_sz + 0.35 * rk_mono + 0.10 * rk_lt20 + 0.10 * rk_imo20
        cands[f"{tag}_H5_DualSweep35_SizeMonoAttn"] = (np.where(el_h5, sc_h5, np.nan), el_h5, hm)

        # H6: High-Conviction Sharpened ML (DeLotML 60% + Size 25% + IntradayAccum/VWAP 15%) inside DualSweep35
        sc_h6 = 0.60 * rk_delot + 0.25 * rk_sz + 0.08 * rk_imo20 + 0.07 * rk_vwap20
        cands[f"{tag}_H6_DualSweep35_SharpML60_Size25"] = (np.where(el_h5, sc_h6, np.nan), el_h5, hm)

        # H7: Kong Low-Attention + Monotonic CatSzNeut/Deep + Pullback5d
        el_h7 = rule_clean & (rk_lt20 >= 0.35) & (rk_delot >= 0.35)
        sc_h7 = 0.40 * rk_sz + 0.30 * rk_delot + 0.15 * rk_lt20 + 0.15 * rk_rev5
        cands[f"{tag}_H7_KongLowAttn_DeLotML_Rev5"] = (np.where(el_h7, sc_h7, np.nan), el_h7, hm)

        return cands

    all_hybrids: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    all_hybrids.update(build_hybrid_candidates(pools_10m, "bot400", "B400_10M"))
    all_hybrids.update(build_hybrid_candidates(pools_10m, "bot800", "B800_10M"))
    all_hybrids.update(build_hybrid_candidates(pools_20m, "bot400", "B400_20M"))
    all_hybrids.update(build_hybrid_candidates(pools_20m, "bot800", "B800_20M"))

    # Add exact Track A V2 baseline reference (Bot800 20M GBDT MineSweep25 K20/D2/H5)
    ref_sc, ref_el, ref_hm = all_hybrids["B800_20M_H1_GBDTMineSweep25_Size"]
    bt_ref = run_account_lot_sim(
        store, ref_sc, ref_el, ref_hm,
        PortfolioSpec(mode="cascade", top_k=20, n_drop=2, hold_thresh=5, rank_keep_buffer=0),
        base_cfg_25w,
    )
    stage2_rows: list[dict[str, Any]] = [pack_row("REF_V2_Bot800_20M_MS25_K20D2H5", bt_ref, {"baseline": True})]

    pre_orders: dict[str, list[np.ndarray]] = {}
    for h_name, (sc_h, el_h, hm_h) in all_hybrids.items():
        ord_h = precompute_daily_orders(sc_h, el_h)
        pre_orders[h_name] = ord_h
        bt_h = run_account_lot_sim(store, sc_h, el_h, hm_h, pspec_probe, base_cfg_25w, sc_pre_ord=ord_h)
        stage2_rows.append(pack_row(h_name, bt_h, {"hybrid": h_name}))

    print_table("Stage B2: ML+Rule Hybrid Families (All Probed at K10_D1_H5_Buf20, 25w min5 30bps)", stage2_rows)

    # Pick top-3 IS hybrid signals (excluding baseline label) to test concentration & conviction sizing
    cand_only = [r for r in stage2_rows if r["name"] in all_hybrids]
    top3_hybrids = [r["name"] for r in sorted(cand_only, key=lambda x: -x["is_score"])[:3]]
    print(f"[IS Top-3 Hybrid Signals]: {top3_hybrids}")

    # -----------------------------------------------------------------------
    # Stage B3: Top-K Concentration (K=4..20), Conviction Sizing & Friction Control
    # -----------------------------------------------------------------------
    spike_climax = (
        np.isfinite(facs["roc5"])
        & (facs["roc5"] > 0.20)
        & np.isfinite(facs["turn_ratio_1_20"])
        & (facs["turn_ratio_1_20"] > 2.8)
    )

    stage3_rows: list[dict[str, Any]] = []
    stage3_specs: dict[str, tuple[str, PortfolioSpec, bool]] = {}

    for h_nm in top3_hybrids:
        sc_h, el_h, hm_h = all_hybrids[h_nm]
        ord_h = pre_orders[h_nm]
        hm_spike = hm_h & (~spike_climax)

        # (a) Concentration x HoldThresh x Hysteresis Buffer (K >= 5 for single-stock capacity & tail safety, plus K=4 diagnostic)
        for k_val in (4, 6, 8, 10, 12, 15, 20):
            for h_val in (3, 5):
                for buf_mult in (0, 2, 3):
                    if k_val == 4 and buf_mult == 3:
                        continue
                    n_d = 1 if k_val <= 8 else 2
                    ps = PortfolioSpec(
                        mode="cascade", top_k=k_val, n_drop=n_d, hold_thresh=h_val, rank_keep_buffer=k_val * buf_mult
                    )
                    nm = f"{h_nm}__K{k_val}_D{n_d}_H{h_val}_Buf{k_val * buf_mult}"
                    bt = run_account_lot_sim(store, sc_h, el_h, hm_h, ps, base_cfg_25w, sc_pre_ord=ord_h)
                    stage3_rows.append(pack_row(nm, bt, {"hybrid": h_nm, "pspec": ps.__dict__, "spike_harvest": False}))
                    stage3_specs[nm] = (h_nm, ps, False)

        # (b) Conviction sizing, Rebalancing Harvest (±20% weekly lot trim/top-up), & Spike-Harvest on K = 6, 8, 10, 15
        for k_val in (6, 8, 10, 15):
            n_d = 1 if k_val <= 8 else 2
            ps_rh = PortfolioSpec(
                mode="cascade", top_k=k_val, n_drop=n_d, hold_thresh=5, rank_keep_buffer=k_val * 3, rebal_harvest_band=0.20, rebal_harvest_freq=5
            )
            nm_rh = f"{h_nm}__RebalHarv20_K{k_val}_H5_Buf{k_val * 3}"
            bt_rh = run_account_lot_sim(store, sc_h, el_h, hm_h, ps_rh, base_cfg_25w, sc_pre_ord=ord_h)
            stage3_rows.append(pack_row(nm_rh, bt_rh, {"hybrid": h_nm, "pspec": ps_rh.__dict__, "spike_harvest": False}))
            stage3_specs[nm_rh] = (h_nm, ps_rh, False)

            if k_val <= 10:
                ps_c = PortfolioSpec(
                    mode="cascade", top_k=k_val, n_drop=n_d, hold_thresh=5, rank_keep_buffer=k_val * 2, conviction_power=0.6
                )
                nm_c = f"{h_nm}__K{k_val}_H5_Buf{k_val * 2}_Conv0.6"
                bt_c = run_account_lot_sim(store, sc_h, el_h, hm_h, ps_c, base_cfg_25w, sc_pre_ord=ord_h)
                stage3_rows.append(pack_row(nm_c, bt_c, {"hybrid": h_nm, "pspec": ps_c.__dict__, "spike_harvest": False}))
                stage3_specs[nm_c] = (h_nm, ps_c, False)

                ps_sh = PortfolioSpec(mode="cascade", top_k=k_val, n_drop=n_d, hold_thresh=5, rank_keep_buffer=k_val * 2)
                nm_sh = f"{h_nm}__SpikeHarv_K{k_val}_H5_Buf{k_val * 2}"
                bt_sh = run_account_lot_sim(store, sc_h, el_h, hm_spike, ps_sh, base_cfg_25w, sc_pre_ord=ord_h)
                stage3_rows.append(pack_row(nm_sh, bt_sh, {"hybrid": h_nm, "pspec": ps_sh.__dict__, "spike_harvest": True}))
                stage3_specs[nm_sh] = (h_nm, ps_sh, True)

        # (c) Weekly / Biweekly Buffer WITH vs WITHOUT Equal-Weight Rebalancing Harvest (R = 5, 10)
        for k_val in (8, 10, 15, 20):
            for r_freq in (5, 10):
                for rh_band in (0.0, 0.20):
                    ps_b = PortfolioSpec(
                        mode="buffer", top_k=k_val, hold_buffer=k_val * 3, rebal_freq=r_freq,
                        rebal_harvest_band=rh_band, rebal_harvest_freq=r_freq,
                    )
                    nm_b = f"{h_nm}__PerBuf_K{k_val}_B{k_val * 3}_R{r_freq}_Harv{int(rh_band*100)}"
                    bt_b = run_account_lot_sim(store, sc_h, el_h, hm_h, ps_b, base_cfg_25w, sc_pre_ord=ord_h)
                    stage3_rows.append(pack_row(nm_b, bt_b, {"hybrid": h_nm, "pspec": ps_b.__dict__, "spike_harvest": False}))
                    stage3_specs[nm_b] = (h_nm, ps_b, False)

    print_table("Stage B3: Concentration, Conviction & Execution (Top 25 by IS Score)", sorted(stage3_rows, key=lambda x: -x["is_score"])[:25])

    # Select IS Champion subject to practical single-stock risk cap (K >= 6 -> max single-stock initial weight <= 16.7%)
    diversified_b = [r for r in stage3_rows if stage3_specs[r["name"]][1].top_k >= 6]
    champ_b_row = max(diversified_b, key=lambda r: r["is_score"])
    champ_b_name = champ_b_row["name"]
    champ_h_nm, champ_b_ps, champ_b_sh = stage3_specs[champ_b_name]
    print(
        f"\n[AXIS B ML+RULE HYBRID IS CHAMPION]: {champ_b_name}\n"
        f"  IS CAGR={champ_b_row['is_cagr']:+.2f}% (Sh {champ_b_row['is_sh']:.2f}, MDD {champ_b_row['is_mdd']:.2f}%) | "
        f"OOS CAGR={champ_b_row['oos_cagr']:+.2f}% (Sh {champ_b_row['oos_sh']:.2f}, MDD {champ_b_row['oos_mdd']:.2f}%) | "
        f"7y CAGR={champ_b_row['full_cagr']:+.2f}%"
    )

    # -----------------------------------------------------------------------
    # Stage B4: Stress Matrix (25w/50w, 免5/最低5元, 1x 30bps / 2x 60bps) & 3x3 Plateau
    # -----------------------------------------------------------------------
    c_sc, c_el, c_hm = all_hybrids[champ_h_nm]
    c_ord = pre_orders[champ_h_nm]
    c_hold = (c_hm & (~spike_climax)) if champ_b_sh else c_hm

    stress_rows: list[dict[str, Any]] = []
    for cap in (250_000.0, 500_000.0):
        for mc in (0.0, 5.0):
            for slip in (30.0, 60.0):
                lbl = f"{int(cap//10000)}w_{'mian5' if mc==0 else 'min5'}_slip{int(slip)}bps"
                cfg_s = AccountSimConfig(capital=cap, min_comm=mc, sc_slip_rt_bps=slip)
                bt_s = run_account_lot_sim(store, c_sc, c_el, c_hold, champ_b_ps, cfg_s, sc_pre_ord=c_ord)
                stress_rows.append(pack_row(lbl, bt_s, {"capital": cap, "min_comm": mc, "slip_rt_bps": slip}))

    print_table(f"Stage B4: Stress Matrix for Hybrid IS Champion", stress_rows, sort_by_is=False)

    k0 = champ_b_ps.top_k
    k_grid = sorted(list({max(4, k0 - 2), k0, k0 + 2}))
    plateau_rows: list[dict[str, Any]] = []
    if champ_b_ps.mode == "cascade":
        b_mult0 = max(0, round(champ_b_ps.rank_keep_buffer / max(k0, 1)))
        h0 = champ_b_ps.hold_thresh
        h_grid = sorted(list({max(2, h0 - 2), h0, h0 + 2}))
        for kv in k_grid:
            for hv in h_grid:
                nd_v = 1 if kv <= 8 else 2
                ps_p = PortfolioSpec(
                    mode="cascade",
                    top_k=kv,
                    n_drop=nd_v,
                    hold_thresh=hv,
                    rank_keep_buffer=kv * b_mult0,
                    conviction_power=champ_b_ps.conviction_power,
                )
                nm_p = f"Plateau_K{kv}_H{hv}_Buf{kv * b_mult0}"
                bt_p = run_account_lot_sim(store, c_sc, c_el, c_hold, ps_p, base_cfg_25w, sc_pre_ord=c_ord)
                plateau_rows.append(pack_row(nm_p, bt_p, {"top_k": kv, "hold_thresh": hv}))
    else:
        r0 = champ_b_ps.rebal_freq
        r_grid = sorted(list({max(3, r0 - 2), r0, r0 + 3}))
        for kv in k_grid:
            for rv in r_grid:
                ps_p = PortfolioSpec(mode="buffer", top_k=kv, hold_buffer=kv * 3, rebal_freq=rv)
                nm_p = f"Plateau_K{kv}_R{rv}_B{kv * 3}"
                bt_p = run_account_lot_sim(store, c_sc, c_el, c_hold, ps_p, base_cfg_25w, sc_pre_ord=c_ord)
                plateau_rows.append(pack_row(nm_p, bt_p, {"top_k": kv, "rebal_freq": rv}))

    print_table("Stage B4b: 3x3 Parameter Plateau (25w min5 30bps)", plateau_rows, sort_by_is=False)

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "tail_diagnostics": diag_table,
        "is_champion": {
            "name": champ_b_name,
            "hybrid_family": champ_h_nm,
            "pspec": champ_b_ps.__dict__,
            "spike_harvest": champ_b_sh,
            "metrics_25w_min5_30bps": champ_b_row,
        },
        "stage2_hybrid_families": stage2_rows,
        "stage3_concentration_top30": sorted(stage3_rows, key=lambda x: -x["is_score"])[:30],
        "stage4_stress_matrix": stress_rows,
        "stage4_plateau_3x3": plateau_rows,
    }
    out_json = out_dir / "axis_b_results.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Axis-B] Saved full summary to {out_json} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
