#!/usr/bin/env python3
"""Colab A100 18-Fold Expanding Walk-Forward Trainer & IS/OOS Ablation for SuperCore Fundamental Demand (`fund_v1`).

Two-stage workflow (strictly obeys no heavy local Mac training):
  Stage A (`--prepare-pack`, lightweight local Mac ~25s):
    - Builds strictly zero-lookahead PIT SEC XBRL demand + supply-chain resonance panel.
    - Packs compact float32 `fund_train_panel.parquet` + `market_state_all.parquet` for Colab GPU.
  Stage B (`--train`, runs on Colab A100 GPU):
    - 18-fold expanding walk-forward (`2018-01-01`..latest, 6-month folds, strict embargo: 42d H40 / 22d H20).
    - Strict ablation comparison across IS (`2018-01-01`..`2022-12-31`) and pure OOS (`2023-01-01`..`2026-12-22`):
        1. `base_supercore`  : Original SuperCore 100 baseline (zero drift reference)
        2. `g1_cond_liq`     : Trend-conditioned liquidity (`cond_log_dv_20d`) + anti-blowoff (`blowoff_ext_pen`)
        3. `g2_fund_pre_veto`: + 12 PIT SEC front-end demand & supply-chain resonance features (35f H40/H20 trees + 5-seed MASTER-Gate)
        4. `g3_fund_v1_full` : + Causal `is_blowoff_reversal` & `is_quality_vetoed` hard gate (-9.0)
    - Exports 100%-finite verified last-fold production weights (`fund_v1/`) and full OOS walk-forward
      frozen contract `supercore_fundamental_signals.parquet`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TRAIN_START_DATE = "2015-06-01"
OOS_START_DATE = "2018-01-01"
IS_END_DATE = "2022-12-31"
PURE_OOS_START = "2023-01-01"

EMBARGO_H40 = 42
EMBARGO_H20 = 22
TREE_SEEDS = [42]
MG_SEEDS = [42, 102, 202, 302, 402]

# Ensemble blend weights (locked prior to OOS evaluation; consistent with SuperCore 100 philosophy)
ENSEMBLE_WEIGHTS = {
    "z_rule_35": 0.30,
    "z_tree_cond": 0.35,
    "z_mg_fund": 0.20,
    "z_demand_fund": 0.15,
}

# ---------------------------------------------------------------------------
# Feature Specifications
# ---------------------------------------------------------------------------

# Reference baseline (exact 22f match to s4_g0_optiv_h40 / s4_g3_optiv_h20)
BASE_OPTIV_TREE_SPEC: list[tuple[str, int]] = [
    ("idio_mom_120d", 1),
    ("fip_cont_60d", 1),
    ("fip_cont_120d", 1),
    ("mom_252_21", 1),
    ("sharpe_mom_120d", 1),
    ("high_252_ratio", 1),
    ("log_dv_20d", 1),
    ("m5_late_early_diff_20d_fill", 1),
    ("anal_fb_60d", 1),
    ("fb_sent_20d", 1),
    ("fb_sent_accel", 1),
    ("earn_pead_score", 1),
    ("earn_fb_decay", 1),
    ("m5_amihud_20d_fill", -1),
    ("ivol_60d", -1),
    ("max_ret_20d", -1),
    ("opt_beta_dvix_60", 0),
    ("opt_beta_vrp_60", 0),
    ("opt_beta_term_60", 0),
    ("opt_beta_skew_60", 1),
    ("opt_beta_dvix_x_vrp", 0),
    ("opt_beta_dvix_x_term", 0),
]

# Group 1: Conditioned-liquidity & anti-blowoff trees (replaces unconditional log_dv_20d +1 & mom_252_21 +1)
COND_LIQ_TREE_SPEC: list[tuple[str, int]] = [
    ("idio_mom_120d", 1),
    ("fip_cont_60d", 1),
    ("fip_cont_120d", 1),
    ("mom_252_21", 0),        # Unconstrained so trees learn reversal at extreme extension
    ("sharpe_mom_120d", 1),
    ("high_252_ratio", 1),
    ("cond_log_dv_20d", 1),   # Trend-conditioned liquidity (negative during blowoff distribution!)
    ("blowoff_ext_pen", -1),  # Continuous causal blowoff breakdown penalty
    ("m5_late_early_diff_20d_fill", 1),
    ("anal_fb_60d", 1),
    ("fb_sent_20d", 1),
    ("fb_sent_accel", 1),
    ("earn_pead_score", 1),
    ("earn_fb_decay", 1),
    ("m5_amihud_20d_fill", -1),
    ("ivol_60d", -1),
    ("max_ret_20d", -1),
    ("opt_beta_dvix_60", 0),
    ("opt_beta_vrp_60", 0),
    ("opt_beta_term_60", 0),
    ("opt_beta_skew_60", 1),
    ("opt_beta_dvix_x_vrp", 0),
    ("opt_beta_dvix_x_term", 0),
]

# 8 pure PIT SEC XBRL demand features (ZERO static supply-chain mapping — ablation control!)
PIT_SEC_ONLY_TREE_SPEC: list[tuple[str, int]] = [
    ("pit_inv_tightness", 1),
    ("pit_dio_yoy_delta", -1),
    ("pit_gm_ttm", 1),
    ("pit_gm_qoq_delta", 1),
    ("pit_rev_yoy", 0),
    ("pit_rev_accel", 1),
    ("pit_backlog_yoy", 1),
    ("pit_capex_yoy", 0),
]

# 12 PIT SEC Front-End Demand + Strictly Causal Supply-Chain Resonance features
PIT_DEMAND_TREE_SPEC: list[tuple[str, int]] = PIT_SEC_ONLY_TREE_SPEC + [
    ("sc_customer_capex_pull", 1),
    ("sc_upstream_confirm", 1),
    ("sc_peer_breadth", 1),
    ("z_demand_fund", 1),
]

PIT_SEC_ONLY_FULL_SPEC: list[tuple[str, int]] = COND_LIQ_TREE_SPEC + PIT_SEC_ONLY_TREE_SPEC
FUND_V1_TREE_SPEC: list[tuple[str, int]] = COND_LIQ_TREE_SPEC + PIT_DEMAND_TREE_SPEC

# Sign-aligned feature specification for 5-seed MASTER-FactorGate (w >= 0)
FUND_V1_MG_SPEC: list[tuple[str, int]] = [
    ("idio_mom_120d", 1),
    ("fip_cont_60d", 1),
    ("fip_cont_120d", 1),
    ("sharpe_mom_120d", 1),
    ("cond_log_dv_20d", 1),
    ("blowoff_ext_pen", -1),
    ("m5_late_early_diff_20d_fill", 1),
    ("anal_fb_60d", 1),
    ("fb_sent_20d", 1),
    ("fb_sent_accel", 1),
    ("earn_pead_score", 1),
    ("earn_fb_decay", 1),
    ("m5_amihud_20d_fill", -1),
    ("ivol_60d", -1),
    ("opt_beta_skew_60", 1),
    ("opt_beta_dvix_x_vrp", -1),
    ("opt_beta_dvix_60", -1),
    ("opt_beta_term_60", -1),
    ("opt_beta_vrp_60", 1),
    ("opt_beta_dvix_x_term", 1),
    ("ins_buy_owners_60d", 1),
    ("ins_csuite_buy_60d", 1),
    ("ins_csuite_dump_60d", -1),
    ("sue_std_8q", 1),
    ("sue_decay_40d", 1),
    ("sue_low_analyst_boost", 1),
    ("earn_beat_streak", 1),
    ("ats_log_20d", 1),
    ("ats_ratio_5_60", -1),
    ("ats_ret_corr_20d", -1),
    ("retail_frenzy_flag", 1),
    ("trade_count_surge_5_60", 1),
    ("pit_quality_veto", -1),
    ("pit_fragile_x_rate_shock", -1),
    # New PIT Demand & Supply-Chain Resonance signals
    ("pit_inv_tightness", 1),
    ("pit_dio_yoy_delta", -1),
    ("pit_gm_qoq_delta", 1),
    ("pit_rev_accel", 1),
    ("pit_backlog_yoy", 1),
    ("sc_customer_capex_pull", 1),
    ("sc_upstream_confirm", 1),
    ("sc_peer_breadth", 1),
    ("z_demand_fund", 1),
]

FUND_V1_MKT_COLS: list[str] = [
    "spy_above_sma200", "spy_sma50_200", "spy_mom_20d", "spy_mom_60d", "spy_vol_20d", "spy_vol_60d",
    "qqq_spy_rel_20d", "qqq_spy_rel_60d", "iwm_spy_rel_20d", "tlt_mom_20d", "gld_mom_20d",
    "spx_breadth_50", "spx_breadth_200", "spx_cs_disp_20d",
    "opt_vix", "opt_vix3m", "opt_vix_term_ratio", "opt_vix_short_slope",
    "opt_vvix", "opt_skew", "opt_vrp", "opt_vrp_z60", "opt_vix_z60",
    "ust_2y", "ust_10y", "yc_2s10s", "yc_3m10y", "yc_butterfly_2_5_10",
    "d_ust2y_20d", "d_ust2y_60d", "yc_vol_20d", "macro_claims_4w_chg", "macro_cpi_3m_chg",
]

FUNDAMENTAL_SIGNAL_COLS: list[str] = [
    "date",
    "symbol",
    "score_supercore_fund",
    "score_fund_raw_pre_veto",
    "z_demand_fund",
    "z_tree_cond",
    "is_blowoff_reversal",
    "demand_cycle_stage",
    "sc_ecosystem",
    "sc_ecosystem_label",
    "pit_inv_tightness",
    "pit_dio_days",
    "pit_dio_yoy_delta",
    "pit_gm_ttm",
    "pit_gm_qoq_delta",
    "pit_rev_yoy",
    "pit_rev_accel",
    "pit_backlog_yoy",
    "pit_capex_yoy",
    "sc_customer_capex_pull",
    "sc_upstream_confirm",
    "sc_peer_breadth",
]


# ---------------------------------------------------------------------------
# Stage A: Lightweight Local Pack Builder (runs locally on Mac, ~25s)
# ---------------------------------------------------------------------------


def prepare_colab_pack(
    pack_dir: Path,
    *,
    apex_cache_dir: Path = Path("~/.qlib/us_apex_cache").expanduser(),
    supercore_cache_dir: Path = Path("~/.qlib/us_supercore_cache").expanduser(),
) -> dict[str, Any]:
    """Assemble compact strictly-PIT training panel & market-state parquet for Colab GPU."""
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from us_supercore.fundamental_demand import (
        PIT_DEMAND_RAW_COLS,
        build_pit_demand_panel,
        compute_supply_chain_resonance,
    )
    from us_supercore.supply_chain_graph import export_supply_chain_map

    t0 = time.time()
    pack_dir = Path(pack_dir).expanduser()
    pack_dir.mkdir(parents=True, exist_ok=True)

    sc_map = export_supply_chain_map(cache_dir=supercore_cache_dir)

    base_cols = [
        "date", "symbol",
        "idio_mom_120d", "fip_cont_60d", "fip_cont_120d", "mom_252_21", "sharpe_mom_120d",
        "high_252_ratio", "log_dv_20d", "m5_late_early_diff_20d_fill", "anal_fb_60d",
        "fb_sent_20d", "fb_sent_accel", "earn_pead_score", "earn_fb_decay",
        "m5_amihud_20d_fill", "ivol_60d", "max_ret_20d",
        "fwd_open_1", "fwd_open_20", "fwd_open_40",
    ]
    ap = pd.read_parquet(apex_cache_dir / "us_apex_panel.parquet", columns=base_cols)
    ap["date"] = pd.to_datetime(ap["date"]).dt.normalize()
    ap["symbol"] = ap["symbol"].astype(str).str.strip().str.upper()
    ap = ap[ap["date"] >= TRAIN_START_DATE].sort_values(["date", "symbol"]).reset_index(drop=True)

    # Merge Opt-IV stock features (strictly D-1)
    oiv_p = supercore_cache_dir / "internal" / "opt_iv_stock_d1.parquet"
    oiv_cols = [
        "date", "symbol", "opt_beta_dvix_60", "opt_beta_vrp_60", "opt_beta_term_60",
        "opt_beta_skew_60", "opt_beta_dvix_x_vrp", "opt_beta_dvix_x_term",
    ]
    oiv = pd.read_parquet(oiv_p, columns=oiv_cols)
    oiv["date"] = pd.to_datetime(oiv["date"]).dt.normalize()
    oiv["symbol"] = oiv["symbol"].astype(str).str.strip().str.upper()
    ap = ap.merge(oiv.drop_duplicates(["date", "symbol"], keep="last"), on=["date", "symbol"], how="left")

    # Merge AlphaPilot stock orthogonal features (strictly PIT)
    orth_p = supercore_cache_dir / "internal" / "alphapilot_stock_orth_d1.parquet"
    orth_cols = [
        "date", "symbol", "ins_buy_owners_60d", "ins_csuite_buy_60d", "ins_csuite_dump_60d",
        "sue_std_8q", "sue_decay_40d", "sue_low_analyst_boost", "earn_beat_streak",
        "ats_log_20d", "ats_ratio_5_60", "ats_ret_corr_20d", "retail_frenzy_flag",
        "trade_count_surge_5_60", "pit_quality_veto", "pit_fragile_x_rate_shock",
    ]
    orth = pd.read_parquet(orth_p, columns=orth_cols)
    orth["date"] = pd.to_datetime(orth["date"]).dt.normalize()
    orth["symbol"] = orth["symbol"].astype(str).str.strip().str.upper()
    ap = ap.merge(orth.drop_duplicates(["date", "symbol"], keep="last"), on=["date", "symbol"], how="left")

    # Merge read-only original SuperCore overnight scores for exact apples-to-apples ablation reference
    ov_p = supercore_cache_dir / "supercore_overnight_signals.parquet"
    ov = pd.read_parquet(ov_p, columns=["date", "symbol", "score_supercore", "z_rule_35", "is_quality_vetoed"])
    ov["date"] = pd.to_datetime(ov["date"]).dt.normalize()
    ov["symbol"] = ov["symbol"].astype(str).str.strip().str.upper()
    ov = ov.rename(columns={"score_supercore": "base_score_supercore", "z_rule_35": "base_z_rule_35"})
    ap = ap.merge(ov.drop_duplicates(["date", "symbol"], keep="last"), on=["date", "symbol"], how="left")

    # Compute strictly per-date z_rule_35 for ALL dates (including 2015..2017 pre-OOS dates)
    rule_cols = ["m5_amihud_20d_fill", "idio_mom_120d", "fip_cont_60d", "anal_fb_60d", "fb_sent_20d"]
    grp = ap.groupby("date", sort=False)
    rks = {c: grp[c].rank(pct=True).fillna(0.5) for c in rule_cols}
    raw_r = (
        (1.0 - rks["m5_amihud_20d_fill"])
        + rks["idio_mom_120d"]
        + rks["fip_cont_60d"]
        + 0.5 * rks["anal_fb_60d"]
        + 0.5 * rks["fb_sent_20d"]
    )
    mu_r = raw_r.groupby(ap["date"], sort=False).transform("mean")
    sd_r = raw_r.groupby(ap["date"], sort=False).transform(lambda s: float(np.nanstd(s.to_numpy(dtype=np.float64))))
    calc_z_rule = ((raw_r - mu_r) / (sd_r.where(sd_r > 1e-9, np.nan) + 1e-9)).fillna(0.0).astype(np.float32)
    ap["z_rule_35"] = ap["base_z_rule_35"].where(ap["base_z_rule_35"].notna(), calc_z_rule).astype(np.float32)
    ap = ap.drop(columns=["base_z_rule_35"])

    # Fill is_quality_vetoed on pre-2018 rows from pit_quality_veto
    qv_flag = (pd.to_numeric(ap["pit_quality_veto"], errors="coerce").fillna(0.0) > 0.5)
    ap["is_quality_vetoed"] = ap["is_quality_vetoed"].where(ap["is_quality_vetoed"].notna(), qv_flag).astype(bool)

    # Build strictly PIT SEC XBRL demand features (filed + 1td)
    pit_df, audit_meta, pit_stats = build_pit_demand_panel(ap[["date", "symbol"]])
    has_f = audit_meta["last_filed_ord"] > 0
    violations = int((audit_meta.loc[has_f, "date_ord"] <= audit_meta.loc[has_f, "last_filed_ord"]).sum())
    if violations > 0:
        raise RuntimeError(f"PIT zero-lookahead violation detected: {violations} rows have date <= filed!")

    ap = ap.merge(pit_df, on=["date", "symbol"], how="left")
    ap = compute_supply_chain_resonance(ap, sc_map=sc_map)

    # Cast float64 feature columns to float32 to keep pack compact for fast Colab upload
    keep_f64 = {"base_score_supercore"}
    for c in ap.columns:
        if c not in keep_f64 and ap[c].dtype == np.float64:
            ap[c] = ap[c].astype(np.float32)

    panel_out = pack_dir / "fund_train_panel.parquet"
    ap.to_parquet(panel_out, index=False, compression="zstd")

    # Assemble combined market state strictly <= max(ap["date"])
    def _load_mkt(p: Path) -> pd.DataFrame:
        m = pd.read_parquet(p)
        if "date" in m.columns:
            m["date"] = pd.to_datetime(m["date"]).dt.normalize()
            m = m.set_index("date")
        else:
            m.index = pd.to_datetime(m.index).normalize()
        return m[~m.index.duplicated(keep="last")].sort_index()

    ms = _load_mkt(apex_cache_dir / "market_state.parquet")
    m_iv = _load_mkt(apex_cache_dir / "market_opt_iv_d1.parquet")
    m_tm = _load_mkt(supercore_cache_dir / "internal" / "market_treasury_macro_d1.parquet")
    iv_new = [c for c in m_iv.columns if c not in ms.columns]
    tm_new = [c for c in m_tm.columns if c not in ms.columns and c not in m_iv.columns]
    mkt_all = ms.join(m_iv[iv_new], how="left").join(m_tm[tm_new], how="left").sort_index()
    mkt_all = mkt_all[mkt_all.index <= ap["date"].max()].astype(np.float32)
    mkt_out = pack_dir / "market_state_all.parquet"
    mkt_all.to_parquet(mkt_out)

    meta = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "panel_shape": list(ap.shape),
        "date_min": ap["date"].min().strftime("%Y-%m-%d"),
        "date_max": ap["date"].max().strftime("%Y-%m-%d"),
        "n_symbols": int(ap["symbol"].nunique()),
        "pit_stats": pit_stats,
        "pit_zero_lookahead_violations": violations,
        "panel_mb": round(panel_out.stat().st_size / (1024 * 1024), 2),
        "mkt_mb": round(mkt_out.stat().st_size / (1024 * 1024), 2),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (pack_dir / "pack_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[prepare_pack] Done: {json.dumps(meta, ensure_ascii=False)}")
    return meta


# ---------------------------------------------------------------------------
# Stage B: Colab A100 18-Fold Rolling Trainer & Strict IS/OOS Ablation
# ---------------------------------------------------------------------------


def _cs_z_series(df: pd.DataFrame, col: str) -> pd.Series:
    vals = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
    grp = vals.groupby(df["date"], sort=False)
    mu = grp.transform("mean")
    sd = grp.transform(lambda s: float(np.nanstd(s.to_numpy(dtype=np.float64))))
    sd = sd.where((sd > 0.0) & np.isfinite(sd), np.nan)
    out = (vals - mu) / (sd + 1e-9)
    return out.where(np.isfinite(out), np.nan)


def _compute_mkt_z(mkt_raw: pd.DataFrame, dates: pd.DatetimeIndex, mkt_cols: list[str]) -> np.ndarray:
    m_df = mkt_raw.copy()
    if "date" in m_df.columns:
        m_df["date"] = pd.to_datetime(m_df["date"]).dt.normalize()
        m_df = m_df.set_index("date")
    else:
        m_df.index = pd.to_datetime(m_df.index).normalize()
    m_df = m_df.reindex(dates).ffill().fillna(0.0)
    for col in mkt_cols:
        if col not in m_df.columns:
            m_df[col] = 0.0
    m_df = m_df[mkt_cols]
    mkt_z = (
        (m_df - m_df.expanding(20).mean())
        / (m_df.expanding(20).std().replace(0, 1.0) + 1e-6)
    ).clip(-3.0, 3.0).fillna(0.0)
    return np.nan_to_num(mkt_z.to_numpy(dtype=np.float32), nan=0.0, posinf=3.0, neginf=-3.0)


def _eval_signal_metrics(
    df: pd.DataFrame,
    score_col: str,
    *,
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    """Evaluate strictly causal daily Spearman IC, RankICIR, and Top-5 / Top-10 long-only return/Sharpe/MaxDD."""
    sub = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
    sub = sub[np.isfinite(pd.to_numeric(sub[score_col], errors="coerce"))].copy()
    if sub.empty:
        return {"n_days": 0}

    # Spearman IC on fwd_open_20 and fwd_open_40 (exclude vetoed -9.0? Include all ranked stocks for fair cross-section!)
    def _ic_stats(ret_col: str) -> tuple[float, float]:
        v = sub[[ "date", score_col, ret_col ]].dropna()
        if v.empty:
            return float("nan"), float("nan")
        r_s = v.groupby("date")[score_col].rank(pct=True)
        r_y = v.groupby("date")[ret_col].rank(pct=True)
        tmp = pd.DataFrame({"date": v["date"].values, "rs": r_s.values, "ry": r_y.values})
        ics = tmp.groupby("date").apply(
            lambda g: float(np.corrcoef(g["rs"], g["ry"])[0, 1]) if len(g) >= 20 and g["rs"].std() > 0 and g["ry"].std() > 0 else np.nan,
            include_groups=False,
        ).dropna()
        if ics.empty:
            return float("nan"), float("nan")
        mean_ic = float(ics.mean())
        sd_ic = float(ics.std(ddof=1)) if len(ics) > 1 else 0.0
        icir = float(mean_ic / sd_ic * math.sqrt(252.0)) if sd_ic > 1e-9 else 0.0
        return round(mean_ic, 5), round(icir, 3)

    ic20, icir20 = _ic_stats("fwd_open_20")
    ic40, icir40 = _ic_stats("fwd_open_40")

    # Top-K daily rebalanced equal-weight long-only portfolio using fwd_open_1 (open-to-open next-day return)
    def _topk_perf(k: int, cost_bps: float = 5.0) -> dict[str, float]:
        v = sub[["date", "symbol", score_col, "fwd_open_1"]].dropna(subset=[score_col, "fwd_open_1"]).copy()
        # Exclude hard-vetoed stocks (score <= -5.0) from long book
        v = v[v[score_col] > -5.0]
        v = v.sort_values(["date", score_col, "symbol"], ascending=[True, False, True])
        v["rk"] = v.groupby("date").cumcount() + 1
        top = v[v["rk"] <= k]
        dates_u = sorted(top["date"].unique())
        if len(dates_u) < 20:
            return {"cagr": 0.0, "sharpe": 0.0, "max_dd": 0.0, "avg_daily_turnover": 0.0}

        rets: list[float] = []
        turns: list[float] = []
        prev_set: set[str] = set()
        for d, grp in top.groupby("date", sort=True):
            cur_set = set(grp["symbol"].tolist())
            gross = float(grp["fwd_open_1"].clip(-0.5, 0.5).mean())
            if prev_set:
                turn = len(cur_set - prev_set) / max(len(cur_set), 1)
            else:
                turn = 1.0
            net = gross - turn * (cost_bps / 10000.0) * 2.0
            rets.append(net)
            turns.append(turn)
            prev_set = cur_set

        r = np.array(rets, dtype=np.float64)
        eq = np.cumprod(1.0 + r)
        n_yr = len(r) / 252.0
        cagr = float(eq[-1] ** (1.0 / max(n_yr, 1e-6)) - 1.0)
        sd = float(np.std(r, ddof=1))
        sharpe = float(np.mean(r) / sd * math.sqrt(252.0)) if sd > 1e-9 else 0.0
        peak = np.maximum.accumulate(eq)
        max_dd = float(np.min(eq / peak - 1.0))
        return {
            "cagr": round(cagr, 4),
            "sharpe": round(sharpe, 3),
            "max_dd": round(max_dd, 4),
            "avg_daily_turnover": round(float(np.mean(turns)), 4),
        }

    return {
        "n_days": int(sub["date"].nunique()),
        "ic_20d": ic20,
        "icir_20d": icir20,
        "ic_40d": ic40,
        "icir_40d": icir40,
        "top5": _topk_perf(5),
        "top10": _topk_perf(10),
    }


def run_colab_training(
    pack_dir: Path,
    out_dir: Path,
    models_out_dir: Path,
) -> dict[str, Any]:
    """Run full 18-fold expanding walk-forward training on Colab GPU + IS/OOS ablation + production export."""
    import lightgbm as lgb
    import torch
    import torch.nn as nn
    from catboost import CatBoostRegressor

    class MASTERFactorGateNet(nn.Module):
        def __init__(self, d_feat: int, d_mkt: int, d_model: int = 32, nhead: int = 4, dropout: float = 0.2):
            super().__init__()
            self.mkt_gate = nn.Sequential(
                nn.Linear(d_mkt, 32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, d_feat),
            )
            self.in_proj = nn.Linear(d_feat, d_model)
            self.inter_attn = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            self.res_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, 1),
            )

        def forward(self, x_b: torch.Tensor, mkt_b: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
            w = torch.softmax(self.mkt_gate(mkt_b), dim=-1)
            base_score = (x_b * w.unsqueeze(1)).sum(dim=-1)
            h = self.in_proj(x_b)
            h_cross = self.inter_attn(h, src_key_padding_mask=pad_mask)
            res = 0.25 * torch.tanh(self.res_head(h_cross).squeeze(-1))
            return base_score + res

    def batched_topk_ic_loss(score: torch.Tensor, y_ex: torch.Tensor, valid_mask: torch.Tensor, temp: float = 0.15) -> torch.Tensor:
        masked_s = score.masked_fill(~valid_mask, -1e9)
        p_long = torch.softmax(masked_s / temp, dim=-1)
        top_ret = (p_long * y_ex).sum(dim=-1).mean()
        cnt = valid_mask.sum(dim=-1, keepdim=True).clamp(min=1).float()
        s_mean = (score * valid_mask).sum(dim=-1, keepdim=True) / cnt
        y_mean = (y_ex * valid_mask).sum(dim=-1, keepdim=True) / cnt
        s_dm = (score - s_mean) * valid_mask
        y_dm = (y_ex - y_mean) * valid_mask
        ic = (s_dm * y_dm).sum(dim=-1) / (torch.sqrt((s_dm ** 2).sum(dim=-1) * (y_dm ** 2).sum(dim=-1)) + 1e-8)
        return -5.0 * top_ret - 0.5 * ic.mean()

    t0 = time.time()
    out_dir = Path(out_dir).expanduser()
    models_out_dir = Path(models_out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    models_out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    n_cpus = max(4, min(12, os.cpu_count() or 8))
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[Fund-v1-Colab] Device={device} ({gpu_name}), bf16={use_bf16}, CPUs={n_cpus}", flush=True)

    df = pd.read_parquet(Path(pack_dir) / "fund_train_panel.parquet")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[df["date"] >= TRAIN_START_DATE].sort_values(["date", "symbol"]).reset_index(drop=True)
    mkt_raw = pd.read_parquet(Path(pack_dir) / "market_state_all.parquet")

    all_feat_cols = sorted({
        f for spec in (BASE_OPTIV_TREE_SPEC, COND_LIQ_TREE_SPEC, FUND_V1_TREE_SPEC, FUND_V1_MG_SPEC)
        for f, _ in spec
    })
    print(f"[Fund-v1-Colab] Panel={df.shape}, cross-sectional rank-normalizing {len(all_feat_cols)} features...", flush=True)

    # Strictly per-date cross-sectional rank normalization in [-1, 1] (zero cross-day leak!)
    rk_df = pd.DataFrame(index=df.index)
    grp_d = df.groupby("date", sort=False)
    for c in all_feat_cols:
        if c not in df.columns:
            rk_df[c] = np.float32(0.0)
        else:
            rk = grp_d[c].rank(pct=True)
            rk_df[c] = (rk * 2.0 - 1.0).fillna(0.0).astype(np.float32)

    # Excess forward labels for H=40 and H=20
    has_y40 = df["fwd_open_40"].notna()
    ex40 = df["fwd_open_40"] - df.groupby("date")["fwd_open_40"].transform("mean")
    y40_all = ex40.clip(-0.40, 0.40).to_numpy(dtype=np.float32)

    has_y20 = df["fwd_open_20"].notna()
    ex20 = df["fwd_open_20"] - df.groupby("date")["fwd_open_20"].transform("mean")
    y20_all = ex20.clip(-0.30, 0.30).to_numpy(dtype=np.float32)

    dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    syms = sorted(df["symbol"].unique())
    T, N = len(dates), len(syms)
    d_idx = {d: i for i, d in enumerate(dates)}
    s_idx = {s: j for j, s in enumerate(syms)}
    ti = df["date"].map(d_idx).to_numpy(dtype=np.int32)
    si = df["symbol"].map(s_idx).to_numpy(dtype=np.int32)

    max_date = dates[-1]
    end_bound = (max_date + pd.DateOffset(months=6)).strftime("%Y-%m-%d")
    split_points = pd.date_range(OOS_START_DATE, end_bound, freq="6MS")

    def _run_tree_wf(
        tag: str,
        tree_spec: list[tuple[str, int]],
        y_arr: np.ndarray,
        has_y: pd.Series,
        embargo_td: int,
        save_prefix: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        t_start_g = time.time()
        t_feats = [f for f, _ in tree_spec]
        t_signs = [s for _, s in tree_spec]
        X_all = rk_df[t_feats].to_numpy(dtype=np.float32)

        p_lgb = np.full(len(df), np.nan, dtype=np.float32)
        p_cat = np.full(len(df), np.nan, dtype=np.float32)
        gain_acc = np.zeros(len(t_feats), dtype=np.float64)
        n_folds = 0
        last_lgb = None
        last_cat = None
        last_fold_info: dict[str, Any] = {}

        for i in range(len(split_points) - 1):
            t_s, t_e = pd.Timestamp(split_points[i]), pd.Timestamp(split_points[i + 1])
            te_mask = ((df["date"] >= t_s) & (df["date"] < t_e)).to_numpy()
            test_t = [t for t in range(T) if t_s <= dates[t] < t_e]
            if not te_mask.any() or not test_t:
                continue
            train_end_t = test_t[0] - embargo_td - 1
            if train_end_t < 120:
                continue
            train_cutoff = dates[train_end_t]
            tr_mask = ((df["date"] <= train_cutoff) & has_y).to_numpy()
            if not tr_mask.any():
                continue

            n_folds += 1
            X_tr, y_tr = X_all[tr_mask], y_arr[tr_mask]
            X_te = X_all[te_mask]

            fold_lgb = np.zeros(X_te.shape[0], dtype=np.float64)
            fold_cat = np.zeros(X_te.shape[0], dtype=np.float64)
            for sd in TREE_SEEDS:
                m_lgb = lgb.LGBMRegressor(
                    n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=12,
                    min_child_samples=250, colsample_bytree=0.75, subsample=0.8, subsample_freq=1,
                    reg_alpha=10.0, reg_lambda=40.0, monotone_constraints=t_signs,
                    n_jobs=n_cpus, random_state=sd, verbose=-1,
                )
                m_lgb.fit(X_tr, y_tr)
                fold_lgb += m_lgb.predict(X_te) / len(TREE_SEEDS)
                gain_acc += m_lgb.booster_.feature_importance(importance_type="gain") / len(TREE_SEEDS)
                last_lgb = m_lgb

                m_cat = CatBoostRegressor(
                    iterations=250, learning_rate=0.03, depth=4, l2_leaf_reg=40.0,
                    monotone_constraints=t_signs, random_seed=sd, thread_count=n_cpus,
                    verbose=0, allow_writing_files=False,
                )
                m_cat.fit(X_tr, y_tr)
                fold_cat += np.asarray(m_cat.predict(X_te), dtype=np.float64) / len(TREE_SEEDS)
                last_cat = m_cat

            p_lgb[te_mask] = fold_lgb.astype(np.float32)
            p_cat[te_mask] = fold_cat.astype(np.float32)
            last_fold_info = {
                "fold_idx": n_folds,
                "fold_start": t_s.strftime("%Y-%m-%d"),
                "fold_end": dates[test_t[-1]].strftime("%Y-%m-%d"),
                "train_end_date": train_cutoff.strftime("%Y-%m-%d"),
                "n_train_rows": int(tr_mask.sum()),
            }

        if save_prefix and last_lgb is not None and last_cat is not None:
            lgb_p = models_out_dir / f"{save_prefix}_lgb.txt"
            cat_p = models_out_dir / f"{save_prefix}_cat.cbm"
            last_lgb.booster_.save_model(str(lgb_p))
            last_cat.save_model(str(cat_p))

        top_imp = sorted(
            [(f, round(float(g / max(n_folds, 1)), 2)) for f, g in zip(t_feats, gain_acc)],
            key=lambda x: x[1],
            reverse=True,
        )[:15]
        print(
            f"  [{tag}] {n_folds} folds done in {time.time() - t_start_g:.1f}s | top gain: {top_imp[:6]}",
            flush=True,
        )
        return p_lgb, p_cat, {
            "n_folds": n_folds,
            "embargo_td": embargo_td,
            "last_fold": last_fold_info,
            "top_gain_features": top_imp,
        }

    # 1. Ablation Group 1: Conditioned Liquidity ONLY (H40 + H20)
    print("\n=== [1/5] Training g1_cond_liq (23f H40 & H20) ===", flush=True)
    g1_h40_lgb, g1_h40_cat, g1_h40_info = _run_tree_wf("g1_cond_liq_h40", COND_LIQ_TREE_SPEC, y40_all, has_y40, EMBARGO_H40)
    g1_h20_lgb, g1_h20_cat, g1_h20_info = _run_tree_wf("g1_cond_liq_h20", COND_LIQ_TREE_SPEC, y20_all, has_y20, EMBARGO_H20)

    # 1b. Ablation Group 2a: Conditioned Liquidity + PURE PIT SEC XBRL ONLY (ZERO static supply-chain mapping!)
    print("\n=== [2/5] Training g2a_pit_sec_only (31f pure SEC PIT, no sc_*) ===", flush=True)
    g2a_h40_lgb, g2a_h40_cat, g2a_h40_info = _run_tree_wf("g2a_pit_sec_h40", PIT_SEC_ONLY_FULL_SPEC, y40_all, has_y40, EMBARGO_H40)
    g2a_h20_lgb, g2a_h20_cat, g2a_h20_info = _run_tree_wf("g2a_pit_sec_h20", PIT_SEC_ONLY_FULL_SPEC, y20_all, has_y20, EMBARGO_H20)

    # 2. Production Model: Fund-v1 Trees (35f Conditioned Liq + PIT Demand + Supply-Chain, H40 & H20)
    print("\n=== [3/5] Training fund_v1_h40 (35f H40, 42d embargo) ===", flush=True)
    f_h40_lgb, f_h40_cat, f_h40_info = _run_tree_wf(
        "fund_v1_h40", FUND_V1_TREE_SPEC, y40_all, has_y40, EMBARGO_H40, save_prefix="fund_v1_h40"
    )
    print("\n=== [4/5] Training fund_v1_h20 (35f H20, 22d embargo) ===", flush=True)
    f_h20_lgb, f_h20_cat, f_h20_info = _run_tree_wf(
        "fund_v1_h20", FUND_V1_TREE_SPEC, y20_all, has_y20, EMBARGO_H20, save_prefix="fund_v1_h20"
    )

    # 3. Production Model: Fund-v1 5-Seed bf16 MASTER-FactorGate (H20, 22d embargo)
    print(f"\n=== [5/5] Training fund_v1_mg_5s ({len(FUND_V1_MG_SPEC)}f / {len(FUND_V1_MKT_COLS)} mkt, H20) ===", flush=True)
    t_mg0 = time.time()
    Y20_grid = np.zeros((T, N), dtype=np.float32)
    Valid20 = np.zeros((T, N), dtype=bool)
    Active_grid = np.zeros((T, N), dtype=bool)
    Valid20[ti, si] = has_y20.to_numpy()
    Y20_grid[ti, si] = np.nan_to_num(y20_all, nan=0.0)
    Active_grid[ti, si] = True

    X_mg_grid = np.zeros((T, N, len(FUND_V1_MG_SPEC)), dtype=np.float32)
    X_mg_mat = np.column_stack([rk_df[f].to_numpy(dtype=np.float32) * float(sgn) for f, sgn in FUND_V1_MG_SPEC])
    X_mg_grid[ti, si, :] = X_mg_mat

    # Align expanding Z-score calendar strictly to mkt_raw index >= TRAIN_START_DATE (100% train/serve parity!)
    mkt_idx = pd.to_datetime(mkt_raw["date"]).dt.normalize() if "date" in mkt_raw.columns else pd.to_datetime(mkt_raw.index).normalize()
    mkt_cal = pd.DatetimeIndex(np.sort(mkt_idx[(mkt_idx >= pd.Timestamp(TRAIN_START_DATE)) & (mkt_idx <= dates[-1])].unique()))
    mkt_z_full = _compute_mkt_z(mkt_raw, mkt_cal, FUND_V1_MKT_COLS)
    mkt_z_df = pd.DataFrame(mkt_z_full, index=mkt_cal)
    mkt_z_arr = mkt_z_df.reindex(dates).ffill().fillna(0.0).to_numpy(dtype=np.float32)

    Y_t = torch.from_numpy(Y20_grid).to(device)
    V_t = torch.from_numpy(Valid20).to(device)
    A_t = torch.from_numpy(Active_grid).to(device)
    X_t = torch.from_numpy(X_mg_grid).to(device)
    M_t = torch.from_numpy(mkt_z_arr).to(device)

    p_mg_grid = np.full((T, N), np.nan, dtype=np.float32)
    last_mg_states: list[dict[str, torch.Tensor]] = []
    last_mg_fold_info: dict[str, Any] = {}
    mg_folds = 0

    for i in range(len(split_points) - 1):
        t_s, t_e = pd.Timestamp(split_points[i]), pd.Timestamp(split_points[i + 1])
        test_t = [t for t in range(T) if t_s <= dates[t] < t_e]
        if not test_t:
            continue
        train_end_t = test_t[0] - EMBARGO_H20 - 1
        if train_end_t < 120:
            continue
        all_tr_t = [t for t in range(train_end_t + 1) if int(Valid20[t].sum()) >= 50]
        if len(all_tr_t) < 120:
            continue

        mg_folds += 1
        # Enforce strict EMBARGO_H20 (22 trading days) gap between train and early-stopping val so H=20 labels never overlap!
        n_val = max(30, int(len(all_tr_t) * 0.15))
        if len(all_tr_t) - n_val - EMBARGO_H20 < 60:
            n_val = max(20, len(all_tr_t) - EMBARGO_H20 - 60)
        tr_t = all_tr_t[: -(n_val + EMBARGO_H20)]
        va_t = all_tr_t[-n_val:]

        tr_idx_t = torch.tensor(tr_t, dtype=torch.long, device=device)
        va_idx_t = torch.tensor(va_t, dtype=torch.long, device=device)
        te_idx_t = torch.tensor(test_t, dtype=torch.long, device=device)

        fold_mg_preds = np.zeros((len(test_t), N), dtype=np.float64)
        cur_states: list[dict[str, torch.Tensor]] = []

        for sd in MG_SEEDS:
            torch.manual_seed(sd)
            np.random.seed(sd)
            net = MASTERFactorGateNet(d_feat=len(FUND_V1_MG_SPEC), d_mkt=len(FUND_V1_MKT_COLS), d_model=32, nhead=4, dropout=0.2).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=2e-2)
            best_loss = float("inf")
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            patience = 0

            for _epoch in range(35):
                net.train()
                perm = tr_idx_t[torch.randperm(len(tr_idx_t), device=device)]
                for b0 in range(0, len(perm), 64):
                    b_idx = perm[b0 : b0 + 64]
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        sc = net(X_t[b_idx], M_t[b_idx], ~A_t[b_idx])
                        loss = batched_topk_ic_loss(sc.float(), Y_t[b_idx], V_t[b_idx])
                    if not torch.isfinite(loss):
                        continue
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()

                net.eval()
                with torch.no_grad():
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        v_sc = net(X_t[va_idx_t], M_t[va_idx_t], ~A_t[va_idx_t])
                        v_loss = float(batched_topk_ic_loss(v_sc.float(), Y_t[va_idx_t], V_t[va_idx_t]).item())
                if math.isfinite(v_loss) and v_loss < best_loss - 1e-4:
                    best_loss = v_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    patience = 0
                else:
                    patience += 1
                    if patience >= 6:
                        break

            # Verify 100% finite before accepting seed state
            for pname, pt in best_state.items():
                if not torch.isfinite(pt).all():
                    raise RuntimeError(f"Non-finite weights in fund_v1_mg_5s fold={mg_folds} seed={sd} param={pname}")

            net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            net.eval()
            with torch.no_grad():
                te_sc = net(X_t[te_idx_t], M_t[te_idx_t], ~A_t[te_idx_t]).float().cpu().numpy()
            fold_mg_preds += te_sc / len(MG_SEEDS)
            cur_states.append(best_state)

        p_mg_grid[test_t, :] = fold_mg_preds.astype(np.float32)
        last_mg_states = cur_states
        last_mg_fold_info = {
            "fold_idx": mg_folds,
            "fold_start": t_s.strftime("%Y-%m-%d"),
            "fold_end": dates[test_t[-1]].strftime("%Y-%m-%d"),
            "train_end_date": dates[train_end_t].strftime("%Y-%m-%d"),
        }

    # Save 5-seed MASTER-Gate checkpoint with 100% finite verification
    total_params = 0
    for st in last_mg_states:
        for pname, tensor in st.items():
            if not torch.isfinite(tensor).all():
                raise RuntimeError(f"Non-finite weight detected in final checkpoint param {pname}")
            total_params += int(tensor.numel())

    mg_ckpt_path = models_out_dir / "fund_v1_mg_5s.pt"
    torch.save(
        {
            "schema_version": "us_supercore.fund_v1_mg.v1",
            "mono_spec": FUND_V1_MG_SPEC,
            "mkt_cols": FUND_V1_MKT_COLS,
            "train_start_date": TRAIN_START_DATE,
            "d_feat": len(FUND_V1_MG_SPEC),
            "d_mkt": len(FUND_V1_MKT_COLS),
            "d_model": 32,
            "nhead": 4,
            "dropout": 0.2,
            "seeds": MG_SEEDS,
            "last_fold": last_mg_fold_info,
            "state_dicts": last_mg_states,
        },
        mg_ckpt_path,
    )
    print(f"  [fund_v1_mg_5s] {mg_folds} folds done in {time.time() - t_mg0:.1f}s | saved {total_params} finite params -> {mg_ckpt_path}", flush=True)

    # -----------------------------------------------------------------------
    # Assemble Strictly OOS Walk-Forward Signals (2018-01-01..latest) & Ablation
    # -----------------------------------------------------------------------
    oos_mask = (df["date"] >= OOS_START_DATE).to_numpy()
    oos = df.loc[oos_mask].copy().reset_index(drop=True)
    oos["g1_h40_lgb"] = g1_h40_lgb[oos_mask]
    oos["g1_h40_cat"] = g1_h40_cat[oos_mask]
    oos["g1_h20_lgb"] = g1_h20_lgb[oos_mask]
    oos["g1_h20_cat"] = g1_h20_cat[oos_mask]
    oos["g2a_h40_lgb"] = g2a_h40_lgb[oos_mask]
    oos["g2a_h40_cat"] = g2a_h40_cat[oos_mask]
    oos["g2a_h20_lgb"] = g2a_h20_lgb[oos_mask]
    oos["g2a_h20_cat"] = g2a_h20_cat[oos_mask]
    oos["f_h40_lgb"] = f_h40_lgb[oos_mask]
    oos["f_h40_cat"] = f_h40_cat[oos_mask]
    oos["f_h20_lgb"] = f_h20_lgb[oos_mask]
    oos["f_h20_cat"] = f_h20_cat[oos_mask]
    oos["f_mg_5s"] = p_mg_grid[ti[oos_mask], si[oos_mask]]

    # Per-date Z-scores
    g1_t40 = 0.5 * (_cs_z_series(oos, "g1_h40_lgb") + _cs_z_series(oos, "g1_h40_cat"))
    g1_t20 = 0.5 * (_cs_z_series(oos, "g1_h20_lgb") + _cs_z_series(oos, "g1_h20_cat"))
    oos["z_tree_g1"] = (0.5 * g1_t40 + 0.5 * g1_t20).astype(np.float32)

    g2a_t40 = 0.5 * (_cs_z_series(oos, "g2a_h40_lgb") + _cs_z_series(oos, "g2a_h40_cat"))
    g2a_t20 = 0.5 * (_cs_z_series(oos, "g2a_h20_lgb") + _cs_z_series(oos, "g2a_h20_cat"))
    oos["z_tree_g2a"] = (0.5 * g2a_t40 + 0.5 * g2a_t20).astype(np.float32)

    f_t40 = 0.5 * (_cs_z_series(oos, "f_h40_lgb") + _cs_z_series(oos, "f_h40_cat"))
    f_t20 = 0.5 * (_cs_z_series(oos, "f_h20_lgb") + _cs_z_series(oos, "f_h20_cat"))
    oos["z_tree_cond"] = (0.5 * f_t40 + 0.5 * f_t20).astype(np.float32)
    oos["z_mg_fund"] = _cs_z_series(oos, "f_mg_5s").astype(np.float32)

    z_rule = pd.to_numeric(oos["z_rule_35"], errors="coerce").fillna(0.0).astype(np.float64)
    z_tree_c = pd.to_numeric(oos["z_tree_cond"], errors="coerce").fillna(0.0).astype(np.float64)
    z_mg_f = pd.to_numeric(oos["z_mg_fund"], errors="coerce").fillna(0.0).astype(np.float64)
    z_dem_f = pd.to_numeric(oos["z_demand_fund"], errors="coerce").fillna(0.0).astype(np.float64)

    # Ablation intermediate scores (100% zero sc_* contamination: rule + pure tree only!)
    oos["score_g1_cond_liq"] = (0.50 * z_rule + 0.50 * oos["z_tree_g1"].fillna(0.0)).astype(np.float64)
    oos["score_g2a_pit_sec_only"] = (0.50 * z_rule + 0.50 * oos["z_tree_g2a"].fillna(0.0)).astype(np.float64)

    # Fund-v1 composite raw & hard-gated final score
    w = ENSEMBLE_WEIGHTS
    score_raw = (
        w["z_rule_35"] * z_rule
        + w["z_tree_cond"] * z_tree_c
        + w["z_mg_fund"] * z_mg_f
        + w["z_demand_fund"] * z_dem_f
    ).astype(np.float64)
    veto_any = oos["is_quality_vetoed"].fillna(False).astype(bool) | oos["is_blowoff_reversal"].fillna(False).astype(bool)
    score_final = np.where(veto_any.to_numpy(dtype=bool), -9.0, score_raw.to_numpy(dtype=np.float64)).astype(np.float64)

    oos["score_fund_raw_pre_veto"] = score_raw
    oos["score_supercore_fund"] = score_final

    # Strict finite assertions on core output columns
    for col_chk in ("score_supercore_fund", "score_fund_raw_pre_veto", "z_demand_fund", "z_tree_cond"):
        arr = oos[col_chk].to_numpy(dtype=np.float64)
        if not np.isfinite(arr).all():
            raise RuntimeError(f"Non-finite values in {col_chk}: {int((~np.isfinite(arr)).sum())}")

    # Strict IS (2018-2022) vs Pure OOS (2023-2026) Ablation Report
    ablation: dict[str, Any] = {}
    for label, scol in (
        ("base_supercore", "base_score_supercore"),
        ("g1_cond_liq", "score_g1_cond_liq"),
        ("g2a_pit_sec_only", "score_g2a_pit_sec_only"),
        ("g2_fund_pre_veto", "score_fund_raw_pre_veto"),
        ("g3_fund_v1_full", "score_supercore_fund"),
    ):
        ablation[label] = {
            "IS_2018_2022": _eval_signal_metrics(oos, scol, start_date="2018-01-01", end_date=IS_END_DATE),
            "OOS_2023_2026": _eval_signal_metrics(oos, scol, start_date=PURE_OOS_START, end_date="2026-12-31"),
            "FULL_2018_2026": _eval_signal_metrics(oos, scol, start_date="2018-01-01", end_date="2026-12-31"),
        }

    # Export frozen contract table `supercore_fundamental_signals.parquet` (exact 22 columns & dtypes!)
    contract = pd.DataFrame(
        {
            "date": oos["date"].dt.strftime("%Y-%m-%d"),
            "symbol": oos["symbol"].astype(str),
            "score_supercore_fund": oos["score_supercore_fund"].astype(np.float64),
            "score_fund_raw_pre_veto": oos["score_fund_raw_pre_veto"].astype(np.float64),
            "z_demand_fund": oos["z_demand_fund"].astype(np.float32),
            "z_tree_cond": oos["z_tree_cond"].astype(np.float32),
            "is_blowoff_reversal": oos["is_blowoff_reversal"].astype(bool),
            "demand_cycle_stage": oos["demand_cycle_stage"].astype(str),
            "sc_ecosystem": oos["sc_ecosystem"].astype(str),
            "sc_ecosystem_label": oos["sc_ecosystem_label"].astype(str),
            "pit_inv_tightness": oos["pit_inv_tightness"].astype(np.float32),
            "pit_dio_days": oos["pit_dio_days"].astype(np.float32),
            "pit_dio_yoy_delta": oos["pit_dio_yoy_delta"].astype(np.float32),
            "pit_gm_ttm": oos["pit_gm_ttm"].astype(np.float32),
            "pit_gm_qoq_delta": oos["pit_gm_qoq_delta"].astype(np.float32),
            "pit_rev_yoy": oos["pit_rev_yoy"].astype(np.float32),
            "pit_rev_accel": oos["pit_rev_accel"].astype(np.float32),
            "pit_backlog_yoy": oos["pit_backlog_yoy"].astype(np.float32),
            "pit_capex_yoy": oos["pit_capex_yoy"].astype(np.float32),
            "sc_customer_capex_pull": oos["sc_customer_capex_pull"].astype(np.float32),
            "sc_upstream_confirm": oos["sc_upstream_confirm"].astype(np.float32),
            "sc_peer_breadth": oos["sc_peer_breadth"].astype(np.float32),
        }
    )[FUNDAMENTAL_SIGNAL_COLS].sort_values(["date", "symbol"]).reset_index(drop=True)

    sig_out_path = out_dir / "supercore_fundamental_signals.parquet"
    contract.to_parquet(sig_out_path, index=False)

    # Latest-day diagnostic snapshot (MU, SNDK, ACN, Top-10 comparison)
    last_d = contract["date"].max()
    last_df = contract[contract["date"] == last_d].sort_values("score_supercore_fund", ascending=False).reset_index(drop=True)
    last_df["fund_rank"] = last_df.index + 1
    top10_latest = last_df[["fund_rank", "symbol", "score_supercore_fund", "demand_cycle_stage", "sc_ecosystem", "z_demand_fund", "z_tree_cond"]].head(10).to_dict(orient="records")
    diag_syms = {}
    for sym in ("MU", "SNDK", "WDC", "STX", "ACN", "NVDA", "AMD", "PANW", "MSFT"):
        r = last_df[last_df["symbol"] == sym]
        if not r.empty:
            row = r.iloc[0]
            diag_syms[sym] = {
                "fund_rank": int(row["fund_rank"]),
                "score_supercore_fund": round(float(row["score_supercore_fund"]), 4),
                "score_fund_raw_pre_veto": round(float(row["score_fund_raw_pre_veto"]), 4),
                "z_demand_fund": round(float(row["z_demand_fund"]), 4),
                "z_tree_cond": round(float(row["z_tree_cond"]), 4),
                "is_blowoff_reversal": bool(row["is_blowoff_reversal"]),
                "demand_cycle_stage": str(row["demand_cycle_stage"]),
                "sc_peer_breadth": None if pd.isna(row["sc_peer_breadth"]) else round(float(row["sc_peer_breadth"]), 3),
            }

    meta = {
        "schema_version": "us_supercore.fund_v1_meta.v1",
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_name": gpu_name,
        "bf16": use_bf16,
        "train_start_date": TRAIN_START_DATE,
        "oos_start_date": OOS_START_DATE,
        "latest_date": last_d,
        "ensemble_weights": ENSEMBLE_WEIGHTS,
        "tree_spec": [[f, s] for f, s in FUND_V1_TREE_SPEC],
        "mg_spec": [[f, s] for f, s in FUND_V1_MG_SPEC],
        "mkt_cols": FUND_V1_MKT_COLS,
        "folds": {
            "fund_v1_h40": f_h40_info,
            "fund_v1_h20": f_h20_info,
            "fund_v1_mg_5s": {"n_folds": mg_folds, "embargo_td": EMBARGO_H20, "last_fold": last_mg_fold_info},
        },
        "weight_audit": {
            "mg_n_seeds": len(last_mg_states),
            "mg_total_params": total_params,
            "mg_non_finite": 0,
        },
        "ablation": ablation,
        "latest_top10": top10_latest,
        "latest_diag_symbols": diag_syms,
        "contract_rows": int(len(contract)),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    (models_out_dir / "fund_v1_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "fund_v1_ablation_report.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== ABLATION SUMMARY (IS 2018-2022 vs Pure OOS 2023-2026) ===", flush=True)
    for k, v in ablation.items():
        is_m = v["IS_2018_2022"]
        oos_m = v["OOS_2023_2026"]
        print(
            f"  {k:18s} | IS IC20={is_m['ic_20d']:+.4f} Top5={is_m['top5']['cagr']*100:+6.1f}% SR={is_m['top5']['sharpe']:.2f} DD={is_m['top5']['max_dd']*100:+5.1f}% "
            f"|| OOS IC20={oos_m['ic_20d']:+.4f} Top5={oos_m['top5']['cagr']*100:+6.1f}% SR={oos_m['top5']['sharpe']:.2f} DD={oos_m['top5']['max_dd']*100:+5.1f}% "
            f"Top10={oos_m['top10']['cagr']*100:+6.1f}% SR={oos_m['top10']['sharpe']:.2f}",
            flush=True,
        )
    print(f"\nLatest ({last_d}) Top-10: {[r['symbol'] for r in top10_latest]}", flush=True)
    print(f"Latest diag: {json.dumps(diag_syms, ensure_ascii=False)}", flush=True)
    print(f"[Fund-v1-Colab] Finished in {meta['elapsed_sec']}s -> {sig_out_path}", flush=True)
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="SuperCore Fundamental Demand (`fund_v1`) Pack & Colab A100 Trainer")
    parser.add_argument("--prepare-pack", action="store_true", help="Build compact local PIT training pack for Colab")
    parser.add_argument("--train", action="store_true", help="Run 18-fold GPU walk-forward training on Colab")
    parser.add_argument(
        "--pack-dir",
        type=Path,
        default=Path("~/.qlib/us_supercore_cache/internal/fund_colab_pack").expanduser(),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("~/.qlib/us_supercore_cache/internal/fund_colab_out").expanduser(),
    )
    parser.add_argument(
        "--models-out-dir",
        type=Path,
        default=Path("~/.qlib/us_supercore_models/fund_v1").expanduser(),
    )
    args = parser.parse_args()

    if not args.prepare_pack and not args.train:
        parser.error("Specify at least one of --prepare-pack or --train")

    if args.prepare_pack:
        prepare_colab_pack(args.pack_dir)
    if args.train:
        run_colab_training(args.pack_dir, args.out_dir, args.models_out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
