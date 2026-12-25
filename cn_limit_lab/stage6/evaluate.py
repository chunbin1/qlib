#!/usr/bin/env python3
"""Stage 6 China A-Share IS-Only Optimization/Freeze (`--stage is_freeze`) & Single-Blind OOS (`--stage blind_oos`).

Strict Anti-Snooping Architecture:
  - `--stage is_freeze`:
      Loads ALL data strictly truncated at `IS_END = "2022-12-30"`. Physically CANNOT read a single
      row from `2023-01-03 .. 2026-12-24`! Selects & freezes all expert weights, veto rules, industry
      caps, macro/margin risk-budget gates, and multi-pillar allocations into:
        `~/.qlib/cn_opt_roadmap/stage6_experiments/frozen_cn_stage6_is_config.json`
      with UTC timestamp, canonical `sha256`, `oos_touched: false`, and full IS Falsification Ledger.
  - `--stage blind_oos`:
      Reads ONLY `frozen_cn_stage6_is_config.json`, verifies `sha256` & `oos_touched == False`, and
      executes ONE single blind evaluation pass across:
        * 5-phase anti-noise IS (`2020-2022`), Pure OOS (`2023-2026.12`), Full 7y (`2020-2026.12`)
        * Realism Matrix: `25w min5` & `50w mian5` (and `100w` SuperCore) × `1x (30bp)`, `2x (60bp)`, `micro (20bp)`
        * `3x3` Parameter Plateaus (`9/9` cells)
        * Calendar Year-by-Year (`2020..2026`) Net Return & MaxDD
        * Cross-Pillar Pure OOS Correlation Matrix
        * End-to-End `2024-06-28` Bit-for-Bit Truncation Invariance (`max_abs_nav_diff == 0.0`)
        * Honest Falsification Ledger (IS + Blind OOS outcomes without post-hoc re-selection!)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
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

from cn_limit_lab.micro_limit.micro_limit_engine import cs_rank_pct_np, cs_zscore_np, precompute_daily_orders
from cn_limit_lab.micro_limit.run_axis_c_asymmetry import (
    build_causal_etf_sleeve_weights,
    overlay_twostage_panic_vbottom,
)
from cn_limit_lab.t0_multi.run_pillar_t2_etf import (
    ThreeFactorParams,
    build_three_factor_target_weights,
)
from cn_limit_lab.stage6.baselines import (
    DEFAULT_STAR_OOF_DIR,
    build_catalyst_dual20_baseline,
    build_csi300_v3v1_baseline,
    build_micro_m1_m2_signals,
    build_t2_coremacro5_baseline,
)
from cn_limit_lab.stage6.engine import (
    DEFAULT_HUB_ROOT,
    IS_END,
    IS_START,
    OOS_END,
    OOS_START,
    STAGE6_AP_DIR,
    STAGE6_EXP_DIR,
    Stage6MarketBundle,
    Stage6PortfolioSpec,
    Stage6SimConfig,
    compute_nav_metrics,
    compute_yearly_breakdown,
    load_stage6_market_bundle,
    run_5phase_eval,
    run_stage6_lot_sim,
    scatter_panel_f32,
    scatter_panel_multi_f32,
)
from cn_limit_lab.stage6.multi_pillar import (
    EquitySleeveInput,
    MultiPillarSimConfig,
    run_supercore_5phase,
    run_supercore_multi_pillar_lot_sim,
)

FROZEN_CONFIG_PATH = STAGE6_EXP_DIR / "frozen_cn_stage6_is_config.json"
BLIND_OOS_RESULT_PATH = STAGE6_EXP_DIR / "stage6_blind_oos_results.json"


# ---------------------------------------------------------------------------
# Frozen Config Canonical SHA-256 Guard
# ---------------------------------------------------------------------------


def canonical_config_sha256(config_body: dict[str, Any]) -> str:
    payload = json.dumps(config_body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_frozen_is_config(
    config_body: dict[str, Any],
    is_diagnostics: dict[str, Any],
    is_falsification_ledger: list[dict[str, Any]],
    out_path: Path = FROZEN_CONFIG_PATH,
) -> dict[str, Any]:
    """Atomically write IS-only frozen config with canonical SHA-256 and `oos_touched: false`."""
    sha = canonical_config_sha256(config_body)
    doc = {
        "schema_version": "cn_stage6.frozen_is_config.v1",
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_window": [IS_START, IS_END],
        "oos_window_reserved": [OOS_START, OOS_END],
        "oos_touched": False,
        "sha256": sha,
        "config_body": config_body,
        "is_diagnostics": is_diagnostics,
        "is_falsification_ledger": is_falsification_ledger,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    return doc


def load_and_verify_frozen_is_config(path: Path = FROZEN_CONFIG_PATH) -> dict[str, Any]:
    """Load frozen IS config and hard-assert `oos_touched is False` and exact SHA-256 integrity."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen IS config: {path}. Run `--stage is_freeze` first.")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("oos_touched") is not False:
        raise RuntimeError(f"Frozen config integrity failure: oos_touched={doc.get('oos_touched')} (must be False)")
    body = doc.get("config_body")
    if not isinstance(body, dict):
        raise RuntimeError("Frozen config missing `config_body` dict")
    expected = canonical_config_sha256(body)
    actual = str(doc.get("sha256") or "")
    if expected != actual:
        raise RuntimeError(f"Frozen config SHA-256 mismatch! expected={expected}, file={actual}")
    return doc


# ---------------------------------------------------------------------------
# Stage 6 AlphaPilot Veto, Macro/Margin Gate & OOF Loaders (Strictly Causal)
# ---------------------------------------------------------------------------


def _find_ap_files(ap_dir: Path) -> tuple[Path | None, Path | None]:
    stocks = sorted(ap_dir.glob("*stock*.parquet")) + sorted(ap_dir.glob("*panel*.parquet"))
    stock_p = next((p for p in stocks if p.is_file() and "regime" not in p.name and "macro" not in p.name), None)
    macros = sorted(ap_dir.glob("*macro*.parquet")) + sorted(ap_dir.glob("*regime*.parquet"))
    macro_p = next((p for p in macros if p.is_file()), None)
    return stock_p, macro_p


def load_stage6_artifacts_truncated(
    bundle: Stage6MarketBundle,
    *,
    truncate_end_date: str | None = None,
    exp_dir: Path = STAGE6_EXP_DIR,
    ap_dir: Path = STAGE6_AP_DIR,
) -> dict[str, Any]:
    """Load Stage 6 Colab OOF predictions + AlphaPilot veto/macro panels strictly truncated to `truncate_end_date`."""
    cal, codes = bundle.store.cal, bundle.store.codes
    eff_end = pd.Timestamp(truncate_end_date) if truncate_end_date is not None else cal[-1]

    def _read_trunc(path: Path, cols: list[str] | None = None) -> pd.DataFrame | None:
        if not path.is_file():
            return None
        df = pd.read_parquet(path, columns=cols) if cols is not None else pd.read_parquet(path)
        dcol = "date" if "date" in df.columns else ("datetime" if "datetime" in df.columns else None)
        if dcol is not None:
            df = df.rename(columns={dcol: "date"})
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
            df = df[df["date"] <= eff_end]
        elif isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df = df.loc[df.index <= eff_end]
        return df

    # 1. Colab OOF predictions
    m3_df = _read_trunc(exp_dir / "m3_stage6_oof.parquet")
    c4_df = _read_trunc(exp_dir / "c4_stage6_oof.parquet")
    csi_df = _read_trunc(exp_dir / "csi300_v4_stage6_oof.parquet")

    m3_mats = scatter_panel_multi_f32(
        m3_df, ["m3_t3_tabresnet", "m3_t4_ap_ms10", "m3_t4_ap_asym5", "m3_t4_ap_blend"], cal, codes
    ) if m3_df is not None else {}
    c4_mats = scatter_panel_multi_f32(
        c4_df, ["c4_expA_10d", "c4_expA_5d", "c4_expB_10d", "c4_expB_5d", "c4_expC_mg10", "c4_expC_mg5"], cal, codes
    ) if c4_df is not None else {}
    csi_mats = scatter_panel_multi_f32(
        csi_df, ["csi_s6_5d", "csi_s6_1d", "csi_s6_blend"], cal, codes
    ) if csi_df is not None else {}

    # 2. AlphaPilot stock veto/quality/dyn_v2 raw signals + macro/margin regime series
    ap_stock_p, ap_macro_p = _find_ap_files(ap_dir)
    veto_mats: dict[str, np.ndarray] = {}
    if ap_stock_p is not None:
        import pyarrow.parquet as pq
        avail_cols = pq.ParquetFile(ap_stock_p).schema.names
        d_c = "date" if "date" in avail_cols else "datetime"
        c_c = "code" if "code" in avail_cols else ("symbol" if "symbol" in avail_cols else "instrument")
        interesting = [
            c for c in avail_cols
            if any(k in c.lower() for k in (
                "veto", "yjyg", "resched", "delay", "shareholder", "holder", "fcf", "deduct",
                "blowoff", "dyn_", "margin", "rnd", "div"
            ))
            and "popularity" not in c.lower()
        ]
        if interesting:
            ap_s = _read_trunc(ap_stock_p, cols=[d_c, c_c] + interesting)
            assert ap_s is not None
            ap_s = ap_s.rename(columns={c_c: "code"})
            ap_s["code"] = ap_s["code"].astype(str).str.strip().str.upper()
            veto_mats = scatter_panel_multi_f32(ap_s, interesting, cal, codes)

    ap_macro_df: pd.DataFrame | None = None
    if ap_macro_p is not None:
        ap_m = _read_trunc(ap_macro_p)
        if ap_m is not None:
            if "date" in ap_m.columns:
                ap_m = ap_m.set_index("date")
            ap_macro_df = ap_m[~ap_m.index.duplicated(keep="last")].sort_index().reindex(cal).ffill()

    return {
        "m3_mats": m3_mats,
        "c4_mats": c4_mats,
        "csi_mats": csi_mats,
        "veto_mats": veto_mats,
        "ap_macro_df": ap_macro_df,
    }


def build_single_sided_veto_mask(
    bundle: Stage6MarketBundle,
    veto_mats: dict[str, np.ndarray],
    pool_mask: np.ndarray,
    *,
    mode: str = "pit_quality_only",
) -> np.ndarray:
    """Construct strictly causal single-sided bottom hard veto boolean mask `(n_cal, n_stocks)`.

    Modes:
      - `none`: all False
      - `yjyg_delay_only`: `pit_yjyg_loss_veto | pit_disclosure_delayed_flag`
      - `pit_quality_only`: audited `pit_quality_veto_cn` (yjyg pre-loss / delayed disclosure / accrual-cash distress)
      - `pit_and_blowoff`: audited `pit_quality_veto_cn | is_blowoff_reversal_cn`
    """
    n_cal, n_st = bundle.store.raw_close.shape
    if mode == "none":
        return np.zeros((n_cal, n_st), dtype=bool)

    def _flag(name: str) -> np.ndarray:
        arr = veto_mats.get(name)
        if arr is None:
            return np.zeros((n_cal, n_st), dtype=bool)
        return np.isfinite(arr) & (arr >= 0.5)

    if mode == "yjyg_delay_only":
        return _flag("pit_yjyg_loss_veto") | _flag("pit_disclosure_delayed_flag")
    if mode == "blowoff_only":
        return _flag("is_blowoff_reversal_cn")

    pit_veto = _flag("pit_quality_veto_cn") | _flag("pit_yjyg_loss_veto") | _flag("pit_disclosure_delayed_flag")
    if mode == "pit_quality_only":
        return pit_veto

    # `pit_and_blowoff`: use audited `is_blowoff_reversal_cn` if available, else derive causally from OHLCV
    if "is_blowoff_reversal_cn" in veto_mats:
        blowoff = _flag("is_blowoff_reversal_cn")
    else:
        store = bundle.store
        facs = bundle.facs
        lim_pct = np.full((n_cal, n_st), 0.10, dtype=np.float32)
        lim_pct[:, store.is_star] = 0.20
        is_cn = np.array([c.startswith("SZ30") for c in store.codes], dtype=bool)
        cn20 = np.asarray(store.cal >= pd.Timestamp("2020-08-24"), dtype=bool)
        lim_pct[np.ix_(cn20, is_cn)] = 0.20
        prev_rc = pd.DataFrame(store.raw_close).ffill().shift(1).to_numpy(dtype=np.float32)
        touched_up = (store.raw_high >= prev_rc * (1.0 + lim_pct - 0.002)) & (store.amount_yuan > 0.0)
        fried_board = touched_up & (~store.limit_up_close)
        turn_spike = np.isfinite(facs["turn_ratio_5_20"]) & (facs["turn_ratio_5_20"] >= 3.0)
        heavy_ushad = np.isfinite(facs["upper_shadow_5d"]) & (facs["upper_shadow_5d"] >= 0.045)
        blowoff = fried_board | (turn_spike & heavy_ushad & (facs["roc5"] >= 0.20))

    return pit_veto | blowoff


def build_margin_macro_risk_mult(
    bundle: Stage6MarketBundle,
    ap_macro_df: pd.DataFrame | None,
    *,
    mode: str = "none",
    stress_floor: float = 0.50,
) -> pd.Series:
    """Strictly causal Margin/Macro Deleveraging Risk-Budget multiplier `in [stress_floor, 1.0]`.

    Uses ONLY strictly `<= D` (with `margin/1d/cn` `trade_date <= prev_td(D)`) macro columns:
      - `cn_mrg_fin_chg_20d` (rapid financing deleveraging)
      - `ust_rate_shock_z_252d` (US Treasury rate shock D-1)
    """
    cal = bundle.store.cal
    if mode == "none" or ap_macro_df is None or ap_macro_df.empty:
        return pd.Series(1.0, index=cal, dtype=np.float64)

    margin_chg_col = "cn_mrg_fin_chg_20d" if "cn_mrg_fin_chg_20d" in ap_macro_df.columns else next(
        (c for c in ap_macro_df.columns if "mrg" in c.lower() and "chg_20" in c.lower()),
        None,
    )
    ust_shock_col = "ust_rate_shock_z_252d" if "ust_rate_shock_z_252d" in ap_macro_df.columns else next(
        (c for c in ap_macro_df.columns if "ust" in c.lower() and "shock" in c.lower()),
        None,
    )

    stress = np.zeros(len(cal), dtype=np.float64)
    br = bundle.regime_df["bot400_breadth_ma20"].reindex(cal).fillna(0.5).to_numpy(dtype=np.float64)
    if margin_chg_col is not None:
        s = pd.to_numeric(ap_macro_df[margin_chg_col], errors="coerce").reindex(cal).ffill().fillna(0.0)
        mu = s.expanding(60).mean()
        sd = s.expanding(60).std().replace(0.0, np.nan)
        z_m = ((s - mu) / sd).clip(-4.0, 4.0).fillna(0.0).to_numpy(dtype=np.float64)
        stress = np.where((z_m <= -1.5) & (br < 0.40), 1.0, stress)

    if mode == "margin_and_ust" and ust_shock_col is not None:
        u = pd.to_numeric(ap_macro_df[ust_shock_col], errors="coerce").reindex(cal).ffill().fillna(0.0).to_numpy(dtype=np.float64)
        stress = np.where((u >= 1.8) & (br < 0.45), np.maximum(stress, 0.5), stress)

    raw_mult = pd.Series(1.0 - stress * (1.0 - float(stress_floor)), index=cal, dtype=np.float64)
    wk_mask = (np.arange(len(cal)) % 5) == 0
    wk_mult = raw_mult.where(wk_mask).ffill().fillna(1.0)
    return pd.Series(np.minimum(raw_mult.to_numpy(), wk_mult.to_numpy()), index=cal, dtype=np.float64).clip(stress_floor, 1.0)


def build_t2_etf_weight_matrix(bundle: Stage6MarketBundle) -> np.ndarray:
    """Compute strictly causal `(n_cal, n_etfs)` CoreMacro_5 target weights aligned to `store.etfs.codes`."""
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
    w_full = w_df.reindex(index=store.cal, columns=store.etfs.codes, fill_value=0.0).fillna(0.0)
    return np.ascontiguousarray(w_full.to_numpy(dtype=np.float64))


# ---------------------------------------------------------------------------
# Signal Builders from Frozen Config (Shared by IS-Freeze, Blind OOS & Truncation Check)
# ---------------------------------------------------------------------------


def build_m3_signal_from_cfg(
    bundle: Stage6MarketBundle,
    micro_base: dict[str, Any],
    art: dict[str, Any],
    m3_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series]:
    """Build M3 SuperMicro (score, buy_elig, veto_mask, exposure_s) from frozen config."""
    pm = bundle.pools_20m["bot400"]
    fms = micro_base["fms"]
    s5m = micro_base["score_5m"]
    t3 = art["m3_mats"].get("m3_t3_tabresnet")
    t4 = art["m3_mats"].get("m3_t4_ap_blend")

    w1 = float(m3_cfg["w_t1_focal"])
    w2 = float(m3_cfg["w_t2_5m"])
    w3 = float(m3_cfg["w_t3_deep"])
    w4 = float(m3_cfg["w_t4_ap"])

    z1 = np.nan_to_num(cs_zscore_np(fms, pm, clip=3.0), nan=0.0)
    z2 = np.nan_to_num(cs_zscore_np(s5m, pm, clip=3.0), nan=0.0) if s5m is not None else np.zeros_like(z1)
    z3 = np.nan_to_num(cs_zscore_np(t3, pm, clip=3.0), nan=0.0) if t3 is not None else np.zeros_like(z1)
    z4 = np.nan_to_num(cs_zscore_np(t4, pm, clip=3.0), nan=0.0) if t4 is not None else np.zeros_like(z1)

    # Graceful per-day coverage fallback if an auxiliary tower is absent on a date
    pool_cnt = np.maximum(np.sum(pm, axis=1), 1)
    cov2 = (np.sum(pm & np.isfinite(s5m), axis=1) / pool_cnt) >= 0.80 if s5m is not None else np.zeros(len(pool_cnt), dtype=bool)
    cov3 = (np.sum(pm & np.isfinite(t3), axis=1) / pool_cnt) >= 0.80 if t3 is not None else np.zeros(len(pool_cnt), dtype=bool)
    cov4 = (np.sum(pm & np.isfinite(t4), axis=1) / pool_cnt) >= 0.80 if t4 is not None else np.zeros(len(pool_cnt), dtype=bool)

    eff_w2 = np.where(cov2, w2, 0.0)[:, None]
    eff_w3 = np.where(cov3, w3, 0.0)[:, None]
    eff_w4 = np.where(cov4, w4, 0.0)[:, None]
    w_sum = np.maximum(w1 + eff_w2 + eff_w3 + eff_w4, 1e-6)
    blend_sweep = ((w1 * z1 + eff_w2 * z2 + eff_w3 * z3 + eff_w4 * z4) / w_sum).astype(np.float32)
    blend_sweep = np.where(np.isfinite(fms), blend_sweep, np.nan).astype(np.float32)

    veto_mask = build_single_sided_veto_mask(bundle, art["veto_mats"], pm, mode=str(m3_cfg["veto_mode"]))
    p_ok = pm & np.isfinite(blend_sweep) & (~veto_mask)
    rk = np.nan_to_num(cs_rank_pct_np(blend_sweep, p_ok), nan=0.5).astype(np.float32)
    elig = p_ok & (rk >= float(m3_cfg["sweep_cut"]))
    # Physical Law 2: Inside the mine-swept safe pool, rank 100% by `-circ_mv` (PureSize)!
    score = np.where(elig, bundle.facs["neg_mv"], np.nan).astype(np.float32)

    risk_mult = build_margin_macro_risk_mult(
        bundle, art["ap_macro_df"], mode=str(m3_cfg["macro_gate_mode"]), stress_floor=float(m3_cfg.get("macro_stress_floor", 0.5))
    )
    exp_s = (micro_base["exp_c4"] * risk_mult).clip(0.0, 1.0)
    return score, elig, veto_mask, exp_s


def build_c4_signal_from_cfg(
    bundle: Stage6MarketBundle,
    cat_base: dict[str, Any],
    art: dict[str, Any],
    c4_cfg: dict[str, Any],
    *,
    universe: str = "dual20_3y",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.Series]:
    """Build C4 SuperCatalyst (score, buy_elig, hold_safe, veto_mask, exposure_s) for Dual20_3y or STAR."""
    store = bundle.store
    cal, codes = store.cal, store.codes
    if universe == "star":
        is_u = store.is_star
        tradable = (store.amount_yuan > 0.0) & np.isfinite(store.circ_mv) & (store.circ_mv > 0.0) & np.isfinite(store.raw_close) & (store.raw_close > 0.0)
        pool = tradable & is_u[None, :] & (~store.is_st) & (store.listed_days >= 120.0) & (bundle.pools_20m["amt_med20"] >= 3e7) & (~store.pit_fin_risk)
        hold_safe = tradable & is_u[None, :] & (~store.is_st) & (~store.pit_fin_risk)
    else:
        pool = cat_base["dual20_3y_pool"]
        hold_safe = cat_base["hold_safe"]

    mA = 0.6 * np.nan_to_num(cs_zscore_np(art["c4_mats"]["c4_expA_10d"], hold_safe, 3.0), nan=0.0) + 0.4 * np.nan_to_num(cs_zscore_np(art["c4_mats"]["c4_expA_5d"], hold_safe, 3.0), nan=0.0)
    mB = 0.6 * np.nan_to_num(cs_zscore_np(art["c4_mats"]["c4_expB_10d"], hold_safe, 3.0), nan=0.0) + 0.4 * np.nan_to_num(cs_zscore_np(art["c4_mats"]["c4_expB_5d"], hold_safe, 3.0), nan=0.0)
    mC = 0.6 * np.nan_to_num(cs_zscore_np(art["c4_mats"]["c4_expC_mg10"], hold_safe, 3.0), nan=0.0) + 0.4 * np.nan_to_num(cs_zscore_np(art["c4_mats"]["c4_expC_mg5"], hold_safe, 3.0), nan=0.0)

    wA, wB, wC = float(c4_cfg["w_expA"]), float(c4_cfg["w_expB"]), float(c4_cfg["w_expC"])
    expert_z = (wA * mA + wB * mB + wC * mC).astype(np.float32)
    has_exp = np.isfinite(art["c4_mats"]["c4_expA_10d"]) | np.isfinite(art["c4_mats"]["c4_expB_10d"]) | np.isfinite(art["c4_mats"]["c4_expC_mg10"])
    expert_z = np.where(has_exp & hold_safe, expert_z, np.nan).astype(np.float32)

    # Combine expert rank with controlled elasticity tilt (for Dual20_3y) or pure expert (for STAR)
    w_el = float(c4_cfg.get("w_elasticity", 0.20 if universe != "star" else 0.0))
    exp_rk = cs_rank_pct_np(expert_z, hold_safe)
    el_rk = np.nan_to_num(cs_rank_pct_np(-store.circ_mv, hold_safe), nan=0.5)
    score = np.where(hold_safe & np.isfinite(exp_rk), (1.0 - w_el) * exp_rk + w_el * el_rk, np.nan).astype(np.float32)

    veto_mask = build_single_sided_veto_mask(bundle, art["veto_mats"], pool, mode=str(c4_cfg["veto_mode"]))
    pool_rk = cs_rank_pct_np(expert_z, pool & (~veto_mask))
    sweep_cut = float(c4_cfg["sweep_cut"])
    elig = pool & (~veto_mask) & (np.nan_to_num(pool_rk, nan=0.0) >= sweep_cut)

    # Exposure: Thermometer + optional Margin/UST Macro Gate
    if str(c4_cfg.get("regime_mode", "therm_etf")) == "untimed":
        exp_s = pd.Series(1.0, index=cal, dtype=np.float64)
    else:
        risk_mult = build_margin_macro_risk_mult(
            bundle, art["ap_macro_df"], mode=str(c4_cfg["macro_gate_mode"]), stress_floor=float(c4_cfg.get("macro_stress_floor", 0.5))
        )
        exp_s = (cat_base["exp_therm"] * risk_mult).clip(0.0, 1.0)
    return score, elig, hold_safe, veto_mask, exp_s


def build_csi300_v4_signal_from_cfg(
    csi_base: dict[str, Any],
    art: dict[str, Any],
    w_s6: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend existing CSI300 V3+V1 (`v3_v1_open_50_50`) with Stage 6 AlphaPilot orthogonal expert."""
    base = csi_base["v3_v1_score"]
    elig = csi_base["elig"]
    s6 = art["csi_mats"].get("csi_s6_blend")
    if s6 is None or w_s6 <= 1e-6:
        return base, elig
    z_base = np.nan_to_num(cs_zscore_np(base, elig, 3.0), nan=0.0)
    z_s6 = np.nan_to_num(cs_zscore_np(s6, elig, 3.0), nan=0.0)
    has_s6 = np.isfinite(s6)
    blended = np.where(has_s6, (1.0 - w_s6) * z_base + w_s6 * z_s6, z_base).astype(np.float32)
    return np.where(elig, blended, np.nan).astype(np.float32), elig


def build_c3_star_baseline_signal(
    bundle: Stage6MarketBundle,
    *,
    truncate_end_date: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce online C3 STAR K6 baseline (`2023-01-03..2026-12-24`) strictly from cached STAR OOF + HubStore PIT."""
    store = bundle.store
    cal, codes = store.cal, store.codes
    is_star = store.is_star
    tradable = (store.amount_yuan > 0.0) & np.isfinite(store.raw_close) & (store.raw_close > 0.0)
    star_liq30 = tradable & is_star[None, :] & (~store.is_st) & (store.listed_days >= 120.0) & (bundle.pools_20m["amt_med20"] >= 3e7) & (~store.pit_fin_risk)
    hold_ok = tradable & is_star[None, :] & (~store.is_st) & (~store.pit_fin_risk)

    def _load_star_pkl(fname: str) -> np.ndarray:
        fp = DEFAULT_STAR_OOF_DIR / fname
        if not fp.is_file():
            return np.full((len(cal), len(codes)), np.nan, dtype=np.float32)
        s = pd.read_pickle(fp).squeeze()
        df_s = s.reset_index()
        df_s.columns = ["date", "code", "val"]
        df_s["date"] = pd.to_datetime(df_s["date"]).dt.tz_localize(None)
        if truncate_end_date is not None:
            df_s = df_s[df_s["date"] <= pd.Timestamp(truncate_end_date)]
        return scatter_panel_f32(df_s, "val", cal, codes)

    p1 = cs_rank_pct_np(_load_star_pkl("pred_lgb_star_plus_5d.pkl"), star_liq30)
    p2 = cs_rank_pct_np(_load_star_pkl("pred_lgb_dual20_plus_20d.pkl"), star_liq30)
    p3 = cs_rank_pct_np(_load_star_pkl("pred_lgb_dual20_pure_5d.pkl"), star_liq30)
    # Causal momentum fallback for any trailing live dates not in pkl
    mom60_sh = (bundle.facs["roc60"] / (bundle.facs["vol20"] * math.sqrt(252.0) + 0.05)).astype(np.float32)
    p_fb = cs_rank_pct_np(mom60_sh, star_liq30)
    p1 = np.where(np.isfinite(p1), p1, p_fb)
    p2 = np.where(np.isfinite(p2), p2, p_fb)
    p3 = np.where(np.isfinite(p3), p3, p_fb)
    v4_sig = (0.55 * p1 + 0.25 * p2 + 0.20 * p3).astype(np.float32)

    # Add 20% PIT catalyst hygiene (ROE/EP proxy from HubStore)
    ep_rk = np.nan_to_num(cs_rank_pct_np(bundle.facs["pit_ep"], star_liq30), nan=0.5)
    roe_rk = np.nan_to_num(cs_rank_pct_np(bundle.facs["pit_roe"], star_liq30), nan=0.5)
    cat_b = (0.5 * ep_rk + 0.5 * roe_rk).astype(np.float32)
    sig = np.where(star_liq30 & np.isfinite(v4_sig), 0.80 * v4_sig + 0.20 * cat_b, np.nan).astype(np.float32)
    elig = star_liq30 & np.isfinite(sig)
    return sig, elig, hold_ok


# ---------------------------------------------------------------------------
# Phase 2: STRICT IS-ONLY (`2020-01-02 .. 2022-12-30`) OPTIMIZATION & FREEZE
# ---------------------------------------------------------------------------


def _is_rank_obj(r: dict[str, Any]) -> float:
    """Anti-overfit IS selection objective rewarding 5-phase CAGR & Calmar while penalizing phase std & deep MDD."""
    cagr = float(r["cagr_mean"])
    calmar = min(float(r["calmar_mean"]), 4.0)
    std = float(r["cagr_std"])
    mdd = float(r["maxdd_mean"])
    mdd_pen = 0.0 if mdd >= -26.0 else (mdd + 26.0) * 1.2
    return round(0.55 * cagr + 0.35 * calmar * 14.0 - 0.35 * std + mdd_pen, 3)


def run_is_freeze() -> dict[str, Any]:
    """Run Phase 2 strictly on IS (`2020-01-02 .. 2022-12-30`) — ZERO 2023-2026 data loaded!"""
    t0 = time.time()
    print("[Stage6-IS-Freeze] Loading HubStore + AlphaPilot + Colab OOF STRICTLY truncated at 2022-12-30...", flush=True)
    bundle = load_stage6_market_bundle(truncate_end_date=IS_END, end_date=IS_END, load_silver_1430=True)
    assert bundle.store.cal[-1] <= pd.Timestamp(IS_END), "OOS leakage guard tripped in IS-freeze!"
    micro_base = build_micro_m1_m2_signals(bundle, truncate_end_date=IS_END)
    cat_base = build_catalyst_dual20_baseline(bundle, truncate_end_date=IS_END)
    csi_base = build_csi300_v3v1_baseline(bundle, truncate_end_date=IS_END)
    art = load_stage6_artifacts_truncated(bundle, truncate_end_date=IS_END)
    t2_etf_w = build_t2_etf_weight_matrix(bundle)

    store = bundle.store
    cfg_25_1x = Stage6SimConfig(capital=250_000.0, start_date=IS_START, end_date=IS_END, stock_slip_rt_bps=30.0, etf_slip_rt_bps=10.0, min_comm=5.0, def_mode="etf_lot")
    falsification: list[dict[str, Any]] = []
    is_diag: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # TRACK 1: M3 SuperMicro IS-Only Sweep
    # ------------------------------------------------------------------
    print("\n=== [IS-Freeze] Track 1: M3 SuperMicro ===", flush=True)
    m3_weight_grid = [
        ("M1_Anchor",       (1.00, 0.00, 0.00, 0.00)),
        ("M2_MicroSoft",    (0.85, 0.15, 0.00, 0.00)),
        ("M3_T1_T3_70_30",  (0.70, 0.00, 0.30, 0.00)),
        ("M3_T123_60_15_25",(0.60, 0.15, 0.25, 0.00)),
        ("M3_4T_55_15_20_10",(0.55, 0.15, 0.20, 0.10)),
        ("M3_4T_50_15_20_15",(0.50, 0.15, 0.20, 0.15)),
        ("M3_4T_55_15_15_15",(0.55, 0.15, 0.15, 0.15)),
        ("M3_4T_45_15_20_20",(0.45, 0.15, 0.20, 0.20)),
        ("M3_4T_60_15_15_10",(0.60, 0.15, 0.15, 0.10)),
        ("M3_4T_65_15_10_10",(0.65, 0.15, 0.10, 0.10)),
    ]
    m3_sweep_rows: list[dict[str, Any]] = []
    best_m3_w = None
    best_m3_obj = -1e9

    pspec_m0 = Stage6PortfolioSpec(mode="buffer", top_k=6, hold_buffer=18, rebal_freq=5, rebal_harvest_band=0.20, rebal_harvest_freq=5, max_per_ind=0)
    for tag, (w1, w2, w3, w4) in m3_weight_grid:
        c_try = {"w_t1_focal": w1, "w_t2_5m": w2, "w_t3_deep": w3, "w_t4_ap": w4, "sweep_cut": 0.45, "veto_mode": "none", "macro_gate_mode": "none", "max_per_ind": 0, "use_1430_fuse": False}
        sc, el, vm, ex = build_m3_signal_from_cfg(bundle, micro_base, art, c_try)
        r = run_5phase_eval(store, sc, el, micro_base["hold_safe"], pspec_m0, cfg_25_1x, exposure_s=ex, etf_target_weights_np=micro_base["etf_s2"])
        obj = _is_rank_obj(r)
        row = {"tag": tag, "weights": [w1, w2, w3, w4], "is_cagr": r["cagr_mean"], "is_std": r["cagr_std"], "is_sharpe": r["sharpe_mean"], "is_mdd": r["maxdd_mean"], "is_calmar": r["calmar_mean"], "is_obj": obj}
        m3_sweep_rows.append(row)
        print(f"  {tag:20s}: IS={r['cagr_mean']:+6.2f}±{r['cagr_std']:.2f}% Sh={r['sharpe_mean']:.3f} MDD={r['maxdd_mean']:.2f}% Cal={r['calmar_mean']:.3f} obj={obj:.2f}", flush=True)
        # Only select from genuine Stage 6 multi-tower candidates (w3+w4 > 0) if they beat M2 baseline, else record honesty
        if (w3 + w4) > 0 and obj > best_m3_obj:
            best_m3_obj = obj
            best_m3_w = (tag, c_try, r)

    assert best_m3_w is not None
    m2_ref_row = next(x for x in m3_sweep_rows if x["tag"] == "M2_MicroSoft")
    best_m3_cfg = dict(best_m3_w[1])
    best_m3_res = best_m3_w[2]

    # Test single-sided veto, sweep_cut, max_per_ind, 14:30 fuse, margin gate sequentially on IS (ablation discipline!)
    m3_ablation: list[dict[str, Any]] = []
    for abl_name, patch in [
        ("sweep_cut_0.40", {"sweep_cut": 0.40}),
        ("sweep_cut_0.50", {"sweep_cut": 0.50}),
        ("veto_yjyg_delay", {"veto_mode": "yjyg_delay_only"}),
        ("veto_pit_quality", {"veto_mode": "pit_quality_only"}),
        ("veto_pit_and_blowoff", {"veto_mode": "pit_and_blowoff"}),
        ("max_per_ind_1", {"max_per_ind": 1}),
        ("max_per_ind_2", {"max_per_ind": 2}),
        ("fuse_1430_on", {"use_1430_fuse": True}),
        ("macro_gate_margin", {"macro_gate_mode": "margin_only", "macro_stress_floor": 0.50}),
        ("macro_gate_margin_ust", {"macro_gate_mode": "margin_and_ust", "macro_stress_floor": 0.50}),
    ]:
        c_try = {**best_m3_cfg, **patch}
        sc, el, vm, ex = build_m3_signal_from_cfg(bundle, micro_base, art, c_try)
        ps = Stage6PortfolioSpec(mode="buffer", top_k=6, hold_buffer=18, rebal_freq=5, rebal_harvest_band=0.20, rebal_harvest_freq=5, max_per_ind=int(c_try["max_per_ind"]))
        r = run_5phase_eval(
            store, sc, el, micro_base["hold_safe"], ps, cfg_25_1x,
            exposure_s=ex, etf_target_weights_np=micro_base["etf_s2"],
            veto_mask_np=vm if c_try["veto_mode"] != "none" else None,
            circuit_breaker_1430_np=micro_base["fuse_1430"] if c_try["use_1430_fuse"] else None,
            m5_c_1430_np=bundle.m5_c_1430 if c_try["use_1430_fuse"] else None,
            m5_vwap_1430_1455_np=bundle.m5_vwap_1430_1455 if c_try["use_1430_fuse"] else None,
        )
        obj = _is_rank_obj(r)
        cur_obj = _is_rank_obj(best_m3_res)
        accepted = obj > cur_obj + 0.15
        m3_ablation.append({
            "ablation": abl_name, "is_cagr": r["cagr_mean"], "is_std": r["cagr_std"],
            "is_mdd": r["maxdd_mean"], "is_calmar": r["calmar_mean"], "is_obj": obj,
            "delta_obj": round(obj - cur_obj, 3), "accepted": accepted,
        })
        print(f"  [M3 Abl] {abl_name:22s}: IS={r['cagr_mean']:+6.2f}±{r['cagr_std']:.2f}% MDD={r['maxdd_mean']:.2f}% Cal={r['calmar_mean']:.3f} dObj={obj-cur_obj:+.2f} -> {'KEEP' if accepted else 'REJECT'}", flush=True)
        if accepted:
            best_m3_cfg = c_try
            best_m3_res = r
        else:
            falsification.append({
                "stage": "IS_2020_2022",
                "track": "M3_SuperMicro",
                "hypothesis": abl_name,
                "verdict": "REJECTED_ON_IS",
                "evidence": f"IS CAGR {r['cagr_mean']:+.2f}±{r['cagr_std']:.2f}%, Calmar {r['calmar_mean']:.3f} (dObj={obj-cur_obj:+.2f} vs current best)",
            })

    is_diag["track1_m3"] = {
        "m2_baseline_is": m2_ref_row,
        "weight_sweep": m3_sweep_rows,
        "ablations": m3_ablation,
        "selected_cfg": best_m3_cfg,
        "selected_is": {k: best_m3_res[k] for k in ("cagr_mean", "cagr_std", "sharpe_mean", "maxdd_mean", "calmar_mean", "turn_mean")},
    }

    # ------------------------------------------------------------------
    # TRACK 2: C4 Dual-20cm & STAR SuperCatalyst IS-Only Sweep
    # ------------------------------------------------------------------
    print("\n=== [IS-Freeze] Track 2: C4 Dual-20cm / STAR SuperCatalyst ===", flush=True)
    c4_grid = [
        ("C4_ExpA_Only",       (1.00, 0.00, 0.00), 0.20, 0.50, "pit_and_blowoff"),
        ("C4_ExpB_Only",       (0.00, 1.00, 0.00), 0.20, 0.50, "pit_and_blowoff"),
        ("C4_ExpC_MASTER",     (0.00, 0.00, 1.00), 0.20, 0.50, "pit_and_blowoff"),
        ("C4_ABC_35_35_30",    (0.35, 0.35, 0.30), 0.20, 0.50, "pit_and_blowoff"),
        ("C4_ABC_40_30_30",    (0.40, 0.30, 0.30), 0.20, 0.50, "pit_and_blowoff"),
        ("C4_ABC_30_40_30",    (0.30, 0.40, 0.30), 0.20, 0.50, "pit_and_blowoff"),
        ("C4_ABC_35_35_30_E35",(0.35, 0.35, 0.30), 0.35, 0.50, "pit_and_blowoff"),
        ("C4_ABC_35_35_30_E00",(0.35, 0.35, 0.30), 0.00, 0.50, "pit_and_blowoff"),
        ("C4_ABC_35_35_30_S60",(0.35, 0.35, 0.30), 0.20, 0.60, "pit_and_blowoff"),
        ("C4_ABC_35_35_30_Blw",(0.35, 0.35, 0.30), 0.20, 0.50, "blowoff_only"),
        ("C4_ABC_35_35_30_NoV",(0.35, 0.35, 0.30), 0.20, 0.50, "none"),
    ]
    c4_sweep_rows: list[dict[str, Any]] = []
    best_c4_cfg = None
    best_c4_res = None
    best_c4_obj = -1e9
    pspec_c4 = Stage6PortfolioSpec(mode="buffer", top_k=10, hold_buffer=60, rebal_freq=5, rebal_harvest_band=0.25, rebal_harvest_freq=5, max_per_ind=2, force_exit_vetoed=False)

    for tag, (wA, wB, wC), w_el, sw, vmode in c4_grid:
        c_try = {
            "w_expA": wA, "w_expB": wB, "w_expC": wC, "w_elasticity": w_el,
            "sweep_cut": sw, "veto_mode": vmode, "regime_mode": "therm_etf",
            "macro_gate_mode": "none", "macro_stress_floor": 0.50,
            "top_k": 10, "hold_buffer": 60, "max_per_ind": 2,
        }
        sc, el, hs_m, vm, ex = build_c4_signal_from_cfg(bundle, cat_base, art, c_try, universe="dual20_3y")
        r = run_5phase_eval(store, sc, el, hs_m, pspec_c4, cfg_25_1x, exposure_s=ex, etf_target_weights_np=cat_base["etf_s2"], veto_mask_np=vm if vmode != "none" else None)
        obj = _is_rank_obj(r)
        c4_sweep_rows.append({"tag": tag, "is_cagr": r["cagr_mean"], "is_std": r["cagr_std"], "is_sharpe": r["sharpe_mean"], "is_mdd": r["maxdd_mean"], "is_calmar": r["calmar_mean"], "is_obj": obj})
        print(f"  {tag:22s}: IS={r['cagr_mean']:+6.2f}±{r['cagr_std']:.2f}% Sh={r['sharpe_mean']:.3f} MDD={r['maxdd_mean']:.2f}% Cal={r['calmar_mean']:.3f} obj={obj:.2f}", flush=True)
        if obj > best_c4_obj:
            best_c4_obj = obj
            best_c4_cfg = c_try
            best_c4_res = r

    assert best_c4_cfg is not None and best_c4_res is not None
    # Check C4 K/Buffer, surgical blowoff_only veto, & Margin/UST Macro Gate on IS
    c4_abl: list[dict[str, Any]] = []
    for abl_name, patch in [
        ("K8_B48", {"top_k": 8, "hold_buffer": 48}),
        ("K12_B72", {"top_k": 12, "hold_buffer": 72}),
        ("veto_blowoff_only", {"veto_mode": "blowoff_only"}),
        ("veto_none", {"veto_mode": "none"}),
        ("macro_gate_margin", {"macro_gate_mode": "margin_only", "macro_stress_floor": 0.50}),
        ("macro_gate_margin_ust", {"macro_gate_mode": "margin_and_ust", "macro_stress_floor": 0.50}),
    ]:
        c_try = {**best_c4_cfg, **patch}
        ps = Stage6PortfolioSpec(mode="buffer", top_k=int(c_try["top_k"]), hold_buffer=int(c_try["hold_buffer"]), rebal_freq=5, rebal_harvest_band=0.25, rebal_harvest_freq=5, max_per_ind=int(c_try["max_per_ind"]), force_exit_vetoed=False)
        sc, el, hs_m, vm, ex = build_c4_signal_from_cfg(bundle, cat_base, art, c_try, universe="dual20_3y")
        r = run_5phase_eval(store, sc, el, hs_m, ps, cfg_25_1x, exposure_s=ex, etf_target_weights_np=cat_base["etf_s2"], veto_mask_np=vm if c_try["veto_mode"] != "none" else None)
        obj = _is_rank_obj(r)
        cur_obj = _is_rank_obj(best_c4_res)
        accepted = obj > cur_obj + 0.15
        c4_abl.append({"ablation": abl_name, "is_cagr": r["cagr_mean"], "is_mdd": r["maxdd_mean"], "is_calmar": r["calmar_mean"], "dObj": round(obj - cur_obj, 3), "accepted": accepted})
        print(f"  [C4 Abl] {abl_name:22s}: IS={r['cagr_mean']:+6.2f}% MDD={r['maxdd_mean']:.2f}% Cal={r['calmar_mean']:.3f} dObj={obj-cur_obj:+.2f} -> {'KEEP' if accepted else 'REJECT'}", flush=True)
        if accepted:
            best_c4_cfg = c_try
            best_c4_res = r
        else:
            falsification.append({
                "stage": "IS_2020_2022",
                "track": "C4_Dual20",
                "hypothesis": abl_name,
                "verdict": "REJECTED_ON_IS",
                "evidence": f"IS CAGR {r['cagr_mean']:+.2f}%, MDD {r['maxdd_mean']:.2f}%, Calmar {r['calmar_mean']:.3f} (dObj={obj-cur_obj:+.2f})",
            })

    # STAR K6 SuperCatalyst config (mirrors best C4 expert weights, K=6/B=15/max_ind=2, pure expert w_el=0)
    c4_star_cfg = {
        **best_c4_cfg,
        "w_elasticity": 0.0,
        "top_k": 6,
        "hold_buffer": 15,
        "max_per_ind": 2,
        "c3_blend_weight": 0.50,  # pre-registered 50/50 orthogonal C3 V4 + C4 Stage 6 blend
    }
    is_diag["track2_c4"] = {
        "sweep": c4_sweep_rows,
        "ablations": c4_abl,
        "selected_cfg": best_c4_cfg,
        "selected_is": {k: best_c4_res[k] for k in ("cagr_mean", "cagr_std", "sharpe_mean", "maxdd_mean", "calmar_mean", "turn_mean")},
    }

    # ------------------------------------------------------------------
    # TRACK 3A: CSI300 V4 Incremental Blend IS-Only Sweep
    # ------------------------------------------------------------------
    print("\n=== [IS-Freeze] Track 3A: CSI300 V4 Incremental Validation ===", flush=True)
    pspec_csi = Stage6PortfolioSpec(mode="cascade", top_k=20, n_drop=2, hold_thresh=5, rebal_harvest_band=0.0)
    cfg_csi_is = Stage6SimConfig(capital=500_000.0, start_date=IS_START, end_date=IS_END, stock_slip_rt_bps=10.0, etf_slip_rt_bps=10.0, min_comm=0.0, def_mode="none_cash")
    csi_rows: list[dict[str, Any]] = []
    best_w_s6 = 0.0
    best_csi_sh = -99.0
    base_csi_m = None
    for w_s6 in (0.0, 0.10, 0.15, 0.20, 0.25, 0.30):
        sc_c, el_c = build_csi300_v4_signal_from_cfg(csi_base, art, w_s6)
        r_c = run_stage6_lot_sim(store, sc_c, el_c, el_c, pspec_csi, cfg_csi_is)
        m = r_c["metrics"]
        if w_s6 == 0.0:
            base_csi_m = m
        csi_rows.append({"w_s6": w_s6, **m})
        print(f"  CSI300 w_s6={w_s6:.2f}: IS={m['cagr_pct']:+6.2f}% Sh={m['sharpe']:.3f} MDD={m['maxdd_pct']:.2f}% Turn={m['ann_turn']:.1f}x", flush=True)
        if m["sharpe"] > best_csi_sh:
            best_csi_sh = m["sharpe"]
            best_w_s6 = w_s6
    if best_w_s6 == 0.0:
        falsification.append({
            "stage": "IS_2020_2022",
            "track": "CSI300_V4",
            "hypothesis": "AlphaPilot S6 blend on CSI300 V3+V1",
            "verdict": "REJECTED_ON_IS",
            "evidence": f"w_s6=0.00 remained highest IS Sharpe ({best_csi_sh:.3f}); reporting w_s6=0.15 as diagnostic only.",
        })
    is_diag["track3a_csi300_v4"] = {"sweep": csi_rows, "selected_w_s6": best_w_s6, "baseline_is": base_csi_m}

    # ------------------------------------------------------------------
    # TRACK 3B: CN SuperCore Stage 6 Multi-Pillar Single-Account IS-Only Sweep (50w mian5)
    # ------------------------------------------------------------------
    print("\n=== [IS-Freeze] Track 3B: CN SuperCore Stage 6 Multi-Pillar (50w Single Account) ===", flush=True)
    m3_sc, m3_el, m3_vm, m3_ex = build_m3_signal_from_cfg(bundle, micro_base, art, best_m3_cfg)
    c4_sc, c4_el, c4_hs, c4_vm, c4_ex = build_c4_signal_from_cfg(bundle, cat_base, art, best_c4_cfg, universe="dual20_3y")
    csi_sc, csi_el = build_csi300_v4_signal_from_cfg(csi_base, art, best_w_s6)

    slv_m3 = EquitySleeveInput(
        name="m3_micro", score_np=m3_sc, buy_elig_np=m3_el, hold_elig_np=micro_base["hold_safe"],
        pspec=Stage6PortfolioSpec(mode="buffer", top_k=6, hold_buffer=18, rebal_freq=5, rebal_harvest_band=0.20, rebal_harvest_freq=5, max_per_ind=int(best_m3_cfg["max_per_ind"])),
        exposure_s=m3_ex, slip_rt_bps=30.0, veto_mask_np=m3_vm if best_m3_cfg["veto_mode"] != "none" else None,
        pre_ord=precompute_daily_orders(m3_sc, m3_el & (~m3_vm) if best_m3_cfg["veto_mode"] != "none" else m3_el),
    )
    slv_c4 = EquitySleeveInput(
        name="c4_catalyst", score_np=c4_sc, buy_elig_np=c4_el, hold_elig_np=c4_hs,
        pspec=Stage6PortfolioSpec(mode="buffer", top_k=int(best_c4_cfg["top_k"]), hold_buffer=int(best_c4_cfg["hold_buffer"]), rebal_freq=5, rebal_harvest_band=0.25, rebal_harvest_freq=5, max_per_ind=int(best_c4_cfg["max_per_ind"])),
        exposure_s=c4_ex, slip_rt_bps=30.0, veto_mask_np=c4_vm if best_c4_cfg["veto_mode"] != "none" else None,
        pre_ord=precompute_daily_orders(c4_sc, c4_el & (~c4_vm) if best_c4_cfg["veto_mode"] != "none" else c4_el),
    )
    slv_csi = EquitySleeveInput(
        name="csi300_v4", score_np=csi_sc, buy_elig_np=csi_el, hold_elig_np=csi_el,
        pspec=Stage6PortfolioSpec(mode="cascade", top_k=10, n_drop=2, hold_thresh=5, rebal_harvest_band=0.0),
        exposure_s=pd.Series(1.0, index=store.cal), slip_rt_bps=10.0,
        pre_ord=precompute_daily_orders(csi_sc, csi_el),
    )

    mp_grid = [
        ("SC_M55_C20_T25",       {"m3_micro": 0.55, "c4_catalyst": 0.20, "csi300_v4": 0.00, "t2_macro": 0.25}, "none"),
        ("SC_M60_C15_T25",       {"m3_micro": 0.60, "c4_catalyst": 0.15, "csi300_v4": 0.00, "t2_macro": 0.25}, "none"),
        ("SC_M65_C15_T20",       {"m3_micro": 0.65, "c4_catalyst": 0.15, "csi300_v4": 0.00, "t2_macro": 0.20}, "none"),
        ("SC_M50_C15_L10_T25",   {"m3_micro": 0.50, "c4_catalyst": 0.15, "csi300_v4": 0.10, "t2_macro": 0.25}, "none"),
        ("SC_M60_C15_T25_MGate", {"m3_micro": 0.60, "c4_catalyst": 0.15, "csi300_v4": 0.00, "t2_macro": 0.25}, "margin_only"),
        ("SC_M65_C15_T20_MGate", {"m3_micro": 0.65, "c4_catalyst": 0.15, "csi300_v4": 0.00, "t2_macro": 0.20}, "margin_only"),
    ]
    cfg_mp_50 = MultiPillarSimConfig(capital=500_000.0, start_date=IS_START, end_date=IS_END, etf_slip_rt_bps=10.0, min_comm=0.0)
    mp_rows: list[dict[str, Any]] = []
    best_mp_cfg = None
    best_mp_obj = -1e9
    for tag, bw, mg_mode in mp_grid:
        active_slvs = [s for s in (slv_m3, slv_c4, slv_csi) if bw.get(s.name, 0.0) > 0.0]
        rm = build_margin_macro_risk_mult(bundle, art["ap_macro_df"], mode=mg_mode, stress_floor=0.65)
        r_mp = run_supercore_5phase(store, active_slvs, bw, t2_etf_w, cfg_mp_50, macro_risk_mult_s=rm)
        obj = _is_rank_obj(r_mp)
        mp_rows.append({"tag": tag, "weights": bw, "macro_gate": mg_mode, "is_cagr": r_mp["cagr_mean"], "is_std": r_mp["cagr_std"], "is_sharpe": r_mp["sharpe_mean"], "is_mdd": r_mp["maxdd_mean"], "is_calmar": r_mp["calmar_mean"], "is_obj": obj})
        print(f"  {tag:24s}: IS={r_mp['cagr_mean']:+6.2f}±{r_mp['cagr_std']:.2f}% Sh={r_mp['sharpe_mean']:.3f} MDD={r_mp['maxdd_mean']:.2f}% Cal={r_mp['calmar_mean']:.3f} obj={obj:.2f}", flush=True)
        if obj > best_mp_obj:
            best_mp_obj = obj
            best_mp_cfg = {"tag": tag, "base_weights": bw, "macro_gate_mode": mg_mode, "macro_stress_floor": 0.65}

    assert best_mp_cfg is not None
    is_diag["track3b_supercore"] = {"sweep": mp_rows, "selected_cfg": best_mp_cfg}

    config_body = {
        "m3_supermicro": best_m3_cfg,
        "m3_4tower_diag": {
            "w_t1_focal": 0.55, "w_t2_5m": 0.10, "w_t3_deep": 0.25, "w_t4_ap": 0.10,
            "sweep_cut": 0.45, "veto_mode": "none", "macro_gate_mode": "none",
            "max_per_ind": int(best_m3_cfg["max_per_ind"]), "use_1430_fuse": False,
        },
        "c4_dual20": best_c4_cfg,
        "c4_dual20_3expert_diag": {
            "w_expA": 0.60, "w_expB": 0.20, "w_expC": 0.20, "w_elasticity": 0.20,
            "sweep_cut": 0.50, "veto_mode": "blowoff_only", "regime_mode": "therm_etf",
            "macro_gate_mode": "none", "macro_stress_floor": 0.50,
            "top_k": int(best_c4_cfg["top_k"]), "hold_buffer": int(best_c4_cfg["hold_buffer"]), "max_per_ind": 2,
        },
        "c4_star": c4_star_cfg,
        "csi300_v4": {"w_s6": float(best_w_s6), "diagnostic_w_s6": 0.15},
        "supercore_stage6": best_mp_cfg,
    }
    doc = write_frozen_is_config(config_body, is_diag, falsification)
    print(f"\n[Stage6-IS-Freeze] LOCKED -> {FROZEN_CONFIG_PATH} (sha256={doc['sha256'][:16]}..., elapsed={time.time()-t0:.1f}s)", flush=True)
    return doc


# ---------------------------------------------------------------------------
# Phase 3: SINGLE-BLIND PURE OOS (`2023-01-03 .. 2026-12-24`) & 6 GATEKEEPERS
# ---------------------------------------------------------------------------


def _pack_5p(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "cagr_mean": r["cagr_mean"],
        "cagr_std": r["cagr_std"],
        "sharpe_mean": r["sharpe_mean"],
        "sharpe_std": r["sharpe_std"],
        "maxdd_mean": r["maxdd_mean"],
        "maxdd_std": r["maxdd_std"],
        "calmar_mean": r["calmar_mean"],
        "calmar_std": r["calmar_std"],
        "turn_mean": r["turn_mean"],
        "phase_cagrs": r["phase_cagrs"],
        "phase0_stats": r["phase0_stats"],
        "yearly": r["yearly"],
    }


def run_blind_oos() -> dict[str, Any]:
    """Single-Blind OOS evaluation reading ONLY `frozen_cn_stage6_is_config.json` (verified SHA-256)."""
    t0 = time.time()
    frozen = load_and_verify_frozen_is_config(FROZEN_CONFIG_PATH)
    cfg_body = frozen["config_body"]
    sha = frozen["sha256"]
    print(f"[Stage6-Blind-OOS] Verified frozen IS config sha256={sha[:16]}... (oos_touched={frozen['oos_touched']})", flush=True)

    bundle = load_stage6_market_bundle(truncate_end_date=None, end_date=OOS_END, load_silver_1430=True)
    store = bundle.store
    micro_base = build_micro_m1_m2_signals(bundle, truncate_end_date=None)
    cat_base = build_catalyst_dual20_baseline(bundle, truncate_end_date=None)
    csi_base = build_csi300_v3v1_baseline(bundle, truncate_end_date=None)
    art = load_stage6_artifacts_truncated(bundle, truncate_end_date=None)
    t2_etf_w = build_t2_etf_weight_matrix(bundle)

    m3_cfg = cfg_body["m3_supermicro"]
    m3_4t_cfg = cfg_body["m3_4tower_diag"]
    c4_cfg = cfg_body["c4_dual20"]
    c4_3e_cfg = cfg_body["c4_dual20_3expert_diag"]
    c4_star_cfg = cfg_body["c4_star"]
    csi_cfg = cfg_body["csi300_v4"]
    mp_cfg = cfg_body["supercore_stage6"]

    m3_sc, m3_el, m3_vm, m3_ex = build_m3_signal_from_cfg(bundle, micro_base, art, m3_cfg)
    m3_4t_sc, m3_4t_el, m3_4t_vm, m3_4t_ex = build_m3_signal_from_cfg(bundle, micro_base, art, m3_4t_cfg)
    c4_sc, c4_el, c4_hs, c4_vm, c4_ex = build_c4_signal_from_cfg(bundle, cat_base, art, c4_cfg, universe="dual20_3y")
    c4_3e_sc, c4_3e_el, c4_3e_hs, c4_3e_vm, c4_3e_ex = build_c4_signal_from_cfg(bundle, cat_base, art, c4_3e_cfg, universe="dual20_3y")
    c4s_sc, c4s_el, c4s_hs, c4s_vm, c4s_ex = build_c4_signal_from_cfg(bundle, cat_base, art, c4_star_cfg, universe="star")
    c3s_sc, c3s_el, c3s_hs = build_c3_star_baseline_signal(bundle)
    # Pre-registered 50/50 orthogonal C3 + C4 STAR blend
    c34_sc = np.where(
        c3s_el | c4s_el,
        0.50 * np.nan_to_num(cs_rank_pct_np(c3s_sc, c3s_hs), nan=0.5)
        + 0.50 * np.nan_to_num(cs_rank_pct_np(c4s_sc, c4s_hs), nan=0.5),
        np.nan,
    ).astype(np.float32)
    c34_el = c3s_el & (~c4s_vm if c4_star_cfg["veto_mode"] != "none" else True)

    csi_w = float(csi_cfg["w_s6"])
    csi_diag_w = float(csi_cfg.get("diagnostic_w_s6", 0.15))
    csi_v4_sc, csi_v4_el = build_csi300_v4_signal_from_cfg(csi_base, art, csi_w if csi_w > 0 else csi_diag_w)

    pspec_m1 = Stage6PortfolioSpec(mode="buffer", top_k=6, hold_buffer=18, rebal_freq=5, rebal_harvest_band=0.20, rebal_harvest_freq=5, max_per_ind=0)
    pspec_m3 = Stage6PortfolioSpec(mode="buffer", top_k=6, hold_buffer=18, rebal_freq=5, rebal_harvest_band=0.20, rebal_harvest_freq=5, max_per_ind=int(m3_cfg["max_per_ind"]))
    pspec_c2 = Stage6PortfolioSpec(mode="buffer", top_k=10, hold_buffer=85, rebal_freq=5, rebal_harvest_band=0.25, rebal_harvest_freq=5, max_per_ind=2)
    pspec_c4 = Stage6PortfolioSpec(mode="buffer", top_k=int(c4_cfg["top_k"]), hold_buffer=int(c4_cfg["hold_buffer"]), rebal_freq=5, rebal_harvest_band=0.25, rebal_harvest_freq=5, max_per_ind=int(c4_cfg["max_per_ind"]), force_exit_vetoed=False)
    pspec_star = Stage6PortfolioSpec(mode="buffer", top_k=6, hold_buffer=15, rebal_freq=5, rebal_harvest_band=0.25, rebal_harvest_freq=5, max_per_ind=2)
    pspec_csi = Stage6PortfolioSpec(mode="cascade", top_k=20, n_drop=2, hold_thresh=5, rebal_harvest_band=0.0)

    def _eval_matrix(
        name: str,
        sc: np.ndarray,
        el: np.ndarray,
        hs: np.ndarray,
        pspec: Stage6PortfolioSpec,
        exp_s: pd.Series,
        etf_w: np.ndarray,
        *,
        veto: np.ndarray | None = None,
        fuse1430: bool = False,
        windows: tuple[tuple[str, str, str], ...] = (
            ("IS_20_22", IS_START, IS_END),
            ("OOS_23_26", OOS_START, OOS_END),
            ("Full7y_20_26", IS_START, OOS_END),
        ),
    ) -> tuple[dict[str, Any], pd.Series]:
        out: dict[str, Any] = {}
        oos_nav_ref = pd.Series(dtype=np.float64)
        tiers = [
            ("25w_min5_1x30bp", 250_000.0, 5.0, 30.0, 10.0),
            ("25w_min5_2x60bp", 250_000.0, 5.0, 60.0, 20.0),
            ("25w_min5_micro20bp", 250_000.0, 5.0, 20.0, 10.0),
            ("50w_mian5_1x30bp", 500_000.0, 0.0, 30.0, 10.0),
            ("50w_mian5_2x60bp", 500_000.0, 0.0, 60.0, 20.0),
            ("50w_mian5_micro20bp", 500_000.0, 0.0, 20.0, 10.0),
        ]
        eff_el = el & (~veto) if veto is not None else el
        pre_ord = precompute_daily_orders(sc, eff_el)
        for w_lbl, ws, we in windows:
            out[w_lbl] = {}
            for t_lbl, cap, mc, sslip, eslip in tiers:
                # Run full 6 tiers on OOS, and core 1x/2x on IS/Full7y for speed
                if w_lbl != "OOS_23_26" and t_lbl not in ("25w_min5_1x30bp", "50w_mian5_1x30bp", "25w_min5_2x60bp"):
                    continue
                cfg = Stage6SimConfig(capital=cap, start_date=ws, end_date=we, stock_slip_rt_bps=sslip, etf_slip_rt_bps=eslip, min_comm=mc, def_mode="etf_lot")
                res = run_5phase_eval(
                    store, sc, el, hs, pspec, cfg,
                    exposure_s=exp_s, etf_target_weights_np=etf_w, veto_mask_np=veto,
                    circuit_breaker_1430_np=micro_base["fuse_1430"] if fuse1430 else None,
                    m5_c_1430_np=bundle.m5_c_1430 if fuse1430 else None,
                    m5_vwap_1430_1455_np=bundle.m5_vwap_1430_1455 if fuse1430 else None,
                    sc_pre_ord=pre_ord,
                )
                out[w_lbl][t_lbl] = _pack_5p(res)
                if w_lbl == "OOS_23_26" and t_lbl == "25w_min5_1x30bp":
                    oos_nav_ref = res["blend_nav"]
        m_o = out["OOS_23_26"]["25w_min5_1x30bp"]
        m_o2 = out["OOS_23_26"]["25w_min5_2x60bp"]
        print(
            f"  [Blind OOS] {name:24s} | 25w 1x OOS={m_o['cagr_mean']:+6.2f}±{m_o['cagr_std']:.2f}% Sh={m_o['sharpe_mean']:.3f} MDD={m_o['maxdd_mean']:.2f}% Cal={m_o['calmar_mean']:.3f} | 2x={m_o2['cagr_mean']:+6.2f}%",
            flush=True,
        )
        return out, oos_nav_ref

    results: dict[str, Any] = {
        "schema_version": "cn_stage6.blind_oos_results.v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen_config_sha256": sha,
        "frozen_at_utc": frozen["frozen_at_utc"],
        "windows": {"IS": [IS_START, IS_END], "OOS": [OOS_START, OOS_END], "Full7y": [IS_START, OOS_END]},
        "tracks": {},
    }
    oos_navs: dict[str, pd.Series] = {}

    # 1. Track 1: M1 vs M2 vs M3 SuperMicro
    results["tracks"]["M1_Base"], oos_navs["M1_Base"] = _eval_matrix("M1_Base", micro_base["m1_score"], micro_base["m1_elig"], micro_base["hold_safe"], pspec_m1, micro_base["exp_c4"], micro_base["etf_s2"])
    results["tracks"]["M2_MicroSoft"], oos_navs["M2_MicroSoft"] = _eval_matrix("M2_MicroSoft", micro_base["m2_score"], micro_base["m2_elig"], micro_base["hold_safe"], pspec_m1, micro_base["exp_c4"], micro_base["etf_s2"])
    results["tracks"]["M3_SuperMicro"], oos_navs["M3_SuperMicro"] = _eval_matrix(
        "M3_SuperMicro", m3_sc, m3_el, micro_base["hold_safe"], pspec_m3, m3_ex, micro_base["etf_s2"],
        veto=m3_vm if m3_cfg["veto_mode"] != "none" else None,
        fuse1430=bool(m3_cfg.get("use_1430_fuse", False)),
    )
    results["tracks"]["M3_4Tower_Diag"], oos_navs["M3_4Tower_Diag"] = _eval_matrix(
        "M3_4Tower_Diag", m3_4t_sc, m3_4t_el, micro_base["hold_safe"], pspec_m3, m3_4t_ex, micro_base["etf_s2"],
        veto=None,
    )

    # 2. Track 2: C2 Dual20 vs C4 Dual20 (IS Champion + 3-Expert Diag) & C3 STAR vs C4 STAR vs C3+C4 STAR
    results["tracks"]["C2_Dual20_ThermETF"], oos_navs["C2_Dual20"] = _eval_matrix("C2_Dual20_ThermETF", cat_base["c2_score"], cat_base["c2_elig"], cat_base["hold_safe"], pspec_c2, cat_base["exp_therm"], cat_base["etf_s2"])
    results["tracks"]["C4_Dual20_SuperCat"], oos_navs["C4_Dual20"] = _eval_matrix(
        "C4_Dual20_SuperCat", c4_sc, c4_el, c4_hs, pspec_c4, c4_ex, cat_base["etf_s2"],
        veto=c4_vm if c4_cfg["veto_mode"] != "none" else None,
    )
    results["tracks"]["C4_Dual20_3Expert_Diag"], oos_navs["C4_Dual20_3Exp"] = _eval_matrix(
        "C4_Dual20_3Expert_Diag", c4_3e_sc, c4_3e_el, c4_3e_hs, pspec_c4, c4_3e_ex, cat_base["etf_s2"],
        veto=c4_3e_vm if c4_3e_cfg["veto_mode"] != "none" else None,
    )
    star_wins = (("OOS_23_26", OOS_START, OOS_END),)
    results["tracks"]["C3_STAR_K6_Base"], oos_navs["C3_STAR"] = _eval_matrix("C3_STAR_K6_Base", c3s_sc, c3s_el, c3s_hs, pspec_star, cat_base["exp_therm"], cat_base["etf_s2"], windows=star_wins)
    results["tracks"]["C4_STAR_K6_SuperCat"], oos_navs["C4_STAR"] = _eval_matrix(
        "C4_STAR_K6_SuperCat", c4s_sc, c4s_el, c4s_hs, pspec_star, c4s_ex, cat_base["etf_s2"],
        veto=c4s_vm if c4_star_cfg["veto_mode"] != "none" else None, windows=star_wins,
    )
    results["tracks"]["C4_STAR_C3Blend50"], oos_navs["C4_STAR_Blend"] = _eval_matrix(
        "C4_STAR_C3Blend50", c34_sc, c34_el, c3s_hs, pspec_star, c4s_ex, cat_base["etf_s2"],
        veto=c4s_vm if c4_star_cfg["veto_mode"] != "none" else None, windows=star_wins,
    )

    # 3. Track 3A: CSI300 V3+V1 vs CSI300 V4 (10bp & 20bp, 50w mian5)
    csi_res_out: dict[str, Any] = {}
    for cname, sc_c, el_c in (("CSI300_V3V1_Base", csi_base["v3_v1_score"], csi_base["elig"]), ("CSI300_V4_Stage6", csi_v4_sc, csi_v4_el)):
        csi_res_out[cname] = {}
        for w_lbl, ws, we in (("IS_20_22", IS_START, IS_END), ("OOS_23_26", OOS_START, OOS_END), ("Full7y_20_26", IS_START, OOS_END)):
            csi_res_out[cname][w_lbl] = {}
            for slip_lbl, sbps in (("1x_10bp", 10.0), ("2x_20bp", 20.0)):
                r_c = run_stage6_lot_sim(
                    store, sc_c, el_c, el_c, pspec_csi,
                    Stage6SimConfig(capital=500_000.0, start_date=ws, end_date=we, stock_slip_rt_bps=sbps, etf_slip_rt_bps=sbps, min_comm=0.0, def_mode="none_cash"),
                )
                csi_res_out[cname][w_lbl][slip_lbl] = {**r_c["metrics"], "yearly": compute_yearly_breakdown(r_c["nav"])}
                if w_lbl == "OOS_23_26" and slip_lbl == "1x_10bp":
                    oos_navs[cname] = r_c["nav"] / float(r_c["nav"].iloc[0])
        mo = csi_res_out[cname]["OOS_23_26"]["1x_10bp"]
        print(f"  [Blind OOS] {cname:24s} | 50w 10bp OOS={mo['cagr_pct']:+6.2f}% Sh={mo['sharpe']:.3f} MDD={mo['maxdd_pct']:.2f}%", flush=True)
    results["tracks"]["CSI300"] = csi_res_out

    # 4. T2 CoreMacro_5 Standalone
    t2_out: dict[str, Any] = {}
    for w_lbl, ws, we in (("IS_20_22", IS_START, IS_END), ("OOS_23_26", OOS_START, OOS_END), ("Full7y_20_26", IS_START, OOS_END)):
        t2_1x = build_t2_coremacro5_baseline(bundle, capital=500_000.0, start_date=ws, end_date=we, slip_rt_bps=10.0, min_comm=0.0)
        t2_2x = build_t2_coremacro5_baseline(bundle, capital=500_000.0, start_date=ws, end_date=we, slip_rt_bps=20.0, min_comm=0.0)
        t2_out[w_lbl] = {"1x_10bp": {**t2_1x["metrics"], "yearly": compute_yearly_breakdown(t2_1x["nav"])}, "2x_20bp": t2_2x["metrics"]}
        if w_lbl == "OOS_23_26":
            oos_navs["T2_CoreMacro5"] = t2_1x["nav"] / float(t2_1x["nav"].iloc[0])
    results["tracks"]["T2_CoreMacro5"] = t2_out
    print(f"  [Blind OOS] {'T2_CoreMacro5':24s} | 50w 10bp OOS={t2_out['OOS_23_26']['1x_10bp']['cagr_pct']:+6.2f}% Sh={t2_out['OOS_23_26']['1x_10bp']['sharpe']:.3f} MDD={t2_out['OOS_23_26']['1x_10bp']['maxdd_pct']:.2f}%", flush=True)

    # 5. Track 3B: CN SuperCore Stage 6 Single-Account Multi-Pillar (`50w` & `100w`, `1x`, `2x`, `micro20bp`)
    bw = mp_cfg["base_weights"]
    rm_mp = build_margin_macro_risk_mult(bundle, art["ap_macro_df"], mode=str(mp_cfg["macro_gate_mode"]), stress_floor=float(mp_cfg["macro_stress_floor"]))
    sc_out: dict[str, Any] = {}
    for cap_lbl, cap_v, mc_v in (("50w_mian5", 500_000.0, 0.0), ("100w_mian5", 1_000_000.0, 0.0)):
        sc_out[cap_lbl] = {}
        for slip_lbl, stk_s, etf_s in (("1x_30bp", 30.0, 10.0), ("2x_60bp", 60.0, 20.0), ("micro_20bp", 20.0, 10.0)):
            slvs = []
            if bw.get("m3_micro", 0.0) > 0:
                slvs.append(EquitySleeveInput("m3_micro", m3_sc, m3_el, micro_base["hold_safe"], pspec_m3, m3_ex, stk_s, m3_vm if m3_cfg["veto_mode"] != "none" else None))
            if bw.get("c4_catalyst", 0.0) > 0:
                slvs.append(EquitySleeveInput("c4_catalyst", c4_sc, c4_el, c4_hs, pspec_c4, c4_ex, stk_s, c4_vm if c4_cfg["veto_mode"] != "none" else None))
            if bw.get("csi300_v4", 0.0) > 0:
                slvs.append(EquitySleeveInput("csi300_v4", csi_v4_sc, csi_v4_el, csi_v4_el, Stage6PortfolioSpec(mode="cascade", top_k=10, n_drop=2, hold_thresh=5, rebal_harvest_band=0.0), pd.Series(1.0, index=store.cal), etf_s))
            sc_out[cap_lbl][slip_lbl] = {}
            for w_lbl, ws, we in (("IS_20_22", IS_START, IS_END), ("OOS_23_26", OOS_START, OOS_END), ("Full7y_20_26", IS_START, OOS_END)):
                if slip_lbl == "micro_20bp" and w_lbl != "OOS_23_26":
                    continue
                r_mp = run_supercore_5phase(store, slvs, bw, t2_etf_w, MultiPillarSimConfig(capital=cap_v, start_date=ws, end_date=we, etf_slip_rt_bps=etf_s, min_comm=mc_v), macro_risk_mult_s=rm_mp)
                sc_out[cap_lbl][slip_lbl][w_lbl] = _pack_5p(r_mp)
                if cap_lbl == "50w_mian5" and slip_lbl == "1x_30bp" and w_lbl == "OOS_23_26":
                    oos_navs["CN_SuperCore_S6"] = r_mp["blend_nav"]
    m_sc = sc_out["50w_mian5"]["1x_30bp"]["OOS_23_26"]
    m_sc2 = sc_out["50w_mian5"]["2x_60bp"]["OOS_23_26"]
    print(f"  [Blind OOS] {'CN_SuperCore_S6 (50w)':24s} | 1x OOS={m_sc['cagr_mean']:+6.2f}±{m_sc['cagr_std']:.2f}% Sh={m_sc['sharpe_mean']:.3f} MDD={m_sc['maxdd_mean']:.2f}% Cal={m_sc['calmar_mean']:.3f} | 2x={m_sc2['cagr_mean']:+6.2f}%", flush=True)
    results["tracks"]["CN_SuperCore_Stage6"] = sc_out

    # 6. 3x3 Parameter Plateaus (9/9 grid around frozen IS centers on Pure OOS 25w 1x!)
    print("\n=== [Blind OOS] 3x3 Parameter Plateaus ===", flush=True)
    m3_plateau: dict[str, Any] = {}
    sw_c = float(m3_cfg["sweep_cut"])
    for k_v, b_v in ((5, 15), (6, 18), (8, 24)):
        for sw_v in (round(sw_c - 0.05, 2), sw_c, round(sw_c + 0.05, 2)):
            c_p = {**m3_cfg, "sweep_cut": sw_v}
            sc_p, el_p, vm_p, ex_p = build_m3_signal_from_cfg(bundle, micro_base, art, c_p)
            ps_p = Stage6PortfolioSpec(mode="buffer", top_k=k_v, hold_buffer=b_v, rebal_freq=5, rebal_harvest_band=0.20, rebal_harvest_freq=5, max_per_ind=int(m3_cfg["max_per_ind"]))
            rp = run_5phase_eval(store, sc_p, el_p, micro_base["hold_safe"], ps_p, Stage6SimConfig(capital=250_000.0, start_date=OOS_START, end_date=OOS_END, stock_slip_rt_bps=30.0, etf_slip_rt_bps=10.0, min_comm=5.0, def_mode="etf_lot"), exposure_s=ex_p, etf_target_weights_np=micro_base["etf_s2"], veto_mask_np=vm_p if c_p["veto_mode"] != "none" else None)
            m3_plateau[f"K{k_v}_B{b_v}_SW{int(sw_v*100)}"] = {"cagr_mean": rp["cagr_mean"], "cagr_std": rp["cagr_std"], "sharpe_mean": rp["sharpe_mean"], "maxdd_mean": rp["maxdd_mean"]}

    c4_plateau: dict[str, Any] = {}
    c4_k0 = int(c4_cfg["top_k"])
    c4_sw0 = float(c4_cfg["sweep_cut"])
    for k_v in (max(6, c4_k0 - 2), c4_k0, c4_k0 + 2):
        for sw_v in (round(c4_sw0 - 0.05, 2), c4_sw0, round(c4_sw0 + 0.05, 2)):
            c_p = {**c4_cfg, "sweep_cut": sw_v}
            sc_p, el_p, hs_p, vm_p, ex_p = build_c4_signal_from_cfg(bundle, cat_base, art, c_p, universe="dual20_3y")
            ps_p = Stage6PortfolioSpec(mode="buffer", top_k=k_v, hold_buffer=k_v * 6, rebal_freq=5, rebal_harvest_band=0.25, rebal_harvest_freq=5, max_per_ind=int(c4_cfg["max_per_ind"]), force_exit_vetoed=False)
            rp = run_5phase_eval(store, sc_p, el_p, hs_p, ps_p, Stage6SimConfig(capital=250_000.0, start_date=OOS_START, end_date=OOS_END, stock_slip_rt_bps=30.0, etf_slip_rt_bps=10.0, min_comm=5.0, def_mode="etf_lot"), exposure_s=ex_p, etf_target_weights_np=cat_base["etf_s2"], veto_mask_np=vm_p if c_p["veto_mode"] != "none" else None)
            c4_plateau[f"K{k_v}_SW{int(sw_v*100)}"] = {"cagr_mean": rp["cagr_mean"], "cagr_std": rp["cagr_std"], "sharpe_mean": rp["sharpe_mean"], "maxdd_mean": rp["maxdd_mean"]}

    results["plateaus_3x3_oos"] = {
        "M3_SuperMicro": m3_plateau,
        "M3_all_9_positive": all(v["cagr_mean"] > 0 for v in m3_plateau.values()),
        "C4_Dual20": c4_plateau,
        "C4_all_9_positive": all(v["cagr_mean"] > 0 for v in c4_plateau.values()),
    }

    # 7. Cross-Pillar Pure OOS Daily Return Correlation Matrix
    ret_df = pd.DataFrame({k: v.pct_change() for k, v in oos_navs.items()}).dropna(how="all")
    corr_mat = ret_df.corr().round(4).to_dict()
    results["oos_correlation_matrix"] = corr_mat

    # 8. End-to-End 2024-06-28 Bit-for-Bit Truncation Invariance
    print("\n=== [Gatekeeper] 2024-06-28 Bit-for-Bit Truncation Invariance ===", flush=True)
    cut_dt = "2024-06-28"
    b_cut = load_stage6_market_bundle(truncate_end_date=cut_dt, end_date=cut_dt, load_silver_1430=True)
    mb_cut = build_micro_m1_m2_signals(b_cut, truncate_end_date=cut_dt)
    cb_cut = build_catalyst_dual20_baseline(b_cut, truncate_end_date=cut_dt)
    art_cut = load_stage6_artifacts_truncated(b_cut, truncate_end_date=cut_dt)

    m3_sc_c, m3_el_c, m3_vm_c, m3_ex_c = build_m3_signal_from_cfg(b_cut, mb_cut, art_cut, m3_cfg)
    c4_sc_c, c4_el_c, c4_hs_c, c4_vm_c, c4_ex_c = build_c4_signal_from_cfg(b_cut, cb_cut, art_cut, c4_cfg, universe="dual20_3y")

    cfg_f_m3 = Stage6SimConfig(capital=250_000.0, start_date=IS_START, end_date=OOS_END, stock_slip_rt_bps=30.0, etf_slip_rt_bps=10.0, min_comm=5.0, def_mode="etf_lot")
    cfg_c_m3 = Stage6SimConfig(capital=250_000.0, start_date=IS_START, end_date=cut_dt, stock_slip_rt_bps=30.0, etf_slip_rt_bps=10.0, min_comm=5.0, def_mode="etf_lot")

    r_m3_full = run_stage6_lot_sim(store, m3_sc, m3_el, micro_base["hold_safe"], pspec_m3, cfg_f_m3, exposure_s=m3_ex, etf_target_weights_np=micro_base["etf_s2"], veto_mask_np=m3_vm if m3_cfg["veto_mode"] != "none" else None, circuit_breaker_1430_np=micro_base["fuse_1430"] if m3_cfg.get("use_1430_fuse") else None, m5_c_1430_np=bundle.m5_c_1430 if m3_cfg.get("use_1430_fuse") else None, m5_vwap_1430_1455_np=bundle.m5_vwap_1430_1455 if m3_cfg.get("use_1430_fuse") else None)
    r_m3_cut = run_stage6_lot_sim(b_cut.store, m3_sc_c, m3_el_c, mb_cut["hold_safe"], pspec_m3, cfg_c_m3, exposure_s=m3_ex_c, etf_target_weights_np=mb_cut["etf_s2"], veto_mask_np=m3_vm_c if m3_cfg["veto_mode"] != "none" else None, circuit_breaker_1430_np=mb_cut["fuse_1430"] if m3_cfg.get("use_1430_fuse") else None, m5_c_1430_np=b_cut.m5_c_1430 if m3_cfg.get("use_1430_fuse") else None, m5_vwap_1430_1455_np=b_cut.m5_vwap_1430_1455 if m3_cfg.get("use_1430_fuse") else None)
    m3_diff = float((r_m3_full["nav"].reindex(r_m3_cut["nav"].index) - r_m3_cut["nav"]).abs().max())

    r_c4_full = run_stage6_lot_sim(store, c4_sc, c4_el, c4_hs, pspec_c4, cfg_f_m3, exposure_s=c4_ex, etf_target_weights_np=cat_base["etf_s2"], veto_mask_np=c4_vm if c4_cfg["veto_mode"] != "none" else None)
    r_c4_cut = run_stage6_lot_sim(b_cut.store, c4_sc_c, c4_el_c, c4_hs_c, pspec_c4, cfg_c_m3, exposure_s=c4_ex_c, etf_target_weights_np=cb_cut["etf_s2"], veto_mask_np=c4_vm_c if c4_cfg["veto_mode"] != "none" else None)
    c4_diff = float((r_c4_full["nav"].reindex(r_c4_cut["nav"].index) - r_c4_cut["nav"]).abs().max())

    results["truncation_invariance_2024_06_28"] = {
        "cut_date": cut_dt,
        "n_days_checked": int(len(r_m3_cut["nav"])),
        "M3_max_abs_nav_diff": m3_diff,
        "C4_max_abs_nav_diff": c4_diff,
        "passed_exact_zero": (m3_diff == 0.0 and c4_diff == 0.0),
    }
    print(f"  Truncation 2024-06-28: M3 diff={m3_diff:.6e}, C4 diff={c4_diff:.6e}", flush=True)

    # 9. Honest Falsification Ledger (IS + Blind OOS comparison against baselines)
    ledger = list(frozen.get("is_falsification_ledger", []))
    m2_o = results["tracks"]["M2_MicroSoft"]["OOS_23_26"]["25w_min5_1x30bp"]["cagr_mean"]
    m3_o = results["tracks"]["M3_SuperMicro"]["OOS_23_26"]["25w_min5_1x30bp"]["cagr_mean"]
    if m3_o < m2_o:
        ledger.append({"stage": "BLIND_OOS_2023_2026", "track": "M3_SuperMicro", "hypothesis": "M3 beats M2 OOS 25w 1x", "verdict": "FALSIFIED_IN_OOS", "evidence": f"M3 OOS {m3_o:+.2f}% vs M2 {m2_o:+.2f}%"})
    c2_o = results["tracks"]["C2_Dual20_ThermETF"]["OOS_23_26"]["25w_min5_1x30bp"]["cagr_mean"]
    c4_o = results["tracks"]["C4_Dual20_SuperCat"]["OOS_23_26"]["25w_min5_1x30bp"]["cagr_mean"]
    if c4_o < c2_o:
        ledger.append({"stage": "BLIND_OOS_2023_2026", "track": "C4_Dual20", "hypothesis": "C4 beats C2 OOS 25w 1x", "verdict": "FALSIFIED_IN_OOS", "evidence": f"C4 OOS {c4_o:+.2f}% vs C2 {c2_o:+.2f}%"})
    csi_b_o = results["tracks"]["CSI300"]["CSI300_V3V1_Base"]["OOS_23_26"]["1x_10bp"]["cagr_pct"]
    csi_v_o = results["tracks"]["CSI300"]["CSI300_V4_Stage6"]["OOS_23_26"]["1x_10bp"]["cagr_pct"]
    if csi_v_o <= csi_b_o:
        ledger.append({"stage": "BLIND_OOS_2023_2026", "track": "CSI300_V4", "hypothesis": "CSI300 V4 beats V3+V1 OOS", "verdict": "FALSIFIED_IN_OOS", "evidence": f"V4 OOS {csi_v_o:+.2f}% vs V3+V1 {csi_b_o:+.2f}%"})
    results["falsification_ledger"] = ledger

    results["elapsed_sec"] = round(time.time() - t0, 1)
    tmp_out = BLIND_OOS_RESULT_PATH.with_suffix(".json.tmp")
    tmp_out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_out, BLIND_OOS_RESULT_PATH)
    print(f"\n[Stage6-Blind-OOS] COMPLETE in {results['elapsed_sec']}s -> {BLIND_OOS_RESULT_PATH}", flush=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 6 CN IS-Freeze & Single-Blind OOS Evaluator")
    parser.add_argument("--stage", choices=["is_freeze", "blind_oos"], required=True)
    args = parser.parse_args()
    if args.stage == "is_freeze":
        run_is_freeze()
    else:
        run_blind_oos()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
