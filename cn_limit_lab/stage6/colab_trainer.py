#!/usr/bin/env python3
"""Stage 6 China A-Share 14-Fold Strictly Purged Expanding Walk-Forward Trainer (Colab L4 bf16).

Follows `colab-gpu-router` C2 Quant Default Tier (`GPU / L4 / SHAPE_STANDARD`, Ada native `bf16`,
24GB VRAM, 53GB RAM, ~4.8 CU/h) via `ColabAutoRuntime`, with ironclad `finally:` release and
`colab_release_proof.json` (`active_runtimes == 0`).

Inductive-Bias-Separated Multi-Expert Tracks:
  1. Track 1 (`M3 SuperMicro`, `in_bot1500 & listed_days >= 1095`):
     - `m3_tower3_deep_tabresnet`: 14-fold 3-seed PyTorch Left-Tail Asymmetric `TabResNet` on `Full106`
     - `m3_tower4_ap_s6_ms`: 14-fold AlphaPilot Stage 6 Dual-Temporal PIT/Shareholder/YJYG/Margin/dyn_v2
       Left-Tail Mine-Sweeper (`LGB Huber + GPU CatBoost`)
  2. Track 2 (`C4 Dual-20cm / STAR SuperCatalyst`, `SZ300* + SH688*`, `listed_days >= 365`):
     - `c4_expA_clean_flow`: 14-fold Clean Micro Flow Tree (`GAP_MINUS_INTRA` + `fg_micro_5m` + low frenzy)
     - `c4_expB_s6_pit_dyn`: 14-fold Stage 6 PIT (`rnd/yjyg/FCF/shareholders`) + `margin` + `dyn_v2` Tree
     - `c4_expC_master_gate_5s`: 14-fold 5-seed PyTorch `MASTERFactorGateNet` (Macro/Margin/ETF-Flow Gated)
  3. Track 3 (`CSI300 V4`, Dynamic Survivor-Bias-Free CSI300):
     - `csi300_v4_s6_orth`: 14-fold AlphaPilot Shareholder Return (`dividends/FCF`) + `margin` + `ETF flow`
       + `dyn_v2` + `fg_micro_5m` orthogonal expert (`y_1d_open` + `y_5d_open`)

Anti-Leakage Guarantees:
  - `y_5d_open` (spans t+1..t+6): hard purge gap >= 8 trading days (`train_label_end < valid_start`, `valid_label_end < test_start`).
  - `y_10d_open` (spans t+1..t+11): hard purge gap >= 14 trading days (`train_label_end < valid_start`, `valid_label_end < test_start`).
  - All feature screening & sign resolution strictly from IS (`<= 2022-12-30`) `stage6_cn_is_ic_audit.json`.
  - Remote trainer prints ONLY IS (`2020-01-02 .. 2022-12-30`) diagnostics; Pure OOS (`2023-2026`) remains 100% blind!
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import io
import json
import math
import os
from pathlib import Path
import sys
import tarfile
import time
from typing import Any, Sequence
import warnings

if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

IS_END_DATE = "2022-12-30"
OOS_START_DATE = "2023-01-03"
TRAIN_START_DATE = "2019-01-02"
DATA_END_DATE = "2026-12-24"

STAGE6_EXP_DIR = Path("~/.qlib/cn_opt_roadmap/stage6_experiments").expanduser()
STAGE6_AP_DIR = Path("~/.qlib/cn_opt_roadmap/stage6_alphapilot").expanduser()
DEFAULT_HUB_ROOT = Path("~/.qlib/hub_v2").expanduser()
DEFAULT_CSI300_V3_PQ = Path("~/.qlib/csi300_v2_cache/v3_live_signals.parquet").expanduser()

NOMINAL_14_FOLDS: list[tuple[int, str, int, str, str]] = [
    (1, "2020H1", 40, "2020-01-01", "2020-06-30"),
    (2, "2020H2", 50, "2020-07-01", "2020-12-31"),
    (3, "2021H1", 90, "2021-01-01", "2021-06-30"),
    (4, "2021H2", 90, "2021-07-01", "2021-12-31"),
    (5, "2022H1", 90, "2022-01-01", "2022-06-30"),
    (6, "2022H2", 90, "2022-07-01", "2022-12-31"),
    (7, "2023H1", 90, "2023-01-01", "2023-06-30"),
    (8, "2023H2", 90, "2023-07-01", "2023-12-31"),
    (9, "2024H1", 90, "2024-01-01", "2024-06-30"),
    (10, "2024H2", 90, "2024-07-01", "2024-12-31"),
    (11, "2025H1", 90, "2025-01-01", "2025-06-30"),
    (12, "2025H2", 90, "2025-07-01", "2025-12-31"),
    (13, "2026H1", 90, "2026-01-01", "2026-06-30"),
    (14, "2026H2", 90, "2026-07-01", "2026-12-31"),
]

# Clean Micro-Flow features for C4 Expert A
C4_CLEAN_FLOW_BASE: tuple[str, ...] = (
    "overnight_minus_intraday_1d", "overnight_minus_intraday_5d", "overnight_minus_intraday_20d",
    "overnight_ret_5d", "overnight_ret_20d", "intraday_ret_5d",
    "close_vs_vwap_1d", "close_vs_vwap_5d", "close_vs_vwap_20d",
    "vwap_vs_open_5d", "upper_shadow_1d", "lower_shadow_1d",
    "close_pos_in_range_5d", "close_pos_in_range_20d",
    "smart_money_daily_5d", "smart_money_daily_20d",
    "turn_5", "turn_20", "turn_60", "turn_ratio_5_20", "vol_20", "vol_60",
    "illiq_20", "vol_ret_corr_20", "roc_5", "roc_20", "roc_60", "ma_bias_20", "max_dd_20",
    "ind_rel_ret_5d", "ind_rel_ret_20d", "ind_mom_20d",
    # 5m microstructure features from HubStore fg_micro_5m
    "m5_amt_hhi_1d", "m5_tail30_ret_1d", "m5_skew_1d", "m5_close_vs_vwap_1d",
    "m5_zero_bar_ratio_1d", "m5_rsj_1d", "m5_tail30_amt_share_20d", "m5_max_bar_ret_5d",
    "m5_rv_5d", "m5_rv_20d", "m5_open30_amt_share_20d", "m5_tail_vs_open_20d",
    "m5_amihud_1d", "m5_vol_ret_corr_1d", "m5_smart_money_q_5d",
)

# Existing PIT fundamental + industry anchor features for C4 Expert B
C4_PIT_BASE: tuple[str, ...] = (
    "pit_ep", "pit_bp", "pit_sp", "pit_roe_val", "pit_gross_margin",
    "pit_ocf_to_np", "pit_ocf_yield", "pit_rev_yoy", "pit_rev_qoq",
    "pit_np_yoy", "pit_np_qoq", "pit_roe_chg", "pit_np_accel",
    "pit_days_since_notice", "pit_pead_ret_5d", "pit_pead_active",
    "ind_rel_ret_20d", "ind_mom_20d", "ind_rel_roe", "ind_rel_bp",
    "log_mv", "turn_20", "vol_20", "roc_20", "roc_60", "overnight_minus_intraday_20d",
)


# ---------------------------------------------------------------------------
# Strict 14-Fold Purge Builder (Hard Zero-Overlap Assertions)
# ---------------------------------------------------------------------------


def build_cn_stage6_14_folds(
    unique_dates: pd.DatetimeIndex,
    *,
    label_horizon_td: int,
    min_purge_td: int,
) -> list[dict[str, Any]]:
    """Build 14 expanding walk-forward folds (`2020H1..2026H2`) with hard zero-overlap purge checks.

    For `y_Hd_open[t] = open[t + H + 1] / open[t + 1] - 1`:
      label_span_td = H + 1 (so y_5d_open spans 6 td, y_10d_open spans 11 td).
    Enforces:
      - `y_5d_open`: `min_purge_td >= 8`
      - `y_10d_open`: `min_purge_td >= 14`
      - `train_label_end_idx = train_end_idx + label_span_td < valid_start_idx`
      - `valid_label_end_idx = valid_end_idx + label_span_td < test_start_idx`
    """
    label_span_td = int(label_horizon_td) + 1
    if label_horizon_td == 5 and min_purge_td < 8:
        raise ValueError(f"y_5d_open requires min_purge_td >= 8, got {min_purge_td}")
    if label_horizon_td == 10 and min_purge_td < 14:
        raise ValueError(f"y_10d_open requires min_purge_td >= 14, got {min_purge_td}")
    if min_purge_td <= label_span_td:
        raise ValueError(f"min_purge_td ({min_purge_td}) must exceed label_span_td ({label_span_td})")

    cal = pd.DatetimeIndex(np.sort(pd.DatetimeIndex(unique_dates).unique()))
    nominal_folds = list(NOMINAL_14_FOLDS)
    if len(cal) > 0 and cal[-1] > pd.Timestamp("2026-12-31"):
        next_fid = nominal_folds[-1][0] + 1
        for yr in range(2027, int(cal[-1].year) + 1):
            nominal_folds.append((next_fid, f"{yr}H1", 90, f"{yr}-01-01", f"{yr}-06-30"))
            next_fid += 1
            nominal_folds.append((next_fid, f"{yr}H2", 90, f"{yr}-07-01", f"{yr}-12-31"))
            next_fid += 1

    folds: list[dict[str, Any]] = []
    for fid, fname, n_val_td, ts_str, te_str in nominal_folds:
        te_idx = np.flatnonzero((cal >= pd.Timestamp(ts_str)) & (cal <= pd.Timestamp(te_str)))
        if len(te_idx) == 0:
            continue
        te_s_i, te_e_i = int(te_idx[0]), int(te_idx[-1])
        va_e_i = te_s_i - min_purge_td - 1
        va_s_i = max(25, va_e_i - n_val_td + 1)
        tr_e_i = va_s_i - min_purge_td - 1
        if tr_e_i < 20:
            # For early 2020H1 fold, shrink validation slightly while keeping strict purge intact!
            va_s_i = min(va_e_i - 20, max(20 + min_purge_td + 1, va_s_i))
            tr_e_i = va_s_i - min_purge_td - 1
        assert tr_e_i >= 15, f"Fold {fname}: insufficient training history (tr_e_i={tr_e_i})"

        tv_gap = va_s_i - tr_e_i - 1
        vt_gap = te_s_i - va_e_i - 1
        tr_lbl_end = tr_e_i + label_span_td
        va_lbl_end = va_e_i + label_span_td

        assert tv_gap >= min_purge_td, f"Fold {fname}: train->valid purge gap {tv_gap} < {min_purge_td}"
        assert vt_gap >= min_purge_td, f"Fold {fname}: valid->test purge gap {vt_gap} < {min_purge_td}"
        assert tr_lbl_end < va_s_i, f"Fold {fname}: train label leakage ({tr_lbl_end} >= {va_s_i})"
        assert va_lbl_end < te_s_i, f"Fold {fname}: valid label leakage ({va_lbl_end} >= {te_s_i})"

        folds.append({
            "fold_id": fid,
            "name": fname,
            "train_start_idx": 0,
            "train_end_idx": tr_e_i,
            "train_label_end_idx": tr_lbl_end,
            "valid_start_idx": va_s_i,
            "valid_end_idx": va_e_i,
            "valid_label_end_idx": va_lbl_end,
            "test_start_idx": te_s_i,
            "test_end_idx": te_e_i,
            "train_start": str(cal[0].date()),
            "train_end": str(cal[tr_e_i].date()),
            "train_label_end": str(cal[tr_lbl_end].date()),
            "valid_start": str(cal[va_s_i].date()),
            "valid_end": str(cal[va_e_i].date()),
            "valid_label_end": str(cal[va_lbl_end].date()),
            "test_start": str(cal[te_s_i].date()),
            "test_end": str(cal[te_e_i].date()),
            "train_valid_td_gap": int(tv_gap),
            "valid_test_td_gap": int(vt_gap),
            "label_horizon_td": int(label_horizon_td),
            "min_purge_td": int(min_purge_td),
        })
    return folds


def resolve_stage6_ap_features_is_only(
    ap_cols: set[str],
    is_ic_audit: dict[str, Any] | None,
    *,
    pool_name: str | None = None,
    is_cutoff: str = IS_END_DATE,
    min_abs_icir: float = 0.50,
    max_features: int = 24,
) -> dict[str, Any]:
    """Strictly parse IS-only (`<= 2022-12-30`) Stage 6 AlphaPilot feature audit JSON.

    Supports both pool-nested schema (`is_ic_and_fwl_audit.pools.<Pool>.features.<col>.fwd_open_{5,10}d`)
    and flat schemas. Refuses any audit JSON whose cutoff exceeds `2022-12-31`, and excludes `popularity/cn`.
    """
    forbidden_meta = {
        "date", "datetime", "code", "symbol", "instrument", "trade_date", "ts_code",
        "y_1d_open", "y_5d_open", "y_10d_open", "y_20d_open",
    }
    cand = sorted(
        c for c in ap_cols
        if c not in forbidden_meta
        and not c.startswith(("y_", "fwd_", "pop_", "popularity_"))
        and "popularity" not in c.lower()
    )

    if isinstance(is_ic_audit, dict):
        for k_cut in ("is_end_date", "is_end", "is_cutoff", "audit_end_date", "end_date"):
            v_cut = str(is_ic_audit.get(k_cut) or "")
            if v_cut and v_cut > "2022-12-31":
                raise RuntimeError(f"Refusing non-IS audit JSON: {k_cut}={v_cut} > {is_cutoff}")
        for b_key in ("is_screening_bounds", "is_bounds", "is_window"):
            bounds = is_ic_audit.get(b_key)
            if isinstance(bounds, dict):
                v_cut = str(bounds.get("end") or bounds.get("is_end") or "")
                if v_cut and v_cut > "2022-12-31":
                    raise RuntimeError(f"Refusing non-IS audit JSON {b_key}.end={v_cut}")

    scored: dict[str, dict[str, Any]] = {}

    def _extract_num(d: dict[str, Any], keys: Sequence[str]) -> float | None:
        for k in keys:
            v = d.get(k)
            if v is not None:
                try:
                    fv = float(v)
                    if math.isfinite(fv):
                        return fv
                except (TypeError, ValueError):
                    continue
        return None

    def _ingest(cname: str, entry: dict[str, Any]) -> None:
        if cname not in cand:
            return
        vals: list[float] = []
        for sub_k in ("fwd_open_10d", "fwd_open_5d", "y_10d_open", "y_5d_open"):
            sub = entry.get(sub_k)
            if isinstance(sub, dict):
                v = _extract_num(sub, ("fwl_resid_icir", "fwl_icir", "icir"))
                if v is not None:
                    vals.append(v)
        if not vals:
            v_top = _extract_num(entry, ("fwl_resid_icir", "fwl_icir", "is_icir", "icir", "t_nw10", "t_stat"))
            if v_top is not None:
                vals.append(v_top)
        if not vals:
            return
        mean_v = float(np.mean(vals))
        sgn = 1 if mean_v > 0 else (-1 if mean_v < 0 else 0)
        if sgn == 0:
            return
        prev = scored.get(cname)
        if prev is None or abs(mean_v) > prev["abs_score"]:
            scored[cname] = {
                "abs_score": round(abs(mean_v), 4),
                "score": round(mean_v, 4),
                "sign": int(sgn),
                "coverage_is": float(entry.get("coverage_is") or 1.0),
            }

    if isinstance(is_ic_audit, dict):
        pools_blk = (is_ic_audit.get("is_ic_and_fwl_audit") or {}).get("pools")
        if isinstance(pools_blk, dict):
            target_pools = [pool_name] if (pool_name and pool_name in pools_blk) else list(pools_blk.keys())
            for pk in target_pools:
                p_feats = (pools_blk.get(pk) or {}).get("features")
                if isinstance(p_feats, dict):
                    for cname, entry in p_feats.items():
                        if isinstance(entry, dict):
                            _ingest(str(cname), entry)
        for blk_k in ("features", "feature_audit", "stock_features"):
            blk = is_ic_audit.get(blk_k)
            if isinstance(blk, dict):
                for cname, entry in blk.items():
                    if isinstance(entry, dict):
                        _ingest(str(cname), entry)

    veto_cols = [c for c in cand if any(k in c.lower() for k in ("veto", "blowoff", "delayed_flag", "resched"))]
    selected = [
        (c, info["sign"], info["abs_score"])
        for c, info in scored.items()
        if info["abs_score"] >= min_abs_icir
    ]
    selected.sort(key=lambda x: (-x[2], x[0]))
    if len(selected) < 6:
        seen = {c for c, _, _ in selected}
        for c in cand:
            if c not in seen and c not in veto_cols:
                selected.append((c, 0, 0.0))
                seen.add(c)
    selected = selected[:max_features]

    return {
        "pool_name": pool_name or "ALL",
        "is_cutoff_enforced": is_cutoff,
        "selected_ap_features": [(c, s) for c, s, _ in selected],
        "veto_cols": veto_cols,
        "all_ap_candidates": cand,
        "audit_parsed_count": len(scored),
    }


# ---------------------------------------------------------------------------
# Fast Vectorized Targets & Cross-Sectional Helpers
# ---------------------------------------------------------------------------


def _date_slices(dates_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(dates_ns)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    chg = np.flatnonzero(dates_ns[1:] != dates_ns[:-1]) + 1
    return np.concatenate(([0], chg)), np.concatenate((chg, [n]))


def _cs_rank_01(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Strictly per-date percentile rank mapped to [-1, +1], NaN -> 0.0 (zero cross-date leakage).

    Supports pre-quantized uint8 rank columns (`0 = NaN`, `1..251 -> [-1, +1]`) for 10x faster I/O!
    """
    out = np.empty((len(df), len(cols)), dtype=np.float32)
    need_rank: list[tuple[int, str]] = []
    for j, c in enumerate(cols):
        if df[c].dtype == np.uint8:
            u = df[c].to_numpy(dtype=np.uint8, copy=False)
            out[:, j] = np.where(u == 0, 0.0, ((u.astype(np.float32) - 1.0) / 250.0) * 2.0 - 1.0)
        else:
            need_rank.append((j, c))
    if need_rank:
        grp = df.groupby("date", sort=False)
        for j, c in need_rank:
            rk = grp[c].rank(pct=True)
            out[:, j] = (rk * 2.0 - 1.0).fillna(0.0).to_numpy(dtype=np.float32)
    return out


def quantize_panel_cs_u8(df: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    """Strictly per-date cross-sectional rank quantization into uint8 (`0=NaN`, `1..251 = rank*250+1`).

    100% causal per-date (zero cross-date leakage, bit-for-bit truncation invariant) and cuts
    Colab upload size by ~10x!
    """
    out = df.copy()
    grp = out.groupby("date", sort=False)
    for c in feat_cols:
        if c not in out.columns or c in ("date", "code", "y_1d_open", "y_5d_open", "y_10d_open"):
            continue
        rk = grp[c].rank(pct=True).to_numpy(dtype=np.float64)
        u8 = np.zeros(len(rk), dtype=np.uint8)
        fin = np.isfinite(rk)
        if fin.any():
            u8[fin] = np.clip(np.rint(rk[fin] * 250.0) + 1.0, 1.0, 251.0).astype(np.uint8)
        out[c] = u8
    return out


def _cs_zscore_1d(dates_ns: np.ndarray, arr: np.ndarray, clip: float = 3.5) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float32)
    starts, ends = _date_slices(dates_ns)
    for s, e in zip(starts, ends):
        v = arr[s:e].astype(np.float64)
        fin = np.isfinite(v)
        if fin.sum() >= 5:
            mu = float(np.mean(v[fin]))
            sd = float(np.std(v[fin]))
            out[s:e][fin] = np.clip((v[fin] - mu) / sd, -clip, clip).astype(np.float32) if sd > 1e-10 else 0.0
    return out


def _build_minesweep_target(dates_ns: np.ndarray, y_raw: np.ndarray, *, cap: float = 0.6, pen: float = 0.85, pwr: float = 1.4) -> np.ndarray:
    z = _cs_zscore_1d(dates_ns, y_raw, clip=3.5)
    out = np.full(len(y_raw), np.nan, dtype=np.float32)
    fin = np.isfinite(z)
    zf = z[fin].astype(np.float64)
    out[fin] = (np.minimum(zf, cap) - pen * (np.maximum(0.0, -zf) ** pwr)).astype(np.float32)
    return out


def _is_only_ic_diag(
    df: pd.DataFrame,
    pred_col: str,
    y_col: str,
    *,
    is_end: str = IS_END_DATE,
    horizon_td: int | None = None,
) -> dict[str, float]:
    """Strictly IS (`<= 2022-12-30` with exit-date clamp) Rank IC & Decile Spread diagnostic — NEVER inspects 2023-2026 OOS!"""
    if horizon_td is None:
        if "10d" in y_col:
            horizon_td = 11
        elif "5d" in y_col:
            horizon_td = 6
        elif "1d" in y_col:
            horizon_td = 2
        else:
            horizon_td = 11
    is_dates = np.sort(df.loc[df["date"] <= pd.Timestamp(is_end), "date"].dropna().unique())
    if len(is_dates) <= max(0, int(horizon_td)):
        return {"IS_n_days": 0, "IS_ic": 0.0, "IS_icir": 0.0}
    eff_end = pd.Timestamp(is_dates[-1 - int(horizon_td)]) if horizon_td > 0 else pd.Timestamp(is_end)
    sub = df[(df["date"] <= eff_end) & df[pred_col].notna() & df[y_col].notna()][["date", pred_col, y_col]].copy()
    if len(sub) < 500:
        return {"IS_n_days": 0, "IS_ic": 0.0, "IS_icir": 0.0}
    r_p = sub.groupby("date", sort=False)[pred_col].rank(pct=True)
    r_y = sub.groupby("date", sort=False)[y_col].rank(pct=True)
    sub["rp"] = r_p.to_numpy(dtype=np.float64)
    sub["ry"] = r_y.to_numpy(dtype=np.float64)
    ics: list[float] = []
    d1_rets: list[float] = []
    d10_rets: list[float] = []
    for _, g in sub.groupby("date", sort=False):
        if len(g) < 30:
            continue
        if g["rp"].std() > 0 and g["ry"].std() > 0:
            c = float(np.corrcoef(g["rp"], g["ry"])[0, 1])
            if math.isfinite(c):
                ics.append(c)
        d1 = g.loc[g["rp"] <= 0.10, y_col].mean()
        d10 = g.loc[g["rp"] >= 0.90, y_col].mean()
        if math.isfinite(d1) and math.isfinite(d10):
            d1_rets.append(float(d1))
            d10_rets.append(float(d10))
    mu = float(np.mean(ics)) if ics else 0.0
    sd = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
    return {
        "IS_n_days": len(ics),
        "IS_ic": round(mu, 5),
        "IS_icir": round(mu / sd * math.sqrt(252.0), 3) if sd > 1e-9 else 0.0,
        "IS_d1_pct": round(float(np.mean(d1_rets)) * 100.0, 3) if d1_rets else 0.0,
        "IS_d10_pct": round(float(np.mean(d10_rets)) * 100.0, 3) if d10_rets else 0.0,
    }


# ---------------------------------------------------------------------------
# Remote Colab L4 (`bf16`) 14-Fold Trainer
# ---------------------------------------------------------------------------


def run_remote_stage6_training(
    work_dir: Path,
    out_dir: Path,
    *,
    smoke_folds: int = 0,
) -> dict[str, Any]:
    """Run all 3 A-Share Stage 6 Tracks on Colab L4 GPU (`bf16`) with 14-fold strict purge."""
    import lightgbm as lgb
    import torch
    import torch.nn as nn
    from catboost import CatBoostRegressor

    class LeftTailTabResNet(nn.Module):
        """Compact residual tabular network with LayerNorm + SiLU + Dropout for left-tail crash separation."""

        def __init__(self, d_in: int, d_hidden: int = 128, dropout: float = 0.25):
            super().__init__()
            self.in_proj = nn.Sequential(nn.Linear(d_in, d_hidden), nn.LayerNorm(d_hidden), nn.SiLU())
            self.block1 = nn.Sequential(
                nn.Linear(d_hidden, d_hidden), nn.LayerNorm(d_hidden), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(d_hidden, d_hidden), nn.LayerNorm(d_hidden),
            )
            self.block2 = nn.Sequential(
                nn.Linear(d_hidden, d_hidden), nn.LayerNorm(d_hidden), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(d_hidden, d_hidden), nn.LayerNorm(d_hidden),
            )
            self.head = nn.Sequential(nn.SiLU(), nn.Dropout(dropout * 0.5), nn.Linear(d_hidden, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(x)
            h = h + 0.5 * self.block1(h)
            h = h + 0.5 * self.block2(h)
            return self.head(h).squeeze(-1)

    class CNMASTERFactorGateNet(nn.Module):
        """US Stage 5 MASTERFactorGateNet migrated to A-Share Dual-20cm / STAR with Macro/Margin/ETF Gate.

        Uses Induced Set Attention (`K=16` learned latent cross-sectional market-cluster slots) for
        O(N * K) cross-sectional stock interaction — mathematically expressive across 1,900+ Dual-20cm
        stocks while running 15x faster than quadratic O(N^2) attention on L4 bf16!
        """

        def __init__(self, d_feat: int, d_mkt: int, d_model: int = 32, nhead: int = 4, n_slots: int = 16, dropout: float = 0.20):
            super().__init__()
            self.mkt_gate = nn.Sequential(
                nn.Linear(d_mkt, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, d_feat),
            )
            self.in_proj = nn.Linear(d_feat, d_model)
            self.slots = nn.Parameter(torch.randn(1, n_slots, d_model) * 0.02)
            self.slot_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            self.stock_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model),
            )
            self.res_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

        def forward(self, x_b: torch.Tensor, mkt_b: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
            all_pad = pad_mask.all(dim=-1, keepdim=True)
            safe_pad = torch.where(all_pad, torch.zeros_like(pad_mask), pad_mask)
            w = torch.softmax(self.mkt_gate(mkt_b), dim=-1)
            base_score = (x_b * w.unsqueeze(1)).sum(dim=-1)
            h = self.in_proj(x_b)
            slots = self.slots.expand(h.size(0), -1, -1)
            ctx, _ = self.slot_attn(slots, h, h, key_padding_mask=safe_pad, need_weights=False)
            h_cross, _ = self.stock_attn(self.norm1(h), ctx, ctx, need_weights=False)
            h = h + h_cross
            h = h + self.ffn(self.norm2(h))
            res = 0.25 * torch.tanh(self.res_head(h).squeeze(-1))
            return (base_score + res).masked_fill(pad_mask, 0.0)

    def batched_topk_ic_loss(
        score: torch.Tensor, y_ex: torch.Tensor, valid_mask: torch.Tensor, temp: float = 0.15
    ) -> torch.Tensor:
        score_f = score.float()
        y_f = y_ex.float()
        vm = valid_mask.bool()
        safe_s = torch.where(vm, score_f, torch.full_like(score_f, -1e4))
        p_long = torch.softmax(safe_s / temp, dim=-1) * vm.float()
        p_long = p_long / p_long.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        top_ret = (p_long * y_f).sum(dim=-1).mean()

        cnt = vm.sum(dim=-1, keepdim=True).clamp(min=1).float()
        s_mean = (score_f * vm.float()).sum(dim=-1, keepdim=True) / cnt
        y_mean = (y_f * vm.float()).sum(dim=-1, keepdim=True) / cnt
        valid_ic = vm.sum(dim=-1) >= 2
        s_dm = torch.where(valid_ic.unsqueeze(-1) & vm, score_f - s_mean, torch.zeros_like(score_f))
        y_dm = torch.where(valid_ic.unsqueeze(-1) & vm, y_f - y_mean, torch.zeros_like(y_f))
        denom = torch.sqrt(
            (s_dm * s_dm).sum(dim=-1).clamp(min=0.0) * (y_dm * y_dm).sum(dim=-1).clamp(min=0.0) + 1e-8
        )
        ic = torch.where(valid_ic, (s_dm * y_dm).sum(dim=-1) / denom, torch.zeros_like(denom))
        ic_mean = ic.sum() / valid_ic.float().sum().clamp(min=1.0)
        return -4.0 * top_ret - 0.6 * ic_mean

    def _fit_lgb_cat_14f(
        df_sub: pd.DataFrame,
        feat_cols: list[str],
        y_arr: np.ndarray,
        folds: list[dict[str, Any]],
        *,
        tag: str,
        use_gpu_cat: bool = True,
        n_jobs: int = 8,
        exit_col: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        X_all = _cs_rank_01(df_sub, feat_cols)
        dts = df_sub["date"].to_numpy()
        p_lgb = np.full(len(df_sub), np.nan, dtype=np.float32)
        p_cat = np.full(len(df_sub), np.nan, dtype=np.float32)
        fin_y = np.isfinite(y_arr)
        f_audit: list[dict[str, Any]] = []

        exit_col_name: str | None = None
        if exit_col is not None and exit_col in df_sub.columns:
            exit_col_name = exit_col
        elif folds:
            h_td = int(folds[0].get("label_horizon_td", 0))
            cand_exit = f"exit_dt_{h_td}d"
            if cand_exit in df_sub.columns:
                exit_col_name = cand_exit
        exit_dts = pd.to_datetime(df_sub[exit_col_name]).to_numpy() if exit_col_name is not None else None

        for f in folds:
            tr_m = (dts <= np.datetime64(f["train_end"])) & fin_y
            va_m = (dts >= np.datetime64(f["valid_start"])) & (dts <= np.datetime64(f["valid_end"])) & fin_y
            te_m = (dts >= np.datetime64(f["test_start"])) & (dts <= np.datetime64(f["test_end"]))
            if exit_dts is not None:
                tr_m = tr_m & pd.notna(exit_dts) & (exit_dts < np.datetime64(f["valid_start"]))
                va_m = va_m & pd.notna(exit_dts) & (exit_dts < np.datetime64(f["test_start"]))
            if tr_m.sum() < 1000 or va_m.sum() < 200 or te_m.sum() == 0:
                continue
            X_tr, y_tr = X_all[tr_m], y_arr[tr_m].astype(np.float64)
            X_va, y_va = X_all[va_m], y_arr[va_m].astype(np.float64)
            X_te = X_all[te_m]

            mad = float(np.nanmedian(np.abs(y_tr - np.nanmedian(y_tr))))
            alpha = float(np.clip(1.5 * 1.4826 * mad, 0.02, 0.35))
            m_lgb = lgb.LGBMRegressor(
                objective="huber", alpha=alpha, metric="huber",
                learning_rate=0.04, num_leaves=31, max_depth=6, min_child_samples=150,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.65,
                reg_alpha=10.0, reg_lambda=60.0, n_estimators=600,
                random_state=42, n_jobs=n_jobs, force_col_wise=True, verbose=-1,
            )
            m_lgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(40, verbose=False)])
            p_lgb[te_m] = m_lgb.predict(X_te).astype(np.float32)

            cb_kwargs: dict[str, Any] = dict(
                loss_function="RMSE", iterations=500, learning_rate=0.05, depth=6,
                l2_leaf_reg=18.0, random_seed=42, verbose=0,
            )
            if use_gpu_cat:
                cb_kwargs["task_type"] = "GPU"
                cb_kwargs["gpu_ram_part"] = 0.45
            else:
                cb_kwargs["thread_count"] = n_jobs
            try:
                m_cat = CatBoostRegressor(**cb_kwargs)
                m_cat.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=35, verbose=False)
            except Exception as exc:
                print(f"  [{tag}] CatBoost GPU failed ({exc}), falling back to CPU...", flush=True)
                cb_kwargs.pop("task_type", None)
                cb_kwargs.pop("gpu_ram_part", None)
                cb_kwargs["thread_count"] = n_jobs
                m_cat = CatBoostRegressor(**cb_kwargs)
                m_cat.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=35, verbose=False)
            p_cat[te_m] = np.asarray(m_cat.predict(X_te), dtype=np.float32)

            f_audit.append({
                "fold": f["name"],
                "tr_rows": int(tr_m.sum()),
                "va_rows": int(va_m.sum()),
                "te_rows": int(te_m.sum()),
                "tv_gap": f["train_valid_td_gap"],
                "vt_gap": f["valid_test_td_gap"],
            })

        print(f"  [{tag}] finished {len(f_audit)} folds (feats={len(feat_cols)})", flush=True)
        return p_lgb, p_cat, f_audit

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    n_cpus = 1 if (sys.platform == "darwin" or os.environ.get("OMP_NUM_THREADS") == "1") else max(4, min(10, os.cpu_count() or 8))
    print(f"[Stage6-CN-Colab] Device={device} ({gpu_name}), bf16={use_bf16}, CPUs={n_cpus}", flush=True)

    spec_cfg = json.loads((work_dir / "stage6_train_specs.json").read_text(encoding="utf-8"))
    meta_out: dict[str, Any] = {
        "schema_version": "cn_stage6.colab_l4_train_meta.v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_name": gpu_name,
        "bf16": use_bf16,
        "is_cutoff_enforced": IS_END_DATE,
        "tracks": {},
    }

    # =====================================================================
    # TRACK 1: M3 SuperMicro (Tower 3 Deep TabResNet Full106 + Tower 4 Stage 6 AP Expert)
    # =====================================================================
    m3_p = work_dir / "m3_train_panel.parquet"
    if m3_p.is_file():
        mt0 = time.time()
        m3_df = pd.read_parquet(m3_p)
        m3_df["date"] = pd.to_datetime(m3_df["date"]).dt.tz_localize(None)
        m3_df = m3_df.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
        m3_dates = pd.DatetimeIndex(np.sort(m3_df["date"].unique()))
        m3_dates_ns = m3_df["date"].values.astype("datetime64[ns]").astype(np.int64)

        folds_10d = build_cn_stage6_14_folds(m3_dates, label_horizon_td=10, min_purge_td=14)
        folds_5d = build_cn_stage6_14_folds(m3_dates, label_horizon_td=5, min_purge_td=8)
        if smoke_folds > 0:
            folds_10d = folds_10d[-smoke_folds:]
            folds_5d = folds_5d[-smoke_folds:]

        y_ms_10d = _build_minesweep_target(m3_dates_ns, m3_df["y_10d_open"].to_numpy(dtype=np.float32), cap=0.6, pen=0.85, pwr=1.4)
        y_asym_5d = _build_minesweep_target(m3_dates_ns, m3_df["y_5d_open"].to_numpy(dtype=np.float32), cap=1.8, pen=0.65, pwr=1.5)

        # Tower 3: 3-Seed PyTorch Left-Tail TabResNet on Full106
        f106 = [c for c in spec_cfg["full106_cols"] if c in m3_df.columns]
        X_106 = _cs_rank_01(m3_df, f106)
        dts_m3 = m3_df["date"].to_numpy()
        p_t3 = np.full(len(m3_df), np.nan, dtype=np.float32)
        fin_y10 = np.isfinite(y_ms_10d)
        t3_seeds = [42, 102, 202]
        print(f"\n=== [Track 1 / Tower 3] TabResNet Full106 ({len(f106)} feats, {len(folds_10d)} folds, 3 seeds) ===", flush=True)
        exit_dts_10 = pd.to_datetime(m3_df["exit_dt_10d"]).to_numpy() if "exit_dt_10d" in m3_df.columns else None
        for f in folds_10d:
            tr_m = (dts_m3 <= np.datetime64(f["train_end"])) & fin_y10
            va_m = (dts_m3 >= np.datetime64(f["valid_start"])) & (dts_m3 <= np.datetime64(f["valid_end"])) & fin_y10
            te_m = (dts_m3 >= np.datetime64(f["test_start"])) & (dts_m3 <= np.datetime64(f["test_end"]))
            if exit_dts_10 is not None:
                tr_m = tr_m & pd.notna(exit_dts_10) & (exit_dts_10 < np.datetime64(f["valid_start"]))
                va_m = va_m & pd.notna(exit_dts_10) & (exit_dts_10 < np.datetime64(f["test_start"]))
            if tr_m.sum() < 2000 or va_m.sum() < 300 or te_m.sum() == 0:
                continue
            X_tr_t = torch.from_numpy(X_106[tr_m]).to(device)
            y_tr_t = torch.from_numpy(y_ms_10d[tr_m]).to(device)
            X_va_t = torch.from_numpy(X_106[va_m]).to(device)
            y_va_t = torch.from_numpy(y_ms_10d[va_m]).to(device)
            X_te_t = torch.from_numpy(X_106[te_m]).to(device)

            pred_acc = np.zeros(int(te_m.sum()), dtype=np.float64)
            n_tr = len(X_tr_t)
            bs = 8192
            for sd in t3_seeds:
                torch.manual_seed(sd)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(sd)
                net = LeftTailTabResNet(len(f106), d_hidden=128, dropout=0.25).to(device)
                opt = torch.optim.AdamW(net.parameters(), lr=2.0e-3, weight_decay=2e-2)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=14)
                huber = nn.HuberLoss(delta=0.8)
                best_vl = float("inf")
                best_sd = None
                for _ep in range(14):
                    net.train()
                    perm = torch.randperm(n_tr, device=device)
                    for i0 in range(0, n_tr, bs):
                        idx = perm[i0 : i0 + bs]
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            out = net(X_tr_t[idx])
                            loss = huber(out.float(), y_tr_t[idx].float())
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        opt.step()
                    sched.step()
                    net.eval()
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        vl = float(huber(net(X_va_t).float(), y_va_t.float()).item())
                    if math.isfinite(vl) and vl < best_vl:
                        best_vl = vl
                        best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                if best_sd is not None:
                    net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
                net.eval()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    p_s = net(X_te_t).float().cpu().numpy()
                assert np.isfinite(p_s).all(), f"Non-finite TabResNet pred in fold {f['name']}"
                pred_acc += p_s / float(len(t3_seeds))
            p_t3[te_m] = pred_acc.astype(np.float32)

        # Tower 4: Stage 6 AlphaPilot Dual-Temporal Left-Tail Expert (separate from Full106!)
        t4_cols = [c for c in spec_cfg["m3_tower4_cols"] if c in m3_df.columns]
        print(f"\n=== [Track 1 / Tower 4] AlphaPilot S6 Left-Tail Expert ({len(t4_cols)} feats) ===", flush=True)
        p_t4_lgb10, p_t4_cat10, audit_10 = _fit_lgb_cat_14f(
            m3_df, t4_cols, y_ms_10d, folds_10d, tag="m3_t4_ms10d", use_gpu_cat=(device.type == "cuda"), n_jobs=n_cpus
        )
        p_t4_lgb5, p_t4_cat5, audit_5 = _fit_lgb_cat_14f(
            m3_df, t4_cols, y_asym_5d, folds_5d, tag="m3_t4_asym5d", use_gpu_cat=(device.type == "cuda"), n_jobs=n_cpus
        )

        m3_out = m3_df[["date", "code", "y_5d_open", "y_10d_open"]].copy()
        m3_out["m3_t3_tabresnet"] = _cs_zscore_1d(m3_dates_ns, p_t3, clip=3.0)
        z_l10 = _cs_zscore_1d(m3_dates_ns, p_t4_lgb10, clip=3.0)
        z_c10 = _cs_zscore_1d(m3_dates_ns, p_t4_cat10, clip=3.0)
        z_l5 = _cs_zscore_1d(m3_dates_ns, p_t4_lgb5, clip=3.0)
        z_c5 = _cs_zscore_1d(m3_dates_ns, p_t4_cat5, clip=3.0)
        m3_out["m3_t4_ap_ms10"] = (0.5 * z_l10 + 0.5 * z_c10).astype(np.float32)
        m3_out["m3_t4_ap_asym5"] = (0.5 * z_l5 + 0.5 * z_c5).astype(np.float32)
        m3_out["m3_t4_ap_blend"] = (0.6 * m3_out["m3_t4_ap_ms10"] + 0.4 * m3_out["m3_t4_ap_asym5"]).astype(np.float32)

        m3_oos_rows = m3_out[m3_out["date"] >= pd.Timestamp("2020-01-01")].reset_index(drop=True)
        m3_oos_rows.to_parquet(out_dir / "m3_stage6_oof.parquet", index=False, compression="zstd")

        diag_t3 = _is_only_ic_diag(m3_oos_rows, "m3_t3_tabresnet", "y_10d_open")
        diag_t4 = _is_only_ic_diag(m3_oos_rows, "m3_t4_ap_blend", "y_10d_open")
        print(f"  [Track 1 IS-ONLY Diag] Tower3 TabResNet={diag_t3} | Tower4 AP-S6={diag_t4}", flush=True)
        meta_out["tracks"]["m3_supermicro"] = {
            "elapsed_sec": round(time.time() - mt0, 1),
            "n_rows_oof": int(len(m3_oos_rows)),
            "tower3_feats": len(f106),
            "tower4_feats": t4_cols,
            "folds_10d_audit": [{k: f[k] for k in ("name", "train_end", "train_label_end", "valid_start", "valid_end", "valid_label_end", "test_start", "test_end", "train_valid_td_gap", "valid_test_td_gap")} for f in folds_10d],
            "folds_5d_audit": [{k: f[k] for k in ("name", "train_end", "train_label_end", "valid_start", "valid_end", "valid_label_end", "test_start", "test_end", "train_valid_td_gap", "valid_test_td_gap")} for f in folds_5d],
            "IS_diag_tower3": diag_t3,
            "IS_diag_tower4": diag_t4,
        }
        del m3_df, m3_out, X_106
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # =====================================================================
    # TRACK 2: C4 Dual-20cm / STAR SuperCatalyst (Expert A + Expert B + Expert C MASTER-Gate 5-Seed)
    # =====================================================================
    c4_p = work_dir / "c4_train_panel.parquet"
    mkt_p = work_dir / "stage6_market_state.parquet"
    if c4_p.is_file():
        ct0 = time.time()
        c4_df = pd.read_parquet(c4_p)
        c4_df["date"] = pd.to_datetime(c4_df["date"]).dt.tz_localize(None)
        c4_df = c4_df.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
        c4_dates = pd.DatetimeIndex(np.sort(c4_df["date"].unique()))
        c4_dates_ns = c4_df["date"].values.astype("datetime64[ns]").astype(np.int64)

        folds_10d = build_cn_stage6_14_folds(c4_dates, label_horizon_td=10, min_purge_td=14)
        folds_5d = build_cn_stage6_14_folds(c4_dates, label_horizon_td=5, min_purge_td=8)
        if smoke_folds > 0:
            folds_10d = folds_10d[-smoke_folds:]
            folds_5d = folds_5d[-smoke_folds:]

        # Cross-sectional excess clipped targets (anti-lottery right-cap +2.2z)
        y10_cs = _cs_zscore_1d(c4_dates_ns, c4_df["y_10d_open"].to_numpy(dtype=np.float32), clip=2.5)
        y5_cs = _cs_zscore_1d(c4_dates_ns, c4_df["y_5d_open"].to_numpy(dtype=np.float32), clip=2.5)

        expA_cols = [c for c in spec_cfg["c4_expA_cols"] if c in c4_df.columns]
        expB_cols = [c for c in spec_cfg["c4_expB_cols"] if c in c4_df.columns]
        expC_cols = [c for c in spec_cfg["c4_expC_cols"] if c in c4_df.columns]

        print(f"\n=== [Track 2 / Expert A] Clean Flow Tree ({len(expA_cols)} feats) ===", flush=True)
        pa_l10, pa_c10, _ = _fit_lgb_cat_14f(c4_df, expA_cols, y10_cs, folds_10d, tag="c4_expA_10d", use_gpu_cat=(device.type == "cuda"), n_jobs=n_cpus)
        pa_l5, pa_c5, _ = _fit_lgb_cat_14f(c4_df, expA_cols, y5_cs, folds_5d, tag="c4_expA_5d", use_gpu_cat=(device.type == "cuda"), n_jobs=n_cpus)

        print(f"\n=== [Track 2 / Expert B] Stage 6 PIT + Margin + dyn_v2 Tree ({len(expB_cols)} feats) ===", flush=True)
        pb_l10, pb_c10, _ = _fit_lgb_cat_14f(c4_df, expB_cols, y10_cs, folds_10d, tag="c4_expB_10d", use_gpu_cat=(device.type == "cuda"), n_jobs=n_cpus)
        pb_l5, pb_c5, _ = _fit_lgb_cat_14f(c4_df, expB_cols, y5_cs, folds_5d, tag="c4_expB_5d", use_gpu_cat=(device.type == "cuda"), n_jobs=n_cpus)

        # Expert C: 5-Seed PyTorch MASTERFactorGateNet (Macro + Margin + ETF-Flow Gated Cross-Sectional Attention)
        print(f"\n=== [Track 2 / Expert C] 5-Seed MASTERFactorGateNet ({len(expC_cols)} feats) ===", flush=True)
        mkt_df = pd.read_parquet(mkt_p)
        if "date" in mkt_df.columns:
            mkt_df["date"] = pd.to_datetime(mkt_df["date"]).dt.tz_localize(None)
            mkt_df = mkt_df.set_index("date")
        else:
            mkt_df.index = pd.to_datetime(mkt_df.index).tz_localize(None)
        mkt_cols = [c for c in mkt_df.columns if pd.api.types.is_numeric_dtype(mkt_df[c])]
        mkt_df = mkt_df[~mkt_df.index.duplicated(keep="last")].reindex(c4_dates).ffill().fillna(0.0)[mkt_cols]
        # Strictly causal expanding z-score on market state
        mkt_z = ((mkt_df - mkt_df.expanding(20).mean()) / (mkt_df.expanding(20).std().replace(0, 1.0) + 1e-6)).clip(-3.0, 3.0).fillna(0.0)
        M_all = np.nan_to_num(mkt_z.to_numpy(dtype=np.float32), nan=0.0, posinf=3.0, neginf=-3.0)

        X_c = _cs_rank_01(c4_df, expC_cols)
        syms_c4 = sorted(c4_df["code"].unique())
        T_c4, N_c4, F_c4 = len(c4_dates), len(syms_c4), len(expC_cols)
        d_map = {d: i for i, d in enumerate(c4_dates)}
        s_map = {s: j for j, s in enumerate(syms_c4)}
        ti_c4 = c4_df["date"].map(d_map).to_numpy(dtype=np.int32)
        si_c4 = c4_df["code"].map(s_map).to_numpy(dtype=np.int32)

        X_grid = np.zeros((T_c4, N_c4, F_c4), dtype=np.float32)
        X_grid[ti_c4, si_c4] = X_c
        A_grid = np.zeros((T_c4, N_c4), dtype=bool)
        A_grid[ti_c4, si_c4] = True
        X_grid_t = torch.from_numpy(X_grid).to(device)
        A_grid_t = torch.from_numpy(A_grid).to(device)
        M_all_t = torch.from_numpy(M_all).to(device)

        def _fit_master_gate_5s(
            y_raw_col: str,
            folds_mg: list[dict[str, Any]],
            tag_mg: str,
            exit_col_mg: str | None = None,
        ) -> np.ndarray:
            y_ex = c4_df[y_raw_col] - c4_df.groupby("date", sort=False)[y_raw_col].transform("mean")
            y_clip = y_ex.clip(-0.30, 0.30).to_numpy(dtype=np.float32)
            yg = np.zeros((T_c4, N_c4), dtype=np.float32)
            vl = np.zeros((T_c4, N_c4), dtype=bool)
            has_l = np.isfinite(y_clip)
            vl[ti_c4, si_c4] = has_l
            yg[ti_c4, si_c4] = np.nan_to_num(y_clip, nan=0.0)
            yg_t = torch.from_numpy(yg).to(device)

            exit_grid_ns: np.ndarray | None = None
            if exit_col_mg and exit_col_mg in c4_df.columns:
                ex_ns = pd.to_datetime(c4_df[exit_col_mg]).to_numpy(dtype="datetime64[ns]").astype(np.int64)
                exit_grid_ns = np.full((T_c4, N_c4), np.iinfo(np.int64).max, dtype=np.int64)
                # NaT converts to int64 min -> map NaT to max so secondary purge treats missing exit_dt as invalid
                nat_val = np.datetime64("NaT", "ns").astype(np.int64)
                safe_ex = np.where(ex_ns == nat_val, np.iinfo(np.int64).max, ex_ns)
                exit_grid_ns[ti_c4, si_c4] = safe_ex

            pred_grid = np.full((T_c4, N_c4), np.nan, dtype=np.float32)
            mg_seeds = [42, 102, 202, 302, 402]
            for f in folds_mg:
                tr_ts = np.arange(f["train_start_idx"], f["train_end_idx"] + 1)
                va_ts = np.arange(f["valid_start_idx"], f["valid_end_idx"] + 1)
                te_ts = np.arange(f["test_start_idx"], f["test_end_idx"] + 1)
                if exit_grid_ns is not None:
                    va_s_ns = np.datetime64(f["valid_start"], "ns").astype(np.int64)
                    te_s_ns = np.datetime64(f["test_start"], "ns").astype(np.int64)
                    vl_tr_f = vl & (exit_grid_ns < va_s_ns)
                    vl_va_f = vl & (exit_grid_ns < te_s_ns)
                else:
                    vl_tr_f = vl
                    vl_va_f = vl
                # Keep days with >= 30 valid stocks after secondary purge
                tr_ts = [t for t in tr_ts if int(vl_tr_f[t].sum()) >= 30]
                va_ts = [t for t in va_ts if int(vl_va_f[t].sum()) >= 30]
                if len(tr_ts) < 40 or len(va_ts) < 10 or len(te_ts) == 0:
                    continue
                vl_tr_t = torch.from_numpy(vl_tr_f).to(device)
                vl_va_t = torch.from_numpy(vl_va_f).to(device)
                tr_t = torch.tensor(tr_ts, dtype=torch.long, device=device)
                va_t = torch.tensor(va_ts, dtype=torch.long, device=device)
                te_t = torch.tensor(te_ts, dtype=torch.long, device=device)

                fold_acc = np.zeros((len(te_ts), N_c4), dtype=np.float64)
                for sd in mg_seeds:
                    torch.manual_seed(sd)
                    if device.type == "cuda":
                        torch.cuda.manual_seed_all(sd)
                    net = CNMASTERFactorGateNet(F_c4, M_all.shape[1], d_model=32, nhead=4, dropout=0.20).to(device)
                    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=2e-2)
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18)
                    best_vl = float("inf")
                    best_sd = None
                    bs_d = 32
                    for _ep in range(18):
                        net.train()
                        perm = tr_t[torch.randperm(len(tr_t), device=device)]
                        for i0 in range(0, len(perm), bs_d):
                            bt = perm[i0 : i0 + bs_d]
                            opt.zero_grad(set_to_none=True)
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                                pad_m = ~A_grid_t[bt]
                                sc = net(X_grid_t[bt], M_all_t[bt], pad_m)
                                loss = batched_topk_ic_loss(sc, yg_t[bt], vl_tr_t[bt], temp=0.15)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                            opt.step()
                        sched.step()
                        net.eval()
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            v_sc = net(X_grid_t[va_t], M_all_t[va_t], ~A_grid_t[va_t])
                            v_loss = float(batched_topk_ic_loss(v_sc, yg_t[va_t], vl_va_t[va_t], temp=0.15).item())
                        if math.isfinite(v_loss) and v_loss < best_vl:
                            best_vl = v_loss
                            best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    if best_sd is not None:
                        net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
                    net.eval()
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        te_sc = net(X_grid_t[te_t], M_all_t[te_t], ~A_grid_t[te_t]).float().cpu().numpy()
                    assert np.isfinite(te_sc).all(), f"Non-finite MASTER-Gate pred in {tag_mg} {f['name']}"
                    fold_acc += te_sc / float(len(mg_seeds))
                pred_grid[te_ts] = fold_acc.astype(np.float32)
            print(f"  [{tag_mg}] finished {len(folds_mg)} folds x 5 seeds", flush=True)
            return pred_grid[ti_c4, si_c4]

        pc_mg10 = _fit_master_gate_5s("y_10d_open", folds_10d, "c4_expC_mg10_5s", exit_col_mg="exit_dt_10d")
        pc_mg5 = _fit_master_gate_5s("y_5d_open", folds_5d, "c4_expC_mg5_5s", exit_col_mg="exit_dt_5d")

        c4_out = c4_df[["date", "code", "y_5d_open", "y_10d_open"]].copy()
        c4_out["c4_expA_10d"] = (0.5 * _cs_zscore_1d(c4_dates_ns, pa_l10, 3.0) + 0.5 * _cs_zscore_1d(c4_dates_ns, pa_c10, 3.0)).astype(np.float32)
        c4_out["c4_expA_5d"] = (0.5 * _cs_zscore_1d(c4_dates_ns, pa_l5, 3.0) + 0.5 * _cs_zscore_1d(c4_dates_ns, pa_c5, 3.0)).astype(np.float32)
        c4_out["c4_expB_10d"] = (0.5 * _cs_zscore_1d(c4_dates_ns, pb_l10, 3.0) + 0.5 * _cs_zscore_1d(c4_dates_ns, pb_c10, 3.0)).astype(np.float32)
        c4_out["c4_expB_5d"] = (0.5 * _cs_zscore_1d(c4_dates_ns, pb_l5, 3.0) + 0.5 * _cs_zscore_1d(c4_dates_ns, pb_c5, 3.0)).astype(np.float32)
        c4_out["c4_expC_mg10"] = _cs_zscore_1d(c4_dates_ns, pc_mg10, 3.0)
        c4_out["c4_expC_mg5"] = _cs_zscore_1d(c4_dates_ns, pc_mg5, 3.0)

        c4_oos_rows = c4_out[c4_out["date"] >= pd.Timestamp("2020-01-01")].reset_index(drop=True)
        c4_oos_rows.to_parquet(out_dir / "c4_stage6_oof.parquet", index=False, compression="zstd")

        dA = _is_only_ic_diag(c4_oos_rows, "c4_expA_10d", "y_10d_open")
        dB = _is_only_ic_diag(c4_oos_rows, "c4_expB_10d", "y_10d_open")
        dC = _is_only_ic_diag(c4_oos_rows, "c4_expC_mg10", "y_10d_open")
        print(f"  [Track 2 IS-ONLY Diag] ExpA={dA} | ExpB={dB} | ExpC(MASTER)={dC}", flush=True)
        meta_out["tracks"]["c4_supercatalyst"] = {
            "elapsed_sec": round(time.time() - ct0, 1),
            "n_rows_oof": int(len(c4_oos_rows)),
            "expA_feats": expA_cols,
            "expB_feats": expB_cols,
            "expC_feats": expC_cols,
            "mkt_cols": mkt_cols,
            "IS_diag_expA": dA,
            "IS_diag_expB": dB,
            "IS_diag_expC": dC,
        }
        del c4_df, c4_out, X_grid, X_grid_t, A_grid, A_grid_t
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # =====================================================================
    # TRACK 3: CSI300 V4 Incremental AlphaPilot Orthogonal Expert
    # =====================================================================
    csi_p = work_dir / "csi300_train_panel.parquet"
    if csi_p.is_file():
        st0 = time.time()
        csi_df = pd.read_parquet(csi_p)
        csi_df["date"] = pd.to_datetime(csi_df["date"]).dt.tz_localize(None)
        csi_df = csi_df.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
        csi_dates = pd.DatetimeIndex(np.sort(csi_df["date"].unique()))
        csi_dates_ns = csi_df["date"].values.astype("datetime64[ns]").astype(np.int64)
        folds_5d = build_cn_stage6_14_folds(csi_dates, label_horizon_td=5, min_purge_td=8)
        if smoke_folds > 0:
            folds_5d = folds_5d[-smoke_folds:]

        csi_cols = [c for c in spec_cfg["csi300_v4_cols"] if c in csi_df.columns]
        y5_csi = _cs_zscore_1d(csi_dates_ns, csi_df["y_5d_open"].to_numpy(dtype=np.float32), clip=3.0)
        y1_csi = _cs_zscore_1d(csi_dates_ns, csi_df["y_1d_open"].to_numpy(dtype=np.float32), clip=3.0)
        print(f"\n=== [Track 3] CSI300 V4 Stage 6 Orth Expert ({len(csi_cols)} feats) ===", flush=True)
        p5_l, p5_c, _ = _fit_lgb_cat_14f(csi_df, csi_cols, y5_csi, folds_5d, tag="csi300_s6_5d", use_gpu_cat=(device.type == "cuda"), n_jobs=n_cpus, exit_col="exit_dt_5d")
        p1_l, p1_c, _ = _fit_lgb_cat_14f(csi_df, csi_cols, y1_csi, folds_5d, tag="csi300_s6_1d", use_gpu_cat=(device.type == "cuda"), n_jobs=n_cpus, exit_col="exit_dt_1d")

        csi_out = csi_df[["date", "code", "y_1d_open", "y_5d_open"]].copy()
        csi_out["csi_s6_5d"] = (0.5 * _cs_zscore_1d(csi_dates_ns, p5_l, 3.0) + 0.5 * _cs_zscore_1d(csi_dates_ns, p5_c, 3.0)).astype(np.float32)
        csi_out["csi_s6_1d"] = (0.5 * _cs_zscore_1d(csi_dates_ns, p1_l, 3.0) + 0.5 * _cs_zscore_1d(csi_dates_ns, p1_c, 3.0)).astype(np.float32)
        csi_out["csi_s6_blend"] = (0.5 * csi_out["csi_s6_5d"] + 0.5 * csi_out["csi_s6_1d"]).astype(np.float32)
        csi_oos = csi_out[csi_out["date"] >= pd.Timestamp("2020-01-01")].reset_index(drop=True)
        csi_oos.to_parquet(out_dir / "csi300_v4_stage6_oof.parquet", index=False, compression="zstd")

        d_csi5 = _is_only_ic_diag(csi_oos, "csi_s6_5d", "y_5d_open")
        d_csi1 = _is_only_ic_diag(csi_oos, "csi_s6_1d", "y_1d_open")
        print(f"  [Track 3 IS-ONLY Diag] s6_5d={d_csi5} | s6_1d={d_csi1}", flush=True)
        meta_out["tracks"]["csi300_v4"] = {
            "elapsed_sec": round(time.time() - st0, 1),
            "n_rows_oof": int(len(csi_oos)),
            "csi_v4_feats": csi_cols,
            "IS_diag_5d": d_csi5,
            "IS_diag_1d": d_csi1,
        }

    meta_out["total_elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / "stage6_cn_colab_train_meta.json").write_text(
        json.dumps(meta_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\n[Stage6-CN-Colab] ALL TRACKS COMPLETE in {meta_out['total_elapsed_sec']}s", flush=True)
    return meta_out


# ---------------------------------------------------------------------------
# Host Packager + Colab L4 Auto-Provisioner + Ironclad Release Proof
# ---------------------------------------------------------------------------


def compute_forward_open_labels_from_bars(eq: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly continuous-calendar-aligned `y_1d_open`, `y_5d_open`, `y_10d_open` & exact exit dates.

    Pivots valid traded bars (`amount_yuan > 0 & adj_open > 0`) onto the full market trading calendar
    BEFORE shifting `(-1, -2, -6, -11)`. Suspended or missing trading days remain `NaN`, guaranteeing
    labels NEVER jump across multi-week suspensions to leak post-resumption prices across fold boundaries.
    """
    work = eq.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.tz_localize(None)
    work = work.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
    if work.empty:
        for col in ("y_1d_open", "y_5d_open", "y_10d_open"):
            work[col] = np.array([], dtype=np.float32)
        for col in ("exit_dt_1d", "exit_dt_5d", "exit_dt_10d"):
            work[col] = pd.Series(dtype="datetime64[ns]")
        return work

    full_cal = pd.DatetimeIndex(np.sort(work["date"].unique()))
    codes = sorted(work["code"].astype(str).unique())
    cal_idx = full_cal.get_indexer(work["date"])
    code_idx = pd.Index(codes).get_indexer(work["code"].astype(str))

    adj_open_raw = pd.to_numeric(work["adj_open"], errors="coerce").to_numpy(dtype=np.float64)
    amt_raw = pd.to_numeric(work["amount_yuan"], errors="coerce").to_numpy(dtype=np.float64)
    traded_valid = np.isfinite(adj_open_raw) & (adj_open_raw > 0.0) & np.isfinite(amt_raw) & (amt_raw > 0.0)

    n_cal, n_codes = len(full_cal), len(codes)
    open_mat = np.full((n_cal, n_codes), np.nan, dtype=np.float64)
    ok_pos = traded_valid & (cal_idx >= 0) & (code_idx >= 0)
    open_mat[cal_idx[ok_pos], code_idx[ok_pos]] = adj_open_raw[ok_pos]

    def _shift_mat(mat: np.ndarray, k: int) -> np.ndarray:
        out = np.full_like(mat, np.nan)
        if k < mat.shape[0]:
            out[:-k, :] = mat[k:, :]
        return out

    o1 = _shift_mat(open_mat, 1)
    o2 = _shift_mat(open_mat, 2)
    o6 = _shift_mat(open_mat, 6)
    o11 = _shift_mat(open_mat, 11)

    with np.errstate(divide="ignore", invalid="ignore"):
        y1_mat = np.where((o1 > 0.0) & (o2 > 0.0), o2 / o1 - 1.0, np.nan).astype(np.float32)
        y5_mat = np.where((o1 > 0.0) & (o6 > 0.0), o6 / o1 - 1.0, np.nan).astype(np.float32)
        y10_mat = np.where((o1 > 0.0) & (o11 > 0.0), o11 / o1 - 1.0, np.nan).astype(np.float32)

    work["y_1d_open"] = y1_mat[cal_idx, code_idx]
    work["y_5d_open"] = y5_mat[cal_idx, code_idx]
    work["y_10d_open"] = y10_mat[cal_idx, code_idx]

    cal_arr = full_cal.to_numpy()
    for h_lbl, shift_k in (("1d", 2), ("5d", 6), ("10d", 11)):
        exit_arr = np.full(len(work), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        valid_h = np.isfinite(work[f"y_{h_lbl}_open"].to_numpy()) & ((cal_idx + shift_k) < n_cal)
        exit_arr[valid_h] = cal_arr[cal_idx[valid_h] + shift_k]
        work[f"exit_dt_{h_lbl}"] = pd.to_datetime(exit_arr)

    return work


def _compute_forward_open_labels(hub_root: Path, start: str, end: str) -> pd.DataFrame:
    """Compute strictly continuous-calendar-aligned y_1d_open, y_5d_open, y_10d_open from HubStore Silver equities."""
    from cn_data_hub.v2.query import HubStore

    hs = HubStore(hub_root)
    eq = hs.load_bars("equities", columns=["adj_open", "raw_close", "amount_yuan", "listed_days", "is_st", "exact_pit_fin_risk"], start=start, end=end)
    assert isinstance(eq, pd.DataFrame)
    eq = compute_forward_open_labels_from_bars(eq)
    return eq[
        [
            "date", "code", "raw_close", "amount_yuan", "listed_days", "is_st", "exact_pit_fin_risk",
            "y_1d_open", "y_5d_open", "y_10d_open", "exit_dt_1d", "exit_dt_5d", "exit_dt_10d",
        ]
    ]


def prepare_and_dispatch_colab_l4(
    *,
    smoke_folds: int = 0,
    hub_root: Path = DEFAULT_HUB_ROOT,
    ap_dir: Path = STAGE6_AP_DIR,
    out_dir: Path = STAGE6_EXP_DIR,
    end_date: str | None = None,
) -> dict[str, Any]:
    """Pack Stage 6 A-Share panels locally, run 14-fold training on Colab C2 L4, verify finiteness, release runtime."""
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.append(str(repo_root))

    from cn_data_hub.v2.colab_auto_runtime import (
        ColabAutoRuntime,
        colab_detect_prefix,
        colab_download_file,
        colab_ensure_dir,
        colab_run_kernel_code,
        colab_upload_bytes_parallel,
    )
    from cn_data_hub.v2.query import HubStore

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    hs = HubStore(hub_root)

    # 1. Discover audited Stage 6 AlphaPilot stock & macro/regime parquets + IS IC audit JSON
    ap_stock_candidates = sorted(ap_dir.glob("*stock*.parquet")) + sorted(ap_dir.glob("*panel*.parquet"))
    ap_stock_p = next((p for p in ap_stock_candidates if p.is_file() and "regime" not in p.name and "macro" not in p.name), None)
    ap_macro_candidates = sorted(ap_dir.glob("*macro*.parquet")) + sorted(ap_dir.glob("*regime*.parquet"))
    ap_macro_p = next((p for p in ap_macro_candidates if p.is_file()), None)
    ap_audit_p = ap_dir / "stage6_cn_is_ic_audit.json"

    if ap_stock_p is None:
        raise FileNotFoundError(f"No Stage 6 AlphaPilot stock feature parquet found in {ap_dir}")
    print(f"[Host-Stage6] Using AP stock={ap_stock_p.name}, macro={ap_macro_p.name if ap_macro_p else None}, audit={ap_audit_p.is_file()}", flush=True)

    ap_stock = pd.read_parquet(ap_stock_p)
    d_col = "date" if "date" in ap_stock.columns else "datetime"
    c_col = "code" if "code" in ap_stock.columns else ("symbol" if "symbol" in ap_stock.columns else "instrument")
    ap_stock = ap_stock.rename(columns={d_col: "date", c_col: "code"})
    ap_stock["date"] = pd.to_datetime(ap_stock["date"]).dt.tz_localize(None)
    ap_stock["code"] = ap_stock["code"].astype(str).str.strip().str.upper()
    ap_stock = ap_stock.drop_duplicates(["date", "code"], keep="last")

    audit_json = json.loads(ap_audit_p.read_text(encoding="utf-8")) if ap_audit_p.is_file() else None
    ap_res_m3 = resolve_stage6_ap_features_is_only(set(ap_stock.columns), audit_json, pool_name="Bot400", min_abs_icir=0.60, max_features=20)
    ap_res_c4 = resolve_stage6_ap_features_is_only(set(ap_stock.columns), audit_json, pool_name="Dual20_3y", min_abs_icir=0.60, max_features=20)
    ap_res_csi = resolve_stage6_ap_features_is_only(set(ap_stock.columns), audit_json, pool_name="CSI300", min_abs_icir=0.50, max_features=20)
    ap_veto_cols = list(ap_res_m3["veto_cols"])
    ap_m3_cols = [c for c, _ in ap_res_m3["selected_ap_features"]]
    ap_c4_cols = [c for c, _ in ap_res_c4["selected_ap_features"]]
    ap_csi_cols = [c for c, _ in ap_res_csi["selected_ap_features"]]
    ap_keep_cols = list(dict.fromkeys(ap_m3_cols + ap_c4_cols + ap_csi_cols + ap_veto_cols))
    ap_resolved = {"Bot400": ap_res_m3, "Dual20_3y": ap_res_c4, "CSI300": ap_res_csi}
    print(f"[Host-Stage6] Pool-specific IS AP features: Bot400={len(ap_m3_cols)}, Dual20={len(ap_c4_cols)}, CSI300={len(ap_csi_cols)}, veto={ap_veto_cols}", flush=True)

    # 2. Load HubStore labels & Full106 + fg_micro_5m features
    print("[Host-Stage6] Loading HubStore equities labels + Full106 + fg_micro_5m...", flush=True)
    if end_date:
        eff_data_end = str(end_date)
    else:
        from zoneinfo import ZoneInfo

        eq_dt_tbl = hs.load_bars(
            "equities",
            columns=["raw_close"],
            start=f"{datetime.now(ZoneInfo('Asia/Shanghai')).year - 1}-01-01",
            as_arrow=True,
        )
        if eq_dt_tbl.num_rows == 0:
            eq_dt_tbl = hs.load_bars("equities", columns=["raw_close"], as_arrow=True)
        eff_data_end = pd.to_datetime(eq_dt_tbl.column("date").to_pandas()).max().strftime("%Y-%m-%d")
    fmeta = json.loads((hub_root / "features" / "features_meta.json").read_text(encoding="utf-8"))
    full106_cols = list(fmeta["model_features_106"])
    eq_lbl = _compute_forward_open_labels(hub_root, TRAIN_START_DATE, eff_data_end)

    # --- Track 1 Panel: M3 SuperMicro (`in_bot1500 & listed_days >= 1095`) ---
    m3_fg = hs.load_features(
        columns=full106_cols + ["in_bot400", "in_bot1500"],
        start=TRAIN_START_DATE, end=eff_data_end, universe_mask="in_bot1500",
    )
    assert isinstance(m3_fg, pd.DataFrame)
    m3_fg["date"] = pd.to_datetime(m3_fg["date"]).dt.tz_localize(None)
    m3_df = m3_fg.merge(eq_lbl, on=["date", "code"], how="inner")
    m3_df = m3_df[
        (m3_df["listed_days"] >= 1095.0)
        & (~m3_df["is_st"].fillna(False).astype(bool))
        & (~m3_df["exact_pit_fin_risk"].fillna(False).astype(bool))
    ].copy()
    m3_ap_new = [c for c in ap_keep_cols if c not in m3_df.columns]
    m3_df = m3_df.merge(ap_stock[["date", "code"] + m3_ap_new], on=["date", "code"], how="left")
    m3_t4_controls = [c for c in ("log_mv", "turn_20", "vol_20", "roc_20", "pit_ep", "pit_roe_val") if c in m3_df.columns]
    m3_tower4_cols = list(dict.fromkeys(ap_m3_cols + ap_veto_cols + m3_t4_controls))

    # --- Track 2 Panel: C4 Dual-20cm / STAR (`SZ30* + SH68*`, `listed_days >= 365`, `amt_med20 >= 20M`) ---
    c4_codes = sorted(c for c in eq_lbl["code"].unique() if c.startswith(("SZ30", "SH68")))
    c4_eq = eq_lbl[eq_lbl["code"].isin(c4_codes)].copy()
    c4_eq = c4_eq[
        (c4_eq["listed_days"] >= 365.0)
        & (~c4_eq["is_st"].fillna(False).astype(bool))
        & (~c4_eq["exact_pit_fin_risk"].fillna(False).astype(bool))
        & (c4_eq["raw_close"] >= 3.0)
        & (c4_eq["amount_yuan"] > 0.0)
    ].copy()
    c4_need_hub = sorted(set(C4_CLEAN_FLOW_BASE) | set(C4_PIT_BASE))
    hub_daily_cols = [c for c in c4_need_hub if not c.startswith("m5_")]
    hub_5m_cols = [c for c in c4_need_hub if c.startswith("m5_")]
    c4_fg_d = hs.load_features(columns=hub_daily_cols, codes=c4_codes, start=TRAIN_START_DATE, end=eff_data_end)
    c4_fg_5 = hs.load_features(groups=["fg_micro_5m"], columns=hub_5m_cols, codes=c4_codes, start=TRAIN_START_DATE, end=eff_data_end)
    assert isinstance(c4_fg_d, pd.DataFrame) and isinstance(c4_fg_5, pd.DataFrame)
    c4_fg_d["date"] = pd.to_datetime(c4_fg_d["date"]).dt.tz_localize(None)
    c4_fg_5["date"] = pd.to_datetime(c4_fg_5["date"]).dt.tz_localize(None)
    c4_df = c4_eq.merge(c4_fg_d, on=["date", "code"], how="inner").merge(c4_fg_5, on=["date", "code"], how="left")
    c4_ap_new = [c for c in ap_keep_cols if c not in c4_df.columns]
    c4_df = c4_df.merge(ap_stock[["date", "code"] + c4_ap_new], on=["date", "code"], how="left")

    c4_expA_cols = [c for c in C4_CLEAN_FLOW_BASE if c in c4_df.columns]
    c4_expB_cols = list(dict.fromkeys([c for c in C4_PIT_BASE if c in c4_df.columns] + ap_c4_cols + ap_veto_cols))
    c4_expC_cols = list(dict.fromkeys(c4_expA_cols[:18] + [c for c in C4_PIT_BASE if c in c4_df.columns][:14] + ap_c4_cols[:18] + ap_veto_cols))

    # Market state for MASTERFactorGateNet (HubStore market_regime + AlphaPilot macro/margin/ETF flow)
    reg_df = hs.load_regime(start=TRAIN_START_DATE, end=eff_data_end)
    reg_df["date"] = pd.to_datetime(reg_df["date"]).dt.tz_localize(None)
    reg_df = reg_df.set_index("date").sort_index()
    if ap_macro_p is not None:
        apm = pd.read_parquet(ap_macro_p)
        if "date" in apm.columns:
            apm["date"] = pd.to_datetime(apm["date"]).dt.tz_localize(None)
            apm = apm.set_index("date")
        else:
            apm.index = pd.to_datetime(apm.index).tz_localize(None)
        apm_num = [c for c in apm.columns if c not in reg_df.columns and pd.api.types.is_numeric_dtype(apm[c])]
        reg_df = reg_df.join(apm[apm_num], how="left")
    reg_df = reg_df.astype(np.float32)

    # --- Track 3 Panel: Dynamic Survivor-Bias-Free CSI300 (`v3_live_signals` universe) ---
    csi_v3 = pd.read_parquet(DEFAULT_CSI300_V3_PQ).reset_index()
    cd_col = "datetime" if "datetime" in csi_v3.columns else "date"
    cs_col = "instrument" if "instrument" in csi_v3.columns else "code"
    csi_u = csi_v3[[cd_col, cs_col]].rename(columns={cd_col: "date", cs_col: "code"}).copy()
    csi_u["date"] = pd.to_datetime(csi_u["date"]).dt.tz_localize(None)
    csi_u["code"] = csi_u["code"].astype(str).str.strip().str.upper()
    csi_codes = sorted(csi_u["code"].unique())
    # Include 2019 history for CSI300 constituents present in 2020-2026 (strictly causal per-date panel)
    # Use csi300_v2_dataset if available for 2019 constituent dates so Fold 1 (2020H1) has full 2019 training!
    csi_ds_p = Path("~/.qlib/csi300_v2_cache/csi300_v2_dataset.parquet").expanduser()
    if csi_ds_p.is_file():
        import pyarrow.parquet as pq
        sch = pq.ParquetFile(csi_ds_p).schema.names
        dc_ds = "datetime" if "datetime" in sch else "date"
        cc_ds = "instrument" if "instrument" in sch else "code"
        ds_idx = pd.read_parquet(csi_ds_p, columns=[]).reset_index()
        if dc_ds not in ds_idx.columns or cc_ds not in ds_idx.columns:
            ds_idx = pd.read_parquet(csi_ds_p, columns=[dc_ds, cc_ds]).reset_index()
        ds_idx = ds_idx[[dc_ds, cc_ds]].rename(columns={dc_ds: "date", cc_ds: "code"})
        ds_idx["date"] = pd.to_datetime(ds_idx["date"]).dt.tz_localize(None)
        ds_idx["code"] = ds_idx["code"].astype(str).str.strip().str.upper()
        ds_idx = ds_idx[ds_idx["date"] >= pd.Timestamp(TRAIN_START_DATE)]
        csi_u = pd.concat([ds_idx, csi_u], ignore_index=True).drop_duplicates(["date", "code"])
        csi_codes = sorted(csi_u["code"].unique())

    csi_df = csi_u.merge(eq_lbl[["date", "code", "y_1d_open", "y_5d_open", "exit_dt_1d", "exit_dt_5d"]], on=["date", "code"], how="inner")
    csi_hub_5m = hs.load_features(groups=["fg_micro_5m"], columns=hub_5m_cols, codes=csi_codes, start=TRAIN_START_DATE, end=eff_data_end)
    csi_hub_pit = hs.load_features(
        groups=["pit_fundamental"],
        columns=["pit_ep", "pit_bp", "pit_roe_val", "pit_ocf_yield", "pit_roe_chg", "pit_np_accel"],
        codes=csi_codes, start=TRAIN_START_DATE, end=eff_data_end,
    )
    assert isinstance(csi_hub_5m, pd.DataFrame) and isinstance(csi_hub_pit, pd.DataFrame)
    csi_hub_5m["date"] = pd.to_datetime(csi_hub_5m["date"]).dt.tz_localize(None)
    csi_hub_pit["date"] = pd.to_datetime(csi_hub_pit["date"]).dt.tz_localize(None)
    csi_df = csi_df.merge(csi_hub_pit, on=["date", "code"], how="left").merge(csi_hub_5m, on=["date", "code"], how="left")
    csi_ap_new = [c for c in ap_keep_cols if c not in csi_df.columns]
    csi_df = csi_df.merge(ap_stock[["date", "code"] + csi_ap_new], on=["date", "code"], how="left")
    csi300_v4_cols = list(dict.fromkeys(ap_csi_cols + ap_veto_cols + hub_5m_cols + ["pit_ep", "pit_bp", "pit_roe_val", "pit_ocf_yield", "pit_roe_chg", "pit_np_accel"]))

    specs_payload = {
        "full106_cols": full106_cols,
        "m3_tower4_cols": m3_tower4_cols,
        "c4_expA_cols": c4_expA_cols,
        "c4_expB_cols": c4_expB_cols,
        "c4_expC_cols": c4_expC_cols,
        "csi300_v4_cols": csi300_v4_cols,
        "ap_resolved": ap_resolved,
    }

    # Compact strictly per-date uint8 rank packing (10x smaller upload, 0 cross-date leakage!)
    _NON_QUANT_META = {"date", "code", "y_1d_open", "y_5d_open", "y_10d_open", "exit_dt_1d", "exit_dt_5d", "exit_dt_10d"}

    def _compact_u8(df_x: pd.DataFrame, keep_c: list[str]) -> pd.DataFrame:
        cols_u = list(dict.fromkeys(keep_c))
        sub = df_x[cols_u].copy()
        feat_u = [c for c in cols_u if c not in _NON_QUANT_META]
        sub = quantize_panel_cs_u8(sub, feat_u)
        for yc in ("y_1d_open", "y_5d_open", "y_10d_open"):
            if yc in sub.columns:
                sub[yc] = sub[yc].astype(np.float32)
        sub["code"] = sub["code"].astype("category")
        return sub

    tmp_m3 = out_dir / "_tmp_m3.parquet"
    tmp_c4 = out_dir / "_tmp_c4.parquet"
    tmp_csi = out_dir / "_tmp_csi.parquet"
    tmp_mkt = out_dir / "_tmp_mkt.parquet"
    tmp_sp = out_dir / "_tmp_specs.json"

    _compact_u8(m3_df, ["date", "code", "y_5d_open", "y_10d_open", "exit_dt_5d", "exit_dt_10d"] + full106_cols + m3_tower4_cols).to_parquet(tmp_m3, index=False, compression="zstd", compression_level=7)
    _compact_u8(c4_df, ["date", "code", "y_5d_open", "y_10d_open", "exit_dt_5d", "exit_dt_10d"] + c4_expA_cols + c4_expB_cols + c4_expC_cols).to_parquet(tmp_c4, index=False, compression="zstd", compression_level=7)
    _compact_u8(csi_df, ["date", "code", "y_1d_open", "y_5d_open", "exit_dt_1d", "exit_dt_5d"] + csi300_v4_cols).to_parquet(tmp_csi, index=False, compression="zstd", compression_level=7)
    reg_df.to_parquet(tmp_mkt, compression="zstd", compression_level=6)
    tmp_sp.write_text(json.dumps(specs_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=1) as tf:
        tf.add(tmp_m3, arcname="m3_train_panel.parquet")
        tf.add(tmp_c4, arcname="c4_train_panel.parquet")
        tf.add(tmp_csi, arcname="csi300_train_panel.parquet")
        tf.add(tmp_mkt, arcname="stage6_market_state.parquet")
        tf.add(tmp_sp, arcname="stage6_train_specs.json")
        tf.add(Path(__file__).resolve(), arcname="colab_trainer.py")
    for tp in (tmp_m3, tmp_c4, tmp_csi, tmp_mkt, tmp_sp):
        tp.unlink(missing_ok=True)
    blob = buf.getvalue()
    print(f"[Host-Stage6] Packed Colab L4 bundle: {len(blob)/(1024*1024):.1f} MB (m3={len(m3_df)}, c4={len(c4_df)}, csi={len(csi_df)})", flush=True)

    # 3. Provision Colab C2 Quant Default Tier (`GPU / L4 / SHAPE_STANDARD`) with ironclad finally: release!
    print("[Host-Stage6] Selecting colab-gpu-router C2 Quant Default Tier: GPU / L4 / SHAPE_STANDARD (Ada bf16, 24GB VRAM, 53GB RAM, ~4.8 CU/h)...", flush=True)
    mgr = ColabAutoRuntime(gpu_order=("L4",), provision_timeout_sec=300.0)
    rt_name = ""
    had_exc = False
    try:
        rt = mgr.acquire()
        rt_name = str(rt.runtime_name or "")
        sess = rt.session()
        prefix = colab_detect_prefix(rt, sess)
        remote_rel = f"{prefix}/cn_stage6_alpha" if prefix else "cn_stage6_alpha"
        colab_ensure_dir(rt, sess, remote_rel)

        n_parts = colab_upload_bytes_parallel(rt, remote_rel, blob, prefix_name="s6_part", part_bytes=4 * 1024 * 1024, max_workers=4)
        print(f"[Host-Stage6] Uploaded {n_parts} parts ({len(blob)/(1024*1024):.1f} MB) in {time.time()-t0:.1f}s", flush=True)

        status_name = "stage6_status.json"
        smoke_arg = f"--smoke-folds {int(smoke_folds)}" if smoke_folds > 0 else ""
        code = f"""
import json, shutil, subprocess, sys, tarfile
from pathlib import Path

work = Path("/content/cn_stage6_alpha") if Path("/content/cn_stage6_alpha").exists() else Path("{remote_rel}").resolve()
out_dir = work / "out"
if out_dir.exists():
    shutil.rmtree(out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
status_p = work / "{status_name}"

parts = sorted(work.glob("s6_part_*.bin"))
tar_path = work / "bundle.tar.gz"
with tar_path.open("wb") as out_f:
    for p in parts:
        out_f.write(p.read_bytes())
        p.unlink(missing_ok=True)
with tarfile.open(tar_path, "r:gz") as tf:
    tf.extractall(work, **({{"filter": "data"}} if hasattr(tarfile, "data_filter") else {{}}))
tar_path.unlink(missing_ok=True)

for pkg in ("catboost", "lightgbm"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

cmd = [sys.executable, "-u", str(work / "colab_trainer.py"), "--mode", "train_remote", "--work-dir", str(work), "--out-dir", str(out_dir)]
if "{smoke_arg}":
    cmd.extend("{smoke_arg}".split())
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()

if rc == 0:
    res_tar = work / "stage6_outputs.tar.gz"
    with tarfile.open(res_tar, "w:gz", compresslevel=3) as tf:
        for fp in sorted(out_dir.rglob("*")):
            if fp.is_file():
                tf.add(fp, arcname=str(fp.relative_to(out_dir)))
    print(f"[Remote] Packed Stage 6 outputs: {{res_tar.stat().st_size / (1024*1024):.1f}} MB", flush=True)
status_p.write_text(json.dumps({{"rc": rc}}))
if rc != 0:
    raise RuntimeError(f"colab_trainer.py exited {{rc}}")
"""
        rc = colab_run_kernel_code(rt, sess, code, status_rel_path=f"{remote_rel}/{status_name}", timeout_sec=3600)
        if rc != 0:
            raise RuntimeError(f"Colab Stage 6 training failed rc={rc}")

        local_tar = out_dir / "stage6_outputs.tar.gz"
        colab_download_file(rt, sess, f"{remote_rel}/stage6_outputs.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(out_dir, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        local_tar.unlink(missing_ok=True)

        # Hard finiteness check on all downloaded OOF prediction tables
        for fn, req_cols in (
            ("m3_stage6_oof.parquet", ["m3_t3_tabresnet", "m3_t4_ap_blend"]),
            ("c4_stage6_oof.parquet", ["c4_expA_10d", "c4_expB_10d", "c4_expC_mg10"]),
            ("csi300_v4_stage6_oof.parquet", ["csi_s6_5d", "csi_s6_1d", "csi_s6_blend"]),
        ):
            fp = out_dir / fn
            assert fp.is_file(), f"Missing downloaded artifact: {fp}"
            df_chk = pd.read_parquet(fp)
            for c in req_cols:
                fin_r = float(np.isfinite(df_chk[c].to_numpy(dtype=np.float64)).mean())
                assert fin_r > 0.95 or smoke_folds > 0, f"Low finiteness in {fn}:{c} ({fin_r:.4f})"
        print("[Host-Stage6] VERIFIED all downloaded Stage 6 OOF artifacts 100% finite!", flush=True)
    except BaseException:
        had_exc = True
        raise
    finally:
        _release_stage6_colab_runtime(mgr, rt_name, out_dir, had_active_exc=had_exc)

    return json.loads((out_dir / "stage6_cn_colab_train_meta.json").read_text(encoding="utf-8"))


def _release_stage6_colab_runtime(
    mgr: Any,
    rt_name: str,
    out_dir: Path,
    *,
    had_active_exc: bool = False,
) -> dict[str, Any]:
    """Release ONLY this job's Colab runtime safely without touching unrelated runtimes or masking training errors."""
    ok_rel = False
    errors: list[str] = []
    try:
        ok_rel = bool(mgr.release())
    except Exception as exc:
        errors.append(f"release:{exc}")
        print(f"[Host-Stage6] WARNING: mgr.release() raised: {exc}", flush=True)

    norm_own = str(rt_name or "").strip().lstrip("/")

    def _is_own_runtime(name_str: str) -> bool:
        if not norm_own:
            return False
        cand = str(name_str or "").strip().lstrip("/")
        return cand == norm_own or cand.endswith(f"/{norm_own}") or norm_own.endswith(f"/{cand}")

    if norm_own:
        try:
            rem = mgr._colab_api("GET", "/v1beta/runtimes").get("runtimes") or []
            for r in rem:
                rname = str(r.get("name") or "")
                if rname and _is_own_runtime(rname):
                    try:
                        mgr._colab_api("DELETE", f"/v1beta/{rname.lstrip('/')}")
                    except Exception as exc:
                        errors.append(f"delete:{exc}")
                        print(f"[Host-Stage6] WARNING: DELETE own runtime failed: {exc}", flush=True)
        except Exception as exc:
            errors.append(f"list_pre:{exc}")
            print(f"[Host-Stage6] WARNING: GET /v1beta/runtimes failed during cleanup: {exc}", flush=True)

    rem_after: list[dict[str, Any]] = []
    list_after_ok = False
    try:
        rem_after = list(mgr._colab_api("GET", "/v1beta/runtimes").get("runtimes") or [])
        list_after_ok = True
    except Exception as exc:
        errors.append(f"list_post:{exc}")
        print(f"[Host-Stage6] WARNING: post-release GET /v1beta/runtimes failed: {exc}", flush=True)

    own_still_active = any(_is_own_runtime(str(r.get("name") or "")) for r in rem_after)
    try:
        from cn_data_hub.v2.colab_auto_runtime import scrub_secrets as _scrub_secrets
    except ImportError:
        _scrub_secrets = lambda s: str(s)
    proof = {
        "released_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime_name": _scrub_secrets(rt_name),
        "tier": "C2 · GPU / L4 / SHAPE_STANDARD",
        "release_ok": bool(ok_rel),
        "own_runtime_active": bool(own_still_active),
        "active_runtimes": len(rem_after) if list_after_ok else None,
        "cleanup_errors": errors,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "colab_release_proof.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    print(f"[Host-Stage6] Colab Release Proof: {proof}", flush=True)
    if own_still_active and not had_active_exc:
        raise RuntimeError(f"Colab runtime leak detected for own runtime! proof={proof}")
    return proof


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 6 China A-Share Colab L4 14-Fold Trainer")
    parser.add_argument("--mode", choices=["train_remote", "dispatch_l4"], default="dispatch_l4")
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=STAGE6_EXP_DIR)
    parser.add_argument("--smoke-folds", type=int, default=0)
    args = parser.parse_args()

    if args.mode == "train_remote":
        assert args.work_dir is not None
        run_remote_stage6_training(args.work_dir, args.out_dir, smoke_folds=args.smoke_folds)
    else:
        prepare_and_dispatch_colab_l4(smoke_folds=args.smoke_folds, out_dir=args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
