"""SmallCap V2 — Standalone Deep Cross-Sectional Sequence Trainer (Colab A100 HIGHMEM / GPU / CPU).

100% standalone (imports ONLY stdlib, numpy, pandas, pyarrow, scipy, torch — ZERO qlib imports!).

Trains two orthogonal cross-sectional deep sequence architectures across 14 semi-annual Expanding
Walk-Forward folds (2020H1..2026H2) with strict >= 15 trading days (>= 22 calendar days) purge gaps:

1. SmallCapMasterNet (`master_open`, `master_szneut`):
   - Consumes strictly causal 20-day sequence [B, N, T=20, F] ([t-19..t]) + Day-T microstructure skip
     + 24-dim causal market/crowding regime gating (`small_cap_v2_regime.parquet`).
   - Uses Inducing-Point Set-Transformer Cross-Sectional Attention (ISAB with M=32 learnable
     market-factor prototypes) -> O(N*M) complexity, ZERO O(N^2) OOM even at N=2000 stocks!
   - Multi-head outputs for (`y_1d_open`, `y_3d_open`, `y_5d_open`, `y_3d_open_szneut`).

2. SmallCapGRUNet (`gru_open`, `gru_szneut`):
   - 2-layer Bi-GRU strictly over historical [t-19..t] window + Gated Residual Feature Gate
     + direct Day-T microstructure skip + cross-sectional latent demeaning.
   - Multi-head outputs for (`y_1d_open`, `y_3d_open`, `y_5d_open`, `y_3d_open_szneut`).

Loss:
   0.30 * (-Pearson_IC) + 0.20 * (-SoftSpearman_IC) + 0.50 * TopTail_ListNet
   (all O(N) / O(N*Q) — ZERO O(N^2) pairwise matrices at N=2000!).

Anti-leakage:
   - Per-fold train-only fit winsorization (0.5%/99.5%) + mean/std standardization + 0-imputation.
   - Strict >= 15 trading days AND >= 22 calendar days purge gaps between train/valid and valid/test.
   - Memory-efficient sparse-to-dense row_id_grid + flat float32 feature buffer (~1.6 GB for
     1,928 days x 2,000 stocks x 105 features), fitting cleanly in GPU VRAM or pinned CPU RAM.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pyarrow as pa  # noqa: F401  (explicit standalone parquet engine dependency)
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_SEEDS: tuple[int, ...] = (42, 102, 202)
DEFAULT_MODELS: tuple[str, ...] = ("master", "gru")
STEP_LEN: int = 20
MIN_PURGE_TRADING_DAYS: int = 15  # strictly between max(prev) and min(next)
TARGET_PURGE_TRADING_DAYS: int = 16  # exact parity with train_gbdt.py
MIN_PURGE_CALENDAR_DAYS: int = 22

TRAIN_TARGETS: tuple[str, ...] = (
    "y_1d_open",
    "y_3d_open",
    "y_5d_open",
    "y_3d_open_szneut",
)

OUTPUT_COLUMNS: tuple[str, ...] = (
    "date",
    "code",
    "master_open",
    "master_szneut",
    "gru_open",
    "gru_szneut",
    "deep_open_blend",
    "deep_szneut_blend",
)

NON_FEATURE_EXACT: set[str] = {
    "date",
    "datetime",
    "code",
    "instrument",
    "symbol",
    "fold",
    "board",
    "industry_id",
    "industry",
    "sector",
    "sw_industry",
    "circ_mv",
    "raw_open",
    "raw_close",
    "adj_open",
    "adj_close",
    "amount_yuan",
    "listed_days",
    "open",
    "high",
    "low",
    "close",
    "vwap",
    "volume",
    "vol_shares",
    "factor",
    "is_st",
    "pit_fin_risk",
    "elig_safe",
    "mv_rank_base",
    "mv_rank_safe",
    "in_bot400",
    "in_bot800",
    "in_bot1500",
    "in_train2000",
    "is_limit_up_t1_open",
    "is_limit_down_t1_open",
    "is_suspended_t1",
    "is_limit_up_t1",
    "is_limit_down_t1",
    "is_limit_up",
    "is_limit_down",
    "is_suspended",
    "y_1d_open",
    "y_3d_open",
    "y_5d_open",
    "y_10d_open",
    "y_5d_close",
    "y_1d_open_szneut",
    "y_3d_open_szneut",
    "y_5d_open_szneut",
    "y_3d_open_soft",
    "ann_date",
    "report_date",
    "pit_notice_date",
    "pit_report_date",
    "最新公告日期",
}

NON_FEATURE_PREFIXES: tuple[str, ...] = (
    "y_",
    "label",
    "fwd_",
    "ret_fwd",
    "target_",
    "is_limit_",
    "is_suspend",
    "raw_",
    "adj_",
    "next_",
    "pred_",
    "in_bot",
    "in_train",
    "mv_rank_",
)

NON_REGIME_EXACT: set[str] = {
    "date",
    "datetime",
    "index",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
}


# ---------------------------------------------------------------------------
# Device & AMP Utilities
# ---------------------------------------------------------------------------

def pick_device(force_device: str | None = None) -> torch.device:
    if force_device:
        return torch.device(force_device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_cuda_amp_config(device: torch.device) -> tuple[bool, torch.dtype, bool]:
    """Return (amp_enabled, amp_dtype, use_grad_scaler).

    - CUDA sm >= 8.0 (A100/L4/H100): bfloat16 (no GradScaler needed)
    - CUDA sm < 8.0 (T4 sm_75): float16 + GradScaler
    - CPU / MPS: float32 (AMP disabled)
    """
    if device.type != "cuda":
        return False, torch.float32, False
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8:
        return True, torch.bfloat16, False
    return True, torch.float16, True


# ---------------------------------------------------------------------------
# 14-Fold Semi-Annual Expanding Walk-Forward Splits with Strict Purge Gaps
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FoldSpec:
    fold_id: int
    name: str
    train_start: str
    train_end: str
    valid_start: str
    valid_end: str
    test_start: str
    test_end: str
    train_to_valid_strict_td_gap: int
    valid_to_test_strict_td_gap: int
    train_to_valid_cal_days: int
    valid_to_test_cal_days: int
    train_days: int
    valid_days: int
    test_days: int


def validate_fold_purge_gaps(
    fold: FoldSpec,
    cal: pd.DatetimeIndex,
    min_strict_td: int = MIN_PURGE_TRADING_DAYS,
    min_cal_days: int = MIN_PURGE_CALENDAR_DAYS,
) -> None:
    """Hard runtime assertion enforcing strict train->valid and valid->test purge gaps."""
    cal_sorted = pd.DatetimeIndex(sorted(cal.unique()))
    cal_map = {ts: i for i, ts in enumerate(cal_sorted)}

    tr_s = pd.Timestamp(fold.train_start)
    tr_e = pd.Timestamp(fold.train_end)
    va_s = pd.Timestamp(fold.valid_start)
    va_e = pd.Timestamp(fold.valid_end)
    te_s = pd.Timestamp(fold.test_start)
    te_e = pd.Timestamp(fold.test_end)

    assert tr_s <= tr_e < va_s <= va_e < te_s <= te_e, f"Fold {fold.name}: invalid date ordering"
    tv_td = cal_map[va_s] - cal_map[tr_e] - 1
    vt_td = cal_map[te_s] - cal_map[va_e] - 1
    tv_cal = int((va_s - tr_e).days)
    vt_cal = int((te_s - va_e).days)

    assert tv_td >= min_strict_td, f"Fold {fold.name}: train->valid td gap {tv_td} < {min_strict_td}"
    assert vt_td >= min_strict_td, f"Fold {fold.name}: valid->test td gap {vt_td} < {min_strict_td}"
    assert tv_cal >= min_cal_days, f"Fold {fold.name}: train->valid cal gap {tv_cal} < {min_cal_days}"
    assert vt_cal >= min_cal_days, f"Fold {fold.name}: valid->test cal gap {vt_cal} < {min_cal_days}"


def build_purged_folds(
    cal: pd.DatetimeIndex,
    min_strict_td: int = MIN_PURGE_TRADING_DAYS,
    target_strict_td: int = TARGET_PURGE_TRADING_DAYS,
    min_cal_days: int = MIN_PURGE_CALENDAR_DAYS,
    start_year: int = 2020,
    end_year: int = 2026,
) -> list[FoldSpec]:
    """Build 14 semi-annual Expanding Walk-Forward folds (2020H1..2026H2) per Spec Section 3.

    Exact date-for-date parity with train_gbdt.py:
    - Fold 1 (2020H1): train from cal[0] (2019-01-02), valid 40 trading days before purge gap.
    - Fold 2 (2020H2): train from cal[0], valid 50 trading days before purge gap.
    - Folds 3-14 (2021H1..2026H2): expanding train from cal[0], valid 105 trading days before purge gap.
    - Every fold enforces strictly >= 15 trading days (targeting 16) AND >= 22 calendar days on BOTH purge gaps.
    """
    cal = pd.DatetimeIndex(sorted(cal.unique()))
    cal_map = {ts: i for i, ts in enumerate(cal)}
    max_cal_ts = cal[-1]
    eff_td = max(min_strict_td, target_strict_td)

    specs: list[FoldSpec] = []
    fold_id = 1
    for yr in range(start_year, end_year + 1):
        for half in (1, 2):
            name = f"{yr}H{half}"
            if half == 1:
                nom_te_s = pd.Timestamp(f"{yr}-01-01")
                nom_te_e = pd.Timestamp(f"{yr}-06-30")
            else:
                nom_te_s = pd.Timestamp(f"{yr}-07-01")
                nom_te_e = min(pd.Timestamp(f"{yr}-12-31"), max_cal_ts)

            te_dates = cal[(cal >= nom_te_s) & (cal <= nom_te_e)]
            if len(te_dates) == 0:
                continue

            te_first_idx = cal_map[te_dates[0]]
            va_end_idx = te_first_idx - (eff_td + 1)
            while va_end_idx > 0 and (cal[te_first_idx] - cal[va_end_idx]).days < min_cal_days:
                va_end_idx -= 1
            assert va_end_idx > 0, f"Fold {name}: insufficient history for valid_end"

            if fold_id == 1:
                target_va_days = 40
            elif fold_id == 2:
                target_va_days = 50
            else:
                target_va_days = 105

            va_start_idx = va_end_idx - target_va_days + 1
            if va_start_idx <= eff_td + 10:
                # Fallback for very short synthetic calendars only
                min_tr_days = 60 if fold_id == 1 else 100
                max_va_days = max(20, va_end_idx - (min_tr_days + eff_td + 2))
                va_len = min(target_va_days, max_va_days)
                va_start_idx = max(0, va_end_idx - (va_len - 1))

            tr_end_idx = va_start_idx - (eff_td + 1)
            while tr_end_idx > 0 and (cal[va_start_idx] - cal[tr_end_idx]).days < min_cal_days:
                tr_end_idx -= 1
            assert tr_end_idx >= 30, f"Fold {name}: insufficient history for train_end ({tr_end_idx})"

            tr_dates = cal[: tr_end_idx + 1]
            va_dates = cal[va_start_idx : va_end_idx + 1]

            tv_strict_td = cal_map[va_dates[0]] - cal_map[tr_dates[-1]] - 1
            vt_strict_td = cal_map[te_dates[0]] - cal_map[va_dates[-1]] - 1
            tv_cal_days = int((va_dates[0] - tr_dates[-1]).days)
            vt_cal_days = int((te_dates[0] - va_dates[-1]).days)

            spec = FoldSpec(
                fold_id=fold_id,
                name=name,
                train_start=str(tr_dates[0].date()),
                train_end=str(tr_dates[-1].date()),
                valid_start=str(va_dates[0].date()),
                valid_end=str(va_dates[-1].date()),
                test_start=str(te_dates[0].date()),
                test_end=str(te_dates[-1].date()),
                train_to_valid_strict_td_gap=int(tv_strict_td),
                valid_to_test_strict_td_gap=int(vt_strict_td),
                train_to_valid_cal_days=tv_cal_days,
                valid_to_test_cal_days=vt_cal_days,
                train_days=int(len(tr_dates)),
                valid_days=int(len(va_dates)),
                test_days=int(len(te_dates)),
            )
            validate_fold_purge_gaps(spec, cal, min_strict_td=min_strict_td, min_cal_days=min_cal_days)
            specs.append(spec)
            fold_id += 1
    return specs


def select_folds(folds: list[FoldSpec], folds_arg: str) -> list[FoldSpec]:
    if not folds_arg.strip():
        return folds
    tokens = [tok.strip() for tok in folds_arg.split(",") if tok.strip()]
    wanted_ids: set[int] = set()
    wanted_names: set[str] = set()
    for tok in tokens:
        if "-" in tok and all(p.strip().isdigit() for p in tok.split("-", 1)):
            lo, hi = (int(p.strip()) for p in tok.split("-", 1))
            wanted_ids.update(range(lo, hi + 1))
        elif tok.isdigit():
            wanted_ids.add(int(tok))
        else:
            wanted_names.add(tok.upper())
    selected = [f for f in folds if f.fold_id in wanted_ids or f.name.upper() in wanted_names]
    if not selected:
        raise ValueError(f"No folds matched --folds={folds_arg!r}; available: {[f.name for f in folds]}")
    return selected


# ---------------------------------------------------------------------------
# Dataset Loading & Strict Anti-Leakage Normalization
# ---------------------------------------------------------------------------

def _normalize_dataset_df(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.index, pd.MultiIndex):
        names = list(df.index.names)
        if len(names) == 2:
            df = df.reset_index()
    if "datetime" in df.columns and "date" not in df.columns:
        df = df.rename(columns={"datetime": "date"})
    if "instrument" in df.columns and "code" not in df.columns:
        df = df.rename(columns={"instrument": "code"})
    if "symbol" in df.columns and "code" not in df.columns:
        df = df.rename(columns={"symbol": "code"})

    assert "date" in df.columns and "code" in df.columns, f"Dataset must contain date & code columns, got {list(df.columns)[:10]}"
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df["code"] = df["code"].astype(str)
    if not df[["date", "code"]].equals(df[["date", "code"]].sort_values(["date", "code"])):
        df = df.sort_values(["date", "code"]).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)
    return df


def _extract_meta_feature_list(meta: dict[str, Any]) -> list[str]:
    if not isinstance(meta, dict):
        return []
    schema = meta.get("schema", {}) if isinstance(meta.get("schema"), dict) else {}
    for container in (meta, schema):
        if isinstance(container.get("feature_cols"), list) and len(container["feature_cols"]) > 0:
            return list(container["feature_cols"])
        if isinstance(container.get("features"), list) and len(container["features"]) > 0:
            return list(container["features"])
        for grp_key in ("feature_groups", "features_by_group", "groups"):
            grps = container.get(grp_key)
            if isinstance(grps, dict):
                out: list[str] = []
                seen: set[str] = set()
                for cols in grps.values():
                    if isinstance(cols, list):
                        for c in cols:
                            if c not in seen:
                                out.append(c)
                                seen.add(c)
                if out:
                    return out
    return []


def is_valid_feature_col(df: pd.DataFrame, col: str) -> bool:
    if col not in df.columns:
        return False
    cl = col.lower()
    if col in NON_FEATURE_EXACT or cl in NON_FEATURE_EXACT:
        return False
    if any(cl.startswith(p) for p in NON_FEATURE_PREFIXES):
        return False
    if pd.api.types.is_bool_dtype(df[col]):
        return False
    if not pd.api.types.is_numeric_dtype(df[col]):
        return False
    return True


def load_small_cap_dataset_and_regime(
    data_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str], dict[str, Any]]:
    """Load small_cap_v2_dataset.parquet, small_cap_v2_regime.parquet, and small_cap_v2_meta.json."""
    ds_path = data_dir / "small_cap_v2_dataset.parquet"
    reg_path = data_dir / "small_cap_v2_regime.parquet"
    meta_path = data_dir / "small_cap_v2_meta.json"

    if not ds_path.exists():
        raise FileNotFoundError(f"Missing dataset parquet: {ds_path}")
    if not reg_path.exists():
        raise FileNotFoundError(f"Missing regime parquet: {reg_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    df = _normalize_dataset_df(pd.read_parquet(ds_path))

    # Filter strictly to in_train2000 if mask exists and has any False entries
    if "in_train2000" in df.columns:
        mask_tr2k = df["in_train2000"].fillna(False).to_numpy(dtype=bool)
        if not mask_tr2k.all():
            df = df.loc[mask_tr2k].reset_index(drop=True)

    meta_cands = _extract_meta_feature_list(meta)
    cands = meta_cands if meta_cands else list(df.columns)
    feature_cols = [c for c in cands if is_valid_feature_col(df, c)]
    assert len(feature_cols) >= 4, f"Too few valid feature columns discovered: {len(feature_cols)}"

    for tc in TRAIN_TARGETS:
        assert tc in df.columns, f"Missing required target column: {tc}"

    reg = pd.read_parquet(reg_path)
    if isinstance(reg.index, pd.DatetimeIndex) or reg.index.name in ("date", "datetime"):
        reg = reg.reset_index()
    if "datetime" in reg.columns and "date" not in reg.columns:
        reg = reg.rename(columns={"datetime": "date"})
    elif "index" in reg.columns and "date" not in reg.columns:
        reg = reg.rename(columns={"index": "date"})
    assert "date" in reg.columns, f"Regime parquet missing date index/column: {list(reg.columns)}"
    reg["date"] = pd.to_datetime(reg["date"]).dt.tz_localize(None)
    reg = reg.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)

    regime_cands = meta.get("regime_cols") if isinstance(meta.get("regime_cols"), list) else list(reg.columns)
    regime_cols = [
        c
        for c in regime_cands
        if c in reg.columns
        and c not in NON_REGIME_EXACT
        and c.lower() not in NON_REGIME_EXACT
        and not pd.api.types.is_bool_dtype(reg[c])
        and pd.api.types.is_numeric_dtype(reg[c])
    ]
    assert len(regime_cols) >= 1, f"No valid numeric regime columns discovered in {reg_path}"

    return df, reg, feature_cols, regime_cols, meta


def fit_transform_fold_features(
    x_raw: np.ndarray,
    train_row_mask: np.ndarray,
    prepend_zero_row: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Strict train-only winsorization (0.5%/99.5%) + mean/std standardization + clip[-5, 5] + 0-impute.

    Anti-leakage & Fold-1 unobserved-feature guard:
      Any feature with < 20 finite observations OR near-zero variance (std <= 1e-7) in the train
      split is marked inactive and kept strictly 0.0 across ALL rows (train, valid, and test) of
      the fold, preventing unobserved features (e.g. PIT fundamentals appearing mid-Fold-1) from
      injecting unscaled raw values into untrained weights.

    Also appends 1 strictly row-local feature completeness ratio (`non_nan_frac`), standardized
    strictly on train_row_mask (or left 0.0 if constant in train).
    When `prepend_zero_row=True`, row 0 is a zero sentinel row and transformed rows start at index 1.
    """
    n_rows, n_feat = x_raw.shape
    non_nan_frac = np.isfinite(x_raw).mean(axis=1).astype(np.float32)

    q_low = np.zeros(n_feat, dtype=np.float32)
    q_high = np.zeros(n_feat, dtype=np.float32)
    means = np.zeros(n_feat, dtype=np.float32)
    stds = np.ones(n_feat, dtype=np.float32)
    active_col = np.ones(n_feat, dtype=bool)

    n_all_nan_tr = 0
    n_const_tr = 0
    for j in range(n_feat):
        col_tr = x_raw[train_row_mask, j]
        fin = col_tr[np.isfinite(col_tr)]
        if fin.size < 20:
            active_col[j] = False
            n_all_nan_tr += 1
            continue
        ql, qh = np.quantile(fin, [0.005, 0.995])
        if qh <= ql:
            ql, qh = float(fin.min()), float(fin.max())
        clipped = np.clip(fin, ql, qh)
        mu = float(clipped.mean())
        sd = float(clipped.std())
        if not np.isfinite(sd) or sd <= 1e-7:
            active_col[j] = False
            n_const_tr += 1
            continue
        q_low[j] = float(ql)
        q_high[j] = float(qh)
        means[j] = mu
        stds[j] = sd

    # Allocate compact float32 buffer once (avoiding extra 2 GB copy when prepend_zero_row=True)
    offset = 1 if prepend_zero_row else 0
    x_out = np.zeros((n_rows + offset, n_feat + 1), dtype=np.float32)
    x_view = x_out[offset:]
    for j in range(n_feat):
        if not active_col[j]:
            # Strictly 0.0 across train/valid/test for unobserved or constant-in-train features
            continue
        col = x_raw[:, j]
        fin_mask = np.isfinite(col)
        if fin_mask.any():
            vals = np.clip(col[fin_mask], q_low[j], q_high[j])
            vals = (vals - means[j]) / (stds[j] + 1e-6)
            x_view[fin_mask, j] = np.clip(vals, -5.0, 5.0)

    f_tr = non_nan_frac[train_row_mask]
    f_mu = float(f_tr.mean()) if f_tr.size > 0 else 1.0
    f_sd = float(f_tr.std()) if f_tr.size > 0 else 0.0
    if np.isfinite(f_sd) and f_sd > 1e-6:
        x_view[:, n_feat] = np.clip((non_nan_frac - f_mu) / f_sd, -5.0, 5.0)

    stats = {
        "train_rows": int(train_row_mask.sum()),
        "n_raw_features": int(n_feat),
        "n_model_features": int(n_feat + 1),
        "n_all_nan_in_train": int(n_all_nan_tr),
        "n_const_in_train": int(n_const_tr),
        "n_inactive_in_train": int((~active_col).sum()),
    }
    return x_out, stats


def fit_transform_fold_regime(
    mkt_raw: np.ndarray,
    train_day_mask: np.ndarray,
) -> np.ndarray:
    """Strict train-days-only winsorization (0.5%/99.5%) + standardize + clip[-5, 5] + 0-impute.

    Columns with < 10 finite train observations or std <= 1e-7 in train are kept strictly 0.0
    for the entire fold.
    """
    n_days, d_mkt = mkt_raw.shape
    out = np.zeros((n_days, d_mkt), dtype=np.float32)
    for j in range(d_mkt):
        col_tr = mkt_raw[train_day_mask, j]
        fin = col_tr[np.isfinite(col_tr)]
        if fin.size < 10:
            continue
        ql, qh = np.quantile(fin, [0.005, 0.995])
        if qh <= ql:
            ql, qh = float(fin.min()), float(fin.max())
        clipped = np.clip(fin, ql, qh)
        mu = float(clipped.mean())
        sd = float(clipped.std())
        if not np.isfinite(sd) or sd <= 1e-7:
            continue

        col = mkt_raw[:, j]
        fin_mask = np.isfinite(col)
        if fin_mask.any():
            vals = np.clip(col[fin_mask], ql, qh)
            out[fin_mask, j] = np.clip((vals - mu) / (sd + 1e-6), -5.0, 5.0)
    return out


# ---------------------------------------------------------------------------
# Memory-Efficient Sparse-to-Dense Sequence Panel (~1.6 GB for 1928d x 2000 x 105)
# ---------------------------------------------------------------------------

class CompactDailySequencePanel:
    """Memory-efficient sparse-to-dense 20-day sequence lookup panel.

    Instead of materializing a wasteful (D, S_total~5000, F) dense tensor (~3.7 GB), stores:
      - x_rows: (M_active + 1, F) float32 (~1.52 GB for 3.6M active rows x 106 feats; row 0 = zeros)
      - y_rows: {target_name: (M_active + 1,) float32} (~57 MB total; row 0 = NaN)
      - row_id_grid: (D + L - 1, S_total + 1) int32 (~39 MB; maps (t + pad_t, s) -> active row_id or 0)

    For day `d`, the 20-day sequence window accesses row_id_grid[d .. d + L - 1, active_stocks(d)],
    which corresponds EXACTLY to calendar days [d - (L - 1) .. d] — strictly causal!

    Places `x_rows` directly on CUDA GPU when free VRAM is ample (>= 6 GB), else keeps `x_rows`
    in pinned CPU memory and streams per-batch slices to GPU with non_blocking=True.
    """

    def __init__(
        self,
        x_norm_rows: np.ndarray,
        row_t: np.ndarray,
        row_s: np.ndarray,
        n_days: int,
        n_stocks_total: int,
        mkt_grid: np.ndarray,
        target_rows: dict[str, np.ndarray],
        active_stocks_per_day: list[np.ndarray],
        device: torch.device,
        step_len: int = STEP_LEN,
        force_cpu_storage: bool = False,
        x_has_zero_sentinel: bool = False,
    ):
        assert x_norm_rows.ndim == 2
        f_dim = x_norm_rows.shape[1]
        m_active = len(row_t)
        assert len(row_s) == m_active
        assert mkt_grid.shape[0] == n_days
        if x_has_zero_sentinel:
            assert x_norm_rows.shape[0] == m_active + 1
            x_buf = x_norm_rows
        else:
            assert x_norm_rows.shape[0] == m_active
            x_buf = np.zeros((m_active + 1, f_dim), dtype=np.float32)
            if m_active > 0:
                x_buf[1:] = x_norm_rows

        self.n_days = n_days
        self.n_stocks_total = n_stocks_total
        self.n_feat = f_dim
        self.d_mkt = mkt_grid.shape[1]
        self.step_len = step_len
        self.pad_t = step_len - 1
        self.device = device
        self.active_stocks = active_stocks_per_day

        # Build compact int32 lookup table: row 0 is zero-feature / NaN-target sentinel
        row_id_grid = np.zeros((n_days + self.pad_t, n_stocks_total + 1), dtype=np.int32)
        if m_active > 0:
            row_id_grid[row_t + self.pad_t, row_s] = np.arange(1, m_active + 1, dtype=np.int32)

        # Decide storage device for x_rows (GPU-resident on A100/L4/T4; CPU pinned fallback if VRAM low)
        x_bytes = x_buf.nbytes
        store_on_gpu = False
        if device.type == "cuda" and not force_cpu_storage:
            free_bytes, _ = torch.cuda.mem_get_info(device)
            # Keep at least 6 GB headroom for model activations & gradients
            if free_bytes > x_bytes + 6 * 1024**3:
                store_on_gpu = True
        self.x_on_gpu = store_on_gpu

        storage_device = device if store_on_gpu else torch.device("cpu")
        x_tensor = torch.from_numpy(x_buf)
        if store_on_gpu:
            self.x_rows_t = x_tensor.to(device, non_blocking=True)
        else:
            self.x_rows_t = x_tensor.pin_memory() if device.type == "cuda" else x_tensor

        self.row_id_grid_t = torch.from_numpy(row_id_grid).to(storage_device)

        # Targets are tiny (~14 MB each) — always keep on compute device
        self.y_rows_t: dict[str, torch.Tensor] = {}
        for name, arr in target_rows.items():
            y_buf = np.full(m_active + 1, np.nan, dtype=np.float32)
            if m_active > 0:
                y_buf[1:] = arr
            self.y_rows_t[name] = torch.from_numpy(y_buf).to(device)

        # Per-day active stock index matrix & valid mask
        counts_arr = np.array([len(a) for a in active_stocks_per_day], dtype=np.int32)
        n_max = int(counts_arr.max()) if len(counts_arr) > 0 else 1
        stk_idx_pad = np.full((n_days, n_max), n_stocks_total, dtype=np.int64)
        valid_pad = np.zeros((n_days, n_max), dtype=bool)
        for ti, stks in enumerate(active_stocks_per_day):
            c = len(stks)
            if c > 0:
                stk_idx_pad[ti, :c] = stks
                valid_pad[ti, :c] = True

        self.counts_np = counts_arr
        self.mkt_t = torch.from_numpy(mkt_grid.astype(np.float32, copy=False)).to(device)
        self.stk_idx_store_t = torch.from_numpy(stk_idx_pad).to(storage_device)
        self.valid_t = torch.from_numpy(valid_pad).to(device)
        self.offsets_store_t = torch.arange(step_len, device=storage_device, dtype=torch.long)
        self.storage_device = storage_device

    def memory_profile_mb(self) -> dict[str, float]:
        x_mb = self.x_rows_t.element_size() * self.x_rows_t.nelement() / (1024**2)
        grid_mb = self.row_id_grid_t.element_size() * self.row_id_grid_t.nelement() / (1024**2)
        y_mb = sum(t.element_size() * t.nelement() for t in self.y_rows_t.values()) / (1024**2)
        return {
            "x_rows_mb": round(x_mb, 2),
            "row_id_grid_mb": round(grid_mb, 2),
            "y_rows_mb": round(y_mb, 2),
            "total_mb": round(x_mb + grid_mb + y_mb, 2),
            "x_on_gpu": bool(self.x_on_gpu),
        }

    def get_batch(
        self,
        day_indices: np.ndarray | list[int],
        target_names: tuple[str, ...] = (),
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], torch.Tensor, list[int]]:
        """Return strictly causal (x_b [B, N_b, L, F], m_b [B, D_mkt], y_dict, v_b [B, N_b], counts)."""
        day_arr = np.asarray(day_indices, dtype=np.int64)
        counts = self.counts_np[day_arr].tolist()
        n_b = max(counts) if counts else 1

        d_store = torch.as_tensor(day_arr, device=self.storage_device, dtype=torch.long)
        # t_win maps day d to [d, d+1, ..., d+L-1] in padded grid -> calendar days [d-(L-1) .. d]!
        t_win = d_store.unsqueeze(1) + self.offsets_store_t.unsqueeze(0)  # (B, L)
        stks_store = self.stk_idx_store_t[d_store, :n_b]                   # (B, N_b)

        # (B, N_b, L) active row indices (0 where missing/padded)
        r_ids = self.row_id_grid_t[t_win.unsqueeze(1), stks_store.unsqueeze(2)].long()
        x_b = self.x_rows_t[r_ids]  # (B, N_b, L, F)
        if x_b.device != self.device:
            x_b = x_b.to(self.device, non_blocking=True)

        d_dev = torch.as_tensor(day_arr, device=self.device, dtype=torch.long)
        m_b = self.mkt_t[d_dev]
        v_b = self.valid_t[d_dev, :n_b]

        y_dict: dict[str, torch.Tensor] = {}
        if target_names:
            # Day-T active row ids are simply the last step of r_ids!
            r_day_t = r_ids[:, :, -1]
            if r_day_t.device != self.device:
                r_day_t = r_day_t.to(self.device, non_blocking=True)
            for tn in target_names:
                y_dict[tn] = self.y_rows_t[tn][r_day_t]

        return x_b, m_b, y_dict, v_b, counts


# ---------------------------------------------------------------------------
# O(N) / O(N*Q) Composite Top-Tail Loss (Zero O(N^2) Memory at N=2000!)
# ---------------------------------------------------------------------------

def _exact_cs_rank_pct(y: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Exact cross-sectional rank percentile in [0, 1] per day."""
    with torch.no_grad():
        B, N = y.shape
        y_safe = y.masked_fill(~valid_mask, -1e9)
        order = torch.argsort(y_safe, dim=-1, descending=False)
        ranks = torch.zeros_like(y)
        arange_n = torch.arange(N, device=y.device, dtype=y.dtype).unsqueeze(0).expand(B, N)
        ranks.scatter_(1, order, arange_n)
        cnt = valid_mask.sum(dim=-1, keepdim=True).float().clamp(min=2.0)
        n_invalid = float(N) - cnt
        pct = ((ranks - n_invalid) / (cnt - 1.0)).clamp(0.0, 1.0)
        return pct * valid_mask.float()


def _fast_soft_rank_pct(
    s_z: torch.Tensor,
    valid_mask: torch.Tensor,
    n_anchors: int = 64,
    tau: float = 0.5,
) -> torch.Tensor:
    """Differentiable O(N * Q) quantile-anchor soft rank approximation to exact O(N^2) soft rank.

    Computes E_{q ~ F_emp}[sigmoid((s_i - detach(q)) / tau)] over Q=64 empirical quantiles of valid
    scores per day -> >0.9998 correlation with exact O(N^2) soft rank at 31x lower memory/compute.
    """
    B, N = s_z.shape
    mf = valid_mask.float()
    q_eff = min(n_anchors, max(N, 2))
    with torch.no_grad():
        # Push invalid entries to +inf so valid scores occupy [0 .. cnt-1] after ascending sort
        s_sort_in = s_z.masked_fill(~valid_mask, 1e9)
        s_sorted, _ = torch.sort(s_sort_in, dim=-1, descending=False)
        cnt = valid_mask.sum(dim=-1, keepdim=True).float().clamp(min=2.0)  # (B, 1)
        u = (torch.arange(q_eff, device=s_z.device, dtype=torch.float32) + 0.5) / float(q_eff)
        idx = torch.floor(u.unsqueeze(0) * cnt).long().clamp(min=0, max=N - 1)  # (B, Q)
        anchors = torch.gather(s_sorted, 1, idx).detach()  # (B, Q)

    diff = (s_z.unsqueeze(2) - anchors.unsqueeze(1)) / tau  # (B, N, Q)
    r_soft = torch.sigmoid(diff).mean(dim=-1) * mf          # (B, N)
    return r_soft


def top_tail_listnet_loss(
    s_z: torch.Tensor,
    y_z: torch.Tensor,
    y_pct: torch.Tensor,
    valid_mask: torch.Tensor,
    tau_y: float = 0.035,
    tau_s_kl: float = 0.50,
    tau_s_exp: float = 0.45,
) -> torch.Tensor:
    """Pure O(N) temperature-sharpened Top-5% Tail ListNet loss.

    Combines two complementary top-5% tail monotonicity objectives:
      1. Top-5% Target-Weighted ListNet KL: q_top5 = softmax(y_pct / 0.035) places ~76% mass in top 5%
         and ~94% in top 10% (immune to single-stock return outliers), pulling all true top-5% winners up.
      2. Temperature-Sharpened Expected Top-5% Return: p_top = softmax(s_z / 0.45) focuses portfolio weight
         on the model's own top-5% predicted names, heavily penalizing false-positive mines (D10-drop).
    """
    neg_inf = torch.tensor(-1e9, device=s_z.device, dtype=s_z.dtype)
    s_masked = torch.where(valid_mask, s_z, neg_inf)
    yp_masked = torch.where(valid_mask, y_pct, neg_inf)

    # 1. Top-5% Target-Weighted ListNet KL (normalized by log(cnt) so scale is ~O(1) for any N)
    with torch.no_grad():
        q_target = torch.softmax(yp_masked / tau_y, dim=-1)
        q_log_q = (q_target * torch.log(q_target.clamp(min=1e-12))).sum(dim=-1)
        cnt = valid_mask.sum(dim=-1).float().clamp(min=2.0)
        log_scale = torch.log(cnt).clamp(min=1.0)

    log_p = F.log_softmax(s_masked / tau_s_kl, dim=-1)
    kl_div = (q_log_q - (q_target * log_p).sum(dim=-1)) / log_scale
    loss_kl = kl_div.mean()

    # 2. Temperature-Sharpened Expected Return of Model's Top-5% Picks
    p_top = torch.softmax(s_masked / tau_s_exp, dim=-1)
    loss_exp = -(p_top * y_z).sum(dim=-1).mean()

    return 0.50 * loss_kl + 0.50 * loss_exp


def composite_top_tail_loss(
    score: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    min_valid_stocks: int = 20,
    w_pearson: float = 0.30,
    w_spearman: float = 0.20,
    w_toptail: float = 0.50,
    n_rank_anchors: int = 64,
) -> torch.Tensor:
    """Composite Top-Tail Cross-Sectional Loss:
       0.30 * (-Pearson_IC) + 0.20 * (-SoftSpearman_IC) + 0.50 * TopTail_ListNet

    Strictly O(N * Q) with Q=64 — ZERO O(N^2) matrices even at N=2000!
    Completely NaN-safe via torch.where masking before arithmetic.
    """
    score = score.float()
    target = target.float()
    valid_mask = valid_mask & torch.isfinite(target) & torch.isfinite(score)

    cnt = valid_mask.sum(dim=-1)
    good_days = cnt >= min_valid_stocks
    if not good_days.any():
        return (torch.where(torch.isfinite(score), score, torch.zeros_like(score)) * 0.0).sum()

    s_raw = score[good_days]
    y_raw = target[good_days]
    m = valid_mask[good_days]
    mf = m.float()
    cnt_f = mf.sum(dim=-1, keepdim=True).clamp(min=1.0)

    zeros = torch.zeros_like(s_raw)
    s = torch.where(m, s_raw, zeros)
    y = torch.where(m, y_raw, zeros)

    s_mu = s.sum(dim=-1, keepdim=True) / cnt_f
    y_mu = y.sum(dim=-1, keepdim=True) / cnt_f
    s_c = (s - s_mu) * mf
    y_c = (y - y_mu) * mf

    s_std = torch.sqrt((s_c * s_c).sum(dim=-1, keepdim=True) / cnt_f + 1e-6)
    y_std = torch.sqrt((y_c * y_c).sum(dim=-1, keepdim=True) / cnt_f + 1e-6)

    # 1. Pearson Cross-Sectional IC (0.30)
    cov = (s_c * y_c).sum(dim=-1) / cnt_f.squeeze(-1)
    pearson_ic = cov / (s_std.squeeze(-1) * y_std.squeeze(-1) + 1e-6)
    loss_pearson = -pearson_ic.mean()

    s_z = ((s_c / (s_std + 1e-4)).clamp(-6.0, 6.0)) * mf
    y_z = ((y_c / (y_std + 1e-4)).clamp(-5.0, 5.0)) * mf
    y_pct = _exact_cs_rank_pct(y, m)

    # 2. O(N*Q) Differentiable Soft-Spearman IC (0.20)
    r_soft = _fast_soft_rank_pct(s_z, m, n_anchors=n_rank_anchors, tau=0.5)
    rs_mu = (r_soft * mf).sum(dim=-1, keepdim=True) / cnt_f
    yp_mu = (y_pct * mf).sum(dim=-1, keepdim=True) / cnt_f
    rs_c = (r_soft - rs_mu) * mf
    yp_c = (y_pct - yp_mu) * mf
    rs_std = torch.sqrt((rs_c * rs_c).sum(dim=-1) / cnt_f.squeeze(-1) + 1e-6)
    yp_std = torch.sqrt((yp_c * yp_c).sum(dim=-1) / cnt_f.squeeze(-1) + 1e-6)
    soft_spearman = ((rs_c * yp_c).sum(dim=-1) / cnt_f.squeeze(-1)) / (rs_std * yp_std + 1e-6)
    loss_spearman = -soft_spearman.mean()

    # 3. O(N) Top-5% Tail ListNet Loss (0.50)
    loss_toptail = top_tail_listnet_loss(s_z, y_z, y_pct, m)

    # Tiny L2 regularization on raw scale to prevent unbounded logit drift
    reg = 1e-4 * (s * s).sum() / mf.sum().clamp(min=1.0)
    return w_pearson * loss_pearson + w_spearman * loss_spearman + w_toptail * loss_toptail + reg


@torch.no_grad()
def _gpu_batch_spearman_ic(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    min_valid_stocks: int = 20,
) -> list[float]:
    m = valid_mask & torch.isfinite(pred) & torch.isfinite(target)
    cnt = m.sum(dim=-1)
    good = cnt >= min_valid_stocks
    if not good.any():
        return []
    p = pred[good].float()
    y = target[good].float()
    mg = m[good]
    pr = _exact_cs_rank_pct(p, mg)
    yr = _exact_cs_rank_pct(y, mg)
    mf = mg.float()
    cf = mf.sum(dim=-1, keepdim=True).clamp(min=1.0)
    pc = (pr - pr.sum(dim=-1, keepdim=True) / cf) * mf
    yc = (yr - yr.sum(dim=-1, keepdim=True) / cf) * mf
    denom = torch.sqrt((pc * pc).sum(dim=-1) * (yc * yc).sum(dim=-1) + 1e-12)
    ics = ((pc * yc).sum(dim=-1) / denom).cpu().tolist()
    return [float(x) for x in ics if math.isfinite(x)]


@torch.no_grad()
def _gpu_cs_zscore(score: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    s = score.float()
    m = valid_mask & torch.isfinite(s)
    mf = m.float()
    cf = mf.sum(dim=-1, keepdim=True).clamp(min=1.0)
    s_clean = torch.where(m, s, torch.zeros_like(s))
    mu = s_clean.sum(dim=-1, keepdim=True) / cf
    c = (s_clean - mu) * mf
    sd = torch.sqrt((c * c).sum(dim=-1, keepdim=True) / cf + 1e-8)
    return torch.where(m, c / sd, torch.zeros_like(s))


def _cs_zscore_1d(arr: np.ndarray) -> np.ndarray:
    fin = np.isfinite(arr)
    out = np.zeros_like(arr, dtype=np.float32)
    if fin.sum() < 2:
        return out
    vals = arr[fin]
    sd = float(vals.std())
    if sd < 1e-8:
        return out
    out[fin] = ((vals - float(vals.mean())) / sd).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Model 1: SmallCapMasterNet (O(N*M) Inducing-Point Set-Transformer + Regime Gating)
# ---------------------------------------------------------------------------

class MultiHeadCrossAttention(nn.Module):
    """Explicit O(N_q * N_kv) multi-head cross-attention with float32 softmax (AMP-safe, zero O(N^2))."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.25):
        super().__init__()
        assert d_model % nhead == 0, f"d_model={d_model} must be divisible by nhead={nhead}"
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        kv_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        q_in: [B, N_q, D]
        kv_in: [B, N_kv, D]
        kv_valid_mask: [B, N_kv] bool (True = valid, False = masked padding)
        """
        B, N_q, D = q_in.shape
        N_kv = kv_in.shape[1]

        q = self.q_proj(q_in).view(B, N_q, self.nhead, self.head_dim).transpose(1, 2)    # [B, H, N_q, d]
        k = self.k_proj(kv_in).view(B, N_kv, self.nhead, self.head_dim).transpose(1, 2)  # [B, H, N_kv, d]
        v = self.v_proj(kv_in).view(B, N_kv, self.nhead, self.head_dim).transpose(1, 2)  # [B, H, N_kv, d]

        # Attention logits are [B, H, N_q, N_kv] where one side is M=32 -> tiny & exact float32 softmax!
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
        if kv_valid_mask is not None:
            mask_exp = kv_valid_mask.view(B, 1, 1, N_kv)
            scores = scores.masked_fill(~mask_exp, -1e9)
            attn = torch.softmax(scores, dim=-1)
            # Zero-guard rows where all keys were masked
            any_valid = kv_valid_mask.any(dim=-1).view(B, 1, 1, 1).float()
            attn = attn * any_valid
        else:
            attn = torch.softmax(scores, dim=-1)

        attn = self.attn_drop(attn).to(v.dtype)
        out = torch.matmul(attn, v)  # [B, H, N_q, d]
        out = out.transpose(1, 2).contiguous().view(B, N_q, D)
        return self.out_proj(out)


class InducingPointCrossSectionalBlock(nn.Module):
    """Set-Transformer Induced Set Attention Block (ISAB) with M=32 learnable market-factor prototypes.

    Complexity: O(N * M) time and memory instead of O(N^2) — 62.5x smaller than stock-to-stock attention
    at N=2000, M=32, completely eliminating O(N^2) OOM!
    """

    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        num_inducing: int = 32,
        d_mkt: int | None = None,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.num_inducing = num_inducing
        self.d_model = d_model

        # M learnable cross-sectional market-factor prototypes
        self.inducing_points = nn.Parameter(torch.randn(1, num_inducing, d_model) * (d_model ** -0.5))
        self.mkt_proto_shift = (
            nn.Sequential(
                nn.Linear(d_mkt, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            if d_mkt is not None
            else None
        )
        if self.mkt_proto_shift is not None:
            nn.init.zeros_(self.mkt_proto_shift[-1].bias)
            nn.init.normal_(self.mkt_proto_shift[-1].weight, std=0.02)

        # Stage 1: N stocks -> M prototypes
        self.norm_i1 = nn.LayerNorm(d_model)
        self.norm_x1 = nn.LayerNorm(d_model)
        self.attn_to_proto = MultiHeadCrossAttention(d_model, nhead, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm_h1 = nn.LayerNorm(d_model)
        self.ffn_proto = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

        # Stage 2: M prototypes -> N stocks
        self.norm_x2 = nn.LayerNorm(d_model)
        self.norm_h2 = nn.LayerNorm(d_model)
        self.attn_to_stock = MultiHeadCrossAttention(d_model, nhead, dropout=dropout)
        self.drop2 = nn.Dropout(dropout)
        self.norm_y = nn.LayerNorm(d_model)
        self.ffn_stock = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        mkt_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x: [B, N, D], valid_mask: [B, N], mkt_t: [B, D_mkt] -> [B, N, D]."""
        B = x.shape[0]
        proto = self.inducing_points.expand(B, -1, -1)
        if self.mkt_proto_shift is not None and mkt_t is not None:
            proto = proto + self.mkt_proto_shift(mkt_t).unsqueeze(1)

        # Stage 1: stocks -> M market-factor prototypes (O(N * M))
        h = proto + self.drop1(self.attn_to_proto(self.norm_i1(proto), self.norm_x1(x), kv_valid_mask=valid_mask))
        h = h + self.ffn_proto(self.norm_h1(h))

        # Stage 2: M market-factor prototypes -> stocks (O(N * M))
        y = x + self.drop2(self.attn_to_stock(self.norm_x2(x), self.norm_h2(h), kv_valid_mask=None))
        y = y + self.ffn_stock(self.norm_y(y))

        return y * valid_mask.unsqueeze(-1).to(y.dtype)


class SmallCapMasterNet(nn.Module):
    """SmallCap V2 Market-Guided Inducing-Point Cross-Sectional Transformer.

    - Consumes 20-day historical sequence [B, N, T=20, F] (strictly [t-19..t])
    - Day-T microstructure skip (Day-T level + 1-day delta)
    - Causal 24-dim regime gating (`small_cap_v2_regime.parquet`)
    - 2-layer O(N*M) Set-Transformer ISAB cross-sectional attention (M=32 learnable prototypes)
    - 4 multi-horizon heads: (y_1d_open, y_3d_open, y_5d_open, y_3d_open_szneut)
    """

    def __init__(
        self,
        d_feat: int,
        d_mkt: int,
        d_model: int = 64,
        nhead: int = 4,
        num_inducing: int = 32,
        num_cross_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.d_feat = d_feat
        self.d_mkt = d_mkt
        self.d_model = d_model
        self.num_inducing = num_inducing

        # Causal Day-T market/crowding regime feature gate (initialized near 1.0)
        self.mkt_feat_gate = nn.Sequential(
            nn.Linear(d_mkt, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, d_feat),
        )
        nn.init.zeros_(self.mkt_feat_gate[-1].bias)
        nn.init.normal_(self.mkt_feat_gate[-1].weight, std=0.02)

        # Path A: 20-day causal temporal encoder (GRU + temporal attention pooling)
        self.in_proj = nn.Sequential(
            nn.Linear(d_feat, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.temp_gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=1,
            batch_first=True,
        )
        self.temp_attn_q = nn.Linear(d_model, 1)

        # Path B: Sharp Day-T microstructure skip (Day-T features + Day-T vs Day-(T-1) delta)
        self.day_t_skip = nn.Sequential(
            nn.Linear(d_feat * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.temp_norm = nn.LayerNorm(d_model)

        # Causal regime hidden gate (initialized near 1.0)
        self.mkt_hid_gate = nn.Sequential(
            nn.Linear(d_mkt, 32),
            nn.GELU(),
            nn.Linear(32, d_model),
        )
        nn.init.zeros_(self.mkt_hid_gate[-1].bias)
        nn.init.normal_(self.mkt_hid_gate[-1].weight, std=0.02)

        # O(N*M) Inducing-Point Cross-Sectional Attention layers
        self.cross_blocks = nn.ModuleList(
            [
                InducingPointCrossSectionalBlock(
                    d_model=d_model,
                    nhead=nhead,
                    num_inducing=num_inducing,
                    d_mkt=d_mkt,
                    dropout=dropout,
                )
                for _ in range(num_cross_layers)
            ]
        )
        self.cross_gate = nn.Parameter(torch.tensor(0.0))

        # Cross-sectional demeaned relative trunk -> 4 prediction heads
        self.trunk = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.head_1d_open = nn.Linear(d_model, 1)
        self.head_3d_open = nn.Linear(d_model, 1)
        self.head_5d_open = nn.Linear(d_model, 1)
        self.head_3d_szneut = nn.Linear(d_model, 1)

    def forward(
        self,
        x_seq: torch.Tensor,
        mkt_t: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, L, F_in = x_seq.shape
        mf4 = valid_mask.view(B, N, 1, 1).to(x_seq.dtype)
        x_clean = x_seq * mf4

        feat_gate = 2.0 * torch.sigmoid(self.mkt_feat_gate(mkt_t))  # [B, F]
        x_g = x_clean * feat_gate.view(B, 1, 1, F_in)

        # Path A: 20-day sequence encoder
        h_in = self.in_proj(x_g.reshape(B * N, L, F_in))
        h_seq, _ = self.temp_gru(h_in)
        attn_w = torch.softmax(self.temp_attn_q(h_seq).float(), dim=1).to(h_seq.dtype)
        h_pool = (h_seq * attn_w).sum(dim=1) + h_seq[:, -1, :]

        # Path B: Sharp Day-T microstructure skip
        x_t = x_g[:, :, -1, :]
        x_delta = x_t - x_g[:, :, -2, :] if L >= 2 else torch.zeros_like(x_t)
        h_short = self.day_t_skip(torch.cat([x_t, x_delta], dim=-1).reshape(B * N, F_in * 2))

        h_temp = self.temp_norm(h_pool + h_short).view(B, N, self.d_model)
        hid_gate = 2.0 * torch.sigmoid(self.mkt_hid_gate(mkt_t))
        mf = valid_mask.unsqueeze(-1).to(h_temp.dtype)
        h_temp = (h_temp * hid_gate.unsqueeze(1)) * mf

        # O(N*M) Inducing-Point Cross-Sectional Attention
        h_cross = h_temp
        for blk in self.cross_blocks:
            h_cross = blk(h_cross, valid_mask=valid_mask, mkt_t=mkt_t)
        alpha = torch.sigmoid(self.cross_gate)
        h_out = (h_temp + alpha * (h_cross - h_temp)) * mf

        # Cross-sectional latent demeaning
        cnt = mf.sum(dim=1, keepdim=True).clamp(min=1.0)
        h_cs_mean = (h_out * mf).sum(dim=1, keepdim=True) / cnt
        h_rel = (h_out - h_cs_mean) * mf

        z = self.trunk(torch.cat([h_out, h_rel], dim=-1)) * mf
        return (
            self.head_1d_open(z).squeeze(-1),
            self.head_3d_open(z).squeeze(-1),
            self.head_5d_open(z).squeeze(-1),
            self.head_3d_szneut(z).squeeze(-1),
        )


# ---------------------------------------------------------------------------
# Model 2: SmallCapGRUNet (2-Layer Bi-GRU + GRN Feature Gate + Day-T Skip + CS Demeaning)
# ---------------------------------------------------------------------------

class GatedResidualBlock(nn.Module):
    def __init__(self, d_in: int, d_out: int, dropout: float = 0.25):
        super().__init__()
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1 = nn.Linear(d_in, d_out)
        self.fc2 = nn.Linear(d_out, d_out * 2)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x))
        h = self.drop(h)
        a, b = self.fc2(h).chunk(2, dim=-1)
        h = a * torch.sigmoid(b)
        return self.norm(self.skip(x) + h)


class SmallCapGRUNet(nn.Module):
    """2-Layer Bi-GRU (strictly over historical [t-19..t]) + GRN Feature Gate + Day-T Skip + CS Demeaning.

    Produces 4 multi-horizon heads: (y_1d_open, y_3d_open, y_5d_open, y_3d_open_szneut).
    """

    def __init__(
        self,
        d_feat: int,
        d_hidden: int = 64,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.d_feat = d_feat
        self.d_hidden = d_hidden
        d_bi = d_hidden * 2

        # Cross-sectional [x_norm, x_cs_z] -> 2 * d_feat
        self.feat_gate = GatedResidualBlock(d_feat * 2, d_hidden, dropout=dropout)

        # 2-layer Bi-GRU strictly inside historical [t-19..t] window (zero future access!)
        self.bigru = nn.GRU(
            input_size=d_hidden,
            hidden_size=d_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        # Direct Day-T microstructure skip gate
        self.day_t_gate = GatedResidualBlock(d_feat * 2, d_hidden, dropout=dropout)

        # Multi-scale temporal fusion: [h_last_bi, h_mean3_bi, h_mean20_bi, h_day_t]
        self.temp_fuse = GatedResidualBlock(d_bi * 3 + d_hidden, d_hidden * 2, dropout=dropout)

        # Cross-sectional latent demeaning trunk
        self.shared_trunk = nn.Sequential(
            nn.Linear(d_hidden * 4, d_hidden * 2),
            nn.LayerNorm(d_hidden * 2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.head_1d_open = nn.Linear(d_hidden * 2, 1)
        self.head_3d_open = nn.Linear(d_hidden * 2, 1)
        self.head_5d_open = nn.Linear(d_hidden * 2, 1)
        self.head_3d_szneut = nn.Linear(d_hidden * 2, 1)

    def forward(
        self,
        x_seq: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, L, F_in = x_seq.shape
        mf = valid_mask.view(B, N, 1, 1).to(x_seq.dtype)
        cnt = mf.sum(dim=1, keepdim=True).clamp(min=1.0)

        x_clean = x_seq * mf
        cs_mu = x_clean.sum(dim=1, keepdim=True) / cnt
        cs_var = (((x_clean - cs_mu) * mf) ** 2).sum(dim=1, keepdim=True) / cnt
        x_cs = ((x_clean - cs_mu) / torch.sqrt(cs_var + 1e-4)).clamp(-5.0, 5.0) * mf

        x_cat = torch.cat([x_clean, x_cs], dim=-1)  # [B, N, L, 2F]
        h_in = self.feat_gate(x_cat.reshape(B * N, L, F_in * 2))

        h_seq, _ = self.bigru(h_in)  # [B*N, L, 2*H]
        h_last = h_seq[:, -1, :]
        h_mean3 = h_seq[:, -min(3, L) :, :].mean(dim=1)
        h_mean20 = h_seq.mean(dim=1)
        h_day_t = self.day_t_gate(x_cat[:, :, -1, :].reshape(B * N, F_in * 2))

        h_rep = self.temp_fuse(torch.cat([h_last, h_mean3, h_mean20, h_day_t], dim=-1)).view(
            B, N, self.d_hidden * 2
        )

        # Cross-sectional latent demeaning
        mf_rep = valid_mask.unsqueeze(-1).to(h_rep.dtype)
        cnt_rep = mf_rep.sum(dim=1, keepdim=True).clamp(min=1.0)
        h_rep = h_rep * mf_rep
        h_mean_cs = h_rep.sum(dim=1, keepdim=True) / cnt_rep
        h_rel = (h_rep - h_mean_cs) * mf_rep

        z = self.shared_trunk(torch.cat([h_rep, h_rel], dim=-1)) * mf_rep
        return (
            self.head_1d_open(z).squeeze(-1),
            self.head_3d_open(z).squeeze(-1),
            self.head_5d_open(z).squeeze(-1),
            self.head_3d_szneut(z).squeeze(-1),
        )


# ---------------------------------------------------------------------------
# Score Combination, Validation, Prediction & Training Loops
# ---------------------------------------------------------------------------

def _combine_open_and_szneut_gpu(
    p1o: torch.Tensor,
    p3o: torch.Tensor,
    p5o: torch.Tensor,
    p3n: torch.Tensor,
    v_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine multi-horizon open heads into (open_score, szneut_score) via per-date cs z-score."""
    z1 = _gpu_cs_zscore(p1o, v_b)
    z3 = _gpu_cs_zscore(p3o, v_b)
    z5 = _gpu_cs_zscore(p5o, v_b)
    zn = _gpu_cs_zscore(p3n, v_b)
    sc_open = _gpu_cs_zscore(0.25 * z1 + 0.45 * z3 + 0.20 * z5 + 0.10 * zn, v_b)
    sc_szneut = zn
    return sc_open, sc_szneut


def _make_warmup_cosine_scheduler(opt: torch.optim.Optimizer, epochs: int, warmup_epochs: int = 2):
    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(max(1, warmup_epochs))
        progress = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


@torch.no_grad()
def _eval_model_val_ic(
    net: nn.Module,
    model_name: str,
    panel: CompactDailySequencePanel,
    va_days: np.ndarray,
    batch_days: int,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    min_valid_stocks: int = 20,
) -> float:
    net.eval()
    ic_3o, ic_1o, ic_3n = [], [], []
    eval_bs = max(1, batch_days)
    for i in range(0, len(va_days), eval_bs):
        b_days = va_days[i : i + eval_bs]
        x_b, m_b, y_d, v_b, _ = panel.get_batch(b_days, ("y_1d_open", "y_3d_open", "y_3d_open_szneut"))
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            if model_name == "master":
                p1o, p3o, p5o, p3n = net(x_b, m_b, v_b)
            else:
                p1o, p3o, p5o, p3n = net(x_b, v_b)
        sc_open, sc_szneut = _combine_open_and_szneut_gpu(p1o, p3o, p5o, p3n, v_b)
        ic_3o.extend(_gpu_batch_spearman_ic(sc_open, y_d["y_3d_open"], v_b, min_valid_stocks=min_valid_stocks))
        ic_1o.extend(_gpu_batch_spearman_ic(sc_open, y_d["y_1d_open"], v_b, min_valid_stocks=min_valid_stocks))
        ic_3n.extend(_gpu_batch_spearman_ic(sc_szneut, y_d["y_3d_open_szneut"], v_b, min_valid_stocks=min_valid_stocks))

    score = 0.0
    w_sum = 0.0
    for arr, w in ((ic_3o, 0.50), (ic_1o, 0.20), (ic_3n, 0.30)):
        if arr:
            score += w * float(np.mean(arr))
            w_sum += w
    return float(score / w_sum) if w_sum > 0 else 0.0


@torch.no_grad()
def _predict_model(
    net: nn.Module,
    model_name: str,
    panel: CompactDailySequencePanel,
    day_indices: np.ndarray,
    batch_days: int,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    net.eval()
    preds_open: dict[int, np.ndarray] = {}
    preds_szneut: dict[int, np.ndarray] = {}
    eval_bs = max(1, batch_days)
    for i in range(0, len(day_indices), eval_bs):
        b_days = day_indices[i : i + eval_bs]
        x_b, m_b, _, v_b, counts = panel.get_batch(b_days, ())
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            if model_name == "master":
                p1o, p3o, p5o, p3n = net(x_b, m_b, v_b)
            else:
                p1o, p3o, p5o, p3n = net(x_b, v_b)
        sc_open, sc_szneut = _combine_open_and_szneut_gpu(p1o, p3o, p5o, p3n, v_b)
        o_np = sc_open.cpu().numpy()
        n_np = sc_szneut.cpu().numpy()
        for bi, (t_int, cnt) in enumerate(zip(b_days, counts)):
            preds_open[int(t_int)] = _cs_zscore_1d(o_np[bi, :cnt])
            preds_szneut[int(t_int)] = _cs_zscore_1d(n_np[bi, :cnt])
    return preds_open, preds_szneut


def _step_optimizer(
    opt: torch.optim.Optimizer,
    net: nn.Module,
    scaler: torch.amp.GradScaler,
    use_scaler: bool,
) -> bool:
    """Clip gradients and step optimizer ONLY if total grad norm is strictly finite.

    Prevents AMP bf16 (use_scaler=False) or fp32 NaN/Inf gradients from poisoning model weights.
    Returns True if an optimizer step was executed, False if skipped due to non-finite gradients.
    """
    if use_scaler:
        scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        is_fin = bool(torch.isfinite(grad_norm))
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        return is_fin

    grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    if not torch.isfinite(grad_norm):
        opt.zero_grad(set_to_none=True)
        return False
    opt.step()
    opt.zero_grad(set_to_none=True)
    return True


def train_fold_model(
    model_name: str,
    panel: CompactDailySequencePanel,
    tr_days: np.ndarray,
    va_days: np.ndarray,
    te_days: np.ndarray,
    device: torch.device,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    epochs: int = 35,
    batch_days: int = 1,
    grad_accum: int = 4,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    patience: int = 6,
    min_valid_stocks: int = 20,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], float]:
    """Train 1 architecture (`master` or `gru`) over `seeds` for a single fold."""
    assert model_name in ("master", "gru")
    amp_enabled, amp_dtype, use_scaler = get_cuda_amp_config(device)
    seed_offset = 0 if model_name == "master" else 2000

    seed_open: list[dict[int, np.ndarray]] = []
    seed_szneut: list[dict[int, np.ndarray]] = []
    seed_val_ics: list[float] = []
    accum_eff = max(1, grad_accum)

    for seed in seeds:
        s_eff = int(seed) + seed_offset
        torch.manual_seed(s_eff)
        np.random.seed(s_eff)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(s_eff)

        if model_name == "master":
            net: nn.Module = SmallCapMasterNet(
                d_feat=panel.n_feat,
                d_mkt=panel.d_mkt,
                d_model=64,
                nhead=4,
                num_inducing=32,
                num_cross_layers=2,
                dropout=0.25,
            ).to(device)
        else:
            net = SmallCapGRUNet(
                d_feat=panel.n_feat,
                d_hidden=64,
                dropout=0.25,
            ).to(device)

        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
        sched = _make_warmup_cosine_scheduler(opt, epochs=epochs, warmup_epochs=min(2, epochs))
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        best_val_ic = -1e9
        best_state: dict[str, torch.Tensor] | None = None
        no_improve = 0
        min_epochs = min(4, epochs)

        for ep in range(epochs):
            net.train()
            perm = np.random.permutation(tr_days)
            opt.zero_grad(set_to_none=True)
            accum_cnt = 0
            steps_taken = 0

            for i in range(0, len(perm), batch_days):
                b_days = perm[i : i + batch_days]
                x_b, m_b, y_d, v_b, _ = panel.get_batch(b_days, TRAIN_TARGETS)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                    if model_name == "master":
                        p1o, p3o, p5o, p3n = net(x_b, m_b, v_b)
                    else:
                        p1o, p3o, p5o, p3n = net(x_b, v_b)

                l1o = composite_top_tail_loss(p1o, y_d["y_1d_open"], v_b, min_valid_stocks=min_valid_stocks)
                l3o = composite_top_tail_loss(p3o, y_d["y_3d_open"], v_b, min_valid_stocks=min_valid_stocks)
                l5o = composite_top_tail_loss(p5o, y_d["y_5d_open"], v_b, min_valid_stocks=min_valid_stocks)
                l3n = composite_top_tail_loss(p3n, y_d["y_3d_open_szneut"], v_b, min_valid_stocks=min_valid_stocks)
                loss = 0.20 * l1o + 0.35 * l3o + 0.20 * l5o + 0.25 * l3n

                if torch.isfinite(loss) and loss.requires_grad:
                    scaled_loss = loss / float(accum_eff)
                    if use_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    accum_cnt += 1
                    if accum_cnt >= accum_eff:
                        if _step_optimizer(opt, net, scaler, use_scaler):
                            steps_taken += 1
                        accum_cnt = 0

            if accum_cnt > 0:
                if _step_optimizer(opt, net, scaler, use_scaler):
                    steps_taken += 1

            assert steps_taken > 0, f"{model_name}: zero finite optimizer steps in epoch {ep}!"
            sched.step()

            val_ic = _eval_model_val_ic(
                net,
                model_name=model_name,
                panel=panel,
                va_days=va_days,
                batch_days=batch_days,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                min_valid_stocks=min_valid_stocks,
            )
            if val_ic > best_val_ic:
                best_val_ic = val_ic
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                no_improve = 0
            else:
                if ep + 1 >= min_epochs:
                    no_improve += 1
                    if no_improve >= patience:
                        break

        if best_state is not None:
            net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        seed_val_ics.append(best_val_ic)

        po, pn = _predict_model(
            net,
            model_name=model_name,
            panel=panel,
            day_indices=te_days,
            batch_days=batch_days,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
        seed_open.append(po)
        seed_szneut.append(pn)

        del net, opt, sched, best_state
        if device.type == "cuda":
            torch.cuda.empty_cache()

    avg_open: dict[int, np.ndarray] = {}
    avg_szneut: dict[int, np.ndarray] = {}
    for t_int in te_days:
        tk = int(t_int)
        avg_open[tk] = _cs_zscore_1d(np.stack([sp[tk] for sp in seed_open], axis=0).mean(axis=0))
        avg_szneut[tk] = _cs_zscore_1d(np.stack([sp[tk] for sp in seed_szneut], axis=0).mean(axis=0))
    return avg_open, avg_szneut, float(np.mean(seed_val_ics))


# ---------------------------------------------------------------------------
# Evaluation Metrics & Decile Monotonicity Diagnostics
# ---------------------------------------------------------------------------

def compute_slice_metrics(
    sub_df: pd.DataFrame,
    pred_col: str,
    target_col: str,
    min_stocks: int = 20,
) -> dict[str, Any]:
    if sub_df.empty or pred_col not in sub_df.columns or target_col not in sub_df.columns:
        return {"n_days": 0, "rank_ic_mean": None, "rank_icir_daily": None}

    rank_ics: list[float] = []
    pear_ics: list[float] = []
    top20_ex: list[float] = []
    top50_ex: list[float] = []
    top5pct_ex: list[float] = []

    for _, g in sub_df.groupby("date", sort=True):
        p = g[pred_col].to_numpy(dtype=np.float64)
        y = g[target_col].to_numpy(dtype=np.float64)
        m = np.isfinite(p) & np.isfinite(y)
        if m.sum() < min_stocks:
            continue
        p = p[m]
        y = y[m]
        if np.std(p) < 1e-9 or np.std(y) < 1e-9:
            continue
        ric = spearmanr(p, y).statistic
        pic = np.corrcoef(p, y)[0, 1]
        if np.isfinite(ric):
            rank_ics.append(float(ric))
        if np.isfinite(pic):
            pear_ics.append(float(pic))
        bm_mean = float(y.mean())
        order = np.argsort(-p)
        n_v = len(y)
        top20_ex.append(float(y[order[: min(20, n_v)]].mean() - bm_mean))
        top50_ex.append(float(y[order[: min(50, n_v)]].mean() - bm_mean))
        k5 = max(1, int(round(0.05 * n_v)))
        top5pct_ex.append(float(y[order[:k5]].mean() - bm_mean))

    if not rank_ics:
        return {"n_days": 0, "rank_ic_mean": None, "rank_icir_daily": None}

    ric_arr = np.asarray(rank_ics, dtype=np.float64)
    pic_arr = np.asarray(pear_ics, dtype=np.float64)
    ric_mean = float(ric_arr.mean())
    ric_std = float(ric_arr.std(ddof=1)) if len(ric_arr) > 1 else 0.0
    ric_ir_daily = float(ric_mean / ric_std) if ric_std > 1e-9 else 0.0
    ric_ir_ann = float(ric_ir_daily * math.sqrt(252.0))

    return {
        "n_days": int(len(rank_ics)),
        "rank_ic_mean": round(ric_mean, 5),
        "rank_ic_std": round(ric_std, 5),
        "rank_icir_daily": round(ric_ir_daily, 4),
        "rank_icir_ann": round(ric_ir_ann, 4),
        "rank_ic_pos_rate": round(float((ric_arr > 0).mean()), 4),
        "pearson_ic_mean": round(float(pic_arr.mean()), 5) if len(pic_arr) else None,
        "top20_excess_mean": round(float(np.mean(top20_ex)), 6),
        "top50_excess_mean": round(float(np.mean(top50_ex)), 6),
        "top5pct_excess_mean": round(float(np.mean(top5pct_ex)), 6),
    }


def compute_decile_monotonicity(
    sub_df: pd.DataFrame,
    pred_col: str,
    target_col: str,
    min_stocks: int = 30,
) -> dict[str, float | None]:
    """Compute D1..D10 + Top5% average excess returns per date."""
    if sub_df.empty or pred_col not in sub_df.columns or target_col not in sub_df.columns:
        return {}
    buckets: dict[str, list[float]] = {f"D{k}": [] for k in range(1, 11)}
    buckets["Top5%"] = []

    for _, g in sub_df.groupby("date", sort=True):
        p = g[pred_col].to_numpy(dtype=np.float64)
        y = g[target_col].to_numpy(dtype=np.float64)
        m = np.isfinite(p) & np.isfinite(y)
        if m.sum() < min_stocks:
            continue
        p, y = p[m], y[m]
        if np.std(p) < 1e-9:
            continue
        order = np.argsort(p)  # ascending: D1 lowest, D10 highest
        y_ord = y[order]
        bm = float(y_ord.mean())
        splits = np.array_split(y_ord, 10)
        for k, seg in enumerate(splits, start=1):
            if len(seg) > 0:
                buckets[f"D{k}"].append(float(seg.mean() - bm))
        k5 = max(1, int(round(0.05 * len(y_ord))))
        buckets["Top5%"].append(float(y_ord[-k5:].mean() - bm))

    return {k: (round(float(np.mean(v)), 6) if v else None) for k, v in buckets.items()}


def compute_pair_rank_corr(pred_df: pd.DataFrame, col_a: str, col_b: str) -> float | None:
    if col_a not in pred_df.columns or col_b not in pred_df.columns:
        return None
    corrs: list[float] = []
    for _, g in pred_df.groupby("date", sort=False):
        a = g[col_a].to_numpy(dtype=np.float64)
        b = g[col_b].to_numpy(dtype=np.float64)
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() >= 20 and np.std(a[m]) > 1e-8 and np.std(b[m]) > 1e-8:
            r = spearmanr(a[m], b[m]).statistic
            if np.isfinite(r):
                corrs.append(float(r))
    return round(float(np.mean(corrs)), 4) if corrs else None


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _atomic_write_json(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Main 14-Fold Walk-Forward Training Pipeline
# ---------------------------------------------------------------------------

def _compute_schema_hash(
    feature_cols: list[str],
    regime_cols: list[str],
    step_len: int,
) -> str:
    payload = json.dumps(
        {
            "feature_cols": list(feature_cols),
            "regime_cols": list(regime_cols),
            "step_len": int(step_len),
        },
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def run_training_pipeline(
    df: pd.DataFrame,
    reg: pd.DataFrame,
    feature_cols: list[str],
    regime_cols: list[str],
    out_dir: Path,
    device: torch.device,
    models: tuple[str, ...] = DEFAULT_MODELS,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    folds_filter: str = "",
    epochs: int = 35,
    batch_days: int = 1,
    grad_accum: int = 4,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    patience: int = 6,
    step_len: int = STEP_LEN,
    checkpoint_dir: Path | None = None,
    smoke: bool = False,
    release_df_features: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    valid_models = tuple(m for m in models if m in ("master", "gru"))
    if not valid_models:
        raise ValueError(f"No valid models requested in {models!r}; choose from 'master', 'gru'")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    schema_hash = _compute_schema_hash(feature_cols, regime_cols, step_len)

    cal = pd.DatetimeIndex(sorted(df["date"].unique()))
    cal_map = {ts: i for i, ts in enumerate(cal)}
    T_total = len(cal)

    stocks = sorted(df["code"].unique())
    stk_map = {s: i for i, s in enumerate(stocks)}
    S_total = len(stocks)

    all_folds = build_purged_folds(cal)
    folds = select_folds(all_folds, folds_filter)
    if smoke:
        folds = folds[:1]
        seeds = seeds[:1]
        epochs = min(epochs, 1)
        patience = 1

    amp_en, amp_dt, amp_sc = get_cuda_amp_config(device)
    print(
        f"[SmallCap-V2 Deep] device={device} (amp={amp_en}, dtype={amp_dt}, scaler={amp_sc}), "
        f"T={T_total} days ({cal[0].date()}..{cal[-1].date()}), S={S_total} unique stocks, "
        f"rows={len(df):,}, F={len(feature_cols)}, D_reg={len(regime_cols)}, schema={schema_hash}, "
        f"models={list(valid_models)}, folds={len(folds)}/{len(all_folds)}, "
        f"seeds={list(seeds)}, batch_days={batch_days}, grad_accum={grad_accum}, ep={epochs}",
        flush=True,
    )

    row_t = df["date"].map(cal_map).to_numpy(dtype=np.int32)
    row_s = df["code"].map(stk_map).to_numpy(dtype=np.int32)
    x_raw_all = df[feature_cols].to_numpy(dtype=np.float32, na_value=np.nan)

    target_cols_all: dict[str, np.ndarray] = {
        tc: df[tc].to_numpy(dtype=np.float32, na_value=np.nan) for tc in TRAIN_TARGETS
    }

    extra_cols = [
        c
        for c in ("y_1d_open", "y_3d_open", "y_5d_open", "y_3d_open_szneut", "y_3d_open_soft", "in_bot400", "in_bot800", "in_bot1500")
        if c in df.columns
    ]
    if release_df_features:
        # Immediately release ~2.0 GB of duplicate feature columns from host RAM before 14-fold training
        drop_cols = [c for c in df.columns if c not in ("date", "code", *extra_cols)]
        if drop_cols:
            df.drop(columns=drop_cols, inplace=True)
            gc.collect()

    reg_aligned = reg.set_index("date").reindex(cal).ffill()
    mkt_raw_all = reg_aligned[regime_cols].to_numpy(dtype=np.float32, na_value=np.nan)

    active_stocks_per_day: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in range(T_total)]
    row_indices_per_day: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(T_total)]
    uniq_t, starts, counts = np.unique(row_t, return_index=True, return_counts=True)
    for t_val, st, cnt in zip(uniq_t, starts, counts):
        active_stocks_per_day[int(t_val)] = row_s[st : st + cnt]
        row_indices_per_day[int(t_val)] = np.arange(st, st + cnt, dtype=np.int64)

    min_valid_stocks = min(20, max(5, int(np.median(counts)) // 2))

    oof_chunks: list[pd.DataFrame] = []
    fold_records: list[dict[str, Any]] = []
    last_mem_profile: dict[str, Any] = {}

    for f in folds:
        f_t0 = time.time()
        validate_fold_purge_gaps(f, cal)

        tr_end_idx = cal_map[pd.Timestamp(f.train_end)]
        va_start_idx = cal_map[pd.Timestamp(f.valid_start)]
        va_end_idx = cal_map[pd.Timestamp(f.valid_end)]
        te_start_idx = cal_map[pd.Timestamp(f.test_start)]
        te_end_idx = cal_map[pd.Timestamp(f.test_end)]

        te_days = np.arange(te_start_idx, te_end_idx + 1, dtype=np.int32)
        te_row_list = [row_indices_per_day[int(t_int)] for t_int in te_days if len(row_indices_per_day[int(t_int)]) > 0]
        all_te_rows = np.concatenate(te_row_list)

        # Check per-model resumable checkpoints
        model_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        model_val_ics: dict[str, float] = {}
        models_to_train: list[str] = []
        norm_stats: dict[str, Any] = {}

        expected_te_dates = df["date"].iloc[all_te_rows].to_numpy()
        expected_te_codes = df["code"].iloc[all_te_rows].to_numpy()

        for m_name in valid_models:
            ckpt_pq = checkpoint_dir / f"fold_{f.name}_{m_name}.parquet" if checkpoint_dir else None
            ckpt_js = checkpoint_dir / f"fold_{f.name}_{m_name}.json" if checkpoint_dir else None
            loaded = False
            if ckpt_pq is not None and ckpt_pq.exists() and ckpt_js is not None and ckpt_js.exists():
                try:
                    c_meta = json.loads(ckpt_js.read_text(encoding="utf-8"))
                    if (
                        c_meta.get("schema_hash") == schema_hash
                        and c_meta.get("seeds") == list(seeds)
                        and c_meta.get("n_test_rows") == int(len(all_te_rows))
                        and c_meta.get("epochs") == int(epochs)
                    ):
                        c_df = pd.read_parquet(ckpt_pq)
                        open_col = f"{m_name}_open"
                        sz_col = f"{m_name}_szneut"
                        if (
                            len(c_df) == len(all_te_rows)
                            and open_col in c_df.columns
                            and sz_col in c_df.columns
                            and "date" in c_df.columns
                            and "code" in c_df.columns
                        ):
                            o_arr = c_df[open_col].to_numpy(dtype=np.float32)
                            n_arr = c_df[sz_col].to_numpy(dtype=np.float32)
                            c_dates = pd.to_datetime(c_df["date"]).to_numpy()
                            c_codes = c_df["code"].astype(str).to_numpy()
                            if (
                                np.isfinite(o_arr).all()
                                and np.isfinite(n_arr).all()
                                and np.array_equal(c_dates, expected_te_dates)
                                and np.array_equal(c_codes, expected_te_codes)
                            ):
                                model_preds[m_name] = (o_arr, n_arr)
                                model_val_ics[m_name] = float(c_meta.get("val_rank_ic", 0.0))
                                if not norm_stats and isinstance(c_meta.get("norm_stats"), dict):
                                    norm_stats = c_meta["norm_stats"]
                                if isinstance(c_meta.get("memory_profile"), dict):
                                    last_mem_profile = c_meta["memory_profile"]
                                loaded = True
                                print(
                                    f"  [Fold {f.fold_id:2d}/{len(folds)} {f.name}] Loaded {m_name} checkpoint ({len(c_df)} rows)",
                                    flush=True,
                                )
                            else:
                                print(
                                    f"  [Fold {f.name}] Rejecting {m_name} checkpoint (non-finite values or date/code mismatch)",
                                    flush=True,
                                )
                        else:
                            print(
                                f"  [Fold {f.name}] Rejecting {m_name} checkpoint (row count/column mismatch)",
                                flush=True,
                            )
                except Exception as exc:
                    print(f"  [Fold {f.name}] Ignoring corrupt {m_name} checkpoint: {exc}", flush=True)
            if not loaded:
                models_to_train.append(m_name)

        if models_to_train:
            # Zero-copy prefix slice strictly <= te_end_idx (df is sorted by [date, code])
            assert len(row_t) <= 1 or bool(np.all(row_t[:-1] <= row_t[1:])), "row_t must be sorted!"
            n_fold_rows = int(np.searchsorted(row_t, te_end_idx, side="right"))
            row_t_fold = row_t[:n_fold_rows]
            row_s_fold = row_s[:n_fold_rows]
            train_row_mask_in_fold = row_t_fold <= tr_end_idx

            x_norm_fold, norm_stats = fit_transform_fold_features(
                x_raw_all[:n_fold_rows],
                train_row_mask_in_fold,
                prepend_zero_row=True,
            )
            mkt_norm_fold = fit_transform_fold_regime(
                mkt_raw_all[: te_end_idx + 1],
                np.arange(te_end_idx + 1) <= tr_end_idx,
            )
            fold_targets = {tc: arr[:n_fold_rows] for tc, arr in target_cols_all.items()}

            panel = CompactDailySequencePanel(
                x_norm_rows=x_norm_fold,
                row_t=row_t_fold,
                row_s=row_s_fold,
                n_days=te_end_idx + 1,
                n_stocks_total=S_total,
                mkt_grid=mkt_norm_fold,
                target_rows=fold_targets,
                active_stocks_per_day=active_stocks_per_day[: te_end_idx + 1],
                device=device,
                step_len=step_len,
                x_has_zero_sentinel=True,
            )
            last_mem_profile = panel.memory_profile_mb()

            tr_start_train_idx = min(step_len - 1, max(0, tr_end_idx - 20))
            tr_days = np.arange(tr_start_train_idx, tr_end_idx + 1, dtype=np.int32)
            va_days = np.arange(va_start_idx, va_end_idx + 1, dtype=np.int32)

            for m_name in models_to_train:
                m_open_d, m_sz_d, m_val_ic = train_fold_model(
                    model_name=m_name,
                    panel=panel,
                    tr_days=tr_days,
                    va_days=va_days,
                    te_days=te_days,
                    device=device,
                    seeds=seeds,
                    epochs=epochs,
                    batch_days=batch_days,
                    grad_accum=grad_accum,
                    lr=lr,
                    weight_decay=weight_decay,
                    patience=patience,
                    min_valid_stocks=min_valid_stocks,
                )
                o_arr = np.concatenate([m_open_d[int(t)] for t in te_days if len(row_indices_per_day[int(t)]) > 0]).astype(np.float32)
                n_arr = np.concatenate([m_sz_d[int(t)] for t in te_days if len(row_indices_per_day[int(t)]) > 0]).astype(np.float32)
                model_preds[m_name] = (o_arr, n_arr)
                model_val_ics[m_name] = m_val_ic

                if checkpoint_dir is not None:
                    c_df = pd.DataFrame(
                        {
                            "date": df["date"].iloc[all_te_rows].to_numpy(),
                            "code": df["code"].iloc[all_te_rows].to_numpy(),
                            f"{m_name}_open": o_arr,
                            f"{m_name}_szneut": n_arr,
                        }
                    )
                    _atomic_write_parquet(c_df, checkpoint_dir / f"fold_{f.name}_{m_name}.parquet")
                    _atomic_write_json(
                        {
                            "fold": f.name,
                            "model": m_name,
                            "schema_hash": schema_hash,
                            "seeds": list(seeds),
                            "epochs": int(epochs),
                            "val_rank_ic": round(m_val_ic, 5),
                            "n_test_rows": int(len(all_te_rows)),
                            "norm_stats": norm_stats,
                            "memory_profile": last_mem_profile,
                        },
                        checkpoint_dir / f"fold_{f.name}_{m_name}.json",
                    )

            del x_norm_fold, panel, fold_targets
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            elif device.type == "mps":
                torch.mps.empty_cache()

        # Assemble fold predictions with per-date z-scored deep blends
        n_te = len(all_te_rows)
        nan_arr = np.full(n_te, np.nan, dtype=np.float32)
        m_open, m_sz = model_preds.get("master", (nan_arr, nan_arr))
        g_open, g_sz = model_preds.get("gru", (nan_arr, nan_arr))

        if "master" in model_preds and "gru" in model_preds:
            # Compute per-date cross-sectional z-scored blend across master + gru
            b_open = np.empty(n_te, dtype=np.float32)
            b_sz = np.empty(n_te, dtype=np.float32)
            pos = 0
            for t_int in te_days:
                cnt = len(row_indices_per_day[int(t_int)])
                if cnt == 0:
                    continue
                b_open[pos : pos + cnt] = _cs_zscore_1d(0.5 * m_open[pos : pos + cnt] + 0.5 * g_open[pos : pos + cnt])
                b_sz[pos : pos + cnt] = _cs_zscore_1d(0.5 * m_sz[pos : pos + cnt] + 0.5 * g_sz[pos : pos + cnt])
                pos += cnt
        elif "master" in model_preds:
            b_open, b_sz = m_open.copy(), m_sz.copy()
        else:
            b_open, b_sz = g_open.copy(), g_sz.copy()

        chunk = pd.DataFrame(
            {
                "date": df["date"].iloc[all_te_rows].to_numpy(),
                "code": df["code"].iloc[all_te_rows].to_numpy(),
                "master_open": m_open.astype(np.float32),
                "master_szneut": m_sz.astype(np.float32),
                "gru_open": g_open.astype(np.float32),
                "gru_szneut": g_sz.astype(np.float32),
                "deep_open_blend": b_open.astype(np.float32),
                "deep_szneut_blend": b_sz.astype(np.float32),
            }
        )

        eval_c = chunk.copy()
        for tc in TRAIN_TARGETS:
            eval_c[tc] = df[tc].iloc[all_te_rows].to_numpy(dtype=np.float32)

        te_3o = compute_slice_metrics(eval_c, "deep_open_blend", "y_3d_open", min_stocks=min_valid_stocks)["rank_ic_mean"]
        te_1o = compute_slice_metrics(eval_c, "deep_open_blend", "y_1d_open", min_stocks=min_valid_stocks)["rank_ic_mean"]
        te_3n = compute_slice_metrics(eval_c, "deep_szneut_blend", "y_3d_open_szneut", min_stocks=min_valid_stocks)["rank_ic_mean"]

        rec = asdict(f)
        rec.update(
            {
                "norm_stats": norm_stats,
                "master_val_rank_ic": round(model_val_ics["master"], 5) if "master" in model_val_ics else None,
                "gru_val_rank_ic": round(model_val_ics["gru"], 5) if "gru" in model_val_ics else None,
                "deep_open_blend_y3d_open_ic": te_3o,
                "deep_open_blend_y1d_open_ic": te_1o,
                "deep_szneut_blend_y3d_szneut_ic": te_3n,
                "n_test_rows": int(len(chunk)),
                "elapsed_sec": round(time.time() - f_t0, 1),
            }
        )
        oof_chunks.append(chunk)
        fold_records.append(rec)

        print(
            f"  [Fold {f.fold_id:2d}/{len(folds)} {f.name}] gap=({f.train_to_valid_strict_td_gap}td/{f.valid_to_test_strict_td_gap}td) "
            f"val=(M:{model_val_ics.get('master', float('nan')):+.4f}, G:{model_val_ics.get('gru', float('nan')):+.4f}) "
            f"te=(y3o:{te_3o or 0:+.4f}, y1o:{te_1o or 0:+.4f}, y3sz:{te_3n or 0:+.4f}) "
            f"t={rec['elapsed_sec']}s",
            flush=True,
        )

    pred_df = pd.concat(oof_chunks, ignore_index=True)
    pred_df = pred_df.sort_values(["date", "code"]).reset_index(drop=True)
    pred_df = pred_df[list(OUTPUT_COLUMNS)]

    assert not pred_df.duplicated(subset=["date", "code"]).any(), "Duplicate (date, code) rows in OOF predictions!"
    active_pred_cols: list[str] = []
    if "master" in valid_models:
        active_pred_cols.extend(["master_open", "master_szneut"])
    if "gru" in valid_models:
        active_pred_cols.extend(["gru_open", "gru_szneut"])
    active_pred_cols.extend(["deep_open_blend", "deep_szneut_blend"])

    for col in active_pred_cols:
        assert np.isfinite(pred_df[col].to_numpy()).all(), f"Non-finite values found in {col}!"

    pred_path = out_dir / "pred_deep_oof.parquet"
    _atomic_write_parquet(pred_df, pred_path)

    # Full diagnostics (summary IS/OOS, decile monotonicity, yearly, model correlations)
    eval_df = pred_df.merge(df[["date", "code"] + extra_cols], on=["date", "code"], how="left")
    eval_df["year"] = eval_df["date"].dt.year

    eval_targets = [c for c in TRAIN_TARGETS if c in eval_df.columns]
    windows = {
        "full_2020_2026": eval_df,
        "is_2020_2022": eval_df[eval_df["year"] <= 2022],
        "oos_2023_2026": eval_df[eval_df["year"] >= 2023],
    }

    summary: dict[str, Any] = {}
    for w_name, w_df in windows.items():
        summary[w_name] = {
            m_col: {tc: compute_slice_metrics(w_df, m_col, tc, min_stocks=min_valid_stocks) for tc in eval_targets}
            for m_col in active_pred_cols
        }

    deciles: dict[str, Any] = {}
    pool_cols = [p_col for p_col in ("in_bot400", "in_bot800", "in_bot1500") if p_col in eval_df.columns]

    for w_name in ("is_2020_2022", "oos_2023_2026"):
        w_df = windows[w_name]
        if w_df.empty:
            continue
        deciles[w_name] = {}
        for pool_name in ["all_train2000"] + pool_cols:
            p_df = w_df if pool_name == "all_train2000" else w_df.loc[w_df[pool_name].fillna(False).to_numpy(dtype=bool)]
            if p_df.empty:
                continue
            deciles[w_name][pool_name] = {
                "deep_open_blend_y3d_open": compute_decile_monotonicity(p_df, "deep_open_blend", "y_3d_open"),
                "deep_szneut_blend_y3d_szneut": compute_decile_monotonicity(p_df, "deep_szneut_blend", "y_3d_open_szneut"),
            }

    yearly: dict[str, Any] = {}
    for yr, y_df in eval_df.groupby("year", sort=True):
        yearly[str(int(yr))] = {
            m_col: {
                tc: compute_slice_metrics(y_df, m_col, tc, min_stocks=min_valid_stocks)
                for tc in ("y_3d_open", "y_3d_open_szneut")
                if tc in eval_targets
            }
            for m_col in active_pred_cols
        }

    metrics: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "elapsed_sec": round(time.time() - t_start, 1),
        "config": {
            "models": list(valid_models),
            "seeds": list(seeds),
            "step_len": step_len,
            "epochs": epochs,
            "batch_days": batch_days,
            "grad_accum": grad_accum,
            "lr": lr,
            "weight_decay": weight_decay,
            "patience": patience,
            "smoke": bool(smoke),
            "min_purge_trading_days": MIN_PURGE_TRADING_DAYS,
            "min_purge_calendar_days": MIN_PURGE_CALENDAR_DAYS,
            "n_raw_features": len(feature_cols),
            "n_regime_features": len(regime_cols),
            "feature_cols": feature_cols,
            "regime_cols": regime_cols,
            "master_inducing_points": 32,
            "head_loss_weights": {"y_1d_open": 0.20, "y_3d_open": 0.35, "y_5d_open": 0.20, "y_3d_open_szneut": 0.25},
            "open_score_weights": {"y_1d_open": 0.25, "y_3d_open": 0.45, "y_5d_open": 0.20, "y_3d_open_szneut": 0.10},
            "composite_loss_weights": {"pearson_ic": 0.30, "soft_spearman_ic": 0.20, "top_tail_listnet": 0.50},
        },
        "memory_profile": last_mem_profile,
        "output_columns": list(OUTPUT_COLUMNS),
        "active_prediction_columns": active_pred_cols,
        "n_oos_rows": int(len(pred_df)),
        "n_oos_dates": int(pred_df["date"].nunique()),
        "oos_date_range": [str(pred_df["date"].min().date()), str(pred_df["date"].max().date())],
        "model_correlations": {
            "master_open_vs_gru_open": compute_pair_rank_corr(pred_df, "master_open", "gru_open"),
            "master_szneut_vs_gru_szneut": compute_pair_rank_corr(pred_df, "master_szneut", "gru_szneut"),
            "deep_open_vs_szneut": compute_pair_rank_corr(pred_df, "deep_open_blend", "deep_szneut_blend"),
        },
        "folds": fold_records,
        "summary": summary,
        "decile_monotonicity": deciles,
        "yearly": yearly,
    }

    metrics_path = out_dir / "deep_metrics.json"
    _atomic_write_json(metrics, metrics_path)
    print(
        f"[SmallCap-V2 Deep] Saved {pred_path} ({pred_df.shape}) and {metrics_path} in {metrics['elapsed_sec']}s",
        flush=True,
    )
    return pred_df, metrics


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SmallCap V2 Standalone Deep Sequence Trainer (Colab A100 / GPU / CPU)")
    p.add_argument("--data-dir", default="~/.qlib/small_cap_v2_cache", help="Directory with small_cap_v2_{dataset,regime,meta}")
    p.add_argument("--out-dir", default="~/.qlib/small_cap_v2_cache", help="Output directory for pred_deep_oof.parquet & deep_metrics.json")
    p.add_argument("--checkpoint-dir", default="", help="Per-fold resumable checkpoint directory (default: <out-dir>/deep_checkpoints)")
    p.add_argument("--models", default="master,gru", help="Comma-separated models to train: master,gru")
    p.add_argument("--seeds", default="42,102,202", help="Comma-separated random seeds per fold")
    p.add_argument("--folds", default="", help="Optional comma-separated fold IDs (1..14) or names (2020H1..2026H2)")
    p.add_argument("--epochs", type=int, default=35, help="Max epochs per seed")
    p.add_argument("--batch-days", type=int, default=1, help="Number of trading days per forward batch")
    p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (batches per optimizer step)")
    p.add_argument("--lr", type=float, default=1.5e-3, help="Peak AdamW learning rate")
    p.add_argument("--weight-decay", type=float, default=2e-2, help="AdamW weight decay")
    p.add_argument("--patience", type=int, default=6, help="Early-stopping patience on validation Rank IC")
    p.add_argument("--device", default="", help="Force PyTorch device: cuda, mps, or cpu")
    p.add_argument("--smoke", action="store_true", help="Fast 1-fold, 1-seed, 1-epoch smoke run")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = pick_device(args.device or None)
    data_dir = Path(args.data_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    ckpt_dir = Path(args.checkpoint_dir).expanduser() if args.checkpoint_dir else (out_dir / "deep_checkpoints")

    models = tuple(m.strip().lower() for m in args.models.split(",") if m.strip())
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())

    df, reg, feature_cols, regime_cols, _ = load_small_cap_dataset_and_regime(data_dir)
    run_training_pipeline(
        df=df,
        reg=reg,
        feature_cols=feature_cols,
        regime_cols=regime_cols,
        out_dir=out_dir,
        device=device,
        models=models,
        seeds=seeds,
        folds_filter=args.folds,
        epochs=args.epochs,
        batch_days=args.batch_days,
        grad_accum=args.grad_accum,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        checkpoint_dir=ckpt_dir,
        smoke=args.smoke,
        release_df_features=True,
    )


if __name__ == "__main__":
    main()
