"""CSI 300 V3 Return Breakthrough — Short-Horizon Raw & Top-K Deep Sequence Trainer (Colab L4/A100 or Local MPS/CPU).

Trains two genuinely orthogonal, return-seeking cross-sectional deep sequence architectures across
14 semi-annual Expanding Walk-Forward folds (2020H1–2026H2) with strict >= 15 trading days
(>= 22 calendar days) purge gaps between train/valid and valid/test:

1. `master_v3_short` (`master_v3_close`, `master_v3_open`):
   - Market-Guided Stock-Wise + Temporal Attention (MASTER-lite V3) with Dual-Path Temporal + Sharp
     3-Day Microstructure Skip Encoder consuming V2 (82) + V3 intraday/overnight/sector features
     plus causal `benchmark_regime` (22) market-state gating.
   - 4 multi-horizon heads (`y_1d`, `y_3d`, `y_1d_open`, `y_5d_neut`), heavily weighted toward
     short-horizon raw return (`0.75` total) with `y_5d_neut` (`0.25`) as an auxiliary style-stabilizing
     regularizer to prevent 2025-type blowups.
2. `gru_v3_short` (`gru_v3_close`, `gru_v3_open`):
   - Cross-Sectional Bi-GRU (strictly over historical [t-19..t] window, zero future access) +
     Gated Residual Feature Gate + Direct Day-T Microstructure Skip + Cross-Sectional Latent Demeaning.
   - 3 multi-horizon heads (`y_1d_soft`, `y_3d_soft`, `y_1d_open`).

Loss: Composite Differentiable Pearson IC (0.35) + Soft-Spearman IC (0.25) + Top-20 Tail Pairwise/ListNet (0.40).
Anti-leakage:
- Feature winsorization (0.5%/99.5%), mean/std standardization, and 0-imputation fit STRICTLY on each fold's train split.
- Strictly >= 15 trading days strictly between max(train) & min(valid) and max(valid) & min(test) (>= 22 cal days).
- 3 seeds per fold averaged after per-date cross-sectional z-scoring.

Standalone script (requires only numpy, pandas, pyarrow, scipy, torch) for seamless Colab L4/A100 execution.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

SEEDS: tuple[int, ...] = (42, 102, 202)
STEP_LEN: int = 20
MIN_PURGE_TRADING_DAYS: int = 15  # strictly between max(prev) and min(next)
MIN_PURGE_CALENDAR_DAYS: int = 22

REQUIRED_TARGETS: tuple[str, ...] = (
    "y_1d",
    "y_3d",
    "y_1d_open",
    "y_1d_soft",
    "y_3d_soft",
    "y_5d_neut",
)

NON_FEATURE_EXACT: set[str] = {
    "datetime",
    "instrument",
    "date",
    "symbol",
    "fold",
    "industry",
    "sector",
    "sw_industry",
    "y_1d",
    "y_3d",
    "y_5d",
    "y_10d",
    "y_1d_open",
    "y_3d_open",
    "y_5d_open",
    "y_1d_neut",
    "y_3d_neut",
    "y_5d_neut",
    "y_10d_neut",
    "y_1d_soft",
    "y_3d_soft",
    "y_5d_soft",
    "is_limit_up_t1",
    "is_limit_down_t1",
    "is_limit_up",
    "is_limit_down",
    "is_suspended",
    "is_suspended_t1",
    "raw_close",
    "raw_open",
    "adj_close",
    "open",
    "high",
    "low",
    "close",
    "vwap",
    "volume",
    "amount_yuan",
    "factor",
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
)

NON_STATIONARY_BENCH_EXACT: set[str] = {
    "datetime",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "ma5",
    "ma10",
    "ma20",
    "ma60",
    "ma120",
    "ma200",
    "high_252d",
    "high_252",
}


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

    - sm >= 8.0 (L4/A100/H100): bfloat16 (no GradScaler needed)
    - sm < 8.0 (T4 sm_75): float16 + GradScaler (native Turing FP16 Tensor Cores!)
    - MPS/CPU: disabled (float32)
    """
    if device.type != "cuda":
        return False, torch.float32, False
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8:
        return True, torch.bfloat16, False
    return True, torch.float16, True


def build_purged_folds(
    cal: pd.DatetimeIndex,
    min_strict_td: int = MIN_PURGE_TRADING_DAYS,
    min_cal_days: int = MIN_PURGE_CALENDAR_DAYS,
    start_year: int = 2020,
    end_year: int | None = None,
) -> list[FoldSpec]:
    """Derive semi-annual Expanding Walk-Forward folds (2020H1..max_cal_year) on actual trading calendar."""
    cal = pd.DatetimeIndex(sorted(cal.unique()))
    cal_map = {ts: i for i, ts in enumerate(cal)}
    train_start_ts = cal[0]
    max_cal_ts = cal[-1]
    eff_end_year = int(end_year) if end_year is not None else max(2026, int(max_cal_ts.year))

    specs: list[FoldSpec] = []
    fold_id = 1
    for yr in range(start_year, eff_end_year + 1):
        for half in (1, 2):
            name = f"{yr}H{half}"
            if half == 1:
                nom_te_s = pd.Timestamp(f"{yr}-01-01")
                nom_te_e = pd.Timestamp(f"{yr}-06-30")
                nom_va_s = pd.Timestamp(f"{yr - 1}-01-01")
            else:
                nom_te_s = pd.Timestamp(f"{yr}-07-01")
                nom_te_e = min(pd.Timestamp(f"{yr}-12-31"), max_cal_ts)
                nom_va_s = pd.Timestamp(f"{yr - 1}-07-01")

            te_dates = cal[(cal >= nom_te_s) & (cal <= nom_te_e)]
            if len(te_dates) == 0:
                continue

            te_first_idx = cal_map[te_dates[0]]
            va_end_idx = te_first_idx - (min_strict_td + 1)
            while va_end_idx > 0 and (cal[te_first_idx] - cal[va_end_idx]).days < min_cal_days:
                va_end_idx -= 1
            assert va_end_idx > 0, f"Fold {name}: insufficient history for valid_end"
            va_end_ts = cal[va_end_idx]

            va_dates = cal[(cal >= nom_va_s) & (cal <= va_end_ts)]
            assert len(va_dates) >= 20, f"Fold {name}: too few validation days ({len(va_dates)})"

            va_first_idx = cal_map[va_dates[0]]
            tr_end_idx = va_first_idx - (min_strict_td + 1)
            while tr_end_idx > 0 and (cal[va_first_idx] - cal[tr_end_idx]).days < min_cal_days:
                tr_end_idx -= 1
            assert tr_end_idx > 0, f"Fold {name}: insufficient history for train_end"
            tr_end_ts = cal[tr_end_idx]

            tr_dates = cal[(cal >= train_start_ts) & (cal <= tr_end_ts)]
            assert len(tr_dates) >= 60, f"Fold {name}: too few train days ({len(tr_dates)})"

            tv_strict_td = cal_map[va_dates[0]] - cal_map[tr_dates[-1]] - 1
            vt_strict_td = cal_map[te_dates[0]] - cal_map[va_dates[-1]] - 1
            tv_cal_days = int((va_dates[0] - tr_dates[-1]).days)
            vt_cal_days = int((te_dates[0] - va_dates[-1]).days)

            assert tv_strict_td >= min_strict_td
            assert vt_strict_td >= min_strict_td
            assert tv_cal_days >= min_cal_days
            assert vt_cal_days >= min_cal_days

            specs.append(
                FoldSpec(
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
            )
            fold_id += 1
    return specs


def _normalize_panel_df(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.index, pd.MultiIndex):
        if list(df.index.names) != ["datetime", "instrument"]:
            df.index = df.index.set_names(["datetime", "instrument"])
        df = df.reset_index()
    else:
        if "date" in df.columns and "datetime" not in df.columns:
            df = df.rename(columns={"date": "datetime"})
        if "symbol" in df.columns and "instrument" not in df.columns:
            df = df.rename(columns={"symbol": "instrument"})
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.tz_localize(None)
    df["instrument"] = df["instrument"].astype(str)
    return df.sort_values(["datetime", "instrument"]).reset_index(drop=True)


def _extract_meta_feature_list(meta: dict[str, Any]) -> list[str]:
    if not isinstance(meta, dict):
        return []
    schema = meta.get("schema", {}) if isinstance(meta.get("schema"), dict) else {}
    for container in (schema, meta):
        if isinstance(container.get("feature_cols"), list) and len(container["feature_cols"]) > 0:
            return list(container["feature_cols"])
        if isinstance(container.get("extra_feature_cols"), list) and len(container["extra_feature_cols"]) > 0:
            return list(container["extra_feature_cols"])
        if isinstance(container.get("feature_groups"), dict):
            out: list[str] = []
            seen: set[str] = set()
            for cols in container["feature_groups"].values():
                if isinstance(cols, list):
                    for c in cols:
                        if c not in seen:
                            out.append(c)
                            seen.add(c)
            if out:
                return out
    return []


def _is_valid_feature_col(df: pd.DataFrame, c: str) -> bool:
    if c not in df.columns:
        return False
    cl = c.lower()
    if c in NON_FEATURE_EXACT or cl in NON_FEATURE_EXACT:
        return False
    if any(cl.startswith(p) for p in NON_FEATURE_PREFIXES):
        return False
    if not pd.api.types.is_numeric_dtype(df[c]):
        return False
    return True


def load_v3_dataset_and_regime(
    data_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str], list[str], list[str]]:
    """Load V2 + V3 features/labels (or pre-merged csi300_v3_merged.parquet) and benchmark_regime.

    Returns: (df, bm, all_feature_cols, v2_feature_cols, v3_feature_cols, mkt_cols)
    """
    merged_path = data_dir / "csi300_v3_merged.parquet"
    v2_path = data_dir / "csi300_v2_dataset.parquet"
    v3_path = data_dir / "csi300_v3_extra_features.parquet"
    bm_path = data_dir / "benchmark_regime.parquet"
    meta_v2_path = data_dir / "csi300_v2_meta.json"
    meta_v3_path = data_dir / "csi300_v3_meta.json"
    merged_meta_path = data_dir / "csi300_v3_bundle_meta.json"

    meta_v2 = json.loads(meta_v2_path.read_text(encoding="utf-8")) if meta_v2_path.exists() else {}
    meta_v3 = json.loads(meta_v3_path.read_text(encoding="utf-8")) if meta_v3_path.exists() else {}
    bundle_meta = json.loads(merged_meta_path.read_text(encoding="utf-8")) if merged_meta_path.exists() else {}

    if merged_path.exists():
        df = _normalize_panel_df(pd.read_parquet(merged_path))
        v2_cands = bundle_meta.get("v2_feature_cols") or _extract_meta_feature_list(meta_v2)
        v3_cands = bundle_meta.get("v3_feature_cols") or _extract_meta_feature_list(meta_v3)
        if not v2_cands and not v3_cands:
            v2_cands = list(df.columns)
    else:
        df_v2 = _normalize_panel_df(pd.read_parquet(v2_path))
        v2_cands = _extract_meta_feature_list(meta_v2) or list(df_v2.columns)
        if v3_path.exists():
            df_v3 = _normalize_panel_df(pd.read_parquet(v3_path))
            v3_raw_cols = [c for c in df_v3.columns if c not in ("datetime", "instrument")]
            overlap = [c for c in v3_raw_cols if c in df_v2.columns]
            if overlap:
                df_v3 = df_v3.drop(columns=overlap)
            df = df_v2.merge(df_v3, on=["datetime", "instrument"], how="left", validate="one_to_one")
            v3_meta_feats = _extract_meta_feature_list(meta_v3)
            v3_cands = v3_meta_feats if v3_meta_feats else [c for c in df_v3.columns if c not in ("datetime", "instrument")]
        else:
            df = df_v2
            v3_cands = []

    v2_feats = [c for c in v2_cands if _is_valid_feature_col(df, c)]
    v2_set = set(v2_feats)
    v3_feats = [c for c in v3_cands if _is_valid_feature_col(df, c) and c not in v2_set]
    all_feats = v2_feats + v3_feats
    assert len(all_feats) >= 10, f"Too few feature columns discovered: {len(all_feats)}"

    # Load benchmark regime
    bm = pd.read_parquet(bm_path)
    if isinstance(bm.index, pd.DatetimeIndex) or bm.index.name in ("datetime", "date"):
        bm = bm.reset_index()
    if "date" in bm.columns and "datetime" not in bm.columns:
        bm = bm.rename(columns={"date": "datetime"})
    elif "index" in bm.columns and "datetime" not in bm.columns:
        bm = bm.rename(columns={"index": "datetime"})
    bm["datetime"] = pd.to_datetime(bm["datetime"]).dt.tz_localize(None)
    bm = bm.sort_values("datetime").drop_duplicates("datetime", keep="last").reset_index(drop=True)

    if "close" in bm.columns:
        close_s = bm["close"].astype(np.float64).replace(0.0, np.nan)
        for ma_name in ("ma20", "ma60", "ma120", "ma200"):
            if ma_name in bm.columns and f"close_vs_{ma_name}" not in bm.columns:
                ma_s = bm[ma_name].astype(np.float64).replace(0.0, np.nan)
                bm[f"close_vs_{ma_name}"] = (close_s / ma_s - 1.0).astype(np.float32)

    schema_v2 = meta_v2.get("schema", {}) if isinstance(meta_v2.get("schema"), dict) else {}
    mkt_cands = bundle_meta.get("mkt_cols") or schema_v2.get("market_state_cols")
    if isinstance(mkt_cands, list) and len(mkt_cands) > 0:
        mkt_cols = [c for c in mkt_cands if c in bm.columns and pd.api.types.is_numeric_dtype(bm[c])]
    else:
        mkt_cols = [
            c
            for c in bm.columns
            if c not in NON_STATIONARY_BENCH_EXACT
            and c.lower() not in NON_STATIONARY_BENCH_EXACT
            and pd.api.types.is_numeric_dtype(bm[c])
        ]
    assert len(mkt_cols) >= 1, "No benchmark regime columns discovered"

    return df, bm, all_feats, v2_feats, v3_feats, mkt_cols


def _fit_transform_fold_features(
    x_raw: np.ndarray,
    train_row_mask: np.ndarray,
    n_v2_feats: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Strict train-split-only winsorize (0.5%/99.5%) + standardize + clip[-5, 5] + 0-impute.

    Appends 2 strictly row-local missingness indicators (v2_non_nan_frac, v3_non_nan_frac),
    both standardized strictly on train_row_mask.
    """
    n_rows, n_feat = x_raw.shape
    n_v2 = min(n_v2_feats, n_feat)
    v2_frac = np.isfinite(x_raw[:, :n_v2]).mean(axis=1).astype(np.float32) if n_v2 > 0 else np.ones(n_rows, dtype=np.float32)
    v3_frac = (
        np.isfinite(x_raw[:, n_v2:]).mean(axis=1).astype(np.float32)
        if n_feat > n_v2
        else np.ones(n_rows, dtype=np.float32)
    )

    x_tr = x_raw[train_row_mask]
    q_low = np.zeros(n_feat, dtype=np.float32)
    q_high = np.zeros(n_feat, dtype=np.float32)
    means = np.zeros(n_feat, dtype=np.float32)
    stds = np.ones(n_feat, dtype=np.float32)

    n_all_nan_tr = 0
    for j in range(n_feat):
        col_tr = x_tr[:, j]
        fin = col_tr[np.isfinite(col_tr)]
        if fin.size < 20:
            q_low[j] = -1e6
            q_high[j] = 1e6
            means[j] = 0.0
            stds[j] = 1.0
            n_all_nan_tr += 1
            continue
        ql, qh = np.quantile(fin, [0.005, 0.995])
        if qh <= ql:
            ql, qh = float(fin.min()), float(fin.max())
        clipped = np.clip(fin, ql, qh)
        mu = float(clipped.mean())
        sd = float(clipped.std())
        q_low[j] = float(ql)
        q_high[j] = float(qh)
        means[j] = mu
        stds[j] = sd if sd > 1e-7 else 1.0

    x_out = np.empty((n_rows, n_feat + 2), dtype=np.float32)
    for j in range(n_feat):
        col = x_raw[:, j]
        fin_mask = np.isfinite(col)
        z = np.zeros(n_rows, dtype=np.float32)
        if fin_mask.any():
            vals = np.clip(col[fin_mask], q_low[j], q_high[j])
            vals = (vals - means[j]) / (stds[j] + 1e-6)
            z[fin_mask] = np.clip(vals, -5.0, 5.0)
        x_out[:, j] = z

    for k, frac_arr in enumerate((v2_frac, v3_frac)):
        f_tr = frac_arr[train_row_mask]
        f_mu = float(f_tr.mean())
        f_sd = float(f_tr.std())
        f_sd = f_sd if f_sd > 1e-6 else 1.0
        x_out[:, n_feat + k] = np.clip((frac_arr - f_mu) / f_sd, -5.0, 5.0)

    stats = {
        "train_rows": int(train_row_mask.sum()),
        "n_raw_features": int(n_feat),
        "n_v2_features": int(n_v2),
        "n_v3_features": int(n_feat - n_v2),
        "n_model_features": int(n_feat + 2),
        "n_all_nan_in_train": int(n_all_nan_tr),
    }
    return x_out, stats


def _fit_transform_fold_market(
    mkt_raw: np.ndarray,
    train_day_mask: np.ndarray,
) -> np.ndarray:
    """Strict train-dates-only winsorize + standardize + clip[-5, 5] + 0-impute for benchmark regime."""
    n_days, d_mkt = mkt_raw.shape
    m_tr = mkt_raw[train_day_mask]
    out = np.zeros((n_days, d_mkt), dtype=np.float32)
    for j in range(d_mkt):
        col_tr = m_tr[:, j]
        fin = col_tr[np.isfinite(col_tr)]
        if fin.size < 10:
            continue
        ql, qh = np.quantile(fin, [0.005, 0.995])
        clipped = np.clip(fin, ql, qh)
        mu = float(clipped.mean())
        sd = float(clipped.std())
        sd = sd if sd > 1e-7 else 1.0
        col = mkt_raw[:, j]
        fin_mask = np.isfinite(col)
        if fin_mask.any():
            vals = np.clip(col[fin_mask], ql, qh)
            out[fin_mask, j] = np.clip((vals - mu) / (sd + 1e-6), -5.0, 5.0)
    return out


# ---------------------------------------------------------------------------
# Fast Differentiable Cross-Sectional IC + Soft-Spearman + Top-20 Tail Loss
# ---------------------------------------------------------------------------

def _exact_cs_rank_pct(y: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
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


def composite_topk_ic_loss(
    score: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    min_valid_stocks: int = 20,
    topk_tail: int = 60,
) -> torch.Tensor:
    """Return-focused Cross-Sectional Composite Loss:
    0.35 * (-Pearson IC) + 0.25 * (-Soft-Spearman IC) + 0.40 * Top-20 Tail (Pairwise Rank + ListNet).

    Uses vectorized (B, K_top, N) top-tail pairwise gathering for 4x speed on GPU with exact top-20% gradients.
    """
    score = score.float()
    target = target.float()
    valid_mask = valid_mask & torch.isfinite(target) & torch.isfinite(score)

    cnt = valid_mask.sum(dim=-1)
    good_days = cnt >= min_valid_stocks
    if not good_days.any():
        return (score * 0.0).sum()

    s_raw = score[good_days]
    y_raw = target[good_days]
    m = valid_mask[good_days]
    mf = m.float()
    cnt_f = mf.sum(dim=-1, keepdim=True).clamp(min=1.0)

    # Zero invalid/NaN entries via torch.where BEFORE arithmetic (avoid IEEE NaN * 0.0 = NaN!)
    zeros = torch.zeros_like(s_raw)
    s = torch.where(m, s_raw, zeros)
    y = torch.where(m, y_raw, zeros)

    s_mu = s.sum(dim=-1, keepdim=True) / cnt_f
    y_mu = y.sum(dim=-1, keepdim=True) / cnt_f
    s_c = (s - s_mu) * mf
    y_c = (y - y_mu) * mf

    s_std = torch.sqrt((s_c * s_c).sum(dim=-1, keepdim=True) / cnt_f + 1e-6)
    y_std = torch.sqrt((y_c * y_c).sum(dim=-1, keepdim=True) / cnt_f + 1e-6)

    # 1. Pearson Cross-Sectional IC
    cov = (s_c * y_c).sum(dim=-1) / cnt_f.squeeze(-1)
    pearson_ic = cov / (s_std.squeeze(-1) * y_std.squeeze(-1) + 1e-6)
    loss_pearson = -pearson_ic.mean()

    s_z = ((s_c / (s_std + 1e-4)).clamp(-6.0, 6.0)) * mf
    y_z = ((y_c / (y_std + 1e-4)).clamp(-5.0, 5.0)) * mf
    y_pct = _exact_cs_rank_pct(y, m)

    # 2. Differentiable Soft-Spearman IC
    diff_full = s_z.unsqueeze(2) - s_z.unsqueeze(1)  # (B_g, N, N)
    p_gt = torch.sigmoid(diff_full / 0.5) * mf.unsqueeze(1)
    r_soft = (p_gt.sum(dim=-1) / cnt_f.squeeze(-1).unsqueeze(-1)) * mf

    rs_mu = (r_soft * mf).sum(dim=-1, keepdim=True) / cnt_f
    yp_mu = (y_pct * mf).sum(dim=-1, keepdim=True) / cnt_f
    rs_c = (r_soft - rs_mu) * mf
    yp_c = (y_pct - yp_mu) * mf
    rs_std = torch.sqrt((rs_c * rs_c).sum(dim=-1) / cnt_f.squeeze(-1) + 1e-6)
    yp_std = torch.sqrt((yp_c * yp_c).sum(dim=-1) / cnt_f.squeeze(-1) + 1e-6)
    soft_spearman = ((rs_c * yp_c).sum(dim=-1) / cnt_f.squeeze(-1)) / (rs_std * yp_std + 1e-6)
    loss_spearman = -soft_spearman.mean()

    # 3. Top-20% Tail Pairwise Ranking Loss (sliced to top K winners vs all N stocks for speed)
    N = s_z.shape[1]
    k_eff = min(topk_tail, N)
    with torch.no_grad():
        y_rank_key = y_pct.masked_fill(~m, -1.0)
        top_idx = torch.topk(y_rank_key, k=k_eff, dim=-1).indices  # (B_g, K)
    s_top = torch.gather(s_z, 1, top_idx)        # (B_g, K)
    yp_top = torch.gather(y_pct, 1, top_idx)     # (B_g, K)
    m_top = torch.gather(m, 1, top_idx) & (yp_top >= 0.80)

    diff_top = s_top.unsqueeze(2) - s_z.unsqueeze(1)  # (B_g, K, N)
    y_gain = (yp_top.unsqueeze(2) - y_pct.unsqueeze(1)).clamp(min=0.0)
    pair_mask = m_top.unsqueeze(2) & m.unsqueeze(1) & (y_gain > 0.02)
    pair_w = y_gain * pair_mask.float()
    loss_pairwise = ((F.softplus(-diff_top / 0.45) * pair_w).sum(dim=(1, 2)) / pair_w.sum(dim=(1, 2)).clamp(min=1e-6)).mean()

    # 4. Sharp Top-20 ListNet / Softmax Expected Excess Return (temp=0.30 concentrates on top ~15-20 names)
    s_masked = s_z.masked_fill(~m, -1e9)
    p_top = torch.softmax(s_masked / 0.30, dim=-1)
    loss_listnet = -(p_top * y_z).sum(dim=-1).mean()

    loss_tail = 0.55 * loss_pairwise + 0.45 * loss_listnet
    reg = 1e-4 * (s * s).sum() / mf.sum().clamp(min=1.0)

    return 0.35 * loss_pearson + 0.25 * loss_spearman + 0.40 * loss_tail + reg


@torch.no_grad()
def _gpu_batch_spearman_ic(pred: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor) -> list[float]:
    """Exact cross-sectional Spearman Rank IC computed on GPU for fast validation."""
    m = valid_mask & torch.isfinite(pred) & torch.isfinite(target)
    cnt = m.sum(dim=-1)
    good = cnt >= 20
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


# ---------------------------------------------------------------------------
# Model 1: MasterV3ShortNet (Dual-Path Market-Guided Stock-Wise + Temporal Attention)
# ---------------------------------------------------------------------------

class MasterV3ShortNet(nn.Module):
    """Market-Guided Temporal + Sharp 3-Day Microstructure Skip + Stock-Wise Self-Attention.

    Outputs 4 heads: (y_1d, y_3d, y_1d_open, y_5d_neut).
    """

    def __init__(
        self,
        d_feat: int,
        d_mkt: int,
        d_model: int = 64,
        nhead: int = 4,
        num_cross_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.d_feat = d_feat
        self.d_mkt = d_mkt
        self.d_model = d_model

        # Causal Day-T market-state feature gate
        self.mkt_feat_gate = nn.Sequential(
            nn.Linear(d_mkt, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, d_feat),
        )
        nn.init.zeros_(self.mkt_feat_gate[-1].bias)
        nn.init.normal_(self.mkt_feat_gate[-1].weight, std=0.02)

        # Path A: 20-day temporal GRU + temporal attention pooling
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

        # Path B: Sharp last-3-days microstructure/intraday skip (preserves 1d/open alpha!)
        self.short_skip = nn.Sequential(
            nn.Linear(d_feat * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.temp_norm = nn.LayerNorm(d_model)

        # Market-state hidden gate
        self.mkt_hid_gate = nn.Sequential(
            nn.Linear(d_mkt, 32),
            nn.GELU(),
            nn.Linear(32, d_model),
        )
        nn.init.zeros_(self.mkt_hid_gate[-1].bias)
        nn.init.normal_(self.mkt_hid_gate[-1].weight, std=0.02)

        # Cross-sectional Stock-Wise Multi-Head Self-Attention across CSI 300 constituents
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cross_attn = nn.TransformerEncoder(
            enc_layer, num_layers=num_cross_layers, enable_nested_tensor=False
        )
        self.cross_gate = nn.Parameter(torch.tensor(0.0))

        self.trunk = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.head_y1 = nn.Linear(d_model, 1)
        self.head_y3 = nn.Linear(d_model, 1)
        self.head_y1_open = nn.Linear(d_model, 1)
        self.head_y5_neut = nn.Linear(d_model, 1)

    def forward(
        self,
        x_seq: torch.Tensor,
        mkt_t: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, L, F_in = x_seq.shape

        feat_gate = 2.0 * torch.sigmoid(self.mkt_feat_gate(mkt_t))  # (B, F)
        x_g = x_seq * feat_gate.view(B, 1, 1, F_in)

        # Path A: 20-day sequence encoder
        h_in = self.in_proj(x_g.reshape(B * N, L, F_in))
        h_seq, _ = self.temp_gru(h_in)
        attn_w = torch.softmax(self.temp_attn_q(h_seq), dim=1)
        h_pool = (h_seq * attn_w).sum(dim=1) + h_seq[:, -1, :]

        # Path B: Sharp last-3-day skip
        x_last3 = x_g[:, :, -3:, :].reshape(B * N, 3 * F_in)
        h_short = self.short_skip(x_last3)

        h_temp = self.temp_norm(h_pool + h_short).view(B, N, self.d_model)
        hid_gate = 2.0 * torch.sigmoid(self.mkt_hid_gate(mkt_t))
        h_temp = h_temp * hid_gate.unsqueeze(1)

        mf = valid_mask.unsqueeze(-1).to(h_temp.dtype)
        h_temp = h_temp * mf

        h_cross = self.cross_attn(h_temp, src_key_padding_mask=~valid_mask) * mf
        alpha = torch.sigmoid(self.cross_gate)
        h_out = h_temp + alpha * (h_cross - h_temp)

        z = self.trunk(h_out)
        return (
            self.head_y1(z).squeeze(-1),
            self.head_y3(z).squeeze(-1),
            self.head_y1_open(z).squeeze(-1),
            self.head_y5_neut(z).squeeze(-1),
        )


# ---------------------------------------------------------------------------
# Model 2: GRUV3ShortNet (Cross-Sectional Bi-GRU + Residual Feature Gate)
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


class GRUV3ShortNet(nn.Module):
    """Cross-Sectional Bi-GRU (strictly inside causal [t-19..t] window) + GRN + Day-T Skip.

    Outputs 3 heads: (y_1d_soft, y_3d_soft, y_1d_open).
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
        d_bi = d_hidden * 2  # bidirectional output dim = 128

        # Cross-sectional [x_norm, x_cs_z] -> 2 * d_feat
        self.feat_gate = GatedResidualBlock(d_feat * 2, d_hidden, dropout=dropout)

        # 2-layer Bi-GRU strictly over historical [t-19..t] window (zero future access!)
        self.bigru = nn.GRU(
            input_size=d_hidden,
            hidden_size=d_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        # Direct Day-T microstructure residual gate
        self.day_t_gate = GatedResidualBlock(d_feat * 2, d_hidden, dropout=dropout)

        # Multi-scale temporal fusion: [h_last_bi, h_mean3_bi, h_mean20_bi, h_day_t] -> 3*d_bi + d_hidden
        self.temp_fuse = GatedResidualBlock(d_bi * 3 + d_hidden, d_hidden * 2, dropout=dropout)

        # Cross-sectional relative demeaning trunk
        self.shared_trunk = nn.Sequential(
            nn.Linear(d_hidden * 4, d_hidden * 2),
            nn.LayerNorm(d_hidden * 2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.head_y1_soft = nn.Linear(d_hidden * 2, 1)
        self.head_y3_soft = nn.Linear(d_hidden * 2, 1)
        self.head_y1_open = nn.Linear(d_hidden * 2, 1)

    def forward(
        self,
        x_seq: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, L, F_in = x_seq.shape
        mf = valid_mask.view(B, N, 1, 1).to(x_seq.dtype)
        cnt = mf.sum(dim=1, keepdim=True).clamp(min=1.0)

        cs_mu = (x_seq * mf).sum(dim=1, keepdim=True) / cnt
        cs_var = (((x_seq - cs_mu) * mf) ** 2).sum(dim=1, keepdim=True) / cnt
        x_cs = ((x_seq - cs_mu) / torch.sqrt(cs_var + 1e-4)).clamp(-5.0, 5.0) * mf

        x_cat = torch.cat([x_seq * mf, x_cs], dim=-1)  # (B, N, L, 2F)
        h_in = self.feat_gate(x_cat.reshape(B * N, L, F_in * 2))

        h_seq, _ = self.bigru(h_in)  # (B*N, L, 2*H)
        h_last = h_seq[:, -1, :]
        h_mean3 = h_seq[:, -min(3, L) :, :].mean(dim=1)
        h_mean20 = h_seq.mean(dim=1)
        h_day_t = self.day_t_gate(x_cat[:, :, -1, :].reshape(B * N, F_in * 2))

        h_rep = self.temp_fuse(torch.cat([h_last, h_mean3, h_mean20, h_day_t], dim=-1)).view(
            B, N, self.d_hidden * 2
        )

        mf_rep = valid_mask.unsqueeze(-1).to(h_rep.dtype)
        cnt_rep = mf_rep.sum(dim=1, keepdim=True).clamp(min=1.0)
        h_mean_cs = (h_rep * mf_rep).sum(dim=1, keepdim=True) / cnt_rep
        h_rel = (h_rep - h_mean_cs) * mf_rep

        z = self.shared_trunk(torch.cat([h_rep * mf_rep, h_rel], dim=-1))
        return (
            self.head_y1_soft(z).squeeze(-1),
            self.head_y3_soft(z).squeeze(-1),
            self.head_y1_open(z).squeeze(-1),
        )


# ---------------------------------------------------------------------------
# GPU-Resident Multi-Target Sequence Panel
# ---------------------------------------------------------------------------

class DailySequencePanelV3:
    """GPU-resident dense (T+L-1, S+1, F) grid + 6 target grids for zero-copy vectorized slicing."""

    def __init__(
        self,
        x_grid: np.ndarray,
        mkt_grid: np.ndarray,
        target_grids: dict[str, np.ndarray],
        active_stocks_per_day: list[np.ndarray],
        device: torch.device,
        step_len: int = STEP_LEN,
    ):
        T, S, F_dim = x_grid.shape
        self.active_stocks = active_stocks_per_day
        self.step_len = step_len
        self.n_feat = F_dim
        self.d_mkt = mkt_grid.shape[1]
        self.device = device

        pad_t = step_len - 1
        x_padded = np.zeros((T + pad_t, S + 1, F_dim), dtype=np.float32)
        x_padded[pad_t:, :S, :] = x_grid

        self.y_tensors: dict[str, torch.Tensor] = {}
        for name, grid in target_grids.items():
            yp = np.full((T, S + 1), np.nan, dtype=np.float32)
            yp[:, :S] = grid
            self.y_tensors[name] = torch.from_numpy(yp).float().to(device)

        counts_arr = np.array([len(a) for a in active_stocks_per_day], dtype=np.int32)
        n_max = int(counts_arr.max()) if len(counts_arr) > 0 else 1
        stk_idx_pad = np.full((T, n_max), S, dtype=np.int64)
        valid_pad = np.zeros((T, n_max), dtype=bool)
        for ti, stks in enumerate(active_stocks_per_day):
            c = len(stks)
            if c > 0:
                stk_idx_pad[ti, :c] = stks
                valid_pad[ti, :c] = True

        self.x_t = torch.from_numpy(x_padded).float().to(device)
        self.mkt_t = torch.from_numpy(mkt_grid).float().to(device)
        self.stk_idx_t = torch.from_numpy(stk_idx_pad).long().to(device)
        self.valid_t = torch.from_numpy(valid_pad).to(device)
        self.counts_np = counts_arr
        self.offsets_t = torch.arange(step_len, device=device, dtype=torch.long)

    def get_batch(
        self,
        day_indices: np.ndarray,
        target_names: tuple[str, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], torch.Tensor, list[int]]:
        counts = self.counts_np[day_indices].tolist()
        n_b = max(counts) if counts else 1
        d_idx = torch.as_tensor(day_indices, device=self.device, dtype=torch.long)

        t_win = d_idx.unsqueeze(1) + self.offsets_t.unsqueeze(0)  # (B, L)
        stks = self.stk_idx_t[d_idx, :n_b]                         # (B, N_b)
        v_b = self.valid_t[d_idx, :n_b]                            # (B, N_b)

        x_b = self.x_t[t_win.unsqueeze(1), stks.unsqueeze(2)]      # (B, N_b, L, F)
        m_b = self.mkt_t[d_idx]
        d_col = d_idx.unsqueeze(1)
        y_dict = {tn: self.y_tensors[tn][d_col, stks] for tn in target_names}
        return x_b, m_b, y_dict, v_b, counts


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
# Fast GPU Validation & Prediction Helpers
# ---------------------------------------------------------------------------

def _combine_master_scores_gpu(
    p1: torch.Tensor,
    p3: torch.Tensor,
    p1o: torch.Tensor,
    p5n: torch.Tensor,
    v_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    z1 = _gpu_cs_zscore(p1, v_b)
    z3 = _gpu_cs_zscore(p3, v_b)
    z1o = _gpu_cs_zscore(p1o, v_b)
    z5n = _gpu_cs_zscore(p5n, v_b)
    sc_close = _gpu_cs_zscore(0.45 * z1 + 0.35 * z3 + 0.20 * z5n, v_b)
    sc_open = _gpu_cs_zscore(0.55 * z1o + 0.30 * z3 + 0.15 * z5n, v_b)
    return sc_close, sc_open


def _combine_gru_scores_gpu(
    p1s: torch.Tensor,
    p3s: torch.Tensor,
    p1o: torch.Tensor,
    v_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    z1s = _gpu_cs_zscore(p1s, v_b)
    z3s = _gpu_cs_zscore(p3s, v_b)
    z1o = _gpu_cs_zscore(p1o, v_b)
    sc_close = _gpu_cs_zscore(0.55 * z1s + 0.45 * z3s, v_b)
    sc_open = _gpu_cs_zscore(0.65 * z1o + 0.35 * z3s, v_b)
    return sc_close, sc_open


@torch.no_grad()
def _eval_master_val_ic_gpu(
    net: MasterV3ShortNet,
    panel: DailySequencePanelV3,
    va_days: np.ndarray,
    batch_size: int = 32,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> float:
    net.eval()
    ic_1, ic_3, ic_1o = [], [], []
    for i in range(0, len(va_days), batch_size):
        b_days = va_days[i : i + batch_size]
        x_b, m_b, y_d, v_b, _ = panel.get_batch(b_days, ("y_1d", "y_3d", "y_1d_open"))
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            p1, p3, p1o, p5n = net(x_b, m_b, v_b)
        sc_close, sc_open = _combine_master_scores_gpu(p1, p3, p1o, p5n, v_b)
        ic_1.extend(_gpu_batch_spearman_ic(sc_close, y_d["y_1d"], v_b))
        ic_3.extend(_gpu_batch_spearman_ic(sc_close, y_d["y_3d"], v_b))
        ic_1o.extend(_gpu_batch_spearman_ic(sc_open, y_d["y_1d_open"], v_b))
    parts = [float(np.mean(a)) for a in (ic_1, ic_3, ic_1o) if a]
    return float(np.mean(parts)) if parts else 0.0


@torch.no_grad()
def _eval_gru_val_ic_gpu(
    net: GRUV3ShortNet,
    panel: DailySequencePanelV3,
    va_days: np.ndarray,
    batch_size: int = 32,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> float:
    net.eval()
    ic_1s, ic_3s, ic_1o = [], [], []
    for i in range(0, len(va_days), batch_size):
        b_days = va_days[i : i + batch_size]
        x_b, _, y_d, v_b, _ = panel.get_batch(b_days, ("y_1d_soft", "y_3d_soft", "y_1d_open"))
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            p1s, p3s, p1o = net(x_b, v_b)
        sc_close, sc_open = _combine_gru_scores_gpu(p1s, p3s, p1o, v_b)
        ic_1s.extend(_gpu_batch_spearman_ic(sc_close, y_d["y_1d_soft"], v_b))
        ic_3s.extend(_gpu_batch_spearman_ic(sc_close, y_d["y_3d_soft"], v_b))
        ic_1o.extend(_gpu_batch_spearman_ic(sc_open, y_d["y_1d_open"], v_b))
    parts = [float(np.mean(a)) for a in (ic_1s, ic_3s, ic_1o) if a]
    return float(np.mean(parts)) if parts else 0.0


@torch.no_grad()
def _predict_master_v3(
    net: MasterV3ShortNet,
    panel: DailySequencePanelV3,
    day_indices: np.ndarray,
    batch_size: int = 32,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    net.eval()
    preds_close: dict[int, np.ndarray] = {}
    preds_open: dict[int, np.ndarray] = {}
    for i in range(0, len(day_indices), batch_size):
        b_days = day_indices[i : i + batch_size]
        x_b, m_b, _, v_b, counts = panel.get_batch(b_days, ())
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            p1, p3, p1o, p5n = net(x_b, m_b, v_b)
        sc_close, sc_open = _combine_master_scores_gpu(p1, p3, p1o, p5n, v_b)
        c_np = sc_close.cpu().numpy()
        o_np = sc_open.cpu().numpy()
        for bi, (t_int, cnt) in enumerate(zip(b_days, counts)):
            preds_close[int(t_int)] = _cs_zscore_1d(c_np[bi, :cnt])
            preds_open[int(t_int)] = _cs_zscore_1d(o_np[bi, :cnt])
    return preds_close, preds_open


@torch.no_grad()
def _predict_gru_v3(
    net: GRUV3ShortNet,
    panel: DailySequencePanelV3,
    day_indices: np.ndarray,
    batch_size: int = 32,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    net.eval()
    preds_close: dict[int, np.ndarray] = {}
    preds_open: dict[int, np.ndarray] = {}
    for i in range(0, len(day_indices), batch_size):
        b_days = day_indices[i : i + batch_size]
        x_b, _, _, v_b, counts = panel.get_batch(b_days, ())
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            p1s, p3s, p1o = net(x_b, v_b)
        sc_close, sc_open = _combine_gru_scores_gpu(p1s, p3s, p1o, v_b)
        c_np = sc_close.cpu().numpy()
        o_np = sc_open.cpu().numpy()
        for bi, (t_int, cnt) in enumerate(zip(b_days, counts)):
            preds_close[int(t_int)] = _cs_zscore_1d(c_np[bi, :cnt])
            preds_open[int(t_int)] = _cs_zscore_1d(o_np[bi, :cnt])
    return preds_close, preds_open


# ---------------------------------------------------------------------------
# Per-Fold Training Loops (3 Seeds, Warmup + Cosine, GPU Early Stopping)
# ---------------------------------------------------------------------------

def _make_warmup_cosine_scheduler(opt: torch.optim.Optimizer, epochs: int, warmup_epochs: int = 2):
    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(max(1, warmup_epochs))
        progress = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def train_fold_master_v3(
    panel: DailySequencePanelV3,
    tr_days: np.ndarray,
    va_days: np.ndarray,
    te_days: np.ndarray,
    device: torch.device,
    seeds: tuple[int, ...] = SEEDS,
    epochs: int = 22,
    batch_size: int = 32,
    lr: float = 2.0e-3,
    weight_decay: float = 2e-2,
    patience: int = 5,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], float]:
    amp_enabled, amp_dtype, use_scaler = get_cuda_amp_config(device)
    seed_close: list[dict[int, np.ndarray]] = []
    seed_open: list[dict[int, np.ndarray]] = []
    seed_val_ics: list[float] = []

    t_names = ("y_1d", "y_3d", "y_1d_open", "y_5d_neut")
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        net = MasterV3ShortNet(
            d_feat=panel.n_feat,
            d_mkt=panel.d_mkt,
            d_model=64,
            nhead=4,
            num_cross_layers=2,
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
            steps_taken = 0
            for i in range(0, len(perm), batch_size):
                b_days = perm[i : i + batch_size]
                x_b, m_b, y_d, v_b, _ = panel.get_batch(b_days, t_names)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                    p1, p3, p1o, p5n = net(x_b, m_b, v_b)
                l1 = composite_topk_ic_loss(p1, y_d["y_1d"], v_b)
                l3 = composite_topk_ic_loss(p3, y_d["y_3d"], v_b)
                l1o = composite_topk_ic_loss(p1o, y_d["y_1d_open"], v_b)
                l5n = composite_topk_ic_loss(p5n, y_d["y_5d_neut"], v_b)
                loss = 0.28 * l1 + 0.24 * l3 + 0.23 * l1o + 0.25 * l5n
                if torch.isfinite(loss) and loss.requires_grad:
                    if use_scaler:
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        opt.step()
                    steps_taken += 1
            assert steps_taken > 0, "MasterV3ShortNet: zero finite optimizer steps in epoch!"
            sched.step()

            val_ic = _eval_master_val_ic_gpu(
                net, panel, va_days, batch_size=max(32, batch_size), amp_enabled=amp_enabled, amp_dtype=amp_dtype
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
        pc, po = _predict_master_v3(
            net, panel, te_days, batch_size=max(32, batch_size), amp_enabled=amp_enabled, amp_dtype=amp_dtype
        )
        seed_close.append(pc)
        seed_open.append(po)

    avg_close: dict[int, np.ndarray] = {}
    avg_open: dict[int, np.ndarray] = {}
    for t_int in te_days:
        tk = int(t_int)
        avg_close[tk] = _cs_zscore_1d(np.stack([sp[tk] for sp in seed_close], axis=0).mean(axis=0))
        avg_open[tk] = _cs_zscore_1d(np.stack([sp[tk] for sp in seed_open], axis=0).mean(axis=0))
    return avg_close, avg_open, float(np.mean(seed_val_ics))


def train_fold_gru_v3(
    panel: DailySequencePanelV3,
    tr_days: np.ndarray,
    va_days: np.ndarray,
    te_days: np.ndarray,
    device: torch.device,
    seeds: tuple[int, ...] = SEEDS,
    epochs: int = 22,
    batch_size: int = 32,
    lr: float = 2.0e-3,
    weight_decay: float = 2e-2,
    patience: int = 5,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], float]:
    amp_enabled, amp_dtype, use_scaler = get_cuda_amp_config(device)
    seed_close: list[dict[int, np.ndarray]] = []
    seed_open: list[dict[int, np.ndarray]] = []
    seed_val_ics: list[float] = []

    t_names = ("y_1d_soft", "y_3d_soft", "y_1d_open")
    for seed in seeds:
        torch.manual_seed(seed + 2000)
        np.random.seed(seed + 2000)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed + 2000)

        net = GRUV3ShortNet(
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
            steps_taken = 0
            for i in range(0, len(perm), batch_size):
                b_days = perm[i : i + batch_size]
                x_b, _, y_d, v_b, _ = panel.get_batch(b_days, t_names)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                    p1s, p3s, p1o = net(x_b, v_b)
                l1s = composite_topk_ic_loss(p1s, y_d["y_1d_soft"], v_b)
                l3s = composite_topk_ic_loss(p3s, y_d["y_3d_soft"], v_b)
                l1o = composite_topk_ic_loss(p1o, y_d["y_1d_open"], v_b)
                loss = 0.35 * l1s + 0.35 * l3s + 0.30 * l1o
                if torch.isfinite(loss) and loss.requires_grad:
                    if use_scaler:
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        opt.step()
                    steps_taken += 1
            assert steps_taken > 0, "GRUV3ShortNet: zero finite optimizer steps in epoch!"
            sched.step()

            val_ic = _eval_gru_val_ic_gpu(
                net, panel, va_days, batch_size=max(32, batch_size), amp_enabled=amp_enabled, amp_dtype=amp_dtype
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
        pc, po = _predict_gru_v3(
            net, panel, te_days, batch_size=max(32, batch_size), amp_enabled=amp_enabled, amp_dtype=amp_dtype
        )
        seed_close.append(pc)
        seed_open.append(po)

    avg_close: dict[int, np.ndarray] = {}
    avg_open: dict[int, np.ndarray] = {}
    for t_int in te_days:
        tk = int(t_int)
        avg_close[tk] = _cs_zscore_1d(np.stack([sp[tk] for sp in seed_close], axis=0).mean(axis=0))
        avg_open[tk] = _cs_zscore_1d(np.stack([sp[tk] for sp in seed_open], axis=0).mean(axis=0))
    return avg_close, avg_open, float(np.mean(seed_val_ics))


# ---------------------------------------------------------------------------
# Metrics Evaluation
# ---------------------------------------------------------------------------

def compute_slice_metrics(
    sub_df: pd.DataFrame,
    pred_col: str,
    target_col: str,
) -> dict[str, Any]:
    rank_ics: list[float] = []
    pear_ics: list[float] = []
    top20_ex: list[float] = []
    top50_ex: list[float] = []

    for _, g in sub_df.groupby("datetime", sort=True):
        p = g[pred_col].to_numpy(dtype=np.float64)
        y = g[target_col].to_numpy(dtype=np.float64)
        m = np.isfinite(p) & np.isfinite(y)
        if m.sum() < 20:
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
        top20_ex.append(float(y[order[: min(20, len(y))]].mean() - bm_mean))
        top50_ex.append(float(y[order[: min(50, len(y))]].mean() - bm_mean))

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
    }


def compute_pair_rank_corr(pred_df: pd.DataFrame, col_a: str, col_b: str) -> float:
    corrs: list[float] = []
    for _, g in pred_df.groupby("datetime", sort=False):
        a = g[col_a].to_numpy(dtype=np.float64)
        b = g[col_b].to_numpy(dtype=np.float64)
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() >= 20 and np.std(a[m]) > 1e-8 and np.std(b[m]) > 1e-8:
            r = spearmanr(a[m], b[m]).statistic
            if np.isfinite(r):
                corrs.append(float(r))
    return round(float(np.mean(corrs)), 4) if corrs else 0.0


# ---------------------------------------------------------------------------
# Main 14-Fold V3 Pipeline
# ---------------------------------------------------------------------------

def run_v3_training_pipeline(
    df: pd.DataFrame,
    bm: pd.DataFrame,
    all_feats: list[str],
    v2_feats: list[str],
    v3_feats: list[str],
    mkt_cols: list[str],
    out_dir: Path,
    device: torch.device,
    seeds: tuple[int, ...] = SEEDS,
    epochs: int = 22,
    batch_size: int = 32,
    lr: float = 2.0e-3,
    patience: int = 5,
    step_len: int = STEP_LEN,
    checkpoint_dir: Path | None = None,
    max_folds: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cal = pd.DatetimeIndex(sorted(df["datetime"].unique()))
    cal_map = {ts: i for i, ts in enumerate(cal)}
    T_total = len(cal)

    stocks = sorted(df["instrument"].unique())
    stk_map = {s: i for i, s in enumerate(stocks)}
    S_total = len(stocks)

    folds = build_purged_folds(cal)
    if max_folds is not None:
        folds = folds[:max_folds]

    for tc in REQUIRED_TARGETS:
        assert tc in df.columns, f"Missing required V3 target column: {tc}"

    amp_en, amp_dt, amp_sc = get_cuda_amp_config(device)
    print(
        f"[CSI300-V3 Deep] device={device} (amp={amp_en}, dtype={amp_dt}, scaler={amp_sc}), "
        f"T={T_total} days ({cal[0].date()}..{cal[-1].date()}), "
        f"S={S_total} stocks, F={len(all_feats)} (V2={len(v2_feats)}, V3={len(v3_feats)}), "
        f"D_mkt={len(mkt_cols)}, folds={len(folds)}, seeds={list(seeds)}, bs={batch_size}, ep={epochs}",
        flush=True,
    )

    row_t = df["datetime"].map(cal_map).to_numpy(dtype=np.int32)
    row_s = df["instrument"].map(stk_map).to_numpy(dtype=np.int32)
    x_raw_all = df[all_feats].to_numpy(dtype=np.float32)

    target_grids_full: dict[str, np.ndarray] = {}
    for tc in REQUIRED_TARGETS:
        grid = np.full((T_total, S_total), np.nan, dtype=np.float32)
        grid[row_t, row_s] = df[tc].to_numpy(dtype=np.float32)
        target_grids_full[tc] = grid

    bm_aligned = bm.set_index("datetime").reindex(cal).ffill()
    mkt_raw_all = bm_aligned[mkt_cols].to_numpy(dtype=np.float32)

    active_stocks_per_day: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in range(T_total)]
    row_indices_per_day: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(T_total)]
    uniq_t, starts, counts = np.unique(row_t, return_index=True, return_counts=True)
    for t_val, st, cnt in zip(uniq_t, starts, counts):
        active_stocks_per_day[int(t_val)] = row_s[st : st + cnt]
        row_indices_per_day[int(t_val)] = np.arange(st, st + cnt, dtype=np.int64)

    oof_chunks: list[pd.DataFrame] = []
    fold_records: list[dict[str, Any]] = []

    for f in folds:
        f_t0 = time.time()
        ckpt_parquet = checkpoint_dir / f"fold_v3_{f.name}.parquet" if checkpoint_dir else None
        ckpt_meta = checkpoint_dir / f"fold_v3_{f.name}.json" if checkpoint_dir else None

        if ckpt_parquet is not None and ckpt_parquet.exists() and ckpt_meta is not None and ckpt_meta.exists():
            chunk = pd.read_parquet(ckpt_parquet)
            rec = json.loads(ckpt_meta.read_text(encoding="utf-8"))
            oof_chunks.append(chunk)
            fold_records.append(rec)
            print(f"  [Fold {f.fold_id:2d}/{len(folds)} {f.name}] Loaded from checkpoint ({len(chunk)} rows)", flush=True)
            continue

        tr_end_ts = pd.Timestamp(f.train_end)
        va_start_ts = pd.Timestamp(f.valid_start)
        va_end_ts = pd.Timestamp(f.valid_end)
        te_start_ts = pd.Timestamp(f.test_start)
        te_end_ts = pd.Timestamp(f.test_end)

        tr_end_idx = cal_map[tr_end_ts]
        va_start_idx = cal_map[va_start_ts]
        va_end_idx = cal_map[va_end_ts]
        te_start_idx = cal_map[te_start_ts]
        te_end_idx = cal_map[te_end_ts]

        # Strict runtime anti-leakage assertions
        assert va_start_idx - tr_end_idx - 1 >= MIN_PURGE_TRADING_DAYS
        assert te_start_idx - va_end_idx - 1 >= MIN_PURGE_TRADING_DAYS
        assert (va_start_ts - tr_end_ts).days >= MIN_PURGE_CALENDAR_DAYS
        assert (te_start_ts - va_end_ts).days >= MIN_PURGE_CALENDAR_DAYS

        # Slice strictly <= te_end_idx
        fold_row_mask = row_t <= te_end_idx
        train_row_mask_in_fold = row_t[fold_row_mask] <= tr_end_idx
        x_norm_fold, norm_stats = _fit_transform_fold_features(
            x_raw_all[fold_row_mask],
            train_row_mask_in_fold,
            n_v2_feats=len(v2_feats),
        )
        mkt_norm_fold = _fit_transform_fold_market(
            mkt_raw_all[: te_end_idx + 1],
            np.arange(te_end_idx + 1) <= tr_end_idx,
        )

        f_model = x_norm_fold.shape[1]
        x_grid = np.zeros((te_end_idx + 1, S_total, f_model), dtype=np.float32)
        x_grid[row_t[fold_row_mask], row_s[fold_row_mask]] = x_norm_fold

        fold_targets = {tc: g[: te_end_idx + 1] for tc, g in target_grids_full.items()}
        panel = DailySequencePanelV3(
            x_grid=x_grid,
            mkt_grid=mkt_norm_fold,
            target_grids=fold_targets,
            active_stocks_per_day=active_stocks_per_day[: te_end_idx + 1],
            device=device,
            step_len=step_len,
        )

        tr_start_train_idx = min(step_len - 1, max(0, tr_end_idx - 30))
        tr_days = np.arange(tr_start_train_idx, tr_end_idx + 1, dtype=np.int32)
        va_days = np.arange(va_start_idx, va_end_idx + 1, dtype=np.int32)
        te_days = np.arange(te_start_idx, te_end_idx + 1, dtype=np.int32)

        m_close_te, m_open_te, m_val_ic = train_fold_master_v3(
            panel,
            tr_days,
            va_days,
            te_days,
            device=device,
            seeds=seeds,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            patience=patience,
        )

        g_close_te, g_open_te, g_val_ic = train_fold_gru_v3(
            panel,
            tr_days,
            va_days,
            te_days,
            device=device,
            seeds=seeds,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            patience=patience,
        )

        te_row_list: list[np.ndarray] = []
        mc_list, mo_list, gc_list, go_list, bc_list, bo_list = [], [], [], [], [], []
        for t_int in te_days:
            tk = int(t_int)
            r_idx = row_indices_per_day[tk]
            if len(r_idx) == 0:
                continue
            pmc, pmo = m_close_te[tk], m_open_te[tk]
            pgc, pgo = g_close_te[tk], g_open_te[tk]
            pbc = _cs_zscore_1d(0.5 * pmc + 0.5 * pgc)
            pbo = _cs_zscore_1d(0.5 * pmo + 0.5 * pgo)
            te_row_list.append(r_idx)
            mc_list.append(pmc)
            mo_list.append(pmo)
            gc_list.append(pgc)
            go_list.append(pgo)
            bc_list.append(pbc)
            bo_list.append(pbo)

        all_te_rows = np.concatenate(te_row_list)
        chunk = pd.DataFrame(
            {
                "datetime": df["datetime"].iloc[all_te_rows].to_numpy(),
                "instrument": df["instrument"].iloc[all_te_rows].to_numpy(),
                "master_v3_close": np.concatenate(mc_list).astype(np.float32),
                "master_v3_open": np.concatenate(mo_list).astype(np.float32),
                "gru_v3_close": np.concatenate(gc_list).astype(np.float32),
                "gru_v3_open": np.concatenate(go_list).astype(np.float32),
                "deep_v3_close_blend": np.concatenate(bc_list).astype(np.float32),
                "deep_v3_open_blend": np.concatenate(bo_list).astype(np.float32),
                "fold": f.name,
            }
        )

        eval_c = chunk.copy()
        for tc in ("y_1d", "y_1d_open", "y_3d", "y_5d_neut"):
            eval_c[tc] = df[tc].iloc[all_te_rows].to_numpy(dtype=np.float32)

        bc_y1 = compute_slice_metrics(eval_c, "deep_v3_close_blend", "y_1d")["rank_ic_mean"]
        bc_y3 = compute_slice_metrics(eval_c, "deep_v3_close_blend", "y_3d")["rank_ic_mean"]
        bo_y1o = compute_slice_metrics(eval_c, "deep_v3_open_blend", "y_1d_open")["rank_ic_mean"]
        bc_y5n = compute_slice_metrics(eval_c, "deep_v3_close_blend", "y_5d_neut")["rank_ic_mean"]

        rec = asdict(f)
        rec.update(
            {
                "norm_stats": norm_stats,
                "master_v3_val_rank_ic": round(m_val_ic, 5),
                "gru_v3_val_rank_ic": round(g_val_ic, 5),
                "deep_v3_close_blend_y1d_ic": bc_y1,
                "deep_v3_close_blend_y3d_ic": bc_y3,
                "deep_v3_open_blend_y1d_open_ic": bo_y1o,
                "deep_v3_close_blend_y5d_neut_ic": bc_y5n,
                "n_test_rows": int(len(chunk)),
                "elapsed_sec": round(time.time() - f_t0, 1),
            }
        )
        oof_chunks.append(chunk)
        fold_records.append(rec)

        if ckpt_parquet is not None and ckpt_meta is not None:
            chunk.to_parquet(ckpt_parquet, index=False)
            ckpt_meta.write_text(json.dumps(rec, indent=2), encoding="utf-8")

        print(
            f"  [Fold {f.fold_id:2d}/{len(folds)} {f.name}] gap=({f.train_to_valid_strict_td_gap}td/{f.valid_to_test_strict_td_gap}td) "
            f"val=(M:{m_val_ic:+.4f},G:{g_val_ic:+.4f}) "
            f"te=(y1d:{bc_y1 or 0:+.4f}, y1d_open:{bo_y1o or 0:+.4f}, y3d:{bc_y3 or 0:+.4f}, y5n:{bc_y5n or 0:+.4f}) "
            f"t={rec['elapsed_sec']}s",
            flush=True,
        )

        del x_grid, x_norm_fold, panel
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()

    pred_df = pd.concat(oof_chunks, ignore_index=True)
    pred_df = pred_df.sort_values(["datetime", "instrument"]).reset_index(drop=True)

    model_cols = [
        "master_v3_close",
        "master_v3_open",
        "gru_v3_close",
        "gru_v3_open",
        "deep_v3_close_blend",
        "deep_v3_open_blend",
    ]
    assert not pred_df.duplicated(subset=["datetime", "instrument"]).any()
    for col in model_cols:
        assert np.isfinite(pred_df[col].to_numpy()).all(), f"Non-finite values in {col}!"

    pred_indexed = pred_df.set_index(["datetime", "instrument"])
    pred_path = out_dir / "pred_deep_v3_oof.parquet"
    pred_indexed.to_parquet(pred_path)

    eval_targets = [c for c in ("y_1d", "y_1d_open", "y_3d", "y_3d_soft", "y_5d_neut", "y_5d") if c in df.columns]
    eval_df = pred_df.merge(
        df[["datetime", "instrument"] + eval_targets],
        on=["datetime", "instrument"],
        how="left",
    )
    eval_df["year"] = eval_df["datetime"].dt.year

    summary: dict[str, Any] = {}
    windows = {
        "full_2020_2026": eval_df,
        "is_2020_2022": eval_df[eval_df["year"] <= 2022],
        "oos_2023_2026": eval_df[eval_df["year"] >= 2023],
    }
    for w_name, w_df in windows.items():
        summary[w_name] = {
            m_col: {tc: compute_slice_metrics(w_df, m_col, tc) for tc in eval_targets}
            for m_col in model_cols
        }

    yearly_targets = [c for c in ("y_1d", "y_1d_open", "y_3d", "y_5d_neut") if c in eval_targets]
    yearly: dict[str, Any] = {}
    for yr, y_df in eval_df.groupby("year", sort=True):
        yearly[str(int(yr))] = {
            m_col: {tc: compute_slice_metrics(y_df, m_col, tc) for tc in yearly_targets}
            for m_col in model_cols
        }

    metrics: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "elapsed_sec": round(time.time() - t_start, 1),
        "config": {
            "seeds": list(seeds),
            "step_len": step_len,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "patience": patience,
            "min_purge_trading_days": MIN_PURGE_TRADING_DAYS,
            "min_purge_calendar_days": MIN_PURGE_CALENDAR_DAYS,
            "n_raw_features": len(all_feats),
            "n_v2_features": len(v2_feats),
            "n_v3_features": len(v3_feats),
            "n_market_features": len(mkt_cols),
            "v2_feature_cols": v2_feats,
            "v3_feature_cols": v3_feats,
            "market_cols": mkt_cols,
            "master_v3_loss_weights": {"y_1d": 0.28, "y_3d": 0.24, "y_1d_open": 0.23, "y_5d_neut": 0.25},
            "master_v3_close_head_weights": {"y_1d": 0.45, "y_3d": 0.35, "y_5d_neut": 0.20},
            "master_v3_open_head_weights": {"y_1d_open": 0.55, "y_3d": 0.30, "y_5d_neut": 0.15},
            "gru_v3_loss_weights": {"y_1d_soft": 0.35, "y_3d_soft": 0.35, "y_1d_open": 0.30},
            "gru_v3_close_head_weights": {"y_1d_soft": 0.55, "y_3d_soft": 0.45},
            "gru_v3_open_head_weights": {"y_1d_open": 0.65, "y_3d_soft": 0.35},
            "composite_loss_weights": {"pearson_ic": 0.35, "soft_spearman_ic": 0.25, "topk_tail": 0.40},
        },
        "models": model_cols,
        "n_oos_rows": int(len(pred_df)),
        "n_oos_dates": int(pred_df["datetime"].nunique()),
        "oos_date_range": [str(pred_df["datetime"].min().date()), str(pred_df["datetime"].max().date())],
        "model_correlations": {
            "master_v3_close_vs_gru_v3_close": compute_pair_rank_corr(pred_df, "master_v3_close", "gru_v3_close"),
            "master_v3_open_vs_gru_v3_open": compute_pair_rank_corr(pred_df, "master_v3_open", "gru_v3_open"),
            "deep_v3_close_vs_open": compute_pair_rank_corr(pred_df, "deep_v3_close_blend", "deep_v3_open_blend"),
        },
        "folds": fold_records,
        "summary": summary,
        "yearly": yearly,
    }

    metrics_path = out_dir / "deep_v3_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[CSI300-V3 Deep] Saved {pred_path} ({pred_indexed.shape}) and {metrics_path} in {metrics['elapsed_sec']}s",
        flush=True,
    )
    return pred_indexed, metrics


# ---------------------------------------------------------------------------
# Compact Colab Upload Bundle Builder
# ---------------------------------------------------------------------------

def build_compact_upload_bundle(data_dir: Path, upload_dir: Path) -> None:
    """Merge V2 + V3 features & required targets into compact float32 zstd parquet for fast Colab upload."""
    import shutil

    upload_dir.mkdir(parents=True, exist_ok=True)
    df, bm, all_feats, v2_feats, v3_feats, mkt_cols = load_v3_dataset_and_regime(data_dir)
    keep_targets = [c for c in ("y_1d", "y_3d", "y_1d_open", "y_1d_soft", "y_3d_soft", "y_5d_neut", "y_5d") if c in df.columns]
    cols = all_feats + keep_targets
    out_df = df[["datetime", "instrument"] + cols].copy()
    for c in cols:
        out_df[c] = out_df[c].astype(np.float32)
    out_df = out_df.set_index(["datetime", "instrument"])
    out_df.to_parquet(upload_dir / "csi300_v3_merged.parquet", compression="zstd")

    shutil.copy2(data_dir / "benchmark_regime.parquet", upload_dir / "benchmark_regime.parquet")
    script_dir = Path(__file__).resolve().parent
    shutil.copy2(Path(__file__).resolve(), upload_dir / "train_deep_v3_colab.py")
    gbdt_script = script_dir / "train_gbdt_v3_short.py"
    if gbdt_script.is_file():
        shutil.copy2(gbdt_script, upload_dir / "train_gbdt_v3_short.py")

    bundle_meta = {
        "v2_feature_cols": v2_feats,
        "v3_feature_cols": v3_feats,
        "mkt_cols": mkt_cols,
        "target_cols": keep_targets,
        "n_rows": int(len(out_df)),
    }
    (upload_dir / "csi300_v3_bundle_meta.json").write_text(json.dumps(bundle_meta, indent=2), encoding="utf-8")
    for p in sorted(upload_dir.iterdir()):
        print(f"  [Bundle] {p.name}: {p.stat().st_size / 1e6:.2f} MB", flush=True)


# ---------------------------------------------------------------------------
# Synthetic Dry-Run Self-Test (Verifies Shapes, NaN Safety, Purge & Fold-Only Norm)
# ---------------------------------------------------------------------------

def run_synthetic_dry_run(device: torch.device) -> None:
    import tempfile

    print(f"[V3 Dry-Run] Testing on device={device} ...", flush=True)
    rng = np.random.default_rng(77)
    dates = pd.bdate_range("2015-01-05", "2026-11-26")
    dates = dates[rng.random(len(dates)) < (242.0 / 260.0)]
    n_days = len(dates)
    n_stocks_total = 320
    n_feat_v2 = 40
    n_feat_v3 = 16
    all_stks = [f"SH{600000 + i:06d}" for i in range(n_stocks_total)]
    w_true = rng.normal(0.0, 0.25, size=(n_feat_v2 + n_feat_v3,)).astype(np.float32)

    rows_dt, rows_inst, x_list = [], [], []
    y1_l, y3_l, y1o_l, y1s_l, y3s_l, y5n_l = [], [], [], [], [], []
    for ti, dt in enumerate(dates):
        # Varying active stock count (250..290) to exercise padded-NaN masking!
        n_act = int(250 + (ti % 41))
        shift = (ti // 100) % (n_stocks_total - n_act)
        act = all_stks[shift : shift + n_act]
        x = rng.normal(0.0, 1.0, size=(n_act, n_feat_v2 + n_feat_v3)).astype(np.float32)
        if dt.year <= 2017:
            x[:, -6:] = np.nan
        sig = np.nan_to_num(x, nan=0.0) @ w_true
        y1 = 0.012 * sig + rng.normal(0.0, 0.025, size=n_act).astype(np.float32)
        y3 = 0.018 * sig + rng.normal(0.0, 0.038, size=n_act).astype(np.float32)
        y1o = 0.013 * sig + rng.normal(0.0, 0.025, size=n_act).astype(np.float32)
        y5n = (0.015 * sig + rng.normal(0.0, 0.045, size=n_act).astype(np.float32))
        y5n = y5n - y5n.mean()
        rows_dt.extend([dt] * n_act)
        rows_inst.extend(act)
        x_list.append(x)
        y1_l.append(y1)
        y3_l.append(y3)
        y1o_l.append(y1o)
        y1s_l.append(y1 - 0.5 * y1.mean())
        y3s_l.append(y3 - 0.5 * y3.mean())
        y5n_l.append(y5n)

    v2_cols = [f"v2_{i:02d}" for i in range(n_feat_v2)]
    v3_cols = [f"intra_{i:02d}" for i in range(n_feat_v3)]
    df = pd.DataFrame(np.vstack(x_list), columns=v2_cols + v3_cols)
    df["datetime"] = rows_dt
    df["instrument"] = rows_inst
    df["y_1d"] = np.concatenate(y1_l)
    df["y_3d"] = np.concatenate(y3_l)
    df["y_1d_open"] = np.concatenate(y1o_l)
    df["y_1d_soft"] = np.concatenate(y1s_l)
    df["y_3d_soft"] = np.concatenate(y3s_l)
    df["y_5d_neut"] = np.concatenate(y5n_l)
    df["y_5d"] = df["y_5d_neut"]

    bm = pd.DataFrame(
        {
            "datetime": dates,
            "ret_1d": rng.normal(0.0, 0.01, size=n_days).astype(np.float32),
            "vol_20d": rng.uniform(0.10, 0.30, size=n_days).astype(np.float32),
            "breadth_above_ma60": rng.uniform(0.1, 0.9, size=n_days).astype(np.float32),
            "cs_std_5d": rng.uniform(0.02, 0.08, size=n_days).astype(np.float32),
        }
    )

    # Anti-leakage unit test: _fit_transform_fold_features must be bit-for-bit invariant to valid/test corruption
    x_test_mat = df[v2_cols + v3_cols].iloc[:5000].to_numpy(dtype=np.float32)
    tr_m = np.arange(5000) < 3000
    out_a, _ = _fit_transform_fold_features(x_test_mat, tr_m, n_v2_feats=n_feat_v2)
    x_corrupt = x_test_mat.copy()
    x_corrupt[~tr_m] = 1e6
    out_b, _ = _fit_transform_fold_features(x_corrupt, tr_m, n_v2_feats=n_feat_v2)
    assert np.array_equal(out_a[tr_m], out_b[tr_m]), "Fold normalization leaked non-train rows!"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        df.set_index(["datetime", "instrument"]).to_parquet(tmp_dir / "csi300_v3_merged.parquet")
        bm.to_parquet(tmp_dir / "benchmark_regime.parquet", index=False)
        (tmp_dir / "csi300_v3_bundle_meta.json").write_text(
            json.dumps({"v2_feature_cols": v2_cols, "v3_feature_cols": v3_cols, "mkt_cols": ["ret_1d", "vol_20d", "breadth_above_ma60", "cs_std_5d"]}),
            encoding="utf-8",
        )

        df_l, bm_l, all_f, v2_f, v3_f, m_cols = load_v3_dataset_and_regime(tmp_dir)
        all_folds = build_purged_folds(pd.DatetimeIndex(df_l["datetime"].unique()))
        assert len(all_folds) == 14
        for ff in all_folds:
            assert ff.train_to_valid_strict_td_gap >= 15
            assert ff.valid_to_test_strict_td_gap >= 15
            assert ff.train_to_valid_cal_days >= 22
            assert ff.valid_to_test_cal_days >= 22

        pred_df, metrics = run_v3_training_pipeline(
            df_l,
            bm_l,
            all_f,
            v2_f,
            v3_f,
            m_cols,
            out_dir=tmp_dir / "out",
            device=device,
            seeds=(42,),
            epochs=3,
            batch_size=24,
            patience=3,
            max_folds=1,
        )
        expected_cols = [
            "master_v3_close",
            "master_v3_open",
            "gru_v3_close",
            "gru_v3_open",
            "deep_v3_close_blend",
            "deep_v3_open_blend",
            "fold",
        ]
        assert list(pred_df.columns) == expected_cols
        assert pred_df.index.names == ["datetime", "instrument"]
        assert np.isfinite(pred_df[expected_cols[:-1]].to_numpy()).all()
        s_full = metrics["summary"]["full_2020_2026"]
        print(
            "[V3 Dry-Run PASSED] 14-fold purge & fold-only norm invariance OK; "
            f"close_blend y1d_IC={s_full['deep_v3_close_blend']['y_1d']['rank_ic_mean']}, "
            f"open_blend y1d_open_IC={s_full['deep_v3_open_blend']['y_1d_open']['rank_ic_mean']}, "
            f"corr={metrics['model_correlations']}",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CSI 300 V3 Short-Horizon Deep Cross-Sectional Trainer")
    p.add_argument("--data-dir", default="~/.qlib/csi300_v2_cache")
    p.add_argument("--out-dir", default="~/.qlib/csi300_v2_cache")
    p.add_argument("--checkpoint-dir", default="")
    p.add_argument("--device", default="", help="Force device: cuda, mps, or cpu")
    p.add_argument("--epochs", type=int, default=22)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2.0e-3)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--seeds", default="42,102,202")
    p.add_argument("--max-folds", type=int, default=0, help="Limit folds for debugging (0 = all 14)")
    p.add_argument("--build-bundle", default="", help="Build compact Colab upload bundle in this dir and exit")
    p.add_argument("--dry-run", action="store_true", help="Run synthetic dry-run locally")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.build_bundle:
        build_compact_upload_bundle(Path(args.data_dir).expanduser(), Path(args.build_bundle).expanduser())
        return

    device = pick_device(args.device or None)
    if args.dry_run:
        run_synthetic_dry_run(device)
        return

    data_dir = Path(args.data_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    ckpt_dir = Path(args.checkpoint_dir).expanduser() if args.checkpoint_dir else (out_dir / "deep_v3_checkpoints")
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())

    df, bm, all_feats, v2_feats, v3_feats, mkt_cols = load_v3_dataset_and_regime(data_dir)
    run_v3_training_pipeline(
        df=df,
        bm=bm,
        all_feats=all_feats,
        v2_feats=v2_feats,
        v3_feats=v3_feats,
        mkt_cols=mkt_cols,
        out_dir=out_dir,
        device=device,
        seeds=seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        checkpoint_dir=ckpt_dir,
        max_folds=args.max_folds if args.max_folds > 0 else None,
    )


if __name__ == "__main__":
    main()
