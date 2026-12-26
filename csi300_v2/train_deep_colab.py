"""CSI 300 V2 Steady Alpha — Deep Cross-Sectional Sequence Trainer (Colab L4/A100 or Local MPS/CPU).

Trains two genuinely orthogonal cross-sectional deep architectures across 14 semi-annual
Expanding Walk-Forward folds (2020H1–2026H2) with strict >= 15 trading days (>= 22 calendar days)
purge gaps between train/valid and valid/test:

1. `master_ic`: Market-Guided Stock-Wise + Temporal Attention (MASTER-lite)
   - Causal `benchmark_regime` market-state gate dynamically reweighting stock features & hidden states
   - Temporal GRU + Attention pooling over `step_len=20` trading days
   - Cross-sectional Stock-Wise Multi-Head Self-Attention across ~300 active CSI 300 constituents
2. `gru_rank_mh`: Multi-Horizon Cross-Sectional GRU + Residual Feature Gate
   - Cross-sectional relative context injection + Gated Residual Network (GRN) feature encoder
   - Multi-scale 2-layer causal GRU (last / 5d-mean / 20d-mean pooling) + cross-sectional demeaning
   - 3 simultaneous heads (`y_1d_neut`, `y_5d_neut`, `y_10d`) combined into a 5d-focused composite score

Loss: Composite Differentiable Pearson IC + Soft-Spearman Rank IC + Top-20% Pairwise Ranking Loss.
Anti-leakage:
- Feature winsorization, mean/std standardization, and imputation fit STRICTLY on each fold's train split.
- Per-fold strict trading-day purge gap >= 15 trading days strictly between max(train) & min(valid)
  and between max(valid) & min(test), plus >= 22 calendar days.
- 3 random seeds per fold averaged after per-date cross-sectional z-scoring.

Standalone script (requires only numpy, pandas, pyarrow, scipy, torch) for seamless Colab execution.
"""
from __future__ import annotations

import argparse
import copy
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

# Columns that must NEVER be used as model input features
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
    "y_5d",
    "y_10d",
    "y_1d_open",
    "y_5d_open",
    "y_1d_neut",
    "y_5d_neut",
    "y_10d_neut",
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


def build_purged_folds(
    cal: pd.DatetimeIndex,
    min_strict_td: int = MIN_PURGE_TRADING_DAYS,
    min_cal_days: int = MIN_PURGE_CALENDAR_DAYS,
    start_year: int = 2020,
    end_year: int | None = None,
) -> list[FoldSpec]:
    """Derive semi-annual Expanding Walk-Forward folds (2020H1..max_cal_year) on actual trading calendar.

    Guarantees strictly >= min_strict_td trading days strictly between max(train) & min(valid)
    and between max(valid) & min(test), AND >= min_cal_days calendar days for both gaps.
    """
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
            # Step back so strictly_between = te_first_idx - va_end_idx - 1 >= min_strict_td
            va_end_idx = te_first_idx - (min_strict_td + 1)
            while va_end_idx > 0 and (cal[te_first_idx] - cal[va_end_idx]).days < min_cal_days:
                va_end_idx -= 1
            assert va_end_idx > 0, f"Fold {name}: insufficient calendar history for valid_end"
            va_end_ts = cal[va_end_idx]

            va_dates = cal[(cal >= nom_va_s) & (cal <= va_end_ts)]
            assert len(va_dates) >= 20, f"Fold {name}: too few validation days ({len(va_dates)})"

            va_first_idx = cal_map[va_dates[0]]
            tr_end_idx = va_first_idx - (min_strict_td + 1)
            while tr_end_idx > 0 and (cal[va_first_idx] - cal[tr_end_idx]).days < min_cal_days:
                tr_end_idx -= 1
            assert tr_end_idx > 0, f"Fold {name}: insufficient calendar history for train_end"
            tr_end_ts = cal[tr_end_idx]

            tr_dates = cal[(cal >= train_start_ts) & (cal <= tr_end_ts)]
            assert len(tr_dates) >= 60, f"Fold {name}: too few train days ({len(tr_dates)})"

            tv_strict_td = cal_map[va_dates[0]] - cal_map[tr_dates[-1]] - 1
            vt_strict_td = cal_map[te_dates[0]] - cal_map[va_dates[-1]] - 1
            tv_cal_days = int((va_dates[0] - tr_dates[-1]).days)
            vt_cal_days = int((te_dates[0] - va_dates[-1]).days)

            assert tv_strict_td >= min_strict_td, f"Fold {name}: tv_strict_td={tv_strict_td} < {min_strict_td}"
            assert vt_strict_td >= min_strict_td, f"Fold {name}: vt_strict_td={vt_strict_td} < {min_strict_td}"
            assert tv_cal_days >= min_cal_days, f"Fold {name}: tv_cal_days={tv_cal_days} < {min_cal_days}"
            assert vt_cal_days >= min_cal_days, f"Fold {name}: vt_cal_days={vt_cal_days} < {min_cal_days}"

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


def load_dataset_and_regime(
    data_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str], dict[str, Any]]:
    """Load csi300_v2_dataset.parquet, benchmark_regime.parquet, and optional meta.json."""
    ds_path = data_dir / "csi300_v2_dataset.parquet"
    bm_path = data_dir / "benchmark_regime.parquet"
    meta_path = data_dir / "csi300_v2_meta.json"

    df = pd.read_parquet(ds_path)
    if isinstance(df.index, pd.MultiIndex):
        names = list(df.index.names)
        if names != ["datetime", "instrument"]:
            df.index = df.index.set_names(["datetime", "instrument"])
        df = df.reset_index()
    else:
        if "date" in df.columns and "datetime" not in df.columns:
            df = df.rename(columns={"date": "datetime"})
        if "symbol" in df.columns and "instrument" not in df.columns:
            df = df.rename(columns={"symbol": "instrument"})
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.tz_localize(None)
    df["instrument"] = df["instrument"].astype(str)
    df = df.sort_values(["datetime", "instrument"]).reset_index(drop=True)

    meta: dict[str, Any] = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}

    # Discover feature columns (respect meta.json schema if provided, while always double-checking exclusions)
    schema = meta.get("schema", {}) if isinstance(meta.get("schema"), dict) else {}
    candidate_feats: list[str] = []
    if isinstance(schema.get("feature_cols"), list) and len(schema["feature_cols"]) > 0:
        candidate_feats = [c for c in schema["feature_cols"] if c in df.columns]
    elif isinstance(meta.get("feature_cols"), list) and len(meta["feature_cols"]) > 0:
        candidate_feats = [c for c in meta["feature_cols"] if c in df.columns]
    elif isinstance(meta.get("feature_groups"), dict):
        seen: set[str] = set()
        for grp_cols in meta["feature_groups"].values():
            if isinstance(grp_cols, list):
                for c in grp_cols:
                    if c in df.columns and c not in seen:
                        candidate_feats.append(c)
                        seen.add(c)
    else:
        candidate_feats = list(df.columns)

    feature_cols: list[str] = []
    for c in candidate_feats:
        cl = c.lower()
        if c in NON_FEATURE_EXACT or cl in NON_FEATURE_EXACT:
            continue
        if any(cl.startswith(p) for p in NON_FEATURE_PREFIXES):
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        feature_cols.append(c)

    assert len(feature_cols) >= 5, f"Too few feature columns discovered: {len(feature_cols)}"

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

    # Derive stationary trend ratios if raw close & MAs exist
    if "close" in bm.columns:
        close_s = bm["close"].astype(np.float64).replace(0.0, np.nan)
        for ma_name in ("ma20", "ma60", "ma120", "ma200"):
            if ma_name in bm.columns and f"close_vs_{ma_name}" not in bm.columns:
                ma_s = bm[ma_name].astype(np.float64).replace(0.0, np.nan)
                bm[f"close_vs_{ma_name}"] = (close_s / ma_s - 1.0).astype(np.float32)

    if isinstance(schema.get("market_state_cols"), list) and len(schema["market_state_cols"]) > 0:
        mkt_cols = [c for c in schema["market_state_cols"] if c in bm.columns and pd.api.types.is_numeric_dtype(bm[c])]
    else:
        mkt_cols = []
        for c in bm.columns:
            cl = c.lower()
            if c in NON_STATIONARY_BENCH_EXACT or cl in NON_STATIONARY_BENCH_EXACT:
                continue
            if not pd.api.types.is_numeric_dtype(bm[c]):
                continue
            mkt_cols.append(c)

    if len(mkt_cols) == 0:
        # Fallback: compute basic causal market returns/vol from close
        if "close" in bm.columns:
            ret1 = bm["close"].pct_change().fillna(0.0)
            bm["bm_ret_5d"] = bm["close"].pct_change(5).fillna(0.0)
            bm["bm_ret_20d"] = bm["close"].pct_change(20).fillna(0.0)
            bm["bm_vol_20d"] = ret1.rolling(20, min_periods=5).std().fillna(0.0)
            mkt_cols = ["bm_ret_5d", "bm_ret_20d", "bm_vol_20d"]
        else:
            bm["bm_const"] = 0.0
            mkt_cols = ["bm_const"]

    return df, bm, feature_cols, mkt_cols, meta


def _fit_transform_fold_features(
    x_raw: np.ndarray,
    train_row_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Strict train-split-only winsorize (0.5%/99.5%) + standardize + clip[-5, 5] + 0-impute.

    Appends 1 row-local feature (`non_nan_frac`) standardized strictly using train_row_mask.
    """
    n_rows, n_feat = x_raw.shape
    non_nan_frac = np.isfinite(x_raw).mean(axis=1, keepdims=True).astype(np.float32)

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

    x_out = np.empty((n_rows, n_feat + 1), dtype=np.float32)
    for j in range(n_feat):
        col = x_raw[:, j]
        fin_mask = np.isfinite(col)
        z = np.zeros(n_rows, dtype=np.float32)
        if fin_mask.any():
            vals = np.clip(col[fin_mask], q_low[j], q_high[j])
            vals = (vals - means[j]) / (stds[j] + 1e-6)
            z[fin_mask] = np.clip(vals, -5.0, 5.0)
        x_out[:, j] = z

    # Standardize non_nan_frac strictly on train rows
    frac_tr = non_nan_frac[train_row_mask, 0]
    f_mu = float(frac_tr.mean())
    f_sd = float(frac_tr.std())
    f_sd = f_sd if f_sd > 1e-6 else 1.0
    x_out[:, n_feat] = np.clip((non_nan_frac[:, 0] - f_mu) / f_sd, -5.0, 5.0)

    stats = {
        "train_rows": int(train_row_mask.sum()),
        "n_raw_features": int(n_feat),
        "n_model_features": int(n_feat + 1),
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
# Differentiable Cross-Sectional IC + Soft-Spearman + Top-K Ranking Loss
# ---------------------------------------------------------------------------

def _exact_cs_rank_pct(y: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Compute exact cross-sectional percentile rank in [0, 1] for valid entries (no grad needed)."""
    with torch.no_grad():
        B, N = y.shape
        y_safe = y.masked_fill(~valid_mask, -1e9)
        order = torch.argsort(y_safe, dim=-1, descending=False)
        ranks = torch.zeros_like(y)
        arange_n = torch.arange(N, device=y.device, dtype=y.dtype).unsqueeze(0).expand(B, N)
        ranks.scatter_(1, order, arange_n)
        # Invalid entries occupy the lowest slots [0, n_invalid - 1]; shift so valid starts at 0
        cnt = valid_mask.sum(dim=-1, keepdim=True).float().clamp(min=2.0)
        n_invalid = float(N) - cnt
        pct = ((ranks - n_invalid) / (cnt - 1.0)).clamp(0.0, 1.0)
        return pct * valid_mask.float()


def composite_ic_rank_loss(
    score: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    min_valid_stocks: int = 20,
) -> torch.Tensor:
    """Composite Differentiable Cross-Sectional Loss:
    0.45 * (-Pearson IC) + 0.30 * (-Differentiable Soft-Spearman IC) + 0.25 * Top-20% Pairwise/ListNet Loss.
    """
    score = score.float()
    target = target.float()
    valid_mask = valid_mask & torch.isfinite(target) & torch.isfinite(score)

    cnt = valid_mask.sum(dim=-1)  # (B,)
    good_days = cnt >= min_valid_stocks
    if not good_days.any():
        return (score * 0.0).sum()

    s_raw = score[good_days]
    y_raw = target[good_days]
    m = valid_mask[good_days]
    mf = m.float()
    cnt_f = mf.sum(dim=-1, keepdim=True).clamp(min=1.0)

    # Zero out invalid/NaN entries via torch.where BEFORE arithmetic (avoid IEEE NaN * 0.0 = NaN!)
    zeros_s = torch.zeros_like(s_raw)
    zeros_y = torch.zeros_like(y_raw)
    s = torch.where(m, s_raw, zeros_s)
    y = torch.where(m, y_raw, zeros_y)

    # Demean & z-score cross-sectionally
    s_mu = s.sum(dim=-1, keepdim=True) / cnt_f
    y_mu = y.sum(dim=-1, keepdim=True) / cnt_f
    s_c = (s - s_mu) * mf
    y_c = (y - y_mu) * mf

    s_var = (s_c * s_c).sum(dim=-1, keepdim=True) / cnt_f
    y_var = (y_c * y_c).sum(dim=-1, keepdim=True) / cnt_f
    s_std = torch.sqrt(s_var + 1e-6)
    y_std = torch.sqrt(y_var + 1e-6)

    # 1. Pearson Cross-Sectional IC
    cov = (s_c * y_c).sum(dim=-1) / cnt_f.squeeze(-1)
    pearson_ic = cov / (s_std.squeeze(-1) * y_std.squeeze(-1) + 1e-6)
    loss_pearson = -pearson_ic.mean()

    # Standardized clamped score for smooth ranking terms
    s_z = ((s_c / (s_std + 1e-4)).clamp(-6.0, 6.0)) * mf
    y_z = ((y_c / (y_std + 1e-4)).clamp(-5.0, 5.0)) * mf
    y_pct = _exact_cs_rank_pct(y, m)  # [0, 1]

    # 2. Differentiable Soft-Spearman IC via smooth pairwise sigmoid ranks
    # diff[b, i, j] = s_z[b, i] - s_z[b, j]
    diff = s_z.unsqueeze(2) - s_z.unsqueeze(1)  # (B_g, N, N)
    p_gt = torch.sigmoid(diff / 0.5) * mf.unsqueeze(1)  # mask invalid columns j
    r_soft = (p_gt.sum(dim=-1) / cnt_f.squeeze(-1).unsqueeze(-1)) * mf  # (B_g, N) in [0, 1]

    rs_mu = (r_soft * mf).sum(dim=-1, keepdim=True) / cnt_f
    yp_mu = (y_pct * mf).sum(dim=-1, keepdim=True) / cnt_f
    rs_c = (r_soft - rs_mu) * mf
    yp_c = (y_pct - yp_mu) * mf
    rs_std = torch.sqrt((rs_c * rs_c).sum(dim=-1) / cnt_f.squeeze(-1) + 1e-6)
    yp_std = torch.sqrt((yp_c * yp_c).sum(dim=-1) / cnt_f.squeeze(-1) + 1e-6)
    soft_spearman = ((rs_c * yp_c).sum(dim=-1) / cnt_f.squeeze(-1)) / (rs_std * yp_std + 1e-6)
    loss_spearman = -soft_spearman.mean()

    # 3. Top-20% Tail-Focused Pairwise Ranking Loss + Softmax Top-K Return Gain
    top_mask = (y_pct >= 0.80) & m
    y_gain = (y_pct.unsqueeze(2) - y_pct.unsqueeze(1)).clamp(min=0.0)
    pair_mask = top_mask.unsqueeze(2) & m.unsqueeze(1) & (y_gain > 0.02)
    pair_weights = y_gain * pair_mask.float()
    pair_losses = F.softplus(-diff / 0.5) * pair_weights
    w_sum = pair_weights.sum(dim=(1, 2)).clamp(min=1e-6)
    loss_pairwise = (pair_losses.sum(dim=(1, 2)) / w_sum).mean()

    # Softmax Top-K expected excess return (emphasizes top ~10%-15% precision)
    s_masked = s_z.masked_fill(~m, -1e9)
    p_top = torch.softmax(s_masked / 0.40, dim=-1)
    loss_topk_ret = -(p_top * y_z).sum(dim=-1).mean()

    loss_topk = 0.70 * loss_pairwise + 0.30 * loss_topk_ret

    # Tiny L2 logit stabilizer so raw scores stay well-conditioned
    reg = 1e-4 * ((s * mf) ** 2).sum() / mf.sum().clamp(min=1.0)

    return 0.45 * loss_pearson + 0.30 * loss_spearman + 0.25 * loss_topk + reg


# ---------------------------------------------------------------------------
# Model 1: Market-Guided Stock-Wise + Temporal Attention (MASTER-lite)
# ---------------------------------------------------------------------------

class MasterICNet(nn.Module):
    """Market-Guided Temporal + Cross-Sectional Stock-Wise Self-Attention Network."""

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

        # 1. Market-state feature gate (strictly causal T-day benchmark_regime -> reweight F features)
        self.mkt_feat_gate = nn.Sequential(
            nn.Linear(d_mkt, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, d_feat),
        )
        # Initialize final gate bias near 0 -> 2*sigmoid(0) = 1.0 (identity start)
        nn.init.zeros_(self.mkt_feat_gate[-1].bias)
        nn.init.normal_(self.mkt_feat_gate[-1].weight, std=0.02)

        # 2. Temporal encoder over step_len=20 days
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
        # Temporal attention pooling query
        self.temp_attn_q = nn.Linear(d_model, 1)
        self.temp_norm = nn.LayerNorm(d_model)

        # Market-state representation gate
        self.mkt_hid_gate = nn.Sequential(
            nn.Linear(d_mkt, 32),
            nn.GELU(),
            nn.Linear(32, d_model),
        )
        nn.init.zeros_(self.mkt_hid_gate[-1].bias)
        nn.init.normal_(self.mkt_hid_gate[-1].weight, std=0.02)

        # 3. Cross-sectional Stock-Wise Multi-Head Self-Attention across CSI 300 constituents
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
        self.cross_gate = nn.Parameter(torch.tensor(0.0))  # sigmoid(0) = 0.5 blend

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        x_seq: torch.Tensor,
        mkt_t: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        x_seq: (B, N, L, F)
        mkt_t: (B, D_mkt)
        valid_mask: (B, N) bool, True = active CSI 300 stock
        returns: (B, N) scores
        """
        B, N, L, F_in = x_seq.shape

        # Market-guided feature gating
        feat_gate = 2.0 * torch.sigmoid(self.mkt_feat_gate(mkt_t))  # (B, F)
        x_g = x_seq * feat_gate.view(B, 1, 1, F_in)

        # Temporal encoding per stock
        h_in = self.in_proj(x_g.reshape(B * N, L, F_in))  # (B*N, L, D)
        h_seq, _ = self.temp_gru(h_in)  # (B*N, L, D)
        attn_w = torch.softmax(self.temp_attn_q(h_seq), dim=1)  # (B*N, L, 1)
        h_pool = (h_seq * attn_w).sum(dim=1)  # (B*N, D)
        h_temp = self.temp_norm(h_pool + h_seq[:, -1, :]).view(B, N, self.d_model)

        # Market-guided hidden gating
        hid_gate = 2.0 * torch.sigmoid(self.mkt_hid_gate(mkt_t))  # (B, D)
        h_temp = h_temp * hid_gate.unsqueeze(1)

        # Zero out padded slots before cross-sectional self-attention
        mf = valid_mask.unsqueeze(-1).to(h_temp.dtype)
        h_temp = h_temp * mf

        # Stock-wise Multi-Head Self-Attention across valid constituents on each date
        pad_mask = ~valid_mask  # True = ignore
        h_cross = self.cross_attn(h_temp, src_key_padding_mask=pad_mask) * mf

        alpha = torch.sigmoid(self.cross_gate)
        h_out = h_temp + alpha * (h_cross - h_temp)
        scores = self.head(h_out).squeeze(-1)  # (B, N)
        return scores


# ---------------------------------------------------------------------------
# Model 2: Multi-Horizon Cross-Sectional GRU + Residual Feature Gate
# ---------------------------------------------------------------------------

class GatedResidualBlock(nn.Module):
    """Residual GLU Feature Gate block."""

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


class GRURankMultiHorizonNet(nn.Module):
    """Multi-Horizon Cross-Sectional GRU + Residual Feature Gate (3 heads: 1d, 5d, 10d)."""

    def __init__(
        self,
        d_feat: int,
        d_hidden: int = 96,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.d_feat = d_feat
        self.d_hidden = d_hidden

        # Input receives [x_raw_norm, x_cs_zscore] -> 2 * d_feat
        self.feat_gate = GatedResidualBlock(d_feat * 2, d_hidden, dropout=dropout)

        # 2-layer causal GRU
        self.gru = nn.GRU(
            input_size=d_hidden,
            hidden_size=d_hidden,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )

        # Multi-scale temporal fusion (last step + 5d mean + 20d mean)
        self.temp_fuse = GatedResidualBlock(d_hidden * 3, d_hidden, dropout=dropout)

        # Cross-sectional relative head trunk: [h_rep, h_rep - cs_mean(h_rep)] -> 2 * d_hidden
        self.shared_trunk = nn.Sequential(
            nn.Linear(d_hidden * 2, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )

        # 3 horizon heads
        self.head_1d = nn.Linear(d_hidden, 1)
        self.head_5d = nn.Linear(d_hidden, 1)
        self.head_10d = nn.Linear(d_hidden, 1)

    def forward(
        self,
        x_seq: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x_seq: (B, N, L, F)
        valid_mask: (B, N) bool
        returns: (pred_1d, pred_5d, pred_10d), each (B, N)
        """
        B, N, L, F_in = x_seq.shape
        mf = valid_mask.view(B, N, 1, 1).to(x_seq.dtype)
        cnt = mf.sum(dim=1, keepdim=True).clamp(min=1.0)

        # Strictly same-date cross-sectional relative context at each step l in [t-L+1..t]
        cs_mu = (x_seq * mf).sum(dim=1, keepdim=True) / cnt
        cs_var = (((x_seq - cs_mu) * mf) ** 2).sum(dim=1, keepdim=True) / cnt
        x_cs = ((x_seq - cs_mu) / torch.sqrt(cs_var + 1e-4)).clamp(-5.0, 5.0) * mf

        x_cat = torch.cat([x_seq * mf, x_cs], dim=-1)  # (B, N, L, 2F)
        h_in = self.feat_gate(x_cat.reshape(B * N, L, F_in * 2))  # (B*N, L, H)

        h_seq, _ = self.gru(h_in)  # (B*N, L, H)
        h_last = h_seq[:, -1, :]
        h_mean5 = h_seq[:, -min(5, L) :, :].mean(dim=1)
        h_mean20 = h_seq.mean(dim=1)

        h_rep = self.temp_fuse(torch.cat([h_last, h_mean5, h_mean20], dim=-1)).view(B, N, self.d_hidden)

        # Cross-sectional demeaning in latent space
        mf_rep = valid_mask.unsqueeze(-1).to(h_rep.dtype)
        cnt_rep = mf_rep.sum(dim=1, keepdim=True).clamp(min=1.0)
        h_mean_cs = (h_rep * mf_rep).sum(dim=1, keepdim=True) / cnt_rep
        h_rel = (h_rep - h_mean_cs) * mf_rep

        z = self.shared_trunk(torch.cat([h_rep * mf_rep, h_rel], dim=-1))
        p1 = self.head_1d(z).squeeze(-1)
        p5 = self.head_5d(z).squeeze(-1)
        p10 = self.head_10d(z).squeeze(-1)
        return p1, p5, p10


# ---------------------------------------------------------------------------
# Fast Dense-Grid Sequence Batching (Zero Future Leakage, Low RAM)
# ---------------------------------------------------------------------------

class DailySequencePanel:
    """GPU-resident dense (T+L-1, S+1, F) grid for zero-copy vectorized (B, N_max, L, F) batch slicing."""

    def __init__(
        self,
        x_grid: np.ndarray,
        mkt_grid: np.ndarray,
        y1_grid: np.ndarray,
        y5_grid: np.ndarray,
        y10_grid: np.ndarray,
        active_stocks_per_day: list[np.ndarray],
        device: torch.device,
        step_len: int = STEP_LEN,
    ):
        T, S, F_dim = x_grid.shape
        self.y5_grid = y5_grid
        self.active_stocks = active_stocks_per_day
        self.step_len = step_len
        self.n_feat = F_dim
        self.d_mkt = mkt_grid.shape[1]
        self.device = device

        # Pad time axis with (step_len - 1) leading zeros and stock axis with 1 dummy zero slot (index S)
        pad_t = step_len - 1
        x_padded = np.zeros((T + pad_t, S + 1, F_dim), dtype=np.float32)
        x_padded[pad_t:, :S, :] = x_grid

        y1_padded = np.full((T, S + 1), np.nan, dtype=np.float32)
        y5_padded = np.full((T, S + 1), np.nan, dtype=np.float32)
        y10_padded = np.full((T, S + 1), np.nan, dtype=np.float32)
        y1_padded[:, :S] = y1_grid
        y5_padded[:, :S] = y5_grid
        y10_padded[:, :S] = y10_grid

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
        self.y1_t = torch.from_numpy(y1_padded).float().to(device)
        self.y5_t = torch.from_numpy(y5_padded).float().to(device)
        self.y10_t = torch.from_numpy(y10_padded).float().to(device)
        self.stk_idx_t = torch.from_numpy(stk_idx_pad).long().to(device)
        self.valid_t = torch.from_numpy(valid_pad).to(device)
        self.counts_np = counts_arr
        self.offsets_t = torch.arange(step_len, device=device, dtype=torch.long)  # [0, 1, ..., L-1]

    def get_batch(
        self,
        day_indices: np.ndarray,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        """Vectorized on-device causal [t - L + 1 .. t] gather with zero Python loops."""
        counts = self.counts_np[day_indices].tolist()
        n_b = max(counts) if counts else 1
        d_idx = torch.as_tensor(day_indices, device=self.device, dtype=torch.long)

        # In x_t, original day t sits at index t + (L - 1); window [t .. t + L - 1] is [t-L+1 .. t]
        t_win = d_idx.unsqueeze(1) + self.offsets_t.unsqueeze(0)  # (B, L)
        stks = self.stk_idx_t[d_idx, :n_b]                         # (B, N_b)
        v_b = self.valid_t[d_idx, :n_b]                            # (B, N_b)

        # Gather x_b: (B, N_b, L, F)
        x_b = self.x_t[t_win.unsqueeze(1), stks.unsqueeze(2)]
        m_b = self.mkt_t[d_idx]
        d_col = d_idx.unsqueeze(1)
        y1_b = self.y1_t[d_col, stks]
        y5_b = self.y5_t[d_col, stks]
        y10_b = self.y10_t[d_col, stks]
        return x_b, m_b, y1_b, y5_b, y10_b, v_b, counts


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


def _eval_rank_ic_from_preds(
    day_preds: dict[int, np.ndarray],
    panel: DailySequencePanel,
) -> float:
    ics: list[float] = []
    for t_int, pred in day_preds.items():
        stks = panel.active_stocks[t_int]
        y5 = panel.y5_grid[t_int, stks]
        m = np.isfinite(pred) & np.isfinite(y5)
        if m.sum() < 20:
            continue
        p_m = pred[m]
        y_m = y5[m]
        if np.std(p_m) < 1e-8 or np.std(y_m) < 1e-8:
            continue
        r = spearmanr(p_m, y_m).statistic
        if np.isfinite(r):
            ics.append(float(r))
    return float(np.mean(ics)) if ics else 0.0


@torch.no_grad()
def _predict_master(
    net: MasterICNet,
    panel: DailySequencePanel,
    day_indices: np.ndarray,
    device: torch.device,
    batch_size: int = 16,
    use_bf16: bool = False,
) -> dict[int, np.ndarray]:
    net.eval()
    preds: dict[int, np.ndarray] = {}
    for i in range(0, len(day_indices), batch_size):
        b_days = day_indices[i : i + batch_size]
        x_b, m_b, _, _, _, v_b, counts = panel.get_batch(b_days, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            sc = net(x_b, m_b, v_b).float().cpu().numpy()
        for bi, (t_int, cnt) in enumerate(zip(b_days, counts)):
            preds[int(t_int)] = _cs_zscore_1d(sc[bi, :cnt])
    return preds


@torch.no_grad()
def _predict_gru_mh(
    net: GRURankMultiHorizonNet,
    panel: DailySequencePanel,
    day_indices: np.ndarray,
    device: torch.device,
    batch_size: int = 16,
    use_bf16: bool = False,
) -> dict[int, np.ndarray]:
    """Combine 3 heads into a 5d-focused composite score: 0.15*z(1d) + 0.65*z(5d) + 0.20*z(10d)."""
    net.eval()
    preds: dict[int, np.ndarray] = {}
    for i in range(0, len(day_indices), batch_size):
        b_days = day_indices[i : i + batch_size]
        x_b, _, _, _, _, v_b, counts = panel.get_batch(b_days, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            p1, p5, p10 = net(x_b, v_b)
        p1_np = p1.float().cpu().numpy()
        p5_np = p5.float().cpu().numpy()
        p10_np = p10.float().cpu().numpy()
        for bi, (t_int, cnt) in enumerate(zip(b_days, counts)):
            comp = (
                0.15 * _cs_zscore_1d(p1_np[bi, :cnt])
                + 0.65 * _cs_zscore_1d(p5_np[bi, :cnt])
                + 0.20 * _cs_zscore_1d(p10_np[bi, :cnt])
            )
            preds[int(t_int)] = _cs_zscore_1d(comp)
    return preds


def train_fold_master(
    panel: DailySequencePanel,
    tr_days: np.ndarray,
    va_days: np.ndarray,
    te_days: np.ndarray,
    device: torch.device,
    seeds: tuple[int, ...] = SEEDS,
    epochs: int = 30,
    batch_size: int = 12,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    patience: int = 7,
) -> tuple[dict[int, np.ndarray], float]:
    use_bf16 = device.type == "cuda"
    seed_te_preds: list[dict[int, np.ndarray]] = []
    seed_val_ics: list[float] = []

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        net = MasterICNet(
            d_feat=panel.n_feat,
            d_mkt=panel.d_mkt,
            d_model=64,
            nhead=4,
            num_cross_layers=2,
            dropout=0.25,
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

        best_val_ic = -1e9
        best_state: dict[str, torch.Tensor] | None = None
        no_improve = 0
        min_epochs = min(5, epochs)

        for ep in range(epochs):
            net.train()
            perm = np.random.permutation(tr_days)
            steps_taken = 0
            for i in range(0, len(perm), batch_size):
                b_days = perm[i : i + batch_size]
                x_b, m_b, _, y5_b, _, v_b, _ = panel.get_batch(b_days, device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    sc = net(x_b, m_b, v_b)
                loss = composite_ic_rank_loss(sc.float(), y5_b, v_b)
                if torch.isfinite(loss) and loss.requires_grad:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    steps_taken += 1
            assert steps_taken > 0, "MasterICNet: zero finite optimizer steps in epoch!"
            sched.step()

            val_preds = _predict_master(net, panel, va_days, device, batch_size=max(16, batch_size), use_bf16=use_bf16)
            val_ic = _eval_rank_ic_from_preds(val_preds, panel)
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
        te_preds = _predict_master(net, panel, te_days, device, batch_size=max(16, batch_size), use_bf16=use_bf16)
        seed_te_preds.append(te_preds)

    # Average z-scored predictions across seeds, then re-zscore per date
    avg_te: dict[int, np.ndarray] = {}
    for t_int in te_days:
        t_key = int(t_int)
        stacked = np.stack([sp[t_key] for sp in seed_te_preds], axis=0)
        avg_te[t_key] = _cs_zscore_1d(stacked.mean(axis=0))
    return avg_te, float(np.mean(seed_val_ics))


def train_fold_gru_mh(
    panel: DailySequencePanel,
    tr_days: np.ndarray,
    va_days: np.ndarray,
    te_days: np.ndarray,
    device: torch.device,
    seeds: tuple[int, ...] = SEEDS,
    epochs: int = 30,
    batch_size: int = 12,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    patience: int = 7,
) -> tuple[dict[int, np.ndarray], float]:
    use_bf16 = device.type == "cuda"
    seed_te_preds: list[dict[int, np.ndarray]] = []
    seed_val_ics: list[float] = []

    for seed in seeds:
        torch.manual_seed(seed + 1000)
        np.random.seed(seed + 1000)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed + 1000)

        net = GRURankMultiHorizonNet(
            d_feat=panel.n_feat,
            d_hidden=96,
            dropout=0.25,
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

        best_val_ic = -1e9
        best_state: dict[str, torch.Tensor] | None = None
        no_improve = 0
        min_epochs = min(5, epochs)

        for ep in range(epochs):
            net.train()
            perm = np.random.permutation(tr_days)
            steps_taken = 0
            for i in range(0, len(perm), batch_size):
                b_days = perm[i : i + batch_size]
                x_b, _, y1_b, y5_b, y10_b, v_b, _ = panel.get_batch(b_days, device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    p1, p5, p10 = net(x_b, v_b)
                l5 = composite_ic_rank_loss(p5.float(), y5_b, v_b)
                l1 = composite_ic_rank_loss(p1.float(), y1_b, v_b)
                l10 = composite_ic_rank_loss(p10.float(), y10_b, v_b)
                loss = 0.60 * l5 + 0.20 * l1 + 0.20 * l10
                if torch.isfinite(loss) and loss.requires_grad:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    steps_taken += 1
            assert steps_taken > 0, "GRURankMultiHorizonNet: zero finite optimizer steps in epoch!"
            sched.step()

            val_preds = _predict_gru_mh(net, panel, va_days, device, batch_size=max(16, batch_size), use_bf16=use_bf16)
            val_ic = _eval_rank_ic_from_preds(val_preds, panel)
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
        te_preds = _predict_gru_mh(net, panel, te_days, device, batch_size=max(16, batch_size), use_bf16=use_bf16)
        seed_te_preds.append(te_preds)

    avg_te: dict[int, np.ndarray] = {}
    for t_int in te_days:
        t_key = int(t_int)
        stacked = np.stack([sp[t_key] for sp in seed_te_preds], axis=0)
        avg_te[t_key] = _cs_zscore_1d(stacked.mean(axis=0))
    return avg_te, float(np.mean(seed_val_ics))


# ---------------------------------------------------------------------------
# Metrics Evaluation
# ---------------------------------------------------------------------------

def compute_slice_metrics(
    sub_df: pd.DataFrame,
    pred_col: str,
    target_col: str,
) -> dict[str, Any]:
    """Compute daily cross-sectional Rank IC, ICIR, Pearson IC, Top20/Top50 spread."""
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
        return {"n_days": 0, "rank_ic_mean": None, "rank_icir": None}

    ric_arr = np.asarray(rank_ics, dtype=np.float64)
    pic_arr = np.asarray(pear_ics, dtype=np.float64)
    ric_mean = float(ric_arr.mean())
    ric_std = float(ric_arr.std(ddof=1)) if len(ric_arr) > 1 else 0.0
    ric_ir = float(ric_mean / ric_std * math.sqrt(252.0)) if ric_std > 1e-9 else 0.0
    ric_ir_daily = float(ric_mean / ric_std) if ric_std > 1e-9 else 0.0

    return {
        "n_days": int(len(rank_ics)),
        "rank_ic_mean": round(ric_mean, 5),
        "rank_ic_std": round(ric_std, 5),
        "rank_icir_daily": round(ric_ir_daily, 4),
        "rank_icir_ann": round(ric_ir, 4),
        "rank_ic_pos_rate": round(float((ric_arr > 0).mean()), 4),
        "pearson_ic_mean": round(float(pic_arr.mean()), 5) if len(pic_arr) else None,
        "top20_excess_mean": round(float(np.mean(top20_ex)), 6),
        "top50_excess_mean": round(float(np.mean(top50_ex)), 6),
    }


def compute_model_correlation(pred_df: pd.DataFrame) -> float:
    corrs: list[float] = []
    for _, g in pred_df.groupby("datetime", sort=False):
        a = g["master_ic"].to_numpy(dtype=np.float64)
        b = g["gru_rank_mh"].to_numpy(dtype=np.float64)
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() >= 20 and np.std(a[m]) > 1e-8 and np.std(b[m]) > 1e-8:
            r = spearmanr(a[m], b[m]).statistic
            if np.isfinite(r):
                corrs.append(float(r))
    return round(float(np.mean(corrs)), 4) if corrs else 0.0


# ---------------------------------------------------------------------------
# Main 14-Fold Pipeline
# ---------------------------------------------------------------------------

def run_training_pipeline(
    df: pd.DataFrame,
    bm: pd.DataFrame,
    feature_cols: list[str],
    mkt_cols: list[str],
    out_dir: Path,
    device: torch.device,
    seeds: tuple[int, ...] = SEEDS,
    epochs: int = 30,
    batch_size: int = 12,
    lr: float = 1.5e-3,
    patience: int = 7,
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

    print(
        f"[CSI300-V2 Deep] device={device}, T={T_total} days ({cal[0].date()}..{cal[-1].date()}), "
        f"S={S_total} stocks, F={len(feature_cols)}, D_mkt={len(mkt_cols)}, folds={len(folds)}, seeds={list(seeds)}"
    )

    # Pre-index rows
    row_t = df["datetime"].map(cal_map).to_numpy(dtype=np.int32)
    row_s = df["instrument"].map(stk_map).to_numpy(dtype=np.int32)
    row_dates = df["datetime"].to_numpy()

    x_raw_all = df[feature_cols].to_numpy(dtype=np.float32)

    # Labels (fallback gracefully if optional auxiliary labels missing)
    y5_col = "y_5d_neut" if "y_5d_neut" in df.columns else "y_5d"
    y1_col = "y_1d_neut" if "y_1d_neut" in df.columns else ("y_1d" if "y_1d" in df.columns else y5_col)
    y10_col = "y_10d" if "y_10d" in df.columns else y5_col

    y1_grid = np.full((T_total, S_total), np.nan, dtype=np.float32)
    y5_grid = np.full((T_total, S_total), np.nan, dtype=np.float32)
    y10_grid = np.full((T_total, S_total), np.nan, dtype=np.float32)
    y1_grid[row_t, row_s] = df[y1_col].to_numpy(dtype=np.float32)
    y5_grid[row_t, row_s] = df[y5_col].to_numpy(dtype=np.float32)
    y10_grid[row_t, row_s] = df[y10_col].to_numpy(dtype=np.float32)

    # Align benchmark_regime onto trading calendar `cal` (strictly forward-fill past only, no bfill!)
    bm_aligned = bm.set_index("datetime").reindex(cal).ffill()
    mkt_raw_all = bm_aligned[mkt_cols].to_numpy(dtype=np.float32)

    # Precompute active stock indices and row indices per day
    active_stocks_per_day: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in range(T_total)]
    row_indices_per_day: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(T_total)]
    # df is sorted by [datetime, instrument]
    uniq_t, starts, counts = np.unique(row_t, return_index=True, return_counts=True)
    for t_val, st, cnt in zip(uniq_t, starts, counts):
        active_stocks_per_day[int(t_val)] = row_s[st : st + cnt]
        row_indices_per_day[int(t_val)] = np.arange(st, st + cnt, dtype=np.int64)

    oof_chunks: list[pd.DataFrame] = []
    fold_records: list[dict[str, Any]] = []

    for f in folds:
        f_t0 = time.time()
        ckpt_parquet = checkpoint_dir / f"fold_{f.name}.parquet" if checkpoint_dir else None
        ckpt_meta = checkpoint_dir / f"fold_{f.name}.json" if checkpoint_dir else None

        if ckpt_parquet is not None and ckpt_parquet.exists() and ckpt_meta is not None and ckpt_meta.exists():
            chunk = pd.read_parquet(ckpt_parquet)
            rec = json.loads(ckpt_meta.read_text(encoding="utf-8"))
            oof_chunks.append(chunk)
            fold_records.append(rec)
            print(f"  [Fold {f.fold_id:2d}/{len(folds)} {f.name}] Loaded from checkpoint ({len(chunk)} rows)")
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

        # Strict runtime anti-leakage assertion
        assert va_start_idx - tr_end_idx - 1 >= MIN_PURGE_TRADING_DAYS
        assert te_start_idx - va_end_idx - 1 >= MIN_PURGE_TRADING_DAYS
        assert (va_start_ts - tr_end_ts).days >= MIN_PURGE_CALENDAR_DAYS
        assert (te_start_ts - va_end_ts).days >= MIN_PURGE_CALENDAR_DAYS

        # Slice strictly <= te_end_ts so future dates beyond this fold are not even materialized
        fold_row_mask = row_t <= te_end_idx
        train_row_mask_in_fold = row_t[fold_row_mask] <= tr_end_idx
        x_norm_fold, norm_stats = _fit_transform_fold_features(
            x_raw_all[fold_row_mask],
            train_row_mask_in_fold,
        )

        # Market features standardized strictly on <= tr_end_idx
        mkt_norm_fold = _fit_transform_fold_market(
            mkt_raw_all[: te_end_idx + 1],
            np.arange(te_end_idx + 1) <= tr_end_idx,
        )

        # Populate (te_end_idx + 1, S_total, F_model) dense grid for this fold
        f_model = x_norm_fold.shape[1]
        x_grid = np.zeros((te_end_idx + 1, S_total, f_model), dtype=np.float32)
        x_grid[row_t[fold_row_mask], row_s[fold_row_mask]] = x_norm_fold

        panel = DailySequencePanel(
            x_grid=x_grid,
            mkt_grid=mkt_norm_fold,
            y1_grid=y1_grid[: te_end_idx + 1],
            y5_grid=y5_grid[: te_end_idx + 1],
            y10_grid=y10_grid[: te_end_idx + 1],
            active_stocks_per_day=active_stocks_per_day[: te_end_idx + 1],
            device=device,
            step_len=step_len,
        )

        # Skip initial step_len - 1 days in training so every training window is full-length
        tr_start_train_idx = min(step_len - 1, max(0, tr_end_idx - 30))
        tr_days = np.arange(tr_start_train_idx, tr_end_idx + 1, dtype=np.int32)
        va_days = np.arange(va_start_idx, va_end_idx + 1, dtype=np.int32)
        te_days = np.arange(te_start_idx, te_end_idx + 1, dtype=np.int32)

        # Model 1: MASTER-lite
        master_te, master_val_ic = train_fold_master(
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

        # Model 2: Multi-Horizon Cross-Sectional GRU
        gru_te, gru_val_ic = train_fold_gru_mh(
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

        # Assemble fold OOS DataFrame aligned exactly to df's test rows
        te_row_list: list[np.ndarray] = []
        m_pred_list: list[np.ndarray] = []
        g_pred_list: list[np.ndarray] = []
        b_pred_list: list[np.ndarray] = []

        for t_int in te_days:
            t_key = int(t_int)
            r_idx = row_indices_per_day[t_key]
            if len(r_idx) == 0:
                continue
            pm = master_te[t_key]
            pg = gru_te[t_key]
            pb = _cs_zscore_1d(0.5 * pm + 0.5 * pg)
            assert len(pm) == len(r_idx) and len(pg) == len(r_idx)
            te_row_list.append(r_idx)
            m_pred_list.append(pm)
            g_pred_list.append(pg)
            b_pred_list.append(pb)

        all_te_rows = np.concatenate(te_row_list)
        chunk = pd.DataFrame(
            {
                "datetime": df["datetime"].iloc[all_te_rows].to_numpy(),
                "instrument": df["instrument"].iloc[all_te_rows].to_numpy(),
                "master_ic": np.concatenate(m_pred_list).astype(np.float32),
                "gru_rank_mh": np.concatenate(g_pred_list).astype(np.float32),
                "deep_blend": np.concatenate(b_pred_list).astype(np.float32),
                "fold": f.name,
            }
        )

        # Evaluate fold test Rank IC on y_5d_neut
        eval_chunk = chunk.copy()
        eval_chunk["y_eval"] = df[y5_col].iloc[all_te_rows].to_numpy(dtype=np.float32)
        m_te_ic = compute_slice_metrics(eval_chunk, "master_ic", "y_eval")["rank_ic_mean"]
        g_te_ic = compute_slice_metrics(eval_chunk, "gru_rank_mh", "y_eval")["rank_ic_mean"]
        b_te_ic = compute_slice_metrics(eval_chunk, "deep_blend", "y_eval")["rank_ic_mean"]

        rec = asdict(f)
        rec.update(
            {
                "norm_stats": norm_stats,
                "master_ic_val_rank_ic": round(master_val_ic, 5),
                "gru_rank_mh_val_rank_ic": round(gru_val_ic, 5),
                "master_ic_test_rank_ic": m_te_ic,
                "gru_rank_mh_test_rank_ic": g_te_ic,
                "deep_blend_test_rank_ic": b_te_ic,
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
            f"  [Fold {f.fold_id:2d}/{len(folds)} {f.name}] "
            f"gap=({f.train_to_valid_strict_td_gap}td/{f.valid_to_test_strict_td_gap}td) "
            f"val_IC=(M:{master_val_ic:+.4f}, G:{gru_val_ic:+.4f}) "
            f"test_IC=(M:{m_te_ic or 0:+.4f}, G:{g_te_ic or 0:+.4f}, Blend:{b_te_ic or 0:+.4f}) "
            f"t={rec['elapsed_sec']}s",
            flush=True,
        )

        # Free fold dense grid promptly
        del x_grid, x_norm_fold, panel
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()

    pred_df = pd.concat(oof_chunks, ignore_index=True)
    pred_df = pred_df.sort_values(["datetime", "instrument"]).reset_index(drop=True)

    # Verify zero duplicate (datetime, instrument) and zero NaNs in predictions
    assert not pred_df.duplicated(subset=["datetime", "instrument"]).any(), "Duplicate (datetime, instrument) in OOS predictions!"
    for col in ("master_ic", "gru_rank_mh", "deep_blend"):
        assert np.isfinite(pred_df[col].to_numpy()).all(), f"Non-finite values in {col}!"

    # Save parquet indexed by (datetime, instrument)
    pred_indexed = pred_df.set_index(["datetime", "instrument"])
    pred_path = out_dir / "pred_deep_oof.parquet"
    pred_indexed.to_parquet(pred_path)

    # Compute comprehensive OOS metrics against both y_5d_neut and y_5d (if present)
    label_cols = [c for c in ("y_5d_neut", "y_5d", "y_1d_neut", "y_10d") if c in df.columns]
    eval_df = pred_df.merge(
        df[["datetime", "instrument"] + label_cols],
        on=["datetime", "instrument"],
        how="left",
    )
    eval_df["year"] = eval_df["datetime"].dt.year

    primary_target = "y_5d_neut" if "y_5d_neut" in eval_df.columns else label_cols[0]
    raw_target = "y_5d" if "y_5d" in eval_df.columns else primary_target

    summary: dict[str, Any] = {}
    windows = {
        "full_2020_2026": eval_df,
        "is_2020_2022": eval_df[eval_df["year"] <= 2022],
        "oos_2023_2026": eval_df[eval_df["year"] >= 2023],
    }
    for w_name, w_df in windows.items():
        summary[w_name] = {
            m_col: {
                primary_target: compute_slice_metrics(w_df, m_col, primary_target),
                raw_target: compute_slice_metrics(w_df, m_col, raw_target),
            }
            for m_col in ("master_ic", "gru_rank_mh", "deep_blend")
        }

    yearly: dict[str, Any] = {}
    for yr, y_df in eval_df.groupby("year", sort=True):
        yearly[str(int(yr))] = {
            m_col: {
                primary_target: compute_slice_metrics(y_df, m_col, primary_target),
                raw_target: compute_slice_metrics(y_df, m_col, raw_target),
            }
            for m_col in ("master_ic", "gru_rank_mh", "deep_blend")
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
            "n_raw_features": len(feature_cols),
            "n_market_features": len(mkt_cols),
            "feature_cols": feature_cols,
            "market_cols": mkt_cols,
            "primary_target": primary_target,
            "gru_mh_head_weights": {"y_1d_neut": 0.15, "y_5d_neut": 0.65, "y_10d": 0.20},
            "loss_weights": {"pearson_ic": 0.45, "soft_spearman_ic": 0.30, "topk_pairwise": 0.25},
        },
        "models": ["master_ic", "gru_rank_mh", "deep_blend"],
        "n_oos_rows": int(len(pred_df)),
        "n_oos_dates": int(pred_df["datetime"].nunique()),
        "oos_date_range": [str(pred_df["datetime"].min().date()), str(pred_df["datetime"].max().date())],
        "master_vs_gru_daily_rank_corr": compute_model_correlation(pred_df),
        "folds": fold_records,
        "summary": summary,
        "yearly": yearly,
    }

    metrics_path = out_dir / "deep_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[CSI300-V2 Deep] Saved {pred_path} ({pred_indexed.shape}) and {metrics_path} in {metrics['elapsed_sec']}s")
    return pred_indexed, metrics


# ---------------------------------------------------------------------------
# Local Synthetic Dry-Run Self-Test
# ---------------------------------------------------------------------------

def run_synthetic_dry_run(device: torch.device) -> None:
    """Verify forward/backward/loss/purge/anti-leakage/parquet export on synthetic CSI 300 panel."""
    import tempfile

    print(f"[Dry-Run] Generating synthetic 2015–2026 CSI 300 panel on device={device} ...")
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2015-01-05", "2026-11-26")
    # Subsample slightly (~242 trading days/yr) to match A-share calendar density
    keep = rng.random(len(dates)) < (242.0 / 260.0)
    dates = dates[keep]
    n_days = len(dates)
    n_stocks_total = 340
    n_active = 280
    n_feat = 48

    # Build a synthetic signal where latent factor drives y_5d_neut slightly
    rows_dt = []
    rows_inst = []
    x_list = []
    y1_list, y5_list, y10_list = [], [], []
    all_stks = [f"SH{600000 + i:06d}" for i in range(n_stocks_total)]

    w_true = rng.normal(0.0, 0.25, size=(n_feat,)).astype(np.float32)
    for ti, dt in enumerate(dates):
        shift = (ti // 120) % (n_stocks_total - n_active)
        act = all_stks[shift : shift + n_active]
        x = rng.normal(0.0, 1.0, size=(n_active, n_feat)).astype(np.float32)
        # Inject missing PIT fundamentals in 2015–2018 to verify zero-NaN robustness
        if dt.year <= 2018:
            x[:, -10:] = np.nan
        sig = np.nan_to_num(x, nan=0.0) @ w_true
        y5 = 0.015 * sig + rng.normal(0.0, 0.04, size=(n_active,)).astype(np.float32)
        y1 = 0.006 * sig + rng.normal(0.0, 0.02, size=(n_active,)).astype(np.float32)
        y10 = 0.020 * sig + rng.normal(0.0, 0.06, size=(n_active,)).astype(np.float32)
        # Cross-sectionally demean y_5d_neut
        y5_neut = y5 - y5.mean()
        y1_neut = y1 - y1.mean()
        rows_dt.extend([dt] * n_active)
        rows_inst.extend(act)
        x_list.append(x)
        y1_list.append(y1_neut)
        y5_list.append(y5_neut)
        y10_list.append(y10)

    feat_cols = [f"f_{i:02d}" for i in range(n_feat)]
    x_mat = np.vstack(x_list)
    df = pd.DataFrame(x_mat, columns=feat_cols)
    df["datetime"] = rows_dt
    df["instrument"] = rows_inst
    df["y_1d_neut"] = np.concatenate(y1_list)
    df["y_5d_neut"] = np.concatenate(y5_list)
    df["y_5d"] = df["y_5d_neut"]
    df["y_10d"] = np.concatenate(y10_list)

    bm = pd.DataFrame(
        {
            "datetime": dates,
            "close": 3500.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n_days))),
            "ret_1d": rng.normal(0.0, 0.01, size=n_days).astype(np.float32),
            "vol_20d": rng.uniform(0.10, 0.30, size=n_days).astype(np.float32),
            "breadth_ma60": rng.uniform(0.1, 0.9, size=n_days).astype(np.float32),
            "cs_std_5d": rng.uniform(0.02, 0.08, size=n_days).astype(np.float32),
        }
    )
    bm["ma60"] = bm["close"].rolling(60, min_periods=1).mean()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        df.set_index(["datetime", "instrument"]).to_parquet(tmp_dir / "csi300_v2_dataset.parquet")
        bm.to_parquet(tmp_dir / "benchmark_regime.parquet", index=False)

        df_l, bm_l, f_cols, m_cols, _ = load_dataset_and_regime(tmp_dir)
        all_folds = build_purged_folds(pd.DatetimeIndex(df_l["datetime"].unique()))
        assert len(all_folds) == 14, f"Expected 14 folds, got {len(all_folds)}"
        for ff in all_folds:
            assert ff.train_to_valid_strict_td_gap >= 15
            assert ff.valid_to_test_strict_td_gap >= 15
            assert ff.train_to_valid_cal_days >= 22
            assert ff.valid_to_test_cal_days >= 22

        pred_df, metrics = run_training_pipeline(
            df_l,
            bm_l,
            f_cols,
            m_cols,
            out_dir=tmp_dir / "out",
            device=device,
            seeds=(42, 102),
            epochs=3,
            batch_size=12,
            patience=3,
            max_folds=2,
        )
        assert list(pred_df.columns) == ["master_ic", "gru_rank_mh", "deep_blend", "fold"]
        assert pred_df.index.names == ["datetime", "instrument"]
        assert np.isfinite(pred_df[["master_ic", "gru_rank_mh", "deep_blend"]].to_numpy()).all()
        assert len(metrics["folds"]) == 2
        print(
            "[Dry-Run PASSED] 14-fold purge audit OK; 2-fold synthetic train/eval OK; "
            f"blend_IC={metrics['summary']['full_2020_2026']['deep_blend']['y_5d_neut']['rank_ic_mean']}, "
            f"model_corr={metrics['master_vs_gru_daily_rank_corr']}"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CSI 300 V2 Deep Cross-Sectional Sequence Trainer")
    p.add_argument("--data-dir", default="~/.qlib/csi300_v2_cache")
    p.add_argument("--out-dir", default="~/.qlib/csi300_v2_cache")
    p.add_argument("--checkpoint-dir", default="")
    p.add_argument("--device", default="", help="Force device: cuda, mps, or cpu")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--seeds", default="42,102,202")
    p.add_argument("--max-folds", type=int, default=0, help="Limit folds for debugging (0 = all 14)")
    p.add_argument("--dry-run", action="store_true", help="Run synthetic dry-run locally")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = pick_device(args.device or None)
    if args.dry_run:
        run_synthetic_dry_run(device)
        return

    data_dir = Path(args.data_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    ckpt_dir = Path(args.checkpoint_dir).expanduser() if args.checkpoint_dir else (out_dir / "deep_checkpoints")
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())

    df, bm, feature_cols, mkt_cols, _ = load_dataset_and_regime(data_dir)
    run_training_pipeline(
        df=df,
        bm=bm,
        feature_cols=feature_cols,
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
