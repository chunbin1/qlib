"""CSI 300 V3+V1 Open50/50 Live-Fold Trainer & Daily Signal Refresh Contract.

Produces atomic, strictly-causal daily signals for the audited **进攻稳健主力** champion:
  `v3_v1_open_50_50 = 0.5 * cs_zscore(v1_zscore70) + 0.5 * cs_zscore(v3_zscore_open)`
where:
  - `v3_zscore_open = 0.5 * cs_zscore(lgb_open_1d) + 0.5 * cs_zscore(0.5 * cs_zscore(master_v3_open) + 0.5 * cs_zscore(gru_v3_open))`
  - `v1_zscore70 = 0.7 * cs_zscore(v1_transformer) + 0.3 * cs_zscore(v1_lightgbm)`

Contracts written atomically (tmp + os.replace):
  1. `~/.qlib/csi300_v2_cache/v3_live_signals.parquet`:
     MultiIndex `(datetime, instrument)`, columns:
     `lgb_open_1d`, `master_v3_open`, `gru_v3_open`, `v3_zscore_open`,
     `v1_zscore70`, `v3_v1_open_50_50`, `v1_available`, `source` (`oof_14fold` | `live_fold`).
     Seamlessly concatenates audited 14-fold OOS history (`2020-01-02..2026-11-26`) with
     strictly purged live-fold inference (`2026-11-27..latest_trading_date`).
  2. `~/.qlib/csi300_v2_cache/v3_live_signals_meta.json`:
     Audit metadata (date range, row counts, latest top20 codes, model version).
  3. Optional `--enrich-picks` (enabled by default in `--infer` mode):
     Atomically adds `v3_zscore_open_score`, `v3_v1_open50_score`, `v3_v1_open50_rank`
     into `outputs/daily_picks/picks_YYYY-MM-DD.csv` for all live dates present, without
     altering any existing V1 column.

Usage:
    # Daily live inference & atomic contract refresh (~5-10s on CPU)
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 python csi300_v2/export_v3_live.py --infer

    # Single live-fold training (run on Colab GPU / remote GPU, NOT local Mac!)
    python csi300_v2/export_v3_live.py --train-live-fold --data-dir /content/data --models-dir /content/out
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

import build_dataset as bd  # noqa: E402
from cn_data_hub import io as hub_io  # noqa: E402
import train_deep_v3_colab as tdv3  # noqa: E402

DEFAULT_QLIB_DATA_DIR = Path.home() / ".qlib" / "qlib_data" / "cn_data_csi300"
DEFAULT_CACHE_DIR = Path.home() / ".qlib" / "csi300_v2_cache"
DEFAULT_MODELS_DIR = Path.home() / ".qlib" / "csi300_v2_models"
DEFAULT_ROLLING_DIR = Path.home() / ".qlib" / "models" / "rolling_2020_2026"
DEFAULT_SMALL_CAP_PANELS_DIR = Path.home() / ".qlib" / "qlib_data" / "cn_data_full" / "small_cap_cache" / "panels"
DEFAULT_PICKS_DIR = _SCRIPT_DIR.parent / "outputs" / "daily_picks"

OOS_END_DATE = "2026-11-26"
LIVE_START_DATE = "2026-11-27"
LOOKBACK_TRADING_DAYS = 320  # > 252 trading days so ma200, dd_252d, roc_120, step_len=20 are exact

TARGET_STRICT_TD_BETWEEN = 16
MIN_PURGE_CAL_DAYS = 22
LGB_SEEDS: tuple[int, ...] = (42, 2024)
DEEP_SEEDS: tuple[int, ...] = (42, 102, 202)


def cs_zscore(s: pd.Series, clip: float = 3.0) -> pd.Series:
    """Per-date cross-sectional z-score clipped to [-clip, clip]; zero-std -> 0.0."""
    grp = s.groupby(level=0)
    mu = grp.transform("mean")
    sd = grp.transform("std")
    z = (s - mu) / sd.replace(0.0, np.nan)
    return z.clip(-clip, clip).fillna(0.0)


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    df.to_parquet(tmp)
    os.replace(tmp, path)


def _atomic_write_text(text: str, path: Path, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding=encoding)
    os.replace(tmp, path)


def _norm_multiindex(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if not isinstance(out.index, pd.MultiIndex):
        if "datetime" in out.columns and "instrument" in out.columns:
            out = out.set_index(["datetime", "instrument"])
        else:
            raise ValueError("DataFrame missing (datetime, instrument) MultiIndex")
    dt_idx = pd.to_datetime(out.index.get_level_values(0))
    inst_idx = out.index.get_level_values(1).astype(str).str.strip().str.upper()
    out.index = pd.MultiIndex.from_arrays([dt_idx, inst_idx], names=["datetime", "instrument"])
    return out.sort_index()


def compute_live_fold_splits(cal: pd.DatetimeIndex, live_start_str: str = LIVE_START_DATE) -> dict[str, Any]:
    """Compute strictly purged train/valid splits prior to `live_start_str` (>= 16 td & >= 22 cal days)."""
    cal = pd.DatetimeIndex(sorted(cal.unique()))
    live_start_ts = pd.Timestamp(live_start_str)
    pre_cal = cal[cal < live_start_ts]
    if len(pre_cal) < 400:
        raise ValueError(f"Insufficient calendar history before {live_start_str}: {len(pre_cal)}")

    va_last_idx = len(pre_cal) - 1 - TARGET_STRICT_TD_BETWEEN
    while va_last_idx > 0 and (live_start_ts - pre_cal[va_last_idx]).days < MIN_PURGE_CAL_DAYS:
        va_last_idx -= 1
    va_last_ts = pre_cal[va_last_idx]

    nom_va_start = va_last_ts - pd.DateOffset(years=1)
    va_cands = pre_cal[(pre_cal >= nom_va_start) & (pre_cal <= va_last_ts)]
    va_first_ts = va_cands[0]
    va_first_idx = int(pre_cal.get_loc(va_first_ts))

    tr_last_idx = va_first_idx - (TARGET_STRICT_TD_BETWEEN + 1)
    while tr_last_idx > 0 and (va_first_ts - pre_cal[tr_last_idx]).days < MIN_PURGE_CAL_DAYS:
        tr_last_idx -= 1
    tr_last_ts = pre_cal[tr_last_idx]
    tr_first_ts = pre_cal[0]

    tv_td_gap = va_first_idx - tr_last_idx - 1
    vl_td_gap = len(pre_cal) - 1 - va_last_idx
    tv_cal_gap = int((va_first_ts - tr_last_ts).days)
    vl_cal_gap = int((live_start_ts - va_last_ts).days)

    assert tv_td_gap >= 15 and tv_cal_gap >= MIN_PURGE_CAL_DAYS
    assert vl_td_gap >= 15 and vl_cal_gap >= MIN_PURGE_CAL_DAYS

    return {
        "train_start": str(tr_first_ts.date()),
        "train_end": str(tr_last_ts.date()),
        "valid_start": str(va_first_ts.date()),
        "valid_end": str(va_last_ts.date()),
        "live_start": str(live_start_ts.date()),
        "train_valid_strict_td_gap": int(tv_td_gap),
        "valid_live_strict_td_gap": int(vl_td_gap),
        "train_valid_cal_gap": int(tv_cal_gap),
        "valid_live_cal_gap": int(vl_cal_gap),
        "train_days": int((pre_cal <= tr_last_ts).sum()),
        "valid_days": int(((pre_cal >= va_first_ts) & (pre_cal <= va_last_ts)).sum()),
    }


def fit_and_save_fold_scalers(
    x_raw: np.ndarray,
    train_row_mask: np.ndarray,
    n_v2_feats: int,
    mkt_raw: np.ndarray,
    train_day_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Strict train-only winsorize/standardize scalers matching train_deep_v3_colab bit-for-bit."""
    n_rows, n_feat = x_raw.shape
    n_v2 = min(n_v2_feats, n_feat)
    v2_frac = np.isfinite(x_raw[:, :n_v2]).mean(axis=1).astype(np.float32) if n_v2 > 0 else np.ones(n_rows, dtype=np.float32)
    v3_frac = np.isfinite(x_raw[:, n_v2:]).mean(axis=1).astype(np.float32) if n_feat > n_v2 else np.ones(n_rows, dtype=np.float32)

    x_tr = x_raw[train_row_mask]
    q_low = np.zeros(n_feat, dtype=np.float32)
    q_high = np.zeros(n_feat, dtype=np.float32)
    means = np.zeros(n_feat, dtype=np.float32)
    stds = np.ones(n_feat, dtype=np.float32)

    for j in range(n_feat):
        fin = x_tr[:, j]
        fin = fin[np.isfinite(fin)]
        if fin.size < 20:
            q_low[j], q_high[j], means[j], stds[j] = -1e6, 1e6, 0.0, 1.0
            continue
        ql, qh = np.quantile(fin, [0.005, 0.995])
        if qh <= ql:
            ql, qh = float(fin.min()), float(fin.max())
        clipped = np.clip(fin, ql, qh)
        q_low[j] = float(ql)
        q_high[j] = float(qh)
        means[j] = float(clipped.mean())
        sd = float(clipped.std())
        stds[j] = sd if sd > 1e-7 else 1.0

    frac_means = np.zeros(2, dtype=np.float32)
    frac_stds = np.ones(2, dtype=np.float32)
    for k, frac_arr in enumerate((v2_frac, v3_frac)):
        f_tr = frac_arr[train_row_mask]
        f_mu = float(f_tr.mean())
        f_sd = float(f_tr.std())
        frac_means[k] = f_mu
        frac_stds[k] = f_sd if f_sd > 1e-6 else 1.0

    n_days, d_mkt = mkt_raw.shape
    m_tr = mkt_raw[train_day_mask]
    m_q_low = np.full(d_mkt, -1e6, dtype=np.float32)
    m_q_high = np.full(d_mkt, 1e6, dtype=np.float32)
    m_means = np.zeros(d_mkt, dtype=np.float32)
    m_stds = np.ones(d_mkt, dtype=np.float32)
    m_active = np.zeros(d_mkt, dtype=np.bool_)
    for j in range(d_mkt):
        fin = m_tr[:, j]
        fin = fin[np.isfinite(fin)]
        if fin.size < 10:
            continue
        ql, qh = np.quantile(fin, [0.005, 0.995])
        clipped = np.clip(fin, ql, qh)
        mu = float(clipped.mean())
        sd = float(clipped.std())
        m_q_low[j] = float(ql)
        m_q_high[j] = float(qh)
        m_means[j] = mu
        m_stds[j] = sd if sd > 1e-7 else 1.0
        m_active[j] = True

    scalers = {
        "q_low": q_low,
        "q_high": q_high,
        "means": means,
        "stds": stds,
        "frac_means": frac_means,
        "frac_stds": frac_stds,
        "m_q_low": m_q_low,
        "m_q_high": m_q_high,
        "m_means": m_means,
        "m_stds": m_stds,
        "m_active": m_active,
    }
    x_out, m_out = _apply_saved_scalers(x_raw, n_v2_feats, mkt_raw, scalers)
    return x_out, m_out, scalers


def _apply_saved_scalers(
    x_raw: np.ndarray,
    n_v2_feats: int,
    mkt_raw: np.ndarray,
    scalers: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply train-only saved fold scalers strictly causally (zero test-set statistics)."""
    n_rows, n_feat = x_raw.shape
    n_v2 = min(n_v2_feats, n_feat)
    v2_frac = np.isfinite(x_raw[:, :n_v2]).mean(axis=1).astype(np.float32) if n_v2 > 0 else np.ones(n_rows, dtype=np.float32)
    v3_frac = np.isfinite(x_raw[:, n_v2:]).mean(axis=1).astype(np.float32) if n_feat > n_v2 else np.ones(n_rows, dtype=np.float32)

    q_low = scalers["q_low"]
    q_high = scalers["q_high"]
    means = scalers["means"]
    stds = scalers["stds"]
    frac_means = scalers["frac_means"]
    frac_stds = scalers["frac_stds"]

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
        x_out[:, n_feat + k] = np.clip((frac_arr - frac_means[k]) / frac_stds[k], -5.0, 5.0)

    n_days, d_mkt = mkt_raw.shape
    m_q_low = scalers["m_q_low"]
    m_q_high = scalers["m_q_high"]
    m_means = scalers["m_means"]
    m_stds = scalers["m_stds"]
    m_active = scalers["m_active"]
    m_out = np.zeros((n_days, d_mkt), dtype=np.float32)
    for j in range(d_mkt):
        if not bool(m_active[j]):
            continue
        col = mkt_raw[:, j]
        fin_mask = np.isfinite(col)
        if fin_mask.any():
            vals = np.clip(col[fin_mask], m_q_low[j], m_q_high[j])
            m_out[fin_mask, j] = np.clip((vals - m_means[j]) / (m_stds[j] + 1e-6), -5.0, 5.0)

    return x_out, m_out


def build_oof_v3_v1_open50(
    cache_dir: Path,
    rolling_dir: Path,
    oos_end_date: str = OOS_END_DATE,
) -> pd.DataFrame:
    """Reproduce exact audited 14-fold OOS v3_v1_open_50_50 signals (2020-01-02..2026-11-26)."""
    g_pq = cache_dir / "pred_gbdt_v3_oof.parquet"
    d_pq = cache_dir / "pred_deep_v3_oof.parquet"
    tr_pkl = rolling_dir / "pred_transformer.pkl"
    lgb_pkl = rolling_dir / "pred_lightgbm.pkl"
    for p in (g_pq, d_pq, tr_pkl, lgb_pkl):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required OOS file: {p}")

    g_df = _norm_multiindex(pd.read_parquet(g_pq))
    d_df = _norm_multiindex(pd.read_parquet(d_pq))
    tr = hub_io.read_pickle_compat(tr_pkl).squeeze().dropna().sort_index()
    lgb_s = hub_io.read_pickle_compat(lgb_pkl).squeeze().dropna().sort_index()
    tr.index = pd.MultiIndex.from_arrays(
        [pd.to_datetime(tr.index.get_level_values(0)), tr.index.get_level_values(1).astype(str).str.strip().str.upper()],
        names=["datetime", "instrument"],
    )
    lgb_s.index = pd.MultiIndex.from_arrays(
        [pd.to_datetime(lgb_s.index.get_level_values(0)), lgb_s.index.get_level_values(1).astype(str).str.strip().str.upper()],
        names=["datetime", "instrument"],
    )

    common = g_df.index.intersection(d_df.index).intersection(tr.index).intersection(lgb_s.index)
    common = common[common.get_level_values(0) <= pd.Timestamp(oos_end_date)]

    lgb_open = g_df.loc[common, "lgb_open_1d"].astype(np.float64)
    master_open = d_df.loc[common, "master_v3_open"].astype(np.float64)
    gru_open = d_df.loc[common, "gru_v3_open"].astype(np.float64)

    g_open_z = cs_zscore(lgb_open)
    d_open_z = 0.5 * (cs_zscore(master_open) + cs_zscore(gru_open))
    v3_zscore_open = 0.5 * cs_zscore(g_open_z) + 0.5 * cs_zscore(d_open_z)

    v1_zscore70 = 0.7 * cs_zscore(tr.loc[common].astype(np.float64)) + 0.3 * cs_zscore(lgb_s.loc[common].astype(np.float64))
    v3_v1_open = 0.5 * cs_zscore(v1_zscore70) + 0.5 * cs_zscore(v3_zscore_open)

    return pd.DataFrame(
        {
            "lgb_open_1d": lgb_open.astype(np.float32),
            "master_v3_open": master_open.astype(np.float32),
            "gru_v3_open": gru_open.astype(np.float32),
            "v3_zscore_open": v3_zscore_open.astype(np.float32),
            "v1_zscore70": v1_zscore70.astype(np.float32),
            "v3_v1_open_50_50": v3_v1_open.astype(np.float32),
            "v1_available": True,
            "source": "oof_14fold",
        },
        index=common,
    ).sort_index()


def build_live_features_and_regime(
    *,
    qlib_data_dir: Path,
    cache_dir: Path,
    small_cap_panels_dir: Path,
    live_start_date: str,
    end_date: str | None,
    all_feature_cols: list[str],
    mkt_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """Build strictly causal V2 (82) + V3 (29) features & 22 benchmark regime features for live dates.

    Uses `build_dataset.align_vwap_to_adj_ohlc` so the 5 VWAP-ratio features are scale-invariant
    across historical unadjusted `$vwap` and post-2026-12-08/14 adjusted `$vwap`.
    """
    import qlib
    from qlib.constant import REG_CN
    from qlib.contrib.data.loader import Alpha158DL
    from qlib.data import D

    qlib.init(provider_uri=str(qlib_data_dir), region=REG_CN, kernels=1)
    cal_all = pd.DatetimeIndex(D.calendar(freq="day"))
    if end_date:
        cal_all = cal_all[cal_all <= pd.Timestamp(end_date)]
    live_start_ts = pd.Timestamp(live_start_date)
    live_dates = cal_all[cal_all >= live_start_ts]
    if len(live_dates) == 0:
        return pd.DataFrame(), pd.DataFrame(), pd.DatetimeIndex([])

    first_live_pos = int(cal_all.get_loc(live_dates[0]))
    lb_pos = max(0, first_live_pos - LOOKBACK_TRADING_DAYS)
    cal_win = cal_all[lb_pos:]
    win_start_str = str(cal_win[0].date())
    win_end_str = str(cal_win[-1].date())

    inst_path = qlib_data_dir / "instruments" / "csi300.txt"
    inst_df = pd.read_csv(inst_path, sep="\t", header=None, names=["code", "start", "end"])
    inst_df["code"] = inst_df["code"].astype(str).str.strip().str.upper()
    inst_df["start"] = pd.to_datetime(inst_df["start"])
    inst_df["end"] = pd.to_datetime(inst_df["end"])
    active_inst = inst_df[inst_df["end"] >= cal_win[0]].copy()
    codes = sorted(active_inst["code"].unique().tolist())

    membership = bd.build_membership_mask(active_inst, cal_win, codes)

    a158_fields, a158_names = Alpha158DL.get_feature_config()
    a158_map = dict(zip(a158_names, a158_fields))
    selected_fields = [a158_map[name] for name in bd.CURATED_ALPHA158]
    selected_names = list(bd.CURATED_ALPHA158)

    extra_exprs = [
        ("adj_close", "$close"),
        ("open", "$open"),
        ("high", "$high"),
        ("low", "$low"),
        ("vwap", "$vwap"),
        ("volume", "$volume"),
        ("intraday_range", "($high - $low) / ($close + 1e-12)"),
        ("overnight_gap", "$open / (Ref($close, 1) + 1e-12) - 1"),
        ("mom_60_5", "Ref($close, 5) / (Ref($close, 60) + 1e-12) - 1"),
        ("roc_120", "$close / (Ref($close, 120) + 1e-12) - 1"),
    ]
    all_fields = selected_fields + [e for _, e in extra_exprs]
    all_names = selected_names + [n for n, _ in extra_exprs]

    q_df = D.features(codes, all_fields, start_time=win_start_str, end_time=win_end_str)
    q_df.columns = all_names
    q_df = q_df.swaplevel("instrument", "datetime").sort_index()

    def _qpanel(col: str) -> pd.DataFrame:
        return q_df[col].unstack(level="instrument").reindex(index=cal_win, columns=codes).astype("float32")

    adj_close = _qpanel("adj_close")
    open_p = _qpanel("open")
    high_p = _qpanel("high")
    low_p = _qpanel("low")
    vwap_p = _qpanel("vwap")
    vol_p = _qpanel("volume")

    ret_1d = adj_close.pct_change(1).replace([np.inf, -np.inf], np.nan)
    ret_5d = adj_close.pct_change(5).replace([np.inf, -np.inf], np.nan)
    ret_20d = adj_close.pct_change(20).replace([np.inf, -np.inf], np.nan)
    ret_60d = adj_close.pct_change(60).replace([np.inf, -np.inf], np.nan)

    ret_vol_20 = ret_1d.rolling(20, min_periods=5).std().astype("float32")
    ret_vol_60 = ret_1d.rolling(60, min_periods=15).std().astype("float32")
    ret_skew_20 = ret_1d.rolling(20, min_periods=10).skew().astype("float32")
    ret_skew_60 = ret_1d.rolling(60, min_periods=20).skew().astype("float32")
    downside_vol_20 = np.sqrt((ret_1d.clip(upper=0.0) ** 2).rolling(20, min_periods=5).mean()).astype("float32")

    def _load_sc(name: str) -> pd.DataFrame:
        p = small_cap_panels_dir / f"{name}.parquet"
        if not p.is_file():
            return pd.DataFrame(np.nan, index=cal_win, columns=codes, dtype="float32")
        return pd.read_parquet(p).reindex(index=cal_win, columns=codes).astype("float32")

    raw_close = _load_sc("raw_close")
    vol_shares = _load_sc("vol_shares")
    turn_pct = _load_sc("turn_pct")
    amount_yuan = _load_sc("amount_yuan")

    ratio_rc_adj = (raw_close / adj_close.replace(0.0, np.nan)).ffill()
    fallback_rc = (adj_close * ratio_rc_adj).where(adj_close.notna() & ratio_rc_adj.notna(), vwap_p)
    raw_close = raw_close.combine_first(fallback_rc).astype("float32")

    fallback_amt = (raw_close * vol_p).where((raw_close > 0) & (vol_p > 0))
    amount_yuan = amount_yuan.combine_first(fallback_amt).astype("float32")

    fallback_vol = (amount_yuan / raw_close.replace(0.0, np.nan)).where((amount_yuan > 0) & (raw_close > 0), vol_p)
    vol_shares = vol_shares.combine_first(fallback_vol).astype("float32")
    vol_shares = _self_heal_star_vol_shares(vol_shares, amount_yuan, raw_close, codes)

    valid_turn = (turn_pct >= 0.05) & (vol_shares > 0) & (raw_close > 0)
    float_shares_raw = (vol_shares / (turn_pct / 100.0)).where(valid_turn)
    float_shares_causal = float_shares_raw.rolling(10, min_periods=1).median().ffill().astype("float32")
    fallback_turn = ((vol_shares / float_shares_causal.replace(0.0, np.nan)) * 100.0).clip(0.0, 100.0)
    turn_pct = turn_pct.combine_first(fallback_turn).astype("float32")
    circ_mv = (raw_close * float_shares_causal).astype("float32")

    log_circ_mv = np.log(circ_mv.where(circ_mv > 0)).astype("float32")
    turn_ma5 = turn_pct.rolling(5, min_periods=1).mean()
    turn_ma20 = turn_pct.rolling(20, min_periods=5).mean()
    turn_sd20 = turn_pct.rolling(20, min_periods=5).std()
    log_turn_20 = np.log(turn_ma20.clip(lower=0.0) + 1e-4).astype("float32")
    turn_ratio_5_20 = (turn_ma5 / (turn_ma20 + 1e-4)).astype("float32")
    turn_std_20 = (turn_sd20 / (turn_ma20 + 1e-4)).astype("float32")
    turn_ret_inter_5 = (ret_1d * turn_pct).rolling(5, min_periods=2).mean().astype("float32")
    turn_ret_inter_20 = (ret_1d * turn_pct).rolling(20, min_periods=5).mean().astype("float32")

    amt_ma5 = amount_yuan.rolling(5, min_periods=1).mean()
    amt_ma20 = amount_yuan.rolling(20, min_periods=5).mean()
    log_amount_20 = np.log(amt_ma20.clip(lower=0.0) + 1.0).astype("float32")
    amount_ratio_5_20 = (amt_ma5 / (amt_ma20 + 1.0)).astype("float32")
    amihud_daily = ret_1d.abs() / (amount_yuan / 1e8 + 1e-6)
    amihud_20 = np.log(amihud_daily.rolling(20, min_periods=5).mean().clip(lower=0.0) + 1e-6).astype("float32")

    raw_dir = cache_dir / "raw_sources"
    em_path = raw_dir / "raw_em_pit_financials.parquet"
    ind_path = raw_dir / "raw_baostock_industry.parquet"
    em_df = pd.read_parquet(em_path) if em_path.is_file() else pd.DataFrame(columns=["code", "report_date", "notice_date"])
    bs_ind_map: dict[str, str] = {}
    if ind_path.is_file():
        idf = pd.read_parquet(ind_path)
        bs_ind_map = _normalize_baostock_industry_map(idf, codes=codes)

    pit_panels, ind_panel, _, _, _ = bd.build_strict_pit_fundamental_panels(
        em_df=em_df,
        codes=codes,
        cal_full=cal_win,
        raw_close=raw_close,
        adj_close=adj_close,
        bs_ind_map=bs_ind_map,
    )

    # Scale-aligned adjusted VWAP via audited build_dataset.align_vwap_to_adj_ohlc
    adj_vwap = bd.align_vwap_to_adj_ohlc(vwap_p, open_p, high_p, low_p, adj_close, raw_close=raw_close)
    vwap_close_spread = ((adj_vwap - adj_close) / (adj_close + 1e-12)).replace([np.inf, -np.inf], np.nan).astype("float32")

    prev_close = adj_close.shift(1)
    overnight_1d = (open_p / prev_close - 1.0).replace([np.inf, -np.inf], np.nan)
    intraday_1d = (adj_close / open_p - 1.0).replace([np.inf, -np.inf], np.nan)

    overnight_ret_5d = overnight_1d.rolling(5, min_periods=2).sum()
    overnight_ret_20d = overnight_1d.rolling(20, min_periods=5).sum()
    intraday_ret_5d = intraday_1d.rolling(5, min_periods=2).sum()
    intraday_ret_20d = intraday_1d.rolling(20, min_periods=5).sum()
    overnight_minus_intraday_5d = overnight_ret_5d - intraday_ret_5d
    overnight_minus_intraday_20d = overnight_ret_20d - intraday_ret_20d

    close_vs_vwap_1d = ((adj_close - adj_vwap) / (adj_vwap + 1e-8)).replace([np.inf, -np.inf], np.nan)
    close_vs_vwap_5d = close_vs_vwap_1d.rolling(5, min_periods=2).mean()
    close_vs_vwap_20d = close_vs_vwap_1d.rolling(20, min_periods=5).mean()

    vwap_vs_open_1d = ((adj_vwap - open_p) / (open_p + 1e-8)).replace([np.inf, -np.inf], np.nan)
    vwap_vs_open_5d = vwap_vs_open_1d.rolling(5, min_periods=2).mean()

    hl_range = (high_p - low_p).clip(lower=0.0)
    close_pos_1d = ((adj_close - low_p) / (hl_range + 1e-8)).clip(0.0, 1.0)
    close_pos_in_range_5d = close_pos_1d.rolling(5, min_periods=2).mean()
    close_pos_in_range_20d = close_pos_1d.rolling(20, min_periods=5).mean()

    log_hl = np.log((high_p / low_p.where(low_p > 0)).clip(lower=1.0))
    log_co = np.log((adj_close / open_p.where(open_p > 0)).clip(lower=1e-4))
    parkinson_var = (log_hl ** 2) / (4.0 * np.log(2.0))
    gk_var = (0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)).clip(lower=0.0)
    parkinson_vol_20d = np.sqrt(parkinson_var.rolling(20, min_periods=5).mean())
    garman_klass_vol_20d = np.sqrt(gk_var.rolling(20, min_periods=5).mean())

    up_sq = ret_1d.clip(lower=0.0) ** 2
    dn_sq = ret_1d.clip(upper=0.0) ** 2
    up_down_vol_ratio_20d = np.log(
        (up_sq.rolling(20, min_periods=5).sum() + 1e-8) / (dn_sq.rolling(20, min_periods=5).sum() + 1e-8)
    )

    rel_vol_20 = vol_p / (vol_p.rolling(20, min_periods=5).mean() + 1e-8)
    smart_1d = intraday_1d * rel_vol_20.clip(upper=10.0)
    smart_money_daily_5d = smart_1d.rolling(5, min_periods=2).mean()
    smart_money_daily_20d = smart_1d.rolling(20, min_periods=5).mean()

    hl_pct = hl_range / (adj_close + 1e-8)
    high_low_vol_ratio_5_20 = hl_pct.rolling(5, min_periods=2).mean() / (hl_pct.rolling(20, min_periods=5).mean() + 1e-6)

    bm_start_pos = max(0, lb_pos - 260)
    bm_start_str = str(cal_all[bm_start_pos].date())
    bm_raw = D.features(["SH000300"], ["$open", "$close", "$high", "$low", "$volume"], start_time=bm_start_str, end_time=win_end_str)
    bm = bm_raw.xs("SH000300", level="instrument").sort_index()
    bm.columns = ["open", "close", "high", "low", "volume"]
    bm_close = bm["close"]
    bm_ret_1d = bm_close.pct_change(1)
    bm["ret_1d"] = bm_ret_1d
    bm["ret_5d"] = bm_close.pct_change(5)
    bm["ret_20d"] = bm_close.pct_change(20)
    bm["ret_60d"] = bm_close.pct_change(60)
    for w in (20, 60, 120, 200):
        ma = bm_close.rolling(w, min_periods=max(5, w // 4)).mean()
        bm[f"ma{w}"] = ma
        bm[f"close_vs_ma{w}"] = bm_close / ma - 1.0
        bm[f"above_ma{w}"] = (bm_close > ma).astype("float32")
    bm["vol_20d"] = bm_ret_1d.rolling(20, min_periods=5).std() * np.sqrt(252.0)
    bm["vol_60d"] = bm_ret_1d.rolling(60, min_periods=15).std() * np.sqrt(252.0)
    bm["vol_ratio_20_60"] = bm["vol_20d"] / (bm["vol_60d"] + 1e-6)
    bm["dd_252d"] = bm_close / bm_close.rolling(252, min_periods=1).max() - 1.0

    ma20_s = adj_close.rolling(20, min_periods=5).mean()
    ma60_s = adj_close.rolling(60, min_periods=15).mean()
    above20_s = (adj_close > ma20_s).where(membership & adj_close.notna() & ma20_s.notna())
    above60_s = (adj_close > ma60_s).where(membership & adj_close.notna() & ma60_s.notna())
    bm["breadth_above_ma20"] = above20_s.mean(axis=1).reindex(bm.index).astype("float32")
    bm["breadth_above_ma60"] = above60_s.mean(axis=1).reindex(bm.index).astype("float32")
    bm["cs_std_1d"] = ret_1d.where(membership).std(axis=1).reindex(bm.index).astype("float32")
    bm["cs_std_5d"] = ret_5d.where(membership).std(axis=1).reindex(bm.index).astype("float32")
    bm["cs_turn_mean"] = turn_pct.where(membership).mean(axis=1).reindex(bm.index).astype("float32")
    bm["cs_turn_ratio_5_20"] = turn_ratio_5_20.where(membership).mean(axis=1).reindex(bm.index).astype("float32")
    bm_win = bm.reindex(cal_win)[mkt_cols].astype("float32")

    bm_r1_w = bm_ret_1d.reindex(cal_win)
    bm_r5_w = bm["ret_5d"].reindex(cal_win)
    bm_r20_w = bm["ret_20d"].reindex(cal_win)
    mkt_rel_ret_5d = ret_5d.sub(bm_r5_w, axis=0)
    mkt_rel_ret_20d = ret_20d.sub(bm_r20_w, axis=0)

    m60_mean = bm_r1_w.rolling(60, min_periods=20).mean()
    m60_var = bm_r1_w.rolling(60, min_periods=20).var(ddof=0)
    s60_mean = ret_1d.rolling(60, min_periods=20).mean()
    sm60_mean = ret_1d.mul(bm_r1_w, axis=0).rolling(60, min_periods=20).mean()
    beta_60d = (sm60_mean - s60_mean.mul(m60_mean, axis=0)).div(m60_var.replace(0.0, np.nan), axis=0).clip(-3.0, 5.0)

    m20_mean = bm_r1_w.rolling(20, min_periods=10).mean()
    m20_var = bm_r1_w.rolling(20, min_periods=10).var(ddof=0)
    s20_mean = ret_1d.rolling(20, min_periods=10).mean()
    s20_var = ret_1d.rolling(20, min_periods=10).var(ddof=0)
    sm20_mean = ret_1d.mul(bm_r1_w, axis=0).rolling(20, min_periods=10).mean()
    cov20 = sm20_mean - s20_mean.mul(m20_mean, axis=0)
    idiosync_vol_20d = np.sqrt((s20_var - (cov20 ** 2).div(m20_var.replace(0.0, np.nan), axis=0)).clip(lower=0.0))

    seq_start_idx = max(0, len(cal_win) - len(live_dates) - tdv3.STEP_LEN - 5)
    cal_seq = cal_win[seq_start_idx:]

    mem_seq = membership.loc[cal_seq]
    valid_member = mem_seq & adj_close.loc[cal_seq].notna()
    stacked_mask = valid_member.stack()
    target_idx = stacked_mask[stacked_mask].index
    target_idx.names = ["datetime", "instrument"]

    def _ext(panel: pd.DataFrame) -> pd.Series:
        s = panel.loc[cal_seq].stack(future_stack=True)
        s.index.names = ["datetime", "instrument"]
        return s.reindex(target_idx)

    feat_df = pd.DataFrame(index=target_idx)
    q_sub = q_df.reindex(target_idx)
    for col in bd.CURATED_ALPHA158 + ["intraday_range", "overnight_gap", "mom_60_5", "roc_120"]:
        feat_df[col] = q_sub[col].astype("float32")
    feat_df["vwap_close_spread"] = _ext(vwap_close_spread).astype("float32")

    extra_panels: dict[str, pd.DataFrame] = {
        "ret_vol_20": ret_vol_20,
        "ret_vol_60": ret_vol_60,
        "ret_skew_20": ret_skew_20,
        "ret_skew_60": ret_skew_60,
        "downside_vol_20": downside_vol_20,
        "log_circ_mv": log_circ_mv,
        "turn_pct": turn_pct,
        "log_turn_20": log_turn_20,
        "turn_ratio_5_20": turn_ratio_5_20,
        "turn_std_20": turn_std_20,
        "turn_ret_inter_5": turn_ret_inter_5,
        "turn_ret_inter_20": turn_ret_inter_20,
        "log_amount_20": log_amount_20,
        "amount_ratio_5_20": amount_ratio_5_20,
        "amihud_20": amihud_20,
        **pit_panels,
        "overnight_ret_5d": overnight_ret_5d,
        "overnight_ret_20d": overnight_ret_20d,
        "intraday_ret_1d": intraday_1d,
        "intraday_ret_5d": intraday_ret_5d,
        "intraday_ret_20d": intraday_ret_20d,
        "overnight_minus_intraday_5d": overnight_minus_intraday_5d,
        "overnight_minus_intraday_20d": overnight_minus_intraday_20d,
        "close_vs_vwap_5d": close_vs_vwap_5d,
        "close_vs_vwap_20d": close_vs_vwap_20d,
        "vwap_vs_open_1d": vwap_vs_open_1d,
        "vwap_vs_open_5d": vwap_vs_open_5d,
        "close_pos_in_range_5d": close_pos_in_range_5d,
        "close_pos_in_range_20d": close_pos_in_range_20d,
        "parkinson_vol_20d": parkinson_vol_20d,
        "garman_klass_vol_20d": garman_klass_vol_20d,
        "up_down_vol_ratio_20d": up_down_vol_ratio_20d,
        "smart_money_daily_5d": smart_money_daily_5d,
        "smart_money_daily_20d": smart_money_daily_20d,
        "high_low_vol_ratio_5_20": high_low_vol_ratio_5_20,
        "mkt_rel_ret_5d": mkt_rel_ret_5d,
        "mkt_rel_ret_20d": mkt_rel_ret_20d,
        "beta_60d": beta_60d,
        "idiosync_vol_20d": idiosync_vol_20d,
    }
    for col, pnl in extra_panels.items():
        feat_df[col] = _ext(pnl).astype("float32")

    dt_level = target_idx.get_level_values("datetime")
    ind_s = _ext(ind_panel).fillna("UNKNOWN").astype(str)
    tmp_r1 = _ext(ret_1d).astype("float32")
    tmp_r5 = _ext(ret_5d).astype("float32")
    tmp_r20 = _ext(ret_20d).astype("float32")
    tmp_r60 = _ext(ret_60d).astype("float32")
    feat_df["ind_rel_ret_1d"] = (tmp_r1 - tmp_r1.groupby([dt_level, ind_s]).transform("mean")).astype("float32")
    feat_df["ind_rel_ret_5d"] = (tmp_r5 - tmp_r5.groupby([dt_level, ind_s]).transform("mean")).astype("float32")
    feat_df["ind_rel_ret_20d"] = (tmp_r20 - tmp_r20.groupby([dt_level, ind_s]).transform("mean")).astype("float32")
    feat_df["ind_mom_5d"] = tmp_r5.groupby([dt_level, ind_s]).transform("mean").astype("float32")
    feat_df["ind_mom_20d"] = tmp_r20.groupby([dt_level, ind_s]).transform("mean").astype("float32")
    feat_df["ind_mom_60d"] = tmp_r60.groupby([dt_level, ind_s]).transform("mean").astype("float32")

    missing_cols = [c for c in all_feature_cols if c not in feat_df.columns]
    if missing_cols:
        raise RuntimeError(f"Live feature builder missing required columns: {missing_cols}")

    return feat_df[all_feature_cols].sort_index(), bm_win.loc[cal_seq], live_dates


def score_live_dates(
    feat_df: pd.DataFrame,
    bm_seq: pd.DataFrame,
    live_dates: pd.DatetimeIndex,
    models_dir: Path,
    meta: dict[str, Any],
) -> pd.DataFrame:
    """Run saved live-fold lgb_open_1d + master_v3_open (3 seeds) + gru_v3_open (3 seeds) on CPU."""
    all_feats: list[str] = list(meta["all_feature_cols"])
    v2_feats: list[str] = list(meta["v2_feature_cols"])
    mkt_cols: list[str] = list(meta["mkt_cols"])
    step_len = int(meta["deep"]["step_len"])

    live_mask = feat_df.index.get_level_values("datetime").isin(live_dates)
    X_live = feat_df.loc[live_mask, all_feats]
    lgb_preds = np.zeros(len(X_live), dtype=np.float64)
    lgb_files = meta["lgb_open_1d"]["files"]
    for fn in lgb_files:
        bst = lgb.Booster(model_file=str(models_dir / fn))
        lgb_preds += bst.predict(X_live) / len(lgb_files)
    lgb_s = pd.Series(lgb_preds, index=X_live.index, name="lgb_open_1d", dtype=np.float64)

    df_reset = feat_df.reset_index()
    dates_unique = pd.DatetimeIndex(sorted(df_reset["datetime"].unique()))
    insts_unique = sorted(df_reset["instrument"].unique().tolist())
    date_to_idx = {d: i for i, d in enumerate(dates_unique)}
    inst_to_idx = {s: i for i, s in enumerate(insts_unique)}

    row_d = df_reset["datetime"].map(date_to_idx).to_numpy(dtype=np.int32)
    row_s = df_reset["instrument"].map(inst_to_idx).to_numpy(dtype=np.int32)
    x_raw = df_reset[all_feats].to_numpy(dtype=np.float32, copy=True)
    mkt_raw = bm_seq.reindex(dates_unique)[mkt_cols].to_numpy(dtype=np.float32, copy=True)

    scalers = dict(np.load(models_dir / "scaler_stats.npz"))
    x_norm, m_norm = _apply_saved_scalers(x_raw, len(v2_feats), mkt_raw, scalers)

    device = torch.device("cpu")
    n_days = len(dates_unique)
    n_stocks = len(insts_unique)
    f_model = x_norm.shape[1]
    x_grid = np.zeros((n_days, n_stocks, f_model), dtype=np.float32)
    x_grid[row_d, row_s] = x_norm

    active_stocks_per_day: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(n_days)]
    order_d = np.argsort(row_d, kind="stable")
    d_sorted = row_d[order_d]
    s_sorted = row_s[order_d]
    uniq_d, starts, counts = np.unique(d_sorted, return_index=True, return_counts=True)
    for d_i, st, cnt in zip(uniq_d, starts, counts):
        active_stocks_per_day[int(d_i)] = s_sorted[st : st + cnt].astype(np.int64)

    panel = tdv3.DailySequencePanelV3(
        x_grid=x_grid,
        mkt_grid=m_norm,
        target_grids={},
        active_stocks_per_day=active_stocks_per_day,
        device=device,
        step_len=step_len,
    )
    te_days = np.array([date_to_idx[d] for d in live_dates if d in date_to_idx], dtype=np.int64)
    te_days = te_days[te_days >= step_len - 1]

    m_cfg = meta["deep"]["master_v3_short"]
    m_seed_open: list[dict[int, np.ndarray]] = []
    for fn in m_cfg["files"]:
        net = tdv3.MasterV3ShortNet(
            d_feat=int(meta["deep"]["d_feat"]),
            d_mkt=int(meta["deep"]["d_mkt"]),
            d_model=int(m_cfg["d_model"]),
            nhead=int(m_cfg["nhead"]),
            num_cross_layers=int(m_cfg["num_cross_layers"]),
            dropout=float(m_cfg["dropout"]),
        ).to(device)
        state = torch.load(models_dir / fn, map_location=device, weights_only=True)
        net.load_state_dict(state)
        _, po = tdv3._predict_master_v3(net, panel, te_days, batch_size=32, amp_enabled=False, amp_dtype=torch.float32)
        m_seed_open.append(po)

    g_cfg = meta["deep"]["gru_v3_short"]
    g_seed_open: list[dict[int, np.ndarray]] = []
    for fn in g_cfg["files"]:
        net = tdv3.GRUV3ShortNet(
            d_feat=int(meta["deep"]["d_feat"]),
            d_hidden=int(g_cfg["d_hidden"]),
            dropout=float(g_cfg["dropout"]),
        ).to(device)
        state = torch.load(models_dir / fn, map_location=device, weights_only=True)
        net.load_state_dict(state)
        _, po = tdv3._predict_gru_v3(net, panel, te_days, batch_size=32, amp_enabled=False, amp_dtype=torch.float32)
        g_seed_open.append(po)

    master_recs: list[tuple[pd.Timestamp, str, float, float]] = []
    for tk in te_days:
        t_int = int(tk)
        dt_ts = dates_unique[t_int]
        act_stks = active_stocks_per_day[t_int]
        m_avg = tdv3._cs_zscore_1d(np.stack([sp[t_int] for sp in m_seed_open], axis=0).mean(axis=0))
        g_avg = tdv3._cs_zscore_1d(np.stack([sp[t_int] for sp in g_seed_open], axis=0).mean(axis=0))
        for pos, s_idx in enumerate(act_stks):
            mv, gv = float(m_avg[pos]), float(g_avg[pos])
            if np.isfinite(mv) and np.isfinite(gv):
                master_recs.append((dt_ts, insts_unique[int(s_idx)], mv, gv))

    deep_df = pd.DataFrame(master_recs, columns=["datetime", "instrument", "master_v3_open", "gru_v3_open"]).set_index(
        ["datetime", "instrument"]
    ).sort_index()

    common = lgb_s.index.intersection(deep_df.index)
    out = pd.DataFrame(
        {
            "lgb_open_1d": lgb_s.loc[common].astype(np.float32),
            "master_v3_open": deep_df.loc[common, "master_v3_open"].astype(np.float32),
            "gru_v3_open": deep_df.loc[common, "gru_v3_open"].astype(np.float32),
        },
        index=common,
    )
    g_z = cs_zscore(out["lgb_open_1d"].astype(np.float64))
    d_z = 0.5 * (cs_zscore(out["master_v3_open"].astype(np.float64)) + cs_zscore(out["gru_v3_open"].astype(np.float64)))
    out["v3_zscore_open"] = (0.5 * cs_zscore(g_z) + 0.5 * cs_zscore(d_z)).astype(np.float32)
    return out


def _load_v1_zscore70_from_rolling(rolling_dir: Path, live_dates: pd.DatetimeIndex) -> pd.Series:
    """Read full cross-section V1 zscore70 from rolling_dir/pred_{transformer,lightgbm}.pkl."""
    tr_pkl = rolling_dir / "pred_transformer.pkl"
    lgb_pkl = rolling_dir / "pred_lightgbm.pkl"
    if not (tr_pkl.is_file() and lgb_pkl.is_file()) or len(live_dates) == 0:
        return pd.Series(dtype=np.float64, name="v1_zscore70")
    tr = hub_io.read_pickle_compat(tr_pkl).squeeze().dropna()
    lgb_s = hub_io.read_pickle_compat(lgb_pkl).squeeze().dropna()
    for s in (tr, lgb_s):
        s.index = pd.MultiIndex.from_arrays(
            [
                pd.to_datetime(s.index.get_level_values(0)).tz_localize(None),
                s.index.get_level_values(1).astype(str).str.strip().str.upper(),
            ],
            names=["datetime", "instrument"],
        )
    tset = set(pd.DatetimeIndex(live_dates).tz_localize(None))
    tr = tr.loc[tr.index.get_level_values(0).isin(tset)]
    lgb_s = lgb_s.loc[lgb_s.index.get_level_values(0).isin(tset)]
    common = tr.index.intersection(lgb_s.index)
    if len(common) == 0:
        return pd.Series(dtype=np.float64, name="v1_zscore70")
    v1 = 0.7 * cs_zscore(tr.loc[common].astype(np.float64)) + 0.3 * cs_zscore(lgb_s.loc[common].astype(np.float64))
    v1.name = "v1_zscore70"
    return v1.sort_index()


def _load_v1_zscore70_from_picks(picks_dir: Path, live_dates: pd.DatetimeIndex) -> pd.Series:
    """Read live V1 zscore70_score from outputs/daily_picks/picks_YYYY-MM-DD.csv for each live date."""
    parts: list[pd.Series] = []
    for dt_ts in live_dates:
        p = picks_dir / f"picks_{dt_ts.strftime('%Y-%m-%d')}.csv"
        if not p.is_file():
            continue
        df = pd.read_csv(p, encoding="utf-8-sig")
        if "code" not in df.columns or "zscore70_score" not in df.columns:
            continue
        codes = df["code"].astype(str).str.strip().str.upper()
        vals = pd.to_numeric(df["zscore70_score"], errors="coerce")
        idx = pd.MultiIndex.from_arrays([np.repeat(dt_ts, len(codes)), codes], names=["datetime", "instrument"])
        parts.append(pd.Series(vals.to_numpy(dtype=np.float64), index=idx, name="v1_zscore70").dropna())
    if not parts:
        return pd.Series(dtype=np.float64, name="v1_zscore70")
    return pd.concat(parts).sort_index()


def enrich_daily_picks_csvs(picks_dir: Path, signals_df: pd.DataFrame, live_dates: pd.DatetimeIndex) -> list[str]:
    """Atomically enrich picks_YYYY-MM-DD.csv with v3_zscore_open_score, v3_v1_open50_score, v3_v1_open50_rank."""
    updated: list[str] = []
    avail_dates = set(signals_df.index.get_level_values(0).unique())
    for dt_ts in live_dates:
        if dt_ts not in avail_dates:
            continue
        d_str = dt_ts.strftime("%Y-%m-%d")
        csv_path = picks_dir / f"picks_{d_str}.csv"
        if not csv_path.is_file():
            continue
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        if "code" not in df.columns or df.empty:
            continue
        day_sig = signals_df.loc[dt_ts]
        v3_map = day_sig["v3_zscore_open"].to_dict()
        comb_map = day_sig["v3_v1_open_50_50"].to_dict()

        codes = df["code"].astype(str).str.strip().str.upper()
        df["v3_zscore_open_score"] = codes.map(v3_map)
        df["v3_v1_open50_score"] = codes.map(comb_map)
        ranks = df["v3_v1_open50_score"].rank(ascending=False, method="first")
        df["v3_v1_open50_rank"] = ranks.astype("Int64")

        from cn_data_hub import io as hub_io

        hub_io.write_csv_atomic(csv_path, df, index=False, encoding="utf-8-sig")
        updated.append(d_str)
    return updated


def _normalize_baostock_industry_map(idf: pd.DataFrame, codes: list[str] | None = None) -> dict[str, str]:
    """Normalize BaoStock `sh.600000` / `sz.000001` codes to Qlib `SH600000` / `SZ000001` format."""
    out: dict[str, str] = {}
    code_set = set(codes) if codes is not None else None
    if idf.empty or "code" not in idf.columns or "industry" not in idf.columns:
        return out
    for raw_c, raw_ind in zip(idf["code"].astype(str), idf["industry"].astype(str)):
        ind = raw_ind.strip()
        if not ind or ind.lower() == "nan":
            continue
        c_str = raw_c.strip()
        if "." in c_str:
            ex, num = c_str.split(".", 1)
            qcode = f"{ex.upper()}{num.zfill(6)}"
        else:
            qcode = c_str.upper()
        if code_set is None or qcode in code_set:
            out[qcode] = ind
    return out


def _self_heal_star_vol_shares(
    vol_shares: pd.DataFrame,
    amount_yuan: pd.DataFrame,
    raw_close: pd.DataFrame,
    codes: list[str],
) -> pd.DataFrame:
    """Self-heal 100x unit mismatch on STAR Market (`SH68*`) vol_shares (matches build_dataset.py)."""
    star_cols = [c for c in codes if c.startswith("SH68") and c in vol_shares.columns]
    if not star_cols:
        return vol_shares
    denom = (raw_close[star_cols] * vol_shares[star_cols]).replace(0.0, np.nan)
    ratio = (amount_yuan[star_cols] / denom).median().median()
    if pd.notna(ratio) and float(ratio) < 0.05:
        vol_shares = vol_shares.copy()
        vol_shares[star_cols] = (vol_shares[star_cols] / 100.0).astype("float32")
    return vol_shares


def _oof_source_fingerprints(cache_dir: Path, rolling_dir: Path) -> dict[str, list[int]]:
    files = {
        "pred_gbdt_v3_oof": cache_dir / "pred_gbdt_v3_oof.parquet",
        "pred_deep_v3_oof": cache_dir / "pred_deep_v3_oof.parquet",
        "pred_transformer": rolling_dir / "pred_transformer.pkl",
        "pred_lightgbm": rolling_dir / "pred_lightgbm.pkl",
    }
    fp: dict[str, list[int]] = {}
    for k, p in files.items():
        if p.is_file():
            st = p.stat()
            fp[k] = [int(st.st_mtime_ns), int(st.st_size)]
    return fp


def _load_or_build_oof_v3_v1_open50(
    cache_dir: Path,
    rolling_dir: Path,
    oos_end_date: str = OOS_END_DATE,
) -> tuple[pd.DataFrame, dict[str, list[int]]]:
    """Reuse persisted oof_14fold slice if all 4 OOS source files are unchanged; otherwise rebuild."""
    fp = _oof_source_fingerprints(cache_dir, rolling_dir)
    out_pq = cache_dir / "v3_live_signals.parquet"
    meta_p = cache_dir / "v3_live_signals_meta.json"
    if out_pq.is_file() and meta_p.is_file():
        try:
            prev_meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if prev_meta.get("oof_source_fingerprints") == fp and prev_meta.get("oos_end_date") == oos_end_date:
                prev_df = pd.read_parquet(out_pq)
                if "source" in prev_df.columns:
                    oof_cached = prev_df[prev_df["source"] == "oof_14fold"]
                    if not oof_cached.empty:
                        return oof_cached, fp
        except Exception as exc:
            print(f"[WARN] failed to load cached OOF v3_v1_open50 from {out_pq}: {exc}", file=sys.stderr)
    return build_oof_v3_v1_open50(cache_dir, rolling_dir, oos_end_date=oos_end_date), fp


def train_live_fold(
    *,
    cache_dir: Path,
    models_dir: Path,
    live_start_date: str = LIVE_START_DATE,
    lgb_seeds: tuple[int, ...] = (42, 2024),
    deep_seeds: tuple[int, ...] = (42, 102, 202),
    epochs: int = 22,
    patience: int = 5,
    batch_size: int = 32,
    step_len: int = 20,
    lgb_num_boost_round: int = 800,
    allow_cpu: bool = False,
    synth_inputs: tuple[pd.DataFrame, pd.DataFrame, list[str], list[str], list[str]] | None = None,
) -> dict[str, Any]:
    """Train the single purged live fold (lgb_open_1d + MasterV3ShortNet + GRUV3ShortNet) and save weights.

    Per GEMINI.md compute safety rules, refuses to run full training on CPU unless `allow_cpu=True`
    (or CUDA is available, e.g. Colab T4/L4 or win-gpu).
    """
    import lightgbm as lgb
    import torch
    import torch.nn as nn
    import train_deep_v3_colab as tdv3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not allow_cpu:
        raise RuntimeError(
            "Refusing to run --train-live-fold on CPU without --allow-cpu "
            "(per GEMINI.md, run full live-fold training on Colab GPU or win-gpu)."
        )

    t0 = time.time()
    models_dir.mkdir(parents=True, exist_ok=True)

    if synth_inputs is not None:
        df, bm, v2_feats, v3_feats, mkt_cols = synth_inputs
        all_feats = v2_feats + [c for c in v3_feats if c not in set(v2_feats)]
    else:
        df_v2 = pd.read_parquet(cache_dir / "csi300_v2_dataset.parquet")
        m2 = json.loads((cache_dir / "csi300_v2_meta.json").read_text(encoding="utf-8"))
        v2_feats = [c for c in m2["schema"]["feature_cols"] if c in df_v2.columns]
        df_v3 = pd.read_parquet(cache_dir / "csi300_v3_extra_features.parquet")
        m3 = json.loads((cache_dir / "csi300_v3_meta.json").read_text(encoding="utf-8"))
        v3_feats = [c for c in m3["schema"]["feature_cols"] if c in df_v3.columns and c not in set(v2_feats)]
        v3_new = [c for c in df_v3.columns if c not in df_v2.columns]
        df = pd.concat([df_v2, df_v3[v3_new]], axis=1)
        all_feats = v2_feats + v3_feats
        bm = pd.read_parquet(cache_dir / "benchmark_regime.parquet")
        bm.index = pd.to_datetime(bm.index)
        mkt_cols = [c for c in bm.columns if pd.api.types.is_numeric_dtype(bm[c])]

    if isinstance(df.index, pd.MultiIndex):
        df = df.reset_index()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["instrument"] = df["instrument"].astype(str)
    df = df.sort_values(["datetime", "instrument"]).reset_index(drop=True)

    cal = pd.DatetimeIndex(sorted(df["datetime"].unique()))
    split = compute_live_fold_splits(cal, live_start_str=live_start_date)
    tr_end_ts = pd.Timestamp(split["train_end"])
    va_start_ts = pd.Timestamp(split["valid_start"])
    va_end_ts = pd.Timestamp(split["valid_end"])

    tr_mask = (df["datetime"] <= tr_end_ts).to_numpy()
    va_mask = ((df["datetime"] >= va_start_ts) & (df["datetime"] <= va_end_ts)).to_numpy()

    # 1) Train LightGBM lgb_open_1d (2 seeds by default)
    y_open = df["y_1d_open"].to_numpy(dtype=np.float64)
    tr_lgb = tr_mask & np.isfinite(y_open)
    va_lgb = va_mask & np.isfinite(y_open)
    X_tr = df.loc[tr_lgb, all_feats]
    y_tr = y_open[tr_lgb]
    X_va = df.loc[va_lgb, all_feats]
    y_va = y_open[va_lgb]
    va_dates = df.loc[va_lgb, "datetime"].to_numpy()

    lgb_files: list[str] = []
    va_lgb_pred = np.zeros(len(X_va), dtype=np.float64)
    for seed in lgb_seeds:
        params = {
            "objective": "regression",
            "metric": "l2",
            "learning_rate": 0.03,
            "num_leaves": 63,
            "min_data_in_leaf": 80 if len(X_tr) > 5000 else 5,
            "feature_fraction": 0.7,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l1": 1.0,
            "lambda_l2": 5.0,
            "verbose": -1,
            "seed": int(seed),
            "n_jobs": min(os.cpu_count() or 4, 8),
        }
        dtrain = lgb.Dataset(X_tr, label=y_tr)
        dvalid = lgb.Dataset(X_va, label=y_va, reference=dtrain)
        bst = lgb.train(
            params,
            dtrain,
            num_boost_round=lgb_num_boost_round,
            valid_sets=[dvalid],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        fn = f"lgb_open_1d_seed{seed}.txt"
        tmp_f = models_dir / f".{fn}.tmp.{os.getpid()}"
        bst.save_model(str(tmp_f))
        os.replace(tmp_f, models_dir / fn)
        lgb_files.append(fn)
        va_lgb_pred += bst.predict(X_va) / len(lgb_seeds)

    va_lgb_ic = float(
        pd.DataFrame({"d": va_dates, "p": va_lgb_pred, "y": y_va})
        .groupby("d")
        .apply(lambda g: g["p"].corr(g["y"], method="spearman") if len(g) >= 5 else np.nan)
        .mean()
    )

    # 2) Fit train-only scalers & build sequence panel
    dates_unique = pd.DatetimeIndex(sorted(df["datetime"].unique()))
    insts_unique = sorted(df["instrument"].unique().tolist())
    date_to_idx = {d: i for i, d in enumerate(dates_unique)}
    inst_to_idx = {s: i for i, s in enumerate(insts_unique)}
    row_d = df["datetime"].map(date_to_idx).to_numpy(dtype=np.int32)
    row_s = df["instrument"].map(inst_to_idx).to_numpy(dtype=np.int32)

    x_raw = df[all_feats].to_numpy(dtype=np.float32, copy=True)
    mkt_raw = bm.reindex(dates_unique)[mkt_cols].to_numpy(dtype=np.float32, copy=True)
    tr_day_mask = np.asarray(dates_unique <= tr_end_ts, dtype=bool)
    x_norm, m_norm, scalers = fit_and_save_fold_scalers(x_raw, tr_mask, len(v2_feats), mkt_raw, tr_day_mask)

    tmp_npz = models_dir / f".scaler_stats.tmp.{os.getpid()}.npz"
    np.savez_compressed(tmp_npz, **scalers)
    os.replace(tmp_npz, models_dir / "scaler_stats.npz")

    n_days = len(dates_unique)
    n_stocks = len(insts_unique)
    f_model = x_norm.shape[1]
    x_grid = np.zeros((n_days, n_stocks, f_model), dtype=np.float32)
    x_grid[row_d, row_s] = x_norm

    target_grids: dict[str, np.ndarray] = {}
    for tcol in ("y_1d_open", "y_1d"):
        arr = np.full((n_days, n_stocks), np.nan, dtype=np.float32)
        if tcol in df.columns:
            arr[row_d, row_s] = df[tcol].to_numpy(dtype=np.float32)
        else:
            arr[row_d, row_s] = df["y_1d_open"].to_numpy(dtype=np.float32)
        target_grids[tcol] = arr

    active_stocks_per_day: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(n_days)]
    order_d = np.argsort(row_d, kind="stable")
    d_sorted = row_d[order_d]
    s_sorted = row_s[order_d]
    uniq_d, starts, counts = np.unique(d_sorted, return_index=True, return_counts=True)
    for d_i, st, cnt in zip(uniq_d, starts, counts):
        active_stocks_per_day[int(d_i)] = s_sorted[st : st + cnt].astype(np.int64)

    panel = tdv3.DailySequencePanelV3(
        x_grid=x_grid,
        mkt_grid=m_norm,
        target_grids=target_grids,
        active_stocks_per_day=active_stocks_per_day,
        device=device,
        step_len=step_len,
    )
    tr_days = np.array([i for i, d in enumerate(dates_unique) if d <= tr_end_ts and i >= step_len - 1], dtype=np.int64)
    va_days = np.array([i for i, d in enumerate(dates_unique) if va_start_ts <= d <= va_end_ts and i >= step_len - 1], dtype=np.int64)

    def _eval_open_ic(pred_map: dict[int, np.ndarray]) -> float:
        ics: list[float] = []
        for tk, pv in pred_map.items():
            act = active_stocks_per_day[int(tk)]
            yv = target_grids["y_1d_open"][int(tk), act]
            ok = np.isfinite(pv) & np.isfinite(yv)
            if ok.sum() >= 5:
                ic = pd.Series(pv[ok]).corr(pd.Series(yv[ok]), method="spearman")
                if pd.notna(ic):
                    ics.append(float(ic))
        return float(np.mean(ics)) if ics else 0.0

    def _train_deep_family(family: str) -> tuple[list[str], list[float]]:
        files_out: list[str] = []
        ics_out: list[float] = []
        for seed in deep_seeds:
            torch.manual_seed(int(seed))
            np.random.seed(int(seed))
            if family == "master":
                net: nn.Module = tdv3.MasterV3ShortNet(
                    d_feat=f_model, d_mkt=len(mkt_cols), d_model=64, nhead=4, num_cross_layers=2, dropout=0.25
                ).to(device)
                fn = f"master_v3_short_seed{seed}.pt"
            else:
                net = tdv3.GRUV3ShortNet(d_feat=f_model, d_hidden=64, dropout=0.25).to(device)
                fn = f"gru_v3_short_seed{seed}.pt"

            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
            best_ic = -np.inf
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            bad_ep = 0

            def _cs_loss(pred_b: torch.Tensor, y_b: torch.Tensor, valid_b: torch.Tensor) -> torch.Tensor:
                mask = valid_b & torch.isfinite(y_b) & torch.isfinite(pred_b)
                losses = []
                for bi in range(pred_b.shape[0]):
                    m = mask[bi]
                    if int(m.sum()) < 3:
                        continue
                    p = pred_b[bi, m]
                    y = y_b[bi, m]
                    p_z = (p - p.mean()) / (p.std() + 1e-6)
                    y_z = (y - y.mean()) / (y.std() + 1e-6)
                    ic = (p_z * y_z).mean()
                    mse = ((p_z - y_z) ** 2).mean()
                    losses.append(-ic + 0.25 * mse)
                return torch.stack(losses).mean() if losses else pred_b.sum() * 0.0

            for _ep in range(epochs):
                net.train()
                perm = np.random.permutation(tr_days)
                for b0 in range(0, len(perm), batch_size):
                    b_days = perm[b0 : b0 + batch_size]
                    if len(b_days) == 0:
                        continue
                    opt.zero_grad()
                    x_b, m_b, y_dict, v_b, _ = panel.get_batch(b_days, ("y_1d_open", "y_1d"))
                    if family == "master":
                        p_close, _p3, p_open, _p5n = net(x_b, m_b, v_b)
                    else:
                        p_close, _p3s, p_open = net(x_b, v_b)
                    loss_open = _cs_loss(p_open, y_dict["y_1d_open"], v_b)
                    loss_close = _cs_loss(p_close, y_dict["y_1d"], v_b)
                    tot = 0.6 * loss_open + 0.4 * loss_close
                    if tot.requires_grad:
                        tot.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
                        opt.step()

                if family == "master":
                    _, po = tdv3._predict_master_v3(net, panel, va_days, batch_size=batch_size, amp_enabled=False, amp_dtype=torch.float32)
                else:
                    _, po = tdv3._predict_gru_v3(net, panel, va_days, batch_size=batch_size, amp_enabled=False, amp_dtype=torch.float32)
                val_ic = _eval_open_ic(po)
                if val_ic > best_ic:
                    best_ic = val_ic
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    bad_ep = 0
                else:
                    bad_ep += 1
                    if bad_ep >= patience:
                        break

            tmp_pt = models_dir / f".{fn}.tmp.{os.getpid()}"
            torch.save(best_state, tmp_pt)
            os.replace(tmp_pt, models_dir / fn)
            files_out.append(fn)
            ics_out.append(round(float(best_ic if np.isfinite(best_ic) else 0.0), 5))
        return files_out, ics_out

    m_files, m_ics = _train_deep_family("master")
    g_files, g_ics = _train_deep_family("gru")

    meta = {
        "version": f"v3_live_fold_{live_start_date}",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": device.type,
        "elapsed_sec": round(time.time() - t0, 2),
        "split": split,
        "v2_feature_cols": v2_feats,
        "v3_feature_cols": v3_feats,
        "all_feature_cols": all_feats,
        "mkt_cols": mkt_cols,
        "lgb_open_1d": {
            "seeds": list(lgb_seeds),
            "valid_y1d_open_ic": round(va_lgb_ic, 5) if np.isfinite(va_lgb_ic) else 0.0,
            "files": lgb_files,
        },
        "deep": {
            "d_feat": int(f_model),
            "d_mkt": int(len(mkt_cols)),
            "step_len": int(step_len),
            "master_v3_short": {
                "seeds": list(deep_seeds),
                "d_model": 64,
                "nhead": 4,
                "num_cross_layers": 2,
                "dropout": 0.25,
                "valid_ics": m_ics,
                "mean_valid_ic": round(float(np.mean(m_ics)), 5),
                "files": m_files,
            },
            "gru_v3_short": {
                "seeds": list(deep_seeds),
                "d_hidden": 64,
                "dropout": 0.25,
                "valid_ics": g_ics,
                "mean_valid_ic": round(float(np.mean(g_ics)), 5),
                "files": g_files,
            },
        },
    }
    _atomic_write_text(json.dumps(meta, indent=2, ensure_ascii=False), models_dir / "v3_live_meta.json")
    return meta


def run_export(
    *,
    qlib_data_dir: Path,
    cache_dir: Path,
    models_dir: Path,
    rolling_dir: Path,
    small_cap_panels_dir: Path,
    picks_dir: Path,
    live_start_date: str = LIVE_START_DATE,
    end_date: str | None = None,
    enrich_picks: bool = True,
    allow_insample: bool = False,
    allow_overwrite_live: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    meta_path = models_dir / "v3_live_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing live-fold model metadata: {meta_path}")
    model_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    oof_df, oof_fp = _load_or_build_oof_v3_v1_open50(cache_dir, rolling_dir, oos_end_date=OOS_END_DATE)

    # Append-Only anti-backfill: preserve existing frozen live_fold rows so retrains never rewrite past live scores
    out_pq = cache_dir / "v3_live_signals.parquet"
    frozen_live_df = pd.DataFrame(columns=oof_df.columns)
    frozen_live_dates: set[pd.Timestamp] = set()
    if not allow_overwrite_live and out_pq.is_file():
        prev_all = _norm_multiindex(pd.read_parquet(out_pq))
        if "source" in prev_all.columns:
            frozen_live_df = prev_all[prev_all["source"] == "live_fold"].copy()
            if not frozen_live_df.empty:
                frozen_live_dates = set(frozen_live_df.index.get_level_values(0).unique())

    feat_df, bm_seq, live_dates = build_live_features_and_regime(
        qlib_data_dir=qlib_data_dir,
        cache_dir=cache_dir,
        small_cap_panels_dir=small_cap_panels_dir,
        live_start_date=live_start_date,
        end_date=end_date,
        all_feature_cols=list(model_meta["all_feature_cols"]),
        mkt_cols=list(model_meta["mkt_cols"]),
    )

    missing_live_dates = pd.DatetimeIndex([d for d in live_dates if d not in frozen_live_dates])
    if len(missing_live_dates) > 0 and not allow_insample:
        split_info = model_meta.get("split") or {}
        min_safe_raw = split_info.get("live_start") or split_info.get("first_valid_live_score_date")
        if min_safe_raw:
            min_safe_ts = pd.Timestamp(min_safe_raw).tz_localize(None)
            viol = [d.strftime("%Y-%m-%d") for d in missing_live_dates if d < min_safe_ts]
            if viol:
                raise ValueError(
                    f"Anti-backfill gate blocked CSI300 V3 live scoring for {viol[:5]} "
                    f"(< model live_start={min_safe_ts.strftime('%Y-%m-%d')})"
                )

    parts = [oof_df]
    if not frozen_live_df.empty:
        parts.append(frozen_live_df[oof_df.columns])
    live_scored_dates: list[str] = [str(d.date()) for d in sorted(frozen_live_dates)]
    if len(missing_live_dates) > 0 and not feat_df.empty:
        live_v3 = score_live_dates(feat_df, bm_seq, missing_live_dates, models_dir, model_meta)
        # Prefer full cross-section V1 scores from rolling_dir; fall back to daily_picks CSVs only for missing dates
        v1_roll = _load_v1_zscore70_from_rolling(rolling_dir, missing_live_dates)
        v1_roll_dates = set(v1_roll.index.get_level_values(0).unique()) if not v1_roll.empty else set()
        rem_v1_dates = pd.DatetimeIndex([d for d in missing_live_dates if d not in v1_roll_dates])
        v1_picks = _load_v1_zscore70_from_picks(picks_dir, rem_v1_dates) if len(rem_v1_dates) > 0 else pd.Series(dtype=np.float64, name="v1_zscore70")
        v1_live = pd.concat([v1_roll, v1_picks]).sort_index() if (not v1_roll.empty or not v1_picks.empty) else pd.Series(dtype=np.float64, name="v1_zscore70")
        v1_live = v1_live[~v1_live.index.duplicated(keep="first")]

        live_v3["v1_zscore70"] = v1_live.reindex(live_v3.index).astype(np.float32)
        live_v3["v1_available"] = live_v3["v1_zscore70"].notna()

        comb_vals = pd.Series(np.nan, index=live_v3.index, dtype=np.float64)
        for dt_ts, grp in live_v3.groupby(level=0):
            v3_z = cs_zscore(grp["v3_zscore_open"].astype(np.float64))
            has_v1 = grp["v1_zscore70"].notna()
            if int(has_v1.sum()) < 10:
                raise RuntimeError(
                    f"Fail-Closed: CSI300 V1 zscore70 missing on {pd.Timestamp(dt_ts).strftime('%Y-%m-%d')} "
                    f"(found {int(has_v1.sum())} stocks < 10 in rolling_dir={rolling_dir} & picks_dir={picks_dir}); "
                    "refusing to silently substitute pure V3 into v3_v1_open_50_50."
                )
            v1_z = cs_zscore(grp.loc[has_v1, "v1_zscore70"].astype(np.float64))
            blended = 0.5 * v1_z + 0.5 * v3_z.reindex(v1_z.index)
            comb_vals.loc[blended.index] = blended
        live_v3["v3_v1_open_50_50"] = comb_vals.astype(np.float32)
        live_v3["source"] = "live_fold"
        live_v3 = live_v3.dropna(subset=["v3_v1_open_50_50"])
        parts.append(live_v3[oof_df.columns])
        live_scored_dates = sorted(
            set(live_scored_dates) | {str(d.date()) for d in live_v3.index.get_level_values(0).unique()}
        )

    full_df = pd.concat(parts).sort_index()
    full_df = full_df[~full_df.index.duplicated(keep="last" if allow_overwrite_live else "first")].sort_index()

    _atomic_write_parquet(full_df, out_pq)

    enriched_dates: list[str] = []
    if enrich_picks and len(live_dates) > 0:
        enriched_dates = enrich_daily_picks_csvs(picks_dir, full_df, live_dates)

    latest_ts = full_df.index.get_level_values(0).max()
    latest_slice = full_df.loc[latest_ts].sort_values("v3_v1_open_50_50", ascending=False)
    top20_latest = [
        {"code": str(code), "score": round(float(row["v3_v1_open_50_50"]), 6)}
        for code, row in latest_slice.head(20).iterrows()
    ]

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "oos_end_date": OOS_END_DATE,
        "oof_source_fingerprints": oof_fp,
        "model_version": model_meta.get("version"),
        "model_split": model_meta.get("split"),
        "output_parquet": str(out_pq),
        "total_rows": int(len(full_df)),
        "oof_rows": int((full_df["source"] == "oof_14fold").sum()),
        "live_rows": int((full_df["source"] == "live_fold").sum()),
        "date_min": str(full_df.index.get_level_values(0).min().date()),
        "date_max": str(latest_ts.date()),
        "live_dates": live_scored_dates,
        "enriched_picks_dates": enriched_dates,
        "latest_top20": top20_latest,
    }
    _atomic_write_text(json.dumps(summary, indent=2, ensure_ascii=False), cache_dir / "v3_live_signals_meta.json")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Export CSI 300 V3+V1 Open50/50 live signals & enrich daily picks")
    ap.add_argument("--infer", action="store_true", default=True, help="Run daily live inference & atomic signal export")
    ap.add_argument("--train-live-fold", action="store_true", help="Train single purged live fold (GPU recommended)")
    ap.add_argument("--allow-cpu", action="store_true", help="Allow --train-live-fold on CPU (only for tests/small runs)")
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--qlib-data-dir", default=str(DEFAULT_QLIB_DATA_DIR))
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    ap.add_argument("--rolling-dir", default=str(DEFAULT_ROLLING_DIR))
    ap.add_argument("--small-cap-panels-dir", default=str(DEFAULT_SMALL_CAP_PANELS_DIR))
    ap.add_argument("--picks-dir", default=str(DEFAULT_PICKS_DIR))
    ap.add_argument("--live-start", default=LIVE_START_DATE)
    ap.add_argument("--end-date", default="")
    ap.add_argument("--no-enrich-picks", action="store_true", help="Do not modify picks_YYYY-MM-DD.csv")
    args = ap.parse_args()

    if args.train_live_fold:
        meta = train_live_fold(
            cache_dir=Path(args.cache_dir).expanduser(),
            models_dir=Path(args.models_dir).expanduser(),
            live_start_date=args.live_start,
            epochs=args.epochs,
            allow_cpu=args.allow_cpu,
        )
        print(
            f"[V3-Live] Trained live fold {meta['version']} on {meta['device']} "
            f"(lgb_ic={meta['lgb_open_1d']['valid_y1d_open_ic']:.4f}, "
            f"master_ic={meta['deep']['master_v3_short']['mean_valid_ic']:.4f}, "
            f"gru_ic={meta['deep']['gru_v3_short']['mean_valid_ic']:.4f}) in {meta['elapsed_sec']}s",
            flush=True,
        )
        return

    res = run_export(
        qlib_data_dir=Path(args.qlib_data_dir).expanduser(),
        cache_dir=Path(args.cache_dir).expanduser(),
        models_dir=Path(args.models_dir).expanduser(),
        rolling_dir=Path(args.rolling_dir).expanduser(),
        small_cap_panels_dir=Path(args.small_cap_panels_dir).expanduser(),
        picks_dir=Path(args.picks_dir).expanduser(),
        live_start_date=args.live_start,
        end_date=args.end_date or None,
        enrich_picks=not args.no_enrich_picks,
    )
    print(
        f"[V3-Live] Exported {res['total_rows']:,} rows ({res['date_min']}..{res['date_max']}, "
        f"live={res['live_rows']:,}, enriched_csvs={len(res['enriched_picks_dates'])}) in {res['elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
