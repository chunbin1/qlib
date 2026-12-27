"""Build CSI 300 V3 Intraday-Proxy Microstructure, Overnight/Intraday Decomposition, Sector Relative & Short-Horizon Labels.

Note on 30m Intraday API Probe (2026-12-14):
  - BaoStock 30m only begins 2020-01-02 and hit server connection blacklist (`10001011`) at 99/493 stocks under
    multi-process fetching; Tencent (`320` bars) & EastMoney (`160` bars) only provide 1-3 months; Sina 60m only
    begins 2022-08.
  - To guarantee 100% homogeneous coverage across all 12 years (2015-01 ~ 2026-11) and all 14 walk-forward folds
    without missingness bias, this builder computes 29 strictly-causal (day <= T) daily OHLCV+VWAP intraday-proxy
    microstructure, overnight/intraday decomposition, sector-relative, and idiosyncratic-risk features + all 5
    short-horizon raw / execution-aligned / soft-neutralized labels.

Materializes under `~/.qlib/csi300_v2_cache/` (NEVER modifies `csi300_v2_dataset.parquet`):
  1. `csi300_v3_extra_features.parquet` — aligned to exact `(datetime, instrument)` index of `csi300_v2_dataset.parquet`
  2. `csi300_v3_meta.json` — schema, feature groups, yearly coverage %, API probe note, and causality self-checks.

Usage:
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 .venv/bin/python \
        csi300_v2/build_v3_intraday_features.py
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import warnings
from zoneinfo import ZoneInfo

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import importlib.machinery

_REPO_ROOT = Path(__file__).resolve().parent.parent
if "qlib" not in sys.modules and not any(
    (_REPO_ROOT / "qlib" / "data" / "_libs" / f"rolling{ext}").is_file()
    for ext in importlib.machinery.EXTENSION_SUFFIXES
):
    _wt_resolved = str(_REPO_ROOT.resolve())
    _saved_sys_path = list(sys.path)
    try:
        sys.path[:] = [
            p for p in sys.path if p not in ("", ".") and str(Path(p).resolve()) != _wt_resolved
        ]
        import qlib as _preloaded_qlib  # noqa: F401
        import qlib.data._libs.rolling as _preloaded_rolling  # noqa: F401
    except ImportError:
        pass
    finally:
        sys.path[:] = _saved_sys_path

import numpy as np
import pandas as pd
import qlib
from qlib.constant import REG_CN
from qlib.data import D

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
from build_dataset import _atomic_to_parquet, _atomic_write_text, align_vwap_to_adj_ohlc

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
QLIB_CSI300_DIR = Path("~/.qlib/qlib_data/cn_data_csi300").expanduser()
CACHE_DIR = Path("~/.qlib/csi300_v2_cache").expanduser()
V2_DATASET_PATH = CACHE_DIR / "csi300_v2_dataset.parquet"
OUT_PARQUET = CACHE_DIR / "csi300_v3_extra_features.parquet"
OUT_META = CACHE_DIR / "csi300_v3_meta.json"

START_DATE = "2015-01-01"
END_DATE = os.getenv("CSI300_V3_END_DATE") or datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d")
LABEL_FETCH_END = os.getenv("CSI300_V3_LABEL_FETCH_END") or (pd.Timestamp(END_DATE) + pd.Timedelta(days=20)).strftime("%Y-%m-%d")

OVERNIGHT_INTRADAY_FEATURES: list[str] = [
    "overnight_ret_5d",
    "overnight_ret_20d",
    "intraday_ret_1d",
    "intraday_ret_5d",
    "intraday_ret_20d",
    "overnight_minus_intraday_5d",
    "overnight_minus_intraday_20d",
]

MICROSTRUCTURE_PROXY_FEATURES: list[str] = [
    "close_vs_vwap_5d",
    "close_vs_vwap_20d",
    "vwap_vs_open_1d",
    "vwap_vs_open_5d",
    "close_pos_in_range_5d",
    "close_pos_in_range_20d",
    "parkinson_vol_20d",
    "garman_klass_vol_20d",
    "up_down_vol_ratio_20d",
    "smart_money_daily_5d",
    "smart_money_daily_20d",
    "high_low_vol_ratio_5_20",
]

SECTOR_MARKET_FEATURES: list[str] = [
    "ind_rel_ret_1d",
    "ind_rel_ret_5d",
    "ind_rel_ret_20d",
    "ind_mom_5d",
    "ind_mom_20d",
    "ind_mom_60d",
    "mkt_rel_ret_5d",
    "mkt_rel_ret_20d",
    "beta_60d",
    "idiosync_vol_20d",
]

V3_FEATURE_COLS: list[str] = (
    OVERNIGHT_INTRADAY_FEATURES
    + MICROSTRUCTURE_PROXY_FEATURES
    + SECTOR_MARKET_FEATURES
)

V3_LABEL_COLS: list[str] = [
    "y_3d",
    "y_3d_open",
    "y_3d_neut",
    "y_1d_soft",
    "y_3d_soft",
]


# ---------------------------------------------------------------------------
# Cross-Sectional OLS Neutralization & Soft Neutralization (Zero Time Leakage)
# ---------------------------------------------------------------------------
def ols_neutralize_and_soft(
    df: pd.DataFrame,
    y_col: str,
    size_col: str = "log_circ_mv",
    ind_col: str = "industry",
    min_ind_count: int = 3,
) -> tuple[pd.Series, pd.Series]:
    """Per-date OLS: returns (y_neut = y - y_hat, y_soft = y - 0.5 * y_hat). Zero time leakage."""
    out_neut = pd.Series(np.nan, index=df.index, dtype="float32")
    out_soft = pd.Series(np.nan, index=df.index, dtype="float32")
    dates = df.index.get_level_values("datetime")

    for _dt, grp in df.groupby(dates, sort=False):
        y = grp[y_col].values.astype(np.float64)
        valid = np.isfinite(y)
        n_valid = int(valid.sum())
        if n_valid < 15:
            continue

        yv = y[valid]
        sz = grp[size_col].values.astype(np.float64)[valid]
        ind_raw = grp[ind_col].astype(str).values[valid]

        fin_sz = np.isfinite(sz)
        if fin_sz.sum() >= 5:
            med_sz = np.nanmedian(sz)
            sz_fill = np.where(fin_sz, sz, med_sz)
            std_sz = np.std(sz_fill)
            sz_z = (sz_fill - np.mean(sz_fill)) / (std_sz if std_sz > 1e-8 else 1.0)
            use_size = std_sz > 1e-8
        else:
            sz_z = np.zeros(n_valid, dtype=np.float64)
            use_size = False

        uniq, counts = np.unique(ind_raw, return_counts=True)
        keep_inds = set(uniq[counts >= min_ind_count])
        ind_clean = np.where(np.isin(ind_raw, list(keep_inds)), ind_raw, "__OTHER__")
        uniq_clean = sorted(set(ind_clean))

        cols_X = [np.ones(n_valid, dtype=np.float64)]
        if len(uniq_clean) > 1:
            for cat in uniq_clean[1:]:
                cols_X.append((ind_clean == cat).astype(np.float64))
        if use_size:
            cols_X.append(sz_z)
        X = np.column_stack(cols_X)

        beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
        y_hat = X @ beta
        resid = yv - y_hat
        soft = yv - 0.5 * y_hat

        n_full = np.full(len(grp), np.nan, dtype=np.float32)
        s_full = np.full(len(grp), np.nan, dtype=np.float32)
        n_full[valid] = resid.astype(np.float32)
        s_full[valid] = soft.astype(np.float32)
        out_neut.loc[grp.index] = n_full
        out_soft.loc[grp.index] = s_full

    return out_neut, out_soft


def compute_pit_sector_features(
    ret_1d: pd.Series,
    ret_5d: pd.Series,
    ret_20d: pd.Series,
    ret_60d: pd.Series,
    industry_s: pd.Series,
) -> pd.DataFrame:
    """Compute strictly per-date PIT industry relative returns and momentum using day-T industry labels."""
    dt_level = ret_1d.index.get_level_values("datetime")
    ind_str = industry_s.reindex(ret_1d.index).fillna("UNKNOWN").astype(str)

    ind_m1 = ret_1d.groupby([dt_level, ind_str]).transform("mean")
    ind_m5 = ret_5d.groupby([dt_level, ind_str]).transform("mean")
    ind_m20 = ret_20d.groupby([dt_level, ind_str]).transform("mean")
    ind_m60 = ret_60d.groupby([dt_level, ind_str]).transform("mean")

    return pd.DataFrame(
        {
            "ind_rel_ret_1d": (ret_1d - ind_m1).astype("float32"),
            "ind_rel_ret_5d": (ret_5d - ind_m5).astype("float32"),
            "ind_rel_ret_20d": (ret_20d - ind_m20).astype("float32"),
            "ind_mom_5d": ind_m5.astype("float32"),
            "ind_mom_20d": ind_m20.astype("float32"),
            "ind_mom_60d": ind_m60.astype("float32"),
        },
        index=ret_1d.index,
    )


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Build CSI 300 V3 Intraday-Proxy Extra Features")
    parser.add_argument(
        "--vwap-scale",
        choices=["adj", "raw_qlib"],
        default="adj",
        help="Align Qlib $vwap onto adjusted OHLC scale ('adj', default) or preserve raw Qlib $vwap ('raw_qlib').",
    )
    args = parser.parse_args()

    t_start = time.time()
    print("[init] Loading V2 dataset index & metadata columns (read-only)...")
    import pyarrow.parquet as pq

    v2_avail = set(pq.read_schema(V2_DATASET_PATH).names)
    v2_cols = [c for c in ["industry", "log_circ_mv", "raw_close", "y_1d", "y_1d_open", "y_1d_neut"] if c in v2_avail]
    v2_sub = pd.read_parquet(V2_DATASET_PATH, columns=v2_cols)
    target_idx = v2_sub.index
    assert target_idx.names == ["datetime", "instrument"]
    inst_codes = sorted(target_idx.get_level_values("instrument").unique().tolist())
    y1d_open_cov = float(v2_sub["y_1d_open"].notna().mean() * 100.0)
    print(
        f"[init] V2 target index: {len(target_idx):,} rows, {len(inst_codes)} stocks, "
        f"V2 y_1d_open coverage={y1d_open_cov:.2f}%"
    )

    print("[qlib] Loading continuous OHLCV + VWAP + 3d forward labels (kernels=1)...")
    qlib.init(provider_uri=str(QLIB_CSI300_DIR), region=REG_CN, kernels=1)
    cal_all = pd.DatetimeIndex(D.calendar(freq="day"))
    cal_ext = cal_all[(cal_all >= pd.Timestamp("2014-09-01")) & (cal_all <= pd.Timestamp(END_DATE))]
    cal_out = cal_all[(cal_all >= pd.Timestamp(START_DATE)) & (cal_all <= pd.Timestamp(END_DATE))]

    q_exprs = [
        ("open", "$open"),
        ("high", "$high"),
        ("low", "$low"),
        ("close", "$close"),
        ("vwap", "$vwap"),
        ("volume", "$volume"),
        ("y_3d", "Ref($close, -4) / Ref($close, -1) - 1"),
        ("y_3d_open", "Ref($open, -4) / Ref($open, -1) - 1"),
    ]
    q_df = D.features(inst_codes, [e for _, e in q_exprs], start_time="2014-09-01", end_time=LABEL_FETCH_END)
    q_df.columns = [n for n, _ in q_exprs]
    q_df = q_df.swaplevel("instrument", "datetime").sort_index()

    def _to_panel(col: str) -> pd.DataFrame:
        return q_df[col].unstack(level="instrument").reindex(index=cal_ext, columns=inst_codes).astype("float32")

    open_p = _to_panel("open")
    high_p = _to_panel("high")
    low_p = _to_panel("low")
    close_p = _to_panel("close")
    vwap_p = _to_panel("vwap")
    vol_p = _to_panel("volume")

    if args.vwap_scale == "adj":
        raw_close_p = (
            v2_sub["raw_close"].unstack(level="instrument").reindex(index=cal_ext, columns=inst_codes).astype("float32")
            if "raw_close" in v2_sub.columns
            else None
        )
        vwap_p = align_vwap_to_adj_ohlc(vwap_p, open_p, high_p, low_p, close_p, raw_close=raw_close_p)

    print("[features] Computing strictly causal (<= T) overnight/intraday & microstructure proxy panels...")
    prev_close = close_p.shift(1)
    overnight_1d = (open_p / prev_close - 1.0).replace([np.inf, -np.inf], np.nan)
    intraday_1d = (close_p / open_p - 1.0).replace([np.inf, -np.inf], np.nan)
    ret_1d = close_p.pct_change(1).replace([np.inf, -np.inf], np.nan)
    ret_5d = close_p.pct_change(5).replace([np.inf, -np.inf], np.nan)
    ret_20d = close_p.pct_change(20).replace([np.inf, -np.inf], np.nan)
    ret_60d = close_p.pct_change(60).replace([np.inf, -np.inf], np.nan)

    # 1) Overnight vs Intraday decomposition
    overnight_ret_5d = overnight_1d.rolling(5, min_periods=2).sum()
    overnight_ret_20d = overnight_1d.rolling(20, min_periods=5).sum()
    intraday_ret_5d = intraday_1d.rolling(5, min_periods=2).sum()
    intraday_ret_20d = intraday_1d.rolling(20, min_periods=5).sum()
    overnight_minus_intraday_5d = overnight_ret_5d - intraday_ret_5d
    overnight_minus_intraday_20d = overnight_ret_20d - intraday_ret_20d

    # 2) Intraday-proxy microstructure features (100% 2015-2026 coverage)
    close_vs_vwap_1d = ((close_p - vwap_p) / (vwap_p + 1e-8)).replace([np.inf, -np.inf], np.nan)
    close_vs_vwap_5d = close_vs_vwap_1d.rolling(5, min_periods=2).mean()
    close_vs_vwap_20d = close_vs_vwap_1d.rolling(20, min_periods=5).mean()

    vwap_vs_open_1d = ((vwap_p - open_p) / (open_p + 1e-8)).replace([np.inf, -np.inf], np.nan)
    vwap_vs_open_5d = vwap_vs_open_1d.rolling(5, min_periods=2).mean()

    hl_range = (high_p - low_p).clip(lower=0.0)
    close_pos_1d = ((close_p - low_p) / (hl_range + 1e-8)).clip(0.0, 1.0)
    close_pos_in_range_5d = close_pos_1d.rolling(5, min_periods=2).mean()
    close_pos_in_range_20d = close_pos_1d.rolling(20, min_periods=5).mean()

    # Parkinson & Garman-Klass range-based intraday volatility estimators
    log_hl = np.log((high_p / low_p.where(low_p > 0)).clip(lower=1.0))
    log_co = np.log((close_p / open_p.where(open_p > 0)).clip(lower=1e-4))
    parkinson_var = (log_hl ** 2) / (4.0 * np.log(2.0))
    gk_var = (0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)).clip(lower=0.0)
    parkinson_vol_20d = np.sqrt(parkinson_var.rolling(20, min_periods=5).mean())
    garman_klass_vol_20d = np.sqrt(gk_var.rolling(20, min_periods=5).mean())

    # Upside vs downside semivariance ratio
    up_sq = ret_1d.clip(lower=0.0) ** 2
    dn_sq = ret_1d.clip(upper=0.0) ** 2
    up_down_vol_ratio_20d = np.log(
        (up_sq.rolling(20, min_periods=5).sum() + 1e-8)
        / (dn_sq.rolling(20, min_periods=5).sum() + 1e-8)
    )

    # Smart money daily flow: volume-intensity weighted intraday return
    rel_vol_20 = vol_p / (vol_p.rolling(20, min_periods=5).mean() + 1e-8)
    smart_1d = intraday_1d * rel_vol_20.clip(upper=10.0)
    smart_money_daily_5d = smart_1d.rolling(5, min_periods=2).mean()
    smart_money_daily_20d = smart_1d.rolling(20, min_periods=5).mean()

    hl_pct = hl_range / (close_p + 1e-8)
    high_low_vol_ratio_5_20 = hl_pct.rolling(5, min_periods=2).mean() / (hl_pct.rolling(20, min_periods=5).mean() + 1e-6)

    # 3) Market-relative, Beta & Idiosyncratic Vol vs CSI 300 (SH000300)
    bm_ext = D.features(["SH000300"], ["$close"], start_time="2014-09-01", end_time=END_DATE)
    bm_close = bm_ext.xs("SH000300", level="instrument")["$close"].reindex(cal_ext)
    bm_ret_1d = bm_close.pct_change(1)
    bm_ret_5d = bm_close.pct_change(5)
    bm_ret_20d = bm_close.pct_change(20)

    mkt_rel_ret_5d = ret_5d.sub(bm_ret_5d, axis=0)
    mkt_rel_ret_20d = ret_20d.sub(bm_ret_20d, axis=0)

    # Rolling 60d Beta
    m60_mean = bm_ret_1d.rolling(60, min_periods=20).mean()
    m60_var = bm_ret_1d.rolling(60, min_periods=20).var(ddof=0)
    s60_mean = ret_1d.rolling(60, min_periods=20).mean()
    sm60_mean = ret_1d.mul(bm_ret_1d, axis=0).rolling(60, min_periods=20).mean()
    cov60 = sm60_mean - s60_mean.mul(m60_mean, axis=0)
    beta_60d = cov60.div(m60_var.replace(0.0, np.nan), axis=0).clip(-3.0, 5.0)

    # Rolling 20d Idiosyncratic Vol
    m20_mean = bm_ret_1d.rolling(20, min_periods=10).mean()
    m20_var = bm_ret_1d.rolling(20, min_periods=10).var(ddof=0)
    s20_mean = ret_1d.rolling(20, min_periods=10).mean()
    s20_var = ret_1d.rolling(20, min_periods=10).var(ddof=0)
    sm20_mean = ret_1d.mul(bm_ret_1d, axis=0).rolling(20, min_periods=10).mean()
    cov20 = sm20_mean - s20_mean.mul(m20_mean, axis=0)
    idio_var = (s20_var - (cov20 ** 2).div(m20_var.replace(0.0, np.nan), axis=0)).clip(lower=0.0)
    idiosync_vol_20d = np.sqrt(idio_var)

    # Assemble DataFrame aligned strictly to V2 824,627 index
    print("[assemble] Aligning 29 V3 features & 5 labels to V2 exact index...")
    out = pd.DataFrame(index=target_idx)

    def _extract(p: pd.DataFrame) -> pd.Series:
        s = p.loc[cal_out].stack(future_stack=True)
        s.index.names = ["datetime", "instrument"]
        return s.reindex(target_idx)

    panel_map = {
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
    for col, pnl in panel_map.items():
        out[col] = _extract(pnl).astype("float32")

    # Same-day same-industry relative returns & industry momentum (strictly per day-T PIT industry!)
    tmp_r1 = _extract(ret_1d).astype("float32")
    tmp_r5 = _extract(ret_5d).astype("float32")
    tmp_r20 = _extract(ret_20d).astype("float32")
    tmp_r60 = _extract(ret_60d).astype("float32")
    sec_df = compute_pit_sector_features(tmp_r1, tmp_r5, tmp_r20, tmp_r60, v2_sub["industry"])
    for sec_col in sec_df.columns:
        out[sec_col] = sec_df[sec_col]

    # 4) Short-horizon raw, execution-aligned & soft-neutralized labels
    print("[labels] Computing y_3d, y_3d_open, y_3d_neut, y_1d_soft, y_3d_soft...")
    out["y_3d"] = q_df["y_3d"].reindex(target_idx).replace([np.inf, -np.inf], np.nan).astype("float32")
    out["y_3d_open"] = q_df["y_3d_open"].reindex(target_idx).replace([np.inf, -np.inf], np.nan).astype("float32")

    neut_input = pd.DataFrame({
        "y_1d": v2_sub["y_1d"],
        "y_3d": out["y_3d"],
        "log_circ_mv": v2_sub["log_circ_mv"],
        "industry": v2_sub["industry"],
    }, index=target_idx)

    y3_neut, y3_soft = ols_neutralize_and_soft(neut_input, "y_3d")
    y1_neut_chk, y1_soft = ols_neutralize_and_soft(neut_input, "y_1d")

    both_valid = y1_neut_chk.notna() & v2_sub["y_1d_neut"].notna()
    max_y1n_diff = float((y1_neut_chk[both_valid] - v2_sub.loc[both_valid, "y_1d_neut"]).abs().max())
    assert max_y1n_diff < 1e-5, f"y_1d_neut mismatch vs V2: {max_y1n_diff}"

    out["y_3d_neut"] = y3_neut
    out["y_1d_soft"] = y1_soft
    out["y_3d_soft"] = y3_soft

    for col in V3_FEATURE_COLS + V3_LABEL_COLS:
        out[col] = out[col].replace([np.inf, -np.inf], np.nan).astype("float32")
    out = out[V3_FEATURE_COLS + V3_LABEL_COLS].sort_index()
    assert out.index.equals(target_idx), "Index mismatch vs csi300_v2_dataset.parquet!"

    # Yearly coverage & causality IC sanity check
    yrs = out.index.get_level_values("datetime").year
    yearly_coverage: dict[str, dict[str, float]] = {}
    for yr in sorted(yrs.unique()):
        sub = out[yrs == yr]
        yearly_coverage[str(int(yr))] = {
            "overnight_intraday": round(float(sub[OVERNIGHT_INTRADAY_FEATURES].notna().mean().mean() * 100.0), 2),
            "microstructure_proxy": round(float(sub[MICROSTRUCTURE_PROXY_FEATURES].notna().mean().mean() * 100.0), 2),
            "sector_market": round(float(sub[SECTOR_MARKET_FEATURES].notna().mean().mean() * 100.0), 2),
            "v3_labels": round(float(sub[V3_LABEL_COLS].notna().mean().mean() * 100.0), 2),
        }

    sub_20 = out.loc["2020-01-01":]
    y1_20 = v2_sub.loc[sub_20.index, "y_1d"]
    ic_check: dict[str, float] = {}
    for c in [
        "overnight_ret_5d",
        "intraday_ret_5d",
        "overnight_minus_intraday_5d",
        "close_vs_vwap_5d",
        "vwap_vs_open_1d",
        "parkinson_vol_20d",
        "ind_rel_ret_5d",
        "ind_mom_20d",
        "idiosync_vol_20d",
    ]:
        tmp = pd.DataFrame({"f": sub_20[c], "y": y1_20}).dropna()
        ic = float(
            tmp.groupby(level="datetime")
            .apply(lambda g: g["f"].corr(g["y"], method="spearman") if len(g) > 30 else np.nan)
            .mean()
        )
        ic_check[c] = round(ic, 5)

    _atomic_to_parquet(out, OUT_PARQUET)

    meta = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "extra_features_path": str(OUT_PARQUET),
        "aligned_to_v2_dataset": str(V2_DATASET_PATH),
        "date_range": [
            str(out.index.get_level_values("datetime").min().date()),
            str(out.index.get_level_values("datetime").max().date()),
        ],
        "rows": int(len(out)),
        "cols": int(out.shape[1]),
        "runtime_seconds": round(time.time() - t_start, 1),
        "schema": {
            "index": ["datetime", "instrument"],
            "feature_cols": V3_FEATURE_COLS,
            "feature_count": len(V3_FEATURE_COLS),
            "feature_groups": {
                "overnight_intraday": OVERNIGHT_INTRADAY_FEATURES,
                "microstructure_proxy": MICROSTRUCTURE_PROXY_FEATURES,
                "sector_market": SECTOR_MARKET_FEATURES,
            },
            "label_cols": V3_LABEL_COLS,
            "v2_y_1d_open_verified_nonnull_pct": round(y1d_open_cov, 2),
        },
        "intraday_api_probe_note": (
            "BaoStock 30m history begins 2020-01-02 and triggered IP connection rate-limit (10001011) at 99/493 stocks; "
            "Tencent (320 bars) & EastMoney (160 bars) only provide 1-3 months; Sina 60m begins 2022-08. "
            "Therefore V3 uses 29 strictly-causal (day <= T) daily OHLCV+VWAP intraday-proxy, overnight/intraday "
            "decomposition, sector-relative, and idiosyncratic-vol features with 99.9%+ homogeneous coverage across all 12 years (2015-2026)."
        ),
        "yearly_coverage_pct": yearly_coverage,
        "audit_checks": {
            "exact_v2_index_match": True,
            "max_abs_diff_y1d_neut_vs_v2": round(max_y1n_diff, 8),
            "sanity_2020_2026_rank_ic_vs_y1d": ic_check,
        },
    }
    _atomic_write_text(OUT_META, json.dumps(meta, indent=2, ensure_ascii=False))

    print("\n" + "=" * 72)
    print(f"CSI 300 V3 Extra Features Build Complete in {time.time() - t_start:.1f}s")
    print(f"  Parquet : {OUT_PARQUET} -> shape={out.shape}, size={OUT_PARQUET.stat().st_size / 1e6:.1f} MB")
    print(f"  Meta    : {OUT_META}")
    print(f"  max|y1n_diff|={max_y1n_diff:.2e}")
    print(f"  2020-26 Sanity Rank IC vs y_1d: {ic_check}")
    print("  Yearly coverage % (OvIntra / MicroProxy / SectorMkt / V3_Labels):")
    for ys, cov in yearly_coverage.items():
        print(
            f"    {ys}: OvIntra={cov['overnight_intraday']:5.1f}% | Micro={cov['microstructure_proxy']:5.1f}% "
            f"| SecMkt={cov['sector_market']:5.1f}% | Labels={cov['v3_labels']:5.1f}%"
        )
    print("=" * 72)


if __name__ == "__main__":
    main()
