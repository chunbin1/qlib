"""CSI 300 V2 Steady Alpha — Dual-Track Portfolio Construction, Backtest & Regime Engine.

Strictly-causal daily A-share execution simulator (T-day close signal -> T+1 execution) supporting:
  - Baseline v1 (14-fold rolling Transformer + LightGBM from ~/.qlib/models/rolling_2020_2026)
  - V2 zero-lookahead ensembles (Equal Rank, Equal ZScore, Expanding-IS-only ICIR-weighted)
  - Track A (100% invested index enhancement):
      1) Top50 / Drop5 / hold5
      2) Top20 / Drop2 / hold5
      3) Weekly Top20 (rebalance every 5 trading days)
      4) CVXPY Industry-Neutral + Turnover-Penalized Optimizer (single cap <= 5%, industry active <= ±5%, λ frozen on 2020-2022 IS)
  - Track B (Absolute-return steady alpha = Track A alpha + causal macro regime overlay):
      1) Trend+Vol Light (MA60/MA120 trend × 20d realized vol scaling, target_vol=14%, exposure in [0, 1])
      2) Trend+Breadth Step (3-state discrete {1.0, 0.5, 0.0} from CSI300>MA60, >MA120, breadth>50%)
      3) Trend+Crash Guard (long-term trend + 20d crash/vol guard)
      Reported under BOTH cash_yield = 0.0% and cash_yield = 2.0%/yr.
  - Mandatory stress tests:
      - deal_price = close vs next_open
      - 1x cost (0bp slip) vs realistic 1x slip (+5bp one-way) vs 2x slip (+10bp one-way)
      - Whole-lot (100 股一手) simulation at 50万 and 100万 RMB capital.

Usage:
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 .venv/bin/python \\
        csi300_v2/backtest_dual_track.py --mode full
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import cvxpy as cp
import numpy as np
import pandas as pd
import scipy.sparse as sp

import qlib as _compiled_qlib  # noqa: F401

REPO_ROOT = Path(os.environ.get("QLIB_REPO_ROOT", str(Path(__file__).resolve().parent.parent)))
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
QLIB_DATA_DIR = Path(os.environ.get("QLIB_DATA_DIR", str(Path.home() / ".qlib" / "qlib_data" / "cn_data_csi300"))).expanduser()
V1_ROLLING_DIR = Path(os.environ.get("QLIB_V1_ROLLING_DIR", str(Path.home() / ".qlib" / "models" / "rolling_2020_2026"))).expanduser()
V2_CACHE_DIR = Path(os.environ.get("QLIB_V2_CACHE_DIR", str(Path.home() / ".qlib" / "csi300_v2_cache"))).expanduser()
OUTPUT_DIR = REPO_ROOT / "outputs" / "csi300_v2"

def resolve_latest_calendar_date(qlib_dir: Path = QLIB_DATA_DIR) -> str:
    cal_path = qlib_dir / "calendars" / "day.txt"
    if cal_path.is_file():
        lines = [d.strip() for d in cal_path.read_text(encoding="utf-8").splitlines() if d.strip()]
        if lines:
            return lines[-1]
    raise RuntimeError(f"Qlib calendar not found or empty: {cal_path}")


def build_eval_windows(end_date: str | None = None) -> list[tuple[str, str, str]]:
    eff_end = end_date or resolve_latest_calendar_date()
    end_year = int(eff_end[:4])
    windows: list[tuple[str, str, str]] = [
        (f"2020-{end_year}", "2020-01-02", eff_end),
        ("2020-2022", "2020-01-02", "2022-12-30"),
        (f"2023-{end_year}", "2023-01-03", eff_end),
    ]
    for yr in range(2020, end_year + 1):
        s_dt = "2020-01-02" if yr == 2020 else f"{yr}-01-01"
        e_dt = eff_end if yr == end_year else f"{yr}-12-31"
        windows.append((str(yr), s_dt, e_dt))
    return windows

IS_END_DATE = "2022-12-30"
OOS_START_DATE = "2023-01-03"
CHINEXT_20PCT_DATE = pd.Timestamp("2020-08-24")

NON_MODEL_COLS = {
    "fold",
    "fold_id",
    "fold_name",
    "y_1d",
    "y_5d",
    "y_10d",
    "y_1d_neut",
    "y_5d_neut",
    "date",
    "datetime",
    "instrument",
}


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExecutionConfig:
    start_date: str = "2020-01-02"
    end_date: str | None = None
    initial_cash: float = 100_000_000.0
    deal_price: Literal["close", "open"] = "close"
    open_cost: float = 0.00011
    close_cost: float = 0.00061
    min_cost: float = 0.0
    slippage_bps: float = 0.0
    lot_mode: Literal["none", "real_100"] = "none"
    lot_size: int = 100
    cash_yield_annual: float = 0.0
    forbid_all_limit: bool = False  # False: limit-up no buy, limit-down no sell
    risk_degree: float = 0.98


@dataclass(frozen=True)
class TopKConfig:
    topk: int = 50
    n_drop: int = 5
    hold_thresh: int = 5
    rebalance_period: int = 1
    exposure_deadband: float = 0.05


@dataclass(frozen=True)
class CVXPYConfig:
    max_weight: float = 0.05
    ind_active_cap: float = 0.05
    lam: float = 1.25
    gamma: float = 6.0
    rebalance_period: int = 1
    min_trade_weight: float = 0.0015
    slack_penalty: float = 10.0


@dataclass
class MarketData:
    dates: pd.DatetimeIndex
    date_to_idx: dict[pd.Timestamp, int]
    instruments: list[str]
    inst_to_idx: dict[str, int]
    open_px: np.ndarray        # (T, N) backward-adjusted open
    close_px: np.ndarray       # (T, N) backward-adjusted close
    raw_px: np.ndarray         # (T, N) unadjusted real RMB price (raw_close or vwap)
    volume: np.ndarray         # (T, N) volume
    prev_close: np.ndarray     # (T, N) previous valid close strictly before day t
    limit_thresh: np.ndarray   # (T, N) board-aware limit threshold (0.095 or 0.195)
    in_universe: np.ndarray    # (T, N) bool dynamic CSI 300 membership
    industry_id: np.ndarray    # (T, N) int32 industry id (-1 if missing)
    industry_names: list[str]
    circ_mv: np.ndarray        # (T, N) float64 free-float market cap (NaN if missing)
    bench_close: np.ndarray    # (T,) SH000300 close
    bench_ret: np.ndarray      # (T,) SH000300 daily close-to-close return
    bench_regime: pd.DataFrame # indexed by dates, strictly causal per-day features
    labels: dict[str, pd.Series] = field(default_factory=dict)
    raw_open: np.ndarray | None = None  # (T, N) unadjusted real RMB open price (optional)
    is_st: np.ndarray | None = None     # (T, N) bool PIT ST/*ST status (optional)


@dataclass
class SimulationResult:
    name: str
    daily: pd.DataFrame
    metrics_by_window: dict[str, dict[str, Any]]
    meta: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Cross-sectional signal utilities (strictly per-date, zero lookahead)
# ---------------------------------------------------------------------------


def cs_rank_pct(s: pd.Series) -> pd.Series:
    return s.groupby(level=0, group_keys=False).rank(pct=True)


def cs_zscore(s: pd.Series, clip: float = 3.0) -> pd.Series:
    def _z(x: pd.Series) -> pd.Series:
        std = x.std()
        if pd.isna(std) or std < 1e-12:
            return pd.Series(0.0, index=x.index)
        return ((x - x.mean()) / std).clip(-clip, clip)

    return s.groupby(level=0, group_keys=False).apply(_z)


def calc_daily_rank_ic(signal: pd.Series, label: pd.Series) -> pd.Series:
    df = pd.concat([signal.rename("s"), label.rename("y")], axis=1).dropna()
    if df.empty:
        return pd.Series(dtype=float)
    return df.groupby(level=0).apply(lambda g: g["s"].corr(g["y"], method="spearman") if len(g) >= 10 else np.nan).dropna()


def signal_series_to_matrix(signal: pd.Series, market: MarketData) -> np.ndarray:
    """Map a MultiIndex (datetime, instrument) score Series into a dense (T, N) float64 matrix."""
    mat = np.full((len(market.dates), len(market.instruments)), np.nan, dtype=np.float64)
    if signal.empty:
        return mat
    s = signal.dropna()
    dts = pd.DatetimeIndex(s.index.get_level_values(0))
    insts = s.index.get_level_values(1).astype(str)
    vals = s.to_numpy(dtype=np.float64)

    d_idx = np.array([market.date_to_idx.get(d, -1) for d in dts], dtype=np.int64)
    i_idx = np.array([market.inst_to_idx.get(c, -1) for c in insts], dtype=np.int64)
    valid = (d_idx >= 0) & (i_idx >= 0) & np.isfinite(vals)
    mat[d_idx[valid], i_idx[valid]] = vals[valid]
    return mat


def zscore_rows_inplace(mat: np.ndarray, clip: float = 3.0) -> np.ndarray:
    """Per-date cross-sectional z-score of a (T, N) signal matrix."""
    out = np.full_like(mat, np.nan)
    for t in range(mat.shape[0]):
        row = mat[t]
        mask = np.isfinite(row)
        if mask.sum() < 5:
            continue
        vals = row[mask]
        sd = float(np.std(vals, ddof=1))
        if sd < 1e-12:
            out[t, mask] = 0.0
        else:
            out[t, mask] = np.clip((vals - float(np.mean(vals))) / sd, -clip, clip)
    return out


# ---------------------------------------------------------------------------
# Market data loader (Qlib + optional V2 dataset & benchmark_regime)
# ---------------------------------------------------------------------------


MAIN_ST_5PCT_END_DATE = pd.Timestamp("2026-07-06")


def _board_limit_threshold(code: str, dt: pd.Timestamp, is_st: bool = False) -> float:
    from cn_data_hub.codes import daily_limit_ratio

    ratio = daily_limit_ratio(code, trade_date=dt, is_st=is_st)
    return 0.0 if ratio is None else max(0.0, float(ratio) - 0.005)


def build_limit_thresh_matrix(
    cal: pd.DatetimeIndex,
    instruments: list[str],
    is_st_mat: np.ndarray | None = None,
) -> np.ndarray:
    """Build board- and ST-aware limit threshold matrix ``(T, N)`` via canonical ``cn_data_hub.codes``."""
    from cn_data_hub.codes import board as hub_board

    T, N = len(cal), len(instruments)
    limit_thresh = np.full((T, N), 0.095, dtype=np.float64)
    pre_st_reform = np.asarray(cal < MAIN_ST_5PCT_END_DATE, dtype=bool)
    for j, code in enumerate(instruments):
        b = hub_board(code)
        if b == "star":
            limit_thresh[:, j] = 0.195
        elif b == "chinext":
            limit_thresh[cal >= CHINEXT_20PCT_DATE, j] = 0.195
        elif b == "bj":
            limit_thresh[:, j] = 0.295
        elif is_st_mat is not None and b in ("main_sh", "main_sz"):
            st_5pct_mask = is_st_mat[:, j].astype(bool) & pre_st_reform
            limit_thresh[st_5pct_mask, j] = 0.045
    return limit_thresh


def resolve_pit_is_st_matrix(
    cal: pd.DatetimeIndex,
    instruments: list[str],
    *,
    namechange_sources: Any = None,
    is_st_panel_path: Path | None = None,
    raw_open: pd.DataFrame | None = None,
    raw_high: pd.DataFrame | None = None,
    raw_low: pd.DataFrame | None = None,
    raw_close: pd.DataFrame | None = None,
    default_st_dir: Path | None = None,
) -> np.ndarray:
    """Resolve full-market PIT ``is_st`` matrix ``(T, N)`` with graceful fusion for uncovered codes.

    When disk ``st_snapshots`` only has ``sz_change_name.parquet`` (missing SSE ``namechange.parquet`` /
    ``sh_change_name.parquet``), uncovered codes (especially ``SH60*``) are fused with
    ``panels/is_st.parquet`` (if present) AND Main Board one-word ±5% pure-price fallback so SSE ST
    stocks never silently degrade to all-False.
    """
    from cn_data_hub.v2.silver import build_pit_st_panel_from_namechanges

    T, N = len(cal), len(instruments)
    if T == 0 or N == 0:
        return np.zeros((T, N), dtype=bool)

    if namechange_sources is not None:
        sources: list[Any] = (
            [namechange_sources]
            if isinstance(namechange_sources, (str, Path, pd.DataFrame))
            else list(namechange_sources)
        )
    else:
        st_dir = (
            Path(default_st_dir).expanduser()
            if default_st_dir is not None
            else Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache/st_snapshots").expanduser()
        )
        sources = [
            p
            for p in (
                st_dir / "namechange.parquet",
                st_dir / "sh_change_name.parquet",
                st_dir / "sz_change_name.parquet",
            )
            if p.is_file()
        ]

    has_ohlc = raw_close is not None and raw_high is not None and raw_low is not None
    st_df, covered = build_pit_st_panel_from_namechanges(
        cal,
        instruments,
        sources,
        raw_open=raw_open,
        raw_high=raw_high,
        raw_low=raw_low,
        raw_close=raw_close,
        enable_price_fallback=has_ohlc,
        return_covered_codes=True,
    )

    # Fuse panels/is_st.parquet ONLY for stocks NOT covered by namechange tables (e.g. SH60* when only sz_change_name exists)
    uncovered = [c for c in instruments if c not in covered]
    if uncovered:
        cand_st_panel = (
            Path(is_st_panel_path).expanduser()
            if is_st_panel_path is not None
            else Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache/panels/is_st.parquet").expanduser()
        )
        if cand_st_panel.is_file():
            raw_st_p = pd.read_parquet(cand_st_panel)
            raw_st_p.index = pd.to_datetime(raw_st_p.index).tz_localize(None)
            panel_sub = raw_st_p.reindex(index=cal, columns=uncovered).fillna(False).astype(bool)
            for c in uncovered:
                st_df[c] = st_df[c] | panel_sub[c]

    return st_df.reindex(index=cal, columns=instruments).fillna(False).to_numpy(dtype=bool)


def load_market_data(
    start_date: str = "2019-06-01",
    end_date: str | None = None,
    v2_dataset_path: Path | None = None,
    bench_regime_path: Path | None = None,
    namechange_sources: Any = None,
    is_st_panel_path: Path | None = None,
) -> MarketData:
    """Load dynamic CSI 300 prices, membership, benchmark, and optional V2 metadata."""
    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D

    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN, kernels=1)

    cal = pd.DatetimeIndex(D.calendar(start_time=start_date, end_time=end_date))
    date_to_idx = {ts: idx for idx, ts in enumerate(cal)}
    T = len(cal)

    # Read dynamic CSI 300 instruments file
    inst_file = QLIB_DATA_DIR / "instruments" / "csi300.txt"
    intervals: list[tuple[str, pd.Timestamp, pd.Timestamp]] = []
    inst_set: set[str] = set()
    for line in inst_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t")
        code, s_dt, e_dt = parts[0], pd.Timestamp(parts[1]), pd.Timestamp(parts[2])
        intervals.append((code, s_dt, e_dt))
        inst_set.add(code)
    instruments = sorted(inst_set)
    inst_to_idx = {c: idx for idx, c in enumerate(instruments)}
    N = len(instruments)

    in_universe = np.zeros((T, N), dtype=bool)
    for code, s_dt, e_dt in intervals:
        j = inst_to_idx[code]
        mask = (cal >= s_dt) & (cal <= e_dt)
        in_universe[mask, j] = True

    # Load Qlib OHLCV + VWAP + factor for all historical CSI 300 stocks (unfiltered by active interval so held stocks leaving CSI 300 can still be priced/sold!)
    feats = D.features(
        instruments,
        ["$open", "$high", "$low", "$close", "$vwap", "$volume", "$factor"],
        start_time=start_date,
        end_time=end_date,
    )
    feats = feats.swaplevel().sort_index()
    feats.index.names = ["datetime", "instrument"]

    open_px = np.full((T, N), np.nan, dtype=np.float64)
    high_px = np.full((T, N), np.nan, dtype=np.float64)
    low_px = np.full((T, N), np.nan, dtype=np.float64)
    close_px = np.full((T, N), np.nan, dtype=np.float64)
    vwap_px = np.full((T, N), np.nan, dtype=np.float64)
    raw_px = np.full((T, N), np.nan, dtype=np.float64)
    raw_open = np.full((T, N), np.nan, dtype=np.float64)
    volume = np.zeros((T, N), dtype=np.float64)

    f_dts = pd.DatetimeIndex(feats.index.get_level_values(0))
    f_insts = feats.index.get_level_values(1).astype(str)
    d_idx = np.array([date_to_idx.get(d, -1) for d in f_dts], dtype=np.int64)
    i_idx = np.array([inst_to_idx.get(c, -1) for c in f_insts], dtype=np.int64)
    ok = (d_idx >= 0) & (i_idx >= 0)

    open_px[d_idx[ok], i_idx[ok]] = feats["$open"].to_numpy(dtype=np.float64)[ok]
    high_px[d_idx[ok], i_idx[ok]] = feats["$high"].to_numpy(dtype=np.float64)[ok]
    low_px[d_idx[ok], i_idx[ok]] = feats["$low"].to_numpy(dtype=np.float64)[ok]
    close_px[d_idx[ok], i_idx[ok]] = feats["$close"].to_numpy(dtype=np.float64)[ok]
    vwap_px[d_idx[ok], i_idx[ok]] = feats["$vwap"].to_numpy(dtype=np.float64)[ok]
    vol_vals = feats["$volume"].to_numpy(dtype=np.float64)[ok]
    volume[d_idx[ok], i_idx[ok]] = np.where(np.isfinite(vol_vals), vol_vals, 0.0)
    factor_mat = np.full((T, N), np.nan, dtype=np.float64)
    if "$factor" in feats.columns:
        fac_vals = feats["$factor"].to_numpy(dtype=np.float64)[ok]
        factor_mat[d_idx[ok], i_idx[ok]] = np.where(np.isfinite(fac_vals) & (fac_vals > 0), fac_vals, 1.0)
    else:
        factor_mat[:] = 1.0
    safe_fac = np.where(np.isfinite(factor_mat) & (factor_mat > 0), factor_mat, 1.0)

    # Compute previous valid close strictly before day t
    prev_close = np.full((T, N), np.nan, dtype=np.float64)
    last_c = np.full(N, np.nan, dtype=np.float64)
    for t in range(T):
        prev_close[t] = last_c
        valid_c = np.isfinite(close_px[t]) & (close_px[t] > 0)
        last_c[valid_c] = close_px[t, valid_c]

    # Load PIT is_st matrix for Main Board 5% limit threshold (before 2026-07-06), fusing panels/is_st.parquet
    # and Main Board one-word ±5% price fallback using true unadjusted raw OHLC (adjusted / $factor)!
    is_st_mat = resolve_pit_is_st_matrix(
        cal,
        instruments,
        namechange_sources=namechange_sources,
        is_st_panel_path=is_st_panel_path,
        raw_open=pd.DataFrame(open_px / safe_fac, index=cal, columns=instruments),
        raw_high=pd.DataFrame(high_px / safe_fac, index=cal, columns=instruments),
        raw_low=pd.DataFrame(low_px / safe_fac, index=cal, columns=instruments),
        raw_close=pd.DataFrame(close_px / safe_fac, index=cal, columns=instruments),
    )

    # Board- and ST-aware limit threshold matrix (5% for Main Board ST before 2026-07-06)
    limit_thresh = build_limit_thresh_matrix(cal, instruments, is_st_mat=is_st_mat)

    # Benchmark SH000300
    b_df = D.features(["SH000300"], ["$close"], start_time="2019-01-01", end_time=end_date)
    b_df = b_df.droplevel("instrument").sort_index()
    b_close_full = b_df["$close"].astype(float)
    b_close_aligned = b_close_full.reindex(cal).ffill()
    bench_close = b_close_aligned.to_numpy(dtype=np.float64)
    bench_ret_full = b_close_full.pct_change().fillna(0.0)
    bench_ret = bench_ret_full.reindex(cal).fillna(0.0).to_numpy(dtype=np.float64)

    # Optional enrichment from V2 dataset (industry, log_circ_mv, raw_close, labels)
    industry_id = np.full((T, N), -1, dtype=np.int32)
    industry_names: list[str] = []
    circ_mv = np.full((T, N), np.nan, dtype=np.float64)
    labels: dict[str, pd.Series] = {}

    if v2_dataset_path is not None and v2_dataset_path.is_file():
        want_cols = ["industry", "log_circ_mv", "raw_close", "raw_open", "y_1d", "y_5d", "y_10d", "y_1d_neut", "y_5d_neut"]
        import pyarrow.parquet as pq

        avail_cols = set(pq.read_schema(v2_dataset_path).names)
        read_cols = [c for c in want_cols if c in avail_cols]
        v2_df = pd.read_parquet(v2_dataset_path, columns=read_cols)
        if not isinstance(v2_df.index, pd.MultiIndex):
            if {"datetime", "instrument"}.issubset(v2_df.columns):
                v2_df = v2_df.set_index(["datetime", "instrument"])
        v2_df.index = pd.MultiIndex.from_arrays(
            [
                pd.to_datetime(v2_df.index.get_level_values(0)),
                v2_df.index.get_level_values(1).astype(str),
            ],
            names=["datetime", "instrument"],
        )
        v2_df = v2_df.sort_index()

        v_dts = pd.DatetimeIndex(v2_df.index.get_level_values(0))
        v_insts = v2_df.index.get_level_values(1)
        vd = np.array([date_to_idx.get(d, -1) for d in v_dts], dtype=np.int64)
        vi = np.array([inst_to_idx.get(c, -1) for c in v_insts], dtype=np.int64)
        vok = (vd >= 0) & (vi >= 0)

        if "industry" in v2_df.columns:
            ind_s = v2_df["industry"].fillna("UNKNOWN").astype(str)
            uniq_inds = sorted(ind_s.unique().tolist())
            ind_map = {name: k for k, name in enumerate(uniq_inds)}
            industry_names = uniq_inds
            ind_codes = ind_s.map(ind_map).to_numpy(dtype=np.int32)
            industry_id[vd[vok], vi[vok]] = ind_codes[vok]
            # Forward-fill stock industry strictly from first valid observation onward (no backward-fill)
            for j in range(N):
                col = industry_id[:, j]
                valid_pos = np.where(col >= 0)[0]
                if len(valid_pos) > 0:
                    cur = col[valid_pos[0]]
                    for t in range(int(valid_pos[0]), T):
                        if col[t] >= 0:
                            cur = col[t]
                        else:
                            col[t] = cur

        if "log_circ_mv" in v2_df.columns:
            lcmv = v2_df["log_circ_mv"].to_numpy(dtype=np.float64)
            mv_vals = np.where(np.isfinite(lcmv), np.exp(np.clip(lcmv, -20.0, 40.0)), np.nan)
            circ_mv[vd[vok], vi[vok]] = mv_vals[vok]

        if "raw_close" in v2_df.columns:
            rc = v2_df["raw_close"].to_numpy(dtype=np.float64)
            good_rc = vok & np.isfinite(rc) & (rc > 0)
            raw_px[vd[good_rc], vi[good_rc]] = rc[good_rc]

        if "raw_open" in v2_df.columns:
            ro = v2_df["raw_open"].to_numpy(dtype=np.float64)
            good_ro = vok & np.isfinite(ro) & (ro > 0)
            raw_open[vd[good_ro], vi[good_ro]] = ro[good_ro]

        for lcol in ("y_1d", "y_5d", "y_10d", "y_1d_neut", "y_5d_neut"):
            if lcol in v2_df.columns:
                labels[lcol] = v2_df[lcol].astype(float)

    # Causally fill missing raw_px without being fooled by Qlib $vwap flipping to adjusted scale
    last_factor = np.full(N, np.nan, dtype=np.float64)
    for t in range(T):
        c_row = close_px[t]
        o_row = open_px[t]
        v_row = vwap_px[t]
        r_row = raw_px[t]
        has_r = np.isfinite(r_row) & (r_row > 0)
        has_c = np.isfinite(c_row) & (c_row > 0)
        # Update causal factor wherever raw_close from v2_dataset is available
        upd = has_r & has_c
        last_factor[upd] = c_row[upd] / r_row[upd]
        # Fill missing raw_px
        miss = (~has_r) & has_c
        if np.any(miss):
            miss_idxs = np.where(miss)[0]
            for j in miss_idxs:
                v = v_row[j]
                c = c_row[j]
                o = o_row[j] if (np.isfinite(o_row[j]) and o_row[j] > 0) else c
                lo_b = 0.5 * min(o, c)
                hi_b = 2.0 * max(o, c)
                # Only treat $vwap as unadjusted if it lies clearly outside [0.5*min(o,c), 2.0*max(o,c)]
                if np.isfinite(v) and v > 0 and (v < lo_b or v > hi_b):
                    r_row[j] = v
                    last_factor[j] = c / v
                elif np.isfinite(last_factor[j]) and last_factor[j] > 0:
                    r_row[j] = c / last_factor[j]
                elif np.isfinite(v) and v > 0:
                    r_row[j] = v
                    last_factor[j] = c / v
                else:
                    r_row[j] = c
                    last_factor[j] = 1.0

    # Fallback labels from Qlib if V2 dataset not present
    if "y_1d" not in labels:
        close_df = pd.DataFrame(close_px, index=cal, columns=instruments)
        y1 = (close_df.shift(-2) / close_df.shift(-1) - 1.0).stack()
        y1.index.names = ["datetime", "instrument"]
        labels["y_1d"] = y1
    if "y_5d" not in labels:
        close_df = pd.DataFrame(close_px, index=cal, columns=instruments)
        y5 = (close_df.shift(-6) / close_df.shift(-1) - 1.0).stack()
        y5.index.names = ["datetime", "instrument"]
        labels["y_5d"] = y5

    # Build/load strictly-causal benchmark regime DataFrame
    bench_regime = _build_causal_benchmark_regime(
        cal=cal,
        b_close_full=b_close_full,
        close_px=close_px,
        in_universe=in_universe,
        bench_regime_path=bench_regime_path,
    )

    return MarketData(
        dates=cal,
        date_to_idx=date_to_idx,
        instruments=instruments,
        inst_to_idx=inst_to_idx,
        open_px=open_px,
        close_px=close_px,
        raw_px=raw_px,
        volume=volume,
        prev_close=prev_close,
        limit_thresh=limit_thresh,
        in_universe=in_universe,
        industry_id=industry_id,
        industry_names=industry_names,
        circ_mv=circ_mv,
        bench_close=bench_close,
        bench_ret=bench_ret,
        bench_regime=bench_regime,
        labels=labels,
        raw_open=raw_open,
        is_st=is_st_mat,
    )


def _build_causal_benchmark_regime(
    cal: pd.DatetimeIndex,
    b_close_full: pd.Series,
    close_px: np.ndarray,
    in_universe: np.ndarray,
    bench_regime_path: Path | None,
) -> pd.DataFrame:
    """Compute strictly-causal daily benchmark regime features (row t uses data <= t close ONLY)."""
    ret_full = b_close_full.pct_change()
    df = pd.DataFrame(index=b_close_full.index)
    df["bench_close"] = b_close_full
    df["bench_ret"] = ret_full.fillna(0.0)
    df["ma20"] = b_close_full.rolling(20, min_periods=20).mean()
    df["ma60"] = b_close_full.rolling(60, min_periods=60).mean()
    df["ma120"] = b_close_full.rolling(120, min_periods=120).mean()
    df["ma200"] = b_close_full.rolling(200, min_periods=120).mean()
    df["vol20"] = ret_full.rolling(20, min_periods=20).std() * math.sqrt(252.0)
    df["vol60"] = ret_full.rolling(60, min_periods=60).std() * math.sqrt(252.0)

    df = df.reindex(cal).ffill()

    # Compute strictly-causal CSI 300 constituent breadth (% constituents > MA60)
    close_df = pd.DataFrame(close_px, index=cal)
    ma60_df = close_df.rolling(60, min_periods=40).mean()
    above_ma60 = (close_df > ma60_df).to_numpy()
    valid_ma60 = np.isfinite(close_px) & np.isfinite(ma60_df.to_numpy()) & in_universe
    denom = valid_ma60.sum(axis=1)
    numer = (above_ma60 & valid_ma60).sum(axis=1)
    breadth_ma60 = np.where(denom > 0, numer / np.maximum(denom, 1), np.nan)
    df["breadth_ma60"] = breadth_ma60

    # If benchmark_regime.parquet exists, verify / fill any missing breadth_ma60 column if named similarly
    if bench_regime_path is not None and bench_regime_path.is_file():
        ext = pd.read_parquet(bench_regime_path)
        if not isinstance(ext.index, pd.DatetimeIndex):
            for c in ("datetime", "date"):
                if c in ext.columns:
                    ext = ext.set_index(pd.to_datetime(ext[c]))
                    break
        ext = ext.sort_index().reindex(cal)
        for cand in ("breadth_above_ma60", "breadth_ma60", "pct_above_ma60", "breadth_60"):
            if cand in ext.columns:
                ext_s = ext[cand].astype(float)
                df["breadth_ma60"] = ext_s.fillna(df["breadth_ma60"])
                break

    df["breadth_ma60"] = df["breadth_ma60"].ffill().fillna(0.5)
    return df


# ---------------------------------------------------------------------------
# Track B: Strictly-Causal Academic Regime Overlays (zero OOS parameter tuning)
# ---------------------------------------------------------------------------


def compute_regime_exposures(bench_regime: pd.DataFrame) -> dict[str, tuple[np.ndarray, dict[str, Any]]]:
    """Compute strictly-causal T-day target exposures from T-day close market state.

    IMPORTANT: Returned array `exp[t]` uses ONLY information available at day `t` close.
    The simulator MUST read `exp[t - 1]` when sizing trades on day `t`!
    """
    close = bench_regime["bench_close"].to_numpy(dtype=np.float64)
    ma60 = bench_regime["ma60"].to_numpy(dtype=np.float64)
    ma120 = bench_regime["ma120"].to_numpy(dtype=np.float64)
    vol20 = bench_regime["vol20"].to_numpy(dtype=np.float64)
    breadth60 = bench_regime["breadth_ma60"].to_numpy(dtype=np.float64)

    above_60 = close > ma60
    above_120 = close > ma120
    breadth_bull = breadth60 >= 0.50

    # 1) Trend+Vol Light (textbook MA60/MA120 trend × 20d realized vol scaling, target_vol=14%)
    target_vol = 0.14
    trend_mult = np.where(above_60 & above_120, 1.0, np.where(above_60 | above_120, 0.5, 0.0))
    safe_vol = np.where(np.isfinite(vol20) & (vol20 > 1e-4), vol20, target_vol)
    vol_mult = np.clip(target_vol / safe_vol, 0.0, 1.0)
    exp_trend_vol = np.clip(trend_mult * vol_mult, 0.0, 1.0)
    # Handle warmup NaNs conservatively (1.0)
    warmup = ~(np.isfinite(ma60) & np.isfinite(ma120))
    exp_trend_vol[warmup] = 1.0

    # 2) Trend+Breadth Step: discrete {1.0, 0.5, 0.0}
    #    3 bull indicators: CSI300>MA60, CSI300>MA120, %constituents>MA60 >= 50%
    score = above_60.astype(int) + above_120.astype(int) + breadth_bull.astype(int)
    exp_step = np.where(score == 3, 1.0, np.where(score >= 1, 0.5, 0.0))
    exp_step[warmup] = 1.0

    # 3) Trend+Crash Guard (textbook vol-aware trend guard: keeps alpha in calm drifts, 0.0 in high-vol crashes)
    #    - Above both MA60 & MA120: vol-scaled [0.5, 1.0] with target_vol=15%
    #    - Mixed (above one of MA60/MA120): 0.65 * vol_mult_floor
    #    - Below both MA60 & MA120: 0.35 if calm (vol20 <= 20%), else 0.0 (panic crash -> full cash)
    vol_mult_15 = np.clip(0.15 / safe_vol, 0.50, 1.0)
    high_vol = safe_vol > 0.20
    exp_crash_guard = np.where(
        above_60 & above_120,
        vol_mult_15,
        np.where(
            above_60 | above_120,
            0.65 * vol_mult_15,
            np.where(high_vol, 0.0, 0.35),
        ),
    )
    exp_crash_guard[warmup] = 1.0

    return {
        "trend_vol_light": (
            exp_trend_vol,
            {
                "rule": "trend_mult(MA60,MA120) * clip(0.14 / vol20, 0, 1)",
                "target_vol": target_vol,
                "tuned_on_oos": False,
                "parameter_origin": "textbook_fixed",
            },
        ),
        "trend_breadth_step": (
            exp_step,
            {
                "rule": "3-state {1.0, 0.5, 0.0} from (CSI300>MA60) + (CSI300>MA120) + (breadth_ma60>=0.50)",
                "states": [1.0, 0.5, 0.0],
                "tuned_on_oos": False,
                "parameter_origin": "textbook_fixed",
            },
        ),
        "trend_crash_guard": (
            exp_crash_guard,
            {
                "rule": "Bull(>MA60&120): clip(0.15/vol20,0.5,1.0); Mixed: 0.65*vol_mult; Bear(<MA60&120): 0.35 if vol20<=20% else 0.0",
                "target_vol": 0.15,
                "crash_vol_threshold": 0.20,
                "calm_bear_floor": 0.35,
                "tuned_on_oos": False,
                "parameter_origin": "textbook_fixed",
            },
        ),
    }


# ---------------------------------------------------------------------------
# CVXPY Industry-Neutral + Turnover-Penalized Optimizer
# ---------------------------------------------------------------------------


class _CVXPYSolverCache:
    """Fast per-day CVXPY QP solver for industry-neutral turnover-penalized weights."""

    def __init__(self, cfg: CVXPYConfig):
        self.cfg = cfg

    def solve_day(
        self,
        alpha: np.ndarray,          # (N_act,) z-scored alpha on active universe + held stocks
        w_prev: np.ndarray,         # (N_act,) current pre-trade weights
        ind_ids: np.ndarray,        # (N_act,) integer industry IDs (0..K-1)
        bench_ind_w: np.ndarray,    # (K,) CSI 300 benchmark industry weights
        can_buy: np.ndarray,        # (N_act,) bool
        can_sell: np.ndarray,       # (N_act,) bool (already incorporates T+1 lock)
        in_univ: np.ndarray,        # (N_act,) bool (stocks outside signal cannot be bought)
        target_exp: float,          # target total equity exposure in [0, 1]
    ) -> np.ndarray:
        n = len(alpha)
        k = len(bench_ind_w)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        alpha = np.nan_to_num(np.asarray(alpha, dtype=np.float64), nan=-3.0, posinf=3.0, neginf=-3.0)

        # Lower and upper bounds respecting tradability & single-stock cap
        lb = np.where(can_sell, 0.0, w_prev)
        ub = np.where(can_buy & in_univ, np.maximum(self.cfg.max_weight, w_prev), w_prev)
        # Enforce upper cap on tradable buys when w_prev > max_weight and stock can be sold
        ub = np.where(can_buy & in_univ & can_sell, self.cfg.max_weight, ub)
        # Ensure numerical feasibility lb <= ub
        ub = np.maximum(ub, lb)

        # Target sum feasibility clamp (e.g., if locked limit-down holdings exceed target_exp)
        min_sum = float(lb.sum())
        max_sum = float(ub.sum())
        eff_target = float(np.clip(target_exp, min_sum, max_sum))

        if eff_target <= 1e-6:
            return lb.copy()

        # Build sparse K x N industry membership matrix
        valid_ind = (ind_ids >= 0) & (ind_ids < k)
        rows_sp = ind_ids[valid_ind]
        cols_sp = np.where(valid_ind)[0]
        M = sp.csc_matrix((np.ones(len(rows_sp), dtype=np.float64), (rows_sp, cols_sp)), shape=(k, n))

        w = cp.Variable(n)
        slack = cp.Variable(k, nonneg=True)
        ind_target = eff_target * bench_ind_w

        obj = cp.Maximize(
            alpha @ w
            - self.cfg.lam * cp.norm1(w - w_prev)
            - 0.5 * self.cfg.gamma * cp.sum_squares(w)
            - self.cfg.slack_penalty * cp.sum(slack)
        )
        cons = [
            cp.sum(w) == eff_target,
            w >= lb,
            w <= ub,
            M @ w - ind_target <= self.cfg.ind_active_cap + slack,
            M @ w - ind_target >= -self.cfg.ind_active_cap - slack,
        ]
        prob = cp.Problem(obj, cons)
        solved = False
        for solver in (cp.CLARABEL, cp.OSQP, cp.SCS):
            try:
                prob.solve(solver=solver, warm_start=False)
                if w.value is not None and prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                    solved = True
                    break
            except Exception:
                continue

        if not solved or w.value is None:
            return np.clip(w_prev, lb, ub)

        w_opt = np.clip(np.asarray(w.value, dtype=np.float64), lb, ub)
        # Clean tiny numerical dust (< 1e-4) only on tradable stocks
        dust = (w_opt < 1e-4) & can_sell & (lb <= 1e-9)
        w_opt[dust] = 0.0
        s = float(w_opt.sum())
        if s > 1e-9 and abs(s - eff_target) > 1e-5:
            # Rescale only unlocked/uncapped weights (lb < w_opt < ub) to preserve bounds
            free = (w_opt > lb + 1e-9) & (w_opt < ub - 1e-9)
            free_sum = float(w_opt[free].sum())
            fixed_sum = s - free_sum
            rem_target = eff_target - fixed_sum
            if free.any() and free_sum > 1e-9 and rem_target > 0.0:
                w_opt[free] = np.clip(w_opt[free] * (rem_target / free_sum), lb[free], ub[free])
            else:
                w_opt = np.clip(w_opt * (eff_target / s), lb, ub)
        return w_opt


# ---------------------------------------------------------------------------
# Strictly-Causal Daily Execution Simulator
# ---------------------------------------------------------------------------


def _rank_indices(indices: list[int], scores: np.ndarray, instruments: list[str]) -> list[int]:
    """Sort stock indices by score descending (NaN last), tie-breaking deterministically by ticker."""
    return sorted(
        indices,
        key=lambda j: (0, -float(scores[j]), instruments[j]) if np.isfinite(scores[j]) else (1, 0.0, instruments[j]),
    )


def _round_lot_buy(
    budget: float,
    fill_px: float,
    adj_close: float,
    raw_px: float,
    open_cost: float,
    min_cost: float,
    lot_mode: str,
    lot_size: int,
    *,
    code: str = "",
) -> tuple[float, float]:
    """Compute affordable adjusted share quantity and fee under lot_mode (STAR 200+1sh; others 100sh lots)."""
    if budget <= 0 or fill_px <= 0:
        return 0.0, 0.0

    if lot_mode == "none":
        qty = (budget / (fill_px * (1.0 + open_cost))) * (1.0 - 1e-12)
        if qty <= 1e-12:
            return 0.0, 0.0
        fee = max(min_cost, qty * fill_px * open_cost)
        if qty * fill_px + fee > budget:
            qty = max(0.0, (budget - min_cost) / fill_px) * (1.0 - 1e-12)
            fee = max(min_cost, qty * fill_px * open_cost) if qty > 1e-12 else 0.0
        if qty <= 1e-12 or qty * fill_px + fee > budget + 1e-9:
            return 0.0, 0.0
        return qty, fee

    if not (np.isfinite(raw_px) and raw_px > 0 and np.isfinite(adj_close) and adj_close > 0):
        return 0.0, 0.0
    eff_factor = adj_close / raw_px
    from cn_data_hub.codes import is_star as _is_star

    if code and _is_star(code):
        # STAR Market 200+1 rule: minimum 200 raw shares, step 1 raw share
        share_adj_qty = 1.0 / eff_factor
        share_cost = share_adj_qty * fill_px
        if share_cost <= 0:
            return 0.0, 0.0
        max_raw_sh = int(math.floor(budget / (share_cost * (1.0 + open_cost)) + 1e-12))
        while max_raw_sh >= 200:
            qty = max_raw_sh * share_adj_qty
            fee = max(min_cost, qty * fill_px * open_cost)
            if qty * fill_px + fee <= budget + 1e-9:
                return qty, fee
            max_raw_sh -= 1
        return 0.0, 0.0

    # Real 100-share lot using unadjusted RMB price
    lot_adj_qty = float(lot_size) / eff_factor
    lot_cost = lot_adj_qty * fill_px
    if lot_cost <= 0:
        return 0.0, 0.0
    max_lots = int(math.floor(budget / (lot_cost * (1.0 + open_cost)) + 1e-12))
    while max_lots > 0:
        qty = max_lots * lot_adj_qty
        fee = max(min_cost, qty * fill_px * open_cost)
        if qty * fill_px + fee <= budget + 1e-9:
            return qty, fee
        max_lots -= 1
    return 0.0, 0.0


def _round_lot_sell(
    desired_qty: float,
    cur_qty: float,
    adj_close: float,
    raw_px: float,
    lot_mode: str,
    lot_size: int,
    sell_all: bool = False,
    *,
    code: str = "",
) -> float:
    """Compute valid sell quantity under A-share rules (STAR 200+1 or full odd-lot; others 100sh or full)."""
    if cur_qty <= 1e-12:
        return 0.0
    if sell_all or desired_qty >= cur_qty * (1.0 - 1e-9):
        return cur_qty
    if lot_mode == "none":
        return float(min(cur_qty, max(0.0, desired_qty)))
    if not (np.isfinite(raw_px) and raw_px > 0 and np.isfinite(adj_close) and adj_close > 0):
        return float(min(cur_qty, max(0.0, desired_qty)))
    eff_factor = adj_close / raw_px
    from cn_data_hub.codes import is_star as _is_star

    if code and _is_star(code):
        share_adj_qty = 1.0 / eff_factor
        cur_raw = cur_qty / share_adj_qty
        if cur_raw < 200.0 - 1e-6:
            return cur_qty
        raw_sell = int(math.floor(desired_qty / share_adj_qty + 1e-12))
        if raw_sell <= 0:
            return 0.0
        qty = min(cur_qty, raw_sell * share_adj_qty)
        if cur_raw - raw_sell < 200.0 - 1e-6:
            return cur_qty
        return qty

    lot_adj_qty = float(lot_size) / eff_factor
    lots = int(math.floor(desired_qty / lot_adj_qty + 1e-12))
    if lots <= 0:
        return 0.0
    qty = min(cur_qty, lots * lot_adj_qty)
    # If remaining position is < 1 lot, liquidate all (A-share odd-lot rule)
    if cur_qty - qty < lot_adj_qty * 0.99:
        return cur_qty
    return qty


def run_simulation(
    name: str,
    market: MarketData,
    signal_mat: np.ndarray,
    ctor: TopKConfig | CVXPYConfig,
    exec_cfg: ExecutionConfig = ExecutionConfig(),
    regime_exposure: np.ndarray | None = None,
    meta: dict[str, Any] | None = None,
) -> SimulationResult:
    """Run strictly-causal daily portfolio simulation.

    Causality guarantees:
      1) On trade day `t`, stock scores are read EXCLUSIVELY from `signal_mat[t - 1]` (T-1 close).
      2) On trade day `t`, regime target exposure is read EXCLUSIVELY from `regime_exposure[t - 1]`.
      3) Sells ALWAYS execute before buys on day `t`; newly bought stocks get `hold_days = 1` AFTER close,
         making same-day buy-and-sell (T+0) structurally impossible.
      4) Limit-up blocks buys, limit-down blocks sells, suspended (`volume <= 0`) blocks both.
    """
    dates = market.dates
    T, N = market.close_px.shape
    start_ts = pd.Timestamp(exec_cfg.start_date)
    end_ts = pd.Timestamp(exec_cfg.end_date) if exec_cfg.end_date else dates[-1]

    sim_indices = [i for i, d in enumerate(dates) if start_ts <= d <= end_ts]
    assert len(sim_indices) > 0, f"No trading dates in [{exec_cfg.start_date}, {exec_cfg.end_date}]"

    # Pre-zscore signal matrix for CVXPY so alpha scale is consistent across models/dates
    alpha_z_mat = zscore_rows_inplace(signal_mat) if isinstance(ctor, CVXPYConfig) else None
    cvx_solver = _CVXPYSolverCache(ctor) if isinstance(ctor, CVXPYConfig) else None

    deal_mat = market.close_px if exec_cfg.deal_price == "close" else market.open_px
    slip = exec_cfg.slippage_bps / 10_000.0
    daily_cash_rate = (1.0 + exec_cfg.cash_yield_annual) ** (1.0 / 252.0) - 1.0 if exec_cfg.cash_yield_annual > 0 else 0.0

    cash = float(exec_cfg.initial_cash)
    shares = np.zeros(N, dtype=np.float64)
    hold_days = np.zeros(N, dtype=np.int32)
    last_close = np.full(N, np.nan, dtype=np.float64)
    last_close_factor = np.full(N, np.nan, dtype=np.float64)
    # Initialize last_close and causal adjustment factor strictly from days before sim start
    first_i = sim_indices[0]
    if first_i > 0:
        last_close = market.prev_close[first_i].copy()
        for t_pre in range(first_i):
            c_pre = market.close_px[t_pre]
            r_pre = market.raw_px[t_pre]
            ok_pre = np.isfinite(c_pre) & (c_pre > 0.0) & np.isfinite(r_pre) & (r_pre > 0.0)
            last_close_factor[ok_pre] = c_pre[ok_pre] / r_pre[ok_pre]

    n_ind = max(len(market.industry_names), 1)
    records: list[dict[str, Any]] = []
    step = 0
    prev_nav = float(exec_cfg.initial_cash)

    for idx_pos, i in enumerate(sim_indices):
        dt = dates[i]

        # 1) Overnight cash yield (earned on cash held from previous close to today)
        if idx_pos > 0 and daily_cash_rate > 0.0 and cash > 0.0:
            cash *= 1.0 + daily_cash_rate

        # 2) Determine tradability on day i using day i deal price & day i-1 close
        d_px = deal_mat[i]
        c_px = market.close_px[i]
        r_px = market.raw_px[i]
        vol = market.volume[i]
        p_cls = market.prev_close[i]
        lim_th = market.limit_thresh[i]

        # Strictly-causal lot-rounding reference prices (adj_ref / raw_ref = eff_factor)
        if exec_cfg.deal_price == "open":
            # At 09:30 open: NEVER touch close_px[i] or raw_px[i] (15:00 close).
            # Prefer raw_open[i] if available; otherwise fall back to causal t-1 close factor.
            lot_adj_px = d_px
            lot_raw_px = np.full(N, np.nan, dtype=np.float64)
            if market.raw_open is not None:
                ro_i = market.raw_open[i]
                has_ro = np.isfinite(ro_i) & (ro_i > 0.0)
                lot_raw_px[has_ro] = ro_i[has_ro]
            need_ff = (~np.isfinite(lot_raw_px)) & np.isfinite(d_px) & (d_px > 0.0)
            has_lcf = need_ff & np.isfinite(last_close_factor) & (last_close_factor > 0.0)
            lot_raw_px[has_lcf] = d_px[has_lcf] / last_close_factor[has_lcf]
            still_miss = need_ff & (~has_lcf)
            lot_raw_px[still_miss] = d_px[still_miss]
        else:
            lot_adj_px = np.where(np.isfinite(c_px) & (c_px > 0.0), c_px, d_px)
            lot_raw_px = r_px

        has_bar = (vol > 0.0) & np.isfinite(d_px) & (d_px > 0.0)
        chg = np.where(has_bar & np.isfinite(p_cls) & (p_cls > 0.0), d_px / p_cls - 1.0, 0.0)
        if exec_cfg.forbid_all_limit:
            at_lim = np.abs(chg) >= lim_th
            can_buy = has_bar & (~at_lim)
            can_sell = has_bar & (~at_lim)
        else:
            can_buy = has_bar & (chg < lim_th)
            can_sell = has_bar & (chg > -lim_th)

        # Pre-trade NAV at today's deal price (fallback to last_close if suspended)
        mark_px = np.where(np.isfinite(d_px) & (d_px > 0.0), d_px, last_close)
        mark_px = np.where(np.isfinite(mark_px), mark_px, 0.0)
        held_mask = shares > 1e-12
        pre_eq_val = float(np.sum(shares[held_mask] * mark_px[held_mask]))
        pre_nav = cash + pre_eq_val

        # Strictly-causal T-1 signal and T-1 regime exposure
        sig_prev = signal_mat[i - 1] if i > 0 else np.full(N, np.nan)
        target_exp = float(regime_exposure[i - 1]) if (regime_exposure is not None and i > 0) else 1.0
        target_exp = float(np.clip(target_exp, 0.0, 1.0))

        buy_notional = 0.0
        sell_notional = 0.0
        day_fees = 0.0
        day_slip_cost = 0.0
        bought_today = np.zeros(N, dtype=bool)

        rebalance_today = (ctor.rebalance_period <= 1) or (step % ctor.rebalance_period == 0)

        # 3) Portfolio decision & execution
        if i > 0 and pre_nav > 0.0:
            if isinstance(ctor, TopKConfig):
                cur_exp = pre_eq_val / pre_nav
                # Always allow full risk-off or significant regime shift even between weekly stock rebalances
                exp_shift_trigger = (
                    regime_exposure is not None
                    and (
                        (target_exp <= 1e-6 and cur_exp > 1e-4)
                        or abs(target_exp * exec_cfg.risk_degree - cur_exp) >= ctor.exposure_deadband
                    )
                )

                if target_exp <= 1e-6:
                    # Red light: liquidate all tradable positions respecting A-share T+1 (hold_days >= 1)
                    sell_idxs = [j for j in np.where(held_mask)[0] if can_sell[j] and hold_days[j] >= 1]
                    for j in sell_idxs:
                        qty = shares[j]
                        fill_px = d_px[j] * (1.0 - slip)
                        fee = max(exec_cfg.min_cost, qty * fill_px * exec_cfg.close_cost)
                        cash += qty * fill_px - fee
                        sell_notional += qty * fill_px
                        day_fees += fee
                        day_slip_cost += qty * d_px[j] * slip
                        shares[j] = 0.0
                        hold_days[j] = 0
                elif rebalance_today or exp_shift_trigger:
                    held_idxs = [int(j) for j in np.where(held_mask)[0]]
                    held_set = set(held_idxs)
                    sig_valid_idxs = [int(j) for j in np.where(np.isfinite(sig_prev))[0]]

                    if rebalance_today and len(sig_valid_idxs) > 0:
                        unheld = _rank_indices([j for j in sig_valid_idxs if j not in held_set], sig_prev, market.instruments)

                        if ctor.hold_thresh > 1:
                            held_delisted = [j for j in held_idxs if not np.isfinite(sig_prev[j])]
                            held_valid = _rank_indices([j for j in held_idxs if np.isfinite(sig_prev[j])], sig_prev, market.instruments)
                            locked_set = {j for j in held_valid if hold_days[j] < ctor.hold_thresh}

                            sell_list = list(held_delisted)
                            if len(held_valid) > ctor.topk:
                                excess = len(held_valid) - ctor.topk
                                excess_cands = [j for j in reversed(held_valid) if j not in locked_set][:excess]
                                sell_list.extend(excess_cands)
                                excess_set = set(excess_cands)
                                held_pool = [j for j in held_valid if j not in excess_set]
                            else:
                                held_pool = list(held_valid)

                            rem_swap_cap = max(0, ctor.n_drop - len(sell_list))
                            unlocked_pool = [j for j in held_pool if j not in locked_set]
                            if rem_swap_cap > 0 and unlocked_pool and unheld:
                                n_cand = max(0, rem_swap_cap + ctor.topk - len(held_pool))
                                today_cands = unheld[:n_cand]
                                comb = _rank_indices(list(dict.fromkeys([*unlocked_pool, *today_cands])), sig_prev, market.instruments)
                                unlocked_slots = max(0, ctor.topk - len(held_pool) + len(unlocked_pool))
                                drop_n = min(rem_swap_cap, max(0, len(comb) - unlocked_slots))
                                if drop_n > 0:
                                    drop_zone = set(comb[-drop_n:])
                                    sell_list.extend([j for j in reversed(unlocked_pool) if j in drop_zone])

                            sell_set = set(sell_list)
                            actual_sells = [j for j in held_idxs if j in sell_set and can_sell[j] and hold_days[j] >= 1]
                            rem_count = len(held_idxs) - len(actual_sells)
                            buy_slots = max(0, ctor.topk - rem_count)
                            buy_list = unheld[:buy_slots]
                        else:
                            # Standard TopkDropout / Periodic Limited (hold_thresh == 1)
                            last_ranked = _rank_indices(held_idxs, sig_prev, market.instruments)
                            today_cands = unheld[: max(0, ctor.n_drop + ctor.topk - len(last_ranked))]
                            comb = _rank_indices(list(dict.fromkeys([*last_ranked, *today_cands])), sig_prev, market.instruments)
                            drop_n = min(ctor.n_drop, max(0, len(comb) - ctor.topk))
                            drop_zone = set(comb[-drop_n:]) if drop_n > 0 else set()
                            sell_set = {j for j in last_ranked if j in drop_zone}
                            actual_sells = [j for j in held_idxs if j in sell_set and can_sell[j] and hold_days[j] >= ctor.hold_thresh]
                            rem_count = len(held_idxs) - len(actual_sells)
                            buy_slots = max(0, ctor.topk - rem_count)
                            buy_list = unheld[:buy_slots]

                        # Execute full sells of dropped names
                        for j in actual_sells:
                            qty = shares[j]
                            fill_px = d_px[j] * (1.0 - slip)
                            fee = max(exec_cfg.min_cost, qty * fill_px * exec_cfg.close_cost)
                            cash += qty * fill_px - fee
                            sell_notional += qty * fill_px
                            day_fees += fee
                            day_slip_cost += qty * d_px[j] * slip
                            shares[j] = 0.0
                            hold_days[j] = 0
                    else:
                        buy_list = []

                    # Target equity budget under regime_exposure
                    target_eq_budget = pre_nav * target_exp * exec_cfg.risk_degree
                    rem_held_idxs = [int(j) for j in np.where(shares > 1e-12)[0]]
                    cur_rem_eq = float(np.sum(shares[rem_held_idxs] * mark_px[rem_held_idxs])) if rem_held_idxs else 0.0

                    # If regime scaled down (current remaining equity exceeds target_eq_budget), trim proportionally
                    if regime_exposure is not None and cur_rem_eq > target_eq_budget * (1.0 + ctor.exposure_deadband) and rem_held_idxs:
                        scale_ratio = target_eq_budget / cur_rem_eq
                        for j in rem_held_idxs:
                            if not (can_sell[j] and hold_days[j] >= 1):
                                continue
                            desired_sell = shares[j] * (1.0 - scale_ratio)
                            qty = _round_lot_sell(
                                desired_sell,
                                shares[j],
                                lot_adj_px[j],
                                lot_raw_px[j],
                                exec_cfg.lot_mode,
                                exec_cfg.lot_size,
                                sell_all=False,
                                code=market.instruments[j],
                            )
                            if qty <= 1e-12:
                                continue
                            fill_px = d_px[j] * (1.0 - slip)
                            fee = max(exec_cfg.min_cost, qty * fill_px * exec_cfg.close_cost)
                            cash += qty * fill_px - fee
                            sell_notional += qty * fill_px
                            day_fees += fee
                            day_slip_cost += qty * d_px[j] * slip
                            shares[j] -= qty
                            if shares[j] <= 1e-12:
                                shares[j] = 0.0
                                hold_days[j] = 0
                        rem_held_idxs = [int(j) for j in np.where(shares > 1e-12)[0]]
                        cur_rem_eq = float(np.sum(shares[rem_held_idxs] * mark_px[rem_held_idxs])) if rem_held_idxs else 0.0

                    # Execute buys for new names (sized cleanly at equal target weight per stock in Track B!)
                    if buy_list:
                        if regime_exposure is None:
                            # Classic Track A (100% invested): match Qlib/cb-quant cash * risk_degree / len(buy_list)
                            per_stock_budget = max(0.0, cash * exec_cfg.risk_degree) / len(buy_list)
                        else:
                            # Track B: equal weight per target stock so an exposure jump never concentrates into 2 new buys!
                            total_target_names = max(len(rem_held_idxs) + len(buy_list), 1)
                            per_stock_budget = min(
                                target_eq_budget / total_target_names,
                                max(0.0, target_eq_budget - cur_rem_eq) / len(buy_list),
                            )
                        for j in buy_list:
                            if not can_buy[j] or per_stock_budget <= 1e-6:
                                continue
                            fill_px = d_px[j] * (1.0 + slip)
                            bud = min(per_stock_budget, cash)
                            qty, fee = _round_lot_buy(
                                bud,
                                fill_px,
                                lot_adj_px[j],
                                lot_raw_px[j],
                                exec_cfg.open_cost,
                                exec_cfg.min_cost,
                                exec_cfg.lot_mode,
                                exec_cfg.lot_size,
                                code=market.instruments[j],
                            )
                            if qty <= 1e-12:
                                continue
                            cash -= qty * fill_px + fee
                            if shares[j] <= 1e-12:
                                bought_today[j] = True
                            shares[j] += qty
                            buy_notional += qty * fill_px
                            day_fees += fee
                            day_slip_cost += qty * d_px[j] * slip

                    # If Track B exposure increased and we still have unallocated equity budget across held names, top up equally
                    if regime_exposure is not None:
                        rem_held_idxs = [int(j) for j in np.where(shares > 1e-12)[0]]
                        cur_eq_now = float(np.sum(shares[rem_held_idxs] * mark_px[rem_held_idxs])) if rem_held_idxs else 0.0
                        shortfall = target_eq_budget - cur_eq_now
                        if shortfall > pre_nav * ctor.exposure_deadband and rem_held_idxs and cash > 1e-6:
                            n_names = len(rem_held_idxs)
                            target_per_stock = target_eq_budget / n_names
                            for j in rem_held_idxs:
                                if not can_buy[j]:
                                    continue
                                cur_val = shares[j] * mark_px[j]
                                need_val = target_per_stock - cur_val
                                if need_val <= 1e-6:
                                    continue
                                fill_px = d_px[j] * (1.0 + slip)
                                bud = min(need_val, cash)
                                qty, fee = _round_lot_buy(
                                    bud,
                                    fill_px,
                                    lot_adj_px[j],
                                    lot_raw_px[j],
                                    exec_cfg.open_cost,
                                    exec_cfg.min_cost,
                                    exec_cfg.lot_mode,
                                    exec_cfg.lot_size,
                                    code=market.instruments[j],
                                )
                                if qty <= 1e-12:
                                    continue
                                cash -= qty * fill_px + fee
                                shares[j] += qty
                                buy_notional += qty * fill_px
                                day_fees += fee
                                day_slip_cost += qty * d_px[j] * slip

            elif isinstance(ctor, CVXPYConfig):
                assert alpha_z_mat is not None and cvx_solver is not None
                alpha_prev = alpha_z_mat[i - 1]
                cur_exp = pre_eq_val / pre_nav
                exp_shift = regime_exposure is not None and (
                    (target_exp <= 1e-6 and cur_exp > 1e-4) or abs(target_exp * exec_cfg.risk_degree - cur_exp) >= 0.05
                )

                if rebalance_today or exp_shift:
                    # Active set = stocks in T-1 signal union currently held stocks
                    in_sig_prev = np.isfinite(alpha_prev)
                    active_mask = in_sig_prev | held_mask
                    act_idxs = np.where(active_mask)[0]

                    if len(act_idxs) > 0:
                        w_prev_act = (shares[act_idxs] * mark_px[act_idxs]) / pre_nav
                        alpha_act = np.where(np.isfinite(alpha_prev[act_idxs]), alpha_prev[act_idxs], -3.0)
                        ind_prev_row = market.industry_id[i - 1]
                        ind_act = ind_prev_row[act_idxs]

                        # Strictly-causal T-1 CSI 300 benchmark industry weights (circ_mv weighted, fallback equal weight)
                        univ_prev = market.in_universe[i - 1]
                        univ_idxs = np.where(univ_prev)[0]
                        if len(univ_idxs) == 0:
                            univ_idxs = np.where(in_sig_prev)[0]
                        b_ind_w = np.zeros(n_ind, dtype=np.float64)
                        if len(univ_idxs) > 0:
                            u_inds = ind_prev_row[univ_idxs]
                            u_mv = market.circ_mv[i - 1, univ_idxs]
                            use_mv = np.isfinite(u_mv) & (u_mv > 0)
                            if use_mv.sum() >= 0.5 * len(univ_idxs):
                                u_w = np.where(use_mv, u_mv, np.nanmedian(u_mv[use_mv]))
                            else:
                                u_w = np.ones(len(univ_idxs), dtype=np.float64)
                            valid_u = (u_inds >= 0) & (u_inds < n_ind)
                            if valid_u.any():
                                np.add.at(b_ind_w, u_inds[valid_u], u_w[valid_u])
                                s_b = float(b_ind_w.sum())
                                if s_b > 0:
                                    b_ind_w /= s_b

                        can_buy_act = can_buy[act_idxs]
                        can_sell_act = can_sell[act_idxs] & ((shares[act_idxs] <= 1e-12) | (hold_days[act_idxs] >= 1))
                        in_univ_act = in_sig_prev[act_idxs]

                        eff_target_exp = target_exp * exec_cfg.risk_degree
                        w_target_act = cvx_solver.solve_day(
                            alpha=alpha_act,
                            w_prev=w_prev_act,
                            ind_ids=ind_act,
                            bench_ind_w=b_ind_w,
                            can_buy=can_buy_act,
                            can_sell=can_sell_act,
                            in_univ=in_univ_act,
                            target_exp=eff_target_exp,
                        )

                        dw = w_target_act - w_prev_act
                        # Execute sells first
                        for loc_k, j in enumerate(act_idxs):
                            if dw[loc_k] >= -ctor.min_trade_weight and not (w_target_act[loc_k] <= 1e-9 and shares[j] > 1e-12):
                                continue
                            if not (can_sell[j] and hold_days[j] >= 1 and shares[j] > 1e-12):
                                continue
                            sell_all = w_target_act[loc_k] <= 1e-9
                            desired_val = (-dw[loc_k]) * pre_nav
                            desired_qty = shares[j] if sell_all else (desired_val / d_px[j])
                            qty = _round_lot_sell(
                                desired_qty,
                                shares[j],
                                lot_adj_px[j],
                                lot_raw_px[j],
                                exec_cfg.lot_mode,
                                exec_cfg.lot_size,
                                sell_all=sell_all,
                                code=market.instruments[j],
                            )
                            if qty <= 1e-12:
                                continue
                            fill_px = d_px[j] * (1.0 - slip)
                            fee = max(exec_cfg.min_cost, qty * fill_px * exec_cfg.close_cost)
                            cash += qty * fill_px - fee
                            sell_notional += qty * fill_px
                            day_fees += fee
                            day_slip_cost += qty * d_px[j] * slip
                            shares[j] -= qty
                            if shares[j] <= 1e-12:
                                shares[j] = 0.0
                                hold_days[j] = 0

                        # Execute buys next (highest alpha priority if cash constrained)
                        buy_locs = [
                            loc_k
                            for loc_k in range(len(act_idxs))
                            if dw[loc_k] > ctor.min_trade_weight and can_buy[act_idxs[loc_k]]
                        ]
                        buy_locs.sort(key=lambda lk: -alpha_act[lk])
                        for loc_k in buy_locs:
                            j = int(act_idxs[loc_k])
                            desired_val = dw[loc_k] * pre_nav
                            bud = min(desired_val, cash)
                            if bud <= 1e-6:
                                continue
                            fill_px = d_px[j] * (1.0 + slip)
                            qty, fee = _round_lot_buy(
                                bud,
                                fill_px,
                                lot_adj_px[j],
                                lot_raw_px[j],
                                exec_cfg.open_cost,
                                exec_cfg.min_cost,
                                exec_cfg.lot_mode,
                                exec_cfg.lot_size,
                                code=market.instruments[j],
                            )
                            if qty <= 1e-12:
                                continue
                            cash -= qty * fill_px + fee
                            if shares[j] <= 1e-12:
                                bought_today[j] = True
                            shares[j] += qty
                            buy_notional += qty * fill_px
                            day_fees += fee
                            day_slip_cost += qty * d_px[j] * slip

        # 4) Close-of-day mark-to-market & hold_days update
        valid_c = np.isfinite(c_px) & (c_px > 0.0)
        last_close[valid_c] = c_px[valid_c]
        valid_f = valid_c & np.isfinite(r_px) & (r_px > 0.0)
        last_close_factor[valid_f] = c_px[valid_f] / r_px[valid_f]

        pos_mask = shares > 1e-12
        pos_vals = np.where(pos_mask, shares * np.where(np.isfinite(last_close), last_close, 0.0), 0.0)
        mv = float(np.sum(pos_vals))
        nav = cash + mv
        daily_ret = (nav / prev_nav - 1.0) if prev_nav > 0 else 0.0
        prev_nav = nav

        # Update hold_days strictly after close
        hold_days = np.where(pos_mask, np.where(bought_today, 1, hold_days + 1), 0)

        exposure = mv / nav if nav > 0 else 0.0
        n_pos = int(pos_mask.sum())
        if mv > 1e-9:
            w_eq = pos_vals[pos_mask] / mv
            n_eff = float(1.0 / np.sum(w_eq * w_eq))
            max_single_w = float(np.max(pos_vals[pos_mask]) / nav)
        else:
            n_eff = 0.0
            max_single_w = 0.0

        # Compute max industry active weight vs T-day CSI 300 benchmark
        max_ind_active = float("nan")
        if len(market.industry_names) > 0 and nav > 0:
            p_ind_w = np.zeros(n_ind, dtype=np.float64)
            p_idxs = np.where(pos_mask)[0]
            if len(p_idxs) > 0:
                p_inds = market.industry_id[i, p_idxs]
                vp = (p_inds >= 0) & (p_inds < n_ind)
                if vp.any():
                    np.add.at(p_ind_w, p_inds[vp], pos_vals[p_idxs[vp]] / nav)
            u_idxs = np.where(market.in_universe[i])[0]
            b_ind_w_today = np.zeros(n_ind, dtype=np.float64)
            if len(u_idxs) > 0:
                u_inds = market.industry_id[i, u_idxs]
                u_mv = market.circ_mv[i, u_idxs]
                use_mv = np.isfinite(u_mv) & (u_mv > 0)
                u_w = np.where(use_mv, u_mv, np.nanmedian(u_mv[use_mv])) if use_mv.sum() >= 0.5 * len(u_idxs) else np.ones(len(u_idxs))
                vu = (u_inds >= 0) & (u_inds < n_ind)
                if vu.any():
                    np.add.at(b_ind_w_today, u_inds[vu], u_w[vu])
                    sb = float(b_ind_w_today.sum())
                    if sb > 0:
                        b_ind_w_today /= sb
            max_ind_active = float(np.max(np.abs(p_ind_w - exposure * b_ind_w_today)))

        day_turnover = (buy_notional + sell_notional) / pre_nav if pre_nav > 0 else 0.0
        cost_drag = (day_fees + day_slip_cost) / pre_nav if pre_nav > 0 else 0.0

        records.append(
            {
                "date": dt,
                "nav": nav,
                "ret": daily_ret,
                "bench_ret": float(market.bench_ret[i]),
                "excess_ret": daily_ret - float(market.bench_ret[i]),
                "turnover": day_turnover,
                "cost_drag": cost_drag,
                "exposure": exposure,
                "target_exposure": target_exp,
                "n_pos": n_pos,
                "n_eff": n_eff,
                "max_single_w": max_single_w,
                "max_ind_active": max_ind_active,
            }
        )
        step += 1

    daily_df = pd.DataFrame(records).set_index("date")
    metrics_by_window = compute_window_metrics(daily_df)
    return SimulationResult(
        name=name,
        daily=daily_df,
        metrics_by_window=metrics_by_window,
        meta=meta or {},
    )


# ---------------------------------------------------------------------------
# Performance & risk metrics across all windows
# ---------------------------------------------------------------------------


def compute_slice_metrics(df_slice: pd.DataFrame) -> dict[str, Any]:
    if df_slice.empty:
        return {}
    n = len(df_slice)
    r = df_slice["ret"].to_numpy(dtype=np.float64)
    b = df_slice["bench_ret"].to_numpy(dtype=np.float64)
    ex = r - b

    nav = np.cumprod(1.0 + r)
    b_nav = np.cumprod(1.0 + b)
    ex_nav = np.cumprod(1.0 + ex)

    tot_ret = float(nav[-1] - 1.0)
    bench_ret = float(b_nav[-1] - 1.0)
    geo_excess = float((1.0 + tot_ret) / (1.0 + bench_ret) - 1.0) if (1.0 + bench_ret) > 0 else float("nan")

    years = n / 252.0
    ann_ret = float((1.0 + tot_ret) ** (1.0 / years) - 1.0) if years > 0 and (1.0 + tot_ret) > 0 else float("nan")
    bench_ann_ret = float((1.0 + bench_ret) ** (1.0 / years) - 1.0) if years > 0 and (1.0 + bench_ret) > 0 else float("nan")
    ann_excess = float(np.mean(ex) * 252.0)

    r_std = float(np.std(r, ddof=1)) if n > 1 else 0.0
    ex_std = float(np.std(ex, ddof=1)) if n > 1 else 0.0
    ann_vol = float(r_std * math.sqrt(252.0))
    sharpe = float((np.mean(r) / r_std) * math.sqrt(252.0)) if r_std > 1e-12 else 0.0
    ir = float((np.mean(ex) / ex_std) * math.sqrt(252.0)) if ex_std > 1e-12 else 0.0

    # Max drawdown (prepend 1.0 so day-1 losses are captured accurately)
    nav_p = np.concatenate([[1.0], nav])
    mdd = float(np.min(nav_p / np.maximum.accumulate(nav_p) - 1.0))
    ex_p = np.concatenate([[1.0], ex_nav])
    ex_mdd = float(np.min(ex_p / np.maximum.accumulate(ex_p) - 1.0))
    calmar = float(ann_ret / abs(mdd)) if abs(mdd) > 1e-9 and np.isfinite(ann_ret) else 0.0

    to_daily = float(df_slice["turnover"].mean())
    to_ann_1way = 0.5 * to_daily * 252.0
    avg_exp = float(df_slice["exposure"].mean())
    avg_n_pos = float(df_slice["n_pos"].mean())
    nz_eff = df_slice["n_eff"][df_slice["n_eff"] > 0]
    avg_n_eff = float(nz_eff.mean()) if len(nz_eff) > 0 else 0.0
    max_single_w = float(df_slice["max_single_w"].max())
    ind_act = df_slice["max_ind_active"].dropna()
    p95_ind_active = float(np.percentile(ind_act, 95)) if len(ind_act) > 0 else float("nan")
    max_ind_active = float(ind_act.max()) if len(ind_act) > 0 else float("nan")

    return {
        "trading_days": int(n),
        "tot_ret": tot_ret,
        "ann_ret": ann_ret,
        "bench_ret": bench_ret,
        "bench_ann_ret": bench_ann_ret,
        "excess_tot_ret": geo_excess,
        "ann_excess": ann_excess,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "ir": ir,
        "mdd": mdd,
        "ex_mdd": ex_mdd,
        "calmar": calmar,
        "turnover_daily_2way": to_daily,
        "turnover_ann_1way": to_ann_1way,
        "cost_drag_ann": float(df_slice["cost_drag"].mean() * 252.0),
        "avg_exposure": avg_exp,
        "avg_n_pos": avg_n_pos,
        "avg_n_eff": avg_n_eff,
        "max_single_w": max_single_w,
        "p95_ind_active": p95_ind_active,
        "max_ind_active": max_ind_active,
        "win_rate_daily": float(np.mean(r > 0)),
        "excess_win_rate_daily": float(np.mean(ex > 0)),
    }


def compute_window_metrics(daily_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if daily_df.empty:
        return out
    eff_end = pd.Timestamp(daily_df.index.max()).strftime("%Y-%m-%d")
    for wname, s_dt, e_dt in build_eval_windows(eff_end):
        sl = daily_df.loc[s_dt:e_dt]
        if not sl.empty:
            out[wname] = compute_slice_metrics(sl)
    return out


# ---------------------------------------------------------------------------
# Signal loading & Zero-Lookahead Ensemble Blending
# ---------------------------------------------------------------------------


def _normalize_pred_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if not isinstance(out.index, pd.MultiIndex):
        if {"datetime", "instrument"}.issubset(out.columns):
            out = out.set_index(["datetime", "instrument"])
        elif {"date", "instrument"}.issubset(out.columns):
            out = out.set_index(["date", "instrument"])
    out.index = pd.MultiIndex.from_arrays(
        [
            pd.to_datetime(out.index.get_level_values(0)),
            out.index.get_level_values(1).astype(str),
        ],
        names=["datetime", "instrument"],
    )
    out = out.sort_index()
    # Keep only numeric prediction columns (exclude fold / metadata columns)
    keep_cols = [
        c for c in out.columns
        if str(c) not in NON_MODEL_COLS and pd.api.types.is_numeric_dtype(out[c])
    ]
    return out[keep_cols]


def load_v1_baseline_signals(v1_dir: Path = V1_ROLLING_DIR) -> dict[str, pd.Series]:
    lgb_raw = pd.read_pickle(v1_dir / "pred_lightgbm.pkl")
    tr_raw = pd.read_pickle(v1_dir / "pred_transformer.pkl")
    lgb_s = lgb_raw.squeeze() if isinstance(lgb_raw, pd.DataFrame) else lgb_raw
    tr_s = tr_raw.squeeze() if isinstance(tr_raw, pd.DataFrame) else tr_raw
    lgb_s.index = pd.MultiIndex.from_arrays(
        [pd.to_datetime(lgb_s.index.get_level_values(0)), lgb_s.index.get_level_values(1).astype(str)],
        names=["datetime", "instrument"],
    )
    tr_s.index = pd.MultiIndex.from_arrays(
        [pd.to_datetime(tr_s.index.get_level_values(0)), tr_s.index.get_level_values(1).astype(str)],
        names=["datetime", "instrument"],
    )
    lgb_s = lgb_s.sort_index()
    tr_s = tr_s.sort_index()
    common = lgb_s.index.intersection(tr_s.index)
    lgb_s = lgb_s.loc[common]
    tr_s = tr_s.loc[common]

    tr_r, lgb_r = cs_rank_pct(tr_s), cs_rank_pct(lgb_s)
    tr_z, lgb_z = cs_zscore(tr_s), cs_zscore(lgb_s)
    return {
        "v1_rank50": 0.5 * tr_r + 0.5 * lgb_r,
        "v1_zscore70": 0.7 * tr_z + 0.3 * lgb_z,
        "v1_transformer": tr_s,
        "v1_lightgbm": lgb_s,
    }


def build_v2_ensembles(
    gbdt_path: Path,
    deep_path: Path,
    label_5d: pd.Series,
    is_end_date: str = IS_END_DATE,
    label_lag_days: int = 10,
) -> tuple[dict[str, pd.Series], dict[str, Any]]:
    """Build strictly-causal, zero-OOS-tuned V2 ensemble signals from GBDT + Deep OOF predictions.

    Returns (signals_dict, blend_audit_meta).
    """
    gbdt_df = _normalize_pred_df(pd.read_parquet(gbdt_path))
    deep_df = _normalize_pred_df(pd.read_parquet(deep_path))

    common_idx = gbdt_df.index.intersection(deep_df.index)
    assert len(common_idx) > 0, "Empty index intersection between pred_gbdt_oof and pred_deep_oof!"
    gbdt_df = gbdt_df.loc[common_idx]
    deep_df = deep_df.loc[common_idx]

    # Identify family blend vs individual model columns
    gbdt_indiv = [c for c in gbdt_df.columns if "blend" not in c.lower() and "ensemble" not in c.lower()]
    deep_indiv = [c for c in deep_df.columns if "blend" not in c.lower() and "ensemble" not in c.lower()]
    if not gbdt_indiv:
        gbdt_indiv = list(gbdt_df.columns)
    if not deep_indiv:
        deep_indiv = list(deep_df.columns)

    # Family equal-weight Rank and ZScore blends
    gbdt_rank_cols = {c: cs_rank_pct(gbdt_df[c]) for c in gbdt_indiv}
    deep_rank_cols = {c: cs_rank_pct(deep_df[c]) for c in deep_indiv}
    gbdt_z_cols = {c: cs_zscore(gbdt_df[c]) for c in gbdt_indiv}
    deep_z_cols = {c: cs_zscore(deep_df[c]) for c in deep_indiv}

    gbdt_family_rank = pd.concat(gbdt_rank_cols.values(), axis=1).mean(axis=1)
    deep_family_rank = pd.concat(deep_rank_cols.values(), axis=1).mean(axis=1)
    gbdt_family_z = pd.concat(gbdt_z_cols.values(), axis=1).mean(axis=1)
    deep_family_z = pd.concat(deep_z_cols.values(), axis=1).mean(axis=1)

    # 1) Equal-weight Rank (50% GBDT family + 50% Deep family)
    v2_eq_rank = 0.5 * cs_rank_pct(gbdt_family_rank) + 0.5 * cs_rank_pct(deep_family_rank)
    # 2) Equal-weight ZScore (50% GBDT family + 50% Deep family)
    v2_eq_zscore = 0.5 * cs_zscore(gbdt_family_z) + 0.5 * cs_zscore(deep_family_z)

    # 3) Strictly-Causal Expanding-IS-Only ICIR-Weighted Blend (frozen at end of 2020-2022 IS!)
    all_indiv_z: dict[str, pd.Series] = {}
    for c in gbdt_indiv:
        all_indiv_z[f"gbdt:{c}"] = gbdt_z_cols[c]
    for c in deep_indiv:
        all_indiv_z[f"deep:{c}"] = deep_z_cols[c]

    model_names = list(all_indiv_z.keys())
    n_models = len(model_names)
    eq_w = np.full(n_models, 1.0 / n_models, dtype=np.float64)

    # Compute daily Spearman Rank IC for each individual model
    daily_ics = pd.DataFrame({m: calc_daily_rank_ic(all_indiv_z[m], label_5d) for m in model_names}).sort_index()
    all_dates = pd.DatetimeIndex(common_idx.get_level_values(0).unique()).sort_values()
    is_end_ts = pd.Timestamp(is_end_date)

    # Expanding causal weights during IS (with >= label_lag_days purge), frozen at is_end_ts for all OOS dates!
    ic_dates = daily_ics.index
    ic_vals = daily_ics.to_numpy(dtype=np.float64)

    def _icir_weights_up_to(cutoff_idx: int) -> np.ndarray:
        if cutoff_idx < 60:
            return eq_w.copy()
        sub = ic_vals[:cutoff_idx]
        means = np.nanmean(sub, axis=0)
        stds = np.nanstd(sub, axis=0, ddof=1)
        icirs = np.where((stds > 1e-8) & np.isfinite(means), means / stds, 0.0)
        pos = np.maximum(icirs, 0.0)
        if pos.sum() <= 1e-9:
            return eq_w.copy()
        w_raw = pos / pos.sum()
        # 25% shrinkage toward equal-weight to prevent single-model concentration
        return 0.75 * w_raw + 0.25 * eq_w

    # Determine exact frozen IS cutoff date (strictly <= is_end_ts minus label_lag_days trading days)
    is_ic_positions = np.where(ic_dates <= is_end_ts)[0]
    frozen_cutoff = max(0, int(is_ic_positions[-1]) - label_lag_days + 1) if len(is_ic_positions) > 0 else 0
    frozen_weights = _icir_weights_up_to(frozen_cutoff)
    frozen_last_ic_date = str(ic_dates[frozen_cutoff - 1].date()) if frozen_cutoff > 0 else None

    # Build date -> weight map (strictly causal in IS, frozen in OOS)
    z_df = pd.DataFrame(all_indiv_z, index=common_idx)
    z_dates = z_df.index.get_level_values(0)
    weight_by_date: dict[pd.Timestamp, np.ndarray] = {}
    for dt in all_dates:
        if dt > is_end_ts:
            weight_by_date[dt] = frozen_weights
        else:
            # Strict lag: only IC dates strictly before dt by >= label_lag_days trading days
            pos = int(np.searchsorted(ic_dates, dt, side="left")) - label_lag_days
            weight_by_date[dt] = _icir_weights_up_to(max(0, pos))

    w_mat = np.vstack([weight_by_date[dt] for dt in z_dates])
    z_mat = z_df.to_numpy(dtype=np.float64)
    # Row-wise weighted average handling any NaN safely
    valid_z = np.isfinite(z_mat)
    num = np.sum(np.where(valid_z, z_mat * w_mat, 0.0), axis=1)
    den = np.sum(np.where(valid_z, w_mat, 0.0), axis=1)
    icir_blend_vals = np.where(den > 1e-9, num / den, np.nan)
    v2_icir_is_only = pd.Series(icir_blend_vals, index=common_idx, name="v2_icir_is_only")

    # Summary stats of individual models on IS vs OOS for audit transparency
    model_ic_audit: dict[str, Any] = {}
    for idx_m, m in enumerate(model_names):
        s_ic = daily_ics[m].dropna()
        is_ic = s_ic.loc[:is_end_date]
        oos_ic = s_ic.loc[OOS_START_DATE:]
        model_ic_audit[m] = {
            "frozen_oos_weight": round(float(frozen_weights[idx_m]), 4),
            "is_mean_rank_ic": round(float(is_ic.mean()), 5) if len(is_ic) else None,
            "is_icir": round(float(is_ic.mean() / is_ic.std()), 4) if len(is_ic) > 1 and is_ic.std() > 0 else None,
            "oos_mean_rank_ic": round(float(oos_ic.mean()), 5) if len(oos_ic) else None,
            "oos_icir": round(float(oos_ic.mean() / oos_ic.std()), 4) if len(oos_ic) > 1 and oos_ic.std() > 0 else None,
        }

    signals = {
        "v2_eq_rank": v2_eq_rank,
        "v2_eq_zscore": v2_eq_zscore,
        "v2_icir_is_only": v2_icir_is_only,
        "v2_gbdt_only": gbdt_family_z,
        "v2_deep_only": deep_family_z,
    }
    blend_meta = {
        "gbdt_individual_models": gbdt_indiv,
        "deep_individual_models": deep_indiv,
        "common_rows": int(len(common_idx)),
        "date_range": [str(all_dates.min().date()), str(all_dates.max().date())],
        "icir_is_cutoff_end": is_end_date,
        "icir_label_lag_days": label_lag_days,
        "icir_frozen_last_ic_date": frozen_last_ic_date,
        "tuned_on_oos": False,
        "frozen_oos_weights": {m: round(float(w), 4) for m, w in zip(model_names, frozen_weights)},
        "model_ic_audit": model_ic_audit,
    }
    return signals, blend_meta


# ---------------------------------------------------------------------------
# Strict IS-only CVXPY λ selection (NEVER touches 2023-2026 OOS!)
# ---------------------------------------------------------------------------


def select_cvxpy_lambda_is_only(
    market: MarketData,
    signal_mat: np.ndarray,
    lam_grid: tuple[float, ...] = (0.80, 1.00, 1.25, 1.50, 1.80),
    gamma: float = 6.0,
) -> tuple[float, list[dict[str, Any]]]:
    """Select turnover penalty λ strictly on 2020-2022 IS using realistic 5bp slip."""
    is_exec = ExecutionConfig(
        start_date="2020-01-02",
        end_date=IS_END_DATE,
        deal_price="close",
        slippage_bps=5.0,
        lot_mode="none",
    )
    records: list[dict[str, Any]] = []
    best_lam = lam_grid[2]
    best_score = -1e9

    for lam in lam_grid:
        ctor = CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=lam, gamma=gamma)
        res = run_simulation(f"cvxpy_is_lam_{lam}", market, signal_mat, ctor, exec_cfg=is_exec)
        m = res.metrics_by_window.get("2020-2022", {})
        ir = float(m.get("ir", -99.0))
        to_2way = float(m.get("turnover_daily_2way", 1.0))
        n_eff = float(m.get("avg_n_eff", 0.0))
        # Prefer high IS IR with realistic turnover in [0.02, 0.16] and N_eff in [25, 42]
        feasible = (0.02 <= to_2way <= 0.16) and (24.0 <= n_eff <= 42.0)
        score = ir if feasible else (ir - 0.5)
        records.append(
            {
                "lam": lam,
                "gamma": gamma,
                "is_2020_2022_ir": round(ir, 4),
                "is_2020_2022_ann_excess": round(float(m.get("ann_excess", 0.0)), 4),
                "is_2020_2022_sharpe": round(float(m.get("sharpe", 0.0)), 4),
                "is_2020_2022_mdd": round(float(m.get("mdd", 0.0)), 4),
                "is_2020_2022_turnover_2way": round(to_2way, 4),
                "is_2020_2022_avg_n_eff": round(n_eff, 2),
                "feasible": feasible,
            }
        )
        if score > best_score:
            best_score = score
            best_lam = lam

    return best_lam, records


# ---------------------------------------------------------------------------
# Full Dual-Track Evaluation Pipeline
# ---------------------------------------------------------------------------


def _attach_signal_ic(
    metrics_by_window: dict[str, dict[str, Any]],
    signal_s: pd.Series,
    labels: dict[str, pd.Series],
) -> None:
    ic1 = calc_daily_rank_ic(signal_s, labels["y_1d"]) if "y_1d" in labels else pd.Series(dtype=float)
    ic5 = calc_daily_rank_ic(signal_s, labels["y_5d"]) if "y_5d" in labels else pd.Series(dtype=float)
    eff_end = pd.Timestamp(signal_s.index.get_level_values(0).max()).strftime("%Y-%m-%d") if len(signal_s) else None
    for wname, s_dt, e_dt in build_eval_windows(eff_end):
        if wname not in metrics_by_window:
            continue
        if not ic1.empty:
            sl1 = ic1.loc[s_dt:e_dt]
            metrics_by_window[wname]["rank_ic_1d"] = float(sl1.mean()) if len(sl1) else None
        if not ic5.empty:
            sl5 = ic5.loc[s_dt:e_dt]
            metrics_by_window[wname]["rank_ic_5d"] = float(sl5.mean()) if len(sl5) else None


def run_v1_dry_run(output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    """Quick Phase-1 sanity run using existing 14-fold v1 predictions (2020-2026)."""
    t0 = time.time()
    print("[Dry-Run] Loading market data (Qlib cn_data_csi300)...", flush=True)
    market = load_market_data()
    v1_sigs = load_v1_baseline_signals()
    regimes = compute_regime_exposures(market.bench_regime)

    sig_r50 = v1_sigs["v1_rank50"]
    mat_r50 = signal_series_to_matrix(sig_r50, market)

    # 1) Qlib-parity check: Top50 / Drop5 / hold1 / 0bp slip / forbid_all_limit=True / risk_degree=0.95
    res_qlib_parity = run_simulation(
        "v1_rank50_top50_h1_parity",
        market,
        mat_r50,
        TopKConfig(topk=50, n_drop=5, hold_thresh=1, rebalance_period=1),
        ExecutionConfig(forbid_all_limit=True, risk_degree=0.95, slippage_bps=0.0),
    )
    _attach_signal_ic(res_qlib_parity.metrics_by_window, sig_r50, market.labels)

    # 2) Track A Top20/Drop2/hold5 + Track B Trend+Vol & Trend+Breadth
    res_t20 = run_simulation(
        "v1_rank50_top20_h5",
        market,
        mat_r50,
        TopKConfig(topk=20, n_drop=2, hold_thresh=5, rebalance_period=1),
        ExecutionConfig(slippage_bps=5.0),
    )
    res_tb_vol = run_simulation(
        "v1_rank50_top20_h5_trend_vol",
        market,
        mat_r50,
        TopKConfig(topk=20, n_drop=2, hold_thresh=5, rebalance_period=1),
        ExecutionConfig(slippage_bps=5.0, cash_yield_annual=0.02),
        regime_exposure=regimes["trend_vol_light"][0],
    )
    res_lot50 = run_simulation(
        "v1_rank50_top20_h5_lot50w",
        market,
        mat_r50,
        TopKConfig(topk=20, n_drop=2, hold_thresh=5, rebalance_period=1),
        ExecutionConfig(initial_cash=500_000.0, slippage_bps=5.0, lot_mode="real_100"),
    )

    for res in (res_qlib_parity, res_t20, res_tb_vol, res_lot50):
        m_full = res.metrics_by_window["2020-2026"]
        m_oos = res.metrics_by_window["2023-2026"]
        m_2025 = res.metrics_by_window["2025"]
        print(
            f"  {res.name:<30s} | 20-26: ret={m_full['tot_ret']*100:+6.1f}% sh={m_full['sharpe']:.2f} mdd={m_full['mdd']*100:+6.1f}% to={m_full['turnover_daily_2way']*100:4.1f}% "
            f"| 23-26: ret={m_oos['tot_ret']*100:+6.1f}% ex={m_oos['ann_excess']*100:+5.1f}% ir={m_oos['ir']:.2f} "
            f"| 2025: ret={m_2025['tot_ret']*100:+5.1f}% ex={m_2025['ann_excess']*100:+6.1f}%",
            flush=True,
        )
    print(f"[Dry-Run] Completed in {time.time() - t0:.2f}s", flush=True)
    return {"elapsed_sec": round(time.time() - t0, 2)}


def run_full_suite(
    v2_cache_dir: Path = V2_CACHE_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    """Run complete Baseline v1 vs Track A vs Track B comparison + stress tests and save summary.json."""
    t_start = time.time()
    dataset_path = v2_cache_dir / "csi300_v2_dataset.parquet"
    regime_path = v2_cache_dir / "benchmark_regime.parquet"
    gbdt_path = v2_cache_dir / "pred_gbdt_oof.parquet"
    deep_path = v2_cache_dir / "pred_deep_oof.parquet"

    for p in (dataset_path, gbdt_path, deep_path):
        assert p.is_file(), f"Required V2 input file missing: {p}"

    print("[FullSuite] Loading market data + V2 metadata...", flush=True)
    market = load_market_data(
        start_date="2019-06-01",
        end_date=None,
        v2_dataset_path=dataset_path,
        bench_regime_path=regime_path if regime_path.is_file() else None,
    )
    eff_end = market.dates[-1].strftime("%Y-%m-%d")
    eval_windows = build_eval_windows(eff_end)
    win_23_key = f"2023-{eff_end[:4]}"
    regimes = compute_regime_exposures(market.bench_regime)

    print("[FullSuite] Loading v1 baseline & building zero-lookahead V2 ensembles...", flush=True)
    v1_sigs = load_v1_baseline_signals()
    ic_label = market.labels.get("y_5d_neut", market.labels["y_5d"])
    v2_sigs, blend_meta = build_v2_ensembles(gbdt_path, deep_path, label_5d=ic_label)

    # Strictly zero-OOS-tuning 50/50 cross-sectional percentile rank hybrid: Baseline v1 Rank50 + V2 v2_eq_rank
    hybrid_common = v1_sigs["v1_rank50"].index.intersection(v2_sigs["v2_eq_rank"].index)
    v1_r_hyb = cs_rank_pct(v1_sigs["v1_rank50"].loc[hybrid_common])
    v2_r_hyb = cs_rank_pct(v2_sigs["v2_eq_rank"].loc[hybrid_common])
    v2_hybrid_50_50 = 0.5 * v1_r_hyb + 0.5 * v2_r_hyb
    v2_sigs["v2_hybrid_50_50"] = v2_hybrid_50_50

    # Daily cross-sectional rank correlations (v1 vs v2, hybrid vs v1, hybrid vs v2)
    hyb_df = pd.DataFrame({"v1": v1_r_hyb, "v2": v2_r_hyb, "hyb": v2_hybrid_50_50})
    corr_v1_v2 = hyb_df.groupby(level=0).apply(lambda g: g["v1"].corr(g["v2"], method="spearman")).dropna()
    corr_hyb_v1 = hyb_df.groupby(level=0).apply(lambda g: g["hyb"].corr(g["v1"], method="spearman")).dropna()
    corr_hyb_v2 = hyb_df.groupby(level=0).apply(lambda g: g["hyb"].corr(g["v2"], method="spearman")).dropna()
    blend_meta["hybrid_50_50_audit"] = {
        "formula": "0.5 * cs_rank_pct(v1_rank50) + 0.5 * cs_rank_pct(v2_eq_rank)",
        "tuned_on_oos": False,
        "parameter_origin": "fixed_50_50_zero_tuning",
        "common_rows": int(len(hybrid_common)),
        "mean_daily_rank_corr_v1_vs_v2": round(float(corr_v1_v2.mean()), 4),
        "mean_daily_rank_corr_v1_vs_v2_is": round(float(corr_v1_v2.loc[:IS_END_DATE].mean()), 4),
        "mean_daily_rank_corr_v1_vs_v2_oos": round(float(corr_v1_v2.loc[OOS_START_DATE:].mean()), 4),
        "mean_daily_rank_corr_hybrid_vs_v1": round(float(corr_hyb_v1.mean()), 4),
        "mean_daily_rank_corr_hybrid_vs_v2": round(float(corr_hyb_v2.mean()), 4),
    }

    # Precompute signal matrices
    sig_mats: dict[str, np.ndarray] = {}
    all_sigs: dict[str, pd.Series] = {**v1_sigs, **v2_sigs}
    for k, s in all_sigs.items():
        sig_mats[k] = signal_series_to_matrix(s, market)

    # Standard realistic execution config (close execution, 1x cost = 0.011% buy / 0.061% sell, 0bp slip for headline apples-to-apples with Qlib; plus 5bp & 10bp in stress tests!)
    # Wait: run main Track A/B comparison at BOTH 0bp slip (exact v1 Qlib cost basis) and 5bp realistic slip in stress tests,
    # OR let's run primary table at exact 1x fee (0bp slip, matching v1 Qlib backtest_rolling.py) AND include 5bp/10bp slip stress tests for all top candidates!
    # Even better: store BOTH `cost_1x` (0bp slip) as primary apples-to-apples with v1, AND run full stress matrix (5bp, 10bp, next_open, 50w/100w lots) on top Track A & Track B candidates!
    base_exec = ExecutionConfig(
        start_date="2020-01-02",
        end_date=eff_end,
        initial_cash=100_000_000.0,
        deal_price="close",
        open_cost=0.00011,
        close_cost=0.00061,
        slippage_bps=0.0,
        lot_mode="none",
        cash_yield_annual=0.0,
        forbid_all_limit=False,
        risk_degree=0.98,
    )

    results_store: dict[str, dict[str, Any]] = {}

    def _record(category: str, key: str, sig_key: str, res: SimulationResult) -> None:
        _attach_signal_ic(res.metrics_by_window, all_sigs[sig_key], market.labels)
        results_store[key] = {
            "category": category,
            "name": res.name,
            "signal": sig_key,
            "meta": res.meta,
            "windows": res.metrics_by_window,
        }
        m20 = res.metrics_by_window.get("2020-2026", {})
        m23 = res.metrics_by_window.get("2023-2026", {})
        m25 = res.metrics_by_window.get("2025", {})
        print(
            f"  [{category:<10s}] {key:<42s} | "
            f"20-26: ret={m20.get('tot_ret',0)*100:+6.1f}% sh={m20.get('sharpe',0):.2f} ir={m20.get('ir',0):.2f} mdd={m20.get('mdd',0)*100:+6.1f}% | "
            f"23-26: ret={m23.get('tot_ret',0)*100:+6.1f}% ex={m23.get('ann_excess',0)*100:+5.1f}% ir={m23.get('ir',0):.2f} mdd={m23.get('mdd',0)*100:+6.1f}% | "
            f"25ex={m25.get('ann_excess',0)*100:+6.1f}% to={m23.get('turnover_daily_2way',0)*100:4.1f}%",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 1) Baseline v1 (exact same execution engine!)
    # ------------------------------------------------------------------
    print("\n[1/5] Running Baseline v1 strategies...", flush=True)
    v1_specs = [
        ("v1_rank50_top50_h1", "Baseline v1 Rank50 (Top50/Drop5/h1)", "v1_rank50", TopKConfig(topk=50, n_drop=5, hold_thresh=1, rebalance_period=1)),
        ("v1_rank50_top50_h5", "Baseline v1 Rank50 (Top50/Drop5/h5)", "v1_rank50", TopKConfig(topk=50, n_drop=5, hold_thresh=5, rebalance_period=1)),
        ("v1_rank50_top20_h5", "Baseline v1 Rank50 (Top20/Drop2/h5)", "v1_rank50", TopKConfig(topk=20, n_drop=2, hold_thresh=5, rebalance_period=1)),
        ("v1_zscore70_top50_h5", "Baseline v1 ZScore70 (Top50/Drop5/h5)", "v1_zscore70", TopKConfig(topk=50, n_drop=5, hold_thresh=5, rebalance_period=1)),
    ]
    for key, label, skey, ctor in v1_specs:
        res = run_simulation(label, market, sig_mats[skey], ctor, base_exec, meta={"ctor": asdict(ctor), "exec": asdict(base_exec)})
        _record("baseline_v1", key, skey, res)

    # ------------------------------------------------------------------
    # 2) Ensemble Blend Comparison (on Top50/Drop5/h5 & Top20/Drop2/h5)
    # ------------------------------------------------------------------
    print("\n[2/5] Comparing V2 Ensemble Blends & Single Families...", flush=True)
    blend_keys = ["v2_eq_rank", "v2_eq_zscore", "v2_icir_is_only", "v2_gbdt_only", "v2_deep_only"]
    best_blend_key = "v2_eq_zscore"
    best_blend_is_ir = -1e9
    blend_is_selection: list[dict[str, Any]] = []

    for bkey in blend_keys:
        ctor50 = TopKConfig(topk=50, n_drop=5, hold_thresh=5, rebalance_period=1)
        res = run_simulation(f"V2 {bkey} (Top50/Drop5/h5)", market, sig_mats[bkey], ctor50, base_exec, meta={"ctor": asdict(ctor50), "exec": asdict(base_exec)})
        _record("v2_blends", f"trackA_{bkey}_top50_h5", bkey, res)
        if bkey in ("v2_eq_rank", "v2_eq_zscore", "v2_icir_is_only"):
            is_ir = float(res.metrics_by_window["2020-2022"]["ir"])
            blend_is_selection.append({"blend": bkey, "is_2020_2022_ir": round(is_ir, 4)})
            if is_ir > best_blend_is_ir:
                best_blend_is_ir = is_ir
                best_blend_key = bkey

    print(f"  -> Selected primary V2 ensemble strictly on 2020-2022 IS IR: {best_blend_key} (IS IR={best_blend_is_ir:.4f})", flush=True)

    # ------------------------------------------------------------------
    # 3) Track A — 4 Portfolio Constructors (on primary V2 blend + eq_rank)
    # ------------------------------------------------------------------
    print("\n[3/5] Running Track A (100% Invested) Portfolio Constructors...", flush=True)
    # Strict IS-only selection of CVXPY lambda
    cvx_gamma = 6.0
    lam_star, cvx_is_audit = select_cvxpy_lambda_is_only(market, sig_mats[best_blend_key], gamma=cvx_gamma)
    print(f"  -> CVXPY turnover penalty λ* frozen on 2020-2022 IS only: λ*={lam_star} (gamma={cvx_gamma})", flush=True)

    track_a_ctors: list[tuple[str, str, TopKConfig | CVXPYConfig]] = [
        ("top50_h5", "Top50/Drop5/hold5", TopKConfig(topk=50, n_drop=5, hold_thresh=5, rebalance_period=1)),
        ("top20_h5", "Top20/Drop2/hold5", TopKConfig(topk=20, n_drop=2, hold_thresh=5, rebalance_period=1)),
        ("weekly_top20", "Weekly Top20 (5d/Drop5)", TopKConfig(topk=20, n_drop=5, hold_thresh=1, rebalance_period=5)),
        ("cvxpy_ind_neut", f"CVXPY Ind-Neutral (cap5%, ind±5%, λ={lam_star})", CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=lam_star, gamma=cvx_gamma)),
    ]

    # Run all 4 constructors on primary blend (and also on v2_eq_rank if different, so both zero-param & ICIR are shown!)
    eval_blends = [best_blend_key] + ([b for b in ("v2_eq_rank", "v2_icir_is_only") if b != best_blend_key][:1])
    for bkey in eval_blends:
        for cname, clabel, ctor in track_a_ctors:
            key = f"trackA_{bkey}_{cname}"
            if key in results_store:
                results_store[key]["category"] = "track_a"
                continue
            res = run_simulation(
                f"Track A | {bkey} | {clabel}",
                market,
                sig_mats[bkey],
                ctor,
                base_exec,
                meta={"ctor": asdict(ctor), "exec": asdict(base_exec), "track": "A"},
            )
            _record("track_a", key, bkey, res)

    # Also run CVXPY on Baseline v1 (Rank50) to isolate alpha improvement vs portfolio construction improvement!
    v1_cvx_ctor = CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=lam_star, gamma=cvx_gamma)
    res_v1_cvx = run_simulation(
        f"Baseline v1 Rank50 | CVXPY Ind-Neutral (λ={lam_star})",
        market,
        sig_mats["v1_rank50"],
        v1_cvx_ctor,
        base_exec,
        meta={"ctor": asdict(v1_cvx_ctor), "exec": asdict(base_exec)},
    )
    _record("baseline_v1", "v1_rank50_cvxpy_ind_neut", "v1_rank50", res_v1_cvx)

    # Strictly zero-OOS-tuning v2_hybrid_50_50 (50% Baseline v1 Rank50 + 50% V2 v2_eq_rank) on Track A
    for cname, clabel, ctor in [
        ("cvxpy_ind_neut", f"CVXPY Ind-Neutral (cap5%, ind±5%, λ={lam_star})", CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=lam_star, gamma=cvx_gamma)),
        ("top50_h5", "Top50/Drop5/hold5", TopKConfig(topk=50, n_drop=5, hold_thresh=5, rebalance_period=1)),
        ("top20_h5", "Top20/Drop2/hold5", TopKConfig(topk=20, n_drop=2, hold_thresh=5, rebalance_period=1)),
    ]:
        res = run_simulation(
            f"Track A | v2_hybrid_50_50 | {clabel}",
            market,
            sig_mats["v2_hybrid_50_50"],
            ctor,
            base_exec,
            meta={"ctor": asdict(ctor), "exec": asdict(base_exec), "track": "A", "hybrid": True},
        )
        _record("track_a", f"trackA_v2_hybrid_50_50_{cname}", "v2_hybrid_50_50", res)

    # ------------------------------------------------------------------
    # 4) Track B — Absolute-Return Steady Alpha (Track A alpha + Causal Regime Overlay)
    # ------------------------------------------------------------------
    print("\n[4/5] Running Track B (Regime Overlays × Cash Yield 0% & 2%)...", flush=True)
    # Apply all 3 causal overlays to BOTH our institutional Track A (CVXPY Ind-Neutral) AND personal live-friendly Track A (Top20/Drop2/h5 & Weekly Top20)
    track_b_bases: list[tuple[str, str, TopKConfig | CVXPYConfig]] = [
        ("cvxpy_ind_neut", "CVXPY Ind-Neutral", CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=lam_star, gamma=cvx_gamma)),
        ("top20_h5", "Top20/Drop2/h5", TopKConfig(topk=20, n_drop=2, hold_thresh=5, rebalance_period=1)),
        ("weekly_top20", "Weekly Top20", TopKConfig(topk=20, n_drop=5, hold_thresh=1, rebalance_period=5)),
    ]

    for bname, blabel, ctor in track_b_bases:
        for rname, (exp_arr, rmeta) in regimes.items():
            for cy in (0.0, 0.02):
                cy_tag = "cy0" if cy == 0.0 else "cy2"
                exec_b = ExecutionConfig(
                    start_date=base_exec.start_date,
                    end_date=base_exec.end_date,
                    initial_cash=base_exec.initial_cash,
                    deal_price="close",
                    open_cost=base_exec.open_cost,
                    close_cost=base_exec.close_cost,
                    slippage_bps=0.0,
                    lot_mode="none",
                    cash_yield_annual=cy,
                    forbid_all_limit=False,
                    risk_degree=base_exec.risk_degree,
                )
                key = f"trackB_{best_blend_key}_{bname}_{rname}_{cy_tag}"
                res = run_simulation(
                    f"Track B | {blabel} + {rname} (cash={int(cy*100)}%)",
                    market,
                    sig_mats[best_blend_key],
                    ctor,
                    exec_b,
                    regime_exposure=exp_arr,
                    meta={"ctor": asdict(ctor), "exec": asdict(exec_b), "regime": rname, "regime_meta": rmeta, "track": "B"},
                )
                _record("track_b", key, best_blend_key, res)

    # Track B for v2_hybrid_50_50 (CVXPY + trend_vol_light and trend_breadth_step, 0% & 2% cash)
    hyb_cvx_ctor = CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=lam_star, gamma=cvx_gamma)
    for rname in ("trend_vol_light", "trend_breadth_step"):
        exp_arr, rmeta = regimes[rname]
        for cy in (0.0, 0.02):
            cy_tag = "cy0" if cy == 0.0 else "cy2"
            exec_b = ExecutionConfig(
                start_date=base_exec.start_date,
                end_date=base_exec.end_date,
                initial_cash=base_exec.initial_cash,
                deal_price="close",
                open_cost=base_exec.open_cost,
                close_cost=base_exec.close_cost,
                slippage_bps=0.0,
                lot_mode="none",
                cash_yield_annual=cy,
                forbid_all_limit=False,
                risk_degree=base_exec.risk_degree,
            )
            key = f"trackB_v2_hybrid_50_50_cvxpy_ind_neut_{rname}_{cy_tag}"
            res = run_simulation(
                f"Track B | Hybrid50/50 CVXPY + {rname} (cash={int(cy*100)}%)",
                market,
                sig_mats["v2_hybrid_50_50"],
                hyb_cvx_ctor,
                exec_b,
                regime_exposure=exp_arr,
                meta={"ctor": asdict(hyb_cvx_ctor), "exec": asdict(exec_b), "regime": rname, "regime_meta": rmeta, "track": "B", "hybrid": True},
            )
            _record("track_b", key, "v2_hybrid_50_50", res)

    # ------------------------------------------------------------------
    # 5) Mandatory Stress Tests for Top Track A & Top Track B candidates
    # ------------------------------------------------------------------
    print("\n[5/5] Running Mandatory Stress Tests (next_open, 1x/2x slip, 50万/100万 whole-lot)...", flush=True)
    # Pick top Track B regime strictly by 2020-2022 IS Calmar (zero OOS peeking!)
    best_regime_name = "trend_vol_light"
    best_regime_is_calmar = -1e9
    regime_is_selection: list[dict[str, Any]] = []
    for rname in regimes:
        k_check = f"trackB_{best_blend_key}_cvxpy_ind_neut_{rname}_cy2"
        m_is = results_store[k_check]["windows"]["2020-2022"]
        cal_is = float(m_is["calmar"])
        regime_is_selection.append({"regime": rname, "is_2020_2022_calmar": round(cal_is, 4), "is_2020_2022_mdd": round(float(m_is["mdd"]), 4)})
        if cal_is > best_regime_is_calmar:
            best_regime_is_calmar = cal_is
            best_regime_name = rname
    print(f"  -> Selected primary Track B regime strictly on 2020-2022 IS Calmar: {best_regime_name} (IS Calmar={best_regime_is_calmar:.3f})", flush=True)

    other_regime = "trend_breadth_step" if best_regime_name != "trend_breadth_step" else "trend_vol_light"
    stress_candidates: list[tuple[str, str, str, TopKConfig | CVXPYConfig, np.ndarray | None, float]] = [
        ("baseline_v1_top50_h1", "Baseline v1 Rank50 (Top50/Drop5/h1)", "v1_rank50", TopKConfig(topk=50, n_drop=5, hold_thresh=1, rebalance_period=1), None, 0.0),
        ("trackA_cvxpy", f"Track A CVXPY ({best_blend_key})", best_blend_key, CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=lam_star, gamma=cvx_gamma), None, 0.0),
        ("trackA_top20_h5", f"Track A Top20/h5 ({best_blend_key})", best_blend_key, TopKConfig(topk=20, n_drop=2, hold_thresh=5, rebalance_period=1), None, 0.0),
        ("trackA_weekly_top20", f"Track A Weekly Top20 ({best_blend_key})", best_blend_key, TopKConfig(topk=20, n_drop=5, hold_thresh=1, rebalance_period=5), None, 0.0),
        ("trackB_cvxpy_cy2", f"Track B CVXPY+{best_regime_name} (2% cash)", best_blend_key, CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=lam_star, gamma=cvx_gamma), regimes[best_regime_name][0], 0.02),
        ("trackB_cvxpy_alt_cy2", f"Track B CVXPY+{other_regime} (2% cash)", best_blend_key, CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=lam_star, gamma=cvx_gamma), regimes[other_regime][0], 0.02),
        ("trackB_top20_cy2", f"Track B Top20/h5+{best_regime_name} (2% cash)", best_blend_key, TopKConfig(topk=20, n_drop=2, hold_thresh=5, rebalance_period=1), regimes[best_regime_name][0], 0.02),
        ("trackA_hybrid_cvxpy", "Track A Hybrid50/50 CVXPY", "v2_hybrid_50_50", CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=lam_star, gamma=cvx_gamma), None, 0.0),
        ("trackB_hybrid_cvxpy_vol_cy2", "Track B Hybrid50/50 CVXPY+trend_vol_light (2% cash)", "v2_hybrid_50_50", CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=lam_star, gamma=cvx_gamma), regimes["trend_vol_light"][0], 0.02),
        ("trackB_hybrid_cvxpy_step_cy2", "Track B Hybrid50/50 CVXPY+trend_breadth_step (2% cash)", "v2_hybrid_50_50", CVXPYConfig(max_weight=0.05, ind_active_cap=0.05, lam=lam_star, gamma=cvx_gamma), regimes["trend_breadth_step"][0], 0.02),
    ]

    stress_scenarios: list[tuple[str, dict[str, Any]]] = [
        ("close_0bp", {"deal_price": "close", "slippage_bps": 0.0, "lot_mode": "none", "initial_cash": 100_000_000.0}),
        ("close_5bp", {"deal_price": "close", "slippage_bps": 5.0, "lot_mode": "none", "initial_cash": 100_000_000.0}),
        ("close_10bp_2x", {"deal_price": "close", "slippage_bps": 10.0, "lot_mode": "none", "initial_cash": 100_000_000.0}),
        ("open_0bp", {"deal_price": "open", "slippage_bps": 0.0, "lot_mode": "none", "initial_cash": 100_000_000.0}),
        ("open_5bp", {"deal_price": "open", "slippage_bps": 5.0, "lot_mode": "none", "initial_cash": 100_000_000.0}),
        ("open_10bp_2x", {"deal_price": "open", "slippage_bps": 10.0, "lot_mode": "none", "initial_cash": 100_000_000.0}),
        ("lot_50w_close_5bp", {"deal_price": "close", "slippage_bps": 5.0, "lot_mode": "real_100", "initial_cash": 500_000.0}),
        ("lot_100w_close_5bp", {"deal_price": "close", "slippage_bps": 5.0, "lot_mode": "real_100", "initial_cash": 1_000_000.0}),
        ("lot_50w_open_5bp", {"deal_price": "open", "slippage_bps": 5.0, "lot_mode": "real_100", "initial_cash": 500_000.0}),
        ("lot_100w_open_5bp", {"deal_price": "open", "slippage_bps": 5.0, "lot_mode": "real_100", "initial_cash": 1_000_000.0}),
    ]

    stress_results: dict[str, dict[str, Any]] = {}
    for cid, clabel, csig_key, ctor, reg_arr, cy in stress_candidates:
        stress_results[cid] = {"label": clabel, "signal": csig_key, "scenarios": {}}
        for sname, s_kwargs in stress_scenarios:
            ec = ExecutionConfig(
                start_date="2020-01-02",
                end_date=eff_end,
                open_cost=0.00011,
                close_cost=0.00061,
                cash_yield_annual=cy,
                forbid_all_limit=False,
                risk_degree=0.98,
                **s_kwargs,
            )
            res = run_simulation(f"{clabel} [{sname}]", market, sig_mats[csig_key], ctor, ec, regime_exposure=reg_arr)
            stress_results[cid]["scenarios"][sname] = {
                "exec": asdict(ec),
                "windows": res.metrics_by_window,
            }
            m23 = res.metrics_by_window[win_23_key]
            print(
                f"  [stress    ] {cid:<20s} | {sname:<18s} | {win_23_key}: ret={m23['tot_ret']*100:+6.1f}% ex={m23['ann_excess']*100:+5.1f}% "
                f"sh={m23['sharpe']:.2f} ir={m23['ir']:.2f} mdd={m23['mdd']*100:+6.1f}% cal={m23['calmar']:.2f} to={m23['turnover_daily_2way']*100:4.1f}%",
                flush=True,
            )

    # Regime exposure diagnostics (strictly on T-1 shifted exposure actually used in trading)
    regime_stats: dict[str, Any] = {}
    for rname, (exp_arr, rmeta) in regimes.items():
        s_exp = pd.Series(exp_arr, index=market.dates).shift(1)
        regime_stats[rname] = {
            **rmeta,
            "avg_exposure_2020_latest": round(float(s_exp.loc["2020-01-02":eff_end].mean()), 4),
            "avg_exposure_2020_2022": round(float(s_exp.loc["2020-01-02":"2022-12-30"].mean()), 4),
            "avg_exposure_2023_latest": round(float(s_exp.loc["2023-01-03":eff_end].mean()), 4),
            "pct_cash_full_2023_latest": round(float((s_exp.loc["2023-01-03":eff_end] <= 1e-6).mean()), 4),
            "yearly_avg_exposure": {
                yr: round(float(s_exp.loc[s_dt:e_dt].mean()), 4)
                for yr, s_dt, e_dt in eval_windows
                if len(yr) == 4
            },
        }

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t_start, 2),
        "causality_and_anti_leakage": {
            "signal_shift": "T-day close signal -> T+1 trade (strictly uses signal[t-1] on day t)",
            "regime_shift": "T-day close market state -> T+1 exposure (strictly uses regime[t-1] on day t)",
            "t_plus_1_holding_enforced": True,
            "limit_up_blocks_buy": True,
            "limit_down_blocks_sell": True,
            "suspended_blocks_all": True,
            "is_window_for_all_selection": ["2020-01-02", IS_END_DATE],
            "oos_window_strictly_untouched": [OOS_START_DATE, eff_end],
            "primary_v2_blend_selected_on_is": best_blend_key,
            "blend_is_selection_table": blend_is_selection,
            "cvxpy_lambda_selected_on_is": lam_star,
            "cvxpy_is_selection_table": cvx_is_audit,
            "primary_track_b_regime_selected_on_is": best_regime_name,
            "regime_is_selection_table": regime_is_selection,
        },
        "ensemble_audit": blend_meta,
        "regime_overlays": regime_stats,
        "execution_defaults": asdict(base_exec),
        "strategies": results_store,
        "stress_tests": stress_results,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n[FullSuite] Saved summary JSON to {summary_path} (elapsed={summary['elapsed_sec']}s)", flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CSI 300 V2 Dual-Track Backtest & Regime Suite")
    p.add_argument("--mode", choices=["dry-run", "full"], default="full")
    p.add_argument("--cache-dir", type=Path, default=V2_CACHE_DIR)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "dry-run":
        run_v1_dry_run(output_dir=args.output_dir.expanduser())
    else:
        run_full_suite(v2_cache_dir=args.cache_dir.expanduser(), output_dir=args.output_dir.expanduser())


if __name__ == "__main__":
    main()
