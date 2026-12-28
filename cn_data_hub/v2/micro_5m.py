"""Stream-Batch Isomorphic 5-Minute Microstructure Lake (Bronze -> Silver -> Gold ``fg_micro_5m``).

Three-layer architecture for A-share 5-minute K-lines:
  - **Bronze** (``~/.qlib/bronze/bars_5m/``): permanent local raw 5m Parquet archive (2011..2025 yearly +
    2026-01.. monthly; NEVER uploaded to Google Drive by ``cloud.py``).
  - **Silver** (``hub_v2/silver/micro_5m_daily/year=YYYY[_ytd].parquet``): per-(date, code) 18 daily
    5m microstructure raw features + 19 intraday price/VWAP/turnover checkpoints (synced with Hub-v2).
  - **Gold** (``hub_v2/features/fg_micro_5m/year=YYYY[_ytd].parquet``): strictly causal 18-column
    production + research feature group (including the 8 strictly IS-locked ``M2 MicroSoft`` factors).

Hard mathematical guarantees:
  - **Zero ``import qlib``** dependency.
  - **Exact 0-ULP Truncation Invariance** (``max_abs_diff == 0.0``): fixed-length backward window
    accumulation over ``[t - win + 1 .. t]`` depends strictly on the stock's own trailing ``win`` rows.
  - **Exact 0-ULP Stream-Batch Isomorphism** (``max_abs_diff == 0.0``): ``build_all_micro_5m`` and
    day-by-day ``update_daily_micro_5m`` share the exact same ``(N, 48)`` vectorized aggregator and
    fixed-window causal rolling kernel.
"""

from __future__ import annotations

import base64
import gc
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cn_data_hub import io as hub_io
from .contract import (
    DATE_ARROW_TYPE,
    DEFAULT_BRONZE_5M_DIR,
    DEFAULT_HOT_YEAR,
    default_hot_year,
    read_year_shards_dedup_arrow,
    DEFAULT_HUB_ROOT,
    SILVER_MICRO_5M_DAILY_RELPATH,
    list_shards_for_range,
    shard_filename,
    utc_now_iso,
    write_parquet_zstd_atomic,
)

UTC8_MS = 8 * 3600 * 1000
DAY_MS = 86400 * 1000
FIVE_MIN_MS = 5 * 60 * 1000

# Canonical 48 right-closed A-share 5m bar minutes: 09:35..11:30 (24) + 13:05..15:00 (24)
CANON_5M_MINS: np.ndarray = np.array(
    list(range(9 * 60 + 35, 11 * 60 + 35, 5)) + list(range(13 * 60 + 5, 15 * 60 + 5, 5)),
    dtype=np.int16,
)
assert len(CANON_5M_MINS) == 48

LEFT_CLOSED_5M_MINS: np.ndarray = CANON_5M_MINS - 5

MICRO_5M_DAILY_RAW_FEATS: tuple[str, ...] = (
    "m5_rv",
    "m5_down_vol_share",
    "m5_rsj",
    "m5_skew",
    "m5_open30_ret",
    "m5_tail30_ret",
    "m5_am_pm_diff",
    "m5_open30_amt_share",
    "m5_tail30_amt_share",
    "m5_smart_money_q",
    "m5_vol_ret_corr",
    "m5_amt_hhi",
    "m5_zero_bar_ratio",
    "m5_amihud",
    "m5_close_vs_vwap",
    "m5_close_vs_vwap_rng",
    "m5_max_bar_ret",
    "m5_min_bar_ret",
)

MICRO_5M_CHECKPOINT_COLS: tuple[str, ...] = (
    "m5_open",
    "m5_close",
    "m5_vwap",
    "m5_tot_amt",
    "m5_c_0935",
    "m5_c_0945",
    "m5_c_1000",
    "m5_c_1030",
    "m5_c_1130",
    "m5_c_1430",
    "m5_c_1455",
    "m5_vwap_0935_0945",
    "m5_vwap_0935_1000",
    "m5_vwap_1430_1455",
    "m5_amt_0935",
    "m5_amt_0935_0945",
    "m5_amt_0935_1000",
    "m5_amt_1430_1455",
    "m5_amt_up_to_1430",
)

MICRO_5M_EXTRA_CHECKPOINT_COLS: tuple[str, ...] = (
    "m5_amt_up_to_1030",
)

SILVER_MICRO_5M_DAILY_COLS: tuple[str, ...] = (
    "date",
    "code",
) + MICRO_5M_DAILY_RAW_FEATS + MICRO_5M_CHECKPOINT_COLS + MICRO_5M_EXTRA_CHECKPOINT_COLS

SILVER_MICRO_5M_DAILY_SCHEMA = pa.schema(
    [pa.field("date", DATE_ARROW_TYPE), pa.field("code", pa.string())]
    + [
        pa.field(c, pa.float32())
        for c in MICRO_5M_DAILY_RAW_FEATS + MICRO_5M_CHECKPOINT_COLS + MICRO_5M_EXTRA_CHECKPOINT_COLS
    ]
)

# Strictly IS-locked (2020-2022) 8 zero-ML M2 MicroSoft mine-sweeping factors (all sign = -1)
MICRO_5M_CORE8_COLS: tuple[str, ...] = (
    "m5_amt_hhi_1d",
    "m5_tail30_ret_1d",
    "m5_skew_1d",
    "m5_close_vs_vwap_1d",
    "m5_zero_bar_ratio_1d",
    "m5_rsj_1d",
    "m5_tail30_amt_share_20d",
    "m5_max_bar_ret_5d",
)

# Additional compact high-value 5m research columns co-stored in Gold fg_micro_5m
MICRO_5M_EXTRA_COLS: tuple[str, ...] = (
    "m5_rv_1d",
    "m5_rv_5d",
    "m5_rv_20d",
    "m5_rv_ratio_5_20",
    "m5_amt_hhi_5d",
    "m5_open30_amt_share_20d",
    "m5_tail_vs_open_20d",
    "m5_amihud_1d",
    "m5_vol_ret_corr_1d",
    "m5_smart_money_q_5d",
)

FG_MICRO_5M_COLS: tuple[str, ...] = MICRO_5M_CORE8_COLS + MICRO_5M_EXTRA_COLS

FG_MICRO_5M_SCHEMA = pa.schema(
    [pa.field("date", DATE_ARROW_TYPE), pa.field("code", pa.string())]
    + [pa.field(c, pa.float32()) for c in FG_MICRO_5M_COLS]
)

BRONZE_5M_SCHEMA = pa.schema(
    [
        pa.field("ts", pa.int64()),
        pa.field("symbol", pa.string()),
        pa.field("open", pa.float64()),
        pa.field("high", pa.float64()),
        pa.field("low", pa.float64()),
        pa.field("close", pa.float64()),
        pa.field("volume", pa.float64()),
        pa.field("amount", pa.float64()),
    ]
)

MICRO_5M_META_FILENAME = "micro_5m_meta.json"
_YEARLY_PACK_RE = re.compile(r"^(\d{4})\.parquet$")
_MONTHLY_PACK_RE = re.compile(r"^(\d{4})-(\d{2})\.parquet$")


def is_ashare_hub_code(code: str) -> bool:
    """Return True strictly for Shanghai/Shenzhen A-shares (SH6 / SZ0 / SZ3), excluding B-shares & BSE."""
    return len(code) == 8 and (
        code.startswith("SH6") or code.startswith("SZ0") or code.startswith("SZ3")
    )


def is_etf_hub_code(code: str) -> bool:
    """Return True for Shanghai/Shenzhen exchange-traded funds (SH51 / SH56 / SH58 / SZ15)."""
    return len(code) == 8 and (
        code.startswith("SH51")
        or code.startswith("SH56")
        or code.startswith("SH58")
        or code.startswith("SZ15")
    )


def map_symbol_to_hub_code(sym: str) -> str:
    """Normalize ``000001.XSHE`` / ``000001.SZ`` / ``600000.XSHG`` / ``SH600000`` -> ``SH/SZ + 6 digits``."""
    s = str(sym).strip().upper()
    if s.endswith(".XSHE"):
        return "SZ" + s[:-5]
    if s.endswith(".XSHG"):
        return "SH" + s[:-5]
    if "." in s:
        left, right = s.split(".", 1)
        if right in ("SH", "SZ", "BJ") and len(left) == 6 and left.isdigit():
            return f"{right}{left}"
        if left in ("SH", "SZ", "BJ") and len(right) == 6 and right.isdigit():
            return f"{left}{right}"
    return s


def hub_code_to_bronze_symbol(code: str) -> str:
    """Convert ``SH600000`` / ``SZ000001`` to ``600000.XSHG`` / ``000001.XSHE`` for canonical Bronze files."""
    hc = map_symbol_to_hub_code(code)
    if len(hc) == 8 and hc.startswith("SH"):
        return f"{hc[2:]}.XSHG"
    if len(hc) == 8 and hc.startswith("SZ"):
        return f"{hc[2:]}.XSHE"
    return hc


def _detect_left_closed_shift_ms(min_of_day: np.ndarray, shift_plus_5min: bool | None) -> int:
    """Auto-detect whether timestamps are left-closed (09:30..14:55 -> +5m) or right-closed (09:35..15:00 -> 0)."""
    if shift_plus_5min is True:
        return FIVE_MIN_MS
    if shift_plus_5min is False:
        return 0
    if len(min_of_day) == 0:
        return 0
    # Scan full array (int16 vectorized scan takes <1ms for 1M rows) to avoid auction-bar sampling traps
    has_0930 = bool(np.any(min_of_day == 9 * 60 + 30))
    has_1500 = bool(np.any(min_of_day == 15 * 60))
    if has_0930 and not has_1500:
        return FIVE_MIN_MS
    if has_0930 and has_1500:
        print(
            "[micro_5m][WARN] Detected both 09:30 and 15:00 bars (likely right-closed feed with auction bar); "
            "keeping shift=0 and filtering to canonical 48 bars.",
            file=sys.stderr,
            flush=True,
        )
    return 0


def compute_daily_micro_5m_from_48(
    dates_pd: pd.DatetimeIndex,
    codes_arr: np.ndarray,
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
) -> pd.DataFrame:
    """Vectorized strictly within-day 5m microstructure + checkpoint computation on ``(N, 48)`` matrices."""
    n = int(o.shape[0])
    if n == 0:
        return pd.DataFrame({col: pd.Series(dtype="object" if col == "code" else ("datetime64[ns]" if col == "date" else "float32")) for col in SILVER_MICRO_5M_DAILY_COLS})
    if o.shape != (n, 48):
        raise ValueError(f"Expected (N, 48) matrices, got {o.shape}")

    a = np.where(np.isfinite(a) & (a > 0.0), a, 0.0)
    v = np.where(np.isfinite(v) & (v > 0.0), v, 0.0)
    tot_amt = np.sum(a, axis=1)
    tot_vol = np.sum(v, axis=1)
    # Retain morning-halted days (e.g. 09:30-10:30 temporary halt where o[:, 0] == 0 or NaN)
    # whenever the day has positive total volume/turnover and a valid afternoon close!
    valid_day = np.isfinite(c[:, 47]) & (c[:, 47] > 0.0) & (tot_amt > 0.0) & (tot_vol > 0.0)

    if not np.all(valid_day):
        dates_pd = dates_pd[valid_day]
        codes_arr = codes_arr[valid_day]
        o, h, l, c, v, a = (
            o[valid_day],
            h[valid_day],
            l[valid_day],
            c[valid_day],
            v[valid_day],
            a[valid_day],
        )
        tot_amt = tot_amt[valid_day]
        tot_vol = tot_vol[valid_day]
        n = int(o.shape[0])
        if n == 0:
            return pd.DataFrame({col: pd.Series(dtype="object" if col == "code" else ("datetime64[ns]" if col == "date" else "float32")) for col in SILVER_MICRO_5M_DAILY_COLS})

    # Sanitize non-positive prices and mask any leading halted slots (< first traded bar of the day)
    # to NaN so future resumption prices NEVER leak backward into morning 09:35..10:30 checkpoints.
    o = np.where(np.isfinite(o) & (o > 0.0), o, np.nan)
    h = np.where(np.isfinite(h) & (h > 0.0), h, np.nan)
    l = np.where(np.isfinite(l) & (l > 0.0), l, np.nan)
    c = np.where(np.isfinite(c) & (c > 0.0), c, np.nan)

    traded_mask = ((a > 0.0) | (v > 0.0)) & np.isfinite(c)
    has_traded = np.any(traded_mask, axis=1)
    first_slot_arr = np.where(has_traded, np.argmax(traded_mask, axis=1), 0)
    if np.any(first_slot_arr > 0):
        slot_grid = np.arange(48, dtype=np.int32)[None, :]
        pre_resume = slot_grid < first_slot_arr[:, None]
        o = np.where(pre_resume, np.nan, o)
        h = np.where(pre_resume, np.nan, h)
        l = np.where(pre_resume, np.nan, l)
        c = np.where(pre_resume, np.nan, c)

    row_idx = np.arange(n, dtype=np.int32)
    first_o_cand = o[row_idx, first_slot_arr]
    first_c_cand = c[row_idx, first_slot_arr]
    first_open = np.where(np.isfinite(first_o_cand) & (first_o_cand > 0.0), first_o_cand, first_c_cand)

    # Within-day 5m log returns: first active bar = log(c_first / o_first), bar i > first = log(c_i / c_{i-1})
    prev_c = np.empty_like(c)
    prev_c[:, 0] = o[:, 0]
    prev_c[:, 1:] = c[:, :-1]
    if np.any(first_slot_arr > 0):
        prev_c[row_idx, first_slot_arr] = first_open
    r = np.zeros_like(c)
    vp = np.isfinite(prev_c) & (prev_c > 0.0) & np.isfinite(c) & (c > 0.0)
    np.divide(c, prev_c, out=r, where=vp)
    np.log(r, out=r, where=vp)
    r[~vp] = 0.0

    r2 = r * r
    rv = np.sum(r2, axis=1)
    r2_pos = np.sum(np.where(r > 0.0, r2, 0.0), axis=1)
    r2_neg = np.sum(np.where(r < 0.0, r2, 0.0), axis=1)
    down_vol_share = r2_neg / (rv + 1e-12)
    rsj = (r2_pos - r2_neg) / (rv + 1e-12)

    r_mu = np.mean(r, axis=1, keepdims=True)
    r_cent = r - r_mu
    r_std = np.std(r, axis=1)
    skew = np.where(r_std > 1e-9, np.mean(r_cent ** 3, axis=1) / (r_std ** 3 + 1e-12), 0.0)

    # Amount-weighted 5m close VWAP (guard NaN * 0.0 on halted morning slots!)
    c_zero_safe = np.where(np.isfinite(c), c, 0.0)
    vwap_5m = np.sum(c_zero_safe * a, axis=1) / tot_amt
    day_hi = np.nanmax(h, axis=1)
    day_lo = np.nanmin(l, axis=1)
    close_vs_vwap = (c[:, 47] - vwap_5m) / (vwap_5m + 1e-9)
    close_vs_vwap_rng = (c[:, 47] - vwap_5m) / (day_hi - day_lo + 1e-9)

    if np.all(first_slot_arr == 0):
        open30_ret = c[:, 5] / o[:, 0] - 1.0
        am_ret = c[:, 23] / o[:, 0] - 1.0
    else:
        open30_ret = np.where(
            np.isfinite(c[:, 5]) & (c[:, 5] > 0.0) & np.isfinite(first_open) & (first_open > 0.0),
            c[:, 5] / np.where(np.isfinite(first_open) & (first_open > 0.0), first_open, 1.0) - 1.0,
            0.0,
        )
        am_ret = np.where(
            np.isfinite(c[:, 23]) & (c[:, 23] > 0.0) & np.isfinite(first_open) & (first_open > 0.0),
            c[:, 23] / np.where(np.isfinite(first_open) & (first_open > 0.0), first_open, 1.0) - 1.0,
            0.0,
        )
    tail30_ret = np.where(np.isfinite(o[:, 42]) & (o[:, 42] > 0.0), c[:, 47] / np.where(np.isfinite(o[:, 42]) & (o[:, 42] > 0.0), o[:, 42], 1.0) - 1.0, 0.0)
    pm_ret = np.where(np.isfinite(o[:, 24]) & (o[:, 24] > 0.0), c[:, 47] / np.where(np.isfinite(o[:, 24]) & (o[:, 24] > 0.0), o[:, 24], 1.0) - 1.0, 0.0)
    am_pm_diff = am_ret - pm_ret

    open30_amt_share = np.sum(a[:, 0:6], axis=1) / tot_amt
    tail30_amt_share = np.sum(a[:, 42:48], axis=1) / tot_amt

    # Smart money Q_smart
    s_metric = np.abs(r) / np.sqrt(np.maximum(a, 1.0))
    order = np.argsort(-s_metric, axis=1)
    a_sorted = np.take_along_axis(a, order, axis=1)
    c_sorted = np.take_along_axis(c_zero_safe, order, axis=1)
    cum_a = np.cumsum(a_sorted, axis=1)
    cum_prev = np.zeros_like(cum_a)
    cum_prev[:, 1:] = cum_a[:, :-1]
    smart_mask = cum_prev < (0.20 * tot_amt[:, None])
    smart_mask[:, 0] = True
    smart_amt = np.sum(np.where(smart_mask, a_sorted, 0.0), axis=1)
    vwap_smart = np.where(
        smart_amt > 0.0,
        np.sum(np.where(smart_mask, c_sorted * a_sorted, 0.0), axis=1) / np.maximum(smart_amt, 1e-9),
        vwap_5m,
    )
    smart_money_q = vwap_smart / (vwap_5m + 1e-9) - 1.0
    del s_metric, order, a_sorted, c_sorted, cum_a, cum_prev, smart_mask

    # Volume-return correlation: corr(r, log1p(max(a, 0)))
    la = np.log1p(np.maximum(a, 0.0))
    la_cent = la - np.mean(la, axis=1, keepdims=True)
    la_std = np.std(la, axis=1)
    cov = np.mean(r_cent * la_cent, axis=1)
    denom = r_std * la_std
    vol_ret_corr = np.where((r_std > 1e-9) & (la_std > 1e-9), cov / np.maximum(denom, 1e-12), 0.0)
    vol_ret_corr = np.clip(vol_ret_corr, -1.0, 1.0)
    del la, la_cent, r_cent

    # Liquidity concentration & dead-bar structure
    amt_shares = a / tot_amt[:, None]
    amt_hhi = np.sum(amt_shares * amt_shares, axis=1)
    zero_bar_ratio = np.mean(a < 10_000.0, axis=1)

    illiq_bars = np.where(a > 1_000.0, np.abs(r) / np.maximum(a / 1e6, 1e-9), np.nan)
    has_illiq = np.any(a > 1_000.0, axis=1)
    amihud_5m = np.full(n, np.nan, dtype=np.float64)
    if np.any(has_illiq):
        amihud_5m[has_illiq] = np.nanmedian(illiq_bars[has_illiq], axis=1)
    del illiq_bars, has_illiq, amt_shares

    max_bar_ret = np.max(r, axis=1)
    min_bar_ret = np.min(r, axis=1)

    # Intraday checkpoints & execution windows
    amt_0935 = a[:, 0]
    amt_0935_0945 = np.sum(a[:, 0:3], axis=1)
    amt_0935_1000 = np.sum(a[:, 0:6], axis=1)
    amt_up_to_1030 = np.sum(a[:, 0:12], axis=1)
    amt_1430_1455 = np.sum(a[:, 41:47], axis=1)
    amt_up_to_1430 = np.sum(a[:, 0:42], axis=1)

    def _window_vwap(c_slice: np.ndarray, a_slice: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        s_a = np.sum(a_slice, axis=1)
        c_safe = np.where(np.isfinite(c_slice), c_slice, 0.0)
        return np.where(s_a > 0.0, np.sum(c_safe * a_slice, axis=1) / np.maximum(s_a, 1e-9), fallback)

    vwap_0935_0945 = _window_vwap(c[:, 0:3], a[:, 0:3], c[:, 0])
    vwap_0935_1000 = _window_vwap(c[:, 0:6], a[:, 0:6], c[:, 0])
    vwap_1430_1455 = _window_vwap(c[:, 41:47], a[:, 41:47], c[:, 41])

    out = pd.DataFrame(
        {
            "date": pd.to_datetime(dates_pd).tz_localize(None),
            "code": codes_arr,
            "m5_rv": rv.astype(np.float32),
            "m5_down_vol_share": down_vol_share.astype(np.float32),
            "m5_rsj": rsj.astype(np.float32),
            "m5_skew": skew.astype(np.float32),
            "m5_open30_ret": open30_ret.astype(np.float32),
            "m5_tail30_ret": tail30_ret.astype(np.float32),
            "m5_am_pm_diff": am_pm_diff.astype(np.float32),
            "m5_open30_amt_share": open30_amt_share.astype(np.float32),
            "m5_tail30_amt_share": tail30_amt_share.astype(np.float32),
            "m5_smart_money_q": smart_money_q.astype(np.float32),
            "m5_vol_ret_corr": vol_ret_corr.astype(np.float32),
            "m5_amt_hhi": amt_hhi.astype(np.float32),
            "m5_zero_bar_ratio": zero_bar_ratio.astype(np.float32),
            "m5_amihud": amihud_5m.astype(np.float32),
            "m5_close_vs_vwap": close_vs_vwap.astype(np.float32),
            "m5_close_vs_vwap_rng": close_vs_vwap_rng.astype(np.float32),
            "m5_max_bar_ret": max_bar_ret.astype(np.float32),
            "m5_min_bar_ret": min_bar_ret.astype(np.float32),
            "m5_open": o[:, 0].astype(np.float32),
            "m5_close": c[:, 47].astype(np.float32),
            "m5_vwap": vwap_5m.astype(np.float32),
            "m5_tot_amt": tot_amt.astype(np.float32),
            "m5_c_0935": c[:, 0].astype(np.float32),
            "m5_c_0945": c[:, 2].astype(np.float32),
            "m5_c_1000": c[:, 5].astype(np.float32),
            "m5_c_1030": c[:, 11].astype(np.float32),
            "m5_c_1130": c[:, 23].astype(np.float32),
            "m5_c_1430": c[:, 41].astype(np.float32),
            "m5_c_1455": c[:, 46].astype(np.float32),
            "m5_vwap_0935_0945": vwap_0935_0945.astype(np.float32),
            "m5_vwap_0935_1000": vwap_0935_1000.astype(np.float32),
            "m5_vwap_1430_1455": vwap_1430_1455.astype(np.float32),
            "m5_amt_0935": amt_0935.astype(np.float32),
            "m5_amt_0935_0945": amt_0935_0945.astype(np.float32),
            "m5_amt_0935_1000": amt_0935_1000.astype(np.float32),
            "m5_amt_1430_1455": amt_1430_1455.astype(np.float32),
            "m5_amt_up_to_1430": amt_up_to_1430.astype(np.float32),
            "m5_amt_up_to_1030": amt_up_to_1030.astype(np.float32),
        }
    )
    return out.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)


def _extract_canonical_bar_arrays(
    bars_input: pa.Table | pd.DataFrame,
    *,
    shift_plus_5min: bool | None = None,
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize Arrow Table or DataFrame of 5m bars into filtered right-closed A-share arrays."""
    if isinstance(bars_input, pd.DataFrame):
        if bars_input.empty:
            empty_i32 = np.empty(0, dtype=np.int32)
            empty_i16 = np.empty(0, dtype=np.int16)
            empty_f64 = np.empty(0, dtype=np.float64)
            return empty_i32, [], empty_i32, empty_i16, empty_f64, empty_f64, empty_f64, empty_f64, empty_f64, empty_f64
        sym_col_name = "symbol" if "symbol" in bars_input.columns else "code"
        raw_syms = bars_input[sym_col_name].astype(str)
        codes_cat = pd.Categorical(raw_syms)
        raw_uniq = [str(x) for x in codes_cat.categories.tolist()]
        hub_uniq = [map_symbol_to_hub_code(s) for s in raw_uniq]
        ashare_ok = np.array([is_ashare_hub_code(u) for u in hub_uniq], dtype=bool)
        sym_idx = codes_cat.codes.astype(np.int32)
        keep = (sym_idx >= 0) & ashare_ok[np.maximum(sym_idx, 0)]

        if "ts" in bars_input.columns:
            ts_raw = bars_input["ts"].to_numpy(dtype=np.int64, copy=False)[keep]
            ts_bj0 = ts_raw + UTC8_MS
            mod0 = ((ts_bj0 % DAY_MS) // 60_000).astype(np.int16)
            shift_ms = _detect_left_closed_shift_ms(mod0, shift_plus_5min)
            ts_bj = ts_bj0 + shift_ms
            day_epoch = (ts_bj // DAY_MS).astype(np.int32)
            min_of_day = ((ts_bj % DAY_MS) // 60_000).astype(np.int16)
        elif "date_int" in bars_input.columns and "hm" in bars_input.columns:
            d_int = bars_input["date_int"].to_numpy(dtype=np.int32, copy=False)[keep]
            hm = bars_input["hm"].to_numpy(dtype=np.int16, copy=False)[keep]
            mod0 = (hm // 100) * 60 + (hm % 100)
            shift_min = 5 if _detect_left_closed_shift_ms(mod0, shift_plus_5min) else 0
            min_of_day = (mod0 + shift_min).astype(np.int16)
            day_epoch = (pd.to_datetime(d_int.astype(str), format="%Y%m%d").values.astype("datetime64[D]").astype(np.int32))
        elif "time" in bars_input.columns:
            ts_raw = bars_input["time"].to_numpy(dtype=np.int64, copy=False)[keep]
            ts_bj0 = ts_raw + UTC8_MS
            mod0 = ((ts_bj0 % DAY_MS) // 60_000).astype(np.int16)
            shift_ms = _detect_left_closed_shift_ms(mod0, shift_plus_5min)
            ts_bj = ts_bj0 + shift_ms
            day_epoch = (ts_bj // DAY_MS).astype(np.int32)
            min_of_day = ((ts_bj % DAY_MS) // 60_000).astype(np.int16)
        else:
            raise ValueError("bars_5m DataFrame must contain 'ts', 'time', or ('date_int', 'hm')")

        sym_idx = sym_idx[keep]
        o = bars_input["open"].to_numpy(dtype=np.float64, copy=False)[keep]
        h = bars_input["high"].to_numpy(dtype=np.float64, copy=False)[keep]
        l = bars_input["low"].to_numpy(dtype=np.float64, copy=False)[keep]
        c = bars_input["close"].to_numpy(dtype=np.float64, copy=False)[keep]
        a = bars_input["amount"].to_numpy(dtype=np.float64, copy=False)[keep]
        v = (
            bars_input["volume"].to_numpy(dtype=np.float64, copy=False)[keep]
            if "volume" in bars_input.columns
            else a
        )
        return sym_idx, hub_uniq, day_epoch, min_of_day, o, h, l, c, v, a

    # Fast Arrow Table path (used for 10.8 GB Bronze historical batch build)
    tbl = bars_input
    if tbl.num_rows == 0:
        empty_i32 = np.empty(0, dtype=np.int32)
        empty_i16 = np.empty(0, dtype=np.int16)
        empty_f64 = np.empty(0, dtype=np.float64)
        return empty_i32, [], empty_i32, empty_i16, empty_f64, empty_f64, empty_f64, empty_f64, empty_f64, empty_f64

    sym_col_name = "symbol" if "symbol" in tbl.schema.names else "code"
    sym_col = tbl.column(sym_col_name).combine_chunks()
    sym_dict = sym_col.dictionary_encode()
    raw_uniq = [str(x) if x is not None else "" for x in sym_dict.dictionary.to_pylist()]
    hub_uniq = [map_symbol_to_hub_code(s) for s in raw_uniq]
    ashare_ok = np.array([is_ashare_hub_code(u) for u in hub_uniq], dtype=bool)
    sym_idx_raw = sym_dict.indices.to_pandas().fillna(-1).to_numpy(dtype=np.int32)
    keep = (sym_idx_raw >= 0) & ashare_ok[np.maximum(sym_idx_raw, 0)]
    sym_idx = sym_idx_raw[keep]
    del sym_col, sym_dict, sym_idx_raw
    ts_col_name = "ts" if "ts" in tbl.schema.names else "time"
    ts_raw = tbl.column(ts_col_name).to_numpy(zero_copy_only=False)[keep].astype(np.int64)
    ts_bj0 = ts_raw + UTC8_MS
    mod0 = ((ts_bj0 % DAY_MS) // 60_000).astype(np.int16)
    shift_ms = _detect_left_closed_shift_ms(mod0, shift_plus_5min)
    ts_bj = ts_bj0 + shift_ms
    day_epoch = (ts_bj // DAY_MS).astype(np.int32)
    min_of_day = ((ts_bj % DAY_MS) // 60_000).astype(np.int16)

    o = tbl.column("open").to_numpy(zero_copy_only=False)[keep].astype(np.float64)
    h = tbl.column("high").to_numpy(zero_copy_only=False)[keep].astype(np.float64)
    l = tbl.column("low").to_numpy(zero_copy_only=False)[keep].astype(np.float64)
    c = tbl.column("close").to_numpy(zero_copy_only=False)[keep].astype(np.float64)
    a = tbl.column("amount").to_numpy(zero_copy_only=False)[keep].astype(np.float64)
    v = (
        tbl.column("volume").to_numpy(zero_copy_only=False)[keep].astype(np.float64)
        if "volume" in tbl.schema.names
        else a
    )
    return sym_idx, hub_uniq, day_epoch, min_of_day, o, h, l, c, v, a


def normalize_and_aggregate_bars_5m(
    bars_input: pa.Table | pd.DataFrame,
    *,
    shift_plus_5min: bool | None = None,
    strict_48: bool = False,
) -> pd.DataFrame:
    """Aggregate raw 5m bars (commercial left-closed OR xtdata right-closed) into Silver daily rows."""
    sym_idx, hub_uniq, day_epoch, min_of_day, o, h, l, c, v, a = _extract_canonical_bar_arrays(
        bars_input, shift_plus_5min=shift_plus_5min
    )
    if len(sym_idx) == 0:
        return compute_daily_micro_5m_from_48(
            pd.DatetimeIndex([]),
            np.empty(0, dtype=object),
            np.empty((0, 48), dtype=np.float64),
            np.empty((0, 48), dtype=np.float64),
            np.empty((0, 48), dtype=np.float64),
            np.empty((0, 48), dtype=np.float64),
            np.empty((0, 48), dtype=np.float64),
            np.empty((0, 48), dtype=np.float64),
        )

    # Detect systemic malformed left-closed feed (09:30 present, 15:00 completely absent) when shift_plus_5min=False
    is_malformed_left_closed = (
        (shift_plus_5min is False)
        and bool(np.any(min_of_day == 570))
        and not bool(np.any(min_of_day == 900))
    )

    # Filter strictly to canonical 48 right-closed bars (09:35..11:30, 13:05..15:00)
    in_canon = np.isin(min_of_day, CANON_5M_MINS)
    if not np.all(in_canon):
        sym_idx = sym_idx[in_canon]
        day_epoch = day_epoch[in_canon]
        min_of_day = min_of_day[in_canon]
        o, h, l, c, v, a = o[in_canon], h[in_canon], l[in_canon], c[in_canon], v[in_canon], a[in_canon]

    if len(sym_idx) == 0:
        return compute_daily_micro_5m_from_48(
            pd.DatetimeIndex([]),
            np.empty(0, dtype=object),
            np.empty((0, 48), dtype=np.float64),
            np.empty((0, 48), dtype=np.float64),
            np.empty((0, 48), dtype=np.float64),
            np.empty((0, 48), dtype=np.float64),
            np.empty((0, 48), dtype=np.float64),
            np.empty((0, 48), dtype=np.float64),
        )

    # Remap hub_uniq in case two raw symbols normalized to same hub code (e.g. 000001.SZ & 000001.XSHE)
    canon_codes_uniq, inv_canon = np.unique(np.asarray(hub_uniq, dtype=object), return_inverse=True)
    sym_idx = inv_canon[sym_idx].astype(np.int32)

    day0 = int(day_epoch.min())
    day_off = (day_epoch - day0).astype(np.int64)
    # 16 bits for day_off supports up to 65,535 days (~179 years); 12 bits for min_of_day (0..1440)
    group_key = (sym_idx.astype(np.int64) << 16) | day_off
    full_key = (group_key << 12) | min_of_day.astype(np.int64)

    if not np.all(full_key[1:] >= full_key[:-1]):
        order = np.argsort(full_key, kind="mergesort")
        group_key = group_key[order]
        full_key = full_key[order]
        min_of_day = min_of_day[order]
        o, h, l, c, v, a = o[order], h[order], l[order], c[order], v[order], a[order]
        del order

    # Deduplicate identical (code, day, min_of_day) keeping last
    if len(full_key) > 1 and bool(np.any(full_key[1:] == full_key[:-1])):
        keep_last = np.empty(len(full_key), dtype=bool)
        keep_last[:-1] = full_key[:-1] != full_key[1:]
        keep_last[-1] = True
        group_key = group_key[keep_last]
        min_of_day = min_of_day[keep_last]
        o, h, l, c, v, a = o[keep_last], h[keep_last], l[keep_last], c[keep_last], v[keep_last], a[keep_last]
    del full_key

    chg = np.flatnonzero(group_key[1:] != group_key[:-1]) + 1
    starts = np.concatenate(([0], chg))
    ends = np.concatenate((chg, [len(group_key)]))
    counts = ends - starts

    if strict_48:
        if not np.all(counts == 48):
            raise AssertionError(
                f"Expected exact 48 canonical bars per A-share stock-day; got min={counts.min()}, max={counts.max()}"
            )
        n_sd = len(starts)
        mins_2d = min_of_day.reshape(n_sd, 48)
        valid_mins = np.all(mins_2d == CANON_5M_MINS[None, :], axis=1)
        if not np.all(valid_mins):
            raise AssertionError("Non-canonical bar timestamps detected in 48-bar groups")
        o2 = o.reshape(n_sd, 48)
        h2 = h.reshape(n_sd, 48)
        l2 = l.reshape(n_sd, 48)
        c2 = c.reshape(n_sd, 48)
        v2 = v.reshape(n_sd, 48)
        a2 = a.reshape(n_sd, 48)
        g_sym = (group_key[starts] >> 16).astype(np.int32)
        g_day = (group_key[starts] & 0xFFFF).astype(np.int32) + day0
    else:
        n_sd = len(starts)
        if np.all(counts == 48) and np.all(min_of_day.reshape(n_sd, 48) == CANON_5M_MINS[None, :]):
            o2 = o.reshape(n_sd, 48)
            h2 = h.reshape(n_sd, 48)
            l2 = l.reshape(n_sd, 48)
            c2 = c.reshape(n_sd, 48)
            v2 = v.reshape(n_sd, 48)
            a2 = a.reshape(n_sd, 48)
            g_sym = (group_key[starts] >> 16).astype(np.int32)
            g_day = (group_key[starts] & 0xFFFF).astype(np.int32) + day0
        else:
            # Pad partial [1..47]-bar thinly-traded / intraday-halted stock-days onto the canonical 48-bar grid:
            # strictly causal forward-fill ONLY AFTER first_slot (`slot > first_slot`), keeping halted morning
            # slots `slot < first_slot` as NaN price & 0.0 volume/amount (NEVER backfilling resumption prices!).
            o2 = np.full((n_sd, 48), np.nan, dtype=np.float64)
            h2 = np.full((n_sd, 48), np.nan, dtype=np.float64)
            l2 = np.full((n_sd, 48), np.nan, dtype=np.float64)
            c2 = np.full((n_sd, 48), np.nan, dtype=np.float64)
            v2 = np.zeros((n_sd, 48), dtype=np.float64)
            a2 = np.zeros((n_sd, 48), dtype=np.float64)
            keep_sd = np.zeros(n_sd, dtype=bool)
            g_sym = (group_key[starts] >> 16).astype(np.int32)
            g_day = (group_key[starts] & 0xFFFF).astype(np.int32) + day0
            min_to_slot = {int(m): idx for idx, m in enumerate(CANON_5M_MINS)}

            for gi in range(n_sd):
                st_i = int(starts[gi])
                en_i = int(ends[gi])
                cnt_i = en_i - st_i
                if cnt_i == 48 and np.array_equal(min_of_day[st_i:en_i], CANON_5M_MINS):
                    o2[gi] = o[st_i:en_i]
                    h2[gi] = h[st_i:en_i]
                    l2[gi] = l[st_i:en_i]
                    c2[gi] = c[st_i:en_i]
                    v2[gi] = v[st_i:en_i]
                    a2[gi] = a[st_i:en_i]
                    keep_sd[gi] = True
                elif 1 <= cnt_i <= 48 and not is_malformed_left_closed:
                    # Drop degenerate all-zero-volume partial days; pad real active partial days
                    if not (np.nansum(v[st_i:en_i]) > 0.0 or np.nansum(a[st_i:en_i]) > 0.0):
                        continue
                    present = np.zeros(48, dtype=bool)
                    for k in range(st_i, en_i):
                        slot = min_to_slot.get(int(min_of_day[k]))
                        if slot is not None and (
                            (math.isfinite(c[k]) and c[k] > 0.0)
                            or (math.isfinite(o[k]) and o[k] > 0.0)
                        ):
                            o2[gi, slot] = o[k]
                            h2[gi, slot] = h[k]
                            l2[gi, slot] = l[k]
                            c2[gi, slot] = c[k]
                            v2[gi, slot] = v[k] if math.isfinite(v[k]) and v[k] > 0.0 else 0.0
                            a2[gi, slot] = a[k] if math.isfinite(a[k]) and a[k] > 0.0 else 0.0
                            present[slot] = True
                    if not present.any():
                        continue
                    first_slot = int(np.flatnonzero(present)[0])
                    last_px = (
                        float(c2[gi, first_slot])
                        if math.isfinite(c2[gi, first_slot]) and c2[gi, first_slot] > 0
                        else float(o2[gi, first_slot])
                    )
                    for slot in range(first_slot, 48):
                        if present[slot]:
                            if math.isfinite(c2[gi, slot]) and c2[gi, slot] > 0:
                                last_px = float(c2[gi, slot])
                        else:
                            o2[gi, slot] = last_px
                            h2[gi, slot] = last_px
                            l2[gi, slot] = last_px
                            c2[gi, slot] = last_px
                    keep_sd[gi] = True

            if not np.all(keep_sd):
                o2, h2, l2, c2, v2, a2 = (
                    o2[keep_sd],
                    h2[keep_sd],
                    l2[keep_sd],
                    c2[keep_sd],
                    v2[keep_sd],
                    a2[keep_sd],
                )
                g_sym = g_sym[keep_sd]
                g_day = g_day[keep_sd]
            if len(g_sym) == 0:
                return compute_daily_micro_5m_from_48(
                    pd.DatetimeIndex([]),
                    np.empty(0, dtype=object),
                    np.empty((0, 48), dtype=np.float64),
                    np.empty((0, 48), dtype=np.float64),
                    np.empty((0, 48), dtype=np.float64),
                    np.empty((0, 48), dtype=np.float64),
                    np.empty((0, 48), dtype=np.float64),
                    np.empty((0, 48), dtype=np.float64),
                )

    dates_pd = pd.to_datetime(g_day.astype(np.int64), unit="D")
    codes_arr = canon_codes_uniq[g_sym]
    return compute_daily_micro_5m_from_48(dates_pd, codes_arr, o2, h2, l2, c2, v2, a2)


def _exact_fixed_window_rolling_mean(
    arr: np.ndarray,
    code_ids: np.ndarray,
    win: int,
    min_p: int,
) -> np.ndarray:
    """Bit-for-bit 0-ULP stream-batch isomorphic causal rolling mean over ``[t-win+1 .. t]``.

    Unlike prefix-sum subtraction (which accumulates floating-point rounding drift from earlier
    history beyond ``t - win``), fixed-lag summation touches ONLY the trailing ``win`` entries of
    the same stock in fixed lag order ``0 .. win-1``, guaranteeing exact ``0.0`` difference between
    full 8-year batch builds, truncated histories, and 40-day daily incremental updates.
    """
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float32)
    vals = arr.astype(np.float64, copy=False)
    fin = np.isfinite(vals)
    v0 = np.where(fin, vals, 0.0)
    c0 = fin.astype(np.int32)

    sv = v0.copy()
    sc = c0.copy()
    for lag in range(1, win):
        if lag >= n:
            break
        same = code_ids[lag:] == code_ids[:-lag]
        sv[lag:] += np.where(same, v0[:-lag], 0.0)
        sc[lag:] += np.where(same, c0[:-lag], 0)

    out = np.full(n, np.nan, dtype=np.float32)
    ok = sc >= min_p
    out[ok] = (sv[ok] / sc[ok]).astype(np.float32)
    return out


def compute_fg_micro_5m_rolling(
    daily_df: pd.DataFrame,
    *,
    min_emit_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Compute strictly causal 18-column Gold ``fg_micro_5m`` from Silver ``micro_5m_daily`` rows."""
    if daily_df.empty:
        return pd.DataFrame(
            {
                col: pd.Series(dtype="object" if col == "code" else ("datetime64[ns]" if col == "date" else "float32"))
                for col in ("date", "code") + FG_MICRO_5M_COLS
            }
        )

    needed_raw = [
        "m5_amt_hhi",
        "m5_tail30_ret",
        "m5_skew",
        "m5_close_vs_vwap",
        "m5_zero_bar_ratio",
        "m5_rsj",
        "m5_tail30_amt_share",
        "m5_max_bar_ret",
        "m5_rv",
        "m5_open30_amt_share",
        "m5_amihud",
        "m5_vol_ret_corr",
        "m5_smart_money_q",
    ]
    df = daily_df[["date", "code"] + needed_raw].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df = df.sort_values(["code", "date"], kind="mergesort").drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)

    code_ids = pd.Categorical(df["code"]).codes.astype(np.int32)

    rv_1d = df["m5_rv"].to_numpy(dtype=np.float32)
    rv_5d = _exact_fixed_window_rolling_mean(rv_1d, code_ids, 5, 3)
    rv_20d = _exact_fixed_window_rolling_mean(rv_1d, code_ids, 20, 10)
    tail30_share_20d = _exact_fixed_window_rolling_mean(df["m5_tail30_amt_share"].to_numpy(dtype=np.float32), code_ids, 20, 10)
    open30_share_20d = _exact_fixed_window_rolling_mean(df["m5_open30_amt_share"].to_numpy(dtype=np.float32), code_ids, 20, 10)
    amt_hhi_1d = df["m5_amt_hhi"].to_numpy(dtype=np.float32)
    amt_hhi_5d = _exact_fixed_window_rolling_mean(amt_hhi_1d, code_ids, 5, 3)
    max_bar_ret_5d = _exact_fixed_window_rolling_mean(df["m5_max_bar_ret"].to_numpy(dtype=np.float32), code_ids, 5, 3)
    smart_money_q_5d = _exact_fixed_window_rolling_mean(df["m5_smart_money_q"].to_numpy(dtype=np.float32), code_ids, 5, 3)

    rv_ratio_5_20 = np.where(
        np.isfinite(rv_5d) & np.isfinite(rv_20d),
        rv_5d / np.maximum(rv_20d, np.float32(1e-8)),
        np.nan,
    ).astype(np.float32)
    tail_vs_open_20d = np.where(
        np.isfinite(tail30_share_20d) & np.isfinite(open30_share_20d),
        tail30_share_20d - open30_share_20d,
        np.nan,
    ).astype(np.float32)

    res = pd.DataFrame(
        {
            "date": df["date"].to_numpy(),
            "code": df["code"].to_numpy(),
            # 8 M2 MicroSoft core factors
            "m5_amt_hhi_1d": amt_hhi_1d,
            "m5_tail30_ret_1d": df["m5_tail30_ret"].to_numpy(dtype=np.float32),
            "m5_skew_1d": df["m5_skew"].to_numpy(dtype=np.float32),
            "m5_close_vs_vwap_1d": df["m5_close_vs_vwap"].to_numpy(dtype=np.float32),
            "m5_zero_bar_ratio_1d": df["m5_zero_bar_ratio"].to_numpy(dtype=np.float32),
            "m5_rsj_1d": df["m5_rsj"].to_numpy(dtype=np.float32),
            "m5_tail30_amt_share_20d": tail30_share_20d,
            "m5_max_bar_ret_5d": max_bar_ret_5d,
            # 10 extra compact research factors
            "m5_rv_1d": rv_1d,
            "m5_rv_5d": rv_5d,
            "m5_rv_20d": rv_20d,
            "m5_rv_ratio_5_20": rv_ratio_5_20,
            "m5_amt_hhi_5d": amt_hhi_5d,
            "m5_open30_amt_share_20d": open30_share_20d,
            "m5_tail_vs_open_20d": tail_vs_open_20d,
            "m5_amihud_1d": df["m5_amihud"].to_numpy(dtype=np.float32),
            "m5_vol_ret_corr_1d": df["m5_vol_ret_corr"].to_numpy(dtype=np.float32),
            "m5_smart_money_q_5d": smart_money_q_5d,
        }
    )

    if min_emit_date is not None:
        cutoff = pd.Timestamp(min_emit_date).tz_localize(None)
        res = res[res["date"] >= cutoff].copy()

    return res.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)


def _discover_bronze_files_by_year(bronze_dir: Path, *, start_year: int = 2018) -> dict[int, list[Path]]:
    """Group ``YYYY.parquet`` and ``YYYY-MM.parquet`` files under ``bronze_dir`` by integer year."""
    by_year: dict[int, list[Path]] = {}
    if not bronze_dir.is_dir():
        return by_year
    for fp in sorted(bronze_dir.glob("*.parquet")):
        m_y = _YEARLY_PACK_RE.match(fp.name)
        m_m = _MONTHLY_PACK_RE.match(fp.name)
        if m_y:
            yr = int(m_y.group(1))
        elif m_m:
            yr = int(m_m.group(1))
        else:
            continue
        if yr < int(start_year):
            continue
        by_year.setdefault(yr, []).append(fp)
    return dict(sorted(by_year.items()))


def _canonicalize_bronze_bars_df(
    bars_df: pd.DataFrame,
    *,
    shift_plus_5min: bool | None = None,
) -> pd.DataFrame:
    """Normalize arbitrary 5m bar DataFrame into canonical right-closed Bronze schema."""
    if bars_df.empty:
        return pd.DataFrame(columns=["ts", "symbol", "open", "high", "low", "close", "volume", "amount"])
    df = bars_df.copy()
    sym_col = "symbol" if "symbol" in df.columns else "code"
    hub_codes = df[sym_col].astype(str).map(map_symbol_to_hub_code)
    mask_a = hub_codes.map(is_ashare_hub_code)
    df = df[mask_a].copy()
    if df.empty:
        return pd.DataFrame(columns=["ts", "symbol", "open", "high", "low", "close", "volume", "amount"])
    hub_codes = hub_codes[mask_a]

    if "ts" in df.columns:
        ts_raw = df["ts"].to_numpy(dtype=np.int64, copy=False)
        mod0 = (((ts_raw + UTC8_MS) % DAY_MS) // 60_000).astype(np.int16)
        shift_ms = _detect_left_closed_shift_ms(mod0, shift_plus_5min)
        ts_norm = ts_raw + shift_ms
    elif "time" in df.columns:
        ts_raw = df["time"].to_numpy(dtype=np.int64, copy=False)
        mod0 = (((ts_raw + UTC8_MS) % DAY_MS) // 60_000).astype(np.int16)
        shift_ms = _detect_left_closed_shift_ms(mod0, shift_plus_5min)
        ts_norm = ts_raw + shift_ms
    elif "date_int" in df.columns and "hm" in df.columns:
        d_int = df["date_int"].to_numpy(dtype=np.int32, copy=False)
        hm = df["hm"].to_numpy(dtype=np.int16, copy=False)
        mod0 = (hm // 100) * 60 + (hm % 100)
        shift_min = 5 if _detect_left_closed_shift_ms(mod0, shift_plus_5min) else 0
        day_ms = pd.to_datetime(d_int.astype(str), format="%Y%m%d").values.astype("datetime64[ms]").astype(np.int64)
        ts_norm = day_ms + (mod0.astype(np.int64) + shift_min) * 60_000 - UTC8_MS
    else:
        raise ValueError("Cannot canonicalize Bronze bars without 'ts', 'time', or ('date_int', 'hm')")

    out = pd.DataFrame(
        {
            "ts": ts_norm.astype(np.int64),
            "symbol": hub_codes.map(hub_code_to_bronze_symbol).to_numpy(dtype=object),
            "open": df["open"].to_numpy(dtype=np.float64),
            "high": df["high"].to_numpy(dtype=np.float64),
            "low": df["low"].to_numpy(dtype=np.float64),
            "close": df["close"].to_numpy(dtype=np.float64),
            "volume": (df["volume"].to_numpy(dtype=np.float64) if "volume" in df.columns else df["amount"].to_numpy(dtype=np.float64)),
            "amount": df["amount"].to_numpy(dtype=np.float64),
        }
    )
    return out


def append_bronze_5m_month(
    bronze_dir: Path | str,
    bars_5m_df: pd.DataFrame,
    *,
    preserve_commercial_months: bool = True,
    shift_plus_5min: bool | None = None,
) -> list[str]:
    """Idempotently append right-closed A-share 5m bars into ``bronze_dir/YYYY-MM.parquet``.

    When ``preserve_commercial_months=True`` (default), existing commercial raw pack files
    (identified by a ``source`` column such as ``2026-10.parquet``) are treated as immutable
    and skipped so overlap audits never destructively overwrite original commercial archives.
    """
    b_dir = Path(bronze_dir).expanduser()
    b_dir.mkdir(parents=True, exist_ok=True)
    canon = _canonicalize_bronze_bars_df(bars_5m_df, shift_plus_5min=shift_plus_5min)
    if canon.empty:
        return []

    bj_dt = pd.to_datetime(canon["ts"] + UTC8_MS, unit="ms")
    canon["_ym"] = bj_dt.dt.strftime("%Y-%m")
    written: list[str] = []

    with hub_io.StoreLock(b_dir, name=".bronze_5m.lock"):
        for ym, grp in canon.groupby("_ym", sort=True):
            target = b_dir / f"{ym}.parquet"
            new_part = grp.drop(columns=["_ym"])
            if target.is_file():
                pf_existing = pq.ParquetFile(target)
                if preserve_commercial_months and "source" in set(pf_existing.schema_arrow.names):
                    continue
                old_df = pq.read_table(target).to_pandas()
                old_canon = _canonicalize_bronze_bars_df(old_df)
                merged = pd.concat([old_canon, new_part], ignore_index=True)
            else:
                merged = new_part
            merged = (
                merged.sort_values(["symbol", "ts"], kind="mergesort")
                .drop_duplicates(["symbol", "ts"], keep="last")
                .reset_index(drop=True)
            )
            write_parquet_zstd_atomic(merged, target, schema=BRONZE_5M_SCHEMA)
            written.append(str(target))
    return written


def _upsert_year_shard(
    shard_path: Path,
    new_df: pd.DataFrame,
    schema: pa.Schema,
) -> int:
    """Idempotently upsert ``new_df`` keyed on ``(date, code)`` into a year shard atomically."""
    if shard_path.is_file():
        old_df = pq.read_table(shard_path).to_pandas()
        old_df["date"] = pd.to_datetime(old_df["date"]).dt.tz_localize(None)
        merged = pd.concat([old_df, new_df], ignore_index=True)
    else:
        merged = new_df.copy()
    merged["date"] = pd.to_datetime(merged["date"]).dt.tz_localize(None)
    merged = (
        merged.sort_values(["date", "code"], kind="mergesort")
        .drop_duplicates(["date", "code"], keep="last")
        .reset_index(drop=True)
    )
    write_parquet_zstd_atomic(merged, shard_path, schema=schema)
    return int(len(merged))


def build_all_micro_5m(
    bronze_dir: Path | str = DEFAULT_BRONZE_5M_DIR,
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    *,
    start_year: int = 2018,
    emit_start_date: str = "2019-01-02",
    hot_year: int = DEFAULT_HOT_YEAR,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Full historical Bronze -> Silver (``micro_5m_daily``) -> Gold (``fg_micro_5m``) shard build."""
    t0 = time.perf_counter()
    b_dir = Path(bronze_dir).expanduser()
    h_root = Path(hub_root).expanduser()
    silver_out_dir = h_root / "silver" / SILVER_MICRO_5M_DAILY_RELPATH
    gold_out_dir = h_root / "features" / "fg_micro_5m"

    files_by_year = _discover_bronze_files_by_year(b_dir, start_year=start_year)
    if not files_by_year:
        raise FileNotFoundError(f"No Bronze 5m Parquet files (>= {start_year}) found under {b_dir}")

    daily_parts: list[pd.DataFrame] = []
    silver_rows_by_year: dict[str, int] = {}
    silver_bytes = 0
    gold_bytes = 0

    with hub_io.StoreLock(h_root, name=".hub_v2_micro_5m.lock"):
        silver_out_dir.mkdir(parents=True, exist_ok=True)
        gold_out_dir.mkdir(parents=True, exist_ok=True)

        for yr, fps in files_by_year.items():
            t_yr = time.perf_counter()
            yr_parts: list[pd.DataFrame] = []
            for fp in fps:
                pf = pq.ParquetFile(fp)
                avail_cols = set(pf.schema_arrow.names)
                read_cols = [c for c in ("ts", "time", "symbol", "code", "open", "high", "low", "close", "volume", "amount") if c in avail_cols]
                tbl = pq.read_table(fp, columns=read_cols)
                part_df = normalize_and_aggregate_bars_5m(tbl, shift_plus_5min=None, strict_48=False)
                del tbl
                if not part_df.empty:
                    yr_parts.append(part_df)
            if not yr_parts:
                continue
            yr_daily = (
                pd.concat(yr_parts, ignore_index=True)
                .sort_values(["date", "code"], kind="mergesort")
                .drop_duplicates(["date", "code"], keep="last")
                .reset_index(drop=True)
            )
            # Filter strictly to year `yr` in case of boundary rows
            yr_daily = yr_daily[yr_daily["date"].dt.year == yr].reset_index(drop=True)
            if yr_daily.empty:
                continue

            s_path = silver_out_dir / shard_filename(yr, hot_year=hot_year)
            write_parquet_zstd_atomic(yr_daily[list(SILVER_MICRO_5M_DAILY_COLS)], s_path, schema=SILVER_MICRO_5M_DAILY_SCHEMA)
            if yr < int(hot_year):
                stale_ytd = silver_out_dir / f"year={yr}_ytd.parquet"
                if stale_ytd.is_file() and stale_ytd != s_path:
                    stale_ytd.unlink()
            silver_bytes += int(s_path.stat().st_size)
            silver_rows_by_year[str(yr)] = int(len(yr_daily))
            daily_parts.append(yr_daily)
            if log_fn:
                log_fn(
                    f"[micro_5m] Silver {yr}: {len(yr_daily):,d} stock-days "
                    f"({s_path.stat().st_size / 1e6:.2f} MB) in {time.perf_counter() - t_yr:.2f}s"
                )
            gc.collect()

        if not daily_parts:
            raise RuntimeError(f"No valid A-share 5m stock-days aggregated from {b_dir}")

        full_daily = pd.concat(daily_parts, ignore_index=True)
        del daily_parts
        gc.collect()

        gold_df = compute_fg_micro_5m_rolling(full_daily, min_emit_date=emit_start_date)
        del full_daily
        gc.collect()

        gold_rows_by_year: dict[str, int] = {}
        gold_years = sorted(int(y) for y in gold_df["date"].dt.year.unique())
        for yr in gold_years:
            sub = gold_df[gold_df["date"].dt.year == yr].reset_index(drop=True)
            g_path = gold_out_dir / shard_filename(yr, hot_year=hot_year)
            write_parquet_zstd_atomic(sub[["date", "code"] + list(FG_MICRO_5M_COLS)], g_path, schema=FG_MICRO_5M_SCHEMA)
            if yr < int(hot_year):
                stale_g_ytd = gold_out_dir / f"year={yr}_ytd.parquet"
                if stale_g_ytd.is_file() and stale_g_ytd != g_path:
                    stale_g_ytd.unlink()
            gold_bytes += int(g_path.stat().st_size)
            gold_rows_by_year[str(yr)] = int(len(sub))

        min_dt = str(gold_df["date"].min().date()) if not gold_df.empty else None
        max_dt = str(gold_df["date"].max().date()) if not gold_df.empty else None
        meta = {
            "ok": True,
            "version": "2.0.0",
            "mode": "build_all_micro_5m",
            "updated_at_utc": utc_now_iso(),
            "bronze_dir": str(b_dir),
            "hub_root": str(h_root),
            "hot_year": int(hot_year),
            "date_range": [min_dt, max_dt],
            "core8_cols": list(MICRO_5M_CORE8_COLS),
            "fg_micro_5m_cols": list(FG_MICRO_5M_COLS),
            "silver_rows_by_year": silver_rows_by_year,
            "gold_rows_by_year": gold_rows_by_year,
            "silver_size_mb": round(silver_bytes / 1e6, 3),
            "gold_size_mb": round(gold_bytes / 1e6, 3),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        hub_io.save_json_atomic(gold_out_dir / MICRO_5M_META_FILENAME, meta)
        return meta


def update_daily_micro_5m(
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    *,
    target_date: str | Sequence[str] | None = None,
    bars_5m_df: pd.DataFrame,
    bronze_dir: Path | str | None = None,
    lookback_calendar_days: int = 75,
    hot_year: int | None = None,
    shift_plus_5min: bool | None = None,
    _precomputed_daily: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Stream-batch isomorphic incremental update for 1 or more trading dates.

    1. Aggregates ``bars_5m_df`` using the exact ``(N, 48)`` batch operator and filters to ``target_date``.
    2. Only after validating non-empty complete 48-bar stock-days, optionally appends the filtered
       raw 5m bars to ``bronze_dir/YYYY-MM.parquet`` (preserving immutable commercial raw packs).
    3. Upserts into ``silver/micro_5m_daily/year=YYYY[_ytd].parquet``, loads trailing lookback
       (automatically extending into older Silver shards for long-suspended resuming stocks so every
       stock gets >=20 trailing rows whenever available), runs the exact 0-ULP fixed-window rolling
       kernel, and upserts the target date(s) into ``features/fg_micro_5m/year=YYYY[_ytd].parquet``.
    """
    t0 = time.perf_counter()
    h_root = Path(hub_root).expanduser()
    silver_out_dir = h_root / "silver" / SILVER_MICRO_5M_DAILY_RELPATH
    gold_out_dir = h_root / "features" / "fg_micro_5m"

    daily_new = (
        _precomputed_daily.copy()
        if _precomputed_daily is not None
        else normalize_and_aggregate_bars_5m(bars_5m_df, shift_plus_5min=shift_plus_5min, strict_48=False)
    )
    if target_date is not None:
        if isinstance(target_date, str):
            target_dates = [pd.Timestamp(target_date).tz_localize(None)]
        else:
            target_dates = sorted({pd.Timestamp(d).tz_localize(None) for d in target_date})
        daily_new = daily_new[daily_new["date"].isin(target_dates)].reset_index(drop=True)
    else:
        target_dates = sorted(pd.to_datetime(daily_new["date"]).unique().tolist())

    if daily_new.empty or not target_dates:
        return {
            "ok": False,
            "error": "No complete 48-bar A-share stock-days found for target_date",
            "target_dates": [str(pd.Timestamp(d).date()) for d in target_dates],
            "silver_rows": 0,
            "gold_rows": 0,
            "bronze_written": [],
        }

    bronze_written: list[str] = []
    if bronze_dir is not None and not bars_5m_df.empty:
        canon_for_bronze = _canonicalize_bronze_bars_df(bars_5m_df, shift_plus_5min=shift_plus_5min)
        if not canon_for_bronze.empty:
            if target_date is not None:
                target_day_set = {str(pd.Timestamp(d).date()) for d in target_dates}
                bj_day = pd.to_datetime(canon_for_bronze["ts"] + UTC8_MS, unit="ms").dt.strftime("%Y-%m-%d")
                canon_for_bronze = canon_for_bronze[bj_day.isin(target_day_set)].reset_index(drop=True)
            if not canon_for_bronze.empty:
                bronze_written = append_bronze_5m_month(
                    bronze_dir,
                    canon_for_bronze,
                    preserve_commercial_months=True,
                    shift_plus_5min=False,
                )

    min_target = min(target_dates)
    max_target = max(target_dates)
    lookback_start = min_target - pd.Timedelta(days=int(lookback_calendar_days))

    eff_hot_year = int(hot_year) if hot_year is not None else default_hot_year(h_root)
    with hub_io.StoreLock(h_root, name=".hub_v2_micro_5m.lock"):
        silver_out_dir.mkdir(parents=True, exist_ok=True)
        gold_out_dir.mkdir(parents=True, exist_ok=True)

        # Upsert Silver by year (guard against mutating sealed cold era or creating 1-day cold shard!)
        for yr, grp in daily_new.groupby(daily_new["date"].dt.year, sort=True):
            if int(yr) < int(eff_hot_year):
                raise RuntimeError(
                    f"Invariant I1 violation blocked on micro_5m Silver: attempted to append year={yr} "
                    f"into frozen cold era (< {eff_hot_year})"
                )
            s_path = silver_out_dir / shard_filename(int(yr), hot_year=eff_hot_year)
            _upsert_year_shard(s_path, grp[list(SILVER_MICRO_5M_DAILY_COLS)], SILVER_MICRO_5M_DAILY_SCHEMA)

        # Load trailing lookback window from Silver with cold-precedence dual-shard dedup
        shards = list_shards_for_range(silver_out_dir, start=lookback_start, end=max_target)
        if shards:
            s_tbl = read_year_shards_dedup_arrow(shards)
            win_df = s_tbl.to_pandas()
            win_df["date"] = pd.to_datetime(win_df["date"]).dt.tz_localize(None)
            win_df = win_df[(win_df["date"] >= lookback_start) & (win_df["date"] <= max_target)].reset_index(drop=True)
            if win_df.empty:
                win_df = daily_new
        else:
            win_df = daily_new

        # Long-suspension safeguard: if any target stock has < 20 trailing rows in lookback_start..max_target,
        # backfill its pre-suspension rows (< lookback_start) from Silver shards so 20d rolling stays 0-ULP exact!
        target_codes = set(daily_new["code"].unique().tolist())
        counts_by_code = win_df[win_df["code"].isin(target_codes)].groupby("code")["date"].nunique()
        short_codes = sorted(c for c in target_codes if int(counts_by_code.get(c, 0)) < 20)
        if short_codes:
            all_silver_shards = list_shards_for_range(silver_out_dir, end=lookback_start)
            extra_parts: list[pd.DataFrame] = []
            remaining_short = set(short_codes)
            for sp in reversed(all_silver_shards):
                if not remaining_short:
                    break
                tbl_e = pq.read_table(
                    sp,
                    filters=[("code", "in", sorted(remaining_short))],
                )
                if tbl_e.num_rows == 0:
                    continue
                df_e = tbl_e.to_pandas()
                df_e["date"] = pd.to_datetime(df_e["date"]).dt.tz_localize(None)
                df_e = df_e[df_e["date"] < lookback_start]
                if not df_e.empty:
                    extra_parts.append(df_e)
                    combined_cnt = (
                        pd.concat([win_df[["code", "date"]], *([p[["code", "date"]] for p in extra_parts])], ignore_index=True)
                        .drop_duplicates(["code", "date"])
                        .groupby("code")["date"]
                        .size()
                    )
                    remaining_short = {c for c in remaining_short if int(combined_cnt.get(c, 0)) < 20}
            if extra_parts:
                win_df = pd.concat([*extra_parts, win_df], ignore_index=True)

        gold_win = compute_fg_micro_5m_rolling(win_df, min_emit_date=min_target)
        gold_emit = gold_win[gold_win["date"].isin(target_dates)].reset_index(drop=True)

        for yr, grp in gold_emit.groupby(gold_emit["date"].dt.year, sort=True):
            if int(yr) < int(eff_hot_year):
                raise RuntimeError(
                    f"Invariant I1 violation blocked on micro_5m Gold: attempted to append year={yr} "
                    f"into frozen cold era (< {eff_hot_year})"
                )
            g_path = gold_out_dir / shard_filename(int(yr), hot_year=eff_hot_year)
            _upsert_year_shard(g_path, grp[["date", "code"] + list(FG_MICRO_5M_COLS)], FG_MICRO_5M_SCHEMA)

        meta_path = gold_out_dir / MICRO_5M_META_FILENAME
        meta = hub_io.load_json(meta_path, default={})
        if not isinstance(meta, dict):
            meta = {}
        dr = meta.get("date_range")
        cur_min = dr[0] if isinstance(dr, list) and len(dr) >= 2 and dr[0] else str(min_target.date())
        cur_max = dr[1] if isinstance(dr, list) and len(dr) >= 2 and dr[1] else str(max_target.date())
        meta.update(
            {
                "ok": True,
                "version": "2.0.0",
                "mode": "update_daily_micro_5m",
                "updated_at_utc": utc_now_iso(),
                "date_range": [min(cur_min, str(min_target.date())), max(cur_max, str(max_target.date()))],
                "last_target_dates": [str(pd.Timestamp(d).date()) for d in target_dates],
                "last_silver_rows": int(len(daily_new)),
                "last_gold_rows": int(len(gold_emit)),
                "core8_cols": list(MICRO_5M_CORE8_COLS),
                "fg_micro_5m_cols": list(FG_MICRO_5M_COLS),
            }
        )
        hub_io.save_json_atomic(meta_path, meta)

    return {
        "ok": True,
        "target_dates": [str(pd.Timestamp(d).date()) for d in target_dates],
        "silver_rows": int(len(daily_new)),
        "gold_rows": int(len(gold_emit)),
        "bronze_written": bronze_written,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _default_fetch_xtdata_bars_via_ssh(
    codes_qmt: Sequence[str],
    start_date: str,
    end_date: str,
    *,
    ssh_host: str = "win-gpu",
    win_python: str | None = None,
    timeout_sec: int = 1200,
    batch_size: int = 300,
) -> pd.DataFrame:
    """Read-only fetch of 5m A-share bars from Windows MiniQMT ``xtdata`` over SSH (``win-gpu``)."""
    start_compact = start_date.replace("-", "")
    end_compact = end_date.replace("-", "")
    # MiniQMT xtdata 5m/1m period requires explicit HHMMSS bounds; bare YYYYMMDD drops end_date bars!
    start_hms = f"{start_compact}000000" if len(start_compact) == 8 else start_compact
    end_hms = f"{end_compact}235959" if len(end_compact) == 8 else end_compact
    win_py_env = win_python or os.environ.get("HUB_V2_WIN_XTDATA_PY", "")

    # Remote helper written in pure Python executed by Windows xtquant Python via WSL2 interop
    remote_win_py = r'''
import json, os, sys, time
import numpy as np
import pandas as pd
from xtquant import xtdata
xtdata.enable_hello = False

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    cfg = json.load(fh)
codes = cfg["codes"]
s_time = cfg["start_time"]
e_time = cfg["end_time"]
out_pq = cfg["out_pq"]
batch_sz = int(cfg.get("batch_size", 300))

if not codes:
    codes = [c for c in xtdata.get_stock_list_in_sector("沪深A股") if c.endswith((".SH", ".SZ"))]

s_ymd = s_time[:8]
e_ymd = e_time[:8]
cached_skip = 0
for i in range(0, len(codes), batch_sz):
    sub = codes[i:i + batch_sz]
    # Skip re-downloading stocks already covering [s_ymd..e_ymd] in local MiniQMT cache (resumable!)
    probe = xtdata.get_market_data_ex(
        field_list=["time"],
        stock_list=sub,
        period="5m",
        start_time=s_time,
        end_time=e_time,
        dividend_type="none",
        fill_data=False,
    )
    need_dl = []
    for c in sub:
        dfc = probe.get(c)
        if dfc is not None and len(dfc) >= 48 and str(dfc.index[0])[:8] <= s_ymd and str(dfc.index[-1])[:8] >= e_ymd:
            cached_skip += 1
        else:
            need_dl.append(c)
    if need_dl:
        # Explicit start_time requires incrementally=False in xtquant; True skips uncached history
        xtdata.download_history_data2(need_dl, period="5m", start_time=s_time, end_time=e_time, incrementally=False)
    print(f"[xtdata_5m] batch {min(i + batch_sz, len(codes))}/{len(codes)} (cached={cached_skip}, downloaded={len(need_dl)})", file=sys.stderr, flush=True)

parts = []
for i in range(0, len(codes), batch_sz):
    sub = codes[i:i + batch_sz]
    data = xtdata.get_market_data_ex(
        field_list=["time", "open", "high", "low", "close", "volume", "amount"],
        stock_list=sub,
        period="5m",
        start_time=s_time,
        end_time=e_time,
        dividend_type="none",
        fill_data=False,
    )
    for code, df in data.items():
        if df is None or len(df) == 0:
            continue
        p = pd.DataFrame({
            "ts": df["time"].to_numpy(dtype=np.int64),
            "symbol": code,
            "open": df["open"].to_numpy(dtype=np.float64),
            "high": df["high"].to_numpy(dtype=np.float64),
            "low": df["low"].to_numpy(dtype=np.float64),
            "close": df["close"].to_numpy(dtype=np.float64),
            # xtdata 5m volume is in lots (100 shares); convert to shares to match commercial Bronze 1:1
            "volume": df["volume"].to_numpy(dtype=np.float64) * 100.0,
            "amount": df["amount"].to_numpy(dtype=np.float64),
        })
        parts.append(p)

out_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
    columns=["ts", "symbol", "open", "high", "low", "close", "volume", "amount"]
)
out_df.to_parquet(out_pq, index=False, compression="zstd")
print(json.dumps({"ok": True, "rows": int(len(out_df)), "stocks": int(out_df["symbol"].nunique()) if len(out_df) else 0}))
'''
    b64_script = base64.b64encode(remote_win_py.encode("utf-8")).decode("ascii")
    payload = {
        "codes": list(codes_qmt),
        "start_time": start_hms,
        "end_time": end_hms,
        "batch_size": int(batch_size),
    }
    b64_cfg = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    win_py_quoted = shlex.quote(win_py_env)

    # WSL wrapper invokes Windows xtquant python using file-based cfg.json (avoids 32KB CreateProcess argv limit)
    remote_bash = f"""set -euo pipefail
WIN_PY={win_py_quoted}
if [ -z "$WIN_PY" ]; then
  for cand in \
    /mnt/c/Users/licb/code/cb-quant/tools/qmt_bridge/.venv/Scripts/python.exe \
    /mnt/c/qmt_bridge/.venv/Scripts/python.exe \
    /mnt/c/Users/licb/qmt_bridge/.venv/Scripts/python.exe; do
    if [ -x "$cand" ]; then WIN_PY="$cand"; break; fi
  done
fi
if [ -z "$WIN_PY" ] || [ ! -x "$WIN_PY" ]; then
  echo "WIN_XTDATA_PY_NOT_FOUND" >&2
  exit 12
fi
TMP_WIN_DIR="/mnt/c/Users/licb/AppData/Local/Temp/hub_v2_5m_sync_$$"
mkdir -p "$TMP_WIN_DIR"
trap 'rm -rf "$TMP_WIN_DIR"' EXIT
echo "{b64_script}" | base64 -d > "$TMP_WIN_DIR/pull_5m.py"
OUT_WIN=$(wslpath -w "$TMP_WIN_DIR/bars_5m.parquet")
SCR_WIN=$(wslpath -w "$TMP_WIN_DIR/pull_5m.py")
CFG_WIN=$(wslpath -w "$TMP_WIN_DIR/cfg.json")
echo "{b64_cfg}" | base64 -d | python3 -c "import json,sys; d=json.load(sys.stdin); d['out_pq']=sys.argv[1]; open(sys.argv[2],'w',encoding='utf-8').write(json.dumps(d))" "$OUT_WIN" "$TMP_WIN_DIR/cfg.json"
"$WIN_PY" "$SCR_WIN" "$CFG_WIN" < /dev/null >&2
cat "$TMP_WIN_DIR/bars_5m.parquet"
"""

    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=6",
            ssh_host,
            "bash",
            "-s",
        ],
        input=remote_bash.encode("utf-8"),
        capture_output=True,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        err_tail = proc.stderr.decode("utf-8", errors="ignore").strip()[-600:]
        raise RuntimeError(f"SSH xtdata 5m fetch failed (rc={proc.returncode}): {err_tail}")

    if not proc.stdout:
        return pd.DataFrame(columns=["ts", "symbol", "open", "high", "low", "close", "volume", "amount"])

    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=True) as tf:
        tf.write(proc.stdout)
        tf.flush()
        return pq.read_table(tf.name).to_pandas()


def _load_daily_equity_counts(
    hub_root: Path,
    *,
    start: pd.Timestamp | str | None = None,
    end: pd.Timestamp | str | None = None,
) -> dict[pd.Timestamp, int]:
    """Count active A-share (SH6/SZ0/SZ3, amount_yuan > 0) stocks per day in ``silver/bars_1d/equities``."""
    eq_dir = hub_root / "silver" / "bars_1d" / "equities"
    if not eq_dir.is_dir():
        return {}
    shards = list_shards_for_range(eq_dir, start=start, end=end)
    if not shards:
        return {}
    counts: dict[pd.Timestamp, int] = {}
    ts_s = pd.Timestamp(start).tz_localize(None) if start is not None else None
    ts_e = pd.Timestamp(end).tz_localize(None) if end is not None else None
    for sp in shards:
        pf = pq.ParquetFile(sp)
        avail = set(pf.schema_arrow.names)
        cols = [c for c in ("date", "code", "amount_yuan") if c in avail]
        if "date" not in cols or "code" not in cols:
            continue
        df = pq.read_table(sp, columns=cols).to_pandas()
        if df.empty:
            continue
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        if ts_s is not None:
            df = df[df["date"] >= ts_s]
        if ts_e is not None:
            df = df[df["date"] <= ts_e]
        if df.empty:
            continue
        if "amount_yuan" in df.columns:
            df = df[pd.to_numeric(df["amount_yuan"], errors="coerce").fillna(0.0) > 0.0]
        df = df[df["code"].astype(str).str.startswith(("SH6", "SZ0", "SZ3"))]
        if df.empty:
            continue
        for dt_val, n_u in df.groupby("date")["code"].nunique().items():
            counts[pd.Timestamp(dt_val).tz_localize(None)] = int(n_u)
    return counts


def _required_daily_stock_count(
    dt: pd.Timestamp,
    eq_counts: dict[pd.Timestamp, int],
    *,
    min_daily_stocks: int,
    min_daily_coverage: float,
) -> tuple[int, int | None]:
    """Return ``(required_count, daily_equity_ref_count_or_none)`` for cross-section completeness guard."""
    ref_cnt = eq_counts.get(dt)
    if ref_cnt is not None and ref_cnt > 0:
        rel_req = max(1, int(math.ceil(ref_cnt * float(min_daily_coverage))))
        if ref_cnt >= int(min_daily_stocks):
            return max(int(min_daily_stocks), rel_req), int(ref_cnt)
        return rel_req, int(ref_cnt)
    return int(min_daily_stocks), None


def sync_micro_5m(
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    *,
    bronze_dir: Path | str = DEFAULT_BRONZE_5M_DIR,
    start_date: str | None = None,
    end_date: str | None = None,
    codes_qmt: Sequence[str] | None = None,
    providers: Sequence[str] | str | None = None,
    ssh_host: str = "win-gpu",
    win_python: str | None = None,
    hot_year: int | None = None,
    fetch_bars_fn: Callable[..., pd.DataFrame] | None = None,
    tencent_fetcher: Callable[..., pd.DataFrame] | None = None,
    sina_fetcher: Callable[..., pd.DataFrame] | None = None,
    xtdata_fetcher: Callable[..., pd.DataFrame] | None = None,
    update_manifest: bool = False,
    max_overlap_diff_bp: float = 25.0,
    min_daily_stocks: int = 3500,
    min_daily_coverage: float = 0.80,
    shift_plus_5min: bool | None = False,
) -> dict[str, Any]:
    """Pull A-share 5m bars via multi-source provider chain (default ``tencent,sina``; ``xtdata`` preserved)
    and incrementally update Bronze/Silver/Gold ``fg_micro_5m``.

    Safeguards:
    - Defaults to ``shift_plus_5min=False`` because Tencent/Sina/xtdata 5m bars are right-closed
      (``09:35..15:00``), eliminating any risk of mis-shifting malformed partial samples.
    - Full-market mode (``codes_qmt`` omitted) enforces a pre-write cross-section completeness gate
      (>= ``min_daily_coverage`` of same-day ``silver/bars_1d/equities`` active SH6/SZ0/SZ3 stocks, or
      ``>= min_daily_stocks`` when daily Silver has no row for that date) so partial drops never
      write corrupt shards or lock the watermark.
    - Auto-watermark derivation (``start_date=None``) self-heals: if the latest Silver ``micro_5m_daily``
      date has an incomplete cross-section, ``eff_start`` rewinds to ``last_dt`` instead of ``last_dt + 1``.
    - Enforces an overlap parity circuit-breaker (``max_overlap_diff_bp``) whenever overlap dates exist.
    """
    t0 = time.perf_counter()
    h_root = Path(hub_root).expanduser()
    b_dir = Path(bronze_dir).expanduser()
    silver_dir = h_root / "silver" / SILVER_MICRO_5M_DAILY_RELPATH
    enforce_cross_section_guard = (codes_qmt is None or len(codes_qmt) == 0) and int(min_daily_stocks) > 0

    # Infer date window if not explicitly provided (guard against empty/NaT shards)
    eff_end = end_date
    if eff_end is None:
        eq_shards = list_shards_for_range(h_root / "silver" / "bars_1d" / "equities")
        for sp in reversed(eq_shards):
            last_eq = pq.read_table(sp, columns=["date"]).column("date").to_pandas()
            mx = pd.to_datetime(last_eq).max() if len(last_eq) else pd.NaT
            if pd.notna(mx):
                eff_end = mx.strftime("%Y-%m-%d")
                break
        if eff_end is None:
            eff_end = pd.Timestamp.now(tz="Asia/Shanghai").strftime("%Y-%m-%d")

    eff_start = start_date
    if eff_start is None:
        s_shards = list_shards_for_range(silver_dir)
        for sp in reversed(s_shards):
            last_tbl = pq.read_table(sp, columns=["date", "code"]).to_pandas()
            if last_tbl.empty:
                continue
            last_tbl["date"] = pd.to_datetime(last_tbl["date"]).dt.tz_localize(None)
            last_dt = last_tbl["date"].max()
            if pd.notna(last_dt):
                last_cnt = int(last_tbl.loc[last_tbl["date"] == last_dt, "code"].nunique())
                is_last_complete = True
                if enforce_cross_section_guard:
                    eq_last = _load_daily_equity_counts(h_root, start=last_dt, end=last_dt)
                    req_last, _ = _required_daily_stock_count(
                        last_dt,
                        eq_last,
                        min_daily_stocks=min_daily_stocks,
                        min_daily_coverage=min_daily_coverage,
                    )
                    is_last_complete = last_cnt >= req_last
                if is_last_complete:
                    eff_start = (last_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                else:
                    eff_start = last_dt.strftime("%Y-%m-%d")
                break
        if eff_start is None:
            eff_start = eff_end

    if eff_start > eff_end:
        return {
            "ok": True,
            "status": "up_to_date",
            "start_date": eff_start,
            "end_date": eff_end,
            "silver_rows": 0,
            "gold_rows": 0,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    provider_meta: dict[str, Any] = {}
    if fetch_bars_fn is not None:
        try:
            bars_df = fetch_bars_fn(
                list(codes_qmt) if codes_qmt is not None else [],
                eff_start,
                eff_end,
                ssh_host=ssh_host,
                win_python=win_python,
            )
            provider_meta = {"provider_chain": ["custom"], "provider_errors": {}}
        except Exception as exc:
            return {
                "ok": False,
                "status": "xtdata_unavailable",
                "start_date": eff_start,
                "end_date": eff_end,
                "error": str(exc),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
    else:
        from .micro_5m_providers import fetch_micro_5m_chain, resolve_micro_5m_providers

        resolved_chain = resolve_micro_5m_providers(providers)
        try:
            bars_df, provider_meta = fetch_micro_5m_chain(
                list(codes_qmt) if codes_qmt is not None else [],
                eff_start,
                eff_end,
                providers=resolved_chain,
                hub_root=h_root,
                ssh_host=ssh_host,
                win_python=win_python,
                tencent_fetcher=tencent_fetcher,
                sina_fetcher=sina_fetcher,
                xtdata_fetcher=xtdata_fetcher,
            )
        except Exception as exc:
            return {
                "ok": False,
                "status": "xtdata_unavailable" if resolved_chain == ("xtdata",) else "providers_unavailable",
                "start_date": eff_start,
                "end_date": eff_end,
                "error": str(exc),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
        if (bars_df is None or bars_df.empty) and provider_meta.get("provider_errors"):
            all_errs = provider_meta["provider_errors"]
            if len(all_errs) == len(resolved_chain):
                return {
                    "ok": False,
                    "status": "xtdata_unavailable" if resolved_chain == ("xtdata",) else "providers_unavailable",
                    "start_date": eff_start,
                    "end_date": eff_end,
                    "provider_meta": provider_meta,
                    "error": "; ".join(f"{k}: {v}" for k, v in all_errs.items()),
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                }

    if bars_df is None or bars_df.empty:
        return {
            "ok": False,
            "status": "empty_bars",
            "start_date": eff_start,
            "end_date": eff_end,
            "provider_meta": provider_meta,
            "error": "5m providers returned 0 rows for requested range",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    # Aggregate once (explicit shift_plus_5min=False for right-closed feeds) and validate before any write
    overlap_audit: dict[str, Any] = {}
    daily_preview = normalize_and_aggregate_bars_5m(bars_df, shift_plus_5min=shift_plus_5min, strict_48=False)
    if daily_preview.empty:
        return {
            "ok": False,
            "status": "empty_complete_48_bars",
            "start_date": eff_start,
            "end_date": eff_end,
            "provider_meta": provider_meta,
            "error": "5m bars yielded 0 complete 48-bar A-share stock-days (check timestamps / shift_plus_5min)",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    # Pre-write cross-section completeness gate (prevents partial fetch from polluting Silver watermark)
    if enforce_cross_section_guard:
        min_p = daily_preview["date"].min()
        max_p = daily_preview["date"].max()
        eq_counts = _load_daily_equity_counts(h_root, start=min_p, end=max_p)
        incomplete_dates: list[dict[str, Any]] = []
        for dt_val, n_u in daily_preview.groupby("date")["code"].nunique().items():
            dt_ts = pd.Timestamp(dt_val).tz_localize(None)
            req_n, ref_n = _required_daily_stock_count(
                dt_ts,
                eq_counts,
                min_daily_stocks=min_daily_stocks,
                min_daily_coverage=min_daily_coverage,
            )
            if int(n_u) < req_n:
                incomplete_dates.append(
                    {
                        "date": dt_ts.strftime("%Y-%m-%d"),
                        "actual_stocks": int(n_u),
                        "required_stocks": int(req_n),
                        "daily_equity_ref": ref_n,
                    }
                )
        if incomplete_dates:
            return {
                "ok": False,
                "status": "incomplete_cross_section",
                "start_date": eff_start,
                "end_date": eff_end,
                "incomplete_dates": incomplete_dates,
                "provider_meta": provider_meta,
                "error": (
                    f"Incomplete 5m cross-section on {len(incomplete_dates)} date(s) "
                    f"(first={incomplete_dates[0]}); aborted write to protect Bronze/Silver/Gold watermark."
                ),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }

    if silver_dir.is_dir():
        ov_shards = list_shards_for_range(silver_dir, start=daily_preview["date"].min(), end=daily_preview["date"].max())
        if ov_shards:
            existing_ov = pd.concat([pq.read_table(sp).to_pandas() for sp in ov_shards], ignore_index=True)
            existing_ov["date"] = pd.to_datetime(existing_ov["date"]).dt.tz_localize(None)
            joined = existing_ov.merge(daily_preview, on=["date", "code"], suffixes=("_old", "_new"))
            if len(joined) >= 20:
                c_diff_bp = np.abs(joined["m5_close_new"] - joined["m5_close_old"]) / np.maximum(joined["m5_close_old"], 1e-6) * 1e4
                med_bp = round(float(np.nanmedian(c_diff_bp)), 4)
                p99_bp = round(float(np.nanpercentile(c_diff_bp, 99)), 4)
                overlap_audit = {
                    "overlap_rows": int(len(joined)),
                    "close_median_diff_bp": med_bp,
                    "close_p99_diff_bp": p99_bp,
                }
                if med_bp > float(max_overlap_diff_bp):
                    return {
                        "ok": False,
                        "status": "overlap_parity_failed",
                        "start_date": eff_start,
                        "end_date": eff_end,
                        "overlap_audit": overlap_audit,
                        "provider_meta": provider_meta,
                        "error": (
                            f"Overlap close parity median diff {med_bp:.2f}bp exceeds threshold "
                            f"{max_overlap_diff_bp:.1f}bp; aborted write to protect Silver/Gold/Bronze."
                        ),
                        "elapsed_sec": round(time.perf_counter() - t0, 2),
                    }

    eff_hot_year = int(hot_year) if hot_year is not None else default_hot_year(h_root)
    upd = update_daily_micro_5m(
        h_root,
        target_date=None,
        bars_5m_df=bars_df,
        bronze_dir=b_dir,
        hot_year=eff_hot_year,
        shift_plus_5min=shift_plus_5min,
        _precomputed_daily=daily_preview,
    )
    upd["start_date"] = eff_start
    upd["end_date"] = eff_end
    upd["overlap_audit"] = overlap_audit
    upd["provider_meta"] = provider_meta

    if update_manifest and upd.get("ok"):
        from .cloud import build_manifest

        m = build_manifest(h_root, preserve_existing=True, write=True, hot_year=eff_hot_year)
        upd["manifest_sha256"] = m.get("manifest_sha256")
    return upd


def sync_micro_5m_from_xtdata(
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    *,
    bronze_dir: Path | str = DEFAULT_BRONZE_5M_DIR,
    start_date: str | None = None,
    end_date: str | None = None,
    codes_qmt: Sequence[str] | None = None,
    ssh_host: str = "win-gpu",
    win_python: str | None = None,
    hot_year: int | None = None,
    fetch_bars_fn: Callable[..., pd.DataFrame] | None = None,
    update_manifest: bool = False,
    max_overlap_diff_bp: float = 25.0,
    min_daily_stocks: int = 3500,
    min_daily_coverage: float = 0.80,
    shift_plus_5min: bool | None = False,
) -> dict[str, Any]:
    """Backward-compatible wrapper that runs :func:`sync_micro_5m` pinned to ``xtdata``."""
    return sync_micro_5m(
        hub_root=hub_root,
        bronze_dir=bronze_dir,
        start_date=start_date,
        end_date=end_date,
        codes_qmt=codes_qmt,
        providers=("xtdata",),
        ssh_host=ssh_host,
        win_python=win_python,
        hot_year=hot_year,
        fetch_bars_fn=fetch_bars_fn,
        update_manifest=update_manifest,
        max_overlap_diff_bp=max_overlap_diff_bp,
        min_daily_stocks=min_daily_stocks,
        min_daily_coverage=min_daily_coverage,
        shift_plus_5min=shift_plus_5min,
    )
