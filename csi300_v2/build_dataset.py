"""Build strict Point-in-Time (PIT) CSI 300 V2 Steady Alpha dataset (2015-01 ~ 2026-11).

Materializes under `~/.qlib/csi300_v2_cache/`:
  1. `csi300_v2_dataset.parquet` — MultiIndex `(datetime, instrument)` for dynamic unbiased CSI 300:
     - Price-volume & microstructure features (curated non-redundant Alpha158 + higher moments)
     - Liquidity & size features (turn_pct, amount_yuan, Amihud illiquidity, log_circ_mv)
     - Strict PIT fundamental / valuation / growth / PEAD features (gated strictly by NOTICE_DATE < trade_date)
     - Industry & PIT audit metadata (`industry`, `pit_notice_date`, `pit_report_date`)
     - Multi-horizon causal labels (`y_1d`, `y_5d`, `y_10d`, `y_1d_open`, `y_5d_open`, `y_1d_neut`, `y_5d_neut`)
     - Execution metadata (`is_limit_up_t1`, `is_limit_down_t1`, `is_suspended_t1`, `raw_close`, `raw_open`, `adj_close`, `open`, `vwap`, `amount_yuan`)
  2. `benchmark_regime.parquet` — strictly causal daily CSI 300 (`SH000300`) regime & market-state features
  3. `csi300_v2_meta.json` — schema, feature groups, yearly coverage stats, and PIT self-check audit results

Usage:
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 ~/code/qlib/.venv/bin/python \
        ~/code/qlib/csi300_v2/build_dataset.py
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any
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
from qlib.contrib.data.loader import Alpha158DL
from qlib.data import D
import requests

CN_TZ = ZoneInfo("Asia/Shanghai")

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
QLIB_CSI300_DIR = Path("~/.qlib/qlib_data/cn_data_csi300").expanduser()
SMALL_CAP_CACHE_DIR = Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache").expanduser()
SMALL_CAP_PANELS_DIR = SMALL_CAP_CACHE_DIR / "panels"

OUT_DIR = Path("~/.qlib/csi300_v2_cache").expanduser()
RAW_SOURCES_DIR = OUT_DIR / "raw_sources"

START_DATE = "2015-01-01"
END_DATE = os.getenv("CSI300_V2_END_DATE") or datetime.now(CN_TZ).strftime("%Y-%m-%d")
LABEL_FETCH_END = os.getenv("CSI300_V2_LABEL_FETCH_END") or (pd.Timestamp(END_DATE) + pd.Timedelta(days=20)).strftime("%Y-%m-%d")

TX_URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
TX_BACKFILL_WINDOWS = [
    ("2014-10-01", "2017-01-31"),
    ("2017-02-01", "2019-01-15"),
]
EM_API_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"

# Curated non-redundant Alpha158 subset (includes all 20 Transformer features + structural diversity)
CURATED_ALPHA158: list[str] = [
    # K-bar geometry
    "KMID", "KLEN", "KMID2", "KUP", "KLOW",
    # Momentum / Trend / Mean-Reversion
    "ROC5", "ROC10", "ROC20", "ROC60",
    "MA5", "MA20", "MA60",
    "BETA10", "BETA20", "BETA60",
    "RSQR5", "RSQR10", "RSQR20", "RSQR60",
    "RESI5", "RESI10", "RESI20",
    "RSV10", "RSV20", "RSV60",
    "IMXD10", "IMXD20",
    # Volatility / Directional asymmetry
    "STD5", "STD20", "STD60",
    "CNTD10", "CNTD20",
    "SUMD10", "SUMD20",
    # Price-Volume interactions
    "CORR5", "CORR10", "CORR20", "CORR60",
    "CORD5", "CORD10", "CORD20", "CORD60",
    "WVMA5", "WVMA20", "WVMA60",
    "VMA5", "VMA20",
    "VSTD5", "VSTD20",
    "VSUMD5", "VSUMD20",
]

EXTRA_PV_FEATURES: list[str] = [
    "vwap_close_spread",
    "intraday_range",
    "overnight_gap",
    "mom_60_5",
    "roc_120",
    "ret_vol_20",
    "ret_vol_60",
    "ret_skew_20",
    "ret_skew_60",
    "downside_vol_20",
]

LIQUIDITY_SIZE_FEATURES: list[str] = [
    "log_circ_mv",
    "turn_pct",
    "log_turn_20",
    "turn_ratio_5_20",
    "turn_std_20",
    "turn_ret_inter_5",
    "turn_ret_inter_20",
    "log_amount_20",
    "amount_ratio_5_20",
    "amihud_20",
]

PIT_FUNDAMENTAL_FEATURES: list[str] = [
    "ep_ttm",
    "bp",
    "roe",
    "gross_margin",
    "ocf_to_np",
    "rev_yoy",
    "np_yoy",
    "np_qoq",
    "earnings_accel",
    "days_since_ann",
    "post_ann_drift_5d",
]

LABEL_COLS: list[str] = [
    "y_1d",
    "y_5d",
    "y_10d",
    "y_1d_open",
    "y_5d_open",
    "y_1d_neut",
    "y_5d_neut",
]

EXECUTION_COLS: list[str] = [
    "is_limit_up_t1",
    "is_limit_down_t1",
    "is_suspended_t1",
    "raw_close",
    "raw_open",
    "adj_close",
    "open",
    "vwap",
    "amount_yuan",
]

META_COLS: list[str] = [
    "industry",
    "pit_notice_date",
    "pit_report_date",
]

MARKET_STATE_COLS: list[str] = [
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "ret_60d",
    "close_vs_ma20",
    "close_vs_ma60",
    "close_vs_ma120",
    "close_vs_ma200",
    "above_ma20",
    "above_ma60",
    "above_ma120",
    "above_ma200",
    "vol_20d",
    "vol_60d",
    "vol_ratio_20_60",
    "dd_252d",
    "breadth_above_ma20",
    "breadth_above_ma60",
    "cs_std_1d",
    "cs_std_5d",
    "cs_turn_mean",
    "cs_turn_ratio_5_20",
]

_thread_local = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
            "Referer": "https://gu.qq.com/",
        })
        _thread_local.session = sess
    return sess


# ---------------------------------------------------------------------------
# Step 1: Load CSI 300 Universe & Calendar
# ---------------------------------------------------------------------------
def load_csi300_instruments() -> tuple[pd.DataFrame, list[str]]:
    inst_path = QLIB_CSI300_DIR / "instruments" / "csi300.txt"
    df = pd.read_csv(inst_path, sep="\t", header=None, names=["code", "start", "end"])
    df["start"] = pd.to_datetime(df["start"])
    df["end"] = pd.to_datetime(df["end"])
    codes = sorted(df["code"].unique().tolist())
    return df, codes


def build_membership_mask(
    inst_df: pd.DataFrame,
    cal: pd.DatetimeIndex,
    codes: list[str],
) -> pd.DataFrame:
    """Exact dynamic unbiased CSI 300 boolean membership matrix [date x code]."""
    mask = pd.DataFrame(False, index=cal, columns=codes)
    cal_vals = cal.values
    for code, grp in inst_df.groupby("code"):
        col_mask = np.zeros(len(cal), dtype=bool)
        for s, e in zip(grp["start"].values, grp["end"].values):
            col_mask |= (cal_vals >= s) & (cal_vals <= e)
        mask[code] = col_mask
    return mask


# ---------------------------------------------------------------------------
# Atomic I/O & Causal VWAP Scale Alignment Helpers
# ---------------------------------------------------------------------------
def _atomic_to_parquet(df: pd.DataFrame, path: Path, **kwargs: Any) -> None:
    """Write a DataFrame to parquet atomically via temporary file + rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp_path, **kwargs)
    tmp_path.replace(path)


def _atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Write UTF-8 text atomically via temporary file + rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding=encoding)
    tmp_path.replace(path)


def align_vwap_to_adj_ohlc(
    vwap: pd.DataFrame | pd.Series,
    open_: pd.DataFrame | pd.Series,
    high: pd.DataFrame | pd.Series,
    low: pd.DataFrame | pd.Series,
    close: pd.DataFrame | pd.Series,
    raw_close: pd.DataFrame | pd.Series | None = None,
) -> pd.DataFrame | pd.Series:
    """Strictly-causal pointwise alignment of Qlib `$vwap` onto the adjusted OHLC scale.

    In `cn_data_csi300`, `$open/$high/$low/$close` are backward-adjusted while `$vwap` was
    unadjusted through early Dec 2026 and flipped to adjusted on `2026-12-08/14+`.
    For any bar where `vwap` already lies inside `[low * 0.90, high * 1.10]`, keep `vwap`.
    Otherwise, if `raw_close > 0` is supplied and `vwap * (close / raw_close)` falls inside
    `[low * 0.90, high * 1.10]`, use that scaled value; else fall back to `(open+high+low+close)/4`.
    """
    ohlc4 = (open_ + high + low + close) / 4.0
    lo_band = low * 0.90
    hi_band = high * 1.10
    in_band = vwap.notna() & low.notna() & high.notna() & (vwap >= lo_band) & (vwap <= hi_band)
    aligned = ohlc4.where(close.notna())

    if raw_close is not None:
        valid_rc = raw_close.notna() & (raw_close > 0) & close.notna() & vwap.notna()
        scaled = (vwap * (close / raw_close.where(valid_rc))).where(valid_rc)
        scaled_ok = scaled.notna() & low.notna() & high.notna() & (scaled >= lo_band) & (scaled <= hi_band)
        aligned = scaled.where(scaled_ok, aligned)

    aligned = vwap.where(in_band, aligned)
    return aligned.astype("float32")


# ---------------------------------------------------------------------------
# Step 2: Backfill 2015-2018 Tencent Raw Daily Data & Splice with small_cap_cache
# ---------------------------------------------------------------------------
def _fetch_tx_one_stock(code: str, windows: list[tuple[str, str]]) -> tuple[str, list[tuple]]:
    tx_code = code[:2].lower() + code[2:]
    sess = _get_session()
    rows_by_date: dict[str, tuple] = {}
    for s, e in windows:
        params = {
            "_var": "kline_day",
            "param": f"{tx_code},day,{s},{e},640,",
            "r": "0.5",
        }
        for attempt in range(3):
            try:
                r = sess.get(TX_URL, params=params, timeout=12)
                text = r.text
                idx = text.find("={")
                if idx < 0:
                    continue
                payload = json.loads(text[idx + 1:])
                d = payload.get("data", {}).get(tx_code, {})
                day_rows = d.get("day", []) if isinstance(d, dict) else []
                for row in day_rows:
                    if not isinstance(row, list) or len(row) < 9:
                        continue
                    dt = str(row[0])
                    if not (s <= dt <= e):
                        continue
                    try:
                        op = float(row[1])
                        cl = float(row[2])
                        hi = float(row[3])
                        lo = float(row[4])
                        vol_lots = float(row[5])
                        turn_pct = float(row[7]) if row[7] not in ("", None) else np.nan
                        amt_wan = float(row[8]) if row[8] not in ("", None) else np.nan
                    except (TypeError, ValueError):
                        continue
                    rows_by_date[dt] = (
                        dt,
                        op,
                        cl,
                        hi,
                        lo,
                        vol_lots * 100.0,
                        turn_pct,
                        amt_wan * 10000.0,
                    )
                break
            except Exception as exc:
                if attempt < 2:
                    time.sleep(0.3 * (attempt + 1))
                else:
                    print(f"[tx-backfill] WARN failed {code} ({s}~{e}) after 3 attempts: {exc}")
    return code, sorted(rows_by_date.values(), key=lambda x: x[0])


def fetch_or_load_tx_backfill(codes: list[str], force: bool = False) -> pd.DataFrame:
    """Fetch 2014-10 ~ 2019-01 raw OHLCV/turnover/amount from Tencent for CSI 300 stocks."""
    RAW_SOURCES_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RAW_SOURCES_DIR / "raw_tx_2015_2018.parquet"
    if cache_path.exists() and not force:
        df = pd.read_parquet(cache_path)
        print(f"[tx-backfill] Loaded cached {cache_path.name}: {len(df):,} rows, {df['code'].nunique()} codes")
        return df

    t0 = time.time()
    print(f"[tx-backfill] Fetching 2015-2018 raw market data via Tencent for {len(codes)} CSI 300 codes...")
    records: list[dict[str, Any]] = []
    empty_cnt = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(_fetch_tx_one_stock, c, TX_BACKFILL_WINDOWS): c for c in codes}
        for fut in as_completed(futs):
            code, rows = fut.result()
            if not rows:
                empty_cnt += 1
                continue
            for dt, op, cl, hi, lo, vol_sh, turn_pct, amt_yuan in rows:
                records.append({
                    "code": code,
                    "date": dt,
                    "raw_open": op,
                    "raw_close": cl,
                    "raw_high": hi,
                    "raw_low": lo,
                    "vol_shares": vol_sh,
                    "turn_pct": turn_pct,
                    "amount_yuan": amt_yuan,
                })
    df = pd.DataFrame(records)
    min_codes = max(1, int(0.5 * len(codes)))
    n_codes = int(df["code"].nunique()) if (not df.empty and "code" in df.columns) else 0
    if df.empty or n_codes < min_codes:
        raise RuntimeError(
            f"[tx-backfill] Aborting cache write: fetched {len(df)} rows / {n_codes} codes "
            f"(minimum required: {min_codes}/{len(codes)}). Existing cache preserved."
        )
    df["date"] = pd.to_datetime(df["date"])
    for col in ["raw_open", "raw_close", "raw_high", "raw_low", "vol_shares", "turn_pct", "amount_yuan"]:
        df[col] = df[col].astype("float32")
    _atomic_to_parquet(df, cache_path, index=False)
    print(
        f"[tx-backfill] Saved {len(df):,} rows ({n_codes} codes, {empty_cnt} empty) "
        f"in {time.time() - t0:.1f}s"
    )
    return df


def build_aligned_market_panels(
    codes: list[str],
    cal_full: pd.DatetimeIndex,
    tx_backfill: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Splice 2015-2018 Tencent backfill with 2019-2026 small_cap_cache panels strictly causally."""
    panel_names = ["raw_open", "raw_close", "raw_high", "raw_low", "vol_shares", "turn_pct", "amount_yuan"]
    panels: dict[str, pd.DataFrame] = {}

    tx_dedup = tx_backfill.drop_duplicates(subset=["code", "date"], keep="last") if not tx_backfill.empty else tx_backfill

    for name in panel_names:
        sc_df = pd.read_parquet(SMALL_CAP_PANELS_DIR / f"{name}.parquet")
        sc_aligned = sc_df.reindex(index=cal_full, columns=codes).astype("float32")
        if not tx_dedup.empty:
            tx_piv = tx_dedup.pivot(index="date", columns="code", values=name).reindex(index=cal_full, columns=codes).astype("float32")
            # Prefer small_cap_cache where non-null (2019-2026), fill 2015-2018 & gaps with Tencent backfill
            combined = sc_aligned.combine_first(tx_piv).astype("float32")
        else:
            combined = sc_aligned
        panels[name] = combined

    # Self-healing SH68 volume unit check (STAR Market volume sometimes reported in shares vs 100-share lots)
    star_cols = [c for c in codes if c.startswith("SH68")]
    if star_cols:
        ratio = (panels["amount_yuan"][star_cols] / (panels["raw_close"][star_cols] * panels["vol_shares"][star_cols])).median().median()
        if pd.notna(ratio) and ratio < 0.05:
            panels["vol_shares"][star_cols] = (panels["vol_shares"][star_cols] / 100.0).astype("float32")

    # Strictly causal float_shares & circ_mv (ZERO bfill — pure backward-looking rolling median + ffill!)
    raw_close = panels["raw_close"]
    raw_high = panels["raw_high"]
    raw_low = panels["raw_low"]
    vol_shares = panels["vol_shares"]
    turn_pct = panels["turn_pct"]

    valid_turn = (turn_pct >= 0.05) & (vol_shares > 0) & (raw_close > 0)
    float_shares_raw = (vol_shares / (turn_pct / 100.0)).where(valid_turn)
    float_shares_causal = float_shares_raw.rolling(10, min_periods=1).median().ffill().astype("float32")
    circ_mv = (raw_close * float_shares_causal).astype("float32")

    # Also align small_cap_cache limit_up / limit_down (2019-2026) and compute strictly causal 2015-2018 limits
    sc_lim_up = pd.read_parquet(SMALL_CAP_PANELS_DIR / "limit_up.parquet").reindex(index=cal_full, columns=codes)
    sc_lim_dn = pd.read_parquet(SMALL_CAP_PANELS_DIR / "limit_down.parquet").reindex(index=cal_full, columns=codes)

    prev_rc = raw_close.shift(1)
    lim_pct = pd.DataFrame(0.10, index=cal_full, columns=codes, dtype="float32")
    if star_cols:
        lim_pct[star_cols] = 0.20
    chinext_cols = [c for c in codes if c.startswith("SZ30")]
    if chinext_cols:
        lim_pct.loc[cal_full >= pd.Timestamp("2020-08-24"), chinext_cols] = 0.20

    # Causal 5% ST detector on Main Board for pre-2019
    main_cols = [c for c in codes if c.startswith(("SH60", "SZ00"))]
    raw_ret = raw_close / prev_rc - 1.0
    if main_cols:
        r_m = raw_ret[main_cols]
        hit5_up = (r_m >= 0.047) & (r_m <= 0.053) & (raw_high[main_cols] <= raw_close[main_cols] + 1e-4)
        hit5_dn = (r_m >= -0.053) & (r_m <= -0.047) & (raw_low[main_cols] >= raw_close[main_cols] - 1e-4)
        is_st_pre = ((hit5_up | hit5_dn).rolling(40, min_periods=1).sum() >= 2)
        lim_pct_main = lim_pct[main_cols].where(~is_st_pre, 0.05)
        lim_pct[main_cols] = lim_pct_main

    calc_lim_up = (
        prev_rc.notna()
        & (raw_close >= prev_rc * (1.0 + lim_pct - 0.002))
        & (raw_high <= raw_close + 1e-4)
    ).fillna(False)
    calc_lim_dn = (
        prev_rc.notna()
        & (raw_close <= prev_rc * (1.0 - lim_pct + 0.002))
        & (raw_low >= raw_close - 1e-4)
    ).fillna(False)

    # Use small_cap_cache limit flags for 2019-2026 where available, calc for 2015-2018 & gaps
    limit_up = sc_lim_up.where(sc_lim_up.notna(), calc_lim_up).astype(bool)
    limit_down = sc_lim_dn.where(sc_lim_dn.notna(), calc_lim_dn).astype(bool)

    panels["circ_mv"] = circ_mv
    panels["limit_up"] = limit_up
    panels["limit_down"] = limit_down
    return panels


# ---------------------------------------------------------------------------
# Step 3: Strict PIT Financial Data (EastMoney RPT_LICO_FN_CPD with TRUE NOTICE_DATE)
# ---------------------------------------------------------------------------
def _statutory_pit_date(report_date: pd.Timestamp) -> pd.Timestamp:
    yr = report_date.year
    mmdd = report_date.strftime("%m%d")
    if mmdd == "1231":
        return pd.Timestamp(f"{yr + 1}-05-01")
    if mmdd == "0331":
        return pd.Timestamp(f"{yr}-05-01")
    if mmdd == "0630":
        return pd.Timestamp(f"{yr}-09-01")
    if mmdd == "0930":
        return pd.Timestamp(f"{yr}-11-01")
    return report_date + pd.Timedelta(days=120)


def _annualize_mult(report_date: pd.Timestamp) -> float:
    return {"0331": 4.0, "0630": 2.0, "0930": 4.0 / 3.0, "1231": 1.0}.get(report_date.strftime("%m%d"), 1.0)


def _fetch_em_batch(code_batch: list[str]) -> list[dict[str, Any]]:
    sess = _get_session()
    code6_list = [c[2:] for c in code_batch]
    in_clause = ",".join(f'"{c6}"' for c6 in code6_list)
    cols = (
        "SECURITY_CODE,SECURITY_NAME_ABBR,REPORTDATE,NOTICE_DATE,UPDATE_DATE,"
        "BASIC_EPS,TOTAL_OPERATE_INCOME,PARENT_NETPROFIT,WEIGHTAVG_ROE,"
        "YSTZ,SJLTZ,BPS,MGJYXJJE,XSMLL,YSHZ,SJLHZ,PUBLISHNAME"
    )
    out: list[dict[str, Any]] = []
    page = 1
    while True:
        params = {
            "sortColumns": "REPORTDATE,SECURITY_CODE",
            "sortTypes": "-1,1",
            "pageSize": "500",
            "pageNumber": str(page),
            "reportName": "RPT_LICO_FN_CPD",
            "columns": cols,
            "filter": f"(SECURITY_CODE in ({in_clause}))(REPORTDATE>='2013-01-01')",
        }
        data_json = None
        for attempt in range(3):
            try:
                r = sess.get(EM_API_URL, params=params, timeout=15)
                data_json = r.json()
                break
            except Exception as exc:
                if attempt < 2:
                    time.sleep(0.5 * (attempt + 1))
                else:
                    print(f"[em-pit] WARN batch failed (page {page}, {len(code_batch)} codes) after 3 attempts: {exc}")
        if not data_json or not data_json.get("result") or not data_json["result"].get("data"):
            break
        out.extend(data_json["result"]["data"])
        total_pages = int(data_json["result"].get("pages", 1))
        if page >= total_pages:
            break
        page += 1
    return out


def fetch_or_load_em_financials(codes: list[str], force: bool = False) -> pd.DataFrame:
    """Fetch 2013-2026 quarterly financials with TRUE original NOTICE_DATE for all CSI 300 stocks."""
    RAW_SOURCES_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RAW_SOURCES_DIR / "raw_em_pit_financials.parquet"
    if cache_path.exists() and not force:
        df = pd.read_parquet(cache_path)
        print(f"[em-pit] Loaded cached {cache_path.name}: {len(df):,} rows, {df['code'].nunique()} codes")
        return df

    t0 = time.time()
    code_map = {c[2:]: c for c in codes}
    batches = [codes[i:i + 8] for i in range(0, len(codes), 8)]
    print(f"[em-pit] Fetching EastMoney RPT_LICO_FN_CPD (with TRUE NOTICE_DATE) for {len(codes)} codes in {len(batches)} batches...")

    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_fetch_em_batch, b) for b in batches]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())

    df = pd.DataFrame(all_rows)
    if df.empty or "SECURITY_CODE" not in df.columns:
        raise RuntimeError(
            f"[em-pit] Aborting cache write: fetched empty response for {len(codes)} codes. Existing cache preserved."
        )
    df["code"] = df["SECURITY_CODE"].astype(str).str.zfill(6).map(code_map)
    df = df.dropna(subset=["code"]).copy()

    df["report_date"] = pd.to_datetime(df["REPORTDATE"], errors="coerce").dt.normalize()
    df["notice_date"] = pd.to_datetime(df["NOTICE_DATE"], errors="coerce").dt.normalize()
    df["update_date"] = pd.to_datetime(df["UPDATE_DATE"], errors="coerce").dt.normalize()

    num_cols = [
        "BASIC_EPS", "TOTAL_OPERATE_INCOME", "PARENT_NETPROFIT", "WEIGHTAVG_ROE",
        "YSTZ", "SJLTZ", "BPS", "MGJYXJJE", "XSMLL", "YSHZ", "SJLHZ",
    ]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["report_date"]).drop_duplicates(subset=["code", "report_date"], keep="last")
    df = df.sort_values(["code", "report_date"]).reset_index(drop=True)
    min_codes = max(1, int(0.7 * len(codes)))
    n_codes = int(df["code"].nunique())
    if n_codes < min_codes:
        raise RuntimeError(
            f"[em-pit] Aborting cache write: only {n_codes}/{len(codes)} codes returned "
            f"(minimum required: {min_codes}). Existing cache preserved."
        )
    _atomic_to_parquet(df, cache_path, index=False)
    print(f"[em-pit] Saved {len(df):,} quarterly filings ({n_codes}/{len(codes)} codes) in {time.time() - t0:.1f}s")
    return df


def fetch_or_load_baostock_industry(codes: list[str], force: bool = False) -> dict[str, str]:
    """Fetch BaoStock CSRC industry classification as fallback for stocks missing EastMoney PUBLISHNAME."""
    RAW_SOURCES_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RAW_SOURCES_DIR / "raw_baostock_industry.parquet"
    if cache_path.exists() and not force:
        bdf = pd.read_parquet(cache_path)
    else:
        try:
            import baostock as bs

            lg = bs.login()
            if lg.error_code != "0":
                return {}
            try:
                rs = bs.query_stock_industry()
                rows = []
                while rs.error_code == "0" and rs.next():
                    rows.append(rs.get_row_data())
                bdf = pd.DataFrame(rows, columns=rs.fields)
            finally:
                bs.logout()
            if not bdf.empty:
                _atomic_to_parquet(bdf, cache_path, index=False)
        except Exception as e:
            print(f"[baostock] Industry fallback skipped due to error: {e}")
            return {}

    out: dict[str, str] = {}
    code_set = set(codes)
    for _, r in bdf.iterrows():
        raw_c = str(r.get("code", ""))
        ind = str(r.get("industry", "")).strip()
        if "." not in raw_c or not ind:
            continue
        ex, num = raw_c.split(".", 1)
        qcode = f"{ex.upper()}{num}"
        if qcode in code_set:
            out[qcode] = ind
    return out


def build_strict_pit_fundamental_panels(
    em_df: pd.DataFrame,
    codes: list[str],
    cal_full: pd.DatetimeIndex,
    raw_close: pd.DataFrame,
    adj_close: pd.DataFrame,
    bs_ind_map: dict[str, str],
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build strictly causal PIT financial panels gated by `effective_notice_date < trade_date`.

    Returns:
      - pit_panels: dict of 11 feature panels [cal_full x codes]
      - industry_panel: DataFrame of string industry labels [cal_full x codes]
      - notice_date_panel: DataFrame of active notice_date (datetime64[ns]) [cal_full x codes]
      - report_date_panel: DataFrame of active report_date (datetime64[ns]) [cal_full x codes]
      - pit_build_stats: summary dict for metadata
    """
    n_days = len(cal_full)
    n_codes = len(codes)
    cal_ns = cal_full.values  # datetime64[ns]
    code_to_idx = {c: i for i, c in enumerate(codes)}

    # Pre-allocate numpy arrays for ultra-fast vectorized/per-stock PIT assembly
    arrs: dict[str, np.ndarray] = {
        "eps_ttm_adj": np.full((n_days, n_codes), np.nan, dtype=np.float32),
        "bps": np.full((n_days, n_codes), np.nan, dtype=np.float32),
        "roe": np.full((n_days, n_codes), np.nan, dtype=np.float32),
        "gross_margin": np.full((n_days, n_codes), np.nan, dtype=np.float32),
        "ocf_to_np": np.full((n_days, n_codes), np.nan, dtype=np.float32),
        "rev_yoy": np.full((n_days, n_codes), np.nan, dtype=np.float32),
        "np_yoy": np.full((n_days, n_codes), np.nan, dtype=np.float32),
        "np_qoq": np.full((n_days, n_codes), np.nan, dtype=np.float32),
        "earnings_accel": np.full((n_days, n_codes), np.nan, dtype=np.float32),
        "days_since_ann": np.full((n_days, n_codes), np.nan, dtype=np.float32),
        "post_ann_drift_5d": np.full((n_days, n_codes), np.nan, dtype=np.float32),
    }
    notice_arr = np.full((n_days, n_codes), np.datetime64("NaT"), dtype="datetime64[ns]")
    report_arr = np.full((n_days, n_codes), np.datetime64("NaT"), dtype="datetime64[ns]")

    adj_close_vals = adj_close.values  # [n_days, n_codes]
    ind_arr = np.full((n_days, n_codes), "", dtype=object)

    fallback_notice_cnt = 0
    total_filings = 0
    em_ind_codes: set[str] = set()
    bs_fallback_cnt = 0

    for code, grp in em_df.groupby("code"):
        if code not in code_to_idx:
            continue
        j = code_to_idx[code]

        # Build list of filings with strictly conservative effective_notice_date & PIT industry
        filings: list[dict[str, Any]] = []
        for _, r in grp.iterrows():
            rd = r["report_date"]
            nd = r["notice_date"]
            total_filings += 1
            # Strict guard: if notice_date is missing or impossibly earlier than report_date, fallback to statutory date
            if pd.isna(nd) or nd < rd:
                nd = _statutory_pit_date(rd)
                fallback_notice_cnt += 1
            raw_ind = r.get("PUBLISHNAME", None)
            ind_str = ""
            if pd.notna(raw_ind):
                s_ind = str(raw_ind).strip()
                if s_ind and s_ind.lower() not in ("nan", "none"):
                    ind_str = s_ind
            filings.append({
                "report_date": rd,
                "notice_date": nd,
                "industry": ind_str,
                "eps": float(r["BASIC_EPS"]) if pd.notna(r["BASIC_EPS"]) else np.nan,
                "np": float(r["PARENT_NETPROFIT"]) if pd.notna(r["PARENT_NETPROFIT"]) else np.nan,
                "bps": float(r["BPS"]) if pd.notna(r["BPS"]) else np.nan,
                "roe": float(r["WEIGHTAVG_ROE"]) if pd.notna(r["WEIGHTAVG_ROE"]) else np.nan,
                "gross_margin": float(r["XSMLL"]) / 100.0 if pd.notna(r["XSMLL"]) else np.nan,
                "ocf_ps": float(r["MGJYXJJE"]) if pd.notna(r["MGJYXJJE"]) else np.nan,
                "rev_yoy": float(r["YSTZ"]) / 100.0 if pd.notna(r["YSTZ"]) else np.nan,
                "np_yoy": float(r["SJLTZ"]) / 100.0 if pd.notna(r["SJLTZ"]) else np.nan,
                "np_qoq": float(r["SJLHZ"]) / 100.0 if pd.notna(r["SJLHZ"]) else np.nan,
            })

        # Sort chronologically by (notice_date, report_date) so events unfold strictly causally
        filings.sort(key=lambda x: (x["notice_date"], x["report_date"]))

        # Strictly causal truncation-invariant industry seed:
        # ONLY filings already disclosed BEFORE cal_full[0] (start_pos == 0) may seed the window start.
        # NEVER pull an in-window future first filing (0 < start_pos < n_days) backward into [:first_s_pos]!
        pre_window_ind = ""
        for f in filings:
            if f["industry"]:
                f_sp = int(np.searchsorted(cal_ns, f["notice_date"].to_datetime64(), side="right"))
                if f_sp == 0:
                    pre_window_ind = f["industry"]
                if f_sp < n_days:
                    em_ind_codes.add(code)

        # Track available filings by report_date strictly as they are announced
        avail_by_rd: dict[pd.Timestamp, dict[str, Any]] = {}
        active_rd: pd.Timestamp | None = None
        cur_ind = pre_window_ind

        # Group filings by notice_date (multiple reports like Q4 + Q1 often release same day)
        notice_events: list[tuple[pd.Timestamp, list[dict[str, Any]]]] = []
        for f in filings:
            if notice_events and notice_events[-1][0] == f["notice_date"]:
                notice_events[-1][1].append(f)
            else:
                notice_events.append((f["notice_date"], [f]))

        # Compute state transitions and fill intervals strictly starting at first trading day > notice_date
        event_states: list[tuple[int, pd.Timestamp, dict[str, Any]]] = []
        for nd, ev_filings in notice_events:
            # First trading day STRICTLY AFTER notice_date (guarantees notice_date < trade_date!)
            start_pos = int(np.searchsorted(cal_ns, nd.to_datetime64(), side="right"))
            ev_ind = cur_ind
            for f in ev_filings:
                avail_by_rd[f["report_date"]] = f
                if active_rd is None or f["report_date"] >= active_rd:
                    active_rd = f["report_date"]
                if f["industry"]:
                    ev_ind = f["industry"]
            cur_ind = ev_ind
            if active_rd is None or start_pos >= n_days:
                continue

            cur = avail_by_rd[active_rd]
            mmdd = active_rd.strftime("%m%d")
            yr = active_rd.year
            mult = _annualize_mult(active_rd)

            # TTM Net Profit -> current-share-basis EPS_TTM (split-adjusted!)
            prev_q4 = avail_by_rd.get(pd.Timestamp(f"{yr - 1}-12-31"))
            prev_same_q = avail_by_rd.get(pd.Timestamp(f"{yr - 1}-{mmdd[:2]}-{mmdd[2:]}"))

            eps_cur = cur["eps"]
            np_cur = cur["np"]
            eps_ttm_adj = np.nan
            if mmdd == "1231":
                eps_ttm_adj = eps_cur
            elif (
                prev_q4 is not None
                and prev_same_q is not None
                and np.isfinite(np_cur)
                and np.isfinite(prev_q4["np"])
                and np.isfinite(prev_same_q["np"])
                and np.isfinite(eps_cur)
                and abs(eps_cur) > 1e-4
                and np_cur * eps_cur > 0
            ):
                np_ttm = np_cur + prev_q4["np"] - prev_same_q["np"]
                implied_shares = np_cur / eps_cur
                if implied_shares > 0:
                    eps_ttm_adj = np_ttm / implied_shares
            elif np.isfinite(eps_cur):
                eps_ttm_adj = eps_cur * mult

            # TTM ROE (eliminates Q1/Q2/Q3 seasonality)
            roe_cur = cur["roe"]
            roe_ttm = np.nan
            if mmdd == "1231":
                roe_ttm = roe_cur / 100.0 if np.isfinite(roe_cur) else np.nan
            elif (
                prev_q4 is not None
                and prev_same_q is not None
                and np.isfinite(roe_cur)
                and np.isfinite(prev_q4["roe"])
                and np.isfinite(prev_same_q["roe"])
            ):
                roe_ttm = (roe_cur + prev_q4["roe"] - prev_same_q["roe"]) / 100.0
            elif np.isfinite(roe_cur):
                roe_ttm = (roe_cur * mult) / 100.0

            # OCF to Net Profit (clipped to fixed constant [-10, 10] when |EPS| > 0.02)
            ocf_to_np = np.nan
            if np.isfinite(cur["ocf_ps"]) and np.isfinite(eps_cur) and abs(eps_cur) > 0.02:
                ocf_to_np = float(np.clip(cur["ocf_ps"] / eps_cur, -10.0, 10.0))

            # Earnings acceleration: current np_yoy minus previous available report's np_yoy
            earlier_rds = sorted(rd for rd in avail_by_rd.keys() if rd < active_rd)
            earnings_accel = np.nan
            if earlier_rds and np.isfinite(cur["np_yoy"]):
                prev_rep = avail_by_rd[earlier_rds[-1]]
                if np.isfinite(prev_rep["np_yoy"]):
                    earnings_accel = cur["np_yoy"] - prev_rep["np_yoy"]

            # Pre-announcement baseline price index (strictly <= notice_date, i.e., start_pos - 1)
            t_pre = start_pos - 1
            p_pre = float(adj_close_vals[t_pre, j]) if (t_pre >= 0 and np.isfinite(adj_close_vals[t_pre, j]) and adj_close_vals[t_pre, j] > 0) else np.nan

            state = {
                "report_date": active_rd,
                "notice_date": cur["notice_date"],
                "industry": cur_ind,
                "eps_ttm_adj": eps_ttm_adj,
                "bps": cur["bps"],
                "roe": roe_ttm,
                "gross_margin": cur["gross_margin"],
                "ocf_to_np": ocf_to_np,
                "rev_yoy": cur["rev_yoy"],
                "np_yoy": cur["np_yoy"],
                "np_qoq": cur["np_qoq"],
                "earnings_accel": earnings_accel,
                "t_first_after": start_pos,
                "p_pre": p_pre,
            }
            # Merge if multiple events map to same start_pos (e.g. weekend announcements)
            if event_states and event_states[-1][0] == start_pos:
                event_states[-1] = (start_pos, nd, state)
            else:
                event_states.append((start_pos, nd, state))

        # Strictly causal pre-window fill: ONLY pre_window_ind (notice_date < cal_full[0]) may populate
        # [:first_s_pos]; if no pre-window filing exists, [:first_s_pos] stays empty (falls back to UNKNOWN/CSRC).
        if event_states and event_states[0][0] > 0 and pre_window_ind:
            ind_arr[: event_states[0][0], j] = pre_window_ind
        elif (not event_states) and pre_window_ind:
            ind_arr[:, j] = pre_window_ind

        # Write intervals [start_pos, next_start_pos)
        for idx_ev, (s_pos, _nd, st) in enumerate(event_states):
            e_pos = event_states[idx_ev + 1][0] if idx_ev + 1 < len(event_states) else n_days
            if s_pos >= e_pos:
                continue

            arrs["eps_ttm_adj"][s_pos:e_pos, j] = st["eps_ttm_adj"]
            arrs["bps"][s_pos:e_pos, j] = st["bps"]
            arrs["roe"][s_pos:e_pos, j] = st["roe"]
            arrs["gross_margin"][s_pos:e_pos, j] = st["gross_margin"]
            arrs["ocf_to_np"][s_pos:e_pos, j] = st["ocf_to_np"]
            arrs["rev_yoy"][s_pos:e_pos, j] = st["rev_yoy"]
            arrs["np_yoy"][s_pos:e_pos, j] = st["np_yoy"]
            arrs["np_qoq"][s_pos:e_pos, j] = st["np_qoq"]
            arrs["earnings_accel"][s_pos:e_pos, j] = st["earnings_accel"]
            if st["industry"]:
                ind_arr[s_pos:e_pos, j] = st["industry"]

            nd64 = st["notice_date"].to_datetime64()
            rd64 = st["report_date"].to_datetime64()
            notice_arr[s_pos:e_pos, j] = nd64
            report_arr[s_pos:e_pos, j] = rd64

            # Strictly positive calendar days since announcement (>= 1)
            dsa = ((cal_ns[s_pos:e_pos] - nd64) / np.timedelta64(1, "D")).astype(np.float32)
            arrs["days_since_ann"][s_pos:e_pos, j] = dsa

            # Strictly causal post_ann_drift_5d:
            # On trading day t >= t_first_after, use price at min(t, t_first_after + 4) / p_pre - 1
            p_pre = st["p_pre"]
            if np.isfinite(p_pre) and p_pre > 0:
                t_first = st["t_first_after"]
                t_indices = np.arange(s_pos, e_pos)
                t_end = np.minimum(t_indices, min(t_first + 4, n_days - 1))
                p_end = adj_close_vals[t_end, j]
                arrs["post_ann_drift_5d"][s_pos:e_pos, j] = (p_end / p_pre - 1.0).astype(np.float32)

    # Convert to DataFrames and compute valuation ratios using unadjusted raw_close
    rc_pos = raw_close.where(raw_close > 0)
    eps_ttm_df = pd.DataFrame(arrs["eps_ttm_adj"], index=cal_full, columns=codes, dtype="float32")
    bps_df = pd.DataFrame(arrs["bps"], index=cal_full, columns=codes, dtype="float32")

    pit_panels: dict[str, pd.DataFrame] = {
        "ep_ttm": (eps_ttm_df / rc_pos).astype("float32"),
        "bp": (bps_df / rc_pos).astype("float32"),
        "roe": pd.DataFrame(arrs["roe"], index=cal_full, columns=codes, dtype="float32"),
        "gross_margin": pd.DataFrame(arrs["gross_margin"], index=cal_full, columns=codes, dtype="float32"),
        "ocf_to_np": pd.DataFrame(arrs["ocf_to_np"], index=cal_full, columns=codes, dtype="float32"),
        "rev_yoy": pd.DataFrame(arrs["rev_yoy"], index=cal_full, columns=codes, dtype="float32"),
        "np_yoy": pd.DataFrame(arrs["np_yoy"], index=cal_full, columns=codes, dtype="float32"),
        "np_qoq": pd.DataFrame(arrs["np_qoq"], index=cal_full, columns=codes, dtype="float32"),
        "earnings_accel": pd.DataFrame(arrs["earnings_accel"], index=cal_full, columns=codes, dtype="float32"),
        "days_since_ann": pd.DataFrame(arrs["days_since_ann"], index=cal_full, columns=codes, dtype="float32"),
        "post_ann_drift_5d": pd.DataFrame(arrs["post_ann_drift_5d"], index=cal_full, columns=codes, dtype="float32"),
    }

    # Fill remaining empty industry cells with BaoStock CSRC fallback or UNKNOWN (never overwriting PIT values!)
    unknown_ind_codes = 0
    for j, c in enumerate(codes):
        col = ind_arr[:, j]
        empty_mask = col == ""
        if np.any(empty_mask):
            if c in bs_ind_map:
                col[empty_mask] = f"CSRC_{bs_ind_map[c]}"
                if c not in em_ind_codes:
                    bs_fallback_cnt += 1
            else:
                col[empty_mask] = "UNKNOWN"
                if c not in em_ind_codes:
                    unknown_ind_codes += 1

    ind_df = pd.DataFrame(ind_arr, index=cal_full, columns=codes)
    notice_df = pd.DataFrame(notice_arr, index=cal_full, columns=codes)
    report_df = pd.DataFrame(report_arr, index=cal_full, columns=codes)

    unique_inds = set(pd.unique(ind_arr.ravel()).tolist())
    pit_stats = {
        "total_em_filings": int(total_filings),
        "fallback_to_statutory_notice_count": int(fallback_notice_cnt),
        "codes_with_em_industry": int(len(em_ind_codes)),
        "codes_with_baostock_industry_fallback": int(bs_fallback_cnt),
        "codes_unknown_industry": int(unknown_ind_codes),
        "unique_industries": int(len(unique_inds)),
    }
    return pit_panels, ind_df, notice_df, report_df, pit_stats


# ---------------------------------------------------------------------------
# Step 4: Cross-Sectional OLS Neutralization (Strictly Per Trade Date)
# ---------------------------------------------------------------------------
def neutralize_cross_section(
    df: pd.DataFrame,
    y_col: str,
    size_col: str = "log_circ_mv",
    ind_col: str = "industry",
    min_ind_count: int = 3,
) -> pd.Series:
    """Strictly per-date OLS residualization: y ~ intercept + industry_dummies + z(log_circ_mv).

    Zero time leakage: each trade_date cross-section is solved independently.
    Industries with < min_ind_count valid stocks on a given date are pooled into 'OTHER_SMALL'
    so singleton dummies never zero out residuals.
    """
    out = pd.Series(np.nan, index=df.index, dtype="float32")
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

        # Standardize size cross-sectionally on this date only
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

        # Pool rare industries (< min_ind_count stocks on this date)
        uniq, counts = np.unique(ind_raw, return_counts=True)
        keep_inds = set(uniq[counts >= min_ind_count])
        ind_clean = np.where(np.isin(ind_raw, list(keep_inds)), ind_raw, "__OTHER__")
        uniq_clean = sorted(set(ind_clean))

        # Build design matrix [intercept, (K-1) industry dummies, size]
        cols_X = [np.ones(n_valid, dtype=np.float64)]
        if len(uniq_clean) > 1:
            for cat in uniq_clean[1:]:
                cols_X.append((ind_clean == cat).astype(np.float64))
        if use_size:
            cols_X.append(sz_z)
        X = np.column_stack(cols_X)

        beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
        resid = yv - X @ beta

        res_full = np.full(len(grp), np.nan, dtype=np.float32)
        res_full[valid] = resid.astype(np.float32)
        out.loc[grp.index] = res_full

    return out


# ---------------------------------------------------------------------------
# Step 5: Build Benchmark & Market-State Regime Table (Strictly Causal)
# ---------------------------------------------------------------------------
def build_benchmark_regime(
    cal_out: pd.DatetimeIndex,
    adj_close_panel: pd.DataFrame,
    turn_pct_panel: pd.DataFrame,
    turn_ratio_panel: pd.DataFrame,
    membership_mask: pd.DataFrame,
) -> pd.DataFrame:
    """Build strictly causal daily CSI 300 (SH000300) regime & market-state features."""
    bm_raw = D.features(
        ["SH000300"],
        ["$open", "$close", "$high", "$low", "$volume"],
        start_time="2014-01-01",
        end_time=END_DATE,
    )
    bm = bm_raw.xs("SH000300", level="instrument").sort_index()
    bm.columns = ["open", "close", "high", "low", "volume"]

    close = bm["close"]
    ret_1d = close.pct_change(1)
    bm["ret_1d"] = ret_1d
    bm["ret_5d"] = close.pct_change(5)
    bm["ret_20d"] = close.pct_change(20)
    bm["ret_60d"] = close.pct_change(60)

    for w in [20, 60, 120, 200]:
        ma = close.rolling(w, min_periods=max(5, w // 4)).mean()
        bm[f"ma{w}"] = ma
        bm[f"close_vs_ma{w}"] = close / ma - 1.0
        bm[f"above_ma{w}"] = (close > ma).astype("float32")

    bm["vol_20d"] = ret_1d.rolling(20, min_periods=5).std() * np.sqrt(252.0)
    bm["vol_60d"] = ret_1d.rolling(60, min_periods=15).std() * np.sqrt(252.0)
    bm["vol_ratio_20_60"] = bm["vol_20d"] / (bm["vol_60d"] + 1e-6)
    roll_hi_252 = close.rolling(252, min_periods=1).max()
    bm["dd_252d"] = close / roll_hi_252 - 1.0

    # Strictly causal cross-sectional CSI 300 breadth & dispersion using T-day dynamic constituents
    ma20_s = adj_close_panel.rolling(20, min_periods=5).mean()
    ma60_s = adj_close_panel.rolling(60, min_periods=15).mean()
    ret1_s = adj_close_panel.pct_change(1)
    ret5_s = adj_close_panel.pct_change(5)

    in_univ = membership_mask.reindex(index=adj_close_panel.index)
    above20_s = (adj_close_panel > ma20_s).where(in_univ & adj_close_panel.notna() & ma20_s.notna())
    above60_s = (adj_close_panel > ma60_s).where(in_univ & adj_close_panel.notna() & ma60_s.notna())

    bm["breadth_above_ma20"] = above20_s.mean(axis=1).reindex(bm.index).astype("float32")
    bm["breadth_above_ma60"] = above60_s.mean(axis=1).reindex(bm.index).astype("float32")
    bm["cs_std_1d"] = ret1_s.where(in_univ).std(axis=1).reindex(bm.index).astype("float32")
    bm["cs_std_5d"] = ret5_s.where(in_univ).std(axis=1).reindex(bm.index).astype("float32")
    bm["cs_turn_mean"] = turn_pct_panel.where(in_univ).mean(axis=1).reindex(bm.index).astype("float32")
    bm["cs_turn_ratio_5_20"] = turn_ratio_panel.where(in_univ).mean(axis=1).reindex(bm.index).astype("float32")

    bm = bm.reindex(cal_out)
    bm.index.name = "datetime"
    for col in bm.columns:
        bm[col] = bm[col].astype("float32")
    return bm


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Build CSI 300 V2 PIT Dataset")
    parser.add_argument("--force-fetch", action="store_true", help="Re-fetch external Tencent/EastMoney/BaoStock caches")
    parser.add_argument(
        "--vwap-scale",
        choices=["adj", "raw_qlib"],
        default="adj",
        help="Align Qlib $vwap onto adjusted OHLC scale ('adj', default) or preserve raw Qlib $vwap ('raw_qlib').",
    )
    args = parser.parse_args()

    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_SOURCES_DIR.mkdir(parents=True, exist_ok=True)

    print("[init] Initializing Qlib on cn_data_csi300 (kernels=1)...")
    qlib.init(provider_uri=str(QLIB_CSI300_DIR), region=REG_CN, kernels=1)

    cal_all = pd.DatetimeIndex(D.calendar(freq="day"))
    cal_full = cal_all[(cal_all >= pd.Timestamp(START_DATE)) & (cal_all <= pd.Timestamp(LABEL_FETCH_END))]
    cal_out = cal_all[(cal_all >= pd.Timestamp(START_DATE)) & (cal_all <= pd.Timestamp(END_DATE))]
    inst_df, codes = load_csi300_instruments()
    print(
        f"[init] Calendar full={len(cal_full)} ({cal_full[0].date()}~{cal_full[-1].date()}), "
        f"out={len(cal_out)} ({cal_out[0].date()}~{cal_out[-1].date()}), unique CSI 300 stocks={len(codes)}"
    )

    membership_full = build_membership_mask(inst_df, cal_full, codes)
    daily_cnts = membership_full.loc[cal_out].sum(axis=1)
    print(
        f"[init] Dynamic CSI 300 daily constituent count: "
        f"min={int(daily_cnts.min())}, median={int(daily_cnts.median())}, max={int(daily_cnts.max())}"
    )

    # 1) Fetch / load external caches (Tencent 2015-2018, EastMoney PIT financials, BaoStock industry)
    tx_backfill = fetch_or_load_tx_backfill(codes, force=args.force_fetch)
    em_df = fetch_or_load_em_financials(codes, force=args.force_fetch)
    bs_ind_map = fetch_or_load_baostock_industry(codes, force=args.force_fetch)

    # 2) Load Qlib curated Alpha158 + raw OHLCV/VWAP + causal forward labels across ALL 667 codes
    print("[qlib] Loading curated Alpha158 + OHLCV + multi-horizon causal labels...")
    t_q = time.time()
    a158_fields, a158_names = Alpha158DL.get_feature_config()
    a158_map = dict(zip(a158_names, a158_fields))

    selected_fields = [a158_map[name] for name in CURATED_ALPHA158]
    selected_names = list(CURATED_ALPHA158)

    extra_exprs = [
        ("adj_close", "$close"),
        ("open", "$open"),
        ("high", "$high"),
        ("low", "$low"),
        ("vwap", "$vwap"),
        ("volume", "$volume"),
        ("vwap_close_spread", "($vwap - $close) / ($close + 1e-12)"),
        ("intraday_range", "($high - $low) / ($close + 1e-12)"),
        ("overnight_gap", "$open / (Ref($close, 1) + 1e-12) - 1"),
        ("mom_60_5", "Ref($close, 5) / (Ref($close, 60) + 1e-12) - 1"),
        ("roc_120", "$close / (Ref($close, 120) + 1e-12) - 1"),
        ("y_1d", "Ref($close, -2) / Ref($close, -1) - 1"),
        ("y_5d", "Ref($close, -6) / Ref($close, -1) - 1"),
        ("y_10d", "Ref($close, -11) / Ref($close, -1) - 1"),
        ("y_1d_open", "Ref($open, -2) / Ref($open, -1) - 1"),
        ("y_5d_open", "Ref($open, -6) / Ref($open, -1) - 1"),
    ]
    all_fields = selected_fields + [e for _, e in extra_exprs]
    all_names = selected_names + [n for n, _ in extra_exprs]

    q_df = D.features(codes, all_fields, start_time=START_DATE, end_time=LABEL_FETCH_END)
    q_df.columns = all_names
    # Qlib returns MultiIndex (instrument, datetime); swap to (datetime, instrument)
    q_df = q_df.swaplevel("instrument", "datetime").sort_index()
    print(f"[qlib] Loaded {q_df.shape} in {time.time() - t_q:.1f}s")

    # Build continuous stock panels [cal_full x codes] for rolling stats & PIT alignment
    adj_close_panel = q_df["adj_close"].unstack(level="instrument").reindex(index=cal_full, columns=codes).astype("float32")
    q_vol_panel = q_df["volume"].unstack(level="instrument").reindex(index=cal_full, columns=codes).astype("float32")

    # Higher-moment return features (strictly causal rolling on continuous stock history)
    print("[features] Computing higher-moment price-volume & liquidity/size panels...")
    ret_1d_panel = adj_close_panel.pct_change(1)
    ret_vol_20 = ret_1d_panel.rolling(20, min_periods=5).std().astype("float32")
    ret_vol_60 = ret_1d_panel.rolling(60, min_periods=15).std().astype("float32")
    ret_skew_20 = ret_1d_panel.rolling(20, min_periods=10).skew().astype("float32")
    ret_skew_60 = ret_1d_panel.rolling(60, min_periods=20).skew().astype("float32")
    neg_ret = ret_1d_panel.clip(upper=0.0)
    downside_vol_20 = np.sqrt((neg_ret ** 2).rolling(20, min_periods=5).mean()).astype("float32")

    # 3) Splice market panels (2015-2026) & compute liquidity/size + T+1 execution flags
    mkt = build_aligned_market_panels(codes, cal_full, tx_backfill)
    circ_mv = mkt["circ_mv"]
    turn_pct = mkt["turn_pct"]
    amount_yuan = mkt["amount_yuan"]
    raw_close = mkt["raw_close"]
    raw_open = mkt["raw_open"]

    log_circ_mv = np.log(circ_mv.where(circ_mv > 0)).astype("float32")
    turn_ma5 = turn_pct.rolling(5, min_periods=1).mean()
    turn_ma20 = turn_pct.rolling(20, min_periods=5).mean()
    turn_sd20 = turn_pct.rolling(20, min_periods=5).std()
    log_turn_20 = np.log(turn_ma20.clip(lower=0.0) + 1e-4).astype("float32")
    turn_ratio_5_20 = (turn_ma5 / (turn_ma20 + 1e-4)).astype("float32")
    turn_std_20 = (turn_sd20 / (turn_ma20 + 1e-4)).astype("float32")
    turn_ret_inter_5 = (ret_1d_panel * turn_pct).rolling(5, min_periods=2).mean().astype("float32")
    turn_ret_inter_20 = (ret_1d_panel * turn_pct).rolling(20, min_periods=5).mean().astype("float32")

    amt_ma5 = amount_yuan.rolling(5, min_periods=1).mean()
    amt_ma20 = amount_yuan.rolling(20, min_periods=5).mean()
    log_amount_20 = np.log(amt_ma20.clip(lower=0.0) + 1.0).astype("float32")
    amount_ratio_5_20 = (amt_ma5 / (amt_ma20 + 1.0)).astype("float32")
    amihud_daily = ret_1d_panel.abs() / (amount_yuan / 1e8 + 1e-6)
    amihud_20 = np.log(amihud_daily.rolling(20, min_periods=5).mean().clip(lower=0.0) + 1e-6).astype("float32")

    # Execution flags for T+1 (computed on full continuous stock history before CSI 300 masking!)
    is_limit_up_t1 = mkt["limit_up"].shift(-1).fillna(False).astype(bool)
    is_limit_down_t1 = mkt["limit_down"].shift(-1).fillna(False).astype(bool)
    suspended_today = (q_vol_panel.fillna(0.0) <= 0.0) | adj_close_panel.isna()
    is_suspended_t1 = suspended_today.shift(-1).fillna(True).astype(bool)

    # 4) Build strict PIT fundamental panels (gated strictly by NOTICE_DATE < trade_date)
    print("[pit] Building strict PIT fundamental / valuation / growth / PEAD panels...")
    t_p = time.time()
    pit_panels, ind_panel, notice_panel, report_panel, pit_build_stats = build_strict_pit_fundamental_panels(
        em_df=em_df,
        codes=codes,
        cal_full=cal_full,
        raw_close=raw_close,
        adj_close=adj_close_panel,
        bs_ind_map=bs_ind_map,
    )
    print(f"[pit] Built 11 PIT panels in {time.time() - t_p:.1f}s ({pit_build_stats})")

    # 5) Assemble final MultiIndex (datetime, instrument) strictly masked to dynamic CSI 300 (2015-01 ~ 2026-11-26)
    print("[assemble] Masking to dynamic unbiased CSI 300 (2015-01-05 ~ 2026-11-26)...")
    mem_out = membership_full.loc[cal_out]
    mem_stack = mem_out.stack()
    active_idx = mem_stack[mem_stack].index
    active_idx.names = ["datetime", "instrument"]

    # Helper to align any [cal_full x codes] panel to active_idx cleanly
    def _extract_panel(p: pd.DataFrame) -> pd.Series:
        s = p.loc[cal_out].stack(future_stack=True)
        s.index.names = ["datetime", "instrument"]
        return s.reindex(active_idx)

    # Start with Qlib columns reindexed to active_idx
    q_cols_keep = (
        CURATED_ALPHA158
        + ["vwap_close_spread", "intraday_range", "overnight_gap", "mom_60_5", "roc_120"]
        + ["y_1d", "y_5d", "y_10d", "y_1d_open", "y_5d_open"]
        + ["adj_close", "open", "vwap"]
    )
    ds = q_df[q_cols_keep].reindex(active_idx).copy()

    if args.vwap_scale == "adj":
        open_panel = q_df["open"].unstack(level="instrument").reindex(index=cal_full, columns=codes).astype("float32")
        high_panel = q_df["high"].unstack(level="instrument").reindex(index=cal_full, columns=codes).astype("float32")
        low_panel = q_df["low"].unstack(level="instrument").reindex(index=cal_full, columns=codes).astype("float32")
        vwap_panel = q_df["vwap"].unstack(level="instrument").reindex(index=cal_full, columns=codes).astype("float32")
        adj_vwap_panel = align_vwap_to_adj_ohlc(
            vwap_panel, open_panel, high_panel, low_panel, adj_close_panel, raw_close=raw_close
        )
        vwap_close_spread_panel = (adj_vwap_panel - adj_close_panel) / (adj_close_panel + 1e-12)
        ds["vwap"] = _extract_panel(adj_vwap_panel).astype("float32")
        ds["vwap_close_spread"] = _extract_panel(vwap_close_spread_panel).astype("float32")

    # Add higher-moment PV features
    for nm, pnl in [
        ("ret_vol_20", ret_vol_20),
        ("ret_vol_60", ret_vol_60),
        ("ret_skew_20", ret_skew_20),
        ("ret_skew_60", ret_skew_60),
        ("downside_vol_20", downside_vol_20),
    ]:
        ds[nm] = _extract_panel(pnl).astype("float32")

    # Add liquidity & size features
    for nm, pnl in [
        ("log_circ_mv", log_circ_mv),
        ("turn_pct", turn_pct),
        ("log_turn_20", log_turn_20),
        ("turn_ratio_5_20", turn_ratio_5_20),
        ("turn_std_20", turn_std_20),
        ("turn_ret_inter_5", turn_ret_inter_5),
        ("turn_ret_inter_20", turn_ret_inter_20),
        ("log_amount_20", log_amount_20),
        ("amount_ratio_5_20", amount_ratio_5_20),
        ("amihud_20", amihud_20),
    ]:
        ds[nm] = _extract_panel(pnl).astype("float32")

    # Add strict PIT fundamental features
    for nm in PIT_FUNDAMENTAL_FEATURES:
        ds[nm] = _extract_panel(pit_panels[nm]).astype("float32")

    # Add metadata & execution columns
    ds["industry"] = _extract_panel(ind_panel).astype(str)
    ds["pit_notice_date"] = _extract_panel(notice_panel)
    ds["pit_report_date"] = _extract_panel(report_panel)

    ds["is_limit_up_t1"] = _extract_panel(is_limit_up_t1).fillna(False).astype(bool)
    ds["is_limit_down_t1"] = _extract_panel(is_limit_down_t1).fillna(False).astype(bool)
    ds["is_suspended_t1"] = _extract_panel(is_suspended_t1).fillna(True).astype(bool)
    ds["raw_close"] = _extract_panel(raw_close).astype("float32")
    ds["raw_open"] = _extract_panel(raw_open).astype("float32")
    ds["amount_yuan"] = _extract_panel(amount_yuan).astype("float32")

    # Drop rows where adj_close is missing (e.g., before listing or data gap inside membership span)
    # Wait: keep all active CSI 300 rows where adj_close is present (suspended stocks in Qlib still carry last close or NaN)
    before_rows = len(ds)
    ds = ds[ds["adj_close"].notna()].copy()
    print(f"[assemble] Rows after filtering valid adj_close: {len(ds):,} (dropped {before_rows - len(ds):,} empty rows)")

    # Replace inf/-inf in numeric feature columns with NaN
    feature_cols = CURATED_ALPHA158 + EXTRA_PV_FEATURES + LIQUIDITY_SIZE_FEATURES + PIT_FUNDAMENTAL_FEATURES
    for col in feature_cols:
        ds[col] = ds[col].replace([np.inf, -np.inf], np.nan).astype("float32")

    # 6) Strictly per-date cross-sectional OLS neutralization for y_1d_neut and y_5d_neut
    print("[labels] Computing strictly per-date industry + log_circ_mv OLS-neutralized labels...")
    t_n = time.time()
    ds["y_1d_neut"] = neutralize_cross_section(ds, "y_1d")
    ds["y_5d_neut"] = neutralize_cross_section(ds, "y_5d")
    for col in ["y_1d", "y_5d", "y_10d", "y_1d_open", "y_5d_open", "y_1d_neut", "y_5d_neut"]:
        ds[col] = ds[col].replace([np.inf, -np.inf], np.nan).astype("float32")
    print(f"[labels] Neutralization completed in {time.time() - t_n:.1f}s")

    # Reorder columns cleanly
    ordered_cols = feature_cols + META_COLS + LABEL_COLS + EXECUTION_COLS
    ds = ds[ordered_cols].sort_index()

    # 7) Build benchmark_regime.parquet
    print("[regime] Building strictly causal benchmark_regime.parquet...")
    bm_df = build_benchmark_regime(
        cal_out=cal_out,
        adj_close_panel=adj_close_panel,
        turn_pct_panel=turn_pct,
        turn_ratio_panel=turn_ratio_5_20,
        membership_mask=membership_full,
    )

    # -----------------------------------------------------------------------
    # Step 8: Strict PIT & Anti-Leakage Self-Audit Assertions
    # -----------------------------------------------------------------------
    print("[audit] Running strict PIT & causality self-checks...")
    dt_idx = ds.index.get_level_values("datetime")
    has_notice = ds["pit_notice_date"].notna()
    same_or_future = int((ds.loc[has_notice, "pit_notice_date"] >= dt_idx[has_notice]).sum())
    assert same_or_future == 0, f"PIT VIOLATION: {same_or_future} rows have pit_notice_date >= trade_date!"

    min_dsa = float(ds["days_since_ann"].min()) if ds["days_since_ann"].notna().any() else np.nan
    assert np.isnan(min_dsa) or min_dsa >= 1.0, f"PIT VIOLATION: min days_since_ann={min_dsa} < 1!"

    # Check neutralization orthogonality
    neut_size_corrs = []
    for _dt, g in ds[["y_5d_neut", "log_circ_mv"]].dropna().groupby(level="datetime"):
        if len(g) >= 50 and g["log_circ_mv"].std() > 1e-6 and g["y_5d_neut"].std() > 1e-6:
            neut_size_corrs.append(abs(float(g["y_5d_neut"].corr(g["log_circ_mv"]))))
    mean_abs_neut_size_corr = float(np.mean(neut_size_corrs)) if neut_size_corrs else np.nan

    # Spot-check 5 real stocks across an actual earnings announcement date
    spot_checks: list[dict[str, Any]] = []
    for chk_code in ["SH600519", "SH600036", "SZ000858", "SZ300750", "SH601318"]:
        try:
            sub = ds.xs(chk_code, level="instrument")
        except KeyError:
            continue
        # Find a 2024 annual/interim report transition
        sub_24 = sub.loc["2024-01-01":"2024-12-31"]
        changed = sub_24[sub_24["pit_notice_date"] != sub_24["pit_notice_date"].shift(1)].dropna(subset=["pit_notice_date"])
        if len(changed) < 2:
            continue
        ev_dt = changed.index[1]
        pos = sub.index.get_loc(ev_dt)
        before_dt = sub.index[max(0, pos - 1)]
        row_b = sub.loc[before_dt]
        row_a = sub.loc[ev_dt]
        spot_checks.append({
            "instrument": chk_code,
            "before_date": str(before_dt.date()),
            "before_notice_date": str(pd.Timestamp(row_b["pit_notice_date"]).date()) if pd.notna(row_b["pit_notice_date"]) else None,
            "before_report_date": str(pd.Timestamp(row_b["pit_report_date"]).date()) if pd.notna(row_b["pit_report_date"]) else None,
            "before_roe": round(float(row_b["roe"]), 5) if pd.notna(row_b["roe"]) else None,
            "after_date": str(ev_dt.date()),
            "after_notice_date": str(pd.Timestamp(row_a["pit_notice_date"]).date()) if pd.notna(row_a["pit_notice_date"]) else None,
            "after_report_date": str(pd.Timestamp(row_a["pit_report_date"]).date()) if pd.notna(row_a["pit_report_date"]) else None,
            "after_roe": round(float(row_a["roe"]), 5) if pd.notna(row_a["roe"]) else None,
            "after_days_since_ann": int(row_a["days_since_ann"]) if pd.notna(row_a["days_since_ann"]) else None,
            "strict_notice_lt_trade_date": bool(pd.Timestamp(row_a["pit_notice_date"]) < ev_dt),
        })

    # Compute yearly coverage % (non-NaN %) by feature group and per PIT fundamental feature
    yrs = ds.index.get_level_values("datetime").year
    yearly_group_coverage: dict[str, dict[str, float]] = {}
    yearly_pit_detail: dict[str, dict[str, float]] = {}
    yearly_row_counts: dict[str, int] = {}
    feature_groups = {
        "price_volume": CURATED_ALPHA158 + EXTRA_PV_FEATURES,
        "liquidity_size": LIQUIDITY_SIZE_FEATURES,
        "pit_fundamental": PIT_FUNDAMENTAL_FEATURES,
    }
    for yr in sorted(yrs.unique()):
        sub_y = ds[yrs == yr]
        ys = str(int(yr))
        yearly_row_counts[ys] = int(len(sub_y))
        yearly_group_coverage[ys] = {
            gname: round(float(sub_y[gcols].notna().mean().mean() * 100.0), 2)
            for gname, gcols in feature_groups.items()
        }
        yearly_pit_detail[ys] = {
            col: round(float(sub_y[col].notna().mean() * 100.0), 2)
            for col in PIT_FUNDAMENTAL_FEATURES + ["log_circ_mv", "turn_pct", "y_5d", "y_5d_neut", "y_10d"]
        }

    # Save outputs
    ds_path = OUT_DIR / "csi300_v2_dataset.parquet"
    bm_path = OUT_DIR / "benchmark_regime.parquet"
    meta_path = OUT_DIR / "csi300_v2_meta.json"

    _atomic_to_parquet(ds, ds_path)
    _atomic_to_parquet(bm_df, bm_path)

    meta = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(ds_path),
        "benchmark_regime_path": str(bm_path),
        "date_range": [
            str(ds.index.get_level_values("datetime").min().date()),
            str(ds.index.get_level_values("datetime").max().date()),
        ],
        "trading_days": int(ds.index.get_level_values("datetime").nunique()),
        "total_rows": int(len(ds)),
        "total_cols": int(ds.shape[1]),
        "unique_instruments": int(ds.index.get_level_values("instrument").nunique()),
        "daily_constituent_count": {
            "min": int(ds.groupby(level="datetime").size().min()),
            "median": float(ds.groupby(level="datetime").size().median()),
            "max": int(ds.groupby(level="datetime").size().max()),
        },
        "schema": {
            "index": ["datetime", "instrument"],
            "feature_cols": feature_cols,
            "feature_count": len(feature_cols),
            "feature_groups": feature_groups,
            "meta_cols": META_COLS,
            "label_cols": LABEL_COLS,
            "execution_cols": EXECUTION_COLS,
            "benchmark_regime_cols": list(bm_df.columns),
            "market_state_cols": MARKET_STATE_COLS,
        },
        "yearly_row_counts": yearly_row_counts,
        "yearly_group_coverage_pct": yearly_group_coverage,
        "yearly_pit_and_key_coverage_pct": yearly_pit_detail,
        "pit_audit": {
            "gating_rule": "strictly effective_notice_date < trade_date (never <=, never REPORTDATE)",
            "pit_ann_source": "eastmoney_RPT_LICO_FN_CPD_original_NOTICE_DATE",
            "notice_date_source": "EastMoney RPT_LICO_FN_CPD original NOTICE_DATE (NOT AkShare UPDATE_DATE which shifts +1yr on comparative filings); statutory deadline fallback only if NOTICE_DATE is missing or < REPORTDATE",
            "restatement_note": "EastMoney RPT_LICO_FN_CPD stores restated accounting figures on prior periods while preserving original NOTICE_DATE; strictly causal date gating is enforced.",
            "same_or_future_notice_rows": same_or_future,
            "same_or_future_notice_pct": 0.0,
            "min_days_since_ann": min_dsa,
            "mean_abs_daily_corr_y5d_neut_vs_log_circ_mv": round(mean_abs_neut_size_corr, 6),
            "build_stats": pit_build_stats,
            "spot_checks": spot_checks,
        },
    }
    _atomic_write_text(meta_path, json.dumps(meta, indent=2, ensure_ascii=False))

    print("\n" + "=" * 72)
    print(f"CSI 300 V2 Dataset Build Complete in {time.time() - t_start:.1f}s")
    print(f"  Dataset : {ds_path} -> shape={ds.shape}, size={ds_path.stat().st_size / 1e6:.1f} MB")
    print(f"  Regime  : {bm_path} -> shape={bm_df.shape}, size={bm_path.stat().st_size / 1e3:.1f} KB")
    print(f"  Meta    : {meta_path}")
    print(f"  PIT Self-Check: same_or_future_notice_rows={same_or_future} (0.0%), min_days_since_ann={min_dsa:.1f}")
    print(f"  Neutralization: mean |corr(y_5d_neut, log_circ_mv)| = {mean_abs_neut_size_corr:.6f}")
    print("  Yearly group coverage %:")
    for ys, cov in yearly_group_coverage.items():
        print(f"    {ys}: rows={yearly_row_counts[ys]:6d} | PV={cov['price_volume']:5.1f}% | LiqSize={cov['liquidity_size']:5.1f}% | PIT_Fund={cov['pit_fundamental']:5.1f}%")
    print("=" * 72)


if __name__ == "__main__":
    main()
