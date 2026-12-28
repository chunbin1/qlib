"""ETF Official Unit NAV / IOPV Causal Premium & 5-Minute Intraday Checkpoints Sidecar (``silver/etf_5m_daily``).

Populates and maintains ``~/.qlib/hub_v2/silver/etf_5m_daily/year=YYYY[_ytd].parquet`` plus permanent
raw 5m Bronze archive ``~/.qlib/bronze/etf_5m/YYYY-MM.parquet`` for all Hub-v2 exchange-traded funds.

Hard guarantees:
  - **Zero ``import qlib``** dependency.
  - **Zero Cold-Shard Mutation**: ``sync_etf_nav_5m`` only upserts shards with ``year >= hot_year``;
    ``bootstrap_etf_5m_daily`` builds ``silver/etf_5m_daily`` without ever touching ``silver/bars_1d/etfs``
    or ``silver/micro_5m_daily``.
  - **Strictly Causal Split- & Dividend-Aligned NAV Premium (Percentage Points)**:
    - Domestic CN ETFs & HK QDII ETFs (``SH513180``, ``SZ159740``): ``T`` evening publishes ``FSRQ == T``
      before ``T+1`` open (falling back to post-close ``iopv_close[T]`` or split/dividend-adjusted
      ``FSRQ <= T-1`` if queried intraday before evening ``T`` NAV publication).
    - US QDII ETFs (``SH513100``, ``SZ159941``, ``SH513500``): ``T`` evening publishes ``FSRQ == T-1``
      (US ``T-1`` close NAV), so day ``T`` post-close strictly anchors ``max(nav_date <= T - 1 calendar day)``
      (falling back to post-close ``iopv_close[T]`` if ``FSRQ == T-1`` is not yet published).
    - Aligns non-halted split benchmark dates (e.g. ``SZ159941 @ 2022-07-04``, ``SH512480 @ 2026-07-02``),
      halted split dates (e.g. ``SH513100 @ 2022-01-13``, ``SH513500 @ 2022-03-29``, ``SH512480 @ 2021-03-26``),
      and cash ex-dividend dates (e.g. ``SH511260 @ 2026-12-22``) with zero artificial premium spikes.
  - **Causal Morning-Halt & 5m Checkpoint Invariants**:
    - For halted morning slots (``slot < first_slot`` or ``morning_halted == True``),
      ``m5_amt_0935 = m5_amt_0935_0945 = m5_amt_0935_1000 = m5_amt_up_to_1030 = 0.0`` and
      ``m5_c_0935..m5_c_1030 = NaN`` (NEVER backfills ``10:30`` resumption prices into ``09:35..10:30``!).
    - For non-halted historical days without raw 5m bars, keeps ``m5_*`` as ``NaN`` so readers naturally
      fall back to daily ``raw_open``.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cn_data_hub import calendar as hub_calendar
from cn_data_hub import codes as hub_codes
from cn_data_hub import io as hub_io

from .contract import (
    DEFAULT_BRONZE_ETF_5M_DIR,
    DEFAULT_HUB_ROOT,
    ETF_M5_CHECKPOINT_COLS_19,
    ETF_M5_EXTRA_CHECKPOINT_COLS,
    SILVER_DOMAIN_RELPATHS,
    SILVER_ETF_5M_DAILY_COLS,
    SILVER_ETF_5M_DAILY_RELPATH,
    SILVER_ETF_5M_DAILY_SCHEMA,
    default_hot_year,
    list_shards_for_range,
    read_year_shards_dedup_arrow,
    shard_filename,
    utc_now_iso,
    write_parquet_zstd_atomic,
)
from .micro_5m import (
    BRONZE_5M_SCHEMA,
    CANON_5M_MINS,
    DAY_MS,
    UTC8_MS,
    _detect_left_closed_shift_ms,
    hub_code_to_bronze_symbol,
    is_etf_hub_code,
    map_symbol_to_hub_code,
)
from .micro_5m_providers import fetch_micro_5m_chain

log = logging.getLogger("cn_data_hub.v2.etf_nav_5m")

US_QDII_ETFS: frozenset[str] = frozenset({"SH513100", "SZ159941", "SH513500"})
HK_QDII_ETFS: frozenset[str] = frozenset({"SH513180", "SZ159740"})

EASTMONEY_PINGZHONG_URL = "https://fund.eastmoney.com/pingzhongdata/{code6}.js"
EASTMONEY_LSJZ_URL = "https://api.fund.eastmoney.com/f10/lsjz"
SINA_FUND_NAV_URL = "https://stock.finance.sina.com.cn/fundInfo/api/openapi.php/CaihuiFundInfoService.getNav"
EASTMONEY_FUND_ANN_URL = "https://np-anotice-stock.eastmoney.com/api/security/ann"
TENCENT_QUOTE_URL = "https://qt.gtimg.cn/q="

_NET_WORTH_RE = re.compile(r"var\s+Data_netWorthTrend\s*=\s*(\[.*?\])\s*;", re.S)
_YEARLY_OR_MONTHLY_PQ_RE = re.compile(r"^(\d{4})(?:-(\d{2}))?\.parquet$")

ALL_ETF_M5_COLS: tuple[str, ...] = ETF_M5_CHECKPOINT_COLS_19 + ETF_M5_EXTRA_CHECKPOINT_COLS


def _default_http_get_text(
    url: str,
    *,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = 12.0,
    encoding: str | None = None,
) -> str:
    import requests

    hdrs = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    if headers:
        hdrs.update(headers)
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            resp = requests.get(url, params=dict(params) if params else None, headers=hdrs, timeout=timeout)
            resp.raise_for_status()
            if encoding is not None:
                return resp.content.decode(encoding, errors="ignore")
            return resp.text
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < 2:
                time.sleep(0.25 * (2**attempt))
    raise RuntimeError(f"HTTP GET failed ({url}): {last_exc}") from None


# ---------------------------------------------------------------------------
# 1. Official Unit NAV & Real-Time/Post-Close IOPV Fetchers
# ---------------------------------------------------------------------------
def parse_eastmoney_pingzhong_nav(js_text: str, *, start_date: str = "2018-12-01", end_date: str | None = None) -> pd.DataFrame:
    """Parse Eastmoney ``pingzhongdata/{code6}.js`` ``Data_netWorthTrend`` into canonical NAV DataFrame."""
    m = _NET_WORTH_RE.search(js_text or "")
    if not m:
        return pd.DataFrame(columns=["nav_date", "unit_nav", "nav_ret_pct", "unit_money"])
    arr = json.loads(m.group(1))
    if not isinstance(arr, list) or not arr:
        return pd.DataFrame(columns=["nav_date", "unit_nav", "nav_ret_pct", "unit_money"])
    df = pd.DataFrame(arr)
    if "x" not in df.columns or "y" not in df.columns:
        return pd.DataFrame(columns=["nav_date", "unit_nav", "nav_ret_pct", "unit_money"])
    nav_dt = pd.to_datetime(
        pd.to_datetime(pd.to_numeric(df["x"], errors="coerce") + UTC8_MS, unit="ms").dt.strftime("%Y-%m-%d"),
        errors="coerce",
    )
    out = pd.DataFrame(
        {
            "nav_date": nav_dt,
            "unit_nav": pd.to_numeric(df["y"], errors="coerce"),
            "nav_ret_pct": pd.to_numeric(df.get("equityReturn"), errors="coerce") if "equityReturn" in df.columns else np.nan,
            "unit_money": df["unitMoney"].fillna("").astype(str) if "unitMoney" in df.columns else "",
        }
    )
    out = out.dropna(subset=["nav_date", "unit_nav"])
    out = out[out["unit_nav"] > 0.0]
    if start_date:
        out = out[out["nav_date"] >= pd.Timestamp(start_date)]
    if end_date:
        out = out[out["nav_date"] <= pd.Timestamp(end_date)]
    return out.sort_values("nav_date", kind="mergesort").drop_duplicates("nav_date", keep="last").reset_index(drop=True)


def fetch_eastmoney_pingzhong_nav(
    code: str,
    *,
    start_date: str = "2018-12-01",
    end_date: str | None = None,
    http_get: Callable[..., str] | None = None,
) -> pd.DataFrame:
    norm = hub_codes.normalize_code(code)
    code6 = norm[2:]
    getter = http_get or _default_http_get_text
    text = getter(
        EASTMONEY_PINGZHONG_URL.format(code6=code6),
        headers={"Referer": "https://fund.eastmoney.com/"},
        timeout=15.0,
    )
    return parse_eastmoney_pingzhong_nav(text, start_date=start_date, end_date=end_date)


def fetch_eastmoney_lsjz_recent(
    code: str,
    *,
    start_date: str = "2018-12-01",
    end_date: str | None = None,
    page_size: int = 40,
    http_get: Callable[..., str] | None = None,
) -> pd.DataFrame:
    """Fetch recent ETF Official Unit NAV rows from ``api.fund.eastmoney.com/f10/lsjz``."""
    norm = hub_codes.normalize_code(code)
    code6 = norm[2:]
    getter = http_get or _default_http_get_text
    params: dict[str, Any] = {
        "fundCode": code6,
        "pageIndex": 1,
        "pageSize": min(40, max(1, int(page_size))),
        "startDate": start_date,
    }
    if end_date:
        params["endDate"] = end_date
    text = getter(
        EASTMONEY_LSJZ_URL,
        params=params,
        headers={"Referer": f"https://fundf10.eastmoney.com/jjjz_{code6}.html"},
        timeout=10.0,
    )
    js = json.loads(text)
    rows = ((js.get("Data") or {}).get("LSJZList")) or []
    if not rows:
        return pd.DataFrame(columns=["nav_date", "unit_nav", "nav_ret_pct", "unit_money"])
    df = pd.DataFrame(rows)
    out = pd.DataFrame(
        {
            "nav_date": pd.to_datetime(df["FSRQ"], errors="coerce"),
            "unit_nav": pd.to_numeric(df["DWJZ"], errors="coerce"),
            "nav_ret_pct": pd.to_numeric(df.get("JZZZL"), errors="coerce") if "JZZZL" in df.columns else np.nan,
            "unit_money": df["FHFCZ"].fillna("").astype(str) if "FHFCZ" in df.columns else "",
        }
    )
    out = out.dropna(subset=["nav_date", "unit_nav"])
    out = out[out["unit_nav"] > 0.0]
    if start_date:
        out = out[out["nav_date"] >= pd.Timestamp(start_date)]
    if end_date:
        out = out[out["nav_date"] <= pd.Timestamp(end_date)]
    return out.sort_values("nav_date", kind="mergesort").drop_duplicates("nav_date", keep="last").reset_index(drop=True)


def fetch_sina_etf_nav_history(
    code: str,
    *,
    start_date: str = "2018-12-01",
    end_date: str | None = None,
    max_pages: int = 10,
    page_size: int = 1000,
    http_get: Callable[..., str] | None = None,
) -> pd.DataFrame:
    """Independent fallback ETF Official Unit NAV fetcher via Sina ``CaihuiFundInfoService.getNav``."""
    norm = hub_codes.normalize_code(code)
    code6 = norm[2:]
    getter = http_get or _default_http_get_text
    eff_end = end_date or pd.Timestamp.now(tz="Asia/Shanghai").strftime("%Y-%m-%d")
    rows: list[dict[str, Any]] = []
    for page in range(1, max(1, int(max_pages)) + 1):
        text = getter(
            SINA_FUND_NAV_URL,
            params={
                "symbol": code6,
                "datefrom": start_date,
                "dateto": eff_end,
                "page": page,
                "num": int(page_size),
            },
            timeout=15.0,
        )
        js = json.loads(text)
        data = ((js.get("result") or {}).get("data")) or {}
        batch = data.get("data") or []
        if not batch:
            break
        rows.extend(batch)
        tot = int(data.get("total_num") or 0)
        if len(rows) >= tot or len(batch) < int(page_size):
            break
    if not rows:
        return pd.DataFrame(columns=["nav_date", "unit_nav", "nav_ret_pct", "unit_money"])
    df = pd.DataFrame(rows)
    out = pd.DataFrame(
        {
            "nav_date": pd.to_datetime(df["fbrq"].astype(str).str.slice(0, 10), errors="coerce"),
            "unit_nav": pd.to_numeric(df["jjjz"], errors="coerce"),
            "nav_ret_pct": np.nan,
            "unit_money": "",
        }
    )
    out = out.dropna(subset=["nav_date", "unit_nav"])
    out = out[out["unit_nav"] > 0.0]
    if start_date:
        out = out[out["nav_date"] >= pd.Timestamp(start_date)]
    if end_date:
        out = out[out["nav_date"] <= pd.Timestamp(end_date)]
    return out.sort_values("nav_date", kind="mergesort").drop_duplicates("nav_date", keep="last").reset_index(drop=True)


def fetch_etf_nav_with_fallback(
    code: str,
    *,
    start_date: str = "2018-12-01",
    end_date: str | None = None,
    http_get: Callable[..., str] | None = None,
) -> pd.DataFrame:
    """Fetch full ETF NAV series via Eastmoney ``pingzhongdata`` (+ ``lsjz`` tail merge), falling back to Sina."""
    em_df = pd.DataFrame(columns=["nav_date", "unit_nav", "nav_ret_pct", "unit_money"])
    try:
        em_df = fetch_eastmoney_pingzhong_nav(code, start_date=start_date, end_date=end_date, http_get=http_get)
    except Exception as exc:  # noqa: BLE001
        log.warning("Eastmoney pingzhongdata failed for %s: %s; trying Sina fallback", code, exc)

    # Supplement latest few days from lsjz if pingzhongdata CDN lags by 1 evening
    try:
        ls_df = fetch_eastmoney_lsjz_recent(
            code, start_date=start_date, end_date=end_date, page_size=20, http_get=http_get
        )
        if not ls_df.empty:
            if em_df.empty:
                em_df = ls_df
            else:
                em_df = (
                    pd.concat([em_df, ls_df], ignore_index=True)
                    .sort_values("nav_date", kind="mergesort")
                    .drop_duplicates("nav_date", keep="first")
                    .reset_index(drop=True)
                )
    except Exception:  # noqa: BLE001
        pass

    if not em_df.empty:
        return em_df
    return fetch_sina_etf_nav_history(code, start_date=start_date, end_date=end_date, http_get=http_get)


def parse_tencent_etf_iopv_quotes(text: str) -> dict[str, dict[str, Any]]:
    """Parse ``qt.gtimg.cn`` quote lines for ETF real-time / post-close ``iopv`` (`parts[78]`) & ``nav`` (`parts[81]`)."""
    out: dict[str, dict[str, Any]] = {}
    for line in (text or "").strip().splitlines():
        if '="' not in line:
            continue
        prefix, body = line.split('="', 1)
        tx = prefix.split("v_")[-1].strip()
        try:
            code = hub_codes.normalize_code(tx)
        except ValueError:
            continue
        parts = body.rstrip('";').split("~")
        if len(parts) < 38:
            continue

        def _f(idx: int, parts_v: list[str] = parts) -> float:
            if idx >= len(parts_v) or not str(parts_v[idx]).strip():
                return float("nan")
            try:
                return float(parts_v[idx])
            except (TypeError, ValueError):
                return float("nan")

        ts_raw = str(parts[30]).strip()
        d_str = f"{ts_raw[:4]}-{ts_raw[4:6]}-{ts_raw[6:8]}" if len(ts_raw) >= 8 and ts_raw[:8].isdigit() else ""
        last_px = _f(3)
        iopv = _f(78)
        prem_pct = _f(77)
        latest_nav = _f(81)
        if not math.isfinite(prem_pct) and math.isfinite(last_px) and last_px > 0 and math.isfinite(iopv) and iopv > 0:
            prem_pct = (last_px / iopv - 1.0) * 100.0
        out[code] = {
            "code": code,
            "date": d_str,
            "timestamp": ts_raw,
            "is_post_close": hub_calendar.is_post_close_timestamp(ts_raw),
            "last_price": last_px,
            "iopv": iopv if (math.isfinite(iopv) and iopv > 0) else float("nan"),
            "iopv_premium_pct": prem_pct if math.isfinite(prem_pct) else float("nan"),
            "latest_nav": latest_nav if (math.isfinite(latest_nav) and latest_nav > 0) else float("nan"),
        }
    return out


def fetch_tencent_etf_iopv_snapshots(
    codes: Sequence[str],
    *,
    http_get: Callable[..., str] | None = None,
) -> dict[str, dict[str, Any]]:
    norm_codes = [hub_codes.normalize_code(c) for c in codes]
    if not norm_codes:
        return {}
    getter = http_get or _default_http_get_text
    url = TENCENT_QUOTE_URL + ",".join(hub_codes.to_tencent(c) for c in norm_codes)
    text = getter(url, timeout=8.0, encoding="gbk")
    return parse_tencent_etf_iopv_quotes(text)


# ---------------------------------------------------------------------------
# 2. Split- & Dividend-Safe Causal NAV Premium Engine
# ---------------------------------------------------------------------------
def _snap_split_ratio(raw_ratio: np.ndarray, *, has_ret_pct: np.ndarray) -> np.ndarray:
    """Snap genuine share-split steps (e.g. 1:2, 1:3, 1:4, 1:5, 2:1) while ignoring daily market moves."""
    out = np.ones_like(raw_ratio, dtype=np.float64)
    # When equityReturn is present, theo_unav / unit_nav has zero market-return drift (>=0.25 catches all splits)
    m_with_ret = has_ret_pct & (np.abs(raw_ratio - 1.0) >= 0.25) & np.isfinite(raw_ratio) & (raw_ratio > 0.0)
    if np.any(m_with_ret):
        out[m_with_ret] = np.round(raw_ratio[m_with_ret] * 100.0) / 100.0
    # When equityReturn is absent (e.g. Sina fallback), ETF 1d NAV moves are <15% while splits are >=0.40 (2:1 or 1:2+)
    m_no_ret = (~has_ret_pct) & (np.abs(raw_ratio - 1.0) >= 0.40) & np.isfinite(raw_ratio) & (raw_ratio > 0.0)
    if np.any(m_no_ret):
        out[m_no_ret] = np.round(raw_ratio[m_no_ret] * 20.0) / 20.0
    return out


def compute_causal_etf_nav_series(
    sub_bars: pd.DataFrame,
    nav_df: pd.DataFrame,
    code: str,
    *,
    iopv_close_by_date: Mapping[pd.Timestamp, float] | None = None,
) -> pd.DataFrame:
    """Compute strictly causal, split- & dividend-aligned ``causal_unit_nav`` and ``causal_nav_prem_pct``.

    ``causal_nav_prem_pct`` is in **percentage points** (e.g. ``+20.33`` = ``+20.33%``, ``-0.27`` = ``-0.27%``).
    """
    norm_code = hub_codes.normalize_code(code)
    bars = sub_bars.sort_values("date", kind="mergesort").copy().reset_index(drop=True)
    bars["date"] = pd.to_datetime(bars["date"]).dt.tz_localize(None)
    n_bars = len(bars)

    iopv_arr = np.full(n_bars, np.nan, dtype=np.float64)
    if iopv_close_by_date:
        for i, dt_v in enumerate(bars["date"]):
            iv = iopv_close_by_date.get(pd.Timestamp(dt_v))
            if iv is not None and math.isfinite(float(iv)) and float(iv) > 0.0:
                iopv_arr[i] = float(iv)

    if n_bars == 0:
        return pd.DataFrame(
            columns=[
                "date",
                "code",
                "official_unit_nav",
                "causal_ref_nav_date",
                "causal_unit_nav",
                "iopv_close",
                "causal_nav_prem_pct",
            ]
        )

    if nav_df is None or nav_df.empty:
        causal_nav = np.where(np.isfinite(iopv_arr) & (iopv_arr > 0.0), iopv_arr, np.nan)
        rc = pd.to_numeric(bars["raw_close"], errors="coerce").to_numpy(dtype=np.float64)
        prem = np.where((rc > 0.0) & (causal_nav > 0.0), (rc / causal_nav - 1.0) * 100.0, np.nan)
        ref_dts = pd.Series(pd.NaT, index=bars.index, dtype="datetime64[ns]")
        has_iopv = np.isfinite(iopv_arr) & (iopv_arr > 0.0)
        if np.any(has_iopv):
            ref_dts.loc[has_iopv] = bars.loc[has_iopv, "date"]
        return pd.DataFrame(
            {
                "date": bars["date"],
                "code": norm_code,
                "official_unit_nav": np.full(n_bars, np.nan, dtype=np.float32),
                "causal_ref_nav_date": ref_dts,
                "causal_unit_nav": causal_nav.astype(np.float32),
                "iopv_close": iopv_arr.astype(np.float32),
                "causal_nav_prem_pct": prem.astype(np.float32),
            }
        )

    nav = nav_df.copy()
    nav["nav_date"] = pd.to_datetime(nav["nav_date"]).dt.tz_localize(None)
    nav["unit_nav"] = pd.to_numeric(nav["unit_nav"], errors="coerce")
    nav = nav.dropna(subset=["nav_date", "unit_nav"])
    nav = nav[nav["unit_nav"] > 0.0].sort_values("nav_date", kind="mergesort").drop_duplicates("nav_date", keep="last").reset_index(drop=True)

    prev_unav = nav["unit_nav"].shift(1).to_numpy(dtype=np.float64)
    unav_np = nav["unit_nav"].to_numpy(dtype=np.float64)
    ret_pct_raw = (
        pd.to_numeric(nav["nav_ret_pct"], errors="coerce").to_numpy(dtype=np.float64)
        if "nav_ret_pct" in nav.columns
        else np.full(len(nav), np.nan, dtype=np.float64)
    )
    has_ret = np.isfinite(ret_pct_raw)
    theo_unav = prev_unav * (1.0 + np.where(has_ret, ret_pct_raw, 0.0) / 100.0)
    raw_nav_ratio = np.where((prev_unav > 0.0) & (unav_np > 0.0), theo_unav / unav_np, 1.0)
    nav_split_step = _snap_split_ratio(raw_nav_ratio, has_ret_pct=has_ret)
    nav["nav_cum_split"] = np.cumprod(nav_split_step)

    first_bar_dt = bars["date"].iloc[0]
    nav_at_start = nav[nav["nav_date"] <= first_bar_dt]
    base_split = float(nav_at_start["nav_cum_split"].iloc[-1]) if not nav_at_start.empty else 1.0
    if base_split > 0.0 and math.isfinite(base_split):
        nav["nav_cum_split"] = nav["nav_cum_split"] / base_split

    rc_np = pd.to_numeric(bars["raw_close"], errors="coerce").to_numpy(dtype=np.float64)
    rpre_np = (
        pd.to_numeric(bars["raw_preclose"], errors="coerce").to_numpy(dtype=np.float64)
        if "raw_preclose" in bars.columns
        else np.full(n_bars, np.nan, dtype=np.float64)
    )
    prev_rc = np.empty(n_bars, dtype=np.float64)
    prev_rc[0] = np.nan
    prev_rc[1:] = rc_np[:-1]
    raw_mkt_ratio = np.where((prev_rc > 0.0) & (rpre_np > 0.0), prev_rc / rpre_np, 1.0)
    is_mkt_split = np.isfinite(raw_mkt_ratio) & (np.abs(raw_mkt_ratio - 1.0) >= 0.25)

    nav_idx = nav.set_index("nav_date")
    nav_split_at_bar = nav_idx["nav_cum_split"].reindex(bars["date"], method="ffill").to_numpy(dtype=np.float64)

    mkt_cum = np.ones(n_bars, dtype=np.float64)
    cur_m = 1.0
    for i in range(n_bars):
        if is_mkt_split[i]:
            if np.isfinite(nav_split_at_bar[i]) and nav_split_at_bar[i] > 0.0 and abs(nav_split_at_bar[i] / cur_m - 1.0) >= 0.20:
                cur_m = float(nav_split_at_bar[i])
            else:
                cur_m = cur_m * float(np.round(raw_mkt_ratio[i] * 100.0) / 100.0)
        mkt_cum[i] = cur_m

    # Exact same-day official_unit_nav (NaN if nav_date != T)
    official_same_day = nav_idx["unit_nav"].reindex(bars["date"]).to_numpy(dtype=np.float64)

    # Causal cutoff at day T post-close (before T+1 09:30 open):
    # - US QDII: max(nav_date <= T - 1 calendar day)
    # - Domestic & HK QDII: max(nav_date <= T)
    is_us_qdii = norm_code in US_QDII_ETFS
    cutoff_dates = (bars["date"] - pd.Timedelta(days=1)) if is_us_qdii else bars["date"]

    ref_unav = nav_idx["unit_nav"].reindex(cutoff_dates, method="ffill").to_numpy(dtype=np.float64)
    ref_nsplit = nav_idx["nav_cum_split"].reindex(cutoff_dates, method="ffill").to_numpy(dtype=np.float64)
    nav_dts_ser = pd.Series(nav["nav_date"].to_numpy(), index=nav["nav_date"])
    ref_nav_dt = pd.to_datetime(nav_dts_ser.reindex(cutoff_dates, method="ffill").to_numpy()).tz_localize(None)

    eff_nav = ref_unav * (ref_nsplit / mkt_cum)

    # Cash ex-dividend adjustment when ref_nav_dt < T and T is a cash ex-dividend day (non-split)
    ex_div_cash = np.where(
        (~is_mkt_split)
        & np.isfinite(prev_rc)
        & (prev_rc > 0.0)
        & np.isfinite(rpre_np)
        & (rpre_np > 0.0)
        & ((prev_rc - rpre_np) > 1e-3),
        prev_rc - rpre_np,
        0.0,
    )
    ref_dt_vals = ref_nav_dt.to_numpy(dtype="datetime64[ns]")
    bar_dt_vals = bars["date"].to_numpy(dtype="datetime64[ns]")
    need_div_adj = (~np.isnat(ref_dt_vals)) & (ref_dt_vals < bar_dt_vals) & (ex_div_cash > 0.0)
    eff_nav = np.where(need_div_adj, eff_nav - ex_div_cash, eff_nav)

    # If sync-daily runs intraday/early post-close (15:05-18:30 CST) BEFORE target cutoff NAV is published,
    # prefer exchange post-close IOPV snapshot `iopv_close[T]` when available!
    # For US QDII: Monday expects Friday (T - 3 calendar days); Tue..Fri expects yesterday (T - 1 calendar day).
    dow_vals = bars["date"].dt.dayofweek.to_numpy(dtype=np.int64)
    us_expected_lag_days = np.where(dow_vals == 0, 3, 1)
    expected_us_ref = (bars["date"] - pd.to_timedelta(us_expected_lag_days, unit="D")).to_numpy(dtype="datetime64[ns]")
    nav_lagging_today = np.isnat(ref_dt_vals) | (
        (not is_us_qdii) & (ref_dt_vals < bar_dt_vals)
    ) | (
        is_us_qdii & (ref_dt_vals < expected_us_ref)
    )
    use_iopv = nav_lagging_today & np.isfinite(iopv_arr) & (iopv_arr > 0.0)
    causal_nav = np.where(use_iopv, iopv_arr, eff_nav)
    out_ref_dt = pd.Series(ref_nav_dt, index=bars.index, dtype="datetime64[ns]")
    if np.any(use_iopv):
        out_ref_dt.loc[use_iopv] = bars.loc[use_iopv, "date"]

    valid_prem = np.isfinite(rc_np) & (rc_np > 0.0) & np.isfinite(causal_nav) & (causal_nav > 0.0)
    prem_pct = np.where(valid_prem, (rc_np / np.where(valid_prem, causal_nav, 1.0) - 1.0) * 100.0, np.nan)

    return pd.DataFrame(
        {
            "date": bars["date"],
            "code": norm_code,
            "official_unit_nav": official_same_day.astype(np.float32),
            "causal_ref_nav_date": out_ref_dt,
            "causal_unit_nav": causal_nav.astype(np.float32),
            "iopv_close": iopv_arr.astype(np.float32),
            "causal_nav_prem_pct": prem_pct.astype(np.float32),
        }
    )


# ---------------------------------------------------------------------------
# 3. Statutory Morning-Halt Announcement Parser (2019..2026)
# ---------------------------------------------------------------------------
def is_statutory_etf_morning_halt_title(title: str) -> bool:
    """Return True strictly for ETF secondary-market temporary/intraday halt statutory notices."""
    t = str(title or "").strip()
    if not t:
        return False
    return (
        ("临时停牌" in t or "停复牌" in t or ("溢价" in t and "停牌" in t))
        and "停牌股票" not in t
        and "估值" not in t
    )


def fetch_etf_morning_halt_dates(
    code: str,
    trading_cal: pd.DatetimeIndex,
    *,
    start_date: str = "2019-01-01",
    max_pages: int = 50,
    page_size: int = 100,
    http_get: Callable[..., str] | None = None,
) -> set[str]:
    """Fetch 2019..present statutory ETF morning-halt dates from Eastmoney notices mapped to ``trading_cal``."""
    norm = hub_codes.normalize_code(code)
    code6 = norm[2:]
    cal_strs = pd.DatetimeIndex(trading_cal).tz_localize(None).strftime("%Y-%m-%d").tolist()
    if not cal_strs:
        return set()
    getter = http_get or _default_http_get_text
    halt_days: set[str] = set()

    for page in range(1, max(1, int(max_pages)) + 1):
        text = getter(
            EASTMONEY_FUND_ANN_URL,
            params={
                "sr": "-1",
                "page_size": str(int(page_size)),
                "page_index": str(page),
                "ann_type": "FUND",
                "client_source": "web",
                "stock_list": code6,
            },
            timeout=10.0,
        )
        js = json.loads(text)
        lst = ((js.get("data") or {}).get("list")) or []
        if not lst:
            break
        min_dt = "9999-99-99"
        for it in lst:
            if not isinstance(it, Mapping):
                continue
            ndt = str(it.get("notice_date") or "")[:10]
            title = str(it.get("title") or "")
            if ndt and ndt < min_dt:
                min_dt = ndt
            if not ndt or ndt < start_date:
                continue
            if is_statutory_etf_morning_halt_title(title):
                pos = int(np.searchsorted(cal_strs, ndt, side="left"))
                if pos < len(cal_strs):
                    halt_days.add(cal_strs[pos])
        if min_dt < start_date or len(lst) < int(page_size):
            break
    return halt_days


# ---------------------------------------------------------------------------
# 4. ETF 5m Bronze Archive & Causal Checkpoint Aggregator
# ---------------------------------------------------------------------------
def _canonicalize_etf_bronze_bars_df(
    bars_df: pd.DataFrame,
    *,
    shift_plus_5min: bool | None = None,
) -> pd.DataFrame:
    if bars_df is None or bars_df.empty:
        return pd.DataFrame(columns=["ts", "symbol", "open", "high", "low", "close", "volume", "amount"])
    df = bars_df.copy()
    sym_col = "symbol" if "symbol" in df.columns else "code"
    mapped = df[sym_col].astype(str).map(map_symbol_to_hub_code)
    mask_e = mapped.map(is_etf_hub_code)
    df = df[mask_e].copy()
    if df.empty:
        return pd.DataFrame(columns=["ts", "symbol", "open", "high", "low", "close", "volume", "amount"])
    mapped = mapped[mask_e]

    ts_col = "ts" if "ts" in df.columns else "time"
    ts_raw = df[ts_col].to_numpy(dtype=np.int64, copy=False)
    mod0 = (((ts_raw + UTC8_MS) % DAY_MS) // 60_000).astype(np.int16)
    shift_ms = _detect_left_closed_shift_ms(mod0, shift_plus_5min)
    ts_norm = ts_raw + shift_ms

    return pd.DataFrame(
        {
            "ts": ts_norm.astype(np.int64),
            "symbol": mapped.map(hub_code_to_bronze_symbol).to_numpy(dtype=object),
            "open": pd.to_numeric(df["open"], errors="coerce").to_numpy(dtype=np.float64),
            "high": pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=np.float64),
            "low": pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=np.float64),
            "close": pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=np.float64),
            "volume": (
                pd.to_numeric(df["volume"], errors="coerce").to_numpy(dtype=np.float64)
                if "volume" in df.columns
                else pd.to_numeric(df["amount"], errors="coerce").to_numpy(dtype=np.float64)
            ),
            "amount": pd.to_numeric(df["amount"], errors="coerce").to_numpy(dtype=np.float64),
        }
    )


def append_bronze_etf_5m_month(
    bronze_etf_dir: Path | str,
    bars_5m_df: pd.DataFrame,
    *,
    shift_plus_5min: bool | None = False,
) -> list[str]:
    """Idempotently persist raw ETF 5m bars into ``~/.qlib/bronze/etf_5m/YYYY-MM.parquet``."""
    b_dir = Path(bronze_etf_dir).expanduser()
    b_dir.mkdir(parents=True, exist_ok=True)
    canon = _canonicalize_etf_bronze_bars_df(bars_5m_df, shift_plus_5min=shift_plus_5min)
    if canon.empty:
        return []
    bj_dt = pd.to_datetime(canon["ts"] + UTC8_MS, unit="ms")
    canon["_ym"] = bj_dt.dt.strftime("%Y-%m")
    written: list[str] = []

    with hub_io.StoreLock(b_dir, name=".bronze_etf_5m.lock"):
        for ym, grp in canon.groupby("_ym", sort=True):
            target = b_dir / f"{ym}.parquet"
            new_part = grp.drop(columns=["_ym"])
            if target.is_file():
                old_df = pq.read_table(target).to_pandas()
                old_canon = _canonicalize_etf_bronze_bars_df(old_df, shift_plus_5min=False)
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


def prune_bronze_etf_head_truncated_days(bronze_etf_dir: Path | str) -> dict[str, Any]:
    """Remove fixed-window ring-buffer earliest-day head-truncated fragments from ``bronze_etf_dir``.

    Across all archived monthly shards, if a symbol's earliest date (or any ``<48``-bar fragment lacking ``09:35``)
    is NOT a complete 36-bar ``10:35..15:00`` statutory morning-halt day, removes that truncated symbol-day.
    """
    b_dir = Path(bronze_etf_dir).expanduser()
    if not b_dir.is_dir():
        return {"ok": True, "removed_symbol_days": [], "removed_rows": 0}
    files = sorted(fp for fp in b_dir.glob("*.parquet") if _YEARLY_OR_MONTHLY_PQ_RE.match(fp.name))
    if not files:
        return {"ok": True, "removed_symbol_days": [], "removed_rows": 0}

    removed_pairs: list[tuple[str, str, int]] = []
    removed_rows = 0
    with hub_io.StoreLock(b_dir, name=".bronze_etf_5m.lock"):
        dfs_by_fp: list[tuple[Path, pd.DataFrame]] = [(fp, pq.read_table(fp).to_pandas()) for fp in files]
        non_empty = [df for _, df in dfs_by_fp if not df.empty]
        if not non_empty:
            return {"ok": True, "removed_symbol_days": [], "removed_rows": 0}
        all_df = pd.concat(non_empty, ignore_index=True)
        ts_bj_all = all_df["ts"].to_numpy(dtype=np.int64) + UTC8_MS
        all_df["_d"] = pd.to_datetime(ts_bj_all, unit="ms").strftime("%Y-%m-%d")
        min_d_by_sym = all_df.groupby("symbol", sort=False)["_d"].min().to_dict()

        for fp, df in dfs_by_fp:
            if df.empty:
                continue
            ts_bj = df["ts"].to_numpy(dtype=np.int64) + UTC8_MS
            d_col = pd.to_datetime(ts_bj, unit="ms").strftime("%Y-%m-%d")
            m_col = ((ts_bj % DAY_MS) // 60_000).astype(np.int16)
            work = pd.DataFrame({"symbol": df["symbol"].to_numpy(), "_d": d_col, "_m": m_col})
            bad_pairs: set[tuple[str, str]] = set()
            for (sym_v, d_v), g in work.groupby(["symbol", "_d"], sort=False):
                cnt = len(g)
                if cnt < 48 and str(d_v) == str(min_d_by_sym.get(sym_v, d_v)):
                    is_1030_halt = cnt == 36 and int(g["_m"].min()) == 635 and int(g["_m"].max()) == 900
                    if not is_1030_halt:
                        bad_pairs.add((str(sym_v), str(d_v)))
                        removed_pairs.append((str(sym_v), str(d_v), int(cnt)))
            if bad_pairs:
                keep_mask = [
                    (str(s_v), str(d_v)) not in bad_pairs
                    for s_v, d_v in zip(df["symbol"].tolist(), d_col.tolist())
                ]
                cleaned = df.loc[keep_mask].reset_index(drop=True)
                removed_rows += int(len(df) - len(cleaned))
                write_parquet_zstd_atomic(cleaned, fp, schema=BRONZE_5M_SCHEMA)
    return {
        "ok": True,
        "removed_symbol_days": removed_pairs,
        "removed_rows": removed_rows,
    }


def load_bronze_etf_5m_bars(
    bronze_etf_dir: Path | str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Load archived raw ETF 5m bars from ``bronze_etf_dir`` intersecting ``[start_date, end_date]``."""
    b_dir = Path(bronze_etf_dir).expanduser()
    if not b_dir.is_dir():
        return pd.DataFrame(columns=["ts", "symbol", "open", "high", "low", "close", "volume", "amount"])
    s_ym = start_date[:7] if start_date else None
    e_ym = end_date[:7] if end_date else None
    parts: list[pd.DataFrame] = []
    for fp in sorted(b_dir.glob("*.parquet")):
        m = _YEARLY_OR_MONTHLY_PQ_RE.match(fp.name)
        if not m:
            continue
        yr, mo = m.group(1), m.group(2)
        if mo is not None:
            ym = f"{yr}-{mo}"
            if s_ym is not None and ym < s_ym:
                continue
            if e_ym is not None and ym > e_ym:
                continue
        else:
            if start_date and yr < start_date[:4]:
                continue
            if end_date and yr > end_date[:4]:
                continue
        df = pq.read_table(fp).to_pandas()
        if not df.empty:
            parts.append(df)
    if not parts:
        return pd.DataFrame(columns=["ts", "symbol", "open", "high", "low", "close", "volume", "amount"])
    merged = pd.concat(parts, ignore_index=True)
    bj_d = pd.to_datetime(merged["ts"].to_numpy(dtype=np.int64) + UTC8_MS, unit="ms").strftime("%Y-%m-%d")
    keep = np.ones(len(merged), dtype=bool)
    if start_date:
        keep &= bj_d >= start_date[:10]
    if end_date:
        keep &= bj_d <= end_date[:10]
    return merged.loc[keep].reset_index(drop=True)


def aggregate_etf_5m_checkpoints(
    bars_5m_df: pd.DataFrame,
    *,
    shift_plus_5min: bool | None = False,
) -> pd.DataFrame:
    """Aggregate raw ETF 5m bars into strictly causal 22-checkpoint ``(date, code, m5_*)`` rows.

    Enforces:
      - Halted morning slots ``slot < first_traded_slot`` keep ``price = NaN`` and ``amount = 0.0``
        (NEVER backfilling ``10:30`` resumption prices into ``09:35..10:30``!).
      - Post-resumption quiet slots ``slot > first_traded_slot`` causally forward-fill prior close
        with ``amount = 0.0``.
    """
    out_cols = ["date", "code", *ALL_ETF_M5_COLS, "_bar_morning_halted", "_first_traded_slot"]
    canon = _canonicalize_etf_bronze_bars_df(bars_5m_df, shift_plus_5min=shift_plus_5min)
    if canon.empty:
        return pd.DataFrame(columns=out_cols)

    canon["code"] = canon["symbol"].astype(str).map(map_symbol_to_hub_code)
    ts_bj = canon["ts"].to_numpy(dtype=np.int64) + UTC8_MS
    canon["day_epoch"] = (ts_bj // DAY_MS).astype(np.int32)
    canon["min_of_day"] = ((ts_bj % DAY_MS) // 60_000).astype(np.int16)
    canon = canon[canon["min_of_day"].isin(CANON_5M_MINS)].copy()
    if canon.empty:
        return pd.DataFrame(columns=out_cols)

    canon = (
        canon.sort_values(["code", "day_epoch", "min_of_day"], kind="mergesort")
        .drop_duplicates(["code", "day_epoch", "min_of_day"], keep="last")
        .reset_index(drop=True)
    )

    min_to_slot = {int(m): idx for idx, m in enumerate(CANON_5M_MINS)}
    rows_out: list[dict[str, Any]] = []

    for (code_val, day_ep), grp in canon.groupby(["code", "day_epoch"], sort=False):
        o_arr = np.full(48, np.nan, dtype=np.float64)
        c_arr = np.full(48, np.nan, dtype=np.float64)
        v_arr = np.zeros(48, dtype=np.float64)
        a_arr = np.zeros(48, dtype=np.float64)

        for r in grp.itertuples(index=False):
            slot = min_to_slot.get(int(r.min_of_day))
            if slot is None:
                continue
            ov = float(r.open) if math.isfinite(float(r.open)) and float(r.open) > 0.0 else float("nan")
            cv = float(r.close) if math.isfinite(float(r.close)) and float(r.close) > 0.0 else float("nan")
            vv = float(r.volume) if math.isfinite(float(r.volume)) and float(r.volume) > 0.0 else 0.0
            av = float(r.amount) if math.isfinite(float(r.amount)) and float(r.amount) > 0.0 else 0.0
            if (vv > 0.0 or av > 0.0) and (math.isfinite(cv) or math.isfinite(ov)):
                o_arr[slot] = ov if math.isfinite(ov) else cv
                c_arr[slot] = cv if math.isfinite(cv) else ov
                v_arr[slot] = vv
                a_arr[slot] = av

        tot_amt = float(np.sum(a_arr))
        tot_vol = float(np.sum(v_arr))
        traded_slots = np.flatnonzero(((a_arr > 0.0) | (v_arr > 0.0)) & np.isfinite(c_arr))
        if len(traded_slots) == 0 or (tot_amt <= 0.0 and tot_vol <= 0.0):
            continue

        first_slot = int(traded_slots[0])
        # Causal forward-fill ONLY for slots >= first_slot; slots < first_slot remain strictly NaN & 0.0!
        last_px = float(c_arr[first_slot])
        for s in range(first_slot, 48):
            if math.isfinite(c_arr[s]) and c_arr[s] > 0.0:
                last_px = float(c_arr[s])
            else:
                o_arr[s] = last_px
                c_arr[s] = last_px

        if not (math.isfinite(c_arr[47]) and c_arr[47] > 0.0 and tot_amt > 0.0):
            continue

        c_safe = np.where(np.isfinite(c_arr), c_arr, 0.0)
        vwap_day = float(np.sum(c_safe * a_arr) / tot_amt)

        def _win_vwap(
            lo_s: int,
            hi_s: int,
            fb_s: int,
            a_v: np.ndarray = a_arr,
            cs_v: np.ndarray = c_safe,
            c_v: np.ndarray = c_arr,
        ) -> float:
            sa = float(np.sum(a_v[lo_s:hi_s]))
            if sa > 0.0:
                return float(np.sum(cs_v[lo_s:hi_s] * a_v[lo_s:hi_s]) / sa)
            return float(c_v[fb_s])

        amt_0935 = float(a_arr[0])
        amt_0935_0945 = float(np.sum(a_arr[0:3]))
        amt_0935_1000 = float(np.sum(a_arr[0:6]))
        amt_up_to_1030 = float(np.sum(a_arr[0:12]))
        amt_1035 = float(a_arr[12])
        amt_1430_1455 = float(np.sum(a_arr[41:47]))
        amt_up_to_1430 = float(np.sum(a_arr[0:42]))

        # Statutory ETF morning halts resume at 10:30 -> first 5m bar is 10:35 (slot 12) or later
        bar_morning_halted = bool(first_slot >= 12)

        rows_out.append(
            {
                "date": pd.to_datetime(int(day_ep), unit="D"),
                "code": str(code_val),
                "m5_open": np.float32(o_arr[0]),
                "m5_close": np.float32(c_arr[47]),
                "m5_vwap": np.float32(vwap_day),
                "m5_tot_amt": np.float32(tot_amt),
                "m5_c_0935": np.float32(c_arr[0]),
                "m5_c_0945": np.float32(c_arr[2]),
                "m5_c_1000": np.float32(c_arr[5]),
                "m5_c_1030": np.float32(c_arr[11]),
                "m5_c_1130": np.float32(c_arr[23]),
                "m5_c_1430": np.float32(c_arr[41]),
                "m5_c_1455": np.float32(c_arr[46]),
                "m5_vwap_0935_0945": np.float32(_win_vwap(0, 3, 0)),
                "m5_vwap_0935_1000": np.float32(_win_vwap(0, 6, 0)),
                "m5_vwap_1430_1455": np.float32(_win_vwap(41, 47, 41)),
                "m5_amt_0935": np.float32(amt_0935),
                "m5_amt_0935_0945": np.float32(amt_0935_0945),
                "m5_amt_0935_1000": np.float32(amt_0935_1000),
                "m5_amt_1430_1455": np.float32(amt_1430_1455),
                "m5_amt_up_to_1430": np.float32(amt_up_to_1430),
                "m5_amt_up_to_1030": np.float32(amt_up_to_1030),
                "m5_c_1035": np.float32(c_arr[12]),
                "m5_amt_1035": np.float32(amt_1035),
                "_bar_morning_halted": bar_morning_halted,
                "_first_traded_slot": int(first_slot),
            }
        )

    if not rows_out:
        return pd.DataFrame(columns=out_cols)
    return pd.DataFrame(rows_out).sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)


def assemble_etf_5m_daily_frame(
    etf_bars_df: pd.DataFrame,
    *,
    nav_by_code: Mapping[str, pd.DataFrame],
    halt_days_by_code: Mapping[str, set[str]],
    m5_checkpoints_df: pd.DataFrame | None = None,
    iopv_by_code_date: Mapping[tuple[str, pd.Timestamp], float] | None = None,
) -> pd.DataFrame:
    """Combine daily ETF bars, causal NAV premiums, statutory morning halts, and 5m checkpoints into ``SILVER_ETF_5M_DAILY_COLS``."""
    if etf_bars_df.empty:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in SILVER_ETF_5M_DAILY_COLS})

    work_bars = etf_bars_df.copy()
    work_bars["date"] = pd.to_datetime(work_bars["date"]).dt.tz_localize(None)
    work_bars["code"] = work_bars["code"].astype(str).map(hub_codes.normalize_code)
    work_bars = work_bars.sort_values(["code", "date"], kind="mergesort").drop_duplicates(["code", "date"], keep="last")

    nav_parts: list[pd.DataFrame] = []
    for code, grp in work_bars.groupby("code", sort=True):
        c_str = str(code)
        c_iopv: dict[pd.Timestamp, float] = {}
        if iopv_by_code_date:
            for (ic, idt), iv in iopv_by_code_date.items():
                if ic == c_str:
                    c_iopv[pd.Timestamp(idt)] = float(iv)
        nav_res = compute_causal_etf_nav_series(
            grp[["date", "raw_close", "raw_preclose"]],
            nav_by_code.get(c_str, pd.DataFrame()),
            c_str,
            iopv_close_by_date=c_iopv,
        )
        h_set = halt_days_by_code.get(c_str, set())
        d_strs = nav_res["date"].dt.strftime("%Y-%m-%d")
        nav_res["_ann_halted"] = d_strs.isin(h_set).to_numpy(dtype=bool)
        nav_parts.append(nav_res)

    base_df = pd.concat(nav_parts, ignore_index=True)

    if m5_checkpoints_df is not None and not m5_checkpoints_df.empty:
        m5 = m5_checkpoints_df.copy()
        m5["date"] = pd.to_datetime(m5["date"]).dt.tz_localize(None)
        m5["code"] = m5["code"].astype(str).map(hub_codes.normalize_code)
        m5 = m5.drop_duplicates(["date", "code"], keep="last")
        merged = base_df.merge(m5, on=["date", "code"], how="left")
    else:
        merged = base_df.copy()
        for col in ALL_ETF_M5_COLS:
            merged[col] = np.float32(np.nan)
        merged["_bar_morning_halted"] = np.nan
        merged["_first_traded_slot"] = np.nan

    has_5m_row = merged["m5_tot_amt"].notna() & (pd.to_numeric(merged["m5_tot_amt"], errors="coerce") > 0.0)
    has_5m_np = has_5m_row.to_numpy(dtype=bool)
    first_slot_arr = (
        pd.to_numeric(merged.get("_first_traded_slot"), errors="coerce")
        .fillna(-1)
        .to_numpy(dtype=np.int64)
    )
    bar_halt_raw = (
        pd.Series(merged["_bar_morning_halted"], index=merged.index, dtype="boolean")
        .where(has_5m_row, False)
        .fillna(False)
        .to_numpy(dtype=bool)
    )
    ann_halt_bool = pd.Series(merged["_ann_halted"], index=merged.index, dtype="boolean").fillna(False).to_numpy(dtype=bool)

    # Guard against unannounced head-truncated 5m fragments (e.g. first_slot < 12 missing 09:35, or afternoon
    # ring-buffer tail without a statutory halt announcement): a 5m day is ONLY morning-halted when backed by
    # a statutory announcement OR an exact 10:30 resumption (`first_slot == 12`, first bar 10:35)!
    valid_5m_halt = has_5m_np & (
        (ann_halt_bool & ((first_slot_arr > 0) | bar_halt_raw))
        | (first_slot_arr == 12)
        | ((first_slot_arr < 0) & bar_halt_raw)
    )
    morning_halted = np.where(has_5m_np, valid_5m_halt, ann_halt_bool)
    merged["morning_halted"] = morning_halted.astype(bool)

    # For unannounced partial/truncated head-bar days (`has_5m_np & (~morning_halted) & (first_slot_arr > 0)`),
    # set missing pre-`first_slot` amount checkpoints to NaN (NOT 0.0!) so readers naturally fall back to `raw_open`
    # instead of treating a dropped 09:35 bar as a 0-volume morning halt!
    unann_head_gap = has_5m_np & (~merged["morning_halted"].to_numpy(dtype=bool)) & (first_slot_arr > 0)
    if np.any(unann_head_gap):
        for amt_col, slot_req in (
            ("m5_amt_0935", 1),
            ("m5_amt_0935_0945", 3),
            ("m5_amt_0935_1000", 6),
            ("m5_amt_up_to_1030", 12),
            ("m5_amt_1035", 13),
        ):
            m_gap = unann_head_gap & (first_slot_arr >= slot_req)
            if np.any(m_gap):
                arr_g = pd.to_numeric(merged[amt_col], errors="coerce").to_numpy(dtype=np.float32).copy()
                arr_g[m_gap] = np.float32(np.nan)
                merged[amt_col] = arr_g
        for px_col, slot_req in (
            ("m5_open", 1),
            ("m5_c_0935", 1),
            ("m5_c_0945", 3),
            ("m5_vwap_0935_0945", 3),
            ("m5_c_1000", 6),
            ("m5_vwap_0935_1000", 6),
            ("m5_c_1030", 12),
            ("m5_c_1035", 13),
        ):
            m_gap = unann_head_gap & (first_slot_arr >= slot_req)
            if np.any(m_gap):
                parr_g = pd.to_numeric(merged[px_col], errors="coerce").to_numpy(dtype=np.float32).copy()
                parr_g[m_gap] = np.float32(np.nan)
                merged[px_col] = parr_g

    # Enforce hard causal morning-halt invariants across BOTH 5m-backed and notice-backed morning-halt days:
    # 1) Morning halted amounts at 09:35..10:30 MUST be explicitly 0.0 (never NaN -> prevents fallback to daily raw_open!)
    # 2) Morning halted prices at 09:35..10:30 MUST be NaN (never backfilled with 10:30 resumption price!)
    halt_mask = merged["morning_halted"].to_numpy(dtype=bool)
    if np.any(halt_mask):
        for amt_col in ("m5_amt_0935", "m5_amt_0935_0945", "m5_amt_0935_1000", "m5_amt_up_to_1030"):
            arr = pd.to_numeric(merged[amt_col], errors="coerce").to_numpy(dtype=np.float32).copy()
            # On historical notice-backed morning halts (or 09:30-10:30 halts), set missing/halted morning amounts to 0.0
            no_5m_or_zero = halt_mask & ((~has_5m_row.to_numpy(dtype=bool)) | (~np.isfinite(arr)) | (arr <= 0.0))
            arr[no_5m_or_zero] = np.float32(0.0)
            merged[amt_col] = arr
        # Ensure any slot whose cumulative turnover up to that checkpoint is 0.0 has NaN price (zero look-ahead!)
        zero_0935 = halt_mask & (pd.to_numeric(merged["m5_amt_0935"], errors="coerce").fillna(0.0).to_numpy() <= 0.0)
        zero_0945 = halt_mask & (pd.to_numeric(merged["m5_amt_0935_0945"], errors="coerce").fillna(0.0).to_numpy() <= 0.0)
        zero_1000 = halt_mask & (pd.to_numeric(merged["m5_amt_0935_1000"], errors="coerce").fillna(0.0).to_numpy() <= 0.0)
        zero_1030 = halt_mask & (pd.to_numeric(merged["m5_amt_up_to_1030"], errors="coerce").fillna(0.0).to_numpy() <= 0.0)
        for px_col, z_mask in (
            ("m5_open", zero_0935),
            ("m5_c_0935", zero_0935),
            ("m5_c_0945", zero_0945),
            ("m5_vwap_0935_0945", zero_0945),
            ("m5_c_1000", zero_1000),
            ("m5_vwap_0935_1000", zero_1000),
            ("m5_c_1030", zero_1030),
        ):
            parr = pd.to_numeric(merged[px_col], errors="coerce").to_numpy(dtype=np.float32).copy()
            parr[z_mask] = np.float32(np.nan)
            merged[px_col] = parr

    for col in ALL_ETF_M5_COLS:
        merged[col] = pd.to_numeric(merged[col], errors="coerce").astype(np.float32)
    for col in ("official_unit_nav", "causal_unit_nav", "iopv_close", "causal_nav_prem_pct"):
        merged[col] = pd.to_numeric(merged[col], errors="coerce").astype(np.float32)
    merged["causal_ref_nav_date"] = pd.to_datetime(merged["causal_ref_nav_date"]).dt.tz_localize(None)
    merged["morning_halted"] = merged["morning_halted"].fillna(False).astype(bool)

    merged = merged[list(SILVER_ETF_5M_DAILY_COLS)].sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
    return merged


# ---------------------------------------------------------------------------
# 5. Historical Bootstrap (2019..present) & Daily Incremental Sync
# ---------------------------------------------------------------------------
def _load_trading_calendar(hub_root: Path, fallback_dates: pd.Series) -> pd.DatetimeIndex:
    eq_dir = hub_root / "silver" / SILVER_DOMAIN_RELPATHS["equities"]
    shards = list_shards_for_range(eq_dir)
    if shards:
        tbl = read_year_shards_dedup_arrow(shards, columns=["date"])
        dts = pd.to_datetime(tbl.column("date").to_pandas()).dt.tz_localize(None).dropna().unique()
        if len(dts) > 0:
            return pd.DatetimeIndex(np.sort(dts))
    return pd.DatetimeIndex(np.sort(pd.to_datetime(fallback_dates).dt.tz_localize(None).dropna().unique()))


def bootstrap_etf_5m_daily(
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    *,
    bronze_etf_5m_dir: Path | str = DEFAULT_BRONZE_ETF_5M_DIR,
    start_date: str = "2019-01-02",
    end_date: str | None = None,
    etf_codes: Sequence[str] | None = None,
    providers_5m: Sequence[str] | str | None = ("sina", "tencent"),
    hot_year: int | None = None,
    update_manifest: bool = True,
    nav_fetcher: Callable[..., pd.DataFrame] | None = None,
    halt_fetcher: Callable[..., set[str]] | None = None,
    bars_5m_fetcher: Callable[..., tuple[pd.DataFrame, dict[str, Any]]] | None = None,
    iopv_fetcher: Callable[..., dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Bootstrap full ``2019..end_date`` ``silver/etf_5m_daily/year=YYYY[_ytd].parquet`` sidecar shards."""
    t0 = time.perf_counter()
    root = Path(hub_root).expanduser()
    etf_bar_dir = root / "silver" / SILVER_DOMAIN_RELPATHS["etfs"]
    out_dir = root / "silver" / SILVER_ETF_5M_DAILY_RELPATH
    b_dir = Path(bronze_etf_5m_dir).expanduser()

    shards = list_shards_for_range(etf_bar_dir, start=start_date, end=end_date)
    if not shards:
        raise FileNotFoundError(f"No Silver ETF daily bar shards found in {etf_bar_dir}")

    etf_bars = read_year_shards_dedup_arrow(
        shards, columns=["date", "code", "raw_open", "raw_close", "raw_preclose", "amount_yuan"]
    ).to_pandas()
    etf_bars["date"] = pd.to_datetime(etf_bars["date"]).dt.tz_localize(None)
    if start_date:
        etf_bars = etf_bars[etf_bars["date"] >= pd.Timestamp(start_date)]
    if end_date:
        etf_bars = etf_bars[etf_bars["date"] <= pd.Timestamp(end_date)]
    if etf_codes is not None:
        c_set = {hub_codes.normalize_code(c) for c in etf_codes}
        etf_bars = etf_bars[etf_bars["code"].isin(c_set)]
    etf_bars = etf_bars.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
    if etf_bars.empty:
        raise RuntimeError(f"No ETF daily rows found in [{start_date}, {end_date}]")

    codes_sorted = sorted(etf_bars["code"].astype(str).unique().tolist())
    eff_end = pd.Timestamp(etf_bars["date"].max()).strftime("%Y-%m-%d")
    cal = _load_trading_calendar(root, etf_bars["date"])

    nav_fn = nav_fetcher or fetch_etf_nav_with_fallback
    halt_fn = halt_fetcher or fetch_etf_morning_halt_dates

    nav_by_code: dict[str, pd.DataFrame] = {}
    halt_by_code: dict[str, set[str]] = {}
    for c in codes_sorted:
        nav_by_code[c] = nav_fn(c, start_date="2018-12-01", end_date=eff_end)
        halt_by_code[c] = halt_fn(c, cal, start_date="2019-01-01")

    # Fetch trailing 5m bars (~25 trading days on Sina/Tencent) + merge with existing Bronze ETF 5m archive
    m5_pull_start = (pd.Timestamp(eff_end) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    if bars_5m_fetcher is not None:
        pulled_5m, prov_meta = bars_5m_fetcher(codes_sorted, m5_pull_start, eff_end)
    else:
        pulled_5m, prov_meta = fetch_micro_5m_chain(
            codes_sorted,
            m5_pull_start,
            eff_end,
            providers=providers_5m,
            hub_root=root,
        )

    bronze_written: list[str] = []
    if pulled_5m is not None and not pulled_5m.empty:
        bronze_written = append_bronze_etf_5m_month(b_dir, pulled_5m, shift_plus_5min=False)

    all_bronze_5m = load_bronze_etf_5m_bars(b_dir, start_date=start_date, end_date=eff_end)
    if (all_bronze_5m is None or all_bronze_5m.empty) and pulled_5m is not None and not pulled_5m.empty:
        all_bronze_5m = pulled_5m
    m5_chk_df = aggregate_etf_5m_checkpoints(all_bronze_5m, shift_plus_5min=False)

    iopv_by_code_date: dict[tuple[str, pd.Timestamp], float] = {}
    try:
        iopv_fn = iopv_fetcher or fetch_tencent_etf_iopv_snapshots
        snaps = iopv_fn(codes_sorted)
        for c_k, s_info in snaps.items():
            s_dt = str(s_info.get("date") or "")
            iopv_v = float(s_info.get("iopv", float("nan")))
            if s_dt and s_dt <= eff_end and bool(s_info.get("is_post_close")) and math.isfinite(iopv_v) and iopv_v > 0:
                iopv_by_code_date[(c_k, pd.Timestamp(s_dt))] = iopv_v
    except Exception as exc:  # noqa: BLE001
        log.warning("Optional IOPV quote fetch skipped during bootstrap: %s", exc)

    full_df = assemble_etf_5m_daily_frame(
        etf_bars,
        nav_by_code=nav_by_code,
        halt_days_by_code=halt_by_code,
        m5_checkpoints_df=m5_chk_df,
        iopv_by_code_date=iopv_by_code_date,
    )

    eff_hot_year = int(hot_year) if hot_year is not None else default_hot_year(root)
    shards_written: dict[str, int] = {}
    with hub_io.StoreLock(root, name=".hub_v2_etf_5m.lock"):
        out_dir.mkdir(parents=True, exist_ok=True)
        for yr, grp in full_df.groupby(full_df["date"].dt.year, sort=True):
            yr_i = int(yr)
            fn = shard_filename(yr_i, hot_year=eff_hot_year)
            sp = out_dir / fn
            write_parquet_zstd_atomic(grp.reset_index(drop=True), sp, schema=SILVER_ETF_5M_DAILY_SCHEMA)
            if yr_i < eff_hot_year:
                stale_ytd = out_dir / f"year={yr_i}_ytd.parquet"
                if stale_ytd.is_file() and stale_ytd != sp:
                    stale_ytd.unlink()
            shards_written[fn] = int(len(grp))

    manifest_sha: str | None = None
    if update_manifest:
        from .cloud import build_manifest

        m = build_manifest(root, preserve_existing=True, write=True, hot_year=eff_hot_year)
        manifest_sha = m.get("manifest_sha256")

    return {
        "ok": True,
        "mode": "bootstrap_etf_5m_daily",
        "hub_root": str(root),
        "n_etfs": len(codes_sorted),
        "total_rows": int(len(full_df)),
        "min_date": full_df["date"].min().strftime("%Y-%m-%d"),
        "max_date": full_df["date"].max().strftime("%Y-%m-%d"),
        "morning_halted_rows": int(full_df["morning_halted"].sum()),
        "m5_backed_rows": int(full_df["m5_tot_amt"].notna().sum()),
        "shards": shards_written,
        "bronze_written": bronze_written,
        "provider_meta": prov_meta,
        "manifest_sha256": manifest_sha,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def sync_etf_nav_5m(
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    *,
    bronze_etf_5m_dir: Path | str = DEFAULT_BRONZE_ETF_5M_DIR,
    target_date: str | None = None,
    lookback_days: int = 35,
    etf_codes: Sequence[str] | None = None,
    providers_5m: Sequence[str] | str | None = ("sina", "tencent"),
    hot_year: int | None = None,
    update_manifest: bool = False,
    overwrite_hot_m5: bool = False,
    nav_fetcher: Callable[..., pd.DataFrame] | None = None,
    halt_fetcher: Callable[..., set[str]] | None = None,
    bars_5m_fetcher: Callable[..., tuple[pd.DataFrame, dict[str, Any]]] | None = None,
    iopv_fetcher: Callable[..., dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Fast daily incremental sync (`<1.5s` for 13 ETFs) upserting hot shard ``year=YYYY_ytd.parquet``.

    Strictly preserves sealed cold shards ``year < eff_hot_year`` untouched! If ``silver/etf_5m_daily``
    has not been bootstrapped yet, automatically runs ``bootstrap_etf_5m_daily`` first.
    """
    t0 = time.perf_counter()
    root = Path(hub_root).expanduser()
    etf_bar_dir = root / "silver" / SILVER_DOMAIN_RELPATHS["etfs"]
    out_dir = root / "silver" / SILVER_ETF_5M_DAILY_RELPATH
    b_dir = Path(bronze_etf_5m_dir).expanduser()

    if not out_dir.is_dir() or not list_shards_for_range(out_dir):
        return bootstrap_etf_5m_daily(
            root,
            bronze_etf_5m_dir=b_dir,
            end_date=target_date,
            etf_codes=etf_codes,
            providers_5m=providers_5m,
            hot_year=hot_year,
            update_manifest=update_manifest,
            nav_fetcher=nav_fetcher,
            halt_fetcher=halt_fetcher,
            bars_5m_fetcher=bars_5m_fetcher,
            iopv_fetcher=iopv_fetcher,
        )

    eff_hot_year = int(hot_year) if hot_year is not None else default_hot_year(root)
    all_bar_shards = list_shards_for_range(etf_bar_dir, end=target_date)
    if not all_bar_shards:
        return {"ok": False, "status": "no_etf_bar_shards", "upserted_rows": 0}

    # Read full ETF bar history (~23k rows, <5ms!) so cumulative split factors anchor at 2019-01-02 1:1 with bootstrap!
    etf_bars_all = read_year_shards_dedup_arrow(
        all_bar_shards, columns=["date", "code", "raw_open", "raw_close", "raw_preclose", "amount_yuan"]
    ).to_pandas()
    etf_bars_all["date"] = pd.to_datetime(etf_bars_all["date"]).dt.tz_localize(None)
    if target_date:
        etf_bars_all = etf_bars_all[etf_bars_all["date"] <= pd.Timestamp(target_date)]
    if etf_codes is not None:
        c_set = {hub_codes.normalize_code(c) for c in etf_codes}
        etf_bars_all = etf_bars_all[etf_bars_all["code"].isin(c_set)]
    if etf_bars_all.empty:
        return {"ok": False, "status": "empty_etf_bars", "upserted_rows": 0}

    max_bar_ts = pd.Timestamp(etf_bars_all["date"].max())
    eff_end = max_bar_ts.strftime("%Y-%m-%d")
    hot_floor_ts = pd.Timestamp(f"{eff_hot_year}-01-01")
    upd_start_ts = max(hot_floor_ts, max_bar_ts - pd.Timedelta(days=max(7, int(lookback_days))))
    upd_start_str = upd_start_ts.strftime("%Y-%m-%d")

    codes_sorted = sorted(etf_bars_all["code"].astype(str).unique().tolist())
    cal = _load_trading_calendar(root, etf_bars_all["date"])

    nav_fn = nav_fetcher or fetch_etf_nav_with_fallback
    halt_fn = halt_fetcher or fetch_etf_morning_halt_dates

    nav_by_code: dict[str, pd.DataFrame] = {}
    halt_by_code: dict[str, set[str]] = {}
    for c in codes_sorted:
        nav_by_code[c] = nav_fn(c, start_date="2018-12-01", end_date=eff_end)
        # fetch_etf_morning_halt_dates breaks early once notice_date < upd_start_str (1 page on daily 35d sync,
        # up to 50 pages on full-year hot-shard rebuild without truncating older halt notices!)
        if halt_fetcher is not None:
            halt_by_code[c] = halt_fn(c, cal, start_date=upd_start_str)
        else:
            halt_by_code[c] = fetch_etf_morning_halt_dates(
                c, cal, start_date=upd_start_str, max_pages=50, page_size=100
            )

    if bars_5m_fetcher is not None:
        pulled_5m, prov_meta = bars_5m_fetcher(codes_sorted, upd_start_str, eff_end)
    else:
        pulled_5m, prov_meta = fetch_micro_5m_chain(
            codes_sorted,
            upd_start_str,
            eff_end,
            providers=providers_5m,
            hub_root=root,
        )

    bronze_written: list[str] = []
    if pulled_5m is not None and not pulled_5m.empty:
        bronze_written = append_bronze_etf_5m_month(b_dir, pulled_5m, shift_plus_5min=False)

    recent_bronze_5m = load_bronze_etf_5m_bars(b_dir, start_date=upd_start_str, end_date=eff_end)
    if (recent_bronze_5m is None or recent_bronze_5m.empty) and pulled_5m is not None and not pulled_5m.empty:
        recent_bronze_5m = pulled_5m
    m5_chk_df = aggregate_etf_5m_checkpoints(recent_bronze_5m, shift_plus_5min=False)

    # Preserve any previously captured post-close IOPV snapshots in existing hot shards
    iopv_by_code_date: dict[tuple[str, pd.Timestamp], float] = {}
    for hs_p in list_shards_for_range(out_dir, start=upd_start_str, end=eff_end):
        old_iopv_df = pq.read_table(hs_p, columns=["date", "code", "iopv_close"]).to_pandas()
        old_iopv_df = old_iopv_df[old_iopv_df["iopv_close"].notna() & (old_iopv_df["iopv_close"] > 0)]
        for r in old_iopv_df.itertuples(index=False):
            iopv_by_code_date[(str(r.code), pd.Timestamp(r.date).tz_localize(None))] = float(r.iopv_close)

    try:
        iopv_fn = iopv_fetcher or fetch_tencent_etf_iopv_snapshots
        snaps = iopv_fn(codes_sorted)
        for c_k, s_info in snaps.items():
            s_dt = str(s_info.get("date") or "")
            iopv_v = float(s_info.get("iopv", float("nan")))
            if s_dt and s_dt <= eff_end and bool(s_info.get("is_post_close")) and math.isfinite(iopv_v) and iopv_v > 0:
                iopv_by_code_date[(c_k, pd.Timestamp(s_dt))] = iopv_v
    except Exception as exc:  # noqa: BLE001
        log.warning("Optional IOPV quote fetch failed during sync_etf_nav_5m: %s", exc)

    full_calc = assemble_etf_5m_daily_frame(
        etf_bars_all,
        nav_by_code=nav_by_code,
        halt_days_by_code=halt_by_code,
        m5_checkpoints_df=m5_chk_df,
        iopv_by_code_date=iopv_by_code_date,
    )
    delta_df = full_calc[full_calc["date"] >= upd_start_ts].reset_index(drop=True)

    touched_shards: list[str] = []
    with hub_io.StoreLock(root, name=".hub_v2_etf_5m.lock"):
        out_dir.mkdir(parents=True, exist_ok=True)
        for yr, grp in delta_df.groupby(delta_df["date"].dt.year, sort=True):
            yr_i = int(yr)
            if yr_i < eff_hot_year:
                raise RuntimeError(
                    f"Invariant I1 violation blocked on etf_5m_daily: attempted to mutate frozen cold year={yr_i} (< {eff_hot_year})"
                )
            fn = shard_filename(yr_i, hot_year=eff_hot_year)
            sp = out_dir / fn
            if sp.is_file():
                old_df = pq.read_table(sp).to_pandas()
                old_df["date"] = pd.to_datetime(old_df["date"]).dt.tz_localize(None)
                old_df["causal_ref_nav_date"] = pd.to_datetime(old_df["causal_ref_nav_date"]).dt.tz_localize(None)
                new_idx = grp.set_index(["date", "code"])
                if not overwrite_hot_m5:
                    # Preserve existing non-NaN 5m checkpoints & morning_halted flags if online window rolled past an older YTD day
                    old_idx = old_df.set_index(["date", "code"])
                    for m_col in ALL_ETF_M5_COLS:
                        if m_col in old_idx.columns and m_col in new_idx.columns:
                            new_idx[m_col] = new_idx[m_col].combine_first(old_idx[m_col].reindex(new_idx.index))
                    if "morning_halted" in old_idx.columns and "morning_halted" in new_idx.columns:
                        old_h = (
                            pd.Series(old_idx["morning_halted"].reindex(new_idx.index), index=new_idx.index, dtype="boolean")
                            .fillna(False)
                            .to_numpy(dtype=bool)
                        )
                        new_h = (
                            pd.Series(new_idx["morning_halted"], index=new_idx.index, dtype="boolean")
                            .fillna(False)
                            .to_numpy(dtype=bool)
                        )
                        new_idx["morning_halted"] = old_h | new_h
                merged = (
                    pd.concat([old_df, new_idx.reset_index()[list(SILVER_ETF_5M_DAILY_COLS)]], ignore_index=True)
                    .sort_values(["date", "code"], kind="mergesort")
                    .drop_duplicates(["date", "code"], keep="last")
                    .reset_index(drop=True)
                )
            else:
                merged = grp.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
            write_parquet_zstd_atomic(merged, sp, schema=SILVER_ETF_5M_DAILY_SCHEMA)
            touched_shards.append(fn)

    manifest_sha: str | None = None
    if update_manifest:
        from .cloud import build_manifest

        m = build_manifest(root, preserve_existing=True, write=True, hot_year=eff_hot_year)
        manifest_sha = m.get("manifest_sha256")

    return {
        "ok": True,
        "status": "ok",
        "mode": "sync_etf_nav_5m",
        "updated_at_utc": utc_now_iso(),
        "window": [upd_start_str, eff_end],
        "upserted_rows": int(len(delta_df)),
        "touched_shards": touched_shards,
        "bronze_written": bronze_written,
        "provider_meta": prov_meta,
        "manifest_sha256": manifest_sha,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
