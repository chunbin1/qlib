"""Phase 2 ``cn_data_hub`` pipeline for SmallCap V1 & V2 Parquet panels.

Incrementally updates:
  1. ``small_cap_cache/panels/*.parquet`` (20 aligned ``date x code`` panels)
  2. ``small_cap_cache/benchmarks.parquet`` (``SH000300``, ``SH000852``, ``SZ399303``)
  3. ``small_cap_v2_cache/exec_aux_panels/{adj_open,limit_up_open,limit_down_open,exact_pit_fin_risk}.parquet``
     (plus forward-fill alignment of ``industry_map.parquet`` if present)
  4. ``small_cap_cache/yjbb/first_notice_dates.parquet`` (append-only PIT notice-date ledger)

Invariants enforced:
  - **I1 No History Rewrite**: only dates strictly ``> base_date`` are appended (existing rows ``<= base_date``
    are preserved bit-for-bit).
  - **I2 Multiplicative Exchange Adjustment**: uses ``ProviderChain`` exchange-derived ``preclose``
    (Hithink ``adjustment-factors`` / Tencent ``row[6]`` / ``qfq_fallback``) for continuous ``adj_close``.
  - **I3 STAR Unit Guard**: verifies ``0.99*low <= amount/volume <= 1.01*high`` on every new bar.
  - **I6 Anchor Sanity & Atomic Writes**: verifies anchor overlap within ``0.2%`` and writes every file
    under ``StoreLock`` via ``tmp -> flush -> fsync -> os.replace``.
  - **Zero Qlib Library Dependency**: pure Python + NumPy + Pandas + ``cn_data_hub``.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from cn_data_hub import __version__ as HUB_VERSION
from cn_data_hub import codes as hub_codes, io as hub_io
from cn_data_hub.chain import ProviderChain
from cn_data_hub.schema import RAW_BAR_COLUMNS, Snapshot
from cn_data_hub.universe import is_st_name

DEFAULT_CACHE_DIR = Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache").expanduser()
DEFAULT_V2_CACHE_DIR = Path("~/.qlib/small_cap_v2_cache").expanduser()

META_FILENAME = ".micro_updater_meta.json"
NAMES_FILENAME = "cn_stock_names.json"
FIRST_NOTICE_LEDGER_FILENAME = "first_notice_dates.parquet"

BENCHMARKS: tuple[str, ...] = ("SH000300", "SH000852", "SZ399303")
CHINEXT_REFORM_DATE = pd.Timestamp("2020-08-24")

PANEL_DTYPES: dict[str, str] = {
    "raw_open": "float32",
    "raw_close": "float32",
    "raw_high": "float32",
    "raw_low": "float32",
    "adj_close": "float32",
    "vol_shares": "float32",
    "turn_pct": "float32",
    "amount_yuan": "float32",
    "float_shares": "float32",
    "circ_mv": "float32",
    "is_st": "bool",
    "limit_up": "bool",
    "limit_down": "bool",
    "listed_days": "int32",
    "pit_bps": "float32",
    "pit_roe": "float32",
    "pit_ann_rev": "float32",
    "pit_ann_np": "float32",
    "pit_fin_risk": "bool",
    "pit_has_fin": "bool",
}

EXEC_AUX_DTYPES: dict[str, str] = {
    "adj_open": "float32",
    "limit_up_open": "bool",
    "limit_down_open": "bool",
    "exact_pit_fin_risk": "bool",
}

ACTIVE_LOOKBACK_TRADING_DAYS = 120
ST_REFRESH_INTERVAL_DAYS = 7
MAX_FAILURE_ABORT_RATIO = 0.50
MAX_FAILED_CODE_RETRY_DAYS = 15
ANCHOR_TOLERANCE = 0.002  # 0.2% per design I6
CONTINUITY_TOLERANCE = 0.005  # 0.5% for provisional snapshot preclose check
MAX_META_WARNINGS = 50
LATE_NOTICE_WINDOW_DAYS = 60

TX_QUOTE_URL = "https://qt.gtimg.cn/q="
TX_KLINE_URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"

_thread_local = threading.local()


# ---------------------------------------------------------------------------
# Atomic Parquet I/O (tmp -> flush -> fsync -> os.replace -> dir fsync)
# ---------------------------------------------------------------------------
def write_parquet_atomic(
    df: pd.DataFrame,
    path: Path | str,
    *,
    index: bool = True,
    compression: str | None = None,
) -> None:
    """Write ``df`` to Parquet atomically via ``tmp -> fsync -> os.replace``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = hub_io._tmp_path(p)
    kwargs: dict[str, Any] = {"index": index}
    if compression is not None:
        kwargs["compression"] = compression
    try:
        with open(tmp, "wb") as fh:
            df.to_parquet(fh, **kwargs)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise
    hub_io._fsync_dir(p.parent)


# ---------------------------------------------------------------------------
# Volume Unit Guard (I3) & Multiplicative Adj Close (I2)
# ---------------------------------------------------------------------------
def validate_volume_post_condition(df: pd.DataFrame, *, code: str) -> tuple[bool, str]:
    """Verify I3 post-condition: ``low*0.99 <= amount/volume <= high*1.01`` on every stock bar."""
    if df is None or df.empty or hub_codes.is_index(code):
        return True, ""
    for row in df.itertuples(index=False):
        vol = float(row.volume) if pd.notna(row.volume) else 0.0
        amt = float(row.amount) if pd.notna(row.amount) else 0.0
        low = float(row.low) if pd.notna(row.low) else 0.0
        high = float(row.high) if pd.notna(row.high) else 0.0
        if vol <= 0 or amt <= 0 or low <= 0 or high <= 0 or high < low:
            continue
        vwap = amt / vol
        if not (low * 0.99 <= vwap <= high * 1.01):
            return (
                False,
                f"{code}@{row.date} vwap={vwap:.4f} outside [0.99*low={low*0.99:.4f}, 1.01*high={high*1.01:.4f}]",
            )
    return True, ""


def stitch_adj_close_from_raw(
    df_raw: pd.DataFrame,
    *,
    anchor_date: str,
    anchor_raw_close: float,
    anchor_adj_close: float,
) -> dict[str, float]:
    """Compute exact multiplicative ``adj_close`` for bars strictly ``> anchor_date`` (I2).

    Uses ``preclose`` from ``ProviderChain`` whenever it differs from ``prev_raw`` by ``> 1e-4``
    (exchange ex-rights reference price on dividend/split dates), otherwise ``raw_close / prev_raw``.
    """
    if df_raw is None or df_raw.empty:
        return {}
    if not (math.isfinite(anchor_adj_close) and anchor_adj_close > 0):
        return {}

    sub = df_raw[df_raw["date"] > anchor_date].sort_values("date")
    if sub.empty:
        return {}

    cur_adj = float(anchor_adj_close)
    prev_raw = float(anchor_raw_close) if (math.isfinite(anchor_raw_close) and anchor_raw_close > 0) else np.nan
    out: dict[str, float] = {}

    for row in sub.itertuples(index=False):
        d = str(row.date)
        rc = float(row.close)
        if not (math.isfinite(rc) and rc > 0):
            continue
        pre = float(row.preclose) if hasattr(row, "preclose") and pd.notna(row.preclose) else np.nan

        if math.isfinite(pre) and pre > 0:
            if math.isfinite(prev_raw) and prev_raw > 0 and abs(pre - prev_raw) / prev_raw <= 1e-4:
                day_mult = rc / prev_raw
            else:
                day_mult = rc / pre
        elif math.isfinite(prev_raw) and prev_raw > 0:
            day_mult = rc / prev_raw
        else:
            continue

        if not (math.isfinite(day_mult) and day_mult > 0):
            continue
        cur_adj = cur_adj * day_mult
        out[d] = cur_adj
        prev_raw = rc

    return out


# ---------------------------------------------------------------------------
# Tencent Quote / Kline Turnover Supplement (for turn_pct & circ_mv_yi)
# ---------------------------------------------------------------------------
def _get_http_session() -> Any:
    import requests

    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(
            {
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
                "Referer": "https://gu.qq.com/",
            }
        )
        _thread_local.session = sess
    return sess


def _fetch_tencent_quote_chunk(batch: Sequence[str], timeout: float = 15.0) -> dict[str, dict[str, Any]]:
    query = ",".join(hub_codes.to_tencent(c) for c in batch)
    url = f"{TX_QUOTE_URL}{query}"
    sess = _get_http_session()
    raw_text = ""
    for attempt in range(3):
        try:
            r = sess.get(url, timeout=timeout)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}")
            raw_text = r.content.decode("gbk", errors="ignore")
            break
        except Exception:
            if attempt < 2:
                time.sleep(0.3 * (attempt + 1))
            else:
                return {}

    out: dict[str, dict[str, Any]] = {}
    for line in raw_text.strip().splitlines():
        if '="' not in line:
            continue
        prefix, body = line.split('="', 1)
        tx_code = prefix.split("v_")[-1].strip()
        try:
            qcode = hub_codes.normalize_code(tx_code)
        except ValueError:
            continue
        parts = body.rstrip('";').split("~")
        if len(parts) < 38:
            continue
        try:
            name = parts[1].strip()
            ts = parts[30].strip()
            turn_pct = float(parts[38]) if len(parts) > 38 and parts[38] not in ("", None) else np.nan
            circ_mv_yi = float(parts[44]) if len(parts) > 44 and parts[44] not in ("", None) else np.nan
        except (ValueError, IndexError):
            continue
        trade_date = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}" if len(ts) >= 8 and ts[:8].isdigit() else ""
        out[qcode] = {
            "name": name,
            "date": trade_date,
            "timestamp": ts,
            "turn_pct": turn_pct,
            "circ_mv_yi": circ_mv_yi,
        }
    return out


def fetch_tencent_quote_supplement(
    qcodes: Sequence[str],
    *,
    batch_size: int = 60,
    max_workers: int = 8,
    timeout: float = 15.0,
) -> dict[str, dict[str, Any]]:
    """Batch-fetch ``turn_pct``, ``circ_mv_yi``, and live ``name`` from Tencent ``qt.gtimg.cn``."""
    codes = list(dict.fromkeys(qcodes))
    if not codes:
        return {}
    chunks = [codes[i : i + batch_size] for i in range(0, len(codes), batch_size)]
    merged: dict[str, dict[str, Any]] = {}
    workers = max(1, min(max_workers, len(chunks)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_fetch_tencent_quote_chunk, ch, timeout) for ch in chunks]
        for fut in as_completed(futs):
            try:
                merged.update(fut.result())
            except Exception:
                continue
    return merged


def _fetch_one_kline_turnover(qcode: str, start_date: str, end_date: str, timeout: float = 10.0) -> dict[str, float]:
    tx = hub_codes.to_tencent(qcode)
    sess = _get_http_session()
    params = {"_var": "kline_day", "param": f"{tx},day,{start_date},{end_date},320,", "r": "0.5"}
    for attempt in range(2):
        try:
            r = sess.get(TX_KLINE_URL, params=params, timeout=timeout)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}")
            text = r.text
            idx = text.find("={")
            if idx < 0:
                return {}
            payload = json.loads(text[idx + 1 :])
            rows = (payload.get("data", {}).get(tx, {}) or {}).get("day") or []
            out: dict[str, float] = {}
            for row in rows:
                if not isinstance(row, list) or len(row) <= 7:
                    continue
                d = str(row[0]).strip()
                if start_date <= d <= end_date and row[7] not in ("", None):
                    try:
                        tp = float(row[7])
                        if math.isfinite(tp) and tp >= 0:
                            out[d] = tp
                    except (TypeError, ValueError):
                        pass
            return out
        except Exception:
            if attempt == 0:
                time.sleep(0.25)
    return {}


def fetch_tencent_kline_turnover(
    qcodes: Sequence[str],
    start_date: str,
    end_date: str,
    *,
    max_workers: int = 16,
    timeout: float = 10.0,
) -> dict[str, dict[str, float]]:
    """Best-effort concurrent Tencent ``newfqkline`` turnover supplement for multi-day gaps."""
    codes = list(dict.fromkeys(qcodes))
    if not codes:
        return {}
    out: dict[str, dict[str, float]] = {}
    workers = max(1, min(max_workers, len(codes)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_one_kline_turnover, c, start_date, end_date, timeout): c for c in codes}
        for fut in as_completed(futs):
            c = futs[fut]
            try:
                got = fut.result()
                if got:
                    out[c] = got
            except Exception:
                continue
    return out


# ---------------------------------------------------------------------------
# Quarterly PIT yjbb First-Notice-Date Append-Only Ledger
# ---------------------------------------------------------------------------
def is_yjbb_filing_window(date_str: str) -> bool:
    """Return True if ``date_str`` falls inside A-share Q1/Q2/Q3/Q4 filing windows."""
    d = dt.date.fromisoformat(date_str)
    md = (d.month, d.day)
    return (
        ((1, 15) <= md <= (5, 5))
        or ((7, 15) <= md <= (9, 5))
        or ((10, 10) <= md <= (11, 5))
    )


def statutory_pit_date(quarter: str) -> pd.Timestamp:
    """Return statutory A-share disclosure deadline for quarter ``YYYYMMDD``."""
    yr = int(quarter[:4])
    mmdd = quarter[4:]
    if mmdd == "1231":
        return pd.Timestamp(f"{yr + 1}-05-01")
    if mmdd == "0331":
        return pd.Timestamp(f"{yr}-05-01")
    if mmdd == "0630":
        return pd.Timestamp(f"{yr}-09-01")
    if mmdd == "0930":
        return pd.Timestamp(f"{yr}-11-01")
    raise ValueError(f"Unknown quarter code: {quarter!r}")


def _annualize_mult(quarter: str) -> float:
    return {"0331": 4.0, "0630": 2.0, "0930": 4.0 / 3.0, "1231": 1.0}[quarter[4:]]


def active_filing_quarters(asof_date: str) -> list[str]:
    """Return quarter codes actively filing around ``asof_date``."""
    d = dt.date.fromisoformat(asof_date)
    yr = d.year
    md = (d.month, d.day)
    qs: list[str] = []
    if (1, 15) <= md <= (5, 15):
        qs.extend([f"{yr - 1}1231", f"{yr}0331"])
    elif (7, 15) <= md <= (9, 15):
        qs.append(f"{yr}0630")
    elif (10, 10) <= md <= (11, 15):
        qs.append(f"{yr}0930")
    return qs


def _default_yjbb_fetcher(quarter: str) -> pd.DataFrame:
    import akshare as ak

    df = ak.stock_yjbb_em(date=quarter)
    return df if df is not None else pd.DataFrame()


def update_first_notice_ledger(
    yjbb_dir: Path,
    codes: Sequence[str],
    *,
    asof_date: str,
    refresh_quarters: Sequence[str] = (),
    yjbb_fetcher: Callable[[str], pd.DataFrame] | None = None,
    late_window_days: int = LATE_NOTICE_WINDOW_DAYS,
    warnings_out: list[str] | None = None,
) -> pd.DataFrame:
    """Maintain append-only ``first_notice_dates.parquet`` immune to EastMoney +1yr overwrites.

    Once ``(code, quarter)`` is recorded in ``first_notice_dates.parquet``, its ``first_notice_date``
    is NEVER modified even if a subsequent ``stock_yjbb_em`` download overwrites ``最新公告日期``.
    """
    yjbb_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = yjbb_dir / FIRST_NOTICE_LEDGER_FILENAME
    ledger_cols = ["code", "quarter", "first_notice_date", "first_seen_at"]

    if ledger_path.is_file():
        ledger = pd.read_parquet(ledger_path)
        for col in ledger_cols:
            if col not in ledger.columns:
                ledger[col] = pd.NaT if col == "first_notice_date" else ""
        ledger = ledger[ledger_cols].copy()
        ledger["code"] = ledger["code"].astype(str)
        ledger["quarter"] = ledger["quarter"].astype(str)
        ledger["first_notice_date"] = pd.to_datetime(ledger["first_notice_date"], errors="coerce")
        ledger["first_seen_at"] = ledger["first_seen_at"].astype(str)
        ledger = ledger.drop_duplicates(subset=["code", "quarter"], keep="first").reset_index(drop=True)
    else:
        ledger = pd.DataFrame(columns=ledger_cols)
        ledger["first_notice_date"] = pd.to_datetime(ledger["first_notice_date"])

    # Optionally fetch requested quarters from AkShare / custom fetcher
    if refresh_quarters:
        fetch_fn = yjbb_fetcher or _default_yjbb_fetcher
        for q in dict.fromkeys(refresh_quarters):
            try:
                q_df = fetch_fn(q)
                if q_df is not None and not q_df.empty:
                    write_parquet_atomic(q_df, yjbb_dir / f"{q}.parquet", index=False)
            except Exception as exc:
                msg = f"yjbb_fetch_failed:{q}:{type(exc).__name__}: {str(exc)[:120]}"
                if warnings_out is not None:
                    warnings_out.append(msg)
                print(f"[Micro Hub][警告] {msg}", file=sys.stderr, flush=True)

    # Scan all quarter parquet files (excluding the ledger itself)
    code_map = {c[2:]: c for c in codes}
    q_files = sorted(
        p for p in yjbb_dir.glob("*.parquet")
        if p.name != FIRST_NOTICE_LEDGER_FILENAME and len(p.stem) == 8 and p.stem.isdigit()
    )
    if not q_files:
        if not ledger_path.is_file():
            write_parquet_atomic(ledger, ledger_path, index=False)
        return ledger

    existing_keys: set[tuple[str, str]] = set(zip(ledger["code"], ledger["quarter"]))
    upd_by_q: dict[str, pd.Series] = {}
    cleaned_by_q: dict[str, pd.DataFrame] = {}

    for p in q_files:
        q = p.stem
        try:
            df = pd.read_parquet(p)
        except Exception:
            continue
        if df.empty or "股票代码" not in df.columns:
            continue
        df = df.copy()
        df["code"] = df["股票代码"].astype(str).str.zfill(6).map(code_map)
        df = df.dropna(subset=["code"]).drop_duplicates(subset=["code"], keep="last")
        if "最新公告日期" in df.columns:
            df["upd_dt"] = pd.to_datetime(df["最新公告日期"], errors="coerce")
        else:
            df["upd_dt"] = pd.NaT
        cleaned_by_q[q] = df
        upd_by_q[q] = df.set_index("code")["upd_dt"]

    new_records: list[dict[str, Any]] = []
    for q in sorted(cleaned_by_q.keys()):
        df = cleaned_by_q[q]
        if df.empty:
            continue
        rpt_dt = pd.Timestamp(f"{q[:4]}-{q[4:6]}-{q[6:]}")
        stat_dt = statutory_pit_date(q)
        max_dt = stat_dt + pd.Timedelta(days=late_window_days)
        prev_q = f"{int(q[:4]) - 1}{q[4:]}"
        prev_map = upd_by_q.get(prev_q)

        for row in df.itertuples(index=False):
            code = str(row.code)
            if (code, q) in existing_keys:
                continue  # IMMUTABLE: never overwrite first-seen notice date!
            curr_upd = row.upd_dt
            prev_upd = prev_map.get(code, pd.NaT) if prev_map is not None else pd.NaT
            # Strictly causal first_notice_ts_safe: if a filing was delayed past statutory deadline (+ late_window),
            # NEVER back-date it onto statutory_pit_date! Use max(stat_dt, actual notice date) to eliminate lookahead.
            if pd.notna(curr_upd) and rpt_dt < curr_upd <= max_dt:
                nd = pd.Timestamp(curr_upd)
            elif pd.notna(curr_upd) and curr_upd > max_dt:
                nd = pd.Timestamp(curr_upd)
            elif pd.notna(prev_upd) and rpt_dt < prev_upd <= max_dt:
                nd = pd.Timestamp(prev_upd)
            elif pd.notna(prev_upd) and prev_upd > max_dt:
                nd = pd.Timestamp(prev_upd)
            else:
                nd = stat_dt
            new_records.append(
                {
                    "code": code,
                    "quarter": q,
                    "first_notice_date": nd,
                    "first_seen_at": asof_date,
                }
            )
            existing_keys.add((code, q))

    if new_records:
        add_df = pd.DataFrame(new_records, columns=ledger_cols)
        add_df["first_notice_date"] = pd.to_datetime(add_df["first_notice_date"])
        ledger = pd.concat([ledger, add_df], ignore_index=True) if not ledger.empty else add_df
        ledger = ledger.sort_values(["quarter", "code"]).reset_index(drop=True)
        write_parquet_atomic(ledger, ledger_path, index=False)
    elif not ledger_path.is_file():
        write_parquet_atomic(ledger, ledger_path, index=False)

    return ledger


def _apply_pit_ledger_to_dates(
    new_cal: pd.DatetimeIndex,
    codes: list[str],
    yjbb_dir: Path,
    ledger: pd.DataFrame,
    prev_pit_rows: dict[str, pd.Series],
    prev_exact_fin_risk: pd.Series | None = None,
    prev_hist_ts: pd.Timestamp | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Compute strictly causal PIT financial rows + ``exact_pit_fin_risk`` on ``new_cal``.

    Strictly enforces ``first_notice_date < trade_date`` via ``searchsorted(..., side="right")``,
    ``report_date >= active_rd`` monotonicity (so a late Q4 report filed after Q1 never overwrites Q1),
    and causal TTM (``cur + prev_q4 - prev_same_q`` with ``* mult`` fallback) for ``exact_pit_fin_risk``
    matching ``small_cap_v2/build_dataset.py``.
    """
    n_new = len(new_cal)
    pit_float_cols = ("pit_bps", "pit_roe", "pit_ann_rev", "pit_ann_np")
    pit_new: dict[str, pd.DataFrame] = {}
    for pname in pit_float_cols:
        prev_row = prev_pit_rows[pname].reindex(codes)
        pit_new[pname] = pd.DataFrame(
            np.repeat(prev_row.values.astype(np.float32)[None, :], n_new, axis=0),
            index=new_cal,
            columns=codes,
            dtype="float32",
        )
    prev_has = prev_pit_rows["pit_has_fin"].reindex(codes).fillna(False).astype(bool)
    pit_new["pit_has_fin"] = pd.DataFrame(
        np.repeat(prev_has.values[None, :], n_new, axis=0),
        index=new_cal,
        columns=codes,
        dtype=bool,
    )

    if prev_exact_fin_risk is not None:
        base_exact = prev_exact_fin_risk.reindex(codes).fillna(False).astype(bool)
    else:
        base_exact = prev_pit_rows["pit_fin_risk"].reindex(codes).fillna(False).astype(bool)
    exact_risk_new = pd.DataFrame(
        np.repeat(base_exact.values[None, :], n_new, axis=0),
        index=new_cal,
        columns=codes,
        dtype=bool,
    )

    if n_new == 0 or ledger.empty:
        pit_new["pit_fin_risk"] = (
            (pit_new["pit_bps"] <= 0.0)
            | ((pit_new["pit_ann_np"] < 0.0) & (pit_new["pit_ann_rev"] < 3e8))
        ).fillna(False).astype(bool)
        return pit_new, exact_risk_new

    cal_ns = new_cal.values.astype("datetime64[ns]")
    t_first = new_cal[0]
    t_last = new_cal[-1]

    # Gate newly effective events via prev_hist_ts (covers arbitrary gaps > 14d too)
    gate_start = pd.Timestamp(prev_hist_ts) if prev_hist_ts is not None else (t_first - pd.Timedelta(days=14))
    cand = ledger[(ledger["first_notice_date"] >= gate_start) & (ledger["first_notice_date"] < t_last)].copy()
    if cand.empty:
        pit_new["pit_fin_risk"] = (
            (pit_new["pit_bps"] <= 0.0)
            | ((pit_new["pit_ann_np"] < 0.0) & (pit_new["pit_ann_rev"] < 3e8))
        ).fillna(False).astype(bool)
        return pit_new, exact_risk_new

    # Load all causally disclosed prior filings (< t_last) for affected codes so we can
    # enforce report_date >= active_rd monotonicity and exact causal TTM (cur + prev_q4 - prev_same_q).
    code_map = {c[2:]: c for c in codes}
    code_to_j = {c: j for j, c in enumerate(codes)}
    affected_codes = {str(c) for c in cand["code"].unique() if str(c) in code_to_j}
    if not affected_codes:
        pit_new["pit_fin_risk"] = (
            (pit_new["pit_bps"] <= 0.0)
            | ((pit_new["pit_ann_np"] < 0.0) & (pit_new["pit_ann_rev"] < 3e8))
        ).fillna(False).astype(bool)
        return pit_new, exact_risk_new

    hist_events = ledger[
        ledger["code"].astype(str).isin(affected_codes) & (ledger["first_notice_date"] < t_last)
    ].copy()

    q_data_cache: dict[str, pd.DataFrame] = {}
    for q in sorted(hist_events["quarter"].astype(str).unique()):
        qp = yjbb_dir / f"{q}.parquet"
        if not qp.is_file():
            continue
        try:
            ydf = pd.read_parquet(qp)
            if ydf.empty or "股票代码" not in ydf.columns:
                continue
            ydf = ydf.copy()
            ydf["code"] = ydf["股票代码"].astype(str).str.zfill(6).map(code_map)
            ydf = ydf.dropna(subset=["code"]).drop_duplicates(subset=["code"], keep="last").set_index("code")
            q_data_cache[q] = ydf
        except Exception:
            continue

    # Sort chronologically by (first_notice_date, quarter) so newer filings win deterministically
    hist_events = hist_events.sort_values(["first_notice_date", "quarter"], kind="mergesort")

    bps_arr = pit_new["pit_bps"].values
    roe_arr = pit_new["pit_roe"].values
    rev_arr = pit_new["pit_ann_rev"].values
    np_arr = pit_new["pit_ann_np"].values
    has_arr = pit_new["pit_has_fin"].values
    exact_arr = exact_risk_new.values

    for code, grp in hist_events.groupby("code", sort=False):
        code_s = str(code)
        j = code_to_j.get(code_s)
        if j is None:
            continue
        avail_by_rd: dict[pd.Timestamp, dict[str, float]] = {}
        active_rd: pd.Timestamp | None = None

        for row in grp.itertuples(index=False):
            q = str(row.quarter)
            ydf = q_data_cache.get(q)
            if ydf is None or code_s not in ydf.index:
                continue
            rd_ts = pd.to_datetime(q, format="%Y%m%d", errors="coerce")
            if pd.isna(rd_ts):
                continue

            rec = ydf.loc[code_s]
            bps_v = pd.to_numeric(rec.get("每股净资产"), errors="coerce")
            roe_v = pd.to_numeric(rec.get("净资产收益率"), errors="coerce")
            rev_raw = pd.to_numeric(rec.get("营业总收入-营业总收入"), errors="coerce")
            np_raw = pd.to_numeric(rec.get("净利润-净利润"), errors="coerce")

            avail_by_rd[rd_ts] = {
                "bps": float(bps_v) if pd.notna(bps_v) else np.nan,
                "roe": float(roe_v) if pd.notna(roe_v) else np.nan,
                "rev": float(rev_raw) if pd.notna(rev_raw) else np.nan,
                "np": float(np_raw) if pd.notna(np_raw) else np.nan,
            }
            if active_rd is None or rd_ts >= active_rd:
                active_rd = rd_ts

            nd_ts = pd.Timestamp(row.first_notice_date)
            if nd_ts < gate_start or active_rd is None:
                continue
            # STRICT PIT: first trading day strictly AFTER first_notice_date (NOTICE_DATE < trade_date!)
            pos = int(np.searchsorted(cal_ns, nd_ts.to_datetime64(), side="right"))
            if pos >= n_new:
                continue

            cur = avail_by_rd[active_rd]
            mmdd = active_rd.strftime("%m%d")
            yr = active_rd.year
            mult = _annualize_mult(active_rd.strftime("%Y%m%d"))
            bps_f = cur["bps"]
            roe_f = cur["roe"]
            rev_v = cur["rev"] * mult if math.isfinite(cur["rev"]) else np.nan
            np_v = cur["np"] * mult if math.isfinite(cur["np"]) else np.nan

            bps_arr[pos:, j] = np.float32(bps_f)
            roe_arr[pos:, j] = np.float32(roe_f)
            rev_arr[pos:, j] = np.float32(rev_v)
            np_arr[pos:, j] = np.float32(np_v)
            has_arr[pos:, j] = True

            # Exact causal TTM for exact_pit_fin_risk (parity with small_cap_v2/build_dataset.py)
            if mmdd == "1231":
                ttm_np = cur["np"]
                ttm_rev = cur["rev"]
            else:
                prev_q4 = avail_by_rd.get(pd.Timestamp(f"{yr - 1}-12-31"))
                prev_same_q = avail_by_rd.get(pd.Timestamp(f"{yr - 1}-{mmdd[:2]}-{mmdd[2:]}"))
                if (
                    prev_q4 is not None
                    and prev_same_q is not None
                    and math.isfinite(cur["np"])
                    and math.isfinite(prev_q4["np"])
                    and math.isfinite(prev_same_q["np"])
                ):
                    ttm_np = cur["np"] + prev_q4["np"] - prev_same_q["np"]
                else:
                    ttm_np = np_v
                if (
                    prev_q4 is not None
                    and prev_same_q is not None
                    and math.isfinite(cur["rev"])
                    and math.isfinite(prev_q4["rev"])
                    and math.isfinite(prev_same_q["rev"])
                ):
                    ttm_rev = cur["rev"] + prev_q4["rev"] - prev_same_q["rev"]
                else:
                    ttm_rev = rev_v

            is_risk = bool(
                (math.isfinite(bps_f) and bps_f <= 0.0)
                or (math.isfinite(ttm_np) and ttm_np < 0.0 and math.isfinite(ttm_rev) and ttm_rev < 3e8)
            )
            exact_arr[pos:, j] = is_risk

    pit_new["pit_fin_risk"] = (
        (pit_new["pit_bps"] <= 0.0)
        | ((pit_new["pit_ann_np"] < 0.0) & (pit_new["pit_ann_rev"] < 3e8))
    ).fillna(False).astype(bool)
    return pit_new, exact_risk_new


# ---------------------------------------------------------------------------
# Exec Aux Panel Computations (exact parity with small_cap_v2/build_dataset.py)
# ---------------------------------------------------------------------------
def compute_adj_open(
    raw_open: pd.DataFrame,
    raw_close: pd.DataFrame,
    adj_close: pd.DataFrame,
) -> pd.DataFrame:
    """Compute split/dividend adjusted open: ``raw_open * (adj_close / raw_close)``."""
    valid = (raw_open > 0) & (raw_close > 0) & (adj_close > 0)
    adj_factor = (adj_close / raw_close.where(raw_close > 0)).replace([np.inf, -np.inf], np.nan)
    adj_open = (raw_open * adj_factor).where(valid).replace([np.inf, -np.inf], np.nan)
    return adj_open.astype("float32")


def compute_board_limit_pct(
    cal: pd.DatetimeIndex,
    codes: list[str],
    is_st: pd.DataFrame,
) -> pd.DataFrame:
    """Exact A-share board-aware daily price limit ratio (Main 10%/5% ST, ChiNext/STAR 20%)."""
    lim_pct = pd.DataFrame(0.10, index=cal, columns=codes, dtype="float32")
    star_cols = [c for c in codes if c.startswith("SH68")]
    chinext_cols = [c for c in codes if c.startswith("SZ30")]
    main_cols = [c for c in codes if c.startswith(("SH60", "SZ00"))]
    if star_cols:
        lim_pct[star_cols] = np.float32(0.20)
    if chinext_cols:
        lim_pct.loc[cal >= CHINEXT_REFORM_DATE, chinext_cols] = np.float32(0.20)
    if main_cols:
        main_st = is_st[main_cols].reindex(index=cal).fillna(False).astype(bool)
        lim_pct[main_cols] = lim_pct[main_cols].where(~main_st, np.float32(0.05))
    return lim_pct


def compute_open_limit_masks(
    raw_open: pd.DataFrame,
    raw_close: pd.DataFrame,
    adj_open: pd.DataFrame,
    adj_close: pd.DataFrame,
    amount_yuan: pd.DataFrame,
    lim_pct: pd.DataFrame,
    tol: float = 0.002,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact board-aware open limit-up / limit-down boolean panels."""
    prev_rc = raw_close.ffill().shift(1)
    prev_ac = adj_close.ffill().shift(1)

    adj_factor = (adj_close / raw_close.where(raw_close > 0)).replace([np.inf, -np.inf], np.nan)
    prev_af = adj_factor.ffill().shift(1)
    af_chg = (adj_factor / prev_af.where(prev_af > 0) - 1.0).abs()
    is_corp_action = (af_chg >= 0.005).fillna(False)

    trad_open = (amount_yuan > 0) & (raw_open > 0) & (prev_rc > 0)
    up_raw = raw_open >= prev_rc * (1.0 + lim_pct - tol)
    dn_raw = raw_open <= prev_rc * (1.0 - lim_pct + tol)

    up_adj = (adj_open > 0) & (prev_ac > 0) & (adj_open >= prev_ac * (1.0 + lim_pct - tol))
    dn_adj = (adj_open > 0) & (prev_ac > 0) & (adj_open <= prev_ac * (1.0 - lim_pct + tol))

    limit_up_open = (trad_open & up_raw.where(~is_corp_action, up_adj)).fillna(False).astype(bool)
    limit_down_open = (trad_open & dn_raw.where(~is_corp_action, dn_adj)).fillna(False).astype(bool)
    return limit_up_open, limit_down_open


# ---------------------------------------------------------------------------
# Helpers: Benchmarks, SZ ST Events, Snapshots -> Raw Frame
# ---------------------------------------------------------------------------
def _merge_benchmarks_append_only(
    bench_path: Path,
    bench_bars: Mapping[str, pd.DataFrame],
    *,
    base_date: str,
    truncate_after_base: bool = False,
) -> pd.DataFrame:
    """Append benchmark rows strictly ``> base_date`` into ``benchmarks.parquet`` atomically."""
    cols = ["date", "open", "close", "high", "low", "vol_shares", "turn_pct", "amount_yuan", "code"]
    if bench_path.is_file():
        existing = pd.read_parquet(bench_path)
        existing["date"] = existing["date"].astype(str).str.slice(0, 10)
        if truncate_after_base:
            existing = existing[existing["date"] <= base_date].copy()
    else:
        existing = pd.DataFrame(columns=cols)

    add_records: list[dict[str, Any]] = []
    for code, df in bench_bars.items():
        if df is None or df.empty:
            continue
        sub = df[df["date"] > base_date]
        for r in sub.itertuples(index=False):
            add_records.append(
                {
                    "date": str(r.date),
                    "open": float(r.open),
                    "close": float(r.close),
                    "high": float(r.high),
                    "low": float(r.low),
                    "vol_shares": float(r.volume),
                    "turn_pct": np.nan,
                    "amount_yuan": float(r.amount) if pd.notna(r.amount) else np.nan,
                    "code": code,
                }
            )

    if add_records:
        add_df = pd.DataFrame(add_records, columns=cols)
        # Preserve rows <= base_date strictly untouched; drop duplicates only on dates > base_date
        hist = existing[existing["date"] <= base_date]
        tail = existing[existing["date"] > base_date]
        tail_merged = pd.concat([tail, add_df], ignore_index=True).drop_duplicates(
            subset=["code", "date"], keep="last"
        )
        merged = pd.concat([hist, tail_merged], ignore_index=True)
    else:
        merged = existing

    merged = merged.sort_values(["code", "date"]).reset_index(drop=True)
    write_parquet_atomic(merged, bench_path, index=False)
    return merged


def _extract_sz_st_events(
    sz_path: Path,
    tail_cal: pd.DatetimeIndex,
    codes: list[str],
    *,
    after_ts: pd.Timestamp,
) -> dict[pd.Timestamp, dict[str, bool]]:
    events: dict[pd.Timestamp, dict[str, bool]] = {}
    if not sz_path.is_file() or len(tail_cal) == 0:
        return events
    try:
        sz_df = pd.read_parquet(sz_path)
    except Exception:
        return events
    if sz_df.empty or "变更日期" not in sz_df.columns or "证券代码" not in sz_df.columns:
        return events

    code_set = set(codes)
    sz_df = sz_df.copy()
    sz_df["变更日期"] = pd.to_datetime(sz_df["变更日期"], errors="coerce")
    sz_df = sz_df.dropna(subset=["变更日期"]).sort_values("变更日期")
    sz_df["code"] = "SZ" + sz_df["证券代码"].astype(str).str.zfill(6)
    sz_df = sz_df[sz_df["code"].isin(code_set)]

    in_win = sz_df[(sz_df["变更日期"] > after_ts) & (sz_df["变更日期"] <= tail_cal[-1])]
    for _, r in in_win.iterrows():
        pos = int(tail_cal.searchsorted(r["变更日期"]))
        if pos < len(tail_cal):
            dt_ts = tail_cal[pos]
            events.setdefault(dt_ts, {})[str(r["code"])] = is_st_name(str(r.get("变更后简称") or ""))
    return events


def _snapshot_to_raw_df(snap: Snapshot) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": snap.date,
                "open": float(snap.open),
                "high": float(snap.high),
                "low": float(snap.low),
                "close": float(snap.close),
                "preclose": float(snap.preclose),
                "volume": float(snap.volume),
                "amount": float(snap.amount),
                "pctChg": float(snap.pct_chg),
                "source": "snapshot",
                "preclose_source": "exchange",
                "is_final": False,
            }
        ],
        columns=list(RAW_BAR_COLUMNS),
    )


def _expand_df_columns(
    df: pd.DataFrame,
    new_cols: Sequence[str],
    *,
    dtype: str,
    fill_value: Any,
) -> pd.DataFrame:
    """Append `new_cols` to `df` preserving existing columns bit-for-bit."""
    missing = [c for c in new_cols if c not in df.columns]
    if not missing:
        return df
    idx_nm, col_nm = df.index.name, df.columns.name
    pad = pd.DataFrame(
        fill_value,
        index=df.index,
        columns=missing,
        dtype=dtype,
    )
    out = pd.concat([df, pad], axis=1)
    out.index.name = idx_nm
    out.columns.name = col_nm
    return out


def _update_exec_aux_panels(
    v2_cache_dir: Path,
    panels: Mapping[str, pd.DataFrame],
    *,
    yjbb_dir: Path,
    ledger: pd.DataFrame,
    base_ts: pd.Timestamp | None,
    truncate_after_base: bool,
    backfilled_cells: Mapping[str, Sequence[pd.Timestamp]] | None = None,
) -> list[str]:
    """Append new rows strictly ``> last_exec_date`` into ``exec_aux_panels/*.parquet`` (I1).

    Also supports expanding newly listed IPO columns and patching specific previously-NaN cells
    for recovered failed stocks (`backfilled_cells`) without touching healthy historical cells.
    """
    aux_dir = v2_cache_dir / "exec_aux_panels"
    if not aux_dir.exists():
        aux_dir.mkdir(parents=True, exist_ok=True)

    full_cal = panels["raw_close"].index
    codes = list(panels["raw_close"].columns)

    existing_aux: dict[str, pd.DataFrame] = {}
    orig_meta: dict[str, tuple[Any, Any]] = {}
    cols_expanded = False
    for name in EXEC_AUX_DTYPES:
        p = aux_dir / f"{name}.parquet"
        if p.is_file():
            df = pd.read_parquet(p)
            orig_meta[name] = (df.index.name, df.columns.name)
            if truncate_after_base and base_ts is not None:
                df = df.loc[df.index <= base_ts]
            missing_cols = [c for c in codes if c not in df.columns]
            if missing_cols:
                cols_expanded = True
                fill_val = np.nan if EXEC_AUX_DTYPES[name] == "float32" else False
                df = _expand_df_columns(df, missing_cols, dtype=EXEC_AUX_DTYPES[name], fill_value=fill_val)
            existing_aux[name] = df
        else:
            orig_meta[name] = ("date", None if name == "exact_pit_fin_risk" else "code")

    # Patch recovered per-stock historical cells (only where previously missing/NaN)
    bf_touched = False
    if backfilled_cells and existing_aux:
        bf_dts = sorted({ts for dts in backfilled_cells.values() for ts in dts if ts in full_cal})
        if bf_dts:
            earliest_pos = int(full_cal.get_loc(bf_dts[0]))
            latest_pos = int(full_cal.get_loc(bf_dts[-1]))
            lb_pos_bf = max(0, earliest_pos - 60)
            win_bf_cal = full_cal[lb_pos_bf : latest_pos + 1]
            ro_bf = panels["raw_open"].loc[win_bf_cal]
            rc_bf = panels["raw_close"].loc[win_bf_cal]
            ac_bf = panels["adj_close"].loc[win_bf_cal]
            amt_bf = panels["amount_yuan"].loc[win_bf_cal]
            st_bf = panels["is_st"].loc[win_bf_cal]
            ao_bf = compute_adj_open(ro_bf, rc_bf, ac_bf)
            lp_bf = compute_board_limit_pct(win_bf_cal, codes, st_bf)
            luo_bf, ldo_bf = compute_open_limit_masks(ro_bf, rc_bf, ao_bf, ac_bf, amt_bf, lp_bf)
            bf_sources = {
                "adj_open": ao_bf,
                "limit_up_open": luo_bf,
                "limit_down_open": ldo_bf,
            }
            for code, dts in backfilled_cells.items():
                for ts in dts:
                    ao_ex = existing_aux.get("adj_open")
                    # Explicit guard: only patch cells that were missing/NaN in adj_open
                    if ao_ex is not None and ts in ao_ex.index and code in ao_ex.columns and pd.notna(ao_ex.at[ts, code]):
                        continue
                    for name, src_df in bf_sources.items():
                        ex_df = existing_aux.get(name)
                        if ex_df is not None and ts in ex_df.index and code in ex_df.columns:
                            ex_df.at[ts, code] = src_df.at[ts, code]
                            bf_touched = True

    # Determine the earliest missing tail date across the 4 exec aux panels
    if existing_aux:
        min_last_ts = min(df.index[-1] for df in existing_aux.values() if len(df.index) > 0)
    else:
        min_last_ts = None

    if min_last_ts is not None:
        aux_new_cal = full_cal[full_cal > min_last_ts]
    else:
        aux_new_cal = full_cal

    if len(aux_new_cal) == 0:
        if truncate_after_base or cols_expanded or bf_touched:
            for name, df in existing_aux.items():
                idx_nm, col_nm = orig_meta[name]
                out = df.astype(EXEC_AUX_DTYPES[name])
                out.index.name = idx_nm
                out.columns.name = col_nm
                write_parquet_atomic(out, aux_dir / f"{name}.parquet", index=True)
        # Keep industry_map column-aligned if IPO columns were added
        ind_path = aux_dir / "industry_map.parquet"
        if cols_expanded and ind_path.is_file():
            ind_df = pd.read_parquet(ind_path)
            ind_df = _expand_df_columns(ind_df, codes, dtype="int16", fill_value=-1)
            write_parquet_atomic(ind_df.astype("int16"), ind_path, index=True)
        return []

    # Compute adj_open, limit_up_open, limit_down_open on a lookback window so ffill() captures halts
    first_pos = int(full_cal.get_loc(aux_new_cal[0]))
    lb_pos = max(0, first_pos - 60)
    win_cal = full_cal[lb_pos:]

    ro_win = panels["raw_open"].loc[win_cal]
    rc_win = panels["raw_close"].loc[win_cal]
    ac_win = panels["adj_close"].loc[win_cal]
    amt_win = panels["amount_yuan"].loc[win_cal]
    st_win = panels["is_st"].loc[win_cal]

    adj_open_win = compute_adj_open(ro_win, rc_win, ac_win)
    lim_pct_win = compute_board_limit_pct(win_cal, codes, st_win)
    lu_open_win, ld_open_win = compute_open_limit_masks(
        ro_win, rc_win, adj_open_win, ac_win, amt_win, lim_pct_win
    )

    # Exact PIT financial risk on aux_new_cal using append-only first_notice_dates ledger
    prev_exact = (
        existing_aux["exact_pit_fin_risk"].iloc[-1]
        if ("exact_pit_fin_risk" in existing_aux and len(existing_aux["exact_pit_fin_risk"]) > 0)
        else None
    )
    prev_hist_ts = full_cal[first_pos - 1] if first_pos > 0 else full_cal[0]
    prev_pit_rows = {
        k: panels[k].loc[prev_hist_ts]
        for k in ("pit_bps", "pit_roe", "pit_ann_rev", "pit_ann_np", "pit_has_fin", "pit_fin_risk")
    }
    _, exact_risk_new = _apply_pit_ledger_to_dates(
        aux_new_cal,
        codes,
        yjbb_dir,
        ledger,
        prev_pit_rows,
        prev_exact_fin_risk=prev_exact,
        prev_hist_ts=prev_hist_ts,
    )

    computed = {
        "adj_open": adj_open_win.loc[aux_new_cal],
        "limit_up_open": lu_open_win.loc[aux_new_cal],
        "limit_down_open": ld_open_win.loc[aux_new_cal],
        "exact_pit_fin_risk": exact_risk_new.loc[aux_new_cal],
    }

    for name, new_df in computed.items():
        dtype = EXEC_AUX_DTYPES[name]
        idx_nm, col_nm = orig_meta[name]
        if name in existing_aux and len(existing_aux[name]) > 0:
            ex_df = existing_aux[name]
            ex_last = ex_df.index[-1]
            # Strict I1: ONLY append rows strictly > ex_last
            tail_df = new_df.loc[new_df.index > ex_last]
            if len(tail_df) == 0 and not (truncate_after_base or cols_expanded or bf_touched):
                continue
            merged = pd.concat([ex_df, tail_df.reindex(columns=ex_df.columns)], axis=0).sort_index()
        else:
            merged = new_df
        out = merged.astype(dtype)
        out.index.name = idx_nm
        out.columns.name = col_nm
        write_parquet_atomic(out, aux_dir / f"{name}.parquet", index=True)

    # Keep industry_map.parquet row- & column-aligned if it already exists (causal ffill, zero history rewrite)
    ind_path = aux_dir / "industry_map.parquet"
    if ind_path.is_file():
        ind_df = pd.read_parquet(ind_path)
        ind_idx_nm, ind_col_nm = ind_df.index.name, ind_df.columns.name
        if truncate_after_base and base_ts is not None:
            ind_df = ind_df.loc[ind_df.index <= base_ts]
        ind_expanded = any(c not in ind_df.columns for c in codes)
        if ind_expanded:
            ind_df = _expand_df_columns(ind_df, codes, dtype="int16", fill_value=-1)
        if len(ind_df) > 0:
            ind_last = ind_df.index[-1]
            missing_ind_cal = full_cal[full_cal > ind_last]
            if len(missing_ind_cal) > 0:
                last_row = ind_df.iloc[-1].values.astype(np.int16)
                pad = pd.DataFrame(
                    np.repeat(last_row[None, :], len(missing_ind_cal), axis=0),
                    index=missing_ind_cal,
                    columns=ind_df.columns,
                    dtype="int16",
                )
                merged_ind = pd.concat([ind_df, pad], axis=0).sort_index().astype("int16")
                merged_ind.index.name = ind_idx_nm
                merged_ind.columns.name = ind_col_nm
                write_parquet_atomic(merged_ind, ind_path, index=True)
            elif truncate_after_base or ind_expanded:
                ind_df.index.name = ind_idx_nm
                ind_df.columns.name = ind_col_nm
                write_parquet_atomic(ind_df.astype("int16"), ind_path, index=True)

    return [ts.strftime("%Y-%m-%d") for ts in aux_new_cal]


# ---------------------------------------------------------------------------
# Main Pipeline Entrypoint
# ---------------------------------------------------------------------------
def update_micro_panels(
    target_date: str | None = None,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    v2_cache_dir: Path | str | None = DEFAULT_V2_CACHE_DIR,
    *,
    chain: ProviderChain | None = None,
    refresh_yjbb: bool | None = None,
    allow_snapshot_patch: bool = True,
    max_stocks: int | None = None,
    lock_timeout_sec: float = 900.0,
    turnover_fetcher: Callable[[Sequence[str], str, str], dict[str, dict[str, float]]] | None = None,
    quote_supplement_fetcher: Callable[[Sequence[str]], dict[str, dict[str, Any]]] | None = None,
    yjbb_fetcher: Callable[[str], pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Incrementally update SmallCap V1/V2 Parquet panels via ``ProviderChain``.

    Enforces I1 (no history rewrite), I2 (exchange multiplicative adjustment), I3 (STAR unit guard),
    I6 (anchor sanity + atomic ``tmp -> fsync -> os.replace`` under ``StoreLock``), and append-only
    PIT ``yjbb`` ``first_notice_dates.parquet`` ledger (``NOTICE_DATE < trade_date``).
    """
    t0 = time.time()
    cdir = Path(cache_dir).expanduser()
    panels_dir = cdir / "panels"
    v2dir = Path(v2_cache_dir).expanduser() if v2_cache_dir is not None else None
    bench_path = cdir / "benchmarks.parquet"
    names_path = cdir.parent / NAMES_FILENAME
    meta_path = cdir / META_FILENAME
    yjbb_dir = cdir / "yjbb"

    if not (panels_dir / "raw_close.parquet").is_file():
        raise FileNotFoundError(f"Missing small_cap panels in {panels_dir}")

    hub_chain = chain if chain is not None else ProviderChain.default()
    now_dt = hub_chain._now()
    target_dt = target_date or now_dt.date().isoformat()
    run_warnings: list[str] = []

    with hub_io.StoreLock(cdir, timeout_sec=lock_timeout_sec):
        meta = hub_io.load_json(meta_path, default={})
        if not isinstance(meta, dict):
            meta = {}

        recovering = bool(meta.get("commit_in_progress"))
        if recovering:
            msg = f"Recovering from interrupted commit: {meta.get('commit_in_progress')}"
            run_warnings.append(msg)

        # Load existing panels
        panels: dict[str, pd.DataFrame] = {
            name: pd.read_parquet(panels_dir / f"{name}.parquet") for name in PANEL_DTYPES
        }
        orig_idx_names = {name: df.index.name for name, df in panels.items()}
        orig_col_names = {name: df.columns.name for name, df in panels.items()}

        cal_strs = panels["raw_close"].index.strftime("%Y-%m-%d").tolist()
        all_codes = list(panels["raw_close"].columns)
        code_to_col = {c: i for i, c in enumerate(all_codes)}

        patched_dates: set[str] = set(meta.get("patched_dates") or [])
        official_cal = [d for d in cal_strs if d not in patched_dates]
        prev_official_date = str(meta.get("official_end_date") or (official_cal[-1] if official_cal else cal_strs[-1]))
        if prev_official_date not in cal_strs:
            prev_official_date = official_cal[-1] if official_cal else cal_strs[-1]

        # Per-stock failed_codes_since: {code: anchor_date_before_failure}
        prev_failed_since: dict[str, str] = {}
        raw_fcs = meta.get("failed_codes_since")
        if isinstance(raw_fcs, dict):
            for k, v in raw_fcs.items():
                c_u = str(k).upper()
                if c_u in code_to_col and isinstance(v, str) and len(v) >= 10:
                    prev_failed_since[c_u] = v[:10]
        for c_raw in (meta.get("failed_codes") or []):
            c_u = str(c_raw).upper()
            if c_u in code_to_col and c_u not in prev_failed_since:
                prev_failed_since[c_u] = prev_official_date
        prev_failed_codes: set[str] = set(prev_failed_since.keys())

        providers_list = hub_chain.describe()
        chain_warn_start = len(hub_chain.warnings)

        # ------------------------------------------------------------------
        # Phase A: Fetch calendar, universe, benchmarks, and official bars
        # ------------------------------------------------------------------
        probe_start = (dt.date.fromisoformat(prev_official_date) - dt.timedelta(days=14)).isoformat()
        bars_available = False
        official_latest_date = prev_official_date
        official_new_dates: list[str] = []
        bench_bars: dict[str, pd.DataFrame] = {}

        try:
            confirmed_days = sorted(set(hub_chain.trading_days(probe_start, target_dt)))
            if confirmed_days:
                bars_available = True
                official_latest_date = max(prev_official_date, confirmed_days[-1])
                official_new_dates = [d for d in confirmed_days if prev_official_date < d <= target_dt]
            else:
                run_warnings.append("bars_calendar_unavailable: no confirmed trading days")
        except Exception as exc:
            run_warnings.append(f"bars_calendar_unavailable: {type(exc).__name__}: {str(exc)[:120]}")

        # Evict stale (> MAX_FAILED_CODE_RETRY_DAYS) codes before deciding whether official sync is needed
        asof_d = dt.date.fromisoformat(official_latest_date if bars_available else target_dt)
        evicted_any_failed = False
        for c in list(prev_failed_since.keys()):
            since_str = prev_failed_since[c]
            try:
                age_days = (asof_d - dt.date.fromisoformat(since_str)).days
            except ValueError:
                age_days = MAX_FAILED_CODE_RETRY_DAYS + 1
            if age_days > MAX_FAILED_CODE_RETRY_DAYS:
                run_warnings.append(f"failed_code_evicted:{c}:since={since_str}:age_days={age_days}")
                prev_failed_since.pop(c, None)
                evicted_any_failed = True
        prev_failed_codes = set(prev_failed_since.keys())

        need_official_sync = bars_available and (
            bool(official_new_dates)
            or any(d <= official_latest_date for d in patched_dates)
            or bool(prev_failed_since)
            or recovering
        )

        # Refresh live exchange universe early so new IPOs dynamically expand columns
        # and long-halted (>120d) listed stocks resuming trading are included in active_codes.
        uni: dict[str, Any] = {}
        new_ipo_codes: list[str] = []
        if need_official_sync:
            try:
                uni = hub_chain.all_universe(fallback_codes=all_codes)
            except Exception as exc:
                run_warnings.append(f"universe_fetch_failed:{type(exc).__name__}")
                uni = {}
            new_ipo_codes = sorted(
                c for c in uni.keys()
                if c not in code_to_col
                and not hub_codes.is_index(c)
                and c.startswith(("SH60", "SH68", "SZ00", "SZ30"))
            )
            if new_ipo_codes:
                for name, dtype in PANEL_DTYPES.items():
                    fill_val = False if dtype == "bool" else (0 if dtype == "int32" else np.nan)
                    panels[name] = _expand_df_columns(
                        panels[name], new_ipo_codes, dtype=dtype, fill_value=fill_val
                    )
                all_codes = list(panels["raw_close"].columns)
                code_to_col = {c: i for i, c in enumerate(all_codes)}

        # Evict delisted codes (absent from live exchange universe) from prev_failed_since
        if uni:
            for c in list(prev_failed_since.keys()):
                if c not in uni:
                    since_str = prev_failed_since[c]
                    run_warnings.append(f"failed_code_evicted_delisted:{c}:since={since_str}")
                    prev_failed_since.pop(c, None)
                    evicted_any_failed = True
            prev_failed_codes = set(prev_failed_since.keys())

        # Active universe: traded in last 120d OR still listed in exchange universe (captures >120d halts)
        # OR newly listed IPOs OR pending failed_codes_since retries
        official_amt = panels["amount_yuan"].loc[panels["amount_yuan"].index <= pd.Timestamp(prev_official_date)]
        lb = min(len(official_amt), ACTIVE_LOOKBACK_TRADING_DAYS)
        active_mask = (official_amt.iloc[-lb:] > 0).any(axis=0)
        listed_existing = set(uni.keys()) & set(all_codes)
        active_set = (
            set(active_mask[active_mask].index.tolist())
            | listed_existing
            | set(new_ipo_codes)
            | (prev_failed_codes & set(all_codes))
        )
        active_codes = sorted(active_set)
        if max_stocks is not None and max_stocks > 0:
            active_codes = active_codes[:max_stocks]
            active_set = set(active_codes)

        # Maintain append-only PIT yjbb first_notice_dates ledger (daily-throttled auto-refresh in filing windows)
        asof_yjbb = official_latest_date if bars_available else target_dt
        last_yjbb_refresh = str(meta.get("last_yjbb_refresh") or "")
        is_fake_only_chain = bool(hub_chain.providers) and all(
            type(p).__name__ == "FakeProvider" for p in hub_chain.providers
        )
        refresh_qs: list[str] = []
        if refresh_yjbb is True:
            refresh_qs = active_filing_quarters(asof_yjbb)
        elif refresh_yjbb is None:
            if is_yjbb_filing_window(asof_yjbb) and last_yjbb_refresh < asof_yjbb:
                if yjbb_fetcher is not None or not is_fake_only_chain:
                    refresh_qs = active_filing_quarters(asof_yjbb)
        yjbb_warn_start = len(run_warnings)
        ledger = update_first_notice_ledger(
            yjbb_dir,
            all_codes,
            asof_date=asof_yjbb,
            refresh_quarters=refresh_qs,
            yjbb_fetcher=yjbb_fetcher,
            warnings_out=run_warnings,
        )
        if refresh_qs:
            yjbb_new_warns = [w for w in run_warnings[yjbb_warn_start:] if w.startswith("yjbb_fetch_failed:")]
            if len(yjbb_new_warns) < len(set(refresh_qs)):
                meta["last_yjbb_refresh"] = asof_yjbb

        official_updated_stocks = 0
        failed_codes_since: dict[str, str] = dict(prev_failed_since)
        backfilled_cells: dict[str, list[pd.Timestamp]] = {}
        st_names_flagged = 0
        appended_dates: list[str] = []
        sources_used: set[str] = set()
        stock_names: dict[str, str] = hub_io.load_json(names_path, default={})
        if not isinstance(stock_names, dict):
            stock_names = {}
        fresh_stock_names: dict[str, str] = {}

        # Capture pre-commit anchor & truncation flag BEFORE Phase B mutates patched_dates / prev_official_date.
        # Strict I1 (P0-Q3): NEVER truncate committed official history due to individual failed_codes_since!
        pre_commit_base_ts: pd.Timestamp | None = pd.Timestamp(prev_official_date) if need_official_sync else None
        pre_commit_truncate: bool = bool(
            need_official_sync and (bool(patched_dates) or recovering)
        )

        if need_official_sync:
            sync_dates = sorted(
                set(official_new_dates)
                | {d for d in patched_dates if prev_official_date < d <= official_latest_date}
            )
            # Fetch benchmarks via ProviderChain
            if sync_dates or pre_commit_truncate:
                bench_res = hub_chain.daily_bars(list(BENCHMARKS), probe_start, official_latest_date)
                bench_bars.update(bench_res.bars)

            # Fetch main batch for active_codes when appending new dates or replacing snapshot patches
            if sync_dates or pre_commit_truncate:
                stock_res = hub_chain.daily_bars(active_codes, prev_official_date, official_latest_date)
                sources_used.update(stock_res.source_by_code.values())
                if active_codes and (len(stock_res.failed) / len(active_codes)) > MAX_FAILURE_ABORT_RATIO:
                    raise RuntimeError(
                        f"ProviderChain daily_bars aborted: {len(stock_res.failed)}/{len(active_codes)} failed"
                    )
            else:
                stock_res = hub_chain.daily_bars([], prev_official_date, official_latest_date)

            # Targeted per-stock fetch for failed_codes_since (kept separate from main stock_res so a
            # failed historical retry NEVER clobbers a successful main-batch bar for today!)
            retry_bars: dict[str, pd.DataFrame] = {}
            retry_failed: dict[str, str] = {}
            retry_codes = [
                c for c in sorted(prev_failed_since)
                if c in active_set and (prev_failed_since[c] < prev_official_date or not (sync_dates or pre_commit_truncate))
            ]
            if retry_codes:
                min_retry_start = min(prev_failed_since[c] for c in retry_codes)
                retry_res = hub_chain.daily_bars(retry_codes, min_retry_start, official_latest_date)
                sources_used.update(retry_res.source_by_code.values())
                for c in retry_codes:
                    if c in retry_res.bars:
                        retry_bars[c] = retry_res.bars[c]
                        if c not in stock_res.bars:
                            stock_res.bars[c] = retry_res.bars[c]
                            stock_res.failed.pop(c, None)
                    elif c in retry_res.failed:
                        retry_failed[c] = retry_res.failed[c]
                        # Only record into stock_res.failed if main batch did NOT already succeed!
                        if c not in stock_res.bars:
                            stock_res.failed[c] = retry_res.failed[c]

            # Merge live exchange stock names from uni (authoritative for ST / 摘帽)
            for c, info in uni.items():
                if info.name:
                    stock_names[c] = info.name
                    fresh_stock_names[c] = info.name

            # Supplement turn_pct & circ_mv_yi via Tencent qt.gtimg.cn (and kline for multi-day gaps)
            q_fetch = quote_supplement_fetcher or fetch_tencent_quote_supplement
            quote_supp: dict[str, dict[str, Any]] = {}
            try:
                quote_supp = q_fetch(active_codes)
                for c, q in quote_supp.items():
                    nm = str(q.get("name") or "").strip()
                    if nm and not hub_codes.is_index(c):
                        stock_names[c] = nm
                        fresh_stock_names[c] = nm
            except Exception as exc:
                run_warnings.append(f"quote_supplement_failed:{type(exc).__name__}")

            kline_turn: dict[str, dict[str, float]] = {}
            if len(sync_dates) > 1:
                t_fetch = turnover_fetcher or fetch_tencent_kline_turnover
                try:
                    kline_turn = t_fetch(active_codes, sync_dates[0], sync_dates[-1])
                except Exception as exc:
                    run_warnings.append(f"kline_turnover_supplement_failed:{type(exc).__name__}")

            # ------------------------------------------------------------------
            # Stage incremental panel update strictly > base_ts (I1)
            # ------------------------------------------------------------------
            base_ts = pd.Timestamp(prev_official_date)
            truncate_flag = bool(patched_dates) or recovering
            if truncate_flag:
                for name in list(panels.keys()):
                    panels[name] = panels[name].loc[panels[name].index <= base_ts]

            hist_cal = panels["raw_close"].index

            # ------------------------------------------------------------------
            # Targeted cell-level backfill for previously failed stocks (zero global truncate!)
            # ------------------------------------------------------------------
            retry_still_pending: set[str] = set()
            if prev_failed_since:
                for code in sorted(prev_failed_since.keys()):
                    if code not in active_set or code not in code_to_col:
                        continue
                    since_dt = prev_failed_since[code]
                    since_ts = pd.Timestamp(since_dt)
                    fill_dts = [
                        ts for ts in hist_cal
                        if since_ts < ts <= base_ts and pd.isna(panels["raw_close"].at[ts, code])
                    ]
                    if not fill_dts:
                        if code not in stock_res.failed and code not in retry_failed and (not sync_dates):
                            failed_codes_since.pop(code, None)
                        continue
                    if code in retry_failed:
                        run_warnings.append(f"retry_failed:{code}:{retry_failed[code]}")
                    df_raw = retry_bars.get(code)
                    if df_raw is None or df_raw.empty:
                        # (a) Fallback to main-batch bars when available (covers single-day holes on prev_official_date)
                        df_raw = stock_res.bars.get(code)
                    if df_raw is None or df_raw.empty:
                        if code in stock_res.failed and code not in retry_failed:
                            run_warnings.append(f"retry_failed:{code}:{stock_res.failed[code]}")
                        retry_still_pending.add(code)
                        continue

                    hist_before_since = panels["raw_close"].loc[hist_cal <= since_ts, code]
                    ac_before_since = panels["adj_close"].loc[hist_cal <= since_ts, code]
                    valid_bf = (
                        hist_before_since.notna()
                        & (hist_before_since > 0)
                        & ac_before_since.notna()
                        & (ac_before_since > 0)
                    )
                    if valid_bf.any():
                        anchor_ts_bf = valid_bf[valid_bf].index[-1]
                        anchor_dt_bf = anchor_ts_bf.strftime("%Y-%m-%d")
                        anchor_rc_bf = float(hist_before_since.loc[anchor_ts_bf])
                        anchor_ac_bf = float(ac_before_since.loc[anchor_ts_bf])
                    else:
                        first_rows_bf = df_raw[df_raw["date"] > since_dt].sort_values("date")
                        if first_rows_bf.empty:
                            retry_still_pending.add(code)
                            continue
                        anchor_dt_bf = since_dt
                        anchor_rc_bf = float(first_rows_bf.iloc[0]["close"])
                        anchor_ac_bf = anchor_rc_bf

                    overlap_bf = df_raw[df_raw["date"] == anchor_dt_bf]
                    if not overlap_bf.empty and anchor_rc_bf > 0:
                        prov_px_bf = float(overlap_bf.iloc[0]["close"])
                        if abs(prov_px_bf - anchor_rc_bf) / anchor_rc_bf > ANCHOR_TOLERANCE:
                            retry_still_pending.add(code)
                            run_warnings.append(
                                f"retry_anchor_mismatch:{code}@{anchor_dt_bf} prov={prov_px_bf:.4f} store={anchor_rc_bf:.4f}"
                            )
                            continue

                    new_rows_bf = df_raw[df_raw["date"] > anchor_dt_bf]
                    vol_ok_bf, vol_err_bf = validate_volume_post_condition(new_rows_bf, code=code)
                    if not vol_ok_bf:
                        retry_still_pending.add(code)
                        run_warnings.append(f"retry_volume_guard_failed:{vol_err_bf}")
                        continue

                    min_raw_d = str(df_raw["date"].min())
                    max_raw_d = str(df_raw["date"].max())
                    head_truncated = min_raw_d > fill_dts[0].strftime("%Y-%m-%d")
                    if head_truncated and not new_rows_bf.empty and anchor_rc_bf > 0:
                        first_r = new_rows_bf.sort_values("date").iloc[0]
                        first_pre = (
                            float(first_r.preclose)
                            if hasattr(first_r, "preclose") and pd.notna(first_r.preclose)
                            else np.nan
                        )
                        if math.isfinite(first_pre) and abs(first_pre - anchor_rc_bf) / anchor_rc_bf <= ANCHOR_TOLERANCE:
                            head_truncated = False
                    # Only stitch contiguous bars starting from <= fill_dts[0] (or matching anchor preclose after a halt);
                    # if head is truncated, do NOT stitch across missing earlier dates (preserve I2 adj_close chain!).
                    if head_truncated:
                        retry_still_pending.add(code)
                        run_warnings.append(
                            f"retry_truncated_head:{code}:min_raw={min_raw_d}:first_hole={fill_dts[0].strftime('%Y-%m-%d')}"
                        )
                        continue

                    stitched_bf = stitch_adj_close_from_raw(
                        df_raw,
                        anchor_date=anchor_dt_bf,
                        anchor_raw_close=anchor_rc_bf,
                        anchor_adj_close=anchor_ac_bf,
                    )
                    row_by_d = {str(r.date): r for r in new_rows_bf.itertuples(index=False)}
                    fs_hist_col = panels["float_shares"].loc[hist_cal <= since_ts, code].dropna()
                    fallback_fs_bf = float(fs_hist_col.iloc[-1]) if len(fs_hist_col) > 0 else np.nan
                    q_info_bf = quote_supp.get(code)
                    kt_map_bf = kline_turn.get(code, {})
                    prev_rc_bf = anchor_rc_bf

                    filled_for_code: list[pd.Timestamp] = []
                    for ts in fill_dts:
                        d = ts.strftime("%Y-%m-%d")
                        r = row_by_d.get(d)
                        if r is None:
                            continue
                        rc_v = float(r.close)
                        ac_v = stitched_bf.get(d)
                        if not (math.isfinite(rc_v) and rc_v > 0) or ac_v is None or not math.isfinite(ac_v):
                            continue
                        vol_v = float(r.volume)
                        amt_v = float(r.amount) if pd.notna(r.amount) else (rc_v * vol_v)
                        tp_v = np.nan
                        if q_info_bf and q_info_bf.get("date") == d:
                            q_tp = q_info_bf.get("turn_pct", np.nan)
                            if q_tp is not None and math.isfinite(float(q_tp)) and float(q_tp) >= 0:
                                tp_v = float(q_tp)
                        if not math.isfinite(tp_v) and d in kt_map_bf:
                            tp_v = float(kt_map_bf[d])
                        if not math.isfinite(tp_v) and math.isfinite(fallback_fs_bf) and fallback_fs_bf > 0 and vol_v > 0:
                            tp_v = (vol_v / fallback_fs_bf) * 100.0

                        panels["raw_open"].at[ts, code] = np.float32(r.open)
                        panels["raw_close"].at[ts, code] = np.float32(rc_v)
                        panels["raw_high"].at[ts, code] = np.float32(r.high)
                        panels["raw_low"].at[ts, code] = np.float32(r.low)
                        panels["adj_close"].at[ts, code] = np.float32(ac_v)
                        panels["vol_shares"].at[ts, code] = np.float32(vol_v)
                        panels["turn_pct"].at[ts, code] = np.float32(tp_v) if math.isfinite(tp_v) else np.nan
                        panels["amount_yuan"].at[ts, code] = np.float32(amt_v) if math.isfinite(amt_v) else np.nan

                        # Match main-path rolling 10-day median float_shares (turn_pct >= 0.20), ffill fallback
                        ts_pos = int(hist_cal.get_loc(ts))
                        win_lb = max(0, ts_pos - 9)
                        win_idx = hist_cal[win_lb : ts_pos + 1]
                        v_w = panels["vol_shares"].loc[win_idx, code]
                        t_w = panels["turn_pct"].loc[win_idx, code]
                        r_w = panels["raw_close"].loc[win_idx, code]
                        valid_t_w = (t_w >= 0.20) & (v_w > 0) & (r_w > 0)
                        fs_samples = (v_w / (t_w / 100.0)).where(valid_t_w).dropna()
                        cur_fs_bf = float(fs_samples.median()) if len(fs_samples) > 0 else fallback_fs_bf
                        if math.isfinite(cur_fs_bf) and cur_fs_bf > 0:
                            fallback_fs_bf = cur_fs_bf
                            panels["float_shares"].at[ts, code] = np.float32(cur_fs_bf)
                            panels["circ_mv"].at[ts, code] = np.float32(rc_v * cur_fs_bf)

                        pre_v = float(r.preclose) if hasattr(r, "preclose") and pd.notna(r.preclose) else np.nan
                        ref_rc_bf = pre_v if (math.isfinite(pre_v) and pre_v > 0) else prev_rc_bf
                        if math.isfinite(ref_rc_bf) and ref_rc_bf > 0:
                            st_flag_bf = bool(panels["is_st"].at[ts, code])
                            lp_val = (
                                0.20 if code.startswith("SH68") or (code.startswith("SZ30") and ts >= CHINEXT_REFORM_DATE)
                                else (0.05 if st_flag_bf else 0.10)
                            )
                            panels["limit_up"].at[ts, code] = bool(
                                rc_v >= ref_rc_bf * (1.0 + lp_val - 0.002) and float(r.high) <= rc_v + 1e-4
                            )
                            panels["limit_down"].at[ts, code] = bool(
                                rc_v <= ref_rc_bf * (1.0 - lp_val + 0.002) and float(r.low) >= rc_v - 1e-4
                            )
                        prev_rc_bf = rc_v
                        filled_for_code.append(ts)

                    if filled_for_code:
                        backfilled_cells[code] = filled_for_code
                        official_updated_stocks += 1

                    # P1-2: only clear failed_codes_since when provider range covered all fill_dts;
                    # if tail-truncated, advance `since` to the last date before the first unfilled hole.
                    remaining_holes = [
                        ts for ts in fill_dts
                        if pd.isna(panels["raw_close"].at[ts, code]) and ts.strftime("%Y-%m-%d") > max_raw_d
                    ]
                    if remaining_holes:
                        first_hole = remaining_holes[0]
                        prior_dts = [ts for ts in hist_cal if ts < first_hole]
                        new_since = prior_dts[-1].strftime("%Y-%m-%d") if prior_dts else since_dt
                        failed_codes_since[code] = max(since_dt, new_since)
                        retry_still_pending.add(code)
                        run_warnings.append(
                            f"retry_truncated_tail:{code}:max_raw={max_raw_d}:first_hole={first_hole.strftime('%Y-%m-%d')}"
                        )
                    else:
                        failed_codes_since.pop(code, None)

            new_ts_list = [pd.Timestamp(d) for d in sync_dates if pd.Timestamp(d) > base_ts]
            # Avoid duplicating dates if not truncating
            keep_hist_mask = ~hist_cal.isin(new_ts_list)
            if not keep_hist_mask.all():
                for name in list(panels.keys()):
                    panels[name] = panels[name].loc[keep_hist_mask]
                hist_cal = panels["raw_close"].index

            if new_ts_list:
                new_cal = pd.DatetimeIndex(new_ts_list)
                new_date_to_row = {ts.strftime("%Y-%m-%d"): i for i, ts in enumerate(new_cal)}
                n_new = len(new_cal)
                n_codes = len(all_codes)

                hist_rc = panels["raw_close"].loc[panels["raw_close"].index <= base_ts]
                hist_ac = panels["adj_close"].loc[panels["adj_close"].index <= base_ts]
                hist_fs = panels["float_shares"].loc[panels["float_shares"].index <= base_ts]
                rc_vals = hist_rc.values
                ac_vals = hist_ac.values
                hist_dates_str = hist_rc.index.strftime("%Y-%m-%d").tolist()

                raw_open_new = np.full((n_new, n_codes), np.nan, dtype=np.float32)
                raw_close_new = np.full((n_new, n_codes), np.nan, dtype=np.float32)
                raw_high_new = np.full((n_new, n_codes), np.nan, dtype=np.float32)
                raw_low_new = np.full((n_new, n_codes), np.nan, dtype=np.float32)
                adj_close_new = np.full((n_new, n_codes), np.nan, dtype=np.float32)
                vol_shares_new = np.full((n_new, n_codes), np.nan, dtype=np.float32)
                turn_pct_new = np.full((n_new, n_codes), np.nan, dtype=np.float32)
                amount_yuan_new = np.full((n_new, n_codes), np.nan, dtype=np.float32)
                preclose_new = np.full((n_new, n_codes), np.nan, dtype=np.float32)
                quote_fs_fallback = np.full((n_new, n_codes), np.nan, dtype=np.float32)

                last_hist_fs = hist_fs.iloc[-1].values if len(hist_fs) > 0 else np.full(n_codes, np.nan)

                for code in active_codes:
                    j = code_to_col.get(code)
                    if j is None:
                        continue
                    # Strict I2 guard: never stitch today's adj_close across an unresolved historical hole
                    # in (since, base_ts], otherwise the hole's return is permanently lost from adj_close!
                    if code in retry_still_pending:
                        since_chk = failed_codes_since.get(code)
                        if since_chk:
                            since_chk_ts = pd.Timestamp(since_chk)
                            still_has_hole = any(
                                pd.isna(panels["raw_close"].at[ts, code]) or pd.isna(panels["adj_close"].at[ts, code])
                                for ts in hist_cal
                                if since_chk_ts < ts <= base_ts
                            )
                            if still_has_hole:
                                continue
                    if code in stock_res.failed:
                        failed_codes_since.setdefault(code, prev_official_date)
                        run_warnings.append(f"fetch_failed:{code}:{stock_res.failed[code]}")
                        continue
                    df_raw = stock_res.bars.get(code)
                    if df_raw is None or df_raw.empty:
                        if code not in retry_still_pending:
                            failed_codes_since.pop(code, None)
                        continue

                    # Anchor strictly <= base_ts
                    valid_mask = (
                        np.isfinite(rc_vals[:, j])
                        & (rc_vals[:, j] > 0)
                        & np.isfinite(ac_vals[:, j])
                        & (ac_vals[:, j] > 0)
                    )
                    nz = np.where(valid_mask)[0]
                    if len(nz) > 0:
                        a_i = int(nz[-1])
                        anchor_dt = hist_dates_str[a_i]
                        anchor_rc = float(rc_vals[a_i, j])
                        anchor_ac = float(ac_vals[a_i, j])
                    else:
                        first_new_rows = df_raw[df_raw["date"] > prev_official_date].sort_values("date")
                        if first_new_rows.empty:
                            continue
                        anchor_dt = prev_official_date
                        first_pre = (
                            float(first_new_rows.iloc[0]["preclose"])
                            if "preclose" in first_new_rows.columns and pd.notna(first_new_rows.iloc[0]["preclose"])
                            else np.nan
                        )
                        anchor_rc = (
                            first_pre
                            if (math.isfinite(first_pre) and first_pre > 0)
                            else float(first_new_rows.iloc[0]["close"])
                        )
                        anchor_ac = anchor_rc

                    # I6: anchor overlap sanity check
                    overlap = df_raw[df_raw["date"] == anchor_dt]
                    if not overlap.empty and anchor_rc > 0:
                        prov_px = float(overlap.iloc[0]["close"])
                        if abs(prov_px - anchor_rc) / anchor_rc > ANCHOR_TOLERANCE:
                            failed_codes_since.setdefault(code, prev_official_date)
                            run_warnings.append(
                                f"anchor_mismatch:{code}@{anchor_dt} prov={prov_px:.4f} store={anchor_rc:.4f}"
                            )
                            continue

                    # I3: volume unit guard on new rows (> anchor_dt)
                    new_rows_df = df_raw[df_raw["date"] > anchor_dt]
                    vol_ok, vol_err = validate_volume_post_condition(new_rows_df, code=code)
                    if not vol_ok:
                        failed_codes_since.setdefault(code, prev_official_date)
                        run_warnings.append(f"volume_guard_failed:{vol_err}")
                        continue

                    # I2: exact multiplicative adj_close chain
                    stitched_adj = stitch_adj_close_from_raw(
                        df_raw,
                        anchor_date=anchor_dt,
                        anchor_raw_close=anchor_rc,
                        anchor_adj_close=anchor_ac,
                    )

                    q_info = quote_supp.get(code)
                    kt_map = kline_turn.get(code, {})
                    prev_fs_val = float(last_hist_fs[j]) if np.isfinite(last_hist_fs[j]) and last_hist_fs[j] > 0 else np.nan

                    wrote_any = False
                    for row in new_rows_df.itertuples(index=False):
                        d = str(row.date)
                        r_i = new_date_to_row.get(d)
                        if r_i is None:
                            continue
                        rc_v = float(row.close)
                        ac_v = stitched_adj.get(d)
                        if not (math.isfinite(rc_v) and rc_v > 0) or ac_v is None or not math.isfinite(ac_v):
                            continue

                        vol_v = float(row.volume)
                        amt_v = float(row.amount) if pd.notna(row.amount) else (rc_v * vol_v)

                        # Supplement turn_pct: 1) quote matching date, 2) kline_turn, 3) vol/prev_float_shares
                        tp_v = np.nan
                        if q_info and q_info.get("date") == d:
                            q_tp = q_info.get("turn_pct", np.nan)
                            if q_tp is not None and math.isfinite(float(q_tp)) and float(q_tp) >= 0:
                                tp_v = float(q_tp)
                            q_mv_yi = q_info.get("circ_mv_yi", np.nan)
                            if q_mv_yi is not None and math.isfinite(float(q_mv_yi)) and float(q_mv_yi) > 0:
                                quote_fs_fallback[r_i, j] = np.float32((float(q_mv_yi) * 1e8) / rc_v)
                        if not math.isfinite(tp_v) and d in kt_map:
                            tp_v = float(kt_map[d])
                        if not math.isfinite(tp_v) and math.isfinite(prev_fs_val) and prev_fs_val > 0 and vol_v > 0:
                            tp_v = (vol_v / prev_fs_val) * 100.0

                        pre_v = float(row.preclose) if hasattr(row, "preclose") and pd.notna(row.preclose) else np.nan
                        if math.isfinite(pre_v) and pre_v > 0:
                            preclose_new[r_i, j] = np.float32(pre_v)

                        raw_open_new[r_i, j] = np.float32(row.open)
                        raw_close_new[r_i, j] = np.float32(rc_v)
                        raw_high_new[r_i, j] = np.float32(row.high)
                        raw_low_new[r_i, j] = np.float32(row.low)
                        adj_close_new[r_i, j] = np.float32(ac_v)
                        vol_shares_new[r_i, j] = np.float32(vol_v)
                        turn_pct_new[r_i, j] = np.float32(tp_v) if math.isfinite(tp_v) else np.nan
                        amount_yuan_new[r_i, j] = np.float32(amt_v) if math.isfinite(amt_v) else np.nan
                        wrote_any = True

                    if code not in retry_still_pending:
                        failed_codes_since.pop(code, None)
                    if wrote_any:
                        official_updated_stocks += 1

                df_new_price = {
                    "raw_open": pd.DataFrame(raw_open_new, index=new_cal, columns=all_codes, dtype="float32"),
                    "raw_close": pd.DataFrame(raw_close_new, index=new_cal, columns=all_codes, dtype="float32"),
                    "raw_high": pd.DataFrame(raw_high_new, index=new_cal, columns=all_codes, dtype="float32"),
                    "raw_low": pd.DataFrame(raw_low_new, index=new_cal, columns=all_codes, dtype="float32"),
                    "adj_close": pd.DataFrame(adj_close_new, index=new_cal, columns=all_codes, dtype="float32"),
                    "vol_shares": pd.DataFrame(vol_shares_new, index=new_cal, columns=all_codes, dtype="float32"),
                    "turn_pct": pd.DataFrame(turn_pct_new, index=new_cal, columns=all_codes, dtype="float32"),
                    "amount_yuan": pd.DataFrame(amount_yuan_new, index=new_cal, columns=all_codes, dtype="float32"),
                }
                for name, new_df in df_new_price.items():
                    panels[name] = pd.concat([panels[name], new_df], axis=0).sort_index().astype("float32")

                # 1. Causal float_shares & circ_mv (rolling 10d median on turn_pct >= 0.20, ffill fallback)
                tail_lb = min(len(hist_cal), 20)
                tail_start_ts = hist_cal[-tail_lb] if tail_lb > 0 else new_cal[0]
                rc_tail = panels["raw_close"].loc[tail_start_ts:]
                vol_tail = panels["vol_shares"].loc[tail_start_ts:]
                turn_tail = panels["turn_pct"].loc[tail_start_ts:]

                valid_turn = (turn_tail >= 0.20) & (vol_tail > 0) & (rc_tail > 0)
                fs_raw_tail = (vol_tail / (turn_tail / 100.0)).where(valid_turn)
                fs_med_tail = fs_raw_tail.rolling(10, min_periods=1).median()
                fs_new_raw = fs_med_tail.loc[new_cal]

                # Fill missing float_shares from quote circ_mv_yi fallback if available, then ffill from history
                qfs_df = pd.DataFrame(quote_fs_fallback, index=new_cal, columns=all_codes, dtype="float32")
                fs_new_raw = fs_new_raw.where(fs_new_raw.notna(), qfs_df)

                prev_fs_row = panels["float_shares"].loc[hist_cal[-1]]
                fs_seeded = pd.concat([prev_fs_row.to_frame().T, fs_new_raw], axis=0)
                fs_new = fs_seeded.ffill().iloc[1:].astype("float32")
                fs_new.index = new_cal
                circ_mv_new = (df_new_price["raw_close"] * fs_new).astype("float32")

                panels["float_shares"] = pd.concat([panels["float_shares"], fs_new], axis=0).sort_index().astype("float32")
                panels["circ_mv"] = pd.concat([panels["circ_mv"], circ_mv_new], axis=0).sort_index().astype("float32")

                # 2. Causal is_st (full-market SH60/SH68/SZ00/SZ30/BJ PIT namechange state machine
                #    + Main Board pure-price fallback with single-day exact one-word ±5% activation)
                from cn_data_hub.v2.silver import build_pit_st_panel_from_namechanges

                st_lb = min(len(hist_cal), 45)
                st_tail_start = hist_cal[-st_lb] if st_lb > 0 else new_cal[0]
                ro_st_tail = panels["raw_open"].loc[st_tail_start:]
                rc_st_tail = panels["raw_close"].loc[st_tail_start:]
                rh_st_tail = panels["raw_high"].loc[st_tail_start:]
                rl_st_tail = panels["raw_low"].loc[st_tail_start:]

                st_dir = cdir / "st_snapshots"
                st_sources = [
                    p
                    for p in (
                        st_dir / "namechange.parquet",
                        st_dir / "sh_change_name.parquet",
                        st_dir / "sz_change_name.parquet",
                    )
                    if p.is_file()
                ]
                nc_st_new, nc_covered = build_pit_st_panel_from_namechanges(
                    new_cal,
                    all_codes,
                    st_sources,
                    enable_price_fallback=False,
                    return_covered_codes=True,
                )

                main_cols = [c for c in all_codes if c.startswith(("SH60", "SZ00")) and c not in nc_covered]
                raw_ret_st = rc_st_tail / rc_st_tail.ffill().shift(1) - 1.0
                is_st_micro_tail = pd.DataFrame(False, index=rc_st_tail.index, columns=all_codes)
                if main_cols:
                    r_main = raw_ret_st[main_cols]
                    rc_m = rc_st_tail[main_cols]
                    ro_m = ro_st_tail[main_cols]
                    rh_m = rh_st_tail[main_cols]
                    rl_m = rl_st_tail[main_cols]
                    hit_5_up = (r_main >= 0.047) & (r_main <= 0.053) & ((rh_m - rc_m).abs() <= 1e-4)
                    hit_5_dn = (r_main >= -0.053) & (r_main <= -0.047) & ((rl_m - rc_m).abs() <= 1e-4)
                    st_40d_2 = (hit_5_up | hit_5_dn).rolling(40, min_periods=1).sum() >= 2
                    one_word = (
                        rc_m.notna()
                        & (rc_m > 0)
                        & ro_m.notna()
                        & rh_m.notna()
                        & rl_m.notna()
                        & ((rh_m - rl_m).abs() <= 1e-4)
                        & ((ro_m - rc_m).abs() <= 1e-4)
                    )
                    hit_one_word_5 = one_word & (r_main.abs() >= 0.048) & (r_main.abs() <= 0.052)
                    is_st_micro_tail[main_cols] = (st_40d_2 | hit_one_word_5).fillna(False)
                is_st_micro_new = is_st_micro_tail.loc[new_cal]

                base_st_row = panels["is_st"].loc[hist_cal[-1]].astype(bool)
                is_st_new = pd.DataFrame(False, index=new_cal, columns=all_codes, dtype=bool)
                prev_st = base_st_row.copy()
                covered_list = [c for c in all_codes if c in nc_covered]
                for dt_ts in new_cal:
                    cur_st = prev_st.copy()
                    if covered_list:
                        cur_st.loc[covered_list] = nc_st_new.loc[dt_ts, covered_list]
                    cur_st = cur_st | is_st_micro_new.loc[dt_ts]
                    is_st_new.loc[dt_ts] = cur_st
                    prev_st = cur_st

                # Overlay live exchange names on latest date only when target is current (not historical backfill).
                # Stale cached cn_stock_names.json NEVER overwrites an already-detected is_st=True back to False!
                today_str = now_dt.date().isoformat()
                is_current_live = (target_date is None) or (target_dt >= today_str)
                if is_current_live:
                    for code in all_codes:
                        if code in fresh_stock_names:
                            flagged = is_st_name(fresh_stock_names[code])
                            is_st_new.loc[new_cal[-1], code] = flagged
                            if flagged:
                                st_names_flagged += 1
                        elif code in stock_names and is_st_name(stock_names[code]):
                            is_st_new.loc[new_cal[-1], code] = True
                            st_names_flagged += 1
                panels["is_st"] = pd.concat([panels["is_st"], is_st_new], axis=0).sort_index().astype(bool)

                # 3. Board-aware limit_up / limit_down (ffill for resumption days + exchange preclose guard for splits)
                last_valid_rc = panels["raw_close"].loc[hist_cal].ffill().iloc[-1]
                rc_seed_and_new = pd.concat([last_valid_rc.to_frame().T, df_new_price["raw_close"]], axis=0)
                prev_rc_ffill = rc_seed_and_new.ffill().shift(1).loc[new_cal]
                preclose_df = pd.DataFrame(preclose_new, index=new_cal, columns=all_codes, dtype="float32")
                ref_prev_rc = preclose_df.where(preclose_df.notna() & (preclose_df > 0), prev_rc_ffill)

                rc_new_lim = df_new_price["raw_close"]
                rh_new_lim = df_new_price["raw_high"]
                rl_new_lim = df_new_price["raw_low"]
                st_new_lim = panels["is_st"].loc[new_cal]
                lim_pct = compute_board_limit_pct(new_cal, all_codes, st_new_lim)

                limit_up_new = (
                    ref_prev_rc.notna()
                    & (ref_prev_rc > 0)
                    & (rc_new_lim >= ref_prev_rc * (1.0 + lim_pct - 0.002))
                    & (rh_new_lim <= rc_new_lim + 1e-4)
                ).fillna(False).astype(bool)
                limit_down_new = (
                    ref_prev_rc.notna()
                    & (ref_prev_rc > 0)
                    & (rc_new_lim <= ref_prev_rc * (1.0 - lim_pct + 0.002))
                    & (rl_new_lim >= rc_new_lim - 1e-4)
                ).fillna(False).astype(bool)

                panels["limit_up"] = pd.concat([panels["limit_up"], limit_up_new], axis=0).sort_index().astype(bool)
                panels["limit_down"] = pd.concat([panels["limit_down"], limit_down_new], axis=0).sort_index().astype(bool)

                # 4. listed_days (calendar-day increment; initialize newly listed IPOs from uni.list_date when known)
                last_hist_ts = hist_cal[-1]
                base_ld = panels["listed_days"].loc[last_hist_ts].values.astype(np.int32)
                day_deltas = ((new_cal.values - np.datetime64(last_hist_ts)) / np.timedelta64(1, "D")).astype(np.int32)
                ld_mat = np.maximum(0, base_ld[None, :] + day_deltas[:, None]).astype(np.int32)
                for ipo_c in new_ipo_codes:
                    j_ipo = code_to_col.get(ipo_c)
                    if j_ipo is None:
                        continue
                    info_ipo = uni.get(ipo_c)
                    ld_str = getattr(info_ipo, "list_date", None) if info_ipo is not None else None
                    parsed_ld = pd.to_datetime(ld_str, errors="coerce") if ld_str else pd.NaT
                    if pd.notna(parsed_ld):
                        ld_ts = pd.Timestamp(parsed_ld).tz_localize(None)
                        ld_mat[:, j_ipo] = np.maximum(0, ((new_cal.values - np.datetime64(ld_ts)) / np.timedelta64(1, "D")).astype(np.int32))
                    else:
                        traded_mask = np.isfinite(raw_close_new[:, j_ipo]) & (raw_close_new[:, j_ipo] > 0)
                        if traded_mask.any():
                            first_i = int(np.argmax(traded_mask))
                            first_ts = new_cal[first_i]
                            ld_mat[first_i:, j_ipo] = np.maximum(
                                1,
                                ((new_cal[first_i:].values - np.datetime64(first_ts)) / np.timedelta64(1, "D")).astype(np.int32) + 1,
                            )
                listed_days_new = pd.DataFrame(ld_mat, index=new_cal, columns=all_codes, dtype="int32")
                panels["listed_days"] = pd.concat([panels["listed_days"], listed_days_new], axis=0).sort_index().astype("int32")

                # 5. Strictly causal PIT financials via append-only first_notice_dates ledger
                prev_pit_rows = {
                    k: panels[k].loc[last_hist_ts]
                    for k in ("pit_bps", "pit_roe", "pit_ann_rev", "pit_ann_np", "pit_has_fin", "pit_fin_risk")
                }
                pit_new, _ = _apply_pit_ledger_to_dates(
                    new_cal,
                    all_codes,
                    yjbb_dir,
                    ledger,
                    prev_pit_rows,
                    prev_hist_ts=last_hist_ts,
                )
                for pname in ("pit_bps", "pit_roe", "pit_ann_rev", "pit_ann_np"):
                    panels[pname] = pd.concat([panels[pname], pit_new[pname]], axis=0).sort_index().astype("float32")
                panels["pit_has_fin"] = pd.concat([panels["pit_has_fin"], pit_new["pit_has_fin"]], axis=0).sort_index().astype(bool)
                panels["pit_fin_risk"] = pd.concat([panels["pit_fin_risk"], pit_new["pit_fin_risk"]], axis=0).sort_index().astype(bool)

                appended_dates = [ts.strftime("%Y-%m-%d") for ts in new_cal]

            # ------------------------------------------------------------------
            # Phase B: Atomic Commit under StoreLock (skip full panel rewrite if nothing mutated)
            # ------------------------------------------------------------------
            panels_mutated = bool(new_ts_list) or bool(backfilled_cells) or bool(new_ipo_codes) or truncate_flag
            if panels_mutated:
                meta["commit_in_progress"] = {"started_at": now_dt.isoformat(), "target": official_latest_date}
                hub_io.save_json_atomic(meta_path, meta)

                for name, df in panels.items():
                    out_df = df.astype(PANEL_DTYPES[name])
                    out_df.index.name = orig_idx_names.get(name)
                    out_df.columns.name = orig_col_names.get(name)
                    write_parquet_atomic(out_df, panels_dir / f"{name}.parquet", index=True)

            if bench_bars:
                _merge_benchmarks_append_only(
                    bench_path,
                    bench_bars,
                    base_date=prev_official_date,
                    truncate_after_base=truncate_flag,
                )

            if stock_names:
                hub_io.save_json_atomic(names_path, stock_names)

            # Strict I1 (P0-Q3): always advance official_end_date to committed official_latest_date;
            # individual failed stocks are tracked in failed_codes_since for localized cell backfill.
            patched_dates = {d for d in patched_dates if d > official_latest_date}
            prev_official_date = official_latest_date

            final_panel_end = (
                panels["raw_close"].index[-1].strftime("%Y-%m-%d")
                if len(panels["raw_close"].index) > 0
                else prev_official_date
            )
            patched_dates = {d for d in patched_dates if d <= final_panel_end}

            meta.pop("commit_in_progress", None)
            meta["official_end_date"] = prev_official_date
            meta["patched_dates"] = sorted(patched_dates)
            meta["failed_codes"] = sorted(failed_codes_since.keys())
            meta["failed_codes_since"] = dict(sorted(failed_codes_since.items()))
            meta["last_names_refresh"] = official_latest_date
            meta["pipeline"] = "cn_data_hub.micro_panels"
            meta["hub_version"] = HUB_VERSION
            meta["providers"] = providers_list
            meta["sources_used"] = sorted(sources_used)
            all_warns = run_warnings + hub_chain.warnings[chain_warn_start:]
            meta["warnings"] = all_warns[:MAX_META_WARNINGS]
            hub_io.save_json_atomic(meta_path, meta)
        elif evicted_any_failed:
            meta["failed_codes"] = sorted(failed_codes_since.keys())
            meta["failed_codes_since"] = dict(sorted(failed_codes_since.items()))
            hub_io.save_json_atomic(meta_path, meta)

        # ------------------------------------------------------------------
        # Phase C: Optional same-day post-close snapshot patch (>= 15:00)
        # ------------------------------------------------------------------
        snapshot_patched = False
        snapshot_patched_stocks = 0
        if allow_snapshot_patch and target_dt > prev_official_date:
            try:
                snaps = hub_chain.snapshots(list(BENCHMARKS) + active_codes)
            except Exception as exc:
                snaps = {}
                run_warnings.append(f"snapshot_fetch_failed:{type(exc).__name__}")

            if snaps:
                idx_snap = snaps.get("SH000300")
                idx_ok = (
                    idx_snap is not None
                    and idx_snap.date == target_dt
                    and idx_snap.is_post_close
                    and idx_snap.volume > 0
                )
                if idx_ok:
                    today_snaps = {
                        c: s
                        for c, s in snaps.items()
                        if c in active_set
                        and s.date == target_dt
                        and s.is_post_close
                        and s.close > 0
                        and s.volume > 0
                        and s.preclose > 0
                    }
                    min_req = max(1, min(20, len(active_codes) // 2))
                    if len(today_snaps) >= min_req:
                        last_written_ts = panels["raw_close"].index[-1]
                        prev_rc_row = panels["raw_close"].loc[last_written_ts]
                        checked = matched = 0
                        for c in active_codes:
                            if c not in today_snaps:
                                continue
                            prev_px = float(prev_rc_row.get(c, np.nan))
                            if not (math.isfinite(prev_px) and prev_px > 0):
                                continue
                            checked += 1
                            if abs(today_snaps[c].preclose - prev_px) / prev_px <= CONTINUITY_TOLERANCE:
                                matched += 1
                            if checked >= 10:
                                break
                        if checked > 0 and matched >= max(1, (checked + 1) // 2):
                            snap_ts = pd.Timestamp(target_dt)
                            if snap_ts > last_written_ts:
                                snap_cal = pd.DatetimeIndex([snap_ts])
                                n_codes = len(all_codes)
                                ro_s = np.full((1, n_codes), np.nan, dtype=np.float32)
                                rc_s = np.full((1, n_codes), np.nan, dtype=np.float32)
                                rh_s = np.full((1, n_codes), np.nan, dtype=np.float32)
                                rl_s = np.full((1, n_codes), np.nan, dtype=np.float32)
                                ac_s = np.full((1, n_codes), np.nan, dtype=np.float32)
                                vs_s = np.full((1, n_codes), np.nan, dtype=np.float32)
                                tp_s = np.full((1, n_codes), np.nan, dtype=np.float32)
                                ay_s = np.full((1, n_codes), np.nan, dtype=np.float32)

                                prev_ac_row = panels["adj_close"].loc[last_written_ts]
                                prev_fs_row = panels["float_shares"].loc[last_written_ts]
                                for c, s in today_snaps.items():
                                    j = code_to_col.get(c)
                                    if j is None:
                                        continue
                                    bar_df = _snapshot_to_raw_df(s)
                                    ok_v, _ = validate_volume_post_condition(bar_df, code=c)
                                    if not ok_v:
                                        continue
                                    p_rc = float(prev_rc_row.iloc[j])
                                    p_ac = float(prev_ac_row.iloc[j])
                                    if not (math.isfinite(p_rc) and p_rc > 0 and math.isfinite(p_ac) and p_ac > 0):
                                        continue
                                    stitched = stitch_adj_close_from_raw(
                                        bar_df,
                                        anchor_date=last_written_ts.strftime("%Y-%m-%d"),
                                        anchor_raw_close=p_rc,
                                        anchor_adj_close=p_ac,
                                    )
                                    if target_dt not in stitched:
                                        continue
                                    ro_s[0, j] = np.float32(s.open)
                                    rc_s[0, j] = np.float32(s.close)
                                    rh_s[0, j] = np.float32(s.high)
                                    rl_s[0, j] = np.float32(s.low)
                                    ac_s[0, j] = np.float32(stitched[target_dt])
                                    vs_s[0, j] = np.float32(s.volume)
                                    ay_s[0, j] = np.float32(s.amount)
                                    pfs = float(prev_fs_row.iloc[j])
                                    if math.isfinite(pfs) and pfs > 0:
                                        tp_s[0, j] = np.float32((s.volume / pfs) * 100.0)
                                    if s.name:
                                        stock_names[c] = s.name
                                    snapshot_patched_stocks += 1

                                if snapshot_patched_stocks > 0:
                                    snap_price = {
                                        "raw_open": pd.DataFrame(ro_s, index=snap_cal, columns=all_codes, dtype="float32"),
                                        "raw_close": pd.DataFrame(rc_s, index=snap_cal, columns=all_codes, dtype="float32"),
                                        "raw_high": pd.DataFrame(rh_s, index=snap_cal, columns=all_codes, dtype="float32"),
                                        "raw_low": pd.DataFrame(rl_s, index=snap_cal, columns=all_codes, dtype="float32"),
                                        "adj_close": pd.DataFrame(ac_s, index=snap_cal, columns=all_codes, dtype="float32"),
                                        "vol_shares": pd.DataFrame(vs_s, index=snap_cal, columns=all_codes, dtype="float32"),
                                        "turn_pct": pd.DataFrame(tp_s, index=snap_cal, columns=all_codes, dtype="float32"),
                                        "amount_yuan": pd.DataFrame(ay_s, index=snap_cal, columns=all_codes, dtype="float32"),
                                    }
                                    for name, sdf in snap_price.items():
                                        panels[name] = pd.concat([panels[name], sdf], axis=0).sort_index().astype("float32")
                                    fs_s = pd.DataFrame([prev_fs_row.values], index=snap_cal, columns=all_codes, dtype="float32")
                                    panels["float_shares"] = pd.concat([panels["float_shares"], fs_s], axis=0).sort_index().astype("float32")
                                    panels["circ_mv"] = pd.concat(
                                        [panels["circ_mv"], (snap_price["raw_close"] * fs_s).astype("float32")], axis=0
                                    ).sort_index().astype("float32")

                                    st_row = panels["is_st"].loc[last_written_ts].copy()
                                    for c, s in today_snaps.items():
                                        if s.name:
                                            st_row[c] = is_st_name(s.name)
                                    st_s = pd.DataFrame([st_row.values], index=snap_cal, columns=all_codes, dtype=bool)
                                    panels["is_st"] = pd.concat([panels["is_st"], st_s], axis=0).sort_index().astype(bool)

                                    lim_p = compute_board_limit_pct(snap_cal, all_codes, panels["is_st"].loc[snap_cal])
                                    last_valid_rc_s = panels["raw_close"].loc[:last_written_ts].ffill().iloc[-1]
                                    pre_snap = pd.Series(
                                        [
                                            float(today_snaps[c].preclose)
                                            if c in today_snaps and math.isfinite(float(today_snaps[c].preclose)) and float(today_snaps[c].preclose) > 0
                                            else np.nan
                                            for c in all_codes
                                        ],
                                        index=all_codes,
                                        dtype="float32",
                                    )
                                    ref_rc_s = pd.DataFrame(
                                        [pre_snap.where(pre_snap.notna(), last_valid_rc_s).values],
                                        index=snap_cal,
                                        columns=all_codes,
                                        dtype="float32",
                                    )
                                    rc_snap = panels["raw_close"].loc[snap_cal]
                                    rh_snap = panels["raw_high"].loc[snap_cal]
                                    rl_snap = panels["raw_low"].loc[snap_cal]
                                    lu_s = (ref_rc_s.notna() & (ref_rc_s > 0) & (rc_snap >= ref_rc_s * (1.0 + lim_p - 0.002)) & (rh_snap <= rc_snap + 1e-4)).fillna(False).astype(bool)
                                    ld_s = (ref_rc_s.notna() & (ref_rc_s > 0) & (rc_snap <= ref_rc_s * (1.0 - lim_p + 0.002)) & (rl_snap >= rc_snap - 1e-4)).fillna(False).astype(bool)
                                    panels["limit_up"] = pd.concat([panels["limit_up"], lu_s], axis=0).sort_index().astype(bool)
                                    panels["limit_down"] = pd.concat([panels["limit_down"], ld_s], axis=0).sort_index().astype(bool)

                                    delta_d = int((snap_ts - last_written_ts).days)
                                    ld_vals = np.maximum(0, panels["listed_days"].loc[last_written_ts].values.astype(np.int32) + delta_d)
                                    panels["listed_days"] = pd.concat(
                                        [panels["listed_days"], pd.DataFrame([ld_vals], index=snap_cal, columns=all_codes, dtype="int32")], axis=0
                                    ).sort_index().astype("int32")

                                    prev_pit_rows = {
                                        k: panels[k].loc[last_written_ts]
                                        for k in ("pit_bps", "pit_roe", "pit_ann_rev", "pit_ann_np", "pit_has_fin", "pit_fin_risk")
                                    }
                                    pit_s, _ = _apply_pit_ledger_to_dates(snap_cal, all_codes, yjbb_dir, ledger, prev_pit_rows)
                                    for pname in ("pit_bps", "pit_roe", "pit_ann_rev", "pit_ann_np"):
                                        panels[pname] = pd.concat([panels[pname], pit_s[pname]], axis=0).sort_index().astype("float32")
                                    panels["pit_has_fin"] = pd.concat([panels["pit_has_fin"], pit_s["pit_has_fin"]], axis=0).sort_index().astype(bool)
                                    panels["pit_fin_risk"] = pd.concat([panels["pit_fin_risk"], pit_s["pit_fin_risk"]], axis=0).sort_index().astype(bool)

                                    for name, df in panels.items():
                                        out_df = df.astype(PANEL_DTYPES[name])
                                        out_df.index.name = orig_idx_names.get(name)
                                        out_df.columns.name = orig_col_names.get(name)
                                        write_parquet_atomic(out_df, panels_dir / f"{name}.parquet", index=True)

                                    # Patch benchmarks if available
                                    bench_snap_bars = {
                                        bc: _snapshot_to_raw_df(snaps[bc])
                                        for bc in BENCHMARKS
                                        if bc in snaps and snaps[bc].date == target_dt and snaps[bc].is_post_close and snaps[bc].close > 0
                                    }
                                    if bench_snap_bars:
                                        _merge_benchmarks_append_only(bench_path, bench_snap_bars, base_date=last_written_ts.strftime("%Y-%m-%d"))

                                    patched_dates.add(target_dt)
                                    appended_dates.append(target_dt)
                                    snapshot_patched = True
                                    meta["patched_dates"] = sorted(patched_dates)
                                    hub_io.save_json_atomic(meta_path, meta)

        # Persist meta if yjbb auto-refresh updated last_yjbb_refresh even when no official bar sync ran
        if refresh_qs and not need_official_sync and meta.get("last_yjbb_refresh") == asof_yjbb:
            hub_io.save_json_atomic(meta_path, meta)

        # ------------------------------------------------------------------
        # Phase D: Sync SmallCap V2 exec_aux_panels (strictly append-only)
        # ------------------------------------------------------------------
        exec_aux_appended: list[str] = []
        if v2dir is not None:
            exec_aux_appended = _update_exec_aux_panels(
                v2dir,
                panels,
                yjbb_dir=yjbb_dir,
                ledger=ledger,
                base_ts=pre_commit_base_ts,
                truncate_after_base=pre_commit_truncate,
                backfilled_cells=backfilled_cells,
            )

        final_end = panels["raw_close"].index[-1].strftime("%Y-%m-%d")
        return {
            "pipeline": "cn_data_hub.micro_panels",
            "hub_version": HUB_VERSION,
            "target_date": target_dt,
            "official_end_date": prev_official_date,
            "final_end_date": final_end,
            "latest_date": final_end,
            "appended_dates": appended_dates,
            "exec_aux_appended_dates": exec_aux_appended,
            "official_updated_stocks": official_updated_stocks,
            "new_ipo_codes": new_ipo_codes,
            "backfilled_codes": sorted(backfilled_cells.keys()),
            "snapshot_patched": snapshot_patched,
            "snapshot_patched_stocks": snapshot_patched_stocks,
            "patched_dates": sorted(patched_dates),
            "failed_codes": sorted(failed_codes_since.keys()),
            "failed_codes_since": dict(sorted(failed_codes_since.items())),
            "st_names_flagged": st_names_flagged,
            "ledger_rows": int(len(ledger)),
            "yjbb_refreshed_quarters": list(refresh_qs),
            "providers": providers_list,
            "sources_used": sorted(sources_used),
            "warnings": (run_warnings + hub_chain.warnings[chain_warn_start:])[:MAX_META_WARNINGS],
            "elapsed_sec": round(time.time() - t0, 2),
        }


# ---------------------------------------------------------------------------
# Safe Shadow / Sandbox Verification (never mutates production cache!)
# ---------------------------------------------------------------------------
def shadow_verify_micro_panels(
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    v2_cache_dir: Path | str | None = DEFAULT_V2_CACHE_DIR,
    *,
    rewind_days: int = 3,
    lookback_days: int = 80,
    chain: ProviderChain | None = None,
    max_stocks: int | None = None,
    keep_sandbox: bool = False,
    turnover_fetcher: Callable[[Sequence[str], str, str], dict[str, dict[str, float]]] | None = None,
    quote_supplement_fetcher: Callable[[Sequence[str]], dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Copy a compact slice of real panels to a temp sandbox, rewind ``rewind_days``,
    replay ``update_micro_panels``, and verify I1 history invariance & price/volume/limit parity.

    NEVER writes to or modifies ``cache_dir`` or ``v2_cache_dir``.
    """
    src_cache = Path(cache_dir).expanduser()
    src_panels_dir = src_cache / "panels"
    src_v2 = Path(v2_cache_dir).expanduser() if v2_cache_dir is not None else None

    if not (src_panels_dir / "raw_close.parquet").is_file():
        raise FileNotFoundError(f"Missing panels in {src_panels_dir}")

    sandbox_root = Path(tempfile.mkdtemp(prefix="cn_data_hub_micro_shadow_"))
    sb_cache = sandbox_root / "small_cap_cache"
    sb_panels = sb_cache / "panels"
    sb_panels.mkdir(parents=True, exist_ok=True)
    sb_v2 = (sandbox_root / "small_cap_v2_cache") if src_v2 is not None else None

    try:
        # Read reference slice from production (strictly read-only)
        rc_full = pd.read_parquet(src_panels_dir / "raw_close.parquet")
        if len(rc_full) <= rewind_days + 5:
            raise ValueError(f"Not enough rows ({len(rc_full)}) to rewind {rewind_days} days")

        slice_len = min(len(rc_full), max(lookback_days, rewind_days + 30))
        ref_cal = rc_full.index[-slice_len:]
        rewind_cal = ref_cal[:-rewind_days]
        replay_cal = ref_cal[-rewind_days:]
        anchor_ts = rewind_cal[-1]
        anchor_str = anchor_ts.strftime("%Y-%m-%d")
        orig_end_str = ref_cal[-1].strftime("%Y-%m-%d")

        all_cols = list(rc_full.columns)
        if max_stocks is not None and max_stocks > 0:
            # Pick most liquid active stocks for fast targeted shadow test
            amt_full = pd.read_parquet(src_panels_dir / "amount_yuan.parquet").loc[rewind_cal]
            active_cols = amt_full.columns[(amt_full > 0).any(axis=0)].tolist()[:max_stocks]
            use_cols = active_cols if active_cols else all_cols[:max_stocks]
        else:
            use_cols = all_cols

        ref_panels: dict[str, pd.DataFrame] = {}
        hist_snapshots: dict[str, pd.DataFrame] = {}
        for name in PANEL_DTYPES:
            df = pd.read_parquet(src_panels_dir / f"{name}.parquet")
            ref_slice = df.loc[ref_cal, use_cols]
            ref_panels[name] = ref_slice
            rewound = ref_slice.loc[rewind_cal].copy()
            hist_snapshots[name] = rewound.copy()
            write_parquet_atomic(rewound, sb_panels / f"{name}.parquet", index=True)

        # Copy rewound benchmarks
        src_bench = src_cache / "benchmarks.parquet"
        if src_bench.is_file():
            bdf = pd.read_parquet(src_bench)
            bdf["date"] = bdf["date"].astype(str).str.slice(0, 10)
            bdf_rewound = bdf[(bdf["date"] >= ref_cal[0].strftime("%Y-%m-%d")) & (bdf["date"] <= anchor_str)]
            write_parquet_atomic(bdf_rewound, sb_cache / "benchmarks.parquet", index=False)

        # Copy latest 4 yjbb quarters if present
        src_yjbb = src_cache / "yjbb"
        if src_yjbb.is_dir():
            sb_yjbb = sb_cache / "yjbb"
            sb_yjbb.mkdir(parents=True, exist_ok=True)
            for yp in sorted(src_yjbb.glob("*.parquet"))[-4:]:
                if yp.name != FIRST_NOTICE_LEDGER_FILENAME:
                    shutil.copy2(yp, sb_yjbb / yp.name)

        # Copy rewound exec_aux_panels if present
        ref_aux: dict[str, pd.DataFrame] = {}
        hist_aux_snapshots: dict[str, pd.DataFrame] = {}
        if sb_v2 is not None and src_v2 is not None and (src_v2 / "exec_aux_panels").is_dir():
            sb_aux_dir = sb_v2 / "exec_aux_panels"
            sb_aux_dir.mkdir(parents=True, exist_ok=True)
            for name in EXEC_AUX_DTYPES:
                ap = src_v2 / "exec_aux_panels" / f"{name}.parquet"
                if ap.is_file():
                    adf = pd.read_parquet(ap)
                    common_ref = ref_cal.intersection(adf.index)
                    common_rew = rewind_cal.intersection(adf.index)
                    if len(common_rew) > 0:
                        ref_aux[name] = adf.loc[common_ref, use_cols]
                        rew_a = adf.loc[common_rew, use_cols].copy()
                        hist_aux_snapshots[name] = rew_a.copy()
                        write_parquet_atomic(rew_a, sb_aux_dir / f"{name}.parquet", index=True)

        # Seed sandbox meta cleanly at anchor_str
        hub_io.save_json_atomic(
            sb_cache / META_FILENAME,
            {"official_end_date": anchor_str, "patched_dates": [], "failed_codes": []},
        )

        # Replay update_micro_panels on the sandbox!
        run_res = update_micro_panels(
            target_date=orig_end_str,
            cache_dir=sb_cache,
            v2_cache_dir=sb_v2,
            chain=chain,
            refresh_yjbb=False,
            allow_snapshot_patch=False,
            turnover_fetcher=turnover_fetcher,
            quote_supplement_fetcher=quote_supplement_fetcher,
        )

        # Verify I1 bit-for-bit history preservation <= anchor_ts
        i1_mismatches: list[str] = []
        new_panels: dict[str, pd.DataFrame] = {}
        for name in PANEL_DTYPES:
            ndf = pd.read_parquet(sb_panels / f"{name}.parquet")
            new_panels[name] = ndf
            old_h = hist_snapshots[name]
            new_h = ndf.loc[old_h.index]
            if not old_h.equals(new_h):
                i1_mismatches.append(f"panels/{name}")

        if sb_v2 is not None and hist_aux_snapshots:
            for name, old_a in hist_aux_snapshots.items():
                new_a = pd.read_parquet(sb_v2 / "exec_aux_panels" / f"{name}.parquet").loc[old_a.index]
                if not old_a.equals(new_a):
                    i1_mismatches.append(f"exec_aux_panels/{name}")

        # Verify price / adj_close / volume / limit parity on replayed dates
        replayed_in_panel = replay_cal.intersection(new_panels["raw_close"].index)
        close_max_rel = 0.0
        adj_max_rel = 0.0
        vol_match_rate = 1.0
        limit_up_match_rate = 1.0
        limit_down_match_rate = 1.0
        compared_cells = 0

        if len(replayed_in_panel) > 0:
            r_rc = ref_panels["raw_close"].loc[replayed_in_panel].to_numpy(dtype=np.float64)
            n_rc = new_panels["raw_close"].loc[replayed_in_panel].to_numpy(dtype=np.float64)
            both_rc = np.isfinite(r_rc) & np.isfinite(n_rc) & (r_rc > 0)
            compared_cells = int(both_rc.sum())
            if compared_cells > 0:
                rel_c = np.abs(n_rc[both_rc] - r_rc[both_rc]) / r_rc[both_rc]
                close_max_rel = float(np.max(rel_c))

            r_ac = ref_panels["adj_close"].loc[replayed_in_panel].to_numpy(dtype=np.float64)
            n_ac = new_panels["adj_close"].loc[replayed_in_panel].to_numpy(dtype=np.float64)
            both_ac = np.isfinite(r_ac) & np.isfinite(n_ac) & (r_ac > 0)
            if both_ac.any():
                adj_max_rel = float(np.max(np.abs(n_ac[both_ac] - r_ac[both_ac]) / r_ac[both_ac]))

            r_vol = ref_panels["vol_shares"].loc[replayed_in_panel].to_numpy(dtype=np.float64)
            n_vol = new_panels["vol_shares"].loc[replayed_in_panel].to_numpy(dtype=np.float64)
            both_v = np.isfinite(r_vol) & np.isfinite(n_vol) & (r_vol > 0)
            if both_v.any():
                rel_v = np.abs(n_vol[both_v] - r_vol[both_v]) / r_vol[both_v]
                vol_match_rate = float(np.mean(rel_v <= 0.01))

            r_lu = ref_panels["limit_up"].loc[replayed_in_panel].to_numpy(dtype=bool)
            n_lu = new_panels["limit_up"].loc[replayed_in_panel].to_numpy(dtype=bool)
            limit_up_match_rate = float(np.mean(r_lu == n_lu))

            r_ld = ref_panels["limit_down"].loc[replayed_in_panel].to_numpy(dtype=bool)
            n_ld = new_panels["limit_down"].loc[replayed_in_panel].to_numpy(dtype=bool)
            limit_down_match_rate = float(np.mean(r_ld == n_ld))

        # Check exec_aux_panels parity on common replayed dates
        exec_aux_parity: dict[str, Any] = {}
        if sb_v2 is not None and ref_aux:
            for name, r_adf in ref_aux.items():
                n_adf = pd.read_parquet(sb_v2 / "exec_aux_panels" / f"{name}.parquet")
                common_d = replay_cal.intersection(r_adf.index).intersection(n_adf.index)
                if len(common_d) == 0:
                    continue
                rv = r_adf.loc[common_d].to_numpy()
                nv = n_adf.loc[common_d].to_numpy()
                if name == "adj_open":
                    m = np.isfinite(rv) & np.isfinite(nv) & (rv > 0)
                    exec_aux_parity[name] = {
                        "max_rel_diff": float(np.max(np.abs(nv[m] - rv[m]) / rv[m])) if m.any() else 0.0,
                        "cells": int(m.sum()),
                    }
                else:
                    exec_aux_parity[name] = {
                        "match_rate": float(np.mean(rv == nv)),
                        "cells": int(rv.size),
                    }

        passed = (
            len(i1_mismatches) == 0
            and len(replayed_in_panel) == len(replay_cal)
            and compared_cells > 0
            and close_max_rel <= 1e-3
            and adj_max_rel <= 5e-3
            and vol_match_rate >= 0.99
            and limit_up_match_rate >= 0.995
            and limit_down_match_rate >= 0.995
        )

        return {
            "passed": passed,
            "rewind_anchor": anchor_str,
            "target_end": orig_end_str,
            "replayed_dates": [ts.strftime("%Y-%m-%d") for ts in replayed_in_panel],
            "stocks_checked": len(use_cols),
            "compared_cells": compared_cells,
            "i1_history_exact": len(i1_mismatches) == 0,
            "i1_mismatches": i1_mismatches,
            "close_max_rel_diff": round(close_max_rel, 6),
            "adj_close_max_rel_diff": round(adj_max_rel, 6),
            "volume_match_rate": round(vol_match_rate, 6),
            "limit_up_match_rate": round(limit_up_match_rate, 6),
            "limit_down_match_rate": round(limit_down_match_rate, 6),
            "exec_aux_parity": exec_aux_parity,
            "run_result": run_res,
            "sandbox_dir": str(sandbox_root) if keep_sandbox else None,
        }
    finally:
        if not keep_sandbox:
            shutil.rmtree(sandbox_root, ignore_errors=True)
