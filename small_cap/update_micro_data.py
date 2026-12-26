"""Incremental daily updater for Qlib Small/Micro-Cap (`small_cap_cache`) panels & OOS predictions.

Safely updates ONLY `small_cap_cache/panels/*.parquet`, `small_cap_cache/benchmarks.parquet`,
`cn_stock_names.json`, and `~/.qlib/models/rolling_small_cap/pred_lgb_{5d,10d}.parquet`
(never mutating non-STAR `cn_data_full` `.day.bin` files).

Key design guarantees:
  1. Trading dates derived strictly from `sh000300` benchmark bars (not `cn_data_full/calendars/day.txt`).
  2. Fast concurrent Tencent `newfqkline/get` (`ThreadPoolExecutor(16-24)`) for multi-day gaps with:
       - `SH68*` 100x share-vs-lot volume auto-guard.
       - Exact multiplicative ex-dividend/split `adj_close` continuity using corporate-action
         ex-rights reference price (`row[6]` `FHcontent`/`fh_sh`), `qfq` fallback for unannotated
         or unparseable splits, and `pre_close` on same-day `qt.gtimg.cn` patches.
         (Note: Tencent `hfq` adds cumulative cash dividends as a constant additive offset and
         would distort daily returns by 10%-36% if ratio-stitched directly!)
  3. Optional same-day post-close Tencent `qt.gtimg.cn` fast patch (`>=15:00` strict timestamp
     guard rejecting missing/non-numeric/`<12`-digit values) tracked in `patched_dates` and
     cleanly overwritten once official bars arrive.
  4. Causal panel derivations matching `build_dataset.py` exactly:
       - `float_shares` & `circ_mv` (rolling 10d median on `turn_pct >= 0.20`, ffilled)
       - Suspended days preserved as `NaN` (never shifted or dropped)
       - Board-aware `limit_up` / `limit_down` (±10% Main, ±20% ChiNext/STAR, ±5% Main ST)
       - Live ST/delisting-risk fix: refreshes `cn_stock_names.json` from Tencent `qt.gtimg.cn`
         (with AkShare fallback) and marks `"ST" in name.upper() or "退" in name` as `is_st=True`
         on all appended dates (fixing SH60 & SH68 ST leakage).
       - `listed_days` calendar-day increment and PIT financial ffill (with statutory cutoff check).
  5. Reliability & atomicity:
       - All parquet & JSON writes are atomic (`.tmp.<pid>` + `os.replace`).
       - Tracks `official_end_date`, `patched_dates`, `failed_codes` in `.micro_updater_meta.json`.
       - Never advances `official_end_date` or clears `patched_dates` if any active stock failed.
  6. Causal OOS prediction extension:
       - Appends strictly causal predictions for dates `> last_pred_date` (or refreshed patched dates)
         to `~/.qlib/models/rolling_small_cap/pred_lgb_{5d,10d}.parquet` using production
         `~/.qlib/models/micro_picker/lgb_micro_{5d,10d}.txt`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import requests

QLIB_DIR = Path("~/.qlib/qlib_data/cn_data_full").expanduser()
DEFAULT_CACHE_DIR = QLIB_DIR / "small_cap_cache"
DEFAULT_MODELS_DIR = Path("~/.qlib/models/micro_picker").expanduser()
DEFAULT_ROLLING_DIR = Path("~/.qlib/models/rolling_small_cap").expanduser()

META_FILENAME = ".micro_updater_meta.json"
NAMES_FILENAME = "cn_stock_names.json"

TX_KLINE_URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
TX_QUOTE_URL = "https://qt.gtimg.cn/q="

BENCHMARKS: tuple[tuple[str, str], ...] = (
    ("SH000300", "sh000300"),
    ("SH000852", "sh000852"),
    ("SZ399303", "sz399303"),
)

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

ACTIVE_LOOKBACK_TRADING_DAYS = 120
ST_REFRESH_INTERVAL_DAYS = 7
MAX_FAILURE_ABORT_RATIO = 0.50

_CASH_DIV_RE = re.compile(r"10派\s*([0-9]+(?:\.[0-9]+)?)")
_BONUS_SONG_RE = re.compile(r"10送\s*([0-9]+(?:\.[0-9]+)?)")
_BONUS_ZHUAN_RE = re.compile(r"10转\s*([0-9]+(?:\.[0-9]+)?)")
_RIGHTS_SH_RE = re.compile(r"10配\s*([0-9]+(?:\.[0-9]+)?)")
_RIGHTS_PX_RE = re.compile(r"配股价\s*([0-9]+(?:\.[0-9]+)?)")

_thread_local = threading.local()


def _get_session() -> requests.Session:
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


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_parquet_atomic(df: pd.DataFrame, path: Path, *, index: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    df.to_parquet(tmp, index=index)
    os.replace(tmp, path)


def _load_meta(cache_dir: Path) -> dict[str, Any]:
    path = cache_dir / META_FILENAME
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def _save_meta(cache_dir: Path, meta: dict[str, Any]) -> None:
    _write_text_atomic(cache_dir / META_FILENAME, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")


def qlib_to_tx_code(qcode: str) -> str:
    return qcode.strip().lower()


def is_st_name(name: str | None) -> bool:
    if not name:
        return False
    s = str(name).strip()
    return ("ST" in s.upper()) or ("退" in s)


def _is_post_close_timestamp(ts: str | None) -> bool:
    """Return True iff Tencent quote timestamp `YYYYMMDDHHMMSS` is numeric, >=12 digits, and >=15:00."""
    s = (str(ts) if ts is not None else "").strip()
    if not s or not s.isdigit() or len(s) < 12:
        return False
    hhmm = int(s[8:12])
    return hhmm >= 1500


def normalize_vol_shares(qcode: str, raw_vol: float, close: float, amount_yuan: float) -> float:
    """Convert Tencent volume to shares, auto-guarding SH68* (shares) vs Main/ChiNext (100-share lots)."""
    if not (math.isfinite(raw_vol) and raw_vol > 0):
        return 0.0
    code_up = qcode.strip().upper()
    if code_up.startswith(("SH000", "SZ399")):
        return raw_vol * 100.0
    if math.isfinite(close) and close > 0 and math.isfinite(amount_yuan) and amount_yuan > 0:
        ratio = (amount_yuan / raw_vol) / close
        return raw_vol * 100.0 if ratio > 20.0 else raw_vol
    if code_up.startswith("SH68"):
        return raw_vol
    return raw_vol * 100.0


def parse_tx_corp_action(corp_meta: Any) -> dict[str, float] | None:
    """Parse Tencent kline row[6] corporate-action dict into per-share div/bonus/rights terms."""
    if not isinstance(corp_meta, dict) or not corp_meta:
        return None
    content = str(corp_meta.get("FHcontent") or "").strip()
    fh_sh_raw = corp_meta.get("fh_sh")

    div_per_10 = 0.0
    m_div = _CASH_DIV_RE.search(content)
    if m_div:
        div_per_10 = float(m_div.group(1))
    elif fh_sh_raw not in (None, ""):
        try:
            div_per_10 = float(fh_sh_raw)
        except (TypeError, ValueError):
            div_per_10 = 0.0

    song_per_10 = float(m.group(1)) if (m := _BONUS_SONG_RE.search(content)) else 0.0
    zhuan_per_10 = float(m.group(1)) if (m := _BONUS_ZHUAN_RE.search(content)) else 0.0
    rights_per_10 = float(m.group(1)) if (m := _RIGHTS_SH_RE.search(content)) else 0.0
    rights_px = float(m.group(1)) if (m := _RIGHTS_PX_RE.search(content)) else 0.0

    if div_per_10 == 0.0 and song_per_10 == 0.0 and zhuan_per_10 == 0.0 and rights_per_10 == 0.0:
        return None
    if rights_per_10 > 0.0 and rights_px <= 0.0:
        return None

    return {
        "div_per_share": div_per_10 / 10.0,
        "bonus_per_share": (song_per_10 + zhuan_per_10) / 10.0,
        "rights_per_share": rights_per_10 / 10.0,
        "rights_price": rights_px,
    }


def compute_ex_rights_pre_close(prev_raw_close: float, action: dict[str, float]) -> float | None:
    """Compute A-share exchange ex-dividend / ex-rights reference close price."""
    if not (math.isfinite(prev_raw_close) and prev_raw_close > 0):
        return None
    div_ps = float(action.get("div_per_share", 0.0))
    bonus_ps = float(action.get("bonus_per_share", 0.0))
    rights_ps = float(action.get("rights_per_share", 0.0))
    rights_px = float(action.get("rights_price", 0.0))
    denom = 1.0 + bonus_ps + rights_ps
    if denom <= 0:
        return None
    pre_ex = (prev_raw_close - div_ps + rights_px * rights_ps) / denom
    if not (math.isfinite(pre_ex) and pre_ex > 0):
        return None
    return pre_ex


def stitch_adj_close_bars(
    bars: list[dict[str, Any]],
    *,
    anchor_date: str,
    anchor_raw_close: float,
    anchor_adj_close: float,
    qfq_closes: dict[str, float] | None = None,
    hfq_closes: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute exact multiplicative post-adjusted close series stitched onto `anchor_adj_close`.

    Supports:
      - Normal days: `adj[t] = adj[t-1] * (raw[t] / raw[t-1])` (exact, zero additive drift).
      - Tencent `qt.gtimg.cn` snapshots with `pre_close`: `adj[t] = adj[t-1] * (raw[t] / pre_close)`
        whenever `pre_close` differs from `raw[t-1]` by > 1e-4.
      - Ex-dividend / bonus / split dates (`corp_meta` on `row[6]`): exact A-share ex-rights
        reference price `pre_ex`, with `qfq` (or multiplicative `hfq`) ratio fallback.
    """
    if not bars or not (math.isfinite(anchor_adj_close) and anchor_adj_close > 0):
        return {}

    ordered = sorted(
        (b for b in bars if str(b.get("date", "")) > anchor_date),
        key=lambda x: str(x["date"]),
    )
    if not ordered:
        return {}

    cur_adj = float(anchor_adj_close)
    prev_raw = float(anchor_raw_close) if (math.isfinite(anchor_raw_close) and anchor_raw_close > 0) else np.nan
    prev_date = anchor_date
    out: dict[str, float] = {}

    for b in ordered:
        d = str(b["date"])
        rc = float(b["raw_close"])
        if not (math.isfinite(rc) and rc > 0):
            continue

        day_mult: float | None = None
        pre_close_val = b.get("pre_close")
        corp_meta = b.get("corp_meta")
        has_corp_meta = isinstance(corp_meta, dict) and bool(corp_meta) and (
            not corp_meta.get("cqr") or str(corp_meta.get("cqr")) == d
        )

        # 1. Explicit exchange pre_close (e.g., Tencent qt.gtimg.cn snapshot)
        if pre_close_val is not None:
            try:
                pc = float(pre_close_val)
            except (TypeError, ValueError):
                pc = np.nan
            if math.isfinite(pc) and pc > 0:
                if math.isfinite(prev_raw) and prev_raw > 0 and abs(pc - prev_raw) / prev_raw <= 1e-4:
                    day_mult = rc / prev_raw
                else:
                    day_mult = rc / pc

        # 2. Corporate action metadata from Tencent newfqkline row[6]
        if day_mult is None and has_corp_meta and math.isfinite(prev_raw) and prev_raw > 0:
            action = parse_tx_corp_action(corp_meta)
            if action is not None:
                pre_ex = compute_ex_rights_pre_close(prev_raw, action)
                if pre_ex is not None:
                    day_mult = rc / pre_ex
            if day_mult is None and qfq_closes:
                q0 = qfq_closes.get(prev_date)
                q1 = qfq_closes.get(d)
                if q0 and q1 and q0 > 0 and q1 > 0:
                    day_mult = q1 / q0
            if day_mult is None and hfq_closes:
                h0 = hfq_closes.get(prev_date)
                h1 = hfq_closes.get(d)
                if h0 and h1 and h0 > 0 and h1 > 0:
                    day_mult = h1 / h0

        # 3. Unannotated split guard via qfq (e.g. abrupt >15% raw drop where qfq stays continuous)
        if (
            day_mult is None
            and qfq_closes
            and math.isfinite(prev_raw)
            and prev_raw > 0
            and (rc / prev_raw) < 0.85
        ):
            q0 = qfq_closes.get(prev_date)
            q1 = qfq_closes.get(d)
            if q0 and q1 and q0 > 0 and q1 > 0:
                q_mult = q1 / q0
                if abs(q_mult - (rc / prev_raw)) > 0.02:
                    day_mult = q_mult

        # 4. Standard continuous trading day (or multiplicative hfq fallback if prev_raw missing)
        if day_mult is None:
            if math.isfinite(prev_raw) and prev_raw > 0:
                day_mult = rc / prev_raw
            elif hfq_closes:
                h0 = hfq_closes.get(prev_date)
                h1 = hfq_closes.get(d)
                if h0 and h1 and h0 > 0 and h1 > 0:
                    day_mult = h1 / h0
            elif qfq_closes:
                q0 = qfq_closes.get(prev_date)
                q1 = qfq_closes.get(d)
                if q0 and q1 and q0 > 0 and q1 > 0:
                    day_mult = q1 / q0

        if day_mult is None or not (math.isfinite(day_mult) and day_mult > 0):
            continue

        cur_adj = cur_adj * day_mult
        out[d] = cur_adj
        prev_raw = rc
        prev_date = d

    return out


def fetch_tx_kline_stock(
    qcode: str,
    start_date: str,
    end_date: str,
    *,
    mode: str = "",
    max_attempts: int = 3,
    timeout: float = 12.0,
) -> list[dict[str, Any]]:
    """Fetch daily bars for one stock/index via Tencent `newfqkline/get`.

    Raises `RuntimeError` if all attempts fail (network/HTTP/JSON error).
    Returns `[]` (without raising) when the server cleanly returns an empty series (e.g. suspended/delisted).
    """
    tx_code = qlib_to_tx_code(qcode)
    sess = _get_session()
    params = {
        "_var": "kline_day",
        "param": f"{tx_code},day,{start_date},{end_date},320,{mode}",
        "r": "0.5",
    }
    last_err = ""
    payload: dict[str, Any] | None = None
    for attempt in range(max(1, max_attempts)):
        try:
            r = sess.get(TX_KLINE_URL, params=params, timeout=timeout)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}")
            text = r.text
            idx = text.find("={")
            if idx < 0:
                raise RuntimeError("Missing JSON assignment in Tencent kline response")
            payload = json.loads(text[idx + 1 :])
            if not isinstance(payload, dict):
                raise RuntimeError("Unexpected Tencent payload type")
            last_err = ""
            break
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_attempts - 1:
                time.sleep(0.35 * (attempt + 1))

    if last_err or payload is None:
        raise RuntimeError(f"Tencent kline fetch failed for {qcode} (mode={mode!r}): {last_err}")

    d = payload.get("data", {}).get(tx_code, {})
    if not isinstance(d, dict):
        return []
    if mode == "qfq":
        day_rows = d.get("qfqday") or d.get("day") or []
    elif mode == "hfq":
        day_rows = d.get("hfqday") or d.get("day") or []
    else:
        day_rows = d.get("day") or []

    rows_by_date: dict[str, dict[str, Any]] = {}
    for row in day_rows:
        if not isinstance(row, list) or len(row) < 6:
            continue
        dt_str = str(row[0]).strip()
        if not (start_date <= dt_str <= end_date):
            continue
        try:
            op = float(row[1])
            cl = float(row[2])
            hi = float(row[3])
            lo = float(row[4])
            vol_raw = float(row[5])
            corp_meta = row[6] if len(row) > 6 and isinstance(row[6], dict) else {}
            turn_pct = float(row[7]) if len(row) > 7 and row[7] not in ("", None) else np.nan
            amt_wan = float(row[8]) if len(row) > 8 and row[8] not in ("", None) else np.nan
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(cl) and cl > 0):
            continue
        amt_yuan = amt_wan * 10000.0 if (math.isfinite(amt_wan) and amt_wan >= 0) else np.nan
        vol_shares = normalize_vol_shares(qcode, vol_raw, cl, amt_yuan if math.isfinite(amt_yuan) else 0.0)
        if vol_shares <= 0 and not qcode.upper().startswith(("SH000", "SZ399")):
            continue
        if not (math.isfinite(amt_yuan) and amt_yuan > 0) and vol_shares > 0:
            amt_yuan = cl * vol_shares
        rows_by_date[dt_str] = {
            "date": dt_str,
            "raw_open": op,
            "raw_close": cl,
            "raw_high": hi,
            "raw_low": lo,
            "vol_shares": vol_shares,
            "turn_pct": turn_pct,
            "amount_yuan": amt_yuan,
            "corp_meta": corp_meta,
        }
    return [rows_by_date[k] for k in sorted(rows_by_date.keys())]


def fetch_tx_kline_batch(
    qcodes: list[str],
    start_date: str,
    end_date: str,
    *,
    max_workers: int = 20,
    timeout: float = 12.0,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, float]], list[str]]:
    """Concurrently fetch unadjusted daily bars for `qcodes`, plus on-demand `qfq` for splits/events."""
    bars_by_code: dict[str, list[dict[str, Any]]] = {}
    qfq_by_code: dict[str, dict[str, float]] = {}
    failed_codes: list[str] = []
    need_qfq: list[str] = []

    workers = max(1, min(max_workers, len(qcodes) or 1))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(fetch_tx_kline_stock, code, start_date, end_date, mode="", timeout=timeout): code
            for code in qcodes
        }
        for fut in as_completed(futs):
            code = futs[fut]
            try:
                rows = fut.result()
                bars_by_code[code] = rows
                # Detect if any bar needs qfq cross-check (unparseable corporate action or abrupt drop)
                needs = False
                prev_c: float | None = None
                for b in rows:
                    cm = b.get("corp_meta")
                    if isinstance(cm, dict) and cm and parse_tx_corp_action(cm) is None:
                        needs = True
                        break
                    c_val = float(b["raw_close"])
                    if prev_c is not None and prev_c > 0 and (c_val / prev_c) < 0.78:
                        needs = True
                        break
                    prev_c = c_val
                if needs:
                    need_qfq.append(code)
            except Exception:
                failed_codes.append(code)

    if need_qfq:
        with ThreadPoolExecutor(max_workers=min(workers, len(need_qfq))) as ex:
            futs = {
                ex.submit(fetch_tx_kline_stock, code, start_date, end_date, mode="qfq", timeout=timeout): code
                for code in need_qfq
            }
            for fut in as_completed(futs):
                code = futs[fut]
                try:
                    q_rows = fut.result()
                    qfq_by_code[code] = {str(r["date"]): float(r["raw_close"]) for r in q_rows}
                except Exception:
                    pass

    return bars_by_code, qfq_by_code, sorted(failed_codes)


def _fetch_tencent_quote_chunk(batch: list[str], timeout: float = 15.0) -> dict[str, dict[str, Any]]:
    query = ",".join(qlib_to_tx_code(c) for c in batch)
    url = f"{TX_QUOTE_URL}{query}"
    sess = _get_session()
    last_err = ""
    raw_text = ""
    for attempt in range(3):
        try:
            r = sess.get(url, timeout=timeout)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}")
            raw_text = r.content.decode("gbk", errors="ignore")
            last_err = ""
            break
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < 2:
                time.sleep(0.3 * (attempt + 1))
    if last_err:
        raise RuntimeError(f"Tencent quote batch failed: {last_err}")

    out: dict[str, dict[str, Any]] = {}
    for line in raw_text.strip().splitlines():
        if '="' not in line:
            continue
        prefix, body = line.split('="', 1)
        tx_code = prefix.split("v_")[-1].strip()
        qcode = tx_code.upper()
        parts = body.rstrip('";').split("~")
        if len(parts) < 38:
            continue
        try:
            name = parts[1].strip()
            close = float(parts[3])
            pre_close = float(parts[4])
            open_p = float(parts[5])
            raw_vol = float(parts[6])
            ts = parts[30].strip()
            high = float(parts[33])
            low = float(parts[34])
            pva = parts[35].split("/")
            amount = float(pva[2]) if len(pva) >= 3 and pva[2] else float(parts[37]) * 10000.0
            turn_pct = float(parts[38]) if len(parts) > 38 and parts[38] not in ("", None) else np.nan
            circ_mv_yi = float(parts[44]) if len(parts) > 44 and parts[44] not in ("", None) else np.nan
            pct_chg = (
                float(parts[32])
                if parts[32] not in ("", None)
                else ((close / pre_close - 1.0) * 100.0 if pre_close > 0 else 0.0)
            )
        except (ValueError, IndexError):
            continue
        trade_date = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}" if len(ts) >= 8 and ts[:8].isdigit() else ""
        vol_shares = normalize_vol_shares(qcode, raw_vol, close, amount)
        out[qcode] = {
            "name": name,
            "date": trade_date,
            "raw_open": open_p,
            "raw_high": high,
            "raw_low": low,
            "raw_close": close,
            "pre_close": pre_close,
            "vol_shares": vol_shares,
            "amount_yuan": amount,
            "turn_pct": turn_pct,
            "circ_mv_yi": circ_mv_yi,
            "pct_chg": pct_chg,
            "timestamp": ts,
        }
    return out


def fetch_tencent_quotes(
    qcodes: list[str],
    *,
    batch_size: int = 60,
    max_workers: int = 8,
    timeout: float = 15.0,
) -> dict[str, dict[str, Any]]:
    """Fetch latest daily snapshot + live stock names from Tencent `qt.gtimg.cn` concurrently."""
    if not qcodes:
        return {}
    chunks = [qcodes[i : i + batch_size] for i in range(0, len(qcodes), batch_size)]
    results: dict[str, dict[str, Any]] = {}
    workers = max(1, min(max_workers, len(chunks)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_fetch_tencent_quote_chunk, ch, timeout) for ch in chunks]
        for fut in as_completed(futs):
            results.update(fut.result())
    return results


def refresh_stock_names(
    qcodes: list[str],
    names_path: Path,
    *,
    quotes: dict[str, dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Refresh `cn_stock_names.json` from Tencent `qt.gtimg.cn` (with AkShare fallback)."""
    existing: dict[str, str] = {}
    if names_path.is_file():
        try:
            loaded = json.loads(names_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = {str(k).upper(): str(v).strip() for k, v in loaded.items() if v}
        except Exception:
            existing = {}

    updated = dict(existing)
    got_live = False

    src_quotes = quotes
    if src_quotes is None and qcodes:
        try:
            src_quotes = fetch_tencent_quotes(qcodes)
        except Exception as exc:
            print(f"[Micro Updater][警告] 腾讯名称刷新失败，尝试 AkShare 回退：{exc}", file=sys.stderr, flush=True)
            src_quotes = None

    if src_quotes:
        for code, q in src_quotes.items():
            nm = str(q.get("name") or "").strip()
            if nm and not code.startswith(("SH000", "SZ399")):
                updated[code.upper()] = nm
                got_live = True

    if not got_live:
        try:
            import akshare as ak

            df = ak.stock_info_a_code_name()
            for _, row in df.iterrows():
                raw = str(row["code"]).zfill(6)
                nm = str(row["name"]).strip()
                if not nm:
                    continue
                if raw.startswith(("6", "9")):
                    updated[f"SH{raw}"] = nm
                elif raw.startswith(("0", "3")):
                    updated[f"SZ{raw}"] = nm
            if updated:
                got_live = True
        except Exception as exc:
            print(f"[Micro Updater][警告] AkShare 名称刷新失败（保留本地缓存）：{exc}", file=sys.stderr, flush=True)

    if updated:
        _write_text_atomic(names_path, json.dumps(updated, ensure_ascii=False, indent=2) + "\n")
    return updated


def _refresh_st_snapshots_if_needed(cache_dir: Path, meta: dict[str, Any], asof_date: str) -> None:
    """Weekly best-effort refresh of AkShare SZ name-change & delist snapshots."""
    last_ref = meta.get("last_st_refresh")
    if last_ref:
        try:
            if (dt.date.fromisoformat(asof_date) - dt.date.fromisoformat(str(last_ref))).days < ST_REFRESH_INTERVAL_DAYS:
                return
        except ValueError:
            pass
    st_dir = cache_dir / "st_snapshots"
    st_dir.mkdir(parents=True, exist_ok=True)
    try:
        import akshare as ak

        df_sz = ak.stock_info_sz_change_name(symbol="简称变更")
        if df_sz is not None and not df_sz.empty:
            _write_parquet_atomic(df_sz, st_dir / "sz_change_name.parquet", index=False)
        df_sh_del = ak.stock_info_sh_delist(symbol="全部")
        if df_sh_del is not None and not df_sh_del.empty:
            _write_parquet_atomic(df_sh_del, st_dir / "sh_delist.parquet", index=False)
        df_sz_del = ak.stock_info_sz_delist(symbol="终止上市公司")
        if df_sz_del is not None and not df_sz_del.empty:
            _write_parquet_atomic(df_sz_del, st_dir / "sz_delist.parquet", index=False)
        meta["last_st_refresh"] = asof_date
    except Exception as exc:
        print(f"[Micro Updater][警告] AkShare ST/退市快照周度刷新失败（沿用本地缓存）：{exc}", file=sys.stderr, flush=True)


def _statutory_pit_quarters_in_range(start_excl: str, end_incl: str) -> list[tuple[str, str]]:
    """Return `(quarter_code, eff_date)` pairs whose statutory PIT effective date falls in `(start_excl, end_incl]`."""
    y0 = int(start_excl[:4]) - 1
    y1 = int(end_incl[:4]) + 1
    hits: list[tuple[str, str]] = []
    for yr in range(y0, y1 + 1):
        candidates = [
            (f"{yr - 1}1231", f"{yr}-05-01"),
            (f"{yr}0331", f"{yr}-05-01"),
            (f"{yr}0630", f"{yr}-09-01"),
            (f"{yr}0930", f"{yr}-11-01"),
        ]
        for q, eff in candidates:
            if start_excl < eff <= end_incl:
                hits.append((q, eff))
    return hits


def _ensure_pit_yjbb_quarters(cache_dir: Path, start_excl: str, end_incl: str) -> list[tuple[str, str, Path]]:
    """Fetch any newly effective statutory PIT yjbb quarter parquet via AkShare if missing."""
    hits = _statutory_pit_quarters_in_range(start_excl, end_incl)
    if not hits:
        return []
    yjbb_dir = cache_dir / "yjbb"
    yjbb_dir.mkdir(parents=True, exist_ok=True)
    ready: list[tuple[str, str, Path]] = []
    for q, eff in hits:
        p = yjbb_dir / f"{q}.parquet"
        if not p.is_file():
            try:
                import akshare as ak

                df = ak.stock_yjbb_em(date=q)
                if df is not None and not df.empty:
                    _write_parquet_atomic(df, p, index=False)
            except Exception as exc:
                print(f"[Micro Updater][警告] 拉取 PIT 财报 {q} 失败（沿用 ffill）：{exc}", file=sys.stderr, flush=True)
        if p.is_file():
            ready.append((q, eff, p))
    return ready


def _annualize_mult(q: str) -> float:
    return {"0331": 4.0, "0630": 2.0, "0930": 4.0 / 3.0, "1231": 1.0}[q[4:]]


def _merge_benchmarks(
    bench_path: Path,
    new_rows_by_code: dict[str, list[dict[str, Any]]],
    *,
    truncate_after_date: str | None = None,
) -> pd.DataFrame:
    """Merge new benchmark rows into `benchmarks.parquet` atomically."""
    cols = ["date", "open", "close", "high", "low", "vol_shares", "turn_pct", "amount_yuan", "code"]
    if bench_path.is_file():
        existing = pd.read_parquet(bench_path)
        existing["date"] = existing["date"].astype(str).str.slice(0, 10)
        if truncate_after_date is not None:
            existing = existing[existing["date"] <= truncate_after_date].copy()
    else:
        existing = pd.DataFrame(columns=cols)

    add_records: list[dict[str, Any]] = []
    for code, rows in new_rows_by_code.items():
        for r in rows:
            add_records.append(
                {
                    "date": str(r["date"]),
                    "open": float(r["raw_open"]),
                    "close": float(r["raw_close"]),
                    "high": float(r["raw_high"]),
                    "low": float(r["raw_low"]),
                    "vol_shares": float(r["vol_shares"]),
                    "turn_pct": float(r["turn_pct"]) if pd.notna(r.get("turn_pct")) else np.nan,
                    "amount_yuan": float(r["amount_yuan"]) if pd.notna(r.get("amount_yuan")) else np.nan,
                    "code": code,
                }
            )
    if add_records:
        add_df = pd.DataFrame(add_records, columns=cols)
        merged = pd.concat([existing, add_df], ignore_index=True)
    else:
        merged = existing

    merged = merged.drop_duplicates(subset=["code", "date"], keep="last")
    merged = merged.sort_values(["code", "date"]).reset_index(drop=True)
    _write_parquet_atomic(merged, bench_path, index=False)
    return merged


def _build_sz_st_tail(
    sz_path: Path,
    tail_cal: pd.DatetimeIndex,
    codes: list[str],
    base_st_row: pd.Series,
) -> pd.DataFrame:
    """Apply dated SZ name-change events on `tail_cal` starting from `base_st_row`."""
    out = pd.DataFrame(False, index=tail_cal, columns=codes)
    if not sz_path.is_file() or len(tail_cal) == 0:
        return out
    try:
        sz_df = pd.read_parquet(sz_path)
    except Exception:
        return out
    if sz_df.empty or "变更日期" not in sz_df.columns or "证券代码" not in sz_df.columns:
        return out

    code_set = set(codes)
    sz_df = sz_df.copy()
    sz_df["变更日期"] = pd.to_datetime(sz_df["变更日期"], errors="coerce")
    sz_df = sz_df.dropna(subset=["变更日期"]).sort_values("变更日期")
    sz_df["code"] = "SZ" + sz_df["证券代码"].astype(str).str.zfill(6)
    sz_df = sz_df[sz_df["code"].isin(code_set)]

    t0, t1 = tail_cal[0], tail_cal[-1]
    in_win = sz_df[(sz_df["变更日期"] >= t0) & (sz_df["变更日期"] <= t1)]
    if in_win.empty:
        return out

    for code, grp in in_win.groupby("code"):
        s = pd.Series(np.nan, index=tail_cal, dtype="float32")
        s.iloc[0] = 1.0 if bool(base_st_row.get(code, False)) else 0.0
        for _, r in grp.iterrows():
            pos = tail_cal.searchsorted(r["变更日期"])
            if pos < len(tail_cal):
                s.iloc[pos] = 1.0 if is_st_name(str(r.get("变更后简称") or "")) else 0.0
        out[code] = s.ffill().fillna(0.0) > 0.5
    return out


def _extract_sz_st_events(
    sz_path: Path,
    tail_cal: pd.DatetimeIndex,
    codes: list[str],
    *,
    after_ts: pd.Timestamp | None = None,
) -> dict[pd.Timestamp, dict[str, bool]]:
    """Extract dated SZ name-change ST transitions mapped onto `tail_cal` trading dates."""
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

    t0, t1 = tail_cal[0], tail_cal[-1]
    lower_mask = (sz_df["变更日期"] > after_ts) if after_ts is not None else (sz_df["变更日期"] >= t0)
    in_win = sz_df[lower_mask & (sz_df["变更日期"] <= t1)]
    if in_win.empty:
        return events

    for _, r in in_win.iterrows():
        pos = int(tail_cal.searchsorted(r["变更日期"]))
        if pos < len(tail_cal):
            dt = tail_cal[pos]
            events.setdefault(dt, {})[str(r["code"])] = is_st_name(str(r.get("变更后简称") or ""))
    return events


def apply_incremental_panel_update(
    cache_dir: Path,
    *,
    base_date: str,
    new_dates: list[str],
    bars_by_code: dict[str, list[dict[str, Any]]],
    qfq_by_code: dict[str, dict[str, float]] | None = None,
    hfq_by_code: dict[str, dict[str, float]] | None = None,
    stock_names: dict[str, str] | None = None,
    truncate_after_base: bool = False,
    new_yjbb_files: list[tuple[str, str, Path]] | None = None,
    name_snapshot_date: str | None = None,
    apply_live_names_on_latest: bool = True,
) -> dict[str, Any]:
    """Incrementally append/overwrite `new_dates` (> `base_date`) across all 20 panels atomically.

    Preserves all historical rows `<= base_date` bit-for-bit, pads suspended days with `NaN`,
    and applies exact causal derivations for `float_shares`, `circ_mv`, `is_st`, `limit_up`,
    `limit_down`, `listed_days`, and `pit_*`.
    """
    panels_dir = cache_dir / "panels"
    panels: dict[str, pd.DataFrame] = {
        name: pd.read_parquet(panels_dir / f"{name}.parquet") for name in PANEL_DTYPES
    }
    orig_col_names = {name: df.columns.name for name, df in panels.items()}
    orig_idx_names = {name: df.index.name for name, df in panels.items()}
    base_ts = pd.Timestamp(base_date)

    # Preserve historical rows strictly <= base_ts (or full history if not truncating)
    if truncate_after_base:
        for name in list(panels.keys()):
            panels[name] = panels[name].loc[panels[name].index <= base_ts]

    hist_cal = panels["raw_close"].index
    codes = list(panels["raw_close"].columns)
    code_to_col = {c: i for i, c in enumerate(codes)}

    new_ts_list = [pd.Timestamp(d) for d in sorted(set(new_dates)) if pd.Timestamp(d) > base_ts]
    if not new_ts_list:
        if truncate_after_base:
            for name, df in panels.items():
                _write_parquet_atomic(df.astype(PANEL_DTYPES[name]), panels_dir / f"{name}.parquet", index=True)
        return {"appended_dates": [], "updated_stocks": 0, "st_names_flagged": 0}

    # If not truncating, avoid duplicating dates already present in hist_cal
    keep_hist_mask = ~hist_cal.isin(new_ts_list)
    if not keep_hist_mask.all():
        for name in list(panels.keys()):
            panels[name] = panels[name].loc[keep_hist_mask]
        hist_cal = panels["raw_close"].index

    new_cal = pd.DatetimeIndex(new_ts_list)
    new_date_to_row = {ts.strftime("%Y-%m-%d"): i for i, ts in enumerate(new_cal)}
    n_new = len(new_cal)
    n_codes = len(codes)

    # Anchor lookup strictly <= base_ts (last valid non-NaN raw_close & adj_close per stock)
    hist_rc = panels["raw_close"].loc[panels["raw_close"].index <= base_ts]
    hist_ac = panels["adj_close"].loc[panels["adj_close"].index <= base_ts]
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

    qfq_map = qfq_by_code or {}
    hfq_map = hfq_by_code or {}
    updated_stocks = 0

    for code, bars in bars_by_code.items():
        j = code_to_col.get(code)
        if j is None or not bars:
            continue
        # Find last valid anchor row <= base_ts
        valid_mask = np.isfinite(rc_vals[:, j]) & (rc_vals[:, j] > 0) & np.isfinite(ac_vals[:, j]) & (ac_vals[:, j] > 0)
        nz = np.where(valid_mask)[0]
        if len(nz) > 0:
            a_i = int(nz[-1])
            anchor_dt = hist_dates_str[a_i]
            anchor_rc = float(rc_vals[a_i, j])
            anchor_ac = float(ac_vals[a_i, j])
        else:
            # Stock had no prior bar in panel (rare): initialize adj_close == raw_close on first new bar
            first_new = next((b for b in sorted(bars, key=lambda x: str(x["date"])) if str(b["date"]) in new_date_to_row), None)
            if first_new is None:
                continue
            anchor_dt = base_date
            anchor_rc = float(first_new["raw_close"])
            anchor_ac = float(first_new["raw_close"])

        stitched_adj = stitch_adj_close_bars(
            bars,
            anchor_date=anchor_dt,
            anchor_raw_close=anchor_rc,
            anchor_adj_close=anchor_ac,
            qfq_closes=qfq_map.get(code),
            hfq_closes=hfq_map.get(code),
        )

        wrote_any = False
        for b in bars:
            d = str(b["date"])
            r_i = new_date_to_row.get(d)
            if r_i is None:
                continue
            rc_v = float(b["raw_close"])
            ac_v = stitched_adj.get(d)
            if not (math.isfinite(rc_v) and rc_v > 0) or ac_v is None or not math.isfinite(ac_v):
                continue
            raw_open_new[r_i, j] = np.float32(b["raw_open"])
            raw_close_new[r_i, j] = np.float32(rc_v)
            raw_high_new[r_i, j] = np.float32(b["raw_high"])
            raw_low_new[r_i, j] = np.float32(b["raw_low"])
            adj_close_new[r_i, j] = np.float32(ac_v)
            vol_shares_new[r_i, j] = np.float32(b["vol_shares"])
            tp = b.get("turn_pct", np.nan)
            turn_pct_new[r_i, j] = np.float32(tp) if (tp is not None and pd.notna(tp)) else np.nan
            ay = b.get("amount_yuan", np.nan)
            amount_yuan_new[r_i, j] = np.float32(ay) if (ay is not None and pd.notna(ay)) else np.nan
            wrote_any = True
        if wrote_any:
            updated_stocks += 1

    # Assemble DataFrames for the appended price/volume slice
    df_new_price = {
        "raw_open": pd.DataFrame(raw_open_new, index=new_cal, columns=codes, dtype="float32"),
        "raw_close": pd.DataFrame(raw_close_new, index=new_cal, columns=codes, dtype="float32"),
        "raw_high": pd.DataFrame(raw_high_new, index=new_cal, columns=codes, dtype="float32"),
        "raw_low": pd.DataFrame(raw_low_new, index=new_cal, columns=codes, dtype="float32"),
        "adj_close": pd.DataFrame(adj_close_new, index=new_cal, columns=codes, dtype="float32"),
        "vol_shares": pd.DataFrame(vol_shares_new, index=new_cal, columns=codes, dtype="float32"),
        "turn_pct": pd.DataFrame(turn_pct_new, index=new_cal, columns=codes, dtype="float32"),
        "amount_yuan": pd.DataFrame(amount_yuan_new, index=new_cal, columns=codes, dtype="float32"),
    }

    # Concatenate raw price/volume panels (preserving historical rows bit-for-bit)
    for name, new_df in df_new_price.items():
        panels[name] = pd.concat([panels[name], new_df], axis=0).sort_index().astype("float32")

    # 1. Causal float_shares & circ_mv (exact build_dataset.py rolling-10d-median rule on tail window)
    tail_lb = min(len(hist_cal), 20)
    tail_start_ts = hist_cal[-tail_lb] if tail_lb > 0 else new_cal[0]
    rc_tail = panels["raw_close"].loc[tail_start_ts:]
    vol_tail = panels["vol_shares"].loc[tail_start_ts:]
    turn_tail = panels["turn_pct"].loc[tail_start_ts:]

    valid_turn = (turn_tail >= 0.20) & (vol_tail > 0) & (rc_tail > 0)
    fs_raw_tail = (vol_tail / (turn_tail / 100.0)).where(valid_turn)
    fs_med_tail = fs_raw_tail.rolling(10, min_periods=1).median()

    # Seed ffill from exact historical float_shares at last historical row before new_cal
    fs_new_raw = fs_med_tail.loc[new_cal]
    prev_fs_row = panels["float_shares"].loc[hist_cal[-1]]
    fs_seeded = pd.concat([prev_fs_row.to_frame().T, fs_new_raw], axis=0)
    fs_new = fs_seeded.ffill().iloc[1:].astype("float32")
    fs_new.index = new_cal
    circ_mv_new = (df_new_price["raw_close"] * fs_new).astype("float32")

    panels["float_shares"] = pd.concat([panels["float_shares"], fs_new], axis=0).sort_index().astype("float32")
    panels["circ_mv"] = pd.concat([panels["circ_mv"], circ_mv_new], axis=0).sort_index().astype("float32")

    # 2. Causal is_st: live name check (fixes SH60 + SH68 ST leak) | SZ change_name | 40d 5%-limit microstructure
    st_lb = min(len(hist_cal), 45)
    st_tail_start = hist_cal[-st_lb] if st_lb > 0 else new_cal[0]
    rc_st_tail = panels["raw_close"].loc[st_tail_start:]
    rh_st_tail = panels["raw_high"].loc[st_tail_start:]
    rl_st_tail = panels["raw_low"].loc[st_tail_start:]

    main_cols = [c for c in codes if c.startswith(("SH60", "SZ00"))]
    prev_rc_st = rc_st_tail.shift(1)
    raw_ret_st = rc_st_tail / prev_rc_st - 1.0
    is_st_micro_tail = pd.DataFrame(False, index=rc_st_tail.index, columns=codes)
    if main_cols:
        r_main = raw_ret_st[main_cols]
        hit_5_up = (r_main >= 0.047) & (r_main <= 0.053) & (rh_st_tail[main_cols] == rc_st_tail[main_cols])
        hit_5_dn = (r_main >= -0.053) & (r_main <= -0.047) & (rl_st_tail[main_cols] == rc_st_tail[main_cols])
        is_st_micro_tail[main_cols] = (hit_5_up | hit_5_dn).rolling(40, min_periods=1).sum() >= 2
    is_st_micro_new = is_st_micro_tail.loc[new_cal]

    base_st_row = panels["is_st"].loc[hist_cal[-1]].astype(bool)
    sz_events_by_dt = _extract_sz_st_events(
        cache_dir / "st_snapshots" / "sz_change_name.parquet",
        new_cal,
        codes,
        after_ts=hist_cal[-1],
    )
    is_st_new = pd.DataFrame(False, index=new_cal, columns=codes, dtype=bool)
    prev_st = base_st_row.copy()
    for dt_ts in new_cal:
        cur_st = prev_st.copy()
        for ev_code, ev_is_st in sz_events_by_dt.get(dt_ts, {}).items():
            cur_st[ev_code] = ev_is_st
        cur_st = cur_st | is_st_micro_new.loc[dt_ts]
        is_st_new.loc[dt_ts] = cur_st
        prev_st = cur_st

    # Only overlay current live exchange names (cn_stock_names.json) on the latest date new_cal[-1]
    # when new_cal[-1] is current (not a historical backfill), allowing both False->True and True->False (摘帽).
    names_map = stock_names or {}
    st_names_flagged = 0
    if n_new > 0 and apply_live_names_on_latest and names_map:
        latest_str = new_cal[-1].strftime("%Y-%m-%d")
        if name_snapshot_date is None or latest_str >= name_snapshot_date:
            for code in codes:
                if code in names_map:
                    flagged = is_st_name(names_map[code])
                    is_st_new.loc[new_cal[-1], code] = flagged
                    if flagged:
                        st_names_flagged += 1
    panels["is_st"] = pd.concat([panels["is_st"], is_st_new], axis=0).sort_index().astype(bool)

    # 3. Board-aware limit_up / limit_down (exact build_dataset.py formula on [last_hist .. new_end])
    lim_start_ts = hist_cal[-1]
    rc_lim = panels["raw_close"].loc[lim_start_ts:]
    rh_lim = panels["raw_high"].loc[lim_start_ts:]
    rl_lim = panels["raw_low"].loc[lim_start_ts:]
    st_lim = panels["is_st"].loc[lim_start_ts:]
    prev_rc_lim = rc_lim.shift(1)

    lim_pct = pd.DataFrame(0.10, index=rc_lim.index, columns=codes, dtype="float32")
    star_cols = [c for c in codes if c.startswith("SH68")]
    chinext_cols = [c for c in codes if c.startswith("SZ30")]
    if star_cols:
        lim_pct[star_cols] = 0.20
    if chinext_cols:
        lim_pct.loc[rc_lim.index >= pd.Timestamp("2020-08-24"), chinext_cols] = 0.20
    if main_cols:
        main_st_mask = pd.DataFrame(False, index=rc_lim.index, columns=codes)
        main_st_mask[main_cols] = st_lim[main_cols]
        lim_pct = lim_pct.where(~main_st_mask, 0.05)

    limit_up_new = (
        prev_rc_lim.notna()
        & (rc_lim >= prev_rc_lim * (1.0 + lim_pct - 0.002))
        & (rh_lim <= rc_lim + 1e-4)
    ).loc[new_cal].fillna(False).astype(bool)
    limit_down_new = (
        prev_rc_lim.notna()
        & (rc_lim <= prev_rc_lim * (1.0 - lim_pct + 0.002))
        & (rl_lim >= rc_lim - 1e-4)
    ).loc[new_cal].fillna(False).astype(bool)

    panels["limit_up"] = pd.concat([panels["limit_up"], limit_up_new], axis=0).sort_index().astype(bool)
    panels["limit_down"] = pd.concat([panels["limit_down"], limit_down_new], axis=0).sort_index().astype(bool)

    # 4. listed_days (calendar-day increment matching build_dataset.py)
    last_hist_ts = hist_cal[-1]
    base_ld = panels["listed_days"].loc[last_hist_ts].values.astype(np.int32)
    day_deltas = ((new_cal.values - np.datetime64(last_hist_ts)) / np.timedelta64(1, "D")).astype(np.int32)
    ld_mat = np.maximum(0, base_ld[None, :] + day_deltas[:, None]).astype(np.int32)
    listed_days_new = pd.DataFrame(ld_mat, index=new_cal, columns=codes, dtype="int32")
    panels["listed_days"] = pd.concat([panels["listed_days"], listed_days_new], axis=0).sort_index().astype("int32")

    # 5. PIT financials: ffill existing values; apply newly effective statutory quarters if any
    pit_float_cols = ("pit_bps", "pit_roe", "pit_ann_rev", "pit_ann_np")
    pit_new: dict[str, pd.DataFrame] = {}
    for pname in pit_float_cols:
        prev_row = panels[pname].loc[last_hist_ts]
        pit_new[pname] = pd.DataFrame(
            np.repeat(prev_row.values[None, :], n_new, axis=0),
            index=new_cal,
            columns=codes,
            dtype="float32",
        )
    prev_has = panels["pit_has_fin"].loc[last_hist_ts]
    pit_new["pit_has_fin"] = pd.DataFrame(
        np.repeat(prev_has.values[None, :], n_new, axis=0),
        index=new_cal,
        columns=codes,
        dtype=bool,
    )

    if new_yjbb_files:
        code_map_by_num = {c[2:]: c for c in codes}
        for q, eff_str, ypath in new_yjbb_files:
            stat_ts = pd.Timestamp(eff_str)
            try:
                ydf = pd.read_parquet(ypath)
                ydf["code"] = ydf["股票代码"].astype(str).str.zfill(6).map(code_map_by_num)
                ydf = ydf.dropna(subset=["code"]).drop_duplicates(subset=["code"], keep="last")
                mult = _annualize_mult(q)
                notice_col = next((c for c in ("first_notice_ts_safe", "最新公告日期", "NOTICE_DATE", "first_notice_ts") if c in ydf.columns), None)
                if notice_col is not None:
                    raw_nd = pd.to_datetime(ydf[notice_col], errors="coerce").dt.tz_localize(None)
                    eff_series = raw_nd.where(raw_nd.notna() & (raw_nd >= stat_ts), stat_ts)
                else:
                    eff_series = pd.Series(stat_ts, index=ydf.index)
                ydf = ydf.assign(_eff_dt=eff_series)
                for eff_ts_g, grp in ydf.groupby("_eff_dt", sort=True):
                    # Strictly causal: effective strictly AFTER disclosure date (side="right")
                    pos = int(new_cal.searchsorted(pd.Timestamp(eff_ts_g), side="right"))
                    if pos >= len(new_cal):
                        continue
                    sub_codes = grp["code"].values
                    bps_v = pd.to_numeric(grp["每股净资产"], errors="coerce").values.astype("float32")
                    roe_v = pd.to_numeric(grp["净资产收益率"], errors="coerce").values.astype("float32")
                    rev_v = (pd.to_numeric(grp["营业总收入-营业总收入"], errors="coerce").values * mult).astype("float32")
                    np_v = (pd.to_numeric(grp["净利润-净利润"], errors="coerce").values * mult).astype("float32")
                    for row_ts in new_cal[pos:]:
                        pit_new["pit_bps"].loc[row_ts, sub_codes] = bps_v
                        pit_new["pit_roe"].loc[row_ts, sub_codes] = roe_v
                        pit_new["pit_ann_rev"].loc[row_ts, sub_codes] = rev_v
                        pit_new["pit_ann_np"].loc[row_ts, sub_codes] = np_v
                        pit_new["pit_has_fin"].loc[row_ts, sub_codes] = True
            except Exception as exc:
                print(f"[Micro Updater][警告] 应用 PIT 财报 {q} 失败（保持 ffill）：{exc}", file=sys.stderr, flush=True)

    pit_fin_risk_new = (
        (pit_new["pit_bps"] <= 0)
        | ((pit_new["pit_ann_np"] < 0) & (pit_new["pit_ann_rev"] < 3e8))
    ).fillna(False).astype(bool)

    for pname in pit_float_cols:
        panels[pname] = pd.concat([panels[pname], pit_new[pname]], axis=0).sort_index().astype("float32")
    panels["pit_has_fin"] = pd.concat([panels["pit_has_fin"], pit_new["pit_has_fin"]], axis=0).sort_index().astype(bool)
    panels["pit_fin_risk"] = pd.concat([panels["pit_fin_risk"], pit_fin_risk_new], axis=0).sort_index().astype(bool)

    # Atomic writes for all 20 panels (preserving original index/column names & exact dtypes)
    for name, df in panels.items():
        out_df = df.astype(PANEL_DTYPES[name])
        out_df.index.name = orig_idx_names.get(name)
        out_df.columns.name = orig_col_names.get(name)
        _write_parquet_atomic(out_df, panels_dir / f"{name}.parquet", index=True)

    return {
        "appended_dates": [ts.strftime("%Y-%m-%d") for ts in new_cal],
        "updated_stocks": updated_stocks,
        "st_names_flagged": st_names_flagged,
    }


def extend_rolling_oos_preds(
    cache_dir: Path,
    *,
    models_dir: Path = DEFAULT_MODELS_DIR,
    rolling_dir: Path = DEFAULT_ROLLING_DIR,
    recompute_dates: set[str] | None = None,
) -> list[str]:
    """Append strictly causal OOS predictions to `pred_lgb_{5d,10d}.parquet` using production models.

    Preserves all historical prediction rows bit-for-bit and writes updated parquets atomically.
    """
    p5_path = rolling_dir / "pred_lgb_5d.parquet"
    p10_path = rolling_dir / "pred_lgb_10d.parquet"
    m5_path = models_dir / "lgb_micro_5d.txt"
    m10_path = models_dir / "lgb_micro_10d.txt"
    fn_path = models_dir / "feature_names.json"

    if not (p5_path.is_file() and p10_path.is_file() and m5_path.is_file() and m10_path.is_file() and fn_path.is_file()):
        return []

    import lightgbm as lgb
    from small_cap.engine import PanelStore, load_panels
    from small_cap.train_rolling_lgb import build_feature_dict

    panels = load_panels(cache_dir=cache_dir)
    cal = panels.cal
    codes = panels.codes

    pred_5d = pd.read_parquet(p5_path)
    pred_10d = pd.read_parquet(p10_path)
    p5_idx_name, p5_col_name = pred_5d.index.name, pred_5d.columns.name
    p10_idx_name, p10_col_name = pred_10d.index.name, pred_10d.columns.name

    last_pred_ts = min(pred_5d.index[-1], pred_10d.index[-1])
    recomp_ts = {pd.Timestamp(d) for d in (recompute_dates or set())}
    target_ts_list = [ts for ts in cal if (ts > last_pred_ts) or (ts in recomp_ts)]
    if not target_ts_list:
        return []

    # Slice panels to a sufficient causal lookback window (>=80 trading days before earliest target)
    first_pos = int(cal.get_loc(target_ts_list[0]))
    lb_pos = max(0, first_pos - 80)
    sub_idx = cal[lb_pos:]
    sub_panels = PanelStore(
        cal=sub_idx,
        codes=codes,
        raw_open=panels.raw_open.loc[sub_idx],
        raw_close=panels.raw_close.loc[sub_idx],
        raw_high=panels.raw_high.loc[sub_idx],
        raw_low=panels.raw_low.loc[sub_idx],
        adj_close=panels.adj_close.loc[sub_idx],
        adj_ret=panels.adj_ret.loc[sub_idx],
        vol_shares=panels.vol_shares.loc[sub_idx],
        turn_pct=panels.turn_pct.loc[sub_idx],
        amount_yuan=panels.amount_yuan.loc[sub_idx],
        float_shares=panels.float_shares.loc[sub_idx],
        circ_mv=panels.circ_mv.loc[sub_idx],
        is_st=panels.is_st.loc[sub_idx],
        limit_up=panels.limit_up.loc[sub_idx],
        limit_down=panels.limit_down.loc[sub_idx],
        listed_days=panels.listed_days.loc[sub_idx],
        pit_bps=panels.pit_bps.loc[sub_idx],
        pit_roe=panels.pit_roe.loc[sub_idx],
        pit_ann_rev=panels.pit_ann_rev.loc[sub_idx],
        pit_ann_np=panels.pit_ann_np.loc[sub_idx],
        pit_fin_risk=panels.pit_fin_risk.loc[sub_idx],
        pit_has_fin=panels.pit_has_fin.loc[sub_idx],
        benchmarks=panels.benchmarks.loc[sub_idx],
    )

    feats = build_feature_dict(sub_panels)
    feat_names = json.loads(fn_path.read_text(encoding="utf-8"))
    b5 = lgb.Booster(model_file=str(m5_path))
    b10 = lgb.Booster(model_file=str(m10_path))

    base_elig = (
        (sub_panels.amount_yuan > 0)
        & (~sub_panels.is_st)
        & (sub_panels.listed_days >= 60)
        & sub_panels.circ_mv.notna()
        & sub_panels.adj_close.notna()
    )
    mv_rk = sub_panels.circ_mv.where(base_elig).rank(axis=1, ascending=True, method="first")
    train_elig = base_elig & (mv_rk <= 2000)

    new_p5_rows: dict[pd.Timestamp, np.ndarray] = {}
    new_p10_rows: dict[pd.Timestamp, np.ndarray] = {}
    for ts in target_ts_list:
        row_base = base_elig.loc[ts]
        row_train = train_elig.loc[ts]
        elig_codes = row_train[row_train].index
        if len(elig_codes) == 0:
            new_p5_rows[ts] = np.full(len(codes), np.nan, dtype=np.float32)
            new_p10_rows[ts] = np.full(len(codes), np.nan, dtype=np.float32)
            continue
        x_dict = {fn: feats[fn].loc[ts].where(row_base).rank(pct=True).reindex(elig_codes) for fn in feat_names}
        x_mat = pd.DataFrame(x_dict, index=elig_codes).astype("float32")
        s5 = pd.Series(b5.predict(x_mat), index=elig_codes, dtype="float32").reindex(codes)
        s10 = pd.Series(b10.predict(x_mat), index=elig_codes, dtype="float32").reindex(codes)
        new_p5_rows[ts] = s5.values.astype(np.float32)
        new_p10_rows[ts] = s10.values.astype(np.float32)

    add_5 = pd.DataFrame.from_dict(new_p5_rows, orient="index", columns=codes, dtype="float32")
    add_10 = pd.DataFrame.from_dict(new_p10_rows, orient="index", columns=codes, dtype="float32")

    # Preserve all historical rows outside target_ts_list bit-for-bit (and keep aligned to cal)
    pred_5d = pred_5d.reindex(columns=codes)
    pred_10d = pred_10d.reindex(columns=codes)
    keep_5 = pred_5d.index.isin(cal) & (~pred_5d.index.isin(target_ts_list))
    keep_10 = pred_10d.index.isin(cal) & (~pred_10d.index.isin(target_ts_list))
    pred_5d = pd.concat([pred_5d.loc[keep_5], add_5], axis=0).sort_index().astype("float32")
    pred_10d = pd.concat([pred_10d.loc[keep_10], add_10], axis=0).sort_index().astype("float32")
    pred_5d.index.name, pred_5d.columns.name = p5_idx_name, p5_col_name
    pred_10d.index.name, pred_10d.columns.name = p10_idx_name, p10_col_name

    _write_parquet_atomic(pred_5d, p5_path, index=True)
    _write_parquet_atomic(pred_10d, p10_path, index=True)

    ext_date_strs = [ts.strftime("%Y-%m-%d") for ts in target_ts_list]
    model_meta_path = models_dir / "model_meta.json"
    candidate_end_dates: list[pd.Timestamp] = []
    if model_meta_path.is_file():
        try:
            model_meta = json.loads(model_meta_path.read_text(encoding="utf-8"))
            if isinstance(model_meta, dict):
                for key in ("train_end_date", "fit_end_time"):
                    val = model_meta.get(key)
                    if val:
                        candidate_end_dates.append(pd.Timestamp(str(val)).normalize())
                models_info = model_meta.get("models")
                if isinstance(models_info, dict):
                    for m_info in models_info.values():
                        if not isinstance(m_info, dict):
                            continue
                        for rkey in ("valid_range", "train_range"):
                            rng = m_info.get(rkey)
                            if isinstance(rng, (list, tuple)) and len(rng) > 0 and rng[-1]:
                                candidate_end_dates.append(pd.Timestamp(str(rng[-1])).normalize())
        except Exception:
            candidate_end_dates = []
    train_end_ts: pd.Timestamp | None = max(candidate_end_dates) if candidate_end_dates else None

    if train_end_ts is not None:
        overlap_dates = [ts.strftime("%Y-%m-%d") for ts in target_ts_list if ts.normalize() <= train_end_ts]
        if overlap_dates:
            print(
                f"[Micro Updater][警告] OOS 预测扩展日期包含 <= 模型训练截止日 ({train_end_ts.strftime('%Y-%m-%d')}) 的日期：{overlap_dates}",
                file=sys.stderr,
                flush=True,
            )

    updater_meta = _load_meta(cache_dir)
    prev_ext = updater_meta.get("oos_extension_dates") or []
    updater_meta["oos_extension_dates"] = sorted({str(d) for d in prev_ext} | set(ext_date_strs))
    updater_meta["oos_extension_source"] = "micro_picker"
    if train_end_ts is not None:
        updater_meta["oos_model_train_end_date"] = train_end_ts.strftime("%Y-%m-%d")
    _save_meta(cache_dir, updater_meta)

    return ext_date_strs


def update_micro_data(
    target_date: str | None = None,
    *,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    qlib_dir: Path | str | None = None,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    rolling_dir: Path | str = DEFAULT_ROLLING_DIR,
    allow_tencent_patch: bool = True,
    max_workers: int = 20,
    max_stocks: int | None = None,
    extend_preds: bool = True,
) -> dict[str, Any]:
    """Incrementally update `small_cap_cache` panels, benchmarks, stock names, and OOS predictions."""
    t0 = time.time()
    cdir = Path(cache_dir).expanduser()
    panels_dir = cdir / "panels"
    qdir = Path(qlib_dir).expanduser() if qlib_dir is not None else cdir.parent
    mdir = Path(models_dir).expanduser()
    rdir = Path(rolling_dir).expanduser()
    names_path = qdir / NAMES_FILENAME
    bench_path = cdir / "benchmarks.parquet"

    if not (panels_dir / "raw_close.parquet").is_file():
        raise FileNotFoundError(f"Missing small_cap panels in {panels_dir}")

    target_dt = target_date or dt.date.today().isoformat()

    raw_close_df = pd.read_parquet(panels_dir / "raw_close.parquet")
    amt_df = pd.read_parquet(panels_dir / "amount_yuan.parquet")
    cal_strs = raw_close_df.index.strftime("%Y-%m-%d").tolist()
    all_codes = list(raw_close_df.columns)

    meta = _load_meta(cdir)
    patched_dates: set[str] = set(meta.get("patched_dates") or [])
    official_cal = [d for d in cal_strs if d not in patched_dates]
    prev_official_date = str(meta.get("official_end_date") or (official_cal[-1] if official_cal else cal_strs[-1]))
    if prev_official_date not in cal_strs:
        prev_official_date = official_cal[-1] if official_cal else cal_strs[-1]
    prev_failed_codes: set[str] = {str(c).upper() for c in (meta.get("failed_codes") or [])}

    # Determine active stocks: traded within last ACTIVE_LOOKBACK_TRADING_DAYS before prev_official_date OR prev_failed_codes
    official_amt = amt_df.loc[amt_df.index <= pd.Timestamp(prev_official_date)]
    lb = min(len(official_amt), ACTIVE_LOOKBACK_TRADING_DAYS)
    active_mask = (official_amt.iloc[-lb:] > 0).any(axis=0)
    active_set = set(active_mask[active_mask].index.tolist()) | (prev_failed_codes & set(all_codes))
    active_codes = sorted(active_set)
    if max_stocks is not None and max_stocks > 0:
        active_codes = active_codes[:max_stocks]

    # Step 1: Probe official trading calendar & benchmarks via Tencent newfqkline/get (sh000300)
    probe_start = (dt.date.fromisoformat(prev_official_date) - dt.timedelta(days=14)).isoformat()
    bench_rows: dict[str, list[dict[str, Any]]] = {}
    official_available = True
    official_error = ""
    official_latest_date = prev_official_date
    official_new_dates: list[str] = []

    try:
        sh300_rows = fetch_tx_kline_stock("SH000300", probe_start, target_dt)
        bench_rows["SH000300"] = sh300_rows
        if sh300_rows:
            probe_dates = sorted({str(r["date"]) for r in sh300_rows})
            official_latest_date = max(prev_official_date, probe_dates[-1])
            official_new_dates = [d for d in probe_dates if prev_official_date < d <= target_dt]
        for bcode, _ in BENCHMARKS:
            if bcode == "SH000300":
                continue
            try:
                bench_rows[bcode] = fetch_tx_kline_stock(bcode, probe_start, target_dt)
            except Exception as exc:
                print(f"[Micro Updater][警告] 拉取基准 {bcode} 失败：{exc}", file=sys.stderr, flush=True)
    except Exception as exc:
        official_available = False
        official_error = str(exc)
        print(
            f"[Micro Updater][警告] 腾讯 K 线接口不可用（{official_error}），尝试保留本地数据并视情况用盘后快照补齐。",
            file=sys.stderr,
            flush=True,
        )

    need_official_sync = official_available and (
        bool(official_new_dates)
        or any(d <= official_latest_date for d in patched_dates)
        or bool(prev_failed_codes)
    )

    official_updated_stocks = 0
    failed_codes: list[str] = sorted(prev_failed_codes)
    st_names_flagged = 0
    refreshed_dates: set[str] = set()
    stock_names: dict[str, str] = {}

    # Step 2: Official multi-day concurrent fetch & panel append
    if need_official_sync:
        kline_start = (dt.date.fromisoformat(prev_official_date) - dt.timedelta(days=10)).isoformat()
        print(
            f"[Micro Updater] 并发拉取 {len(active_codes)} 只 A 股官方日线 ({prev_official_date} -> {official_latest_date}, workers={max_workers})...",
            file=sys.stderr,
            flush=True,
        )
        bars_by_code, qfq_by_code, failed_codes = fetch_tx_kline_batch(
            active_codes,
            kline_start,
            official_latest_date,
            max_workers=max_workers,
        )
        if active_codes and (len(failed_codes) / len(active_codes)) > MAX_FAILURE_ABORT_RATIO:
            raise RuntimeError(
                f"Tencent kline batch aborted: {len(failed_codes)}/{len(active_codes)} active stocks failed"
            )

        # Refresh live stock names (fixes SH60 + SH68 ST leakage!)
        stock_names = refresh_stock_names(active_codes, names_path)
        _refresh_st_snapshots_if_needed(cdir, meta, official_latest_date)
        new_yjbb = _ensure_pit_yjbb_quarters(cdir, prev_official_date, official_latest_date)

        # Update benchmarks.parquet atomically
        _merge_benchmarks(
            bench_path,
            bench_rows,
            truncate_after_date=prev_official_date if (patched_dates or prev_failed_codes) else None,
        )

        # Apply incremental panel update (overwriting any patched or partial-failure dates cleanly)
        sync_dates = sorted(set(official_new_dates) | {d for d in patched_dates if prev_official_date < d <= official_latest_date})
        today_str = dt.date.today().isoformat()
        last_names_refresh = str(meta.get("last_names_refresh") or "") or None
        is_current_live = (target_date is None) or (target_dt >= today_str)
        panel_res = apply_incremental_panel_update(
            cdir,
            base_date=prev_official_date,
            new_dates=sync_dates,
            bars_by_code=bars_by_code,
            qfq_by_code=qfq_by_code,
            stock_names=stock_names,
            truncate_after_base=bool(patched_dates) or bool(prev_failed_codes),
            new_yjbb_files=new_yjbb,
            name_snapshot_date=last_names_refresh,
            apply_live_names_on_latest=is_current_live,
        )
        official_updated_stocks = int(panel_res["updated_stocks"])
        st_names_flagged = int(panel_res["st_names_flagged"])
        refreshed_dates.update(panel_res["appended_dates"])

        # Reliability rule: NEVER advance official_end_date or clear patched_dates if active stocks failed!
        if not failed_codes:
            patched_dates = {d for d in patched_dates if d > official_latest_date}
            prev_official_date = official_latest_date
        else:
            print(
                f"[Micro Updater][警告] 本次有 {len(failed_codes)} 只活跃股票拉取失败，保留 official_end_date={prev_official_date} 下次重试。",
                file=sys.stderr,
                flush=True,
            )

        meta["official_end_date"] = prev_official_date
        meta["patched_dates"] = sorted(patched_dates)
        meta["failed_codes"] = sorted(failed_codes)
        meta["last_names_refresh"] = official_latest_date
        _save_meta(cdir, meta)

        # Reload raw_close_df if needed for continuity check in Step 3
        raw_close_df = pd.read_parquet(panels_dir / "raw_close.parquet")

    # Step 3: Optional fast same-day post-close Tencent qt.gtimg.cn patch (>=15:00 guard)
    tencent_patched_today = False
    tencent_patched_stocks = 0
    tencent_error = ""

    if allow_tencent_patch and target_dt > prev_official_date:
        quote_targets = list(active_codes) + [bcode for bcode, _ in BENCHMARKS]
        try:
            quotes = fetch_tencent_quotes(quote_targets)
        except Exception as exc:
            quotes = {}
            tencent_error = str(exc)
            print(
                f"[Micro Updater][警告] 腾讯盘后快照拉取失败（{tencent_error}），保留官方数据至 {prev_official_date}。",
                file=sys.stderr,
                flush=True,
            )

        if quotes:
            # Refresh live stock names whenever we have quotes
            stock_names = refresh_stock_names(active_codes, names_path, quotes=quotes)

            today_quotes = {
                code: q
                for code, q in quotes.items()
                if code in active_set
                and q.get("date") == target_dt
                and _is_post_close_timestamp(q.get("timestamp"))
                and float(q.get("raw_close") or 0) > 0
                and float(q.get("vol_shares") or 0) > 0
                and float(q.get("pre_close") or 0) > 0
            }

            min_needed = max(1, min(20, len(active_codes) // 2))
            if len(today_quotes) >= min_needed:
                # Continuity check on up to 10 anchor stocks so we never patch across a missing trading day
                prev_rc_row = raw_close_df.loc[pd.Timestamp(prev_official_date)]
                checked = 0
                matched = 0
                for qcode in active_codes:
                    if qcode not in today_quotes:
                        continue
                    prev_px = float(prev_rc_row.get(qcode, np.nan))
                    if not (math.isfinite(prev_px) and prev_px > 0):
                        continue
                    q_pre = float(today_quotes[qcode]["pre_close"])
                    checked += 1
                    if abs(q_pre - prev_px) / prev_px <= 0.005:
                        matched += 1
                    if checked >= 10:
                        break

                if checked > 0 and matched >= max(1, (checked + 1) // 2):
                    # Patch benchmarks if valid post-close quotes exist
                    bench_patch_rows: dict[str, list[dict[str, Any]]] = {}
                    for bcode, _ in BENCHMARKS:
                        bq = quotes.get(bcode)
                        if bq and bq.get("date") == target_dt and _is_post_close_timestamp(bq.get("timestamp")) and float(bq.get("raw_close") or 0) > 0:
                            bench_patch_rows[bcode] = [bq]
                    if bench_patch_rows:
                        _merge_benchmarks(bench_path, bench_patch_rows)

                    patch_bars = {code: [q] for code, q in today_quotes.items()}
                    today_str = dt.date.today().isoformat()
                    last_names_refresh = str(meta.get("last_names_refresh") or "") or None
                    is_current_live = (target_date is None) or (target_dt >= today_str)
                    patch_res = apply_incremental_panel_update(
                        cdir,
                        base_date=prev_official_date,
                        new_dates=[target_dt],
                        bars_by_code=patch_bars,
                        stock_names=stock_names,
                        truncate_after_base=False,
                        name_snapshot_date=last_names_refresh,
                        apply_live_names_on_latest=is_current_live,
                    )
                    tencent_patched_stocks = int(patch_res["updated_stocks"])
                    st_names_flagged = max(st_names_flagged, int(patch_res["st_names_flagged"]))
                    if tencent_patched_stocks > 0:
                        tencent_patched_today = True
                        patched_dates.add(target_dt)
                        refreshed_dates.add(target_dt)
                        meta["official_end_date"] = prev_official_date
                        meta["patched_dates"] = sorted(patched_dates)
                        meta["failed_codes"] = sorted(failed_codes)
                        meta["last_names_refresh"] = target_dt
                        _save_meta(cdir, meta)
                        print(
                            f"[Micro Updater] 腾讯盘后快照补齐 {target_dt} 完成：{tencent_patched_stocks} 只。",
                            file=sys.stderr,
                            flush=True,
                        )
                else:
                    print(
                        f"[Micro Updater][警告] 腾讯昨收与本地 {prev_official_date} 连续性校验未通过"
                        f"（{matched}/{checked}），可能中间缺失官方交易日，跳过今日补齐。",
                        file=sys.stderr,
                        flush=True,
                    )

    # Step 4: Causal OOS predictions extension for cb-quant native Micro-Cap backtest & rotation
    preds_extended_dates: list[str] = []
    if extend_preds:
        try:
            preds_extended_dates = extend_rolling_oos_preds(
                cdir,
                models_dir=mdir,
                rolling_dir=rdir,
                recompute_dates=refreshed_dates,
            )
            if preds_extended_dates:
                print(
                    f"[Micro Updater] 已因果扩展 OOS 预测 pred_lgb_{{5d,10d}}.parquet：{len(preds_extended_dates)} 天 "
                    f"({preds_extended_dates[0]} ~ {preds_extended_dates[-1]})",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as exc:
            print(f"[Micro Updater][警告] 扩展 OOS 预测失败（不影响面板与选股）：{exc}", file=sys.stderr, flush=True)

    final_rc = pd.read_parquet(panels_dir / "raw_close.parquet")
    latest_date = final_rc.index[-1].strftime("%Y-%m-%d")

    if not official_available and not tencent_patched_today and latest_date < target_dt:
        raise RuntimeError(
            f"腾讯 K 线不可用且盘后快照未能补齐 {target_dt} 小微盘数据"
            f"（本地最新={latest_date}，kline={official_error}，quote={tencent_error or '无有效盘后快照'}）"
        )

    elapsed = round(time.time() - t0, 2)
    return {
        "latest_date": latest_date,
        "official_end_date": prev_official_date,
        "official_available": official_available,
        "official_new_dates": official_new_dates,
        "official_updated_stocks": official_updated_stocks,
        "failed_codes_count": len(failed_codes),
        "patched_dates": sorted(patched_dates),
        "tencent_patched_today": tencent_patched_today,
        "tencent_patched_stocks": tencent_patched_stocks,
        "st_names_flagged": st_names_flagged,
        "preds_extended_dates": preds_extended_dates,
        "elapsed_sec": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Incrementally update Small/Micro-Cap panels & OOS predictions")
    parser.add_argument("--date", default=None, help="Target date YYYY-MM-DD (default: today)")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="small_cap_cache directory")
    parser.add_argument("--qlib-dir", type=Path, default=None, help="Qlib cn_data_full directory (default: cache_dir.parent)")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Production micro_picker models directory")
    parser.add_argument("--rolling-dir", type=Path, default=DEFAULT_ROLLING_DIR, help="Rolling OOS predictions directory")
    parser.add_argument("--workers", type=int, default=20, help="Concurrent worker count (16-24 recommended)")
    parser.add_argument("--no-tencent-patch", action="store_true", help="Disable same-day Tencent post-close fast patch")
    parser.add_argument("--no-extend-preds", action="store_true", help="Skip extending rolling pred_lgb_{5d,10d}.parquet")
    parser.add_argument("--max-stocks", type=int, default=None, help="Optional stock count limit for testing")
    args = parser.parse_args()

    info = update_micro_data(
        target_date=args.date,
        cache_dir=args.cache_dir,
        qlib_dir=args.qlib_dir,
        models_dir=args.models_dir,
        rolling_dir=args.rolling_dir,
        allow_tencent_patch=not args.no_tencent_patch,
        max_workers=args.workers,
        max_stocks=args.max_stocks,
        extend_preds=not args.no_extend_preds,
    )
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
