"""Incremental daily STAR Market (`SH688*` / `SH689*`) updater for Qlib `cn_data_full`.

Safely updates ONLY STAR Market stocks in `~/.qlib/qlib_data/cn_data_full` (preserving all
non-STAR stocks bit-for-bit) while maintaining exact `cn_data_full` binary field conventions:
  - `$open/$high/$low/$close/$vwap`: normalized post-adjusted prices (`raw_px = $close / $factor`)
  - `$factor`: continuous adjustment factor (`factor[t] = factor[t-1] * (prev_raw_close / preclose[t])`
    on ex-dividend/split dates, constant otherwise)
  - `$volume`: adjusted 100-share lots (`raw_shares / 100 / $factor`)
  - `$amount`: raw turnover in 千元 (`raw_amount_yuan / 1000`, exact identity `$amount == $volume * $vwap / 10`)
  - `$adjclose`: post-adjusted close in yuan (`$close * adj_scale`)
  - `$change`: daily raw close return (`raw_close[t] / raw_close[t-1] - 1`)

Supports:
  1. BaoStock official daily bars (`adjustflag="3"` with `preclose` for exact ex-dividend/split continuity)
  2. Tencent post-close patch (`15:00+`, STAR share-vs-lot auto-detection, overwritten once BaoStock arrives)
  3. Calendar-aligned NaN padding for suspended trading days (never shifts dates)
  4. Optional discovery of newly listed `SH688*` / `SH689*` stocks (with `skip IPO 5d` in `instruments/star_market.txt`)

Note:
  `calendars/day.txt` is shared across all of `cn_data_full`. Appending new trading dates for
  STAR Market advances the shared calendar tail while non-STAR bins and instruments remain
  untouched; non-STAR callers should check their own instrument span (`instruments/*.txt`) or
  data tail rather than assuming all non-STAR stocks have bars up to `calendars/day.txt[-1]`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import baostock as bs
import numpy as np
import pandas as pd

QLIB_DATA_DIR = Path("~/.qlib/qlib_data/cn_data_full").expanduser()
BIN_FIELDS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "vwap",
    "volume",
    "amount",
    "factor",
    "adjclose",
    "change",
)
META_FILENAME = ".star_updater_meta.json"
STAR_INSTRUMENTS_REL = Path("instruments") / "star_market.txt"
ALL_INSTRUMENTS_REL = Path("instruments") / "all.txt"
CALENDAR_REL = Path("calendars") / "day.txt"
NAMES_FILENAME = "star_stock_names.json"
IPO_SKIP_DAYS = 5
DISCOVERY_INTERVAL_DAYS = 7


def bs_code_to_qlib(code: str) -> str:
    ex, num = code.strip().split(".")
    return f"{ex.upper()}{num}"


def qlib_to_bs_code(qcode: str) -> str:
    s = qcode.strip().upper()
    return f"{s[:2].lower()}.{s[2:]}"


def qlib_to_tx_code(qcode: str) -> str:
    return qcode.strip().lower()


def is_star_qlib_code(qcode: str) -> bool:
    s = qcode.strip().upper()
    return len(s) == 8 and s.startswith(("SH688", "SH689")) and s[2:].isdigit()


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _read_bin(path: Path) -> tuple[int, np.ndarray] | None:
    if not path.is_file() or path.stat().st_size < 4:
        return None
    arr = np.fromfile(path, dtype="<f")
    if arr.size < 1 or not np.isfinite(arr[0]):
        return None
    return int(round(float(arr[0]))), arr[1:].astype(np.float32, copy=True)


def _write_bin_atomic(path: Path, start_idx: int, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    payload = np.empty(len(values) + 1, dtype="<f")
    payload[0] = np.float32(start_idx)
    payload[1:] = np.asarray(values, dtype="<f")
    payload.tofile(tmp)
    os.replace(tmp, path)


def _read_calendar(qlib_dir: Path) -> list[str]:
    cal_path = qlib_dir / CALENDAR_REL
    if not cal_path.is_file():
        return []
    return [ln.strip() for ln in cal_path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_calendar(qlib_dir: Path, cal: list[str]) -> None:
    _write_text_atomic(qlib_dir / CALENDAR_REL, "\n".join(cal) + ("\n" if cal else ""))


def _read_instruments_file(path: Path) -> list[tuple[str, str, str]]:
    if not path.is_file():
        return []
    rows: list[tuple[str, str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) == 3:
            rows.append((parts[0].strip().upper(), parts[1].strip(), parts[2].strip()))
    return rows


def _write_instruments_file(path: Path, rows: list[tuple[str, str, str]]) -> None:
    lines = [f"{code}\t{s_dt}\t{e_dt}" for code, s_dt, e_dt in rows]
    _write_text_atomic(path, "\n".join(lines) + ("\n" if lines else ""))


def _load_updater_meta(qlib_dir: Path) -> dict[str, Any]:
    path = qlib_dir / META_FILENAME
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def _save_updater_meta(qlib_dir: Path, meta: dict[str, Any]) -> None:
    _write_text_atomic(qlib_dir / META_FILENAME, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")


def baostock_login_with_retry(
    max_attempts: int = 4,
    base_delay: float = 2.0,
    sleep_fn=None,
) -> None:
    """Log into BaoStock with exponential backoff on transient socket/login errors."""
    sleeper = sleep_fn or time.sleep
    last_err = ""
    for attempt in range(1, max(1, max_attempts) + 1):
        try:
            lg = bs.login()
            if lg.error_code == "0":
                return
            last_err = str(lg.error_msg or f"error_code={lg.error_code}")
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        try:
            bs.logout()
        except Exception:
            pass
        if attempt < max_attempts:
            delay = base_delay * (2 ** (attempt - 1))
            print(
                f"[STAR Updater][警告] BaoStock 登录失败（第 {attempt}/{max_attempts} 次：{last_err}），{delay:.0f}s 后重试...",
                file=sys.stderr,
                flush=True,
            )
            sleeper(delay)
    raise RuntimeError(f"BaoStock login failed after {max_attempts} attempts: {last_err}")


def fetch_baostock_bars_raw(
    bs_code: str,
    start_date: str,
    end_date: str,
    max_attempts: int = 3,
    sleep_fn=None,
) -> pd.DataFrame:
    """Fetch unadjusted daily bars + preclose from BaoStock (`adjustflag='3'`)."""
    sleeper = sleep_fn or time.sleep
    fields = "date,open,high,low,close,preclose,volume,amount,pctChg"
    rows: list[list[str]] = []
    last_err = ""
    for attempt in range(1, max(1, max_attempts) + 1):
        try:
            rs = bs.query_history_k_data_plus(
                bs_code,
                fields,
                start_date=start_date,
                end_date=end_date,
                frequency="d",
                adjustflag="3",
            )
            if rs.error_code == "0":
                batch_rows: list[list[str]] = []
                while rs.next():
                    batch_rows.append(rs.get_row_data())
                rows = batch_rows
                last_err = ""
                break
            last_err = str(getattr(rs, "error_msg", "") or f"error_code={rs.error_code}")
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        if attempt < max_attempts:
            sleeper(0.5 * attempt)
    if last_err:
        print(
            f"[STAR Updater][警告] BaoStock 拉取 {bs_code} ({start_date}~{end_date}) 失败：{last_err}",
            file=sys.stderr,
            flush=True,
        )
        raise RuntimeError(f"BaoStock query failed for {bs_code} ({start_date}~{end_date}): {last_err}")
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=fields.split(","))
    for col in ("open", "high", "low", "close", "preclose", "volume", "amount", "pctChg"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"]).copy()
    df = df[(df["volume"] > 0) & (df["close"] > 0)].copy()
    if df.empty:
        return df
    df["date"] = df["date"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    return df


def fetch_baostock_star_universe(day: str) -> dict[str, str]:
    """Query BaoStock `query_all_stock(day)` and return `{SH688xxx/SH689xxx: name}` for STAR Market."""
    rs = bs.query_all_stock(day=day)
    if rs.error_code != "0":
        raise RuntimeError(f"query_all_stock({day}) failed: {rs.error_msg or rs.error_code}")
    out: dict[str, str] = {}
    while rs.next():
        row = rs.get_row_data()
        if len(row) >= 3 and row[0].startswith(("sh.688", "sh.689")):
            qcode = bs_code_to_qlib(row[0])
            out[qcode] = row[2].strip()
    return out


def fetch_tencent_quotes(
    qcodes: list[str],
    batch_size: int = 60,
    timeout: float = 15.0,
) -> dict[str, dict[str, Any]]:
    """Fetch latest daily snapshot from Tencent quote API in batches.

    Properly handles STAR Market (`SH688*`/`SH689*`) reporting volume in shares
    versus main-board/ChiNext reporting volume in 100-share lots.
    """
    results: dict[str, dict[str, Any]] = {}
    for i in range(0, len(qcodes), batch_size):
        batch = qcodes[i : i + batch_size]
        query = ",".join(qlib_to_tx_code(c) for c in batch)
        url = f"https://qt.gtimg.cn/q={query}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_text = resp.read().decode("gbk", errors="ignore")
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
                close = float(parts[3])
                pre_close = float(parts[4])
                open_p = float(parts[5])
                raw_vol = float(parts[6])
                high = float(parts[33])
                low = float(parts[34])
                ts = parts[30].strip()
                pva = parts[35].split("/")
                amount = float(pva[2]) if len(pva) >= 3 and pva[2] else float(parts[37]) * 10000.0
                pct_chg = (
                    float(parts[32])
                    if parts[32]
                    else ((close / pre_close - 1.0) * 100.0 if pre_close > 0 else 0.0)
                )
            except (ValueError, IndexError):
                continue
            if len(ts) < 8:
                continue
            trade_date = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}"
            if qcode == "SH000300":
                vol_shares = raw_vol * 100.0
            else:
                # STAR Market (688xxx/689xxx) reports volume in shares; Main/ChiNext report in 100-share lots.
                if raw_vol > 0 and close > 0 and amount > 0:
                    ratio = (amount / raw_vol) / close
                    vol_shares = raw_vol * 100.0 if ratio > 20.0 else raw_vol
                elif is_star_qlib_code(qcode):
                    vol_shares = raw_vol
                else:
                    vol_shares = raw_vol * 100.0
            results[qcode] = {
                "name": parts[1].strip(),
                "date": trade_date,
                "open": open_p,
                "high": high,
                "low": low,
                "close": close,
                "pre_close": pre_close,
                "volume": vol_shares,
                "amount": amount,
                "pct_chg": pct_chg,
                "timestamp": ts,
            }
    return results


def _is_post_close_timestamp(ts: str) -> bool:
    """Return True iff Tencent quote timestamp `YYYYMMDDHHMMSS` is at or after 15:00."""
    s = (ts or "").strip()
    if not s or not s.isdigit() or len(s) < 12:
        return False
    hhmm = int(s[8:12])
    return hhmm >= 1500


def compute_normalized_bars(
    raw_bars: pd.DataFrame,
    anchor: dict[str, Any] | None,
) -> dict[str, dict[str, float]]:
    """Convert raw unadjusted bars into exact `cn_data_full` 10-field normalized bars.

    Parameters
    ----------
    raw_bars:
        Chronological DataFrame with columns `date, open, high, low, close, preclose, volume, amount, pctChg`.
        `volume` is in shares; `amount` is in yuan.
    anchor:
        Optional dict `{"date": str, "raw_close": float, "factor": float, "adj_scale": float}` from the
        last official bar in `cn_data_full`. If `None`, initializes a brand-new stock with day-0 `$close == 1.0`.
    """
    if raw_bars is None or raw_bars.empty:
        return {}

    bars = raw_bars.sort_values("date").reset_index(drop=True)
    if anchor is not None:
        anchor_date = str(anchor["date"])
        prev_raw_close = float(anchor["raw_close"])
        prev_factor = float(anchor["factor"])
        adj_scale = float(anchor["adj_scale"])
        bars = bars[bars["date"] > anchor_date]
        if bars.empty:
            return {}
    else:
        first_close = float(bars.iloc[0]["close"])
        if not (math.isfinite(first_close) and first_close > 0):
            return {}
        prev_raw_close = 0.0
        prev_factor = 1.0 / first_close
        adj_scale = first_close

    out: dict[str, dict[str, float]] = {}
    for row in bars.itertuples(index=False):
        d = str(row.date).strip()
        raw_open = float(row.open)
        raw_high = float(row.high)
        raw_low = float(row.low)
        raw_close = float(row.close)
        vol_shares = float(row.volume)
        amt_yuan = float(row.amount) if pd.notna(row.amount) and float(row.amount) > 0 else raw_close * vol_shares
        preclose = float(row.preclose) if hasattr(row, "preclose") and pd.notna(row.preclose) else np.nan
        pct_chg = float(row.pctChg) if hasattr(row, "pctChg") and pd.notna(row.pctChg) else np.nan

        if not (math.isfinite(raw_close) and raw_close > 0 and math.isfinite(vol_shares) and vol_shares > 0):
            continue

        # Preserve continuous post-adjusted price series across ex-dividend / split dates.
        if prev_raw_close > 0 and math.isfinite(preclose) and preclose > 0:
            if abs(preclose - prev_raw_close) / prev_raw_close > 1e-4:
                cur_factor = prev_factor * (prev_raw_close / preclose)
            else:
                cur_factor = prev_factor
        else:
            cur_factor = prev_factor

        raw_vwap = (amt_yuan / vol_shares) if (vol_shares > 0 and amt_yuan > 0) else raw_close
        open_norm = raw_open * cur_factor
        high_norm = raw_high * cur_factor
        low_norm = raw_low * cur_factor
        close_norm = raw_close * cur_factor
        vwap_norm = raw_vwap * cur_factor
        vol_norm = (vol_shares / 100.0) / cur_factor  # adjusted 100-share lots
        amt_k = amt_yuan / 1000.0                     # raw turnover in 千元
        adjclose_val = close_norm * adj_scale
        if prev_raw_close > 0:
            change_val = raw_close / prev_raw_close - 1.0
        elif math.isfinite(pct_chg):
            change_val = pct_chg / 100.0
        else:
            change_val = 0.0

        out[d] = {
            "open": open_norm,
            "high": high_norm,
            "low": low_norm,
            "close": close_norm,
            "vwap": vwap_norm,
            "volume": vol_norm,
            "amount": amt_k,
            "factor": cur_factor,
            "adjclose": adjclose_val,
            "change": change_val,
        }
        prev_raw_close = raw_close
        prev_factor = cur_factor

    return out


def _read_stock_anchor(
    feat_dir: Path,
    cal: list[str],
    max_cal_idx: int,
) -> tuple[int, dict[str, Any]] | None:
    """Read existing stock's anchor `(anchor_cal_idx, anchor_dict)` at or before `max_cal_idx`."""
    close_bin = _read_bin(feat_dir / "close.day.bin")
    factor_bin = _read_bin(feat_dir / "factor.day.bin")
    if close_bin is None or factor_bin is None:
        return None
    c_start, c_vals = close_bin
    f_start, f_vals = factor_bin
    adj_bin = _read_bin(feat_dir / "adjclose.day.bin")

    last_possible_idx = min(max_cal_idx, c_start + len(c_vals) - 1, f_start + len(f_vals) - 1)
    for cal_idx in range(last_possible_idx, max(c_start, f_start) - 1, -1):
        c_v = float(c_vals[cal_idx - c_start])
        f_v = float(f_vals[cal_idx - f_start])
        if math.isfinite(c_v) and c_v > 0 and math.isfinite(f_v) and f_v > 0:
            raw_close = c_v / f_v
            if adj_bin is not None:
                a_start, a_vals = adj_bin
                a_pos = cal_idx - a_start
                if 0 <= a_pos < len(a_vals) and math.isfinite(float(a_vals[a_pos])) and float(a_vals[a_pos]) > 0:
                    adj_scale = float(a_vals[a_pos]) / c_v
                else:
                    adj_scale = raw_close / c_v
            else:
                adj_scale = raw_close / c_v
            return cal_idx, {
                "date": cal[cal_idx],
                "raw_close": raw_close,
                "factor": f_v,
                "adj_scale": adj_scale,
            }
    return None


def merge_stock_bins(
    feat_dir: Path,
    date_to_idx: dict[str, int],
    norm_bars: dict[str, dict[str, float]],
    *,
    anchor_cal_idx: int | None,
    truncate_after_anchor: bool,
    pad_to_idx: int | None = None,
) -> tuple[int, int] | None:
    """Write normalized bars into calendar-aligned `.day.bin` files atomically.

    Preserves all historical values `<= anchor_cal_idx` bit-for-bit, pads suspended trading days
    with `NaN`, and optionally clears previously Tencent-patched slots `> anchor_cal_idx`.
    Returns `(start_idx, end_idx)` on success or `None` if no bars were written.
    """
    valid_items = [(date_to_idx[d], vals) for d, vals in norm_bars.items() if d in date_to_idx]
    valid_items.sort(key=lambda x: x[0])

    existing_bins: dict[str, tuple[int, np.ndarray] | None] = {
        field: _read_bin(feat_dir / f"{field}.day.bin") for field in BIN_FIELDS
    }
    close_existing = existing_bins["close"]

    if not valid_items:
        if close_existing is None or pad_to_idx is None:
            return None
        start_idx = close_existing[0]
        old_end_idx = start_idx + len(close_existing[1]) - 1
        if truncate_after_anchor and anchor_cal_idx is not None:
            keep_end_idx = min(old_end_idx, anchor_cal_idx)
        else:
            keep_end_idx = old_end_idx
        new_end_idx = max(keep_end_idx, pad_to_idx)
        if not truncate_after_anchor and new_end_idx <= old_end_idx:
            return start_idx, old_end_idx
        new_len = new_end_idx - start_idx + 1
    elif close_existing is not None:
        max_new_idx = valid_items[-1][0]
        start_idx = close_existing[0]
        old_end_idx = start_idx + len(close_existing[1]) - 1
        if truncate_after_anchor and anchor_cal_idx is not None:
            keep_end_idx = min(old_end_idx, anchor_cal_idx)
        else:
            keep_end_idx = old_end_idx
        target_end = max(max_new_idx, pad_to_idx) if pad_to_idx is not None else max_new_idx
        new_end_idx = max(keep_end_idx, target_end)
        new_len = new_end_idx - start_idx + 1
    else:
        min_new_idx = valid_items[0][0]
        max_new_idx = valid_items[-1][0]
        start_idx = min_new_idx
        new_end_idx = max(max_new_idx, pad_to_idx) if pad_to_idx is not None else max_new_idx
        new_len = new_end_idx - start_idx + 1
        keep_end_idx = start_idx - 1

    feat_dir.mkdir(parents=True, exist_ok=True)
    for field in BIN_FIELDS:
        buf = np.full(new_len, np.nan, dtype=np.float32)
        ex = existing_bins[field]
        if ex is not None and keep_end_idx >= start_idx:
            ex_start, ex_vals = ex
            ex_end = ex_start + len(ex_vals) - 1
            copy_s = max(start_idx, ex_start)
            copy_e = min(keep_end_idx, ex_end)
            if copy_e >= copy_s:
                buf[copy_s - start_idx : copy_e - start_idx + 1] = ex_vals[copy_s - ex_start : copy_e - ex_start + 1]
        for bar_idx, vals in valid_items:
            pos = bar_idx - start_idx
            if 0 <= pos < new_len:
                buf[pos] = np.float32(vals[field])
        _write_bin_atomic(feat_dir / f"{field}.day.bin", start_idx, buf)

    return start_idx, new_end_idx


def _update_instruments_files(
    qlib_dir: Path,
    star_rows: list[tuple[str, str, str]],
    updated_star_end: dict[str, str],
    new_star_entries: dict[str, tuple[str, str]],
    new_all_entries: dict[str, tuple[str, str]],
) -> None:
    """Update `instruments/star_market.txt` and STAR rows in `instruments/all.txt` safely."""
    # 1. instruments/star_market.txt
    seen_star: set[str] = set()
    next_star: list[tuple[str, str, str]] = []
    for code, s_dt, e_dt in star_rows:
        seen_star.add(code)
        new_e = updated_star_end.get(code, e_dt)
        next_star.append((code, s_dt, max(e_dt, new_e)))
    for code, (s_dt, e_dt) in sorted(new_star_entries.items()):
        if code not in seen_star:
            next_star.append((code, s_dt, e_dt))
    next_star.sort(key=lambda x: (x[0], x[1]))
    _write_instruments_file(qlib_dir / STAR_INSTRUMENTS_REL, next_star)

    # 2. instruments/all.txt (preserve ALL non-STAR instruments untouched!)
    all_path = qlib_dir / ALL_INSTRUMENTS_REL
    if all_path.is_file():
        all_rows = _read_instruments_file(all_path)
        seen_all: set[str] = set()
        next_all: list[tuple[str, str, str]] = []
        for code, s_dt, e_dt in all_rows:
            seen_all.add(code)
            if code in updated_star_end:
                next_all.append((code, s_dt, max(e_dt, updated_star_end[code])))
            elif code in new_all_entries:
                next_all.append((code, s_dt, max(e_dt, new_all_entries[code][1])))
            else:
                next_all.append((code, s_dt, e_dt))
        for code, (s_dt, e_dt) in sorted(new_all_entries.items()):
            if code not in seen_all:
                next_all.append((code, s_dt, e_dt))
        next_all.sort(key=lambda x: (x[0], x[1]))
        _write_instruments_file(all_path, next_all)


def update_star_data(
    target_date: str | None = None,
    qlib_dir: Path | str = QLIB_DATA_DIR,
    *,
    allow_tencent_patch: bool = True,
    discover_new: bool = False,
    max_stocks: int | None = None,
) -> dict[str, Any]:
    """Incrementally update STAR Market (`SH688*`/`SH689*`) bins, calendar & instruments.

    Returns a summary dict with `latest_date`, `baostock_latest_date`, `official_updated_stocks`,
    `new_stocks_added`, `tencent_patched_today`, `tencent_patched_stocks`, `baostock_available`,
    and `elapsed_sec`.
    """
    t0 = time.time()
    qdir = Path(qlib_dir).expanduser()
    target_dt = target_date or dt.date.today().isoformat()

    cal = _read_calendar(qdir)
    if not cal:
        raise FileNotFoundError(f"Missing or empty Qlib calendar: {qdir / CALENDAR_REL}")
    star_rows = _read_instruments_file(qdir / STAR_INSTRUMENTS_REL)
    if not star_rows:
        raise FileNotFoundError(f"Missing or empty STAR instruments file: {qdir / STAR_INSTRUMENTS_REL}")

    meta = _load_updater_meta(qdir)
    patched_dates: set[str] = set(meta.get("patched_dates") or [])
    official_cal = [d for d in cal if d not in patched_dates]
    prev_official_date = str(meta.get("official_end_date") or (official_cal[-1] if official_cal else cal[-1]))
    if prev_official_date not in cal:
        prev_official_date = official_cal[-1] if official_cal else cal[-1]

    prev_failed_codes: set[str] = {str(c).upper() for c in (meta.get("failed_codes") or [])}
    pending_ipos: dict[str, str] = {
        str(k).upper(): str(v) for k, v in (meta.get("pending_ipos") or {}).items()
    }

    # Active STAR stocks: end_date >= prev_max_star_end OR in failed_codes (preserves delisted stocks untouched)
    known_star_codes = {code for code, _, _ in star_rows}
    prev_max_star_end = max(e_dt for _, _, e_dt in star_rows)
    active_star_codes = sorted(
        {code for code, _, e_dt in star_rows if e_dt >= prev_max_star_end}
        | (prev_failed_codes & known_star_codes)
    )
    if max_stocks is not None and max_stocks > 0:
        active_star_codes = active_star_codes[:max_stocks]

    names_path = qdir / NAMES_FILENAME
    stock_names: dict[str, str] = {}
    if names_path.is_file():
        try:
            stock_names = json.loads(names_path.read_text(encoding="utf-8"))
        except Exception:
            stock_names = {}

    baostock_available = True
    baostock_error = ""
    bs_latest_date = prev_official_date
    bs_new_dates: list[str] = []
    official_updated_stocks = 0
    new_stocks_added = 0
    updated_star_end: dict[str, str] = {}
    new_star_entries: dict[str, tuple[str, str]] = {}
    new_all_entries: dict[str, tuple[str, str]] = {}
    failed_codes: set[str] = set(prev_failed_codes)
    bs_logged_in = False

    # 1. Official BaoStock incremental update
    try:
        try:
            baostock_login_with_retry()
            bs_logged_in = True
            probe_start = (dt.date.fromisoformat(prev_official_date) - dt.timedelta(days=14)).isoformat()
            probe_df = fetch_baostock_bars_raw("sh.000300", probe_start, target_dt)
            if not probe_df.empty:
                probe_dates = sorted(probe_df["date"].unique().tolist())
                bs_latest_date = probe_dates[-1]
                bs_new_dates = [d for d in probe_dates if prev_official_date < d <= target_dt]
        except Exception as exc:
            baostock_available = False
            baostock_error = str(exc)
            print(
                f"[STAR Updater][警告] BaoStock 不可用（{baostock_error}），尝试保留本地数据并视情况用腾讯收盘价补齐。",
                file=sys.stderr,
                flush=True,
            )

        need_official_sync = baostock_available and (
            bool(bs_new_dates)
            or any(d <= bs_latest_date for d in patched_dates)
            or bool(prev_failed_codes)
            or bool(pending_ipos)
        )
        if need_official_sync:
            # Append new official trading dates to calendar BEFORE writing bins
            cal_set = set(cal)
            added_cal = [d for d in bs_new_dates if d not in cal_set]
            if added_cal:
                cal = sorted(cal_set | set(added_cal))
                _write_calendar(qdir, cal)
            date_to_idx = {d: i for i, d in enumerate(cal)}
            prev_official_idx = date_to_idx[prev_official_date]
            bs_latest_idx = date_to_idx[bs_latest_date]

            # Optional weekly discovery of newly listed SH688* / SH689* stocks
            last_disc = meta.get("last_discovery_date")
            should_discover = discover_new or (
                max_stocks is None
                and (
                    not last_disc
                    or (dt.date.fromisoformat(bs_latest_date) - dt.date.fromisoformat(str(last_disc))).days
                    >= DISCOVERY_INTERVAL_DAYS
                )
            )
            new_ipo_codes: list[str] = []
            if should_discover:
                try:
                    live_star = fetch_baostock_star_universe(bs_latest_date)
                    if live_star:
                        stock_names.update(live_star)
                        new_ipo_codes = sorted(
                            c for c in live_star if c not in known_star_codes and c not in pending_ipos
                        )
                        meta["last_discovery_date"] = bs_latest_date
                        print(
                            f"[STAR Updater] 发现科创板活跃标的 {len(live_star)} 只（新上市候选 {len(new_ipo_codes)} 只）。",
                            file=sys.stderr,
                            flush=True,
                        )
                except Exception as exc:
                    print(f"[STAR Updater][警告] 新股发现失败（跳过）：{exc}", file=sys.stderr, flush=True)

            total_n = len(active_star_codes)
            print(
                f"[STAR Updater] BaoStock 增量更新 {total_n} 只科创板股票（{prev_official_date} -> {bs_latest_date}）...",
                file=sys.stderr,
                flush=True,
            )
            for idx, qcode in enumerate(active_star_codes, start=1):
                feat_dir = qdir / "features" / qcode.lower()
                anchor_res = _read_stock_anchor(feat_dir, cal, prev_official_idx)
                if anchor_res is None:
                    failed_codes.add(qcode)
                    print(
                        f"[STAR Updater][警告] 读取 {qcode} 锚点失败（保持原结束日期，下次重试）。",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue
                anchor_idx, anchor_info = anchor_res
                anchor_date = str(anchor_info["date"])

                try:
                    df_raw = fetch_baostock_bars_raw(qlib_to_bs_code(qcode), anchor_date, bs_latest_date)
                except Exception as exc:
                    failed_codes.add(qcode)
                    print(
                        f"[STAR Updater][警告] 拉取 {qcode} 失败（保持原结束日期，下次重试）：{exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue

                # Sanity-check anchor overlap price
                if not df_raw.empty:
                    overlap = df_raw[df_raw["date"] == anchor_date]
                    if not overlap.empty:
                        bs_anchor_px = float(overlap.iloc[0]["close"])
                        qlib_anchor_px = float(anchor_info["raw_close"])
                        if qlib_anchor_px > 0 and abs(bs_anchor_px - qlib_anchor_px) / qlib_anchor_px > 0.02:
                            print(
                                f"[STAR Updater][警告] {qcode} 锚点 {anchor_date} 价格偏差较大 "
                                f"(BaoStock={bs_anchor_px:.2f} vs Qlib={qlib_anchor_px:.2f})",
                                file=sys.stderr,
                                flush=True,
                            )

                norm_bars = compute_normalized_bars(df_raw, anchor_info)
                written = merge_stock_bins(
                    feat_dir,
                    date_to_idx,
                    norm_bars,
                    anchor_cal_idx=anchor_idx,
                    truncate_after_anchor=bool(patched_dates),
                    pad_to_idx=bs_latest_idx,
                )
                failed_codes.discard(qcode)
                updated_star_end[qcode] = bs_latest_date
                if written is not None:
                    official_updated_stocks += 1

                if idx % 100 == 0 or idx == total_n:
                    print(
                        f"[STAR Updater] 进度 {idx}/{total_n}（已更新 {official_updated_stocks} 只，耗时 {time.time() - t0:.1f}s）",
                        file=sys.stderr,
                        flush=True,
                    )

            # Initialize & update pending/newly-discovered IPO stocks
            ipo_candidates = sorted((set(pending_ipos.keys()) | set(new_ipo_codes)) - known_star_codes)
            if ipo_candidates:
                default_ipo_start = (dt.date.fromisoformat(bs_latest_date) - dt.timedelta(days=365)).isoformat()
                for qcode in ipo_candidates:
                    ipo_probe_start = pending_ipos.get(qcode, default_ipo_start)
                    try:
                        df_ipo = fetch_baostock_bars_raw(qlib_to_bs_code(qcode), ipo_probe_start, bs_latest_date)
                    except Exception as exc:
                        failed_codes.add(qcode)
                        pending_ipos.setdefault(qcode, ipo_probe_start)
                        print(
                            f"[STAR Updater][警告] 拉取新股 {qcode} 失败（已登记待重试队列，将在下次重试）：{exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                        continue
                    failed_codes.discard(qcode)
                    if df_ipo.empty:
                        continue
                    norm_bars = compute_normalized_bars(df_ipo, anchor=None)
                    if not norm_bars:
                        continue
                    bar_dates = sorted(d for d in norm_bars if d in date_to_idx)
                    if not bar_dates:
                        continue
                    feat_dir = qdir / "features" / qcode.lower()
                    written = merge_stock_bins(
                        feat_dir,
                        date_to_idx,
                        norm_bars,
                        anchor_cal_idx=None,
                        truncate_after_anchor=False,
                        pad_to_idx=bs_latest_idx,
                    )
                    if written is not None:
                        new_all_entries[qcode] = (bar_dates[0], bs_latest_date)
                        # Match cn_data_full `skip IPO 5d` convention in star_market.txt
                        if len(bar_dates) > IPO_SKIP_DAYS:
                            new_star_entries[qcode] = (bar_dates[IPO_SKIP_DAYS], bs_latest_date)
                            pending_ipos.pop(qcode, None)
                            new_stocks_added += 1
                            active_star_codes.append(qcode)
                        else:
                            pending_ipos[qcode] = bar_dates[0]

            if updated_star_end or new_star_entries or new_all_entries:
                _update_instruments_files(qdir, star_rows, updated_star_end, new_star_entries, new_all_entries)
                star_rows = _read_instruments_file(qdir / STAR_INSTRUMENTS_REL)
            if stock_names:
                _write_text_atomic(names_path, json.dumps(stock_names, ensure_ascii=False, indent=2))

            if not failed_codes:
                patched_dates = {d for d in patched_dates if d > bs_latest_date}
                prev_official_date = bs_latest_date
            meta["official_end_date"] = prev_official_date
            meta["patched_dates"] = sorted(patched_dates)
            meta["failed_codes"] = sorted(failed_codes)
            meta["pending_ipos"] = dict(sorted(pending_ipos.items()))
            _save_updater_meta(qdir, meta)
    finally:
        if bs_logged_in:
            try:
                bs.logout()
            except Exception:
                pass

    # 2. Optional Tencent post-close patch when target_dt > prev_official_date (15:00-18:00 window)
    tencent_patched_today = False
    tencent_patched_stocks = 0
    tencent_error = ""

    if allow_tencent_patch and target_dt > prev_official_date:
        try:
            quotes = fetch_tencent_quotes(active_star_codes)
        except Exception as exc:
            quotes = {}
            tencent_error = str(exc)
            print(
                f"[STAR Updater][警告] 腾讯盘后行情拉取失败（{tencent_error}），使用最新官方数据至 {prev_official_date}。",
                file=sys.stderr,
                flush=True,
            )

        if quotes:
            # Verify Tencent quotes are for target_dt AND after 15:00 close AND continuous with prev_official_date
            cal = _read_calendar(qdir)
            date_to_idx = {d: i for i, d in enumerate(cal)}
            prev_official_idx = date_to_idx[prev_official_date]

            today_quotes = {
                code: q
                for code, q in quotes.items()
                if q.get("date") == target_dt
                and _is_post_close_timestamp(str(q.get("timestamp") or ""))
                and float(q.get("close") or 0) > 0
                and float(q.get("volume") or 0) > 0
                and float(q.get("pre_close") or 0) > 0
            }
            if len(today_quotes) >= max(1, min(10, len(active_star_codes) // 2)):
                # Check continuity on up to 5 anchor stocks so we never patch across a missing trading day
                checked = 0
                matched = 0
                for qcode in active_star_codes:
                    if qcode not in today_quotes:
                        continue
                    anchor_res = _read_stock_anchor(qdir / "features" / qcode.lower(), cal, prev_official_idx)
                    if anchor_res is None:
                        continue
                    _, anchor_info = anchor_res
                    checked += 1
                    q_pre = float(today_quotes[qcode]["pre_close"])
                    prev_px = float(anchor_info["raw_close"])
                    if prev_px > 0 and abs(q_pre - prev_px) / prev_px <= 0.005:
                        matched += 1
                    if checked >= 5:
                        break

                if checked > 0 and matched >= max(1, (checked + 1) // 2):
                    if target_dt not in date_to_idx:
                        cal = sorted(set(cal) | {target_dt})
                        _write_calendar(qdir, cal)
                        date_to_idx = {d: i for i, d in enumerate(cal)}

                    tx_updated_end: dict[str, str] = {}
                    for qcode, q in today_quotes.items():
                        feat_dir = qdir / "features" / qcode.lower()
                        anchor_res = _read_stock_anchor(feat_dir, cal, prev_official_idx)
                        if anchor_res is None:
                            continue
                        anchor_idx, anchor_info = anchor_res
                        bar_df = pd.DataFrame(
                            [
                                {
                                    "date": target_dt,
                                    "open": q["open"],
                                    "high": q["high"],
                                    "low": q["low"],
                                    "close": q["close"],
                                    "preclose": q["pre_close"],
                                    "volume": q["volume"],
                                    "amount": q["amount"],
                                    "pctChg": q["pct_chg"],
                                }
                            ]
                        )
                        norm_bars = compute_normalized_bars(bar_df, anchor_info)
                        if not norm_bars:
                            continue
                        written = merge_stock_bins(
                            feat_dir,
                            date_to_idx,
                            norm_bars,
                            anchor_cal_idx=anchor_idx,
                            truncate_after_anchor=False,
                        )
                        if written is not None:
                            tencent_patched_stocks += 1
                            tx_updated_end[qcode] = target_dt

                    if tencent_patched_stocks > 0:
                        tencent_patched_today = True
                        patched_dates.add(target_dt)
                        for qcode in active_star_codes:
                            if qcode not in tx_updated_end and qcode not in failed_codes:
                                tx_updated_end[qcode] = target_dt
                        _update_instruments_files(qdir, star_rows, tx_updated_end, {}, {})
                        meta["official_end_date"] = prev_official_date
                        meta["patched_dates"] = sorted(patched_dates)
                        _save_updater_meta(qdir, meta)
                        print(
                            f"[STAR Updater] 腾讯盘后补齐 {target_dt} 完成：{tencent_patched_stocks} 只。",
                            file=sys.stderr,
                            flush=True,
                        )
                else:
                    print(
                        f"[STAR Updater][警告] 腾讯昨收与本地 {prev_official_date} 收盘价连续性校验未通过"
                        f"（{matched}/{checked}），可能中间缺失官方交易日，跳过今日补齐。",
                        file=sys.stderr,
                        flush=True,
                    )

    cal_final = _read_calendar(qdir)
    latest_date = cal_final[-1] if cal_final else prev_official_date

    if not baostock_available and not tencent_patched_today and latest_date < target_dt:
        raise RuntimeError(
            f"BaoStock 不可用且腾讯行情未能补齐今日({target_dt})科创板数据"
            f"（本地最新={latest_date}，BaoStock={baostock_error}，Tencent={tencent_error or '无有效收盘快照'}）"
        )

    elapsed = round(time.time() - t0, 2)
    return {
        "latest_date": latest_date,
        "baostock_latest_date": bs_latest_date,
        "baostock_available": baostock_available,
        "official_updated_stocks": official_updated_stocks,
        "new_stocks_added": new_stocks_added,
        "tencent_patched_today": tencent_patched_today,
        "tencent_patched_stocks": tencent_patched_stocks,
        "elapsed_sec": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Incrementally update STAR Market Qlib data")
    parser.add_argument("--date", default=None, help="Target date YYYY-MM-DD (default: today)")
    parser.add_argument("--qlib-dir", type=Path, default=QLIB_DATA_DIR, help="Qlib cn_data_full directory")
    parser.add_argument("--no-tencent-patch", action="store_true", help="Disable Tencent post-close patch")
    parser.add_argument("--discover-new", action="store_true", help="Force BaoStock query_all_stock to discover new STAR IPOs")
    parser.add_argument("--max-stocks", type=int, default=None, help="Optional limit for testing")
    args = parser.parse_args()

    info = update_star_data(
        target_date=args.date,
        qlib_dir=args.qlib_dir,
        allow_tencent_patch=not args.no_tencent_patch,
        discover_new=args.discover_new,
        max_stocks=args.max_stocks,
    )
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
