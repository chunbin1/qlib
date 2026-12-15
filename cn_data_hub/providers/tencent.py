"""Tencent provider: ``newfqkline/get`` raw bars (+ ``row[6]`` corporate actions, qfq fallback),
``qt.gtimg.cn`` snapshots and the STAR range-scan universe. Zero-key backbone / cross-checker.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date as _date
from datetime import datetime, timedelta
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from ..adjust import derive_preclose, detect_unannotated_split, round_half_up
from ..calendar import cn_now, is_bar_final, is_post_close_timestamp
from ..codes import board as board_of
from ..codes import is_index, normalize_code, normalize_volume_to_shares, to_tencent
from ..schema import BarsResult, InstrumentInfo, Snapshot, empty_bars, validate_raw_bars
from ..universe import is_st_name, star_scan_codes
from .base import BaseProvider, Capability, NotSupported, ProviderError

log = logging.getLogger("cn_data_hub.tencent")

TX_KLINE_URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
TX_QUOTE_URL = "https://qt.gtimg.cn/q="
SOURCE_KLINE = "tencent_kline"
SOURCE_QUOTE = "tencent_quote"

_DIV_RE = re.compile(r"派\s*([0-9]+(?:\.[0-9]+)?)")
_SONG_RE = re.compile(r"送\s*([0-9]+(?:\.[0-9]+)?)")
_ZHUAN_RE = re.compile(r"转(?:增)?\s*([0-9]+(?:\.[0-9]+)?)")
_RIGHTS_RE = re.compile(r"配\s*([0-9]+(?:\.[0-9]+)?)")
_RIGHTS_PX_RE = re.compile(r"配股价\s*([0-9]+(?:\.[0-9]+)?)")
_URL_RE = re.compile(r"https?://\S+")

HttpGet = Callable[..., str]


def parse_corp_action(corp_meta: Any) -> dict[str, float] | None:
    """Parse a Tencent ``row[6]`` dict (``FHcontent``/``fh_sh``) into per-share terms, or None if unusable."""
    if not isinstance(corp_meta, dict) or not corp_meta:
        return None
    content = str(corp_meta.get("FHcontent") or "").strip()
    fh_sh_raw = corp_meta.get("fh_sh")

    div_per_10 = 0.0
    m = _DIV_RE.search(content)
    if m:
        div_per_10 = float(m.group(1))
    elif fh_sh_raw not in (None, ""):
        try:
            div_per_10 = float(fh_sh_raw)
        except (TypeError, ValueError):
            div_per_10 = 0.0
    song = float(m.group(1)) if (m := _SONG_RE.search(content)) else 0.0
    zhuan = float(m.group(1)) if (m := _ZHUAN_RE.search(content)) else 0.0
    rights = float(m.group(1)) if (m := _RIGHTS_RE.search(content)) else 0.0
    rights_px = float(m.group(1)) if (m := _RIGHTS_PX_RE.search(content)) else 0.0

    if div_per_10 == 0.0 and song == 0.0 and zhuan == 0.0 and rights == 0.0:
        return None
    if rights > 0.0 and rights_px <= 0.0:
        return None
    return {
        "div_ps": div_per_10 / 10.0,
        "bonus_ps": (song + zhuan) / 10.0,
        "rights_ps": rights / 10.0,
        "rights_px": rights_px,
    }


_thread_local = threading.local()


def _default_http_get(url: str, params: dict[str, str] | None = None, timeout: float = 12.0, encoding: str = "utf-8") -> str:
    import requests

    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(
            {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)", "Referer": "https://gu.qq.com/"}
        )
        _thread_local.session = sess
    r = sess.get(url, params=params, timeout=timeout)
    if r.status_code != 200:
        raise ProviderError(f"HTTP {r.status_code}")
    return r.content.decode(encoding, errors="ignore")


def _f(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def parse_quote_text(text: str) -> dict[str, dict[str, Any]]:
    """Parse ``qt.gtimg.cn`` text into ``{QLIBCODE: fields}``; unlisted/short lines are skipped."""
    out: dict[str, dict[str, Any]] = {}
    for line in text.strip().splitlines():
        if '="' not in line:
            continue
        prefix, body = line.split('="', 1)
        tx = prefix.split("v_")[-1].strip()
        try:
            code = normalize_code(tx)
        except ValueError:
            continue
        parts = body.rstrip('";').split("~")
        if len(parts) < 38:
            continue
        close, pre, op, raw_vol = _f(parts[3]), _f(parts[4]), _f(parts[5]), _f(parts[6])
        high, low = _f(parts[33]), _f(parts[34])
        pva = parts[35].split("/")
        amount = _f(pva[2]) if len(pva) >= 3 and pva[2] else _f(parts[37]) * 10000.0
        pct = _f(parts[32]) if parts[32] else ((close / pre - 1.0) * 100.0 if pre > 0 else 0.0)
        out[code] = {
            "name": parts[1].strip(),
            "ts": parts[30].strip(),
            "open": op,
            "high": high,
            "low": low,
            "close": close,
            "pre_close": pre,
            "raw_vol": raw_vol,
            "amount": amount,
            "pct": pct,
        }
    return out


class TencentProvider(BaseProvider):
    name = "tencent"
    capabilities = frozenset({Capability.BARS, Capability.SNAPSHOT, Capability.CALENDAR, Capability.UNIVERSE})

    def __init__(
        self,
        *,
        http_get: HttpGet | None = None,
        max_workers: int = 16,
        timeout: float = 12.0,
        max_attempts: int = 3,
        sleep: Callable[[float], None] = time.sleep,
        lookback_days: int = 20,
        batch_size: int = 60,
    ):
        self._http_get: HttpGet = http_get or _default_http_get
        self.max_workers = max_workers
        self.timeout = timeout
        self.max_attempts = max_attempts
        self._sleep = sleep
        self.lookback_days = lookback_days
        self.batch_size = batch_size

    def available(self) -> bool:
        return True

    # ------------------------------------------------------------------ kline
    def _kline_rows(self, code: str, start: str, end: str, mode: str = "") -> list[list[Any]]:
        tx = to_tencent(code)
        d0, d1 = _date.fromisoformat(start), _date.fromisoformat(end)
        rows: list[list[Any]] = []
        cur_end = d1
        while True:
            cur_start = max(d0, cur_end - timedelta(days=440))
            rows.extend(self._kline_window(tx, cur_start.isoformat(), cur_end.isoformat(), mode))
            if cur_start <= d0:
                break
            cur_end = cur_start - timedelta(days=1)
        by_date: dict[str, list[Any]] = {}
        for r in rows:
            by_date[str(r[0]).strip()] = r
        return [by_date[k] for k in sorted(by_date)]

    def _kline_window(self, tx: str, start: str, end: str, mode: str) -> list[list[Any]]:
        params = {"_var": "kline_day", "param": f"{tx},day,{start},{end},320,{mode}", "r": "0.5"}
        last_err = ""
        payload: Any = None
        for attempt in range(max(1, self.max_attempts)):
            try:
                text = self._http_get(TX_KLINE_URL, params, self.timeout)
                idx = text.find("={")
                if idx < 0:
                    raise ProviderError("missing JSON assignment in kline response")
                payload = json.loads(text[idx + 1 :])
                if not isinstance(payload, dict):
                    raise ProviderError("unexpected kline payload type")
                last_err = ""
                break
            except Exception as exc:  # noqa: BLE001
                last_err = f"{type(exc).__name__}: {_URL_RE.sub('<url>', str(exc))[:120]}"
                payload = None
                if attempt < self.max_attempts - 1:
                    self._sleep(0.35 * (attempt + 1))
        if payload is None:
            raise ProviderError(f"tencent kline failed for {tx} (mode={mode!r}): {last_err}")
        d = payload.get("data", {})
        d = d.get(tx, {}) if isinstance(d, dict) else {}
        if not isinstance(d, dict):
            return []
        if mode == "qfq":
            day_rows = d.get("qfqday") or d.get("day") or []
        elif mode == "hfq":
            day_rows = d.get("hfqday") or d.get("day") or []
        else:
            day_rows = d.get("day") or []
        return [r for r in day_rows if isinstance(r, list) and len(r) >= 6 and start <= str(r[0]).strip() <= end]

    def _parse_rows(
        self, code: str, rows: list[list[Any]], now: datetime
    ) -> tuple[pd.DataFrame, list[dict[str, Any]], set[str]]:
        """Return ``(frame, corp_actions, unparsed_action_dates)``; raises ValueError on unit ambiguity."""
        recs: list[dict[str, Any]] = []
        actions: list[dict[str, Any]] = []
        unparsed: set[str] = set()
        for row in rows:
            d = str(row[0]).strip()
            op, cl, hi, lo, vol_raw = _f(row[1]), _f(row[2]), _f(row[3]), _f(row[4]), _f(row[5])
            if not (math.isfinite(cl) and cl > 0 and math.isfinite(vol_raw) and vol_raw > 0):
                continue
            flag = len(row) > 9 and str(row[9]).strip() != ""
            if not is_bar_final(d, now, flag):
                continue
            amt_wan = _f(row[8]) if len(row) > 8 and row[8] not in ("", None) else float("nan")
            amt = amt_wan * 10000.0 if math.isfinite(amt_wan) and amt_wan >= 0 else float("nan")
            try:
                shares, _m = normalize_volume_to_shares(code, vol_raw, cl, amt if math.isfinite(amt) else None, lo, hi)
            except ValueError as exc:
                raise ValueError(f"{d}: {exc}") from None
            if not (math.isfinite(amt) and amt > 0):
                amt = cl * shares
            meta = row[6] if len(row) > 6 and isinstance(row[6], dict) else {}
            if meta:
                cqr = str(meta.get("cqr") or "").strip()
                if not cqr or cqr == d:
                    act = parse_corp_action(meta)
                    if act is not None:
                        actions.append({"ex_date": d, **act})
                    else:
                        unparsed.add(d)
            recs.append(
                {
                    "date": d,
                    "open": op if math.isfinite(op) and op > 0 else cl,
                    "high": hi if math.isfinite(hi) and hi > 0 else cl,
                    "low": lo if math.isfinite(lo) and lo > 0 else cl,
                    "close": cl,
                    "preclose": np.nan,
                    "volume": shares,
                    "amount": amt,
                    "source": SOURCE_KLINE,
                    "preclose_source": "",
                    "is_final": True,
                }
            )
        if not recs:
            return empty_bars(), actions, unparsed
        return pd.DataFrame(recs), actions, unparsed

    def _fetch_code(self, code: str, start: str, end: str, now: datetime) -> pd.DataFrame:
        fetch_start = (_date.fromisoformat(start) - timedelta(days=self.lookback_days)).isoformat()
        rows = self._kline_rows(code, fetch_start, end, "")
        df, actions, unparsed = self._parse_rows(code, rows, now)
        if df.empty:
            return empty_bars()
        df = derive_preclose(df, actions)
        if not is_index(code):
            fallback = set(unparsed) | set(detect_unannotated_split(df, code))
            fallback &= set(df["date"])
            # an unparsed / unannotated date is only "unresolved" if derive_preclose left prev_close there
            fallback = {d for d in fallback if df.loc[df["date"] == d, "preclose_source"].iloc[0] != "corp_action"}
            if fallback:
                df = self._apply_qfq(code, df, fallback, fetch_start, end)
        df = df[df["date"] >= start].reset_index(drop=True)
        if df.empty:
            return empty_bars()
        return validate_raw_bars(df)

    def _apply_qfq(self, code: str, df: pd.DataFrame, dates: set[str], start: str, end: str) -> pd.DataFrame:
        rows = self._kline_rows(code, start, end, "qfq")
        q = {str(r[0]).strip(): _f(r[2]) for r in rows}
        out = df.copy()
        date_list = out["date"].tolist()
        for d in sorted(dates):
            i = date_list.index(d)
            if i == 0:
                continue
            qprev, qcur = q.get(date_list[i - 1], float("nan")), q.get(d, float("nan"))
            if not (math.isfinite(qprev) and qprev > 0 and math.isfinite(qcur) and qcur > 0):
                raise ProviderError(f"{code} {d}: corporate action unresolved (no qfq reference)")
            close = float(out.at[i, "close"])
            pre = round_half_up(qprev * close / qcur, 2)
            if pre > 0:
                out.at[i, "preclose"] = pre
                out.at[i, "preclose_source"] = "qfq_fallback"
        return out

    # ------------------------------------------------------------------ Provider API
    def fetch_bars(
        self, codes: Sequence[str], start: str, end: str, *, now: datetime | None = None
    ) -> BarsResult:
        now = now or cn_now()
        res = BarsResult()
        codes = [normalize_code(c) for c in codes]

        def work(c: str) -> tuple[str, pd.DataFrame | None, str]:
            try:
                return c, self._fetch_code(c, start, end, now), ""
            except Exception as exc:  # noqa: BLE001 - per-code isolation
                return c, None, f"{type(exc).__name__}: {_URL_RE.sub('<url>', str(exc))[:200]}"

        with ThreadPoolExecutor(max_workers=max(1, min(self.max_workers, len(codes) or 1))) as ex:
            for c, df, err in ex.map(work, codes):
                if df is None:
                    res.failed[c] = err
                else:
                    res.bars[c] = df
                    if not df.empty:
                        res.source_by_code[c] = SOURCE_KLINE
        return res

    # -- quotes ------------------------------------------------------------------------
    def _quote_batches(self, codes: Sequence[str]) -> tuple[dict[str, dict[str, Any]], int, int]:
        batches = [list(codes[i : i + self.batch_size]) for i in range(0, len(codes), self.batch_size)]
        merged: dict[str, dict[str, Any]] = {}
        ok = 0

        def work(batch: list[str]) -> dict[str, dict[str, Any]] | None:
            url = TX_QUOTE_URL + ",".join(to_tencent(c) for c in batch)
            for attempt in range(max(1, self.max_attempts)):
                try:
                    return parse_quote_text(self._http_get(url, None, self.timeout, "gbk"))
                except Exception:  # noqa: BLE001
                    if attempt < self.max_attempts - 1:
                        self._sleep(0.35 * (attempt + 1))
            return None

        with ThreadPoolExecutor(max_workers=max(1, min(8, len(batches) or 1))) as ex:
            for got in ex.map(work, batches):
                if got is not None:
                    ok += 1
                    merged.update(got)
        return merged, ok, len(batches)

    def fetch_snapshots(self, codes: Sequence[str]) -> dict[str, Snapshot]:
        codes = [normalize_code(c) for c in dict.fromkeys(codes)]
        if not codes:
            return {}
        quotes, ok, total = self._quote_batches(codes)
        if total and ok == 0:
            raise ProviderError("tencent quote: all batches failed")
        out: dict[str, Snapshot] = {}
        for code in codes:
            q = quotes.get(code)
            if q is None:
                continue
            ts = str(q["ts"])
            if len(ts) < 8 or not ts[:8].isdigit():
                continue
            close, raw_vol = q["close"], q["raw_vol"]
            if not (math.isfinite(close) and close > 0 and math.isfinite(raw_vol) and raw_vol > 0):
                continue
            amount = q["amount"] if math.isfinite(q["amount"]) and q["amount"] > 0 else None
            try:
                shares, _m = normalize_volume_to_shares(code, raw_vol, close, amount, q["low"], q["high"])
            except ValueError as exc:
                log.warning("snapshot %s rejected: %s", code, exc)
                continue
            out[code] = Snapshot(
                code=code,
                name=q["name"],
                date=f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}",
                timestamp=ts,
                open=q["open"],
                high=q["high"],
                low=q["low"],
                close=close,
                preclose=q["pre_close"],
                volume=shares,
                amount=amount if amount is not None else close * shares,
                pct_chg=q["pct"],
                is_post_close=is_post_close_timestamp(ts),
            )
        return out

    def fetch_trading_days(self, start: str, end: str) -> list[str]:
        now = cn_now()
        df = self._fetch_code("SH000300", start, end, now)
        days = set(df["date"].tolist()) if not df.empty else set()
        try:
            snap = self.fetch_snapshots(["SH000300"]).get("SH000300")
        except ProviderError:
            snap = None
        if snap is not None and snap.is_post_close and snap.volume > 0 and start <= snap.date <= end:
            days.add(snap.date)
        return sorted(d for d in days if start <= d <= end)

    def fetch_universe(self, board: str = "star") -> dict[str, InstrumentInfo]:
        if board != "star":
            raise NotSupported("tencent universe supports only board='star'")
        codes = star_scan_codes()
        quotes, ok, total = self._quote_batches(codes)
        if ok < total:
            raise ProviderError(f"tencent range scan incomplete ({ok}/{total} batches)")
        out: dict[str, InstrumentInfo] = {}
        for code, q in quotes.items():
            if not q["name"] or not (q["close"] > 0 or q["pre_close"] > 0):
                continue
            out[code] = InstrumentInfo(
                code=code, name=q["name"], list_date=None, is_st=is_st_name(q["name"]), board=board_of(code)
            )
        return dict(sorted(out.items()))
