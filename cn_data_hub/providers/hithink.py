"""Hithink Financial-API provider (primary when ``HITHINK_FINANCE_API_KEY`` is configured).

* whole-market ``daily-k-10d`` parquet dump (shares / yuan, finalised days only) for small gaps,
  ``historical-batch`` (<=10 codes / request) or the full ``daily-k`` dump for larger gaps;
* ``adjustment-factors`` dump -> exchange ex-rights ``preclose`` via :func:`cn_data_hub.adjust.derive_preclose`;
* ``a-share-index/prices/historical`` (intraday today filtered), ``calendar/trading-days``, ``meta/tickers/list``.

Secrets: the API key and presigned dump URLs are never logged, persisted or put in exception texts.
"""

from __future__ import annotations

import io
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date as _date
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..adjust import derive_preclose
from ..calendar import CN_TZ, cn_now, is_bar_final
from ..codes import board as board_of
from ..codes import from_ths, is_index, normalize_code, to_ths
from ..schema import BarsResult, InstrumentInfo, empty_bars, validate_raw_bars
from ..universe import is_st_name
from .base import BaseProvider, Capability, ProviderAuthError, ProviderError, ProviderNotReady

log = logging.getLogger("cn_data_hub.hithink")

BASE_URL = "https://fuyao.aicubes.cn"
KEY_ENV = "HITHINK_FINANCE_API_KEY"
CREDENTIALS_PATH = Path("~/.config/hithink-finance/credentials.env")
SOURCE = "hithink"

AUTH_CODES = (2001, 2002, 2003, 2004)
NOT_READY_CODES = (3002, 4040)
RATE_LIMIT_CODE = 4001
BACKOFF_SECONDS = (1.0, 2.0, 4.0)
DUMP_TTL_SEC = 600.0
FULL_DUMP_MIN_CODES = 1500

_URL_RE = re.compile(r"https?://\S+")

HttpGet = Callable[[str, Mapping[str, Any] | None, Mapping[str, str], float], Any]
Download = Callable[[str, float], bytes]


def load_api_key(env: Mapping[str, str] | None = None, credentials_path: Path | str | None = None) -> str | None:
    """``HITHINK_FINANCE_API_KEY`` from ``env`` (default ``os.environ``), else ``credentials.env`` (KEY=VALUE)."""
    env = os.environ if env is None else env
    v = str(env.get(KEY_ENV, "") or "").strip()
    if v:
        return v
    path = Path(credentials_path).expanduser() if credentials_path is not None else CREDENTIALS_PATH.expanduser()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        if s.startswith("export "):
            s = s[len("export ") :].strip()
        k, _, val = s.partition("=")
        if k.strip() != KEY_ENV:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        val = val.strip()
        return val or None
    return None


def _default_http_get(url: str, params: Mapping[str, Any] | None, headers: Mapping[str, str], timeout: float) -> Any:
    import requests

    try:
        r = requests.get(url, params=params, headers=dict(headers), timeout=timeout)
    except requests.RequestException as exc:
        raise ProviderError(f"hithink request failed: {type(exc).__name__}") from None
    if r.status_code != 200:
        raise ProviderError(f"hithink HTTP {r.status_code}")
    try:
        return r.json()
    except ValueError:
        raise ProviderError("hithink response is not JSON") from None


def _default_download(url: str, timeout: float) -> bytes:
    import requests

    try:
        r = requests.get(url, timeout=timeout)
    except requests.RequestException as exc:
        raise ProviderError(f"dump download failed: {type(exc).__name__}") from None
    if r.status_code != 200:
        raise ProviderError(f"dump download failed: HTTP {r.status_code}")
    return r.content


def _ms(day: str) -> int:
    d = datetime.fromisoformat(day).replace(tzinfo=CN_TZ)
    return int(d.timestamp() * 1000)


def _ms_to_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series.astype("int64"), unit="ms", utc=True).dt.tz_convert("Asia/Shanghai").dt.strftime("%Y-%m-%d")


class HithinkProvider(BaseProvider):
    name = "hithink"
    capabilities = frozenset({Capability.BARS, Capability.CALENDAR, Capability.UNIVERSE})

    def __init__(
        self,
        *,
        api_key: str | None = None,
        env: Mapping[str, str] | None = None,
        credentials_path: Path | str | None = None,
        base_url: str = BASE_URL,
        http_get: HttpGet | None = None,
        download: Download | None = None,
        sleep: Callable[[float], None] = time.sleep,
        timeout: float = 20.0,
        download_timeout: float = 90.0,
        lookback_days: int = 20,
        max_workers: int = 6,
    ):
        self._api_key = api_key if api_key else load_api_key(env, credentials_path)
        self.base_url = base_url.rstrip("/")
        self._http_get: HttpGet = http_get or _default_http_get
        self._download: Download = download or _default_download
        self._sleep = sleep
        self.timeout = timeout
        self.download_timeout = download_timeout
        self.lookback_days = lookback_days
        self.max_workers = max_workers
        self._cache: dict[str, tuple[float, pd.DataFrame]] = {}
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return f"HithinkProvider(name={self.name!r}, api_key={'<set>' if self._api_key else '<unset>'})"

    def available(self) -> bool:
        return bool(self._api_key)

    # ------------------------------------------------------------------ transport
    @staticmethod
    def _scrub(text: Any, limit: int = 160) -> str:
        return _URL_RE.sub("<url>", str(text))[:limit]

    def _api(self, path: str, params: Mapping[str, Any] | None = None) -> Any:
        """Call a REST endpoint and return ``data``; handles the ``{code, message, data}`` envelope."""
        if not self._api_key:
            raise ProviderAuthError("hithink: API key not configured")
        headers = {"X-api-key": self._api_key}
        for attempt in range(len(BACKOFF_SECONDS) + 1):
            try:
                body = self._http_get(self.base_url + path, params, headers, self.timeout)
            except ProviderError:
                raise
            except Exception as exc:  # noqa: BLE001 - keep keys/URLs out of exception texts
                raise ProviderError(f"hithink: request failed ({type(exc).__name__})") from None
            if not isinstance(body, dict):
                raise ProviderError("hithink: unexpected response type")
            code = body.get("code")
            if code == 0:
                return body.get("data")
            if code == RATE_LIMIT_CODE:
                if attempt < len(BACKOFF_SECONDS):
                    self._sleep(BACKOFF_SECONDS[attempt])
                    continue
                raise ProviderError("hithink: rate limited (code=4001) after retries")
            msg = self._scrub(body.get("message", ""))
            if code in NOT_READY_CODES:
                raise ProviderNotReady(f"hithink: data not ready (code={code})")
            if code in AUTH_CODES:
                raise ProviderAuthError(f"hithink: auth/permission error (code={code})")
            raise ProviderError(f"hithink: code={code} {msg}")
        raise ProviderError("hithink: unreachable")  # pragma: no cover

    def _dump(self, kind: str, codes_ths: Sequence[str] | None = None) -> pd.DataFrame:
        """Download a market dump parquet fully in memory (cached for ``DUMP_TTL_SEC`` except the full history)."""
        cacheable = kind != "daily-k"
        now = time.monotonic()
        if cacheable:
            with self._lock:
                hit = self._cache.get(kind)
                if hit is not None and now - hit[0] < DUMP_TTL_SEC:
                    return hit[1]
        data = self._api(f"/api/dump/market-dumps/{kind}/download-url")
        url = data.get("presigned_url") if isinstance(data, dict) else None
        if not url:
            raise ProviderError(f"hithink: dump {kind} returned no download url")
        try:
            content = self._download(url, self.download_timeout)
        except ProviderError as exc:
            raise ProviderError(self._scrub(exc)) from None
        except Exception as exc:  # noqa: BLE001 - never let the presigned URL escape in an exception text
            raise ProviderError(f"hithink: dump {kind} download failed ({type(exc).__name__})") from None
        finally:
            del url
        try:
            kwargs: dict[str, Any] = {}
            if codes_ths is not None:
                kwargs["filters"] = [("thscode", "in", list(codes_ths))]
            df = pd.read_parquet(io.BytesIO(content), **kwargs)
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"hithink: dump {kind} unreadable ({type(exc).__name__})") from None
        log.info("dump:%s rows=%d", kind, len(df))
        if cacheable:
            with self._lock:
                self._cache[kind] = (time.monotonic(), df)
        return df

    # ------------------------------------------------------------------ row helpers
    @staticmethod
    def _rows_to_frame(rows: pd.DataFrame, now: datetime) -> pd.DataFrame:
        """Vendor columns -> raw frame (finality filtered, non-trading rows dropped); no preclose yet."""
        if rows is None or rows.empty:
            return empty_bars()
        df = pd.DataFrame(
            {
                "date": _ms_to_date(rows["date_ms"]).to_numpy(),
                "open": pd.to_numeric(rows["open_price"], errors="coerce").to_numpy(),
                "high": pd.to_numeric(rows["high_price"], errors="coerce").to_numpy(),
                "low": pd.to_numeric(rows["low_price"], errors="coerce").to_numpy(),
                "close": pd.to_numeric(rows["close_price"], errors="coerce").to_numpy(),
                "volume": pd.to_numeric(rows["volume"], errors="coerce").to_numpy(),
                "amount": pd.to_numeric(rows["turnover"], errors="coerce").to_numpy(),
            }
        )
        ok = np.isfinite(df[["open", "high", "low", "close", "volume"]].to_numpy()).all(axis=1)
        ok &= (df["close"] > 0).to_numpy() & (df["volume"] > 0).to_numpy()
        df = df[ok]
        if df.empty:
            return empty_bars()
        keep = [is_bar_final(d, now, True) for d in df["date"]]
        df = df[keep].drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        df["preclose"] = np.nan
        df["source"] = SOURCE
        df["preclose_source"] = ""
        df["is_final"] = True
        return df

    def _finish(
        self,
        df: pd.DataFrame,
        actions: Any,
        start: str,
    ) -> pd.DataFrame:
        if df.empty:
            return empty_bars()
        out = derive_preclose(df, actions)
        out = out[out["date"] >= start].reset_index(drop=True)
        return validate_raw_bars(out) if not out.empty else empty_bars()

    def _actions_by_code(self, ths_codes: set[str]) -> dict[str, list[dict[str, Any]]]:
        adj = self._dump("adjustment-factors")
        adj = adj[adj["thscode"].isin(list(ths_codes))]
        out: dict[str, list[dict[str, Any]]] = {}
        if adj.empty:
            return out
        dates = _ms_to_date(adj["ex_date_ms"]).tolist()
        for i, row in enumerate(adj.itertuples(index=False)):
            out.setdefault(str(row.thscode), []).append(
                {
                    "ex_date": dates[i],
                    "div_ps": row.dividend_per_share,
                    "bonus_ps": row.per_share_bonus,
                    "rights_ps": row.allotment_ratio,
                    "rights_px": row.allotment_price,
                }
            )
        return out

    # ------------------------------------------------------------------ bars
    def fetch_bars(
        self, codes: Sequence[str], start: str, end: str, *, now: datetime | None = None
    ) -> BarsResult:
        if not self._api_key:
            raise ProviderAuthError("hithink: API key not configured")
        now = now or cn_now()
        codes = [normalize_code(c) for c in dict.fromkeys(codes)]
        res = BarsResult()
        stock_codes = [c for c in codes if not is_index(c)]
        if stock_codes:
            self._fetch_stocks(stock_codes, start, end, now, res)
        for c in (c for c in codes if is_index(c)):
            try:
                res.bars[c] = self._fetch_index(c, start, end, now)
                if not res.bars[c].empty:
                    res.source_by_code[c] = SOURCE
            except ProviderAuthError:
                raise
            except ProviderNotReady:
                res.bars[c] = empty_bars()
            except ProviderError as exc:
                res.failed[c] = self._scrub(exc)
        return res

    def _fetch_stocks(self, codes: list[str], start: str, end: str, now: datetime, res: BarsResult) -> None:
        """Stocks: 10d dump when it covers ``start`` (``dump_min <= start``) and the code has a seed row before
        ``start``; everything else goes through ``historical-batch`` / the full history dump."""
        ths = {to_ths(c): c for c in codes}
        actions = self._actions_by_code(set(ths))

        batch_ths: list[str] = list(ths)
        try:
            dump = self._dump("daily-k-10d")
            dmin = _ms_to_date(dump["date_ms"]).min()
            if dmin <= start:
                sub = dump[dump["thscode"].isin(list(ths))]
                sub_dates = _ms_to_date(sub["date_ms"])
                batch_ths = []
                for t, g in sub.groupby("thscode"):
                    # no row before `start` -> the first emitted row would lack a preclose seed (IPO or resumed
                    # after a long halt): resolve those codes with a deeper window instead of guessing
                    if sub_dates.loc[g.index].min() >= start:
                        batch_ths.append(str(t))
                        continue
                    c = ths[str(t)]
                    try:
                        res.bars[c] = self._finish(self._rows_to_frame(g, now), actions.get(str(t)), start)
                    except ValueError as exc:
                        res.failed[c] = self._scrub(exc)
                        continue
                    if not res.bars[c].empty:
                        res.source_by_code[c] = SOURCE
                absent = set(ths) - set(sub["thscode"])
                for t in absent:  # not in the last 10 sessions at all: suspended/unknown -> clean empty answer
                    res.bars[ths[t]] = empty_bars()
        except ProviderNotReady:
            batch_ths = list(ths)
        if not batch_ths:
            return
        self._fetch_deep(batch_ths, ths, actions, start, end, now, res)

    def _fetch_deep(
        self,
        batch_ths: list[str],
        ths: dict[str, str],
        actions: dict[str, list[dict[str, Any]]],
        start: str,
        end: str,
        now: datetime,
        res: BarsResult,
    ) -> None:
        fetch_start = (_date.fromisoformat(start) - timedelta(days=self.lookback_days)).isoformat()
        if len(batch_ths) > FULL_DUMP_MIN_CODES:
            full = self._dump("daily-k", batch_ths)
            groups = {k: g for k, g in full.groupby("thscode")}
            for t in batch_ths:
                c = ths[t]
                g = groups.get(t)
                df = self._rows_to_frame(g, now) if g is not None else empty_bars()
                try:
                    res.bars[c] = self._finish(df, actions.get(t), start)
                except ValueError as exc:
                    res.failed[c] = self._scrub(exc)
                    continue
                if not res.bars[c].empty:
                    res.source_by_code[c] = SOURCE
            return

        chunks = [batch_ths[i : i + 10] for i in range(0, len(batch_ths), 10)]

        def work(chunk: list[str]) -> tuple[list[str], dict[str, pd.DataFrame] | None, str]:
            try:
                data = self._api(
                    "/api/a-share/prices/historical-batch",
                    {
                        "thscodes": ",".join(chunk),
                        "interval": "1d",
                        "start": _ms(fetch_start),
                        "end": _ms(end) + 86_400_000 - 1,
                        "adjust": "none",
                    },
                )
            except ProviderAuthError:
                raise
            except ProviderNotReady:
                return chunk, {}, ""
            except ProviderError as exc:
                return chunk, None, self._scrub(exc)
            got: dict[str, pd.DataFrame] = {}
            for grp in (data or {}).get("item", []) or []:
                items = grp.get("item") or []
                got[str(grp.get("thscode"))] = pd.DataFrame(items) if items else pd.DataFrame()
            return chunk, got, ""

        with ThreadPoolExecutor(max_workers=max(1, min(self.max_workers, len(chunks)))) as ex:
            results = list(ex.map(work, chunks))
        for chunk, got, err in results:
            for t in chunk:
                c = ths[t]
                if got is None:
                    res.failed[c] = err
                    continue
                g = got.get(t)
                df = self._rows_to_frame(g, now) if g is not None and not g.empty else empty_bars()
                try:
                    res.bars[c] = self._finish(df, actions.get(t), start)
                except ValueError as exc:
                    res.failed[c] = self._scrub(exc)
                    continue
                if not res.bars[c].empty:
                    res.source_by_code[c] = SOURCE

    def _fetch_index(self, code: str, start: str, end: str, now: datetime) -> pd.DataFrame:
        fetch_start = (_date.fromisoformat(start) - timedelta(days=self.lookback_days)).isoformat()
        data = self._api(
            "/api/a-share-index/prices/historical",
            {
                "thscode": to_ths(code),
                "interval": "1d",
                "start": _ms(fetch_start),
                "end": _ms(end) + 86_400_000 - 1,
            },
        )
        items = (data or {}).get("item") or []
        if not items:
            return empty_bars()
        df = self._rows_to_frame(pd.DataFrame(items), now)
        return self._finish(df, None, start)

    # ------------------------------------------------------------------ calendar / universe
    def fetch_trading_days(self, start: str, end: str) -> list[str]:
        data = self._api("/api/a-share/calendar/trading-days")
        items = (data or {}).get("item") or []
        days = []
        for it in items:
            s = str(it.get("date", "")).strip()
            if len(s) == 8 and s.isdigit():
                days.append(f"{s[:4]}-{s[4:6]}-{s[6:]}")
        return sorted(d for d in days if start <= d <= end)

    def fetch_universe(self, board: str = "star") -> dict[str, InstrumentInfo]:
        """Fetch active A-share instruments from ``/api/meta/tickers/list``.

        Supports ``board="all"`` (all active boards) or a single board name (``"star"``, ``"chinext"``,
        ``"main_sh"``, ``"main_sz"``, ``"bj"``). Note: Hithink ``daily-k-10d`` and ``meta/tickers/list``
        do not expose ``turnover_rate``, ``float_shares``, or ``circ_mv``; pipelines that require
        turnover/float metrics supplement them via Tencent quotes or historical float_shares ffill.
        """
        out: dict[str, InstrumentInfo] = {}
        limit, offset = 1000, 0
        while True:
            data = self._api(
                "/api/meta/tickers/list", {"asset_type": "a-share", "limit": limit, "offset": offset}
            )
            items = (data or {}).get("item") or []
            for it in items:
                try:
                    code = from_ths(it.get("thscode", ""))
                except ValueError:
                    continue
                if it.get("end_date"):
                    continue
                b = board_of(code)
                if board != "all" and b != board:
                    continue
                name = str(it.get("name") or "").strip()
                out[code] = InstrumentInfo(
                    code=code,
                    name=name,
                    list_date=str(it["list_date"]) if it.get("list_date") else None,
                    is_st=is_st_name(name),
                    board=b,
                )
            if len(items) < limit:
                break
            offset += limit
        if not out:
            raise ProviderError("hithink: tickers list returned no instruments")
        return dict(sorted(out.items()))
