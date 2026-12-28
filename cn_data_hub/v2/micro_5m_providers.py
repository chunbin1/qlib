"""Multi-source A-share 5-minute K-line provider chain (``tencent``, ``sina``, ``xtdata``).

Zero ``import qlib`` dependency. Designed for macOS-native post-close incremental sync
of full-market A-share 5m bars into Bronze/Silver/Gold ``fg_micro_5m``, while keeping
Windows MiniQMT ``xtdata`` intact as an optional provider in the chain.

Provider order can be configured via ``HUB_V2_MICRO_5M_PROVIDERS`` (comma-separated)
or CLI ``--providers``; default is ``("tencent", "sina")``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date as _date
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .contract import list_shards_for_range

log = logging.getLogger("cn_data_hub.v2.micro_5m_providers")

_CST = ZoneInfo("Asia/Shanghai")
UTC8_MS = 8 * 3600 * 1000

VALID_MICRO_5M_PROVIDERS: tuple[str, ...] = ("sina", "tencent", "xtdata")
DEFAULT_MICRO_5M_PROVIDERS: tuple[str, ...] = ("sina", "tencent")
MICRO_5M_PROVIDERS_ENV = "HUB_V2_MICRO_5M_PROVIDERS"

TENCENT_5M_URL = "https://ifzq.gtimg.cn/appstock/app/kline/mkline"
SINA_5M_URL = "https://quotes.sina.cn/cn/api/jsonp_v2.php/var%20_x=/CN_MarketDataService.getKLineData"

# Empirically verified server ceilings: requesting >640 on Tencent wraps back to 320!
TENCENT_MAX_5M_BARS = 640   # ~13 full trading days + 16-bar partial day
SINA_MAX_5M_BARS = 1023     # ~21 full trading days

# Canonical 48 right-closed A-share 5m bar minutes: 09:35..11:30 (24) + 13:05..15:00 (24)
CANON_5M_MINS_SET: frozenset[int] = frozenset(
    list(range(9 * 60 + 35, 11 * 60 + 35, 5)) + list(range(13 * 60 + 5, 15 * 60 + 5, 5))
)

BRONZE_COLUMNS: tuple[str, ...] = ("ts", "symbol", "open", "high", "low", "close", "volume", "amount")

HttpTextGet = Callable[[str, float], str]


def empty_bars_5m_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts": pd.Series(dtype="int64"),
            "symbol": pd.Series(dtype="object"),
            "open": pd.Series(dtype="float64"),
            "high": pd.Series(dtype="float64"),
            "low": pd.Series(dtype="float64"),
            "close": pd.Series(dtype="float64"),
            "volume": pd.Series(dtype="float64"),
            "amount": pd.Series(dtype="float64"),
        }
    )


def resolve_micro_5m_providers(
    providers: Sequence[str] | str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Resolve and validate ordered 5m provider names (explicit arg > env > default)."""
    if providers is None:
        env_map = os.environ if env is None else env
        raw_env = str(env_map.get(MICRO_5M_PROVIDERS_ENV, "") or "").strip()
        if not raw_env:
            return DEFAULT_MICRO_5M_PROVIDERS
        raw_items: Sequence[str] = raw_env.split(",")
    elif isinstance(providers, str):
        raw_items = providers.split(",")
    else:
        raw_items = list(providers)

    seen: set[str] = set()
    ordered: list[str] = []
    for item in raw_items:
        name = str(item or "").strip().lower()
        if not name:
            continue
        if name not in VALID_MICRO_5M_PROVIDERS:
            raise ValueError(
                f"Unknown micro-5m provider {name!r}; valid providers: {', '.join(VALID_MICRO_5M_PROVIDERS)}"
            )
        if name not in seen:
            seen.add(name)
            ordered.append(name)

    if not ordered:
        raise ValueError("micro-5m providers list cannot be empty")
    return tuple(ordered)


def normalize_sh_sz_code(raw: str) -> tuple[str, str, str] | None:
    """Normalize a SH/SZ A-share code to ``(qlib_code, bronze_symbol, qmt_code)``, else None."""
    s = str(raw or "").strip().upper()
    if not s:
        return None
    if "." in s:
        num, suf = s.split(".", 1)
        if len(num) != 6 or not num.isdigit():
            return None
        if suf in ("SH", "XSHG"):
            return f"SH{num}", f"{num}.XSHG", f"{num}.SH"
        if suf in ("SZ", "XSHE"):
            return f"SZ{num}", f"{num}.XSHE", f"{num}.SZ"
        return None
    if len(s) == 8 and s[:2] in ("SH", "SZ") and s[2:].isdigit():
        mkt, num = s[:2], s[2:]
        bronze_suf = "XSHG" if mkt == "SH" else "XSHE"
        return f"{mkt}{num}", f"{num}.{bronze_suf}", f"{num}.{mkt}"
    return None


def _estimate_bar_count(start_date: str, end_date: str, max_bars: int) -> int:
    """Estimate trailing 5m bars needed from latest market date back to ``start_date``."""
    try:
        s_dt = _date.fromisoformat(start_date[:10])
        e_dt = _date.fromisoformat(end_date[:10])
    except ValueError:
        return min(max_bars, 144)
    today_cst = datetime.now(_CST).date()
    ref_end = max(e_dt, today_cst)
    cal_days = max(1, (ref_end - s_dt).days + 1)
    if cal_days <= 2:
        est_bars = 96
    else:
        est_trading_days = max(2, int(math.ceil(cal_days * 5.0 / 7.0)) + 2)
        est_bars = est_trading_days * 48
    return min(int(max_bars), max(48, int(est_bars)))


def _cst_ymdhms_to_utc_ms(y: int, m: int, d: int, hh: int, mm: int) -> int:
    return int(datetime(y, m, d, hh, mm, tzinfo=_CST).timestamp() * 1000)


def parse_tencent_5m_payload(
    code: str,
    payload: Mapping[str, Any] | str | bytes,
    *,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Parse Tencent ``ifzq.gtimg.cn`` ``m5`` JSON response into canonical Bronze 5m DataFrame.

    Tencent ``m5`` bars have format ``[YYYYMMDDHHMM, open, close, high, low, volume_lots, ...]``
    without an independent turnover field; ``amount`` is initialized as ``((O+H+L+C)/4) * volume_shares``
    and can optionally be scaled per ``(date, symbol)`` to daily ``amount_yuan``.
    """
    norm = normalize_sh_sz_code(code)
    if norm is None:
        return empty_bars_5m_df()
    qlib_code, bronze_sym, _ = norm
    tx_key = qlib_code.lower()

    if isinstance(payload, (bytes, bytearray)):
        try:
            obj = json.loads(payload.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            return empty_bars_5m_df()
    elif isinstance(payload, str):
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            return empty_bars_5m_df()
    else:
        obj = payload

    if not isinstance(obj, Mapping):
        return empty_bars_5m_df()
    data_node = obj.get("data")
    if not isinstance(data_node, Mapping):
        return empty_bars_5m_df()
    sym_node = data_node.get(tx_key)
    if not isinstance(sym_node, Mapping):
        return empty_bars_5m_df()
    raw_rows = sym_node.get("m5")
    if not isinstance(raw_rows, list) or not raw_rows:
        return empty_bars_5m_df()

    s_cmp = start_date.replace("-", "")[:8]
    e_cmp = end_date.replace("-", "")[:8]
    parsed: list[tuple[int, str, float, float, float, float, float, float]] = []
    for row in raw_rows:
        if not isinstance(row, (list, tuple)) or len(row) < 6:
            continue
        ts_str = str(row[0] or "").strip()
        if len(ts_str) < 12 or not ts_str[:12].isdigit():
            continue
        ymd = ts_str[:8]
        if ymd < s_cmp or ymd > e_cmp:
            continue
        try:
            o = float(row[1])
            c = float(row[2])
            h = float(row[3])
            l = float(row[4])
            vol_sh = float(row[5]) * 100.0
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(o) and math.isfinite(c) and math.isfinite(h) and math.isfinite(l) and math.isfinite(vol_sh)):
            continue
        if o <= 0.0 or c <= 0.0 or h <= 0.0 or l <= 0.0 or vol_sh < 0.0:
            continue
        amt = ((o + h + l + c) * 0.25) * vol_sh
        try:
            ts_ms = _cst_ymdhms_to_utc_ms(
                int(ts_str[0:4]),
                int(ts_str[4:6]),
                int(ts_str[6:8]),
                int(ts_str[8:10]),
                int(ts_str[10:12]),
            )
        except ValueError:
            continue
        parsed.append((ts_ms, bronze_sym, o, h, l, c, vol_sh, amt))

    if not parsed:
        return empty_bars_5m_df()
    return pd.DataFrame(parsed, columns=list(BRONZE_COLUMNS))


def parse_sina_5m_payload(
    code: str,
    raw_text: str | bytes,
    *,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Parse Sina ``CN_MarketDataService.getKLineData`` JSONP/JSON response into Bronze 5m DataFrame."""
    norm = normalize_sh_sz_code(code)
    if norm is None:
        return empty_bars_5m_df()
    _, bronze_sym, _ = norm

    text = raw_text.decode("utf-8", errors="replace") if isinstance(raw_text, (bytes, bytearray)) else str(raw_text or "")
    lbr = text.find("[")
    rbr = text.rfind("]")
    if lbr < 0 or rbr <= lbr:
        return empty_bars_5m_df()
    try:
        items = json.loads(text[lbr : rbr + 1])
    except json.JSONDecodeError:
        return empty_bars_5m_df()
    if not isinstance(items, list) or not items:
        return empty_bars_5m_df()

    s_iso = start_date[:10]
    e_iso = end_date[:10]
    parsed: list[tuple[int, str, float, float, float, float, float, float]] = []
    for it in items:
        if not isinstance(it, Mapping):
            continue
        day = str(it.get("day") or "").strip()
        if len(day) < 16:
            continue
        d_iso = day[:10]
        if d_iso < s_iso or d_iso > e_iso:
            continue
        try:
            o = float(it["open"])
            h = float(it["high"])
            l = float(it["low"])
            c = float(it["close"])
            vol_sh = float(it["volume"])
            amt = float(it["amount"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (
            math.isfinite(o)
            and math.isfinite(h)
            and math.isfinite(l)
            and math.isfinite(c)
            and math.isfinite(vol_sh)
            and math.isfinite(amt)
        ):
            continue
        if o <= 0.0 or c <= 0.0 or h <= 0.0 or l <= 0.0 or vol_sh < 0.0 or amt < 0.0:
            continue
        try:
            ts_ms = _cst_ymdhms_to_utc_ms(
                int(day[0:4]),
                int(day[5:7]),
                int(day[8:10]),
                int(day[11:13]),
                int(day[14:16]),
            )
        except ValueError:
            continue
        parsed.append((ts_ms, bronze_sym, o, h, l, c, vol_sh, amt))

    if not parsed:
        return empty_bars_5m_df()
    return pd.DataFrame(parsed, columns=list(BRONZE_COLUMNS))


def calibrate_tencent_amounts_to_daily(
    bars_df: pd.DataFrame,
    daily_amounts: Mapping[tuple[str, str], float] | None,
) -> tuple[pd.DataFrame, int]:
    """Proportionally calibrate approximate Tencent bar amounts to daily ``amount_yuan`` per ``(date, symbol)``.

    Preserves exact intraday relative turnover weights (so HHI / tail30_amt_share / VWAP ratios are
    invariant) while aligning total daily turnover to the exact exchange daily figure.
    """
    if bars_df.empty or not daily_amounts:
        return bars_df, 0

    out = bars_df.copy()
    bj_dates = pd.to_datetime(out["ts"].to_numpy(dtype=np.int64) + UTC8_MS, unit="ms").strftime("%Y-%m-%d")
    out["_d"] = bj_dates

    # Vectorized scale factor lookup per (date, symbol)
    grp_sums = out.groupby(["_d", "symbol"], sort=False)["amount"].transform("sum").to_numpy(dtype=np.float64)
    targets = np.fromiter(
        (float(daily_amounts.get((d, sym), 0.0) or 0.0) for d, sym in zip(out["_d"], out["symbol"])),
        dtype=np.float64,
        count=len(out),
    )
    valid = (targets > 0.0) & (grp_sums > 0.0) & np.isfinite(targets) & np.isfinite(grp_sums)
    if valid.any():
        scale = np.ones(len(out), dtype=np.float64)
        scale[valid] = targets[valid] / grp_sums[valid]
        out["amount"] = out["amount"].to_numpy(dtype=np.float64) * scale
    n_cal = int(valid.sum())
    return out.drop(columns=["_d"]), n_cal


class _ThreadLocalHttpGetter:
    """Thread-local ``requests.Session`` pool that closes every opened session on exit."""

    def __init__(self, headers: Mapping[str, str], *, retries: int = 2) -> None:
        self._headers = dict(headers)
        self._retries = int(retries)
        self._tls = threading.local()
        self._lock = threading.Lock()
        self._sessions: list[Any] = []

    def _get_session(self) -> Any:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            import requests
            from requests.adapters import HTTPAdapter

            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=2, pool_maxsize=4)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            sess.headers.update(self._headers)
            self._tls.session = sess
            with self._lock:
                self._sessions.append(sess)
        return sess

    def __call__(self, url: str, timeout: float) -> str:
        last_exc: Exception | None = None
        for attempt in range(self._retries + 1):
            try:
                resp = self._get_session().get(url, timeout=timeout)
                if resp.status_code == 200:
                    return resp.text
                last_exc = RuntimeError(f"HTTP {resp.status_code}")
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
            if attempt < self._retries:
                time.sleep(0.25 * (2**attempt))
        raise RuntimeError(f"HTTP GET failed ({url}): {last_exc}") from None

    def close(self) -> None:
        with self._lock:
            sessions = list(self._sessions)
            self._sessions.clear()
        for sess in sessions:
            try:
                sess.close()
            except Exception:  # noqa: BLE001
                pass

    def __enter__(self) -> _ThreadLocalHttpGetter:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def _make_thread_local_http_get(headers: Mapping[str, str], *, retries: int = 2) -> _ThreadLocalHttpGetter:
    return _ThreadLocalHttpGetter(headers, retries=retries)


def fetch_tencent_5m_bars(
    codes: Sequence[str],
    start_date: str,
    end_date: str,
    *,
    max_workers: int = 12,
    timeout: float = 5.0,
    http_get: HttpTextGet | None = None,
) -> pd.DataFrame:
    """Fetch right-closed 5m bars from Tencent ``ifzq.gtimg.cn`` (clamped to <=640 bars/stock)."""
    norm_list: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for c in codes:
        n = normalize_sh_sz_code(c)
        if n and n[0] not in seen:
            seen.add(n[0])
            norm_list.append(n)
    if not norm_list:
        return empty_bars_5m_df()

    bar_count = _estimate_bar_count(start_date, end_date, TENCENT_MAX_5M_BARS)
    owned_getter: _ThreadLocalHttpGetter | None = None
    if http_get is None:
        owned_getter = _ThreadLocalHttpGetter(
            {"User-Agent": "Mozilla/5.0", "Referer": "https://gu.qq.com/"},
            retries=2,
        )
        getter: HttpTextGet = owned_getter
    else:
        getter = http_get

    def _one(item: tuple[str, str, str]) -> pd.DataFrame | None:
        qlib_code, _, _ = item
        url = f"{TENCENT_5M_URL}?param={qlib_code.lower()},m5,,{bar_count}"
        try:
            text = getter(url, timeout)
            df = parse_tencent_5m_payload(qlib_code, text, start_date=start_date, end_date=end_date)
            return df if not df.empty else None
        except Exception:  # noqa: BLE001
            return None

    parts: list[pd.DataFrame] = []
    workers = max(1, min(int(max_workers), len(norm_list)))
    try:
        if workers == 1:
            for item in norm_list:
                df = _one(item)
                if df is not None:
                    parts.append(df)
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for df in ex.map(_one, norm_list):
                    if df is not None:
                        parts.append(df)
    finally:
        if owned_getter is not None:
            owned_getter.close()
    return pd.concat(parts, ignore_index=True) if parts else empty_bars_5m_df()


def fetch_sina_5m_bars(
    codes: Sequence[str],
    start_date: str,
    end_date: str,
    *,
    max_workers: int = 8,
    timeout: float = 6.0,
    http_get: HttpTextGet | None = None,
) -> pd.DataFrame:
    """Fetch right-closed 5m bars (with exact bar ``amount``) from Sina ``quotes.sina.cn`` (<=1023 bars)."""
    norm_list: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for c in codes:
        n = normalize_sh_sz_code(c)
        if n and n[0] not in seen:
            seen.add(n[0])
            norm_list.append(n)
    if not norm_list:
        return empty_bars_5m_df()

    bar_count = _estimate_bar_count(start_date, end_date, SINA_MAX_5M_BARS)
    owned_getter: _ThreadLocalHttpGetter | None = None
    if http_get is None:
        owned_getter = _ThreadLocalHttpGetter(
            {"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn/"},
            retries=2,
        )
        getter: HttpTextGet = owned_getter
    else:
        getter = http_get

    def _one(item: tuple[str, str, str]) -> pd.DataFrame | None:
        qlib_code, _, _ = item
        url = f"{SINA_5M_URL}?symbol={qlib_code.lower()}&scale=5&ma=no&datalen={bar_count}"
        try:
            text = getter(url, timeout)
            df = parse_sina_5m_payload(qlib_code, text, start_date=start_date, end_date=end_date)
            return df if not df.empty else None
        except Exception:  # noqa: BLE001
            return None

    parts: list[pd.DataFrame] = []
    workers = max(1, min(int(max_workers), len(norm_list)))
    try:
        if workers == 1:
            for item in norm_list:
                df = _one(item)
                if df is not None:
                    parts.append(df)
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for df in ex.map(_one, norm_list):
                    if df is not None:
                        parts.append(df)
    finally:
        if owned_getter is not None:
            owned_getter.close()
    return pd.concat(parts, ignore_index=True) if parts else empty_bars_5m_df()


def _load_daily_context(
    hub_root: Path | None,
    start_date: str,
    end_date: str,
    *,
    include_etfs: bool = False,
) -> tuple[list[str], set[tuple[str, str]], dict[tuple[str, str], float]]:
    """Load active SH/SZ equities (and optional ETFs), expected ``(date, bronze_sym)`` pairs, and daily ``amount_yuan``."""
    if hub_root is None:
        return [], set(), {}
    root = Path(hub_root).expanduser()
    domain_specs: list[tuple[Path, tuple[str, ...]]] = [
        (root / "silver" / "bars_1d" / "equities", ("SH6", "SZ0", "SZ3")),
    ]
    if include_etfs:
        domain_specs.append((root / "silver" / "bars_1d" / "etfs", ("SH51", "SH56", "SH58", "SZ15")))

    ts_s = pd.Timestamp(start_date).tz_localize(None)
    ts_e = pd.Timestamp(end_date).tz_localize(None)
    active_codes: set[str] = set()
    expected_pairs: set[tuple[str, str]] = set()
    daily_amounts: dict[tuple[str, str], float] = {}

    for dom_dir, prefixes in domain_specs:
        if not dom_dir.is_dir():
            continue
        shards = list_shards_for_range(dom_dir, start=start_date, end=end_date)
        if not shards:
            all_shards = list_shards_for_range(dom_dir)
            shards = all_shards[-1:] if all_shards else []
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
            sub = df[(df["date"] >= ts_s) & (df["date"] <= ts_e)]
            if sub.empty:
                last_dt = df["date"].max()
                sub_latest = df[df["date"] == last_dt]
                for c in sub_latest["code"].astype(str):
                    if c.startswith(prefixes):
                        active_codes.add(c)
                continue

            if "amount_yuan" in sub.columns:
                sub = sub[pd.to_numeric(sub["amount_yuan"], errors="coerce").fillna(0.0) > 0.0]
            sub = sub[sub["code"].astype(str).str.startswith(prefixes)]
            if sub.empty:
                continue
            d_strs = sub["date"].dt.strftime("%Y-%m-%d").tolist()
            c_strs = sub["code"].astype(str).tolist()
            amts = (
                pd.to_numeric(sub["amount_yuan"], errors="coerce").fillna(0.0).tolist()
                if "amount_yuan" in sub.columns
                else [0.0] * len(c_strs)
            )
            for d_s, c_s, amt_v in zip(d_strs, c_strs, amts):
                norm = normalize_sh_sz_code(c_s)
                if norm is None:
                    continue
                qlib_code, bronze_sym, _ = norm
                active_codes.add(qlib_code)
                key = (d_s, bronze_sym)
                expected_pairs.add(key)
                if amt_v > 0.0:
                    daily_amounts[key] = float(amt_v)

    return sorted(active_codes), expected_pairs, daily_amounts


def _annotate_date_and_symbol(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize ``symbol`` to ``NNNNNN.XSHG/XSHE``, deduplicate ``(symbol, ts)``, filter to canonical 48m grid."""
    if df.empty:
        return df
    out = df.copy()
    norm_syms = []
    for raw_s in out["symbol"].astype(str):
        n = normalize_sh_sz_code(raw_s)
        norm_syms.append(n[1] if n is not None else raw_s)
    out["symbol"] = norm_syms
    out = out.drop_duplicates(["symbol", "ts"], keep="last").reset_index(drop=True)
    bj_dt = pd.to_datetime(out["ts"].to_numpy(dtype=np.int64) + UTC8_MS, unit="ms")
    mins = (bj_dt.hour.to_numpy(dtype=np.int32) * 60 + bj_dt.minute.to_numpy(dtype=np.int32))
    in_canon = np.isin(mins, list(CANON_5M_MINS_SET))
    out = out.loc[in_canon].copy()
    if out.empty:
        return out
    out["_d"] = bj_dt[in_canon].strftime("%Y-%m-%d")
    return out


def fetch_micro_5m_chain(
    codes: Sequence[str],
    start_date: str,
    end_date: str,
    *,
    providers: Sequence[str] | str | None = None,
    hub_root: Path | str | None = None,
    ssh_host: str = "win-gpu",
    win_python: str | None = None,
    tencent_fetcher: Callable[..., pd.DataFrame] | None = None,
    sina_fetcher: Callable[..., pd.DataFrame] | None = None,
    xtdata_fetcher: Callable[..., pd.DataFrame] | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch A-share 5m bars across ordered providers with per-stock/per-date gap fallback.

    Returns ``(bars_5m_df, provider_meta)``. Earlier providers always take precedence for any
    ``(date, symbol)`` pair they already covered completely (exact 48 canonical right-closed bars).
    Partial days (<48 bars, e.g. Tencent's 640-bar cutoff earliest day) are excluded before
    calibration and left for downstream providers in the chain to backfill cleanly.
    """
    chain = resolve_micro_5m_providers(providers, env=env)
    h_root = Path(hub_root).expanduser() if hub_root is not None else None
    explicit_mode = bool(codes)
    has_explicit_etf = explicit_mode and any(
        (n := normalize_sh_sz_code(c)) is not None and n[0].startswith(("SH51", "SH56", "SH58", "SZ15"))
        for c in codes
    )
    daily_codes, expected_pairs, daily_amounts = _load_daily_context(
        h_root, start_date, end_date, include_etfs=has_explicit_etf
    )

    # Determine target universe (explicit codes > daily Silver active SH/SZ equities)
    if explicit_mode:
        target_norms = [n for c in codes if (n := normalize_sh_sz_code(c)) is not None]
        sym_set = {n[1] for n in target_norms}
        if expected_pairs:
            expected_pairs = {p for p in expected_pairs if p[1] in sym_set}
    else:
        target_norms = [n for c in daily_codes if (n := normalize_sh_sz_code(c)) is not None]

    # Deduplicate target_norms preserving order
    dedup_norms: list[tuple[str, str, str]] = []
    seen_qlib: set[str] = set()
    for n in target_norms:
        if n[0] not in seen_qlib:
            seen_qlib.add(n[0])
            dedup_norms.append(n)

    meta_empty: dict[str, Any] = {
        "provider_chain": list(chain),
        "provider_stock_days": {},
        "provider_errors": {},
        "calibrated_tencent_rows": 0,
        "target_codes": len(dedup_norms),
    }
    if explicit_mode and not dedup_norms:
        # Caller explicitly passed only non-SH/SZ symbols (e.g. BJ); never escalate to full-market fetch
        return empty_bars_5m_df(), meta_empty

    bronze_to_norm = {n[1]: n for n in dedup_norms}
    covered_pairs: set[tuple[str, str]] = set()
    min_complete_date_by_sym: dict[str, str] = {}
    collected_parts: list[pd.DataFrame] = []
    partial_candidates: dict[tuple[str, str], tuple[str, pd.DataFrame]] = {}
    provider_stock_days: dict[str, int] = {}
    provider_errors: dict[str, str] = {}
    calibrated_tencent_rows = 0
    s_iso = start_date[:10]
    e_iso = end_date[:10]
    exceeds_tencent_depth = _estimate_bar_count(s_iso, e_iso, SINA_MAX_5M_BARS) > TENCENT_MAX_5M_BARS

    for prov in chain:
        # Compute which symbols still need fetching
        if expected_pairs:
            missing_pairs = expected_pairs - covered_pairs
            if not missing_pairs:
                break
            missing_syms = sorted({sym for _, sym in missing_pairs})
            req_norms = [bronze_to_norm[s] for s in missing_syms if s in bronze_to_norm]
        elif dedup_norms:
            # Without daily Silver context, only mark a symbol done if its earliest complete day
            # already reaches start_date (or range is within single-day / Tencent depth)
            req_norms = [
                n
                for n in dedup_norms
                if (
                    n[1] not in min_complete_date_by_sym
                    or (
                        s_iso != e_iso
                        and exceeds_tencent_depth
                        and min_complete_date_by_sym[n[1]] > s_iso
                    )
                )
            ]
            if not req_norms:
                break
        else:
            # No daily Silver and no explicit codes: only xtdata can self-discover sector list
            req_norms = []
            if prov != "xtdata":
                provider_errors[prov] = "no target SH/SZ codes available (missing daily Silver equities)"
                continue

        try:
            if prov == "tencent":
                fn = tencent_fetcher or fetch_tencent_5m_bars
                raw_df = fn([n[0] for n in req_norms], start_date, end_date)
            elif prov == "sina":
                fn = sina_fetcher or fetch_sina_5m_bars
                raw_df = fn([n[0] for n in req_norms], start_date, end_date)
            elif prov == "xtdata":
                if xtdata_fetcher is not None:
                    fn = xtdata_fetcher
                else:
                    from .micro_5m import _default_fetch_xtdata_bars_via_ssh

                    fn = _default_fetch_xtdata_bars_via_ssh
                qmt_codes = [n[2] for n in req_norms] if req_norms else []
                raw_df = fn(qmt_codes, start_date, end_date, ssh_host=ssh_host, win_python=win_python)
            else:  # pragma: no cover
                continue
        except Exception as exc:  # noqa: BLE001
            provider_errors[prov] = str(exc)
            log.warning("micro-5m provider %s failed: %s", prov, exc)
            continue

        if raw_df is None or raw_df.empty:
            provider_stock_days[prov] = 0
            continue

        ann = _annotate_date_and_symbol(raw_df)
        if ann.empty:
            provider_stock_days[prov] = 0
            continue

        # Keep only (date, symbol) pairs NOT already covered by earlier providers
        if covered_pairs:
            keep_mask = [
                (d, sym) not in covered_pairs
                for d, sym in zip(ann["_d"].tolist(), ann["symbol"].tolist())
            ]
            ann = ann.loc[keep_mask]
        if ann.empty:
            provider_stock_days[prov] = 0
            continue

        # Strictly require complete 48-bar canonical days BEFORE calibration and collection;
        # retain [1..47]-bar partial days for traded instruments (e.g. 36-bar 09:30-10:30 ETF morning halts
        # or thinly-traded equities confirmed active in daily Silver) as post-chain fallback.
        # Note: a provider's earliest day in its bar-count ceiling (e.g. Tencent 640-bar cutoff ending at 15:00
        # with <48 bars when unhalted, or when downstream Sina has all 48 bars) stays out of covered_pairs
        # so downstream providers can still upgrade it to a full 48-bar day!
        pair_counts = ann.groupby(["_d", "symbol"], sort=False).size()
        new_complete = {k for k, cnt in pair_counts.items() if int(cnt) == 48}
        min_d_in_prov_by_sym = ann.groupby("symbol", sort=False)["_d"].min().to_dict()
        for k_pair, cnt in pair_counts.items():
            if 1 <= int(cnt) < 48 and k_pair not in covered_pairs and k_pair not in partial_candidates:
                d_p, sym_p = k_pair
                sub_p = ann.loc[(ann["_d"] == d_p) & (ann["symbol"] == sym_p), list(BRONZE_COLUMNS)].copy()
                if sub_p.empty or not (float(sub_p["volume"].sum()) > 0.0 or float(sub_p["amount"].sum()) > 0.0):
                    continue
                # On multi-day pulls (`s_iso < e_iso`), a ring-buffer provider's oldest date per symbol
                # (`d_p == min_d_in_prov_by_sym[sym_p]`) is head-truncated (e.g. Sina 1023-bar ceiling cutting off
                # 09:35 into 47 bars 09:40..15:00, or 11 bars 14:10..15:00). Always discard such truncated earliest
                # days (even when `has_daily_active` is True!) unless it is a complete 36-bar 10:35..15:00 statutory
                # morning-halt session!
                if s_iso < e_iso and d_p == min_d_in_prov_by_sym.get(sym_p, d_p):
                    mins_p = ((sub_p["ts"].to_numpy(dtype=np.int64) + UTC8_MS) // 60_000) % 1440
                    is_complete_1030_resume = (
                        int(cnt) == 36
                        and len(mins_p) == 36
                        and int(mins_p.min()) == 635
                        and int(mins_p.max()) == 900
                    )
                    if not is_complete_1030_resume:
                        continue
                is_etf_sym = sym_p.startswith(("51", "56", "58", "15"))
                has_daily_active = float(daily_amounts.get(k_pair, 0.0)) > 0.0
                if has_daily_active or (is_etf_sym and explicit_mode):
                    partial_candidates[k_pair] = (prov, sub_p)
        if not new_complete:
            provider_stock_days[prov] = 0
            continue

        complete_mask = [
            (d, sym) in new_complete
            for d, sym in zip(ann["_d"].tolist(), ann["symbol"].tolist())
        ]
        clean_part = ann.loc[complete_mask, list(BRONZE_COLUMNS)].copy().reset_index(drop=True)

        # Calibrate approximate Tencent amounts to exact daily amount_yuan (never alters Sina/xtdata)
        if prov == "tencent" and daily_amounts:
            clean_part, n_cal = calibrate_tencent_amounts_to_daily(clean_part, daily_amounts)
            calibrated_tencent_rows += n_cal

        collected_parts.append(clean_part)
        covered_pairs.update(new_complete)
        for d_s, sym in new_complete:
            prev_min = min_complete_date_by_sym.get(sym)
            if prev_min is None or d_s < prev_min:
                min_complete_date_by_sym[sym] = d_s
        provider_stock_days[prov] = len(new_complete)

    # Pad any remaining [1..47]-bar thinly-traded stock-days (confirmed active in daily Silver) onto 48-bar grid
    padded_partial_days = 0
    if partial_candidates:
        canon_sorted_mins = sorted(CANON_5M_MINS_SET)
        for (d_p, sym_p), (p_src, sub_p) in partial_candidates.items():
            if (d_p, sym_p) in covered_pairs:
                continue
            yr_i, mo_i, da_i = int(d_p[:4]), int(d_p[5:7]), int(d_p[8:10])
            ts_by_min: dict[int, tuple[float, float, float, float, float, float]] = {}
            for r in sub_p.itertuples(index=False):
                m_val = int(((int(r.ts) + UTC8_MS) // 60_000) % 1440)
                if m_val in CANON_5M_MINS_SET:
                    ts_by_min[m_val] = (
                        float(r.open),
                        float(r.high),
                        float(r.low),
                        float(r.close),
                        float(r.volume),
                        float(r.amount),
                    )
            if not ts_by_min:
                continue
            first_m = min(ts_by_min.keys())
            first_bar = ts_by_min[first_m]
            last_px = first_bar[3] if (math.isfinite(first_bar[3]) and first_bar[3] > 0) else first_bar[0]
            grid_rows: list[dict[str, Any]] = []
            for m_val in canon_sorted_mins:
                # NEVER fabricate pre-resumption bars (< first_m) with future resumption prices!
                if m_val < first_m:
                    continue
                hh, mm = divmod(m_val, 60)
                ts_ms = _cst_ymdhms_to_utc_ms(yr_i, mo_i, da_i, hh, mm)
                if m_val in ts_by_min:
                    o_v, h_v, l_v, c_v, v_v, a_v = ts_by_min[m_val]
                    if math.isfinite(c_v) and c_v > 0:
                        last_px = c_v
                else:
                    o_v = h_v = l_v = c_v = last_px
                    v_v = a_v = 0.0
                grid_rows.append(
                    {
                        "ts": ts_ms,
                        "symbol": sym_p,
                        "open": o_v,
                        "high": h_v,
                        "low": l_v,
                        "close": c_v,
                        "volume": v_v,
                        "amount": a_v,
                    }
                )
            pad_df = pd.DataFrame(grid_rows, columns=list(BRONZE_COLUMNS))
            if p_src == "tencent" and daily_amounts:
                pad_df, n_cal = calibrate_tencent_amounts_to_daily(pad_df, daily_amounts)
                calibrated_tencent_rows += n_cal
            collected_parts.append(pad_df)
            covered_pairs.add((d_p, sym_p))
            padded_partial_days += 1

    merged = pd.concat(collected_parts, ignore_index=True) if collected_parts else empty_bars_5m_df()
    meta: dict[str, Any] = {
        "provider_chain": list(chain),
        "provider_stock_days": provider_stock_days,
        "provider_errors": provider_errors,
        "calibrated_tencent_rows": calibrated_tencent_rows,
        "padded_partial_days": padded_partial_days,
        "target_codes": len(dedup_norms),
    }
    return merged, meta
