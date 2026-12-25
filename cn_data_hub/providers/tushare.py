"""Optional Tushare Pro provider (disabled unless the ``tushare`` package and ``TUSHARE_TOKEN`` exist).

Tushare ``daily``: ``vol`` in lots (手), ``amount`` in thousand yuan, ``pre_close`` = exchange ex-rights
reference price. Volume goes through the unit guard anyway.
"""

from __future__ import annotations

import importlib.util
import math
import os
from datetime import datetime
from typing import Any, Mapping, Sequence

import pandas as pd

from ..calendar import cn_now, is_bar_final
from ..codes import is_index, normalize_code
from ..codes import normalize_volume_to_shares
from ..schema import BarsResult, empty_bars, validate_raw_bars
from .base import BaseProvider, Capability, ProviderAuthError, ProviderError

TOKEN_ENV = "TUSHARE_TOKEN"


def _to_ts(code: str) -> str:
    c = normalize_code(code)
    return f"{c[2:]}.{c[:2]}"


class TushareProvider(BaseProvider):
    name = "tushare"
    capabilities = frozenset({Capability.BARS, Capability.CALENDAR})

    def __init__(self, *, token: str | None = None, env: Mapping[str, str] | None = None, pro: Any = None):
        env = os.environ if env is None else env
        self._token = token or str(env.get(TOKEN_ENV, "") or "").strip() or None
        self._pro = pro

    def __repr__(self) -> str:
        return f"TushareProvider(name={self.name!r}, token={'<set>' if self._token else '<unset>'})"

    def available(self) -> bool:
        if self._pro is not None:
            return True
        return bool(self._token) and importlib.util.find_spec("tushare") is not None

    def _client(self) -> Any:
        if self._pro is None:
            if not self._token:
                raise ProviderAuthError("tushare: token not configured")
            try:
                import tushare as ts
            except ImportError as exc:
                raise ProviderError("tushare package not installed") from exc
            self._pro = ts.pro_api(self._token)
        return self._pro

    @staticmethod
    def _ymd(d: str) -> str:
        return d.replace("-", "")

    def fetch_bars(
        self, codes: Sequence[str], start: str, end: str, *, now: datetime | None = None
    ) -> BarsResult:
        pro = self._client()
        now = now or cn_now()
        res = BarsResult()
        for raw_code in codes:
            code = normalize_code(raw_code)
            try:
                api = pro.index_daily if is_index(code) else pro.daily
                df = api(ts_code=_to_ts(code), start_date=self._ymd(start), end_date=self._ymd(end))
                res.bars[code] = self._convert(code, df, now)
                if not res.bars[code].empty:
                    res.source_by_code[code] = self.name
            except ProviderError as exc:
                res.failed[code] = str(exc)[:200]
            except Exception as exc:  # noqa: BLE001
                res.failed[code] = f"{type(exc).__name__}: {str(exc)[:160]}".replace(self._token or "\0", "***")
        return res

    def _convert(self, code: str, df: pd.DataFrame | None, now: datetime) -> pd.DataFrame:
        if df is None or df.empty:
            return empty_bars()
        recs = []
        for r in df.to_dict("records"):
            d = str(r["trade_date"])
            date = f"{d[:4]}-{d[4:6]}-{d[6:]}"
            close, vol = float(r["close"]), float(r["vol"])
            if not (math.isfinite(close) and close > 0 and math.isfinite(vol) and vol > 0):
                continue
            if not is_bar_final(date, now, True):
                continue
            amt = float(r["amount"]) * 1000.0 if pd.notna(r.get("amount")) else None
            shares, _ = normalize_volume_to_shares(code, vol, close, amt, r.get("low"), r.get("high"))
            pre = float(r["pre_close"]) if pd.notna(r.get("pre_close")) and float(r["pre_close"]) > 0 else float("nan")
            recs.append(
                {
                    "date": date,
                    "open": float(r["open"]),
                    "high": float(r["high"]),
                    "low": float(r["low"]),
                    "close": close,
                    "preclose": pre,
                    "volume": shares,
                    "amount": amt if amt else close * shares,
                    "source": self.name,
                    "preclose_source": "exchange" if math.isfinite(pre) else "ipo",
                    "is_final": True,
                }
            )
        return validate_raw_bars(pd.DataFrame(recs)) if recs else empty_bars()

    def fetch_trading_days(self, start: str, end: str) -> list[str]:
        pro = self._client()
        cal = pro.trade_cal(exchange="SSE", start_date=self._ymd(start), end_date=self._ymd(end), is_open="1")
        days = [f"{str(d)[:4]}-{str(d)[4:6]}-{str(d)[6:]}" for d in cal["cal_date"]]
        return sorted(days)

    def fetch_namechange(
        self,
        ts_code: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """Fetch full-market (SH60/SH68/SZ00/SZ30/BJ) PIT stock namechange intervals via ``pro.namechange``."""
        pro = self._client()
        params: dict[str, Any] = {}
        if ts_code:
            params["ts_code"] = ts_code if "." in str(ts_code) else _to_ts(str(ts_code))
        if start_date:
            params["start_date"] = self._ymd(str(start_date))
        if end_date:
            params["end_date"] = self._ymd(str(end_date))
        df = pro.namechange(**params)
        cols = ["code", "ts_code", "name", "start_date", "end_date", "change_reason"]
        if df is None or df.empty:
            return pd.DataFrame(columns=cols)
        out = df.copy()
        if "ts_code" in out.columns:
            out["code"] = [
                normalize_code(str(v)) if pd.notna(v) and str(v).strip() else None
                for v in out["ts_code"]
            ]
        elif "code" in out.columns:
            out["code"] = [
                normalize_code(str(v)) if pd.notna(v) and str(v).strip() else None
                for v in out["code"]
            ]
            out["ts_code"] = [_to_ts(c) if c else None for c in out["code"]]
        for col in ("name", "start_date", "end_date", "change_reason"):
            if col not in out.columns:
                out[col] = None
        out = out.dropna(subset=["code", "start_date"]).reset_index(drop=True)
        return out[cols]
