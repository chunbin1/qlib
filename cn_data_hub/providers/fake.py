"""In-memory provider for offline tests (and shadow harness tests) with failure injection."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..schema import BarsResult, Constituents, InstrumentInfo, Snapshot, empty_bars, validate_raw_bars
from .base import BaseProvider, Capability, NotSupported, ProviderError


def make_raw_bars(
    dates: Sequence[str],
    closes: Sequence[float],
    *,
    volume: float | Sequence[float] = 1_000_000.0,
    amount: Sequence[float] | None = None,
    source: str = "fake",
    prev_close: float | None = None,
    preclose: Sequence[float] | None = None,
    preclose_source: Sequence[str] | str | None = None,
    spread: float = 0.01,
    is_final: bool | Sequence[bool] = True,
) -> pd.DataFrame:
    """Build a valid raw-bar frame. ``open = prev close``, ``high/low = close*(1±spread)`` (bracketing open).

    ``preclose`` defaults to the previous close (``prev_close`` seeds the first row; without it the first row is
    NaN/``ipo``). ``amount`` defaults to ``close*volume`` so vwap equals the close (inside [low, high]).
    """
    n = len(dates)
    closes_a = np.asarray(closes, dtype=float)
    vol = np.full(n, float(volume)) if np.isscalar(volume) else np.asarray(volume, dtype=float)
    prev = np.concatenate([[prev_close if prev_close is not None else np.nan], closes_a[:-1]])
    pre = prev if preclose is None else np.asarray(preclose, dtype=float)
    opens = np.where(np.isfinite(prev), prev, closes_a)
    high = np.maximum(closes_a, opens) * (1.0 + spread)
    low = np.minimum(closes_a, opens) * (1.0 - spread)
    amt = closes_a * vol if amount is None else np.asarray(amount, dtype=float)
    if preclose_source is None:
        psrc: Any = np.where(np.isfinite(pre), "prev_close", "ipo")
    elif isinstance(preclose_source, str):
        psrc = [preclose_source] * n
    else:
        psrc = list(preclose_source)
    df = pd.DataFrame(
        {
            "date": list(dates),
            "open": opens,
            "high": high,
            "low": low,
            "close": closes_a,
            "preclose": pre,
            "volume": vol,
            "amount": amt,
            "source": source,
            "preclose_source": psrc,
            "is_final": is_final,
        }
    )
    return validate_raw_bars(df)


class FakeProvider(BaseProvider):
    """Deterministic in-memory provider.

    Parameters
    ----------
    bars: ``{code: frame}`` served for ``fetch_bars`` (filtered to ``[start, end]``).
    fail_codes: ``{code: error text}`` reported in ``BarsResult.failed``.
    raise_on: ``{method_name: Exception}`` raised by that method (e.g. ``{"fetch_bars": ProviderAuthError("x")}``).
    """

    def __init__(
        self,
        name: str = "fake",
        *,
        bars: Mapping[str, pd.DataFrame] | None = None,
        snapshots: Mapping[str, Snapshot] | None = None,
        universe: Mapping[str, InstrumentInfo] | None = None,
        constituents: Constituents | None = None,
        trading_days: Sequence[str] | None = None,
        capabilities: Sequence[Capability] | None = None,
        fail_codes: Mapping[str, str] | None = None,
        raise_on: Mapping[str, BaseException] | None = None,
        is_available: bool = True,
    ):
        self.name = name
        self.capabilities = frozenset(capabilities if capabilities is not None else Capability)
        self.bars: dict[str, pd.DataFrame] = {k: validate_raw_bars(v) for k, v in (bars or {}).items()}
        self.snapshots: dict[str, Snapshot] = dict(snapshots or {})
        self.universe: dict[str, InstrumentInfo] = dict(universe or {})
        self.constituents = constituents
        self.trading_days = list(trading_days) if trading_days is not None else None
        self.fail_codes: dict[str, str] = dict(fail_codes or {})
        self.raise_on: dict[str, BaseException] = dict(raise_on or {})
        self.is_available = is_available
        self.calls: list[tuple[str, tuple]] = []

    # -- helpers ---------------------------------------------------------------------
    def set_bars(self, code: str, df: pd.DataFrame) -> None:
        self.bars[code] = validate_raw_bars(df)

    def calls_to(self, method: str) -> list[tuple]:
        return [args for m, args in self.calls if m == method]

    def _enter(self, method: str, cap: Capability, args: tuple) -> None:
        self.calls.append((method, args))
        if cap not in self.capabilities:
            raise NotSupported(f"{self.name}: {cap.value} not supported")
        exc = self.raise_on.get(method)
        if exc is not None:
            raise exc

    # -- Provider API ------------------------------------------------------------------
    def available(self) -> bool:
        return self.is_available

    def fetch_bars(
        self, codes: Sequence[str], start: str, end: str, *, now: datetime | None = None
    ) -> BarsResult:
        self._enter("fetch_bars", Capability.BARS, (tuple(codes), start, end))
        res = BarsResult()
        for code in codes:
            if code in self.fail_codes:
                res.failed[code] = self.fail_codes[code]
                continue
            df = self.bars.get(code)
            if df is None or df.empty:
                res.bars[code] = empty_bars()
                continue
            sub = df[(df["date"] >= start) & (df["date"] <= end) & df["is_final"]].reset_index(drop=True)
            res.bars[code] = sub.copy()
            res.source_by_code[code] = self.name
        return res

    def fetch_snapshots(self, codes: Sequence[str]) -> dict[str, Snapshot]:
        self._enter("fetch_snapshots", Capability.SNAPSHOT, (tuple(codes),))
        return {c: self.snapshots[c] for c in codes if c in self.snapshots}

    def fetch_trading_days(self, start: str, end: str) -> list[str]:
        self._enter("fetch_trading_days", Capability.CALENDAR, (start, end))
        if self.trading_days is not None:
            days = self.trading_days
        else:
            ref = self.bars.get("SH000300")
            if ref is None:
                raise ProviderError(f"{self.name}: no calendar source")
            days = ref["date"].tolist()
        return [d for d in days if start <= d <= end]

    def fetch_universe(self, board: str = "star") -> dict[str, InstrumentInfo]:
        self._enter("fetch_universe", Capability.UNIVERSE, (board,))
        return {k: v for k, v in self.universe.items() if board in ("all", v.board)}

    def fetch_constituents(self, index: str = "csi300") -> Constituents:
        self._enter("fetch_constituents", Capability.CONSTITUENTS, (index,))
        if self.constituents is None:
            raise ProviderError(f"{self.name}: no constituents configured")
        return self.constituents
