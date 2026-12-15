"""Canonical data structures shared by every ``cn_data_hub`` provider and pipeline.

The raw bar frame (``RAW_BAR_COLUMNS``) is a superset of the legacy
``fetch_baostock_bars_raw`` frame so the legacy normalizer math can be reused verbatim.
All prices are RAW (unadjusted) yuan, ``volume`` is always **shares** and ``amount`` is yuan.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

RAW_BAR_COLUMNS: tuple[str, ...] = (
    "date",
    "open",
    "high",
    "low",
    "close",
    "preclose",
    "volume",
    "amount",
    "pctChg",
    "source",
    "preclose_source",
    "is_final",
)

#: allowed values of the ``preclose_source`` column.
PRECLOSE_SOURCES: tuple[str, ...] = ("exchange", "prev_close", "corp_action", "qfq_fallback", "ipo")

BOARDS: tuple[str, ...] = ("star", "chinext", "main_sh", "main_sz", "bj", "index")

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_FLOAT_COLS = ("open", "high", "low", "close", "preclose", "volume", "amount", "pctChg")


def empty_bars() -> pd.DataFrame:
    """Return an empty, correctly typed raw-bar frame."""
    df = pd.DataFrame({c: pd.Series(dtype="float64") for c in RAW_BAR_COLUMNS})
    for c in ("date", "source", "preclose_source"):
        df[c] = df[c].astype("object")
    df["is_final"] = df["is_final"].astype(bool)
    return df


def validate_raw_bars(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalise a raw-bar frame; returns a new frame with ``RAW_BAR_COLUMNS`` order.

    * Required columns: ``date, open, high, low, close, volume``.
    * Optional columns are filled: ``preclose`` (NaN), ``amount`` (NaN), ``pctChg`` (derived from
      ``close/preclose`` when possible), ``source`` (``""``), ``preclose_source`` (``"ipo"`` for NaN preclose,
      else ``"prev_close"``), ``is_final`` (True).
    * Output is sorted by date, de-duplicated on date (last wins) with float64 numeric dtypes.
    * Raises ``ValueError`` for malformed dates or rows with ``close <= 0`` / ``volume <= 0`` / non-finite OHLC.
    """
    if df is None:
        raise ValueError("raw bars frame is None")
    missing = [c for c in ("date", "open", "high", "low", "close", "volume") if c not in df.columns]
    if missing:
        raise ValueError(f"raw bars missing required columns: {missing}")
    out = df.copy()
    if out.empty:
        return empty_bars()

    out["date"] = out["date"].astype(str).str.strip()
    bad_dates = [d for d in out["date"] if not _DATE_RE.match(d)]
    if bad_dates:
        raise ValueError(f"raw bars contain malformed dates: {bad_dates[:3]}")

    for c in _FLOAT_COLS:
        if c not in out.columns:
            out[c] = np.nan
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")

    for c in ("open", "high", "low", "close", "volume"):
        if not np.isfinite(out[c].to_numpy()).all():
            raise ValueError(f"raw bars contain non-finite values in {c}")
    if (out["close"] <= 0).any():
        raise ValueError("raw bars contain close <= 0")
    if (out["volume"] <= 0).any():
        raise ValueError("raw bars contain volume <= 0")

    if "source" not in out.columns:
        out["source"] = ""
    out["source"] = out["source"].fillna("").astype(str)
    if "preclose_source" not in out.columns:
        out["preclose_source"] = np.where(out["preclose"].isna(), "ipo", "prev_close")
    out["preclose_source"] = out["preclose_source"].fillna("").astype(str)
    if "is_final" not in out.columns:
        out["is_final"] = True
    out["is_final"] = out["is_final"].fillna(True).astype(bool)

    derived = (out["close"] / out["preclose"] - 1.0) * 100.0
    derived = derived.where(np.isfinite(derived) & (out["preclose"] > 0))
    out["pctChg"] = out["pctChg"].where(out["pctChg"].notna(), derived)

    out = out.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    return out[list(RAW_BAR_COLUMNS)]


@dataclass
class Snapshot:
    """Latest-day quote snapshot (volume in shares, amount in yuan)."""

    code: str
    name: str
    date: str
    timestamp: str  # YYYYMMDDHHMMSS
    open: float
    high: float
    low: float
    close: float
    preclose: float
    volume: float
    amount: float
    pct_chg: float
    is_post_close: bool

    def to_legacy_quote(self) -> dict[str, Any]:
        """Return the legacy ``fetch_tencent_quotes`` dict used by ``compute_market_stats``."""
        return {
            "name": self.name,
            "date": self.date,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "pre_close": self.preclose,
            "volume": self.volume,
            "amount": self.amount,
            "pct_chg": self.pct_chg,
            "timestamp": self.timestamp,
        }


@dataclass
class InstrumentInfo:
    """Static instrument metadata (``board`` in :data:`BOARDS`)."""

    code: str
    name: str
    list_date: str | None
    is_st: bool
    board: str


@dataclass
class BarsResult:
    """Outcome of a bars fetch: final bars per code plus per-code failures (secret-free texts)."""

    bars: dict[str, pd.DataFrame] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    source_by_code: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Constituents:
    """Index constituents (Qlib upper codes, e.g. ``SH600519``)."""

    codes: tuple[str, ...]
    names: dict[str, str]
    asof: str | None
    source: str
    stale: bool


def finite_positive(x: Any) -> bool:
    """True when ``x`` is a finite float > 0."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v > 0
