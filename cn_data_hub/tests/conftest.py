"""Shared fixtures/builders for cn_data_hub tests (all offline; no network, no production paths)."""

from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

FIXTURES = Path(__file__).parent / "fixtures"
CN = ZoneInfo("Asia/Shanghai")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "live: hits real vendor endpoints (read-only); deselect with -m 'not live'")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    import os

    if os.environ.get("CN_DATA_HUB_LIVE") == "1":
        return
    skip = pytest.mark.skip(reason="live smoke disabled (set CN_DATA_HUB_LIVE=1)")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def cn_dt() -> Callable[[str], datetime]:
    """``cn_dt("2026-12-14 15:34")`` -> tz-aware Asia/Shanghai datetime."""

    def make(s: str) -> datetime:
        fmt = "%Y-%m-%d %H:%M:%S" if s.count(":") == 2 else "%Y-%m-%d %H:%M"
        return datetime.strptime(s, fmt).replace(tzinfo=CN)

    return make


# ------------------------------------------------------------------------------------------------
# Tencent text builders
# ------------------------------------------------------------------------------------------------
def kline_text(tx_code: str, rows: list[list[Any]], key: str = "day") -> str:
    return "kline_day=" + json.dumps({"code": 0, "msg": "", "data": {tx_code: {key: rows, "qt": {}}}})


def quote_line(
    tx: str,
    name: str,
    close: float,
    pre: float,
    raw_vol: float,
    amount_wan: float,
    *,
    ts: str = "20261214150003",
    high: float | None = None,
    low: float | None = None,
    open_: float | None = None,
) -> str:
    p = [""] * 50
    p[0], p[1], p[2] = "1", name, tx[2:]
    p[3], p[4], p[5], p[6] = str(close), str(pre), str(open_ if open_ is not None else pre), str(raw_vol)
    p[30], p[31], p[32] = ts, "0", f"{(close / pre - 1) * 100:.2f}"
    p[33], p[34] = str(high if high is not None else close), str(low if low is not None else close)
    p[35] = f"{close}/{raw_vol}/{amount_wan * 10000:.0f}"
    p[36], p[37] = str(raw_vol), str(amount_wan)
    return f'v_{tx}="' + "~".join(p) + '";'


@pytest.fixture
def kline_builder() -> Callable[..., str]:
    return kline_text


@pytest.fixture
def quote_builder() -> Callable[..., str]:
    return quote_line


# ------------------------------------------------------------------------------------------------
# Hithink synthetic parquet builders
# ------------------------------------------------------------------------------------------------
def ms_of(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=CN).timestamp() * 1000)


def hithink_daily_parquet(rows: list[tuple[str, str, float, float, float, float, float, float]]) -> bytes:
    """rows: ``(thscode, date, open, high, low, close, volume_shares, turnover_yuan)``."""
    df = pd.DataFrame(
        {
            "thscode": [r[0] for r in rows],
            "currency": "CNY",
            "interval": "1d",
            "adjusted": "none",
            "date_ms": [ms_of(r[1]) for r in rows],
            "open_price": [r[2] for r in rows],
            "high_price": [r[3] for r in rows],
            "low_price": [r[4] for r in rows],
            "close_price": [r[5] for r in rows],
            "volume": [float(r[6]) for r in rows],
            "turnover": [float(r[7]) for r in rows],
        }
    )
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def hithink_adj_parquet(rows: list[tuple[str, str, float, float, float, float]]) -> bytes:
    """rows: ``(thscode, ex_date, dividend_per_share, per_share_bonus, allotment_ratio, allotment_price)``."""
    df = pd.DataFrame(
        {
            "thscode": [r[0] for r in rows],
            "ticker": [r[0][:6] for r in rows],
            "ex_date_ms": [ms_of(r[1]) for r in rows],
            "dividend_per_share": [r[2] for r in rows],
            "per_share_bonus": [r[3] for r in rows],
            "allotment_ratio": [r[4] for r in rows],
            "allotment_price": [r[5] for r in rows],
            "currency": "CNY",
        }
    )
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()
