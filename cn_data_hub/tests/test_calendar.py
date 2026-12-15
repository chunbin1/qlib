from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from cn_data_hub import calendar as K
from cn_data_hub.chain import ProviderChain
from cn_data_hub.providers.fake import FakeProvider, make_raw_bars
from cn_data_hub.schema import Snapshot


def test_cn_now_is_shanghai_aware():
    n = K.cn_now()
    assert n.tzinfo is not None and n.utcoffset().total_seconds() == 8 * 3600


def test_past_dates_are_final_regardless_of_flag(cn_dt):
    assert K.is_bar_final("2026-12-11", cn_dt("2026-12-14 09:00"), provider_final_flag=False)


def test_today_final_only_from_1535_and_with_flag(cn_dt):
    assert not K.is_bar_final("2026-12-14", cn_dt("2026-12-14 15:34"))
    assert not K.is_bar_final("2026-12-14", cn_dt("2026-12-14 15:34:59"))
    assert K.is_bar_final("2026-12-14", cn_dt("2026-12-14 15:35"))
    assert K.is_bar_final("2026-12-14", cn_dt("2026-12-14 23:00"))
    assert not K.is_bar_final("2026-12-14", cn_dt("2026-12-14 15:40"), provider_final_flag=False)  # Tencent row[9]==''


def test_future_dates_never_final(cn_dt):
    assert not K.is_bar_final("2026-12-15", cn_dt("2026-12-14 23:59"))


def test_naive_and_foreign_tz_now_are_interpreted_in_shanghai():
    assert K.is_bar_final("2026-12-14", datetime(2026, 12, 14, 15, 35))
    assert not K.is_bar_final("2026-12-14", datetime(2026, 12, 14, 15, 34))
    # 07:36 UTC == 15:36 CST
    assert K.is_bar_final("2026-12-14", datetime(2026, 12, 14, 7, 36, tzinfo=ZoneInfo("UTC")))
    assert not K.is_bar_final("2026-12-14", datetime(2026, 12, 14, 7, 0, tzinfo=ZoneInfo("UTC")))


@pytest.mark.parametrize(
    "ts,expected",
    [("20261214150003", True), ("202612141500", True), ("20261214145959", False), ("", False), (None, False), ("2026121", False), ("abcdefghijkl", False)],
)
def test_post_close_timestamp(ts, expected):
    assert K.is_post_close_timestamp(ts) is expected


def _chain(days, snaps=None, now="2026-12-14 17:00"):
    dates = list(days)
    idx = make_raw_bars(dates, [4000.0 + i for i in range(len(dates))], prev_close=3999.0)
    fake = FakeProvider("fake", bars={"SH000300": idx}, snapshots=snaps or {})
    n = datetime.strptime(now, "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo("Asia/Shanghai"))
    return ProviderChain([fake], now_fn=lambda: n)


def _snap(date, ts, vol=1e10, post=True):
    return Snapshot("SH000300", "沪深300", date, ts, 1, 1, 1, 1, 1, vol, 1e11, 0.1, post)


def test_confirm_trading_days_from_bars():
    ch = _chain(["2026-12-10", "2026-12-11"])
    assert K.confirm_trading_days(ch, "2026-12-01", "2026-12-14", "2026-12-14") == ["2026-12-10", "2026-12-11"]
    # target caps the window
    assert K.confirm_trading_days(ch, "2026-12-01", "2026-12-14", "2026-12-10") == ["2026-12-10"]


def test_confirm_trading_days_same_day_post_close_snapshot():
    snap = {"SH000300": _snap("2026-12-14", "20261214150003")}
    ch = _chain(["2026-12-10", "2026-12-11"], snap)
    assert K.confirm_trading_days(ch, "2026-12-01", "2026-12-14", "2026-12-14") == ["2026-12-10", "2026-12-11", "2026-12-14"]


@pytest.mark.parametrize(
    "snap",
    [
        _snap("2026-12-14", "20261214145900", post=False),  # before close
        _snap("2026-12-14", "20261214150003", vol=0.0),  # no volume (holiday / stale)
        _snap("2026-12-11", "20261211150003"),  # not the target date
    ],
)
def test_confirm_trading_days_rejects_unconfirmed_snapshot(snap):
    ch = _chain(["2026-12-10", "2026-12-11"], {"SH000300": snap})
    assert K.confirm_trading_days(ch, "2026-12-01", "2026-12-14", "2026-12-14") == ["2026-12-10", "2026-12-11"]


def test_confirm_trading_days_never_raises_when_snapshot_provider_fails():
    snapless = FakeProvider("fake", bars={"SH000300": make_raw_bars(["2026-12-11"], [4000.0], prev_close=3999.0)}, raise_on={"fetch_snapshots": RuntimeError("down")})
    ch = ProviderChain([snapless], now_fn=lambda: datetime(2026, 12, 14, 17, 0, tzinfo=ZoneInfo("Asia/Shanghai")))
    assert K.confirm_trading_days(ch, "2026-12-01", "2026-12-14", "2026-12-14") == ["2026-12-11"]
