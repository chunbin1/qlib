import numpy as np
import pandas as pd
import pytest

from qlib.backtest.utils import TradeCalendarManager


def _make_calendar(
    dates: list[str],
    freq: str = "day",
    start_index: int = 0,
    as_datetime64: bool = False,
) -> TradeCalendarManager:
    cal = object.__new__(TradeCalendarManager)
    cal.level_infra = None
    cal.freq = freq
    cal._calendar = (
        np.array(dates, dtype="datetime64[ns]")
        if as_datetime64
        else np.array([pd.Timestamp(d) for d in dates])
    )
    cal.start_index = start_index
    cal.end_index = len(dates) - 1
    cal.start_time = pd.Timestamp(cal._calendar[start_index])
    cal.end_time = pd.Timestamp(cal._calendar[cal.end_index])
    cal.trade_len = cal.end_index - cal.start_index + 1
    cal.trade_step = 0
    return cal


def test_get_step_time_at_final_calendar_day_without_future_calendar():
    cal = _make_calendar(["2026-12-11", "2026-12-14", "2026-12-15"], freq="day")
    # Middle step still uses next calendar day - 1s
    start_mid, end_mid = cal.get_step_time(trade_step=0)
    assert start_mid == pd.Timestamp("2026-12-11 00:00:00")
    assert end_mid == pd.Timestamp("2026-12-13 23:59:59")

    # Final step (index == len - 1) must not raise IndexError when day_future.txt is absent
    start_last, end_last = cal.get_step_time(trade_step=2)
    assert start_last == pd.Timestamp("2026-12-15 00:00:00")
    assert end_last == pd.Timestamp("2026-12-15 23:59:59")

    # Shifted lookup from final step still resolves previous trading day
    pred_start, pred_end = cal.get_step_time(trade_step=2, shift=1)
    assert pred_start == pd.Timestamp("2026-12-14 00:00:00")
    assert pred_end == pd.Timestamp("2026-12-14 23:59:59")


def test_get_step_time_at_final_minute_bar_without_future_calendar():
    cal = _make_calendar(["2026-12-15 14:58:00", "2026-12-15 14:59:00"], freq="1min")
    start_last, end_last = cal.get_step_time(trade_step=1)
    assert start_last == pd.Timestamp("2026-12-15 14:59:00")
    assert end_last == pd.Timestamp("2026-12-15 14:59:59")

    cal_5m = _make_calendar(["2026-12-15 14:50:00", "2026-12-15 14:55:00"], freq="5min")
    s5, e5 = cal_5m.get_step_time(trade_step=1)
    assert s5 == pd.Timestamp("2026-12-15 14:55:00")
    assert e5 == pd.Timestamp("2026-12-15 14:59:59")


def test_get_step_time_week_month_and_datetime64_alignment():
    # Holiday-shifted Thursday 2026-10-08 -> next Monday 2026-10-12 minus 1s
    cal_w = _make_calendar(["2026-09-28", "2026-10-08"], freq="week", as_datetime64=True)
    sw, ew = cal_w.get_step_time(trade_step=1)
    assert sw == pd.Timestamp("2026-10-08 00:00:00")
    assert ew == pd.Timestamp("2026-10-11 23:59:59")

    # Holiday-shifted month start 2026-10-08 -> 2026-11-01 minus 1s
    cal_m = _make_calendar(["2026-09-01", "2026-10-08"], freq="month", as_datetime64=True)
    sm, em = cal_m.get_step_time(trade_step=1)
    assert sm == pd.Timestamp("2026-10-08 00:00:00")
    assert em == pd.Timestamp("2026-10-31 23:59:59")


def test_get_step_time_zero_or_custom_freq_fallback_and_start_offset():
    # 0day must not produce end < start; falls back to calendar delta
    cal_zero = _make_calendar(["2026-12-10", "2026-12-12", "2026-12-15"], freq="0day", start_index=1)
    sz, ez = cal_zero.get_step_time(trade_step=1)
    assert sz == pd.Timestamp("2026-12-15 00:00:00")
    assert ez == pd.Timestamp("2026-12-17 23:59:59")

    # Single-element custom freq falls back to +1 day
    cal_single = _make_calendar(["2026-12-15"], freq="custom")
    ss, es = cal_single.get_step_time(trade_step=0)
    assert ss == pd.Timestamp("2026-12-15 00:00:00")
    assert es == pd.Timestamp("2026-12-15 23:59:59")


def test_get_step_time_past_calendar_end_still_raises_index_error():
    cal = _make_calendar(["2026-12-14", "2026-12-15"], freq="day")
    with pytest.raises(IndexError):
        cal.get_step_time(trade_step=1, shift=-1)
