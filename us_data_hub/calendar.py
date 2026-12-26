"""Zero-dependency algorithmic NYSE trading calendar & early-close schedule for ``us_data_hub``.

Provides exact NYSE full-holiday and 13:00 ET early-close rules for any calendar year
(including 2026, 2027, 2028+ without static year ceilings or external repository imports),
matching ``cb_quant.market.ib_data.nyse_holidays`` and ``cb_quant.market.news_core.is_nyse_early_close``:

- Full holidays (NYSE Rule 7.2):
  * New Year's Day (Jan 1; observed Mon Jan 2 if Sunday; Saturday is NOT observed on prior Dec 31)
  * Martin Luther King Jr. Day (3rd Monday of January)
  * Washington's Birthday / Presidents' Day (3rd Monday of February)
  * Good Friday (2 days before Gregorian Easter Sunday via Anonymous Gregorian algorithm)
  * Memorial Day (last Monday of May)
  * Juneteenth National Independence Day (June 19, observed Fri/Mon; effective 2022+)
  * Independence Day (July 4, observed Fri/Mon)
  * Labor Day (1st Monday of September)
  * Thanksgiving Day (4th Thursday of November)
  * Christmas Day (Dec 25, observed Fri/Mon)
  * Historical one-off National Days of Mourning (e.g., 2018-12-05 G.H.W. Bush, 2025-01-09 Jimmy Carter)
- Early close (13:00 ET):
  * Day after Thanksgiving (Friday after 4th Thursday of November)
  * July 3 when Mon–Thu (Friday July 3 is observed full holiday when July 4 is Saturday)
  * December 24 when Mon–Thu (Friday Dec 24 is observed full holiday when Dec 25 is Saturday)
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from functools import lru_cache

# Historical one-off NYSE market closures (National Days of Mourning / extraordinary closures)
NYSE_SPECIAL_CLOSURES: frozenset[date] = frozenset(
    {
        date(2012, 10, 29),  # Hurricane Sandy
        date(2012, 10, 30),  # Hurricane Sandy
        date(2018, 12, 5),   # National Day of Mourning (George H. W. Bush)
        date(2025, 1, 9),    # National Day of Mourning (Jimmy Carter)
    }
)


def coerce_date(d: date | datetime | str) -> date:
    """Parse ``date``, ``datetime``, ``YYYY-MM-DD``, or ``YYYYMMDD`` into :class:`datetime.date`."""
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    s = str(d).strip()
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return date(int(s[:4]), int(s[5:7]), int(s[8:10]))
    digits = s.replace("-", "")
    if len(digits) >= 8 and digits[:8].isdigit():
        return date(int(digits[:4]), int(digits[4:6]), int(digits[6:8]))
    raise ValueError(f"Invalid date: {d!r}")


def _easter_sunday(year: int) -> date:
    """Gregorian Easter Sunday via the Anonymous Gregorian (Meeus/Jones/Butcher) algorithm."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l_val = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_val) // 451
    month, day = divmod(h + l_val - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return the n-th ``weekday`` (Mon=0..Sun=6) in ``(year, month)``; ``n=-1`` returns the last."""
    if n > 0:
        first = date(year, month, 1)
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = date(year, month + 1, 1) - timedelta(days=1) if month < 12 else date(year, 12, 31)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _observed(d: date, *, saturday_to_friday: bool = True) -> date | None:
    if d.weekday() == 5:
        return (d - timedelta(days=1)) if saturday_to_friday else None
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


@lru_cache(maxsize=64)
def nyse_holidays(year: int) -> frozenset[date]:
    """Return all full NYSE market holidays for ``year`` as a frozenset of :class:`datetime.date`."""
    yr = int(year)
    days: list[date | None] = [
        _observed(date(yr, 1, 1), saturday_to_friday=False),  # New Year's Day
        _nth_weekday(yr, 1, 0, 3),                            # MLK Day
        _nth_weekday(yr, 2, 0, 3),                            # Presidents' Day
        _easter_sunday(yr) - timedelta(days=2),               # Good Friday
        _nth_weekday(yr, 5, 0, -1),                           # Memorial Day
        _observed(date(yr, 7, 4)),                            # Independence Day
        _nth_weekday(yr, 9, 0, 1),                            # Labor Day
        _nth_weekday(yr, 11, 3, 4),                           # Thanksgiving Day
        _observed(date(yr, 12, 25)),                          # Christmas Day
    ]
    if yr >= 2022:
        days.append(_observed(date(yr, 6, 19)))               # Juneteenth (effective 2022)
    out = {d for d in days if d is not None and d.year == yr}
    for sp in NYSE_SPECIAL_CLOSURES:
        if sp.year == yr:
            out.add(sp)
    return frozenset(out)


@lru_cache(maxsize=64)
def nyse_early_close_days(year: int) -> frozenset[date]:
    """Return all NYSE 13:00 ET early-close trading days in ``year``."""
    yr = int(year)
    hols = nyse_holidays(yr)
    cands: list[date] = []
    # July 3 when Mon–Thu (Friday July 3 is full holiday when July 4 is Saturday)
    jul3 = date(yr, 7, 3)
    if jul3.weekday() < 4 and jul3 not in hols:
        cands.append(jul3)
    # Day after Thanksgiving (Friday after 4th Thursday of November)
    black_fri = _nth_weekday(yr, 11, 3, 4) + timedelta(days=1)
    if black_fri not in hols:
        cands.append(black_fri)
    # Christmas Eve Dec 24 when Mon–Thu (Friday Dec 24 is full holiday when Dec 25 is Saturday)
    dec24 = date(yr, 12, 24)
    if dec24.weekday() < 4 and dec24 not in hols:
        cands.append(dec24)
    return frozenset(cands)


def is_us_trading_day(d: date | datetime | str) -> bool:
    """Return True iff ``d`` is a regular NYSE trading day (weekday and not an NYSE holiday)."""
    dt = coerce_date(d)
    if dt.weekday() >= 5:
        return False
    return dt not in nyse_holidays(dt.year)


def is_nyse_early_close(d: date | datetime | str) -> bool:
    """Return True iff ``d`` is an NYSE 13:00 ET early-close half-day."""
    dt = coerce_date(d)
    if dt.weekday() >= 5:
        return False
    return dt in nyse_early_close_days(dt.year)


def nyse_close_time(d: date | datetime | str) -> time:
    """Return NYSE regular session close time in ET: 13:00 on early-close days, 16:00 otherwise."""
    return time(13, 0) if is_nyse_early_close(d) else time(16, 0)


def next_us_trading_day(d: date | datetime | str) -> date:
    """Return the first NYSE trading day strictly after ``d``."""
    cur = coerce_date(d) + timedelta(days=1)
    for _ in range(31):
        if is_us_trading_day(cur):
            return cur
        cur += timedelta(days=1)
    raise RuntimeError(f"Could not find next NYSE trading day after {d!r}")


def prev_us_trading_day(d: date | datetime | str) -> date:
    """Return the latest NYSE trading day strictly before ``d``."""
    cur = coerce_date(d) - timedelta(days=1)
    for _ in range(31):
        if is_us_trading_day(cur):
            return cur
        cur -= timedelta(days=1)
    raise RuntimeError(f"Could not find previous NYSE trading day before {d!r}")
