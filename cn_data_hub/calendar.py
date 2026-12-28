"""Finality rules (design §4.6) and trading-day confirmation (§4.5)."""

from __future__ import annotations

from datetime import datetime, time
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

if TYPE_CHECKING:  # pragma: no cover
    from .chain import ProviderChain

CN_TZ = ZoneInfo("Asia/Shanghai")
FINAL_CUTOFF = time(15, 35)
POST_CLOSE_HHMMSS = 150000


def cn_now() -> datetime:
    """Current time in Asia/Shanghai."""
    return datetime.now(CN_TZ)


def _as_cn(now: datetime | None) -> datetime:
    if now is None:
        return cn_now()
    if now.tzinfo is None:
        return now.replace(tzinfo=CN_TZ)
    return now.astimezone(CN_TZ)


def is_bar_final(date: str, now: datetime | None = None, provider_final_flag: bool = True) -> bool:
    """A bar for ``date`` is final iff ``date < today_cn`` or (``date == today_cn``, ``now >= 15:35`` and the
    provider marks it complete). Future dates are never final."""
    n = _as_cn(now)
    today = n.strftime("%Y-%m-%d")
    d = str(date).strip()
    if d < today:
        return True
    if d == today:
        return bool(provider_final_flag) and n.time() >= FINAL_CUTOFF
    return False


def is_post_close_timestamp(ts: str | None) -> bool:
    """Tencent quote timestamp ``YYYYMMDDHHMMSS`` numeric, >= 12 digits and at/after 15:00."""
    s = (str(ts) if ts is not None else "").strip()
    if not s or not s.isdigit() or len(s) < 12:
        return False
    return int(s[8:12]) >= 1500


def confirm_trading_days(chain: "ProviderChain", start: str, end: str, target: str) -> list[str]:
    """Dates in ``[start, min(end, target)]`` confirmed as sessions.

    A date is confirmed by a final ``SH000300`` bar from the bars chain (``chain.trading_days``) or — same-day
    only — by a post-close ``SH000300`` snapshot (``date == d``, ``ts >= 15:00:00``, ``volume > 0``).
    Never raises: unconfirmable dates are simply absent.
    """
    hi = min(end, target)
    days = [d for d in chain.trading_days(start, hi) if start <= d <= hi]
    if target <= end and target >= start and target not in days:
        try:
            snap: Any = chain.snapshots(["SH000300"]).get("SH000300")
        except Exception as exc:  # noqa: BLE001 - confirmation is best-effort
            import sys

            print(f"[cn_data_hub][WARN] SH000300 post-close snapshot probe failed: {exc}", file=sys.stderr)
            snap = None
        if (
            snap is not None
            and snap.date == target
            and snap.is_post_close
            and int(str(snap.timestamp)[8:14].ljust(6, "0") or 0) >= POST_CLOSE_HHMMSS
            and float(snap.volume) > 0
        ):
            days.append(target)
    return sorted(set(days))
