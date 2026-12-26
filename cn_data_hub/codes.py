"""Code conversions, board classification and the unit-agnostic volume guard.

Canonical code = upper-case Qlib style ``SH688617`` / ``SZ000001`` / ``BJ430047``.
"""

from __future__ import annotations

import datetime as _dt
import math
from typing import Any

_EXCHANGES = ("SH", "SZ", "BJ")

CHINEXT_REFORM_DATE = _dt.date(2020, 8, 24)
MAIN_REGISTRATION_DATE = _dt.date(2023, 4, 10)
MAIN_ST_5PCT_END_DATE = _dt.date(2026, 7, 6)

_CSINDEX_EXCHANGE = {
    "上海证券交易所": "SH",
    "深圳证券交易所": "SZ",
    "北京证券交易所": "BJ",
    "SSE": "SH",
    "SZSE": "SZ",
    "BSE": "BJ",
    "SH": "SH",
    "SZ": "SZ",
    "BJ": "BJ",
}


def normalize_code(code: str) -> str:
    """Accept ``sh688617`` / ``SH688617`` / ``688617.SH`` / ``688617.sh`` and return ``SH688617``."""
    s = str(code).strip().upper()
    if "." in s:
        num, ex = s.split(".", 1)
        s = f"{ex}{num}"
    if len(s) != 8 or s[:2] not in _EXCHANGES or not s[2:].isdigit():
        raise ValueError(f"invalid A-share code: {code!r}")
    return s


def to_tencent(code: str) -> str:
    """``SH688617`` -> ``sh688617``."""
    return normalize_code(code).lower()


def to_ths(code: str) -> str:
    """``SH688617`` -> ``688617.SH`` (Hithink ``thscode``)."""
    s = normalize_code(code)
    return f"{s[2:]}.{s[:2]}"


def from_ths(thscode: str) -> str:
    """``688617.SH`` -> ``SH688617``."""
    s = str(thscode).strip().upper()
    if "." not in s:
        raise ValueError(f"invalid thscode: {thscode!r}")
    num, ex = s.split(".", 1)
    if ex not in _EXCHANGES or not num.isdigit() or len(num) != 6:
        raise ValueError(f"invalid thscode: {thscode!r}")
    return f"{ex}{num}"


def from_csindex(code: str, exchange_cn: str) -> str:
    """``("000001", "深圳证券交易所")`` -> ``SZ000001``."""
    num = str(code).strip().zfill(6)
    ex = _CSINDEX_EXCHANGE.get(str(exchange_cn).strip())
    if ex is None:
        raise ValueError(f"unknown csindex exchange: {exchange_cn!r}")
    if not num.isdigit() or len(num) != 6:
        raise ValueError(f"invalid csindex code: {code!r}")
    return f"{ex}{num}"


def is_index(code: str) -> bool:
    """True for ``SH000*`` and ``SZ399*`` index codes."""
    s = str(code).strip().upper()
    return len(s) == 8 and s.startswith(("SH000", "SZ399")) and s[2:].isdigit()


def is_star(code: str) -> bool:
    """STAR Market stock (``SH688*`` / ``SH689*``)."""
    s = str(code).strip().upper()
    return len(s) == 8 and s.startswith(("SH688", "SH689")) and s[2:].isdigit()


def board(code: str) -> str:
    """One of ``star, chinext, main_sh, main_sz, bj, index``."""
    s = normalize_code(code)
    if is_index(s):
        return "index"
    if is_star(s):
        return "star"
    if s.startswith("SZ30"):
        return "chinext"
    if s.startswith("BJ"):
        return "bj"
    if s.startswith("SH"):
        return "main_sh"
    return "main_sz"


def _coerce_trade_date(trade_date: Any) -> _dt.date | None:
    if trade_date is None:
        return None
    if isinstance(trade_date, _dt.datetime):
        return trade_date.date()
    if isinstance(trade_date, _dt.date):
        return trade_date
    s = str(trade_date).strip()[:10]
    if len(s) == 8 and s.isdigit():
        return _dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
    return _dt.date.fromisoformat(s)


def daily_limit_ratio(
    code: str,
    trade_date: Any = None,
    *,
    is_st: bool = False,
    listed_trading_days: int | None = None,
) -> float | None:
    """Authoritative A-share daily price-limit ratio (returns ``None`` when no price limit applies).

    Covers:
      - STAR (``SH688/689``): no limit first 5 trading days, then 20%.
      - ChiNext (``SZ300/301/302``): 10% pre-2020-08-24; post-2020-08-24 no limit first 5 trading days, then 20%.
      - Main Board (``SH60/SZ00``): post-2023-04-10 no limit first 5 trading days; non-ST 10%;
        Main ST is 5% strictly before 2026-07-06 and 10% on/after 2026-07-06.
      - BJ (``BJ*``): no limit Day 1, then 30%.
      - Index: 0.0 (n/a).
    """
    b = board(code)
    if b == "index":
        return 0.0
    td = _coerce_trade_date(trade_date)
    if listed_trading_days is not None and listed_trading_days >= 1:
        if b == "star" and listed_trading_days <= 5:
            return None
        if b == "chinext" and listed_trading_days <= 5 and (td is None or td >= CHINEXT_REFORM_DATE):
            return None
        if b in ("main_sh", "main_sz") and listed_trading_days <= 5 and td is not None and td >= MAIN_REGISTRATION_DATE:
            return None
        if b == "bj" and listed_trading_days == 1:
            return None
    if b == "star":
        return 0.20
    if b == "chinext":
        return 0.20 if (td is None or td >= CHINEXT_REFORM_DATE) else 0.10
    if b == "bj":
        return 0.30
    if is_st:
        if td is not None and td >= MAIN_ST_5PCT_END_DATE:
            return 0.10
        return 0.05
    return 0.10


def limit_pct(code: str, is_st: bool = False, *, trade_date: Any = None) -> float:
    """Daily price-limit in percent (STAR/ChiNext 20, main 10, main-ST 5 pre-2026-07-06 else 10, BJ 30, index 0)."""
    ratio = daily_limit_ratio(code, trade_date=trade_date, is_st=is_st)
    return 0.0 if ratio is None else ratio * 100.0


def build_board_limit_pct_df(
    cal: Any,
    codes: Any,
    is_st: Any = None,
) -> Any:
    """Vectorized canonical A-share daily price-limit ratio DataFrame ``(T, N)`` float32.

    Single source of truth for all CN feature builders & backtest engines:
      - STAR (``SH688/689``): 0.20
      - ChiNext (``SZ30*``): 0.10 before ``2020-08-24``, 0.20 on/after ``2020-08-24``
      - BJ (``BJ*``): 0.30
      - Main Board (``SH60/SZ00``): 0.10; ST is 0.05 strictly before ``2026-07-06`` and 0.10 on/after ``2026-07-06``.
    """
    import numpy as np
    import pandas as pd

    cal_idx = pd.DatetimeIndex(cal)
    code_list = list(codes)
    lim_pct = pd.DataFrame(0.10, index=cal_idx, columns=code_list, dtype="float32")
    star_cols = [c for c in code_list if is_star(c)]
    chinext_cols = [c for c in code_list if str(c).strip().upper().startswith("SZ30")]
    bse_cols = [c for c in code_list if str(c).strip().upper().startswith("BJ")]
    main_cols = [c for c in code_list if str(c).strip().upper().startswith(("SH60", "SZ00"))]

    if star_cols:
        lim_pct[star_cols] = np.float32(0.20)
    if bse_cols:
        lim_pct[bse_cols] = np.float32(0.30)
    if chinext_cols:
        lim_pct.loc[cal_idx >= pd.Timestamp(CHINEXT_REFORM_DATE), chinext_cols] = np.float32(0.20)
    if main_cols and is_st is not None:
        pre_st_reform = pd.Series(cal_idx < pd.Timestamp(MAIN_ST_5PCT_END_DATE), index=cal_idx)
        main_st = is_st[main_cols].reindex(index=cal_idx).fillna(False).astype(bool)
        main_st_5pct = main_st.mul(pre_st_reform, axis=0)
        lim_pct[main_cols] = lim_pct[main_cols].where(~main_st_5pct, np.float32(0.05))
    return lim_pct


def min_buy_lot_size(code: str) -> int:
    """Minimum buy order share count (STAR 200 shares; all other A-shares 100 shares)."""
    return 200 if is_star(normalize_code(code)) else 100


def calc_buy_lot_qty(code: str, target_shares: float) -> int:
    """Authoritative A-share buy lot rounding: STAR 200+1 rule (>=200, step 1), others 100-share lots."""
    if not (math.isfinite(target_shares) and target_shares > 0):
        return 0
    if is_star(normalize_code(code)):
        qty = int(math.floor(target_shares))
        return qty if qty >= 200 else 0
    return (int(math.floor(target_shares)) // 100) * 100


def calc_sell_lot_qty(code: str, target_shares: float, held_shares: int) -> int:
    """Authoritative A-share sell lot rounding: STAR >=200 step 1 or full odd-lot liquidation; others 100-lot or full."""
    held = max(0, int(held_shares))
    if held <= 0 or not (math.isfinite(target_shares) and target_shares > 0):
        return 0
    if target_shares >= held - 1e-6:
        return held
    if is_star(normalize_code(code)):
        if held < 200:
            return held
        qty = int(math.floor(target_shares))
        if held - qty < 200:
            return held
        return max(0, qty)
    if held < 100:
        return held
    qty = (int(math.floor(target_shares)) // 100) * 100
    if held - qty < 100:
        return held
    return qty


def normalize_volume_to_shares(
    code: str,
    raw_vol: float,
    close: float,
    amount_yuan: float | None,
    low: float | None = None,
    high: float | None = None,
    *,
    index_multiplier: float = 100.0,
) -> tuple[float, float]:
    """Unit-agnostic share-vs-lot guard. Returns ``(shares, multiplier)``.

    1. Index codes: ``raw_vol * index_multiplier`` (Tencent reports index volume in lots).
    2. Otherwise pick the unique ``m in (1, 100)`` such that ``amount / (raw_vol * m)`` lies in
       ``[low*0.995, high*1.005]`` (fallback band ``[0.8*close, 1.2*close]`` without high/low).
    3. If none/both fit: amount missing -> STAR=shares, others=lots (legacy default); amount present ->
       ``ValueError`` (reject the row).
    """
    try:
        rv = float(raw_vol)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid raw volume {raw_vol!r}") from exc
    if not (math.isfinite(rv) and rv > 0):
        raise ValueError(f"non-positive raw volume {raw_vol!r}")

    s = normalize_code(code)
    if is_index(s):
        return rv * index_multiplier, float(index_multiplier)

    amt = _num(amount_yuan)
    if amt is None or amt <= 0:
        m = 1.0 if is_star(s) else 100.0
        return rv * m, m

    lo, hi = _num(low), _num(high)
    cl = _num(close)
    if lo is not None and hi is not None and lo > 0 and hi > 0:
        band = (lo * 0.995, hi * 1.005)
    elif cl is not None and cl > 0:
        band = (cl * 0.8, cl * 1.2)
    else:
        raise ValueError(f"{s}: cannot validate volume unit without price band")

    fits = [m for m in (1.0, 100.0) if band[0] <= amt / (rv * m) <= band[1]]
    if len(fits) == 1:
        return rv * fits[0], fits[0]
    raise ValueError(
        f"{s}: ambiguous volume unit (raw_vol={rv:g}, amount={amt:g}, band=({band[0]:.4g},{band[1]:.4g}), fits={fits})"
    )


def _num(x: float | None) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None
