"""Code conversions, board classification and the unit-agnostic volume guard.

Canonical code = upper-case Qlib style ``SH688617`` / ``SZ000001`` / ``BJ430047``.
"""

from __future__ import annotations

import math

_EXCHANGES = ("SH", "SZ", "BJ")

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
    if s.startswith(("SZ300", "SZ301")):
        return "chinext"
    if s.startswith("BJ"):
        return "bj"
    if s.startswith("SH"):
        return "main_sh"
    return "main_sz"


def limit_pct(code: str, is_st: bool = False) -> float:
    """Daily price-limit in percent (STAR/ChiNext 20, main 10, main-ST 5, BJ 30, index 0 = n/a)."""
    b = board(code)
    if b in ("star", "chinext"):
        return 20.0
    if b == "bj":
        return 30.0
    if b == "index":
        return 0.0
    return 5.0 if is_st else 10.0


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
