"""Universe helpers: ST detection, STAR discovery, CSI300 constituents, IPO candidates."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

from .codes import board as board_of
from .schema import Constituents, InstrumentInfo

if TYPE_CHECKING:  # pragma: no cover
    from .chain import ProviderChain


def is_st_name(name: str | None) -> bool:
    """``ST`` (case-insensitive, covers ``*ST``) or ``退`` anywhere in the name."""
    if not name:
        return False
    s = str(name).strip()
    return ("ST" in s.upper()) or ("退" in s)


def star_scan_codes() -> list[str]:
    """Qlib codes of the STAR range scan: ``SH688001..SH688999`` + ``SH689001..SH689999``."""
    return [f"SH{prefix}{i:03d}" for prefix in (688, 689) for i in range(1, 1000)]


def discover_star_universe(chain: "ProviderChain") -> dict[str, InstrumentInfo]:
    """``{code: InstrumentInfo}`` for the STAR board; ``is_st`` is recomputed from the name."""
    out: dict[str, InstrumentInfo] = {}
    for code, info in chain.star_universe().items():
        c = code.strip().upper()
        out[c] = InstrumentInfo(
            code=c,
            name=info.name,
            list_date=info.list_date,
            is_st=is_st_name(info.name),
            board=board_of(c),
        )
    return out


def fetch_csi300_constituents(chain: "ProviderChain", local_fallback: Sequence[str] = ()) -> Constituents:
    """CSI300 constituents via the chain (csindex -> ... -> local fallback with ``stale=True``)."""
    return chain.csi300_constituents(local_fallback)


def new_ipo_candidates(
    universe: Mapping[str, InstrumentInfo],
    known_codes: Iterable[str],
) -> list[InstrumentInfo]:
    """Instruments in ``universe`` not in ``known_codes``, ordered by ``list_date`` then code."""
    known = {str(c).strip().upper() for c in known_codes}
    fresh = [info for code, info in universe.items() if code.strip().upper() not in known]
    return sorted(fresh, key=lambda i: (i.list_date or "9999-99-99", i.code))


def merge_names(existing: Mapping[str, str], universe: Mapping[str, InstrumentInfo]) -> dict[str, str]:
    """Merge latest universe names into a ``{code: name}`` map (new names win, unknown codes kept)."""
    out = dict(existing)
    for code, info in universe.items():
        if info.name:
            out[code] = info.name
    return out
