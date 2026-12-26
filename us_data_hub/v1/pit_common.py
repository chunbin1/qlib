"""Shared PIT symbol alias canonicalization and cross-sectional ranking helpers for US pipelines."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

# Explicit verified raw->canonical symbol whitelist (ZERO blind Q/B or -YYYYMM guessing!).
# Every entry is verified against us_apex_panel prices & SEC CIK identity.
VERIFIED_SYMBOL_ALIASES: dict[str, str] = {
    "BF-B": "BF.B",
    "BRK-B": "BRK.B",
    "QVCAQ": "QVCA",
    "SIVBQ": "SIVB",
}

# Verified delisted CIK-only aliases (canonical ticker absent from ciks/us; entity verified).
VERIFIED_CIK_ONLY_ALIASES: dict[str, str] = {
    "ANSS-202507": "ANSS",
    "CA-201811": "CA",
}


def build_symbol_alias_map(
    core_symbols: Sequence[str],
    *,
    include_cik_only: bool = False,
) -> dict[str, str]:
    """Build strict raw-ticker -> canonical mapping using ONLY exact match + verified whitelist.

    Never auto-generates ``s+"Q"``, ``s+"B"``, or ``-YYYYMM`` suffixes (which collide real stocks
    with unrelated ETFs/companies such as V<-VB, MU<-MUB, HD<-HDB, F<-FB, BLK<-BLKB).
    """
    core_set = set(core_symbols)
    alias: dict[str, str] = {s: s for s in core_symbols}
    for raw, canon in VERIFIED_SYMBOL_ALIASES.items():
        if canon in core_set and raw not in core_set:
            alias[raw] = canon
    if include_cik_only:
        for raw, canon in VERIFIED_CIK_ONLY_ALIASES.items():
            if canon in core_set and raw not in core_set:
                alias[raw] = canon
    return alias


def canonicalize_symbol_series(
    ser: pd.Series,
    alias_map: dict[str, str],
    core_set: set[str] | None = None,
) -> pd.Series:
    """Strictly map raw AlphaPilot symbols via exact dictionary lookup (no blind suffix regex)."""
    mapped = ser.map(alias_map)
    if core_set is not None:
        mapped = mapped.where(mapped.isin(core_set))
    return mapped


def pit_cs_rank_pct(ser: pd.Series, active_mask: pd.Series | None = None) -> pd.Series:
    """Cross-sectional percentile rank strictly within ``active_mask`` (zero zombie contamination)."""
    s = pd.to_numeric(ser, errors="coerce")
    if active_mask is not None:
        s = s.where(active_mask.astype(bool))
    return s.rank(pct=True)


def pit_cs_rank_centered(ser: pd.Series) -> pd.Series:
    """Symmetric cross-sectional rank mapped into ``[-1.0, +1.0]`` with neutral ``0.0`` on single-event days.

    Prevents ``rank(pct=True) * 2 - 1`` from collapsing to ``+1.0`` when only 1 non-null event exists.
    """
    s = pd.to_numeric(ser, errors="coerce")
    valid = s.notna()
    n_valid = int(valid.sum())
    out = pd.Series(0.0, index=ser.index, dtype=np.float32)
    if n_valid <= 1:
        return out
    rk = s.loc[valid].rank(method="average")
    scaled = ((rk - 1.0) / float(n_valid - 1)) * 2.0 - 1.0
    out.loc[valid] = scaled.astype(np.float32)
    return out


__all__ = [
    "VERIFIED_CIK_ONLY_ALIASES",
    "VERIFIED_SYMBOL_ALIASES",
    "build_symbol_alias_map",
    "canonicalize_symbol_series",
    "pit_cs_rank_centered",
    "pit_cs_rank_pct",
]
