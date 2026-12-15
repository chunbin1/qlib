"""CSIndex official constituents via AkShare (lazy import). Also a last-resort STAR universe via AkShare."""

from __future__ import annotations

from typing import Any, Callable

import pandas as pd

from ..codes import board as board_of
from ..codes import from_csindex, is_star, normalize_code
from ..schema import Constituents, InstrumentInfo
from ..universe import is_st_name
from .base import BaseProvider, Capability, NotSupported, ProviderError

# index key -> (csindex symbol, nominal size)
INDEXES: dict[str, tuple[str, int]] = {
    "csi300": ("000300", 300),
    "csi500": ("000905", 500),
    "csi1000": ("000852", 1000),
}
MIN_SIZE_RATIO = 0.9


def _akshare() -> Any:
    import akshare as ak  # lazy: heavy import, optional dependency

    return ak


class CsindexConstituentsProvider(BaseProvider):
    name = "csindex"
    capabilities = frozenset({Capability.CONSTITUENTS, Capability.UNIVERSE})

    def __init__(
        self,
        *,
        cons_fetcher: Callable[[str], pd.DataFrame] | None = None,
        names_fetcher: Callable[[], pd.DataFrame] | None = None,
    ):
        self._cons_fetcher = cons_fetcher
        self._names_fetcher = names_fetcher

    def available(self) -> bool:
        if self._cons_fetcher is not None:
            return True
        try:
            import importlib.util

            return importlib.util.find_spec("akshare") is not None
        except (ImportError, ValueError):
            return False

    def fetch_constituents(self, index: str = "csi300") -> Constituents:
        if index not in INDEXES:
            raise NotSupported(f"csindex: unknown index {index!r}")
        symbol, nominal = INDEXES[index]
        try:
            fetch = self._cons_fetcher or (lambda s: _akshare().index_stock_cons_csindex(symbol=s))
            df = fetch(symbol)
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"csindex fetch failed: {type(exc).__name__}: {str(exc)[:120]}") from None
        need = {"成分券代码", "成分券名称", "交易所"}
        if df is None or df.empty or not need.issubset(df.columns):
            raise ProviderError("csindex: empty or unexpected constituents frame")
        codes: list[str] = []
        names: dict[str, str] = {}
        for d in df.to_dict("records"):
            try:
                code = from_csindex(d.get("成分券代码"), d.get("交易所"))
            except ValueError:
                continue
            if code not in names:
                codes.append(code)
            names[code] = str(d.get("成分券名称") or "").strip()
        if len(codes) < nominal * MIN_SIZE_RATIO:
            raise ProviderError(f"csindex: suspicious constituent count {len(codes)} (nominal {nominal})")
        asof = None
        if "日期" in df.columns:
            raw = str(df["日期"].astype(str).max()).strip().replace("/", "-")
            if len(raw) == 8 and raw.isdigit():
                raw = f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"
            asof = raw[:10] or None
        return Constituents(codes=tuple(sorted(codes)), names=names, asof=asof, source="csindex", stale=False)

    def fetch_universe(self, board: str = "star") -> dict[str, InstrumentInfo]:
        """Last-resort STAR universe from ``stock_info_a_code_name`` (no list dates)."""
        if board != "star":
            raise NotSupported("csindex universe supports only board='star'")
        try:
            fetch = self._names_fetcher or (lambda: _akshare().stock_info_a_code_name())
            df = fetch()
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"akshare names fetch failed: {type(exc).__name__}: {str(exc)[:120]}") from None
        if df is None or df.empty or not {"code", "name"}.issubset(df.columns):
            raise ProviderError("akshare: unexpected stock name frame")
        out: dict[str, InstrumentInfo] = {}
        for code_raw, name in zip(df["code"], df["name"]):
            c = str(code_raw).strip().zfill(6)
            qc = f"SH{c}"
            if not is_star(qc):
                continue
            n = str(name).strip()
            out[normalize_code(qc)] = InstrumentInfo(
                code=qc, name=n, list_date=None, is_st=is_st_name(n), board=board_of(qc)
            )
        return dict(sorted(out.items()))
