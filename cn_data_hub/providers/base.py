"""Provider protocol, capability enum and error hierarchy."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Protocol, Sequence, runtime_checkable

from ..schema import BarsResult, Constituents, InstrumentInfo, Snapshot


class Capability(str, Enum):
    BARS = "bars"
    SNAPSHOT = "snapshot"
    CALENDAR = "calendar"
    UNIVERSE = "universe"
    CONSTITUENTS = "constituents"


class ProviderError(RuntimeError):
    """Generic provider failure. Messages MUST be secret-free (no API keys / presigned URLs)."""


class ProviderAuthError(ProviderError):
    """Authentication / permission failure -> provider is unhealthy for this run."""


class ProviderNotReady(ProviderError):
    """Vendor data not yet published (e.g. Hithink code 3002/4040): not an error, just not final yet."""


class NotSupported(ProviderError):
    """Provider does not implement the requested capability."""


@runtime_checkable
class Provider(Protocol):
    name: str
    capabilities: frozenset[Capability]

    def available(self) -> bool: ...  # no network

    def fetch_bars(
        self, codes: Sequence[str], start: str, end: str, *, now: datetime | None = None
    ) -> BarsResult: ...

    def fetch_snapshots(self, codes: Sequence[str]) -> dict[str, Snapshot]: ...

    def fetch_trading_days(self, start: str, end: str) -> list[str]: ...

    def fetch_universe(self, board: str = "star") -> dict[str, InstrumentInfo]: ...

    def fetch_constituents(self, index: str = "csi300") -> Constituents: ...


class BaseProvider:
    """Convenience base: every unsupported capability raises :class:`NotSupported`."""

    name: str = "base"
    capabilities: frozenset[Capability] = frozenset()

    def available(self) -> bool:
        return True

    def fetch_bars(
        self, codes: Sequence[str], start: str, end: str, *, now: datetime | None = None
    ) -> BarsResult:
        raise NotSupported(f"{self.name}: bars not supported")

    def fetch_snapshots(self, codes: Sequence[str]) -> dict[str, Snapshot]:
        raise NotSupported(f"{self.name}: snapshots not supported")

    def fetch_trading_days(self, start: str, end: str) -> list[str]:
        raise NotSupported(f"{self.name}: trading days not supported")

    def fetch_universe(self, board: str = "star") -> dict[str, InstrumentInfo]:
        raise NotSupported(f"{self.name}: universe not supported")

    def fetch_constituents(self, index: str = "csi300") -> Constituents:
        raise NotSupported(f"{self.name}: constituents not supported")

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"
