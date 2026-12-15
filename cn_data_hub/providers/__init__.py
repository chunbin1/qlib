"""Provider registry. ``build_default_providers`` honours ``CN_DATA_HUB_PROVIDERS=hithink,tencent[,tushare]``."""

from __future__ import annotations

import os
from typing import Callable, Mapping

from .base import (
    BaseProvider,
    Capability,
    NotSupported,
    Provider,
    ProviderAuthError,
    ProviderError,
    ProviderNotReady,
)

DEFAULT_ORDER = ("hithink", "tencent")
ENV_VAR = "CN_DATA_HUB_PROVIDERS"


def _factories() -> dict[str, Callable[[Mapping[str, str]], Provider]]:
    from .csindex import CsindexConstituentsProvider
    from .hithink import HithinkProvider
    from .tencent import TencentProvider
    from .tushare import TushareProvider

    return {
        "hithink": lambda env: HithinkProvider(env=env),
        "tencent": lambda env: TencentProvider(),
        "tushare": lambda env: TushareProvider(env=env),
        "csindex": lambda env: CsindexConstituentsProvider(),
    }


def build_default_providers(env: Mapping[str, str] | None = None) -> list[Provider]:
    """Ordered providers: env-selected bars providers (default ``hithink,tencent``), then ``csindex``.

    Providers that are not ``available()`` (e.g. Hithink without key) are kept in the list; the chain skips them.
    ``csindex`` (constituents / universe fallback) is always appended.
    """
    env = os.environ if env is None else env
    raw = str(env.get(ENV_VAR, "") or "").strip()
    names = [n.strip().lower() for n in raw.split(",") if n.strip()] if raw else list(DEFAULT_ORDER)
    factories = _factories()
    unknown = [n for n in names if n not in factories or n == "csindex"]
    if unknown:
        raise ValueError(f"{ENV_VAR}: unknown provider(s) {unknown}; valid: hithink, tencent, tushare")
    names = list(dict.fromkeys(names))
    providers = [factories[n](env) for n in names]
    providers.append(factories["csindex"](env))
    return providers


__all__ = [
    "BaseProvider",
    "Capability",
    "NotSupported",
    "Provider",
    "ProviderAuthError",
    "ProviderError",
    "ProviderNotReady",
    "build_default_providers",
]
