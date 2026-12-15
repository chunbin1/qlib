"""cn_data_hub — unified A-share data layer (see ``docs/cn_data_hub_design.md``)."""

__version__ = "1.0.0"

from .chain import ProviderChain  # noqa: E402
from .schema import RAW_BAR_COLUMNS  # noqa: E402

__all__ = ["ProviderChain", "RAW_BAR_COLUMNS", "__version__"]
