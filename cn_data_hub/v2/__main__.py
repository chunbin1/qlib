"""Entry point for ``python -m cn_data_hub.v2 <subcommand>``."""

from __future__ import annotations

from cn_data_hub.v2.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
