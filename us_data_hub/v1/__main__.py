"""Entry point for ``python -m us_data_hub.v1 <subcommand>``."""

from __future__ import annotations

from us_data_hub.v1.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
