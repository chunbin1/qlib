"""Incremental daily STAR Market (`SH688*` / `SH689*`) updater for Qlib `cn_data_full`.

Thin backward-compatible entry point delegating to `cn_data_hub.pipelines.star_full`.
Preserves all legacy CLI flags, return keys, and helper re-exports while eliminating
all BaoStock dependencies.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from cn_data_hub import adjust, codes, io as hub_io  # noqa: E402
from cn_data_hub.chain import ProviderChain  # noqa: E402
from cn_data_hub.pipelines.star_full import (  # noqa: E402
    ALL_INSTRUMENTS_REL,
    BIN_FIELDS,
    CALENDAR_REL,
    DISCOVERY_INTERVAL_DAYS,
    IPO_SKIP_DAYS,
    META_FILENAME,
    NAMES_FILENAME,
    QLIB_DATA_DIR,
    STAR_INSTRUMENTS_REL,
    CalendarGapError,
    merge_stock_bins,
    read_stock_anchor,
    update_instruments,
    update_star_market,
)

# Backward-compatible re-exports (§5.2)
compute_normalized_bars = adjust.compute_full_normalized_bars
is_star_qlib_code = codes.is_star
_read_stock_anchor = read_stock_anchor
_update_instruments_files = update_instruments
_read_bin = hub_io.read_bin
_write_bin_atomic = hub_io.write_bin_atomic
_write_text_atomic = hub_io.write_text_atomic
_read_instruments_file = hub_io.read_instruments
_write_instruments_file = hub_io.write_instruments


def qlib_to_tx_code(qcode: str) -> str:
    return codes.to_tencent(qcode)


def _read_calendar(qlib_dir: Path) -> list[str]:
    return hub_io.read_calendar(qlib_dir)


def _write_calendar(qlib_dir: Path, cal: list[str]) -> None:
    hub_io.write_calendar(qlib_dir, cal)


def _load_updater_meta(qlib_dir: Path) -> dict[str, Any]:
    data = hub_io.load_json(Path(qlib_dir) / META_FILENAME, default={})
    return data if isinstance(data, dict) else {}


def _save_updater_meta(qlib_dir: Path, meta: dict[str, Any]) -> None:
    hub_io.save_json_atomic(Path(qlib_dir) / META_FILENAME, meta)


def _is_post_close_timestamp(ts: str) -> bool:
    """Return True iff snapshot timestamp `YYYYMMDDHHMMSS` is at or after 15:00."""
    s = (ts or "").strip()
    if not s or not s.isdigit() or len(s) < 12:
        return False
    hhmm = int(s[8:12])
    return hhmm >= 1500


def fetch_tencent_quotes(
    qcodes: list[str],
    batch_size: int = 60,
    timeout: float = 15.0,
    *,
    chain: ProviderChain | None = None,
) -> dict[str, dict[str, Any]]:
    """Fetch latest daily snapshots via `cn_data_hub` and convert to legacy quote dicts."""
    hub_chain = chain if chain is not None else ProviderChain.default()
    snaps = hub_chain.snapshots(qcodes)
    return {code: snap.to_legacy_quote() for code, snap in snaps.items()}


def update_star_data(
    target_date: str | None = None,
    qlib_dir: Path | str = QLIB_DATA_DIR,
    *,
    allow_tencent_patch: bool = True,
    discover_new: bool = False,
    max_stocks: int | None = None,
    chain: ProviderChain | None = None,
) -> dict[str, Any]:
    """Incrementally update STAR Market (`SH688*`/`SH689*`) bins, calendar & instruments."""
    return update_star_market(
        target_date=target_date,
        qlib_dir=qlib_dir,
        chain=chain,
        allow_snapshot_patch=allow_tencent_patch,
        discover_new=discover_new,
        max_stocks=max_stocks,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Incrementally update STAR Market Qlib data via cn_data_hub")
    parser.add_argument("--date", default=None, help="Target date YYYY-MM-DD (default: today)")
    parser.add_argument("--qlib-dir", type=Path, default=QLIB_DATA_DIR, help="Qlib cn_data_full directory")
    parser.add_argument("--no-tencent-patch", action="store_true", help="Disable post-close snapshot patch")
    parser.add_argument(
        "--discover-new",
        action="store_true",
        help="Force universe discovery via cn_data_hub to onboard new STAR IPOs",
    )
    parser.add_argument("--max-stocks", type=int, default=None, help="Optional limit for testing")
    args = parser.parse_args()

    info = update_star_data(
        target_date=args.date,
        qlib_dir=args.qlib_dir,
        allow_tencent_patch=not args.no_tencent_patch,
        discover_new=args.discover_new,
        max_stocks=args.max_stocks,
    )
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)


__all__ = [
    "ALL_INSTRUMENTS_REL",
    "BIN_FIELDS",
    "CALENDAR_REL",
    "CalendarGapError",
    "DISCOVERY_INTERVAL_DAYS",
    "IPO_SKIP_DAYS",
    "META_FILENAME",
    "NAMES_FILENAME",
    "QLIB_DATA_DIR",
    "STAR_INSTRUMENTS_REL",
    "_is_post_close_timestamp",
    "_load_updater_meta",
    "_read_bin",
    "_read_calendar",
    "_read_instruments_file",
    "_read_stock_anchor",
    "_save_updater_meta",
    "_update_instruments_files",
    "_write_bin_atomic",
    "_write_calendar",
    "_write_instruments_file",
    "_write_text_atomic",
    "compute_normalized_bars",
    "fetch_tencent_quotes",
    "is_star_qlib_code",
    "main",
    "merge_stock_bins",
    "qlib_to_tx_code",
    "read_stock_anchor",
    "update_instruments",
    "update_star_data",
    "update_star_market",
]


if __name__ == "__main__":
    main()
