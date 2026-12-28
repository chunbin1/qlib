"""Canonical schemas, paths, shard conventions, and SHA256 manifest contracts for ``cn_data_hub`` v2.

Designed for zero-daemon columnar Parquet storage (``float32`` numerics + ``zstd`` level 6)
compatible with ``pyarrow.dataset``, ``pandas``, ``Polars``, and ``DuckDB``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from cn_data_hub import io as hub_io

HUB_V2_VERSION = "2.0.0"

# ---------------------------------------------------------------------------
# Physical Directory Layout & Storage Defaults
# ---------------------------------------------------------------------------
DEFAULT_HUB_ROOT = Path("~/.qlib/hub_v2").expanduser()
DEFAULT_BRONZE_5M_DIR = Path("~/.qlib/bronze/bars_5m").expanduser()
DEFAULT_BRONZE_ETF_5M_DIR = Path("~/.qlib/bronze/etf_5m").expanduser()
DEFAULT_SILVER_DIR = DEFAULT_HUB_ROOT / "silver"
DEFAULT_FEATURES_DIR = DEFAULT_HUB_ROOT / "features"
DEFAULT_MANIFESTS_DIR = DEFAULT_HUB_ROOT / "manifests"
DEFAULT_MANIFEST_PATH = DEFAULT_MANIFESTS_DIR / "manifest.json"

CN_TZ = ZoneInfo("Asia/Shanghai")
DEFAULT_GDRIVE_FOLDER_NAME = "qlib_hub_v2"
DEFAULT_HOT_YEAR = datetime.now(CN_TZ).year


def default_hot_year(
    hub_root: Path | str | None = None,
    *,
    fallback_year: int | None = None,
) -> int:
    """Dynamically resolve the active hot (mutable YTD) year for a Hub-v2 store.

    - Inspects sealed cold ``year=YYYY.parquet`` shards under ``silver/bars_1d/equities``
      (or ``manifests/manifest.json``): the active hot year is ``max_sealed_cold_year + 1``
      so an unsealed prior year remains appendable until ``seal-year`` freezes it, while
      a newly entered calendar year automatically becomes hot as well (``yr >= hot_year``).
    - Falls back to ``manifest.json["hot_year"]`` or current calendar year when no cold
      shards exist yet.
    """
    now_yr = int(fallback_year) if fallback_year is not None else datetime.now(CN_TZ).year
    if hub_root is None:
        return now_yr
    root = Path(hub_root).expanduser()
    max_cold_yr: int | None = None
    for cand_dir in (
        root / "silver" / SILVER_DOMAIN_RELPATHS["equities"],
        root / "silver" / SILVER_MICRO_5M_DAILY_RELPATH,
        root / "features" / "fg_price_vol",
    ):
        if not cand_dir.is_dir():
            continue
        for p in cand_dir.glob("year=*.parquet"):
            parsed = parse_shard_year(p)
            if parsed is not None and not parsed[1]:
                yr = parsed[0]
                if max_cold_yr is None or yr > max_cold_yr:
                    max_cold_yr = yr
        if max_cold_yr is not None:
            break
    manifest_hot_yr: int | None = None
    mpath = root / "manifests" / "manifest.json"
    if mpath.is_file():
        raw = hub_io.load_json(mpath, default=None)
        if isinstance(raw, dict):
            if raw.get("hot_year") is not None:
                try:
                    manifest_hot_yr = int(raw["hot_year"])
                except (TypeError, ValueError):
                    manifest_hot_yr = None
            if max_cold_yr is None:
                for item in raw.get("shards", []):
                    if not isinstance(item, dict):
                        continue
                    parsed = parse_shard_year(str(item.get("rel_path", "")))
                    if parsed is not None and not parsed[1]:
                        yr = parsed[0]
                        if max_cold_yr is None or yr > max_cold_yr:
                            max_cold_yr = yr
    if max_cold_yr is not None:
        return max_cold_yr + 1
    if manifest_hot_yr is not None:
        return max(manifest_hot_yr, now_yr)
    return now_yr

PARQUET_COMPRESSION = "zstd"
PARQUET_COMPRESSION_LEVEL = 6

DATE_ARROW_TYPE = pa.timestamp("ns")

# ---------------------------------------------------------------------------
# Asset Domains & Feature Groups
# ---------------------------------------------------------------------------
ASSET_DOMAINS: tuple[str, ...] = ("equities", "etfs", "cbonds", "benchmarks")

SILVER_DOMAIN_RELPATHS: dict[str, str] = {
    "equities": "bars_1d/equities",
    "etfs": "bars_1d/etfs",
    "cbonds": "bars_1d/cbonds",
    "benchmarks": "bars_1d/benchmarks.parquet",
}

SILVER_CBONDS_META_RELPATH = "bars_1d/cbonds_meta.parquet"
SILVER_PIT_YJBB_RELPATH = "pit_ledger/fundamentals_yjbb.parquet"
SILVER_FIRST_NOTICE_RELPATH = "pit_ledger/first_notice_dates.parquet"
SILVER_CSI300_INTERVALS_RELPATH = "pit_intervals/csi300_intervals.parquet"
SILVER_ASHARE_INTERVALS_RELPATH = "pit_intervals/ashare_universe_intervals.parquet"
SILVER_INDUSTRY_DICT_RELPATH = "pit_intervals/industry_dict.json"
SILVER_STATIC_SNAPSHOTS_RELPATH = "pit_intervals/static_snapshots_meta.json"
SILVER_MICRO_5M_DAILY_RELPATH = "micro_5m_daily"
SILVER_ETF_5M_DAILY_RELPATH = "etf_5m_daily"

FEATURE_GROUP_DIRS: tuple[str, ...] = (
    "fg_price_vol",
    "fg_micro_daily",
    "fg_liquidity_size",
    "fg_pit_fundamental",
    "fg_sector_regime",
)

INTRADAY_FEATURE_GROUP_DIRS: tuple[str, ...] = ("fg_micro_5m",)

ALL_FEATURE_GROUP_DIRS: tuple[str, ...] = FEATURE_GROUP_DIRS + INTRADAY_FEATURE_GROUP_DIRS

FEATURE_GROUP_ALIASES: dict[str, str] = {
    "price_vol": "fg_price_vol",
    "fg_price_vol": "fg_price_vol",
    "micro_daily": "fg_micro_daily",
    "microstructure": "fg_micro_daily",
    "fg_micro_daily": "fg_micro_daily",
    "liquidity_size": "fg_liquidity_size",
    "fg_liquidity_size": "fg_liquidity_size",
    "pit_fundamental": "fg_pit_fundamental",
    "fg_pit_fundamental": "fg_pit_fundamental",
    "sector_regime": "fg_sector_regime",
    "industry_rel": "fg_sector_regime",
    "fg_sector_regime": "fg_sector_regime",
    "micro_5m": "fg_micro_5m",
    "fg_micro_5m": "fg_micro_5m",
}

MARKET_REGIME_RELPATH = "fg_sector_regime/market_regime.parquet"

BOARD_TO_LEGACY_INT8: dict[str, int] = {
    "main_sh": 0,
    "main_sz": 0,
    "chinext": 1,
    "star": 2,
    "bj": 3,
    "index": -1,
}


def resolve_feature_group(name: str) -> str:
    """Resolve short or canonical feature group name (e.g. ``'price_vol'`` -> ``'fg_price_vol'``)."""
    key = str(name).strip().lower()
    if key not in FEATURE_GROUP_ALIASES:
        raise KeyError(
            f"Unknown feature group {name!r}; expected one of {sorted(FEATURE_GROUP_ALIASES)}"
        )
    return FEATURE_GROUP_ALIASES[key]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class LookAheadLeakError(RuntimeError):
    """Raised whenever a query violates bitemporal PIT causality or static-snapshot valid_from bounds."""

    def __init__(
        self,
        message: str,
        *,
        dataset: str | None = None,
        as_of: str | None = None,
        valid_from: str | None = None,
    ):
        super().__init__(message)
        self.dataset = dataset
        self.as_of = as_of
        self.valid_from = valid_from


# ---------------------------------------------------------------------------
# Canonical Silver Schemas (PyArrow)
# ---------------------------------------------------------------------------
EQUITY_BAR_CORE_COLUMNS: tuple[str, ...] = (
    "date",
    "code",
    "board",
    "raw_open",
    "raw_high",
    "raw_low",
    "raw_close",
    "adj_open",
    "adj_close",
    "adj_factor",
    "vol_shares",
    "amount_yuan",
    "turn_pct",
    "float_shares",
    "circ_mv",
    "listed_days",
    "is_st",
    "limit_up_open",
    "limit_down_open",
    "limit_up_close",
    "limit_down_close",
)

EQUITY_BAR_COLUMNS: tuple[str, ...] = EQUITY_BAR_CORE_COLUMNS + (
    "industry_id",
    "exact_pit_fin_risk",
)

EQUITY_BAR_SCHEMA = pa.schema(
    [
        pa.field("date", DATE_ARROW_TYPE),
        pa.field("code", pa.string()),
        pa.field("board", pa.string()),
        pa.field("raw_open", pa.float32()),
        pa.field("raw_high", pa.float32()),
        pa.field("raw_low", pa.float32()),
        pa.field("raw_close", pa.float32()),
        pa.field("adj_open", pa.float32()),
        pa.field("adj_close", pa.float32()),
        pa.field("adj_factor", pa.float32()),
        pa.field("vol_shares", pa.float32()),
        pa.field("amount_yuan", pa.float32()),
        pa.field("turn_pct", pa.float32()),
        pa.field("float_shares", pa.float32()),
        pa.field("circ_mv", pa.float32()),
        pa.field("listed_days", pa.int32()),
        pa.field("is_st", pa.bool_()),
        pa.field("limit_up_open", pa.bool_()),
        pa.field("limit_down_open", pa.bool_()),
        pa.field("limit_up_close", pa.bool_()),
        pa.field("limit_down_close", pa.bool_()),
        pa.field("industry_id", pa.int16()),
        pa.field("exact_pit_fin_risk", pa.bool_()),
    ]
)

ETF_BAR_COLUMNS: tuple[str, ...] = (
    "date",
    "code",
    "name",
    "category",
    "is_t0",
    "true_list_date",
    "listed_days",
    "raw_open",
    "raw_high",
    "raw_low",
    "raw_close",
    "raw_preclose",
    "adj_open",
    "adj_high",
    "adj_low",
    "adj_close",
    "adj_factor",
    "vol_shares",
    "amount_yuan",
    "limit_up_open",
    "limit_down_open",
)

ETF_BAR_SCHEMA = pa.schema(
    [
        pa.field("date", DATE_ARROW_TYPE),
        pa.field("code", pa.string()),
        pa.field("name", pa.string()),
        pa.field("category", pa.string()),
        pa.field("is_t0", pa.bool_()),
        pa.field("true_list_date", pa.string()),
        pa.field("listed_days", pa.int32()),
        pa.field("raw_open", pa.float32()),
        pa.field("raw_high", pa.float32()),
        pa.field("raw_low", pa.float32()),
        pa.field("raw_close", pa.float32()),
        pa.field("raw_preclose", pa.float32()),
        pa.field("adj_open", pa.float32()),
        pa.field("adj_high", pa.float32()),
        pa.field("adj_low", pa.float32()),
        pa.field("adj_close", pa.float32()),
        pa.field("adj_factor", pa.float32()),
        pa.field("vol_shares", pa.float32()),
        pa.field("amount_yuan", pa.float32()),
        pa.field("limit_up_open", pa.bool_()),
        pa.field("limit_down_open", pa.bool_()),
    ]
)

CBOND_BAR_COLUMNS: tuple[str, ...] = (
    "date",
    "code",
    "name",
    "stock_code",
    "open",
    "high",
    "low",
    "close",
    "volume_bonds",
    "amount_yuan",
    "listed_days_cb",
    "issue_size_yi",
    "conv_active",
    "days_to_maturity",
    "pit_conv_price",
    "conv_value",
    "conv_prem_pct",
    "double_low",
    "pit_redeem_days30",
    "limit_up_open",
    "limit_down_open",
    "stock_raw_open",
    "stock_raw_close",
    "stock_adj_open",
    "stock_adj_close",
    "stock_ret_1d",
    "stock_ret_5d",
    "stock_ret_20d",
    "stock_turn_pct",
    "stock_amount_yuan",
    "stock_circ_mv",
    "stock_is_st",
    "stock_limit_up_close",
    "stock_limit_up_open",
)

CBOND_BAR_SCHEMA = pa.schema(
    [
        pa.field("date", DATE_ARROW_TYPE),
        pa.field("code", pa.string()),
        pa.field("name", pa.string()),
        pa.field("stock_code", pa.string()),
        pa.field("open", pa.float32()),
        pa.field("high", pa.float32()),
        pa.field("low", pa.float32()),
        pa.field("close", pa.float32()),
        pa.field("volume_bonds", pa.float32()),
        pa.field("amount_yuan", pa.float32()),
        pa.field("listed_days_cb", pa.int32()),
        pa.field("issue_size_yi", pa.float32()),
        pa.field("conv_active", pa.bool_()),
        pa.field("days_to_maturity", pa.int32()),
        pa.field("pit_conv_price", pa.float32()),
        pa.field("conv_value", pa.float32()),
        pa.field("conv_prem_pct", pa.float32()),
        pa.field("double_low", pa.float32()),
        pa.field("pit_redeem_days30", pa.int16()),
        pa.field("limit_up_open", pa.bool_()),
        pa.field("limit_down_open", pa.bool_()),
        pa.field("stock_raw_open", pa.float32()),
        pa.field("stock_raw_close", pa.float32()),
        pa.field("stock_adj_open", pa.float32()),
        pa.field("stock_adj_close", pa.float32()),
        pa.field("stock_ret_1d", pa.float32()),
        pa.field("stock_ret_5d", pa.float32()),
        pa.field("stock_ret_20d", pa.float32()),
        pa.field("stock_turn_pct", pa.float32()),
        pa.field("stock_amount_yuan", pa.float32()),
        pa.field("stock_circ_mv", pa.float32()),
        pa.field("stock_is_st", pa.bool_()),
        pa.field("stock_limit_up_close", pa.bool_()),
        pa.field("stock_limit_up_open", pa.bool_()),
    ]
)

BENCHMARK_BAR_COLUMNS: tuple[str, ...] = (
    "date",
    "code",
    "open",
    "high",
    "low",
    "close",
    "vol_shares",
    "amount_yuan",
    "turn_pct",
)

BENCHMARK_BAR_SCHEMA = pa.schema(
    [
        pa.field("date", DATE_ARROW_TYPE),
        pa.field("code", pa.string()),
        pa.field("open", pa.float32()),
        pa.field("high", pa.float32()),
        pa.field("low", pa.float32()),
        pa.field("close", pa.float32()),
        pa.field("vol_shares", pa.float32()),
        pa.field("amount_yuan", pa.float32()),
        pa.field("turn_pct", pa.float32()),
    ]
)

PIT_FUNDAMENTAL_LEDGER_COLUMNS: tuple[str, ...] = (
    "code",
    "report_date",
    "quarter",
    "first_notice_ts",
    "notice_source",
    "revision_seq",
    "is_restatement",
    "eps",
    "rev",
    "rev_yoy",
    "rev_qoq",
    "np",
    "np_yoy",
    "np_qoq",
    "bps",
    "roe",
    "ocf_ps",
    "gross_margin",
    "industry",
    "industry_id",
    "first_notice_ts_safe",
)

PIT_FUNDAMENTAL_LEDGER_SCHEMA = pa.schema(
    [
        pa.field("code", pa.string()),
        pa.field("report_date", DATE_ARROW_TYPE),
        pa.field("quarter", pa.string()),
        pa.field("first_notice_ts", DATE_ARROW_TYPE),
        pa.field("notice_source", pa.string()),
        pa.field("revision_seq", pa.int16()),
        pa.field("is_restatement", pa.bool_()),
        pa.field("eps", pa.float32()),
        pa.field("rev", pa.float32()),
        pa.field("rev_yoy", pa.float32()),
        pa.field("rev_qoq", pa.float32()),
        pa.field("np", pa.float32()),
        pa.field("np_yoy", pa.float32()),
        pa.field("np_qoq", pa.float32()),
        pa.field("bps", pa.float32()),
        pa.field("roe", pa.float32()),
        pa.field("ocf_ps", pa.float32()),
        pa.field("gross_margin", pa.float32()),
        pa.field("industry", pa.string()),
        pa.field("industry_id", pa.int16()),
        pa.field("first_notice_ts_safe", DATE_ARROW_TYPE),
    ]
)

PIT_INTERVAL_COLUMNS: tuple[str, ...] = (
    "code",
    "valid_from",
    "valid_to",
    "known_from",
    "universe",
)

PIT_INTERVAL_SCHEMA = pa.schema(
    [
        pa.field("code", pa.string()),
        pa.field("valid_from", DATE_ARROW_TYPE),
        pa.field("valid_to", DATE_ARROW_TYPE),
        pa.field("known_from", DATE_ARROW_TYPE),
        pa.field("universe", pa.string()),
    ]
)

DOMAIN_SCHEMAS: dict[str, pa.Schema] = {
    "equities": EQUITY_BAR_SCHEMA,
    "etfs": ETF_BAR_SCHEMA,
    "cbonds": CBOND_BAR_SCHEMA,
    "benchmarks": BENCHMARK_BAR_SCHEMA,
}

ETF_M5_CHECKPOINT_COLS_19: tuple[str, ...] = (
    "m5_open",
    "m5_close",
    "m5_vwap",
    "m5_tot_amt",
    "m5_c_0935",
    "m5_c_0945",
    "m5_c_1000",
    "m5_c_1030",
    "m5_c_1130",
    "m5_c_1430",
    "m5_c_1455",
    "m5_vwap_0935_0945",
    "m5_vwap_0935_1000",
    "m5_vwap_1430_1455",
    "m5_amt_0935",
    "m5_amt_0935_0945",
    "m5_amt_0935_1000",
    "m5_amt_1430_1455",
    "m5_amt_up_to_1430",
)

ETF_M5_EXTRA_CHECKPOINT_COLS: tuple[str, ...] = (
    "m5_amt_up_to_1030",
    "m5_c_1035",
    "m5_amt_1035",
)

SILVER_ETF_5M_DAILY_COLS: tuple[str, ...] = (
    "date",
    "code",
    "official_unit_nav",
    "causal_ref_nav_date",
    "causal_unit_nav",
    "iopv_close",
    "causal_nav_prem_pct",
    "morning_halted",
    *ETF_M5_CHECKPOINT_COLS_19,
    *ETF_M5_EXTRA_CHECKPOINT_COLS,
)

SILVER_ETF_5M_DAILY_SCHEMA = pa.schema(
    [
        pa.field("date", DATE_ARROW_TYPE),
        pa.field("code", pa.string()),
        pa.field("official_unit_nav", pa.float32()),
        pa.field("causal_ref_nav_date", DATE_ARROW_TYPE),
        pa.field("causal_unit_nav", pa.float32()),
        pa.field("iopv_close", pa.float32()),
        pa.field("causal_nav_prem_pct", pa.float32()),
        pa.field("morning_halted", pa.bool_()),
        *[
            pa.field(c, pa.float32())
            for c in ETF_M5_CHECKPOINT_COLS_19 + ETF_M5_EXTRA_CHECKPOINT_COLS
        ],
    ]
)

# ---------------------------------------------------------------------------
# Cold/Hot Year Shard Naming & Pruning
# ---------------------------------------------------------------------------
_SHARD_RE = re.compile(r"^year=(\d{4})(_ytd)?\.parquet$")


def shard_filename(year: int, *, hot_year: int = DEFAULT_HOT_YEAR) -> str:
    """Return ``year=YYYY.parquet`` for frozen cold years and ``year=YYYY_ytd.parquet`` for hot years."""
    yr = int(year)
    if yr >= int(hot_year):
        return f"year={yr}_ytd.parquet"
    return f"year={yr}.parquet"


def parse_shard_year(path_or_name: str | Path) -> tuple[int, bool] | None:
    """Parse ``year=2024.parquet`` -> ``(2024, False)`` or ``year=2026_ytd.parquet`` -> ``(2026, True)``."""
    name = Path(path_or_name).name
    m = _SHARD_RE.match(name)
    if not m:
        return None
    return int(m.group(1)), bool(m.group(2))


def classify_shard_tier(path_or_name: str | Path, *, hot_year: int = DEFAULT_HOT_YEAR) -> str:
    """Classify a shard or table file into ``'cold'`` (immutable frozen) or ``'hot'`` (daily mutable)."""
    parsed = parse_shard_year(path_or_name)
    if parsed is None:
        return "hot"
    yr, is_ytd = parsed
    if is_ytd or yr >= int(hot_year):
        return "hot"
    return "cold"


def list_shards_for_range(
    shard_dir: Path | str,
    start: Any = None,
    end: Any = None,
) -> list[Path]:
    """List sorted Parquet year shards in ``shard_dir`` intersecting ``[start_year, end_year]``."""
    d = Path(shard_dir)
    if not d.is_dir():
        return []
    start_yr = pd.Timestamp(start).year if start is not None else None
    end_yr = pd.Timestamp(end).year if end is not None else None
    matched: list[tuple[int, Path]] = []
    for p in d.glob("year=*.parquet"):
        parsed = parse_shard_year(p)
        if parsed is None:
            continue
        yr, _ = parsed
        if start_yr is not None and yr < start_yr:
            continue
        if end_yr is not None and yr > end_yr:
            continue
        matched.append((yr, p))
    matched.sort(key=lambda item: (item[0], item[1].name))
    return [p for _, p in matched]


def _parquet_max_date_value(path: Path, *, col: str = "date") -> Any | None:
    """Return max value of ``col`` in Parquet ``path`` via footer stats (falling back to column read)."""
    pf = pq.ParquetFile(path)
    meta = pf.metadata
    if meta.num_rows == 0:
        return None
    names = [pf.schema_arrow.field(i).name for i in range(len(pf.schema_arrow))]
    if col not in names:
        return None
    col_idx = names.index(col)
    max_vals: list[Any] = []
    for rg_i in range(meta.num_row_groups):
        stats = meta.row_group(rg_i).column(col_idx).statistics
        if stats is not None and stats.has_min_max and stats.max is not None:
            max_vals.append(stats.max)
    if max_vals:
        return max(max_vals)
    tbl = pq.read_table(path, columns=[col])
    if tbl.num_rows == 0:
        return None
    import pyarrow.compute as pc

    return pc.max(tbl.column(col)).as_py()


def group_shards_by_year(
    shard_paths: Sequence[Path],
) -> tuple[list[tuple[int | None, Path | None, Path | None]], bool]:
    """Group shards by year into ``[(year, cold_path, ytd_path), ...]`` and report if any year has both."""
    by_yr: dict[int, list[Path | None]] = {}
    others: list[tuple[int | None, Path | None, Path | None]] = []
    for p in shard_paths:
        parsed = parse_shard_year(p)
        if parsed is None:
            others.append((None, p, None))
            continue
        yr, is_ytd = parsed
        slot = by_yr.setdefault(yr, [None, None])
        slot[1 if is_ytd else 0] = p
    grouped: list[tuple[int | None, Path | None, Path | None]] = list(others)
    has_dual = False
    for yr in sorted(by_yr):
        cold_p, ytd_p = by_yr[yr]
        if cold_p is not None and ytd_p is not None:
            has_dual = True
        grouped.append((yr, cold_p, ytd_p))
    return grouped, has_dual


def _concat_arrow_tables_safe(tables: list[pa.Table]) -> pa.Table:
    if len(tables) == 1:
        return tables[0]
    ref_schema = tables[0].schema
    if all(t.schema == ref_schema for t in tables[1:]):
        return pa.concat_tables(tables)
    if all(t.schema.names == ref_schema.names for t in tables[1:]):
        aligned = [t.cast(ref_schema) if t.schema != ref_schema else t for t in tables]
        return pa.concat_tables(aligned)
    return pa.concat_tables(tables, promote_options="default")


def _read_single_shard_projected(
    shard_path: Path,
    *,
    col_list: list[str] | None,
    flt: ds.Expression | None,
) -> pa.Table:
    dset = ds.dataset([shard_path], format="parquet")
    if col_list is None:
        return dset.to_table(filter=flt)
    avail = set(dset.schema.names)
    present_cols = [c for c in col_list if c in avail]
    tbl = dset.to_table(columns=present_cols, filter=flt)
    if len(present_cols) != len(col_list):
        for c in col_list:
            if c not in avail:
                tbl = tbl.append_column(c, pa.nulls(tbl.num_rows, type=pa.float32()))
        tbl = tbl.select(col_list)
    return tbl


def read_year_shards_dedup_arrow(
    shard_paths: Sequence[Path],
    *,
    columns: Sequence[str] | None = None,
    flt: ds.Expression | None = None,
    date_col: str = "date",
) -> pa.Table:
    """Read Parquet year shards into an Arrow Table with cold-precedence dual-shard deduplication.

    Fast path: when no year has both ``year=YYYY.parquet`` and ``year=YYYY_ytd.parquet`` and all
    shards share identical schema columns, delegates directly to a single
    ``pyarrow.dataset.dataset(shard_paths).to_table(...)`` scan.
    Schema-evolution path: if newer hot shards append nullable columns (such as ``m5_amt_up_to_1030``)
    absent from sealed cold shards, projects per shard and fills nulls seamlessly.
    Dual-shard path: whenever both files exist for the same year, cold ``year=YYYY.parquet`` wins
    on all overlapping dates and ``year=YYYY_ytd.parquet`` only contributes rows with
    ``date > max_cold_date``.
    """
    paths = [Path(p) for p in shard_paths]
    if not paths:
        raise ValueError("shard_paths must be non-empty")
    grouped, has_dual = group_shards_by_year(paths)
    col_list = list(columns) if columns is not None else None
    if not has_dual:
        if len(paths) > 1:
            first_names = pq.read_schema(paths[0]).names
            uniform_schema = all(pq.read_schema(p).names == first_names for p in paths[1:])
        else:
            uniform_schema = True
        if uniform_schema:
            dset = ds.dataset(paths, format="parquet")
            if col_list is None or set(col_list).issubset(set(dset.schema.names)):
                return dset.to_table(columns=col_list, filter=flt)
        parts_uniform = [_read_single_shard_projected(p, col_list=col_list, flt=flt) for p in paths]
        return _concat_arrow_tables_safe(parts_uniform)

    parts: list[pa.Table] = []
    for _yr, cold_p, ytd_p in grouped:
        if cold_p is not None and ytd_p is None:
            parts.append(_read_single_shard_projected(cold_p, col_list=col_list, flt=flt))
        elif ytd_p is not None and cold_p is None:
            parts.append(_read_single_shard_projected(ytd_p, col_list=col_list, flt=flt))
        elif cold_p is not None and ytd_p is not None:
            cold_tbl = _read_single_shard_projected(cold_p, col_list=col_list, flt=flt)
            parts.append(cold_tbl)

            max_cold = _parquet_max_date_value(cold_p, col=date_col)
            ytd_schema = pq.read_schema(ytd_p)
            if max_cold is not None and date_col in ytd_schema.names:
                dt_type = ytd_schema.field(date_col).type
                is_str = pa.types.is_string(dt_type) or pa.types.is_large_string(dt_type)
                cutoff_ts = pd.Timestamp(max_cold).tz_localize(None)
                cutoff_val: Any = (
                    cutoff_ts.strftime("%Y-%m-%d")
                    if is_str
                    else pa.scalar(cutoff_ts, type=dt_type)
                )
                gt_expr = ds.field(date_col) > cutoff_val
                ytd_flt = gt_expr if flt is None else (flt & gt_expr)
            else:
                ytd_flt = flt
            ytd_tbl = _read_single_shard_projected(ytd_p, col_list=col_list, flt=ytd_flt)
            if ytd_tbl.num_rows > 0:
                parts.append(ytd_tbl)

    return _concat_arrow_tables_safe(parts)


def read_year_shards_dedup_pandas(
    shard_dir: Path | str,
    *,
    columns: Sequence[str] | None = None,
    start: Any = None,
    end: Any = None,
    date_col: str = "date",
) -> pd.DataFrame:
    """Read year-sharded Parquet directory into a Pandas DataFrame with cold-precedence dedup."""
    shards = list_shards_for_range(shard_dir, start=start, end=end)
    if not shards:
        return pd.DataFrame(columns=list(columns) if columns is not None else [])
    first_schema = pq.read_schema(shards[0])
    dt_type = first_schema.field(date_col).type if date_col in first_schema.names else DATE_ARROW_TYPE
    flt = build_date_filter(start=start, end=end, col=date_col, field_type=dt_type)
    tbl = read_year_shards_dedup_arrow(shards, columns=columns, flt=flt, date_col=date_col)
    df = tbl.to_pandas()
    if date_col in df.columns and not df.empty:
        df[date_col] = pd.to_datetime(df[date_col]).dt.tz_localize(None)
    return df


def seal_year_shards(
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    year: int = 2026,
    *,
    update_manifest: bool = True,
) -> dict[str, Any]:
    """Atomically seal all ``year={year}_ytd.parquet`` shards into cold ``year={year}.parquet``.

    If both ``year={year}.parquet`` and ``year={year}_ytd.parquet`` exist in a shard directory,
    merges them with cold-precedence deduplication (appending only ``date > max_cold_date`` rows
    from ``_ytd``), writes ``year={year}.parquet`` atomically, and removes ``year={year}_ytd.parquet``.
    Otherwise promotes ``year={year}_ytd.parquet`` -> ``year={year}.parquet`` via atomic ``os.replace``.
    """
    yr = int(year)
    root = Path(hub_root).expanduser().resolve()
    candidate_dirs = [
        root / "silver" / SILVER_DOMAIN_RELPATHS["equities"],
        root / "silver" / SILVER_DOMAIN_RELPATHS["etfs"],
        root / "silver" / SILVER_DOMAIN_RELPATHS["cbonds"],
        root / "silver" / SILVER_MICRO_5M_DAILY_RELPATH,
        root / "silver" / SILVER_ETF_5M_DAILY_RELPATH,
        *[root / "features" / g for g in ALL_FEATURE_GROUP_DIRS],
        root / "features" / "universe_masks",
        *[root / "features_u8" / g for g in FEATURE_GROUP_DIRS],
        root / "features_u8" / "universe_masks",
    ]
    sealed_files: list[str] = []
    merged_files: list[str] = []
    skipped_already_sealed: list[str] = []

    with hub_io.StoreLock(root, name=".hub_v2_seal.lock"):
        for d in candidate_dirs:
            if not d.is_dir():
                continue
            ytd_p = d / f"year={yr}_ytd.parquet"
            cold_p = d / f"year={yr}.parquet"
            if not ytd_p.is_file():
                if cold_p.is_file():
                    skipped_already_sealed.append(cold_p.relative_to(root).as_posix())
                continue
            if cold_p.is_file():
                merged_tbl = read_year_shards_dedup_arrow([cold_p, ytd_p])
                write_parquet_zstd_atomic(merged_tbl, cold_p, schema=merged_tbl.schema)
                ytd_p.unlink()
                hub_io._fsync_dir(d)
                merged_files.append(cold_p.relative_to(root).as_posix())
            else:
                os.replace(ytd_p, cold_p)
                hub_io._fsync_dir(d)
                sealed_files.append(cold_p.relative_to(root).as_posix())

        new_hot_year = max(default_hot_year(root), yr + 1)

        fmeta_path = root / "features" / "features_meta.json"
        if fmeta_path.is_file():
            fmeta = hub_io.load_json(fmeta_path, default={})
            if isinstance(fmeta, dict) and int(fmeta.get("hot_year", 0) or 0) < new_hot_year:
                fmeta["hot_year"] = int(new_hot_year)
                fmeta["sealed_years"] = sorted(set(list(fmeta.get("sealed_years") or []) + [yr]))
                hub_io.save_json_atomic(fmeta_path, fmeta, indent=2)

        manifest_sha256: str | None = None
        if update_manifest and ((root / "manifests").is_dir() or sealed_files or merged_files):
            from cn_data_hub.v2.cloud import build_manifest

            m = build_manifest(root, preserve_existing=True, write=True, hot_year=new_hot_year)
            manifest_sha256 = m.get("manifest_sha256")

    return {
        "ok": True,
        "hub_root": str(root),
        "year": yr,
        "new_hot_year": int(new_hot_year),
        "sealed_count": len(sealed_files),
        "merged_count": len(merged_files),
        "already_sealed_count": len(skipped_already_sealed),
        "sealed_files": sealed_files,
        "merged_files": merged_files,
        "manifest_sha256": manifest_sha256,
    }


def build_date_filter(
    start: Any = None,
    end: Any = None,
    *,
    col: str = "date",
    field_type: pa.DataType | None = None,
) -> ds.Expression | None:
    """Build a schema-safe ``pyarrow.dataset`` filter expression for ``[start, end]``."""
    expr: ds.Expression | None = None
    is_str = field_type is not None and (pa.types.is_string(field_type) or pa.types.is_large_string(field_type))
    if start is not None:
        s_ts = pd.Timestamp(start).tz_localize(None)
        s_val: Any = s_ts.strftime("%Y-%m-%d") if is_str else pa.scalar(s_ts, type=DATE_ARROW_TYPE)
        expr = ds.field(col) >= s_val
    if end is not None:
        e_ts = pd.Timestamp(end).tz_localize(None)
        e_val: Any = e_ts.strftime("%Y-%m-%d") if is_str else pa.scalar(e_ts, type=DATE_ARROW_TYPE)
        e_expr = ds.field(col) <= e_val
        expr = e_expr if expr is None else (expr & e_expr)
    return expr


# ---------------------------------------------------------------------------
# Atomic Zstd Parquet Writer
# ---------------------------------------------------------------------------
def write_parquet_zstd_atomic(
    data: pa.Table | pd.DataFrame,
    path: Path | str,
    *,
    schema: pa.Schema | None = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
) -> Path:
    """Atomically write ``pa.Table`` or ``pd.DataFrame`` as Zstd Parquet via ``tmp -> fsync -> os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, pd.DataFrame):
        tbl = pa.Table.from_pandas(data, schema=schema, preserve_index=False)
    elif isinstance(data, pa.Table):
        tbl = data.cast(schema) if schema is not None and data.schema != schema else data
    else:
        raise TypeError(f"Unsupported data type for Parquet write: {type(data)!r}")

    tmp = hub_io._tmp_path(target)
    try:
        with open(tmp, "wb") as fh:
            pq.write_table(
                tbl,
                fh,
                compression=compression,
                compression_level=compression_level,
                use_dictionary=["code", "board", "quarter", "notice_source", "industry", "universe", "stock_code", "name", "category"],
                write_statistics=True,
            )
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise
    hub_io._fsync_dir(target.parent)
    return target


# ---------------------------------------------------------------------------
# SHA256 Manifest Metadata Contracts (Shared with Phase 3 Cloud Sync)
# ---------------------------------------------------------------------------
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_file_sha256(path: Path | str, *, chunk_size: int = 1 << 20) -> str:
    """Compute hex SHA256 digest of ``path`` using constant-memory streaming reads."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


@dataclass
class ShardEntry:
    """Metadata record for a single physical file under ``hub_v2/``."""

    rel_path: str
    size_bytes: int
    sha256: str
    cold_or_hot: str
    row_count: int = 0
    min_date: str | None = None
    max_date: str | None = None
    columns: list[str] = field(default_factory=list)
    gdrive_file_id: str | None = None
    updated_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ShardEntry":
        return cls(
            rel_path=str(data["rel_path"]),
            size_bytes=int(data["size_bytes"]),
            sha256=str(data["sha256"]),
            cold_or_hot=str(data.get("cold_or_hot", "hot")),
            row_count=int(data.get("row_count", 0)),
            min_date=data.get("min_date"),
            max_date=data.get("max_date"),
            columns=list(data.get("columns", [])),
            gdrive_file_id=data.get("gdrive_file_id"),
            updated_at=data.get("updated_at"),
        )


def _format_stat_date(val: Any) -> str | None:
    if val is None:
        return None
    try:
        ts = pd.Timestamp(val)
        if pd.isna(ts):
            return None
        return ts.strftime("%Y-%m-%d")
    except Exception:
        s = str(val).strip()
        return s[:10] if len(s) >= 10 else (s or None)


def inspect_parquet_shard(
    path: Path | str,
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    *,
    date_candidates: Sequence[str] = ("date", "first_notice_ts", "valid_from", "report_date"),
    existing_gdrive_id: str | None = None,
    hot_year: int = DEFAULT_HOT_YEAR,
) -> ShardEntry:
    """Build a :class:`ShardEntry` from a physical file using Parquet footer metadata (zero full-table read)."""
    p = Path(path)
    root = Path(hub_root)
    rel_path = p.resolve().relative_to(root.resolve()).as_posix()
    st = p.stat()
    sha = compute_file_sha256(p)
    tier = classify_shard_tier(p, hot_year=hot_year)

    row_count = 0
    cols: list[str] = []
    min_dt: str | None = None
    max_dt: str | None = None

    if p.suffix == ".parquet":
        pf = pq.ParquetFile(p)
        meta = pf.metadata
        row_count = int(meta.num_rows)
        cols = [pf.schema_arrow.field(i).name for i in range(len(pf.schema_arrow))]

        dt_col_idx: int | None = None
        for cand in date_candidates:
            if cand in cols:
                dt_col_idx = cols.index(cand)
                break

        if dt_col_idx is not None and meta.num_row_groups > 0:
            mins: list[str] = []
            maxs: list[str] = []
            for rg_i in range(meta.num_row_groups):
                col_meta = meta.row_group(rg_i).column(dt_col_idx)
                stats = col_meta.statistics
                if stats is not None and stats.has_min_max:
                    mn = _format_stat_date(stats.min)
                    mx = _format_stat_date(stats.max)
                    if mn:
                        mins.append(mn)
                    if mx:
                        maxs.append(mx)
            if mins:
                min_dt = min(mins)
            if maxs:
                max_dt = max(maxs)
            elif row_count > 0:
                dt_name = cols[dt_col_idx]
                dt_arr = pq.read_table(p, columns=[dt_name])[dt_name]
                s = dt_arr.to_pandas().dropna()
                if not s.empty:
                    min_dt = _format_stat_date(s.min())
                    max_dt = _format_stat_date(s.max())

    return ShardEntry(
        rel_path=rel_path,
        size_bytes=int(st.st_size),
        sha256=sha,
        cold_or_hot=tier,
        row_count=row_count,
        min_date=min_dt,
        max_date=max_dt,
        columns=cols,
        gdrive_file_id=existing_gdrive_id,
        updated_at=datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


@dataclass
class HubManifest:
    """Top-level SHA256 fingerprint manifest for ``hub_v2/`` local & Google Drive sync."""

    version: str = HUB_V2_VERSION
    created_at: str = field(default_factory=utc_now_iso)
    hub_root: str = str(DEFAULT_HUB_ROOT)
    gdrive_folder_name: str = DEFAULT_GDRIVE_FOLDER_NAME
    gdrive_folder_id: str | None = None
    hot_year: int = DEFAULT_HOT_YEAR
    manifest_sha256: str = ""
    shards: list[ShardEntry] = field(default_factory=list)

    def compute_manifest_sha256(self) -> str:
        """Deterministic SHA256 across sorted ``(rel_path, sha256, size_bytes)`` entries."""
        h = hashlib.sha256()
        for entry in sorted(self.shards, key=lambda s: s.rel_path):
            h.update(f"{entry.rel_path}:{entry.sha256}:{entry.size_bytes}\n".encode("utf-8"))
        self.manifest_sha256 = h.hexdigest()
        return self.manifest_sha256

    def shard_map(self) -> dict[str, ShardEntry]:
        return {s.rel_path: s for s in self.shards}

    def total_bytes(self) -> int:
        return sum(int(s.size_bytes) for s in self.shards)

    def to_dict(self) -> dict[str, Any]:
        if not self.manifest_sha256:
            self.compute_manifest_sha256()
        return {
            "version": self.version,
            "created_at": self.created_at,
            "hub_root": self.hub_root,
            "gdrive_folder_name": self.gdrive_folder_name,
            "gdrive_folder_id": self.gdrive_folder_id,
            "hot_year": self.hot_year,
            "manifest_sha256": self.manifest_sha256,
            "total_shards": len(self.shards),
            "total_bytes": self.total_bytes(),
            "shards": [s.to_dict() for s in sorted(self.shards, key=lambda x: x.rel_path)],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HubManifest":
        shards = [ShardEntry.from_dict(item) for item in data.get("shards", [])]
        inst = cls(
            version=str(data.get("version", HUB_V2_VERSION)),
            created_at=str(data.get("created_at", utc_now_iso())),
            hub_root=str(data.get("hub_root", DEFAULT_HUB_ROOT)),
            gdrive_folder_name=str(data.get("gdrive_folder_name", DEFAULT_GDRIVE_FOLDER_NAME)),
            gdrive_folder_id=data.get("gdrive_folder_id"),
            hot_year=int(data.get("hot_year", DEFAULT_HOT_YEAR)),
            manifest_sha256=str(data.get("manifest_sha256", "")),
            shards=shards,
        )
        if not inst.manifest_sha256:
            inst.compute_manifest_sha256()
        return inst

    def save(self, path: Path | str = DEFAULT_MANIFEST_PATH) -> Path:
        self.compute_manifest_sha256()
        p = Path(path)
        hub_io.save_json_atomic(p, self.to_dict(), indent=2)
        return p

    @classmethod
    def load(cls, path: Path | str = DEFAULT_MANIFEST_PATH) -> "HubManifest":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"HubManifest not found: {p}")
        raw = hub_io.load_json(p, default=None)
        if not isinstance(raw, dict):
            raise ValueError(f"Corrupt or empty HubManifest JSON: {p}")
        return cls.from_dict(raw)

    @classmethod
    def scan_hub(
        cls,
        hub_root: Path | str = DEFAULT_HUB_ROOT,
        *,
        subdirs: Iterable[str] = ("silver", "features"),
        previous: "HubManifest | None" = None,
        hot_year: int = DEFAULT_HOT_YEAR,
    ) -> "HubManifest":
        """Scan ``hub_root/{silver,features}`` and build a fresh manifest preserving unchanged ``gdrive_file_id``s."""
        root = Path(hub_root).expanduser()
        prev_map = previous.shard_map() if previous is not None else {}
        entries: list[ShardEntry] = []

        for sub in subdirs:
            sub_dir = root / sub
            if not sub_dir.is_dir():
                continue
            for dirpath, _dirs, files in os.walk(sub_dir):
                for fn in sorted(files):
                    if fn.startswith(".") or hub_io.TMP_MARK in fn:
                        continue
                    if not (fn.endswith(".parquet") or fn.endswith(".json")):
                        continue
                    fp = Path(dirpath) / fn
                    rel = fp.resolve().relative_to(root.resolve()).as_posix()
                    prev_entry = prev_map.get(rel)
                    entry = inspect_parquet_shard(fp, root, hot_year=hot_year)
                    if prev_entry is not None and prev_entry.sha256 == entry.sha256:
                        entry.gdrive_file_id = prev_entry.gdrive_file_id
                    elif prev_entry is not None and prev_entry.gdrive_file_id:
                        # Keep file_id so `gdrive mutate update` can update the existing Drive file in-place
                        entry.gdrive_file_id = prev_entry.gdrive_file_id
                    entries.append(entry)

        entries.sort(key=lambda e: e.rel_path)
        inst = cls(
            hub_root=str(root),
            gdrive_folder_name=(previous.gdrive_folder_name if previous else DEFAULT_GDRIVE_FOLDER_NAME),
            gdrive_folder_id=(previous.gdrive_folder_id if previous else None),
            hot_year=hot_year,
            shards=entries,
        )
        inst.compute_manifest_sha256()
        return inst
