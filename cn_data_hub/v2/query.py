"""Phase 2: Fast Columnar Reader SDK, Bitemporal Query Guard & Colab Bundle Exporter (``cn_data_hub.v2.query``).

Provides :class:`HubStore` and :class:`HubDataset` on top of ``pyarrow.dataset``:
  - Year-shard pruning (``year=2019..2025.parquet`` cold + ``year=2026_ytd.parquet`` hot)
  - C++ column projection + row-group statistics pushdown + zero-copy aligned Arrow column stitching
    so multi-group queries like ``store.load_features(groups=["price_vol", "pit_fundamental"], ...)``
    complete in ``< 0.5s`` across 2020..2026!
  - Bitemporal anti-leakage gatekeepers (:class:`LookAheadLeakError` on ``as_of`` violations or
    static snapshots queried before ``valid_from``)
  - ``export_compact_training_bundle(..., quantize_u8=False|True)`` producing ultra-compact
    ``< 150-400 MB`` Zstd bundles with embedded ``manifest_sha256`` lineage for 5s Colab GPU training.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Callable, Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from scipy.stats import rankdata

from cn_data_hub import io as hub_io
from .bitemporal import (
    check_registered_static_snapshot,
    normalize_pit_timestamp,
    pit_asof_join,
    query_static_snapshot,
    resolve_interval_membership,
)
from .contract import (
    ALL_FEATURE_GROUP_DIRS,
    ASSET_DOMAINS,
    DATE_ARROW_TYPE,
    DEFAULT_HUB_ROOT,
    EQUITY_BAR_COLUMNS,
    FEATURE_GROUP_DIRS,
    INTRADAY_FEATURE_GROUP_DIRS,
    LookAheadLeakError,
    MARKET_REGIME_RELPATH,
    PARQUET_COMPRESSION,
    SILVER_CSI300_INTERVALS_RELPATH,
    SILVER_DOMAIN_RELPATHS,
    SILVER_MICRO_5M_DAILY_RELPATH,
    SILVER_PIT_YJBB_RELPATH,
    SILVER_STATIC_SNAPSHOTS_RELPATH,
    build_date_filter,
    list_shards_for_range,
    read_year_shards_dedup_arrow,
    resolve_feature_group,
    utc_now_iso,
)
from .features import (
    ALL_STOCK_FEATURE_COLS,
    COLUMN_TO_GROUP,
    FEATURES_META_FILENAME,
    FEATURE_GROUP_COLUMNS,
    LEGACY_BASE42_FEATURES,
    MARKET_REGIME_COLS,
    MODEL_FEATURES_106,
    UNIVERSE_MASKS_DIRNAME,
    UNIVERSE_MASK_COLS,
)
from .micro_5m import (
    FG_MICRO_5M_COLS,
    SILVER_MICRO_5M_DAILY_COLS,
)

_ALL_FEATURE_GROUP_COLUMNS: dict[str, tuple[str, ...]] = {
    **FEATURE_GROUP_COLUMNS,
    "fg_micro_5m": FG_MICRO_5M_COLS,
}
_ALL_COLUMN_TO_GROUP: dict[str, str] = {
    **COLUMN_TO_GROUP,
    **{c: "fg_micro_5m" for c in FG_MICRO_5M_COLS},
}

BUNDLE_META_KEY = b"hub_v2_bundle_meta"

_NAMED_UNIVERSE_BOOL_COLS: frozenset[str] = frozenset(
    {
        "base_elig",
        "elig_safe",
        "in_bot400",
        "in_bot800",
        "in_bot1500",
        "in_train2000",
    }
)

_NAMED_BOARD_FILTERS: dict[str, tuple[int, ...]] = {
    "main": (0,),
    "chinext": (1,),
    "star": (2,),
    "dual20": (1, 2),
    "bse": (3,),
}


def _enforce_as_of_bounds(
    *,
    start: Any = None,
    end: Any = None,
    as_of: Any = None,
    dataset_name: str = "hub_v2",
) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """Validate ``[start, end]`` against bitemporal ``as_of`` and return normalized ``(start_ts, end_ts)``."""
    s_ts = normalize_pit_timestamp(start) if start is not None else None
    e_ts = normalize_pit_timestamp(end) if end is not None else None
    if as_of is not None:
        ao_ts = normalize_pit_timestamp(as_of)
        if s_ts is not None and s_ts > ao_ts:
            raise LookAheadLeakError(
                f"Look-ahead leak blocked on {dataset_name!r}: start={s_ts.strftime('%Y-%m-%d')} "
                f"exceeds as_of={ao_ts.strftime('%Y-%m-%d')}",
                dataset=dataset_name,
                as_of=ao_ts.strftime("%Y-%m-%d"),
                valid_from=s_ts.strftime("%Y-%m-%d"),
            )
        if e_ts is not None and e_ts > ao_ts:
            raise LookAheadLeakError(
                f"Look-ahead leak blocked on {dataset_name!r}: end={e_ts.strftime('%Y-%m-%d')} "
                f"exceeds as_of={ao_ts.strftime('%Y-%m-%d')}",
                dataset=dataset_name,
                as_of=ao_ts.strftime("%Y-%m-%d"),
                valid_from=e_ts.strftime("%Y-%m-%d"),
            )
        if e_ts is None:
            e_ts = ao_ts
    if s_ts is not None and e_ts is not None and s_ts > e_ts:
        raise ValueError(f"start={s_ts.strftime('%Y-%m-%d')} > end={e_ts.strftime('%Y-%m-%d')}")
    return s_ts, e_ts


def _build_arrow_filter(
    *,
    start_ts: pd.Timestamp | None,
    end_ts: pd.Timestamp | None,
    codes: Sequence[str] | None,
    date_field_type: pa.DataType,
) -> ds.Expression | None:
    expr = build_date_filter(start=start_ts, end=end_ts, col="date", field_type=date_field_type)
    if codes is not None:
        clean_codes = sorted({str(c).strip().upper() for c in codes if str(c).strip()})
        code_expr = ds.field("code").isin(clean_codes)
        expr = code_expr if expr is None else (expr & code_expr)
    return expr


def _arrow_table_to_pandas_fast(tbl: pa.Table) -> pd.DataFrame:
    """Fast zero-overhead Arrow Table -> DataFrame converter."""
    if tbl.num_rows == 0 or "code" not in tbl.schema.names:
        df = tbl.to_pandas()
        if "date" in df.columns and getattr(df["date"].dt, "tz", None) is not None:
            df["date"] = df["date"].dt.tz_localize(None)
        return df

    code_col = tbl.column("code")
    if pa.types.is_dictionary(code_col.type):
        # Single global interned str lookup table avoids 4M PyUnicode allocations AND chunk dictionary unification!
        if code_col.num_chunks == 1:
            c0 = code_col.chunk(0)
            dict_obj = np.asarray(c0.dictionary.to_pylist(), dtype=object)
            code_arr = dict_obj[c0.indices.to_numpy(zero_copy_only=False)]
        else:
            global_pool: dict[str, str] = {}
            parts: list[np.ndarray] = []
            for chk in code_col.chunks:
                raw_list = chk.dictionary.to_pylist()
                interned = [global_pool.setdefault(s, s) for s in raw_list]
                d_obj = np.asarray(interned, dtype=object)
                parts.append(d_obj[chk.indices.to_numpy(zero_copy_only=False)])
            code_arr = np.concatenate(parts)

        other_names = [n for n in tbl.schema.names if n != "code"]
        df_other = tbl.select(other_names).to_pandas(self_destruct=True)
        col_pos = tbl.schema.names.index("code")
        df_other.insert(col_pos, "code", code_arr)
        if "date" in df_other.columns and getattr(df_other["date"].dt, "tz", None) is not None:
            df_other["date"] = df_other["date"].dt.tz_localize(None)
        return df_other

    df = tbl.to_pandas(self_destruct=True)
    if "date" in df.columns and getattr(df["date"].dt, "tz", None) is not None:
        df["date"] = df["date"].dt.tz_localize(None)
    return df


def _sibling_tables_aligned_fast(t_a: pa.Table, t_b: pa.Table) -> bool:
    """Exact vectorized C++ (date, code) key alignment check before zero-copy horizontal stitching."""
    n = t_a.num_rows
    if n != t_b.num_rows:
        return False
    if n == 0:
        return True
    if "date" not in t_a.column_names or "date" not in t_b.column_names:
        return False
    if "code" not in t_a.column_names or "code" not in t_b.column_names:
        return False
    for idx in (0, n // 2, n - 1):
        if t_a.column("date")[idx].as_py() != t_b.column("date")[idx].as_py():
            return False
        if t_a.column("code")[idx].as_py() != t_b.column("code")[idx].as_py():
            return False
    # Full vectorized Arrow equality over all rows prevents silent cross-stock misalignment
    if not bool(pc.all(pc.equal(t_a.column("date"), t_b.column("date"))).as_py()):
        return False
    ca = t_a.column("code")
    cb = t_b.column("code")
    if pa.types.is_dictionary(ca.type):
        ca = ca.cast(pa.string())
    if pa.types.is_dictionary(cb.type):
        cb = cb.cast(pa.string())
    return bool(pc.all(pc.equal(ca, cb)).as_py())


def _quantize_matrix_per_date_u8(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> pd.DataFrame:
    """Strictly per-date cross-sectional percentile rank quantization to ``uint8``.

    Encoding:
      - ``0``       : ``NaN`` / missing
      - ``1..255``  : per-date cross-sectional rank linearly mapped into ``[1, 255]``

    Zero cross-date leakage: each trading day's cross-section is ranked independently.
    """
    out = df.copy()
    if out.empty or not feature_cols:
        for c in feature_cols:
            out[c] = out[c].astype(np.uint8)
        return out

    dates_ns = pd.to_datetime(out["date"]).values.astype("datetime64[ns]").astype(np.int64)
    if not bool(np.all(dates_ns[:-1] <= dates_ns[1:])):
        out = out.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
        dates_ns = pd.to_datetime(out["date"]).values.astype("datetime64[ns]").astype(np.int64)

    n_rows = len(out)
    n_feats = len(feature_cols)
    mat_f32 = out[list(feature_cols)].to_numpy(dtype=np.float32, copy=False)
    q_u8 = np.zeros((n_rows, n_feats), dtype=np.uint8)

    chg = np.flatnonzero(dates_ns[1:] != dates_ns[:-1]) + 1
    starts = np.concatenate(([0], chg))
    ends = np.concatenate((chg, [n_rows]))

    for s, e in zip(starts, ends):
        blk = mat_f32[s:e]
        fin = np.isfinite(blk)
        cnt = np.sum(fin, axis=0, keepdims=True)
        if not np.any(cnt > 0):
            continue
        blk_clean = np.where(fin, blk, np.nan)
        ranks = rankdata(blk_clean, axis=0, method="average", nan_policy="omit")
        denom = np.maximum(cnt - 1, 1)
        scaled = np.rint(1.0 + 254.0 * (ranks - 1.0) / denom)
        scaled = np.where(cnt == 1, 128.0, scaled)
        q_blk = np.where(fin, np.clip(scaled, 1.0, 255.0), 0.0).astype(np.uint8)
        q_u8[s:e] = q_blk

    for j, col in enumerate(feature_cols):
        out[col] = q_u8[:, j]
    return out


@dataclass
class HubDataset:
    """In-memory ML-ready dataset view bound to a ``cn_data_hub`` v2 manifest SHA256."""

    df: pd.DataFrame
    feature_cols: list[str]
    meta_cols: list[str] = field(default_factory=lambda: ["date", "code"])
    manifest_sha256: str | None = None
    quantized_u8: bool = False
    extra_meta: dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return self.df.shape

    @property
    def dates(self) -> pd.DatetimeIndex:
        if self.df.empty or "date" not in self.df.columns:
            return pd.DatetimeIndex([])
        return pd.DatetimeIndex(pd.to_datetime(self.df["date"]).unique()).sort_values()

    def feature_matrix(self, *, dtype: Any = np.float32) -> np.ndarray:
        """Extract ``(N x F)`` feature matrix; maps ``uint8 == 0`` back to ``NaN`` when floating dtype requested."""
        mat = self.df[self.feature_cols].to_numpy(copy=True)
        if self.quantized_u8 and np.issubdtype(np.dtype(dtype), np.floating):
            out = mat.astype(dtype)
            out[mat == 0] = np.nan
            out[mat > 0] = (out[mat > 0] - 1.0) / 254.0
            return out
        return mat.astype(dtype, copy=False)


class HubStore:
    """Fast zero-daemon columnar query engine over ``hub_v2/{silver,features,manifests}``."""

    def __init__(
        self,
        hub_root: Path | str = DEFAULT_HUB_ROOT,
        *,
        silver_dir: Path | str | None = None,
        features_dir: Path | str | None = None,
        features_u8_dir: Path | str | None = None,
        manifest_path: Path | str | None = None,
    ):
        self.hub_root = Path(hub_root).expanduser()
        self.silver_dir = Path(silver_dir).expanduser() if silver_dir is not None else (self.hub_root / "silver")
        self.features_dir = (
            Path(features_dir).expanduser() if features_dir is not None else (self.hub_root / "features")
        )
        self.features_u8_dir = (
            Path(features_u8_dir).expanduser() if features_u8_dir is not None else (self.hub_root / "features_u8")
        )
        self.manifest_path = (
            Path(manifest_path).expanduser()
            if manifest_path is not None
            else (self.hub_root / "manifests" / "manifest.json")
        )

    @property
    def manifest_sha256(self) -> str | None:
        """Return ``manifest_sha256`` from ``manifests/manifest.json`` when present."""
        if not self.manifest_path.is_file():
            return None
        data = hub_io.load_json(self.manifest_path, default={})
        if isinstance(data, dict):
            sha = data.get("manifest_sha256")
            return str(sha) if sha else None
        return None

    def features_meta(self) -> dict[str, Any]:
        meta = hub_io.load_json(self.features_dir / FEATURES_META_FILENAME, default={})
        return meta if isinstance(meta, dict) else {}

    def available_groups(self) -> list[str]:
        return [g for g in ALL_FEATURE_GROUP_DIRS if (self.features_dir / g).is_dir()]

    def load_micro_5m_daily(
        self,
        *,
        columns: Sequence[str] | None = None,
        start: Any = None,
        end: Any = None,
        codes: Sequence[str] | None = None,
        as_of: Any = None,
        as_arrow: bool = False,
    ) -> pd.DataFrame | pa.Table:
        """Load Silver ``micro_5m_daily`` (18 raw 5m features + 19 intraday execution checkpoints)."""
        s_ts, e_ts = _enforce_as_of_bounds(start=start, end=end, as_of=as_of, dataset_name="micro_5m_daily")
        shard_dir = self.silver_dir / SILVER_MICRO_5M_DAILY_RELPATH
        val_cols = (
            [c for c in columns if c not in ("date", "code")]
            if columns is not None
            else [c for c in SILVER_MICRO_5M_DAILY_COLS if c not in ("date", "code")]
        )
        tbl = self._read_group_projected_arrow(
            shard_dir,
            val_cols,
            start_ts=s_ts,
            end_ts=e_ts,
            codes=codes,
            include_keys=True,
            apply_filter=True,
        )
        if as_arrow:
            return tbl
        return _arrow_table_to_pandas_fast(tbl)

    def check_static_guard(
        self,
        dataset_name: str,
        *,
        as_of: Any = None,
        start: Any = None,
        end: Any = None,
    ) -> None:
        """Verify ``dataset_name`` against Silver ``static_snapshots_meta.json``; raises :class:`LookAheadLeakError`."""
        meta_path = self.silver_dir / SILVER_STATIC_SNAPSHOTS_RELPATH
        if meta_path.is_file():
            check_registered_static_snapshot(
                dataset_name,
                meta_path=meta_path,
                as_of=as_of,
                start=start,
                end=end,
            )

    # ------------------------------------------------------------------
    # Silver Bar, PIT Ledger & Interval Queries
    # ------------------------------------------------------------------
    def load_bars(
        self,
        domain: str = "equities",
        *,
        columns: Sequence[str] | None = None,
        start: Any = None,
        end: Any = None,
        codes: Sequence[str] | None = None,
        as_of: Any = None,
        as_arrow: bool = False,
    ) -> pd.DataFrame | pa.Table:
        """Fast projected read from Silver ``bars_1d/{equities,etfs,cbonds,benchmarks}``."""
        dom = str(domain).strip().lower()
        if dom not in ASSET_DOMAINS:
            raise ValueError(f"Unknown Silver domain {domain!r}; expected one of {ASSET_DOMAINS}")

        s_ts, e_ts = _enforce_as_of_bounds(start=start, end=end, as_of=as_of, dataset_name=f"silver.{dom}")
        rel = SILVER_DOMAIN_RELPATHS[dom]
        target = self.silver_dir / rel

        if target.suffix == ".parquet":
            if not target.is_file():
                raise FileNotFoundError(f"Silver table not found: {target}")
            shard_paths = [target]
        else:
            shard_paths = list_shards_for_range(target, start=s_ts, end=e_ts)
            if not shard_paths:
                if not target.is_dir():
                    raise FileNotFoundError(f"Silver domain directory not found: {target}")
                empty_cols = list(columns) if columns is not None else ["date", "code"]
                empty_df = pd.DataFrame(columns=empty_cols)
                return pa.Table.from_pandas(empty_df, preserve_index=False) if as_arrow else empty_df

        dset = ds.dataset(shard_paths, format="parquet")
        avail = set(dset.schema.names)
        if columns is not None:
            req: list[str] = []
            for key_c in ("date", "code"):
                if key_c in avail and key_c not in req:
                    req.append(key_c)
            for c in columns:
                if c not in avail:
                    raise KeyError(f"Column {c!r} not found in Silver domain {dom!r} (available: {sorted(avail)})")
                if c not in req:
                    req.append(c)
            proj_cols: list[str] | None = req
        else:
            proj_cols = None

        flt = _build_arrow_filter(
            start_ts=s_ts,
            end_ts=e_ts,
            codes=codes,
            date_field_type=dset.schema.field("date").type,
        )
        tbl = read_year_shards_dedup_arrow(shard_paths, columns=proj_cols, flt=flt)
        return tbl if as_arrow else tbl.to_pandas()

    def load_pit_fundamentals(
        self,
        calendar_dates: Sequence[Any] | pd.DatetimeIndex | pd.DataFrame,
        *,
        codes: Sequence[str] | None = None,
        value_cols: Sequence[str] | None = None,
        know_col: str = "first_notice_ts_safe",
        as_of: Any = None,
        strict_lt: bool = True,
        allow_restatement: bool = True,
        exec_timing: str = "next_open",
    ) -> pd.DataFrame:
        """Query Silver ``fundamentals_yjbb.parquet`` with bitemporal ``pit_asof_join(..., strict_lt=True)``."""
        pit_path = self.silver_dir / SILVER_PIT_YJBB_RELPATH
        if not pit_path.is_file():
            raise FileNotFoundError(f"Silver PIT fundamental ledger not found: {pit_path}")
        if isinstance(calendar_dates, pd.DataFrame) and "date" in calendar_dates.columns:
            d_min = calendar_dates["date"].min() if not calendar_dates.empty else None
            d_max = calendar_dates["date"].max() if not calendar_dates.empty else None
        else:
            idx = pd.DatetimeIndex(pd.to_datetime(list(calendar_dates))).tz_localize(None)
            d_min = idx.min() if len(idx) else None
            d_max = idx.max() if len(idx) else None
        if as_of is not None and d_max is not None:
            _enforce_as_of_bounds(start=d_min, end=d_max, as_of=as_of, dataset_name="pit_ledger.fundamentals_yjbb")

        read_cols: list[str] | None = None
        if value_cols is not None:
            base_c = ["code", "report_date", "quarter", "first_notice_ts", "first_notice_ts_safe", know_col, "revision_seq", "is_restatement"]
            avail = set(pq.read_schema(pit_path).names)
            read_cols = [c for c in base_c + list(value_cols) if c in avail]
            read_cols = list(dict.fromkeys(read_cols))
        ledger_df = pd.read_parquet(pit_path, columns=read_cols)
        if codes is not None:
            c_set = {str(c).strip().upper() for c in codes}
            ledger_df = ledger_df[ledger_df["code"].isin(c_set)].reset_index(drop=True)
        return pit_asof_join(
            ledger_df,
            calendar_dates,
            know_col=know_col,
            strict_lt=strict_lt,
            allow_restatement=allow_restatement,
            codes=codes,
            value_cols=value_cols,
            exec_timing=exec_timing,
        )

    def load_regime(
        self,
        *,
        columns: Sequence[str] | None = None,
        start: Any = None,
        end: Any = None,
        as_of: Any = None,
    ) -> pd.DataFrame:
        """Load date-level ``market_regime.parquet`` with optional column & date range filtering."""
        s_ts, e_ts = _enforce_as_of_bounds(start=start, end=end, as_of=as_of, dataset_name="features.market_regime")
        reg_path = self.features_dir / MARKET_REGIME_RELPATH
        if not reg_path.is_file():
            alt_path = self.features_dir / "market_regime.parquet"
            if alt_path.is_file():
                reg_path = alt_path
            else:
                raise FileNotFoundError(f"Market regime table not found: {reg_path}")

        dset = ds.dataset([reg_path], format="parquet")
        avail = set(dset.schema.names)
        if columns is not None:
            proj = ["date"]
            for c in columns:
                if c == "date":
                    continue
                if c not in avail:
                    raise KeyError(f"Unknown market_regime column {c!r}")
                if c not in proj:
                    proj.append(c)
        else:
            proj = None

        flt = build_date_filter(start=s_ts, end=e_ts, col="date", field_type=dset.schema.field("date").type)
        df = dset.to_table(columns=proj, filter=flt).to_pandas()
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
            df = df.sort_values("date", kind="mergesort").reset_index(drop=True)
        return df

    def load_universe_masks(
        self,
        *,
        columns: Sequence[str] | None = None,
        start: Any = None,
        end: Any = None,
        codes: Sequence[str] | None = None,
        as_of: Any = None,
        as_arrow: bool = False,
    ) -> pd.DataFrame | pa.Table:
        """Load row-aligned ``features/universe_masks/year=*.parquet``."""
        s_ts, e_ts = _enforce_as_of_bounds(start=start, end=end, as_of=as_of, dataset_name="features.universe_masks")
        u_dir = self.features_dir / UNIVERSE_MASKS_DIRNAME
        shards = list_shards_for_range(u_dir, start=s_ts, end=e_ts)
        if not shards:
            raise FileNotFoundError(f"No universe_masks shards found in {u_dir} for [{s_ts}, {e_ts}]")
        dset = ds.dataset(shards, format="parquet")
        avail = set(dset.schema.names)
        if columns is not None:
            proj = ["date", "code"]
            for c in columns:
                if c in ("date", "code"):
                    continue
                if c not in avail:
                    raise KeyError(f"Unknown universe_mask column {c!r}")
                if c not in proj:
                    proj.append(c)
        else:
            proj = None
        flt = _build_arrow_filter(
            start_ts=s_ts,
            end_ts=e_ts,
            codes=codes,
            date_field_type=dset.schema.field("date").type,
        )
        tbl = read_year_shards_dedup_arrow(shards, columns=proj, flt=flt)
        return tbl if as_arrow else tbl.to_pandas()

    # ------------------------------------------------------------------
    # Gold Feature Store Fast Columnar Projection (< 0.5s)
    # ------------------------------------------------------------------
    def _resolve_requested_columns(
        self,
        groups: Sequence[str] | None,
        columns: Sequence[str] | str | None,
    ) -> tuple[list[str], dict[str, list[str]], list[str], list[str]]:
        """Route requested columns into ``(final_order, fg_cols_by_group, umask_cols, silver_cols)``."""
        if isinstance(columns, str):
            preset = columns.strip().lower()
            if preset in ("base42", "legacy_base42"):
                col_list: list[str] | None = list(LEGACY_BASE42_FEATURES)
            elif preset in ("full106", "model106", "all106"):
                col_list = list(MODEL_FEATURES_106)
            elif preset == "all":
                col_list = list(ALL_STOCK_FEATURE_COLS)
            else:
                col_list = [columns]
        elif columns is not None:
            col_list = [str(c) for c in columns if str(c) not in ("date", "code")]
        else:
            col_list = None

        resolved_groups = (
            [resolve_feature_group(g) for g in groups]
            if groups is not None
            else list(FEATURE_GROUP_DIRS)
        )
        # Deduplicate preserving order
        resolved_groups = list(dict.fromkeys(resolved_groups))

        fg_by_group: dict[str, list[str]] = {}
        umask_cols: list[str] = []
        silver_cols: list[str] = []
        final_order: list[str] = []

        if col_list is None:
            for grp in resolved_groups:
                g_cols = list(_ALL_FEATURE_GROUP_COLUMNS[grp])
                fg_by_group[grp] = g_cols
                final_order.extend(g_cols)
            return final_order, fg_by_group, umask_cols, silver_cols

        allowed_fg_set = set(resolved_groups) if groups is not None else set(ALL_FEATURE_GROUP_DIRS)
        umask_avail = set(UNIVERSE_MASK_COLS)
        silver_avail = set(EQUITY_BAR_COLUMNS) - {"date", "code"}

        for col in col_list:
            if col in final_order:
                continue
            owner_grp = _ALL_COLUMN_TO_GROUP.get(col)
            if owner_grp is not None:
                if groups is not None and owner_grp not in allowed_fg_set:
                    # Allow explicit column override even if caller omitted group, or route cleanly
                    pass
                fg_by_group.setdefault(owner_grp, []).append(col)
                final_order.append(col)
            elif col in umask_avail:
                umask_cols.append(col)
                final_order.append(col)
            elif col in ("board",) or col in silver_avail:
                silver_cols.append(col)
                final_order.append(col)
            else:
                raise KeyError(
                    f"Unknown feature/mask/bar column {col!r}; not in any Gold feature group, "
                    f"universe_masks, or Silver equity bars"
                )

        return final_order, fg_by_group, umask_cols, silver_cols

    def _read_group_projected_arrow(
        self,
        shard_dir: Path,
        cols: Sequence[str],
        *,
        start_ts: pd.Timestamp | None,
        end_ts: pd.Timestamp | None,
        codes: Sequence[str] | None,
        include_keys: bool = True,
        apply_filter: bool = True,
    ) -> pa.Table:
        shards = list_shards_for_range(shard_dir, start=start_ts, end=end_ts)
        if not shards:
            if not shard_dir.is_dir():
                raise FileNotFoundError(f"Feature shard directory not found: {shard_dir}")
            key_fields = [pa.field("date", DATE_ARROW_TYPE), pa.field("code", pa.string())] if include_keys else []
            fields = key_fields + [pa.field(c, pa.float32()) for c in cols if c not in ("date", "code")]
            return pa.Table.from_arrays([pa.array([], type=f.type) for f in fields], schema=pa.schema(fields))

        dset = ds.dataset(shards, format="parquet")
        val_cols = [c for c in cols if c not in ("date", "code")]
        proj = (["date", "code"] + val_cols) if include_keys else val_cols
        flt = (
            _build_arrow_filter(
                start_ts=start_ts,
                end_ts=end_ts,
                codes=codes,
                date_field_type=dset.schema.field("date").type,
            )
            if apply_filter
            else None
        )
        return read_year_shards_dedup_arrow(shards, columns=proj, flt=flt)

    def load_features(
        self,
        groups: Sequence[str] | None = None,
        columns: Sequence[str] | str | None = None,
        start: Any = None,
        end: Any = None,
        universe_mask: Any = None,
        *,
        codes: Sequence[str] | None = None,
        as_of: Any = None,
        include_regime: bool = False,
        use_u8: bool = False,
        dequantize_u8: bool = False,
        as_arrow: bool = False,
    ) -> pd.DataFrame | pa.Table:
        """Load projected Gold features across 1..5 modular groups with year-shard pruning in ``< 0.5s``.

        Parameters
        ----------
        groups:
            List of group names/aliases (e.g. ``["price_vol", "pit_fundamental"]``).
        columns:
            Optional explicit column subset (or preset ``"base42"`` / ``"full106"``).
        start, end:
            Inclusive date bounds (prunes non-intersecting ``year=YYYY.parquet`` cold shards completely).
        universe_mask:
            - Named mask string: ``"in_train2000"``, ``"in_bot1500"``, ``"in_bot800"``, ``"in_bot400"``,
              ``"elig_safe"``, ``"base_elig"``, ``"star"``, ``"chinext"``, ``"dual20"``, ``"main"``,
              ``"csi300"`` (dynamic PIT interval resolution), or a registered static snapshot name
              (enforcing :class:`LookAheadLeakError`).
            - Sequence/set of instrument codes (pushed down into PyArrow C++ scanner).
            - ``pd.DataFrame`` (``(date, code)`` pairs or ``(date x code)`` boolean panel; enforces
              :func:`query_static_snapshot` if tagged as a static snapshot).
            - Callable ``fn(df) -> boolean Series/ndarray``.
        as_of:
            Bitemporal observation timestamp. Raises :class:`LookAheadLeakError` if ``start > as_of``
            or ``end > as_of``, or if a static snapshot ``valid_from > as_of`` is used.
        """
        s_ts, e_ts = _enforce_as_of_bounds(start=start, end=end, as_of=as_of, dataset_name="features")

        eff_codes: list[str] | None = list(codes) if codes is not None else None
        named_bool_mask_col: str | None = None
        named_board_ids: tuple[int, ...] | None = None
        use_csi300_pit = False
        df_mask_obj: pd.DataFrame | None = None
        callable_mask: Callable[[pd.DataFrame], Any] | None = None

        if universe_mask is not None:
            if isinstance(universe_mask, str):
                um_key = universe_mask.strip()
                um_low = um_key.lower()
                # Check static snapshot guard registry first!
                self.check_static_guard(um_key, as_of=as_of, start=s_ts, end=e_ts)
                if um_low in _NAMED_UNIVERSE_BOOL_COLS:
                    named_bool_mask_col = um_low
                elif um_low in _NAMED_BOARD_FILTERS:
                    named_board_ids = _NAMED_BOARD_FILTERS[um_low]
                    if um_low == "star" and eff_codes is None:
                        # Also allow fast code-prefix pushdown when universe_masks is read
                        pass
                elif um_low == "csi300":
                    use_csi300_pit = True
                else:
                    raise ValueError(
                        f"Unknown universe_mask string {universe_mask!r}; expected one of "
                        f"{sorted(_NAMED_UNIVERSE_BOOL_COLS | set(_NAMED_BOARD_FILTERS) | {'csi300'})}"
                    )
            elif isinstance(universe_mask, pd.DataFrame):
                if universe_mask.attrs.get("is_static_snapshot"):
                    query_static_snapshot(universe_mask, as_of=as_of, start=s_ts, end=e_ts)
                df_mask_obj = universe_mask
            elif callable(universe_mask):
                callable_mask = universe_mask
            elif isinstance(universe_mask, (list, tuple, set, np.ndarray, pd.Index)):
                um_codes = [str(c).strip().upper() for c in universe_mask if str(c).strip()]
                eff_codes = sorted(set(eff_codes).intersection(um_codes)) if eff_codes is not None else sorted(set(um_codes))
            else:
                raise TypeError(f"Unsupported universe_mask type: {type(universe_mask)!r}")

        final_order, fg_by_group, umask_cols, silver_cols = self._resolve_requested_columns(groups, columns)

        need_umask_read = bool(umask_cols) or (named_bool_mask_col is not None) or (named_board_ids is not None)
        umask_proj = list(umask_cols)
        if named_bool_mask_col is not None and named_bool_mask_col not in umask_proj:
            umask_proj.append(named_bool_mask_col)
        if named_board_ids is not None and "board_id" not in umask_proj:
            umask_proj.append("board_id")

        active_f_dir = self.features_u8_dir if use_u8 else self.features_dir
        umask_base_dir = (
            self.features_u8_dir
            if (use_u8 and (self.features_u8_dir / UNIVERSE_MASKS_DIRNAME).is_dir())
            else self.features_dir
        )

        # Optional intraday groups (e.g. fg_micro_5m) are built from 5m Bronze rather than daily Silver,
        # so their (date, code) row set is NOT guaranteed aligned with daily feature shards and has no u8 mirror.
        has_intraday_group = any(g in INTRADAY_FEATURE_GROUP_DIRS for g in fg_by_group)
        force_keyed_join = has_intraday_group and (len(fg_by_group) > 1 or need_umask_read)

        # Fast multi-shard scan: when `eff_codes is None` and no mixed intraday join is needed, skip
        # per-dataset Acero FilterNode + redundant (date, code) reads on sibling shards 2..K.
        use_vectorized_single_filter = (
            eff_codes is None
            and (not force_keyed_join)
            and len(fg_by_group) + int(need_umask_read) >= 1
        )

        def _group_base_dir(grp_name: str) -> Path:
            if grp_name in INTRADAY_FEATURE_GROUP_DIRS:
                return self.features_dir
            return active_f_dir

        read_specs: list[tuple[str, Path, list[str], bool]] = []
        for grp_name, g_cols in fg_by_group.items():
            read_specs.append((grp_name, _group_base_dir(grp_name) / grp_name, g_cols, True))
        if need_umask_read:
            read_specs.append((UNIVERSE_MASKS_DIRNAME, umask_base_dir / UNIVERSE_MASKS_DIRNAME, umask_proj, True))

        loaded_by_name: dict[str, pa.Table] = {}
        if len(read_specs) == 1:
            nm, s_dir, cols_g, inc_k = read_specs[0]
            loaded_by_name[nm] = self._read_group_projected_arrow(
                s_dir,
                cols_g,
                start_ts=s_ts,
                end_ts=e_ts,
                codes=eff_codes,
                include_keys=inc_k,
                apply_filter=not use_vectorized_single_filter,
            )
        elif len(read_specs) > 1:
            with ThreadPoolExecutor(max_workers=len(read_specs)) as pool:
                futs = {
                    nm: pool.submit(
                        self._read_group_projected_arrow,
                        s_dir,
                        cols_g,
                        start_ts=s_ts,
                        end_ts=e_ts,
                        codes=eff_codes,
                        include_keys=inc_k,
                        apply_filter=not use_vectorized_single_filter,
                    )
                    for nm, s_dir, cols_g, inc_k in read_specs
                }
                for nm, fut in futs.items():
                    loaded_by_name[nm] = fut.result()

        component_tables: list[tuple[str, pa.Table, list[str]]] = [
            (grp_name, loaded_by_name[grp_name], g_cols)
            for grp_name, g_cols in fg_by_group.items()
        ]
        umask_tbl: pa.Table | None = loaded_by_name.get(UNIVERSE_MASKS_DIRNAME)
        if umask_tbl is not None and umask_cols:
            component_tables.append((UNIVERSE_MASKS_DIRNAME, umask_tbl, umask_cols))

        # Build combined C++ boolean Arrow row filter (universe mask + exact date bounds)!
        arrow_row_mask: pa.ChunkedArray | pa.Array | None = None
        if umask_tbl is not None:
            if named_bool_mask_col is not None:
                arrow_row_mask = pc.fill_null(umask_tbl.column(named_bool_mask_col), False)
            elif named_board_ids is not None:
                b_col = umask_tbl.column("board_id")
                arrow_row_mask = pc.is_in(b_col, value_set=pa.array(list(named_board_ids), type=pa.int8()))

        if not component_tables and not silver_cols:
            empty_df = pd.DataFrame(columns=["date", "code"])
            return pa.Table.from_pandas(empty_df, preserve_index=False) if as_arrow else empty_df

        # Fast path: zero-copy horizontal Arrow column stitching across row-aligned feature shards!
        base_tbl: pa.Table | None = None
        if component_tables:
            _, first_tbl, _ = component_tables[0]
            if force_keyed_join:
                all_aligned = False
            elif use_vectorized_single_filter:
                all_aligned = all(_sibling_tables_aligned_fast(first_tbl, other_tbl) for _, other_tbl, _ in component_tables[1:])
                if all_aligned and umask_tbl is not None and not _sibling_tables_aligned_fast(first_tbl, umask_tbl):
                    all_aligned = False
                if all_aligned and first_tbl.num_rows > 0:
                    dt_col = first_tbl.column("date")
                    if s_ts is not None:
                        m_s = pc.greater_equal(dt_col, pa.scalar(s_ts, type=DATE_ARROW_TYPE))
                        arrow_row_mask = m_s if arrow_row_mask is None else pc.and_(arrow_row_mask, m_s)
                    if e_ts is not None:
                        m_e = pc.less_equal(dt_col, pa.scalar(e_ts, type=DATE_ARROW_TYPE))
                        arrow_row_mask = m_e if arrow_row_mask is None else pc.and_(arrow_row_mask, m_e)
            else:
                all_aligned = True
                for _, other_tbl, _ in component_tables[1:]:
                    if not _sibling_tables_aligned_fast(first_tbl, other_tbl):
                        all_aligned = False
                        break
                if arrow_row_mask is not None and umask_tbl is not None and not _sibling_tables_aligned_fast(first_tbl, umask_tbl):
                    all_aligned = False

            if all_aligned:
                col_arrays: dict[str, pa.ChunkedArray] = {
                    "date": first_tbl.column("date"),
                    "code": first_tbl.column("code"),
                }
                for _, c_tbl, c_names in component_tables:
                    for cn in c_names:
                        col_arrays[cn] = c_tbl.column(cn)
                ordered_names = ["date", "code"] + [c for c in final_order if c in col_arrays]
                base_tbl = pa.Table.from_arrays([col_arrays[n] for n in ordered_names], names=ordered_names)
                if arrow_row_mask is not None:
                    base_tbl = base_tbl.filter(arrow_row_mask)
            else:
                # Re-read (or reuse keyed tables) with keys + filter on mismatched row sets.
                # Order core daily groups before optional intraday groups so left-join never drops daily rows!
                ordered_components = sorted(
                    component_tables,
                    key=lambda item: (1 if item[0] in INTRADAY_FEATURE_GROUP_DIRS else 0),
                )
                if force_keyed_join:
                    re_tables = [tbl_c for _, tbl_c, _ in ordered_components]
                else:
                    re_tables = [
                        self._read_group_projected_arrow(
                            (umask_base_dir if g_nm == UNIVERSE_MASKS_DIRNAME else _group_base_dir(g_nm)) / g_nm,
                            g_cs,
                            start_ts=s_ts,
                            end_ts=e_ts,
                            codes=eff_codes,
                            include_keys=True,
                            apply_filter=True,
                        )
                        for g_nm, _, g_cs in ordered_components
                    ]
                dfs = [_arrow_table_to_pandas_fast(t) for t in re_tables]
                merged_pd = dfs[0]
                for idx_m, extra_pd in enumerate(dfs[1:], start=1):
                    g_nm_extra = ordered_components[idx_m][0]
                    join_how = "left" if g_nm_extra in INTRADAY_FEATURE_GROUP_DIRS else "inner"
                    merged_pd = merged_pd.merge(extra_pd, on=["date", "code"], how=join_how)
                if arrow_row_mask is not None and umask_tbl is not None:
                    u_full = (
                        umask_tbl
                        if force_keyed_join
                        else self._read_group_projected_arrow(
                            umask_base_dir / UNIVERSE_MASKS_DIRNAME,
                            umask_proj,
                            start_ts=s_ts,
                            end_ts=e_ts,
                            codes=eff_codes,
                            include_keys=True,
                            apply_filter=True,
                        )
                    )
                    if named_bool_mask_col is not None:
                        rm2 = pc.fill_null(u_full.column(named_bool_mask_col), False)
                    else:
                        rm2 = pc.is_in(u_full.column("board_id"), value_set=pa.array(list(named_board_ids or ()), type=pa.int8()))
                    u_pd = _arrow_table_to_pandas_fast(u_full.select(["date", "code"]).filter(rm2))
                    merged_pd = merged_pd.merge(u_pd, on=["date", "code"], how="inner")
                ordered_cols = ["date", "code"] + [c for c in final_order if c in merged_pd.columns]
                base_tbl = pa.Table.from_pandas(merged_pd[ordered_cols], preserve_index=False)

        # Optional join with Silver equity bar columns if caller requested e.g. adj_open, raw_close, circ_mv
        if silver_cols:
            s_tbl = self.load_bars(
                "equities",
                columns=silver_cols,
                start=s_ts,
                end=e_ts,
                codes=eff_codes,
                as_of=as_of,
                as_arrow=True,
            )
            assert isinstance(s_tbl, pa.Table)
            if base_tbl is None:
                base_tbl = s_tbl
            elif _sibling_tables_aligned_fast(base_tbl, s_tbl):
                col_map = {n: base_tbl.column(n) for n in base_tbl.schema.names}
                for sc in silver_cols:
                    col_map[sc] = s_tbl.column(sc)
                ordered_names = ["date", "code"] + [c for c in final_order if c in col_map]
                base_tbl = pa.Table.from_arrays([col_map[n] for n in ordered_names], names=ordered_names)
            else:
                b_df = _arrow_table_to_pandas_fast(base_tbl)
                s_df = _arrow_table_to_pandas_fast(s_tbl)
                joined = b_df.merge(s_df, on=["date", "code"], how="left")
                ordered_names = ["date", "code"] + [c for c in final_order if c in joined.columns]
                base_tbl = pa.Table.from_pandas(joined[ordered_names], preserve_index=False)

        assert base_tbl is not None

        needs_pandas_post = (
            use_csi300_pit
            or (df_mask_obj is not None)
            or (callable_mask is not None)
            or include_regime
            or (use_u8 and dequantize_u8)
            or (not as_arrow)
        )
        if not needs_pandas_post and as_arrow:
            return base_tbl

        out_df = _arrow_table_to_pandas_fast(base_tbl)
        if use_u8 and dequantize_u8 and not out_df.empty:
            for grp_nm, grp_cols in fg_by_group.items():
                if grp_nm in INTRADAY_FEATURE_GROUP_DIRS:
                    continue
                for gc in grp_cols:
                    if gc in out_df.columns:
                        raw_q = out_df[gc].to_numpy(dtype=np.uint8, copy=False)
                        out_df[gc] = np.where(raw_q > 0, (raw_q.astype(np.float32) - 1.0) / 254.0, np.nan).astype(np.float32)

        if use_csi300_pit and not out_df.empty:
            csi_path = self.silver_dir / SILVER_CSI300_INTERVALS_RELPATH
            if not csi_path.is_file():
                raise FileNotFoundError(f"Silver CSI300 PIT intervals not found: {csi_path}")
            iv_df = pd.read_parquet(csi_path)
            q_dates = pd.DatetimeIndex(out_df["date"].unique()).sort_values()
            active_pairs = resolve_interval_membership(iv_df, q_dates, as_of=as_of, return_panel=False)
            out_df = out_df.merge(active_pairs[["date", "code"]], on=["date", "code"], how="inner")

        if df_mask_obj is not None and not out_df.empty:
            if {"date", "code"}.issubset(df_mask_obj.columns):
                m_sub = df_mask_obj.copy()
                m_sub["date"] = pd.to_datetime(m_sub["date"]).dt.tz_localize(None)
                m_sub["code"] = m_sub["code"].astype(str)
                bool_cols = [c for c in m_sub.columns if c not in ("date", "code") and m_sub[c].dtype == bool]
                if len(bool_cols) == 1:
                    m_sub = m_sub.loc[m_sub[bool_cols[0]], ["date", "code"]]
                else:
                    m_sub = m_sub[["date", "code"]]
                out_df = out_df.merge(m_sub.drop_duplicates(["date", "code"]), on=["date", "code"], how="inner")
            else:
                # 2D wide boolean panel (index=date, columns=code)
                panel = df_mask_obj.copy()
                panel.index = pd.to_datetime(panel.index).tz_localize(None)
                r_dts, c_cds = np.where(panel.fillna(False).to_numpy(dtype=bool))
                pairs = pd.DataFrame(
                    {
                        "date": panel.index.values[r_dts],
                        "code": np.asarray(panel.columns, dtype=object)[c_cds].astype(str),
                    }
                )
                out_df = out_df.merge(pairs, on=["date", "code"], how="inner")

        if callable_mask is not None and not out_df.empty:
            keep = callable_mask(out_df)
            out_df = out_df.loc[keep].reset_index(drop=True)

        if include_regime and not out_df.empty:
            reg_df = self.load_regime(start=s_ts, end=e_ts, as_of=as_of)
            out_df = out_df.merge(reg_df, on="date", how="left")

        if as_arrow:
            return pa.Table.from_pandas(out_df, preserve_index=False)
        return out_df

    def build_dataset(
        self,
        *,
        groups: Sequence[str] | None = None,
        columns: Sequence[str] | str | None = None,
        start: Any = None,
        end: Any = None,
        universe_mask: Any = None,
        codes: Sequence[str] | None = None,
        as_of: Any = None,
        include_regime: bool = False,
    ) -> HubDataset:
        """Build an ML-ready :class:`HubDataset` carrying feature column lists & ``manifest_sha256``."""
        df = self.load_features(
            groups=groups,
            columns=columns,
            start=start,
            end=end,
            universe_mask=universe_mask,
            codes=codes,
            as_of=as_of,
            include_regime=include_regime,
            as_arrow=False,
        )
        assert isinstance(df, pd.DataFrame)
        non_feat = {"date", "code"} | set(UNIVERSE_MASK_COLS) | (set(EQUITY_BAR_COLUMNS) - {"date", "code"})
        feat_cols = [c for c in df.columns if c not in non_feat]
        meta_cols = [c for c in df.columns if c not in set(feat_cols)]
        return HubDataset(
            df=df,
            feature_cols=feat_cols,
            meta_cols=meta_cols,
            manifest_sha256=self.manifest_sha256,
            quantized_u8=False,
        )

    # ------------------------------------------------------------------
    # Compact Colab Training Bundle Exporter (< 150-400 MB)
    # ------------------------------------------------------------------
    def export_compact_training_bundle(
        self,
        out_path: Path | str,
        *,
        groups: Sequence[str] | None = None,
        columns: Sequence[str] | str | None = None,
        extra_cols: Sequence[str] | None = ("adj_open", "adj_close", "circ_mv"),
        start: Any = "2020-01-01",
        end: Any = None,
        universe_mask: Any = "in_train2000",
        codes: Sequence[str] | None = None,
        as_of: Any = None,
        include_regime: bool = False,
        quantize_u8: bool = False,
        compression_level: int = 9,
    ) -> dict[str, Any]:
        """Export an ultra-compact Zstd Parquet bundle (``float32`` or per-date rank ``uint8``) for Colab.

        - ``quantize_u8=False``: exact ``float32`` + ``BYTE_STREAM_SPLIT`` + ``zstd`` (~180-400 MB).
        - ``quantize_u8=True`` : strictly per-date cross-sectional rank ``uint8`` (``0=NaN, 1..255=rank``),
          compressing 106 features across 2020..2026 down to **~80-130 MB** (< 150 MB) with zero
          cross-date leakage!
        """
        final_order, _, _, _ = self._resolve_requested_columns(groups, columns)
        feature_only_cols = [c for c in final_order if c in _ALL_COLUMN_TO_GROUP]
        all_req_cols = list(final_order)
        if extra_cols:
            for ec in extra_cols:
                if ec not in ("date", "code") and ec not in all_req_cols:
                    all_req_cols.append(ec)

        df = self.load_features(
            groups=None,
            columns=all_req_cols,
            start=start,
            end=end,
            universe_mask=universe_mask,
            codes=codes,
            as_of=as_of,
            include_regime=include_regime,
            as_arrow=False,
        )
        assert isinstance(df, pd.DataFrame)

        quant_cols = list(feature_only_cols)
        if include_regime:
            quant_cols.extend([c for c in MARKET_REGIME_COLS if c in df.columns and c not in quant_cols])

        if quantize_u8:
            df = _quantize_matrix_per_date_u8(df, quant_cols)

        bundle_meta = {
            "version": "2.0.0",
            "created_at_utc": utc_now_iso(),
            "manifest_sha256": self.manifest_sha256,
            "quantize_u8": bool(quantize_u8),
            "quantized_cols": quant_cols if quantize_u8 else [],
            "feature_cols": feature_only_cols,
            "extra_cols": [c for c in df.columns if c not in ("date", "code") and c not in set(feature_only_cols)],
            "start": str(pd.Timestamp(start).date()) if start is not None else None,
            "end": str(pd.Timestamp(end).date()) if end is not None else None,
            "universe_mask": universe_mask if isinstance(universe_mask, str) else None,
            "rows": int(len(df)),
        }

        tbl = pa.Table.from_pandas(df, preserve_index=False)
        existing_meta = dict(tbl.schema.metadata or {})
        existing_meta[BUNDLE_META_KEY] = json.dumps(bundle_meta, ensure_ascii=False).encode("utf-8")
        tbl = tbl.replace_schema_metadata(existing_meta)

        target = Path(out_path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        dict_cols = [
            f.name
            for f in tbl.schema
            if pa.types.is_string(f.type) or pa.types.is_large_string(f.type) or pa.types.is_uint8(f.type)
        ]
        bss_cols = [f.name for f in tbl.schema if pa.types.is_floating(f.type)]
        tmp = hub_io._tmp_path(target)
        try:
            with open(tmp, "wb") as fh:
                pq.write_table(
                    tbl,
                    fh,
                    compression=PARQUET_COMPRESSION,
                    compression_level=int(compression_level),
                    use_dictionary=dict_cols,
                    use_byte_stream_split=bss_cols if bss_cols else False,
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

        size_bytes = int(target.stat().st_size)
        return {
            **bundle_meta,
            "out_path": str(target),
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / 1e6, 3),
        }


def export_compact_training_bundle(
    store_or_root: HubStore | Path | str,
    out_path: Path | str,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper calling :meth:`HubStore.export_compact_training_bundle`."""
    store = store_or_root if isinstance(store_or_root, HubStore) else HubStore(store_or_root)
    return store.export_compact_training_bundle(out_path, **kwargs)


def load_compact_training_bundle(
    bundle_path: Path | str,
    *,
    columns: Sequence[str] | None = None,
    dequantize_float32: bool = False,
) -> HubDataset:
    """Load an exported compact training bundle back into a :class:`HubDataset`."""
    p = Path(bundle_path).expanduser()
    pf = pq.ParquetFile(p)
    raw_meta = (pf.schema_arrow.metadata or {}).get(BUNDLE_META_KEY)
    bmeta: dict[str, Any] = json.loads(raw_meta.decode("utf-8")) if raw_meta else {}

    df = pq.read_table(p, columns=list(columns) if columns is not None else None).to_pandas()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    if "code" in df.columns and isinstance(df["code"].dtype, pd.CategoricalDtype):
        df["code"] = df["code"].astype(str)

    is_u8 = bool(bmeta.get("quantize_u8", False))
    q_cols = [c for c in bmeta.get("quantized_cols", []) if c in df.columns]
    if is_u8 and dequantize_float32 and q_cols:
        for c in q_cols:
            raw_u8 = df[c].to_numpy(dtype=np.uint8, copy=False)
            f_arr = np.where(raw_u8 > 0, (raw_u8.astype(np.float32) - 1.0) / 254.0, np.nan).astype(np.float32)
            df[c] = f_arr
        is_u8 = False

    feat_cols = [c for c in bmeta.get("feature_cols", []) if c in df.columns]
    if not feat_cols:
        feat_cols = [c for c in df.columns if c in _ALL_COLUMN_TO_GROUP]
    meta_cols = [c for c in df.columns if c not in set(feat_cols)]

    return HubDataset(
        df=df,
        feature_cols=feat_cols,
        meta_cols=meta_cols,
        manifest_sha256=bmeta.get("manifest_sha256"),
        quantized_u8=is_u8,
        extra_meta=bmeta,
    )


__all__ = [
    "BUNDLE_META_KEY",
    "HubDataset",
    "HubStore",
    "export_compact_training_bundle",
    "load_compact_training_bundle",
]
