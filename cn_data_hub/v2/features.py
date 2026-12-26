"""Phase 2: Gold Central Feature Store & Stream-Batch Isomorphic Feature Engine (``cn_data_hub.v2.features``).

Single source-of-truth vectorized feature engine powering BOTH:
  - ``build_all_features(silver_dir, out_dir, ...)`` — full 2019..2026 historical cold/hot shard build
  - ``update_daily_features(silver_dir, out_dir, target_date, lookback_days=140, ...)`` — <3s daily
    sliding-window incremental update appending/upserting into ``year=YYYY_ytd.parquet``.

Hard guarantees:
  - **Zero ``import qlib``** runtime dependency; pure ``numpy`` + ``pandas`` + ``pyarrow`` C++ Zstd(6).
  - **macOS OpenMP safety**: ``KMP_DUPLICATE_LIB_OK=TRUE`` and ``OMP_NUM_THREADS=1`` enforced on load.
  - **Zero Training-Serving Skew**: identical ``_compute_feature_window`` code path powers full batch
    materialization and daily 140-trading-day incremental updates (``max_abs_diff < 1e-6``).
  - **Strict Bitemporal PIT Causality**: ``first_notice_ts < trade_date`` enforced via right-sided
    ``searchsorted`` on trading calendar; restatements only become visible strictly after their own
    ``first_notice_ts`` while preserving original disclosures on earlier dates.
  - **Truncation Invariance**: feature values on ``<= T`` have ``0.0`` diff when future data ``> T`` is removed.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from cn_data_hub import io as hub_io
from .bitemporal import statutory_pit_deadline
from .contract import (
    DATE_ARROW_TYPE,
    DEFAULT_FEATURES_DIR,
    DEFAULT_HOT_YEAR,
    default_hot_year,
    read_year_shards_dedup_arrow,
    DEFAULT_HUB_ROOT,
    DEFAULT_SILVER_DIR,
    FEATURE_GROUP_DIRS,
    HubManifest,
    MARKET_REGIME_RELPATH,
    PARQUET_COMPRESSION,
    PARQUET_COMPRESSION_LEVEL,
    SILVER_ASHARE_INTERVALS_RELPATH,
    SILVER_DOMAIN_RELPATHS,
    SILVER_INDUSTRY_DICT_RELPATH,
    SILVER_PIT_YJBB_RELPATH,
    build_date_filter,
    compute_file_sha256,
    inspect_parquet_shard,
    list_shards_for_range,
    parse_shard_year,
    resolve_feature_group,
    shard_filename,
    utc_now_iso,
)

CHINEXT_REFORM_DATE = pd.Timestamp("2020-08-24")
FEATURES_META_FILENAME = "features_meta.json"
FEATURES_U8_META_FILENAME = "features_u8_meta.json"
DEFAULT_FEATURES_U8_DIR = DEFAULT_HUB_ROOT / "features_u8"
UNIVERSE_MASKS_DIRNAME = "universe_masks"

# ---------------------------------------------------------------------------
# Canonical 5 Modular Feature Group Column Definitions
# ---------------------------------------------------------------------------
FG_PRICE_VOL_COLS: tuple[str, ...] = (
    "roc_1",
    "roc_2",
    "roc_3",
    "roc_5",
    "roc_10",
    "roc_20",
    "roc_40",
    "roc_60",
    "roc_120",
    "mom_20_5",
    "mom_60_5",
    "mom_60_20",
    "mom_120_20",
    "vol_5",
    "vol_10",
    "vol_20",
    "vol_60",
    "vol_ratio_5_20",
    "vol_ratio_20_60",
    "ma_bias_5",
    "ma_bias_10",
    "ma_bias_20",
    "ma_bias_60",
    "max_dd_20",
    "max_dd_60",
    "pos_in_hl_5",
    "pos_in_hl_20",
    "pos_in_hl_60",
    "skew_20",
    "kurt_20",
    "pos_days_10",
    "pos_days_20",
)

MICROSTRUCTURE_26_COLS: tuple[str, ...] = (
    "overnight_ret_1d",
    "overnight_ret_5d",
    "overnight_ret_20d",
    "intraday_ret_1d",
    "intraday_ret_5d",
    "intraday_ret_20d",
    "overnight_minus_intraday_1d",
    "overnight_minus_intraday_5d",
    "overnight_minus_intraday_20d",
    "close_vs_vwap_1d",
    "close_vs_vwap_5d",
    "close_vs_vwap_20d",
    "vwap_vs_open_1d",
    "vwap_vs_open_5d",
    "vwap_vs_open_20d",
    "hl_range_1d",
    "hl_range_5d",
    "upper_shadow_1d",
    "lower_shadow_1d",
    "close_pos_in_range_5d",
    "close_pos_in_range_20d",
    "parkinson_vol_20d",
    "garman_klass_vol_20d",
    "up_down_vol_ratio_20d",
    "smart_money_daily_5d",
    "smart_money_daily_20d",
)

# Guarded raw_vwap + 26 microstructure dims
FG_MICRO_DAILY_COLS: tuple[str, ...] = ("raw_vwap",) + MICROSTRUCTURE_26_COLS

FG_LIQUIDITY_SIZE_COLS: tuple[str, ...] = (
    "log_mv",
    "log_price",
    "log_amt_5",
    "log_amt_20",
    "log_amt_60",
    "turn_1",
    "turn_5",
    "turn_20",
    "turn_60",
    "turn_std_20",
    "turn_cv_20",
    "turn_ratio_5_20",
    "turn_ratio_20_60",
    "amt_ratio_5_20",
    "illiq_5",
    "illiq_20",
    "vol_ret_corr_20",
    "amt_ret_corr_20",
)

FG_PIT_FUNDAMENTAL_COLS: tuple[str, ...] = (
    "pit_ep",
    "pit_bp",
    "pit_sp",
    "pit_roe_val",
    "pit_gross_margin",
    "pit_ocf_to_np",
    "pit_ocf_yield",
    "pit_rev_yoy",
    "pit_rev_qoq",
    "pit_np_yoy",
    "pit_np_qoq",
    "pit_roe_chg",
    "pit_np_accel",
    "pit_days_since_notice",
    "pit_pead_ret_5d",
    "pit_pead_active",
)

FG_SECTOR_REGIME_COLS: tuple[str, ...] = (
    "ind_rel_ret_1d",
    "ind_rel_ret_5d",
    "ind_rel_ret_20d",
    "ind_rel_ret_60d",
    "ind_mom_5d",
    "ind_mom_20d",
    "ind_mom_60d",
    "ind_rel_turn_20d",
    "ind_rel_bp",
    "ind_rel_roe",
    "beta_bot1000_20d",
    "idio_vol_20d",
    "mv_rel_ret_5d",
    "mv_rel_ret_20d",
)

MARKET_REGIME_COLS: tuple[str, ...] = (
    "bot400_ret_1d",
    "bot400_ret_5d",
    "bot400_ret_10d",
    "bot400_ret_20d",
    "bot400_ret_60d",
    "bot1000_ret_1d",
    "bot1000_ret_20d",
    "bot400_vol_10d",
    "bot400_vol_20d",
    "bot400_vol_60d",
    "bot400_dd_60d",
    "bot400_dd_120d",
    "bot400_vs_ma20",
    "bot400_vs_ma60",
    "bot400_vs_ma120",
    "bot400_vs_csi300_5d",
    "bot400_vs_csi300_20d",
    "bot400_vs_csi300_60d",
    "bot400_vs_csi1000_20d",
    "csi300_vs_ma60",
    "csi1000_vs_ma60",
    "gz2000_vs_ma60",
    "bot400_breadth_ma20",
    "bot400_breadth_ma60",
    "bot400_limdn_ratio",
    "bot400_limdn_ratio_5d",
    "bot1000_limdn_ratio",
    "bot400_limup_ratio",
    "bot400_turn_z60",
    "bot400_amt_share_z60",
    "bot400_cs_disp_20d",
    "bot400_illiq_z60",
)

UNIVERSE_MASK_COLS: tuple[str, ...] = (
    "board_id",
    "industry_id",
    "pit_fin_risk",
    "base_elig",
    "elig_safe",
    "mv_rank_base",
    "mv_rank_safe",
    "in_bot400",
    "in_bot800",
    "in_bot1500",
    "in_train2000",
)

FEATURE_GROUP_COLUMNS: dict[str, tuple[str, ...]] = {
    "fg_price_vol": FG_PRICE_VOL_COLS,
    "fg_micro_daily": FG_MICRO_DAILY_COLS,
    "fg_liquidity_size": FG_LIQUIDITY_SIZE_COLS,
    "fg_pit_fundamental": FG_PIT_FUNDAMENTAL_COLS,
    "fg_sector_regime": FG_SECTOR_REGIME_COLS,
}

# Exact 106 SmallCap V2 model features (excluding auxiliary raw_vwap)
MODEL_FEATURES_106: tuple[str, ...] = (
    FG_PRICE_VOL_COLS
    + MICROSTRUCTURE_26_COLS
    + FG_LIQUIDITY_SIZE_COLS
    + FG_PIT_FUNDAMENTAL_COLS
    + FG_SECTOR_REGIME_COLS
)

LEGACY_BASE42_FEATURES: tuple[str, ...] = (
    "roc_1",
    "roc_2",
    "roc_3",
    "roc_5",
    "roc_10",
    "roc_20",
    "roc_40",
    "roc_60",
    "vol_5",
    "vol_10",
    "vol_20",
    "vol_60",
    "ma_bias_5",
    "ma_bias_10",
    "ma_bias_20",
    "ma_bias_60",
    "max_dd_20",
    "max_dd_60",
    "pos_in_hl_5",
    "pos_in_hl_20",
    "pos_in_hl_60",
    "skew_20",
    "pos_days_20",
    "intraday_ret_1d",
    "hl_range_1d",
    "upper_shadow_1d",
    "lower_shadow_1d",
    "log_mv",
    "log_price",
    "log_amt_20",
    "turn_1",
    "turn_5",
    "turn_20",
    "turn_60",
    "turn_ratio_5_20",
    "amt_ratio_5_20",
    "illiq_5",
    "illiq_20",
    "vol_ret_corr_20",
    "pit_roe_val",
    "pit_sp",
    "pit_bp",
)

ALL_STOCK_FEATURE_COLS: tuple[str, ...] = (
    FG_PRICE_VOL_COLS
    + FG_MICRO_DAILY_COLS
    + FG_LIQUIDITY_SIZE_COLS
    + FG_PIT_FUNDAMENTAL_COLS
    + FG_SECTOR_REGIME_COLS
)

COLUMN_TO_GROUP: dict[str, str] = {
    col: grp for grp, cols in FEATURE_GROUP_COLUMNS.items() for col in cols
}

# Discrete / low-cardinality float32 columns that benefit strongly from Parquet dictionary encoding
_LOW_CARDINALITY_FLOAT_COLS: frozenset[str] = frozenset(
    {
        "pos_days_10",
        "pos_days_20",
        "pit_roe_val",
        "pit_gross_margin",
        "pit_ocf_to_np",
        "pit_rev_yoy",
        "pit_rev_qoq",
        "pit_np_yoy",
        "pit_np_qoq",
        "pit_roe_chg",
        "pit_np_accel",
        "pit_days_since_notice",
        "pit_pead_active",
        "ind_mom_5d",
        "ind_mom_20d",
        "ind_mom_60d",
    }
)


# ---------------------------------------------------------------------------
# Schemas & Atomic Lossless Zstd-6 Parquet Writer
# ---------------------------------------------------------------------------
def feature_group_schema(group_name: str) -> pa.Schema:
    """Return canonical PyArrow schema ``(date, code, *float32_cols)`` for a feature group."""
    canon = resolve_feature_group(group_name)
    fields = [pa.field("date", DATE_ARROW_TYPE), pa.field("code", pa.string())]
    for col in FEATURE_GROUP_COLUMNS[canon]:
        fields.append(pa.field(col, pa.float32()))
    return pa.schema(fields)


UNIVERSE_MASK_SCHEMA = pa.schema(
    [
        pa.field("date", DATE_ARROW_TYPE),
        pa.field("code", pa.string()),
        pa.field("board_id", pa.int8()),
        pa.field("industry_id", pa.int16()),
        pa.field("pit_fin_risk", pa.bool_()),
        pa.field("base_elig", pa.bool_()),
        pa.field("elig_safe", pa.bool_()),
        pa.field("mv_rank_base", pa.int32()),
        pa.field("mv_rank_safe", pa.int32()),
        pa.field("in_bot400", pa.bool_()),
        pa.field("in_bot800", pa.bool_()),
        pa.field("in_bot1500", pa.bool_()),
        pa.field("in_train2000", pa.bool_()),
    ]
)

MARKET_REGIME_SCHEMA = pa.schema(
    [pa.field("date", DATE_ARROW_TYPE)]
    + [pa.field(col, pa.float32()) for col in MARKET_REGIME_COLS]
)


def write_feature_shard_atomic(
    table: pa.Table | pd.DataFrame,
    path: Path | str,
    *,
    schema: pa.Schema | None = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
) -> Path:
    """Atomically write a lossless Zstd-6 Parquet shard using dictionary + BYTE_STREAM_SPLIT."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(table, pd.DataFrame):
        tbl = pa.Table.from_pandas(table, schema=schema, preserve_index=False)
    elif isinstance(table, pa.Table):
        tbl = table.cast(schema) if (schema is not None and table.schema != schema) else table
    else:
        raise TypeError(f"Expected pyarrow.Table or pandas.DataFrame, got {type(table)!r}")

    dict_cols: list[str] = []
    bss_cols: list[str] = []
    for field in tbl.schema:
        if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
            dict_cols.append(field.name)
        elif pa.types.is_floating(field.type):
            if field.name in _LOW_CARDINALITY_FLOAT_COLS:
                dict_cols.append(field.name)
            else:
                bss_cols.append(field.name)

    tmp = hub_io._tmp_path(target)
    try:
        with open(tmp, "wb") as fh:
            pq.write_table(
                tbl,
                fh,
                compression=compression,
                compression_level=compression_level,
                use_dictionary=dict_cols,
                use_byte_stream_split=(bss_cols if (bss_cols and int(compression_level) >= 3) else False),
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
# Board, Price, VWAP & Open-Limit Helpers
# ---------------------------------------------------------------------------
def code_to_board_id(code: str) -> int:
    """Encode A-share board: 0=Main (SH60/SZ00), 1=ChiNext (SZ30), 2=STAR (SH68), 3=BSE (BJ)."""
    c = str(code).strip().upper()
    if c.startswith(("SH60", "SZ00")):
        return 0
    if c.startswith("SZ30"):
        return 1
    if c.startswith("SH68"):
        return 2
    if c.startswith("BJ"):
        return 3
    return 0


def compute_adj_open(
    raw_open: pd.DataFrame,
    raw_close: pd.DataFrame,
    adj_close: pd.DataFrame,
) -> pd.DataFrame:
    """Compute split/dividend adjusted open: ``raw_open * (adj_close / raw_close)``."""
    valid = (raw_open > 0) & (raw_close > 0) & (adj_close > 0)
    adj_factor = (adj_close / raw_close.where(raw_close > 0)).replace([np.inf, -np.inf], np.nan)
    adj_open = (raw_open * adj_factor).where(valid).replace([np.inf, -np.inf], np.nan)
    return adj_open.astype("float32")


def compute_clean_raw_vwap(
    amount_yuan: pd.DataFrame,
    vol_shares: pd.DataFrame,
    raw_close: pd.DataFrame,
    min_ratio: float = 0.75,
    max_ratio: float = 1.25,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute guarded ``raw_vwap = amount_yuan / vol_shares`` clamped to ``[0.75, 1.25] * raw_close``."""
    raw_vwap_unfiltered = (
        amount_yuan.where(amount_yuan > 0) / vol_shares.where(vol_shares > 0)
    ).replace([np.inf, -np.inf], np.nan)
    ratio = (raw_vwap_unfiltered / raw_close.where(raw_close > 0)).replace([np.inf, -np.inf], np.nan)
    in_bounds = (ratio >= min_ratio) & (ratio <= max_ratio)
    finite_mask = np.isfinite(ratio.values)
    n_finite = int(finite_mask.sum())
    n_outliers = int((finite_mask & (~in_bounds.values)).sum())
    clean_vwap = raw_vwap_unfiltered.where(in_bounds).astype("float32")
    clean_ratio = ratio.where(in_bounds).values
    clean_ratio_fin = clean_ratio[np.isfinite(clean_ratio)]
    stats = {
        "total_finite_cells": n_finite,
        "outliers_masked": n_outliers,
        "outlier_rate_pct": round((n_outliers / max(n_finite, 1)) * 100.0, 5),
        "clean_ratio_min": round(float(np.min(clean_ratio_fin)), 5) if len(clean_ratio_fin) else None,
        "clean_ratio_median": round(float(np.median(clean_ratio_fin)), 5) if len(clean_ratio_fin) else None,
        "clean_ratio_max": round(float(np.max(clean_ratio_fin)), 5) if len(clean_ratio_fin) else None,
    }
    return clean_vwap, stats


def compute_board_limit_pct(
    cal: pd.DatetimeIndex,
    codes: Sequence[str],
    is_st: pd.DataFrame,
) -> pd.DataFrame:
    """Exact A-share board-aware daily price limit ratio (Main 10%/5% ST, ChiNext 10%->20%, STAR 20%, BSE 30%)."""
    code_list = list(codes)
    lim_pct = pd.DataFrame(0.10, index=cal, columns=code_list, dtype="float32")
    star_cols = [c for c in code_list if c.startswith("SH68")]
    chinext_cols = [c for c in code_list if c.startswith("SZ30")]
    bse_cols = [c for c in code_list if c.startswith("BJ")]
    main_cols = [c for c in code_list if c.startswith(("SH60", "SZ00"))]

    if star_cols:
        lim_pct[star_cols] = np.float32(0.20)
    if bse_cols:
        lim_pct[bse_cols] = np.float32(0.30)
    if chinext_cols:
        lim_pct.loc[cal >= CHINEXT_REFORM_DATE, chinext_cols] = np.float32(0.20)
    if main_cols:
        main_st = is_st[main_cols].reindex(index=cal).fillna(False).astype(bool)
        lim_pct[main_cols] = lim_pct[main_cols].where(~main_st, np.float32(0.05))
    return lim_pct


def compute_close_limit_masks(
    raw_close: pd.DataFrame,
    adj_close: pd.DataFrame,
    amount_yuan: pd.DataFrame,
    lim_pct: pd.DataFrame,
    tol: float = 0.002,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fallback board-aware close limit-up/limit-down masks when Silver shards omit them."""
    prev_rc = raw_close.ffill().shift(1)
    prev_ac = adj_close.ffill().shift(1)
    adj_factor = (adj_close / raw_close.where(raw_close > 0)).replace([np.inf, -np.inf], np.nan)
    prev_af = adj_factor.ffill().shift(1)
    is_corp = ((adj_factor / prev_af.where(prev_af > 0) - 1.0).abs() >= 0.005).fillna(False)

    trad = (amount_yuan > 0) & (raw_close > 0) & (prev_rc > 0)
    up_raw = raw_close >= prev_rc * (1.0 + lim_pct - tol)
    dn_raw = raw_close <= prev_rc * (1.0 - lim_pct + tol)
    up_adj = (adj_close > 0) & (prev_ac > 0) & (adj_close >= prev_ac * (1.0 + lim_pct - tol))
    dn_adj = (adj_close > 0) & (prev_ac > 0) & (adj_close <= prev_ac * (1.0 - lim_pct + tol))
    lim_up = (trad & up_raw.where(~is_corp, up_adj)).fillna(False).astype(bool)
    lim_dn = (trad & dn_raw.where(~is_corp, dn_adj)).fillna(False).astype(bool)
    return lim_up, lim_dn


# ---------------------------------------------------------------------------
# Exact Bitemporal PIT Fundamental & Causal Industry Engine
# ---------------------------------------------------------------------------
def _annualize_mult(mmdd: str) -> float:
    return {"0331": 4.0, "0630": 2.0, "0930": 4.0 / 3.0, "1231": 1.0}[mmdd]


def _extract_list_dates(listed_days: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """Infer each stock's listing date from ``listed_days`` panel (first bar where ``listed_days > 0``)."""
    cal = listed_days.index
    vals = listed_days.values
    list_dates: dict[str, pd.Timestamp] = {}
    for j, code in enumerate(listed_days.columns):
        pos = np.where(vals[:, j] > 0)[0]
        if len(pos) > 0:
            i0 = int(pos[0])
            list_dates[str(code)] = cal[i0] - pd.Timedelta(days=int(vals[i0, j]))
    return list_dates


def _clean_f32_df(df: pd.DataFrame) -> pd.DataFrame:
    """Fast C-level replacement for ``df.replace([np.inf, -np.inf], np.nan).astype('float32')``."""
    arr = df.to_numpy(dtype=np.float32, copy=True)
    arr[~np.isfinite(arr)] = np.nan
    return pd.DataFrame(arr, index=df.index, columns=df.columns, copy=False)


def _normalize_pit_filings_arrays(
    pit_ledger_df: pd.DataFrame,
    code_to_idx: Mapping[str, int],
    list_dates: Mapping[str, pd.Timestamp] | None,
    ind_name_to_id_override: Mapping[str, int] | None,
) -> tuple[dict[str, np.ndarray] | None, dict[str, int], int]:
    """Convert ``pit_ledger_df`` into sorted C-contiguous NumPy arrays in ~20ms (zero inner pandas groupby)."""
    if pit_ledger_df is None or pit_ledger_df.empty:
        ind_map = {str(k): int(v) for k, v in ind_name_to_id_override.items()} if ind_name_to_id_override else {}
        return None, ind_map, 0

    raw_codes = pit_ledger_df["code"].astype(str).to_numpy()
    c_idx_raw = np.fromiter((code_to_idx.get(c, -1) for c in raw_codes), dtype=np.int32, count=len(raw_codes))
    keep = c_idx_raw >= 0
    if not np.any(keep):
        ind_map = {str(k): int(v) for k, v in ind_name_to_id_override.items()} if ind_name_to_id_override else {}
        return None, ind_map, 0

    sub = pit_ledger_df.iloc[np.flatnonzero(keep)]
    c_idx = c_idx_raw[keep]

    know_col = next(
        (c for c in ("first_notice_ts_safe", "first_notice_ts", "LatestNotice", "notice_date") if c in sub.columns),
        None,
    )
    if know_col is None:
        raise KeyError("pit_ledger_df missing required knowledge timestamp column")
    nd_ser = pd.to_datetime(sub[know_col], errors="coerce").dt.tz_localize(None)
    if "report_date" in sub.columns:
        rd_ser = pd.to_datetime(sub["report_date"], errors="coerce").dt.tz_localize(None)
    else:
        q_str = sub["quarter"].astype(str)
        rd_ser = pd.to_datetime(
            q_str.str.slice(0, 4) + "-" + q_str.str.slice(4, 6) + "-" + q_str.str.slice(6, 8),
            errors="coerce",
        )

    valid_dt = rd_ser.notna()
    if not bool(valid_dt.all()):
        vmask = valid_dt.to_numpy(dtype=bool)
        sub = sub.iloc[np.flatnonzero(vmask)]
        c_idx = c_idx[vmask]
        nd_ser = nd_ser.iloc[np.flatnonzero(vmask)]
        rd_ser = rd_ser.iloc[np.flatnonzero(vmask)]

    if len(sub) == 0:
        ind_map = {str(k): int(v) for k, v in ind_name_to_id_override.items()} if ind_name_to_id_override else {}
        return None, ind_map, 0

    nd_ns = nd_ser.to_numpy(dtype="datetime64[ns]").copy()
    rd_ns = rd_ser.to_numpy(dtype="datetime64[ns]")

    bad_nd = np.isnat(nd_ns) | (nd_ns <= rd_ns)
    if np.any(bad_nd):
        bad_idx = np.flatnonzero(bad_nd)
        for bi in bad_idx:
            nd_ns[bi] = statutory_pit_deadline(pd.Timestamp(rd_ns[bi])).to_datetime64()

    if list_dates:
        n_c_max = int(c_idx.max()) + 1
        l_by_cidx = np.full(n_c_max, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        for c_str, ts_val in list_dates.items():
            ci = code_to_idx.get(c_str, -1)
            if 0 <= ci < n_c_max:
                l_by_cidx[ci] = ts_val.to_datetime64()
        l_ns = l_by_cidx[c_idx]
        pre_ipo = (~np.isnat(l_ns)) & (nd_ns < l_ns)
        if np.any(pre_ipo):
            nd_ns[pre_ipo] = l_ns[pre_ipo]

    if "revision_seq" in sub.columns:
        rs_s = sub["revision_seq"]
        if pd.api.types.is_numeric_dtype(rs_s.dtype):
            rev_seq = rs_s.fillna(0).to_numpy(dtype=np.int16)
        else:
            rev_seq = pd.to_numeric(rs_s, errors="coerce").fillna(0).to_numpy(dtype=np.int16)
    else:
        rev_seq = np.zeros(len(sub), dtype=np.int16)

    if "industry_id" in sub.columns and ind_name_to_id_override:
        ind_name_to_id = {str(k): int(v) for k, v in ind_name_to_id_override.items()}
        ind_id_col = pd.to_numeric(sub["industry_id"], errors="coerce").fillna(-1).to_numpy(dtype=np.int16)
    else:
        if ind_name_to_id_override:
            ind_name_to_id = {str(k): int(v) for k, v in ind_name_to_id_override.items()}
        else:
            raw_inds = sub["industry"].dropna().unique().tolist() if "industry" in sub.columns else []
            valid_inds = sorted(
                {
                    str(x).strip()
                    for x in raw_inds
                    if str(x).strip() and str(x).strip().lower() not in ("nan", "none")
                }
            )
            ind_name_to_id = {nm: i for i, nm in enumerate(valid_inds)}

        if "industry" in sub.columns:
            ind_vals = sub["industry"].to_numpy(dtype=object)
            ind_id_col = np.fromiter(
                (
                    ind_name_to_id.get(str(v).strip(), -1) if (v is not None and not pd.isna(v)) else -1
                    for v in ind_vals
                ),
                dtype=np.int16,
                count=len(ind_vals),
            )
        else:
            ind_id_col = np.full(len(sub), -1, dtype=np.int16)

    # Single global stable sort by (c_idx, nd_ns, rd_ns, rev_seq)
    order = np.lexsort((rev_seq, rd_ns.view(np.int64), nd_ns.view(np.int64), c_idx))
    c_idx_s = c_idx[order]
    nd_ns_s = nd_ns[order]
    rd_ns_s = rd_ns[order]
    ind_id_s = ind_id_col[order]

    rd_dt_idx = pd.DatetimeIndex(rd_ns_s)
    rd_yr_s = rd_dt_idx.year.to_numpy(dtype=np.int32)
    rd_mo_s = rd_dt_idx.month.to_numpy(dtype=np.int32)
    # 3->0, 6->1, 9->2, 12->3
    qtype_s = (rd_mo_s // 3 - 1).astype(np.int8)

    def _num(col_name: str, scale: float = 1.0) -> np.ndarray:
        if col_name not in sub.columns:
            return np.full(len(sub), np.nan, dtype=np.float64)
        col_s = sub[col_name]
        if pd.api.types.is_numeric_dtype(col_s.dtype):
            arr = col_s.to_numpy(dtype=np.float64, copy=False)[order]
        else:
            arr = pd.to_numeric(col_s, errors="coerce").to_numpy(dtype=np.float64)[order]
        if scale != 1.0:
            arr = arr * scale
        return arr

    arrays = {
        "c_idx": c_idx_s,
        "nd_ns": nd_ns_s,
        "rd_ns": rd_ns_s,
        "rd_yr": rd_yr_s,
        "qtype": qtype_s,
        "rd_key": (rd_yr_s * 4 + qtype_s.astype(np.int32)),
        "ind_id": ind_id_s,
        "eps": _num("eps"),
        "rev": _num("rev"),
        "rev_yoy": _num("rev_yoy", 0.01),
        "rev_qoq": _num("rev_qoq", 0.01),
        "np": _num("np"),
        "np_yoy": _num("np_yoy", 0.01),
        "np_qoq": _num("np_qoq", 0.01),
        "bps": _num("bps"),
        "roe": _num("roe"),
        "ocf_ps": _num("ocf_ps"),
        "gross_margin": _num("gross_margin", 0.01),
    }
    return arrays, ind_name_to_id, int(len(c_idx_s))


def build_pit_fundamental_and_industry_panels(
    cal: pd.DatetimeIndex,
    codes: Sequence[str],
    pit_ledger_df: pd.DataFrame,
    raw_close: pd.DataFrame,
    adj_close: pd.DataFrame,
    circ_mv: pd.DataFrame,
    listed_days: pd.DataFrame,
    *,
    list_dates_override: Mapping[str, pd.Timestamp] | None = None,
    industry_dict_override: Mapping[str, int] | None = None,
    seed_static_industry: bool = True,
) -> tuple[
    dict[str, pd.DataFrame],
    pd.DataFrame,
    pd.DataFrame,
    dict[int, str],
    dict[str, Any],
]:
    """Construct all 16 strictly PIT fundamental features, ``exact_pit_fin_risk``, and causal ``industry_map``.

    Strictly enforces ``first_notice_ts < trade_date`` via ``np.searchsorted(cal_ns, notice_date, side='right')``
    with zero same-day leakage and full bitemporal restatement causality (~0.25s on 142k filings!).
    """
    code_list = list(codes)
    n_days, n_codes = len(cal), len(code_list)
    cal_ns = cal.values.astype("datetime64[ns]")
    code_to_idx = {c: j for j, c in enumerate(code_list)}
    adj_close_vals = adj_close.values

    list_dates = dict(_extract_list_dates(listed_days))
    if list_dates_override:
        for k, v in list_dates_override.items():
            if v is not None and not pd.isna(v):
                list_dates[str(k)] = pd.Timestamp(v).tz_localize(None)

    arrs, ind_name_to_id, total_filings = _normalize_pit_filings_arrays(
        pit_ledger_df,
        code_to_idx,
        list_dates=list_dates,
        ind_name_to_id_override=industry_dict_override,
    )
    ind_id_to_name = {i: nm for nm, i in ind_name_to_id.items()}

    ann_np_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    ann_rev_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    bps_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    roe_ttm_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    gm_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    ocf_to_np_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    ocf_ps_ttm_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    rev_yoy_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    rev_qoq_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    np_yoy_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    np_qoq_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    roe_chg_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    np_accel_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    dsa_arr = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    pead_ret_arr = np.zeros((n_days, n_codes), dtype=np.float32)
    pead_act_arr = np.zeros((n_days, n_codes), dtype=np.float32)

    ind_arr = np.full((n_days, n_codes), -1, dtype=np.int16)
    notice_arr = np.full((n_days, n_codes), np.datetime64("NaT"), dtype="datetime64[ns]")
    report_arr = np.full((n_days, n_codes), np.datetime64("NaT"), dtype="datetime64[ns]")

    if arrs is not None and n_days > 0:
        c_idx_all = arrs["c_idx"]
        nd_ns_all = arrs["nd_ns"]
        rd_ns_all = arrs["rd_ns"]
        rd_yr_all = arrs["rd_yr"]
        qtype_all = arrs["qtype"]
        rd_key_all = arrs["rd_key"]
        ind_id_all = arrs["ind_id"]
        eps_all = arrs["eps"]
        rev_all = arrs["rev"]
        rev_yoy_all = arrs["rev_yoy"]
        rev_qoq_all = arrs["rev_qoq"]
        np_all = arrs["np"]
        np_yoy_all = arrs["np_yoy"]
        np_qoq_all = arrs["np_qoq"]
        bps_all = arrs["bps"]
        roe_all = arrs["roe"]
        ocf_ps_all = arrs["ocf_ps"]
        gm_all = arrs["gross_margin"]

        # Vectorized strict right-sided searchsorted across ALL 142k notice dates at once!
        start_pos_all = np.searchsorted(cal_ns, nd_ns_all, side="right")
        nd_i64_all = nd_ns_all.view(np.int64)
        q_mults = (4.0, 2.0, 4.0 / 3.0, 1.0)
        isfinite = np.isfinite

        code_splits = np.flatnonzero(c_idx_all[1:] != c_idx_all[:-1]) + 1
        code_starts = np.concatenate(([0], code_splits))
        code_ends = np.concatenate((code_splits, [len(c_idx_all)]))
        min_active_yr = int(cal[0].year) - 3

        for cs, ce in zip(code_starts, code_ends):
            j = int(c_idx_all[cs])
            cur_ind_id = -1
            seed_ind_id = -1
            if seed_static_industry:
                # Strictly causal truncation-invariant seed: ONLY pre-window filings (start_pos == 0,
                # i.e. notice_date < cal[0]) may seed [:first_s_pos]. NEVER pull an in-window future
                # filing (0 < start_pos < n_days) backward into earlier dates!
                for k_i in range(cs, ce):
                    if int(start_pos_all[k_i]) > 0:
                        break
                    if ind_id_all[k_i] >= 0:
                        seed_ind_id = int(ind_id_all[k_i])
                        cur_ind_id = seed_ind_id

            avail_by_rk: dict[int, list[Any]] = {}
            active_rk = -1
            last_nd_ns = np.datetime64("NaT", "ns")
            has_last_nd = False
            prev_active_rk_for_pead = -1
            last_pead_start_pos = -1
            last_pead_p_pre = np.nan

            # Fast skip of ancient pre-window filings while keeping latest industry & >= 3y of TTM history!
            pos_k = cs
            if start_pos_all[ce - 1] == 0 or rd_yr_all[cs] < min_active_yr:
                while pos_k < ce and start_pos_all[pos_k] == 0 and rd_yr_all[pos_k] < min_active_yr:
                    if ind_id_all[pos_k] >= 0:
                        cur_ind_id = int(ind_id_all[pos_k])
                    pos_k += 1
                if pos_k == ce and pos_k > cs:
                    # Keep at least the last 8 filings if a delinquent stock hasn't filed in 3+ years
                    pos_k = max(cs, ce - 8)
            pre_window_ind_id = cur_ind_id
            event_states: list[tuple[int, tuple[Any, ...]]] = []
            while pos_k < ce:
                cur_nd_i64 = nd_i64_all[pos_k]
                cur_nd_ns = nd_ns_all[pos_k]
                start_pos = int(start_pos_all[pos_k])
                end_k = pos_k + 1
                while end_k < ce and nd_i64_all[end_k] == cur_nd_i64:
                    end_k += 1

                ev_ind = cur_ind_id
                for r_i in range(pos_k, end_k):
                    rk = int(rd_key_all[r_i])
                    # Record layout: [0:rd_ns, 1:yr, 2:qt, 3:eps, 4:rev, 5:rev_yoy, 6:rev_qoq,
                    #                 7:np, 8:np_yoy, 9:np_qoq, 10:bps, 11:roe, 12:ocf_ps, 13:gm, 14:roe_ttm]
                    avail_by_rk[rk] = [
                        rd_ns_all[r_i],
                        int(rd_yr_all[r_i]),
                        int(qtype_all[r_i]),
                        float(eps_all[r_i]),
                        float(rev_all[r_i]),
                        float(rev_yoy_all[r_i]),
                        float(rev_qoq_all[r_i]),
                        float(np_all[r_i]),
                        float(np_yoy_all[r_i]),
                        float(np_qoq_all[r_i]),
                        float(bps_all[r_i]),
                        float(roe_all[r_i]),
                        float(ocf_ps_all[r_i]),
                        float(gm_all[r_i]),
                        np.nan,
                    ]
                    if rk >= active_rk:
                        active_rk = rk
                    if ind_id_all[r_i] >= 0:
                        ev_ind = int(ind_id_all[r_i])

                cur_ind_id = ev_ind
                pos_k = end_k
                if active_rk < 0 or start_pos >= n_days:
                    continue

                cur = avail_by_rk[active_rk]
                yr = cur[1]
                qt = cur[2]
                c_eps = cur[3]
                c_rev = cur[4]
                c_np = cur[7]
                c_np_yoy = cur[8]
                c_roe = cur[11]
                c_ocf = cur[12]

                if qt == 3:  # 1231
                    ann_np = c_np
                    ann_rev = c_rev
                    roe_ttm = c_roe / 100.0 if isfinite(c_roe) else np.nan
                    ocf_ps_ttm = c_ocf
                else:
                    mult = q_mults[qt]
                    prev_q4 = avail_by_rk.get((yr - 1) * 4 + 3)
                    prev_same = avail_by_rk.get((yr - 1) * 4 + qt)
                    has_pair = prev_q4 is not None and prev_same is not None

                    if has_pair and isfinite(c_np) and isfinite(prev_q4[7]) and isfinite(prev_same[7]):
                        ann_np = c_np + prev_q4[7] - prev_same[7]
                    else:
                        ann_np = c_np * mult if isfinite(c_np) else np.nan

                    if has_pair and isfinite(c_rev) and isfinite(prev_q4[4]) and isfinite(prev_same[4]):
                        ann_rev = c_rev + prev_q4[4] - prev_same[4]
                    else:
                        ann_rev = c_rev * mult if isfinite(c_rev) else np.nan

                    if has_pair and isfinite(c_roe) and isfinite(prev_q4[11]) and isfinite(prev_same[11]):
                        roe_ttm = (c_roe + prev_q4[11] - prev_same[11]) / 100.0
                    else:
                        roe_ttm = (c_roe * mult) / 100.0 if isfinite(c_roe) else np.nan

                    if has_pair and isfinite(c_ocf) and isfinite(prev_q4[12]) and isfinite(prev_same[12]):
                        ocf_ps_ttm = c_ocf + prev_q4[12] - prev_same[12]
                    else:
                        ocf_ps_ttm = c_ocf * mult if isfinite(c_ocf) else np.nan

                cur[14] = roe_ttm

                if isfinite(c_ocf) and isfinite(c_eps):
                    raw_ratio = c_ocf / max(abs(c_eps), 0.05)
                    ocf_to_np = -5.0 if raw_ratio < -5.0 else (5.0 if raw_ratio > 5.0 else raw_ratio)
                else:
                    ocf_to_np = np.nan

                prev_best_rk = -1
                for k_rk in avail_by_rk:
                    if prev_best_rk < k_rk < active_rk:
                        prev_best_rk = k_rk

                roe_chg = np.nan
                np_accel = np.nan
                if prev_best_rk >= 0:
                    prev_rep = avail_by_rk[prev_best_rk]
                    if isfinite(roe_ttm) and isfinite(prev_rep[14]):
                        roe_chg = roe_ttm - prev_rep[14]
                    if isfinite(c_np_yoy) and isfinite(prev_rep[8]):
                        np_accel = c_np_yoy - prev_rep[8]

                if active_rk != prev_active_rk_for_pead or not has_last_nd:
                    p_pre = np.nan
                    for back in range(1, 21):
                        t_idx = start_pos - back
                        if t_idx < 0:
                            break
                        val = adj_close_vals[t_idx, j]
                        if isfinite(val) and val > 0:
                            p_pre = float(val)
                            break
                    last_pead_start_pos = start_pos
                    last_pead_p_pre = p_pre
                    last_nd_ns = cur_nd_ns
                    has_last_nd = True
                    prev_active_rk_for_pead = active_rk

                st_tuple = (
                    cur[0],              # 0: rd_ns
                    last_nd_ns,          # 1: nd_ns
                    ann_np,              # 2
                    ann_rev,             # 3
                    cur[10],             # 4: bps
                    roe_ttm,             # 5
                    cur[13],             # 6: gm
                    ocf_to_np,           # 7
                    ocf_ps_ttm,          # 8
                    cur[5],              # 9: rev_yoy
                    cur[6],              # 10: rev_qoq
                    c_np_yoy,            # 11: np_yoy
                    cur[9],              # 12: np_qoq
                    roe_chg,             # 13
                    np_accel,            # 14
                    cur_ind_id,          # 15
                    last_pead_start_pos, # 16
                    last_pead_p_pre,     # 17
                )
                if event_states and event_states[-1][0] == start_pos:
                    event_states[-1] = (start_pos, st_tuple)
                else:
                    event_states.append((start_pos, st_tuple))

            n_ev = len(event_states)
            if n_ev > 0:
                first_s_pos = event_states[0][0]
                if first_s_pos > 0:
                    fill_pre_ind = pre_window_ind_id if pre_window_ind_id >= 0 else seed_ind_id
                    if fill_pre_ind >= 0:
                        ind_arr[:first_s_pos, j] = fill_pre_ind
            elif pre_window_ind_id >= 0:
                ind_arr[:, j] = pre_window_ind_id
            elif seed_ind_id >= 0:
                ind_arr[:, j] = seed_ind_id
            for idx_ev in range(n_ev):
                s_pos, st = event_states[idx_ev]
                e_pos = event_states[idx_ev + 1][0] if idx_ev + 1 < n_ev else n_days
                if s_pos >= e_pos:
                    continue

                ann_np_arr[s_pos:e_pos, j] = st[2]
                ann_rev_arr[s_pos:e_pos, j] = st[3]
                bps_arr[s_pos:e_pos, j] = st[4]
                roe_ttm_arr[s_pos:e_pos, j] = st[5]
                gm_arr[s_pos:e_pos, j] = st[6]
                ocf_to_np_arr[s_pos:e_pos, j] = st[7]
                ocf_ps_ttm_arr[s_pos:e_pos, j] = st[8]
                rev_yoy_arr[s_pos:e_pos, j] = st[9]
                rev_qoq_arr[s_pos:e_pos, j] = st[10]
                np_yoy_arr[s_pos:e_pos, j] = st[11]
                np_qoq_arr[s_pos:e_pos, j] = st[12]
                roe_chg_arr[s_pos:e_pos, j] = st[13]
                np_accel_arr[s_pos:e_pos, j] = st[14]
                if st[15] >= 0:
                    ind_arr[s_pos:e_pos, j] = st[15]

                rd64 = st[0]
                nd64 = st[1]
                notice_arr[s_pos:e_pos, j] = nd64
                report_arr[s_pos:e_pos, j] = rd64

                dsa = ((cal_ns[s_pos:e_pos] - nd64) / np.timedelta64(1, "D")).astype(np.float32)
                dsa_arr[s_pos:e_pos, j] = dsa
                pead_act_arr[s_pos:e_pos, j] = ((dsa >= 1.0) & (dsa <= 20.0)).astype(np.float32)

                p_pre = st[17]
                if isfinite(p_pre) and p_pre > 0:
                    t_first = st[16]
                    t_indices = np.arange(s_pos, e_pos)
                    active40 = (dsa >= 1.0) & (dsa <= 40.0)
                    if np.any(active40):
                        t_end = np.minimum(t_indices[active40], min(t_first + 4, n_days - 1))
                        p_end = adj_close_vals[t_end, j]
                        nan_pe = ~np.isfinite(p_end) | (p_end <= 0)
                        if np.any(nan_pe):
                            p_end = p_end.copy()
                            for k_nan in np.where(nan_pe)[0]:
                                te_k = int(t_end[k_nan])
                                for back_t in range(te_k - 1, max(t_first - 1, -1), -1):
                                    v_b = adj_close_vals[back_t, j]
                                    if isfinite(v_b) and v_b > 0:
                                        p_end[k_nan] = v_b
                                        break
                        pead_vals = np.where(
                            np.isfinite(p_end) & (p_end > 0),
                            np.clip(p_end / p_pre - 1.0, -0.8, 3.0),
                            0.0,
                        ).astype(np.float32)
                        pead_ret_arr[t_indices[active40], j] = pead_vals

    # Hard physical PIT anti-leakage assertion: NOTICE_DATE < trade_date 100.00%
    populated_mask = ~np.isnat(notice_arr)
    same_or_future_leaks = int(np.sum(populated_mask & (notice_arr >= cal_ns[:, None]))) if n_days > 0 else 0
    if same_or_future_leaks != 0:
        raise AssertionError(f"CRITICAL PIT VIOLATION: {same_or_future_leaks} cells have NOTICE_DATE >= trade_date!")

    rep_after_notice = (
        int(np.sum(populated_mask & (~np.isnat(report_arr)) & (report_arr > notice_arr))) if n_days > 0 else 0
    )
    if rep_after_notice != 0:
        raise AssertionError(f"CRITICAL PIT VIOLATION: {rep_after_notice} cells have REPORT_DATE > NOTICE_DATE!")

    def _df(arr: np.ndarray, lo: float | None = None, hi: float | None = None) -> pd.DataFrame:
        out = np.clip(arr, lo, hi) if (lo is not None or hi is not None) else arr
        return pd.DataFrame(out, index=cal, columns=code_list, dtype="float32")

    ann_np_df = _df(ann_np_arr)
    ann_rev_df = _df(ann_rev_arr)
    bps_df = _df(bps_arr)
    ocf_ps_ttm_df = _df(ocf_ps_ttm_arr)

    mv_pos = circ_mv.where(circ_mv > 0)
    rc_pos = raw_close.where(raw_close > 0)

    pit_feats: dict[str, pd.DataFrame] = {
        "pit_ep": _clean_f32_df(ann_np_df / mv_pos).clip(-5.0, 5.0),
        "pit_bp": _clean_f32_df(bps_df / rc_pos).clip(-5.0, 10.0),
        "pit_sp": _clean_f32_df(ann_rev_df / mv_pos).clip(0.0, 50.0),
        "pit_roe_val": _df(roe_ttm_arr, -2.0, 2.0),
        "pit_gross_margin": _df(gm_arr, -1.0, 1.5),
        "pit_ocf_to_np": _df(ocf_to_np_arr, -5.0, 5.0),
        "pit_ocf_yield": _clean_f32_df(ocf_ps_ttm_df / rc_pos).clip(-5.0, 5.0),
        "pit_rev_yoy": _df(rev_yoy_arr, -10.0, 20.0),
        "pit_rev_qoq": _df(rev_qoq_arr, -10.0, 20.0),
        "pit_np_yoy": _df(np_yoy_arr, -10.0, 20.0),
        "pit_np_qoq": _df(np_qoq_arr, -10.0, 20.0),
        "pit_roe_chg": _df(roe_chg_arr, -2.0, 2.0),
        "pit_np_accel": _df(np_accel_arr, -20.0, 20.0),
        "pit_days_since_notice": pd.DataFrame(
            np.where(np.isfinite(dsa_arr), np.log(np.clip(dsa_arr, 1.0, 180.0)), np.nan),
            index=cal,
            columns=code_list,
            dtype="float32",
        ),
        "pit_pead_ret_5d": _df(pead_ret_arr, -0.8, 3.0),
        "pit_pead_active": _df(pead_act_arr, 0.0, 1.0),
    }

    exact_pit_fin_risk = ((bps_df <= 0.0) | ((ann_np_df < 0.0) & (ann_rev_df < 3e8))).fillna(False).astype(bool)
    industry_map = pd.DataFrame(ind_arr, index=cal, columns=code_list, dtype="int16")

    audit_info = {
        "total_filings": total_filings,
        "populated_pit_cells": int(populated_mask.sum()),
        "same_day_or_future_notice_leaks": same_or_future_leaks,
        "report_after_notice_violations": rep_after_notice,
        "unique_industries": len(ind_id_to_name),
        "exact_pit_fin_risk_rate_pct": round(float(exact_pit_fin_risk.values.mean() * 100.0), 3) if n_days else 0.0,
    }
    return pit_feats, exact_pit_fin_risk, industry_map, ind_id_to_name, audit_info


# ---------------------------------------------------------------------------
# Vectorized Feature Group Builders (Strictly Causal <= T)
# ---------------------------------------------------------------------------
def _fast_rolling_stats_2d(
    df: pd.DataFrame,
    windows_mp: Sequence[tuple[int, int]],
    *,
    mode: str = "mean",
    also_std_windows: Sequence[tuple[int, int]] = (),
    out_dtype: Any = np.float32,
) -> tuple[dict[int, pd.DataFrame], dict[int, pd.DataFrame]]:
    """Strictly causal 2D vectorized ``cumsum`` rolling sum/mean (+ optional sample std)."""
    arr = df.to_numpy(dtype=np.float64, copy=False)
    t_len, n_cols = arr.shape
    valid = np.isfinite(arr)
    x0 = np.where(valid, arr, 0.0)

    cs_cnt = np.empty((t_len + 1, n_cols), dtype=np.int32)
    cs_cnt[0] = 0
    np.cumsum(valid, axis=0, dtype=np.int32, out=cs_cnt[1:])

    cs_x = np.empty((t_len + 1, n_cols), dtype=np.float64)
    cs_x[0] = 0.0
    np.cumsum(x0, axis=0, out=cs_x[1:])

    cs_xx: np.ndarray | None = None
    if also_std_windows:
        cs_xx = np.empty((t_len + 1, n_cols), dtype=np.float64)
        cs_xx[0] = 0.0
        np.cumsum(x0 * x0, axis=0, out=cs_xx[1:])

    hi = np.arange(1, t_len + 1)
    idx, cols = df.index, df.columns
    primary: dict[int, pd.DataFrame] = {}
    stds: dict[int, pd.DataFrame] = {}

    for w, mp in windows_mp:
        lo = np.maximum(0, hi - w)
        cnt = cs_cnt[hi] - cs_cnt[lo]
        sm = cs_x[hi] - cs_x[lo]
        if mode == "sum":
            res = np.where(cnt >= mp, sm, np.nan).astype(out_dtype)
        else:
            res = np.where(cnt >= mp, sm / np.maximum(cnt, 1), np.nan).astype(out_dtype)
        res[~np.isfinite(res)] = np.nan
        primary[w] = pd.DataFrame(res, index=idx, columns=cols, copy=False)

    if cs_xx is not None:
        for w, mp in also_std_windows:
            lo = np.maximum(0, hi - w)
            cnt = cs_cnt[hi] - cs_cnt[lo]
            sm = cs_x[hi] - cs_x[lo]
            s2 = cs_xx[hi] - cs_xx[lo]
            ok_s = (cnt >= mp) & (cnt >= 2)
            var = np.maximum(0.0, (s2 - (sm * sm) / np.maximum(cnt, 1)) / np.maximum(cnt - 1, 1))
            sd = np.where(ok_s, np.sqrt(var), np.nan).astype(np.float32)
            sd[~np.isfinite(sd)] = np.nan
            stds[w] = pd.DataFrame(sd, index=idx, columns=cols, copy=False)

    return primary, stds


def _rolling_corr_fast(a: pd.DataFrame, b: pd.DataFrame, window: int, min_periods: int) -> pd.DataFrame:
    """Fast strictly causal 2D ``cumsum`` rolling Pearson correlation across aligned ``(T x N)`` frames."""
    a_np = a.to_numpy(dtype=np.float64, copy=False)
    b_np = b.to_numpy(dtype=np.float64, copy=False)
    t_len, n_cols = a_np.shape
    valid = np.isfinite(a_np) & np.isfinite(b_np)
    ax = np.where(valid, a_np, 0.0)
    bx = np.where(valid, b_np, 0.0)

    def _cs(m: np.ndarray, dt: Any = np.float64) -> np.ndarray:
        out = np.empty((t_len + 1, n_cols), dtype=dt)
        out[0] = 0
        np.cumsum(m, axis=0, dtype=dt, out=out[1:])
        return out

    hi = np.arange(1, t_len + 1)
    lo = np.maximum(0, hi - window)
    c_cnt = _cs(valid, np.int32)
    cnt = (c_cnt[hi] - c_cnt[lo]).astype(np.float64)
    c_sx = _cs(ax); sx = c_sx[hi] - c_sx[lo]
    c_sy = _cs(bx); sy = c_sy[hi] - c_sy[lo]
    c_sxx = _cs(ax * ax); sxx = c_sxx[hi] - c_sxx[lo]
    c_syy = _cs(bx * bx); syy = c_syy[hi] - c_syy[lo]
    c_sxy = _cs(ax * bx); sxy = c_sxy[hi] - c_sxy[lo]

    safe_cnt = np.maximum(cnt, 1.0)
    cov_num = sxy - (sx * sy) / safe_cnt
    var_x = np.maximum(0.0, sxx - (sx * sx) / safe_cnt)
    var_y = np.maximum(0.0, syy - (sy * sy) / safe_cnt)
    denom = np.sqrt(var_x * var_y)
    ok = (cnt >= min_periods) & (denom > 1e-12)
    corr = np.where(ok, np.clip(cov_num / np.where(ok, denom, 1.0), -1.0, 1.0), np.nan).astype(np.float32)
    return pd.DataFrame(corr, index=a.index, columns=a.columns, copy=False)


def build_fg_price_vol(
    adj_close: pd.DataFrame,
    *,
    min_emit_pos: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Group 1 (``fg_price_vol``): 32 multi-horizon momentum, reversal, volatility & moment features."""
    c = adj_close.where(adj_close > 0)
    ret1 = _clean_f32_df(c / c.shift(1) - 1.0)

    feats: dict[str, pd.DataFrame] = {}
    for w in (1, 2, 3, 5, 10, 20, 40, 60, 120):
        feats[f"roc_{w}"] = _clean_f32_df(c / c.shift(w) - 1.0)

    feats["mom_20_5"] = _clean_f32_df(c.shift(5) / c.shift(20) - 1.0)
    feats["mom_60_5"] = _clean_f32_df(c.shift(5) / c.shift(60) - 1.0)
    feats["mom_60_20"] = _clean_f32_df(c.shift(20) / c.shift(60) - 1.0)
    feats["mom_120_20"] = _clean_f32_df(c.shift(20) / c.shift(120) - 1.0)

    w_mps = [(w, max(3, w // 2)) for w in (5, 10, 20, 60)]
    _, ret_stds = _fast_rolling_stats_2d(ret1, (), also_std_windows=w_mps)
    c_mas, _ = _fast_rolling_stats_2d(c, w_mps, mode="mean")
    for w in (5, 10, 20, 60):
        feats[f"vol_{w}"] = ret_stds[w]
        ma = c_mas[w]
        feats[f"ma_bias_{w}"] = _clean_f32_df(c / ma.where(ma > 0) - 1.0)

    feats["vol_ratio_5_20"] = _clean_f32_df(feats["vol_5"] / (feats["vol_20"] + 1e-6))
    feats["vol_ratio_20_60"] = _clean_f32_df(feats["vol_20"] / (feats["vol_60"] + 1e-6))

    # When only the final single row is emitted (daily incremental stream mode), compute exact
    # causal window min/max in vectorized NumPy C (0.8ms vs 350ms!) and skew/kurt on trailing 21 rows!
    if min_emit_pos is not None and min_emit_pos == len(c) - 1 and min_emit_pos >= 60:
        c_np = c.to_numpy(dtype=np.float32, copy=False)
        t_last = int(min_emit_pos)
        c_last = c_np[t_last]
        for w in (5, 20, 60):
            mp = max(3, w // 2)
            win = c_np[t_last - w + 1 : t_last + 1]
            fin_w = np.isfinite(win)
            cnt_w = np.sum(fin_w, axis=0)
            rm_last = np.where(cnt_w >= mp, np.max(np.where(fin_w, win, -np.inf), axis=0), np.nan).astype(np.float32)
            rn_last = np.where(cnt_w >= mp, np.min(np.where(fin_w, win, np.inf), axis=0), np.nan).astype(np.float32)
            sp_last = np.where(rm_last != rn_last, rm_last - rn_last, np.nan)
            pos_full = np.full(c.shape, np.nan, dtype=np.float32)
            pos_last = np.clip((c_last - rn_last) / sp_last, 0.0, 1.0).astype(np.float32)
            pos_last[~np.isfinite(pos_last)] = np.nan
            pos_full[t_last] = pos_last
            feats[f"pos_in_hl_{w}"] = pd.DataFrame(pos_full, index=c.index, columns=c.columns, copy=False)
            if w in (20, 60):
                dd_full = np.full(c.shape, np.nan, dtype=np.float32)
                dd_last = (c_last / np.where(rm_last > 0, rm_last, np.nan) - 1.0).astype(np.float32)
                dd_last[~np.isfinite(dd_last)] = np.nan
                dd_full[t_last] = dd_last
                feats[f"max_dd_{w}"] = pd.DataFrame(dd_full, index=c.index, columns=c.columns, copy=False)

        s20 = max(0, t_last - 19)
        w20 = ret1.to_numpy(dtype=np.float64, copy=False)[s20 : t_last + 1]
        fin20 = np.isfinite(w20)
        n20 = np.sum(fin20, axis=0).astype(np.float64)
        mu20 = np.sum(np.where(fin20, w20, 0.0), axis=0) / np.maximum(n20, 1.0)
        d20 = np.where(fin20, w20 - mu20[None, :], 0.0)
        d20_sq = d20 * d20
        m2 = np.sum(d20_sq, axis=0)
        m3 = np.sum(d20_sq * d20, axis=0)
        m4 = np.sum(d20_sq * d20_sq, axis=0)
        s2_var = m2 / np.maximum(n20 - 1.0, 1.0)
        eps_ok = (s2_var > 1e-28) & (s2_var > (1e-14 * mu20 * mu20))
        ok_sk = (n20 >= 10.0) & eps_ok
        ok_ku = (n20 >= 10.0) & eps_ok
        sk_last = np.where(
            ok_sk,
            (n20 / ((n20 - 1.0) * (n20 - 2.0))) * (m3 / np.where(ok_sk, s2_var**1.5, 1.0)),
            np.where((n20 >= 10.0) & (~eps_ok), 0.0, np.nan),
        ).astype(np.float32)
        ku_last = np.where(
            ok_ku,
            (n20 * (n20 + 1.0) / ((n20 - 1.0) * (n20 - 2.0) * (n20 - 3.0)))
            * (m4 / np.where(ok_ku, s2_var * s2_var, 1.0))
            - (3.0 * (n20 - 1.0) ** 2) / ((n20 - 2.0) * (n20 - 3.0)),
            np.where((n20 >= 10.0) & (~eps_ok), -3.0, np.nan),
        ).astype(np.float32)
        sk_full = np.full(c.shape, np.nan, dtype=np.float32)
        ku_full = np.full(c.shape, np.nan, dtype=np.float32)
        sk_full[t_last] = sk_last
        ku_full[t_last] = ku_last
        feats["skew_20"] = pd.DataFrame(sk_full, index=c.index, columns=c.columns, copy=False)
        feats["kurt_20"] = pd.DataFrame(ku_full, index=c.index, columns=c.columns, copy=False)
    else:
        rmax_by_w: dict[int, pd.DataFrame] = {}
        for w in (5, 20, 60):
            mp = max(3, w // 2)
            rmax_by_w[w] = c.rolling(w, min_periods=mp).max()
            rmin = c.rolling(w, min_periods=mp).min()
            span = (rmax_by_w[w] - rmin).where((rmax_by_w[w] - rmin) != 0.0)
            feats[f"pos_in_hl_{w}"] = ((c - rmin) / span).clip(0.0, 1.0).astype("float32")

        for w in (20, 60):
            rmax = rmax_by_w[w]
            feats[f"max_dd_{w}"] = _clean_f32_df(c / rmax.where(rmax > 0) - 1.0)

        feats["skew_20"] = _clean_f32_df(ret1.rolling(20, min_periods=10).skew())
        feats["kurt_20"] = _clean_f32_df(ret1.rolling(20, min_periods=10).kurt())

    pos_flag = (ret1 > 0.0).where(ret1.notna()).astype("float32")
    pos_means, _ = _fast_rolling_stats_2d(pos_flag, [(10, 5), (20, 10)], mode="mean")
    feats["pos_days_10"] = pos_means[10]
    feats["pos_days_20"] = pos_means[20]

    return {k: feats[k] for k in FG_PRICE_VOL_COLS}


def build_fg_micro_daily(
    raw_open: pd.DataFrame,
    raw_high: pd.DataFrame,
    raw_low: pd.DataFrame,
    raw_close: pd.DataFrame,
    adj_open: pd.DataFrame,
    adj_close: pd.DataFrame,
    raw_vwap: pd.DataFrame,
    turn_pct: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Group 2 (``fg_micro_daily``): guarded ``raw_vwap`` + 26 overnight/intraday/VWAP microstructure features."""
    ro = raw_open.where(raw_open > 0)
    rh = raw_high.where(raw_high > 0)
    rl = raw_low.where(raw_low > 0)
    rc = raw_close.where(raw_close > 0)
    ac = adj_close.where(adj_close > 0)
    ao = adj_open.where(adj_open > 0)
    vw = raw_vwap.where(raw_vwap > 0)

    ret1 = _clean_f32_df(ac / ac.shift(1) - 1.0)
    ov_1d = _clean_f32_df(ao / ac.shift(1) - 1.0)
    in_1d = _clean_f32_df(rc / ro - 1.0)

    feats: dict[str, pd.DataFrame] = {"raw_vwap": vw.astype("float32")}
    ov_sums, _ = _fast_rolling_stats_2d(ov_1d, [(5, 2), (20, 5)], mode="sum")
    in_sums, _ = _fast_rolling_stats_2d(in_1d, [(5, 2), (20, 5)], mode="sum")
    feats["overnight_ret_1d"] = ov_1d
    feats["overnight_ret_5d"] = ov_sums[5]
    feats["overnight_ret_20d"] = ov_sums[20]

    feats["intraday_ret_1d"] = in_1d
    feats["intraday_ret_5d"] = in_sums[5]
    feats["intraday_ret_20d"] = in_sums[20]

    feats["overnight_minus_intraday_1d"] = (feats["overnight_ret_1d"] - feats["intraday_ret_1d"]).astype("float32")
    feats["overnight_minus_intraday_5d"] = (feats["overnight_ret_5d"] - feats["intraday_ret_5d"]).astype("float32")
    feats["overnight_minus_intraday_20d"] = (feats["overnight_ret_20d"] - feats["intraday_ret_20d"]).astype("float32")

    cv_1d = _clean_f32_df(rc / vw - 1.0)
    cv_means, _ = _fast_rolling_stats_2d(cv_1d, [(5, 2), (20, 5)], mode="mean")
    feats["close_vs_vwap_1d"] = cv_1d
    feats["close_vs_vwap_5d"] = cv_means[5]
    feats["close_vs_vwap_20d"] = cv_means[20]

    vo_1d = _clean_f32_df(vw / ro - 1.0)
    vo_means, _ = _fast_rolling_stats_2d(vo_1d, [(5, 2), (20, 5)], mode="mean")
    feats["vwap_vs_open_1d"] = vo_1d
    feats["vwap_vs_open_5d"] = vo_means[5]
    feats["vwap_vs_open_20d"] = vo_means[20]

    hl_abs = (rh - rl).clip(lower=0.0)
    hl_1d = _clean_f32_df(hl_abs / rc)
    hl_means, _ = _fast_rolling_stats_2d(hl_1d, [(5, 2)], mode="mean")
    feats["hl_range_1d"] = hl_1d
    feats["hl_range_5d"] = hl_means[5]

    max_oc = pd.DataFrame(np.maximum(ro.values, rc.values), index=rc.index, columns=rc.columns)
    min_oc = pd.DataFrame(np.minimum(ro.values, rc.values), index=rc.index, columns=rc.columns)
    feats["upper_shadow_1d"] = (
        ((rh - max_oc).clip(lower=0.0) / (hl_abs + 1e-6)).where(rc.notna() & ro.notna()).astype("float32")
    )
    feats["lower_shadow_1d"] = (
        ((min_oc - rl).clip(lower=0.0) / (hl_abs + 1e-6)).where(rc.notna() & ro.notna()).astype("float32")
    )

    close_pos_1d = ((rc - rl) / (hl_abs + 1e-6)).clip(0.0, 1.0).where(rc.notna() & rh.notna() & rl.notna())
    cp_means, _ = _fast_rolling_stats_2d(close_pos_1d, [(5, 2), (20, 5)], mode="mean")
    feats["close_pos_in_range_5d"] = cp_means[5]
    feats["close_pos_in_range_20d"] = cp_means[20]

    log_hl = np.log((rh / rl).clip(lower=1.0))
    log_co = np.log((rc / ro).clip(lower=1e-4))
    parkinson_var = (log_hl**2) / (4.0 * np.log(2.0))
    gk_var = (0.5 * (log_hl**2) - (2.0 * np.log(2.0) - 1.0) * (log_co**2)).clip(lower=0.0)
    pk_m, _ = _fast_rolling_stats_2d(parkinson_var, [(20, 5)], mode="mean")
    gk_m, _ = _fast_rolling_stats_2d(gk_var, [(20, 5)], mode="mean")
    feats["parkinson_vol_20d"] = np.sqrt(pk_m[20].clip(lower=0.0)).astype("float32")
    feats["garman_klass_vol_20d"] = np.sqrt(gk_m[20].clip(lower=0.0)).astype("float32")

    up_sq = ret1.clip(lower=0.0) ** 2
    dn_sq = ret1.clip(upper=0.0) ** 2
    up_s, _ = _fast_rolling_stats_2d(up_sq, [(20, 5)], mode="sum")
    dn_s, _ = _fast_rolling_stats_2d(dn_sq, [(20, 5)], mode="sum")
    feats["up_down_vol_ratio_20d"] = _clean_f32_df(np.log((up_s[20] + 1e-8) / (dn_s[20] + 1e-8)))

    turn_clean = turn_pct.where(turn_pct >= 0)
    smart_w = _clean_f32_df(ret1.abs() / np.sqrt(turn_clean + 0.01))
    smart_num = smart_w * ret1
    sn_sums, _ = _fast_rolling_stats_2d(smart_num, [(5, 2), (20, 5)], mode="sum")
    sw_sums, _ = _fast_rolling_stats_2d(smart_w, [(5, 2), (20, 5)], mode="sum")
    feats["smart_money_daily_5d"] = _clean_f32_df(sn_sums[5] / (sw_sums[5] + 1e-6))
    feats["smart_money_daily_20d"] = _clean_f32_df(sn_sums[20] / (sw_sums[20] + 1e-6))

    return {k: feats[k] for k in FG_MICRO_DAILY_COLS}


def build_fg_liquidity_size(
    circ_mv: pd.DataFrame,
    raw_close: pd.DataFrame,
    amount_yuan: pd.DataFrame,
    vol_shares: pd.DataFrame,
    turn_pct: pd.DataFrame,
    adj_close: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Group 3 (``fg_liquidity_size``): 18 size, dollar-volume, turnover & Amihud illiquidity features."""
    ac = adj_close.where(adj_close > 0)
    ret1 = _clean_f32_df(ac / ac.shift(1) - 1.0)
    amt_pos = amount_yuan.where(amount_yuan > 0)
    vol_pos = vol_shares.where(vol_shares > 0)
    turn_pos = turn_pct.where(amount_yuan > 0)

    amt_means, _ = _fast_rolling_stats_2d(amt_pos, [(5, 2), (20, 5), (60, 15)], mode="mean")
    amt_5, amt_20, amt_60 = amt_means[5], amt_means[20], amt_means[60]

    turn_means, turn_stds = _fast_rolling_stats_2d(
        turn_pos, [(5, 2), (20, 5), (60, 15)], mode="mean", also_std_windows=[(20, 5)]
    )
    turn_5, turn_20, turn_60 = turn_means[5], turn_means[20], turn_means[60]
    turn_std_20 = turn_stds[20]

    illiq_1d = ret1.abs() / (amt_pos / 1e8).clip(lower=0.05)
    illiq_means, _ = _fast_rolling_stats_2d(illiq_1d, [(5, 2), (20, 5)], mode="mean")

    feats: dict[str, pd.DataFrame] = {
        "log_mv": np.log(circ_mv.where(circ_mv > 0).clip(lower=1e7)).astype("float32"),
        "log_price": np.log(raw_close.where(raw_close > 0).clip(lower=0.1)).astype("float32"),
        "log_amt_5": np.log(amt_5.clip(lower=1e4)).astype("float32"),
        "log_amt_20": np.log(amt_20.clip(lower=1e4)).astype("float32"),
        "log_amt_60": np.log(amt_60.clip(lower=1e4)).astype("float32"),
        "turn_1": turn_pos.astype("float32"),
        "turn_5": turn_5,
        "turn_20": turn_20,
        "turn_60": turn_60,
        "turn_std_20": turn_std_20,
        "turn_cv_20": _clean_f32_df(turn_std_20 / (turn_20 + 0.05)),
        "turn_ratio_5_20": _clean_f32_df(turn_5 / (turn_20 + 0.05)),
        "turn_ratio_20_60": _clean_f32_df(turn_20 / (turn_60 + 0.05)),
        "amt_ratio_5_20": _clean_f32_df(amt_5 / (amt_20 + 1e5)),
        "illiq_5": illiq_means[5],
        "illiq_20": illiq_means[20],
        "vol_ret_corr_20": _rolling_corr_fast(ret1, np.log(vol_pos.clip(lower=1.0)), window=20, min_periods=10),
        "amt_ret_corr_20": _rolling_corr_fast(ret1, np.log(amt_pos.clip(lower=1e4)), window=20, min_periods=10),
    }
    return {k: feats[k] for k in FG_LIQUIDITY_SIZE_COLS}


def _rolling_z(s: pd.Series, window: int = 60, min_periods: int = 15) -> pd.Series:
    mu = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std()
    z = (s - mu) / sd.where(sd > 1e-8)
    return z.replace([np.inf, -np.inf], np.nan).clip(-6.0, 6.0).astype("float32")


def build_market_regime_table(
    cal: pd.DatetimeIndex,
    adj_close: pd.DataFrame,
    amount_yuan: pd.DataFrame,
    turn_pct: pd.DataFrame,
    limit_up_close: pd.DataFrame,
    limit_down_close: pd.DataFrame,
    pool_bot400: pd.DataFrame,
    pool_bot1000: pd.DataFrame,
    tradable: pd.DataFrame,
    benchmarks_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build strictly causal date-level ``market_regime.parquet`` (32 indicators) & EW Bot1000 return series."""
    ac = adj_close.where(adj_close > 0)
    ret1 = (ac / ac.shift(1) - 1.0).replace([np.inf, -np.inf], np.nan)

    pool400_prev = pool_bot400.shift(1, fill_value=False).astype(bool)
    pool1000_prev = pool_bot1000.shift(1, fill_value=False).astype(bool)

    bot400_ret_1d = ret1.where(pool400_prev).mean(axis=1).fillna(0.0).astype("float64")
    bot1000_ret_1d = ret1.where(pool1000_prev).mean(axis=1).fillna(0.0).astype("float64")
    bot400_nav = (1.0 + bot400_ret_1d).cumprod()
    bot1000_nav = (1.0 + bot1000_ret_1d).cumprod()

    if benchmarks_df is not None and not benchmarks_df.empty:
        bm = benchmarks_df.copy()
        bm["date"] = pd.to_datetime(bm["date"]).dt.tz_localize(None)
        # Forward-fill across full benchmark history BEFORE slicing `cal` so 140-day stream window
        # gets identical initial ffill state as full 8-year batch!
        bm_piv_full = bm.pivot(index="date", columns="code", values="close").sort_index().ffill()
        union_idx = bm_piv_full.index.union(cal).sort_values()
        bm_piv = bm_piv_full.reindex(union_idx).ffill().reindex(cal)
    else:
        bm_piv = pd.DataFrame(index=cal)

    csi300 = bm_piv["SH000300"] if "SH000300" in bm_piv.columns else pd.Series(np.nan, index=cal)
    csi1000 = bm_piv["SH000852"] if "SH000852" in bm_piv.columns else pd.Series(np.nan, index=cal)
    gz2000 = bm_piv["SZ399303"] if "SZ399303" in bm_piv.columns else pd.Series(np.nan, index=cal)

    reg = pd.DataFrame(index=cal)
    reg.index.name = "date"

    reg["bot400_ret_1d"] = bot400_ret_1d
    reg["bot400_ret_5d"] = bot400_nav.pct_change(5)
    reg["bot400_ret_10d"] = bot400_nav.pct_change(10)
    reg["bot400_ret_20d"] = bot400_nav.pct_change(20)
    reg["bot400_ret_60d"] = bot400_nav.pct_change(60)

    reg["bot1000_ret_1d"] = bot1000_ret_1d
    reg["bot1000_ret_20d"] = bot1000_nav.pct_change(20)

    reg["bot400_vol_10d"] = bot400_ret_1d.rolling(10, min_periods=5).std() * np.sqrt(252.0)
    reg["bot400_vol_20d"] = bot400_ret_1d.rolling(20, min_periods=10).std() * np.sqrt(252.0)
    reg["bot400_vol_60d"] = bot400_ret_1d.rolling(60, min_periods=20).std() * np.sqrt(252.0)

    reg["bot400_dd_60d"] = bot400_nav / bot400_nav.rolling(60, min_periods=1).max() - 1.0
    reg["bot400_dd_120d"] = bot400_nav / bot400_nav.rolling(120, min_periods=1).max() - 1.0

    reg["bot400_vs_ma20"] = bot400_nav / bot400_nav.rolling(20, min_periods=5).mean() - 1.0
    reg["bot400_vs_ma60"] = bot400_nav / bot400_nav.rolling(60, min_periods=15).mean() - 1.0
    reg["bot400_vs_ma120"] = bot400_nav / bot400_nav.rolling(120, min_periods=30).mean() - 1.0

    reg["bot400_vs_csi300_5d"] = reg["bot400_ret_5d"] - csi300.pct_change(5)
    reg["bot400_vs_csi300_20d"] = reg["bot400_ret_20d"] - csi300.pct_change(20)
    reg["bot400_vs_csi300_60d"] = reg["bot400_ret_60d"] - csi300.pct_change(60)
    reg["bot400_vs_csi1000_20d"] = reg["bot400_ret_20d"] - csi1000.pct_change(20)

    reg["csi300_vs_ma60"] = csi300 / csi300.rolling(60, min_periods=15).mean() - 1.0
    reg["csi1000_vs_ma60"] = csi1000 / csi1000.rolling(60, min_periods=15).mean() - 1.0
    reg["gz2000_vs_ma60"] = gz2000 / gz2000.rolling(60, min_periods=15).mean() - 1.0

    # Keep float64 MA20/MA60 before `ac > ma` comparison to match legacy pandas float64 rolling mean 100%!
    ac_mas, _ = _fast_rolling_stats_2d(ac, [(20, 5), (60, 15)], mode="mean", out_dtype=np.float64)
    ma20, ma60 = ac_mas[20], ac_mas[60]
    reg["bot400_breadth_ma20"] = (ac.astype("float64") > ma20).where(pool_bot400 & ma20.notna()).mean(axis=1)
    reg["bot400_breadth_ma60"] = (ac.astype("float64") > ma60).where(pool_bot400 & ma60.notna()).mean(axis=1)

    limdn_400 = limit_down_close.astype("float32").where(pool_bot400).mean(axis=1)
    reg["bot400_limdn_ratio"] = limdn_400
    reg["bot400_limdn_ratio_5d"] = limdn_400.rolling(5, min_periods=1).mean()
    reg["bot1000_limdn_ratio"] = limit_down_close.astype("float32").where(pool_bot1000).mean(axis=1)
    reg["bot400_limup_ratio"] = limit_up_close.astype("float32").where(pool_bot400).mean(axis=1)

    bot400_turn_mean = turn_pct.where(pool_bot400).mean(axis=1)
    reg["bot400_turn_z60"] = _rolling_z(bot400_turn_mean, window=60, min_periods=15)

    tot_amt = amount_yuan.where(tradable).astype("float64").sum(axis=1)
    b400_amt = amount_yuan.where(pool_bot400).astype("float64").sum(axis=1)
    amt_share = (b400_amt / tot_amt.where(tot_amt > 0)).replace([np.inf, -np.inf], np.nan)
    reg["bot400_amt_share_z60"] = _rolling_z(amt_share, window=60, min_periods=15)

    cs_disp_1d = ret1.where(pool_bot400).std(axis=1)
    reg["bot400_cs_disp_20d"] = cs_disp_1d.rolling(20, min_periods=5).mean()

    illiq_1d = ret1.abs() / (amount_yuan.where(amount_yuan > 0) / 1e8).clip(lower=0.05)
    b400_illiq_med = illiq_1d.where(pool_bot400).median(axis=1)
    reg["bot400_illiq_z60"] = _rolling_z(b400_illiq_med, window=60, min_periods=15)

    reg = reg[list(MARKET_REGIME_COLS)].apply(pd.to_numeric, errors="coerce").astype("float32")
    reg = reg.replace([np.inf, -np.inf], np.nan).astype("float32")
    return reg, bot1000_ret_1d.astype("float32")


def _compute_industry_means_2d(
    panel_np: np.ndarray,
    ind_id_np: np.ndarray,
    elig_np: np.ndarray,
    n_ind: int,
    min_count: int = 2,
) -> np.ndarray:
    """Strictly per-date equal-weight industry means via vectorized ``np.bincount``."""
    n_days, n_codes = panel_np.shape
    out = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    if n_ind <= 0:
        return out
    for t in range(n_days):
        ids_t = ind_id_np[t]
        vals_t = panel_np[t]
        valid = elig_np[t] & (ids_t >= 0) & np.isfinite(vals_t)
        if not np.any(valid):
            continue
        ids_v = ids_t[valid]
        vals_v = vals_t[valid].astype(np.float64)
        cnt = np.bincount(ids_v, minlength=n_ind)
        sm = np.bincount(ids_v, weights=vals_v, minlength=n_ind)
        means = np.where(cnt >= min_count, sm / np.maximum(cnt, 1), np.nan)
        has_id = ids_t >= 0
        out[t, has_id] = means[ids_t[has_id]].astype(np.float32)
    return out


def _compute_size_decile_rel_2d(
    panel_np: np.ndarray,
    circ_mv_np: np.ndarray,
    in_train2000_np: np.ndarray,
    base_elig_np: np.ndarray,
    n_buckets: int = 10,
) -> np.ndarray:
    """Per-date size-decile relative return.

    Preserves 100% bit-for-bit SmallCap V2 parity inside ``in_train2000`` while also populating
    large/mid-cap ``base_elig & (~in_train2000)`` stocks from their own size deciles.
    """
    n_days, n_codes = panel_np.shape
    out = np.full((n_days, n_codes), np.nan, dtype=np.float32)
    other_elig = base_elig_np & (~in_train2000_np)

    for pool_mask in (in_train2000_np, other_elig):
        for t in range(n_days):
            valid = pool_mask[t] & np.isfinite(circ_mv_np[t]) & np.isfinite(panel_np[t])
            idx = np.where(valid)[0]
            n_v = len(idx)
            if n_v < n_buckets:
                continue
            order = np.argsort(circ_mv_np[t, idx], kind="mergesort")
            sorted_idx = idx[order]
            buckets = (np.arange(n_v, dtype=np.int64) * n_buckets) // n_v
            vals = panel_np[t, sorted_idx].astype(np.float64)
            cnt = np.bincount(buckets, minlength=n_buckets)
            sm = np.bincount(buckets, weights=vals, minlength=n_buckets)
            means = np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan)
            out[t, sorted_idx] = (vals - means[buckets]).astype(np.float32)
    return out


def build_fg_sector_regime(
    price_vol: Mapping[str, pd.DataFrame],
    liquidity_size: Mapping[str, pd.DataFrame],
    pit_feats: Mapping[str, pd.DataFrame],
    adj_close: pd.DataFrame,
    industry_map: pd.DataFrame,
    n_industries: int,
    base_elig: pd.DataFrame,
    in_train2000: pd.DataFrame,
    circ_mv: pd.DataFrame,
    bot1000_ret_1d: pd.Series,
) -> dict[str, pd.DataFrame]:
    """Group 5 (``fg_sector_regime``): 14 stock-level industry/size-relative & Bot1000 beta/idio features."""
    cal = adj_close.index
    codes = list(adj_close.columns)
    ind_np = industry_map.values
    base_np = base_elig.values

    def _to_df(arr: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(arr, index=cal, columns=codes, dtype="float32")

    feats: dict[str, pd.DataFrame] = {}
    for w, emit_mom in ((1, False), (5, True), (20, True), (60, True)):
        r_panel = price_vol[f"roc_{w}"].values
        ind_m_rel = _compute_industry_means_2d(r_panel, ind_np, base_np, n_industries, min_count=2)
        feats[f"ind_rel_ret_{w}d"] = _to_df(r_panel - ind_m_rel)
        if emit_mom:
            ind_m_mom = _compute_industry_means_2d(r_panel, ind_np, base_np, n_industries, min_count=1)
            feats[f"ind_mom_{w}d"] = _to_df(ind_m_mom)

    for feat_out, src_df in (
        ("ind_rel_turn_20d", liquidity_size["turn_20"]),
        ("ind_rel_bp", pit_feats["pit_bp"]),
        ("ind_rel_roe", pit_feats["pit_roe_val"]),
    ):
        arr = src_df.values
        ind_m = _compute_industry_means_2d(arr, ind_np, base_np, n_industries, min_count=2)
        feats[feat_out] = _to_df(arr - ind_m)

    ac = adj_close.where(adj_close > 0)
    ret1 = (ac / ac.shift(1) - 1.0).replace([np.inf, -np.inf], np.nan)
    mkt = bot1000_ret_1d.reindex(cal).to_numpy(dtype=np.float64)[:, None]
    s_means, _ = _fast_rolling_stats_2d(ret1, [(20, 10)], mode="mean")
    s2_means, _ = _fast_rolling_stats_2d(ret1 * ret1, [(20, 10)], mode="mean")
    r_x_m = pd.DataFrame(ret1.to_numpy(dtype=np.float64) * mkt, index=cal, columns=codes)
    sm_means, _ = _fast_rolling_stats_2d(r_x_m, [(20, 10)], mode="mean")
    m_ser = bot1000_ret_1d.reindex(cal).astype("float64")
    m_mean = m_ser.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float64)[:, None]
    m_var = m_ser.rolling(20, min_periods=10).var(ddof=0).to_numpy(dtype=np.float64)[:, None]

    s_mean_np = s_means[20].to_numpy(dtype=np.float64)
    s_var_np = np.maximum(0.0, s2_means[20].to_numpy(dtype=np.float64) - s_mean_np * s_mean_np)
    cov20_np = sm_means[20].to_numpy(dtype=np.float64) - s_mean_np * m_mean

    m_ok = np.isfinite(m_var) & (m_var > 1e-10)
    m_var_safe = np.where(m_ok, m_var, np.nan)
    beta20_np = np.clip(cov20_np / m_var_safe, -3.0, 5.0)
    idio_var_np = np.maximum(0.0, s_var_np - (cov20_np * cov20_np) / m_var_safe)
    feats["beta_bot1000_20d"] = _to_df(np.where(np.isfinite(beta20_np), beta20_np, np.nan).astype(np.float32))
    feats["idio_vol_20d"] = _to_df(np.where(np.isfinite(idio_var_np), np.sqrt(idio_var_np), np.nan).astype(np.float32))

    mv_np = circ_mv.values
    pool_np = in_train2000.values
    feats["mv_rel_ret_5d"] = _to_df(_compute_size_decile_rel_2d(price_vol["roc_5"].values, mv_np, pool_np, base_np))
    feats["mv_rel_ret_20d"] = _to_df(_compute_size_decile_rel_2d(price_vol["roc_20"].values, mv_np, pool_np, base_np))

    return {k: feats[k] for k in FG_SECTOR_REGIME_COLS}


# ---------------------------------------------------------------------------
# Fast PyArrow -> 2D Matrix Silver Loader
# ---------------------------------------------------------------------------
_REQUIRED_SILVER_BAR_COLS: tuple[str, ...] = (
    "date",
    "code",
    "raw_open",
    "raw_high",
    "raw_low",
    "raw_close",
    "adj_open",
    "adj_close",
    "vol_shares",
    "amount_yuan",
    "turn_pct",
    "circ_mv",
    "listed_days",
    "is_st",
    "limit_up_close",
    "limit_down_close",
)


def _discover_full_universe_and_list_dates(
    silver_dir: Path,
    pit_ledger_df: pd.DataFrame,
) -> tuple[list[str], dict[str, pd.Timestamp], dict[str, int] | None]:
    """Read full A-share code list, listing dates, and industry dict from Silver metadata tables."""
    codes_set: set[str] = set()
    list_dates: dict[str, pd.Timestamp] = {}

    ashare_iv_path = silver_dir / SILVER_ASHARE_INTERVALS_RELPATH
    if ashare_iv_path.is_file():
        iv_df = pd.read_parquet(ashare_iv_path)
        if "code" in iv_df.columns:
            codes_set.update(iv_df["code"].dropna().astype(str).tolist())
            if "valid_from" in iv_df.columns:
                vf = pd.to_datetime(iv_df["valid_from"], errors="coerce").dt.tz_localize(None)
                for c_v, dt_v in zip(iv_df["code"].astype(str), vf):
                    if pd.notna(dt_v):
                        prev = list_dates.get(c_v)
                        if prev is None or dt_v < prev:
                            list_dates[c_v] = dt_v

    ind_dict_path = silver_dir / SILVER_INDUSTRY_DICT_RELPATH
    ind_name_to_id: dict[str, int] | None = None
    if ind_dict_path.is_file():
        raw_ind = hub_io.load_json(ind_dict_path, default={})
        if isinstance(raw_ind, dict) and raw_ind:
            # Support either {"name_to_id": {...}}, {"0": "IT服务"}, or {"IT服务": 0}
            if isinstance(raw_ind.get("name_to_id"), dict):
                ind_name_to_id = {str(k): int(v) for k, v in raw_ind["name_to_id"].items()}
            elif isinstance(raw_ind.get("id_to_name"), dict):
                ind_name_to_id = {str(v): int(k) for k, v in raw_ind["id_to_name"].items()}
            else:
                sample_k, sample_v = next(iter(raw_ind.items()))
                if str(sample_k).isdigit() and isinstance(sample_v, str):
                    ind_name_to_id = {str(v): int(k) for k, v in raw_ind.items()}
                elif isinstance(sample_v, int):
                    ind_name_to_id = {str(k): int(v) for k, v in raw_ind.items()}

    return sorted(codes_set), list_dates, ind_name_to_id


def load_silver_window(
    silver_dir: Path | str,
    *,
    start_date: Any = None,
    end_date: Any = None,
) -> dict[str, Any]:
    """Load Silver ``bars_1d/equities``, ``benchmarks``, and ``pit_ledger`` into aligned 2D panels."""
    s_dir = Path(silver_dir).expanduser()
    eq_dir = s_dir / SILVER_DOMAIN_RELPATHS["equities"]
    shard_paths = list_shards_for_range(eq_dir, start=start_date, end=end_date)
    if not shard_paths:
        raise FileNotFoundError(f"No Silver equity bar shards found in {eq_dir} for [{start_date}, {end_date}]")

    meta_codes, list_dates, ind_name_to_id = _discover_full_universe_and_list_dates(s_dir, pd.DataFrame())
    pit_path = s_dir / SILVER_PIT_YJBB_RELPATH
    if pit_path.is_file():
        pit_avail = set(pq.read_schema(pit_path).names)
        want_pit = [
            "code", "report_date", "first_notice_ts_safe", "first_notice_ts", "LatestNotice", "notice_date", "revision_seq",
            "eps", "rev", "rev_yoy", "rev_qoq", "np", "np_yoy", "np_qoq",
            "bps", "roe", "ocf_ps", "gross_margin", "industry_id",
        ]
        if not ind_name_to_id or "industry_id" not in pit_avail:
            want_pit.append("industry")
        if "report_date" not in pit_avail:
            want_pit.append("quarter")
        pit_ledger_df = pd.read_parquet(pit_path, columns=[c for c in want_pit if c in pit_avail])
    else:
        pit_ledger_df = pd.DataFrame()

    dset = ds.dataset(shard_paths, format="parquet")
    avail_names = set(dset.schema.names)
    proj_cols = [c for c in _REQUIRED_SILVER_BAR_COLS if c in avail_names]
    date_type = dset.schema.field("date").type
    flt = build_date_filter(start=start_date, end=end_date, col="date", field_type=date_type)
    tbl = read_year_shards_dedup_arrow(shard_paths, columns=proj_cols, flt=flt)
    if tbl.num_rows == 0:
        raise ValueError(f"Silver equity shards in {eq_dir} contain 0 rows for [{start_date}, {end_date}]")

    date_np = pd.to_datetime(tbl.column("date").to_pandas()).values.astype("datetime64[ns]")
    code_col = tbl.column("code").combine_chunks()
    if pa.types.is_dictionary(code_col.type):
        dict_vals = np.asarray(code_col.dictionary.to_pylist(), dtype=object)
        code_indices_raw = code_col.indices.to_numpy(zero_copy_only=False)
        bar_codes = sorted(set(dict_vals.tolist()))
    else:
        raw_codes_np = code_col.to_numpy(zero_copy_only=False).astype(str)
        dict_vals, code_indices_raw = np.unique(raw_codes_np, return_inverse=True)
        bar_codes = dict_vals.tolist()

    all_codes = sorted(set(meta_codes).union(bar_codes))
    cal_ns = np.unique(date_np)
    cal = pd.DatetimeIndex(cal_ns)
    n_days, n_codes = len(cal), len(all_codes)

    r_idx = np.searchsorted(cal_ns, date_np)
    dict_to_global = np.searchsorted(np.asarray(all_codes, dtype=str), dict_vals.astype(str))
    c_idx = dict_to_global[code_indices_raw]

    def _scatter_float(col_name: str) -> pd.DataFrame:
        mat = np.full((n_days, n_codes), np.nan, dtype=np.float32)
        if col_name in avail_names:
            vals = tbl.column(col_name).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
            mat[r_idx, c_idx] = vals
        return pd.DataFrame(mat, index=cal, columns=all_codes, dtype="float32")

    def _scatter_int32(col_name: str, default: int = 0) -> pd.DataFrame:
        mat = np.full((n_days, n_codes), default, dtype=np.int32)
        if col_name in avail_names:
            s = tbl.column(col_name).to_pandas()
            vals = pd.to_numeric(s, errors="coerce").fillna(default).to_numpy(dtype=np.int32)
            mat[r_idx, c_idx] = vals
        return pd.DataFrame(mat, index=cal, columns=all_codes, dtype="int32")

    def _scatter_bool(col_name: str, default: bool = False) -> pd.DataFrame:
        mat = np.full((n_days, n_codes), default, dtype=bool)
        if col_name in avail_names:
            s = tbl.column(col_name).to_pandas()
            vals = s.fillna(default).to_numpy(dtype=bool)
            mat[r_idx, c_idx] = vals
        return pd.DataFrame(mat, index=cal, columns=all_codes, dtype=bool)

    raw_open = _scatter_float("raw_open")
    raw_high = _scatter_float("raw_high")
    raw_low = _scatter_float("raw_low")
    raw_close = _scatter_float("raw_close")
    adj_close = _scatter_float("adj_close")
    if "adj_open" in avail_names:
        adj_open = _scatter_float("adj_open")
        missing_ao = adj_open.isna() & (raw_open > 0) & (raw_close > 0) & (adj_close > 0)
        if bool(missing_ao.values.any()):
            adj_open = adj_open.where(~missing_ao, compute_adj_open(raw_open, raw_close, adj_close))
    else:
        adj_open = compute_adj_open(raw_open, raw_close, adj_close)

    vol_shares = _scatter_float("vol_shares")
    amount_yuan = _scatter_float("amount_yuan")
    turn_pct = _scatter_float("turn_pct")
    circ_mv = _scatter_float("circ_mv")
    listed_days = _scatter_int32("listed_days", default=0)
    is_st = _scatter_bool("is_st", default=False)

    if "limit_up_close" in avail_names and "limit_down_close" in avail_names:
        limit_up_close = _scatter_bool("limit_up_close", default=False)
        limit_down_close = _scatter_bool("limit_down_close", default=False)
    else:
        lim_pct = compute_board_limit_pct(cal, all_codes, is_st)
        limit_up_close, limit_down_close = compute_close_limit_masks(raw_close, adj_close, amount_yuan, lim_pct)

    bm_path = s_dir / SILVER_DOMAIN_RELPATHS["benchmarks"]
    benchmarks_df = pd.read_parquet(bm_path) if bm_path.is_file() else pd.DataFrame()

    # Record exact active rows present in Silver (plus any bar with positive raw_close & adj_close)
    present_mask = np.zeros((n_days, n_codes), dtype=bool)
    present_mask[r_idx, c_idx] = True
    active_bar_mask = present_mask & np.isfinite(adj_close.values) & (adj_close.values > 0)

    return {
        "cal": cal,
        "codes": all_codes,
        "raw_open": raw_open,
        "raw_high": raw_high,
        "raw_low": raw_low,
        "raw_close": raw_close,
        "adj_open": adj_open,
        "adj_close": adj_close,
        "vol_shares": vol_shares,
        "amount_yuan": amount_yuan,
        "turn_pct": turn_pct,
        "circ_mv": circ_mv,
        "listed_days": listed_days,
        "is_st": is_st,
        "limit_up_close": limit_up_close,
        "limit_down_close": limit_down_close,
        "benchmarks_df": benchmarks_df,
        "pit_ledger_df": pit_ledger_df,
        "list_dates": list_dates,
        "ind_name_to_id": ind_name_to_id,
        "active_bar_mask": active_bar_mask,
    }


# ---------------------------------------------------------------------------
# Unified Stream-Batch Isomorphic Feature Computation Core
# ---------------------------------------------------------------------------
def _compute_feature_window(
    silver_window: Mapping[str, Any],
    *,
    emit_dates: pd.DatetimeIndex | None = None,
    seed_static_industry: bool = True,
) -> dict[str, Any]:
    """Compute all 5 feature groups, ``universe_masks``, and ``market_regime`` on ``silver_window``.

    When ``emit_dates`` is provided (e.g. ``[target_date]`` in ``update_daily_features``), all
    rolling/cross-sectional calculations run identically over ``silver_window['cal']`` and only
    the ``emit_dates`` slice is extracted into Arrow tables.
    """
    cal: pd.DatetimeIndex = silver_window["cal"]
    codes: list[str] = silver_window["codes"]
    raw_open: pd.DataFrame = silver_window["raw_open"]
    raw_high: pd.DataFrame = silver_window["raw_high"]
    raw_low: pd.DataFrame = silver_window["raw_low"]
    raw_close: pd.DataFrame = silver_window["raw_close"]
    adj_open: pd.DataFrame = silver_window["adj_open"]
    adj_close: pd.DataFrame = silver_window["adj_close"]
    vol_shares: pd.DataFrame = silver_window["vol_shares"]
    amount_yuan: pd.DataFrame = silver_window["amount_yuan"]
    turn_pct: pd.DataFrame = silver_window["turn_pct"]
    circ_mv: pd.DataFrame = silver_window["circ_mv"]
    listed_days: pd.DataFrame = silver_window["listed_days"]
    is_st: pd.DataFrame = silver_window["is_st"]
    limit_up_close: pd.DataFrame = silver_window["limit_up_close"]
    limit_down_close: pd.DataFrame = silver_window["limit_down_close"]
    benchmarks_df: pd.DataFrame = silver_window["benchmarks_df"]
    pit_ledger_df: pd.DataFrame = silver_window["pit_ledger_df"]
    list_dates: Mapping[str, pd.Timestamp] = silver_window["list_dates"]
    ind_name_to_id: Mapping[str, int] | None = silver_window["ind_name_to_id"]
    active_bar_mask: np.ndarray = silver_window["active_bar_mask"]

    raw_vwap, vwap_stats = compute_clean_raw_vwap(amount_yuan, vol_shares, raw_close)

    pit_feats, exact_pit_fin_risk, industry_map, ind_id_to_name, pit_audit = (
        build_pit_fundamental_and_industry_panels(
            cal=cal,
            codes=codes,
            pit_ledger_df=pit_ledger_df,
            raw_close=raw_close,
            adj_close=adj_close,
            circ_mv=circ_mv,
            listed_days=listed_days,
            list_dates_override=list_dates,
            industry_dict_override=ind_name_to_id,
            seed_static_industry=seed_static_industry,
        )
    )

    tradable = (amount_yuan > 0) & circ_mv.notna() & (circ_mv > 0) & adj_close.notna() & (adj_close > 0)
    base_elig = (tradable & (~is_st) & (listed_days >= 60)).fillna(False).astype(bool)

    amt_med20 = amount_yuan.rolling(20, min_periods=5).median()
    elig_safe = (
        tradable
        & (~is_st)
        & (listed_days >= 1095)
        & (raw_close >= 2.0)
        & (amt_med20 >= 2e7)
        & (~exact_pit_fin_risk)
    ).fillna(False).astype(bool)

    mv_rank_base = circ_mv.where(base_elig).rank(axis=1, ascending=True, method="first").fillna(999999).astype("int32")
    mv_rank_safe = circ_mv.where(elig_safe).rank(axis=1, ascending=True, method="first").fillna(999999).astype("int32")

    in_bot400 = (elig_safe & (mv_rank_safe <= 400)).astype(bool)
    in_bot800 = (elig_safe & (mv_rank_safe <= 800)).astype(bool)
    in_bot1500 = (elig_safe & (mv_rank_safe <= 1500)).astype(bool)
    pool_bot1000 = (elig_safe & (mv_rank_safe <= 1000)).astype(bool)
    in_train2000 = (base_elig & ((mv_rank_base <= 2000) | in_bot1500)).astype(bool)

    regime_df, bot1000_ret_1d = build_market_regime_table(
        cal=cal,
        adj_close=adj_close,
        amount_yuan=amount_yuan,
        turn_pct=turn_pct,
        limit_up_close=limit_up_close,
        limit_down_close=limit_down_close,
        pool_bot400=in_bot400,
        pool_bot1000=pool_bot1000,
        tradable=tradable,
        benchmarks_df=benchmarks_df,
    )

    if emit_dates is not None:
        emit_idx = pd.DatetimeIndex(pd.to_datetime(emit_dates)).tz_localize(None)
        date_keep = np.isin(cal.values, emit_idx.values)
        emit_positions = np.flatnonzero(date_keep)
        min_emit_pos: int | None = int(emit_positions[0]) if len(emit_positions) > 0 else None
    else:
        date_keep = np.ones(len(cal), dtype=bool)
        min_emit_pos = None

    fg_pv = build_fg_price_vol(adj_close, min_emit_pos=min_emit_pos)
    fg_micro = build_fg_micro_daily(
        raw_open=raw_open,
        raw_high=raw_high,
        raw_low=raw_low,
        raw_close=raw_close,
        adj_open=adj_open,
        adj_close=adj_close,
        raw_vwap=raw_vwap,
        turn_pct=turn_pct,
    )
    fg_liq = build_fg_liquidity_size(
        circ_mv=circ_mv,
        raw_close=raw_close,
        amount_yuan=amount_yuan,
        vol_shares=vol_shares,
        turn_pct=turn_pct,
        adj_close=adj_close,
    )
    fg_sec = build_fg_sector_regime(
        price_vol=fg_pv,
        liquidity_size=fg_liq,
        pit_feats=pit_feats,
        adj_close=adj_close,
        industry_map=industry_map,
        n_industries=(max(ind_id_to_name.keys()) + 1) if ind_id_to_name else 0,
        base_elig=base_elig,
        in_train2000=in_train2000,
        circ_mv=circ_mv,
        bot1000_ret_1d=bot1000_ret_1d,
    )

    group_panels: dict[str, dict[str, pd.DataFrame]] = {
        "fg_price_vol": fg_pv,
        "fg_micro_daily": fg_micro,
        "fg_liquidity_size": fg_liq,
        "fg_pit_fundamental": pit_feats,
        "fg_sector_regime": fg_sec,
    }

    emit_mask_2d = active_bar_mask & date_keep[:, None]
    board_by_col = np.asarray([code_to_board_id(c) for c in codes], dtype=np.int8)
    codes_arr = np.asarray(codes, dtype=object)

    return {
        "cal": cal,
        "codes_arr": codes_arr,
        "board_by_col": board_by_col,
        "emit_mask_2d": emit_mask_2d,
        "date_keep": date_keep,
        "group_panels": group_panels,
        "regime_df": regime_df.loc[date_keep].copy(),
        "universe_panels": {
            "industry_id": industry_map,
            "pit_fin_risk": exact_pit_fin_risk,
            "base_elig": base_elig,
            "elig_safe": elig_safe,
            "mv_rank_base": mv_rank_base,
            "mv_rank_safe": mv_rank_safe,
            "in_bot400": in_bot400,
            "in_bot800": in_bot800,
            "in_bot1500": in_bot1500,
            "in_train2000": in_train2000,
        },
        "ind_id_to_name": ind_id_to_name,
        "pit_audit": pit_audit,
        "vwap_stats": vwap_stats,
    }


def _extract_group_arrow_table(
    cal_ns: np.ndarray,
    codes_arr: np.ndarray,
    row_idx: np.ndarray,
    col_idx: np.ndarray,
    panels: Mapping[str, pd.DataFrame],
    col_order: Sequence[str],
    schema: pa.Schema,
) -> pa.Table:
    """Extract lexicographically sorted ``(date, code)`` Arrow table from 2D panels."""
    arrays: list[pa.Array] = [
        pa.array(cal_ns[row_idx], type=DATE_ARROW_TYPE),
        pa.array(codes_arr[col_idx], type=pa.string()),
    ]
    for col in col_order:
        vals = panels[col].values[row_idx, col_idx].astype(np.float32, copy=False)
        vals = np.where(np.isfinite(vals), vals, np.nan).astype(np.float32, copy=False)
        arrays.append(pa.array(vals, type=pa.float32()))
    return pa.Table.from_arrays(arrays, schema=schema)


def _extract_universe_mask_arrow_table(
    cal_ns: np.ndarray,
    codes_arr: np.ndarray,
    board_by_col: np.ndarray,
    row_idx: np.ndarray,
    col_idx: np.ndarray,
    u_panels: Mapping[str, pd.DataFrame],
) -> pa.Table:
    """Extract row-aligned ``universe_masks`` Arrow table."""
    arrays: list[pa.Array] = [
        pa.array(cal_ns[row_idx], type=DATE_ARROW_TYPE),
        pa.array(codes_arr[col_idx], type=pa.string()),
        pa.array(board_by_col[col_idx], type=pa.int8()),
        pa.array(u_panels["industry_id"].values[row_idx, col_idx].astype(np.int16), type=pa.int16()),
        pa.array(u_panels["pit_fin_risk"].values[row_idx, col_idx].astype(bool), type=pa.bool_()),
        pa.array(u_panels["base_elig"].values[row_idx, col_idx].astype(bool), type=pa.bool_()),
        pa.array(u_panels["elig_safe"].values[row_idx, col_idx].astype(bool), type=pa.bool_()),
        pa.array(u_panels["mv_rank_base"].values[row_idx, col_idx].astype(np.int32), type=pa.int32()),
        pa.array(u_panels["mv_rank_safe"].values[row_idx, col_idx].astype(np.int32), type=pa.int32()),
        pa.array(u_panels["in_bot400"].values[row_idx, col_idx].astype(bool), type=pa.bool_()),
        pa.array(u_panels["in_bot800"].values[row_idx, col_idx].astype(bool), type=pa.bool_()),
        pa.array(u_panels["in_bot1500"].values[row_idx, col_idx].astype(bool), type=pa.bool_()),
        pa.array(u_panels["in_train2000"].values[row_idx, col_idx].astype(bool), type=pa.bool_()),
    ]
    return pa.Table.from_arrays(arrays, schema=UNIVERSE_MASK_SCHEMA)


def _regime_df_to_arrow(regime_df: pd.DataFrame) -> pa.Table:
    reg_out = regime_df.sort_index()
    arrays: list[pa.Array] = [pa.array(reg_out.index.values.astype("datetime64[ns]"), type=DATE_ARROW_TYPE)]
    for col in MARKET_REGIME_COLS:
        vals = reg_out[col].to_numpy(dtype=np.float32, copy=False)
        vals = np.where(np.isfinite(vals), vals, np.nan).astype(np.float32, copy=False)
        arrays.append(pa.array(vals, type=pa.float32()))
    return pa.Table.from_arrays(arrays, schema=MARKET_REGIME_SCHEMA)


def _compute_silver_lineage_sha256(silver_dir: Path, *, hot_year: int = DEFAULT_HOT_YEAR) -> str:
    """Compute deterministic SHA256 fingerprint across all Silver shards feeding the Gold build."""
    s_dir = silver_dir.expanduser().resolve()
    if s_dir.name == "silver" and s_dir.parent.is_dir():
        return HubManifest.scan_hub(s_dir.parent, subdirs=("silver",), hot_year=hot_year).manifest_sha256
    entries = []
    for dirpath, _dirs, files in os.walk(s_dir):
        for fn in sorted(files):
            if fn.startswith(".") or hub_io.TMP_MARK in fn:
                continue
            if fn.endswith((".parquet", ".json")):
                entries.append(inspect_parquet_shard(Path(dirpath) / fn, s_dir, hot_year=hot_year))
    m = HubManifest(hub_root=str(s_dir), hot_year=hot_year, shards=entries)
    return m.compute_manifest_sha256()


# ---------------------------------------------------------------------------
# Public API 1: Full Historical Gold Feature Store Materializer
# ---------------------------------------------------------------------------
def build_all_features(
    silver_dir: Path | str = DEFAULT_SILVER_DIR,
    out_dir: Path | str = DEFAULT_FEATURES_DIR,
    *,
    hot_year: int = DEFAULT_HOT_YEAR,
    start_date: Any = None,
    end_date: Any = None,
    seed_static_industry: bool = True,
) -> dict[str, Any]:
    """Materialize all 5 modular Gold Feature Groups + ``market_regime.parquet`` + ``universe_masks``."""
    t0 = time.perf_counter()
    s_dir = Path(silver_dir).expanduser()
    f_dir = Path(out_dir).expanduser()
    lock_root = f_dir.parent if f_dir.name == "features" else f_dir

    silver_win = load_silver_window(s_dir, start_date=start_date, end_date=end_date)
    computed = _compute_feature_window(silver_win, emit_dates=None, seed_static_industry=seed_static_industry)

    cal: pd.DatetimeIndex = computed["cal"]
    cal_ns = cal.values.astype("datetime64[ns]")
    cal_years = cal.year.to_numpy()
    codes_arr: np.ndarray = computed["codes_arr"]
    board_by_col: np.ndarray = computed["board_by_col"]
    emit_mask_2d: np.ndarray = computed["emit_mask_2d"]
    group_panels: dict[str, dict[str, pd.DataFrame]] = computed["group_panels"]
    u_panels: dict[str, pd.DataFrame] = computed["universe_panels"]
    regime_df: pd.DataFrame = computed["regime_df"]

    unique_years = sorted(int(y) for y in np.unique(cal_years))
    group_bytes: dict[str, int] = {g: 0 for g in FEATURE_GROUP_DIRS}
    group_bytes[UNIVERSE_MASKS_DIRNAME] = 0
    shard_rows_by_year: dict[str, int] = {}
    written_files: list[str] = []

    with hub_io.StoreLock(lock_root, name=".hub_v2_features.lock"):
        f_dir.mkdir(parents=True, exist_ok=True)
        for yr in unique_years:
            yr_date_mask = cal_years == yr
            yr_mask_2d = emit_mask_2d & yr_date_mask[:, None]
            r_idx, c_idx = np.where(yr_mask_2d)
            shard_rows_by_year[str(yr)] = int(len(r_idx))
            fname = shard_filename(yr, hot_year=hot_year)

            for grp_name in FEATURE_GROUP_DIRS:
                cols = FEATURE_GROUP_COLUMNS[grp_name]
                schema = feature_group_schema(grp_name)
                tbl = _extract_group_arrow_table(
                    cal_ns, codes_arr, r_idx, c_idx, group_panels[grp_name], cols, schema
                )
                out_path = f_dir / grp_name / fname
                write_feature_shard_atomic(tbl, out_path, schema=schema)
                if yr < int(hot_year):
                    stale_ytd = f_dir / grp_name / f"year={yr}_ytd.parquet"
                    if stale_ytd.is_file():
                        stale_ytd.unlink()
                group_bytes[grp_name] += int(out_path.stat().st_size)
                written_files.append(str(out_path))

            u_tbl = _extract_universe_mask_arrow_table(cal_ns, codes_arr, board_by_col, r_idx, c_idx, u_panels)
            u_path = f_dir / UNIVERSE_MASKS_DIRNAME / fname
            write_feature_shard_atomic(u_tbl, u_path, schema=UNIVERSE_MASK_SCHEMA)
            if yr < int(hot_year):
                stale_u_ytd = f_dir / UNIVERSE_MASKS_DIRNAME / f"year={yr}_ytd.parquet"
                if stale_u_ytd.is_file():
                    stale_u_ytd.unlink()
            group_bytes[UNIVERSE_MASKS_DIRNAME] += int(u_path.stat().st_size)
            written_files.append(str(u_path))

        reg_path = f_dir / MARKET_REGIME_RELPATH
        reg_tbl = _regime_df_to_arrow(regime_df)
        write_feature_shard_atomic(reg_tbl, reg_path, schema=MARKET_REGIME_SCHEMA)
        reg_bytes = int(reg_path.stat().st_size)
        written_files.append(str(reg_path))

        total_bytes = sum(group_bytes.values()) + reg_bytes
        elapsed = round(time.perf_counter() - t0, 2)
        features_py_sha = compute_file_sha256(Path(__file__).resolve())
        silver_sha = _compute_silver_lineage_sha256(s_dir, hot_year=hot_year)
        meta = {
            "version": "2.0.0",
            "created_at_utc": utc_now_iso(),
            "mode": "build_all_features",
            "features_py_sha256": features_py_sha,
            "silver_manifest_sha256": silver_sha,
            "runtime_seconds": elapsed,
            "silver_dir": str(s_dir),
            "features_dir": str(f_dir),
            "hot_year": int(hot_year),
            "date_range": [str(cal[0].date()), str(cal[-1].date())],
            "n_trading_days": int(len(cal)),
            "n_universe_stocks": int(len(codes_arr)),
            "total_active_rows": int(sum(shard_rows_by_year.values())),
            "rows_by_year": shard_rows_by_year,
            "feature_groups": {g: list(cols) for g, cols in FEATURE_GROUP_COLUMNS.items()},
            "feature_counts_by_group": {g: len(cols) for g, cols in FEATURE_GROUP_COLUMNS.items()},
            "model_features_106": list(MODEL_FEATURES_106),
            "legacy_base42_features": list(LEGACY_BASE42_FEATURES),
            "market_regime_cols": list(MARKET_REGIME_COLS),
            "universe_mask_cols": list(UNIVERSE_MASK_COLS),
            "industry_id_to_name": {str(k): v for k, v in computed["ind_id_to_name"].items()},
            "group_sizes_mb": {k: round(v / 1e6, 3) for k, v in group_bytes.items()},
            "market_regime_size_mb": round(reg_bytes / 1e6, 3),
            "total_size_mb": round(total_bytes / 1e6, 3),
            "pit_audit": computed["pit_audit"],
            "vwap_audit": computed["vwap_stats"],
        }
        hub_io.save_json_atomic(f_dir / FEATURES_META_FILENAME, meta, indent=2)

    return meta


# ---------------------------------------------------------------------------
# Public API 2: Stream-Batch Isomorphic Daily Incremental Updater (< 3s)
# ---------------------------------------------------------------------------
def _resolve_trailing_window_bounds(
    silver_dir: Path,
    target_date: Any,
    lookback_days: int,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Read only the lightweight ``date`` column from recent Silver shards to find ``[win_start, target_dt]``."""
    target_ts = pd.Timestamp(target_date).tz_localize(None)
    eq_dir = silver_dir / SILVER_DOMAIN_RELPATHS["equities"]
    # 140 trading days <= ~250 calendar days; scanning [target_year - 2, target_year] covers long holidays/short tests
    cand_shards = list_shards_for_range(
        eq_dir,
        start=f"{target_ts.year - 2}-01-01",
        end=target_ts,
    )
    if not cand_shards:
        cand_shards = list_shards_for_range(eq_dir)
    if not cand_shards:
        raise FileNotFoundError(f"No Silver equity shards found in {eq_dir}")

    dset = ds.dataset(cand_shards, format="parquet")
    date_type = dset.schema.field("date").type
    flt = build_date_filter(end=target_ts, col="date", field_type=date_type)
    dt_tbl = dset.to_table(columns=["date"], filter=flt)
    if dt_tbl.num_rows == 0:
        raise ValueError(f"No Silver trading dates <= {target_ts.strftime('%Y-%m-%d')} in {eq_dir}")

    uniq_ns = np.unique(pd.to_datetime(dt_tbl.column("date").to_pandas()).values.astype("datetime64[ns]"))
    cal = pd.DatetimeIndex(uniq_ns)
    if cal[-1] != target_ts:
        raise ValueError(
            f"Requested target_date={target_ts.strftime('%Y-%m-%d')} not found in Silver calendar "
            f"(latest <= target_date is {cal[-1].strftime('%Y-%m-%d')})"
        )
    s_idx = max(0, len(cal) - int(lookback_days))
    return cal[s_idx], cal[-1]


def _upsert_arrow_shard_by_date(
    shard_path: Path,
    new_rows_tbl: pa.Table,
    target_dt: pd.Timestamp,
    schema: pa.Schema,
    *,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
) -> int:
    """Idempotently replace any existing ``date == target_dt`` rows and keep strict ``(date, code)`` order."""
    if shard_path.is_file():
        import pyarrow.compute as pc

        existing = pq.read_table(shard_path)
        if existing.schema != schema:
            existing = existing.cast(schema)
        t_scalar = pa.scalar(target_dt, type=DATE_ARROW_TYPE)
        if existing.num_rows > 0:
            max_ex = pc.max(existing.column("date")).as_py()
            if max_ex is not None and pd.Timestamp(max_ex) >= target_dt:
                neq = pc.not_equal(existing.column("date"), t_scalar)
                existing = existing.filter(neq)
        combined = pa.concat_tables([existing, new_rows_tbl])
        if existing.num_rows > 0:
            new_max_ex = pc.max(existing.column("date")).as_py()
            if new_max_ex is not None and pd.Timestamp(new_max_ex) > target_dt:
                df_sorted = combined.to_pandas().sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
                combined = pa.Table.from_pandas(df_sorted, schema=schema, preserve_index=False)
    else:
        combined = new_rows_tbl

    write_feature_shard_atomic(combined, shard_path, schema=schema, compression_level=compression_level)
    return int(combined.num_rows)


def update_daily_features(
    silver_dir: Path | str = DEFAULT_SILVER_DIR,
    out_dir: Path | str = DEFAULT_FEATURES_DIR,
    target_date: Any = None,
    lookback_days: int = 140,
    *,
    hot_year: int | None = None,
    seed_static_industry: bool = True,
) -> dict[str, Any]:
    """Compute ``target_date`` features using trailing ``lookback_days`` and atomically upsert hot shards."""
    if target_date is None:
        raise ValueError("target_date is required for update_daily_features")
    if int(lookback_days) < 5:
        raise ValueError(f"lookback_days must be >= 5, got {lookback_days}")

    t0 = time.perf_counter()
    s_dir = Path(silver_dir).expanduser()
    f_dir = Path(out_dir).expanduser()
    lock_root = f_dir.parent if f_dir.name == "features" else f_dir

    win_start, target_dt = _resolve_trailing_window_bounds(s_dir, target_date, int(lookback_days))
    eff_hot_year = (
        int(hot_year)
        if hot_year is not None
        else min(default_hot_year(lock_root, fallback_year=int(target_dt.year)), int(target_dt.year))
    )

    silver_win = load_silver_window(s_dir, start_date=win_start, end_date=target_dt)
    computed = _compute_feature_window(
        silver_win,
        emit_dates=pd.DatetimeIndex([target_dt]),
        seed_static_industry=seed_static_industry,
    )

    cal_ns = computed["cal"].values.astype("datetime64[ns]")
    codes_arr: np.ndarray = computed["codes_arr"]
    board_by_col: np.ndarray = computed["board_by_col"]
    r_idx, c_idx = np.where(computed["emit_mask_2d"])
    group_panels: dict[str, dict[str, pd.DataFrame]] = computed["group_panels"]
    u_panels: dict[str, pd.DataFrame] = computed["universe_panels"]
    regime_row_df: pd.DataFrame = computed["regime_df"]

    # Determine existing shard filename for target_dt.year if already materialized on disk
    target_yr = int(target_dt.year)
    existing_year_shards = [
        p for p in (f_dir / "fg_price_vol").glob(f"year={target_yr}*.parquet")
        if parse_shard_year(p) is not None and parse_shard_year(p)[0] == target_yr
    ]
    if existing_year_shards:
        fname = sorted(existing_year_shards)[-1].name
    else:
        fname = shard_filename(target_yr, hot_year=eff_hot_year)

    shard_row_counts: dict[str, int] = {}
    with hub_io.StoreLock(lock_root, name=".hub_v2_features.lock"):
        tasks: list[tuple[str, Path, pa.Table, pa.Schema]] = []
        for grp_name in FEATURE_GROUP_DIRS:
            cols = FEATURE_GROUP_COLUMNS[grp_name]
            schema = feature_group_schema(grp_name)
            day_tbl = _extract_group_arrow_table(
                cal_ns, codes_arr, r_idx, c_idx, group_panels[grp_name], cols, schema
            )
            tasks.append((grp_name, f_dir / grp_name / fname, day_tbl, schema))

        u_day_tbl = _extract_universe_mask_arrow_table(cal_ns, codes_arr, board_by_col, r_idx, c_idx, u_panels)
        tasks.append((UNIVERSE_MASKS_DIRNAME, f_dir / UNIVERSE_MASKS_DIRNAME / fname, u_day_tbl, UNIVERSE_MASK_SCHEMA))

        # C++ Zstd Parquet writes release the GIL; parallelizing across the 6 shard files cuts I/O 5x!
        with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            futs = {
                name: pool.submit(
                    _upsert_arrow_shard_by_date,
                    s_path,
                    d_tbl,
                    target_dt,
                    s_schema,
                    compression_level=1,
                )
                for name, s_path, d_tbl, s_schema in tasks
            }
            for name, fut in futs.items():
                shard_row_counts[name] = fut.result()

        # Upsert date-level market_regime.parquet
        reg_path = f_dir / MARKET_REGIME_RELPATH
        new_reg_tbl = _regime_df_to_arrow(regime_row_df)
        if reg_path.is_file():
            ex_reg = pq.read_table(reg_path).cast(MARKET_REGIME_SCHEMA)
            ex_dts = pd.to_datetime(ex_reg.column("date").to_pandas()).values.astype("datetime64[ns]")
            keep = ex_dts != target_dt.to_datetime64()
            if not bool(np.all(keep)):
                ex_reg = ex_reg.filter(pa.array(keep, type=pa.bool_()))
            merged_reg = pa.concat_tables([ex_reg, new_reg_tbl]).combine_chunks()
            m_dts = pd.to_datetime(merged_reg.column("date").to_pandas()).values.astype("datetime64[ns]")
            if len(m_dts) > 1 and not bool(np.all(m_dts[:-1] <= m_dts[1:])):
                reg_pd = merged_reg.to_pandas().sort_values("date", kind="mergesort").reset_index(drop=True)
                merged_reg = pa.Table.from_pandas(reg_pd, schema=MARKET_REGIME_SCHEMA, preserve_index=False)
        else:
            merged_reg = new_reg_tbl
        write_feature_shard_atomic(merged_reg, reg_path, schema=MARKET_REGIME_SCHEMA)

        elapsed = round(time.perf_counter() - t0, 3)
        meta_path = f_dir / FEATURES_META_FILENAME
        prev_meta = hub_io.load_json(meta_path, default={})
        if isinstance(prev_meta, dict):
            prev_meta["features_py_sha256"] = compute_file_sha256(Path(__file__).resolve())
            prev_meta["last_incremental_update"] = {
                "updated_at_utc": utc_now_iso(),
                "target_date": target_dt.strftime("%Y-%m-%d"),
                "window_start": win_start.strftime("%Y-%m-%d"),
                "window_trading_days": int(len(computed["cal"])),
                "emitted_rows": int(len(r_idx)),
                "shard_filename": fname,
                "elapsed_seconds": elapsed,
            }
            dr = prev_meta.get("date_range")
            if isinstance(dr, list) and len(dr) == 2 and target_dt.strftime("%Y-%m-%d") > str(dr[1]):
                dr[1] = target_dt.strftime("%Y-%m-%d")
            hub_io.save_json_atomic(meta_path, prev_meta, indent=2)

    return {
        "ok": True,
        "target_date": target_dt.strftime("%Y-%m-%d"),
        "window_start": win_start.strftime("%Y-%m-%d"),
        "window_trading_days": int(len(computed["cal"])),
        "lookback_days": int(lookback_days),
        "emitted_rows": int(len(r_idx)),
        "shard_filename": fname,
        "shard_row_counts": shard_row_counts,
        "elapsed_seconds": elapsed,
    }


# ---------------------------------------------------------------------------
# Public API 3: Fast Per-Date Cross-Sectional uint8 Rank Mirror (features_u8/)
# ---------------------------------------------------------------------------
def _quantize_float_block_u8_fast(blk: np.ndarray) -> np.ndarray:
    """Fast vectorized 2D NumPy average-tie percentile rank quantization to ``uint8`` for one trading day.

    - ``0``      : ``NaN`` / missing
    - ``1..255`` : per-date cross-sectional average-tie rank linearly mapped into ``[1, 255]``
    """
    n_rows, n_cols = blk.shape
    out = np.zeros((n_rows, n_cols), dtype=np.uint8)
    if n_rows == 0 or n_cols == 0:
        return out
    fin = np.isfinite(blk)
    cnt = np.sum(fin, axis=0)
    if not np.any(cnt > 0):
        return out

    # Sort NaNs (+inf) to bottom of each column in one vectorized 2D mergesort
    filled = np.where(fin, blk, np.inf)
    order = np.argsort(filled, axis=0, kind="mergesort")
    sorted_vals = np.take_along_axis(filled, order, axis=0)

    col_idx = np.arange(n_cols)
    for j in col_idx:
        nv = int(cnt[j])
        if nv <= 0:
            continue
        if nv == 1:
            out[order[0, j], j] = np.uint8(128)
            continue
        sv = sorted_vals[:nv, j]
        # Compute exact average rank for ties in O(nv) vectorized C
        diff_mask = np.empty(nv + 1, dtype=bool)
        diff_mask[0] = True
        diff_mask[1:nv] = sv[1:] != sv[:-1]
        diff_mask[nv] = True
        run_starts = np.flatnonzero(diff_mask)
        if len(run_starts) == nv + 1:
            ranks0 = np.arange(nv, dtype=np.float64)
        else:
            avg_ranks = 0.5 * (run_starts[:-1] + (run_starts[1:] - 1))
            ranks0 = np.repeat(avg_ranks, np.diff(run_starts))
        q = np.clip(np.rint(1.0 + 254.0 * ranks0 / float(nv - 1)), 1.0, 255.0).astype(np.uint8)
        out[order[:nv, j], j] = q
    return out


def _build_single_u8_shard(src_path: Path, dst_path: Path, feat_cols: Sequence[str]) -> int:
    tbl = pq.read_table(src_path)
    n_rows = tbl.num_rows
    u8_fields = [pa.field("date", DATE_ARROW_TYPE), pa.field("code", pa.string())] + [
        pa.field(c, pa.uint8()) for c in feat_cols
    ]
    u8_schema = pa.schema(u8_fields)
    if n_rows == 0:
        empty_tbl = pa.Table.from_arrays([pa.array([], type=f.type) for f in u8_fields], schema=u8_schema)
        write_feature_shard_atomic(empty_tbl, dst_path, schema=u8_schema)
        return 0

    dates_ns = pd.to_datetime(tbl.column("date").to_pandas()).values.astype("datetime64[ns]").astype(np.int64)
    mat_f32 = np.column_stack(
        [tbl.column(c).to_numpy(zero_copy_only=False).astype(np.float32, copy=False) for c in feat_cols]
    )
    q_u8 = np.zeros_like(mat_f32, dtype=np.uint8)

    chg = np.flatnonzero(dates_ns[1:] != dates_ns[:-1]) + 1
    starts = np.concatenate(([0], chg))
    ends = np.concatenate((chg, [n_rows]))
    for s, e in zip(starts, ends):
        q_u8[s:e] = _quantize_float_block_u8_fast(mat_f32[s:e])

    code_str = tbl.column("code")
    if pa.types.is_dictionary(code_str.type):
        import pyarrow.compute as pc

        code_str = pc.cast(code_str, pa.string())

    arrays: list[pa.Array | pa.ChunkedArray] = [tbl.column("date"), code_str]
    for j in range(len(feat_cols)):
        arrays.append(pa.array(q_u8[:, j], type=pa.uint8()))
    out_tbl = pa.Table.from_arrays(arrays, schema=u8_schema)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dict_cols = ["code"] + list(feat_cols)
    tmp = hub_io._tmp_path(dst_path)
    try:
        with open(tmp, "wb") as fh:
            pq.write_table(
                out_tbl,
                fh,
                compression=PARQUET_COMPRESSION,
                compression_level=PARQUET_COMPRESSION_LEVEL,
                use_dictionary=dict_cols,
                write_statistics=True,
            )
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dst_path)
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise
    hub_io._fsync_dir(dst_path.parent)
    return int(dst_path.stat().st_size)


def build_u8_feature_mirror(
    features_dir: Path | str = DEFAULT_FEATURES_DIR,
    out_u8_dir: Path | str = DEFAULT_FEATURES_U8_DIR,
    *,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Materialize per-date ``uint8`` cross-sectional rank mirror (``features_u8/``) for fast Colab sync."""
    t0 = time.perf_counter()
    f_dir = Path(features_dir).expanduser()
    u8_dir = Path(out_u8_dir).expanduser()
    lock_root = u8_dir.parent if u8_dir.name.startswith("features") else u8_dir

    jobs: list[tuple[str, Path, Path, tuple[str, ...]]] = []
    for grp_name in FEATURE_GROUP_DIRS:
        g_src = f_dir / grp_name
        if not g_src.is_dir():
            continue
        cols = FEATURE_GROUP_COLUMNS[grp_name]
        for shard_p in sorted(g_src.glob("year=*.parquet")):
            if parse_shard_year(shard_p) is None:
                continue
            jobs.append((grp_name, shard_p, u8_dir / grp_name / shard_p.name, cols))

    group_bytes: dict[str, int] = {g: 0 for g in FEATURE_GROUP_DIRS}
    with hub_io.StoreLock(lock_root, name=".hub_v2_features_u8.lock"):
        u8_dir.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
            futs = [
                (grp, pool.submit(_build_single_u8_shard, s_p, d_p, cols))
                for grp, s_p, d_p, cols in jobs
            ]
            for grp, fut in futs:
                group_bytes[grp] += int(fut.result())

        # Mirror lightweight universe_masks & market_regime so features_u8/ is self-contained on Colab!
        um_bytes = 0
        um_src = f_dir / UNIVERSE_MASKS_DIRNAME
        if um_src.is_dir():
            (u8_dir / UNIVERSE_MASKS_DIRNAME).mkdir(parents=True, exist_ok=True)
            for sp in sorted(um_src.glob("year=*.parquet")):
                dp = u8_dir / UNIVERSE_MASKS_DIRNAME / sp.name
                tbl_u = pq.read_table(sp)
                write_feature_shard_atomic(tbl_u, dp, schema=UNIVERSE_MASK_SCHEMA)
                um_bytes += int(dp.stat().st_size)

        reg_bytes = 0
        reg_src = f_dir / MARKET_REGIME_RELPATH
        if reg_src.is_file():
            reg_dst = u8_dir / MARKET_REGIME_RELPATH
            write_feature_shard_atomic(pq.read_table(reg_src), reg_dst, schema=MARKET_REGIME_SCHEMA)
            reg_bytes = int(reg_dst.stat().st_size)

        src_meta = hub_io.load_json(f_dir / FEATURES_META_FILENAME, default={})
        tot_bytes = sum(group_bytes.values()) + um_bytes + reg_bytes
        elapsed = round(time.perf_counter() - t0, 2)
        u8_meta = {
            "version": "2.0.0",
            "created_at_utc": utc_now_iso(),
            "mode": "features_u8_per_date_rank_mirror",
            "encoding": "0=NaN, 1..255=strict_per_date_cs_percentile_rank",
            "features_py_sha256": compute_file_sha256(Path(__file__).resolve()),
            "source_features_dir": str(f_dir),
            "source_silver_manifest_sha256": (
                src_meta.get("silver_manifest_sha256") if isinstance(src_meta, dict) else None
            ),
            "runtime_seconds": elapsed,
            "shard_count": len(jobs),
            "group_sizes_mb": {k: round(v / 1e6, 3) for k, v in group_bytes.items()},
            "universe_masks_size_mb": round(um_bytes / 1e6, 3),
            "market_regime_size_mb": round(reg_bytes / 1e6, 3),
            "total_size_mb": round(tot_bytes / 1e6, 3),
        }
        hub_io.save_json_atomic(u8_dir / FEATURES_U8_META_FILENAME, u8_meta, indent=2)

    return u8_meta


def update_daily_u8_mirror(
    features_dir: Path | str = DEFAULT_FEATURES_DIR,
    out_u8_dir: Path | str = DEFAULT_FEATURES_U8_DIR,
    *,
    target_years: Sequence[int] | None = None,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Incrementally update ``features_u8/`` for touched hot year shard(s) + universe_masks & market_regime."""
    t0 = time.perf_counter()
    f_dir = Path(features_dir).expanduser()
    u8_dir = Path(out_u8_dir).expanduser()
    lock_root = u8_dir.parent if u8_dir.name.startswith("features") else u8_dir
    hub_root_cand = f_dir.parent if f_dir.name == "features" else f_dir
    yrs_filter = {int(y) for y in target_years} if target_years else {default_hot_year(hub_root_cand)}

    jobs: list[tuple[str, Path, Path, tuple[str, ...]]] = []
    for grp_name in FEATURE_GROUP_DIRS:
        g_src = f_dir / grp_name
        if not g_src.is_dir():
            continue
        cols = FEATURE_GROUP_COLUMNS[grp_name]
        for shard_p in sorted(g_src.glob("year=*.parquet")):
            yr = parse_shard_year(shard_p)
            if yr is None or yr not in yrs_filter:
                continue
            jobs.append((grp_name, shard_p, u8_dir / grp_name / shard_p.name, cols))

    updated_shards = 0
    with hub_io.StoreLock(lock_root, name=".hub_v2_features_u8.lock"):
        u8_dir.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
            futs = [pool.submit(_build_single_u8_shard, s_p, d_p, cols) for _, s_p, d_p, cols in jobs]
            for fut in futs:
                fut.result()
                updated_shards += 1

        um_src = f_dir / UNIVERSE_MASKS_DIRNAME
        if um_src.is_dir():
            (u8_dir / UNIVERSE_MASKS_DIRNAME).mkdir(parents=True, exist_ok=True)
            for sp in sorted(um_src.glob("year=*.parquet")):
                yr = parse_shard_year(sp)
                if yr is not None and yr in yrs_filter:
                    write_feature_shard_atomic(
                        pq.read_table(sp),
                        u8_dir / UNIVERSE_MASKS_DIRNAME / sp.name,
                        schema=UNIVERSE_MASK_SCHEMA,
                    )

        reg_src = f_dir / MARKET_REGIME_RELPATH
        if reg_src.is_file():
            write_feature_shard_atomic(
                pq.read_table(reg_src),
                u8_dir / MARKET_REGIME_RELPATH,
                schema=MARKET_REGIME_SCHEMA,
            )

        meta_p = u8_dir / FEATURES_U8_META_FILENAME
        prev_meta = hub_io.load_json(meta_p, default={})
        if not isinstance(prev_meta, dict):
            prev_meta = {}
        prev_meta["updated_at_utc"] = utc_now_iso()
        prev_meta["last_incremental_years"] = sorted(yrs_filter)
        prev_meta["last_incremental_shards"] = updated_shards
        prev_meta["last_incremental_runtime_seconds"] = round(time.perf_counter() - t0, 2)
        hub_io.save_json_atomic(meta_p, prev_meta, indent=2)
        return {
            "status": "ok",
            "updated_years": sorted(yrs_filter),
            "updated_shards": updated_shards,
            "runtime_seconds": prev_meta["last_incremental_runtime_seconds"],
        }


__all__ = [
    "ALL_STOCK_FEATURE_COLS",
    "CHINEXT_REFORM_DATE",
    "COLUMN_TO_GROUP",
    "DEFAULT_FEATURES_U8_DIR",
    "FEATURES_META_FILENAME",
    "FEATURES_U8_META_FILENAME",
    "FEATURE_GROUP_COLUMNS",
    "FG_LIQUIDITY_SIZE_COLS",
    "FG_MICRO_DAILY_COLS",
    "FG_PIT_FUNDAMENTAL_COLS",
    "FG_PRICE_VOL_COLS",
    "FG_SECTOR_REGIME_COLS",
    "LEGACY_BASE42_FEATURES",
    "MARKET_REGIME_COLS",
    "MARKET_REGIME_SCHEMA",
    "MICROSTRUCTURE_26_COLS",
    "MODEL_FEATURES_106",
    "UNIVERSE_MASKS_DIRNAME",
    "UNIVERSE_MASK_COLS",
    "UNIVERSE_MASK_SCHEMA",
    "build_all_features",
    "build_fg_liquidity_size",
    "build_fg_micro_daily",
    "build_fg_price_vol",
    "build_fg_sector_regime",
    "build_market_regime_table",
    "build_pit_fundamental_and_industry_panels",
    "build_u8_feature_mirror",
    "code_to_board_id",
    "compute_adj_open",
    "compute_board_limit_pct",
    "compute_clean_raw_vwap",
    "feature_group_schema",
    "load_silver_window",
    "update_daily_features",
    "update_daily_u8_mirror",
    "write_feature_shard_atomic",
]
