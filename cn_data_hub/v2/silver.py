"""Phase 1 Unified Silver Bitemporal Data Lake materializer & daily incremental appender.

Populates ``~/.qlib/hub_v2/silver/`` from strictly read-only verified upstream caches and
supports daily incremental updates via :class:`cn_data_hub.ProviderChain` under :class:`StoreLock`
with atomic ``tmp -> fsync -> os.replace`` commits.

Hard Invariants:
  - **Read-Only Legacy Stores**: NEVER mutates ``~/.qlib/qlib_data/**``, ``~/.qlib/stock_data/**``,
    ``~/.qlib/small_cap_v2_cache/**``, or ``~/.qlib/csi300_v2_cache/**``.
  - **I1 No History Rewrite**: frozen cold shards (``year=2019..2025.parquet``) and committed rows
    ``<= last_date`` in ``year=YYYY_ytd.parquet`` are preserved bit-for-bit on daily append.
  - **I2 Multiplicative Exchange Adjustment**: chains ``adj_close`` from exchange ``preclose`` on
    corporate-action ex-dates (``|preclose - prev_raw| / prev_raw > 1e-4``), else ``raw_close / prev_raw``.
  - **I3 Volume Unit Guard**: rejects bars violating ``0.99 * low <= amount / volume <= 1.01 * high``.
  - **Bitemporal PIT Ledger**: enforces ``first_notice_ts`` append-only recovery + statutory deadline
    fallback (zero ``NOTICE_DATE >= trade_date`` leak) and static-snapshot guard metadata.
"""

from __future__ import annotations

from datetime import date as _date
from datetime import datetime, timedelta
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cn_data_hub import adjust as hub_adjust
from cn_data_hub import calendar as hub_calendar
from cn_data_hub import codes as hub_codes
from cn_data_hub import io as hub_io
from cn_data_hub.chain import ProviderChain
from cn_data_hub.schema import validate_raw_bars
from cn_data_hub.universe import is_st_name

from .bitemporal import append_bitemporal_events, statutory_pit_deadline
from .contract import (
    BENCHMARK_BAR_SCHEMA,
    CBOND_BAR_COLUMNS,
    CBOND_BAR_SCHEMA,
    DEFAULT_HOT_YEAR,
    default_hot_year,
    read_year_shards_dedup_arrow,
    DEFAULT_SILVER_DIR,
    EQUITY_BAR_SCHEMA,
    ETF_BAR_SCHEMA,
    PIT_FUNDAMENTAL_LEDGER_SCHEMA,
    PIT_INTERVAL_SCHEMA,
    SILVER_ASHARE_INTERVALS_RELPATH,
    SILVER_CBONDS_META_RELPATH,
    SILVER_CSI300_INTERVALS_RELPATH,
    SILVER_DOMAIN_RELPATHS,
    SILVER_FIRST_NOTICE_RELPATH,
    SILVER_INDUSTRY_DICT_RELPATH,
    SILVER_PIT_YJBB_RELPATH,
    SILVER_STATIC_SNAPSHOTS_RELPATH,
    list_shards_for_range,
    shard_filename,
    utc_now_iso,
    write_parquet_zstd_atomic,
)

# Read-only default bootstrap source paths
DEFAULT_SMALL_CAP_CACHE_DIR = Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache").expanduser()
DEFAULT_SMALL_CAP_V2_CACHE_DIR = Path("~/.qlib/small_cap_v2_cache").expanduser()
DEFAULT_T0_MULTI_CACHE_DIR = Path("~/.qlib/cn_limit_lab_cache/t0_multi").expanduser()
DEFAULT_CSI300_INSTRUMENTS_PATH = Path("~/.qlib/qlib_data/cn_data_csi300/instruments/csi300.txt").expanduser()

BENCHMARK_CODES: tuple[str, ...] = ("SH000300", "SH000852", "SZ399303")
CHINEXT_REFORM_DATE = pd.Timestamp("2020-08-24")
MAIN_ST_5PCT_END_DATE = pd.Timestamp("2026-07-06")
ANCHOR_TOLERANCE = 0.002  # 0.2% overlap sanity tolerance (I6)
LATE_NOTICE_WINDOW_DAYS = 60

DEFAULT_SILVER_ETF_META: dict[str, dict[str, Any]] = {
    "SH518880": {"name": "华安黄金ETF", "category": "commodity_gold", "is_t0": True, "lim_pct": 0.10},
    "SH513100": {"name": "国泰纳指100ETF", "category": "qdii_us_tech", "is_t0": True, "lim_pct": 0.10},
    "SZ159941": {"name": "广发纳指100ETF", "category": "qdii_us_tech", "is_t0": True, "lim_pct": 0.10},
    "SH513500": {"name": "博时标普500ETF", "category": "qdii_us_broad", "is_t0": True, "lim_pct": 0.10},
    "SH513180": {"name": "华泰柏瑞恒生科技ETF", "category": "qdii_hk_tech", "is_t0": True, "lim_pct": 0.10},
    "SZ159740": {"name": "大成恒生科技ETF", "category": "qdii_hk_tech", "is_t0": True, "lim_pct": 0.10},
    "SH511010": {"name": "国泰5年期国债ETF", "category": "cn_bond", "is_t0": True, "lim_pct": 0.10},
    "SH511260": {"name": "国泰10年期国债ETF", "category": "cn_bond", "is_t0": True, "lim_pct": 0.10},
    "SH510300": {"name": "华泰柏瑞沪深300ETF", "category": "cn_broad", "is_t0": False, "lim_pct": 0.10},
    "SH588000": {"name": "华夏科创50ETF", "category": "cn_growth_20cm", "is_t0": False, "lim_pct": 0.20},
    "SZ159915": {"name": "易方达创业板ETF", "category": "cn_growth_20cm", "is_t0": False, "lim_pct": 0.20},
    "SH512480": {"name": "国联安半导体ETF", "category": "cn_theme", "is_t0": False, "lim_pct": 0.10},
    "SH510880": {"name": "华泰柏瑞红利ETF", "category": "cn_dividend", "is_t0": False, "lim_pct": 0.10},
    "SH510500": {"name": "南方中证500ETF", "category": "cn_broad", "is_t0": False, "lim_pct": 0.10},
    "SH512880": {"name": "国泰中证全指证券公司ETF", "category": "cn_theme", "is_t0": False, "lim_pct": 0.10},
}


def etf_daily_limit_ratio(code: str, trade_ts: pd.Timestamp) -> float:
    """Return daily price-limit ratio for an ETF on ``trade_ts`` (20% for STAR 588* and ChiNext 159915 post-reform)."""
    norm = hub_codes.normalize_code(code)
    if norm.startswith("SH588"):
        return 0.20
    if norm == "SZ159915":
        return 0.20 if trade_ts >= CHINEXT_REFORM_DATE else 0.10
    meta = DEFAULT_SILVER_ETF_META.get(norm)
    if meta is not None and "lim_pct" in meta:
        return float(meta["lim_pct"])
    return 0.10


# ---------------------------------------------------------------------------
# Pure Price, Limit & Volume Helpers (Zero Qlib Dependency)
# ---------------------------------------------------------------------------
def compute_adj_open_panel(
    raw_open: pd.DataFrame,
    raw_close: pd.DataFrame,
    adj_close: pd.DataFrame,
) -> pd.DataFrame:
    """Compute split/dividend adjusted open: ``raw_open * (adj_close / raw_close)``."""
    valid = (raw_open > 0) & (raw_close > 0) & (adj_close > 0)
    af = (adj_close / raw_close.where(raw_close > 0)).replace([np.inf, -np.inf], np.nan)
    return (raw_open * af).where(valid).replace([np.inf, -np.inf], np.nan).astype("float32")


def board_daily_limit_ratio(code: str, trade_ts: pd.Timestamp, is_st: bool) -> float:
    """Return exact A-share board-aware daily price-limit ratio on ``trade_ts`` (delegates to ``cn_data_hub.codes``)."""
    ratio = hub_codes.daily_limit_ratio(code, trade_date=trade_ts, is_st=bool(is_st))
    return 0.0 if ratio is None else float(ratio)


def _normalize_namechange_code(raw: Any, default_exchange: str | None = None) -> str | None:
    """Normalize any A-share code (``688001.SH``, ``SH688001``, ``688001``, ``000001``, ``830799``) to ``SH/SZ/BJXXXXXX``."""
    if raw is None or (isinstance(raw, float) and not math.isfinite(raw)):
        return None
    s = str(raw).strip().upper()
    if not s or s in ("NAN", "NONE"):
        return None
    if "." in s or s.startswith(("SH", "SZ", "BJ")):
        try:
            return hub_codes.normalize_code(s)
        except Exception:
            return None
    digits = "".join(ch for ch in s if ch.isdigit())
    if not digits:
        return None
    six = digits.zfill(6)
    if len(six) != 6:
        return None
    if six.startswith(("60", "68", "90")):
        return f"SH{six}"
    if six.startswith(("00", "30", "20")):
        return f"SZ{six}"
    if six.startswith(("43", "83", "87", "92")):
        return f"BJ{six}"
    if default_exchange:
        return f"{default_exchange.upper()}{six}"
    return None


def _parse_pit_date_series(ser: pd.Series) -> pd.Series:
    """Parse ``YYYYMMDD`` / ``YYYY-MM-DD`` / ``Timestamp`` values into tz-naive ``datetime64[ns]``."""
    if pd.api.types.is_datetime64_any_dtype(ser.dtype):
        out = pd.to_datetime(ser, errors="coerce")
        return out.dt.tz_localize(None) if getattr(out.dt, "tz", None) is not None else out
    s = ser.astype(str).str.strip().replace({"": None, "nan": None, "NaN": None, "None": None, "NaT": None})
    # Strip trailing ".0" from numeric YYYYMMDD floats stored as object/float
    s = s.str.replace(r"\.0$", "", regex=True)
    is_compact8 = s.str.fullmatch(r"\d{8}", na=False)
    out = pd.Series(pd.NaT, index=ser.index, dtype="datetime64[ns]")
    if bool(is_compact8.any()):
        out.loc[is_compact8] = pd.to_datetime(s.loc[is_compact8], format="%Y%m%d", errors="coerce")
    if bool((~is_compact8).any()):
        parsed = pd.to_datetime(s.loc[~is_compact8], errors="coerce")
        if getattr(parsed.dt, "tz", None) is not None:
            parsed = parsed.dt.tz_localize(None)
        out.loc[~is_compact8] = parsed
    return out


def normalize_namechange_df(
    source: Path | str | pd.DataFrame,
    *,
    default_exchange: str | None = None,
) -> pd.DataFrame:
    """Normalize Tushare ``namechange(ts_code, name, start_date, end_date)`` or exchange
    ``(证券代码, 变更日期, 变更后简称)`` records into a unified PIT namechange schema.

    Output columns: ``["code", "name", "start_date", "end_date", "source_kind"]``
    where ``source_kind`` is ``"interval"`` (explicit ``[start_date, end_date]``) or
    ``"event"`` (effective from ``start_date`` until next change).
    """
    cols = ["code", "name", "start_date", "end_date", "source_kind"]
    inferred_exch = default_exchange
    if isinstance(source, (str, Path)):
        p = Path(source).expanduser()
        if not p.is_file():
            return pd.DataFrame(columns=cols)
        if inferred_exch is None:
            lname = p.name.lower()
            if lname.startswith("sh_") or "sse" in lname:
                inferred_exch = "SH"
            elif lname.startswith("sz_") or "szse" in lname:
                inferred_exch = "SZ"
            elif lname.startswith("bj_") or "bse" in lname:
                inferred_exch = "BJ"
        df = pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)
    elif isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        return pd.DataFrame(columns=cols)

    if df is None or df.empty:
        return pd.DataFrame(columns=cols)

    code_col = next((c for c in ("code", "ts_code", "证券代码", "股票代码", "symbol") if c in df.columns), None)
    name_col = next((c for c in ("name", "变更后简称", "ann_name", "new_name", "证券简称", "股票简称") if c in df.columns), None)
    if code_col is None or name_col is None:
        return pd.DataFrame(columns=cols)

    if "start_date" in df.columns:
        start_ser = _parse_pit_date_series(df["start_date"])
        end_ser = (
            _parse_pit_date_series(df["end_date"])
            if "end_date" in df.columns
            else pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
        )
        source_kind = "interval"
    else:
        ev_date_col = next((c for c in ("变更日期", "change_date", "date", "ann_date") if c in df.columns), None)
        if ev_date_col is None:
            return pd.DataFrame(columns=cols)
        start_ser = _parse_pit_date_series(df[ev_date_col])
        end_ser = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
        source_kind = "event"

    codes_norm = [_normalize_namechange_code(v, default_exchange=inferred_exch) for v in df[code_col]]
    names_norm = df[name_col].fillna("").astype(str).str.strip()

    out = pd.DataFrame(
        {
            "code": codes_norm,
            "name": names_norm,
            "start_date": start_ser,
            "end_date": end_ser,
            "source_kind": source_kind,
        }
    )
    out = out.dropna(subset=["code", "start_date"]).reset_index(drop=True)
    return out[cols]


def _is_main_board_one_word_5pct_bar(
    raw_open: float,
    raw_high: float,
    raw_low: float,
    raw_close: float,
    ref_close: float,
) -> bool:
    """Return True if a Main Board bar is a single-day exact one-word ±5% limit bar
    (``open == high == low == close`` and ``|close / ref_close - 1| in [4.8%, 5.2%]``).

    Activates ``is_st`` immediately on the very first ``-5%`` one-word limit-down day upon
    ST capping, preventing backtest engines from mistaking the cap day for an unlocked bar.
    """
    if not (
        math.isfinite(raw_open)
        and math.isfinite(raw_high)
        and math.isfinite(raw_low)
        and math.isfinite(raw_close)
        and math.isfinite(ref_close)
        and raw_close > 0.0
        and ref_close > 0.0
    ):
        return False
    if abs(raw_high - raw_low) > 1e-4 or abs(raw_open - raw_close) > 1e-4:
        return False
    abs_ret = abs(raw_close / ref_close - 1.0)
    return 0.048 <= abs_ret <= 0.052


def build_pit_st_panel_from_namechanges(
    cal: pd.DatetimeIndex,
    codes: Sequence[str],
    namechange_sources: Path | str | pd.DataFrame | Sequence[Path | str | pd.DataFrame] | None = None,
    *,
    raw_open: pd.DataFrame | None = None,
    raw_high: pd.DataFrame | None = None,
    raw_low: pd.DataFrame | None = None,
    raw_close: pd.DataFrame | None = None,
    enable_price_fallback: bool = True,
    return_covered_codes: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, set[str]]:
    """Construct full-market (SH60/SH68/SZ00/SZ30/BJ) strictly PIT ``is_st`` boolean panel.

    Combines:
      1. Exact PIT namechange state machine across all boards (including STAR ``SH68*`` ``*ST``
         and delisting consolidation ``"退"``), supporting both Tushare
         ``namechange(ts_code, name, start_date, end_date)`` and exchange
         ``(证券代码, 变更日期, 变更后简称)`` formats.
      2. Pure-price fallback ONLY for Main Board (``SH60``/``SZ00``) stocks lacking namechange
         records: triggers immediately on a single-day exact one-word ±5% limit bar
         (``open == high == low == close`` and ``|ret| in [4.8%, 5.2%]``) OR ``>= 2`` ±5%
         limit touches in a rolling 40-day window.
    """
    cal_idx = pd.DatetimeIndex(pd.to_datetime(cal)).tz_localize(None)
    code_list = [hub_codes.normalize_code(str(c)) if not str(c).startswith(("SH", "SZ", "BJ")) else str(c) for c in codes]
    code_set = set(code_list)
    n_days = len(cal_idx)

    is_st = pd.DataFrame(False, index=cal_idx, columns=code_list, dtype=bool)
    covered_codes: set[str] = set()
    if n_days == 0 or not code_list:
        return (is_st, covered_codes) if return_covered_codes else is_st

    if namechange_sources is None:
        src_list: list[Any] = []
    elif isinstance(namechange_sources, (str, Path, pd.DataFrame)):
        src_list = [namechange_sources]
    else:
        src_list = list(namechange_sources)

    frames = [normalize_namechange_df(s) for s in src_list]
    frames = [f for f in frames if not f.empty]

    event_pre_gap_end: dict[str, int] = {}

    if frames:
        nc = pd.concat(frames, ignore_index=True)
        nc = nc[nc["code"].isin(code_set)].copy()
        if not nc.empty:
            cal_start = cal_idx[0]
            cal_end = cal_idx[-1]
            # Strictly exclude future events (start_date > cal_end) BEFORE computing covered_codes!
            nc = nc[nc["start_date"] <= cal_end].copy()

        if not nc.empty:
            # Sort chronologically per code; open-ended intervals come after closed ones on same start_date
            nc["_end_is_na"] = nc["end_date"].isna().astype(np.int8)
            nc = nc.sort_values(["code", "start_date", "_end_is_na", "end_date"], kind="mergesort")

            for code_val, grp in nc.groupby("code", sort=False):
                c_str = str(code_val)
                # When both interval (e.g. Tushare namechange) and event (e.g. legacy sz_change_name)
                # sources exist for the same code, prefer interval records so legacy event end_date=NaT
                # cannot clobber closed uncap intervals!
                has_interval = bool((grp["source_kind"] == "interval").any())
                grp_use = grp[grp["source_kind"] == "interval"] if has_interval else grp
                if grp_use.empty:
                    continue

                covered_codes.add(c_str)
                col_st = np.zeros(n_days, dtype=bool)
                if not has_interval:
                    first_s_pos = int(cal_idx.searchsorted(grp_use["start_date"].min(), side="left"))
                    if first_s_pos > 0:
                        event_pre_gap_end[c_str] = first_s_pos

                for row in grp_use.itertuples(index=False):
                    s_dt = row.start_date
                    e_dt = row.end_date
                    if pd.isna(s_dt) or s_dt > cal_end:
                        continue
                    if pd.notna(e_dt) and e_dt < cal_start:
                        continue
                    s_pos = int(cal_idx.searchsorted(s_dt, side="left"))
                    e_pos = int(cal_idx.searchsorted(e_dt, side="right")) if pd.notna(e_dt) else n_days
                    if s_pos < e_pos:
                        col_st[s_pos:e_pos] = is_st_name(str(row.name))
                is_st[c_str] = col_st

    # Pure-price fallback for Main Board (SH60/SZ00) stocks missing namechange records
    # (and pre-first-event gap on event-only tables lacking IPO initial name records)
    if enable_price_fallback and raw_close is not None and raw_high is not None and raw_low is not None:
        fallback_main = [
            c
            for c in code_list
            if c.startswith(("SH60", "SZ00")) and (c not in covered_codes or c in event_pre_gap_end)
        ]
        if fallback_main:
            rc_m = raw_close.reindex(index=cal_idx, columns=fallback_main).astype(np.float64)
            rh_m = raw_high.reindex(index=cal_idx, columns=fallback_main).astype(np.float64)
            rl_m = raw_low.reindex(index=cal_idx, columns=fallback_main).astype(np.float64)
            prev_rc = rc_m.ffill().shift(1)
            r_m = rc_m / prev_rc.where(prev_rc > 0) - 1.0

            hit_5_up = (r_m >= 0.047) & (r_m <= 0.053) & ((rh_m - rc_m).abs() <= 1e-4)
            hit_5_dn = (r_m >= -0.053) & (r_m <= -0.047) & ((rl_m - rc_m).abs() <= 1e-4)
            st_40d_2 = (hit_5_up | hit_5_dn).rolling(40, min_periods=1).sum() >= 2

            if raw_open is not None:
                ro_m = raw_open.reindex(index=cal_idx, columns=fallback_main).astype(np.float64)
                one_word = (
                    rc_m.notna()
                    & (rc_m > 0.0)
                    & ro_m.notna()
                    & rh_m.notna()
                    & rl_m.notna()
                    & ((rh_m - rl_m).abs() <= 1e-4)
                    & ((ro_m - rc_m).abs() <= 1e-4)
                )
                abs_ret = r_m.abs()
                hit_one_word_5 = one_word & (abs_ret >= 0.048) & (abs_ret <= 0.052)
            else:
                hit_one_word_5 = pd.DataFrame(False, index=cal_idx, columns=fallback_main)

            price_st = (st_40d_2 | hit_one_word_5).fillna(False).astype(bool)
            for c in fallback_main:
                if c not in covered_codes:
                    is_st[c] = price_st[c]
                else:
                    gap_end = event_pre_gap_end[c]
                    is_st.iloc[:gap_end, is_st.columns.get_loc(c)] = (
                        is_st.iloc[:gap_end, is_st.columns.get_loc(c)] | price_st[c].iloc[:gap_end]
                    )

    return (is_st, covered_codes) if return_covered_codes else is_st


def compute_board_limit_pct_panel(
    cal: pd.DatetimeIndex,
    codes: Sequence[str],
    is_st: pd.DataFrame,
) -> pd.DataFrame:
    """Vectorized board-aware daily price-limit ratio panel."""
    code_list = list(codes)
    lim = pd.DataFrame(0.10, index=cal, columns=code_list, dtype="float32")
    star_cols = [c for c in code_list if c.startswith("SH68")]
    chinext_cols = [c for c in code_list if c.startswith("SZ30")]
    bj_cols = [c for c in code_list if c.startswith("BJ")]
    main_cols = [c for c in code_list if c.startswith(("SH60", "SZ00"))]
    if star_cols:
        lim[star_cols] = np.float32(0.20)
    if chinext_cols:
        lim.loc[cal >= CHINEXT_REFORM_DATE, chinext_cols] = np.float32(0.20)
    if bj_cols:
        lim[bj_cols] = np.float32(0.30)
    if main_cols:
        main_st = is_st[main_cols].reindex(index=cal).fillna(False).astype(bool)
        pre_reform = pd.Series(cal < MAIN_ST_5PCT_END_DATE, index=cal)
        main_st_5pct = main_st.mul(pre_reform, axis=0)
        lim[main_cols] = lim[main_cols].where(~main_st_5pct, np.float32(0.05))
    return lim


def compute_open_limit_panels(
    raw_open: pd.DataFrame,
    raw_close: pd.DataFrame,
    adj_open: pd.DataFrame,
    adj_close: pd.DataFrame,
    amount_yuan: pd.DataFrame,
    lim_pct: pd.DataFrame,
    *,
    tol: float = 0.002,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute corporate-action-safe ``(limit_up_open, limit_down_open)`` boolean panels."""
    prev_rc = raw_close.ffill().shift(1)
    prev_ac = adj_close.ffill().shift(1)

    af = (adj_close / raw_close.where(raw_close > 0)).replace([np.inf, -np.inf], np.nan)
    prev_af = af.ffill().shift(1)
    is_corp = ((af / prev_af.where(prev_af > 0) - 1.0).abs() >= 0.005).fillna(False)

    trad_open = (amount_yuan > 0) & (raw_open > 0) & (prev_rc > 0)
    up_raw = raw_open >= prev_rc * (1.0 + lim_pct - tol)
    dn_raw = raw_open <= prev_rc * (1.0 - lim_pct + tol)
    up_adj = (adj_open > 0) & (prev_ac > 0) & (adj_open >= prev_ac * (1.0 + lim_pct - tol))
    dn_adj = (adj_open > 0) & (prev_ac > 0) & (adj_open <= prev_ac * (1.0 - lim_pct + tol))

    lu = (trad_open & up_raw.where(~is_corp, up_adj)).fillna(False).astype(bool)
    ld = (trad_open & dn_raw.where(~is_corp, dn_adj)).fillna(False).astype(bool)
    return lu, ld


def validate_bar_volume_guard(df: pd.DataFrame, *, code: str) -> tuple[bool, str]:
    """Verify I3 post-condition: ``low * 0.99 <= amount / volume <= high * 1.01`` on stock bars."""
    if df is None or df.empty or hub_codes.is_index(code):
        return True, ""
    for row in df.itertuples(index=False):
        vol = float(row.volume) if pd.notna(row.volume) else 0.0
        amt = float(row.amount) if pd.notna(row.amount) else 0.0
        low = float(row.low) if pd.notna(row.low) else 0.0
        high = float(row.high) if pd.notna(row.high) else 0.0
        if vol <= 0 or amt <= 0 or low <= 0 or high <= 0 or high < low:
            continue
        vwap = amt / vol
        if not (low * 0.99 <= vwap <= high * 1.01):
            return (
                False,
                f"{code}@{row.date} vwap={vwap:.4f} outside [0.99*low={low * 0.99:.4f}, 1.01*high={high * 1.01:.4f}]",
            )
    return True, ""


def stitch_multiplicative_adj_close(
    df_raw: pd.DataFrame,
    *,
    anchor_date: str | None,
    anchor_raw_close: float | None,
    anchor_adj_close: float | None,
) -> dict[str, float]:
    """Compute multiplicative ``adj_close`` for bars strictly ``> anchor_date`` (Invariant I2).

    When ``anchor_date`` is ``None`` (brand-new IPO), seeds ``adj_close[first] = raw_close[first]``
    and chains subsequent days multiplicatively.
    """
    if df_raw is None or df_raw.empty:
        return {}
    sub = df_raw.sort_values("date")
    if anchor_date is not None:
        sub = sub[sub["date"] > anchor_date]
    if sub.empty:
        return {}

    has_anchor = (
        anchor_date is not None
        and anchor_adj_close is not None
        and math.isfinite(float(anchor_adj_close))
        and float(anchor_adj_close) > 0
    )
    cur_adj: float | None = float(anchor_adj_close) if has_anchor else None
    prev_raw: float = (
        float(anchor_raw_close)
        if (has_anchor and anchor_raw_close is not None and math.isfinite(float(anchor_raw_close)) and float(anchor_raw_close) > 0)
        else float("nan")
    )

    out: dict[str, float] = {}
    for row in sub.itertuples(index=False):
        d = str(row.date)
        rc = float(row.close)
        if not (math.isfinite(rc) and rc > 0):
            continue
        if cur_adj is None:
            cur_adj = rc
            out[d] = cur_adj
            prev_raw = rc
            continue

        pre = float(row.preclose) if hasattr(row, "preclose") and pd.notna(row.preclose) else float("nan")
        if math.isfinite(pre) and pre > 0:
            if math.isfinite(prev_raw) and prev_raw > 0 and abs(pre - prev_raw) / prev_raw <= 1e-4:
                day_mult = rc / prev_raw
            else:
                day_mult = rc / pre
        elif math.isfinite(prev_raw) and prev_raw > 0:
            day_mult = rc / prev_raw
        else:
            continue

        if not (math.isfinite(day_mult) and day_mult > 0):
            continue
        cur_adj = cur_adj * day_mult
        out[d] = cur_adj
        prev_raw = rc

    return out


# ---------------------------------------------------------------------------
# Year-Shard Helper
# ---------------------------------------------------------------------------
def _write_df_by_year_shards(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    schema: pa.Schema,
    hot_year: int = DEFAULT_HOT_YEAR,
) -> dict[str, int]:
    """Split ``df`` (sorted by ``(date, code)``) into cold/hot year Parquet shards atomically."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if df.empty:
        return {}
    work = df.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
    years = pd.to_datetime(work["date"]).dt.year
    shard_counts: dict[str, int] = {}
    for yr in sorted(years.unique().tolist()):
        sub = work.loc[years == yr]
        fn = shard_filename(int(yr), hot_year=hot_year)
        write_parquet_zstd_atomic(sub, out_dir / fn, schema=schema)
        if int(yr) < int(hot_year):
            stale_ytd = out_dir / f"year={int(yr)}_ytd.parquet"
            if stale_ytd.is_file():
                stale_ytd.unlink()
        shard_counts[fn] = int(len(sub))
    return shard_counts


# ---------------------------------------------------------------------------
# 1. Equities Bootstrap & Daily Incremental Appender
# ---------------------------------------------------------------------------
def bootstrap_equities_silver(
    *,
    silver_dir: Path | str = DEFAULT_SILVER_DIR,
    small_cap_cache_dir: Path | str = DEFAULT_SMALL_CAP_CACHE_DIR,
    v2_cache_dir: Path | str | None = DEFAULT_SMALL_CAP_V2_CACHE_DIR,
    hot_year: int = DEFAULT_HOT_YEAR,
    end_date: str | None = None,
    namechange_sources: Path | str | pd.DataFrame | Sequence[Path | str | pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Materialize ``silver/bars_1d/equities/year=*.parquet`` + ``ashare_universe_intervals.parquet``

    Reads ``small_cap_cache/panels/*.parquet`` and ``small_cap_v2_cache/exec_aux_panels/*.parquet``
    strictly READ-ONLY.
    """
    sdir = Path(silver_dir).expanduser()
    cdir = Path(small_cap_cache_dir).expanduser()
    panels_dir = cdir / "panels"
    aux_dir = (Path(v2_cache_dir).expanduser() / "exec_aux_panels") if v2_cache_dir is not None else None

    req_panels = (
        "raw_open",
        "raw_high",
        "raw_low",
        "raw_close",
        "adj_close",
        "vol_shares",
        "amount_yuan",
        "turn_pct",
        "float_shares",
        "circ_mv",
        "listed_days",
        "is_st",
        "limit_up",
        "limit_down",
    )
    panels: dict[str, pd.DataFrame] = {}
    for name in req_panels:
        fp = panels_dir / f"{name}.parquet"
        if not fp.is_file():
            raise FileNotFoundError(f"Missing required read-only panel: {fp}")
        df = pd.read_parquet(fp)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        if end_date is not None:
            df = df.loc[df.index <= pd.Timestamp(end_date)]
        panels[name] = df

    cal = panels["raw_close"].index
    sorted_codes = sorted(str(c) for c in panels["raw_close"].columns)
    for name in req_panels:
        if list(panels[name].columns) != sorted_codes or not panels[name].index.equals(cal):
            panels[name] = panels[name].reindex(index=cal, columns=sorted_codes)

    # Reconcile full-market PIT ST state machine (SH60/SH68/SZ00/SZ30/BJ) + Main Board one-word ±5% fallback
    # so re-bootstrapping Silver never inherits legacy SH68* *ST omissions or first-day -5% cap misses.
    if namechange_sources is not None:
        eff_nc_sources: list[Any] = (
            [namechange_sources]
            if isinstance(namechange_sources, (str, Path, pd.DataFrame))
            else list(namechange_sources)
        )
    else:
        eff_nc_sources = [
            p
            for p in (
                cdir / "st_snapshots" / "namechange.parquet",
                cdir / "st_snapshots" / "sh_change_name.parquet",
                cdir / "st_snapshots" / "sz_change_name.parquet",
                sdir / "pit_ledger" / "namechange.parquet",
                sdir / "pit_ledger" / "sh_change_name.parquet",
                sdir / "pit_ledger" / "sz_change_name.parquet",
            )
            if p.is_file()
        ]

    orig_is_st = panels["is_st"].fillna(False).astype(bool)
    pit_st_df, nc_covered = build_pit_st_panel_from_namechanges(
        cal,
        sorted_codes,
        eff_nc_sources,
        raw_open=panels["raw_open"],
        raw_high=panels["raw_high"],
        raw_low=panels["raw_low"],
        raw_close=panels["raw_close"],
        enable_price_fallback=True,
        return_covered_codes=True,
    )
    reconciled_is_st = orig_is_st.copy()
    for c in sorted_codes:
        if c in nc_covered:
            reconciled_is_st[c] = pit_st_df[c]
        elif c.startswith(("SH60", "SZ00")):
            reconciled_is_st[c] = orig_is_st[c] | pit_st_df[c]
    panels["is_st"] = reconciled_is_st
    changed_st_cols = [c for c in sorted_codes if not reconciled_is_st[c].equals(orig_is_st[c])]

    # Load or derive exec_aux_panels (strictly read-only!)
    if aux_dir is not None and (aux_dir / "adj_open.parquet").is_file():
        adj_open_df = pd.read_parquet(aux_dir / "adj_open.parquet")
        adj_open_df.index = pd.to_datetime(adj_open_df.index).tz_localize(None)
        adj_open_df = adj_open_df.reindex(index=cal, columns=sorted_codes)
    else:
        adj_open_df = compute_adj_open_panel(panels["raw_open"], panels["raw_close"], panels["adj_close"])

    if (
        aux_dir is not None
        and (aux_dir / "limit_up_open.parquet").is_file()
        and (aux_dir / "limit_down_open.parquet").is_file()
    ):
        lu_open_df = pd.read_parquet(aux_dir / "limit_up_open.parquet")
        lu_open_df.index = pd.to_datetime(lu_open_df.index).tz_localize(None)
        lu_open_df = lu_open_df.reindex(index=cal, columns=sorted_codes).fillna(False).astype(bool)

        ld_open_df = pd.read_parquet(aux_dir / "limit_down_open.parquet")
        ld_open_df.index = pd.to_datetime(ld_open_df.index).tz_localize(None)
        ld_open_df = ld_open_df.reindex(index=cal, columns=sorted_codes).fillna(False).astype(bool)
    else:
        lim_pct = compute_board_limit_pct_panel(cal, sorted_codes, panels["is_st"])
        lu_open_df, ld_open_df = compute_open_limit_panels(
            panels["raw_open"],
            panels["raw_close"],
            adj_open_df,
            panels["adj_close"],
            panels["amount_yuan"],
            lim_pct,
        )

    # Refresh close & open limit masks for any columns whose is_st changed after PIT reconciliation
    if changed_st_cols:
        lim_pct_chg = compute_board_limit_pct_panel(cal, changed_st_cols, panels["is_st"][changed_st_cols])
        rc_chg = panels["raw_close"][changed_st_cols]
        rh_chg = panels["raw_high"][changed_st_cols]
        rl_chg = panels["raw_low"][changed_st_cols]
        prev_rc_chg = rc_chg.ffill().shift(1)
        panels["limit_up"] = panels["limit_up"].copy()
        panels["limit_down"] = panels["limit_down"].copy()
        panels["limit_up"][changed_st_cols] = (
            prev_rc_chg.notna()
            & (prev_rc_chg > 0)
            & (rc_chg >= prev_rc_chg * (1.0 + lim_pct_chg - 0.002))
            & (rh_chg <= rc_chg + 1e-4)
        ).fillna(False).astype(bool)
        panels["limit_down"][changed_st_cols] = (
            prev_rc_chg.notna()
            & (prev_rc_chg > 0)
            & (rc_chg <= prev_rc_chg * (1.0 - lim_pct_chg + 0.002))
            & (rl_chg >= rc_chg - 1e-4)
        ).fillna(False).astype(bool)

        lu_open_chg, ld_open_chg = compute_open_limit_panels(
            panels["raw_open"][changed_st_cols],
            rc_chg,
            adj_open_df[changed_st_cols],
            panels["adj_close"][changed_st_cols],
            panels["amount_yuan"][changed_st_cols],
            lim_pct_chg,
        )
        lu_open_df = lu_open_df.copy()
        ld_open_df = ld_open_df.copy()
        lu_open_df[changed_st_cols] = lu_open_chg
        ld_open_df[changed_st_cols] = ld_open_chg

    if aux_dir is not None and (aux_dir / "industry_map.parquet").is_file():
        ind_df = pd.read_parquet(aux_dir / "industry_map.parquet")
        ind_df.index = pd.to_datetime(ind_df.index).tz_localize(None)
        ind_df = ind_df.reindex(index=cal, columns=sorted_codes).fillna(-1).astype(np.int16)
    else:
        ind_df = pd.DataFrame(-1, index=cal, columns=sorted_codes, dtype=np.int16)

    if aux_dir is not None and (aux_dir / "exact_pit_fin_risk.parquet").is_file():
        exact_risk_df = pd.read_parquet(aux_dir / "exact_pit_fin_risk.parquet")
        exact_risk_df.index = pd.to_datetime(exact_risk_df.index).tz_localize(None)
        exact_risk_df = exact_risk_df.reindex(index=cal, columns=sorted_codes).fillna(False).astype(bool)
    else:
        exact_risk_df = pd.DataFrame(False, index=cal, columns=sorted_codes, dtype=bool)

    codes_arr = np.asarray(sorted_codes, dtype=object)
    boards_arr = np.asarray([hub_codes.board(c) for c in sorted_codes], dtype=object)

    # Extract exact active trading intervals per A-share (including delisted end dates)
    rc_all = panels["raw_close"].values
    cal_vals = cal.values.astype("datetime64[ns]")
    max_cal_ts = cal[-1] if len(cal) > 0 else pd.NaT
    iv_codes: list[str] = []
    iv_from: list[np.datetime64] = []
    iv_to: list[Any] = []
    for j, code in enumerate(sorted_codes):
        fin_idx = np.where(np.isfinite(rc_all[:, j]) & (rc_all[:, j] > 0))[0]
        if len(fin_idx) == 0:
            continue
        i_first, i_last = int(fin_idx[0]), int(fin_idx[-1])
        iv_codes.append(code)
        iv_from.append(cal_vals[i_first])
        # Mark delisted / inactive stocks with concrete valid_to if no trade in trailing 60 trading days
        if len(cal) - 1 - i_last >= 60:
            iv_to.append(cal_vals[i_last])
        else:
            iv_to.append(pd.NaT)

    ashare_iv_df = pd.DataFrame(
        {
            "code": iv_codes,
            "valid_from": pd.to_datetime(iv_from),
            "valid_to": pd.to_datetime(iv_to),
            "known_from": pd.to_datetime(iv_from),
            "universe": "ashare_all",
        }
    )
    write_parquet_zstd_atomic(
        ashare_iv_df,
        sdir / SILVER_ASHARE_INTERVALS_RELPATH,
        schema=PIT_INTERVAL_SCHEMA,
    )

    # Materialize year shards directly via zero-DataFrame-melt NumPy -> PyArrow Table construction
    eq_out_dir = sdir / SILVER_DOMAIN_RELPATHS["equities"]
    eq_out_dir.mkdir(parents=True, exist_ok=True)
    years = cal.year
    shard_counts: dict[str, int] = {}
    total_rows = 0

    for yr in sorted(years.unique().tolist()):
        yr_pos = np.where(years == yr)[0]
        yr_dates = cal_vals[yr_pos]

        rc_yr = panels["raw_close"].values[yr_pos]
        ld_yr = panels["listed_days"].values[yr_pos]
        mask = np.isfinite(rc_yr) | (ld_yr > 0)
        d_i, c_j = np.where(mask)
        n_rows = len(d_i)
        if n_rows == 0:
            continue

        rc_1d = rc_yr[d_i, c_j].astype(np.float32, copy=False)
        ac_1d = panels["adj_close"].values[yr_pos][d_i, c_j].astype(np.float32, copy=False)
        with np.errstate(divide="ignore", invalid="ignore"):
            af_1d = np.where((rc_1d > 0) & np.isfinite(rc_1d) & np.isfinite(ac_1d), ac_1d / rc_1d, np.nan).astype(
                np.float32
            )

        tbl = pa.Table.from_arrays(
            [
                pa.array(yr_dates[d_i], type=pa.timestamp("ns")),
                pa.array(codes_arr[c_j], type=pa.string()),
                pa.array(boards_arr[c_j], type=pa.string()),
                pa.array(panels["raw_open"].values[yr_pos][d_i, c_j].astype(np.float32, copy=False), type=pa.float32()),
                pa.array(panels["raw_high"].values[yr_pos][d_i, c_j].astype(np.float32, copy=False), type=pa.float32()),
                pa.array(panels["raw_low"].values[yr_pos][d_i, c_j].astype(np.float32, copy=False), type=pa.float32()),
                pa.array(rc_1d, type=pa.float32()),
                pa.array(adj_open_df.values[yr_pos][d_i, c_j].astype(np.float32, copy=False), type=pa.float32()),
                pa.array(ac_1d, type=pa.float32()),
                pa.array(af_1d, type=pa.float32()),
                pa.array(panels["vol_shares"].values[yr_pos][d_i, c_j].astype(np.float32, copy=False), type=pa.float32()),
                pa.array(panels["amount_yuan"].values[yr_pos][d_i, c_j].astype(np.float32, copy=False), type=pa.float32()),
                pa.array(panels["turn_pct"].values[yr_pos][d_i, c_j].astype(np.float32, copy=False), type=pa.float32()),
                pa.array(panels["float_shares"].values[yr_pos][d_i, c_j].astype(np.float32, copy=False), type=pa.float32()),
                pa.array(panels["circ_mv"].values[yr_pos][d_i, c_j].astype(np.float32, copy=False), type=pa.float32()),
                pa.array(ld_yr[d_i, c_j].astype(np.int32, copy=False), type=pa.int32()),
                pa.array(panels["is_st"].values[yr_pos][d_i, c_j].astype(bool, copy=False), type=pa.bool_()),
                pa.array(lu_open_df.values[yr_pos][d_i, c_j].astype(bool, copy=False), type=pa.bool_()),
                pa.array(ld_open_df.values[yr_pos][d_i, c_j].astype(bool, copy=False), type=pa.bool_()),
                pa.array(panels["limit_up"].values[yr_pos][d_i, c_j].astype(bool, copy=False), type=pa.bool_()),
                pa.array(panels["limit_down"].values[yr_pos][d_i, c_j].astype(bool, copy=False), type=pa.bool_()),
                pa.array(ind_df.values[yr_pos][d_i, c_j].astype(np.int16, copy=False), type=pa.int16()),
                pa.array(exact_risk_df.values[yr_pos][d_i, c_j].astype(bool, copy=False), type=pa.bool_()),
            ],
            schema=EQUITY_BAR_SCHEMA,
        )
        fn = shard_filename(int(yr), hot_year=hot_year)
        write_parquet_zstd_atomic(tbl, eq_out_dir / fn, schema=EQUITY_BAR_SCHEMA)
        if int(yr) < int(hot_year):
            stale_ytd = eq_out_dir / f"year={int(yr)}_ytd.parquet"
            if stale_ytd.is_file():
                stale_ytd.unlink()
        shard_counts[fn] = int(n_rows)
        total_rows += int(n_rows)

    return {
        "domain": "equities",
        "n_stocks": len(sorted_codes),
        "n_trading_days": len(cal),
        "min_date": cal[0].strftime("%Y-%m-%d") if len(cal) else None,
        "max_date": max_cal_ts.strftime("%Y-%m-%d") if len(cal) else None,
        "total_rows": total_rows,
        "shards": shard_counts,
    }


def _ms_cn(day: str) -> int:
    d = datetime.fromisoformat(day).replace(tzinfo=hub_calendar.CN_TZ)
    return int(d.timestamp() * 1000)


def _ms_to_date_cn(series: pd.Series) -> pd.Series:
    return (
        pd.to_datetime(series.astype("int64"), unit="ms", utc=True)
        .dt.tz_convert("Asia/Shanghai")
        .dt.strftime("%Y-%m-%d")
    )


def _find_hithink_provider(hub_chain: ProviderChain) -> Any | None:
    for p in getattr(hub_chain, "providers", ()):
        if getattr(p, "name", "") == "hithink" and callable(getattr(p, "_api", None)):
            try:
                if p.available():
                    return p
            except Exception:
                continue
    return None


def _fetch_hithink_etf_dividends(hp: Any, ths_code: str) -> list[dict[str, float | str]]:
    """Fetch cash dividend corporate actions for ``ths_code`` from Hithink ``/api/fund/corporate-actions/dividends``."""
    try:
        div_data = hp._api("/api/fund/corporate-actions/dividends", {"thscode": ths_code})
    except Exception:
        return []
    items = (div_data or {}).get("item") or []
    actions: list[dict[str, float | str]] = []
    for it in items:
        ex_ms = it.get("ex_dividend_date_ms")
        per10 = it.get("per_ten_cash_before_tax")
        if ex_ms is None or per10 is None:
            continue
        try:
            div_ps = float(per10) / 10.0
            ex_dt = _ms_to_date_cn(pd.Series([int(ex_ms)])).iloc[0]
        except Exception:
            continue
        if math.isfinite(div_ps) and div_ps > 0 and ex_dt:
            actions.append({"ex_date": str(ex_dt), "div_ps": div_ps, "bonus_ps": 0.0, "rights_ps": 0.0, "rights_px": 0.0})
    return actions


SINA_KLINE_URL = "https://quotes.sina.cn/cn/api/jsonp_v2.php/var%20_x=/CN_MarketDataService.getKLineData"


def _fetch_sina_etf_daily_bars_fallback(
    code: str,
    start: str,
    end: str,
    now_dt: datetime,
    *,
    http_get: Any = None,
    timeout: float = 10.0,
) -> pd.DataFrame:
    """Unadjusted ETF daily bar fallback using Sina ``getKLineData`` (``scale=240``, 3-decimal raw OHLCV).

    Unlike Hithink ``/api/fund/market/historical`` (which returns forward-adjusted ``qfq`` prices that
    mismatch ``raw_close`` anchors on any ETF with historical splits or dividends), Sina ``scale=240``
    returns strictly unadjusted exchange OHLCV bars.
    """
    import json
    import requests

    tx_sym = hub_codes.to_tencent(code)
    fetch_start = (_date.fromisoformat(start) - timedelta(days=25)).isoformat()
    try:
        cal_days = max(20, (_date.fromisoformat(end) - _date.fromisoformat(fetch_start)).days + 10)
    except ValueError:
        cal_days = 60
    datalen = min(1023, max(30, cal_days))

    if http_get is not None:
        text = http_get(
            SINA_KLINE_URL,
            {"symbol": tx_sym, "scale": "240", "ma": "no", "datalen": str(datalen)},
            timeout,
        )
    else:
        resp = requests.get(
            SINA_KLINE_URL,
            params={"symbol": tx_sym, "scale": "240", "ma": "no", "datalen": str(datalen)},
            headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn/"},
            timeout=timeout,
        )
        resp.raise_for_status()
        text = resp.text

    lbr = text.find("[")
    rbr = text.rfind("]")
    if lbr < 0 or rbr <= lbr:
        return pd.DataFrame()
    items = json.loads(text[lbr : rbr + 1])
    if not isinstance(items, list) or not items:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for it in items:
        if not isinstance(it, Mapping):
            continue
        d_str = str(it.get("day") or "").strip()[:10]
        if not d_str or d_str < fetch_start or d_str > end:
            continue
        if not hub_calendar.is_bar_final(d_str, now_dt, True):
            continue
        try:
            op = float(it["open"])
            hi = float(it["high"])
            lo = float(it["low"])
            cl = float(it["close"])
            vol = float(it["volume"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(cl) and cl > 0 and math.isfinite(vol) and vol > 0):
            continue
        raw_amt = it.get("amount")
        try:
            amt = float(raw_amt) if raw_amt is not None else float("nan")
        except (TypeError, ValueError):
            amt = float("nan")
        if not (math.isfinite(amt) and amt > 0):
            amt = ((op + hi + lo + cl) * 0.25) * vol
        rows.append(
            {
                "date": d_str,
                "open": op if (math.isfinite(op) and op > 0) else cl,
                "high": hi if (math.isfinite(hi) and hi > 0) else cl,
                "low": lo if (math.isfinite(lo) and lo > 0) else cl,
                "close": cl,
                "preclose": np.nan,
                "volume": vol,
                "amount": amt,
                "source": "sina_etf_1d",
                "preclose_source": "",
                "is_final": True,
            }
        )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    df = hub_adjust.derive_preclose(df, [])
    df = df[df["date"] >= start].reset_index(drop=True)
    return validate_raw_bars(df) if not df.empty else pd.DataFrame()


def _fetch_hithink_etf_bars_fallback(
    hp: Any,
    code: str,
    start: str,
    end: str,
    now_dt: datetime,
) -> pd.DataFrame:
    """Fallback ETF daily bar fetcher using Hithink ``/api/fund/market/historical`` + dividend ex-rights preclose."""
    ths_code = hub_codes.to_ths(code)
    fetch_start = (_date.fromisoformat(start) - timedelta(days=20)).isoformat()
    data = hp._api(
        "/api/fund/market/historical",
        {"thscode": ths_code, "interval": "1d", "start": _ms_cn(fetch_start), "end": _ms_cn(end) + 86_400_000 - 1},
    )
    items = (data or {}).get("item") or []
    if not items:
        return pd.DataFrame()
    raw = pd.DataFrame(items)
    dates = _ms_to_date_cn(raw["date_ms"])
    df = pd.DataFrame(
        {
            "date": dates,
            "open": pd.to_numeric(raw["open_price"], errors="coerce"),
            "high": pd.to_numeric(raw["high_price"], errors="coerce"),
            "low": pd.to_numeric(raw["low_price"], errors="coerce"),
            "close": pd.to_numeric(raw["close_price"], errors="coerce"),
            "preclose": np.nan,
            "volume": pd.to_numeric(raw["volume"], errors="coerce"),
            "amount": pd.to_numeric(raw["turnover"], errors="coerce"),
            "source": "hithink_fund",
            "preclose_source": "",
            "is_final": [hub_calendar.is_bar_final(str(d), now_dt, True) for d in dates],
        }
    )
    df = df[df["is_final"] & (df["close"] > 0) & (df["volume"] > 0) & (df["date"] <= end)].copy()
    if df.empty:
        return pd.DataFrame()
    actions = _fetch_hithink_etf_dividends(hp, ths_code)
    df = hub_adjust.derive_preclose(df, actions)
    df = df[df["date"] >= start].reset_index(drop=True)
    return validate_raw_bars(df) if not df.empty else pd.DataFrame()


def _enrich_etf_dividends_from_hithink(hp: Any | None, code: str, df_b: pd.DataFrame, start: str) -> pd.DataFrame:
    if hp is None or df_b is None or df_b.empty:
        return df_b
    new_mask = (df_b["date"] > start) & (df_b["preclose_source"] == "prev_close")
    if not new_mask.any():
        return df_b
    actions = _fetch_hithink_etf_dividends(hp, hub_codes.to_ths(code))
    if not actions:
        return df_b
    by_ex = {str(a["ex_date"]): float(a["div_ps"]) for a in actions if float(a.get("div_ps", 0.0)) > 0}
    if not by_ex:
        return df_b
    df_sorted = df_b.sort_values("date").reset_index(drop=True)
    for idx_i in range(len(df_sorted)):
        d_s = str(df_sorted.at[idx_i, "date"])
        if d_s <= start or str(df_sorted.at[idx_i, "preclose_source"]) != "prev_close":
            continue
        div_ps = by_ex.get(d_s, 0.0)
        if div_ps > 0 and idx_i > 0:
            prev_c = float(df_sorted.at[idx_i - 1, "close"])
            ex_pre = hub_adjust.ex_rights_preclose(prev_c, div_ps=div_ps)
            if ex_pre is not None and ex_pre > 0:
                df_sorted.at[idx_i, "preclose"] = ex_pre
                df_sorted.at[idx_i, "preclose_source"] = "corp_action"
    return df_sorted


def _fetch_etf_bars_with_hithink_enrichment(
    hub_chain: ProviderChain,
    etf_codes: Sequence[str],
    start: str,
    end: str,
    *,
    sina_daily_fetcher: Any = None,
    confirmed_session_dt: str = "",
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Fetch ETF raw daily bars via ``hub_chain.daily_bars`` with unadjusted Sina fallback & Hithink dividend enrichment.

    When ``TencentProvider`` lags on finalizing ``row[9]`` at ``16:50 CST`` for a subset of ETFs,
    backfills missing trailing trading days from unadjusted Sina ``scale=240`` daily bars first
    so split/dividend ETFs never trip ``etf_anchor_mismatch`` on forward-adjusted Hithink bars.
    """
    res = hub_chain.daily_bars(list(etf_codes), start, end)
    bars_out: dict[str, pd.DataFrame] = {k: v.copy() for k, v in res.bars.items() if v is not None and not v.empty}
    failed_out: dict[str, str] = dict(res.failed)

    hp = _find_hithink_provider(hub_chain)
    now_dt = hub_chain._now()
    has_live_tencent = any(getattr(p, "name", "") == "tencent" for p in getattr(hub_chain, "providers", ()))
    use_sina_fb = (sina_daily_fetcher is not None) or has_live_tencent
    sina_fn = sina_daily_fetcher or _fetch_sina_etf_daily_bars_fallback

    # Confirmed latest session observed across store / equity append / any ETF returned by primary chain
    confirmed_max_dt = max(
        [confirmed_session_dt, *(str(df_v["date"].max()) for df_v in bars_out.values() if not df_v.empty)],
        default="",
    )

    for code in etf_codes:
        df_b = bars_out.get(code)
        needs_tail = (
            df_b is not None
            and not df_b.empty
            and bool(confirmed_max_dt)
            and str(df_b["date"].max()) < confirmed_max_dt
        )
        if (df_b is None or df_b.empty or needs_tail) and use_sina_fb:
            try:
                sn_df = sina_fn(code, start, end, now_dt)
            except Exception as exc:
                sn_df = pd.DataFrame()
                if (df_b is None or df_b.empty) and code not in failed_out:
                    failed_out[code] = f"sina_etf_1d:{type(exc).__name__}"
            if sn_df is not None and not sn_df.empty:
                if df_b is None or df_b.empty:
                    df_b = sn_df
                else:
                    cur_max = str(df_b["date"].max())
                    tail_sn = sn_df[sn_df["date"] > cur_max].copy()
                    if not tail_sn.empty:
                        prev_c = float(df_b.sort_values("date").iloc[-1]["close"])
                        tail_sn = tail_sn.sort_values("date").reset_index(drop=True)
                        tail_sn.at[0, "preclose"] = prev_c
                        tail_sn.at[0, "preclose_source"] = "prev_close"
                        df_b = validate_raw_bars(pd.concat([df_b, tail_sn], ignore_index=True))
                bars_out[code] = df_b
                failed_out.pop(code, None)

        if (df_b is None or df_b.empty) and hp is not None and (not has_live_tencent):
            try:
                fb_df = _fetch_hithink_etf_bars_fallback(hp, code, start, end, now_dt)
            except Exception as exc:
                if code not in failed_out:
                    failed_out[code] = f"hithink_fund:{type(exc).__name__}"
                continue
            if not fb_df.empty:
                bars_out[code] = fb_df
                failed_out.pop(code, None)
            continue

        if df_b is not None and not df_b.empty:
            bars_out[code] = _enrich_etf_dividends_from_hithink(hp, code, df_b, start)

    return bars_out, failed_out


def _append_benchmarks_unlocked(
    hub_chain: ProviderChain,
    sdir: Path,
    end_dt: str,
) -> dict[str, Any]:
    """Append benchmark rows strictly ``> b_last`` into ``bars_1d/benchmarks.parquet`` (caller holds StoreLock)."""
    bench_path = sdir / SILVER_DOMAIN_RELPATHS["benchmarks"]
    if not bench_path.is_file():
        return {"status": "skipped_no_benchmarks", "last_date": None, "appended_dates": [], "appended_rows": 0}

    ex_bench = pq.read_table(bench_path).to_pandas()
    ex_bench["date"] = pd.to_datetime(ex_bench["date"]).dt.tz_localize(None)
    b_last = pd.Timestamp(ex_bench["date"].max()).strftime("%Y-%m-%d") if not ex_bench.empty else "1990-01-01"
    if end_dt <= b_last:
        return {"status": "up_to_date", "last_date": b_last, "appended_dates": [], "appended_rows": 0}

    b_res = hub_chain.daily_bars(list(BENCHMARK_CODES), b_last, end_dt)
    b_rows: list[dict[str, Any]] = []
    for b_code, b_df in b_res.bars.items():
        if b_df is None or b_df.empty:
            continue
        for r in b_df[(b_df["date"] > b_last) & (b_df["date"] <= end_dt)].itertuples(index=False):
            b_rows.append(
                {
                    "date": pd.Timestamp(str(r.date)),
                    "code": hub_codes.normalize_code(b_code),
                    "open": np.float32(r.open),
                    "high": np.float32(r.high),
                    "low": np.float32(r.low),
                    "close": np.float32(r.close),
                    "vol_shares": np.float32(r.volume),
                    "amount_yuan": np.float32(r.amount) if pd.notna(r.amount) else np.float32(np.nan),
                    "turn_pct": np.float32(np.nan),
                }
            )
    if not b_rows:
        return {"status": "up_to_date", "last_date": b_last, "appended_dates": [], "appended_rows": 0}

    b_add = pd.DataFrame(b_rows)
    b_dates = sorted(b_add["date"].dt.strftime("%Y-%m-%d").unique().tolist())
    b_merged = (
        pd.concat([ex_bench, b_add], ignore_index=True)
        .sort_values(["date", "code"], kind="mergesort")
        .reset_index(drop=True)
    )
    write_parquet_zstd_atomic(b_merged, bench_path, schema=BENCHMARK_BAR_SCHEMA)
    return {
        "status": "appended",
        "previous_last_date": b_last,
        "last_date": b_dates[-1],
        "appended_dates": b_dates,
        "appended_rows": len(b_rows),
    }


def _append_etfs_unlocked(
    hub_chain: ProviderChain,
    sdir: Path,
    end_dt: str,
    *,
    etf_codes: Sequence[str] | None = None,
    hot_year: int | None = None,
    sina_daily_fetcher: Any = None,
    confirmed_session_dt: str = "",
) -> dict[str, Any]:
    """Incrementally append ETF daily bars strictly ``> code_last_date`` per ETF into ``silver/bars_1d/etfs/`` (caller holds StoreLock)."""
    etf_dir = sdir / SILVER_DOMAIN_RELPATHS["etfs"]
    etf_warnings: list[str] = []
    shards = list_shards_for_range(etf_dir)
    if not shards:
        return {
            "status": "skipped_no_etf_shards",
            "last_date": None,
            "appended_dates": [],
            "appended_rows": 0,
            "touched_shards": [],
            "warnings": etf_warnings,
        }

    tail_shards = shards[-3:] if len(shards) >= 3 else shards
    tail_df = read_year_shards_dedup_arrow(tail_shards).to_pandas()
    tail_df["date"] = pd.to_datetime(tail_df["date"]).dt.tz_localize(None)
    tail_df = tail_df.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)

    etf_last_ts = pd.Timestamp(tail_df["date"].max())
    etf_last_date_str = etf_last_ts.strftime("%Y-%m-%d")

    if etf_codes is not None:
        target_etfs = sorted({hub_codes.normalize_code(c) for c in etf_codes})
    else:
        target_etfs = sorted(tail_df["code"].astype(str).unique().tolist())

    if not target_etfs:
        return {
            "status": "up_to_date",
            "last_date": etf_last_date_str,
            "appended_dates": [],
            "appended_rows": 0,
            "touched_shards": [],
            "warnings": etf_warnings,
        }

    eff_hot_year = int(hot_year) if hot_year is not None else default_hot_year(sdir.parent if sdir.name == "silver" else sdir)
    hot_floor_str = f"{eff_hot_year:04d}-01-01"
    hot_floor_ts = pd.Timestamp(hot_floor_str)

    # Reference hot-year trading calendar from equities (plus any hot-year dates already in ETF store)
    # to detect and heal internal hot-shard holes caused by partial finality updates!
    eq_dir = sdir / SILVER_DOMAIN_RELPATHS["equities"]
    eq_hot_shards = list_shards_for_range(eq_dir, start=hot_floor_str, end=end_dt)
    ref_cal_set: set[str] = set(
        tail_df.loc[(tail_df["date"] >= hot_floor_ts) & (tail_df["date"] <= pd.Timestamp(end_dt)), "date"]
        .dt.strftime("%Y-%m-%d")
        .tolist()
    )
    if eq_hot_shards:
        eq_dt_tbl = read_year_shards_dedup_arrow(eq_hot_shards, columns=["date"])
        eq_dts = pd.to_datetime(eq_dt_tbl.column("date").to_pandas()).dt.tz_localize(None).dropna()
        eq_dts = eq_dts[(eq_dts >= hot_floor_ts) & (eq_dts <= pd.Timestamp(end_dt))]
        ref_cal_set.update(eq_dts.dt.strftime("%Y-%m-%d").tolist())
    ref_hot_cal_strs = sorted(ref_cal_set)

    def _extract_anchor_dict(grp_sub: pd.DataFrame) -> dict[str, Any]:
        last_row = grp_sub.iloc[-1]
        valid_px = grp_sub.loc[
            grp_sub["raw_close"].notna()
            & (grp_sub["raw_close"] > 0)
            & grp_sub["adj_close"].notna()
            & (grp_sub["adj_close"] > 0)
        ]
        if not valid_px.empty:
            px_row = valid_px.iloc[-1]
            anc_dt = pd.Timestamp(px_row["date"]).strftime("%Y-%m-%d")
            anc_rc = float(px_row["raw_close"])
            anc_ac = float(px_row["adj_close"])
        else:
            anc_dt, anc_rc, anc_ac = None, None, None
        c_last_ts = pd.Timestamp(last_row["date"])
        return {
            "anchor_date": anc_dt,
            "anchor_raw_close": anc_rc,
            "anchor_adj_close": anc_ac,
            "last_date": c_last_ts,
            "last_date_str": c_last_ts.strftime("%Y-%m-%d"),
            "last_listed_days": int(last_row["listed_days"]),
            "name": str(last_row["name"] or ""),
            "category": str(last_row["category"] or ""),
            "is_t0": bool(last_row["is_t0"]),
            "true_list_date": str(last_row["true_list_date"] or ""),
        }

    # Per-ETF last_date, internal hot-shard gap detection & pre-gap anchor tracking
    anchors: dict[str, dict[str, Any]] = {}
    internal_gaps_by_code: dict[str, list[str]] = {}
    by_code_groups: dict[str, pd.DataFrame] = {}
    for code_val, grp in tail_df.groupby("code", sort=False):
        c_str = str(code_val)
        by_code_groups[c_str] = grp
        anc_tail = _extract_anchor_dict(grp)
        anchors[c_str] = anc_tail
        if ref_hot_cal_strs:
            c_last_str = str(anc_tail["last_date_str"])
            c_first_str = pd.Timestamp(grp.iloc[0]["date"]).strftime("%Y-%m-%d")
            c_list_str = str(anc_tail["true_list_date"] or c_first_str)
            c_hot_start = max(hot_floor_str, c_list_str, c_first_str)
            c_hot_present = set(
                grp.loc[grp["date"] >= hot_floor_ts, "date"].dt.strftime("%Y-%m-%d").tolist()
            )
            c_gaps = [
                d for d in ref_hot_cal_strs if (c_hot_start <= d < c_last_str) and (d not in c_hot_present)
            ]
            if c_gaps:
                internal_gaps_by_code[c_str] = c_gaps

    etfs_to_fetch = [
        c
        for c in target_etfs
        if (c not in anchors)
        or (str(anchors[c]["last_date_str"]) < end_dt)
        or bool(internal_gaps_by_code.get(c))
    ]
    if not etfs_to_fetch:
        return {
            "status": "up_to_date",
            "last_date": etf_last_date_str,
            "appended_dates": [],
            "appended_rows": 0,
            "touched_shards": [],
            "warnings": etf_warnings,
        }

    fetch_start_candidates: list[str] = []
    for c in etfs_to_fetch:
        if c in internal_gaps_by_code and c in by_code_groups:
            first_gap = internal_gaps_by_code[c][0]
            pre_grp = by_code_groups[c].loc[by_code_groups[c]["date"] < pd.Timestamp(first_gap)]
            if not pre_grp.empty:
                fetch_start_candidates.append(pd.Timestamp(pre_grp.iloc[-1]["date"]).strftime("%Y-%m-%d"))
            else:
                fetch_start_candidates.append(first_gap)
        elif c in anchors:
            fetch_start_candidates.append(str(anchors[c]["anchor_date"] or anchors[c]["last_date_str"]))
    fetch_start_str = min(fetch_start_candidates) if fetch_start_candidates else etf_last_date_str

    eff_confirmed_dt = max(str(confirmed_session_dt or ""), min(str(end_dt), etf_last_date_str))
    etf_bars, etf_failed = _fetch_etf_bars_with_hithink_enrichment(
        hub_chain,
        etfs_to_fetch,
        fetch_start_str,
        end_dt,
        sina_daily_fetcher=sina_daily_fetcher,
        confirmed_session_dt=eff_confirmed_dt,
    )
    for f_code, f_err in sorted(etf_failed.items()):
        etf_warnings.append(f"etf_provider_failed:{f_code}:{f_err}")

    new_etf_records: list[dict[str, Any]] = []
    healed_floor_by_code: dict[str, pd.Timestamp] = {}
    for code in etfs_to_fetch:
        df_raw = etf_bars.get(code)
        anc = anchors.get(code)
        if df_raw is None or df_raw.empty:
            continue

        raw_date_set = set(df_raw["date"].astype(str).tolist())
        recov_gaps = [
            d for d in internal_gaps_by_code.get(code, []) if (d in raw_date_set) and (hot_floor_str <= d <= end_dt)
        ]
        first_heal_str: str | None = recov_gaps[0] if recov_gaps else None
        if first_heal_str is not None and code in by_code_groups:
            pre_grp = by_code_groups[code].loc[by_code_groups[code]["date"] < pd.Timestamp(first_heal_str)]
            anc = _extract_anchor_dict(pre_grp) if not pre_grp.empty else None

        anc_dt = anc["anchor_date"] if anc is not None else None
        anc_rc = anc["anchor_raw_close"] if anc is not None else None
        anc_ac = anc["anchor_adj_close"] if anc is not None else None
        code_last_str = str(anc["last_date_str"]) if anc is not None else "1900-01-01"

        # I6 Anchor overlap sanity check (3-decimal ETF tick tolerance max(1.5e-3, ANCHOR_TOLERANCE * anc_rc))
        if anc_dt is not None and anc_rc is not None and anc_rc > 0:
            ov = df_raw[df_raw["date"] == anc_dt]
            if not ov.empty:
                prov_rc = float(ov.iloc[-1]["close"])
                abs_tol = max(1.5e-3, ANCHOR_TOLERANCE * anc_rc)
                if abs(prov_rc - anc_rc) > abs_tol:
                    etf_warnings.append(
                        f"etf_anchor_mismatch:{code}@{anc_dt}:prov={prov_rc:.4f}:store={anc_rc:.4f}"
                    )
                    continue

        if first_heal_str is not None:
            sub_new = df_raw[(df_raw["date"] >= first_heal_str) & (df_raw["date"] <= end_dt)].sort_values("date")
        else:
            sub_new = df_raw[(df_raw["date"] > code_last_str) & (df_raw["date"] <= end_dt)].sort_values("date")
        if sub_new.empty:
            continue

        # I3 Volume unit guard
        vol_ok, vol_err = validate_bar_volume_guard(sub_new, code=code)
        if not vol_ok:
            etf_warnings.append(f"etf_volume_guard_rejected:{vol_err}")
            continue
        if first_heal_str is not None:
            healed_floor_by_code[code] = pd.Timestamp(first_heal_str)

        # I2 Smooth multiplicative chaining onto latest existing adj_close / raw_close ratio
        stitched = stitch_multiplicative_adj_close(
            df_raw[df_raw["date"] <= end_dt],
            anchor_date=anc_dt,
            anchor_raw_close=anc_rc,
            anchor_adj_close=anc_ac,
        )

        prev_rc = float(anc_rc) if (anc_rc is not None and math.isfinite(anc_rc) and anc_rc > 0) else float("nan")
        prev_ac = float(anc_ac) if (anc_ac is not None and math.isfinite(anc_ac) and anc_ac > 0) else float("nan")
        prev_af = (prev_ac / prev_rc) if (math.isfinite(prev_rc) and prev_rc > 0 and math.isfinite(prev_ac)) else float("nan")
        cur_ld = int(anc["last_listed_days"]) if anc is not None else 0

        spec_fallback = DEFAULT_SILVER_ETF_META.get(code, {})
        etf_name = (anc["name"] if (anc is not None and anc["name"]) else str(spec_fallback.get("name", code)))
        etf_cat = (anc["category"] if (anc is not None and anc["category"]) else str(spec_fallback.get("category", "etf")))
        etf_t0 = bool(anc["is_t0"]) if anc is not None else bool(spec_fallback.get("is_t0", False))
        etf_list_dt = (
            anc["true_list_date"]
            if (anc is not None and anc["true_list_date"])
            else str(sub_new.iloc[0]["date"])
        )

        for row in sub_new.itertuples(index=False):
            d_str = str(row.date)
            ac_val = stitched.get(d_str)
            rc_val = float(row.close)
            if ac_val is None or not (math.isfinite(rc_val) and rc_val > 0 and math.isfinite(ac_val) and ac_val > 0):
                continue

            d_ts = pd.Timestamp(d_str)
            ro_val = float(row.open)
            rh_val = float(row.high)
            rl_val = float(row.low)
            vol_val = float(row.volume)
            amt_val = float(row.amount) if pd.notna(row.amount) and float(row.amount) > 0 else (rc_val * vol_val)

            pre_val = float(row.preclose) if hasattr(row, "preclose") and pd.notna(row.preclose) else float("nan")
            raw_pre_val = pre_val if (math.isfinite(pre_val) and pre_val > 0) else prev_rc

            af_val = ac_val / rc_val
            ao_val = ro_val * af_val
            ah_val = rh_val * af_val
            al_val = rl_val * af_val
            cur_ld += 1

            lim_ratio = etf_daily_limit_ratio(code, d_ts)
            is_corp = bool(math.isfinite(prev_af) and prev_af > 0 and abs(af_val / prev_af - 1.0) >= 0.005)
            if amt_val > 0 and ro_val > 0 and lim_ratio > 0:
                if is_corp and math.isfinite(prev_ac) and prev_ac > 0:
                    lu_open = bool(ao_val >= prev_ac * (1.0 + lim_ratio - 0.002))
                    ld_open = bool(ao_val <= prev_ac * (1.0 - lim_ratio + 0.002))
                elif math.isfinite(raw_pre_val) and raw_pre_val > 0:
                    lu_open = bool(ro_val >= raw_pre_val * (1.0 + lim_ratio - 0.002))
                    ld_open = bool(ro_val <= raw_pre_val * (1.0 - lim_ratio + 0.002))
                else:
                    lu_open, ld_open = False, False
            else:
                lu_open, ld_open = False, False

            new_etf_records.append(
                {
                    "date": d_ts,
                    "code": code,
                    "name": etf_name,
                    "category": etf_cat,
                    "is_t0": etf_t0,
                    "true_list_date": etf_list_dt,
                    "listed_days": np.int32(cur_ld),
                    "raw_open": np.float32(ro_val),
                    "raw_high": np.float32(rh_val),
                    "raw_low": np.float32(rl_val),
                    "raw_close": np.float32(rc_val),
                    "raw_preclose": np.float32(raw_pre_val),
                    "adj_open": np.float32(ao_val),
                    "adj_high": np.float32(ah_val),
                    "adj_low": np.float32(al_val),
                    "adj_close": np.float32(ac_val),
                    "adj_factor": np.float32(af_val),
                    "vol_shares": np.float32(vol_val),
                    "amount_yuan": np.float32(amt_val),
                    "limit_up_open": bool(lu_open),
                    "limit_down_open": bool(ld_open),
                }
            )
            prev_rc = rc_val
            prev_ac = ac_val
            prev_af = af_val

    if not new_etf_records:
        return {
            "status": "up_to_date",
            "last_date": etf_last_date_str,
            "appended_dates": [],
            "appended_rows": 0,
            "touched_shards": [],
            "warnings": etf_warnings,
        }

    add_etf_df = pd.DataFrame(new_etf_records).sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
    add_years = add_etf_df["date"].dt.year
    touched_etf_shards: list[str] = []
    net_added_rows = 0

    for yr in sorted(add_years.unique().tolist()):
        if int(yr) < int(eff_hot_year):
            raise RuntimeError(
                f"Invariant I1 violation blocked on ETFs: attempted to append year={yr} into frozen cold era (< {eff_hot_year})"
            )
        fn = shard_filename(int(yr), hot_year=eff_hot_year)
        shard_path = etf_dir / fn
        sub_add = add_etf_df.loc[add_years == yr].reset_index(drop=True)
        add_tbl = pa.Table.from_pandas(sub_add, schema=ETF_BAR_SCHEMA, preserve_index=False)

        if shard_path.is_file():
            existing_tbl = pq.read_table(shard_path)
            ex_df = existing_tbl.to_pandas()
            prev_shard_rows = len(ex_df)
            ex_df["date"] = pd.to_datetime(ex_df["date"]).dt.tz_localize(None)
            if healed_floor_by_code:
                drop_heal_mask = np.zeros(len(ex_df), dtype=bool)
                for h_code, h_floor_ts in healed_floor_by_code.items():
                    drop_heal_mask |= (ex_df["code"] == h_code) & (ex_df["date"] >= h_floor_ts)
                if np.any(drop_heal_mask):
                    ex_df = ex_df.loc[~drop_heal_mask].reset_index(drop=True)
            ex_max_by_code = ex_df.groupby("code", sort=False)["date"].max().to_dict()
            for c_chk, grp_chk in sub_add.groupby("code", sort=False):
                c_prev_max = ex_max_by_code.get(str(c_chk))
                c_new_min = pd.Timestamp(grp_chk["date"].min())
                if c_prev_max is not None and c_new_min <= pd.Timestamp(c_prev_max):
                    raise RuntimeError(
                        f"Invariant I1 violation blocked on ETF shard {fn} for {c_chk}: "
                        f"new_min={c_new_min} <= existing_max={c_prev_max}"
                    )
            merged_df = (
                pd.concat([ex_df, sub_add], ignore_index=True)
                .sort_values(["date", "code"], kind="mergesort")
                .reset_index(drop=True)
            )
            net_added_rows += max(0, len(merged_df) - prev_shard_rows)
            merged_tbl = pa.Table.from_pandas(merged_df, schema=ETF_BAR_SCHEMA, preserve_index=False)
        else:
            net_added_rows += len(sub_add)
            merged_tbl = add_tbl

        write_parquet_zstd_atomic(merged_tbl, shard_path, schema=ETF_BAR_SCHEMA)
        touched_etf_shards.append(fn)

    etf_appended_dates = sorted(add_etf_df["date"].dt.strftime("%Y-%m-%d").unique().tolist())
    new_global_last = max(etf_last_date_str, etf_appended_dates[-1])
    return {
        "status": "appended",
        "previous_last_date": etf_last_date_str,
        "last_date": new_global_last,
        "appended_dates": etf_appended_dates,
        "appended_rows": int(net_added_rows if net_added_rows > 0 else len(add_etf_df)),
        "healed_gap_codes": sorted(healed_floor_by_code.keys()),
        "touched_shards": touched_etf_shards,
        "warnings": etf_warnings,
    }


def append_daily_etfs(
    chain: ProviderChain | None = None,
    *,
    silver_dir: Path | str = DEFAULT_SILVER_DIR,
    target_date: str | None = None,
    etf_codes: Sequence[str] | None = None,
    hot_year: int | None = None,
    lock_timeout_sec: float = 300.0,
) -> dict[str, Any]:
    """Incrementally append daily ETF bars strictly ``> last_date`` into ``silver/bars_1d/etfs/`` under ``StoreLock``."""
    sdir = Path(silver_dir).expanduser()
    hub_chain = chain if chain is not None else ProviderChain.default()
    end_dt = target_date or hub_chain._now().date().isoformat()
    eff_hot_year = int(hot_year) if hot_year is not None else default_hot_year(sdir.parent if sdir.name == "silver" else sdir)
    with hub_io.StoreLock(sdir, timeout_sec=lock_timeout_sec):
        return _append_etfs_unlocked(hub_chain, sdir, end_dt, etf_codes=etf_codes, hot_year=eff_hot_year)


def append_daily_equities(
    chain: ProviderChain | None = None,
    *,
    silver_dir: Path | str = DEFAULT_SILVER_DIR,
    target_date: str | None = None,
    codes: Sequence[str] | None = None,
    etf_codes: Sequence[str] | None = None,
    hot_year: int | None = None,
    lock_timeout_sec: float = 300.0,
    quote_supplement: Mapping[str, Mapping[str, Any]] | None = None,
    append_benchmarks: bool = True,
    append_etfs: bool = True,
    namechange_sources: Path | str | pd.DataFrame | Sequence[Path | str | pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Incrementally append bars strictly ``> last_date`` into ``silver/bars_1d/{equities,etfs,benchmarks}``.

    Enforces:
      - **I1 No History Rewrite**: cold shards and all committed rows ``<= last_date`` are untouched bit-for-bit.
      - **I2 Multiplicative Exchange Adjustment**: chains ``adj_close`` via exchange ``preclose`` on ex-dates.
      - **I3 Volume Unit Guard**: rejects bars whose ``amount / volume`` falls outside ``[0.99*low, 1.01*high]``.
      - **I6 Anchor Sanity & StoreLock Atomic Write**: checks overlap close within ``0.2%`` and writes via
        ``tmp -> fsync -> os.replace``.
    """
    sdir = Path(silver_dir).expanduser()
    eq_dir = sdir / SILVER_DOMAIN_RELPATHS["equities"]
    hub_chain = chain if chain is not None else ProviderChain.default()
    end_dt = target_date or hub_chain._now().date().isoformat()
    warnings_out: list[str] = []

    with hub_io.StoreLock(sdir, timeout_sec=lock_timeout_sec):
        shards = list_shards_for_range(eq_dir)
        if not shards:
            raise FileNotFoundError(f"No existing equity shards found in {eq_dir}; run bootstrap_equities_silver first")

        # Read trailing shard(s) to determine last_date and per-code anchors
        tail_shards = shards[-3:] if len(shards) >= 3 else shards
        tail_df = read_year_shards_dedup_arrow(tail_shards).to_pandas()
        tail_df["date"] = pd.to_datetime(tail_df["date"]).dt.tz_localize(None)
        tail_df = tail_df.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)

        last_ts = pd.Timestamp(tail_df["date"].max())
        last_date_str = last_ts.strftime("%Y-%m-%d")

        new_records: list[dict[str, Any]] = []
        touched_shards: list[str] = []

        if end_dt > last_date_str:
            # Keep trailing 45 calendar days for per-stock anchor extraction (fast & lightweight)
            anchor_cutoff = last_ts - pd.Timedelta(days=45)
            recent_df = tail_df.loc[tail_df["date"] >= anchor_cutoff]

            # Discover active codes + optional new universe listings
            uni_info: dict[str, Any] = {}
            try:
                raw_uni = hub_chain.all_universe(include_bj=True)
                if isinstance(raw_uni, Mapping):
                    uni_info = {hub_codes.normalize_code(k): v for k, v in raw_uni.items() if not hub_codes.is_index(k)}
            except Exception:
                uni_info = {}

            if codes is not None:
                target_codes = sorted({hub_codes.normalize_code(c) for c in codes})
            else:
                known_active = set(recent_df["code"].astype(str).unique().tolist())
                target_codes = sorted(known_active | set(uni_info.keys()))

            if target_codes:
                # Fetch raw daily bars starting at last_date_str for I6 overlap anchor sanity check
                bars_res = hub_chain.daily_bars(target_codes, last_date_str, end_dt)
                for f_code, f_err in sorted(bars_res.failed.items()):
                    warnings_out.append(f"provider_failed:{f_code}:{f_err}")

                # Build per-code anchor snapshot from recent_df (strictly <= last_ts)
                anchors: dict[str, dict[str, Any]] = {}
                for code_val, grp in recent_df.groupby("code", sort=False):
                    last_row = grp.iloc[-1]
                    valid_px = grp.loc[
                        grp["raw_close"].notna()
                        & (grp["raw_close"] > 0)
                        & grp["adj_close"].notna()
                        & (grp["adj_close"] > 0)
                    ]
                    if not valid_px.empty:
                        px_row = valid_px.iloc[-1]
                        anc_dt = pd.Timestamp(px_row["date"]).strftime("%Y-%m-%d")
                        anc_rc = float(px_row["raw_close"])
                        anc_ac = float(px_row["adj_close"])
                    else:
                        anc_dt, anc_rc, anc_ac = None, None, None

                    fs_valid = grp["float_shares"].dropna()
                    fs_valid = fs_valid[fs_valid > 0]
                    last_fs = float(fs_valid.iloc[-1]) if not fs_valid.empty else float("nan")

                    anchors[str(code_val)] = {
                        "anchor_date": anc_dt,
                        "anchor_raw_close": anc_rc,
                        "anchor_adj_close": anc_ac,
                        "last_date": pd.Timestamp(last_row["date"]),
                        "last_listed_days": int(last_row["listed_days"]),
                        "last_is_st": bool(last_row["is_st"]),
                        "last_float_shares": last_fs,
                        "last_industry_id": int(last_row["industry_id"]),
                        "last_exact_pit_fin_risk": bool(last_row["exact_pit_fin_risk"]),
                    }

                # Prepare optional PIT namechange sources for exact multi-day ST reconstruction
                eff_nc_sources: list[Any] = []
                if namechange_sources is not None:
                    if isinstance(namechange_sources, (str, Path, pd.DataFrame)):
                        eff_nc_sources = [namechange_sources]
                    else:
                        eff_nc_sources = list(namechange_sources)
                else:
                    for cand_nc in (
                        sdir / "pit_ledger" / "namechange.parquet",
                        sdir / "pit_intervals" / "namechange.parquet",
                        sdir / "pit_ledger" / "sh_change_name.parquet",
                        sdir / "pit_ledger" / "sz_change_name.parquet",
                    ):
                        if cand_nc.is_file():
                            eff_nc_sources.append(cand_nc)

                # Collect union of new dates across target codes for vectorized PIT namechange lookup
                all_new_dates_set: set[pd.Timestamp] = set()
                for c_dt in target_codes:
                    df_tmp = bars_res.bars.get(c_dt)
                    if df_tmp is not None and not df_tmp.empty:
                        sub_dts = df_tmp.loc[
                            (df_tmp["date"] > last_date_str) & (df_tmp["date"] <= end_dt), "date"
                        ]
                        for d_s in sub_dts:
                            all_new_dates_set.add(pd.Timestamp(str(d_s)))
                new_dates_cal = pd.DatetimeIndex(sorted(all_new_dates_set))
                nc_st_panel: pd.DataFrame | None = None
                nc_covered_codes: set[str] = set()
                if eff_nc_sources and len(new_dates_cal) > 0:
                    nc_st_panel, nc_covered_codes = build_pit_st_panel_from_namechanges(
                        new_dates_cal,
                        target_codes,
                        eff_nc_sources,
                        enable_price_fallback=False,
                        return_covered_codes=True,
                    )

                today_str = hub_chain._now().date().isoformat()
                is_multi_day_span = len(new_dates_cal) > 1
                latest_new_date_str = new_dates_cal[-1].strftime("%Y-%m-%d") if len(new_dates_cal) > 0 else end_dt

                # Auto-fetch post-close quote_supplement when not explicitly provided on live day
                eff_quote_supplement: dict[str, dict[str, Any]] = (
                    {hub_codes.normalize_code(k): dict(v) for k, v in quote_supplement.items()}
                    if quote_supplement
                    else {}
                )
                if not eff_quote_supplement and latest_new_date_str >= today_str and hasattr(hub_chain, "snapshots"):
                    try:
                        snaps = hub_chain.snapshots(target_codes)
                        if isinstance(snaps, Mapping):
                            for s_code, s_obj in snaps.items():
                                norm_sc = hub_codes.normalize_code(s_code)
                                q_rec: dict[str, Any] = {"date": latest_new_date_str}
                                tp_s = getattr(s_obj, "turnover_pct", None)
                                if tp_s is None and isinstance(s_obj, Mapping):
                                    tp_s = s_obj.get("turn_pct", s_obj.get("turnover_pct"))
                                if tp_s is not None and math.isfinite(float(tp_s)):
                                    q_rec["turn_pct"] = float(tp_s)
                                fs_s = getattr(s_obj, "float_shares", None)
                                if fs_s is None and isinstance(s_obj, Mapping):
                                    fs_s = s_obj.get("float_shares")
                                if fs_s is not None and math.isfinite(float(fs_s)) and float(fs_s) > 0:
                                    q_rec["float_shares"] = float(fs_s)
                                cmv_s = getattr(s_obj, "circ_mv", None)
                                if cmv_s is None and isinstance(s_obj, Mapping):
                                    cmv_s = s_obj.get("circ_mv")
                                if cmv_s is not None and math.isfinite(float(cmv_s)) and float(cmv_s) > 0:
                                    q_rec["circ_mv"] = float(cmv_s)
                                if len(q_rec) > 1:
                                    eff_quote_supplement[norm_sc] = q_rec
                    except Exception as exc:
                        warnings_out.append(f"quote_supplement_auto_fetch_failed:{exc}")

                # Precompute causal PIT exact_pit_fin_risk from Silver PIT ledger when available
                pit_risk_by_code_date: dict[tuple[str, pd.Timestamp], bool] = {}
                pit_ledger_path = sdir / SILVER_PIT_YJBB_RELPATH
                if pit_ledger_path.is_file() and len(new_dates_cal) > 0:
                    try:
                        pit_df = pd.read_parquet(pit_ledger_path)
                        know_c = "first_notice_ts_safe" if "first_notice_ts_safe" in pit_df.columns else "first_notice_ts"
                        if not pit_df.empty and know_c in pit_df.columns and "code" in pit_df.columns:
                            pit_df = pit_df[pit_df["code"].isin(set(target_codes))].copy()
                            if not pit_df.empty:
                                pit_df["_kt"] = pd.to_datetime(pit_df[know_c], errors="coerce").dt.tz_localize(None)
                                pit_df = pit_df.dropna(subset=["_kt"])
                                rpt_col = "report_date" if "report_date" in pit_df.columns else ("quarter" if "quarter" in pit_df.columns else None)
                                if rpt_col is not None:
                                    pit_df["_rd"] = pd.to_datetime(pit_df[rpt_col], errors="coerce").dt.tz_localize(None)
                                    pit_df = pit_df.sort_values(["code", "_kt", "_rd"], kind="mergesort")
                                else:
                                    pit_df = pit_df.sort_values(["code", "_kt"], kind="mergesort")
                                for p_code, p_grp in pit_df.groupby("code", sort=False):
                                    kt_arr = p_grp["_kt"].to_numpy(dtype="datetime64[ns]")
                                    bps_arr = pd.to_numeric(p_grp["bps"], errors="coerce").to_numpy(dtype=np.float64) if "bps" in p_grp.columns else np.full(len(p_grp), np.nan)
                                    np_arr = pd.to_numeric(p_grp["np"], errors="coerce").to_numpy(dtype=np.float64) if "np" in p_grp.columns else np.full(len(p_grp), np.nan)
                                    rev_arr = pd.to_numeric(p_grp["rev"], errors="coerce").to_numpy(dtype=np.float64) if "rev" in p_grp.columns else np.full(len(p_grp), np.nan)
                                    rd_arr = p_grp["_rd"].to_numpy() if "_rd" in p_grp.columns else None
                                    for dt_i in new_dates_cal:
                                        # Strictly causal: know_ts < trade_date
                                        idx_r = int(np.searchsorted(kt_arr, np.datetime64(dt_i), side="left")) - 1
                                        if idx_r < 0:
                                            continue
                                        # Pick highest report_date among causally known filings (prevents late Q4 overwriting Q1)
                                        if rd_arr is not None:
                                            sub_rd = rd_arr[: idx_r + 1]
                                            valid_rd = ~pd.isna(sub_rd)
                                            if valid_rd.any():
                                                best_i = int(np.flatnonzero(valid_rd)[np.argmax(sub_rd[valid_rd])])
                                            else:
                                                best_i = idx_r
                                        else:
                                            best_i = idx_r
                                        bps_v = bps_arr[best_i]
                                        np_v = np_arr[best_i]
                                        rev_v = rev_arr[best_i]
                                        if rd_arr is not None and pd.notna(rd_arr[best_i]):
                                            mo_i = pd.Timestamp(rd_arr[best_i]).month
                                            mult = {3: 4.0, 6: 2.0, 9: 4.0 / 3.0, 12: 1.0}.get(mo_i, 1.0)
                                        else:
                                            mult = 1.0
                                        ann_np = np_v * mult if math.isfinite(np_v) else float("nan")
                                        ann_rev = rev_v * mult if math.isfinite(rev_v) else float("nan")
                                        risk_flag = bool(
                                            (math.isfinite(bps_v) and bps_v <= 0.0)
                                            or (math.isfinite(ann_np) and ann_np < 0.0 and math.isfinite(ann_rev) and ann_rev < 3e8)
                                        )
                                        pit_risk_by_code_date[(str(p_code), dt_i)] = risk_flag
                    except Exception as exc:
                        warnings_out.append(f"pit_risk_recompute_failed:{exc}")

                for code in target_codes:
                    df_raw = bars_res.bars.get(code)
                    anc = anchors.get(code)

                    if df_raw is None or df_raw.empty:
                        continue

                    anc_dt = anc["anchor_date"] if anc is not None else None
                    anc_rc = anc["anchor_raw_close"] if anc is not None else None
                    anc_ac = anc["anchor_adj_close"] if anc is not None else None

                    # I6 Anchor overlap check when provider returns anchor_date bar
                    if anc_dt is not None and anc_rc is not None and anc_rc > 0:
                        ov = df_raw[df_raw["date"] == anc_dt]
                        if not ov.empty:
                            prov_rc = float(ov.iloc[-1]["close"])
                            if abs(prov_rc - anc_rc) / anc_rc > ANCHOR_TOLERANCE:
                                warnings_out.append(
                                    f"anchor_mismatch:{code}@{anc_dt}:prov={prov_rc:.4f}:store={anc_rc:.4f}"
                                )
                                continue

                    sub_new = df_raw[(df_raw["date"] > last_date_str) & (df_raw["date"] <= end_dt)].sort_values("date")
                    if sub_new.empty:
                        continue

                    # I3 Volume unit guard
                    vol_ok, vol_err = validate_bar_volume_guard(sub_new, code=code)
                    if not vol_ok:
                        warnings_out.append(f"volume_guard_rejected:{vol_err}")
                        continue

                    # I2 Multiplicative exchange adjustment
                    stitched = stitch_multiplicative_adj_close(
                        df_raw[df_raw["date"] <= end_dt],
                        anchor_date=anc_dt,
                        anchor_raw_close=anc_rc,
                        anchor_adj_close=anc_ac,
                    )

                    prev_rc = (
                        float(anc_rc)
                        if (anc_rc is not None and math.isfinite(anc_rc) and anc_rc > 0)
                        else float("nan")
                    )
                    prev_ac = (
                        float(anc_ac)
                        if (anc_ac is not None and math.isfinite(anc_ac) and anc_ac > 0)
                        else float("nan")
                    )
                    prev_af = (
                        (prev_ac / prev_rc)
                        if (math.isfinite(prev_rc) and prev_rc > 0 and math.isfinite(prev_ac))
                        else float("nan")
                    )
                    cur_fs = anc["last_float_shares"] if anc is not None else float("nan")
                    cur_ind = anc["last_industry_id"] if anc is not None else -1
                    cur_risk = anc["last_exact_pit_fin_risk"] if anc is not None else False

                    cur_st = anc["last_is_st"] if anc is not None else False
                    live_uni_name = (
                        str(uni_info[code].name)
                        if (code in uni_info and getattr(uni_info[code], "name", None))
                        else None
                    )
                    q_supp = eff_quote_supplement.get(code) if eff_quote_supplement else None
                    code_is_multi_day = is_multi_day_span or (len(sub_new) > 1)
                    code_has_nc = (nc_st_panel is not None) and (code in nc_covered_codes)

                    b_str = hub_codes.board(code)
                    is_main_board = code.startswith(("SH60", "SZ00"))

                    for row in sub_new.itertuples(index=False):
                        d_str = str(row.date)
                        ac_val = stitched.get(d_str)
                        rc_val = float(row.close)
                        if ac_val is None or not (
                            math.isfinite(rc_val) and rc_val > 0 and math.isfinite(ac_val) and ac_val > 0
                        ):
                            continue

                        d_ts = pd.Timestamp(d_str)
                        ro_val = float(row.open)
                        rh_val = float(row.high)
                        rl_val = float(row.low)
                        vol_val = float(row.volume)
                        amt_val = (
                            float(row.amount) if pd.notna(row.amount) and float(row.amount) > 0 else (rc_val * vol_val)
                        )

                        af_val = ac_val / rc_val
                        ao_val = ro_val * af_val

                        pre_val = (
                            float(row.preclose) if hasattr(row, "preclose") and pd.notna(row.preclose) else float("nan")
                        )
                        ref_close = pre_val if (math.isfinite(pre_val) and pre_val > 0) else prev_rc

                        # Ex-split/bonus share-count continuity guard: when preclose drops sharply vs prev_rc
                        # (e.g. 10转10 bonus issue where prev_rc/preclose ~= 2.0), scale cur_fs before turn_pct fallback
                        # so circ_mv does not get halved when turnover < 0.20% or quote_supplement is unavailable.
                        split_ratio = (
                            (prev_rc / pre_val)
                            if (
                                math.isfinite(prev_rc)
                                and prev_rc > 0
                                and math.isfinite(pre_val)
                                and pre_val > 0
                                and abs(pre_val - prev_rc) / prev_rc > 1e-4
                            )
                            else 1.0
                        )
                        fs_refreshed_from_quote = False
                        tp_val = float("nan")
                        if q_supp and str(q_supp.get("date", "")) == d_str:
                            if q_supp.get("turn_pct") is not None:
                                tp_cand = float(q_supp["turn_pct"])
                                if math.isfinite(tp_cand) and tp_cand >= 0:
                                    tp_val = tp_cand
                            # Always honor authoritative float_shares / circ_mv from quote_supplement
                            # (even for existing stocks with cur_fs > 0!) so placements, lockups & splits refresh immediately.
                            if q_supp.get("float_shares") is not None:
                                fs_cand = float(q_supp["float_shares"])
                                if math.isfinite(fs_cand) and fs_cand > 0:
                                    cur_fs = fs_cand
                                    fs_refreshed_from_quote = True
                            elif q_supp.get("circ_mv") is not None and rc_val > 0:
                                cmv_cand = float(q_supp["circ_mv"])
                                if math.isfinite(cmv_cand) and cmv_cand > 0:
                                    cur_fs = cmv_cand / rc_val
                                    fs_refreshed_from_quote = True
                        if not fs_refreshed_from_quote and math.isfinite(tp_val) and tp_val >= 0.20 and vol_val > 0:
                            cur_fs = vol_val / (tp_val / 100.0)
                            fs_refreshed_from_quote = True
                        elif (
                            not fs_refreshed_from_quote
                            and split_ratio >= 1.18
                            and math.isfinite(cur_fs)
                            and cur_fs > 0
                        ):
                            # Only scale fallback cur_fs on genuine bonus/split ratios (>=1.18, e.g. 10送2..10转10),
                            # excluding 5%..15% pure cash dividend ex-div drops!
                            cur_fs = cur_fs * split_ratio
                        if not math.isfinite(tp_val) and math.isfinite(cur_fs) and cur_fs > 0 and vol_val > 0:
                            tp_val = (vol_val / cur_fs) * 100.0

                        cmv_val = (rc_val * cur_fs) if (math.isfinite(cur_fs) and cur_fs > 0) else float("nan")

                        if anc is not None:
                            ld_val = max(0, int(anc["last_listed_days"]) + int((d_ts - anc["last_date"]).days))
                        else:
                            first_new_ts = pd.Timestamp(str(sub_new.iloc[0]["date"]))
                            ld_val = int((d_ts - first_new_ts).days)

                        row_pit_risk = pit_risk_by_code_date.get((code, d_ts), cur_risk)

                        # Strictly causal per-day ST resolution (zero multi-day look-ahead overwrite!)
                        is_live_day = d_str >= today_str
                        is_one_word_5 = bool(
                            is_main_board
                            and _is_main_board_one_word_5pct_bar(ro_val, rh_val, rl_val, rc_val, ref_close)
                        )
                        if code_has_nc and nc_st_panel is not None and d_ts in nc_st_panel.index:
                            row_st_flag = bool(nc_st_panel.at[d_ts, code])
                            # On live day (>= today_str), allow fresh exchange name or Main Board one-word ±5%
                            # to OR-activate ST even when namechange.parquet is still stale with end_date=NaT.
                            # Historical days (< today_str) NEVER back-project live names!
                            if is_live_day:
                                if is_one_word_5:
                                    row_st_flag = True
                                if live_uni_name and is_st_name(live_uni_name):
                                    row_st_flag = True
                                if q_supp and q_supp.get("name"):
                                    q_dt = str(q_supp.get("date", "") or "")
                                    if (q_dt == d_str) or ((not q_dt) and (not code_is_multi_day)):
                                        if is_st_name(str(q_supp["name"])):
                                            row_st_flag = True
                        else:
                            row_st_flag = cur_st
                            # Pure-price fallback on Main Board: exact one-word ±5% activates ST immediately
                            if is_one_word_5:
                                row_st_flag = True
                            # Only overlay live exchange name when catching up to current day (never on historical backfill!)
                            if not code_is_multi_day:
                                if live_uni_name and end_dt >= today_str:
                                    row_st_flag = is_st_name(live_uni_name)
                            elif d_str == latest_new_date_str and is_live_day and live_uni_name:
                                row_st_flag = is_st_name(live_uni_name)
                            if q_supp and q_supp.get("name"):
                                q_dt = str(q_supp.get("date", "") or "")
                                if (q_dt == d_str) or ((not q_dt) and (not code_is_multi_day) and is_live_day):
                                    row_st_flag = is_st_name(str(q_supp["name"]))
                        cur_st = row_st_flag

                        lim_ratio = board_daily_limit_ratio(code, d_ts, row_st_flag)

                        # Close limit masks
                        if math.isfinite(ref_close) and ref_close > 0 and lim_ratio > 0:
                            lu_close = bool(rc_val >= ref_close * (1.0 + lim_ratio - 0.002) and rh_val <= rc_val + 1e-4)
                            ld_close = bool(rc_val <= ref_close * (1.0 - lim_ratio + 0.002) and rl_val >= rc_val - 1e-4)
                        else:
                            lu_close, ld_close = False, False

                        # Open limit masks (corporate-action aware)
                        is_corp = bool(math.isfinite(prev_af) and prev_af > 0 and abs(af_val / prev_af - 1.0) >= 0.005)
                        if amt_val > 0 and ro_val > 0 and lim_ratio > 0:
                            if is_corp and math.isfinite(prev_ac) and prev_ac > 0:
                                lu_open = bool(ao_val >= prev_ac * (1.0 + lim_ratio - 0.002))
                                ld_open = bool(ao_val <= prev_ac * (1.0 - lim_ratio + 0.002))
                            elif math.isfinite(ref_close) and ref_close > 0:
                                lu_open = bool(ro_val >= ref_close * (1.0 + lim_ratio - 0.002))
                                ld_open = bool(ro_val <= ref_close * (1.0 - lim_ratio + 0.002))
                            else:
                                lu_open, ld_open = False, False
                        else:
                            lu_open, ld_open = False, False

                        new_records.append(
                            {
                                "date": d_ts,
                                "code": code,
                                "board": b_str,
                                "raw_open": np.float32(ro_val),
                                "raw_high": np.float32(rh_val),
                                "raw_low": np.float32(rl_val),
                                "raw_close": np.float32(rc_val),
                                "adj_open": np.float32(ao_val),
                                "adj_close": np.float32(ac_val),
                                "adj_factor": np.float32(af_val),
                                "vol_shares": np.float32(vol_val),
                                "amount_yuan": np.float32(amt_val),
                                "turn_pct": np.float32(tp_val),
                                "float_shares": np.float32(cur_fs),
                                "circ_mv": np.float32(cmv_val),
                                "listed_days": np.int32(ld_val),
                                "is_st": bool(row_st_flag),
                                "limit_up_open": bool(lu_open),
                                "limit_down_open": bool(ld_open),
                                "limit_up_close": bool(lu_close),
                                "limit_down_close": bool(ld_close),
                                "industry_id": np.int16(cur_ind),
                                "exact_pit_fin_risk": bool(row_pit_risk),
                            }
                        )
                        prev_rc = rc_val
                        prev_ac = ac_val
                        prev_af = af_val

        eff_hot_year = int(hot_year) if hot_year is not None else default_hot_year(sdir.parent if sdir.name == "silver" else sdir)
        eq_appended_dates: list[str] = []
        eq_appended_rows = 0
        if new_records:
            add_df = pd.DataFrame(new_records).sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
            add_years = add_df["date"].dt.year

            for yr in sorted(add_years.unique().tolist()):
                if int(yr) < int(eff_hot_year):
                    raise RuntimeError(
                        f"Invariant I1 violation blocked: attempted to append year={yr} into frozen cold era (< {eff_hot_year})"
                    )
                fn = shard_filename(int(yr), hot_year=eff_hot_year)
                shard_path = eq_dir / fn
                sub_add = add_df.loc[add_years == yr].reset_index(drop=True)
                add_tbl = pa.Table.from_pandas(sub_add, schema=EQUITY_BAR_SCHEMA, preserve_index=False)

                if shard_path.is_file():
                    existing_tbl = pq.read_table(shard_path)
                    # Verify strict > existing max date (I1: zero history overwrite)
                    ex_max = pd.Timestamp(existing_tbl["date"].to_pandas().max())
                    new_min = pd.Timestamp(sub_add["date"].min())
                    if new_min <= ex_max:
                        raise RuntimeError(
                            f"Invariant I1 violation blocked on {fn}: new_min={new_min} <= existing_max={ex_max}"
                        )
                    merged_tbl = pa.concat_tables([existing_tbl.cast(EQUITY_BAR_SCHEMA), add_tbl])
                else:
                    merged_tbl = add_tbl

                write_parquet_zstd_atomic(merged_tbl, shard_path, schema=EQUITY_BAR_SCHEMA)
                touched_shards.append(fn)

            eq_appended_dates = sorted(add_df["date"].dt.strftime("%Y-%m-%d").unique().tolist())
            eq_appended_rows = int(len(add_df))

        # Optional ETF append (runs even when equities was already caught up to end_dt!)
        etf_res: dict[str, Any] = {
            "status": "disabled",
            "last_date": None,
            "appended_dates": [],
            "appended_rows": 0,
            "touched_shards": [],
            "warnings": [],
        }
        if append_etfs:
            eq_confirmed_dt = min(end_dt, eq_appended_dates[-1] if eq_appended_dates else last_date_str)
            etf_res = _append_etfs_unlocked(
                hub_chain,
                sdir,
                end_dt,
                etf_codes=etf_codes,
                hot_year=eff_hot_year,
                confirmed_session_dt=eq_confirmed_dt,
            )
            warnings_out.extend(etf_res.get("warnings") or [])

        # Optional benchmark append (runs even when equities was already caught up to end_dt!)
        bench_res: dict[str, Any] = {"status": "disabled", "last_date": None, "appended_dates": [], "appended_rows": 0}
        if append_benchmarks:
            bench_res = _append_benchmarks_unlocked(hub_chain, sdir, end_dt)

        etf_appended_rows = int(etf_res.get("appended_rows", 0))
        bench_appended_rows = int(bench_res.get("appended_rows", 0))
        any_appended = (eq_appended_rows > 0) or (etf_appended_rows > 0) or (bench_appended_rows > 0)
        eff_last_date = eq_appended_dates[-1] if eq_appended_dates else last_date_str

        if not any_appended:
            return {
                "status": "up_to_date",
                "last_date": eff_last_date,
                "appended_dates": [],
                "appended_rows": 0,
                "etf_appended_dates": [],
                "etf_rows_appended": 0,
                "benchmark_rows_appended": 0,
                "etfs": etf_res,
                "warnings": warnings_out,
            }

        return {
            "status": "appended",
            "previous_last_date": last_date_str,
            "last_date": eff_last_date,
            "appended_dates": eq_appended_dates,
            "appended_rows": eq_appended_rows,
            "touched_shards": touched_shards,
            "etf_appended_dates": list(etf_res.get("appended_dates") or []),
            "etf_rows_appended": etf_appended_rows,
            "etf_touched_shards": list(etf_res.get("touched_shards") or []),
            "etfs": etf_res,
            "benchmark_rows_appended": bench_appended_rows,
            "warnings": warnings_out,
        }


def update_daily_silver(
    chain: ProviderChain | None = None,
    *,
    silver_dir: Path | str = DEFAULT_SILVER_DIR,
    target_date: str | None = None,
    codes: Sequence[str] | None = None,
    etf_codes: Sequence[str] | None = None,
    hot_year: int | None = None,
    lock_timeout_sec: float = 300.0,
    quote_supplement: Mapping[str, Mapping[str, Any]] | None = None,
    append_benchmarks: bool = True,
    append_etfs: bool = True,
) -> dict[str, Any]:
    """Unified daily Silver updater (equities + 13 T+0/field ETFs + benchmarks) invoked by ``sync-daily`` CLI."""
    return append_daily_equities(
        chain,
        silver_dir=silver_dir,
        target_date=target_date,
        codes=codes,
        etf_codes=etf_codes,
        hot_year=hot_year,
        lock_timeout_sec=lock_timeout_sec,
        quote_supplement=quote_supplement,
        append_benchmarks=append_benchmarks,
        append_etfs=append_etfs,
    )


# ---------------------------------------------------------------------------
# 2. ETFs, Convertible Bonds (985 Survivor-Bias-Free) & Benchmarks Bootstrap
# ---------------------------------------------------------------------------
def bootstrap_etfs_silver(
    *,
    silver_dir: Path | str = DEFAULT_SILVER_DIR,
    etf_panel_path: Path | str = DEFAULT_T0_MULTI_CACHE_DIR / "etf_daily_panel.parquet",
    hot_year: int = DEFAULT_HOT_YEAR,
) -> dict[str, Any]:
    """Bootstrap ``silver/bars_1d/etfs/year=*.parquet`` from verified ``etf_daily_panel.parquet``."""
    sdir = Path(silver_dir).expanduser()
    src = Path(etf_panel_path).expanduser()
    if not src.is_file():
        raise FileNotFoundError(f"Missing read-only ETF panel: {src}")

    df = pd.read_parquet(src)
    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    out["code"] = [hub_codes.normalize_code(c) for c in df["code"]]
    out["name"] = df["name"].fillna("").astype(str)
    out["category"] = df["category"].fillna("").astype(str)
    out["is_t0"] = df["is_t0"].fillna(False).astype(bool)
    out["true_list_date"] = df["true_list_date"].fillna("").astype(str)
    out["listed_days"] = df["listed_days"].fillna(0).astype(np.int32)

    for col in ("raw_open", "raw_high", "raw_low", "raw_close", "raw_preclose", "adj_open", "adj_high", "adj_low", "adj_close"):
        out[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

    rc = out["raw_close"].values
    ac = out["adj_close"].values
    with np.errstate(divide="ignore", invalid="ignore"):
        out["adj_factor"] = np.where((rc > 0) & np.isfinite(rc) & np.isfinite(ac), ac / rc, np.nan).astype(np.float32)

    vol_col = "vol_shares" if "vol_shares" in df.columns else "volume"
    out["vol_shares"] = pd.to_numeric(df[vol_col], errors="coerce").astype(np.float32)
    out["amount_yuan"] = pd.to_numeric(df["amount_yuan"], errors="coerce").astype(np.float32)
    out["limit_up_open"] = df["limit_up_open"].fillna(False).astype(bool)
    out["limit_down_open"] = df["limit_down_open"].fillna(False).astype(bool)

    etf_out_dir = sdir / SILVER_DOMAIN_RELPATHS["etfs"]
    shards = _write_df_by_year_shards(out, etf_out_dir, schema=ETF_BAR_SCHEMA, hot_year=hot_year)
    return {
        "domain": "etfs",
        "n_etfs": int(out["code"].nunique()),
        "total_rows": int(len(out)),
        "min_date": out["date"].min().strftime("%Y-%m-%d") if len(out) else None,
        "max_date": out["date"].max().strftime("%Y-%m-%d") if len(out) else None,
        "shards": shards,
    }


def bootstrap_cbonds_silver(
    *,
    silver_dir: Path | str = DEFAULT_SILVER_DIR,
    cb_panel_path: Path | str = DEFAULT_T0_MULTI_CACHE_DIR / "cb_daily_panel.parquet",
    cb_meta_path: Path | str = DEFAULT_T0_MULTI_CACHE_DIR / "cb_universe_meta.parquet",
    hot_year: int = DEFAULT_HOT_YEAR,
) -> dict[str, Any]:
    """Bootstrap ``silver/bars_1d/cbonds/year=*.parquet`` + ``cbonds_meta.parquet`` (985 CBs incl. delisted)."""
    sdir = Path(silver_dir).expanduser()
    src = Path(cb_panel_path).expanduser()
    meta_src = Path(cb_meta_path).expanduser()
    if not src.is_file():
        raise FileNotFoundError(f"Missing read-only Convertible Bond panel: {src}")

    df = pd.read_parquet(src)
    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    out["code"] = [hub_codes.normalize_code(c) for c in df["code"]]
    out["name"] = df["name"].fillna("").astype(str)
    out["stock_code"] = [hub_codes.normalize_code(c) if pd.notna(c) and str(c).strip() else "" for c in df["stock_code"]]

    float32_cols = (
        "open",
        "high",
        "low",
        "close",
        "volume_bonds",
        "amount_yuan",
        "issue_size_yi",
        "pit_conv_price",
        "conv_value",
        "conv_prem_pct",
        "double_low",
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
    )
    for col in float32_cols:
        out[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

    out["listed_days_cb"] = df["listed_days_cb"].fillna(0).astype(np.int32)
    out["conv_active"] = df["conv_active"].fillna(False).astype(bool)
    out["days_to_maturity"] = df["days_to_maturity"].fillna(0).astype(np.int32)
    out["pit_redeem_days30"] = df["pit_redeem_days30"].fillna(0).astype(np.int16)
    out["limit_up_open"] = df["limit_up_open"].fillna(False).astype(bool)
    out["limit_down_open"] = df["limit_down_open"].fillna(False).astype(bool)
    out["stock_is_st"] = df["stock_is_st"].fillna(False).astype(bool)
    out["stock_limit_up_close"] = df["stock_limit_up_close"].fillna(False).astype(bool)
    out["stock_limit_up_open"] = df["stock_limit_up_open"].fillna(False).astype(bool)

    out = out[list(CBOND_BAR_COLUMNS)]
    cb_out_dir = sdir / SILVER_DOMAIN_RELPATHS["cbonds"]
    shards = _write_df_by_year_shards(out, cb_out_dir, schema=CBOND_BAR_SCHEMA, hot_year=hot_year)

    meta_rows = 0
    if meta_src.is_file():
        mdf = pd.read_parquet(meta_src).copy()
        mdf["code"] = [hub_codes.normalize_code(c) for c in mdf["code"]]
        if "stock_code" in mdf.columns:
            mdf["stock_code"] = [
                hub_codes.normalize_code(c) if pd.notna(c) and str(c).strip() else "" for c in mdf["stock_code"]
            ]
        for col in mdf.columns:
            if pd.api.types.is_float_dtype(mdf[col].dtype):
                mdf[col] = mdf[col].astype(np.float32)
        mdf = mdf.sort_values("code").reset_index(drop=True)
        write_parquet_zstd_atomic(mdf, sdir / SILVER_CBONDS_META_RELPATH)
        meta_rows = int(len(mdf))

    return {
        "domain": "cbonds",
        "n_cbonds": int(out["code"].nunique()),
        "meta_cbonds": meta_rows,
        "total_rows": int(len(out)),
        "min_date": out["date"].min().strftime("%Y-%m-%d") if len(out) else None,
        "max_date": out["date"].max().strftime("%Y-%m-%d") if len(out) else None,
        "shards": shards,
    }


def bootstrap_benchmarks_silver(
    *,
    silver_dir: Path | str = DEFAULT_SILVER_DIR,
    benchmarks_path: Path | str = DEFAULT_SMALL_CAP_CACHE_DIR / "benchmarks.parquet",
) -> dict[str, Any]:
    """Bootstrap ``silver/bars_1d/benchmarks.parquet`` from read-only ``benchmarks.parquet``."""
    sdir = Path(silver_dir).expanduser()
    src = Path(benchmarks_path).expanduser()
    if not src.is_file():
        raise FileNotFoundError(f"Missing read-only benchmarks parquet: {src}")

    df = pd.read_parquet(src)
    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    out["code"] = [hub_codes.normalize_code(c) for c in df["code"]]
    for col in ("open", "high", "low", "close", "vol_shares", "amount_yuan", "turn_pct"):
        out[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32) if col in df.columns else np.float32(np.nan)
    out = out.drop_duplicates(subset=["date", "code"], keep="last").sort_values(["date", "code"]).reset_index(drop=True)

    write_parquet_zstd_atomic(out, sdir / SILVER_DOMAIN_RELPATHS["benchmarks"], schema=BENCHMARK_BAR_SCHEMA)
    return {
        "domain": "benchmarks",
        "n_benchmarks": int(out["code"].nunique()),
        "codes": sorted(out["code"].unique().tolist()),
        "total_rows": int(len(out)),
        "min_date": out["date"].min().strftime("%Y-%m-%d") if len(out) else None,
        "max_date": out["date"].max().strftime("%Y-%m-%d") if len(out) else None,
    }


# ---------------------------------------------------------------------------
# 3. Bitemporal PIT Fundamental Ledger & Dynamic/Static Intervals
# ---------------------------------------------------------------------------
def _infer_ashare_code_from_6digit(six: str, primary_map: Mapping[str, str]) -> str | None:
    if six in primary_map:
        return primary_map[six]
    if len(six) != 6 or not six.isdigit():
        return None
    if six.startswith(("60", "68")):
        return f"SH{six}"
    if six.startswith(("00", "30")):
        return f"SZ{six}"
    if six.startswith(("43", "83", "87", "92")):
        return f"BJ{six}"
    return None


def _extract_listing_dates_from_panel(listed_days_panel: pd.DataFrame | None) -> dict[str, pd.Timestamp]:
    if listed_days_panel is None or listed_days_panel.empty:
        return {}
    cal = pd.to_datetime(listed_days_panel.index).tz_localize(None)
    vals = listed_days_panel.values
    out: dict[str, pd.Timestamp] = {}
    for j, code in enumerate(listed_days_panel.columns):
        pos = np.where(vals[:, j] > 0)[0]
        if len(pos) > 0:
            i0 = int(pos[0])
            out[str(code)] = cal[i0] - pd.Timedelta(days=int(vals[i0, j]))
    return out


def bootstrap_pit_fundamentals_and_intervals(
    *,
    silver_dir: Path | str = DEFAULT_SILVER_DIR,
    small_cap_cache_dir: Path | str = DEFAULT_SMALL_CAP_CACHE_DIR,
    csi300_instruments_path: Path | str = DEFAULT_CSI300_INSTRUMENTS_PATH,
    late_window_days: int = LATE_NOTICE_WINDOW_DAYS,
    static_snapshot_date: str | None = None,
) -> dict[str, Any]:
    """Build ``pit_ledger/fundamentals_yjbb.parquet`` + ``pit_intervals/*`` strictly read-only.

    Enforces:
      1. Append-only ``first_notice_dates.parquet`` priority -> unoverwritten ``Q.最新公告日期`` ->
         ``(Q - 1yr).最新公告日期`` comparative recovery -> statutory deadline fallback (``05-01``/``09-01``/``11-01``).
      2. Pre-IPO listing clamp ``first_notice_ts = max(first_notice_ts, list_date)``.
      3. Deterministic alphabetical ``industry_dict.json`` aligned with ``small_cap_v2`` universe codes.
      4. Dynamic CSI300 intervals ``(code, valid_from, valid_to, known_from, universe='csi300')``.
      5. Static-concept / static-snapshot guard metadata ``static_snapshots_meta.json``.
    """
    sdir = Path(silver_dir).expanduser()
    cdir = Path(small_cap_cache_dir).expanduser()
    yjbb_dir = cdir / "yjbb"
    if not yjbb_dir.is_dir():
        raise FileNotFoundError(f"Missing read-only yjbb directory: {yjbb_dir}")

    yjbb_files = sorted(p for p in yjbb_dir.glob("*.parquet") if len(p.stem) == 8 and p.stem.isdigit())
    if not yjbb_files:
        raise FileNotFoundError(f"No quarterly YYYYMMDD.parquet files found in {yjbb_dir}")

    # Load optional panel listing dates & primary 5,464 universe code map (read-only)
    ld_path = cdir / "panels" / "listed_days.parquet"
    ld_panel = pd.read_parquet(ld_path) if ld_path.is_file() else None
    panel_codes = sorted(str(c) for c in ld_panel.columns) if ld_panel is not None else []
    primary_code_map = {c[2:]: c for c in panel_codes}
    panel_code_set = set(panel_codes)
    list_dates = _extract_listing_dates_from_panel(ld_panel)
    max_panel_date = (
        pd.to_datetime(ld_panel.index[-1]).strftime("%Y-%m-%d")
        if (ld_panel is not None and len(ld_panel.index) > 0)
        else "2026-12-15"
    )

    # Read optional existing append-only first_notice_dates ledgers (read-only)
    ledger_map: dict[tuple[str, str], pd.Timestamp] = {}
    for cand_ledger in (yjbb_dir / "first_notice_dates.parquet", cdir / "em_yjbb" / "first_notice_dates.parquet"):
        if cand_ledger.is_file():
            ldf = pd.read_parquet(cand_ledger)
            nd_col = (
                "first_notice_ts"
                if "first_notice_ts" in ldf.columns
                else ("first_notice_date" if "first_notice_date" in ldf.columns else None)
            )
            if nd_col and {"code", "quarter"}.issubset(ldf.columns):
                for c_v, q_v, nd_v in zip(ldf["code"], ldf["quarter"], ldf[nd_col]):
                    ts_v = pd.to_datetime(nd_v, errors="coerce")
                    if pd.notna(ts_v):
                        ledger_map[(str(c_v), str(q_v))] = pd.Timestamp(ts_v).tz_localize(None)

    cleaned_by_q: dict[str, pd.DataFrame] = {}
    upd_by_q: dict[str, pd.Series] = {}
    for qp in yjbb_files:
        q = qp.stem
        raw = pd.read_parquet(qp)
        if "股票代码" not in raw.columns:
            continue
        df = raw.copy()
        six = df["股票代码"].astype(str).str.strip().str.zfill(6)
        df["code"] = [_infer_ashare_code_from_6digit(s, primary_code_map) for s in six]
        df = df.dropna(subset=["code"]).drop_duplicates(subset=["code"], keep="last")
        df["upd_dt"] = pd.to_datetime(df["最新公告日期"], errors="coerce").dt.tz_localize(None)
        cleaned_by_q[q] = df
        upd_by_q[q] = df.set_index("code")["upd_dt"]

    qs = sorted(cleaned_by_q.keys())
    source_counts = {
        "first_notice_ledger": 0,
        "curr_yjbb": 0,
        "prev_q_comparative": 0,
        "statutory_fallback": 0,
    }
    clamped_pre_ipo = 0
    quarter_frames: list[pd.DataFrame] = []

    for q in qs:
        df = cleaned_by_q[q]
        if df.empty:
            continue
        rpt_dt = pd.Timestamp(f"{q[:4]}-{q[4:6]}-{q[6:]}")
        stat_dt = statutory_pit_deadline(q)
        max_dt = stat_dt + pd.Timedelta(days=late_window_days)
        prev_q = f"{int(q[:4]) - 1}{q[4:]}"

        if ledger_map:
            led_dt = pd.Series(
                [ledger_map.get((c, q), pd.NaT) for c in df["code"]],
                index=df.index,
                dtype="datetime64[ns]",
            )
        else:
            led_dt = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")

        curr_upd = df["upd_dt"]
        prev_upd = (
            df["code"].map(upd_by_q[prev_q])
            if prev_q in upd_by_q
            else pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
        )

        m_ledger = led_dt.notna() & (led_dt > rpt_dt) & (led_dt <= max_dt)
        m_curr = (~m_ledger) & curr_upd.notna() & (curr_upd > rpt_dt) & (curr_upd <= max_dt)
        m_prev = (~m_ledger) & (~m_curr) & prev_upd.notna() & (prev_upd > rpt_dt) & (prev_upd <= max_dt)
        m_stat = (~m_ledger) & (~m_curr) & (~m_prev)

        notice_dt = pd.Series(stat_dt, index=df.index, dtype="datetime64[ns]")
        notice_dt[m_ledger] = led_dt[m_ledger]
        notice_dt[m_curr] = curr_upd[m_curr]
        notice_dt[m_prev] = prev_upd[m_prev]

        src_ser = pd.Series("statutory_fallback", index=df.index, dtype=object)
        src_ser[m_ledger] = "first_notice_ledger"
        src_ser[m_curr] = "curr_yjbb"
        src_ser[m_prev] = "prev_q_comparative"

        source_counts["first_notice_ledger"] += int(m_ledger.sum())
        source_counts["curr_yjbb"] += int(m_curr.sum())
        source_counts["prev_q_comparative"] += int(m_prev.sum())
        source_counts["statutory_fallback"] += int(m_stat.sum())

        if list_dates:
            l_ser = df["code"].map(list_dates)
            pre_ipo = l_ser.notna() & (notice_dt < l_ser)
            if pre_ipo.any():
                clamped_pre_ipo += int(pre_ipo.sum())
                notice_dt[pre_ipo] = l_ser[pre_ipo]
        else:
            l_ser = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")

        # Opt-in zero-early-fallback safe timestamp (preserves legacy first_notice_ts parity intact):
        # - statutory_fallback -> statutory_deadline + late_window_days
        # - pre-IPO quarter (list_date > report_date) under statutory_fallback / prev_q_comparative
        #   -> max(list_date, statutory(Q + 1yr))
        safe_dt = notice_dt.copy()
        if m_stat.any():
            safe_dt[m_stat] = stat_dt + pd.Timedelta(days=late_window_days)
        pre_ipo_q = (m_stat | m_prev) & l_ser.notna() & (l_ser > rpt_dt)
        if pre_ipo_q.any():
            next_yr_stat = statutory_pit_deadline(f"{int(q[:4]) + 1}{q[4:]}")
            floor_pre_ipo = l_ser[pre_ipo_q].clip(lower=next_yr_stat)
            safe_dt[pre_ipo_q] = safe_dt[pre_ipo_q].where(safe_dt[pre_ipo_q] >= floor_pre_ipo, floor_pre_ipo)
        if list_dates:
            need_list_clamp = l_ser.notna() & (safe_dt < l_ser)
            if need_list_clamp.any():
                safe_dt[need_list_clamp] = l_ser[need_list_clamp]

        ind_clean = (
            df["所处行业"]
            .where(df["所处行业"].notna(), "")
            .astype(str)
            .str.strip()
            .replace({"nan": "", "None": ""})
        )

        q_out = pd.DataFrame(
            {
                "code": df["code"].astype(str).values,
                "report_date": rpt_dt,
                "quarter": q,
                "first_notice_ts": notice_dt.values,
                "notice_source": src_ser.astype(str).values,
                "revision_seq": np.zeros(len(df), dtype=np.int16),
                "is_restatement": np.zeros(len(df), dtype=bool),
                "eps": pd.to_numeric(df["每股收益"], errors="coerce").astype(np.float32).values,
                "rev": pd.to_numeric(df["营业总收入-营业总收入"], errors="coerce").astype(np.float32).values,
                "rev_yoy": pd.to_numeric(df["营业总收入-同比增长"], errors="coerce").astype(np.float32).values,
                "rev_qoq": pd.to_numeric(df["营业总收入-季度环比增长"], errors="coerce").astype(np.float32).values,
                "np": pd.to_numeric(df["净利润-净利润"], errors="coerce").astype(np.float32).values,
                "np_yoy": pd.to_numeric(df["净利润-同比增长"], errors="coerce").astype(np.float32).values,
                "np_qoq": pd.to_numeric(df["净利润-季度环比增长"], errors="coerce").astype(np.float32).values,
                "bps": pd.to_numeric(df["每股净资产"], errors="coerce").astype(np.float32).values,
                "roe": pd.to_numeric(df["净资产收益率"], errors="coerce").astype(np.float32).values,
                "ocf_ps": pd.to_numeric(df["每股经营现金流量"], errors="coerce").astype(np.float32).values,
                "gross_margin": pd.to_numeric(df["销售毛利率"], errors="coerce").astype(np.float32).values,
                "industry": ind_clean.values,
                "first_notice_ts_safe": safe_dt.values,
            }
        )
        quarter_frames.append(q_out)

    ledger_df = pd.concat(quarter_frames, ignore_index=True) if quarter_frames else pd.DataFrame()

    # Build deterministic alphabetical industry dictionary matching small_cap_v2 universe
    ind_source_df = ledger_df[ledger_df["code"].isin(panel_code_set)] if panel_code_set else ledger_df
    valid_inds = sorted(
        {
            s
            for s in ind_source_df["industry"].unique().tolist()
            if isinstance(s, str) and s.strip() and s.strip().lower() != "nan"
        }
    )
    # Append any extra non-empty industries from outside panel_code_set at the tail so IDs 0..N-1 match small_cap_v2
    extra_inds = sorted(
        {
            s
            for s in ledger_df["industry"].unique().tolist()
            if isinstance(s, str) and s.strip() and s.strip().lower() != "nan" and s not in valid_inds
        }
    )
    all_inds = valid_inds + extra_inds
    ind_name_to_id = {nm: idx for idx, nm in enumerate(all_inds)}
    ind_id_to_name = {str(idx): nm for idx, nm in enumerate(all_inds)}

    ledger_df["industry_id"] = np.asarray(
        [ind_name_to_id.get(s, -1) for s in ledger_df["industry"]],
        dtype=np.int16,
    )
    ledger_df = ledger_df.sort_values(["first_notice_ts", "code", "report_date", "revision_seq"], kind="mergesort").reset_index(
        drop=True
    )

    write_parquet_zstd_atomic(
        ledger_df,
        sdir / SILVER_PIT_YJBB_RELPATH,
        schema=PIT_FUNDAMENTAL_LEDGER_SCHEMA,
    )

    # Write compact append-only first_notice_dates ledger
    fn_df = ledger_df[["code", "quarter", "first_notice_ts", "notice_source"]].drop_duplicates(
        subset=["code", "quarter"], keep="first"
    )
    write_parquet_zstd_atomic(fn_df, sdir / SILVER_FIRST_NOTICE_RELPATH)

    # Save industry_dict.json
    hub_io.save_json_atomic(
        sdir / SILVER_INDUSTRY_DICT_RELPATH,
        {
            "id_to_name": ind_id_to_name,
            "name_to_id": ind_name_to_id,
            "count": len(all_inds),
        },
    )

    # Build CSI300 dynamic bitemporal intervals from csi300.txt (read-only)
    csi_src = Path(csi300_instruments_path).expanduser()
    csi_rows: list[dict[str, Any]] = []
    if csi_src.is_file():
        for code_s, s_dt, e_dt in hub_io.read_instruments(csi_src):
            norm_c = hub_codes.normalize_code(code_s)
            vf_ts = pd.Timestamp(s_dt)
            vt_ts = pd.Timestamp(e_dt)
            csi_rows.append(
                {
                    "code": norm_c,
                    "valid_from": vf_ts,
                    "valid_to": vt_ts,
                    "known_from": vf_ts,
                    "universe": "csi300",
                }
            )
    csi_df = (
        pd.DataFrame(csi_rows).sort_values(["code", "valid_from"]).reset_index(drop=True)
        if csi_rows
        else pd.DataFrame(columns=["code", "valid_from", "valid_to", "known_from", "universe"])
    )
    write_parquet_zstd_atomic(
        csi_df,
        sdir / SILVER_CSI300_INTERVALS_RELPATH,
        schema=PIT_INTERVAL_SCHEMA,
    )

    # Write static-concept / static-snapshot anti-leakage guard registry
    snap_dt = static_snapshot_date or max_panel_date
    static_meta = {
        "updated_at": utc_now_iso(),
        "policy": "raise_LookAheadLeakError_when_as_of_lt_valid_from",
        "datasets": {
            "ths_cn_concept_snapshot": {
                "is_static_snapshot": True,
                "valid_from": snap_dt,
                "description": "THS latest concept membership snapshot (no historical PIT history; forbidden for backtests < valid_from)",
            },
            "ths_static_industry_snapshot": {
                "is_static_snapshot": True,
                "valid_from": snap_dt,
                "description": "THS point-in-time-unversioned static industry snapshot",
            },
            "cn_stock_names_snapshot": {
                "is_static_snapshot": True,
                "valid_from": snap_dt,
                "description": "Latest stock abbreviation dictionary (never infer historical ST status from today's name)",
            },
        },
    }
    hub_io.save_json_atomic(sdir / SILVER_STATIC_SNAPSHOTS_RELPATH, static_meta)

    return {
        "total_filings": int(len(ledger_df)),
        "n_codes": int(ledger_df["code"].nunique()) if not ledger_df.empty else 0,
        "n_quarters": len(qs),
        "notice_source_counts": source_counts,
        "clamped_pre_ipo_count": clamped_pre_ipo,
        "n_industries": len(all_inds),
        "csi300_intervals": int(len(csi_df)),
        "static_snapshot_valid_from": snap_dt,
    }


def append_pit_fundamentals_yjbb(
    incoming_events: pd.DataFrame,
    *,
    silver_dir: Path | str = DEFAULT_SILVER_DIR,
    lock_timeout_sec: float = 300.0,
) -> dict[str, Any]:
    """Append new or genuinely restated quarterly disclosures to ``fundamentals_yjbb.parquet`` under ``StoreLock``."""
    sdir = Path(silver_dir).expanduser()
    ledger_path = sdir / SILVER_PIT_YJBB_RELPATH
    fn_path = sdir / SILVER_FIRST_NOTICE_RELPATH

    with hub_io.StoreLock(sdir, timeout_sec=lock_timeout_sec):
        existing = pq.read_table(ledger_path).to_pandas() if ledger_path.is_file() else None
        prev_len = len(existing) if existing is not None else 0
        inc = incoming_events.copy()
        if "first_notice_ts_safe" not in inc.columns and "first_notice_ts" in inc.columns:
            inc["first_notice_ts_safe"] = pd.to_datetime(inc["first_notice_ts"], errors="coerce").dt.tz_localize(None)
        if existing is not None and "first_notice_ts_safe" not in existing.columns and "first_notice_ts" in existing.columns:
            existing["first_notice_ts_safe"] = pd.to_datetime(existing["first_notice_ts"], errors="coerce").dt.tz_localize(None)
        merged = append_bitemporal_events(existing, inc)
        write_parquet_zstd_atomic(merged, ledger_path, schema=PIT_FUNDAMENTAL_LEDGER_SCHEMA)

        if not merged.empty:
            fn_df = (
                merged[merged["revision_seq"] == 0][["code", "quarter", "first_notice_ts", "notice_source"]]
                .drop_duplicates(subset=["code", "quarter"], keep="first")
                .reset_index(drop=True)
            )
            write_parquet_zstd_atomic(fn_df, fn_path)

        return {
            "previous_rows": prev_len,
            "total_rows": int(len(merged)),
            "appended_rows": int(len(merged) - prev_len),
        }


def _active_yjbb_quarters_for_date(target_date: str | _date) -> list[str]:
    """Return active A-share quarterly report periods whose disclosure window covers ``target_date``."""
    d = _date.fromisoformat(str(target_date)[:10]) if isinstance(target_date, str) else target_date
    yr, mo = d.year, d.month
    if mo <= 4:
        return [f"{yr - 1}1231", f"{yr}0331"]
    if mo <= 8:
        return [f"{yr - 1}1231", f"{yr}0331", f"{yr}0630"]
    if mo <= 10:
        return [f"{yr}0630", f"{yr}0930"]
    return [f"{yr}0930"]


def sync_pit_fundamentals_yjbb(
    *,
    silver_dir: Path | str = DEFAULT_SILVER_DIR,
    target_date: str | None = None,
    quarters: Sequence[str] | None = None,
    yjbb_fetcher: Any = None,
    lock_timeout_sec: float = 300.0,
) -> dict[str, Any]:
    """Incrementally fetch active-quarter yjbb disclosures and append to ``fundamentals_yjbb.parquet``.

    Strictly sets ``first_notice_ts_safe = max(statutory_pit_deadline(q), notice_date)`` when notice
    is late, and never mutates prior ``revision_seq == 0`` first-notice timestamps.
    """
    sdir = Path(silver_dir).expanduser()
    eff_dt = target_date or hub_calendar.cn_today()
    q_list = list(quarters) if quarters else _active_yjbb_quarters_for_date(eff_dt)

    if yjbb_fetcher is None:
        from cn_data_hub.pipelines.micro_panels import _default_yjbb_fetcher

        fetch_fn = _default_yjbb_fetcher
    else:
        fetch_fn = yjbb_fetcher

    ind_dict_path = sdir / SILVER_INDUSTRY_DICT_RELPATH
    ind_to_id: dict[str, int] = {}
    if ind_dict_path.is_file():
        try:
            ind_df = pd.read_parquet(ind_dict_path)
            if "industry" in ind_df.columns and "industry_id" in ind_df.columns:
                ind_to_id = {str(r.industry): int(r.industry_id) for r in ind_df.itertuples(index=False)}
        except Exception:
            ind_to_id = {}

    parts: list[pd.DataFrame] = []
    fetch_warnings: list[str] = []
    for q in q_list:
        try:
            raw = fetch_fn(q)
        except Exception as exc:
            fetch_warnings.append(f"yjbb_fetch_failed:{q}:{exc}")
            continue
        if raw is None or len(raw) == 0 or "股票代码" not in raw.columns:
            continue
        rpt_ts = pd.Timestamp(f"{q[:4]}-{q[4:6]}-{q[6:]}")
        stat_ts = pd.Timestamp(statutory_pit_deadline(q)).tz_localize(None)
        codes_norm = [_normalize_namechange_code(v) for v in raw["股票代码"]]
        nd_raw = (
            _parse_pit_date_series(raw["最新公告日期"])
            if "最新公告日期" in raw.columns
            else pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
        )
        # Strictly causal first_notice_ts_safe: valid notice > rpt_ts kept as-is (including delayed filings!),
        # missing/corrupt notice falls back to statutory deadline.
        fn_ts = nd_raw.where(nd_raw.notna() & (nd_raw > rpt_ts), stat_ts)
        fn_safe = fn_ts.where(fn_ts >= stat_ts, fn_ts)
        ind_ser = raw["所处行业"].fillna("").astype(str).str.strip() if "所处行业" in raw.columns else pd.Series("", index=raw.index)
        ind_ids = [np.int16(ind_to_id.get(s, -1)) for s in ind_ser]

        def _f32(col: str, _raw: pd.DataFrame = raw) -> np.ndarray:
            if col not in _raw.columns:
                return np.full(len(_raw), np.nan, dtype=np.float32)
            return pd.to_numeric(_raw[col], errors="coerce").to_numpy(dtype=np.float32)

        sub = pd.DataFrame(
            {
                "code": codes_norm,
                "report_date": rpt_ts,
                "quarter": str(q),
                "first_notice_ts": fn_ts,
                "notice_source": "sync_yjbb_em",
                "revision_seq": np.int16(0),
                "is_restatement": False,
                "eps": _f32("每股收益"),
                "rev": _f32("营业总收入-营业总收入"),
                "rev_yoy": _f32("营业总收入-同比增长"),
                "rev_qoq": _f32("营业总收入-季度环比增长"),
                "np": _f32("净利润-净利润"),
                "np_yoy": _f32("净利润-同比增长"),
                "np_qoq": _f32("净利润-季度环比增长"),
                "bps": _f32("每股净资产"),
                "roe": _f32("净资产收益率"),
                "ocf_ps": _f32("每股经营现金流量"),
                "gross_margin": _f32("销售毛利率"),
                "industry": ind_ser.to_numpy(dtype=object),
                "industry_id": np.asarray(ind_ids, dtype=np.int16),
                "first_notice_ts_safe": fn_safe,
            }
        )
        sub = sub.dropna(subset=["code"]).drop_duplicates(subset=["code", "quarter"], keep="last")
        if not sub.empty:
            parts.append(sub)

    if not parts:
        return {
            "status": "warn_fetch_failed" if fetch_warnings else "no_new_filings",
            "quarters": q_list,
            "appended_rows": 0,
            "warnings": fetch_warnings,
        }

    incoming = pd.concat(parts, ignore_index=True)
    res = append_pit_fundamentals_yjbb(incoming, silver_dir=sdir, lock_timeout_sec=lock_timeout_sec)
    res["status"] = "appended" if int(res.get("appended_rows", 0)) > 0 else "up_to_date"
    res["quarters"] = q_list
    res["warnings"] = fetch_warnings
    return res


# ---------------------------------------------------------------------------
# Full Silver Data Lake Orchestrator
# ---------------------------------------------------------------------------
def materialize_silver_lake(
    *,
    silver_dir: Path | str = DEFAULT_SILVER_DIR,
    small_cap_cache_dir: Path | str = DEFAULT_SMALL_CAP_CACHE_DIR,
    v2_cache_dir: Path | str | None = DEFAULT_SMALL_CAP_V2_CACHE_DIR,
    t0_multi_cache_dir: Path | str = DEFAULT_T0_MULTI_CACHE_DIR,
    csi300_instruments_path: Path | str = DEFAULT_CSI300_INSTRUMENTS_PATH,
    hot_year: int = DEFAULT_HOT_YEAR,
    lock_timeout_sec: float = 600.0,
) -> dict[str, Any]:
    """Materialize the complete Unified Silver Bitemporal Data Lake under ``StoreLock``."""
    t0 = time.perf_counter()
    sdir = Path(silver_dir).expanduser()
    cdir = Path(small_cap_cache_dir).expanduser()
    t0dir = Path(t0_multi_cache_dir).expanduser()

    with hub_io.StoreLock(sdir, timeout_sec=lock_timeout_sec):
        eq_summary = bootstrap_equities_silver(
            silver_dir=sdir,
            small_cap_cache_dir=cdir,
            v2_cache_dir=v2_cache_dir,
            hot_year=hot_year,
        )
        etf_summary = bootstrap_etfs_silver(
            silver_dir=sdir,
            etf_panel_path=t0dir / "etf_daily_panel.parquet",
            hot_year=hot_year,
        )
        cb_summary = bootstrap_cbonds_silver(
            silver_dir=sdir,
            cb_panel_path=t0dir / "cb_daily_panel.parquet",
            cb_meta_path=t0dir / "cb_universe_meta.parquet",
            hot_year=hot_year,
        )
        bench_summary = bootstrap_benchmarks_silver(
            silver_dir=sdir,
            benchmarks_path=cdir / "benchmarks.parquet",
        )
        pit_summary = bootstrap_pit_fundamentals_and_intervals(
            silver_dir=sdir,
            small_cap_cache_dir=cdir,
            csi300_instruments_path=csi300_instruments_path,
        )

        # Measure physical Silver Lake size
        total_bytes = 0
        file_count = 0
        for fp in sdir.rglob("*"):
            if fp.is_file() and not fp.name.startswith("."):
                total_bytes += fp.stat().st_size
                file_count += 1

        summary = {
            "silver_dir": str(sdir),
            "created_at": utc_now_iso(),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "file_count": file_count,
            "total_bytes": total_bytes,
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "equities": eq_summary,
            "etfs": etf_summary,
            "cbonds": cb_summary,
            "benchmarks": bench_summary,
            "pit": pit_summary,
        }
        hub_io.save_json_atomic(sdir / "silver_summary.json", summary)
        return summary
