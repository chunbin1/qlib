"""Stage 2 `cn_data_hub` v2 Adapter for `cn_limit_lab/micro_limit`.

Loads ALL market, limit, delisting-risk, industry, benchmark, ETF, market-regime, and PIT
fundamental inputs exclusively from `/Users/lee/.qlib/hub_v2` via `cn_data_hub.v2.query.HubStore`
(zero reads from legacy `small_cap_cache`, `small_cap_v2_cache/exec_aux_panels`,
`small_cap_v2_regime.parquet`, or `etf_defensive_panels.parquet`).
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pyarrow as pa

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cn_data_hub.v2.query import HubStore
from micro_limit_engine import ETFPanelStore, FastMarketStore

DEFAULT_DEFENSIVE_ETFS: tuple[str, ...] = (
    "SH510300",
    "SH510880",
    "SH511010",
    "SH511260",
    "SH513100",
    "SH513500",
    "SH518880",
)

EQUITY_LOAD_COLS: tuple[str, ...] = (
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
    "limit_up_open",
    "limit_down_open",
    "exact_pit_fin_risk",
    "industry_id",
)


def _extract_code_array_from_arrow(code_col: pa.ChunkedArray) -> np.ndarray:
    """Fast dictionary-aware Arrow string column -> 1D object array."""
    if code_col.num_chunks == 0:
        return np.empty(0, dtype=object)
    if pa.types.is_dictionary(code_col.type):
        if code_col.num_chunks == 1:
            c0 = code_col.chunk(0)
            d_obj = np.asarray(c0.dictionary.to_pylist(), dtype=object)
            return d_obj[c0.indices.to_numpy(zero_copy_only=False)]
        pool: dict[str, str] = {}
        parts: list[np.ndarray] = []
        for chk in code_col.chunks:
            interned = [pool.setdefault(s, s) for s in chk.dictionary.to_pylist()]
            d_obj = np.asarray(interned, dtype=object)
            parts.append(d_obj[chk.indices.to_numpy(zero_copy_only=False)])
        return np.concatenate(parts)
    return code_col.to_numpy(zero_copy_only=False)


def load_fast_market_store_from_hub(
    truncate_end_date: str | None = None,
    *,
    hub_root: Path | str = "/Users/lee/.qlib/hub_v2",
    legacy_end_date: str = "2026-12-14",
    etf_codes: Sequence[str] = DEFAULT_DEFENSIVE_ETFS,
) -> FastMarketStore:
    """Construct `FastMarketStore` reading 100% of market/ETF/regime/PIT data from `HubStore`."""
    hs = HubStore(hub_root)
    eff_end = truncate_end_date if truncate_end_date is not None else legacy_end_date
    if legacy_end_date is not None and pd.Timestamp(eff_end) > pd.Timestamp(legacy_end_date):
        eff_end = legacy_end_date

    # 1. Load Silver equities via Arrow projection + bitemporal `as_of=eff_end` guard
    eq_tbl = hs.load_bars(
        "equities",
        columns=EQUITY_LOAD_COLS,
        start="2019-01-02",
        end=eff_end,
        as_of=eff_end,
        as_arrow=True,
    )
    assert isinstance(eq_tbl, pa.Table)

    eq_dates = pd.to_datetime(eq_tbl.column("date").to_pandas()).dt.tz_localize(None)
    eq_codes_arr = _extract_code_array_from_arrow(eq_tbl.column("code"))

    cal = pd.DatetimeIndex(np.sort(eq_dates.unique()))
    codes = sorted(set(eq_codes_arr.tolist()))
    n_cal = len(cal)
    n_stocks = len(codes)

    cal_ns = cal.values.astype("datetime64[ns]").astype(np.int64)
    row_d_idx = np.searchsorted(cal_ns, eq_dates.values.astype("datetime64[ns]").astype(np.int64))
    codes_np = np.asarray(codes, dtype=str)
    row_c_idx = np.searchsorted(codes_np, eq_codes_arr.astype(str))

    def _scatter_f32(table: pa.Table, col_name: str) -> np.ndarray:
        out = np.full((n_cal, n_stocks), np.nan, dtype=np.float32)
        vals = table.column(col_name).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        out[row_d_idx, row_c_idx] = vals
        return np.ascontiguousarray(out)

    def _scatter_bool(table: pa.Table, col_name: str) -> np.ndarray:
        out = np.zeros((n_cal, n_stocks), dtype=bool)
        vals = table.column(col_name).to_pandas().fillna(False).to_numpy(dtype=bool, copy=False)
        out[row_d_idx, row_c_idx] = vals
        return np.ascontiguousarray(out)

    raw_open = _scatter_f32(eq_tbl, "raw_open")
    raw_high = _scatter_f32(eq_tbl, "raw_high")
    raw_low = _scatter_f32(eq_tbl, "raw_low")
    raw_close = _scatter_f32(eq_tbl, "raw_close")
    adj_open = _scatter_f32(eq_tbl, "adj_open")
    adj_close = _scatter_f32(eq_tbl, "adj_close")
    vol_shares = _scatter_f32(eq_tbl, "vol_shares")
    amount_yuan = _scatter_f32(eq_tbl, "amount_yuan")
    turn_pct = _scatter_f32(eq_tbl, "turn_pct")
    circ_mv = _scatter_f32(eq_tbl, "circ_mv")
    listed_days = _scatter_f32(eq_tbl, "listed_days")
    industry_map = _scatter_f32(eq_tbl, "industry_id")

    is_st = _scatter_bool(eq_tbl, "is_st")
    pit_fin_risk = _scatter_bool(eq_tbl, "exact_pit_fin_risk")
    limit_up_close = _scatter_bool(eq_tbl, "limit_up_close")
    limit_down_close = _scatter_bool(eq_tbl, "limit_down_close")
    limit_up_open = _scatter_bool(eq_tbl, "limit_up_open")
    limit_down_open = _scatter_bool(eq_tbl, "limit_down_open")
    del eq_tbl

    # 2. Load Gold PIT Fundamentals (`strict first_notice_ts < trade_date` TTM features)
    pit_df = hs.load_features(
        groups=["pit_fundamental"],
        columns=["pit_bp", "pit_sp", "pit_ep", "pit_roe_val"],
        start="2019-01-02",
        end=eff_end,
        as_of=eff_end,
    )
    pit_d_ns = pd.to_datetime(pit_df["date"]).dt.tz_localize(None).values.astype("datetime64[ns]").astype(np.int64)
    pit_d_idx = np.searchsorted(cal_ns, pit_d_ns)
    pit_c_raw = pit_df["code"].to_numpy(dtype=str)
    pit_c_pos = np.searchsorted(codes_np, pit_c_raw)
    valid_pit = (
        (pit_d_idx >= 0)
        & (pit_d_idx < n_cal)
        & (cal_ns[np.clip(pit_d_idx, 0, max(n_cal - 1, 0))] == pit_d_ns)
        & (pit_c_pos >= 0)
        & (pit_c_pos < n_stocks)
        & (codes_np[np.clip(pit_c_pos, 0, max(n_stocks - 1, 0))] == pit_c_raw)
    )
    pd_i = pit_d_idx[valid_pit]
    pc_i = pit_c_pos[valid_pit]

    def _scatter_pit(df: pd.DataFrame, col_name: str) -> np.ndarray:
        arr = np.full((n_cal, n_stocks), np.nan, dtype=np.float32)
        arr[pd_i, pc_i] = df[col_name].to_numpy(dtype=np.float32, copy=False)[valid_pit]
        return arr

    hub_pit_bp = _scatter_pit(pit_df, "pit_bp")
    hub_pit_sp = _scatter_pit(pit_df, "pit_sp")
    hub_pit_ep = _scatter_pit(pit_df, "pit_ep")
    hub_pit_roe_val = _scatter_pit(pit_df, "pit_roe_val")
    del pit_df

    # Map Gold ratio features (`pit_bp = bps/rc`, `pit_sp = ann_rev/mv`, `pit_ep = ann_np/mv`, `pit_roe_val = roe%/100`)
    # into FastMarketStore's `(pit_bps, pit_roe, pit_ann_rev, pit_ann_np)` slots so `build_pure_panel_factors`
    # reproduces `hub_v2`'s exact bitemporal ratios without altering `micro_limit_engine.py`.
    rc_pos = np.where(np.isfinite(raw_close) & (raw_close > 0.0), raw_close, np.nan)
    mv_pos = np.where(np.isfinite(circ_mv) & (circ_mv > 0.0), circ_mv, np.nan)
    pit_bps = np.ascontiguousarray((hub_pit_bp * rc_pos).astype(np.float32))
    pit_roe = np.ascontiguousarray((hub_pit_roe_val * 100.0).astype(np.float32))
    pit_ann_rev = np.ascontiguousarray((hub_pit_sp * mv_pos).astype(np.float32))
    pit_ann_np = np.ascontiguousarray((hub_pit_ep * mv_pos).astype(np.float32))

    # 3. Load Silver Benchmarks (`SH000300`, `SH000852`, `SZ399303`)
    bench_df = hs.load_bars("benchmarks", columns=["close"], start="2019-01-02", end=eff_end, as_of=eff_end)
    assert isinstance(bench_df, pd.DataFrame)
    bench_df["date"] = pd.to_datetime(bench_df["date"]).dt.tz_localize(None)
    bench_piv = bench_df.pivot(index="date", columns="code", values="close").reindex(cal).ffill()

    # 4. Load Gold Market Regime (`fg_sector_regime/market_regime.parquet`, 32 columns)
    reg_df = hs.load_regime(start="2019-01-02", end=eff_end, as_of=eff_end)
    reg_df = reg_df.set_index(pd.to_datetime(reg_df["date"]).dt.tz_localize(None)).drop(columns=["date"], errors="ignore")
    regime_ext = reg_df.sort_index().reindex(cal)

    # 5. Load Silver ETFs (`SH518880` Gold, `SH513100` Nasdaq, `SH511260` 10Y Bond, etc.)
    etf_list = sorted({str(c).strip().upper() for c in etf_codes})
    edf = hs.load_bars(
        "etfs",
        columns=["raw_open", "raw_close", "adj_open", "adj_close", "amount_yuan"],
        codes=etf_list,
        start="2019-01-02",
        end=eff_end,
        as_of=eff_end,
    )
    assert isinstance(edf, pd.DataFrame)
    edf["date"] = pd.to_datetime(edf["date"]).dt.tz_localize(None)

    def _epiv(col: str) -> pd.DataFrame:
        return edf.pivot(index="date", columns="code", values=col).reindex(index=cal, columns=etf_list)

    ero = _epiv("raw_open")
    erc = _epiv("raw_close")
    eao = _epiv("adj_open")
    eac = _epiv("adj_close")
    eam = _epiv("amount_yuan")
    etf_store = ETFPanelStore(
        cal=cal,
        codes=etf_list,
        raw_open=np.ascontiguousarray(ero.to_numpy(dtype=np.float64)),
        raw_close=np.ascontiguousarray(erc.to_numpy(dtype=np.float64)),
        adj_open=np.ascontiguousarray(eao.to_numpy(dtype=np.float64)),
        adj_close=np.ascontiguousarray(eac.to_numpy(dtype=np.float64)),
        amount_yuan=np.ascontiguousarray(eam.to_numpy(dtype=np.float64)),
        adj_close_df=eac,
    )

    valid_bar = np.isfinite(adj_close) & (adj_close > 0.0) & np.isfinite(amount_yuan) & (amount_yuan > 0.0)
    any_valid = valid_bar.any(axis=0)
    rev_first = np.argmax(valid_bar[::-1, :], axis=0)
    lvi = np.where(any_valid, n_cal - 1 - rev_first, -1).astype(np.int32)

    is_star = np.array([c.startswith("SH68") for c in codes], dtype=bool)
    is_mc = np.array([c.startswith(("SH60", "SZ00", "SZ30")) for c in codes], dtype=bool)

    return FastMarketStore(
        cal=cal,
        codes=codes,
        is_star=is_star,
        is_mc=is_mc,
        raw_open=raw_open,
        raw_close=raw_close,
        raw_high=raw_high,
        raw_low=raw_low,
        adj_open=adj_open,
        adj_close=adj_close,
        vol_shares=vol_shares,
        turn_pct=turn_pct,
        amount_yuan=amount_yuan,
        circ_mv=circ_mv,
        listed_days=listed_days,
        is_st=is_st,
        pit_fin_risk=pit_fin_risk,
        limit_up_close=limit_up_close,
        limit_down_close=limit_down_close,
        limit_up_open=limit_up_open,
        limit_down_open=limit_down_open,
        last_valid_idx=lvi,
        pit_bps=pit_bps,
        pit_roe=pit_roe,
        pit_ann_rev=pit_ann_rev,
        pit_ann_np=pit_ann_np,
        industry_map=industry_map,
        benchmarks=bench_piv,
        regime_ext=regime_ext,
        etfs=etf_store,
    )
