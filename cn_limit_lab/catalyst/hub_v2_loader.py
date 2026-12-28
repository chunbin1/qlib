"""Stage 2 `cn_data_hub` v2 Adapter for `cn_limit_lab/catalyst`.

Loads ALL equity bars, execution limit masks, delisting financial-risk mask, PIT industry IDs,
benchmarks, defensive ETFs, PIT fundamental catalyst features, and daily microstructure/price/liquidity
features exclusively from `~/.qlib/hub_v2` via `cn_data_hub.v2.query.HubStore`
(zero reads from legacy `small_cap_cache/panels` or `small_cap_cache/yjbb`; external Hithink 320-industry
and 09:25 auction side-inputs remain separate external files when diagnostic Tracks H1/H2 are invoked).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pyarrow as pa

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from cn_data_hub.v2.contract import (
    SILVER_ETF_5M_DAILY_RELPATH,
    SILVER_MICRO_5M_DAILY_RELPATH,
    read_year_shards_dedup_pandas,
)
from cn_data_hub.v2.query import HubStore
from cn_limit_lab.catalyst.catalyst_engine import (
    CatalystStore,
    build_feature_workspace,
    derive_limit_and_fried_masks,
)

HUB_ETF_TO_THSCODE: dict[str, str] = {
    "SH518880": "518880.SH",
    "SH513100": "513100.SH",
    "SH511010": "511010.SH",
    "SZ159915": "159915.SZ",
}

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

HUB_PIT_COLS: tuple[str, ...] = (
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


def _scatter_df_to_panels(
    df: pd.DataFrame,
    cols: Sequence[str],
    cal: pd.DatetimeIndex,
    codes: list[str],
) -> dict[str, pd.DataFrame]:
    n_cal, n_stocks = len(cal), len(codes)
    cal_ns = cal.values.astype("datetime64[ns]").astype(np.int64)

    d_ns = pd.to_datetime(df["date"]).dt.tz_localize(None).values.astype("datetime64[ns]").astype(np.int64)
    d_idx = np.searchsorted(cal_ns, d_ns)
    # Use exact dict lookup so unsorted `codes` never breaks binary search!
    code_to_pos = {str(c): idx for idx, c in enumerate(codes)}
    c_raw = df["code"].astype(str).tolist()
    c_pos = np.fromiter((code_to_pos.get(c, -1) for c in c_raw), dtype=np.int64, count=len(c_raw))
    valid = (
        (d_idx >= 0)
        & (d_idx < n_cal)
        & (cal_ns[np.clip(d_idx, 0, max(n_cal - 1, 0))] == d_ns)
        & (c_pos >= 0)
    )
    di = d_idx[valid]
    ci = c_pos[valid]
    out: dict[str, pd.DataFrame] = {}
    for c in cols:
        arr = np.full((n_cal, n_stocks), np.nan, dtype=np.float32)
        arr[di, ci] = df[c].to_numpy(dtype=np.float32, copy=False)[valid]
        out[c] = pd.DataFrame(arr, index=cal, columns=codes, dtype="float32")
    return out


def load_catalyst_store_from_hub(
    truncate_end_date: str | None = None,
    *,
    hub_root: Path | str = Path("~/.qlib/hub_v2").expanduser(),
    legacy_end_date: str = "2026-12-14",
    codes_order: list[str] | None = None,
) -> CatalystStore:
    """Construct `CatalystStore` exclusively from `cn_data_hub.v2.query.HubStore`."""
    root = Path(hub_root)
    hs = HubStore(root)
    eff_end = truncate_end_date if truncate_end_date is not None else legacy_end_date
    if legacy_end_date is not None and pd.Timestamp(eff_end) > pd.Timestamp(legacy_end_date):
        eff_end = legacy_end_date

    # 1. Load Silver Equities (`equities`) with bitemporal `as_of=eff_end` guard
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
    hub_codes_sorted = sorted(set(eq_codes_arr.tolist()))
    codes = list(codes_order) if codes_order is not None else hub_codes_sorted
    n_cal, n_stocks = len(cal), len(codes)

    cal_ns = cal.values.astype("datetime64[ns]").astype(np.int64)
    row_d_idx = np.searchsorted(cal_ns, eq_dates.values.astype("datetime64[ns]").astype(np.int64))
    code_to_col = {c: idx for idx, c in enumerate(codes)}
    row_c_idx = np.fromiter((code_to_col.get(c, -1) for c in eq_codes_arr), dtype=np.int32, count=len(eq_codes_arr))
    v_row = row_c_idx >= 0
    rd = row_d_idx[v_row]
    rc_idx = row_c_idx[v_row]

    def _df_f32(table: pa.Table, col_name: str, default: float = np.nan) -> pd.DataFrame:
        out = np.full((n_cal, n_stocks), default, dtype=np.float32)
        vals = table.column(col_name).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)[v_row]
        out[rd, rc_idx] = vals
        return pd.DataFrame(out, index=cal, columns=codes, dtype="float32")

    def _df_bool(table: pa.Table, col_name: str) -> pd.DataFrame:
        out = np.zeros((n_cal, n_stocks), dtype=bool)
        vals = table.column(col_name).to_pandas().fillna(False).to_numpy(dtype=bool, copy=False)[v_row]
        out[rd, rc_idx] = vals
        return pd.DataFrame(out, index=cal, columns=codes, dtype=bool)

    raw_open = _df_f32(eq_tbl, "raw_open")
    raw_high = _df_f32(eq_tbl, "raw_high")
    raw_low = _df_f32(eq_tbl, "raw_low")
    raw_close = _df_f32(eq_tbl, "raw_close")
    adj_open = _df_f32(eq_tbl, "adj_open")
    adj_close = _df_f32(eq_tbl, "adj_close")
    vol_shares = _df_f32(eq_tbl, "vol_shares")
    amount_yuan = _df_f32(eq_tbl, "amount_yuan")
    turn_pct = _df_f32(eq_tbl, "turn_pct")
    circ_mv = _df_f32(eq_tbl, "circ_mv")
    listed_days = _df_f32(eq_tbl, "listed_days", default=0.0).fillna(0.0).astype("float32")

    ind_f32 = _df_f32(eq_tbl, "industry_id", default=-1.0)
    ind_i16 = np.where(np.isfinite(ind_f32.to_numpy()), ind_f32.to_numpy(), -1.0).astype(np.int16)
    # Forward-fill PIT industry_id across temporary suspension days after first disclosure (purely causal `.ffill()`)
    ind_df_ff = pd.DataFrame(np.where(ind_i16 >= 0, ind_i16.astype(np.float32), np.nan), index=cal, columns=codes).ffill()
    industry_map = ind_df_ff.fillna(-1.0).astype("int16")

    is_st = _df_bool(eq_tbl, "is_st")
    exact_pit_fin_risk = _df_bool(eq_tbl, "exact_pit_fin_risk")
    limit_up_close = _df_bool(eq_tbl, "limit_up_close")
    limit_down_close = _df_bool(eq_tbl, "limit_down_close")
    limit_up_open = _df_bool(eq_tbl, "limit_up_open")
    limit_down_open = _df_bool(eq_tbl, "limit_down_open")
    del eq_tbl

    # Derive intraday `touched_limit_up` & `limit_break_close` (`炸板`) from Hub Silver OHLC while keeping Hub's open-limit masks
    _, _, touched_up, fried_board = derive_limit_and_fried_masks(
        raw_open=raw_open,
        raw_high=raw_high,
        raw_close=raw_close,
        adj_open=adj_open,
        adj_close=adj_close,
        amount_yuan=amount_yuan,
        is_st=is_st,
        limit_up_close=limit_up_close,
        cal=cal,
        codes=codes,
    )

    # 2. Load Gold PIT Fundamentals (`strict first_notice_ts < trade_date`)
    pit_df = hs.load_features(
        groups=["pit_fundamental"],
        columns=list(HUB_PIT_COLS),
        start="2019-01-02",
        end=eff_end,
        as_of=eff_end,
    )
    pit_panels = _scatter_df_to_panels(pit_df, HUB_PIT_COLS, cal, codes)
    del pit_df
    # Forward-fill PIT ratios across halted rows so held stocks retain their last disclosed PIT ratio during 1-3d halts
    for k in list(pit_panels.keys()):
        if k not in ("pit_days_since_notice", "pit_pead_active"):
            pit_panels[k] = pit_panels[k].ffill().astype("float32")
    dsa = pit_panels["pit_days_since_notice"]
    pit_panels["pit_pead_active20"] = ((dsa >= 1.0) & (dsa <= 20.0)).astype("float32")
    pit_panels["pit_pead_active45"] = ((dsa >= 1.0) & (dsa <= 45.0)).astype("float32")

    # 3. Load Silver Benchmarks (`SH000300`, `SH000852`, `SZ399303`)
    bench_df = hs.load_bars("benchmarks", columns=["close"], start="2019-01-02", end=eff_end, as_of=eff_end)
    assert isinstance(bench_df, pd.DataFrame)
    bench_df["date"] = pd.to_datetime(bench_df["date"]).dt.tz_localize(None)
    benchmarks = bench_df.pivot(index="date", columns="code", values="close").reindex(cal).ffill()

    # 4. Load Silver Defensive ETFs (`SH518880`, `SH513100`, `SH511010`, `SZ159915`) — ZERO amount.ffill()!
    etf_df = hs.load_bars(
        "etfs",
        columns=["raw_open", "raw_close", "adj_open", "adj_close", "amount_yuan", "limit_up_open", "limit_down_open"],
        codes=list(HUB_ETF_TO_THSCODE.keys()),
        start="2019-01-02",
        end=eff_end,
        as_of=eff_end,
    )
    assert isinstance(etf_df, pd.DataFrame)
    etf_df["date"] = pd.to_datetime(etf_df["date"]).dt.tz_localize(None)

    etf_5m_by_hub: dict[str, pd.DataFrame] = {}
    etf_5m_dir = root / "silver" / SILVER_ETF_5M_DAILY_RELPATH
    if etf_5m_dir.is_dir():
        e5_df = read_year_shards_dedup_pandas(
            etf_5m_dir,
            columns=["date", "code", "causal_nav_prem_pct", "morning_halted", "m5_c_0935", "m5_amt_0935"],
            start="2019-01-02",
            end=eff_end,
        )
        if not e5_df.empty:
            for hc, egrp in e5_df[e5_df["code"].isin(set(HUB_ETF_TO_THSCODE.keys()))].groupby("code", sort=False):
                etf_5m_by_hub[str(hc)] = egrp.drop_duplicates("date", keep="last").set_index("date").sort_index()

    etfs: dict[str, pd.DataFrame] = {}
    for hub_code, ths_code in HUB_ETF_TO_THSCODE.items():
        grp = etf_df[etf_df["code"] == hub_code].drop_duplicates("date").set_index("date").sort_index().reindex(cal)
        grp = grp.rename(columns={"amount_yuan": "amount"})
        # Only forward-fill close prices for momentum / EoD reference; NEVER ffill amount, raw_open, or adj_open!
        for col in ("raw_close", "adj_close"):
            if col in grp.columns:
                grp[col] = grp[col].ffill()
        for bcol in ("limit_up_open", "limit_down_open"):
            if bcol in grp.columns:
                grp[bcol] = grp[bcol].where(grp[bcol].notna(), False).astype(bool)
        e5_sub = etf_5m_by_hub.get(hub_code)
        if e5_sub is not None:
            e5_re = e5_sub.reindex(cal)
            grp["causal_nav_prem_pct"] = pd.to_numeric(e5_re["causal_nav_prem_pct"], errors="coerce")
            grp["morning_halted"] = pd.Series(e5_re["morning_halted"], index=cal, dtype="boolean").fillna(False).astype(bool)
            grp["m5_c_0935"] = pd.to_numeric(e5_re["m5_c_0935"], errors="coerce")
            grp["m5_amt_0935"] = pd.to_numeric(e5_re["m5_amt_0935"], errors="coerce")
        etfs[ths_code] = grp

    # 5. Optional A-share 09:35 5m checkpoint panels for 09:38 intraday execution (`m5_c_0935`, `m5_amt_0935`)
    eq_m5_c0935_df: pd.DataFrame | None = None
    eq_m5_a0935_df: pd.DataFrame | None = None
    micro_5m_dir = root / "silver" / SILVER_MICRO_5M_DAILY_RELPATH
    if micro_5m_dir.is_dir():
        m5_eq = read_year_shards_dedup_pandas(
            micro_5m_dir,
            columns=["date", "code", "m5_c_0935", "m5_amt_0935"],
            start="2019-01-02",
            end=eff_end,
        )
        if not m5_eq.empty:
            m5_panels = _scatter_df_to_panels(m5_eq, ["m5_c_0935", "m5_amt_0935"], cal, codes)
            eq_m5_c0935_df = m5_panels["m5_c_0935"]
            eq_m5_a0935_df = m5_panels["m5_amt_0935"]

    # 5. Industry Dictionary Metadata
    ind_id_to_name: dict[int, str] = {}
    ind_json = root / "silver" / "pit_intervals" / "industry_dict.json"
    if ind_json.is_file():
        meta = json.loads(ind_json.read_text())
        for k, v in meta.get("id_to_name", {}).items():
            ind_id_to_name[int(k)] = str(v)

    adj_ret = adj_close.pct_change(fill_method=None)
    pit_audit = {
        "source": "cn_data_hub.v2.HubStore",
        "hub_root": str(root),
        "effective_end_date": eff_end,
        "unique_industries": len(ind_id_to_name),
        "codes_with_industry_end": int((industry_map.iloc[-1] >= 0).sum()),
    }

    return CatalystStore(
        cal=cal,
        codes=codes,
        raw_open=raw_open,
        raw_close=raw_close,
        raw_high=raw_high,
        raw_low=raw_low,
        adj_open=adj_open,
        adj_close=adj_close,
        adj_ret=adj_ret,
        vol_shares=vol_shares,
        turn_pct=turn_pct,
        amount_yuan=amount_yuan,
        circ_mv=circ_mv,
        is_st=is_st,
        limit_up_close=limit_up_close,
        limit_down_close=limit_down_close,
        limit_up_open=limit_up_open,
        limit_down_open=limit_down_open,
        touched_limit_up=touched_up,
        limit_break_close=fried_board,
        listed_days=listed_days,
        benchmarks=benchmarks,
        etfs=etfs,
        pit_feats=pit_panels,
        exact_pit_fin_risk=exact_pit_fin_risk,
        industry_map=industry_map,
        ind_id_to_name=ind_id_to_name,
        pit_audit=pit_audit,
        m5_c_0935=eq_m5_c0935_df,
        m5_amt_0935=eq_m5_a0935_df,
    )


def build_feature_workspace_from_hub(
    store: CatalystStore,
    *,
    hub_root: Path | str = Path("~/.qlib/hub_v2").expanduser(),
    use_hub_gold_micro: bool = True,
) -> dict[str, Any]:
    """Build Catalyst FeatureWorkspace backed by `HubStore`, optionally overriding daily micro/price/vol cols directly from Hub Gold."""
    fw = build_feature_workspace(store)
    if not use_hub_gold_micro:
        return fw

    hs = HubStore(hub_root)
    eff_end = store.cal[-1].strftime("%Y-%m-%d")
    gold_cols = [
        "roc_1",
        "vol_20",
        "overnight_ret_1d",
        "overnight_minus_intraday_1d",
        "upper_shadow_1d",
    ]
    gdf = hs.load_features(
        groups=["price_vol", "micro_daily"],
        columns=gold_cols,
        start=store.cal[0].strftime("%Y-%m-%d"),
        end=eff_end,
        as_of=eff_end,
    )
    gp = _scatter_df_to_panels(gdf, gold_cols, store.cal, store.codes)
    del gdf

    fw["roc_1"] = gp["roc_1"]
    fw["vol20"] = gp["vol_20"]
    fw["overnight_ret_1d"] = gp["overnight_ret_1d"]
    # Hub `overnight_minus_intraday_1d == overnight - intraday == -intra_minus_ovn_1d`
    intra_minus_ovn_1d_hub = (-gp["overnight_minus_intraday_1d"]).astype("float32")
    fw["intra_minus_ovn_10d"] = intra_minus_ovn_1d_hub.rolling(10, min_periods=5).mean().astype("float32")
    # Note: Hub `upper_shadow_1d = (high - max(open, close)) / (high - low)` in [0, 1] vs legacy `/ close`
    fw["upper_shadow_5d"] = gp["upper_shadow_1d"].rolling(5, min_periods=2).mean().astype("float32")
    return fw
