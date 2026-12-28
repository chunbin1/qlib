"""Micro-Limit Fast Causal Research & Exact Single-Account RMB Integer-Lot Engine.

Designed for `cn_limit_lab/micro_limit` (executed on `win-gpu` with `OMP_NUM_THREADS=4`, RAM <= 5GB).

Guarantees all 6 Hard Quant Gatekeepers:
  1. Strictly Causal (`<= T` close signals -> `T+1` open execution): zero look-ahead, zero future
     leakage, truncation-invariant bit-for-bit on raw panels.
  2. Exact A-share Cash Account Integer-Lot Execution (`25w` = 250,000 RMB & `50w` = 500,000 RMB):
     - Main (`SH60`/`SZ00`) & ChiNext (`SZ30`): 100-share lots.
     - STAR (`SH68`): 200-share min + 1-share increment (skips unaffordable slots causally).
     - ETFs (`SH51xxxx`): 100-unit lots, `0` stamp duty, conservative `T+1` hold lock.
     - Stocks: `T+1` hold lock, strict `T+1` open limit-up unbuyable & open limit-down unsellable,
       suspension locks (`amount_yuan <= 0`), delisting force-close at final valid bar.
     - Fees: `0.00011` (`万1.1`) commission supporting both `免5` (`min_comm=0.0`) and `最低5元`
       (`min_comm=5.0`), plus `0.0005` (`5bp`) stock sell stamp duty (`0` on ETFs).
  3. Supports `1x` (`30bps` RT stock / `10bps` RT liquid CSI300 & ETF) and `2x` (`60bps` RT stock /
     `20bps` RT CSI300 & ETF) slippage.
  4. Single shared RMB `cash` balance across offensive Micro/Small-Cap stock sleeve, optional
     CSI300 V3+V1 stock sleeve, and optional Cross-Asset ETF (`518880` Gold / `513100` Nasdaq /
     `511260` 10Y Bond / `510880` Dividend / `510300` CSI300) integer-lot sleeve.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

CHINEXT_20PCT_DATE = pd.Timestamp("2020-08-24")
ANCHOR_DATE = pd.Timestamp("2019-01-02")
IS_START = "2020-01-02"
IS_END = "2022-12-30"
OOS_START = "2023-01-03"
OOS_END = "2026-12-14"


# ---------------------------------------------------------------------------
# Data Store & Loaders
# ---------------------------------------------------------------------------


@dataclass
class ETFPanelStore:
    cal: pd.DatetimeIndex
    codes: list[str]
    raw_open: np.ndarray    # float64 (n_cal, n_etfs)
    raw_close: np.ndarray   # float64 (n_cal, n_etfs)
    adj_open: np.ndarray    # float64 (n_cal, n_etfs)
    adj_close: np.ndarray   # float64 (n_cal, n_etfs)
    amount_yuan: np.ndarray # float64 (n_cal, n_etfs)
    adj_close_df: pd.DataFrame
    causal_nav_prem_pct: np.ndarray | None = None
    morning_halted: np.ndarray | None = None
    m5_c_0935: np.ndarray | None = None
    m5_amt_0935: np.ndarray | None = None
    limit_up_open: np.ndarray | None = None
    limit_down_open: np.ndarray | None = None


@dataclass
class FastMarketStore:
    cal: pd.DatetimeIndex
    codes: list[str]
    is_star: np.ndarray          # bool (n_stocks,)
    is_mc: np.ndarray            # bool (n_stocks,) Main + ChiNext
    raw_open: np.ndarray         # float32 (n_cal, n_stocks)
    raw_close: np.ndarray        # float32 (n_cal, n_stocks)
    raw_high: np.ndarray         # float32 (n_cal, n_stocks)
    raw_low: np.ndarray          # float32 (n_cal, n_stocks)
    adj_open: np.ndarray         # float32 (n_cal, n_stocks)
    adj_close: np.ndarray        # float32 (n_cal, n_stocks)
    vol_shares: np.ndarray       # float32 (n_cal, n_stocks)
    turn_pct: np.ndarray         # float32 (n_cal, n_stocks)
    amount_yuan: np.ndarray      # float32 (n_cal, n_stocks)
    circ_mv: np.ndarray          # float32 (n_cal, n_stocks)
    listed_days: np.ndarray      # float32 (n_cal, n_stocks)
    is_st: np.ndarray            # bool (n_cal, n_stocks)
    pit_fin_risk: np.ndarray     # bool (n_cal, n_stocks)
    limit_up_close: np.ndarray   # bool (n_cal, n_stocks)
    limit_down_close: np.ndarray # bool (n_cal, n_stocks)
    limit_up_open: np.ndarray    # bool (n_cal, n_stocks)
    limit_down_open: np.ndarray  # bool (n_cal, n_stocks)
    last_valid_idx: np.ndarray   # int32 (n_stocks,)
    pit_bps: np.ndarray | None
    pit_roe: np.ndarray | None
    pit_ann_rev: np.ndarray | None
    pit_ann_np: np.ndarray | None
    industry_map: np.ndarray | None
    benchmarks: pd.DataFrame
    regime_ext: pd.DataFrame | None
    etfs: ETFPanelStore | None
    m5_c_0935: np.ndarray | None = None
    m5_amt_0935: np.ndarray | None = None


def derive_adj_open_df(raw_open: pd.DataFrame, raw_close: pd.DataFrame, adj_close: pd.DataFrame) -> pd.DataFrame:
    valid = (raw_open > 0) & (raw_close > 0) & (adj_close > 0) & raw_open.notna() & raw_close.notna() & adj_close.notna()
    factor = (adj_close / raw_close).where(valid)
    return (raw_open * factor).astype("float32")


def derive_open_limit_masks_df(
    raw_open: pd.DataFrame,
    raw_close: pd.DataFrame,
    is_st: pd.DataFrame,
    cal: pd.DatetimeIndex,
    codes: list[str],
    eps: float = 0.002,
    *,
    adj_open: pd.DataFrame | None = None,
    adj_close: pd.DataFrame | None = None,
    amount_yuan: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from cn_data_hub.codes import build_board_limit_pct_df

    lim_pct = build_board_limit_pct_df(cal, codes, is_st)

    prev_raw_close = raw_close.ffill().shift(1)
    valid = prev_raw_close.notna() & (prev_raw_close > 0) & raw_open.notna() & (raw_open > 0)
    if amount_yuan is not None:
        valid = valid & (amount_yuan > 0)

    up_raw = raw_open >= prev_raw_close * (1.0 + lim_pct - eps)
    dn_raw = raw_open <= prev_raw_close * (1.0 - lim_pct + eps)

    if adj_open is not None and adj_close is not None:
        prev_ac = adj_close.ffill().shift(1)
        adj_factor = (adj_close / raw_close.where(raw_close > 0)).replace([np.inf, -np.inf], np.nan)
        prev_af = adj_factor.ffill().shift(1)
        af_chg = (adj_factor / prev_af.where(prev_af > 0) - 1.0).abs()
        is_corp_action = (af_chg >= 0.005).fillna(False)
        up_adj = (adj_open > 0) & (prev_ac > 0) & (adj_open >= prev_ac * (1.0 + lim_pct - eps))
        dn_adj = (adj_open > 0) & (prev_ac > 0) & (adj_open <= prev_ac * (1.0 - lim_pct + eps))
        limit_up_open = (valid & up_raw.where(~is_corp_action, up_adj)).fillna(False).astype(bool)
        limit_down_open = (valid & dn_raw.where(~is_corp_action, dn_adj)).fillna(False).astype(bool)
    else:
        limit_up_open = (valid & up_raw).fillna(False).astype(bool)
        limit_down_open = (valid & dn_raw).fillna(False).astype(bool)
    return limit_up_open, limit_down_open


def load_fast_market_store(
    data_dir: Path | str | None = None,
    truncate_end_date: str | None = None,
    *,
    raw_cache_dir: Path | str | None = None,
    v2_cache_dir: Path | str | None = None,
    etf_cache_dir: Path | str | None = None,
) -> FastMarketStore:
    """Load panels, exec_aux_panels, benchmarks, regime, and defensive ETFs into compact float32 arrays."""
    if data_dir is not None and (Path(data_dir).expanduser() / "panels").is_dir():
        ddir = Path(data_dir).expanduser()
        rdir = ddir
        v2dir = ddir
        edir = ddir
    else:
        rdir = Path(raw_cache_dir or "~/.qlib/qlib_data/cn_data_full/small_cap_cache").expanduser()
        v2dir = Path(v2_cache_dir or "~/.qlib/small_cap_v2_cache").expanduser()
        edir = Path(etf_cache_dir or "~/.qlib/cn_limit_lab_cache/micro_limit").expanduser()
    pdir = rdir / "panels"
    aux_dir = v2dir / "exec_aux_panels"

    adj_close_df = pd.read_parquet(pdir / "adj_close.parquet")
    adj_close_df.index = pd.to_datetime(adj_close_df.index).tz_localize(None)
    if truncate_end_date is not None:
        adj_close_df = adj_close_df.loc[adj_close_df.index <= pd.Timestamp(truncate_end_date)]
    cal = pd.DatetimeIndex(adj_close_df.index)
    codes = list(adj_close_df.columns)

    def _p(name: str, dtype: str = "float32", fill_bool: bool = False) -> pd.DataFrame:
        df = pd.read_parquet(pdir / f"{name}.parquet")
        df.index = pd.to_datetime(df.index).tz_localize(None)
        if fill_bool:
            return df.reindex(index=cal, columns=codes).fillna(False).astype(bool)
        return df.reindex(index=cal, columns=codes).astype(dtype)

    raw_open_df = _p("raw_open")
    raw_close_df = _p("raw_close")
    raw_high_df = _p("raw_high")
    raw_low_df = _p("raw_low")
    vol_shares_df = _p("vol_shares")
    turn_pct_df = _p("turn_pct")
    amount_yuan_df = _p("amount_yuan")
    circ_mv_df = _p("circ_mv")
    listed_days_df = _p("listed_days")
    is_st_df = _p("is_st", fill_bool=True)
    limit_up_close_df = _p("limit_up", fill_bool=True)
    limit_down_close_df = _p("limit_down", fill_bool=True)

    def _read_aux(path: Path) -> pd.DataFrame | None:
        if path.is_file():
            df = pd.read_parquet(path)
            df.index = pd.to_datetime(df.index).tz_localize(None)
            if truncate_end_date is not None:
                df = df.loc[df.index <= pd.Timestamp(truncate_end_date)]
            return df
        return None

    def _overlay_aux(raw_aux: pd.DataFrame | None, fallback_fn, dtype: str, fill_bool: bool = False) -> pd.DataFrame:
        if raw_aux is None or len(raw_aux) == 0:
            res = fallback_fn()
            return res.eq(True).astype(bool) if fill_bool else res.astype(dtype)
        missing_dts = cal.difference(raw_aux.index)
        missing_cols = pd.Index(codes).difference(raw_aux.columns)
        if fill_bool:
            aligned = raw_aux.reindex(index=cal, columns=codes, fill_value=False).eq(True).astype(bool)
        else:
            aligned = raw_aux.reindex(index=cal, columns=codes)
        if len(missing_dts) > 0 or len(missing_cols) > 0:
            fb = fallback_fn().reindex(index=cal, columns=codes)
            if fill_bool:
                fb = fb.eq(True).astype(bool)
            if len(missing_dts) > 0:
                aligned.loc[missing_dts] = fb.loc[missing_dts]
            if len(missing_cols) > 0:
                aligned[missing_cols] = fb[missing_cols]
        return aligned.astype(dtype)

    pit_fin_risk_df = _overlay_aux(
        _read_aux(aux_dir / "exact_pit_fin_risk.parquet"),
        lambda: _p("pit_fin_risk", fill_bool=True),
        dtype="bool",
        fill_bool=True,
    )
    adj_open_df = _overlay_aux(
        _read_aux(aux_dir / "adj_open.parquet"),
        lambda: derive_adj_open_df(raw_open_df, raw_close_df, adj_close_df),
        dtype="float32",
    )

    _derived_lim: tuple[pd.DataFrame, pd.DataFrame] | None = None

    def _get_lim() -> tuple[pd.DataFrame, pd.DataFrame]:
        nonlocal _derived_lim
        if _derived_lim is None:
            _derived_lim = derive_open_limit_masks_df(
                raw_open_df, raw_close_df, is_st_df, cal, codes,
                adj_open=adj_open_df, adj_close=adj_close_df, amount_yuan=amount_yuan_df,
            )
        return _derived_lim

    raw_luo = _read_aux(aux_dir / "limit_up_open.parquet")
    raw_ldo = _read_aux(aux_dir / "limit_down_open.parquet")
    if raw_luo is not None and raw_ldo is not None:
        limit_up_open_df = _overlay_aux(raw_luo, lambda: _get_lim()[0], dtype="bool", fill_bool=True)
        limit_down_open_df = _overlay_aux(raw_ldo, lambda: _get_lim()[1], dtype="bool", fill_bool=True)
    else:
        limit_up_open_df, limit_down_open_df = _get_lim()

    def _opt_np(path: Path) -> np.ndarray | None:
        df = _read_aux(path)
        return np.ascontiguousarray(df.reindex(index=cal, columns=codes).to_numpy(dtype=np.float32)) if df is not None else None

    pit_bps = _opt_np(pdir / "pit_bps.parquet")
    pit_roe = _opt_np(pdir / "pit_roe.parquet")
    pit_ann_rev = _opt_np(pdir / "pit_ann_rev.parquet")
    pit_ann_np = _opt_np(pdir / "pit_ann_np.parquet")
    industry_map = _opt_np(aux_dir / "industry_map.parquet")

    bench_raw = pd.read_parquet(rdir / "benchmarks.parquet")
    bench_raw["date"] = pd.to_datetime(bench_raw["date"])
    if truncate_end_date is not None:
        bench_raw = bench_raw[bench_raw["date"] <= pd.Timestamp(truncate_end_date)]
    bench_piv = bench_raw.pivot(index="date", columns="code", values="close").reindex(cal).ffill()

    regime_ext: pd.DataFrame | None = None
    reg_p = v2dir / "small_cap_v2_regime.parquet"
    if reg_p.is_file():
        rdf = pd.read_parquet(reg_p)
        if not isinstance(rdf.index, pd.DatetimeIndex):
            for c in ("date", "datetime"):
                if c in rdf.columns:
                    rdf = rdf.set_index(pd.to_datetime(rdf[c]))
                    break
        if truncate_end_date is not None:
            rdf = rdf.loc[rdf.index <= pd.Timestamp(truncate_end_date)]
        regime_ext = rdf.sort_index().reindex(cal)

    etf_store: ETFPanelStore | None = None
    etf_p = edir / "etf_defensive_panels.parquet"
    if etf_p.is_file():
        edf = pd.read_parquet(etf_p)
        edf["date"] = pd.to_datetime(edf["date"])
        if truncate_end_date is not None:
            edf = edf[edf["date"] <= pd.Timestamp(truncate_end_date)]
        etf_codes = sorted(edf["code"].unique().tolist())

        def _epiv(col: str) -> pd.DataFrame:
            return edf.pivot(index="date", columns="code", values=col).reindex(index=cal, columns=etf_codes)

        ero = _epiv("raw_open")
        erc = _epiv("raw_close")
        eao = _epiv("adj_open")
        eac = _epiv("adj_close")
        eam = _epiv("amount_yuan")
        etf_store = ETFPanelStore(
            cal=cal,
            codes=etf_codes,
            raw_open=np.ascontiguousarray(ero.to_numpy(dtype=np.float64)),
            raw_close=np.ascontiguousarray(erc.to_numpy(dtype=np.float64)),
            adj_open=np.ascontiguousarray(eao.to_numpy(dtype=np.float64)),
            adj_close=np.ascontiguousarray(eac.to_numpy(dtype=np.float64)),
            amount_yuan=np.ascontiguousarray(eam.to_numpy(dtype=np.float64)),
            adj_close_df=eac,
        )

    adj_c_np = np.ascontiguousarray(adj_close_df.to_numpy(dtype=np.float32))
    amt_np = np.ascontiguousarray(amount_yuan_df.to_numpy(dtype=np.float32))
    lvi = np.full(len(codes), -1, dtype=np.int32)

    is_star = np.array([c.startswith("SH68") for c in codes], dtype=bool)
    is_mc = np.array([c.startswith(("SH60", "SZ00", "SZ30")) for c in codes], dtype=bool)

    return FastMarketStore(
        cal=cal,
        codes=codes,
        is_star=is_star,
        is_mc=is_mc,
        raw_open=np.ascontiguousarray(raw_open_df.to_numpy(dtype=np.float32)),
        raw_close=np.ascontiguousarray(raw_close_df.to_numpy(dtype=np.float32)),
        raw_high=np.ascontiguousarray(raw_high_df.to_numpy(dtype=np.float32)),
        raw_low=np.ascontiguousarray(raw_low_df.to_numpy(dtype=np.float32)),
        adj_open=np.ascontiguousarray(adj_open_df.to_numpy(dtype=np.float32)),
        adj_close=adj_c_np,
        vol_shares=np.ascontiguousarray(vol_shares_df.to_numpy(dtype=np.float32)),
        turn_pct=np.ascontiguousarray(turn_pct_df.to_numpy(dtype=np.float32)),
        amount_yuan=amt_np,
        circ_mv=np.ascontiguousarray(circ_mv_df.to_numpy(dtype=np.float32)),
        listed_days=np.ascontiguousarray(listed_days_df.to_numpy(dtype=np.float32)),
        is_st=np.ascontiguousarray(is_st_df.to_numpy(dtype=bool)),
        pit_fin_risk=np.ascontiguousarray(pit_fin_risk_df.to_numpy(dtype=bool)),
        limit_up_close=np.ascontiguousarray(limit_up_close_df.to_numpy(dtype=bool)),
        limit_down_close=np.ascontiguousarray(limit_down_close_df.to_numpy(dtype=bool)),
        limit_up_open=np.ascontiguousarray(limit_up_open_df.to_numpy(dtype=bool)),
        limit_down_open=np.ascontiguousarray(limit_down_open_df.to_numpy(dtype=bool)),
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


# ---------------------------------------------------------------------------
# Fast Vectorized Cross-Sectional & Causal Pool Utilities (NumPy)
# ---------------------------------------------------------------------------


def cs_rank_pct_np(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Strictly per-date percentile rank in (0, 1] inside `mask` (NaN outside)."""
    df = pd.DataFrame(np.where(mask, arr, np.nan))
    return np.ascontiguousarray(df.rank(axis=1, pct=True, method="average").to_numpy(dtype=np.float32))


def cs_zscore_np(arr: np.ndarray, mask: np.ndarray, clip: float = 3.0) -> np.ndarray:
    """Strictly per-date cross-sectional z-score inside `mask`, clipped to [-clip, clip]."""
    x = np.where(mask & np.isfinite(arr), arr.astype(np.float64), np.nan)
    with np.errstate(invalid="ignore"):
        cnt = np.sum(np.isfinite(x), axis=1, keepdims=True)
        mu = np.nanmean(x, axis=1, keepdims=True)
        sd = np.nanstd(x, axis=1, ddof=1, keepdims=True)
    sd = np.where((cnt >= 5) & np.isfinite(sd) & (sd > 1e-12), sd, np.nan)
    z = (x - mu) / sd
    if clip > 0:
        z = np.clip(z, -clip, clip)
    return np.ascontiguousarray(z.astype(np.float32))


def build_eligibility_and_pools(
    store: FastMarketStore,
    min_listed_days: int = 1095,
    min_price: float = 2.0,
    min_amt_med20: float = 2e7,
    boards: Literal["all", "mc"] = "all",
) -> dict[str, np.ndarray]:
    """Build strictly causal eligibility & micro/small-cap pool boolean masks (n_cal, n_stocks)."""
    tradable = (
        (store.amount_yuan > 0.0)
        & np.isfinite(store.circ_mv)
        & (store.circ_mv > 0.0)
        & np.isfinite(store.adj_close)
        & (store.adj_close > 0.0)
        & np.isfinite(store.raw_close)
        & (store.raw_close > 0.0)
    )
    amt_med20 = (
        pd.DataFrame(store.amount_yuan)
        .rolling(20, min_periods=5)
        .median()
        .to_numpy(dtype=np.float32)
    )
    elig = (
        tradable
        & (~store.is_st)
        & (store.listed_days >= float(min_listed_days))
        & (store.raw_close >= float(min_price))
        & (amt_med20 >= float(min_amt_med20))
        & (~store.pit_fin_risk)
    )
    hold_safe = tradable & (~store.is_st) & (~store.pit_fin_risk)

    if boards == "mc":
        elig = elig & store.is_mc[None, :]
        hold_safe = hold_safe & store.is_mc[None, :]

    mv_rank = (
        pd.DataFrame(np.where(elig, store.circ_mv, np.nan))
        .rank(axis=1, ascending=True, method="first")
        .to_numpy(dtype=np.float32)
    )
    out: dict[str, np.ndarray] = {
        "tradable": tradable,
        "amt_med20": amt_med20,
        "elig_safe": elig,
        "hold_safe": hold_safe,
        "mv_rank": mv_rank,
    }
    for cap_n in (150, 200, 300, 400, 600, 800, 1200, 1500):
        out[f"bot{cap_n}"] = elig & np.isfinite(mv_rank) & (mv_rank <= float(cap_n))
    return out


# ---------------------------------------------------------------------------
# Strictly Causal Pure-Panel Factor Builder (Truncation-Invariant Bit-for-Bit)
# ---------------------------------------------------------------------------


def build_pure_panel_factors(store: FastMarketStore) -> dict[str, np.ndarray]:
    """Compute strictly causal price, turnover, attention, microstructure, and PIT factors directly from raw panels.

    Every row `T` uses exclusively observations `<= T` close. Truncating `store` at any date `T_cut`
    yields bit-for-bit identical factor values on `<= T_cut`.
    """
    ac = pd.DataFrame(store.adj_close.astype(np.float64))
    ao = pd.DataFrame(store.adj_open.astype(np.float64))
    rc = pd.DataFrame(store.raw_close.astype(np.float64))
    ro = pd.DataFrame(store.raw_open.astype(np.float64))
    rh = pd.DataFrame(store.raw_high.astype(np.float64))
    rl = pd.DataFrame(store.raw_low.astype(np.float64))
    turn = pd.DataFrame(store.turn_pct.astype(np.float64))
    amt = pd.DataFrame(store.amount_yuan.astype(np.float64))
    vol = pd.DataFrame(store.vol_shares.astype(np.float64))
    mv = pd.DataFrame(store.circ_mv.astype(np.float64))

    ret1 = ac.pct_change(fill_method=None)
    roc3 = ac / ac.shift(3) - 1.0
    roc5 = ac / ac.shift(5) - 1.0
    roc10 = ac / ac.shift(10) - 1.0
    roc20 = ac / ac.shift(20) - 1.0
    roc60 = ac / ac.shift(60) - 1.0

    ma5 = ac.rolling(5, min_periods=3).mean()
    ma10 = ac.rolling(10, min_periods=5).mean()
    ma20 = ac.rolling(20, min_periods=10).mean()
    bias5 = ac / ma5 - 1.0
    bias10 = ac / ma10 - 1.0
    bias20 = ac / ma20 - 1.0
    dd20 = ac / ac.rolling(20, min_periods=5).max() - 1.0

    vol5 = ret1.rolling(5, min_periods=3).std()
    vol20 = ret1.rolling(20, min_periods=10).std()
    vol60 = ret1.rolling(60, min_periods=20).std()

    # Intraday vs Overnight decomposition (A-share institutional accumulation vs retail gap-up hype)
    prev_ac = ac.shift(1)
    overnight_1d = (ao / prev_ac.where(prev_ac > 0) - 1.0).where((ao > 0) & (prev_ac > 0))
    intraday_1d = (ac / ao.where(ao > 0) - 1.0).where((ac > 0) & (ao > 0))
    intra_minus_over_5d = (intraday_1d - overnight_1d).rolling(5, min_periods=3).mean()
    intra_minus_over_20d = (intraday_1d - overnight_1d).rolling(20, min_periods=10).mean()

    # Clean VWAP & intraday accumulation (close vs VWAP, VWAP vs open, close position in H-L range)
    raw_vwap = (amt.where(amt > 0) / vol.where(vol > 0)).replace([np.inf, -np.inf], np.nan)
    vwap_ratio = raw_vwap / rc.where(rc > 0)
    clean_vwap = raw_vwap.where((vwap_ratio >= 0.75) & (vwap_ratio <= 1.25))
    close_vs_vwap_1d = rc / clean_vwap - 1.0
    close_vs_vwap_5d = close_vs_vwap_1d.rolling(5, min_periods=2).mean()
    close_vs_vwap_20d = close_vs_vwap_1d.rolling(20, min_periods=8).mean()

    hl_span = (rh - rl).where(rh > rl)
    close_pos_1d = ((rc - rl) / hl_span).clip(0.0, 1.0)
    close_pos_5d = close_pos_1d.rolling(5, min_periods=2).mean()
    upper_shadow_5d = (((rh - np.maximum(ro, rc)) / rc.where(rc > 0)).clip(0.0, 0.30)).rolling(5, min_periods=2).mean()

    # Attention & Turnover stabilization
    turn1 = turn
    turn5 = turn.rolling(5, min_periods=2).mean()
    turn20 = turn.rolling(20, min_periods=8).mean()
    turn60 = turn.rolling(60, min_periods=20).mean()
    turn_std20 = turn.rolling(20, min_periods=8).std()
    turn_ratio_5_20 = (turn5 / turn20.where(turn20 > 1e-4)).clip(0.0, 10.0)
    turn_ratio_1_20 = (turn1 / turn20.where(turn20 > 1e-4)).clip(0.0, 15.0)
    illiq20 = (ret1.abs() / (amt / 1e8).clip(lower=0.05)).rolling(20, min_periods=8).mean()

    # Max 1d surge in last 5d/10d (Bali-Cakici-Whitelaw lottery / MAX anomaly filter)
    max_ret_5d = ret1.rolling(5, min_periods=2).max()
    max_ret_20d = ret1.rolling(20, min_periods=8).max()

    # Fast vectorized 20d rolling correlation between turnover and 1d return (zero pandas pairwise overhead)
    valid_tr = turn.notna() & ret1.notna()
    t_clean = turn.where(valid_tr)
    r_clean = ret1.where(valid_tr)
    tr_prod = (t_clean * r_clean).rolling(20, min_periods=10).mean()
    t_mu20 = t_clean.rolling(20, min_periods=10).mean()
    r_mu20 = r_clean.rolling(20, min_periods=10).mean()
    t_sd20 = t_clean.rolling(20, min_periods=10).std(ddof=0)
    r_sd20 = r_clean.rolling(20, min_periods=10).std(ddof=0)
    denom_tr = (t_sd20 * r_sd20).where(lambda s: s > 1e-10)
    vol_ret_corr20 = ((tr_prod - t_mu20 * r_mu20) / denom_tr).clip(-1.0, 1.0)

    # PIT Fundamental Value & Quality Hygiene (from strictly causal PIT panels)
    log_mv = np.log(mv.where(mv > 0))
    if store.pit_bps is not None:
        bps = pd.DataFrame(store.pit_bps.astype(np.float64))
        pit_bp = (bps / rc.where(rc > 0)).clip(-2.0, 5.0)
    else:
        pit_bp = pd.DataFrame(np.nan, index=ac.index, columns=ac.columns)

    if store.pit_ann_rev is not None:
        rev = pd.DataFrame(store.pit_ann_rev.astype(np.float64))
        # Note: circ_mv is in yuan (or check scale dynamically via ratio median)
        mv_med = float(np.nanmedian(store.circ_mv[store.circ_mv > 0]))
        rev_med = float(np.nanmedian(store.pit_ann_rev[store.pit_ann_rev > 0]))
        mv_scale = 1e4 if (mv_med < 1e7 and rev_med > 1e7) else 1.0
        pit_sp = (rev / (mv.where(mv > 0) * mv_scale)).clip(-1.0, 20.0)
    else:
        pit_sp = pd.DataFrame(np.nan, index=ac.index, columns=ac.columns)
        mv_scale = 1.0

    if store.pit_ann_np is not None:
        ann_np = pd.DataFrame(store.pit_ann_np.astype(np.float64))
        pit_ep = (ann_np / (mv.where(mv > 0) * mv_scale)).clip(-2.0, 2.0)
    else:
        pit_ep = pd.DataFrame(np.nan, index=ac.index, columns=ac.columns)

    pit_roe = (
        pd.DataFrame(store.pit_roe.astype(np.float64)).clip(-100.0, 100.0)
        if store.pit_roe is not None
        else pd.DataFrame(np.nan, index=ac.index, columns=ac.columns)
    )

    def _f32(df_x: pd.DataFrame) -> np.ndarray:
        return np.ascontiguousarray(df_x.to_numpy(dtype=np.float32))

    return {
        "neg_mv": _f32(-log_mv),
        "ret1": _f32(ret1),
        "roc3": _f32(roc3),
        "roc5": _f32(roc5),
        "roc10": _f32(roc10),
        "roc20": _f32(roc20),
        "roc60": _f32(roc60),
        "bias5": _f32(bias5),
        "bias10": _f32(bias10),
        "bias20": _f32(bias20),
        "dd20": _f32(dd20),
        "vol5": _f32(vol5),
        "vol20": _f32(vol20),
        "vol60": _f32(vol60),
        "overnight_1d": _f32(overnight_1d),
        "intraday_1d": _f32(intraday_1d),
        "intra_minus_over_5d": _f32(intra_minus_over_5d),
        "intra_minus_over_20d": _f32(intra_minus_over_20d),
        "close_vs_vwap_5d": _f32(close_vs_vwap_5d),
        "close_vs_vwap_20d": _f32(close_vs_vwap_20d),
        "close_pos_5d": _f32(close_pos_5d),
        "upper_shadow_5d": _f32(upper_shadow_5d),
        "turn1": _f32(turn1),
        "turn5": _f32(turn5),
        "turn20": _f32(turn20),
        "turn60": _f32(turn60),
        "turn_std20": _f32(turn_std20),
        "turn_ratio_5_20": _f32(turn_ratio_5_20),
        "turn_ratio_1_20": _f32(turn_ratio_1_20),
        "illiq20": _f32(illiq20),
        "max_ret_5d": _f32(max_ret_5d),
        "max_ret_20d": _f32(max_ret_20d),
        "vol_ret_corr20": _f32(vol_ret_corr20),
        "pit_bp": _f32(pit_bp),
        "pit_sp": _f32(pit_sp),
        "pit_ep": _f32(pit_ep),
        "pit_roe": _f32(pit_roe),
    }


# ---------------------------------------------------------------------------
# Causal Micro-Cap Regime Frame Builder (for Axis C Overlays)
# ---------------------------------------------------------------------------


def build_causal_micro_regime(
    store: FastMarketStore,
    pool_bot400: np.ndarray | None = None,
) -> pd.DataFrame:
    """Strictly causal daily micro-cap regime table (`pool_bot400.shift(1)` earns day T return)."""
    cal = store.cal
    if pool_bot400 is None:
        pool_bot400 = build_eligibility_and_pools(store)["bot400"]

    ac_df = pd.DataFrame(store.adj_close.astype(np.float64), index=cal, columns=store.codes)
    ret1_df = ac_df.pct_change(fill_method=None)

    p400_df = pd.DataFrame(pool_bot400, index=cal, columns=store.codes)
    p400_prev = p400_df.shift(1, fill_value=False).astype(bool)
    ew_ret = ret1_df.where(p400_prev).mean(axis=1).fillna(0.0)
    micro_ew = (1.0 + ew_ret).cumprod()

    df = pd.DataFrame(index=cal)
    df["micro_ew"] = micro_ew
    df["micro_ret_1d"] = ew_ret
    df["micro_ret_2d"] = micro_ew / micro_ew.shift(2) - 1.0
    df["micro_ret_3d"] = micro_ew / micro_ew.shift(3) - 1.0
    df["micro_ret_5d"] = micro_ew / micro_ew.shift(5) - 1.0
    df["micro_ret_10d"] = micro_ew / micro_ew.shift(10) - 1.0
    df["micro_ret_20d"] = micro_ew / micro_ew.shift(20) - 1.0
    df["micro_dd_10d"] = micro_ew / micro_ew.rolling(10, min_periods=2).max() - 1.0
    df["micro_dd_20d"] = micro_ew / micro_ew.rolling(20, min_periods=3).max() - 1.0
    df["micro_dd_60d"] = micro_ew / micro_ew.rolling(60, min_periods=5).max() - 1.0
    df["micro_bounce_5d"] = micro_ew / micro_ew.rolling(5, min_periods=2).min() - 1.0
    df["micro_bounce_10d"] = micro_ew / micro_ew.rolling(10, min_periods=2).min() - 1.0

    for w in (5, 10, 20, 40, 60, 120):
        df[f"micro_ma{w}"] = micro_ew.rolling(w, min_periods=w).mean()
    df["micro_vol10"] = ew_ret.rolling(10, min_periods=5).std() * math.sqrt(252.0)
    df["micro_vol20"] = ew_ret.rolling(20, min_periods=10).std() * math.sqrt(252.0)

    ma20_px = ac_df.rolling(20, min_periods=10).mean()
    ma60_px = ac_df.rolling(60, min_periods=30).mean()
    df["bot400_breadth_ma20"] = (ac_df > ma20_px).astype(float).where(p400_df).mean(axis=1).fillna(0.5)
    df["bot400_breadth_ma60"] = (ac_df > ma60_px).astype(float).where(p400_df).mean(axis=1).fillna(0.5)
    df["bot400_breadth_chg3"] = df["bot400_breadth_ma20"] - df["bot400_breadth_ma20"].shift(3)

    ld_df = pd.DataFrame(store.limit_down_close, index=cal, columns=store.codes)
    lu_df = pd.DataFrame(store.limit_up_close, index=cal, columns=store.codes)
    df["bot400_limdn_ratio"] = ld_df.astype(float).where(p400_df).mean(axis=1).fillna(0.0)
    df["bot400_limdn_ma3"] = df["bot400_limdn_ratio"].rolling(3, min_periods=1).mean()
    df["bot400_limdn_max10"] = df["bot400_limdn_ratio"].rolling(10, min_periods=1).max()
    df["bot400_limup_ratio"] = lu_df.astype(float).where(p400_df).mean(axis=1).fillna(0.0)

    amt_df = pd.DataFrame(store.amount_yuan.astype(np.float64), index=cal, columns=store.codes)
    tot_amt = amt_df.where(amt_df > 0).sum(axis=1).replace(0.0, np.nan)
    b400_amt = amt_df.where(p400_df & (amt_df > 0)).sum(axis=1)
    amt_share = (b400_amt / tot_amt).fillna(0.0)
    sh_mu = amt_share.rolling(60, min_periods=20).mean()
    sh_sd = amt_share.rolling(60, min_periods=20).std().replace(0.0, np.nan)
    df["bot400_amt_share"] = amt_share
    df["bot400_amt_share_z60"] = ((amt_share - sh_mu) / sh_sd).clip(-5.0, 5.0).fillna(0.0)

    # Amihud illiquidity z-score inside Bot400
    illiq_1d = ret1_df.abs() / (amt_df.where(amt_df > 0) / 1e8).clip(lower=0.05)
    illiq_med = illiq_1d.where(p400_df).median(axis=1).ffill().fillna(0.0)
    il_mu = illiq_med.rolling(60, min_periods=20).mean()
    il_sd = illiq_med.rolling(60, min_periods=20).std().replace(0.0, np.nan)
    df["bot400_illiq_z60"] = ((illiq_med - il_mu) / il_sd).clip(-5.0, 5.0).fillna(0.0)

    # CSI300 relative trend
    if "SH000300" in store.benchmarks.columns:
        csi = store.benchmarks["SH000300"].reindex(cal).ffill()
        df["csi300_ret_20d"] = csi / csi.shift(20) - 1.0
        df["csi300_vs_ma60"] = csi / csi.rolling(60, min_periods=20).mean() - 1.0
        df["micro_vs_csi300_20d"] = df["micro_ret_20d"] - df["csi300_ret_20d"]

    return df


# ---------------------------------------------------------------------------
# Exact Single-Account Multi-Sleeve RMB Integer-Lot Simulator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PortfolioSpec:
    mode: Literal["cascade", "buffer"] = "cascade"
    top_k: int = 10
    n_drop: int = 2
    hold_thresh: int = 5
    # Optional hysteresis rank-keep buffer for cascade: if > 0, never voluntarily swap an unlocked
    # holding whose cross-sectional rank among buy_elig candidates is still <= rank_keep_buffer!
    rank_keep_buffer: int = 0
    # Periodic buffer parameters (when mode == "buffer")
    hold_buffer: int = 30
    rebal_freq: int = 5
    # Optional integer-lot Equal-Weight Rebalancing Harvest (trims winners > (1+band)*slot & tops up < (1-band)*slot)
    rebal_harvest_band: float = 0.0
    rebal_harvest_freq: int = 5
    # Optional conviction sizing tilt: slot_w_i ~ (top_k - rank_slot_i + 0.5) ** conviction_power
    conviction_power: float = 0.0
    force_exit_ineligible: bool = True


@dataclass(frozen=True)
class AccountSimConfig:
    capital: float = 250_000.0
    start_date: str = IS_START
    end_date: str = OOS_END
    sc_slip_rt_bps: float = 30.0
    def_stock_slip_rt_bps: float = 10.0
    etf_slip_rt_bps: float = 10.0
    buy_comm_rate: float = 0.00011
    sell_comm_rate: float = 0.00011
    min_comm: float = 5.0  # 0.0 for 免5, 5.0 for 最低5元
    stamp_duty: float = 0.0005  # stocks only; ETFs have 0 stamp duty
    cash_yield_annual: float = 0.02
    exposure_deadband: float = 0.05
    delist_haircut: float = 0.0
    delist_tail_guard: int = 5  # deprecated; unused under strictly causal consec_halted settlement
    max_consec_halted_days: int = 45
    # Defensive sleeve mode when target_sc_exp < 1.0:
    # "none_cash" | "csi300_v3v1_lot" | "etf_lot" | "hybrid_v3v1_etf_lot"
    def_mode: Literal["none_cash", "csi300_v3v1_lot", "etf_lot", "hybrid_v3v1_etf_lot"] = "none_cash"
    def_stock_k_mode: int | Literal["dynamic_20k_slot"] = "dynamic_20k_slot"
    def_stock_hold_thresh: int = 5
    stock_exec_time: str | None = None
    etf_exec_time: str | None = None


def calc_buy_lot_qty(
    is_star: bool,
    budget: float,
    unit_raw_px: float,
    buy_comm_rate: float = 0.00011,
    min_comm: float = 0.0,
) -> tuple[int, float, float]:
    """Exact A-share integer lot buy sizing (100sh Main/ChiNext/ETF; 200+1sh STAR)."""
    if budget <= 0.0 or not (math.isfinite(unit_raw_px) and unit_raw_px > 0.0):
        return 0, 0.0, 0.0

    if is_star:
        min_notional = 200.0 * unit_raw_px
        min_fee = max(min_comm, min_notional * buy_comm_rate)
        if min_notional + min_fee > budget + 1e-9:
            return 0, 0.0, 0.0
        n_raw = int(math.floor(budget / (unit_raw_px * (1.0 + buy_comm_rate)) + 1e-12))
        if min_comm > 0.0:
            n_raw = min(n_raw, int(math.floor(max(0.0, budget - min_comm) / unit_raw_px + 1e-12)))
        while n_raw >= 200:
            notional = float(n_raw) * unit_raw_px
            fee = max(min_comm, notional * buy_comm_rate)
            if notional + fee <= budget + 1e-9:
                return n_raw, notional, fee
            n_raw -= 1
        return 0, 0.0, 0.0

    lot_notional = 100.0 * unit_raw_px
    max_lots = int(math.floor(budget / (lot_notional * (1.0 + buy_comm_rate)) + 1e-12))
    if min_comm > 0.0:
        max_lots = min(max_lots, int(math.floor(max(0.0, budget - min_comm) / lot_notional + 1e-12)))
    while max_lots > 0:
        n_raw = max_lots * 100
        notional = float(n_raw) * unit_raw_px
        fee = max(min_comm, notional * buy_comm_rate)
        if notional + fee <= budget + 1e-9:
            return n_raw, notional, fee
        max_lots -= 1
    return 0, 0.0, 0.0


def calc_sell_lot_qty(
    is_star: bool,
    desired_raw_shares: float,
    cur_raw_shares: float,
    sell_all: bool = False,
) -> float:
    if cur_raw_shares <= 1e-9:
        return 0.0
    if sell_all or desired_raw_shares >= cur_raw_shares * (1.0 - 1e-9):
        return cur_raw_shares
    if is_star:
        if cur_raw_shares < 199.5:
            return cur_raw_shares if desired_raw_shares >= cur_raw_shares * 0.5 else 0.0
        qty = float(math.floor(max(0.0, desired_raw_shares) + 1e-12))
        if qty < 200.0:
            return 0.0
        if cur_raw_shares - qty < 199.5:
            return cur_raw_shares
        return min(cur_raw_shares, qty)
    lots = int(math.floor(max(0.0, desired_raw_shares) / 100.0 + 1e-12))
    if lots <= 0:
        return 0.0
    qty = min(cur_raw_shares, float(lots * 100))
    if cur_raw_shares - qty < 99.5:
        return cur_raw_shares
    return qty


def precompute_daily_orders(score_np: np.ndarray, buy_elig_np: np.ndarray) -> list[np.ndarray]:
    """Pre-sort eligible candidates best-first once per (score, buy_elig) panel (~35ms total)."""
    n_days = score_np.shape[0]
    out: list[np.ndarray] = []
    valid_mat = buy_elig_np & np.isfinite(score_np)
    for t in range(n_days):
        cand = np.flatnonzero(valid_mat[t])
        if len(cand) > 0:
            sc = score_np[t, cand]
            out.append(cand[np.lexsort((cand, -sc))].astype(np.int32))
        else:
            out.append(np.empty(0, dtype=np.int32))
    return out


def _fast_cascade_step(
    held_idxs: list[int],
    hold_days: np.ndarray,
    scores: np.ndarray,
    buy_elig: np.ndarray,
    hold_elig: np.ndarray | None,
    codes: list[str],
    top_k: int,
    n_drop: int,
    hold_thresh: int,
    rank_keep_buffer: int = 0,
    force_exit_ineligible: bool = True,
    pre_ord: np.ndarray | None = None,
) -> tuple[list[int], list[int]]:
    """Exact match to `backtest_engine.cascade_step_decision` with C-fast numpy sorting + optional hysteresis buffer."""
    if pre_ord is not None:
        # Filter pre_ord by buy_elig in case caller masked out unaffordable lots
        ord_all = pre_ord[buy_elig[pre_ord]] if len(pre_ord) > 0 else pre_ord
    else:
        cand_all = np.flatnonzero(buy_elig & np.isfinite(scores))
        if len(cand_all) > 0:
            sc_c = scores[cand_all]
            ord_all = cand_all[np.lexsort((cand_all, -sc_c))]
        else:
            ord_all = np.empty(0, dtype=np.int64)

    held_set = set(held_idxs)
    if len(ord_all) > 0:
        if held_set:
            unheld_ranked = [int(j) for j in ord_all if int(j) not in held_set]
        else:
            unheld_ranked = [int(j) for j in ord_all]
    else:
        unheld_ranked = []

    rank_keep_set: set[int] = set()
    if rank_keep_buffer > 0 and len(ord_all) > 0:
        rank_keep_set = {int(j) for j in ord_all[:rank_keep_buffer]}

    forced_sells: list[int] = []
    held_valid: list[int] = []
    for j in held_idxs:
        is_missing = not math.isfinite(float(scores[j]))
        is_inelig = (hold_elig is not None) and (not bool(hold_elig[j]))
        if force_exit_ineligible and (is_missing or is_inelig):
            forced_sells.append(j)
        else:
            held_valid.append(j)

    unlocked_pool = [j for j in held_valid if int(hold_days[j]) >= hold_thresh]
    unlocked_worst_first = sorted(
        unlocked_pool,
        key=lambda j: (
            (0, float(scores[j]), -int(hold_days[j]), codes[j])
            if math.isfinite(float(scores[j]))
            else (-1, 0.0, -int(hold_days[j]), codes[j])
        ),
    )

    sell_list: list[int] = list(forced_sells)
    held_pool_count = len(held_valid)
    if held_pool_count > top_k:
        excess = held_pool_count - top_k
        excess_drops = unlocked_worst_first[:excess]
        sell_list.extend(excess_drops)
        unlocked_worst_first = unlocked_worst_first[excess:]
        held_pool_count -= len(excess_drops)

    # Filter out holdings protected by hysteresis rank_keep_buffer from voluntary swaps
    if rank_keep_set:
        unlocked_swappable = [j for j in unlocked_worst_first if j not in rank_keep_set]
    else:
        unlocked_swappable = unlocked_worst_first

    rem_swap_cap = max(0, n_drop - len(sell_list))
    open_slots = max(0, top_k - held_pool_count)
    if rem_swap_cap > 0 and unlocked_swappable and len(unheld_ranked) > open_slots:
        swap_cands = unheld_ranked[open_slots : open_slots + rem_swap_cap]
        max_pairs = min(rem_swap_cap, len(unlocked_swappable), len(swap_cands))
        for p_i in range(max_pairs):
            u_idx = unlocked_swappable[p_i]
            c_idx = swap_cands[p_i]
            u_sc = float(scores[u_idx]) if math.isfinite(float(scores[u_idx])) else -math.inf
            c_sc = float(scores[c_idx])
            if c_sc > u_sc:
                sell_list.append(u_idx)
            else:
                break

    return sell_list, unheld_ranked


def run_account_lot_sim(
    store: FastMarketStore,
    sc_score_np: np.ndarray,
    sc_buy_elig_np: np.ndarray,
    sc_hold_elig_np: np.ndarray,
    pspec: PortfolioSpec,
    cfg: AccountSimConfig,
    exposure_s: pd.Series | np.ndarray | None = None,
    def_stock_score_np: np.ndarray | None = None,
    etf_target_weights_np: np.ndarray | None = None,
    def_stock_share_of_def: pd.Series | np.ndarray | float = 0.0,
    sc_pre_ord: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Single-account exact RMB integer-lot simulator (T-1 close -> T Open execution).

    Shares ONE RMB `cash` balance across:
      1. Micro/Small-cap stock sleeve (`sc_shares`, Main/ChiNext 100sh, STAR 200+1sh, 5bp stamp duty).
      2. Optional CSI300 V3+V1 stock sleeve (`def_shares`, 100sh / STAR 200+1sh, 5bp stamp duty).
      3. Optional Cross-Asset ETF sleeve (`etf_shares`, 100-unit lots, 0 stamp duty, T+1 hold lock).
    """
    cal = store.cal
    codes = store.codes
    is_star = store.is_star
    n_cal = len(cal)
    n_stocks = len(codes)

    mask = (cal >= pd.Timestamp(cfg.start_date)) & (cal <= pd.Timestamp(cfg.end_date))
    dates = cal[mask]
    if len(dates) == 0:
        raise ValueError(f"No trading dates in [{cfg.start_date}, {cfg.end_date}]")
    start_i = int(cal.get_loc(dates[0]))
    end_i = int(cal.get_loc(dates[-1]))
    n_sim = end_i - start_i + 1

    if exposure_s is None:
        exp_np = np.ones(n_cal, dtype=np.float64)
    elif isinstance(exposure_s, pd.Series):
        exp_np = exposure_s.reindex(cal).fillna(1.0).clip(0.0, 1.0).to_numpy(dtype=np.float64)
    else:
        exp_np = np.clip(np.asarray(exposure_s, dtype=np.float64), 0.0, 1.0)

    if isinstance(def_stock_share_of_def, (int, float)):
        val_sh = 1.0 if cfg.def_mode == "csi300_v3v1_lot" else (float(def_stock_share_of_def) if cfg.def_mode == "hybrid_v3v1_etf_lot" else 0.0)
        def_stock_frac_np = np.full(n_cal, val_sh, dtype=np.float64)
    elif isinstance(def_stock_share_of_def, pd.Series):
        def_stock_frac_np = def_stock_share_of_def.reindex(cal).fillna(0.0).clip(0.0, 1.0).to_numpy(dtype=np.float64)
    else:
        def_stock_frac_np = np.clip(np.asarray(def_stock_share_of_def, dtype=np.float64), 0.0, 1.0)

    use_def_stock = cfg.def_mode in ("csi300_v3v1_lot", "hybrid_v3v1_etf_lot") and (def_stock_score_np is not None)
    use_etf = cfg.def_mode in ("etf_lot", "hybrid_v3v1_etf_lot") and (store.etfs is not None) and (etf_target_weights_np is not None)

    etf_st = store.etfs
    n_etfs = len(etf_st.codes) if (use_etf and etf_st is not None) else 0

    amt_np = store.amount_yuan
    adj_close_np = store.adj_close
    adj_open_np = store.adj_open
    raw_close_np = store.raw_close
    raw_open_np = store.raw_open
    lim_up_np = store.limit_up_open
    lim_dn_np = store.limit_down_open
    use_stock_m5_0935 = bool(cfg.stock_exec_time) and (store.m5_c_0935 is not None)
    use_etf_m5_0935 = bool(cfg.etf_exec_time) and (etf_st is not None) and (
        (etf_st.m5_c_0935 is not None) or (etf_st.morning_halted is not None)
    )
    etf_bond_fb_idx = etf_st.codes.index("SH511260") if (etf_st is not None and "SH511260" in etf_st.codes) else -1

    # Strictly causal consecutive-halt counter (replaces future-peeking `last_valid_idx` so truncating
    # at ANY `truncate_end_date` produces 0.000000000000 bit-for-bit identical NAV across all days 1..N!)
    consec_halted = np.zeros(n_stocks, dtype=np.int32)
    max_halt = max(1, int(cfg.max_consec_halted_days))

    sc_slip = (cfg.sc_slip_rt_bps / 10_000.0) * 0.5
    def_slip = (cfg.def_stock_slip_rt_bps / 10_000.0) * 0.5
    etf_slip = (cfg.etf_slip_rt_bps / 10_000.0) * 0.5
    daily_cash_rate = (1.0 + cfg.cash_yield_annual) ** (1.0 / 252.0) - 1.0 if cfg.cash_yield_annual > 0.0 else 0.0

    # Fixed ANCHOR_DATE calendar mask for truncation-invariant periodic buffer & rebalancing harvest
    anchor_pos = int(pd.DatetimeIndex(cal).searchsorted(ANCHOR_DATE))
    harvest_freq = max(1, pspec.rebal_harvest_freq)
    harvest_day_mask = ((np.arange(n_cal, dtype=np.int64) - anchor_pos) % harvest_freq) == 0

    # Single shared RMB cash ledger + real-share ledgers
    cash = float(cfg.capital)
    sc_shares = np.zeros(n_stocks, dtype=np.float64)
    sc_hold_days = np.zeros(n_stocks, dtype=np.int32)
    def_shares = np.zeros(n_stocks, dtype=np.float64)
    def_hold_days = np.zeros(n_stocks, dtype=np.int32)
    etf_shares = np.zeros(max(1, n_etfs), dtype=np.float64)
    etf_hold_days = np.zeros(max(1, n_etfs), dtype=np.int32)

    last_adj_close = np.full(n_stocks, np.nan, dtype=np.float64)
    last_raw_close = np.full(n_stocks, np.nan, dtype=np.float64)
    for t_pre in range(start_i):
        c_p = adj_close_np[t_pre]
        ok_c = np.isfinite(c_p) & (c_p > 0.0)
        last_adj_close[ok_c] = c_p[ok_c]
        r_p = raw_close_np[t_pre]
        ok_r = np.isfinite(r_p) & (r_p > 0.0)
        last_raw_close[ok_r] = r_p[ok_r]
        amt_pre = amt_np[t_pre]
        active_pre = np.isfinite(amt_pre) & (amt_pre > 0.0) & ok_c
        consec_halted = np.where(active_pre, 0, consec_halted + 1)

    last_etf_adj_close = np.full(max(1, n_etfs), np.nan, dtype=np.float64)
    if use_etf and etf_st is not None:
        for t_pre in range(start_i):
            ec_p = etf_st.adj_close[t_pre]
            ok_e = np.isfinite(ec_p) & (ec_p > 0.0)
            last_etf_adj_close[ok_e] = ec_p[ok_e]

    nav_arr = np.ones(n_sim, dtype=np.float64) * float(cfg.capital)
    turn_arr = np.zeros(n_sim, dtype=np.float64)
    exp_arr = np.zeros(n_sim, dtype=np.float64)
    sc_exp_arr = np.zeros(n_sim, dtype=np.float64)
    def_exp_arr = np.zeros(n_sim, dtype=np.float64)
    cash_ratio_arr = np.ones(n_sim, dtype=np.float64)
    sc_npos_arr = np.zeros(n_sim, dtype=np.int32)
    def_npos_arr = np.zeros(n_sim, dtype=np.int32)

    # Counters
    sc_buy_trades = 0
    sc_sell_trades = 0
    def_buy_trades = 0
    def_sell_trades = 0
    etf_buy_trades = 0
    etf_sell_trades = 0
    total_comm_rmb = 0.0
    total_stamp_rmb = 0.0
    total_slip_rmb = 0.0
    sc_star_skips = 0
    sc_main_skips = 0
    def_high_price_skips = 0
    lim_up_skips = 0
    lim_dn_locks = 0
    delist_closes = 0
    rebal_step = 0

    for k, t in enumerate(range(start_i, end_i + 1)):
        ao = adj_open_np[t]
        ro = raw_open_np[t]
        ac = adj_close_np[t]
        rc = raw_close_np[t]
        amt_t = amt_np[t]

        if use_stock_m5_0935 and store.m5_c_0935 is not None:
            m5_px = store.m5_c_0935[t]
            m5_am = store.m5_amt_0935[t] if store.m5_amt_0935 is not None else None
            has_m5 = np.isfinite(m5_px) & (m5_px > 0.0)
            zero_m5 = (np.isfinite(m5_am) & (m5_am <= 0.0)) if m5_am is not None else np.zeros(n_stocks, dtype=bool)
            af_t = np.where(
                np.isfinite(rc) & (rc > 0.0) & np.isfinite(ac) & (ac > 0.0),
                ac.astype(np.float64) / np.where(rc > 0.0, rc.astype(np.float64), 1.0),
                np.where(ro > 0.0, ao.astype(np.float64) / np.where(ro > 0.0, ro.astype(np.float64), 1.0), np.nan),
            )
            ro_exec = np.where(has_m5, np.round(m5_px.astype(np.float64), 2), ro.astype(np.float64))
            ao_exec = np.where(has_m5 & np.isfinite(af_t) & (af_t > 0.0), ro_exec * af_t, ao.astype(np.float64))
            ro = ro_exec
            ao = ao_exec
            valid_open = (~zero_m5) & np.isfinite(ao) & (ao > 0.0) & np.isfinite(ro) & (ro > 0.0)
        else:
            valid_open = np.isfinite(ao) & (ao > 0.0) & np.isfinite(ro) & (ro > 0.0)
        tradable = np.isfinite(amt_t) & (amt_t > 0.0) & valid_open
        can_buy = tradable & (~lim_up_np[t])
        can_sell = tradable & (~lim_dn_np[t])

        open_mark = np.where(valid_open, ao.astype(np.float64), last_adj_close)
        open_mark = np.where(np.isfinite(open_mark) & (open_mark > 0.0), open_mark, 0.0)

        if use_etf and etf_st is not None:
            e_ao = etf_st.adj_open[t].copy()
            e_ro = etf_st.raw_open[t].copy()
            e_ac = etf_st.adj_close[t]
            e_rc = etf_st.raw_close[t]
            e_amt = etf_st.amount_yuan[t]
            e_halted_am = np.zeros(n_etfs, dtype=bool)
            if use_etf_m5_0935:
                if etf_st.morning_halted is not None:
                    e_halted_am |= etf_st.morning_halted[t].astype(bool)
                if etf_st.m5_amt_0935 is not None:
                    e_m5_a = etf_st.m5_amt_0935[t]
                    e_halted_am |= np.isfinite(e_m5_a) & (e_m5_a <= 0.0)
                if etf_st.m5_c_0935 is not None:
                    e_m5_c = etf_st.m5_c_0935[t]
                    has_e_m5 = (~e_halted_am) & np.isfinite(e_m5_c) & (e_m5_c > 0.0)
                    e_af = np.where(
                        np.isfinite(e_rc) & (e_rc > 0.0) & np.isfinite(e_ac) & (e_ac > 0.0),
                        e_ac / np.where(e_rc > 0.0, e_rc, 1.0),
                        np.where(e_ro > 0.0, e_ao / np.where(e_ro > 0.0, e_ro, 1.0), np.nan),
                    )
                    e_ro_m5 = np.round(e_m5_c.astype(np.float64), 3)
                    e_ro = np.where(has_e_m5, e_ro_m5, e_ro)
                    e_ao = np.where(has_e_m5 & np.isfinite(e_af) & (e_af > 0.0), e_ro_m5 * e_af, e_ao)
            e_valid_open = (
                (~e_halted_am)
                & np.isfinite(e_amt)
                & (e_amt > 0.0)
                & np.isfinite(e_ao)
                & (e_ao > 0.0)
                & np.isfinite(e_ro)
                & (e_ro > 0.0)
            )
            e_lu = etf_st.limit_up_open[t].astype(bool) if etf_st.limit_up_open is not None else np.zeros(n_etfs, dtype=bool)
            e_ld = etf_st.limit_down_open[t].astype(bool) if etf_st.limit_down_open is not None else np.zeros(n_etfs, dtype=bool)
            e_can_buy = e_valid_open & (~e_lu)
            e_can_sell = e_valid_open & (~e_ld)
            e_open_mark = np.where(e_valid_open, e_ao, last_etf_adj_close[:n_etfs])
            e_open_mark = np.where(np.isfinite(e_open_mark) & (e_open_mark > 0.0), e_open_mark, 0.0)
        else:
            e_ao = e_ro = e_ac = e_open_mark = np.empty(0, dtype=np.float64)
            e_valid_open = e_can_buy = e_can_sell = np.empty(0, dtype=bool)

        day_buy_notl = 0.0
        day_sell_notl = 0.0
        sc_bought_today = np.zeros(n_stocks, dtype=bool)
        def_bought_today = np.zeros(n_stocks, dtype=bool)
        etf_bought_today = np.zeros(max(1, n_etfs), dtype=bool)

        # Strictly causal delisting / prolonged-halt settlement (>= max_consec_halted_days observed <= t-1)
        for j in np.flatnonzero(sc_shares > 1e-12):
            if consec_halted[j] >= max_halt and (not tradable[j]):
                gross = sc_shares[j] * open_mark[j]
                fill_g = gross * (1.0 - sc_slip) * (1.0 - cfg.delist_haircut)
                comm = max(cfg.min_comm, fill_g * cfg.sell_comm_rate) if fill_g > 0 else 0.0
                stamp = fill_g * cfg.stamp_duty if fill_g > 0 else 0.0
                cash += max(0.0, fill_g - comm - stamp)
                day_sell_notl += fill_g
                total_comm_rmb += comm
                total_stamp_rmb += stamp
                total_slip_rmb += gross * sc_slip
                sc_shares[j] = 0.0
                sc_hold_days[j] = 0
                delist_closes += 1
                sc_sell_trades += 1

        if use_def_stock:
            for j in np.flatnonzero(def_shares > 1e-12):
                if consec_halted[j] >= max_halt and (not tradable[j]):
                    gross = def_shares[j] * open_mark[j]
                    fill_g = gross * (1.0 - def_slip) * (1.0 - cfg.delist_haircut)
                    comm = max(cfg.min_comm, fill_g * cfg.sell_comm_rate) if fill_g > 0 else 0.0
                    stamp = fill_g * cfg.stamp_duty if fill_g > 0 else 0.0
                    cash += max(0.0, fill_g - comm - stamp)
                    day_sell_notl += fill_g
                    total_comm_rmb += comm
                    total_stamp_rmb += stamp
                    total_slip_rmb += gross * def_slip
                    def_shares[j] = 0.0
                    def_hold_days[j] = 0
                    delist_closes += 1
                    def_sell_trades += 1

        sc_pos_idx = np.flatnonzero(sc_shares > 1e-12)
        pre_sc_eq = float(np.sum(sc_shares[sc_pos_idx] * open_mark[sc_pos_idx])) if len(sc_pos_idx) else 0.0
        def_pos_idx = np.flatnonzero(def_shares > 1e-12) if use_def_stock else np.empty(0, dtype=np.int64)
        pre_def_eq = float(np.sum(def_shares[def_pos_idx] * open_mark[def_pos_idx])) if len(def_pos_idx) else 0.0
        etf_pos_idx = np.flatnonzero(etf_shares[:n_etfs] > 1e-12) if use_etf else np.empty(0, dtype=np.int64)
        pre_etf_eq = float(np.sum(etf_shares[etf_pos_idx] * e_open_mark[etf_pos_idx])) if len(etf_pos_idx) else 0.0
        pre_nav = cash + pre_sc_eq + pre_def_eq + pre_etf_eq

        def _sell_stock(
            sh_arr: np.ndarray,
            hd_arr: np.ndarray,
            j: int,
            qty_adj: float,
            slip: float,
            is_sc_leg: bool,
            _ao: np.ndarray = ao,
        ) -> bool:
            nonlocal cash, day_sell_notl, total_comm_rmb, total_stamp_rmb, total_slip_rmb, sc_sell_trades, def_sell_trades
            if qty_adj <= 1e-12:
                return False
            gross_mid = qty_adj * float(_ao[j])
            fill_notl = gross_mid * (1.0 - slip)
            comm = max(cfg.min_comm, fill_notl * cfg.sell_comm_rate)
            stamp = fill_notl * cfg.stamp_duty
            cash += fill_notl - comm - stamp
            sh_arr[j] -= qty_adj
            if sh_arr[j] <= 1e-12:
                sh_arr[j] = 0.0
                hd_arr[j] = 0
            day_sell_notl += fill_notl
            total_comm_rmb += comm
            total_stamp_rmb += stamp
            total_slip_rmb += gross_mid * slip
            if is_sc_leg:
                sc_sell_trades += 1
            else:
                def_sell_trades += 1
            return True

        def _buy_stock(
            sh_arr: np.ndarray,
            bought_arr: np.ndarray,
            j: int,
            budget: float,
            slip: float,
            is_sc_leg: bool,
            _ro: np.ndarray = ro,
            _ao: np.ndarray = ao,
        ) -> bool:
            nonlocal cash, day_buy_notl, total_comm_rmb, total_slip_rmb
            nonlocal sc_buy_trades, def_buy_trades, sc_star_skips, sc_main_skips, def_high_price_skips
            bud = min(budget, cash)
            if bud <= 1e-6:
                return False
            raw_p = float(_ro[j])
            adj_p = float(_ao[j])
            n_raw, notl, comm = calc_buy_lot_qty(
                is_star=bool(is_star[j]),
                budget=bud,
                unit_raw_px=raw_p * (1.0 + slip),
                buy_comm_rate=cfg.buy_comm_rate,
                min_comm=cfg.min_comm,
            )
            if n_raw <= 0:
                if is_sc_leg:
                    if is_star[j]:
                        sc_star_skips += 1
                    else:
                        sc_main_skips += 1
                else:
                    def_high_price_skips += 1
                return False
            eff_factor = adj_p / raw_p
            qty_adj = float(n_raw) / eff_factor
            cash -= notl + comm
            if sh_arr[j] <= 1e-12:
                bought_arr[j] = True
            sh_arr[j] += qty_adj
            day_buy_notl += notl
            total_comm_rmb += comm
            total_slip_rmb += float(n_raw) * raw_p * slip
            if is_sc_leg:
                sc_buy_trades += 1
            else:
                def_buy_trades += 1
            return True

        def _sell_etf(
            e_idx: int,
            qty_adj: float,
            _e_can_sell: np.ndarray = e_can_sell,
            _e_ao: np.ndarray = e_ao,
        ) -> bool:
            nonlocal cash, day_sell_notl, total_comm_rmb, total_slip_rmb, etf_sell_trades
            if qty_adj <= 1e-12 or not bool(_e_can_sell[e_idx]):
                return False
            gross_mid = qty_adj * float(_e_ao[e_idx])
            fill_notl = gross_mid * (1.0 - etf_slip)
            comm = max(cfg.min_comm, fill_notl * cfg.sell_comm_rate)
            # ETFs have 0 stamp duty in A-shares!
            cash += fill_notl - comm
            etf_shares[e_idx] -= qty_adj
            if etf_shares[e_idx] <= 1e-12:
                etf_shares[e_idx] = 0.0
                etf_hold_days[e_idx] = 0
            day_sell_notl += fill_notl
            total_comm_rmb += comm
            total_slip_rmb += gross_mid * etf_slip
            etf_sell_trades += 1
            return True

        def _buy_etf(
            e_idx: int,
            budget: float,
            _e_can_buy: np.ndarray = e_can_buy,
            _e_ro: np.ndarray = e_ro,
            _e_ao: np.ndarray = e_ao,
            _etf_bought_today: np.ndarray = etf_bought_today,
        ) -> bool:
            nonlocal cash, day_buy_notl, total_comm_rmb, total_slip_rmb, etf_buy_trades
            bud = min(budget, cash)
            if bud <= 1e-6 or not bool(_e_can_buy[e_idx]):
                return False
            raw_p = float(_e_ro[e_idx])
            adj_p = float(_e_ao[e_idx])
            n_raw, notl, comm = calc_buy_lot_qty(
                is_star=False,
                budget=bud,
                unit_raw_px=raw_p * (1.0 + etf_slip),
                buy_comm_rate=cfg.buy_comm_rate,
                min_comm=cfg.min_comm,
            )
            if n_raw <= 0:
                return False
            eff_factor = adj_p / raw_p
            qty_adj = float(n_raw) / eff_factor
            cash -= notl + comm
            if etf_shares[e_idx] <= 1e-12:
                _etf_bought_today[e_idx] = True
            etf_shares[e_idx] += qty_adj
            day_buy_notl += notl
            total_comm_rmb += comm
            total_slip_rmb += float(n_raw) * raw_p * etf_slip
            etf_buy_trades += 1
            return True

        # Strictly causal T-1 close signals -> execute at day t Open
        if t > 0 and pre_nav > 1e-6:
            target_sc_exp = float(exp_np[t - 1])
            target_def_total_exp = max(0.0, 1.0 - target_sc_exp)
            def_st_frac = float(def_stock_frac_np[t - 1]) if use_def_stock else 0.0
            if not use_etf and use_def_stock:
                def_st_frac = 1.0
            target_sc_budget = pre_nav * target_sc_exp
            target_def_stock_budget = pre_nav * target_def_total_exp * def_st_frac if use_def_stock else 0.0
            target_etf_total_budget = pre_nav * target_def_total_exp * (1.0 - def_st_frac) if use_etf else 0.0

            prev_rc = raw_close_np[t - 1]
            causal_rc = np.where(np.isfinite(prev_rc) & (prev_rc > 0.0), prev_rc.astype(np.float64), last_raw_close)

            sc_sig_prev = sc_score_np[t - 1]
            sc_elig_prev = sc_buy_elig_np[t - 1]
            sc_hold_prev = sc_hold_elig_np[t - 1]
            ord_prev = sc_pre_ord[t - 1] if sc_pre_ord is not None else None
            has_sc_sig = (len(ord_prev) > 0) if (ord_prev is not None) else bool(np.any(sc_elig_prev & np.isfinite(sc_sig_prev)))

            # ---------------- PHASE A: ALL SELLS & TRIMS FIRST ----------------
            # A1. Small-cap sells & trims
            sc_held_idxs = [int(j) for j in np.flatnonzero(sc_shares > 1e-12)]
            sc_unheld_ranked: list[int] = []
            do_sc_rebal = False

            if target_sc_exp <= 1e-6:
                for j in sc_held_idxs:
                    if sc_hold_days[j] < 1:
                        continue
                    if not can_sell[j]:
                        lim_dn_locks += 1
                        continue
                    _sell_stock(sc_shares, sc_hold_days, j, sc_shares[j], sc_slip, True)
            elif pspec.mode == "cascade":
                do_sc_rebal = has_sc_sig
                if do_sc_rebal:
                    slot_sc_est = target_sc_budget / max(pspec.top_k, 1)
                    sc_elig_eff = sc_elig_prev.copy()
                    sc_held_set = set(sc_held_idxs)
                    if ord_prev is not None:
                        ord_full = ord_prev
                    else:
                        cand_sc = np.flatnonzero(sc_elig_prev & np.isfinite(sc_sig_prev))
                        ord_full = cand_sc[np.lexsort((cand_sc, -sc_sig_prev[cand_sc]))] if len(cand_sc) > 0 else np.empty(0, dtype=np.int64)

                    if len(ord_full) > 0:
                        top_n = min(len(ord_full), pspec.top_k + pspec.n_drop + 20)
                        for j_c in ord_full[:top_n]:
                            j_ci = int(j_c)
                            if j_ci in sc_held_set:
                                continue
                            px_e = float(causal_rc[j_ci])
                            if not (math.isfinite(px_e) and px_e > 0.0):
                                continue
                            min_sh = 200.0 if is_star[j_ci] else 100.0
                            min_n = min_sh * px_e * (1.0 + sc_slip)
                            if min_n + max(cfg.min_comm, min_n * cfg.buy_comm_rate) > slot_sc_est + 1e-9:
                                sc_elig_eff[j_ci] = False

                    sc_sells, _ = _fast_cascade_step(
                        sc_held_idxs, sc_hold_days, sc_sig_prev, sc_elig_eff, sc_hold_prev, codes,
                        top_k=pspec.top_k, n_drop=pspec.n_drop, hold_thresh=pspec.hold_thresh,
                        rank_keep_buffer=pspec.rank_keep_buffer, force_exit_ineligible=pspec.force_exit_ineligible,
                        pre_ord=ord_full,
                    )
                    if len(ord_full) > 0:
                        sc_unheld_ranked = [int(j) for j in ord_full if int(j) not in sc_held_set] if sc_held_set else [int(j) for j in ord_full]
                    for j in sc_sells:
                        if sc_hold_days[j] < 1:
                            continue
                        if not can_sell[j]:
                            lim_dn_locks += 1
                            continue
                        _sell_stock(sc_shares, sc_hold_days, j, sc_shares[j], sc_slip, True)
            else:
                # Periodic Buffer mode
                do_sc_rebal = has_sc_sig and ((rebal_step % pspec.rebal_freq == 0) or (len(sc_held_idxs) == 0))
                if has_sc_sig:
                    rebal_step += 1
                if do_sc_rebal:
                    if ord_prev is not None:
                        ord_full = ord_prev
                    else:
                        cand_sc = np.flatnonzero(sc_elig_prev & np.isfinite(sc_sig_prev))
                        ord_full = cand_sc[np.lexsort((cand_sc, -sc_sig_prev[cand_sc]))] if len(cand_sc) > 0 else np.empty(0, dtype=np.int64)
                    if len(ord_full) > 0:
                        rank_map = {int(idx): r + 1 for r, idx in enumerate(ord_full)}
                        sc_held_set = set(sc_held_idxs)
                        sc_sells = [
                            j for j in sc_held_idxs
                            if (rank_map.get(j, 10**9) > pspec.hold_buffer) or (not bool(sc_hold_prev[j]))
                        ]
                        for j in sc_sells:
                            if sc_hold_days[j] < 1:
                                continue
                            if not can_sell[j]:
                                lim_dn_locks += 1
                                continue
                            _sell_stock(sc_shares, sc_hold_days, j, sc_shares[j], sc_slip, True)
                        sc_unheld_ranked = [int(idx) for idx in ord_full if int(idx) not in sc_held_set]

            # Proportional trim on small-cap sleeve if target_sc_exp stepped down
            is_harvest_day = (pspec.rebal_harvest_band > 0.0) and bool(harvest_day_mask[t - 1])
            if target_sc_exp > 1e-6:
                rem_sc = np.flatnonzero(sc_shares > 1e-12)
                cur_sc_eq = float(np.sum(sc_shares[rem_sc] * open_mark[rem_sc])) if len(rem_sc) else 0.0
                if cur_sc_eq > target_sc_budget * (1.0 + cfg.exposure_deadband) and len(rem_sc):
                    ratio = target_sc_budget / cur_sc_eq
                    for j_np in rem_sc:
                        j = int(j_np)
                        if sc_hold_days[j] < 1:
                            continue
                        if not can_sell[j]:
                            lim_dn_locks += 1
                            continue
                        eff_f = float(ao[j] / ro[j])
                        cur_raw = sc_shares[j] * eff_f
                        raw_sell = calc_sell_lot_qty(bool(is_star[j]), cur_raw * (1.0 - ratio), cur_raw, sell_all=False)
                        if raw_sell > 0.0:
                            _sell_stock(sc_shares, sc_hold_days, j, min(sc_shares[j], raw_sell / eff_f), sc_slip, True)

                # Integer-Lot Equal-Weight Rebalancing Harvest: trim overweight kept winners > (1 + band) * slot_tgt
                if is_harvest_day:
                    rem_sc_h = np.flatnonzero(sc_shares > 1e-12)
                    if len(rem_sc_h) > 0:
                        slot_tgt_h = target_sc_budget / max(pspec.top_k, len(rem_sc_h))
                        hi_thresh = slot_tgt_h * (1.0 + pspec.rebal_harvest_band)
                        for j_np in rem_sc_h:
                            j = int(j_np)
                            if sc_hold_days[j] < 1 or not can_sell[j]:
                                continue
                            cur_v = sc_shares[j] * open_mark[j]
                            if cur_v > hi_thresh:
                                eff_f = float(ao[j] / ro[j])
                                cur_raw = sc_shares[j] * eff_f
                                des_raw_sell = cur_raw * ((cur_v - slot_tgt_h) / cur_v)
                                raw_sell = calc_sell_lot_qty(bool(is_star[j]), des_raw_sell, cur_raw, sell_all=False)
                                if raw_sell > 0.0:
                                    _sell_stock(sc_shares, sc_hold_days, j, min(sc_shares[j], raw_sell / eff_f), sc_slip, True)

            # A2. Defensive CSI300 V3+V1 stock sleeve sells & trims
            def_unheld_ranked: list[int] = []
            def_k_eff = 0
            has_def_sig = False
            if use_def_stock and def_stock_score_np is not None:
                def_sig_prev = def_stock_score_np[t - 1]
                def_elig_prev = np.isfinite(def_sig_prev)
                has_def_sig = bool(np.any(def_elig_prev))
                def_held_idxs = [int(j) for j in np.flatnonzero(def_shares > 1e-12)]
                if target_def_stock_budget <= 1e-6 or not has_def_sig:
                    for j in def_held_idxs:
                        if def_hold_days[j] < 1:
                            continue
                        if not can_sell[j]:
                            lim_dn_locks += 1
                            continue
                        _sell_stock(def_shares, def_hold_days, j, def_shares[j], def_slip, False)
                else:
                    if cfg.def_stock_k_mode == "dynamic_20k_slot":
                        def_k_eff = max(3, min(10, int(target_def_stock_budget // 20_000.0)))
                    else:
                        def_k_eff = int(cfg.def_stock_k_mode)
                    def_drop_eff = max(1, def_k_eff // 5)
                    slot_def_est = target_def_stock_budget / max(def_k_eff, 1)
                    def_elig_eff = def_elig_prev.copy()
                    def_held_set = set(def_held_idxs)
                    cand_def = np.flatnonzero(def_elig_prev)
                    if len(cand_def) > 0:
                        d_vals = def_sig_prev[cand_def]
                        top_nd = min(len(cand_def), def_k_eff + def_drop_eff + 30)
                        for j_c in cand_def[np.lexsort((cand_def, -d_vals))[:top_nd]]:
                            j_ci = int(j_c)
                            if j_ci in def_held_set:
                                continue
                            px_e = float(causal_rc[j_ci])
                            if not (math.isfinite(px_e) and px_e > 0.0):
                                continue
                            min_sh = 200.0 if is_star[j_ci] else 100.0
                            min_n = min_sh * px_e * (1.0 + def_slip)
                            if min_n + max(cfg.min_comm, min_n * cfg.buy_comm_rate) > slot_def_est + 1e-9:
                                def_elig_eff[j_ci] = False

                    def_sells, _ = _fast_cascade_step(
                        def_held_idxs, def_hold_days, def_sig_prev, def_elig_eff, def_elig_prev, codes,
                        top_k=def_k_eff, n_drop=def_drop_eff, hold_thresh=cfg.def_stock_hold_thresh,
                    )
                    if len(cand_def) > 0:
                        ord_dfull = cand_def[np.lexsort((cand_def, -def_sig_prev[cand_def]))]
                        def_unheld_ranked = [int(j) for j in ord_dfull if int(j) not in def_held_set]
                    for j in def_sells:
                        if def_hold_days[j] < 1:
                            continue
                        if not can_sell[j]:
                            lim_dn_locks += 1
                            continue
                        _sell_stock(def_shares, def_hold_days, j, def_shares[j], def_slip, False)

                    rem_def = np.flatnonzero(def_shares > 1e-12)
                    cur_def_eq = float(np.sum(def_shares[rem_def] * open_mark[rem_def])) if len(rem_def) else 0.0
                    if cur_def_eq > target_def_stock_budget * (1.0 + cfg.exposure_deadband) and len(rem_def):
                        if len(rem_def) > def_k_eff:
                            rem_sorted_worst = sorted(
                                [int(j) for j in rem_def],
                                key=lambda j: (float(def_sig_prev[j]) if math.isfinite(float(def_sig_prev[j])) else -1e9, -int(def_hold_days[j])),
                            )
                            for j in rem_sorted_worst[: len(rem_def) - def_k_eff]:
                                if def_hold_days[j] >= 1 and can_sell[j]:
                                    _sell_stock(def_shares, def_hold_days, j, def_shares[j], def_slip, False)
                            rem_def = np.flatnonzero(def_shares > 1e-12)
                            cur_def_eq = float(np.sum(def_shares[rem_def] * open_mark[rem_def])) if len(rem_def) else 0.0
                        if cur_def_eq > target_def_stock_budget * (1.0 + cfg.exposure_deadband) and len(rem_def):
                            ratio_d = target_def_stock_budget / cur_def_eq
                            for j_np in rem_def:
                                j = int(j_np)
                                if def_hold_days[j] < 1 or not can_sell[j]:
                                    continue
                                eff_f = float(ao[j] / ro[j])
                                cur_raw = def_shares[j] * eff_f
                                raw_sell = calc_sell_lot_qty(bool(is_star[j]), cur_raw * (1.0 - ratio_d), cur_raw, sell_all=False)
                                if raw_sell > 0.0:
                                    _sell_stock(def_shares, def_hold_days, j, min(def_shares[j], raw_sell / eff_f), def_slip, False)

            # A3. Defensive ETF sleeve sells & trims (conservative T+1 hold_days >= 1 enforced!)
            etf_w_prev = etf_target_weights_np[t - 1] if (use_etf and etf_target_weights_np is not None) else np.zeros(0)
            if use_etf:
                for e_i in range(n_etfs):
                    if etf_shares[e_i] <= 1e-12 or etf_hold_days[e_i] < 1 or not bool(e_can_sell[e_i]):
                        continue
                    tgt_e_val = target_etf_total_budget * float(max(0.0, etf_w_prev[e_i]))
                    cur_e_val = etf_shares[e_i] * e_open_mark[e_i]
                    if tgt_e_val <= 1e-6:
                        _sell_etf(e_i, etf_shares[e_i])
                    elif cur_e_val > tgt_e_val * (1.0 + cfg.exposure_deadband):
                        eff_fe = float(e_ao[e_i] / e_ro[e_i])
                        cur_raw_e = etf_shares[e_i] * eff_fe
                        des_sell_e = cur_raw_e * (1.0 - tgt_e_val / cur_e_val)
                        raw_sell_e = calc_sell_lot_qty(False, des_sell_e, cur_raw_e, sell_all=False)
                        if raw_sell_e > 0.0:
                            _sell_etf(e_i, min(etf_shares[e_i], raw_sell_e / eff_fe))

            # ---------------- PHASE B: ALL BUYS & TOP-UPS ----------------
            # B1. Small-cap buys & top-ups
            if target_sc_exp > 1e-6 and cash > 1e-6:
                rem_sc = np.flatnonzero(sc_shares > 1e-12)
                cur_sc_eq = float(np.sum(sc_shares[rem_sc] * open_mark[rem_sc])) if len(rem_sc) else 0.0
                buy_slots_sc = max(0, pspec.top_k - len(rem_sc))
                if do_sc_rebal and buy_slots_sc > 0 and sc_unheld_ranked:
                    avail_sc = max(0.0, target_sc_budget - cur_sc_eq)
                    if avail_sc > 1e-6:
                        # Optional conviction sizing weights across slots to fill
                        if pspec.conviction_power > 0.0 and buy_slots_sc > 1:
                            slot_mults = np.array(
                                [(buy_slots_sc - s_i + 0.5) ** pspec.conviction_power for s_i in range(buy_slots_sc)],
                                dtype=np.float64,
                            )
                            slot_mults = slot_mults / np.mean(slot_mults)
                        else:
                            slot_mults = np.ones(buy_slots_sc, dtype=np.float64)

                        base_sc_slot = min(target_sc_budget / max(pspec.top_k, 1), avail_sc / buy_slots_sc)
                        if exposure_s is None:
                            base_sc_slot = min(
                                max(target_sc_budget / max(pspec.top_k, 1), min(cash, avail_sc) / buy_slots_sc),
                                cash,
                            )
                        filled = 0
                        for j in sc_unheld_ranked:
                            if filled >= buy_slots_sc:
                                break
                            if not can_buy[j]:
                                lim_up_skips += 1
                                continue
                            rem_slots = buy_slots_sc - filled
                            pos_now = np.flatnonzero(sc_shares > 1e-12)
                            cur_tmp = float(np.sum(sc_shares[pos_now] * open_mark[pos_now])) if len(pos_now) else 0.0
                            rem_add = max(0.0, target_sc_budget - cur_tmp)
                            mult = float(slot_mults[filled])
                            if exposure_s is None:
                                slot_b = min(cash, (min(cash, rem_add) / rem_slots) * mult) if rem_add > 0 else 0.0
                            else:
                                slot_b = min(base_sc_slot * mult, (rem_add / rem_slots) * mult, cash)
                            if slot_b <= 1e-6:
                                break
                            if _buy_stock(sc_shares, sc_bought_today, j, slot_b, sc_slip, True):
                                filled += 1

                # Top up existing small-cap holdings if exposure stepped up (e.g., V-bottom reentry)
                rem_sc = np.flatnonzero(sc_shares > 1e-12)
                cur_sc_eq = float(np.sum(sc_shares[rem_sc] * open_mark[rem_sc])) if len(rem_sc) else 0.0
                if (target_sc_budget - cur_sc_eq) > pre_nav * cfg.exposure_deadband and len(rem_sc) and cash > 1e-6:
                    tgt_per = target_sc_budget / len(rem_sc)
                    for j_np in rem_sc:
                        j = int(j_np)
                        if not can_buy[j]:
                            continue
                        need_v = tgt_per - sc_shares[j] * open_mark[j]
                        if need_v > 1e-6:
                            _buy_stock(sc_shares, sc_bought_today, j, min(need_v, cash), sc_slip, True)
                elif is_harvest_day and len(rem_sc) and cash > 1e-6:
                    # Integer-Lot Equal-Weight Rebalancing Harvest: top up underweight kept holdings < (1 - band) * slot_tgt
                    slot_tgt_h = target_sc_budget / max(pspec.top_k, len(rem_sc))
                    lo_thresh = slot_tgt_h * (1.0 - pspec.rebal_harvest_band)
                    under_list: list[tuple[float, int]] = []
                    for j_np in rem_sc:
                        j = int(j_np)
                        if sc_bought_today[j] or not can_buy[j]:
                            continue
                        cur_v = sc_shares[j] * open_mark[j]
                        if cur_v < lo_thresh:
                            under_list.append((slot_tgt_h - cur_v, j))
                    under_list.sort(key=lambda x: (-x[0], x[1]))
                    for need_v, j in under_list:
                        if cash <= 1e-6:
                            break
                        _buy_stock(sc_shares, sc_bought_today, j, min(need_v, cash), sc_slip, True)

            # B2. Defensive CSI300 V3+V1 stock buys & top-ups
            if use_def_stock and target_def_stock_budget > 1e-6 and has_def_sig and def_k_eff > 0 and cash > 1e-6:
                rem_def = np.flatnonzero(def_shares > 1e-12)
                cur_def_eq = float(np.sum(def_shares[rem_def] * open_mark[rem_def])) if len(rem_def) else 0.0
                buy_slots_def = max(0, def_k_eff - len(rem_def))
                if buy_slots_def > 0 and def_unheld_ranked:
                    avail_def = max(0.0, target_def_stock_budget - cur_def_eq)
                    if avail_def > 1e-6:
                        base_def_slot = min(target_def_stock_budget / max(def_k_eff, 1), avail_def / buy_slots_def)
                        filled_d = 0
                        for j in def_unheld_ranked:
                            if filled_d >= buy_slots_def:
                                break
                            if not can_buy[j]:
                                lim_up_skips += 1
                                continue
                            rem_s_d = buy_slots_def - filled_d
                            pos_d_now = np.flatnonzero(def_shares > 1e-12)
                            cur_d_tmp = float(np.sum(def_shares[pos_d_now] * open_mark[pos_d_now])) if len(pos_d_now) else 0.0
                            rem_d_add = max(0.0, target_def_stock_budget - cur_d_tmp)
                            slot_bd = min(max(base_def_slot, rem_d_add / rem_s_d), cash)
                            if slot_bd <= 1e-6:
                                break
                            if _buy_stock(def_shares, def_bought_today, j, slot_bd, def_slip, False):
                                filled_d += 1

                rem_def = np.flatnonzero(def_shares > 1e-12)
                cur_def_eq = float(np.sum(def_shares[rem_def] * open_mark[rem_def])) if len(rem_def) else 0.0
                if (target_def_stock_budget - cur_def_eq) > pre_nav * cfg.exposure_deadband and len(rem_def) and cash > 1e-6:
                    tgt_per_d = target_def_stock_budget / len(rem_def)
                    for j_np in rem_def:
                        j = int(j_np)
                        if not can_buy[j]:
                            continue
                        need_vd = tgt_per_d - def_shares[j] * open_mark[j]
                        if need_vd > 1e-6:
                            _buy_stock(def_shares, def_bought_today, j, min(need_vd, cash), def_slip, False)

            # B3. Defensive ETF buys & top-ups (reroute morning-halted/blocked risk ETF budget to SH511260 bond floor!)
            if use_etf and target_etf_total_budget > 1e-6 and cash > 1e-6:
                eff_etf_w = np.maximum(0.0, etf_w_prev.astype(np.float64)).copy()
                if etf_bond_fb_idx >= 0 and bool(e_can_buy[etf_bond_fb_idx]):
                    for e_i in range(n_etfs):
                        if e_i != etf_bond_fb_idx and eff_etf_w[e_i] > 1e-6 and not bool(e_can_buy[e_i]):
                            eff_etf_w[etf_bond_fb_idx] += eff_etf_w[e_i]
                            eff_etf_w[e_i] = 0.0
                # Order ETF buys by largest shortfall first
                shortfalls: list[tuple[float, int]] = []
                for e_i in range(n_etfs):
                    w_e = float(eff_etf_w[e_i])
                    if w_e <= 1e-6 or not bool(e_can_buy[e_i]):
                        continue
                    tgt_ev = target_etf_total_budget * w_e
                    cur_ev = etf_shares[e_i] * e_open_mark[e_i]
                    sf = tgt_ev - cur_ev
                    if sf > max(500.0, pre_nav * 0.02):
                        shortfalls.append((sf, e_i))
                shortfalls.sort(key=lambda x: (-x[0], x[1]))
                for sf_val, e_i in shortfalls:
                    if cash <= 1e-6:
                        break
                    _buy_etf(e_i, min(sf_val, cash))

        # ---------------- CLOSE-OF-DAY MTM, MMF ACCRUAL & T+1 HOLD_DAYS ----------------
        if k > 0 and daily_cash_rate > 0.0 and cash > 0.0:
            cash *= 1.0 + daily_cash_rate

        valid_c = np.isfinite(ac) & (ac > 0.0)
        last_adj_close[valid_c] = ac[valid_c]
        valid_rc = np.isfinite(rc) & (rc > 0.0)
        last_raw_close[valid_rc] = rc[valid_rc]
        close_mark = np.where(np.isfinite(last_adj_close) & (last_adj_close > 0.0), last_adj_close, 0.0)

        sc_pos = np.flatnonzero(sc_shares > 1e-12)
        sc_eq = float(np.sum(sc_shares[sc_pos] * close_mark[sc_pos])) if len(sc_pos) else 0.0
        def_pos = np.flatnonzero(def_shares > 1e-12) if use_def_stock else np.empty(0, dtype=np.int64)
        def_eq = float(np.sum(def_shares[def_pos] * close_mark[def_pos])) if len(def_pos) else 0.0

        etf_eq = 0.0
        if use_etf and etf_st is not None:
            valid_ec = np.isfinite(e_ac) & (e_ac > 0.0)
            last_etf_adj_close[:n_etfs][valid_ec] = e_ac[valid_ec]
            e_close_mark = np.where(
                np.isfinite(last_etf_adj_close[:n_etfs]) & (last_etf_adj_close[:n_etfs] > 0.0),
                last_etf_adj_close[:n_etfs],
                0.0,
            )
            e_pos = np.flatnonzero(etf_shares[:n_etfs] > 1e-12)
            etf_eq = float(np.sum(etf_shares[e_pos] * e_close_mark[e_pos])) if len(e_pos) else 0.0
            e_mask = etf_shares[:n_etfs] > 1e-12
            etf_hold_days[:n_etfs] = np.where(e_mask, np.where(etf_bought_today[:n_etfs], 1, etf_hold_days[:n_etfs] + 1), 0)

        nav = cash + sc_eq + def_eq + etf_eq

        sc_mask = sc_shares > 1e-12
        sc_hold_days = np.where(sc_mask, np.where(sc_bought_today, 1, sc_hold_days + 1), 0)
        if use_def_stock:
            def_mask = def_shares > 1e-12
            def_hold_days = np.where(def_mask, np.where(def_bought_today, 1, def_hold_days + 1), 0)
        active_day = np.isfinite(amt_t) & (amt_t > 0.0) & valid_c
        consec_halted = np.where(active_day, 0, consec_halted + 1)

        nav_arr[k] = nav
        turn_arr[k] = 0.5 * (day_buy_notl + day_sell_notl) / pre_nav if pre_nav > 1e-6 else 0.0
        sc_exp_arr[k] = sc_eq / nav if nav > 1e-6 else 0.0
        def_exp_arr[k] = (def_eq + etf_eq) / nav if nav > 1e-6 else 0.0
        exp_arr[k] = (sc_eq + def_eq + etf_eq) / nav if nav > 1e-6 else 0.0
        cash_ratio_arr[k] = cash / nav if nav > 1e-6 else 1.0
        sc_npos_arr[k] = int(len(sc_pos))
        def_npos_arr[k] = int(len(def_pos)) + (int(np.sum(etf_shares[:n_etfs] > 1e-12)) if use_etf else 0)

    nav_norm = pd.Series(nav_arr / float(cfg.capital), index=dates, name="nav")
    nav_rmb = pd.Series(nav_arr, index=dates, name="nav_rmb")
    turn_s = pd.Series(turn_arr, index=dates, name="turnover")
    exp_s = pd.Series(exp_arr, index=dates, name="exposure")
    sc_exp_s = pd.Series(sc_exp_arr, index=dates, name="sc_exposure")
    def_exp_s = pd.Series(def_exp_arr, index=dates, name="def_exposure")

    stats = {
        "capital_rmb": cfg.capital,
        "final_nav_rmb": round(float(nav_arr[-1]), 2),
        "min_comm": cfg.min_comm,
        "sc_slip_rt_bps": cfg.sc_slip_rt_bps,
        "def_mode": cfg.def_mode,
        "sc_buy_trades": sc_buy_trades,
        "sc_sell_trades": sc_sell_trades,
        "def_buy_trades": def_buy_trades,
        "def_sell_trades": def_sell_trades,
        "etf_buy_trades": etf_buy_trades,
        "etf_sell_trades": etf_sell_trades,
        "total_comm_rmb": round(total_comm_rmb, 2),
        "total_stamp_rmb": round(total_stamp_rmb, 2),
        "total_fees_rmb": round(total_comm_rmb + total_stamp_rmb, 2),
        "total_slip_rmb": round(total_slip_rmb, 2),
        "sc_star_skips": sc_star_skips,
        "sc_main_skips": sc_main_skips,
        "def_high_price_skips": def_high_price_skips,
        "lim_up_skips": lim_up_skips,
        "lim_dn_locks": lim_dn_locks,
        "delist_closes": delist_closes,
        "avg_sc_npos": round(float(np.mean(sc_npos_arr[1:])) if len(sc_npos_arr) > 1 else 0.0, 2),
        "avg_cash_pct": round(float(np.mean(cash_ratio_arr) * 100.0), 2),
    }

    return {
        "nav": nav_norm,
        "nav_rmb": nav_rmb,
        "turnover": turn_s,
        "exposure": exp_s,
        "sc_exposure": sc_exp_s,
        "def_exposure": def_exp_s,
        "stats": stats,
        "full": compute_perf_metrics(nav_norm, turn_s, exp_s, stock_exposure=sc_exp_s),
        "is": compute_perf_metrics(nav_norm, turn_s, exp_s, start=IS_START, end=IS_END, stock_exposure=sc_exp_s),
        "oos": compute_perf_metrics(nav_norm, turn_s, exp_s, start=OOS_START, end=cfg.end_date, stock_exposure=sc_exp_s),
    }


def compute_perf_metrics(
    nav: pd.Series,
    turnover: pd.Series | None = None,
    exposure: pd.Series | None = None,
    start: str | None = None,
    end: str | None = None,
    stock_exposure: pd.Series | None = None,
) -> dict[str, Any]:
    """Exact parity with `backtest_engine.compute_metrics` plus May-Jun 2026 & yearly MDD breakdown."""
    s = nav.dropna().copy()
    if start:
        s = s[s.index >= pd.Timestamp(start)]
    if end:
        s = s[s.index <= pd.Timestamp(end)]
    if len(s) < 2:
        return {"n_days": int(len(s))}

    s = s / float(s.iloc[0])
    n_days = len(s)
    daily_ret = s.pct_change().fillna(0.0)
    total_ret = float(s.iloc[-1] - 1.0)
    cagr_252 = float((1.0 + total_ret) ** (252.0 / max(n_days - 1, 1)) - 1.0) if total_ret > -1.0 else -1.0
    cal_days = max((s.index[-1] - s.index[0]).days, 1)
    cagr_cal = float((1.0 + total_ret) ** (365.25 / cal_days) - 1.0) if total_ret > -1.0 else -1.0
    vol = float(daily_ret.std() * math.sqrt(252.0))
    sharpe = float((daily_ret.mean() * 252.0) / vol) if vol > 1e-12 else 0.0
    neg_ret = daily_ret[daily_ret < 0.0]
    down_vol = float(neg_ret.std() * math.sqrt(252.0)) if len(neg_ret) > 1 else 0.0
    sortino = float((daily_ret.mean() * 252.0) / down_vol) if down_vol > 1e-12 else 0.0

    roll_max = s.cummax()
    dd = s / roll_max - 1.0
    mdd = float(dd.min())
    calmar = float(cagr_252 / abs(mdd)) if mdd < -1e-9 else 0.0

    ann_rets: dict[str, float] = {}
    ann_mdds: dict[str, float] = {}
    for yr, grp in s.groupby(s.index.year):
        if len(grp) < 5:
            continue
        prev_idx = s.index.get_loc(grp.index[0]) - 1
        base = float(s.iloc[prev_idx]) if prev_idx >= 0 else float(grp.iloc[0])
        ann_rets[str(yr)] = round(float(grp.iloc[-1] / base - 1.0) * 100.0, 2)
        g_norm = pd.concat([pd.Series([base], index=[grp.index[0] - pd.Timedelta(days=1)]), grp])
        g_dd = (g_norm / g_norm.cummax() - 1.0).min()
        ann_mdds[str(yr)] = round(float(g_dd) * 100.0, 2)

    def window_ret(d0: str, d1: str) -> float | None:
        sub = s[(s.index >= pd.Timestamp(d0)) & (s.index <= pd.Timestamp(d1))]
        if len(sub) < 2:
            return None
        prev_i = s.index.get_loc(sub.index[0]) - 1
        base = float(s.iloc[prev_i]) if prev_i >= 0 else float(sub.iloc[0])
        return round(float(sub.iloc[-1] / base - 1.0) * 100.0, 2)

    out: dict[str, Any] = {
        "total_ret_pct": round(total_ret * 100.0, 2),
        "cagr_252_pct": round(cagr_252 * 100.0, 2),
        "cagr_cal_pct": round(cagr_cal * 100.0, 2),
        "ann_vol_pct": round(vol * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "calmar": round(calmar, 2),
        "win_rate_pct": round(float((daily_ret > 0).mean()) * 100.0, 2),
        "n_days": n_days,
        "annual_returns_pct": ann_rets,
        "annual_mdd_pct": ann_mdds,
        "quake_2024_jf_pct": window_ret("2024-01-02", "2024-02-08"),
        "rebound_2024_fm_pct": window_ret("2024-02-08", "2024-03-20"),
        "apr_2024_pct": window_ret("2024-04-01", "2024-04-30"),
        "may_jun_2026_pct": window_ret("2026-05-01", "2026-06-30"),
    }
    if turnover is not None:
        t_sub = turnover.reindex(s.index).fillna(0.0)
        out["ann_turnover"] = round(float(t_sub.mean() * 252.0), 2)
    if exposure is not None:
        e_sub = exposure.reindex(s.index).fillna(0.0)
        out["avg_exposure_pct"] = round(float(e_sub.mean() * 100.0), 1)
    if stock_exposure is not None:
        se_sub = stock_exposure.reindex(s.index).fillna(0.0)
        out["avg_stock_exposure_pct"] = round(float(se_sub.mean() * 100.0), 1)
    return out
