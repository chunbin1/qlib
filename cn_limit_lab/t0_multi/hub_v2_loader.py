"""`cn_data_hub` v2 (`HubStore`) Loader for `@t0-multi` (Pillar T1 CBs, Pillar T2 ETFs, Pillar T3 Meta).

Loads Convertible Bonds (`store.load_bars("cbonds")` + `silver/bars_1d/cbonds_meta.parquet`),
Cross-Asset ETFs (`store.load_bars("etfs")`), and Market Regime (`store.load_regime()`)
exclusively from `/Users/lee/.qlib/hub_v2/` via `cn_data_hub.v2.query.HubStore`, with strict
bitemporal `as_of` truncation support (`as_of="2024-06-28"`).
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from cn_data_hub.v2.query import HubStore
from cn_limit_lab.t0_multi.run_pillar_t1_cb import (
    CbSwingConfig,
    CbWidePanels,
    build_cb_signals_and_masks,
    run_cb_buffer_lot_backtest,
)
from cn_limit_lab.t0_multi.run_pillar_t2_etf import (
    ETF_POOLS,
    EtfLotSimConfig,
    ThreeFactorParams,
    build_three_factor_target_weights,
    run_etf_lot_backtest,
)
from cn_limit_lab.t0_multi.run_pillar_t3_meta import PillarTrack, load_all_verified_pillars

END_DATE = "2026-12-14"


def hub_code_to_ths(code: str) -> str:
    """Convert canonical `HubStore` code (`SH518880` / `SZ123107`) to THS/QMT suffix (`518880.SH` / `123107.SZ`)."""
    s = str(code).strip().upper()
    if s.startswith(("SH", "SZ", "BJ")) and len(s) == 8:
        return f"{s[2:]}.{s[:2]}"
    return s


def load_etf_panels_from_hub(
    store: HubStore,
    as_of: str = END_DATE,
) -> tuple[dict[str, pd.DataFrame], dict[str, bool]]:
    """Load 13-ETF daily OHLCV, split/dividend-adjusted series, and `is_t0` flags from `store.load_bars("etfs")`."""
    df = store.load_bars("etfs", start="2019-01-02", end=as_of, as_of=as_of)
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = df["code"].map(hub_code_to_ths)
    cal = pd.DatetimeIndex(sorted(df["date"].unique()))
    codes = sorted(df["code"].unique())
    fields = [
        "raw_open",
        "raw_high",
        "raw_low",
        "raw_close",
        "adj_open",
        "adj_high",
        "adj_low",
        "adj_close",
        "amount_yuan",
        "limit_up_open",
        "limit_down_open",
    ]
    out: dict[str, pd.DataFrame] = {}
    for f in fields:
        piv = df.pivot(index="date", columns="code", values=f).reindex(index=cal, columns=codes)
        if f in ("limit_up_open", "limit_down_open"):
            out[f] = piv.where(piv.notna(), False).astype(bool)
        else:
            out[f] = piv.astype(np.float64)
    is_t0 = df.drop_duplicates("code").set_index("code")["is_t0"].astype(bool).to_dict()
    return out, is_t0


def load_cb_panels_and_meta_from_hub(
    store: HubStore,
    as_of: str = END_DATE,
) -> tuple[CbWidePanels, pd.DataFrame]:
    """Load 985-bond survivor-bias-free CB wide panels + `silver/bars_1d/cbonds_meta.parquet` from `HubStore`."""
    meta_fp = Path(store.hub_root) / "silver" / "bars_1d" / "cbonds_meta.parquet"
    cb_meta = pd.read_parquet(meta_fp)
    cb_meta["ths_code"] = cb_meta["code"].map(hub_code_to_ths)
    if as_of:
        cb_meta = cb_meta[pd.to_datetime(cb_meta["first_trade_date"]) <= pd.Timestamp(as_of)].copy()

    df = store.load_bars("cbonds", start="2019-01-02", end=as_of, as_of=as_of)
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = df["code"].map(hub_code_to_ths)
    cal = pd.DatetimeIndex(sorted(df["date"].unique()))
    codes = sorted(df["code"].unique())

    def _piv(col: str, fill_bool: bool = False) -> pd.DataFrame:
        p = df.pivot(index="date", columns="code", values=col).reindex(index=cal, columns=codes)
        if fill_bool:
            return p.where(p.notna(), False).astype(bool)
        return p.astype(np.float64)

    open_px = _piv("open")
    high_px = _piv("high")
    low_px = _piv("low")
    close_px = _piv("close")
    amount_yuan = _piv("amount_yuan")
    amt_med20 = amount_yuan.rolling(20, min_periods=3).median()
    listed_days_cb = _piv("listed_days_cb")
    days_to_maturity = _piv("days_to_maturity")
    conv_value = _piv("conv_value")
    conv_prem_pct = _piv("conv_prem_pct")
    double_low = _piv("double_low")
    pit_redeem_days30 = _piv("pit_redeem_days30")
    limit_up_open = _piv("limit_up_open", fill_bool=True)
    limit_down_open = _piv("limit_down_open", fill_bool=True)
    stock_ret_1d = _piv("stock_ret_1d")
    stock_ret_5d = _piv("stock_ret_5d")
    stock_ret_20d = _piv("stock_ret_20d")
    stock_turn_pct = _piv("stock_turn_pct")
    stock_circ_mv = _piv("stock_circ_mv")
    stock_raw_close = _piv("stock_raw_close")
    stock_is_st = _piv("stock_is_st", fill_bool=True)
    stock_limit_up_close = _piv("stock_limit_up_close", fill_bool=True)

    cb_ret_1d = close_px.pct_change(1, fill_method=None)
    cb_ret_5d = close_px.pct_change(5, fill_method=None)
    cb_ret_20d = close_px.pct_change(20, fill_method=None)

    valid_prev = (close_px.shift(1) > 0) & (amount_yuan.shift(1) > 0) & (listed_days_cb.shift(1) >= 3)
    ew_ret = cb_ret_1d.where(valid_prev).mean(axis=1).fillna(0.0)
    cb_ew_nav = (1.0 + ew_ret).cumprod()
    cb_ew_ma40 = cb_ew_nav.rolling(40, min_periods=20).mean()
    cb_ew_above_ma40 = (cb_ew_nav >= cb_ew_ma40).fillna(True)

    valid_bar = (
        np.isfinite(close_px.to_numpy())
        & (close_px.to_numpy() > 0)
        & np.isfinite(amount_yuan.to_numpy())
        & (amount_yuan.to_numpy() > 0)
    )
    n_days = len(cal)
    any_v = valid_bar.any(axis=0)
    rev_first = np.argmax(valid_bar[::-1, :], axis=0)
    lvi = np.where(any_v, n_days - 1 - rev_first, -1).astype(np.int32)

    panels = CbWidePanels(
        cal=cal,
        codes=codes,
        open_px=open_px,
        high_px=high_px,
        low_px=low_px,
        close_px=close_px,
        amount_yuan=amount_yuan,
        amt_med20=amt_med20,
        listed_days_cb=listed_days_cb,
        days_to_maturity=days_to_maturity,
        conv_value=conv_value,
        conv_prem_pct=conv_prem_pct,
        double_low=double_low,
        pit_redeem_days30=pit_redeem_days30,
        limit_up_open=limit_up_open,
        limit_down_open=limit_down_open,
        stock_ret_1d=stock_ret_1d,
        stock_ret_5d=stock_ret_5d,
        stock_ret_20d=stock_ret_20d,
        stock_turn_pct=stock_turn_pct,
        stock_circ_mv=stock_circ_mv,
        stock_raw_close=stock_raw_close,
        stock_is_st=stock_is_st,
        stock_limit_up_close=stock_limit_up_close,
        cb_ret_1d=cb_ret_1d,
        cb_ret_5d=cb_ret_5d,
        cb_ret_20d=cb_ret_20d,
        cb_ew_nav=cb_ew_nav,
        cb_ew_above_ma40=cb_ew_above_ma40,
        last_valid_idx=lvi,
    )
    return panels, cb_meta


def _bt_nav_to_ret(nav: pd.Series, cal: pd.DatetimeIndex) -> pd.Series:
    return nav.pct_change(fill_method=None).reindex(cal).fillna(0.0)


def build_hub_backed_t3_pillar_tracks(
    store: HubStore,
    t0_cache_dir: Path,
    as_of: str = END_DATE,
) -> tuple[dict[str, PillarTrack], pd.DataFrame, pd.DatetimeIndex]:
    """Build Pillar T3 meta-engine input tracks replacing T1 (`cbonds`), T2 (`etfs`), and `regime` with `HubStore`."""
    etf_panels, is_t0_map = load_etf_panels_from_hub(store, as_of=as_of)
    cal = etf_panels["adj_close"].index

    # Start from peer `@micro-limit` / `@catalyst` OOS tracks, truncated strictly to `cal <= as_of`
    tracks, _ = load_all_verified_pillars(t0_cache_dir, cal)

    # Override T2 `CoreMacro_5__K2_S40_E20_SW30_Cash` with live HubStore ETF lot simulations (25w & 50w, 1x & 2x)
    p_macro = ThreeFactorParams(
        bias_n=20,
        momentum_day=25,
        slope_n=40,
        eff_n=20,
        switch_val=0.30,
        top_k=2,
        abs_filter=True,
        bond_floor_code=None,
    )
    w_macro = build_three_factor_target_weights(
        etf_panels["adj_open"],
        etf_panels["adj_high"],
        etf_panels["adj_low"],
        etf_panels["adj_close"],
        ETF_POOLS["CoreMacro_5"],
        p_macro,
        use_cache=False,
    )
    bt_t2_25_1x = run_etf_lot_backtest(
        etf_panels, w_macro, is_t0_map, EtfLotSimConfig(capital=250_000.0, min_comm=5.0, slip_rt_bps=10.0, end_date=as_of)
    )
    r1_t2 = _bt_nav_to_ret(bt_t2_25_1x["nav"], cal)
    turn_t2 = bt_t2_25_1x["turnover"].reindex(cal).fillna(0.0)
    r2_t2 = r1_t2 - turn_t2 * 0.0010
    tracks["T2_CoreMacro5_ETF"] = PillarTrack(
        name="T2_CoreMacro5_ETF",
        asset_class="etf",
        ret_1x=r1_t2,
        ret_2x=r2_t2,
        source="hub_v2:etfs:CoreMacro_5__K2_S40_E20_SW30_Cash",
        ret_50w_mian5_1x=r1_t2,
        ret_50w_mian5_2x=r2_t2,
    )

    # Override T1 `DL_CreditClean_Val165_P138__K8_B16_R5_Full` with live HubStore 985-CB lot simulations
    cb_panels, _ = load_cb_panels_and_meta_from_hub(store, as_of=as_of)
    sc_cb, be_cb, he_cb = build_cb_signals_and_masks(cb_panels)["DL_CreditClean_Val165_P138"]
    bt_t1_25_1x = run_cb_buffer_lot_backtest(
        cb_panels, sc_cb, be_cb, he_cb, None, CbSwingConfig(capital=250_000.0, top_k=8, hold_buffer=16, rebal_freq=5, slip_rt_bps=16.0, min_comm=5.0, end_date=as_of)
    )
    r1_t1 = _bt_nav_to_ret(bt_t1_25_1x["nav"], cal)
    turn_t1 = bt_t1_25_1x["turnover"].reindex(cal).fillna(0.0)
    r2_t1 = r1_t1 - turn_t1 * 0.0016
    tracks["T1_CB_CreditClean_Val165"] = PillarTrack(
        name="T1_CB_CreditClean_Val165",
        asset_class="cb",
        ret_1x=r1_t1,
        ret_2x=r2_t1,
        source="hub_v2:cbonds:DL_CreditClean_Val165_P138__K8_B16_R5_Full",
        ret_50w_mian5_1x=r1_t1,
        ret_50w_mian5_2x=r2_t1,
    )

    hub_regime = store.load_regime(start="2019-01-02", end=as_of, as_of=as_of)
    hub_regime["date"] = pd.to_datetime(hub_regime["date"])
    hub_regime = hub_regime.set_index("date").reindex(cal)
    return tracks, hub_regime, cal
