"""Stage 6 Unified HubStore Loader & 5-Phase Anti-Noise Exact RMB Integer-Lot Engine.

Guarantees all 6 Hard A-Share Gatekeepers:
  1. Strictly Causal (`<= T` close -> `T+1` open execution; optional `14:30` extreme limit-down
     circuit breaker uses strictly `<= 14:30` info and executes at `14:30-14:55` VWAP on unlocked
     `hold_days >= 1` shares).
  2. Exact Single-Account RMB Integer Lots:
     - Main (`SH60`/`SZ00`) & ChiNext (`SZ30`): 100-share lots.
     - STAR (`SH68`): 200-share minimum + 1-share increment (causal pre-trade affordability check).
     - ETFs (`SH51xxxx`/`SZ15xxxx`): 100-unit lots, 0 stamp duty, T+1 (or T+0 for cross-border/gold/bond).
  3. Execution Physics: strict T+1 hold lock, open limit-up unbuyable, open limit-down unsellable,
     suspension locks (`amount_yuan <= 0`), delisting force-close at final valid bar.
  4. Cost Matrix: `万1.1` commission (`min5=5.0` for `25w`, `mian5=0.0` for `50w`), `5bp` stock sell
     stamp duty (`0` ETF), `1x = 30bp` / `2x = 60bp` / `micro_exec = 20bp` stock RT slippage
     (`10bp` / `20bp` ETF & liquid CSI300 RT slippage), `2%` annual cash MMF yield.
  5. 5-Phase Independent Anti-Noise Evaluation: eliminates `K=6` / periodic rebalance butterfly noise
     by averaging 5 independent start phases (`cal[start_i + 0..4]`).
  6. Supports single-sided hard veto (`veto_mask`), causal PIT industry cap (`max_per_ind`),
     equal-weight volatility harvest (`rebal_harvest_band`), and true single-account multi-sleeve
     shared-cash synthesis (`run_multi_pillar_lot_sim`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd

_QLIB_ROOT = Path(__file__).resolve().parents[2]
_MICRO_DIR = _QLIB_ROOT / "cn_limit_lab" / "micro_limit"
_CAT_DIR = _QLIB_ROOT / "cn_limit_lab" / "catalyst"
_T0_DIR = _QLIB_ROOT / "cn_limit_lab" / "t0_multi"
for _p in (_QLIB_ROOT, _MICRO_DIR, _CAT_DIR, _T0_DIR):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from cn_data_hub.v2.query import HubStore
from cn_limit_lab.micro_limit.hub_v2_loader import (
    load_fast_market_store_from_hub,
)
from cn_limit_lab.micro_limit.micro_limit_engine import (
    ANCHOR_DATE,
    CHINEXT_20PCT_DATE,
    FastMarketStore,
    build_causal_micro_regime,
    build_eligibility_and_pools,
    build_pure_panel_factors,
    calc_buy_lot_qty,
    calc_sell_lot_qty,
    precompute_daily_orders,
)

IS_START = "2020-01-02"
IS_END = "2022-12-30"
OOS_START = "2023-01-03"
OOS_END = "2026-12-24"
DEFAULT_HUB_ROOT = Path("~/.qlib/hub_v2").expanduser()
STAGE6_EXP_DIR = Path("~/.qlib/cn_opt_roadmap/stage6_experiments").expanduser()
STAGE6_AP_DIR = Path("~/.qlib/cn_opt_roadmap/stage6_alphapilot").expanduser()

STAGE6_ETFS: tuple[str, ...] = (
    "SH510300",  # CSI 300
    "SH510880",  # Dividend
    "SH511010",  # 5Y CGB
    "SH511260",  # 10Y CGB
    "SH513100",  # Nasdaq 100 (T+0)
    "SH513180",  # Hang Seng Tech (T+0)
    "SH513500",  # S&P 500 (T+0)
    "SH518880",  # Gold (T+0)
)


@dataclass
class Stage6MarketBundle:
    """Strictly read-only market, 5m microstructure, PIT, regime, and ETF bundle from HubStore."""

    store: FastMarketStore
    facs: dict[str, np.ndarray]
    pools_20m: dict[str, np.ndarray]
    regime_df: pd.DataFrame
    m5_c_1430: np.ndarray | None
    m5_vwap_1430_1455: np.ndarray | None
    bot400_limdn_1430: pd.Series | None
    etf_adj_open_df: pd.DataFrame
    etf_adj_high_df: pd.DataFrame
    etf_adj_low_df: pd.DataFrame
    etf_adj_close_df: pd.DataFrame


def scatter_panel_f32(
    df: pd.DataFrame,
    col: str,
    cal: pd.DatetimeIndex,
    codes: list[str],
    *,
    date_col: str = "date",
    code_col: str = "code",
) -> np.ndarray:
    """Fast vectorized scatter of long-format (date, code, col) -> (n_cal, n_stocks) float32."""
    n_cal, n_stocks = len(cal), len(codes)
    out = np.full((n_cal, n_stocks), np.nan, dtype=np.float32)
    if df is None or df.empty or col not in df.columns:
        return out
    cal_ns = cal.values.astype("datetime64[ns]").astype(np.int64)
    codes_np = np.asarray(codes, dtype=str)

    d_ns = pd.to_datetime(df[date_col]).dt.tz_localize(None).values.astype("datetime64[ns]").astype(np.int64)
    c_raw = df[code_col].astype(str).to_numpy(dtype=str)
    d_idx = np.searchsorted(cal_ns, d_ns)
    c_idx = np.searchsorted(codes_np, c_raw)
    valid = (
        (d_idx >= 0)
        & (d_idx < n_cal)
        & (cal_ns[np.clip(d_idx, 0, max(n_cal - 1, 0))] == d_ns)
        & (c_idx >= 0)
        & (c_idx < n_stocks)
        & (codes_np[np.clip(c_idx, 0, max(n_stocks - 1, 0))] == c_raw)
    )
    if valid.any():
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float32, copy=False)
        out[d_idx[valid], c_idx[valid]] = vals[valid]
    return np.ascontiguousarray(out)


def scatter_panel_multi_f32(
    df: pd.DataFrame,
    cols: Sequence[str],
    cal: pd.DatetimeIndex,
    codes: list[str],
    *,
    date_col: str = "date",
    code_col: str = "code",
) -> dict[str, np.ndarray]:
    """Batch scatter multiple columns using one shared index lookup."""
    n_cal, n_stocks = len(cal), len(codes)
    avail = [c for c in cols if df is not None and not df.empty and c in df.columns]
    if not avail:
        return {c: np.full((n_cal, n_stocks), np.nan, dtype=np.float32) for c in cols}
    cal_ns = cal.values.astype("datetime64[ns]").astype(np.int64)
    codes_np = np.asarray(codes, dtype=str)
    d_ns = pd.to_datetime(df[date_col]).dt.tz_localize(None).values.astype("datetime64[ns]").astype(np.int64)
    c_raw = df[code_col].astype(str).to_numpy(dtype=str)
    d_idx = np.searchsorted(cal_ns, d_ns)
    c_idx = np.searchsorted(codes_np, c_raw)
    valid = (
        (d_idx >= 0)
        & (d_idx < n_cal)
        & (cal_ns[np.clip(d_idx, 0, max(n_cal - 1, 0))] == d_ns)
        & (c_idx >= 0)
        & (c_idx < n_stocks)
        & (codes_np[np.clip(c_idx, 0, max(n_stocks - 1, 0))] == c_raw)
    )
    di = d_idx[valid]
    ci = c_idx[valid]
    out: dict[str, np.ndarray] = {}
    for c in cols:
        arr = np.full((n_cal, n_stocks), np.nan, dtype=np.float32)
        if c in avail and len(di) > 0:
            vals = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float32, copy=False)
            arr[di, ci] = vals[valid]
        out[c] = np.ascontiguousarray(arr)
    return out


def load_stage6_market_bundle(
    truncate_end_date: str | None = None,
    *,
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    end_date: str = OOS_END,
    load_silver_1430: bool = True,
) -> Stage6MarketBundle:
    """Load strictly causal market store, pure factors, Bot400 regime, ETFs, and optional 14:30 5m slice."""
    eff_end = truncate_end_date if truncate_end_date is not None else end_date
    if pd.Timestamp(eff_end) > pd.Timestamp(end_date):
        eff_end = end_date

    store = load_fast_market_store_from_hub(
        truncate_end_date=eff_end,
        hub_root=hub_root,
        legacy_end_date=eff_end,
        etf_codes=STAGE6_ETFS,
    )
    # Forward-fill ETF OHLC cleanly for any minor holiday alignment without introducing future data
    if store.etfs is not None:
        for attr in ("raw_open", "raw_close", "adj_open", "adj_close", "amount_yuan"):
            arr_df = pd.DataFrame(getattr(store.etfs, attr), index=store.cal, columns=store.etfs.codes).ffill()
            setattr(store.etfs, attr, np.ascontiguousarray(arr_df.to_numpy(dtype=np.float64)))
        store.etfs.adj_close_df = pd.DataFrame(store.etfs.adj_close, index=store.cal, columns=store.etfs.codes)

    # Also load ETF OHLC (high/low needed for CoreMacro_5 ThreeFactor efficiency/slope)
    hs = HubStore(hub_root)
    edf = hs.load_bars(
        "etfs",
        columns=["adj_open", "adj_high", "adj_low", "adj_close"],
        codes=list(STAGE6_ETFS),
        start="2019-01-02",
        end=eff_end,
        as_of=eff_end,
    )
    assert isinstance(edf, pd.DataFrame)
    edf["date"] = pd.to_datetime(edf["date"]).dt.tz_localize(None)
    etf_codes = sorted(STAGE6_ETFS)

    def _ep(col: str) -> pd.DataFrame:
        return edf.pivot(index="date", columns="code", values=col).reindex(index=store.cal, columns=etf_codes).ffill().astype(np.float64)

    facs = build_pure_panel_factors(store)
    pools_20m = build_eligibility_and_pools(store, min_listed_days=1095, min_price=2.0, min_amt_med20=2.0e7, boards="all")
    regime_df = build_causal_micro_regime(store, pool_bot400=pools_20m["bot400"])

    m5_c_1430: np.ndarray | None = None
    m5_vwap_1430_1455: np.ndarray | None = None
    bot400_limdn_1430: pd.Series | None = None
    if load_silver_1430:
        silver_5m_dir = Path(hub_root).expanduser() / "silver" / "micro_5m_daily"
        if silver_5m_dir.is_dir():
            from cn_data_hub.v2.contract import read_year_shards_dedup_pandas

            df_5m = read_year_shards_dedup_pandas(
                silver_5m_dir,
                columns=["date", "code", "m5_c_1430", "m5_vwap_1430_1455"],
                start="2019-01-01",
                end=eff_end,
            )
            if not df_5m.empty:
                mats = scatter_panel_multi_f32(df_5m, ["m5_c_1430", "m5_vwap_1430_1455"], store.cal, store.codes)
                m5_c_1430 = mats["m5_c_1430"]
                m5_vwap_1430_1455 = mats["m5_vwap_1430_1455"]
                # Strictly causal Bot400_LimDn_1430 using yesterday's pool (pools_20m["bot400"].shift(1))
                # and yesterday's raw_close + board limit_pct!
                n_cal, n_st = store.raw_close.shape
                lim_pct = np.full((n_cal, n_st), 0.10, dtype=np.float32)
                lim_pct[:, store.is_star] = 0.20
                is_chinext = np.array([c.startswith("SZ30") for c in store.codes], dtype=bool)
                cn_20_mask = np.asarray(store.cal >= CHINEXT_20PCT_DATE, dtype=bool)
                lim_pct[np.ix_(cn_20_mask, is_chinext)] = 0.20
                is_main = np.array([c.startswith(("SH60", "SZ00")) for c in store.codes], dtype=bool)
                main_st_5pct_mask = np.asarray(store.cal < pd.Timestamp("2026-07-06"), dtype=bool)
                lim_pct = np.where(store.is_st & is_main[None, :] & main_st_5pct_mask[:, None], 0.05, lim_pct)

                prev_rc = pd.DataFrame(store.raw_close).ffill().shift(1).to_numpy(dtype=np.float32)
                p400_prev = np.zeros_like(pools_20m["bot400"], dtype=bool)
                p400_prev[1:] = pools_20m["bot400"][:-1]
                valid_1430 = p400_prev & np.isfinite(m5_c_1430) & (m5_c_1430 > 0) & np.isfinite(prev_rc) & (prev_rc > 0)
                is_ld_1430 = valid_1430 & (m5_c_1430 <= prev_rc * (1.0 - lim_pct + 0.002))
                denom = np.sum(valid_1430, axis=1)
                ratio = np.where(denom >= 50, np.sum(is_ld_1430, axis=1) / np.maximum(denom, 1), 0.0)
                bot400_limdn_1430 = pd.Series(ratio, index=store.cal, dtype=np.float64)

    return Stage6MarketBundle(
        store=store,
        facs=facs,
        pools_20m=pools_20m,
        regime_df=regime_df,
        m5_c_1430=m5_c_1430,
        m5_vwap_1430_1455=m5_vwap_1430_1455,
        bot400_limdn_1430=bot400_limdn_1430,
        etf_adj_open_df=_ep("adj_open"),
        etf_adj_high_df=_ep("adj_high"),
        etf_adj_low_df=_ep("adj_low"),
        etf_adj_close_df=_ep("adj_close"),
    )


# ---------------------------------------------------------------------------
# Stage 6 Enhanced Exact Single-Account RMB Integer-Lot Simulator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Stage6PortfolioSpec:
    mode: Literal["buffer", "cascade"] = "buffer"
    top_k: int = 6
    hold_buffer: int = 18
    rebal_freq: int = 5
    n_drop: int = 2
    hold_thresh: int = 5
    rank_keep_buffer: int = 0
    rebal_harvest_band: float = 0.20
    rebal_harvest_freq: int = 5
    max_per_ind: int = 0  # 0 = unlimited; 1 = zero duplicate SW/PIT industry; 2 = max 2 per industry
    force_exit_ineligible: bool = True
    force_exit_vetoed: bool = True  # single-sided veto forces exit on rebalance if unlocked


@dataclass(frozen=True)
class Stage6SimConfig:
    capital: float = 250_000.0
    start_date: str = IS_START
    end_date: str = OOS_END
    stock_slip_rt_bps: float = 30.0
    etf_slip_rt_bps: float = 10.0
    buy_comm_rate: float = 0.00011
    sell_comm_rate: float = 0.00011
    min_comm: float = 5.0  # 5.0 for 25w min5; 0.0 for 50w mian5
    stamp_duty: float = 0.0005  # 5bp stock sell only; 0 ETF
    cash_yield_annual: float = 0.02
    exposure_deadband: float = 0.05
    delist_haircut: float = 0.0
    delist_tail_guard: int = 5  # deprecated; unused under strictly causal consec_halted settlement
    max_consec_halted_days: int = 45
    def_mode: Literal["none_cash", "etf_lot"] = "etf_lot"
    phase_offset: int = 0  # 0..4 phase offset for periodic buffer & harvest


def run_stage6_lot_sim(
    store: FastMarketStore,
    sc_score_np: np.ndarray,
    sc_buy_elig_np: np.ndarray,
    sc_hold_elig_np: np.ndarray,
    pspec: Stage6PortfolioSpec,
    cfg: Stage6SimConfig,
    *,
    exposure_s: pd.Series | np.ndarray | None = None,
    etf_target_weights_np: np.ndarray | None = None,
    veto_mask_np: np.ndarray | None = None,
    circuit_breaker_1430_np: np.ndarray | None = None,
    m5_c_1430_np: np.ndarray | None = None,
    lim_dn_1430_np: np.ndarray | None = None,
    m5_vwap_1430_1455_np: np.ndarray | None = None,
    sc_pre_ord: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Exact single-account RMB integer-lot simulator with industry cap, hard veto & 14:30 fuse."""
    cal = store.cal
    codes = store.codes
    is_star = store.is_star
    ind_map = store.industry_map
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

    use_etf = (cfg.def_mode == "etf_lot") and (store.etfs is not None) and (etf_target_weights_np is not None)
    etf_st = store.etfs
    n_etfs = len(etf_st.codes) if (use_etf and etf_st is not None) else 0

    amt_np = store.amount_yuan
    adj_close_np = store.adj_close
    adj_open_np = store.adj_open
    raw_close_np = store.raw_close
    raw_open_np = store.raw_open
    lim_up_np = store.limit_up_open
    lim_dn_np = store.limit_down_open
    is_st_np = store.is_st
    is_chinext = np.array([c.startswith("SZ30") for c in codes], dtype=bool)
    is_main_board = np.array([c.startswith(("SH60", "SZ00")) for c in codes], dtype=bool)
    cal_ge_chinext20 = np.asarray(cal >= CHINEXT_20PCT_DATE, dtype=bool)
    cal_lt_main_st_reform = np.asarray(cal < pd.Timestamp("2026-07-06"), dtype=bool)

    consec_halted = np.zeros(n_stocks, dtype=np.int32)
    max_halt = max(1, int(cfg.max_consec_halted_days))

    sc_slip = (cfg.stock_slip_rt_bps / 10_000.0) * 0.5
    etf_slip = (cfg.etf_slip_rt_bps / 10_000.0) * 0.5
    daily_cash_rate = (1.0 + cfg.cash_yield_annual) ** (1.0 / 252.0) - 1.0 if cfg.cash_yield_annual > 0.0 else 0.0

    anchor_pos = int(pd.DatetimeIndex(cal).searchsorted(ANCHOR_DATE))
    harvest_freq = max(1, pspec.rebal_harvest_freq)
    harvest_day_mask = ((np.arange(n_cal, dtype=np.int64) - anchor_pos - int(cfg.phase_offset)) % harvest_freq) == 0

    cash = float(cfg.capital)
    sc_shares = np.zeros(n_stocks, dtype=np.float64)
    sc_hold_days = np.zeros(n_stocks, dtype=np.int32)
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
    sc_exp_arr = np.zeros(n_sim, dtype=np.float64)
    def_exp_arr = np.zeros(n_sim, dtype=np.float64)
    npos_arr = np.zeros(n_sim, dtype=np.int32)

    sc_buy_trades = 0
    sc_sell_trades = 0
    etf_buy_trades = 0
    etf_sell_trades = 0
    total_comm_rmb = 0.0
    total_stamp_rmb = 0.0
    total_slip_rmb = 0.0
    lim_up_skips = 0
    lim_dn_locks = 0
    star_lot_skips = 0
    ind_cap_skips = 0
    veto_skips = 0
    cb_1430_triggers = 0
    delist_closes = 0
    rebal_step = 0

    def _ind_of(t_sig: int, j: int) -> int:
        if ind_map is None:
            return -1
        v = float(ind_map[t_sig, j])
        return int(v) if math.isfinite(v) and v >= 0.0 else -1

    for k, t in enumerate(range(start_i, end_i + 1)):
        ao = adj_open_np[t]
        ro = raw_open_np[t]
        ac = adj_close_np[t]
        rc = raw_close_np[t]
        amt_t = amt_np[t]

        valid_open = np.isfinite(ao) & (ao > 0.0) & np.isfinite(ro) & (ro > 0.0)
        tradable = np.isfinite(amt_t) & (amt_t > 0.0) & valid_open
        can_buy = tradable & (~lim_up_np[t])
        can_sell = tradable & (~lim_dn_np[t])

        open_mark = np.where(valid_open, ao.astype(np.float64), last_adj_close)
        open_mark = np.where(np.isfinite(open_mark) & (open_mark > 0.0), open_mark, 0.0)

        if use_etf and etf_st is not None:
            e_ao = etf_st.adj_open[t]
            e_ro = etf_st.raw_open[t]
            e_ac = etf_st.adj_close[t]
            e_valid_open = np.isfinite(e_ao) & (e_ao > 0.0) & np.isfinite(e_ro) & (e_ro > 0.0)
            e_open_mark = np.where(e_valid_open, e_ao, last_etf_adj_close)
            e_open_mark = np.where(np.isfinite(e_open_mark) & (e_open_mark > 0.0), e_open_mark, 0.0)
        else:
            e_ao = e_ro = e_ac = e_open_mark = np.empty(0, dtype=np.float64)
            e_valid_open = np.empty(0, dtype=bool)

        day_buy_notl = 0.0
        day_sell_notl = 0.0
        sc_bought_today = np.zeros(n_stocks, dtype=bool)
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

        sc_pos_idx = np.flatnonzero(sc_shares > 1e-12)
        pre_sc_eq = float(np.sum(sc_shares[sc_pos_idx] * open_mark[sc_pos_idx])) if len(sc_pos_idx) else 0.0
        etf_pos_idx = np.flatnonzero(etf_shares[:n_etfs] > 1e-12) if use_etf else np.empty(0, dtype=np.int64)
        pre_etf_eq = float(np.sum(etf_shares[etf_pos_idx] * e_open_mark[etf_pos_idx])) if len(etf_pos_idx) else 0.0
        pre_nav = cash + pre_sc_eq + pre_etf_eq

        def _sell_stock_at_px(j: int, qty_adj: float, exec_adj_px: float, slip_side: float) -> bool:
            nonlocal cash, day_sell_notl, total_comm_rmb, total_stamp_rmb, total_slip_rmb, sc_sell_trades
            if qty_adj <= 1e-12 or not (math.isfinite(exec_adj_px) and exec_adj_px > 0.0):
                return False
            gross_mid = qty_adj * exec_adj_px
            fill_notl = gross_mid * (1.0 - slip_side)
            comm = max(cfg.min_comm, fill_notl * cfg.sell_comm_rate)
            stamp = fill_notl * cfg.stamp_duty
            cash += fill_notl - comm - stamp
            sc_shares[j] -= qty_adj
            if sc_shares[j] <= 1e-12:
                sc_shares[j] = 0.0
                sc_hold_days[j] = 0
            day_sell_notl += fill_notl
            total_comm_rmb += comm
            total_stamp_rmb += stamp
            total_slip_rmb += gross_mid * slip_side
            sc_sell_trades += 1
            return True

        def _buy_stock(
            j: int,
            budget: float,
            _ro: np.ndarray = ro,
            _ao: np.ndarray = ao,
            _sc_bought_today: np.ndarray = sc_bought_today,
        ) -> bool:
            nonlocal cash, day_buy_notl, total_comm_rmb, total_slip_rmb, sc_buy_trades, star_lot_skips
            bud = min(budget, cash)
            if bud <= 1e-6:
                return False
            raw_p = float(_ro[j])
            adj_p = float(_ao[j])
            n_raw, notl, comm = calc_buy_lot_qty(
                is_star=bool(is_star[j]),
                budget=bud,
                unit_raw_px=raw_p * (1.0 + sc_slip),
                buy_comm_rate=cfg.buy_comm_rate,
                min_comm=cfg.min_comm,
            )
            if n_raw <= 0:
                if is_star[j]:
                    star_lot_skips += 1
                return False
            eff_factor = adj_p / raw_p
            qty_adj = float(n_raw) / eff_factor
            cash -= notl + comm
            if sc_shares[j] <= 1e-12:
                _sc_bought_today[j] = True
            sc_shares[j] += qty_adj
            day_buy_notl += notl
            total_comm_rmb += comm
            total_slip_rmb += float(n_raw) * raw_p * sc_slip
            sc_buy_trades += 1
            return True

        def _sell_etf(
            e_idx: int,
            qty_adj: float,
            _e_valid_open: np.ndarray = e_valid_open,
            _e_ao: np.ndarray = e_ao,
        ) -> bool:
            nonlocal cash, day_sell_notl, total_comm_rmb, total_slip_rmb, etf_sell_trades
            if qty_adj <= 1e-12 or not bool(_e_valid_open[e_idx]):
                return False
            gross_mid = qty_adj * float(_e_ao[e_idx])
            fill_notl = gross_mid * (1.0 - etf_slip)
            comm = max(cfg.min_comm, fill_notl * cfg.sell_comm_rate)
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
            _e_valid_open: np.ndarray = e_valid_open,
            _e_ro: np.ndarray = e_ro,
            _e_ao: np.ndarray = e_ao,
            _etf_bought_today: np.ndarray = etf_bought_today,
        ) -> bool:
            nonlocal cash, day_buy_notl, total_comm_rmb, total_slip_rmb, etf_buy_trades
            bud = min(budget, cash)
            if bud <= 1e-6 or not bool(_e_valid_open[e_idx]):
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
            target_etf_total_budget = pre_nav * max(0.0, 1.0 - target_sc_exp) if use_etf else 0.0
            target_sc_budget = pre_nav * target_sc_exp

            sc_sig_prev = sc_score_np[t - 1]
            sc_elig_prev = sc_buy_elig_np[t - 1]
            sc_hold_prev = sc_hold_elig_np[t - 1]
            veto_prev = veto_mask_np[t - 1] if veto_mask_np is not None else None
            if veto_prev is not None:
                sc_elig_eff = sc_elig_prev & (~veto_prev)
            else:
                sc_elig_eff = sc_elig_prev

            ord_prev = sc_pre_ord[t - 1] if sc_pre_ord is not None else None
            if ord_prev is not None:
                ord_full = ord_prev[sc_elig_eff[ord_prev]] if (veto_prev is not None and len(ord_prev) > 0) else ord_prev
            else:
                cand_sc = np.flatnonzero(sc_elig_eff & np.isfinite(sc_sig_prev))
                ord_full = cand_sc[np.lexsort((cand_sc, -sc_sig_prev[cand_sc]))] if len(cand_sc) > 0 else np.empty(0, dtype=np.int64)
            has_sc_sig = len(ord_full) > 0

            # PHASE A: SELLS & TRIMS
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
                    _sell_stock_at_px(j, sc_shares[j], float(ao[j]), sc_slip)
            elif pspec.mode == "buffer":
                do_sc_rebal = has_sc_sig and ((rebal_step % max(1, pspec.rebal_freq) == 0) or (len(sc_held_idxs) == 0))
                if has_sc_sig:
                    rebal_step += 1
                if do_sc_rebal:
                    rank_map = {int(idx): r + 1 for r, idx in enumerate(ord_full)}
                    sc_held_set = set(sc_held_idxs)
                    for j in sc_held_idxs:
                        is_vetoed = bool(veto_prev[j]) if (veto_prev is not None and pspec.force_exit_vetoed) else False
                        need_sell = (
                            (rank_map.get(j, 10**9) > pspec.hold_buffer)
                            or (pspec.force_exit_ineligible and not bool(sc_hold_prev[j]))
                            or is_vetoed
                        )
                        if need_sell:
                            if sc_hold_days[j] < 1:
                                continue
                            if not can_sell[j]:
                                lim_dn_locks += 1
                                continue
                            _sell_stock_at_px(j, sc_shares[j], float(ao[j]), sc_slip)
                    sc_unheld_ranked = [int(idx) for idx in ord_full if int(idx) not in sc_held_set]
            else:
                # Cascade mode (for CSI300 V3/V4 or R1)
                do_sc_rebal = has_sc_sig
                if do_sc_rebal:
                    rank_keep_set = {int(j) for j in ord_full[: pspec.rank_keep_buffer]} if pspec.rank_keep_buffer > 0 else set()
                    sc_held_set = set(sc_held_idxs)
                    forced: list[int] = []
                    valid_h: list[int] = []
                    for j in sc_held_idxs:
                        is_v = bool(veto_prev[j]) if (veto_prev is not None and pspec.force_exit_vetoed) else False
                        if (pspec.force_exit_ineligible and (not math.isfinite(float(sc_sig_prev[j])) or not bool(sc_hold_prev[j]))) or is_v:
                            forced.append(j)
                        else:
                            valid_h.append(j)
                    unlk = [j for j in valid_h if int(sc_hold_days[j]) >= pspec.hold_thresh]
                    unlk.sort(key=lambda j: (float(sc_sig_prev[j]) if math.isfinite(float(sc_sig_prev[j])) else -1e9, -int(sc_hold_days[j]), j))
                    sell_l = list(forced)
                    h_cnt = len(valid_h)
                    if h_cnt > pspec.top_k:
                        ex = h_cnt - pspec.top_k
                        sell_l.extend(unlk[:ex])
                        unlk = unlk[ex:]
                        h_cnt -= ex
                    swappable = [j for j in unlk if j not in rank_keep_set] if rank_keep_set else unlk
                    unheld_all = [int(j) for j in ord_full if int(j) not in sc_held_set]
                    rem_cap = max(0, pspec.n_drop - len(sell_l))
                    open_sl = max(0, pspec.top_k - h_cnt)
                    if rem_cap > 0 and swappable and len(unheld_all) > open_sl:
                        cands = unheld_all[open_sl : open_sl + rem_cap]
                        for u_j, c_j in zip(swappable, cands):
                            if float(sc_sig_prev[c_j]) > (float(sc_sig_prev[u_j]) if math.isfinite(float(sc_sig_prev[u_j])) else -1e9):
                                sell_l.append(u_j)
                            else:
                                break
                    for j in sell_l:
                        if sc_hold_days[j] < 1:
                            continue
                        if not can_sell[j]:
                            lim_dn_locks += 1
                            continue
                        _sell_stock_at_px(j, sc_shares[j], float(ao[j]), sc_slip)
                    sc_unheld_ranked = unheld_all

            # Proportional exposure trim & Equal-weight harvest trim
            is_harvest_day = (pspec.rebal_harvest_band > 0.0) and bool(harvest_day_mask[t - 1])
            if target_sc_exp > 1e-6:
                rem_sc = np.flatnonzero(sc_shares > 1e-12)
                cur_sc_eq = float(np.sum(sc_shares[rem_sc] * open_mark[rem_sc])) if len(rem_sc) else 0.0
                if cur_sc_eq > target_sc_budget * (1.0 + cfg.exposure_deadband) and len(rem_sc):
                    ratio = target_sc_budget / cur_sc_eq
                    for j_np in rem_sc:
                        j = int(j_np)
                        if sc_hold_days[j] < 1 or not can_sell[j]:
                            continue
                        eff_f = float(ao[j] / ro[j])
                        cur_raw = sc_shares[j] * eff_f
                        raw_sell = calc_sell_lot_qty(bool(is_star[j]), cur_raw * (1.0 - ratio), cur_raw, sell_all=False)
                        if raw_sell > 0.0:
                            _sell_stock_at_px(j, min(sc_shares[j], raw_sell / eff_f), float(ao[j]), sc_slip)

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
                                    _sell_stock_at_px(j, min(sc_shares[j], raw_sell / eff_f), float(ao[j]), sc_slip)

            # Defensive ETF sells & trims
            etf_w_prev = etf_target_weights_np[t - 1] if (use_etf and etf_target_weights_np is not None) else np.zeros(0)
            if use_etf:
                for e_i in range(n_etfs):
                    if etf_shares[e_i] <= 1e-12 or etf_hold_days[e_i] < 1 or not bool(e_valid_open[e_i]):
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

            # PHASE B: BUYS & TOP-UPS
            if target_sc_exp > 1e-6 and cash > 1e-6:
                rem_sc = np.flatnonzero(sc_shares > 1e-12)
                cur_sc_eq = float(np.sum(sc_shares[rem_sc] * open_mark[rem_sc])) if len(rem_sc) else 0.0
                buy_slots_sc = max(0, pspec.top_k - len(rem_sc))
                if do_sc_rebal and buy_slots_sc > 0 and sc_unheld_ranked:
                    avail_sc = max(0.0, target_sc_budget - cur_sc_eq)
                    if avail_sc > 1e-6:
                        ind_counts: dict[int, int] = {}
                        if pspec.max_per_ind > 0:
                            for j_h in rem_sc:
                                iid = _ind_of(t - 1, int(j_h))
                                if iid >= 0:
                                    ind_counts[iid] = ind_counts.get(iid, 0) + 1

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
                            if veto_prev is not None and bool(veto_prev[j]):
                                veto_skips += 1
                                continue
                            if not can_buy[j]:
                                lim_up_skips += 1
                                continue
                            if pspec.max_per_ind > 0:
                                iid = _ind_of(t - 1, j)
                                if iid >= 0 and ind_counts.get(iid, 0) >= pspec.max_per_ind:
                                    ind_cap_skips += 1
                                    continue
                            rem_slots = buy_slots_sc - filled
                            pos_now = np.flatnonzero(sc_shares > 1e-12)
                            cur_tmp = float(np.sum(sc_shares[pos_now] * open_mark[pos_now])) if len(pos_now) else 0.0
                            rem_add = max(0.0, target_sc_budget - cur_tmp)
                            if exposure_s is None:
                                slot_b = min(cash, min(cash, rem_add) / rem_slots) if rem_add > 0 else 0.0
                            else:
                                slot_b = min(base_sc_slot, rem_add / rem_slots, cash)
                            if slot_b <= 1e-6:
                                break
                            if _buy_stock(j, slot_b):
                                filled += 1
                                if pspec.max_per_ind > 0:
                                    iid = _ind_of(t - 1, j)
                                    if iid >= 0:
                                        ind_counts[iid] = ind_counts.get(iid, 0) + 1

                # Top up existing holdings on exposure step-up or harvest day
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
                            _buy_stock(j, min(need_v, cash))
                elif is_harvest_day and len(rem_sc) and cash > 1e-6:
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
                        _buy_stock(j, min(need_v, cash))

            # Defensive ETF buys
            if use_etf and target_etf_total_budget > 1e-6 and cash > 1e-6:
                shortfalls: list[tuple[float, int]] = []
                for e_i in range(n_etfs):
                    w_e = float(max(0.0, etf_w_prev[e_i]))
                    if w_e <= 1e-6 or not bool(e_valid_open[e_i]):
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

        # OPTIONAL STRICTLY CAUSAL 14:30 EXTREME LIMIT-DOWN TAIL FUSE (exits unlocked T+1 holdings at 14:30-14:55 VWAP)
        # Strictly forbids peeking 15:00 `limit_down_close`; checks 14:30 intraday limit-down (`lim_dn_1430_np` or
        # `m5_c_1430_np`, falling back to `m5_vwap_1430_1455_np` vs causal ex-right previous close limit price).
        if circuit_breaker_1430_np is not None and bool(circuit_breaker_1430_np[t]):
            held_now = np.flatnonzero(sc_shares > 1e-12)
            exited_any = False
            for j_np in held_now:
                j = int(j_np)
                if sc_hold_days[j] < 1 or sc_bought_today[j]:
                    continue
                if not bool(tradable[j]):
                    lim_dn_locks += 1
                    continue
                raw_o_j = float(ro[j])
                adj_o_j = float(ao[j])
                if not (math.isfinite(raw_o_j) and raw_o_j > 0.0 and math.isfinite(adj_o_j) and adj_o_j > 0.0):
                    continue
                adj_factor_t = adj_o_j / raw_o_j

                # Board limit percentage at day t (Main Board ST: 5% strictly before 2026-07-06, 10% on/after)
                if bool(is_star[j]) or (bool(is_chinext[j]) and bool(cal_ge_chinext20[t])):
                    lim_pct_j = 0.20
                elif bool(is_main_board[j]) and bool(is_st_np[t, j]) and bool(cal_lt_main_st_reform[t]):
                    lim_pct_j = 0.05
                else:
                    lim_pct_j = 0.10

                prev_rc_j = float(last_raw_close[j])
                prev_ac_j = float(last_adj_close[j])
                ref_prev_raw = prev_rc_j
                if math.isfinite(prev_rc_j) and prev_rc_j > 0.0 and math.isfinite(prev_ac_j) and prev_ac_j > 0.0:
                    prev_af = prev_ac_j / prev_rc_j
                    if prev_af > 0.0 and abs(adj_factor_t / prev_af - 1.0) >= 0.005:
                        ref_prev_raw = prev_ac_j / adj_factor_t
                lim_dn_px_j = ref_prev_raw * (1.0 - lim_pct_j + 0.002) if (math.isfinite(ref_prev_raw) and ref_prev_raw > 0.0) else -1.0

                if m5_vwap_1430_1455_np is None:
                    continue
                raw_vwap_pm = float(m5_vwap_1430_1455_np[t, j])
                if not (math.isfinite(raw_vwap_pm) and raw_vwap_pm > 0.0):
                    continue

                if lim_dn_1430_np is not None:
                    is_ld_1430 = bool(lim_dn_1430_np[t, j])
                elif m5_c_1430_np is not None and math.isfinite(float(m5_c_1430_np[t, j])) and float(m5_c_1430_np[t, j]) > 0.0:
                    is_ld_1430 = bool(lim_dn_px_j > 0.0 and float(m5_c_1430_np[t, j]) <= lim_dn_px_j)
                else:
                    is_ld_1430 = bool(lim_dn_px_j > 0.0 and raw_vwap_pm <= lim_dn_px_j)

                if is_ld_1430:
                    lim_dn_locks += 1
                    continue

                exec_adj_pm = raw_vwap_pm * adj_factor_t
                if _sell_stock_at_px(j, sc_shares[j], exec_adj_pm, sc_slip):
                    exited_any = True
            if exited_any:
                cb_1430_triggers += 1

        # CLOSE-OF-DAY MTM, MMF ACCRUAL & T+1 HOLD_DAYS
        if k > 0 and daily_cash_rate > 0.0 and cash > 0.0:
            cash *= 1.0 + daily_cash_rate

        valid_c = np.isfinite(ac) & (ac > 0.0)
        last_adj_close[valid_c] = ac[valid_c]
        valid_rc = np.isfinite(rc) & (rc > 0.0)
        last_raw_close[valid_rc] = rc[valid_rc]
        close_mark = np.where(np.isfinite(last_adj_close) & (last_adj_close > 0.0), last_adj_close, 0.0)

        sc_pos = np.flatnonzero(sc_shares > 1e-12)
        sc_eq = float(np.sum(sc_shares[sc_pos] * close_mark[sc_pos])) if len(sc_pos) else 0.0

        etf_eq = 0.0
        if use_etf and etf_st is not None:
            e_vc = np.isfinite(e_ac) & (e_ac > 0.0)
            last_etf_adj_close[e_vc] = e_ac[e_vc]
            e_cm = np.where(np.isfinite(last_etf_adj_close) & (last_etf_adj_close > 0.0), last_etf_adj_close, 0.0)
            epos = np.flatnonzero(etf_shares[:n_etfs] > 1e-12)
            etf_eq = float(np.sum(etf_shares[epos] * e_cm[epos])) if len(epos) else 0.0

        nav_t = cash + sc_eq + etf_eq
        nav_arr[k] = nav_t
        turn_arr[k] = 0.5 * (day_buy_notl + day_sell_notl) / max(pre_nav, 1.0)
        sc_exp_arr[k] = sc_eq / max(nav_t, 1.0)
        def_exp_arr[k] = etf_eq / max(nav_t, 1.0)
        npos_arr[k] = len(sc_pos)

        sc_hold_days[sc_shares > 1e-12] += 1
        sc_hold_days[sc_shares <= 1e-12] = 0
        if use_etf:
            etf_hold_days[:n_etfs][etf_shares[:n_etfs] > 1e-12] += 1
            etf_hold_days[:n_etfs][etf_shares[:n_etfs] <= 1e-12] = 0
        active_day = np.isfinite(amt_t) & (amt_t > 0.0) & valid_c
        consec_halted = np.where(active_day, 0, consec_halted + 1)

    nav_s = pd.Series(nav_arr, index=dates, name="nav")
    turn_s = pd.Series(turn_arr, index=dates, name="turnover")
    sc_exp_s = pd.Series(sc_exp_arr, index=dates, name="sc_exposure")
    def_exp_s = pd.Series(def_exp_arr, index=dates, name="def_exposure")
    npos_s = pd.Series(npos_arr, index=dates, name="npos")
    return {
        "nav": nav_s,
        "ret": nav_s.pct_change().fillna(0.0),
        "turnover": turn_s,
        "sc_exposure": sc_exp_s,
        "def_exposure": def_exp_s,
        "npos": npos_s,
        "metrics": compute_nav_metrics(nav_s, turn_s),
        "stats": {
            "sc_buy_trades": sc_buy_trades,
            "sc_sell_trades": sc_sell_trades,
            "etf_buy_trades": etf_buy_trades,
            "etf_sell_trades": etf_sell_trades,
            "total_comm_rmb": round(total_comm_rmb, 2),
            "total_stamp_rmb": round(total_stamp_rmb, 2),
            "total_slip_rmb": round(total_slip_rmb, 2),
            "lim_up_skips": lim_up_skips,
            "lim_dn_locks": lim_dn_locks,
            "star_lot_skips": star_lot_skips,
            "ind_cap_skips": ind_cap_skips,
            "veto_skips": veto_skips,
            "cb_1430_triggers": cb_1430_triggers,
            "delist_closes": delist_closes,
            "final_nav_rmb": round(float(nav_arr[-1]), 2),
        },
    }


def compute_nav_metrics(nav: pd.Series, turnover: pd.Series | None = None) -> dict[str, float]:
    """Standardized annualized CAGR, Sharpe, Sortino, MaxDD, Calmar, Turnover, Win-Years."""
    if len(nav) < 2:
        return {"cagr_pct": 0.0, "sharpe": 0.0, "maxdd_pct": 0.0, "calmar": 0.0, "ann_turn": 0.0}
    ret = nav.pct_change().dropna()
    n = len(ret)
    tot = float(nav.iloc[-1] / nav.iloc[0]) - 1.0
    cagr = (1.0 + tot) ** (252.0 / max(n, 1)) - 1.0
    sd = float(ret.std(ddof=1))
    sharpe = (float(ret.mean()) / sd * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    neg = ret[ret < 0.0]
    dsd = float(neg.std(ddof=1)) if len(neg) > 1 else sd
    sortino = (float(ret.mean()) / dsd * math.sqrt(252.0)) if dsd > 1e-12 else 0.0
    dd = nav / nav.cummax() - 1.0
    mdd = float(dd.min())
    calmar = cagr / abs(mdd) if mdd < -1e-9 else 0.0
    ann_turn = float(turnover.mean() * 252.0) if (turnover is not None and len(turnover) > 0) else 0.0
    return {
        "cagr_pct": round(cagr * 100.0, 2),
        "total_ret_pct": round(tot * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "maxdd_pct": round(mdd * 100.0, 2),
        "calmar": round(calmar, 3),
        "ann_turn": round(ann_turn, 2),
        "n_days": int(len(nav)),
    }


def compute_yearly_breakdown(nav: pd.Series) -> dict[str, dict[str, float]]:
    """Compute calendar-year return and intra-year MaxDD."""
    out: dict[str, dict[str, float]] = {}
    if len(nav) < 2:
        return out
    ret = nav.pct_change().fillna(0.0)
    for yr, grp in ret.groupby(ret.index.year):
        if len(grp) < 5:
            continue
        eq = (1.0 + grp).cumprod()
        y_ret = float(eq.iloc[-1] - 1.0)
        y_mdd = float((eq / eq.cummax() - 1.0).min())
        out[str(int(yr))] = {
            "ret_pct": round(y_ret * 100.0, 2),
            "maxdd_pct": round(y_mdd * 100.0, 2),
            "n_days": int(len(grp)),
        }
    return out


def run_5phase_eval(
    store: FastMarketStore,
    sc_score_np: np.ndarray,
    sc_buy_elig_np: np.ndarray,
    sc_hold_elig_np: np.ndarray,
    pspec: Stage6PortfolioSpec,
    base_cfg: Stage6SimConfig,
    *,
    exposure_s: pd.Series | np.ndarray | None = None,
    etf_target_weights_np: np.ndarray | None = None,
    veto_mask_np: np.ndarray | None = None,
    circuit_breaker_1430_np: np.ndarray | None = None,
    m5_c_1430_np: np.ndarray | None = None,
    lim_dn_1430_np: np.ndarray | None = None,
    m5_vwap_1430_1455_np: np.ndarray | None = None,
    sc_pre_ord: list[np.ndarray] | None = None,
    n_phases: int = 5,
) -> dict[str, Any]:
    """Run 5 independent start-date phases (`cal[start_i + 0..4]`) to eliminate rebalance-day butterfly noise."""
    cal = store.cal
    win_dates = cal[(cal >= pd.Timestamp(base_cfg.start_date)) & (cal <= pd.Timestamp(base_cfg.end_date))]
    if len(win_dates) < n_phases + 5:
        raise ValueError(f"Window [{base_cfg.start_date}, {base_cfg.end_date}] too short for {n_phases} phases")

    if sc_pre_ord is None:
        eff_elig = sc_buy_elig_np & (~veto_mask_np) if veto_mask_np is not None else sc_buy_elig_np
        sc_pre_ord = precompute_daily_orders(sc_score_np, eff_elig)

    phase_results: list[dict[str, Any]] = []
    phase_navs: list[pd.Series] = []
    for p in range(n_phases):
        p_start = win_dates[p].strftime("%Y-%m-%d")
        cfg_p = Stage6SimConfig(
            capital=base_cfg.capital,
            start_date=p_start,
            end_date=base_cfg.end_date,
            stock_slip_rt_bps=base_cfg.stock_slip_rt_bps,
            etf_slip_rt_bps=base_cfg.etf_slip_rt_bps,
            buy_comm_rate=base_cfg.buy_comm_rate,
            sell_comm_rate=base_cfg.sell_comm_rate,
            min_comm=base_cfg.min_comm,
            stamp_duty=base_cfg.stamp_duty,
            cash_yield_annual=base_cfg.cash_yield_annual,
            exposure_deadband=base_cfg.exposure_deadband,
            delist_haircut=base_cfg.delist_haircut,
            delist_tail_guard=base_cfg.delist_tail_guard,
            max_consec_halted_days=base_cfg.max_consec_halted_days,
            def_mode=base_cfg.def_mode,
            phase_offset=p,
        )
        res_p = run_stage6_lot_sim(
            store, sc_score_np, sc_buy_elig_np, sc_hold_elig_np, pspec, cfg_p,
            exposure_s=exposure_s,
            etf_target_weights_np=etf_target_weights_np,
            veto_mask_np=veto_mask_np,
            circuit_breaker_1430_np=circuit_breaker_1430_np,
            m5_c_1430_np=m5_c_1430_np,
            lim_dn_1430_np=lim_dn_1430_np,
            m5_vwap_1430_1455_np=m5_vwap_1430_1455_np,
            sc_pre_ord=sc_pre_ord,
        )
        phase_results.append(res_p)
        phase_navs.append(res_p["nav"] / float(res_p["nav"].iloc[0]))

    def _ms(key: str) -> tuple[float, float]:
        vals = [float(r["metrics"][key]) for r in phase_results]
        return round(float(np.mean(vals)), 3), round(float(np.std(vals, ddof=0)), 3)

    cagr_m, cagr_s = _ms("cagr_pct")
    sh_m, sh_s = _ms("sharpe")
    mdd_m, mdd_s = _ms("maxdd_pct")
    cal_m, cal_s = _ms("calmar")
    turn_m, turn_s = _ms("ann_turn")

    # Equal-weighted 5-phase normalized NAV curve (for correlation & yearly reporting)
    common_idx = phase_navs[-1].index
    blend_nav = sum(n.reindex(common_idx) / float(n.reindex(common_idx).iloc[0]) for n in phase_navs) / float(n_phases)
    blend_nav = pd.Series(blend_nav, index=common_idx, name="nav_5p_blend")

    return {
        "n_phases": n_phases,
        "start_date": base_cfg.start_date,
        "end_date": base_cfg.end_date,
        "cagr_mean": round(cagr_m, 2),
        "cagr_std": round(cagr_s, 2),
        "sharpe_mean": sh_m,
        "sharpe_std": sh_s,
        "maxdd_mean": round(mdd_m, 2),
        "maxdd_std": round(mdd_s, 2),
        "calmar_mean": cal_m,
        "calmar_std": cal_s,
        "turn_mean": round(turn_m, 2),
        "turn_std": round(turn_s, 2),
        "phase_cagrs": [round(float(r["metrics"]["cagr_pct"]), 2) for r in phase_results],
        "phase0_nav": phase_results[0]["nav"],
        "phase0_stats": phase_results[0]["stats"],
        "blend_nav": blend_nav,
        "yearly": compute_yearly_breakdown(blend_nav),
    }
