"""Adversarial regression tests for CN Limit Lab future-function & look-ahead audit fixes:
  - [H-3] Abolish `last_valid_idx` pre-emptive ban / limit-down-piercing liquidation in
          `micro_limit`, `stage6/engine`, `stage6/multi_pillar`, and `t0_multi/run_pillar_t1_cb`;
          verify exact `0.0` full-window prefix truncation invariance (including final 4 days).
  - [M-2] Catalyst Track H1 `static_snapshots_meta.json` `valid_from` gate & Track H2 morning-auction
          `09:35` `m5_c_0935` mandatory execution (forbidding `09:25` `raw_open` time-travel).
  - [L-2] Stage 6 `14:30` circuit breaker strictly uses `<= 14:30` intraday limit-down (never peeking
          `15:00` `limit_down_close`), and CB Family C `T+0` `15:00` exit defers when sealed at `-20%` close limit-down.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pytest

_QLIB_ROOT = Path(__file__).resolve().parents[3]


def _ensure_compiled_qlib() -> None:
    if "qlib" in sys.modules:
        try:
            import qlib.data._libs.rolling  # noqa: F401
            return
        except ModuleNotFoundError:
            for mod_k in [k for k in list(sys.modules) if k == "qlib" or k.startswith("qlib.")]:
                sys.modules.pop(mod_k, None)
    repo_str = str(_QLIB_ROOT)
    removed = [i for i, p in enumerate(sys.path) if p in ("", ".", repo_str)]
    saved = [(i, sys.path[i]) for i in removed]
    for i in reversed(removed):
        sys.path.pop(i)
    try:
        import qlib  # noqa: F401
        import qlib.data._libs.rolling  # noqa: F401
    except Exception:
        pass
    finally:
        for i, val in saved:
            sys.path.insert(i, val)


_ensure_compiled_qlib()

for _p in (
    _QLIB_ROOT,
    _QLIB_ROOT / "cn_limit_lab" / "micro_limit",
    _QLIB_ROOT / "cn_limit_lab" / "catalyst",
    _QLIB_ROOT / "cn_limit_lab" / "t0_multi",
):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from cn_limit_lab.catalyst.catalyst_engine import (
    AccountSimConfig as CatAccountSimConfig,
    CatalystStore,
    PortfolioConfig as CatPortfolioConfig,
    load_m5_c_0935_panel,
    run_catalyst_lot_backtest,
)
from cn_limit_lab.catalyst.evaluate_catalyst_final import evaluate_hithink_5y_ths_industry
from cn_limit_lab.micro_limit.micro_limit_engine import (
    AccountSimConfig as MicroSimConfig,
     ETFPanelStore,
    FastMarketStore,
    PortfolioSpec as MicroPortfolioSpec,
    run_account_lot_sim,
)
from cn_limit_lab.stage6.engine import (
    Stage6PortfolioSpec,
    Stage6SimConfig,
    run_stage6_lot_sim,
)
from cn_limit_lab.stage6.multi_pillar import (
    EquitySleeveInput,
    MultiPillarSimConfig,
    run_supercore_multi_pillar_lot_sim,
)
from cn_limit_lab.t0_multi.run_pillar_t1_cb import (
    CbSwingConfig,
    build_cb_signals_and_masks,
    load_cb_wide_panels,
    run_cb_buffer_lot_backtest,
    run_cb_t0_sameday_backtest,
    verify_cb_truncation_invariance,
)


def _build_equity_store(n_days: int = 65, n_stocks: int = 4, with_etf: bool = False) -> FastMarketStore:
    cal = pd.bdate_range("2023-01-03", periods=n_days)
    codes = ["SH600001", "SZ000001", "SZ300001", "SH688001"][:n_stocks]
    is_star = np.array([c.startswith("SH68") for c in codes], dtype=bool)
    is_mc = np.array([c.startswith(("SH60", "SZ00", "SZ30")) for c in codes], dtype=bool)
    raw_c = np.full((n_days, n_stocks), 10.0, dtype=np.float32)
    for j in range(n_stocks):
        raw_c[:, j] = 10.0 + 0.02 * np.arange(n_days, dtype=np.float32) + j
    raw_o = raw_c.copy()
    amt = np.full((n_days, n_stocks), 5e7, dtype=np.float32)
    etf_store = None
    if with_etf:
        epx = np.full((n_days, 1), 100.0, dtype=np.float64)
        etf_store = ETFPanelStore(
            cal=cal,
            codes=["SH511010"],
            raw_open=epx.copy(),
            raw_close=epx.copy(),
            adj_open=epx.copy(),
            adj_close=epx.copy(),
            amount_yuan=np.full((n_days, 1), 1e8, dtype=np.float64),
            adj_close_df=pd.DataFrame({"SH511010": epx[:, 0]}, index=cal),
        )
    return FastMarketStore(
        cal=cal,
        codes=codes,
        is_star=is_star,
        is_mc=is_mc,
        raw_open=raw_o,
        raw_close=raw_c,
        raw_high=(raw_c * 1.01).astype(np.float32),
        raw_low=(raw_c * 0.99).astype(np.float32),
        adj_open=raw_o.copy(),
        adj_close=raw_c.copy(),
        vol_shares=(amt / raw_c).astype(np.float32),
        turn_pct=np.full((n_days, n_stocks), 2.0, dtype=np.float32),
        amount_yuan=amt,
        circ_mv=np.full((n_days, n_stocks), 2e9, dtype=np.float32),
        listed_days=np.full((n_days, n_stocks), 1500.0, dtype=np.float32),
        is_st=np.zeros((n_days, n_stocks), dtype=bool),
        pit_fin_risk=np.zeros((n_days, n_stocks), dtype=bool),
        limit_up_close=np.zeros((n_days, n_stocks), dtype=bool),
        limit_down_close=np.zeros((n_days, n_stocks), dtype=bool),
        limit_up_open=np.zeros((n_days, n_stocks), dtype=bool),
        limit_down_open=np.zeros((n_days, n_stocks), dtype=bool),
        last_valid_idx=np.array([5, n_days - 1, n_days - 1, n_days - 1], dtype=np.int32)[:n_stocks],
        pit_bps=None,
        pit_roe=None,
        pit_ann_rev=None,
        pit_ann_np=None,
        industry_map=np.zeros((n_days, n_stocks), dtype=np.float32),
        benchmarks=pd.DataFrame({"SH000300": np.ones(n_days)}, index=cal),
        regime_ext=None,
        etfs=etf_store,
    )


def _slice_equity_store(st: FastMarketStore, cut: int) -> FastMarketStore:
    etf_sub = None
    if st.etfs is not None:
        etf_sub = ETFPanelStore(
            cal=st.cal[:cut],
            codes=list(st.etfs.codes),
            raw_open=st.etfs.raw_open[:cut].copy(),
            raw_close=st.etfs.raw_close[:cut].copy(),
            adj_open=st.etfs.adj_open[:cut].copy(),
            adj_close=st.etfs.adj_close[:cut].copy(),
            amount_yuan=st.etfs.amount_yuan[:cut].copy(),
            adj_close_df=st.etfs.adj_close_df.iloc[:cut].copy(),
        )
    return FastMarketStore(
        cal=st.cal[:cut],
        codes=list(st.codes),
        is_star=st.is_star.copy(),
        is_mc=st.is_mc.copy(),
        raw_open=st.raw_open[:cut].copy(),
        raw_close=st.raw_close[:cut].copy(),
        raw_high=st.raw_high[:cut].copy(),
        raw_low=st.raw_low[:cut].copy(),
        adj_open=st.adj_open[:cut].copy(),
        adj_close=st.adj_close[:cut].copy(),
        vol_shares=st.vol_shares[:cut].copy(),
        turn_pct=st.turn_pct[:cut].copy(),
        amount_yuan=st.amount_yuan[:cut].copy(),
        circ_mv=st.circ_mv[:cut].copy(),
        listed_days=st.listed_days[:cut].copy(),
        is_st=st.is_st[:cut].copy(),
        pit_fin_risk=st.pit_fin_risk[:cut].copy(),
        limit_up_close=st.limit_up_close[:cut].copy(),
        limit_down_close=st.limit_down_close[:cut].copy(),
        limit_up_open=st.limit_up_open[:cut].copy(),
        limit_down_open=st.limit_down_open[:cut].copy(),
        last_valid_idx=np.full(len(st.codes), -1, dtype=np.int32),
        pit_bps=None,
        pit_roe=None,
        pit_ann_rev=None,
        pit_ann_np=None,
        industry_map=st.industry_map[:cut].copy() if st.industry_map is not None else None,
        benchmarks=st.benchmarks.iloc[:cut].copy(),
        regime_ext=None,
        etfs=etf_sub,
    )


def test_h3_final_bar_cannot_pierce_limit_down_and_settles_after_45_halted_days() -> None:
    """[H-3] On its final trading day before permanent halt, a limit-down-locked stock CANNOT
    escape at open via `last_valid_idx`; it must remain locked and settle after 45 halted days."""
    store = _build_equity_store(n_days=65, n_stocks=3)
    # Stock 0 bought on day 1, locked at -10% open limit-down on day 5 (its final trading day!),
    # then permanently halted from day 6..64.
    prev_c = float(store.raw_close[4, 0])
    store.raw_open[5, 0] = prev_c * 0.90
    store.adj_open[5, 0] = prev_c * 0.90
    store.raw_close[5, 0] = prev_c * 0.90
    store.adj_close[5, 0] = prev_c * 0.90
    store.limit_down_open[5, 0] = True
    store.raw_open[6:, 0] = np.nan
    store.adj_open[6:, 0] = np.nan
    store.raw_close[6:, 0] = np.nan
    store.adj_close[6:, 0] = np.nan
    store.amount_yuan[6:, 0] = 0.0
    # Even if legacy `last_valid_idx` points to day 5, engines MUST ignore it!
    store.last_valid_idx[0] = 5

    scores = np.tile(np.array([10.0, 2.0, 1.0], dtype=np.float32), (65, 1))
    buy_elig = np.ones((65, 3), dtype=bool)
    hold_elig = np.ones((65, 3), dtype=bool)
    # Signal at day 4 close wants to force-exit stock 0 at day 5 open
    hold_elig[4:, 0] = False
    buy_elig[4:, 0] = False

    # 1) micro_limit_engine
    res_micro = run_account_lot_sim(
        store,
        scores,
        buy_elig,
        hold_elig,
        MicroPortfolioSpec(mode="cascade", top_k=1, n_drop=1, hold_thresh=1),
        MicroSimConfig(
            capital=100_000.0,
            start_date=str(store.cal[1].date()),
            end_date=str(store.cal[-1].date()),
            cash_yield_annual=0.0,
            delist_haircut=0.50,
            max_consec_halted_days=45,
        ),
    )
    # Must record limit-down lock on day 5 (NOT force-close on day 5!) and settle after 45 halted days (day 51)
    assert res_micro["stats"]["lim_dn_locks"] >= 1
    assert res_micro["stats"]["delist_closes"] == 1
    # Before day 51 (index 50 in sim starting day 1), stock 0 is still held (sc_exposure > 0 on day 10)
    assert float(res_micro["sc_exposure"].loc[store.cal[10]]) > 0.30
    # On day 51 (after 45 halted sessions days 6..50), haircut=50% settles stock 0 and drops its value by ~50%
    assert float(res_micro["nav_rmb"].loc[store.cal[51]]) < float(res_micro["nav_rmb"].loc[store.cal[50]]) * 0.80

    # 2) stage6/engine
    res_s6 = run_stage6_lot_sim(
        store,
        scores,
        buy_elig,
        hold_elig,
        Stage6PortfolioSpec(mode="cascade", top_k=1, n_drop=1, hold_thresh=1, rebal_harvest_band=0.0),
        Stage6SimConfig(
            capital=100_000.0,
            start_date=str(store.cal[1].date()),
            end_date=str(store.cal[-1].date()),
            cash_yield_annual=0.0,
            delist_haircut=0.50,
            max_consec_halted_days=45,
            def_mode="none_cash",
        ),
    )
    assert res_s6["stats"]["lim_dn_locks"] >= 1
    assert res_s6["stats"]["delist_closes"] == 1
    assert int(res_s6["npos"].loc[store.cal[5]]) == 1


def test_h3_full_window_zero_diff_truncation_invariance_near_delisting_edge() -> None:
    """[H-3] Prefix truncation right after a stock halts (inside old 5-day delist_tail_guard)
    must yield 0.0 max_abs_diff across ALL days including the final day of the truncated window."""
    store_full = _build_equity_store(n_days=45, n_stocks=4, with_etf=True)
    # Stock 0 permanently halts after day 18; truncate at day 20 (only 2 days later -> broke old tail_guard=5!)
    store_full.raw_open[19:, 0] = np.nan
    store_full.adj_open[19:, 0] = np.nan
    store_full.raw_close[19:, 0] = np.nan
    store_full.adj_close[19:, 0] = np.nan
    store_full.amount_yuan[19:, 0] = 0.0

    cut = 21  # cal[0..20], last date = cal[20]
    store_cut = _slice_equity_store(store_full, cut)
    scores_f = np.tile(np.array([10.0, 8.0, 6.0, 4.0], dtype=np.float32), (45, 1))
    elig_f = np.ones((45, 4), dtype=bool)
    scores_c = scores_f[:cut].copy()
    elig_c = elig_f[:cut].copy()

    d_start = str(store_full.cal[1].date())
    d_full_end = str(store_full.cal[-1].date())
    d_cut_end = str(store_cut.cal[-1].date())

    # 1. micro_limit_engine
    m_full = run_account_lot_sim(
        store_full, scores_f, elig_f, elig_f,
        MicroPortfolioSpec(mode="buffer", top_k=2, hold_buffer=4, rebal_freq=3),
        MicroSimConfig(capital=250_000.0, start_date=d_start, end_date=d_full_end, delist_haircut=0.2),
    )
    m_cut = run_account_lot_sim(
        store_cut, scores_c, elig_c, elig_c,
        MicroPortfolioSpec(mode="buffer", top_k=2, hold_buffer=4, rebal_freq=3),
        MicroSimConfig(capital=250_000.0, start_date=d_start, end_date=d_cut_end, delist_haircut=0.2),
    )
    assert float((m_full["nav_rmb"].loc[m_cut["nav_rmb"].index] - m_cut["nav_rmb"]).abs().max()) == 0.0

    # 2. stage6/engine
    s_full = run_stage6_lot_sim(
        store_full, scores_f, elig_f, elig_f,
        Stage6PortfolioSpec(mode="buffer", top_k=2, hold_buffer=4, rebal_freq=3, rebal_harvest_band=0.0),
        Stage6SimConfig(capital=250_000.0, start_date=d_start, end_date=d_full_end, delist_haircut=0.2, def_mode="none_cash"),
    )
    s_cut = run_stage6_lot_sim(
        store_cut, scores_c, elig_c, elig_c,
        Stage6PortfolioSpec(mode="buffer", top_k=2, hold_buffer=4, rebal_freq=3, rebal_harvest_band=0.0),
        Stage6SimConfig(capital=250_000.0, start_date=d_start, end_date=d_cut_end, delist_haircut=0.2, def_mode="none_cash"),
    )
    assert float((s_full["nav"].loc[s_cut["nav"].index] - s_cut["nav"]).abs().max()) == 0.0

    # 3. stage6/multi_pillar
    ps = Stage6PortfolioSpec(mode="buffer", top_k=2, hold_buffer=4, rebal_freq=3, rebal_harvest_band=0.0)
    slv_f = EquitySleeveInput("s1", scores_f, elig_f, elig_f, ps, pd.Series(0.8, index=store_full.cal))
    slv_c = EquitySleeveInput("s1", scores_c, elig_c, elig_c, ps, pd.Series(0.8, index=store_cut.cal))
    mp_full = run_supercore_multi_pillar_lot_sim(
        store_full, [slv_f], {"s1": 1.0}, np.ones((45, 1), dtype=np.float64),
        MultiPillarSimConfig(capital=500_000.0, start_date=d_start, end_date=d_full_end, delist_haircut=0.2),
    )
    mp_cut = run_supercore_multi_pillar_lot_sim(
        store_cut, [slv_c], {"s1": 1.0}, np.ones((cut, 1), dtype=np.float64),
        MultiPillarSimConfig(capital=500_000.0, start_date=d_start, end_date=d_cut_end, delist_haircut=0.2),
    )
    assert float((mp_full["nav"].loc[mp_cut["nav"].index] - mp_cut["nav"]).abs().max()) == 0.0


def _write_synthetic_cb_panel(tmp_path: Path, n_days: int = 40) -> pd.DatetimeIndex:
    cal = pd.bdate_range("2024-05-06", periods=n_days)
    codes = ["110001.SH", "110002.SH", "123001.SZ"]
    rows = []
    for t_i, dt in enumerate(cal):
        for c_i, code in enumerate(codes):
            # Bond 0 permanently stops trading after index 18 (2 days before cut index 20!)
            if c_i == 0 and t_i > 18:
                continue
            px = 110.0 + c_i * 3.0 + 0.05 * t_i
            rows.append(
                {
                    "date": dt,
                    "code": code,
                    "open": px,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "close": px,
                    "amount_yuan": 2e7,
                    "listed_days_cb": 50 + t_i,
                    "days_to_maturity": 600 - t_i,
                    "conv_value": 100.0,
                    "conv_prem_pct": 10.0 + c_i,
                    "double_low": px + 10.0 + c_i,
                    "pit_redeem_days30": 0,
                    "limit_up_open": False,
                    "limit_down_open": False,
                    "stock_ret_1d": 0.01,
                    "stock_ret_5d": 0.02,
                    "stock_ret_20d": 0.04,
                    "stock_turn_pct": 2.0,
                    "stock_circ_mv": 5e9,
                    "stock_raw_close": 12.0,
                    "stock_is_st": False,
                    "stock_limit_up_close": False,
                }
            )
    pd.DataFrame(rows).to_parquet(tmp_path / "cb_daily_panel.parquet", index=False)
    return cal


def test_h3_and_l2_cb_truncation_redeem_and_t0_close_limit_down_lock(tmp_path: Path) -> None:
    """[H-3 & L-2] Verify CB full-window 0.0 truncation invariance (no [:-4] slice), causal redeem/halt exit,
    and Family C T+0 15:00 close -20% limit-down deferral to next sellable day."""
    cal = _write_synthetic_cb_panel(tmp_path, n_days=40)
    cut_dt = str(cal[20].date())
    cfg = CbSwingConfig(
        capital=100_000.0,
        start_date=str(cal[1].date()),
        end_date=str(cal[-1].date()),
        top_k=2,
        hold_buffer=3,
        rebal_freq=2,
        delist_haircut=0.05,
        max_consec_halted_days=10,
    )
    chk = verify_cb_truncation_invariance(tmp_path, "DL_Classic_P135_W100", cfg, use_regime=False, cut_date=cut_dt)
    assert chk["passed"] is True
    assert chk["max_abs_nav_rmb_diff"] == 0.0
    assert chk["checked_through"] == cut_dt  # Verified all the way to cut_date (no 4-day tail slice!)

    # Test causal pit_redeem_days30 >= 15 blocked by limit_down_open on day t and exiting on day t+1
    p = load_cb_wide_panels(tmp_path)
    p.pit_redeem_days30.iloc[5:, 1] = 15.0  # Bond 1 triggers 15/30 redeem at day 5 close
    p.limit_down_open.iloc[6, 1] = True     # Day 6 open is locked at -20% limit-down -> cannot sell on day 6!
    sigs = build_cb_signals_and_masks(p)
    sc_df = pd.DataFrame(1.0, index=p.cal, columns=p.codes)
    sc_df["110002.SH"] = 10.0
    be_df = pd.DataFrame(True, index=p.cal, columns=p.codes)
    bt_red = run_cb_buffer_lot_backtest(p, sc_df, be_df, sigs["DL_Classic_P135_W100"][2], None, cfg)
    assert bt_red["stats"]["lim_dn_locks"] >= 1
    assert bt_red["stats"]["delist_force_closes"] == 1  # Bond 0 settles after 10 halted days

    # Test [L-2] Family C T+0 same-day close limit-down lock (`-20%` close lock defers exit to next sellable open)
    p_t0 = load_cb_wide_panels(tmp_path)
    # On day 5, Bond 1 opens at 100.0 and slams to -20% limit-down close (80.0 vs day 4 close 100.0);
    # on day 6, Bond 1 opens lower at 75.0 (not limit-down vs 80.0 -> exits at 75.0, NOT 80.0!)
    p_t0.close_px.iloc[4, 1] = 100.0
    p_t0.open_px.iloc[5, 1] = 100.0
    p_t0.low_px.iloc[5, 1] = 80.0
    p_t0.close_px.iloc[5, 1] = 80.0
    p_t0.limit_down_close.iloc[5, 1] = True
    p_t0.open_px.iloc[6, 1] = 75.0
    p_t0.close_px.iloc[6, 1] = 75.0
    trig = pd.DataFrame(False, index=p_t0.cal, columns=p_t0.codes)
    trig.iloc[4, 1] = True  # Trigger at day 4 close -> enter day 5 open
    t0_res = run_cb_t0_sameday_backtest(
        p_t0,
        sc_df,
        trig,
        top_k=1,
        capital=100_000.0,
        slip_rt_bps=0.0,
        min_comm=0.0,
        start_date=str(cal[1].date()),
        end_date=str(cal[10].date()),
    )
    assert t0_res["stats"]["lim_dn_close_locks"] == 1
    # Bought 1000 bonds @ 100 = 100,000; could NOT exit at 80 on day 5 close; exited on day 6 open @ 75 -> ~75,000 RMB
    assert float(t0_res["nav_rmb"].loc[cal[5]]) == pytest.approx(80_000.0, rel=1e-3)
    assert float(t0_res["nav_rmb"].loc[cal[6]]) < 76_000.0


def test_l2_stage6_1430_circuit_breaker_never_peeks_1500_close_limit_down() -> None:
    """[L-2] Stage 6 14:30 fuse must decide sellability strictly from 14:30 intraday state, never 15:00 close."""
    # Case A: Not limit-down at 14:30 (-5%), seals limit-down at 15:00 (-10%) -> MUST allow 14:30-14:55 VWAP exit!
    store_a = _build_equity_store(n_days=10, n_stocks=2)
    store_a.raw_close[:, 0] = 10.0
    store_a.adj_close[:, 0] = 10.0
    store_a.raw_open[:, 0] = 10.0
    store_a.adj_open[:, 0] = 10.0
    store_a.raw_close[3, 0] = 9.0
    store_a.adj_close[3, 0] = 9.0
    store_a.limit_down_close[3, 0] = True  # 15:00 close is limit-down!

    m5_1430_a = np.full((10, 2), 10.0, dtype=np.float32)
    m5_1430_a[3, 0] = 9.50  # Only -5% at 14:30 (NOT limit-down)
    vwap_pm_a = np.full((10, 2), 10.0, dtype=np.float32)
    vwap_pm_a[3, 0] = 9.45
    cb_1430 = np.zeros(10, dtype=bool)
    cb_1430[3] = True

    scores = np.tile(np.array([10.0, 1.0], dtype=np.float32), (10, 1))
    elig = np.ones((10, 2), dtype=bool)
    elig[3:, :] = False
    pspec = Stage6PortfolioSpec(mode="buffer", top_k=1, hold_buffer=2, rebal_freq=5, rebal_harvest_band=0.0)
    cfg = Stage6SimConfig(
        capital=100_000.0,
        start_date=str(store_a.cal[1].date()),
        end_date=str(store_a.cal[-1].date()),
        stock_slip_rt_bps=0.0,
        min_comm=0.0,
        cash_yield_annual=0.0,
        def_mode="none_cash",
    )
    res_a = run_stage6_lot_sim(
        store_a, scores, elig, elig, pspec, cfg,
        circuit_breaker_1430_np=cb_1430,
        m5_c_1430_np=m5_1430_a,
        m5_vwap_1430_1455_np=vwap_pm_a,
    )
    assert res_a["stats"]["cb_1430_triggers"] == 1
    assert res_a["stats"]["lim_dn_locks"] == 0
    assert int(res_a["npos"].loc[store_a.cal[3]]) == 0

    # Case B: Sealed at -10% limit-down at 14:30 (9.00), unseals at 15:00 close (9.40, limit_down_close=False)
    # -> MUST block 14:30 fuse sell and record lim_dn_locks == 1!
    store_b = _build_equity_store(n_days=10, n_stocks=2)
    store_b.raw_close[:, 0] = 10.0
    store_b.adj_close[:, 0] = 10.0
    store_b.raw_open[:, 0] = 10.0
    store_b.adj_open[:, 0] = 10.0
    store_b.raw_close[3, 0] = 9.40
    store_b.adj_close[3, 0] = 9.40
    store_b.limit_down_close[3, 0] = False  # Unsealed at 15:00!

    m5_1430_b = np.full((10, 2), 10.0, dtype=np.float32)
    m5_1430_b[3, 0] = 9.00  # Sealed at -10% limit-down at 14:30!
    res_b = run_stage6_lot_sim(
        store_b, scores, elig, elig, pspec, cfg,
        circuit_breaker_1430_np=cb_1430,
        m5_c_1430_np=m5_1430_b,
        m5_vwap_1430_1455_np=vwap_pm_a,
    )
    assert res_b["stats"]["cb_1430_triggers"] == 0
    assert res_b["stats"]["lim_dn_locks"] == 1
    assert int(res_b["npos"].loc[store_b.cal[3]]) == 1


def _build_synthetic_catalyst_store(cal: pd.DatetimeIndex, codes: list[str]) -> CatalystStore:
    _n_d, _n_c = len(cal), len(codes)
    px = pd.DataFrame(10.0, index=cal, columns=codes, dtype="float32")
    amt = pd.DataFrame(5e7, index=cal, columns=codes, dtype="float32")
    f_bool = pd.DataFrame(False, index=cal, columns=codes, dtype=bool)
    ind_df = pd.DataFrame(0, index=cal, columns=codes, dtype="int16")
    return CatalystStore(
        cal=cal,
        codes=codes,
        raw_open=px.copy(),
        raw_close=px.copy(),
        raw_high=(px * 1.02).astype("float32"),
        raw_low=(px * 0.98).astype("float32"),
        adj_open=px.copy(),
        adj_close=px.copy(),
        adj_ret=pd.DataFrame(0.0, index=cal, columns=codes, dtype="float32"),
        vol_shares=(amt / px).astype("float32"),
        turn_pct=pd.DataFrame(2.0, index=cal, columns=codes, dtype="float32"),
        amount_yuan=amt,
        circ_mv=pd.DataFrame(3e9, index=cal, columns=codes, dtype="float32"),
        is_st=f_bool.copy(),
        limit_up_close=f_bool.copy(),
        limit_down_close=f_bool.copy(),
        limit_up_open=f_bool.copy(),
        limit_down_open=f_bool.copy(),
        touched_limit_up=f_bool.copy(),
        limit_break_close=f_bool.copy(),
        listed_days=pd.DataFrame(1500.0, index=cal, columns=codes, dtype="float32"),
        benchmarks=pd.DataFrame({"SH000300": 1.0}, index=cal),
        etfs={},
        pit_feats={},
        exact_pit_fin_risk=f_bool.copy(),
        industry_map=ind_df,
        ind_id_to_name={0: "Ind0"},
        pit_audit={},
    )


def test_m2_track_h1_enforces_static_snapshot_valid_from_gate(tmp_path: Path) -> None:
    """[M-2 Track H1] `ths_stock_industry_snapshot_202612.parquet` must NOT leak into `< valid_from` dates."""
    cal = pd.bdate_range("2024-01-02", "2024-03-29")
    codes = ["SZ300001", "SZ300002", "SZ300003", "SZ300004"]
    store = _build_synthetic_catalyst_store(cal, codes)
    # Divergent returns so stock selection changes NAV
    for j, c in enumerate(codes):
        drift = np.cumprod(1.0 + np.full(len(cal), 0.001 * (j + 1)))
        store.raw_open[c] = (10.0 * drift).astype("float32")
        store.raw_close[c] = (10.0 * drift).astype("float32")
        store.adj_open[c] = store.raw_open[c].copy()
        store.adj_close[c] = store.raw_close[c].copy()

    fw = {
        "stock_ind_score": pd.DataFrame(
            np.tile(np.array([0.9, 0.7, 0.4, 0.1], dtype=np.float32), (len(cal), 1)), index=cal, columns=codes
        ),
        "hygiene": pd.DataFrame(True, index=cal, columns=codes),
    }

    # Write 2 THS industries with opposite momentum
    bar_rows = []
    for i, d in enumerate(cal):
        bar_rows.append({"date": d, "thscode": "881001.TI", "close": 100.0 * (1.01 ** i), "amount": 1e9})
        bar_rows.append({"date": d, "thscode": "881002.TI", "close": 100.0 * (0.99 ** i), "amount": 1e8})
    pd.DataFrame(bar_rows).to_parquet(tmp_path / "ths_industry_bars_5y.parquet", index=False)

    snap_a = pd.DataFrame(
        [
            {"code": "SZ300001", "ind_thscode": "881001.TI", "rank_idx": 0},
            {"code": "SZ300002", "ind_thscode": "881001.TI", "rank_idx": 0},
            {"code": "SZ300003", "ind_thscode": "881002.TI", "rank_idx": 0},
            {"code": "SZ300004", "ind_thscode": "881002.TI", "rank_idx": 0},
        ]
    )
    snap_a.to_parquet(tmp_path / "ths_stock_industry_snapshot_202612.parquet", index=False)

    # Missing meta file when explicit path is non-existent must raise FileNotFoundError
    with pytest.raises(FileNotFoundError):
        evaluate_hithink_5y_ths_industry(
            store, fw,
            lambda top_m_ind=35: (
                pd.DataFrame(0.5, index=cal, columns=codes, dtype="float32"),
                pd.DataFrame(True, index=cal, columns=codes),
                pd.DataFrame(True, index=cal, columns=codes),
            ),
            pd.DataFrame(True, index=cal, columns=codes),
            CatPortfolioConfig(top_k=1, hold_thresh=1, rebal_freq=1),
            pd.Series(1.0, index=cal),
            pd.Series("CASH", index=cal),
            tmp_path,
            static_meta_path=tmp_path / "nonexistent_meta.json",
        )
    # Wait: if ~/.qlib/hub_v2 fallback exists on host, test explicit meta file in tmp_path!
    meta_fp = tmp_path / "static_snapshots_meta.json"
    valid_from = str(cal[45].date())
    meta_fp.write_text(
        json.dumps({"datasets": {"ths_static_industry_snapshot": {"is_static_snapshot": True, "valid_from": valid_from}}}),
        encoding="utf-8",
    )

    base_fn = lambda top_m_ind=35: (
        pd.DataFrame(
            np.tile(np.array([0.52, 0.51, 0.50, 0.49], dtype=np.float32), (len(cal), 1)), index=cal, columns=codes
        ),
        pd.DataFrame(True, index=cal, columns=codes),
        pd.DataFrame(True, index=cal, columns=codes),
    )
    p_cfg = CatPortfolioConfig(top_k=1, n_drop=1, hold_thresh=1, rebal_freq=1, max_per_ind=0)
    exp_s = pd.Series(1.0, index=cal)
    etf_s = pd.Series("CASH", index=cal)

    res1 = evaluate_hithink_5y_ths_industry(
        store, fw, base_fn, pd.DataFrame(True, index=cal, columns=codes), p_cfg, exp_s, etf_s, tmp_path, static_meta_path=meta_fp
    )
    assert res1["static_snapshot_valid_from"] == valid_from
    assert res1["gated_pit_only_days"] == 45

    # Completely invert the static THS industry mapping and verify 0.0 difference on all `< valid_from` dates!
    snap_b = snap_a.copy()
    snap_b["ind_thscode"] = ["881002.TI", "881002.TI", "881001.TI", "881001.TI"]
    snap_b.to_parquet(tmp_path / "ths_stock_industry_snapshot_202612.parquet", index=False)

    # Set valid_from after the entire window -> full window must be 100% invariant to static snapshot mutation!
    meta_fp.write_text(
        json.dumps({"datasets": {"ths_static_industry_snapshot": {"is_static_snapshot": True, "valid_from": "2026-12-15"}}}),
        encoding="utf-8",
    )
    r_inv_a = evaluate_hithink_5y_ths_industry(
        store, fw, base_fn, pd.DataFrame(True, index=cal, columns=codes), p_cfg, exp_s, etf_s, tmp_path, static_meta_path=meta_fp
    )
    snap_a.to_parquet(tmp_path / "ths_stock_industry_snapshot_202612.parquet", index=False)
    r_inv_b = evaluate_hithink_5y_ths_industry(
        store, fw, base_fn, pd.DataFrame(True, index=cal, columns=codes), p_cfg, exp_s, etf_s, tmp_path, static_meta_path=meta_fp
    )
    assert r_inv_a["hithink_320_ths_industries"]["full_2022_2026"] == r_inv_b["hithink_320_ths_industries"]["full_2022_2026"]


def test_m2_track_h2_morning_auction_rejects_0925_open_and_executes_at_0935_m5() -> None:
    """[M-2 Track H2] Passing morning auction filters/boosts MUST reject 09:25 `raw_open` execution,
    enforce `09:35` `m5_c_0935` buy fills, and strip auction boost / eligibility when `m5_c_0935` is missing."""
    cal = pd.bdate_range("2025-01-02", periods=6)
    codes = ["SZ300001", "SZ300002"]
    store = _build_synthetic_catalyst_store(cal, codes)
    # Day 1: 09:25 raw_open is 10.00, but by 09:35 SZ300001 jumped to 12.50 (close=12.50)
    store.raw_open.loc[cal[1], "SZ300001"] = 10.0
    store.adj_open.loc[cal[1], "SZ300001"] = 10.0
    store.raw_close.loc[cal[1:], "SZ300001"] = 12.5
    store.adj_close.loc[cal[1:], "SZ300001"] = 12.5
    store.raw_open.loc[cal[2:], "SZ300001"] = 12.5
    store.adj_open.loc[cal[2:], "SZ300001"] = 12.5

    scores = pd.DataFrame([[0.8, 0.7]] * len(cal), index=cal, columns=codes, dtype="float32")
    elig = pd.DataFrame(True, index=cal, columns=codes)
    auc_boost = pd.DataFrame(0.0, index=cal, columns=codes, dtype="float32")
    auc_boost.loc[cal[1], "SZ300001"] = 0.05
    p_cfg = CatPortfolioConfig(top_k=1, n_drop=1, hold_thresh=1, rebal_freq=1, max_per_ind=0)
    s_cfg = CatAccountSimConfig(
        capital=100_000.0,
        start_date=str(cal[0].date()),
        end_date=str(cal[-1].date()),
        slip_rt_bps=0.0,
        buy_comm_rate=0.0,
        sell_comm_rate=0.0,
        min_comm=0.0,
        stamp_duty=0.0,
        cash_yield_annual=0.0,
    )

    # 1) Missing `m5_c_0935` MUST raise ValueError instead of silently buying at 09:25 `raw_open`!
    with pytest.raises(ValueError, match="m5_c_0935"):
        run_catalyst_lot_backtest(
            store, scores, elig, elig, p_cfg, s_cfg, morning_auction_boost_t=auc_boost
        )

    # 2) With `m5_c_0935 = 12.50` on day 1, buying SZ300001 at 12.50 and closing at 12.50 yields 0% day-1 gain
    #    (whereas buggy 09:25 `raw_open = 10.00` fill would have booked a fake +25% instant profit!)
    m5_0935 = pd.DataFrame(10.0, index=cal, columns=codes, dtype="float32")
    m5_0935.loc[cal[1:], "SZ300001"] = 12.5
    res_0935 = run_catalyst_lot_backtest(
        store, scores, elig, elig, p_cfg, s_cfg,
        morning_auction_boost_t=auc_boost,
        morning_exec_raw_px_t=m5_0935,
    )
    assert float(res_0935["daily"]["nav_rmb"].loc[cal[1]]) == pytest.approx(100_000.0, abs=1.0)

    # 3) If SZ300001 is missing `m5_c_0935` (NaN) on day 1 despite huge `auc_boost = +5.0`,
    #    it MUST NOT enjoy auction boost or fall back to 09:25 `raw_open`; engine buys SZ300002 @ 10.0 instead!
    m5_missing = m5_0935.copy()
    m5_missing.loc[cal[1], "SZ300001"] = np.nan
    huge_boost = pd.DataFrame(0.0, index=cal, columns=codes, dtype="float32")
    huge_boost.loc[cal[1], "SZ300001"] = 5.0
    store.raw_close.loc[cal[1:], "SZ300002"] = 11.0
    store.adj_close.loc[cal[1:], "SZ300002"] = 11.0
    res_miss = run_catalyst_lot_backtest(
        store, scores, elig, elig, p_cfg, s_cfg,
        morning_auction_boost_t=huge_boost,
        morning_exec_raw_px_t=m5_missing,
    )
    # SZ300002 bought @ 10.0 -> closes @ 11.0 (+10% = 110,000 RMB)
    assert float(res_miss["daily"]["nav_rmb"].loc[cal[1]]) == pytest.approx(110_000.0, abs=1.0)

    # 4) [CR P1] Held stock MUST NOT be rotation-sold backward in time at 09:25 `raw_open` due to a
    #    challenger's 09:25 `auc_boost`!
    #    Day 0 -> Day 1 open: buys SZ300001 @ 10.0 (`score=0.80 > 0.75`).
    #    Day 1 close: SZ300001 still ranks #1 on pure T-1 close (`0.80 > 0.75`), so 09:25 open cannot know
    #    to sell SZ300001 before 09:25 finishes. On Day 2, SZ300001 gaps to 15.0 at 09:25 open and crashes
    #    to 8.0 at close, while SZ300002 receives `auc_boost = +0.20` (`0.75 + 0.20 = 0.95 > 0.80`) at 09:25.
    #    SZ300001 MUST NOT escape at Day 2's 09:25 open (15.0)!
    store_rot = _build_synthetic_catalyst_store(cal, codes)
    store_rot.raw_open.loc[cal[2], "SZ300001"] = 15.0
    store_rot.adj_open.loc[cal[2], "SZ300001"] = 15.0
    store_rot.raw_close.loc[cal[2], "SZ300001"] = 8.0
    store_rot.adj_close.loc[cal[2], "SZ300001"] = 8.0
    m5_rot = pd.DataFrame(10.0, index=cal, columns=codes, dtype="float32")
    m5_rot.loc[cal[2], "SZ300001"] = 14.0
    auc_rot = pd.DataFrame(0.0, index=cal, columns=codes, dtype="float32")
    auc_rot.loc[cal[2], "SZ300002"] = 0.20
    res_rot = run_catalyst_lot_backtest(
        store_rot,
        scores,
        elig,
        elig,
        CatPortfolioConfig(top_k=1, n_drop=1, hold_thresh=1, rebal_freq=1, max_per_ind=0),
        CatAccountSimConfig(
            capital=100_000.0,
            start_date=str(cal[0].date()),
            end_date=str(cal[2].date()),
            slip_rt_bps=0.0,
            buy_comm_rate=0.0,
            sell_comm_rate=0.0,
            min_comm=0.0,
            stamp_duty=0.0,
            cash_yield_annual=0.0,
        ),
        morning_auction_boost_t=auc_rot,
        morning_exec_raw_px_t=m5_rot,
    )
    assert res_rot["stats"]["sell_trades"] == 0
    assert float(res_rot["daily"]["nav_rmb"].loc[cal[2]]) == pytest.approx(80_000.0, abs=1.0)


def test_load_m5_c_0935_panel_handles_unsorted_codes(tmp_path: Path) -> None:
    """[CR P2] `load_m5_c_0935_panel` must map columns accurately even when `codes` is not lexicographically sorted."""
    cal = pd.bdate_range("2025-02-03", periods=3)
    unsorted_codes = ["SZ300999", "SH600001", "SZ000002"]
    silver_dir = tmp_path / "silver" / "micro_5m_daily"
    silver_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {"date": cal[1], "code": "SZ300999", "m5_c_0935": 33.5},
            {"date": cal[1], "code": "SH600001", "m5_c_0935": 11.2},
            {"date": cal[1], "code": "SZ000002", "m5_c_0935": 22.8},
        ]
    ).to_parquet(silver_dir / "year=2025.parquet", index=False)

    panel = load_m5_c_0935_panel(cal, unsorted_codes, hub_root=tmp_path)
    assert panel is not None
    assert list(panel.columns) == unsorted_codes
    assert float(panel.loc[cal[1], "SZ300999"]) == pytest.approx(33.5, rel=1e-5)
    assert float(panel.loc[cal[1], "SH600001"]) == pytest.approx(11.2, rel=1e-5)
    assert float(panel.loc[cal[1], "SZ000002"]) == pytest.approx(22.8, rel=1e-5)


def test_p2_n4_cb_same_day_close_limit_down_exposure_no_double_count(tmp_path: Path) -> None:
    """[P2-N4] When a T+0 CB bought at 09:30 Open is locked at -20% close limit-down and carried overnight,
    exp_arr[k] must NOT double-count the bond in both day_buy and carry_eq (exposure <= 1.0)."""
    cal = _write_synthetic_cb_panel(tmp_path, n_days=12)
    p = load_cb_wide_panels(tmp_path)
    sc_df = pd.DataFrame(1.0, index=p.cal, columns=p.codes)
    sc_df["110002.SH"] = 10.0

    # Day 5: Bond 1 opens at 100.0 and locks at -20% close limit-down (80.0);
    # Day 6: unseals at 75.0 open and exits cleanly.
    p.close_px.iloc[4, 1] = 100.0
    p.open_px.iloc[5, 1] = 100.0
    p.low_px.iloc[5, 1] = 80.0
    p.close_px.iloc[5, 1] = 80.0
    p.limit_down_close.iloc[5, 1] = True
    p.open_px.iloc[6, 1] = 75.0
    p.close_px.iloc[6, 1] = 75.0

    trig = pd.DataFrame(False, index=p.cal, columns=p.codes)
    trig.iloc[4, 1] = True  # Trigger at day 4 close -> buy day 5 open
    res = run_cb_t0_sameday_backtest(
        p,
        sc_df,
        trig,
        top_k=1,
        capital=100_000.0,
        slip_rt_bps=0.0,
        min_comm=0.0,
        start_date=str(cal[1].date()),
        end_date=str(cal[10].date()),
    )
    assert res["stats"]["lim_dn_close_locks"] == 1
    # Previously day_buy (~100k) + carry_eq (~80k) / 100k = 1.80! Now strictly <= 1.0!
    assert float(res["exposure"].loc[cal[5]]) <= 1.0 + 1e-6
    assert float(res["exposure"].loc[cal[5]]) == pytest.approx(1.0, abs=0.02)


def test_p2_cleanup_stage6_main_st_10pct_reform_2026_07_06() -> None:
    """[P2-Cleanup] Stage 6 14:30 fuse limit-down check must switch Main Board ST from 5% to 10% on 2026-07-06."""
    cal = pd.DatetimeIndex(
        [
            "2026-06-30",
            "2026-07-01",
            "2026-07-02",
            "2026-07-03",  # Friday before 2026-07-06: Main Board ST limit is 5%
            "2026-07-06",  # Monday reform effective date: Main Board ST limit is 10%
            "2026-07-07",
        ]
    )
    n_d, n_c = len(cal), 2

    def _make_store() -> FastMarketStore:
        st = _build_equity_store(n_days=n_d, n_stocks=n_c)
        st.cal = cal
        st.raw_open[:] = 10.0
        st.raw_close[:] = 10.0
        st.adj_open[:] = 10.0
        st.adj_close[:] = 10.0
        st.is_st[:, 0] = True  # SH600001 is Main Board ST
        return st

    scores = np.tile(np.array([10.0, 1.0], dtype=np.float32), (n_d, 1))
    elig = np.ones((n_d, n_c), dtype=bool)
    pspec = Stage6PortfolioSpec(mode="buffer", top_k=1, hold_buffer=2, rebal_freq=10, rebal_harvest_band=0.0)
    cfg = Stage6SimConfig(
        capital=100_000.0,
        start_date=str(cal[1].date()),
        end_date=str(cal[-1].date()),
        stock_slip_rt_bps=0.0,
        min_comm=0.0,
        cash_yield_annual=0.0,
        def_mode="none_cash",
    )

    # Case 1: 2026-07-03 (pre-reform) -5% at 14:30 -> locked at 5% ST limit-down (blocked!)
    m5_pre = np.full((n_d, n_c), 10.0, dtype=np.float32)
    m5_pre[3, 0] = 9.50
    cb_pre = np.zeros(n_d, dtype=bool)
    cb_pre[3] = True
    res_pre = run_stage6_lot_sim(
        _make_store(), scores, elig, elig, pspec, cfg,
        circuit_breaker_1430_np=cb_pre,
        m5_c_1430_np=m5_pre,
        m5_vwap_1430_1455_np=m5_pre,
    )
    assert res_pre["stats"]["cb_1430_triggers"] == 0
    assert res_pre["stats"]["lim_dn_locks"] == 1

    # Case 2: 2026-07-06 (reform effective date) -5% at 14:30 -> NOT locked under new 10% limit (executes!)
    m5_post = np.full((n_d, n_c), 10.0, dtype=np.float32)
    m5_post[4, 0] = 9.50
    cb_post = np.zeros(n_d, dtype=bool)
    cb_post[4] = True
    res_post = run_stage6_lot_sim(
        _make_store(), scores, elig, elig, pspec, cfg,
        circuit_breaker_1430_np=cb_post,
        m5_c_1430_np=m5_post,
        m5_vwap_1430_1455_np=m5_post,
    )
    assert res_post["stats"]["cb_1430_triggers"] == 1
    assert res_post["stats"]["lim_dn_locks"] == 0

