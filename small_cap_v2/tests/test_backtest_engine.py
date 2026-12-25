"""Comprehensive pytest suite for SmallCap V2 backtest engine & evaluation pipeline.

Verifies:
  1. Strict T -> T+1 causality (future perturbation invariance for NextOpen, NextClose, CashLot)
  2. Exact NextOpen overnight + intraday MTM math & NextClose parity with small_cap/engine.py
  3. Open-limit-up buy block & open-limit-down sell block (weight-level + cash-lot)
  4. Cascade TopK slot cap & hold_thresh skip logic (skips locked positions to worst/oldest unlocked)
  5. Weekly/Periodic Buffer builder & 0%-risk-off immediate re-entry
  6. STAR SH68 200-share minimum + 1-share increment lot rule + skip-to-next candidate
  7. Exact cash conservation, corporate-action split invariance, 免5 vs ¥5 min commission + stamp duty math
  8. Delisting force-close with delist_haircut (and no false delisting at end-of-calendar)
  9. Track B overlay causality (all 4 overlays) & behavioral triggers (crash brake, crowding, sleeves)
 10. Decile monotonicity diagnostics & end-to-end run_evaluation.py (GBDT-only & GBDT+Deep fusion)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from small_cap.engine import PanelStore as LegacyPanelStore
from small_cap.engine import run_backtest as legacy_run_backtest
from small_cap_v2.backtest_engine import (
    BufferConfig,
    CascadeConfig,
    CashLotSimConfig,
    V2PanelStore,
    WeightSimConfig,
    build_buffer_weights,
    build_cascade_weights,
    build_causal_regime_frame,
    build_defensive_sleeve,
    calc_buy_lot_order,
    calc_sell_lot_order,
    cascade_step_decision,
    compute_decile_diagnostics,
    derive_adj_open,
    derive_open_limit_masks,
    overlay_composite_brake_trend,
    overlay_fast_crash_brake,
    overlay_legacy_slow_ma,
    overlay_vol_target_crowding,
    run_cash_lot_backtest,
    run_weight_backtest,
)
from small_cap_v2.run_evaluation import run_full_evaluation


# ---------------------------------------------------------------------------
# Synthetic Panel Factory
# ---------------------------------------------------------------------------


def make_synthetic_panels(
    n_days: int = 40,
    codes: list[str] | None = None,
    start_date: str = "2023-01-03",
    seed: int = 42,
    base_price: float = 10.0,
    flat_prices: bool = False,
) -> V2PanelStore:
    rng = np.random.default_rng(seed)
    if codes is None:
        codes = ["SH600001", "SH600002", "SZ000001", "SZ300001", "SH688001", "SH688002"]
    cal = pd.bdate_range(start_date, periods=n_days)
    n_stocks = len(codes)

    if flat_prices:
        close_mat = np.full((n_days, n_stocks), base_price, dtype=np.float64)
        open_mat = np.full((n_days, n_stocks), base_price, dtype=np.float64)
    else:
        rets = rng.normal(0.0005, 0.015, size=(n_days, n_stocks))
        rets[0, :] = 0.0
        close_mat = base_price * np.cumprod(1.0 + rets, axis=0)
        ov_gap = rng.normal(0.0, 0.004, size=(n_days, n_stocks))
        ov_gap[0, :] = 0.0
        prev_c = np.vstack([close_mat[:1], close_mat[:-1]])
        open_mat = prev_c * (1.0 + ov_gap)

    high_mat = np.maximum(open_mat, close_mat) * 1.01
    low_mat = np.minimum(open_mat, close_mat) * 0.99

    raw_open = pd.DataFrame(open_mat, index=cal, columns=codes)
    raw_close = pd.DataFrame(close_mat, index=cal, columns=codes)
    raw_high = pd.DataFrame(high_mat, index=cal, columns=codes)
    raw_low = pd.DataFrame(low_mat, index=cal, columns=codes)
    adj_close = raw_close.copy()
    adj_open = derive_adj_open(raw_open, raw_close, adj_close)
    adj_ret = adj_close.pct_change(fill_method=None)

    vol_shares = pd.DataFrame(1_000_000.0, index=cal, columns=codes)
    turn_pct = pd.DataFrame(2.0, index=cal, columns=codes)
    amount_yuan = raw_close * vol_shares
    circ_mv = pd.DataFrame(
        np.tile(np.linspace(1e9, 5e9, n_stocks), (n_days, 1)),
        index=cal,
        columns=codes,
    )
    is_st = pd.DataFrame(False, index=cal, columns=codes)
    limit_up_close = pd.DataFrame(False, index=cal, columns=codes)
    limit_down_close = pd.DataFrame(False, index=cal, columns=codes)
    limit_up_open, limit_down_open = derive_open_limit_masks(raw_open, raw_close, is_st, cal, codes)
    listed_days = pd.DataFrame(1500, index=cal, columns=codes)
    pit_fin_risk = pd.DataFrame(False, index=cal, columns=codes)

    b_rets = np.zeros(n_days) if flat_prices else rng.normal(0.0003, 0.01, size=n_days)
    b_rets[0] = 0.0
    b_px = 4000.0 * np.cumprod(1.0 + b_rets)
    benchmarks = pd.DataFrame(
        {"SH000300": b_px, "SH000852": b_px * 1.5, "SZ399303": b_px * 0.5},
        index=cal,
    )

    return V2PanelStore(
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
        listed_days=listed_days,
        pit_fin_risk=pit_fin_risk,
        benchmarks=benchmarks,
    )


# ---------------------------------------------------------------------------
# 1. Strict T -> T+1 Causality Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("exec_mode", ["NextOpen", "NextClose"])
def test_strict_causality_weight_simulator(exec_mode: str) -> None:
    """Mutating prices, volumes, and signals strictly AFTER day T must not alter NAV/weights on <= T."""
    panels_a = make_synthetic_panels(n_days=30, seed=7)
    panels_b = make_synthetic_panels(n_days=30, seed=7)

    rng = np.random.default_rng(11)
    scores_a = pd.DataFrame(rng.normal(size=(30, len(panels_a.codes))), index=panels_a.cal, columns=panels_a.codes)
    scores_b = scores_a.copy()
    elig = pd.DataFrame(True, index=panels_a.cal, columns=panels_a.codes)

    cut = 15  # Day T = index 15; mutate strictly days > 15 (indices 16..29)
    scores_b.iloc[cut + 1 :] = -scores_b.iloc[cut + 1 :] * 5.0
    panels_b.raw_open.iloc[cut + 1 :] *= 1.5
    panels_b.raw_close.iloc[cut + 1 :] *= 1.5
    panels_b.adj_open.iloc[cut + 1 :] *= 1.5
    panels_b.adj_close.iloc[cut + 1 :] *= 1.5
    panels_b.adj_ret = panels_b.adj_close.pct_change(fill_method=None)
    panels_b.amount_yuan.iloc[cut + 1 :] *= 2.0
    panels_b._last_valid_idx = None

    w_a = build_cascade_weights(scores_a, elig, top_k=3, n_drop=1, hold_thresh=2, start_date=str(panels_a.cal[0].date()))
    w_b = build_cascade_weights(scores_b, elig, top_k=3, n_drop=1, hold_thresh=2, start_date=str(panels_b.cal[0].date()))

    # Weights on <= cut must be bit-for-bit identical
    np.testing.assert_array_equal(w_a.iloc[: cut + 1].to_numpy(), w_b.iloc[: cut + 1].to_numpy())

    cfg = WeightSimConfig(
        exec_mode=exec_mode,  # type: ignore[arg-type]
        start_date=str(panels_a.cal[0].date()),
        end_date=str(panels_a.cal[-1].date()),
        slip_rt_bps=20.0,
    )
    res_a = run_weight_backtest(panels_a, w_a, cfg)
    res_b = run_weight_backtest(panels_b, w_b, cfg)

    np.testing.assert_allclose(res_a["nav"].iloc[: cut + 1].to_numpy(), res_b["nav"].iloc[: cut + 1].to_numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        res_a["turnover"].iloc[: cut + 1].to_numpy(), res_b["turnover"].iloc[: cut + 1].to_numpy(), rtol=0, atol=1e-12
    )


def test_strict_causality_signal_day_t_only_executes_t_plus_1() -> None:
    """A signal spike on day T close MUST NOT trade on day T; it must execute on day T+1 open."""
    panels = make_synthetic_panels(n_days=10, codes=["SH600001", "SH600002"], flat_prices=True, base_price=10.0)
    # Day 2 open = 11, Day 2 close = 12, Day 3 open = 13.2, Day 3 close = 13.2
    panels.raw_open.iloc[2, 0] = 11.0
    panels.adj_open.iloc[2, 0] = 11.0
    panels.raw_close.iloc[2, 0] = 12.0
    panels.adj_close.iloc[2, 0] = 12.0
    panels.raw_open.iloc[3, 0] = 13.2
    panels.adj_open.iloc[3, 0] = 13.2
    panels.raw_close.iloc[3:, 0] = 13.2
    panels.adj_close.iloc[3:, 0] = 13.2
    panels.adj_ret = panels.adj_close.pct_change(fill_method=None)

    # Target weights: 100% stock 0 ONLY on Day 1 close (executes Day 2 open -> sells Day 3 open)
    w = pd.DataFrame(0.0, index=panels.cal, columns=panels.codes)
    w.iloc[1, 0] = 1.0  # Day 1 close signal -> Day 2 open buy -> Day 2 close MTM = 12/11 -> Day 3 open sell at 13.2

    res = run_weight_backtest(
        panels,
        w,
        WeightSimConfig(
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[-1].date()),
            slip_rt_bps=0.0,
            buy_comm_rate=0.0,
            sell_comm_rate=0.0,
            stamp_duty=0.0,
        ),
    )
    nav = res["nav"]
    # Day 0 and Day 1: still 100% cash (NAV = 1.0, signal on Day 1 close has NOT executed yet!)
    assert nav.iloc[0] == pytest.approx(1.0, abs=1e-12)
    assert nav.iloc[1] == pytest.approx(1.0, abs=1e-12)
    # Day 2: bought at Day 2 open (11.0), marked to Day 2 close (12.0) -> 12/11
    assert nav.iloc[2] == pytest.approx(12.0 / 11.0, rel=1e-6)
    # Day 3: overnight drift to Day 3 open (13.2), sold at 13.2 -> 13.2/11.0 = 1.20
    assert nav.iloc[3] == pytest.approx(13.2 / 11.0, rel=1e-6)
    assert nav.iloc[-1] == pytest.approx(1.20, rel=1e-6)


# ---------------------------------------------------------------------------
# 2. NextClose Exact Parity with small_cap/engine.py
# ---------------------------------------------------------------------------


def test_next_close_exact_parity_with_legacy_engine() -> None:
    """NextClose mode must match small_cap/engine.py::run_backtest numerically."""
    panels = make_synthetic_panels(n_days=35, seed=99)
    # Inject a close limit-up and a close limit-down bar
    panels.limit_up_close.iloc[8, 0] = True
    panels.limit_down_close.iloc[14, 1] = True

    rng = np.random.default_rng(123)
    scores = pd.DataFrame(rng.normal(size=(35, len(panels.codes))), index=panels.cal, columns=panels.codes)
    elig = pd.DataFrame(True, index=panels.cal, columns=panels.codes)
    w = build_buffer_weights(
        scores, elig, top_k=3, hold_buffer=4, rebal_freq=5, start_date=str(panels.cal[0].date()), end_date=str(panels.cal[-1].date())
    )
    def_w = pd.Series(0.0, index=panels.cal)
    def_w.iloc[10:20] = 0.30
    w.iloc[10:20] *= 0.70
    def_ret = panels.benchmarks["SH000300"].pct_change().fillna(0.0)

    legacy_panels = LegacyPanelStore(
        cal=panels.cal,
        codes=panels.codes,
        raw_open=panels.raw_open,
        raw_close=panels.raw_close,
        raw_high=panels.raw_high,
        raw_low=panels.raw_low,
        adj_close=panels.adj_close,
        adj_ret=panels.adj_ret,
        vol_shares=panels.vol_shares,
        turn_pct=panels.turn_pct,
        amount_yuan=panels.amount_yuan,
        float_shares=panels.vol_shares * 50.0,
        circ_mv=panels.circ_mv,
        is_st=panels.is_st,
        limit_up=panels.limit_up_close,
        limit_down=panels.limit_down_close,
        listed_days=panels.listed_days,
        pit_bps=panels.raw_close,
        pit_roe=panels.raw_close,
        pit_ann_rev=panels.circ_mv,
        pit_ann_np=panels.circ_mv * 0.1,
        pit_fin_risk=panels.pit_fin_risk,
        pit_has_fin=elig,
        benchmarks=panels.benchmarks,
    )

    sd = str(panels.cal[1].date())
    ed = str(panels.cal[-3].date())  # Avoid final bar legacy delist artifact
    res_legacy = legacy_run_backtest(
        legacy_panels, w, start_date=sd, end_date=ed, slip_rt_bps=30.0, defensive_weights=def_w, defensive_ret=def_ret
    )
    res_v2 = run_weight_backtest(
        panels,
        w,
        WeightSimConfig(exec_mode="NextClose", start_date=sd, end_date=ed, slip_rt_bps=30.0, delist_tail_guard=1),
        defensive_weights=def_w,
        defensive_ret=def_ret,
    )
    np.testing.assert_allclose(res_v2["nav"].to_numpy(), res_legacy["nav"].to_numpy(), rtol=1e-7, atol=1e-9)


# ---------------------------------------------------------------------------
# 3. Open-Limit-Up Buy Block & Open-Limit-Down Sell Block
# ---------------------------------------------------------------------------


def test_open_limit_up_buy_block_weight_and_cash_lot() -> None:
    """When top-ranked stock opens at limit-up (+10% Main), buy MUST be blocked (cash-lot skips to next)."""
    panels = make_synthetic_panels(n_days=10, codes=["SH600001", "SH600002"], flat_prices=True, base_price=10.0)
    # Day 2: SH600001 gaps +10% at open (limit-up!), SH600002 stays flat at 10.0
    panels.raw_open.iloc[2, 0] = 11.0
    panels.adj_open.iloc[2, 0] = 11.0
    panels.raw_close.iloc[2:, 0] = 11.0
    panels.adj_close.iloc[2:, 0] = 11.0
    panels.limit_up_open, panels.limit_down_open = derive_open_limit_masks(
        panels.raw_open, panels.raw_close, panels.is_st, panels.cal, panels.codes
    )
    assert bool(panels.limit_up_open.iloc[2, 0]) is True
    assert bool(panels.limit_up_open.iloc[2, 1]) is False

    # Weight-level: target 100% SH600001 on Day 1 close -> blocked on Day 2 open!
    w = pd.DataFrame(0.0, index=panels.cal, columns=panels.codes)
    w.iloc[1, 0] = 1.0
    res_w = run_weight_backtest(
        panels,
        w,
        WeightSimConfig(
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[-1].date()),
            slip_rt_bps=0.0,
        ),
    )
    assert res_w["stats"]["limit_up_blocks"] >= 1
    assert res_w["stock_exposure"].iloc[2] == pytest.approx(0.0, abs=1e-12)
    assert res_w["nav"].iloc[2] == pytest.approx(1.0, abs=1e-12)

    # Cash-lot simulator: SH600001 scores higher than SH600002 on Day 1 close (Day 0 has no signal),
    # TopK=1 -> Day 2 open skips limit-up SH600001 and buys SH600002 instead!
    scores = pd.DataFrame(np.nan, index=panels.cal, columns=panels.codes)
    scores.iloc[1, 0] = 10.0
    scores.iloc[1, 1] = 5.0
    elig = pd.DataFrame(True, index=panels.cal, columns=panels.codes)
    res_c = run_cash_lot_backtest(
        panels,
        scores,
        elig,
        CascadeConfig(top_k=1, n_drop=1, hold_thresh=1),
        CashLotSimConfig(
            capital=100_000.0,
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[3].date()),
            slip_rt_bps=0.0,
            min_comm=0.0,
        ),
    )
    assert res_c["stats"]["limit_up_skips"] >= 1
    assert res_c["daily"]["n_pos"].iloc[2] == 1  # Filled with SH600002 instead!


def test_open_limit_down_sell_block_weight_and_cash_lot() -> None:
    """When held stock opens at limit-down (-10% Main), sell MUST be blocked until next tradable day."""
    panels = make_synthetic_panels(n_days=10, codes=["SH600001", "SH600002"], flat_prices=True, base_price=10.0)
    # Day 3: SH600001 gaps -10% at open (limit-down!), recovers to 9.0 flat on Day 4 (tradable)
    panels.raw_open.iloc[3, 0] = 9.0
    panels.adj_open.iloc[3, 0] = 9.0
    panels.raw_close.iloc[3, 0] = 9.0
    panels.adj_close.iloc[3, 0] = 9.0
    panels.raw_open.iloc[4:, 0] = 9.0
    panels.adj_open.iloc[4:, 0] = 9.0
    panels.raw_close.iloc[4:, 0] = 9.0
    panels.adj_close.iloc[4:, 0] = 9.0
    panels.limit_up_open, panels.limit_down_open = derive_open_limit_masks(
        panels.raw_open, panels.raw_close, panels.is_st, panels.cal, panels.codes
    )
    assert bool(panels.limit_down_open.iloc[3, 0]) is True
    assert bool(panels.limit_down_open.iloc[4, 0]) is False

    # Weight-level: hold SH600001 from Day 1 close (buys Day 2 open), exit signal on Day 2 close (wants sell Day 3 open)
    w = pd.DataFrame(0.0, index=panels.cal, columns=panels.codes)
    w.iloc[1, 0] = 1.0  # buys Day 2 open at 10.0
    # Day 2 close signal = 0.0 -> tries to sell Day 3 open, BLOCKED by limit-down! Must still hold on Day 3, sell Day 4!
    res_w = run_weight_backtest(
        panels,
        w,
        WeightSimConfig(
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[6].date()),
            slip_rt_bps=0.0,
            buy_comm_rate=0.0,
            sell_comm_rate=0.0,
            stamp_duty=0.0,
        ),
    )
    assert res_w["stats"]["limit_down_locks"] >= 1
    assert res_w["stock_exposure"].iloc[2] == pytest.approx(1.0, abs=1e-9)
    assert res_w["stock_exposure"].iloc[3] == pytest.approx(1.0, abs=1e-9)  # Locked on Day 3!
    assert res_w["stock_exposure"].iloc[4] == pytest.approx(0.0, abs=1e-9)  # Sold on Day 4 open!
    assert res_w["nav"].iloc[4] == pytest.approx(0.90, abs=1e-9)

    # Cash-lot simulator: same lock check
    scores = pd.DataFrame(np.nan, index=panels.cal, columns=panels.codes)
    scores.iloc[1, 0] = 10.0
    scores.iloc[2:, 1] = 10.0  # Day 2 close wants to rotate from stock 0 to stock 1
    elig = pd.DataFrame(True, index=panels.cal, columns=panels.codes)
    res_c = run_cash_lot_backtest(
        panels,
        scores,
        elig,
        CascadeConfig(top_k=1, n_drop=1, hold_thresh=1),
        CashLotSimConfig(
            capital=100_000.0,
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[6].date()),
            slip_rt_bps=0.0,
            min_comm=0.0,
        ),
    )
    assert res_c["stats"]["limit_down_locks"] >= 1
    assert res_c["stats"]["max_n_pos"] <= 1  # Strict TopK=1 slot cap even when sell is limit-down locked!


# ---------------------------------------------------------------------------
# 4. Cascade TopK Slot Cap & HoldThresh Skip Logic
# ---------------------------------------------------------------------------


def test_cascade_hold_thresh_skips_locked_to_worst_oldest_unlocked() -> None:
    """Cascade must skip hold-locked holdings and pick worst-ranked (then oldest) unlocked holding."""
    codes = ["S0", "S1", "S2", "S3", "S4", "S5", "S6"]
    # Held: S0..S4 (5 stocks = TopK)
    #   S0: score=10.0, hold=1 (locked)
    #   S1: score=1.0,  hold=2 (WORST score overall, but LOCKED < hold_thresh=3!)
    #   S2: score=3.0,  hold=4 (unlocked, tied worst unlocked score=3.0, YOUNGER)
    #   S3: score=3.0,  hold=7 (unlocked, tied worst unlocked score=3.0, OLDEST -> must be dropped FIRST!)
    #   S4: score=8.0,  hold=6 (unlocked, high score -> must be kept!)
    # Unheld:
    #   S5: score=9.0 (beats S3 & S2)
    #   S6: score=2.0 (worse than S2 & S3 -> must NOT displace S2!)
    scores = np.array([10.0, 1.0, 3.0, 3.0, 8.0, 9.0, 2.0])
    hold_days = np.array([1, 2, 4, 7, 6, 0, 0], dtype=np.int32)
    buy_elig = np.ones(len(codes), dtype=bool)
    hold_elig = np.ones(len(codes), dtype=bool)

    sell_list, unheld = cascade_step_decision(
        held_idxs=[0, 1, 2, 3, 4],
        hold_days=hold_days,
        scores=scores,
        buy_elig=buy_elig,
        hold_elig=hold_elig,
        codes=codes,
        cfg=CascadeConfig(top_k=5, n_drop=2, hold_thresh=3),
    )
    # Must skip locked S1 (score 1.0), drop S3 (score 3.0, oldest hold=7) for S5 (score 9.0),
    # and NOT drop S2 (score 3.0) because second candidate S6 has score 2.0 < 3.0!
    assert sell_list == [3]
    assert unheld == [5, 6]


def test_cascade_strict_topk_slot_cap_across_multi_day_simulation() -> None:
    """Holdings count in both build_cascade_weights and run_cash_lot_backtest must NEVER exceed top_k."""
    codes = [f"SH60000{i}" for i in range(1, 10)] + ["SZ000001", "SZ000002", "SZ300001"]
    panels = make_synthetic_panels(n_days=40, codes=codes, seed=31)
    rng = np.random.default_rng(32)
    scores = pd.DataFrame(rng.normal(size=(40, len(codes))), index=panels.cal, columns=codes)
    elig = pd.DataFrame(True, index=panels.cal, columns=codes)

    top_k = 4
    w = build_cascade_weights(
        scores, elig, top_k=top_k, n_drop=2, hold_thresh=5, start_date=str(panels.cal[0].date())
    )
    daily_counts = (w > 1e-8).sum(axis=1)
    assert int(daily_counts.max()) == top_k
    assert (daily_counts <= top_k).all()

    res_c = run_cash_lot_backtest(
        panels,
        scores,
        elig,
        CascadeConfig(top_k=top_k, n_drop=2, hold_thresh=5),
        CashLotSimConfig(
            capital=500_000.0,
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[-1].date()),
            slip_rt_bps=30.0,
            min_comm=5.0,
        ),
    )
    assert res_c["stats"]["max_n_pos"] <= top_k


# ---------------------------------------------------------------------------
# 5. STAR 200-Share Min Lot Rule + Skip-to-Next Candidate
# ---------------------------------------------------------------------------


def test_star_200_share_lot_rule_and_1_share_increment() -> None:
    """STAR SH68 requires min 200 shares + 1-share increment; Main/ChiNext requires 100-share lots."""
    # STAR stock at 80 RMB with 12,500 RMB budget -> 200 * 80 = 16,000 > 12,500 -> MUST reject (0 shares)!
    n_sh, notl, comm = calc_buy_lot_order("SH688001", budget=12_500.0, unit_raw_px=80.0, buy_comm_rate=0.00011, min_comm=5.0)
    assert n_sh == 0 and notl == 0.0 and comm == 0.0

    # STAR stock at 40 RMB with 12,500 RMB budget & ¥5 min comm -> floor((12500-5)/40) = 312 shares (1-share increment!)
    n_sh, notl, comm = calc_buy_lot_order("SH688002", budget=12_500.0, unit_raw_px=40.0, buy_comm_rate=0.00011, min_comm=5.0)
    assert n_sh == 312
    assert notl == pytest.approx(312 * 40.0, abs=1e-9)
    assert comm == pytest.approx(5.0, abs=1e-9)
    assert notl + comm <= 12_500.0 + 1e-9

    # Main Board stock at 40 RMB with 12,500 RMB budget -> 300 shares (100-share lots!)
    n_sh_m, notl_m, comm_m = calc_buy_lot_order("SH600001", budget=12_500.0, unit_raw_px=40.0, buy_comm_rate=0.00011, min_comm=5.0)
    assert n_sh_m == 300
    assert notl_m == pytest.approx(12_000.0, abs=1e-9)
    assert comm_m == pytest.approx(5.0, abs=1e-9)

    # Partial sell SSE STAR rules (aligned with cb-quant):
    # - partial sell < 200 shares is forbidden -> returns 0.0
    # - partial sell >= 200 shares leaving < 200 shares liquidates all
    # - partial sell >= 200 shares leaving >= 200 shares sells exact qty
    assert calc_sell_lot_order("SH688002", desired_raw_shares=150.0, cur_raw_shares=312.0, sell_all=False) == pytest.approx(0.0)
    assert calc_sell_lot_order("SH688002", desired_raw_shares=100.0, cur_raw_shares=350.0, sell_all=False) == pytest.approx(0.0)
    assert calc_sell_lot_order("SH688002", desired_raw_shares=220.0, cur_raw_shares=312.0, sell_all=False) == pytest.approx(312.0)
    assert calc_sell_lot_order("SH688002", desired_raw_shares=220.0, cur_raw_shares=450.0, sell_all=False) == pytest.approx(220.0)
    assert calc_sell_lot_order("SH688002", desired_raw_shares=120.0, cur_raw_shares=180.0, sell_all=False) == pytest.approx(180.0)


def test_star_skip_to_next_ranked_candidate_in_cash_simulator() -> None:
    """In 25w account (slot budget ~12.5k), expensive STAR #1 (100 RMB -> 20k min) is skipped to buy candidate #2!"""
    codes = ["SH688001", "SH688002", "SH600001"]
    panels = make_synthetic_panels(n_days=8, codes=codes, flat_prices=True, base_price=10.0)
    # SH688001 = 100 RMB (200 shares = 20,000 RMB > 12,500 slot budget!)
    # SH688002 = 30 RMB  (200 shares = 6,000 RMB <= 12,500 slot budget -> affordable, 1-share increment!)
    # SH600001 = 10 RMB  (100 shares = 1,000 RMB)
    for col, px in [("SH688001", 100.0), ("SH688002", 30.0), ("SH600001", 10.0)]:
        panels.raw_open[col] = px
        panels.raw_close[col] = px
        panels.adj_open[col] = px
        panels.adj_close[col] = px
    panels.adj_ret = panels.adj_close.pct_change(fill_method=None)

    # Rank order: SH688001 (10) > SH688002 (8) > SH600001 (5). TopK = 2 with capital = 25,000 (slot budget = 12,500)!
    scores = pd.DataFrame({"SH688001": 10.0, "SH688002": 8.0, "SH600001": 5.0}, index=panels.cal)
    elig = pd.DataFrame(True, index=panels.cal, columns=codes)

    res = run_cash_lot_backtest(
        panels,
        scores,
        elig,
        CascadeConfig(top_k=2, n_drop=1, hold_thresh=5),
        CashLotSimConfig(
            capital=25_000.0,
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[-1].date()),
            slip_rt_bps=0.0,
            min_comm=5.0,
        ),
    )
    # Must skip SH688001 and buy BOTH SH688002 and SH600001!
    assert res["stats"]["star_lot_skips"] >= 1
    assert res["daily"]["n_pos"].iloc[1] == 2
    assert res["stats"]["buy_trades"] == 2


# ---------------------------------------------------------------------------
# 6. Cash Conservation, ¥5 Min Commission & Corporate Action Split Invariance
# ---------------------------------------------------------------------------


def test_cash_conservation_and_min5_commission_math() -> None:
    """On zero-return flat prices, initial_cash - final_nav == exact cumulative commissions + stamp duty."""
    codes = ["SH600001", "SH600002"]
    panels = make_synthetic_panels(n_days=8, codes=codes, flat_prices=True, base_price=10.0)
    # Day 0 close: buy SH600001 -> executes Day 1 open (10,000 RMB notional -> comm = max(5, 1.1) = 5.0)
    # Day 1 close: rotate to SH600002 -> Day 2 open:
    #   sell SH600001 (10,000 RMB -> comm=5.0 + stamp=5.0 = 10.0)
    #   buy SH600002 (9,900 RMB -> 900 shares @ 10 = 9,000 or 900*10=9,000? wait: cash = 10,000 - 15 = 9,985 -> 900 shares @ 10 = 9,000, comm=5.0!)
    scores = pd.DataFrame(0.0, index=panels.cal, columns=codes)
    scores.iloc[0, 0] = 10.0
    scores.iloc[0, 1] = 1.0
    scores.iloc[1:, 0] = 1.0
    scores.iloc[1:, 1] = 10.0
    elig = pd.DataFrame(True, index=panels.cal, columns=codes)

    cap = 10_000.0
    res_min5 = run_cash_lot_backtest(
        panels,
        scores,
        elig,
        CascadeConfig(top_k=1, n_drop=1, hold_thresh=1),
        CashLotSimConfig(
            capital=cap,
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[4].date()),
            slip_rt_bps=0.0,
            buy_comm_rate=0.00011,
            sell_comm_rate=0.00011,
            min_comm=5.0,
            stamp_duty=0.0005,
        ),
    )
    st = res_min5["stats"]
    # Exact accounting:
    # Buy 1 (Day 1): budget=10000, min_comm=5 -> max 900 shares = 9,000 + 5 comm = 9,005 (cash=995)
    # Sell 1 (Day 2): 900 shares = 9,000, comm=5.0, stamp=4.5 -> cash = 995 + 9000 - 9.5 = 9,985.5
    # Buy 2 (Day 2): budget=9985.5 -> max 900 shares = 9,000 + 5 comm = 9,005 -> cash = 980.5
    # Total comm = 15.0, total stamp = 4.5, total fees = 19.5, final NAV = 10000 - 19.5 = 9980.5!
    assert st["buy_trades"] == 2
    assert st["sell_trades"] == 1
    assert st["total_comm_rmb"] == pytest.approx(15.0, abs=1e-6)
    assert st["total_stamp_rmb"] == pytest.approx(4.5, abs=1e-6)
    assert st["total_fees_rmb"] == pytest.approx(19.5, abs=1e-6)
    assert st["final_nav_rmb"] == pytest.approx(cap - st["total_fees_rmb"], abs=1e-6)

    # Compare against 免5 (min_comm = 0.0): fees must be strictly lower!
    res_mian5 = run_cash_lot_backtest(
        panels,
        scores,
        elig,
        CascadeConfig(top_k=1, n_drop=1, hold_thresh=1),
        CashLotSimConfig(
            capital=cap,
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[4].date()),
            slip_rt_bps=0.0,
            min_comm=0.0,
        ),
    )
    assert res_mian5["stats"]["total_fees_rmb"] < st["total_fees_rmb"]
    assert res_mian5["stats"]["final_nav_rmb"] == pytest.approx(cap - res_mian5["stats"]["total_fees_rmb"], abs=1e-4)


def test_cash_lot_corporate_action_split_invariance() -> None:
    """A 2-for-1 stock split (raw price halves, adj price unchanged) must NOT cause a -50% NAV drop."""
    codes = ["SH600001"]
    panels = make_synthetic_panels(n_days=8, codes=codes, flat_prices=True, base_price=20.0)
    # Ex-split on Day 3: raw price halves from 20 -> 10, while adjusted price remains 20!
    panels.raw_open.iloc[3:, 0] = 10.0
    panels.raw_close.iloc[3:, 0] = 10.0
    panels.limit_up_open[:] = False
    panels.limit_down_open[:] = False

    scores = pd.DataFrame(10.0, index=panels.cal, columns=codes)
    elig = pd.DataFrame(True, index=panels.cal, columns=codes)
    res = run_cash_lot_backtest(
        panels,
        scores,
        elig,
        CascadeConfig(top_k=1, n_drop=0, hold_thresh=5),
        CashLotSimConfig(
            capital=100_000.0,
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[-1].date()),
            slip_rt_bps=0.0,
            buy_comm_rate=0.0,
            sell_comm_rate=0.0,
            min_comm=0.0,
            stamp_duty=0.0,
        ),
    )
    # Zero economic return -> NAV must stay 1.0 across the split!
    np.testing.assert_allclose(res["nav"].to_numpy(), np.ones(8), rtol=0, atol=1e-9)


# ---------------------------------------------------------------------------
# 7. Delisting Force-Close & No False Delisting at End of Calendar
# ---------------------------------------------------------------------------


def test_delisting_force_close_with_haircut_and_no_end_of_calendar_false_trigger() -> None:
    """[H-3] Strictly causal delisting settlement after ``max_consec_halted_days`` consecutive halted days.

    Verifies:
      1. On the final valid trading day (Day 6), the engine does NOT peek at future delisting:
         no premature force-close on Day 6, limit-down/T+1 locks still hold, and buys are NOT banned.
      2. After exactly ``max_consec_halted_days`` consecutive halted days (Days 7..11 when threshold=5),
         the held position is settled with ``delist_haircut``.
      3. Healthy stocks (or stocks halted < threshold) at calendar end incur 0 delist closes.
      4. Truncating the calendar prior to delisting yields bit-for-bit identical NAVs up to truncation date.
    """
    codes = ["SH600001", "SH600002"]
    panels = make_synthetic_panels(n_days=20, codes=codes, flat_prices=True, base_price=10.0)
    # SH600001 trades through Day 6, then halts/delists from Day 7 onward (Days 7..19 are NaN / 0 volume)
    panels.amount_yuan.iloc[7:, 0] = 0.0
    panels.raw_open.iloc[7:, 0] = np.nan
    panels.raw_close.iloc[7:, 0] = np.nan
    panels.adj_open.iloc[7:, 0] = np.nan
    panels.adj_close.iloc[7:, 0] = np.nan
    panels._last_valid_idx = None

    # Test 1: Hold SH600001 with 20% haircut and max_consec_halted_days=5 -> settles on Day 11 (5th halted day: 7,8,9,10,11)
    w_del = pd.DataFrame(0.0, index=panels.cal, columns=codes)
    w_del.iloc[1:15, 0] = 1.0
    res_del = run_weight_backtest(
        panels,
        w_del,
        WeightSimConfig(
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[-1].date()),
            slip_rt_bps=0.0,
            buy_comm_rate=0.0,
            sell_comm_rate=0.0,
            stamp_duty=0.0,
            delist_haircut=0.20,
            max_consec_halted_days=5,
        ),
    )
    assert res_del["stats"]["delist_force_closes"] == 1
    # On final valid bar (Day 6) and halted days 1..4 (Days 7..10), still held at last valid mark (no look-ahead!)
    assert res_del["nav"].iloc[6] == pytest.approx(1.0, abs=1e-9)
    assert res_del["stock_exposure"].iloc[6] == pytest.approx(1.0, abs=1e-9)
    assert res_del["nav"].iloc[10] == pytest.approx(1.0, abs=1e-9)
    # On 5th consecutive halted day (Day 11): settled with 20% haircut
    assert res_del["nav"].iloc[11] == pytest.approx(0.80, abs=1e-9)
    assert res_del["stock_exposure"].iloc[11] == pytest.approx(0.0, abs=1e-9)

    # Test 2: Truncation invariance — truncating calendar at Day 8 produces identical NAV on Days 0..8
    res_trunc = run_weight_backtest(
        panels,
        w_del,
        WeightSimConfig(
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[8].date()),
            slip_rt_bps=0.0,
            buy_comm_rate=0.0,
            sell_comm_rate=0.0,
            stamp_duty=0.0,
            delist_haircut=0.20,
            max_consec_halted_days=5,
        ),
    )
    np.testing.assert_allclose(res_trunc["nav"].to_numpy(), res_del["nav"].iloc[:9].to_numpy(), atol=0.0, rtol=0.0)

    # Test 3: Default threshold=45 -> short 13-day halt does NOT prematurely trigger delisting settlement
    res_default45 = run_weight_backtest(
        panels,
        w_del,
        WeightSimConfig(
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[-1].date()),
            slip_rt_bps=0.0,
            buy_comm_rate=0.0,
            sell_comm_rate=0.0,
            stamp_duty=0.0,
            delist_haircut=0.20,
        ),
    )
    assert res_default45["stats"]["delist_force_closes"] == 0

    # Test 4: Hold healthy SH600002 through the very last day of calendar with 20% haircut -> 0 delist closes!
    w_ok = pd.DataFrame(0.0, index=panels.cal, columns=codes)
    w_ok.iloc[:, 1] = 1.0
    res_ok = run_weight_backtest(
        panels,
        w_ok,
        WeightSimConfig(
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[-1].date()),
            slip_rt_bps=0.0,
            buy_comm_rate=0.0,
            sell_comm_rate=0.0,
            stamp_duty=0.0,
            delist_haircut=0.20,
            max_consec_halted_days=5,
        ),
    )
    assert res_ok["stats"]["delist_force_closes"] == 0
    assert res_ok["nav"].iloc[-1] == pytest.approx(1.0, abs=1e-9)


def test_h3_no_last_valid_idx_peek_across_v1_v2_and_cash_lot_engines() -> None:
    """[H-3] Buying on final valid bar is NOT banned, limit-down/T+1 locks are NOT bypassed on final valid bar,
    and causal 45-day halt settlement works across small_cap/engine.py, NextClose, NextOpen, and cash_lot."""
    from small_cap.engine import PanelStore, run_backtest as run_v1_backtest

    codes = ["SH600001", "SH600002"]
    n_days = 55
    panels = make_synthetic_panels(n_days=n_days, codes=codes, flat_prices=True, base_price=10.0)
    # SH600001 trades through Day 5 (limit-down on Day 5!), then halts from Day 6..54 (49 halted days -> settles on Day 50)
    panels.limit_down_open.iloc[5, 0] = True
    panels.limit_down_close.iloc[5, 0] = True
    panels.amount_yuan.iloc[6:, 0] = 0.0
    panels.raw_open.iloc[6:, 0] = np.nan
    panels.raw_close.iloc[6:, 0] = np.nan
    panels.adj_open.iloc[6:, 0] = np.nan
    panels.adj_close.iloc[6:, 0] = np.nan
    panels._last_valid_idx = None

    # 1) Buy on Day 5 (final valid bar!) MUST succeed (zero future ban) and settle on Day 50 (45th halted day: 6..50)
    w_buy_last = pd.DataFrame(0.0, index=panels.cal, columns=codes)
    w_buy_last.iloc[4:, 0] = 1.0  # Signal on Day 4 -> executes on Day 5!
    for mode in ("NextOpen", "NextClose"):
        res_m = run_weight_backtest(
            panels,
            w_buy_last,
            WeightSimConfig(
                exec_mode=mode,
                start_date=str(panels.cal[0].date()),
                end_date=str(panels.cal[-1].date()),
                slip_rt_bps=0.0,
                buy_comm_rate=0.0,
                sell_comm_rate=0.0,
                stamp_duty=0.0,
                delist_haircut=0.30,
                max_consec_halted_days=45,
            ),
        )
        # Bought on Day 5! Held through Days 5..49, settled on Day 50 (45th consecutive halted day)
        assert res_m["stock_exposure"].iloc[5] == pytest.approx(1.0, abs=1e-9), f"{mode} banned buy on final bar!"
        assert res_m["stock_exposure"].iloc[49] == pytest.approx(1.0, abs=1e-9)
        assert res_m["stats"]["delist_force_closes"] == 1
        assert res_m["stock_exposure"].iloc[50] == pytest.approx(0.0, abs=1e-9)
        assert res_m["nav"].iloc[50] == pytest.approx(0.70, abs=1e-9)

    # 2) Held stock hitting limit-down on Day 5 (final valid bar) with sell signal MUST stay locked on Day 5!
    w_sell_ld = pd.DataFrame(0.0, index=panels.cal, columns=codes)
    w_sell_ld.iloc[1:4, 0] = 1.0  # Bought on Day 2, target drops to 0 on Day 4 -> tries to sell on Day 5 (limit-down!)
    res_ld = run_weight_backtest(
        panels,
        w_sell_ld,
        WeightSimConfig(
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[-1].date()),
            slip_rt_bps=0.0,
            buy_comm_rate=0.0,
            sell_comm_rate=0.0,
            stamp_duty=0.0,
            delist_haircut=0.25,
            max_consec_halted_days=45,
        ),
    )
    assert res_ld["stock_exposure"].iloc[5] == pytest.approx(1.0, abs=1e-9)
    assert res_ld["stats"]["limit_down_locks"] >= 1
    assert res_ld["stats"]["delist_force_closes"] == 1
    assert res_ld["nav"].iloc[50] == pytest.approx(0.75, abs=1e-9)

    # 3) Legacy small_cap/engine.py matches exact same 45-day causal halt settlement
    v1_store = PanelStore(
        cal=panels.cal,
        codes=codes,
        raw_open=panels.raw_open,
        raw_close=panels.raw_close,
        raw_high=panels.raw_high,
        raw_low=panels.raw_low,
        adj_close=panels.adj_close,
        adj_ret=panels.adj_ret,
        vol_shares=panels.vol_shares,
        turn_pct=panels.turn_pct,
        amount_yuan=panels.amount_yuan,
        float_shares=panels.circ_mv / panels.raw_close.replace(0.0, np.nan),
        circ_mv=panels.circ_mv,
        is_st=panels.is_st,
        limit_up=panels.limit_up_close,
        limit_down=panels.limit_down_close,
        listed_days=panels.listed_days,
        pit_bps=panels.raw_close,
        pit_roe=panels.raw_close,
        pit_ann_rev=panels.raw_close,
        pit_ann_np=panels.raw_close,
        pit_fin_risk=panels.pit_fin_risk,
        pit_has_fin=pd.DataFrame(True, index=panels.cal, columns=codes),
        benchmarks=panels.benchmarks,
    )
    res_v1 = run_v1_backtest(
        v1_store,
        w_buy_last,
        start_date=str(panels.cal[0].date()),
        end_date=str(panels.cal[-1].date()),
        slip_rt_bps=0.0,
        delist_haircut=0.30,
        max_consec_halted_days=45,
    )
    assert res_v1["exposure"].iloc[5] == pytest.approx(1.0, abs=1e-9)
    assert res_v1["exposure"].iloc[49] == pytest.approx(1.0, abs=1e-9)
    assert res_v1["exposure"].iloc[50] == pytest.approx(0.0, abs=1e-9)
    assert res_v1["nav"].iloc[50] < 0.71

    # 4) Cash-lot simulator: holds SH600001 through final bar (limit-down on Day 5), settles on Day 50 with haircut
    scores = pd.DataFrame(0.0, index=panels.cal, columns=codes, dtype="float64")
    scores.iloc[:4, 0] = 10.0
    scores.iloc[4:, 0] = -10.0  # Wants to sell on Day 5 (locked by limit-down!)
    elig = pd.DataFrame(False, index=panels.cal, columns=codes, dtype=bool)
    elig.iloc[:4, 0] = True
    res_lot = run_cash_lot_backtest(
        panels,
        scores,
        elig,
        CascadeConfig(top_k=1, n_drop=1, hold_thresh=1, force_exit_ineligible=True),
        CashLotSimConfig(
            capital=100_000.0,
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[-1].date()),
            slip_rt_bps=0.0,
            buy_comm_rate=0.0,
            sell_comm_rate=0.0,
            stamp_duty=0.0,
            delist_haircut=0.25,
            max_consec_halted_days=45,
        ),
    )
    assert res_lot["daily"]["n_pos"].iloc[5] == 1  # Limit-down lock NOT bypassed on final bar!
    assert res_lot["daily"]["n_pos"].iloc[49] == 1
    assert res_lot["daily"]["n_pos"].iloc[50] == 0  # Settled on 45th consecutive halted day!
    assert res_lot["stats"]["delist_force_closes"] == 1
    assert res_lot["nav"].iloc[50] == pytest.approx(0.75, abs=1e-3)


# ---------------------------------------------------------------------------
# 8. Track B Overlay Causality & Defensive Sleeves
# ---------------------------------------------------------------------------


def test_track_b_overlays_strict_causality_and_crash_trigger() -> None:
    """Mutating market data strictly AFTER day T must not change any Track B overlay on <= T."""
    panels_a = make_synthetic_panels(n_days=160, seed=55)
    panels_b = make_synthetic_panels(n_days=160, seed=55)

    # Inject a sharp micro-cap crash on days 90..98 in BOTH panels, then mutate days > 105 ONLY in panels_b
    for p in (panels_a, panels_b):
        for d in range(90, 99):
            p.adj_close.iloc[d] = p.adj_close.iloc[d - 1] * 0.975
            p.raw_close.iloc[d] = p.adj_close.iloc[d]
            p.adj_open.iloc[d] = p.adj_close.iloc[d]
            p.raw_open.iloc[d] = p.adj_close.iloc[d]
        p.limit_down_close.iloc[95, :] = True  # 100% limit-down stampede day!
        # Fast V-rebound on days 100..105
        for d in range(100, 106):
            p.adj_close.iloc[d] = p.adj_close.iloc[d - 1] * 1.03
            p.raw_close.iloc[d] = p.adj_close.iloc[d]
            p.adj_open.iloc[d] = p.adj_close.iloc[d]
            p.raw_open.iloc[d] = p.adj_close.iloc[d]
        p.adj_ret = p.adj_close.pct_change(fill_method=None)

    cut = 105
    panels_b.adj_close.iloc[cut + 1 :] *= 0.4
    panels_b.raw_close.iloc[cut + 1 :] *= 0.4
    panels_b.amount_yuan.iloc[cut + 1 :] *= 10.0
    panels_b.limit_down_close.iloc[cut + 1 :] = True
    panels_b.adj_ret = panels_b.adj_close.pct_change(fill_method=None)

    pool_a = pd.DataFrame(True, index=panels_a.cal, columns=panels_a.codes)
    pool_b = pd.DataFrame(True, index=panels_b.cal, columns=panels_b.codes)
    reg_a = build_causal_regime_frame(panels_a, pool_bot400=pool_a)
    reg_b = build_causal_regime_frame(panels_b, pool_bot400=pool_b)

    for fn in (
        overlay_legacy_slow_ma,
        overlay_fast_crash_brake,
        overlay_vol_target_crowding,
        overlay_composite_brake_trend,
    ):
        s_a = fn(reg_a)
        s_b = fn(reg_b)
        np.testing.assert_array_equal(s_a.iloc[: cut + 1].to_numpy(), s_b.iloc[: cut + 1].to_numpy())
        assert float(s_a.min()) >= 0.0 and float(s_a.max()) <= 1.0

    # Verify CrashBrake triggers during days 90..98 crash and re-enters on V-rebound!
    brake = overlay_fast_crash_brake(reg_a, brake_exp=0.25)
    assert float(brake.iloc[95]) == pytest.approx(0.25, abs=1e-9)
    assert float(brake.iloc[105]) == pytest.approx(1.0, abs=1e-9)


def test_defensive_sleeves_cash_mmf_and_csi300_v3v1() -> None:
    """Cash 2% MMF accrues ~2%/yr when idle; CSI300 V3+V1 defensive sleeve tracks V3+V1 returns causally."""
    panels = make_synthetic_panels(n_days=253, codes=["SH600001"], flat_prices=True, base_price=10.0)
    exp_zero = pd.Series(0.0, index=panels.cal)
    w_zero = pd.DataFrame(0.0, index=panels.cal, columns=panels.codes)

    # 1) Cash 2% MMF over 252 steps -> ~1.02
    sl_mmf = build_defensive_sleeve(exp_zero, "cash_mmf", panels, mmf_annual=0.02)
    res_mmf = run_weight_backtest(
        panels,
        w_zero,
        WeightSimConfig(
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[-1].date()),
            cash_yield_annual=sl_mmf["cash_yield_annual"],
        ),
        defensive_weights=sl_mmf["defensive_weights"],
        defensive_ret=sl_mmf["defensive_ret"],
    )
    assert res_mmf["nav"].iloc[-1] == pytest.approx(1.02, rel=1e-4)

    # 2) CSI300 V3+V1 sleeve: +1% every day -> causal shift(1) enters Day 1, earns Days 2..252 (251 days of +1%)
    v3_nav = pd.Series(1.01 ** np.arange(len(panels.cal)), index=panels.cal)
    sl_v3 = build_defensive_sleeve(exp_zero, "csi300_v3v1", panels, csi300_v3v1_nav=v3_nav, mmf_annual=0.0)
    res_v3 = run_weight_backtest(
        panels,
        w_zero,
        WeightSimConfig(
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[-1].date()),
            defensive_cost=0.0,
            cash_yield_annual=0.0,
        ),
        defensive_weights=sl_v3["defensive_weights"],
        defensive_ret=sl_v3["defensive_ret"],
    )
    # Day 0: def_tgt_shift=0 -> v_def=0. Day 1: enters v_def=1.0 at Day 1 open -> earns Days 1..252 (252 steps of 1.01)
    assert res_v3["nav"].iloc[-1] == pytest.approx(1.01 ** 252, rel=1e-6)


def test_next_open_defensive_sleeve_no_lookahead_or_double_count() -> None:
    """NextOpen redeeming defensive sleeve at day T open must NOT peek at or double-count def_ret[T]."""
    codes = ["SH600001"]
    panels = make_synthetic_panels(n_days=10, codes=codes, flat_prices=True, base_price=10.0)
    # Day 4 intraday stock return: open=10.0 -> close=11.0 (+10% intraday)
    panels.raw_open.iloc[4, 0] = 10.0
    panels.adj_open.iloc[4, 0] = 10.0
    panels.raw_close.iloc[4:, 0] = 11.0
    panels.adj_close.iloc[4:, 0] = 11.0
    panels.raw_open.iloc[5:, 0] = 11.0
    panels.adj_open.iloc[5:, 0] = 11.0
    panels.adj_ret = panels.adj_close.pct_change(fill_method=None)

    # Days 0..2 close: 100% defensive sleeve, 0% stocks (executes Days 1..3 open)
    # Day 3 close: rotate to 100% stocks, 0% defensive sleeve (executes Day 4 OPEN!)
    w = pd.DataFrame(0.0, index=panels.cal, columns=codes)
    w.iloc[3:, 0] = 1.0
    exp_s = pd.Series(0.0, index=panels.cal)
    exp_s.iloc[3:] = 1.0
    def_w = 1.0 - exp_s

    # Shock def_ret[4] massively (+50% vs -50%) on the exact day we redeem defensive sleeve at Day 4 open!
    def_ret_pos = pd.Series(0.0, index=panels.cal)
    def_ret_neg = pd.Series(0.0, index=panels.cal)
    def_ret_pos.iloc[4] = 0.50
    def_ret_neg.iloc[4] = -0.50

    w_cfg = WeightSimConfig(
        exec_mode="NextOpen",
        start_date=str(panels.cal[0].date()),
        end_date=str(panels.cal[-1].date()),
        slip_rt_bps=0.0,
        buy_comm_rate=0.0,
        sell_comm_rate=0.0,
        stamp_duty=0.0,
        defensive_cost=0.0,
    )
    rw_pos = run_weight_backtest(panels, w, w_cfg, defensive_weights=def_w, defensive_ret=def_ret_pos)
    rw_neg = run_weight_backtest(panels, w, w_cfg, defensive_weights=def_w, defensive_ret=def_ret_neg)
    # Must be IDENTICAL (and Day 4 close NAV must be 1.10 from stock intraday only, zero def_ret[4]!)
    np.testing.assert_allclose(rw_pos["nav"].to_numpy(), rw_neg["nav"].to_numpy(), rtol=0, atol=1e-12)
    assert rw_pos["nav"].iloc[4] == pytest.approx(1.10, rel=1e-6)

    # Same strict check in run_cash_lot_backtest
    scores = pd.DataFrame(10.0, index=panels.cal, columns=codes)
    elig = pd.DataFrame(True, index=panels.cal, columns=codes)
    c_cfg = CashLotSimConfig(
        capital=100_000.0,
        exec_mode="NextOpen",
        start_date=str(panels.cal[0].date()),
        end_date=str(panels.cal[-1].date()),
        slip_rt_bps=0.0,
        buy_comm_rate=0.0,
        sell_comm_rate=0.0,
        min_comm=0.0,
        stamp_duty=0.0,
        defensive_cost=0.0,
    )
    rc_pos = run_cash_lot_backtest(
        panels, scores, elig, CascadeConfig(top_k=1, n_drop=1, hold_thresh=1), c_cfg,
        exposure_s=exp_s, defensive_weights=def_w, defensive_ret=def_ret_pos,
    )
    rc_neg = run_cash_lot_backtest(
        panels, scores, elig, CascadeConfig(top_k=1, n_drop=1, hold_thresh=1), c_cfg,
        exposure_s=exp_s, defensive_weights=def_w, defensive_ret=def_ret_neg,
    )
    np.testing.assert_allclose(rc_pos["nav_rmb"].to_numpy(), rc_neg["nav_rmb"].to_numpy(), rtol=0, atol=1e-9)
    assert rc_pos["nav"].iloc[4] == pytest.approx(1.10, rel=1e-6)


def test_star_skip_counter_exact_no_overcount_for_unreached_ranks() -> None:
    """star_lot_skips must only count STAR candidates actually attempted during slot filling, not unreached ranks."""
    # TopK=1, capital=25,000 (slot=25,000).
    # Rank #1: SH600001 (10 RMB, affordable -> fills the only slot!)
    # Ranks #2..#4: expensive STAR stocks (200 RMB -> 40,000 min > 25,000) that are NEVER needed!
    codes = ["SH600001", "SH688001", "SH688002", "SH688003"]
    panels = make_synthetic_panels(n_days=10, codes=codes, flat_prices=True, base_price=10.0)
    for col in ("SH688001", "SH688002", "SH688003"):
        panels.raw_open[col] = 200.0
        panels.raw_close[col] = 200.0
        panels.adj_open[col] = 200.0
        panels.adj_close[col] = 200.0
    panels.adj_ret = panels.adj_close.pct_change(fill_method=None)

    scores = pd.DataFrame({"SH600001": 10.0, "SH688001": 5.0, "SH688002": 4.0, "SH688003": 3.0}, index=panels.cal)
    elig = pd.DataFrame(True, index=panels.cal, columns=codes)
    res = run_cash_lot_backtest(
        panels,
        scores,
        elig,
        CascadeConfig(top_k=1, n_drop=1, hold_thresh=1),
        CashLotSimConfig(
            capital=25_000.0,
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[-1].date()),
            slip_rt_bps=0.0,
            min_comm=0.0,
        ),
    )
    # SH600001 fills the sole slot every day; unreached STAR ranks #2..#4 must NEVER inflate star_lot_skips!
    assert res["stats"]["star_lot_skips"] == 0
    assert res["stats"]["buy_trades"] == 1


# ---------------------------------------------------------------------------
# 9. Decile Monotonicity & End-to-End Evaluation Pipeline (GBDT-Only & Fusion)
# ---------------------------------------------------------------------------


def test_decile_monotonicity_perfect_signal() -> None:
    """Perfectly aligned signal must produce Rank IC = 1.0, monotonicity_rho = 1.0, Top5% >= D10 > D1."""
    n_days, n_stocks = 20, 100
    cal = pd.bdate_range("2023-01-03", periods=n_days)
    codes = [f"SH60{i:04d}" for i in range(n_stocks)]
    vals = np.tile(np.linspace(-0.05, 0.05, n_stocks), (n_days, 1))
    score_df = pd.DataFrame(vals, index=cal, columns=codes)
    fwd_ret_df = pd.DataFrame(vals, index=cal, columns=codes)
    pool = pd.DataFrame(True, index=cal, columns=codes)

    diag = compute_decile_diagnostics(score_df, fwd_ret_df, pool, start="2023-01-03", end=str(cal[-1].date()))
    assert diag["n_days"] == n_days
    assert diag["ic_mean"] == pytest.approx(1.0, abs=1e-6)
    assert diag["monotonicity_rho"] == pytest.approx(1.0, abs=1e-6)
    assert diag["deciles_pct"]["Top5pct"] >= diag["deciles_pct"]["D10"]
    assert diag["d10_minus_d1_pct"] > 0.0
    assert diag["d10_minus_d8_pct"] > 0.0


def test_run_evaluation_gbdt_only_and_fusion_synthetic(tmp_path: Path) -> None:
    """End-to-end synthetic check of run_evaluation.py in BOTH GBDT-only and GBDT+Deep fusion modes."""
    raw_dir = tmp_path / "raw_cache"
    panels_dir = raw_dir / "panels"
    panels_dir.mkdir(parents=True)
    v2_dir = tmp_path / "v2_cache"
    v2_dir.mkdir(parents=True)
    v1_dir = tmp_path / "v1_dir"
    v1_dir.mkdir(parents=True)
    out_gbdt = tmp_path / "out_gbdt"
    out_fusion = tmp_path / "out_fusion"

    # Build compact multi-year synthetic panel covering IS (2022) and OOS (2023)
    codes = [f"SH60{i:04d}" for i in range(35)] + [f"SH688{i:03d}" for i in range(5)]
    cal = pd.bdate_range("2022-06-01", "2023-06-30")
    panels = make_synthetic_panels(n_days=len(cal), codes=codes, start_date="2022-06-01", seed=17)
    panels.cal = cal
    for attr in (
        "raw_open",
        "raw_close",
        "raw_high",
        "raw_low",
        "adj_close",
        "vol_shares",
        "turn_pct",
        "amount_yuan",
        "circ_mv",
        "is_st",
        "listed_days",
        "pit_fin_risk",
    ):
        df = getattr(panels, attr)
        df.index = cal
        df.to_parquet(panels_dir / f"{attr}.parquet")
    panels.limit_up_close.set_axis(cal, axis=0).to_parquet(panels_dir / "limit_up.parquet")
    panels.limit_down_close.set_axis(cal, axis=0).to_parquet(panels_dir / "limit_down.parquet")

    bench_rows = []
    for bcode in ("SH000300", "SH000852", "SZ399303"):
        for dt, val in zip(cal, panels.benchmarks[bcode].values):
            bench_rows.append({"date": dt, "code": bcode, "close": float(val)})
    pd.DataFrame(bench_rows).to_parquet(raw_dir / "benchmarks.parquet", index=False)

    # Save V1 predictions
    rng = np.random.default_rng(21)
    p5 = pd.DataFrame(rng.normal(size=(len(cal), len(codes))), index=cal, columns=codes, dtype="float32")
    p5.to_parquet(v1_dir / "pred_lgb_5d.parquet")
    p5.to_parquet(v1_dir / "pred_lgb_10d.parquet")

    # Save synthetic V2 GBDT OOS predictions (flat format)
    dates_rep = np.repeat(cal.values, len(codes))
    codes_rep = np.tile(np.array(codes), len(cal))
    n_rows = len(dates_rep)
    gdf = pd.DataFrame(
        {
            "date": dates_rep,
            "code": codes_rep,
            "lgb_open_3d": rng.normal(size=n_rows).astype("float32"),
            "lgb_rank_3d": rng.normal(size=n_rows).astype("float32"),
            "gbdt_open_blend": rng.normal(size=n_rows).astype("float32"),
            "gbdt_szneut_blend": rng.normal(size=n_rows).astype("float32"),
        }
    )
    gdf.to_parquet(v2_dir / "pred_gbdt_oof.parquet", index=False)

    # Mode 1: GBDT-only (no pred_deep_oof.parquet yet!)
    res_g = run_full_evaluation(
        raw_cache_dir=raw_dir,
        v2_cache_dir=v2_dir,
        v1_dir=v1_dir,
        out_dir=out_gbdt,
        start_date="2022-07-01",
        end_date="2023-06-30",
        quick=True,
    )
    assert res_g["meta"]["signal_meta"]["mode"] == "gbdt_only"
    assert (out_gbdt / "evaluation_results.json").is_file()
    assert (out_gbdt / "comparison_report.md").is_file()
    assert json.loads((out_gbdt / "evaluation_results.json").read_text())["track_a"]["is_selection"]["selected_pool"]

    # Mode 2: Add pred_deep_oof.parquet -> GBDT+Deep Fusion!
    ddf = pd.DataFrame(
        {
            "date": dates_rep,
            "code": codes_rep,
            "master_open": rng.normal(size=n_rows).astype("float32"),
            "gru_open": rng.normal(size=n_rows).astype("float32"),
            "deep_open_blend": rng.normal(size=n_rows).astype("float32"),
            "deep_szneut_blend": rng.normal(size=n_rows).astype("float32"),
        }
    )
    ddf.to_parquet(v2_dir / "pred_deep_oof.parquet", index=False)

    res_f = run_full_evaluation(
        raw_cache_dir=raw_dir,
        v2_cache_dir=v2_dir,
        v1_dir=v1_dir,
        out_dir=out_fusion,
        start_date="2022-07-01",
        end_date="2023-06-30",
        quick=True,
    )
    assert res_f["meta"]["signal_meta"]["mode"] == "gbdt_plus_deep_fusion"
    assert res_f["meta"]["signal_meta"]["deep_loaded"] is True
    assert "ModelCmp_Fusion_Open" in res_f["track_a"]["score_blend_ablation"]
    assert (out_fusion / "comparison_report.md").read_text(encoding="utf-8").startswith("# SmallCap V2")

    # Mode 3: Low-turnover joint IS selection (`max_is_turnover=20.0`)
    out_lt = tmp_path / "out_lowturn"
    res_lt = run_full_evaluation(
        raw_cache_dir=raw_dir,
        v2_cache_dir=v2_dir,
        v1_dir=v1_dir,
        out_dir=out_lt,
        start_date="2022-07-01",
        end_date="2023-06-30",
        quick=True,
        skip_lot_sim=True,
        max_is_turnover=20.0,
    )
    assert res_lt["track_a"]["is_selection"]["max_is_turnover"] == 20.0
    assert len(res_lt["track_a"]["joint_lowturn_ablation"]) > 0
    assert (out_lt / "comparison_report.md").is_file()


def test_strict_causality_cash_lot_simulator() -> None:
    """Mutating market data & scores strictly AFTER day T must not change cash-lot NAV/holdings on <= T."""
    panels_a = make_synthetic_panels(n_days=30, seed=71)
    panels_b = make_synthetic_panels(n_days=30, seed=71)
    rng = np.random.default_rng(72)
    scores_a = pd.DataFrame(rng.normal(size=(30, len(panels_a.codes))), index=panels_a.cal, columns=panels_a.codes)
    scores_b = scores_a.copy()
    elig = pd.DataFrame(True, index=panels_a.cal, columns=panels_a.codes)

    cut = 15
    scores_b.iloc[cut + 1 :] = -scores_b.iloc[cut + 1 :] * 4.0
    panels_b.raw_open.iloc[cut + 1 :] *= 1.8
    panels_b.raw_close.iloc[cut + 1 :] *= 1.8
    panels_b.adj_open.iloc[cut + 1 :] *= 1.8
    panels_b.adj_close.iloc[cut + 1 :] *= 1.8
    panels_b.adj_ret = panels_b.adj_close.pct_change(fill_method=None)
    panels_b._last_valid_idx = None

    cfg = CashLotSimConfig(
        capital=250_000.0,
        exec_mode="NextOpen",
        start_date=str(panels_a.cal[0].date()),
        end_date=str(panels_a.cal[-1].date()),
        slip_rt_bps=30.0,
        min_comm=5.0,
    )
    res_a = run_cash_lot_backtest(panels_a, scores_a, elig, CascadeConfig(top_k=3, n_drop=1, hold_thresh=3), cfg)
    res_b = run_cash_lot_backtest(panels_b, scores_b, elig, CascadeConfig(top_k=3, n_drop=1, hold_thresh=3), cfg)

    np.testing.assert_allclose(
        res_a["nav_rmb"].iloc[: cut + 1].to_numpy(), res_b["nav_rmb"].iloc[: cut + 1].to_numpy(), rtol=0, atol=1e-9
    )
    np.testing.assert_array_equal(
        res_a["daily"]["n_pos"].iloc[: cut + 1].to_numpy(), res_b["daily"]["n_pos"].iloc[: cut + 1].to_numpy()
    )


def test_buffer_cash_lot_risk_off_and_immediate_reentry() -> None:
    """Weekly Buffer cash-lot simulator exits cleanly on 0% exposure and re-enters immediately on recovery."""
    panels = make_synthetic_panels(n_days=20, seed=81)
    rng = np.random.default_rng(82)
    scores = pd.DataFrame(rng.normal(size=(20, len(panels.codes))), index=panels.cal, columns=panels.codes)
    elig = pd.DataFrame(True, index=panels.cal, columns=panels.codes)

    exp = pd.Series(1.0, index=panels.cal)
    exp.iloc[5:8] = 0.0  # Risk-off signal on days 5, 6, 7 -> executes 0% on days 6, 7, 8
    # Recovery signal = 1.0 on day 8 (non-weekly rebalance day!) -> must re-enter immediately on day 9!

    res = run_cash_lot_backtest(
        panels,
        scores,
        elig,
        BufferConfig(top_k=3, hold_buffer=4, rebal_freq=5),
        CashLotSimConfig(
            capital=500_000.0,
            exec_mode="NextOpen",
            start_date=str(panels.cal[0].date()),
            end_date=str(panels.cal[-1].date()),
            slip_rt_bps=0.0,
            min_comm=0.0,
        ),
        exposure_s=exp,
    )
    assert res["daily"]["n_pos"].iloc[6] == 0
    assert res["daily"]["n_pos"].iloc[8] == 0
    assert res["daily"]["n_pos"].iloc[9] == 3  # Immediate re-entry on recovery!


def test_vol_target_crowding_gate_reduces_exposure_on_crowding_spike() -> None:
    """High Bot400 turnover-share crowding z-score (> 1.5) must taper VolTarget+Crowding exposure."""
    cal = pd.bdate_range("2023-01-03", periods=40)
    reg = pd.DataFrame(
        {
            "micro_ew": np.linspace(1.0, 1.1, 40),
            "micro_vol20": np.full(40, 0.18),  # Calm vol (< target_vol=0.22 -> vol_exp=1.0)
            "bot400_amt_share_z60": np.concatenate([np.zeros(20), np.full(20, 3.0)]),  # Extreme crowding spike!
        },
        index=cal,
    )
    exp = overlay_vol_target_crowding(reg, target_vol=0.22, crowd_z_start=1.5, crowd_slope=0.25, crowd_floor=0.50)
    assert float(exp.iloc[15]) == pytest.approx(1.0, abs=1e-9)
    assert float(exp.iloc[25]) <= 0.65  # Tapered down by crowding gate!


def test_load_v2_panels_tail_missing_aux_fallback_and_corp_action_limit_guard(tmp_path: Path) -> None:
    """P0-Q1 & P2-2 regression: lagging exec_aux_panels backfills ONLY missing tail dates with corp-action protection."""
    from small_cap_v2.backtest_engine import load_v2_panels

    cal = pd.bdate_range("2026-12-09", periods=5)
    codes = ["SH600001", "SZ000001"]
    raw_dir = tmp_path / "small_cap_cache"
    pdir = raw_dir / "panels"
    pdir.mkdir(parents=True)
    v2_dir = tmp_path / "small_cap_v2_cache"
    aux_dir = v2_dir / "exec_aux_panels"
    aux_dir.mkdir(parents=True)

    rc = pd.DataFrame(10.0, index=cal, columns=codes, dtype="float32")
    ro = pd.DataFrame(10.0, index=cal, columns=codes, dtype="float32")
    ac = pd.DataFrame(20.0, index=cal, columns=codes, dtype="float32")
    # Day 5 (cal[4]): SH600001 does a 2-for-1 stock split (raw price halves to 5.05, adj_close rises to 20.20 -> adj_factor doubles!)
    ro.loc[cal[4], "SH600001"] = 5.05
    rc.loc[cal[4], "SH600001"] = 5.05
    ac.loc[cal[4], "SH600001"] = 20.20

    amt = pd.DataFrame(5e7, index=cal, columns=codes, dtype="float32")
    is_st = pd.DataFrame(False, index=cal, columns=codes, dtype=bool)
    base_pfr = pd.DataFrame(False, index=cal, columns=codes, dtype=bool)
    base_pfr.loc[cal[4], "SZ000001"] = True  # Only day 5 has True in panels/pit_fin_risk

    for name, df in {
        "raw_open": ro,
        "raw_close": rc,
        "raw_high": rc,
        "raw_low": rc,
        "adj_close": ac,
        "vol_shares": amt / rc,
        "turn_pct": pd.DataFrame(2.0, index=cal, columns=codes, dtype="float32"),
        "amount_yuan": amt,
        "circ_mv": pd.DataFrame(2e9, index=cal, columns=codes, dtype="float32"),
        "is_st": is_st,
        "limit_up": pd.DataFrame(False, index=cal, columns=codes, dtype=bool),
        "limit_down": pd.DataFrame(False, index=cal, columns=codes, dtype=bool),
        "listed_days": pd.DataFrame(1500, index=cal, columns=codes, dtype="int32"),
        "pit_fin_risk": base_pfr,
    }.items():
        df.to_parquet(pdir / f"{name}.parquet")

    pd.DataFrame([{"date": str(d.date()), "code": "SH000300", "close": 4000.0} for d in cal]).to_parquet(
        raw_dir / "benchmarks.parquet", index=False
    )

    # exec_aux_panels lags behind by 1 day (covers ONLY cal[:4]) and marks cal[1] SH600001 as exact_pit_fin_risk=True
    lag_cal = cal[:4]
    exact_pfr_lag = pd.DataFrame(False, index=lag_cal, columns=codes, dtype=bool)
    exact_pfr_lag.loc[cal[1], "SH600001"] = True
    exact_pfr_lag.to_parquet(aux_dir / "exact_pit_fin_risk.parquet")
    pd.DataFrame(20.0, index=lag_cal, columns=codes, dtype="float32").to_parquet(aux_dir / "adj_open.parquet")
    pd.DataFrame(False, index=lag_cal, columns=codes, dtype=bool).to_parquet(aux_dir / "limit_up_open.parquet")
    pd.DataFrame(False, index=lag_cal, columns=codes, dtype=bool).to_parquet(aux_dir / "limit_down_open.parquet")

    loaded = load_v2_panels(raw_cache_dir=raw_dir, v2_cache_dir=v2_dir)

    # Day 5 adj_open must NOT be NaN; derived accurately as 5.05 * (20.20 / 5.05) = 20.20
    assert np.isfinite(loaded.adj_open.loc[cal[4], "SH600001"])
    assert float(loaded.adj_open.loc[cal[4], "SH600001"]) == pytest.approx(20.20, rel=1e-4)
    # Corporate-action jump guard: 2-for-1 split on day 5 must NOT trigger false limit_down_open!
    assert bool(loaded.limit_down_open.loc[cal[4], "SH600001"]) is False
    # exact_pit_fin_risk covered history (cal[1]) preserved; missing tail day (cal[4]) fell back to panels/pit_fin_risk
    assert bool(loaded.pit_fin_risk.loc[cal[1], "SH600001"]) is True
    assert bool(loaded.pit_fin_risk.loc[cal[4], "SZ000001"]) is True


def test_slow_ma_anchor_date_immune_to_start_date_shift() -> None:
    """P1-Q1 regression: SlowMA60/120 sampling phase is anchored to 2019-01-02 and immune to start-date shift."""
    # Case 1: Full calendar starting at 2019-01-02 vs prepended with 2018 history
    cal_full = pd.bdate_range("2018-06-01", periods=500)
    rng = np.random.default_rng(123)
    rets = np.concatenate([np.full(200, 0.002), np.full(150, -0.005), np.full(150, 0.003)]) + rng.normal(0, 0.008, 500)
    ew_full = pd.Series(np.cumprod(1.0 + rets), index=cal_full)
    cal_from_anchor = cal_full[cal_full >= pd.Timestamp("2019-01-02")]

    exp_full = overlay_legacy_slow_ma(pd.DataFrame({"micro_ew": ew_full}), rebal_freq=5)
    exp_from_anchor = overlay_legacy_slow_ma(pd.DataFrame({"micro_ew": ew_full.loc[cal_from_anchor]}), rebal_freq=5)
    # After 120-day warmup on cal_from_anchor, weekly sample phase MUST match 100%
    common_after_warmup = cal_from_anchor[130:]
    np.testing.assert_allclose(
        exp_full.loc[common_after_warmup].to_numpy(),
        exp_from_anchor.loc[common_after_warmup].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )

    # Case 2: Post-2019 sliced calendar shifted by 1 business day (2024-01-02 vs 2024-01-03)
    cal_a = pd.bdate_range("2024-01-02", periods=260)
    rets2 = np.concatenate([np.full(130, 0.002), np.full(80, -0.006), np.full(50, 0.004)]) + rng.normal(0, 0.005, 260)
    ew_a = pd.Series(np.cumprod(1.0 + rets2), index=cal_a)
    exp_a = overlay_legacy_slow_ma(pd.DataFrame({"micro_ew": ew_a}), rebal_freq=5)
    exp_b = overlay_legacy_slow_ma(pd.DataFrame({"micro_ew": ew_a.iloc[1:]}), rebal_freq=5)
    common2 = cal_a[135:]
    np.testing.assert_allclose(
        exp_a.loc[common2].to_numpy(),
        exp_b.loc[common2].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )

