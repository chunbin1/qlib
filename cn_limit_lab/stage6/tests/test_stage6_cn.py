"""Unit tests for Stage 6 A-Share Multi-Pillar Engine, Anti-Leakage Purge, and Frozen OOS Guards."""
from __future__ import annotations

import hashlib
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

try:
    import qlib as _compiled_qlib  # noqa: F401 — resolve compiled editable qlib before appending worktree root
except Exception:
    pass

_QLIB_ROOT = Path(__file__).resolve().parents[3]
if str(_QLIB_ROOT) not in sys.path:
    sys.path.append(str(_QLIB_ROOT))

from cn_limit_lab.micro_limit.micro_limit_engine import FastMarketStore, calc_buy_lot_qty, calc_sell_lot_qty
from cn_limit_lab.stage6.engine import (
    Stage6PortfolioSpec,
    Stage6SimConfig,
    run_stage6_lot_sim,
)


def _make_synthetic_store(n_days: int = 30, n_stocks: int = 6) -> FastMarketStore:
    cal = pd.bdate_range("2021-01-04", periods=n_days)
    codes = ["SH600001", "SZ000001", "SZ300001", "SH688001", "SH600002", "SZ000002"][:n_stocks]
    is_star = np.array([c.startswith("SH68") for c in codes], dtype=bool)
    is_mc = np.array([c.startswith(("SH60", "SZ00", "SZ30")) for c in codes], dtype=bool)
    base_px = np.linspace(10.0, 20.0, n_stocks, dtype=np.float32)
    drift = np.cumprod(1.0 + np.full((n_days, n_stocks), 0.002, dtype=np.float32), axis=0)
    raw_close = (base_px[None, :] * drift).astype(np.float32)
    raw_open = raw_close.copy()
    raw_high = (raw_close * 1.01).astype(np.float32)
    raw_low = (raw_close * 0.99).astype(np.float32)
    amt = np.full((n_days, n_stocks), 5e7, dtype=np.float32)
    ind_map = np.tile(np.array([1, 1, 2, 3, 2, 4], dtype=np.float32)[:n_stocks], (n_days, 1))
    return FastMarketStore(
        cal=cal,
        codes=codes,
        is_star=is_star,
        is_mc=is_mc,
        raw_open=raw_open,
        raw_close=raw_close,
        raw_high=raw_high,
        raw_low=raw_low,
        adj_open=raw_open.copy(),
        adj_close=raw_close.copy(),
        vol_shares=(amt / raw_close).astype(np.float32),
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
        last_valid_idx=np.full(n_stocks, n_days - 1, dtype=np.int32),
        pit_bps=None,
        pit_roe=None,
        pit_ann_rev=None,
        pit_ann_np=None,
        industry_map=ind_map,
        benchmarks=pd.DataFrame({"SH000300": np.ones(n_days)}, index=cal),
        regime_ext=None,
        etfs=None,
    )


def test_star_and_main_integer_lot_sizing() -> None:
    # Main board: 100-share lots
    qty, notl, comm = calc_buy_lot_qty(False, 10_000.0, 23.0, buy_comm_rate=0.00011, min_comm=5.0)
    assert qty == 400
    assert notl + comm <= 10_000.0 + 1e-9
    assert comm == 5.0
    # STAR board: 200-share min + 1-share increment
    qty_s, notl_s, comm_s = calc_buy_lot_qty(True, 10_000.0, 30.0, buy_comm_rate=0.00011, min_comm=5.0)
    assert qty_s >= 200 and qty_s == 333
    assert notl_s + comm_s <= 10_000.0 + 1e-9
    # Unaffordable STAR (<200 shares) -> 0
    qty_s0, _, _ = calc_buy_lot_qty(True, 5_000.0, 30.0, buy_comm_rate=0.00011, min_comm=5.0)
    assert qty_s0 == 0
    assert calc_sell_lot_qty(True, 50.0, 250.0) == 0.0
    assert calc_sell_lot_qty(True, 200.0, 250.0) == 250.0  # odd-lot remainder < 200 sells all


def test_single_sided_veto_and_industry_cap_enforced() -> None:
    store = _make_synthetic_store(n_days=25, n_stocks=6)
    n_days, n_st = store.raw_close.shape
    scores = np.tile(np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float32), (n_days, 1))
    elig = np.ones((n_days, n_st), dtype=bool)
    veto = np.zeros((n_days, n_st), dtype=bool)
    veto[:, 0] = True  # Hard veto stock 0 (highest score)

    # Stock 0 (ind 1) is hard-vetoed; stocks 1,2,3,4 have industries [1, 2, 3, 2] -> stock 4 hits max_per_ind=1!
    pspec = Stage6PortfolioSpec(mode="buffer", top_k=4, hold_buffer=6, rebal_freq=5, rebal_harvest_band=0.0, max_per_ind=1)
    cfg = Stage6SimConfig(capital=250_000.0, start_date=str(store.cal[1].date()), end_date=str(store.cal[-1].date()), def_mode="none_cash")
    res = run_stage6_lot_sim(store, scores, elig, elig, pspec, cfg, veto_mask_np=veto)
    assert res["stats"]["ind_cap_skips"] >= 1
    assert res["nav"].iloc[-1] > 240_000.0
    assert np.isfinite(res["nav"]).all()


def test_open_limit_up_and_limit_down_locks() -> None:
    store = _make_synthetic_store(n_days=20, n_stocks=4)
    # Lock stock 0 limit-up on day 1 so it cannot be bought
    store.limit_up_open[1, 0] = True
    scores = np.tile(np.array([10.0, 5.0, 4.0, 3.0], dtype=np.float32), (20, 1))
    elig = np.ones((20, 4), dtype=bool)
    pspec = Stage6PortfolioSpec(mode="buffer", top_k=2, hold_buffer=4, rebal_freq=5, rebal_harvest_band=0.0)
    cfg = Stage6SimConfig(capital=250_000.0, start_date=str(store.cal[1].date()), end_date=str(store.cal[-1].date()), def_mode="none_cash")
    res = run_stage6_lot_sim(store, scores, elig, elig, pspec, cfg)
    assert res["stats"]["lim_up_skips"] >= 1


def test_truncation_invariance_synthetic() -> None:
    store_full = _make_synthetic_store(n_days=30, n_stocks=6)
    cut = 18
    store_cut = _make_synthetic_store(n_days=cut, n_stocks=6)
    scores_f = np.tile(np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float32), (30, 1))
    scores_c = scores_f[:cut].copy()
    elig_f = np.ones((30, 6), dtype=bool)
    elig_c = elig_f[:cut].copy()
    pspec = Stage6PortfolioSpec(mode="buffer", top_k=3, hold_buffer=6, rebal_freq=5, rebal_harvest_band=0.20, max_per_ind=1)
    r_full = run_stage6_lot_sim(
        store_full, scores_f, elig_f, elig_f, pspec,
        Stage6SimConfig(capital=250_000.0, start_date=str(store_full.cal[1].date()), end_date=str(store_full.cal[-1].date()), def_mode="none_cash"),
    )
    r_cut = run_stage6_lot_sim(
        store_cut, scores_c, elig_c, elig_c, pspec,
        Stage6SimConfig(capital=250_000.0, start_date=str(store_cut.cal[1].date()), end_date=str(store_cut.cal[-1].date()), def_mode="none_cash"),
    )
    diff = (r_full["nav"].reindex(r_cut["nav"].index) - r_cut["nav"]).abs().max()
    assert float(diff) == 0.0


def test_14_fold_purge_guard_and_sha256_contract() -> None:
    # Import fold builder once colab_trainer is present
    from cn_limit_lab.stage6.colab_trainer import build_cn_stage6_14_folds

    cal = pd.bdate_range("2019-01-02", "2026-12-24")
    folds_5d = build_cn_stage6_14_folds(cal, label_horizon_td=5, min_purge_td=8)
    folds_10d = build_cn_stage6_14_folds(cal, label_horizon_td=10, min_purge_td=14)
    assert len(folds_5d) == 14
    assert len(folds_10d) == 14
    for f in folds_5d:
        assert f["train_valid_td_gap"] >= 8
        assert f["valid_test_td_gap"] >= 8
        assert f["train_label_end_idx"] < f["valid_start_idx"]
        assert f["valid_label_end_idx"] < f["test_start_idx"]
    for f in folds_10d:
        assert f["train_valid_td_gap"] >= 14
        assert f["valid_test_td_gap"] >= 14
        assert f["train_label_end_idx"] < f["valid_start_idx"]
        assert f["valid_label_end_idx"] < f["test_start_idx"]


def test_is_only_audit_guard_and_popularity_exclusion() -> None:
    from cn_limit_lab.stage6.colab_trainer import resolve_stage6_ap_features_is_only

    cols = {"date", "code", "pit_fcf_yield", "margin_chg_20d", "popularity_rank", "pop_score", "pit_quality_veto_cn"}
    with pytest.raises(RuntimeError, match="non-IS"):
        resolve_stage6_ap_features_is_only(cols, {"is_end_date": "2024-12-31", "features": {}})

    res = resolve_stage6_ap_features_is_only(
        cols,
        {
            "is_end_date": "2022-12-30",
            "features": {
                "pit_fcf_yield": {"icir": 0.65},
                "margin_chg_20d": {"icir": -0.45},
                "popularity_rank": {"icir": 2.50},
            },
        },
    )
    sel_names = [c for c, _ in res["selected_ap_features"]]
    assert "pit_fcf_yield" in sel_names
    assert "margin_chg_20d" in sel_names
    assert "popularity_rank" not in sel_names
    assert "pop_score" not in sel_names
    assert "pit_quality_veto_cn" in res["veto_cols"]


def test_frozen_config_sha256_and_oos_touched_guard(tmp_path: Path) -> None:
    from cn_limit_lab.stage6.evaluate import load_and_verify_frozen_is_config, write_frozen_is_config

    p = tmp_path / "frozen.json"
    doc = write_frozen_is_config({"m3": {"w": 0.5}}, {"ok": True}, [], out_path=p)
    loaded = load_and_verify_frozen_is_config(p)
    assert loaded["sha256"] == doc["sha256"]
    assert loaded["oos_touched"] is False

    # Tamper body -> must raise SHA-256 mismatch
    tampered = dict(loaded)
    tampered["config_body"] = {"m3": {"w": 0.9}}
    p.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        load_and_verify_frozen_is_config(p)

    # Set oos_touched=True -> must raise
    bad_oos = dict(doc)
    bad_oos["oos_touched"] = True
    p.write_text(json.dumps(bad_oos), encoding="utf-8")
    with pytest.raises(RuntimeError, match="oos_touched"):
        load_and_verify_frozen_is_config(p)


def test_colab_release_only_deletes_own_runtime_and_handles_api_failure(tmp_path: Path) -> None:
    from cn_limit_lab.stage6.colab_trainer import _release_stage6_colab_runtime

    class _MockColabMgr:
        def __init__(self, fail_get: bool = False) -> None:
            self.fail_get = fail_get
            self.deleted: list[str] = []
            self.runtimes = [
                {"name": "projects/p/locations/us/runtimes/own-rt-123"},
                {"name": "projects/p/locations/us/runtimes/other-job-999"},
            ]

        def release(self) -> bool:
            return True

        def _colab_api(self, method: str, path: str) -> dict:
            if method == "GET":
                if self.fail_get:
                    raise RuntimeError("transient network error")
                return {"runtimes": list(self.runtimes)}
            if method == "DELETE":
                self.deleted.append(path)
                self.runtimes = [r for r in self.runtimes if r["name"] not in path]
                return {}
            return {}

    # 1. Must delete ONLY own runtime and leave unrelated runtime untouched
    mgr = _MockColabMgr(fail_get=False)
    proof = _release_stage6_colab_runtime(mgr, "projects/p/locations/us/runtimes/own-rt-123", tmp_path)
    assert len(mgr.deleted) == 1
    assert "own-rt-123" in mgr.deleted[0]
    assert len(mgr.runtimes) == 1 and "other-job-999" in mgr.runtimes[0]["name"]
    assert proof["own_runtime_active"] is False
    assert (tmp_path / "colab_release_proof.json").is_file()

    # 2. Must still write proof JSON and NOT raise/mask original exception when GET fails
    mgr_err = _MockColabMgr(fail_get=True)
    proof_err = _release_stage6_colab_runtime(
        mgr_err, "projects/p/locations/us/runtimes/own-rt-123", tmp_path, had_active_exc=True
    )
    assert proof_err["active_runtimes"] is None
    assert len(proof_err["cleanup_errors"]) >= 1
    assert (tmp_path / "colab_release_proof.json").is_file()


def test_multi_pillar_delist_with_nan_open_keeps_nav_finite() -> None:
    from cn_limit_lab.micro_limit.micro_limit_engine import ETFPanelStore
    from cn_limit_lab.stage6.multi_pillar import (
        EquitySleeveInput,
        MultiPillarSimConfig,
        run_supercore_multi_pillar_lot_sim,
    )

    store = _make_synthetic_store(n_days=25, n_stocks=4)
    # Stock 0 halts permanently from day 6 onward with NaN OHLC and 0 turnover;
    # settles causally after max_consec_halted_days=5 consecutive halted trading sessions
    store.adj_open[6:, 0] = np.nan
    store.raw_open[6:, 0] = np.nan
    store.adj_close[6:, 0] = np.nan
    store.raw_close[6:, 0] = np.nan
    store.amount_yuan[6:, 0] = 0.0

    n_days, n_st = store.raw_close.shape
    etf_px = np.full((n_days, 1), 100.0, dtype=np.float64)
    store.etfs = ETFPanelStore(
        cal=store.cal,
        codes=["SH511010"],
        raw_open=etf_px.copy(),
        raw_close=etf_px.copy(),
        adj_open=etf_px.copy(),
        adj_close=etf_px.copy(),
        amount_yuan=np.full((n_days, 1), 1e8, dtype=np.float64),
        adj_close_df=pd.DataFrame({"SH511010": etf_px[:, 0]}, index=store.cal),
    )
    scores = np.tile(np.array([10.0, 5.0, 4.0, 3.0], dtype=np.float32), (n_days, 1))
    elig = np.ones((n_days, n_st), dtype=bool)
    pspec = Stage6PortfolioSpec(mode="buffer", top_k=2, hold_buffer=4, rebal_freq=5, rebal_harvest_band=0.0)
    sleeve = EquitySleeveInput(
        name="test_s",
        score_np=scores,
        buy_elig_np=elig,
        hold_elig_np=elig,
        pspec=pspec,
        exposure_s=pd.Series(1.0, index=store.cal),
    )
    cfg = MultiPillarSimConfig(
        capital=500_000.0,
        start_date=str(store.cal[1].date()),
        end_date=str(store.cal[-1].date()),
        delist_haircut=0.20,
        max_consec_halted_days=5,
    )
    res = run_supercore_multi_pillar_lot_sim(
        store,
        [sleeve],
        {"test_s": 0.80},
        np.ones((n_days, 1), dtype=np.float64),
        cfg,
    )
    assert np.isfinite(res["nav"]).all()
    assert res["stats"]["delist_closes"] == 1
    assert float(res["nav"].iloc[-1]) > 400_000.0


def test_is_only_ic_diag_clamps_label_exit_dates() -> None:
    from cn_limit_lab.stage6.colab_trainer import _is_only_ic_diag

    dates = pd.bdate_range("2022-01-03", "2023-02-15")
    rows = []
    for d in dates:
        for i in range(40):
            rows.append({"date": d, "pred": float(i), "y_10d_open": float(i) * 0.001})
    df = pd.DataFrame(rows)
    res = _is_only_ic_diag(df, "pred", "y_10d_open", is_end="2022-12-30")
    total_is_days = int((dates <= pd.Timestamp("2022-12-30")).sum())
    assert res["IS_n_days"] == total_is_days - 11
    assert res["IS_ic"] > 0.99


