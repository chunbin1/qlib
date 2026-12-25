"""Adversarial PIT, Pessimistic 5m IB-TRAIL, Zero-NaN 5-Seed Gate, IS-Freeze & Post-Close Idempotency Tests for V2.5.

All tests execute strictly inside `tmp_path` and NEVER write to `~/.qlib` or any production directory.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pytest
import torch

US_CENTURION_DIR = Path(__file__).resolve().parents[1]
V25_SCRIPT = US_CENTURION_DIR / "experiments" / "stage4_vanguard_v25.py"


def _load_v25() -> Any:
    spec = importlib.util.spec_from_file_location("stage4_vanguard_v25", str(V25_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["stage4_vanguard_v25"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_pessimistic_5m_ib_exit_ordering_gap_through_and_fat_tail() -> None:
    m = _load_v25()
    spec_be = m.IBExitSpec("be_a40_f05", "breakeven", 0.04, 0.005, 0.0, 0.0)
    spec_tr = m.IBExitSpec("tr_a40_t20", "pct_trail", 0.04, 0.020, 0.0, -1.0)
    t_arr = np.array(["09:40", "09:45", "09:50", "09:55"])
    v_arr = np.array([1000.0, 1000.0, 1000.0, 1000.0])

    # 1. SHORT same-bar conflict: open=100, low=95 (+5% profit >= 4% arm), high=103.5 (>= +3% stop=103)
    # Pessimistic rule MUST check stop FIRST -> -3.0%, NEVER breakeven profit!
    ret = m.simulate_bar_by_bar_ib_exit(
        np.array([100.0, 99.0]),
        np.array([103.5, 99.5]),
        np.array([95.0, 98.0]),
        np.array([97.0, 98.5]),
        v_arr[:2], t_arr[:2], start_idx=0, stop_pct=0.03, spec=spec_be, side="SHORT",
    )
    assert pytest.approx(ret, abs=1e-9) == -0.03

    # 2. LONG same-bar conflict: open=100, high=106 (+6% >= 4% arm), low=96.5 (<= -3% stop=97) -> -3.0%
    ret_l = m.simulate_bar_by_bar_ib_exit(
        np.array([100.0, 101.0]),
        np.array([106.0, 102.0]),
        np.array([96.5, 100.0]),
        np.array([103.0, 101.5]),
        v_arr[:2], t_arr[:2], start_idx=0, stop_pct=0.03, spec=spec_tr, side="LONG",
    )
    assert pytest.approx(ret_l, abs=1e-9) == -0.03

    # 3. SHORT armed on bar 0 (low=95 -> +5% >= 4% arm, eff_stop tightened to 99.5 = +0.5% profit).
    # Bar 1 gaps UP open=101.0 above eff_stop=99.5 -> MUST gap-through fill at worse open=101.0 (-1.0%)!
    ret_gap = m.simulate_bar_by_bar_ib_exit(
        np.array([100.0, 101.0, 90.0]),
        np.array([100.5, 101.5, 91.0]),
        np.array([95.0, 98.0, 88.0]),
        np.array([96.0, 99.0, 89.0]),
        v_arr[:3], t_arr[:3], start_idx=0, stop_pct=0.03, spec=spec_be, side="SHORT",
    )
    assert pytest.approx(ret_gap, abs=1e-9) == -0.01

    # 4. SHORT intra-bar arm + violent reversal: bar 0 drops to low=95 (arms eff_stop=99.5) and closes at 99.8 (>= 99.5)
    # Pessimistic Step 3 MUST exit at bar 0 close 99.8 (+0.2%), NOT ride to bar 1 low=88!
    ret_rev = m.simulate_bar_by_bar_ib_exit(
        np.array([100.0, 99.0]),
        np.array([100.5, 99.2]),
        np.array([95.0, 88.0]),
        np.array([99.8, 89.0]),
        v_arr[:2], t_arr[:2], start_idx=0, stop_pct=0.03, spec=spec_be, side="SHORT",
    )
    assert pytest.approx(ret_rev, abs=1e-9) == 0.002

    # 5. SHORT fat-tail preservation for breakeven: drops 95 -> 92 -> 88 without bouncing to 99.5 -> captures full +12%!
    ret_fat = m.simulate_bar_by_bar_ib_exit(
        np.array([100.0, 95.5, 92.5]),
        np.array([100.2, 97.5, 94.0]),
        np.array([95.0, 92.0, 87.5]),
        np.array([95.5, 92.5, 88.0]),
        v_arr[:3], t_arr[:3], start_idx=0, stop_pct=0.03, spec=spec_be, side="SHORT",
    )
    assert pytest.approx(ret_fat, abs=1e-9) == 0.12

    # 6. SHORT pct_trail checks prior trail BEFORE updating trough on bar 1:
    # Bar 0: low=95 (+5% >= 4%) -> trail = 95 * 1.02 = 96.90; close=95.5 (<96.9).
    # Bar 1: open=96.0, high=97.0 (>=96.90!), low=90.0 -> MUST hit trail 96.90 (+3.1%), NEVER update trough to 90 first!
    ret_tr_order = m.simulate_bar_by_bar_ib_exit(
        np.array([100.0, 96.0, 89.0]),
        np.array([100.2, 97.0, 90.0]),
        np.array([95.0, 90.0, 88.0]),
        np.array([95.5, 90.5, 88.5]),
        v_arr[:3], t_arr[:3], start_idx=0, stop_pct=0.03, spec=spec_tr, side="SHORT",
    )
    assert pytest.approx(ret_tr_order, abs=1e-9) == 0.031


def test_cost_aware_topk_loss_and_5seed_gate_zero_nan_under_degenerate_batches(tmp_path: Path) -> None:
    m = _load_v25()

    # 1. Degenerate batch: ALL days have only 1 valid event (cnt == 1) -> previously caused sqrt(0) NaN!
    score = torch.randn((8, 5), requires_grad=True)
    y = torch.randn((8, 5)) * 0.01
    vm = torch.zeros((8, 5), dtype=torch.bool)
    vm[:, 0] = True
    loss = m.cost_aware_topk_loss_v25(score, y, vm)
    assert torch.isfinite(loss)
    loss.backward()
    assert score.grad is not None and torch.isfinite(score.grad).all()

    # 2. Degenerate batch: single-day mini-batch (B == 1) & zero-variance returns (var == 0)
    score_1 = torch.randn((1, 4), requires_grad=True)
    y_1 = torch.full((1, 4), 0.005)
    vm_1 = torch.tensor([[True, True, False, False]])
    loss_1 = m.cost_aware_topk_loss_v25(score_1, y_1, vm_1)
    assert torch.isfinite(loss_1)
    loss_1.backward()
    assert score_1.grad is not None and torch.isfinite(score_1.grad).all()

    # 3. Full 5-seed train on sparse dataset where 60% of days have cnt==1 and T % 64 == 1!
    rng = np.random.default_rng(123)
    dates = [f"202001{i:02d}" for i in range(1, 30)] + [f"202002{i:02d}" for i in range(1, 29)] + [f"202003{i:02d}" for i in range(1, 9)]
    # 29 + 28 + 8 = 65 days -> 65 % 64 == 1 guarantees a B==1 trailing mini-batch every epoch!
    rows = []
    for i, d in enumerate(dates):
        n_ev = 1 if (i % 5 != 0) else 3
        for k in range(n_ev):
            rows.append({"d": d, "sym": f"S{k}"})
    tr_df = pd.DataFrame(rows)
    te_df = pd.DataFrame([{"d": "20200401", "sym": "S0"}, {"d": "20200401", "sym": "S1"}, {"d": "20200402", "sym": "S0"}])
    x_tr = rng.uniform(-1, 1, size=(len(tr_df), 12)).astype(np.float32)
    x_te = rng.uniform(-1, 1, size=(len(te_df), 12)).astype(np.float32)
    mkt_tr = rng.normal(0, 1, size=(len(tr_df), 6)).astype(np.float32)
    mkt_te = rng.normal(0, 1, size=(len(te_df), 6)).astype(np.float32)
    y_tr = rng.normal(0.001, 0.02, size=len(tr_df)).astype(np.float32)

    save_pt = tmp_path / "gate_5s.pt"
    preds = m.train_5seed_gate_v25(
        tr_df, te_df, x_tr, x_te, mkt_tr, mkt_te, y_tr,
        torch.device("cpu"), epochs=4, save_path=save_pt,
    )
    assert np.isfinite(preds).all() and len(preds) == len(te_df)
    obj = torch.load(save_pt, map_location="cpu", weights_only=False)
    assert len(obj["states"]) == 5
    for st in obj["states"]:
        for pname, tensor in st.items():
            assert torch.isfinite(tensor).all(), f"Non-finite {pname}"


def test_is_selection_strictly_invariant_to_oos_poisoning_and_d1_merge_pit(tmp_path: Path) -> None:
    m = _load_v25()
    rng = np.random.default_rng(42)

    # 1. Verify D-1 shift on AlphaPilot stock panel prevents same-day leakage
    cal = ["20220103", "20220104", "20220105", "20220106"]
    ev = pd.DataFrame([{"d": d, "sym": "AAPL"} for d in cal])
    ap_stock = pd.DataFrame([
        {"date": pd.Timestamp("2022-01-03"), "symbol": "AAPL", "sue_std_8q": 1.1, "ins_csuite_dump_60d": 0.0},
        {"date": pd.Timestamp("2022-01-04"), "symbol": "AAPL", "sue_std_8q": 2.2, "ins_csuite_dump_60d": 1.0},
        {"date": pd.Timestamp("2022-01-05"), "symbol": "AAPL", "sue_std_8q": 3.3, "ins_csuite_dump_60d": 0.0},
        {"date": pd.Timestamp("2022-01-06"), "symbol": "AAPL", "sue_std_8q": 4.4, "ins_csuite_dump_60d": 1.0},
    ])
    ap_p = tmp_path / "ap_stock.parquet"
    ap_stock.to_parquet(ap_p, index=False)
    merged, meta = m.merge_orthogonal_d1_panels(
        ev, opt_iv_path=None, market_opt_iv_path=None, alphapilot_stock_path=ap_p,
        calendar_dates=cal, shift_alphapilot_stock_d1=True,
    )
    assert "sue_std_8q" in meta["alphapilot_stock_attached"]
    # On 20220103 -> NaN (no prior day); on 20220104 -> 1.1 (strictly D-1 = 20220103!)
    assert pd.isna(merged.loc[merged["d"] == "20220103", "sue_std_8q"].iloc[0])
    assert pytest.approx(float(merged.loc[merged["d"] == "20220104", "sue_std_8q"].iloc[0]), abs=1e-5) == 1.1
    assert pytest.approx(float(merged.loc[merged["d"] == "20220106", "sue_std_8q"].iloc[0]), abs=1e-5) == 3.3

    # 2. Verify IS exit/domain/threshold selection is 100% invariant to adversarial OOS (>= 20230101) poisoning
    dates = [d.strftime("%Y%m%d") for d in pd.bdate_range("2021-01-04", "2024-06-28")]
    rows = []
    for d in dates:
        for k, sym in enumerate(("AAPL", "MSFT", "NVDA", "META")):
            is_lg = k % 2 == 0
            rows.append({
                "d": d, "sym": sym, "open_0940": 100.0, "vol20": 0.02, "dv20": 9e7,
                "gap": 0.01 if is_lg else 0.05, "gap_z": 0.5 if is_lg else 2.8,
                "rvol5": 2.0, "cloc5": 0.80 if is_lg else 0.15,
                "b1_ret": 0.005 if is_lg else -0.004,
                "pre_cnt": 2.0 if is_lg else 0.0, "pre_qm": 0.50 if is_lg else 0.0,
                "pre_qmin": 0.20 if is_lg else 0.0, "pre_qmax": 0.60 if is_lg else 0.0,
                "pre_earn": 1.0 if is_lg else 0.0,
                "mom_5d": -0.02 if is_lg else 0.04, "pos_20d": 0.15 if is_lg else 0.85,
                "opt_vrp": 2.5, "is_event_0940": True, "news_ok": True,
                "pred_cat_short": float(rng.normal(0.003, 0.005)),
                "pred_lgb_short": float(rng.normal(0.003, 0.005)),
                "pred_gate_short": float(rng.normal(0.003, 0.005)),
                "pred_cat_long": float(rng.normal(0.004, 0.005)),
                "pred_lgb_long": float(rng.normal(0.004, 0.005)),
                "pred_gate_long": float(rng.normal(0.004, 0.005)),
                "ret_sh_ib_hold_1555": float(rng.normal(0.0040, 0.015)),
                "ret_sh_ib_be_a50_f10": float(rng.normal(0.0055, 0.011)),
                "ret_lg_ib_hold_1555": float(rng.normal(0.0030, 0.015)),
                "ret_lg_ib_be_a50_f10": float(rng.normal(0.0050, 0.010)),
            })
    wf = pd.DataFrame(rows)
    grid = (m.EXIT_SPEC_BY_NAME["hold_1555"], m.EXIT_SPEC_BY_NAME["be_a50_f10"])
    wf_poison = wf.copy()
    oos_m = wf_poison["d"] >= "20230101"
    for c in ("ret_sh_ib_hold_1555", "ret_sh_ib_be_a50_f10", "ret_lg_ib_hold_1555", "ret_lg_ib_be_a50_f10"):
        wf_poison.loc[oos_m, c] = -0.99 if "be_a50" in c else 0.99
    for c in ("pred_cat_short", "pred_lgb_short", "pred_gate_short", "pred_cat_long", "pred_lgb_long", "pred_gate_long"):
        wf_poison.loc[oos_m, c] = 999.0

    assert m.select_is_exit_and_domain_v25(wf, grid) == m.select_is_exit_and_domain_v25(wf_poison, grid)
    t_clean = m.select_is_ml_thresholds_v25(wf, short_ret_col="ret_sh_ib_be_a50_f10", long_ret_col="ret_lg_ib_be_a50_f10", long_domain="catrev_optvrp")
    t_poison = m.select_is_ml_thresholds_v25(wf_poison, short_ret_col="ret_sh_ib_be_a50_f10", long_ret_col="ret_lg_ib_be_a50_f10", long_domain="catrev_optvrp")
    assert t_clean == t_poison

    # 3. Verify compute_causal_expanding_ml_z refuses NaN prediction columns (never silently masks as 0!)
    wf_nan = wf.copy()
    wf_nan["pred_gate_long"] = np.nan
    with pytest.raises(ValueError, match="no finite values"):
        m.compute_causal_expanding_ml_z(wf_nan, ("pred_cat_long", "pred_lgb_long", "pred_gate_long"))


def test_post_close_incremental_appender_idempotent_and_exact_causal(tmp_path: Path) -> None:
    m = _load_v25()
    rng = np.random.default_rng(77)

    # Create a tiny synthetic enriched panel and run 1-fold smoke training inside tmp_path
    dates = [d.strftime("%Y%m%d") for d in pd.bdate_range("2022-01-03", "2023-03-31")]
    rows = []
    for d in dates:
        for k, sym in enumerate(("AAPL", "MSFT", "NVDA", "AMD", "META", "TSLA")):
            is_lg = k % 2 == 0
            jit = float(rng.normal(0.0, 0.15))
            rows.append({
                "d": d, "sym": sym, "open_1d": 100.0, "open_0940": 100.5, "prev_c": 99.0,
                "vol20": 0.02 + 0.002 * (k % 3), "dv20": 8e7 + 1e7 * k, "beta60": 1.0 + 0.1 * k, "rvol5": 2.0 + abs(jit),
                "gap": (0.01 + 0.003 * k) if is_lg else (0.05 + 0.005 * k),
                "gap_z": (0.5 + 0.2 * k + jit) if is_lg else (3.2 + 0.2 * k + jit),
                "cloc5": (0.75 + 0.05 * (k % 3)) if is_lg else (0.15 + 0.05 * (k % 3)),
                "b1_ret": (0.006 + 0.001 * k) if is_lg else (-0.005 - 0.001 * k),
                "b1_z": (0.30 + 0.1 * k + jit) if is_lg else (-0.25 - 0.1 * k + jit),
                "rel_b1": (0.005 + 0.001 * k) if is_lg else (-0.004 - 0.001 * k),
                "mkt_b1": 0.001 + 0.001 * jit,
                "mom_5d": (-0.02 - 0.005 * k) if is_lg else (0.04 + 0.005 * k),
                "mom_20d": (-0.03 - 0.005 * k) if is_lg else (0.05 + 0.005 * k),
                "mom_60d": 0.02 + 0.01 * jit,
                "pos_20d": (0.12 + 0.03 * (k % 3)) if is_lg else (0.85 + 0.03 * (k % 3)), "tug_5d": jit,
                "fb_sent_20d": 0.1 + 0.05 * jit, "earn_pead_score": 0.1 * k,
                "m5_late_early_diff_20d_fill": jit * 0.01, "m5_amihud_20d_fill": abs(jit) * 0.01,
                "pre_cnt": (2.0 + (k % 2)) if is_lg else 0.0,
                "pre_qm": (0.50 + 0.05 * k) if is_lg else 0.0,
                "pre_qmin": (0.20 + 0.03 * k) if is_lg else 0.0, "pre_qmax": (0.65 + 0.03 * k) if is_lg else 0.0,
                "pre_fbm": (0.45 + 0.04 * k) if is_lg else 0.0, "pre_earn": 1.0 if is_lg else 0.0, "pre_anal": float(k % 2),
                "spy_above_sma200": 0.02, "spy_mom_20d": 0.01, "spy_vol_20d": 0.012,
                "qqq_spy_rel_20d": 0.005, "spx_breadth_50": 0.60, "spx_cs_disp_20d": 0.02,
                "opt_vrp": 3.0, "opt_vix": 18.0, "opt_skew": 135.0,
                "opt_beta_dvix_60": -0.02 + 0.01 * jit, "opt_beta_skew_60": 0.01 + 0.01 * jit,
                "is_event_0940": True, "news_ok": True,
                "sh_0940_20": float(rng.normal(0.004, 0.012)),
                "lg_0940_20": float(rng.normal(0.004, 0.012)),
                **{f"ret_sh_ib_{s.name}": float(rng.normal(0.004, 0.012)) for s in m.V25_IB_EXIT_GRID if s.mode != "vwap"},
                **{f"ret_lg_ib_{s.name}": float(rng.normal(0.004, 0.012)) for s in m.V25_IB_EXIT_GRID if s.mode != "vwap"},
            })
    full_df = pd.DataFrame(rows)
    hist_df = full_df[full_df["d"] < "20230331"].copy()
    new_day_df = full_df[full_df["d"] == "20230331"].copy()

    enr_p = tmp_path / "enr.parquet"
    hist_df.to_parquet(enr_p, index=False)
    out_dir = tmp_path / "cache"
    models_dir = tmp_path / "models"

    m.run_v25_training_pipeline(
        enr_p, out_dir, models_dir,
        embargo_td=5, epochs=2, seeds=(42, 102), smoke_folds=1,
    )

    sig_before = pd.read_parquet(out_dir / "vanguard_intraday_signals.parquet")
    wf_before = pd.read_parquet(out_dir / "vanguard_preds_wf.parquet")

    # Append 20230331 twice to verify idempotency & zero mutation of prior history!
    r1 = m.append_post_close_intraday_day(new_day_df, out_dir=out_dir, models_dir=models_dir, include_long=True)
    wf_after1 = pd.read_parquet(out_dir / "vanguard_preds_wf.parquet")
    sig_after1 = pd.read_parquet(out_dir / "vanguard_intraday_signals.parquet")

    r2 = m.append_post_close_intraday_day(new_day_df, out_dir=out_dir, models_dir=models_dir, include_long=True)
    wf_after2 = pd.read_parquet(out_dir / "vanguard_preds_wf.parquet")
    sig_after2 = pd.read_parquet(out_dir / "vanguard_intraday_signals.parquet")

    assert r1["status"] == "ok" and r1 == r2
    assert len(wf_after1) == len(wf_before) + len(new_day_df)
    pd.testing.assert_frame_equal(wf_after1, wf_after2)
    pd.testing.assert_frame_equal(sig_after1, sig_after2)

    # Prior dates (< 20230331) MUST remain bit-identical!
    pd.testing.assert_frame_equal(
        sig_before.reset_index(drop=True),
        sig_after1[sig_after1["d"] < "20230331"].reset_index(drop=True),
    )

    # Verify causal ml_z on 20230331 matches full-table compute_causal_expanding_ml_z within <= 1e-6!
    z_full = m.compute_causal_expanding_ml_z(wf_after1, ("pred_cat_short", "pred_lgb_short", "pred_gate_short"))
    d_sig_sh = sig_after1[(sig_after1["d"] == "20230331") & (sig_after1["side"] == "SHORT")]
    if not d_sig_sh.empty:
        wf_day = wf_after1[wf_after1["d"] == "20230331"].copy()
        wf_day["z_ref"] = z_full.loc[wf_day.index]
        chk = d_sig_sh.merge(wf_day[["sym", "z_ref"]], on="sym")
        assert np.max(np.abs(chk["ml_z"].to_numpy() - chk["z_ref"].to_numpy())) <= 1e-6


def test_v25_short_excludes_all_slow_insider_features_and_short_only_smoke(tmp_path: Path) -> None:
    m = _load_v25()
    # 1. Verify resolve_v25_feature_lists strips ALL ins_* features from feats_short while retaining SUE/ATS/Opt-IV
    df_cols = pd.DataFrame(
        {
            "d": ["20240102", "20240103"],
            "sym": ["AAPL", "MSFT"],
            "gap_z": [2.5, 3.0],
            "opt_beta_skew_60": [0.1, -0.1],
            "opt_vix": [16.0, 17.0],
            "sue_std_8q": [1.2, -0.5],
            "ats_ratio_5_60": [0.3, -0.2],
            "pit_fragile_score": [0.0, 3.0],
            "ins_csuite_dump_60d": [0.0, 12.0],
            "ins_buy_owners_60d": [1.0, 0.0],
            "ins_cluster_buy_60d": [0.0, 0.0],
            "ins_csuite_buy_60d": [13.0, 0.0],
            "ins_net_dollar_to_dv_90d": [0.02, -0.05],
            "ins_dip_cluster_buy": [0.0, 0.0],
            "ins_officer_fresh_buy_decay": [1.1, 0.0],
            "mkt_b1": [0.001, -0.002],
        }
    )
    feats_short, feats_long, _ = m.resolve_v25_feature_lists(df_cols)
    assert not any(c.startswith("ins_") for c in feats_short), f"Leaked ins_* in feats_short: {feats_short}"
    for keep in ("opt_beta_skew_60", "sue_std_8q", "ats_ratio_5_60", "pit_fragile_score"):
        assert keep in feats_short
    # LONG retains AlphaPilot features cleanly
    assert "sue_std_8q" in feats_long

    # 2. 1-fold smoke test of run_v25_short_clean_training inside tmp_path
    rng = np.random.default_rng(99)
    dates = [d.strftime("%Y%m%d") for d in pd.bdate_range("2022-01-03", "2023-03-31")]
    rows = []
    for d in dates:
        for k, sym in enumerate(("AAPL", "MSFT", "NVDA", "AMD", "META", "TSLA")):
            jit = float(rng.normal(0.0, 0.15))
            rows.append({
                "d": d, "sym": sym, "open_1d": 100.0, "open_0940": 100.5, "prev_c": 99.0,
                "vol20": 0.02 + 0.002 * (k % 3), "dv20": 8e7 + 1e7 * k, "beta60": 1.0 + 0.1 * k, "rvol5": 2.0 + abs(jit),
                "gap": 0.05 + 0.005 * k, "gap_z": 3.2 + 0.2 * k + jit,
                "cloc5": 0.15 + 0.05 * (k % 3), "b1_ret": -0.005 - 0.001 * k,
                "b1_z": -0.25 - 0.1 * k + jit, "rel_b1": -0.004 - 0.001 * k, "mkt_b1": 0.001 * jit,
                "mom_5d": 0.04 + 0.005 * k, "mom_20d": 0.05 + 0.005 * k, "mom_60d": 0.02 + 0.01 * jit,
                "pos_20d": 0.85 + 0.02 * (k % 3), "tug_5d": jit,
                "fb_sent_20d": 0.1 + 0.05 * jit, "earn_pead_score": 0.1 * k,
                "m5_late_early_diff_20d_fill": jit * 0.01, "m5_amihud_20d_fill": abs(jit) * 0.01,
                "pre_cnt": 0.0, "pre_qm": 0.0, "pre_qmin": 0.0, "pre_qmax": 0.0,
                "pre_fbm": 0.0, "pre_earn": 0.0, "pre_anal": 0.0,
                "spy_mom_20d": 0.01, "spy_vol_20d": 0.012, "qqq_spy_rel_20d": 0.005,
                "spx_breadth_50": 0.60, "spx_cs_disp_20d": 0.02,
                "opt_vrp": 3.0, "opt_vix": 18.0, "opt_beta_skew_60": 0.01 + 0.01 * jit,
                "sue_std_8q": float(rng.normal(0.0, 1.0)),
                "ats_ratio_5_60": float(rng.normal(0.0, 0.5)),
                "pit_fragile_score": float(k % 4),
                "ins_buy_owners_60d": float(k % 3),
                "ins_cluster_buy_60d": float(k % 2),
                "ins_csuite_buy_60d": float(10.0 * (k % 2)),
                "ins_csuite_dump_60d": float(12.0 * ((k + 1) % 2)),
                "ins_net_dollar_to_dv_90d": 0.01 * jit,
                "ins_dip_cluster_buy": float(k % 2),
                "is_event_0940": True, "news_ok": True,
                "sh_0940_20": float(rng.normal(0.004, 0.012)),
                "ret_sh_ib_be_a50_f10": float(rng.normal(0.005, 0.011)),
            })
    enr_p = tmp_path / "enr_short.parquet"
    pd.DataFrame(rows).to_parquet(enr_p, index=False)
    out_dir = tmp_path / "short_out"
    models_dir = tmp_path / "short_models"

    diag = m.run_v25_short_clean_training(
        enr_p, out_dir, models_dir, embargo_td=5, epochs=2, seeds=(42, 102), smoke_folds=1
    )
    assert diag["n_ins_feats_short"] == 0
    assert not any(c.startswith("ins_") for c in diag["feats_short"])
    assert (out_dir / "v25_short_clean_preds_wf.parquet").is_file()
    assert (out_dir / "v25_short_clean_diagnostics.json").is_file()
    for fn in ("vanguard_v25_short_lgb.txt", "vanguard_v25_short_cat.cbm", "vanguard_v25_short_gate_5s.pt", "vanguard_v25_live_meta.json"):
        assert (models_dir / fn).is_file()


def test_morning_0935_v25_short_and_fail_closed(tmp_path: Path, monkeypatch) -> None:
    """Offline test for daily_refresh.run_morning_0935(use_v25_short=True): D-1 merge, scaling, and fail-closed checks."""
    import json
    import torch
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    import us_centurion.daily_refresh as dr

    m = _load_v25()
    base_feats = [
        "gap", "gap_z", "abs_gap_z", "b1_ret", "b1_z", "rel_b1", "rvol5", "cloc5",
        "vol20", "log_dv20", "beta60", "pre_cnt", "pre_qm", "pre_qmin", "pre_qmax", "mom_5d", "pos_20d",
    ]
    base_mkt = ["spy_mom_20d", "spy_vol_20d", "qqq_spy_rel_20d", "spx_breadth_50", "spx_cs_disp_20d", "mkt_b1"]
    feats_short = base_feats + ["opt_beta_dvix_60", "sue_std_8q"]
    mkt_cols = base_mkt + ["opt_vix", "yc_2s10s"]
    mkt_scale = [1.0] * len(base_mkt) + [20.0, 1.0]

    # Build tiny synthetic models in isolated supercore_models dir
    rng = np.random.default_rng(7)
    x_tr = rng.normal(0.0, 1.0, size=(32, len(feats_short))).astype(np.float32)
    y_tr = (0.01 * x_tr[:, 0] + rng.normal(0.0, 0.005, size=32)).astype(np.float32)

    sc_models = tmp_path / "sc_models"
    sc_models.mkdir()
    lgb_m = lgb.train({"objective": "regression", "verbose": -1, "num_leaves": 4}, lgb.Dataset(x_tr, label=y_tr), num_boost_round=4)
    lgb_m.save_model(str(sc_models / "vanguard_v25_short_lgb.txt"))
    cat_m = CatBoostRegressor(iterations=4, depth=2, verbose=False, random_seed=7, allow_writing_files=False)
    cat_m.fit(x_tr, y_tr)
    cat_m.save_model(str(sc_models / "vanguard_v25_short_cat.cbm"))
    net = m.CenturionEventGateNet(len(feats_short), len(mkt_cols), d_model=32, nhead=4, dropout=0.25)
    torch.save({"d_feat": len(feats_short), "d_mkt": len(mkt_cols), "states": [net.state_dict()]}, sc_models / "vanguard_v25_short_gate_5s.pt")
    (sc_models / "vanguard_v25_live_meta.json").write_text(
        json.dumps({
            "feats_short": feats_short,
            "mkt_cols": mkt_cols,
            "mkt_scale_div": mkt_scale,
            "ml_thr_short": -9.0,
            "short_exit": {"name": "be_a50_f10", "arm1": 0.05, "param1": 0.01},
        }),
        encoding="utf-8",
    )

    # Build isolated supercore_cache internal D-1 panels (pre-populated with effective date 2026-12-23 from 2026-12-22 EOD)
    sc_cache = tmp_path / "sc_cache"
    internal = sc_cache / "internal"
    internal.mkdir(parents=True)
    hub_dir = tmp_path / "hub"
    (hub_dir / "silver" / "regime").mkdir(parents=True)

    hist_rows = []
    for k in range(15):
        dk = f"202612{k + 1:02d}"
        for s_i in range(4):
            hist_rows.append({"d": dk, "sym": f"S{s_i}", "pred_cat_short": 0.001 * s_i, "pred_lgb_short": 0.001 * s_i, "pred_gate_short": 0.001 * s_i})
    pd.DataFrame(hist_rows).to_parquet(internal / "v25_short_wf_hist.parquet", index=False)
    pd.DataFrame([
        {"date": pd.Timestamp("2026-12-22"), "symbol": "S0", "opt_beta_dvix_60": 0.99},
        {"date": pd.Timestamp("2026-12-23"), "symbol": "S0", "opt_beta_dvix_60": 0.15},
        {"date": pd.Timestamp("2026-12-23"), "symbol": "S1", "opt_beta_dvix_60": -0.10},
    ]).to_parquet(internal / "opt_iv_stock_d1.parquet", index=False)
    pd.DataFrame([
        {"date": pd.Timestamp("2026-12-22"), "symbol": "S0", "sue_std_8q": 9.9},
        {"date": pd.Timestamp("2026-12-23"), "symbol": "S0", "sue_std_8q": 1.2},
        {"date": pd.Timestamp("2026-12-23"), "symbol": "S1", "sue_std_8q": -0.8},
    ]).to_parquet(internal / "alphapilot_stock_orth_d1.parquet", index=False)
    # Hub market_opt_iv_d1 only goes up to 2026-12-22; internal/market_opt_iv_d1 has 2026-12-23 true D-1 row and must take precedence
    pd.DataFrame({"opt_vix": [25.0]}, index=pd.DatetimeIndex([pd.Timestamp("2026-12-22")], name="date")).to_parquet(
        hub_dir / "silver" / "regime" / "market_opt_iv_d1.parquet"
    )
    pd.DataFrame([{"date": pd.Timestamp("2026-12-22"), "opt_vix": 25.0}, {"date": pd.Timestamp("2026-12-23"), "opt_vix": 18.0}]).to_parquet(
        internal / "market_opt_iv_d1.parquet", index=False
    )
    pd.DataFrame([{"date": pd.Timestamp("2026-12-22"), "yc_2s10s": 0.10}, {"date": pd.Timestamp("2026-12-23"), "yc_2s10s": 0.35}]).to_parquet(
        internal / "market_treasury_macro_d1.parquet", index=False
    )

    # Build live 09:35 bars JSON for 2026-12-23 (next morning after 2026-12-22 post_close)
    cent_cache = tmp_path / "cent_cache"
    cent_cache.mkdir()
    bars = []
    for _s_i, sym in enumerate(("S0", "S1")):
        row = {c: 0.0 for c in base_feats + base_mkt}
        row.update({
            "sym": sym, "bar_date": "2026-12-23", "prev_feature_date": "2026-12-22",
            "open_1d": 100.0, "open_0940": 102.0, "gap": 0.05, "gap_z": 3.5, "vol20": 0.02,
            "dv20": 1e8, "rvol5": 2.5, "b1_ret": -0.01, "pre_cnt": 0, "pre_qm": 0.0, "pre_qmin": 0.0,
            "pre_qmax": 0.0, "mom_5d": 0.05, "pos_20d": 0.8, "cloc5": 0.2, "is_event_0940": True, "news_ok": True,
        })
        bars.append(row)
    bars_p = tmp_path / "bars_20261223.json"
    bars_p.write_text(json.dumps(bars), encoding="utf-8")

    monkeypatch.setattr(dr, "CACHE_DIR", cent_cache)
    monkeypatch.setattr(dr, "SUPERCORE_CACHE_DIR", sc_cache)
    monkeypatch.setattr(dr, "SUPERCORE_MODELS_DIR", sc_models)
    monkeypatch.setattr(dr, "US_HUB_V1_DIR", hub_dir)

    res = dr.run_morning_0935(as_of="2026-12-23", bars_json=str(bars_p), live_strict=True, use_v25_short=True)
    assert res["model_source"] == "vanguard_v25_short"
    assert res["use_v25_short"] is True
    assert res["use_vanguard_short"] is False
    assert len(res["candidates"]) == 2
    assert res["candidates"][0]["be_arm_pct"] == 0.05
    assert res["candidates"][0]["be_lock_pct"] == 0.01
    assert res["candidates"][0]["ib_exit_name"] == "be_a50_f10"
    assert (cent_cache / "live_v25_short_morning_signals.json").is_file()

    # Fail-closed check: even a 1-day stale D-1 panel (missing 2026-12-23, only having 2026-12-22 D-2 row) must raise StaleSignalError!
    pd.DataFrame([{"date": pd.Timestamp("2026-12-22"), "yc_2s10s": 0.10}]).to_parquet(
        internal / "market_treasury_macro_d1.parquet", index=False
    )
    with pytest.raises(dr.StaleSignalError, match="20261223"):
        dr.run_morning_0935(as_of="2026-12-23", bars_json=str(bars_p), live_strict=True, use_v25_short=True)


def test_m5_be_a50_f10_same_bar_arm_then_intrabar_bounce_sweep() -> None:
    """[M-5] Adversarial regression: when a 5m bar arms/tightens `eff_stop` AND bounces intraday across `eff_stop`
    on a reversal candle (SHORT green `bc > bo & bh >= eff_stop`, LONG red `bc < bo & bl <= eff_stop`),
    it MUST pessimistically exit at `eff_stop` rather than riding subsequent bars!
    """
    m = _load_v25()
    spec_be = m.EXIT_SPEC_BY_NAME["be_a50_f10"]  # arm1=0.05 (+5%), param1=0.01 (+1% lock)
    t_arr = np.array(["09:40", "09:45", "09:50"])
    v_arr = np.array([1000.0, 1000.0, 1000.0])

    # SHORT: Bar 0 enters at 100.0 -> drops to 96.5 (+3.5% < 5%, not armed yet).
    # Bar 1 opens 96.8, plunges to L=94.5 (+5.5% >= 5% -> arms eff_stop=99.0), bounces intraday to H=99.4 (>=99.0!)
    # and closes at C=97.5 (green bounce candle bc=97.5 > bo=96.8, but bc < 99.0). Bar 2 crashes to 85.0!
    # Old code missed H=99.4 and returned +15.0%; fixed code MUST exit at eff_stop=99.0 (+1.0%)!
    ret_sh = m.simulate_bar_by_bar_ib_exit(
        np.array([100.0, 96.8, 97.0]),
        np.array([100.5, 99.4, 97.2]),
        np.array([96.5, 94.5, 84.0]),
        np.array([97.0, 97.5, 85.0]),
        v_arr, t_arr, start_idx=0, stop_pct=0.04, spec=spec_be, side="SHORT",
    )
    assert pytest.approx(ret_sh, abs=1e-9) == 0.01

    # LONG symmetry: Bar 0 enters at 100.0 -> rallies to 103.5 (+3.5% < 5%).
    # Bar 1 opens 103.2, spikes to H=105.5 (+5.5% >= 5% -> arms eff_stop=101.0), dumps intraday to L=100.6 (<=101.0!)
    # and closes at C=102.5 (red pullback candle bc=102.5 < bo=103.2, bc > 101.0). Bar 2 rips to 115.0!
    # Fixed code MUST exit at eff_stop=101.0 (+1.0%), NEVER +15.0%!
    ret_lg = m.simulate_bar_by_bar_ib_exit(
        np.array([100.0, 103.2, 103.0]),
        np.array([103.5, 105.5, 116.0]),
        np.array([99.5, 100.6, 102.8]),
        np.array([103.0, 102.5, 115.0]),
        v_arr, t_arr, start_idx=0, stop_pct=0.04, spec=spec_be, side="LONG",
    )
    assert pytest.approx(ret_lg, abs=1e-9) == 0.01


def test_h7_and_m5_post_close_pool_mkt_b1_and_luld_0945_or_unfilled(tmp_path: Path) -> None:
    """[H-7] & [M-5] Adversarial regression on `build_post_close_day_events` and `enrich_event_panel_v25`:
    1. `mkt_b1` uses full active-pool equal-weight `09:35` `b1_ret` mean when valid pool symbols >= 20
       (and falls back to `spy_b1` ONLY when < 20).
    2. LULD halt at `09:40` (`"09:35"` present, `"09:40"` missing):
       - If `"09:45"` resumes, evaluates execution from `"09:45"` open (`entry_status == "filled_0945_luld"`).
       - If still halted through `"09:45"`, preserves event as `entry_status == "unfilled"` with `0.0` PnL & `0.0` slippage.
    """
    m = _load_v25()
    hub_dir = tmp_path / "hub"
    bars_wide = hub_dir / "silver" / "bars_wide"
    ib_dir = tmp_path / "ib_5m"
    alp_dir = tmp_path / "alp_5m"
    for d in (bars_wide, ib_dir, alp_dir):
        d.mkdir(parents=True, exist_ok=True)

    cal_dt = pd.bdate_range("2026-10-01", periods=30)
    td_ymd = cal_dt[-1].strftime("%Y%m%d")

    # 22 active pool stocks + SPY:
    # - S00: normal event (`09:35` + `09:40` + `15:55`), gap=+6%
    # - S01: LULD 5m pause at `09:40`, resumes at `09:45` open=108.0 -> `15:55` close=102.6 (+5.0% short!)
    # - S02: extended LULD halt (`09:35` only, neither `09:40` nor `09:45`, resumes `10:30`) -> `unfilled` (`0.0`)!
    # - S03..S21 (19 background active non-event pool stocks): all have `09:35` `b1_ret = +0.010` (+1.0%)
    # Meanwhile SPY has `09:35` `b1_ret = -0.008` (-0.8%) -> strongly distinct from pool mean!
    pool_syms = [f"S{i:02d}" for i in range(22)]
    all_cols = ["SPY", *pool_syms]

    w_close = pd.DataFrame(100.0, index=cal_dt, columns=all_cols)
    # Introduce small daily drift so rolling vol20 >= 0.004 is finite and positive
    for r_i in range(len(cal_dt) - 1):
        mult = 1.0 + (0.012 if r_i % 2 == 0 else -0.011)
        w_close.iloc[r_i] = 100.0 * mult
    w_close.iloc[-2] = 100.0  # prev_c = 100.0 on target_d
    w_open = w_close.copy()
    w_open.loc[cal_dt[-1], "S00"] = 106.0
    w_open.loc[cal_dt[-1], "S01"] = 106.0
    w_open.loc[cal_dt[-1], "S02"] = 106.0
    w_high = np.maximum(w_open, w_close) * 1.01
    w_low = np.minimum(w_open, w_close) * 0.99
    w_vol = pd.DataFrame(1_000_000.0, index=cal_dt, columns=all_cols)  # dv20 ~ 1e8 >= 3e7
    w_mask = pd.DataFrame(1, index=cal_dt, columns=pool_syms)

    w_open.to_parquet(bars_wide / "wide_open.parquet")
    w_close.to_parquet(bars_wide / "wide_close.parquet")
    w_high.to_parquet(bars_wide / "wide_high.parquet")
    w_low.to_parquet(bars_wide / "wide_low.parquet")
    w_vol.to_parquet(bars_wide / "wide_vol.parquet")
    w_mask.to_parquet(bars_wide / "wide_univ_mask.parquet")

    def _hist_0935_rows() -> list[dict[str, Any]]:
        return [
            {"date": f"{d.strftime('%Y%m%d')} 09:35", "open": 100.0, "high": 101.0, "low": 99.5, "close": 100.5, "volume": 50000.0}
            for d in cal_dt[:-1]
        ]

    # SPY 09:35 b1_ret = -0.008 (-0.8%)
    pd.DataFrame([
        *_hist_0935_rows(),
        {"date": f"{td_ymd} 09:35", "open": 100.0, "high": 100.1, "low": 99.0, "close": 99.2, "volume": 100000.0},
        {"date": f"{td_ymd} 09:40", "open": 99.2, "high": 99.5, "low": 99.0, "close": 99.3, "volume": 80000.0},
        {"date": f"{td_ymd} 15:55", "open": 99.3, "high": 99.6, "low": 99.1, "close": 99.4, "volume": 90000.0},
    ]).to_csv(ib_dir / "SPY_5m_raw.csv", index=False)

    # S00: normal 09:40 entry at 105.0 -> 15:55 close 102.9 (+2.0% short), b1_ret = 105.0/106.0 - 1
    pd.DataFrame([
        *_hist_0935_rows(),
        {"date": f"{td_ymd} 09:35", "open": 106.0, "high": 106.5, "low": 104.8, "close": 105.0, "volume": 120000.0},
        {"date": f"{td_ymd} 09:40", "open": 105.0, "high": 105.2, "low": 103.5, "close": 104.0, "volume": 60000.0},
        {"date": f"{td_ymd} 15:55", "open": 104.0, "high": 104.1, "low": 102.5, "close": 102.9, "volume": 60000.0},
    ]).to_csv(ib_dir / "S00_5m_raw.csv", index=False)

    # S01: LULD halt during 09:40 (NO 09:40 bar!), resumes 09:45 open=108.0 -> 15:55 close=102.6 (+5.0% short!)
    pd.DataFrame([
        *_hist_0935_rows(),
        {"date": f"{td_ymd} 09:35", "open": 106.0, "high": 108.2, "low": 105.5, "close": 108.0, "volume": 150000.0},
        {"date": f"{td_ymd} 09:45", "open": 108.0, "high": 108.5, "low": 104.0, "close": 104.5, "volume": 70000.0},
        {"date": f"{td_ymd} 15:55", "open": 104.5, "high": 104.8, "low": 102.4, "close": 102.6, "volume": 70000.0},
    ]).to_csv(ib_dir / "S01_5m_raw.csv", index=False)

    # S02: extended LULD halt (NO 09:40 AND NO 09:45 bar, resumes at 10:30) -> must be marked unfilled with 0.0 ret!
    pd.DataFrame([
        *_hist_0935_rows(),
        {"date": f"{td_ymd} 09:35", "open": 106.0, "high": 110.0, "low": 105.8, "close": 110.0, "volume": 180000.0},
        {"date": f"{td_ymd} 10:30", "open": 118.0, "high": 120.0, "low": 115.0, "close": 116.0, "volume": 90000.0},
        {"date": f"{td_ymd} 15:55", "open": 116.0, "high": 117.0, "low": 114.0, "close": 115.0, "volume": 80000.0},
    ]).to_csv(ib_dir / "S02_5m_raw.csv", index=False)

    # S03..S21: 19 non-event active pool stocks with gap=0%, rvol5=1.0, b1_ret = +0.010 (+1.0%)
    for k in range(3, 22):
        pd.DataFrame([
            *_hist_0935_rows(),
            {"date": f"{td_ymd} 09:35", "open": 100.0, "high": 101.2, "low": 99.9, "close": 101.0, "volume": 40000.0},
            {"date": f"{td_ymd} 09:40", "open": 101.0, "high": 101.3, "low": 100.8, "close": 101.1, "volume": 40000.0},
            {"date": f"{td_ymd} 15:55", "open": 101.1, "high": 101.4, "low": 100.9, "close": 101.2, "volume": 40000.0},
        ]).to_csv(ib_dir / f"S{k:02d}_5m_raw.csv", index=False)

    day_ev = m.build_post_close_day_events(
        td_ymd,
        hub_dir=hub_dir,
        ib_5m_dir=ib_dir,
        alpaca_5m_dir=alp_dir,
        opt_iv_path=None,
        market_opt_iv_path=None,
        short_exit=m.EXIT_SPEC_BY_NAME["be_a50_f10"],
    ).set_index("sym")

    # All 3 event stocks (including LULD S01 and extended-halt S02) MUST be present!
    assert set(day_ev.index) == {"S00", "S01", "S02"}

    # [H-7] Verify mkt_b1 == exact equal-weight mean across all 22 active pool stocks (NOT SPY's -0.008!)
    expected_pool_b1 = np.mean([
        105.0 / 106.0 - 1.0,
        108.0 / 106.0 - 1.0,
        110.0 / 106.0 - 1.0,
        *([0.010] * 19),
    ])
    assert pytest.approx(float(day_ev.loc["S00", "mkt_b1"]), abs=1e-7) == expected_pool_b1
    assert float(day_ev.loc["S00", "mkt_b1"]) > 0.008  # SPY was -0.008!
    assert pytest.approx(float(day_ev.loc["S00", "rel_b1"]), abs=1e-6) == float(
        day_ev.loc["S00", "b1_ret"] - day_ev.loc["S00", "beta60"] * expected_pool_b1
    )

    # [M-5] S01 resumed at 09:45 open=108.0 -> 15:55 close=102.6 (+5.0% short return)
    assert day_ev.loc["S01", "entry_status"] == "filled_0945_luld"
    assert bool(day_ev.loc["S01", "is_unfilled"]) is False
    assert pytest.approx(float(day_ev.loc["S01", "open_0940"]), abs=1e-6) == 108.0
    assert pytest.approx(float(day_ev.loc["S01", "ret_sh_ib_hold_1555"]), abs=1e-5) == (1.0 - 102.6 / 108.0)

    # [M-5] S02 halted past [09:40, 09:45] -> marked unfilled with 0.0 realized return
    assert day_ev.loc["S02", "entry_status"] == "unfilled"
    assert bool(day_ev.loc["S02", "is_unfilled"]) is True
    assert float(day_ev.loc["S02", "ret_sh_ib_be_a50_f10"]) == 0.0
    assert float(day_ev.loc["S02", "ret_sh_ib_hold_1555"]) == 0.0

    # [H-7] Fallback check: when active pool has < 20 valid 5m stocks, falls back cleanly to spy_b1 (-0.008)
    w_mask_small = pd.DataFrame(0, index=cal_dt, columns=pool_syms)
    for s_small in ("S00", "S01", "S02", "S03", "S04"):
        w_mask_small[s_small] = 1
    w_mask_small.to_parquet(bars_wide / "wide_univ_mask.parquet")
    day_ev_small = m.build_post_close_day_events(
        td_ymd,
        hub_dir=hub_dir,
        ib_5m_dir=ib_dir,
        alpaca_5m_dir=alp_dir,
        opt_iv_path=None,
        market_opt_iv_path=None,
    )
    assert pytest.approx(float(day_ev_small["mkt_b1"].iloc[0]), abs=1e-6) == -0.008


def test_p2_5_same_bar_trail_stop_open_past_stop_sweep_and_no_false_trigger() -> None:
    """[P2-5] Verify same-bar trailing-stop bounce/pullback check in BOTH stage4_vanguard_v25 and 04_build_and_train_vanguard:
    - SHORT: bo < eff_stop & bh >= eff_stop (even if bearish bc <= bo) MUST trigger stop;
             bo >= eff_stop & bc <= bo & bh >= eff_stop MUST NOT falsely trigger post-arm bounce.
    - LONG:  bo > eff_stop & bl <= eff_stop (even if bullish bc >= bo) MUST trigger stop;
             bo <= eff_stop & bc >= bo & bl <= eff_stop MUST NOT falsely trigger post-arm pullback.
    """
    v25 = _load_v25()
    EXIT_SPEC_BY_NAME = v25.EXIT_SPEC_BY_NAME
    simulate_bar_by_bar_ib_exit = v25.simulate_bar_by_bar_ib_exit

    v04_path = Path(__file__).resolve().parents[1] / "04_build_and_train_vanguard.py"
    spec = importlib.util.spec_from_file_location("us_cent_v04_p25", v04_path)
    assert spec is not None and spec.loader is not None
    v04 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v04)

    be_spec = EXIT_SPEC_BY_NAME["be_a50_f10"]  # arm1=0.05, param1=0.01 (breakeven lock +1%)
    v_dummy = np.array([1000.0, 1000.0])
    t_dummy = np.array(["09:35", "09:40"])

    # 1) SHORT Case A (MUST trigger): entry=100, arm1=0.05 (trough<=95), lock p1=0.01 -> eff_stop=99.0.
    #    Bar 1 opens at 98.0 (< eff_stop=99.0!), sweeps high=99.5 (>= 99.0), dips low=94.0, closes 97.5 (bc <= bo!).
    #    Because bo < eff_stop and bh >= eff_stop, it MUST stop out at eff_stop=99.0 (+1.0% short return), NOT hold to close 97.5!
    o_sa = np.array([100.0, 98.0])
    h_sa = np.array([100.2, 99.5])
    l_sa = np.array([98.5, 94.0])
    c_sa = np.array([98.5, 97.5])
    ret_v25_sa = simulate_bar_by_bar_ib_exit(
        o_sa, h_sa, l_sa, c_sa, v_dummy, t_dummy, start_idx=0, stop_pct=0.05, spec=be_spec, side="short"
    )
    assert ret_v25_sa == pytest.approx(0.01, abs=1e-6)
    # 04_build_and_train_vanguard: trail_arm_pct=0.05, giveback=0.50 -> peak_gain=0.06 -> locked=0.03 -> trail_px=97.0.
    # Open at 96.5 (< 97.0), high=97.5 (>= 97.0), low=94.0, close=96.0 (bc <= bo!) -> MUST stop at 97.0 (+3.0%)!
    o_sa04 = np.array([100.0, 96.5])
    h_sa04 = np.array([100.2, 97.5])
    l_sa04 = np.array([98.0, 94.0])
    c_sa04 = np.array([98.0, 96.0])
    ret_v04_sa = v04.simulate_bar_by_bar_stop_and_trail(
        o_sa04, h_sa04, l_sa04, c_sa04, start_idx=0, stop_pct=0.05, trail_arm_pct=0.05, trail_giveback=0.50, side="short"
    )
    assert ret_v04_sa == pytest.approx(0.03, abs=1e-6)

    # 2) SHORT Case B (MUST NOT falsely trigger): bearish bar opening ABOVE eff_stop=99.0 (bo=99.8 >= 99.0),
    #    high=100.0, drops to low=94.0 (arming eff_stop=99.0), closes at 95.0 (bc <= bo). Holds to 95.0 (+5.0%)!
    o_sb = np.array([100.0, 99.8])
    h_sb = np.array([100.2, 100.0])
    l_sb = np.array([99.5, 94.0])
    c_sb = np.array([99.8, 95.0])
    ret_v25_sb = simulate_bar_by_bar_ib_exit(
        o_sb, h_sb, l_sb, c_sb, v_dummy, t_dummy, start_idx=0, stop_pct=0.05, spec=be_spec, side="short"
    )
    assert ret_v25_sb == pytest.approx(0.05, abs=1e-6)
    ret_v04_sb = v04.simulate_bar_by_bar_stop_and_trail(
        o_sb, h_sb, l_sb, c_sb, start_idx=0, stop_pct=0.05, trail_arm_pct=0.05, trail_giveback=0.50, side="short"
    )
    assert ret_v04_sb == pytest.approx(0.05, abs=1e-6)

    # 3) LONG Case A (MUST trigger): entry=100, arm1=0.05, p1=0.01 -> eff_stop=101.0.
    #    Bar 1 opens at 102.0 (> 101.0!), dips low=100.5 (<= 101.0), rallies high=106.0, closes 103.0 (bc >= bo!).
    #    MUST stop out at 101.0 (+1.0%)!
    o_la = np.array([100.0, 102.0])
    h_la = np.array([101.5, 106.0])
    l_la = np.array([99.8, 100.5])
    c_la = np.array([101.5, 103.0])
    ret_v25_la = simulate_bar_by_bar_ib_exit(
        o_la, h_la, l_la, c_la, v_dummy, t_dummy, start_idx=0, stop_pct=0.05, spec=be_spec, side="long"
    )
    assert ret_v25_la == pytest.approx(0.01, abs=1e-6)
    # 04_build_and_train_vanguard LONG: high=106.0 -> locked=+3.0% -> trail_px=103.0.
    # Open=103.5 (> 103.0), low=102.5 (<= 103.0), close=104.0 (bc >= bo!) -> MUST stop at 103.0 (+3.0%)!
    o_la04 = np.array([100.0, 103.5])
    h_la04 = np.array([102.0, 106.0])
    l_la04 = np.array([99.8, 102.5])
    c_la04 = np.array([102.0, 104.0])
    ret_v04_la = v04.simulate_bar_by_bar_stop_and_trail(
        o_la04, h_la04, l_la04, c_la04, start_idx=0, stop_pct=0.05, trail_arm_pct=0.05, trail_giveback=0.50, side="long"
    )
    assert ret_v04_la == pytest.approx(0.03, abs=1e-6)

    # 4) LONG Case B (MUST NOT falsely trigger): bullish bar opening BELOW eff_stop=101.0 (bo=100.2 <= 101.0),
    #    low=100.0, rallies to high=106.0 (arming eff_stop=101.0), closes at 105.0 (bc >= bo). Holds to 105.0 (+5.0%)!
    o_lb = np.array([100.0, 100.2])
    h_lb = np.array([100.5, 106.0])
    l_lb = np.array([99.8, 100.0])
    c_lb = np.array([100.2, 105.0])
    ret_v25_lb = simulate_bar_by_bar_ib_exit(
        o_lb, h_lb, l_lb, c_lb, v_dummy, t_dummy, start_idx=0, stop_pct=0.05, spec=be_spec, side="long"
    )
    assert ret_v25_lb == pytest.approx(0.05, abs=1e-6)
    ret_v04_lb = v04.simulate_bar_by_bar_stop_and_trail(
        o_lb, h_lb, l_lb, c_lb, start_idx=0, stop_pct=0.05, trail_arm_pct=0.05, trail_giveback=0.50, side="long"
    )
    assert ret_v04_lb == pytest.approx(0.05, abs=1e-6)

