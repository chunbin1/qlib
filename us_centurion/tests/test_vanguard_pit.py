"""TDD PIT, pessimistic 5m stop+trail, IS-only selection, and live inference tests for US Vanguard (`04_build_and_train_vanguard.py` & `daily_refresh.py`).

All tests run strictly inside `tmp_path` (`TemporaryDirectory`) and NEVER write to `~/.qlib`.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import torch
from catboost import CatBoostRegressor

US_CENTURION_DIR = Path(__file__).resolve().parents[1]


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ModuleNotFoundError(f"Cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_pessimistic_5m_stop_checked_before_trailing_profit_and_gap_through() -> None:
    vmod = _load_mod("vanguard_04", US_CENTURION_DIR / "04_build_and_train_vanguard.py")

    # 1. LONG same-bar conflict: open=100, high=104 (>= +2% arm), low=96.5 (<= -3% stop=97), close=99
    # Pessimistic rule MUST check stop loss FIRST and return -3.0%, NEVER trailing profit!
    o = np.array([100.0, 101.0], dtype=np.float64)
    h = np.array([104.0, 102.0], dtype=np.float64)
    l = np.array([96.5, 100.0], dtype=np.float64)
    c = np.array([99.0, 101.5], dtype=np.float64)
    ret_l_conflict = vmod.simulate_bar_by_bar_stop_and_trail(
        o, h, l, c, start_idx=0, stop_pct=0.03, trail_arm_pct=0.02, trail_giveback=0.50, side="LONG"
    )
    assert pytest.approx(ret_l_conflict, abs=1e-9) == -0.03

    # 2. SHORT same-bar conflict: open=100, high=103.5 (>= +3% stop=103), low=96.0 (<= -2% arm), close=101
    o_s = np.array([100.0, 99.0], dtype=np.float64)
    h_s = np.array([103.5, 99.5], dtype=np.float64)
    l_s = np.array([96.0, 98.0], dtype=np.float64)
    c_s = np.array([101.0, 98.5], dtype=np.float64)
    ret_s_conflict = vmod.simulate_bar_by_bar_stop_and_trail(
        o_s, h_s, l_s, c_s, start_idx=0, stop_pct=0.03, trail_arm_pct=0.02, trail_giveback=0.50, side="SHORT"
    )
    assert pytest.approx(ret_s_conflict, abs=1e-9) == -0.03

    # 3. LONG gap-through hard stop: bar 1 opens at 94 (< stop=97) -> pessimistic exit 94 (-6%)
    ret_l_gap = vmod.simulate_bar_by_bar_stop_and_trail(
        np.array([100.0, 94.0]),
        np.array([100.5, 95.0]),
        np.array([99.0, 93.0]),
        np.array([99.5, 94.5]),
        start_idx=0,
        stop_pct=0.03,
        trail_arm_pct=0.02,
        trail_giveback=0.50,
        side="LONG",
    )
    assert pytest.approx(ret_l_gap, abs=1e-9) == -0.06

    # 4. LONG multi-bar trailing lock-in:
    # Bar 0 rallies to H=103 (+3% >= 2% arm -> trail_px = 101.5), L=99.6 (>97 stop), closes 102.8 (>101.5 -> stays in).
    # Bar 1 pulls back to L=101.0 (<= 101.5) from O=102.5 -> exits at 101.5 (+1.5%).
    ret_l_trail = vmod.simulate_bar_by_bar_stop_and_trail(
        np.array([100.0, 102.5, 99.0]),
        np.array([103.0, 102.6, 100.0]),
        np.array([99.6, 101.0, 98.0]),
        np.array([102.8, 101.2, 98.5]),
        start_idx=0,
        stop_pct=0.03,
        trail_arm_pct=0.02,
        trail_giveback=0.50,
        side="LONG",
    )
    assert pytest.approx(ret_l_trail, abs=1e-9) == 0.015

    # 5. SHORT multi-bar trailing lock-in:
    # Bar 0 drops to L=97.0 (+3% short profit >= 2% arm -> trail_px = 98.5), H=100.4 (<103 stop), closes 97.2.
    # Bar 1 bounces to H=99.0 (>= 98.5) from O=97.5 -> exits at 98.5 (+1.5% short profit).
    ret_s_trail = vmod.simulate_bar_by_bar_stop_and_trail(
        np.array([100.0, 97.5, 101.0]),
        np.array([100.4, 99.0, 102.0]),
        np.array([97.0, 97.4, 100.0]),
        np.array([97.2, 98.8, 101.5]),
        start_idx=0,
        stop_pct=0.03,
        trail_arm_pct=0.02,
        trail_giveback=0.50,
        side="SHORT",
    )
    assert pytest.approx(ret_s_trail, abs=1e-9) == 0.015


def test_vanguard_dip_hammer_domain_news_ok_and_truncation_invariance(tmp_path: Path) -> None:
    vmod = _load_mod("vanguard_04", US_CENTURION_DIR / "04_build_and_train_vanguard.py")

    # 1. Verify exact Spec 4.1 L_DipHammer boolean domain & news_ok gating
    df_dom = pd.DataFrame(
        [
            # Row 0: Valid L_DipHammer (spy_above_sma200=-0.01 > -0.03, all conditions met, news_ok=True)
            {
                "d": "20240103", "sym": "NVDA", "spy_above_sma200": -0.01, "spy_mom_20d": -0.01,
                "dv20": 8e7, "pos_20d": 0.15, "mom_5d": -0.035, "gap": -0.025, "gap_z": -1.2,
                "pre_cnt": 0.0, "pre_qm": 0.0, "pre_qmin": 0.0, "pre_qmax": 0.0,
                "b1_ret": 0.0045, "cloc5": 0.75, "news_ok": True,
            },
            # Row 1: Identical to Row 0 EXCEPT news_ok=False -> MUST NOT trigger L_DipHammer!
            {
                "d": "20240103", "sym": "AMD", "spy_above_sma200": 0.05, "spy_mom_20d": 0.02,
                "dv20": 8e7, "pos_20d": 0.15, "mom_5d": -0.035, "gap": -0.025, "gap_z": -1.2,
                "pre_cnt": 0.0, "pre_qm": 0.0, "pre_qmin": 0.0, "pre_qmax": 0.0,
                "b1_ret": 0.0045, "cloc5": 0.75, "news_ok": False,
            },
            # Row 2: Bear market (spy_above_sma200=-0.05 <= -0.03 AND spy_mom_20d=-0.02 <= 0) -> False
            {
                "d": "20240103", "sym": "META", "spy_above_sma200": -0.05, "spy_mom_20d": -0.02,
                "dv20": 8e7, "pos_20d": 0.15, "mom_5d": -0.035, "gap": -0.025, "gap_z": -1.2,
                "pre_cnt": 0.0, "pre_qm": 0.0, "pre_qmin": 0.0, "pre_qmax": 0.0,
                "b1_ret": 0.0045, "cloc5": 0.75, "news_ok": True,
            },
            # Row 3: S2 Overheat with news_ok=False -> S2 MUST be blocked!
            {
                "d": "20240103", "sym": "TSLA", "spy_above_sma200": 0.05, "spy_mom_20d": 0.02,
                "dv20": 9e7, "pos_20d": 0.90, "mom_5d": 0.06, "gap": 0.05, "gap_z": 2.5,
                "pre_cnt": 0.0, "pre_qm": 0.0, "pre_qmin": 0.0, "pre_qmax": 0.0,
                "b1_ret": -0.0025, "cloc5": 0.10, "news_ok": False,
            },
            # Row 4: S3 Extreme Gap with news_ok=False -> S3 pure price-action STILL triggers!
            {
                "d": "20240103", "sym": "SMCI", "spy_above_sma200": 0.05, "spy_mom_20d": 0.02,
                "dv20": 9e7, "pos_20d": 0.90, "mom_5d": 0.06, "gap": 0.08, "gap_z": 3.4,
                "pre_cnt": 0.0, "pre_qm": 0.0, "pre_qmin": 0.0, "pre_qmax": 0.0,
                "b1_ret": -0.005, "cloc5": 0.10, "news_ok": False,
            },
            # Row 5: S1 Bad News with gap = -0.12 (<= -10% SSR) -> S1 MUST be excluded!
            {
                "d": "20240103", "sym": "INTC", "spy_above_sma200": 0.05, "spy_mom_20d": 0.02,
                "dv20": 9e7, "pos_20d": 0.20, "mom_5d": -0.04, "gap": -0.12, "gap_z": -3.5,
                "pre_cnt": 2.0, "pre_qm": -0.60, "pre_qmin": -0.80, "pre_qmax": -0.40,
                "b1_ret": -0.005, "cloc5": 0.10, "news_ok": True,
            },
        ]
    )
    masks = vmod.compute_vanguard_trigger_masks(df_dom)
    assert list(masks["c_l_dip"]) == [True, False, False, False, False, False]
    assert list(masks["c_s2"]) == [False, False, False, False, False, False]
    assert list(masks["c_s3"]) == [False, False, False, False, True, False]
    assert list(masks["c_s1"]) == [False, False, False, False, False, False]

    # 2. Verify 18-fold embargo >= 15 trading days
    cal = [d.strftime("%Y%m%d") for d in pd.bdate_range("2017-01-02", "2026-12-15")]
    folds = vmod.build_vanguard_walkforward_folds(cal, embargo_td=15)
    assert len(folds) == 18
    cal_idx = {d: i for i, d in enumerate(cal)}
    for tr_end, te_start, _te_end in folds:
        first_te = next(d for d in cal if d >= te_start)
        assert cal_idx[first_te] - cal_idx[tr_end] >= 15, f"Embargo < 15td for {tr_end} -> {first_te}"

    # 3. Verify IS hyperparameter selection strictly ignores 2023-2026 OOS
    rng = np.random.default_rng(7)
    dates_is_oos = [d.strftime("%Y%m%d") for d in pd.bdate_range("2021-01-04", "2024-06-28")]
    rows = []
    for d in dates_is_oos:
        for k, sym in enumerate(("AAPL", "MSFT", "NVDA", "AMZN")):
            is_long = k % 2 == 0
            rows.append(
                {
                    "d": d,
                    "sym": sym,
                    "open_0940": 100.0 + k,
                    "vol20": 0.02,
                    "dv20": 9e7,
                    "gap": -0.025 if is_long else 0.045,
                    "gap_z": -1.3 if is_long else 2.6,
                    "rvol5": 2.0,
                    "cloc5": 0.80 if is_long else 0.15,
                    "b1_ret": 0.005 if is_long else -0.004,
                    "pre_cnt": 0.0,
                    "pre_qm": 0.0,
                    "pre_qmin": 0.0,
                    "pre_qmax": 0.0,
                    "mom_5d": -0.03 if is_long else 0.04,
                    "pos_20d": 0.12 if is_long else 0.88,
                    "spy_above_sma200": 0.04,
                    "spy_mom_20d": 0.015,
                    "is_event_0940": True,
                    "pred_cat_short": float(rng.normal(0.003, 0.005)),
                    "pred_lgb_short": float(rng.normal(0.003, 0.005)),
                    "pred_gate_short": float(rng.normal(0.003, 0.005)),
                    "pred_cat_long": float(rng.normal(0.004, 0.005)),
                    "pred_lgb_long": float(rng.normal(0.004, 0.005)),
                    "pred_gate_long": float(rng.normal(0.004, 0.005)),
                    "ret_sh_trail_0": float(rng.normal(0.0035, 0.012)),
                    "ret_sh_trail_1": float(rng.normal(0.0050, 0.009)),
                    "ret_lg_trail_0": float(rng.normal(0.0030, 0.012)),
                    "ret_lg_trail_1": float(rng.normal(0.0055, 0.008)),
                }
            )
    wf_full = pd.DataFrame(rows)
    trail_grid = [(0.0, 0.0), (0.020, 0.45)]

    # Adversarial OOS corruption: poison all rows >= 20230101 and verify IS selection is 100% invariant
    wf_poisoned = wf_full.copy()
    oos_m = wf_poisoned["d"] >= "20230101"
    for col in ("ret_sh_trail_0", "ret_sh_trail_1", "ret_lg_trail_0", "ret_lg_trail_1"):
        wf_poisoned.loc[oos_m, col] = -0.99 if col.endswith("_1") else 0.99
    sel_clean = vmod.select_is_trail_configs(wf_full, trail_grid, is_end="20221230")
    sel_poison = vmod.select_is_trail_configs(wf_poisoned, trail_grid, is_end="20221230")
    assert sel_clean == sel_poison

    # 4. Verify strict truncation invariance (same_day_match == 0.0000 for d <= cutoff_d)
    cutoff_d = "20230915"
    out_full_dir = tmp_path / "out_full"
    out_trunc_dir = tmp_path / "out_trunc"
    sig_full = vmod.build_vanguard_signal_table(
        wf_full,
        short_ret_col="ret_sh_trail_1",
        long_ret_col="ret_lg_trail_1",
        short_trail=(0.020, 0.45),
        long_trail=(0.020, 0.45),
        ml_thr_short=-0.20,
        ml_thr_long=-0.20,
    )
    sig_trunc = vmod.build_vanguard_signal_table(
        wf_full[wf_full["d"] <= cutoff_d].copy(),
        short_ret_col="ret_sh_trail_1",
        long_ret_col="ret_lg_trail_1",
        short_trail=(0.020, 0.45),
        long_trail=(0.020, 0.45),
        ml_thr_short=-0.20,
        ml_thr_long=-0.20,
    )
    out_full_dir.mkdir(parents=True)
    out_trunc_dir.mkdir(parents=True)
    sig_full.to_parquet(out_full_dir / "vanguard_intraday_signals.parquet", index=False)
    sig_trunc.to_parquet(out_trunc_dir / "vanguard_intraday_signals.parquet", index=False)

    req_cols = {
        "d", "sym", "side", "open_0940", "ret_exec", "prio", "ml_z",
        "gap", "gap_z", "dv20", "leg_tag", "stop_pct", "trail_arm_pct", "trail_giveback",
    }
    assert req_cols.issubset(set(sig_full.columns))
    sub_full = sig_full[sig_full["d"] <= cutoff_d].reset_index(drop=True)
    sub_trunc = sig_trunc.reset_index(drop=True)
    assert len(sub_full) == len(sub_trunc) > 20
    assert list(sub_full["d"]) == list(sub_trunc["d"])
    assert list(sub_full["sym"]) == list(sub_trunc["sym"])
    assert list(sub_full["side"]) == list(sub_trunc["side"])
    max_ml_diff = float(np.max(np.abs(sub_full["ml_z"].to_numpy() - sub_trunc["ml_z"].to_numpy())))
    max_prio_diff = float(np.max(np.abs(sub_full["prio"].to_numpy() - sub_trunc["prio"].to_numpy())))
    assert max_ml_diff == 0.0
    assert max_prio_diff == 0.0


def test_daily_refresh_morning_0935_vanguard_long_and_news_ok_sandbox(tmp_path: Path) -> None:
    vmod = _load_mod("vanguard_04", US_CENTURION_DIR / "04_build_and_train_vanguard.py")
    rmod = _load_mod("centurion_daily_refresh", US_CENTURION_DIR / "daily_refresh.py")
    tmod = _load_mod("centurion_train_02", US_CENTURION_DIR / "02_train_centurion_colab.py")

    tmp_cache = tmp_path / "cache"
    tmp_models = tmp_path / "models"
    tmp_cache.mkdir(parents=True)
    tmp_models.mkdir(parents=True)

    feats_short = list(vmod.FEATS_VANGUARD_0935)
    feats_long = list(vmod.FEATS_VANGUARD_LONG_0935)
    mkt_cols = ["spy_mom_20d", "spy_vol_20d", "mkt_b1"]

    # Train lightweight dummy weights in tmp_models (zero touch to ~/.qlib)
    rng = np.random.default_rng(123)
    x_s = rng.normal(size=(80, len(feats_short))).astype(np.float32)
    y_s = rng.normal(0.005, 0.01, size=80).astype(np.float32)
    x_l = rng.normal(size=(80, len(feats_long))).astype(np.float32)
    y_l = rng.normal(0.005, 0.01, size=80).astype(np.float32)

    for prefix, x_mat, y_vec in (
        ("0940", x_s[:, : len(tmod.FEATS_0940)], y_s),
        ("vanguard_short", x_s, y_s),
        ("vanguard_long", x_l, y_l),
    ):
        m_lgb = lgb.LGBMRegressor(n_estimators=8, num_leaves=7, min_child_samples=5, random_state=1, verbose=-1)
        m_lgb.fit(x_mat, y_vec)
        m_cat = CatBoostRegressor(iterations=8, depth=3, random_seed=1, verbose=0, allow_writing_files=False)
        m_cat.fit(x_mat, y_vec)
        # Keep d_model=32 matching CenturionEventGateNet default
        net32 = tmod.CenturionEventGateNet(x_mat.shape[1], len(mkt_cols), d_model=32, nhead=4)
        if prefix == "0940":
            m_lgb.booster_.save_model(str(tmp_models / "lgb_0940.txt"))
            m_cat.save_model(str(tmp_models / "cat_0940.cbm"))
            torch.save(
                {"d_feat": x_mat.shape[1], "d_mkt": len(mkt_cols), "states": [net32.state_dict()]},
                tmp_models / "gate_0940_5s.pt",
            )
        else:
            m_lgb.booster_.save_model(str(tmp_models / f"{prefix}_lgb.txt"))
            m_cat.save_model(str(tmp_models / f"{prefix}_cat.cbm"))
            torch.save(
                {"d_feat": x_mat.shape[1], "d_mkt": len(mkt_cols), "states": [net32.state_dict()]},
                tmp_models / f"{prefix}_gate_5s.pt",
            )

    (tmp_models / "centurion_live_meta.json").write_text(
        json.dumps({"feats_0940": list(tmod.FEATS_0940), "mkt_cols": mkt_cols, "feats_h5": []}),
        encoding="utf-8",
    )
    (tmp_models / "vanguard_live_meta.json").write_text(
        json.dumps(
            {
                "feats_short": feats_short,
                "feats_long": feats_long,
                "mkt_cols": mkt_cols,
                "ml_thr_short": -5.0,
                "ml_thr_long": -5.0,
                "short_trail_arm_pct": 0.02,
                "short_trail_giveback": 0.45,
                "long_trail_arm_pct": 0.02,
                "long_trail_giveback": 0.45,
            }
        ),
        encoding="utf-8",
    )

    # Historical caches (< target_d) for causal Z-score
    hist_days = [f"202611{d:02d}" for d in range(2, 28)]
    pd.DataFrame({"d": hist_days, "sym": ["AAPL"] * len(hist_days), "gap_z": [2.0] * len(hist_days), "rvol5": [2.0] * len(hist_days), "pre_cnt": [1.0] * len(hist_days)}).to_parquet(
        tmp_cache / "intraday_event_panel.parquet", index=False
    )
    pd.DataFrame(
        {
            "d": hist_days,
            "gap_z": [2.0] * len(hist_days),
            "rvol5": [2.0] * len(hist_days),
            "pre_cnt": [1.0] * len(hist_days),
            "pred_cat_sh940": np.linspace(-0.01, 0.01, len(hist_days)),
            "pred_lgb_sh940": np.linspace(-0.01, 0.01, len(hist_days)),
            "pred_gate_sh940": np.linspace(-0.01, 0.01, len(hist_days)),
        }
    ).to_parquet(tmp_cache / "preds_intraday_wf.parquet", index=False)
    pd.DataFrame(
        {
            "d": hist_days,
            "is_event_0940": [True] * len(hist_days),
            "pred_cat_short": np.linspace(-0.01, 0.01, len(hist_days)),
            "pred_lgb_short": np.linspace(-0.01, 0.01, len(hist_days)),
            "pred_gate_short": np.linspace(-0.01, 0.01, len(hist_days)),
            "pred_cat_long": np.linspace(-0.01, 0.01, len(hist_days)),
            "pred_lgb_long": np.linspace(-0.01, 0.01, len(hist_days)),
            "pred_gate_long": np.linspace(-0.01, 0.01, len(hist_days)),
        }
    ).to_parquet(tmp_cache / "vanguard_preds_wf.parquet", index=False)

    bars_json_path = tmp_path / "bars_0935.json"
    _base_feats = {
        "rel_b1": 0.004, "beta60": 1.1, "mom_20d": 0.02, "mom_60d": 0.05, "tug_5d": 0.1,
        "fb_sent_20d": 0.1, "earn_pead_score": 0.0, "m5_late_early_diff_20d_fill": 0.0,
        "m5_amihud_20d_fill": 0.0, "pre_fbm": 0.0, "pre_earn": 0.0, "pre_anal": 0.0,
        "spx_breadth_50": 0.65,
    }
    bars_payload = [
        # 1. Valid L_DipHammer LONG with news_ok=True -> MUST emit LONG candidate with stop_price < entry_px
        {
            **_base_feats,
            "sym": "NVDA", "bar_date": "2026-12-15", "prev_feature_date": "2026-12-14", "news_ok": True,
            "open_1d": 130.0, "open_0940": 130.65, "vol20": 0.02, "dv20": 9e7,
            "gap": -0.024, "gap_z": -1.2, "rvol5": 2.1, "cloc5": 0.80, "b1_ret": 0.005, "b1_z": 0.25,
            "pre_cnt": 0.0, "pre_qm": 0.0, "pre_qmin": 0.0, "pre_qmax": 0.0,
            "mom_5d": -0.035, "pos_20d": 0.12, "spy_above_sma200": 0.04, "spy_mom_20d": 0.01, "spy_vol_20d": 0.01, "mkt_b1": 0.001,
        },
        # 2. L_DipHammer shape BUT news_ok=False -> MUST BE SKIPPED (prevent catching falling knife on news outage!)
        {
            **_base_feats,
            "sym": "AMD", "bar_date": "2026-12-15", "prev_feature_date": "2026-12-14", "news_ok": False,
            "open_1d": 120.0, "open_0940": 120.60, "vol20": 0.02, "dv20": 9e7,
            "gap": -0.024, "gap_z": -1.2, "rvol5": 2.1, "cloc5": 0.80, "b1_ret": 0.005, "b1_z": 0.25,
            "pre_cnt": 0.0, "pre_qm": 0.0, "pre_qmin": 0.0, "pre_qmax": 0.0,
            "mom_5d": -0.035, "pos_20d": 0.12, "spy_above_sma200": 0.04, "spy_mom_20d": 0.01, "spy_vol_20d": 0.01, "mkt_b1": 0.001,
        },
        # 3. S2 Overheat shape BUT news_ok=False -> MUST BE SKIPPED!
        {
            **_base_feats,
            "sym": "TSLA", "bar_date": "2026-12-15", "prev_feature_date": "2026-12-14", "news_ok": False,
            "open_1d": 400.0, "open_0940": 398.8, "vol20": 0.02, "dv20": 9e7,
            "gap": 0.05, "gap_z": 2.5, "rvol5": 2.2, "cloc5": 0.10, "b1_ret": -0.003, "b1_z": -0.15,
            "pre_cnt": 0.0, "pre_qm": 0.0, "pre_qmin": 0.0, "pre_qmax": 0.0,
            "mom_5d": 0.05, "pos_20d": 0.90, "spy_above_sma200": 0.04, "spy_mom_20d": 0.01, "spy_vol_20d": 0.01, "mkt_b1": 0.001,
        },
        # 4. S3 Extreme Gap with news_ok=False -> Pure price action, MUST STILL EMIT SHORT with stop_price > entry_px!
        {
            **_base_feats,
            "sym": "SMCI", "bar_date": "2026-12-15", "prev_feature_date": "2026-12-14", "news_ok": False,
            "open_1d": 50.0, "open_0940": 49.75, "vol20": 0.02, "dv20": 9e7,
            "gap": 0.07, "gap_z": 3.5, "rvol5": 2.5, "cloc5": 0.10, "b1_ret": -0.005, "b1_z": -0.25,
            "pre_cnt": 0.0, "pre_qm": 0.0, "pre_qmin": 0.0, "pre_qmax": 0.0,
            "mom_5d": 0.05, "pos_20d": 0.90, "spy_above_sma200": 0.04, "spy_mom_20d": 0.01, "spy_vol_20d": 0.01, "mkt_b1": 0.001,
        },
    ]
    bars_json_path.write_text(json.dumps(bars_payload), encoding="utf-8")

    orig_cache, orig_models = rmod.CACHE_DIR, rmod.MODELS_DIR
    rmod.CACHE_DIR = tmp_cache
    rmod.MODELS_DIR = tmp_models
    try:
        res_legacy = rmod.run_morning_0935(
            as_of="2026-12-15", bars_json=str(bars_json_path), live_strict=True, include_vanguard_long=False
        )
        res_vanguard = rmod.run_morning_0935(
            as_of="2026-12-15", bars_json=str(bars_json_path), live_strict=True, include_vanguard_long=True
        )
        # V2_ShortOnly 模式：即使删除 vanguard_long_* 模型文件，也能仅用 vanguard_short_* + vanguard_preds_wf 输出纯 SHORT
        (tmp_models / "vanguard_long_lgb.txt").unlink()
        res_v2_short = rmod.run_morning_0935(
            as_of="2026-12-15",
            bars_json=str(bars_json_path),
            live_strict=True,
            include_vanguard_long=False,
            use_vanguard_short=True,
        )
    finally:
        rmod.CACHE_DIR = orig_cache
        rmod.MODELS_DIR = orig_models

    # Legacy mode: SHORT only (SMCI triggers S3; TSLA S2 skipped due to news_ok=False; NVDA LONG ignored)
    assert [c["symbol"] for c in res_legacy["candidates"]] == ["SMCI"]
    assert res_legacy["candidates"][0]["side"] == "SHORT"
    assert res_legacy["model_source"] == "centurion_legacy_short"
    assert res_legacy["use_vanguard_short"] is False

    # V2_ShortOnly mode: uses vanguard_short_* + vanguard_preds_wf, emits ONLY SHORT (zero LONG)
    # 并且写入专属隔离文件 live_vanguard_short_morning_signals.json，绝不覆盖 live_centurion_morning_signals.json！
    assert res_v2_short["model_source"] == "vanguard_v2_short"
    assert res_v2_short["use_vanguard_short"] is True
    assert res_v2_short["include_vanguard_long"] is False
    assert [c["symbol"] for c in res_v2_short["candidates"]] == ["SMCI"]
    assert res_v2_short["candidates"][0]["side"] == "SHORT"
    assert res_v2_short["candidates"][0]["leg_tag"] == "S3_ExtGap"
    assert (tmp_cache / "live_centurion_morning_signals.json").is_file()
    assert (tmp_cache / "live_vanguard_short_morning_signals.json").is_file()
    assert json.loads((tmp_cache / "live_centurion_morning_signals.json").read_text(encoding="utf-8"))["use_vanguard_short"] is False
    assert json.loads((tmp_cache / "live_vanguard_short_morning_signals.json").read_text(encoding="utf-8"))["use_vanguard_short"] is True

    # Vanguard dual mode: NVDA (LONG) + SMCI (SHORT), while AMD & TSLA skipped due to news_ok=False
    assert res_vanguard["model_source"] == "vanguard_v2_dual"
    by_sym = {c["symbol"]: c for c in res_vanguard["candidates"]}
    assert set(by_sym.keys()) == {"NVDA", "SMCI"}
    assert by_sym["NVDA"]["side"] == "LONG"
    assert by_sym["NVDA"]["stop_price"] < by_sym["NVDA"]["entry_px"]
    assert by_sym["SMCI"]["side"] == "SHORT"
    assert by_sym["SMCI"]["stop_price"] > by_sym["SMCI"]["entry_px"]


def test_pessimistic_5m_stop_before_cumulative_vwap_and_zero_vol_guard() -> None:
    vmod = _load_mod("vanguard_04", US_CENTURION_DIR / "04_build_and_train_vanguard.py")

    # Bar 0 = 09:35 (opening bar for cumulative VWAP), Bar 1 = 09:40 (entry at open=100)
    # 1. Same-bar stop conflict: bar 1 hits high=104 (+4% >= 1.5% arm) AND low=96.5 (<= stop=97.0) -> MUST stop at -3%!
    o = np.array([99.0, 100.0, 101.0], dtype=np.float64)
    h = np.array([100.5, 104.0, 102.0], dtype=np.float64)
    l = np.array([98.5, 96.5, 100.0], dtype=np.float64)
    c = np.array([100.0, 99.0, 101.5], dtype=np.float64)
    v = np.array([1000.0, 1000.0, 0.0], dtype=np.float64)
    t = np.array(["09:35", "09:40", "09:45"])
    ret_l_stop = vmod.simulate_bar_by_bar_stop_and_vwap(
        o, h, l, c, v, t, start_idx=1, stop_pct=0.03, vwap_arm_pct=0.015, vwap_min_time="09:40", side="LONG"
    )
    assert pytest.approx(ret_l_stop, abs=1e-9) == -0.03

    # 2. Multi-bar LONG VWAP exit with zero-volume mid-day bar and min_time gate:
    # Bar 0 (09:35): TP=100, V=1000 -> VWAP=100
    # Bar 1 (09:40): entry O=100, H=103 (+3% >= 1.5% arm), L=99.8, C=102.5, V=1000 -> VWAP ~ 100.88; C > VWAP -> holds
    # Bar 2 (09:45): zero volume bar (V=0), C=100.5 <= VWAP, but min_time="10:30" -> MUST NOT exit at 09:45!
    # Bar 3 (10:30): C=100.4 <= VWAP (~100.8) and t >= 10:30 -> exits at 100.4 (+0.4%)
    o2 = np.array([99.5, 100.0, 102.0, 101.0, 99.0], dtype=np.float64)
    h2 = np.array([100.5, 103.0, 102.0, 101.2, 99.5], dtype=np.float64)
    l2 = np.array([99.5, 99.8, 100.5, 100.2, 98.5], dtype=np.float64)
    c2 = np.array([100.0, 102.5, 100.5, 100.4, 98.8], dtype=np.float64)
    v2 = np.array([1000.0, 1000.0, 0.0, 500.0, 500.0], dtype=np.float64)
    t2 = np.array(["09:35", "09:40", "09:45", "10:30", "10:35"])
    ret_l_vwap = vmod.simulate_bar_by_bar_stop_and_vwap(
        o2, h2, l2, c2, v2, t2, start_idx=1, stop_pct=0.03, vwap_arm_pct=0.015, vwap_min_time="10:30", side="LONG"
    )
    assert pytest.approx(ret_l_vwap, abs=1e-9) == 0.004

    # 3. Same sequence with min_time="09:40" exits earlier at bar 2 close (100.5 -> +0.5%)
    ret_l_vwap_early = vmod.simulate_bar_by_bar_stop_and_vwap(
        o2, h2, l2, c2, v2, t2, start_idx=1, stop_pct=0.03, vwap_arm_pct=0.015, vwap_min_time="09:40", side="LONG"
    )
    assert pytest.approx(ret_l_vwap_early, abs=1e-9) == 0.005


def test_s_long_catrev_domain_is_vwap_selection_and_v2_truncation_invariance() -> None:
    vmod = _load_mod("vanguard_04", US_CENTURION_DIR / "04_build_and_train_vanguard.py")

    df_cat = pd.DataFrame([
        # Row 0: Valid S_Long_CatRev (positive premarket catalyst, low base pos_20d=0.18, gap_z=0.6 <= 1.5, strong b1)
        {
            "d": "20240103", "sym": "NVDA", "dv20": 9e7, "pre_cnt": 2.0, "pre_qm": 0.55, "pre_qmin": 0.10, "pre_qmax": 0.80,
            "pos_20d": 0.18, "mom_5d": -0.02, "gap": 0.012, "gap_z": 0.6, "b1_ret": 0.006, "cloc5": 0.78, "news_ok": True,
        },
        # Row 1: Identical BUT news_ok=False -> MUST be blocked!
        {
            "d": "20240103", "sym": "AMD", "dv20": 9e7, "pre_cnt": 2.0, "pre_qm": 0.55, "pre_qmin": 0.10, "pre_qmax": 0.80,
            "pos_20d": 0.18, "mom_5d": -0.02, "gap": 0.012, "gap_z": 0.6, "b1_ret": 0.006, "cloc5": 0.78, "news_ok": False,
        },
        # Row 2: Overextended gap_z=2.4 (> 1.5) -> MUST NOT trigger S_Long_CatRev!
        {
            "d": "20240103", "sym": "META", "dv20": 9e7, "pre_cnt": 2.0, "pre_qm": 0.55, "pre_qmin": 0.10, "pre_qmax": 0.80,
            "pos_20d": 0.18, "mom_5d": -0.02, "gap": 0.050, "gap_z": 2.4, "b1_ret": 0.006, "cloc5": 0.78, "news_ok": True,
        },
        # Row 3: Overbought pos_20d=0.80 (>= 0.30) -> MUST NOT trigger S_Long_CatRev!
        {
            "d": "20240103", "sym": "AAPL", "dv20": 9e7, "pre_cnt": 2.0, "pre_qm": 0.55, "pre_qmin": 0.10, "pre_qmax": 0.80,
            "pos_20d": 0.80, "mom_5d": 0.03, "gap": 0.012, "gap_z": 0.6, "b1_ret": 0.006, "cloc5": 0.78, "news_ok": True,
        },
    ])
    masks = vmod.compute_vanguard_trigger_masks(df_cat)
    assert list(masks["c_s_long"]) == [True, False, False, False]

    # IS-only VWAP selection invariance under adversarial OOS poisoning
    rng = np.random.default_rng(19)
    dates_is_oos = [d.strftime("%Y%m%d") for d in pd.bdate_range("2021-01-04", "2024-06-28")]
    rows = []
    for d in dates_is_oos:
        for k, sym in enumerate(("NVDA", "MSFT", "TSLA", "META")):
            is_lg = k % 2 == 0
            rows.append({
                "d": d, "sym": sym, "open_0940": 100.0 + k, "vol20": 0.02, "dv20": 9e7,
                "gap": 0.01 if is_lg else 0.05, "gap_z": 0.6 if is_lg else 2.6,
                "rvol5": 1.6, "cloc5": 0.80 if is_lg else 0.15, "b1_ret": 0.005 if is_lg else -0.004,
                "pre_cnt": 2.0 if is_lg else 0.0, "pre_qm": 0.55 if is_lg else 0.0,
                "pre_qmin": 0.10 if is_lg else 0.0, "pre_qmax": 0.75 if is_lg else 0.0,
                "mom_5d": -0.02 if is_lg else 0.04, "pos_20d": 0.15 if is_lg else 0.88,
                "is_event_0940": True,
                "pred_cat_short": float(rng.normal(0.003, 0.005)),
                "pred_lgb_short": float(rng.normal(0.003, 0.005)),
                "pred_gate_short": float(rng.normal(0.003, 0.005)),
                "pred_cat_long": float(rng.normal(0.004, 0.005)),
                "pred_lgb_long": float(rng.normal(0.004, 0.005)),
                "pred_gate_long": float(rng.normal(0.004, 0.005)),
                "ret_sh_vwap_0": float(rng.normal(0.005, 0.010)),
                "ret_sh_vwap_1": float(rng.normal(0.002, 0.010)),
                "ret_lg_vwap_0": float(rng.normal(0.002, 0.010)),
                "ret_lg_vwap_1": float(rng.normal(0.006, 0.008)),
            })
    wf_full = pd.DataFrame(rows)
    vwap_grid = ((0.0, "09:40"), (0.015, "09:40"))
    wf_poison = wf_full.copy()
    oos_m = wf_poison["d"] >= "20230101"
    for col in ("ret_sh_vwap_0", "ret_sh_vwap_1", "ret_lg_vwap_0", "ret_lg_vwap_1"):
        wf_poison.loc[oos_m, col] = -0.99 if col.endswith("_1") else 0.99
    assert vmod.select_is_vwap_configs(wf_full, vwap_grid, is_end="20221230") == vmod.select_is_vwap_configs(wf_poison, vwap_grid, is_end="20221230")

    cutoff = "20230915"
    sig_full = vmod.build_vanguard_signal_table(
        wf_full, short_ret_col="ret_sh_vwap_0", long_ret_col="ret_lg_vwap_1",
        short_vwap=(0.0, "09:40"), long_vwap=(0.015, "09:40"), ml_thr_short=-0.20, ml_thr_long=-0.20, long_mode="s_long_catrev",
    )
    sig_trunc = vmod.build_vanguard_signal_table(
        wf_full[wf_full["d"] <= cutoff].copy(), short_ret_col="ret_sh_vwap_0", long_ret_col="ret_lg_vwap_1",
        short_vwap=(0.0, "09:40"), long_vwap=(0.015, "09:40"), ml_thr_short=-0.20, ml_thr_long=-0.20, long_mode="s_long_catrev",
    )
    sub_full = sig_full[sig_full["d"] <= cutoff].reset_index(drop=True)
    assert "S_Long_CatRev" in set(sub_full["leg_tag"])
    assert float(np.max(np.abs(sub_full["ml_z"].to_numpy() - sig_trunc["ml_z"].to_numpy()))) == 0.0
    assert float(np.max(np.abs(sub_full["prio"].to_numpy() - sig_trunc["prio"].to_numpy()))) == 0.0


def test_cost_aware_topk_loss_single_row_days_produce_finite_gradients() -> None:
    """P1-1 regression: 1-row trading days MUST NOT trigger sqrt(0) inf/NaN gradients."""
    import torch

    vmod = _load_mod("vanguard_04_loss", US_CENTURION_DIR / "04_build_and_train_vanguard.py")
    score = torch.tensor(
        [[0.2, 0.0, 0.0], [0.5, -0.3, 0.1], [-0.4, 0.0, 0.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    y = torch.tensor(
        [[0.01, 0.0, 0.0], [0.02, -0.01, 0.005], [-0.02, 0.0, 0.0]],
        dtype=torch.float32,
    )
    mask = torch.tensor(
        [[True, False, False], [True, True, True], [True, False, False]],
        dtype=torch.bool,
    )
    loss = vmod.cost_aware_topk_loss(score, y, mask)
    assert torch.isfinite(loss).item()
    loss.backward()
    assert score.grad is not None and torch.isfinite(score.grad).all().item()


def test_causal_ml_z_live_vs_train_parity_and_nan_column_fail_closed() -> None:
    """P1-1 & P1-2 regression: all-NaN pred column raises ValueError; live compute_causal_z_for_day matches training <=1e-6."""
    vmod = _load_mod("vanguard_04_loss", US_CENTURION_DIR / "04_build_and_train_vanguard.py")
    rng = np.random.default_rng(2026)
    days = [d.strftime("%Y%m%d") for d in pd.bdate_range("2025-01-02", periods=45)]
    rows = []
    for di, d in enumerate(days):
        const_day = di % 2 == 0  # Half of days have std == 0 (mimicking constant LGBM outputs!)
        for k in range(5):
            rows.append(
                {
                    "d": d,
                    "sym": f"S{k}",
                    "pred_cat_short": float(rng.normal(0.002, 0.004)),
                    "pred_lgb_short": 0.001 if const_day else float(rng.normal(0.001, 0.003)),
                    "pred_gate_short": float(rng.normal(0.003, 0.006)),
                }
            )
    wf = pd.DataFrame(rows)
    cols = ("pred_cat_short", "pred_lgb_short", "pred_gate_short")

    # 1. Exact parity on target day D between offline compute_causal_expanding_ml_z and live compute_causal_z_for_day
    z_train = vmod.compute_causal_expanding_ml_z(wf, cols, min_days=10)
    target_d = days[-1]
    hist_df = wf[wf["d"] < target_d].copy()
    day_df = wf[wf["d"] == target_d].copy()
    z_live = vmod.compute_causal_z_for_day(
        hist_df,
        {c: day_df[c].to_numpy(dtype=np.float32) for c in cols},
        cols,
        min_days=10,
    )
    z_train_day = z_train.loc[day_df.index].to_numpy(dtype=np.float32)
    max_diff = float(np.max(np.abs(z_live - z_train_day)))
    assert max_diff <= 1e-6, f"Live vs train ml_z parity drift: {max_diff}"

    # 2. All-NaN prediction column MUST raise ValueError (never silently map to z=0)
    wf_nan = wf.copy()
    wf_nan["pred_gate_short"] = np.nan
    with pytest.raises(ValueError, match="no finite values"):
        vmod.compute_causal_expanding_ml_z(wf_nan, cols, min_days=10)
    with pytest.raises(ValueError, match="no finite values"):
        vmod.compute_causal_z_for_day(
            wf_nan[wf_nan["d"] < target_d],
            {c: day_df[c].to_numpy(dtype=np.float32) for c in cols},
            cols,
            min_days=10,
        )


def test_daily_refresh_dual_fails_closed_when_long_gate_has_nan_weights(tmp_path: Path) -> None:
    """P1-1 regression: dual live inference MUST raise RuntimeError on NaN long gate weights (never silently emit 0 LONGs)."""
    import lightgbm as lgb
    import torch
    from catboost import CatBoostRegressor

    rmod = _load_mod("centurion_daily_refresh_nan", US_CENTURION_DIR / "daily_refresh.py")
    tmod = _load_mod("centurion_train_02_nan", US_CENTURION_DIR / "02_train_centurion_colab.py")
    tmp_cache = tmp_path / "cache"
    tmp_models = tmp_path / "models"
    tmp_cache.mkdir()
    tmp_models.mkdir()

    feats_short = ["gap_z", "rvol5", "cloc5", "b1_z", "vol20"]
    feats_long = [*feats_short, "hammer_strength", "dip_oversold"]
    mkt_cols = ["spy_mom_20d", "spy_vol_20d", "mkt_b1"]
    rng = np.random.default_rng(77)

    X_s = rng.normal(size=(80, len(feats_short))).astype(np.float32)
    X_l = rng.normal(size=(80, len(feats_long))).astype(np.float32)
    y = rng.normal(size=80).astype(np.float32)

    lgb.LGBMRegressor(n_estimators=4, num_leaves=4, min_child_samples=5, verbose=-1).fit(X_s, y).booster_.save_model(
        str(tmp_models / "vanguard_short_lgb.txt")
    )
    CatBoostRegressor(iterations=4, depth=2, verbose=0, allow_writing_files=False).fit(X_s, y).save_model(str(tmp_models / "vanguard_short_cat.cbm"))
    lgb.LGBMRegressor(n_estimators=4, num_leaves=4, min_child_samples=5, verbose=-1).fit(X_l, y).booster_.save_model(
        str(tmp_models / "vanguard_long_lgb.txt")
    )
    CatBoostRegressor(iterations=4, depth=2, verbose=0, allow_writing_files=False).fit(X_l, y).save_model(str(tmp_models / "vanguard_long_cat.cbm"))

    net_s = tmod.CenturionEventGateNet(len(feats_short), len(mkt_cols), d_model=32, nhead=4, dropout=0.25)
    torch.save({"d_feat": len(feats_short), "d_mkt": len(mkt_cols), "states": [net_s.state_dict()]}, tmp_models / "vanguard_short_gate_5s.pt")

    # Corrupt long gate checkpoint with NaN weights (exact production failure mode)
    net_l = tmod.CenturionEventGateNet(len(feats_long), len(mkt_cols), d_model=32, nhead=4, dropout=0.25)
    bad_state = {k: torch.full_like(v, float("nan")) for k, v in net_l.state_dict().items()}
    torch.save({"d_feat": len(feats_long), "d_mkt": len(mkt_cols), "states": [bad_state]}, tmp_models / "vanguard_long_gate_5s.pt")

    (tmp_models / "vanguard_live_meta.json").write_text(
        json.dumps({"long_mode": "s_long_catrev", "feats_short": feats_short, "feats_long": feats_long, "mkt_cols": mkt_cols}),
        encoding="utf-8",
    )
    hist_days = [f"202611{d:02d}" for d in range(2, 28)]
    pd.DataFrame({"d": hist_days, "sym": ["AAPL"] * len(hist_days), "gap_z": [2.0] * len(hist_days), "rvol5": [2.0] * len(hist_days), "pre_cnt": [1.0] * len(hist_days)}).to_parquet(
        tmp_cache / "intraday_event_panel.parquet", index=False
    )
    pd.DataFrame(
        {
            "d": hist_days,
            "is_event_0940": [True] * len(hist_days),
            "pre_cnt": [1.0] * len(hist_days),
            "pre_qm": [0.4] * len(hist_days),
            "dv20": [9e7] * len(hist_days),
            "pred_cat_short": np.linspace(-0.01, 0.01, len(hist_days)),
            "pred_lgb_short": np.linspace(-0.01, 0.01, len(hist_days)),
            "pred_gate_short": np.linspace(-0.01, 0.01, len(hist_days)),
            "pred_cat_long": np.linspace(-0.01, 0.01, len(hist_days)),
            "pred_lgb_long": np.linspace(-0.01, 0.01, len(hist_days)),
            "pred_gate_long": np.linspace(-0.01, 0.01, len(hist_days)),
        }
    ).to_parquet(tmp_cache / "vanguard_preds_wf.parquet", index=False)

    bars_p = tmp_path / "bars.json"
    bars_p.write_text(
        json.dumps(
            [
                {
                    "sym": "SMCI", "bar_date": "2026-12-15", "prev_feature_date": "2026-12-14", "news_ok": True,
                    "open_1d": 50.0, "open_0940": 49.75, "vol20": 0.02, "dv20": 9e7,
                    "gap": 0.07, "gap_z": 3.5, "rvol5": 2.5, "cloc5": 0.10, "b1_ret": -0.005, "b1_z": -0.25,
                    "pre_cnt": 1.0, "pre_qm": 0.4, "pre_qmin": 0.1, "pre_qmax": 0.6,
                    "mom_5d": 0.05, "pos_20d": 0.90, "spy_mom_20d": 0.01, "spy_vol_20d": 0.01, "mkt_b1": 0.001,
                }
            ]
        ),
        encoding="utf-8",
    )

    orig_cache, orig_models = rmod.CACHE_DIR, rmod.MODELS_DIR
    rmod.CACHE_DIR = tmp_cache
    rmod.MODELS_DIR = tmp_models
    try:
        # V2_ShortOnly succeeds cleanly even when long gate is NaN
        ok_sh = rmod.run_morning_0935(
            as_of="2026-12-15", bars_json=str(bars_p), live_strict=True, include_vanguard_long=False, use_vanguard_short=True
        )
        assert ok_sh["use_vanguard_short"] is True

        # dual MUST fail closed with RuntimeError (never silently swallow NaN long gate!)
        with pytest.raises(RuntimeError, match="Non-finite weight"):
            rmod.run_morning_0935(
                as_of="2026-12-15", bars_json=str(bars_p), live_strict=True, include_vanguard_long=True
            )
    finally:
        rmod.CACHE_DIR, rmod.MODELS_DIR = orig_cache, orig_models


def test_vanguard_04_same_bar_arm_intrabar_reversal_and_luld_enrichment(tmp_path: Path) -> None:
    """[M-5] & [H-7] regression for `04_build_and_train_vanguard.py` & `daily_refresh.py`:
    1. `simulate_bar_by_bar_stop_and_trail` catches same-bar arm + intra-bar bounce/pullback sweep.
    2. `enrich_event_panel_with_5m_vwap_grid` & `enrich_event_panel_with_5m_trail_grid` handle LULD 09:45 resumption & unfilled.
    3. `daily_refresh._resolve_bar_end_0935_entry_px` computes `open_1d * (1 + b1_ret)` when `open_0940` is omitted.
    """
    vmod = _load_mod("vanguard_04_m5", US_CENTURION_DIR / "04_build_and_train_vanguard.py")
    rmod = _load_mod("centurion_dr_m5", US_CENTURION_DIR / "daily_refresh.py")

    # 1. SHORT same-bar arm + green bounce sweep (`bc > bo & bh >= trail_px`):
    # Entry O=100; Bar 1 O=98.2, L=96.0 (+4% >= 2% arm, giveback=0.5 -> trail_px=98.0), bounces to H=98.8 (>=98.0!),
    # closes C=98.4? No, test C=98.5 is >=98.0; to test the missed-by-close case, use arm=0.04, giveback=0.25 -> locked=3% -> trail_px=97.0:
    # Bar 1: O=96.2, L=96.0 (+4% -> trail_px=97.0), rips to H=97.4 (>=97.0!), fades to C=96.6 (bc=96.6 > bo=96.2, bc < 97.0), Bar 2 drops to 88.0!
    ret_s = vmod.simulate_bar_by_bar_stop_and_trail(
        np.array([100.0, 96.2, 96.5]),
        np.array([100.5, 97.4, 96.6]),
        np.array([96.5, 96.0, 87.5]),
        np.array([96.8, 96.6, 88.0]),
        start_idx=0, stop_pct=0.04, trail_arm_pct=0.04, trail_giveback=0.25, side="SHORT",
    )
    assert pytest.approx(ret_s, abs=1e-9) == 0.03

    # LONG symmetry: Bar 1 O=103.8, H=104.0 (+4% -> trail_px=103.0), dips to L=102.6 (<=103.0!), closes C=103.4 (bc < bo, bc > 103.0), Bar 2 rallies to 112.0!
    ret_l = vmod.simulate_bar_by_bar_stop_and_trail(
        np.array([100.0, 103.8, 103.5]),
        np.array([103.5, 104.0, 112.5]),
        np.array([99.5, 102.6, 103.2]),
        np.array([103.2, 103.4, 112.0]),
        start_idx=0, stop_pct=0.04, trail_arm_pct=0.04, trail_giveback=0.25, side="LONG",
    )
    assert pytest.approx(ret_l, abs=1e-9) == 0.03

    # 2. LULD 09:40 missing -> 09:45 deferred fill vs unfilled in `enrich_event_panel_with_5m_vwap_grid` & `trail_grid`
    ib_dir = tmp_path / "ib"
    ib_dir.mkdir()
    pd.DataFrame([
        {"date": "20260501 09:35", "open": 100.0, "high": 108.0, "low": 99.8, "close": 108.0, "volume": 50000.0},
        {"date": "20260501 09:45", "open": 110.0, "high": 110.5, "low": 104.0, "close": 105.0, "volume": 40000.0},
        {"date": "20260501 15:55", "open": 105.0, "high": 105.2, "low": 104.0, "close": 104.5, "volume": 40000.0},
    ]).to_csv(ib_dir / "LULD1_5m_raw.csv", index=False)
    pd.DataFrame([
        {"date": "20260501 09:35", "open": 100.0, "high": 112.0, "low": 99.8, "close": 112.0, "volume": 50000.0},
        {"date": "20260501 10:20", "open": 120.0, "high": 121.0, "low": 115.0, "close": 116.0, "volume": 40000.0},
        {"date": "20260501 15:55", "open": 116.0, "high": 116.5, "low": 114.0, "close": 115.0, "volume": 40000.0},
    ]).to_csv(ib_dir / "LULD2_5m_raw.csv", index=False)

    ev_in = pd.DataFrame([
        {"d": "20260501", "sym": "LULD1", "open_0940": 108.0, "vol20": 0.02, "gap_z": 3.2, "rvol5": 2.5, "pre_cnt": 0.0, "is_event_0940": True},
        {"d": "20260501", "sym": "LULD2", "open_0940": 112.0, "vol20": 0.02, "gap_z": 3.8, "rvol5": 3.0, "pre_cnt": 0.0, "is_event_0940": True},
    ])
    enr_vwap = vmod.enrich_event_panel_with_5m_vwap_grid(ev_in, ib_dir, vwap_grid=((0.0, "09:40"),), max_workers=1).set_index("sym")
    enr_trail = vmod.enrich_event_panel_with_5m_trail_grid(ev_in, ib_dir, trail_grid=((0.0, 0.0),), max_workers=1).set_index("sym")
    for enr, col in ((enr_vwap, "ret_sh_vwap_0"), (enr_trail, "ret_sh_trail_0")):
        assert enr.loc["LULD1", "entry_status"] == "filled_0945_luld"
        assert pytest.approx(float(enr.loc["LULD1", "open_0940"]), abs=1e-6) == 110.0
        assert pytest.approx(float(enr.loc["LULD1", col]), abs=1e-5) == (1.0 - 104.5 / 110.0)
        assert enr.loc["LULD2", "entry_status"] == "unfilled"
        assert bool(enr.loc["LULD2", "is_unfilled"]) is True
        assert float(enr.loc["LULD2", col]) == 0.0

    # 3. [H-7] Bar-End 09:35 entry price resolution when `open_0940` is omitted in live 09:35 payload
    px_live = rmod._resolve_bar_end_0935_entry_px({"open_1d": 200.0, "b1_ret": -0.025})
    assert pytest.approx(px_live, abs=1e-6) == 195.0

