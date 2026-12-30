"""Offline unit tests for US SuperCore Stage 5 fault-isolated bundle builder & incremental refresher."""
from __future__ import annotations

import json
import sys
from pathlib import Path

try:
    import qlib as _compiled_qlib  # noqa: F401
except Exception:
    pass

_QLIB_ROOT = Path(__file__).resolve().parents[2]
if str(_QLIB_ROOT) not in sys.path:
    sys.path.append(str(_QLIB_ROOT))

import numpy as np
import pandas as pd
import pytest
import torch

from us_supercore._refresh_common import MASTERFactorGateNet, SuperCoreRefreshError
from us_supercore._refresh_stage5 import (
    STAGE5_CHAMPION_MG_GROUP,
    STAGE5_CHAMPION_TREE_GROUPS,
    STAGE5_META_FILENAME,
    STAGE5_REGIME_FILENAME,
    STAGE5_SIGNAL_COLS,
    STAGE5_SIGNALS_FILENAME,
    audit_stage5_checkpoints,
    build_stage5_regime_d1_df,
    compose_stage5_signals_df,
    export_stage5_bundle,
    infer_stage5_oos_dates,
    run_stage5_incremental_refresh,
)


def _make_synthetic_inputs(n_days: int = 8, n_syms: int = 12):
    dates = pd.bdate_range("2026-12-01", periods=n_days)
    syms = [f"SYM{i:02d}" for i in range(n_syms)]
    rng = np.random.default_rng(42)

    pred_rows = []
    ov_rows = []
    rule_mat = np.zeros((n_days, n_syms), dtype=np.float64)
    valid_base = np.ones((n_days, n_syms), dtype=bool)
    valid_base[:, -1] = False  # Last symbol outside valid_base must be dropped

    for t, d in enumerate(dates):
        for j, s in enumerate(syms):
            rule_mat[t, j] = rng.normal()
            is_q = j == 0
            is_bo = j == 1 and t % 2 == 0
            base_sc = -9.0 if is_q else float(rng.normal())
            ov_rows.append({"date": d.strftime("%Y-%m-%d"), "symbol": s, "score_supercore": base_sc})
            pred_rows.append(
                {
                    "date": d.strftime("%Y-%m-%d"),
                    "symbol": s,
                    "s5_g0_clean_flow_h40_lgb": float(rng.normal()),
                    "s5_g0_clean_flow_h40_cat": float(rng.normal()),
                    "s5_g1_clean_flow_h20_lgb": float(rng.normal()),
                    "s5_g1_clean_flow_h20_cat": float(rng.normal()),
                    "s5_g2_dyn_sh_h40_lgb": float(rng.normal()),
                    "s5_g2_dyn_sh_h40_cat": float(rng.normal()),
                    "s5_g3_dyn_sh_h20_lgb": float(rng.normal()),
                    "s5_g3_dyn_sh_h20_cat": float(rng.normal()),
                    "s5_g4_s5_mg20_5s_mg5": float(rng.normal()),
                    "is_quality_vetoed": is_q,
                    "pit_quality_veto_v2": is_q,
                    "is_blowoff_reversal": is_bo,
                }
            )
    return dates, syms, valid_base, rule_mat, pd.DataFrame(pred_rows), pd.DataFrame(ov_rows)


def test_compose_stage5_signals_veto_and_exact_schema() -> None:
    dates, syms, valid_base, rule_mat, preds_df, ov_df = _make_synthetic_inputs()
    out = compose_stage5_signals_df(
        preds_df,
        ov_df,
        dates_b=dates,
        syms=syms,
        valid_base=valid_base,
        zero_ml_rule_mat=rule_mat,
    )
    assert tuple(out.columns) == STAGE5_SIGNAL_COLS
    # Last symbol (SYM11) has valid_base=False so must be excluded
    assert "SYM11" not in set(out["symbol"])
    assert len(out) == len(dates) * (len(syms) - 1)
    assert np.isfinite(out["score_stage5"]).all()

    # Quality vetoed (SYM00) and blowoff days (SYM01 on even t) must equal -9.0
    sym00 = out[out["symbol"] == "SYM00"]
    assert (sym00["score_stage5"] == -9.0).all()
    assert sym00["is_stage5_vetoed"].all()

    sym01_bo = out[(out["symbol"] == "SYM01") & (out["is_blowoff_reversal"])]
    assert not sym01_bo.empty
    assert (sym01_bo["score_stage5"] == -9.0).all()

    # Non-vetoed rows must NOT be -9.0 and must match score_stage5_raw_pre_veto
    clean = out[~out["is_stage5_vetoed"]]
    assert np.allclose(clean["score_stage5"], clean["score_stage5_raw_pre_veto"], atol=1e-12)


def test_build_stage5_regime_d1_merges_and_deduplicates(tmp_path: Path) -> None:
    dates = pd.bdate_range("2026-12-01", periods=5)
    mg = pd.DataFrame(
        {
            "date": [d.strftime("%Y-%m-%d") for d in dates],
            "ust_2y": [4.2, 4.3, 4.4, 4.5, 4.6],
            "ust_10y": [4.4, 4.5, 4.6, 4.7, 4.8],
            "yc_2s10s": [0.2] * 5,
            "yc_3m10y": [0.1] * 5,
            "d_ust2y_20d": [0.1, 0.2, 0.3, 0.4, 0.5],
            "d_ust2y_60d": [0.2, 0.3, 0.5, 0.6, 0.8],
            "rate_shock_flag": [False, False, False, True, True],
            "vix_d1": [15.0] * 5,
            "skew_d1": [130.0] * 5,
            "vrp_d1": [2.0] * 5,
        }
    )
    s5m = pd.DataFrame(
        {
            "yc_vol_20d": [0.05, 0.06, 0.09, 0.11, 0.12],
            "move_proxy_20d": [75.0, 80.0, 92.0, 105.0, 110.0],
            "rate_tightening_regime": [0.0, 0.0, 1.0, 2.0, 2.0],
        },
        index=dates,
    )
    p_mg = tmp_path / "macro_gate.parquet"
    p_s5m = tmp_path / "s5_regime.parquet"
    mg.to_parquet(p_mg, index=False)
    s5m.to_parquet(p_s5m)

    out = build_stage5_regime_d1_df(p_mg, p_s5m)
    assert len(out) == 5
    assert list(out["date"]) == [d.strftime("%Y-%m-%d") for d in dates]
    assert "yc_vol_20d" in out.columns and "rate_tightening_regime" in out.columns
    assert out["yc_vol_20d"].iloc[-1] == pytest.approx(0.12)
    assert out["rate_shock_flag"].dtype == bool


def test_audit_stage5_checkpoints_fail_closed_on_nan(tmp_path: Path) -> None:
    ckpt = tmp_path / "checkpoints"
    for g in STAGE5_CHAMPION_TREE_GROUPS:
        gd = ckpt / g
        gd.mkdir(parents=True)
        (gd / "lgb_seed0.txt").write_text("tree\n", encoding="utf-8")
        (gd / "cat_seed0.cbm").write_bytes(b"catboost_stub")
        (gd / "trees_meta.json").write_text(json.dumps({"tree_spec": [["f1", 1]], "last_fold": 18}), encoding="utf-8")

    mg_dir = ckpt / STAGE5_CHAMPION_MG_GROUP
    mg_dir.mkdir(parents=True)
    net = MASTERFactorGateNet(d_feat=2, d_mkt=2)
    sd_ok = net.state_dict()
    torch.save({"state_dicts": [sd_ok], "mono_spec": [["f1", 1], ["f2", -1]], "mkt_cols": ["m1", "m2"]}, mg_dir / "master_gate_5s.pt")

    res_ok = audit_stage5_checkpoints(ckpt)
    assert res_ok[STAGE5_CHAMPION_MG_GROUP]["non_finite"] == 0

    # Inject NaN into PyTorch weights -> must fail closed!
    sd_bad = {k: v.clone() for k, v in sd_ok.items()}
    first_k = next(iter(sd_bad))
    sd_bad[first_k].fill_(float("nan"))
    torch.save({"state_dicts": [sd_bad], "mono_spec": [["f1", 1], ["f2", -1]], "mkt_cols": ["m1", "m2"]}, mg_dir / "master_gate_5s.pt")
    with pytest.raises(SuperCoreRefreshError):
        audit_stage5_checkpoints(ckpt)


def test_export_idempotent_and_insample_guard(tmp_path: Path) -> None:
    dates, syms, _, _, preds_df, ov_df = _make_synthetic_inputs(n_days=6, n_syms=10)
    s5_root = tmp_path / "stage5_root"
    sc_dir = tmp_path / "sc_cache"
    ap_dir = tmp_path / "ap_cache"
    for p in (s5_root / "overnight", s5_root / "alphapilot", sc_dir, ap_dir):
        p.mkdir(parents=True, exist_ok=True)

    preds_df.to_parquet(s5_root / "overnight" / "stage5_supercore_preds_wf.parquet", index=False)
    (s5_root / "overnight" / "stage5_supercore_train_meta.json").write_text(
        json.dumps({"fold_audit_h40": [{"train_end_date": "2026-12-08"}], "fold_audit_h20": [{"train_end_date": "2026-12-08"}]}),
        encoding="utf-8",
    )
    ov_df.to_parquet(sc_dir / "supercore_overnight_signals.parquet", index=False)
    mg_df = pd.DataFrame(
        {
            "date": [d.strftime("%Y-%m-%d") for d in dates],
            "ust_2y": 4.2,
            "ust_10y": 4.5,
            "yc_2s10s": 0.3,
            "yc_3m10y": 0.1,
            "d_ust2y_20d": 0.05,
            "d_ust2y_60d": 0.10,
            "rate_shock_flag": False,
            "vix_d1": 15.0,
            "skew_d1": 130.0,
            "vrp_d1": 2.0,
        }
    )
    mg_df.to_parquet(sc_dir / "supercore_macro_gate_d1.parquet", index=False)

    # Synthetic US Apex cache files
    ap_trees = pd.DataFrame(
        [
            {"date": d, "symbol": s, "pred_lgb_mono": float(j), "pred_cat_mono": float(j)}
            for d in dates
            for j, s in enumerate(syms)
        ]
    )
    ap_panel = pd.DataFrame(
        [
            {
                "date": d,
                "symbol": s,
                "m5_amihud_20d_fill": 0.1 * j,
                "idio_mom_120d": 0.2 * j,
                "fip_cont_60d": 0.3 * j,
                "anal_fb_60d": 0.1 * j,
                "fb_sent_20d": 0.05 * j,
            }
            for d in dates
            for j, s in enumerate(syms)
        ]
    )
    ap_trees.to_parquet(ap_dir / "pred_monotone_trees.parquet", index=False)
    ap_panel.to_parquet(ap_dir / "us_apex_panel.parquet", index=False)

    r1 = export_stage5_bundle(
        stage5_root=s5_root,
        target_dir=s5_root,
        supercore_cache_dir=sc_dir,
        apex_cache_dir=ap_dir,
        infer_tail_oos=False,
    )
    df1 = pd.read_parquet(s5_root / STAGE5_SIGNALS_FILENAME)
    r2 = export_stage5_bundle(
        stage5_root=s5_root,
        target_dir=s5_root,
        supercore_cache_dir=sc_dir,
        apex_cache_dir=ap_dir,
        infer_tail_oos=False,
    )
    df2 = pd.read_parquet(s5_root / STAGE5_SIGNALS_FILENAME)
    assert r1["ok"] and r2["ok"]
    pd.testing.assert_frame_equal(df1, df2)
    assert (s5_root / STAGE5_REGIME_FILENAME).is_file()
    assert (s5_root / STAGE5_META_FILENAME).is_file()

    # Incremental refresh with no new dates must be no-op up_to_date
    st_noop = run_stage5_incremental_refresh(
        target_dir=s5_root,
        stage5_root=s5_root,
        supercore_cache_dir=sc_dir,
        apex_cache_dir=ap_dir,
    )
    assert st_noop["status"] == "up_to_date"

    # In-sample inference guard must block date <= train_end
    with pytest.raises(SuperCoreRefreshError, match="in-sample"):
        infer_stage5_oos_dates(
            ["2026-12-03"],
            checkpoints_dir=s5_root / "overnight" / "checkpoints",
            stage5_root=s5_root,
            supercore_cache_dir=sc_dir,
            apex_cache_dir=ap_dir,
            allow_insample=False,
        )


def test_infer_stage5_merges_internal_alphapilot_and_optiv_and_guards_partial_nan(tmp_path: Path) -> None:
    """Regression: Stage 5 OOS inference must merge `internal/alphapilot_stock_orth_d1` & `internal/opt_iv_stock_d1`
    and fail closed if any multi-day target has an all-NaN cross-sectional feature column."""
    import lightgbm as lgb
    from catboost import CatBoostRegressor

    s5_root = tmp_path / "stage5_root"
    sc_dir = tmp_path / "sc_cache"
    ap_dir = tmp_path / "ap_cache"
    ckpt = s5_root / "overnight" / "checkpoints"
    for p in (ckpt, s5_root / "alphapilot", sc_dir / "internal", ap_dir):
        p.mkdir(parents=True, exist_ok=True)

    (s5_root / "overnight" / "stage5_supercore_train_meta.json").write_text(
        json.dumps({"fold_audit_h40": [{"train_end_date": "2026-06-30"}], "fold_audit_h20": [{"train_end_date": "2026-06-30"}]}),
        encoding="utf-8",
    )

    feats = ["idio_mom_120d", "ats_log_20d", "opt_beta_dvix_60"]
    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(40, len(feats))).astype(np.float32)
    y_tr = (0.3 * X_tr[:, 0] + 0.2 * X_tr[:, 1] - 0.1 * X_tr[:, 2]).astype(np.float32)

    for g in STAGE5_CHAMPION_TREE_GROUPS:
        gd = ckpt / g
        gd.mkdir(parents=True, exist_ok=True)
        dtrain = lgb.Dataset(X_tr, label=y_tr)
        bst = lgb.train({"objective": "regression", "verbosity": -1, "min_data_in_leaf": 5, "num_threads": 1}, dtrain, num_boost_round=3)
        bst.save_model(str(gd / "lgb_seed0.txt"))
        cb = CatBoostRegressor(iterations=3, depth=2, verbose=False, thread_count=1, allow_writing_files=False)
        cb.fit(X_tr, y_tr)
        cb.save_model(str(gd / "cat_seed0.cbm"))
        (gd / "trees_meta.json").write_text(
            json.dumps({"tree_spec": [[f, 1] for f in feats], "last_fold": 18}),
            encoding="utf-8",
        )

    mg_dir = ckpt / STAGE5_CHAMPION_MG_GROUP
    mg_dir.mkdir(parents=True, exist_ok=True)
    net = MASTERFactorGateNet(d_feat=len(feats), d_mkt=2)
    torch.save(
        {
            "state_dicts": [net.state_dict()],
            "mono_spec": [[f, 1] for f in feats],
            "mkt_cols": ["spy_above_sma200", "ust_2y"],
        },
        mg_dir / "master_gate_5s.pt",
    )

    syms = [f"SYM{i:02d}" for i in range(6)]
    days = [pd.Timestamp("2026-12-28"), pd.Timestamp("2026-12-29")]

    # Base panel ONLY has `idio_mom_120d`; `ats_log_20d` & `opt_beta_dvix_60` live strictly in `sc_cache/internal/`
    pd.DataFrame(
        [{"date": d, "symbol": s, "idio_mom_120d": float(i) * 0.1} for d in days for i, s in enumerate(syms)]
    ).to_parquet(ap_dir / "us_apex_panel.parquet", index=False)
    pd.DataFrame(
        [{"date": d.strftime("%Y-%m-%d"), "symbol": s, "score_supercore": 1.0, "is_quality_vetoed": False} for d in days for s in syms]
    ).to_parquet(sc_dir / "supercore_overnight_signals.parquet", index=False)
    pd.DataFrame(
        [{"date": d, "symbol": s, "pit_quality_veto_v2": False} for d in days for s in syms]
    ).to_parquet(s5_root / "alphapilot" / "stage5_stock_orth_panel.parquet", index=False)
    pd.DataFrame({"spy_above_sma200": [0.04, 0.05]}, index=days).to_parquet(ap_dir / "market_state.parquet")
    pd.DataFrame({"date": days, "ust_2y": [4.1, 4.2]}).to_parquet(
        sc_dir / "internal" / "market_treasury_macro_d1.parquet", index=False
    )

    # First: `alphapilot_stock_orth_d1` covers BOTH days, `opt_iv_stock_d1` covers ONLY 2026-12-28 -> must fail closed on 2026-12-29!
    pd.DataFrame(
        [{"date": d, "symbol": s, "ats_log_20d": 10.0 + i} for d in days for i, s in enumerate(syms)]
    ).to_parquet(sc_dir / "internal" / "alphapilot_stock_orth_d1.parquet", index=False)
    pd.DataFrame(
        [{"date": days[0], "symbol": s, "opt_beta_dvix_60": -0.2 * i} for i, s in enumerate(syms)]
    ).to_parquet(sc_dir / "internal" / "opt_iv_stock_d1.parquet", index=False)

    with pytest.raises(SuperCoreRefreshError, match="2026-12-29"):
        infer_stage5_oos_dates(
            ["2026-12-28", "2026-12-29"],
            checkpoints_dir=ckpt,
            stage5_root=s5_root,
            supercore_cache_dir=sc_dir,
            apex_cache_dir=ap_dir,
        )

    # Second: once `opt_iv_stock_d1` also covers 2026-12-29, OOS inference succeeds with 100% finite outputs
    pd.DataFrame(
        [{"date": d, "symbol": s, "opt_beta_dvix_60": -0.2 * i} for d in days for i, s in enumerate(syms)]
    ).to_parquet(sc_dir / "internal" / "opt_iv_stock_d1.parquet", index=False)

    preds = infer_stage5_oos_dates(
        ["2026-12-29"],
        checkpoints_dir=ckpt,
        stage5_root=s5_root,
        supercore_cache_dir=sc_dir,
        apex_cache_dir=ap_dir,
    )
    assert len(preds) == len(syms)
    for g in STAGE5_CHAMPION_TREE_GROUPS:
        assert np.isfinite(preds[f"{g}_lgb"]).all()
        assert np.isfinite(preds[f"{g}_cat"]).all()
    assert np.isfinite(preds[f"{STAGE5_CHAMPION_MG_GROUP}_mg5"]).all()

    # Third: `us_apex_panel` missing a requested target date (2026-12-30) must fail closed
    with pytest.raises(SuperCoreRefreshError, match="2026-12-30"):
        infer_stage5_oos_dates(
            ["2026-12-29", "2026-12-30"],
            checkpoints_dir=ckpt,
            stage5_root=s5_root,
            supercore_cache_dir=sc_dir,
            apex_cache_dir=ap_dir,
        )

    # Fourth: `sync_hub=True` refuses split-brain target_dir != supercore_cache_dir
    (s5_root / STAGE5_SIGNALS_FILENAME).write_bytes(b"")
    pd.DataFrame([{"date": "2026-12-29", "symbol": "SYM00", "score_stage5": 1.0}]).to_parquet(
        s5_root / STAGE5_SIGNALS_FILENAME, index=False
    )
    with pytest.raises(SuperCoreRefreshError, match="split-brain"):
        run_stage5_incremental_refresh(
            target_dir=s5_root,
            stage5_root=s5_root,
            supercore_cache_dir=sc_dir,
            apex_cache_dir=ap_dir,
            hub_root=tmp_path / "hub",
            sync_hub=True,
        )


