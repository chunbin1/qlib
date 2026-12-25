"""Unit tests for Stage 5 SuperCore Colab L4 18-Fold Trainer (`stage5_supercore_colab.py`).

Verifies:
1. Strict trading-day Purge/Embargo invariants (`H20 >= 22td`, `H40 >= 42td`, `train_label_end_t < test_start_t`).
2. Strictly IS-only (`<= 2022-12-30`) feature selection & sign resolution (rejecting non-IS audit cutoffs).
3. Strict D-1 trading-day shift for intraday `09:35 ET` features (zero same-day EOD leakage, zero `ins_*` cols).
4. Synthetic local CPU smoke test of `run_remote_stage5_training` verifying finite checkpoints & predictions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

try:
    import qlib as _compiled_qlib  # noqa: F401
except Exception:
    pass

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

import numpy as np
import pandas as pd
import pytest

from us_supercore.experiments.stage5_supercore_colab import (
    EMBARGO_H20_TD,
    EMBARGO_H40_TD,
    IS_END_DATE,
    LABEL_SPAN_H20_TD,
    LABEL_SPAN_H40_TD,
    build_expanding_folds,
    resolve_stage5_feature_specs_is_only,
    shift_stock_panel_d1_for_intraday,
    split_purged_inner_train_val,
)


def test_build_expanding_folds_enforces_strict_trading_day_embargo() -> None:
    dates = pd.bdate_range("2015-06-01", "2026-12-22")

    f20 = build_expanding_folds(dates, embargo_td=EMBARGO_H20_TD, label_span_td=LABEL_SPAN_H20_TD)
    f40 = build_expanding_folds(dates, embargo_td=EMBARGO_H40_TD, label_span_td=LABEL_SPAN_H40_TD)
    assert len(f20) == 18
    assert len(f40) == 18

    for fold in f20:
        assert fold["gap_td"] == EMBARGO_H20_TD + 1
        assert fold["train_label_end_t"] < fold["test_t"][0]
        assert fold["label_margin_td"] >= 2
        assert fold["train_label_end_date"] < fold["test_start_date"]

    for fold in f40:
        assert fold["gap_td"] == EMBARGO_H40_TD + 1
        assert fold["train_label_end_t"] < fold["test_t"][0]
        assert fold["label_margin_td"] >= 2
        assert fold["train_label_end_date"] < fold["test_start_date"]

    # Reject under-embargoed configs
    with pytest.raises(ValueError, match="violates"):
        build_expanding_folds(dates, embargo_td=15, label_span_td=LABEL_SPAN_H20_TD)
    with pytest.raises(ValueError, match="violates"):
        build_expanding_folds(dates, embargo_td=30, label_span_td=LABEL_SPAN_H40_TD)


def test_resolve_stage5_specs_is_only_rejects_oos_cutoff_and_routes_groups() -> None:
    panel_cols = {
        "date", "symbol", "fwd_open_20", "fwd_open_40",
        "h1_late_early_ats_20d", "h1_signed_ats_20d",
        "pit_net_buyback_yield_1y", "pit_fcf_yield", "pit_quality_veto_v2",
    }
    mkt_cols = {"ust_2y", "s5_move_proxy_20d", "s5_btc_mom_20d"}

    # Must reject OOS cutoff
    with pytest.raises(RuntimeError, match="non-IS cutoff"):
        resolve_stage5_feature_specs_is_only(panel_cols, mkt_cols, {"is_end_date": "2025-12-31"})

    audit = {
        "is_end_date": IS_END_DATE,
        "features": {
            "h1_late_early_ats_20d": {"fwl_icir_20d": 1.45, "sign": 1, "group": "fg_hourly_flow"},
            "h1_signed_ats_20d": {"fwl_icir_20d": -0.85, "sign": -1, "group": "fg_hourly_flow"},
            "pit_net_buyback_yield_1y": {"fwl_icir_40d": 1.20, "sign": 1, "group": "fg_shareholder_yield_fcf"},
            "pit_fcf_yield": {"fwl_icir_40d": 0.90, "sign": 1, "group": "fg_shareholder_yield_fcf"},
            "pit_quality_veto_v2": {"fwl_icir_20d": -1.10, "sign": -1, "group": "veto"},
        },
    }
    res = resolve_stage5_feature_specs_is_only(panel_cols, mkt_cols, audit)
    assert res["is_cutoff_enforced"] == IS_END_DATE
    assert res["s5_flow_specs"] == [("h1_late_early_ats_20d", 1), ("h1_signed_ats_20d", -1)]
    assert res["s5_sh_fcf_specs"] == [("pit_net_buyback_yield_1y", 1), ("pit_fcf_yield", 1)]
    assert res["s5_veto_specs"] == [("pit_quality_veto_v2", -1)]
    assert res["s5_macro_cols"] == ["s5_btc_mom_20d", "s5_move_proxy_20d"]


def test_shift_stock_panel_d1_for_intraday_prevents_same_day_leakage() -> None:
    cal = ["20220103", "20220104", "20220105"]
    src = pd.DataFrame({
        "date": pd.to_datetime(["2022-01-03", "2022-01-04", "2022-01-05"]),
        "symbol": ["AAPL", "AAPL", "AAPL"],
        "h1_late_ats": [1.5, 2.5, 99.0],
        "ins_buy_owners_60d": [3.0, 3.0, 3.0],  # Must be stripped!
    })
    shifted = shift_stock_panel_d1_for_intraday(src, cal, ["h1_late_ats", "ins_buy_owners_60d"])
    assert "ins_buy_owners_60d" not in shifted.columns
    # On 20220104 morning 09:35, must see 20220103 EOD value (1.5), NOT 2.5!
    row_0104 = shifted[(shifted["d"] == "20220104") & (shifted["sym"] == "AAPL")]
    assert len(row_0104) == 1
    assert float(row_0104["h1_late_ats"].iloc[0]) == pytest.approx(1.5)
    # Last calendar day 20220105 has no next_td -> dropped cleanly (never mapped to same day!)
    assert "20220103" not in set(shifted["d"])
    assert 99.0 not in set(shifted["h1_late_ats"])


def test_run_remote_stage5_training_synthetic_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify full remote trainer (g0..g5 + intraday v26) produces 100% finite preds & checkpoints."""
    import torch
    import us_supercore.experiments.stage5_supercore_colab as s5c

    monkeypatch.setattr(s5c, "MG_SEEDS", [42])
    monkeypatch.setattr(s5c, "TRAIN_START_DATE", "2017-01-01")
    monkeypatch.setattr(s5c, "OOS_START_DATE", "2018-01-01")

    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2017-01-02", "2018-06-29")
    syms = [f"S{i:02d}" for i in range(55)]
    n_rows = len(dates) * len(syms)
    d_rep = np.repeat(dates, len(syms))
    s_rep = np.tile(syms, len(dates))

    all_cols = sorted(
        {c for c, _ in s5c.CORE_OPTIV_TREE_SPEC}
        | {c for c, _ in s5c.DYN_FUND_BASE_TREE_SPEC}
        | {c for c, _ in s5c.CORE_MG_SPEC}
    )
    data: dict[str, object] = {"date": d_rep, "symbol": s_rep}
    for c in all_cols:
        data[c] = rng.normal(0.0, 1.0, size=n_rows).astype(np.float32)
    data["h1_late_early_ats_20d"] = rng.normal(0.0, 1.0, size=n_rows).astype(np.float32)
    data["pit_net_buyback_yield_1y"] = rng.normal(0.0, 1.0, size=n_rows).astype(np.float32)
    data["pit_quality_veto_v2"] = (rng.uniform(0, 1, size=n_rows) < 0.08).astype(np.float32)
    data["z_rule_35"] = rng.normal(0.0, 1.0, size=n_rows).astype(np.float32)
    data["is_quality_vetoed"] = rng.uniform(0, 1, size=n_rows) < 0.08
    data["is_blowoff_reversal"] = rng.uniform(0, 1, size=n_rows) < 0.05
    data["fwd_open_1"] = rng.normal(0.0005, 0.02, size=n_rows).astype(np.float32)
    data["fwd_open_20"] = (0.01 * data["idio_mom_120d"] + rng.normal(0.0, 0.05, size=n_rows)).astype(np.float32)
    data["fwd_open_40"] = (0.015 * data["idio_mom_120d"] + rng.normal(0.0, 0.07, size=n_rows)).astype(np.float32)
    panel_df = pd.DataFrame(data)

    mkt_data = {c: rng.normal(0.0, 1.0, size=len(dates)).astype(np.float32) for c in s5c.BASE_MKT_COLS}
    mkt_data["s5_move_proxy_20d"] = rng.normal(0.0, 1.0, size=len(dates)).astype(np.float32)
    mkt_df = pd.DataFrame(mkt_data, index=dates)

    # Synthetic intraday short panel (2 events/day)
    in_rows = []
    for d in dates:
        ymd = d.strftime("%Y%m%d")
        for s in syms[:3]:
            row_i: dict[str, object] = {
                "d": ymd, "sym": s, "open_0940": 50.0, "ret_sh_ib_be_a50_f10": float(rng.normal(0.004, 0.025)),
                "gap": 0.05, "gap_z": 2.5, "dv20": 1e8, "vol20": 0.02, "trigger": "S2_OverExt",
                "s5_h1_late_early_ats_20d": float(rng.normal()), "dyn_z_demand_fund": float(rng.normal()),
            }
            for c in s5c.INTRA_BASE_SHORT_FEATS:
                row_i.setdefault(c, float(rng.normal()))
            for c in s5c.INTRA_MKT_BASE_COLS:
                row_i.setdefault(c, float(rng.normal()))
            in_rows.append(row_i)
    intra_df = pd.DataFrame(in_rows)

    work = tmp_path / "work"
    out = tmp_path / "out"
    work.mkdir()
    panel_df.to_parquet(work / "stage5_train_panel.parquet", index=False)
    mkt_df.to_parquet(work / "stage5_market_state.parquet")
    intra_df.to_parquet(work / "stage5_intra_short_panel.parquet", index=False)
    resolved = {
        "is_cutoff_enforced": IS_END_DATE,
        "s5_flow_specs": [["h1_late_early_ats_20d", 1]],
        "s5_sh_fcf_specs": [["pit_net_buyback_yield_1y", 1]],
        "s5_veto_specs": [["pit_quality_veto_v2", -1]],
        "s5_macro_cols": ["s5_move_proxy_20d"],
    }
    (work / "stage5_resolved_specs.json").write_text(json.dumps(resolved), encoding="utf-8")

    meta = s5c.run_remote_stage5_training(work, out, smoke_folds=1, run_intraday=True)
    assert len(meta["fold_audit_h20"]) == 1
    assert len(meta["fold_audit_h40"]) == 1
    assert meta["fold_audit_h20"][0]["label_margin_td"] >= 2
    assert meta["fold_audit_h40"][0]["label_margin_td"] >= 2

    preds = pd.read_parquet(out / "stage5_supercore_preds_wf.parquet")
    for col in ("s5_g0_clean_flow_h40_lgb", "s5_g1_clean_flow_h20_cat", "s5_g2_dyn_sh_h40_lgb",
                "s5_g3_dyn_sh_h20_cat", "s5_g4_s5_mg20_5s_mg5", "s5_g5_s5_mg40_5s_mg5"):
        assert col in preds.columns
        assert np.isfinite(preds[col].to_numpy(dtype=np.float64)).all()

    in_sig = pd.read_parquet(out / "stage5_v26_short_signals.parquet")
    assert not in_sig.empty
    assert np.isfinite(in_sig["ml_z"].to_numpy(dtype=np.float64)).all()

    for pt_p in sorted((out / "checkpoints").rglob("*.pt")):
        ck = torch.load(pt_p, map_location="cpu", weights_only=False)
        for sd in ck["state_dicts"]:
            for v in sd.values():
                assert torch.isfinite(v).all()


def test_h2_inner_purge_never_falls_back_to_zero_days() -> None:
    """[H-2] Adversarial regression: inner train/val split MUST NEVER degrade to 0-day purge (`all_tr_t[:-n_val]`)."""
    # 1. Under-sized fold (< emb_td + 80): e.g. 120 or 121 days for H=40 (emb_td=42, min required = 122)
    assert split_purged_inner_train_val(list(range(121)), EMBARGO_H40_TD) is None
    assert split_purged_inner_train_val(list(range(101)), EMBARGO_H20_TD) is None

    # 2. Exact tight regime that previously hit `else: all_tr_t[:-n_val]` 0-day purge fallback!
    # For N=125, emb_td=42: raw n_val = max(30, int(125*0.15)) = 30 -> 125 - 30 - 42 = 53 < 60!
    # Fixed helper adaptively shrinks n_val to 23 (125 - 42 - 60) while keeping va_t[0] - tr_t[-1] == 43 > 42!
    res_tight = split_purged_inner_train_val(list(range(125)), EMBARGO_H40_TD)
    assert res_tight is not None
    tr_t, va_t = res_tight
    assert len(tr_t) == 60
    assert len(va_t) == 23
    assert int(va_t[0]) - int(tr_t[-1]) == EMBARGO_H40_TD + 1 > EMBARGO_H40_TD

    # 3. Minimum boundary N = emb_td + 80 (122 for H=40, 102 for H=20)
    for emb in (EMBARGO_H20_TD, EMBARGO_H40_TD):
        res_min = split_purged_inner_train_val(list(range(emb + 80)), emb)
        assert res_min is not None
        tr_m, va_m = res_min
        assert len(tr_m) == 60 and len(va_m) == 20
        assert int(va_m[0]) - int(tr_m[-1]) > emb

    # 4. Sparse / non-contiguous valid trading days only widen the trading-day purge gap
    sparse_days = [t * 2 for t in range(130)]
    res_sp = split_purged_inner_train_val(sparse_days, EMBARGO_H40_TD)
    assert res_sp is not None
    tr_sp, va_sp = res_sp
    assert int(va_sp[0]) - int(tr_sp[-1]) > EMBARGO_H40_TD


