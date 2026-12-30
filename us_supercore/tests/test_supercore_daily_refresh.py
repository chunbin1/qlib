"""Unit & integration tests for US SuperCore 100 (`us_supercore/daily_refresh.py`).

Covers:
1. Checkpoint finiteness & zero-NaN contract validation.
2. Strict PIT truncation invariance (zero lookahead on overnight & intraday pipelines).
3. Pessimistic bar-by-bar ordering for `be_a50_f10` (+5% arm -> +1% lock).
4. Fail-closed isolation on network download failure, stale upstream, and missing 5m date.
5. Idempotent atomic writes & `us_hub_v1` supercore gold/view registration.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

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
import torch

from us_centurion.experiments.stage4_vanguard_v25 import (
    EXIT_SPEC_BY_NAME,
    compute_causal_z_for_day,
    simulate_bar_by_bar_ib_exit,
)
from us_data_hub.v1.hub import SUPERCORE_FILE_MAP, build_us_hub, verify_us_manifest
from us_supercore.daily_refresh import (
    BE_ARM_PCT,
    BE_LOCK_PCT,
    DEFAULT_SUPERCORE_CACHE_DIR,
    DEFAULT_SUPERCORE_MODELS_DIR,
    INTRADAY_ML_Z_FLOOR,
    INTRADAY_SIGNAL_COLS,
    MACRO_GATE_COLS,
    OVERNIGHT_SIGNAL_COLS,
    SuperCoreRefreshError,
    _atomic_to_parquet,
    _build_incremental_alphapilot_features,
    _compose_overnight_signals_df,
    _infer_overnight_models_on_dates,
    _predict_intraday_short_single_day,
    run_overnight_refresh,
    run_post_close_refresh,
    verify_pt_checkpoint_finite,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Checkpoint Finiteness & Contract Zero-NaN Tests
# ---------------------------------------------------------------------------


def test_verify_pt_checkpoint_finite_accepts_clean_and_rejects_nan_inf(tmp_path: Path) -> None:
    clean_pt = tmp_path / "clean.pt"
    torch.save(
        {
            "state_dicts": [
                {"w": torch.tensor([1.0, -2.5, 0.0]), "b": torch.tensor([0.1])},
                {"w": torch.tensor([0.5, 0.25, -0.75]), "b": torch.tensor([0.0])},
            ]
        },
        clean_pt,
    )
    audit = verify_pt_checkpoint_finite(clean_pt)
    assert audit == {"n_seeds": 2, "total_params": 8, "non_finite": 0}

    nan_pt = tmp_path / "nan.pt"
    torch.save({"state_dicts": [{"w": torch.tensor([1.0, float("nan")])}]}, nan_pt)
    with pytest.raises(SuperCoreRefreshError, match="Non-finite weights"):
        verify_pt_checkpoint_finite(nan_pt)

    inf_pt = tmp_path / "inf.pt"
    torch.save({"states": [{"w": torch.tensor([float("inf"), 0.0])}]}, inf_pt)
    with pytest.raises(SuperCoreRefreshError, match="Non-finite weights"):
        verify_pt_checkpoint_finite(inf_pt)


def test_installed_production_contracts_schema_zero_nan_and_weights() -> None:
    """Audit live installed ~/.qlib/us_supercore_{cache,models}/ & us_hub_v1 consistency."""
    if not (DEFAULT_SUPERCORE_CACHE_DIR / "supercore_overnight_signals.parquet").is_file():
        pytest.skip("SuperCore cache not installed in this environment")

    # 1. Every .pt in us_supercore_models must be 100% finite
    pts = sorted(DEFAULT_SUPERCORE_MODELS_DIR.rglob("*.pt"))
    assert len(pts) >= 5, f"Expected >=5 .pt checkpoints, found {len(pts)}"
    for pt_p in pts:
        res = verify_pt_checkpoint_finite(pt_p)
        assert res["non_finite"] == 0 and res["total_params"] > 0

    # 2. Overnight signals contract: exact columns, zero NaN/Inf on core scores, veto logic
    ov = pd.read_parquet(DEFAULT_SUPERCORE_CACHE_DIR / "supercore_overnight_signals.parquet")
    assert list(ov.columns) == list(OVERNIGHT_SIGNAL_COLS)
    assert ov["date"].min() == "2018-01-02"
    assert ov["date"].max() >= "2026-12-18"
    assert not ov.duplicated(subset=["date", "symbol"]).any()
    for col in ("score_supercore", "score_raw_pre_veto", "z_rule_35", "z_tree_mh_35", "z_mg20_ap_30", "pit_fragile_score"):
        assert np.isfinite(ov[col].to_numpy(dtype=np.float64)).all(), f"Non-finite in {col}"
    vetoed = ov["is_quality_vetoed"].to_numpy(dtype=bool)
    assert vetoed.any()
    assert np.all(ov.loc[vetoed, "score_supercore"].to_numpy() == -9.0)
    assert np.allclose(
        ov.loc[~vetoed, "score_supercore"].to_numpy(),
        ov.loc[~vetoed, "score_raw_pre_veto"].to_numpy(),
        atol=1e-7,
    )

    # 3. Macro gate D-1 contract: exact columns & zero NaN/Inf
    mc = pd.read_parquet(DEFAULT_SUPERCORE_CACHE_DIR / "supercore_macro_gate_d1.parquet")
    assert list(mc.columns) == list(MACRO_GATE_COLS)
    assert mc["date"].max() == ov["date"].max()
    for col in MACRO_GATE_COLS:
        if col not in ("date", "rate_shock_flag"):
            assert np.isfinite(mc[col].to_numpy(dtype=np.float64)).all(), f"Non-finite in macro.{col}"

    # 4. Intraday V2 & V2.5 SHORT contracts: exact columns, be_a50_f10 constants, ml_z >= -0.50
    for fn in ("supercore_intraday_be_signals.parquet", "supercore_v25_short_signals.parquet"):
        df_in = pd.read_parquet(DEFAULT_SUPERCORE_CACHE_DIR / fn)
        assert list(df_in.columns) == list(INTRADAY_SIGNAL_COLS)
        assert not df_in.empty
        assert (df_in["side"] == "SHORT").all()
        assert np.allclose(df_in["be_arm_pct"].to_numpy(), BE_ARM_PCT, atol=1e-6)
        assert np.allclose(df_in["be_lock_pct"].to_numpy(), BE_LOCK_PCT, atol=1e-6)
        assert float(df_in["ml_z"].min()) >= INTRADAY_ML_Z_FLOOR - 1e-6
        assert np.isfinite(df_in["ret_exec"].to_numpy(dtype=np.float64)).all()
        assert np.isfinite(df_in["open_0940"].to_numpy(dtype=np.float64)).all()
        assert not df_in.duplicated(subset=["d", "symbol"]).any()

    # 5. JSON metadata & status files
    meta = json.loads((DEFAULT_SUPERCORE_CACHE_DIR / "supercore_model_meta.json").read_text("utf-8"))
    assert meta["n_folds"] == 18
    status = json.loads((DEFAULT_SUPERCORE_CACHE_DIR / "supercore_refresh_status.json").read_text("utf-8"))
    assert status["status"] == "ok"


# ---------------------------------------------------------------------------
# 2. Strict PIT Truncation Consistency & Pessimistic Intraday Execution
# ---------------------------------------------------------------------------


def test_overnight_inference_truncation_invariance() -> None:
    """Mutating/appending future dates > T_cut must yield 0.0 diff on T_cut predictions & scores."""
    g5_pt = DEFAULT_SUPERCORE_MODELS_DIR / "s4_g5_ap_full_h20" / "master_gate_5s.pt"
    if not g5_pt.is_file():
        pytest.skip("SuperCore models not installed in this environment")

    g5_ckpt = torch.load(g5_pt, map_location="cpu", weights_only=False)
    g0_meta = json.loads((DEFAULT_SUPERCORE_MODELS_DIR / "s4_g0_optiv_h40" / "trees_meta.json").read_text("utf-8"))
    all_feats = sorted(
        {f for f, _ in g0_meta["tree_spec"]}
        | {f for f, _ in g5_ckpt["mono_spec"]}
        | {"m5_amihud_20d_fill", "idio_mom_120d", "fip_cont_60d", "anal_fb_60d", "fb_sent_20d"}
        | {"pit_quality_veto", "pit_fragile_score", "sue_std_8q", "ins_buy_owners_60d", "ins_net_dollar_to_dv_90d", "ats_ratio_5_60", "opt_beta_skew_60"}
    )
    mkt_cols = list(g5_ckpt["mkt_cols"])

    rng = np.random.default_rng(2026)
    dates_full = pd.bdate_range("2026-08-03", periods=45)
    t_cut = dates_full[35]
    syms = [f"SYM{i:02d}" for i in range(40)]

    # Build synthetic market_state for full dates
    mkt_full = pd.DataFrame(rng.normal(0, 1, size=(len(dates_full), len(mkt_cols))), index=dates_full, columns=mkt_cols, dtype=np.float32)
    # Build synthetic stock panel on t_cut and future day dates_full[40]
    rows = []
    for d in (t_cut, dates_full[40]):
        for s in syms:
            rec: dict[str, Any] = {"date": d, "symbol": s}
            for f in all_feats:
                rec[f] = float(rng.normal(0, 1))
            rec["pit_quality_veto"] = 1.0 if s in ("SYM00", "SYM01") else 0.0
            rec["pit_fragile_score"] = 3.0 if s in ("SYM00", "SYM01") else 0.0
            rows.append(rec)
    panel_full = pd.DataFrame(rows)

    # Truncated run: only data <= t_cut
    panel_trunc = panel_full[panel_full["date"] <= t_cut].copy()
    mkt_trunc = mkt_full.loc[mkt_full.index <= t_cut].copy()

    # Future-mutated run: wildly corrupt all market & stock values strictly AFTER t_cut (non-constant cross-section)
    mkt_mut = mkt_full.copy()
    mkt_mut.loc[mkt_mut.index > t_cut] = rng.normal(500.0, 50.0, size=mkt_mut.loc[mkt_mut.index > t_cut].shape).astype(np.float32)
    panel_mut = panel_full.copy()
    fut_mask = panel_mut["date"] > t_cut
    for f in all_feats:
        panel_mut.loc[fut_mask, f] = rng.normal(-500.0, 50.0, size=int(fut_mask.sum()))

    pred_trunc = _infer_overnight_models_on_dates(panel_trunc, mkt_trunc, [t_cut], models_dir=DEFAULT_SUPERCORE_MODELS_DIR)
    pred_mut = _infer_overnight_models_on_dates(panel_mut, mkt_mut, [t_cut, dates_full[40]], models_dir=DEFAULT_SUPERCORE_MODELS_DIR)
    pred_mut_cut = pred_mut[pred_mut["date"] == t_cut].reset_index(drop=True)

    for col in ("s4_g0_optiv_h40_lgb", "s4_g0_optiv_h40_cat", "s4_g3_optiv_h20_lgb", "s4_g3_optiv_h20_cat", "s4_g5_ap_full_h20_mg5"):
        diff = float(np.max(np.abs(pred_trunc[col].to_numpy() - pred_mut_cut[col].to_numpy())))
        assert diff <= 1e-6, f"Lookahead drift in {col}: {diff}"

    ov_trunc = _compose_overnight_signals_df(panel_trunc, pred_trunc, panel_trunc, panel_trunc[["date", "symbol", "opt_beta_skew_60"]])
    ov_mut = _compose_overnight_signals_df(panel_mut, pred_mut, panel_mut, panel_mut[["date", "symbol", "opt_beta_skew_60"]])
    ov_mut_cut = ov_mut[ov_mut["date"] == t_cut.strftime("%Y-%m-%d")].reset_index(drop=True)
    score_diff = float(np.max(np.abs(ov_trunc["score_supercore"].to_numpy() - ov_mut_cut["score_supercore"].to_numpy())))
    assert score_diff <= 1e-6, f"score_supercore truncation drift: {score_diff}"


def test_be_a50_f10_pessimistic_same_bar_order_and_causal_ml_z() -> None:
    """Verify pessimistic bar-by-bar ordering (stop checked BEFORE breakeven arming on same bar) & causal ml_z."""
    spec = EXIT_SPEC_BY_NAME["be_a50_f10"]
    stop_pct = 0.04  # initial SHORT stop at 104.0

    # Bar 0 (entry 09:40): wild single bar hits BOTH high=105 (stop breach) AND low=94 (+6% favorable > 5% arm)
    # Pessimistic rule MUST take the initial -4% stop loss, NEVER claim +1% breakeven lock!
    oa = np.array([100.0, 99.0], dtype=np.float64)
    ha = np.array([105.0, 99.5], dtype=np.float64)
    la = np.array([94.0, 98.0], dtype=np.float64)
    ca = np.array([99.0, 98.5], dtype=np.float64)
    va = np.array([1000.0, 1000.0], dtype=np.float64)
    ta = np.array(["09:40", "09:45"])
    ret_pessimistic = simulate_bar_by_bar_ib_exit(oa, ha, la, ca, va, ta, 0, stop_pct, spec, "SHORT")
    assert ret_pessimistic == pytest.approx(-stop_pct, abs=1e-9)

    # Now arm on bar 0 (low=94.5 -> +5.5% favorable, high=101 < 104), then bounce to 100 on bar 1 -> lock +1.0%!
    ha2 = np.array([101.0, 100.0], dtype=np.float64)
    la2 = np.array([94.5, 95.0], dtype=np.float64)
    ret_locked = simulate_bar_by_bar_ib_exit(oa, ha2, la2, ca, va, ta, 0, stop_pct, spec, "SHORT")
    assert ret_locked == pytest.approx(BE_LOCK_PCT, abs=1e-9)

    # Strictly < target_d causal ml_z invariance
    rng = np.random.default_rng(7)
    hist_rows = []
    for i in range(15):
        d_s = f"202601{i + 1:02d}"
        for j in range(10):
            hist_rows.append(
                {
                    "d": d_s,
                    "sym": f"S{j}",
                    "pred_cat_short": float(rng.normal(0.01, 0.02)),
                    "pred_lgb_short": float(rng.normal(0.01, 0.02)),
                    "pred_gate_short": float(rng.normal(0.01, 0.02)),
                }
            )
    hist = pd.DataFrame(hist_rows)
    live_raw = {
        "pred_cat_short": np.array([0.05, -0.02], dtype=np.float32),
        "pred_lgb_short": np.array([0.04, -0.01], dtype=np.float32),
        "pred_gate_short": np.array([0.03, 0.00], dtype=np.float32),
    }
    cols = ("pred_cat_short", "pred_lgb_short", "pred_gate_short")
    z_clean = compute_causal_z_for_day(hist[hist["d"] < "20260115"], live_raw, cols, min_days=10)
    hist_plus_future = pd.concat(
        [
            hist,
            pd.DataFrame([{"d": "20260116", "sym": "Z", "pred_cat_short": 999.0, "pred_lgb_short": 999.0, "pred_gate_short": 999.0}]),
        ],
        ignore_index=True,
    )
    z_filtered = compute_causal_z_for_day(hist_plus_future[hist_plus_future["d"] < "20260115"], live_raw, cols, min_days=10)
    assert np.allclose(z_clean, z_filtered, atol=0.0)


# ---------------------------------------------------------------------------
# 3. Fail-Closed Isolation (Network Error, Stale Upstream, Missing 5m Bars)
# ---------------------------------------------------------------------------


def test_overnight_fail_closed_on_network_error_preserves_existing_parquet(tmp_path: Path) -> None:
    cache_dir = tmp_path / "sc_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    existing_ov = pd.DataFrame(
        [
            {
                "date": "2026-12-18",
                "symbol": "NVDA",
                "score_supercore": 2.1,
                "score_raw_pre_veto": 2.1,
                "z_rule_35": 1.0,
                "z_tree_mh_35": 2.0,
                "z_mg20_ap_30": 3.0,
                "is_quality_vetoed": False,
                "pit_fragile_score": 0.0,
                "sue_std_8q": 1.2,
                "ins_buy_owners_60d": 0.0,
                "ins_net_dollar_to_dv_90d": 0.0,
                "ats_ratio_5_60": 0.1,
                "opt_beta_skew_60": 0.05,
            }
        ]
    )
    ov_path = cache_dir / "supercore_overnight_signals.parquet"
    _atomic_to_parquet(existing_ov, ov_path)
    before_sha = _sha256(ov_path)

    def _boom_fetch(url: str, dst: Path, timeout: int) -> None:
        raise SuperCoreRefreshError(f"Simulated network outage for {url}")

    with pytest.raises(SuperCoreRefreshError, match="Simulated network outage"):
        run_overnight_refresh(
            skip_download=False,
            cache_dir=cache_dir,
            models_dir=DEFAULT_SUPERCORE_MODELS_DIR,
            hub_root=None,
            sync_hub=False,
            fetch_fn=_boom_fetch,
        )

    # Production parquet MUST remain byte-for-byte intact
    assert _sha256(ov_path) == before_sha
    # Failure status MUST be logged in supercore_refresh_status.json
    st = json.loads((cache_dir / "supercore_refresh_status.json").read_text("utf-8"))
    assert st["status"] == "failed"
    assert st["mode"] == "overnight"
    assert "Simulated network outage" in str(st["error"])


def test_overnight_fail_closed_on_stale_upstream(tmp_path: Path) -> None:
    if not (DEFAULT_SUPERCORE_MODELS_DIR / "supercore_live_meta.json").is_file():
        pytest.skip("SuperCore models not installed in this environment")
    raw_dir = DEFAULT_SUPERCORE_CACHE_DIR / "alphapilot_raw"
    if not (raw_dir / "earnings_us.parquet").is_file():
        pytest.skip("AlphaPilot raw cache not populated in this environment")
    cache_dir = tmp_path / "sc_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(SuperCoreRefreshError, match="stale"):
        run_overnight_refresh(
            as_of="2099-01-01",
            skip_download=True,
            cache_dir=cache_dir,
            models_dir=DEFAULT_SUPERCORE_MODELS_DIR,
            alphapilot_raw_dir=raw_dir,
            hub_root=None,
            sync_hub=False,
        )
    st = json.loads((cache_dir / "supercore_refresh_status.json").read_text("utf-8"))
    assert st["status"] == "failed"
    assert "stale" in str(st["error"]).lower()


def test_skip_download_refuses_silent_stage4_fallback(tmp_path: Path) -> None:
    """P2 hardening: --skip-download with missing local raw cache MUST fail closed instead of falling back to stage4."""
    cache_dir = tmp_path / "empty_sc_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(SuperCoreRefreshError, match="refusing silent fallback"):
        run_overnight_refresh(
            skip_download=True,
            cache_dir=cache_dir,
            models_dir=DEFAULT_SUPERCORE_MODELS_DIR,
            hub_root=None,
            sync_hub=False,
        )
    st = json.loads((cache_dir / "supercore_refresh_status.json").read_text("utf-8"))
    assert st["status"] == "failed"


def test_intraday_predict_fails_closed_on_missing_feature_column() -> None:
    """P2 hardening: missing feature columns in _predict_intraday_short_single_day MUST raise instead of zero-filling."""
    if not (DEFAULT_SUPERCORE_MODELS_DIR / "vanguard_v2_short_gate_5s.pt").is_file():
        pytest.skip("SuperCore models not installed in this environment")
    v2_meta = json.loads((DEFAULT_SUPERCORE_MODELS_DIR / "vanguard_v2_live_meta.json").read_text("utf-8"))
    bad_df = pd.DataFrame({"d": ["20261221"], "sym": ["AAPL"], "gap_z": [3.5]})
    with pytest.raises(SuperCoreRefreshError, match="Missing required intraday feature/market columns"):
        _predict_intraday_short_single_day(
            bad_df,
            feats_short=v2_meta["feats_short"],
            mkt_cols=v2_meta["mkt_cols"],
            mkt_scale_div=None,
            lgb_path=DEFAULT_SUPERCORE_MODELS_DIR / "vanguard_v2_short_lgb.txt",
            cat_path=DEFAULT_SUPERCORE_MODELS_DIR / "vanguard_v2_short_cat.cbm",
            gate_path=DEFAULT_SUPERCORE_MODELS_DIR / "vanguard_v2_short_gate_5s.pt",
        )


def test_alphapilot_treasury_stale_fails_closed(tmp_path: Path) -> None:
    """P2 hardening: stale AlphaPilot treasury_1d_us MUST raise instead of silently ffilling old yields."""
    raw_dir = tmp_path / "raw"
    for sub in ("treasury_1d_us", "macro_1d_us", "insider_us", "kline_1d_us"):
        (raw_dir / sub).mkdir(parents=True, exist_ok=True)
    # Treasury stops 30 days before latest trading day
    pd.DataFrame(
        {"trade_date": ["2026-11-01"], "month3": [4.0], "year2": [4.2], "year5": [4.3], "year10": [4.5], "year30": [4.7]}
    ).to_parquet(raw_dir / "treasury_1d_us" / "2026.parquet", index=False)
    pd.DataFrame(
        {"datetime": ["2026-11-01"], "cpi_yoy": [2.5], "core_cpi_yoy": [2.6], "unemployment": [4.1], "nonfarm_payrolls": [150.0], "jobless_claims": [220.0], "fed_rate": [4.5]}
    ).to_parquet(raw_dir / "macro_1d_us" / "2026.parquet", index=False)
    pd.DataFrame(
        {"symbol": ["AAPL"], "code": ["P"], "filing_date": ["2026-11-01"], "shares": [100.0], "price": [200.0], "owner": ["A"], "owner_cik": ["1"], "officer": [True], "title": ["CEO"]}
    ).to_parquet(raw_dir / "insider_us" / "2026.parquet", index=False)
    pd.DataFrame(
        {"symbol": ["AAPL"], "date": ["2026-11-01"], "eps": [1.5], "eps_consensus": [1.4], "analysts": [20.0]}
    ).to_parquet(raw_dir / "earnings_us.parquet", index=False)

    keys = pd.DataFrame({"date": pd.to_datetime(["2026-12-18", "2026-12-21"]), "symbol": ["AAPL", "AAPL"]})
    wc = pd.DataFrame({"AAPL": [200.0, 202.0]}, index=pd.to_datetime(["2026-12-18", "2026-12-21"]))
    wv = pd.DataFrame({"AAPL": [1e6, 1e6]}, index=wc.index)
    s3 = pd.DataFrame({"date": wc.index, "symbol": ["AAPL", "AAPL"], "pit_fcf_to_assets": [0.1, 0.1], "pit_accruals_quality": [0.1, 0.1], "pit_op_margin_ttm": [0.2, 0.2], "pit_gross_margin_stability": [0.9, 0.9], "pit_leverage_delta": [0.0, 0.0]})

    with pytest.raises(SuperCoreRefreshError, match="treasury_1d_us stale"):
        _build_incremental_alphapilot_features(
            raw_dir=raw_dir,
            apex_panel_keys=keys,
            wide_close=wc,
            wide_vol=wv,
            stage3_orth_panel=s3,
        )


def test_post_close_fail_closed_on_missing_5m_date(tmp_path: Path) -> None:
    if not (DEFAULT_SUPERCORE_CACHE_DIR / "internal" / "v2_short_wf_hist.parquet").is_file():
        pytest.skip("SuperCore cache not installed in this environment")
    cache_dir = tmp_path / "sc_cache"
    (cache_dir / "internal").mkdir(parents=True, exist_ok=True)
    for fn in ("supercore_intraday_be_signals.parquet", "supercore_v25_short_signals.parquet"):
        (cache_dir / fn).write_bytes((DEFAULT_SUPERCORE_CACHE_DIR / fn).read_bytes())
    for fn in ("v2_short_wf_hist.parquet", "v25_short_wf_hist.parquet"):
        (cache_dir / "internal" / fn).write_bytes((DEFAULT_SUPERCORE_CACHE_DIR / "internal" / fn).read_bytes())

    before_sha = _sha256(cache_dir / "supercore_intraday_be_signals.parquet")
    with pytest.raises(SuperCoreRefreshError, match="missing from micro_5m.parquet"):
        run_post_close_refresh(
            recompute_dates=["20990101"],
            cache_dir=cache_dir,
            models_dir=DEFAULT_SUPERCORE_MODELS_DIR,
            hub_root=None,
            sync_hub=False,
        )
    assert _sha256(cache_dir / "supercore_intraday_be_signals.parquet") == before_sha
    st = json.loads((cache_dir / "supercore_refresh_status.json").read_text("utf-8"))
    assert st["status"] == "failed"
    assert st["mode"] == "post_close"


# ---------------------------------------------------------------------------
# 4. Idempotent Atomic Writes & `us_hub_v1` SuperCore View Registration
# ---------------------------------------------------------------------------


def test_idempotent_overnight_recompute_and_zero_tmp_files(tmp_path: Path) -> None:
    """Running overnight refresh twice on the same date produces identical outputs & zero duplicates."""
    if not (DEFAULT_SUPERCORE_CACHE_DIR / "supercore_overnight_signals.parquet").is_file():
        pytest.skip("SuperCore cache not installed in this environment")

    cache_dir = tmp_path / "sc_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Seed isolated cache with last 3 days from production cache (fast isolated test!)
    prod_ov = pd.read_parquet(DEFAULT_SUPERCORE_CACHE_DIR / "supercore_overnight_signals.parquet")
    recent_dates = sorted(prod_ov["date"].unique())[-3:]
    target_d = recent_dates[-1]
    _atomic_to_parquet(prod_ov[prod_ov["date"].isin(recent_dates)].copy(), cache_dir / "supercore_overnight_signals.parquet")

    raw_dir = DEFAULT_SUPERCORE_CACHE_DIR / "alphapilot_raw"
    if not (raw_dir / "earnings_us.parquet").is_file():
        pytest.skip("AlphaPilot raw cache not populated in this environment")

    r1 = run_overnight_refresh(
        recompute_dates=[target_d],
        skip_download=True,
        cache_dir=cache_dir,
        models_dir=DEFAULT_SUPERCORE_MODELS_DIR,
        alphapilot_raw_dir=raw_dir,
        hub_root=None,
        sync_hub=False,
    )
    df1 = pd.read_parquet(cache_dir / "supercore_overnight_signals.parquet")

    r2 = run_overnight_refresh(
        recompute_dates=[target_d],
        skip_download=True,
        cache_dir=cache_dir,
        models_dir=DEFAULT_SUPERCORE_MODELS_DIR,
        alphapilot_raw_dir=raw_dir,
        hub_root=None,
        sync_hub=False,
    )
    df2 = pd.read_parquet(cache_dir / "supercore_overnight_signals.parquet")

    assert r1["ok"] and r2["ok"]
    assert len(df1) == len(df2)
    assert not df2.duplicated(subset=["date", "symbol"]).any()
    assert np.allclose(df1["score_supercore"].to_numpy(), df2["score_supercore"].to_numpy(), atol=0.0)
    leftover_tmp = [p for p in cache_dir.rglob("*.tmp.*")]
    assert leftover_tmp == []


def test_us_hub_registers_supercore_gold_and_view_symlinks(tmp_path: Path) -> None:
    hub = tmp_path / "hub"
    apex = tmp_path / "apex"
    cent = tmp_path / "cent"
    sc = tmp_path / "supercore"
    for d in (apex, cent, sc):
        d.mkdir(parents=True, exist_ok=True)

    # Minimal supercore files
    ov = pd.DataFrame(
        {
            "date": ["2026-12-21"],
            "symbol": ["NVDA"],
            "score_supercore": [2.5],
        }
    )
    _atomic_to_parquet(ov, sc / "supercore_overnight_signals.parquet")
    _atomic_to_parquet(
        pd.DataFrame({"date": ["2026-12-21"], "symbol": ["NVDA"], "score_supercore_fund": [2.4]}),
        sc / "supercore_fundamental_signals.parquet",
    )
    (sc / "supercore_supply_chain_map.json").write_text(
        json.dumps({"ecosystems": {}, "symbol_to_ecosystem": {}}), encoding="utf-8"
    )
    _atomic_to_parquet(
        pd.DataFrame({"date": ["2026-12-21"], "symbol": ["NVDA"], "score_supercore_fund": [2.6]}),
        sc / "supercore_dynamic_signals.parquet",
    )
    _atomic_to_parquet(
        pd.DataFrame({"anchor_date": ["2026-12-10"], "cluster_id": ["dyn_c01"], "label": ["AI Compute"]}),
        sc / "supercore_dynamic_anchors.parquet",
    )
    (sc / "supercore_dynamic_map.json").write_text(
        json.dumps({"is_dynamic": True, "ecosystems": {}, "symbol_to_ecosystem": {}}), encoding="utf-8"
    )
    _atomic_to_parquet(pd.DataFrame({"date": ["2026-12-21"], "ust_2y": [4.8]}), sc / "supercore_macro_gate_d1.parquet")
    _atomic_to_parquet(pd.DataFrame({"d": ["20261218"], "symbol": ["DRI"], "side": ["SHORT"]}), sc / "supercore_intraday_be_signals.parquet")
    _atomic_to_parquet(pd.DataFrame({"d": ["20261218"], "symbol": ["DRI"], "side": ["SHORT"]}), sc / "supercore_v25_short_signals.parquet")
    (sc / "supercore_model_meta.json").write_text(json.dumps({"n_folds": 18}), encoding="utf-8")
    (sc / "supercore_refresh_status.json").write_text(json.dumps({"status": "ok"}), encoding="utf-8")
    _atomic_to_parquet(
        pd.DataFrame({"date": ["2026-12-21"], "symbol": ["NVDA"], "score_stage5": [2.8]}),
        sc / "supercore_stage5_signals.parquet",
    )
    _atomic_to_parquet(
        pd.DataFrame({"date": ["2026-12-21"], "d_ust2y_60d": [0.15]}),
        sc / "supercore_stage5_regime_d1.parquet",
    )
    (sc / "supercore_stage5_meta.json").write_text(json.dumps({"schema_version": "v1"}), encoding="utf-8")

    res = build_us_hub(hub, apex_cache=apex, centurion_cache=cent, supercore_cache=sc, use_lock=False)
    assert res["ok"] is True
    assert res["latest_trade_date"] == "2026-12-21"

    ver = verify_us_manifest(hub)
    assert ver["ok"] is True
    assert ver["verified_count"] == len(SUPERCORE_FILE_MAP)

    for fname, rel_gold in SUPERCORE_FILE_MAP.items():
        assert (hub / rel_gold).is_file()
        vlink = hub / "views" / "us_supercore_cache" / fname
        assert vlink.is_symlink()
        assert vlink.resolve() == (hub / rel_gold).resolve()


def test_new_year_eve_eastern_timezone_and_early_jan_404_grace(tmp_path: Path) -> None:
    """Verify P1-2: 12-31 16:34 ET (= 01-01 05:34 CST) refreshes 2026 only, and Jan 4 ET refreshes [2026, 2027] with 404 grace."""
    import datetime as dt
    from zoneinfo import ZoneInfo

    from us_supercore.daily_refresh import _AlphaPilotYearNotFoundError, download_alphapilot_incremental

    sample_df = pd.DataFrame({"x": [1, 2]})

    # Case A: 2026-12-31 16:34 ET (Beijing is already 2027-01-01 05:34!) -> must ONLY request 2026, never 2027
    seen_urls_nye: list[str] = []

    def _fetch_nye(url: str, dst: Path, timeout: int) -> None:
        seen_urls_nye.append(url)
        assert "/2027.parquet" not in url
        assert timeout >= 180
        dst.parent.mkdir(parents=True, exist_ok=True)
        sample_df.to_parquet(dst, index=False)

    nye_beijing = dt.datetime(2027, 1, 1, 5, 34, tzinfo=ZoneInfo("Asia/Shanghai"))
    res_nye = download_alphapilot_incremental(
        tmp_path / "raw_nye",
        fetch_fn=_fetch_nye,
        now_et=nye_beijing,
    )
    assert "treasury/1d/us/2026" in res_nye
    assert not any("2027" in k for k in res_nye)

    # Case B: 2027-01-04 16:34 ET -> refreshes BOTH 2026 & 2027; tolerates 404 on 2027 when 2026 succeeds
    def _fetch_jan4(url: str, dst: Path, timeout: int) -> None:
        if "/2027.parquet" in url:
            raise _AlphaPilotYearNotFoundError(f"404 Not Found: {url}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        sample_df.to_parquet(dst, index=False)

    jan4_et = dt.datetime(2027, 1, 4, 16, 34, tzinfo=ZoneInfo("America/New_York"))
    res_jan4 = download_alphapilot_incremental(
        tmp_path / "raw_jan4",
        fetch_fn=_fetch_jan4,
        now_et=jan4_et,
    )
    assert res_jan4["treasury/1d/us/2026"]["rows"] == 2
    assert res_jan4["treasury/1d/us/2027"]["skipped_new_year_404"] is True


def test_overnight_persists_internal_panels_for_post_close_without_static_stage4(tmp_path: Path) -> None:
    """Verify P1-1: overnight writes internal D-1 panels so post_close succeeds with 0 NaN even without static stage4."""
    from us_supercore.daily_refresh import (
        DEFAULT_SUPERCORE_CACHE_DIR,
        DEFAULT_SUPERCORE_MODELS_DIR,
        DEFAULT_US_HUB_ROOT,
        LEGACY_APEX_CACHE,
        run_overnight_refresh,
        run_post_close_refresh,
    )

    if not (DEFAULT_SUPERCORE_CACHE_DIR / "supercore_overnight_signals.parquet").is_file():
        pytest.skip("SuperCore cache not installed in this environment")
    raw_dir = DEFAULT_SUPERCORE_CACHE_DIR / "alphapilot_raw"
    if not (raw_dir / "earnings_us.parquet").is_file():
        pytest.skip("AlphaPilot raw cache not populated in this environment")
    m5_p = DEFAULT_US_HUB_ROOT / "silver" / "intraday" / "micro_5m.parquet"
    if not m5_p.is_file():
        m5_p = LEGACY_APEX_CACHE / "micro_5m.parquet"
    if not m5_p.is_file():
        pytest.skip("micro_5m.parquet not available in this environment")
    m5_iso_set = set(pd.to_datetime(pd.read_parquet(m5_p, columns=["date"])["date"]).dt.strftime("%Y-%m-%d").unique())

    cache_dir = tmp_path / "sc_isolated"
    (cache_dir / "internal").mkdir(parents=True, exist_ok=True)
    prod_ov = pd.read_parquet(DEFAULT_SUPERCORE_CACHE_DIR / "supercore_overnight_signals.parquet")
    common_dates = sorted(d for d in prod_ov["date"].unique() if d in m5_iso_set)
    assert len(common_dates) >= 3, "Need >=3 overlapping overnight & 5m dates"
    recent_dates = common_dates[-3:]
    target_iso = recent_dates[-1]
    target_ymd = target_iso.replace("-", "")
    _atomic_to_parquet(
        prod_ov[prod_ov["date"].isin(recent_dates[:-1])].copy(),
        cache_dir / "supercore_overnight_signals.parquet",
    )
    for fn in ("v2_short_wf_hist.parquet", "v25_short_wf_hist.parquet"):
        src_h = DEFAULT_SUPERCORE_CACHE_DIR / "internal" / fn
        hdf = pd.read_parquet(src_h)
        hdf["d"] = hdf["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
        _atomic_to_parquet(hdf[hdf["d"] < target_ymd].copy(), cache_dir / "internal" / fn)

    r_ov = run_overnight_refresh(
        as_of=target_iso,
        skip_download=True,
        cache_dir=cache_dir,
        models_dir=DEFAULT_SUPERCORE_MODELS_DIR,
        alphapilot_raw_dir=raw_dir,
        hub_root=None,
        sync_hub=False,
    )
    assert r_ov["ok"] is True
    assert (cache_dir / "internal" / "alphapilot_stock_orth_d1.parquet").is_file()
    assert (cache_dir / "internal" / "market_treasury_macro_d1.parquet").is_file()
    assert (cache_dir / "internal" / "opt_iv_stock_d1.parquet").is_file()

    # Point stage4_root to an EMPTY dir so post_close MUST rely 100% on cache_dir/internal/!
    empty_stage4 = tmp_path / "empty_stage4_no_static_files"
    empty_stage4.mkdir(parents=True, exist_ok=True)
    r_pc = run_post_close_refresh(
        recompute_dates=[target_ymd],
        cache_dir=cache_dir,
        models_dir=DEFAULT_SUPERCORE_MODELS_DIR,
        stage4_root=empty_stage4,
        stage3_orth_path=empty_stage4 / "missing_s3.parquet",
        hub_root=None,
        sync_hub=False,
    )
    assert r_pc["ok"] is True
    assert r_pc["latest_intraday_date"] == target_iso


def test_overnight_and_v25_inference_compatible_with_clean_33f_and_trimmed_short_models(tmp_path: Path) -> None:
    """Verify `_infer_overnight_models_on_dates` seamlessly supports 33f (`ins_officer_fresh_buy_decay`)
    checkpoints AND `_predict_intraday_short_single_day` seamlessly supports trimmed 0-insider `v25_short`."""
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    from us_supercore.daily_refresh import MASTERFactorGateNet
    from us_centurion.experiments.stage4_vanguard_v25 import CenturionEventGateNet

    models_dir = tmp_path / "models_33f"
    rng = np.random.default_rng(202612)

    # 1. Synthetic g0/g3 trees + 33f g5 MASTER-Gate including `ins_officer_fresh_buy_decay`
    tree_feats = ["idio_mom_120d", "fip_cont_60d", "opt_beta_skew_60"]
    X_tr = rng.uniform(-1, 1, size=(120, len(tree_feats))).astype(np.float32)
    y_tr = rng.normal(0.0, 0.05, size=120).astype(np.float32)
    for gname in ("s4_g0_optiv_h40", "s4_g3_optiv_h20"):
        gdir = models_dir / gname
        gdir.mkdir(parents=True, exist_ok=True)
        m_lgb = lgb.LGBMRegressor(n_estimators=5, num_leaves=4, min_child_samples=5, random_state=42, n_jobs=1, verbose=-1)
        m_lgb.fit(X_tr, y_tr)
        m_lgb.booster_.save_model(str(gdir / "lgb_seed0.txt"))
        m_cat = CatBoostRegressor(iterations=5, depth=3, random_seed=42, thread_count=1, verbose=0, allow_writing_files=False)
        m_cat.fit(X_tr, y_tr)
        m_cat.save_model(str(gdir / "cat_seed0.cbm"))
        (gdir / "trees_meta.json").write_text(
            json.dumps({"tree_spec": [[f, 1] for f in tree_feats]}), encoding="utf-8"
        )

    mg_spec = [
        ("idio_mom_120d", 1),
        ("fip_cont_60d", 1),
        ("opt_beta_skew_60", 1),
        ("ins_buy_owners_60d", 1),
        ("ins_csuite_buy_60d", 1),
        ("ins_csuite_dump_60d", -1),
        ("ins_officer_fresh_buy_decay", 1),
    ]
    mkt_cols = ["spy_mom_20d", "ust_2y"]
    net = MASTERFactorGateNet(d_feat=len(mg_spec), d_mkt=len(mkt_cols))
    g5_dir = models_dir / "s4_g5_ap_full_h20"
    g5_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dicts": [{k: v.detach().cpu() for k, v in net.state_dict().items()}],
            "mono_spec": mg_spec,
            "feat_cols": [f for f, _ in mg_spec],
            "mkt_cols": mkt_cols,
            "train_start_date": "2026-01-01",
        },
        g5_dir / "master_gate_5s.pt",
    )

    dates = pd.bdate_range("2026-01-05", periods=25)
    t_day = dates[-1]
    mkt_df = pd.DataFrame(rng.normal(0, 1, size=(len(dates), len(mkt_cols))), index=dates, columns=mkt_cols, dtype=np.float32)
    panel = pd.DataFrame(
        [
            {
                "date": t_day,
                "symbol": f"S{i:02d}",
                "idio_mom_120d": float(rng.normal()),
                "fip_cont_60d": float(rng.normal()),
                "opt_beta_skew_60": float(rng.normal()),
                "ins_buy_owners_60d": float(i % 2),
                "ins_csuite_buy_60d": float(10.0 * (i % 2)),
                "ins_csuite_dump_60d": 0.0,
                "ins_officer_fresh_buy_decay": float(1.2 * (i % 2)),
            }
            for i in range(15)
        ]
    )
    preds = _infer_overnight_models_on_dates(panel, mkt_df, [t_day], models_dir=models_dir)
    assert len(preds) == 15
    assert np.isfinite(preds["s4_g5_ap_full_h20_mg5"].to_numpy()).all()

    # 2. Synthetic trimmed v25_short (0 ins_* cols) inference check
    v25_feats = ["gap_z", "opt_beta_skew_60", "sue_std_8q", "ats_ratio_5_60", "pit_fragile_score"]
    v25_mkt = ["mkt_b1", "opt_vix"]
    Xv = rng.uniform(-1, 1, size=(80, len(v25_feats))).astype(np.float32)
    yv = rng.normal(0.0, 0.02, size=80).astype(np.float32)
    ml = lgb.LGBMRegressor(n_estimators=5, num_leaves=4, min_child_samples=5, random_state=7, n_jobs=1, verbose=-1).fit(Xv, yv)
    mc = CatBoostRegressor(iterations=5, depth=3, random_seed=7, thread_count=1, verbose=0, allow_writing_files=False).fit(Xv, yv)
    gnet = CenturionEventGateNet(len(v25_feats), len(v25_mkt))
    lgb_p = tmp_path / "v25_lgb.txt"
    cat_p = tmp_path / "v25_cat.cbm"
    gate_p = tmp_path / "v25_gate.pt"
    ml.booster_.save_model(str(lgb_p))
    mc.save_model(str(cat_p))
    torch.save({"d_feat": len(v25_feats), "d_mkt": len(v25_mkt), "states": [gnet.state_dict()]}, gate_p)

    day_v25 = pd.DataFrame(
        {
            "d": ["20261221"] * 6,
            "sym": [f"T{i}" for i in range(6)],
            "gap_z": rng.normal(2.5, 0.5, 6),
            "opt_beta_skew_60": rng.normal(0.0, 0.2, 6),
            "sue_std_8q": rng.normal(0.0, 1.0, 6),
            "ats_ratio_5_60": rng.normal(0.0, 0.3, 6),
            "pit_fragile_score": [0.0, 1.0, 0.0, 2.0, 0.0, 3.0],
            "mkt_b1": [0.001] * 6,
            "opt_vix": [18.0] * 6,
        }
    )
    pc, pl, pg = _predict_intraday_short_single_day(
        day_v25,
        feats_short=v25_feats,
        mkt_cols=v25_mkt,
        mkt_scale_div=[1.0, 20.0],
        lgb_path=lgb_p,
        cat_path=cat_p,
        gate_path=gate_p,
    )
    assert np.isfinite(pc).all() and np.isfinite(pl).all() and np.isfinite(pg).all()


def test_infer_fundamental_models_fails_closed_on_missing_feature_col(tmp_path: Path) -> None:
    """`_infer_fundamental_models_on_dates` must raise SuperCoreRefreshError instead of filling missing features with 0.0."""
    import torch

    from us_supercore._refresh_inference import MASTERFactorGateNet, _infer_fundamental_models_on_dates

    models_root = tmp_path / "models"
    fdir = models_root / "fund_v1"
    fdir.mkdir(parents=True, exist_ok=True)
    (fdir / "fund_v1_meta.json").write_text(
        json.dumps({"tree_spec": [["idio_mom_120d", 1], ["missing_nonexistent_feat", 1]]}),
        encoding="utf-8",
    )
    net = MASTERFactorGateNet(1, 1)
    torch.save(
        {
            "state_dicts": [net.state_dict()],
            "mono_spec": [["idio_mom_120d", 1]],
            "mkt_cols": ["spy_ret_20d"],
        },
        fdir / "fund_v1_mg_5s.pt",
    )
    panel = pd.DataFrame(
        {
            "date": [pd.Timestamp("2026-12-18"), pd.Timestamp("2026-12-18")],
            "symbol": ["AAPL", "MSFT"],
            "idio_mom_120d": [0.1, 0.2],
        }
    )
    mkt = pd.DataFrame({"spy_ret_20d": [0.02]}, index=pd.DatetimeIndex(["2026-12-18"]))
    with pytest.raises(SuperCoreRefreshError, match="missing_nonexistent_feat"):
        _infer_fundamental_models_on_dates(
            panel_df=panel,
            mkt_all=mkt,
            target_dates=[pd.Timestamp("2026-12-18")],
            models_dir=models_root,
        )


def test_mode_all_preserves_overnight_degraded_status_after_post_close_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`daily_refresh.py --mode all` must NOT let `post_close` status='ok' overwrite `overnight` status='degraded'."""
    import us_supercore.daily_refresh as dr

    cache_dir = tmp_path / "cache"
    models_dir = tmp_path / "models"
    hub_dir = tmp_path / "hub"
    cache_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    def _fake_ov(**kwargs):
        dr._record_status(
            cache_dir=kwargs["cache_dir"],
            hub_root=kwargs["hub_root"],
            mode="overnight",
            status="degraded",
            latest_signal_date="2026-12-29",
            latest_macro_date="2026-12-29",
            error="stage5:SuperCoreRefreshError: missing cols",
        )
        return {
            "ok": False,
            "status": "degraded",
            "degraded": True,
            "error": "stage5:SuperCoreRefreshError: missing cols",
            "latest_signal_date": "2026-12-29",
            "latest_macro_date": "2026-12-29",
        }

    def _fake_pc(**kwargs):
        dr._record_status(
            cache_dir=kwargs["cache_dir"],
            hub_root=kwargs["hub_root"],
            mode="post_close",
            status="ok",
            latest_intraday_date="2026-12-28",
            error=None,
        )
        return {
            "ok": True,
            "mode": "post_close",
            "latest_intraday_date": "2026-12-28",
        }

    monkeypatch.setattr(dr, "run_overnight_refresh", _fake_ov)
    monkeypatch.setattr(dr, "run_post_close_refresh", _fake_pc)

    rc = dr.main(
        [
            "--mode",
            "all",
            "--cache-dir",
            str(cache_dir),
            "--models-dir",
            str(models_dir),
            "--hub-root",
            str(hub_dir),
            "--skip-hub-sync",
        ]
    )
    assert rc == 0
    persisted = json.loads((cache_dir / "supercore_refresh_status.json").read_text(encoding="utf-8"))
    assert persisted["status"] == "degraded"
    assert "stage5:SuperCoreRefreshError" in str(persisted["error"])
    assert persisted["latest_signal_date"] == "2026-12-29"
    assert persisted["latest_intraday_date"] == "2026-12-28"

    # Even a subsequent standalone `post_close` _record_status(status='ok') must preserve unresolved overnight degraded status
    after_pc = dr._record_status(
        cache_dir=cache_dir,
        hub_root=None,
        mode="post_close",
        status="ok",
        latest_intraday_date="2026-12-29",
        error=None,
    )
    assert after_pc["status"] == "degraded"
    assert "stage5:SuperCoreRefreshError" in str(after_pc["error"])
    assert after_pc["latest_intraday_date"] == "2026-12-29"



