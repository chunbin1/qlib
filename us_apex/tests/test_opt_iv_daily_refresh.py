"""Unit tests for fault-isolated Stage-3 Opt-IV incremental inference in `us_apex/daily_refresh.py`."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.error import URLError

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from catboost import CatBoostRegressor

import us_apex.daily_refresh as dr


def _write_synthetic_cboe_csvs(cboe_dir: Path, dates: pd.DatetimeIndex, *, seed: int = 11) -> None:
    cboe_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = len(dates)
    d_str = dates.strftime("%m/%d/%Y")
    series_map = {
        "VIX": 18.0 + np.cumsum(rng.normal(0.0, 0.4, size=n)).clip(-6.0, 20.0),
        "VIX3M": 20.0 + np.cumsum(rng.normal(0.0, 0.3, size=n)).clip(-5.0, 18.0),
        "VIX9D": 16.5 + np.cumsum(rng.normal(0.0, 0.5, size=n)).clip(-6.0, 22.0),
        "VVIX": 90.0 + np.cumsum(rng.normal(0.0, 1.0, size=n)).clip(-15.0, 30.0),
        "SKEW": 135.0 + np.cumsum(rng.normal(0.0, 0.8, size=n)).clip(-15.0, 25.0),
    }
    for name, vals in series_map.items():
        if name in ("VVIX", "SKEW"):
            df = pd.DataFrame({"DATE": d_str, name: vals})
        else:
            df = pd.DataFrame({"DATE": d_str, "OPEN": vals, "HIGH": vals + 0.5, "LOW": vals - 0.5, "CLOSE": vals})
        df.to_csv(cboe_dir / f"{name}_History.csv", index=False)


def _make_mini_opt_iv_env(tmp_path: Path) -> tuple[Path, Path, pd.DatetimeIndex]:
    cache_dir = tmp_path / "cache"
    models_dir = tmp_path / "models"
    cache_dir.mkdir(parents=True)
    models_dir.mkdir(parents=True)

    dates = pd.bdate_range("2025-01-02", periods=130)
    rng = np.random.default_rng(42)
    stocks = [f"STK{i:02d}" for i in range(12)]
    all_cols = ["SPY", *stocks]
    px = np.cumprod(1.0 + rng.normal(0.0004, 0.012, size=(len(dates), len(all_cols))), axis=0) * 100.0
    wc = pd.DataFrame(px, index=dates, columns=all_cols)
    wc.to_parquet(cache_dir / "wide_close.parquet")

    _write_synthetic_cboe_csvs(cache_dir / "raw_cboe", dates)

    # Build minimal market_state.parquet
    mkt_base = pd.DataFrame(
        {"spy_above_sma200": np.linspace(0.01, 0.05, len(dates)), "spy_mom_20d": rng.normal(0.01, 0.02, len(dates))},
        index=dates,
    )
    mkt_base.to_parquet(cache_dir / "market_state.parquet")

    # Build minimal us_apex_panel.parquet
    rows = []
    for d in dates:
        for s in stocks:
            rows.append(
                {
                    "date": d,
                    "symbol": s,
                    "idio_mom_120d": float(rng.normal()),
                    "fip_cont_60d": float(rng.normal()),
                }
            )
    panel = pd.DataFrame(rows)
    panel.to_parquet(cache_dir / "us_apex_panel.parquet", index=False)

    # Train tiny self-contained LightGBM + CatBoost + 2-seed MASTER-Gate checkpoints
    tree_spec = [
        ("idio_mom_120d", 1),
        ("fip_cont_60d", 1),
        ("opt_beta_dvix_60", 0),
        ("opt_beta_vrp_60", 0),
        ("opt_beta_term_60", 0),
        ("opt_beta_skew_60", 1),
        ("opt_beta_dvix_x_vrp", 0),
        ("opt_beta_dvix_x_term", 0),
    ]
    mg_spec = [
        ("idio_mom_120d", 1),
        ("opt_beta_skew_60", 1),
        ("opt_beta_dvix_60", -1),
    ]
    mkt_cols = ["spy_above_sma200", "spy_mom_20d", *dr.OPT_IV_MKT_COLS]

    X_tr = rng.uniform(-1.0, 1.0, size=(200, len(tree_spec))).astype(np.float32)
    y_tr = (0.2 * X_tr[:, 0] + 0.1 * X_tr[:, 5] + rng.normal(0, 0.05, size=200)).astype(np.float32)
    signs = [s for _, s in tree_spec]

    m_lgb = lgb.LGBMRegressor(n_estimators=10, max_depth=3, num_leaves=6, min_child_samples=10, monotone_constraints=signs, verbose=-1)
    m_lgb.fit(X_tr, y_tr)
    m_lgb.booster_.save_model(str(models_dir / "opt_iv_lgb.txt"))

    m_cat = CatBoostRegressor(iterations=10, depth=3, monotone_constraints=signs, verbose=0, allow_writing_files=False)
    m_cat.fit(X_tr, y_tr)
    m_cat.save_model(str(models_dir / "opt_iv_cat.cbm"))

    class _Net(nn.Module):
        def __init__(self, d_feat: int, d_mkt: int, d_model: int = 32, nhead: int = 4, dropout: float = 0.2) -> None:
            super().__init__()
            self.mkt_gate = nn.Sequential(nn.Linear(d_mkt, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, d_feat))
            self.in_proj = nn.Linear(d_feat, d_model)
            self.inter_attn = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=dropout, activation="gelu", batch_first=True, norm_first=True
            )
            self.res_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    states = []
    for sd in (42, 102):
        torch.manual_seed(sd)
        net = _Net(len(mg_spec), len(mkt_cols))
        states.append({k: v.detach().cpu().clone() for k, v in net.state_dict().items()})

    fold_start = dates[-20].strftime("%Y-%m-%d")
    torch.save(
        {
            "state_dicts": states,
            "mono_spec": mg_spec,
            "mkt_cols": mkt_cols,
            "train_start_date": dates[0].strftime("%Y-%m-%d"),
            "fold_start": fold_start,
            "train_end_date": dates[-25].strftime("%Y-%m-%d"),
        },
        models_dir / "opt_iv_master_gate_5s.pt",
    )
    (models_dir / "opt_iv_meta.json").write_text(
        json.dumps({"tree_spec": tree_spec, "seeds": [42], "fold_start": fold_start}),
        encoding="utf-8",
    )

    # Seed older pred_opt_iv.parquet (missing last 20 days)
    hist_panel = panel[panel["date"] < pd.Timestamp(fold_start)][["date", "symbol"]].copy()
    hist_panel["pred_opt_iv_lgb"] = 0.01
    hist_panel["pred_opt_iv_cat"] = 0.02
    hist_panel["pred_opt_iv_mg5"] = 0.03
    hist_panel.to_parquet(cache_dir / "pred_opt_iv.parquet", index=False)

    return cache_dir, models_dir, dates


def test_opt_iv_infer_noop_when_models_absent(tmp_path: Path) -> None:
    res = dr._incremental_infer_opt_iv(cache_dir=tmp_path / "c", models_dir=tmp_path / "m", fetch_remote_cboe=False)
    assert res is None


def test_cboe_refresh_network_failure_is_fault_isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_cboe"
    dates = pd.bdate_range("2025-01-02", periods=60)
    _write_synthetic_cboe_csvs(raw_dir, dates)
    before_bytes = (raw_dir / "VIX_History.csv").read_bytes()

    def _boom(*args, **kwargs):
        raise URLError("simulated network outage")

    monkeypatch.setattr(dr, "urlopen", _boom)
    st = dr._refresh_cboe_csvs(raw_dir, fetch_remote=True, seed_dir=tmp_path / "no_seed")
    assert all(v == "cached" for v in st.values())
    assert (raw_dir / "VIX_History.csv").read_bytes() == before_bytes


def test_opt_iv_features_strict_d1_lag_and_truncation_invariance(tmp_path: Path) -> None:
    cache_dir, _, dates = _make_mini_opt_iv_env(tmp_path)
    wc_full = pd.read_parquet(cache_dir / "wide_close.parquet")
    mkt_full, wide_full, raw_last = dr._build_opt_iv_features_for_refresh(wc_full, cache_dir / "raw_cboe")
    assert all(v == dates[-1].strftime("%Y-%m-%d") for v in raw_last.values())

    # min_stock_date slice equivalence vs full history (zero drift!)
    min_d = dates[-20]
    _, wide_sliced, _ = dr._build_opt_iv_features_for_refresh(wc_full, cache_dir / "raw_cboe", min_stock_date=min_d)
    for col in dr.OPT_IV_STOCK_COLS:
        np.testing.assert_allclose(
            wide_full[col].loc[min_d:].to_numpy(),
            wide_sliced[col].loc[min_d:].to_numpy(),
            equal_nan=True,
            rtol=0,
            atol=1e-6,
        )

    # Strict D-1 lag: day t's opt_vix equals raw VIX on day t-1 (never day t)
    vix_raw = dr._load_cboe_series(cache_dir / "raw_cboe" / "VIX_History.csv", "VIX").reindex(dates).ffill(limit=5)
    assert np.isnan(mkt_full["opt_vix"].iloc[0])
    np.testing.assert_allclose(mkt_full["opt_vix"].iloc[1:].to_numpy(), vix_raw.iloc[:-1].to_numpy(), rtol=0, atol=1e-12)

    # Truncation invariance at day 95: slice the exact same CSVs <= cut_d (zero lookahead!)
    cut_d = dates[95]
    cboe_cut = tmp_path / "raw_cboe_cut"
    cboe_cut.mkdir(parents=True, exist_ok=True)
    for csv_p in (cache_dir / "raw_cboe").glob("*_History.csv"):
        df_c = pd.read_csv(csv_p)
        df_c = df_c[pd.to_datetime(df_c["DATE"], format="mixed") <= cut_d]
        df_c.to_csv(cboe_cut / csv_p.name, index=False)
    mkt_cut, wide_cut, _ = dr._build_opt_iv_features_for_refresh(wc_full.loc[:cut_d], cboe_cut)
    np.testing.assert_allclose(
        mkt_full.loc[:cut_d].to_numpy(),
        mkt_cut.to_numpy(),
        equal_nan=True,
        rtol=0,
        atol=1e-12,
    )
    for col in dr.OPT_IV_STOCK_COLS:
        np.testing.assert_allclose(
            wide_full[col].loc[:cut_d].to_numpy(),
            wide_cut[col].to_numpy(),
            equal_nan=True,
            rtol=0,
            atol=1e-6,
        )


def test_opt_iv_incremental_infer_updates_parquet_and_blocks_stale_cboe(tmp_path: Path) -> None:
    cache_dir, models_dir, dates = _make_mini_opt_iv_env(tmp_path)

    res = dr._incremental_infer_opt_iv(cache_dir=cache_dir, models_dir=models_dir, fetch_remote_cboe=False)
    assert res is not None and res["ok"] is True
    assert res["latest_date"] == dates[-1].strftime("%Y-%m-%d")

    out_df = pd.read_parquet(cache_dir / "pred_opt_iv.parquet")
    assert list(out_df.columns) == list(dr.OPT_IV_PRED_COLS)
    assert pd.to_datetime(out_df["date"]).max() == dates[-1]
    assert out_df[["pred_opt_iv_lgb", "pred_opt_iv_cat", "pred_opt_iv_mg5"]].notna().all().all()
    assert (cache_dir / "market_opt_iv_d1.parquet").is_file()

    # Stale single CBOE series by just 2 trading days (within old ffill limit=5): MUST fail closed!
    df_vix3m = pd.read_csv(cache_dir / "raw_cboe" / "VIX3M_History.csv")
    df_vix3m.iloc[:-3].to_csv(cache_dir / "raw_cboe" / "VIX3M_History.csv", index=False)
    stale_1 = dr._incremental_infer_opt_iv(cache_dir=cache_dir, models_dir=models_dir, fetch_remote_cboe=False)
    assert stale_1 is not None and stale_1["ok"] is False
    assert stale_1["reason"] == "stale_cboe_series:VIX3M"
    st_json = json.loads((cache_dir / dr.OPT_IV_STATUS_FILENAME).read_text(encoding="utf-8"))
    assert st_json["ok"] is False and st_json["reason"] == "stale_cboe_series:VIX3M"

    # Missing required non-opt_ panel feature column: MUST fail closed (never silently fill 0!)
    _write_synthetic_cboe_csvs(cache_dir / "raw_cboe", dates)
    bad_panel = pd.read_parquet(cache_dir / "us_apex_panel.parquet").drop(columns=["fip_cont_60d"])
    miss_res = dr._incremental_infer_opt_iv(
        cache_dir=cache_dir, models_dir=models_dir, panel=bad_panel, fetch_remote_cboe=False
    )
    assert miss_res is not None and miss_res["ok"] is False
    assert "missing_panel_features:fip_cont_60d" in str(miss_res["reason"])

    # wide_close lagging panel: MUST fail closed!
    wc_lag = pd.read_parquet(cache_dir / "wide_close.parquet").iloc[:-2]
    wc_lag.to_parquet(cache_dir / "wide_close.parquet")
    lag_res = dr._incremental_infer_opt_iv(cache_dir=cache_dir, models_dir=models_dir, fetch_remote_cboe=False)
    assert lag_res is not None and lag_res["ok"] is False
    assert lag_res["reason"] == "wide_close_lags_panel"


def test_opt_iv_freshness_visibility_preserves_reason_and_does_not_force_lock_rerun(tmp_path: Path) -> None:
    cache_dir, models_dir, dates = _make_mini_opt_iv_env(tmp_path)
    latest_str = dates[-1].strftime("%Y-%m-%d")

    # Seed primary parquets through latest_str, while pred_opt_iv stays stale (20 days behind)
    panel = pd.read_parquet(cache_dir / "us_apex_panel.parquet")[["date", "symbol"]].copy()
    panel["pred_lgb_mono"] = 0.1
    panel["pred_cat_mono"] = 0.1
    panel.to_parquet(cache_dir / "pred_monotone_trees.parquet", index=False)
    mg = panel[["date", "symbol"]].copy()
    mg["pred_master_gate"] = 0.1
    mg.to_parquet(cache_dir / "pred_master_gate.parquet", index=False)

    # _cache_ready_for only inspects primary artifacts so lock-waiting callers do not re-run IB sync on CBOE outage
    assert dr._cache_ready_for(latest_str, cache_dir=cache_dir) is True

    # Simulate an earlier Opt-IV failure reason (e.g. stale_cboe_series:VIX3M)
    dr._write_opt_iv_status(
        cache_dir,
        {"ok": False, "reason": "stale_cboe_series:VIX3M", "cboe_last_dates": {"VIX3M": "2025-05-01"}},
    )

    # _verify_signal_freshness MUST preserve root-cause reason & metadata while marking stale=True
    lat, exp = dr._verify_signal_freshness(
        cache_dir=cache_dir, models_dir=models_dir, expected_date=latest_str
    )
    assert lat == latest_str and exp == latest_str
    st_json = json.loads((cache_dir / dr.OPT_IV_STATUS_FILENAME).read_text(encoding="utf-8"))
    assert st_json["ok"] is False and st_json["stale"] is True
    assert st_json["reason"] == "stale_cboe_series:VIX3M"
    assert st_json["last_failure_reason"] == "stale_cboe_series:VIX3M"
    assert st_json["cboe_last_dates"] == {"VIX3M": "2025-05-01"}

    # Once Opt-IV refreshes, status flips cleanly to ok=True, stale=False
    res = dr._incremental_infer_opt_iv(cache_dir=cache_dir, models_dir=models_dir, fetch_remote_cboe=False)
    assert res is not None and res["ok"] is True
    ok_json = json.loads((cache_dir / dr.OPT_IV_STATUS_FILENAME).read_text(encoding="utf-8"))
    assert ok_json["ok"] is True and ok_json["stale"] is False
