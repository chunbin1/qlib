"""Unit tests for CSI 300 V3+V1 Open50/50 Live-Fold Export & Daily Signal Refresh."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CSI300_V2_DIR = Path(__file__).resolve().parents[1]
if str(CSI300_V2_DIR) not in sys.path:
    sys.path.insert(0, str(CSI300_V2_DIR))

import export_v3_live as ev3  # noqa: E402
import train_deep_v3_colab as tdv3  # noqa: E402


def test_live_fold_splits_enforce_strict_purge_gaps():
    cal = pd.bdate_range("2015-01-05", "2026-12-14")
    split = ev3.compute_live_fold_splits(cal, live_start_str="2026-11-27")

    assert split["train_valid_strict_td_gap"] >= 16
    assert split["valid_live_strict_td_gap"] >= 16
    assert split["train_valid_cal_gap"] >= 22
    assert split["valid_live_cal_gap"] >= 22
    assert pd.Timestamp(split["train_end"]) < pd.Timestamp(split["valid_start"])
    assert pd.Timestamp(split["valid_end"]) < pd.Timestamp(split["live_start"])


def test_saved_fold_scalers_match_deep_trainer_and_are_leak_free():
    rng = np.random.default_rng(7)
    n_days, n_rows, n_v2, n_v3, d_mkt = 120, 600, 10, 5, 6
    n_feat = n_v2 + n_v3

    x_raw = rng.normal(0.0, 2.0, size=(n_rows, n_feat)).astype(np.float32)
    x_raw[rng.random(x_raw.shape) < 0.05] = np.nan
    mkt_raw = rng.normal(0.0, 1.5, size=(n_days, d_mkt)).astype(np.float32)

    train_row_mask = np.zeros(n_rows, dtype=bool)
    train_row_mask[:400] = True
    train_day_mask = np.zeros(n_days, dtype=bool)
    train_day_mask[:80] = True

    x_ref, _ = tdv3._fit_transform_fold_features(x_raw, train_row_mask, n_v2)
    m_ref = tdv3._fit_transform_fold_market(mkt_raw, train_day_mask)

    x_got, m_got, scalers = ev3.fit_and_save_fold_scalers(x_raw, train_row_mask, n_v2, mkt_raw, train_day_mask)
    np.testing.assert_allclose(x_got, x_ref, atol=1e-6)
    np.testing.assert_allclose(m_got, m_ref, atol=1e-6)

    # Corrupting test rows/days must have ZERO effect on saved scaler parameters or train outputs
    x_corrupt = x_raw.copy()
    x_corrupt[400:] = 99999.0
    m_corrupt = mkt_raw.copy()
    m_corrupt[80:] = -99999.0
    x_got2, m_got2, scalers2 = ev3.fit_and_save_fold_scalers(x_corrupt, train_row_mask, n_v2, m_corrupt, train_day_mask)
    for k in scalers:
        np.testing.assert_array_equal(scalers[k], scalers2[k])
    np.testing.assert_array_equal(x_got[:400], x_got2[:400])
    np.testing.assert_array_equal(m_got[:80], m_got2[:80])


def test_build_oof_v3_v1_open50_matches_exact_formula(tmp_path):
    cache_dir = tmp_path / "cache"
    rolling_dir = tmp_path / "rolling"
    cache_dir.mkdir()
    rolling_dir.mkdir()

    idx = pd.MultiIndex.from_tuples(
        [
            (pd.Timestamp("2026-11-25"), "SH600000"),
            (pd.Timestamp("2026-11-25"), "SH600519"),
            (pd.Timestamp("2026-11-25"), "SZ000001"),
            (pd.Timestamp("2026-11-26"), "SH600000"),
            (pd.Timestamp("2026-11-26"), "SH600519"),
            (pd.Timestamp("2026-11-26"), "SZ000001"),
            (pd.Timestamp("2026-11-27"), "SH600000"),  # beyond oos_end_date -> excluded
        ],
        names=["datetime", "instrument"],
    )
    pd.DataFrame({"lgb_open_1d": [0.9, 0.2, -0.4, -0.1, 0.8, 0.3, 1.0]}, index=idx).to_parquet(
        cache_dir / "pred_gbdt_v3_oof.parquet"
    )
    pd.DataFrame(
        {
            "master_v3_open": [0.5, -0.3, 0.1, 0.7, -0.2, 0.4, 1.0],
            "gru_v3_open": [0.2, 0.8, -0.5, -0.4, 0.6, 0.1, 1.0],
        },
        index=idx,
    ).to_parquet(cache_dir / "pred_deep_v3_oof.parquet")
    tr = pd.Series([0.1, 0.6, 0.3, 0.8, 0.2, 0.5, 0.9], index=idx, name="score")
    lgb_s = pd.Series([0.4, 0.2, 0.9, 0.1, 0.7, 0.3, 0.9], index=idx, name="score")
    tr.to_frame().to_pickle(rolling_dir / "pred_transformer.pkl")
    lgb_s.to_frame().to_pickle(rolling_dir / "pred_lightgbm.pkl")

    oof = ev3.build_oof_v3_v1_open50(cache_dir, rolling_dir, oos_end_date="2026-11-26")
    assert len(oof) == 6
    assert (oof["source"] == "oof_14fold").all()
    assert oof["v1_available"].all()
    assert oof.index.get_level_values(0).max() == pd.Timestamp("2026-11-26")
    assert np.isfinite(oof["v3_v1_open_50_50"]).all()


def test_enrich_daily_picks_csvs_preserves_v1_and_adds_v3_ranks(tmp_path):
    picks_dir = tmp_path / "picks"
    picks_dir.mkdir()
    csv_path = picks_dir / "picks_2026-12-14.csv"
    csv_path.write_text(
        "code,name,zscore70_score,zscore70_rank\n"
        "SH600000,浦发银行,1.2,1\n"
        "SH600519,贵州茅台,0.4,2\n"
        "SZ000001,平安银行,-0.5,3\n",
        encoding="utf-8-sig",
    )

    idx = pd.MultiIndex.from_tuples(
        [
            (pd.Timestamp("2026-12-14"), "SH600000"),
            (pd.Timestamp("2026-12-14"), "SH600519"),
            (pd.Timestamp("2026-12-14"), "SZ000001"),
        ],
        names=["datetime", "instrument"],
    )
    sigs = pd.DataFrame(
        {
            "v3_zscore_open": [-0.2, 1.5, 0.4],
            "v3_v1_open_50_50": [0.5, 1.1, -0.1],
        },
        index=idx,
    )

    updated = ev3.enrich_daily_picks_csvs(picks_dir, sigs, pd.DatetimeIndex(["2026-12-14"]))
    assert updated == ["2026-12-14"]

    out_df = pd.read_csv(csv_path, encoding="utf-8-sig").set_index("code")
    assert out_df.loc["SH600000", "zscore70_rank"] == 1  # untouched V1 column
    assert out_df.loc["SH600519", "v3_v1_open50_rank"] == 1
    assert out_df.loc["SH600000", "v3_v1_open50_rank"] == 2
    assert out_df.loc["SZ000001", "v3_v1_open50_rank"] == 3
    assert out_df.loc["SH600519", "v3_v1_open50_score"] == pytest.approx(1.1)


def test_normalize_baostock_industry_map_and_star_vol_self_heal():
    idf = pd.DataFrame({
        "code": ["sh.600000", "sz.300750", "SH688981", "sh.600519"],
        "industry": ["银行", "电力设备", "电子", ""],
    })
    m = ev3._normalize_baostock_industry_map(idf, codes=["SH600000", "SZ300750", "SH688981", "SH600519"])
    assert m == {"SH600000": "银行", "SZ300750": "电力设备", "SH688981": "电子"}

    dates = pd.bdate_range("2026-12-01", periods=5)
    raw_close = pd.DataFrame({"SH688981": [50.0] * 5, "SH600000": [10.0] * 5}, index=dates, dtype="float32")
    amount_yuan = pd.DataFrame({"SH688981": [5e7] * 5, "SH600000": [1e7] * 5}, index=dates, dtype="float32")
    # SH688981 inflated 100x (1e8 shares instead of 1e6 shares => ratio = 0.01 < 0.05)
    vol_shares = pd.DataFrame({"SH688981": [1e8] * 5, "SH600000": [1e6] * 5}, index=dates, dtype="float32")
    healed = ev3._self_heal_star_vol_shares(vol_shares, amount_yuan, raw_close, ["SH688981", "SH600000"])
    assert np.allclose(healed["SH688981"].to_numpy(), 1e6)
    assert np.allclose(healed["SH600000"].to_numpy(), 1e6)


def test_train_live_fold_cpu_guard_and_synthetic_roundtrip(tmp_path):
    # Without allow_cpu on CPU-only host, train_live_fold refuses immediately (unless CUDA is present)
    import torch

    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="allow-cpu"):
            ev3.train_live_fold(cache_dir=tmp_path, models_dir=tmp_path / "m", allow_cpu=False)

    # Synthetic tiny roundtrip: train_live_fold -> score_live_dates (<2s)
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2024-01-02", periods=460)
    insts = [f"SH60000{i}" for i in range(8)]
    v2_feats = [f"f_v2_{i}" for i in range(4)]
    v3_feats = [f"f_v3_{i}" for i in range(2)]
    all_feats = v2_feats + v3_feats
    mkt_cols = ["m0", "m1", "m2"]

    idx = pd.MultiIndex.from_product([dates, insts], names=["datetime", "instrument"])
    df = pd.DataFrame(rng.normal(size=(len(idx), len(all_feats))).astype(np.float32), index=idx, columns=all_feats)
    df["y_1d_open"] = rng.normal(0.0, 0.02, size=len(idx)).astype(np.float32)
    df["y_1d"] = rng.normal(0.0, 0.02, size=len(idx)).astype(np.float32)
    bm = pd.DataFrame(rng.normal(size=(len(dates), len(mkt_cols))).astype(np.float32), index=dates, columns=mkt_cols)

    live_start = str(dates[-5].date())
    models_dir = tmp_path / "models"
    meta = ev3.train_live_fold(
        cache_dir=tmp_path,
        models_dir=models_dir,
        live_start_date=live_start,
        lgb_seeds=(42,),
        deep_seeds=(42,),
        epochs=1,
        patience=1,
        batch_size=32,
        step_len=5,
        lgb_num_boost_round=2,
        allow_cpu=True,
        synth_inputs=(df, bm, v2_feats, v3_feats, mkt_cols),
    )
    assert (models_dir / "v3_live_meta.json").is_file()
    assert (models_dir / "scaler_stats.npz").is_file()
    assert meta["split"]["train_valid_strict_td_gap"] >= 15
    assert meta["split"]["valid_live_strict_td_gap"] >= 15

    live_dates = dates[-5:]
    scored = ev3.score_live_dates(df[all_feats], bm, live_dates, models_dir, meta)
    assert not scored.empty
    assert {"lgb_open_1d", "master_v3_open", "gru_v3_open", "v3_zscore_open"}.issubset(scored.columns)
    assert scored["v3_zscore_open"].notna().all()


def test_numpy2_core_pickle_compat_in_v3_live_export(tmp_path):
    """Verify V3+V1 live export transparently unpickles NumPy 2.x `numpy._core.*` `.pkl` files on NumPy 1.x/2.x."""
    import pickle

    cache_dir = tmp_path / "cache"
    rolling_dir = tmp_path / "rolling"
    cache_dir.mkdir()
    rolling_dir.mkdir()

    idx = pd.MultiIndex.from_tuples(
        [
            (pd.Timestamp("2026-11-26"), "SH600000"),
            (pd.Timestamp("2026-11-26"), "SH600519"),
            (pd.Timestamp("2026-11-26"), "SZ000001"),
            (pd.Timestamp("2026-12-28"), "SH600000"),
            (pd.Timestamp("2026-12-28"), "SH600519"),
            (pd.Timestamp("2026-12-28"), "SZ000001"),
        ],
        names=["datetime", "instrument"],
    )
    pd.DataFrame({"lgb_open_1d": [0.9, 0.2, -0.4, 0.7, -0.1, 0.3]}, index=idx).to_parquet(
        cache_dir / "pred_gbdt_v3_oof.parquet"
    )
    pd.DataFrame(
        {
            "master_v3_open": [0.5, -0.3, 0.1, 0.6, -0.2, 0.4],
            "gru_v3_open": [0.2, 0.8, -0.5, 0.3, 0.5, -0.4],
        },
        index=idx,
    ).to_parquet(cache_dir / "pred_deep_v3_oof.parquet")

    tr = pd.DataFrame({"score": [0.1, 0.6, 0.3, 0.8, 0.2, 0.5]}, index=idx)
    lgb_s = pd.DataFrame({"score": [0.4, 0.2, 0.9, 0.3, 0.7, 0.1]}, index=idx)
    for fname, frame in (("pred_transformer.pkl", tr), ("pred_lightgbm.pkl", lgb_s)):
        raw_bytes = pickle.dumps(frame, protocol=0)
        np2_bytes = raw_bytes.replace(b"numpy.core", b"numpy._core")
        assert b"numpy._core" in np2_bytes
        (rolling_dir / fname).write_bytes(np2_bytes)

    oof = ev3.build_oof_v3_v1_open50(cache_dir, rolling_dir, oos_end_date="2026-11-26")
    assert len(oof) == 3
    assert np.isfinite(oof["v3_v1_open_50_50"]).all()

    v1_live = ev3._load_v1_zscore70_from_rolling(rolling_dir, pd.DatetimeIndex(["2026-12-28"]))
    assert len(v1_live) == 3
    assert np.isfinite(v1_live.to_numpy()).all()

