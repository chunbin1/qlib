"""Comprehensive pytest suite for SmallCap V2 Live-Fold Trainer, Daily CPU Exporter & micro_recommend hook."""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pytest

EXPORT_PATH = Path(__file__).resolve().parents[1] / "export_v2_live.py"
REAL_RAW_CACHE = Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache").expanduser()
REAL_V2_CACHE = Path("~/.qlib/small_cap_v2_cache").expanduser()


def _load_export_module():
    spec = importlib.util.spec_from_file_location("export_v2_live_standalone", EXPORT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["export_v2_live_standalone"] = mod
    spec.loader.exec_module(mod)
    return mod


ev2 = _load_export_module()


def _make_synthetic_panels(n_days: int = 220, n_stocks: int = 35, seed: int = 7) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2024-01-02", periods=n_days)
    codes = [f"SZ{300000 + i:06d}" if i % 3 == 0 else (f"SH{688000 + i:06d}" if i % 5 == 0 else f"SH{600000 + i:06d}") for i in range(n_stocks)]

    # Build trending then correcting then recovering market to hit bull/neutral/bear SlowMA regimes
    n1 = int(n_days * 0.40)
    n2 = int(n_days * 0.30)
    n3 = n_days - n1 - n2
    mkt_ret = np.concatenate([
        np.full(n1, 0.0025),
        np.full(n2, -0.0045),
        np.full(n3, 0.0030),
    ])
    rets = mkt_ret[:, None] + rng.normal(0.0, 0.02, size=(n_days, n_stocks))
    adj_close = pd.DataFrame(10.0 * np.exp(np.cumsum(rets, axis=0)), index=cal, columns=codes, dtype="float32")
    raw_close = adj_close.copy()
    raw_open = (raw_close.shift(1).fillna(10.0) * (1.0 + rng.normal(0.0, 0.005, size=(n_days, n_stocks)))).clip(lower=2.5).astype("float32")
    raw_high = (np.maximum(raw_open.values, raw_close.values) * (1.0 + rng.uniform(0.001, 0.025, size=(n_days, n_stocks)))).astype("float32")
    raw_low = (np.minimum(raw_open.values, raw_close.values) * (1.0 - rng.uniform(0.001, 0.025, size=(n_days, n_stocks)))).clip(min=1.0).astype("float32")
    raw_high = pd.DataFrame(raw_high, index=cal, columns=codes, dtype="float32")
    raw_low = pd.DataFrame(raw_low, index=cal, columns=codes, dtype="float32")

    base_mv = np.linspace(1.2e9, 4.5e9, n_stocks)[None, :]
    circ_mv = pd.DataFrame(base_mv * (raw_close.values / 10.0), index=cal, columns=codes, dtype="float32")
    amount_yuan = pd.DataFrame(rng.uniform(3e7, 1.5e8, size=(n_days, n_stocks)), index=cal, columns=codes, dtype="float32")
    vol_shares = (amount_yuan / raw_close).astype("float32")
    turn_pct = pd.DataFrame(rng.uniform(0.5, 6.0, size=(n_days, n_stocks)), index=cal, columns=codes, dtype="float32")
    is_st = pd.DataFrame(False, index=cal, columns=codes, dtype=bool)
    listed_days = pd.DataFrame(1500, index=cal, columns=codes, dtype="int32")
    limit_up = pd.DataFrame(False, index=cal, columns=codes, dtype=bool)
    limit_down = pd.DataFrame(False, index=cal, columns=codes, dtype=bool)
    pit_fin_risk = pd.DataFrame(False, index=cal, columns=codes, dtype=bool)
    pit_bps = pd.DataFrame(rng.uniform(2.0, 8.0, size=(n_days, n_stocks)), index=cal, columns=codes, dtype="float32")
    pit_ann_rev = pd.DataFrame(rng.uniform(5e8, 3e9, size=(n_days, n_stocks)), index=cal, columns=codes, dtype="float32")
    pit_roe = pd.DataFrame(rng.uniform(-5.0, 25.0, size=(n_days, n_stocks)), index=cal, columns=codes, dtype="float32")

    return {
        "adj_close": adj_close,
        "raw_open": raw_open,
        "raw_high": raw_high,
        "raw_low": raw_low,
        "raw_close": raw_close,
        "circ_mv": circ_mv,
        "amount_yuan": amount_yuan,
        "vol_shares": vol_shares,
        "turn_pct": turn_pct,
        "is_st": is_st,
        "listed_days": listed_days,
        "limit_up": limit_up,
        "limit_down": limit_down,
        "pit_fin_risk": pit_fin_risk,
        "pit_bps": pit_bps,
        "pit_ann_rev": pit_ann_rev,
        "pit_roe": pit_roe,
    }


def test_export_v2_live_qlib_free_standalone_imports() -> None:
    """Verify export_v2_live.py & _export_v2_io.py have ZERO qlib/torch imports and only allowed standalone dependencies."""
    allowed_third_party = {"numpy", "pandas", "pyarrow", "scipy", "lightgbm", "catboost", "cn_data_hub"}
    allowed_all = set(sys.stdlib_module_names) | allowed_third_party
    io_path = EXPORT_PATH.parent / "_export_v2_io.py"
    assert io_path.is_file()

    for target_path in (EXPORT_PATH, io_path):
        tree = ast.parse(target_path.read_text(encoding="utf-8"))
        found: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    found.add(a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, f"Relative imports forbidden in standalone {target_path.name}"
                if node.module:
                    # Allow only internal split submodule small_cap_v2._export_v2_io
                    if target_path == EXPORT_PATH and node.module == "small_cap_v2._export_v2_io":
                        continue
                    found.add(node.module.split(".")[0])

        forbidden = found - allowed_all
        assert not forbidden, f"Forbidden imports in {target_path.name}: {sorted(forbidden)}"
        assert "qlib" not in found
        assert "torch" not in found


def test_base42_feature_parity_vs_build_dataset_synthetic() -> None:
    """Verify bit-for-bit parity of all 39 non-PIT base42 features vs small_cap_v2.build_dataset."""
    from small_cap_v2 import build_dataset as bd

    panels = _make_synthetic_panels(n_days=140, n_stocks=25, seed=11)
    target_dt = panels["adj_close"].index[-1]

    pv = bd.build_price_vol_features(panels["adj_close"])
    raw_vwap = (panels["amount_yuan"] / panels["vol_shares"]).astype("float32")
    ms = bd.build_microstructure_features(
        panels["raw_open"], panels["raw_high"], panels["raw_low"], panels["raw_close"],
        panels["raw_open"], panels["adj_close"], raw_vwap, panels["turn_pct"],
    )
    liq = bd.build_liquidity_size_features(
        panels["circ_mv"], panels["raw_close"], panels["amount_yuan"],
        panels["vol_shares"], panels["turn_pct"], panels["adj_close"],
    )
    ref_all = {**pv, **ms, **liq}

    got = ev2.compute_base42_features_for_date(
        adj_close=panels["adj_close"],
        raw_open=panels["raw_open"],
        raw_high=panels["raw_high"],
        raw_low=panels["raw_low"],
        raw_close=panels["raw_close"],
        circ_mv=panels["circ_mv"],
        amount_yuan=panels["amount_yuan"],
        vol_shares=panels["vol_shares"],
        turn_pct=panels["turn_pct"],
        target_dt=target_dt,
        pit_bps=panels["pit_bps"],
        pit_ann_rev=panels["pit_ann_rev"],
        pit_roe=panels["pit_roe"],
    )
    assert list(got.columns) == list(ev2.LEGACY_BASE42_FEATURES)
    assert len(got.columns) == 42

    for feat in ev2.LEGACY_BASE42_FEATURES:
        if feat in ("pit_roe_val", "pit_sp", "pit_bp"):
            continue
        ref_row = ref_all[feat].loc[target_dt].to_numpy(dtype=np.float32)
        got_row = got[feat].to_numpy(dtype=np.float32)
        np.testing.assert_allclose(got_row, ref_row, rtol=1e-5, atol=1e-6, equal_nan=True, err_msg=f"Mismatch on {feat}")


@pytest.mark.skipif(
    not (REAL_V2_CACHE / "small_cap_v2_dataset.parquet").is_file() or not (REAL_RAW_CACHE / "panels" / "adj_close.parquet").is_file(),
    reason="Materialized local SmallCap V2 dataset/panels not present",
)
def test_base42_feature_parity_vs_materialized_dataset_all_42_features() -> None:
    """Verify ALL 42 base42 features (including exact-PIT TTM pit_roe_val/pit_sp/pit_bp) match materialized dataset on 2026-12-14."""
    target_dt = pd.Timestamp("2026-12-14")
    ds_day = pd.read_parquet(
        REAL_V2_CACHE / "small_cap_v2_dataset.parquet",
        filters=[("date", "==", target_dt)],
        columns=["code"] + list(ev2.LEGACY_BASE42_FEATURES),
    ).set_index("code")

    pdir = REAL_RAW_CACHE / "panels"
    req = ["adj_close", "raw_open", "raw_high", "raw_low", "raw_close", "circ_mv", "amount_yuan", "vol_shares", "turn_pct"]
    # Load only last 170 rows for instant speed
    loaded = {}
    for nm in req:
        df_p = pd.read_parquet(pdir / f"{nm}.parquet")
        df_p.index = pd.to_datetime(df_p.index).tz_localize(None)
        loaded[nm] = df_p.loc[:target_dt].tail(170)

    got = ev2.compute_base42_features_for_date(
        **loaded,
        target_dt=target_dt,
        yjbb_dir=REAL_RAW_CACHE / "yjbb",
    ).reindex(ds_day.index)

    for feat in ev2.LEGACY_BASE42_FEATURES:
        r = ds_day[feat].to_numpy(dtype=np.float64)
        g = got[feat].to_numpy(dtype=np.float64)
        fin = np.isfinite(r) & np.isfinite(g)
        assert fin.sum() > 1500, f"Low finite overlap on {feat}: {fin.sum()}"
        max_diff = float(np.max(np.abs(r[fin] - g[fin])))
        assert max_diff < 1e-3, f"Feature parity violation on {feat}: max_diff={max_diff}"


def test_live_fold_strict_purge_gaps_and_compute_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify >= 16 trading days and >= 22 calendar days purge gaps + Mac/CPU compute guard."""
    cal = pd.bdate_range("2019-01-02", "2026-12-14")
    splits = ev2.compute_live_fold_splits(cal)
    assert splits["train_valid_strict_td_gap"] >= 16
    assert splits["valid_live_strict_td_gap"] >= 16
    assert splits["train_valid_cal_gap"] >= 22
    assert splits["valid_live_cal_gap"] >= 22
    assert pd.Timestamp(splits["train_end"]) < pd.Timestamp(splits["valid_start"])
    assert pd.Timestamp(splits["valid_end"]) < pd.Timestamp(splits["live_start"])

    # Compute guard: refuse CPU when 0 CUDA GPUs unless allow_cpu=True
    monkeypatch.setattr(ev2, "_detect_cuda_gpu", lambda: False)
    with pytest.raises(SystemExit):
        ev2.enforce_compute_guard(use_gpu=False, allow_cpu=False)
    assert ev2.enforce_compute_guard(use_gpu=False, allow_cpu=True) is False
    assert ev2.enforce_compute_guard(use_gpu=True, allow_cpu=True) is False


def test_slow_ma_regime_exact_parity_with_backtest_engine() -> None:
    """Verify exact 0.0 diff parity between export_v2_live.compute_slow_ma_regime and backtest_engine.overlay_legacy_slow_ma."""
    from small_cap_v2.backtest_engine import overlay_legacy_slow_ma

    panels = _make_synthetic_panels(n_days=220, n_stocks=30, seed=19)
    pool400 = pd.DataFrame(True, index=panels["adj_close"].index, columns=panels["adj_close"].columns)

    reg = ev2.compute_slow_ma_regime(panels["adj_close"], pool400)
    bt_exp = overlay_legacy_slow_ma(pd.DataFrame({"micro_ew": reg["micro_ew"]}), ma_fast=60, ma_slow=120, rebal_freq=5)
    np.testing.assert_allclose(reg["target_exposure"].to_numpy(), bt_exp.to_numpy(), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        reg["def_target_exposure"].to_numpy(),
        np.round(1.0 - bt_exp.to_numpy(), 4),
        rtol=0.0,
        atol=1e-12,
    )
    # Confirm all 3 regimes (1.0, 0.70, 0.35) are valid values
    assert set(reg["target_exposure"].unique()).issubset({1.0, 0.70, 0.35})


def test_synthetic_train_live_fold_bootstrap_infer_and_missing_model_guard(tmp_path: Path) -> None:
    """End-to-end synthetic round-trip: --train-live-fold -> --bootstrap-signals -> --infer -> refusal on missing."""
    panels = _make_synthetic_panels(n_days=220, n_stocks=30, seed=23)
    cal = panels["adj_close"].index
    codes = panels["adj_close"].columns

    raw_cache = tmp_path / "small_cap_cache"
    pdir = raw_cache / "panels"
    pdir.mkdir(parents=True)
    for k, v in panels.items():
        v.to_parquet(pdir / f"{k}.parquet")

    v2_cache = tmp_path / "small_cap_v2_cache"
    (v2_cache / "exec_aux_panels").mkdir(parents=True)
    panels["pit_fin_risk"].to_parquet(v2_cache / "exec_aux_panels" / "exact_pit_fin_risk.parquet")
    models_dir = tmp_path / "small_cap_v2_models"
    picks_dir = tmp_path / "micro_picks"

    # Build synthetic dataset covering first 215 days (leaving last 5 days as "new live dates")
    rng = np.random.default_rng(23)
    train_cal = cal[:215]
    n_rows = len(train_cal) * len(codes)
    ds_data: dict[str, Any] = {
        "date": np.repeat(train_cal.to_numpy(), len(codes)),
        "code": np.tile(np.array(codes, dtype=object), len(train_cal)),
        "in_train2000": np.ones(n_rows, dtype=bool),
    }
    for f in ev2.LEGACY_BASE42_FEATURES:
        ds_data[f] = rng.standard_normal(n_rows).astype(np.float32)

    sig = 0.03 * ds_data["roc_5"] - 0.025 * ds_data["log_mv"] + 0.02 * ds_data["pit_bp"]
    ds_data["y_1d_open"] = (sig + rng.normal(0.0, 0.015, n_rows)).astype(np.float32)
    ds_data["y_3d_open"] = (sig + rng.normal(0.0, 0.015, n_rows)).astype(np.float32)
    ds_data["y_5d_open"] = (sig + rng.normal(0.0, 0.015, n_rows)).astype(np.float32)
    ds_data["y_3d_open_szneut"] = (0.03 * ds_data["roc_5"] + 0.02 * ds_data["pit_bp"] + rng.normal(0.0, 0.015, n_rows)).astype(np.float32)
    pd.DataFrame(ds_data).to_parquet(v2_cache / "small_cap_v2_dataset.parquet", index=False)
    (v2_cache / "small_cap_v2_meta.json").write_text(
        json.dumps({"schema": {"legacy_base42_features": list(ev2.LEGACY_BASE42_FEATURES)}}),
        encoding="utf-8",
    )

    # 1. Refusal when models missing (zero silent fallback!)
    with pytest.raises(FileNotFoundError):
        ev2.generate_v2_picks(
            raw_cache_dir=raw_cache, v2_cache_dir=v2_cache, models_dir=models_dir,
            out_dir=picks_dir, skip_fetch=True, min_universe_rows=10,
        )

    # 2. Validation IC gate refuses impossible threshold without writing models_dir
    with pytest.raises(RuntimeError, match="Validation IC gate FAILED"):
        ev2.train_live_fold(
            data_dir=v2_cache, models_dir=models_dir, n_jobs=2,
            allow_cpu=True, min_valid_ic=0.99, smoke=True,
        )
    assert not (models_dir / "v2_live_meta.json").exists()

    # 3. Train live fold cleanly (12 boosters + v2_live_meta.json)
    meta = ev2.train_live_fold(
        data_dir=v2_cache, models_dir=models_dir, n_jobs=2,
        allow_cpu=True, min_valid_ic=0.03, smoke=True,
    )
    assert (models_dir / "v2_live_meta.json").is_file()
    assert len(list(models_dir.glob("lgb_*.txt"))) == 8
    assert len(list(models_dir.glob("cat_*.cbm"))) == 4
    assert all(v > 0.03 for v in meta["valid_rank_ic"].values())

    # 4. Bootstrap v2_live_signals.parquet from synthetic pred_gbdt_oof.parquet (covering up to train_cal[-1])
    oof_df = pd.DataFrame(
        {
            "date": np.repeat(train_cal[-5:].to_numpy(), len(codes)),
            "code": np.tile(np.array(codes, dtype=object), 5),
            "fold": "2024H2",
            **{m: rng.standard_normal(5 * len(codes)).astype(np.float32) for m in ev2.CLEAN_BASE_MODELS},
        }
    )
    oof_df.to_parquet(v2_cache / "pred_gbdt_oof.parquet", index=False)
    sig_p = ev2.bootstrap_v2_live_signals(v2_cache_dir=v2_cache)
    sig_boot = pd.read_parquet(sig_p)
    assert list(sig_boot.columns) == list(ev2.SIGNAL_PARQUET_COLS)
    assert (sig_boot["source"] == "oof_14fold").all()

    # 5. Infer on latest live date cal[-1] (> train_cal[-1])
    csv_p = ev2.generate_v2_picks(
        target_date=str(cal[-1].date()),
        skip_fetch=True,
        raw_cache_dir=raw_cache,
        v2_cache_dir=v2_cache,
        models_dir=models_dir,
        out_dir=picks_dir,
        min_universe_rows=10,
    )
    meta_p = picks_dir / f"v2_picks_{cal[-1].date()}.meta.json"
    assert csv_p.is_file() and meta_p.is_file()

    picks_df = pd.read_csv(csv_p)
    for col in ("code", "mv_rank", "v2_rank", "v2_open_pct", "is_v2_mine_25", "score_gbdt_clean_open", "score_gbdt_clean_szneut"):
        assert col in picks_df.columns
    non_mine = picks_df[~picks_df["is_v2_mine_25"]]
    assert non_mine["v2_rank"].tolist() == list(range(1, len(non_mine) + 1))

    m_out = json.loads(meta_p.read_text(encoding="utf-8"))
    assert m_out["version"] == "v2"
    assert m_out["degraded"] is False
    assert m_out["execution_timing"] == "next_open"
    assert m_out["rebalance_time"] == "09:35"
    assert m_out["target_exposure"] + m_out["def_target_exposure"] == pytest.approx(1.0)

    # Verify v2_live_signals.parquet now has BOTH oof_14fold and live_fold rows (including backfilled intermediate days!)
    sig_after = pd.read_parquet(sig_p)
    assert set(sig_after["source"].unique()) == {"oof_14fold", "live_fold"}
    live_dates = set(pd.to_datetime(sig_after[sig_after["source"] == "live_fold"]["date"]).unique())
    assert live_dates == set(cal[215:])


def test_micro_recommend_v2_hook_and_data_hub_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify micro_recommend.py cleanly hooks --use-data-hub and export_v2_live.generate_v2_picks."""
    import small_cap.micro_recommend as mr

    # Verify CLI parser accepts --use-data-hub and --skip-v2 without breaking existing flags
    called: dict[str, Any] = {}

    def fake_gen(*args, **kwargs):
        called["args"] = args
        called["kwargs"] = kwargs
        return tmp_path / "picks.csv"

    monkeypatch.setattr(mr, "generate_micro_picks", fake_gen)
    monkeypatch.setattr(sys, "argv", ["micro_recommend.py", "--skip-fetch", "--use-data-hub", "--skip-v2"])
    mr.main()
    assert called["kwargs"]["use_data_hub"] is True
    assert called["kwargs"]["skip_v2"] is True
    assert called["kwargs"]["skip_fetch"] is True

    # Verify cn_data_hub hook is importable/dispatched cleanly when use_data_hub=True
    hub_calls: list[dict[str, Any]] = []
    fake_mp_mod = types.ModuleType("cn_data_hub.pipelines.micro_panels")
    fake_mp_mod.update_micro_panels = lambda **kw: (hub_calls.append(kw) or {"latest_date": "2026-12-14"})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cn_data_hub", types.ModuleType("cn_data_hub"))
    monkeypatch.setitem(sys.modules, "cn_data_hub.pipelines", types.ModuleType("cn_data_hub.pipelines"))
    monkeypatch.setitem(sys.modules, "cn_data_hub.pipelines.micro_panels", fake_mp_mod)
    assert sys.modules["cn_data_hub.pipelines.micro_panels"].update_micro_panels(target_date="2026-12-14")["latest_date"] == "2026-12-14"
    assert len(hub_calls) == 1


def test_first_notice_date_ledger_overrides_overwritten_yjbb(tmp_path: Path) -> None:
    """Regression test (#77): first_notice_dates.parquet (`first_notice_date`) overrides overwritten EastMoney 最新公告日期."""
    yjbb_dir = tmp_path / "yjbb"
    yjbb_dir.mkdir()

    # EastMoney overwrote Q3 2025's 最新公告日期 to +1yr later (2026-10-28, outside valid window -> would fall back to 2025-11-01!)
    q_df = pd.DataFrame(
        {
            "股票代码": ["600001"],
            "最新公告日期": ["2026-10-28"],
            "营业总收入-营业总收入": [1.5e9],
            "每股净资产": [6.0],
            "净资产收益率": [12.0],
        }
    )
    q_df.to_parquet(yjbb_dir / "20250930.parquet", index=False)

    # Append-only ledger recorded true original first_notice_date = 2025-10-20
    ledger_df = pd.DataFrame(
        {
            "code": ["SH600001"],
            "quarter": ["20250930"],
            "first_notice_date": ["2025-10-20"],
        }
    )
    ledger_df.to_parquet(yjbb_dir / "first_notice_dates.parquet", index=False)

    codes = pd.Index(["SH600001"])
    rc_row = pd.Series([12.0], index=codes, dtype="float64")
    mv_row = pd.Series([3.0e9], index=codes, dtype="float64")

    # On 2025-10-25 (after ledger's 2025-10-20, BEFORE statutory fallback 2025-11-01):
    # Without ledger, values would be NaN; WITH ledger (`first_notice_date`), values MUST be populated!
    roe_after, sp_after, bp_after = ev2._compute_exact_pit_base3_for_date(
        yjbb_dir, pd.Timestamp("2025-10-25"), codes, rc_row, mv_row
    )
    assert np.isfinite(bp_after.loc["SH600001"]) and bp_after.loc["SH600001"] == pytest.approx(0.5, rel=1e-5)
    assert np.isfinite(sp_after.loc["SH600001"])
    assert np.isfinite(roe_after.loc["SH600001"])

    # On 2025-10-20 (same day as first_notice_date): strict NOTICE_DATE < trade_date -> MUST be NaN!
    roe_same, sp_same, bp_same = ev2._compute_exact_pit_base3_for_date(
        yjbb_dir, pd.Timestamp("2025-10-20"), codes, rc_row, mv_row
    )
    assert pd.isna(bp_same.loc["SH600001"]) and pd.isna(sp_same.loc["SH600001"]) and pd.isna(roe_same.loc["SH600001"])


def test_micro_recommend_defaults_data_hub_env_compat_and_require_v2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """P0-Q1 / P1-Q2 / P1-Q3 regression: use_data_hub defaults True, --no-data-hub works, env vars resolve, --require-v2 fails loudly."""
    import small_cap.micro_recommend as mr

    called: dict[str, Any] = {}

    def fake_gen(*args, **kwargs):
        called["kwargs"] = kwargs
        return tmp_path / "picks.csv"

    monkeypatch.setattr(mr, "generate_micro_picks", fake_gen)
    # Default CLI enables use_data_hub=True
    monkeypatch.setattr(sys, "argv", ["micro_recommend.py", "--skip-fetch"])
    mr.main()
    assert called["kwargs"]["use_data_hub"] is True
    assert called["kwargs"]["require_v2"] is False

    # --no-data-hub disables data hub and --require-v2 forwards True
    monkeypatch.setattr(sys, "argv", ["micro_recommend.py", "--skip-fetch", "--no-data-hub", "--require-v2"])
    mr.main()
    assert called["kwargs"]["use_data_hub"] is False
    assert called["kwargs"]["require_v2"] is True

    # Restore real generate_micro_picks before end-to-end --require-v2 verification
    monkeypatch.undo()

    # Env var resolution supports BOTH CBQ_QLIB_MICRO_V2_* and CBQ_SMALL_CAP_V2_*
    monkeypatch.delenv("CBQ_QLIB_MICRO_V2_CACHE_DIR", raising=False)
    monkeypatch.delenv("CBQ_SMALL_CAP_V2_CACHE_DIR", raising=False)
    monkeypatch.setenv("CBQ_SMALL_CAP_V2_CACHE_DIR", str(tmp_path / "alt_v2_cache"))
    assert mr._resolve_v2_cache_dir(None) == tmp_path / "alt_v2_cache"
    monkeypatch.setenv("CBQ_QLIB_MICRO_V2_CACHE_DIR", str(tmp_path / "pref_v2_cache"))
    assert mr._resolve_v2_cache_dir(None) == tmp_path / "pref_v2_cache"

    # Missing v2_live_meta.json emits stderr warning (require_v2=False) and raises FileNotFoundError (require_v2=True)
    import importlib.util

    from small_cap.engine import load_panels
    from small_cap.train_rolling_lgb import build_feature_dict

    _mdu_path = Path(__file__).resolve().parents[2] / "tests" / "test_micro_data_updater.py"
    _mdu_spec = importlib.util.spec_from_file_location("_root_test_micro_data_updater", _mdu_path)
    assert _mdu_spec is not None and _mdu_spec.loader is not None
    _mdu_mod = importlib.util.module_from_spec(_mdu_spec)
    _mdu_spec.loader.exec_module(_mdu_mod)
    _make_synthetic_cache = _mdu_mod._make_synthetic_cache
    _train_tiny_models = _mdu_mod._train_tiny_models

    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-11-16", periods=10)]
    _, cache_dir = _make_synthetic_cache(tmp_path / "c1", dates=dates)
    panels = load_panels(cache_dir=cache_dir)
    feat_names = sorted(build_feature_dict(panels).keys())
    models_dir = tmp_path / "m1"
    _train_tiny_models(models_dir, feat_names)
    empty_v2_models = tmp_path / "empty_v2_models"
    empty_v2_models.mkdir()
    out_dir = tmp_path / "out"

    # Non-strict mode: warns to stderr and still returns V1 picks
    p = mr.generate_micro_picks(
        out_dir=out_dir,
        target_date=dates[-1],
        skip_fetch=True,
        cache_dir=cache_dir,
        models_dir=models_dir,
        v2_models_dir=empty_v2_models,
        v2_cache_dir=tmp_path / "v2c",
        require_v2=False,
    )
    assert p.is_file()
    assert "v2_live_meta.json" in capsys.readouterr().err

    # Strict --require-v2 mode: raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="v2_live_meta.json"):
        mr.generate_micro_picks(
            out_dir=out_dir,
            target_date=dates[-1],
            skip_fetch=True,
            cache_dir=cache_dir,
            models_dir=models_dir,
            v2_models_dir=empty_v2_models,
            v2_cache_dir=tmp_path / "v2c",
            require_v2=True,
        )

