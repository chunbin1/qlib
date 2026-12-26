"""US Centurion post_close 增量归档（preds_short_wf dtype 守卫 + centurion/vanguard 日内信号幂等原子归档）单测。

全部在 tmp_path 沙箱运行，绝不触碰 ~/.qlib 或正式数据。
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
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
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_5m_csv(path: Path, day_ymd: str, open_px: float = 100.0, end_time: str = "15:55") -> None:
    times = ["09:35", "09:40", "09:45", "10:00", "11:00", "13:00", "15:50", "15:55"]
    rows = []
    px = open_px
    for t in times:
        if t > end_time:
            break
        o = px
        h = px * 1.005
        l = px * 0.992
        c = px * 0.997
        rows.append({"date": f"{day_ymd} {t}", "open": o, "high": h, "low": l, "close": c, "volume": 10000.0})
        px = c
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _setup_post_close_sandbox(tmp_path: Path, *, complete_5m: bool = True) -> dict[str, Path]:
    vmod = _load_mod("vanguard_04_t3", US_CENTURION_DIR / "04_build_and_train_vanguard.py")
    tmod = _load_mod("train_02_t3", US_CENTURION_DIR / "02_train_centurion_colab.py")

    hub_gold = tmp_path / "us_hub_v1" / "gold" / "us_centurion"
    hub_view = tmp_path / "us_hub_v1" / "views" / "us_centurion_cache"
    models_dir = tmp_path / "models"
    apex_dir = tmp_path / "apex_cache"
    ib_dir = tmp_path / "cbq_data" / "ib"
    alp_dir = tmp_path / "cbq_data" / "alpaca"
    for d in (hub_gold, hub_view, models_dir, apex_dir, ib_dir, alp_dir):
        d.mkdir(parents=True, exist_ok=True)

    feats_h5 = ["mom_5d", "vol_20d"]
    feats_0940 = list(tmod.FEATS_0940)
    feats_short = list(vmod.FEATS_VANGUARD_0935)
    feats_long = list(vmod.FEATS_VANGUARD_LONG_0935)
    mkt_cols = ["spy_mom_20d", "spy_vol_20d", "mkt_b1"]

    rng = np.random.default_rng(42)
    # 1) H5 模型
    x_h5 = rng.normal(size=(40, len(feats_h5))).astype(np.float32)
    y_h5 = rng.normal(0.0, 0.02, size=40).astype(np.float32)
    m_lgb5 = lgb.LGBMRegressor(n_estimators=5, num_leaves=4, min_child_samples=5, random_state=1, verbose=-1).fit(x_h5, y_h5)
    m_cat5 = CatBoostRegressor(iterations=5, depth=2, random_seed=1, verbose=0, allow_writing_files=False).fit(x_h5, y_h5)
    m_lgb5.booster_.save_model(str(models_dir / "lgb_h5.txt"))
    m_cat5.save_model(str(models_dir / "cat_h5.cbm"))

    # 2) 日内模型（centurion + vanguard short/long）
    for prefix, fcols in (("0940", feats_0940), ("vanguard_short", feats_short), ("vanguard_long", feats_long)):
        xm = rng.normal(size=(60, len(fcols))).astype(np.float32)
        ym = rng.normal(0.01, 0.01, size=60).astype(np.float32)
        ml = lgb.LGBMRegressor(n_estimators=5, num_leaves=4, min_child_samples=5, random_state=1, verbose=-1).fit(xm, ym)
        mc = CatBoostRegressor(iterations=5, depth=2, random_seed=1, verbose=0, allow_writing_files=False).fit(xm, ym)
        net = tmod.CenturionEventGateNet(len(fcols), len(mkt_cols), d_model=32, nhead=4)
        if prefix == "0940":
            ml.booster_.save_model(str(models_dir / "lgb_0940.txt"))
            mc.save_model(str(models_dir / "cat_0940.cbm"))
            torch.save({"d_feat": len(fcols), "d_mkt": len(mkt_cols), "states": [net.state_dict()]}, models_dir / "gate_0940_5s.pt")
        else:
            ml.booster_.save_model(str(models_dir / f"{prefix}_lgb.txt"))
            mc.save_model(str(models_dir / f"{prefix}_cat.cbm"))
            torch.save({"d_feat": len(fcols), "d_mkt": len(mkt_cols), "states": [net.state_dict()]}, models_dir / f"{prefix}_gate_5s.pt")

    (models_dir / "centurion_live_meta.json").write_text(
        json.dumps({"feats_h5": feats_h5, "feats_0940": feats_0940, "mkt_cols": mkt_cols}),
        encoding="utf-8",
    )
    (models_dir / "vanguard_live_meta.json").write_text(
        json.dumps({
            "feats_short": feats_short,
            "feats_long": feats_long,
            "mkt_cols": mkt_cols,
            "long_mode": "s_long_catrev",
            "ml_thr_short": -5.0,
            "ml_thr_long": -5.0,
            "short_trail_arm_pct": 0.0,
            "short_trail_giveback": 0.0,
            "long_trail_arm_pct": 0.0,
            "long_trail_giveback": 0.0,
            "short_vwap_arm_pct": 0.0,
            "short_vwap_min_time": "09:40",
            "long_vwap_arm_pct": 0.015,
            "long_vwap_min_time": "09:40",
        }),
        encoding="utf-8",
    )

    # 3) 历史 preds_short_wf（含一列 panel 中不存在的 float32 列 extra_f32，检验无 float64 dtype 漂移！）
    ps_old = pd.DataFrame({
        "date": pd.to_datetime(["2026-12-21", "2026-12-21"]),
        "symbol": ["AAPL", "NVDA"],
        "zero_ml_rule": np.array([0.6, 0.7], dtype=np.float32),
        "pred_master_h40_5s": np.array([0.02, 0.03], dtype=np.float32),
        "pred_master_h10_5s": np.array([0.01, 0.02], dtype=np.float32),
        "pred_lgb_mono": np.array([0.01, 0.02], dtype=np.float32),
        "pred_cat_mono": np.array([0.01, 0.02], dtype=np.float32),
        "pred_lgb_h5": np.array([0.01, 0.02], dtype=np.float32),
        "pred_cat_h5": np.array([0.01, 0.02], dtype=np.float32),
        "pred_gate_h5": np.array([0.0, 0.0], dtype=np.float32),
        "fwd_open_1": np.array([0.005, 0.006], dtype=np.float32),
        "vol_20d": np.array([0.02, 0.03], dtype=np.float32),
        "log_dv_20d": np.array([18.0, 19.0], dtype=np.float32),
        "beta_spy_60": np.array([1.1, 1.4], dtype=np.float32),
        "extra_f32_missing_in_panel": np.array([0.1, 0.2], dtype=np.float32),
    })
    ps_old.to_parquet(hub_gold / "preds_short_wf.parquet", index=False)

    # 4) 上游 APEX_CACHE 包含新交易日 2026-12-22（完整 5 个 zero_ml_rule 因子列 + 真实 5-seed H40/H10 预测列）
    panel_df = pd.DataFrame({
        "date": pd.to_datetime(["2026-12-21", "2026-12-21", "2026-12-22", "2026-12-22"]),
        "symbol": ["AAPL", "NVDA", "AAPL", "NVDA"],
        "m5_amihud_20d_fill": np.array([0.1, 0.2, 0.12, 0.22], dtype=np.float32),
        "idio_mom_120d": np.array([0.08, 0.14, 0.09, 0.15], dtype=np.float32),
        "fip_cont_60d": np.array([0.3, 0.5, 0.32, 0.52], dtype=np.float32),
        "anal_fb_60d": np.array([0.1, 0.25, 0.15, 0.28], dtype=np.float32),
        "idio_mom_20d": np.array([0.05, 0.08, 0.06, 0.09], dtype=np.float32),
        "fb_sent_20d": np.array([0.2, 0.3, 0.25, 0.35], dtype=np.float32),
        "mom_5d": np.array([0.02, 0.03, 0.025, 0.035], dtype=np.float32),
        "vol_20d": np.array([0.02, 0.03, 0.021, 0.031], dtype=np.float32),
        "log_dv_20d": np.array([18.0, 19.0, 18.1, 19.1], dtype=np.float32),
        "beta_spy_60": np.array([1.1, 1.4, 1.1, 1.4], dtype=np.float32),
        "fwd_open_1": np.array([0.005, 0.006, 0.0, 0.0], dtype=np.float32),
    })
    panel_df.to_parquet(apex_dir / "us_apex_panel.parquet", index=False)
    pd.DataFrame({
        "date": pd.to_datetime(["2026-12-21", "2026-12-21", "2026-12-22", "2026-12-22"]),
        "symbol": ["AAPL", "NVDA", "AAPL", "NVDA"],
        "pred_lgb_mono": np.array([0.01, 0.02, 0.015, 0.025], dtype=np.float32),
        "pred_cat_mono": np.array([0.01, 0.02, 0.015, 0.025], dtype=np.float32),
    }).to_parquet(apex_dir / "pred_monotone_trees.parquet", index=False)
    pd.DataFrame({
        "date": pd.to_datetime(["2026-12-21", "2026-12-21", "2026-12-22", "2026-12-22"]),
        "symbol": ["AAPL", "NVDA", "AAPL", "NVDA"],
        "pred_master_gate": np.array([0.02, 0.03, 0.022, 0.032], dtype=np.float32),
        "pred_master_h40_5s": np.array([0.021, 0.031, 0.023, 0.033], dtype=np.float32),
        "pred_master_h10_5s": np.array([0.011, 0.021, 0.013, 0.023], dtype=np.float32),
    }).to_parquet(apex_dir / "pred_master_gate.parquet", index=False)
    w_open = pd.DataFrame(
        {"AAPL": [100.0, 101.0], "NVDA": [200.0, 202.0]},
        index=pd.to_datetime(["2026-12-21", "2026-12-22"]),
    )
    w_open.to_parquet(apex_dir / "wide_open.parquet")

    # 5) 历史日内缓存（截至 20261211，共 22 个历史日用于因果 Z-score）
    hist_days = [f"202611{d:02d}" for d in range(1, 23)]
    ev_hist = pd.DataFrame({
        "d": hist_days,
        "sym": ["AAPL"] * len(hist_days),
        "mom_5d": np.full(len(hist_days), 0.03, dtype=np.float32),
        "open_1d": np.full(len(hist_days), 100.0, dtype=np.float64),
        "prev_c": np.full(len(hist_days), 99.0, dtype=np.float64),
    })
    ev_hist.to_parquet(hub_gold / "intraday_event_panel.parquet", index=False)

    pi_hist = pd.DataFrame({
        "d": hist_days,
        "sym": ["AAPL"] * len(hist_days),
        "open_1d": np.full(len(hist_days), 100.0, dtype=np.float64),
        "open_0940": np.full(len(hist_days), 100.2, dtype=np.float64),
        "prev_c": np.full(len(hist_days), 99.0, dtype=np.float64),
        "gap": np.full(len(hist_days), 0.04, dtype=np.float64),
        "gap_z": np.full(len(hist_days), 3.2, dtype=np.float32),
        "vol20": np.full(len(hist_days), 0.02, dtype=np.float32),
        "dv20": np.full(len(hist_days), 1e8, dtype=np.float64),
        "beta60": np.full(len(hist_days), 1.1, dtype=np.float32),
        "rvol5": np.full(len(hist_days), 2.1, dtype=np.float32),
        "cloc5": np.full(len(hist_days), 0.2, dtype=np.float32),
        "b1_ret": np.full(len(hist_days), -0.004, dtype=np.float64),
        "pre_cnt": np.full(len(hist_days), 1.0, dtype=np.float32),
        "pre_qm": np.full(len(hist_days), 0.0, dtype=np.float32),
        "pre_qmin": np.full(len(hist_days), -0.1, dtype=np.float32),
        "pre_qmax": np.full(len(hist_days), 0.1, dtype=np.float32),
        "raw_0940": np.full(len(hist_days), -0.01, dtype=np.float64),
        "sh_0940_15": np.full(len(hist_days), 0.01, dtype=np.float64),
        "sh_0940_20": np.full(len(hist_days), 0.01, dtype=np.float64),
        "pred_cat_sh940": np.linspace(-0.01, 0.01, len(hist_days), dtype=np.float32),
        "pred_lgb_sh940": np.linspace(-0.01, 0.01, len(hist_days), dtype=np.float32),
        "pred_gate_sh940": np.linspace(-0.01, 0.01, len(hist_days), dtype=np.float32),
    })
    pi_hist.to_parquet(hub_gold / "preds_intraday_wf.parquet", index=False)

    vp_hist = pd.DataFrame({
        "d": hist_days,
        "is_event_0940": [True] * len(hist_days),
        "pre_cnt": np.full(len(hist_days), 1.0, dtype=np.float32),
        "pre_qm": np.full(len(hist_days), 0.5, dtype=np.float32),
        "dv20": np.full(len(hist_days), 1e8, dtype=np.float64),
        "gap_z": np.full(len(hist_days), 2.5, dtype=np.float32),
        "pred_cat_short": np.linspace(-0.01, 0.01, len(hist_days), dtype=np.float32),
        "pred_lgb_short": np.linspace(-0.01, 0.01, len(hist_days), dtype=np.float32),
        "pred_gate_short": np.linspace(-0.01, 0.01, len(hist_days), dtype=np.float32),
        "pred_cat_long": np.linspace(-0.01, 0.01, len(hist_days), dtype=np.float32),
        "pred_lgb_long": np.linspace(-0.01, 0.01, len(hist_days), dtype=np.float32),
        "pred_gate_long": np.linspace(-0.01, 0.01, len(hist_days), dtype=np.float32),
    })
    vp_hist.to_parquet(hub_gold / "vanguard_preds_wf.parquet", index=False)

    vg_sig_old = pd.DataFrame({
        "d": pd.Series(["20261122"], dtype="object"),
        "sym": pd.Series(["AAPL"], dtype="object"),
        "side": pd.Series(["SHORT"], dtype="object"),
        "open_0940": np.array([100.2], dtype=np.float64),
        "ret_exec": np.array([0.01], dtype=np.float32),
        "prio": np.array([3.5], dtype=np.float32),
        "ml_z": np.array([0.8], dtype=np.float32),
        "gap": np.array([0.06], dtype=np.float64),
        "gap_z": np.array([3.2], dtype=np.float32),
        "dv20": np.array([1e8], dtype=np.float64),
        "leg_tag": pd.Series(["S3_ExtGap"], dtype="object"),
        "stop_pct": np.array([0.04], dtype=np.float32),
        "trail_arm_pct": np.array([0.0], dtype=np.float32),
        "trail_giveback": np.array([0.0], dtype=np.float32),
        "vwap_arm_pct": np.array([0.0], dtype=np.float32),
        "vwap_min_time": pd.Series(["09:40"], dtype="object"),
        "vol20": np.array([0.02], dtype=np.float32),
        "b1_ret": np.array([-0.005], dtype=np.float64),
        "cloc5": np.array([0.2], dtype=np.float32),
        "pre_cnt": np.array([0.0], dtype=np.float32),
        "pre_qm": np.array([0.0], dtype=np.float32),
        "pre_qmin": np.array([0.0], dtype=np.float32),
        "pre_qmax": np.array([0.0], dtype=np.float32),
        "mom_5d": np.array([0.03], dtype=np.float32),
        "pos_20d": np.array([0.85], dtype=np.float32),
        "sh_0940_20": np.array([0.01], dtype=np.float64),
        "lg_0940_20": np.array([-0.01], dtype=np.float64),
        "raw_0940": np.array([-0.01], dtype=np.float64),
    })
    vg_sig_old.to_parquet(hub_gold / "vanguard_intraday_signals.parquet", index=False)

    # 通过 03_export_and_audit 生成基线 centurion_intraday_signals.parquet
    e03 = _load_mod("export_03_seed", US_CENTURION_DIR / "03_export_and_audit.py")
    e03.main(cache_dir=hub_gold, apex_cache=apex_dir)

    # 在 views/us_centurion_cache 创建符号链接指向 gold/us_centurion（100% 镜像 us_hub_v1 结构）
    for fn in (
        "preds_short_wf.parquet",
        "intraday_event_panel.parquet",
        "preds_intraday_wf.parquet",
        "vanguard_preds_wf.parquet",
        "centurion_intraday_signals.parquet",
        "vanguard_intraday_signals.parquet",
        "centurion_ultra_daily.parquet",
    ):
        (hub_view / fn).symlink_to(hub_gold / fn)

    # 6) 当日 20261222 的 live_0935_bars_20261222.json + 5m K 线（触发 S3_ExtGap 做空）
    bars_20261222 = [
        {
            "d": "20261222", "bar_date": "20261222", "prev_feature_date": "20261221",
            "sym": "NVDA", "open_1d": 202.0, "open_0940": 201.0, "prev_c": 188.0,
            "gap": 0.0744, "vol20": 0.02, "dv20": 2e8, "beta60": 1.3,
            "rvol5": 2.8, "cloc5": 0.15, "b1_ret": -0.005, "gap_z": 3.5, "b1_z": -0.25,
            "mkt_b1": 0.001, "rel_b1": -0.006, "mom_5d": 0.04, "mom_20d": 0.08, "mom_60d": 0.15,
            "pos_20d": 0.90, "tug_5d": 0.2, "fb_sent_20d": 0.1, "earn_pead_score": 0.0,
            "m5_late_early_diff_20d_fill": 0.0, "m5_amihud_20d_fill": 0.0,
            "pre_cnt": 0.0, "pre_qm": 0.0, "pre_qmin": 0.0, "pre_qmax": 0.0, "pre_fbm": 0.0,
            "pre_earn": 0.0, "pre_anal": 0.0, "spy_mom_20d": 0.02, "spy_vol_20d": 0.01,
            "qqq_spy_rel_20d": 0.01, "spx_breadth_50": 0.65, "spx_cs_disp_20d": 0.02,
            "spy_above_sma200": 0.05, "is_event_0940": True, "news_ok": True,
        },
    ]
    (hub_view / "live_0935_bars_20261222.json").write_text(json.dumps(bars_20261222), encoding="utf-8")

    if complete_5m:
        _write_5m_csv(ib_dir / "NVDA_5m_raw.csv", "20261222", open_px=202.0, end_time="15:55")
    else:
        # 故意只写到 11:00，模拟盘后 5m 尚未补齐
        _write_5m_csv(ib_dir / "NVDA_5m_raw.csv", "20261222", open_px=202.0, end_time="11:00")

    return {
        "hub_gold": hub_gold,
        "hub_view": hub_view,
        "models_dir": models_dir,
        "apex_dir": apex_dir,
        "ib_dir": ib_dir,
        "alp_dir": alp_dir,
    }


def test_post_close_dtype_preservation_symlink_archive_and_idempotency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = _setup_post_close_sandbox(tmp_path, complete_5m=True)
    rmod = _load_mod("daily_refresh_t3_ok", US_CENTURION_DIR / "daily_refresh.py")

    monkeypatch.setattr(rmod, "CACHE_DIR", paths["hub_view"])
    monkeypatch.setattr(rmod, "MODELS_DIR", paths["models_dir"])
    monkeypatch.setattr(rmod, "APEX_CACHE", paths["apex_dir"])
    monkeypatch.setenv("CBQ_IB_DIR", str(paths["ib_dir"]))
    monkeypatch.setenv("CBQ_ALPACA_DIR", str(paths["alp_dir"]))

    ps_dtypes_before = pd.read_parquet(paths["hub_view"] / "preds_short_wf.parquet").dtypes
    c_dtypes_before = pd.read_parquet(paths["hub_view"] / "centurion_intraday_signals.parquet").dtypes
    v_dtypes_before = pd.read_parquet(paths["hub_view"] / "vanguard_intraday_signals.parquet").dtypes

    # 第 1 次运行 post_close
    res1 = rmod.run_post_close(as_of="2026-12-22", skip_apex_refresh=True)
    assert res1["status"] == "ok" and res1["latest_signal_date"] == "2026-12-22"
    assert res1["intraday_archive"]["status"] == "ok"
    assert res1["intraday_archive"]["centurion_appended"] >= 1
    assert res1["intraday_archive"]["vanguard_appended"] >= 1

    # 软链必须完好无损，真实写入落到 gold/us_centurion
    assert (paths["hub_view"] / "centurion_intraday_signals.parquet").is_symlink()
    assert (paths["hub_view"] / "vanguard_intraday_signals.parquet").is_symlink()

    ps_after1 = pd.read_parquet(paths["hub_gold"] / "preds_short_wf.parquet")
    c_after1 = pd.read_parquet(paths["hub_gold"] / "centurion_intraday_signals.parquet")
    v_after1 = pd.read_parquet(paths["hub_gold"] / "vanguard_intraday_signals.parquet")

    # 严格 dtype 一致（含 panel 缺失的 extra_f32_missing_in_panel 仍为 float32！）
    assert ps_after1.dtypes.equals(ps_dtypes_before)
    assert c_after1.dtypes.equals(c_dtypes_before)
    assert v_after1.dtypes.equals(v_dtypes_before)
    assert c_after1["d"].max() == "20261222"
    assert v_after1["d"].max() == "20261222"
    assert not c_after1.duplicated(subset=["d", "sym"]).any()
    assert not v_after1.duplicated(subset=["d", "sym"]).any()

    # 第 2 次重复运行 post_close：严格幂等（frame 逐元素/逐 dtype 完全等价）
    res2 = rmod.run_post_close(as_of="2026-12-22", skip_apex_refresh=True)
    assert res2["status"] == "ok"
    ps_after2 = pd.read_parquet(paths["hub_gold"] / "preds_short_wf.parquet")
    c_after2 = pd.read_parquet(paths["hub_gold"] / "centurion_intraday_signals.parquet")
    v_after2 = pd.read_parquet(paths["hub_gold"] / "vanguard_intraday_signals.parquet")

    pd.testing.assert_frame_equal(ps_after1, ps_after2, check_exact=True)
    pd.testing.assert_frame_equal(c_after1, c_after2, check_exact=True)
    pd.testing.assert_frame_equal(v_after1, v_after2, check_exact=True)


def test_post_close_skips_intraday_archive_gracefully_when_5m_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _setup_post_close_sandbox(tmp_path, complete_5m=False)
    rmod = _load_mod("daily_refresh_t3_skip", US_CENTURION_DIR / "daily_refresh.py")

    monkeypatch.setattr(rmod, "CACHE_DIR", paths["hub_view"])
    monkeypatch.setattr(rmod, "MODELS_DIR", paths["models_dir"])
    monkeypatch.setattr(rmod, "APEX_CACHE", paths["apex_dir"])
    monkeypatch.setenv("CBQ_IB_DIR", str(paths["ib_dir"]))
    monkeypatch.setenv("CBQ_ALPACA_DIR", str(paths["alp_dir"]))

    c_before = pd.read_parquet(paths["hub_gold"] / "centurion_intraday_signals.parquet")
    v_before = pd.read_parquet(paths["hub_gold"] / "vanguard_intraday_signals.parquet")

    # 5m 仅到 11:00 未补齐 -> 必须优雅跳过并打清晰 warning，绝不写脏行且不阻塞隔夜信号生成
    res = rmod.run_post_close(as_of="2026-12-22", skip_apex_refresh=True)
    assert res["status"] == "ok" and res["latest_signal_date"] == "2026-12-22"
    assert res["intraday_archive"]["status"] == "skipped"
    assert res["intraday_archive"]["centurion_appended"] == 0
    assert res["intraday_archive"]["vanguard_appended"] == 0
    captured = capsys.readouterr()
    assert "[WARN]" in captured.err and "5m K 线尚未补齐" in captured.err

    c_after = pd.read_parquet(paths["hub_gold"] / "centurion_intraday_signals.parquet")
    v_after = pd.read_parquet(paths["hub_gold"] / "vanguard_intraday_signals.parquet")
    assert "20261222" not in set(c_after["d"])
    assert "20261222" not in set(v_after["d"])
    pd.testing.assert_frame_equal(v_before, v_after, check_exact=True)
    assert len(c_after) == len(c_before)


def test_m3_historical_replay_equivalence_max_abs_diff_le_1e6(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """m3 回归：选定历史日从 centurion_intraday_signals.parquet 删除后，用 archive_post_close_intraday_signals 重算，
    逐列对比原行 max_abs_diff <= 1e-6。
    """
    paths = _setup_post_close_sandbox(tmp_path, complete_5m=True)
    rmod = _load_mod("daily_refresh_m3_replay", US_CENTURION_DIR / "daily_refresh.py")
    monkeypatch.setattr(rmod, "CACHE_DIR", paths["hub_view"])
    monkeypatch.setattr(rmod, "MODELS_DIR", paths["models_dir"])
    monkeypatch.setattr(rmod, "APEX_CACHE", paths["apex_dir"])
    monkeypatch.setenv("CBQ_IB_DIR", str(paths["ib_dir"]))
    monkeypatch.setenv("CBQ_ALPACA_DIR", str(paths["alp_dir"]))

    # 先正常归档 20261222 得到基准表，再删掉 20261222 行后用 archive_post_close_intraday_signals 完整回放对比
    res_seed = rmod.run_post_close(as_of="2026-12-22", skip_apex_refresh=True)
    assert res_seed["intraday_archive"]["status"] == "ok"
    cent_p = paths["hub_gold"] / "centurion_intraday_signals.parquet"
    vg_p = paths["hub_gold"] / "vanguard_intraday_signals.parquet"
    orig_c = pd.read_parquet(cent_p)
    orig_v = pd.read_parquet(vg_p)
    orig_c_day = orig_c[orig_c["d"] == "20261222"].sort_values(["d", "sym"]).reset_index(drop=True)
    orig_v_day = orig_v[orig_v["d"] == "20261222"].sort_values(["d", "sym"]).reset_index(drop=True)
    assert len(orig_c_day) >= 1 and len(orig_v_day) >= 1

    # 删除 20261222 后重新调用 archive_post_close_intraday_signals
    orig_c[orig_c["d"] != "20261222"].to_parquet(cent_p, index=False)
    orig_v[orig_v["d"] != "20261222"].to_parquet(vg_p, index=False)

    arch_res = rmod.archive_post_close_intraday_signals(
        "2026-12-22",
        cache_dir=paths["hub_view"],
        models_dir=paths["models_dir"],
        apex_cache=paths["apex_dir"],
        ib_dir=paths["ib_dir"],
        alpaca_dir=paths["alp_dir"],
    )
    assert arch_res["status"] == "ok"
    replayed_c = pd.read_parquet(cent_p)
    replayed_v = pd.read_parquet(vg_p)
    rep_c_day = replayed_c[replayed_c["d"] == "20261222"].sort_values(["d", "sym"]).reset_index(drop=True)
    rep_v_day = replayed_v[replayed_v["d"] == "20261222"].sort_values(["d", "sym"]).reset_index(drop=True)

    for label, lhs, rhs in (("centurion", orig_c_day, rep_c_day), ("vanguard", orig_v_day, rep_v_day)):
        assert list(lhs["sym"]) == list(rhs["sym"]), f"{label} symbols mismatch"
        assert lhs.dtypes.equals(rhs.dtypes), f"{label} dtypes mismatch"
        for col in lhs.columns:
            if pd.api.types.is_numeric_dtype(lhs[col].dtype) and not pd.api.types.is_bool_dtype(lhs[col].dtype):
                diff = float(np.max(np.abs(lhs[col].to_numpy(dtype=np.float64) - rhs[col].to_numpy(dtype=np.float64))))
                assert diff <= 1e-6, f"{label}.{col} max_abs_diff={diff} > 1e-6"
            else:
                assert list(lhs[col]) == list(rhs[col]), f"{label}.{col} mismatch"


def test_post_close_archive_reconciles_pool_mkt_b1_and_handles_luld_0945_and_unfilled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[H-7] & [M-5] regression on `daily_refresh.archive_post_close_intraday_signals`:
    - Reconciles `mkt_b1` & `rel_b1` to equal-weight active-pool `09:35` `b1_ret` mean when >= 20 pool symbols exist.
    - Archives `09:40`-halted LULD events that resume at `09:45` using `09:45` open, and archives extended LULD halts as 0.0.
    """
    paths = _setup_post_close_sandbox(tmp_path, complete_5m=True)
    rmod = _load_mod("daily_refresh_h7_m5", US_CENTURION_DIR / "daily_refresh.py")
    monkeypatch.setattr(rmod, "CACHE_DIR", paths["hub_view"])
    monkeypatch.setattr(rmod, "MODELS_DIR", paths["models_dir"])
    monkeypatch.setattr(rmod, "APEX_CACHE", paths["apex_dir"])
    monkeypatch.setenv("CBQ_IB_DIR", str(paths["ib_dir"]))
    monkeypatch.setenv("CBQ_ALPACA_DIR", str(paths["alp_dir"]))

    # Overwrite live_0935_bars_20261222.json with:
    # - NVDA: LULD halt at 09:40, resumes 09:45 open=210.0 -> 15:55 close=199.5 (+5.0% short)
    # - SMCI: extended LULD halt (09:35 only, no 09:40/09:45) -> unfilled (0.0 ret_exec)
    # - 20 background pool rows P00..P19 with b1_ret = +0.012 so total pool count = 22 >= 20 (while raw mkt_b1 in JSON was -0.009)
    base_ev = {
        "d": "20261222", "bar_date": "20261222", "prev_feature_date": "20261221",
        "open_1d": 200.0, "prev_c": 186.0, "gap": 0.075, "vol20": 0.02, "dv20": 2e8, "beta60": 1.2,
        "rvol5": 2.8, "cloc5": 0.15, "b1_ret": -0.005, "gap_z": 3.5, "b1_z": -0.25,
        "mkt_b1": -0.009, "rel_b1": 0.0058, "mom_5d": 0.04, "mom_20d": 0.08, "mom_60d": 0.15,
        "pos_20d": 0.90, "tug_5d": 0.2, "fb_sent_20d": 0.1, "earn_pead_score": 0.0,
        "m5_late_early_diff_20d_fill": 0.0, "m5_amihud_20d_fill": 0.0,
        "pre_cnt": 0.0, "pre_qm": 0.0, "pre_qmin": 0.0, "pre_qmax": 0.0, "pre_fbm": 0.0,
        "pre_earn": 0.0, "pre_anal": 0.0, "spy_mom_20d": 0.02, "spy_vol_20d": 0.01,
        "qqq_spy_rel_20d": 0.01, "spx_breadth_50": 0.65, "spx_cs_disp_20d": 0.02,
        "spy_above_sma200": 0.05, "news_ok": True,
    }
    rows_json = [
        {**base_ev, "sym": "NVDA", "is_event_0940": True},
        {**base_ev, "sym": "SMCI", "is_event_0940": True},
    ]
    for i in range(20):
        rows_json.append({
            **base_ev, "sym": f"P{i:02d}", "gap": 0.001, "gap_z": 0.05, "rvol5": 0.9,
            "b1_ret": 0.012, "is_event_0940": False,
        })
    (paths["hub_view"] / "live_0935_bars_20261222.json").write_text(json.dumps(rows_json), encoding="utf-8")

    # Write LULD 5m CSVs for NVDA (missing 09:40, resumes 09:45) and SMCI (only 09:35, halted rest of day)
    pd.DataFrame([
        {"date": "20261222 09:35", "open": 200.0, "high": 201.0, "low": 198.5, "close": 199.0, "volume": 50000.0},
        {"date": "20261222 09:45", "open": 210.0, "high": 211.0, "low": 202.0, "close": 203.0, "volume": 40000.0},
        {"date": "20261222 15:50", "open": 203.0, "high": 203.5, "low": 199.0, "close": 200.0, "volume": 40000.0},
        {"date": "20261222 15:55", "open": 200.0, "high": 200.5, "low": 199.0, "close": 199.5, "volume": 40000.0},
    ]).to_csv(paths["ib_dir"] / "NVDA_5m_raw.csv", index=False)
    pd.DataFrame([
        {"date": "20261222 09:35", "open": 200.0, "high": 201.0, "low": 198.5, "close": 199.0, "volume": 50000.0},
    ]).to_csv(paths["ib_dir"] / "SMCI_5m_raw.csv", index=False)

    # Verify _reconcile_pool_mkt_b1 replaces -0.009 with equal-weight pool mean (~ +0.01045)
    rec_df = rmod._reconcile_pool_mkt_b1(pd.DataFrame(rows_json))
    exp_b1 = float(np.mean([-0.005, -0.005, *([0.012] * 20)]))
    assert pytest.approx(float(rec_df["mkt_b1"].iloc[0]), abs=1e-6) == exp_b1

    arch = rmod.archive_post_close_intraday_signals(
        "2026-12-22",
        cache_dir=paths["hub_view"],
        models_dir=paths["models_dir"],
        apex_cache=paths["apex_dir"],
        ib_dir=paths["ib_dir"],
        alpaca_dir=paths["alp_dir"],
    )
    assert arch["status"] == "ok"
    vg_out = pd.read_parquet(paths["hub_gold"] / "vanguard_intraday_signals.parquet")
    vg_day = vg_out[vg_out["d"] == "20261222"].set_index("sym")
    assert set(vg_day.index) == {"NVDA", "SMCI"}
    assert pytest.approx(float(vg_day.loc["NVDA", "open_0940"]), abs=1e-6) == 210.0
    assert pytest.approx(float(vg_day.loc["NVDA", "ret_exec"]), abs=1e-5) == (1.0 - 199.5 / 210.0)
    assert float(vg_day.loc["SMCI", "ret_exec"]) == 0.0


