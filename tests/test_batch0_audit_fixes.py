"""Comprehensive unit tests for Batch 0 audit fixes (strictly tmp_path sandboxed, zero host cache writes).

Covers:
  1. Zero-dependency US NYSE calendar & early-close half-days (2026/2027/2028) + consumer routing.
  2. Hub-v2 dual-shard cold-precedence deduplication (year=YYYY.parquet + year=YYYY_ytd.parquet),
     dynamic hot-year rollover, and atomic `seal-year` CLI.
  3. Cross-year `backtest_summary.json["windows"]` semantic aliases & dynamic 2027+ walk-forward folds.
  4. Fail-Closed live inference & feature isomorphism (us_centurion, us_supercore, us_apex, star_picker,
     cn_limit_lab C3, small_cap_v2, csi300_v2).
  5. Append-Only anti-backfill guards across CN & US live score ledgers and rolling extensions.
  6. Stage 6 continuous trading calendar forward-open labels (suspension never jumps across fold boundary).
"""

from __future__ import annotations

import importlib.util
import json
from datetime import date, time as dt_time
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_compiled_qlib_imported() -> None:
    """Ensure compiled `.venv` qlib (`rolling*.so`) is loaded before uncompiled worktree `qlib/`."""
    if "qlib.data._libs.rolling" in sys.modules:
        return
    for mod_k in [k for k in list(sys.modules) if k == "qlib" or k.startswith("qlib.")]:
        sys.modules.pop(mod_k, None)
    saved_sp = list(sys.path)
    saved_cwd = os.getcwd()
    try:
        sys.path[:] = [p for p in saved_sp if p not in ("", ".") and Path(p).resolve() != REPO_ROOT.resolve()]
        os.chdir("/tmp")
        import qlib  # noqa: F401
        from qlib.data import D  # noqa: F401
    finally:
        os.chdir(saved_cwd)
        sys.path[:] = saved_sp


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# =============================================================================
# 1. Zero-Dependency NYSE Calendar & Early-Close Half-Days (2026 / 2027 / 2028)
# =============================================================================
def test_us_nyse_calendar_2027_rollover_and_early_close() -> None:
    from us_data_hub.calendar import (
        is_nyse_early_close,
        is_us_trading_day,
        next_us_trading_day,
        nyse_close_time,
        nyse_early_close_days,
        nyse_holidays,
        prev_us_trading_day,
    )

    # 2027-01-01 (Friday) is New Year's Day -> next trading day after 2026-12-31 MUST be 2027-01-04 (Monday)!
    assert date(2027, 1, 1) in nyse_holidays(2027)
    assert is_us_trading_day(date(2027, 1, 1)) is False
    assert next_us_trading_day(date(2026, 12, 31)) == date(2027, 1, 4)
    assert prev_us_trading_day(date(2027, 1, 4)) == date(2026, 12, 31)

    # Core 2027 NYSE holidays: MLK, Presidents, Good Friday, Memorial, Juneteenth(obs), Independence(obs), Labor, Thanksgiving, Christmas(obs)
    h2027 = nyse_holidays(2027)
    for expected_h in (
        date(2027, 1, 1),
        date(2027, 1, 18),
        date(2027, 2, 15),
        date(2027, 3, 26),
        date(2027, 5, 31),
        date(2027, 6, 18),
        date(2027, 7, 5),
        date(2027, 9, 6),
        date(2027, 11, 25),
        date(2027, 12, 24),
    ):
        assert expected_h in h2027, f"Missing 2027 NYSE holiday {expected_h}"

    # Early close half-days: 2026-12-24 (13:00 ET); in 2027: 2027-07-02 & 2027-11-26 (2027-12-24 is full holiday, NOT half-day!)
    assert is_nyse_early_close(date(2026, 12, 24)) is True
    assert nyse_close_time(date(2026, 12, 24)) == dt_time(13, 0)
    assert nyse_close_time(date(2026, 12, 22)) == dt_time(16, 0)
    ec2027 = nyse_early_close_days(2027)
    assert date(2027, 11, 26) in ec2027
    assert date(2027, 12, 24) not in ec2027  # full holiday in 2027 (Christmas observed Fri)

    # Consumer routing parity: us_apex, us_supercore, us_centurion all delegate to us_data_hub.calendar
    from us_apex._refresh_sync import _is_us_trading_day as apex_is_td
    from us_supercore._refresh_common import _next_us_trading_day as sc_next_td

    assert apex_is_td(date(2027, 1, 1)) is False
    assert sc_next_td(date(2026, 12, 31)) == date(2027, 1, 4)

    cent_mod = _load_mod("cent_daily_refresh_cal_test", REPO_ROOT / "us_centurion" / "daily_refresh.py")
    assert cent_mod._is_nyse_early_close(date(2026, 12, 24)) is True
    assert cent_mod._is_us_trading_day(date(2027, 1, 1)) is False


# =============================================================================
# 2. Hub-v2 Dual-Shard Dedup (Cold Wins Overlap + YTD Appends Newer) & seal-year
# =============================================================================
def test_hub_v2_dual_shard_dedup_and_seal_year_cli(tmp_path: Path) -> None:
    from cn_data_hub.v2.cli import main as hub_cli_main
    from cn_data_hub.v2.contract import (
        EQUITY_BAR_SCHEMA,
        default_hot_year,
        read_year_shards_dedup_pandas,
        seal_year_shards,
        write_parquet_zstd_atomic,
    )
    from cn_data_hub.v2.query import HubStore

    hub_root = tmp_path / "hub_v2"
    eq_dir = hub_root / "silver" / "bars_1d" / "equities"
    fg_dir = hub_root / "features" / "fg_price_vol"
    um_dir = hub_root / "features" / "universe_masks"
    for d in (eq_dir, fg_dir, um_dir):
        d.mkdir(parents=True, exist_ok=True)

    def _make_eq(dates: list[str], close_val: float) -> pd.DataFrame:
        rows = []
        for dt_s in dates:
            for code in ("SH600000", "SZ000001"):
                rows.append(
                    {
                        "date": pd.Timestamp(dt_s),
                        "code": code,
                        "board": "main_sh" if code.startswith("SH") else "main_sz",
                        "raw_open": np.float32(close_val),
                        "raw_high": np.float32(close_val),
                        "raw_low": np.float32(close_val),
                        "raw_close": np.float32(close_val),
                        "adj_open": np.float32(close_val),
                        "adj_close": np.float32(close_val),
                        "adj_factor": np.float32(1.0),
                        "vol_shares": np.float32(1e6),
                        "amount_yuan": np.float32(1e7),
                        "turn_pct": np.float32(1.0),
                        "float_shares": np.float32(1e8),
                        "circ_mv": np.float32(1e9),
                        "listed_days": np.int32(500),
                        "is_st": False,
                        "limit_up_open": False,
                        "limit_down_open": False,
                        "limit_up_close": False,
                        "limit_down_close": False,
                        "industry_id": np.int16(1),
                        "exact_pit_fin_risk": False,
                    }
                )
        return pd.DataFrame(rows)

    # Cold shard covers 2026-12-23..2026-12-24 with close=10.0; YTD overlaps those dates (999.0) AND adds 2026-12-25 (11.5)
    cold_eq = _make_eq(["2026-12-23", "2026-12-24"], 10.0)
    ytd_eq = pd.concat(
        [_make_eq(["2026-12-23", "2026-12-24"], 999.0), _make_eq(["2026-12-25"], 11.5)],
        ignore_index=True,
    )
    write_parquet_zstd_atomic(cold_eq, eq_dir / "year=2026.parquet", schema=EQUITY_BAR_SCHEMA)
    write_parquet_zstd_atomic(ytd_eq, eq_dir / "year=2026_ytd.parquet", schema=EQUITY_BAR_SCHEMA)

    # Same overlapping dual shards for fg_price_vol & universe_masks
    cold_fg = pd.DataFrame(
        {"date": pd.to_datetime(["2026-12-23", "2026-12-24"]), "code": ["SH600000", "SH600000"], "roc_5": np.float32([0.01, 0.02])}
    )
    ytd_fg = pd.DataFrame(
        {"date": pd.to_datetime(["2026-12-23", "2026-12-24", "2026-12-25"]), "code": ["SH600000"] * 3, "roc_5": np.float32([9.9, 9.9, 0.03])}
    )
    write_parquet_zstd_atomic(cold_fg, fg_dir / "year=2026.parquet")
    write_parquet_zstd_atomic(ytd_fg, fg_dir / "year=2026_ytd.parquet")

    cold_um = pd.DataFrame(
        {"date": pd.to_datetime(["2026-12-23", "2026-12-24"]), "code": ["SH600000", "SH600000"], "board_id": np.int8([0, 0]), "elig_safe": [True, True]}
    )
    ytd_um = pd.DataFrame(
        {"date": pd.to_datetime(["2026-12-23", "2026-12-24", "2026-12-25"]), "code": ["SH600000"] * 3, "board_id": np.int8([0, 0, 0]), "elig_safe": [False, False, True]}
    )
    write_parquet_zstd_atomic(cold_um, um_dir / "year=2026.parquet")
    write_parquet_zstd_atomic(ytd_um, um_dir / "year=2026_ytd.parquet")

    store = HubStore(hub_root)
    bars = store.load_bars("equities", columns=["raw_close"])
    assert isinstance(bars, pd.DataFrame)
    assert len(bars) == 6  # 3 dates x 2 stocks, ZERO duplicates!
    assert bars.duplicated(subset=["date", "code"]).sum() == 0
    assert (bars.loc[bars["date"] <= pd.Timestamp("2026-12-24"), "raw_close"] == 10.0).all()
    assert (bars.loc[bars["date"] == pd.Timestamp("2026-12-25"), "raw_close"] == 11.5).all()

    feats = store.load_features(groups=["price_vol"], columns=["roc_5"])
    assert isinstance(feats, pd.DataFrame)
    assert len(feats) == 3
    np.testing.assert_allclose(feats["roc_5"].to_numpy(), [0.01, 0.02, 0.03], atol=1e-6)

    um = store.load_universe_masks(columns=["elig_safe"])
    assert isinstance(um, pd.DataFrame)
    assert len(um) == 3 and um["elig_safe"].all()

    direct_df = read_year_shards_dedup_pandas(eq_dir, columns=["date", "code", "raw_close"])
    assert len(direct_df) == 6

    # Atomic seal-year merges dual shards & deletes _ytd, rolling default_hot_year to 2027
    rc = hub_cli_main(["--hub-root", str(hub_root), "seal-year", "--year", "2026", "--json"])
    assert rc == 0
    assert (eq_dir / "year=2026.parquet").is_file()
    assert not (eq_dir / "year=2026_ytd.parquet").exists()
    assert not (fg_dir / "year=2026_ytd.parquet").exists()
    assert not (um_dir / "year=2026_ytd.parquet").exists()
    assert default_hot_year(hub_root) == 2027
    # Re-reading after seal returns identical 6 deduplicated rows
    bars_after = store.load_bars("equities", columns=["raw_close"])
    assert len(bars_after) == 6
    # Calling seal_year_shards again is idempotent
    res2 = seal_year_shards(hub_root, year=2026, update_manifest=False)
    assert res2["ok"] is True and res2["sealed_count"] == 0 and res2["merged_count"] == 0


# =============================================================================
# 3. Cross-Year Window Aliases & Dynamic 2027+ Walk-Forward Folds
# =============================================================================
def test_summary_window_resolver_and_dynamic_2027_folds() -> None:
    from cn_limit_lab._live_signals_common import resolve_summary_window

    # Semantic alias takes precedence
    s_new = {
        "default_window": "2020-2027",
        "default_oos_window": "2023-2027",
        "windows": {
            "2020-2027": {"end_date": "2027-03-15"},
            "2023-2027": {"end_date": "2027-03-15"},
            "full_from_2020": {"end_date": "2027-03-15"},
            "oos_from_2023": {"end_date": "2027-03-15"},
        },
    }
    k_oos, w_oos = resolve_summary_window(s_new, prefer="oos")
    k_full, w_full = resolve_summary_window(s_new, prefer="full")
    assert k_oos == "oos_from_2023" and w_oos["end_date"] == "2027-03-15"
    assert k_full == "full_from_2020" and w_full["end_date"] == "2027-03-15"

    # Legacy regex matching picks newest 2023-YYYY / 2020-YYYY even without semantic aliases
    s_legacy = {"windows": {"2023-2026": {"tag": "old"}, "2023-2027": {"tag": "new"}, "2020-2027": {"tag": "full"}}}
    k_leg, w_leg = resolve_summary_window(s_legacy, prefer="oos")
    assert k_leg == "2023-2027" and w_leg["tag"] == "new"

    # Dynamic 2027+ folds preserve pre-2027 boundaries verbatim and append 2027H1 / 2027H2
    cal_cn = pd.bdate_range("2015-01-05", "2027-11-30")
    s6_mod = _load_mod("stage6_trainer_f27", REPO_ROOT / "cn_limit_lab" / "stage6" / "colab_trainer.py")
    s6_folds_26 = s6_mod.build_cn_stage6_14_folds(cal_cn[cal_cn <= "2026-12-31"], label_horizon_td=10, min_purge_td=14)
    s6_folds_27 = s6_mod.build_cn_stage6_14_folds(cal_cn, label_horizon_td=10, min_purge_td=14)
    assert len(s6_folds_26) == 14
    assert len(s6_folds_27) == 16
    assert [f["name"] for f in s6_folds_27[:14]] == [f["name"] for f in s6_folds_26]
    assert [f["name"] for f in s6_folds_27[14:]] == ["2027H1", "2027H2"]
    assert s6_folds_27[0]["train_end"] == s6_folds_26[0]["train_end"]

    # US Centurion & Vanguard dynamic 2027 folds
    c02_mod = _load_mod("cent_02_f27", REPO_ROOT / "us_centurion" / "02_train_centurion_colab.py")
    c_folds_27 = c02_mod.build_dynamic_centurion_folds("20270915")
    assert c_folds_27[:18] == c02_mod.FOLDS
    assert len(c_folds_27) == 20 and c_folds_27[18][2] == "20270101" and c_folds_27[19][2] == "20270701"

    v04_mod = _load_mod("vanguard_04_f27", REPO_ROOT / "us_centurion" / "04_build_and_train_vanguard.py")
    us_cal_27 = [d.strftime("%Y%m%d") for d in pd.bdate_range("2017-01-03", "2027-09-15")]
    v_folds_27 = v04_mod.build_vanguard_walkforward_folds(us_cal_27)
    assert len(v_folds_27) == 20 and v_folds_27[-2][1] == "20270101" and v_folds_27[-1][1] == "20270701"

    # small_cap_v2 & csi300_v2 & daily_picker dynamic 2027 folds
    sc2_mod = _load_mod("sc2_gbdt_f27", REPO_ROOT / "small_cap_v2" / "train_gbdt.py")
    sc2_folds_27 = sc2_mod.build_strict_14_folds(cal_cn[cal_cn >= "2019-01-02"])
    assert [f.name for f in sc2_folds_27[-2:]] == ["2027H1", "2027H2"]

    _ensure_compiled_qlib_imported()
    dp_mod = _load_mod("dp_bt_roll_f27", REPO_ROOT / "daily_picker" / "backtest_rolling.py")
    dp_folds_27 = dp_mod.build_dynamic_rolling_folds(end_date="2027-09-30")
    assert dp_folds_27[:14] == dp_mod.ROLLING_FOLDS_2020_2026
    assert [f.name for f in dp_folds_27[14:]] == ["2027H1", "2027H2"]


# =============================================================================
# 4. Fail-Closed Live Inference & Feature Isomorphism + us_apex Disarm
# =============================================================================
def test_us_centurion_exact_zero_ml_rule_and_5seed_fail_closed(tmp_path: Path) -> None:
    from us_centurion._post_close_helpers import (
        ZERO_ML_RULE_COLS,
        attach_authentic_h40_h10_5s,
        compute_exact_zero_ml_rule,
    )

    df_ok = pd.DataFrame(
        {
            "date_dt": pd.to_datetime(["2026-12-22"] * 3),
            "symbol": ["AAPL", "NVDA", "MSFT"],
            "m5_amihud_20d_fill": [0.1, 0.2, 0.3],
            "idio_mom_120d": [0.05, 0.20, 0.10],
            "fip_cont_60d": [0.2, 0.8, 0.5],
            "fb_sent_20d": [0.1, 0.4, 0.2],
            "anal_fb_60d": [0.0, 0.5, 0.2],
        }
    )
    z = compute_exact_zero_ml_rule(df_ok, date_col="date_dt")
    # Exact 5-factor formula: (1 - rk_amihud) + rk_idio + rk_fip + 0.5 * rk_anal + 0.5 * rk_fb
    # NVDA has rk_amihud=2/3, rk_idio=1, rk_fip=1, rk_anal=1, rk_fb=1 -> (1/3) + 1 + 1 + 0.5 + 0.5 = 10/3
    assert pytest.approx(float(z.iloc[1]), abs=1e-5) == (1.0 / 3.0 + 3.0)
    assert float(z.iloc[1]) > float(z.iloc[2]) > float(z.iloc[0])

    # Missing any factor MUST fail closed (never fake 2-factor formula!)
    for drop_col in ZERO_ML_RULE_COLS:
        with pytest.raises(RuntimeError, match="fail-closed"):
            compute_exact_zero_ml_rule(df_ok.drop(columns=[drop_col]), date_col="date_dt")

    # Single-seed pred_master_gate without 5-seed columns/checkpoints MUST fail closed!
    df_single = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-12-22"]),
            "date_dt": pd.to_datetime(["2026-12-22"]),
            "symbol": ["NVDA"],
            "pred_master_gate": [0.05],
        }
    )
    with pytest.raises(RuntimeError, match="拒绝用单种子 pred_master_gate 冒充"):
        attach_authentic_h40_h10_5s(
            df_single,
            mg_df=df_single,
            panel_full=df_single,
            apex_cache=tmp_path,
            models_dir=tmp_path,
        )


def test_us_supercore_stage5_trend_features_and_stale_pdyn_fail_closed(tmp_path: Path) -> None:
    from us_supercore._refresh_common import SuperCoreRefreshError
    from us_supercore._refresh_stage5 import infer_stage5_oos_dates
    from us_supercore.fundamental_demand import compute_trend_conditioned_features

    # 1. Verify compute_trend_conditioned_features reverses cond_log_dv_20d on blowoff stocks
    panel_df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-12-22", "2026-12-22", "2026-12-22"]),
            "symbol": ["AAPL", "MSFT", "MEME"],
            "log_dv_20d": [21.0, 19.0, 22.0],
            "mom_252_21": [0.25, 0.15, 1.20],
            "idio_mom_120d": [0.20, 0.10, -0.30],
            "high_252_ratio": [0.95, 0.90, 0.55],
        }
    )
    tc = compute_trend_conditioned_features(panel_df)
    assert "cond_log_dv_20d" in tc.columns and "blowoff_ext_pen" in tc.columns
    # Healthy AAPL (idio120 >= 0) keeps positive cond_log_dv_20d; blowoff MEME (highest log_dv) flips negative!
    assert float(tc.loc[0, "cond_log_dv_20d"]) > 0.0
    assert float(tc.loc[2, "cond_log_dv_20d"]) < 0.0
    assert float(tc.loc[2, "blowoff_ext_pen"]) > 0.0 and float(tc.loc[0, "blowoff_ext_pen"]) == 0.0

    # 2. Verify infer_stage5_oos_dates blocks in-sample dates <= fold18 train_end
    with pytest.raises(SuperCoreRefreshError, match="in-sample"):
        infer_stage5_oos_dates(
            ["2026-06-15"],
            checkpoints_dir=tmp_path,
            stage5_root=tmp_path,
            supercore_cache_dir=tmp_path,
            apex_cache_dir=tmp_path,
        )


def test_us_apex_180_day_auto_retrain_bomb_disarmed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    apex_mod = _load_mod("us_apex_daily_refresh_test", REPO_ROOT / "us_apex" / "daily_refresh.py")
    models_dir = tmp_path / "models"
    cache_dir = tmp_path / "cache"
    models_dir.mkdir()
    cache_dir.mkdir()
    for fn in (
        "lgb_mono.txt", "cat_mono.cbm", "master_gate.pt", "model_meta.json",
        "lgb_h40.txt", "cat_h40.cbm", "lgb_h10.txt", "cat_h10.cbm",
    ):
        (models_dir / fn).write_text("{}", encoding="utf-8")
    for fn in ("pred_monotone_trees.parquet", "pred_master_gate.parquet"):
        (cache_dir / fn).write_text("x", encoding="utf-8")
    (models_dir / "model_meta.json").write_text(
        json.dumps({"trained_at": "2025-01-01", "train_end": "2024-12-31"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(apex_mod, "MODELS_DIR", models_dir)
    monkeypatch.setattr(apex_mod, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(apex_mod, "LOCK_FILE", tmp_path / "apex.lock")
    monkeypatch.setattr(apex_mod, "_write_lock_meta", lambda *a, **kw: None)
    monkeypatch.setattr(apex_mod, "_missing_model_artifacts", lambda: [])
    monkeypatch.setattr(apex_mod, "_models_need_retrain", lambda force: True)
    monkeypatch.setattr(apex_mod, "_sync_recent_news", lambda *a, **kw: None)
    monkeypatch.setattr(apex_mod, "_sync_recent_daily_bars", lambda *a, **kw: None)
    monkeypatch.setattr(apex_mod, "_run_opt_iv_infer_safe", lambda *a, **kw: None)

    ran_scripts: list[str] = []

    def _fake_run_py(_py: Any, script: Path, args: Any = None) -> None:
        ran_scripts.append(script.name)
        if script.name in ("04_train_monotone_qlib.py", "05_train_master_gate_gpu.py"):
            raise AssertionError("Local 18-fold retrain MUST NOT auto-trigger on >180d stale weights!")

    infer_called = {"v": False}

    def _fake_infer(*a: Any, **kw: Any) -> None:
        infer_called["v"] = True

    monkeypatch.setattr(apex_mod, "_run_py", _fake_run_py)
    monkeypatch.setattr(apex_mod, "_incremental_infer", _fake_infer)
    monkeypatch.setattr(sys, "argv", ["daily_refresh.py", "--skip-news-fetch", "--skip-daily-fetch", "--expected-date", "2026-12-22"])

    apex_mod.main()
    assert infer_called["v"] is True
    assert "04_train_monotone_qlib.py" not in ran_scripts
    assert "05_train_master_gate_gpu.py" not in ran_scripts
    err_out = capsys.readouterr().err
    assert "retrain_recommended=True" in err_out


def test_star_c3_d20_fail_closed_and_degraded_and_tr5d_skip(tmp_path: Path) -> None:
    from cn_limit_lab._live_signals_macro_star import _fill_star_oof_missing_dates, _persist_live_star_c3_preds

    cal = pd.DatetimeIndex(["2026-12-21", "2026-12-22"])
    cols = ["SH688001", "SH688002"]
    oof_plus = pd.DataFrame([[0.1, 0.2], [0.3, 0.4]], index=cal, columns=cols, dtype="float32")
    oof_pure = pd.DataFrame([[0.2, 0.1], [0.4, 0.3]], index=cal, columns=cols, dtype="float32")
    oof_d20 = pd.DataFrame([[0.5, 0.6], [np.nan, np.nan]], index=cal, columns=cols, dtype="float32")
    mom60 = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], index=cal, columns=cols, dtype="float32")

    # 1. Strict Fail-Closed raises FileNotFoundError when live_d20 is absent
    with pytest.raises(FileNotFoundError, match="lgb_dual20_plus_20d"):
        _fill_star_oof_missing_dates(
            cal, cols, oof_plus.copy(), oof_pure.copy(), oof_d20.copy(), mom60,
            lambda dts, cs: (oof_plus.loc[dts, cs], oof_pure.loc[dts, cs], None),
            allow_d20_mom60_fallback=False,
        )

    # 2. Explicit degraded fallback stamps diag_out["degraded"] = True (never silent!)
    diag: dict[str, Any] = {}
    _fill_star_oof_missing_dates(
        cal, cols, oof_plus.copy(), oof_pure.copy(), oof_d20.copy(), mom60,
        lambda dts, cs: (oof_plus.loc[dts, cs], oof_pure.loc[dts, cs], None),
        allow_d20_mom60_fallback=True,
        diag_out=diag,
    )
    assert diag.get("degraded") is True
    assert any("lgb_dual20_plus_20d" in r for r in diag.get("degraded_reasons", []))

    # 3. Anti-backfill guard blocks scoring dates < first_valid_live_score_date
    with pytest.raises(ValueError, match="Anti-backfill"):
        _fill_star_oof_missing_dates(
            cal, cols, oof_plus.copy(), oof_pure.copy(), oof_d20.copy(), mom60,
            lambda dts, cs: (oof_plus.loc[dts, cs], oof_pure.loc[dts, cs], None),
            first_valid_live_score_date=pd.Timestamp("2026-12-25"),
        )

    # 4. Append-Only STAR C3 live ledger preserves frozen values
    df1 = pd.DataFrame([{"date": pd.Timestamp("2026-12-22"), "code": "SH688001", "star_plus_5d": 0.42, "dual20_pure_5d": 0.11, "dual20_plus_20d": 0.77}])
    p_c3 = _persist_live_star_c3_preds(df1, hub_root=tmp_path)
    assert p_c3 is not None
    df2 = pd.DataFrame([{"date": pd.Timestamp("2026-12-22"), "code": "SH688001", "star_plus_5d": 9.99, "dual20_pure_5d": 9.99, "dual20_plus_20d": 9.99}])
    _persist_live_star_c3_preds(df2, hub_root=tmp_path, allow_overwrite=False)
    got = pd.read_parquet(p_c3)
    assert float(got.loc[0, "star_plus_5d"]) == pytest.approx(0.42)
    assert float(got.loc[0, "dual20_plus_20d"]) == pytest.approx(0.77)

    # 5. star_recommend.predict_tr_5d_range refuses stale tr_5d.pkl when tr_5d_skipped_on_colab=True
    _ensure_compiled_qlib_imported()
    sr_mod = _load_mod("star_rec_tr_guard", REPO_ROOT / "star_picker" / "star_recommend.py")
    (tmp_path / "tr_5d.pkl").write_bytes(b"stale")
    assert sr_mod.predict_tr_5d_range(tmp_path, {"tr_5d_skipped_on_colab": True, "models": {}}, "2026-12-22", "2026-12-22") is None


def test_small_cap_v2_append_only_live_signals_and_csi300_v3_fail_closed_missing_v1(tmp_path: Path) -> None:
    sc2_ev = _load_mod("sc2_ev_ao", REPO_ROOT / "small_cap_v2" / "export_v2_live.py")
    v2_cache = tmp_path / "v2_cache"
    v2_cache.mkdir()

    def _row(dt_s: str, val: float) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "date": pd.Timestamp(dt_s),
                    "code": "SZ000001",
                    **{m: np.float32(val) for m in sc2_ev.CLEAN_BASE_MODELS},
                    "gbdt_clean_open": np.float32(val),
                    "gbdt_clean_szneut": np.float32(val),
                    "source": "live_fold",
                }
            ]
        )

    p = sc2_ev._upsert_live_signal_rows(v2_cache, _row("2026-12-22", 1.11))
    sc2_ev._upsert_live_signal_rows(v2_cache, _row("2026-12-22", 9.99))  # default allow_overwrite_live=False -> MUST freeze 1.11
    got = pd.read_parquet(p)
    assert len(got) == 1 and float(got.loc[0, "gbdt_clean_open"]) == pytest.approx(1.11)

    # CSI300 daily_picker anti-backfill hard guard blocks in-sample extension (ts < valid_end + purge)
    dp_rec = _load_mod("dp_rec_ao", REPO_ROOT / "daily_picker" / "csi300_recommend.py")
    qdir = tmp_path / "qlib_csi300"
    (qdir / "calendars").mkdir(parents=True)
    (qdir / "calendars" / "day.txt").write_text("2026-12-15\n2026-12-16\n2026-12-17\n", encoding="utf-8")
    rdir = tmp_path / "rolling"
    rdir.mkdir()
    idx_old = pd.MultiIndex.from_tuples([(pd.Timestamp("2026-12-15"), "SH600000")], names=["datetime", "instrument"])
    pd.DataFrame({"score": [0.1]}, index=idx_old).to_pickle(rdir / "pred_lightgbm.pkl")
    with pytest.raises(ValueError, match="Anti-backfill hard guard"):
        dp_rec.extend_csi300_rolling_preds(
            qdir,
            models_root=tmp_path,
            rolling_dirs=[rdir],
            model_meta={"valid_end": "2026-12-16", "first_valid_live_score_date": "2026-12-25"},
        )

    # US Centurion _merge_idempotent_parquet defaults to keep="first" (Append-Only)
    cent_mod = _load_mod("cent_ao_test", REPO_ROOT / "us_centurion" / "daily_refresh.py")
    p_cent = tmp_path / "cent.parquet"
    old_c = pd.DataFrame({"d": ["20261222"], "sym": ["NVDA"], "val": np.float32([1.23])})
    new_c = pd.DataFrame({"d": ["20261222", "20261223"], "sym": ["NVDA", "NVDA"], "val": np.float32([9.99, 2.34])})
    merged_c, _ = cent_mod._merge_idempotent_parquet(old_c, new_c, p_cent, key_cols=["d", "sym"], sort_cols=["d", "sym"])
    assert len(merged_c) == 2
    assert float(merged_c.loc[merged_c["d"] == "20261222", "val"].iloc[0]) == pytest.approx(1.23)


# =============================================================================
# 5. Stage 6 Continuous Trading Calendar Forward Open Labels (Suspension Guard)
# =============================================================================
def test_stage6_forward_open_labels_do_not_jump_across_long_suspension() -> None:
    s6_mod = _load_mod("stage6_lbl_test", REPO_ROOT / "cn_limit_lab" / "stage6" / "colab_trainer.py")

    cal = pd.bdate_range("2022-12-01", periods=30)
    rows: list[dict[str, Any]] = []
    for i, dt in enumerate(cal):
        # Stock A trades continuously every day (linear open 10 + 0.1*i)
        rows.append(
            {
                "date": dt,
                "code": "SH600001",
                "adj_open": 10.0 + 0.1 * i,
                "raw_close": 10.0 + 0.1 * i,
                "amount_yuan": 1e8,
                "listed_days": 500,
                "is_st": False,
                "exact_pit_fin_risk": False,
            }
        )
        # Stock B trades on days 0..4, is SUSPENDED on days 5..24 (either omitted or amount_yuan=0), resumes day 25..29 at 50.0!
        if i <= 4 or i >= 25:
            rows.append(
                {
                    "date": dt,
                    "code": "SZ000002",
                    "adj_open": 10.0 if i <= 4 else 50.0,
                    "raw_close": 10.0 if i <= 4 else 50.0,
                    "amount_yuan": 1e8,
                    "listed_days": 500,
                    "is_st": False,
                    "exact_pit_fin_risk": False,
                }
            )
        elif i == 10:
            # Also include a zero-volume suspended placeholder row with stale adj_open
            rows.append(
                {
                    "date": dt,
                    "code": "SZ000002",
                    "adj_open": 10.0,
                    "raw_close": 10.0,
                    "amount_yuan": 0.0,
                    "listed_days": 500,
                    "is_st": False,
                    "exact_pit_fin_risk": False,
                }
            )

    eq = pd.DataFrame(rows)
    out = s6_mod.compute_forward_open_labels_from_bars(eq)

    # Stock A on day 0: y_5d_open = open[6]/open[1] - 1 = 10.6 / 10.1 - 1, exit_dt_5d == cal[6]
    row_a0 = out[(out["code"] == "SH600001") & (out["date"] == cal[0])].iloc[0]
    assert float(row_a0["y_5d_open"]) == pytest.approx(10.6 / 10.1 - 1.0, abs=1e-6)
    assert pd.Timestamp(row_a0["exit_dt_5d"]) == cal[6]

    # Stock B on day 3 (cal[4] is traded, cal[5..24] suspended, cal[25] resumes at 50.0):
    # Legacy groupby.shift(-6) would have jumped over 20 suspended days and leaked 50.0/10.0 - 1 = +400%!
    # Continuous calendar pivot MUST yield NaN for y_5d_open & y_10d_open and NaT for exit_dt_5d!
    row_b3 = out[(out["code"] == "SZ000002") & (out["date"] == cal[3])].iloc[0]
    assert pd.isna(row_b3["y_5d_open"])
    assert pd.isna(row_b3["y_10d_open"])
    assert pd.isna(row_b3["exit_dt_5d"])
