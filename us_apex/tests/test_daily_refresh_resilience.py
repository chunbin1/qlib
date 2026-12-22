"""Offline resilience tests for US Apex daily_refresh: fast CSV tail scan, IB 326/staleness guardrails, lock coordination, and symlink-safe atomic writes."""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import pandas as pd
import pytest


def _load_daily_refresh_mod():
    script = Path(__file__).resolve().parent.parent / "daily_refresh.py"
    spec = importlib.util.spec_from_file_location("us_apex_daily_refresh_test", str(script))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fast_last_ymd_and_adaptive_incremental_duration(tmp_path: Path) -> None:
    dr = _load_daily_refresh_mod()
    assert dr.LOCK_WAIT_TIMEOUT_SEC >= 1200

    csv_p = tmp_path / "AAPL_1d_20y.csv"
    lines = ["date,open,high,low,close,volume"] + [
        f"202601{d:02d},100,101,99,100.5,10000" for d in range(1, 25)
    ]
    lines.append("20261215,240.0,242.0,239.5,241.25,5500000\n")
    csv_p.write_text("\n".join(lines), encoding="utf-8")
    assert dr._fast_last_ymd(csv_p) == "20261215"

    header_only = tmp_path / "EMPTY_1d_10y.csv"
    header_only.write_text("date,open,high,low,close,volume\n", encoding="utf-8")
    assert dr._fast_last_ymd(header_only) == ""
    assert dr._fast_last_ymd(tmp_path / "MISSING.csv") == ""

    assert dr._incremental_ib_duration("", "20261216", 20) == "20 Y"
    assert dr._incremental_ib_duration("20261215", "20261216", 20) == "14 D"
    assert dr._incremental_ib_duration("20261211", "20261214", 20) == "14 D"
    assert dr._incremental_ib_duration("20261120", "20261216", 20) == "33 D"
    assert dr._incremental_ib_duration("20260915", "20261216", 20) == "4 M"
    assert dr._incremental_ib_duration("20240101", "20261216", 20) == "20 Y"


def test_ib_326_collision_and_mass_staleness_blocked_while_minor_halts_tolerated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dr = _load_daily_refresh_mod()

    # 1. Simulate 2026-12-17 05:36:40 accident: SPY + A..Q fresh at 20261216, RCL hits IB 326 leaving 125 stocks stale
    summary_326 = {
        "expected_ymd": "20261216",
        "active_total": 527,
        "stitched_20y": 0,
        "stale_before_ib": 125,
        "ib_updated": 0,
        "ib_failed": 1,
        "deferred_by_spy": False,
        "ib_abort_code": 326,
        "ib_abort_error": "下载历史数据要连 IB Gateway，但连不上：连不上 127.0.0.1:4002：326 客户号码已被使用",
        "stale_after_ib": 125,
        "stale_sample": ["RCL", "REGN", "SHOP", "SNDK", "TSLA", "V"],
        "stale_macro_etfs": [],
    }
    with pytest.raises(dr.StaleSignalError, match="326|client_id") as exc_326:
        dr._validate_daily_bars_sync_summary(summary_326)
    assert exc_326.value.transient_ib is True

    # Even if only 1 stock remained stale when IB 326 happened, failed connectivity = UNKNOWN -> must block
    summary_326_one = {**summary_326, "stale_before_ib": 1, "stale_after_ib": 1, "stale_sample": ["ZTS"]}
    with pytest.raises(dr.StaleSignalError, match="未知"):
        dr._validate_daily_bars_sync_summary(summary_326_one)

    # 2. Core macro hedge ETF lagging -> zero tolerance
    summary_etf_lag = {
        "expected_ymd": "20261216",
        "active_total": 527,
        "stitched_20y": 526,
        "stale_before_ib": 1,
        "ib_updated": 0,
        "ib_failed": 1,
        "deferred_by_spy": False,
        "ib_abort_code": None,
        "ib_abort_error": None,
        "stale_after_ib": 1,
        "stale_sample": ["IWM"],
        "stale_macro_etfs": ["IWM"],
    }
    with pytest.raises(dr.StaleSignalError, match="IWM"):
        dr._validate_daily_bars_sync_summary(summary_etf_lag)

    # 3. 2 genuinely halted/delisted individual stocks out of 527 (<= min(10, floor(527*0.02)=10)) -> tolerated
    summary_minor_halt = {
        "expected_ymd": "20261216",
        "active_total": 527,
        "stitched_20y": 0,
        "stale_before_ib": 527,
        "ib_updated": 525,
        "ib_failed": 2,
        "deferred_by_spy": False,
        "ib_abort_code": None,
        "ib_abort_error": None,
        "stale_after_ib": 2,
        "stale_sample": ["HALT1", "HALT2"],
        "stale_macro_etfs": [],
    }
    dr._validate_daily_bars_sync_summary(summary_minor_halt)

    # 4. 25 stale individual stocks without connection error (> 10 allowed) -> blocked
    summary_mass_stale = {
        **summary_minor_halt,
        "ib_updated": 502,
        "ib_failed": 25,
        "stale_after_ib": 25,
    }
    with pytest.raises(dr.StaleSignalError, match="过多活跃标的滞后"):
        dr._validate_daily_bars_sync_summary(summary_mass_stale)


def test_verify_signal_freshness_catches_cross_sectional_coverage_collapse(tmp_path: Path) -> None:
    dr = _load_daily_refresh_mod()
    cache = tmp_path / "apex_cache"
    cache.mkdir()

    prior_dates = ["2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15"]
    rows = [
        {"date": pd.Timestamp(d), "symbol": f"S{i:03d}", "pred_lgb_mono": 0.1}
        for d in prior_dates
        for i in range(514)
    ]
    # Corrupted 2026-12-16 day with only 397 symbols (117 R..Z symbols missing!)
    rows_corrupt = rows + [
        {"date": pd.Timestamp("2026-12-16"), "symbol": f"S{i:03d}", "pred_lgb_mono": 0.1}
        for i in range(397)
    ]
    pd.DataFrame(rows_corrupt).to_parquet(cache / "pred_monotone_trees.parquet", index=False)
    pd.DataFrame({"date": [pd.Timestamp("2026-12-16")], "symbol": ["S000"]}).to_parquet(
        cache / "us_apex_panel.parquet", index=False
    )
    pd.DataFrame({"date": [pd.Timestamp("2026-12-16")], "symbol": ["S000"]}).to_parquet(
        cache / "pred_master_gate.parquet", index=False
    )

    with pytest.raises(dr.StaleSignalError, match="截面覆盖率异常塌陷.*397"):
        dr._verify_signal_freshness(cache_dir=cache, expected_date="2026-12-16")

    # Healthy 2026-12-16 day with 512 symbols (normal 2-stock index turnover) passes
    rows_healthy = rows + [
        {"date": pd.Timestamp("2026-12-16"), "symbol": f"S{i:03d}", "pred_lgb_mono": 0.1}
        for i in range(512)
    ]
    pd.DataFrame(rows_healthy).to_parquet(cache / "pred_monotone_trees.parquet", index=False)
    latest_d, exp_d = dr._verify_signal_freshness(cache_dir=cache, expected_date="2026-12-16")
    assert latest_d == "2026-12-16" and exp_d == "2026-12-16"


def test_peer_transient_failure_cooldown_and_symlink_safe_atomic_parquet(tmp_path: Path) -> None:
    dr = _load_daily_refresh_mod()
    now = time.time()

    meta_recent_326 = {
        "pid": 12345,
        "state": "error",
        "transient_ib_error": True,
        "expected_date": "2026-12-16",
        "reason": "IB 326 client_id in use",
        "ts": now - 5.0,
    }
    defer, why = dr._should_defer_after_peer_failure(
        meta_recent_326, expected_date="2026-12-16", now_ts=now, cooldown_sec=45
    )
    assert defer is True and "12345" in why

    # Expired cooldown -> allow retry
    defer_old, _ = dr._should_defer_after_peer_failure(
        meta_recent_326, expected_date="2026-12-16", now_ts=now + 60.0, cooldown_sec=45
    )
    assert defer_old is False

    # Different expected_date -> allow run
    defer_other_day, _ = dr._should_defer_after_peer_failure(
        meta_recent_326, expected_date="2026-12-17", now_ts=now, cooldown_sec=45
    )
    assert defer_other_day is False

    # Symlink-safe _atomic_to_parquet preserves symlink in Hub views
    gold_dir = tmp_path / "gold"
    view_dir = tmp_path / "view"
    gold_dir.mkdir()
    view_dir.mkdir()
    real_file = gold_dir / "pred_monotone_trees.parquet"
    pd.DataFrame({"date": ["2026-12-15"], "symbol": ["AAPL"]}).to_parquet(real_file, index=False)
    link_file = view_dir / "pred_monotone_trees.parquet"
    link_file.symlink_to(real_file)

    dr._atomic_to_parquet(pd.DataFrame({"date": ["2026-12-16"], "symbol": ["NVDA"]}), link_file)
    assert link_file.is_symlink()
    assert link_file.resolve() == real_file.resolve()
    out_df = pd.read_parquet(real_file)
    assert list(out_df["symbol"]) == ["NVDA"]


def test_classify_ib_abort_error_catches_hmds_response_timeout() -> None:
    dr = _load_daily_refresh_mod()

    is_abort, code = dr._classify_ib_abort_error(
        RuntimeError("IB 取 AAPL 日线失败：No response received for historical_data_10000002 within 90 seconds")
    )
    assert is_abort is True
    assert code == 504

    is_abort_to, code_to = dr._classify_ib_abort_error(TimeoutError("historical_data request timed out"))
    assert is_abort_to is True
    assert code_to == 504

    is_abort_not_found, _ = dr._classify_ib_abort_error(RuntimeError("IB 取 XYZ 日线失败：找不到合约"))
    assert is_abort_not_found is False
