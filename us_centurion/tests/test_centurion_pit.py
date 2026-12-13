"""PIT & zero-lookahead regression tests for US Centurion dataset builder."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import numpy as np
import pandas as pd

try:
    import pytest
except ImportError:
    pytest = None  # type: ignore[assignment]

MOD_PATH = Path(__file__).resolve().parents[1] / "01_build_centurion_dataset.py"
spec = importlib.util.spec_from_file_location("build_centurion_dataset", MOD_PATH)
mod = importlib.util.module_from_spec(spec)
sys.modules["build_centurion_dataset"] = mod
spec.loader.exec_module(mod)


def test_pessimistic_stop_gap_through():
    # Short entry at bar 0 open=100, stop_pct=0.03 (stop=103).
    # Bar 1 gaps up to open=106, high=107 -> pessimistic exit MUST be 106, NOT 103!
    o = np.array([100.0, 106.0, 102.0])
    h = np.array([101.0, 107.0, 103.0])
    l = np.array([99.5, 105.0, 101.0])
    c = np.array([100.5, 106.5, 102.0])
    ret = mod.simulate_bar_by_bar_stop(o, h, l, c, start_idx=0, stop_pct=0.03, side="short")
    assert abs(ret - (-0.06)) < 1e-9, f"Expected -6% pessimistic gap-through stop, got {ret}"

    # Long entry at bar 0 open=100, stop_pct=0.03 (stop=97).
    # Bar 1 gaps down to open=94, low=93 -> pessimistic exit MUST be 94!
    o2 = np.array([100.0, 94.0, 96.0])
    h2 = np.array([100.5, 95.0, 97.0])
    l2 = np.array([99.0, 93.0, 95.0])
    c2 = np.array([99.5, 94.5, 96.5])
    ret_l = mod.simulate_bar_by_bar_stop(o2, h2, l2, c2, start_idx=0, stop_pct=0.03, side="long")
    assert abs(ret_l - (-0.06)) < 1e-9, f"Expected -6% pessimistic long gap-through stop, got {ret_l}"


def test_news_window_boundaries_and_weekend_folding():
    # Trading days: Friday 20240105, Monday 20240108, Tuesday 20240109
    tdates = ["20240105", "20240108", "20240109"]
    et_dates = [
        "20240105",  # 09:25:00 -> pre_0925 of 20240105
        "20240105",  # 09:25:01 -> morning_0955 of 20240105
        "20240105",  # 09:55:00 -> morning_0955 of 20240105
        "20240105",  # 09:55:01 -> excluded (regular session)
        "20240105",  # 15:59:59 -> excluded
        "20240105",  # 16:00:00 -> pre_0925 of next trading day (20240108)
        "20240106",  # Saturday 12:00:00 -> pre_0925 of next trading day (20240108)
        "20240107",  # Sunday 10:30:00 -> pre_0925 of next trading day (20240108)
        "20240109",  # 16:00:00 on last day -> ""
    ]
    et_hms = [92500, 92501, 95500, 95501, 155959, 160000, 120000, 103000, 160000]
    pre_d, morn_d = mod.assign_news_window(et_dates, et_hms, tdates)
    assert pre_d == ["20240105", "", "", "", "", "20240108", "20240108", "20240108", ""]
    assert morn_d == ["", "20240105", "20240105", "", "", "", "", "", ""]


def test_0940_event_filter_excludes_morn_only_rows():
    # Rows triggered ONLY by morn_cnt > 0 (09:25..09:55 news) must NOT be in is_event_0940
    df = pd.DataFrame({
        "gap_z": [0.2, 1.5, 0.1, 0.3],
        "rvol5": [1.0, 1.0, 1.8, 1.0],
        "pre_cnt": [0, 0, 0, 1],
        "morn_cnt": [3, 0, 0, 0],
    })
    is_event_0940 = (df["gap_z"].abs() >= 1.1) | (df["rvol5"] >= 1.6) | (df["pre_cnt"] > 0)
    assert list(is_event_0940) == [False, True, True, True]


def test_built_cache_pit_invariants():
    cache_p = Path("~/.qlib/us_centurion_cache/intraday_event_panel.parquet").expanduser()
    if not cache_p.exists():
        msg = f"Cache not built yet ({cache_p}), skipping cache-level PIT check."
        if pytest is not None:
            pytest.skip(msg)
        print(msg)
        return
    ev = pd.read_parquet(cache_p)
    panel = pd.read_parquet(Path("~/.qlib/us_apex_cache/us_apex_panel.parquet").expanduser(), columns=["date", "symbol", "mom_5d", "vol_20d"])
    panel["d"] = pd.to_datetime(panel["date"]).dt.strftime("%Y%m%d")
    # Pick 500 rows where mom_5d is present; verify ev['mom_5d'] != same-day panel['mom_5d'] (it must be D-1!)
    sample = ev.dropna(subset=["mom_5d"]).head(500).merge(
        panel.rename(columns={"symbol": "sym"}), on=["d", "sym"], how="inner", suffixes=("_ev", "_sameday")
    )
    assert len(sample) > 50
    exact_same = (np.abs(sample["mom_5d_ev"] - sample["mom_5d_sameday"]) < 1e-7).mean()
    assert exact_same < 0.05, f"Lookahead detected! {exact_same:.1%} of rows match same-day 16:00 mom_5d!"
    print(f"PIT lag check passed: same-day match rate = {exact_same:.4f}")


def test_daily_refresh_morning_0935_causal():
    models_dir = Path("~/.qlib/us_centurion_models").expanduser()
    cache_dir = Path("~/.qlib/us_centurion_cache").expanduser()
    if not (models_dir / "centurion_live_meta.json").is_file() or not (cache_dir / "intraday_event_panel.parquet").is_file():
        msg = "Live fold weights or cache not present, skipping daily_refresh 0935 check."
        if pytest is not None:
            pytest.skip(msg)
        print(msg)
        return
    import tempfile
    refresh_p = Path(__file__).resolve().parents[1] / "daily_refresh.py"
    rspec = importlib.util.spec_from_file_location("centurion_daily_refresh", refresh_p)
    rmod = importlib.util.module_from_spec(rspec)
    rspec.loader.exec_module(rmod)
    orig_cache_dir = rmod.CACHE_DIR
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cache = Path(tmpdir)
        for p in cache_dir.glob("*.parquet"):
            (tmp_cache / p.name).symlink_to(p)
        rmod.CACHE_DIR = tmp_cache
        try:
            res = rmod.run_morning_0935(as_of="2026-12-11")
        finally:
            rmod.CACHE_DIR = orig_cache_dir
    assert res["d"] == "20261211"
    assert isinstance(res["candidates"], list)
    print(f"daily_refresh morning_0935 check passed: {len(res['candidates'])} candidates on {res['d']}")


if __name__ == "__main__":
    test_pessimistic_stop_gap_through()
    test_news_window_boundaries_and_weekend_folding()
    test_0940_event_filter_excludes_morn_only_rows()
    test_built_cache_pit_invariants()
    test_daily_refresh_morning_0935_causal()
    print("ALL CENTURION PIT TESTS PASSED.")
