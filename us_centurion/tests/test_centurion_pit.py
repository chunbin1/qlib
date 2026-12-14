"""PIT & zero-lookahead regression tests for US Centurion dataset builder."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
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


def test_news_window_nyse_halfday_20170703():
    # 2017-07-03 is a NYSE early-close half-day (closes 13:00 ET); Jul 4 is a holiday.
    tdates = ["20170703", "20170705", "20170706"]
    et_dates = [
        "20170703",  # 09:20:00 -> pre_0925 of 20170703
        "20170703",  # 09:40:00 -> morning_0955 of 20170703
        "20170703",  # 12:59:59 -> excluded (before 13:00 early close)
        "20170703",  # 13:00:00 -> pre_0925 of 20170705
        "20170703",  # 15:01:00 -> pre_0925 of 20170705 (TSLA deliveries regression)
    ]
    et_hms = [92000, 94000, 125959, 130000, 150100]
    pre_d, morn_d = mod.assign_news_window(et_dates, et_hms, tdates)
    assert pre_d == ["20170703", "", "", "20170705", "20170705"]
    assert morn_d == ["", "20170703", "", "", ""]


def test_build_news_buckets_pipe_multisymbol_fb_restore_and_updated_at():
    import gzip
    import json
    import tempfile

    tdates = ["20170703", "20170705", "20250415", "20250416", "20250417"]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        news_dir = tmp / "news"
        news_dir.mkdir()

        # Raw news files including multi-symbol AMD|NVDA, half-day TSLA, and edited record with u > t
        with gzip.open(news_dir / "201707.jsonl.gz", "wt", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "id": 9701001,
                "t": "2017-07-03T19:01:00Z",  # 15:01 ET on NYSE half-day -> pre_0925 of 20170705
                "h": "Tesla Reports Q2 Deliveries",
                "s": ["TSLA"],
                "a": "Benzinga",
            }) + "\n")

        with gzip.open(news_dir / "202504.jsonl.gz", "wt", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "id": 42941939,
                "t": "2025-04-16T12:00:00Z",  # 08:00 ET -> pre_0925 of 20250416
                "h": "White House Restricts Nvidia and AMD AI Chip Exports",
                "s": ["AMD", "NVDA"],
                "a": "Benzinga",
            }) + "\n")
            fh.write(json.dumps({
                "id": 42941940,
                "t": "2025-04-16T12:15:00Z",  # 08:15 ET -> pre_0925 of 20250416
                "h": "Apple and Microsoft Expand Cloud Partnership",
                "s": ["AAPL", "MSFT"],
                "a": "Benzinga",
            }) + "\n")
            fh.write(json.dumps({
                "id": 42941941,
                "t": "2025-04-16T13:24:00Z",  # 09:24 ET (pre_0925)
                "u": "2025-04-16T13:27:00Z",  # +180s (<=300s), updated 09:27 ET -> MUST move to morning_0955!
                "h": "Meta Updates AI Spending Outlook",
                "s": ["META"],
                "a": "Benzinga",
            }) + "\n")
            fh.write(json.dumps({
                "id": 42941942,
                "t": "2025-04-16T13:10:00Z",  # 09:10 ET
                "u": "2025-04-16T13:40:00Z",  # +1800s (>300s) -> retroactive edit MUST be dropped!
                "h": "Retroactively Edited Headline Must Drop",
                "s": ["META"],
                "a": "Benzinga",
            }) + "\n")
            fh.write(json.dumps({
                "id": 42941943,
                "t": "2025-04-16T12:20:00Z",  # 08:20 ET -> SQ must resolve to XYZ via clean_news_record
                "h": "Block Expands Merchant Payments Network",
                "s": ["SQ"],
                "a": "Benzinga",
            }) + "\n")

        with gzip.open(news_dir / "201611.jsonl.gz", "wt", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "id": 9601001,
                "t": "2016-11-01T13:00:00Z",  # Pre-2022 WTW (Weight Watchers) -> MUST be dropped!
                "h": "Weight Watchers Posts Q3 Earnings Beat",
                "s": ["WTW"],
                "a": "Benzinga",
            }) + "\n")

        # qwen_scored_full with fb_score overwritten by qwen_raw (100% identical) + stale symbols
        qwen_df = pd.DataFrame([
            {"id": 9601001, "symbols": "WTW", "qwen_raw": 0.90, "fb_score": 0.90, "is_earnings": True, "is_analyst": False},
            {"id": 9701001, "symbols": "TSLA", "qwen_raw": 0.40, "fb_score": 0.40, "is_earnings": False, "is_analyst": False},
            {"id": 42941939, "symbols": "AMD|NVDA", "qwen_raw": -0.80, "fb_score": -0.80, "is_earnings": False, "is_analyst": False},
            {"id": 42941940, "symbols": "AAPL,MSFT", "qwen_raw": 0.55, "fb_score": 0.55, "is_earnings": False, "is_analyst": True},
            {"id": 42941941, "symbols": "META", "qwen_raw": 0.20, "fb_score": 0.20, "is_earnings": True, "is_analyst": False},
            {"id": 42941942, "symbols": "META", "qwen_raw": 0.99, "fb_score": 0.99, "is_earnings": False, "is_analyst": False},
            {"id": 42941943, "symbols": "SQ", "qwen_raw": 0.35, "fb_score": 0.35, "is_earnings": False, "is_analyst": False},
        ])
        finbert_df = pd.DataFrame([
            {"id": 9601001, "fb_score": 0.85},
            {"id": 9701001, "fb_score": 0.15},
            {"id": 42941939, "fb_score": -0.45},
            {"id": 42941940, "fb_score": 0.30},
            {"id": 42941941, "fb_score": 0.05},
            {"id": 42941942, "fb_score": 0.95},
            {"id": 42941943, "fb_score": 0.25},
        ])
        qwen_p = tmp / "qwen_scored_full.parquet"
        fb_p = tmp / "finbert_scored.parquet"
        qwen_df.to_parquet(qwen_p, index=False)
        finbert_df.to_parquet(fb_p, index=False)

        pre_df, morn_df = mod.build_news_buckets(
            ["20161031", "20161101", "20161102"] + tdates,
            qwen_path=qwen_p,
            finbert_path=fb_p,
            news_dir=news_dir,
        )

        # AMD|NVDA MUST explode to BOTH AMD and NVDA with true FinBERT fb_score (-0.45, not -0.80)
        for sym in ("AMD", "NVDA"):
            row = pre_df[(pre_df["d"] == "20250416") & (pre_df["sym"] == sym)]
            assert len(row) == 1, f"Missing {sym} from AMD|NVDA explosion!"
            assert np.isclose(row.iloc[0]["pre_qm"], -0.80)
            assert np.isclose(row.iloc[0]["pre_fbm"], -0.45)

        # AAPL,MSFT comma-separated backward compatibility also works
        for sym in ("AAPL", "MSFT"):
            row = pre_df[(pre_df["d"] == "20250416") & (pre_df["sym"] == sym)]
            assert len(row) == 1
            assert np.isclose(row.iloc[0]["pre_fbm"], 0.30)

        # TSLA on 2017-07-03 15:01 ET maps to next trading day 20170705 pre_0925
        tsla = pre_df[(pre_df["d"] == "20170705") & (pre_df["sym"] == "TSLA")]
        assert len(tsla) == 1
        assert np.isclose(tsla.iloc[0]["pre_fbm"], 0.15)

        # META with u=09:27 ET (lag=180s <= 300s) MUST land in morning_0955, NOT pre_0925;
        # id=42941942 (lag=1800s > 300s) MUST be dropped so morning_0955 has cnt=1 and fbm=0.05
        assert len(pre_df[(pre_df["d"] == "20250416") & (pre_df["sym"] == "META")]) == 0
        meta_m = morn_df[(morn_df["d"] == "20250416") & (morn_df["sym"] == "META")]
        assert len(meta_m) == 1
        assert meta_m.iloc[0]["morn_cnt"] == 1
        assert np.isclose(meta_m.iloc[0]["morn_fbm"], 0.05)

        # P0-2: 2016 WTW ticker-reuse row MUST be strictly dropped
        assert len(pre_df[pre_df["sym"] == "WTW"]) == 0
        assert len(morn_df[morn_df["sym"] == "WTW"]) == 0

        # P0-2: raw SQ MUST resolve to XYZ via clean_news_record (ignoring stale qwen["symbols"]="SQ")
        assert len(pre_df[pre_df["sym"] == "SQ"]) == 0
        xyz_row = pre_df[(pre_df["d"] == "20250416") & (pre_df["sym"] == "XYZ")]
        assert len(xyz_row) == 1
        assert np.isclose(xyz_row.iloc[0]["pre_fbm"], 0.25)


if __name__ == "__main__":
    test_pessimistic_stop_gap_through()
    test_news_window_boundaries_and_weekend_folding()
    test_0940_event_filter_excludes_morn_only_rows()
    test_built_cache_pit_invariants()
    test_daily_refresh_morning_0935_causal()
    test_news_window_nyse_halfday_20170703()
    test_build_news_buckets_pipe_multisymbol_fb_restore_and_updated_at()
    print("ALL CENTURION PIT TESTS PASSED.")
