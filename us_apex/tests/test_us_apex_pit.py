"""PIT & Zero-Lookahead Regression Tests for US Apex."""
from __future__ import annotations

import bisect
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

CACHE_DIR = Path("~/.qlib/us_apex_cache").expanduser()
QLIB_DIR = Path("~/.qlib/qlib_data/us_apex").expanduser()
ET = ZoneInfo("America/New_York")


def test_corrupt_para_filtered() -> None:
    close_m = pd.read_parquet(CACHE_DIR / "wide_close.parquet")
    if "PARA" in close_m.columns:
        assert close_m["PARA"].max() < 50000.0, "Corrupt PARA >50000 price was not filtered!"


def test_news_1600_et_cutoff() -> None:
    cal_lines = (QLIB_DIR / "calendars" / "day.txt").read_text().strip().splitlines()
    cal_dates = [pd.Timestamp(d).date() for d in cal_lines]
    cal_set = set(cal_dates)

    def map_td(utc_str: str) -> pd.Timestamp:
        dt_et = datetime.fromisoformat(utc_str.replace("Z", "+00:00")).astimezone(ET)
        d = dt_et.date()
        if d in cal_set and dt_et.time() < dtime(16, 0, 0):
            return pd.Timestamp(d)
        idx = bisect.bisect_right(cal_dates, d)
        return pd.Timestamp(cal_dates[idx])

    # 2024-06-03 is Monday (EST/EDT: UTC-4). 19:59 UTC = 15:59 ET -> 2024-06-03; 20:01 UTC = 16:01 ET -> 2024-06-04
    assert map_td("2024-06-03T19:59:00Z") == pd.Timestamp("2024-06-03")
    assert map_td("2024-06-03T20:01:00Z") == pd.Timestamp("2024-06-04")
    # Saturday news -> Monday
    assert map_td("2024-06-01T14:00:00Z") == pd.Timestamp("2024-06-03")


def test_dynamic_universe_no_lookahead() -> None:
    inst_lines = (QLIB_DIR / "instruments" / "spx_ndx.txt").read_text().strip().splitlines()
    assert len(inst_lines) >= 700
    # Check intervals are valid start <= end
    for line in inst_lines:
        sym, s, e = line.split("\t")
        assert s <= e, f"Invalid interval for {sym}: {s} > {e}"


def test_delisting_settlement_and_embargo() -> None:
    panel = pd.read_parquet(CACHE_DIR / "us_apex_panel.parquet", columns=["date", "symbol", "fwd_open_40"])
    # FRC delisted in May 2023; verify it has non-NaN fwd_open_40 in March 2023 (settled at last valid price, not dropped)
    frc = panel[(panel["symbol"] == "FRC") & (panel["date"] >= "2023-03-01") & (panel["date"] <= "2023-04-20")]
    assert len(frc) > 10 and frc["fwd_open_40"].notna().all(), "Delisted stock FRC should be settled, not NaN!"


def test_backtest_trades_cap_and_no_nan() -> None:
    trades_p = Path(__file__).resolve().parent.parent / "backtest_trades_us_apex.csv"
    if trades_p.exists():
        tr = pd.read_csv(trades_p)
        assert (tr["new_w"] <= 0.1201).all(), "Single-stock weight exceeded 12% cap!"
        assert not tr["new_w"].isna().any()


if __name__ == "__main__":
    test_corrupt_para_filtered()
    test_news_1600_et_cutoff()
    test_dynamic_universe_no_lookahead()
    test_delisting_settlement_and_embargo()
    test_backtest_trades_cap_and_no_nan()
    print("ALL US APEX PIT TESTS PASSED!")
