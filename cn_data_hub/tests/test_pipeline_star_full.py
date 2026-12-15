"""Tests for `cn_data_hub.pipelines.star_full`."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from cn_data_hub import adjust, io as hub_io
from cn_data_hub.chain import ProviderChain
from cn_data_hub.pipelines.star_full import (
    BIN_FIELDS,
    CalendarGapError,
    update_star_market,
)
from cn_data_hub.providers.base import Capability, ProviderError
from cn_data_hub.providers.fake import FakeProvider, make_raw_bars
from cn_data_hub.schema import InstrumentInfo, Snapshot


def _seed_stock_bins(
    qlib_dir: Path,
    code: str,
    start_idx: int,
    raw_closes: list[float],
    factor: float = 0.01,
    raw_shares: float = 1_000_000.0,
) -> None:
    feat_dir = qlib_dir / "features" / code.lower()
    feat_dir.mkdir(parents=True, exist_ok=True)
    n = len(raw_closes)
    adj_scale = 1.0 / factor
    opens = np.array([c * factor for c in raw_closes], dtype=np.float32)
    highs = np.array([c * 1.02 * factor for c in raw_closes], dtype=np.float32)
    lows = np.array([c * 0.98 * factor for c in raw_closes], dtype=np.float32)
    closes = np.array([c * factor for c in raw_closes], dtype=np.float32)
    vwaps = np.array([c * factor for c in raw_closes], dtype=np.float32)
    vols = np.array([(raw_shares / 100.0) / factor for _ in raw_closes], dtype=np.float32)
    amts = np.array([(c * raw_shares) / 1000.0 for c in raw_closes], dtype=np.float32)
    factors = np.full(n, factor, dtype=np.float32)
    adjcloses = closes * adj_scale
    changes = np.zeros(n, dtype=np.float32)
    for i in range(1, n):
        changes[i] = raw_closes[i] / raw_closes[i - 1] - 1.0

    for field, vals in {
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "vwap": vwaps,
        "volume": vols,
        "amount": amts,
        "factor": factors,
        "adjclose": adjcloses,
        "change": changes,
    }.items():
        hub_io.write_bin_atomic(feat_dir / f"{field}.day.bin", start_idx, vals)


def _seed_store(tmp_path: Path, cal: list[str] | None = None) -> Path:
    qdir = tmp_path / "cn_data_full"
    (qdir / "calendars").mkdir(parents=True)
    (qdir / "instruments").mkdir(parents=True)
    (qdir / "features").mkdir(parents=True)

    dates = cal or ["2026-12-08", "2026-12-09", "2026-12-10"]
    hub_io.write_calendar(qdir, dates)
    hub_io.write_instruments(
        qdir / "instruments" / "star_market.txt",
        [
            ("SH688617", dates[0], dates[-1]),
            ("SH688981", dates[0], dates[-1]),
        ],
    )
    hub_io.write_instruments(
        qdir / "instruments" / "all.txt",
        [
            ("SH600519", dates[0], dates[-1]),
            ("SH688617", dates[0], dates[-1]),
            ("SH688981", dates[0], dates[-1]),
        ],
    )
    hub_io.save_json_atomic(qdir / "star_stock_names.json", {"SH688617": "惠泰医疗", "SH688981": "中芯国际"})

    _seed_stock_bins(qdir, "SH688617", 0, [300.0, 305.0, 310.0][: len(dates)], factor=0.008364, raw_shares=2_000_000.0)
    _seed_stock_bins(qdir, "SH688981", 0, [130.0, 132.0, 135.0][: len(dates)], factor=0.012060, raw_shares=50_000_000.0)
    _seed_stock_bins(qdir, "SH600519", 0, [1500.0, 1510.0, 1520.0][: len(dates)], factor=0.2368, raw_shares=2_000_000.0)
    return qdir


def test_multiday_gap_healing_and_bit_identical_history(tmp_path: Path) -> None:
    qdir = _seed_store(tmp_path)
    before_617 = {f: (qdir / "features" / "sh688617" / f"{f}.day.bin").read_bytes() for f in BIN_FIELDS}
    before_519 = {f: (qdir / "features" / "sh600519" / f"{f}.day.bin").read_bytes() for f in BIN_FIELDS}

    all_dates = ["2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15"]
    prov = FakeProvider(
        "hithink",
        bars={
            "SH000300": make_raw_bars(all_dates, [4000.0, 4010.0, 4020.0, 4030.0], prev_close=3990.0, source="hithink"),
            "SH688617": make_raw_bars(all_dates, [310.0, 315.0, 320.0, 325.0], prev_close=305.0, volume=1_500_000.0, source="hithink"),
            "SH688981": make_raw_bars(all_dates, [135.0, 138.0, 140.0, 142.0], prev_close=132.0, volume=40_000_000.0, source="hithink"),
        },
        universe={
            "SH688617": InstrumentInfo("SH688617", "惠泰医疗", "2021-01-07", False, "star"),
            "SH688981": InstrumentInfo("SH688981", "中芯国际", "2020-07-16", False, "star"),
        },
    )
    chain = ProviderChain([prov])

    info = update_star_market(target_date="2026-12-15", qlib_dir=qdir, chain=chain, allow_snapshot_patch=False)
    assert info["latest_date"] == "2026-12-15"
    assert info["official_end_date"] == "2026-12-15"
    assert info["baostock_available"] is False
    assert info["official_updated_stocks"] == 2
    assert info["failed_codes"] == []

    # I1: historical float32 values <= anchor_idx (0..2) bit-identical
    for f in BIN_FIELDS:
        old_arr = np.frombuffer(before_617[f], dtype="<f")[1:]
        s_i, new_arr = hub_io.read_bin(qdir / "features" / "sh688617" / f"{f}.day.bin")  # type: ignore[misc]
        assert s_i == 0
        assert new_arr[:3].tobytes() == old_arr[:3].tobytes()
        assert (qdir / "features" / "sh600519" / f"{f}.day.bin").read_bytes() == before_519[f]

    # Verify raw close on 2026-12-15
    c_bin = hub_io.read_bin(qdir / "features" / "sh688617" / "close.day.bin")
    f_bin = hub_io.read_bin(qdir / "features" / "sh688617" / "factor.day.bin")
    assert c_bin and f_bin
    assert math.isclose(float(c_bin[1][5] / f_bin[1][5]), 325.0, rel_tol=1e-5)


def test_dec14_regression_snapshot_anchors_on_last_written_bar(tmp_path: Path) -> None:
    """Reproduces the 2026-12-14 STAR bug: official_end=12-10, patched=[12-11], finals down,
    snapshot for 12-14 has pre_close == 12-11 close (NOT 12-10 close) -> MUST succeed and chain from 12-11.
    Then when finals arrive for 12-11 & 12-14, both provisional rows are cleanly overwritten.
    """
    qdir = _seed_store(tmp_path, cal=["2026-12-08", "2026-12-09", "2026-12-10"])
    # Append patched 2026-12-11 with significant move (>3% away from 12-10)
    hub_io.write_calendar(qdir, ["2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"])
    _seed_stock_bins(qdir, "SH688617", 0, [300.0, 305.0, 310.0, 325.0], factor=0.008364, raw_shares=2_000_000.0)
    _seed_stock_bins(qdir, "SH688981", 0, [130.0, 132.0, 135.0, 141.0], factor=0.012060, raw_shares=50_000_000.0)
    hub_io.write_instruments(
        qdir / "instruments" / "star_market.txt",
        [("SH688617", "2026-12-08", "2026-12-11"), ("SH688981", "2026-12-08", "2026-12-11")],
    )
    hub_io.save_json_atomic(
        qdir / ".star_updater_meta.json",
        {"official_end_date": "2026-12-10", "patched_dates": ["2026-12-11"]},
    )

    # Bar provider completely down; snapshot provider returns valid post-close 12-14 quotes anchored on 12-11!
    snaps = {
        "SH000300": Snapshot("SH000300", "沪深300", "2026-12-14", "20261214150003", 4000.0, 4020.0, 3990.0, 4010.0, 4005.0, 1e8, 4e11, 0.12, True),
        "SH688617": Snapshot("SH688617", "惠泰医疗", "2026-12-14", "20261214150003", 326.0, 332.0, 324.0, 330.0, 325.0, 1_500_000.0, 492_000_000.0, 1.54, True),
        "SH688981": Snapshot("SH688981", "中芯国际", "2026-12-14", "20261214150003", 141.5, 145.0, 140.0, 144.0, 141.0, 45_000_000.0, 6_435_000_000.0, 2.13, True),
    }
    bars_down = FakeProvider(
        "hithink",
        capabilities=[Capability.BARS],
        raise_on={"fetch_bars": ProviderError("all bars down")},
    )
    snap_ok = FakeProvider("tencent", capabilities=[Capability.SNAPSHOT], snapshots=snaps)
    chain_down = ProviderChain([bars_down, snap_ok])

    info = update_star_market(target_date="2026-12-14", qlib_dir=qdir, chain=chain_down, allow_snapshot_patch=True)
    assert info["latest_date"] == "2026-12-14"
    assert info["official_end_date"] == "2026-12-10"
    assert info["snapshot_patched_today"] is True
    assert info["tencent_patched_today"] is True
    assert info["snapshot_patched_stocks"] == 2

    meta1 = hub_io.load_json(qdir / ".star_updater_meta.json")
    assert meta1["patched_dates"] == ["2026-12-11", "2026-12-14"]

    # Now finals arrive for 12-11 and 12-14 with slightly revised close -> overwrites both patched dates!
    dates_fin = ["2026-12-10", "2026-12-11", "2026-12-14"]
    prov_fin = FakeProvider(
        "hithink",
        bars={
            "SH000300": make_raw_bars(dates_fin, [4000.0, 4005.0, 4010.0], prev_close=3990.0),
            "SH688617": make_raw_bars(dates_fin, [310.0, 325.5, 331.2], prev_close=305.0, volume=1_600_000.0),
            "SH688981": make_raw_bars(dates_fin, [135.0, 141.2, 144.5], prev_close=132.0, volume=46_000_000.0),
        },
        universe={
            "SH688617": InstrumentInfo("SH688617", "惠泰医疗", "2021-01-07", False, "star"),
            "SH688981": InstrumentInfo("SH688981", "中芯国际", "2020-07-16", False, "star"),
        },
    )
    info2 = update_star_market(
        target_date="2026-12-14", qlib_dir=qdir, chain=ProviderChain([prov_fin]), allow_snapshot_patch=False
    )
    assert info2["official_end_date"] == "2026-12-14"
    meta2 = hub_io.load_json(qdir / ".star_updater_meta.json")
    assert meta2["patched_dates"] == []
    c_bin = hub_io.read_bin(qdir / "features" / "sh688617" / "close.day.bin")
    f_bin = hub_io.read_bin(qdir / "features" / "sh688617" / "factor.day.bin")
    assert c_bin and f_bin
    assert math.isclose(float(c_bin[1][4] / f_bin[1][4]), 331.2, rel_tol=1e-5)


def test_anchor_mismatch_and_volume_postcondition_fail_code_safely(tmp_path: Path) -> None:
    qdir = _seed_store(tmp_path)
    dates = ["2026-12-10", "2026-12-11"]
    # SH688617 has anchor close=350 (far from 310 -> >0.2% I6 mismatch)
    # SH688981 has volume=400_000 (100x off vs amount=5.5e9 -> vwap=13750 outside [low, high])
    bad_vol_df = make_raw_bars(dates, [135.0, 138.0], prev_close=132.0, volume=400_000.0, amount=[135.0 * 400_000.0, 138.0 * 40_000_000.0])
    prov = FakeProvider(
        "hithink",
        bars={
            "SH000300": make_raw_bars(dates, [4000.0, 4010.0], prev_close=3990.0),
            "SH688617": make_raw_bars(dates, [350.0, 355.0], prev_close=345.0, volume=1_500_000.0),
            "SH688981": bad_vol_df,
        },
        universe={},
    )
    with pytest.raises(RuntimeError):
        update_star_market(target_date="2026-12-11", qlib_dir=qdir, chain=ProviderChain([prov]), allow_snapshot_patch=False)

    meta = hub_io.load_json(qdir / ".star_updater_meta.json")
    assert set(meta["failed_codes"]) == {"SH688617", "SH688981"}
    assert meta["official_end_date"] == "2026-12-10"


def test_missing_anchor_row_in_provider_frame_fails_code_not_silent_chain(tmp_path: Path) -> None:
    """Hardening for I6: if provider returns rows > anchor_date WITHOUT anchor_date,
    the pipeline must fail the code (`anchor_missing`) rather than chaining blindly.
    """
    qdir = _seed_store(tmp_path)
    before_617 = (qdir / "features" / "sh688617" / "close.day.bin").read_bytes()
    prov = FakeProvider(
        "hithink",
        bars={
            "SH000300": make_raw_bars(["2026-12-10", "2026-12-11", "2026-12-14"], [4000.0, 4010.0, 4020.0], prev_close=3990.0),
            # SH688617 omits anchor_date 2026-12-10 and starts at 2026-12-14 (head gap!)
            "SH688617": make_raw_bars(["2026-12-14"], [320.0], prev_close=315.0, volume=1_500_000.0),
            # SH688981 has valid anchor_date 2026-12-10 + new rows
            "SH688981": make_raw_bars(["2026-12-10", "2026-12-11", "2026-12-14"], [135.0, 137.0, 139.0], prev_close=132.0, volume=40_000_000.0),
        },
        universe={},
    )
    info = update_star_market(target_date="2026-12-14", qlib_dir=qdir, chain=ProviderChain([prov]), allow_snapshot_patch=False)
    assert info["failed_codes"] == ["SH688617"]
    assert info["official_end_date"] == "2026-12-10"
    assert any("anchor_missing:SH688617@2026-12-10" in w for w in info["warnings"])
    assert (qdir / "features" / "sh688617" / "close.day.bin").read_bytes() == before_617


def test_calendar_gap_aborts_before_any_write(tmp_path: Path) -> None:
    # Existing calendar has a missing date 2026-12-09 between 12-08 and 12-10
    qdir = _seed_store(tmp_path, cal=["2026-12-08", "2026-12-10"])
    prov = FakeProvider(
        "hithink",
        bars={
            "SH000300": make_raw_bars(["2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"], [4000, 4010, 4020, 4030]),
        },
    )
    with pytest.raises(CalendarGapError):
        update_star_market(target_date="2026-12-11", qlib_dir=qdir, chain=ProviderChain([prov]), allow_snapshot_patch=False)
    assert hub_io.read_calendar(qdir) == ["2026-12-08", "2026-12-10"]


def test_crash_recovery_from_commit_in_progress(tmp_path: Path) -> None:
    qdir = _seed_store(tmp_path)
    # Leave a stale commit_in_progress marker
    hub_io.save_json_atomic(
        qdir / ".star_updater_meta.json",
        {
            "official_end_date": "2026-12-10",
            "patched_dates": [],
            "commit_in_progress": {"target": "2026-12-11", "started_at": "2026-12-11T17:00:00"},
        },
    )
    dates = ["2026-12-10", "2026-12-11"]
    prov = FakeProvider(
        "hithink",
        bars={
            "SH000300": make_raw_bars(dates, [4000.0, 4010.0], prev_close=3990.0),
            "SH688617": make_raw_bars(dates, [310.0, 315.0], prev_close=305.0, volume=1_500_000.0),
            "SH688981": make_raw_bars(dates, [135.0, 138.0], prev_close=132.0, volume=40_000_000.0),
        },
    )
    info = update_star_market(target_date="2026-12-11", qlib_dir=qdir, chain=ProviderChain([prov]), allow_snapshot_patch=False)
    assert info["official_end_date"] == "2026-12-11"
    assert any("Recovering from interrupted commit" in w for w in info["warnings"])
    meta = hub_io.load_json(qdir / ".star_updater_meta.json")
    assert "commit_in_progress" not in meta


def test_ex_dividend_continuity_on_star_pipeline(tmp_path: Path) -> None:
    qdir = _seed_store(tmp_path)
    # 10转4.5派17.5 on 2026-12-11: prev_close=310 -> preclose = round_half_up((310 - 1.75)/1.45, 2) = 212.59
    ex_pre = adjust.ex_rights_preclose(310.0, div_ps=1.75, bonus_ps=0.45)
    assert ex_pre == 212.59
    dates = ["2026-12-10", "2026-12-11"]
    bars_617 = make_raw_bars(
        dates,
        [310.0, 212.59],
        prev_close=305.0,
        preclose=[305.0, 212.59],
        preclose_source=["prev_close", "corp_action"],
        volume=2_000_000.0,
    )
    prov = FakeProvider(
        "hithink",
        bars={
            "SH000300": make_raw_bars(dates, [4000.0, 4010.0], prev_close=3990.0),
            "SH688617": bars_617,
            "SH688981": make_raw_bars(dates, [135.0, 136.0], prev_close=132.0, volume=40_000_000.0),
        },
    )
    update_star_market(target_date="2026-12-11", qlib_dir=qdir, chain=ProviderChain([prov]), allow_snapshot_patch=False)
    c_bin = hub_io.read_bin(qdir / "features" / "sh688617" / "close.day.bin")
    f_bin = hub_io.read_bin(qdir / "features" / "sh688617" / "factor.day.bin")
    assert c_bin and f_bin
    # Normalized close is flat across 0% ex-dividend day!
    assert math.isclose(float(c_bin[1][3]), float(c_bin[1][2]), rel_tol=1e-5)
    assert math.isclose(float(f_bin[1][3] / f_bin[1][2]), 310.0 / 212.59, rel_tol=1e-5)
