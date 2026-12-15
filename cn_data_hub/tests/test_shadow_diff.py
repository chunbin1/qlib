"""Tests for `cn_data_hub.shadow` (sandbox, rewind, diff, corp-action replay, failure gates)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cn_data_hub import adjust, io as hub_io
from cn_data_hub.chain import ProviderChain
from cn_data_hub.pipelines.csi300_csv import update_csi300_store
from cn_data_hub.pipelines.star_full import BIN_FIELDS, update_star_market
from cn_data_hub.providers.fake import FakeProvider, make_raw_bars
from cn_data_hub.schema import Constituents, InstrumentInfo
from cn_data_hub.shadow.diff import (
    diff_csi300_store,
    diff_full_store,
    render_report,
    verify_corp_action_replay,
)
from cn_data_hub.shadow.sandbox import (
    DEFAULT_PROD_FULL_DIR,
    build_sandbox,
    rewind_csi300_store,
    rewind_full_store,
)


def _write_star_from_bars(
    qlib_dir: Path,
    dates: list[str],
    bars_by_code: dict[str, pd.DataFrame],
) -> None:
    (qlib_dir / "calendars").mkdir(parents=True, exist_ok=True)
    (qlib_dir / "instruments").mkdir(parents=True, exist_ok=True)
    (qlib_dir / "features").mkdir(parents=True, exist_ok=True)
    hub_io.write_calendar(qlib_dir, dates)
    d2i = {d: i for i, d in enumerate(dates)}

    star_rows = []
    for code, df in sorted(bars_by_code.items()):
        norm = adjust.compute_full_normalized_bars(df, anchor=None)
        feat_dir = qlib_dir / "features" / code.lower()
        feat_dir.mkdir(parents=True, exist_ok=True)
        for f in BIN_FIELDS:
            arr = np.full(len(dates), np.nan, dtype=np.float32)
            for d, vals in norm.items():
                arr[d2i[d]] = np.float32(vals[f])
            hub_io.write_bin_atomic(feat_dir / f"{f}.day.bin", 0, arr)
        star_rows.append((code, dates[0], dates[-1]))

    hub_io.write_instruments(qlib_dir / "instruments" / "star_market.txt", star_rows)
    hub_io.write_instruments(qlib_dir / "instruments" / "all.txt", star_rows)
    hub_io.save_json_atomic(qlib_dir / "star_stock_names.json", {c: c for c in bars_by_code})
    hub_io.save_json_atomic(
        qlib_dir / ".star_updater_meta.json",
        {"official_end_date": dates[-1], "patched_dates": []},
    )


def _write_csi300_from_bars(
    csv_dir: Path,
    qlib_dir: Path,
    dates: list[str],
    bars_by_code: dict[str, pd.DataFrame],
) -> None:
    csv_dir.mkdir(parents=True, exist_ok=True)
    (qlib_dir / "instruments").mkdir(parents=True, exist_ok=True)
    (qlib_dir / "calendars").mkdir(parents=True, exist_ok=True)
    hub_io.write_calendar(qlib_dir, dates)

    inst_rows = []
    for code, df in sorted(bars_by_code.items()):
        hfq = adjust.extend_hfq_rows(df, anchor_row=None, is_index=(code == "SH000300"))
        # For SH600519, simulate a historical 5x hfq scale so raw vwap != hfq close
        if code == "SH600519":
            for c in ("open", "high", "low", "close"):
                hfq[c] = hfq[c] * 5.0
        hub_io.write_csv_atomic(csv_dir / f"{code}.csv", hfq)
        if code != "SH000300":
            inst_rows.append((code, dates[0], dates[-1]))
    hub_io.write_instruments(qlib_dir / "instruments" / "csi300.txt", inst_rows)
    hub_io.save_json_atomic(qlib_dir / "stock_names.json", {c: c for c in bars_by_code if c != "SH000300"})
    hub_io.save_json_atomic(csv_dir / ".tencent_patched.json", {"dates": []})


def test_shadow_build_rewind_replay_diff_pass_and_render(tmp_path: Path) -> None:
    dates = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08"]
    bars_star = {
        "SH688617": make_raw_bars(dates, [300.0, 304.0, 308.0, 312.0, 315.0, 320.0], volume=2_000_000.0),
        "SH688981": make_raw_bars(dates, [130.0, 131.0, 133.0, 136.0, 135.0, 139.0], volume=40_000_000.0),
    }
    bars_csi = {
        "SH000300": make_raw_bars(dates, [4000.0, 4010.0, 4020.0, 4035.0, 4025.0, 4050.0], volume=1e8),
        "SH600519": make_raw_bars(dates, [1500.0, 1510.0, 1520.0, 1530.0, 1525.0, 1540.0], volume=2_500_000.0),
    }

    prod_full = tmp_path / "prod_full"
    prod_csi_csv = tmp_path / "prod_csi_csv"
    prod_csi_qlib = tmp_path / "prod_csi_qlib"
    _write_star_from_bars(prod_full, dates, bars_star)
    _write_csi300_from_bars(prod_csi_csv, prod_csi_qlib, dates, bars_csi)

    shadow_dir = tmp_path / "shadow_run"
    sb = build_sandbox(
        shadow_dir,
        stores=("star", "csi300"),
        prod_full_dir=prod_full,
        prod_csi300_csv_dir=prod_csi_csv,
        prod_csi300_qlib_dir=prod_csi_qlib,
    )
    rw_star = rewind_full_store(sb["full_dir"], "2026-12-03")
    rw_csi = rewind_csi300_store(sb["csi300_csv_dir"], sb["csi300_qlib_dir"], "2026-12-03")
    assert rw_star["anchor_date"] == "2026-12-03"
    assert rw_csi["anchor_date"] == "2026-12-03"

    prov = FakeProvider(
        "hithink",
        bars={**bars_star, **bars_csi},
        universe={
            "SH688617": InstrumentInfo("SH688617", "惠泰医疗", "2021-01-07", False, "star"),
            "SH688981": InstrumentInfo("SH688981", "中芯国际", "2020-07-16", False, "star"),
        },
        constituents=Constituents(("SH600519",), {"SH600519": "贵州茅台"}, "2026-12-08", "csindex", False),
    )
    chain = ProviderChain([prov])

    update_star_market(target_date="2026-12-08", qlib_dir=sb["full_dir"], chain=chain, allow_snapshot_patch=False)
    update_csi300_store(
        target_date="2026-12-08",
        csv_dir=sb["csi300_csv_dir"],
        qlib_dir=sb["csi300_qlib_dir"],
        repo_root=tmp_path,
        chain=chain,
        allow_snapshot_patch=False,
        run_dump=False,
    )

    rep_star = diff_full_store(
        sb["full_dir"], prod_full, anchor_date="2026-12-03", prod_official_end="2026-12-08", target_date="2026-12-08"
    )
    rep_csi = diff_csi300_store(
        sb["csi300_csv_dir"],
        sb["csi300_qlib_dir"],
        prod_csi_csv,
        prod_csi_qlib,
        anchor_date="2026-12-03",
        prod_official_end="2026-12-08",
        target_date="2026-12-08",
    )

    assert rep_star["verdict"] == "PASS", rep_star["failures"]
    assert rep_star["checks"]["i1_bit_identical"] is True
    assert rep_csi["verdict"] == "PASS", rep_csi["failures"]
    assert rep_csi["checks"]["raw_vwap_invariant"] is True

    md = render_report(
        {
            "run_id": "test-1",
            "verdict": "PASS",
            "providers": ["hithink"],
            "anchor_date": "2026-12-03",
            "target_date": "2026-12-08",
            "shadow_dir": str(shadow_dir),
            "stores": {"star": rep_star, "csi300": rep_csi},
        }
    )
    assert "PASS" in md and "star" in md and "csi300" in md


def test_shadow_diff_catches_unit_flip_factor_drift_calendar_gap_and_vwap_bug(tmp_path: Path) -> None:
    dates = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07"]
    bars_star = {"SH688617": make_raw_bars(dates, [300.0, 304.0, 308.0, 312.0, 315.0], volume=2_000_000.0)}
    bars_csi = {
        "SH000300": make_raw_bars(dates, [4000.0, 4010.0, 4020.0, 4035.0, 4025.0], volume=1e8),
        "SH600519": make_raw_bars(dates, [1500.0, 1510.0, 1520.0, 1530.0, 1525.0], volume=2_500_000.0),
    }

    prod_full = tmp_path / "prod_full"
    sb_full = tmp_path / "sb_full"
    _write_star_from_bars(prod_full, dates, bars_star)
    _write_star_from_bars(sb_full, dates, bars_star)

    # 1. Inject unit flip (volume * 100 on 2026-12-04) + factor drift on 2026-12-07
    v_s, v_arr = hub_io.read_bin(sb_full / "features" / "sh688617" / "volume.day.bin")  # type: ignore[misc]
    v_arr[3] = v_arr[3] * 100.0
    hub_io.write_bin_atomic(sb_full / "features" / "sh688617" / "volume.day.bin", v_s, v_arr)

    f_s, f_arr = hub_io.read_bin(sb_full / "features" / "sh688617" / "factor.day.bin")  # type: ignore[misc]
    f_arr[4] = f_arr[4] * 1.05
    hub_io.write_bin_atomic(sb_full / "features" / "sh688617" / "factor.day.bin", f_s, f_arr)

    # 2. Inject I1 mutation at index 0 (<= anchor)
    c_s, c_arr = hub_io.read_bin(sb_full / "features" / "sh688617" / "close.day.bin")  # type: ignore[misc]
    c_arr[0] = c_arr[0] * 1.001
    hub_io.write_bin_atomic(sb_full / "features" / "sh688617" / "close.day.bin", c_s, c_arr)

    rep_bad = diff_full_store(sb_full, prod_full, anchor_date="2026-12-03", prod_official_end="2026-12-07")
    assert rep_bad["verdict"] == "FAIL"
    assert rep_bad["checks"]["volume_no_unit_flip"] is False
    assert rep_bad["checks"]["factor_exact"] is False
    assert rep_bad["checks"]["i1_bit_identical"] is False

    # 3. Calendar gap in sandbox
    hub_io.write_calendar(sb_full, ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-07"])
    rep_cal = diff_full_store(sb_full, prod_full, anchor_date="2026-12-03", prod_official_end="2026-12-07")
    assert rep_cal["verdict"] == "FAIL"
    assert rep_cal["checks"]["calendar_overlap"] is False

    # 4. CSI300 hfq-scaled vwap defect caught by raw_vwap_invariant
    prod_csv, prod_qlib = tmp_path / "p_csv", tmp_path / "p_qlib"
    sb_csv, sb_qlib = tmp_path / "s_csv", tmp_path / "s_qlib"
    _write_csi300_from_bars(prod_csv, prod_qlib, dates, bars_csi)
    _write_csi300_from_bars(sb_csv, sb_qlib, dates, bars_csi)
    df_s = pd.read_csv(sb_csv / "SH600519.csv")
    df_s.loc[df_s["date"] == "2026-12-07", "vwap"] = df_s.loc[df_s["date"] == "2026-12-07", "close"]
    hub_io.write_csv_atomic(sb_csv / "SH600519.csv", df_s)

    rep_vwap = diff_csi300_store(
        sb_csv, sb_qlib, prod_csv, prod_qlib, anchor_date="2026-12-03", prod_official_end="2026-12-04"
    )
    assert rep_vwap["verdict"] == "FAIL"
    assert rep_vwap["checks"]["raw_vwap_invariant"] is False


def test_corp_action_replay_passes_on_ex_dividend_event(tmp_path: Path) -> None:
    dates = ["2025-06-17", "2025-06-18", "2025-06-19", "2025-06-20", "2025-06-23"]
    # 10转4.5派17.5 on 2025-06-19: prev_close=400 -> ex_pre = round_half_up((400 - 1.75)/1.45, 2) = 274.66
    ex_pre = adjust.ex_rights_preclose(400.0, div_ps=1.75, bonus_ps=0.45)
    assert ex_pre == 274.66
    bars_617 = make_raw_bars(
        dates,
        [395.0, 400.0, 276.0, 280.0, 282.0],
        prev_close=390.0,
        preclose=[390.0, 395.0, 274.66, 276.0, 280.0],
        preclose_source=["prev_close", "prev_close", "corp_action", "prev_close", "prev_close"],
        volume=1_500_000.0,
    )
    prod_full = tmp_path / "prod_full"
    _write_star_from_bars(prod_full, dates, {"SH688617": bars_617})

    prov = FakeProvider(
        "hithink",
        bars={
            "SH000300": make_raw_bars(dates, [3900.0, 3910.0, 3920.0, 3930.0, 3940.0], prev_close=3890.0),
            "SH688617": bars_617,
        },
    )
    ca_rep = verify_corp_action_replay(
        tmp_path / "shadow_ca",
        prod_full,
        chain=ProviderChain([prov]),
        cases=[("SH688617", "2025-06-19")],
    )
    assert ca_rep["verdict"] == "PASS", ca_rep["failures"]
    assert ca_rep["cases"][0]["factor_jump_rel_err"] <= 1e-6


def test_rewind_preserves_pending_ipo_and_all_txt_instruments_check(tmp_path: Path) -> None:
    """Reproduces SH688845: all.txt starts <= anchor while star_market.txt starts > anchor (IPO 5d skip)."""
    dates = [
        "2026-12-01",
        "2026-12-02",
        "2026-12-03",
        "2026-12-04",
        "2026-12-07",
        "2026-12-08",
        "2026-12-09",
        "2026-12-10",
    ]
    bars_617 = make_raw_bars(dates, [300.0 + i for i in range(len(dates))], volume=2_000_000.0)
    # SH688845 IPO'd on 2026-12-02 (index 1); 6th bar = index 6 = 2026-12-09
    ipo_dates = dates[1:]
    bars_845 = make_raw_bars(ipo_dates, [50.0 + i for i in range(len(ipo_dates))], volume=1_500_000.0)

    prod_full = tmp_path / "prod_full"
    _write_star_from_bars(prod_full, dates, {"SH688617": bars_617, "SH688845": bars_845})
    # Fix prod instruments to reflect IPO 5-day skip (all.txt starts 12-02, star_market.txt starts 12-09)
    hub_io.write_instruments(
        prod_full / "instruments" / "all.txt",
        [("SH688617", "2026-12-01", "2026-12-10"), ("SH688845", "2026-12-02", "2026-12-10")],
    )
    hub_io.write_instruments(
        prod_full / "instruments" / "star_market.txt",
        [("SH688617", "2026-12-01", "2026-12-10"), ("SH688845", "2026-12-09", "2026-12-10")],
    )
    hub_io.save_json_atomic(
        prod_full / ".star_updater_meta.json",
        {"official_end_date": "2026-12-10", "patched_dates": [], "last_discovery_date": "2026-12-10"},
    )

    sb = build_sandbox(tmp_path / "sb", stores=("star",), prod_full_dir=prod_full)
    rw = rewind_full_store(sb["full_dir"], "2026-12-03")
    assert rw["pending_ipos"] == {"SH688845": "2026-12-02"}
    meta_rw = hub_io.load_json(sb["full_dir"] / ".star_updater_meta.json")
    assert meta_rw["last_discovery_date"] == "2026-12-03"
    assert meta_rw["pending_ipos"] == {"SH688845": "2026-12-02"}

    prov = FakeProvider(
        "hithink",
        bars={
            "SH000300": make_raw_bars(dates, [4000.0 + i * 5 for i in range(len(dates))], prev_close=3995.0),
            "SH688617": bars_617,
            "SH688845": bars_845,
        },
        universe={
            "SH688617": InstrumentInfo("SH688617", "惠泰医疗", "2021-01-07", False, "star"),
            "SH688845": InstrumentInfo("SH688845", "新科创股", "2026-12-02", False, "star"),
        },
    )
    update_star_market(target_date="2026-12-10", qlib_dir=sb["full_dir"], chain=ProviderChain([prov]), allow_snapshot_patch=False)

    rep = diff_full_store(
        sb["full_dir"], prod_full, anchor_date="2026-12-03", prod_official_end="2026-12-10", target_date="2026-12-10"
    )
    assert rep["verdict"] == "PASS", rep["failures"]
    assert rep["metrics"]["compared_codes"] == 2
    assert rep["checks"]["i1_bit_identical"] is True
    assert rep["checks"]["instruments_consistent"] is True

    # Corrupt sandbox all.txt end date for SH688845 -> instruments_consistent MUST fail!
    hub_io.write_instruments(
        sb["full_dir"] / "instruments" / "all.txt",
        [("SH688617", "2026-12-01", "2026-12-10"), ("SH688845", "2026-12-02", "2026-12-03")],
    )
    rep_stale_all = diff_full_store(
        sb["full_dir"], prod_full, anchor_date="2026-12-03", prod_official_end="2026-12-10", target_date="2026-12-10"
    )
    assert rep_stale_all["verdict"] == "FAIL"
    assert rep_stale_all["checks"]["instruments_consistent"] is False


def test_corp_action_replay_csi300_passes(tmp_path: Path) -> None:
    dates = ["2026-06-24", "2026-06-25", "2026-06-26", "2026-06-29", "2026-06-30"]
    # Dividend 20 yuan/share on 2026-06-26: prev_close=1200 -> ex_pre=1180.0
    bars_519 = make_raw_bars(
        dates,
        [1195.0, 1200.0, 1185.0, 1190.0, 1195.0],
        prev_close=1190.0,
        preclose=[1190.0, 1195.0, 1180.0, 1185.0, 1190.0],
        preclose_source=["prev_close", "prev_close", "corp_action", "prev_close", "prev_close"],
        volume=2_000_000.0,
    )
    bars_idx = make_raw_bars(dates, [3900.0, 3910.0, 3920.0, 3930.0, 3940.0], prev_close=3890.0, volume=1e8)
    prod_csv, prod_qlib = tmp_path / "p_csv", tmp_path / "p_qlib"
    _write_csi300_from_bars(prod_csv, prod_qlib, dates, {"SH000300": bars_idx, "SH600519": bars_519})

    prov = FakeProvider("hithink", bars={"SH000300": bars_idx, "SH600519": bars_519})
    ca_rep = verify_corp_action_replay(
        tmp_path / "shadow_ca_csi",
        None,
        chain=ProviderChain([prov]),
        cases=(),
        csi300_cases=[("SH600519", "2026-06-26")],
        prod_csi300_csv_dir=prod_csv,
        prod_csi300_qlib_dir=prod_qlib,
        repo_root=tmp_path,
    )
    assert ca_rep["verdict"] == "PASS", ca_rep["failures"]
    assert len(ca_rep["cases"]) == 1
    assert ca_rep["cases"][0]["hfq_ret_rel_err"] <= 1e-6


def test_sandbox_refuses_to_write_into_prod_dirs() -> None:
    with pytest.raises(ValueError, match="protected production directory"):
        build_sandbox(DEFAULT_PROD_FULL_DIR)
    with pytest.raises(ValueError, match="protected production directory"):
        rewind_full_store(DEFAULT_PROD_FULL_DIR, "2026-12-03")
