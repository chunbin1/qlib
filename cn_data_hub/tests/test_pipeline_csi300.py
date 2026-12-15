"""Tests for `cn_data_hub.pipelines.csi300_csv`."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from cn_data_hub import io as hub_io
from cn_data_hub.chain import ProviderChain
from cn_data_hub.pipelines.csi300_csv import update_csi300_store
from cn_data_hub.providers.base import Capability, ProviderError
from cn_data_hub.providers.fake import FakeProvider, make_raw_bars
from cn_data_hub.schema import Constituents, Snapshot


def _write_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def _seed_csi300(tmp_path: Path) -> tuple[Path, Path]:
    csv_dir = tmp_path / "baostock_csi300"
    qlib_dir = tmp_path / "cn_data_csi300"
    csv_dir.mkdir(parents=True)
    (qlib_dir / "instruments").mkdir(parents=True)
    (qlib_dir / "calendars").mkdir(parents=True)

    _write_csv(
        csv_dir / "SH000300.csv",
        [
            {"date": "2026-12-10", "open": 4000.0, "high": 4020.0, "low": 3990.0, "close": 4000.0, "volume": 1e8, "vwap": 4005.0, "factor": 1.0},
            {"date": "2026-12-11", "open": 4005.0, "high": 4030.0, "low": 3995.0, "close": 4020.0, "volume": 1e8, "vwap": 4012.0, "factor": 1.0},
        ],
    )
    # SH600519: hfq scale ~ 7.7x (hfq close=11825.99 vs raw close=1535.0, raw vwap=1535.91)
    _write_csv(
        csv_dir / "SH600519.csv",
        [
            {"date": "2026-12-10", "open": 11700.0, "high": 11850.0, "low": 11650.0, "close": 11750.0, "volume": 2_000_000.0, "vwap": 1525.0, "factor": 1.0},
            {"date": "2026-12-11", "open": 11780.0, "high": 11900.0, "low": 11720.0, "close": 11825.99, "volume": 2_100_000.0, "vwap": 1535.91, "factor": 1.0},
        ],
    )
    hub_io.write_calendar(qlib_dir, ["2026-12-10", "2026-12-11"])
    hub_io.write_instruments(
        qlib_dir / "instruments" / "csi300.txt",
        [
            ("SH600519", "2015-01-05", "2026-12-11"),
            ("SH600000", "2015-01-05", "2024-06-01"),
        ],
    )
    hub_io.save_json_atomic(qlib_dir / "stock_names.json", {"SH600519": "贵州茅台"})
    return csv_dir, qlib_dir


def test_incremental_update_preserves_raw_vwap_and_seeds_new_constituent(tmp_path: Path) -> None:
    csv_dir, qlib_dir = _seed_csi300(tmp_path)

    # Simulate legacy buggy hfq-scaled vwap patched row on 2026-12-14 that must be rewritten cleanly!
    df_519 = pd.read_csv(csv_dir / "SH600519.csv")
    buggy_row = pd.DataFrame(
        [{"date": "2026-12-14", "open": 11800.0, "high": 11900.0, "low": 11750.0, "close": 11840.0, "volume": 2_000_000.0, "vwap": 11840.87, "factor": 1.0}]
    )
    pd.concat([df_519, buggy_row], ignore_index=True).to_csv(csv_dir / "SH600519.csv", index=False)
    hub_io.save_json_atomic(csv_dir / ".tencent_patched.json", {"dates": ["2026-12-14"]})

    # Provider has 12-11 (matching stored return 11825.99/11750 = 1535.0/1525.137 -> exact) + 12-14 finals + new constituent SZ000001
    prev_raw_10 = 1535.0 / (11825.99 / 11750.0)
    bars_519 = make_raw_bars(
        ["2026-12-11", "2026-12-14"],
        [1535.0, 1550.35],
        prev_close=prev_raw_10,
        volume=2_000_000.0,
        amount=[1535.0 * 2_000_000.0, 1545.0 * 2_000_000.0],
        source="hithink",
    )
    bars_001 = make_raw_bars(
        ["2026-12-10", "2026-12-11", "2026-12-14"],
        [10.0, 10.2, 10.5],
        prev_close=9.9,
        volume=50_000_000.0,
        source="hithink",
    )
    prov = FakeProvider(
        "hithink",
        bars={
            "SH000300": make_raw_bars(["2026-12-11", "2026-12-14"], [4020.0, 4050.0], prev_close=4000.0),
            "SH600519": bars_519,
            "SZ000001": bars_001,
        },
        constituents=Constituents(
            codes=("SH600519", "SZ000001"),
            names={"SH600519": "贵州茅台", "SZ000001": "平安银行"},
            asof="2026-12-14",
            source="csindex",
            stale=False,
        ),
    )

    info = update_csi300_store(
        target_date="2026-12-14",
        csv_dir=csv_dir,
        qlib_dir=qlib_dir,
        repo_root=tmp_path,
        chain=ProviderChain([prov]),
        allow_snapshot_patch=False,
        run_dump=False,
    )

    assert info["official_end_date"] == "2026-12-14"
    assert info["baostock_latest_date"] == "2026-12-14"
    assert info["inc_updated_count"] == 2  # SH000300 + SH600519
    assert info["full_refetch_count"] == 1  # SZ000001 seeded
    assert info["constituents_source"] == "csindex"
    assert info["constituents_asof"] == "2026-12-14"
    assert info["constituents_stale"] is False

    # Verify SH600519 2026-12-14 close is hfq-scaled while vwap is RAW (1545.0, NOT ~11840)!
    out_519 = pd.read_csv(csv_dir / "SH600519.csv")
    row14 = out_519[out_519["date"] == "2026-12-14"].iloc[0]
    expected_hfq_close = 11825.99 * (1550.35 / 1535.0)
    assert math.isclose(float(row14["close"]), expected_hfq_close, rel_tol=1e-5)
    assert math.isclose(float(row14["vwap"]), 1545.0, rel_tol=1e-5)
    assert float(row14["factor"]) == 1.0

    # New constituent CSV seeded and recorded in meta
    assert (csv_dir / "SZ000001.csv").is_file()
    meta = hub_io.load_json(csv_dir / ".tencent_patched.json")
    assert meta["dates"] == []
    assert "SZ000001" in meta["seeded_codes"]
    assert meta["constituents_asof"] == "2026-12-14"


def test_snapshot_patch_writes_raw_vwap_and_local_constituents_fallback(tmp_path: Path) -> None:
    csv_dir, qlib_dir = _seed_csi300(tmp_path)
    bars_down = FakeProvider(
        "hithink",
        capabilities=[Capability.BARS, Capability.CONSTITUENTS],
        raise_on={
            "fetch_bars": ProviderError("bars down"),
            "fetch_constituents": ProviderError("csindex down"),
        },
    )
    snap_ok = FakeProvider(
        "tencent",
        capabilities=[Capability.SNAPSHOT],
        snapshots={
            "SH000300": Snapshot("SH000300", "沪深300", "2026-12-14", "20261214150000", 4020.0, 4050.0, 4010.0, 4040.0, 4020.0, 1.2e8, 4.8e11, 0.50, True),
            "SH600519": Snapshot("SH600519", "贵州茅台", "2026-12-14", "20261214150000", 1536.0, 1560.0, 1530.0, 1550.0, 1535.0, 2_000_000.0, 3_090_000_000.0, 0.98, True),
        },
    )

    info = update_csi300_store(
        target_date="2026-12-14",
        csv_dir=csv_dir,
        qlib_dir=qlib_dir,
        repo_root=tmp_path,
        chain=ProviderChain([bars_down, snap_ok]),
        allow_snapshot_patch=True,
        run_dump=False,
    )

    assert info["tencent_patched_today"] is True
    assert info["tencent_patched_stocks"] == 2
    assert info["constituents_stale"] is True
    assert info["constituents_source"] == "local"

    out_519 = pd.read_csv(csv_dir / "SH600519.csv")
    row14 = out_519[out_519["date"] == "2026-12-14"].iloc[0]
    assert math.isclose(float(row14["close"]), 11825.99 * (1550.0 / 1535.0), rel_tol=1e-5)
    # RAW vwap = 3_090_000_000 / 2_000_000 = 1545.0 (NEVER hfq-scaled ~11903!)
    assert math.isclose(float(row14["vwap"]), 1545.0, rel_tol=1e-5)
    assert "SH600519" in info["latest_quotes"]
    assert info["latest_quotes"]["SH600519"]["pre_close"] == 1535.0


def test_corrupt_local_csv_error_propagates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv_dir, qlib_dir = _seed_csi300(tmp_path)
    prov = FakeProvider(
        "hithink",
        bars={"SH000300": make_raw_bars(["2026-12-11", "2026-12-14"], [4020.0, 4050.0], prev_close=4000.0)},
        constituents=Constituents(("SH600519",), {"SH600519": "贵州茅台"}, "2026-12-14", "csindex", False),
    )

    real_read_csv = pd.read_csv

    def broken_read_csv(path, *args, **kwargs):
        if Path(path).name == "SH600519.csv":
            raise ValueError("corrupt local csv")
        return real_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", broken_read_csv)
    with pytest.raises(ValueError, match="corrupt local csv"):
        update_csi300_store(
            target_date="2026-12-14",
            csv_dir=csv_dir,
            qlib_dir=qlib_dir,
            repo_root=tmp_path,
            chain=ProviderChain([prov]),
            allow_snapshot_patch=True,
            run_dump=False,
        )


def test_missing_anchor_row_in_provider_frame_fails_csi300_code_safely(tmp_path: Path) -> None:
    """Hardening for I6: CSI300 must reject a frame with rows > anchor_date when anchor_date is absent."""
    csv_dir, qlib_dir = _seed_csi300(tmp_path)
    before_519 = (csv_dir / "SH600519.csv").read_bytes()

    prov = FakeProvider(
        "hithink",
        bars={
            "SH000300": make_raw_bars(["2026-12-11", "2026-12-14", "2026-12-15"], [4020.0, 4040.0, 4050.0], prev_close=4000.0),
            # SH600519 omits anchor_date 2026-12-11 and only has 2026-12-15
            "SH600519": make_raw_bars(["2026-12-15"], [1560.0], prev_close=1545.0, volume=2_000_000.0),
        },
        constituents=Constituents(("SH600519",), {"SH600519": "贵州茅台"}, "2026-12-15", "csindex", False),
    )
    info = update_csi300_store(
        target_date="2026-12-15",
        csv_dir=csv_dir,
        qlib_dir=qlib_dir,
        repo_root=tmp_path,
        chain=ProviderChain([prov]),
        allow_snapshot_patch=False,
        run_dump=False,
    )
    assert any("anchor_missing:SH600519@2026-12-11" in w for w in info["warnings"])
    assert (csv_dir / "SH600519.csv").read_bytes() == before_519
    assert info["official_end_date"] == "2026-12-11"
