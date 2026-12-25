"""TDD unit tests for US Hub v1 6 leveraged ETFs backfill & Vanguard shard mapping."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

try:
    import qlib as _compiled_qlib  # noqa: F401
except Exception:
    pass

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

import pandas as pd
import pytest


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_daily_csv(path: Path, dates_ymd: list[str], base_px: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = ["date,open,high,low,close,volume"]
    for i, d in enumerate(dates_ymd):
        px = round(base_px + i * 1.25, 4)
        rows.append(f"{d},{px - 0.5:.4f},{px + 1.0:.4f},{px - 1.0:.4f},{px:.4f},{1000000 + i * 1000}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_vanguard_etfs_excluded_from_univ_mask_and_mapped_in_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from us_apex import daily_refresh as apex_dr
    from us_apex.daily_refresh import LEVERAGED_ETFS, MACRO_ETFS, backfill_wide_etf_columns
    from us_data_hub.v1.hub import CENTURION_FILE_MAP, build_us_hub, verify_us_manifest

    mod_01 = _load_module("us_apex_01", REPO_ROOT / "us_apex" / "01_build_universe_and_news_input.py")

    expected_etfs = ("UGL", "QLD", "SSO", "TQQQ", "UPRO", "TNA")
    assert tuple(LEVERAGED_ETFS) == expected_etfs
    for sym in expected_etfs:
        assert sym in MACRO_ETFS
        assert sym in mod_01.MACRO_ETFS

    assert (
        CENTURION_FILE_MAP["vanguard_intraday_signals.parquet"]
        == "gold/us_centurion/vanguard_intraday_signals.parquet"
    )
    assert (
        CENTURION_FILE_MAP["vanguard_model_meta.json"]
        == "gold/us_centurion/vanguard_model_meta.json"
    )

    # Set up isolated sandbox wide_* matrices and lagging ETF CSVs
    apex_dir = tmp_path / "us_apex_cache"
    cent_dir = tmp_path / "us_centurion_cache"
    cbq_data = tmp_path / "cbq_data"
    hub_dir = tmp_path / "us_hub_v1"
    apex_dir.mkdir(parents=True)
    cent_dir.mkdir(parents=True)
    (cbq_data / "ib").mkdir(parents=True)

    cal = pd.to_datetime(["2026-12-11", "2026-12-14", "2026-12-15"])
    base_price_df = pd.DataFrame(
        {"SPY": [600.0, 603.0, 605.0], "AAPL": [240.0, 242.0, 245.0]},
        index=cal,
    )
    for field, offset in (("open", -0.5), ("high", 1.5), ("low", -1.5), ("close", 0.0)):
        (base_price_df + offset).to_parquet(apex_dir / f"wide_{field}.parquet", index=True)
    pd.DataFrame({"SPY": [5e7, 5.2e7, 5.1e7], "AAPL": [4e7, 4.1e7, 4.3e7]}, index=cal).to_parquet(
        apex_dir / "wide_vol.parquet", index=True
    )
    mask_df = pd.DataFrame({"SPY": [False, False, False], "AAPL": [True, True, True]}, index=cal)
    for mask_name in ("wide_spx_mask", "wide_ndx_mask", "wide_univ_mask"):
        mask_df.to_parquet(apex_dir / f"{mask_name}.parquet", index=True)

    # TQQQ is already fresh up to 20261215; the other 5 lag at 20261211 and must trigger refresh
    _write_daily_csv(cbq_data / "ib" / "TQQQ_1d_20y.csv", ["20261211", "20261214", "20261215"], 80.0)
    stale_etfs = ("UGL", "QLD", "SSO", "UPRO", "TNA")
    for idx, sym in enumerate(stale_etfs):
        _write_daily_csv(cbq_data / "ib" / f"{sym}_1d_10y.csv", ["20261211"], 50.0 + idx * 10.0)

    fetched_calls: list[tuple[str, str]] = []

    def _fake_refresh(sym: str, target_ymd: str, data_dir: Path) -> None:
        fetched_calls.append((sym, target_ymd))
        _write_daily_csv(
            data_dir / "ib" / f"{sym}_1d_20y.csv",
            ["20261211", "20261214", "20261215"],
            50.0,
        )

    monkeypatch.setattr(apex_dr, "_refresh_etf_daily_csv", _fake_refresh)

    status = backfill_wide_etf_columns(apex_dir, cbq_data)
    assert set(status.keys()) == set(expected_etfs)
    for sym in expected_etfs:
        assert status[sym] == "2026-12-15"
    # TQQQ was already at 20261215 so only the 5 stale ETFs should have been refreshed
    assert {s for s, _ in fetched_calls} == set(stale_etfs)

    # Verify wide price/vol matrices and strict False masks
    for field in ("open", "high", "low", "close", "vol"):
        wdf = pd.read_parquet(apex_dir / f"wide_{field}.parquet")
        assert list(wdf.index) == list(cal)
        for sym in expected_etfs:
            assert sym in wdf.columns
            assert wdf[sym].notna().all()
            assert (wdf[sym] > 0).all()

    for mask_name in ("wide_spx_mask", "wide_ndx_mask", "wide_univ_mask"):
        mdf = pd.read_parquet(apex_dir / f"{mask_name}.parquet")
        assert list(mdf.index) == list(cal)
        assert mdf["AAPL"].all()
        assert not mdf["SPY"].any()
        for sym in expected_etfs:
            assert sym in mdf.columns
            assert mdf[sym].dtype == bool
            assert not bool(mdf[sym].any()), f"{sym} leaked into {mask_name}!"

    # Verify US Hub v1 maps vanguard_intraday_signals.parquet & vanguard_model_meta.json cleanly
    pd.DataFrame(
        {
            "d": ["20261215"],
            "sym": ["AAPL"],
            "side": ["LONG"],
            "open_0940": [244.5],
            "ret_exec": [0.012],
            "prio": [3.5],
            "ml_z": [0.8],
            "gap": [-0.02],
            "gap_z": [-1.2],
            "dv20": [8e7],
            "leg_tag": ["L_DipHammer"],
            "stop_pct": [0.03],
            "trail_arm_pct": [0.02],
            "trail_giveback": [0.45],
        }
    ).to_parquet(cent_dir / "vanguard_intraday_signals.parquet", index=False)
    (cent_dir / "vanguard_model_meta.json").write_text(
        json.dumps({"folds": 18, "embargo_td": 15}), encoding="utf-8"
    )

    hub_res = build_us_hub(hub_dir, apex_cache=apex_dir, centurion_cache=cent_dir, use_lock=False)
    assert hub_res["ok"] is True
    assert (hub_dir / "gold" / "us_centurion" / "vanguard_intraday_signals.parquet").is_file()
    assert (hub_dir / "gold" / "us_centurion" / "vanguard_model_meta.json").is_file()
    assert (hub_dir / "views" / "us_centurion_cache" / "vanguard_intraday_signals.parquet").is_symlink()
    assert (hub_dir / "views" / "us_centurion_cache" / "vanguard_model_meta.json").is_symlink()
    v_res = verify_us_manifest(hub_dir)
    assert v_res["ok"] is True
