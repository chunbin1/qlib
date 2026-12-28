"""Unit & integration tests for STAR Market incremental Qlib updater (cn_data_hub) and star_recommend."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
STAR_PICKER_DIR = REPO_ROOT / "star_picker"
# When invoked via `python -m pytest` inside an uncompiled git worktree, CWD/REPO_ROOT on sys.path
# shadows the `.venv` editable finder's compiled `qlib` Cython extensions. Pre-import compiled `qlib`
# while REPO_ROOT is off sys.path, then restore REPO_ROOT so worktree `cn_data_hub` resolves cleanly.
import importlib.machinery

if not any(
    (REPO_ROOT / "qlib" / "data" / "_libs" / f"rolling{ext}").is_file()
    for ext in importlib.machinery.EXTENSION_SUFFIXES
):
    _wt = str(REPO_ROOT.resolve())
    sys.path[:] = [
        p for p in sys.path if p not in ("", ".") and str(Path(p).resolve()) != _wt
    ]
    import qlib  # noqa: F401, E402
    import qlib.data  # noqa: F401, E402
    sys.path.append(_wt)
if str(STAR_PICKER_DIR) not in sys.path:
    sys.path.insert(0, str(STAR_PICKER_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from cn_data_hub.chain import ProviderChain  # noqa: E402
from cn_data_hub.providers.base import Capability, ProviderError  # noqa: E402
from cn_data_hub.providers.fake import FakeProvider, make_raw_bars  # noqa: E402
from cn_data_hub.schema import InstrumentInfo, Snapshot  # noqa: E402
import star_recommend as star_rec  # noqa: E402
import update_star_data as upd  # noqa: E402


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

    data = {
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
    }
    for field, vals in data.items():
        upd._write_bin_atomic(feat_dir / f"{field}.day.bin", start_idx, vals)


def _seed_temp_qlib(tmp_path: Path) -> Path:
    qdir = tmp_path / "cn_data_full"
    (qdir / "calendars").mkdir(parents=True)
    (qdir / "instruments").mkdir(parents=True)
    (qdir / "features").mkdir(parents=True)

    cal = ["2026-11-26", "2026-11-27", "2026-11-30"]
    (qdir / "calendars" / "day.txt").write_text("\n".join(cal) + "\n", encoding="utf-8")

    # Active STAR stocks, 1 delisted STAR stock, 1 non-STAR main board stock
    (qdir / "instruments" / "star_market.txt").write_text(
        "SH688617\t2026-11-26\t2026-11-30\n"
        "SH688981\t2026-11-26\t2026-11-30\n"
        "SH688999\t2026-11-26\t2026-11-27\n",
        encoding="utf-8",
    )
    (qdir / "instruments" / "all.txt").write_text(
        "SH600519\t2026-11-26\t2026-11-30\n"
        "SH688617\t2026-11-26\t2026-11-30\n"
        "SH688981\t2026-11-26\t2026-11-30\n"
        "SH688999\t2026-11-26\t2026-11-27\n",
        encoding="utf-8",
    )
    (qdir / "star_stock_names.json").write_text(
        json.dumps({"SH688617": "惠泰医疗", "SH688981": "中芯国际"}, ensure_ascii=False),
        encoding="utf-8",
    )

    _seed_stock_bins(qdir, "SH688981", 0, [116.50, 134.42, 135.68], factor=0.012060, raw_shares=89_472_585.0)
    _seed_stock_bins(qdir, "SH688617", 0, [276.53, 280.70, 291.31], factor=0.008364, raw_shares=2_362_326.0)
    _seed_stock_bins(qdir, "SH688999", 0, [20.0, 21.0], factor=0.05, raw_shares=500_000.0)
    _seed_stock_bins(qdir, "SH600519", 0, [1500.0, 1510.0, 1505.0], factor=0.2368, raw_shares=2_000_000.0)
    return qdir


class TestStarDataUpdater(unittest.TestCase):
    def test_compute_normalized_bars_exact_units_and_ex_dividend_continuity(self) -> None:
        anchor = {"date": "2026-11-30", "raw_close": 100.0, "factor": 0.01, "adj_scale": 100.0}
        raw_df = pd.DataFrame(
            [
                {
                    "date": "2026-12-01",
                    "open": 101.0,
                    "high": 106.0,
                    "low": 100.0,
                    "close": 105.0,
                    "preclose": 100.0,
                    "volume": 2_000_000.0,
                    "amount": 208_000_000.0,
                    "pctChg": 5.0,
                },
                # Ex-dividend + 2-for-1 split: prev_close=105 -> preclose=50, closes flat at 50 (0% true return)
                {
                    "date": "2026-12-02",
                    "open": 50.0,
                    "high": 51.0,
                    "low": 49.0,
                    "close": 50.0,
                    "preclose": 50.0,
                    "volume": 4_200_000.0,
                    "amount": 210_000_000.0,
                    "pctChg": 0.0,
                },
            ]
        )
        out = upd.compute_normalized_bars(raw_df, anchor)
        self.assertEqual(set(out.keys()), {"2026-12-01", "2026-12-02"})

        d1 = out["2026-12-01"]
        self.assertTrue(math.isclose(d1["factor"], 0.01, rel_tol=1e-6))
        self.assertTrue(math.isclose(d1["close"] / d1["factor"], 105.0, rel_tol=1e-6))
        self.assertTrue(math.isclose(d1["volume"] * d1["factor"], 20_000.0, rel_tol=1e-6))
        self.assertTrue(math.isclose(d1["amount"], 208_000.0, rel_tol=1e-6))
        self.assertTrue(math.isclose((d1["volume"] * d1["vwap"]) / 10.0, d1["amount"], rel_tol=1e-6))

        d2 = out["2026-12-02"]
        self.assertTrue(math.isclose(d2["factor"], 0.01 * (105.0 / 50.0), rel_tol=1e-6))
        self.assertTrue(math.isclose(d2["close"], d1["close"], rel_tol=1e-6))
        self.assertTrue(math.isclose(d2["close"] / d2["factor"], 50.0, rel_tol=1e-6))
        self.assertTrue(math.isclose(d2["adjclose"], d1["adjclose"], rel_tol=1e-6))
        self.assertTrue(math.isclose((d2["volume"] * d2["vwap"]) / 10.0, d2["amount"], rel_tol=1e-6))

    def test_merge_stock_bins_pads_suspended_days_and_overwrites_tencent_patch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qdir = _seed_temp_qlib(Path(td))
            feat_dir = qdir / "features" / "sh688981"
            cal = ["2026-11-26", "2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03"]
            date_to_idx = {d: i for i, d in enumerate(cal)}

            patch_bars = {"2026-12-01": {f: 99.0 for f in upd.BIN_FIELDS}}
            upd.merge_stock_bins(feat_dir, date_to_idx, patch_bars, anchor_cal_idx=2, truncate_after_anchor=False)
            res = upd._read_bin(feat_dir / "close.day.bin")
            assert res is not None
            self.assertEqual(res[0], 0)
            self.assertEqual(len(res[1]), 4)
            self.assertAlmostEqual(float(res[1][3]), 99.0, places=4)

            official_bars = {
                "2026-12-01": {f: 1.70 for f in upd.BIN_FIELDS},
                "2026-12-03": {f: 1.80 for f in upd.BIN_FIELDS},
            }
            upd.merge_stock_bins(feat_dir, date_to_idx, official_bars, anchor_cal_idx=2, truncate_after_anchor=True)
            for field in upd.BIN_FIELDS:
                read_res = upd._read_bin(feat_dir / f"{field}.day.bin")
                assert read_res is not None
                s_i, arr = read_res
                self.assertEqual(s_i, 0)
                self.assertEqual(len(arr), 6)
                self.assertAlmostEqual(float(arr[3]), 1.70, places=4)
                self.assertTrue(np.isnan(arr[4]))
                self.assertAlmostEqual(float(arr[5]), 1.80, places=4)

    def test_update_star_data_preserves_non_star_and_overwrites_snapshot_with_official(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qdir = _seed_temp_qlib(Path(td))
            sh600519_before = {
                p.name: p.read_bytes() for p in sorted((qdir / "features" / "sh600519").glob("*.day.bin"))
            }
            sh688999_before = (qdir / "features" / "sh688999" / "close.day.bin").read_bytes()

            day1_prov = FakeProvider(
                "hithink",
                bars={
                    "SH000300": make_raw_bars(["2026-11-30", "2026-12-01"], [4000.0, 4015.0], prev_close=3990.0),
                    "SH688981": make_raw_bars(
                        ["2026-11-30", "2026-12-01"],
                        [135.68, 140.00],
                        prev_close=134.42,
                        volume=[89_472_585.0, 60_000_000.0],
                        amount=[12_111_028_696.0, 8_340_000_000.0],
                    ),
                    "SH688617": make_raw_bars(
                        ["2026-11-30", "2026-12-01"],
                        [291.31, 300.00],
                        prev_close=280.70,
                        volume=[2_362_326.0, 2_000_000.0],
                        amount=[675_835_303.0, 596_000_000.0],
                    ),
                },
                snapshots={
                    "SH000300": Snapshot("SH000300", "沪深300", "2026-12-02", "20261202150003", 4015.0, 4030.0, 4010.0, 4025.0, 4015.0, 1e8, 4e11, 0.25, True),
                    "SH688981": Snapshot("SH688981", "中芯国际", "2026-12-02", "20261202150003", 140.5, 145.0, 139.0, 144.20, 140.00, 50_000_000.0, 7_150_000_000.0, 3.0, True),
                    "SH688617": Snapshot("SH688617", "惠泰医疗", "2026-12-02", "20261202150003", 301.0, 310.0, 299.0, 306.00, 300.00, 1_800_000.0, 549_000_000.0, 2.0, True),
                },
                universe={
                    "SH688981": InstrumentInfo("SH688981", "中芯国际", "2020-07-16", False, "star"),
                    "SH688617": InstrumentInfo("SH688617", "惠泰医疗", "2021-01-07", False, "star"),
                },
            )

            info = upd.update_star_data(
                target_date="2026-12-02",
                qlib_dir=qdir,
                allow_tencent_patch=True,
                discover_new=False,
                chain=ProviderChain([day1_prov]),
            )

            self.assertEqual(info["latest_date"], "2026-12-02")
            self.assertEqual(info["official_end_date"], "2026-12-01")
            self.assertEqual(info["baostock_latest_date"], "2026-12-01")
            self.assertEqual(info["official_updated_stocks"], 2)
            self.assertTrue(info["tencent_patched_today"])
            self.assertEqual(info["tencent_patched_stocks"], 2)

            # Verify non-STAR SH600519 & delisted SH688999 bins are byte-for-byte untouched
            for fname, raw_bytes in sh600519_before.items():
                self.assertEqual((qdir / "features" / "sh600519" / fname).read_bytes(), raw_bytes)
            self.assertEqual((qdir / "features" / "sh688999" / "close.day.bin").read_bytes(), sh688999_before)

            all_lines = (qdir / "instruments" / "all.txt").read_text(encoding="utf-8").splitlines()
            self.assertIn("SH600519\t2026-11-26\t2026-11-30", all_lines)
            self.assertIn("SH688981\t2026-11-26\t2026-12-02", all_lines)
            self.assertIn("SH688999\t2026-11-26\t2026-11-27", all_lines)

            # Step 2: Final bar for 2026-12-02 arrives with revised close 144.88 -> overwrites snapshot 144.20!
            day2_prov = FakeProvider(
                "hithink",
                bars={
                    "SH000300": make_raw_bars(["2026-12-01", "2026-12-02"], [4015.0, 4025.0], prev_close=4000.0),
                    "SH688981": make_raw_bars(
                        ["2026-12-01", "2026-12-02"],
                        [140.00, 144.88],
                        prev_close=135.68,
                        volume=[60_000_000.0, 51_000_000.0],
                        amount=[8_340_000_000.0, 7_300_000_000.0],
                    ),
                    "SH688617": make_raw_bars(
                        ["2026-12-01", "2026-12-02"],
                        [300.00, 307.50],
                        prev_close=291.31,
                        volume=[2_000_000.0, 1_850_000.0],
                        amount=[596_000_000.0, 565_000_000.0],
                    ),
                },
            )
            info2 = upd.update_star_data(
                target_date="2026-12-02",
                qlib_dir=qdir,
                allow_tencent_patch=True,
                discover_new=False,
                chain=ProviderChain([day2_prov]),
            )

            self.assertEqual(info2["baostock_latest_date"], "2026-12-02")
            self.assertEqual(info2["official_updated_stocks"], 2)
            self.assertFalse(info2["tencent_patched_today"])

            meta_after = upd._load_updater_meta(qdir)
            self.assertEqual(meta_after["patched_dates"], [])
            self.assertEqual(meta_after["official_end_date"], "2026-12-02")

            c_res = upd._read_bin(qdir / "features" / "sh688981" / "close.day.bin")
            f_res = upd._read_bin(qdir / "features" / "sh688981" / "factor.day.bin")
            a_res = upd._read_bin(qdir / "features" / "sh688981" / "amount.day.bin")
            assert c_res and f_res and a_res
            self.assertTrue(math.isclose(float(c_res[1][4] / f_res[1][4]), 144.88, rel_tol=1e-4))
            self.assertTrue(math.isclose(float(a_res[1][4]), 7_300_000.0, rel_tol=1e-4))

            # Verify Qlib D.features reads BOTH updated STAR stocks and untouched SH600519 cleanly!
            import qlib
            from qlib.constant import REG_CN
            from qlib.data import D

            qlib.init(provider_uri=str(qdir), region=REG_CN, kernels=1)
            df_q = D.features(
                ["SH688981", "SH688617", "SH600519"],
                ["$close", "$factor", "$amount", "$volume", "$vwap"],
                start_time="2026-11-26",
                end_time="2026-12-02",
            )
            r_981 = df_q.loc[("SH688981", pd.Timestamp("2026-12-02"))]
            self.assertTrue(math.isclose(float(r_981["$close"] / r_981["$factor"]), 144.88, rel_tol=1e-4))
            self.assertTrue(math.isclose(float(r_981["$amount"]), 7_300_000.0, rel_tol=1e-4))
            r_519 = df_q.loc[("SH600519", pd.Timestamp("2026-11-30"))]
            self.assertTrue(math.isclose(float(r_519["$close"] / r_519["$factor"]), 1505.0, rel_tol=1e-4))

    def test_dec14_regression_chains_snapshot_from_patched_bar(self) -> None:
        """2026-12-14 regression: official_end=12-10, patched=[12-11], finals down ->
        12-14 snapshot with pre_close==12-11 close MUST succeed (anchoring on last written bar).
        """
        with tempfile.TemporaryDirectory() as td:
            qdir = _seed_temp_qlib(Path(td))
            cal = ["2026-11-26", "2026-11-27", "2026-12-10", "2026-12-11"]
            upd._write_calendar(qdir, cal)
            _seed_stock_bins(qdir, "SH688981", 0, [116.5, 134.42, 135.68, 141.00], factor=0.012060, raw_shares=89_472_585.0)
            _seed_stock_bins(qdir, "SH688617", 0, [276.53, 280.70, 291.31, 302.50], factor=0.008364, raw_shares=2_362_326.0)
            upd._write_instruments_file(
                qdir / "instruments" / "star_market.txt",
                [("SH688617", "2026-11-26", "2026-12-11"), ("SH688981", "2026-11-26", "2026-12-11")],
            )
            upd._save_updater_meta(qdir, {"official_end_date": "2026-12-10", "patched_dates": ["2026-12-11"]})

            bars_down = FakeProvider(
                "hithink", capabilities=[Capability.BARS], raise_on={"fetch_bars": ProviderError("down")}
            )
            snap_ok = FakeProvider(
                "tencent",
                capabilities=[Capability.SNAPSHOT],
                snapshots={
                    "SH000300": Snapshot("SH000300", "沪深300", "2026-12-14", "20261214150003", 4000.0, 4020.0, 3990.0, 4010.0, 4005.0, 1e8, 4e11, 0.12, True),
                    "SH688981": Snapshot("SH688981", "中芯国际", "2026-12-14", "20261214150003", 141.5, 145.0, 140.0, 143.5, 141.00, 50_000_000.0, 7_150_000_000.0, 1.77, True),
                    "SH688617": Snapshot("SH688617", "惠泰医疗", "2026-12-14", "20261214150003", 303.0, 310.0, 301.0, 308.0, 302.50, 2_000_000.0, 612_000_000.0, 1.82, True),
                },
            )
            info = upd.update_star_data(
                target_date="2026-12-14",
                qlib_dir=qdir,
                allow_tencent_patch=True,
                chain=ProviderChain([bars_down, snap_ok]),
            )
            self.assertEqual(info["latest_date"], "2026-12-14")
            self.assertTrue(info["tencent_patched_today"])
            self.assertEqual(info["tencent_patched_stocks"], 2)

    def test_new_ipo_added_with_5_day_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qdir = _seed_temp_qlib(Path(td))
            dates_ipo = ["2026-11-26", "2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]

            prov = FakeProvider(
                "hithink",
                bars={
                    "SH000300": make_raw_bars(dates_ipo, [4000.0] * len(dates_ipo), prev_close=4000.0),
                    "SH688888": make_raw_bars(dates_ipo, [50.0 + i for i in range(len(dates_ipo))], volume=1_000_000.0),
                },
                universe={
                    "SH688981": InstrumentInfo("SH688981", "中芯国际", "2020-07-16", False, "star"),
                    "SH688617": InstrumentInfo("SH688617", "惠泰医疗", "2021-01-07", False, "star"),
                    "SH688888": InstrumentInfo("SH688888", "测试新股", "2026-11-26", False, "star"),
                },
            )
            info = upd.update_star_data(
                target_date="2026-12-04",
                qlib_dir=qdir,
                allow_tencent_patch=False,
                discover_new=True,
                chain=ProviderChain([prov]),
            )

            self.assertEqual(info["new_stocks_added"], 1)
            star_lines = (qdir / "instruments" / "star_market.txt").read_text(encoding="utf-8").splitlines()
            all_lines = (qdir / "instruments" / "all.txt").read_text(encoding="utf-8").splitlines()
            self.assertIn("SH688888\t2026-11-26\t2026-12-04", all_lines)
            self.assertIn("SH688888\t2026-12-03\t2026-12-04", star_lines)
            c_res = upd._read_bin(qdir / "features" / "sh688888" / "close.day.bin")
            f_res = upd._read_bin(qdir / "features" / "sh688888" / "factor.day.bin")
            assert c_res and f_res
            self.assertAlmostEqual(float(c_res[1][0]), 1.0, places=5)
            self.assertTrue(math.isclose(float(c_res[1][-1] / f_res[1][-1]), 56.0, rel_tol=1e-4))

    def test_all_providers_down_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qdir = _seed_temp_qlib(Path(td))
            down_prov = FakeProvider(
                "hithink",
                raise_on={
                    "fetch_bars": ProviderError("bars down"),
                    "fetch_snapshots": ProviderError("snap down"),
                    "fetch_trading_days": ProviderError("cal down"),
                },
            )
            with self.assertRaisesRegex(RuntimeError, "未能补齐"):
                upd.update_star_data(
                    target_date="2026-12-05",
                    qlib_dir=qdir,
                    allow_tencent_patch=True,
                    chain=ProviderChain([down_prov]),
                )

    def test_tencent_patch_skips_pre_close_intraday_timestamp(self) -> None:
        self.assertFalse(upd._is_post_close_timestamp("20261211143000"))
        self.assertFalse(upd._is_post_close_timestamp("20261211145959"))
        self.assertTrue(upd._is_post_close_timestamp("20261211150000"))
        self.assertTrue(upd._is_post_close_timestamp("20261211161403"))

    def test_tencent_patch_rejects_short_or_malformed_timestamp(self) -> None:
        self.assertFalse(upd._is_post_close_timestamp(""))
        self.assertFalse(upd._is_post_close_timestamp(None))  # type: ignore[arg-type]
        self.assertFalse(upd._is_post_close_timestamp("20261211"))
        self.assertFalse(upd._is_post_close_timestamp("20261211150"))
        self.assertFalse(upd._is_post_close_timestamp("20261211abc5000"))
        self.assertFalse(upd._is_post_close_timestamp("20261211-1500"))

    def test_suspended_stock_stays_active_and_resumes_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qdir = _seed_temp_qlib(Path(td))

            prov1 = FakeProvider(
                "hithink",
                bars={
                    "SH000300": make_raw_bars(["2026-11-30", "2026-12-01"], [4000.0, 4015.0], prev_close=3990.0),
                    "SH688981": make_raw_bars(["2026-11-30", "2026-12-01"], [135.68, 140.00], prev_close=134.42, volume=60_000_000.0),
                    # SH688617 suspended on 2026-12-01 -> only 2026-11-30 bar present
                    "SH688617": make_raw_bars(["2026-11-30"], [291.31], prev_close=280.70, volume=2_362_326.0),
                },
            )
            upd.update_star_data(
                target_date="2026-12-01", qlib_dir=qdir, allow_tencent_patch=False, chain=ProviderChain([prov1])
            )

            star_rows = dict((c, e) for c, _, e in upd._read_instruments_file(qdir / "instruments" / "star_market.txt"))
            self.assertEqual(star_rows["SH688617"], "2026-12-01")
            c_617 = upd._read_bin(qdir / "features" / "sh688617" / "close.day.bin")
            assert c_617 is not None
            self.assertEqual(len(c_617[1]), 4)
            self.assertTrue(np.isnan(c_617[1][3]))

            # Day 2: SH688617 resumes trading
            prov2 = FakeProvider(
                "hithink",
                bars={
                    "SH000300": make_raw_bars(["2026-12-01", "2026-12-02"], [4015.0, 4025.0], prev_close=4000.0),
                    "SH688981": make_raw_bars(["2026-12-01", "2026-12-02"], [140.00, 144.88], prev_close=135.68, volume=51_000_000.0),
                    "SH688617": make_raw_bars(["2026-11-30", "2026-12-02"], [291.31, 298.00], prev_close=280.70, volume=2_100_000.0),
                },
            )
            upd.update_star_data(
                target_date="2026-12-02", qlib_dir=qdir, allow_tencent_patch=False, chain=ProviderChain([prov2])
            )

            star_rows2 = dict((c, e) for c, _, e in upd._read_instruments_file(qdir / "instruments" / "star_market.txt"))
            self.assertEqual(star_rows2["SH688617"], "2026-12-02")
            c_617_2 = upd._read_bin(qdir / "features" / "sh688617" / "close.day.bin")
            f_617_2 = upd._read_bin(qdir / "features" / "sh688617" / "factor.day.bin")
            assert c_617_2 and f_617_2
            self.assertEqual(len(c_617_2[1]), 5)
            self.assertTrue(np.isnan(c_617_2[1][3]))
            self.assertTrue(math.isclose(float(c_617_2[1][4] / f_617_2[1][4]), 298.00, rel_tol=1e-4))

    def test_partial_provider_failure_preserves_progress_and_retries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qdir = _seed_temp_qlib(Path(td))
            upd._write_calendar(qdir, ["2026-11-26", "2026-11-27", "2026-11-30", "2026-12-01"])
            upd._save_updater_meta(qdir, {"official_end_date": "2026-11-30", "patched_dates": ["2026-12-01"]})

            prov_fail = FakeProvider(
                "hithink",
                bars={
                    "SH000300": make_raw_bars(["2026-11-30", "2026-12-01"], [4000.0, 4015.0], prev_close=3990.0),
                    "SH688981": make_raw_bars(["2026-11-30", "2026-12-01"], [135.68, 140.00], prev_close=134.42, volume=60_000_000.0),
                },
                fail_codes={"SH688617": "transient timeout"},
            )
            upd.update_star_data(
                target_date="2026-12-01", qlib_dir=qdir, allow_tencent_patch=False, chain=ProviderChain([prov_fail])
            )

            meta1 = upd._load_updater_meta(qdir)
            self.assertEqual(meta1["official_end_date"], "2026-11-30")
            self.assertEqual(meta1["patched_dates"], ["2026-12-01"])
            self.assertEqual(meta1["failed_codes"], ["SH688617"])
            star_rows1 = dict((c, e) for c, _, e in upd._read_instruments_file(qdir / "instruments" / "star_market.txt"))
            self.assertEqual(star_rows1["SH688981"], "2026-12-01")
            self.assertEqual(star_rows1["SH688617"], "2026-11-30")

            # Retry run: SH688617 succeeds -> recovers, official_end_date advances, patched_dates cleared
            prov_ok = FakeProvider(
                "hithink",
                bars={
                    "SH000300": make_raw_bars(["2026-11-30", "2026-12-01"], [4000.0, 4015.0], prev_close=3990.0),
                    "SH688981": make_raw_bars(["2026-11-30", "2026-12-01"], [135.68, 140.00], prev_close=134.42, volume=60_000_000.0),
                    "SH688617": make_raw_bars(["2026-11-30", "2026-12-01"], [291.31, 300.00], prev_close=280.70, volume=2_000_000.0),
                },
            )
            upd.update_star_data(
                target_date="2026-12-01", qlib_dir=qdir, allow_tencent_patch=False, chain=ProviderChain([prov_ok])
            )

            meta2 = upd._load_updater_meta(qdir)
            self.assertEqual(meta2["official_end_date"], "2026-12-01")
            self.assertEqual(meta2["patched_dates"], [])
            self.assertEqual(meta2["failed_codes"], [])
            star_rows2 = dict((c, e) for c, _, e in upd._read_instruments_file(qdir / "instruments" / "star_market.txt"))
            self.assertEqual(star_rows2["SH688617"], "2026-12-01")

    def test_sh689_pending_ipo_tracked_and_promoted_after_5_days(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qdir = _seed_temp_qlib(Path(td))
            dates_phase1 = ["2026-11-26", "2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02"]
            ipo_dates_phase1 = ["2026-11-30", "2026-12-01", "2026-12-02"]

            prov1 = FakeProvider(
                "hithink",
                bars={
                    "SH000300": make_raw_bars(dates_phase1, [4000.0] * len(dates_phase1), prev_close=4000.0),
                    "SH689001": make_raw_bars(ipo_dates_phase1, [30.0, 31.0, 32.0], volume=1_000_000.0),
                },
                universe={
                    "SH688981": InstrumentInfo("SH688981", "中芯国际", "2020-07-16", False, "star"),
                    "SH688617": InstrumentInfo("SH688617", "惠泰医疗", "2021-01-07", False, "star"),
                    "SH689001": InstrumentInfo("SH689001", "科创689新股", "2026-11-30", False, "star"),
                },
            )
            info1 = upd.update_star_data(
                target_date="2026-12-02",
                qlib_dir=qdir,
                allow_tencent_patch=False,
                discover_new=True,
                chain=ProviderChain([prov1]),
            )

            self.assertEqual(info1["new_stocks_added"], 0)
            star_codes1 = {c for c, _, _ in upd._read_instruments_file(qdir / "instruments" / "star_market.txt")}
            all_codes1 = {c for c, _, _ in upd._read_instruments_file(qdir / "instruments" / "all.txt")}
            self.assertNotIn("SH689001", star_codes1)
            self.assertIn("SH689001", all_codes1)
            meta1 = upd._load_updater_meta(qdir)
            self.assertEqual(meta1["pending_ipos"], {"SH689001": "2026-11-30"})

            # Phase 2: 3 more trading days arrive (6 bars total > 5), discover_new=False -> promoted from pending_ipos
            dates_phase2 = dates_phase1 + ["2026-12-03", "2026-12-04", "2026-12-07"]
            ipo_dates_phase2 = ipo_dates_phase1 + ["2026-12-03", "2026-12-04", "2026-12-07"]
            prov2 = FakeProvider(
                "hithink",
                bars={
                    "SH000300": make_raw_bars(dates_phase2, [4000.0] * len(dates_phase2), prev_close=4000.0),
                    "SH689001": make_raw_bars(ipo_dates_phase2, [30.0 + i for i in range(len(ipo_dates_phase2))], volume=1_000_000.0),
                },
            )
            info2 = upd.update_star_data(
                target_date="2026-12-07",
                qlib_dir=qdir,
                allow_tencent_patch=False,
                discover_new=False,
                chain=ProviderChain([prov2]),
            )

            self.assertEqual(info2["new_stocks_added"], 1)
            star_lines2 = (qdir / "instruments" / "star_market.txt").read_text(encoding="utf-8").splitlines()
            all_lines2 = (qdir / "instruments" / "all.txt").read_text(encoding="utf-8").splitlines()
            self.assertIn("SH689001\t2026-12-07\t2026-12-07", star_lines2)
            self.assertIn("SH689001\t2026-11-30\t2026-12-07", all_lines2)
            meta2 = upd._load_updater_meta(qdir)
            self.assertEqual(meta2["pending_ipos"], {})

    def test_fetch_star50_respects_skip_fetch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_file = Path(td) / "sh000688.csv"
            csv_file.write_text(
                "date,open,close,high,low,volume\n"
                "2026-12-09,1370,1381.0,1390,1365,1000\n"
                "2026-12-10,1382,1394.81,1400,1380,1100\n",
                encoding="utf-8",
            )
            with (
                patch.object(star_rec, "SH000688_CSV", csv_file),
                patch.object(star_rec.urllib.request, "urlopen", side_effect=AssertionError("must not fetch network")),
            ):
                info = star_rec.fetch_star50_latest(skip_fetch=True)
            self.assertEqual(info["date"], "2026-12-10")
            self.assertEqual(info["close"], 1394.81)
            self.assertEqual(info["change_pct"], 1.0)

    def test_failed_new_ipo_registered_in_pending_ipos_and_retried(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qdir = _seed_temp_qlib(Path(td))
            dates_phase1 = ["2026-11-26", "2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]

            prov_fail = FakeProvider(
                "hithink",
                bars={"SH000300": make_raw_bars(dates_phase1, [4000.0] * len(dates_phase1), prev_close=4000.0)},
                fail_codes={"SH688100": "transient ipo fetch timeout"},
                universe={
                    "SH688981": InstrumentInfo("SH688981", "中芯国际", "2020-07-16", False, "star"),
                    "SH688617": InstrumentInfo("SH688617", "惠泰医疗", "2021-01-07", False, "star"),
                    "SH688100": InstrumentInfo("SH688100", "失败新股", "2026-11-26", False, "star"),
                },
            )
            upd.update_star_data(
                target_date="2026-12-04",
                qlib_dir=qdir,
                allow_tencent_patch=False,
                discover_new=True,
                chain=ProviderChain([prov_fail]),
            )

            meta1 = upd._load_updater_meta(qdir)
            self.assertEqual(meta1["official_end_date"], "2026-11-30")
            self.assertEqual(meta1["failed_codes"], ["SH688100"])
            self.assertIn("SH688100", meta1["pending_ipos"])
            self.assertEqual(meta1["last_discovery_date"], "2026-12-04")

            # Next run with discover_new=False (< 7 days): pending_ipos triggers retry
            prov_ok = FakeProvider(
                "hithink",
                bars={
                    "SH000300": make_raw_bars(dates_phase1, [4000.0] * len(dates_phase1), prev_close=4000.0),
                    "SH688100": make_raw_bars(dates_phase1, [40.0 + i for i in range(len(dates_phase1))], volume=1_000_000.0),
                },
            )
            info2 = upd.update_star_data(
                target_date="2026-12-04",
                qlib_dir=qdir,
                allow_tencent_patch=False,
                discover_new=False,
                chain=ProviderChain([prov_ok]),
            )

            self.assertEqual(info2["new_stocks_added"], 1)
            meta2 = upd._load_updater_meta(qdir)
            self.assertEqual(meta2["official_end_date"], "2026-12-04")
            self.assertEqual(meta2["failed_codes"], [])
            self.assertEqual(meta2["pending_ipos"], {})
            star_codes2 = {c for c, _, _ in upd._read_instruments_file(qdir / "instruments" / "star_market.txt")}
            self.assertIn("SH688100", star_codes2)

    def test_missing_anchor_recorded_in_failed_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qdir = _seed_temp_qlib(Path(td))
            (qdir / "features" / "sh688617" / "close.day.bin").unlink()

            prov = FakeProvider(
                "hithink",
                bars={
                    "SH000300": make_raw_bars(["2026-11-30", "2026-12-01"], [4000.0, 4015.0], prev_close=3990.0),
                    "SH688981": make_raw_bars(["2026-11-30", "2026-12-01"], [135.68, 140.00], prev_close=134.42, volume=60_000_000.0),
                },
            )
            upd.update_star_data(
                target_date="2026-12-01", qlib_dir=qdir, allow_tencent_patch=False, chain=ProviderChain([prov])
            )

            meta = upd._load_updater_meta(qdir)
            self.assertEqual(meta["failed_codes"], ["SH688617"])
            self.assertEqual(meta["official_end_date"], "2026-11-30")
            star_rows = dict((c, e) for c, _, e in upd._read_instruments_file(qdir / "instruments" / "star_market.txt"))
            self.assertEqual(star_rows["SH688981"], "2026-12-01")
            self.assertEqual(star_rows["SH688617"], "2026-11-30")

    def test_nan_ma_defaults_to_neutral_and_writes_null_meta(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            qdir = _seed_temp_qlib(root)
            models_dir = root / "models"
            models_dir.mkdir()
            (models_dir / "model_meta.json").write_text(json.dumps({"version": "test-v1"}), encoding="utf-8")
            (models_dir / "lgb_dual20_pure_5d_features.json").write_text(json.dumps(["f1"]), encoding="utf-8")
            (models_dir / "lgb_star_plus_5d_features.json").write_text(json.dumps(["f1"]), encoding="utf-8")
            (models_dir / "lgb_dual20_pure_5d.txt").write_text("dummy", encoding="utf-8")
            (models_dir / "lgb_star_plus_5d.txt").write_text("dummy", encoding="utf-8")

            target_ts = pd.Timestamp("2026-11-30")
            idx = pd.MultiIndex.from_tuples(
                [(target_ts, "SH688617"), (target_ts, "SH688981")],
                names=["datetime", "instrument"],
            )
            fake_panel = pd.DataFrame({"f1": [0.1, 0.2]}, index=idx)

            class _FakeBooster:
                def __init__(self, model_file: str) -> None:
                    self.model_file = model_file

                def predict(self, df: pd.DataFrame) -> np.ndarray:
                    return np.linspace(0.1, 0.9, len(df))

            out_dir = root / "out"
            orig_qlib_init = star_rec.qlib.init
            with (
                patch.object(star_rec.qlib, "init", side_effect=lambda *a, **kw: orig_qlib_init(*a, **{**kw, "kernels": 1})),
                patch.object(star_rec.lgb_exp, "load_panel", return_value=(fake_panel, ["f1"])),
                patch.object(star_rec.lgb, "Booster", side_effect=_FakeBooster),
                patch.object(star_rec, "score_tr_5d", return_value=None),
                patch.object(star_rec, "fetch_star50_latest", return_value={"date": "2026-11-30", "close": 1000.0, "change_pct": 0.5}),
            ):
                star_rec.generate_picks(
                    out_dir,
                    target_date="2026-11-30",
                    skip_fetch=True,
                    qlib_dir=qdir,
                    models_dir=models_dir,
                )

            meta_text = (out_dir / "picks_2026-11-30.meta.json").read_text(encoding="utf-8")
            self.assertNotIn("NaN", meta_text)
            meta = json.loads(meta_text)
            self.assertEqual(meta["regime"], "neutral")
            self.assertEqual(meta["target_exposure"], 0.50)
            self.assertIsNone(meta["ew_ma20"])
            self.assertIsNone(meta["ew_ma60"])
            self.assertIsNone(meta["ew_vs_ma20_pct"])
            self.assertIsNone(meta["ew_vs_ma60_pct"])


if __name__ == "__main__":
    unittest.main()
