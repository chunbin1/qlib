"""Unit tests for cn_data_hub migration, local+snapshot fallback, and raw-VWAP invariant in csi300_recommend.py."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

PICKER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PICKER_DIR.parent
if str(PICKER_DIR) not in sys.path:
    sys.path.insert(0, str(PICKER_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from cn_data_hub.chain import ProviderChain  # noqa: E402
from cn_data_hub.pipelines import csi300_csv  # noqa: E402
from cn_data_hub.providers.base import Capability, ProviderError  # noqa: E402
from cn_data_hub.providers.fake import FakeProvider, make_raw_bars  # noqa: E402
from cn_data_hub.schema import Constituents, Snapshot  # noqa: E402
import csi300_recommend as rec  # noqa: E402


def _write_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


class TestCsi300HubMigration(unittest.TestCase):
    def test_update_falls_back_to_local_constituents_and_snapshot_when_bars_down(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            csv_dir = tmp_path / "csv"
            qlib_dir = tmp_path / "qlib"
            (qlib_dir / "instruments").mkdir(parents=True)
            (qlib_dir / "calendars").mkdir(parents=True)
            csv_dir.mkdir(parents=True)

            _write_csv(
                csv_dir / "SH000300.csv",
                [
                    {"date": "2026-12-03", "open": 4050.0, "high": 4070.0, "low": 4040.0, "close": 4060.0, "volume": 1e8, "vwap": 4055.0, "factor": 1.0},
                    {"date": "2026-12-04", "open": 4050.0, "high": 4060.0, "low": 4000.0, "close": 4005.79, "volume": 1e8, "vwap": 4020.0, "factor": 1.0},
                ],
            )
            _write_csv(
                csv_dir / "SH600519.csv",
                [
                    {"date": "2026-12-03", "open": 1500.0, "high": 1510.0, "low": 1490.0, "close": 1505.0, "volume": 1e6, "vwap": 1502.0, "factor": 1.0},
                    {"date": "2026-12-04", "open": 1505.0, "high": 1520.0, "low": 1495.0, "close": 1510.0, "volume": 1e6, "vwap": 1508.0, "factor": 1.0},
                ],
            )
            (csv_dir / ".tencent_patched.json").write_text(json.dumps({"dates": ["2026-12-04"]}), encoding="utf-8")
            (qlib_dir / "instruments" / "csi300.txt").write_text(
                "SH600519\t2015-01-05\t2026-12-04\nSH600000\t2015-01-05\t2024-06-01\n",
                encoding="utf-8",
            )
            (qlib_dir / "stock_names.json").write_text(json.dumps({"SH600519": "贵州茅台"}), encoding="utf-8")

            bars_down = FakeProvider(
                "hithink",
                capabilities=[Capability.BARS, Capability.CONSTITUENTS],
                raise_on={
                    "fetch_bars": ProviderError("bars unavailable"),
                    "fetch_constituents": ProviderError("csindex unavailable"),
                },
            )
            snap_ok = FakeProvider(
                "tencent",
                capabilities=[Capability.SNAPSHOT],
                snapshots={
                    "SH000300": Snapshot("SH000300", "沪深300", "2026-12-07", "20261207150000", 4010.0, 4040.0, 4000.0, 4030.0, 4005.79, 1.2e8, 5.0e11, 0.60, True),
                    "SH600519": Snapshot("SH600519", "贵州茅台", "2026-12-07", "20261207150000", 1515.0, 1530.0, 1510.0, 1525.0, 1510.0, 1.1e6, 1.67e9, 0.99, True),
                },
            )

            def fake_run(cmd, **kwargs):
                (qlib_dir / "calendars" / "day.txt").write_text("2026-12-03\n2026-12-04\n2026-12-07\n", encoding="utf-8")
                return SimpleNamespace(returncode=0)

            with patch.object(csi300_csv.subprocess, "run", side_effect=fake_run):
                info = rec.update_csi300_data(
                    target_date="2026-12-07",
                    csv_dir=csv_dir,
                    qlib_dir=qlib_dir,
                    repo_root=tmp_path,
                    allow_tencent_patch=True,
                    chain=ProviderChain([bars_down, snap_ok]),
                )

            self.assertEqual(info["latest_date"], "2026-12-07")
            self.assertTrue(info["tencent_patched_today"])
            self.assertEqual(info["tencent_patched_stocks"], 2)
            self.assertTrue(info["constituents_stale"])
            self.assertIn("2026-12-07", pd.read_csv(csv_dir / "SH600519.csv")["date"].tolist())
            patched_meta = json.loads((csv_dir / ".tencent_patched.json").read_text(encoding="utf-8"))
            self.assertEqual(set(patched_meta["dates"]), {"2026-12-04", "2026-12-07"})
            inst_text = (qlib_dir / "instruments" / "csi300.txt").read_text(encoding="utf-8")
            self.assertIn("SH600519\t2015-01-05\t2026-12-07", inst_text)

    def test_update_raises_when_bars_down_and_snapshot_continuity_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            csv_dir = tmp_path / "csv"
            qlib_dir = tmp_path / "qlib"
            (qlib_dir / "instruments").mkdir(parents=True)
            (qlib_dir / "calendars").mkdir(parents=True)
            csv_dir.mkdir(parents=True)

            _write_csv(
                csv_dir / "SH000300.csv",
                [{"date": "2026-12-04", "open": 4050.0, "high": 4060.0, "low": 4000.0, "close": 4005.79, "volume": 1e8, "vwap": 4020.0, "factor": 1.0}],
            )
            (qlib_dir / "instruments" / "csi300.txt").write_text("SH600519\t2015-01-05\t2026-12-04\n", encoding="utf-8")

            bars_down = FakeProvider(
                "hithink",
                capabilities=[Capability.BARS, Capability.CONSTITUENTS],
                raise_on={"fetch_bars": ProviderError("down"), "fetch_constituents": ProviderError("down")},
            )
            snap_bad = FakeProvider(
                "tencent",
                capabilities=[Capability.SNAPSHOT],
                snapshots={
                    "SH000300": Snapshot("SH000300", "沪深300", "2026-12-07", "20261207150000", 4200.0, 4250.0, 4190.0, 4240.0, 4200.0, 1.2e8, 5.0e11, 0.95, True)
                },
            )

            with self.assertRaisesRegex(RuntimeError, "未能补齐"):
                rec.update_csi300_data(
                    target_date="2026-12-07",
                    csv_dir=csv_dir,
                    qlib_dir=qlib_dir,
                    repo_root=tmp_path,
                    allow_tencent_patch=True,
                    chain=ProviderChain([bars_down, snap_bad]),
                )

    def test_update_raises_when_bars_down_and_snapshot_date_is_stale(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            csv_dir = tmp_path / "csv"
            qlib_dir = tmp_path / "qlib"
            (qlib_dir / "instruments").mkdir(parents=True)
            (qlib_dir / "calendars").mkdir(parents=True)
            csv_dir.mkdir(parents=True)

            _write_csv(
                csv_dir / "SH000300.csv",
                [{"date": "2026-12-04", "open": 4050.0, "high": 4060.0, "low": 4000.0, "close": 4005.79, "volume": 1e8, "vwap": 4020.0, "factor": 1.0}],
            )
            (qlib_dir / "instruments" / "csi300.txt").write_text("SH600519\t2015-01-05\t2026-12-04\n", encoding="utf-8")

            bars_down = FakeProvider(
                "hithink",
                capabilities=[Capability.BARS, Capability.CONSTITUENTS],
                raise_on={"fetch_bars": ProviderError("down"), "fetch_constituents": ProviderError("down")},
            )
            snap_stale = FakeProvider(
                "tencent",
                capabilities=[Capability.SNAPSHOT],
                snapshots={
                    "SH000300": Snapshot("SH000300", "沪深300", "2026-12-04", "20261204150000", 4050.0, 4060.0, 4000.0, 4005.79, 4060.0, 1e8, 5.0e11, -1.33, True)
                },
            )

            with self.assertRaisesRegex(RuntimeError, "未能补齐"):
                rec.update_csi300_data(
                    target_date="2026-12-07",
                    csv_dir=csv_dir,
                    qlib_dir=qlib_dir,
                    repo_root=tmp_path,
                    allow_tencent_patch=True,
                    chain=ProviderChain([bars_down, snap_stale]),
                )

    def test_update_does_not_remap_mid_incremental_error_to_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            csv_dir = tmp_path / "csv"
            qlib_dir = tmp_path / "qlib"
            (qlib_dir / "instruments").mkdir(parents=True)
            (qlib_dir / "calendars").mkdir(parents=True)
            csv_dir.mkdir(parents=True)

            _write_csv(
                csv_dir / "SH000300.csv",
                [{"date": "2026-12-04", "open": 4050.0, "high": 4060.0, "low": 4000.0, "close": 4005.79, "volume": 1e8, "vwap": 4020.0, "factor": 1.0}],
            )
            (csv_dir / "SH600519.csv").write_text("x" * 200, encoding="utf-8")
            (qlib_dir / "instruments" / "csi300.txt").write_text("SH600519\t2015-01-05\t2026-12-04\n", encoding="utf-8")

            prov = FakeProvider(
                "hithink",
                bars={"SH000300": make_raw_bars(["2026-12-04", "2026-12-07"], [4005.79, 4010.0], prev_close=4050.0)},
                constituents=Constituents(("SH600519",), {"SH600519": "贵州茅台"}, "2026-12-07", "csindex", False),
            )

            real_read_csv = pd.read_csv

            def broken_read_csv(path, *args, **kwargs):
                if Path(path).name == "SH600519.csv":
                    raise ValueError("corrupt local csv")
                return real_read_csv(path, *args, **kwargs)

            with patch.object(csi300_csv.pd, "read_csv", side_effect=broken_read_csv):
                with self.assertRaisesRegex(ValueError, "corrupt local csv"):
                    rec.update_csi300_data(
                        target_date="2026-12-07",
                        csv_dir=csv_dir,
                        qlib_dir=qlib_dir,
                        repo_root=tmp_path,
                        allow_tencent_patch=True,
                        chain=ProviderChain([prov]),
                    )

    def test_snapshot_patch_preserves_raw_vwap_not_hfq_scaled(self) -> None:
        """Inverted from legacy bug test (§1.3 / §8): snapshot patch MUST write RAW vwap
        (`amount / shares`), NEVER hfq-scaled vwap, matching historical training convention.
        """
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            csv_dir = tmp_path / "csv"
            qlib_dir = tmp_path / "qlib"
            (qlib_dir / "instruments").mkdir(parents=True)
            (qlib_dir / "calendars").mkdir(parents=True)
            csv_dir.mkdir(parents=True)

            _write_csv(
                csv_dir / "SH000300.csv",
                [{"date": "2026-12-04", "open": 4000.0, "high": 4020.0, "low": 3990.0, "close": 4000.0, "volume": 1e8, "vwap": 4000.0, "factor": 1.0}],
            )
            # Post-adjusted close is 200.0 while raw pre_close is 100.0 -> hfq scale = 2.0, historical vwap = raw 99.5
            _write_csv(
                csv_dir / "SH600519.csv",
                [{"date": "2026-12-04", "open": 198.0, "high": 202.0, "low": 196.0, "close": 200.0, "volume": 1e6, "vwap": 99.5, "factor": 1.0}],
            )
            (qlib_dir / "instruments" / "csi300.txt").write_text("SH600519\t2015-01-05\t2026-12-04\n", encoding="utf-8")

            bars_down = FakeProvider(
                "hithink",
                capabilities=[Capability.BARS, Capability.CONSTITUENTS],
                raise_on={"fetch_bars": ProviderError("down"), "fetch_constituents": ProviderError("down")},
            )
            snap_ok = FakeProvider(
                "tencent",
                capabilities=[Capability.SNAPSHOT],
                snapshots={
                    "SH000300": Snapshot("SH000300", "沪深300", "2026-12-07", "20261207150000", 4000.0, 4030.0, 3995.0, 4020.0, 4000.0, 1e8, 4e11, 0.5, True),
                    "SH600519": Snapshot("SH600519", "贵州茅台", "2026-12-07", "20261207150000", 100.0, 104.0, 99.0, 102.0, 100.0, 1000.0, 101000.0, 2.0, True),
                },
            )

            def fake_run(cmd, **kwargs):
                (qlib_dir / "calendars" / "day.txt").write_text("2026-12-04\n2026-12-07\n", encoding="utf-8")
                return SimpleNamespace(returncode=0)

            with patch.object(csi300_csv.subprocess, "run", side_effect=fake_run):
                rec.update_csi300_data(
                    target_date="2026-12-07",
                    csv_dir=csv_dir,
                    qlib_dir=qlib_dir,
                    repo_root=tmp_path,
                    allow_tencent_patch=True,
                    chain=ProviderChain([bars_down, snap_ok]),
                )

            df = pd.read_csv(csv_dir / "SH600519.csv")
            today_row = df[df["date"] == "2026-12-07"].iloc[0]
            self.assertAlmostEqual(float(today_row["close"]), 204.0, places=4)
            # RAW vwap = 101000 / 1000 = 101.0 (NOT hfq-scaled 202.0!)
            self.assertAlmostEqual(float(today_row["vwap"]), 101.0, places=4)

    def test_live_constituents_from_csindex_updates_instruments_and_report_text(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            csv_dir = tmp_path / "csv"
            qlib_dir = tmp_path / "qlib"
            (qlib_dir / "instruments").mkdir(parents=True)
            (qlib_dir / "calendars").mkdir(parents=True)
            csv_dir.mkdir(parents=True)

            _write_csv(
                csv_dir / "SH000300.csv",
                [{"date": "2026-12-04", "open": 4000.0, "high": 4020.0, "low": 3990.0, "close": 4000.0, "volume": 1e8, "vwap": 4000.0, "factor": 1.0}],
            )
            _write_csv(
                csv_dir / "SH600519.csv",
                [{"date": "2026-12-04", "open": 198.0, "high": 202.0, "low": 196.0, "close": 200.0, "volume": 1e6, "vwap": 100.0, "factor": 1.0}],
            )
            (qlib_dir / "instruments" / "csi300.txt").write_text("SH600519\t2015-01-05\t2026-12-04\n", encoding="utf-8")

            prov = FakeProvider(
                "hithink",
                bars={
                    "SH000300": make_raw_bars(["2026-12-04", "2026-12-07"], [4000.0, 4020.0], prev_close=3990.0),
                    "SH600519": make_raw_bars(["2026-12-04", "2026-12-07"], [100.0, 102.0], prev_close=99.0, volume=1_000_000.0),
                    "SZ000001": make_raw_bars(["2026-12-04", "2026-12-07"], [10.0, 10.2], prev_close=9.9, volume=10_000_000.0),
                },
                constituents=Constituents(
                    codes=("SH600519", "SZ000001"),
                    names={"SH600519": "贵州茅台", "SZ000001": "平安银行"},
                    asof="2026-12-07",
                    source="csindex",
                    stale=False,
                ),
            )
            info = rec.update_csi300_data(
                target_date="2026-12-07",
                csv_dir=csv_dir,
                qlib_dir=qlib_dir,
                repo_root=tmp_path,
                allow_tencent_patch=False,
                run_dump=False,
                chain=ProviderChain([prov]),
            )
            self.assertEqual(info["constituents_source"], "csindex")
            self.assertFalse(info["constituents_stale"])
            self.assertEqual(info["full_refetch_count"], 1)
            inst_text = (qlib_dir / "instruments" / "csi300.txt").read_text(encoding="utf-8")
            self.assertIn("SZ000001", inst_text)

            # Verify format_markdown_report uses provider name instead of BaoStock
            dummy_df = pd.DataFrame(
                [{"code": "SH600519", "name": "贵州茅台", "price": 102.0, "ret_1d": 2.0, "ret_5d": 3.0, "amount_yi": 1.0, "zscore70_rank": 1, "zscore70_score": 1.5, "transformer_rank": 1, "transformer_score": 0.1, "lightgbm_rank": 1, "lightgbm_score": 0.1, "rank50_rank": 1, "consensus": True, "limit_flag": "", "in_prev_top50": True}]
            )
            md = rec.format_markdown_report(
                eval_date="2026-12-07",
                fetch_info=info,
                df=dummy_df,
                idx_stat={"price": 4020.0, "ret_1d": 0.5, "ret_5d": 1.0, "amount_yi": 4000.0},
                topk=10,
                n_drop=2,
                holdings=[],
                primary_col="zscore70_rank",
                primary_score_col="zscore70_score",
            )
            self.assertNotIn("BaoStock", md)
            self.assertIn("hithink", md)

    def test_l2_skip_fetch_vwap_hfq_switch_recovers_real_price_and_amount(self) -> None:
        """[L-2] When $vwap flips from raw to post-adjusted on 2026-12-08, --skip-fetch compute_market_stats
        must recover unadjusted real price and turnover (亿元) for both factor=1.0 and explicit factor!=1.0."""
        with tempfile.TemporaryDirectory() as td:
            csv_dir = Path(td)
            # Case A: cn_data_csi300 style (factor == 1.0, OHLC hfq=10x raw, vwap was raw through 12-07 then flipped to hfq on 12-08!)
            rows_a = [
                {"date": "2026-12-03", "open": 15000.0, "high": 15200.0, "low": 14900.0, "close": 15000.0, "volume": 1e6, "vwap": 1500.0, "factor": 1.0},
                {"date": "2026-12-04", "open": 15000.0, "high": 15300.0, "low": 14950.0, "close": 15100.0, "volume": 1e6, "vwap": 1510.0, "factor": 1.0},
                {"date": "2026-12-07", "open": 15100.0, "high": 15400.0, "low": 15050.0, "close": 15200.0, "volume": 1e6, "vwap": 1520.0, "factor": 1.0},
                # 2026-12-08: vwap flipped to post-adjusted 15350.0 (inside [low*0.9, high*1.1])!
                {"date": "2026-12-08", "open": 15200.0, "high": 15500.0, "low": 15150.0, "close": 15400.0, "volume": 2e6, "vwap": 15350.0, "factor": 1.0},
            ]
            _write_csv(csv_dir / "SH600519.csv", rows_a)

            # Case B: Explicit factor == 5.0 with hfq vwap on 2026-12-08
            rows_b = [
                {"date": "2026-12-07", "open": 100.0, "high": 102.0, "low": 98.0, "close": 100.0, "volume": 1e6, "vwap": 20.0, "factor": 5.0},
                {"date": "2026-12-08", "open": 100.0, "high": 105.0, "low": 99.0, "close": 102.5, "volume": 2e6, "vwap": 102.0, "factor": 5.0},
            ]
            _write_csv(csv_dir / "SZ000858.csv", rows_b)

            # --skip-fetch passes latest_quotes={}
            stats = rec.compute_market_stats(csv_dir, ["SH600519", "SZ000858"], "2026-12-08", latest_quotes={})
            # SH600519: implied_factor=10.0 -> real close=1540.0, real vwap=1535.0, amount_yi = 2e6 * 1535 / 1e8 = 30.7
            self.assertAlmostEqual(stats["SH600519"]["price"], 1540.0, places=2)
            self.assertAlmostEqual(stats["SH600519"]["amount_yi"], 30.7, places=2)
            # SZ000858: factor=5.0 -> real close=20.5, real vwap=20.4, amount_yi = 2e6 * 20.4 / 1e8 = 0.408
            self.assertAlmostEqual(stats["SZ000858"]["price"], 20.5, places=2)
            self.assertAlmostEqual(stats["SZ000858"]["amount_yi"], 0.408, places=3)

    def test_l2_align_vwap0_dataframe_eliminates_scale_jump_causally(self) -> None:
        """[L-2] align_vwap0_dataframe eliminates the 2026-12-08 VWAP0 ($vwap/$close) scale jump causally
        while preserving intraday vwap/close variation and leaving normal stocks untouched."""
        dates = pd.bdate_range("2026-12-01", periods=7)
        insts = ["SH600519", "SH601318"]
        idx = pd.MultiIndex.from_product([dates, insts], names=["datetime", "instrument"])
        cols = pd.MultiIndex.from_tuples([("feature", "VWAP0"), ("feature", "KLEN")])

        # SH600519: historical raw/hfq VWAP0 ~ 0.10, then flips to hfq/hfq ~ 0.995 & 1.005 on last 2 days!
        # SH601318: always consistent (~ 0.998..1.004), must remain untouched!
        vwap0_vals = [
            0.100, 0.998,
            0.101, 1.001,
            0.099, 0.999,
            0.100, 1.002,
            0.100, 0.997,
            0.995, 1.003,  # scale jump on SH600519!
            1.005, 0.996,  # sustained scale jump on day +1!
        ]
        df = pd.DataFrame(
            {("feature", "VWAP0"): vwap0_vals, ("feature", "KLEN"): [0.02] * len(idx)},
            index=idx,
            columns=cols,
            dtype="float32",
        )
        aligned = rec.align_vwap0_dataframe(df)
        # SH600519 last 2 days aligned back to ~0.10 scale while preserving 0.995 vs 1.005 intraday tilt!
        v_d5 = float(aligned.loc[(dates[5], "SH600519"), ("feature", "VWAP0")])
        v_d6 = float(aligned.loc[(dates[6], "SH600519"), ("feature", "VWAP0")])
        self.assertAlmostEqual(v_d5, 0.0995, places=4)
        self.assertAlmostEqual(v_d6, 0.1005, places=4)
        self.assertLess(v_d5, v_d6)
        # SH601318 untouched bit-for-bit
        for d in dates:
            self.assertAlmostEqual(
                float(aligned.loc[(d, "SH601318"), ("feature", "VWAP0")]),
                float(df.loc[(d, "SH601318"), ("feature", "VWAP0")]),
                places=6,
            )

    def test_extend_csi300_rolling_preds_reads_numpy2_core_pickles(self) -> None:
        """extend_csi300_rolling_preds must load NumPy 2.x `numpy._core.*` pickles cleanly even on NumPy 1.x."""
        import pickle

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            qlib_dir = tmp_path / "qlib"
            rdir = tmp_path / "rolling"
            models_dir = tmp_path / "models"
            (qlib_dir / "calendars").mkdir(parents=True)
            rdir.mkdir(parents=True)
            models_dir.mkdir(parents=True)

            (qlib_dir / "calendars" / "day.txt").write_text("2026-12-25\n2026-12-28\n", encoding="utf-8")
            (models_dir / "model_meta.json").write_text(
                json.dumps({"version": "test-v1", "first_valid_live_score_date": "2026-12-01"}),
                encoding="utf-8",
            )

            idx_old = pd.MultiIndex.from_tuples(
                [(pd.Timestamp("2026-12-25"), "SH600000"), (pd.Timestamp("2026-12-25"), "SH600519")],
                names=["datetime", "instrument"],
            )
            for mname, vals in (("lightgbm", [0.15, -0.25]), ("transformer", [0.35, -0.05])):
                df_old = pd.DataFrame({"score": vals}, index=idx_old, dtype="float32")
                np2_bytes = pickle.dumps(df_old, protocol=0).replace(b"numpy.core", b"numpy._core")
                self.assertIn(b"numpy._core", np2_bytes)
                (rdir / f"pred_{mname}.pkl").write_bytes(np2_bytes)

            idx_new = pd.MultiIndex.from_tuples(
                [(pd.Timestamp("2026-12-28"), "SH600000"), (pd.Timestamp("2026-12-28"), "SH600519")],
                names=["datetime", "instrument"],
            )
            fake_preds = {
                "lightgbm": pd.Series([0.42, -0.18], index=idx_new),
                "transformer": pd.Series([0.61, 0.09], index=idx_new),
            }
            with patch.object(rec, "run_models_range", return_value=fake_preds):
                updated = rec.extend_csi300_rolling_preds(
                    qlib_dir=qlib_dir,
                    models_root=models_dir,
                    rolling_dirs=[rdir],
                    end_date="2026-12-28",
                )

            self.assertEqual(updated, {str(rdir): ["2026-12-28"]})
            merged_lgb = rec.hub_io.read_pickle_compat(rdir / "pred_lightgbm.pkl")
            self.assertEqual(len(merged_lgb), 4)
            self.assertAlmostEqual(float(merged_lgb.loc[(pd.Timestamp("2026-12-25"), "SH600000"), "score"]), 0.15, places=5)
            self.assertAlmostEqual(float(merged_lgb.loc[(pd.Timestamp("2026-12-28"), "SH600000"), "score"]), 0.42, places=5)


if __name__ == "__main__":
    unittest.main()
