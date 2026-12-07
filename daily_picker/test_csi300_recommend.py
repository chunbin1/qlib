"""Unit tests for BaoStock retry and local+Tencent fallback in csi300_recommend.py."""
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
if str(PICKER_DIR) not in sys.path:
    sys.path.insert(0, str(PICKER_DIR))

import csi300_recommend as rec  # noqa: E402


def _write_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


class TestBaoStockRetryAndFallback(unittest.TestCase):
    def test_baostock_login_retries_and_succeeds(self) -> None:
        attempts = {"n": 0}

        def fake_login():
            attempts["n"] += 1
            if attempts["n"] == 1:
                return SimpleNamespace(error_code="-1", error_msg="网络接收错误。")
            if attempts["n"] == 2:
                raise ConnectionResetError(54, "Connection reset by peer")
            return SimpleNamespace(error_code="0", error_msg="success")

        sleeps: list[float] = []
        with (
            patch.object(rec.bs, "login", side_effect=fake_login),
            patch.object(rec.bs, "logout", return_value=SimpleNamespace(error_code="0")),
        ):
            rec.baostock_login_with_retry(max_attempts=4, base_delay=1.0, sleep_fn=sleeps.append)

        self.assertEqual(attempts["n"], 3)
        self.assertEqual(len(sleeps), 2)

    def test_update_falls_back_to_local_constituents_and_tencent_when_baostock_down(self) -> None:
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

            def fake_tencent(qcodes: list[str], batch_size: int = 60) -> dict[str, dict]:
                self.assertIn("SH600519", qcodes)
                self.assertNotIn("SH600000", qcodes)
                return {
                    "SH000300": {
                        "name": "沪深300",
                        "date": "2026-12-07",
                        "open": 4010.0,
                        "high": 4040.0,
                        "low": 4000.0,
                        "close": 4030.0,
                        "pre_close": 4005.79,
                        "volume": 1.2e8,
                        "amount": 5.0e11,
                        "pct_chg": 0.60,
                        "timestamp": "20261207150000",
                    },
                    "SH600519": {
                        "name": "贵州茅台",
                        "date": "2026-12-07",
                        "open": 1515.0,
                        "high": 1530.0,
                        "low": 1510.0,
                        "close": 1525.0,
                        "pre_close": 1510.0,
                        "volume": 1.1e6,
                        "amount": 1.67e9,
                        "pct_chg": 0.99,
                        "timestamp": "20261207150000",
                    },
                }

            def fake_run(cmd, **kwargs):
                (qlib_dir / "calendars" / "day.txt").write_text("2026-12-03\n2026-12-04\n2026-12-07\n", encoding="utf-8")
                return SimpleNamespace(returncode=0)

            with (
                patch.object(rec.bs, "login", return_value=SimpleNamespace(error_code="-1", error_msg="网络接收错误。")),
                patch.object(rec.bs, "logout", return_value=SimpleNamespace(error_code="0")),
                patch.object(rec, "fetch_tencent_quotes", side_effect=fake_tencent),
                patch.object(rec.subprocess, "run", side_effect=fake_run),
                patch("time.sleep", return_value=None),
            ):
                info = rec.update_csi300_data(
                    target_date="2026-12-07",
                    csv_dir=csv_dir,
                    qlib_dir=qlib_dir,
                    repo_root=tmp_path,
                    allow_tencent_patch=True,
                )

            self.assertEqual(info["latest_date"], "2026-12-07")
            self.assertTrue(info["tencent_patched_today"])
            self.assertEqual(info["tencent_patched_stocks"], 2)
            self.assertIn("2026-12-07", pd.read_csv(csv_dir / "SH600519.csv")["date"].tolist())
            patched_meta = json.loads((csv_dir / ".tencent_patched.json").read_text(encoding="utf-8"))
            self.assertEqual(set(patched_meta["dates"]), {"2026-12-04", "2026-12-07"})
            inst_text = (qlib_dir / "instruments" / "csi300.txt").read_text(encoding="utf-8")
            self.assertIn("SH600519\t2015-01-05\t2026-12-07", inst_text)

    def test_update_raises_when_baostock_down_and_tencent_fails_to_patch_today(self) -> None:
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

            with (
                patch.object(rec.bs, "login", return_value=SimpleNamespace(error_code="-1", error_msg="网络接收错误。")),
                patch.object(rec.bs, "logout", return_value=SimpleNamespace(error_code="0")),
                patch.object(
                    rec,
                    "fetch_tencent_quotes",
                    return_value={
                        "SH000300": {
                            "name": "沪深300",
                            "date": "2026-12-07",
                            "open": 4200.0,
                            "high": 4250.0,
                            "low": 4190.0,
                            "close": 4240.0,
                            "pre_close": 4200.0,
                            "volume": 1.2e8,
                            "amount": 5.0e11,
                            "pct_chg": 0.95,
                            "timestamp": "20261207150000",
                        }
                    },
                ),
                patch("time.sleep", return_value=None),
            ):
                with self.assertRaisesRegex(RuntimeError, "未能补齐"):
                    rec.update_csi300_data(
                        target_date="2026-12-07",
                        csv_dir=csv_dir,
                        qlib_dir=qlib_dir,
                        repo_root=tmp_path,
                        allow_tencent_patch=True,
                    )


if __name__ == "__main__":
    unittest.main()
