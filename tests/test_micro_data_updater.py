"""Unit & integration tests for Small/Micro-Cap incremental updater, ST filter fix, OOS preds & micro_recommend."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any
import unittest
from unittest.mock import patch

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import lightgbm as lgb
import numpy as np
import pandas as pd

from small_cap import micro_recommend, update_micro_data as umd
from small_cap.engine import load_panels
from small_cap.train_rolling_lgb import build_feature_dict, build_rolling_fold_bounds


def _make_synthetic_cache(
    tmp_path: Path,
    *,
    dates: list[str] | None = None,
    codes: list[str] | None = None,
) -> tuple[Path, Path]:
    """Create a complete synthetic `cn_data_full/small_cap_cache` with all 20 panels & benchmarks."""
    qlib_dir = tmp_path / "cn_data_full"
    cache_dir = qlib_dir / "small_cap_cache"
    panels_dir = cache_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    cal = pd.DatetimeIndex(
        pd.to_datetime(
            dates
            or [
                "2026-11-24",
                "2026-11-25",
                "2026-11-26",
                "2026-11-27",
                "2026-11-30",
            ]
        )
    )
    cols = codes or ["SH600000", "SH600238", "SH600678", "SZ000001", "SZ300001", "SH688001", "SH688999"]
    n_d, n_c = len(cal), len(cols)

    base_px = np.linspace(10.0, 22.0, n_c, dtype=np.float32)
    drift = np.linspace(0.98, 1.02, n_d, dtype=np.float32)[:, None]
    rc = (base_px[None, :] * drift).astype(np.float32)
    ro = (rc * 0.995).astype(np.float32)
    rh = (rc * 1.015).astype(np.float32)
    rl = (rc * 0.985).astype(np.float32)
    adj = (rc * 2.5).astype(np.float32)
    vol = np.full((n_d, n_c), 2_000_000.0, dtype=np.float32)
    turn = np.full((n_d, n_c), 2.0, dtype=np.float32)
    amt = (rc * vol).astype(np.float32)
    fs = np.full((n_d, n_c), 1e8, dtype=np.float32)
    mv = (rc * fs).astype(np.float32)

    panel_data: dict[str, pd.DataFrame] = {
        "raw_open": pd.DataFrame(ro, index=cal, columns=cols, dtype="float32"),
        "raw_close": pd.DataFrame(rc, index=cal, columns=cols, dtype="float32"),
        "raw_high": pd.DataFrame(rh, index=cal, columns=cols, dtype="float32"),
        "raw_low": pd.DataFrame(rl, index=cal, columns=cols, dtype="float32"),
        "adj_close": pd.DataFrame(adj, index=cal, columns=cols, dtype="float32"),
        "vol_shares": pd.DataFrame(vol, index=cal, columns=cols, dtype="float32"),
        "turn_pct": pd.DataFrame(turn, index=cal, columns=cols, dtype="float32"),
        "amount_yuan": pd.DataFrame(amt, index=cal, columns=cols, dtype="float32"),
        "float_shares": pd.DataFrame(fs, index=cal, columns=cols, dtype="float32"),
        "circ_mv": pd.DataFrame(mv, index=cal, columns=cols, dtype="float32"),
        "is_st": pd.DataFrame(False, index=cal, columns=cols, dtype=bool),
        "limit_up": pd.DataFrame(False, index=cal, columns=cols, dtype=bool),
        "limit_down": pd.DataFrame(False, index=cal, columns=cols, dtype=bool),
        "listed_days": pd.DataFrame(
            np.array([[2000 + (cal[i] - cal[0]).days for _ in range(n_c)] for i in range(n_d)], dtype=np.int32),
            index=cal,
            columns=cols,
            dtype="int32",
        ),
        "pit_bps": pd.DataFrame(5.0, index=cal, columns=cols, dtype="float32"),
        "pit_roe": pd.DataFrame(8.5, index=cal, columns=cols, dtype="float32"),
        "pit_ann_rev": pd.DataFrame(1e9, index=cal, columns=cols, dtype="float32"),
        "pit_ann_np": pd.DataFrame(5e7, index=cal, columns=cols, dtype="float32"),
        "pit_fin_risk": pd.DataFrame(False, index=cal, columns=cols, dtype=bool),
        "pit_has_fin": pd.DataFrame(True, index=cal, columns=cols, dtype=bool),
    }
    for name, df in panel_data.items():
        df.to_parquet(panels_dir / f"{name}.parquet")

    bench_rows = []
    for bcode, px0 in (("SH000300", 4000.0), ("SH000852", 6000.0), ("SZ399303", 8000.0)):
        for i, ts in enumerate(cal):
            p = px0 * (1.0 + 0.002 * i)
            bench_rows.append(
                {
                    "date": ts.strftime("%Y-%m-%d"),
                    "open": p,
                    "close": p,
                    "high": p * 1.01,
                    "low": p * 0.99,
                    "vol_shares": 1e9,
                    "turn_pct": 1.0,
                    "amount_yuan": 1e11,
                    "code": bcode,
                }
            )
    pd.DataFrame(bench_rows).to_parquet(cache_dir / "benchmarks.parquet", index=False)

    names = {
        "SH600000": "浦发银行",
        "SH600238": "ST椰岛",
        "SH600678": "ST金顶",
        "SZ000001": "平安银行",
        "SZ300001": "特锐德",
        "SH688001": "华兴源创",
        "SH688999": "*ST科创",
    }
    (qlib_dir / "cn_stock_names.json").write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
    return qlib_dir, cache_dir


def _train_tiny_models(models_dir: Path, feat_names: list[str]) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.uniform(0, 1, size=(60, len(feat_names))), columns=feat_names, dtype="float32")
    y = pd.Series(rng.normal(0, 0.05, size=60), dtype="float32")
    ds = lgb.Dataset(X, label=y)
    params = {"objective": "regression", "num_leaves": 4, "min_child_samples": 5, "verbose": -1, "seed": 42}
    bst = lgb.train(params, ds, num_boost_round=3)
    bst.save_model(str(models_dir / "lgb_micro_5d.txt"))
    bst.save_model(str(models_dir / "lgb_micro_10d.txt"))
    (models_dir / "feature_names.json").write_text(json.dumps(feat_names), encoding="utf-8")
    (models_dir / "model_meta.json").write_text(json.dumps({"latest_date": "2026-11-30"}), encoding="utf-8")


class TestMicroDataUpdater(unittest.TestCase):
    def test_ex_div_and_split_adj_close_continuity(self) -> None:
        # Cash dividend 10派4.2元: prev_raw=9.31 -> pre_ex=8.89, raw=8.85 -> exact ret = 8.85/8.89 - 1
        bars_div = [
            {"date": "2026-07-16", "raw_close": 8.85, "corp_meta": {"cqr": "2026-07-16", "fh_sh": "4.2", "FHcontent": "10派4.2元"}},
            {"date": "2026-07-17", "raw_close": 9.00, "corp_meta": {}},
        ]
        stitched = umd.stitch_adj_close_bars(
            bars_div,
            anchor_date="2026-07-15",
            anchor_raw_close=9.31,
            anchor_adj_close=100.0,
        )
        expected_d1 = 100.0 * (8.85 / (9.31 - 0.42))
        expected_d2 = expected_d1 * (9.00 / 8.85)
        self.assertAlmostEqual(stitched["2026-07-16"], expected_d1, places=5)
        self.assertAlmostEqual(stitched["2026-07-17"], expected_d2, places=5)

        # Split + dividend: 10送4.8股, 10派5元
        bars_split = [
            {"date": "2026-07-17", "raw_close": 24.74, "corp_meta": {"cqr": "2026-07-17", "fh_sh": "5", "FHcontent": "10送4.8股, 10派5元"}},
        ]
        stitched_split = umd.stitch_adj_close_bars(
            bars_split,
            anchor_date="2026-07-16",
            anchor_raw_close=33.78,
            anchor_adj_close=50.0,
        )
        expected_split = 50.0 * (24.74 / ((33.78 - 0.5) / 1.48))
        self.assertAlmostEqual(stitched_split["2026-07-17"], expected_split, places=5)

        # Unannotated split falling back to qfq_closes ratio
        bars_unannotated = [{"date": "2026-12-01", "raw_close": 10.0, "corp_meta": {}}]
        stitched_qfq = umd.stitch_adj_close_bars(
            bars_unannotated,
            anchor_date="2026-11-30",
            anchor_raw_close=20.0,
            anchor_adj_close=40.0,
            qfq_closes={"2026-11-30": 10.0, "2026-12-01": 10.0},
        )
        self.assertAlmostEqual(stitched_qfq["2026-12-01"], 40.0, places=5)

        # Tencent qt.gtimg.cn snapshot using exchange pre_close directly across ex-div
        bars_qt = [{"date": "2026-12-01", "raw_close": 9.50, "pre_close": 9.00}]
        stitched_qt = umd.stitch_adj_close_bars(
            bars_qt,
            anchor_date="2026-11-30",
            anchor_raw_close=10.00,
            anchor_adj_close=25.0,
        )
        self.assertAlmostEqual(stitched_qt["2026-12-01"], 25.0 * (9.50 / 9.00), places=5)

    def test_sh68_volume_100x_auto_guard(self) -> None:
        # SH688001 reports shares directly
        self.assertAlmostEqual(umd.normalize_vol_shares("SH688001", 7_486_713.0, 34.68, 263_018_600.0), 7_486_713.0)
        # SH600000 reports 100-share lots
        self.assertAlmostEqual(umd.normalize_vol_shares("SH600000", 561_570.0, 10.27, 577_398_800.0), 56_157_000.0)
        # Fallback without amount
        self.assertAlmostEqual(umd.normalize_vol_shares("SH688123", 1000.0, 20.0, 0.0), 1000.0)
        self.assertAlmostEqual(umd.normalize_vol_shares("SH600000", 1000.0, 20.0, 0.0), 100_000.0)

    def test_malformed_and_preclose_tencent_timestamps_rejected(self) -> None:
        for bad_ts in (None, "", "   ", "abc", "20261211", "20261211145", "202612111459", "20261211145959", "2026-12-11 15:01"):
            self.assertFalse(umd._is_post_close_timestamp(bad_ts), f"Should reject {bad_ts!r}")
        for good_ts in ("202612111500", "20261211150000", "20261211160909"):
            self.assertTrue(umd._is_post_close_timestamp(good_ts), f"Should accept {good_ts!r}")

    def test_suspended_day_nan_padding_limits_and_st_filter(self) -> None:
        # Use pre-2026-07-06 dates so Main-Board ST 5% vs non-ST 10% limit distinction applies
        with tempfile.TemporaryDirectory() as td:
            qlib_dir, cache_dir = _make_synthetic_cache(
                Path(td),
                dates=["2026-05-25", "2026-05-26", "2026-05-27", "2026-05-28", "2026-05-29"],
            )
            panels_dir = cache_dir / "panels"
            prev_rc = pd.read_parquet(panels_dir / "raw_close.parquet").loc[pd.Timestamp("2026-05-29")]
            prev_ac = pd.read_parquet(panels_dir / "adj_close.parquet").loc[pd.Timestamp("2026-05-29")]
            prev_fs = pd.read_parquet(panels_dir / "float_shares.parquet").loc[pd.Timestamp("2026-05-29")]
            names = json.loads((qlib_dir / "cn_stock_names.json").read_text(encoding="utf-8"))

            def _bar(dt_s: str, cl: float) -> dict[str, Any]:
                return {
                    "date": dt_s,
                    "raw_open": cl,
                    "raw_close": cl,
                    "raw_high": cl,
                    "raw_low": cl,
                    "vol_shares": 2_000_000.0,
                    "turn_pct": 2.0,
                    "amount_yuan": cl * 2_000_000.0,
                    "corp_meta": {},
                }

            bars_by_code = {
                "SH600000": [_bar("2026-06-01", round(float(prev_rc["SH600000"]) * 1.10, 2)), _bar("2026-06-02", round(float(prev_rc["SH600000"]) * 1.11, 2))],
                "SH600238": [
                    _bar("2026-06-01", round(float(prev_rc["SH600238"]) * 1.05, 2)),
                    _bar("2026-06-02", round(round(float(prev_rc["SH600238"]) * 1.05, 2) * 1.05, 2)),
                ],
                "SH600678": [_bar("2026-06-01", round(float(prev_rc["SH600678"]) * 1.01, 2)), _bar("2026-06-02", round(float(prev_rc["SH600678"]) * 1.02, 2))],
                "SZ000001": [_bar("2026-06-01", round(float(prev_rc["SZ000001"]) * 0.90, 2)), _bar("2026-06-02", round(float(prev_rc["SZ000001"]) * 0.92, 2))],
                "SZ300001": [_bar("2026-06-02", round(float(prev_rc["SZ300001"]) * 1.02, 2))],  # suspended on 06-01!
                "SH688001": [_bar("2026-06-01", round(float(prev_rc["SH688001"]) * 1.20, 2)), _bar("2026-06-02", round(float(prev_rc["SH688001"]) * 1.18, 2))],
                "SH688999": [_bar("2026-06-01", round(float(prev_rc["SH688999"]) * 1.03, 2)), _bar("2026-06-02", round(float(prev_rc["SH688999"]) * 1.04, 2))],
            }

            res = umd.apply_incremental_panel_update(
                cache_dir,
                base_date="2026-05-29",
                new_dates=["2026-06-01", "2026-06-02"],
                bars_by_code=bars_by_code,
                stock_names=names,
            )
            self.assertEqual(res["appended_dates"], ["2026-06-01", "2026-06-02"])
            self.assertEqual(res["st_names_flagged"], 3)

            rc_df = pd.read_parquet(panels_dir / "raw_close.parquet")
            ac_df = pd.read_parquet(panels_dir / "adj_close.parquet")
            fs_df = pd.read_parquet(panels_dir / "float_shares.parquet")
            mv_df = pd.read_parquet(panels_dir / "circ_mv.parquet")
            st_df = pd.read_parquet(panels_dir / "is_st.parquet")
            lu_df = pd.read_parquet(panels_dir / "limit_up.parquet")
            ld_df = pd.read_parquet(panels_dir / "limit_down.parquet")
            days_df = pd.read_parquet(panels_dir / "listed_days.parquet")

            d1, d2 = pd.Timestamp("2026-06-01"), pd.Timestamp("2026-06-02")

            # Suspended day NaN padding
            self.assertTrue(pd.isna(rc_df.loc[d1, "SZ300001"]))
            self.assertTrue(pd.isna(ac_df.loc[d1, "SZ300001"]))
            self.assertTrue(pd.isna(mv_df.loc[d1, "SZ300001"]))
            self.assertAlmostEqual(float(fs_df.loc[d1, "SZ300001"]), float(prev_fs["SZ300001"]))
            self.assertFalse(bool(lu_df.loc[d1, "SZ300001"]))
            self.assertFalse(bool(ld_df.loc[d1, "SZ300001"]))

            # Resumption day stitches to pre-suspension anchor
            expected_sz300_ac = float(prev_ac["SZ300001"]) * (float(rc_df.loc[d2, "SZ300001"]) / float(prev_rc["SZ300001"]))
            self.assertAlmostEqual(float(ac_df.loc[d2, "SZ300001"]), expected_sz300_ac, places=3)

            # ST filter: live names only mark new_cal[-1] (d2), NOT earlier appended date (d1)
            self.assertFalse(bool(st_df.loc[d1, "SH600238"]))
            self.assertFalse(bool(st_df.loc[d1, "SH600678"]))
            self.assertFalse(bool(st_df.loc[d1, "SH688999"]))
            self.assertTrue(bool(st_df.loc[d2, "SH600238"]))
            self.assertTrue(bool(st_df.loc[d2, "SH600678"]))
            self.assertTrue(bool(st_df.loc[d2, "SH688999"]))
            self.assertFalse(bool(st_df.loc[d2, "SH600000"]))
            self.assertFalse(bool(st_df.loc[d2, "SH688001"]))

            # Board-aware limits
            self.assertTrue(bool(lu_df.loc[d1, "SH600000"]))
            self.assertFalse(bool(lu_df.loc[d1, "SH600238"]))
            self.assertTrue(bool(lu_df.loc[d2, "SH600238"]))
            self.assertTrue(bool(lu_df.loc[d1, "SH688001"]))
            self.assertTrue(bool(ld_df.loc[d1, "SZ000001"]))
            self.assertFalse(bool(lu_df.loc[d1, "SH688999"]))

            # listed_days calendar increment (2026-05-29 Friday -> 2026-06-01 Monday = +3, -> 2026-06-02 = +4)
            self.assertEqual(int(days_df.loc[d1, "SH600000"] - days_df.loc[pd.Timestamp("2026-05-29"), "SH600000"]), 3)
            self.assertEqual(int(days_df.loc[d2, "SH600000"] - days_df.loc[pd.Timestamp("2026-05-29"), "SH600000"]), 4)

    def test_partial_failure_preserves_official_end_date_and_retries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qlib_dir, cache_dir = _make_synthetic_cache(Path(td))
            umd._save_meta(
                cache_dir,
                {
                    "official_end_date": "2026-11-30",
                    "patched_dates": ["2026-12-01"],
                    "failed_codes": [],
                },
            )

            def _fake_bench(code: str, start_date: str, end_date: str, **kwargs: Any) -> list[dict[str, Any]]:
                return [
                    {
                        "date": "2026-12-01",
                        "raw_open": 4050.0,
                        "raw_close": 4060.0,
                        "raw_high": 4070.0,
                        "raw_low": 4040.0,
                        "vol_shares": 1e9,
                        "turn_pct": 1.0,
                        "amount_yuan": 1e11,
                        "corp_meta": {},
                    }
                ]

            call_count = {"n": 0}

            def _fake_batch(qcodes: list[str], start_date: str, end_date: str, **kwargs: Any):
                call_count["n"] += 1
                bars = {}
                for c in qcodes:
                    if call_count["n"] == 1 and c == "SH600000":
                        continue
                    bars[c] = [
                        {
                            "date": "2026-12-01",
                            "raw_open": 12.0,
                            "raw_close": 12.2,
                            "raw_high": 12.3,
                            "raw_low": 11.9,
                            "vol_shares": 2_000_000.0,
                            "turn_pct": 2.0,
                            "amount_yuan": 24_400_000.0,
                            "corp_meta": {},
                        }
                    ]
                failed = ["SH600000"] if call_count["n"] == 1 else []
                return bars, {}, failed

            names_data = json.loads((qlib_dir / "cn_stock_names.json").read_text(encoding="utf-8"))
            with (
                patch.object(umd, "fetch_tx_kline_stock", side_effect=_fake_bench),
                patch.object(umd, "fetch_tx_kline_batch", side_effect=_fake_batch),
                patch.object(umd, "refresh_stock_names", return_value=names_data),
                patch.object(umd, "_refresh_st_snapshots_if_needed", return_value=None),
            ):
                info1 = umd.update_micro_data(
                    target_date="2026-12-01",
                    cache_dir=cache_dir,
                    qlib_dir=qlib_dir,
                    allow_tencent_patch=False,
                    extend_preds=False,
                )
                self.assertEqual(info1["official_end_date"], "2026-11-30")
                self.assertEqual(info1["failed_codes_count"], 1)
                self.assertEqual(info1["patched_dates"], ["2026-12-01"])
                meta1 = umd._load_meta(cache_dir)
                self.assertEqual(meta1["official_end_date"], "2026-11-30")
                self.assertEqual(meta1["failed_codes"], ["SH600000"])
                self.assertEqual(meta1["patched_dates"], ["2026-12-01"])

                info2 = umd.update_micro_data(
                    target_date="2026-12-01",
                    cache_dir=cache_dir,
                    qlib_dir=qlib_dir,
                    allow_tencent_patch=False,
                    extend_preds=False,
                )
                self.assertEqual(info2["official_end_date"], "2026-12-01")
                self.assertEqual(info2["failed_codes_count"], 0)
                self.assertEqual(info2["patched_dates"], [])
                rc_after = pd.read_parquet(cache_dir / "panels" / "raw_close.parquet")
                self.assertAlmostEqual(float(rc_after.loc[pd.Timestamp("2026-12-01"), "SH600000"]), 12.2, places=4)

    def test_tencent_patch_lifecycle_and_preclose_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qlib_dir, cache_dir = _make_synthetic_cache(Path(td))
            prev_rc = pd.read_parquet(cache_dir / "panels" / "raw_close.parquet").loc[pd.Timestamp("2026-11-30")]

            def _bench_stale(code: str, start_date: str, end_date: str, **kwargs: Any) -> list[dict[str, Any]]:
                return [
                    {
                        "date": "2026-11-30",
                        "raw_open": 4000.0,
                        "raw_close": 4032.0,
                        "raw_high": 4040.0,
                        "raw_low": 3990.0,
                        "vol_shares": 1e9,
                        "turn_pct": 1.0,
                        "amount_yuan": 1e11,
                        "corp_meta": {},
                    }
                ]

            def _make_quotes(ts_str: str, close_bump: float = 1.01) -> dict[str, dict[str, Any]]:
                out = {}
                for code in prev_rc.index:
                    px0 = float(prev_rc[code])
                    out[code] = {
                        "name": "ST椰岛" if code == "SH600238" else code,
                        "date": "2026-12-01",
                        "raw_open": px0,
                        "raw_high": px0 * close_bump,
                        "raw_low": px0,
                        "raw_close": round(px0 * close_bump, 2),
                        "pre_close": px0,
                        "vol_shares": 2_000_000.0,
                        "amount_yuan": px0 * close_bump * 2_000_000.0,
                        "turn_pct": 2.0,
                        "timestamp": ts_str,
                    }
                for bcode in ("SH000300", "SH000852", "SZ399303"):
                    out[bcode] = {
                        "name": bcode,
                        "date": "2026-12-01",
                        "raw_open": 4050.0,
                        "raw_high": 4060.0,
                        "raw_low": 4040.0,
                        "raw_close": 4055.0,
                        "pre_close": 4032.0,
                        "vol_shares": 1e9,
                        "amount_yuan": 1e11,
                        "turn_pct": 1.0,
                        "timestamp": ts_str,
                    }
                return out

            with (
                patch.object(umd, "fetch_tx_kline_stock", side_effect=_bench_stale),
                patch.object(umd, "_refresh_st_snapshots_if_needed", return_value=None),
            ):
                # Pre-close timestamp rejected
                with patch.object(umd, "fetch_tencent_quotes", return_value=_make_quotes("20261201145959")):
                    info_pre = umd.update_micro_data(
                        target_date="2026-12-01",
                        cache_dir=cache_dir,
                        qlib_dir=qlib_dir,
                        allow_tencent_patch=True,
                        extend_preds=False,
                    )
                    self.assertFalse(info_pre["tencent_patched_today"])
                    self.assertEqual(info_pre["latest_date"], "2026-11-30")

                # Post-close timestamp accepted, official_end_date unchanged
                with patch.object(umd, "fetch_tencent_quotes", return_value=_make_quotes("20261201150500", 1.01)):
                    info_post = umd.update_micro_data(
                        target_date="2026-12-01",
                        cache_dir=cache_dir,
                        qlib_dir=qlib_dir,
                        allow_tencent_patch=True,
                        extend_preds=False,
                    )
                    self.assertTrue(info_post["tencent_patched_today"])
                    self.assertEqual(info_post["latest_date"], "2026-12-01")
                    self.assertEqual(info_post["official_end_date"], "2026-11-30")
                    self.assertEqual(info_post["patched_dates"], ["2026-12-01"])

            # Official bars arrive and cleanly overwrite patched date
            def _bench_official(code: str, start_date: str, end_date: str, **kwargs: Any) -> list[dict[str, Any]]:
                return [
                    {
                        "date": "2026-12-01",
                        "raw_open": 4050.0,
                        "raw_close": 4088.0,
                        "raw_high": 4090.0,
                        "raw_low": 4040.0,
                        "vol_shares": 1e9,
                        "turn_pct": 1.0,
                        "amount_yuan": 1e11,
                        "corp_meta": {},
                    }
                ]

            def _batch_official(qcodes: list[str], start_date: str, end_date: str, **kwargs: Any):
                bars = {}
                for code in qcodes:
                    px_off = round(float(prev_rc[code]) * 1.03, 2)
                    bars[code] = [
                        {
                            "date": "2026-12-01",
                            "raw_open": px_off,
                            "raw_close": px_off,
                            "raw_high": px_off,
                            "raw_low": px_off,
                            "vol_shares": 2_500_000.0,
                            "turn_pct": 2.5,
                            "amount_yuan": px_off * 2_500_000.0,
                            "corp_meta": {},
                        }
                    ]
                return bars, {}, []

            with (
                patch.object(umd, "fetch_tx_kline_stock", side_effect=_bench_official),
                patch.object(umd, "fetch_tx_kline_batch", side_effect=_batch_official),
                patch.object(umd, "fetch_tencent_quotes", return_value=_make_quotes("20261201150500", 1.03)),
                patch.object(umd, "_refresh_st_snapshots_if_needed", return_value=None),
            ):
                info_off = umd.update_micro_data(
                    target_date="2026-12-01",
                    cache_dir=cache_dir,
                    qlib_dir=qlib_dir,
                    allow_tencent_patch=True,
                    extend_preds=False,
                )
                self.assertEqual(info_off["official_end_date"], "2026-12-01")
                self.assertEqual(info_off["patched_dates"], [])
                rc_final = pd.read_parquet(cache_dir / "panels" / "raw_close.parquet")
                self.assertAlmostEqual(
                    float(rc_final.loc[pd.Timestamp("2026-12-01"), "SH600000"]),
                    round(float(prev_rc["SH600000"]) * 1.03, 2),
                    places=4,
                )

    def test_extend_rolling_oos_preds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-08-03", periods=40)]
            _, cache_dir = _make_synthetic_cache(root, dates=dates)
            panels = load_panels(cache_dir=cache_dir)
            feat_names = sorted(build_feature_dict(panels).keys())

            models_dir = root / "models_prod"
            rolling_dir = root / "models_rolling"
            rolling_dir.mkdir(parents=True, exist_ok=True)
            _train_tiny_models(models_dir, feat_names)

            hist_cal = panels.cal[:-2]
            hist_p5 = pd.DataFrame(0.1234, index=hist_cal, columns=panels.codes, dtype="float32")
            hist_p10 = pd.DataFrame(-0.0456, index=hist_cal, columns=panels.codes, dtype="float32")
            hist_p5.to_parquet(rolling_dir / "pred_lgb_5d.parquet")
            hist_p10.to_parquet(rolling_dir / "pred_lgb_10d.parquet")

            ext_dates = umd.extend_rolling_oos_preds(cache_dir, models_dir=models_dir, rolling_dir=rolling_dir)
            self.assertEqual(ext_dates, [dates[-2], dates[-1]])

            p5_new = pd.read_parquet(rolling_dir / "pred_lgb_5d.parquet")
            p10_new = pd.read_parquet(rolling_dir / "pred_lgb_10d.parquet")
            self.assertEqual(len(p5_new), len(panels.cal))
            pd.testing.assert_frame_equal(p5_new.loc[hist_cal], hist_p5)
            pd.testing.assert_frame_equal(p10_new.loc[hist_cal], hist_p10)
            self.assertTrue(bool(np.isfinite(p5_new.loc[pd.Timestamp(dates[-1])]).all()))
            self.assertTrue(bool(np.isfinite(p10_new.loc[pd.Timestamp(dates[-1])]).all()))

            updater_meta = umd._load_meta(cache_dir)
            self.assertEqual(updater_meta.get("oos_extension_dates"), [dates[-2], dates[-1]])
            self.assertEqual(updater_meta.get("oos_extension_source"), "micro_picker")

    def test_micro_recommend_skip_fetch_live_st_guard_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-06-01", periods=130)]
            _, cache_dir = _make_synthetic_cache(root, dates=dates)
            panels_dir = cache_dir / "panels"

            lu = pd.read_parquet(panels_dir / "limit_up.parquet")
            ld = pd.read_parquet(panels_dir / "limit_down.parquet")
            last_ts = lu.index[-1]
            lu.loc[last_ts, "SH600000"] = True
            ld.loc[last_ts, "SZ000001"] = True
            lu.to_parquet(panels_dir / "limit_up.parquet")
            ld.to_parquet(panels_dir / "limit_down.parquet")

            panels = load_panels(cache_dir=cache_dir)
            feat_names = sorted(build_feature_dict(panels).keys())
            models_dir = root / "models_prod"
            _train_tiny_models(models_dir, feat_names)

            out_dir = root / "out_picks"
            with patch.object(
                micro_recommend,
                "update_micro_data",
                side_effect=AssertionError("Network updater must not be called when skip_fetch=True!"),
            ):
                csv_path = micro_recommend.generate_micro_picks(
                    out_dir=out_dir,
                    target_date="2027-01-15",
                    skip_fetch=True,
                    cache_dir=cache_dir,
                    models_dir=models_dir,
                )

            expected_date = last_ts.strftime("%Y-%m-%d")
            self.assertEqual(csv_path.name, f"picks_{expected_date}.csv")

            df = pd.read_csv(csv_path, keep_default_na=False)
            picked_codes = set(df["code"].tolist())
            self.assertNotIn("SH600238", picked_codes)
            self.assertNotIn("SH600678", picked_codes)
            self.assertNotIn("SH688999", picked_codes)
            self.assertTrue({"SH600000", "SZ000001", "SZ300001", "SH688001"}.issubset(picked_codes))

            flags = dict(zip(df["code"], df["limit_flag"]))
            self.assertEqual(flags["SH600000"], "涨停")
            self.assertEqual(flags["SZ000001"], "跌停")
            self.assertEqual(flags["SZ300001"], "")

            meta = json.loads((out_dir / f"picks_{expected_date}.meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["update_info"], {"skipped": True})
            self.assertEqual(meta["date"], expected_date)

            # Verify skip_fetch=False gracefully falls back to local panels when updater errors
            with patch.object(micro_recommend, "update_micro_data", side_effect=RuntimeError("simulated outage")):
                csv_fb = micro_recommend.generate_micro_picks(
                    out_dir=out_dir,
                    target_date=expected_date,
                    skip_fetch=False,
                    use_data_hub=False,
                    cache_dir=cache_dir,
                    models_dir=models_dir,
                )
            meta_fb = json.loads((out_dir / f"picks_{expected_date}.meta.json").read_text(encoding="utf-8"))
            self.assertTrue(csv_fb.is_file())
            self.assertTrue(meta_fb["update_info"]["fallback_local"])
            self.assertIn("simulated outage", meta_fb["update_info"]["error"])

    def test_dynamic_rolling_fold_bounds(self) -> None:
        cal_2026 = pd.bdate_range("2019-01-02", "2026-12-10")
        bounds_2026 = build_rolling_fold_bounds(cal_2026)
        self.assertEqual(len(bounds_2026), 14)
        self.assertEqual(bounds_2026[0], ("2020-01-01", "2020-06-30"))
        self.assertEqual(bounds_2026[-1], ("2026-07-01", "2026-12-10"))

        cal_2027 = pd.bdate_range("2019-01-02", "2027-03-15")
        bounds_2027 = build_rolling_fold_bounds(cal_2027)
        self.assertEqual(len(bounds_2027), 15)
        self.assertEqual(bounds_2027[-2], ("2026-07-01", "2026-12-31"))
        self.assertEqual(bounds_2027[-1], ("2027-01-01", "2027-03-15"))

    def test_multiday_append_live_st_only_marks_latest_date(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qlib_dir, cache_dir = _make_synthetic_cache(Path(td))
            panels_dir = cache_dir / "panels"
            # Mark SH600678 as already ST on base_date; SH600238 & SH688999 are only ST in live cn_stock_names.json
            st_init = pd.read_parquet(panels_dir / "is_st.parquet")
            st_init.loc[pd.Timestamp("2026-11-30"), "SH600678"] = True
            st_init.to_parquet(panels_dir / "is_st.parquet")

            prev_rc = pd.read_parquet(panels_dir / "raw_close.parquet").loc[pd.Timestamp("2026-11-30")]
            names = json.loads((qlib_dir / "cn_stock_names.json").read_text(encoding="utf-8"))

            new_dates = ["2026-12-01", "2026-12-02", "2026-12-03"]
            bars_by_code = {}
            for code in prev_rc.index:
                px = float(prev_rc[code])
                bars_by_code[code] = [
                    {
                        "date": d_str,
                        "raw_open": px,
                        "raw_close": round(px * (1.01 + 0.005 * i), 2),
                        "raw_high": round(px * (1.02 + 0.005 * i), 2),
                        "raw_low": px,
                        "vol_shares": 2_000_000.0,
                        "turn_pct": 2.0,
                        "amount_yuan": px * 2_000_000.0,
                        "corp_meta": {},
                    }
                    for i, d_str in enumerate(new_dates)
                ]

            umd.apply_incremental_panel_update(
                cache_dir,
                base_date="2026-11-30",
                new_dates=new_dates,
                bars_by_code=bars_by_code,
                stock_names=names,
            )
            st_after = pd.read_parquet(panels_dir / "is_st.parquet")
            d1, d2, d3 = [pd.Timestamp(d) for d in new_dates]

            # Earlier appended dates must NOT leak live ST names
            for dt_earlier in (d1, d2):
                self.assertFalse(bool(st_after.loc[dt_earlier, "SH600238"]))
                self.assertFalse(bool(st_after.loc[dt_earlier, "SH688999"]))
                # Prior ST status from base_st_row is preserved
                self.assertTrue(bool(st_after.loc[dt_earlier, "SH600678"]))

            # Latest appended date (new_cal[-1]) overlays live ST names while preserving prior True
            self.assertTrue(bool(st_after.loc[d3, "SH600238"]))
            self.assertTrue(bool(st_after.loc[d3, "SH688999"]))
            self.assertTrue(bool(st_after.loc[d3, "SH600678"]))
            self.assertFalse(bool(st_after.loc[d3, "SH600000"]))

    def test_micro_recommend_historical_date_ignores_future_live_st(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-06-01", periods=130)]
            _, cache_dir = _make_synthetic_cache(root, dates=dates)
            panels_dir = cache_dir / "panels"

            # On historical date (cal[-2]), SH600238 is NOT ST in PIT panels["is_st"], while SH600678 IS ST.
            # In cn_stock_names.json (future/live), both SH600238 and SH688999 are ST.
            st_df = pd.read_parquet(panels_dir / "is_st.parquet")
            hist_ts = st_df.index[-2]
            latest_ts = st_df.index[-1]
            st_df.loc[hist_ts, "SH600678"] = True
            st_df.to_parquet(panels_dir / "is_st.parquet")

            panels = load_panels(cache_dir=cache_dir)
            feat_names = sorted(build_feature_dict(panels).keys())
            models_dir = root / "models_prod"
            _train_tiny_models(models_dir, feat_names)

            out_dir = root / "out_picks"
            hist_date_str = hist_ts.strftime("%Y-%m-%d")
            csv_hist = micro_recommend.generate_micro_picks(
                out_dir=out_dir,
                target_date=hist_date_str,
                skip_fetch=True,
                cache_dir=cache_dir,
                models_dir=models_dir,
            )
            df_hist = pd.read_csv(csv_hist, keep_default_na=False)
            picked_hist = set(df_hist["code"].tolist())
            # Historical date uses PIT is_st only: SH600238 & SH688999 are still eligible; SH600678 is excluded
            self.assertIn("SH600238", picked_hist)
            self.assertIn("SH688999", picked_hist)
            self.assertNotIn("SH600678", picked_hist)

            # Latest date (cal[-1]) overlays live cn_stock_names.json ST guard
            latest_date_str = latest_ts.strftime("%Y-%m-%d")
            csv_latest = micro_recommend.generate_micro_picks(
                out_dir=out_dir,
                target_date=latest_date_str,
                skip_fetch=True,
                cache_dir=cache_dir,
                models_dir=models_dir,
            )
            df_latest = pd.read_csv(csv_latest, keep_default_na=False)
            picked_latest = set(df_latest["code"].tolist())
            self.assertNotIn("SH600238", picked_latest)
            self.assertNotIn("SH688999", picked_latest)

    def test_dated_sz_un_st_flips_true_to_false(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qlib_dir, cache_dir = _make_synthetic_cache(Path(td))
            panels_dir = cache_dir / "panels"

            # Both SZ000001 and SH600000 start as ST on base_date 2026-11-30
            st_init = pd.read_parquet(panels_dir / "is_st.parquet")
            base_ts = pd.Timestamp("2026-11-30")
            st_init.loc[base_ts, "SZ000001"] = True
            st_init.loc[base_ts, "SH600000"] = True
            st_init.to_parquet(panels_dir / "is_st.parquet")

            # Dated SZ change-name event: 000001 摘帽 ("*ST平安" -> "平安银行") on 2026-12-02
            st_snap_dir = cache_dir / "st_snapshots"
            st_snap_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                [
                    {
                        "证券代码": "000001",
                        "变更日期": "2026-12-02",
                        "变更后简称": "平安银行",
                    }
                ]
            ).to_parquet(st_snap_dir / "sz_change_name.parquet", index=False)

            prev_rc = pd.read_parquet(panels_dir / "raw_close.parquet").loc[base_ts]
            new_dates = ["2026-12-01", "2026-12-02", "2026-12-03"]
            bars_by_code = {}
            for code in prev_rc.index:
                px = float(prev_rc[code])
                bars_by_code[code] = [
                    {
                        "date": d_str,
                        "raw_open": px,
                        "raw_close": round(px * (1.01 + 0.005 * i), 2),
                        "raw_high": round(px * (1.02 + 0.005 * i), 2),
                        "raw_low": px,
                        "vol_shares": 2_000_000.0,
                        "turn_pct": 2.0,
                        "amount_yuan": px * 2_000_000.0,
                        "corp_meta": {},
                    }
                    for i, d_str in enumerate(new_dates)
                ]

            # Only SH600000 is in live names_map (non-ST), isolating SZ transition on 12-02 and SH un-ST on 12-03
            umd.apply_incremental_panel_update(
                cache_dir,
                base_date="2026-11-30",
                new_dates=new_dates,
                bars_by_code=bars_by_code,
                stock_names={"SH600000": "浦发银行"},
            )
            st_after = pd.read_parquet(panels_dir / "is_st.parquet")
            d1, d2, d3 = [pd.Timestamp(d) for d in new_dates]

            # SZ000001 stays True on 12-01, flips True -> False on dated 摘帽 12-02, stays False on 12-03
            self.assertTrue(bool(st_after.loc[d1, "SZ000001"]))
            self.assertFalse(bool(st_after.loc[d2, "SZ000001"]))
            self.assertFalse(bool(st_after.loc[d3, "SZ000001"]))

            # SH600000 stays True on 12-01 & 12-02, flips True -> False on current new_cal[-1] (12-03) via live name
            self.assertTrue(bool(st_after.loc[d1, "SH600000"]))
            self.assertTrue(bool(st_after.loc[d2, "SH600000"]))
            self.assertFalse(bool(st_after.loc[d3, "SH600000"]))

            # Historical backfill (new_cal[-1] < name_snapshot_date) must NOT apply live names on new_cal[-1]
            umd.apply_incremental_panel_update(
                cache_dir,
                base_date="2026-11-30",
                new_dates=new_dates,
                bars_by_code=bars_by_code,
                stock_names={"SH600000": "浦发银行"},
                truncate_after_base=True,
                name_snapshot_date="2026-12-10",
            )
            st_backfill = pd.read_parquet(panels_dir / "is_st.parquet")
            self.assertTrue(bool(st_backfill.loc[d3, "SH600000"]))

    def test_extend_rolling_oos_preds_reads_model_ranges_and_warns(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-08-03", periods=40)]
            _, cache_dir = _make_synthetic_cache(root, dates=dates)
            panels = load_panels(cache_dir=cache_dir)
            feat_names = sorted(build_feature_dict(panels).keys())

            models_dir = root / "models_prod"
            rolling_dir = root / "models_rolling"
            rolling_dir.mkdir(parents=True, exist_ok=True)
            _train_tiny_models(models_dir, feat_names)

            # Overwrite model_meta.json with retrain.py-style train_range / valid_range
            train_end_expected = dates[-2]
            (models_dir / "model_meta.json").write_text(
                json.dumps(
                    {
                        "latest_date": dates[-1],
                        "models": {
                            "lgb_micro_5d": {
                                "train_range": [dates[0], dates[-10]],
                                "valid_range": [dates[-8], dates[-3]],
                            },
                            "lgb_micro_10d": {
                                "train_range": [dates[0], dates[-12]],
                                "valid_range": [dates[-8], train_end_expected],
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            hist_cal = panels.cal[:-2]
            pd.DataFrame(0.1, index=hist_cal, columns=panels.codes, dtype="float32").to_parquet(
                rolling_dir / "pred_lgb_5d.parquet"
            )
            pd.DataFrame(-0.1, index=hist_cal, columns=panels.codes, dtype="float32").to_parquet(
                rolling_dir / "pred_lgb_10d.parquet"
            )

            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                ext_dates = umd.extend_rolling_oos_preds(cache_dir, models_dir=models_dir, rolling_dir=rolling_dir)

            self.assertEqual(ext_dates, [dates[-2], dates[-1]])
            updater_meta = umd._load_meta(cache_dir)
            self.assertEqual(updater_meta.get("oos_model_train_end_date"), train_end_expected)
            self.assertEqual(updater_meta.get("oos_extension_source"), "micro_picker")
            self.assertEqual(updater_meta.get("oos_extension_dates"), [dates[-2], dates[-1]])
            self.assertIn(train_end_expected, stderr_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
