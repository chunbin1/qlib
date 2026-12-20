"""TDD contract tests for ``cn_data_hub.v2.micro_5m`` (Bronze -> Silver -> Gold fg_micro_5m)."""

from __future__ import annotations

import ast
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cn_data_hub.v2.cloud import build_manifest, verify_manifest
from cn_data_hub.v2.contract import (
    ALL_FEATURE_GROUP_DIRS,
    FEATURE_GROUP_DIRS,
    INTRADAY_FEATURE_GROUP_DIRS,
    LookAheadLeakError,
    resolve_feature_group,
)
from cn_data_hub.v2.micro_5m import (
    CANON_5M_MINS,
    FG_MICRO_5M_COLS,
    MICRO_5M_CORE8_COLS,
    MICRO_5M_DAILY_RAW_FEATS,
    append_bronze_5m_month,
    build_all_micro_5m,
    compute_fg_micro_5m_rolling,
    normalize_and_aggregate_bars_5m,
    update_daily_micro_5m,
)
from cn_data_hub.v2.query import HubStore


UTC8_MS = 8 * 3600 * 1000
DAY_MS = 86400 * 1000


def _make_synthetic_5m_bars(
    dates: list[str],
    symbols: list[str],
    *,
    left_closed: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """Create realistic 48-bar/stock-day synthetic 5m K-lines."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    shift_min = -5 if left_closed else 0
    for s_idx, sym in enumerate(symbols):
        px = 10.0 + s_idx * 2.5
        for d_idx, d_str in enumerate(dates):
            day_epoch_ms = int(pd.Timestamp(d_str).value // 1_000_000)
            for b_idx, m_right in enumerate(CANON_5M_MINS):
                m_eff = int(m_right) + shift_min
                # epoch ms such that (ts + UTC8_MS) corresponds to Beijing date + m_eff
                ts_ms = day_epoch_ms + m_eff * 60_000 - UTC8_MS
                ret = float(rng.normal(0.0002 * (s_idx - 1), 0.006))
                if b_idx >= 42 and s_idx == 0:
                    ret += 0.004  # tail30 ramp for stock 0
                o = px
                c = max(0.5, o * np.exp(ret))
                hi = max(o, c) * (1.0 + abs(float(rng.normal(0.0, 0.002))))
                lo = min(o, c) * (1.0 - abs(float(rng.normal(0.0, 0.002))))
                amt = float(rng.uniform(5_000.0, 400_000.0))
                if b_idx % 7 == 0 and s_idx == 1:
                    amt = 2_000.0  # dead bar (<10,000 yuan)
                vol = amt / max(c, 0.1)
                rows.append(
                    {
                        "ts": ts_ms,
                        "symbol": sym,
                        "open": o,
                        "high": hi,
                        "low": lo,
                        "close": c,
                        "volume": vol,
                        "amount": amt,
                    }
                )
                px = c
    return pd.DataFrame(rows)


def test_zero_qlib_import_and_contract_registration() -> None:
    import cn_data_hub.v2.micro_5m as mod

    tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "qlib" and not alias.name.startswith("qlib.")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module != "qlib" and not node.module.startswith("qlib.")

    assert "fg_micro_5m" not in FEATURE_GROUP_DIRS  # preserves 5 daily groups contract
    assert "fg_micro_5m" in INTRADAY_FEATURE_GROUP_DIRS
    assert "fg_micro_5m" in ALL_FEATURE_GROUP_DIRS
    assert resolve_feature_group("micro_5m") == "fg_micro_5m"
    assert resolve_feature_group("fg_micro_5m") == "fg_micro_5m"
    assert len(MICRO_5M_CORE8_COLS) == 8
    assert set(MICRO_5M_CORE8_COLS).issubset(set(FG_MICRO_5M_COLS))
    assert len(MICRO_5M_DAILY_RAW_FEATS) == 18


def test_normalize_and_aggregate_filters_non_ashare_and_aligns_timestamps() -> None:
    dates = ["2025-01-02", "2025-01-03"]
    syms = ["000001.XSHE", "600000.XSHG", "300001.XSHE", "200045.XSHE", "920001.BJ"]
    df_left = _make_synthetic_5m_bars(dates, syms, left_closed=True, seed=7)
    df_right = _make_synthetic_5m_bars(dates, syms, left_closed=False, seed=7)

    # Same underlying OHLCV/amount, one left-closed (09:30..14:55), one right-closed (09:35..15:00)
    agg_left = normalize_and_aggregate_bars_5m(df_left)
    agg_right = normalize_and_aggregate_bars_5m(df_right)

    assert sorted(agg_left["code"].unique().tolist()) == ["SH600000", "SZ000001", "SZ300001"]
    assert len(agg_left) == 6
    assert agg_left["code"].tolist() == agg_right["code"].tolist()
    for col in MICRO_5M_DAILY_RAW_FEATS:
        np.testing.assert_allclose(
            agg_left[col].to_numpy(dtype=np.float64),
            agg_right[col].to_numpy(dtype=np.float64),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )

    # Hand-verify exact math for tail30_ret, amt_hhi, zero_bar_ratio on first stock-day
    sub = df_right[(df_right["symbol"] == "000001.XSHE")].iloc[:48]
    a = sub["amount"].to_numpy(dtype=np.float64)
    c = sub["close"].to_numpy(dtype=np.float64)
    o = sub["open"].to_numpy(dtype=np.float64)
    row0 = agg_right[(agg_right["code"] == "SZ000001") & (agg_right["date"] == pd.Timestamp("2025-01-02"))].iloc[0]
    assert row0["m5_amt_hhi"] == pytest.approx(float(np.sum((a / a.sum()) ** 2)), rel=1e-6)
    assert row0["m5_tail30_ret"] == pytest.approx(float(c[47] / o[42] - 1.0), rel=1e-6)
    assert row0["m5_zero_bar_ratio"] == pytest.approx(float(np.mean(a < 10_000.0)), rel=1e-6)


def test_exact_truncation_invariance_and_stream_batch_isomorphism(tmp_path: Path) -> None:
    # Span across year boundary 2025-12 -> 2026-01 to verify cross-year rolling & cold/hot split!
    dates_2025 = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-11-24", periods=25)]
    dates_2026 = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-01-05", periods=10)]
    all_dates = dates_2025 + dates_2026
    syms = ["000001.XSHE", "600000.XSHG", "300015.XSHE"]

    bars_2025 = _make_synthetic_5m_bars(dates_2025, syms, left_closed=True, seed=101)
    bars_2026 = _make_synthetic_5m_bars(dates_2026, syms, left_closed=True, seed=202)

    # --- 1) Full batch build ---
    bronze_full = tmp_path / "bronze_full"
    bronze_full.mkdir()
    bars_2025.to_parquet(bronze_full / "2025.parquet", index=False)
    bars_2026.to_parquet(bronze_full / "2026-01.parquet", index=False)

    hub_full = tmp_path / "hub_full"
    meta_full = build_all_micro_5m(
        bronze_full,
        hub_full,
        start_year=2025,
        emit_start_date="2025-11-24",
        hot_year=2026,
    )
    assert meta_full["ok"] is True
    assert (hub_full / "silver" / "micro_5m_daily" / "year=2025.parquet").is_file()
    assert (hub_full / "silver" / "micro_5m_daily" / "year=2026_ytd.parquet").is_file()
    assert (hub_full / "features" / "fg_micro_5m" / "year=2025.parquet").is_file()
    assert (hub_full / "features" / "fg_micro_5m" / "year=2026_ytd.parquet").is_file()

    # --- 2) Truncation invariance at cutoff = dates_2026[4] (zero future data visible) ---
    cutoff = dates_2026[4]
    cutoff_ms = int(pd.Timestamp(cutoff).value // 1_000_000) + DAY_MS - UTC8_MS
    bronze_trunc = tmp_path / "bronze_trunc"
    bronze_trunc.mkdir()
    bars_2025.to_parquet(bronze_trunc / "2025.parquet", index=False)
    bars_2026[bars_2026["ts"] < cutoff_ms].to_parquet(bronze_trunc / "2026-01.parquet", index=False)

    hub_trunc = tmp_path / "hub_trunc"
    build_all_micro_5m(
        bronze_trunc,
        hub_trunc,
        start_year=2025,
        emit_start_date="2025-11-24",
        hot_year=2026,
    )

    st_full = HubStore(hub_full)
    st_trunc = HubStore(hub_trunc)
    df_full = st_full.load_features(groups=["fg_micro_5m"], end=cutoff).sort_values(["date", "code"]).reset_index(drop=True)
    df_trunc = st_trunc.load_features(groups=["fg_micro_5m"], end=cutoff).sort_values(["date", "code"]).reset_index(drop=True)
    assert len(df_full) == len(df_trunc) > 0
    for col in FG_MICRO_5M_COLS:
        a = df_full[col].to_numpy(dtype=np.float64)
        b = df_trunc[col].to_numpy(dtype=np.float64)
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        valid = ~np.isnan(a)
        if np.any(valid):
            assert float(np.max(np.abs(a[valid] - b[valid]))) == 0.0

    # --- 3) Stream-batch isomorphism: build 2025 only, then incrementally append 2026 day by day ---
    bronze_inc = tmp_path / "bronze_inc"
    bronze_inc.mkdir()
    bars_2025.to_parquet(bronze_inc / "2025.parquet", index=False)

    hub_inc = tmp_path / "hub_inc"
    build_all_micro_5m(
        bronze_inc,
        hub_inc,
        start_year=2025,
        emit_start_date="2025-11-24",
        hot_year=2026,
    )
    # Append each 2026 trading day incrementally (using right-closed xtdata-style format!)
    bars_2026_right = _make_synthetic_5m_bars(dates_2026, syms, left_closed=False, seed=202)
    bars_2026_right["day_str"] = pd.to_datetime(bars_2026_right["ts"] + UTC8_MS, unit="ms").dt.strftime("%Y-%m-%d")
    for d_str in dates_2026:
        day_bars = bars_2026_right[bars_2026_right["day_str"] == d_str].drop(columns=["day_str"])
        res_inc = update_daily_micro_5m(
            hub_inc,
            target_date=d_str,
            bars_5m_df=day_bars,
            bronze_dir=bronze_inc,
            hot_year=2026,
        )
        assert res_inc["ok"] is True
        assert res_inc["silver_rows"] == 3

    # Idempotency: re-running last day produces identical row counts & values
    last_d = dates_2026[-1]
    last_bars = bars_2026_right[bars_2026_right["day_str"] == last_d].drop(columns=["day_str"])
    res_dup = update_daily_micro_5m(hub_inc, target_date=last_d, bars_5m_df=last_bars, bronze_dir=bronze_inc, hot_year=2026)
    assert res_dup["ok"] is True

    # Verify bronze monthly archive created & deduplicated
    bronze_m = bronze_inc / "2026-01.parquet"
    assert bronze_m.is_file()
    assert pq.ParquetFile(bronze_m).metadata.num_rows == len(bars_2026_right)

    # Bit-for-bit 0.0 equality across ALL dates & ALL 18 Gold columns!
    st_inc = HubStore(hub_inc)
    df_all_full = st_full.load_features(groups=["fg_micro_5m"]).sort_values(["date", "code"]).reset_index(drop=True)
    df_all_inc = st_inc.load_features(groups=["fg_micro_5m"]).sort_values(["date", "code"]).reset_index(drop=True)
    assert len(df_all_full) == len(df_all_inc)
    assert df_all_full["date"].tolist() == df_all_inc["date"].tolist()
    assert df_all_full["code"].tolist() == df_all_inc["code"].tolist()
    for col in FG_MICRO_5M_COLS:
        a = df_all_full[col].to_numpy(dtype=np.float64)
        b = df_all_inc[col].to_numpy(dtype=np.float64)
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        valid = ~np.isnan(a)
        if np.any(valid):
            assert float(np.max(np.abs(a[valid] - b[valid]))) == 0.0


def test_hub_store_query_asof_guard_and_manifest_excludes_bronze(tmp_path: Path) -> None:
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-02", periods=15)]
    bars = _make_synthetic_5m_bars(dates, ["000001.XSHE", "600000.XSHG"], left_closed=True, seed=11)
    bronze = tmp_path / "bronze"
    bronze.mkdir()
    bars.to_parquet(bronze / "2025.parquet", index=False)

    hub = tmp_path / "hub_v2"
    build_all_micro_5m(bronze, hub, start_year=2025, emit_start_date="2025-01-02", hot_year=2026)

    store = HubStore(hub)
    assert "fg_micro_5m" in store.available_groups()

    df_core8 = store.load_features(groups=["micro_5m"], columns=list(MICRO_5M_CORE8_COLS), start="2025-01-06", end="2025-01-15")
    assert set(MICRO_5M_CORE8_COLS).issubset(set(df_core8.columns))
    assert df_core8["date"].max() <= pd.Timestamp("2025-01-15")

    with pytest.raises(LookAheadLeakError):
        store.load_features(groups=["fg_micro_5m"], start="2025-01-02", end="2025-01-20", as_of="2025-01-15")

    # Manifest tracks silver/micro_5m_daily & features/fg_micro_5m, NEVER external bronze
    manifest = build_manifest(hub, write=True)
    rel_paths = [s["rel_path"] for s in manifest["shards"]]
    assert "silver/micro_5m_daily/year=2025.parquet" in rel_paths
    assert "features/fg_micro_5m/year=2025.parquet" in rel_paths
    assert not any("bronze" in p for p in rel_paths)
    assert verify_manifest(hub)["ok"] is True


def test_sync_daily_non_blocking_micro_5m_hook(tmp_path: Path) -> None:
    from cn_data_hub.v2.cli import run_sync_daily

    hub = tmp_path / "hub_v2"
    (hub / "silver").mkdir(parents=True)
    (hub / "features").mkdir(parents=True)

    def fake_silver(silver_dir: Path, target_date: str | None = None) -> dict:
        return {"ok": True, "last_date": target_date or "2026-12-18", "appended_dates": ["2026-12-18"]}

    def fake_features(silver_dir: Path, out_dir: Path, target_date: str, lookback_days: int = 140) -> dict:
        return {"ok": True, "target_date": target_date}

    def failing_micro_5m(**kwargs) -> dict:
        raise RuntimeError("QMT unavailable on weekend")

    res = run_sync_daily(
        hub,
        target_date="2026-12-18",
        no_cloud=True,
        silver_update_fn=fake_silver,
        features_update_fn=fake_features,
        sync_micro_5m=True,
        micro_5m_sync_fn=failing_micro_5m,
    )
    assert res["ok"] is True
    assert res["local_ok"] is True
    assert res["steps"]["micro_5m"]["ok"] is False
    assert "QMT unavailable" in res["steps"]["micro_5m"]["error"]


def test_sync_micro_5m_from_xtdata_overlap_audit_and_unavailable(tmp_path: Path) -> None:
    from cn_data_hub.v2.micro_5m import sync_micro_5m_from_xtdata

    dates_init = ["2026-10-28", "2026-10-29", "2026-10-30"]
    dates_pull = ["2026-10-30", "2026-11-02"]
    syms = ["000001.XSHE", "600000.XSHG"]

    bronze = tmp_path / "bronze"
    bronze.mkdir()
    _make_synthetic_5m_bars(dates_init, syms, left_closed=True, seed=31).to_parquet(
        bronze / "2026-10.parquet", index=False
    )
    hub = tmp_path / "hub_v2"
    build_all_micro_5m(bronze, hub, start_year=2026, emit_start_date="2026-10-28", hot_year=2026)

    # Unavailable xtdata returns structured ok=False without raising
    res_err = sync_micro_5m_from_xtdata(
        hub,
        bronze_dir=bronze,
        start_date="2026-10-30",
        end_date="2026-11-02",
        fetch_bars_fn=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("ssh timeout")),
    )
    assert res_err["ok"] is False
    assert res_err["status"] == "xtdata_unavailable"

    # Successful pull computes overlap_audit (2026-10-30) and writes 2026-11.parquet + Silver/Gold
    # Use 12 stocks so overlap >= 20 rows if needed, or verify cleanly with 2 stocks + 2026-11-02
    syms12 = [f"0000{i:02d}.XSHE" for i in range(1, 13)]
    b_init12 = _make_synthetic_5m_bars(dates_init, syms12, left_closed=True, seed=55)
    b_init12.to_parquet(bronze / "2026-10.parquet", index=False)
    build_all_micro_5m(bronze, hub, start_year=2026, emit_start_date="2026-10-28", hot_year=2026)

    b_ov = _make_synthetic_5m_bars(["2026-10-29", "2026-10-30"], syms12, left_closed=False, seed=55)
    b_nov = _make_synthetic_5m_bars(["2026-11-02"], syms12, left_closed=False, seed=56)
    # Match exact 2026-10-30 bars by reusing b_init12 tail shifted +5min
    b_init12_right = b_init12.copy()
    b_init12_right["ts"] = b_init12_right["ts"] + 5 * 60 * 1000
    pulled = pd.concat([b_init12_right, b_nov], ignore_index=True)

    res_ok = sync_micro_5m_from_xtdata(
        hub,
        bronze_dir=bronze,
        start_date="2026-10-28",
        end_date="2026-11-02",
        fetch_bars_fn=lambda *a, **kw: pulled,
        min_daily_stocks=10,
        update_manifest=True,
    )
    assert res_ok["ok"] is True
    assert res_ok["overlap_audit"]["overlap_rows"] == 36
    assert res_ok["overlap_audit"]["close_median_diff_bp"] == 0.0
    assert (bronze / "2026-11.parquet").is_file()
    st = HubStore(hub)
    df_nov = st.load_features(groups=["fg_micro_5m"], start="2026-11-02", end="2026-11-02")
    assert len(df_nov) == 12
    assert verify_manifest(hub)["ok"] is True


def test_mixed_daily_and_fg_micro_5m_left_join_preserves_daily_rows(tmp_path: Path) -> None:
    from cn_data_hub.v2.contract import write_parquet_zstd_atomic
    from cn_data_hub.v2.features import feature_group_schema

    hub = tmp_path / "hub_v2"
    dates = pd.to_datetime(["2025-01-02", "2025-01-03"])
    # Daily fg_price_vol has 2 stocks x 2 days = 4 rows
    pv_schema = feature_group_schema("fg_price_vol")
    pv_data = {"date": [dates[0], dates[0], dates[1], dates[1]], "code": ["SH600000", "SZ000001", "SH600000", "SZ000001"]}
    for f in pv_schema:
        if f.name not in ("date", "code"):
            pv_data[f.name] = np.array([0.01, 0.02, 0.03, 0.04], dtype=np.float32)
    write_parquet_zstd_atomic(
        pd.DataFrame(pv_data),
        hub / "features" / "fg_price_vol" / "year=2025.parquet",
        schema=pv_schema,
    )

    # fg_micro_5m only has SH600000 (missing SZ000001!)
    bronze = tmp_path / "bronze"
    bronze.mkdir()
    _make_synthetic_5m_bars(["2025-01-02", "2025-01-03"], ["600000.XSHG"], left_closed=True, seed=9).to_parquet(
        bronze / "2025.parquet", index=False
    )
    build_all_micro_5m(bronze, hub, start_year=2025, emit_start_date="2025-01-02", hot_year=2026)

    st = HubStore(hub)
    # Put fg_micro_5m FIRST in groups list to verify daily group still anchors the left join
    df = st.load_features(groups=["fg_micro_5m", "price_vol"], columns=["m5_amt_hhi_1d", "roc_5"])
    assert len(df) == 4
    assert list(df.columns) == ["date", "code", "m5_amt_hhi_1d", "roc_5"]
    assert df[df["code"] == "SH600000"]["m5_amt_hhi_1d"].notna().all()
    assert df[df["code"] == "SZ000001"]["m5_amt_hhi_1d"].isna().all()
    assert df["roc_5"].notna().all()


def test_cr_same_rowcount_different_codes_never_misalign_and_u8_safe(tmp_path: Path) -> None:
    """CR Critical #1: fg_micro_5m & daily group with identical row counts but different codes must key-join, never blind-stitch."""
    from cn_data_hub.v2.contract import write_parquet_zstd_atomic
    from cn_data_hub.v2.features import feature_group_schema

    hub = tmp_path / "hub_v2"
    dates = pd.to_datetime(["2025-01-02", "2025-01-03"])
    pv_schema = feature_group_schema("fg_price_vol")
    # Daily has SH600000 & SZ000002 (4 rows total)
    pv_data = {"date": [dates[0], dates[0], dates[1], dates[1]], "code": ["SH600000", "SZ000002", "SH600000", "SZ000002"]}
    for f in pv_schema:
        if f.name not in ("date", "code"):
            pv_data[f.name] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    write_parquet_zstd_atomic(
        pd.DataFrame(pv_data),
        hub / "features" / "fg_price_vol" / "year=2025.parquet",
        schema=pv_schema,
    )

    # fg_micro_5m ALSO has 4 rows total, but for SH600000 & SZ000001 (NOT SZ000002)!
    bronze = tmp_path / "bronze"
    bronze.mkdir()
    _make_synthetic_5m_bars(["2025-01-02", "2025-01-03"], ["600000.XSHG", "000001.XSHE"], left_closed=True, seed=13).to_parquet(
        bronze / "2025.parquet", index=False
    )
    build_all_micro_5m(bronze, hub, start_year=2025, emit_start_date="2025-01-02", hot_year=2026)

    st = HubStore(hub)
    df = st.load_features(groups=["price_vol", "fg_micro_5m"], columns=["roc_5", "m5_amt_hhi_1d"])
    assert len(df) == 4
    # SZ000002 has NO 5m data -> MUST be NaN (NOT silently stitched with SZ000001's 5m values!)
    assert df[df["code"] == "SZ000002"]["m5_amt_hhi_1d"].isna().all()
    assert df[df["code"] == "SH600000"]["m5_amt_hhi_1d"].notna().all()

    # Also verify use_u8=True with fg_micro_5m falls back cleanly to features/fg_micro_5m without crashing
    df_u8 = st.load_features(groups=["fg_micro_5m"], columns=["m5_amt_hhi_1d"], use_u8=True, dequantize_u8=True)
    assert len(df_u8) == 4
    assert df_u8["m5_amt_hhi_1d"].dtype == np.float32

    # CR Important #6: compact training bundle recognizes fg_micro_5m columns as feature_cols
    from cn_data_hub.v2.query import load_compact_training_bundle

    bundle_p = tmp_path / "bundle.parquet"
    st.export_compact_training_bundle(
        bundle_p,
        groups=["price_vol", "fg_micro_5m"],
        columns=["roc_5", "m5_amt_hhi_1d"],
        universe_mask=None,
        extra_cols=(),
        quantize_u8=False,
    )
    b_ds = load_compact_training_bundle(bundle_p)
    assert "m5_amt_hhi_1d" in b_ds.feature_cols


def test_cr_commercial_bronze_preserved_and_overlap_breaker_and_long_suspension(tmp_path: Path) -> None:
    """CR Important #4, #5, #7, #8: preserve commercial pack with 'source' col, halt on >25bp overlap, handle long suspension."""
    from cn_data_hub.v2.micro_5m import _detect_left_closed_shift_ms, sync_micro_5m_from_xtdata

    # #5: full-array timestamp detection when >50,000 rows have 09:30 auction + 15:00 close
    arr_60k = np.concatenate([np.full(55_000, 9 * 60 + 30, dtype=np.int16), np.full(5_000, 15 * 60, dtype=np.int16)])
    assert _detect_left_closed_shift_ms(arr_60k, None) == 0

    # #4: commercial Bronze file containing 'source' column must NEVER be overwritten in-place
    bronze = tmp_path / "bronze"
    bronze.mkdir()
    b_comm = _make_synthetic_5m_bars(["2026-10-29", "2026-10-30"], ["000001.XSHE", "600000.XSHG"], left_closed=True, seed=21)
    b_comm["source"] = "derived_from_stocks_1m"
    comm_path = bronze / "2026-10.parquet"
    b_comm.to_parquet(comm_path, index=False)
    orig_bytes = comm_path.read_bytes()

    b_xt = _make_synthetic_5m_bars(["2026-10-30", "2026-11-02"], ["000001.XSHE", "600000.XSHG"], left_closed=False, seed=21)
    written = append_bronze_5m_month(bronze, b_xt)
    assert comm_path.read_bytes() == orig_bytes  # 100% untouched!
    assert (bronze / "2026-11.parquet").is_file()
    assert str(bronze / "2026-11.parquet") in written

    # #8: overlap parity breaker trips when fetched bars diverge > 25bp from existing Silver
    syms12 = [f"0000{i:02d}.XSHE" for i in range(1, 13)]
    b_ok = _make_synthetic_5m_bars(["2026-10-29", "2026-10-30"], syms12, left_closed=True, seed=77)
    b_ok.to_parquet(bronze / "2026-10.parquet", index=False)
    hub = tmp_path / "hub_v2"
    build_all_micro_5m(bronze, hub, start_year=2026, emit_start_date="2026-10-29", hot_year=2026)

    b_bad = b_ok.copy()
    b_bad["ts"] = b_bad["ts"] + 5 * 60 * 1000
    b_bad["close"] = b_bad["close"] * 1.10  # 1000bp divergence!
    b_bad["open"] = b_bad["open"] * 1.10
    res_trip = sync_micro_5m_from_xtdata(
        hub,
        bronze_dir=bronze,
        start_date="2026-10-29",
        end_date="2026-10-30",
        fetch_bars_fn=lambda *a, **kw: b_bad,
        max_overlap_diff_bp=25.0,
        min_daily_stocks=10,
    )
    assert res_trip["ok"] is False
    assert res_trip["status"] == "overlap_parity_failed"

    # #7: long suspension (>75 calendar days gap) still matches full batch build bit-for-bit!
    dates_early = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-07-01", periods=15)]
    date_resume = "2025-12-15"  # >150 calendar days later!
    b_early = _make_synthetic_5m_bars(dates_early, ["000001.XSHE"], left_closed=True, seed=91)
    b_resume = _make_synthetic_5m_bars([date_resume], ["000001.XSHE"], left_closed=True, seed=92)
    br_batch = tmp_path / "br_susp_batch"
    br_batch.mkdir()
    pd.concat([b_early, b_resume], ignore_index=True).to_parquet(br_batch / "2025.parquet", index=False)
    h_batch = tmp_path / "h_susp_batch"
    build_all_micro_5m(br_batch, h_batch, start_year=2025, emit_start_date="2025-07-01", hot_year=2026)

    br_inc = tmp_path / "br_susp_inc"
    br_inc.mkdir()
    b_early.to_parquet(br_inc / "2025.parquet", index=False)
    h_inc = tmp_path / "h_susp_inc"
    build_all_micro_5m(br_inc, h_inc, start_year=2025, emit_start_date="2025-07-01", hot_year=2026)
    update_daily_micro_5m(h_inc, target_date=date_resume, bars_5m_df=b_resume, lookback_calendar_days=40, hot_year=2026)

    df_b = HubStore(h_batch).load_features(groups=["fg_micro_5m"], start=date_resume, end=date_resume)
    df_i = HubStore(h_inc).load_features(groups=["fg_micro_5m"], start=date_resume, end=date_resume)
    assert float(df_b["m5_tail30_amt_share_20d"].iloc[0]) == float(df_i["m5_tail30_amt_share_20d"].iloc[0])
    assert float(df_b["m5_max_bar_ret_5d"].iloc[0]) == float(df_i["m5_max_bar_ret_5d"].iloc[0])


def test_cr_ssh_command_builder_uses_hms_and_file_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """CR Critical #2 & #3: xtdata 5m fetch uses YYYYMMDD000000..235959, shlex.quote, and cfg.json file (not argv)."""
    import subprocess
    from cn_data_hub.v2 import micro_5m

    captured: dict = {}

    def fake_run(cmd, input=None, **kwargs):
        captured["cmd"] = cmd
        captured["script"] = input.decode("utf-8") if isinstance(input, (bytes, bytearray)) else str(input)
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    micro_5m._default_fetch_xtdata_bars_via_ssh(
        ["000001.SZ", "600000.SH"],
        "2026-11-01",
        "2026-12-18",
        win_python="/mnt/c/Program Files/Python/python.exe",
    )
    script = captured["script"]
    # Inspect decoded cfg payload embedded in script
    import base64, json, re

    b64_matches = re.findall(r'echo "([A-Za-z0-9+/=]+)" \| base64 -d', script)
    decoded = [base64.b64decode(m).decode("utf-8") for m in b64_matches]
    cfg_decoded = [d for d in decoded if d.lstrip().startswith("{")][0]
    cfg_obj = json.loads(cfg_decoded)
    assert cfg_obj["start_time"] == "20261101000000"
    assert cfg_obj["end_time"] == "20261218235959"
    assert "'/mnt/c/Program Files/Python/python.exe'" in script  # shlex.quote
    assert "cfg.json" in script  # config passed via file, not Windows argv!
    py_decoded = [d for d in decoded if "download_history_data2" in d][0]
    assert "incrementally=False" in py_decoded
    assert "* 100.0" in py_decoded
    assert "< /dev/null" in script


def test_cr2_xtdata_completeness_guard_self_heal_watermark_shift_false_and_stale_ytd_cleanup(
    tmp_path: Path,
) -> None:
    """CR2 P1-1, P2-2, P3-2:
    - P1-1: partial xtdata fetch (<80% of daily equities or <min_daily_stocks) aborts without advancing watermark;
      an already-incomplete last_dt in Silver auto-rewinds eff_start to last_dt for self-healing.
    - P2-2: build_all_micro_5m removes stale year=YYYY_ytd.parquet when freezing year=YYYY.parquet (yr < hot_year).
    - P3-2: sync_micro_5m_from_xtdata defaults shift_plus_5min=False so malformed 09:30 bars never mis-shift +5m.
    """
    from cn_data_hub.v2.contract import write_parquet_zstd_atomic
    from cn_data_hub.v2.micro_5m import sync_micro_5m_from_xtdata

    # --- P2-2: stale _ytd cleanup when hot_year advances ---
    bronze_roll = tmp_path / "bronze_roll"
    bronze_roll.mkdir()
    b_2026 = _make_synthetic_5m_bars(["2026-10-29", "2026-10-30"], ["000001.XSHE", "600000.XSHG"], left_closed=True, seed=3)
    b_2026.to_parquet(bronze_roll / "2026-10.parquet", index=False)
    hub_roll = tmp_path / "hub_roll"
    build_all_micro_5m(bronze_roll, hub_roll, start_year=2026, emit_start_date="2026-10-29", hot_year=2026)
    assert (hub_roll / "silver" / "micro_5m_daily" / "year=2026_ytd.parquet").is_file()
    assert (hub_roll / "features" / "fg_micro_5m" / "year=2026_ytd.parquet").is_file()

    # Roll into 2027 -> freezes 2026 cold shard and removes stale 2026_ytd shard
    build_all_micro_5m(bronze_roll, hub_roll, start_year=2026, emit_start_date="2026-10-29", hot_year=2027)
    assert (hub_roll / "silver" / "micro_5m_daily" / "year=2026.parquet").is_file()
    assert not (hub_roll / "silver" / "micro_5m_daily" / "year=2026_ytd.parquet").exists()
    assert (hub_roll / "features" / "fg_micro_5m" / "year=2026.parquet").is_file()
    assert not (hub_roll / "features" / "fg_micro_5m" / "year=2026_ytd.parquet").exists()

    # --- P1-1: cross-section completeness guard against daily equities ---
    syms10 = [f"0000{i:02d}.XSHE" for i in range(1, 11)]
    hub_codes10 = [f"SZ0000{i:02d}" for i in range(1, 11)]
    hub = tmp_path / "hub_guard"
    bronze = tmp_path / "bronze_guard"
    bronze.mkdir()

    # Create daily Silver bars_1d/equities for 2026-10-30 and 2026-11-02 (10 active stocks each)
    eq_rows = [
        {"date": pd.Timestamp(d), "code": c, "amount_yuan": 5e7}
        for d in ("2026-10-30", "2026-11-02")
        for c in hub_codes10
    ]
    eq_dir = hub / "silver" / "bars_1d" / "equities"
    eq_dir.mkdir(parents=True)
    pd.DataFrame(eq_rows).to_parquet(eq_dir / "year=2026_ytd.parquet", index=False)

    # Seed full 2026-10-30 (10/10 stocks)
    _make_synthetic_5m_bars(["2026-10-30"], syms10, left_closed=True, seed=41).to_parquet(
        bronze / "2026-10.parquet", index=False
    )
    build_all_micro_5m(bronze, hub, start_year=2026, emit_start_date="2026-10-30", hot_year=2026)

    # Partial pull on 2026-11-02: only 3/10 stocks (30% < 80%) -> MUST abort without writing!
    b_partial = _make_synthetic_5m_bars(["2026-11-02"], syms10[:3], left_closed=False, seed=42)
    res_inc = sync_micro_5m_from_xtdata(
        hub,
        bronze_dir=bronze,
        start_date=None,
        end_date="2026-11-02",
        fetch_bars_fn=lambda *a, **kw: b_partial,
    )
    assert res_inc["ok"] is False
    assert res_inc["status"] == "incomplete_cross_section"
    assert not (bronze / "2026-11.parquet").exists()
    # Silver max date must remain 2026-10-30 (watermark NOT polluted!)
    s_tbl = pq.read_table(hub / "silver" / "micro_5m_daily" / "year=2026_ytd.parquet").to_pandas()
    assert pd.to_datetime(s_tbl["date"]).max() == pd.Timestamp("2026-10-30")

    # Also test absolute min_daily_stocks floor when bars_1d/equities has no row for a date
    res_abs = sync_micro_5m_from_xtdata(
        hub,
        bronze_dir=bronze,
        start_date="2026-11-03",
        end_date="2026-11-03",
        fetch_bars_fn=lambda *a, **kw: _make_synthetic_5m_bars(["2026-11-03"], syms10[:3], left_closed=False, seed=43),
    )
    assert res_abs["ok"] is False
    assert res_abs["status"] == "incomplete_cross_section"

    # Self-healing watermark: simulate an existing incomplete last_dt (only 3/10 rows on 2026-11-02 in Silver)
    update_daily_micro_5m(hub, target_date="2026-11-02", bars_5m_df=b_partial, bronze_dir=None, hot_year=2026)
    captured_windows: list[tuple[str, str]] = []
    b_full_nov2 = _make_synthetic_5m_bars(["2026-11-02"], syms10, left_closed=False, seed=44)

    def _capture_and_return(codes_arg, s_d, e_d, **kw):
        captured_windows.append((s_d, e_d))
        return b_full_nov2

    res_heal = sync_micro_5m_from_xtdata(
        hub,
        bronze_dir=bronze,
        start_date=None,
        end_date="2026-11-02",
        fetch_bars_fn=_capture_and_return,
    )
    assert res_heal["ok"] is True
    assert captured_windows == [("2026-11-02", "2026-11-02")]  # auto-rewound to incomplete last_dt!
    s_healed = pq.read_table(hub / "silver" / "micro_5m_daily" / "year=2026_ytd.parquet").to_pandas()
    assert int((pd.to_datetime(s_healed["date"]) == pd.Timestamp("2026-11-02")).sum()) == 10

    # --- P3-2: xtdata defaults to shift_plus_5min=False ---
    # Construct malformed feed that has 09:30 auction bar and misses 15:00 -> must NOT shift +5m into a fake 48-bar day!
    b_malformed = _make_synthetic_5m_bars(["2026-11-03"], syms10, left_closed=True, seed=45)  # 09:30..14:55 (no 15:00!)
    res_noshift = sync_micro_5m_from_xtdata(
        hub,
        bronze_dir=bronze,
        start_date="2026-11-03",
        end_date="2026-11-03",
        fetch_bars_fn=lambda *a, **kw: b_malformed,
        min_daily_stocks=1,
    )
    # Without auto-shifting +5m, 09:30 is dropped & 15:00 is missing -> 47 bars != 48 -> 0 valid stock-days -> ok=False!
    assert res_noshift["ok"] is False



