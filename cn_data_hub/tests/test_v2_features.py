"""Offline unit & anti-leakage tests for Phase 2 Gold Feature Store, Reader SDK & Legacy Views."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cn_data_hub import io as hub_io
from cn_data_hub.v2.bitemporal import tag_static_snapshot
from cn_data_hub.v2.contract import (
    BENCHMARK_BAR_SCHEMA,
    EQUITY_BAR_SCHEMA,
    FEATURE_GROUP_DIRS,
    HubManifest,
    LookAheadLeakError,
    PIT_FUNDAMENTAL_LEDGER_SCHEMA,
    PIT_INTERVAL_SCHEMA,
    SILVER_ASHARE_INTERVALS_RELPATH,
    SILVER_CSI300_INTERVALS_RELPATH,
    SILVER_DOMAIN_RELPATHS,
    SILVER_PIT_YJBB_RELPATH,
    SILVER_STATIC_SNAPSHOTS_RELPATH,
    shard_filename,
    write_parquet_zstd_atomic,
)
from cn_data_hub.v2.features import (
    FEATURE_GROUP_COLUMNS,
    LEGACY_BASE42_FEATURES,
    MARKET_REGIME_COLS,
    MODEL_FEATURES_106,
    build_all_features,
    build_u8_feature_mirror,
    update_daily_features,
)
from cn_data_hub.v2.legacy_views import (
    assert_safe_sandbox_dir,
    project_csi300_v2_view,
    project_small_cap_v2_view,
    project_star_picker_view,
)
from cn_data_hub.v2.query import (
    HubStore,
    export_compact_training_bundle,
    load_compact_training_bundle,
)


def _build_synthetic_silver_hub(hub_root: Path, *, max_date: str | None = None) -> dict[str, object]:
    """Create a realistic, deterministic multi-year (2024..2026) synthetic Silver Lake in ``hub_root``."""
    rng = np.random.default_rng(20261216)
    silver_dir = hub_root / "silver"

    cal_all = pd.bdate_range("2024-06-03", "2026-04-30")
    if max_date is not None:
        cal = cal_all[cal_all <= pd.Timestamp(max_date)]
    else:
        cal = cal_all

    codes = (
        [f"SH600{100 + i:03d}" for i in range(10)]
        + [f"SZ000{200 + i:03d}" for i in range(8)]
        + [f"SZ300{300 + i:03d}" for i in range(6)]
        + [f"SH688{400 + i:03d}" for i in range(6)]
    )
    codes = sorted(codes)
    n_days_full = len(cal_all)
    n_codes = len(codes)

    # Generate full paths first using fixed RNG so truncated Silver has identical history <= max_date!
    rets = rng.normal(0.0004, 0.022, size=(n_days_full, n_codes)).astype(np.float64)
    raw_close_full = (15.0 * np.exp(np.cumsum(rets, axis=0))).astype(np.float32)
    adj_factor_full = np.ones((n_days_full, n_codes), dtype=np.float32)
    adj_factor_full[n_days_full // 2 :, :5] = 1.25  # simulated corporate action split
    adj_close_full = (raw_close_full * adj_factor_full).astype(np.float32)
    raw_open_full = (raw_close_full * (1.0 + rng.normal(0.0, 0.006, size=(n_days_full, n_codes)))).astype(np.float32)
    raw_high_full = (np.maximum(raw_open_full, raw_close_full) * (1.0 + np.abs(rng.normal(0.0, 0.008, size=(n_days_full, n_codes))))).astype(np.float32)
    raw_low_full = (np.minimum(raw_open_full, raw_close_full) * (1.0 - np.abs(rng.normal(0.0, 0.008, size=(n_days_full, n_codes))))).astype(np.float32)
    adj_open_full = (raw_open_full * adj_factor_full).astype(np.float32)

    vol_shares_full = rng.uniform(2.0e6, 2.5e7, size=(n_days_full, n_codes)).astype(np.float32)
    vwap_true = (0.5 * (raw_open_full + raw_close_full)).astype(np.float32)
    amount_full = (vol_shares_full * vwap_true).astype(np.float32)
    turn_full = rng.uniform(0.5, 8.0, size=(n_days_full, n_codes)).astype(np.float32)
    mv_base = np.linspace(1.5e9, 4.0e10, n_codes, dtype=np.float32)[None, :]
    circ_mv_full = (mv_base * (raw_close_full / 15.0)).astype(np.float32)

    n_d = len(cal)
    rows: list[dict[str, object]] = []
    ipo_base = pd.Timestamp("2018-01-02")
    for t in range(n_d):
        dt = cal[t]
        for j, code in enumerate(codes):
            ipo_dt = ipo_base if j < 20 else pd.Timestamp("2023-06-01")
            ld = int((dt - ipo_dt).days)
            board = (
                "star"
                if code.startswith("SH68")
                else ("chinext" if code.startswith("SZ30") else ("main_sh" if code.startswith("SH") else "main_sz"))
            )
            rows.append(
                {
                    "date": dt,
                    "code": code,
                    "board": board,
                    "raw_open": float(raw_open_full[t, j]),
                    "raw_high": float(raw_high_full[t, j]),
                    "raw_low": float(raw_low_full[t, j]),
                    "raw_close": float(raw_close_full[t, j]),
                    "adj_open": float(adj_open_full[t, j]),
                    "adj_close": float(adj_close_full[t, j]),
                    "adj_factor": float(adj_factor_full[t, j]),
                    "vol_shares": float(vol_shares_full[t, j]),
                    "amount_yuan": float(amount_full[t, j]),
                    "turn_pct": float(turn_full[t, j]),
                    "float_shares": float(circ_mv_full[t, j] / max(float(raw_close_full[t, j]), 0.1)),
                    "circ_mv": float(circ_mv_full[t, j]),
                    "listed_days": ld,
                    "is_st": False,
                    "limit_up_open": False,
                    "limit_down_open": False,
                    "limit_up_close": bool(rets[t, j] > 0.085),
                    "limit_down_close": bool(rets[t, j] < -0.085),
                    "industry_id": int(j % 4),
                    "exact_pit_fin_risk": False,
                }
            )

    eq_df = pd.DataFrame(rows).sort_values(["date", "code"]).reset_index(drop=True)
    eq_dir = silver_dir / SILVER_DOMAIN_RELPATHS["equities"]
    for yr, grp in eq_df.groupby(eq_df["date"].dt.year):
        fname = shard_filename(int(yr), hot_year=2026)
        write_parquet_zstd_atomic(grp.reset_index(drop=True), eq_dir / fname, schema=EQUITY_BAR_SCHEMA)

    # Benchmarks
    bm_rows: list[dict[str, object]] = []
    for bm_i, bm_code in enumerate(("SH000300", "SH000852", "SZ399303")):
        bm_close = 3500.0 * np.exp(np.cumsum(rets[:n_d, bm_i] * 0.5))
        for t in range(n_d):
            c_val = float(bm_close[t])
            bm_rows.append(
                {
                    "date": cal[t],
                    "code": bm_code,
                    "open": c_val,
                    "high": c_val * 1.005,
                    "low": c_val * 0.995,
                    "close": c_val,
                    "vol_shares": 1.0e8,
                    "amount_yuan": 1.0e11,
                    "turn_pct": 1.2,
                }
            )
    bm_df = pd.DataFrame(bm_rows).sort_values(["date", "code"]).reset_index(drop=True)
    write_parquet_zstd_atomic(bm_df, silver_dir / SILVER_DOMAIN_RELPATHS["benchmarks"], schema=BENCHMARK_BAR_SCHEMA)

    # PIT Fundamental Ledger (including exact filing date test + bitemporal restatement test)
    ind_names = ["半导体", "白酒Ⅱ", "电力", "银行Ⅱ"]
    quarters = [
        ("20231231", "2023-12-31", "2024-04-10"),
        ("20240331", "2024-03-31", "2024-04-25"),
        ("20240630", "2024-06-30", "2024-08-20"),
        ("20240930", "2024-09-30", "2024-10-24"),
        ("20241231", "2024-12-31", "2025-04-15"),  # Tuesday trading day -> effective 2025-04-16!
        ("20250331", "2025-03-31", "2025-04-28"),
        ("20250630", "2025-06-30", "2025-08-22"),
        ("20250930", "2025-09-30", "2025-10-27"),
        ("20251231", "2025-12-31", "2026-04-10"),
    ]
    pit_rows: list[dict[str, object]] = []
    cutoff_ts = cal[-1]
    for j, code in enumerate(codes):
        for q_idx, (q_str, rd_str, nd_str) in enumerate(quarters):
            nd_ts = pd.Timestamp(nd_str)
            if max_date is not None and nd_ts > cutoff_ts:
                continue
            roe_v = float(8.0 + j * 0.4 + q_idx * 1.1)
            pit_rows.append(
                {
                    "code": code,
                    "report_date": pd.Timestamp(rd_str),
                    "quarter": q_str,
                    "first_notice_ts": nd_ts,
                    "notice_source": "curr_yjbb",
                    "revision_seq": 0,
                    "is_restatement": False,
                    "eps": float(0.5 + 0.05 * q_idx),
                    "rev": float(1.2e9 * (1.0 + 0.05 * q_idx)),
                    "rev_yoy": float(12.0 + q_idx),
                    "rev_qoq": float(3.0 + 0.5 * q_idx),
                    "np": float(1.8e8 * (1.0 + 0.06 * q_idx)),
                    "np_yoy": float(15.0 + 1.5 * q_idx),
                    "np_qoq": float(4.0 + 0.5 * q_idx),
                    "bps": float(6.0 + 0.2 * j),
                    "roe": roe_v,
                    "ocf_ps": float(0.6 + 0.04 * q_idx),
                    "gross_margin": float(35.0 + j * 0.5),
                    "industry": ind_names[j % 4],
                    "industry_id": int(j % 4),
                    "first_notice_ts_safe": nd_ts,
                }
            )
        # Add a bitemporal restatement for 2025Q1 filed on 2025-07-15 on codes[0]
        rest_nd = pd.Timestamp("2025-07-15")
        if j == 0 and (max_date is None or rest_nd <= cutoff_ts):
            pit_rows.append(
                {
                    "code": code,
                    "report_date": pd.Timestamp("2025-03-31"),
                    "quarter": "20250331",
                    "first_notice_ts": rest_nd,
                    "notice_source": "restatement",
                    "revision_seq": 1,
                    "is_restatement": True,
                    "eps": 1.25,
                    "rev": 2.5e9,
                    "rev_yoy": 40.0,
                    "rev_qoq": 15.0,
                    "np": 4.5e8,
                    "np_yoy": 55.0,
                    "np_qoq": 20.0,
                    "bps": 7.5,
                    "roe": 25.0,
                    "ocf_ps": 1.1,
                    "gross_margin": 42.0,
                    "industry": ind_names[0],
                    "industry_id": 0,
                    "first_notice_ts_safe": rest_nd,
                }
            )

    pit_df = pd.DataFrame(pit_rows)
    write_parquet_zstd_atomic(pit_df, silver_dir / SILVER_PIT_YJBB_RELPATH, schema=PIT_FUNDAMENTAL_LEDGER_SCHEMA)

    # Universe & CSI300 intervals + static snapshot guard metadata
    ashare_iv = pd.DataFrame(
        {
            "code": codes,
            "valid_from": [ipo_base] * n_codes,
            "valid_to": [pd.NaT] * n_codes,
            "known_from": [ipo_base] * n_codes,
            "universe": ["ashare"] * n_codes,
        }
    )
    write_parquet_zstd_atomic(ashare_iv, silver_dir / SILVER_ASHARE_INTERVALS_RELPATH, schema=PIT_INTERVAL_SCHEMA)

    csi_iv = pd.DataFrame(
        {
            "code": codes[:10],
            "valid_from": [pd.Timestamp("2020-01-01")] * 10,
            "valid_to": [pd.Timestamp("2025-06-30")] * 5 + [pd.NaT] * 5,
            "known_from": [pd.Timestamp("2020-01-01")] * 10,
            "universe": ["csi300"] * 10,
        }
    )
    write_parquet_zstd_atomic(csi_iv, silver_dir / SILVER_CSI300_INTERVALS_RELPATH, schema=PIT_INTERVAL_SCHEMA)

    hub_io.save_json_atomic(
        silver_dir / "pit_intervals" / "industry_dict.json",
        {"id_to_name": {str(i): nm for i, nm in enumerate(ind_names)}},
    )
    hub_io.save_json_atomic(
        silver_dir / SILVER_STATIC_SNAPSHOTS_RELPATH,
        {
            "datasets": {
                "ths_cn_concept_snapshot": {
                    "is_static_snapshot": True,
                    "valid_from": "2026-12-15",
                }
            }
        },
    )
    return {"cal": cal, "codes": codes, "silver_dir": silver_dir}


def test_zero_qlib_import_and_schema_contracts() -> None:
    import ast
    import os
    import subprocess

    for mod_name in ("cn_data_hub.v2.features", "cn_data_hub.v2.query", "cn_data_hub.v2.legacy_views"):
        mod = sys.modules[mod_name]
        tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "qlib" and not alias.name.startswith("qlib.")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module != "qlib" and not node.module.startswith("qlib.")

    # Verify in a clean subprocess so running alongside other test suites that import qlib never conflicts
    repo_root = str(Path(__file__).resolve().parents[2])
    sub_env = dict(os.environ)
    sub_env["PYTHONPATH"] = repo_root + (os.pathsep + sub_env["PYTHONPATH"] if sub_env.get("PYTHONPATH") else "")
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import cn_data_hub.v2.features, cn_data_hub.v2.query, cn_data_hub.v2.legacy_views; "
            "assert 'qlib' not in sys.modules, 'qlib unexpectedly imported!'",
        ],
        check=True,
        env=sub_env,
    )
    assert len(MODEL_FEATURES_106) == 106
    assert len(LEGACY_BASE42_FEATURES) == 42
    assert set(LEGACY_BASE42_FEATURES).issubset(set(MODEL_FEATURES_106))
    assert len(MARKET_REGIME_COLS) == 32
    assert tuple(FEATURE_GROUP_COLUMNS.keys()) == FEATURE_GROUP_DIRS


def test_build_all_features_shards_and_strict_pit_causality(tmp_path: Path) -> None:
    hub_root = tmp_path / "hub_v2"
    info = _build_synthetic_silver_hub(hub_root)
    codes: list[str] = info["codes"]  # type: ignore[assignment]

    meta = build_all_features(hub_root / "silver", hub_root / "features", hot_year=2026)
    assert meta["pit_audit"]["same_day_or_future_notice_leaks"] == 0
    assert meta["n_universe_stocks"] == len(codes)
    assert len(str(meta.get("features_py_sha256", ""))) == 64
    assert len(str(meta.get("silver_manifest_sha256", ""))) == 64

    u8_meta = build_u8_feature_mirror(hub_root / "features", hub_root / "features_u8", max_workers=2)
    assert u8_meta["shard_count"] == 15
    assert u8_meta["features_py_sha256"] == meta["features_py_sha256"]

    for grp in FEATURE_GROUP_DIRS:
        g_dir = hub_root / "features" / grp
        assert (g_dir / "year=2024.parquet").is_file()
        assert (g_dir / "year=2025.parquet").is_file()
        assert (g_dir / "year=2026_ytd.parquet").is_file()
        pf = pq.ParquetFile(g_dir / "year=2025.parquet")
        assert pf.metadata.row_group(0).column(2).compression == "ZSTD"
        for field in pf.schema_arrow:
            if field.name not in ("date", "code"):
                assert field.type == pa.float32()

    store = HubStore(hub_root)
    u8_sample = store.load_features(groups=["price_vol"], columns=["roc_5"], start="2025-04-14", end="2025-04-16", use_u8=True)
    assert u8_sample["roc_5"].dtype == np.uint8
    deq_sample = store.load_features(groups=["price_vol"], columns=["roc_5"], start="2025-04-14", end="2025-04-16", use_u8=True, dequantize_u8=True)
    assert deq_sample["roc_5"].dtype == np.float32
    c0 = codes[0]
    pit_df = store.load_features(
        groups=["pit_fundamental"],
        codes=[c0],
        start="2025-04-14",
        end="2025-07-18",
    )
    assert isinstance(pit_df, pd.DataFrame)
    by_dt = pit_df.set_index("date")

    # 2024Q4 filed on 2025-04-15 MUST NOT appear on 2025-04-15 (strictly NOTICE_DATE < trade_date!)
    roe_apr14 = float(by_dt.loc[pd.Timestamp("2025-04-14"), "pit_roe_val"])
    roe_apr15 = float(by_dt.loc[pd.Timestamp("2025-04-15"), "pit_roe_val"])
    roe_apr16 = float(by_dt.loc[pd.Timestamp("2025-04-16"), "pit_roe_val"])
    assert roe_apr15 == pytest.approx(roe_apr14, abs=1e-7)
    assert roe_apr16 != pytest.approx(roe_apr15, abs=1e-4)
    assert float(by_dt.loc[pd.Timestamp("2025-04-16"), "pit_days_since_notice"]) == pytest.approx(0.0, abs=1e-6)
    assert float(by_dt.loc[pd.Timestamp("2025-04-16"), "pit_pead_active"]) == 1.0

    # Restatement filed on 2025-07-15 MUST NOT leak into 2025-07-15 or earlier, only >= 2025-07-16!
    np_yoy_jul14 = float(by_dt.loc[pd.Timestamp("2025-07-14"), "pit_np_yoy"])
    np_yoy_jul15 = float(by_dt.loc[pd.Timestamp("2025-07-15"), "pit_np_yoy"])
    np_yoy_jul16 = float(by_dt.loc[pd.Timestamp("2025-07-16"), "pit_np_yoy"])
    assert np_yoy_jul15 == pytest.approx(np_yoy_jul14, abs=1e-7)
    assert np_yoy_jul16 == pytest.approx(0.55, abs=1e-6)


def test_truncation_invariance_zero_diff_and_stream_batch_parity(tmp_path: Path) -> None:
    full_hub = tmp_path / "full_hub"
    info = _build_synthetic_silver_hub(full_hub)
    cal: pd.DatetimeIndex = info["cal"]  # type: ignore[assignment]
    build_all_features(full_hub / "silver", full_hub / "features", hot_year=2026)

    # 1. Truncation invariance at 2025-06-30 -> exact 0.0 diff!
    cutoff = "2025-06-30"
    trunc_hub = tmp_path / "trunc_hub"
    _build_synthetic_silver_hub(trunc_hub, max_date=cutoff)
    build_all_features(trunc_hub / "silver", trunc_hub / "features", hot_year=2026)

    full_store = HubStore(full_hub)
    trunc_store = HubStore(trunc_hub)

    df_full_cut = full_store.load_features(end=cutoff).sort_values(["date", "code"]).reset_index(drop=True)
    df_trunc = trunc_store.load_features(end=cutoff).sort_values(["date", "code"]).reset_index(drop=True)
    assert len(df_full_cut) == len(df_trunc)
    for col in df_full_cut.columns:
        if col in ("date", "code"):
            assert (df_full_cut[col].values == df_trunc[col].values).all()
        else:
            a = df_full_cut[col].to_numpy(dtype=np.float64)
            b = df_trunc[col].to_numpy(dtype=np.float64)
            assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN mismatch in {col}"
            fin = np.isfinite(a)
            if np.any(fin):
                assert float(np.max(np.abs(a[fin] - b[fin]))) == 0.0, f"Non-zero truncation diff in {col}"

    reg_full = full_store.load_regime(end=cutoff)
    reg_trunc = trunc_store.load_regime(end=cutoff)
    for col in MARKET_REGIME_COLS:
        a = reg_full[col].to_numpy(dtype=np.float64)
        b = reg_trunc[col].to_numpy(dtype=np.float64)
        assert np.array_equal(np.isnan(a), np.isnan(b))
        fin = np.isfinite(a)
        if np.any(fin):
            assert float(np.max(np.abs(a[fin] - b[fin]))) == 0.0

    # 2. Stream-Batch Isomorphism: build up to T-1, then update_daily_features(target_date=T, lookback_days=140)
    target_dt = cal[-1]
    prev_dt = cal[-2]
    stream_hub = tmp_path / "stream_hub"
    _build_synthetic_silver_hub(stream_hub)
    build_all_features(stream_hub / "silver", stream_hub / "features", end_date=prev_dt, hot_year=2026)

    upd = update_daily_features(
        stream_hub / "silver",
        stream_hub / "features",
        target_date=target_dt,
        lookback_days=140,
    )
    assert upd["ok"] is True
    assert upd["window_trading_days"] == 140

    stream_store = HubStore(stream_hub)
    batch_day = full_store.load_features(start=target_dt, end=target_dt).sort_values("code").reset_index(drop=True)
    stream_day = stream_store.load_features(start=target_dt, end=target_dt).sort_values("code").reset_index(drop=True)
    assert len(batch_day) == len(stream_day)

    max_diff = 0.0
    for col in batch_day.columns:
        if col in ("date", "code"):
            assert (batch_day[col].values == stream_day[col].values).all()
            continue
        a = batch_day[col].to_numpy(dtype=np.float64)
        b = stream_day[col].to_numpy(dtype=np.float64)
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"Stream-batch NaN mismatch on {col}"
        fin = np.isfinite(a)
        if np.any(fin):
            d = float(np.max(np.abs(a[fin] - b[fin])))
            max_diff = max(max_diff, d)
            assert d < 1e-6, f"Stream-batch diff {d} >= 1e-6 on {col}"

    reg_b = full_store.load_regime(start=target_dt, end=target_dt)
    reg_s = stream_store.load_regime(start=target_dt, end=target_dt)
    for col in MARKET_REGIME_COLS:
        a = reg_b[col].to_numpy(dtype=np.float64)
        b = reg_s[col].to_numpy(dtype=np.float64)
        fin = np.isfinite(a) & np.isfinite(b)
        if np.any(fin):
            assert float(np.max(np.abs(a[fin] - b[fin]))) < 1e-6

    # Re-running update_daily_features on target_dt must be strictly idempotent
    upd2 = update_daily_features(
        stream_hub / "silver",
        stream_hub / "features",
        target_date=target_dt,
        lookback_days=140,
    )
    assert upd2["shard_row_counts"] == upd["shard_row_counts"]


def test_query_projection_bitemporal_guards_bundles_and_legacy_views(tmp_path: Path) -> None:
    hub_root = tmp_path / "hub_v2"
    info = _build_synthetic_silver_hub(hub_root)
    codes: list[str] = info["codes"]  # type: ignore[assignment]
    build_all_features(hub_root / "silver", hub_root / "features", hot_year=2026)

    manifest = HubManifest.scan_hub(hub_root)
    manifest.save(hub_root / "manifests" / "manifest.json")

    store = HubStore(hub_root)
    assert store.manifest_sha256 == manifest.manifest_sha256

    # Fast multi-group column projection + named universe mask
    sub = store.load_features(
        groups=["price_vol", "pit_fundamental"],
        columns=["roc_5", "vol_20", "pit_roe_val", "pit_bp"],
        start="2025-01-01",
        end="2026-04-30",
        universe_mask="in_train2000",
    )
    assert list(sub.columns) == ["date", "code", "roc_5", "vol_20", "pit_roe_val", "pit_bp"]
    assert not sub.empty

    # Dynamic PIT CSI300 universe mask (10 constituents before 2025-06-30, 5 constituents after 2025-06-30)
    csi_pre = store.load_features(columns=["roc_5"], start="2025-06-02", end="2025-06-02", universe_mask="csi300")
    csi_post = store.load_features(columns=["roc_5"], start="2025-07-02", end="2025-07-02", universe_mask="csi300")
    assert csi_pre["code"].nunique() == 10
    assert csi_post["code"].nunique() == 5

    # Anti-leakage gatekeepers -> LookAheadLeakError!
    with pytest.raises(LookAheadLeakError):
        store.load_features(columns=["roc_5"], start="2025-01-01", end="2025-08-01", as_of="2025-06-01")

    with pytest.raises(LookAheadLeakError):
        store.load_features(
            columns=["roc_5"],
            start="2025-01-01",
            end="2025-06-01",
            universe_mask="ths_cn_concept_snapshot",
        )

    static_df = tag_static_snapshot(
        pd.DataFrame({"date": [pd.Timestamp("2025-05-06")], "code": [codes[0]]}),
        valid_from="2026-12-15",
        dataset_name="concept_today",
    )
    with pytest.raises(LookAheadLeakError):
        store.load_features(columns=["roc_5"], start="2025-05-01", end="2025-05-10", universe_mask=static_df)

    # Compact training bundles (float32 & uint8 per-date cross-sectional rank)
    f32_bundle = tmp_path / "bundle_f32.parquet"
    u8_bundle = tmp_path / "bundle_u8.parquet"
    r_f32 = export_compact_training_bundle(
        store,
        f32_bundle,
        columns="base42",
        start="2025-01-01",
        end="2026-04-30",
        quantize_u8=False,
    )
    r_u8 = export_compact_training_bundle(
        store,
        u8_bundle,
        columns="base42",
        start="2025-01-01",
        end="2026-04-30",
        quantize_u8=True,
    )
    assert r_u8["size_bytes"] < r_f32["size_bytes"]
    assert r_u8["manifest_sha256"] == manifest.manifest_sha256

    ds_u8 = load_compact_training_bundle(u8_bundle, dequantize_float32=False)
    assert ds_u8.quantized_u8 is True
    assert ds_u8.df["roc_5"].dtype == np.uint8
    X_deq = ds_u8.feature_matrix(dtype=np.float32)
    assert X_deq.dtype == np.float32
    assert np.nanmin(X_deq) >= 0.0 and np.nanmax(X_deq) <= 1.0

    # Zero cross-date leakage in uint8 quantization
    u8_trunc = tmp_path / "bundle_u8_trunc.parquet"
    export_compact_training_bundle(
        store,
        u8_trunc,
        columns=["roc_5", "vol_20"],
        start="2025-01-01",
        end="2025-06-30",
        quantize_u8=True,
    )
    df_u8_full = load_compact_training_bundle(u8_bundle).df
    df_u8_full_sub = df_u8_full[df_u8_full["date"] <= pd.Timestamp("2025-06-30")][["date", "code", "roc_5", "vol_20"]]
    df_u8_tr = load_compact_training_bundle(u8_trunc).df[["date", "code", "roc_5", "vol_20"]]
    pd.testing.assert_frame_equal(df_u8_full_sub.reset_index(drop=True), df_u8_tr.reset_index(drop=True))

    # Legacy views read-only projections & protected live directory guard
    with pytest.raises(PermissionError):
        assert_safe_sandbox_dir("~/.qlib/qlib_data/cn_data_full")
    with pytest.raises(PermissionError):
        assert_safe_sandbox_dir("~/.qlib/small_cap_v2_cache")

    sc_out = project_small_cap_v2_view(store, start="2025-01-01", end="2025-12-31", out_dir=tmp_path / "sb_sc")
    assert Path(sc_out["written"]["dataset_path"]).is_file()
    assert set(MODEL_FEATURES_106).issubset(set(sc_out["dataset"].columns))

    csi_out = project_csi300_v2_view(store, start="2025-01-01", end="2025-12-31", out_dir=tmp_path / "sb_csi")
    assert csi_out["written"]["csv_files"] == 10

    star_out = project_star_picker_view(store, start="2025-01-01", end="2025-12-31", out_dir=tmp_path / "sb_star")
    assert star_out["written"]["star_instruments"] == 6
    qlib_sb = Path(star_out["written"]["qlib_sandbox_dir"])
    star_code0 = star_out["star_codes"][0].lower()
    bin_loaded = hub_io.read_bin(qlib_sb / "features" / star_code0 / "close.day.bin")
    assert bin_loaded is not None and len(bin_loaded[1]) > 0


def test_pit_features_prefer_first_notice_ts_safe_and_causal_industry_seed() -> None:
    """[L-1] Prefer ``first_notice_ts_safe`` over ``first_notice_ts`` (and fallback to ``LatestNotice``);
    [M-3] ``seed_static_industry`` seeds ONLY pre-first-filing gap with earliest disclosure and NEVER
    overwrites historical disclosures or pulls post-window future filings backward.
    """
    from cn_data_hub.v2.features import build_pit_fundamental_and_industry_panels

    cal = pd.bdate_range("2025-04-28", "2025-07-10")
    codes = ["SH600001", "SH600002", "SH600003"]
    px = pd.DataFrame(10.0, index=cal, columns=codes, dtype="float32")
    cmv = pd.DataFrame(1e9, index=cal, columns=codes, dtype="float32")
    ld = pd.DataFrame(500, index=cal, columns=codes, dtype="int32")

    # SH600001: delinquent filing whose legacy first_notice_ts fell back to statutory 2025-05-01,
    # while zero-early-leak first_notice_ts_safe is 2025-06-30!
    # Also switches industry from "煤炭" (first filing) to "半导体" on 2025-06-30 (effective 2025-07-01).
    # SH600002: only has a post-window future filing (2025-08-15) -> must NOT seed backward into cal!
    pit_df = pd.DataFrame(
        [
            {
                "code": "SH600001",
                "report_date": pd.Timestamp("2024-09-30"),
                "first_notice_ts": pd.Timestamp("2024-10-25"),
                "first_notice_ts_safe": pd.Timestamp("2024-10-25"),
                "revision_seq": 0,
                "eps": 0.5,
                "rev": 1e9,
                "rev_yoy": 5.0,
                "rev_qoq": 1.0,
                "np": 1e8,
                "np_yoy": 5.0,
                "np_qoq": 1.0,
                "bps": 5.0,
                "roe": 8.0,
                "ocf_ps": 0.5,
                "gross_margin": 30.0,
                "industry": "煤炭",
            },
            {
                "code": "SH600001",
                "report_date": pd.Timestamp("2024-12-31"),
                "first_notice_ts": pd.Timestamp("2025-05-01"),       # early statutory fallback
                "first_notice_ts_safe": pd.Timestamp("2025-06-30"),  # true safe date -> effective 2025-07-01!
                "revision_seq": 0,
                "eps": 1.5,
                "rev": 2e9,
                "rev_yoy": 20.0,
                "rev_qoq": 5.0,
                "np": 3e8,
                "np_yoy": 30.0,
                "np_qoq": 8.0,
                "bps": 6.0,
                "roe": 24.0,
                "ocf_ps": 1.2,
                "gross_margin": 45.0,
                "industry": "半导体",
            },
            {
                "code": "SH600002",
                "report_date": pd.Timestamp("2025-06-30"),
                "first_notice_ts": pd.Timestamp("2025-08-15"),
                "first_notice_ts_safe": pd.Timestamp("2025-08-15"),
                "revision_seq": 0,
                "eps": 0.8,
                "rev": 1e9,
                "rev_yoy": 10.0,
                "rev_qoq": 2.0,
                "np": 1e8,
                "np_yoy": 10.0,
                "np_qoq": 2.0,
                "bps": 4.0,
                "roe": 12.0,
                "ocf_ps": 0.7,
                "gross_margin": 35.0,
                "industry": "白酒",
            },
        ]
    )

    pit_feats, _risk, ind_map, id_to_name, _stats = build_pit_fundamental_and_industry_panels(
        cal, codes, pit_df, px, px, cmv, ld, seed_static_industry=True
    )
    name_to_id = {v: k for k, v in id_to_name.items()}

    # Before 2025-07-01 (including 2025-05-15 after legacy first_notice_ts and 2025-06-30 itself):
    # MUST still see 2024Q3 filing and "煤炭", NOT 2024Q4 or "半导体"!
    assert float(pit_feats["pit_roe_val"].loc[pd.Timestamp("2025-05-15"), "SH600001"]) != pytest.approx(0.24, abs=1e-3)
    assert float(pit_feats["pit_roe_val"].loc[pd.Timestamp("2025-06-30"), "SH600001"]) != pytest.approx(0.24, abs=1e-3)
    assert int(ind_map.loc[pd.Timestamp("2025-05-15"), "SH600001"]) == name_to_id["煤炭"]
    assert int(ind_map.loc[pd.Timestamp("2025-06-30"), "SH600001"]) == name_to_id["煤炭"]

    # On 2025-07-01 (strictly > first_notice_ts_safe=2025-06-30): 2024Q4 + "半导体" take effect!
    assert float(pit_feats["pit_roe_val"].loc[pd.Timestamp("2025-07-01"), "SH600001"]) == pytest.approx(0.24, abs=1e-5)
    assert int(ind_map.loc[pd.Timestamp("2025-07-01"), "SH600001"]) == name_to_id["半导体"]

    # SH600002's only filing is post-window (2025-08-15) -> must remain -1 (zero backward future leak!)
    assert (ind_map["SH600002"] == -1).all()

    # [P1-N3] Strict truncation invariance for industry panel:
    # A stock whose FIRST filing is in-window on 2025-05-20 must stay -1 on 2025-04-28..2025-05-20,
    # so building [2025-04-28..2025-05-15] vs [2025-04-28..2025-07-10] sliced to 2025-05-15 is bit-for-bit identical!
    pit_trunc_df = pd.concat(
        [
            pit_df,
            pd.DataFrame(
                [
                    {
                        "code": "SH600003",
                        "report_date": pd.Timestamp("2025-03-31"),
                        "first_notice_ts": pd.Timestamp("2025-05-20"),
                        "first_notice_ts_safe": pd.Timestamp("2025-05-20"),
                        "revision_seq": 0,
                        "eps": 0.4,
                        "rev": 5e8,
                        "rev_yoy": 8.0,
                        "rev_qoq": 2.0,
                        "np": 5e7,
                        "np_yoy": 9.0,
                        "np_qoq": 1.0,
                        "bps": 3.0,
                        "roe": 10.0,
                        "ocf_ps": 0.5,
                        "gross_margin": 30.0,
                        "industry": "电力",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    cal_short = cal[cal <= pd.Timestamp("2025-05-15")]
    _, _, ind_full, _, _ = build_pit_fundamental_and_industry_panels(
        cal, codes, pit_trunc_df, px, px, cmv, ld, seed_static_industry=True
    )
    _, _, ind_short, _, _ = build_pit_fundamental_and_industry_panels(
        cal_short,
        codes,
        pit_trunc_df[pit_trunc_df["first_notice_ts_safe"] <= pd.Timestamp("2025-05-15")],
        px.loc[cal_short],
        px.loc[cal_short],
        cmv.loc[cal_short],
        ld.loc[cal_short],
        seed_static_industry=True,
    )
    assert (ind_full.loc[cal_short, "SH600003"] == -1).all()
    assert int(ind_full.loc[pd.Timestamp("2025-05-21"), "SH600003"]) >= 0
    pd.testing.assert_frame_equal(ind_full.loc[cal_short, ["SH600003"]], ind_short[["SH600003"]])

    # Fallback check: LatestNotice column works when first_notice_ts_safe & first_notice_ts are absent
    pit_latest = pit_df.iloc[[1]].drop(columns=["first_notice_ts", "first_notice_ts_safe"]).copy()
    pit_latest["LatestNotice"] = pd.Timestamp("2025-06-30")
    pit_feats2, _, _, _, _ = build_pit_fundamental_and_industry_panels(
        cal, codes, pit_latest, px, px, cmv, ld, seed_static_industry=True
    )
    assert np.isnan(pit_feats2["pit_roe_val"].loc[pd.Timestamp("2025-06-30"), "SH600001"])
    assert float(pit_feats2["pit_roe_val"].loc[pd.Timestamp("2025-07-01"), "SH600001"]) == pytest.approx(0.24, abs=1e-5)
