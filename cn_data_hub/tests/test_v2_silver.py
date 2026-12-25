"""Comprehensive offline pytest suite for Phase 1 ``cn_data_hub.v2`` Silver Bitemporal Data Lake."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

from cn_data_hub.calendar import CN_TZ
from cn_data_hub.chain import ProviderChain
from cn_data_hub.providers.fake import FakeProvider, make_raw_bars
from cn_data_hub.schema import RAW_BAR_COLUMNS, InstrumentInfo
from cn_data_hub.v2 import (
    ASSET_DOMAINS,
    BENCHMARK_BAR_SCHEMA,
    CBOND_BAR_COLUMNS,
    CBOND_BAR_SCHEMA,
    DEFAULT_SILVER_DIR,
    EQUITY_BAR_COLUMNS,
    EQUITY_BAR_CORE_COLUMNS,
    EQUITY_BAR_SCHEMA,
    ETF_BAR_SCHEMA,
    HubManifest,
    LookAheadLeakError,
    PIT_FUNDAMENTAL_LEDGER_SCHEMA,
    PIT_INTERVAL_SCHEMA,
    SILVER_ASHARE_INTERVALS_RELPATH,
    SILVER_CBONDS_META_RELPATH,
    SILVER_CSI300_INTERVALS_RELPATH,
    SILVER_DOMAIN_RELPATHS,
    SILVER_INDUSTRY_DICT_RELPATH,
    SILVER_PIT_YJBB_RELPATH,
    SILVER_STATIC_SNAPSHOTS_RELPATH,
    append_bitemporal_events,
    append_daily_equities,
    append_pit_fundamentals_yjbb,
    build_date_filter,
    check_registered_static_snapshot,
    classify_shard_tier,
    codes_active_on,
    compute_file_sha256,
    guard_query_window,
    guard_static_snapshot,
    list_shards_for_range,
    materialize_silver_lake,
    parse_shard_year,
    pit_asof_join,
    query_static_snapshot,
    resolve_feature_group,
    resolve_interval_membership,
    shard_filename,
    statutory_pit_deadline,
    tag_static_snapshot,
    write_parquet_zstd_atomic,
)


# ---------------------------------------------------------------------------
# 1. Contract, Shard Naming, Zstd Atomic Writer & Manifest SHA256 Tests
# ---------------------------------------------------------------------------
def test_contract_shard_naming_and_feature_aliases():
    assert ASSET_DOMAINS == ("equities", "etfs", "cbonds", "benchmarks")
    assert shard_filename(2019, hot_year=2026) == "year=2019.parquet"
    assert shard_filename(2025, hot_year=2026) == "year=2025.parquet"
    assert shard_filename(2026, hot_year=2026) == "year=2026_ytd.parquet"
    assert shard_filename(2027, hot_year=2026) == "year=2027_ytd.parquet"

    assert parse_shard_year("year=2024.parquet") == (2024, False)
    assert parse_shard_year("year=2026_ytd.parquet") == (2026, True)
    assert parse_shard_year("benchmarks.parquet") is None

    assert classify_shard_tier("year=2025.parquet", hot_year=2026) == "cold"
    assert classify_shard_tier("year=2026_ytd.parquet", hot_year=2026) == "hot"
    assert classify_shard_tier("benchmarks.parquet", hot_year=2026) == "hot"

    assert resolve_feature_group("price_vol") == "fg_price_vol"
    assert resolve_feature_group("microstructure") == "fg_micro_daily"
    assert resolve_feature_group("fg_pit_fundamental") == "fg_pit_fundamental"
    with pytest.raises(KeyError):
        resolve_feature_group("nonexistent_group")


def test_atomic_zstd_writer_and_manifest_roundtrip(tmp_path: Path):
    hub_root = tmp_path / "hub_v2"
    eq_dir = hub_root / "silver" / "bars_1d" / "equities"

    for yr, dt_str in ((2024, "2024-06-14"), (2025, "2025-06-16"), (2026, "2026-06-15")):
        tbl = pa.table(
            {
                "date": pa.array(pd.to_datetime([dt_str]), type=pa.timestamp("ns")),
                "code": pa.array(["SH600000"], type=pa.string()),
                "val": pa.array([np.float32(10.5)], type=pa.float32()),
            }
        )
        p = write_parquet_zstd_atomic(tbl, eq_dir / shard_filename(yr, hot_year=2026))
        pf = pq.ParquetFile(p)
        assert pf.metadata.row_group(0).column(2).compression.upper() == "ZSTD"

    # Verify year pruning & date filter pushdown
    pruned = list_shards_for_range(eq_dir, start="2025-01-01", end="2025-12-31")
    assert [p.name for p in pruned] == ["year=2025.parquet"]

    dset = ds.dataset(eq_dir, format="parquet")
    filt = build_date_filter(start="2025-01-01", end="2026-12-31")
    loaded = dset.to_table(filter=filt)
    assert loaded.num_rows == 2

    # Verify HubManifest scan, SHA256 determinism & gdrive_file_id preservation
    m1 = HubManifest.scan_hub(hub_root, hot_year=2026)
    assert len(m1.shards) == 3
    smap1 = m1.shard_map()
    assert smap1["silver/bars_1d/equities/year=2024.parquet"].cold_or_hot == "cold"
    assert smap1["silver/bars_1d/equities/year=2026_ytd.parquet"].cold_or_hot == "hot"
    assert smap1["silver/bars_1d/equities/year=2024.parquet"].min_date == "2024-06-14"

    # Attach simulated Drive file IDs and save/reload
    for s in m1.shards:
        s.gdrive_file_id = f"gid_{Path(s.rel_path).stem}"
    m_path = hub_root / "manifests" / "manifest.json"
    m1.save(m_path)
    loaded_m = HubManifest.load(m_path)
    assert loaded_m.manifest_sha256 == m1.manifest_sha256
    assert loaded_m.shard_map()["silver/bars_1d/equities/year=2024.parquet"].gdrive_file_id == "gid_year=2024"

    # Mutate hot shard only -> cold shard SHA256 unchanged, manifest_sha256 updates, file IDs kept
    tbl_hot2 = pa.table(
        {
            "date": pa.array(pd.to_datetime(["2026-06-15", "2026-06-16"]), type=pa.timestamp("ns")),
            "code": pa.array(["SH600000", "SH600000"], type=pa.string()),
            "val": pa.array([np.float32(10.5), np.float32(10.8)], type=pa.float32()),
        }
    )
    write_parquet_zstd_atomic(tbl_hot2, eq_dir / "year=2026_ytd.parquet")
    m2 = HubManifest.scan_hub(hub_root, previous=loaded_m, hot_year=2026)
    assert m2.manifest_sha256 != loaded_m.manifest_sha256
    assert (
        m2.shard_map()["silver/bars_1d/equities/year=2024.parquet"].sha256
        == loaded_m.shard_map()["silver/bars_1d/equities/year=2024.parquet"].sha256
    )
    assert m2.shard_map()["silver/bars_1d/equities/year=2026_ytd.parquet"].gdrive_file_id == "gid_year=2026_ytd"


# ---------------------------------------------------------------------------
# 2. Bitemporal PIT Engine Tests (bitemporal.py)
# ---------------------------------------------------------------------------
def test_pit_asof_join_strict_next_open_excludes_same_day_and_preserves_restatements():
    events = pd.DataFrame(
        [
            # Initial 2023Q4 filing on 2024-04-15 (must NOT be visible on 2024-04-15!)
            {
                "code": "SH600000",
                "report_date": "2023-12-31",
                "quarter": "20231231",
                "first_notice_ts": "2024-04-15",
                "revision_seq": 0,
                "eps": 1.50,
            },
            # Restatement of 2023Q4 on 2024-08-20 (must NOT overwrite May/June 2024!)
            {
                "code": "SH600000",
                "report_date": "2023-12-31",
                "quarter": "20231231",
                "first_notice_ts": "2024-08-20",
                "revision_seq": 1,
                "eps": 1.10,
            },
            # Out-of-order Q1 vs Annual for SZ000001: 2024Q1 disclosed 2024-04-18, 2023Q4 disclosed 2024-04-26
            {
                "code": "SZ000001",
                "report_date": "2024-03-31",
                "quarter": "20240331",
                "first_notice_ts": "2024-04-18",
                "revision_seq": 0,
                "eps": 0.45,
            },
            {
                "code": "SZ000001",
                "report_date": "2023-12-31",
                "quarter": "20231231",
                "first_notice_ts": "2024-04-26",
                "revision_seq": 0,
                "eps": 1.80,
            },
        ]
    )
    cal = ["2024-04-14", "2024-04-15", "2024-04-16", "2024-05-06", "2024-08-20", "2024-08-21"]
    res = pit_asof_join(events, cal, know_col="first_notice_ts", strict_lt=True, exec_timing="next_open")

    sh = res[res["code"] == "SH600000"].set_index("date")
    assert pd.isna(sh.loc[pd.Timestamp("2024-04-14"), "eps"])
    # NOTICE_DATE == trade_date (2024-04-15) MUST be excluded!
    assert pd.isna(sh.loc[pd.Timestamp("2024-04-15"), "eps"])
    # Next trading day (2024-04-16) sees initial disclosure 1.50
    assert sh.loc[pd.Timestamp("2024-04-16"), "eps"] == pytest.approx(1.50)
    assert sh.loc[pd.Timestamp("2024-05-06"), "eps"] == pytest.approx(1.50)
    # On restatement notice day (2024-08-20), restatement is STILL excluded for NextOpen!
    assert sh.loc[pd.Timestamp("2024-08-20"), "eps"] == pytest.approx(1.50)
    # Day after restatement (2024-08-21) sees restated 1.10 while 2024-04-16..2024-08-20 kept 1.50!
    assert sh.loc[pd.Timestamp("2024-08-21"), "eps"] == pytest.approx(1.10)

    # With allow_restatement=False, initial disclosure 1.50 is locked even after 2024-08-21
    res_first = pit_asof_join(events, cal, allow_restatement=False)
    sh_first = res_first[res_first["code"] == "SH600000"].set_index("date")
    assert sh_first.loc[pd.Timestamp("2024-08-21"), "eps"] == pytest.approx(1.50)

    # SZ000001 must NOT regress from 2024Q1 (0.45) back to 2023Q4 (1.80) on 2024-05-06
    sz = res[res["code"] == "SZ000001"].set_index("date")
    assert sz.loc[pd.Timestamp("2024-05-06"), "eps"] == pytest.approx(0.45)
    assert sz.loc[pd.Timestamp("2024-05-06"), "quarter"] == "20240331"


def test_pit_asof_join_left_dataframe_non_range_permuted_and_duplicate_index():
    """Regression test for non-RangeIndex left DataFrames (filtered, permuted, string & duplicate index labels)."""
    ev = pd.DataFrame(
        [
            {"code": "SH600000", "report_date": "2023-12-31", "first_notice_ts": "2024-04-15", "eps": 1.50, "flag": 1},
            {"code": "SH600000", "report_date": "2024-03-31", "first_notice_ts": "2024-04-28", "eps": 0.40, "flag": 2},
            {"code": "SZ000001", "report_date": "2023-12-31", "first_notice_ts": "2024-03-20", "eps": 2.10, "flag": 3},
        ]
    )
    base_left = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2024-04-10",
                    "2024-04-15",  # idx 1: SH600000 same-day notice -> NaN
                    "2024-04-15",
                    "2024-04-16",  # idx 3: SH600000 next-day -> 1.50
                    "2024-04-20",
                    "2024-04-25",
                    "2024-04-28",
                    "2024-04-29",  # idx 7: SH600000 -> 0.40
                    "2024-03-20",
                    "2024-03-21",  # idx 9: SZ000001 -> 2.10
                ]
            ),
            "code": [
                "SH600000",
                "SH600000",
                "SZ000001",
                "SH600000",
                "SZ000001",
                "SH600000",
                "SH600000",
                "SH600000",
                "SZ000001",
                "SZ000001",
            ],
            "row_tag": [f"r{i}" for i in range(10)],
        }
    )

    # 1. Filtered non-contiguous index [1, 3, 7, 9] (exact verifier repro!)
    sliced = base_left.iloc[[1, 3, 7, 9]]
    out_sliced = pit_asof_join(ev, sliced)
    assert list(out_sliced.index) == [1, 3, 7, 9]
    assert pd.isna(out_sliced.loc[1, "eps"])
    assert out_sliced.loc[3, "eps"] == pytest.approx(1.50)
    assert out_sliced.loc[7, "eps"] == pytest.approx(0.40)
    assert out_sliced.loc[9, "eps"] == pytest.approx(2.10)

    # 2. Permuted out-of-order index [9, 1, 7, 3]
    permuted = base_left.iloc[[9, 1, 7, 3]]
    out_perm = pit_asof_join(ev, permuted)
    assert list(out_perm.index) == [9, 1, 7, 3]
    assert out_perm.loc[9, "eps"] == pytest.approx(2.10)
    assert pd.isna(out_perm.loc[1, "eps"])
    assert out_perm.loc[7, "eps"] == pytest.approx(0.40)
    assert out_perm.loc[3, "eps"] == pytest.approx(1.50)

    # 3. Duplicate index labels + integer/object columns
    dup_idx_df = permuted.copy()
    dup_idx_df.index = pd.Index([42, 42, 7, 7])
    out_dup = pit_asof_join(ev, dup_idx_df)
    assert list(out_dup.index) == [42, 42, 7, 7]
    assert out_dup.iloc[0]["eps"] == pytest.approx(2.10) and out_dup.iloc[0]["flag"] == 3
    assert pd.isna(out_dup.iloc[1]["eps"]) and pd.isna(out_dup.iloc[1]["flag"])
    assert out_dup.iloc[2]["eps"] == pytest.approx(0.40) and out_dup.iloc[2]["flag"] == 2
    assert out_dup.iloc[3]["eps"] == pytest.approx(1.50) and out_dup.iloc[3]["flag"] == 1


def test_append_bitemporal_events_blocks_eastmoney_update_date_overwrite():
    base = pd.DataFrame(
        [
            {
                "code": "SH600000",
                "report_date": pd.Timestamp("2024-03-31"),
                "quarter": "20240331",
                "first_notice_ts": pd.Timestamp("2024-04-25"),
                "notice_source": "curr_yjbb",
                "revision_seq": np.int16(0),
                "is_restatement": False,
                "eps": np.float32(0.55),
                "rev": np.float32(1.0e9),
                "np": np.float32(2.0e8),
                "bps": np.float32(12.0),
                "roe": np.float32(4.5),
                "ocf_ps": np.float32(0.6),
                "gross_margin": np.float32(30.0),
            }
        ]
    )
    # 1. Upstream +1yr comparative UPDATE_DATE bump WITHOUT value change -> must NOT overwrite or add row!
    fake_bump = base.copy()
    fake_bump["first_notice_ts"] = pd.Timestamp("2025-04-28")
    m1 = append_bitemporal_events(base, fake_bump)
    assert len(m1) == 1
    assert pd.Timestamp(m1.loc[0, "first_notice_ts"]) == pd.Timestamp("2024-04-25")

    # 2. Genuine accounting restatement at later notice date -> appends revision_seq=1, preserves seq=0!
    restate = base.copy()
    restate["first_notice_ts"] = pd.Timestamp("2025-04-28")
    restate["eps"] = np.float32(0.42)
    restate["np"] = np.float32(1.5e8)
    m2 = append_bitemporal_events(m1, restate)
    assert len(m2) == 2
    assert m2.loc[0, "revision_seq"] == 0 and pd.Timestamp(m2.loc[0, "first_notice_ts"]) == pd.Timestamp("2024-04-25")
    assert m2.loc[0, "eps"] == pytest.approx(0.55)
    assert m2.loc[1, "revision_seq"] == 1 and bool(m2.loc[1, "is_restatement"]) is True
    assert m2.loc[1, "eps"] == pytest.approx(0.42)


def test_interval_membership_resolver_and_static_snapshot_guard(tmp_path: Path):
    intervals = pd.DataFrame(
        [
            {
                "code": "SH600000",
                "valid_from": "2019-01-01",
                "valid_to": pd.NaT,
                "known_from": "2019-01-01",
                "universe": "csi300",
            },
            {
                "code": "SH600004",
                "valid_from": "2019-01-01",
                "valid_to": "2021-07-01",
                "known_from": "2019-01-01",
                "universe": "csi300",
            },
            # Delayed knowledge entry: valid_from 2021-07-02, known_from 2021-07-05
            {
                "code": "SH688001",
                "valid_from": "2021-07-02",
                "valid_to": "2026-12-31",
                "known_from": "2021-07-05",
                "universe": "csi300",
            },
        ]
    )
    assert codes_active_on(intervals, "2020-06-15") == ["SH600000", "SH600004"]
    assert codes_active_on(intervals, "2021-07-02") == ["SH600000"]
    assert codes_active_on(intervals, "2021-07-05") == ["SH600000", "SH688001"]
    # With strict_know_lt=True, known_from == 2021-07-05 is not active until 2021-07-06
    assert codes_active_on(intervals, "2021-07-05", strict_know_lt=True) == ["SH600000"]
    assert codes_active_on(intervals, "2021-07-06", strict_know_lt=True) == ["SH600000", "SH688001"]

    panel = resolve_interval_membership(intervals, ["2020-06-15", "2021-07-06"], return_panel=True)
    assert bool(panel.loc[pd.Timestamp("2020-06-15"), "SH600004"]) is True
    assert bool(panel.loc[pd.Timestamp("2021-07-06"), "SH600004"]) is False

    # Static-snapshot guard MUST raise LookAheadLeakError when queried before valid_from
    with pytest.raises(LookAheadLeakError):
        guard_static_snapshot("2024-04-15", "2026-12-15", dataset_name="ths_cn_concept")
    with pytest.raises(LookAheadLeakError):
        guard_query_window(valid_from="2026-12-15", start="2024-01-01", end="2026-12-15", dataset_name="ths_cn_concept")

    concept_df = tag_static_snapshot(
        pd.DataFrame({"code": ["SH600000"], "concept": ["AI"]}),
        valid_from="2026-12-15",
        dataset_name="ths_cn_concept",
    )
    with pytest.raises(LookAheadLeakError):
        query_static_snapshot(concept_df, as_of="2025-12-31")
    with pytest.raises(LookAheadLeakError):
        pit_asof_join(
            tag_static_snapshot(
                pd.DataFrame({"code": ["SH600000"], "first_notice_ts": ["2026-12-15"], "v": [1.0]}),
                valid_from="2026-12-15",
                dataset_name="static_events",
            ),
            ["2024-06-01"],
        )
    ok_df = query_static_snapshot(concept_df, as_of="2026-12-15")
    assert len(ok_df) == 1

    # Registry JSON guard check
    reg_path = tmp_path / "static_snapshots_meta.json"
    reg_path.write_text(
        '{"datasets": {"ths_cn_concept_snapshot": {"is_static_snapshot": true, "valid_from": "2026-12-15"}}}',
        encoding="utf-8",
    )
    with pytest.raises(LookAheadLeakError):
        check_registered_static_snapshot("ths_cn_concept_snapshot", meta_path=reg_path, as_of="2024-05-01")
    check_registered_static_snapshot("ths_cn_concept_snapshot", meta_path=reg_path, as_of="2026-12-15")


# ---------------------------------------------------------------------------
# 3. End-to-End Synthetic Silver Lake Materialize + Daily Append Invariants
# ---------------------------------------------------------------------------
def _build_synthetic_sources(root: Path) -> dict[str, Path]:
    sc_dir = root / "small_cap_cache"
    panels_dir = sc_dir / "panels"
    yjbb_dir = sc_dir / "yjbb"
    v2_dir = root / "small_cap_v2_cache"
    aux_dir = v2_dir / "exec_aux_panels"
    t0_dir = root / "t0_multi"
    csi_path = root / "csi300.txt"

    for d in (panels_dir, yjbb_dir, aux_dir, t0_dir):
        d.mkdir(parents=True, exist_ok=True)

    cal = pd.to_datetime(["2024-12-30", "2025-12-30", "2026-03-10", "2026-03-11"])
    codes = ["SH600000", "SH688001", "SZ300001"]
    n_d, n_c = len(cal), len(codes)

    rc = pd.DataFrame(
        [[10.0, 50.0, 20.0], [11.0, 55.0, 21.0], [12.0, 60.0, 22.0], [12.5, 61.0, 20.0]],
        index=cal,
        columns=codes,
        dtype="float32",
    )
    ro = (rc * 0.99).astype("float32")
    rh = (rc * 1.02).astype("float32")
    rl = (rc * 0.98).astype("float32")
    ac = (rc * 2.0).astype("float32")
    vol = pd.DataFrame(np.full((n_d, n_c), 1_000_000.0, dtype=np.float32), index=cal, columns=codes)
    amt = (rc * vol).astype("float32")
    fs = pd.DataFrame(np.full((n_d, n_c), 100_000_000.0, dtype=np.float32), index=cal, columns=codes)
    tp = ((vol / fs) * 100.0).astype("float32")
    cmv = (rc * fs).astype("float32")
    ld = pd.DataFrame([[500, 100, 300], [865, 465, 665], [935, 535, 735], [936, 536, 736]], index=cal, columns=codes, dtype="int32")
    b_false = pd.DataFrame(False, index=cal, columns=codes, dtype=bool)

    panel_map: dict[str, pd.DataFrame] = {
        "raw_open": ro,
        "raw_high": rh,
        "raw_low": rl,
        "raw_close": rc,
        "adj_close": ac,
        "vol_shares": vol,
        "amount_yuan": amt,
        "turn_pct": tp,
        "float_shares": fs,
        "circ_mv": cmv,
        "listed_days": ld,
        "is_st": b_false,
        "limit_up": b_false,
        "limit_down": b_false,
    }
    for name, df in panel_map.items():
        df.to_parquet(panels_dir / f"{name}.parquet")

    (ro * 2.0).astype("float32").to_parquet(aux_dir / "adj_open.parquet")
    b_false.to_parquet(aux_dir / "limit_up_open.parquet")
    b_false.to_parquet(aux_dir / "limit_down_open.parquet")
    b_false.to_parquet(aux_dir / "exact_pit_fin_risk.parquet")
    pd.DataFrame(0, index=cal, columns=codes, dtype="int16").to_parquet(aux_dir / "industry_map.parquet")

    # Benchmarks
    bench = pd.DataFrame(
        {
            "date": [d.strftime("%Y-%m-%d") for d in cal],
            "code": ["SH000300"] * n_d,
            "open": [3900.0, 4000.0, 4100.0, 4120.0],
            "high": [3950.0, 4050.0, 4150.0, 4160.0],
            "low": [3880.0, 3980.0, 4080.0, 4100.0],
            "close": [3920.0, 4020.0, 4110.0, 4150.0],
            "vol_shares": [1e9] * n_d,
            "turn_pct": [0.5] * n_d,
            "amount_yuan": [2e11] * n_d,
        }
    )
    bench.to_parquet(sc_dir / "benchmarks.parquet", index=False)

    # YJBB: test comparative recovery (20231231 stores 20241231's true filing date) + statutory fallback
    pd.DataFrame(
        {
            "股票代码": ["600000", "688001"],
            "股票简称": ["浦发银行", "华兴源创"],
            "每股收益": [1.2, 0.8],
            "营业总收入-营业总收入": [1e10, 2e9],
            "营业总收入-同比增长": [5.0, 12.0],
            "营业总收入-季度环比增长": [2.0, 4.0],
            "净利润-净利润": [3e9, 4e8],
            "净利润-同比增长": [6.0, 15.0],
            "净利润-季度环比增长": [1.0, 3.0],
            "每股净资产": [20.0, 12.0],
            "净资产收益率": [8.0, 10.0],
            "每股经营现金流量": [1.5, 0.9],
            "销售毛利率": [40.0, 55.0],
            "所处行业": ["银行", "专用设备"],
            "最新公告日期": [pd.Timestamp("2025-04-12"), pd.Timestamp("2027-01-01")],
        }
    ).to_parquet(yjbb_dir / "20231231.parquet", index=False)

    pd.DataFrame(
        {
            "股票代码": ["600000", "688001"],
            "股票简称": ["浦发银行", "华兴源创"],
            "每股收益": [1.4, 0.9],
            "营业总收入-营业总收入": [1.1e10, 2.2e9],
            "营业总收入-同比增长": [10.0, 10.0],
            "营业总收入-季度环比增长": [3.0, 5.0],
            "净利润-净利润": [3.3e9, 4.4e8],
            "净利润-同比增长": [10.0, 10.0],
            "净利润-季度环比增长": [2.0, 4.0],
            "每股净资产": [21.0, 13.0],
            "净资产收益率": [8.5, 10.5],
            "每股经营现金流量": [1.6, 1.0],
            "销售毛利率": [41.0, 56.0],
            "所处行业": ["银行", "专用设备"],
            # Overwritten +1yr date for 600000 -> recovered from 20231231 (2025-04-12); missing for 688001 -> statutory 2025-05-01
            "最新公告日期": [pd.Timestamp("2026-04-20"), pd.NaT],
        }
    ).to_parquet(yjbb_dir / "20241231.parquet", index=False)

    # ETF panel
    pd.DataFrame(
        {
            "date": cal[:2],
            "code": ["510300.SH", "510300.SH"],
            "name": ["沪深300ETF", "沪深300ETF"],
            "category": ["broad", "broad"],
            "is_t0": [False, False],
            "true_list_date": ["2012-05-28", "2012-05-28"],
            "listed_days": np.array([4000, 4365], dtype=np.int32),
            "raw_open": [3.9, 4.0],
            "raw_high": [3.95, 4.05],
            "raw_low": [3.88, 3.98],
            "raw_close": [3.92, 4.02],
            "raw_preclose": [3.90, 3.92],
            "adj_open": [4.5, 4.6],
            "adj_high": [4.55, 4.65],
            "adj_low": [4.48, 4.58],
            "adj_close": [4.52, 4.635],
            "volume": [1e8, 1.2e8],
            "amount_yuan": [3.92e8, 4.82e8],
            "limit_up_open": [False, False],
            "limit_down_open": [False, False],
        }
    ).to_parquet(t0_dir / "etf_daily_panel.parquet", index=False)

    # CB panel + meta
    cb_row: dict[str, Any] = {c: 1.0 for c in CBOND_BAR_COLUMNS}
    cb_row.update(
        {
            "date": cal[2],
            "code": "110030.SH",
            "name": "格力转债",
            "stock_code": "SH600185",
            "open": 115.0,
            "high": 118.0,
            "low": 114.0,
            "close": 117.0,
            "volume_bonds": 50000.0,
            "amount_yuan": 5.85e6,
            "listed_days_cb": 500,
            "conv_active": True,
            "days_to_maturity": 400,
            "pit_redeem_days30": 5,
            "limit_up_open": False,
            "limit_down_open": False,
            "stock_is_st": False,
            "stock_limit_up_close": False,
            "stock_limit_up_open": False,
        }
    )
    pd.DataFrame([cb_row]).to_parquet(t0_dir / "cb_daily_panel.parquet", index=False)
    pd.DataFrame(
        [{"code": "110030.SH", "name": "格力转债", "stock_code": "SH600185", "is_active_dec2026": False, "last_close": 117.0}]
    ).to_parquet(t0_dir / "cb_universe_meta.parquet", index=False)

    csi_path.write_text("SH600000\t2019-01-01\t2026-12-31\n", encoding="utf-8")

    return {
        "sc_dir": sc_dir,
        "v2_dir": v2_dir,
        "t0_dir": t0_dir,
        "csi_path": csi_path,
    }


def test_materialize_and_append_daily_equities_invariants(tmp_path: Path):
    srcs = _build_synthetic_sources(tmp_path / "readonly_src")
    silver_dir = tmp_path / "hub_v2" / "silver"

    # Snapshot source file SHA256s to verify ZERO mutation of read-only inputs
    src_hashes_before = {
        p.relative_to(tmp_path / "readonly_src").as_posix(): compute_file_sha256(p)
        for p in (tmp_path / "readonly_src").rglob("*")
        if p.is_file()
    }

    summary = materialize_silver_lake(
        silver_dir=silver_dir,
        small_cap_cache_dir=srcs["sc_dir"],
        v2_cache_dir=srcs["v2_dir"],
        t0_multi_cache_dir=srcs["t0_dir"],
        csi300_instruments_path=srcs["csi_path"],
        hot_year=2026,
    )
    assert summary["equities"]["n_stocks"] == 3
    assert summary["etfs"]["n_etfs"] == 1
    assert summary["cbonds"]["n_cbonds"] == 1 and summary["cbonds"]["meta_cbonds"] == 1
    assert summary["benchmarks"]["n_benchmarks"] == 1

    # Confirm source hashes are 100% untouched
    src_hashes_after = {
        p.relative_to(tmp_path / "readonly_src").as_posix(): compute_file_sha256(p)
        for p in (tmp_path / "readonly_src").rglob("*")
        if p.is_file()
    }
    assert src_hashes_after == src_hashes_before

    # Verify PIT fundamental ledger notice_date recovery & statutory fallback
    yjbb_tbl = pq.read_table(silver_dir / SILVER_PIT_YJBB_RELPATH)
    assert yjbb_tbl.schema == PIT_FUNDAMENTAL_LEDGER_SCHEMA
    yjbb_df = yjbb_tbl.to_pandas()
    q24 = yjbb_df[yjbb_df["quarter"] == "20241231"].set_index("code")
    # 600000 recovered comparative 2025-04-12 instead of +1yr overwritten 2026-04-20!
    assert pd.Timestamp(q24.loc["SH600000", "first_notice_ts"]) == pd.Timestamp("2025-04-12")
    assert q24.loc["SH600000", "notice_source"] == "prev_q_comparative"
    # 688001 fell back to statutory 2025-05-01 (and safe timestamp adds 60d late-filer buffer -> 2025-06-30)!
    assert pd.Timestamp(q24.loc["SH688001", "first_notice_ts"]) == statutory_pit_deadline("20241231")
    assert q24.loc["SH688001", "notice_source"] == "statutory_fallback"
    assert pd.Timestamp(q24.loc["SH688001", "first_notice_ts_safe"]) == statutory_pit_deadline("20241231") + pd.Timedelta(days=60)
    assert (yjbb_df["first_notice_ts_safe"] >= yjbb_df["first_notice_ts"]).all()

    # Record cold shard SHA256s and existing 2026_ytd rows before daily incremental append
    eq_dir = silver_dir / SILVER_DOMAIN_RELPATHS["equities"]
    cold_2024_sha = compute_file_sha256(eq_dir / "year=2024.parquet")
    cold_2025_sha = compute_file_sha256(eq_dir / "year=2025.parquet")
    hot_before_df = pq.read_table(eq_dir / "year=2026_ytd.parquet").to_pandas()

    # Build offline FakeProvider for 2026-03-12:
    # - SZ300001 undergoes a 10-for-10 split on 2026-03-12 (prev raw_close=20.0, preclose=10.0, close=11.0 => +10%!)
    # - SH600000 has a normal bar (prev raw_close=12.5 -> close=13.0)
    # - SH688001 has a corrupt volume unit (amount/volume = 100x high) -> must be rejected by I3!
    sz_bars = pd.DataFrame(
        [
            {
                "date": "2026-03-11",
                "open": 19.8,
                "high": 20.4,
                "low": 19.6,
                "close": 20.0,
                "preclose": 22.0,
                "volume": 1_000_000.0,
                "amount": 20_000_000.0,
                "pctChg": -9.09,
                "source": "fake",
                "preclose_source": "exchange",
                "is_final": True,
            },
            {
                "date": "2026-03-12",
                "open": 10.5,
                "high": 11.2,
                "low": 10.2,
                "close": 11.0,
                "preclose": 10.0,  # Ex-split reference price!
                "volume": 2_000_000.0,
                "amount": 21_600_000.0,
                "pctChg": 10.0,
                "source": "fake",
                "preclose_source": "corp_action",
                "is_final": True,
            },
        ],
        columns=list(RAW_BAR_COLUMNS),
    )
    sh_bars = make_raw_bars(["2026-03-11", "2026-03-12"], [12.5, 13.0], prev_close=12.0)
    bad_vol_bars = pd.DataFrame(
        [
            {
                "date": "2026-03-12",
                "open": 61.0,
                "high": 62.0,
                "low": 60.0,
                "close": 61.5,
                "preclose": 61.0,
                "volume": 10_000.0,  # 100x too small vs amount -> vwap=6150 outside [0.99*60, 1.01*62]
                "amount": 61_500_000.0,
                "pctChg": 0.82,
                "source": "fake",
                "preclose_source": "exchange",
                "is_final": True,
            }
        ],
        columns=list(RAW_BAR_COLUMNS),
    )
    bench_bars = make_raw_bars(["2026-03-11", "2026-03-12"], [4150.0, 4200.0], prev_close=4110.0)
    now_post_close = datetime(2026, 3, 12, 18, 0, tzinfo=CN_TZ)
    fp = FakeProvider(
        "fake_primary",
        bars={
            "SZ300001": sz_bars,
            "SH600000": sh_bars,
            "SH688001": bad_vol_bars,
            "SH688999": make_raw_bars(["2026-03-12"], [88.0]),  # Brand-new IPO discovered via all_universe!
            "SH000300": bench_bars,
        },
        universe={
            "SZ300001": InstrumentInfo("SZ300001", "特锐德", "2009-10-30", False, "chinext"),
            "SH600000": InstrumentInfo("SH600000", "浦发银行", "1999-11-10", False, "main_sh"),
            "SH688001": InstrumentInfo("SH688001", "华兴源创", "2019-07-22", False, "star"),
            "SH688999": InstrumentInfo("SH688999", "新上市科创", "2026-03-12", False, "star"),
        },
    )
    chain = ProviderChain([fp], now_fn=lambda: now_post_close)

    app_res = append_daily_equities(chain, silver_dir=silver_dir, target_date="2026-03-12", hot_year=2026)
    assert app_res["status"] == "appended"
    assert app_res["appended_dates"] == ["2026-03-12"]
    assert app_res["appended_rows"] == 3  # SH600000, SZ300001 & IPO SH688999 accepted; SH688001 rejected by I3
    assert any("volume_guard_rejected:SH688001@2026-03-12" in w for w in app_res["warnings"])

    # Invariant I1: cold shards are 100% bit-for-bit identical, and <= 2026-03-11 rows in hot shard are untouched!
    assert compute_file_sha256(eq_dir / "year=2024.parquet") == cold_2024_sha
    assert compute_file_sha256(eq_dir / "year=2025.parquet") == cold_2025_sha

    hot_after_tbl = pq.read_table(eq_dir / "year=2026_ytd.parquet")
    assert hot_after_tbl.schema == EQUITY_BAR_SCHEMA
    hot_after_df = hot_after_tbl.to_pandas()
    hist_slice = hot_after_df[hot_after_df["date"] <= pd.Timestamp("2026-03-11")].reset_index(drop=True)
    pd.testing.assert_frame_equal(hist_slice, hot_before_df)

    # Invariant I2: SZ300001 split ex-date adj_close = prev_adj_close (40.0) * (11.0 / 10.0) = 44.0 (NOT 22.0!)
    new_sz = hot_after_df[(hot_after_df["date"] == pd.Timestamp("2026-03-12")) & (hot_after_df["code"] == "SZ300001")].iloc[0]
    assert float(new_sz["adj_close"]) == pytest.approx(44.0, rel=1e-5)
    assert float(new_sz["adj_factor"]) == pytest.approx(4.0, rel=1e-5)
    assert float(new_sz["adj_open"]) == pytest.approx(10.5 * 4.0, rel=1e-5)
    assert bool(new_sz["limit_down_open"]) is False

    # Verify newly discovered IPO stock SH688999 seeded adj_close == raw_close == 88.0, listed_days == 0
    new_ipo = hot_after_df[(hot_after_df["date"] == pd.Timestamp("2026-03-12")) & (hot_after_df["code"] == "SH688999")].iloc[0]
    assert float(new_ipo["adj_close"]) == pytest.approx(88.0, rel=1e-5)
    assert int(new_ipo["listed_days"]) == 0

    # Invariant I6: anchor overlap mismatch (> 0.2%) on 2026-03-12 is rejected when appending 2026-03-13
    bad_anchor_fp = FakeProvider(
        "fake_bad_anchor",
        bars={
            "SH600000": make_raw_bars(["2026-03-12", "2026-03-13"], [13.2, 13.4], prev_close=12.5),  # 13.2 != 13.0 (+1.54% > 0.2%)!
        },
    )
    bad_chain = ProviderChain([bad_anchor_fp], now_fn=lambda: datetime(2026, 3, 13, 18, 0, tzinfo=CN_TZ))
    bad_res = append_daily_equities(bad_chain, silver_dir=silver_dir, target_date="2026-03-13", codes=["SH600000"], hot_year=2026)
    assert bad_res["appended_rows"] == 0
    assert any("anchor_mismatch:SH600000@2026-03-12" in w for w in bad_res["warnings"])

    # Idempotent re-run on same target_date appends 0 rows
    again = append_daily_equities(chain, silver_dir=silver_dir, target_date="2026-03-12", hot_year=2026)
    assert again["status"] == "up_to_date" and again["appended_rows"] == 0

    # Append PIT fundamental restatement under StoreLock
    inc_fin = q24.reset_index().iloc[[0]].copy()
    inc_fin["first_notice_ts"] = pd.Timestamp("2026-03-12")
    inc_fin["eps"] = np.float32(1.15)
    pit_app = append_pit_fundamentals_yjbb(inc_fin, silver_dir=silver_dir)
    assert pit_app["appended_rows"] == 1


# ---------------------------------------------------------------------------
# 4. Populated Physical Silver Lake Verification (~/.qlib/hub_v2/silver/)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not (DEFAULT_SILVER_DIR / "silver_summary.json").is_file(),
    reason="Physical ~/.qlib/hub_v2/silver store not yet materialized",
)
def test_physical_populated_silver_lake_integrity():
    sdir = DEFAULT_SILVER_DIR
    eq_dir = sdir / SILVER_DOMAIN_RELPATHS["equities"]
    etf_dir = sdir / SILVER_DOMAIN_RELPATHS["etfs"]
    cb_dir = sdir / SILVER_DOMAIN_RELPATHS["cbonds"]
    bench_p = sdir / SILVER_DOMAIN_RELPATHS["benchmarks"]

    # Check cold + hot shards exist across all 3 sharded domains
    expected_shards = [f"year={y}.parquet" for y in range(2019, 2026)] + ["year=2026_ytd.parquet"]
    for dom_dir, schema in ((eq_dir, EQUITY_BAR_SCHEMA), (etf_dir, ETF_BAR_SCHEMA), (cb_dir, CBOND_BAR_SCHEMA)):
        actual = sorted(p.name for p in dom_dir.glob("year=*.parquet"))
        assert actual == sorted(expected_shards)
        pf_hot = pq.ParquetFile(dom_dir / "year=2026_ytd.parquet")
        assert pf_hot.schema_arrow == schema
        assert pf_hot.metadata.row_group(0).column(0).compression.upper() == "ZSTD"

    # Equities: at least the initial 5,464 A-shares incl. delisted (grows with new IPOs/BJ listings) + all 21 core columns
    eq_ds = ds.dataset(eq_dir, format="parquet")
    assert set(EQUITY_BAR_CORE_COLUMNS).issubset(set(eq_ds.schema.names))
    assert set(EQUITY_BAR_COLUMNS) == set(eq_ds.schema.names)
    eq_codes = eq_ds.to_table(columns=["code"])["code"].unique()
    assert len(eq_codes) >= 5464

    # Convertible bonds: at least the initial 985 survivor-bias-free CBs (grows with new issuances)
    cb_ds = ds.dataset(cb_dir, format="parquet")
    assert len(cb_ds.to_table(columns=["code"])["code"].unique()) >= 985
    cb_meta = pq.read_table(sdir / SILVER_CBONDS_META_RELPATH)
    assert cb_meta.num_rows >= 985

    # Benchmarks
    bench_tbl = pq.read_table(bench_p)
    assert bench_tbl.schema == BENCHMARK_BAR_SCHEMA
    assert set(bench_tbl["code"].unique().to_pylist()) == {"SH000300", "SH000852", "SZ399303"}

    # PIT Fundamental Ledger: zero null first_notice_ts, and strictly first_notice_ts > report_date
    pit_tbl = pq.read_table(sdir / SILVER_PIT_YJBB_RELPATH)
    assert pit_tbl.schema == PIT_FUNDAMENTAL_LEDGER_SCHEMA
    pit_df = pit_tbl.to_pandas()
    assert len(pit_df) > 200_000
    assert pit_df["first_notice_ts"].notna().all()
    assert (pit_df["first_notice_ts"] > pit_df["report_date"]).all()
    assert pit_df["first_notice_ts_safe"].notna().all()
    assert (pit_df["first_notice_ts_safe"] >= pit_df["first_notice_ts"]).all()

    # Verify physical ETF hot shard has all 13 ETFs and stays aligned with equities max_date
    eq_max_dt = pd.Timestamp(pq.read_table(eq_dir / "year=2026_ytd.parquet", columns=["date"])["date"].to_pandas().max())
    etf_hot_df = pq.read_table(etf_dir / "year=2026_ytd.parquet", columns=["date", "code", "adj_close", "raw_close"]).to_pandas()
    etf_max_dt = pd.Timestamp(etf_hot_df["date"].max())
    assert etf_max_dt >= eq_max_dt
    assert etf_hot_df["code"].nunique() >= 13
    etf_on_max = etf_hot_df[etf_hot_df["date"] == etf_max_dt]
    assert len(etf_on_max) >= 1
    assert etf_on_max["adj_close"].notna().all() and (etf_on_max["adj_close"] > 0).all()

    # CSI300 dynamic intervals & static-concept guard
    csi_tbl = pq.read_table(sdir / SILVER_CSI300_INTERVALS_RELPATH)
    assert csi_tbl.schema == PIT_INTERVAL_SCHEMA
    assert csi_tbl.num_rows >= 800
    assert (sdir / SILVER_ASHARE_INTERVALS_RELPATH).is_file()
    assert (sdir / SILVER_INDUSTRY_DICT_RELPATH).is_file()

    with pytest.raises(LookAheadLeakError):
        check_registered_static_snapshot(
            "ths_cn_concept_snapshot",
            meta_path=sdir / SILVER_STATIC_SNAPSHOTS_RELPATH,
            as_of="2024-06-01",
        )


def test_daily_etf_append_smooth_adj_chaining_catchup_and_hithink_enrichment(tmp_path: Path):
    from cn_data_hub.providers.hithink import HithinkProvider, _ms
    from cn_data_hub.v2.silver import append_daily_etfs, update_daily_silver

    srcs = _build_synthetic_sources(tmp_path / "etf_src")
    # Seed 4 ETFs in etf_daily_panel.parquet ending at 2026-03-10 (1 day behind equities 2026-03-11!)
    etf_seed_rows = []
    seed_specs = [
        ("518880.SH", "华安黄金ETF", "commodity_gold", True, 1.0, [7.40, 7.50]),
        ("513100.SH", "国泰纳指100ETF", "qdii_us_tech", True, 5.0, [2.00, 2.05]),
        ("510300.SH", "华泰柏瑞沪深300ETF", "cn_broad", False, 1.2, [4.00, 4.05]),
        ("588000.SH", "华夏科创50ETF", "cn_growth_20cm", False, 1.0, [1.35, 1.40]),
    ]
    seed_dates = [pd.Timestamp("2025-12-30"), pd.Timestamp("2026-03-10")]
    for ths_c, nm, cat, t0_flag, factor0, closes in seed_specs:
        for i_d, (dt_v, rc_v) in enumerate(zip(seed_dates, closes)):
            etf_seed_rows.append(
                {
                    "date": dt_v,
                    "code": ths_c,
                    "name": nm,
                    "category": cat,
                    "is_t0": t0_flag,
                    "true_list_date": "2020-01-02",
                    "listed_days": np.int32(1000 + i_d),
                    "raw_open": rc_v * 0.995,
                    "raw_high": rc_v * 1.01,
                    "raw_low": rc_v * 0.99,
                    "raw_close": rc_v,
                    "raw_preclose": rc_v * 0.99,
                    "adj_open": rc_v * 0.995 * factor0,
                    "adj_high": rc_v * 1.01 * factor0,
                    "adj_low": rc_v * 0.99 * factor0,
                    "adj_close": rc_v * factor0,
                    "volume": 50_000_000.0,
                    "amount_yuan": rc_v * 50_000_000.0,
                    "limit_up_open": False,
                    "limit_down_open": False,
                }
            )
    pd.DataFrame(etf_seed_rows).to_parquet(srcs["t0_dir"] / "etf_daily_panel.parquet", index=False)

    silver_dir = tmp_path / "hub_v2" / "silver"
    materialize_silver_lake(
        silver_dir=silver_dir,
        small_cap_cache_dir=srcs["sc_dir"],
        v2_cache_dir=srcs["v2_dir"],
        t0_multi_cache_dir=srcs["t0_dir"],
        csi300_instruments_path=srcs["csi_path"],
        hot_year=2026,
    )

    etf_dir = silver_dir / SILVER_DOMAIN_RELPATHS["etfs"]
    cold_2025_etf_sha = compute_file_sha256(etf_dir / "year=2025.parquet")
    hot_etf_before = pq.read_table(etf_dir / "year=2026_ytd.parquet").to_pandas()

    # Step 1: Catch up ETFs from 2026-03-10 -> 2026-03-11 while equities is ALREADY at 2026-03-11!
    fp_catchup = FakeProvider(
        "fake_etf_catchup",
        bars={
            "SH518880": make_raw_bars(["2026-03-10", "2026-03-11"], [7.50, 7.60], prev_close=7.40),
            "SH513100": make_raw_bars(["2026-03-10", "2026-03-11"], [2.05, 2.10], prev_close=2.00),
            "SH510300": make_raw_bars(["2026-03-10", "2026-03-11"], [4.05, 4.10], prev_close=4.00),
            "SH588000": make_raw_bars(["2026-03-10", "2026-03-11"], [1.40, 1.45], prev_close=1.35),
        },
    )
    chain_catchup = ProviderChain([fp_catchup], now_fn=lambda: datetime(2026, 3, 11, 18, 0, tzinfo=CN_TZ))
    res_catchup = update_daily_silver(chain_catchup, silver_dir=silver_dir, target_date="2026-03-11", hot_year=2026)
    assert res_catchup["status"] == "appended"
    assert res_catchup["appended_rows"] == 0  # equities already at 2026-03-11!
    assert res_catchup["etf_rows_appended"] == 4
    assert res_catchup["etf_appended_dates"] == ["2026-03-11"]
    assert compute_file_sha256(etf_dir / "year=2025.parquet") == cold_2025_etf_sha

    hot_etf_mid = pq.read_table(etf_dir / "year=2026_ytd.parquet").to_pandas()
    pd.testing.assert_frame_equal(
        hot_etf_mid[hot_etf_mid["date"] <= pd.Timestamp("2026-03-10")].reset_index(drop=True),
        hot_etf_before,
    )
    row_513100_d11 = hot_etf_mid[(hot_etf_mid["date"] == pd.Timestamp("2026-03-11")) & (hot_etf_mid["code"] == "SH513100")].iloc[0]
    assert float(row_513100_d11["adj_factor"]) == pytest.approx(5.0, rel=1e-5)
    assert float(row_513100_d11["adj_close"]) == pytest.approx(10.50, rel=1e-5)
    assert int(row_513100_d11["listed_days"]) == 1002

    # Step 2: Advance BOTH equities & ETFs to 2026-03-12 with:
    # - SH513100 1-for-2 unit split (prev_raw=2.10, preclose=1.05, raw_open=1.06, raw_close=1.071 => +2%)
    # - SH510300 cash ex-dividend (div_ps=0.10 enriched via mocked Hithink /api/fund/corporate-actions/dividends!)
    # - SH588000 served by mocked Hithink /api/fund/market/historical fallback (+15% open < 20% STAR ETF limit!)
    split_513100 = pd.DataFrame(
        [
            {
                "date": "2026-03-11",
                "open": 2.06,
                "high": 2.12,
                "low": 2.05,
                "close": 2.10,
                "preclose": 2.05,
                "volume": 50_000_000.0,
                "amount": 105_000_000.0,
                "pctChg": 2.44,
                "source": "fake",
                "preclose_source": "exchange",
                "is_final": True,
            },
            {
                "date": "2026-03-12",
                "open": 1.06,
                "high": 1.08,
                "low": 1.05,
                "close": 1.071,
                "preclose": 1.05,
                "volume": 100_000_000.0,
                "amount": 107_100_000.0,
                "pctChg": 2.0,
                "source": "fake",
                "preclose_source": "corp_action",
                "is_final": True,
            },
        ],
        columns=list(RAW_BAR_COLUMNS),
    )

    def mock_hithink_http_get(url: str, params: Any, headers: Any, timeout: float) -> Any:
        params = dict(params or {})
        if url.endswith("/api/fund/corporate-actions/dividends"):
            if params.get("thscode") == "510300.SH":
                return {
                    "code": 0,
                    "data": {
                        "item": [
                            {
                                "ex_dividend_date_ms": _ms("2026-03-12"),
                                "per_ten_cash_before_tax": 1.0,  # div_ps = 0.10 -> ex_preclose(4.10, 0.10) = 4.00
                            }
                        ]
                    },
                }
            return {"code": 0, "data": {"item": []}}
        if url.endswith("/api/fund/market/historical") and params.get("thscode") == "588000.SH":
            return {
                "code": 0,
                "data": {
                    "item": [
                        {
                            "date_ms": _ms("2026-03-11"),
                            "open_price": 1.41,
                            "high_price": 1.46,
                            "low_price": 1.40,
                            "close_price": 1.45,
                            "volume": 60_000_000.0,
                            "turnover": 87_000_000.0,
                        },
                        {
                            "date_ms": _ms("2026-03-12"),
                            "open_price": 1.6675,  # +15% open: limit-up for 10% board, NOT limit-up for 20% STAR ETF!
                            "high_price": 1.68,
                            "low_price": 1.60,
                            "close_price": 1.62,
                            "volume": 70_000_000.0,
                            "turnover": 114_100_000.0,
                        },
                    ]
                },
            }
        # Empty response for A-share dump/batch so ProviderChain cleanly falls over to FakeProvider
        return {"code": 3002, "message": "not ready", "data": None}

    hp_mock = HithinkProvider(api_key="dummy_offline_test_key", http_get=mock_hithink_http_get, sleep=lambda _: None)
    fp_d12 = FakeProvider(
        "fake_d12",
        bars={
            "SH600000": make_raw_bars(["2026-03-11", "2026-03-12"], [12.5, 12.8], prev_close=12.0),
            "SH518880": make_raw_bars(["2026-03-11", "2026-03-12"], [7.60, 7.676], prev_close=7.50),
            "SH513100": split_513100,
            # FakeProvider leaves preclose_source="prev_close" (4.10) on 510300 -> Hithink enriches ex-div preclose=4.00!
            "SH510300": make_raw_bars(["2026-03-11", "2026-03-12"], [4.10, 4.04], prev_close=4.05),
            "SH000300": make_raw_bars(["2026-03-11", "2026-03-12"], [4150.0, 4180.0], prev_close=4110.0),
        },
    )
    chain_d12 = ProviderChain([hp_mock, fp_d12], cross_check_sample=0, now_fn=lambda: datetime(2026, 3, 12, 18, 0, tzinfo=CN_TZ))

    res_d12 = update_daily_silver(chain_d12, silver_dir=silver_dir, target_date="2026-03-12", hot_year=2026)
    assert res_d12["status"] == "appended"
    assert res_d12["appended_dates"] == ["2026-03-12"]
    assert res_d12["appended_rows"] == 1
    assert res_d12["etf_appended_dates"] == ["2026-03-12"]
    assert res_d12["etf_rows_appended"] == 4
    assert compute_file_sha256(etf_dir / "year=2025.parquet") == cold_2025_etf_sha

    etf_after_tbl = pq.read_table(etf_dir / "year=2026_ytd.parquet")
    assert etf_after_tbl.schema == ETF_BAR_SCHEMA
    etf_after = etf_after_tbl.to_pandas()
    d12_rows = etf_after[etf_after["date"] == pd.Timestamp("2026-03-12")].set_index("code")

    # 1) SH513100 split: prev_adj=10.50 * (1.071 / 1.05) = 10.71, adj_factor=10.0, adj_open=10.60, no false limit_down_open!
    assert float(d12_rows.loc["SH513100", "adj_close"]) == pytest.approx(10.71, rel=1e-5)
    assert float(d12_rows.loc["SH513100", "adj_factor"]) == pytest.approx(10.0, rel=1e-5)
    assert float(d12_rows.loc["SH513100", "adj_open"]) == pytest.approx(10.60, rel=1e-5)
    assert bool(d12_rows.loc["SH513100", "limit_down_open"]) is False

    # 2) SH510300 cash dividend enriched via Hithink: prev_adj=(4.10 * 1.2 = 4.92) * (4.04 / 4.00) = 4.9692!
    assert float(d12_rows.loc["SH510300", "raw_preclose"]) == pytest.approx(4.00, rel=1e-5)
    assert float(d12_rows.loc["SH510300", "adj_close"]) == pytest.approx(4.92 * (4.04 / 4.00), rel=1e-5)

    # 3) SH588000 served by Hithink fund fallback: +15% open is NOT limit_up_open under 20% STAR ETF limit!
    assert float(d12_rows.loc["SH588000", "adj_close"]) == pytest.approx(1.62, rel=1e-5)
    assert bool(d12_rows.loc["SH588000", "limit_up_open"]) is False

    # Idempotent re-run via standalone append_daily_etfs returns up_to_date
    etf_idem = append_daily_etfs(chain_d12, silver_dir=silver_dir, target_date="2026-03-12", hot_year=2026)
    assert etf_idem["status"] == "up_to_date" and etf_idem["appended_rows"] == 0


def test_full_market_pit_st_state_machine_and_main_board_one_word_5pct(tmp_path: Path) -> None:
    """[H-4] Full-market (SH60/SH68/SZ00/SZ30/BJ) PIT ST state machine + one-word ±5% immediate activation."""
    from cn_data_hub.providers.tushare import TushareProvider
    from cn_data_hub.v2.silver import build_pit_st_panel_from_namechanges

    cal = pd.bdate_range("2024-04-25", "2024-05-15")
    codes = ["SH600001", "SH600002", "SH688001", "SZ000001", "SZ300001", "BJ430047"]

    # 1) Tushare namechange format (covers SH688001 *ST, SH600001 cap+uncap, BJ430047 delist '退')
    ts_nc = pd.DataFrame(
        [
            {"ts_code": "688001.SH", "name": "华兴源创", "start_date": "20190722", "end_date": "20240429"},
            {"ts_code": "688001.SH", "name": "*ST源创", "start_date": "20240430", "end_date": "20240509"},
            {"ts_code": "688001.SH", "name": "华兴源创", "start_date": "20240510", "end_date": None},
            {"ts_code": "600001.SH", "name": "*ST沪主", "start_date": "20240429", "end_date": None},
            {"ts_code": "430047.BJ", "name": "退市北交", "start_date": "20240506", "end_date": "20240510"},
            # Future event after calendar end must NEVER leak into cal
            {"ts_code": "300001.SZ", "name": "*ST未来", "start_date": "20240601", "end_date": None},
        ]
    )
    ts_path = tmp_path / "namechange.parquet"
    ts_nc.to_parquet(ts_path, index=False)

    # 2) SZ exchange event format (变更日期/变更后简称)
    sz_nc = pd.DataFrame(
        [
            {"证券代码": "000001", "变更日期": "2024-04-01", "变更后简称": "ST深主"},
            {"证券代码": "000001", "变更日期": "2024-05-07", "变更后简称": "深主恢复"},
        ]
    )
    sz_path = tmp_path / "sz_change_name.parquet"
    sz_nc.to_parquet(sz_path, index=False)

    # 3) SH600002 has NO namechange record -> pure-price fallback!
    # Day 4 (2024-05-01): exact one-word -5.0% limit-down (open=high=low=close=9.50 vs prev 10.00) -> immediate ST!
    # Day 8 (2024-05-07): normal intraday -5.0% drop (open=9.90, high=9.95, low=9.50, close=9.50) -> NOT one-word!
    ro = pd.DataFrame(10.0, index=cal, columns=codes, dtype="float64")
    rh = pd.DataFrame(10.2, index=cal, columns=codes, dtype="float64")
    rl = pd.DataFrame(9.8, index=cal, columns=codes, dtype="float64")
    rc = pd.DataFrame(10.0, index=cal, columns=codes, dtype="float64")
    # Single-day exact one-word -5% on SH600002 at 2024-05-01
    d_one = pd.Timestamp("2024-05-01")
    ro.loc[d_one, "SH600002"] = 9.50
    rh.loc[d_one, "SH600002"] = 9.50
    rl.loc[d_one, "SH600002"] = 9.50
    rc.loc[d_one, "SH600002"] = 9.50
    # Next day reverts to 9.50 normal trading (no 2nd 5% limit touch yet)
    rc.loc[cal[cal > d_one], "SH600002"] = 9.50
    ro.loc[cal[cal > d_one], "SH600002"] = 9.45
    rh.loc[cal[cal > d_one], "SH600002"] = 9.60
    rl.loc[cal[cal > d_one], "SH600002"] = 9.40

    st_panel, covered = build_pit_st_panel_from_namechanges(
        cal,
        codes,
        [ts_path, sz_path],
        raw_open=ro,
        raw_high=rh,
        raw_low=rl,
        raw_close=rc,
        enable_price_fallback=True,
        return_covered_codes=True,
    )

    assert "SH688001" in covered and "SH600002" not in covered
    # STAR SH688001 *ST exact timeline
    assert bool(st_panel.loc[pd.Timestamp("2024-04-29"), "SH688001"]) is False
    assert bool(st_panel.loc[pd.Timestamp("2024-04-30"), "SH688001"]) is True
    assert bool(st_panel.loc[pd.Timestamp("2024-05-09"), "SH688001"]) is True
    assert bool(st_panel.loc[pd.Timestamp("2024-05-10"), "SH688001"]) is False
    # SH600001 Main Board ST
    assert bool(st_panel.loc[pd.Timestamp("2024-04-26"), "SH600001"]) is False
    assert bool(st_panel.loc[pd.Timestamp("2024-04-29"), "SH600001"]) is True
    # SZ000001 pre-window ST -> uncap on 2024-05-07
    assert bool(st_panel.loc[pd.Timestamp("2024-05-06"), "SZ000001"]) is True
    assert bool(st_panel.loc[pd.Timestamp("2024-05-07"), "SZ000001"]) is False
    # BJ430047 delisting consolidation '退'
    assert bool(st_panel.loc[pd.Timestamp("2024-05-03"), "BJ430047"]) is False
    assert bool(st_panel.loc[pd.Timestamp("2024-05-06"), "BJ430047"]) is True
    assert bool(st_panel.loc[pd.Timestamp("2024-05-13"), "BJ430047"]) is False
    # SZ300001 future ST event after cal[-1] must NOT leak
    assert bool(st_panel["SZ300001"].any()) is False
    # SH600002 uncovered Main Board stock: immediate activation on single-day exact one-word -5%
    assert bool(st_panel.loc[pd.Timestamp("2024-04-30"), "SH600002"]) is False
    assert bool(st_panel.loc[d_one, "SH600002"]) is True

    # Verify TushareProvider.fetch_namechange wrapper
    class _MockPro:
        def namechange(self, **kwargs):
            return ts_nc.copy()

    tp = TushareProvider(pro=_MockPro())
    got_nc = tp.fetch_namechange()
    assert list(got_nc.columns) == ["code", "ts_code", "name", "start_date", "end_date", "change_reason"]
    assert "SH688001" in set(got_nc["code"])


def test_append_daily_equities_multiday_backfill_no_future_st_overwrite(tmp_path: Path) -> None:
    """[H-4]/[L-1] Multi-day backfill (last_date, end_dt] must NOT overwrite historical days with latest name_map."""
    from cn_data_hub.schema import InstrumentInfo
    from cn_data_hub.v2.silver import bootstrap_equities_silver

    # Case A: Without namechange table, multi-day backfill uses latest uni_info (*ST on 2026-03-16)
    # Historical days 2026-03-12 and 2026-03-13 MUST remain is_st=False (not overwritten by 2026-03-16 name!)
    src_a = _build_synthetic_sources(tmp_path / "src_a")
    sdir_a = tmp_path / "silver_a"
    bootstrap_equities_silver(
        silver_dir=sdir_a,
        small_cap_cache_dir=src_a["sc_dir"],
        v2_cache_dir=src_a["v2_dir"],
        hot_year=2026,
    )
    bars_multi = {
        "SH600000": make_raw_bars(
            ["2026-03-11", "2026-03-12", "2026-03-13", "2026-03-16"],
            [12.5, 12.6, 12.7, 12.065],
            prev_close=12.0,
        ),
        "SH688001": make_raw_bars(
            ["2026-03-11", "2026-03-12", "2026-03-13", "2026-03-16"],
            [61.0, 62.0, 63.0, 60.0],
            prev_close=60.0,
        ),
    }
    # Latest live universe says BOTH SH600000 and SH688001 are now *ST on 2026-03-16
    uni_latest = {
        "SH600000": InstrumentInfo("SH600000", "*ST浦发", None, True, "main_sh"),
        "SH688001": InstrumentInfo("SH688001", "*ST源创", None, True, "star"),
    }
    chain_a = ProviderChain(
        [FakeProvider("fake_multi", bars=bars_multi, universe=uni_latest)],
        cross_check_sample=0,
        now_fn=lambda: datetime(2026, 3, 16, 18, 0, tzinfo=CN_TZ),
    )
    res_a = append_daily_equities(
        chain_a,
        silver_dir=sdir_a,
        target_date="2026-03-16",
        codes=["SH600000", "SH688001"],
        hot_year=2026,
        append_benchmarks=False,
        append_etfs=False,
    )
    assert res_a["appended_dates"] == ["2026-03-12", "2026-03-13", "2026-03-16"]
    df_a = pq.read_table(sdir_a / "bars_1d" / "equities" / "year=2026_ytd.parquet").to_pandas()
    df_a = df_a.set_index(["date", "code"])
    # Historical backfill days MUST NOT be retroactively stamped True by 2026-03-16 live name!
    assert bool(df_a.loc[(pd.Timestamp("2026-03-12"), "SH600000"), "is_st"]) is False
    assert bool(df_a.loc[(pd.Timestamp("2026-03-13"), "SH600000"), "is_st"]) is False
    assert bool(df_a.loc[(pd.Timestamp("2026-03-12"), "SH688001"), "is_st"]) is False
    assert bool(df_a.loc[(pd.Timestamp("2026-03-13"), "SH688001"), "is_st"]) is False
    # Current live day (2026-03-16 == today) accurately reflects *ST
    assert bool(df_a.loc[(pd.Timestamp("2026-03-16"), "SH600000"), "is_st"]) is True
    assert bool(df_a.loc[(pd.Timestamp("2026-03-16"), "SH688001"), "is_st"]) is True

    # Case B: With PIT namechange table, multi-day backfill splits exact transition dates day-by-day!
    src_b = _build_synthetic_sources(tmp_path / "src_b")
    sdir_b = tmp_path / "silver_b"
    bootstrap_equities_silver(
        silver_dir=sdir_b,
        small_cap_cache_dir=src_b["sc_dir"],
        v2_cache_dir=src_b["v2_dir"],
        hot_year=2026,
    )
    nc_df = pd.DataFrame(
        [
            {"ts_code": "688001.SH", "name": "华兴源创", "start_date": "20190722", "end_date": "20260312"},
            {"ts_code": "688001.SH", "name": "*ST源创", "start_date": "20260313", "end_date": None},
        ]
    )
    chain_b = ProviderChain(
        [FakeProvider("fake_multi_b", bars=bars_multi, universe=uni_latest)],
        cross_check_sample=0,
        now_fn=lambda: datetime(2026, 3, 16, 18, 0, tzinfo=CN_TZ),
    )
    res_b = append_daily_equities(
        chain_b,
        silver_dir=sdir_b,
        target_date="2026-03-16",
        codes=["SH688001"],
        hot_year=2026,
        append_benchmarks=False,
        append_etfs=False,
        namechange_sources=nc_df,
    )
    assert res_b["appended_dates"] == ["2026-03-12", "2026-03-13", "2026-03-16"]
    df_b = pq.read_table(sdir_b / "bars_1d" / "equities" / "year=2026_ytd.parquet").to_pandas()
    df_b = df_b.set_index(["date", "code"])
    assert bool(df_b.loc[(pd.Timestamp("2026-03-12"), "SH688001"), "is_st"]) is False
    assert bool(df_b.loc[(pd.Timestamp("2026-03-13"), "SH688001"), "is_st"]) is True
    assert bool(df_b.loc[(pd.Timestamp("2026-03-16"), "SH688001"), "is_st"]) is True

    # Case C: Pure historical backfill (now=2026-03-20, target_date=2026-03-16) without namechange table:
    # Even the last backfilled day (2026-03-16 < today) MUST NOT be polluted by 2026-03-20 live uni_info!
    src_c = _build_synthetic_sources(tmp_path / "src_c")
    sdir_c = tmp_path / "silver_c"
    bootstrap_equities_silver(
        silver_dir=sdir_c,
        small_cap_cache_dir=src_c["sc_dir"],
        v2_cache_dir=src_c["v2_dir"],
        hot_year=2026,
    )
    chain_c = ProviderChain(
        [FakeProvider("fake_hist_c", bars=bars_multi, universe=uni_latest)],
        cross_check_sample=0,
        now_fn=lambda: datetime(2026, 3, 20, 18, 0, tzinfo=CN_TZ),
    )
    res_c = append_daily_equities(
        chain_c,
        silver_dir=sdir_c,
        target_date="2026-03-16",
        codes=["SH688001"],
        hot_year=2026,
        append_benchmarks=False,
        append_etfs=False,
    )
    assert res_c["appended_dates"] == ["2026-03-12", "2026-03-13", "2026-03-16"]
    df_c = pq.read_table(sdir_c / "bars_1d" / "equities" / "year=2026_ytd.parquet").to_pandas()
    df_c = df_c.set_index(["date", "code"])
    assert bool(df_c.loc[(pd.Timestamp("2026-03-12"), "SH688001"), "is_st"]) is False
    assert bool(df_c.loc[(pd.Timestamp("2026-03-13"), "SH688001"), "is_st"]) is False
    assert bool(df_c.loc[(pd.Timestamp("2026-03-16"), "SH688001"), "is_st"]) is False


def test_bootstrap_equities_silver_reconciles_sh68_star_and_main_one_word_5pct(tmp_path: Path) -> None:
    """[CR P1-1] bootstrap_equities_silver reconciles full-market namechange ST + Main Board one-word -5%
    and recomputes close/open limit masks even when legacy panels/is_st.parquet and aux limit files are all False."""
    from cn_data_hub.v2.silver import bootstrap_equities_silver

    src = _build_synthetic_sources(tmp_path / "src_boot")
    sc_dir = src["sc_dir"]
    pdir = sc_dir / "panels"
    st_dir = sc_dir / "st_snapshots"
    st_dir.mkdir(parents=True, exist_ok=True)

    # Modify SH600000 on 2026-03-11 to be an exact one-word -5.0% limit-down (12.0 -> 11.40) while
    # legacy panels/is_st.parquet, panels/limit_down.parquet, and aux limit_down_open.parquet remain ALL False!
    rc = pd.read_parquet(pdir / "raw_close.parquet")
    ro = pd.read_parquet(pdir / "raw_open.parquet")
    rh = pd.read_parquet(pdir / "raw_high.parquet")
    rl = pd.read_parquet(pdir / "raw_low.parquet")
    ac = pd.read_parquet(pdir / "adj_close.parquet")
    ao = pd.read_parquet(src["v2_dir"] / "exec_aux_panels" / "adj_open.parquet")
    dt_cap = pd.Timestamp("2026-03-11")
    for df_px in (ro, rh, rl, rc):
        df_px.loc[dt_cap, "SH600000"] = np.float32(11.40)  # 12.00 * 0.95 exact one-word -5%
    ac.loc[dt_cap, "SH600000"] = np.float32(22.80)
    ao.loc[dt_cap, "SH600000"] = np.float32(22.80)
    ro.to_parquet(pdir / "raw_open.parquet")
    rh.to_parquet(pdir / "raw_high.parquet")
    rl.to_parquet(pdir / "raw_low.parquet")
    rc.to_parquet(pdir / "raw_close.parquet")
    ac.to_parquet(pdir / "adj_close.parquet")
    ao.to_parquet(src["v2_dir"] / "exec_aux_panels" / "adj_open.parquet")

    # Place sh_change_name.parquet marking STAR stock SH688001 as *ST on 2026-03-10..2026-03-11
    pd.DataFrame(
        [
            {"ts_code": "688001.SH", "name": "华兴源创", "start_date": "20190722", "end_date": "20260309"},
            {"ts_code": "688001.SH", "name": "*ST源创", "start_date": "20260310", "end_date": None},
        ]
    ).to_parquet(st_dir / "sh_change_name.parquet", index=False)

    sdir = tmp_path / "silver_boot"
    bootstrap_equities_silver(
        silver_dir=sdir,
        small_cap_cache_dir=sc_dir,
        v2_cache_dir=src["v2_dir"],
        hot_year=2026,
    )

    df_2026 = pq.read_table(sdir / "bars_1d" / "equities" / "year=2026_ytd.parquet").to_pandas()
    df_2026 = df_2026.set_index(["date", "code"])
    # STAR SH688001 historical *ST reconciled accurately into Silver shard
    assert bool(df_2026.loc[(pd.Timestamp("2026-03-10"), "SH688001"), "is_st"]) is True
    assert bool(df_2026.loc[(pd.Timestamp("2026-03-11"), "SH688001"), "is_st"]) is True
    # Main Board SH600000 single-day exact one-word -5% activates is_st AND refreshes close+open limit_down!
    assert bool(df_2026.loc[(pd.Timestamp("2026-03-10"), "SH600000"), "is_st"]) is False
    assert bool(df_2026.loc[(dt_cap, "SH600000"), "is_st"]) is True
    assert bool(df_2026.loc[(dt_cap, "SH600000"), "limit_down_close"]) is True
    assert bool(df_2026.loc[(dt_cap, "SH600000"), "limit_down_open"]) is True


def test_pit_st_future_events_not_covered_and_interval_beats_legacy_event() -> None:
    """[CR P1-2] Future-only events must NOT mark a code covered (preserving Main Board price fallback),
    event-only pre-gap preserves price fallback, and interval records beat legacy event NaT overflow."""
    from cn_data_hub.v2.silver import build_pit_st_panel_from_namechanges

    cal = pd.bdate_range("2024-05-01", "2024-05-15")
    codes = ["SH600001", "SH600002", "SZ000001"]

    # 1) SH600001: ONLY has a future event after cal[-1] (2024-06-01) -> MUST NOT be in covered_codes!
    # 2) SH600002: event-only table with first event on 2024-05-10 -> pre-gap [0..2024-05-09] allows price fallback!
    # 3) SZ000001: BOTH Tushare interval table (uncapped on 2024-05-08!) AND stale legacy sz_change_name event
    #    table (still ST with end_date=NaT!) -> interval table MUST win so 2024-05-08..15 is False!
    ts_interval = pd.DataFrame(
        [
            {"ts_code": "000001.SZ", "name": "*ST深主", "start_date": "20240401", "end_date": "20240507"},
            {"ts_code": "000001.SZ", "name": "深主摘帽", "start_date": "20240508", "end_date": None},
        ]
    )
    legacy_event = pd.DataFrame(
        [
            {"证券代码": "600001", "变更日期": "2024-06-01", "变更后简称": "*ST未来"},
            {"证券代码": "600002", "变更日期": "2024-05-10", "变更后简称": "正常沪二"},
            # Stale legacy SZ table missing the 2024-05-08 uncap!
            {"证券代码": "000001", "变更日期": "2024-04-01", "变更后简称": "*ST深主"},
        ]
    )

    ro = pd.DataFrame(10.0, index=cal, columns=codes, dtype="float64")
    rh = pd.DataFrame(10.2, index=cal, columns=codes, dtype="float64")
    rl = pd.DataFrame(9.8, index=cal, columns=codes, dtype="float64")
    rc = pd.DataFrame(10.0, index=cal, columns=codes, dtype="float64")
    # Inject exact one-word -5% on 2024-05-06 for BOTH SH600001 (future-only) and SH600002 (pre-first-event gap)
    d_hit = pd.Timestamp("2024-05-06")
    for c in ("SH600001", "SH600002"):
        ro.loc[d_hit, c] = 9.50
        rh.loc[d_hit, c] = 9.50
        rl.loc[d_hit, c] = 9.50
        rc.loc[d_hit, c] = 9.50

    st_panel, covered = build_pit_st_panel_from_namechanges(
        cal,
        codes,
        [ts_interval, legacy_event],
        raw_open=ro,
        raw_high=rh,
        raw_low=rl,
        raw_close=rc,
        enable_price_fallback=True,
        return_covered_codes=True,
    )
    # SH600001 had ONLY a future event (> cal[-1]) -> must NOT be marked covered, price fallback triggers on 05-06!
    assert "SH600001" not in covered
    assert bool(st_panel.loc[d_hit, "SH600001"]) is True
    # SH600002 pre-first-event gap (05-06 < 05-10) activates via one-word -5%; post-05-10 follows event (False)
    assert bool(st_panel.loc[d_hit, "SH600002"]) is True
    assert bool(st_panel.loc[pd.Timestamp("2024-05-10"), "SH600002"]) is False
    # SZ000001 interval beats stale legacy event NaT: True on 05-07, False on 05-08..05-15!
    assert bool(st_panel.loc[pd.Timestamp("2024-05-07"), "SZ000001"]) is True
    assert bool(st_panel.loc[pd.Timestamp("2024-05-08"), "SZ000001"]) is False
    assert bool(st_panel.loc[pd.Timestamp("2024-05-15"), "SZ000001"]) is False


def test_p1_n2_live_day_overrides_stale_namechange_and_st_reform_date(tmp_path: Path) -> None:
    """[P1-N2] On live day (>= today_str), even codes covered by a stale namechange table (end_date=NaT)
    must OR-activate is_st from fresh exchange name / Main Board one-word ±5%, while historical days (< today)
    NEVER back-project live names. Also verifies 2026-07-06 Main Board ST 5% -> 10% boundary."""
    from cn_data_hub.schema import InstrumentInfo
    from cn_data_hub.v2.silver import (
        board_daily_limit_ratio,
        bootstrap_equities_silver,
        compute_board_limit_pct_panel,
    )

    # 1) 2026-07-06 Main Board ST 5% -> 10% boundary
    assert board_daily_limit_ratio("SH600000", pd.Timestamp("2026-07-03"), True) == pytest.approx(0.05)
    assert board_daily_limit_ratio("SH600000", pd.Timestamp("2026-07-06"), True) == pytest.approx(0.10)
    cal_r = pd.DatetimeIndex(["2026-07-03", "2026-07-06"])
    st_r = pd.DataFrame({"SH600000": [True, True], "SH688001": [True, True]}, index=cal_r)
    lim_r = compute_board_limit_pct_panel(cal_r, ["SH600000", "SH688001"], st_r)
    assert float(lim_r.loc[pd.Timestamp("2026-07-03"), "SH600000"]) == pytest.approx(0.05)
    assert float(lim_r.loc[pd.Timestamp("2026-07-06"), "SH600000"]) == pytest.approx(0.10)
    assert float(lim_r.loc[pd.Timestamp("2026-07-03"), "SH688001"]) == pytest.approx(0.20)

    # 2) Stale namechange.parquet says SH688001 & SH600000 are normal with end_date=NaT;
    #    on live day 2026-03-16, SH688001 receives live *ST name and SH600000 prints one-word -5%.
    src = _build_synthetic_sources(tmp_path / "src_n2")
    sdir = tmp_path / "silver_n2"
    bootstrap_equities_silver(
        silver_dir=sdir,
        small_cap_cache_dir=src["sc_dir"],
        v2_cache_dir=src["v2_dir"],
        hot_year=2026,
    )
    stale_nc = pd.DataFrame(
        [
            {"ts_code": "688001.SH", "name": "华兴源创", "start_date": "20190722", "end_date": None},
            {"ts_code": "600000.SH", "name": "浦发银行", "start_date": "20100101", "end_date": None},
        ]
    )
    sh60_bars = pd.DataFrame(
        [
            {"date": "2026-03-11", "open": 12.4, "high": 12.6, "low": 12.3, "close": 12.5, "preclose": 12.0, "volume": 1e6, "amount": 12.5e6, "source": "fake", "preclose_source": "exchange", "is_final": True},
            {"date": "2026-03-12", "open": 12.5, "high": 12.7, "low": 12.4, "close": 12.6, "preclose": 12.5, "volume": 1e6, "amount": 12.6e6, "source": "fake", "preclose_source": "exchange", "is_final": True},
            # Live day 2026-03-16: exact one-word -5% (12.6 * 0.95 = 11.97)
            {"date": "2026-03-16", "open": 11.97, "high": 11.97, "low": 11.97, "close": 11.97, "preclose": 12.6, "volume": 1e5, "amount": 11.97e5, "source": "fake", "preclose_source": "exchange", "is_final": True},
        ]
    )
    bars_n2 = {
        "SH600000": sh60_bars,
        "SH688001": make_raw_bars(["2026-03-11", "2026-03-12", "2026-03-16"], [61.0, 62.0, 58.0], prev_close=60.0),
    }
    uni_n2 = {
        "SH600000": InstrumentInfo("SH600000", "浦发银行", None, False, "main_sh"),
        "SH688001": InstrumentInfo("SH688001", "*ST源创", None, True, "star"),
    }
    chain_n2 = ProviderChain(
        [FakeProvider("fake_n2", bars=bars_n2, universe=uni_n2)],
        cross_check_sample=0,
        now_fn=lambda: datetime(2026, 3, 16, 18, 0, tzinfo=CN_TZ),
    )
    append_daily_equities(
        chain_n2,
        silver_dir=sdir,
        target_date="2026-03-16",
        codes=["SH600000", "SH688001"],
        hot_year=2026,
        append_benchmarks=False,
        append_etfs=False,
        namechange_sources=stale_nc,
    )
    df_n2 = pq.read_table(sdir / "bars_1d" / "equities" / "year=2026_ytd.parquet").to_pandas().set_index(["date", "code"])
    # Historical day 2026-03-12 (< today 2026-03-16) stays False (zero backward leak!)
    assert bool(df_n2.loc[(pd.Timestamp("2026-03-12"), "SH688001"), "is_st"]) is False
    assert bool(df_n2.loc[(pd.Timestamp("2026-03-12"), "SH600000"), "is_st"]) is False
    # Live day 2026-03-16 (>= today): BOTH stale-covered stocks immediately activate ST!
    assert bool(df_n2.loc[(pd.Timestamp("2026-03-16"), "SH688001"), "is_st"]) is True
    assert bool(df_n2.loc[(pd.Timestamp("2026-03-16"), "SH600000"), "is_st"]) is True
    assert bool(df_n2.loc[(pd.Timestamp("2026-03-16"), "SH600000"), "limit_down_close"]) is True
