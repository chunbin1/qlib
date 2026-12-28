"""Comprehensive offline TDD suite for ``silver/etf_5m_daily``, causal ETF NAV/IOPV premium,
morning-halt 5m invariants, per-ETF Silver daily healing, and ``cn_limit_lab`` Hub-v2 isomorphism.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cn_data_hub.chain import ProviderChain
from cn_data_hub.providers.fake import FakeProvider, make_raw_bars
from cn_data_hub.schema import InstrumentInfo
from cn_data_hub.v2.cloud import verify_manifest
from cn_data_hub.v2.contract import (
    ETF_BAR_SCHEMA,
    ETF_M5_CHECKPOINT_COLS_19,
    ETF_M5_EXTRA_CHECKPOINT_COLS,
    SILVER_ETF_5M_DAILY_COLS,
    SILVER_ETF_5M_DAILY_RELPATH,
    SILVER_ETF_5M_DAILY_SCHEMA,
    compute_file_sha256,
    read_year_shards_dedup_arrow,
    seal_year_shards,
    write_parquet_zstd_atomic,
)
from cn_data_hub.v2.etf_nav_5m import (
    aggregate_etf_5m_checkpoints,
    assemble_etf_5m_daily_frame,
    bootstrap_etf_5m_daily,
    compute_causal_etf_nav_series,
    fetch_eastmoney_lsjz_recent,
    fetch_etf_morning_halt_dates,
    fetch_etf_nav_with_fallback,
    fetch_sina_etf_nav_history,
    is_statutory_etf_morning_halt_title,
    parse_eastmoney_pingzhong_nav,
    parse_tencent_etf_iopv_quotes,
    sync_etf_nav_5m,
)
from cn_data_hub.v2.micro_5m import (
    CANON_5M_MINS,
    MICRO_5M_CHECKPOINT_COLS,
    UTC8_MS,
    compute_daily_micro_5m_from_48,
    normalize_and_aggregate_bars_5m,
)
from cn_data_hub.v2.silver import append_daily_etfs


def _make_etf_5m_day(
    date_str: str,
    symbol: str,
    *,
    first_slot: int = 0,
    base_px: float = 2.000,
    bar_amt: float = 5_000_000.0,
) -> pd.DataFrame:
    """Build synthetic right-closed 5m bars starting at ``first_slot`` (e.g. ``12`` = ``10:35`` morning halt)."""
    day_ms = int(pd.Timestamp(date_str).value // 1_000_000)
    rows: list[dict[str, Any]] = []
    for slot in range(first_slot, 48):
        m_right = int(CANON_5M_MINS[slot])
        ts_ms = day_ms + m_right * 60_000 - UTC8_MS
        px = round(base_px + 0.001 * (slot - first_slot), 3)
        rows.append(
            {
                "ts": ts_ms,
                "symbol": symbol,
                "open": px,
                "high": round(px + 0.002, 3),
                "low": round(max(0.001, px - 0.002), 3),
                "close": px,
                "volume": bar_amt / px,
                "amount": bar_amt,
            }
        )
    return pd.DataFrame(rows)


def _make_silver_etf_row(
    date_str: str,
    code: str,
    *,
    raw_open: float,
    raw_close: float,
    raw_preclose: float,
    adj_factor: float = 1.0,
    amount_yuan: float = 1e8,
    listed_days: int = 100,
    is_t0: bool = True,
) -> dict[str, Any]:
    return {
        "date": pd.Timestamp(date_str),
        "code": code,
        "name": code,
        "category": "etf",
        "is_t0": is_t0,
        "true_list_date": "2018-01-01",
        "listed_days": np.int32(listed_days),
        "raw_open": np.float32(raw_open),
        "raw_high": np.float32(max(raw_open, raw_close) * 1.005),
        "raw_low": np.float32(min(raw_open, raw_close) * 0.995),
        "raw_close": np.float32(raw_close),
        "raw_preclose": np.float32(raw_preclose),
        "adj_open": np.float32(raw_open * adj_factor),
        "adj_high": np.float32(max(raw_open, raw_close) * 1.005 * adj_factor),
        "adj_low": np.float32(min(raw_open, raw_close) * 0.995 * adj_factor),
        "adj_close": np.float32(raw_close * adj_factor),
        "adj_factor": np.float32(adj_factor),
        "vol_shares": np.float32(amount_yuan / max(raw_close, 1e-3)),
        "amount_yuan": np.float32(amount_yuan),
        "limit_up_open": False,
        "limit_down_open": False,
    }


# ---------------------------------------------------------------------------
# 1. Zero-qlib & Exact 30-Column Shared Schema Contract + Schema Evolution
# ---------------------------------------------------------------------------
def test_zero_qlib_and_exact_30_col_etf_5m_daily_contract(tmp_path: Path) -> None:
    import cn_data_hub.v2.etf_nav_5m as mod

    tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "qlib" and not alias.name.startswith("qlib.")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module != "qlib" and not node.module.startswith("qlib.")

    assert SILVER_ETF_5M_DAILY_RELPATH == "etf_5m_daily"
    assert ETF_M5_CHECKPOINT_COLS_19 == MICRO_5M_CHECKPOINT_COLS
    assert len(ETF_M5_CHECKPOINT_COLS_19) == 19
    assert ETF_M5_EXTRA_CHECKPOINT_COLS == ("m5_amt_up_to_1030", "m5_c_1035", "m5_amt_1035")
    assert len(SILVER_ETF_5M_DAILY_COLS) == 30
    assert len(SILVER_ETF_5M_DAILY_SCHEMA) == 30

    assert SILVER_ETF_5M_DAILY_SCHEMA.field("date").type == pa.timestamp("ns")
    assert SILVER_ETF_5M_DAILY_SCHEMA.field("code").type == pa.string()
    assert SILVER_ETF_5M_DAILY_SCHEMA.field("causal_ref_nav_date").type == pa.timestamp("ns")
    assert SILVER_ETF_5M_DAILY_SCHEMA.field("morning_halted").type == pa.bool_()
    for f_col in (
        "official_unit_nav",
        "causal_unit_nav",
        "iopv_close",
        "causal_nav_prem_pct",
        *ETF_M5_CHECKPOINT_COLS_19,
        *ETF_M5_EXTRA_CHECKPOINT_COLS,
    ):
        assert SILVER_ETF_5M_DAILY_SCHEMA.field(f_col).type == pa.float32()

    # Forward-compatible Arrow reader across 39-col cold shard + 40-col hot shard (m5_amt_up_to_1030 added)
    cold_p = tmp_path / "year=2025.parquet"
    hot_p = tmp_path / "year=2026_ytd.parquet"
    write_parquet_zstd_atomic(
        pa.table(
            {
                "date": pa.array(pd.to_datetime(["2025-12-31"]), type=pa.timestamp("ns")),
                "code": pa.array(["SZ000001"], type=pa.string()),
                "m5_c_0935": pa.array([np.float32(10.5)], type=pa.float32()),
            }
        ),
        cold_p,
    )
    write_parquet_zstd_atomic(
        pa.table(
            {
                "date": pa.array(pd.to_datetime(["2026-01-05"]), type=pa.timestamp("ns")),
                "code": pa.array(["SZ000001"], type=pa.string()),
                "m5_c_0935": pa.array([np.float32(10.8)], type=pa.float32()),
                "m5_amt_up_to_1030": pa.array([np.float32(12_000_000.0)], type=pa.float32()),
            }
        ),
        hot_p,
    )
    merged_tbl = read_year_shards_dedup_arrow([cold_p, hot_p], columns=["date", "code", "m5_c_0935", "m5_amt_up_to_1030"])
    merged_df = merged_tbl.to_pandas()
    assert len(merged_df) == 2
    assert pd.isna(merged_df.iloc[0]["m5_amt_up_to_1030"])
    assert merged_df.iloc[1]["m5_amt_up_to_1030"] == pytest.approx(12_000_000.0)

    # seal_year_shards seals etf_5m_daily year=2025_ytd.parquet -> year=2025.parquet
    hub_seal = tmp_path / "hub_seal"
    etf_5m_seal_dir = hub_seal / "silver" / "etf_5m_daily"
    empty_row = {c: [pd.Timestamp("2025-12-31")] if "date" in c else (["SH513100"] if c == "code" else ([False] if c == "morning_halted" else [np.float32(1.0)])) for c in SILVER_ETF_5M_DAILY_COLS}
    write_parquet_zstd_atomic(pd.DataFrame(empty_row), etf_5m_seal_dir / "year=2025_ytd.parquet", schema=SILVER_ETF_5M_DAILY_SCHEMA)
    seal_res = seal_year_shards(hub_seal, year=2025, update_manifest=False)
    assert seal_res["ok"] is True
    assert (etf_5m_seal_dir / "year=2025.parquet").is_file()
    assert not (etf_5m_seal_dir / "year=2025_ytd.parquet").exists()


# ---------------------------------------------------------------------------
# 2. NAV / IOPV Fetchers & Causal Split/Dividend NAV Premium Engine
# ---------------------------------------------------------------------------
def test_nav_and_iopv_parsers_with_fallback_chain() -> None:
    d1_ms = int(pd.Timestamp("2026-12-23").value // 1_000_000) - UTC8_MS
    d2_ms = int(pd.Timestamp("2026-12-24").value // 1_000_000) - UTC8_MS
    js_body = (
        "var fS_name = '纳指ETF'; "
        f"var Data_netWorthTrend = {json.dumps([{'x': d1_ms, 'y': 1.8550, 'equityReturn': 0.52, 'unitMoney': ''}, {'x': d2_ms, 'y': 1.8626, 'equityReturn': 0.41, 'unitMoney': ''}])};"
    )
    df_pz = parse_eastmoney_pingzhong_nav(js_body, start_date="2026-12-01")
    assert len(df_pz) == 2
    assert df_pz["unit_nav"].tolist() == pytest.approx([1.8550, 1.8626])

    def _mock_lsjz(url: str, **kw: Any) -> str:
        return json.dumps(
            {
                "Data": {
                    "LSJZList": [
                        {"FSRQ": "2026-12-25", "DWJZ": "1.8701", "JZZZL": "0.40", "FHFCZ": ""},
                    ]
                }
            }
        )

    df_ls = fetch_eastmoney_lsjz_recent("SH513100", start_date="2026-12-01", http_get=_mock_lsjz)
    assert len(df_ls) == 1
    assert df_ls.iloc[0]["unit_nav"] == pytest.approx(1.8701)

    # Fallback to Sina CaihuiFundInfoService.getNav when Eastmoney fails
    def _mock_em_fail_sina_ok(url: str, **kw: Any) -> str:
        if "eastmoney.com" in url:
            raise ConnectionError("Eastmoney timeout")
        return json.dumps(
            {
                "result": {
                    "data": {
                        "total_num": "2",
                        "data": [
                            {"fbrq": "2026-12-24 00:00:00", "jjjz": "1.8626"},
                            {"fbrq": "2026-12-23 00:00:00", "jjjz": "1.8550"},
                        ],
                    }
                }
            }
        )

    df_fb = fetch_etf_nav_with_fallback("SH513100", start_date="2026-12-01", end_date="2026-12-25", http_get=_mock_em_fail_sina_ok)
    assert len(df_fb) == 2
    assert df_fb["unit_nav"].tolist() == pytest.approx([1.8550, 1.8626])
    df_sn = fetch_sina_etf_nav_history("SH513100", start_date="2026-12-01", end_date="2026-12-25", http_get=_mock_em_fail_sina_ok)
    assert len(df_sn) == 2

    # Tencent qt.gtimg.cn quote parser (parts[3]=last, parts[30]=ts, parts[77]=prem, parts[78]=iopv, parts[81]=nav)
    parts = [""] * 85
    parts[1] = "纳指ETF"
    parts[2] = "513100"
    parts[3] = "2.241"
    parts[30] = "20261225161412"
    parts[77] = "19.91"
    parts[78] = "1.8689"
    parts[81] = "1.8626"
    tx_line = f'v_sh513100="{"~".join(parts)}";\n'
    parsed_q = parse_tencent_etf_iopv_quotes(tx_line)
    assert "SH513100" in parsed_q
    q = parsed_q["SH513100"]
    assert q["date"] == "2026-12-25"
    assert q["is_post_close"] is True
    assert q["iopv"] == pytest.approx(1.8689)
    assert q["latest_nav"] == pytest.approx(1.8626)


def test_causal_etf_nav_series_us_qdii_cutoff_splits_dividends_and_iopv_fallback() -> None:
    # 1) US QDII (`SH513100`) MUST anchor strictly to `nav_date <= T - 1 calendar day`, never peeking `FSRQ == T`!
    us_bars = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-12-24", "2026-12-25"]),
            "raw_close": [2.230, 2.241],
            "raw_preclose": [2.150, 2.230],
        }
    )
    us_nav = pd.DataFrame(
        {
            "nav_date": pd.to_datetime(["2026-12-23", "2026-12-24", "2026-12-25"]),
            "unit_nav": [1.8550, 1.8623, 1.9999],  # 2026-12-25 NAV is published T+1 evening; must NOT leak into T!
            "nav_ret_pct": [0.40, 0.39, 7.39],
        }
    )
    res_us = compute_causal_etf_nav_series(us_bars, us_nav, "SH513100")
    r_dec25 = res_us.iloc[1]
    assert r_dec25["causal_ref_nav_date"] == pd.Timestamp("2026-12-24")
    assert r_dec25["causal_unit_nav"] == pytest.approx(1.8623, rel=1e-5)
    # Percentage points: (2.241 / 1.8623 - 1) * 100 = +20.335%
    assert r_dec25["causal_nav_prem_pct"] == pytest.approx((2.241 / 1.8623 - 1.0) * 100.0, abs=1e-3)
    assert r_dec25["official_unit_nav"] == pytest.approx(1.9999, rel=1e-5)

    # 2) Non-halted 1:4 split benchmark date (`SZ159941`-style: day T market still trades unsplit 2.384 while
    #    DWJZ[T] drops 4x to 0.5992; day T+1 market trades split 0.602 with raw_preclose=0.596) -> ZERO +298% spike!
    split_bars = pd.DataFrame(
        {
            "date": pd.to_datetime(["2022-07-01", "2022-07-04", "2022-07-05"]),
            "raw_close": [2.380, 2.384, 0.602],
            "raw_preclose": [2.370, 2.380, 0.596],
        }
    )
    split_nav = pd.DataFrame(
        {
            "nav_date": pd.to_datetime(["2022-06-30", "2022-07-01", "2022-07-04", "2022-07-05"]),
            "unit_nav": [2.3750, 2.3968, 0.5992, 0.6010],
            "nav_ret_pct": [0.10, 0.92, 0.00, 0.30],
        }
    )
    res_split = compute_causal_etf_nav_series(split_bars, split_nav, "SZ159941")
    assert np.all(np.abs(res_split["causal_nav_prem_pct"].to_numpy()) < 3.0)

    # 3) Domestic ETF (`SH512480`) non-halted 1:2 split + early post-close IOPV fallback + cash ex-dividend (`SH511260`)
    dom_split_bars = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-07-01", "2026-07-02", "2026-07-03"]),
            "raw_close": [1.800, 1.820, 0.915],
            "raw_preclose": [1.790, 1.800, 0.910],
        }
    )
    dom_split_nav = pd.DataFrame(
        {
            "nav_date": pd.to_datetime(["2026-07-01", "2026-07-02", "2026-07-03"]),
            "unit_nav": [1.798, 0.909, 0.914],
            "nav_ret_pct": [0.50, 1.11, 0.55],
        }
    )
    res_dom_split = compute_causal_etf_nav_series(dom_split_bars, dom_split_nav, "SH512480")
    assert np.all(np.abs(res_dom_split["causal_nav_prem_pct"].to_numpy()) < 1.5)

    # Cash ex-dividend (`SH511260`: 1.50 RMB cash dividend on T+1 when evening T+1 NAV has not arrived yet -> uses ex_div_cash,
    # or uses post-close iopv_close when supplied)
    bond_bars = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-12-21", "2026-12-22", "2026-12-23"]),
            "raw_close": [135.50, 134.05, 134.20],
            "raw_preclose": [135.40, 134.00, 134.05],  # 1.50 RMB cash ex-dividend on 2026-12-22!
        }
    )
    bond_nav_lagging = pd.DataFrame(
        {
            "nav_date": pd.to_datetime(["2026-12-21"]),  # Simulate 16:00 CST before Dec 22/23 NAV arrives
            "unit_nav": [135.48],
            "nav_ret_pct": [0.05],
        }
    )
    res_bond_div = compute_causal_etf_nav_series(
        bond_bars,
        bond_nav_lagging,
        "SH511260",
        iopv_close_by_date={pd.Timestamp("2026-12-23"): 134.12},
    )
    # On 2026-12-22 (no iopv_close, NAV lagging at Dec 21 = 135.48), ex_div_cash = 135.50 - 134.00 = 1.50 -> eff_nav = 133.98
    assert res_bond_div.iloc[1]["causal_unit_nav"] == pytest.approx(135.48 - 1.50, abs=1e-3)
    assert abs(float(res_bond_div.iloc[1]["causal_nav_prem_pct"])) < 0.2
    # On 2026-12-23, post-close iopv_close=134.12 overrides lagging NAV!
    assert res_bond_div.iloc[2]["causal_unit_nav"] == pytest.approx(134.12, abs=1e-3)
    assert res_bond_div.iloc[2]["causal_ref_nav_date"] == pd.Timestamp("2026-12-23")


# ---------------------------------------------------------------------------
# 3. Statutory Morning-Halt Notices & 5m Causal Checkpoint Invariants
# ---------------------------------------------------------------------------
def test_morning_halt_notice_filter_and_causal_5m_invariants() -> None:
    assert is_statutory_etf_morning_halt_title("国泰纳斯达克100ETF二级市场交易价格溢价风险提示及临时停牌公告") is True
    assert is_statutory_etf_morning_halt_title("关于博时标普500ETF停复牌的公告") is True
    assert is_statutory_etf_morning_halt_title("关于旗下基金所持停牌股票估值调整的公告") is False
    assert is_statutory_etf_morning_halt_title("2025年年度报告摘要") is False

    cal = pd.DatetimeIndex(pd.to_datetime(["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25"]))

    def _mock_ann(url: str, **kw: Any) -> str:
        return json.dumps(
            {
                "data": {
                    "list": [
                        # Sunday pre-Monday notice -> maps to Monday 2026-12-21
                        {
                            "notice_date": "2026-12-20 00:00:00",
                            "title": "纳指ETF二级市场交易价格溢价风险提示及临时停牌公告",
                        },
                        # Valuation adjustment -> MUST be ignored!
                        {
                            "notice_date": "2026-12-22 00:00:00",
                            "title": "关于旗下基金所持停牌股票估值调整的公告",
                        },
                        # Friday morning halt notice
                        {
                            "notice_date": "2026-12-25 00:00:00",
                            "title": "纳指ETF溢价风险提示及停复牌公告",
                        },
                    ]
                }
            }
        )

    halts = fetch_etf_morning_halt_dates("SH513100", cal, start_date="2026-12-01", http_get=_mock_ann)
    assert halts == {"2026-12-21", "2026-12-25"}

    # Aggregate 36-bar morning-halted ETF day (resumes at slot 12 = 10:35) vs normal 48-bar day
    bars_halted = _make_etf_5m_day("2026-12-25", "513100.XSHG", first_slot=12, base_px=2.243, bar_amt=80_000_000.0)
    bars_normal = _make_etf_5m_day("2026-12-25", "511260.XSHG", first_slot=0, base_px=134.100, bar_amt=20_000_000.0)
    chk = aggregate_etf_5m_checkpoints(pd.concat([bars_halted, bars_normal], ignore_index=True))
    assert len(chk) == 2

    h_row = chk[chk["code"] == "SH513100"].iloc[0]
    assert bool(h_row["_bar_morning_halted"]) is True
    for z_col in ("m5_amt_0935", "m5_amt_0935_0945", "m5_amt_0935_1000", "m5_amt_up_to_1030"):
        assert float(h_row[z_col]) == 0.0
    for nan_col in ("m5_open", "m5_c_0935", "m5_c_0945", "m5_c_1000", "m5_c_1030", "m5_vwap_0935_0945", "m5_vwap_0935_1000"):
        assert np.isnan(float(h_row[nan_col])), f"{nan_col} leaked future resumption price!"
    assert float(h_row["m5_c_1035"]) == pytest.approx(2.243, abs=1e-4)
    assert float(h_row["m5_amt_1035"]) == pytest.approx(80_000_000.0)
    assert np.isfinite(float(h_row["m5_vwap"])) and float(h_row["m5_vwap"]) > 2.24

    # Assemble full frame across:
    # - 2026-12-21: historical notice-backed morning halt WITHOUT raw 5m bars -> amounts 0.0, prices NaN
    # - 2026-12-22: historical non-halted day WITHOUT raw 5m bars -> morning_halted=False, all m5_* NaN (raw_open fallback!)
    # - 2026-12-25: 5m-backed morning halt -> morning_halted=True, morning amounts 0.0, morning prices NaN, 10:35 populated
    etf_daily = pd.DataFrame(
        [
            {"date": "2026-12-21", "code": "SH513100", "raw_close": 2.18, "raw_preclose": 2.15},
            {"date": "2026-12-22", "code": "SH513100", "raw_close": 2.20, "raw_preclose": 2.18},
            {"date": "2026-12-25", "code": "SH513100", "raw_close": 2.241, "raw_preclose": 2.23},
        ]
    )
    nav_map = {
        "SH513100": pd.DataFrame(
            {
                "nav_date": pd.to_datetime(["2026-12-18", "2026-12-21", "2026-12-24"]),
                "unit_nav": [1.84, 1.85, 1.8626],
                "nav_ret_pct": [0.2, 0.5, 0.6],
            }
        )
    }
    assembled = assemble_etf_5m_daily_frame(
        etf_daily,
        nav_by_code=nav_map,
        halt_days_by_code={"SH513100": {"2026-12-21", "2026-12-25"}},
        m5_checkpoints_df=chk[chk["code"] == "SH513100"],
    )
    assert list(assembled.columns) == list(SILVER_ETF_5M_DAILY_COLS)
    r_21, r_22, r_25 = assembled.iloc[0], assembled.iloc[1], assembled.iloc[2]

    # Notice-backed halt without 5m bars
    assert bool(r_21["morning_halted"]) is True
    assert float(r_21["m5_amt_0935"]) == 0.0 and float(r_21["m5_amt_up_to_1030"]) == 0.0
    assert np.isnan(float(r_21["m5_c_0935"])) and np.isnan(float(r_21["m5_c_1035"]))

    # Non-halted historical day without 5m bars -> m5_amt_0935 MUST stay NaN so readers fall back to raw_open!
    assert bool(r_22["morning_halted"]) is False
    assert np.isnan(float(r_22["m5_amt_0935"])) and np.isnan(float(r_22["m5_c_0935"]))

    # 5m-backed morning halt
    assert bool(r_25["morning_halted"]) is True
    assert float(r_25["m5_amt_0935"]) == 0.0 and np.isnan(float(r_25["m5_c_0935"]))
    assert float(r_25["m5_c_1035"]) == pytest.approx(2.243, abs=1e-4)


# ---------------------------------------------------------------------------
# 4. Bootstrap, Incremental Sync (Cold Shard Immutability), & CLI sync-daily
# ---------------------------------------------------------------------------
def test_bootstrap_and_sync_etf_5m_daily_preserves_cold_shards_and_older_5m(tmp_path: Path) -> None:
    from cn_data_hub.v2.cli import run_sync_daily

    hub = tmp_path / "hub_v2"
    bronze_etf = tmp_path / "bronze_etf_5m"
    etf_bar_dir = hub / "silver" / "bars_1d" / "etfs"

    rows_2025 = [
        _make_silver_etf_row("2025-12-30", "SH513100", raw_open=1.80, raw_close=1.82, raw_preclose=1.79),
        _make_silver_etf_row("2025-12-31", "SH513100", raw_open=1.82, raw_close=1.84, raw_preclose=1.82),
    ]
    rows_2026_init = [
        _make_silver_etf_row("2026-11-10", "SH513100", raw_open=2.05, raw_close=2.08, raw_preclose=2.04),
        _make_silver_etf_row("2026-12-24", "SH513100", raw_open=2.21, raw_close=2.23, raw_preclose=2.20),
    ]
    write_parquet_zstd_atomic(pd.DataFrame(rows_2025), etf_bar_dir / "year=2025.parquet", schema=ETF_BAR_SCHEMA)
    write_parquet_zstd_atomic(pd.DataFrame(rows_2026_init), etf_bar_dir / "year=2026_ytd.parquet", schema=ETF_BAR_SCHEMA)

    nav_df = pd.DataFrame(
        {
            "nav_date": pd.to_datetime(["2025-12-29", "2025-12-30", "2026-11-09", "2026-12-23", "2026-12-24"]),
            "unit_nav": [1.78, 1.80, 1.84, 1.855, 1.8626],
            "nav_ret_pct": [0.1, 1.1, 0.5, 0.4, 0.41],
        }
    )
    b5m_init = pd.concat(
        [
            _make_etf_5m_day("2026-11-10", "513100.XSHG", first_slot=0, base_px=2.06),
            _make_etf_5m_day("2026-12-24", "513100.XSHG", first_slot=0, base_px=2.22),
        ],
        ignore_index=True,
    )

    boot = bootstrap_etf_5m_daily(
        hub,
        bronze_etf_5m_dir=bronze_etf,
        start_date="2025-01-01",
        end_date="2026-12-24",
        hot_year=2026,
        update_manifest=True,
        nav_fetcher=lambda code, **kw: nav_df,
        halt_fetcher=lambda code, cal, **kw: {"2025-12-31", "2026-12-25"},
        bars_5m_fetcher=lambda codes, s, e: (b5m_init, {"selected_provider": "fake"}),
        iopv_fetcher=lambda codes: {},
    )
    assert boot["ok"] is True
    assert boot["total_rows"] == 4
    assert verify_manifest(hub)["ok"] is True

    cold_2025_p = hub / "silver" / "etf_5m_daily" / "year=2025.parquet"
    cold_bar_2025_p = etf_bar_dir / "year=2025.parquet"
    sha_cold_5m_before = compute_file_sha256(cold_2025_p)
    sha_cold_bar_before = compute_file_sha256(cold_bar_2025_p)

    # Append 2026-12-25 to hot ETF bars and run incremental sync_etf_nav_5m with a narrow 10-day lookback
    # (simulate online 5m provider only returning 2026-12-25 while 2026-11-10 is older!)
    rows_2026_next = rows_2026_init + [
        _make_silver_etf_row("2026-12-25", "SH513100", raw_open=2.24, raw_close=2.241, raw_preclose=2.23)
    ]
    write_parquet_zstd_atomic(pd.DataFrame(rows_2026_next), etf_bar_dir / "year=2026_ytd.parquet", schema=ETF_BAR_SCHEMA)

    b5m_dec25 = _make_etf_5m_day("2026-12-25", "513100.XSHG", first_slot=12, base_px=2.243)
    sync_res = sync_etf_nav_5m(
        hub,
        bronze_etf_5m_dir=bronze_etf,
        target_date="2026-12-25",
        lookback_days=20,
        hot_year=2026,
        update_manifest=True,
        nav_fetcher=lambda code, **kw: nav_df,
        halt_fetcher=lambda code, cal, **kw: {"2026-12-25"},
        bars_5m_fetcher=lambda codes, s, e: (b5m_dec25, {"selected_provider": "fake"}),
        iopv_fetcher=lambda codes: {},
    )
    assert sync_res["ok"] is True
    assert sync_res["touched_shards"] == ["year=2026_ytd.parquet"]
    # Cold shards MUST be bit-for-bit untouched!
    assert compute_file_sha256(cold_2025_p) == sha_cold_5m_before
    assert compute_file_sha256(cold_bar_2025_p) == sha_cold_bar_before
    assert verify_manifest(hub)["ok"] is True

    hot_df = pq.read_table(hub / "silver" / "etf_5m_daily" / "year=2026_ytd.parquet").to_pandas()
    assert len(hot_df) == 3
    # Older 2026-11-10 5m checkpoints preserved!
    nov10 = hot_df[hot_df["date"] == pd.Timestamp("2026-11-10")].iloc[0]
    assert float(nov10["m5_c_0935"]) == pytest.approx(2.06, abs=1e-3)
    # New 2026-12-25 morning-halted row verified!
    dec25 = hot_df[hot_df["date"] == pd.Timestamp("2026-12-25")].iloc[0]
    assert bool(dec25["morning_halted"]) is True
    assert float(dec25["m5_amt_0935"]) == 0.0 and np.isnan(float(dec25["m5_c_0935"]))
    assert float(dec25["m5_c_1035"]) == pytest.approx(2.243, abs=1e-3)
    assert float(dec25["causal_nav_prem_pct"]) == pytest.approx((2.241 / 1.8626 - 1.0) * 100.0, abs=1e-2)

    # Verify CLI run_sync_daily non-blocking etf_5m hook
    cli_res = run_sync_daily(
        hub,
        target_date="2026-12-25",
        no_cloud=True,
        silver_update_fn=lambda **kw: {"ok": True, "last_date": "2026-12-25", "appended_dates": ["2026-12-25"]},
        features_update_fn=lambda **kw: {"ok": True, "target_date": "2026-12-25"},
        sync_micro_5m=False,
        sync_etf_5m=True,
        etf_5m_sync_fn=lambda **kw: (_ for _ in ()).throw(RuntimeError("transient network failure")),
    )
    assert cli_res["ok"] is True
    assert cli_res["steps"]["etf_5m"]["ok"] is False
    assert cli_res["steps"]["etf_5m"]["status"] == "non_blocking_error"


# ---------------------------------------------------------------------------
# 5. Equity micro_5m.py Morning-Halt Fixes (#7 Section 四.1)
# ---------------------------------------------------------------------------
def test_equity_micro_5m_retains_morning_halted_day_without_future_price_backfill() -> None:
    # Case A: 48-slot array where morning 09:35..10:30 has o=0, c=0, v=0, a=0 and trades resume at 10:35 (slot 12)
    o = np.zeros((1, 48), dtype=np.float64)
    h = np.zeros((1, 48), dtype=np.float64)
    l = np.zeros((1, 48), dtype=np.float64)
    c = np.zeros((1, 48), dtype=np.float64)
    v = np.zeros((1, 48), dtype=np.float64)
    a = np.zeros((1, 48), dtype=np.float64)
    for s in range(12, 48):
        px = 15.0 + 0.02 * (s - 12)
        o[0, s] = px
        h[0, s] = px + 0.05
        l[0, s] = px - 0.05
        c[0, s] = px + 0.01
        v[0, s] = 10_000.0
        a[0, s] = 10_000.0 * px

    df_48 = compute_daily_micro_5m_from_48(pd.DatetimeIndex(["2026-12-25"]), np.array(["SZ000001"], dtype=object), o, h, l, c, v, a)
    assert len(df_48) == 1, "valid_day must NOT drop morning-halted equity day with afternoon trades!"
    r48 = df_48.iloc[0]
    for nan_col in ("m5_open", "m5_c_0935", "m5_c_0945", "m5_c_1000", "m5_c_1030", "m5_vwap_0935_0945", "m5_vwap_0935_1000"):
        assert np.isnan(float(r48[nan_col])), f"{nan_col} must stay NaN on morning halt"
    for z_col in ("m5_amt_0935", "m5_amt_0935_0945", "m5_amt_0935_1000", "m5_amt_up_to_1030"):
        assert float(r48[z_col]) == 0.0
    for fin_col in ("m5_close", "m5_vwap", "m5_tot_amt", "m5_c_1130", "m5_c_1430", "m5_rv", "m5_tail30_ret", "m5_smart_money_q"):
        assert np.isfinite(float(r48[fin_col])), f"{fin_col} must be finite after afternoon resumption"

    # Case B: Partial 36-bar input (`10:35..15:00` only) through normalize_and_aggregate_bars_5m
    partial_36 = _make_etf_5m_day("2026-12-25", "000001.XSHE", first_slot=12, base_px=15.0, bar_amt=300_000.0)
    df_36 = normalize_and_aggregate_bars_5m(partial_36, shift_plus_5min=False)
    assert len(df_36) == 1
    r36 = df_36.iloc[0]
    assert np.isnan(float(r36["m5_c_0935"])) and np.isnan(float(r36["m5_c_1030"]))
    assert float(r36["m5_amt_0935"]) == 0.0 and float(r36["m5_amt_up_to_1030"]) == 0.0
    assert np.isfinite(float(r36["m5_c_1130"])) and np.isfinite(float(r36["m5_vwap"]))


# ---------------------------------------------------------------------------
# 6. Per-ETF Watermark Healing & Unadjusted Sina Fallback in silver.py
# ---------------------------------------------------------------------------
def test_silver_append_daily_etfs_heals_lagging_etfs_per_code_with_sina_fallback(tmp_path: Path) -> None:
    sdir = tmp_path / "hub_v2" / "silver"
    etf_dir = sdir / "bars_1d" / "etfs"

    # Simulate 2026-12-25 16:50 partial update: SH513100 already reached 2026-12-25, while SH512480 lagged at 2026-12-23!
    init_rows = [
        _make_silver_etf_row("2026-12-23", "SH512480", raw_open=1.50, raw_close=1.52, raw_preclose=1.49, adj_factor=2.0, listed_days=500),
        _make_silver_etf_row("2026-12-23", "SH513100", raw_open=2.18, raw_close=2.20, raw_preclose=2.17, adj_factor=5.0, listed_days=600),
        _make_silver_etf_row("2026-12-24", "SH513100", raw_open=2.20, raw_close=2.23, raw_preclose=2.20, adj_factor=5.0, listed_days=601),
        _make_silver_etf_row("2026-12-25", "SH513100", raw_open=2.24, raw_close=2.241, raw_preclose=2.23, adj_factor=5.0, listed_days=602),
    ]
    init_df = pd.DataFrame(init_rows).sort_values(["date", "code"]).reset_index(drop=True)
    write_parquet_zstd_atomic(init_df, etf_dir / "year=2026_ytd.parquet", schema=ETF_BAR_SCHEMA)

    # Primary FakeProvider still lags SH512480 at 2026-12-23; Sina unadjusted daily fallback supplies 12-24 & 12-25!
    fake_prov = FakeProvider(
        name="tencent",
        universe={
            "SH512480": InstrumentInfo(code="SH512480", name="半导体ETF", list_date="2019-06-12", is_st=False, board="main"),
            "SH513100": InstrumentInfo(code="SH513100", name="纳指ETF", list_date="2013-05-15", is_st=False, board="main"),
        },
        bars={
            "SH512480": make_raw_bars(["2026-12-23"], [1.52], preclose=[1.49]),
            "SH513100": make_raw_bars(["2026-12-23", "2026-12-24", "2026-12-25"], [2.20, 2.23, 2.241]),
        },
    )
    chain = ProviderChain([fake_prov])

    def _fake_sina_1d(code: str, start: str, end: str, now_dt: Any) -> pd.DataFrame:
        assert code == "SH512480"
        return make_raw_bars(
            ["2026-12-23", "2026-12-24", "2026-12-25"],
            [1.52, 1.55, 1.58],
            preclose=[1.49, 1.52, 1.55],
            source="sina_etf_1d",
        )

    from cn_data_hub.v2.silver import _append_etfs_unlocked

    res = _append_etfs_unlocked(
        chain,
        sdir,
        "2026-12-25",
        hot_year=2026,
        sina_daily_fetcher=_fake_sina_1d,
    )
    assert res["status"] == "appended"
    assert res["appended_rows"] == 2
    assert res["appended_dates"] == ["2026-12-24", "2026-12-25"]

    healed_df = pq.read_table(etf_dir / "year=2026_ytd.parquet").to_pandas()
    assert len(healed_df) == 6
    assert healed_df.groupby("code")["date"].max().to_dict() == {
        "SH512480": pd.Timestamp("2026-12-25"),
        "SH513100": pd.Timestamp("2026-12-25"),
    }
    # Pre-existing 4 rows MUST remain bit-for-bit identical!
    merged_chk = init_df.merge(healed_df, on=["date", "code"], suffixes=("_old", "_new"))
    assert len(merged_chk) == 4
    for col in ("raw_close", "adj_close", "amount_yuan", "listed_days"):
        np.testing.assert_array_equal(merged_chk[f"{col}_old"].to_numpy(), merged_chk[f"{col}_new"].to_numpy())

    # Second call via public append_daily_etfs is idempotent up_to_date
    res2 = append_daily_etfs(chain, silver_dir=sdir, target_date="2026-12-25", hot_year=2026)
    assert res2["status"] == "up_to_date"
    assert res2["appended_rows"] == 0


# ---------------------------------------------------------------------------
# 7. cn_limit_lab Hub-v2 Isomorphism Tests (M1/M2/T2/C3 Gates & Execution)
# ---------------------------------------------------------------------------
def test_cn_limit_lab_axis_c_t2_and_catalyst_etf_premium_and_halt_isomorphism() -> None:
    from cn_limit_lab.catalyst.catalyst_engine import (
        AccountSimConfig as CatSimConfig,
        CatalystStore,
        PortfolioConfig as CatPortConfig,
        build_causal_defensive_etf_choice,
        run_catalyst_lot_backtest,
    )
    from cn_limit_lab.micro_limit.micro_limit_engine import ETFPanelStore, FastMarketStore
    from cn_limit_lab.micro_limit.run_axis_c_asymmetry import build_causal_etf_sleeve_weights
    from cn_limit_lab.t0_multi.run_pillar_t2_etf import (
        EtfLotSimConfig,
        ThreeFactorParams,
        build_three_factor_target_weights,
        run_etf_lot_backtest,
    )

    cal = pd.bdate_range("2026-09-01", periods=75)
    n_cal = len(cal)

    # --- A) M1/M2 Axis-C defensive sleeve: 3.0% buy gate + daily post-sample spike veto ---
    ecodes = ["SH511260", "SH518880", "SH513100", "SH510880", "SH510300"]
    ac_mat = np.column_stack(
        [
            np.linspace(100.0, 102.0, n_cal),  # SH511260 steady bond
            np.linspace(100.0, 96.0, n_cal),   # SH518880 downtrend (< MA40)
            np.linspace(100.0, 130.0, n_cal),  # SH513100 strong uptrend (> MA40)
            np.linspace(100.0, 95.0, n_cal),
            np.linspace(100.0, 94.0, n_cal),
        ]
    )
    ac_df = pd.DataFrame(ac_mat, index=cal, columns=ecodes)
    prem_mat = np.zeros((n_cal, len(ecodes)), dtype=np.float64)
    # Last 10 days: SH513100 premium spikes to +12.5% (> 3.0% cap!)
    prem_mat[-10:, 2] = 12.5

    def _mk_fast_store(prem: np.ndarray | None) -> FastMarketStore:
        z1 = np.ones((n_cal, 1), dtype=np.float32)
        b1 = np.zeros((n_cal, 1), dtype=bool)
        etf_st = ETFPanelStore(
            cal=cal,
            codes=ecodes,
            raw_open=ac_mat.copy(),
            raw_close=ac_mat.copy(),
            adj_open=ac_mat.copy(),
            adj_close=ac_mat.copy(),
            amount_yuan=np.full_like(ac_mat, 1e8),
            adj_close_df=ac_df,
            causal_nav_prem_pct=prem,
        )
        return FastMarketStore(
            cal=cal,
            codes=["SZ000001"],
            is_star=np.array([False]),
            is_mc=np.array([True]),
            raw_open=z1,
            raw_close=z1,
            raw_high=z1,
            raw_low=z1,
            adj_open=z1,
            adj_close=z1,
            vol_shares=z1,
            turn_pct=z1,
            amount_yuan=z1,
            circ_mv=z1,
            listed_days=z1 * 200,
            is_st=b1,
            pit_fin_risk=b1,
            limit_up_close=b1,
            limit_down_close=b1,
            limit_up_open=b1,
            limit_down_open=b1,
            last_valid_idx=np.array([n_cal - 1], dtype=np.int32),
            pit_bps=None,
            pit_roe=None,
            pit_ann_rev=None,
            pit_ann_np=None,
            industry_map=None,
            benchmarks=pd.DataFrame(index=cal),
            regime_ext=None,
            etfs=etf_st,
        )

    w_legacy = build_causal_etf_sleeve_weights(_mk_fast_store(None), "gold_nasdaq_trend_bond", rebal_freq=5)
    w_gated = build_causal_etf_sleeve_weights(_mk_fast_store(prem_mat), "gold_nasdaq_trend_bond", rebal_freq=5)
    assert float(w_legacy[-1, 2]) == pytest.approx(0.50)  # Legacy held 50% SH513100
    # Gated MUST veto SH513100 across ALL of the last 10 days (including non-5d mid-week days!) -> 100% SH511260
    assert np.all(w_gated[-10:, 2] == 0.0)
    assert np.allclose(w_gated[-10:, 0], 1.0)

    # --- B) Pillar T2 ETF rotation: <=3.0% entry gate, >6.0% extreme-premium forced exit, 09:36 morning-halt block ---
    t2_codes = ["513100.SH", "518880.SH", "511260.SH"]
    t2_ac = pd.DataFrame(
        {
            "513100.SH": np.linspace(1.00, 1.45, n_cal),  # #1 momentum leader
            "518880.SH": np.linspace(1.00, 1.22, n_cal),  # #2 clean momentum fallback
            "511260.SH": np.linspace(1.00, 1.03, n_cal),
        },
        index=cal,
    )
    t2_prem = pd.DataFrame(0.2, index=cal, columns=t2_codes)
    # Day -6..-4: 513100.SH already held, premium rises to 4.5% (>3.0% buy gate, <=6.0% hold cap -> allowed to hold if already held)
    # Day -3..-1: 513100.SH premium spikes to 8.5% (>6.0% hold cap -> MUST force-exit even with huge switch_val=5.0!)
    t2_prem.iloc[-6:-3, 0] = 4.5
    t2_prem.iloc[-3:, 0] = 8.5

    p_t2 = ThreeFactorParams(bias_n=10, momentum_day=10, slope_n=15, eff_n=10, switch_val=5.0, top_k=1)
    w_t2 = build_three_factor_target_weights(
        t2_ac, t2_ac * 1.002, t2_ac * 0.998, t2_ac, t2_codes, p_t2, use_cache=False, causal_nav_prem_pct=t2_prem
    )
    # Before spike: holds 513100.SH; at 4.5% (already held): keeps 513100.SH; at 8.5% (>6.0%): force-rotates to 518880.SH!
    assert float(w_t2.iloc[-7]["513100.SH"]) == pytest.approx(1.0)
    assert float(w_t2.iloc[-5]["513100.SH"]) == pytest.approx(1.0)
    assert float(w_t2.iloc[-2]["513100.SH"]) == 0.0
    assert float(w_t2.iloc[-2]["518880.SH"]) == pytest.approx(1.0)

    # Also verify fresh entry at +4.5% (>3.0%) is blocked when NOT already held!
    t2_prem_always_45 = pd.DataFrame({"513100.SH": 4.5, "518880.SH": 0.1, "511260.SH": 0.0}, index=cal)
    w_t2_no_entry = build_three_factor_target_weights(
        t2_ac, t2_ac * 1.002, t2_ac * 0.998, t2_ac, t2_codes, p_t2, use_cache=False, causal_nav_prem_pct=t2_prem_always_45
    )
    assert float(w_t2_no_entry["513100.SH"].abs().sum()) == 0.0
    assert float(w_t2_no_entry.iloc[-1]["518880.SH"]) == pytest.approx(1.0)

    # Verify T2 lot simulator blocks 09:36 fill when morning_halted=True or amount_yuan=0
    halt_df = pd.DataFrame(False, index=cal, columns=t2_codes)
    halt_df["518880.SH"] = True  # Always morning-halted at 09:36!
    panel_t2 = {
        "raw_open": t2_ac.copy(),
        "raw_close": t2_ac.copy(),
        "adj_open": t2_ac.copy(),
        "adj_close": t2_ac.copy(),
        "amount_yuan": pd.DataFrame(1e8, index=cal, columns=t2_codes),
        "limit_up_open": pd.DataFrame(False, index=cal, columns=t2_codes),
        "limit_down_open": pd.DataFrame(False, index=cal, columns=t2_codes),
        "morning_halted": halt_df,
        "m5_c_0935": pd.DataFrame(np.nan, index=cal, columns=t2_codes),
        "m5_amt_0935": pd.DataFrame(0.0, index=cal, columns=t2_codes),
    }
    sim_halted = run_etf_lot_backtest(
        panel_t2,
        w_t2_no_entry,
        {"513100.SH": True, "518880.SH": True, "511260.SH": True},
        EtfLotSimConfig(
            capital=250_000.0,
            start_date=cal[-10].strftime("%Y-%m-%d"),
            end_date=cal[-1].strftime("%Y-%m-%d"),
            cash_yield_annual=0.0,
            etf_exec_time="09:36",
        ),
    )
    assert sim_halted["stats"]["buy_trades"] == 0, "Morning-halted ETF must NOT fill at 09:36 raw_open!"

    # --- C) Catalyst C3 defensive ETF choice & 09:38 morning-halt reroute to 511010.SH ---
    z_df = pd.DataFrame(10.0, index=cal, columns=["SZ000001"], dtype="float32")
    b_df = pd.DataFrame(False, index=cal, columns=["SZ000001"])
    cat_etfs = {
        "513100.SH": pd.DataFrame(
            {
                "raw_open": np.linspace(1.5, 2.1, n_cal),
                "raw_close": np.linspace(1.5, 2.1, n_cal),
                "adj_open": np.linspace(1.5, 2.1, n_cal),
                "adj_close": np.linspace(1.5, 2.1, n_cal),
                "amount": 1e8,
                "causal_nav_prem_pct": np.where(np.arange(n_cal) >= n_cal - 8, 9.5, 0.5),
                "morning_halted": False,
                "m5_c_0935": np.linspace(1.5, 2.1, n_cal),
                "m5_amt_0935": 5e6,
            },
            index=cal,
        ),
        "518880.SH": pd.DataFrame(
            {
                "raw_open": np.linspace(4.0, 4.6, n_cal),
                "raw_close": np.linspace(4.0, 4.6, n_cal),
                "adj_open": np.linspace(4.0, 4.6, n_cal),
                "adj_close": np.linspace(4.0, 4.6, n_cal),
                "amount": 1e8,
                "causal_nav_prem_pct": 0.1,
                "morning_halted": True,  # Simulate morning halt on 518880.SH so 09:38 sim reroutes to 511010.SH!
                "m5_c_0935": np.nan,
                "m5_amt_0935": 0.0,
            },
            index=cal,
        ),
        "511010.SH": pd.DataFrame(
            {
                "raw_open": np.linspace(100.0, 102.0, n_cal),
                "raw_close": np.linspace(100.0, 102.0, n_cal),
                "adj_open": np.linspace(100.0, 102.0, n_cal),
                "adj_close": np.linspace(100.0, 102.0, n_cal),
                "amount": 1e8,
                "causal_nav_prem_pct": 0.05,
                "morning_halted": False,
                "m5_c_0935": np.linspace(100.1, 102.1, n_cal),
                "m5_amt_0935": 1e7,
            },
            index=cal,
        ),
    }
    cat_store = CatalystStore(
        cal=cal,
        codes=["SZ000001"],
        raw_open=z_df,
        raw_close=z_df,
        raw_high=z_df,
        raw_low=z_df,
        adj_open=z_df,
        adj_close=z_df,
        adj_ret=pd.DataFrame(0.0, index=cal, columns=["SZ000001"], dtype="float32"),
        vol_shares=z_df * 1e5,
        turn_pct=z_df * 0.1,
        amount_yuan=z_df * 1e6,
        circ_mv=z_df * 1e8,
        is_st=b_df,
        limit_up_close=b_df,
        limit_down_close=b_df,
        limit_up_open=b_df,
        limit_down_open=b_df,
        touched_limit_up=b_df,
        limit_break_close=b_df,
        listed_days=pd.DataFrame(500.0, index=cal, columns=["SZ000001"], dtype="float32"),
        benchmarks=pd.DataFrame(index=cal),
        etfs=cat_etfs,
        pit_feats={},
        exact_pit_fin_risk=b_df,
        industry_map=pd.DataFrame(0, index=cal, columns=["SZ000001"], dtype="int16"),
        ind_id_to_name={0: "Tech"},
        pit_audit={},
    )

    def_choice = build_causal_defensive_etf_choice(cat_store, max_buy_prem_pct=3.0, rebal_freq=5)
    # Before last 8 days, 513100.SH has stronger momentum and 0.5% prem -> picked; during last 8 days (9.5% prem), vetoed -> 518880.SH!
    assert def_choice.iloc[-12] == "513100.SH"
    assert all(x == "518880.SH" for x in def_choice.iloc[-8:].tolist())

    # In 0% stock exposure defensive regime at 09:38, 518880.SH is morning-halted -> simulator MUST reroute to 511010.SH!
    cat_sim = run_catalyst_lot_backtest(
        cat_store,
        score_df=pd.DataFrame(1.0, index=cal, columns=["SZ000001"]),
        buy_elig_df=b_df,
        port_cfg=CatPortConfig(top_k=5),
        sim_cfg=CatSimConfig(
            capital=250_000.0,
            start_date=cal[-6].strftime("%Y-%m-%d"),
            end_date=cal[-1].strftime("%Y-%m-%d"),
            cash_yield_annual=0.0,
            etf_exec_time="09:38",
        ),
        exposure_s=pd.Series(0.0, index=cal),
        defensive_etf_choice=def_choice,
    )
    assert cat_sim["stats"]["etf_trades"] >= 1
    assert float(cat_sim["daily"]["def_exposure"].iloc[-1]) > 0.85


# ---------------------------------------------------------------------------
# 8. Auditor-CN (#18) Regression Suite: Internal Hot-Shard Gap Heal, Sina 1023
#    Ring-Buffer Head-Truncation Guard, Weekday-Aware US QDII IOPV, & Stage6
# ---------------------------------------------------------------------------
def test_auditor_cn_internal_hot_gap_heal_ring_buffer_guard_and_us_qdii_weekday_iopv(tmp_path: Path) -> None:
    from cn_data_hub.v2.etf_nav_5m import append_bronze_etf_5m_month, prune_bronze_etf_head_truncated_days
    from cn_data_hub.v2.micro_5m_providers import fetch_micro_5m_chain
    from cn_data_hub.v2.silver import _append_etfs_unlocked

    # --- 1) Must-Fix 1: Internal hot-shard gap healing & post-gap adj_factor / listed_days repair ---
    sdir = tmp_path / "hub_gap" / "silver"
    etf_dir = sdir / "bars_1d" / "etfs"
    eq_dir = sdir / "bars_1d" / "equities"
    eq_dir.mkdir(parents=True)
    # Reference 2026 trading calendar has 5 contiguous days: Dec 21..25
    eq_cal_df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25"]),
            "code": ["SH600000"] * 5,
            "amount_yuan": [1e8] * 5,
        }
    )
    pq.write_table(pa.Table.from_pandas(eq_cal_df, preserve_index=False), eq_dir / "year=2026_ytd.parquet")

    # SH513100 has 2026-12-21 (adj_factor=5.0, listed_days=600) and a gapped 2026-12-25 (corrupted adj_factor=5.013575, listed_days=601),
    # missing Dec 22, 23, 24! SH512480 is already complete across all 5 days.
    gapped_init = [
        _make_silver_etf_row("2026-12-21", "SH513100", raw_open=2.194, raw_close=2.216, raw_preclose=2.145, adj_factor=5.0, listed_days=600),
        _make_silver_etf_row("2026-12-25", "SH513100", raw_open=2.252, raw_close=2.249, raw_preclose=2.239, adj_factor=5.013575, listed_days=601),
        *[
            _make_silver_etf_row(d, "SH512480", raw_open=0.80, raw_close=0.81, raw_preclose=0.80, adj_factor=4.0, listed_days=500 + i)
            for i, d in enumerate(["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25"])
        ],
    ]
    write_parquet_zstd_atomic(
        pd.DataFrame(gapped_init).sort_values(["date", "code"]).reset_index(drop=True),
        etf_dir / "year=2026_ytd.parquet",
        schema=ETF_BAR_SCHEMA,
    )

    prov_gap = FakeProvider(
        name="tencent",
        universe={
            "SH513100": InstrumentInfo(code="SH513100", name="纳指ETF", list_date="2013-05-15", is_st=False, board="main"),
            "SH512480": InstrumentInfo(code="SH512480", name="半导体ETF", list_date="2019-06-12", is_st=False, board="main"),
        },
        bars={
            "SH513100": make_raw_bars(
                ["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25"],
                [2.216, 2.210, 2.210, 2.239, 2.249],
                preclose=[2.145, 2.216, 2.210, 2.210, 2.239],
            ),
            "SH512480": make_raw_bars(
                ["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25"],
                [0.81, 0.81, 0.81, 0.81, 0.81],
                preclose=[0.80, 0.81, 0.81, 0.81, 0.81],
            ),
        },
    )
    res_gap = _append_etfs_unlocked(ProviderChain([prov_gap]), sdir, "2026-12-25", hot_year=2026)
    assert res_gap["status"] == "appended"
    assert res_gap["appended_rows"] == 3
    assert res_gap["healed_gap_codes"] == ["SH513100"]

    healed_etf = pq.read_table(etf_dir / "year=2026_ytd.parquet").to_pandas()
    sh513100 = healed_etf[healed_etf["code"] == "SH513100"].sort_values("date").reset_index(drop=True)
    assert len(sh513100) == 5
    assert sh513100["listed_days"].tolist() == [600, 601, 602, 603, 604]
    np.testing.assert_allclose(sh513100["adj_factor"].to_numpy(), 5.0, rtol=1e-6)
    assert float(sh513100.iloc[-1]["adj_close"]) == pytest.approx(2.249 * 5.0, rel=1e-6)

    # --- 2) Must-Fix 2: Sina 1023 ring-buffer earliest-day truncation guard (provider + Bronze prune + assembly) ---
    hub_rb = tmp_path / "hub_rb"
    etf_rb_dir = hub_rb / "silver" / "bars_1d" / "etfs"
    write_parquet_zstd_atomic(
        pd.DataFrame(
            [
                _make_silver_etf_row("2026-11-27", "SH511260", raw_open=134.0, raw_close=134.1, raw_preclose=133.9, amount_yuan=2e8),
                _make_silver_etf_row("2026-11-30", "SH511260", raw_open=134.1, raw_close=134.2, raw_preclose=134.1, amount_yuan=2e8),
                _make_silver_etf_row("2026-11-27", "SH513100", raw_open=2.10, raw_close=2.12, raw_preclose=2.08, amount_yuan=3e8),
                _make_silver_etf_row("2026-11-30", "SH513100", raw_open=2.12, raw_close=2.14, raw_preclose=2.12, amount_yuan=3e8),
            ]
        ),
        etf_rb_dir / "year=2026_ytd.parquet",
        schema=ETF_BAR_SCHEMA,
    )
    # SH511260 on 2026-11-27 has 47 bars (09:40..15:00, missing 09:35 due to 1023 ceiling) despite daily amount_yuan > 0!
    # SH513100 on 2026-11-27 has 36 bars (10:35..15:00, genuine 10:30 morning-halt resumption)!
    trunc_47_bond = _make_etf_5m_day("2026-11-27", "511260.XSHG", first_slot=1, base_px=134.05)
    full_48_bond = _make_etf_5m_day("2026-11-30", "511260.XSHG", first_slot=0, base_px=134.15)
    halt_36_nas = _make_etf_5m_day("2026-11-27", "513100.XSHG", first_slot=12, base_px=2.11)
    full_48_nas = _make_etf_5m_day("2026-11-30", "513100.XSHG", first_slot=0, base_px=2.13)

    pulled_rb, _ = fetch_micro_5m_chain(
        ["SH511260", "SH513100"],
        "2026-11-27",
        "2026-11-30",
        providers=("sina",),
        hub_root=hub_rb,
        sina_fetcher=lambda codes, s, e, **_kw: pd.concat(
            [trunc_47_bond, full_48_bond, halt_36_nas, full_48_nas], ignore_index=True
        ),
    )
    d_pulled = pd.to_datetime(pulled_rb["ts"] + UTC8_MS, unit="ms").dt.strftime("%Y-%m-%d")
    pairs_pulled = set(zip(pulled_rb["symbol"].tolist(), d_pulled.tolist()))
    assert ("511260.XSHG", "2026-11-27") not in pairs_pulled, "47-bar head-truncated oldest day MUST be dropped!"
    assert ("513100.XSHG", "2026-11-27") in pairs_pulled, "36-bar 10:35..15:00 statutory morning halt MUST be kept!"

    # Verify Bronze pruner removes existing 47-bar & 11-bar head-truncated fragments while keeping 36-bar 10:35 halts
    bronze_rb = tmp_path / "bronze_rb"
    trunc_11_nas = _make_etf_5m_day("2026-11-11", "513100.XSHG", first_slot=37, base_px=2.05)
    append_bronze_etf_5m_month(
        bronze_rb,
        pd.concat([trunc_47_bond, full_48_bond, trunc_11_nas, halt_36_nas, full_48_nas], ignore_index=True),
    )
    pruned = prune_bronze_etf_head_truncated_days(bronze_rb)
    assert pruned["ok"] is True
    assert set(pruned["removed_symbol_days"]) == {
        ("511260.XSHG", "2026-11-27", 47),
        ("513100.XSHG", "2026-11-11", 11),
    }

    # Defense-in-depth in assemble_etf_5m_daily_frame if an unannounced first_slot=1 (09:40) fragment is passed directly
    chk_trunc = aggregate_etf_5m_checkpoints(trunc_47_bond)
    assembled_guard = assemble_etf_5m_daily_frame(
        pd.DataFrame([{"date": "2026-11-27", "code": "SH511260", "raw_close": 134.1, "raw_preclose": 133.9}]),
        nav_by_code={"SH511260": pd.DataFrame({"nav_date": pd.to_datetime(["2026-11-27"]), "unit_nav": [134.08]})},
        halt_days_by_code={"SH511260": set()},
        m5_checkpoints_df=chk_trunc,
    )
    assert bool(assembled_guard.iloc[0]["morning_halted"]) is False
    assert np.isnan(float(assembled_guard.iloc[0]["m5_amt_0935"]))
    assert np.isnan(float(assembled_guard.iloc[0]["m5_c_0935"]))

    # --- 3) Must-Fix 3: Wednesday 16:50 CST US QDII (`FSRQ` still at Monday T-2) adopts fresh post-close `iopv_close[T]` ---
    wed_bars = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-12-21", "2026-12-22", "2026-12-23"]),  # Mon, Tue, Wed
            "raw_close": [2.216, 2.210, 2.210],
            "raw_preclose": [2.145, 2.216, 2.210],
        }
    )
    # At Wed 16:50 CST, Eastmoney only has Fri Dec 18 & Mon Dec 21 NAV (Tue Dec 22 US NAV publishes Wed late night!)
    wed_nav = pd.DataFrame(
        {
            "nav_date": pd.to_datetime(["2026-12-18", "2026-12-21"]),
            "unit_nav": [1.8400, 1.8520],
            "nav_ret_pct": [0.30, 0.65],
        }
    )
    res_wed = compute_causal_etf_nav_series(
        wed_bars,
        wed_nav,
        "SH513100",
        iopv_close_by_date={
            pd.Timestamp("2026-12-21"): 1.8450,  # Monday has Fri Dec 18 NAV (== T-3D expected) -> keeps official 1.8400!
            pd.Timestamp("2026-12-23"): 1.8680,  # Wednesday has Mon Dec 21 NAV (< Tue Dec 22 expected) -> adopts IOPV 1.8680!
        },
    )
    # Monday row keeps official Friday NAV 1.8400
    assert float(res_wed.iloc[0]["causal_unit_nav"]) == pytest.approx(1.8400, abs=1e-4)
    assert res_wed.iloc[0]["causal_ref_nav_date"] == pd.Timestamp("2026-12-18")
    # Wednesday 16:50 row adopts fresh post-close IOPV 1.8680!
    assert float(res_wed.iloc[2]["causal_unit_nav"]) == pytest.approx(1.8680, abs=1e-4)
    assert res_wed.iloc[2]["causal_ref_nav_date"] == pd.Timestamp("2026-12-23")

    # --- 4) Minor 4: stage6/engine.py narrows ETF ffill strictly to ("raw_close", "adj_close") ---
    import cn_limit_lab.stage6.engine as s6_mod
    import cn_data_hub.v2.etf_nav_5m as etf_5m_mod

    s6_src = Path(s6_mod.__file__).read_text(encoding="utf-8")
    assert 'for attr in ("raw_close", "adj_close"):' in s6_src
    assert 'for attr in ("raw_open", "raw_close", "adj_open", "adj_close", "amount_yuan"):' not in s6_src

    etf_5m_src = Path(etf_5m_mod.__file__).read_text(encoding="utf-8")
    assert "max_pages=50, page_size=100" in etf_5m_src
    assert "max_pages=3, page_size=50" not in etf_5m_src


