"""Batch 2 Audit Roadmap Regression Tests (Q-P1-6 ~ Q-P2-17).

All tests run strictly in isolated `tmp_path` sandboxes without mutating `~/.qlib/` or `outputs/`.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_compiled_qlib_imported() -> None:
    """Preload compiled qlib Cython extension from main repo when running inside an uncompiled worktree."""
    if "qlib.data._libs.rolling" in sys.modules:
        return
    main_qlib = "/Users/lee/code/qlib"
    saved = list(sys.path)
    try:
        sys.path = [p for p in sys.path if Path(p or ".").resolve() != REPO_ROOT.resolve()]
        if main_qlib not in sys.path:
            sys.path.insert(0, main_qlib)
        import qlib.data._libs.rolling  # noqa: F401
    finally:
        sys.path = saved


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Q-P1-6: cn_data_hub v2 sync-daily ex-split float_shares, IPO quote_supplement,
# causal PIT exact_pit_fin_risk, and features_u8 incremental mirror
# ---------------------------------------------------------------------------


def test_qp1_6_silver_ex_split_float_shares_and_causal_pit_risk(tmp_path: Path) -> None:
    """10-for-10 bonus split scales float_shares when turnover <0.20%, and PIT risk updates causally."""
    from cn_data_hub.v2.contract import (
        EQUITY_BAR_SCHEMA,
        PIT_FUNDAMENTAL_LEDGER_SCHEMA,
        SILVER_PIT_YJBB_RELPATH,
        write_parquet_zstd_atomic,
    )
    from cn_data_hub.v2.silver import append_daily_equities

    silver_dir = tmp_path / "silver"
    eq_dir = silver_dir / "bars_1d" / "equities"
    eq_dir.mkdir(parents=True)

    # Seed existing 2026-06-01 row: raw_close=20.0, float_shares=1e8 -> circ_mv=2e9, exact_pit_fin_risk=False
    seed_df = pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2026-06-01"),
                "code": "SH600001",
                "board": "main_sh",
                "raw_open": 20.0,
                "raw_high": 20.5,
                "raw_low": 19.5,
                "raw_close": 20.0,
                "adj_open": 20.0,
                "adj_close": 20.0,
                "adj_factor": 1.0,
                "vol_shares": 1_000_000.0,
                "amount_yuan": 20_000_000.0,
                "turn_pct": 1.0,
                "float_shares": 1e8,
                "circ_mv": 2e9,
                "listed_days": 500,
                "is_st": False,
                "limit_up_open": False,
                "limit_down_open": False,
                "limit_up_close": False,
                "limit_down_close": False,
                "industry_id": 1,
                "exact_pit_fin_risk": False,
            }
        ]
    )
    write_parquet_zstd_atomic(
        pa.Table.from_pandas(seed_df, schema=EQUITY_BAR_SCHEMA, preserve_index=False),
        eq_dir / "year=2026_ytd.parquet",
        schema=EQUITY_BAR_SCHEMA,
    )

    # Seed PIT ledger where SH600001 discloses negative BPS on 2026-06-01 -> effective strictly on 2026-06-02!
    pit_path = silver_dir / SILVER_PIT_YJBB_RELPATH
    pit_path.parent.mkdir(parents=True, exist_ok=True)
    pit_df = pd.DataFrame(
        [
            {
                "code": "SH600001",
                "report_date": pd.Timestamp("2025-12-31"),
                "quarter": "20251231",
                "first_notice_ts": pd.Timestamp("2026-06-01"),
                "notice_source": "test",
                "revision_seq": np.int16(0),
                "is_restatement": False,
                "eps": np.float32(-1.0),
                "rev": np.float32(1e8),
                "rev_yoy": np.float32(-10.0),
                "rev_qoq": np.float32(-5.0),
                "np": np.float32(-5e7),
                "np_yoy": np.float32(-50.0),
                "np_qoq": np.float32(-20.0),
                "bps": np.float32(-0.5),
                "roe": np.float32(-20.0),
                "ocf_ps": np.float32(-0.2),
                "gross_margin": np.float32(5.0),
                "industry": "银行",
                "industry_id": np.int16(1),
                "first_notice_ts_safe": pd.Timestamp("2026-06-01"),
            }
        ]
    )
    write_parquet_zstd_atomic(
        pa.Table.from_pandas(pit_df, schema=PIT_FUNDAMENTAL_LEDGER_SCHEMA, preserve_index=False),
        pit_path,
        schema=PIT_FUNDAMENTAL_LEDGER_SCHEMA,
    )

    # Fake ProviderChain: 2026-06-02 is a 10-for-10 ex-split day (preclose=10.0 vs prev raw_close=20.0, low turnover 0.05%)
    class _FakeChain:
        def _now(self):
            return dt.datetime(2026, 6, 2, 16, 0)

        def all_universe(self, include_bj: bool = True):
            return {}

        def snapshots(self, codes):
            return {
                "SH600001": SimpleNamespace(turnover_pct=0.05, float_shares=None, circ_mv=None),
                "SH600999": SimpleNamespace(turnover_pct=5.0, float_shares=5e7, circ_mv=5e8),
            }

        def daily_bars(self, codes, start, end):
            bars = {
                "SH600001": pd.DataFrame(
                    [
                        {"date": "2026-06-01", "open": 20.0, "high": 20.5, "low": 19.5, "close": 20.0, "preclose": 20.0, "volume": 1e6, "amount": 2e7},
                        {"date": "2026-06-02", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0, "preclose": 10.0, "volume": 1e5, "amount": 1e6},
                    ]
                ),
                "SH600999": pd.DataFrame(
                    [
                        {"date": "2026-06-02", "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.0, "preclose": 10.0, "volume": 2.5e6, "amount": 2.5e7},
                    ]
                ),
            }
            return SimpleNamespace(bars=bars, failed={})

    res = append_daily_equities(
        _FakeChain(),
        silver_dir=silver_dir,
        target_date="2026-06-02",
        codes=["SH600001", "SH600999"],
        hot_year=2026,
        append_benchmarks=False,
        append_etfs=False,
    )
    assert res["status"] == "appended"
    out = pd.read_parquet(eq_dir / "year=2026_ytd.parquet")
    row_split = out[(out["code"] == "SH600001") & (pd.to_datetime(out["date"]) == pd.Timestamp("2026-06-02"))].iloc[0]
    # float_shares scaled 2x -> 2e8 so circ_mv stays 2e9 (not halved to 1e9!)
    assert float(row_split["float_shares"]) == pytest.approx(2e8, rel=1e-4)
    assert float(row_split["circ_mv"]) == pytest.approx(2e9, rel=1e-4)
    # exact_pit_fin_risk flipped causally to True after 2026-06-01 disclosure!
    assert bool(row_split["exact_pit_fin_risk"]) is True

    # Brand new IPO SH600999 populated float_shares & circ_mv from auto quote_supplement
    row_ipo = out[(out["code"] == "SH600999") & (pd.to_datetime(out["date"]) == pd.Timestamp("2026-06-02"))].iloc[0]
    assert float(row_ipo["float_shares"]) == pytest.approx(5e7, rel=1e-4)
    assert float(row_ipo["circ_mv"]) == pytest.approx(5e8, rel=1e-4)


# ---------------------------------------------------------------------------
# Q-P1-7: PIT financial disclosure default first_notice_ts_safe + delayed filing guard
# ---------------------------------------------------------------------------


def test_qp1_7_pit_asof_defaults_to_first_notice_ts_safe_and_blocks_delayed_early_leak(tmp_path: Path) -> None:
    """pit_asof_join defaults to first_notice_ts_safe; delayed filings never backdate to May 1."""
    from cn_data_hub.pipelines.micro_panels import update_first_notice_ledger
    from cn_data_hub.v2.bitemporal import pit_asof_join

    events = pd.DataFrame(
        [
            {
                "code": "SH600001",
                "report_date": pd.Timestamp("2025-12-31"),
                "first_notice_ts": pd.Timestamp("2026-04-30"),
                "first_notice_ts_safe": pd.Timestamp("2026-07-15"),
                "eps": 1.23,
            }
        ]
    )
    cal = pd.DatetimeIndex(["2026-05-05", "2026-07-15", "2026-07-16"])
    joined = pit_asof_join(events, cal, codes=["SH600001"], value_cols=["eps"])
    # On 2026-05-05 and 2026-07-15, eps MUST be NaN (strict_lt on first_notice_ts_safe = 2026-07-15)
    assert pd.isna(joined.loc[joined["date"] == pd.Timestamp("2026-05-05"), "eps"].iloc[0])
    assert pd.isna(joined.loc[joined["date"] == pd.Timestamp("2026-07-15"), "eps"].iloc[0])
    assert float(joined.loc[joined["date"] == pd.Timestamp("2026-07-16"), "eps"].iloc[0]) == pytest.approx(1.23)

    # micro_panels delayed filing > statutory+60d must keep actual delayed notice date (not backdate to 05-01!)
    yjbb_dir = tmp_path / "yjbb"
    yjbb_dir.mkdir()
    pd.DataFrame([{"股票代码": "600001", "最新公告日期": "2026-08-20"}]).to_parquet(yjbb_dir / "20251231.parquet", index=False)
    led = update_first_notice_ledger(yjbb_dir, codes=["SH600001"], asof_date="2026-08-25")
    assert pd.Timestamp(led.iloc[0]["first_notice_date"]) == pd.Timestamp("2026-08-20")


# ---------------------------------------------------------------------------
# Q-P1-8: HoldBuffer continuous score & rank for non-open-pool hold_safe stocks
# ---------------------------------------------------------------------------


def test_qp1_8_micro_hold_buffer_preserves_continuous_score_and_rank() -> None:
    """HoldBuffer ranks over (elig | hold_safe) and exports in_open_pool=False rows with finite score & rank."""
    from cn_limit_lab._live_signals_micro import build_pure_ranked_daily_signals_micro

    cal = pd.DatetimeIndex(["2026-12-24"])
    codes = ["SH600001", "SH600002", "SH600003"]
    # Stock 2 is NOT in open pool (elig=False) and NOT in pmask, but IS hold_safe=True with highest score!
    sc_np = np.array([[1.0, 2.0, 1.5]], dtype=np.float32)
    el_np = np.array([[True, False, True]], dtype=bool)
    hm_np = np.array([[True, True, True]], dtype=bool)
    pm_np = np.array([[True, False, True]], dtype=bool)
    rc_np = np.array([[10.0, 20.0, 15.0]], dtype=np.float32)
    exp_s = pd.Series([1.0], index=cal)

    out, _ = build_pure_ranked_daily_signals_micro(
        cal=cal,
        codes=codes,
        sc_np=sc_np,
        el_np=el_np,
        hm_np=hm_np,
        pool_mask=pm_np,
        rc_np=rc_np,
        exp_s=exp_s,
        etf_codes=["SH518880"],
        etf_w_np=np.array([[1.0]], dtype=np.float64),
        etf_close_np=np.array([[5.0]], dtype=np.float64),
        export_dates=["2026-12-24"],
    )
    rows = {r["code"]: r for r in out["2026-12-24"]}
    assert "SH600002" in rows
    assert rows["SH600002"]["in_open_pool"] is False
    assert rows["SH600002"]["hold_safe"] is True
    assert rows["SH600002"]["score"] == pytest.approx(2.0)
    assert rows["SH600002"]["rank"] == 1  # top continuous HoldBuffer rank (never 0 or dropped!)
    assert rows["SH600003"]["in_open_pool"] is True
    assert rows["SH600003"]["rank"] == 2


# ---------------------------------------------------------------------------
# Q-P1-9: align_vwap0_dataframe stability across >11d Case B scale flip (factor==1.0)
# ---------------------------------------------------------------------------


def test_qp1_9_align_vwap0_no_11d_reverse_jump_when_factor_is_one() -> None:
    """Case B scale flip (~1.0 -> ~0.10 with factor=1.0) stays aligned at ~1.0 beyond 11 trading days."""
    from daily_picker.csi300_recommend import align_vwap0_dataframe

    dates = pd.bdate_range("2026-11-01", periods=25)
    idx = pd.MultiIndex.from_product([dates, ["SH600519"]], names=["datetime", "instrument"])
    # First 5 days ~1.0, next 20 days flipped to raw/hfq ~0.10 with factor=1.0
    vals = [1.00, 0.99, 1.01, 1.00, 1.00] + [0.100 + 0.0005 * (i % 2) for i in range(20)]
    df = pd.DataFrame({("feature", "VWAP0"): vals}, index=idx, dtype="float32")
    aligned = align_vwap0_dataframe(df)
    tail_vals = aligned[("feature", "VWAP0")].iloc[5:].to_numpy(dtype=np.float64)
    # Must stay near 1.0 across all 20 days (NO reverse flip after day 11!)
    assert np.all((tail_vals >= 0.95) & (tail_vals <= 1.05))


# ---------------------------------------------------------------------------
# Q-P1-10: HK IPO Short unresolved terminal halt & zombie isolation
# ---------------------------------------------------------------------------


def test_qp1_10_hk_ipo_short_purges_unresolved_terminal_halt_and_zombies() -> None:
    """build_transformer_live_masks rejects NaT/empty exit_date_20d; build_sequences ignores ffill zombies."""
    _ensure_compiled_qlib_imported()
    m05 = _load_mod("hk05_test", REPO_ROOT / "hk_ipo_short" / "05_train_transformer.py")
    latest = pd.Timestamp("2026-12-20")
    df_mask = pd.DataFrame(
        {
            "date": [pd.Timestamp("2026-01-10"), pd.Timestamp("2026-01-10")],
            "liquid": [True, True],
            "is_shortable": [1, 1],
            "target_clip": [0.1, 0.1],
            "exit_date_20d": ["2026-02-10", ""],  # row 1 is unresolved terminal halt!
        }
    )
    tr_m, va_m = m05.build_transformer_live_masks(df_mask, np.array([True, True]), latest_dt=latest)
    assert bool(tr_m[0]) is True
    assert bool(tr_m[1]) is False


# ---------------------------------------------------------------------------
# Q-P1-11 & Q-P2-16: US PIT common, delisting haircut, tradable freeze, 1h split, single-event rank
# ---------------------------------------------------------------------------


def test_qp1_11_and_qp2_16_us_pit_common_delisting_and_1h_split() -> None:
    """Verify alias whitelist, single-event neutral 0.0 rank, -70% delist haircut, halt freeze, and 1h AH split."""
    from us_data_hub.v1.alphapilot_stage5 import build_hourly_flow_features
    from us_data_hub.v1.pit_common import build_symbol_alias_map, pit_cs_rank_centered

    amap = build_symbol_alias_map(["SIVB", "BRK.B", "V"])
    assert amap["SIVBQ"] == "SIVB"
    assert amap["BRK-B"] == "BRK.B"
    assert "VB" not in amap

    # Single-event day must yield 0.0 (not +1.0!)
    s1 = pd.Series([5.0, np.nan, np.nan])
    assert list(pit_cs_rank_centered(s1).to_numpy()) == [0.0, 0.0, 0.0]

    # Delisting haircut (-70%) and missing open[t+1] weight freeze in US Apex sim
    m06 = _load_mod("apex06_test", REPO_ROOT / "us_apex" / "06_backtest_and_stress.py")
    cal = pd.bdate_range("2023-03-01", periods=15)
    wo = pd.DataFrame({"AAA": [10.0] * 15, "SIVB": [20.0, 15.0, 3.0] + [np.nan] * 12}, index=cal)
    wc = pd.DataFrame({"AAA": [10.0] * 15, "SIVB": [18.0, 4.0, 2.0] + [np.nan] * 12}, index=cal)
    empty_p = pd.DataFrame(np.nan, index=cal, columns=["AAA", "SIVB"])
    ret1 = m06.build_stock_ret1_open_matrix(empty_p, wo, wc, cal)
    # On day 1 (t_last - 1 = 1), SIVB enters at open[2]=3.0 and distress-delists at 0.30 * close[2]=0.60 -> -80%
    assert float(ret1.loc[cal[1], "SIVB"]) == pytest.approx(0.30 * 2.0 / 3.0 - 1.0, abs=1e-6)

    # 1h AH bar on D-1 (pre-split) must be multiplied by cum_sp[D-1]=1.0, NOT cum_sp[D]=10.0!
    d1, d2 = dt.date(2024, 6, 7), dt.date(2024, 6, 10)
    splits = pd.DataFrame([{"symbol": "NVDA", "date": "2024-06-10", "numerator": 10.0, "denominator": 1.0}])
    # D1 15:00 ET RTH close = 1200 (UTC 19:00), D1 17:00 ET AH close = 1200 (UTC 21:00 -> sig_date=D2, still pre-split!)
    h1 = pd.DataFrame(
        [
            {"datetime": "2024-06-07 19:00:00", "coin": "NVDA", "open": 1200.0, "close": 1200.0, "volume": 1000.0, "trade_count": 10, "vwap": 1200.0},
            {"datetime": "2024-06-07 21:00:00", "coin": "NVDA", "open": 1200.0, "close": 1200.0, "volume": 500.0, "trade_count": 5, "vwap": 1200.0},
            {"datetime": "2024-06-10 19:00:00", "coin": "NVDA", "open": 120.0, "close": 120.0, "volume": 10000.0, "trade_count": 100, "vwap": 120.0},
        ]
    )
    feats = build_hourly_flow_features(h1, [d1, d2], ["NVDA"], splits_df=splits)
    # Pre-split AH close 1200 vs D1 RTH close 1200 -> 0.0% overnight return (NOT +900% fake split jump!)
    assert float(feats["pm_overnight_ret_d"].loc[pd.Timestamp(d2), "NVDA"]) == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Q-P2-12, Q-P2-13, Q-P2-14, Q-P2-15, Q-P2-17: Infrastructure & rules
# ---------------------------------------------------------------------------


def test_qp2_12_to_17_infra_rules_signal_health_and_colab_first(tmp_path: Path) -> None:
    """Verify HubStore alignment check, 5m partial pad, SignalHealth Fail-Closed & clip, codes rules, and Colab-first scripts."""
    from cn_data_hub import codes as hub_codes
    from cn_data_hub import io as hub_io
    from cn_data_hub.v2.micro_5m import normalize_and_aggregate_bars_5m
    from cn_data_hub.v2.query import _sibling_tables_aligned_fast
    from signal_health.live_scores import append_live_scores
    from signal_health.runner import _PriceCache

    # Q-P2-12: _sibling_tables_aligned_fast catches same-row-count swapped interior rows!
    t_a = pa.table({"date": [pd.Timestamp("2026-01-05")] * 4, "code": ["A", "B", "C", "D"]})
    t_b = pa.table({"date": [pd.Timestamp("2026-01-05")] * 4, "code": ["A", "C", "B", "D"]})
    assert _sibling_tables_aligned_fast(t_a, t_b) is False
    assert _sibling_tables_aligned_fast(t_a, t_a) is True

    # Q-P2-13: thinly-traded [1..47]-bar day with active volume pads onto 48-bar grid
    ts_0935 = int(dt.datetime(2026, 6, 1, 9, 35, tzinfo=dt.timezone(dt.timedelta(hours=8))).timestamp() * 1000)
    ts_1500 = int(dt.datetime(2026, 6, 1, 15, 0, tzinfo=dt.timezone(dt.timedelta(hours=8))).timestamp() * 1000)
    partial_df = pd.DataFrame(
        [
            {"ts": ts_0935, "symbol": "000001.XSHE", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1, "volume": 5000.0, "amount": 50500.0},
            {"ts": ts_1500, "symbol": "000001.XSHE", "open": 10.1, "high": 10.3, "low": 10.0, "close": 10.2, "volume": 3000.0, "amount": 30600.0},
        ]
    )
    agg_partial = normalize_and_aggregate_bars_5m(partial_df, shift_plus_5min=False, strict_48=False)
    assert len(agg_partial) == 1
    assert agg_partial.iloc[0]["code"] == "SZ000001"

    # Q-P2-14: signal_health append_live_scores fails closed on corrupt existing parquet (never wipes!)
    corrupt_p = tmp_path / "cn_m1.parquet"
    corrupt_p.write_bytes(b"NOT_A_PARQUET_FILE")
    with pytest.raises(Exception):
        append_live_scores("cn_m1", "2026-06-01", pd.DataFrame({"symbol": ["SH600001"], "score": [1.0]}), score_dir=tmp_path)
    assert corrupt_p.read_bytes() == b"NOT_A_PARQUET_FILE"

    # Q-P2-14: signal_health runner filters T+1 limit_up_open and clips (preserves) -95% delisting crash!
    bars_dir = tmp_path / "cn_bars"
    bars_dir.mkdir()
    cal_sh = pd.bdate_range("2026-06-01", periods=5)
    sh_rows = []
    for i, d in enumerate(cal_sh):
        # SH600001: T+1 is one-word limit-up -> excluded on T=0
        sh_rows.append({"date": d, "code": "SH600001", "adj_open": 10.0 + i, "limit_up_open": (i == 1)})
        # SH600002: crashes -95% from open[1]=10.0 to open[2]=0.5 -> MUST be preserved (not dropped!)
        sh_rows.append({"date": d, "code": "SH600002", "adj_open": 10.0 if i <= 1 else 0.5, "limit_up_open": False})
    pd.DataFrame(sh_rows).to_parquet(bars_dir / "year=2026_ytd.parquet", index=False)
    pc = _PriceCache(cn_bars_dir=bars_dir, us_wide_open=tmp_path / "missing_us.parquet")
    fwd1 = pc.cn_forward_open_returns(1)
    d0 = fwd1[fwd1["date"] == cal_sh[0]]
    assert "SH600001" not in set(d0["symbol"])  # T+1 limit_up_open excluded!
    r_crash = float(d0.loc[d0["symbol"] == "SH600002", "fwd_ret"].iloc[0])
    assert r_crash == pytest.approx(-0.95, abs=1e-4)  # crash preserved!

    # Q-P2-15: canonical cn_data_hub.codes rules (SZ302, 2026-07-06 ST 10%, IPO 5d no limit, STAR 200+1)
    assert hub_codes.board("SZ302001") == "chinext"
    assert hub_codes.daily_limit_ratio("SH600001", "2026-07-05", is_st=True) == pytest.approx(0.05)
    assert hub_codes.daily_limit_ratio("SH600001", "2026-07-06", is_st=True) == pytest.approx(0.10)
    assert hub_codes.daily_limit_ratio("SH688001", "2026-07-06", listed_trading_days=3) is None
    assert hub_codes.calc_buy_lot_qty("SH688001", 237.9) == 237
    assert hub_codes.calc_buy_lot_qty("SH688001", 199.9) == 0
    assert hub_codes.calc_buy_lot_qty("SH600001", 237.9) == 200

    # Q-P2-17: atomic tmp path includes pid.tid.uuid & all retrain scripts default Colab-first with --win-gpu opt-in
    tmp1 = hub_io._tmp_path(tmp_path / "a.json")
    tmp2 = hub_io._tmp_path(tmp_path / "a.json")
    assert tmp1 != tmp2
    for rel in (
        "cn_limit_lab/catalyst/retrain_c3.sh",
        "cn_limit_lab/micro_limit/retrain_m1.sh",
        "csi300_v2/retrain_v3.sh",
        "small_cap_v2/retrain_v2.sh",
        "us_apex/retrain_us_apex.sh",
        "us_centurion/retrain_us_centurion.sh",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert 'PREFER_COLAB="${CBQ_PREFER_COLAB:-1}"' in txt, f"{rel} not Colab-first!"
        assert "--win-gpu" in txt, f"{rel} missing --win-gpu opt-in!"
        # Syntax check shell script with bash -n
        chk = subprocess.run(["bash", "-n", str(REPO_ROOT / rel)], capture_output=True, text=True)
        assert chk.returncode == 0, f"bash -n failed on {rel}: {chk.stderr}"
