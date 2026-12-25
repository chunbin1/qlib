"""Comprehensive offline tests for Phase 2 ``micro_panels`` pipeline & ``ProviderChain.all_universe()``."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cn_data_hub.calendar import CN_TZ
from cn_data_hub.chain import ProviderChain
from cn_data_hub.pipelines.micro_panels import (
    BENCHMARKS,
    EXEC_AUX_DTYPES,
    FIRST_NOTICE_LEDGER_FILENAME,
    PANEL_DTYPES,
    is_yjbb_filing_window,
    shadow_verify_micro_panels,
    update_first_notice_ledger,
    update_micro_panels,
    write_parquet_atomic,
)
from cn_data_hub.providers.base import Capability, ProviderError
from cn_data_hub.providers.fake import FakeProvider, make_raw_bars
from cn_data_hub.schema import InstrumentInfo, Snapshot

STOCKS = ["SH600001", "SZ000001", "SZ300001", "SH688001"]
HIST_DATES = [
    "2026-04-13",
    "2026-04-14",
    "2026-04-15",
    "2026-04-16",
    "2026-04-17",
    "2026-04-20",
]
NEW_DATES = ["2026-04-21", "2026-04-22", "2026-04-23"]
ALL_DATES = HIST_DATES + NEW_DATES


def _seed_store(
    tmp_path: Path,
    *,
    dates: list[str] = HIST_DATES,
    stocks: list[str] = STOCKS,
    base_prices: dict[str, float] | None = None,
    with_v2: bool = True,
) -> tuple[Path, Path | None]:
    """Create a synthetic small_cap_cache + small_cap_v2_cache store on disk."""
    cdir = tmp_path / "small_cap_cache"
    pdir = cdir / "panels"
    pdir.mkdir(parents=True, exist_ok=True)
    cal = pd.DatetimeIndex(pd.to_datetime(dates))
    n_d, n_c = len(cal), len(stocks)
    prices = base_prices or {"SH600001": 10.0, "SZ000001": 12.0, "SZ300001": 20.0, "SH688001": 50.0}

    rc = np.zeros((n_d, n_c), dtype=np.float32)
    ro = np.zeros((n_d, n_c), dtype=np.float32)
    rh = np.zeros((n_d, n_c), dtype=np.float32)
    rl = np.zeros((n_d, n_c), dtype=np.float32)
    ac = np.zeros((n_d, n_c), dtype=np.float32)
    vs = np.full((n_d, n_c), 1_000_000.0, dtype=np.float32)
    tp = np.full((n_d, n_c), 2.0, dtype=np.float32)
    fs = np.full((n_d, n_c), 50_000_000.0, dtype=np.float32)
    for j, c in enumerate(stocks):
        p0 = prices[c]
        series = np.array([p0 * (1.0 + 0.01 * i) for i in range(n_d)], dtype=np.float32)
        rc[:, j] = series
        ro[:, j] = series
        rh[:, j] = series * np.float32(1.01)
        rl[:, j] = series * np.float32(0.99)
        ac[:, j] = series * np.float32(2.0)  # adj_factor = 2.0 historically

    amt = (rc * vs).astype(np.float32)
    cmv = (rc * fs).astype(np.float32)

    raw_panels: dict[str, pd.DataFrame] = {
        "raw_open": pd.DataFrame(ro, index=cal, columns=stocks, dtype="float32"),
        "raw_close": pd.DataFrame(rc, index=cal, columns=stocks, dtype="float32"),
        "raw_high": pd.DataFrame(rh, index=cal, columns=stocks, dtype="float32"),
        "raw_low": pd.DataFrame(rl, index=cal, columns=stocks, dtype="float32"),
        "adj_close": pd.DataFrame(ac, index=cal, columns=stocks, dtype="float32"),
        "vol_shares": pd.DataFrame(vs, index=cal, columns=stocks, dtype="float32"),
        "turn_pct": pd.DataFrame(tp, index=cal, columns=stocks, dtype="float32"),
        "amount_yuan": pd.DataFrame(amt, index=cal, columns=stocks, dtype="float32"),
        "float_shares": pd.DataFrame(fs, index=cal, columns=stocks, dtype="float32"),
        "circ_mv": pd.DataFrame(cmv, index=cal, columns=stocks, dtype="float32"),
        "is_st": pd.DataFrame(False, index=cal, columns=stocks, dtype=bool),
        "limit_up": pd.DataFrame(False, index=cal, columns=stocks, dtype=bool),
        "limit_down": pd.DataFrame(False, index=cal, columns=stocks, dtype=bool),
        "listed_days": pd.DataFrame(
            np.tile((1500 + np.arange(n_d, dtype=np.int32))[:, None], (1, n_c)),
            index=cal,
            columns=stocks,
            dtype="int32",
        ),
        "pit_bps": pd.DataFrame(5.0, index=cal, columns=stocks, dtype="float32"),
        "pit_roe": pd.DataFrame(10.0, index=cal, columns=stocks, dtype="float32"),
        "pit_ann_rev": pd.DataFrame(5e8, index=cal, columns=stocks, dtype="float32"),
        "pit_ann_np": pd.DataFrame(5e7, index=cal, columns=stocks, dtype="float32"),
        "pit_fin_risk": pd.DataFrame(False, index=cal, columns=stocks, dtype=bool),
        "pit_has_fin": pd.DataFrame(True, index=cal, columns=stocks, dtype=bool),
    }
    for name, df in raw_panels.items():
        df.columns.name = "code" if name in ("raw_open", "raw_close", "raw_high", "raw_low", "vol_shares", "turn_pct", "amount_yuan", "float_shares", "circ_mv", "limit_up", "limit_down") else ("instrument" if name == "adj_close" else None)
        write_parquet_atomic(df.astype(PANEL_DTYPES[name]), pdir / f"{name}.parquet", index=True)

    # Seed benchmarks.parquet
    b_rows = []
    for bc in BENCHMARKS:
        for i, d in enumerate(dates):
            px = 4000.0 + i * 10.0
            b_rows.append(
                {
                    "date": d,
                    "open": px,
                    "close": px,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "vol_shares": 1e9,
                    "turn_pct": np.nan,
                    "amount_yuan": 1e11,
                    "code": bc,
                }
            )
    write_parquet_atomic(pd.DataFrame(b_rows), cdir / "benchmarks.parquet", index=False)

    v2dir: Path | None = None
    if with_v2:
        v2dir = tmp_path / "small_cap_v2_cache"
        aux_dir = v2dir / "exec_aux_panels"
        aux_dir.mkdir(parents=True, exist_ok=True)
        for name, dtype in EXEC_AUX_DTYPES.items():
            if name == "adj_open":
                df_a = pd.DataFrame(ro * np.float32(2.0), index=cal, columns=stocks, dtype="float32")
            else:
                df_a = pd.DataFrame(False, index=cal, columns=stocks, dtype=bool)
            df_a.index.name = "date"
            df_a.columns.name = None if name == "exact_pit_fin_risk" else "code"
            write_parquet_atomic(df_a.astype(dtype), aux_dir / f"{name}.parquet", index=True)
        ind_df = pd.DataFrame(7, index=cal, columns=stocks, dtype="int16")
        ind_df.index.name = "date"
        write_parquet_atomic(ind_df, aux_dir / "industry_map.parquet", index=True)

    return cdir, v2dir


def _build_bars_for_store(
    cdir: Path,
    new_dates: list[str] = NEW_DATES,
    *,
    overrides: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build consistent FakeProvider raw bars continuing from ``cdir``'s last historical row."""
    rc = pd.read_parquet(cdir / "panels" / "raw_close.parquet")
    last_dt = rc.index[-1].strftime("%Y-%m-%d")
    full_dates = [last_dt] + list(new_dates)

    bars: dict[str, pd.DataFrame] = {}
    for c in rc.columns:
        if overrides and c in overrides:
            bars[c] = overrides[c]
            continue
        p0 = float(rc.iloc[-1][c])
        closes = [p0] + [round(p0 * (1.0 + 0.02 * (i + 1)), 4) for i in range(len(new_dates))]
        bars[c] = make_raw_bars(full_dates, closes, volume=1_200_000.0, prev_close=p0, source="fake")

    for bc in BENCHMARKS:
        closes = [4050.0 + 15.0 * i for i in range(len(full_dates))]
        bars[bc] = make_raw_bars(full_dates, closes, volume=1e9, prev_close=4040.0, source="fake")

    return bars


# ---------------------------------------------------------------------------
# 1. ProviderChain.all_universe() tests
# ---------------------------------------------------------------------------
def test_chain_all_universe_primary_and_bj_filter() -> None:
    uni = {
        "SH600001": InstrumentInfo("SH600001", "浦发", "1999-11-10", False, "main_sh"),
        "SZ000001": InstrumentInfo("SZ000001", "平安", "1991-04-03", False, "main_sz"),
        "SZ300001": InstrumentInfo("SZ300001", "特锐德", "2009-10-30", False, "chinext"),
        "SH688001": InstrumentInfo("SH688001", "华兴源创", "2019-07-22", False, "star"),
        "BJ430047": InstrumentInfo("BJ430047", "诺思兰德", "2020-11-24", False, "bj"),
    }
    p = FakeProvider("hithink", universe=uni)
    chain = ProviderChain([p])

    got = chain.all_universe()
    assert set(got.keys()) == {"SH600001", "SZ000001", "SZ300001", "SH688001"}
    got_with_bj = chain.all_universe(include_bj=True)
    assert "BJ430047" in got_with_bj
    # Backward compatibility: star_universe() still returns STAR only
    assert set(chain.star_universe().keys()) == {"SH688001"}


def test_chain_all_universe_tencent_snapshot_fallback() -> None:
    # Primary fails; secondary only supports SNAPSHOT (like Tencent for board="all")
    p_bad = FakeProvider("hithink", raise_on={"fetch_universe": ProviderError("down")})
    snaps = {
        "SH600001": Snapshot("SH600001", "*ST测试", "2026-04-21", "20260421150000", 10, 10.2, 9.8, 10.1, 10.0, 1e6, 1e7, 1.0, True),
        "SZ300001": Snapshot("SZ300001", "创业板股", "2026-04-21", "20260421150000", 20, 21, 19, 20.5, 20.0, 1e6, 2e7, 2.5, True),
    }
    p_snap = FakeProvider("tencent", snapshots=snaps, capabilities=[Capability.SNAPSHOT])
    chain = ProviderChain([p_bad, p_snap])

    got = chain.all_universe(fallback_codes=["SH600001", "SZ300001"])
    assert set(got.keys()) == {"SH600001", "SZ300001"}
    assert got["SH600001"].is_st is True
    assert got["SZ300001"].is_st is False
    assert "all_universe_snapshot_fallback" in chain.warnings


# ---------------------------------------------------------------------------
# 2. I1 No History Rewrite + Exec Aux Panels + Turnover Fallback
# ---------------------------------------------------------------------------
def test_update_micro_panels_i1_and_exec_aux_and_ffill_fallback(tmp_path: Path) -> None:
    cdir, v2dir = _seed_store(tmp_path)
    assert v2dir is not None

    # Capture exact historical frames before update
    before_panels = {n: pd.read_parquet(cdir / "panels" / f"{n}.parquet") for n in PANEL_DTYPES}
    before_aux = {n: pd.read_parquet(v2dir / "exec_aux_panels" / f"{n}.parquet") for n in EXEC_AUX_DTYPES}
    before_bench = pd.read_parquet(cdir / "benchmarks.parquet")

    bars = _build_bars_for_store(cdir)
    uni = {
        "SH600001": InstrumentInfo("SH600001", "测试主板", "2010-01-01", False, "main_sh"),
        "SZ000001": InstrumentInfo("SZ000001", "*ST深市", "2010-01-01", True, "main_sz"),
        "SZ300001": InstrumentInfo("SZ300001", "测试创业", "2015-01-01", False, "chinext"),
        "SH688001": InstrumentInfo("SH688001", "测试科创", "2020-01-01", False, "star"),
    }
    fp = FakeProvider("hithink", bars=bars, universe=uni)
    chain = ProviderChain([fp], now_fn=lambda: datetime(2026, 4, 23, 17, 0, tzinfo=CN_TZ))

    # Quote supplement provides turn_pct ONLY for SH600001 on 2026-04-23; others must cleanly fallback!
    def fake_quote_supp(codes: list[str]) -> dict[str, dict[str, Any]]:
        return {
            "SH600001": {"name": "测试主板", "date": "2026-04-23", "timestamp": "20260423150000", "turn_pct": 2.4, "circ_mv_yi": 5.5}
        }

    res = update_micro_panels(
        target_date="2026-04-23",
        cache_dir=cdir,
        v2_cache_dir=v2dir,
        chain=chain,
        allow_snapshot_patch=False,
        quote_supplement_fetcher=fake_quote_supp,
        turnover_fetcher=lambda codes, s, e: {},
    )

    assert res["appended_dates"] == NEW_DATES
    assert res["exec_aux_appended_dates"] == NEW_DATES
    assert res["official_end_date"] == "2026-04-23"
    assert res["failed_codes"] == []

    # Verify I1 bit-for-bit preservation of all 20 panels <= 2026-04-20
    for name, old_df in before_panels.items():
        new_df = pd.read_parquet(cdir / "panels" / f"{name}.parquet")
        assert len(new_df) == len(ALL_DATES)
        assert new_df.loc[old_df.index].equals(old_df), f"I1 violation in panels/{name}"
        assert str(new_df.dtypes.iloc[0]) == PANEL_DTYPES[name]

    # Verify I1 bit-for-bit preservation of all 4 exec_aux_panels <= 2026-04-20
    for name, old_df in before_aux.items():
        new_df = pd.read_parquet(v2dir / "exec_aux_panels" / f"{name}.parquet")
        assert len(new_df) == len(ALL_DATES)
        assert new_df.loc[old_df.index].equals(old_df), f"I1 violation in exec_aux_panels/{name}"

    # Verify industry_map stayed row-aligned
    ind_df = pd.read_parquet(v2dir / "exec_aux_panels" / "industry_map.parquet")
    assert len(ind_df) == len(ALL_DATES)
    assert (ind_df.values == 7).all()

    # Verify benchmarks preserved history and appended new dates
    after_bench = pd.read_parquet(cdir / "benchmarks.parquet")
    assert len(after_bench) == len(BENCHMARKS) * len(ALL_DATES)
    assert after_bench[after_bench["date"] <= HIST_DATES[-1]].reset_index(drop=True).equals(
        before_bench.sort_values(["code", "date"]).reset_index(drop=True)
    )

    # Verify float_shares & circ_mv have zero NaNs on new dates (even for stocks missing from quote_supp!)
    fs_new = pd.read_parquet(cdir / "panels" / "float_shares.parquet").loc[pd.to_datetime(NEW_DATES)]
    cmv_new = pd.read_parquet(cdir / "panels" / "circ_mv.parquet").loc[pd.to_datetime(NEW_DATES)]
    assert fs_new.notna().all().all()
    assert cmv_new.notna().all().all()

    # Verify live ST overlay flagged SZ000001 on latest date
    st_df = pd.read_parquet(cdir / "panels" / "is_st.parquet")
    assert bool(st_df.loc[pd.Timestamp("2026-04-23"), "SZ000001"]) is True
    assert bool(st_df.loc[pd.Timestamp("2026-04-23"), "SH600001"]) is False

    # Verify no leftover .tmp. files
    leftover = [p for p in tmp_path.rglob("*") if ".tmp." in p.name]
    assert leftover == []


# ---------------------------------------------------------------------------
# 3. I2 Ex-Dividend / Split Continuity + Open Limit Guard
# ---------------------------------------------------------------------------
def test_ex_dividend_split_i2_continuity_and_no_false_open_limit_down(tmp_path: Path) -> None:
    cdir, v2dir = _seed_store(tmp_path)
    assert v2dir is not None

    rc_hist = pd.read_parquet(cdir / "panels" / "raw_close.parquet")
    ac_hist = pd.read_parquet(cdir / "panels" / "adj_close.parquet")
    p0 = float(rc_hist.iloc[-1]["SH600001"])  # ~10.50
    ac0 = float(ac_hist.iloc[-1]["SH600001"])  # ~21.00

    # Simulate a 10-for-10 stock split on 2026-04-21:
    # preclose = p0 / 2.0 (ex-rights reference price), open = preclose * 1.01, close = preclose * 1.02
    pre_ex = round(p0 / 2.0, 2)
    ex_open = round(pre_ex * 1.01, 2)
    ex_close = round(pre_ex * 1.02, 2)
    split_df = pd.DataFrame(
        [
            {
                "date": "2026-04-20",
                "open": p0,
                "high": p0 * 1.01,
                "low": p0 * 0.99,
                "close": p0,
                "preclose": p0,
                "volume": 1_000_000.0,
                "amount": p0 * 1_000_000.0,
                "pctChg": 0.0,
                "source": "fake",
                "preclose_source": "prev_close",
                "is_final": True,
            },
            {
                "date": "2026-04-21",
                "open": ex_open,
                "high": ex_close * 1.01,
                "low": ex_open * 0.99,
                "close": ex_close,
                "preclose": pre_ex,
                "volume": 2_000_000.0,
                "amount": ex_close * 2_000_000.0,
                "pctChg": (ex_close / pre_ex - 1.0) * 100.0,
                "source": "fake",
                "preclose_source": "corp_action",
                "is_final": True,
            },
        ]
    )

    bars = _build_bars_for_store(cdir, new_dates=["2026-04-21"], overrides={"SH600001": split_df})
    fp = FakeProvider("hithink", bars=bars)
    chain = ProviderChain([fp], now_fn=lambda: datetime(2026, 4, 21, 17, 0, tzinfo=CN_TZ))

    res = update_micro_panels(
        target_date="2026-04-21",
        cache_dir=cdir,
        v2_cache_dir=v2dir,
        chain=chain,
        allow_snapshot_patch=False,
        quote_supplement_fetcher=lambda codes: {},
    )
    assert res["failed_codes"] == []

    ac_after = pd.read_parquet(cdir / "panels" / "adj_close.parquet")
    expected_adj = ac0 * (ex_close / pre_ex)
    actual_adj = float(ac_after.loc[pd.Timestamp("2026-04-21"), "SH600001"])
    assert abs(actual_adj - expected_adj) / expected_adj < 1e-5

    # adj_open should reflect the ~+1% open relative to ac0, NOT -50% limit-down!
    ao_after = pd.read_parquet(v2dir / "exec_aux_panels" / "adj_open.parquet")
    ld_open = pd.read_parquet(v2dir / "exec_aux_panels" / "limit_down_open.parquet")
    actual_ao = float(ao_after.loc[pd.Timestamp("2026-04-21"), "SH600001"])
    assert abs(actual_ao / ac0 - (ex_open / pre_ex)) < 1e-4
    assert bool(ld_open.loc[pd.Timestamp("2026-04-21"), "SH600001"]) is False


# ---------------------------------------------------------------------------
# 4. I3 STAR Volume Unit Guard & I6 Anchor Mismatch Guard
# ---------------------------------------------------------------------------
def test_i3_star_volume_guard_and_i6_anchor_mismatch(tmp_path: Path) -> None:
    cdir, v2dir = _seed_store(tmp_path)
    rc_hist = pd.read_parquet(cdir / "panels" / "raw_close.parquet")
    p_star = float(rc_hist.iloc[-1]["SH688001"])
    p_main = float(rc_hist.iloc[-1]["SH600001"])

    # Corrupt SH688001 with 100x lot/share mismatch (vwap = amount/volume = 100 * close)
    bad_star = make_raw_bars(
        ["2026-04-20", "2026-04-21"],
        [p_star, p_star * 1.01],
        volume=[1_000_000.0, 10_000.0],
        amount=[p_star * 1_000_000.0, p_star * 1.01 * 1_000_000.0],
        prev_close=p_star,
    )
    # Corrupt SH600001 with 5% anchor close mismatch on 2026-04-20 (> 0.2% tolerance)
    bad_anchor = make_raw_bars(
        ["2026-04-20", "2026-04-21"],
        [p_main * 1.05, p_main * 1.06],
        volume=1_000_000.0,
        prev_close=p_main * 1.05,
    )

    bars = _build_bars_for_store(
        cdir,
        new_dates=["2026-04-21"],
        overrides={"SH688001": bad_star, "SH600001": bad_anchor},
    )
    fp = FakeProvider("hithink", bars=bars)
    chain = ProviderChain([fp], now_fn=lambda: datetime(2026, 4, 21, 17, 0, tzinfo=CN_TZ))

    res = update_micro_panels(
        target_date="2026-04-21",
        cache_dir=cdir,
        v2_cache_dir=v2dir,
        chain=chain,
        allow_snapshot_patch=False,
        quote_supplement_fetcher=lambda codes: {},
    )
    assert "SH688001" in res["failed_codes"]
    assert "SH600001" in res["failed_codes"]
    assert res["failed_codes_since"] == {"SH600001": "2026-04-20", "SH688001": "2026-04-20"}
    # P0-Q3 strict I1: global official_end_date advances normally (never locks up or truncates healthy stocks!)
    assert res["official_end_date"] == "2026-04-21"
    # Corrupted bars were NOT written into raw_close
    rc_after = pd.read_parquet(cdir / "panels" / "raw_close.parquet")
    assert pd.isna(rc_after.loc[pd.Timestamp("2026-04-21"), "SH688001"])
    assert pd.isna(rc_after.loc[pd.Timestamp("2026-04-21"), "SH600001"])
    # Healthy stocks were written cleanly on 2026-04-21
    assert pd.notna(rc_after.loc[pd.Timestamp("2026-04-21"), "SZ000001"])
    assert pd.notna(rc_after.loc[pd.Timestamp("2026-04-21"), "SZ300001"])


# ---------------------------------------------------------------------------
# 5. Quarterly Append-Only PIT yjbb First-Notice-Date Ledger & NOTICE_DATE < trade_date
# ---------------------------------------------------------------------------
def test_pit_yjbb_first_notice_ledger_immutability_and_strict_causality(tmp_path: Path) -> None:
    cdir, v2dir = _seed_store(tmp_path)
    assert v2dir is not None
    yjbb_dir = cdir / "yjbb"

    # Initial Q4 2025 filing: SH600001 reports negative BPS (-1.2 -> fin_risk=True) on 2026-04-21!
    q_2025q4_initial = pd.DataFrame(
        [
            {
                "股票代码": "600001",
                "股票简称": "测试主板",
                "每股净资产": -1.2,
                "净资产收益率": -25.0,
                "营业总收入-营业总收入": 2e8,
                "净利润-净利润": -5e7,
                "最新公告日期": "2026-04-21",
            },
            {
                "股票代码": "000001",
                "股票简称": "平安",
                "每股净资产": 12.0,
                "净资产收益率": 11.0,
                "营业总收入-营业总收入": 9e8,
                "净利润-净利润": 1e8,
                "最新公告日期": "2026-04-21",
            },
        ]
    )

    # First ledger update records 2026-04-21 as first_notice_date
    ledger1 = update_first_notice_ledger(
        yjbb_dir,
        STOCKS,
        asof_date="2026-04-21",
        refresh_quarters=["20251231"],
        yjbb_fetcher=lambda q: q_2025q4_initial,
    )
    assert (yjbb_dir / FIRST_NOTICE_LEDGER_FILENAME).is_file()
    row_sh = ledger1[(ledger1["code"] == "SH600001") & (ledger1["quarter"] == "20251231")].iloc[0]
    assert pd.Timestamp(row_sh["first_notice_date"]) == pd.Timestamp("2026-04-21")

    # Simulate EastMoney +1yr comparative overwrite: 最新公告日期 mutated to 2027-04-25!
    q_2025q4_overwritten = q_2025q4_initial.copy()
    q_2025q4_overwritten["最新公告日期"] = "2027-04-25"
    ledger2 = update_first_notice_ledger(
        yjbb_dir,
        STOCKS,
        asof_date="2027-04-26",
        refresh_quarters=["20251231"],
        yjbb_fetcher=lambda q: q_2025q4_overwritten,
    )
    row_sh_after = ledger2[(ledger2["code"] == "SH600001") & (ledger2["quarter"] == "20251231")].iloc[0]
    # IMMUTABLE: first_notice_date MUST stay 2026-04-21!
    assert pd.Timestamp(row_sh_after["first_notice_date"]) == pd.Timestamp("2026-04-21")

    # Now run update_micro_panels across [2026-04-21, 2026-04-22, 2026-04-23]:
    # Strict PIT rule (NOTICE_DATE < trade_date):
    #   - On 2026-04-21 (same day as notice_date): NOT YET effective -> pit_fin_risk == False!
    #   - On 2026-04-22 & 2026-04-23 (> notice_date): EFFECTIVE -> pit_fin_risk == True & exact_pit_fin_risk == True!
    bars = _build_bars_for_store(cdir, new_dates=NEW_DATES)
    fp = FakeProvider("hithink", bars=bars)
    chain = ProviderChain([fp], now_fn=lambda: datetime(2026, 4, 23, 17, 0, tzinfo=CN_TZ))

    res = update_micro_panels(
        target_date="2026-04-23",
        cache_dir=cdir,
        v2_cache_dir=v2dir,
        chain=chain,
        allow_snapshot_patch=False,
        quote_supplement_fetcher=lambda codes: {},
        turnover_fetcher=lambda codes, s, e: {},
    )
    assert res["failed_codes"] == []

    p_risk = pd.read_parquet(cdir / "panels" / "pit_fin_risk.parquet")
    e_risk = pd.read_parquet(v2dir / "exec_aux_panels" / "exact_pit_fin_risk.parquet")
    p_bps = pd.read_parquet(cdir / "panels" / "pit_bps.parquet")

    # Same-day 2026-04-21 MUST still be False (zero same-day leakage!)
    assert bool(p_risk.loc[pd.Timestamp("2026-04-21"), "SH600001"]) is False
    assert bool(e_risk.loc[pd.Timestamp("2026-04-21"), "SH600001"]) is False
    assert float(p_bps.loc[pd.Timestamp("2026-04-21"), "SH600001"]) == pytest.approx(5.0)

    # Next trading day 2026-04-22 & 2026-04-23 MUST reflect the new filing!
    assert bool(p_risk.loc[pd.Timestamp("2026-04-22"), "SH600001"]) is True
    assert bool(e_risk.loc[pd.Timestamp("2026-04-22"), "SH600001"]) is True
    assert float(p_bps.loc[pd.Timestamp("2026-04-22"), "SH600001"]) == pytest.approx(-1.2, abs=1e-4)
    assert bool(e_risk.loc[pd.Timestamp("2026-04-23"), "SZ000001"]) is False

    # Filing window helper sanity check
    assert is_yjbb_filing_window("2026-04-21") is True
    assert is_yjbb_filing_window("2026-08-25") is True
    assert is_yjbb_filing_window("2026-10-28") is True
    assert is_yjbb_filing_window("2026-06-15") is False


# ---------------------------------------------------------------------------
# 6. Provisional Snapshot Patch & Clean Official Overwrite (incl. exec_aux_panels)
# ---------------------------------------------------------------------------
def test_snapshot_patch_and_official_overwrite(tmp_path: Path) -> None:
    cdir, v2dir = _seed_store(tmp_path)
    assert v2dir is not None
    rc_hist = pd.read_parquet(cdir / "panels" / "raw_close.parquet")

    # Step 1: 15:15 post-close snapshot available for 2026-04-21 (with distinct open = p0 * 1.04),
    # official bars only up to 2026-04-20.
    hist_bars = _build_bars_for_store(cdir, new_dates=[])
    snaps = {}
    for c in STOCKS:
        p0 = float(rc_hist.iloc[-1][c])
        snaps[c] = Snapshot(
            c, "正常股", "2026-04-21", "20260421150500",
            p0 * 1.04, p0 * 1.05, p0 * 0.99, p0 * 1.02, p0,
            1e6, p0 * 1.02 * 1e6, 2.0, True,
        )
    for bc in BENCHMARKS:
        snaps[bc] = Snapshot(bc, bc, "2026-04-21", "20260421150500", 4050, 4080, 4040, 4070, 4050, 1e9, 1e11, 0.5, True)

    fp1 = FakeProvider("tencent", bars=hist_bars, snapshots=snaps)
    chain1 = ProviderChain([fp1], now_fn=lambda: datetime(2026, 4, 21, 15, 15, tzinfo=CN_TZ))

    res1 = update_micro_panels(
        target_date="2026-04-21",
        cache_dir=cdir,
        v2_cache_dir=v2dir,
        chain=chain1,
        allow_snapshot_patch=True,
        quote_supplement_fetcher=lambda codes: {},
    )
    assert res1["snapshot_patched"] is True
    assert res1["patched_dates"] == ["2026-04-21"]
    assert res1["official_end_date"] == "2026-04-20"
    assert res1["final_end_date"] == "2026-04-21"
    assert res1["latest_date"] == "2026-04-21"

    ao_after_snap = float(
        pd.read_parquet(v2dir / "exec_aux_panels" / "adj_open.parquet").loc[pd.Timestamp("2026-04-21"), "SH600001"]
    )
    p0_sh = float(rc_hist.iloc[-1]["SH600001"])
    # Provisional snapshot open was p0 * 1.04 (adj_factor = 2.0 -> adj_open = p0 * 1.04 * 2.0)
    assert abs(ao_after_snap - p0_sh * 1.04 * 2.0) / (p0_sh * 1.04 * 2.0) < 1e-4

    # Step 2: Official bars arrive for 2026-04-21 (open = p0_sh, NOT p0_sh * 1.04) ->
    # MUST cleanly overwrite BOTH small_cap_cache/panels AND exec_aux_panels!
    off_bars = _build_bars_for_store(cdir, new_dates=["2026-04-21"])
    fp2 = FakeProvider("hithink", bars=off_bars)
    chain2 = ProviderChain([fp2], now_fn=lambda: datetime(2026, 4, 21, 17, 0, tzinfo=CN_TZ))

    res2 = update_micro_panels(
        target_date="2026-04-21",
        cache_dir=cdir,
        v2_cache_dir=v2dir,
        chain=chain2,
        allow_snapshot_patch=True,
        quote_supplement_fetcher=lambda codes: {},
    )
    assert res2["official_end_date"] == "2026-04-21"
    assert res2["latest_date"] == "2026-04-21"
    assert res2["patched_dates"] == []
    assert res2["failed_codes"] == []
    assert res2["exec_aux_appended_dates"] == ["2026-04-21"]

    ao_after_off = float(
        pd.read_parquet(v2dir / "exec_aux_panels" / "adj_open.parquet").loc[pd.Timestamp("2026-04-21"), "SH600001"]
    )
    # Official bar open is p0_sh (adj_factor = 2.0 -> adj_open = p0_sh * 2.0), NOT stale snapshot's p0_sh * 1.04 * 2.0!
    assert abs(ao_after_off - p0_sh * 2.0) / (p0_sh * 2.0) < 1e-4
    assert abs(ao_after_off - ao_after_snap) > 0.5


# ---------------------------------------------------------------------------
# 7. Shadow / Sandbox Verification (never touches production cache!)
# ---------------------------------------------------------------------------
def test_shadow_verify_micro_panels_offline_parity(tmp_path: Path) -> None:
    # Seed 15 days of "production" panels
    prod_dates = pd.bdate_range("2026-03-20", periods=15).strftime("%Y-%m-%d").tolist()
    cdir, v2dir = _seed_store(tmp_path, dates=prod_dates)
    assert v2dir is not None

    # Record production file mtimes & contents before shadow run
    rc_path = cdir / "panels" / "raw_close.parquet"
    prod_bytes_before = rc_path.read_bytes()

    # Build FakeProvider serving exact production prices for the last 5 days
    rc_full = pd.read_parquet(rc_path)
    bars: dict[str, pd.DataFrame] = {}
    win_dates = prod_dates[-6:]
    for c in STOCKS:
        closes = [float(rc_full.loc[pd.Timestamp(d), c]) for d in win_dates]
        df_b = make_raw_bars(win_dates, closes, volume=1_000_000.0, prev_close=closes[0], source="fake")
        df_b["open"] = df_b["close"]  # match _seed_store's raw_open == raw_close
        bars[c] = df_b
    for bc in BENCHMARKS:
        closes = [4000.0 + 10.0 * i for i in range(len(win_dates))]
        bars[bc] = make_raw_bars(win_dates, closes, volume=1e9, prev_close=closes[0], source="fake")

    fp = FakeProvider("hithink", bars=bars)
    chain = ProviderChain([fp], now_fn=lambda: datetime(2026, 4, 20, 17, 0, tzinfo=CN_TZ))

    report = shadow_verify_micro_panels(
        cache_dir=cdir,
        v2_cache_dir=v2dir,
        rewind_days=3,
        lookback_days=15,
        chain=chain,
        quote_supplement_fetcher=lambda codes: {},
        turnover_fetcher=lambda codes, s, e: {},
    )

    assert report["passed"] is True
    assert report["i1_history_exact"] is True
    assert report["replayed_dates"] == prod_dates[-3:]
    assert report["close_max_rel_diff"] < 1e-5
    assert report["adj_close_max_rel_diff"] < 1e-5
    assert report["volume_match_rate"] == 1.0
    assert report["limit_up_match_rate"] == 1.0
    assert report["limit_down_match_rate"] == 1.0
    assert report["exec_aux_parity"]["adj_open"]["max_rel_diff"] < 1e-5
    # Production cache MUST be completely untouched!
    assert rc_path.read_bytes() == prod_bytes_before


def test_apply_pit_ledger_ttm_monotonicity_and_long_gap(tmp_path: Path) -> None:
    """P1-1 regression: exact_pit_fin_risk uses causal TTM, enforces active_rd monotonicity, and handles >14d gaps."""
    from cn_data_hub.pipelines.micro_panels import _apply_pit_ledger_to_dates

    yjbb_dir = tmp_path / "yjbb"
    yjbb_dir.mkdir(parents=True, exist_ok=True)
    # Seasonal small-cap:
    # 2024Q1 (20240331): np = -1e7, rev = 0.5e8
    # 2024Q4 (20241231): np = +5e7, rev = 4.0e8 (healthy full year!)
    # 2025Q1 (20250331): np = -0.5e7, rev = 0.6e8
    # Naive *4 on 2025Q1 gives ann_np = -2e7 < 0 and ann_rev = 2.4e8 < 3e8 -> FALSE POSITIVE risk!
    # Causal TTM = 2025Q1 + 2024Q4 - 2024Q1 = (-0.5 + 5.0 - (-1.0))e7 = +5.5e7 > 0, rev = 4.1e8 -> NO risk!
    pd.DataFrame([{"股票代码": "000001", "每股净资产": 2.0, "净资产收益率": 1.0, "营业总收入-营业总收入": 0.5e8, "净利润-净利润": -1e7}]).to_parquet(
        yjbb_dir / "20240331.parquet"
    )
    pd.DataFrame([{"股票代码": "000001", "每股净资产": 2.5, "净资产收益率": 8.0, "营业总收入-营业总收入": 4.0e8, "净利润-净利润": 5e7}]).to_parquet(
        yjbb_dir / "20241231.parquet"
    )
    pd.DataFrame([{"股票代码": "000001", "每股净资产": 2.6, "净资产收益率": 0.5, "营业总收入-营业总收入": 0.6e8, "净利润-净利润": -0.5e7}]).to_parquet(
        yjbb_dir / "20250331.parquet"
    )

    # Also test Stock 2: Q1 (20250331) filed on 2025-04-20, late Q4 (20241231) with negative BPS filed AFTER Q1 on 2025-04-25.
    # active_rd monotonicity must keep 20250331 active on 2025-04-28 (never revert BPS to late Q4's -1.0)!
    pd.DataFrame([
        {"股票代码": "000001", "每股净资产": 2.5, "净资产收益率": 8.0, "营业总收入-营业总收入": 4.0e8, "净利润-净利润": 5e7},
        {"股票代码": "600000", "每股净资产": -1.0, "净资产收益率": -5.0, "营业总收入-营业总收入": 1.0e8, "净利润-净利润": -2e7},
    ]).to_parquet(yjbb_dir / "20241231.parquet")
    pd.DataFrame([
        {"股票代码": "000001", "每股净资产": 2.6, "净资产收益率": 0.5, "营业总收入-营业总收入": 0.6e8, "净利润-净利润": -0.5e7},
        {"股票代码": "600000", "每股净资产": 3.0, "净资产收益率": 4.0, "营业总收入-营业总收入": 2.0e8, "净利润-净利润": 1e7},
    ]).to_parquet(yjbb_dir / "20250331.parquet")

    ledger = pd.DataFrame(
        [
            {"code": "SZ000001", "quarter": "20240331", "first_notice_date": pd.Timestamp("2024-04-25")},
            {"code": "SZ000001", "quarter": "20241231", "first_notice_date": pd.Timestamp("2025-03-20")},
            {"code": "SZ000001", "quarter": "20250331", "first_notice_date": pd.Timestamp("2025-04-10")},
            {"code": "SH600000", "quarter": "20250331", "first_notice_date": pd.Timestamp("2025-04-20")},
            {"code": "SH600000", "quarter": "20241231", "first_notice_date": pd.Timestamp("2025-04-25")},
        ]
    )

    codes = ["SZ000001", "SH600000"]
    # Simulate a >14d gap between prev_hist_ts (2025-04-01) and new_cal[0] (2025-04-28)
    new_cal = pd.DatetimeIndex([pd.Timestamp("2025-04-28"), pd.Timestamp("2025-04-29")])
    prev_pit_rows = {
        "pit_bps": pd.Series([2.5, 1.0], index=codes, dtype="float32"),
        "pit_roe": pd.Series([8.0, 1.0], index=codes, dtype="float32"),
        "pit_ann_rev": pd.Series([4.0e8, 5.0e8], index=codes, dtype="float32"),
        "pit_ann_np": pd.Series([5e7, 1e7], index=codes, dtype="float32"),
        "pit_has_fin": pd.Series([True, True], index=codes, dtype=bool),
        "pit_fin_risk": pd.Series([False, False], index=codes, dtype=bool),
    }

    pit_new, exact_risk = _apply_pit_ledger_to_dates(
        new_cal,
        codes,
        yjbb_dir,
        ledger,
        prev_pit_rows,
        prev_exact_fin_risk=pd.Series([False, False], index=codes, dtype=bool),
        prev_hist_ts=pd.Timestamp("2025-04-01"),
    )

    # SZ000001: 2025Q1 filed on 2025-04-10 (>14d before 2025-04-28, still caught via prev_hist_ts!)
    assert float(pit_new["pit_bps"].loc[pd.Timestamp("2025-04-28"), "SZ000001"]) == pytest.approx(2.6)
    # Causal TTM is healthy -> exact_pit_fin_risk must be False even though naive *4 pit_fin_risk is True
    assert bool(exact_risk.loc[pd.Timestamp("2025-04-28"), "SZ000001"]) is False
    # SH600000: late 2024Q4 filed after 2025Q1 must NOT overwrite active 2025Q1 BPS=3.0
    assert float(pit_new["pit_bps"].loc[pd.Timestamp("2025-04-28"), "SH600000"]) == pytest.approx(3.0)
    assert bool(exact_risk.loc[pd.Timestamp("2025-04-28"), "SH600000"]) is False


def test_p0_q3_failed_code_advances_official_end_date_and_backfills_cells_without_truncate(tmp_path: Path) -> None:
    """P0-Q3 regression: single-stock failure must NOT lock official_end_date or truncate healthy history next day."""
    cdir, v2dir = _seed_store(tmp_path)
    assert v2dir is not None
    rc_hist = pd.read_parquet(cdir / "panels" / "raw_close.parquet")
    p_star = float(rc_hist.iloc[-1]["SH688001"])

    # Day 1 (2026-04-21): SH688001 fails I3 volume guard; other 3 stocks succeed with specific quote turn_pct=3.75
    bad_star = make_raw_bars(
        ["2026-04-20", "2026-04-21"],
        [p_star, p_star * 1.02],
        volume=[1_000_000.0, 10_000.0],
        amount=[p_star * 1_000_000.0, p_star * 1.02 * 1_000_000.0],
        prev_close=p_star,
    )
    bars_d1 = _build_bars_for_store(cdir, new_dates=["2026-04-21"], overrides={"SH688001": bad_star})
    chain1 = ProviderChain([FakeProvider("hithink", bars=bars_d1)], now_fn=lambda: datetime(2026, 4, 21, 17, 0, tzinfo=CN_TZ))
    res1 = update_micro_panels(
        target_date="2026-04-21",
        cache_dir=cdir,
        v2_cache_dir=v2dir,
        chain=chain1,
        refresh_yjbb=False,
        allow_snapshot_patch=False,
        quote_supplement_fetcher=lambda codes: {
            "SH600001": {"name": "正常股", "date": "2026-04-21", "turn_pct": 3.75, "circ_mv_yi": 5.5}
        },
    )
    assert res1["official_end_date"] == "2026-04-21"
    assert res1["failed_codes_since"] == {"SH688001": "2026-04-20"}

    # Capture FULL Day 1 frames for all healthy stocks across all 20 panels & 4 exec_aux_panels (strict I1!)
    healthy_cols = [c for c in STOCKS if c != "SH688001"]
    d1_panels_healthy = {
        n: pd.read_parquet(cdir / "panels" / f"{n}.parquet").loc[: pd.Timestamp("2026-04-21"), healthy_cols].copy()
        for n in PANEL_DTYPES
    }
    d1_aux_healthy = {
        n: pd.read_parquet(v2dir / "exec_aux_panels" / f"{n}.parquet").loc[: pd.Timestamp("2026-04-21"), healthy_cols].copy()
        for n in EXEC_AUX_DTYPES
    }
    assert float(d1_panels_healthy["turn_pct"].loc[pd.Timestamp("2026-04-21"), "SH600001"]) == pytest.approx(3.75)

    # Day 2 (2026-04-22): SH688001 recovers with valid bars for 2026-04-20..2026-04-22; quote_supp no longer has 2026-04-21!
    good_star = make_raw_bars(
        ["2026-04-20", "2026-04-21", "2026-04-22"],
        [p_star, p_star * 1.02, p_star * 1.04],
        volume=1_000_000.0,
        prev_close=p_star,
    )
    bars_d2 = _build_bars_for_store(cdir, new_dates=["2026-04-22"], overrides={"SH688001": good_star})
    chain2 = ProviderChain([FakeProvider("hithink", bars=bars_d2)], now_fn=lambda: datetime(2026, 4, 22, 17, 0, tzinfo=CN_TZ))
    res2 = update_micro_panels(
        target_date="2026-04-22",
        cache_dir=cdir,
        v2_cache_dir=v2dir,
        chain=chain2,
        refresh_yjbb=False,
        allow_snapshot_patch=False,
        quote_supplement_fetcher=lambda codes: {},
    )
    assert res2["official_end_date"] == "2026-04-22"
    assert res2["failed_codes"] == []
    assert res2["failed_codes_since"] == {}
    assert res2["backfilled_codes"] == ["SH688001"]

    # Strict I1 full-frame check: ALL healthy stock columns on <= 2026-04-21 are bit-for-bit identical across all 20 panels + 4 exec_aux!
    for name, before_h in d1_panels_healthy.items():
        after_h = pd.read_parquet(cdir / "panels" / f"{name}.parquet").loc[before_h.index, healthy_cols]
        assert after_h.equals(before_h), f"I1 violation on healthy columns in panels/{name}"
    for name, before_a in d1_aux_healthy.items():
        after_a = pd.read_parquet(v2dir / "exec_aux_panels" / f"{name}.parquet").loc[before_a.index, healthy_cols]
        assert after_a.equals(before_a), f"I1 violation on healthy columns in exec_aux_panels/{name}"

    # Previously failed SH688001 cells on 2026-04-21 are backfilled in BOTH panels and exec_aux_panels!
    rc_after = pd.read_parquet(cdir / "panels" / "raw_close.parquet")
    ao_after = pd.read_parquet(v2dir / "exec_aux_panels" / "adj_open.parquet")
    assert float(rc_after.loc[pd.Timestamp("2026-04-21"), "SH688001"]) == pytest.approx(p_star * 1.02, rel=1e-4)
    assert float(rc_after.loc[pd.Timestamp("2026-04-22"), "SH688001"]) == pytest.approx(p_star * 1.04, rel=1e-4)
    assert np.isfinite(ao_after.loc[pd.Timestamp("2026-04-21"), "SH688001"])
    assert np.isfinite(ao_after.loc[pd.Timestamp("2026-04-22"), "SH688001"])


def test_p1_q4_yjbb_auto_refresh_throttle_dynamic_ipo_long_halt_resumption_and_stale_st_guard(tmp_path: Path) -> None:
    """P1-Q4 regression: filing-window yjbb throttle, new IPO column expansion, >120d halt resumption + limit_up, stale names ST guard."""
    # Seed 135 historical days so we can simulate a >120 trading day halt on SZ000001
    hist_dates = pd.bdate_range("2025-10-01", periods=135).strftime("%Y-%m-%d").tolist()
    cdir, v2dir = _seed_store(tmp_path, dates=hist_dates)
    assert v2dir is not None

    # Simulate SZ000001 halted for the last 125 days (> ACTIVE_LOOKBACK_TRADING_DAYS=120!)
    pdir = cdir / "panels"
    rc_df = pd.read_parquet(pdir / "raw_close.parquet")
    amt_df = pd.read_parquet(pdir / "amount_yuan.parquet")
    st_df = pd.read_parquet(pdir / "is_st.parquet")
    pre_halt_px = float(rc_df.iloc[9]["SZ000001"])
    rc_df.iloc[10:, rc_df.columns.get_loc("SZ000001")] = np.nan
    amt_df.iloc[10:, amt_df.columns.get_loc("SZ000001")] = 0.0
    # Mark SH600001 as already ST on hist[-1], while stale cn_stock_names.json still has non-ST name!
    st_df.iloc[-1, st_df.columns.get_loc("SH600001")] = True
    write_parquet_atomic(rc_df, pdir / "raw_close.parquet")
    write_parquet_atomic(amt_df, pdir / "amount_yuan.parquet")
    write_parquet_atomic(st_df, pdir / "is_st.parquet")
    (cdir.parent / "cn_stock_names.json").write_text('{"SH600001": "旧正常名称"}', encoding="utf-8")

    last_hist = hist_dates[-1]
    next_day = (pd.Timestamp(last_hist) + pd.offsets.BDay(1)).strftime("%Y-%m-%d")

    # Resumption bar for long-halted SZ000001 hits +10% limit-up relative to pre_halt_px!
    resumed_px = round(pre_halt_px * 1.10, 2)
    sz_resumed = pd.DataFrame(
        [
            {
                "date": next_day,
                "open": resumed_px,
                "high": resumed_px,
                "low": resumed_px,
                "close": resumed_px,
                "preclose": pre_halt_px,
                "volume": 1_000_000.0,
                "amount": resumed_px * 1_000_000.0,
                "pctChg": 10.0,
                "source": "fake",
                "preclose_source": "exchange",
                "is_final": True,
            }
        ]
    )
    # Brand-new IPO SH600999 listed on next_day
    ipo_bar = make_raw_bars([next_day], [25.0], volume=2_000_000.0, prev_close=24.0, source="fake")

    bars = _build_bars_for_store(cdir, new_dates=[next_day], overrides={"SZ000001": sz_resumed})
    bars["SH600999"] = ipo_bar

    # Exchange universe includes long-halted SZ000001 + new IPO SH600999, omits SH600001 (so SH600001 only has stale cache!)
    uni = {
        "SZ000001": InstrumentInfo("SZ000001", "复牌深市", "2010-01-01", False, "main_sz"),
        "SZ300001": InstrumentInfo("SZ300001", "创业股", "2015-01-01", False, "chinext"),
        "SH688001": InstrumentInfo("SH688001", "科创股", "2020-01-01", False, "star"),
        "SH600999": InstrumentInfo("SH600999", "新上市股", next_day, False, "main_sh"),
    }

    yjbb_calls: list[str] = []

    def _mock_yjbb(q: str) -> pd.DataFrame:
        yjbb_calls.append(q)
        return pd.DataFrame(
            [{"股票代码": "600001", "股票简称": "测试", "每股净资产": 5.0, "净资产收益率": 10.0, "营业总收入-营业总收入": 5e8, "净利润-净利润": 5e7, "最新公告日期": next_day}]
        )

    chain = ProviderChain([FakeProvider("hithink", bars=bars, universe=uni)], now_fn=lambda: datetime(2026, 4, 21, 17, 0, tzinfo=CN_TZ))

    # next_day is in April filing window (~2026-04-08): refresh_yjbb=None MUST auto-refresh yjbb!
    res = update_micro_panels(
        target_date=next_day,
        cache_dir=cdir,
        v2_cache_dir=v2dir,
        chain=chain,
        refresh_yjbb=None,
        allow_snapshot_patch=False,
        quote_supplement_fetcher=lambda codes: {},
        yjbb_fetcher=_mock_yjbb,
    )
    assert len(yjbb_calls) >= 1
    assert "SH600999" in res["new_ipo_codes"]

    # Verify IPO SH600999 expanded into BOTH panels and exec_aux_panels!
    rc_after = pd.read_parquet(pdir / "raw_close.parquet")
    ao_after = pd.read_parquet(v2dir / "exec_aux_panels" / "adj_open.parquet")
    assert "SH600999" in rc_after.columns and float(rc_after.loc[pd.Timestamp(next_day), "SH600999"]) == pytest.approx(25.0)
    assert "SH600999" in ao_after.columns and np.isfinite(ao_after.loc[pd.Timestamp(next_day), "SH600999"])

    # Verify >120d halted SZ000001 resumed AND limit_up detected via ffill/preclose!
    lu_after = pd.read_parquet(pdir / "limit_up.parquet")
    assert float(rc_after.loc[pd.Timestamp(next_day), "SZ000001"]) == pytest.approx(resumed_px)
    assert bool(lu_after.loc[pd.Timestamp(next_day), "SZ000001"]) is True

    # Verify stale cn_stock_names.json did NOT erase SH600001's is_st=True!
    st_after = pd.read_parquet(pdir / "is_st.parquet")
    assert bool(st_after.loc[pd.Timestamp(next_day), "SH600001"]) is True

    # Daily throttle: running again on the SAME day must NOT re-fetch yjbb!
    yjbb_calls.clear()
    update_micro_panels(
        target_date=next_day,
        cache_dir=cdir,
        v2_cache_dir=v2dir,
        chain=chain,
        refresh_yjbb=None,
        allow_snapshot_patch=False,
        quote_supplement_fetcher=lambda codes: {},
        yjbb_fetcher=_mock_yjbb,
    )
    assert yjbb_calls == []


def test_micro_panels_sh68_star_namechange_and_main_board_one_word_5pct(tmp_path: Path) -> None:
    """[H-4] micro_panels reads sh_change_name/namechange for SH68* *ST and activates Main Board ST
    immediately on a single-day exact one-word -5% limit-down bar (blocking first-day escape)."""
    cdir, v2dir = _seed_store(tmp_path / "st_test")
    assert v2dir is not None
    pdir = cdir / "panels"
    st_dir = cdir / "st_snapshots"
    st_dir.mkdir(parents=True, exist_ok=True)

    # Seed sh_change_name.parquet marking STAR stock SH688001 as *ST starting 2026-04-21
    pd.DataFrame(
        [
            {"ts_code": "688001.SH", "name": "科创一号", "start_date": "20200101", "end_date": "20260420"},
            {"ts_code": "688001.SH", "name": "*ST科一", "start_date": "20260421", "end_date": None},
        ]
    ).to_parquet(st_dir / "sh_change_name.parquet", index=False)

    rc_hist = pd.read_parquet(pdir / "raw_close.parquet")
    p_main = float(rc_hist.iloc[-1]["SH600001"])
    # SH600001 has NO namechange record and suffers an exact one-word -5.0% limit-down on 2026-04-21
    dn5 = round(p_main * 0.95, 4)
    one_word_bar = pd.DataFrame(
        [
            {
                "date": "2026-04-20",
                "open": p_main,
                "high": p_main * 1.01,
                "low": p_main * 0.99,
                "close": p_main,
                "preclose": p_main,
                "volume": 1_000_000.0,
                "amount": p_main * 1_000_000.0,
                "source": "fake",
                "preclose_source": "exchange",
                "is_final": True,
            },
            {
                "date": "2026-04-21",
                "open": dn5,
                "high": dn5,
                "low": dn5,
                "close": dn5,
                "preclose": p_main,
                "volume": 100_000.0,
                "amount": dn5 * 100_000.0,
                "source": "fake",
                "preclose_source": "exchange",
                "is_final": True,
            },
        ]
    )
    bars = _build_bars_for_store(cdir, new_dates=["2026-04-21"], overrides={"SH600001": one_word_bar})
    chain = ProviderChain(
        [FakeProvider("hithink", bars=bars)],
        now_fn=lambda: datetime(2026, 4, 25, 17, 0, tzinfo=CN_TZ),  # historical backfill (target < today)
    )
    update_micro_panels(
        target_date="2026-04-21",
        cache_dir=cdir,
        v2_cache_dir=v2dir,
        chain=chain,
        refresh_yjbb=False,
        allow_snapshot_patch=False,
        quote_supplement_fetcher=lambda codes: {},
    )

    st_after = pd.read_parquet(pdir / "is_st.parquet")
    ld_after = pd.read_parquet(pdir / "limit_down.parquet")
    dt21 = pd.Timestamp("2026-04-21")
    # STAR SH688001 *ST accurately marked from sh_change_name.parquet!
    assert bool(st_after.loc[dt21, "SH688001"]) is True
    # SH600001 single-day exact one-word -5% activates is_st AND limit_down immediately on day 1!
    assert bool(st_after.loc[dt21, "SH600001"]) is True
    assert bool(ld_after.loc[dt21, "SH600001"]) is True


def test_p1_1_retry_failure_preserves_i2_adj_chain_and_main_batch_fallback(tmp_path: Path) -> None:
    """P1-1 + I2 regression:
    1) When wide retry fails and main batch does NOT cover the hole, defer today's row for that stock so
       adj_close is NEVER stitched across a missing hole; once contiguous bars arrive on Day 3, verify
       exact I2 continuity (adj_close daily return == raw_close daily return on every post-hole day).
    2) When wide retry fails BUT main batch DOES cover the single-day hole, backfill falls back to main batch cleanly.
    """
    cdir, v2dir = _seed_store(tmp_path / "case1")
    assert v2dir is not None
    rc_hist = pd.read_parquet(cdir / "panels" / "raw_close.parquet")
    p_star = float(rc_hist.iloc[-1]["SH688001"])

    # Day 1 (2026-04-21): SH688001 fails I3 volume guard -> NaN on 2026-04-21, failed_codes_since={"SH688001": "2026-04-20"}
    bad_star = make_raw_bars(
        ["2026-04-20", "2026-04-21"],
        [p_star, p_star * 1.02],
        volume=[1_000_000.0, 10_000.0],
        amount=[p_star * 1_000_000.0, p_star * 1.02 * 1_000_000.0],
        prev_close=p_star,
    )
    bars_d1 = _build_bars_for_store(cdir, new_dates=["2026-04-21"], overrides={"SH688001": bad_star})
    res1 = update_micro_panels(
        target_date="2026-04-21",
        cache_dir=cdir,
        v2_cache_dir=v2dir,
        chain=ProviderChain([FakeProvider("hithink", bars=bars_d1)], now_fn=lambda: datetime(2026, 4, 21, 17, 0, tzinfo=CN_TZ)),
        refresh_yjbb=False,
        allow_snapshot_patch=False,
        quote_supplement_fetcher=lambda codes: {},
    )
    assert res1["failed_codes_since"] == {"SH688001": "2026-04-20"}

    # Day 2 (2026-04-22): wide retry fails AND main batch only has 2026-04-22 (cannot cover 2026-04-21 hole!)
    main_star_d2_only = make_raw_bars(
        ["2026-04-22"],
        [p_star * 1.04],
        volume=1_000_000.0,
        prev_close=p_star * 1.02,
    )
    bars_d2 = _build_bars_for_store(cdir, new_dates=["2026-04-22"], overrides={"SH688001": main_star_d2_only})

    class _FailWideRetryProvider(FakeProvider):
        def fetch_daily_bars(self, codes, start, end):
            if start <= "2026-04-20" and list(codes) == ["SH688001"]:
                raise ProviderError("deep history retry temporarily unavailable")
            return super().fetch_daily_bars(codes, start, end)

    res2 = update_micro_panels(
        target_date="2026-04-22",
        cache_dir=cdir,
        v2_cache_dir=v2dir,
        chain=ProviderChain([_FailWideRetryProvider("hithink", bars=bars_d2)], now_fn=lambda: datetime(2026, 4, 22, 17, 0, tzinfo=CN_TZ)),
        refresh_yjbb=False,
        allow_snapshot_patch=False,
        quote_supplement_fetcher=lambda codes: {},
    )
    # I2 guard: SH688001 deferred on 2026-04-22 (NOT stitched across 2026-04-21 hole), while healthy stocks advanced!
    rc_d2 = pd.read_parquet(cdir / "panels" / "raw_close.parquet")
    assert pd.isna(rc_d2.loc[pd.Timestamp("2026-04-21"), "SH688001"])
    assert pd.isna(rc_d2.loc[pd.Timestamp("2026-04-22"), "SH688001"])
    assert pd.notna(rc_d2.loc[pd.Timestamp("2026-04-22"), "SH600001"])
    assert res2["official_end_date"] == "2026-04-22"
    assert res2["failed_codes_since"] == {"SH688001": "2026-04-20"}

    # Day 3 (2026-04-23): contiguous bars [2026-04-20..2026-04-23] arrive -> backfill 04-21 & 04-22 + write 04-23!
    full_star_d3 = make_raw_bars(
        ["2026-04-20", "2026-04-21", "2026-04-22", "2026-04-23"],
        [p_star, p_star * 1.02, p_star * 1.04, p_star * 1.06],
        volume=1_000_000.0,
        prev_close=p_star,
    )
    bars_d3 = _build_bars_for_store(cdir, new_dates=["2026-04-23"], overrides={"SH688001": full_star_d3})
    res3 = update_micro_panels(
        target_date="2026-04-23",
        cache_dir=cdir,
        v2_cache_dir=v2dir,
        chain=ProviderChain([FakeProvider("hithink", bars=bars_d3)], now_fn=lambda: datetime(2026, 4, 23, 17, 0, tzinfo=CN_TZ)),
        refresh_yjbb=False,
        allow_snapshot_patch=False,
        quote_supplement_fetcher=lambda codes: {},
    )
    assert res3["failed_codes_since"] == {}
    assert res3["backfilled_codes"] == ["SH688001"]

    # Strict I2 verification: adj_close daily return == raw_close daily return on EVERY day after anchor!
    rc_d3 = pd.read_parquet(cdir / "panels" / "raw_close.parquet")["SH688001"]
    ac_d3 = pd.read_parquet(cdir / "panels" / "adj_close.parquet")["SH688001"]
    for prev_d, cur_d in [("2026-04-20", "2026-04-21"), ("2026-04-21", "2026-04-22"), ("2026-04-22", "2026-04-23")]:
        raw_ret = float(rc_d3.loc[pd.Timestamp(cur_d)]) / float(rc_d3.loc[pd.Timestamp(prev_d)]) - 1.0
        adj_ret = float(ac_d3.loc[pd.Timestamp(cur_d)]) / float(ac_d3.loc[pd.Timestamp(prev_d)]) - 1.0
        assert adj_ret == pytest.approx(raw_ret, abs=1e-5), f"I2 adj_ret mismatch on {cur_d}: adj={adj_ret} vs raw={raw_ret}"

    # Case 2: wide retry fails, BUT main batch DOES cover [2026-04-21, 2026-04-22] -> fallback to main batch fills hole directly!
    cdir2, v2dir2 = _seed_store(tmp_path / "case2")
    assert v2dir2 is not None
    update_micro_panels(
        target_date="2026-04-21",
        cache_dir=cdir2,
        v2_cache_dir=v2dir2,
        chain=ProviderChain([FakeProvider("hithink", bars=bars_d1)], now_fn=lambda: datetime(2026, 4, 21, 17, 0, tzinfo=CN_TZ)),
        refresh_yjbb=False,
        allow_snapshot_patch=False,
        quote_supplement_fetcher=lambda codes: {},
    )
    main_covers_hole = make_raw_bars(
        ["2026-04-21", "2026-04-22"],
        [p_star * 1.02, p_star * 1.04],
        volume=1_000_000.0,
        prev_close=p_star,
    )
    bars_d2_cov = _build_bars_for_store(cdir2, new_dates=["2026-04-22"], overrides={"SH688001": main_covers_hole})
    res2_cov = update_micro_panels(
        target_date="2026-04-22",
        cache_dir=cdir2,
        v2_cache_dir=v2dir2,
        chain=ProviderChain([_FailWideRetryProvider("hithink", bars=bars_d2_cov)], now_fn=lambda: datetime(2026, 4, 22, 17, 0, tzinfo=CN_TZ)),
        refresh_yjbb=False,
        allow_snapshot_patch=False,
        quote_supplement_fetcher=lambda codes: {},
    )
    assert res2_cov["failed_codes_since"] == {}
    assert res2_cov["backfilled_codes"] == ["SH688001"]
    rc_cov = pd.read_parquet(cdir2 / "panels" / "raw_close.parquet")["SH688001"]
    ac_cov = pd.read_parquet(cdir2 / "panels" / "adj_close.parquet")["SH688001"]
    for prev_d, cur_d in [("2026-04-20", "2026-04-21"), ("2026-04-21", "2026-04-22")]:
        raw_ret = float(rc_cov.loc[pd.Timestamp(cur_d)]) / float(rc_cov.loc[pd.Timestamp(prev_d)]) - 1.0
        adj_ret = float(ac_cov.loc[pd.Timestamp(cur_d)]) / float(ac_cov.loc[pd.Timestamp(prev_d)]) - 1.0
        assert adj_ret == pytest.approx(raw_ret, abs=1e-5)


def test_p1_2_truncated_retry_retains_or_advances_failed_since(tmp_path: Path) -> None:
    """P1-2 regression: truncated retry bars must NEVER pop failed_codes_since prematurely or break I2 adj_close."""
    cdir, v2dir = _seed_store(tmp_path)
    assert v2dir is not None
    rc_hist = pd.read_parquet(cdir / "panels" / "raw_close.parquet")
    p_star = float(rc_hist.iloc[-1]["SH688001"])

    # Fail SH688001 on Day 1 (2026-04-21) and Day 2 (2026-04-22) so we have 2 historical holes: 2026-04-21 & 2026-04-22
    bad_d1 = make_raw_bars(
        ["2026-04-20", "2026-04-21"],
        [p_star, p_star * 1.01],
        volume=[1_000_000.0, 10_000.0],
        amount=[p_star * 1_000_000.0, p_star * 1.01 * 1_000_000.0],
        prev_close=p_star,
    )
    bars_d1 = _build_bars_for_store(cdir, new_dates=["2026-04-21"], overrides={"SH688001": bad_d1})
    update_micro_panels(
        target_date="2026-04-21",
        cache_dir=cdir,
        v2_cache_dir=v2dir,
        chain=ProviderChain([FakeProvider("hithink", bars=bars_d1)], now_fn=lambda: datetime(2026, 4, 21, 17, 0, tzinfo=CN_TZ)),
        refresh_yjbb=False,
        allow_snapshot_patch=False,
        quote_supplement_fetcher=lambda codes: {},
    )

    bad_d2 = make_raw_bars(
        ["2026-04-20", "2026-04-21", "2026-04-22"],
        [p_star, p_star * 1.01, p_star * 1.02],
        volume=[1_000_000.0, 10_000.0, 10_000.0],
        amount=[p_star * 1_000_000.0, p_star * 1.01 * 1_000_000.0, p_star * 1.02 * 1_000_000.0],
        prev_close=p_star,
    )
    bars_d2 = _build_bars_for_store(cdir, new_dates=["2026-04-22"], overrides={"SH688001": bad_d2})
    res_d2 = update_micro_panels(
        target_date="2026-04-22",
        cache_dir=cdir,
        v2_cache_dir=v2dir,
        chain=ProviderChain([FakeProvider("hithink", bars=bars_d2)], now_fn=lambda: datetime(2026, 4, 22, 17, 0, tzinfo=CN_TZ)),
        refresh_yjbb=False,
        allow_snapshot_patch=False,
        quote_supplement_fetcher=lambda codes: {},
    )
    assert res_d2["failed_codes_since"] == {"SH688001": "2026-04-20"}

    # Case A (head truncation on Day 3 2026-04-23): retry only returns [2026-04-22, 2026-04-23] (missing 2026-04-21!)
    head_trunc = make_raw_bars(
        ["2026-04-22", "2026-04-23"],
        [p_star * 1.02, p_star * 1.03],
        volume=1_000_000.0,
        prev_close=p_star * 1.01,
    )
    bars_d3 = _build_bars_for_store(cdir, new_dates=["2026-04-23"], overrides={"SH688001": head_trunc})
    res_d3 = update_micro_panels(
        target_date="2026-04-23",
        cache_dir=cdir,
        v2_cache_dir=v2dir,
        chain=ProviderChain([FakeProvider("hithink", bars=bars_d3)], now_fn=lambda: datetime(2026, 4, 23, 17, 0, tzinfo=CN_TZ)),
        refresh_yjbb=False,
        allow_snapshot_patch=False,
        quote_supplement_fetcher=lambda codes: {},
    )
    # since MUST stay at 2026-04-20 AND 2026-04-23 MUST be deferred so adj_close never skips 04-21/04-22!
    assert res_d3["failed_codes_since"] == {"SH688001": "2026-04-20"}
    rc_d3 = pd.read_parquet(cdir / "panels" / "raw_close.parquet")
    assert pd.isna(rc_d3.loc[pd.Timestamp("2026-04-23"), "SH688001"])

    # Case B (tail truncation retry): provider returns [2026-04-20, 2026-04-21] ONLY (fills 2026-04-21, still missing 2026-04-22/23!)
    tail_trunc = make_raw_bars(
        ["2026-04-20", "2026-04-21"],
        [p_star, p_star * 1.01],
        volume=1_000_000.0,
        prev_close=p_star,
    )
    bars_d3_retry = _build_bars_for_store(cdir, new_dates=[], overrides={"SH688001": tail_trunc})
    res_d3_retry = update_micro_panels(
        target_date="2026-04-23",
        cache_dir=cdir,
        v2_cache_dir=v2dir,
        chain=ProviderChain([FakeProvider("hithink", bars=bars_d3_retry)], now_fn=lambda: datetime(2026, 4, 23, 18, 0, tzinfo=CN_TZ)),
        refresh_yjbb=False,
        allow_snapshot_patch=False,
        quote_supplement_fetcher=lambda codes: {},
    )
    rc_d3_retry = pd.read_parquet(cdir / "panels" / "raw_close.parquet")
    assert float(rc_d3_retry.loc[pd.Timestamp("2026-04-21"), "SH688001"]) == pytest.approx(p_star * 1.01, rel=1e-4)
    assert pd.isna(rc_d3_retry.loc[pd.Timestamp("2026-04-22"), "SH688001"])
    # since MUST advance to 2026-04-21 (right before remaining hole 2026-04-22), NOT be popped!
    assert res_d3_retry["failed_codes_since"] == {"SH688001": "2026-04-21"}

