"""PIT, Zero-Lookahead, Dual-Cutoff Truncation & Zero-OOS-Peek Tests for AlphaPilot Stage 5."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from us_data_hub.v1.alphapilot_stage5 import (
    DUAL_CUTOFF_DATES,
    FG_HOURLY_FLOW_COLS,
    FG_SHAREHOLDER_YIELD_FCF_COLS,
    IS_END_DATE,
    STAGE5_REGIME_MACRO_COLS,
    assert_zero_collisions,
    audit_blacklisted_daily_tables,
    audit_is_macro_regime_predictors,
    build_causal_split_cum_factor,
    build_hourly_flow_features,
    build_shareholder_yield_fcf_features,
    build_stage5_regime_macro_d1,
    build_symbol_alias_map,
    canonicalize_symbol_series,
    compute_is_ic_and_fwl_audit,
    validate_raw_close_price_consistency,
)


def _calendar_spanning_dual_cutoffs() -> list[date]:
    """Generate trading calendar spanning 2020-01-02 through 2025-06-30 (covers both cutoffs)."""
    return [ts.date() for ts in pd.bdate_range("2020-01-02", "2025-06-30")]


def _make_synthetic_hourly_bars(
    cal: list[date],
    symbols: list[str],
    *,
    split_date: date | None = None,
    split_ratio: float = 10.0,
) -> pd.DataFrame:
    """Create realistic UTC-stamped 1h bars (Pre-Market, RTH, After-Hours) across DST shifts."""
    rng = np.random.default_rng(123)
    rows: list[dict] = []
    for sym in symbols:
        px = 100.0
        for d in cal:
            if split_date is not None and d == split_date:
                px /= split_ratio
            # Determine UTC offset via America/New_York tz conversion
            # Build ET hours: 7, 8 (PM), 9..15 (RTH), 16, 17 (AH)
            for h_et in (7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17):
                ts_et = pd.Timestamp(year=d.year, month=d.month, day=d.day, hour=h_et, tz="America/New_York")
                ts_utc = ts_et.tz_convert("UTC").tz_localize(None)
                ret = float(rng.normal(0.0002, 0.004))
                o = px
                c = max(px * (1.0 + ret), 1.0)
                px = c
                vol = float(rng.uniform(5e4, 2e5) if 9 <= h_et <= 15 else rng.uniform(2e3, 1e4))
                tc = int(rng.integers(500, 3000) if 9 <= h_et <= 15 else rng.integers(20, 150))
                rows.append(
                    {
                        "datetime": ts_utc,
                        "coin": sym,
                        "open": o,
                        "high": max(o, c) * 1.002,
                        "low": min(o, c) * 0.998,
                        "close": c,
                        "volume": vol,
                        "trade_count": tc,
                        "vwap": 0.5 * (o + c),
                    }
                )
    return pd.DataFrame(rows)


def test_hourly_flow_utc_to_et_dst_excludes_same_day_after_hours_and_split_safe() -> None:
    """Verify UTC->ET DST handling, strict exclusion of day-D 16:00-20:00 ET AH, and split safety."""
    # Calendar spanning winter (EST) -> spring DST -> summer (EDT)
    cal = [ts.date() for ts in pd.bdate_range("2024-01-02", "2024-07-05")]
    split_d = date(2024, 6, 10)
    splits_df = pd.DataFrame([{"date": split_d, "symbol": "NVDA", "numerator": 10.0, "denominator": 1.0, "spin": False}])
    raw_h = _make_synthetic_hourly_bars(cal, ["NVDA", "SIVBQ"], split_date=split_d, split_ratio=10.0)

    # Inject a MASSIVE shock into day D = 2024-06-20 after-hours (16:00-17:00 EDT = 20:00-21:00 UTC)
    shock_day = date(2024, 6, 20)
    raw_h_shock = raw_h.copy()
    dt_et = pd.to_datetime(raw_h_shock["datetime"]).dt.tz_localize("UTC").dt.tz_convert("America/New_York")
    ah_mask = (raw_h_shock["coin"] == "NVDA") & (dt_et.dt.date == shock_day) & (dt_et.dt.hour >= 16)
    assert ah_mask.sum() >= 2
    raw_h_shock.loc[ah_mask, "close"] *= 1.25
    raw_h_shock.loc[ah_mask, "volume"] *= 500.0
    raw_h_shock.loc[ah_mask, "trade_count"] = 1

    # Also test alias recovery: SIVBQ -> SIVB
    base = build_hourly_flow_features(raw_h, cal, ["NVDA", "SIVB"], splits_df=splits_df)
    shocked = build_hourly_flow_features(raw_h_shock, cal, ["NVDA", "SIVB"], splits_df=splits_df)

    # 1. On shock_day itself (row D), EVERY single feature MUST be 100% unaffected by day-D after-hours!
    shock_ts = pd.Timestamp(shock_day)
    for col in FG_HOURLY_FLOW_COLS:
        v0 = float(base[col].loc[shock_ts, "NVDA"])
        v1 = float(shocked[col].loc[shock_ts, "NVDA"])
        assert np.isclose(v0, v1, atol=0.0, equal_nan=True), f"Same-day AH leak in {col}: {v0} vs {v1}"

    # 2. On next_td(shock_day) = 2024-06-21, the 500x volume shock from 2024-06-20 AH MUST appear in pm_dv_share_20d!
    next_ts = pd.Timestamp(date(2024, 6, 21))
    assert shocked["pm_dv_share_20d"].loc[next_ts, "NVDA"] > base["pm_dv_share_20d"].loc[next_ts, "NVDA"] + 0.02
    #    And if 2024-06-21 pre-market (08:00 ET) jumps +20%, it appears on 2024-06-21 pm_overnight_ret_d (not 2024-06-20)!
    raw_h_pm = raw_h.copy()
    pm_mask = (raw_h_pm["coin"] == "NVDA") & (dt_et.dt.date == date(2024, 6, 21)) & (dt_et.dt.hour == 8)
    raw_h_pm.loc[pm_mask, "close"] *= 1.20
    pm_shocked = build_hourly_flow_features(raw_h_pm, cal, ["NVDA", "SIVB"], splits_df=splits_df)
    assert np.isclose(
        pm_shocked["pm_overnight_ret_d"].loc[shock_ts, "NVDA"],
        base["pm_overnight_ret_d"].loc[shock_ts, "NVDA"],
        atol=0.0,
    )
    assert pm_shocked["pm_overnight_ret_d"].loc[next_ts, "NVDA"] > base["pm_overnight_ret_d"].loc[next_ts, "NVDA"] + 0.10

    # 3. Across the 10:1 split on 2024-06-10, pm_overnight_ret_d MUST NOT show a -90% cliff!
    split_pm_ret = float(base["pm_overnight_ret_d"].loc[pd.Timestamp(split_d), "NVDA"])
    assert abs(split_pm_ret) < 0.15, f"Split distortion in pm_overnight_ret_d: {split_pm_ret}"

    # 4. SIVBQ alias cleanly populated into canonical SIVB
    assert base["h1_rsj_20d"]["SIVB"].notna().sum() > 80

    # 5. Strict truncation invariance at cutoff = 2024-06-28 (max_abs_diff == 0.0)
    cut = date(2024, 6, 28)
    cal_tr = [d for d in cal if d <= cut]
    trunc = build_hourly_flow_features(raw_h, cal_tr, ["NVDA", "SIVB"], splits_df=splits_df, cutoff_date=cut)
    for col in FG_HOURLY_FLOW_COLS:
        a = base[col].loc[: pd.Timestamp(cut)].to_numpy(dtype=np.float64)
        b = trunc[col].to_numpy(dtype=np.float64)
        assert (np.isfinite(a) == np.isfinite(b)).all(), f"NaN mask mismatch in {col}"
        m = np.isfinite(a)
        if m.any():
            assert float(np.max(np.abs(a[m] - b[m]))) == 0.0, f"Truncation drift in {col}"


def test_shareholder_yield_fcf_pit_next_td_split_and_dual_cutoff_invariance() -> None:
    """Verify strict next_td(available/announce_date), split neutrality, veto v2 & dual-cutoff max_diff==0.0."""
    cal = _calendar_spanning_dual_cutoffs()
    cal_idx = pd.DatetimeIndex(pd.to_datetime(cal), name="date")
    peers = [f"PEER{i}" for i in range(7)]
    syms = ["NVDA", "GOOGL", *peers, "JUNK"]

    # Split 10:1 for NVDA on 2024-06-10 (between cutoff 1 = 2021-06-30 and cutoff 2 = 2024-06-28!)
    splits_df = pd.DataFrame(
        [
            {"date": date(2021, 7, 20), "symbol": "NVDA", "numerator": 4.0, "denominator": 1.0, "spin": False},
            {"date": date(2024, 6, 10), "symbol": "NVDA", "numerator": 10.0, "denominator": 1.0, "spin": False},
        ]
    )
    cum_sp = build_causal_split_cum_factor(splits_df, cal, syms)
    # Build unadjusted raw closes consistent with splits
    rc_dict = {
        "NVDA": 400.0 / cum_sp["NVDA"].to_numpy(),
        "GOOGL": np.full(len(cal), 150.0),
        "JUNK": np.full(len(cal), 20.0),
    }
    for p in peers:
        rc_dict[p] = np.full(len(cal), 100.0)
    raw_close = pd.DataFrame(rc_dict, index=cal_idx)[syms]

    cik_rows = [
        {"symbol": "NVDA", "cik": "0001045810", "from": "2016-01-01", "to": "2026-12-31"},
        {"symbol": "GOOGL", "cik": "0001652044", "from": "2016-01-01", "to": "2026-12-31"},
        {"symbol": "JUNK", "cik": "0009999999", "from": "2016-01-01", "to": "2026-12-31"},
    ]
    for i, p in enumerate(peers):
        cik_rows.append({"symbol": p, "cik": f"000800000{i}", "from": "2016-01-01", "to": "2026-12-31"})
    ciks_df = pd.DataFrame(cik_rows)

    # Construct multi-year quarterly/annual SEC filings for NVDA (profitable compounder + buybacks)
    # and JUNK (cash-burning + heavy share dilution + rising debt + poor accruals)
    fin_rows: list[dict] = []
    sc_rows: list[dict] = []
    for yr in range(2019, 2026):
        avail_fy = pd.Timestamp(f"{yr}-03-15 21:30:00")
        end_fy = date(yr - 1, 12, 31)
        # Raw share basis for NVDA matches splits up to end_fy
        sp_mult = 1.0
        if end_fy >= date(2021, 7, 20):
            sp_mult *= 4.0
        if end_fy >= date(2024, 6, 10):
            sp_mult *= 10.0
        # 3% annual buyback shrinkage
        nvda_raw_shares = 1.0e9 * ((0.97) ** (yr - 2019)) * sp_mult

        for item, val, unit, span in [
            ("revenue", 4.0e10 * (1.15 ** (yr - 2019)), "USD", "FY"),
            ("operating_income", 1.6e10 * (1.20 ** (yr - 2019)), "USD", "FY"),
            ("net_income", 1.4e10 * (1.20 ** (yr - 2019)), "USD", "FY"),
            ("operating_cash_flow", 1.8e10 * (1.20 ** (yr - 2019)), "USD", "FY"),
            ("capex", 2.0e9, "USD", "FY"),
            ("buybacks", 1.2e10, "USD", "FY"),
            ("stock_issuance", 5.0e8, "USD", "FY"),
            ("dividends_paid", 4.0e8, "USD", "FY"),
            ("stock_comp", 1.0e9, "USD", "FY"),
            ("total_assets", 8.0e10, "USD", "I"),
            ("total_liabilities", 2.5e10, "USD", "I"),
            ("stockholders_equity", 5.5e10, "USD", "I"),
            ("cash", 2.0e10, "USD", "I"),
            ("debt", 1.0e10, "USD", "I"),
            ("shares_outstanding", nvda_raw_shares, "shares", "I"),
        ]:
            fin_rows.append(
                {
                    "cik": "0001045810", "item": item, "start": date(yr - 1, 1, 1), "end": end_fy,
                    "value": val, "unit": unit, "form": "10-K", "accn": f"NVDA-{yr}",
                    "available": avail_fy, "span": span,
                }
            )

        # GOOGL: dual-class shares come from share_classes/us (no shares_outstanding in financials/us)
        for item, val, unit, span in [
            ("revenue", 2.0e11, "USD", "FY"),
            ("operating_income", 6.0e10, "USD", "FY"),
            ("net_income", 5.0e10, "USD", "FY"),
            ("operating_cash_flow", 7.0e10, "USD", "FY"),
            ("capex", 2.0e10, "USD", "FY"),
            ("buybacks", 5.0e10, "USD", "FY"),
            ("total_assets", 3.0e11, "USD", "I"),
            ("total_liabilities", 8.0e10, "USD", "I"),
            ("cash", 1.0e11, "USD", "I"),
            ("debt", 1.5e10, "USD", "I"),
        ]:
            fin_rows.append(
                {
                    "cik": "0001652044", "item": item, "start": date(yr - 1, 1, 1), "end": end_fy,
                    "value": val, "unit": unit, "form": "10-K", "accn": f"GOOG-{yr}",
                    "available": avail_fy, "span": span,
                }
            )
        sc_rows.append(
            {
                "cik": "0001652044", "accn": f"GOOG-{yr}", "form": "10-K", "available": avail_fy,
                "class": "A", "counted": end_fy, "shares": 6.0e9 * (0.96 ** (yr - 2019)), "eps": 5.0, "symbol": "GOOGL",
            }
        )
        sc_rows.append(
            {
                "cik": "0001652044", "accn": f"GOOG-{yr}", "form": "10-K", "available": avail_fy,
                "class": "C", "counted": end_fy, "shares": 6.0e9 * (0.96 ** (yr - 2019)), "eps": 5.0, "symbol": "GOOG",
            }
        )

        # Healthy peers so cross-sectional 15% tail is well-defined (10 stocks total)
        for pi in range(7):
            for item, val, unit, span in [
                ("revenue", 3.0e10, "USD", "FY"),
                ("operating_income", 6.0e9, "USD", "FY"),
                ("net_income", 4.5e9, "USD", "FY"),
                ("operating_cash_flow", 6.5e9, "USD", "FY"),
                ("capex", 1.0e9, "USD", "FY"),
                ("buybacks", 2.0e9, "USD", "FY"),
                ("total_assets", 5.0e10, "USD", "I"),
                ("total_liabilities", 2.0e10, "USD", "I"),
                ("cash", 8.0e9, "USD", "I"),
                ("debt", 8.0e9, "USD", "I"),
                ("shares_outstanding", 5.0e8 * (0.98 ** (yr - 2019)), "shares", "I"),
            ]:
                fin_rows.append(
                    {
                        "cik": f"000800000{pi}", "item": item, "start": date(yr - 1, 1, 1), "end": end_fy,
                        "value": val, "unit": unit, "form": "10-K", "accn": f"P{pi}-{yr}",
                        "available": avail_fy, "span": span,
                    }
                )

        # JUNK: negative FCF, negative operating margin, +15% annual dilution, rising high debt, bloated NOA
        for item, val, unit, span in [
            ("revenue", 5.0e9, "USD", "FY"),
            ("operating_income", -1.5e9, "USD", "FY"),
            ("net_income", -1.8e9, "USD", "FY"),
            ("operating_cash_flow", -1.2e9, "USD", "FY"),
            ("capex", 5.0e8, "USD", "FY"),
            ("buybacks", 0.0, "USD", "FY"),
            ("stock_issuance", 1.5e9, "USD", "FY"),
            ("total_assets", 2.0e10 + 3.0e9 * (yr - 2019), "USD", "I"),
            ("total_liabilities", 1.6e10 + 2.6e9 * (yr - 2019), "USD", "I"),
            ("cash", 5.0e8, "USD", "I"),
            ("debt", 1.3e10 + 2.5e9 * (yr - 2019), "USD", "I"),
            ("shares_outstanding", 5.0e8 * (1.15 ** (yr - 2019)), "shares", "I"),
        ]:
            fin_rows.append(
                {
                    "cik": "0009999999", "item": item, "start": date(yr - 1, 1, 1), "end": end_fy,
                    "value": val, "unit": unit, "form": "10-K", "accn": f"JUNK-{yr}",
                    "available": avail_fy, "span": span,
                }
            )

    fin_df = pd.DataFrame(fin_rows)
    sc_df = pd.DataFrame(sc_rows)
    shares_df = pd.DataFrame(columns=["symbol", "available", "shares", "counted"])

    # Dividends: 1 valid announced ordinary + 1 special + 1 NULL announce_date (MUST BE IGNORED!)
    div_df = pd.DataFrame(
        [
            {"date": date(2021, 5, 25), "symbol": "NVDA", "dividend": 0.40, "special": False, "announce_date": date(2021, 5, 10), "pay_date": date(2021, 6, 15)},
            {"date": date(2022, 4, 20), "symbol": "NVDA", "dividend": 2.00, "special": True, "announce_date": date(2022, 4, 1), "pay_date": date(2022, 5, 1)},
            {"date": date(2021, 8, 10), "symbol": "JUNK", "dividend": 5.00, "special": True, "announce_date": None, "pay_date": date(2021, 8, 25)},
        ]
    )

    full = build_shareholder_yield_fcf_features(
        fin_df, ciks_df, sc_df, shares_df, div_df, splits_df, raw_close, cal, syms
    )

    # 1. Verify NO same-day jump on filing date (2021-03-15); takes effect ONLY on 2021-03-16!
    assert np.isclose(
        full["pit_fcf_conversion"].loc[pd.Timestamp("2021-03-15"), "NVDA"],
        full["pit_fcf_conversion"].loc[pd.Timestamp("2021-03-12"), "NVDA"],
        equal_nan=True,
    )
    assert np.isfinite(full["pit_fcf_conversion"].loc[pd.Timestamp("2021-03-16"), "NVDA"])

    # 2. Verify special dividend strictly gated by next_td(announce_date = 2022-04-01 -> 2022-04-04)!
    assert float(full["pit_special_div_decay_60d"].loc[pd.Timestamp("2022-04-01"), "NVDA"]) == 0.0
    assert float(full["pit_special_div_decay_60d"].loc[pd.Timestamp("2022-04-04"), "NVDA"]) > 0.0
    # JUNK dividend with announce_date=None MUST stay 0.0 (zero ex-date leak!)
    assert float(full["pit_special_div_decay_60d"]["JUNK"].max()) == 0.0

    # 3. Verify split neutrality across NVDA 4:1 (2021-07-20) and 10:1 (2024-06-10) splits:
    #    pit_net_buyback_yield_shares stays near +0.0305 (-log(0.97)), NEVER jumps by -log(10) = -2.30!
    bb_2025 = float(full["pit_net_buyback_yield_shares"].loc[pd.Timestamp("2025-04-01"), "NVDA"])
    assert np.isclose(bb_2025, -np.log(0.97), atol=1e-3), f"Split broke buyback yield: {bb_2025}"
    #    GOOGL dual-class shares aggregated cleanly -> +4.08% buyback yield (-log(0.96))
    bb_goog = float(full["pit_net_buyback_yield_shares"].loc[pd.Timestamp("2023-04-03"), "GOOGL"])
    assert np.isclose(bb_goog, -np.log(0.96), atol=1e-3), f"Dual-class buyback error: {bb_goog}"

    # 4. Verify one-sided quality veto v2: NVDA (profitable) gets 0, JUNK gets veto == 1.0!
    assert float(full["pit_fragile_score_v2"].loc[pd.Timestamp("2023-06-01"), "NVDA"]) == 0.0
    assert float(full["pit_quality_veto_v2"].loc[pd.Timestamp("2023-06-01"), "NVDA"]) == 0.0
    assert float(full["pit_quality_veto_v2"].loc[pd.Timestamp("2023-06-01"), "JUNK"]) == 1.0

    # 5. DUAL-CUTOFF TRUNCATION INVARIANCE (`2021-06-30` and `2024-06-28`): max_abs_diff == 0.0!
    for cut in DUAL_CUTOFF_DATES:
        cal_tr = [d for d in cal if d <= cut]
        cal_tr_idx = pd.DatetimeIndex(pd.to_datetime(cal_tr), name="date")
        trunc = build_shareholder_yield_fcf_features(
            fin_df, ciks_df, sc_df, shares_df, div_df, splits_df,
            raw_close.loc[cal_tr_idx], cal_tr, syms, cutoff_date=cut,
        )
        for col in (*FG_SHAREHOLDER_YIELD_FCF_COLS, "pit_fragile_score_v2", "pit_quality_veto_v2"):
            a = full[col].loc[cal_tr_idx].to_numpy(dtype=np.float64)
            b = trunc[col].to_numpy(dtype=np.float64)
            assert (np.isfinite(a) == np.isfinite(b)).all(), f"NaN mask drift at {cut} in {col}"
            m = np.isfinite(a)
            if m.any():
                max_d = float(np.max(np.abs(a[m] - b[m])))
                assert max_d == 0.0, f"Dual-cutoff drift at {cut} in {col}: {max_d}"


def test_regime_macro_d1_strict_lag_and_dual_cutoff_invariance() -> None:
    """Verify Treasury, Macro, Crypto UTC & ETF regime panel is strictly D-1 and cutoff-invariant."""
    cal = _calendar_spanning_dual_cutoffs()
    rng = np.random.default_rng(7)
    n = len(cal)

    tr = pd.DataFrame(
        {
            "trade_date": cal,
            "month3": np.linspace(0.1, 5.2, n),
            "month6": np.linspace(0.2, 5.1, n),
            "year1": np.linspace(0.3, 4.9, n),
            "year2": np.linspace(0.4, 4.7, n) + rng.normal(0, 0.03, n),
            "year5": np.linspace(0.8, 4.3, n) + rng.normal(0, 0.02, n),
            "year10": np.linspace(1.2, 4.2, n) + rng.normal(0, 0.02, n),
            "year30": np.linspace(1.7, 4.4, n) + rng.normal(0, 0.02, n),
        }
    )
    mc = pd.DataFrame(
        [
            {"datetime": pd.Timestamp(f"{yr}-{m:02d}-14 13:30:00"), "cpi_yoy": 2.0 + 0.3 * (yr - 2020),
             "core_cpi_yoy": 2.1, "unemployment": 4.0, "nonfarm_payrolls": 200.0, "jobless_claims": 220.0, "fed_rate": 0.25 + (yr - 2020)}
            for yr in range(2020, 2026) for m in (1, 4, 7, 10)
        ]
    )
    all_days = pd.date_range("2020-01-01", "2025-06-30", freq="D")
    btc = pd.DataFrame(
        {
            "coin": "BTC",
            "datetime": all_days,
            "close": 10000.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.03, len(all_days)))),
            "volume": rng.uniform(1e5, 3e5, len(all_days)),
            "taker_buy_volume": rng.uniform(5e4, 1.5e5, len(all_days)),
        }
    )
    bfund = pd.DataFrame(
        {
            "coin": "BTC",
            "datetime": all_days,
            "binance_funding_rate": rng.normal(0.0001, 0.0002, len(all_days)),
            "funding_rate": np.nan,
        }
    )

    full = build_stage5_regime_macro_d1(tr, mc, cal, crypto_1d_df=btc, crypto_funding_df=bfund)
    assert list(full.columns) == list(STAGE5_REGIME_MACRO_COLS)

    # Inject a huge shock on the very last day cal[-1]: row cal[-1] MUST NOT see it!
    tr_shock = tr.copy()
    tr_shock.iloc[-1, tr_shock.columns.get_loc("year2")] = 99.0
    btc_shock = btc.copy()
    btc_shock.iloc[-1, btc_shock.columns.get_loc("close")] = 1e9
    shocked = build_stage5_regime_macro_d1(tr_shock, mc, cal, crypto_1d_df=btc_shock, crypto_funding_df=bfund)
    assert np.allclose(full.iloc[-1].to_numpy(), shocked.iloc[-1].to_numpy(), equal_nan=True)

    # Dual-cutoff truncation invariance (`2021-06-30` and `2024-06-28`) -> max_abs_diff == 0.0!
    for cut in DUAL_CUTOFF_DATES:
        cal_tr = [d for d in cal if d <= cut]
        trunc = build_stage5_regime_macro_d1(
            tr, mc, cal_tr, crypto_1d_df=btc, crypto_funding_df=bfund, cutoff_date=cut
        )
        a = full.iloc[: len(cal_tr)].to_numpy(dtype=np.float64)
        b = trunc.to_numpy(dtype=np.float64)
        assert (np.isfinite(a) == np.isfinite(b)).all()
        m = np.isfinite(a)
        assert float(np.max(np.abs(a[m] - b[m]))) == 0.0


def test_is_screening_guard_blocks_oos_peek_and_blacklist_detector() -> None:
    """Verify hard IS_END_DATE guard blocks any >2022-12-30 screening and blacklist audit catches leaks."""
    dummy = pd.DataFrame({"date": [pd.Timestamp("2022-01-03")], "symbol": ["AAPL"], "f1": [1.0], "fwd_open_20": [0.01]})
    with pytest.raises(ValueError, match="OOS PEEK VIOLATION"):
        compute_is_ic_and_fwl_audit(dummy, dummy, dummy, dummy, ["f1"], is_end="2023-01-03")
    with pytest.raises(ValueError, match="OOS PEEK VIOLATION"):
        audit_is_macro_regime_predictors(
            pd.DataFrame({"d_ust2y_60d": [0.1]}, index=[pd.Timestamp("2022-01-03")]),
            pd.Series([400.0], index=[pd.Timestamp("2022-01-03")]),
            is_end="2024-06-28",
        )
    assert IS_END_DATE == "2022-12-30"

    # Blacklist detector catches pre-available change in fundamentals/1d/us
    f1d = pd.DataFrame(
        [
            {"datetime": pd.Timestamp("2022-01-03"), "coin": "AAPL", "revenue_ttm": 100.0, "free_cash_flow_ttm": 10.0},
            {"datetime": pd.Timestamp("2022-01-10"), "coin": "AAPL", "revenue_ttm": 120.0, "free_cash_flow_ttm": 12.0},
        ]
    )
    fin = pd.DataFrame([{"cik": "0000320193", "item": "revenue", "available": pd.Timestamp("2022-01-28 21:00:00")}])
    ciks = pd.DataFrame([{"symbol": "AAPL", "cik": "0000320193"}])
    res = audit_blacklisted_daily_tables(f1d, fin, ciks, ["AAPL"])
    assert res["before_available_changes"] == 1
    assert res["verdict"] == "BLACKLISTED_LEAK_AND_MISSING_FCF"


def test_symbol_alias_whitelist_blocks_etf_and_reused_ticker_collisions() -> None:
    """Verify ONLY verified whitelist aliases map; VB/MUB/HDB/BLKB/DOC-202402/COR-202112/GEN-202103 are rejected."""
    core = ["SIVB", "FRC", "BRK.B", "BF.B", "QVCA", "ANSS", "V", "MU", "HD", "DOC", "COR", "GEN", "BLK", "A"]
    amap_px = build_symbol_alias_map(core, include_cik_only=False)
    amap_cik = build_symbol_alias_map(core, include_cik_only=True)

    # Verified price aliases pass
    good = pd.Series(["SIVBQ", "BRK-B", "BF-B", "QVCAQ", "V", "MU", "HD", "DOC", "COR", "GEN"])
    assert canonicalize_symbol_series(good, amap_px).tolist() == [
        "SIVB", "BRK.B", "BF.B", "QVCA", "V", "MU", "HD", "DOC", "COR", "GEN",
    ]
    # Unrelated ETFs / companies / reused delist tickers MUST map to NaN (rejected!)
    bad = pd.Series([
        "VB", "MUB", "HDB", "FB", "BLKB", "AB", "JPMB", "FTRB", "FRCB",
        "DOC-202402", "COR-202112", "GEN-202103", "WTW-201904", "COHR-202206", "ANSS-202507",
    ])
    assert canonicalize_symbol_series(bad, amap_px).isna().all()
    # CIK-only verified alias ANSS-202507 maps ONLY when include_cik_only=True
    assert canonicalize_symbol_series(pd.Series(["ANSS-202507", "DOC-202402", "BLKB"]), amap_cik).tolist()[:1] == ["ANSS"]
    assert canonicalize_symbol_series(pd.Series(["DOC-202402", "BLKB"]), amap_cik).isna().all()


def test_zero_collision_and_price_consistency_gates_for_v_mu_hd_doc_cor_gen() -> None:
    """Verify collision guard raises on duplicates, 1h ignores foreign coins, and price gate catches V<-VB."""
    cal = [ts.date() for ts in pd.bdate_range("2024-01-02", "2024-03-01")]
    core_syms = ["V", "MU", "HD", "DOC", "COR", "GEN"]
    foreign_coins = ["VB", "MUB", "HDB", "DOC-202402", "COR-202112", "GEN-202103"]

    # Build 1h bars containing BOTH core stocks and colliding foreign coins
    h_clean = _make_synthetic_hourly_bars(cal, core_syms)
    h_foreign = _make_synthetic_hourly_bars(cal, foreign_coins)
    h_foreign["close"] *= 9.9
    h_foreign["volume"] *= 999.0
    h_mixed = pd.concat([h_clean, h_foreign], ignore_index=True)

    f_clean = build_hourly_flow_features(h_clean, cal, core_syms)
    f_mixed = build_hourly_flow_features(h_mixed, cal, core_syms)
    for col in FG_HOURLY_FLOW_COLS:
        a = f_clean[col].to_numpy(dtype=np.float64)
        b = f_mixed[col].to_numpy(dtype=np.float64)
        assert np.allclose(a, b, atol=0.0, equal_nan=True), f"Foreign coin polluted {col}!"

    # Duplicate (date, symbol) MUST raise ValueError (never silently keep="last")
    dup_df = pd.DataFrame(
        [
            {"date": pd.Timestamp("2024-01-02"), "symbol": "V", "close": 260.0},
            {"date": pd.Timestamp("2024-01-02"), "symbol": "V", "close": 210.0},
        ]
    )
    with pytest.raises(ValueError, match="COLLISION_GATE"):
        assert_zero_collisions(dup_df, ["date", "symbol"], "test_k1d")

    # Price consistency gate: clean passes (>=99.5%), polluted V<-VB raises ValueError!
    cal_idx = pd.DatetimeIndex(pd.to_datetime(cal), name="date")
    rng = np.random.default_rng(99)
    raw_wide = pd.DataFrame(
        {s: 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, len(cal)))) for s in core_syms},
        index=cal_idx,
    )
    apex_long = raw_wide.stack().rename("close").reset_index()
    apex_long.columns = ["date", "symbol", "close"]
    empty_sp = pd.DataFrame(columns=["date", "symbol", "numerator", "denominator", "spin"])
    empty_dv = pd.DataFrame(columns=["date", "symbol", "dividend"])

    res = validate_raw_close_price_consistency(raw_wide, apex_long, empty_sp, empty_dv, min_match_rate=0.995)
    assert res["passed"] is True
    assert res["match_rate"] == 1.0

    # Inject unrelated price series into V (simulating V<-VB pollution) -> MUST fail hard!
    polluted = raw_wide.copy()
    polluted["V"] = 200.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, len(cal))))
    with pytest.raises(ValueError, match="PRICE_CONSISTENCY_GATE"):
        validate_raw_close_price_consistency(polluted, apex_long, empty_sp, empty_dv, min_match_rate=0.995)


def test_holding_company_cik_transition_and_rejects_foreign_blkb_cik() -> None:
    """Verify BLK old->new CIK holding-co transition preserves PIT TTM while BLKB CIK is ignored."""
    cal = _calendar_spanning_dual_cutoffs()
    cal_idx = pd.DatetimeIndex(pd.to_datetime(cal), name="date")
    raw_close = pd.DataFrame({"BLK": np.full(len(cal), 800.0)}, index=cal_idx)
    ciks_df = pd.DataFrame(
        [
            {"symbol": "BLK", "cik": "0001364742", "from": "2016-01-04", "to": "2024-11-06"},
            {"symbol": "BLK", "cik": "0002012383", "from": "2024-11-07", "to": "2026-12-23"},
            # Foreign company BLKB (Blackbaud) MUST NEVER map to BLK!
            {"symbol": "BLKB", "cik": "0001280058", "from": "2016-01-04", "to": "2026-12-23"},
        ]
    )
    fin_rows = []
    # Old BLK CIK files 2020..2023 FY; new BLK CIK files 2024 FY on 2025-02-20; BLKB files huge bogus negative cash flow
    for yr in range(2020, 2026):
        cik_blk = "0001364742" if yr <= 2024 else "0002012383"
        av = pd.Timestamp(f"{yr}-02-20 21:00:00")
        end_d = date(yr - 1, 12, 31)
        for item, val, unit, span in [
            ("operating_cash_flow", 5.0e9, "USD", "FY"),
            ("capex", 3.0e8, "USD", "FY"),
            ("net_income", 5.5e9, "USD", "FY"),
            ("total_assets", 1.2e11, "USD", "I"),
            ("total_liabilities", 8.0e10, "USD", "I"),
            ("shares_outstanding", 1.5e8 * (0.98 ** (yr - 2020)), "shares", "I"),
        ]:
            fin_rows.append(
                {"cik": cik_blk, "item": item, "start": date(yr - 1, 1, 1), "end": end_d,
                 "value": val, "unit": unit, "form": "10-K", "accn": f"BLK-{yr}", "available": av, "span": span}
            )
        # Bogus BLKB filing with massive negative OCF & dilution
        for item, val, unit, span in [
            ("operating_cash_flow", -9.9e10, "USD", "FY"),
            ("total_assets", 1.0e9, "USD", "I"),
            ("shares_outstanding", 5.0e7 * (2.0 ** (yr - 2020)), "shares", "I"),
        ]:
            fin_rows.append(
                {"cik": "0001280058", "item": item, "start": date(yr - 1, 1, 1), "end": end_d,
                 "value": val, "unit": unit, "form": "10-K", "accn": f"BLKB-{yr}", "available": av, "span": span}
            )
    fin_df = pd.DataFrame(fin_rows)
    empty_sc = pd.DataFrame(columns=["cik", "accn", "form", "available", "class", "counted", "shares", "eps", "symbol"])
    empty_sh = pd.DataFrame(columns=["symbol", "available", "shares", "counted"])
    empty_dv = pd.DataFrame(columns=["date", "symbol", "dividend", "special", "announce_date", "pay_date"])
    empty_sp = pd.DataFrame(columns=["date", "symbol", "numerator", "denominator", "spin"])

    res = build_shareholder_yield_fcf_features(
        fin_df, ciks_df, empty_sc, empty_sh, empty_dv, empty_sp, raw_close, cal, ["BLK"]
    )
    # 1. BLKB negative OCF NEVER contaminates BLK (FCF yield stays positive ~4% across the reorg!)
    assert float(res["pit_fcf_yield_v2"].loc[pd.Timestamp("2023-06-01"), "BLK"]) > 0.03
    assert float(res["pit_fcf_yield_v2"].loc[pd.Timestamp("2025-04-01"), "BLK"]) > 0.03
    # 2. Buyback shrinkage (-log(0.98) ~= +0.0202) stays continuous across the 2024-11-06 old->new CIK handoff!
    bb_post = float(res["pit_net_buyback_yield_shares"].loc[pd.Timestamp("2025-04-01"), "BLK"])
    assert np.isclose(bb_post, -np.log(0.98), atol=1e-3)


def test_quality_veto_v2_cross_sectional_rank_respects_pit_univ_mask() -> None:
    """[M-4] Future index entrants (wide_univ_mask == False) must NEVER enter historical
    cross-sectional percentile denominators for pit_fragile_score_v2 / pit_quality_veto_v2.
    """
    cal = [d.date() for d in pd.bdate_range("2021-01-04", "2021-06-30")]
    cal_idx = pd.DatetimeIndex(pd.to_datetime(cal), name="date")
    active_syms = [f"ACT{i}" for i in range(6)]
    future_syms = [f"FUT{i}" for i in range(6)]
    all_syms = active_syms + future_syms

    ciks_rows = [
        {"cik": f"{1000 + i:010d}", "symbol": s, "from": date(2015, 1, 1), "to": date(2026, 12, 31)}
        for i, s in enumerate(all_syms)
    ]
    ciks_df = pd.DataFrame(ciks_rows)
    raw_close = pd.DataFrame(100.0, index=cal_idx, columns=all_syms)

    def _make_fin(future_ocf: float) -> pd.DataFrame:
        rows = []
        av = pd.Timestamp("2021-02-15 21:00:00")
        for i, s in enumerate(all_syms):
            cik = f"{1000 + i:010d}"
            is_fut = s.startswith("FUT")
            # ACT0 is distressed (negative FCF & negative op_inc); ACT1..ACT5 are healthy
            if s == "ACT0":
                ocf, op_inc, rev, debt = -2.0e9, -1.5e9, 1.0e10, 9.0e10
            elif is_fut:
                ocf, op_inc, rev, debt = future_ocf, future_ocf, 1.0e10, 1.0e9
            else:
                ocf, op_inc, rev, debt = (1.0 + i) * 1.0e9, (1.0 + i) * 1.0e9, 1.0e10, 1.0e10
            for item, val, unit, span in [
                ("operating_cash_flow", ocf, "USD", "FY"),
                ("capex", 1.0e8, "USD", "FY"),
                ("net_income", op_inc, "USD", "FY"),
                ("operating_income", op_inc, "USD", "FY"),
                ("revenue", rev, "USD", "FY"),
                ("total_assets", 1.0e11, "USD", "I"),
                ("total_liabilities", 5.0e10, "USD", "I"),
                ("cash", 5.0e9, "USD", "I"),
                ("debt", debt, "USD", "I"),
                ("shares_outstanding", 1.0e9, "shares", "I"),
            ]:
                rows.append(
                    {
                        "cik": cik,
                        "item": item,
                        "start": date(2020, 1, 1),
                        "end": date(2020, 12, 31),
                        "value": val,
                        "unit": unit,
                        "form": "10-K",
                        "accn": f"{s}-2020",
                        "available": av,
                        "span": span,
                    }
                )
        return pd.DataFrame(rows)

    empty_sc = pd.DataFrame(columns=["cik", "accn", "form", "available", "class", "counted", "shares", "eps", "symbol"])
    empty_sh = pd.DataFrame(columns=["symbol", "available", "shares", "counted"])
    empty_dv = pd.DataFrame(columns=["date", "symbol", "dividend", "special", "announce_date", "pay_date"])
    empty_sp = pd.DataFrame(columns=["date", "symbol", "numerator", "denominator", "spin"])

    univ_mask = pd.DataFrame(False, index=cal_idx, columns=all_syms, dtype=bool)
    univ_mask[active_syms] = True

    res_a = build_shareholder_yield_fcf_features(
        _make_fin(-5.0e9), ciks_df, empty_sc, empty_sh, empty_dv, empty_sp,
        raw_close, cal, all_syms, wide_univ_mask=univ_mask,
    )
    res_b = build_shareholder_yield_fcf_features(
        _make_fin(+5.0e10), ciks_df, empty_sc, empty_sh, empty_dv, empty_sp,
        raw_close, cal, all_syms, wide_univ_mask=univ_mask,
    )

    check_dt = pd.Timestamp("2021-04-01")
    for col in ("pit_fragile_score_v2", "pit_quality_veto_v2"):
        a_vals = res_a[col].loc[check_dt, active_syms].to_numpy(dtype=np.float64)
        b_vals = res_b[col].loc[check_dt, active_syms].to_numpy(dtype=np.float64)
        assert np.array_equal(a_vals, b_vals), f"{col} changed when non-constituent FUT stocks were perturbed!"

