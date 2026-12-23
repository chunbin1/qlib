"""PIT, Zero-Lookahead & Truncation-Invariance Tests for AlphaPilot US Stage-4 Module."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from us_data_hub.v1.alphapilot_us import (
    FG_INSIDER_COLS,
    FG_SUE_COLS,
    FG_TRADESIZE_COLS,
    apply_causal_split_adjustment,
    audit_macro_timestamps,
    build_earnings_sue_features,
    build_insider_features,
    build_one_sided_quality_veto,
    build_tradesize_features_from_wide,
    build_treasury_macro_d1,
    compute_delisting_aware_fwd_open,
    is_eligible_common_stock_symbol,
    next_td_strictly_after,
)


def _sample_calendar(n: int = 80) -> list[date]:
    return [ts.date() for ts in pd.bdate_range("2024-01-02", periods=n)]


def test_insider_strict_filing_date_lag_and_ignores_transaction_date() -> None:
    cal = _sample_calendar(30)
    # Filing on cal[5] with transaction_date 10 days earlier (cal[0])
    # Must NOT appear on cal[0]..cal[5]; must take effect ONLY starting cal[6]!
    ins = pd.DataFrame(
        [
            {
                "symbol": "NVDA",
                "filing_date": cal[5],
                "transaction_date": cal[0],
                "code": "P",
                "shares": 10000.0,
                "price": 100.0,
                "owner_cik": "0001",
                "owner": "Jensen Huang",
                "officer": True,
                "director": True,
                "title": "President and CEO",
            },
            {
                "symbol": "NVDA",
                "filing_date": cal[5],
                "transaction_date": cal[1],
                "code": "P",
                "shares": 5000.0,
                "price": 100.0,
                "owner_cik": "0002",
                "owner": "Colette Kress",
                "officer": True,
                "director": False,
                "title": "EVP and CFO",
            },
            # Future filing on cal[20] must not affect dates <= cal[15]
            {
                "symbol": "NVDA",
                "filing_date": cal[20],
                "transaction_date": cal[19],
                "code": "P",
                "shares": 2000.0,
                "price": 120.0,
                "owner_cik": "0003",
                "owner": "Director Three",
                "officer": False,
                "director": True,
                "title": "Director",
            },
        ]
    )
    full = build_insider_features(ins, cal, ["NVDA"])
    # Zero same-day match on filing_date cal[5] and earlier
    assert (full["ins_buy_owners_60d"]["NVDA"].iloc[:6] == 0.0).all()
    # Takes effect on next_td(cal[5]) == cal[6] with 2 unique buyers (Cluster Buy)
    assert full["ins_buy_owners_60d"]["NVDA"].iloc[6] == 2.0
    assert full["ins_cluster_buy_60d"]["NVDA"].iloc[6] == 1.0
    assert full["ins_csuite_buy_60d"]["NVDA"].iloc[6] > 0.0

    # Strict truncation invariance at cutoff = cal[15]
    trunc = build_insider_features(ins, cal[:16], ["NVDA"], cutoff_date=cal[15])
    for k in FG_INSIDER_COLS:
        diff = np.nanmax(np.abs(full[k]["NVDA"].iloc[:16].to_numpy() - trunc[k]["NVDA"].to_numpy()))
        assert diff == 0.0


def test_insider_clean_rules_batch_dedup_see_remarks_min25k_and_fresh_decay_pit() -> None:
    """Verify all 5 clean-insider rules + strict PIT truncation invariance (max_diff == 0.0)."""
    cal = _sample_calendar(90)
    rows = [
        # 1. SPG-style batch plan: 3 non-officer directors buying same tx_date & rounded price -> ALL excluded
        {
            "symbol": "SPG", "filing_date": cal[4], "transaction_date": cal[3], "code": "P",
            "shares": 1000.0, "price": 100.001, "owner_cik": "D1", "owner": "Dir 1",
            "officer": False, "director": True, "direct": True, "title": "Director",
        },
        {
            "symbol": "SPG", "filing_date": cal[4], "transaction_date": cal[3], "code": "P",
            "shares": 1200.0, "price": 100.004, "owner_cik": "D2", "owner": "Dir 2",
            "officer": False, "director": True, "direct": True, "title": "Chairman",
        },
        {
            "symbol": "SPG", "filing_date": cal[4], "transaction_date": cal[3], "code": "P",
            "shares": 1500.0, "price": 99.999, "owner_cik": "D3", "owner": "Dir 3",
            "officer": False, "director": True, "direct": True, "title": None,
        },
        # 2. ROL-style affiliated-entity double count: same (sym, tx_date, round(price,2), shares)
        #    Direct officer row MUST win over indirect non-officer entity, counted ONCE ($200k, not $400k)
        {
            "symbol": "ROL", "filing_date": cal[5], "transaction_date": cal[4], "code": "P",
            "shares": 2000.0, "price": 100.00, "owner_cik": "T1", "owner": "Rollins Trust",
            "officer": False, "director": False, "direct": False, "title": None,
        },
        {
            "symbol": "ROL", "filing_date": cal[5], "transaction_date": cal[4], "code": "P",
            "shares": 2000.0, "price": 100.00, "owner_cik": "O1", "owner": "Exec Rollins",
            "officer": True, "director": True, "direct": True, "title": "See Remarks",
        },
        # 3. ETN/CRH/BRK.B-style "See Remarks" officer + symbolic <$25k noise buy
        #    a) $10k symbolic buy MUST be ignored
        {
            "symbol": "ETN", "filing_date": cal[3], "transaction_date": cal[2], "code": "P",
            "shares": 50.0, "price": 200.0, "owner_cik": "E0", "owner": "Small Buyer",
            "officer": True, "director": False, "direct": True, "title": "See Remarks",
        },
        #    b) $200k pure officer buy with title="See Remarks" MUST be detected & trigger fresh decay!
        {
            "symbol": "ETN", "filing_date": cal[10], "transaction_date": cal[9], "code": "P",
            "shares": 1000.0, "price": 200.0, "owner_cik": "E1", "owner": "True Exec",
            "officer": True, "director": False, "direct": True, "title": "See Remarks below.",
        },
        #    c) Future filing on cal[40] (after cutoff=cal[30]) to verify strict truncation invariance
        {
            "symbol": "ETN", "filing_date": cal[40], "transaction_date": cal[39], "code": "P",
            "shares": 1500.0, "price": 200.0, "owner_cik": "E2", "owner": "Future Exec",
            "officer": True, "director": False, "direct": True, "title": "CFO",
        },
        # 4. Mixed buy+sell symbol (MIX): insider sell on cal[8], then officer $300k buy on cal[12]
        #    -> ins_csuite_buy_60d discounted by 0.5; ins_officer_fresh_buy_decay MUST stay 0.0 (not pure buy!)
        {
            "symbol": "MIX", "filing_date": cal[8], "transaction_date": cal[7], "code": "S",
            "shares": 1000.0, "price": 100.0, "owner_cik": "M0", "owner": "Seller",
            "officer": False, "director": True, "direct": True, "title": "Director",
        },
        {
            "symbol": "MIX", "filing_date": cal[12], "transaction_date": cal[11], "code": "P",
            "shares": 3000.0, "price": 100.0, "owner_cik": "M1", "owner": "Exec Buyer",
            "officer": True, "director": False, "direct": True, "title": "See Remarks",
        },
        # 5. Cross-filing-date duplicate + cross-filing-date batch test for strict causal truncation invariance:
        #    Two directors file on cal[15], 3rd director files on cal[35] (> cutoff cal[30])
        {
            "symbol": "XFD", "filing_date": cal[15], "transaction_date": cal[14], "code": "P",
            "shares": 500.0, "price": 100.0, "owner_cik": "X1", "owner": "Dir X1",
            "officer": False, "director": True, "direct": True, "title": "Director",
        },
        {
            "symbol": "XFD", "filing_date": cal[15], "transaction_date": cal[14], "code": "P",
            "shares": 600.0, "price": 100.0, "owner_cik": "X2", "owner": "Dir X2",
            "officer": False, "director": True, "direct": True, "title": "Director",
        },
        {
            "symbol": "XFD", "filing_date": cal[35], "transaction_date": cal[14], "code": "P",
            "shares": 700.0, "price": 100.0, "owner_cik": "X3", "owner": "Dir X3",
            "officer": False, "director": True, "direct": True, "title": "Director",
        },
    ]
    ins = pd.DataFrame(rows)
    syms = ["SPG", "ROL", "ETN", "MIX", "XFD"]
    full = build_insider_features(ins, cal, syms, clean_mode=True)

    # SPG: batch plan of 3 non-officer directors -> completely filtered (0 buyers, 0 net dollar, 0 decay)
    assert float(full["ins_buy_owners_60d"]["SPG"].max()) == 0.0
    assert float(full["ins_csuite_buy_60d"]["SPG"].max()) == 0.0
    assert float(full["ins_net_dollar_to_dv_90d"]["SPG"].abs().max()) == 0.0
    assert float(full["ins_officer_fresh_buy_decay"]["SPG"].max()) == 0.0

    # ROL: deduplicated to 1 officer buyer with $200k (NOT $400k!), effective at next_td(cal[5]) == cal[6]
    assert full["ins_buy_owners_60d"]["ROL"].iloc[5] == 0.0
    assert full["ins_buy_owners_60d"]["ROL"].iloc[6] == 1.0
    assert np.isclose(full["ins_csuite_buy_60d"]["ROL"].iloc[6], np.log1p(200_000.0), atol=1e-4)
    assert np.isclose(full["ins_net_dollar_to_dv_90d"]["ROL"].iloc[6], np.log1p(200_000.0), atol=1e-4)

    # ETN: <$25k buy on cal[3] ignored; "See Remarks" $200k officer buy on cal[10] effective ONLY at cal[11]
    assert (full["ins_buy_owners_60d"]["ETN"].iloc[:11] == 0.0).all()
    assert full["ins_buy_owners_60d"]["ETN"].iloc[11] == 1.0
    assert np.isclose(full["ins_csuite_buy_60d"]["ETN"].iloc[11], np.log1p(200_000.0), atol=1e-4)
    # Fresh buy decay: impulse log1p(2.0) at idx=11, decays by exp(-age/15.0), and cleanly zeros stale tail
    expected_imp = np.log1p(200_000.0 / 1e5)
    assert full["ins_officer_fresh_buy_decay"]["ETN"].iloc[10] == 0.0
    assert np.isclose(full["ins_officer_fresh_buy_decay"]["ETN"].iloc[11], expected_imp, atol=1e-5)
    assert np.isclose(
        full["ins_officer_fresh_buy_decay"]["ETN"].iloc[26],
        expected_imp * np.exp(-15.0 / 15.0),
        atol=1e-5,
    )
    # ROL $200k impulse at idx=6 must decay below zero-floor (0.01) to exact 0.0 by idx=85 (age=79td)
    assert full["ins_officer_fresh_buy_decay"]["ROL"].iloc[85] == 0.0

    # MIX: trailing 60d sell exists -> ins_csuite_buy_60d discounted by 0.5 & fresh_buy_decay == 0.0
    assert full["ins_buy_owners_60d"]["MIX"].iloc[13] == 1.0
    assert np.isclose(full["ins_csuite_buy_60d"]["MIX"].iloc[13], 0.5 * np.log1p(300_000.0), atol=1e-4)
    assert full["ins_officer_fresh_buy_decay"]["MIX"].iloc[13] == 0.0

    # Strict PIT truncation invariance at cutoff = cal[30] across ALL symbols & ALL FG_INSIDER_COLS
    trunc = build_insider_features(ins, cal[:31], syms, cutoff_date=cal[30], clean_mode=True)
    for k in FG_INSIDER_COLS:
        a = full[k].iloc[:31].to_numpy(dtype=np.float64)
        b = trunc[k].to_numpy(dtype=np.float64)
        max_diff = float(np.nanmax(np.abs(a - b)))
        assert max_diff == 0.0, f"PIT truncation drift in {k}: {max_diff}"

    # Verify default (`clean_mode=False`) strictly preserves legacy production distribution
    legacy = build_insider_features(ins, cal, syms)
    # SPG 3 non-officer directors are retained under legacy mode (3 buyers, not 0)
    assert legacy["ins_buy_owners_60d"]["SPG"].iloc[5] == 3.0
    # ROL affiliated pair is NOT deduplicated under legacy mode (2 buyers, $400k net)
    assert legacy["ins_buy_owners_60d"]["ROL"].iloc[6] == 2.0
    # ETN "See Remarks" officer is missed by legacy regex (`ins_csuite_buy_60d == 0.0`) and <$25k buy is counted at cal[4]
    assert legacy["ins_buy_owners_60d"]["ETN"].iloc[4] == 1.0
    assert float(legacy["ins_csuite_buy_60d"]["ETN"].iloc[11]) == 0.0
    legacy_trunc = build_insider_features(ins, cal[:31], syms, cutoff_date=cal[30])
    for k in FG_INSIDER_COLS:
        a = legacy[k].iloc[:31].to_numpy(dtype=np.float64)
        b = legacy_trunc[k].to_numpy(dtype=np.float64)
        assert float(np.nanmax(np.abs(a - b))) == 0.0


def test_earnings_sue_next_td_effective_and_split_invariant() -> None:
    cal = _sample_calendar(120)
    # Simulate NVDA pre-split (5.80 vs 5.14) and post-10:1-split (0.65 vs 0.60)
    earn = pd.DataFrame(
        [
            {"date": cal[10], "symbol": "NVDA", "eps": 4.00, "eps_consensus": 3.50, "analysts": 12},
            {"date": cal[40], "symbol": "NVDA", "eps": 5.80, "eps_consensus": 5.14, "analysts": 14},
            {"date": cal[75], "symbol": "NVDA", "eps": 0.65, "eps_consensus": 0.60, "analysts": 14},
        ]
    )
    full = build_earnings_sue_features(earn, cal, ["NVDA"])
    # On earnings day cal[10], still NaN (same_day_match == 0.0); effective at cal[11]
    assert np.isnan(full["sue_raw"]["NVDA"].iloc[10])
    assert np.isfinite(full["sue_raw"]["NVDA"].iloc[11])
    assert full["earn_beat_streak"]["NVDA"].iloc[11] == 1.0
    # On second earnings day cal[40], streak is still 1.0; jumps to 2.0 on cal[41]
    assert full["earn_beat_streak"]["NVDA"].iloc[40] == 1.0
    assert full["earn_beat_streak"]["NVDA"].iloc[41] == 2.0
    # Post-split beat at cal[75] stays positive and well-scaled (no 10x distortion)
    assert full["sue_raw"]["NVDA"].iloc[76] > 0.05
    assert full["sue_std_8q"]["NVDA"].iloc[76] > 0.5
    assert full["earn_beat_streak"]["NVDA"].iloc[76] == 3.0

    # Truncation invariance at cutoff = cal[50]
    trunc = build_earnings_sue_features(earn, cal[:51], ["NVDA"], cutoff_date=cal[50])
    for k in FG_SUE_COLS:
        a = full[k]["NVDA"].iloc[:51].to_numpy(dtype=np.float64)
        b = trunc[k]["NVDA"].to_numpy(dtype=np.float64)
        assert (np.isfinite(a) == np.isfinite(b)).all()
        m = np.isfinite(a)
        if m.any():
            assert np.max(np.abs(a[m] - b[m])) == 0.0


def test_tradesize_strict_d1_lag_and_truncation() -> None:
    idx = pd.bdate_range("2024-01-02", periods=90)
    rng = np.random.default_rng(42)
    dv = pd.DataFrame({"AAPL": rng.uniform(1e9, 2e9, len(idx))}, index=idx)
    tc = pd.DataFrame({"AAPL": rng.uniform(2e5, 4e5, len(idx))}, index=idx)
    ret = pd.DataFrame({"AAPL": rng.normal(0.0, 0.015, len(idx))}, index=idx)

    # Inject a massive shock on the last day idx[-1]; features at idx[-1] MUST NOT see it!
    dv_shock = dv.copy()
    dv_shock.iloc[-1, 0] = 1e12
    f_base = build_tradesize_features_from_wide(dv, tc, ret)
    f_shock = build_tradesize_features_from_wide(dv_shock, tc, ret)
    for k in FG_TRADESIZE_COLS:
        assert np.isclose(f_base[k].iloc[-1, 0], f_shock[k].iloc[-1, 0], equal_nan=True)

    # Truncation invariance at t=70
    f_trunc = build_tradesize_features_from_wide(dv.iloc[:70], tc.iloc[:70], ret.iloc[:70])
    for k in FG_TRADESIZE_COLS:
        a = f_base[k].iloc[:70, 0].to_numpy(dtype=np.float64)
        b = f_trunc[k].iloc[:, 0].to_numpy(dtype=np.float64)
        assert (np.isfinite(a) == np.isfinite(b)).all()
        m = np.isfinite(a)
        assert np.max(np.abs(a[m] - b[m])) == 0.0


def test_treasury_macro_d1_lag_and_backfill_detector() -> None:
    cal = _sample_calendar(30)
    tr = pd.DataFrame(
        [
            {
                "trade_date": cal[i],
                "month3": 5.2,
                "year2": 4.5 + 0.01 * i,
                "year5": 4.3,
                "year10": 4.4,
                "year30": 4.6,
            }
            for i in range(len(cal))
        ]
    )
    mc = pd.DataFrame(
        [
            {
                "datetime": pd.Timestamp(cal[5]) + pd.Timedelta(hours=14),
                "cpi_yoy": 3.4,
                "cpi_yoy_period": date(2023, 12, 31),
                "core_cpi_yoy": 3.9,
                "core_cpi_yoy_period": date(2023, 12, 31),
                "unemployment": 3.7,
                "unemployment_period": date(2023, 12, 31),
                "nonfarm_payrolls": 216.0,
                "nonfarm_payrolls_period": date(2023, 12, 31),
                "jobless_claims": 202.0,
                "jobless_claims_period": date(2024, 1, 1),
                "fed_rate": 5.5,
                "fed_rate_period": date(2024, 1, 10),
            }
        ]
    )
    audit = audit_macro_timestamps(mc)
    assert audit["cpi_yoy"]["is_backfilled"] is False

    tm_full = build_treasury_macro_d1(tr, mc, cal)
    # cal[0] has no prior treasury observation -> NaN; cal[1] sees cal[0]
    assert np.isnan(tm_full["ust_2y"].iloc[0])
    assert np.isclose(tm_full["ust_2y"].iloc[1], 4.5)
    # Macro released on cal[5] is NOT visible on cal[5]; visible on cal[6]
    assert np.isnan(tm_full["macro_cpi_yoy"].iloc[5])
    assert np.isclose(tm_full["macro_cpi_yoy"].iloc[6], 3.4)

    tm_trunc = build_treasury_macro_d1(tr, mc, cal[:15], cutoff_date=cal[14])
    diff = np.nanmax(np.abs(tm_full.iloc[:15].to_numpy(dtype=np.float64) - tm_trunc.to_numpy(dtype=np.float64)))
    assert diff == 0.0


def test_causal_split_adjustment_and_one_sided_quality_veto() -> None:
    idx = pd.bdate_range("2024-06-05", periods=5)
    raw_open = pd.DataFrame({"NVDA": [1200.0, 1210.0, 120.0, 122.0, 125.0]}, index=idx)
    raw_close = pd.DataFrame({"NVDA": [1205.0, 1200.0, 121.2, 124.0, 126.0]}, index=idx)
    splits = pd.DataFrame([{"date": idx[2].date(), "symbol": "NVDA", "numerator": 10.0, "denominator": 1.0}])

    adj_o, adj_c = apply_causal_split_adjustment(raw_open, raw_close, splits)
    # Split-day return: (121.2 * 10) / 1200.0 - 1 = +1.0% (NOT -89.9%!)
    ret_split_day = adj_c["NVDA"].iloc[2] / adj_c["NVDA"].iloc[1] - 1.0
    assert np.isclose(ret_split_day, 0.01, atol=1e-6)
    # Causal: prices BEFORE split date are untouched (never retroactively altered)
    assert np.isclose(adj_c["NVDA"].iloc[0], 1205.0)

    # One-sided quality veto: healthy high-growth AI stock gets 0.0; fragile junk stock gets veto=1.0
    d0 = pd.Timestamp("2024-06-05")
    rows = []
    for i in range(20):
        rows.append(
            {
                "date": d0,
                "symbol": f"GOOD_{i}",
                "pit_fcf_to_assets": 0.15 + 0.01 * i,
                "pit_accruals_quality": 0.05,
                "pit_op_margin_ttm": 0.35,
                "pit_gross_margin_stability": 0.95,
                "pit_leverage_delta": -0.02,
            }
        )
    rows.append(
        {
            "date": d0,
            "symbol": "JUNK",
            "pit_fcf_to_assets": -0.25,
            "pit_accruals_quality": -0.30,
            "pit_op_margin_ttm": -0.40,
            "pit_gross_margin_stability": 0.10,
            "pit_leverage_delta": 0.25,
        }
    )
    tm = pd.DataFrame({"d_ust2y_20d": [0.40]}, index=pd.DatetimeIndex([d0], name="date"))
    qv = build_one_sided_quality_veto(pd.DataFrame(rows), tm).set_index("symbol")
    assert qv.loc["GOOD_0", "pit_fragile_score"] == 0.0
    assert qv.loc["GOOD_0", "pit_quality_veto"] == 0.0
    assert qv.loc["JUNK", "pit_fragile_score"] == 5.0
    assert qv.loc["JUNK", "pit_quality_veto"] == 1.0
    assert np.isclose(qv.loc["JUNK", "pit_fragile_x_rate_shock"], 2.0)

    # Static common-stock filter checks (MUST retain Chapter-11 Q-suffix bankrupt stocks like SIVBQ!)
    assert is_eligible_common_stock_symbol("NVDA", "NVIDIA Corporation Common Stock", False) is True
    assert is_eligible_common_stock_symbol("SIVBQ", "SVB Financial Group Common Stock", False) is True
    assert is_eligible_common_stock_symbol("QVCAQ", "Qurate Retail, Inc.", False) is True
    assert is_eligible_common_stock_symbol("QVCPQ", "Qurate Retail Preferred Stock", False) is False
    assert is_eligible_common_stock_symbol("SPY", "SPDR S&P 500 ETF Trust", True) is False
    assert is_eligible_common_stock_symbol("XYZWW", "XYZ Corp Warrant", False) is False


def test_delisting_aware_fwd_open_distress_vs_cash_buyout() -> None:
    # 30 trading days: FRC collapses and halts at idx=10 (raw_close=3.51 < $5 -> distress haircut 0.70)
    # TWTR is bought out for cash at idx=10 (raw_close=53.70, flat -> full 1.0 settlement, no haircut)
    # AAPL trades continuously through idx=29 (active -> tail remains NaN)
    idx = pd.bdate_range("2023-04-10", periods=30)
    o = pd.DataFrame(index=idx, columns=["FRC", "TWTR", "AAPL"], dtype=np.float64)
    c = pd.DataFrame(index=idx, columns=["FRC", "TWTR", "AAPL"], dtype=np.float64)

    o["AAPL"] = 165.0
    c["AAPL"] = 166.0

    # FRC: trades days 0..10, drops from 15.0 to 3.51 on day 10, then permanently delisted (NaN)
    o.iloc[:11, 0] = [15.0, 14.8, 14.5, 14.0, 13.5, 13.0, 12.5, 10.0, 8.0, 6.0, 4.0]
    c.iloc[:11, 0] = [14.9, 14.6, 14.1, 13.6, 13.1, 12.6, 11.0, 8.2, 6.1, 4.2, 3.51]

    # TWTR: cash buyout at 53.70 on day 10, then permanently delisted
    o.iloc[:11, 1] = 53.50
    c.iloc[:11, 1] = 53.70

    fwd_map, stats = compute_delisting_aware_fwd_open(o, c, c, horizons=(5, 20, 40), distress_haircut=0.70)
    assert stats["n_delisted_symbols_settled"] == 2
    assert stats["n_distress_delisted_symbols"] == 1

    # On day t=6, entry at t+1=7 open=10.0; t+6=12 > t_last=10 -> MUST NOT be NaN!
    # Distress settlement = 3.51 * 0.70 = 2.457 -> return = 2.457 / 10.0 - 1 = -75.43%
    frc_r5 = fwd_map[5].loc[idx[6], "FRC"]
    frc_r20 = fwd_map[20].loc[idx[6], "FRC"]
    assert np.isfinite(frc_r5) and np.isclose(frc_r5, (3.51 * 0.70) / 10.0 - 1.0, atol=1e-5)
    assert np.isfinite(frc_r20) and np.isclose(frc_r20, (3.51 * 0.70) / 10.0 - 1.0, atol=1e-5)

    # TWTR cash buyout on day t=6 -> settled at 53.70 without distress haircut
    twtr_r20 = fwd_map[20].loc[idx[6], "TWTR"]
    assert np.isfinite(twtr_r20) and np.isclose(twtr_r20, 53.70 / 53.50 - 1.0, atol=1e-5)

    # Active AAPL near dataset end (t=26, t+6=32 >= 30) stays NaN
    assert np.isnan(fwd_map[5].loc[idx[26], "AAPL"])

