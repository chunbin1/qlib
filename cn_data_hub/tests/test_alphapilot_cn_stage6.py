"""PIT, Zero-Lookahead, Dual-Cutoff Truncation & Zero-OOS-Peek Tests for A-Share Stage 6 AlphaPilot."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from cn_data_hub.v2.alphapilot_cn_stage6 import (
    BLACKLISTED_CN_TABLES,
    DUAL_CUTOFF_DATES,
    FG_DYN_CLUSTER_CN_COLS,
    FG_MARGIN_CN_COLS,
    FG_PIT_CN_ORTH_COLS,
    IS_END_DATE,
    STAGE6_CN_REGIME_MACRO_COLS,
    STAGE6_CN_STOCK_ORTH_COLS,
    alphapilot_to_hub_code,
    assert_zero_collisions,
    audit_blacklisted_cn_tables,
    audit_popularity_1y_mechanism,
    build_causal_cn_split_cum_factor,
    build_dyn_cluster_and_veto_cn_features,
    build_margin_cn_features,
    build_pit_cn_orth_features,
    build_stage6_cn_regime_macro_d1,
    canonicalize_cn_symbol_series,
    compute_cn_is_ic_and_fwl_audit,
)


def _calendar_spanning_dual_cutoffs() -> list[date]:
    """Generate weekday calendar spanning 2020-01-02 through 2025-06-30 (covers both cutoffs)."""
    return [ts.date() for ts in pd.bdate_range("2020-01-02", "2025-06-30")]


def test_symbol_canonicalization_and_zero_collision_gate() -> None:
    """Verify bijective CN symbol mapping (incl. delisted) and strict collision guard."""
    assert alphapilot_to_hub_code("000001.SZ") == "SZ000001"
    assert alphapilot_to_hub_code("600519.SH") == "SH600519"
    assert alphapilot_to_hub_code("688981.SH") == "SH688981"
    assert alphapilot_to_hub_code("000005.SZ") == "SZ000005"
    assert alphapilot_to_hub_code("600146.SH") == "SH600146"
    assert alphapilot_to_hub_code("430047.BJ") == "BJ430047"
    assert alphapilot_to_hub_code("SZ000001") == "SZ000001"
    assert alphapilot_to_hub_code("INVALID") is None

    ser = pd.Series(["000001.SZ", "600519.SH", "000005.SZ", "999999.XX"])
    mapped = canonicalize_cn_symbol_series(ser, {"SZ000001", "SH600519", "SZ000005"})
    assert mapped.iloc[:3].tolist() == ["SZ000001", "SH600519", "SZ000005"]
    assert pd.isna(mapped.iloc[3])

    dup_df = pd.DataFrame(
        [
            {"date": pd.Timestamp("2024-01-02"), "code": "SZ000001", "val": 1.0},
            {"date": pd.Timestamp("2024-01-02"), "code": "SZ000001", "val": 2.0},
        ]
    )
    with pytest.raises(ValueError, match="COLLISION_GATE"):
        assert_zero_collisions(dup_df, ["date", "code"], "test_cn")


def test_blacklist_forensics_catches_pre_announced_and_snapshot_tables() -> None:
    """Verify forensic blacklist audit detects pre-announced changes and survivorship snapshots."""
    assert BLACKLISTED_CN_TABLES == ("fundamentals/1d/cn", "metrics_ttm/cn")
    f1d = pd.DataFrame(
        [
            {"datetime": pd.Timestamp("2022-01-04"), "coin": "000919.SZ", "revenue_ttm": 1e9, "free_cash_flow_ttm": np.nan},
            {"datetime": pd.Timestamp("2022-02-26"), "coin": "000919.SZ", "revenue_ttm": 1.2e9, "free_cash_flow_ttm": np.nan},
        ]
    )
    fin = pd.DataFrame(
        [{"symbol": "000919.SZ", "item": "revenue", "announced": date(2022, 3, 29), "value": 1.2e9}]
    )
    mt = pd.DataFrame(
        [{"symbol": "000001.SZ", "date": date(2026, 12, 24), "close": 11.0}]
    )
    res = audit_blacklisted_cn_tables(f1d, mt, fin)
    assert res["fundamentals_1d_cn"]["before_announced_changes"] == 1
    assert res["fundamentals_1d_cn"]["verdict"] == "BLACKLISTED_PRE_ANNOUNCED_AND_SAME_DAY_LEAK"
    assert res["metrics_ttm_cn"]["delisted_probe_present"]["000005.SZ"] is False
    assert res["metrics_ttm_cn"]["verdict"] == "BLACKLISTED_SURVIVORSHIP_SNAPSHOT_ONLY"


def test_pit_cn_orth_strict_next_td_split_neutrality_and_earnings_zero_leak() -> None:
    """Verify strict next_td(announced/announce_date/date), yjyg, shareholders, splits & dual-cutoff 0.0."""
    cal = _calendar_spanning_dual_cutoffs()
    cal_idx = pd.DatetimeIndex(pd.to_datetime(cal), name="date")
    codes = ["SH600519", "SZ000538", "SZ000005"]

    # 10转4 split (1.4x) for SZ000538 on 2022-05-05 (between cutoff 1 and cutoff 2!)
    splits_df = pd.DataFrame(
        [{"date": date(2022, 5, 5), "symbol": "000538.SZ", "numerator": 1.4, "denominator": 1.0}]
    )
    cum_sp = build_causal_cn_split_cum_factor(splits_df, cal, codes)
    raw_close = pd.DataFrame(
        {
            "SH600519": np.full(len(cal), 1600.0),
            "SZ000538": 70.0 / cum_sp["SZ000538"].to_numpy(),
            "SZ000005": np.full(len(cal), 2.5),
        },
        index=cal_idx,
    )
    circ_mv = pd.DataFrame(
        {
            "SH600519": np.full(len(cal), 2.0e12),
            "SZ000538": np.full(len(cal), 9.0e10),
            "SZ000005": np.full(len(cal), 2.5e9),
        },
        index=cal_idx,
    )

    fin_rows: list[dict] = []
    for yr in range(2020, 2026):
        ann_fy = date(yr, 3, 25)
        end_fy = date(yr - 1, 12, 31)
        st_fy = date(yr - 1, 1, 1)
        # SH600519: high FCF, high recurring NP, decreasing shareholders (accumulation -> positive!), zero dilution
        holders_mt = 200000.0 * (0.90 ** (yr - 2020))
        for item, st, val in [
            ("revenue", st_fy, 1.2e11),
            ("net_income", st_fy, 6.0e10),
            ("recurring_net_income", st_fy, 5.95e10),
            ("operating_cash_flow", st_fy, 6.8e10),
            ("capex", st_fy, 3.0e9),
            ("rnd", st_fy, 1.2e9 * (1.20 ** (yr - 2020))),
            ("total_assets", None, 2.5e11),
            ("debt", None, 1.0e8),
            ("cash", None, 6.0e10),
            ("current_assets", None, 2.0e11),
            ("current_liabilities", None, 4.0e10),
            ("shares_outstanding", None, 1.256e9),
            ("shareholders", None, holders_mt),
        ]:
            fin_rows.append(
                {"symbol": "600519.SH", "item": item, "start": st, "end": end_fy, "value": val, "announced": ann_fy}
            )
        # Q1 shareholders update for SH600519 (decreasing holders -> positive pit_holder_chg_qoq!)
        fin_rows.append(
            {
                "symbol": "600519.SH", "item": "shareholders", "start": None,
                "end": date(yr, 3, 31), "value": holders_mt * 0.92, "announced": date(yr, 4, 26),
            }
        )

        # SZ000538: raw shares jump 1.4x after 2022-05-05 split (true dilution == 0.0!)
        sp_m = 1.4 if end_fy >= date(2022, 5, 5) else 1.0
        for item, st, val in [
            ("revenue", st_fy, 3.5e10),
            ("net_income", st_fy, 3.0e9),
            ("recurring_net_income", st_fy, 2.8e9),
            ("operating_cash_flow", st_fy, 3.5e9),
            ("capex", st_fy, 5.0e8),
            ("total_assets", None, 5.0e10),
            ("debt", None, 2.0e9),
            ("cash", None, 1.2e10),
            ("shares_outstanding", None, 1.28e9 * sp_m),
            ("shareholders", None, 100000.0),
        ]:
            fin_rows.append(
                {"symbol": "000538.SZ", "item": item, "start": st, "end": end_fy, "value": val, "announced": ann_fy}
            )

        # SZ000005 (delisted): loss pre-announcement on Jan 25, then formal annual report on Apr 26
        fin_rows.append(
            {
                "symbol": "000005.SZ", "item": "net_income_low", "start": st_fy, "end": end_fy,
                "value": -2.0e8, "announced": date(yr, 1, 25),
            }
        )
        fin_rows.append(
            {
                "symbol": "000005.SZ", "item": "net_income_high", "start": st_fy, "end": end_fy,
                "value": -1.5e8, "announced": date(yr, 1, 25),
            }
        )
        for item, st, val in [
            ("revenue", st_fy, 4.0e8),
            ("net_income", st_fy, -1.8e8),
            ("recurring_net_income", st_fy, -2.2e8),
            ("operating_cash_flow", st_fy, -1.0e8),
            ("capex", st_fy, 2.0e7),
            ("total_assets", None, 3.0e9),
            ("debt", None, 2.2e9),
            ("cash", None, 1.0e8),
            ("shares_outstanding", None, 1.0e9 * (1.15 ** (yr - 2020))),
            ("shareholders", None, 50000.0 * (1.30 ** (yr - 2020))),
        ]:
            fin_rows.append(
                {"symbol": "000005.SZ", "item": item, "start": st, "end": end_fy, "value": val, "announced": date(yr, 4, 26)}
            )

    fin_df = pd.DataFrame(fin_rows)

    # Dividends: 1 valid announced + 1 NULL announce_date (MUST BE IGNORED!)
    div_df = pd.DataFrame(
        [
            {"date": date(2022, 6, 20), "symbol": "600519.SH", "dividend": 30.0, "announce_date": date(2022, 6, 10), "pay_date": date(2022, 6, 20)},
            {"date": date(2022, 7, 10), "symbol": "000005.SZ", "dividend": 5.0, "announce_date": None, "pay_date": date(2022, 7, 15)},
        ]
    )

    # Earnings disclosure governance:
    # - SH600519 discloses early (2022-03-25 for 2021-12-31), never delayed
    # - SZ000005 rescheduled from 2022-04-20 -> 2022-04-28 (actual date=2022-04-28) -> MUST NOT LEAK before 2022-04-29!
    # - Future undated scheduled row (date=None) MUST BE IGNORED!
    earn_df = pd.DataFrame(
        [
            {"period": date(2021, 12, 31), "symbol": "600519.SH", "scheduled": date(2022, 3, 25), "rescheduled": None, "date": date(2022, 3, 25)},
            {"period": date(2021, 12, 31), "symbol": "000005.SZ", "scheduled": date(2022, 4, 20), "rescheduled": date(2022, 4, 28), "date": date(2022, 4, 28)},
            {"period": date(2025, 12, 31), "symbol": "600519.SH", "scheduled": date(2026, 4, 10), "rescheduled": date(2026, 4, 28), "date": None},
        ]
    )

    full = build_pit_cn_orth_features(fin_df, div_df, splits_df, earn_df, circ_mv, raw_close, cal, codes)
    assert set(full.keys()) == set(FG_PIT_CN_ORTH_COLS)

    # 1. Strict next_td(announced) check: 2021-03-25 filing must NOT jump on 2021-03-25, ONLY on 2021-03-26!
    assert np.isclose(
        full["pit_rnd_yoy"].loc[pd.Timestamp("2021-03-25"), "SH600519"],
        full["pit_rnd_yoy"].loc[pd.Timestamp("2021-03-24"), "SH600519"],
        equal_nan=True,
    )
    assert np.isfinite(full["pit_rnd_yoy"].loc[pd.Timestamp("2021-03-26"), "SH600519"])

    # 2. YJYG pre-announcement strict gating + clearing on formal report
    #    Announced 2022-01-25 -> NOT active on 2022-01-25, ACTIVE on 2022-01-26, CLEARED by 2022-04-27 (formal report 2022-04-26)!
    assert float(full["pit_yjyg_loss_veto"].loc[pd.Timestamp("2022-01-25"), "SZ000005"]) == 0.0
    assert float(full["pit_yjyg_loss_veto"].loc[pd.Timestamp("2022-01-26"), "SZ000005"]) == 1.0
    assert float(full["pit_yjyg_active_60d"].loc[pd.Timestamp("2022-01-26"), "SZ000005"]) == 1.0
    assert float(full["pit_yjyg_active_60d"].loc[pd.Timestamp("2022-04-28"), "SZ000005"]) == 0.0

    # 3. Shareholders concentration sign: decreasing holders (-8%) -> positive pit_holder_chg_qoq (~+0.083)
    h_chg = float(full["pit_holder_chg_qoq"].loc[pd.Timestamp("2022-05-02"), "SH600519"])
    assert np.isclose(h_chg, -np.log(0.92), atol=1e-3)

    # 4. Split-neutral share dilution: SZ000538 10转4 split on 2022-05-05 gives dilution ~= 0.0 (NOT +0.336!)
    dil_538 = float(full["pit_share_dilution_yoy"].loc[pd.Timestamp("2023-04-03"), "SZ000538"])
    assert abs(dil_538) < 1e-3, f"Split broke share dilution: {dil_538}"
    #    SZ000005 genuine +15%/yr share issuance gives positive dilution ~ +log(1.15) = +0.1398
    dil_005 = float(full["pit_share_dilution_yoy"].loc[pd.Timestamp("2023-05-05"), "SZ000005"])
    assert np.isclose(dil_005, np.log(1.15), atol=1e-3)

    # 5. Dividends strict next_td(announce_date): 2022-06-10 (Fri) -> effective 2022-06-13 (Mon); null announce ignored!
    assert float(full["pit_div_yield_ttm_cn"].loc[pd.Timestamp("2022-06-10"), "SH600519"]) == 0.0
    assert float(full["pit_div_yield_ttm_cn"].loc[pd.Timestamp("2022-06-13"), "SH600519"]) > 0.015
    assert float(full["pit_div_yield_ttm_cn"]["SZ000005"].max()) == 0.0

    # 6. Earnings disclosure ZERO LOOKAHEAD: SZ000005 delayed flag MUST be 0.0 on scheduled(04-20) AND on date(04-28),
    #    and ONLY turn 1.0 on next_td(2022-04-28) = 2022-04-29!
    assert float(full["pit_disclosure_delayed_flag"].loc[pd.Timestamp("2022-04-20"), "SZ000005"]) == 0.0
    assert float(full["pit_disclosure_delayed_flag"].loc[pd.Timestamp("2022-04-28"), "SZ000005"]) == 0.0
    assert float(full["pit_disclosure_delayed_flag"].loc[pd.Timestamp("2022-04-29"), "SZ000005"]) == 1.0
    #    SH600519 earlier disclosure > SZ000005 late disclosure
    assert (
        float(full["pit_disclosure_earliness"].loc[pd.Timestamp("2022-05-05"), "SH600519"])
        > float(full["pit_disclosure_earliness"].loc[pd.Timestamp("2022-05-05"), "SZ000005"])
    )

    # 7. Dual-cutoff truncation invariance (`2021-06-30` and `2024-06-28`) -> max_abs_diff == 0.0!
    for cut in DUAL_CUTOFF_DATES:
        cal_tr = [d for d in cal if d <= cut]
        cal_tr_idx = pd.DatetimeIndex(pd.to_datetime(cal_tr), name="date")
        trunc = build_pit_cn_orth_features(
            fin_df, div_df, splits_df, earn_df,
            circ_mv.loc[cal_tr_idx], raw_close.loc[cal_tr_idx], cal_tr, codes, cutoff_date=cut,
        )
        for col in FG_PIT_CN_ORTH_COLS:
            a = full[col].loc[cal_tr_idx].to_numpy(dtype=np.float64)
            b = trunc[col].to_numpy(dtype=np.float64)
            assert (np.isfinite(a) == np.isfinite(b)).all(), f"NaN mismatch at {cut} in {col}"
            m = np.isfinite(a)
            if m.any():
                assert float(np.max(np.abs(a[m] - b[m]))) == 0.0, f"Drift at {cut} in {col}"


def test_margin_cn_pit_2024_01_02_strict_prev_td_and_macro_d1() -> None:
    """Verify margin 2024-01-02 row ONLY sees trade_date<=2023-12-29, plus ETF shares & UST D-1 macro."""
    cal = [ts.date() for ts in pd.bdate_range("2023-10-02", "2024-02-01")]
    cal_idx = pd.DatetimeIndex(pd.to_datetime(cal), name="date")
    codes = ["SZ000001", "SH688981"]

    circ_mv = pd.DataFrame({"SZ000001": 2.0e11, "SH688981": 1.0e11}, index=cal_idx)
    amt = pd.DataFrame({"SZ000001": 2.0e9, "SH688981": 1.5e9}, index=cal_idx)

    # Build realistic margin rows where trade_date=T publishes on datetime=next_td(T) 00:00:00
    m_rows = []
    for i in range(len(cal) - 1):
        td_d = cal[i]
        pub_d = cal[i + 1]
        for raw_sym, base_fb in (("000001.SZ", 1.0e10), ("688981.SH", 5.0e9)):
            m_rows.append(
                {
                    "datetime": pd.Timestamp(pub_d),
                    "coin": raw_sym,
                    "trade_date": td_d,
                    "financing_balance": base_fb * (1.0 + 0.001 * i),
                    "financing_buys": 2.0e8,
                    "short_balance": 1.0e8,
                }
            )
    mrg_base = pd.DataFrame(m_rows)

    # Inject a 10x shock into trade_date=2024-01-02 (published datetime=2024-01-03 00:00:00)!
    mrg_shock = mrg_base.copy()
    shock_mask = (mrg_shock["coin"] == "000001.SZ") & (mrg_shock["trade_date"] == date(2024, 1, 2))
    assert shock_mask.sum() == 1
    mrg_shock.loc[shock_mask, "financing_balance"] *= 10.0

    st_base, mc_base = build_margin_cn_features(mrg_base, circ_mv, amt, cal, codes)
    st_shock, mc_shock = build_margin_cn_features(mrg_shock, circ_mv, amt, cal, codes)

    # Row 2024-01-02 MUST be 100% immune to trade_date=2024-01-02 shock!
    ts_0102 = pd.Timestamp("2024-01-02")
    ts_0103 = pd.Timestamp("2024-01-03")
    for col in FG_MARGIN_CN_COLS:
        assert np.isclose(
            st_base[col].loc[ts_0102, "SZ000001"],
            st_shock[col].loc[ts_0102, "SZ000001"],
            atol=0.0,
            equal_nan=True,
        ), f"Same-day margin trade_date leaked into {col} on 2024-01-02!"
    assert np.isclose(
        mc_base["cn_mrg_total_fin_bal"].loc[ts_0102],
        mc_shock["cn_mrg_total_fin_bal"].loc[ts_0102],
        atol=0.0,
    )
    # And the shock MUST appear on 2024-01-03 (after 2024-01-03 00:00 publication)!
    assert st_shock["mrg_fin_to_mv"].loc[ts_0103, "SZ000001"] > st_base["mrg_fin_to_mv"].loc[ts_0103, "SZ000001"] * 5.0

    # Even if a malformed upstream row had datetime == trade_date == 2024-01-02, guard STILL pushes it to 2024-01-03!
    mrg_malformed = mrg_shock.copy()
    mrg_malformed.loc[shock_mask, "datetime"] = pd.Timestamp("2024-01-02")
    st_mal, _ = build_margin_cn_features(mrg_malformed, circ_mv, amt, cal, codes)
    assert np.isclose(
        st_mal["mrg_fin_to_mv"].loc[ts_0102, "SZ000001"],
        st_base["mrg_fin_to_mv"].loc[ts_0102, "SZ000001"],
        atol=0.0,
    )

    # Test ETF shares (`available > counted`) + US Treasury (`next_td(trade_date)`) macro builder
    sh_rows = [
        {"symbol": etf, "available": pd.Timestamp(cal[i + 1]), "counted": cal[i], "shares": 1.0e9 * (1.0 + 0.002 * i)}
        for i in range(len(cal) - 1)
        for etf in ("510300.SH", "510500.SH", "512100.SH", "588000.SH")
    ]
    sh_df = pd.DataFrame(sh_rows)
    tr_df = pd.DataFrame(
        {"trade_date": cal, "year2": np.linspace(4.2, 4.8, len(cal)), "year10": np.linspace(4.0, 4.5, len(cal))}
    )
    reg_full = build_stage6_cn_regime_macro_d1(mc_base, sh_df, tr_df, cal)
    assert list(reg_full.columns) == list(STAGE6_CN_REGIME_MACRO_COLS)

    # Shock on the last day's US Treasury MUST NOT appear on last day row!
    tr_shock = tr_df.copy()
    tr_shock.iloc[-1, tr_shock.columns.get_loc("year2")] = 99.0
    reg_shock = build_stage6_cn_regime_macro_d1(mc_base, sh_df, tr_shock, cal)
    assert np.allclose(reg_full.iloc[-1].to_numpy(), reg_shock.iloc[-1].to_numpy(), equal_nan=True)

    # Cutoff truncation invariance
    cut = date(2024, 1, 2)
    cal_tr = [d for d in cal if d <= cut]
    _, mc_tr = build_margin_cn_features(mrg_base, circ_mv.loc[:ts_0102], amt.loc[:ts_0102], cal_tr, codes, cutoff_date=cut)
    reg_tr = build_stage6_cn_regime_macro_d1(mc_tr, sh_df, tr_df, cal_tr, cutoff_date=cut)
    a = reg_full.iloc[: len(cal_tr)].to_numpy(dtype=np.float64)
    b = reg_tr.to_numpy(dtype=np.float64)
    assert (np.isfinite(a) == np.isfinite(b)).all()
    m = np.isfinite(a)
    assert float(np.max(np.abs(a[m] - b[m]))) == 0.0


def test_dyn_v2_clusters_blowoff_veto_and_dual_cutoff_invariance() -> None:
    """Verify dyn_v2 theme clustering, blowoff veto, quality veto & exact cutoff invariance."""
    cal = [ts.date() for ts in pd.bdate_range("2021-01-04", "2021-10-29")]
    cal_idx = pd.DatetimeIndex(pd.to_datetime(cal), name="date")
    n_td = len(cal)
    codes = [f"SH600{i:03d}" for i in range(20)]
    rng = np.random.default_rng(42)

    # Construct 2 cohesive latent theme clusters (0..9 and 10..19)
    mkt = rng.normal(0.0003, 0.008, size=(n_td, 1))
    f_a = rng.normal(0.0005, 0.015, size=(n_td, 1))
    f_b = rng.normal(-0.0002, 0.015, size=(n_td, 1))
    rets = np.zeros((n_td, 20), dtype=np.float64)
    for j in range(10):
        rets[:, j] = mkt[:, 0] + f_a[:, 0] + rng.normal(0.0, 0.004, size=n_td)
    for j in range(10, 20):
        rets[:, j] = mkt[:, 0] + f_b[:, 0] + rng.normal(0.0, 0.004, size=n_td)

    px = 10.0 * np.exp(np.cumsum(rets, axis=0))
    adj_c = pd.DataFrame(px, index=cal_idx, columns=codes)
    ro = adj_c * 0.998
    rh = adj_c * 1.015
    rl = adj_c * 0.985
    rc = adj_c.copy()
    amt = pd.DataFrame(1.0e8, index=cal_idx, columns=codes)
    cmv = pd.DataFrame(np.linspace(5e9, 5e10, 20)[None, :].repeat(n_td, axis=0), index=cal_idx, columns=codes)

    # Inject a textbook high-altitude blowoff / 炸板 reversal on SH600000 at day index 100
    t_blow = 100
    for k in range(20):
        adj_c.iloc[t_blow - 20 + k, 0] = adj_c.iloc[t_blow - 21, 0] * (1.02 ** (k + 1))
    rc.iloc[:, 0] = adj_c.iloc[:, 0]
    ro.iloc[t_blow, 0] = rc.iloc[t_blow - 1, 0] * 1.04
    rh.iloc[t_blow, 0] = rc.iloc[t_blow - 1, 0] * 1.10
    rc.iloc[t_blow, 0] = rc.iloc[t_blow - 1, 0] * 1.005
    adj_c.iloc[t_blow, 0] = rc.iloc[t_blow, 0]
    rl.iloc[t_blow, 0] = rc.iloc[t_blow - 1, 0] * 0.995
    amt.iloc[t_blow, 0] = 4.0e8  # 4x volume surge!

    # Synthetic PIT orth inputs (SH600019 gets delayed disclosure + loss pre-announcement)
    pit_orth = {
        "pit_fcf_yield_cn": pd.DataFrame(0.05, index=cal_idx, columns=codes, dtype=np.float32),
        "pit_recurring_np_ratio": pd.DataFrame(0.95, index=cal_idx, columns=codes, dtype=np.float32),
        "pit_net_debt_to_assets_cn": pd.DataFrame(0.10, index=cal_idx, columns=codes, dtype=np.float32),
        "pit_sloan_accruals_cn": pd.DataFrame(0.02, index=cal_idx, columns=codes, dtype=np.float32),
        "pit_share_dilution_yoy": pd.DataFrame(0.00, index=cal_idx, columns=codes, dtype=np.float32),
        "pit_yjyg_loss_veto": pd.DataFrame(0.0, index=cal_idx, columns=codes, dtype=np.float32),
        "pit_disclosure_delayed_flag": pd.DataFrame(0.0, index=cal_idx, columns=codes, dtype=np.float32),
    }
    pit_orth["pit_yjyg_loss_veto"]["SH600019"] = 1.0

    full = build_dyn_cluster_and_veto_cn_features(adj_c, ro, rh, rl, rc, amt, cmv, pit_orth, cal, codes)
    assert set(full.keys()) == set(FG_DYN_CLUSTER_CN_COLS)

    # 1. Cohesive clusters discovered (mean cohesion > 0.30 after warmup)
    assert float(full["dyn_cluster_cohesion"].iloc[80:].mean().mean()) > 0.30
    # 2. Blowoff veto triggers on SH600000 at t_blow
    assert float(full["is_blowoff_reversal_cn"].iloc[t_blow, 0]) == 1.0
    # 3. Quality veto triggers on SH600019 and NOT on healthy SH600001
    assert float(full["pit_quality_veto_cn"].iloc[t_blow, 19]) == 1.0
    assert float(full["pit_quality_veto_cn"].iloc[t_blow, 1]) == 0.0

    # 4. Cutoff truncation invariance at 2021-06-30 (`max_abs_diff == 0.0`)
    cut = date(2021, 6, 30)
    cal_tr = [d for d in cal if d <= cut]
    cal_tr_idx = pd.DatetimeIndex(pd.to_datetime(cal_tr), name="date")
    pit_tr = {k: v.loc[cal_tr_idx] for k, v in pit_orth.items()}
    trunc = build_dyn_cluster_and_veto_cn_features(
        adj_c.loc[cal_tr_idx], ro.loc[cal_tr_idx], rh.loc[cal_tr_idx], rl.loc[cal_tr_idx],
        rc.loc[cal_tr_idx], amt.loc[cal_tr_idx], cmv.loc[cal_tr_idx], pit_tr, cal_tr, codes,
    )
    for col in FG_DYN_CLUSTER_CN_COLS:
        a = full[col].loc[cal_tr_idx].to_numpy(dtype=np.float64)
        b = trunc[col].to_numpy(dtype=np.float64)
        assert (np.isfinite(a) == np.isfinite(b)).all(), f"NaN mismatch in {col}"
        m = np.isfinite(a)
        if m.any():
            assert float(np.max(np.abs(a[m] - b[m]))) == 0.0, f"Truncation drift in {col}"


def test_is_ic_guard_blocks_oos_peek_and_popularity_excluded() -> None:
    """Verify hard IS_END_DATE guard blocks >2022-12-30 screening and popularity is excluded from main panel."""
    assert IS_END_DATE == "2022-12-30"
    assert not any("pop" in c or "eastmoney" in c for c in STAGE6_CN_STOCK_ORTH_COLS)

    dummy = pd.DataFrame({"date": [pd.Timestamp("2022-01-04")], "code": ["SZ000001"], "f1": [1.0]})
    ao = pd.DataFrame({"SZ000001": [10.0]}, index=pd.DatetimeIndex([pd.Timestamp("2022-01-04")]))
    with pytest.raises(ValueError, match="OOS PEEK VIOLATION"):
        compute_cn_is_ic_and_fwl_audit(
            dummy, ao, dummy, {"Bot400": pd.Series([True])}, ["f1"], is_end="2023-01-03"
        )

    cal = [ts.date() for ts in pd.bdate_range("2025-12-22", "2026-01-15")]
    cal_idx = pd.DatetimeIndex(pd.to_datetime(cal))
    ao_pop = pd.DataFrame({f"SZ000{i:03d}": np.linspace(10.0, 11.0, len(cal)) for i in range(1, 10)}, index=cal_idx)
    pop_df = pd.DataFrame(
        [{"date": cal[0], "symbol": f"000{i:03d}.SZ", "eastmoney_rank": i} for i in range(1, 10)]
    )
    pop_res = audit_popularity_1y_mechanism(pop_df, ao_pop, cal)
    assert pop_res["included_in_main_panel"] is False
