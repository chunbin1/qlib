"""PIT & Zero-Lookahead Regression Tests for Stage-3 SEC XBRL Fundamentals & CBOE Option IV."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from us_data_hub.v1.pit_orthogonal import (
    STAGE3_ORTHOGONAL_26_COLS,
    compute_same_filing_eps_yoy,
    compute_split_safe_pit_mktcap,
    dedup_flow_state,
    derive_quarters_and_ttm,
    extract_pit_facts,
    load_optional_stage3_panels,
    next_trading_day_strictly_after,
    rolling_bivariate_beta_x2,
)


def test_sec_filed_plus_one_trading_day_effective_lag() -> None:
    cal = [date(2024, 5, 1), date(2024, 5, 2), date(2024, 5, 3), date(2024, 5, 6)]
    # Filed Thursday 2024-05-02 (could be 21:00 ET after close) -> MUST NOT be effective until Friday 2024-05-03
    assert next_trading_day_strictly_after(date(2024, 5, 2), cal) == 2
    assert cal[next_trading_day_strictly_after(date(2024, 5, 2), cal)] == date(2024, 5, 3)
    # Filed Saturday 2024-05-04 -> effective Monday 2024-05-06
    assert cal[next_trading_day_strictly_after(date(2024, 5, 4), cal)] == date(2024, 5, 6)


def test_ytd_to_standalone_quarter_and_exact_ttm_no_restatement_leak() -> None:
    # Simulate 2023 FY (1000), 2023 YTD6 (450), 2023 YTD9 (720), and 2024 Q1 (260), 2024 YTD6 (560)
    # Plus a 2025 restatement of 2023 FY to 1100 filed in 2025-02-20!
    raw_obj = {
        "facts": {
            "us-gaap": {
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {
                        "USD": [
                            {"form": "10-Q", "filed": "2023-05-01", "start": "2023-01-01", "end": "2023-03-31", "val": 200.0, "accn": "a1"},
                            {"form": "10-Q", "filed": "2023-08-01", "start": "2023-01-01", "end": "2023-06-30", "val": 450.0, "accn": "a2"},
                            {"form": "10-Q", "filed": "2023-11-01", "start": "2023-01-01", "end": "2023-09-30", "val": 720.0, "accn": "a3"},
                            {"form": "10-K", "filed": "2024-02-20", "start": "2023-01-01", "end": "2023-12-31", "val": 1000.0, "accn": "a4"},
                            {"form": "10-Q", "filed": "2024-05-01", "start": "2024-01-01", "end": "2024-03-31", "val": 260.0, "accn": "a5"},
                            {"form": "10-Q", "filed": "2024-08-01", "start": "2024-01-01", "end": "2024-06-30", "val": 560.0, "accn": "a6"},
                            # Future restatement filed in 2025:
                            {"form": "10-K", "filed": "2025-02-20", "start": "2023-01-01", "end": "2023-12-31", "val": 1100.0, "accn": "a7"},
                        ]
                    }
                }
            }
        }
    }
    # As of 2024-08-01, 2025 restatement MUST NOT be visible!
    _ccy, flows, _inst = extract_pit_facts(raw_obj, cutoff_filed=date(2024, 8, 1))
    pmap = dedup_flow_state(flows["ocf"])
    qs, ttm, latest_end = derive_quarters_and_ttm(pmap)
    q_dict = dict(qs)
    assert latest_end == date(2024, 6, 30)
    assert np.isclose(q_dict[date(2023, 6, 30)], 250.0)  # YTD6 - Q1 = 450 - 200
    assert np.isclose(q_dict[date(2023, 9, 30)], 270.0)  # YTD9 - YTD6 = 720 - 450
    assert np.isclose(q_dict[date(2023, 12, 31)], 280.0)  # FY - YTD9 = 1000 - 720
    assert np.isclose(q_dict[date(2024, 6, 30)], 300.0)  # 560 - 260
    # Exact TTM = FY_2023(1000) + YTD6_2024(560) - YTD6_2023(450) = 1110 (NOT 1210 from 2025 restatement!)
    assert ttm is not None and np.isclose(ttm, 1110.0)


def test_split_proof_eps_yoy_and_public_float_mktcap() -> None:
    # Simulate 10-for-1 stock split between Q1 2024 and Q2 2024:
    # Q1 filing (pre-split): Q1_2024 = 6.00 vs Q1_2023 = 1.00 -> +454.5% (with +0.10 denom)
    # Q2 filing (post-split): Q2_2024 = 0.70 vs restated Q2_2023 = 0.25 -> +128.6% (NO fake -70% crash!)
    eps_recs = [
        (date(2024, 5, 25), 0, date(2023, 2, 1), date(2023, 4, 30), "Q", 1.00, "accn_q1", "10-Q"),
        (date(2024, 5, 25), 0, date(2024, 2, 1), date(2024, 4, 30), "Q", 6.00, "accn_q1", "10-Q"),
        (date(2024, 8, 28), 0, date(2023, 5, 1), date(2023, 7, 31), "Q", 0.25, "accn_q2", "10-Q"),
        (date(2024, 8, 28), 0, date(2024, 5, 1), date(2024, 7, 31), "Q", 0.70, "accn_q2", "10-Q"),
    ]
    yoy = dict(compute_same_filing_eps_yoy(eps_recs))
    assert yoy[date(2024, 4, 30)] > 4.0
    assert yoy[date(2024, 7, 31)] > 1.0  # Must stay strongly positive despite 10:1 split!

    # Split-invariant PIT Market Cap: retroactive 10x price division cancels identically
    mc_unsplit = compute_split_safe_pit_mktcap(2.7e12, 1200.0, np.array([1260.0]))
    mc_split10 = compute_split_safe_pit_mktcap(2.7e12, 120.0, np.array([126.0]))
    assert np.allclose(mc_unsplit, mc_split10, rtol=1e-12)


def test_bivariate_orthogonal_iv_beta_recovers_exact_partial_slope_and_truncation() -> None:
    rng = np.random.default_rng(7)
    idx = pd.date_range("2020-01-01", periods=100, freq="B")
    spy = pd.Series(rng.normal(0, 0.01, 100), index=idx)
    dvix = pd.Series(-3.0 * spy + rng.normal(0, 0.02, 100), index=idx)  # Strongly correlated with SPY
    # Stock A: true beta_spy=1.2, true partial beta_dvix = +0.25
    r_a = 1.2 * spy + 0.25 * dvix
    R = pd.DataFrame({"A": r_a}, index=idx)
    b_full = rolling_bivariate_beta_x2(R, spy, dvix, win=60, min_periods=40).shift(1)
    assert np.isclose(b_full["A"].iloc[-1], 0.25, atol=1e-4)

    # Strict truncation invariance at t=80
    b_trunc = rolling_bivariate_beta_x2(R.iloc[:80], spy.iloc[:80], dvix.iloc[:80], win=60, min_periods=40).shift(1)
    diff = np.nanmax(np.abs(b_full["A"].iloc[:80].to_numpy() - b_trunc["A"].to_numpy()))
    assert diff == 0.0


def test_optional_stage3_loader_graceful_fallback(tmp_path: Path) -> None:
    from us_data_hub.v1.hub import APEX_FILE_MAP, CENTURION_FILE_MAP, _refresh_compat_views

    p, m = load_optional_stage3_panels(hub_root=tmp_path / "nonexistent")
    assert p is None and m is None
    assert len(STAGE3_ORTHOGONAL_26_COLS) == 26
    assert "market_opt_iv_d1.parquet" in APEX_FILE_MAP
    assert "stage3_orthogonal_panel.parquet" in APEX_FILE_MAP
    assert "pred_opt_iv.parquet" in APEX_FILE_MAP
    assert "live_centurion_morning_signals.json" in CENTURION_FILE_MAP
    assert "live_vanguard_short_morning_signals.json" in CENTURION_FILE_MAP
    # Compat view refresh must succeed cleanly even when optional Stage-3 shards are absent
    _refresh_compat_views(tmp_path)
    assert (tmp_path / "views" / "us_apex_cache").is_dir()
