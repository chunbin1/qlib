"""Unit tests for `cn_limit_lab._live_signals_dividend` (100% isolated inside `tmp_path`)."""
from __future__ import annotations

import csv
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cn_limit_lab._live_signals_dividend import (
    BASE_MIN_AMT_MED20,
    BASE_MIN_CIRC_MV,
    BUY_MAX_ROC_20,
    BUY_MIN_AMT_MED20,
    BUY_MIN_CIRC_MV,
    build_pit_repurchase_matrices,
    classify_repurchase_purpose,
    export_a1_div,
    export_dividend_buyback_panel,
    fetch_repurchase_ledger_em,
    parse_remark_notice_date,
)


def test_classify_repurchase_purpose_separates_incentive_fallback_from_true_cancel() -> None:
    # Employee stock plan with fallback cancellation clause must NOT be misclassified as true cancel
    inc_text = (
        "回购的股份将在未来适宜时机全部用于员工持股计划或股权激励;"
        "若公司未能在三年内转让完毕,未转让股份将被注销并减少注册资本。"
    )
    assert classify_repurchase_purpose(inc_text) == "incentive"

    # Market-value stabilization with 12m resale window
    stab_text = "回购股份将用于维护公司价值及股东权益,十二个月后采用集中竞价交易方式出售。"
    assert classify_repurchase_purpose(stab_text) == "stabilize"

    # True cancellation & capital reduction
    can_text = "公司拟通过集中竞价交易方式进行股份回购,回购股份将全部用于注销并减少公司注册资本。"
    assert classify_repurchase_purpose(can_text) == "cancel"

    assert parse_remark_notice_date("2026.12.10公告\r\n自股东会审议通过起12个月") == "2026-12-10"
    assert parse_remark_notice_date("2024-02-29公告") == "2024-02-29"
    # Reject invalid calendar dates
    assert parse_remark_notice_date("2026-02-31公告") is None
    assert parse_remark_notice_date("2025.02.29公告") is None
    assert parse_remark_notice_date("2025/04/31公告") is None


def test_fetch_repurchase_ledger_em_rejects_malformed_response(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeResp:
        def __init__(self, payload: Any) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return self._payload

    class _FakeSession:
        def __init__(self, payload: Any) -> None:
            self._payload = payload
            self.closed = False

        def __enter__(self) -> _FakeSession:
            return self

        def __exit__(self, *args: object) -> None:
            self.closed = True

        def get(self, *args: object, **kwargs: object) -> _FakeResp:
            return _FakeResp(self._payload)

    holder: list[_FakeSession] = []

    def _make_bad_sess() -> _FakeSession:
        s = _FakeSession({"success": False, "result": None})
        holder.append(s)
        return s

    monkeypatch.setattr("cn_limit_lab._live_signals_dividend.requests.Session", _make_bad_sess)
    with pytest.raises(RuntimeError, match="rejected"):
        fetch_repurchase_ledger_em()
    assert holder and holder[0].closed is True


def test_repurchase_pit_dual_gate_zero_lookahead_and_cutoff_invariance(tmp_path: Path) -> None:
    _ = tmp_path
    cal_dates = [date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6), date(2025, 1, 7), date(2025, 1, 8)]
    codes = ["SH600001", "SZ002352"]
    mv_lag1 = np.full((len(cal_dates), len(codes)), 1.0e10, dtype=np.float64)

    rep_df = pd.DataFrame([
        {
            "code": "SZ002352",
            "purpose": "cancel",
            "pit_plan_notice_date": "2025-01-03",
            "pit_exec_notice_date": "2025-01-07",
            "plan_amt_lower": 2.0e8,  # 2% of 100yi
            "exec_amt": 3.5e8,        # 3.5% of 100yi
        },
        {
            "code": "SH600001",
            "purpose": "incentive",
            "pit_plan_notice_date": "2025-01-02",
            "pit_exec_notice_date": "2025-01-06",
            "plan_amt_lower": 5.0e8,
            "exec_amt": 5.0e8,
        },
    ])

    mats = build_pit_repurchase_matrices(rep_df, cal_dates, codes, mv_lag1)
    # Incentive buybacks receive 0 credit in cancel/stab/exec_true
    assert float(mats["cancel_plan_y"][:, 0].max()) == 0.0
    assert float(mats["exec_true_y"][:, 0].max()) == 0.0

    # On announcement day 2025-01-03 (idx 1), SZ002352 plan is NOT yet visible (strictly notice + 1td -> idx 2 = 2025-01-06)
    assert float(mats["cancel_plan_y"][1, 1]) == 0.0
    assert np.isclose(float(mats["cancel_plan_y"][2, 1]), 0.02)

    # Executed amount (3.5%) is NOT visible on idx 2 or idx 3 (2025-01-07), ONLY from idx 4 (2025-01-08 = exec_notice + 1td)
    assert float(mats["exec_true_y"][2, 1]) == 0.0
    assert float(mats["exec_true_y"][3, 1]) == 0.0
    assert np.isclose(float(mats["exec_true_y"][4, 1]), 0.035)

    # Truncation invariance at cutoff 2025-01-06 (idx <= 3 must match 0.0 diff for plan, and future exec on 01-07 excluded)
    cut_mats = build_pit_repurchase_matrices(rep_df, cal_dates, codes, mv_lag1, cutoff_date=date(2025, 1, 6))
    assert np.max(np.abs(mats["cancel_plan_y"][:3] - cut_mats["cancel_plan_y"][:3])) == 0.0
    assert np.max(np.abs(mats["exec_true_y"][:4] - cut_mats["exec_true_y"][:4])) == 0.0


def test_export_a1_div_writes_schema_v2_pure_ranked_live_picks_with_full_hold_sub_ranks(tmp_path: Path) -> None:
    hub_root = tmp_path / "hub_v2"
    cache_dir = hub_root / "dividend_buyback_cache"
    out_root = hub_root / "live_picks"
    cache_dir.mkdir(parents=True)
    # SZ002352 is buy_eligible_fact=False & hold_eligible_fact=True with the 2nd highest score_fact (0.88 > 0.80)
    panel = pd.DataFrame([
        {
            "date": pd.Timestamp("2026-12-25"),
            "code": "SH600015",
            "name": "华夏银行",
            "industry_id": 119,
            "is_financial_broad": True,
            "raw_close": 7.85,
            "circ_mv_yi": 1000.0,
            "amt_med20_wan": 50000.0,
            "turn_med20": 0.9,
            "buy_eligible_fact": True,
            "hold_eligible_fact": True,
            "score_fact": 0.95,
        },
        {
            "date": pd.Timestamp("2026-12-25"),
            "code": "SZ002352",
            "name": "顺丰控股",
            "industry_id": 88,
            "is_financial_broad": False,
            "raw_close": 42.10,
            "circ_mv_yi": 1800.0,
            "amt_med20_wan": 4500.0,
            "turn_med20": 1.1,
            "buy_eligible_fact": False,
            "hold_eligible_fact": True,
            "score_fact": 0.88,
        },
        {
            "date": pd.Timestamp("2026-12-25"),
            "code": "SZ000651",
            "name": "格力电器",
            "industry_id": 31,
            "is_financial_broad": False,
            "raw_close": 45.20,
            "circ_mv_yi": 2500.0,
            "amt_med20_wan": 120000.0,
            "turn_med20": 1.3,
            "buy_eligible_fact": True,
            "hold_eligible_fact": True,
            "score_fact": 0.80,
        },
    ])
    panel.to_parquet(cache_dir / "dividend_buyback_daily_panel.parquet", index=False)
    # Passing weekend target_date="2026-12-26" (> 2026-12-25) must NOT trigger rebuild into production dirs
    res = export_a1_div(
        hub_root=hub_root,
        out_root=out_root,
        cache_dir=cache_dir,
        target_date="2026-12-26",
        names_map={"SH600015": "华夏银行", "SZ002352": "顺丰控股", "SZ000651": "格力电器"},
    )
    assert res["strategy_key"] == "a1_div"
    assert res["signal_schema_version"] == 2
    assert res["signal_mode"] == "pure_ranked_signal"
    assert res["latest_date"] == "2026-12-25"
    assert res["pool_count"] == 3
    assert res["eligible_count"] == 2

    csv_file = out_root / "a1_div" / "picks_2026-12-25.csv"
    assert csv_file.is_file()
    with csv_file.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    by_code = {r["code"]: r for r in rows}
    # Consecutive ranks 1..3 sorted by (-score_fact, code) across the entire hold_sub (zero 0s, zero collisions)
    assert int(by_code["SH600015"]["rank"]) == 1
    assert int(by_code["SZ002352"]["rank"]) == 2
    assert int(by_code["SZ000651"]["rank"]) == 3
    assert by_code["SZ002352"]["buy_eligible"] == "0"
    assert by_code["SZ002352"]["hold_safe"] == "1"
    # P2: is_financial_broad exported as 1/0 for downstream cap checks without hardcoded industry IDs
    assert by_code["SH600015"]["is_financial_broad"] == "1"
    assert by_code["SZ002352"]["is_financial_broad"] == "0"
    assert by_code["SZ000651"]["is_financial_broad"] == "0"

    # Isolated hub_root without panel_pq must fail closed instead of leaking into ~/.qlib/cn_opt_roadmap
    empty_hub = tmp_path / "isolated_empty_hub"
    with pytest.raises((FileNotFoundError, RuntimeError)):
        export_a1_div(hub_root=empty_hub, out_root=empty_hub / "live_picks")


def test_export_dividend_buyback_panel_amt_med20_liquidity_boundaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify A1 base/hold (>=500万) and buy (>=1,000万) amt_med20 boundaries while circ_mv (30亿/50亿) stays intact."""
    assert BASE_MIN_AMT_MED20 == 5e6
    assert BUY_MIN_AMT_MED20 == 1e7
    assert BASE_MIN_CIRC_MV == 3e9
    assert BUY_MIN_CIRC_MV == 5e9

    hub_root = tmp_path / "hub_v2"
    stage6_dir = tmp_path / "stage6_alphapilot"
    cache_dir = hub_root / "dividend_buyback_cache"
    seed_dir = tmp_path / "seed_unused"
    (hub_root / "silver" / "bars_1d" / "equities").mkdir(parents=True)
    (hub_root / "features" / "fg_price_vol").mkdir(parents=True)
    (hub_root / "features" / "fg_pit_fundamental").mkdir(parents=True)
    stage6_dir.mkdir(parents=True)
    cache_dir.mkdir(parents=True)

    # Pre-seed isolated repurchase & ETF tables in cache_dir so zero network or ~/.qlib access occurs
    pd.DataFrame([
        {
            "code": "SH600104",
            "name": "达标可买",
            "purpose": "cancel",
            "pit_plan_notice_date": "2025-01-02",
            "pit_exec_notice_date": "2025-01-03",
            "plan_amt_lower": 1.0e8,
            "exec_amt": 5.0e7,
        }
    ]).to_parquet(cache_dir / "pit_repurchase_em.parquet", index=False)
    pd.DataFrame([
        {"date": pd.Timestamp("2025-01-20"), "code": "SH515450", "name": "红利低波50", "unit_nav": 1.0, "daily_ret": 0.0, "tr_nav": 1.0}
    ]).to_parquet(cache_dir / "etf_dividend_benchmarks.parquet", index=False)

    # Avoid reading ~/.qlib/qlib_data/cn_data_full/*.json during unit test
    monkeypatch.setattr(
        "cn_limit_lab._live_signals_dividend.load_security_names",
        lambda _hub_root: {
            "SH600101": "低于入池额",
            "SH600102": "刚好入池额",
            "SH600103": "低于买入额",
            "SH600104": "刚好买入额",
            "SH600105": "市值介于30与50亿",
            "SH600106": "市值低于30亿",
        },
    )

    specs = [
        ("SH600101", 6.0e9, 4.99e6),  # < 500万 -> excluded from elig_base
        ("SH600102", 6.0e9, 5.00e6),  # == 500万 -> hold_eligible=True, buy_eligible=False
        ("SH600103", 6.0e9, 9.99e6),  # < 1,000万 -> hold_eligible=True, buy_eligible=False
        ("SH600104", 6.0e9, 1.00e7),  # == 1,000万 -> hold_eligible=True, buy_eligible=True
        ("SH600105", 4.5e9, 2.00e7),  # circ_mv 45亿 (<50亿, >=30亿) -> hold_eligible=True, buy_eligible=False
        ("SH600106", 2.9e9, 5.00e7),  # circ_mv 29亿 (<30亿) -> excluded from elig_base
    ]

    dates = pd.bdate_range("2025-01-02", periods=12)
    eq_rows: list[dict[str, Any]] = []
    pv_rows: list[dict[str, Any]] = []
    pf_rows: list[dict[str, Any]] = []
    s6_rows: list[dict[str, Any]] = []

    for dt in dates:
        for idx, (code, mv, amt) in enumerate(specs):
            eq_rows.append({
                "date": dt,
                "code": code,
                "raw_close": 10.0 + idx,
                "adj_close": 10.0 + idx,
                "amount_yuan": amt,
                "turn_pct": 0.6 + idx * 0.05,
                "circ_mv": mv,
                "listed_days": 500.0,
                "industry_id": 20 + idx,
                "is_st": 0.0,
                "exact_pit_fin_risk": 0.0,
            })
            pv_rows.append({"date": dt, "code": code, "vol_60": 0.18 + idx * 0.01, "roc_20": 0.02})
            pf_rows.append({
                "date": dt,
                "code": code,
                "pit_ep": 0.10,
                "pit_bp": 0.90,
                "pit_roe_val": 0.12,
                "pit_ocf_yield": 0.06,
            })
            s6_rows.append({
                "date": dt,
                "code": code,
                "pit_div_yield_ttm_cn": 0.045,
                "pit_div_continuity_3y": 3.0,
                "pit_fcf_yield_cn": 0.05,
                "pit_share_dilution_yoy": 0.0,
                "pit_yjyg_loss_veto": 0.0,
                "pit_quality_veto_cn": 0.0,
            })

    pd.DataFrame(eq_rows).to_parquet(hub_root / "silver" / "bars_1d" / "equities" / "year=2025.parquet", index=False)
    pd.DataFrame(pv_rows).to_parquet(hub_root / "features" / "fg_price_vol" / "year=2025.parquet", index=False)
    pd.DataFrame(pf_rows).to_parquet(hub_root / "features" / "fg_pit_fundamental" / "year=2025.parquet", index=False)
    pd.DataFrame(s6_rows).to_parquet(stage6_dir / "stage6_cn_stock_orth_panel.parquet", index=False)

    ov = export_dividend_buyback_panel(
        hub_root=hub_root,
        stage6_dir=stage6_dir,
        cache_dir=cache_dir,
        seed_dir=seed_dir,
        refresh_network=False,
    )
    assert ov["n_buy_eligible_latest"] == 1

    panel = pd.read_parquet(cache_dir / "dividend_buyback_daily_panel.parquet")
    latest = panel.loc[panel["date"] == dates[-1]].set_index("code")

    # Excluded below base thresholds (<500万 amt_med20 or <30亿 circ_mv)
    assert "SH600101" not in latest.index
    assert "SH600106" not in latest.index

    # Hold-only between 500万 and 1,000万 (or circ_mv between 30亿 and 50亿)
    for code in ("SH600102", "SH600103", "SH600105"):
        assert code in latest.index
        assert bool(latest.loc[code, "hold_eligible_fact"]) is True
        assert bool(latest.loc[code, "hold_eligible_full"]) is True
        assert bool(latest.loc[code, "buy_eligible_fact"]) is False
        assert bool(latest.loc[code, "buy_eligible_full"]) is False

    # Buy-eligible at >=1,000万 amt_med20 and >=50亿 circ_mv
    assert "SH600104" in latest.index
    assert bool(latest.loc["SH600104", "hold_eligible_fact"]) is True
    assert bool(latest.loc["SH600104", "buy_eligible_fact"]) is True
    assert bool(latest.loc["SH600104", "buy_eligible_full"]) is True


def test_export_dividend_buyback_panel_roc20_chasing_gate_only_blocks_buy_without_score_penalty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-3: roc_20 > BUY_MAX_ROC_20 (0.25) blocks buy_eligible but keeps hold_eligible & unpenalized score."""
    assert BUY_MAX_ROC_20 == 0.25

    hub_root = tmp_path / "hub_v2"
    stage6_dir = tmp_path / "stage6_alphapilot"
    cache_dir = hub_root / "dividend_buyback_cache"
    seed_dir = tmp_path / "seed_unused"
    (hub_root / "silver" / "bars_1d" / "equities").mkdir(parents=True)
    (hub_root / "features" / "fg_price_vol").mkdir(parents=True)
    (hub_root / "features" / "fg_pit_fundamental").mkdir(parents=True)
    stage6_dir.mkdir(parents=True)
    cache_dir.mkdir(parents=True)

    pd.DataFrame([
        {
            "code": "SH600201",
            "name": "稳健基准",
            "purpose": "other",
            "pit_plan_notice_date": "2025-01-02",
            "pit_exec_notice_date": "2025-01-03",
            "plan_amt_lower": 0.0,
            "exec_amt": 0.0,
        }
    ]).to_parquet(cache_dir / "pit_repurchase_em.parquet", index=False)
    pd.DataFrame([
        {"date": pd.Timestamp("2025-01-20"), "code": "SH515450", "name": "红利低波50", "unit_nav": 1.0, "daily_ret": 0.0, "tr_nav": 1.0}
    ]).to_parquet(cache_dir / "etf_dividend_benchmarks.parquet", index=False)

    monkeypatch.setattr(
        "cn_limit_lab._live_signals_dividend.load_security_names",
        lambda _hub_root: {
            "SH600201": "稳健基准",
            "SH600202": "连涨追高",
            "SH600203": "边界25",
        },
    )

    # Identical fundamentals/vol/turnover across SH600201 (roc20=0.02), SH600202 (roc20=0.30), SH600203 (roc20=0.25)
    specs = [
        ("SH600201", 0.02),
        ("SH600202", 0.30),  # > 0.25 -> buy blocked, hold kept, score equal to SH600201 (no -0.15 penalty!)
        ("SH600203", 0.25),  # == 0.25 -> boundary allowed to buy
    ]
    dates = pd.bdate_range("2025-01-02", periods=12)
    eq_rows: list[dict[str, Any]] = []
    pv_rows: list[dict[str, Any]] = []
    pf_rows: list[dict[str, Any]] = []
    s6_rows: list[dict[str, Any]] = []

    for dt in dates:
        for idx, (code, roc20) in enumerate(specs):
            eq_rows.append({
                "date": dt,
                "code": code,
                "raw_close": 12.0,
                "adj_close": 12.0,
                "amount_yuan": 2.0e7,
                "turn_pct": 0.8,
                "circ_mv": 8.0e9,
                "listed_days": 600.0,
                "industry_id": 30 + idx,
                "is_st": 0.0,
                "exact_pit_fin_risk": 0.0,
            })
            pv_rows.append({"date": dt, "code": code, "vol_60": 0.20, "roc_20": roc20})
            pf_rows.append({
                "date": dt,
                "code": code,
                "pit_ep": 0.11,
                "pit_bp": 0.85,
                "pit_roe_val": 0.13,
                "pit_ocf_yield": 0.07,
            })
            s6_rows.append({
                "date": dt,
                "code": code,
                "pit_div_yield_ttm_cn": 0.05,
                "pit_div_continuity_3y": 3.0,
                "pit_fcf_yield_cn": 0.06,
                "pit_share_dilution_yoy": 0.0,
                "pit_yjyg_loss_veto": 0.0,
                "pit_quality_veto_cn": 0.0,
            })

    pd.DataFrame(eq_rows).to_parquet(hub_root / "silver" / "bars_1d" / "equities" / "year=2025.parquet", index=False)
    pd.DataFrame(pv_rows).to_parquet(hub_root / "features" / "fg_price_vol" / "year=2025.parquet", index=False)
    pd.DataFrame(pf_rows).to_parquet(hub_root / "features" / "fg_pit_fundamental" / "year=2025.parquet", index=False)
    pd.DataFrame(s6_rows).to_parquet(stage6_dir / "stage6_cn_stock_orth_panel.parquet", index=False)

    ov = export_dividend_buyback_panel(
        hub_root=hub_root,
        stage6_dir=stage6_dir,
        cache_dir=cache_dir,
        seed_dir=seed_dir,
        refresh_network=False,
    )
    assert ov["n_buy_eligible_latest"] == 2

    panel = pd.read_parquet(cache_dir / "dividend_buyback_daily_panel.parquet")
    latest = panel.loc[panel["date"] == dates[-1]].set_index("code")

    assert bool(latest.loc["SH600201", "buy_eligible_fact"]) is True
    assert bool(latest.loc["SH600203", "buy_eligible_fact"]) is True
    assert bool(latest.loc["SH600202", "buy_eligible_fact"]) is False
    assert bool(latest.loc["SH600202", "buy_eligible_full"]) is False
    assert bool(latest.loc["SH600202", "hold_eligible_fact"]) is True
    assert bool(latest.loc["SH600202", "hold_eligible_full"]) is True
    # Identical 6-factor inputs -> score_fact & score_full must match without any -0.15 chasing penalty
    assert np.isclose(float(latest.loc["SH600202", "score_fact"]), float(latest.loc["SH600201", "score_fact"]))
    assert np.isclose(float(latest.loc["SH600202", "score_full"]), float(latest.loc["SH600201", "score_full"]))


def test_export_dividend_buyback_panel_fails_closed_before_network_and_syncs_is_financial_broad(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CR P1-2 & P1-3:
    1) Local Hub-v2 / Stage6 check must fail closed BEFORE any EastMoney/AkShare network fetch;
    2) When features_meta.json is absent, panel `is_financial_broad` and exported CSV column must stay
       100% aligned with `is_fin_mat` fallback IDs {12, 43, 106, 119} (never silently writing "0").
    """
    def _forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network fetch must NOT be called before local Hub-v2/Stage6 validation")

    monkeypatch.setattr("cn_limit_lab._live_signals_dividend.fetch_repurchase_ledger_em", _forbid_network)
    monkeypatch.setattr("cn_limit_lab._live_signals_dividend.fetch_etf_benchmark_navs", _forbid_network)

    # 1) Empty isolated hub_root -> fail closed immediately with zero network calls
    empty_hub = tmp_path / "empty_hub"
    with pytest.raises((FileNotFoundError, RuntimeError)):
        export_a1_div(hub_root=empty_hub, out_root=empty_hub / "live_picks")

    # 2) Missing features_meta.json -> is_fin_mat falls back to {12, 43, 106, 119};
    #    bank stock (ind=119) with NaN FCF/OCF passes fin_has_profit (ROE>=7.5%, E/P>=6%) AND MUST write is_financial_broad=True ("1")!
    hub_root = tmp_path / "hub_no_meta"
    stage6_dir = tmp_path / "stage6_no_meta"
    cache_dir = hub_root / "dividend_buyback_cache"
    out_root = hub_root / "live_picks"
    (hub_root / "silver" / "bars_1d" / "equities").mkdir(parents=True)
    (hub_root / "features" / "fg_price_vol").mkdir(parents=True)
    (hub_root / "features" / "fg_pit_fundamental").mkdir(parents=True)
    stage6_dir.mkdir(parents=True)
    cache_dir.mkdir(parents=True)

    pd.DataFrame([
        {
            "code": "SH600036",
            "name": "招商银行",
            "purpose": "other",
            "pit_plan_notice_date": "2025-01-02",
            "pit_exec_notice_date": "2025-01-03",
            "plan_amt_lower": 0.0,
            "exec_amt": 0.0,
        }
    ]).to_parquet(cache_dir / "pit_repurchase_em.parquet", index=False)
    pd.DataFrame([
        {"date": pd.Timestamp("2025-01-20"), "code": "SH515450", "name": "红利低波50", "unit_nav": 1.0, "daily_ret": 0.0, "tr_nav": 1.0}
    ]).to_parquet(cache_dir / "etf_dividend_benchmarks.parquet", index=False)
    monkeypatch.setattr(
        "cn_limit_lab._live_signals_dividend.load_security_names",
        lambda _hub_root: {"SH600036": "招商银行", "SZ000651": "格力电器"},
    )

    dates = pd.bdate_range("2025-01-02", periods=12)
    eq_rows: list[dict[str, Any]] = []
    pv_rows: list[dict[str, Any]] = []
    pf_rows: list[dict[str, Any]] = []
    s6_rows: list[dict[str, Any]] = []
    for dt in dates:
        for code, ind_id, fcf_v, ocf_v in (
            ("SH600036", 119, np.nan, 0.0),   # bank fallback ID 119 -> only passes via fin_has_profit
            ("SZ000651", 31, 0.06, 0.07),     # non-financial
        ):
            eq_rows.append({
                "date": dt,
                "code": code,
                "raw_close": 35.0,
                "adj_close": 35.0,
                "amount_yuan": 5.0e7,
                "turn_pct": 0.6,
                "circ_mv": 2.0e10,
                "listed_days": 800.0,
                "industry_id": ind_id,
                "is_st": 0.0,
                "exact_pit_fin_risk": 0.0,
            })
            pv_rows.append({"date": dt, "code": code, "vol_60": 0.18, "roc_20": 0.02})
            pf_rows.append({
                "date": dt,
                "code": code,
                "pit_ep": 0.12,
                "pit_bp": 1.0,
                "pit_roe_val": 0.14,
                "pit_ocf_yield": ocf_v,
            })
            s6_rows.append({
                "date": dt,
                "code": code,
                "pit_div_yield_ttm_cn": 0.055,
                "pit_div_continuity_3y": 3.0,
                "pit_fcf_yield_cn": fcf_v,
                "pit_share_dilution_yoy": 0.0,
                "pit_yjyg_loss_veto": 0.0,
                "pit_quality_veto_cn": 0.0,
            })
    pd.DataFrame(eq_rows).to_parquet(hub_root / "silver" / "bars_1d" / "equities" / "year=2025.parquet", index=False)
    pd.DataFrame(pv_rows).to_parquet(hub_root / "features" / "fg_price_vol" / "year=2025.parquet", index=False)
    pd.DataFrame(pf_rows).to_parquet(hub_root / "features" / "fg_pit_fundamental" / "year=2025.parquet", index=False)
    pd.DataFrame(s6_rows).to_parquet(stage6_dir / "stage6_cn_stock_orth_panel.parquet", index=False)

    export_dividend_buyback_panel(
        hub_root=hub_root,
        stage6_dir=stage6_dir,
        cache_dir=cache_dir,
        seed_dir=tmp_path / "unused_seed",
        refresh_network=False,
    )
    panel = pd.read_parquet(cache_dir / "dividend_buyback_daily_panel.parquet")
    latest = panel.loc[panel["date"] == dates[-1]].set_index("code")
    assert bool(latest.loc["SH600036", "is_financial_broad"]) is True
    assert bool(latest.loc["SZ000651", "is_financial_broad"]) is False

    res = export_a1_div(
        hub_root=hub_root,
        out_root=out_root,
        cache_dir=cache_dir,
        stage6_dir=stage6_dir,
        names_map={"SH600036": "招商银行", "SZ000651": "格力电器"},
    )
    csv_file = out_root / "a1_div" / f"picks_{res['latest_date']}.csv"
    with csv_file.open("r", encoding="utf-8", newline="") as fh:
        by_code = {r["code"]: r for r in csv.DictReader(fh)}
    assert by_code["SH600036"]["is_financial_broad"] == "1"
    assert by_code["SZ000651"]["is_financial_broad"] == "0"

