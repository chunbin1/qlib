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
    build_pit_repurchase_matrices,
    classify_repurchase_purpose,
    export_a1_div,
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

    # Isolated hub_root without panel_pq must fail closed instead of leaking into ~/.qlib/cn_opt_roadmap
    empty_hub = tmp_path / "isolated_empty_hub"
    with pytest.raises((FileNotFoundError, RuntimeError)):
        export_a1_div(hub_root=empty_hub, out_root=empty_hub / "live_picks")
