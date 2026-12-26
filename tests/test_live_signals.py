from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cn_limit_lab.live_signals import (
    STRATEGY_SPECS,
    _fill_star_oof_missing_dates,
    _resolve_trades_payload_for_write,
    build_trades_from_daily_targets,
)


def _cs_rank_pct(df: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    masked = df.where(mask)
    return masked.rank(axis=1, pct=True)


def test_fill_star_oof_missing_dates_backfills_d20_independently_when_plus_and_pure_are_current():
    cal = pd.DatetimeIndex(
        [
            "2023-01-03",
            "2026-11-26",
            "2026-11-27",
            "2026-12-15",
        ]
    )
    star_cols = ["SH688001", "SH688002", "SH688003"]
    all_cols = star_cols + ["SH600000"]

    oof_plus = pd.DataFrame(np.nan, index=cal, columns=all_cols, dtype="float32")
    oof_pure = pd.DataFrame(np.nan, index=cal, columns=all_cols, dtype="float32")
    oof_d20 = pd.DataFrame(np.nan, index=cal, columns=all_cols, dtype="float32")

    # plus & pure already stitched through 2026-12-15
    for dt in cal:
        oof_plus.loc[dt, star_cols] = [0.1, 0.2, 0.3]
        oof_pure.loc[dt, star_cols] = [0.3, 0.2, 0.1]

    # d20 stops at 2026-11-26 (missing 2026-11-27 and 2026-12-15)
    for dt in cal[:2]:
        oof_d20.loc[dt, star_cols] = [0.4, 0.5, 0.6]

    mom60_sh_all = pd.DataFrame(
        {
            "SH688001": [1.0, 2.0, 0.15, 0.25],
            "SH688002": [1.1, 2.1, 0.35, 0.45],
            "SH688003": [1.2, 2.2, 0.55, 0.65],
            "SH600000": [9.0, 9.0, 9.0, 9.0],
        },
        index=cal,
        dtype="float32",
    )

    called_dates: list[list[pd.Timestamp]] = []

    def _fake_score_live(dts: list[pd.Timestamp], cols: list[str]):
        called_dates.append(list(dts))
        raise AssertionError("score_live_fn should not be called when oof_plus and oof_pure have no missing dates")

    out_plus, out_pure, out_d20 = _fill_star_oof_missing_dates(
        cal, star_cols, oof_plus.copy(), oof_pure.copy(), oof_d20.copy(), mom60_sh_all, _fake_score_live
    )

    assert called_dates == []
    # Historical OOF (<= 2026-11-26) must remain untouched
    np.testing.assert_allclose(out_d20.loc["2023-01-03", star_cols].to_numpy(), [0.4, 0.5, 0.6], rtol=0, atol=1e-6)
    np.testing.assert_allclose(out_d20.loc["2026-11-26", star_cols].to_numpy(), [0.4, 0.5, 0.6], rtol=0, atol=1e-6)
    # Missing d20 dates (2026-11-27, 2026-12-15) must be filled with mom60_sh_all
    np.testing.assert_allclose(out_d20.loc["2026-11-27", star_cols].to_numpy(), [0.15, 0.35, 0.55], rtol=0, atol=1e-6)
    np.testing.assert_allclose(out_d20.loc["2026-12-15", star_cols].to_numpy(), [0.25, 0.45, 0.65], rtol=0, atol=1e-6)

    # Combined v4_sig must be non-NaN on 2026-11-27 and 2026-12-15
    star_liq30 = pd.DataFrame(False, index=cal, columns=all_cols)
    star_liq30[star_cols] = True
    p1 = _cs_rank_pct(out_plus, star_liq30)
    p2 = _cs_rank_pct(out_d20, star_liq30)
    p3 = _cs_rank_pct(out_pure, star_liq30)
    v4_sig = (0.55 * p1 + 0.25 * p2 + 0.20 * p3).astype("float32")
    assert v4_sig.loc["2026-11-27", star_cols].notna().all()
    assert v4_sig.loc["2026-12-15", star_cols].notna().all()


def test_fill_star_oof_missing_dates_only_overwrites_missing_branch_dates():
    cal = pd.DatetimeIndex(["2026-11-26", "2026-11-27", "2026-12-15"])
    star_cols = ["SH688001", "SH688002"]

    oof_plus = pd.DataFrame([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], index=cal, columns=star_cols, dtype="float32")
    oof_pure = pd.DataFrame([[0.2, 0.1], [0.4, 0.3], [np.nan, np.nan]], index=cal, columns=star_cols, dtype="float32")
    oof_d20 = pd.DataFrame([[0.7, 0.8], [np.nan, np.nan], [np.nan, np.nan]], index=cal, columns=star_cols, dtype="float32")
    mom60 = pd.DataFrame([[9.0, 9.0], [1.0, 2.0], [3.0, 4.0]], index=cal, columns=star_cols, dtype="float32")

    scored_calls: list[list[pd.Timestamp]] = []

    def _fake_score(dts: list[pd.Timestamp], cols: list[str]):
        scored_calls.append(list(dts))
        idx = pd.DatetimeIndex(dts)
        return (
            pd.DataFrame([[99.0, 99.0] for _ in dts], index=idx, columns=cols, dtype="float32"),
            pd.DataFrame([[0.8, 0.9] for _ in dts], index=idx, columns=cols, dtype="float32"),
        )

    out_plus, out_pure, out_d20 = _fill_star_oof_missing_dates(
        cal, star_cols, oof_plus.copy(), oof_pure.copy(), oof_d20.copy(), mom60, _fake_score
    )

    # Only 2026-12-15 needed live scoring (for oof_pure)
    assert scored_calls == [[pd.Timestamp("2026-12-15")]]
    # oof_plus was NOT missing on 2026-12-15, so it must NOT be overwritten by 99.0
    np.testing.assert_allclose(out_plus.loc["2026-12-15", star_cols].to_numpy(), [0.5, 0.6], rtol=0, atol=1e-6)
    # oof_pure was filled on 2026-12-15 only
    np.testing.assert_allclose(out_pure.loc["2026-11-27", star_cols].to_numpy(), [0.4, 0.3], rtol=0, atol=1e-6)
    np.testing.assert_allclose(out_pure.loc["2026-12-15", star_cols].to_numpy(), [0.8, 0.9], rtol=0, atol=1e-6)
    # oof_d20 filled on 2026-11-27 and 2026-12-15
    np.testing.assert_allclose(out_d20.loc["2026-11-26", star_cols].to_numpy(), [0.7, 0.8], rtol=0, atol=1e-6)
    np.testing.assert_allclose(out_d20.loc["2026-11-27", star_cols].to_numpy(), [1.0, 2.0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(out_d20.loc["2026-12-15", star_cols].to_numpy(), [3.0, 4.0], rtol=0, atol=1e-6)


def test_build_trades_metadata_and_pending_trades_do_not_pollute_executed_ledger():
    spec = STRATEGY_SPECS["micro_m1_focal_k6_etf"]
    cal_dates = ["2026-12-08", "2026-12-09", "2026-12-15"]
    picks_by_date = {
        "2026-12-08": [
            {"code": "SZ000001", "asset_type": "stock", "sleeve": "micro", "target_weight": 0.5, "rank": 1, "close": 10.0},
            {"code": "SZ000002", "asset_type": "stock", "sleeve": "micro", "target_weight": 0.5, "rank": 2, "close": 20.0},
        ],
        "2026-12-09": [
            {"code": "SZ000001", "asset_type": "stock", "sleeve": "micro", "target_weight": 0.5, "rank": 1, "close": 10.5},
            {"code": "SZ000002", "asset_type": "stock", "sleeve": "micro", "target_weight": 0.5, "rank": 2, "close": 20.5},
        ],
        # Last day triggers 1 SELL (SZ000002 dropped out) + 1 BUY (SZ000003 entered)
        "2026-12-15": [
            {"code": "SZ000001", "asset_type": "stock", "sleeve": "micro", "target_weight": 0.5, "rank": 1, "close": 11.0},
            {"code": "SZ000003", "asset_type": "stock", "sleeve": "micro", "target_weight": 0.5, "rank": 2, "close": 30.25},
        ],
    }
    sc_exp = {"2026-12-08": 1.0, "2026-12-09": 1.0, "2026-12-15": 1.0}
    def_exp = {"2026-12-08": 0.0, "2026-12-09": 0.0, "2026-12-15": 0.0}
    names = {"SZ000001": "平安银行", "SZ000002": "万科A", "SZ000003": "新调入股"}

    open_prices = {
        ("2026-12-09", "SZ000001"): 10.12,
        ("2026-12-09", "SZ000002"): 20.34,
    }

    payload = build_trades_from_daily_targets(
        "micro_m1_focal_k6_etf",
        spec,
        cal_dates,
        picks_by_date,
        sc_exp,
        def_exp,
        lambda dt, code: open_prices.get((dt, code)),
        names,
    )

    # Executed ledger only contains 2026-12-09 T+1 fills from 2026-12-08 signal
    assert payload["total"] == 2
    assert len(payload["trades"]) == 2
    assert all(t["date"] == "2026-12-09" for t in payload["trades"])

    # Coverage metadata
    assert payload["backtest_end_date"] == "2026-12-15"
    assert payload["latest_trade_date"] == "2026-12-09"
    assert payload["pending_signal_date"] == "2026-12-15"

    # Pending trades reflect 2026-12-15 close signal (SELL before BUY)
    pending = payload["pending_trades"]
    assert len(pending) == 2
    assert pending[0]["action"] == "SELL"
    assert pending[0]["code"] == "SZ000002"
    assert pending[0]["signal_date"] == "2026-12-15"
    assert pending[0]["price"] == 20.5  # fallback to prev close since dropped from watchlist
    assert pending[0]["weight_pct"] == 0.0
    assert pending[0]["weight_change_pct"] == -50.0
    assert pending[0]["regime"] == "bull"
    assert pending[0]["reason"]

    assert pending[1]["action"] == "BUY"
    assert pending[1]["code"] == "SZ000003"
    assert pending[1]["signal_date"] == "2026-12-15"
    assert pending[1]["price"] == 30.25  # last day's close
    assert pending[1]["weight_pct"] == 50.0
    assert pending[1]["weight_change_pct"] == 50.0
    assert pending[1]["regime"] == "bull"
    assert "Rank #2" in pending[1]["reason"]

    # When last day holdings are unchanged from previous day, pending_trades must be []
    no_rebal_picks = dict(picks_by_date)
    no_rebal_picks["2026-12-15"] = picks_by_date["2026-12-09"]
    payload_no_pending = build_trades_from_daily_targets(
        "micro_m1_focal_k6_etf",
        spec,
        cal_dates,
        no_rebal_picks,
        sc_exp,
        def_exp,
        lambda dt, code: open_prices.get((dt, code)),
        names,
    )
    assert payload_no_pending["backtest_end_date"] == "2026-12-15"
    assert payload_no_pending["pending_signal_date"] == "2026-12-15"
    assert payload_no_pending["pending_trades"] == []


def test_build_trades_single_day_and_empty_calendar():
    spec = STRATEGY_SPECS["micro_m1_focal_k6_etf"]

    # Empty calendar
    empty_payload = build_trades_from_daily_targets(
        "micro_m1_focal_k6_etf", spec, [], {}, {}, {}, lambda dt, code: None, {}
    )
    assert empty_payload["total"] == 0
    assert empty_payload["trades"] == []
    assert empty_payload["backtest_end_date"] is None
    assert empty_payload["latest_trade_date"] is None
    assert empty_payload["pending_signal_date"] is None
    assert empty_payload["pending_trades"] == []

    # Single-day calendar -> 0 executed trades, initial holdings in pending_trades
    single_payload = build_trades_from_daily_targets(
        "micro_m1_focal_k6_etf",
        spec,
        ["2026-12-15"],
        {
            "2026-12-15": [
                {"code": "SZ000001", "asset_type": "stock", "sleeve": "micro", "target_weight": 1.0, "rank": 1, "close": 12.34}
            ]
        },
        {"2026-12-15": 1.0},
        {"2026-12-15": 0.0},
        lambda dt, code: None,
        {"SZ000001": "测试股"},
    )
    assert single_payload["total"] == 0
    assert single_payload["trades"] == []
    assert single_payload["backtest_end_date"] == "2026-12-15"
    assert single_payload["latest_trade_date"] is None
    assert single_payload["pending_signal_date"] == "2026-12-15"
    assert len(single_payload["pending_trades"]) == 1
    assert single_payload["pending_trades"][0]["action"] == "BUY"
    assert single_payload["pending_trades"][0]["price"] == 12.34


def test_resolve_trades_payload_for_write_skip_backtest_updates_metadata_and_preserves_history(tmp_path: Path):
    old_trades = [
        {
            "date": "2026-12-09",
            "code": "SZ000001",
            "name": "平安银行",
            "action": "BUY",
            "price": 10.12,
            "weight_pct": 16.67,
            "weight_change_pct": 16.67,
            "regime": "RISK_ON",
            "reason": "历史保留记录",
        }
    ]
    trades_path = tmp_path / "trades.json"

    # Case 1: Existing legacy trades.json missing new meta fields; no newer executed trades
    legacy_existing = {
        "strategy": "micro_m1_focal_k6_etf",
        "generated_at": "2026-12-14T00:00:00+00:00",
        "total": 1,
        "trades": old_trades,
    }
    trades_path.write_text(json.dumps(legacy_existing, ensure_ascii=False), encoding="utf-8")

    fresh_same_exec = {
        "strategy": "micro_m1_focal_k6_etf",
        "generated_at": "2026-12-15T08:00:00+00:00",
        "total": 1,
        "backtest_end_date": "2026-12-15",
        "latest_trade_date": "2026-12-09",
        "pending_signal_date": "2026-12-15",
        "pending_trades": [
            {
                "signal_date": "2026-12-15",
                "code": "SZ000002",
                "name": "万科A",
                "action": "BUY",
                "price": 9.88,
                "weight_pct": 16.67,
                "weight_change_pct": 16.67,
                "regime": "RISK_ON",
                "reason": "调入",
            }
        ],
        "trades": [
            {
                "date": "2026-12-09",
                "code": "SZ000001",
                "name": "平安银行",
                "action": "BUY",
                "price": 10.99,  # different price in fresh; must NOT overwrite old_trades!
                "weight_pct": 16.67,
                "weight_change_pct": 16.67,
                "regime": "RISK_ON",
                "reason": "不应覆盖历史",
            }
        ],
    }

    resolved = _resolve_trades_payload_for_write(tmp_path, fresh_same_exec, skip_backtest=True)
    assert resolved is not None
    assert resolved["trades"] == old_trades
    assert resolved["total"] == 1
    assert resolved["generated_at"] == "2026-12-15T08:00:00+00:00"
    assert resolved["backtest_end_date"] == "2026-12-15"
    assert resolved["latest_trade_date"] == "2026-12-09"
    assert resolved["pending_signal_date"] == "2026-12-15"
    assert resolved["pending_trades"] == fresh_same_exec["pending_trades"]

    # Case 2: Write resolved back; calling again with identical meta & no newer trades returns None
    trades_path.write_text(json.dumps(resolved, ensure_ascii=False), encoding="utf-8")
    resolved_noop = _resolve_trades_payload_for_write(tmp_path, fresh_same_exec, skip_backtest=True)
    assert resolved_noop is None

    # Case 3: Next day (2026-12-16) no new executed trade, but backtest_end_date & pending_trades changed
    fresh_next_day = {
        **fresh_same_exec,
        "generated_at": "2026-12-16T08:00:00+00:00",
        "backtest_end_date": "2026-12-16",
        "pending_signal_date": "2026-12-16",
        "pending_trades": [],
    }
    resolved_meta_upd = _resolve_trades_payload_for_write(tmp_path, fresh_next_day, skip_backtest=True)
    assert resolved_meta_upd is not None
    assert resolved_meta_upd["trades"] == old_trades
    assert resolved_meta_upd["backtest_end_date"] == "2026-12-16"
    assert resolved_meta_upd["latest_trade_date"] == "2026-12-09"
    assert resolved_meta_upd["pending_signal_date"] == "2026-12-16"
    assert resolved_meta_upd["pending_trades"] == []

    # Case 4: Historical `--date` rerun (2026-12-10 < existing 2026-12-15) must NOT roll back watermark or pending_trades
    fresh_historical = {
        **fresh_same_exec,
        "generated_at": "2026-12-15T09:00:00+00:00",
        "backtest_end_date": "2026-12-10",
        "pending_signal_date": "2026-12-10",
        "pending_trades": [
            {
                "signal_date": "2026-12-10",
                "code": "SZ000999",
                "name": "旧日期调仓",
                "action": "BUY",
                "price": 5.0,
                "weight_pct": 16.67,
                "weight_change_pct": 16.67,
                "regime": "bull",
                "reason": "不应倒退",
            }
        ],
    }
    assert _resolve_trades_payload_for_write(tmp_path, fresh_historical, skip_backtest=True) is None

    # Case 5: Legacy fresh_payload without meta keys must NOT trigger rewrite or wipe existing metadata
    legacy_fresh_no_newer = {
        "strategy": "micro_m1_focal_k6_etf",
        "generated_at": "2026-12-15T10:00:00+00:00",
        "total": 1,
        "trades": old_trades,
    }
    assert _resolve_trades_payload_for_write(tmp_path, legacy_fresh_no_newer, skip_backtest=True) is None

    legacy_fresh_with_newer = {
        "strategy": "micro_m1_focal_k6_etf",
        "generated_at": "2026-12-15T11:00:00+00:00",
        "total": 2,
        "trades": [
            {
                "date": "2026-12-12",
                "code": "SZ000002",
                "name": "万科A",
                "action": "BUY",
                "price": 9.88,
                "weight_pct": 16.67,
                "weight_change_pct": 16.67,
                "regime": "bull",
                "reason": "新增成交",
            },
            *old_trades,
        ],
    }
    resolved_legacy_merge = _resolve_trades_payload_for_write(tmp_path, legacy_fresh_with_newer, skip_backtest=True)
    assert resolved_legacy_merge is not None
    assert resolved_legacy_merge["total"] == 2
    assert resolved_legacy_merge["latest_trade_date"] == "2026-12-12"
    assert resolved_legacy_merge["backtest_end_date"] == "2026-12-15"
    assert resolved_legacy_merge["pending_signal_date"] == "2026-12-15"
    assert resolved_legacy_merge["pending_trades"] == fresh_same_exec["pending_trades"]


def test_m2_microsoft_spec_and_signal_blend_with_graceful_fallback() -> None:
    from cn_data_hub.v2.micro_5m import MICRO_5M_CORE8_COLS
    from cn_limit_lab.live_signals import (
        blend_m2_microsoft_signal,
        build_m2_zero_ml_5m_composite,
    )

    assert "micro_m2_microsoft_k6_etf" in STRATEGY_SPECS
    spec = STRATEGY_SPECS["micro_m2_microsoft_k6_etf"]
    assert "M2 MicroSoft" in spec["name"]
    assert spec["topk"] == 6
    assert spec["buffer_rank"] == 18
    assert spec["rebalance_period"] == 5
    assert spec["default_capital"] == 250_000.0

    # Construct 3 dates x 10 stocks:
    # Day 0: 100% 5m coverage -> 0.85 * Z(FocalMS) + 0.15 * Z(score_5m)
    # Day 1: 50% 5m coverage (<80% threshold) -> graceful fallback to 100% Z(FocalMS)
    # Day 2: 0% 5m coverage (QMT outage) -> graceful fallback to 100% Z(FocalMS)
    cal = pd.DatetimeIndex(["2026-10-28", "2026-10-29", "2026-10-30"])
    codes = [f"SZ0000{i:02d}" for i in range(1, 11)]
    pm = np.ones((3, 10), dtype=bool)
    fms = np.tile(np.linspace(-1.0, 1.0, 10, dtype=np.float32), (3, 1))

    rows_5m: list[dict] = []
    # Day 0: stock 9 has highest fms (+1.0) but TERRIBLE 5m microstructure (highest values on all 8 factors!)
    for j, c in enumerate(codes):
        row = {"date": cal[0], "code": c}
        for col in MICRO_5M_CORE8_COLS:
            row[col] = float(j)  # higher = more dangerous (sign = -1)
        rows_5m.append(row)
    # Day 1: only 5/10 stocks present (50% < 80% -> must fall back!)
    for j, c in enumerate(codes[:5]):
        row = {"date": cal[1], "code": c}
        for col in MICRO_5M_CORE8_COLS:
            row[col] = float(j)
        rows_5m.append(row)
    fg_df = pd.DataFrame(rows_5m)

    score_5m = build_m2_zero_ml_5m_composite(fg_df, cal, codes, pm)
    # Day 0: stock 0 had lowest 5m danger -> highest score_5m; stock 9 had highest danger -> lowest score_5m
    assert score_5m[0, 0] > score_5m[0, 9]

    blended, diag = blend_m2_microsoft_signal(fms, score_5m, pm, min_coverage=0.80)
    assert diag["fallback_mask"].tolist() == [False, True, True]
    assert diag["coverage_by_day"][0] == pytest.approx(1.0)
    assert diag["coverage_by_day"][1] == pytest.approx(0.5)
    assert diag["coverage_by_day"][2] == pytest.approx(0.0)

    # On Day 0 (5m active), stock 9's score is pulled DOWN relative to pure Z(fms) while stock 0 is pulled UP
    from cn_limit_lab.micro_limit.micro_limit_engine import cs_zscore_np

    zb = np.nan_to_num(cs_zscore_np(fms, pm), nan=0.0)
    assert blended[0, 0] > zb[0, 0]
    assert blended[0, 9] < zb[0, 9]
    # On Day 1 & Day 2 (fallback active), blended equals pure Z(fms) bit-for-bit!
    np.testing.assert_allclose(blended[1], zb[1], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(blended[2], zb[2], rtol=0.0, atol=0.0)

    # Truncation invariance: cutting off Day 1 & Day 2 produces exact 0.0 diff on Day 0
    blended_trunc, _ = blend_m2_microsoft_signal(fms[:1], score_5m[:1], pm[:1], min_coverage=0.80)
    assert float(np.max(np.abs(blended[:1] - blended_trunc))) == 0.0


def test_m2_microsoft_trade_reason_prefix() -> None:
    spec = STRATEGY_SPECS["micro_m2_microsoft_k6_etf"]
    picks = {
        "2026-10-28": [],
        "2026-10-29": [
            {"code": "SZ000001", "asset_type": "stock", "sleeve": "small_cap", "target_weight": 0.166667, "rank": 1, "close": 10.0}
        ],
    }
    res = build_trades_from_daily_targets(
        "micro_m2_microsoft_k6_etf",
        spec,
        ["2026-10-28", "2026-10-29", "2026-10-30"],
        picks,
        {"2026-10-28": 1.0, "2026-10-29": 1.0, "2026-10-30": 1.0},
        {"2026-10-28": 0.0, "2026-10-29": 0.0, "2026-10-30": 0.0},
        lambda dt, code: 10.0,
        {"SZ000001": "平安银行"},
    )
    assert res["total"] == 1
    assert "M2 MicroSoft" in res["trades"][0]["reason"]


def test_cr_m2_missing_core_column_triggers_safe_fallback() -> None:
    """CR Important #9: missing any of the 8 core columns must NOT silently compute partial composite."""
    from cn_data_hub.v2.micro_5m import MICRO_5M_CORE8_COLS
    from cn_limit_lab.live_signals import (
        blend_m2_microsoft_signal,
        build_m2_zero_ml_5m_composite,
    )

    cal = pd.DatetimeIndex(["2026-10-30"])
    codes = [f"SZ0000{i:02d}" for i in range(1, 11)]
    pm = np.ones((1, 10), dtype=bool)
    fms = np.linspace(-1.0, 1.0, 10, dtype=np.float32).reshape(1, 10)

    # Provide only 6 of the 8 required columns (missing 2!)
    partial_cols = list(MICRO_5M_CORE8_COLS[:6])
    rows = [{"date": cal[0], "code": c, **{col: float(j) for col in partial_cols}} for j, c in enumerate(codes)]
    score_5m = build_m2_zero_ml_5m_composite(pd.DataFrame(rows), cal, codes, pm)
    assert np.isnan(score_5m).all()
    _, diag = blend_m2_microsoft_signal(fms, score_5m, pm, min_coverage=0.80)
    assert bool(diag["fallback_mask"][0]) is True


def test_cr2_persist_live_focal_preds_and_retrain_m1_m2_strict_exit(tmp_path: Path) -> None:
    """CR2 P2-1 & P2-3:
    - _persist_live_focal_preds atomically upserts post-OOF FocalMS predictions without duplicates/NaNs.
    - retrain_m1.sh strict-fails on M2 refresh failure iff CBQ_RETRAIN_STRATEGY=micro_m2_microsoft_k6_etf.
    """
    import os
    import subprocess
    from cn_limit_lab.live_signals import _persist_live_focal_preds

    hub = tmp_path / "hub_v2"
    df1 = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-12-15"), "code": "SZ000001", "focal_minesweep_blend": 1.25},
            {"date": pd.Timestamp("2026-12-15"), "code": "SZ000002", "focal_minesweep_blend": float("nan")},
        ]
    )
    out_p = _persist_live_focal_preds(df1, hub_root=hub)
    assert out_p is not None and out_p.is_file()
    got1 = pd.read_parquet(out_p)
    assert len(got1) == 1 and got1["code"].tolist() == ["SZ000001"]

    df2 = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-12-15"), "code": "SZ000001", "focal_minesweep_blend": 1.75},
            {"date": pd.Timestamp("2026-12-16"), "code": "SZ000002", "focal_minesweep_blend": 0.50},
        ]
    )
    _persist_live_focal_preds(df2, hub_root=hub)
    got2 = pd.read_parquet(out_p)
    assert len(got2) == 2
    # Append-Only anti-backfill: existing frozen 2026-12-15 score (1.25) is preserved by default
    assert float(got2.loc[got2["code"] == "SZ000001", "focal_minesweep_blend"].iloc[0]) == pytest.approx(1.25)
    # Explicit allow_overwrite=True permits intentional recomputation
    _persist_live_focal_preds(df2, hub_root=hub, allow_overwrite=True)
    got3 = pd.read_parquet(out_p)
    assert float(got3.loc[got3["code"] == "SZ000001", "focal_minesweep_blend"].iloc[0]) == pytest.approx(1.75)

    # Verify retrain_m1.sh refresh_live_signals behavior with fake PYTHON that fails on M2
    script_path = Path(__file__).resolve().parents[1] / "cn_limit_lab" / "micro_limit" / "retrain_m1.sh"
    assert script_path.is_file()
    fake_py = tmp_path / "fake_py.sh"
    fake_py.write_text(
        "#!/usr/bin/env bash\n"
        'for arg in "$@"; do\n'
        '  if [[ "$arg" == "micro_m2_microsoft_k6_etf" ]]; then exit 7; fi\n'
        "done\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)
    # Extract refresh_live_signals function body and invoke with fake PYTHON
    src = script_path.read_text(encoding="utf-8")
    fn_start = src.index("refresh_live_signals()")
    fn_end = src.index("\nif [[ \"$DRY_RUN\"", fn_start)
    fn_code = src[fn_start:fn_end]

    harness = f'set -euo pipefail\nPYTHON="{fake_py}"\nHUB_ROOT="{hub}"\n{fn_code}\nrefresh_live_signals\n'
    # Case A: M1 retrain -> M2 failure tolerated (rc=0)
    r_m1 = subprocess.run(
        ["bash", "-c", harness],
        env={**os.environ, "CBQ_RETRAIN_STRATEGY": "micro_m1_focal_k6_etf"},
        capture_output=True,
        text=True,
    )
    assert r_m1.returncode == 0
    assert "WARN" in r_m1.stderr
    # Case B: M2 retrain -> M2 failure strictly propagates non-zero exit code!
    r_m2 = subprocess.run(
        ["bash", "-c", harness],
        env={**os.environ, "CBQ_RETRAIN_STRATEGY": "micro_m2_microsoft_k6_etf"},
        capture_output=True,
        text=True,
    )
    assert r_m2.returncode == 7



