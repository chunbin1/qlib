"""Offline unit tests for `cn_limit_lab.live_signals` `trades.json` export & true funnel counts."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pytest

from cn_limit_lab.live_signals import (
    STRATEGY_SPECS,
    _resolve_trades_payload_for_write,
    _write_strategy_outputs,
    build_trades_from_daily_targets,
)


def _sample_picks_and_prices() -> tuple[list[str], dict[str, list[dict[str, Any]]], dict[str, float], dict[str, float], dict[tuple[str, str], float]]:
    dates = ["2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15"]
    picks = {
        # Day 0 signal -> executes on 2026-12-11 open: BUY A (50%), BUY B (50%)
        "2026-12-10": [
            {"code": "SZ301037", "asset_type": "stock", "sleeve": "small_cap", "target_weight": 0.5, "score": 1.2, "rank": 1, "close": 9.50},
            {"code": "SZ300001", "asset_type": "stock", "sleeve": "small_cap", "target_weight": 0.5, "score": 1.1, "rank": 2, "close": 15.00},
        ],
        # Day 1 signal -> executes on 2026-12-14 open: B drops out of buffer (rank 24 > 18), C enters (rank 1)
        "2026-12-11": [
            {"code": "SZ301037", "asset_type": "stock", "sleeve": "small_cap", "target_weight": 0.5, "score": 1.3, "rank": 2, "close": 9.90},
            {"code": "SH600001", "asset_type": "stock", "sleeve": "small_cap", "target_weight": 0.5, "score": 1.5, "rank": 1, "close": 8.10},
            {"code": "SZ300001", "asset_type": "stock", "sleeve": "small_cap", "target_weight": 0.0, "score": 0.2, "rank": 24, "close": 14.50},
        ],
        # Day 2 signal -> executes on 2026-12-15 open: panic brake -> SELL all stocks, BUY Gold ETF (100%)
        "2026-12-14": [
            {"code": "SH518880", "asset_type": "etf", "sleeve": "etf_def", "target_weight": 1.0, "score": 1.0, "rank": 1, "close": 5.80},
        ],
        # Day 3 signal (latest date, T+1 not yet executed in history)
        "2026-12-15": [
            {"code": "SH518880", "asset_type": "etf", "sleeve": "etf_def", "target_weight": 1.0, "score": 1.0, "rank": 1, "close": 5.85},
        ],
    }
    sc_exp = {"2026-12-10": 1.0, "2026-12-11": 1.0, "2026-12-14": 0.0, "2026-12-15": 0.0}
    def_exp = {"2026-12-10": 0.0, "2026-12-11": 0.0, "2026-12-14": 1.0, "2026-12-15": 1.0}
    open_prices = {
        ("2026-12-11", "SZ301037"): 9.78,
        ("2026-12-11", "SZ300001"): 15.20,
        ("2026-12-14", "SZ300001"): 14.40,
        ("2026-12-14", "SH600001"): 8.25,
        ("2026-12-15", "SZ301037"): 9.60,
        ("2026-12-15", "SH600001"): 8.05,
        ("2026-12-15", "SH518880"): 5.812,
    }
    return dates, picks, sc_exp, def_exp, open_prices


def test_build_trades_schema_causal_next_open_and_newest_first() -> None:
    dates, picks, sc_exp, def_exp, open_prices = _sample_picks_and_prices()
    names = {
        "SZ301037": "保立佳",
        "SZ300001": "特锐德",
        "SH600001": "邯郸钢铁",
        "SH518880": "华安黄金ETF",
    }
    spec = STRATEGY_SPECS["micro_m1_focal_k6_etf"]
    payload = build_trades_from_daily_targets(
        "micro_m1_focal_k6_etf",
        spec,
        dates,
        picks,
        sc_exp,
        def_exp,
        lambda dt, code: open_prices.get((dt, code)),
        names,
        min_weight_delta=0.01,
        is_macro_etf=False,
    )

    assert payload["strategy"] == "micro_m1_focal_k6_etf"
    assert payload["total"] == len(payload["trades"]) == 7
    assert "generated_at" in payload

    required_keys = {"date", "code", "name", "action", "price", "weight_pct", "weight_change_pct", "regime", "reason"}
    for tr in payload["trades"]:
        assert required_keys.issubset(tr.keys())
        assert tr["action"] in {"BUY", "SELL"}
        assert tr["price"] is not None and tr["price"] > 0

    # Strictly newest date first, and on same date SELL precedes BUY
    tx_dates = [tr["date"] for tr in payload["trades"]]
    assert tx_dates == sorted(tx_dates, reverse=True)
    d15 = [tr for tr in payload["trades"] if tr["date"] == "2026-12-15"]
    assert [tr["action"] for tr in d15] == ["SELL", "SELL", "BUY"]
    assert d15[0]["regime"] == "bear"
    assert "急刹触发切换防守ETF" in d15[0]["reason"]
    assert d15[0]["weight_pct"] == 0.0 and d15[0]["weight_change_pct"] == -50.0
    assert d15[2]["code"] == "SH518880" and d15[2]["price"] == 5.812 and d15[2]["weight_change_pct"] == 100.0

    # Verify buffer exit reason on 2026-12-14 & T+1 open execution price
    d14_sell = [tr for tr in payload["trades"] if tr["date"] == "2026-12-14" and tr["action"] == "SELL"][0]
    assert d14_sell["code"] == "SZ300001"
    assert d14_sell["price"] == 14.40
    assert "Rank #24 > 18" in d14_sell["reason"]

    # Verify initial BUY on 2026-12-11 uses T+1 open price 9.78
    d11_a = [tr for tr in payload["trades"] if tr["date"] == "2026-12-11" and tr["code"] == "SZ301037"][0]
    assert d11_a["price"] == 9.78
    assert d11_a["name"] == "保立佳"
    assert d11_a["weight_pct"] == 50.0 and d11_a["weight_change_pct"] == 50.0


def test_skip_backtest_preserves_and_incrementally_appends_trades(tmp_path: Path) -> None:
    out_dir = tmp_path / "micro_m1_focal_k6_etf"
    out_dir.mkdir(parents=True)
    existing_trades = {
        "strategy": "micro_m1_focal_k6_etf",
        "generated_at": "2026-12-14T10:00:00+00:00",
        "total": 1,
        "trades": [
            {
                "date": "2026-12-11",
                "code": "SZ301037",
                "name": "保立佳",
                "action": "BUY",
                "price": 9.78,
                "weight_pct": 16.67,
                "weight_change_pct": 16.67,
                "regime": "bull",
                "reason": "历史保留记录",
            }
        ],
    }
    (out_dir / "trades.json").write_text(json.dumps(existing_trades, ensure_ascii=False), encoding="utf-8")

    # 1) Same max date under --skip-backtest -> returns None (preserve untouched)
    same_fresh = {
        "strategy": "micro_m1_focal_k6_etf",
        "generated_at": "2026-12-14T11:00:00+00:00",
        "total": 1,
        "trades": [dict(existing_trades["trades"][0], reason="新生成")],
    }
    assert _resolve_trades_payload_for_write(out_dir, same_fresh, skip_backtest=True) is None

    # 2) Newer execution date arrives under --skip-backtest -> prepends new date while preserving prior row
    newer_fresh = {
        "strategy": "micro_m1_focal_k6_etf",
        "generated_at": "2026-12-15T10:00:00+00:00",
        "total": 2,
        "trades": [
            {
                "date": "2026-12-15",
                "code": "SH518880",
                "name": "华安黄金ETF",
                "action": "BUY",
                "price": 5.812,
                "weight_pct": 100.0,
                "weight_change_pct": 100.0,
                "regime": "bear",
                "reason": "急刹触发切换防守ETF",
            },
            dict(existing_trades["trades"][0], reason="新生成"),
        ],
    }
    merged = _resolve_trades_payload_for_write(out_dir, newer_fresh, skip_backtest=True)
    assert merged is not None
    assert merged["total"] == 2
    assert merged["trades"][0]["date"] == "2026-12-15"
    assert merged["trades"][1]["date"] == "2026-12-11"
    assert merged["trades"][1]["reason"] == "历史保留记录"


def test_write_strategy_outputs_records_funnel_counts_and_preserves_trades(tmp_path: Path) -> None:
    out_dir = tmp_path / "micro_m1_focal_k6_etf"
    spec = STRATEGY_SPECS["micro_m1_focal_k6_etf"]
    picks = {
        "2026-12-15": [
            {"code": f"SZ30000{i}", "asset_type": "stock", "sleeve": "small_cap", "target_weight": round(1.0 / 6.0, 6), "score": 1.0 - i * 0.01, "rank": i + 1, "close": 10.0 + i}
            for i in range(6)
        ]
    }
    trades_init = {
        "strategy": "micro_m1_focal_k6_etf",
        "generated_at": "2026-12-15T10:00:00+00:00",
        "total": 1,
        "trades": [
            {
                "date": "2026-12-15",
                "code": "SZ300000",
                "name": "SZ300000",
                "action": "BUY",
                "price": 10.0,
                "weight_pct": 16.67,
                "weight_change_pct": 16.67,
                "regime": "bull",
                "reason": "Bot400 Focal排雷安全池小市值调入 (Rank #1)",
            }
        ],
    }
    latest = _write_strategy_outputs(
        "micro_m1_focal_k6_etf",
        spec,
        ["2026-12-15"],
        picks,
        {"2026-12-15": 1.0},
        {"2026-12-15": 0.0},
        {},
        out_dir,
        trades_payload=trades_init,
        pool_count_by_date={"2026-12-15": 400},
        eligible_count_by_date={"2026-12-15": 220},
    )

    assert latest["pool_count"] == 400
    assert latest["eligible_count"] == 220
    assert latest["pool_count"] >= latest["eligible_count"] >= spec["topk"]
    assert latest["trade_count"] == 1
    assert (out_dir / "trades.json").is_file()

    meta_day = json.loads((out_dir / "picks_2026-12-15.meta.json").read_text(encoding="utf-8"))
    assert meta_day["pool_count"] == 400
    assert meta_day["eligible_count"] == 220

    # Calling again with trades_payload=None must NOT wipe trades.json
    latest2 = _write_strategy_outputs(
        "micro_m1_focal_k6_etf",
        spec,
        ["2026-12-15"],
        picks,
        {"2026-12-15": 1.0},
        {"2026-12-15": 0.0},
        {},
        out_dir,
        trades_payload=None,
        pool_count_by_date={"2026-12-15": 400},
        eligible_count_by_date={"2026-12-15": 220},
    )
    assert (out_dir / "trades.json").is_file()
    assert latest2["trade_count"] == 1
    persisted = json.loads((out_dir / "trades.json").read_text(encoding="utf-8"))
    assert persisted["total"] == 1
