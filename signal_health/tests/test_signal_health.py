"""signal_health 模块单元测试：验证三模板计算、因果灯号、实盘打分追加与注册表过滤。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from signal_health.live_scores import append_live_scores, load_live_scores
from signal_health.metrics import (
    evaluate_cross_section_signal,
    evaluate_event_intraday_signal,
    evaluate_rule_nav_series,
)
from signal_health.registry import StrategyHealthSpec
from signal_health.runner import build_signal_health_report


def test_append_live_scores_idempotent_dedup(tmp_path: Path) -> None:
    df1 = pd.DataFrame({"code": ["SH600000", "SH600001"], "score": [1.0, 2.0], "sub_a": [0.5, 0.8]})
    df2 = pd.DataFrame({"code": ["SH600000", "SH600002"], "score": [1.5, 3.0], "sub_a": [0.6, 0.9]})
    append_live_scores("test_strat", "2026-12-16", df1, symbol_col="code", sub_cols=["sub_a"], score_dir=tmp_path)
    append_live_scores("test_strat", "2026-12-16", df2, symbol_col="code", sub_cols=["sub_a"], score_dir=tmp_path)
    loaded = load_live_scores("test_strat", score_dir=tmp_path)
    assert len(loaded) == 2
    assert set(loaded["symbol"]) == {"SH600000", "SH600002"}
    row0 = loaded[loaded["symbol"] == "SH600000"].iloc[0]
    assert abs(float(row0["score"]) - 1.5) < 1e-5


def test_cross_section_green_to_red_transition_and_causality() -> None:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2025-01-02", periods=160)
    syms = [f"S{i:03d}" for i in range(40)]
    rows = []
    for idx, d in enumerate(dates):
        score = rng.normal(0, 1, size=len(syms))
        # 前 95 天强正相关，后 65 天强负相关（模拟风格倒挂）
        sign = 1.0 if idx < 95 else -1.0
        ret = sign * 0.02 * score + rng.normal(0, 0.01, size=len(syms))
        for s, sc, r in zip(syms, score, ret):
            rows.append({"date": d, "symbol": s, "score": sc, "sub_1": sc, "fwd_ret": r})
    full_df = pd.DataFrame(rows)

    res_full = evaluate_cross_section_signal(
        full_df,
        score_col="score",
        ret_col="fwd_ret",
        horizon_days=1,
        top_k=10,
        min_cross_section=20,
        sub_branches=[("sub_1", "子分支1", "sub_1")],
    )
    assert res_full["status"] == "red"
    assert len(res_full["transitions"]) >= 1
    assert any(t["to"] == "red" for t in res_full["transitions"])
    assert len(res_full["sub_branches"]) == 1

    # 因果性检查：截断到第 90 天，第 90 天的历史灯号应与全量计算的第 90 天完全一致
    cut_date = dates[89]
    res_prefix = evaluate_cross_section_signal(
        full_df[full_df["date"] <= cut_date],
        score_col="score",
        ret_col="fwd_ret",
        horizon_days=1,
        top_k=10,
        min_cross_section=20,
    )
    assert res_prefix["status"] == "green"
    hist_map_full = {h["date"]: h["status"] for h in res_full["history"]}
    assert hist_map_full[cut_date.strftime("%Y-%m-%d")] == res_prefix["status"]


def test_event_intraday_and_rule_nav_templates() -> None:
    dates = pd.bdate_range("2025-01-02", periods=100)
    ev_df = pd.DataFrame(
        {
            "date": dates,
            "ret_exec": [0.005] * 40 + [-0.004] * 60,
            "leg_tag": ["S1"] * 50 + ["S2"] * 50,
        }
    )
    ev_res = evaluate_event_intraday_signal(ev_df, slip_buffer=0.0015)
    assert ev_res["status"] == "red"
    assert len(ev_res["sub_branches"]) == 2

    # 规则净值稳健上升应为绿灯
    nav_df = pd.DataFrame(
        {
            "date": dates,
            "nav": np.linspace(1.0, 1.25, len(dates)),
            "bench_nav": np.linspace(1.0, 1.05, len(dates)),
        }
    )
    nav_res = evaluate_rule_nav_series(nav_df)
    assert nav_res["status"] == "green"
    assert nav_res["headline"]["primary_value"] > 0


def test_registry_opt_in_skips_disabled(tmp_path: Path) -> None:
    specs = (
        StrategyHealthSpec(
            id="disabled_one",
            name="已禁用策略",
            market="cn",
            kind="rule_nav",
            enabled=False,
            loader="hub_v2_nav",
            params={},
        ),
    )
    out = tmp_path / "signal_health.json"
    rep = build_signal_health_report(registry=specs, output_path=out, score_dir=tmp_path)
    assert out.exists()
    assert rep["strategies"] == []
    assert rep["summary"]["core"]["total"] == 0


def test_star_c3_v4_loads_numpy2_core_pickles(tmp_path: Path) -> None:
    """Verify `_load_star_c3_v4` transparently unpickles NumPy 2.x `numpy._core.*` `.pkl` files on NumPy 1.x/2.x."""
    import pickle

    from signal_health.runner import _PriceCache, _load_pickle_compat, _load_star_c3_v4

    dates = pd.bdate_range("2026-01-05", periods=45)
    codes = [f"SH688{i:03d}" for i in range(1, 36)]
    idx = pd.MultiIndex.from_product([dates, codes], names=["datetime", "instrument"])
    rng = np.random.default_rng(7)

    models_dir = tmp_path / "rolling_star_v2"
    models_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("pred_lgb_star_plus_5d.pkl", "pred_lgb_dual20_plus_20d.pkl", "pred_lgb_dual20_pure_5d.pkl"):
        s = pd.Series(rng.normal(0.0, 1.0, size=len(idx)).astype(np.float32), index=idx)
        # Protocol 0 uses newline-terminated module strings, allowing valid module rename to `numpy._core`
        raw_bytes = pickle.dumps(s, protocol=0)
        np2_bytes = raw_bytes.replace(b"numpy.core", b"numpy._core")
        assert b"numpy._core" in np2_bytes
        pkl_p = models_dir / fname
        pkl_p.write_bytes(np2_bytes)
        unpickled = _load_pickle_compat(pkl_p)
        assert isinstance(unpickled, pd.Series)
        assert len(unpickled) == len(idx)

    # Build synthetic CN bars shard so _load_star_c3_v4 evaluates end-to-end without error
    bars_dir = tmp_path / "cn_bars"
    bars_dir.mkdir(parents=True, exist_ok=True)
    bar_rows = [
        {"date": d, "code": c, "adj_open": float(10.0 + 0.05 * di + 0.01 * ci), "limit_up_open": False}
        for di, d in enumerate(dates)
        for ci, c in enumerate(codes)
    ]
    pd.DataFrame(bar_rows).to_parquet(bars_dir / "year=2026_ytd.parquet", index=False)

    spec = StrategyHealthSpec(
        id="cn_star_c3",
        name="科创板催化主力 (C3)",
        market="cn",
        kind="cross_section",
        enabled=True,
        loader="star_c3_v4",
        params={"models_dir": str(models_dir), "horizon_days": 5, "top_k": 6, "min_cross_section": 20},
    )
    prices = _PriceCache(cn_bars_dir=bars_dir, us_wide_open=tmp_path / "missing_us.parquet")
    res = _load_star_c3_v4(spec, prices, score_dir=tmp_path / "live_scores")
    assert res["status"] in {"green", "yellow", "red"}
    assert res.get("latest_signal_date") == dates[-1].strftime("%Y-%m-%d")


def test_default_registry_includes_supercore_and_cn_dual20_c4() -> None:
    from signal_health.registry import DEFAULT_REGISTRY

    by_id = {s.id: s for s in DEFAULT_REGISTRY}
    ov = by_id["us_supercore_overnight"]
    assert ov.market == "us"
    assert ov.kind == "ml_cross_section"
    assert ov.monitor_level == "core"
    assert ov.page_link == "us-supercore"

    sh = by_id["us_supercore_short"]
    assert sh.market == "us"
    assert sh.kind == "event_intraday"
    assert sh.monitor_level == "watch"
    assert sh.page_link == "us-supercore"

    c4 = by_id["cn_dual20_c4"]
    assert c4.market == "cn"
    assert c4.kind == "rule_nav"
    assert c4.monitor_level == "watch"
    assert c4.page_link == "qlib-star"
    assert c4.params["strategy_key"] == "dual20_c4_k12_supercat_etf"


def test_us_supercore_and_c4_health_loaders_and_missing_cache_graceful(tmp_path: Path) -> None:
    import json

    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2025-06-02", periods=130)
    syms = [f"US{i:03d}" for i in range(40)]

    # Build synthetic US wide_open where signal at T predicts T+1 open -> T+6 open return
    score_mat = rng.normal(0.0, 1.0, size=(len(dates), len(syms)))
    daily_ret = 0.015 * np.vstack([np.zeros((2, len(syms))), score_mat[:-2]]) + rng.normal(
        0.0, 0.006, size=(len(dates), len(syms))
    )
    open_mat = 100.0 * np.cumprod(1.0 + daily_ret, axis=0)
    wide_open_path = tmp_path / "wide_open.parquet"
    pd.DataFrame(open_mat, index=dates, columns=syms).to_parquet(wide_open_path)

    # 1) SuperCore overnight (Stage 5 schema)
    s5_rows = []
    for di, d in enumerate(dates):
        for si, s in enumerate(syms):
            sc = float(score_mat[di, si])
            s5_rows.append(
                {
                    "date": d.strftime("%Y-%m-%d"),
                    "symbol": s,
                    "score_stage5": sc,
                    "z_s4_base": sc * 0.9,
                    "z_s5_het_a": sc * 1.1,
                    "z_s5_mg20": sc * 0.8,
                }
            )
    s5_path = tmp_path / "supercore_stage5_signals.parquet"
    pd.DataFrame(s5_rows).to_parquet(s5_path, index=False)

    # 2) SuperCore intraday short (BE schema)
    ev_dates = pd.bdate_range("2025-07-01", periods=90)
    short_df = pd.DataFrame(
        {
            "d": [d.strftime("%Y%m%d") for d in ev_dates],
            "symbol": ["AAPL"] * len(ev_dates),
            "trigger": ["S1_BadNews", "S2_Overheat", "S3_ExtGap"] * 30,
            "ret_exec": [0.006] * len(ev_dates),
        }
    )
    short_path = tmp_path / "supercore_intraday_be_signals.parquet"
    short_df.to_parquet(short_path, index=False)

    # 3) CN Dual20 C4 backtest_summary.json
    c4_dir = tmp_path / "dual20_c4_k12_supercat_etf"
    c4_dir.mkdir(parents=True, exist_ok=True)
    nav_dates = pd.bdate_range("2025-07-01", periods=100)
    c4_series = [
        {
            "date": d.strftime("%Y-%m-%d"),
            "nav": round(1.0 + 0.003 * i, 4),
            "ew_nav": round(1.0 + 0.0005 * i, 4),
            "csi300_nav": round(1.0 + 0.0003 * i, 4),
        }
        for i, d in enumerate(nav_dates)
    ]
    c4_summary = {
        "windows": {
            "2023-2026": {
                "strategies": {
                    "dual20_c4_k12_supercat_etf": {"series": c4_series}
                }
            }
        }
    }
    (c4_dir / "backtest_summary.json").write_text(json.dumps(c4_summary), encoding="utf-8")
    (c4_dir / "latest.json").write_text(
        json.dumps({"latest_date": nav_dates[-1].strftime("%Y-%m-%d")}), encoding="utf-8"
    )

    specs = (
        StrategyHealthSpec(
            id="us_supercore_overnight",
            name="美股 · 超核100 隔夜多头",
            market="us",
            kind="ml_cross_section",
            monitor_level="core",
            page_link="us-supercore",
            loader="us_supercore_overnight",
            params={
                "signal_paths": [str(tmp_path / "missing_first.parquet"), str(s5_path)],
                "horizon_days": 5,
                "top_k": 10,
                "min_cross_section": 20,
            },
        ),
        StrategyHealthSpec(
            id="us_supercore_short",
            name="美股 · 超核100 日内做空腿",
            market="us",
            kind="event_intraday",
            monitor_level="watch",
            page_link="us-supercore",
            loader="us_supercore_short",
            params={"signal_paths": [str(short_path)], "slip_buffer": 0.0015},
        ),
        StrategyHealthSpec(
            id="cn_dual20_c4",
            name="A股 · 双创 Stage 6 冠军 (C4)",
            market="cn",
            kind="rule_nav",
            monitor_level="watch",
            page_link="qlib-star",
            loader="hub_v2_nav",
            params={
                "summary_path": str(c4_dir / "backtest_summary.json"),
                "strategy_key": "dual20_c4_k12_supercat_etf",
                "bench_field": "ew_nav",
                "freshness_picks_dir": str(c4_dir),
            },
        ),
        # Missing cache strategy must degrade to stale/unavailable without crashing the report!
        StrategyHealthSpec(
            id="us_supercore_overnight_missing",
            name="缺失缓存测试",
            market="us",
            kind="ml_cross_section",
            monitor_level="watch",
            page_link="us-supercore",
            loader="us_supercore_overnight",
            params={"signal_paths": [str(tmp_path / "does_not_exist.parquet")]},
        ),
        StrategyHealthSpec(
            id="us_supercore_short_missing",
            name="缺失日内缓存测试",
            market="us",
            kind="event_intraday",
            monitor_level="watch",
            page_link="us-supercore",
            loader="us_supercore_short",
            params={"signal_paths": [str(tmp_path / "missing_short.parquet")]},
        ),
    )

    out_path = tmp_path / "signal_health.json"
    report = build_signal_health_report(
        registry=specs,
        output_path=out_path,
        score_dir=tmp_path / "live_scores",
        cn_bars_dir=tmp_path / "missing_cn_bars",
        us_wide_open=wide_open_path,
    )
    assert out_path.is_file()
    by_id = {s["id"]: s for s in report["strategies"]}

    assert by_id["us_supercore_overnight"]["status"] == "green"
    assert by_id["us_supercore_overnight"]["headline"]["primary_value"] > 0.1
    assert len(by_id["us_supercore_overnight"]["sub_branches"]) == 3

    assert by_id["us_supercore_short"]["status"] == "green"
    assert len(by_id["us_supercore_short"]["sub_branches"]) == 3

    assert by_id["cn_dual20_c4"]["status"] == "green"
    assert by_id["cn_dual20_c4"]["headline"]["primary_value"] > 0

    for mid in ("us_supercore_overnight_missing", "us_supercore_short_missing"):
        assert by_id[mid]["status"] == "unknown"
        assert by_id[mid]["freshness"]["stale"] is True
        assert by_id[mid]["freshness"]["unavailable"] is True
        assert "unavailable" in by_id[mid]["status_reason"]

