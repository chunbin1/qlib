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
