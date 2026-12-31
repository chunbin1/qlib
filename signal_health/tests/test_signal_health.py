"""signal_health 模块单元测试：验证三模板计算、因果灯号、实盘打分追加与注册表过滤。"""

from __future__ import annotations

import json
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


def test_append_live_scores_append_only_and_explicit_overwrite(tmp_path: Path) -> None:
    df1 = pd.DataFrame({"code": ["sh600000", "SH600001"], "score": [1.0, 2.0], "sub_a": [0.5, 0.8]})
    df2 = pd.DataFrame({"code": ["SH600000", "SH600002"], "score": [1.5, 3.0], "sub_a": [0.6, 0.9]})
    # 默认 Append-Only（allow_overwrite=False）：已有 (date, symbol) 绝不覆写，仅追加新键，且代码标准化大写
    append_live_scores("test_strat", "2026-12-16", df1, symbol_col="code", sub_cols=["sub_a"], score_dir=tmp_path)
    append_live_scores("test_strat", "2026-12-16", df2, symbol_col="code", sub_cols=["sub_a"], score_dir=tmp_path)
    loaded = load_live_scores("test_strat", score_dir=tmp_path)
    assert len(loaded) == 3
    assert set(loaded["symbol"]) == {"SH600000", "SH600001", "SH600002"}
    row0 = loaded[loaded["symbol"] == "SH600000"].iloc[0]
    assert abs(float(row0["score"]) - 1.0) < 1e-5

    # 显式 allow_overwrite=True 时按日覆写
    append_live_scores(
        "test_strat",
        "2026-12-16",
        df2,
        symbol_col="code",
        sub_cols=["sub_a"],
        score_dir=tmp_path,
        allow_overwrite=True,
    )
    loaded_ow = load_live_scores("test_strat", score_dir=tmp_path)
    assert len(loaded_ow) == 2
    assert set(loaded_ow["symbol"]) == {"SH600000", "SH600002"}
    row0_ow = loaded_ow[loaded_ow["symbol"] == "SH600000"].iloc[0]
    assert abs(float(row0_ow["score"]) - 1.5) < 1e-5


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


def test_default_registry_includes_supercore_and_cn_m2_as_ml_cross_section() -> None:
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

    m2 = by_id["cn_micro_m2"]
    assert m2.market == "cn"
    assert m2.kind == "ml_cross_section"
    assert m2.loader == "micro_m2_microsoft"
    assert m2.page_link == "qlib-micro"

    # 未启用的 C4 与已淘汰纯规则对照 R1 默认不纳入信号健康监控
    assert "cn_dual20_c4" not in by_id
    assert "cn_micro_r1" not in by_id

    # 仅真正零 ML 的主力策略保留 rule_nav（纯规则净值）
    assert by_id["cn_macro_t2"].kind == "rule_nav"


def test_us_supercore_and_cn_m2_c4_health_loaders_and_missing_cache_graceful(tmp_path: Path) -> None:
    from cn_data_hub.v2.micro_5m import MICRO_5M_CORE8_COLS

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
    # 模拟盘后刷新状态文件（无新触发事件时，latest_intraday_date 仍应推进新鲜度避免误报断更）
    (tmp_path / "supercore_refresh_status.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "latest_signal_date": "2026-12-30",
                "latest_intraday_date": "2026-12-29",
            }
        ),
        encoding="utf-8",
    )

    # 3) Synthetic CN bars + Hub-v2 Bot400 & fg_micro_5m + M2 Focal OOF/live + C4 Stage6 OOF
    cn_codes = [f"SZ300{i:03d}" for i in range(40)]
    cn_score_mat = rng.normal(0.0, 1.0, size=(len(dates), len(cn_codes)))
    cn_daily_ret = 0.015 * np.vstack([np.zeros((2, len(cn_codes))), cn_score_mat[:-2]]) + rng.normal(
        0.0, 0.006, size=(len(dates), len(cn_codes))
    )
    cn_open_mat = 20.0 * np.cumprod(1.0 + cn_daily_ret, axis=0)
    cn_bars_dir = tmp_path / "cn_bars"
    cn_bars_dir.mkdir(parents=True, exist_ok=True)
    hub_root = tmp_path / "hub_v2"
    um_dir = hub_root / "features" / "universe_masks"
    fg5_dir = hub_root / "features" / "fg_micro_5m"
    um_dir.mkdir(parents=True, exist_ok=True)
    fg5_dir.mkdir(parents=True, exist_ok=True)

    bar_rows, um_rows, fg5_rows, m2_oof_rows, m2_live_rows, c4_oof_rows = [], [], [], [], [], []
    oof_cut = len(dates) - 5
    for di, d in enumerate(dates):
        for ci, c in enumerate(cn_codes):
            sc = float(cn_score_mat[di, ci])
            bar_rows.append({"date": d, "code": c, "adj_open": float(cn_open_mat[di, ci]), "limit_up_open": False})
            um_rows.append({"date": d, "code": c, "in_bot400": True})
            # 模拟前 125 天 100% 覆盖（负向排雷因子：-col 与 sc 同向），最后 5 天缺数触发 <80% 回退到 FocalMS
            if di < oof_cut:
                fg5_row: dict[str, object] = {"date": d, "code": c}
                for col in MICRO_5M_CORE8_COLS:
                    fg5_row[col] = float(-sc + rng.normal(0.0, 0.1))
                fg5_rows.append(fg5_row)
                m2_oof_rows.append({"date": d, "code": c, "focal_minesweep_blend": sc})
            else:
                m2_live_rows.append({"date": d, "code": c, "focal_minesweep_blend": sc})
            c4_oof_rows.append({"date": d, "code": c, "c4_expA_10d": sc * 1.05, "c4_expA_5d": sc * 0.95})

    pd.DataFrame(bar_rows).to_parquet(cn_bars_dir / "year=2025.parquet", index=False)
    pd.DataFrame(um_rows).to_parquet(um_dir / "year=2025.parquet", index=False)
    pd.DataFrame(fg5_rows).to_parquet(fg5_dir / "year=2025.parquet", index=False)
    m2_oof_path = tmp_path / "m2_focal_oof.parquet"
    m2_live_path = tmp_path / "live_focal_preds.parquet"
    c4_oof_path = tmp_path / "c4_stage6_oof.parquet"
    pd.DataFrame(m2_oof_rows).to_parquet(m2_oof_path, index=False)
    pd.DataFrame(m2_live_rows).to_parquet(m2_live_path, index=False)
    pd.DataFrame(c4_oof_rows).to_parquet(c4_oof_path, index=False)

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
            id="cn_micro_m2",
            name="A股 · 小微盘 5m 排雷旗舰 (M2 MicroSoft)",
            market="cn",
            kind="ml_cross_section",
            monitor_level="watch",
            page_link="qlib-micro",
            loader="micro_m2_microsoft",
            params={
                "oof_path": str(m2_oof_path),
                "live_focal_path": str(m2_live_path),
                "hub_root": str(hub_root),
                "horizon_days": 5,
                "top_k": 10,
                "min_cross_section": 20,
            },
        ),
        StrategyHealthSpec(
            id="cn_dual20_c4",
            name="A股 · 双创 Stage 6 冠军 (C4)",
            market="cn",
            kind="ml_cross_section",
            monitor_level="watch",
            page_link="qlib-star",
            loader="dual20_c4_supercat",
            params={
                "oof_path": str(c4_oof_path),
                "horizon_days": 5,
                "top_k": 10,
                "min_cross_section": 20,
            },
        ),
        # Missing cache strategies must degrade to stale/unavailable without crashing the report!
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
        StrategyHealthSpec(
            id="cn_micro_m2_missing",
            name="缺失M2缓存测试",
            market="cn",
            kind="ml_cross_section",
            monitor_level="watch",
            page_link="qlib-micro",
            loader="micro_m2_microsoft",
            params={"oof_path": str(tmp_path / "no_m2.parquet"), "live_focal_path": str(tmp_path / "no_live.parquet")},
        ),
        StrategyHealthSpec(
            id="cn_dual20_c4_missing",
            name="缺失C4缓存测试",
            market="cn",
            kind="ml_cross_section",
            monitor_level="watch",
            page_link="qlib-star",
            loader="dual20_c4_supercat",
            params={"oof_path": str(tmp_path / "no_c4.parquet")},
        ),
    )

    out_path = tmp_path / "signal_health.json"
    report = build_signal_health_report(
        registry=specs,
        output_path=out_path,
        score_dir=tmp_path / "live_scores",
        cn_bars_dir=cn_bars_dir,
        us_wide_open=wide_open_path,
    )
    assert out_path.is_file()
    by_id = {s["id"]: s for s in report["strategies"]}

    assert by_id["us_supercore_overnight"]["status"] == "green"
    assert by_id["us_supercore_overnight"]["headline"]["primary_value"] > 0.1
    assert len(by_id["us_supercore_overnight"]["sub_branches"]) == 3

    assert by_id["us_supercore_short"]["status"] == "green"
    assert by_id["us_supercore_short"]["freshness"]["latest_signal_date"] == "2026-12-29"
    assert len(by_id["us_supercore_short"]["sub_branches"]) == 3

    assert by_id["cn_micro_m2"]["kind"] == "ml_cross_section"
    assert by_id["cn_micro_m2"]["status"] == "green"
    assert by_id["cn_micro_m2"]["headline"]["primary_value"] > 0.1
    assert by_id["cn_micro_m2"]["freshness"]["latest_signal_date"] == dates[-1].strftime("%Y-%m-%d")
    assert len(by_id["cn_micro_m2"]["sub_branches"]) == 2

    assert by_id["cn_dual20_c4"]["kind"] == "ml_cross_section"
    assert by_id["cn_dual20_c4"]["status"] == "green"
    assert by_id["cn_dual20_c4"]["headline"]["primary_value"] > 0.1
    assert len(by_id["cn_dual20_c4"]["sub_branches"]) == 2

    for mid in (
        "us_supercore_overnight_missing",
        "us_supercore_short_missing",
        "cn_micro_m2_missing",
        "cn_dual20_c4_missing",
    ):
        assert by_id[mid]["status"] == "unknown"
        assert by_id[mid]["freshness"]["stale"] is True
        assert by_id[mid]["freshness"]["unavailable"] is True
        assert "unavailable" in by_id[mid]["status_reason"]


def test_cn_hub_loaders_ddof1_parity_lag_guard_and_c4_hold_safe_seamless(tmp_path: Path) -> None:
    """回归测试：
    1) `_cs_zscore_clip` 与线上 `cs_zscore_np`（ddof=1, cnt>=5）完全一致；
    2) M2 `universe_masks` 滞后于 `live_focal_preds` 时不静默丢日；
    3) C4 历史帧施加 `hold_safe` 过滤（剔除次新股）且与 `maybe_append_c4_live_health_scores` 传入的 `expert_z` 同源无断层；
    4) C4 冻结配置被篡改（SHA-256 不匹配）时 Fail-Closed 抛错。
    """
    import pytest

    from cn_limit_lab.micro_limit.micro_limit_engine import cs_zscore_np
    from cn_limit_lab.stage6.evaluate import write_frozen_is_config
    from signal_health._cn_hub_loaders import (
        _attach_hub_bot400_and_5m,
        _cs_zscore_clip,
        _read_c4_expert_base,
        _read_c4_weights,
        load_dual20_c4_supercat,
        maybe_append_c4_live_health_scores,
        maybe_append_m2_live_health_scores,
    )
    from signal_health.runner import _PriceCache

    # 1) ddof=1 & cnt>=5 同源一致性
    vals_5 = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]], dtype=np.float32)
    mask_5 = np.ones((1, 5), dtype=bool)
    ref_5 = cs_zscore_np(vals_5, mask_5, clip=3.0)[0]
    got_5 = _cs_zscore_clip(pd.Series(vals_5[0]), pd.Series(["2026-01-05"] * 5), clip=3.0).to_numpy()
    np.testing.assert_allclose(got_5, ref_5, atol=1e-6)

    vals_4 = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    got_4 = _cs_zscore_clip(pd.Series(vals_4[0]), pd.Series(["2026-01-05"] * 4), clip=3.0).to_numpy()
    np.testing.assert_allclose(got_4, np.zeros(4, dtype=np.float32), atol=1e-6)

    # 2) M2 universe_masks 滞后 1 天不静默丢日 + 完整 bot 分母保持一致
    hub_root = tmp_path / "hub_v2"
    um_dir = hub_root / "features" / "universe_masks"
    um_dir.mkdir(parents=True, exist_ok=True)
    d1, d2 = pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-06")
    codes = [f"SZ000{i:03d}" for i in range(10)]
    pd.DataFrame([{"date": d1, "code": c, "in_bot400": True} for c in codes]).to_parquet(
        um_dir / "year=2026.parquet", index=False
    )
    fms_rows = [{"date": d1, "code": c, "focal_minesweep_blend": float(i)} for i, c in enumerate(codes[:8])]
    fms_rows += [{"date": d2, "code": c, "focal_minesweep_blend": float(i)} for i, c in enumerate(codes)]
    attached = _attach_hub_bot400_and_5m(
        pd.DataFrame(fms_rows),
        hub_root=hub_root,
        w_daily=0.85,
        w_5m=0.15,
        min_coverage=0.80,
    )
    assert set(attached["date"].unique()) == {d1, d2}
    assert len(attached[attached["date"] == d1]) == 8

    # 3) C4 hold_safe 过滤（剔除 listed_days < 1095 次新股）+ 实时 expert_z 无缝拼接
    eq_dir = hub_root / "silver" / "bars_1d" / "equities"
    eq_dir.mkdir(parents=True, exist_ok=True)
    dates_c4 = pd.bdate_range("2026-01-05", periods=25)
    c4_codes = [f"SZ300{i:03d}" for i in range(12)] + ["SZ301999"]  # 最后一只为次新股
    eq_rows, oof_rows = [], []
    rng = np.random.default_rng(99)
    a10_mat = rng.normal(0.0, 1.0, size=(len(dates_c4), len(c4_codes))).astype(np.float32)
    a5_mat = rng.normal(0.0, 1.0, size=(len(dates_c4), len(c4_codes))).astype(np.float32)
    hold_safe_mat = np.ones((len(dates_c4), len(c4_codes)), dtype=bool)
    hold_safe_mat[:, -1] = False

    for di, d in enumerate(dates_c4):
        for ci, c in enumerate(c4_codes):
            is_new = ci == len(c4_codes) - 1
            eq_rows.append(
                {
                    "date": d,
                    "code": c,
                    "raw_close": 15.0,
                    "adj_open": float(15.0 + 0.05 * di + 0.02 * ci),
                    "adj_close": float(15.0 + 0.05 * di + 0.02 * ci),
                    "amount_yuan": 5e7,
                    "circ_mv": 3e9,
                    "listed_days": 200.0 if is_new else 1500.0,
                    "is_st": False,
                    "exact_pit_fin_risk": False,
                    "limit_up_open": False,
                }
            )
            if di < len(dates_c4) - 1:
                oof_rows.append(
                    {
                        "date": d,
                        "code": c,
                        "c4_expA_10d": float(a10_mat[di, ci]),
                        "c4_expA_5d": float(a5_mat[di, ci]),
                    }
                )
    pd.DataFrame(eq_rows).to_parquet(eq_dir / "year=2026.parquet", index=False)
    c4_oof_path = tmp_path / "c4_oof.parquet"
    pd.DataFrame(oof_rows).to_parquet(c4_oof_path, index=False)

    # 校验历史帧已剔除次新股 SZ301999 且 score 与线上 expert_z 完全一致
    hist_base = _read_c4_expert_base(c4_oof_path, None, (1.0, 0.0, 0.0), hub_root=hub_root)
    assert "SZ301999" not in set(hist_base["symbol"])
    z10 = np.nan_to_num(cs_zscore_np(a10_mat, hold_safe_mat, 3.0), nan=0.0)
    z5 = np.nan_to_num(cs_zscore_np(a5_mat, hold_safe_mat, 3.0), nan=0.0)
    expert_z_mat = np.where(hold_safe_mat, 0.6 * z10 + 0.4 * z5, np.nan).astype(np.float32)

    day0 = hist_base[hist_base["date"] == dates_c4[0]].set_index("symbol")
    for ci, c in enumerate(c4_codes[:-1]):
        assert abs(float(day0.loc[c, "score"]) - float(expert_z_mat[0, ci])) < 1e-5

    # 追加最后一天实时 expert_z 并验证加载器无缝拼接
    score_dir = tmp_path / "live_scores"
    last_dt = dates_c4[-1].strftime("%Y-%m-%d")
    maybe_append_c4_live_health_scores(
        cal=dates_c4,
        codes=c4_codes,
        hold_safe=hold_safe_mat,
        expert_z_np=expert_z_mat,
        c4_mats={"c4_expA_10d": a10_mat, "c4_expA_5d": a5_mat},
        export_dates=[last_dt],
        hub_root=hub_root,
        default_hub_root=hub_root,
        score_dir=score_dir,
        bypass_env_check=True,
    )
    maybe_append_m2_live_health_scores(
        cal=dates_c4,
        codes=c4_codes,
        pool_bot400=hold_safe_mat,
        sig_for_sweep=expert_z_mat,
        fms=a10_mat,
        score_5m=a5_mat,
        fallback_mask=np.zeros(len(dates_c4), dtype=bool),
        export_dates=[last_dt],
        hub_root=hub_root,
        default_hub_root=hub_root,
        score_dir=score_dir,
        bypass_env_check=True,
    )
    assert len(load_live_scores("cn_micro_m2", score_dir=score_dir)) == 12
    c4_live_df = load_live_scores("cn_dual20_c4", score_dir=score_dir)
    assert len(c4_live_df) == 12
    assert "SZ301999" not in set(c4_live_df["symbol"])

    # 4) 合法冻结配置通过 SHA-256，篡改后 Fail-Closed 抛错
    cfg_path = tmp_path / "frozen_cn_stage6_is_config.json"
    write_frozen_is_config(
        {"c4_dual20": {"w_expA": 0.7, "w_expB": 0.3, "w_expC": 0.0}},
        {"track2_c4": {"ok": True}},
        [],
        out_path=cfg_path,
    )
    assert _read_c4_weights(cfg_path) == (0.7, 0.3, 0.0)

    c4_spec = StrategyHealthSpec(
        id="cn_dual20_c4",
        name="C4",
        market="cn",
        kind="ml_cross_section",
        loader="dual20_c4_supercat",
        params={
            "oof_path": str(c4_oof_path),
            "frozen_config_path": str(cfg_path),
            "hub_root": str(hub_root),
            "horizon_days": 5,
            "top_k": 5,
            "min_cross_section": 5,
        },
    )
    res_c4 = load_dual20_c4_supercat(
        c4_spec,
        _PriceCache(cn_bars_dir=eq_dir, us_wide_open=tmp_path / "no_us.parquet"),
        score_dir=score_dir,
    )
    assert res_c4["latest_signal_date"] == last_dt

    # 篡改配置触发 SHA-256 Fail-Closed
    cfg_path.write_text(cfg_path.read_text(encoding="utf-8").replace("0.7", "0.9"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        _read_c4_weights(cfg_path)


def test_supercore_short_refresh_status_fail_closed_and_date_validation(tmp_path: Path) -> None:
    """回归测试：
    1) supercore_refresh_status.json 状态非 ok、缺失 status、status=null 或非 JSON 对象时 Fail-Closed；
    2) 隔夜专属 latest_signal_date 不得在 latest_intraday_date 缺失/为 null 时冒充日内做空腿新鲜度；
    3) _latest_json_date 严格校验并归一化 YYYY-MM-DD（防斜杠日期、紧凑时间戳、布尔值或占位串污染）；
    4) _build_freshness 遇到非法 latest_signal_date（含 NaT）时 Fail-Closed 返回 stale=True。
    """
    from signal_health.runner import _build_freshness, _latest_json_date, _load_us_supercore_short

    ev_dates = pd.bdate_range("2025-07-01", periods=40)
    parquet_latest = ev_dates[-1].strftime("%Y-%m-%d")
    short_df = pd.DataFrame(
        {
            "d": [d.strftime("%Y%m%d") for d in ev_dates],
            "symbol": ["AAPL"] * len(ev_dates),
            "trigger": ["S1_BadNews"] * len(ev_dates),
            "ret_exec": [0.005] * len(ev_dates),
        }
    )
    short_path = tmp_path / "supercore_intraday_be_signals.parquet"
    short_df.to_parquet(short_path, index=False)
    status_path = tmp_path / "supercore_refresh_status.json"
    spec = StrategyHealthSpec(
        id="us_supercore_short",
        name="SuperCore Short",
        market="us",
        kind="event_intraday",
        loader="us_supercore_short",
        params={"signal_paths": [str(short_path)]},
    )

    # 1) 非 ok / 缺失 status / status=null / 非 dict 均不得推进新鲜度
    for raw_payload in (
        {"status": "error", "latest_intraday_date": "2026-12-30"},
        {"status": "degraded", "latest_intraday_date": "2026-12-30"},
        {"status": None, "latest_intraday_date": "2026-12-30"},
        {"latest_intraday_date": "2026-12-30"},
        ["not", "a", "dict"],
    ):
        status_path.write_text(json.dumps(raw_payload), encoding="utf-8")
        assert _load_us_supercore_short(spec)["latest_signal_date"] == parquet_latest

    # 2) 仅隔夜 latest_signal_date 更新而 latest_intraday_date 为 null/空时，不得误推进日内做空腿
    for intraday_val in (None, ""):
        status_path.write_text(
            json.dumps(
                {
                    "status": "ok",
                    "latest_signal_date": "2026-12-30",
                    "latest_intraday_date": intraday_val,
                }
            ),
            encoding="utf-8",
        )
        assert _load_us_supercore_short(spec)["latest_signal_date"] == parquet_latest

    # 3) _latest_json_date 日期校验与归一化
    probe_json = tmp_path / "probe.json"
    probe_json.write_text(
        json.dumps({"status": "ok", "a": True, "b": "N/A", "c": "today", "d": "2026-13-45", "e": "2026/12/20"}),
        encoding="utf-8",
    )
    assert _latest_json_date(probe_json, keys=("a", "b", "c", "d", "e"), require_ok_status=True) == "2026-12-20"

    probe_json.write_text(json.dumps({"status": "ok", "ts": "20261230T04:47:56Z"}), encoding="utf-8")
    assert _latest_json_date(probe_json, keys=("ts",), require_ok_status=True) == "2026-12-30"

    probe_json.write_text(json.dumps({"status": "ok", "d": "20261229"}), encoding="utf-8")
    assert _latest_json_date(probe_json, keys=("d",), require_ok_status=True) == "2026-12-29"

    # 斜杠日期早于 parquet_latest 时归一化为 YYYY-MM-DD，不会因 '/' > '-' 字典序误推进
    status_path.write_text(json.dumps({"status": "ok", "latest_intraday_date": "2025/07/10"}), encoding="utf-8")
    assert _load_us_supercore_short(spec)["latest_signal_date"] == parquet_latest

    # 4) _build_freshness 对非法日期（含 NaT）必须 Fail-Closed 设为 stale=True
    for bad_date in ("not-a-date", "20261230T0", "NaT"):
        fresh = _build_freshness(bad_date, None, now_dt=pd.Timestamp("2026-12-31"))
        assert fresh["lag_days"] is None
        assert fresh["stale"] is True


