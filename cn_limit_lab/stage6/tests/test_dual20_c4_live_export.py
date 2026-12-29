"""Offline unit tests for Stage 6 C4_Dual20_SuperCat (`dual20_c4_k12_supercat_etf`) live signal export."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sys
from typing import Any

if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pytest

_QLIB_ROOT = Path(__file__).resolve().parents[3]
if str(_QLIB_ROOT) not in sys.path:
    sys.path.append(str(_QLIB_ROOT))

from cn_limit_lab import live_signals as ls
from cn_limit_lab._live_signals_stage6 import (
    build_c4_dual20_signal_matrices,
    build_dual20_3y_context,
    compute_blowoff_reversal_cn_mask,
    export_dual20_c4_k12_supercat_etf,
)
from cn_limit_lab.micro_limit.micro_limit_engine import ETFPanelStore, FastMarketStore
from cn_limit_lab.stage6.engine import Stage6MarketBundle
from cn_limit_lab.stage6.evaluate import write_frozen_is_config


def _make_dual20_bundle(n_days: int = 45) -> Stage6MarketBundle:
    """Construct a synthetic Stage6MarketBundle covering SZ300*, SH688*, main-board, <3y stock, and defensive ETFs."""
    cal = pd.bdate_range("2026-08-03", periods=n_days)
    # 8 ChiNext + 8 STAR + 1 Main-board (must be excluded) + 1 <3y ChiNext (must be excluded)
    codes = (
        [f"SZ3000{i:02d}" for i in range(1, 9)]
        + [f"SH6880{i:02d}" for i in range(1, 9)]
        + ["SH600001", "SZ301999"]
    )
    n_st = len(codes)
    is_star = np.array([c.startswith("SH68") for c in codes], dtype=bool)
    is_mc = np.array([c.startswith(("SH60", "SZ00", "SZ30")) for c in codes], dtype=bool)

    rng = np.random.default_rng(2026)
    base_px = np.linspace(12.0, 45.0, n_st, dtype=np.float32)
    step = 1.0 + rng.normal(0.002, 0.012, size=(n_days, n_st)).astype(np.float32)
    raw_close = (base_px[None, :] * np.cumprod(step, axis=0)).astype(np.float32)
    raw_open = (raw_close * 0.998).astype(np.float32)
    raw_high = (raw_close * 1.015).astype(np.float32)
    raw_low = (raw_close * 0.985).astype(np.float32)

    # Inject a surgical fried-board (`炸板`) on the final trading day for SZ300001 (index 0):
    # touches +20% intraday high relative to prev close, but closes below limit-up!
    raw_high[-1, 0] = raw_close[-2, 0] * 1.201
    raw_close[-1, 0] = raw_close[-2, 0] * 1.08

    amt = np.full((n_days, n_st), 5e7, dtype=np.float32)
    circ_mv = np.tile(np.linspace(3e9, 1.5e10, n_st, dtype=np.float32), (n_days, 1))
    listed_days = np.full((n_days, n_st), 1500.0, dtype=np.float32)
    listed_days[:, -1] = 400.0  # SZ301999 < 3y listed -> must be excluded from Dual20_3y
    ind_map = np.tile(np.array([(i % 6) + 1 for i in range(n_st)], dtype=np.float32), (n_days, 1))

    etf_codes = ["SH518880", "SH513100", "SH511260"]
    n_etf = len(etf_codes)
    etf_base = np.array([6.0, 1.8, 130.0], dtype=np.float32)
    etf_drift = np.cumprod(1.0 + np.full((n_days, n_etf), 0.0008, dtype=np.float32), axis=0)
    etf_close = (etf_base[None, :] * etf_drift).astype(np.float64)
    etf_open = (etf_close * 0.999).astype(np.float64)
    etf_amt = np.full((n_days, n_etf), 2e8, dtype=np.float64)
    etf_df = pd.DataFrame(etf_close, index=cal, columns=etf_codes)
    etf_store = ETFPanelStore(
        cal=cal,
        codes=etf_codes,
        raw_open=etf_open,
        raw_close=etf_close,
        adj_open=etf_open.copy(),
        adj_close=etf_close.copy(),
        amount_yuan=etf_amt,
        adj_close_df=etf_df.copy(),
    )

    store = FastMarketStore(
        cal=cal,
        codes=codes,
        is_star=is_star,
        is_mc=is_mc,
        raw_open=raw_open,
        raw_close=raw_close,
        raw_high=raw_high,
        raw_low=raw_low,
        adj_open=raw_open.copy(),
        adj_close=raw_close.copy(),
        vol_shares=(amt / np.maximum(raw_close, 1e-3)).astype(np.float32),
        turn_pct=np.full((n_days, n_st), 3.0, dtype=np.float32),
        amount_yuan=amt,
        circ_mv=circ_mv,
        listed_days=listed_days,
        is_st=np.zeros((n_days, n_st), dtype=bool),
        pit_fin_risk=np.zeros((n_days, n_st), dtype=bool),
        limit_up_close=np.zeros((n_days, n_st), dtype=bool),
        limit_down_close=np.zeros((n_days, n_st), dtype=bool),
        limit_up_open=np.zeros((n_days, n_st), dtype=bool),
        limit_down_open=np.zeros((n_days, n_st), dtype=bool),
        last_valid_idx=np.full(n_st, n_days - 1, dtype=np.int32),
        pit_bps=None,
        pit_roe=None,
        pit_ann_rev=None,
        pit_ann_np=None,
        industry_map=ind_map,
        benchmarks=pd.DataFrame({"SH000300": np.linspace(1.0, 1.05, n_days)}, index=cal),
        regime_ext=None,
        etfs=etf_store,
    )

    ret1 = np.zeros((n_days, n_st), dtype=np.float32)
    ret1[1:] = raw_close[1:] / raw_close[:-1] - 1.0
    roc5 = np.zeros((n_days, n_st), dtype=np.float32)
    roc5[5:] = raw_close[5:] / raw_close[:-5] - 1.0

    facs = {
        "ret1": ret1,
        "roc5": roc5,
        "turn20": np.full((n_days, n_st), 3.0, dtype=np.float32),
        "turn_ratio_5_20": np.ones((n_days, n_st), dtype=np.float32),
        "upper_shadow_5d": np.full((n_days, n_st), 0.01, dtype=np.float32),
    }
    pools_20m = {"amt_med20": amt.copy()}
    return Stage6MarketBundle(
        store=store,
        facs=facs,
        pools_20m=pools_20m,
        regime_df=pd.DataFrame({"bot400_breadth_ma20": np.full(n_days, 0.6)}, index=cal),
        m5_c_1430=None,
        m5_vwap_1430_1455=None,
        bot400_limdn_1430=None,
        etf_adj_open_df=etf_df.copy(),
        etf_adj_high_df=etf_df.copy(),
        etf_adj_low_df=etf_df.copy(),
        etf_adj_close_df=etf_df.copy(),
    )


def test_dual20_c4_fail_closed_when_stage6_oof_missing(tmp_path: Path) -> None:
    """Missing Stage 6 C4 OOF/model cache must raise FileNotFoundError immediately without writing partial files."""
    hub_root = tmp_path / "hub_v2"
    out_root = tmp_path / "live_picks"
    empty_exp_dir = tmp_path / "stage6_experiments"
    empty_exp_dir.mkdir(parents=True, exist_ok=True)

    with pytest.raises(FileNotFoundError, match="Stage 6"):
        export_dual20_c4_k12_supercat_etf(
            hub_root=hub_root,
            out_root=out_root,
            stage6_exp_dir=empty_exp_dir,
            stage6_ap_dir=tmp_path / "stage6_ap",
        )
    assert not (out_root / "dual20_c4_k12_supercat_etf").exists()


def test_dual20_c4_surgical_blowoff_veto_blocks_fried_board() -> None:
    """Surgical `is_blowoff_reversal_cn` veto must block fried-board stock from `buy_elig` while keeping `hold_safe`."""
    bundle = _make_dual20_bundle(n_days=25)
    ctx = build_dual20_3y_context(bundle)
    n_t, n_s = bundle.store.raw_close.shape

    # Give SZ300001 (fried-board on final day) the HIGHEST model score
    scores = np.tile(np.linspace(5.0, 0.1, n_s, dtype=np.float32), (n_t, 1))
    c4_mats = {
        "c4_expA_10d": scores,
        "c4_expA_5d": scores,
        "c4_expB_10d": np.full((n_t, n_s), np.nan, dtype=np.float32),
        "c4_expB_5d": np.full((n_t, n_s), np.nan, dtype=np.float32),
        "c4_expC_mg10": np.full((n_t, n_s), np.nan, dtype=np.float32),
        "c4_expC_mg5": np.full((n_t, n_s), np.nan, dtype=np.float32),
    }

    blowoff_mask = compute_blowoff_reversal_cn_mask(bundle, veto_mats={})
    assert bool(blowoff_mask[-1, 0]) is True

    sig_pkg = build_c4_dual20_signal_matrices(bundle, ctx, c4_mats, ls.DEFAULT_C4_DUAL20_CFG, veto_mats={})
    # SZ300001 is vetoed on final day -> buy_elig is False, hold_safe remains True
    assert bool(sig_pkg["buy_elig"][-1, 0]) is False
    assert bool(sig_pkg["hold_safe"][-1, 0]) is True
    # SH600001 (main board, idx -2) & SZ301999 (<3y, idx -1) are excluded from Dual20_3y pool
    assert bool(sig_pkg["pool"][-1, -2]) is False
    assert bool(sig_pkg["pool"][-1, -1]) is False


def test_dual20_c4_end_to_end_export_schema_and_signal_health_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full tmp_path export verifies cb-quant contract files, frozen SHA-256 config, and signal_health integration."""
    bundle = _make_dual20_bundle(n_days=45)
    cal = bundle.store.cal
    codes = bundle.store.codes
    last_dt = cal[-1].strftime("%Y-%m-%d")

    exp_dir = tmp_path / "stage6_experiments"
    ap_dir = tmp_path / "stage6_alphapilot"
    hub_root = tmp_path / "hub_v2"
    out_root = tmp_path / "live_picks"
    exp_dir.mkdir(parents=True, exist_ok=True)
    ap_dir.mkdir(parents=True, exist_ok=True)

    # Write verified frozen IS config
    frozen_doc = write_frozen_is_config(
        {"c4_dual20": dict(ls.DEFAULT_C4_DUAL20_CFG)},
        {"track2_c4": {"ok": True}},
        [],
        out_path=exp_dir / "frozen_cn_stage6_is_config.json",
    )

    # Write synthetic c4_stage6_oof.parquet covering all bundle dates
    oof_rows: list[dict[str, Any]] = []
    for d in cal:
        for idx, c in enumerate(codes):
            val = float(len(codes) - idx) / float(len(codes))
            oof_rows.append(
                {
                    "date": d,
                    "code": c,
                    "c4_expA_10d": val,
                    "c4_expA_5d": val * 0.9,
                    "c4_expB_10d": np.nan,
                    "c4_expB_5d": np.nan,
                    "c4_expC_mg10": np.nan,
                    "c4_expC_mg5": np.nan,
                }
            )
    pd.DataFrame(oof_rows).to_parquet(exp_dir / "c4_stage6_oof.parquet", index=False)

    # Monkeypatch HubStore/bundle loaders so zero production ~/.qlib files are touched
    import cn_limit_lab._live_signals_stage6 as mod_s6
    import cn_limit_lab.stage6.engine as s6_eng

    monkeypatch.setattr(mod_s6, "latest_hub_equity_date", lambda _hs: last_dt)
    monkeypatch.setattr(s6_eng, "load_stage6_market_bundle", lambda **_kw: bundle)

    names = {c: f"测试{c}" for c in codes}
    names.update(ls.ETF_CN_NAMES)

    # 1) Explicit target_date outside OOF must fail-closed
    with pytest.raises(ValueError, match="缺失目标日期"):
        export_dual20_c4_k12_supercat_etf(
            hub_root=hub_root,
            out_root=out_root,
            target_date="2026-12-31",
            names_map=names,
            stage6_exp_dir=exp_dir,
            stage6_ap_dir=ap_dir,
        )

    # 2) Valid export produces all required contract artifacts
    res = export_dual20_c4_k12_supercat_etf(
        hub_root=hub_root,
        out_root=out_root,
        history_days=5,
        skip_backtest=False,
        names_map=names,
        stage6_exp_dir=exp_dir,
        stage6_ap_dir=ap_dir,
    )
    strat_dir = out_root / "dual20_c4_k12_supercat_etf"
    assert (strat_dir / "latest.json").is_file()
    assert (strat_dir / f"picks_{last_dt}.csv").is_file()
    assert (strat_dir / f"picks_{last_dt}.meta.json").is_file()
    assert (strat_dir / "backtest_summary.json").is_file()
    assert (strat_dir / "trades.json").is_file()
    assert (strat_dir / "meta.json").is_file()

    # Check latest.json contract
    latest = json.loads((strat_dir / "latest.json").read_text(encoding="utf-8"))
    assert latest["strategy_key"] == "dual20_c4_k12_supercat_etf"
    assert latest["latest_date"] == last_dt
    assert latest["signal_mode"] == "pure_ranked_signal"
    assert latest["signal_schema_version"] == 2
    assert latest["spec"]["topk"] == 12
    assert latest["spec"]["buffer_rank"] == 72
    assert latest["model_meta"]["frozen_config_sha256"] == frozen_doc["sha256"]
    assert res["meta_path"] == str(strat_dir / "meta.json")

    # Check meta.json contract
    meta_doc = json.loads((strat_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta_doc["strategy_key"] == "dual20_c4_k12_supercat_etf"
    assert meta_doc["c4_config"]["top_k"] == 12
    assert meta_doc["c4_config"]["veto_mode"] == "blowoff_only"
    assert meta_doc["frozen_config_sha256"] == frozen_doc["sha256"]
    assert meta_doc["degraded"] is False

    # Check picks CSV exact 23-column cb-quant contract + surgical blowoff veto enforcement
    with (strat_dir / f"picks_{last_dt}.csv").open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == ls.PICKS_CSV_COLUMNS
        rows = list(reader)
    by_code = {r["code"]: r for r in rows}
    assert "SH600001" not in by_code
    assert "SZ301999" not in by_code
    assert by_code["SZ300001"]["buy_eligible"] == "0"  # fried-board vetoed!
    assert by_code["SZ300001"]["hold_safe"] == "1"
    assert by_code["SZ300001"]["board"] == "创业板"
    assert by_code["SZ300001"]["lot_size"] == "100"
    assert by_code["SH688001"]["board"] == "科创板"
    assert by_code["SH688001"]["lot_size"] == "200"

    # Check backtest_summary.json contract & seamless consumption by signal_health `cn_dual20_c4`
    bt = json.loads((strat_dir / "backtest_summary.json").read_text(encoding="utf-8"))
    assert bt["default_strategy"] == "dual20_c4_k12_supercat_etf"
    assert "oos_from_2023" in bt["windows"]
    assert "full_from_2020" in bt["windows"]
    strat_bt = bt["windows"]["oos_from_2023"]["strategies"]["dual20_c4_k12_supercat_etf"]
    assert len(strat_bt["series"]) >= 30
    assert "nav" in strat_bt["series"][0] and "ew_nav" in strat_bt["series"][0]

    # Check trades.json contract
    trades = json.loads((strat_dir / "trades.json").read_text(encoding="utf-8"))
    assert trades["strategy"] == "dual20_c4_k12_supercat_etf"
    assert trades["total"] > 0
    assert any("双创C4 Stage6" in tr["reason"] for tr in trades["trades"] if tr["action"] == "BUY")

    # End-to-end handshake with signal_health `cn_dual20_c4` ml_cross_section loader
    from signal_health.registry import StrategyHealthSpec
    from signal_health.runner import build_signal_health_report

    eq_dir = hub_root / "silver" / "bars_1d" / "equities"
    eq_dir.mkdir(parents=True, exist_ok=True)
    st = bundle.store
    eq_rows = [
        {
            "date": d,
            "code": c,
            "raw_close": float(st.raw_close[di, ci]),
            "adj_open": float(st.raw_open[di, ci]),
            "adj_close": float(st.adj_close[di, ci]),
            "amount_yuan": float(st.amount_yuan[di, ci]),
            "circ_mv": float(st.circ_mv[di, ci]),
            "listed_days": float(st.listed_days[di, ci]),
            "is_st": bool(st.is_st[di, ci]),
            "exact_pit_fin_risk": bool(st.pit_fin_risk[di, ci]),
            "limit_up_open": bool(st.limit_up_open[di, ci]),
        }
        for di, d in enumerate(cal)
        for ci, c in enumerate(codes)
    ]
    eq_df = pd.DataFrame(eq_rows)
    for yr, grp in eq_df.groupby(eq_df["date"].dt.year):
        grp.to_parquet(eq_dir / f"year={int(yr)}.parquet", index=False)

    c4_spec = StrategyHealthSpec(
        id="cn_dual20_c4",
        name="A股 · 双创 Stage 6 冠军 (C4 SuperCat)",
        market="cn",
        kind="ml_cross_section",
        monitor_level="watch",
        page_link="qlib-star",
        loader="dual20_c4_supercat",
        params={
            "oof_path": str(exp_dir / "c4_stage6_oof.parquet"),
            "frozen_config_path": str(exp_dir / "frozen_cn_stage6_is_config.json"),
            "hub_root": str(hub_root),
            "horizon_days": 5,
            "top_k": 10,
            "min_cross_section": 10,
        },
    )
    sh_rep = build_signal_health_report(
        registry=(c4_spec,),
        output_path=tmp_path / "signal_health.json",
        score_dir=tmp_path / "live_scores",
        cn_bars_dir=eq_dir,
        us_wide_open=tmp_path / "missing_us.parquet",
    )
    c4_health = sh_rep["strategies"][0]
    assert c4_health["id"] == "cn_dual20_c4"
    assert c4_health["kind"] == "ml_cross_section"
    assert c4_health["thresholds"]["unit"] == "ic"
    assert c4_health["status"] in {"green", "yellow", "red"}
    assert c4_health["freshness"]["latest_signal_date"] == last_dt
    assert len(c4_health["sub_branches"]) == 2
