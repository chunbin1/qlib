"""V4 Champions Verification: Ablation (Selection vs Timing), Large-Cap Momentum+MineSweep,
MA Sensitivity Plateau Check, Annual Breakdown, and Slippage Stress Tests."""
from __future__ import annotations

import json
import os
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import qlib
from qlib.constant import REG_CN
from qlib.contrib.evaluate import risk_analysis
from qlib.data import D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_star_v3 as v3

OUT_JSON = v3.REPO_ROOT / "outputs" / "star_market" / "star_market_v4_champions.json"


def make_custom_trend_exposure(ew_nav: pd.Series, dates: pd.DatetimeIndex, fast: int, slow: int, low_exp: float = 0.0) -> pd.Series:
    nav_s = ew_nav.shift(1).reindex(dates)
    ma_f = ew_nav.rolling(fast).mean().shift(1).reindex(dates)
    ma_s = ew_nav.rolling(slow).mean().shift(1).reindex(dates)
    score = (nav_s > ma_f).astype(float) + (nav_s > ma_s).astype(float)
    return score.map({2.0: 0.95, 1.0: 0.50, 0.0: low_exp}).fillna(0.95)


def run_with_custom_exposure(
    signal: pd.Series,
    mkt: dict[str, Any],
    exposure_override: pd.Series | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    if exposure_override is None:
        return v3.simulate_qlib_aligned(signal, mkt, **kwargs)
    # Temporarily patch build_exposure_series
    orig = v3.build_exposure_series
    v3.build_exposure_series = lambda m, d, mode: exposure_override.reindex(d).fillna(0.95)
    try:
        return v3.simulate_qlib_aligned(signal, mkt, exposure_mode="custom", **kwargs)
    finally:
        v3.build_exposure_series = orig


def eval_pure_index_timing(ret_s: pd.Series, exp_s: pd.Series, ew_b: pd.Series, s50_b: pd.Series) -> dict[str, Any]:
    """Pure benchmark + timing ablation (zero stock-selection alpha) to isolate timing vs alpha."""
    dates = exp_s.index
    r = ret_s.reindex(dates).fillna(0.0)
    # Apply causal T-1 exposure (exp_s is already T-1 close signal applied at T close -> T+1 ret!)
    # Shift exp_s by 1 more day so position set at T close earns return on T+1!
    pos = exp_s.shift(1).fillna(0.0)
    turn = pos.diff().abs().fillna(pos.abs())
    cost = turn * 0.00036  # avg one-way fee
    net = pos * r - cost

    out = {}
    for wname, s_dt, e_dt in v3.ANNUAL_WINDOWS:
        sl = net.loc[s_dt:e_dt]
        eb = ew_b.reindex(dates).loc[s_dt:e_dt].fillna(0.0)
        sb = s50_b.reindex(dates).loc[s_dt:e_dt].fillna(0.0)
        nav = (1.0 + sl).cumprod()
        mdd = float((nav / nav.cummax() - 1.0).min())
        ra = risk_analysis(sl, freq="day")
        ann = float(ra.loc["annualized_return", "risk"])
        sh = float(ra.loc["information_ratio", "risk"])
        cal = float(ann / abs(mdd)) if abs(mdd) > 1e-6 else 0.0
        ra_ew = risk_analysis(sl - eb, freq="day")
        ra_s50 = risk_analysis(sl - sb, freq="day")
        out[wname] = {
            "tot_ret": float(nav.iloc[-1] - 1.0),
            "ann_ret": ann,
            "sharpe": sh,
            "mdd": mdd,
            "calmar": cal,
            "avg_exp": float(pos.loc[s_dt:e_dt].mean()),
            "avg_npos": 0.0,
            "turnover": float(turn.loc[s_dt:e_dt].mean()),
            "ann_excess_ew": float(ra_ew.loc["annualized_return", "risk"]),
            "ir_ew": float(ra_ew.loc["information_ratio", "risk"]),
            "ann_excess_s50": float(ra_s50.loc["annualized_return", "risk"]),
            "ir_s50": float(ra_s50.loc["information_ratio", "risk"]),
        }
    return out


def main() -> None:
    qlib.init(provider_uri=str(v3.QLIB_DATA_DIR), region=REG_CN)
    mkt = v3.load_market_matrices()

    raw_models: dict[str, pd.Series] = {
        "base_tr_1d": pd.read_pickle(v3.BASE_DIR / "pred_transformer.pkl").squeeze().sort_index(),
        "base_lgb_1d": pd.read_pickle(v3.BASE_DIR / "pred_lightgbm.pkl").squeeze().sort_index(),
    }
    for p in sorted(v3.V2_DIR.glob("pred_*.pkl")):
        raw_models[p.stem.replace("pred_", "")] = pd.read_pickle(p).squeeze().sort_index()

    common_idx = raw_models["base_tr_1d"].index
    for s in raw_models.values():
        common_idx = common_idx.intersection(s.index)
    models = {k: v.loc[common_idx] for k, v in raw_models.items()}
    ranks = {k: v3.cs_rank(v) for k, v in models.items()}
    zscores = {k: v3.cs_zscore(v) for k, v in models.items()}

    dates = mkt["ret"].loc[v3.OOS_START:v3.OOS_END].index

    # Compute causal 60d risk-adjusted momentum (Sharpe Mom 60d) for large-cap trend selection
    c_mat = mkt["close"]
    r_mat = mkt["ret"]
    mom60 = (c_mat / c_mat.shift(60) - 1.0) / (r_mat.rolling(60, min_periods=30).std() * np.sqrt(252) + 0.05)
    mom60_s = mom60.stack().reindex(common_idx).fillna(0.0)
    mom60_s.index.names = ["datetime", "instrument"]
    mom60_rank = v3.cs_rank(mom60_s)

    # Signals
    base_rank50 = 0.5 * ranks["base_tr_1d"] + 0.5 * ranks["base_lgb_1d"]
    base_z70 = 0.7 * zscores["base_tr_1d"] + 0.3 * zscores["base_lgb_1d"]

    # V4 Retail Champion Signal (focused on proven positive-alpha top-monotonicity models!)
    # 50% STAR-native 5d custom + 25% Dual20 20d custom + 15% Dual20 5d pure + 10% Base TR 1d (mine-sweeper)
    v4_retail = (
        0.50 * ranks["lgb_star_plus_5d"]
        + 0.25 * ranks["lgb_dual20_plus_20d"]
        + 0.15 * ranks["lgb_dual20_pure_5d"]
        + 0.10 * ranks["base_tr_1d"]
    )
    # V4 Pure (Size-neutral) Signal: zero absolute amount features
    v4_pure = (
        0.45 * ranks["lgb_dual20_pure_5d"]
        + 0.30 * ranks["lgb_dual20_pure_20d"]
        + 0.25 * ranks["base_tr_1d"]
    )
    # Mine-sweeper (top Bot-30 crash detectors)
    mine_parts = [ranks["lgb_dual20_pure_5d"], ranks["base_tr_1d"], ranks["lgb_star_plus_5d"], ranks["lgb_dual20_pure_20d"]]
    if "gru_1d" in ranks:
        mine_parts.append(ranks["gru_1d"])
    if "tr_5d" in ranks:
        mine_parts.append(ranks["tr_5d"])
    mine_sweeper = sum(mine_parts) / len(mine_parts)

    # Large-cap trend + ML quality signal: 60d Sharpe Mom + size-neutral 20d trend + base_lgb_1d
    large_mom_ml = 0.50 * mom60_rank + 0.30 * ranks["lgb_dual20_pure_20d"] + 0.20 * ranks["base_lgb_1d"]

    exp_20_60_z = make_custom_trend_exposure(mkt["ew_nav"], dates, 20, 60, low_exp=0.0)
    exp_20_60_20 = make_custom_trend_exposure(mkt["ew_nav"], dates, 20, 60, low_exp=0.20)

    results: dict[str, Any] = {}
    hdr = f"{'Key':30s} | {'TotRet':>8s} | {'AnnRet':>7s} | {'Sharpe':>6s} | {'MDD':>7s} | {'Calm':>5s} | {'ExEW':>7s} {'IREW':>5s} | {'ExS50':>7s} {'IRS50':>5s} | {'Exp':>4s} | {'Turn':>5s}"
    print("\n" + hdr)
    print("-" * len(hdr))

    def record(key: str, name: str, res: dict[str, Any]) -> None:
        results[key] = {"name": name, "metrics": res}
        m = res["2023-2026"]
        print(
            f"{key:30s} | {m['tot_ret']*100:+7.2f}% | {m['ann_ret']*100:+6.2f}% | {m['sharpe']:6.2f} | "
            f"{m['mdd']*100:6.2f}% | {m['calmar']:5.2f} | {m['ann_excess_ew']*100:+6.2f}% {m['ir_ew']:+5.2f} | "
            f"{m['ann_excess_s50']*100:+6.2f}% {m['ir_s50']:+5.2f} | {m['avg_exp']*100:3.0f}% | {m['turnover']*100:4.1f}%",
            flush=True,
        )

    # ---- A. Pure Benchmarks & Pure Timing Ablation (isolate Timing vs Stock Selection!) ----
    full_exp = pd.Series(1.0, index=dates)
    record("A0_bench_star_ew", "[基准] 科创全市场等权 (复权满仓)", eval_pure_index_timing(mkt["ew_ret"], full_exp, mkt["ew_ret"], mkt["s50_ret"]))
    record("A1_bench_star50", "[基准] 科创50指数 SH000688 (满仓)", eval_pure_index_timing(mkt["s50_ret"], full_exp, mkt["ew_ret"], mkt["s50_ret"]))
    record("A2_pure_timing_ew", "[纯择时消融] 科创等权 + 双均线(20/60)", eval_pure_index_timing(mkt["ew_ret"], exp_20_60_z, mkt["ew_ret"], mkt["s50_ret"]))
    record("A3_pure_timing_s50", "[纯择时消融] 科创50 + 双均线(20/60)", eval_pure_index_timing(mkt["s50_ret"], exp_20_60_z, mkt["ew_ret"], mkt["s50_ret"]))

    # ---- B. Baseline vs V4 Champions (Full Exposure vs Trend Timing) ----
    suite: list[tuple[str, str, pd.Series, pd.Series | None, dict[str, Any]]] = [
        # Baseline + Timing check
        ("B0_base_r50_t50_full", "[基线] Rank50/50 Top50 (满仓)", base_rank50, None, dict(mode="topk_dropout", topk=50, n_drop=5, hold_thresh=1)),
        ("B1_base_r50_t50_trend0", "[基线+择时] Rank50/50 Top50 + 双均线(20/60)", base_rank50, exp_20_60_z, dict(mode="topk_dropout", topk=50, n_drop=5, hold_thresh=1)),
        ("B2_base_z70_t20h5_full", "[基线主推] Z70 Top20持5天 (满仓)", base_z70, None, dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)),
        ("B3_base_z70_t20h5_trend0", "[基线主推+择时] Z70 Top20持5天 + 双均线", base_z70, exp_20_60_z, dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)),

        # V4 Retail Champions (Full Exposure)
        ("C0_star_plus5d_t20h5_full", "[V4单模] 科创增强5d Top20持5天 (满仓)", models["lgb_star_plus_5d"], None, dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)),
        ("C1_v4_retail_t20h5_full", "[V4旗舰] 跨周期融合 Top20持5天 (满仓)", v4_retail, None, dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)),
        ("C2_v4_retail_t30h5_full", "[V4旗舰] 跨周期融合 Top30持5天 (满仓)", v4_retail, None, dict(mode="topk_dropout", topk=30, n_drop=3, hold_thresh=5)),
        ("C3_v4_retail_t50_full", "[V4旗舰] 跨周期融合 Top50 Drop5 (满仓)", v4_retail, None, dict(mode="topk_dropout", topk=50, n_drop=5, hold_thresh=1)),
        ("C4_v4_pure_t30h5_full", "[V4风格中性] 无成交额融合 Top30持5天 (满仓)", v4_pure, None, dict(mode="topk_dropout", topk=30, n_drop=3, hold_thresh=5)),

        # V4 Retail Champions + Trend Timing (MA20/60)
        ("D0_star_plus5d_t20h5_t0", "[V4单模+择时] 科创增强5d Top20持5天 + 强趋势", models["lgb_star_plus_5d"], exp_20_60_z, dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)),
        ("D1_v4_retail_t20h5_t0", "[V4旗舰+择时] 跨周期融合 Top20持5天 + 强趋势", v4_retail, exp_20_60_z, dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)),
        ("D2_v4_retail_t30h5_t0", "[V4旗舰+择时] 跨周期融合 Top30持5天 + 强趋势", v4_retail, exp_20_60_z, dict(mode="topk_dropout", topk=30, n_drop=3, hold_thresh=5)),
        ("D3_v4_retail_t50_t0", "[V4旗舰+择时] 跨周期融合 Top50 + 强趋势", v4_retail, exp_20_60_z, dict(mode="topk_dropout", topk=50, n_drop=5, hold_thresh=1)),
        ("D4_v4_retail_t20h5_t20", "[V4旗舰+温和择时] Top20持5天 + 趋势(95/50/20)", v4_retail, exp_20_60_20, dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)),
        ("D5_v4_pure_t30h5_t0", "[V4中性+择时] 无成交额融合 Top30 + 强趋势", v4_pure, exp_20_60_z, dict(mode="topk_dropout", topk=30, n_drop=3, hold_thresh=5)),

        # Large-Cap / High-Liquidity Track (Top-30% liquid >= 150M & Top-50% >= 80M)
        ("E0_liq30_mom60_t20w_full", "[大票动量] 流动前30%·排雷35%+60d动量 Top20周频(满仓)", mom60_rank, None, dict(mode="buffer", topk=20, buffer_rank=50, hold_thresh=5, rebalance_freq=5, liq_quantile=0.70, mine_filter_signal=mine_sweeper, mine_drop_pct=0.35)),
        ("E1_liq30_mom60_t20w_t0", "[大票动量+择时] 流动前30%·排雷35%+60d动量 Top20+强趋势", mom60_rank, exp_20_60_z, dict(mode="buffer", topk=20, buffer_rank=50, hold_thresh=5, rebalance_freq=5, liq_quantile=0.70, mine_filter_signal=mine_sweeper, mine_drop_pct=0.35)),
        ("E2_liq30_mom_ml_t20w_full", "[大票动量ML] 流动前30%·排雷35%+动量ML Top20周频(满仓)", large_mom_ml, None, dict(mode="buffer", topk=20, buffer_rank=50, hold_thresh=5, rebalance_freq=5, liq_quantile=0.70, mine_filter_signal=mine_sweeper, mine_drop_pct=0.35)),
        ("E3_liq30_mom_ml_t20w_t0", "[大票动量ML+择时] 流动前30%·排雷35%+动量ML Top20+强趋势", large_mom_ml, exp_20_60_z, dict(mode="buffer", topk=20, buffer_rank=50, hold_thresh=5, rebalance_freq=5, liq_quantile=0.70, mine_filter_signal=mine_sweeper, mine_drop_pct=0.35)),
        ("E4_liq50_mom60_t30w_t0", "[中大票动量+择时] 流动前50%·排雷35%+60d动量 Top30+强趋势", mom60_rank, exp_20_60_z, dict(mode="buffer", topk=30, buffer_rank=80, hold_thresh=5, rebalance_freq=5, liq_quantile=0.50, mine_filter_signal=mine_sweeper, mine_drop_pct=0.35)),
        ("E5_liq30_ms40_iv_t0", "[超大资金宽基] 流动前30%·周频排雷40%逆波+强趋势", mine_sweeper, exp_20_60_z, dict(mode="mine_sweep_pool", liq_quantile=0.70, mine_filter_signal=mine_sweeper, mine_drop_pct=0.40, rebalance_freq=5, weighting="inv_vol")),

        # Slippage Stress Tests on Champions (20bps & 40bps round-trip!)
        ("F0_D1_v4_retail_slip20", "[滑点千2] V4旗舰 Top20持5天 + 强趋势", v4_retail, exp_20_60_z, dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5, slippage_one_way=0.0010)),
        ("F1_D1_v4_retail_slip40", "[滑点千4] V4旗舰 Top20持5天 + 强趋势", v4_retail, exp_20_60_z, dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5, slippage_one_way=0.0020)),
        ("F2_E1_liq30_mom_slip20", "[滑点千2] 大票排雷+60d动量 Top20 + 强趋势", mom60_rank, exp_20_60_z, dict(mode="buffer", topk=20, buffer_rank=50, hold_thresh=5, rebalance_freq=5, liq_quantile=0.70, mine_filter_signal=mine_sweeper, mine_drop_pct=0.35, slippage_one_way=0.0010)),
        ("F3_E1_liq30_mom_slip40", "[滑点千4] 大票排雷+60d动量 Top20 + 强趋势", mom60_rank, exp_20_60_z, dict(mode="buffer", topk=20, buffer_rank=50, hold_thresh=5, rebalance_freq=5, liq_quantile=0.70, mine_filter_signal=mine_sweeper, mine_drop_pct=0.35, slippage_one_way=0.0020)),
    ]

    # ---- G. Anti-Overfitting MA Parameter Plateau Sensitivity (5 neighborhoods on D1) ----
    for fast, slow in [(15, 50), (20, 60), (20, 80), (25, 60), (30, 90)]:
        e_ov = make_custom_trend_exposure(mkt["ew_nav"], dates, fast, slow, low_exp=0.0)
        suite.append((f"G_sens_D1_MA{fast}_{slow}", f"[稳健性] V4旗舰 Top20持5天 + MA({fast}/{slow})", v4_retail, e_ov, dict(mode="topk_dropout", topk=20, n_drop=2, hold_thresh=5)))

    for key, name, sig, exp_ov, kwargs in suite:
        res = run_with_custom_exposure(sig, mkt, exposure_override=exp_ov, **kwargs)
        record(key, name, res)

    # Print annual breakdown for top champions
    print("\n=== ANNUAL BREAKDOWN OF CHAMPIONS ===")
    for k in ["A0_bench_star_ew", "A1_bench_star50", "A2_pure_timing_ew", "B0_base_r50_t50_full", "C1_v4_retail_t20h5_full", "D1_v4_retail_t20h5_t0", "D0_star_plus5d_t20h5_t0", "E1_liq30_mom60_t20w_t0", "E5_liq30_ms40_iv_t0"]:
        print(f"\n-- {k}: {results[k]['name']} --")
        for yr in ["2023", "2024", "2025", "2026"]:
            m = results[k]["metrics"][yr]
            print(f"  {yr}: Tot={m['tot_ret']*100:+7.2f}% | Sharpe={m['sharpe']:+5.2f} | MDD={m['mdd']*100:6.2f}% | Exp={m['avg_exp']*100:3.0f}% | Turn={m['turnover']*100:4.1f}%")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"generated_at_utc": datetime.now(timezone.utc).isoformat(), "experiments": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[V4] Saved {len(results)} experiments to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
