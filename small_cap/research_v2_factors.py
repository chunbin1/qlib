"""Step 3A: Interpretable Multi-Factor Micro-Cap Alpha Research & IC Diagnostics."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from small_cap.engine import PanelStore, load_panels, run_backtest
from small_cap.research_v1_baseline import build_buffer_weights

OUT_DIR = Path("/Users/lee/.gemini/antigravity/worktrees/qlib/star_market_strategy_backtest/outputs/small_cap")


def cs_rank_pct(df: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank in [0, 1] strictly inside `mask`."""
    sub = df.where(mask)
    return sub.rank(axis=1, pct=True, method="average")


def compute_pool_ic(factor_df: pd.DataFrame, fwd_ret: pd.DataFrame, pool_mask: pd.DataFrame) -> dict[str, float]:
    """Compute mean Spearman Rank IC and ICIR inside pool_mask (2020-01 ~ 2026-11)."""
    sub_mask = pool_mask & (pool_mask.index.to_series().values[:, None] >= pd.Timestamp("2020-01-02"))
    f = factor_df.where(sub_mask)
    y = fwd_ret.where(sub_mask)
    # Rank across columns then correlate
    fr = f.rank(axis=1)
    yr = y.rank(axis=1)
    fr_c = fr.sub(fr.mean(axis=1), axis=0)
    yr_c = yr.sub(yr.mean(axis=1), axis=0)
    num = (fr_c * yr_c).sum(axis=1)
    den = np.sqrt((fr_c ** 2).sum(axis=1) * (yr_c ** 2).sum(axis=1))
    ic = (num / den.replace(0, np.nan)).dropna()
    return {
        "ic_mean": round(float(ic.mean()), 4),
        "ic_std": round(float(ic.std()), 4),
        "icir": round(float(ic.mean() / (ic.std() + 1e-9)), 3),
        "ic_pos_rate": round(float((ic > 0).mean()), 3),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panels: PanelStore = load_panels()
    cal = panels.cal

    tradable = (panels.amount_yuan > 0) & panels.circ_mv.notna() & panels.adj_close.notna()
    amt_med20 = panels.amount_yuan.rolling(20, min_periods=5).median()
    safe_elig = (
        tradable
        & (~panels.is_st)
        & (panels.listed_days >= 60)
        & (panels.raw_close >= 2.0)
        & (amt_med20 >= 2e7)
        & (~panels.pit_fin_risk)
    )

    # Candidate Micro-Cap Pools by circ_mv rank inside safe_elig
    mv_rank = panels.circ_mv.where(safe_elig).rank(axis=1, ascending=True, method="first")
    pool_300 = safe_elig & (mv_rank <= 300)
    pool_400 = safe_elig & (mv_rank <= 400)
    pool_500 = safe_elig & (mv_rank <= 500)

    # Strictly causal features at close of T
    ret1 = panels.adj_ret
    roc5 = panels.adj_close / panels.adj_close.shift(5) - 1.0
    roc10 = panels.adj_close / panels.adj_close.shift(10) - 1.0
    roc20 = panels.adj_close / panels.adj_close.shift(20) - 1.0
    roc60 = panels.adj_close / panels.adj_close.shift(60) - 1.0
    vol20 = ret1.rolling(20, min_periods=10).std()
    vol60 = ret1.rolling(60, min_periods=20).std()
    turn20 = panels.turn_pct.rolling(20, min_periods=5).mean()
    illiq20 = (ret1.abs() / (panels.amount_yuan / 1e8).clip(lower=0.05)).rolling(20, min_periods=5).mean()
    ps_ratio = (panels.circ_mv / panels.pit_ann_rev.where(panels.pit_ann_rev > 1e6)).clip(lower=0.0, upper=200.0)
    pb_ratio = (panels.raw_close / panels.pit_bps.where(panels.pit_bps > 0.05)).clip(lower=0.0, upper=100.0)

    # 5-day forward return (T+1 close -> T+6 close, strictly for IC evaluation)
    fwd_5d = panels.adj_close.shift(-6) / panels.adj_close.shift(-1) - 1.0
    fwd_10d = panels.adj_close.shift(-11) / panels.adj_close.shift(-1) - 1.0

    raw_factors = {
        "size_neg_mv": -panels.circ_mv,
        "low_turn20": -turn20,
        "low_vol20": -vol20,
        "rev_5d": -roc5,
        "rev_10d": -roc10,
        "rev_20d": -roc20,
        "mom_60d_sharpe": roc60 / (vol60 + 1e-6),
        "quality_roe": panels.pit_roe,
        "low_ps": -ps_ratio,
        "low_pb": -pb_ratio,
        "high_illiq": illiq20,
    }

    print("\n=== Single-Factor Rank IC inside Safe Bottom-400 Pool ===")
    ic_summary = {}
    for fname, fdf in raw_factors.items():
        ic5 = compute_pool_ic(fdf, fwd_5d, pool_400)
        ic10 = compute_pool_ic(fdf, fwd_10d, pool_400)
        ic_summary[fname] = {"fwd_5d": ic5, "fwd_10d": ic10}
        print(
            f"  {fname:<18s} | 5d IC={ic5['ic_mean']:+6.4f} (IR={ic5['icir']:+5.3f}, Pos={ic5['ic_pos_rate']:.2f}) | "
            f"10d IC={ic10['ic_mean']:+6.4f} (IR={ic10['icir']:+5.3f}, Pos={ic10['ic_pos_rate']:.2f})"
        )

    # Build cross-sectional rank factors inside pool_400 (and pool_300 / pool_500)
    def build_combo_score(pool: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
        total = pd.DataFrame(0.0, index=cal, columns=panels.codes, dtype="float32")
        for fn, w in weights.items():
            r = cs_rank_pct(raw_factors[fn], pool).fillna(0.5)
            total = total + np.float32(w) * r.astype("float32")
        return total

    combos = [
        ("Pure_Size_Pool400_K30", pool_400, {"size_neg_mv": 1.0}, 30, 100, 5),
        ("Size+LowTurn_Pool400_K30", pool_400, {"size_neg_mv": 0.5, "low_turn20": 0.5}, 30, 100, 5),
        ("Size+LowVol_Pool400_K30", pool_400, {"size_neg_mv": 0.5, "low_vol20": 0.5}, 30, 100, 5),
        ("Size+Rev10_Pool400_K30", pool_400, {"size_neg_mv": 0.5, "rev_10d": 0.5}, 30, 100, 5),
        ("Size+LowPS+ROE_Pool400_K30", pool_400, {"size_neg_mv": 0.5, "low_ps": 0.25, "quality_roe": 0.25}, 30, 100, 5),
        ("MF4_Size+Turn+Vol+Rev10_K30_R5", pool_400, {"size_neg_mv": 0.35, "low_turn20": 0.25, "low_vol20": 0.20, "rev_10d": 0.20}, 30, 100, 5),
        ("MF5_Size+Turn+Vol+Rev10+Qual_K30_R5", pool_400, {"size_neg_mv": 0.30, "low_turn20": 0.20, "low_vol20": 0.20, "rev_10d": 0.15, "low_ps": 0.15}, 30, 100, 5),
        ("MF5_Pool300_K30_R5", pool_300, {"size_neg_mv": 0.30, "low_turn20": 0.20, "low_vol20": 0.20, "rev_10d": 0.15, "low_ps": 0.15}, 30, 100, 5),
        ("MF5_Pool500_K30_R5", pool_500, {"size_neg_mv": 0.30, "low_turn20": 0.20, "low_vol20": 0.20, "rev_10d": 0.15, "low_ps": 0.15}, 30, 100, 5),
        ("MF5_Pool400_K30_R10", pool_400, {"size_neg_mv": 0.30, "low_turn20": 0.20, "low_vol20": 0.20, "rev_10d": 0.15, "low_ps": 0.15}, 30, 100, 10),
        ("MF5_Pool400_K50_B150_R10", pool_400, {"size_neg_mv": 0.30, "low_turn20": 0.20, "low_vol20": 0.20, "rev_10d": 0.15, "low_ps": 0.15}, 50, 150, 10),
    ]

    print("\n=== Multi-Factor Strategy Backtests (30bps RT Slippage) ===")
    exp_results = {}
    for name, pool, w_dict, top_k, buf, freq in combos:
        sc = build_combo_score(pool, w_dict)
        w = build_buffer_weights(sc, pool, top_k=top_k, hold_buffer=buf, rebal_freq=freq)
        bt = run_backtest(panels, w, slip_rt_bps=30.0)
        exp_results[name] = {
            "weights": w_dict,
            "top_k": top_k,
            "hold_buffer": buf,
            "rebal_freq": freq,
            "full": bt["metrics_full"],
            "2023_2026": bt["metrics_2023_2026"],
        }
        mf = bt["metrics_full"]
        m4 = bt["metrics_2023_2026"]
        print(
            f"  {name:<36s} | 7y: Tot={mf['total_ret_pct']:+7.2f}% CAGR={mf['cagr_252_pct']:+6.2f}% "
            f"Sh={mf['sharpe']:5.2f} MDD={mf['mdd_pct']:6.2f}% Turn={mf.get('ann_turnover',0):4.1f}x | "
            f"4y: CAGR={m4['cagr_252_pct']:+6.2f}% MDD={m4['mdd_pct']:6.2f}%"
        )

    out_path = OUT_DIR / "v2_factors_results.json"
    out_path.write_text(json.dumps({"ic_summary": ic_summary, "experiments": exp_results}, indent=2, ensure_ascii=False))
    print(f"\nSaved V2 factor results to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
