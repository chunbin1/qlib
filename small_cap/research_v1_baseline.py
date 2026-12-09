"""Step 2: Micro-Cap 400 Replica, Board Scope Ablation, Hard Risk-Filter Ablation & Size/Freq Grid."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from small_cap.engine import PanelStore, compute_metrics, load_panels, run_backtest

OUT_DIR = Path("/Users/lee/.gemini/antigravity/worktrees/qlib/star_market_strategy_backtest/outputs/small_cap")


def build_buffer_weights(
    score_df: pd.DataFrame,
    eligible_df: pd.DataFrame,
    top_k: int = 30,
    hold_buffer: int = 100,
    rebal_freq: int = 5,
    start_date: str = "2020-01-02",
    end_date: str = "2026-11-26",
) -> pd.DataFrame:
    """Build strictly causal target weights with rank-buffer & periodic rebalance.

    Higher score = better (e.g. -circ_mv for pure small-cap).
    On rebalance days:
      - Keep existing holdings that remain eligible AND rank <= hold_buffer.
      - Fill remaining slots up to top_k with highest-scoring eligible candidates.
      - Equal-weight target among selected holdings.
    Between rebalance days:
      - Keep weights unchanged (so engine lets winners drift naturally without daily rebalancing).
    """
    cal = score_df.index
    codes = list(score_df.columns)
    n_days, n_stocks = score_df.shape

    score_np = score_df.values
    elig_np = eligible_df.values

    w_mat = np.zeros((n_days, n_stocks), dtype=np.float32)
    mask = (cal >= pd.Timestamp("2019-12-20")) & (cal <= pd.Timestamp(end_date))
    active_indices = np.where(mask)[0]

    held: set[int] = set()
    last_w = np.zeros(n_stocks, dtype=np.float32)

    for step_i, t in enumerate(active_indices):
        if step_i % rebal_freq == 0:
            elig_idx = np.where(elig_np[t] & np.isfinite(score_np[t]))[0]
            if len(elig_idx) == 0:
                held = set()
                last_w = np.zeros(n_stocks, dtype=np.float32)
            else:
                # Sort descending by score
                sc = score_np[t, elig_idx]
                order = elig_idx[np.argsort(-sc, kind="mergesort")]
                rank_map = {int(idx): r + 1 for r, idx in enumerate(order)}

                kept = [idx for idx in held if rank_map.get(idx, 10**9) <= hold_buffer]
                kept_set = set(kept)
                needed = max(0, top_k - len(kept))
                adds = [int(idx) for idx in order if int(idx) not in kept_set][:needed]
                sel = kept + adds
                held = set(sel)
                last_w = np.zeros(n_stocks, dtype=np.float32)
                if sel:
                    last_w[sel] = 1.0 / len(sel)
        w_mat[t] = last_w

    return pd.DataFrame(w_mat, index=cal, columns=codes)


def build_equal_top_weights(
    score_df: pd.DataFrame,
    eligible_df: pd.DataFrame,
    top_k: int = 400,
    rebal_freq: int = 5,
    end_date: str = "2026-11-26",
) -> pd.DataFrame:
    return build_buffer_weights(
        score_df=score_df,
        eligible_df=eligible_df,
        top_k=top_k,
        hold_buffer=top_k,
        rebal_freq=rebal_freq,
        end_date=end_date,
    )


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panels: PanelStore = load_panels()
    cal = panels.cal
    codes = panels.codes

    # Benchmarks
    bench_res = {}
    for bcode in ["SH000300", "SH000852", "SZ399303"]:
        s = panels.benchmarks[bcode].dropna()
        bench_res[bcode] = {
            "full": compute_metrics(s, start="2020-01-02", end="2026-11-26"),
            "2023_2026": compute_metrics(s, start="2023-01-03", end="2026-11-26"),
        }

    # Base common masks (strictly causal at close of T)
    tradable = (panels.amount_yuan > 0) & panels.circ_mv.notna() & panels.adj_close.notna()
    non_st = ~panels.is_st
    listed_60 = panels.listed_days >= 60
    amt_med20 = panels.amount_yuan.rolling(20, min_periods=5).median()
    neg_mv_score = -panels.circ_mv

    results: dict[str, dict] = {"benchmarks": bench_res, "experiments": {}}

    def record(name: str, w: pd.DataFrame, slip_bps: float = 30.0) -> None:
        bt = run_backtest(panels, w, slip_rt_bps=slip_bps)
        results["experiments"][name] = {
            "slip_rt_bps": slip_bps,
            "full": bt["metrics_full"],
            "2023_2026": bt["metrics_2023_2026"],
        }
        mf = bt["metrics_full"]
        m4 = bt["metrics_2023_2026"]
        print(
            f"  {name:<36s} | 7y: Tot={mf['total_ret_pct']:+7.2f}% CAGR={mf['cagr_252_pct']:+6.2f}% "
            f"Sh={mf['sharpe']:5.2f} MDD={mf['mdd_pct']:6.2f}% Turn={mf.get('ann_turnover',0):4.1f}x "
            f"Q24={mf['quake_2024_jf_pct']:+6.2f}% Apr24={mf['apr_2024_pct']:+6.2f}% | "
            f"4y: CAGR={m4['cagr_252_pct']:+6.2f}% MDD={m4['mdd_pct']:6.2f}%"
        )

    print("\n--- 1. Wind Micro-Cap 400 Replica ---")
    elig_replica = tradable & non_st & listed_60
    w_rep = build_equal_top_weights(neg_mv_score, elig_replica, top_k=400, rebal_freq=5)
    record("Wind400_Replica_0bps", w_rep, slip_bps=0.0)
    record("Wind400_Replica_30bps", w_rep, slip_bps=30.0)

    print("\n--- 2. Board Scope Ablation (Top30, Buf100, Weekly, 30bps, F1+Amt>=20M) ---")
    base_f = tradable & non_st & listed_60 & (panels.raw_close >= 2.0) & (amt_med20 >= 2e7)
    main_mask = pd.DataFrame(False, index=cal, columns=codes)
    main_cols = [c for c in codes if c.startswith(("SH60", "SZ00"))]
    main_mask[main_cols] = True
    main_chi_mask = main_mask.copy()
    chi_cols = [c for c in codes if c.startswith("SZ30")]
    main_chi_mask[chi_cols] = True

    record("Board_MainOnly_T30_B100", build_buffer_weights(neg_mv_score, base_f & main_mask, 30, 100, 5), 30.0)
    record("Board_MainChiNext_T30_B100", build_buffer_weights(neg_mv_score, base_f & main_chi_mask, 30, 100, 5), 30.0)
    record("Board_AllSHSZ_T30_B100", build_buffer_weights(neg_mv_score, base_f, 30, 100, 5), 30.0)

    print("\n--- 3. Hard Risk-Filter Ablation (All SH+SZ, Top30, Buf100, Weekly, 30bps) ---")
    f0 = tradable & non_st
    f1a = f0 & listed_60 & (panels.raw_close >= 2.0)
    f1b = f0 & listed_60 & (panels.raw_close >= 3.0)
    f2a = f1a & (amt_med20 >= 2e7)
    f2b = f1a & (amt_med20 >= 3e7)
    f3 = f2a & (~panels.pit_fin_risk)

    for nm, msk in [
        ("Filter_F0_NonST_Tradable", f0),
        ("Filter_F1a_Price>=2_Days>=60", f1a),
        ("Filter_F1b_Price>=3_Days>=60", f1b),
        ("Filter_F2a_F1a_Amt>=20M", f2a),
        ("Filter_F2b_F1a_Amt>=30M", f2b),
        ("Filter_F3_F2a_PITFinSafe", f3),
    ]:
        record(nm, build_buffer_weights(neg_mv_score, msk, 30, 100, 5), 30.0)

    print("\n--- 4. Portfolio Size & Rebalance Frequency Grid (F3 Safe Pool, 30bps) ---")
    for top_k, buf, freq in [
        (20, 70, 5),
        (30, 100, 5),
        (30, 120, 5),
        (30, 100, 10),
        (30, 100, 20),
        (50, 150, 5),
        (50, 150, 10),
        (50, 150, 20),
    ]:
        nm = f"Grid_F3_K{top_k}_B{buf}_R{freq}d"
        record(nm, build_buffer_weights(neg_mv_score, f3, top_k, buf, freq), 30.0)

    out_path = OUT_DIR / "v1_baseline_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved V1 baseline results to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
