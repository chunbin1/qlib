#!/usr/bin/env python3
"""Step 7: Official cb-quant Whole-Share IB 4-Group Stage-3 Ablation Evaluator.

Evaluates Colab A100 18-fold predictions (`g1_base`, `g2_pit_fund`, `g3_opt_iv`, `g4_both`)
strictly via `cb-quant` official `DailyEventRunner` (`lot_mode=1`, `tiered`, `5bp` & `10bp`):
  1. Pure Drop-In 4-Group Ablation (fixed production 50/25/25 ensemble weights, ZERO tuned params)
  2. IS-ONLY (2018-2022) Frozen Ensemble Weight & PIT Quality-Rule Calibration (zero OOS peeking!)
  3. Unbiased 20-Phase Paired Mean + Default Phase-0 across Flagship, Conservative, Long-Only,
     Biweekly (rf=10, b=15), and Ultra Top-5 (k=5, b=5, rf=10).
  4. Explicit 2022 Bear-Market Drawdown & Annual Return comparison.
"""
from __future__ import annotations

import json
import sys
import time
import os
from pathlib import Path

CBQ_SRC = Path(os.environ.get("CBQ_ROOT", str(Path.home() / "code" / "cb-quant"))).expanduser() / "src"
if str(CBQ_SRC) not in sys.path:
    sys.path.insert(0, str(CBQ_SRC))

import numpy as np
import pandas as pd

from cb_quant.strategies.qlib_us_apex import US_APEX_SPEC_BY_KEY, QlibUsApexStrategy
from cb_quant.us_apex_data import load_us_apex_bundle

STAGE3_DIR = Path("~/.qlib/us_opt_roadmap/stage3").expanduser()
COLAB_OUT = STAGE3_DIR / "colab_outputs"
PROC_DIR = STAGE3_DIR / "processed"
EVAL_DIR = STAGE3_DIR / "eval"


def _cs_z_mat(mat: np.ndarray) -> np.ndarray:
    m = np.nanmean(mat, axis=1, keepdims=True)
    s = np.nanstd(mat, axis=1, keepdims=True)
    s = np.where((s == 0) | ~np.isfinite(s), np.nan, s)
    out = (mat - m) / (s + 1e-9)
    return np.where(np.isfinite(out), out, np.nan)


def _cs_rank_pct_mat(mat: np.ndarray) -> np.ndarray:
    return pd.DataFrame(mat).rank(axis=1, pct=True).to_numpy(dtype=np.float64)


def _piv(df: pd.DataFrame, col: str, dates: pd.DatetimeIndex, syms: list[str]) -> np.ndarray:
    return (
        df.pivot(index="date", columns="symbol", values=col)
        .reindex(index=dates, columns=syms)
        .to_numpy(dtype=np.float64)
    )


def _max_dd_on_slice(eq: list[float], dates_ymd: list[str], y0: str, y1: str) -> tuple[float, float]:
    """Return (period_return, max_drawdown_positive) over [y0, y1] inclusive."""
    idx = [i for i, d in enumerate(dates_ymd) if y0 <= d <= y1]
    if len(idx) < 2:
        return 0.0, 0.0
    arr = np.array([eq[i] for i in idx], dtype=np.float64)
    # Include day before y0 as base if available
    base = eq[idx[0] - 1] if idx[0] > 0 else arr[0]
    ret = float(arr[-1] / base - 1.0)
    run_max = np.maximum.accumulate(np.concatenate([[base], arr]))
    dd = 1.0 - np.concatenate([[base], arr]) / np.maximum(run_max, 1e-9)
    return ret, float(np.max(dd))


def eval_score_matrix(
    strat: QlibUsApexStrategy,
    bundle,
    score_mat: np.ndarray,
    spec: dict,
    *,
    start_date: str,
    end_date: str,
    slippage_bps: float,
    deal_price: str = "open",
) -> dict:
    bundle.scores["apex_ens"] = score_mat
    sim = strat.execute_on_bundle(
        bundle,
        spec,
        cash=100_000.0,
        slippage_bps=slippage_bps,
        commission_plan="tiered",
        start_date=start_date,
        end_date=end_date,
        deal_price=deal_price,
        short_drag_ann=0.0085,
        lot_mode=1,
        record_trades=False,
    )
    m = sim["metrics"]
    r22, dd22 = _max_dd_on_slice(sim["equity"], sim["dates"], "20220101", "20221231")
    return {
        "cagr": float(m["cagr"]),
        "total_return": float(m["total_return"]),
        "sharpe": float(m["sharpe"]),
        "max_drawdown": float(m["max_drawdown"]),
        "calmar": float(m["calmar"]),
        "ib_fees": float(sim.get("total_ib_fees", 0.0)),
        "ret_2022": r22,
        "dd_2022": dd22,
        "yearly_returns": sim.get("yearly_returns", {}),
    }


def eval_20_phase(
    strat: QlibUsApexStrategy,
    bundle,
    score_mat: np.ndarray,
    spec: dict,
    *,
    start_date: str,
    end_date: str,
    slippage_bps: float,
) -> dict:
    i0 = bundle.dates.index(start_date)
    cagrs, sharpes, dds, calmars, dd22s = [], [], [], [], []
    for off in range(20):
        s_off = bundle.dates[i0 + off]
        r = eval_score_matrix(
            strat, bundle, score_mat, spec,
            start_date=s_off, end_date=end_date, slippage_bps=slippage_bps,
        )
        cagrs.append(r["cagr"])
        sharpes.append(r["sharpe"])
        dds.append(r["max_drawdown"])
        calmars.append(r["calmar"])
        dd22s.append(r["dd_2022"])
    return {
        "mean_cagr": float(np.mean(cagrs)),
        "mean_sharpe": float(np.mean(sharpes)),
        "mean_max_dd": float(np.mean(dds)),
        "mean_calmar": float(np.mean(calmars)),
        "mean_dd_2022": float(np.mean(dd22s)),
        "p0_cagr": float(cagrs[0]),
        "p0_sharpe": float(sharpes[0]),
        "p0_max_dd": float(dds[0]),
        "p0_calmar": float(calmars[0]),
        "per_phase_sharpe": [round(float(x), 4) for x in sharpes],
        "per_phase_cagr": [round(float(x), 5) for x in cagrs],
    }


def main() -> None:
    t0 = time.time()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    bundle = load_us_apex_bundle()
    dates_b = pd.to_datetime(bundle.dates, format="%Y%m%d")
    syms = bundle.symbols
    end_ymd = bundle.dates[-1]
    print(f"[Eval] Loaded UsApexBundle: {len(bundle.dates)} dates ({bundle.dates[0]}..{end_ymd}), {len(syms)} syms", flush=True)

    preds = pd.read_parquet(COLAB_OUT / "stage3_ablation_preds_wf.parquet")
    preds["date"] = pd.to_datetime(preds["date"])

    # Also load raw PIT quality columns for IS-only Quality-Rule test
    s3_panel = pd.read_parquet(
        PROC_DIR / "stage3_orthogonal_panel.parquet",
        columns=["date", "symbol", "pit_fcf_to_assets", "pit_gross_margin_stability", "pit_roe_ttm", "opt_beta_skew_60"],
    )
    s3_panel["date"] = pd.to_datetime(s3_panel["date"])
    s3_panel = s3_panel[s3_panel["date"] >= dates_b[0]]

    orig_apex = bundle.scores["apex_ens"].copy()
    # CRITICAL: bundle.scores["zero_ml_rule"] stores raw rank sum (std ~0.60); apex_ens uses cs-zscored zero_ml_rule_z!
    z_rule_base = _cs_z_mat(bundle.scores["zero_ml_rule"].copy())
    valid_base = np.isfinite(orig_apex)

    # Build standardized prediction matrices for all 4 Colab groups
    group_mats: dict[str, dict[str, np.ndarray]] = {}
    for g in ("g1_base", "g2_pit_fund", "g3_opt_iv", "g4_both"):
        z_lgb = _cs_z_mat(_piv(preds, f"{g}_lgb", dates_b, syms))
        z_cat = _cs_z_mat(_piv(preds, f"{g}_cat", dates_b, syms))
        z_mg5 = _cs_z_mat(_piv(preds, f"{g}_mg5", dates_b, syms))
        z_trees = 0.5 * (z_lgb + z_cat)
        # Drop-in exact 50/25/25 ensemble matching production us_apex
        ens_50_25_25 = np.where(valid_base, 0.50 * z_rule_base + 0.25 * z_mg5 + 0.25 * z_trees, np.nan)
        ens_pure_ml = np.where(valid_base, 0.50 * z_mg5 + 0.50 * z_trees, np.nan)
        ens_35_35_30 = np.where(valid_base, 0.35 * z_rule_base + 0.35 * z_mg5 + 0.30 * z_trees, np.nan)
        ens_25_375 = np.where(valid_base, 0.25 * z_rule_base + 0.375 * z_mg5 + 0.375 * z_trees, np.nan)
        group_mats[g] = {
            "lgb": np.where(valid_base, z_lgb, np.nan),
            "cat": np.where(valid_base, z_cat, np.nan),
            "mg5": np.where(valid_base, z_mg5, np.nan),
            "trees": np.where(valid_base, z_trees, np.nan),
            "ens_50_25_25": ens_50_25_25,
            "ens_35_35_30": ens_35_35_30,
            "ens_25_375": ens_25_375,
            "ens_pure_ml": ens_pure_ml,
        }

    # Build split-invariant PIT Quality composite rank (pure accounting, zero price/OOS info)
    rk_fcf = _cs_rank_pct_mat(_piv(s3_panel, "pit_fcf_to_assets", dates_b, syms))
    rk_gms = _cs_rank_pct_mat(_piv(s3_panel, "pit_gross_margin_stability", dates_b, syms))
    rk_roe = _cs_rank_pct_mat(_piv(s3_panel, "pit_roe_ttm", dates_b, syms))
    rk_qual = np.nanmean(np.stack([rk_fcf, rk_gms, rk_roe], axis=0), axis=0)
    z_qual = _cs_z_mat(np.where(valid_base, rk_qual, np.nan))
    z_qual = np.where(np.isfinite(z_qual), z_qual, 0.0)

    strat = QlibUsApexStrategy()
    flagship_spec = dict(US_APEX_SPEC_BY_KEY["us_apex_flagship"])
    cons_spec = dict(US_APEX_SPEC_BY_KEY["us_apex_conservative"])
    long_spec = dict(US_APEX_SPEC_BY_KEY["us_apex_long_only"])
    biweek_spec = dict(US_APEX_SPEC_BY_KEY["us_apex_flagship_biweekly"])
    ultra5_spec = dict(flagship_spec)
    ultra5_spec.update({"k_long": 5, "buffer": 5, "rebal_freq": 10})

    # =========================================================================
    # PART 1: STRICT IS-ONLY (2018-2022) BLEND / QUALITY WEIGHT CALIBRATION
    # =========================================================================
    print("\n================ PART 1: IS-ONLY (2018-2022) BLEND SELECTION (ZERO OOS PEEKING) ================")
    is_grid_results = []
    best_is_key = None
    best_is_score = -1e9
    cand_blend_defs = [
        ("50_25_25_q0.00", "ens_50_25_25", 0.00),
        ("35_35_30_q0.00", "ens_35_35_30", 0.00),
        ("25_375_375_q0.00", "ens_25_375", 0.00),
        ("pure_ml_q0.00", "ens_pure_ml", 0.00),
        ("50_25_25_q0.15", "ens_50_25_25", 0.15),
        ("35_35_30_q0.15", "ens_35_35_30", 0.15),
    ]
    for bname, bkey, wq in cand_blend_defs:
        mat = _cs_z_mat(group_mats["g4_both"][bkey] + wq * z_qual)
        mat = np.where(valid_base, mat, np.nan)
        r_is_10 = eval_20_phase(strat, bundle, mat, flagship_spec, start_date="20180102", end_date="20221230", slippage_bps=10.0)
        # Select strictly by IS 10bp (2x slippage) 20-phase mean Sharpe + Calmar composite
        obj = r_is_10["mean_sharpe"] + 0.5 * r_is_10["mean_calmar"]
        is_grid_results.append({"blend": bname, "base_key": bkey, "w_qual": wq, "is_10bp_20p": r_is_10, "is_obj": round(obj, 4)})
        print(
            f"  IS-20p (10bp) g4_both[{bname:<17}]: CAGR={r_is_10['mean_cagr']*100:+6.2f}% "
            f"Sh={r_is_10['mean_sharpe']:+.3f} MaxDD={-r_is_10['mean_max_dd']*100:+6.2f}% "
            f"Cal={r_is_10['mean_calmar']:.3f} DD22={-r_is_10['mean_dd_2022']*100:+6.2f}% | obj={obj:.4f}"
        )
        if obj > best_is_score:
            best_is_score = obj
            best_is_key = (bname, bkey, wq)

    assert best_is_key is not None
    print(f"--> FROZEN IS-OPTIMAL BLEND (from 2018-2022 10bp 20-phase ONLY): {best_is_key}", flush=True)

    # =========================================================================
    # PART 2: CORE 4-GROUP ABLATION (EXACT 50/25/25 DROP-IN + FROZEN IS BLEND)
    # =========================================================================
    windows = [
        ("IS_2018_2022", "20180102", "20221230"),
        ("OOS_2023_2026", "20230103", end_ymd),
        ("POST_2025_2026", "20250102", end_ymd),
        ("FULL_9Y_2018_2026", "20180102", end_ymd),
    ]

    eval_candidates = [
        ("0_Prod_Base81", orig_apex),
        ("1_G1_Base81_5s", group_mats["g1_base"]["ens_50_25_25"]),
        ("2_G2_PIT_Fund", group_mats["g2_pit_fund"]["ens_50_25_25"]),
        ("3_G3_Opt_IV", group_mats["g3_opt_iv"]["ens_50_25_25"]),
        ("4_G4_Both_26", group_mats["g4_both"]["ens_50_25_25"]),
        # Pure ML comparison (zero rule dilution -> clearest signal ablation!)
        ("1M_G1_PureML", group_mats["g1_base"]["ens_pure_ml"]),
        ("2M_G2_PureML_Fund", group_mats["g2_pit_fund"]["ens_pure_ml"]),
        ("3M_G3_PureML_OptIV", group_mats["g3_opt_iv"]["ens_pure_ml"]),
        ("4M_G4_PureML_Both", group_mats["g4_both"]["ens_pure_ml"]),
        # Frozen IS-optimal blend applied identically to G4_Both and G2_Fund
        (
            f"5_G4_FrozenIS({best_is_key[0]})",
            np.where(valid_base, _cs_z_mat(group_mats["g4_both"][best_is_key[1]] + best_is_key[2] * z_qual), np.nan),
        ),
        (
            f"6_G2_FrozenIS({best_is_key[0]})",
            np.where(valid_base, _cs_z_mat(group_mats["g2_pit_fund"][best_is_key[1]] + best_is_key[2] * z_qual), np.nan),
        ),
    ]

    p0_rows = []
    for wname, s_d, e_d in windows:
        print(f"\n================ PHASE-0 FLAGSHIP WHOLE-SHARE IB: {wname} ({s_d}..{e_d}) ================")
        print(
            f"{'Candidate':<30} | {'Slip':>4} | {'CAGR':>7} | {'Sh':>6} | {'MaxDD':>7} | {'Cal':>5} | {'2022R':>7} | {'2022DD':>7} | {'Fees':>7}"
        )
        print("-" * 108)
        for cname, mat in eval_candidates:
            for slip in (5.0, 10.0):
                r = eval_score_matrix(strat, bundle, mat, flagship_spec, start_date=s_d, end_date=e_d, slippage_bps=slip)
                print(
                    f"{cname:<30} | {slip:2.0f}bp | {r['cagr']*100:+6.2f}% | {r['sharpe']:+6.3f} | "
                    f"{-r['max_drawdown']*100:+6.2f}% | {r['calmar']:5.2f} | {r['ret_2022']*100:+6.1f}% | "
                    f"{-r['dd_2022']*100:+6.1f}% | ${r['ib_fees']:>6,.0f}"
                )
                p0_rows.append({"preset": "us_apex_flagship", "window": wname, "candidate": cname, "slippage_bps": slip, **r})

    # =========================================================================
    # PART 3: UNBIASED 20-PHASE PAIRED AUDIT (FLAGSHIP, CONSERVATIVE, LONG_ONLY, BIWEEKLY, ULTRA5)
    # =========================================================================
    phase20_rows = []
    core_cands = [
        ("0_Prod_Base81", orig_apex),
        ("1_G1_Base81_5s", group_mats["g1_base"]["ens_50_25_25"]),
        ("2_G2_PIT_Fund", group_mats["g2_pit_fund"]["ens_50_25_25"]),
        ("3_G3_Opt_IV", group_mats["g3_opt_iv"]["ens_50_25_25"]),
        ("4_G4_Both_26", group_mats["g4_both"]["ens_50_25_25"]),
        ("4M_G4_PureML_Both", group_mats["g4_both"]["ens_pure_ml"]),
        ("1M_G1_PureML", group_mats["g1_base"]["ens_pure_ml"]),
        (
            f"5_G4_FrozenIS({best_is_key[0]})",
            np.where(valid_base, _cs_z_mat(group_mats["g4_both"][best_is_key[1]] + best_is_key[2] * z_qual), np.nan),
        ),
    ]

    presets_20p = [
        ("us_apex_flagship", flagship_spec),
        ("us_apex_flagship_biweekly", biweek_spec),
        ("us_apex_conservative", cons_spec),
        ("us_apex_long_only", long_spec),
        ("ultra_top5_rf10_b5", ultra5_spec),
    ]

    for pkey, pspec in presets_20p:
        print(f"\n================ UNBIASED 20-PHASE PAIRED AUDIT: {pkey} ================")
        for wname, s_d, e_d in [("IS_2018_2022", "20180102", "20221230"), ("OOS_2023_2026", "20230103", end_ymd), ("FULL_9Y_2018_2026", "20180102", end_ymd)]:
            for slip in (5.0, 10.0):
                base_sh = None
                for cname, mat in core_cands:
                    r20 = eval_20_phase(strat, bundle, mat, pspec, start_date=s_d, end_date=e_d, slippage_bps=slip)
                    if cname == "1_G1_Base81_5s":
                        base_sh = np.array(r20["per_phase_sharpe"])
                    win_str = ""
                    if base_sh is not None and cname != "1_G1_Base81_5s":
                        cur_sh = np.array(r20["per_phase_sharpe"])
                        dsh = float(np.mean(cur_sh - base_sh))
                        wins = int(np.sum(cur_sh > base_sh))
                        win_str = f" | vs_G1 dSh={dsh:+.3f} (win {wins}/20)"
                        r20["d_sharpe_vs_g1"] = round(dsh, 4)
                        r20["wins_vs_g1_of_20"] = wins
                    print(
                        f"  {wname:<17} | {slip:2.0f}bp | {cname:<30} | "
                        f"20p: {r20['mean_cagr']*100:+6.2f}% / Sh {r20['mean_sharpe']:+.3f} / "
                        f"DD {-r20['mean_max_dd']*100:+6.2f}% / Cal {r20['mean_calmar']:.2f} / DD22 {-r20['mean_dd_2022']*100:+5.1f}%"
                        f"{win_str}"
                    )
                    phase20_rows.append({"preset": pkey, "window": wname, "candidate": cname, "slippage_bps": slip, **r20})

    bundle.scores["apex_ens"] = orig_apex

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "end_ymd": end_ymd,
        "frozen_is_blend": {"name": best_is_key[0], "base_key": best_is_key[1], "w_qual": best_is_key[2]},
        "is_blend_grid": is_grid_results,
        "phase0_flagship": p0_rows,
        "phase20_all_presets": phase20_rows,
    }
    out_json = EVAL_DIR / "stage3_cbq_ablation_eval.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Stage 3 Eval DONE] in {time.time()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
