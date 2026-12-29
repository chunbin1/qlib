"""US Apex Step 5: Daily / As-Of Production Recommender (Regime, Vol-Scale, Top-15 Longs, Hedge & Cash)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

_QLIB_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_QLIB_REPO_ROOT) not in sys.path:
    sys.path.append(str(_QLIB_REPO_ROOT))

CACHE_DIR = Path(os.environ.get("CBQ_US_APEX_CACHE_DIR", "~/.qlib/us_apex_cache")).expanduser()
OUT_DIR = Path(__file__).resolve().parent
RULE_COLS: tuple[str, ...] = ("m5_amihud_20d_fill", "idio_mom_120d", "fip_cont_60d", "anal_fb_60d", "fb_sent_20d")


def main() -> None:
    parser = argparse.ArgumentParser(description="US Apex As-Of Portfolio Recommender")
    parser.add_argument("--as-of", default=None, help="Signal date YYYY-MM-DD (default: latest available)")
    parser.add_argument("--k", type=int, default=15, help="Number of long positions")
    parser.add_argument("--target-vol", type=float, default=0.22, help="Annualized target vol")
    parser.add_argument("--json-out", type=Path, default=OUT_DIR / "latest_recommendation.json")
    parser.add_argument(
        "--allow-missing-master-gate",
        action="store_true",
        help="Explicitly permit degraded trees+rule fallback when pred_master_gate.parquet is missing",
    )
    args = parser.parse_args()

    degraded_reasons: list[str] = []
    trees = pd.read_parquet(CACHE_DIR / "pred_monotone_trees.parquet")
    mg_path = CACHE_DIR / "pred_master_gate.parquet"
    has_mg = mg_path.is_file()
    if not has_mg and not args.allow_missing_master_gate:
        raise FileNotFoundError(
            f"Missing required MASTER-Gate predictions: {mg_path} "
            "(pass --allow-missing-master-gate to explicitly opt into degraded trees+rule mode)"
        )
    if has_mg:
        mg = pd.read_parquet(mg_path)
        if mg.empty or "pred_master_gate" not in mg.columns:
            raise RuntimeError(f"Corrupt or empty MASTER-Gate prediction table: {mg_path}")
        df = trees.merge(mg[["date", "symbol", "pred_master_gate"]], on=["date", "symbol"], how="left")
    else:
        print(
            f"[WARN][DEGRADED] {mg_path} missing; running explicit degraded trees+rule fallback (--allow-missing-master-gate)",
            file=sys.stderr,
            flush=True,
        )
        degraded_reasons.append("missing_pred_master_gate")
        df = trees.copy()
        df["pred_master_gate"] = np.nan

    dates = np.sort(df["date"].unique())
    as_of = pd.Timestamp(args.as_of) if args.as_of else pd.Timestamp(dates[-1])
    if as_of not in set(dates):
        prior = dates[dates <= as_of]
        if len(prior) == 0:
            raise SystemExit(f"No signal data on or before {as_of.strftime('%Y-%m-%d')}")
        as_of = pd.Timestamp(prior[-1])

    day_df = df[df["date"] == as_of].copy()
    req_pred_cols = ["pred_lgb_mono", "pred_cat_mono"] + (["pred_master_gate"] if has_mg else [])
    for col in req_pred_cols:
        if col not in day_df.columns or pd.to_numeric(day_df[col], errors="coerce").notna().sum() == 0:
            raise RuntimeError(
                f"Required prediction column {col!r} has 0 valid values on as_of={as_of.strftime('%Y-%m-%d')} (fail-closed)"
            )
    for col in ["pred_lgb_mono", "pred_cat_mono", "pred_master_gate"]:
        m = day_df[col].mean()
        s = day_df[col].std()
        day_df[f"{col}_z"] = ((day_df[col] - m) / (s + 1e-9)).fillna(0.0) if (pd.notna(s) and s > 1e-9) else 0.0

    trees_mono = 0.5 * (day_df["pred_lgb_mono_z"] + day_df["pred_cat_mono_z"])
    if has_mg:
        day_df["apex_score"] = 0.25 * day_df["pred_master_gate_z"] + 0.25 * trees_mono
    else:
        day_df["apex_score"] = 0.50 * trees_mono

    # Merge interpretable features + zero_ml_rule anchor
    panel = pd.read_parquet(
        CACHE_DIR / "us_apex_panel.parquet",
        columns=["date", "symbol", "close", "beta_spy_60", "fip_cont_60d", "idio_mom_120d", "fb_sent_20d", "fb_sent_accel", "earn_pead_score", "m5_amihud_20d_fill", "anal_fb_60d"],
    )
    day_panel = panel[panel["date"] == as_of].copy()
    if day_panel.empty:
        raise RuntimeError(f"us_apex_panel.parquet has 0 rows on as_of={as_of.strftime('%Y-%m-%d')} (fail-closed)")
    missing_rule_cols = [
        c for c in RULE_COLS if c not in day_panel.columns or pd.to_numeric(day_panel[c], errors="coerce").notna().sum() == 0
    ]
    if missing_rule_cols:
        raise RuntimeError(
            f"us_apex_panel.parquet has all-NaN or missing zero_ml_rule columns on {as_of.strftime('%Y-%m-%d')}: {missing_rule_cols}"
        )
    for c in RULE_COLS:
        day_panel[f"rk_{c}"] = day_panel[c].rank(pct=True).fillna(0.5)
    day_panel["zero_ml_rule"] = (
        (1.0 - day_panel["rk_m5_amihud_20d_fill"]) + day_panel["rk_idio_mom_120d"] + day_panel["rk_fip_cont_60d"]
        + 0.5 * day_panel["rk_anal_fb_60d"] + 0.5 * day_panel["rk_fb_sent_20d"]
    )
    day_df = day_df.merge(day_panel, on=["date", "symbol"], how="left")
    rz_m, rz_s = day_df["zero_ml_rule"].mean(), day_df["zero_ml_rule"].std()
    z_rule = ((day_df["zero_ml_rule"] - rz_m) / (rz_s + 1e-9)).fillna(0.0) if rz_s > 1e-9 else 0.0
    day_df["apex_score"] = 0.50 * z_rule + day_df["apex_score"]
    top_df = day_df.nlargest(args.k, "apex_score").copy().reset_index(drop=True)

    # Regime & Vol-Scale (strictly causal: never peek beyond as_of!)
    ms = pd.read_parquet(CACHE_DIR / "market_state.parquet").sort_index()
    ms_causal = ms.loc[:as_of]
    if ms_causal.empty:
        raise ValueError(f"market_state.parquet has no causal rows <= as_of={as_of}")
    r_ms = ms_causal.iloc[-1]
    if r_ms["spy_above_sma200"] > 0.0 or (r_ms["spy_sma50_200"] > -0.03 and r_ms["spy_mom_20d"] > 0.02):
        regime, L_base, S_mult = "RiskOn", 1.35, 0.35
    elif r_ms["spy_above_sma200"] < -0.02 and r_ms["spy_sma50_200"] < 0.0 and r_ms["spx_breadth_200"] < 0.45:
        regime, L_base, S_mult = "RiskOff", 0.40, 0.65
    else:
        regime, L_base, S_mult = "Caution", 0.70, 0.55

    # Estimate 15d basket vol excluding t and t-1 (whose fwd_open_1 uses open[t+1])
    prior_dates = dates[dates <= as_of]
    rv_dates = prior_dates[:-2][-15:] if len(prior_dates) > 2 else prior_dates[:0]
    sub_ret = df[(df["date"].isin(rv_dates)) & (df["symbol"].isin(top_df["symbol"]))].pivot(
        index="date", columns="symbol", values="fwd_open_1"
    ).mean(axis=1).dropna()
    rv_15 = float(sub_ret.std() * np.sqrt(252.0)) if len(sub_ret) >= 5 else args.target_vol
    v_scale = float(np.clip(args.target_vol / max(rv_15, 0.10), 0.40, 1.40))
    L_target = min(1.45, L_base * v_scale)

    # DV-cap12% weights & Beta-matched short hedge
    dv_raw = np.sqrt(np.clip(np.exp(top_df["raw_log_dv_20d"].to_numpy()), 1e6, 1e12))
    wl = dv_raw / dv_raw.sum() * L_target
    for _ in range(5):
        wl = np.minimum(wl, 0.12)
        wl = wl / wl.sum() * L_target
    wl = np.minimum(wl, 0.12)
    top_df["weight_dv12"] = wl
    top_df["weight_ew"] = L_target / len(top_df)

    actual_L = float(wl.sum())
    beta_L = float(np.clip(np.sum((wl / max(actual_L, 1e-9)) * top_df["beta_spy_60"].fillna(1.0).to_numpy()), 0.80, 1.80))
    S_target = min(1.25, S_mult * beta_L * v_scale)
    cash_w = max(0.0, 1.0 - actual_L)
    gld_w = 0.30 * cash_w if (cash_w > 0 and r_ms["gld_mom_60d"] > 0) else 0.0
    bil_w = cash_w - gld_w

    print(f"=== US APEX 每日调仓建议 (信号日: {as_of.strftime('%Y-%m-%d')}, 次日开盘执行) ===")
    print(f"市场状态: {regime} | SPY距200日线: {r_ms['spy_above_sma200']*100:+.2f}% | SPX宽度200: {r_ms['spx_breadth_200']*100:.1f}%")
    print(f"15日篮子实现波动: {rv_15*100:.1f}% -> Vol缩放: {v_scale:.2f}x")
    print(f"目标仓位: 多头股票={actual_L*100:.1f}% | 空头IWM对冲={S_target*100:.1f}% | 净敞口={(actual_L-S_target)*100:+.1f}% | BIL={bil_w*100:.1f}% | GLD={gld_w*100:.1f}%\n")
    print(f"{'Rank':<4} {'Symbol':<7} {'Close':>8} {'DV12%':>7} {'EW%':>7} {'ApexZ':>7} {'FIP60':>7} {'Idio120':>8} {'FinBERT20':>9} {'PEAD':>7}")
    print("-" * 82)
    for idx, r in top_df.iterrows():
        print(
            f"{idx+1:<4} {r['symbol']:<7} {r['close']:8.2f} {r['weight_dv12']*100:6.2f}% {r['weight_ew']*100:6.2f}% "
            f"{r['apex_score']:+7.2f} {r['fip_cont_60d']:+7.2f} {r['idio_mom_120d']:+8.2f} {r['fb_sent_20d']:+9.2f} {r['earn_pead_score']:+7.2f}"
        )

    payload = {
        "as_of": as_of.strftime("%Y-%m-%d"),
        "regime": regime,
        "vol_scale": round(v_scale, 4),
        "long_gross": round(actual_L, 4),
        "short_iwm": round(S_target, 4),
        "bil_weight": round(bil_w, 4),
        "gld_weight": round(gld_w, 4),
        "positions": [
            {
                "symbol": r["symbol"],
                "close": round(float(r["close"]), 2),
                "weight_dv12": round(float(r["weight_dv12"]), 4),
                "weight_ew": round(float(r["weight_ew"]), 4),
                "apex_score": round(float(r["apex_score"]), 4),
                "fb_sent_20d": round(float(r["fb_sent_20d"]), 4),
            }
            for _, r in top_df.iterrows()
        ],
    }
    # Check upstream micro_5m staleness marker and surface degraded flag when stale
    m5_fresh_p = CACHE_DIR / "micro_5m_freshness.json"
    if m5_fresh_p.is_file():
        try:
            m5_doc = json.loads(m5_fresh_p.read_text(encoding="utf-8"))
            if isinstance(m5_doc, dict) and bool(m5_doc.get("degraded")):
                degraded_reasons.append(str(m5_doc.get("reason") or "stale_micro_5m"))
        except (OSError, ValueError) as exc:
            print(f"[WARN] Failed reading {m5_fresh_p}: {exc}", file=sys.stderr, flush=True)
            degraded_reasons.append("corrupt_micro_5m_freshness_meta")
    payload["degraded"] = bool(degraded_reasons)
    payload["degraded_reasons"] = degraded_reasons

    from cn_data_hub import io as hub_io

    hub_io.save_json_atomic(args.json_out, payload, indent=2)
    print(f"\n[已保存] {args.json_out}")


if __name__ == "__main__":
    main()
