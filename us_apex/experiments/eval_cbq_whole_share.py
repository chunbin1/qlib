"""Mac 本地只读：使用 cb-quant 官方整股 IB 引擎终审对比实验 A 与实验 B 全部候选方案。

严禁修改 cb-quant 源码或 ~/.qlib/us_apex_cache。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cb_quant.strategies.qlib_us_apex import US_APEX_SPEC_BY_KEY, QlibUsApexStrategy
from cb_quant.us_apex_data import load_us_apex_bundle

EXP_B_PARQUET = Path("~/.qlib/us_apex_exp/exp_b/preds_exp_b.parquet").expanduser()


def _cs_z(df: pd.DataFrame, col: str) -> pd.Series:
    m = df.groupby("date")[col].transform("mean")
    s = df.groupby("date")[col].transform("std").replace(0, np.nan)
    return ((df[col] - m) / (s + 1e-9)).fillna(0.0).astype(np.float64)


def main() -> None:
    bundle = load_us_apex_bundle()
    dates_dt = pd.to_datetime(bundle.dates, format="%Y%m%d")
    syms = bundle.symbols

    preds = pd.read_parquet(EXP_B_PARQUET)
    preds["date"] = pd.to_datetime(preds["date"])
    for col in [
        "zero_ml_rule",
        "pred_lgb_mono",
        "pred_cat_mono",
        "pred_master_gate",
        "pred_master_h40_5s",
        "b0_lgb",
        "b0_cat",
        "b0_mg_5s",
        "b1_lgb",
        "b1_cat",
        "b1_mg_5s",
    ]:
        preds[f"{col}_z"] = _cs_z(preds, col)

    trees_h40 = 0.5 * (preds["pred_lgb_mono_z"] + preds["pred_cat_mono_z"])
    preds["sig_A1_5seed"] = 0.50 * preds["zero_ml_rule_z"] + 0.25 * preds["pred_master_h40_5s_z"] + 0.25 * trees_h40
    preds["sig_B0_Decomp_FB"] = 0.50 * preds["zero_ml_rule_z"] + 0.25 * preds["b0_mg_5s_z"] + 0.125 * (preds["b0_lgb_z"] + preds["b0_cat_z"])
    preds["sig_B1_Decomp_Qwen"] = 0.50 * preds["zero_ml_rule_z"] + 0.25 * preds["b1_mg_5s_z"] + 0.125 * (preds["b1_lgb_z"] + preds["b1_cat_z"])
    preds["sig_Ens_A1_B1"] = 0.70 * preds["sig_A1_5seed"] + 0.30 * preds["sig_B1_Decomp_Qwen"]

    sig_mats = {
        "Base": bundle.scores["apex_ens"],
        "A1_5seed": preds.pivot(index="date", columns="symbol", values="sig_A1_5seed").reindex(index=dates_dt, columns=syms).to_numpy(dtype=np.float64),
        "B0_Decomp_FB": preds.pivot(index="date", columns="symbol", values="sig_B0_Decomp_FB").reindex(index=dates_dt, columns=syms).to_numpy(dtype=np.float64),
        "B1_Decomp_Qwen": preds.pivot(index="date", columns="symbol", values="sig_B1_Decomp_Qwen").reindex(index=dates_dt, columns=syms).to_numpy(dtype=np.float64),
        "Ens_A1_B1": preds.pivot(index="date", columns="symbol", values="sig_Ens_A1_B1").reindex(index=dates_dt, columns=syms).to_numpy(dtype=np.float64),
    }

    strat = QlibUsApexStrategy()
    orig_apex = bundle.scores["apex_ens"]

    configs = [
        # Flagship Adaptive (IWM, tv22%)
        ("Flagship_Base      (20,10)", "Base", "us_apex_flagship", 20, 10),
        ("Flagship_A1_5seed  (20,10)", "A1_5seed", "us_apex_flagship", 20, 10),
        ("Flagship_A1_5seed  (10,15)", "A1_5seed", "us_apex_flagship", 10, 15),
        ("Flagship_B0_DecFB  (20,10)", "B0_Decomp_FB", "us_apex_flagship", 20, 10),
        ("Flagship_B0_DecFB  (10,15)", "B0_Decomp_FB", "us_apex_flagship", 10, 15),
        ("Flagship_B1_DecQw  (20,10)", "B1_Decomp_Qwen", "us_apex_flagship", 20, 10),
        ("Flagship_B1_DecQw  (10,15)", "B1_Decomp_Qwen", "us_apex_flagship", 10, 15),
        ("Flagship_Ens_A1B1  (10,15)", "Ens_A1_B1", "us_apex_flagship", 10, 15),
        # Long-Only (DV12%)
        ("LongOnly_Base      (20,10)", "Base", "us_apex_long_only", 20, 10),
        ("LongOnly_A1_5seed  (10,15)", "A1_5seed", "us_apex_long_only", 10, 15),
        ("LongOnly_B1_DecQw  (10,15)", "B1_Decomp_Qwen", "us_apex_long_only", 10, 15),
        ("LongOnly_Ens_A1B1  (10,15)", "Ens_A1_B1", "us_apex_long_only", 10, 15),
        # Conservative (QQQ+IWM, tv16%)
        ("Conserv_Base       (20,10)", "Base", "us_apex_conservative", 20, 10),
        ("Conserv_A1_5seed   (10,15)", "A1_5seed", "us_apex_conservative", 10, 15),
        ("Conserv_B1_DecQw   (10,15)", "B1_Decomp_Qwen", "us_apex_conservative", 10, 15),
        ("Conserv_Ens_A1B1   (10,15)", "Ens_A1_B1", "us_apex_conservative", 10, 15),
    ]

    for window_label, s_date in [
        ("9Y FULL (2018-01 ~ 2026-12-11)", bundle.dates[0]),
        ("POST-CUTOFF OOS (2025-01 ~ 2026-12-11)", "20250101"),
    ]:
        print(f"\n================ CB-QUANT WHOLE-SHARE IB ENGINE: {window_label} ================")
        print(
            f"{'Config':<28} | {'CAGR':>7} | {'Total':>8} | {'Sharpe':>6} | {'MaxDD':>7} | {'Calmar':>6} | {'IB_Fees':>9} | {'2022':>7} | {'2025':>7} | {'2026':>7}"
        )
        print("-" * 116)
        for label, sname, preset_key, rf, buf in configs:
            bundle.scores["apex_ens"] = sig_mats[sname]
            spec = dict(US_APEX_SPEC_BY_KEY[preset_key])
            spec["rebal_freq"] = rf
            spec["buffer"] = buf
            sim = strat.execute_on_bundle(
                bundle,
                spec,
                cash=100000.0,
                slippage_bps=5.0,
                commission_plan="tiered",
                start_date=s_date,
                end_date=bundle.dates[-1],
                deal_price="open",
                short_drag_ann=0.0085,
                lot_mode=1,
                record_trades=False,
            )
            m = sim["metrics"]
            yr = sim.get("yearly_returns", {})
            cal = float(m.get("calmar", 0.0))
            fees = float(sim.get("total_ib_fees", 0.0))
            print(
                f"{label:<28} | {m['cagr']*100:+6.2f}% | {m['total_return']*100:+7.1f}% | "
                f"{m['sharpe']:+6.2f} | {-m['max_drawdown']*100:+6.2f}% | {cal:6.2f} | "
                f"${fees:>8,.0f} | {yr.get('2022',0)*100:+6.1f}% | {yr.get('2025',0)*100:+6.1f}% | {yr.get('2026',0)*100:+6.1f}%"
            )
    bundle.scores["apex_ens"] = orig_apex


if __name__ == "__main__":
    main()
