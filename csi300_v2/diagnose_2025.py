"""Diagnostic script explaining why CSI 300 v1 strategies suffered -6.7% ~ -11.2% excess drawdown in 2025.

Decomposes 2025 (and 2025H1 vs 2025H2) performance of v1 rolling Transformer, LightGBM,
ZScore 70/30, and Rank 50/50 across:
  1. Benchmark mismatch (Cap-weighted SH000300 vs Equal-weighted CSI 300)
  2. Size tilt (log_circ_mv), Momentum/Reversal tilt (5d/20d/60d), Volatility & Turnover tilt
  3. Value/Quality tilt (EP, BP, ROE)
  4. Industry active weights & attribution vs cap-weighted CSI 300
  5. Rank IC vs Top-quintile nonlinearity (why Rank IC stayed +0.026 while Top50/Top20 bled)
  6. Rolling Transformer vs LightGBM divergence in 2025H1 & 2025H2

Usage:
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 ~/code/qlib/.venv/bin/python \
        ~/code/qlib/csi300_v2/diagnose_2025.py
"""
from __future__ import annotations

import glob
import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

MODELS_DIR = Path("~/.qlib/models/rolling_2020_2026").expanduser()
PANELS_DIR = Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache/panels").expanduser()
YJBB_DIR = Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache/yjbb").expanduser()
QLIB_DIR = Path("~/.qlib/qlib_data/cn_data_csi300").expanduser()
OUT_JSON = Path("~/.qlib/csi300_v2_cache/diagnose_2025.json").expanduser()


def code_to_qlib(code: str) -> str:
    c = str(code).strip().zfill(6)
    if c.startswith(("6", "9")):
        return f"SH{c}"
    if c.startswith(("0", "2", "3")):
        return f"SZ{c}"
    return f"BJ{c}"


def load_industry_map() -> dict[str, str]:
    files = sorted(glob.glob(str(YJBB_DIR / "*.parquet")))
    ind_map: dict[str, str] = {}
    for fp in files:
        df = pd.read_parquet(fp, columns=["股票代码", "所处行业"])
        df = df.dropna(subset=["股票代码", "所处行业"])
        for c, ind in zip(df["股票代码"].astype(str), df["所处行业"].astype(str)):
            if ind and ind != "None":
                ind_map[code_to_qlib(c)] = ind
    return ind_map


def cs_zscore(s: pd.Series) -> pd.Series:
    def _z(x: pd.Series) -> pd.Series:
        std = x.std()
        if pd.isna(std) or std == 0:
            return x * 0.0
        return ((x - x.mean()) / std).clip(-3.0, 3.0)

    return s.groupby(level=0, group_keys=False).apply(_z)


def cs_rank(s: pd.Series) -> pd.Series:
    return s.groupby(level=0, group_keys=False).rank(pct=True)


def cs_ols_neutralize(y: pd.Series, log_mv: pd.Series, industry: pd.Series) -> pd.Series:
    """Per-date OLS neutralization of y on log_mv + industry dummies."""
    df = pd.DataFrame({"y": y, "lmv": log_mv, "ind": industry.fillna("OTHER")})
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for _dt, grp in df.groupby(level=0):
        valid = grp.dropna(subset=["y", "lmv"])
        if len(valid) < 20:
            continue
        dummies = pd.get_dummies(valid["ind"], drop_first=True, dtype=float)
        X = np.column_stack([np.ones(len(valid)), valid["lmv"].to_numpy(), dummies.to_numpy()])
        yv = valid["y"].to_numpy()
        beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
        resid = yv - X @ beta
        out.loc[valid.index] = resid
    return out


def load_benchmark_returns() -> pd.DataFrame:
    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D

    qlib.init(provider_uri=str(QLIB_DIR), region=REG_CN, kernels=1)
    bench = D.features(["SH000300"], ["$close"], start_time="2019-12-01", end_time="2026-12-01")
    close = bench["$close"].droplevel(0).sort_index()
    # T+1 close -> T+2 close matches Qlib Ref($close, -2) / Ref($close, -1) - 1
    ret_1d_fwd = close.shift(-2) / close.shift(-1) - 1.0
    ret_5d_fwd = close.shift(-6) / close.shift(-1) - 1.0
    return pd.DataFrame({"bench_1d_fwd": ret_1d_fwd, "bench_5d_fwd": ret_5d_fwd})


def main() -> None:
    print("=== CSI 300 V1 2025 Drawdown Diagnostic ===")
    p_tr = pd.read_pickle(MODELS_DIR / "pred_transformer.pkl")["score"].rename("tr")
    p_lg = pd.read_pickle(MODELS_DIR / "pred_lightgbm.pkl")["score"].rename("lgb")
    df = pd.concat([p_tr, p_lg], axis=1).sort_index()
    df["z70"] = 0.7 * cs_zscore(df["tr"]) + 0.3 * cs_zscore(df["lgb"])
    df["r50"] = 0.5 * cs_rank(df["tr"]) + 0.5 * cs_rank(df["lgb"])

    # Restrict to 2023-2026 for comparison with v1 OOS (and focus on 2025)
    df = df.loc[df.index.get_level_values(0) >= "2023-01-01"].copy()
    all_stocks = sorted(df.index.get_level_values(1).unique().tolist())

    def load_panel_aligned(name: str, compute_fn=None) -> pd.Series:
        p = pd.read_parquet(PANELS_DIR / f"{name}.parquet")
        cols = [c for c in all_stocks if c in p.columns]
        p = p[cols].loc["2022-06-01":"2026-12-10"]
        if compute_fn is not None:
            p = compute_fn(p)
        s = p.stack()
        s.index.names = ["datetime", "instrument"]
        return s.reindex(df.index)

    adj_close_panel = pd.read_parquet(PANELS_DIR / "adj_close.parquet")
    cols = [c for c in all_stocks if c in adj_close_panel.columns]
    ac = adj_close_panel[cols].loc["2022-06-01":"2026-12-10"]
    daily_ret = ac.pct_change()

    # Causal forward returns matching Qlib: buy T+1 close, sell T+2 / T+6 close
    fwd_1d = (ac.shift(-2) / ac.shift(-1) - 1.0).stack()
    fwd_5d = (ac.shift(-6) / ac.shift(-1) - 1.0).stack()
    ret_5d = (ac / ac.shift(5) - 1.0).stack()
    ret_20d = (ac / ac.shift(20) - 1.0).stack()
    ret_60d = (ac / ac.shift(60) - 1.0).stack()
    vol_20d = daily_ret.rolling(20).std().stack()

    for nm, ser in [
        ("fwd_1d", fwd_1d),
        ("fwd_5d", fwd_5d),
        ("ret_5d", ret_5d),
        ("ret_20d", ret_20d),
        ("ret_60d", ret_60d),
        ("vol_20d", vol_20d),
    ]:
        ser.index.names = ["datetime", "instrument"]
        df[nm] = ser.reindex(df.index)

    df["circ_mv"] = load_panel_aligned("circ_mv")
    df["log_mv"] = np.log(df["circ_mv"].clip(lower=1.0))
    df["turn_20d"] = load_panel_aligned("turn_pct", lambda p: p.rolling(20, min_periods=5).mean())
    df["pit_roe"] = load_panel_aligned("pit_roe")
    df["pit_bps"] = load_panel_aligned("pit_bps")
    df["raw_close"] = load_panel_aligned("raw_close")
    df["bp"] = df["pit_bps"] / df["raw_close"].replace(0, np.nan)
    df["pit_ann_np"] = load_panel_aligned("pit_ann_np")

    ind_map = load_industry_map()
    df["industry"] = df.index.get_level_values(1).map(lambda x: ind_map.get(x, "UNKNOWN"))

    bench = load_benchmark_returns()
    dts = df.index.get_level_values(0)
    df["bench_1d_fwd"] = dts.map(bench["bench_1d_fwd"])
    df["bench_5d_fwd"] = dts.map(bench["bench_5d_fwd"])
    df["year"] = dts.year
    df["half"] = np.where(dts.month <= 6, "H1", "H2")
    df["period"] = df["year"].astype(str) + df["half"]

    # Cross-sectional percentiles of style factors
    style_cols = ["log_mv", "ret_5d", "ret_20d", "ret_60d", "vol_20d", "turn_20d", "bp", "pit_roe"]
    for c in style_cols:
        df[f"{c}_pct"] = cs_rank(df[c])

    # Neutralized 1d and 5d returns for 2025
    df_2025 = df[df["year"] == 2025].copy()
    df_2025["fwd_1d_neut"] = cs_ols_neutralize(df_2025["fwd_1d"], df_2025["log_mv"], df_2025["industry"])
    df_2025["fwd_5d_neut"] = cs_ols_neutralize(df_2025["fwd_5d"], df_2025["log_mv"], df_2025["industry"])

    results: dict = {}

    # 1. Equal-weight vs Cap-weight CSI 300 by year & 2025 halves
    print("\n--- 1. CSI 300 Cap-Weight vs Equal-Weight & Factor Long-Short (Q5 - Q1) Returns ---")
    period_stats = {}
    for label, mask in [
        ("2023", df["year"] == 2023),
        ("2024", df["year"] == 2024),
        ("2025", df["year"] == 2025),
        ("2025H1", df["period"] == "2025H1"),
        ("2025H2", df["period"] == "2025H2"),
        ("2026", df["year"] == 2026),
    ]:
        sub = df[mask].dropna(subset=["fwd_1d", "circ_mv"])
        by_dt = []
        for _dt, g in sub.groupby(level=0):
            ew = g["fwd_1d"].mean()
            w = g["circ_mv"] / g["circ_mv"].sum()
            cw = (g["fwd_1d"] * w).sum()
            b = g["bench_1d_fwd"].iloc[0]
            row = {"ew": ew, "cw": cw, "bench": b}
            for sc in style_cols:
                gs = g.dropna(subset=[sc])
                if len(gs) >= 20:
                    q80 = gs[sc].quantile(0.8)
                    q20 = gs[sc].quantile(0.2)
                    row[f"ls_{sc}"] = gs.loc[gs[sc] >= q80, "fwd_1d"].mean() - gs.loc[gs[sc] <= q20, "fwd_1d"].mean()
            by_dt.append(row)
        res_df = pd.DataFrame(by_dt)
        st = {
            "days": int(len(res_df)),
            "ew_cum": float((1 + res_df["ew"]).prod() - 1),
            "cw_cum": float((1 + res_df["cw"]).prod() - 1),
            "bench_cum": float((1 + res_df["bench"].fillna(0)).prod() - 1),
            "ew_minus_bench": float(((1 + res_df["ew"]).prod() - 1) - ((1 + res_df["bench"].fillna(0)).prod() - 1)),
            "factor_ls_cum": {sc: float((1 + res_df[f"ls_{sc}"].fillna(0)).prod() - 1) for sc in style_cols},
        }
        period_stats[label] = st
        fls = st["factor_ls_cum"]
        print(
            f"{label:6s} | EW={st['ew_cum']:+6.1%} CW={st['cw_cum']:+6.1%} Bench={st['bench_cum']:+6.1%} "
            f"(EW-B={st['ew_minus_bench']:+5.1%}) | "
            f"Size(Big-Sml)={fls['log_mv']:+6.1%} Mom20={fls['ret_20d']:+6.1%} Mom60={fls['ret_60d']:+6.1%} "
            f"Vol={fls['vol_20d']:+6.1%} Turn={fls['turn_20d']:+6.1%} BP={fls['bp']:+6.1%} ROE={fls['pit_roe']:+6.1%}"
        )
    results["period_factor_returns"] = period_stats

    # 2. Model Top50 / Top20 Quintile & Style Tilt Breakdown in 2025 (vs 2023-2024)
    print("\n--- 2. Model Top50 Style Tilts (Cross-Sectional Percentile, 0.50 = Neutral) ---")
    tilts = {}
    for m in ["tr", "lgb", "z70", "r50"]:
        tilts[m] = {}
        for label, mask in [("2023-2024", df["year"].isin([2023, 2024])), ("2025H1", df["period"] == "2025H1"), ("2025H2", df["period"] == "2025H2"), ("2025", df["year"] == 2025)]:
            sub = df[mask].dropna(subset=[m, "fwd_1d"])
            # Top 50 per date
            sub = sub.copy()
            sub["rk"] = sub.groupby(level=0)[m].rank(ascending=False, method="first")
            top50 = sub[sub["rk"] <= 50]
            top20 = sub[sub["rk"] <= 20]
            bot50 = sub[sub["rk"] > (sub.groupby(level=0)[m].transform("count") - 50)]

            d_top50 = top50.groupby(level=0)["fwd_1d"].mean()
            d_top20 = top20.groupby(level=0)["fwd_1d"].mean()
            d_bot50 = bot50.groupby(level=0)["fwd_1d"].mean()
            d_ew = sub.groupby(level=0)["fwd_1d"].mean()
            d_bench = sub.groupby(level=0)["bench_1d_fwd"].first().fillna(0)

            mean_pct = {c: float(top50[f"{c}_pct"].mean()) for c in style_cols}
            # Also cap-weighted benchmark percentile for size
            cw_size_pct = float(
                sub.groupby(level=0).apply(lambda g: (g["log_mv_pct"] * g["circ_mv"] / g["circ_mv"].sum()).sum()).mean()
            )
            ic_1d = float(sub.groupby(level=0).apply(lambda g, _m=m: g[_m].corr(g["fwd_1d"], method="spearman")).mean())
            ic_5d = float(sub.groupby(level=0).apply(lambda g, _m=m: g[_m].corr(g["fwd_5d"], method="spearman")).mean())

            rec = {
                "top50_cum": float((1 + d_top50).prod() - 1),
                "top20_cum": float((1 + d_top20).prod() - 1),
                "bot50_cum": float((1 + d_bot50).prod() - 1),
                "ew_cum": float((1 + d_ew).prod() - 1),
                "bench_cum": float((1 + d_bench).prod() - 1),
                "top50_minus_ew": float(((1 + d_top50).prod() - 1) - ((1 + d_ew).prod() - 1)),
                "top50_minus_bench": float(((1 + d_top50).prod() - 1) - ((1 + d_bench).prod() - 1)),
                "top50_minus_bot50": float(((1 + d_top50).prod() - 1) - ((1 + d_bot50).prod() - 1)),
                "rank_ic_1d": ic_1d,
                "rank_ic_5d": ic_5d,
                "top50_style_pct": mean_pct,
                "bench_cw_size_pct": cw_size_pct,
            }
            tilts[m][label] = rec
            if label in ("2025", "2025H1", "2025H2"):
                print(
                    f"{m:4s} {label:6s} | IC1d={ic_1d:+.4f} IC5d={ic_5d:+.4f} | "
                    f"Top50={rec['top50_cum']:+6.1%} Top20={rec['top20_cum']:+6.1%} Bot50={rec['bot50_cum']:+6.1%} "
                    f"Bench={rec['bench_cum']:+6.1%} | "
                    f"Size%={mean_pct['log_mv']:.2f}(CW:{cw_size_pct:.2f}) Ret5%={mean_pct['ret_5d']:.2f} "
                    f"Ret20%={mean_pct['ret_20d']:.2f} Vol%={mean_pct['vol_20d']:.2f} Turn%={mean_pct['turn_20d']:.2f} "
                    f"BP%={mean_pct['bp']:.2f}"
                )
    results["model_tilts"] = tilts

    # 3. 2025 Raw vs Neutralized Rank IC & Quintile monotonicity
    print("\n--- 3. 2025 Quintile Monotonicity & Raw vs Neutralized Rank IC ---")
    quintile_2025 = {}
    for m in ["tr", "lgb", "z70", "r50"]:
        sub = df_2025.dropna(subset=[m, "fwd_1d", "fwd_1d_neut", "fwd_5d", "fwd_5d_neut"]).copy()
        ic_1d_raw = float(sub.groupby(level=0).apply(lambda g, _m=m: g[_m].corr(g["fwd_1d"], method="spearman")).mean())
        ic_1d_neut = float(sub.groupby(level=0).apply(lambda g, _m=m: g[_m].corr(g["fwd_1d_neut"], method="spearman")).mean())
        ic_5d_raw = float(sub.groupby(level=0).apply(lambda g, _m=m: g[_m].corr(g["fwd_5d"], method="spearman")).mean())
        ic_5d_neut = float(sub.groupby(level=0).apply(lambda g, _m=m: g[_m].corr(g["fwd_5d_neut"], method="spearman")).mean())

        sub["q"] = sub.groupby(level=0)[m].transform(
            lambda x: pd.qcut(x.rank(method="first"), 5, labels=["Q1_low", "Q2", "Q3", "Q4", "Q5_top"])
        )
        q_rets = {}
        for ql in ["Q1_low", "Q2", "Q3", "Q4", "Q5_top"]:
            dr = sub[sub["q"] == ql].groupby(level=0)["fwd_1d"].mean()
            q_rets[ql] = float((1 + dr).prod() - 1)
        quintile_2025[m] = {
            "ic_1d_raw": ic_1d_raw,
            "ic_1d_neut": ic_1d_neut,
            "ic_5d_raw": ic_5d_raw,
            "ic_5d_neut": ic_5d_neut,
            "quintile_cum_1d": q_rets,
        }
        print(
            f"{m:4s} | IC1d raw={ic_1d_raw:+.4f} neut={ic_1d_neut:+.4f} | "
            f"IC5d raw={ic_5d_raw:+.4f} neut={ic_5d_neut:+.4f} | "
            f"Q1..Q5: " + " ".join(f"{k}:{v:+.1%}" for k, v in q_rets.items())
        )
    results["quintile_2025"] = quintile_2025

    # 4. 2025 Industry Active Weights & Return Attribution (z70 Top50 vs CW CSI300)
    print("\n--- 4. 2025 Industry Attribution (z70 Top50 vs Cap-Weighted CSI 300) ---")
    sub = df_2025.dropna(subset=["z70", "fwd_1d", "circ_mv"]).copy()
    sub["rk_z70"] = sub.groupby(level=0)["z70"].rank(ascending=False, method="first")
    sub["rk_lgb"] = sub.groupby(level=0)["lgb"].rank(ascending=False, method="first")
    sub["w_cw"] = sub.groupby(level=0)["circ_mv"].transform(lambda x: x / x.sum())
    sub["w_z70"] = np.where(sub["rk_z70"] <= 50, 1.0 / 50.0, 0.0)
    sub["w_lgb"] = np.where(sub["rk_lgb"] <= 50, 1.0 / 50.0, 0.0)

    # Industry daily weights and industry cap-weighted returns
    ind_daily_cw_w = sub.groupby([sub.index.get_level_values(0), "industry"])["w_cw"].sum().unstack(fill_value=0.0)
    ind_daily_z70_w = sub.groupby([sub.index.get_level_values(0), "industry"])["w_z70"].sum().unstack(fill_value=0.0)
    ind_daily_lgb_w = sub.groupby([sub.index.get_level_values(0), "industry"])["w_lgb"].sum().unstack(fill_value=0.0)

    # Industry daily equal-weight return & active allocation effect
    ind_ret = sub.groupby([sub.index.get_level_values(0), "industry"])["fwd_1d"].mean().unstack()
    bench_daily = sub.groupby(level=0).apply(lambda g: (g["w_cw"] * g["fwd_1d"]).sum())

    active_w_z70 = ind_daily_z70_w - ind_daily_cw_w
    alloc_daily = active_w_z70 * ind_ret.sub(bench_daily, axis=0)
    ind_summary = pd.DataFrame(
        {
            "cw_w": ind_daily_cw_w.mean(),
            "z70_w": ind_daily_z70_w.mean(),
            "lgb_w": ind_daily_lgb_w.mean(),
            "active_z70": active_w_z70.mean(),
            "ind_cum_ret": (1 + ind_ret.fillna(0)).prod() - 1,
            "alloc_contrib_approx": alloc_daily.sum(),
        }
    ).sort_values("alloc_contrib_approx")

    print("Worst 8 industry allocation drags (z70 Top50 vs CW CSI300):")
    print(ind_summary.head(8).to_string(float_format=lambda x: f"{x:+.3f}"))
    print("\nBest 5 industry allocation contributors (z70 Top50 vs CW CSI300):")
    print(ind_summary.tail(5).to_string(float_format=lambda x: f"{x:+.3f}"))

    results["industry_attribution_2025"] = {
        "worst_8": ind_summary.head(8).round(4).to_dict(orient="index"),
        "best_5": ind_summary.tail(5).round(4).to_dict(orient="index"),
        "total_ind_alloc_approx": float(ind_summary["alloc_contrib_approx"].sum()),
    }

    # 5. Monthly 2025 excess return trajectory (z70 vs lgb vs tr)
    print("\n--- 5. Monthly 2025 Top50 Return vs Bench ---")
    sub["ym"] = sub.index.get_level_values(0).strftime("%Y-%m")
    monthly = []
    for ym, g in sub.groupby("ym"):
        d_b = g.groupby(level=0)["bench_1d_fwd"].first().fillna(0)
        d_ew = g.groupby(level=0)["fwd_1d"].mean()
        row = {"ym": ym, "bench": float((1 + d_b).prod() - 1), "ew": float((1 + d_ew).prod() - 1)}
        for m in ["tr", "lgb", "z70"]:
            rk = g.groupby(level=0)[m].rank(ascending=False, method="first")
            d_m = g[rk <= 50].groupby(level=0)["fwd_1d"].mean()
            row[m] = float((1 + d_m).prod() - 1)
            row[f"{m}_ex"] = row[m] - row["bench"]
        monthly.append(row)
        print(
            f"{ym} | Bench={row['bench']:+6.1%} EW={row['ew']:+6.1%} | "
            f"TR_ex={row['tr_ex']:+6.1%} LGB_ex={row['lgb_ex']:+6.1%} Z70_ex={row['z70_ex']:+6.1%}"
        )
    results["monthly_2025"] = monthly

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved diagnostic JSON to {OUT_JSON}")


if __name__ == "__main__":
    main()
