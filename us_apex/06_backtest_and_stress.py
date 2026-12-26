"""US Apex Step 4: Monthly Stock Selection + Daily Vol-Targeted Beta-Matched Dynamic Hedge Backtest."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path(os.environ.get("CBQ_US_APEX_CACHE_DIR", "~/.qlib/us_apex_cache")).expanduser()
OUT_DIR = Path(__file__).resolve().parent


def build_stock_ret1_open_matrix(
    panel_ret1: pd.DataFrame,
    wide_open: pd.DataFrame,
    wide_close: pd.DataFrame,
    oos_dates: pd.DatetimeIndex,
    *,
    distress_haircut: float = 0.70,
    active_tail_buffer: int = 5,
) -> pd.DataFrame:
    """Fill missing panel `fwd_open_1` with true next-day open returns and apply -70% distress delisting settlement.

    For permanently delisted stocks (`t_last < len(wide_open) - active_tail_buffer`), when `open[t+1]` exists
    on `t_last` (`open[t+2]` is NaN) and the stock exhibits distress (`close[t_last] < $5.0` or 5d drop `< -40%`),
    liquidate at `(1 - distress_haircut) * close[t_last]` (i.e. `-70%` CRSP/Shumway haircut).
    """
    wo_s1 = wide_open.shift(-1)
    wo_s2 = wide_open.shift(-2)
    wc_s1 = wide_close.shift(-1)
    exit_open = wo_s2.where(wo_s2.notna(), wc_s1).copy()

    # Apply CRSP/Shumway distress delisting haircut on permanently delisted stocks' final tradable day
    n_tot = len(wide_open)
    if n_tot > active_tail_buffer:
        wc_arr = wide_close.to_numpy(dtype=np.float64)
        wo_arr = wide_open.to_numpy(dtype=np.float64)
        ex_arr = exit_open.to_numpy(dtype=np.float64, copy=True)
        for j in range(wc_arr.shape[1]):
            fin = np.flatnonzero(np.isfinite(wc_arr[:, j]) & (wc_arr[:, j] > 0.0))
            if len(fin) == 0:
                continue
            t_last = int(fin[-1])
            if t_last >= n_tot - active_tail_buffer or t_last < 1:
                continue
            c_last = float(wc_arr[t_last, j])
            t_prev5 = max(0, t_last - 5)
            c_prev5 = float(wc_arr[t_prev5, j]) if np.isfinite(wc_arr[t_prev5, j]) else float("nan")
            is_distress = (c_last < 5.0) or (np.isfinite(c_prev5) and c_prev5 > 0.0 and (c_last / c_prev5 - 1.0) < -0.40)
            if is_distress and np.isfinite(wo_arr[t_last, j]) and wo_arr[t_last, j] > 0.0:
                # Signal date t = t_last - 1 enters at open[t_last] and liquidates on delisting at (1 - haircut) * close[t_last]
                ex_arr[t_last - 1, j] = c_last * (1.0 - float(distress_haircut))
        exit_open = pd.DataFrame(ex_arr, index=wide_open.index, columns=wide_open.columns)

    wide_ret1 = (exit_open / wo_s1.where(wo_s1 > 0.0) - 1.0).reindex(
        index=oos_dates, columns=panel_ret1.columns
    )
    aligned_panel = panel_ret1.reindex(index=oos_dates, columns=panel_ret1.columns)
    return aligned_panel.combine_first(wide_ret1).fillna(0.0)


def run_apex_sim(
    score_m: pd.DataFrame,
    dv_m: pd.DataFrame,
    beta_m: pd.DataFrame,
    ret1_m: pd.DataFrame,
    etf_open_r: pd.DataFrame,
    ms: pd.DataFrame,
    k_long: int = 15,
    buffer: int = 10,
    rebal_freq: int = 20,
    mode: str = "adaptive",        # 'long_only', 'neutral', 'adaptive'
    weight_mode: str = "dv_cap12", # 'ew' or 'dv_cap12'
    hedge_etf: str = "IWM",        # 'IWM', 'SPY', 'QQQ', or 'QQQ+IWM'
    target_vol: float = 0.22,
    use_gld: bool = True,
    cost_bps: float = 6.0,
    etf_bps: float = 2.0,
    short_drag_ann: float = 0.0085,
    export_trades_path: Path | None = None,
    tradable_open_m: pd.DataFrame | None = None,
) -> dict:
    dates = score_m.index
    syms = score_m.columns
    S = score_m.to_numpy(dtype=np.float64)
    DV = np.sqrt(np.clip(np.exp(dv_m.to_numpy(dtype=np.float64)), 1e6, 1e12))
    BM = np.clip(beta_m.to_numpy(dtype=np.float64), 0.3, 2.5)
    R1 = ret1_m.to_numpy(dtype=np.float64)
    TRADABLE = (
        tradable_open_m.reindex(index=dates, columns=syms).fillna(False).to_numpy(dtype=bool)
        if tradable_open_m is not None
        else np.ones_like(S, dtype=bool)
    )
    if hedge_etf == "QQQ+IWM":
        H_R = (0.5 * etf_open_r["QQQ"] + 0.5 * etf_open_r["IWM"]).reindex(dates).fillna(0.0).to_numpy(dtype=np.float64)
    else:
        H_R = etf_open_r[hedge_etf].reindex(dates).fillna(0.0).to_numpy(dtype=np.float64)
    BIL = etf_open_r["BIL"].reindex(dates).fillna(0.0).to_numpy(dtype=np.float64)
    GLD = etf_open_r["GLD"].reindex(dates).fillna(0.0).to_numpy(dtype=np.float64)
    T, N = S.shape

    held: set[int] = set()
    base_w = np.zeros(N, dtype=np.float64)
    cur_stock_w = np.zeros(N, dtype=np.float64)
    cur_hedge_w = 0.0
    cur_bil_w = 0.0
    cur_gld_w = 0.0

    gross_ret = np.zeros(T, dtype=np.float64)
    net_ret = np.zeros(T, dtype=np.float64)
    stock_turn = np.zeros(T, dtype=np.float64)
    etf_turn = np.zeros(T, dtype=np.float64)
    basket_hist: list[float] = []
    trade_logs = []

    for t in range(T):
        if t % rebal_freq == 0:
            row = S[t]
            valid = np.where(~np.isnan(row))[0]
            if len(valid) >= max(40, k_long + buffer + 5):
                desc = valid[np.argsort(-row[valid])]
                rk = {idx: r for r, idx in enumerate(desc)}
                nl = [idx for idx in held if idx in rk and rk[idx] < (k_long + buffer)]
                for idx in desc:
                    if len(nl) >= k_long:
                        break
                    if idx not in nl:
                        nl.append(int(idx))
                held = set(nl[:k_long])

            new_base = np.zeros(N, dtype=np.float64)
            if held:
                li = np.array(sorted(held))
                if weight_mode == "dv_cap12":
                    raw = DV[t, li]
                    wl = raw / np.sum(raw)
                    for _ in range(5):
                        wl = np.minimum(wl, 0.12)
                        if np.sum(wl) > 1e-9:
                            wl = wl / np.sum(wl)
                    wl = np.minimum(wl, 0.12)
                    wl = wl / np.sum(wl)
                else:
                    wl = np.full(len(li), 1.0 / len(li))
                new_base[li] = wl
            base_w = new_base

        # Real-time PIT portfolio Beta of current long basket
        beta_L = float(np.clip(np.sum(base_w * BM[t]), 0.80, 1.80))

        if mode == "long_only":
            L_target, S_target = 1.00, 0.00
        elif mode == "neutral":
            L_target, S_target = 1.00, beta_L
        else:
            r_ms = ms.iloc[t]
            if r_ms["spy_above_sma200"] > 0.0 or (r_ms["spy_sma50_200"] > -0.03 and r_ms["spy_mom_20d"] > 0.02):
                L_base, S_base = 1.35, 0.35 * beta_L
            elif r_ms["spy_above_sma200"] < -0.02 and r_ms["spy_sma50_200"] < 0.0 and r_ms["spx_breadth_200"] < 0.45:
                L_base, S_base = 0.40, 0.65 * beta_L
            else:
                L_base, S_base = 0.70, 0.55 * beta_L

            # Exclude t-1 (whose R1 uses open[t+1]) to prevent 1-day lookahead
            if target_vol > 0.0 and len(basket_hist) >= 16:
                rv_15 = float(np.std(basket_hist[-16:-1]) * np.sqrt(252.0))
                v_scale = float(np.clip(target_vol / max(rv_15, 0.10), 0.40, 1.40))
            else:
                v_scale = 1.0
            L_target = min(1.45, L_base * v_scale)
            S_target = min(1.25, S_base * v_scale)

        new_stock_w = base_w * L_target
        if weight_mode == "dv_cap12" and L_target > 0:
            for _ in range(5):
                new_stock_w = np.minimum(new_stock_w, 0.12)
                s_w = float(np.sum(new_stock_w))
                if s_w > 1e-9:
                    new_stock_w = new_stock_w / s_w * L_target
            new_stock_w = np.minimum(new_stock_w, 0.12)

        new_hedge_w = -S_target
        if t % rebal_freq != 0 and abs(np.sum(cur_stock_w) - L_target) < 0.08:
            new_stock_w = cur_stock_w.copy()
            dw_s = np.zeros(N)
        else:
            # Freeze weight for halted/missing-open[t+1] held stocks & block buys into non-tradable stocks!
            untradable = ~TRADABLE[t]
            if np.any(untradable):
                new_stock_w = new_stock_w.copy()
                frozen_held = untradable & (cur_stock_w > 1e-9)
                new_stock_w[frozen_held] = cur_stock_w[frozen_held]
                new_stock_w[untradable & (~frozen_held)] = 0.0
            dw_s = np.abs(new_stock_w - cur_stock_w)

        actual_L = float(np.sum(new_stock_w))
        cash_w = max(0.0, 1.0 - actual_L)
        if cash_w > 0.0 and use_gld and ms.iloc[t]["gld_mom_60d"] > 0.0:
            new_gld_w = 0.30 * cash_w
            new_bil_w = 0.70 * cash_w
        else:
            new_gld_w = 0.0
            new_bil_w = cash_w

        st_t = float(np.sum(dw_s))
        et_t = abs(new_hedge_w - cur_hedge_w) + abs(new_bil_w - cur_bil_w) + abs(new_gld_w - cur_gld_w)
        if export_trades_path is not None and st_t > 1e-4:
            for j in np.where(dw_s > 1e-4)[0]:
                trade_logs.append({
                    "signal_date": dates[t].strftime("%Y-%m-%d"),
                    "symbol": syms[j],
                    "prev_w": round(float(cur_stock_w[j]), 4),
                    "new_w": round(float(new_stock_w[j]), 4),
                    "delta_w": round(float(new_stock_w[j] - cur_stock_w[j]), 4),
                })

        cur_stock_w = new_stock_w
        cur_hedge_w = new_hedge_w
        cur_bil_w = new_bil_w
        cur_gld_w = new_gld_w
        stock_turn[t] = st_t
        etf_turn[t] = et_t

        b_ret = float(np.sum(base_w * R1[t]))
        basket_hist.append(b_ret)
        gr = float(np.sum(cur_stock_w * R1[t])) + cur_hedge_w * H_R[t] + cur_bil_w * BIL[t] + cur_gld_w * GLD[t]
        actual_S = abs(cur_hedge_w)
        margin_b = max(0.0, actual_L - 1.0 - actual_S)
        cost = st_t * (cost_bps * 1e-4) + et_t * (etf_bps * 1e-4) + actual_S * (short_drag_ann / 252.0) + margin_b * (0.055 / 252.0)
        gross_ret[t] = gr
        net_ret[t] = gr - cost

    if export_trades_path is not None and trade_logs:
        pd.DataFrame(trade_logs).to_csv(export_trades_path, index=False)

    gr_s = pd.Series(gross_ret, index=dates)
    nr_s = pd.Series(net_ret, index=dates)

    def _stats(r: pd.Series) -> dict:
        eq = (1.0 + r).cumprod()
        cagr = float(eq.iloc[-1] ** (252.0 / len(r)) - 1.0)
        vol = float(r.std() * np.sqrt(252.0))
        sharpe = float(r.mean() / (r.std() + 1e-12) * np.sqrt(252.0))
        max_dd = float((eq / eq.cummax() - 1.0).min())
        calmar = cagr / abs(max_dd) if max_dd < -1e-6 else 0.0
        return {"cagr": cagr, "vol": vol, "sharpe": sharpe, "max_dd": max_dd, "calmar": calmar, "total": float(eq.iloc[-1] - 1.0)}

    return {
        "gross": _stats(gr_s),
        "net": _stats(nr_s),
        "turn_stock": float(np.mean(stock_turn) * 252.0),
        "turn_etf": float(np.mean(etf_turn) * 252.0),
        "nr": nr_s,
        "yearly": nr_s.groupby(nr_s.index.year).apply(lambda x: float((1.0 + x).prod() - 1.0)).to_dict(),
    }


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "pred_monotone_trees.parquet")
    mg_path = CACHE_DIR / "pred_master_gate.parquet"
    has_mg = mg_path.exists()
    if has_mg:
        mg = pd.read_parquet(mg_path)
        df = df.merge(mg[["date", "symbol", "pred_master_gate"]], on=["date", "symbol"], how="left")
    else:
        df["pred_master_gate"] = 0.0

    # Zero-ML rule baseline & beta_spy_60
    rp = pd.read_parquet(
        CACHE_DIR / "us_apex_panel.parquet",
        columns=["date", "symbol", "beta_spy_60", "m5_amihud_20d_fill", "idio_mom_120d", "fip_cont_60d", "anal_fb_60d", "fb_sent_20d"],
    )
    rp = rp[rp["date"] >= "2018-01-01"].copy()
    for c in ["m5_amihud_20d_fill", "idio_mom_120d", "fip_cont_60d", "anal_fb_60d", "fb_sent_20d"]:
        rp[f"rk_{c}"] = rp.groupby("date")[c].rank(pct=True).fillna(0.5)
    rp["zero_ml_rule"] = (
        (1.0 - rp["rk_m5_amihud_20d_fill"]) + rp["rk_idio_mom_120d"] + rp["rk_fip_cont_60d"]
        + 0.5 * rp["rk_anal_fb_60d"] + 0.5 * rp["rk_fb_sent_20d"]
    )
    df = df.merge(rp[["date", "symbol", "beta_spy_60", "zero_ml_rule"]], on=["date", "symbol"], how="left")

    for col in ["pred_lgb_mono", "pred_cat_mono", "pred_nofb_mono", "pred_no5m_mono", "pred_master_gate", "zero_ml_rule"]:
        m = df.groupby("date")[col].transform("mean")
        s = df.groupby("date")[col].transform("std").replace(0, np.nan)
        df[f"{col}_z"] = ((df[col] - m) / (s + 1e-9)).fillna(0.0)

    trees_mono = 0.5 * (df["pred_lgb_mono_z"] + df["pred_cat_mono_z"])
    df["ml_3m_pure"] = (df["pred_lgb_mono_z"] + df["pred_cat_mono_z"] + df["pred_master_gate_z"]) / 3.0 if has_mg else trees_mono
    if has_mg:
        df["apex_ens"] = 0.50 * df["zero_ml_rule_z"] + 0.25 * df["pred_master_gate_z"] + 0.25 * trees_mono
    else:
        df["apex_ens"] = 0.50 * df["zero_ml_rule_z"] + 0.50 * trees_mono

    oos_dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    wide_open = pd.read_parquet(CACHE_DIR / "wide_open.parquet")
    wide_close = pd.read_parquet(CACHE_DIR / "wide_close.parquet")
    wo_s1 = wide_open.shift(-1)
    wo_s2 = wide_open.shift(-2)
    wc_s1 = wide_close.shift(-1)
    etf_exit_open = wo_s2.where(wo_s2.notna(), wc_s1)
    etf_open_r = (etf_exit_open / wo_s1 - 1.0).reindex(oos_dates).fillna(0.0)
    etf_close_r = (wide_close.shift(-2) / wc_s1 - 1.0).reindex(oos_dates).fillna(0.0)
    ms = pd.read_parquet(CACHE_DIR / "market_state.parquet").reindex(oos_dates).ffill().fillna(0.0)

    ens_m = df.pivot(index="date", columns="symbol", values="apex_ens")
    rule_m = df.pivot(index="date", columns="symbol", values="zero_ml_rule")
    dv_m = df.pivot(index="date", columns="symbol", values="raw_log_dv_20d").ffill().fillna(15.0)
    beta_m = df.pivot(index="date", columns="symbol", values="beta_spy_60").ffill().fillna(1.0)
    ret1_m = build_stock_ret1_open_matrix(
        df.pivot(index="date", columns="symbol", values="fwd_open_1"),
        wide_open,
        wide_close,
        oos_dates,
    )
    tradable_open_m = wide_open.shift(-1).notna().reindex(index=oos_dates, columns=ret1_m.columns).fillna(False)
    ret1_close_m = (
        (wide_close.shift(-2) / wide_close.shift(-1).where(wide_close.shift(-1) > 0.0) - 1.0)
        .reindex(index=oos_dates, columns=ret1_m.columns)
        .fillna(0.0)
    )

    lines = []
    def log(s: str = "") -> None:
        print(s)
        lines.append(s)

    def _bench(r: pd.Series) -> dict:
        eq = (1.0 + r).cumprod()
        cagr = float(eq.iloc[-1] ** (252.0 / len(r)) - 1.0)
        vol = float(r.std() * np.sqrt(252.0))
        shp = float(r.mean() / (r.std() + 1e-12) * np.sqrt(252.0))
        dd = float((eq / eq.cummax() - 1.0).min())
        cal = cagr / abs(dd) if dd < -1e-6 else 0.0
        yr = r.groupby(r.index.year).apply(lambda x: float((1.0 + x).prod() - 1.0)).to_dict()
        return {"cagr": cagr, "vol": vol, "sharpe": shp, "max_dd": dd, "calmar": cal, "total": float(eq.iloc[-1] - 1.0), "yearly": yr, "nr": r}

    spy_b = _bench(etf_open_r["SPY"])
    qqq_b = _bench(etf_open_r["QQQ"])
    spmo_b = _bench(etf_open_r["SPMO"])
    ew_b = _bench(df.groupby("date")["fwd_open_1"].mean().reindex(oos_dates).fillna(0.0))

    log("\n================ 1. US APEX BETA-MATCHED FORMS (2018-2026, 9Y OOS, K=15, Rebal=20d) ================")
    log(f"{'Strategy / Benchmark':<40} | {'NetCAGR':>8} | {'Total':>8} | {'Vol':>6} | {'Sharpe':>6} | {'MaxDD':>7} | {'Calmar':>6} | {'StkTurn':>7} | {'SPY_Beta':>8}")
    log("-" * 122)

    forms = {
        "Long-Only Top15 (EW)": run_apex_sim(ens_m, dv_m, beta_m, ret1_m, etf_open_r, ms, 15, 10, 20, "long_only", "ew", "IWM", 0.0, tradable_open_m=tradable_open_m),
        "Long-Only Top15 (DV-cap12%)": run_apex_sim(ens_m, dv_m, beta_m, ret1_m, etf_open_r, ms, 15, 10, 20, "long_only", "dv_cap12", "IWM", 0.0, tradable_open_m=tradable_open_m),
        "Pure Beta-Neutral (vs IWM, DV12%)": run_apex_sim(ens_m, dv_m, beta_m, ret1_m, etf_open_r, ms, 15, 10, 20, "neutral", "dv_cap12", "IWM", 0.0, tradable_open_m=tradable_open_m),
        "Adaptive US Apex (EW, Hedge=IWM)": run_apex_sim(ens_m, dv_m, beta_m, ret1_m, etf_open_r, ms, 15, 10, 20, "adaptive", "ew", "IWM", 0.22, tradable_open_m=tradable_open_m),
        "Adaptive US Apex (DV12%, Hedge=IWM)": run_apex_sim(ens_m, dv_m, beta_m, ret1_m, etf_open_r, ms, 15, 10, 20, "adaptive", "dv_cap12", "IWM", 0.22, export_trades_path=OUT_DIR / "backtest_trades_us_apex.csv", tradable_open_m=tradable_open_m),
        "Adaptive US Apex (DV12%, QQQ+IWM)": run_apex_sim(ens_m, dv_m, beta_m, ret1_m, etf_open_r, ms, 15, 10, 20, "adaptive", "dv_cap12", "QQQ+IWM", 0.22, tradable_open_m=tradable_open_m),
        "Zero-ML Rule Adaptive (DV12%, IWM)": run_apex_sim(rule_m, dv_m, beta_m, ret1_m, etf_open_r, ms, 15, 10, 20, "adaptive", "dv_cap12", "IWM", 0.22, tradable_open_m=tradable_open_m),
    }
    for name, res in forms.items():
        n = res["net"]
        beta = float(np.cov(res["nr"], etf_open_r["SPY"])[0, 1] / (np.var(etf_open_r["SPY"]) + 1e-12))
        log(f"{name:<40} | {n['cagr']*100:+7.2f}% | {n['total']*100:+7.1f}% | {n['vol']*100:5.1f}% | {n['sharpe']:+6.2f} | {n['max_dd']*100:+6.2f}% | {n['calmar']:6.2f} | {res['turn_stock']*100:6.0f}% | {beta:+8.2f}")
    for bname, b in [("SPY (Benchmark)", spy_b), ("QQQ (Benchmark)", qqq_b), ("SPMO (Momentum ETF)", spmo_b), ("SPX+NDX Equal-Weight", ew_b)]:
        beta = float(np.cov(b["nr"], etf_open_r["SPY"])[0, 1] / (np.var(etf_open_r["SPY"]) + 1e-12))
        log(f"{bname:<40} | {b['cagr']*100:+7.2f}% | {b['total']*100:+7.1f}% | {b['vol']*100:5.1f}% | {b['sharpe']:+6.2f} | {b['max_dd']*100:+6.2f}% | {b['calmar']:6.2f} | {'--':>7} | {beta:+8.2f}")

    log("\n================ 2. ABLATION (Adaptive DV12% Hedge=IWM vs LongOnly DV12%) ================")
    log(f"{'Model':<18} | {'Adapt CAGR':>10} | {'Adapt Shp':>9} | {'Adapt DD':>8} | {'LongOnly CAGR':>13} | {'LO Shp':>6} | {'LO DD':>7}")
    log("-" * 88)
    abl_list = [
        ("Zero_ML_Rule", rule_m),
        ("NoFinBERT_LGB", df.pivot(index="date", columns="symbol", values="pred_nofb_mono_z")),
        ("No5m_LGB", df.pivot(index="date", columns="symbol", values="pred_no5m_mono_z")),
        ("LGB_Mono", df.pivot(index="date", columns="symbol", values="pred_lgb_mono_z")),
        ("Cat_Mono", df.pivot(index="date", columns="symbol", values="pred_cat_mono_z")),
    ]
    if has_mg:
        abl_list.append(("MASTER_Gate", df.pivot(index="date", columns="symbol", values="pred_master_gate_z")))
        abl_list.append(("ML_3M_Pure", df.pivot(index="date", columns="symbol", values="ml_3m_pure")))
    abl_list.append(("US_Apex_Flagship", ens_m))
    for mlabel, sm in abl_list:
        ra = run_apex_sim(sm, dv_m, beta_m, ret1_m, etf_open_r, ms, 15, 10, 20, "adaptive", "dv_cap12", "IWM", 0.22, tradable_open_m=tradable_open_m)
        rl = run_apex_sim(sm, dv_m, beta_m, ret1_m, etf_open_r, ms, 15, 10, 20, "long_only", "dv_cap12", "IWM", 0.0, tradable_open_m=tradable_open_m)
        log(f"{mlabel:<18} | {ra['net']['cagr']*100:+9.2f}% | {ra['net']['sharpe']:+9.2f} | {ra['net']['max_dd']*100:+7.2f}% | {rl['net']['cagr']*100:+12.2f}% | {rl['net']['sharpe']:+6.2f} | {rl['net']['max_dd']*100:+6.2f}%")

    log("\n================ 3. STRESS TESTS (Adaptive US Apex DV12% & EW, Hedge=IWM) ================")
    for wlbl, wm in [("DV-cap12%", "dv_cap12"), ("EW", "ew")]:
        for slabel, rm, em, bps, ebps, sdrag, gld in [
            ("Base (6bps/2bps, 0.85%, GLD)", ret1_m, etf_open_r, 6.0, 2.0, 0.0085, True),
            ("No-GLD (BIL only)", ret1_m, etf_open_r, 6.0, 2.0, 0.0085, False),
            ("2x Cost (12bps/4bps, 1.50%)", ret1_m, etf_open_r, 12.0, 4.0, 0.0150, True),
            ("3x Cost (20bps/6bps, 2.00%)", ret1_m, etf_open_r, 20.0, 6.0, 0.0200, True),
            ("Delayed close[t+1]", ret1_close_m, etf_close_r, 6.0, 2.0, 0.0085, True),
        ]:
            rs = run_apex_sim(ens_m, dv_m, beta_m, rm, em, ms, 15, 10, 20, "adaptive", wm, "IWM", 0.22, use_gld=gld, cost_bps=bps, etf_bps=ebps, short_drag_ann=sdrag, tradable_open_m=tradable_open_m)
            n = rs["net"]
            log(f"  [{wlbl:<8}] {slabel:<30}: CAGR={n['cagr']*100:+6.2f}%, Sharpe={n['sharpe']:+5.2f}, MaxDD={n['max_dd']*100:+6.2f}%")

    log("\n================ 4. YEARLY NET RETURNS (2018-2026) ================")
    yrs = sorted(spy_b["yearly"].keys())
    log(f"{'Year':<6} | {'Adapt(DV)':>9} | {'Adp(QQQ+)':>9} | {'Neutral':>9} | {'Long(DV)':>9} | {'SPY':>9} | {'QQQ':>9} | {'SPMO':>9}")
    log("-" * 86)
    for y in yrs:
        log(
            f"{y:<6} | {forms['Adaptive US Apex (DV12%, Hedge=IWM)']['yearly'].get(y,0)*100:+8.1f}% | "
            f"{forms['Adaptive US Apex (DV12%, QQQ+IWM)']['yearly'].get(y,0)*100:+8.1f}% | "
            f"{forms['Pure Beta-Neutral (vs IWM, DV12%)']['yearly'].get(y,0)*100:+8.1f}% | "
            f"{forms['Long-Only Top15 (DV-cap12%)']['yearly'].get(y,0)*100:+8.1f}% | "
            f"{spy_b['yearly'].get(y,0)*100:+8.1f}% | {qqq_b['yearly'].get(y,0)*100:+8.1f}% | {spmo_b['yearly'].get(y,0)*100:+8.1f}%"
        )

    log("\n================ 5. PARAMETER PLATEAU (Adaptive DV12%, Hedge=IWM: Net CAGR / Sharpe) ================")
    header = "K \\ Rebal | " + " | ".join(f"{rf:>14}d" for rf in [10, 15, 20, 30])
    log(header)
    log("-" * len(header))
    for k in [10, 15, 20, 25, 30]:
        cells = []
        for rf in [10, 15, 20, 30]:
            rp = run_apex_sim(ens_m, dv_m, beta_m, ret1_m, etf_open_r, ms, k, max(5, k // 2), rf, "adaptive", "dv_cap12", "IWM", 0.22, tradable_open_m=tradable_open_m)
            cells.append(f"{rp['net']['cagr']*100:+5.1f}% ({rp['net']['sharpe']:+.2f})")
        log(f"{k:<9} | " + " | ".join(f"{c:>15}" for c in cells))

    log("\n--- Target Vol Plateau (K=15, Rebal=20d) ---")
    for tv in [0.16, 0.18, 0.20, 0.22, 0.25]:
        rt = run_apex_sim(ens_m, dv_m, beta_m, ret1_m, etf_open_r, ms, 15, 10, 20, "adaptive", "dv_cap12", "IWM", tv, tradable_open_m=tradable_open_m)
        n = rt["net"]
        log(f"  target_vol={tv*100:.0f}%: NetCAGR={n['cagr']*100:+6.2f}%, Vol={n['vol']*100:5.1f}%, Sharpe={n['sharpe']:+5.2f}, MaxDD={n['max_dd']*100:+6.2f}%")

    (OUT_DIR / "us_apex_backtest_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[DONE] US Apex Backtest finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
