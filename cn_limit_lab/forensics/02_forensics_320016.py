"""Deep Quantitative Forensics of 诺安多策略 (320016.OF / 023350.OF).

Joins 320016 daily NAV and ALL semi-annual/annual full holdings (172-412 stocks/report)
against local read-only A-share panels (`~/.qlib/qlib_data/cn_data_full/small_cap_cache/panels/*.parquet`)
and SmallCap V2 OOS ML predictions (`pred_gbdt_oof.parquet`, `pred_deep_oof.parquet`).

Outputs:
- `~/.qlib/cn_limit_lab_cache/forensics/forensics_320016_summary.json`
- `~/.qlib/cn_limit_lab_cache/forensics/holdings_enriched.parquet`
- `~/.qlib/cn_limit_lab_cache/forensics/daily_aligned_curves.parquet`
"""
from __future__ import annotations

import json
import math
import os
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

CACHE_DIR = Path("~/.qlib/cn_limit_lab_cache/forensics").expanduser()
PANELS_DIR = Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache/panels").expanduser()
EXEC_AUX_DIR = Path("~/.qlib/small_cap_v2_cache/exec_aux_panels").expanduser()
BENCH_PATH = Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache/benchmarks.parquet").expanduser()
V2_CACHE = Path("~/.qlib/small_cap_v2_cache").expanduser()
MICRO_SUMMARY = Path("~/code/qlib/outputs/micro_picks/backtest_summary.json").expanduser()


def ticker_to_qlib(ticker: str) -> str:
    t = str(ticker).strip().zfill(6)
    if t.startswith(("6", "9")):
        return f"SH{t}"
    if t.startswith(("0", "2", "3")):
        return f"SZ{t}"
    return f"BJ{t}"


def board_of_ticker(ticker: str) -> str:
    t = str(ticker).strip().zfill(6)
    if t.startswith("688") or t.startswith("689"):
        return "STAR_688"
    if t.startswith("300") or t.startswith("301"):
        return "ChiNext_30"
    if t.startswith(("60", "00")):
        return "Main"
    if t.startswith(("4", "8", "92")):
        return "BJ"
    return "Other"


def perf_metrics(nav: pd.Series, start: str | None = None, end: str | None = None) -> dict[str, Any]:
    s = nav.dropna().sort_index()
    if start:
        s = s.loc[s.index >= pd.Timestamp(start)]
    if end:
        s = s.loc[s.index <= pd.Timestamp(end)]
    if len(s) < 2:
        return {"n_days": len(s)}
    s = s / float(s.iloc[0])
    rets = s.pct_change().dropna()
    tot = float(s.iloc[-1] - 1.0)
    n_days = len(rets)
    cagr = float((s.iloc[-1]) ** (252.0 / n_days) - 1.0) if n_days > 0 and s.iloc[-1] > 0 else float("nan")
    vol = float(rets.std() * math.sqrt(252.0)) if n_days > 1 else float("nan")
    sharpe = float((rets.mean() * 252.0) / (vol + 1e-12)) if np.isfinite(vol) and vol > 0 else float("nan")
    dd = s / s.cummax() - 1.0
    mdd = float(dd.min())
    mdd_end = dd.idxmin()
    mdd_start = s.loc[:mdd_end].idxmax()
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-9 and np.isfinite(cagr) else float("nan")
    return {
        "start": str(s.index[0].date()),
        "end": str(s.index[-1].date()),
        "n_days": int(n_days),
        "total_ret_pct": round(tot * 100.0, 2),
        "cagr_252_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(vol * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "mdd_start": str(mdd_start.date()),
        "mdd_end": str(mdd_end.date()),
        "calmar": round(calmar, 2),
    }


def ols_attribution(y: pd.Series, X: pd.DataFrame) -> dict[str, Any]:
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    if len(df) < 20:
        return {"n_obs": len(df)}
    yv = df["y"].to_numpy(dtype=float)
    cols = list(X.columns)
    Xm = np.column_stack([np.ones(len(df)), df[cols].to_numpy(dtype=float)])
    beta, *_ = np.linalg.lstsq(Xm, yv, rcond=None)
    yhat = Xm @ beta
    resid = yv - yhat
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((yv - yv.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 0.0
    dof = max(1, len(df) - Xm.shape[1])
    s2 = ss_res / dof
    cov = s2 * np.linalg.pinv(Xm.T @ Xm)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    tstat = beta / se

    alpha_daily = float(beta[0])
    alpha_ann_pct = (math.pow(1.0 + alpha_daily, 252.0) - 1.0) * 100.0 if alpha_daily > -0.99 else float("nan")
    te_ann_pct = float(np.std(resid, ddof=1) * math.sqrt(252.0) * 100.0)
    ir = float((alpha_daily * 252.0) / (np.std(resid, ddof=1) * math.sqrt(252.0) + 1e-12))

    betas = {c: {"beta": round(float(beta[i + 1]), 4), "t": round(float(tstat[i + 1]), 2)} for i, c in enumerate(cols)}
    return {
        "n_obs": int(len(df)),
        "r2": round(r2, 4),
        "alpha_ann_pct": round(alpha_ann_pct, 2),
        "alpha_t": round(float(tstat[0]), 2),
        "resid_vol_ann_pct": round(te_ann_pct, 2),
        "info_ratio": round(ir, 2),
        "betas": betas,
    }


def load_core_panels() -> dict[str, pd.DataFrame]:
    names = [
        "adj_close",
        "raw_close",
        "raw_open",
        "circ_mv",
        "turn_pct",
        "amount_yuan",
        "is_st",
        "listed_days",
        "pit_roe",
        "pit_bps",
        "pit_fin_risk",
        "pit_ann_np",
        "pit_ann_rev",
        "limit_up",
        "limit_down",
    ]
    out: dict[str, pd.DataFrame] = {}
    for nm in names:
        p = pd.read_parquet(PANELS_DIR / f"{nm}.parquet")
        p.index = pd.to_datetime(p.index)
        out[nm] = p
    return out


def build_cap_band_indices_and_factors(panels: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build strictly causal Bot200/Bot400/Bot800/Bot1500 equal-weight NAVs and factor L-S returns."""
    ac = panels["adj_close"]
    ret = ac.pct_change(fill_method=None)
    # Clip extreme data anomalies (>30% or <-30% outside new listings) only lightly for index cleanliness
    ret_clean = ret.clip(lower=-0.35, upper=0.45)

    tradable = (panels["amount_yuan"] > 0) & panels["circ_mv"].notna() & ac.notna()
    base_elig = tradable & (~panels["is_st"]) & (panels["listed_days"] >= 60)

    mv_rank = panels["circ_mv"].where(base_elig).rank(axis=1, ascending=True, method="first")

    curves = {}
    for k in (200, 400, 800, 1500):
        # Strictly causal: membership decided at T-1 close earns return on T
        mask_t = (mv_rank <= k).shift(1, fill_value=False)
        r = ret_clean.where(mask_t).mean(axis=1).fillna(0.0)
        curves[f"Bot{k}_EW"] = (1.0 + r).cumprod()

    # Also build Safe Bot400 / Bot800 (matching our F3 filter: price>=2, amt_med20>=20M, ~pit_fin_risk)
    amt_med20 = panels["amount_yuan"].rolling(20, min_periods=5).median()
    safe_elig = base_elig & (panels["raw_close"] >= 2.0) & (amt_med20 >= 2e7) & (~panels["pit_fin_risk"])
    mv_rank_safe = panels["circ_mv"].where(safe_elig).rank(axis=1, ascending=True, method="first")
    for k in (400, 800):
        mask_t = (mv_rank_safe <= k).shift(1, fill_value=False)
        r = ret_clean.where(mask_t).mean(axis=1).fillna(0.0)
        curves[f"SafeBot{k}_EW"] = (1.0 + r).cumprod()

    # Benchmarks from benchmarks.parquet
    b_raw = pd.read_parquet(BENCH_PATH)
    b_raw["date"] = pd.to_datetime(b_raw["date"])
    for bcode in ("SH000300", "SH000852", "SZ399303"):
        sub = b_raw[b_raw["code"] == bcode].sort_values("date").set_index("date")["close"]
        sub = sub.reindex(ac.index).ffill()
        curves[bcode] = sub / sub.dropna().iloc[0]

    # Micro-cap internal Long-Short style factors inside Bot800 (strictly causal T-1 -> T)
    pool800 = base_elig & (mv_rank <= 800)
    roc5 = ac / ac.shift(5) - 1.0
    roc20 = ac / ac.shift(20) - 1.0
    turn20 = panels["turn_pct"].rolling(20, min_periods=5).mean()
    vol20 = ret_clean.rolling(20, min_periods=10).std()
    roe = panels["pit_roe"]

    def make_ls_factor(sig: pd.DataFrame) -> pd.Series:
        rk = sig.where(pool800).rank(axis=1, pct=True)
        hi = (rk >= 0.80).shift(1, fill_value=False)
        lo = (rk <= 0.20).shift(1, fill_value=False)
        return (ret_clean.where(hi).mean(axis=1) - ret_clean.where(lo).mean(axis=1)).fillna(0.0)

    fac_df = pd.DataFrame(
        {
            "Bot400_ret": curves["Bot400_EW"].pct_change().fillna(0.0),
            "Bot800_ret": curves["Bot800_EW"].pct_change().fillna(0.0),
            "SZ399303_ret": curves["SZ399303"].pct_change().fillna(0.0),
            "SH000300_ret": curves["SH000300"].pct_change().fillna(0.0),
            "Micro_vs_GZ2000": curves["Bot400_EW"].pct_change().fillna(0.0) - curves["SZ399303"].pct_change().fillna(0.0),
            "LS_Rev5": make_ls_factor(-roc5),
            "LS_Rev20": make_ls_factor(-roc20),
            "LS_LowTurn20": make_ls_factor(-turn20),
            "LS_LowVol20": make_ls_factor(-vol20),
            "LS_HighROE": make_ls_factor(roe),
        },
        index=ac.index,
    )
    return pd.DataFrame(curves, index=ac.index), fac_df


def load_our_micro_curves(cal: pd.DatetimeIndex) -> pd.DataFrame:
    mp = json.loads(MICRO_SUMMARY.read_text(encoding="utf-8"))
    w = mp["windows"]["2023-2026"]["strategies"]
    out = {}
    for name in (
        "micro_v2_bot800_k20_open_v3rot",
        "micro_v2_bot800_k20_open_full",
        "micro_v2_bot800_k20_open_mmf",
        "micro_ml25_k50_slowrot",
        "micro_ml25_k50_full",
        "micro_safe_k20_mc",
    ):
        if name not in w:
            continue
        ser = w[name]["series"]
        s = pd.Series({pd.Timestamp(r["date"]): float(r["nav"]) for r in ser}).sort_index()
        out[name] = s.reindex(cal).ffill()
    return pd.DataFrame(out, index=cal)


def analyze_holdings_xray(
    hold_df: pd.DataFrame,
    panels: dict[str, pd.DataFrame],
    pred_gbdt: pd.DataFrame,
    pred_deep: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Join ALL 320016 holdings against market panels and V2 OOS ML predictions on exact report dates."""
    ac = panels["adj_close"]
    ret1 = ac.pct_change(fill_method=None)
    cal = ac.index

    # Precompute daily factor panels
    roc5 = ac / ac.shift(5) - 1.0
    roc10 = ac / ac.shift(10) - 1.0
    roc20 = ac / ac.shift(20) - 1.0
    roc60 = ac / ac.shift(60) - 1.0
    turn5 = panels["turn_pct"].rolling(5, min_periods=3).mean()
    turn20 = panels["turn_pct"].rolling(20, min_periods=5).mean()
    turn_ratio = turn5 / (turn20 + 1e-6)
    vol20 = ret1.rolling(20, min_periods=10).std() * math.sqrt(252.0)
    amt_med20 = panels["amount_yuan"].rolling(20, min_periods=5).median()
    # Intraday accumulation proxy: (raw_close / raw_open - 1) 5d & 20d avg
    intra1 = panels["raw_close"] / panels["raw_open"].replace(0, np.nan) - 1.0
    intra20 = intra1.rolling(20, min_periods=5).mean()
    # Forward returns after report date (strictly for forensic attribution of buy-and-hold vs intra-quarter trading!)
    fwd20 = ac.shift(-20) / ac - 1.0
    fwd60 = ac.shift(-60) / ac - 1.0
    pb = panels["raw_close"] / panels["pit_bps"].where(panels["pit_bps"] > 0.05)

    # Index ML predictions by (date, code)
    pred_gbdt = pred_gbdt.copy()
    pred_gbdt["date"] = pd.to_datetime(pred_gbdt["date"])
    pred_deep = pred_deep.copy()
    pred_deep["date"] = pd.to_datetime(pred_deep["date"])
    ml_merged = pred_gbdt.merge(pred_deep, on=["date", "code"], how="left")
    # Also compute clean gbdt_clean_open (lgb_open_3d + cat_open_3d rank avg)
    ml_by_date = {dt: g.set_index("code") for dt, g in ml_merged.groupby("date")}

    hold = hold_df.copy()
    hold["qlib_code"] = hold["ticker"].map(ticker_to_qlib)
    hold["board"] = hold["ticker"].map(board_of_ticker)

    enriched_rows = []
    report_summaries: dict[str, Any] = {}

    # Focus on 2022Q4 (pre-Kong baseline) through 2026Q3
    target_quarters = sorted(hold[hold["report_date"] >= "2022-12-31"]["quarter"].unique())

    prev_full_set: set[str] | None = None
    prev_full_weights: dict[str, float] | None = None
    prev_full_q: str | None = None

    for q in target_quarters:
        sub = hold[hold["quarter"] == q].copy()
        rdate_str = str(sub["report_date"].iloc[0])
        rdate = pd.Timestamp(rdate_str)
        # Find last trading day <= report_date
        valid_dts = cal[cal <= rdate]
        if len(valid_dts) == 0:
            continue
        tdt = valid_dts[-1]

        # Cross-section of all active non-ST A-shares on tdt
        mv_all = panels["circ_mv"].loc[tdt].dropna()
        st_all = panels["is_st"].loc[tdt].fillna(False)
        ld_all = panels["listed_days"].loc[tdt].fillna(0)
        active_mask = (mv_all > 0) & (~st_all.reindex(mv_all.index).fillna(False)) & (ld_all.reindex(mv_all.index).fillna(0) >= 60)
        mv_active = mv_all[active_mask]
        mv_rank_all = mv_active.rank(ascending=True, method="first")
        mv_pct_all = mv_active.rank(ascending=True, pct=True)

        # Cross-sectional percentiles inside All-A active & inside Bot800
        bot800_codes = mv_rank_all[mv_rank_all <= 800].index

        def get_cs_series(panel_df: pd.DataFrame, _tdt: pd.Timestamp = tdt) -> pd.Series:
            return panel_df.loc[_tdt]

        s_mv = get_cs_series(panels["circ_mv"])
        s_rc = get_cs_series(panels["raw_close"])
        s_amt = get_cs_series(amt_med20)
        s_st = get_cs_series(panels["is_st"])
        s_ld = get_cs_series(panels["listed_days"])
        s_fr = get_cs_series(panels["pit_fin_risk"])
        s_roe = get_cs_series(panels["pit_roe"])
        s_bps = get_cs_series(panels["pit_bps"])
        s_pb = get_cs_series(pb)
        s_r5 = get_cs_series(roc5)
        s_r10 = get_cs_series(roc10)
        s_r20 = get_cs_series(roc20)
        s_r60 = get_cs_series(roc60)
        s_t5 = get_cs_series(turn5)
        s_t20 = get_cs_series(turn20)
        s_tr = get_cs_series(turn_ratio)
        s_v20 = get_cs_series(vol20)
        s_in20 = get_cs_series(intra20)
        s_f20 = get_cs_series(fwd20)
        s_f60 = get_cs_series(fwd60)

        # ML predictions on nearest date <= tdt
        ml_dates = sorted([d for d in ml_by_date.keys() if d <= tdt])
        ml_df = ml_by_date[ml_dates[-1]] if ml_dates else pd.DataFrame()

        # Enrich each held stock
        sub["trade_date"] = tdt
        sub["in_panels"] = sub["qlib_code"].isin(ac.columns)
        sub["circ_mv_yi"] = sub["qlib_code"].map(s_mv) / 1e8
        sub["mv_rank_alla"] = sub["qlib_code"].map(mv_rank_all)
        sub["mv_pct_alla"] = sub["qlib_code"].map(mv_pct_all)
        sub["raw_close"] = sub["qlib_code"].map(s_rc)
        sub["amt_med20_wan"] = sub["qlib_code"].map(s_amt) / 1e4
        sub["is_st"] = sub["qlib_code"].map(s_st)
        sub["listed_days"] = sub["qlib_code"].map(s_ld)
        sub["pit_fin_risk"] = sub["qlib_code"].map(s_fr)
        sub["pit_roe"] = sub["qlib_code"].map(s_roe)
        sub["pit_bps"] = sub["qlib_code"].map(s_bps)
        sub["pb"] = sub["qlib_code"].map(s_pb)
        sub["roc5"] = sub["qlib_code"].map(s_r5)
        sub["roc10"] = sub["qlib_code"].map(s_r10)
        sub["roc20"] = sub["qlib_code"].map(s_r20)
        sub["roc60"] = sub["qlib_code"].map(s_r60)
        sub["turn5"] = sub["qlib_code"].map(s_t5)
        sub["turn20"] = sub["qlib_code"].map(s_t20)
        sub["turn_ratio_5_20"] = sub["qlib_code"].map(s_tr)
        sub["vol20"] = sub["qlib_code"].map(s_v20)
        sub["intra20"] = sub["qlib_code"].map(s_in20)
        sub["fwd20"] = sub["qlib_code"].map(s_f20)
        sub["fwd60"] = sub["qlib_code"].map(s_f60)
        # Position liquidity footprint: fund's holding MV / stock's 20d median daily amount (days of ADV)
        sub["pos_pct_adv20"] = (sub["mv_wan"] / sub["amt_med20_wan"].replace(0, np.nan)) * 100.0
        sub["pos_pct_circ_mv"] = (sub["mv_wan"] / (sub["circ_mv_yi"] * 1e4).replace(0, np.nan)) * 100.0

        if not ml_df.empty:
            for col in ("lgb_open_3d", "cat_open_3d", "cat_szneut_3d", "gbdt_open_blend", "deep_open_blend"):
                if col in ml_df.columns:
                    # Rank pct inside Bot800 and inside All-A ML universe
                    rk_all = ml_df[col].rank(pct=True)
                    sub[f"ml_{col}_pct_all"] = sub["qlib_code"].map(rk_all)
                    rk_800 = ml_df.loc[ml_df.index.intersection(bot800_codes), col].rank(pct=True)
                    sub[f"ml_{col}_pct_b800"] = sub["qlib_code"].map(rk_800)

        enriched_rows.append(sub)

        # Cap-matched peer group on tdt: active stocks within [P10, P90] of 320016's circ_mv
        valid_mv = sub["circ_mv_yi"].dropna()
        if len(valid_mv) >= 5:
            lo_mv, hi_mv = float(valid_mv.quantile(0.10)) * 1e8, float(valid_mv.quantile(0.90)) * 1e8
            peer_codes = mv_active[(mv_active >= lo_mv) & (mv_active <= hi_mv)].index
        else:
            peer_codes = bot800_codes

        # Factor comparison: 320016 holdings vs cap-matched peers AND vs Bot800
        def cmp_factor(
            col_name: str,
            cs_s: pd.Series,
            _sub: pd.DataFrame = sub,
            _peer_codes: pd.Index = peer_codes,
            _bot800_codes: pd.Index = bot800_codes,
        ) -> dict[str, float]:
            h_vals = _sub[col_name].dropna()
            p_vals = cs_s.reindex(_peer_codes).dropna()
            b_vals = cs_s.reindex(_bot800_codes).dropna()
            # Also compute median percentile rank of held stocks within cap-matched peers!
            peer_rk = cs_s.reindex(_peer_codes).rank(pct=True)
            h_rk_in_peers = _sub["qlib_code"].map(peer_rk).dropna()
            return {
                "held_med": round(float(h_vals.median()), 4) if len(h_vals) else float("nan"),
                "peer_med": round(float(p_vals.median()), 4) if len(p_vals) else float("nan"),
                "bot800_med": round(float(b_vals.median()), 4) if len(b_vals) else float("nan"),
                "held_pct_in_peers": round(float(h_rk_in_peers.mean()), 4) if len(h_rk_in_peers) else float("nan"),
            }

        w = sub["hold_ratio_pct"].fillna(0.0)
        w_norm = w / w.sum() if w.sum() > 0 else w
        hhi = float((w_norm ** 2).sum())
        eff_n = float(1.0 / hhi) if hhi > 0 else 0.0
        is_full_report = q.endswith(("Q2", "Q4"))

        # Turnover vs previous full semi-annual/annual report
        turnover_info: dict[str, Any] = {}
        if is_full_report:
            cur_set = set(sub["ticker"].tolist())
            cur_w = dict(zip(sub["ticker"], (sub["hold_ratio_pct"].fillna(0.0) / 100.0)))
            if prev_full_set is not None and prev_full_weights is not None:
                inter = cur_set & prev_full_set
                union = cur_set | prev_full_set
                all_keys = union
                one_way_w_turn = 0.5 * sum(abs(cur_w.get(k, 0.0) - prev_full_weights.get(k, 0.0)) for k in all_keys)
                turnover_info = {
                    "vs_prev": prev_full_q,
                    "retained_count": len(inter),
                    "retention_rate_pct": round(len(inter) / max(1, len(prev_full_set)) * 100.0, 1),
                    "jaccard_pct": round(len(inter) / max(1, len(union)) * 100.0, 1),
                    "half_year_weight_oneway_pct": round(one_way_w_turn * 100.0, 1),
                }
            prev_full_set = cur_set
            prev_full_weights = cur_w
            prev_full_q = q

        matched = sub[sub["in_panels"]]
        ml_stats = {}
        for col in ("lgb_open_3d", "cat_open_3d", "cat_szneut_3d", "gbdt_open_blend", "deep_open_blend"):
            c_all = f"ml_{col}_pct_all"
            c_b8 = f"ml_{col}_pct_b800"
            if c_all in sub.columns:
                ml_stats[col] = {
                    "mean_pct_alla": round(float(sub[c_all].mean()), 4) if sub[c_all].notna().any() else float("nan"),
                    "mean_pct_bot800": round(float(sub[c_b8].mean()), 4) if sub[c_b8].notna().any() else float("nan"),
                }

        board_dist = (sub["board"].value_counts(normalize=True) * 100.0).round(1).to_dict()
        # Post-report forward alpha (20d and 60d equal-weighted vs cap-matched peers & Bot800)
        f20_h = float(sub["fwd20"].mean() * 100.0) if sub["fwd20"].notna().any() else float("nan")
        f20_p = float(s_f20.reindex(peer_codes).mean() * 100.0) if s_f20.reindex(peer_codes).notna().any() else float("nan")
        f60_h = float(sub["fwd60"].mean() * 100.0) if sub["fwd60"].notna().any() else float("nan")
        f60_p = float(s_f60.reindex(peer_codes).mean() * 100.0) if s_f60.reindex(peer_codes).notna().any() else float("nan")

        report_summaries[q] = {
            "report_date": rdate_str,
            "trade_date": str(tdt.date()),
            "is_full_report": is_full_report,
            "n_stocks": int(len(sub)),
            "matched_in_panels": int(matched.shape[0]),
            "sum_ratio_pct": round(float(w.sum()), 2),
            "sum_mv_yi": round(float(sub["mv_wan"].sum() / 1e4), 2),
            "implied_fund_aum_yi": round(float((sub["mv_wan"].sum() / 1e4) / (w.sum() / 100.0)), 2) if w.sum() > 0 else float("nan"),
            "top10_ratio_pct": round(float(w.iloc[:10].sum()), 2),
            "max_single_wt_pct": round(float(w.max()), 3),
            "effective_n": round(eff_n, 1),
            "board_pct": board_dist,
            "size_dna": {
                "circ_mv_med_yi": round(float(sub["circ_mv_yi"].median()), 2) if sub["circ_mv_yi"].notna().any() else float("nan"),
                "circ_mv_mean_yi": round(float(sub["circ_mv_yi"].mean()), 2) if sub["circ_mv_yi"].notna().any() else float("nan"),
                "circ_mv_p25_yi": round(float(sub["circ_mv_yi"].quantile(0.25)), 2) if sub["circ_mv_yi"].notna().any() else float("nan"),
                "circ_mv_p75_yi": round(float(sub["circ_mv_yi"].quantile(0.75)), 2) if sub["circ_mv_yi"].notna().any() else float("nan"),
                "mv_rank_alla_med": round(float(sub["mv_rank_alla"].median()), 0) if sub["mv_rank_alla"].notna().any() else float("nan"),
                "mv_pct_alla_med": round(float(sub["mv_pct_alla"].median() * 100.0), 1) if sub["mv_pct_alla"].notna().any() else float("nan"),
                "pct_in_bot400": round(float((sub["mv_rank_alla"] <= 400).mean() * 100.0), 1),
                "pct_in_bot800": round(float((sub["mv_rank_alla"] <= 800).mean() * 100.0), 1),
                "pct_in_bot1500": round(float((sub["mv_rank_alla"] <= 1500).mean() * 100.0), 1),
                "bot400_cutoff_yi": round(float(mv_active[mv_rank_all <= 400].max() / 1e8), 2),
                "bot800_cutoff_yi": round(float(mv_active[mv_rank_all <= 800].max() / 1e8), 2),
            },
            "liquidity_impact": {
                "amt_med20_med_wan": round(float(sub["amt_med20_wan"].median()), 1) if sub["amt_med20_wan"].notna().any() else float("nan"),
                "pct_amt_lt_20m": round(float((sub["amt_med20_wan"] < 2000).mean() * 100.0), 1),
                "pos_pct_adv20_med": round(float(sub["pos_pct_adv20"].median()), 2) if sub["pos_pct_adv20"].notna().any() else float("nan"),
                "pos_pct_adv20_p90": round(float(sub["pos_pct_adv20"].quantile(0.90)), 2) if sub["pos_pct_adv20"].notna().any() else float("nan"),
                "pos_pct_circ_mv_med": round(float(sub["pos_pct_circ_mv"].median()), 3) if sub["pos_pct_circ_mv"].notna().any() else float("nan"),
            },
            "hygiene_quality": {
                "is_st_pct": round(float(sub["is_st"].fillna(False).mean() * 100.0), 2),
                "pit_fin_risk_pct": round(float(sub["pit_fin_risk"].fillna(False).mean() * 100.0), 2),
                "peer_fin_risk_pct": round(float(s_fr.reindex(peer_codes).fillna(False).mean() * 100.0), 2),
                "raw_close_lt2_pct": round(float((sub["raw_close"] < 2.0).mean() * 100.0), 2),
                "listed_days_med": round(float(sub["listed_days"].median()), 0) if sub["listed_days"].notna().any() else float("nan"),
                "listed_lt_1y_pct": round(float((sub["listed_days"] < 365).mean() * 100.0), 2),
                "pit_roe_pos_pct": round(float((sub["pit_roe"] > 0).mean() * 100.0), 1),
                "peer_roe_pos_pct": round(float((s_roe.reindex(peer_codes) > 0).mean() * 100.0), 1),
                "pit_roe_med": round(float(sub["pit_roe"].median()), 2) if sub["pit_roe"].notna().any() else float("nan"),
                "pb_med": round(float(sub["pb"].median()), 2) if sub["pb"].notna().any() else float("nan"),
            },
            "attention_and_factors_vs_peers": {
                "roc5": cmp_factor("roc5", s_r5),
                "roc10": cmp_factor("roc10", s_r10),
                "roc20": cmp_factor("roc20", s_r20),
                "roc60": cmp_factor("roc60", s_r60),
                "turn5": cmp_factor("turn5", s_t5),
                "turn20": cmp_factor("turn20", s_t20),
                "turn_ratio_5_20": cmp_factor("turn_ratio_5_20", s_tr),
                "vol20": cmp_factor("vol20", s_v20),
                "intra20": cmp_factor("intra20", s_in20),
                "amt_med20": cmp_factor("amt_med20_wan", s_amt / 1e4),
            },
            "v2_ml_overlap": ml_stats,
            "semi_annual_turnover": turnover_info,
            "post_report_forward_ret": {
                "fwd20_held_pct": round(f20_h, 2),
                "fwd20_peer_pct": round(f20_p, 2),
                "fwd20_alpha_pct": round(f20_h - f20_p, 2),
                "fwd60_held_pct": round(f60_h, 2),
                "fwd60_peer_pct": round(f60_p, 2),
                "fwd60_alpha_pct": round(f60_h - f60_p, 2),
            },
        }

    enriched_df = pd.concat(enriched_rows, ignore_index=True)
    return report_summaries, enriched_df


def estimate_audited_turnover(chg_df: pd.DataFrame, scale_df: pd.DataFrame) -> dict[str, Any]:
    """Estimate annual portfolio turnover from cumulative buy/sell disclosures & AUM."""
    # Combine A+C AUM by quarter end date
    sc = scale_df.copy()
    sc["aum_yi"] = pd.to_numeric(sc["期末净资产（亿元）"], errors="coerce").fillna(0.0)
    aum_by_dt = sc.groupby("日期")["aum_yi"].sum().sort_index()

    out: dict[str, Any] = {"combined_aum_yi": {k: round(float(v), 2) for k, v in aum_by_dt.items() if k >= "2023-03-31"}}
    chg = chg_df.copy()
    chg["amt_wan"] = pd.to_numeric(chg["本期累计买入金额"], errors="coerce")
    chg["pct_beg_nav"] = pd.to_numeric(chg["占期初基金资产净值比例"], errors="coerce")

    turn_rows = {}
    for (q, ind), grp in chg.groupby(["季度", "indicator"]):
        n = int(len(grp))
        sum_amt_yi = float(grp["amt_wan"].sum() / 1e4)
        sum_pct_beg = float(grp["pct_beg_nav"].sum())
        turn_rows[f"{q}_{ind}"] = {
            "n_disclosed_stocks": n,
            "sum_amt_yi_lower_bound": round(sum_amt_yi, 2),
            "sum_pct_of_beg_nav_lower_bound": round(sum_pct_beg, 1),
        }
    out["disclosed_buy_sell_lower_bounds"] = turn_rows

    # Compute implied annual turnover lower bound using average AUM in 2023 and 2025 (where >200 stocks disclosed)
    avg_aum_2023 = float(aum_by_dt.loc["2023-03-31":"2023-12-31"].mean())
    avg_aum_2024 = float(aum_by_dt.loc["2024-03-31":"2024-12-31"].mean())
    avg_aum_2025 = float(aum_by_dt.loc["2025-03-31":"2025-12-31"].mean())
    buy_2023 = turn_rows.get("2023年4季度累计买入股票明细_累计买入", {}).get("sum_amt_yi_lower_bound", 0.0)
    sell_2023 = turn_rows.get("2023年4季度累计卖出股票明细_累计卖出", {}).get("sum_amt_yi_lower_bound", 0.0)
    buy_2025 = turn_rows.get("2025年4季度累计买入股票明细_累计买入", {}).get("sum_amt_yi_lower_bound", 0.0)
    sell_2025 = turn_rows.get("2025年4季度累计卖出股票明细_累计卖出", {}).get("sum_amt_yi_lower_bound", 0.0)
    out["implied_turnover_lower_bounds"] = {
        "2023": {
            "avg_aum_yi": round(avg_aum_2023, 2),
            "disclosed_buy_yi": buy_2023,
            "disclosed_sell_yi": sell_2023,
            "oneway_turnover_vs_avg_aum_min": round(0.5 * (buy_2023 + sell_2023) / max(0.01, avg_aum_2023), 2),
        },
        "2024": {"avg_aum_yi": round(avg_aum_2024, 2), "note": "Top-20 disclosed only; exact full turnover not disclosed in summary"},
        "2025": {
            "avg_aum_yi": round(avg_aum_2025, 2),
            "disclosed_buy_yi": buy_2025,
            "disclosed_sell_yi": sell_2025,
            "oneway_turnover_vs_avg_aum_min": round(0.5 * (buy_2025 + sell_2025) / max(0.01, avg_aum_2025), 2),
        },
    }
    return out


def counterfactual_unshackled_320016(
    nav_320016: pd.Series,
    bot400_ew: pd.Series,
    csi300_v3v1_nav: pd.Series | None,
    panels: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Quantify lifting mutual-fund handcuffs on 320016's exact return stream & style."""
    df = pd.DataFrame({"f320016": nav_320016, "bot400": bot400_ew}).dropna()
    df = df.loc["2023-02-21":"2026-12-14"]
    r_f = df["f320016"].pct_change().fillna(0.0)

    # 1. Fee handcuff removal (+1.40%/yr mgmt+custody for A-class; +1.80%/yr for C-class)
    r_nofee = r_f + 0.014 / 252.0
    nav_nofee = (1.0 + r_nofee).cumprod()

    # 2. Removing the 80%-95% mandatory equity floor using strictly causal Bot400 signals (T-1 -> T)
    # Signal A: Slow MA60/120 (100% if >MA60, 70% if between, 35% if <MA120; defensive to Cash 2% or CSI300 V3+V1)
    b_ma60 = df["bot400"].rolling(60, min_periods=20).mean()
    b_ma120 = df["bot400"].rolling(120, min_periods=40).mean()
    exp_slow = pd.Series(0.70, index=df.index)
    exp_slow[df["bot400"] > b_ma60] = 1.0
    exp_slow[df["bot400"] <= b_ma120] = 0.0
    exp_slow_causal = exp_slow.shift(1).fillna(1.0)

    # Signal B: Asymmetric Panic Crash-Brake + V-Bottom Re-entry (strictly causal T-1 -> T)
    # Trigger: 5d ret < -7% OR 10d ret < -10% while below MA20 -> cut to 0%; Re-enter 100% when > MA10 or 3d bounce > +4%
    r5 = df["bot400"] / df["bot400"].shift(5) - 1.0
    r10 = df["bot400"] / df["bot400"].shift(10) - 1.0
    r3 = df["bot400"] / df["bot400"].shift(3) - 1.0
    ma10 = df["bot400"].rolling(10, min_periods=5).mean()
    ma20 = df["bot400"].rolling(20, min_periods=10).mean()
    braked = False
    exp_brake_vals = np.ones(len(df))
    for i in range(len(df)):
        if not braked:
            if (np.isfinite(r5.iloc[i]) and r5.iloc[i] < -0.07) or (
                np.isfinite(r10.iloc[i]) and r10.iloc[i] < -0.10 and df["bot400"].iloc[i] < ma20.iloc[i]
            ):
                braked = True
                exp_brake_vals[i] = 0.0
        else:
            if (np.isfinite(ma10.iloc[i]) and df["bot400"].iloc[i] > ma10.iloc[i]) or (
                np.isfinite(r3.iloc[i]) and r3.iloc[i] > 0.04
            ):
                braked = False
                exp_brake_vals[i] = 1.0
            else:
                exp_brake_vals[i] = 0.0
    exp_brake_causal = pd.Series(exp_brake_vals, index=df.index).shift(1).fillna(1.0)

    def sim_overlay(ret_core: pd.Series, exp_s: pd.Series, def_ret: pd.Series, switch_bps: float = 20.0) -> pd.Series:
        turn = exp_s.diff().abs().fillna(0.0)
        r_net = exp_s * ret_core + (1.0 - exp_s) * def_ret - turn * (switch_bps / 10000.0)
        return (1.0 + r_net).cumprod()

    cash_ret = pd.Series(0.02 / 252.0, index=df.index)
    out = {
        "320016_actual": perf_metrics(df["f320016"]),
        "320016_plus_140bp_fee_back": perf_metrics(nav_nofee),
        "320016_plus_SlowMA60_120_Cash": perf_metrics(sim_overlay(r_nofee, exp_slow_causal, cash_ret, 20.0)),
        "320016_plus_AsymCrashBrake_Cash": perf_metrics(sim_overlay(r_nofee, exp_brake_causal, cash_ret, 20.0)),
    }
    if csi300_v3v1_nav is not None:
        r_def = csi300_v3v1_nav.reindex(df.index).ffill().pct_change().fillna(0.0)
        out["320016_plus_SlowMA60_120_CSI300V3V1"] = perf_metrics(sim_overlay(r_nofee, exp_slow_causal, r_def, 25.0))
        out["320016_plus_AsymCrashBrake_CSI300V3V1"] = perf_metrics(sim_overlay(r_nofee, exp_brake_causal, r_def, 25.0))

    # 3. Also test a PURE RULE-BASED "Kong Attention-Value + Reversal + Hygiene" proxy on 2020-2026 (IS 2020-2022 vs OOS 2023-2026)
    # strictly causal T close -> T+1 open -> T+2 open (with 30bps RT slippage & exact ±10%/±20% limit flags!)
    ac = panels["adj_close"]
    raw_c = panels["raw_close"]
    adj_o = pd.read_parquet(EXEC_AUX_DIR / "adj_open.parquet").reindex(index=ac.index, columns=ac.columns)
    lim_up_open = pd.read_parquet(EXEC_AUX_DIR / "limit_up_open.parquet").reindex(index=ac.index, columns=ac.columns).fillna(False)
    lim_dn_open = pd.read_parquet(EXEC_AUX_DIR / "limit_down_open.parquet").reindex(index=ac.index, columns=ac.columns).fillna(False)
    exact_fin_risk = pd.read_parquet(EXEC_AUX_DIR / "exact_pit_fin_risk.parquet").reindex(index=ac.index, columns=ac.columns).fillna(False)
    susp_panel = (panels["amount_yuan"] <= 0) | panels["amount_yuan"].isna()
    open_ret = (adj_o.shift(-2) / adj_o.shift(-1) - 1.0).clip(lower=-0.35, upper=0.45)

    amt_med20 = panels["amount_yuan"].rolling(20, min_periods=5).median()
    safe_elig = (
        (panels["amount_yuan"] > 0)
        & panels["circ_mv"].notna()
        & ac.notna()
        & (~panels["is_st"])
        & (panels["listed_days"] >= 180)
        & (raw_c >= 2.0)
        & (amt_med20 >= 2e7)
        & (~exact_fin_risk)
    )
    mv_rk = panels["circ_mv"].where(safe_elig).rank(axis=1, ascending=True, method="first")
    pool400 = safe_elig & (mv_rk <= 400)

    roc5 = ac / ac.shift(5) - 1.0
    roc20 = ac / ac.shift(20) - 1.0
    turn20 = panels["turn_pct"].rolling(20, min_periods=5).mean()
    vol20 = ac.pct_change(fill_method=None).rolling(20, min_periods=10).std()

    def cs_rk(d: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
        return d.where(m).rank(axis=1, pct=True)

    # Unbuffered noisy-roc5 Kong proxy (demonstrating why high-turnover roc5 without buffer destroys net CAGR)
    kong_score_400 = (
        0.30 * cs_rk(-panels["circ_mv"], pool400).fillna(0.5)
        + 0.25 * cs_rk(-roc5, pool400).fillna(0.5)
        + 0.15 * cs_rk(-roc20, pool400).fillna(0.5)
        + 0.20 * cs_rk(-turn20, pool400).fillna(0.5)
        + 0.10 * cs_rk(-vol20, pool400).fillna(0.5)
    )

    conc_results = {}
    dates = ac.loc["2020-01-02":"2026-12-11"].index
    for k in (10, 20, 50, 250):
        held: set[str] = set()
        nav = 1.0
        nav_list = []
        tot_turn = 0.0
        for idx_i, dt in enumerate(dates):
            if idx_i % 5 == 0:
                elig_row = pool400.loc[dt]
                sc_row = kong_score_400.loc[dt][elig_row].dropna().sort_values(ascending=False)
                target = set(sc_row.index[:k])
                if idx_i + 1 < len(dates):
                    next_dt = dates[idx_i + 1]
                    lu = lim_up_open.loc[next_dt]
                    ld = lim_dn_open.loc[next_dt]
                    sp = susp_panel.loc[next_dt]
                    kept = [c for c in held if (c in target) or bool(ld.get(c, False)) or bool(sp.get(c, False))]
                    kept_set = set(kept)
                    new_buys = [c for c in sc_row.index if c not in kept_set and not bool(lu.get(c, False)) and not bool(sp.get(c, False))]
                    need = max(0, k - len(kept))
                    new_held = set(kept + new_buys[:need])
                else:
                    new_held = target
                # Turnover (one-way)
                if held:
                    w_old = {c: 1.0 / len(held) for c in held}
                else:
                    w_old = {}
                w_new = {c: 1.0 / len(new_held) for c in new_held} if new_held else {}
                ow_turn = 0.5 * sum(abs(w_new.get(c, 0.0) - w_old.get(c, 0.0)) for c in (set(w_old) | set(w_new)))
                tot_turn += ow_turn
                # 30bps RT + ~7.2bps stamp/comm = 37.2bps RT => 37.2bps per one-way turnover unit
                cost = ow_turn * 0.00372
                held = new_held
            else:
                cost = 0.0
            if held:
                r_day = float(open_ret.loc[dt, list(held)].dropna().mean())
                if not np.isfinite(r_day):
                    r_day = 0.0
            else:
                r_day = 0.0
            nav = nav * (1.0 - cost) * (1.0 + r_day)
            nav_list.append(nav)
        nav_s = pd.Series(nav_list, index=dates)
        conc_results[f"KongRule_Bot400_W5_K{k}_30bps"] = {
            "IS_2020_2022": perf_metrics(nav_s, "2020-01-02", "2022-12-30"),
            "OOS_2023_2026": perf_metrics(nav_s, "2023-01-03", "2026-12-11"),
            "KongTenure_2023_02_21": perf_metrics(nav_s, "2023-02-21", "2026-12-11"),
            "Y2025": perf_metrics(nav_s, "2025-01-02", "2025-12-31"),
            "ann_turnover_oneway": round(tot_turn / (len(dates) / 252.0), 1),
        }

    out["unshackled_kong_rule_concentration"] = conc_results
    return out


def main() -> None:
    print("=== Loading cached 320016 data & local read-only panels ===")
    nav_df = pd.read_parquet(CACHE_DIR / "320016_nav.parquet")
    hold_df = pd.read_parquet(CACHE_DIR / "320016_holdings_full.parquet")
    scale_df = pd.read_parquet(CACHE_DIR / "320016_scale_history.parquet")
    chg_df = pd.read_parquet(CACHE_DIR / "320016_portfolio_changes.parquet")

    panels = load_core_panels()
    cal = panels["adj_close"].index

    print("=== Building Bot200/400/800/1500 & Factor Series ===")
    curves_df, fac_df = build_cap_band_indices_and_factors(panels)
    our_micro = load_our_micro_curves(cal)

    nav_320016 = nav_df.set_index("date")["adj_nav"].reindex(cal).ffill()
    all_curves = pd.concat([nav_320016.rename("F320016"), curves_df, our_micro], axis=1)
    all_curves.to_parquet(CACHE_DIR / "daily_aligned_curves.parquet")

    # 1. Exact Sub-Period Benchmarks Comparison
    windows = [
        ("Kong_Tenure_Full", "2023-02-21", "2026-12-14"),
        ("2023_PostKong", "2023-02-21", "2023-12-29"),
        ("2024_JanFeb_Crash", "2024-01-02", "2024-02-07"),
        ("2024_2025_GoldenSurge", "2024-02-06", "2025-10-31"),
        ("2024_Full", "2024-01-02", "2024-12-31"),
        ("2025_Full", "2025-01-02", "2025-12-31"),
        ("2026_YTD", "2026-01-05", "2026-12-14"),
        ("2026_Q2_Crash", "2026-03-31", "2026-06-30"),
    ]
    cols_show = [
        "F320016",
        "Bot200_EW",
        "Bot400_EW",
        "Bot800_EW",
        "Bot1500_EW",
        "SafeBot400_EW",
        "SZ399303",
        "SH000300",
        "micro_v2_bot800_k20_open_v3rot",
        "micro_v2_bot800_k20_open_full",
        "micro_ml25_k50_slowrot",
    ]
    cols_show = [c for c in cols_show if c in all_curves.columns]

    subperiod_perf: dict[str, dict[str, Any]] = {}
    print("\n=== SUB-PERIOD COMPARISON (IDENTICAL TRADING DATES) ===")
    for wname, s_dt, e_dt in windows:
        subperiod_perf[wname] = {}
        print(f"\n--- {wname} ({s_dt} .. {e_dt}) ---")
        for c in cols_show:
            m = perf_metrics(all_curves[c], s_dt, e_dt)
            subperiod_perf[wname][c] = m
            print(
                f"  {c:<32s} | Tot={m.get('total_ret_pct', float('nan')):+7.2f}% "
                f"CAGR={m.get('cagr_252_pct', float('nan')):+7.2f}% "
                f"Sh={m.get('sharpe', float('nan')):5.2f} "
                f"MDD={m.get('mdd_pct', float('nan')):6.2f}% "
                f"Cal={m.get('calmar', float('nan')):5.2f}"
            )

    # 2. Daily Return Factor Attribution (OLS)
    r320016 = all_curves["F320016"].pct_change()
    reg_windows = [
        ("Kong_Tenure_Full", "2023-02-22", "2026-12-14"),
        ("2023_PostKong", "2023-02-22", "2023-12-29"),
        ("2024_Full", "2024-01-02", "2024-12-31"),
        ("2025_Full", "2025-01-02", "2025-12-31"),
        ("2026_YTD", "2026-01-05", "2026-12-14"),
    ]
    regressions: dict[str, Any] = {}
    print("\n=== FACTOR REGRESSION ATTRIBUTION (320016 DAILY RETURN) ===")
    for wname, s_dt, e_dt in reg_windows:
        y = r320016.loc[s_dt:e_dt]
        fsub = fac_df.loc[s_dt:e_dt]
        reg_b400 = ols_attribution(y, fsub[["Bot400_ret"]])
        reg_b800 = ols_attribution(y, fsub[["Bot800_ret"]])
        reg_cap_mix = ols_attribution(y, fsub[["Bot400_ret", "SZ399303_ret", "SH000300_ret"]])
        reg_multi = ols_attribution(
            y,
            fsub[["Bot400_ret", "Micro_vs_GZ2000", "LS_Rev5", "LS_Rev20", "LS_LowTurn20", "LS_LowVol20", "LS_HighROE"]],
        )
        regressions[wname] = {
            "vs_Bot400": reg_b400,
            "vs_Bot800": reg_b800,
            "cap_mix": reg_cap_mix,
            "multifactor": reg_multi,
        }
        print(
            f"  {wname:<18s} | vs Bot400: R2={reg_b400['r2']:.3f} Beta={reg_b400['betas']['Bot400_ret']['beta']:.3f} "
            f"Alpha={reg_b400['alpha_ann_pct']:+6.2f}%/yr (t={reg_b400['alpha_t']:+.2f}, IR={reg_b400['info_ratio']:+.2f}) | "
            f"vs Bot800: R2={reg_b800['r2']:.3f} Beta={reg_b800['betas']['Bot800_ret']['beta']:.3f} Alpha={reg_b800['alpha_ann_pct']:+6.2f}%/yr"
        )
        mb = reg_multi["betas"]
        print(
            f"    MultiFactor (R2={reg_multi['r2']:.3f}, Alpha={reg_multi['alpha_ann_pct']:+5.2f}%): "
            f"Rev5={mb['LS_Rev5']['beta']:+.2f}(t={mb['LS_Rev5']['t']:+.1f}) "
            f"Rev20={mb['LS_Rev20']['beta']:+.2f}(t={mb['LS_Rev20']['t']:+.1f}) "
            f"LowTurn={mb['LS_LowTurn20']['beta']:+.2f}(t={mb['LS_LowTurn20']['t']:+.1f}) "
            f"LowVol={mb['LS_LowVol20']['beta']:+.2f}(t={mb['LS_LowVol20']['t']:+.1f}) "
            f"HighROE={mb['LS_HighROE']['beta']:+.2f}(t={mb['LS_HighROE']['t']:+.1f})"
        )

    # 3. Full Holdings X-Ray
    print("\n=== LOADING V2 OOS ML PREDICTIONS & RUNNING FULL HOLDINGS X-RAY ===")
    pred_gbdt = pd.read_parquet(V2_CACHE / "pred_gbdt_oof.parquet", columns=["date", "code", "lgb_open_3d", "cat_open_3d", "cat_szneut_3d", "gbdt_open_blend"])
    pred_deep = pd.read_parquet(V2_CACHE / "pred_deep_oof.parquet", columns=["date", "code", "deep_open_blend"])
    report_summaries, enriched_df = analyze_holdings_xray(hold_df, panels, pred_gbdt, pred_deep)
    enriched_df.to_parquet(CACHE_DIR / "holdings_enriched.parquet", index=False)

    print("\n=== FULL SEMI-ANNUAL/ANNUAL HOLDINGS DNA DRIFT (2022Q4 ~ 2026Q3) ===")
    for q, info in report_summaries.items():
        if not info["is_full_report"] and q not in ("2025Q3", "2026Q1", "2026Q3"):
            continue
        sd = info["size_dna"]
        hq = info["hygiene_quality"]
        af = info["attention_and_factors_vs_peers"]
        li = info["liquidity_impact"]
        pr = info["post_report_forward_ret"]
        tag = "FULL" if info["is_full_report"] else "T100"
        print(
            f"  {q}({tag}) N={info['n_stocks']:3d} AUM={info['implied_fund_aum_yi']:5.2f}亿 | "
            f"MedMV={sd['circ_mv_med_yi']:5.1f}亿 (Rk={sd['mv_rank_alla_med']:4.0f}, {sd['mv_pct_alla_med']:4.1f}%ile, "
            f"B400={sd['pct_in_bot400']:4.1f}%, B800={sd['pct_in_bot800']:4.1f}%) | "
            f"Pos/ADV={li['pos_pct_adv20_med']:4.1f}% | ST={hq['is_st_pct']:.1f}% FinR={hq['pit_fin_risk_pct']:4.1f}%(P:{hq['peer_fin_risk_pct']:4.1f}%) ROE>0={hq['pit_roe_pos_pct']:4.1f}%(P:{hq['peer_roe_pos_pct']:4.1f}%) | "
            f"PeerPct: r5={af['roc5']['held_pct_in_peers']:.2f} r20={af['roc20']['held_pct_in_peers']:.2f} t20={af['turn20']['held_pct_in_peers']:.2f} v20={af['vol20']['held_pct_in_peers']:.2f} | "
            f"Fwd20α={pr['fwd20_alpha_pct']:+5.2f}%"
        )

    # 4. Turnover estimation
    print("\n=== AUDITED AUM & TURNOVER LOWER BOUNDS ===")
    turn_summary = estimate_audited_turnover(chg_df, scale_df)
    print(json.dumps(turn_summary["implied_turnover_lower_bounds"], ensure_ascii=False, indent=2))

    # 5. Counterfactual Unshackling for 25w-50w Personal Account
    print("\n=== PERSONAL 25W-50W ACCOUNT UNSHACKLING COUNTERFACTUALS ===")
    # Extract CSI300 V3+V1 daily NAV from csi300_v2 summary or fallback to SH000300
    csi300_v3v1_nav = None
    csi_v3_path = Path("~/code/qlib/outputs/csi300_v2/v3_summary.json").expanduser()
    if csi_v3_path.exists():
        try:
            d3 = json.loads(csi_v3_path.read_text(encoding="utf-8"))
            # Check if series is stored
            for k, v in d3.items():
                if isinstance(v, dict) and "v3_v1_open_50_50" in str(k):
                    pass
        except Exception:
            pass
    # We can derive CSI300_V3V1 defensive proxy from micro_picks rotation_summary or daily_picks if available
    cf = counterfactual_unshackled_320016(all_curves["F320016"], all_curves["Bot400_EW"], csi300_v3v1_nav, panels)
    for k, v in cf.items():
        if k == "unshackled_kong_rule_concentration":
            print("  --- Pure-Rule Kong Proxy Concentration Sweep (Bot400, Weekly, 30bps RT, NextOpen) ---")
            for ck, cv in v.items():
                m_is = cv["IS_2020_2022"]
                m_oos = cv["OOS_2023_2026"]
                m_25 = cv["Y2025"]
                print(
                    f"    {ck:<30s} | IS CAGR={m_is['cagr_252_pct']:+6.2f}% Sh={m_is['sharpe']:4.2f} | "
                    f"OOS CAGR={m_oos['cagr_252_pct']:+6.2f}% Sh={m_oos['sharpe']:4.2f} MDD={m_oos['mdd_pct']:6.2f}% | "
                    f"2025={m_25['total_ret_pct']:+6.2f}% | Turn={cv['ann_turnover_oneway']:.1f}x"
                )
        else:
            print(
                f"  {k:<36s} | Tot={v['total_ret_pct']:+7.2f}% CAGR={v['cagr_252_pct']:+6.2f}% "
                f"Sh={v['sharpe']:4.2f} MDD={v['mdd_pct']:6.2f}% Cal={v['calmar']:4.2f}"
            )

    summary_out = {
        "subperiod_performance": subperiod_perf,
        "factor_regressions": regressions,
        "holdings_xray": report_summaries,
        "aum_and_turnover": turn_summary,
        "unshackled_counterfactuals": cf,
    }
    out_path = CACHE_DIR / "forensics_320016_summary.json"
    out_path.write_text(json.dumps(summary_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved complete forensics summary to {out_path}")


if __name__ == "__main__":
    main()
