"""Independent Quant Strategy Verification & Anti-Leakage Gatekeeper Utilities.

Owned exclusively by `verifier`. Never modifies any other worker's code or outputs.
Enforces the 6 Hard Quant Gatekeepers across all cn_limit_lab tracks:
  1. Zero Look-Ahead / Strictly Causal PIT (code audit + truncation & future-mutation invariance)
  2. A-Share Execution Realism (25w & 50w RMB, 100sh Main/ChiNext, 200+1sh STAR 688/689,
     10-bond CB lots, 100-unit ETF lots, open limit-up/down & suspension locks, T+1 lock,
     万1.1 comm [免5 & ¥5 min] + 5bp stock sell stamp duty [0 on ETF/CB])
  3. 2x Double Slippage Survival (60bps RT micro-cap/catalyst; 20-40bps RT liquid ETF/CB)
  4. 3x3 Parameter Plateau & Strict IS->OOS Selection Discipline (zero OOS cherry-picking)
  5. Complete Year-by-Year (2020..2026) & Stress-Window Breakdown
  6. Independent Parquet & Simulation Reconciliation (never trust markdown tables blindly)
"""
from __future__ import annotations

import ast
import copy
import json
import math
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


DEFAULT_PANELS_DIR = Path("/Users/lee/.qlib/qlib_data/cn_data_full/small_cap_cache/panels")


def load_nav_from_parquet(path: Path | str) -> dict[str, pd.Series]:
    """Load standardized daily NAV/return/turnover/exposure series from a worker parquet."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Parquet not found: {p}")
    df = pd.read_parquet(p)
    if not isinstance(df.index, pd.DatetimeIndex):
        for col in ("date", "datetime", "trade_date", "dt"):
            if col in df.columns:
                df = df.set_index(pd.to_datetime(df[col]))
                break
        else:
            df.index = pd.to_datetime(df.index)
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    df = df.sort_index()

    out: dict[str, pd.Series] = {}
    # Find NAV column
    for c in ("nav", "nav_norm", "equity", "nav_rmb", "portfolio_value"):
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce").dropna()
            if len(s) > 0 and float(s.iloc[0]) > 0:
                out["nav"] = (s / float(s.iloc[0])).rename("nav")
                out["nav_raw"] = s.rename(c)
                break
    # Fallback to return column if NAV not stored directly
    if "nav" not in out:
        for c in ("ret", "daily_ret", "return", "net_ret", "pnl_pct"):
            if c in df.columns:
                r = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
                out["nav"] = (1.0 + r).cumprod().rename("nav")
                break
    for key, cands in [
        ("turnover", ("turnover", "turn", "daily_turnover")),
        ("exposure", ("exposure", "total_exposure", "gross_exposure")),
        ("stock_exposure", ("stock_exposure", "sc_exposure", "equity_exposure")),
        ("def_exposure", ("def_exposure", "defensive_exposure")),
        ("n_pos", ("n_pos", "npos", "n_holdings", "holdings_count")),
        ("cash_ratio", ("cash_ratio", "cash_pct")),
    ]:
        for c in cands:
            if c in df.columns:
                out[key] = pd.to_numeric(df[c], errors="coerce")
                break
    out["_columns"] = pd.Series(list(df.columns))  # type: ignore[assignment]
    return out


def compute_window_metrics(
    nav: pd.Series,
    turnover: pd.Series | None = None,
    exposure: pd.Series | None = None,
    start: str | None = None,
    end: str | None = None,
) -> dict[str, Any]:
    """Independent metric calculation matching small_cap_v2/backtest_engine.py conventions."""
    s = pd.to_numeric(nav, errors="coerce").dropna().sort_index()
    if start:
        s = s[s.index >= pd.Timestamp(start)]
    if end:
        s = s[s.index <= pd.Timestamp(end)]
    if len(s) < 2:
        return {"n_days": int(len(s))}

    s0 = float(s.iloc[0])
    if s0 <= 0.0:
        return {"n_days": int(len(s)), "error": "non-positive initial NAV"}
    s = s / s0
    n_days = len(s)
    daily_ret = s.pct_change().fillna(0.0)
    total_ret = float(s.iloc[-1] - 1.0)
    cagr_252 = float((1.0 + total_ret) ** (252.0 / max(n_days - 1, 1)) - 1.0) if total_ret > -1.0 else -1.0
    cal_days = max((s.index[-1] - s.index[0]).days, 1)
    cagr_cal = float((1.0 + total_ret) ** (365.25 / cal_days) - 1.0) if total_ret > -1.0 else -1.0
    vol = float(daily_ret.std(ddof=1) * math.sqrt(252.0))
    sharpe = float((daily_ret.mean() * 252.0) / vol) if vol > 1e-12 else 0.0
    neg = daily_ret[daily_ret < 0.0]
    down_vol = float(neg.std(ddof=1) * math.sqrt(252.0)) if len(neg) > 1 else 0.0
    sortino = float((daily_ret.mean() * 252.0) / down_vol) if down_vol > 1e-12 else 0.0

    roll_max = s.cummax()
    dd = s / roll_max - 1.0
    mdd = float(dd.min())
    mdd_date = str(dd.idxmin().date())
    peak_before = s.loc[: dd.idxmin()]
    peak_date = str(peak_before.idxmax().date()) if len(peak_before) > 0 else mdd_date
    calmar = float(cagr_252 / abs(mdd)) if mdd < -1e-9 else 0.0

    # Anomaly flags (for unleveraged A-share spot accounts)
    max_1d = float(daily_ret.max())
    min_1d = float(daily_ret.min())
    n_gt_21pct = int((daily_ret > 0.21).sum())
    n_lt_m21pct = int((daily_ret < -0.21).sum())

    res: dict[str, Any] = {
        "start": str(s.index[0].date()),
        "end": str(s.index[-1].date()),
        "n_days": n_days,
        "total_ret_pct": round(total_ret * 100.0, 2),
        "cagr_252_pct": round(cagr_252 * 100.0, 2),
        "cagr_cal_pct": round(cagr_cal * 100.0, 2),
        "ann_vol_pct": round(vol * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "mdd_window": f"{peak_date} -> {mdd_date}",
        "calmar": round(calmar, 2),
        "win_rate_pct": round(float((daily_ret > 0).mean()) * 100.0, 2),
        "max_1d_pct": round(max_1d * 100.0, 2),
        "min_1d_pct": round(min_1d * 100.0, 2),
        "anomalies_gt_21pct": n_gt_21pct,
        "anomalies_lt_m21pct": n_lt_m21pct,
    }
    if turnover is not None:
        t_sub = turnover.reindex(s.index).fillna(0.0)
        res["ann_turnover"] = round(float(t_sub.mean() * 252.0), 2)
    if exposure is not None:
        e_sub = exposure.reindex(s.index).fillna(0.0)
        res["avg_exposure_pct"] = round(float(e_sub.mean() * 100.0), 2)
    return res


def compute_yearly_breakdown(
    nav: pd.Series,
    turnover: pd.Series | None = None,
    exposure: pd.Series | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute exact year-by-year net return, Sharpe, MaxDD, Calmar, turnover."""
    s = pd.to_numeric(nav, errors="coerce").dropna().sort_index()
    if len(s) < 2:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for yr, grp in s.groupby(s.index.year):
        if len(grp) < 5:
            continue
        pos0 = s.index.get_loc(grp.index[0])
        if isinstance(pos0, slice):
            pos0 = pos0.start
        elif isinstance(pos0, np.ndarray):
            pos0 = int(np.flatnonzero(pos0)[0])
        prev_idx = int(pos0) - 1
        base = float(s.iloc[prev_idx]) if prev_idx >= 0 else float(grp.iloc[0])
        # Chain from previous year's final close so first trading day of year isn't dropped!
        if prev_idx >= 0:
            s_yr = pd.concat([s.iloc[prev_idx : prev_idx + 1], grp])
        else:
            s_yr = grp
        ret_yr = float(grp.iloc[-1] / base - 1.0)
        dr = s_yr.pct_change().iloc[1:].fillna(0.0)
        vol = float(dr.std(ddof=1) * math.sqrt(252.0)) if len(dr) > 1 else 0.0
        sh = float((dr.mean() * 252.0) / vol) if vol > 1e-12 else 0.0
        dd_yr = float((s_yr / s_yr.cummax() - 1.0).min())
        calmar_yr = float(ret_yr / abs(dd_yr)) if dd_yr < -1e-9 else 0.0
        row: dict[str, Any] = {
            "n_days": int(len(grp)),
            "ret_pct": round(ret_yr * 100.0, 2),
            "mdd_pct": round(dd_yr * 100.0, 2),
            "sharpe": round(sh, 2),
            "calmar": round(calmar_yr, 2),
        }
        if turnover is not None:
            t_sub = turnover.reindex(grp.index).fillna(0.0)
            row["ann_turnover"] = round(float(t_sub.mean() * 252.0), 2)
        if exposure is not None:
            e_sub = exposure.reindex(grp.index).fillna(0.0)
            row["avg_exp_pct"] = round(float(e_sub.mean() * 100.0), 1)
        out[str(yr)] = row
    return out


def compute_stress_windows(nav: pd.Series) -> dict[str, float | None]:
    """Evaluate key A-share micro-cap & macro stress windows."""
    s = pd.to_numeric(nav, errors="coerce").dropna().sort_index()

    def _win(d0: str, d1: str) -> float | None:
        sub = s[(s.index >= pd.Timestamp(d0)) & (s.index <= pd.Timestamp(d1))]
        if len(sub) < 2:
            return None
        pos0 = s.index.get_loc(sub.index[0])
        if isinstance(pos0, slice):
            pos0 = pos0.start
        elif isinstance(pos0, np.ndarray):
            pos0 = int(np.flatnonzero(pos0)[0])
        prev_i = int(pos0) - 1
        base = float(s.iloc[prev_i]) if prev_i >= 0 else float(sub.iloc[0])
        return round(float(sub.iloc[-1] / base - 1.0) * 100.0, 2)

    return {
        "covid_2020_q1": _win("2020-01-20", "2020-03-23"),
        "bear_2022_h1": _win("2022-01-04", "2022-04-26"),
        "quake_2024_jf": _win("2024-01-02", "2024-02-08"),
        "apr_2024_st_panic": _win("2024-04-01", "2024-04-30"),
        "surge_2024_2025": _win("2024-02-06", "2025-10-31"),
        "regime_2026_ytd": _win("2026-01-05", "2026-12-15"),
    }


def audit_nav_parquet(path: Path | str, name: str | None = None) -> dict[str, Any]:
    """Run full statistical & sanity audit on a daily NAV parquet."""
    loaded = load_nav_from_parquet(path)
    nav = loaded["nav"]
    turn = loaded.get("turnover")
    exp = loaded.get("exposure")

    # Data hygiene checks
    has_dups = bool(nav.index.duplicated().any())
    is_mono = bool(nav.index.is_monotonic_increasing)
    has_nonpos = bool((nav <= 0).any())
    has_nan = bool(nav.isna().any())

    return {
        "name": name or Path(path).stem,
        "path": str(path),
        "integrity": {
            "pass": (not has_dups) and is_mono and (not has_nonpos) and (not has_nan),
            "duplicated_dates": has_dups,
            "monotonic": is_mono,
            "non_positive_nav": has_nonpos,
            "nan_count": int(nav.isna().sum()),
        },
        "full": compute_window_metrics(nav, turn, exp),
        "is_2020_2022": compute_window_metrics(nav, turn, exp, start="2020-01-02", end="2022-12-30"),
        "oos_2023_2026": compute_window_metrics(nav, turn, exp, start="2023-01-03", end="2026-12-31"),
        "is_2022_2023": compute_window_metrics(nav, turn, exp, start="2022-01-04", end="2023-12-29"),
        "oos_2024_2026": compute_window_metrics(nav, turn, exp, start="2024-01-02", end="2026-12-31"),
        "yearly": compute_yearly_breakdown(nav, turn, exp),
        "stress": compute_stress_windows(nav),
    }


# ---------------------------------------------------------------------------
# Static Anti-Leakage & Realism Red-Flag Scanner (first-pass triage before deep review)
# ---------------------------------------------------------------------------

RED_FLAG_PATTERNS: list[tuple[str, str, str]] = [
    ("NEGATIVE_SHIFT", r"\.shift\(\s*-", "Negative .shift(-k) may leak future bars (OK ONLY for training label construction, NEVER for features/signals/execution)"),
    ("BACKFILL", r"\.(?:bfill|backfill)\(|method\s*=\s*['\"]b(?:ack)?fill['\"]", "Backward fill leaks future observations into earlier dates"),
    ("CENTERED_ROLLING", r"rolling\([^)]*center\s*=\s*True", "Centered rolling window uses future bars"),
    ("REPORT_DATE_RISK", r"report_date|REPORT_DATE|END_DATE", "Fundamental date field referenced — verify strictly NOTICE_DATE < trade_date"),
    ("STATIC_CONCEPT_RISK", r"cn_concept|ths-stock-list|ths_stock_list", "THS concept/constituent endpoint — verify NO backward application to 2020-2024"),
    ("ACTIVE_CB_ONLY_RISK", r"bond_zh_hs_cov_spot|bond_cov_jsl", "Live/spot convertible bond list — verify delisted/redeemed historical CBs are included"),
    ("GLOBAL_SCALER_RISK", r"\.fit_transform\(", "fit_transform detected — verify strictly inside expanding/IS training window, never full-sample"),
    ("FUTURE_LOC_SLICE", r"\.iloc\[\s*t\s*\+", "Forward iloc[t+...] indexing — inspect carefully for T+1 execution vs look-ahead"),
]


def scan_directory_red_flags(root: Path | str) -> list[dict[str, Any]]:
    """Scan all Python files in a worker directory for leakage/survivor-bias red flags."""
    root_p = Path(root)
    findings: list[dict[str, Any]] = []
    for py_file in sorted(root_p.rglob("*.py")):
        try:
            text = py_file.read_text(encoding="utf-8")
        except Exception as exc:
            findings.append({"file": str(py_file), "line": 0, "rule": "READ_ERROR", "msg": str(exc)})
            continue
        lines = text.splitlines()
        for rule_id, pat, desc in RED_FLAG_PATTERNS:
            rx = re.compile(pat)
            for idx, line in enumerate(lines, start=1):
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                if rx.search(line):
                    findings.append(
                        {
                            "file": str(py_file.relative_to(root_p)),
                            "line": idx,
                            "rule": rule_id,
                            "code": stripped[:160],
                            "note": desc,
                        }
                    )
    return findings


# ---------------------------------------------------------------------------
# Truncation & Adversarial Future-Mutation Invariance Helper
# ---------------------------------------------------------------------------


def truncate_panel_dict(
    panels: dict[str, pd.DataFrame],
    cutoff_date: str,
) -> dict[str, pd.DataFrame]:
    """Slice every DataFrame in `panels` strictly to index <= cutoff_date."""
    ts = pd.Timestamp(cutoff_date)
    out: dict[str, pd.DataFrame] = {}
    for k, df in panels.items():
        if isinstance(df, (pd.DataFrame, pd.Series)) and isinstance(df.index, pd.DatetimeIndex):
            out[k] = df.loc[df.index <= ts].copy()
        else:
            out[k] = copy.deepcopy(df)
    return out


def check_series_bit_exact(
    full_s: pd.Series,
    trunc_s: pd.Series,
    cutoff_date: str,
    atol: float = 1e-12,
    rtol: float = 0.0,
) -> dict[str, Any]:
    """Verify truncated output matches full output bit-for-bit on all dates <= cutoff_date."""
    ts = pd.Timestamp(cutoff_date)
    a = full_s.loc[full_s.index <= ts]
    b = trunc_s.loc[trunc_s.index <= ts]
    if not a.index.equals(b.index):
        common = a.index.intersection(b.index)
        return {
            "pass": False,
            "reason": f"Index mismatch <= {cutoff_date}: full={len(a)}, trunc={len(b)}, common={len(common)}",
        }
    a_np = a.to_numpy(dtype=np.float64)
    b_np = b.to_numpy(dtype=np.float64)
    nan_mismatch = int(np.sum(np.isnan(a_np) != np.isnan(b_np)))
    valid = ~np.isnan(a_np) & ~np.isnan(b_np)
    max_abs = float(np.max(np.abs(a_np[valid] - b_np[valid]))) if np.any(valid) else 0.0
    ok = (nan_mismatch == 0) and bool(np.allclose(a_np[valid], b_np[valid], rtol=rtol, atol=atol))
    first_diff_date = None
    if not ok:
        diff_mask = (np.isnan(a_np) != np.isnan(b_np)) | (
            valid & (np.abs(a_np - b_np) > atol + rtol * np.abs(b_np))
        )
        diff_idxs = np.flatnonzero(diff_mask)
        if len(diff_idxs) > 0:
            first_diff_date = str(a.index[int(diff_idxs[0])].date())
    return {
        "pass": ok,
        "cutoff_date": cutoff_date,
        "n_dates_checked": int(len(a)),
        "nan_mismatch": nan_mismatch,
        "max_abs_diff": max_abs,
        "first_diff_date": first_diff_date,
    }


def check_frame_bit_exact(
    full_df: pd.DataFrame,
    trunc_df: pd.DataFrame,
    cutoff_date: str,
    atol: float = 1e-12,
    rtol: float = 0.0,
) -> dict[str, Any]:
    """Verify a wide signal/weight DataFrame matches bit-for-bit on all dates <= cutoff_date."""
    ts = pd.Timestamp(cutoff_date)
    a = full_df.loc[full_df.index <= ts]
    b = trunc_df.loc[trunc_df.index <= ts]
    if not a.index.equals(b.index) or not a.columns.equals(b.columns):
        return {
            "pass": False,
            "reason": f"Shape/label mismatch <= {cutoff_date}: full={a.shape}, trunc={b.shape}",
        }
    a_np = a.to_numpy(dtype=np.float64)
    b_np = b.to_numpy(dtype=np.float64)
    nan_mismatch = int(np.sum(np.isnan(a_np) != np.isnan(b_np)))
    valid = ~np.isnan(a_np) & ~np.isnan(b_np)
    max_abs = float(np.max(np.abs(a_np[valid] - b_np[valid]))) if np.any(valid) else 0.0
    ok = (nan_mismatch == 0) and bool(np.allclose(a_np[valid], b_np[valid], rtol=rtol, atol=atol))
    return {
        "pass": ok,
        "cutoff_date": cutoff_date,
        "shape_checked": list(a.shape),
        "nan_mismatch": nan_mismatch,
        "max_abs_diff": max_abs,
    }


# ---------------------------------------------------------------------------
# Independent Spot-Check Simulator for CB (10-bond lots, 0 stamp) & ETF (100-unit lots, 0 stamp)
# ---------------------------------------------------------------------------


def simulate_etf_or_cb_lots(
    target_weights: pd.DataFrame,
    raw_open: pd.DataFrame,
    adj_open: pd.DataFrame,
    adj_close: pd.DataFrame,
    amount_yuan: pd.DataFrame,
    *,
    lot_size: int = 100,
    capital: float = 250_000.0,
    slip_rt_bps: float = 20.0,
    comm_rate: float = 0.00011,
    min_comm: float = 5.0,
    stamp_duty: float = 0.0,
    cash_yield_annual: float = 0.02,
    start_date: str | None = None,
    end_date: str | None = None,
    allow_same_day_t0: bool = False,
) -> dict[str, Any]:
    """Independent exact integer-lot NextOpen simulator for ETFs (100-unit) or CBs (10-bond).

    Strictly causal: target_weights at T close execute at T+1 open.
    Respects suspensions (amount <= 0 or NaN price), integer lots, min_comm, slip, 0 stamp duty.
    """
    cal = adj_close.index
    codes = list(adj_close.columns)
    w_exec = target_weights.shift(1).reindex(index=cal, columns=codes).fillna(0.0)

    if start_date:
        mask = cal >= pd.Timestamp(start_date)
    else:
        mask = np.ones(len(cal), dtype=bool)
    if end_date:
        mask = mask & (cal <= pd.Timestamp(end_date))
    dates = cal[mask]
    start_i = int(cal.get_loc(dates[0]))
    end_i = int(cal.get_loc(dates[-1]))
    n_sim = end_i - start_i + 1
    n_assets = len(codes)

    ro_np = raw_open.reindex(index=cal, columns=codes).to_numpy(dtype=np.float64)
    ao_np = adj_open.reindex(index=cal, columns=codes).to_numpy(dtype=np.float64)
    ac_np = adj_close.reindex(index=cal, columns=codes).to_numpy(dtype=np.float64)
    amt_np = amount_yuan.reindex(index=cal, columns=codes).to_numpy(dtype=np.float64)
    w_np = w_exec.to_numpy(dtype=np.float64)

    slip = (slip_rt_bps / 10_000.0) * 0.5
    daily_cash = (1.0 + cash_yield_annual) ** (1.0 / 252.0) - 1.0 if cash_yield_annual > 0 else 0.0

    cash = float(capital)
    adj_shares = np.zeros(n_assets, dtype=np.float64)
    last_ac = np.full(n_assets, np.nan, dtype=np.float64)
    for tp in range(start_i):
        c = ac_np[tp]
        ok = np.isfinite(c) & (c > 0)
        last_ac[ok] = c[ok]

    nav_arr = np.ones(n_sim, dtype=np.float64) * capital
    turn_arr = np.zeros(n_sim, dtype=np.float64)
    exp_arr = np.zeros(n_sim, dtype=np.float64)
    total_comm = 0.0
    total_stamp = 0.0
    total_slip = 0.0

    for k, t in enumerate(range(start_i, end_i + 1)):
        ro = ro_np[t]
        ao = ao_np[t]
        ac = ac_np[t]
        amt = amt_np[t]
        valid_open = np.isfinite(ro) & (ro > 0) & np.isfinite(ao) & (ao > 0)
        tradable = valid_open & np.isfinite(amt) & (amt > 0)

        open_mark = np.where(valid_open, ao, last_ac)
        open_mark = np.where(np.isfinite(open_mark) & (open_mark > 0), open_mark, 0.0)
        pre_eq = float(np.sum(adj_shares * open_mark))
        pre_nav = cash + pre_eq

        day_buy = 0.0
        day_sell = 0.0
        if pre_nav > 1e-6:
            tgt_vals = w_np[t] * pre_nav
            cur_vals = adj_shares * open_mark

            # Sells first
            for j in range(n_assets):
                if adj_shares[j] <= 1e-12 or not tradable[j]:
                    continue
                if tgt_vals[j] < cur_vals[j] - 1e-6:
                    eff = ao[j] / ro[j]
                    cur_raw = adj_shares[j] * eff
                    if tgt_vals[j] <= 1e-6:
                        sell_adj = adj_shares[j]
                    else:
                        des_raw = (cur_vals[j] - tgt_vals[j]) / ro[j]
                        lots = int(math.floor(des_raw / lot_size))
                        raw_sell = lots * lot_size
                        if cur_raw - raw_sell < lot_size - 0.5:
                            sell_adj = adj_shares[j]
                        elif raw_sell > 0:
                            sell_adj = min(adj_shares[j], raw_sell / eff)
                        else:
                            sell_adj = 0.0
                    if sell_adj > 1e-12:
                        gross = sell_adj * ao[j]
                        fill = gross * (1.0 - slip)
                        comm = max(min_comm, fill * comm_rate)
                        st = fill * stamp_duty
                        cash += fill - comm - st
                        adj_shares[j] = max(0.0, adj_shares[j] - sell_adj)
                        if adj_shares[j] <= 1e-12:
                            adj_shares[j] = 0.0
                        day_sell += fill
                        total_comm += comm
                        total_stamp += st
                        total_slip += gross * slip

            # Buys second
            buy_order = np.argsort(-tgt_vals)
            for j in buy_order:
                if not tradable[j] or cash <= 1e-6:
                    continue
                need = tgt_vals[j] - adj_shares[j] * open_mark[j]
                if need <= 1e-6:
                    continue
                bud = min(need, cash)
                unit_fill = ro[j] * (1.0 + slip)
                lot_notl = lot_size * unit_fill
                max_lots = int(math.floor(bud / (lot_notl * (1.0 + comm_rate)) + 1e-12))
                if min_comm > 0:
                    max_lots = min(max_lots, int(math.floor(max(0.0, bud - min_comm) / lot_notl + 1e-12)))
                while max_lots > 0:
                    n_raw = max_lots * lot_size
                    notl = n_raw * unit_fill
                    comm = max(min_comm, notl * comm_rate)
                    if notl + comm <= bud + 1e-9:
                        eff = ao[j] / ro[j]
                        adj_shares[j] += n_raw / eff
                        cash -= notl + comm
                        day_buy += notl
                        total_comm += comm
                        total_slip += n_raw * ro[j] * slip
                        break
                    max_lots -= 1

        if k > 0 and daily_cash > 0 and cash > 0:
            cash *= 1.0 + daily_cash

        valid_c = np.isfinite(ac) & (ac > 0)
        last_ac[valid_c] = ac[valid_c]
        c_mark = np.where(np.isfinite(last_ac) & (last_ac > 0), last_ac, 0.0)
        eq = float(np.sum(adj_shares * c_mark))
        nav = cash + eq
        nav_arr[k] = nav
        turn_arr[k] = 0.5 * (day_buy + day_sell) / pre_nav if pre_nav > 1e-6 else 0.0
        exp_arr[k] = eq / nav if nav > 1e-6 else 0.0

    nav_s = pd.Series(nav_arr / capital, index=dates, name="nav")
    turn_s = pd.Series(turn_arr, index=dates, name="turnover")
    exp_s = pd.Series(exp_arr, index=dates, name="exposure")
    return {
        "nav": nav_s,
        "turnover": turn_s,
        "exposure": exp_s,
        "fees": {
            "total_comm_rmb": round(total_comm, 2),
            "total_stamp_rmb": round(total_stamp, 2),
            "total_slip_rmb": round(total_slip, 2),
        },
        "full": compute_window_metrics(nav_s, turn_s, exp_s),
        "yearly": compute_yearly_breakdown(nav_s, turn_s, exp_s),
    }


if __name__ == "__main__":
    # Quick self-test on synthetic NAV & truncation check
    idx = pd.bdate_range("2020-01-02", "2026-12-15")
    rng = np.random.default_rng(42)
    r = rng.normal(0.0008, 0.012, size=len(idx))
    nav = pd.Series(np.cumprod(1.0 + r), index=idx)
    m = compute_window_metrics(nav)
    y = compute_yearly_breakdown(nav)
    chk = check_series_bit_exact(nav, nav.loc[:"2024-06-30"], "2024-06-30")
    assert chk["pass"], chk
    print(json.dumps({"self_test": "PASS", "full": m, "years": list(y.keys())}, indent=2))
