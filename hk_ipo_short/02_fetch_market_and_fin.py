#!/usr/bin/env python3
"""
Step 2: Concurrently fetch Yahoo Finance daily OHLCV and Eastmoney historical
financial reports for ALL HKEX Main Board IPOs, align strictly onto the HKEX
trading calendar (2800.HK) with Point-in-Time lags, and construct causal features
and survivorship-safe forward labels.

Key Point-in-Time safeguards:
  - Research universe: ALL Main Board IPOs (no future ever_shortable filtering).
  - Financials: Lagged by report type using DATE_TYPE_CODE/REPORT_TYPE:
      Annual ('001' / '年报' / unknown) -> +95 calendar days (handles Mar-31/Jun-30 FY ends!)
      Interim / Quarterly ('002'/'003'/'004'/'005') -> +65 calendar days.
  - SFC short interest: Lagged by +7 calendar days; missing SFC weeks remain NaN
    (distinct from valid SFC weeks where a stock had 0 reportable short position).
  - Trading calendar alignment: Every stock is reindexed onto the official HKEX
    calendar from its listing_date to as_of_date so rolling windows and 20-day
    holding horizons match exact HKEX trading days.
  - Survivorship-safe forward return: On calendar day t (where t+21 exists in
    HKEX calendar and stock trades on t+1), if the stock suspends/delists before
    t+21, exit price falls back to its last observable traded close in [t+1..t+21]
    (flagged via `early_exit_20d=1`) instead of silently dropping the observation!
  - Squeeze label: Requires full 20-day calendar window (t+2..t+21 within HKEX
    calendar); incomplete windows at end-of-sample are strictly NaN.
"""
import argparse
import concurrent.futures
import datetime
import json
import os
import urllib.request
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
HEADERS = {"User-Agent": "Mozilla/5.0"}
HKEX_DELIST_HALT_DAYS = 378  # HKEX Main Board 18-month continuous suspension delisting rule (~1.5 * 252 trading days)


def add_months(dt_str: str, months: int = 6) -> datetime.date:
    d = datetime.date.fromisoformat(dt_str)
    m = d.month - 1 + months
    y = d.year + m // 12
    m = m % 12 + 1
    days_in_m = [31, 29 if y % 4 == 0 and (y % 100 != 0 or y % 400 == 0) else 28,
                 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1]
    return datetime.date(y, m, min(d.day, days_in_m))


def compute_report_lag_days(date_type_code: str | int | None, report_type: str | None) -> int:
    """
    Determine conservative HKEX Point-in-Time disclosure lag in calendar days
    from Eastmoney DATE_TYPE_CODE / REPORT_TYPE (handles non-Dec-31 fiscal years
    and both zero-padded '001' and unpadded '1'/1 codes).
    """
    raw_code = str(date_type_code if date_type_code is not None else "").strip()
    code = raw_code.zfill(3) if raw_code.isdigit() else raw_code
    rtype = str(report_type or "").strip()
    if code == "001" or "年报" in rtype:
        return 95  # HKEX Main Board annual results deadline: 3 months
    if code in ("002", "003", "004", "005") or any(k in rtype for k in ("中报", "一季", "三季", "季报")):
        return 65  # HKEX Main Board interim/quarterly results deadline: 2 months
    return 95      # Conservative fallback for unknown report types


def fetch_yahoo_daily(ticker: str):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=10y&interval=1d"
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            d = json.loads(r.read().decode())
        res = d["chart"]["result"][0]
        ts = res.get("timestamp") or []
        q = res["indicators"]["quote"][0]
        adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose")
        rows = []
        for i, t in enumerate(ts):
            c = q["close"][i]
            if c is None or c <= 0:
                continue
            dt = datetime.datetime.fromtimestamp(
                t, datetime.timezone(datetime.timedelta(hours=8))
            ).strftime("%Y-%m-%d")
            o = q["open"][i] if q["open"][i] is not None and q["open"][i] > 0 else c
            h = q["high"][i] if q["high"][i] is not None and q["high"][i] > 0 else c
            l = q["low"][i] if q["low"][i] is not None and q["low"][i] > 0 else c
            v = q["volume"][i] if q["volume"][i] is not None else 0.0
            ac = adj[i] if adj and adj[i] is not None and adj[i] > 0 else c
            factor = ac / c if c > 0 else 1.0
            rows.append((dt, o * factor, h * factor, l * factor, ac, v, c, factor))
        if not rows:
            return None
        df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume", "raw_close", "factor"])
        return df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    except Exception:
        return None


def fetch_em_financials(code5: str):
    url = (
        "https://datacenter.eastmoney.com/securities/api/data/v1/get?"
        "reportName=RPT_HKF10_FN_MAININDICATOR"
        "&columns=SECURITY_CODE,REPORT_DATE,DATE_TYPE_CODE,REPORT_TYPE,OPERATE_INCOME,OPERATE_INCOME_YOY,"
        "HOLDER_PROFIT,HOLDER_PROFIT_YOY,GROSS_PROFIT_RATIO,ROE_AVG,EPS_TTM,BPS"
        f"&filter=(SECURITY_CODE%3D%22{code5}%22)&pageNumber=1&pageSize=30&sortTypes=1&sortColumns=REPORT_DATE"
    )
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=12) as r:
            j = json.loads(r.read().decode())
        rows = (j.get("result") or {}).get("data") or []
        if not rows:
            return None
        out = []
        for r in rows:
            rdt = str(r.get("REPORT_DATE", ""))[:10]
            if not rdt:
                continue
            d_obj = datetime.date.fromisoformat(rdt)
            lag = compute_report_lag_days(r.get("DATE_TYPE_CODE"), r.get("REPORT_TYPE"))
            eff_dt = (d_obj + datetime.timedelta(days=lag)).isoformat()
            out.append({
                "eff_date": eff_dt,
                "report_date": rdt,
                "date_type_code": str(r.get("DATE_TYPE_CODE") or ""),
                "rev_yoy": r.get("OPERATE_INCOME_YOY"),
                "ni_yoy": r.get("HOLDER_PROFIT_YOY"),
                "gpm": r.get("GROSS_PROFIT_RATIO"),
                "roe": r.get("ROE_AVG"),
                "eps_ttm": r.get("EPS_TTM"),
                "bps": r.get("BPS"),
            })
        df = pd.DataFrame(out).sort_values("eff_date").drop_duplicates("eff_date", keep="last").reset_index(drop=True)
        df["ni_yoy_accel"] = df["ni_yoy"].diff()
        df["rev_yoy_accel"] = df["rev_yoy"].diff()
        return df
    except Exception:
        return None


def build_shortable_intervals(hkex_map: dict):
    """Map code5 -> sorted list of (date_iso, is_shortable_int) transitions."""
    sorted_dates = sorted(hkex_map.keys())
    all_codes = set()
    for d in sorted_dates:
        all_codes.update(hkex_map[d])
    date_sets = [(f"{d[:4]}-{d[4:6]}-{d[6:]}", set(hkex_map[d])) for d in sorted_dates]
    trans = {}
    for c in all_codes:
        t_list = []
        prev = 0
        for d_iso, s in date_sets:
            cur = 1 if c in s else 0
            if cur != prev:
                t_list.append((d_iso, cur))
                prev = cur
        if t_list:
            trans[c] = t_list
    return trans


def build_stock_panel(
    code5: str,
    meta: dict,
    px: pd.DataFrame,
    fin: pd.DataFrame | None,
    bench_cal: pd.DataFrame,
    short_trans: dict,
    sfc_groups: dict,
    valid_sfc_avail_dates: pd.DataFrame,
) -> pd.DataFrame | None:
    """
    Build a single stock's HKEX-calendar-aligned, strictly Point-in-Time feature & label panel.
    Factored out as a pure function so unit tests can verify PIT invariants directly.
    """
    ipo_dt = meta["listing_date"]
    px_sub = px[px["date"] >= ipo_dt].copy().reset_index(drop=True)
    if len(px_sub) < 5:
        return None

    # Align onto HKEX trading calendar from stock's first observed bar up to latest benchmark date
    first_bar_dt = px_sub["date"].iloc[0]
    bench_cols = ["date", "bench_ret_20d", "bench_fwd_20d"]
    has_bench_close = "close" in bench_cal.columns
    if has_bench_close:
        bench_cols.append("close")
    cal = bench_cal[bench_cal["date"] >= first_bar_dt][bench_cols].copy().reset_index(drop=True)
    if has_bench_close:
        cal = cal.rename(columns={"close": "bench_close"})
    if len(cal) < 5:
        return None

    df = cal.merge(px_sub, on="date", how="left")
    df["is_traded"] = df["close"].notna().astype(float)

    # Forward-fill last known price ONLY for valuation/exit fallback during suspensions;
    # keep volume=0 on non-traded days so turnover drops naturally during suspension!
    df["ffill_close"] = df["close"].ffill()
    df["ffill_high"] = df["high"].fillna(df["ffill_close"])
    df["raw_close_ffill"] = df["raw_close"].ffill()
    df["volume_filled"] = df["volume"].fillna(0.0)

    df["code"] = code5
    df["symbol"] = f"HK{code5}"
    df["industry"] = meta["industry"]
    df["is_consumer"] = int(meta["is_consumer"])
    df["is_food18"] = int(meta["is_food18"])

    # Event timeline (strictly causal)
    df["date_dt"] = pd.to_datetime(df["date"])
    ipo_ts = pd.Timestamp(ipo_dt)
    unlock_ts = pd.Timestamp(add_months(ipo_dt, 6))
    df["days_since_ipo"] = (df["date_dt"] - ipo_ts).dt.days.astype(float)
    df["days_to_unlock_6m"] = np.clip((unlock_ts - df["date_dt"]).dt.days.astype(float), -180.0, 180.0)
    df["in_unlock_window"] = ((df["days_to_unlock_6m"] >= -60) & (df["days_to_unlock_6m"] <= 15)).astype(float)

    # Point-in-Time HKEX shortable status
    t_list = short_trans.get(code5, [])
    if t_list:
        t_df = pd.DataFrame(t_list, columns=["date_str", "is_shortable"])
        t_df["date_dt"] = pd.to_datetime(t_df["date_str"])
        df = pd.merge_asof(df.sort_values("date_dt"), t_df[["date_dt", "is_shortable"]].sort_values("date_dt"),
                           on="date_dt", direction="backward")
        df["is_shortable"] = df["is_shortable"].fillna(0.0).astype(float)
        first_s_dt = pd.Timestamp(t_list[0][0])
        ds_short = (df["date_dt"] - first_s_dt).dt.days.astype(float)
        df["days_since_shortable"] = np.where(ds_short >= 0, ds_short, -1.0)
    else:
        df["is_shortable"] = 0.0
        df["days_since_shortable"] = -1.0

    # Point-in-Time SFC weekly short positions (+7d lagged):
    # - Missing / stale SFC week (>14d old) -> NaN
    # - Valid fresh SFC week where stock has a matching disclosure row (stock_sfc_dt == sfc_avail_dt) -> reported value
    # - Valid fresh SFC week where stock has NO row (below reporting threshold) -> 0.0 (never carry over stale prior week!)
    if len(valid_sfc_avail_dates) > 0:
        df = pd.merge_asof(df.sort_values("date_dt"), valid_sfc_avail_dates.sort_values("date_dt"),
                           on="date_dt", direction="backward")
        sfc_week_age = (df["date_dt"] - df["sfc_avail_dt"]).dt.days
        sfc_fresh = sfc_week_age.notna() & (sfc_week_age <= 14)
    else:
        df["sfc_avail_dt"] = pd.NaT
        sfc_fresh = pd.Series(False, index=df.index)

    if code5 in sfc_groups:
        sg = sfc_groups[code5][["avail_date", "short_shares", "short_hkd"]].copy()
        sg["date_dt"] = pd.to_datetime(sg["avail_date"])
        sg["stock_sfc_dt"] = sg["date_dt"]
        df = pd.merge_asof(
            df.sort_values("date_dt"),
            sg[["date_dt", "stock_sfc_dt", "short_shares", "short_hkd"]].sort_values("date_dt"),
            on="date_dt",
            direction="backward",
        )
        matched_this_week = sfc_fresh & (df["stock_sfc_dt"] == df["sfc_avail_dt"])
        df["sfc_short_shares"] = np.where(matched_this_week, df["short_shares"], np.where(sfc_fresh, 0.0, np.nan))
        df["sfc_short_hkd"] = np.where(matched_this_week, df["short_hkd"], np.where(sfc_fresh, 0.0, np.nan))
        df = df.drop(columns=["stock_sfc_dt", "short_shares", "short_hkd"])
    else:
        df["sfc_short_shares"] = np.where(sfc_fresh, 0.0, np.nan)
        df["sfc_short_hkd"] = np.where(sfc_fresh, 0.0, np.nan)
    if "sfc_avail_dt" in df.columns:
        df = df.drop(columns=["sfc_avail_dt"])

    # Point-in-Time Financials (lagged +95d annual / +65d interim)
    if fin is not None and len(fin) > 0:
        fcols = ["eff_date", "rev_yoy", "ni_yoy", "gpm", "roe", "eps_ttm", "bps", "ni_yoy_accel", "rev_yoy_accel"]
        f_sub = fin[fcols].copy()
        f_sub["date_dt"] = pd.to_datetime(f_sub["eff_date"])
        f_sub = f_sub.drop(columns=["eff_date"])
        df = pd.merge_asof(df.sort_values("date_dt"), f_sub.sort_values("date_dt"), on="date_dt", direction="backward")
    else:
        for col in ["rev_yoy", "ni_yoy", "gpm", "roe", "eps_ttm", "bps", "ni_yoy_accel", "rev_yoy_accel"]:
            df[col] = np.nan

    df = df.drop(columns=["date_dt"])

    # Valuation yields using raw_close
    df["ep_ttm"] = df["eps_ttm"] / df["raw_close_ffill"].replace(0, np.nan)
    df["bp_ttm"] = df["bps"] / df["raw_close_ffill"].replace(0, np.nan)

    # Causal technical features on HKEX trading calendar
    c_s = df["ffill_close"]
    d1_close = c_s.iloc[0]
    df["ret_vs_d1"] = c_s / d1_close - 1.0
    df["dd_from_ath"] = c_s / df["ffill_high"].cummax() - 1.0
    df["ret_5d"] = c_s.pct_change(5)
    df["ret_20d"] = c_s.pct_change(20)
    df["ret_60d"] = c_s.pct_change(60)
    df["vol_20d"] = c_s.pct_change().rolling(20, min_periods=10).std() * np.sqrt(252)
    ma20 = c_s.rolling(20, min_periods=10).mean()
    ma60 = c_s.rolling(60, min_periods=20).mean()
    df["ma20_ratio"] = c_s / ma20 - 1.0
    df["ma60_ratio"] = c_s / ma60 - 1.0
    df["ma_bear_align"] = ((c_s < ma20) & (ma20 < ma60)).astype(float)

    df["turnover_hkd"] = df["raw_close_ffill"] * df["volume_filled"]
    df["turnover_20d_hkd"] = df["turnover_hkd"].rolling(20, min_periods=5).mean()
    df["log_turnover_20d"] = np.log1p(df["turnover_20d_hkd"].clip(lower=0))
    vol5 = df["volume_filled"].rolling(5, min_periods=3).mean()
    vol20 = df["volume_filled"].rolling(20, min_periods=5).mean()
    df["vol_ratio_5_20"] = vol5 / (vol20 + 1.0)

    df["days_to_cover"] = df["sfc_short_shares"] / (vol20 + 1.0)
    df["sfc_si_chg_4w"] = np.log1p(df["sfc_short_shares"]) - np.log1p(df["sfc_short_shares"].shift(20))
    df["sfc_si_to_turn20"] = df["sfc_short_hkd"] / (df["turnover_20d_hkd"] + 1e5)
    df["rel_ret_20d_hsi"] = df["ret_20d"] - df["bench_ret_20d"]

    # Survivorship-safe & suspension-realistic 20-day forward return on HKEX trading calendar:
    # - Entry requires stock to actually trade on t+1 (`is_traded[t+1] == 1`).
    # - Scheduled exit is `t_sched = t + 21` (`HOLDING_DAYS = 20` trading days after `t + 1`).
    # - If `t + 21` is suspended (`close[t+21]` is NaN / `is_traded[t+21] == 0`), exit CANNOT cover free-of-interest
    #   at pre-halt `ffill_close[t+21]`: it MUST defer to the first real traded resumption session `t_exit >= t + 21`
    #   at its real `close[t_exit]`, recording `actual_hold_days = t_exit - (t + 1)` so backtest charges full borrow
    #   interest across the entire halt!
    # - If still unresumed through dataset end (`N - 1`), settles at last traded close before suspension and accrues
    #   full borrow interest up to `min(N - 1, t_last_trade + HKEX_DELIST_HALT_DAYS)` (sample end or 18-month HKEX delisting cap).
    n_rows = len(df)
    real_close_np = df["close"].to_numpy(dtype=np.float64, copy=False)
    ffill_high_np = df["ffill_high"].to_numpy(dtype=np.float64, copy=False)
    traded_np = (df["is_traded"].to_numpy(dtype=np.float64, copy=False) >= 0.5) & np.isfinite(real_close_np) & (real_close_np > 0.0)
    has_full_h_np = df["bench_fwd_20d"].notna().to_numpy(dtype=bool, copy=False)
    dates_str_np = df["date"].astype(str).to_numpy()

    next_traded_idx = np.full(n_rows, -1, dtype=np.int32)
    nxt_i = -1
    for i_rev in range(n_rows - 1, -1, -1):
        if traded_np[i_rev]:
            nxt_i = i_rev
        next_traded_idx[i_rev] = nxt_i

    last_traded_up_to = np.full(n_rows, -1, dtype=np.int32)
    lst_i = -1
    for i_fwd in range(n_rows):
        if traded_np[i_fwd]:
            lst_i = i_fwd
        last_traded_up_to[i_fwd] = lst_i

    fwd_ret_arr = np.full(n_rows, np.nan, dtype=np.float64)
    early_exit_arr = np.zeros(n_rows, dtype=np.float64)
    actual_hold_arr = np.full(n_rows, np.nan, dtype=np.float64)
    exit_dt_list = [""] * n_rows
    fwd_max_sq_arr = np.full(n_rows, np.nan, dtype=np.float64)

    bench_fwd_np = df["bench_fwd_20d"].to_numpy(dtype=np.float64)
    bench_close_np = (
        pd.to_numeric(df["bench_close"], errors="coerce").to_numpy(dtype=np.float64)
        if "bench_close" in df.columns
        else None
    )
    fwd_excess_arr = np.full(n_rows, np.nan, dtype=np.float64)

    for i_t in range(n_rows):
        if not has_full_h_np[i_t]:
            continue
        t_entry = i_t + 1
        t_sched = i_t + 21
        if t_sched >= n_rows or not traded_np[t_entry]:
            continue
        entry_px = float(real_close_np[t_entry])
        t_res = int(next_traded_idx[t_sched])
        if t_res >= t_sched:
            exit_px = float(real_close_np[t_res])
            t_end_eff = t_res
            if t_res > t_sched:
                early_exit_arr[i_t] = 1.0
        else:
            # Unresumed through dataset end: settle at last traded close with full borrow fee up to sample end or 18m delisting cap.
            # Mark exit_date_20d="" (NaT) so downstream Purge strictly excludes unresolved terminal halts from training!
            t_last_tr = int(last_traded_up_to[n_rows - 1])
            exit_px = float(real_close_np[t_last_tr])
            t_end_eff = min(n_rows - 1, t_last_tr + HKEX_DELIST_HALT_DAYS)
            early_exit_arr[i_t] = 1.0
            unresumed_terminal = True

        fwd_ret_arr[i_t] = exit_px / entry_px - 1.0
        actual_hold_arr[i_t] = float(max(20, t_end_eff - t_entry))
        exit_dt_list[i_t] = "" if locals().get("unresumed_terminal") else str(dates_str_np[t_end_eff])
        unresumed_terminal = False
        # Compute benchmark return over the EXACT matching holding span [t_entry, t_end_eff]
        # (so deferred suspension exits are measured against contemporaneous HSI return, not fixed 20d!)
        if (
            t_end_eff != t_sched
            and bench_close_np is not None
            and np.isfinite(bench_close_np[t_entry])
            and bench_close_np[t_entry] > 0.0
            and np.isfinite(bench_close_np[t_end_eff])
            and bench_close_np[t_end_eff] > 0.0
        ):
            bench_r_eff = float(bench_close_np[t_end_eff] / bench_close_np[t_entry] - 1.0)
        else:
            bench_r_eff = float(bench_fwd_np[i_t])
        if np.isfinite(bench_r_eff):
            fwd_excess_arr[i_t] = fwd_ret_arr[i_t] - bench_r_eff
        win_hi = ffill_high_np[t_entry + 1 : t_end_eff + 1]
        if len(win_hi) >= 20 and np.isfinite(win_hi).any():
            fwd_max_sq_arr[i_t] = float(np.nanmax(win_hi)) / entry_px - 1.0

    df["fwd_ret_20d"] = fwd_ret_arr
    df["early_exit_20d"] = early_exit_arr
    df["actual_hold_days"] = actual_hold_arr
    df["exit_date_20d"] = exit_dt_list
    df["fwd_excess_20d"] = fwd_excess_arr
    df["fwd_max_squeeze_20d"] = fwd_max_sq_arr
    df["squeeze_label_15pct"] = np.where(
        df["fwd_max_squeeze_20d"].notna(),
        (df["fwd_max_squeeze_20d"] > 0.15).astype(float),
        np.nan,
    )

    # Restore clean OHLC columns for Qlib dump (using ffill_close when suspended so Qlib features stay aligned)
    df["open"] = df["open"].fillna(df["ffill_close"])
    df["high"] = df["high"].fillna(df["ffill_close"])
    df["low"] = df["low"].fillna(df["ffill_close"])
    df["close"] = df["ffill_close"]
    df["volume"] = df["volume_filled"]
    df["raw_close"] = df["raw_close_ffill"]
    df["factor"] = df["factor"].ffill().fillna(1.0)
    drop_cols = ["ffill_close", "ffill_high", "raw_close_ffill", "volume_filled"]
    if "bench_close" in df.columns:
        drop_cols.append("bench_close")
    df = df.drop(columns=drop_cols)
    return df


def main():
    from zoneinfo import ZoneInfo

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--as-of",
        default=datetime.datetime.now(ZoneInfo("Asia/Hong_Kong")).date().isoformat(),
        help="As-of date YYYY-MM-DD",
    )
    args = parser.parse_args()
    as_of = args.as_of

    univ = pd.read_csv(os.path.join(DATA_DIR, "universe_ipos.csv"), dtype={"code": str})
    with open(os.path.join(DATA_DIR, "hkex_short_lists.json")) as f:
        hkex_map = json.load(f)
    sfc_df = pd.read_parquet(os.path.join(DATA_DIR, "sfc_short_weekly.parquet"))
    sfc_df["code"] = sfc_df["code"].astype(str).str.zfill(5)
    sfc_df["avail_date"] = (pd.to_datetime(sfc_df["report_date"]) + pd.Timedelta(days=7)).dt.strftime("%Y-%m-%d")
    sfc_groups = {c: g.sort_values("avail_date").drop_duplicates("avail_date", keep="last")
                  for c, g in sfc_df.groupby("code")}

    weeks_path = os.path.join(DATA_DIR, "sfc_valid_weeks.json")
    if os.path.exists(weeks_path):
        with open(weeks_path) as f:
            valid_weeks = json.load(f)
    else:
        valid_weeks = sorted(sfc_df["report_date"].unique().tolist())
    valid_sfc_avail_dates = pd.DataFrame({
        "date_dt": pd.to_datetime(valid_weeks) + pd.Timedelta(days=7),
        "sfc_avail_dt": pd.to_datetime(valid_weeks) + pd.Timedelta(days=7),
    }).sort_values("date_dt")

    short_trans = build_shortable_intervals(hkex_map)

    print(f"[1/3] Fetching Benchmark (2800.HK Tracker Fund) up to {as_of}...")
    bench = fetch_yahoo_daily("2800.HK")
    assert bench is not None and len(bench) > 500, "Failed to fetch benchmark 2800.HK"
    bench = bench[(bench["date"] >= "2018-01-01") & (bench["date"] <= as_of)].copy().reset_index(drop=True)
    bench["bench_ret_20d"] = bench["close"].pct_change(20)
    bench["bench_fwd_20d"] = bench["close"].shift(-21) / bench["close"].shift(-1) - 1.0
    bench.to_parquet(os.path.join(DATA_DIR, "benchmark_2800.parquet"), index=False)

    codes = univ["code"].tolist()
    print(f"[2/3] Fetching Yahoo OHLCV & Eastmoney Financials for {len(codes)} Main Board IPOs...")

    failed_px = []
    failed_fin = []

    def _fetch_stock(row):
        code5 = row["code"]
        ticker = f"{int(code5):04d}.HK"
        px = fetch_yahoo_daily(ticker)
        if px is None or len(px) < 5:
            # Fallback to local cached delisted OHLCV if present (for privatized/delisted HK stocks dropped by Yahoo)
            for ext in ("parquet", "csv"):
                local_fp = os.path.join(DATA_DIR, "delisted_ohlcv", f"{code5}.{ext}")
                if os.path.isfile(local_fp):
                    px = pd.read_parquet(local_fp) if ext == "parquet" else pd.read_csv(local_fp)
                    break
        if px is None or len(px) < 5:
            return code5, None, None
        px = px[px["date"] <= as_of].copy()
        fin = fetch_em_financials(code5)
        return code5, px, fin

    stock_raw = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        for code5, px, fin in ex.map(_fetch_stock, univ.to_dict("records")):
            if px is None or len(px) < 5:
                failed_px.append(code5)
            else:
                if fin is None:
                    failed_fin.append(code5)
                stock_raw[code5] = (px, fin)

    print(f"    Fetched OHLCV for {len(stock_raw)}/{len(codes)} stocks (failed_px={len(failed_px)}, missing_fin={len(failed_fin)})")
    if failed_px:
        print(f"    [WARN] Failed Yahoo OHLCV sample: {failed_px[:10]}")

    print("[3/3] Building HKEX-calendar-aligned Point-in-Time feature & label panel...")
    univ_meta = univ.set_index("code").to_dict("index")
    panels = []
    for code5, (px, fin) in stock_raw.items():
        p_df = build_stock_panel(code5, univ_meta[code5], px, fin, bench, short_trans, sfc_groups, valid_sfc_avail_dates)
        if p_df is not None and len(p_df) > 0:
            panels.append(p_df)

    full_df = pd.concat(panels, ignore_index=True)
    for c in ["rev_yoy", "ni_yoy", "ni_yoy_accel", "rev_yoy_accel", "gpm", "roe"]:
        full_df[c] = full_df[c].clip(-300, 500)
    for c in ["ep_ttm", "bp_ttm"]:
        full_df[c] = full_df[c].clip(-1.0, 2.0)

    out_path = os.path.join(DATA_DIR, "hk_ipo_panel.parquet")
    full_df.to_parquet(out_path, index=False)
    print(f"\n==> Built calendar-aligned PIT panel: {len(full_df):,} rows across {full_df['code'].nunique()} stocks "
          f"({full_df['date'].min()} to {full_df['date'].max()})")
    print(f"    Shortable rows: {int(full_df['is_shortable'].sum()):,} | Early-exit/suspended 20D rows: {int(full_df['early_exit_20d'].sum()):,}")


if __name__ == "__main__":
    main()
