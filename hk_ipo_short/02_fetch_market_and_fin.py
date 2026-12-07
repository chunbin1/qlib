#!/usr/bin/env python3
"""
Step 2: Concurrently fetch Yahoo Finance daily OHLCV (2018-2026) and Eastmoney
historical financial reports (strictly Point-in-Time lagged) for the HKEX IPO universe,
and construct the full daily feature & label panel.
"""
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


def add_months(dt_str, months=6):
    d = datetime.date.fromisoformat(dt_str)
    m = d.month - 1 + months
    y = d.year + m // 12
    m = m % 12 + 1
    days_in_m = [31, 29 if y % 4 == 0 and (y % 100 != 0 or y % 400 == 0) else 28,
                 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1]
    return datetime.date(y, m, min(d.day, days_in_m))


def fetch_yahoo_daily(ticker):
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
        df = df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
        return df
    except Exception:
        return None


def fetch_em_financials(code5):
    url = (
        "https://datacenter.eastmoney.com/securities/api/data/v1/get?"
        "reportName=RPT_HKF10_FN_MAININDICATOR"
        "&columns=SECURITY_CODE,REPORT_DATE,DATE_TYPE_CODE,OPERATE_INCOME,OPERATE_INCOME_YOY,"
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
            # Conservative Point-in-Time lag: +95d for annual (12-31), +65d for interim/quarterly
            lag = 95 if rdt.endswith("-12-31") else 65
            eff_dt = (d_obj + datetime.timedelta(days=lag)).isoformat()
            out.append({
                "eff_date": eff_dt,
                "report_date": rdt,
                "rev_yoy": r.get("OPERATE_INCOME_YOY"),
                "ni_yoy": r.get("HOLDER_PROFIT_YOY"),
                "gpm": r.get("GROSS_PROFIT_RATIO"),
                "roe": r.get("ROE_AVG"),
                "eps_ttm": r.get("EPS_TTM"),
                "bps": r.get("BPS"),
            })
        df = pd.DataFrame(out).sort_values("eff_date").drop_duplicates("eff_date", keep="last").reset_index(drop=True)
        # Earnings acceleration (change vs prior report)
        df["ni_yoy_accel"] = df["ni_yoy"].diff()
        df["rev_yoy_accel"] = df["rev_yoy"].diff()
        return df
    except Exception:
        return None


def build_shortable_intervals(hkex_map):
    """Map code5 -> sorted list of (date_str, is_shortable_int) transitions."""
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


def main():
    univ = pd.read_csv(os.path.join(DATA_DIR, "universe_ipos.csv"), dtype={"code": str})
    with open(os.path.join(DATA_DIR, "hkex_short_lists.json")) as f:
        hkex_map = json.load(f)
    sfc_df = pd.read_parquet(os.path.join(DATA_DIR, "sfc_short_weekly.parquet"))
    sfc_df["code"] = sfc_df["code"].astype(str).str.zfill(5)
    # Strict SFC disclosure lag: published 1 week (+7 calendar days) after Friday report_date
    sfc_df["avail_date"] = (pd.to_datetime(sfc_df["report_date"]) + pd.Timedelta(days=7)).dt.strftime("%Y-%m-%d")
    sfc_groups = {c: g.sort_values("avail_date").drop_duplicates("avail_date", keep="last")
                  for c, g in sfc_df.groupby("code")}

    short_trans = build_shortable_intervals(hkex_map)

    print("[1/3] Fetching Benchmark (2800.HK Tracker Fund)...")
    bench = fetch_yahoo_daily("2800.HK")
    assert bench is not None and len(bench) > 500, "Failed to fetch benchmark 2800.HK"
    bench = bench[bench["date"] >= "2018-01-01"].copy().reset_index(drop=True)
    bench["bench_ret_20d"] = bench["close"].pct_change(20)
    bench["bench_fwd_20d"] = bench["close"].shift(-21) / bench["close"].shift(-1) - 1.0
    bench.to_parquet(os.path.join(DATA_DIR, "benchmark_2800.parquet"), index=False)
    bench_map = bench.set_index("date")[["bench_ret_20d", "bench_fwd_20d"]]

    codes = univ["code"].tolist()
    print(f"[2/3] Fetching Yahoo OHLCV & Eastmoney Financials for {len(codes)} HKEX IPOs...")

    def _fetch_stock(row):
        code5 = row["code"]
        ticker = f"{int(code5):04d}.HK"
        px = fetch_yahoo_daily(ticker)
        if px is None or len(px) < 10:
            return None
        fin = fetch_em_financials(code5)
        return code5, px, fin

    stock_raw = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        for res in ex.map(_fetch_stock, univ.to_dict("records")):
            if res is not None:
                stock_raw[res[0]] = (res[1], res[2])

    print(f"    Successfully fetched daily bars for {len(stock_raw)}/{len(codes)} stocks")
    print("[3/3] Building Point-in-Time feature & label panel...")

    univ_meta = univ.set_index("code").to_dict("index")
    panels = []

    for code5, (px, fin) in stock_raw.items():
        meta = univ_meta[code5]
        ipo_dt = meta["listing_date"]
        df = px[px["date"] >= ipo_dt].copy().reset_index(drop=True)
        if len(df) < 10:
            continue

        df["code"] = code5
        df["symbol"] = f"HK{code5}"
        df["industry"] = meta["industry"]
        df["is_consumer"] = int(meta["is_consumer"])
        df["is_food18"] = int(meta["is_food18"])

        # Event timeline features (strictly causal)
        df["date_dt"] = pd.to_datetime(df["date"])
        dt_series = df["date_dt"]
        ipo_ts = pd.Timestamp(ipo_dt)
        unlock_ts = pd.Timestamp(add_months(ipo_dt, 6))
        df["days_since_ipo"] = (dt_series - ipo_ts).dt.days.astype(float)
        df["days_to_unlock_6m"] = np.clip((unlock_ts - dt_series).dt.days.astype(float), -180.0, 180.0)
        df["in_unlock_window"] = ((df["days_to_unlock_6m"] >= -60) & (df["days_to_unlock_6m"] <= 15)).astype(float)

        # Point-in-Time HKEX Shortable status
        t_list = short_trans.get(code5, [])
        if t_list:
            t_df = pd.DataFrame(t_list, columns=["date_str", "is_shortable"])
            t_df["date_dt"] = pd.to_datetime(t_df["date_str"])
            df = pd.merge_asof(df.sort_values("date_dt"), t_df[["date_dt", "is_shortable"]].sort_values("date_dt"), on="date_dt", direction="backward")
            df["is_shortable"] = df["is_shortable"].fillna(0.0).astype(float)
            first_s_dt = pd.Timestamp(t_list[0][0])
            ds_short = (df["date_dt"] - first_s_dt).dt.days.astype(float)
            # Strictly mask future first_short_date as -1 before it happens!
            df["days_since_shortable"] = np.where(ds_short >= 0, ds_short, -1.0)
        else:
            df["is_shortable"] = 0.0
            df["days_since_shortable"] = -1.0

        # Point-in-Time SFC weekly short positions (lagged +7d)
        if code5 in sfc_groups:
            sg = sfc_groups[code5][["avail_date", "short_shares", "short_hkd"]].copy()
            sg["date_dt"] = pd.to_datetime(sg["avail_date"])
            df = pd.merge_asof(df.sort_values("date_dt"), sg[["date_dt", "short_shares", "short_hkd"]].sort_values("date_dt"), on="date_dt", direction="backward")
            df["sfc_short_shares"] = df["short_shares"].fillna(0.0)
            df["sfc_short_hkd"] = df["short_hkd"].fillna(0.0)
            df = df.drop(columns=["short_shares", "short_hkd"])
        else:
            df["sfc_short_shares"] = 0.0
            df["sfc_short_hkd"] = 0.0

        # Point-in-Time Financials (lagged +65d/+95d)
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

        # Valuation yield features (safe when earnings negative)
        df["ep_ttm"] = df["eps_ttm"] / df["raw_close"].replace(0, np.nan)
        df["bp_ttm"] = df["bps"] / df["raw_close"].replace(0, np.nan)

        # Price, momentum, volatility, liquidity & short-crowding features (all causal)
        d1_close = df["close"].iloc[0]
        df["ret_vs_d1"] = df["close"] / d1_close - 1.0
        df["dd_from_ath"] = df["close"] / df["high"].cummax() - 1.0
        df["ret_5d"] = df["close"].pct_change(5)
        df["ret_20d"] = df["close"].pct_change(20)
        df["ret_60d"] = df["close"].pct_change(60)
        df["vol_20d"] = df["close"].pct_change().rolling(20, min_periods=10).std() * np.sqrt(252)
        ma20 = df["close"].rolling(20, min_periods=10).mean()
        ma60 = df["close"].rolling(60, min_periods=20).mean()
        df["ma20_ratio"] = df["close"] / ma20 - 1.0
        df["ma60_ratio"] = df["close"] / ma60 - 1.0
        df["ma_bear_align"] = ((df["close"] < ma20) & (ma20 < ma60)).astype(float)

        df["turnover_hkd"] = df["raw_close"] * df["volume"]
        df["turnover_20d_hkd"] = df["turnover_hkd"].rolling(20, min_periods=5).mean()
        df["log_turnover_20d"] = np.log1p(df["turnover_20d_hkd"].clip(lower=0))
        vol5 = df["volume"].rolling(5, min_periods=3).mean()
        vol20 = df["volume"].rolling(20, min_periods=5).mean()
        df["vol_ratio_5_20"] = vol5 / (vol20 + 1.0)

        # Short interest dynamics
        df["days_to_cover"] = df["sfc_short_shares"] / (vol20 + 1.0)
        df["sfc_si_chg_4w"] = np.log1p(df["sfc_short_shares"]) - np.log1p(df["sfc_short_shares"].shift(20).fillna(0.0))
        df["sfc_si_to_turn20"] = df["sfc_short_hkd"] / (df["turnover_20d_hkd"] + 1e5)

        # Benchmark alignment & forward labels (execute at t+1 close -> exit at t+21 close!)
        df = df.join(bench_map, on="date")
        df["rel_ret_20d_hsi"] = df["ret_20d"] - df["bench_ret_20d"]
        df["fwd_ret_20d"] = df["close"].shift(-21) / df["close"].shift(-1) - 1.0
        df["fwd_excess_20d"] = df["fwd_ret_20d"] - df["bench_fwd_20d"]

        # Forward 20-day max upward squeeze (for Squeeze-Guard Classifier)
        # max(high[t+2 .. t+21]) / close[t+1] - 1
        fwd_high_20 = df["high"].iloc[::-1].rolling(20, min_periods=5).max().iloc[::-1].shift(-2)
        df["fwd_max_squeeze_20d"] = fwd_high_20 / df["close"].shift(-1) - 1.0
        df["squeeze_label_15pct"] = (df["fwd_max_squeeze_20d"] > 0.15).astype(float)
        df.loc[df["fwd_max_squeeze_20d"].isna(), "squeeze_label_15pct"] = np.nan

        panels.append(df)

    full_df = pd.concat(panels, ignore_index=True)
    # Clip extreme financial YoY outliers to avoid skewing linear baselines
    for c in ["rev_yoy", "ni_yoy", "ni_yoy_accel", "rev_yoy_accel", "gpm", "roe"]:
        full_df[c] = full_df[c].clip(-300, 500)
    for c in ["ep_ttm", "bp_ttm"]:
        full_df[c] = full_df[c].clip(-1.0, 2.0)

    out_path = os.path.join(DATA_DIR, "hk_ipo_panel.parquet")
    full_df.to_parquet(out_path, index=False)
    print(f"\n==> Built full panel: {len(full_df):,} stock-day rows across {full_df['code'].nunique()} stocks "
          f"({full_df['date'].min()} to {full_df['date'].max()})")
    print(f"    Shortable rows: {int(full_df['is_shortable'].sum()):,} | "
          f"Consumer stocks: {full_df[full_df['is_consumer']==1]['code'].nunique()} | "
          f"Food18 stocks: {full_df[full_df['is_food18']==1]['code'].nunique()}")


if __name__ == "__main__":
    main()
