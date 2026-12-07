#!/usr/bin/env python3
"""
Step 1: Fetch Point-in-Time HKEX Designated Short-Selling Lists (2018-as_of),
SFC Weekly Aggregated Reportable Short Positions (incremental, 2018-as_of),
and Eastmoney HKEX Main Board IPO universe (purely IPO-time criteria, no look-ahead).
"""
import argparse
import concurrent.futures
import csv
import datetime
import io
import json
import os
import re
import subprocess
import time
import urllib.request
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

CONSUMER_KEYWORDS = [
    "食物饮品", "餐饮", "农业产品", "旅游及消闲设施", "纺织及服饰",
    "家庭电器及用品", "专业零售", "百货业", "超市及便利店", "美容护理",
    "酒精饮料", "非酒精饮料", "包装食品", "乳制品", "肉类及家禽",
]

FORCE_INCLUDE_FOOD = {
    "02419", "02555", "02460", "00999", "01364", "02097",
    "02589", "06831", "03288", "06603", "02648", "06980",
    "02408", "01768", "09980", "02714", "06658", "03364",
}


def fetch_url(url, timeout=15):
    if "hkex.com.hk" in url:
        out = subprocess.check_output(
            ["curl", "-sL", "--max-time", str(timeout), "-A", HEADERS["User-Agent"], url],
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8-sig", errors="ignore")
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8-sig", errors="ignore")


def fetch_em_ipos(as_of: str):
    """Fetch ALL clean HKEX Main Board IPOs (2018-01-01 to as_of) using IPO-time criteria only."""
    print(f"[1/3] Fetching ALL HKEX Main Board IPOs (2018-01-01 to {as_of}) from Eastmoney...")
    records = []
    page = 1
    page_size = 500
    while True:
        url = (
            "https://datacenter.eastmoney.com/securities/api/data/v1/get?"
            "reportName=RPT_HKF10_INFO_ORGPROFILE"
            "&columns=SECURITY_CODE,SECURITY_NAME_ABBR,BELONG_INDUSTRY,LISTING_DATE,BELONG_MARKET,HK_SHARES"
            f"&filter=(LISTING_DATE%3E%3D%272018-01-01%27)(LISTING_DATE%3C%3D%27{as_of}%27)(BELONG_MARKET%3D%22%E9%A6%99%E6%B8%AF%E4%B8%BB%E6%9D%BF%22)"
            f"&pageNumber={page}&pageSize={page_size}&sortTypes=-1&sortColumns=LISTING_DATE"
        )
        j = json.loads(fetch_url(url, timeout=20))
        res = j.get("result") or {}
        data = res.get("data") or []
        if not data:
            break
        records.extend(data)
        if page >= res.get("pages", 1):
            break
        page += 1

    cleaned = []
    seen = set()
    for r in records:
        code = str(r.get("SECURITY_CODE", "")).strip().zfill(5)
        name = str(r.get("SECURITY_NAME_ABBR", "")).strip()
        ind = r.get("BELONG_INDUSTRY")
        ldt = str(r.get("LISTING_DATE", ""))[:10]
        if not code.isdigit():
            continue
        c_int = int(code)
        if c_int >= 10000 or (8000 <= c_int < 9000) or (2900 <= c_int < 3000):
            continue
        if any(x in name for x in ["(旧)", "(新)", "(二千)", "(一百)", "股权", "B2", "B3", "B4", "-R"]):
            continue
        if not ind or code in seen:
            continue
        seen.add(code)
        cleaned.append({
            "code": code,
            "name": name,
            "industry": str(ind).strip(),
            "listing_date": ldt,
            "is_consumer": int(any(k in str(ind) for k in CONSUMER_KEYWORDS) or code in FORCE_INCLUDE_FOOD),
            "is_food18": int(code in FORCE_INCLUDE_FOOD),
        })
    df = pd.DataFrame(cleaned).sort_values("listing_date").reset_index(drop=True)
    print(f"    Found {len(df)} clean HKEX Main Board IPOs (Consumer={df['is_consumer'].sum()}, Food18={df['is_food18'].sum()})")
    return df


def fetch_hkex_short_lists(as_of: str):
    """Incrementally fetch HKEX Designated Short-Selling CSV snapshots up to as_of."""
    as_of_compact = as_of.replace("-", "")
    print(f"[2/3] Fetching HKEX Historical Designated Short-Selling Lists (2018-01-01 to {as_of}, incremental)...")
    cache_path = os.path.join(DATA_DIR, "hkex_short_lists.json")
    date_to_codes = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            date_to_codes = json.load(f)
        print(f"    Loaded {len(date_to_codes)} cached snapshots (latest={max(date_to_codes.keys()) if date_to_codes else None})")

    page_url = "https://www.hkex.com.hk/Services/Trading/Securities/Securities-Lists/Designated-Securities-Eligible-for-Short-Selling?sc_lang=en"
    html = fetch_url(page_url, timeout=25)
    dates = sorted(set(re.findall(r"ds_list(\d{8})\.csv", html)))
    dates = [d for d in dates if "20180101" <= d <= as_of_compact]
    missing = sorted([d for d in dates if d not in date_to_codes], reverse=True)
    print(f"    Total HKEX dates={len(dates)}, missing={len(missing)}")

    failed_dates = []

    def _one(d):
        u = f"https://www.hkex.com.hk/-/media/HKEX-Market/Services/Trading/Securities/Securities-Lists/Designated-Securities-Eligible-for-Short-Selling/ds_list{d}.csv"
        for attempt in range(3):
            try:
                time.sleep(0.12)
                raw = fetch_url(u, timeout=15)
                codes = set()
                for row in csv.reader(io.StringIO(raw)):
                    if len(row) >= 5 and row[1].strip().isdigit():
                        if row[3].strip() == "HKD" and row[4].strip() == "EQTY":
                            codes.add(row[1].strip().zfill(5))
                if len(codes) > 100:
                    return d, codes
            except Exception:
                time.sleep(0.8 * (attempt + 1))
        return d, None

    if missing:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            for d, codes in ex.map(_one, missing):
                if codes is not None:
                    date_to_codes[d] = sorted(codes)
                else:
                    failed_dates.append(d)

    latest = max(date_to_codes.keys()) if date_to_codes else None
    print(f"    Parsed {len(date_to_codes)}/{len(dates)} HKEX CSV snapshots (latest={latest}, failed_this_run={len(failed_dates)})")
    if failed_dates:
        print(f"    [WARN] Failed HKEX dates sample: {failed_dates[:10]}")
    if latest is None:
        raise RuntimeError("No HKEX short-selling lists available!")
    as_of_dt = datetime.date.fromisoformat(as_of)
    latest_dt = datetime.date(int(latest[:4]), int(latest[4:6]), int(latest[6:]))
    if (as_of_dt - latest_dt).days > 14:
        print(f"    [WARN] Latest HKEX list ({latest_dt}) is >14 days older than as_of ({as_of_dt})")
    return date_to_codes


def fetch_sfc_short_positions(target_codes, as_of: str):
    """
    Incrementally fetch SFC Weekly Aggregated Reportable Short Positions up to as_of.
    Records all successfully fetched report dates in sfc_valid_weeks.json so downstream
    can distinguish 'missing SFC week' (NaN) from 'reported zero / below threshold' (0).
    """
    print(f"[3/3] Fetching SFC Weekly Short Positions (incremental up to {as_of})...")
    sfc_path = os.path.join(DATA_DIR, "sfc_short_weekly.parquet")
    weeks_path = os.path.join(DATA_DIR, "sfc_valid_weeks.json")

    cached_df = pd.read_parquet(sfc_path) if os.path.exists(sfc_path) else pd.DataFrame(
        columns=["report_date", "code", "short_shares", "short_hkd"]
    )
    if len(cached_df) > 0:
        cached_df["code"] = cached_df["code"].astype(str).str.zfill(5)

    cached_weeks = set()
    if os.path.exists(weeks_path):
        with open(weeks_path) as f:
            cached_weeks = set(json.load(f))
    elif len(cached_df) > 0:
        cached_weeks = set(cached_df["report_date"].unique().tolist())

    # Check if new stocks were added to universe vs cached SFC codes -> if incremental only,
    # fetch Fridays not yet in cached_weeks; if universe expanded significantly, fetch missing weeks or all.
    end_d = datetime.date.fromisoformat(as_of)
    fridays = []
    d = datetime.date(2018, 1, 5)
    while d <= end_d:
        fridays.append(d)
        d += datetime.timedelta(days=7)

    # Only fetch Fridays after latest cached week (or missing weeks) unless force_full
    latest_cached = max(cached_weeks) if cached_weeks else "2017-12-31"
    # If cached_df only covered previous smaller universe, fetch only new Fridays;
    # for stocks newly added to universe that were never shortable, SFC rows are empty anyway.
    pending = [dt for dt in fridays if dt.isoformat() > latest_cached]
    print(f"    Cached SFC weeks={len(cached_weeks)} (latest={latest_cached}), pending new Fridays={len(pending)}")

    target_set = set(target_codes)
    failed_weeks = []
    new_rows = []
    new_valid_weeks = set()

    def _one(dt):
        y, m, day = dt.strftime("%Y"), dt.strftime("%m"), dt.strftime("%d")
        ds = dt.strftime("%Y%m%d")
        url = f"https://www.sfc.hk/-/media/EN/pdf/spr/{y}/{m}/{day}/Short_Position_Reporting_Aggregated_Data_{ds}.csv"
        try:
            raw = fetch_url(url, timeout=10)
            if "Stock Code" not in raw[:300]:
                return dt.isoformat(), None
            out = []
            for row in csv.reader(io.StringIO(raw)):
                if len(row) >= 5 and row[1].strip().isdigit():
                    c5 = row[1].strip().zfill(5)
                    if c5 in target_set:
                        sh = float(row[3].replace(",", "").strip() or 0)
                        val = float(row[4].replace(",", "").strip() or 0)
                        out.append((dt.isoformat(), c5, sh, val))
            return dt.isoformat(), out
        except Exception:
            return dt.isoformat(), None

    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            for dt_iso, res in ex.map(_one, pending):
                if res is None:
                    failed_weeks.append(dt_iso)
                else:
                    new_valid_weeks.add(dt_iso)
                    new_rows.extend(res)

    if failed_weeks:
        print(f"    [WARN] Unavailable/Holiday SFC Fridays ({len(failed_weeks)}): {failed_weeks[:8]}")

    if new_rows:
        new_df = pd.DataFrame(new_rows, columns=["report_date", "code", "short_shares", "short_hkd"])
        full_df = pd.concat([cached_df, new_df], ignore_index=True).drop_duplicates(["report_date", "code"], keep="last")
    else:
        full_df = cached_df

    all_valid_weeks = sorted(cached_weeks | new_valid_weeks)
    full_df.to_parquet(sfc_path, index=False)
    with open(weeks_path, "w") as f:
        json.dump(all_valid_weeks, f)
    print(f"    Saved SFC dataset: {len(all_valid_weeks)} valid weeks, {len(full_df):,} stock-week rows")
    return full_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", default=datetime.date.today().isoformat(), help="As-of date YYYY-MM-DD")
    args = parser.parse_args()
    as_of = args.as_of

    ipo_df = fetch_em_ipos(as_of)
    hkex_map = fetch_hkex_short_lists(as_of)

    # IMPORTANT (No look-ahead): Research universe includes ALL Main Board IPOs (2018-as_of)
    # strictly based on IPO-time information! Never filter universe by future ever_shortable!
    # We still annotate diagnostic columns for offline reporting only.
    ever_short = set()
    first_short = {}
    for d in sorted(hkex_map.keys()):
        for c in hkex_map[d]:
            ever_short.add(c)
            if c not in first_short:
                first_short[c] = f"{d[:4]}-{d[4:6]}-{d[6:]}"

    ipo_df["ever_shortable"] = ipo_df["code"].isin(ever_short).astype(int)
    ipo_df["first_short_date"] = ipo_df["code"].map(first_short)

    print(f"\n==> Final Research Universe (ALL Main Board IPOs, zero future-shortable filter): "
          f"{len(ipo_df)} stocks (ever_shortable={ipo_df['ever_shortable'].sum()}, "
          f"consumer={ipo_df['is_consumer'].sum()}, food18={ipo_df['is_food18'].sum()})")

    ipo_df.to_csv(os.path.join(DATA_DIR, "universe_ipos.csv"), index=False)
    with open(os.path.join(DATA_DIR, "hkex_short_lists.json"), "w") as f:
        json.dump(hkex_map, f)

    fetch_sfc_short_positions(ipo_df["code"].tolist(), as_of)
    print("Step 1 completed cleanly.")


if __name__ == "__main__":
    main()
