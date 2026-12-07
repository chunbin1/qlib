#!/usr/bin/env python3
"""
Step 1: Fetch Point-in-Time HKEX Designated Short-Selling Lists (2018-2026),
SFC Weekly Aggregated Reportable Short Positions (2018-2026),
and Eastmoney HKEX Main Board IPO universe (2018-2026).
"""
import concurrent.futures
import csv
import datetime
import io
import json
import os
import re
import urllib.request
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# Consumer / food industries in Eastmoney HK classification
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
        import subprocess
        out = subprocess.check_output(
            ["curl", "-sL", "--max-time", str(timeout), "-A", HEADERS["User-Agent"], url],
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8-sig", errors="ignore")
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8-sig", errors="ignore")


def fetch_em_ipos():
    print("[1/3] Fetching HKEX Main Board IPOs (2018-01-01 to 2026-12-07) from Eastmoney...")
    records = []
    page = 1
    page_size = 500
    while True:
        url = (
            "https://datacenter.eastmoney.com/securities/api/data/v1/get?"
            "reportName=RPT_HKF10_INFO_ORGPROFILE"
            "&columns=SECURITY_CODE,SECURITY_NAME_ABBR,BELONG_INDUSTRY,LISTING_DATE,BELONG_MARKET,HK_SHARES"
            "&filter=(LISTING_DATE%3E%3D%272018-01-01%27)(LISTING_DATE%3C%3D%272026-12-07%27)(BELONG_MARKET%3D%22%E9%A6%99%E6%B8%AF%E4%B8%BB%E6%9D%BF%22)"
            f"&pageNumber={page}&pageSize={page_size}&sortTypes=-1&sortColumns=LISTING_DATE"
        )
        j = json.loads(fetch_url(url, timeout=20))
        res = j.get("result") or {}
        data = res.get("data") or []
        if not data:
            break
        records.extend(data)
        total_pages = res.get("pages", 1)
        if page >= total_pages:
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
        # Filter out bonds/RMB counters/temporary counters/GEM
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
    df = pd.DataFrame(cleaned).sort_values("listing_date")
    print(f"    Found {len(df)} clean HKEX Main Board IPOs (2018-2026), Consumer={df['is_consumer'].sum()}")
    return df


def fetch_hkex_short_lists():
    print("[2/3] Fetching HKEX Historical Designated Short-Selling Lists (2018-2026, incremental)...")
    cache_path = os.path.join(DATA_DIR, "hkex_short_lists.json")
    date_to_codes = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            date_to_codes = json.load(f)
        print(f"    Loaded {len(date_to_codes)} cached snapshots (latest={max(date_to_codes.keys()) if date_to_codes else None})")

    page_url = "https://www.hkex.com.hk/Services/Trading/Securities/Securities-Lists/Designated-Securities-Eligible-for-Short-Selling?sc_lang=en"
    html = fetch_url(page_url, timeout=25)
    dates = sorted(set(re.findall(r"ds_list(\d{8})\.csv", html)))
    dates = [d for d in dates if "20180101" <= d <= "20261207"]
    missing = [d for d in dates if d not in date_to_codes]
    # Prioritize 2023-2026 first so recent history is guaranteed complete
    missing = sorted(missing, reverse=True)
    print(f"    Total HKEX dates={len(dates)}, missing={len(missing)}")

    def _one(d):
        import time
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

    print(f"    Parsed {len(date_to_codes)}/{len(dates)} HKEX CSV snapshots (latest={max(date_to_codes.keys())})")
    assert "20261207" in date_to_codes, "Latest HKEX list 20261207 missing!"
    return date_to_codes


def fetch_sfc_short_positions(target_codes):
    print("[3/3] Fetching SFC Weekly Aggregated Reportable Short Positions (2018-2026)...")
    # Generate all Fridays from 2018-01-05 to 2026-12-04
    fridays = []
    d = datetime.date(2018, 1, 5)
    end_d = datetime.date(2026, 12, 4)
    while d <= end_d:
        fridays.append(d)
        d += datetime.timedelta(days=7)

    target_set = set(target_codes)

    def _one(dt):
        y, m, day = dt.strftime("%Y"), dt.strftime("%m"), dt.strftime("%d")
        ds = dt.strftime("%Y%m%d")
        url = f"https://www.sfc.hk/-/media/EN/pdf/spr/{y}/{m}/{day}/Short_Position_Reporting_Aggregated_Data_{ds}.csv"
        try:
            raw = fetch_url(url, timeout=10)
            out = []
            for row in csv.reader(io.StringIO(raw)):
                if len(row) >= 5 and row[1].strip().isdigit():
                    c5 = row[1].strip().zfill(5)
                    if c5 in target_set:
                        sh = float(row[3].replace(",", "").strip() or 0)
                        val = float(row[4].replace(",", "").strip() or 0)
                        out.append((dt.isoformat(), c5, sh, val))
            return out
        except Exception:
            return []

    all_rows = []
    ok_weeks = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        for res in ex.map(_one, fridays):
            if res:
                ok_weeks += 1
                all_rows.extend(res)

    df = pd.DataFrame(all_rows, columns=["report_date", "code", "short_shares", "short_hkd"])
    print(f"    Parsed {ok_weeks} SFC weekly CSVs -> {len(df)} stock-week observations")
    return df


def main():
    ipo_df = fetch_em_ipos()
    hkex_map = fetch_hkex_short_lists()

    # Determine ever-shortable codes across 2018-2026
    ever_short = set()
    first_short = {}
    for d in sorted(hkex_map.keys()):
        for c in hkex_map[d]:
            ever_short.add(c)
            if c not in first_short:
                first_short[c] = f"{d[:4]}-{d[4:6]}-{d[6:]}"

    ipo_df["ever_shortable"] = ipo_df["code"].isin(ever_short).astype(int)
    ipo_df["first_short_date"] = ipo_df["code"].map(first_short)

    # Universe: all Main Board IPOs (2018-2026) that were either ever shortable OR consumer/food18
    univ_df = ipo_df[(ipo_df["ever_shortable"] == 1) | (ipo_df["is_consumer"] == 1)].copy()
    univ_df = univ_df.reset_index(drop=True)
    print(f"\n==> Final Research Universe: {len(univ_df)} HKEX Main Board IPOs "
          f"(ever_shortable={univ_df['ever_shortable'].sum()}, consumer={univ_df['is_consumer'].sum()}, food18={univ_df['is_food18'].sum()})")

    univ_df.to_csv(os.path.join(DATA_DIR, "universe_ipos.csv"), index=False)
    with open(os.path.join(DATA_DIR, "hkex_short_lists.json"), "w") as f:
        json.dump(hkex_map, f)

    sfc_path = os.path.join(DATA_DIR, "sfc_short_weekly.parquet")
    if os.path.exists(sfc_path) and len(pd.read_parquet(sfc_path)) > 60000:
        print(f"[3/3] Using cached {sfc_path}")
    else:
        sfc_df = fetch_sfc_short_positions(univ_df["code"].tolist())
        sfc_df.to_parquet(sfc_path, index=False)
    print("Saved universe_ipos.csv, hkex_short_lists.json, sfc_short_weekly.parquet successfully.")


if __name__ == "__main__":
    main()
