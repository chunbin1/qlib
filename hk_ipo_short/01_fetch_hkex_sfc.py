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


EXCLUDED_NAME_TOKENS = ["(旧)", "(新)", "(二千)", "(一百)", "股权", "B2", "B3", "B4", "-R"]


def is_clean_hk_main_board_equity(code: str, name: str = "") -> bool:
    """Return True if `code` is a clean HKEX Main Board ordinary equity code (excluding GEM/rights/HDRs)."""
    c = str(code or "").strip().zfill(5)
    if not c.isdigit():
        return False
    c_int = int(c)
    if c_int <= 0 or c_int >= 10000 or (8000 <= c_int < 9000) or (2900 <= c_int < 3000):
        return False
    if name and any(tok in str(name) for tok in EXCLUDED_NAME_TOKENS):
        return False
    return True


def parse_ds_list_csv(raw_csv: str) -> tuple[list[str], dict[str, str]]:
    """Parse an official HKEX `ds_listYYYYMMDD.csv` text into Main Board HKD EQTY codes and short names."""
    codes: set[str] = set()
    names: dict[str, str] = {}
    for row in csv.reader(io.StringIO(raw_csv)):
        if len(row) >= 5 and row[1].strip().isdigit():
            if row[3].strip() == "HKD" and row[4].strip() == "EQTY":
                c5 = row[1].strip().zfill(5)
                nm = row[2].strip() if len(row) > 2 else ""
                if is_clean_hk_main_board_equity(c5, nm):
                    codes.add(c5)
                    if nm:
                        names[c5] = nm
    return sorted(codes), names


def scan_downloaded_ds_lists(
    data_dir: str = DATA_DIR,
    as_of: str | None = None,
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Scan local `ds_listYYYYMMDD.csv` snapshots in `data_dir` (and `data_dir/ds_lists`) up to `as_of`."""
    as_of_compact = as_of.replace("-", "") if as_of else "99991231"
    date_to_codes: dict[str, list[str]] = {}
    code_to_name: dict[str, str] = {}
    search_dirs = [data_dir, os.path.join(data_dir, "ds_lists")]
    seen_files: list[tuple[str, str]] = []
    for sdir in search_dirs:
        if not sdir or not os.path.isdir(sdir):
            continue
        for fn in sorted(os.listdir(sdir)):
            m = re.match(r"^ds_list(\d{8})\.csv$", fn)
            if not m:
                continue
            d = m.group(1)
            if "20180101" <= d <= as_of_compact:
                seen_files.append((d, os.path.join(sdir, fn)))

    for d, fp in sorted(seen_files, key=lambda x: x[0]):
        try:
            with open(fp, encoding="utf-8-sig", errors="ignore") as f:
                raw = f.read()
            codes, names = parse_ds_list_csv(raw)
            if codes:
                date_to_codes[d] = codes
                code_to_name.update(names)
        except Exception:
            continue
    return date_to_codes, code_to_name


def fetch_url(url, timeout=15):
    if "hkex.com.hk" in url:
        out = subprocess.check_output(
            ["curl", "-sL", "--max-time", str(timeout), "-A", HEADERS["User-Agent"], url],
            stderr=subprocess.DEVNULL,
            timeout=max(30, int(timeout) + 15),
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
        if not is_clean_hk_main_board_equity(code, name):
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
            "is_delisted_recovered": 0,
        })
    df = pd.DataFrame(cleaned).sort_values("listing_date").reset_index(drop=True)
    print(f"    Found {len(df)} clean HKEX Main Board IPOs (Consumer={df['is_consumer'].sum()}, Food18={df['is_food18'].sum()})")
    return df


def fetch_em_active_main_board_codes() -> set[str]:
    """Fetch all currently active HKEX Main Board security codes on Eastmoney (including pre-2018 listings)."""
    active: set[str] = set()
    page = 1
    page_size = 500
    while True:
        url = (
            "https://datacenter.eastmoney.com/securities/api/data/v1/get?"
            "reportName=RPT_HKF10_INFO_ORGPROFILE"
            "&columns=SECURITY_CODE,BELONG_MARKET"
            "&filter=(BELONG_MARKET%3D%22%E9%A6%99%E6%B8%AF%E4%B8%BB%E6%9D%BF%22)"
            f"&pageNumber={page}&pageSize={page_size}"
        )
        j = json.loads(fetch_url(url, timeout=20))
        res = j.get("result") or {}
        data = res.get("data") or []
        if not data:
            break
        for r in data:
            c = str(r.get("SECURITY_CODE", "")).strip().zfill(5)
            if c.isdigit():
                active.add(c)
        if page >= res.get("pages", 1):
            break
        page += 1
    return active


def fetch_em_archive_profiles(codes: list[str]) -> dict[str, dict]:
    """Look up delisted/privatized codes on Eastmoney WITHOUT active `BELONG_MARKET` filtering."""
    profiles: dict[str, dict] = {}
    clean_codes = sorted({str(c).strip().zfill(5) for c in codes if str(c).strip().isdigit()})
    for i in range(0, len(clean_codes), 40):
        batch = clean_codes[i : i + 40]
        in_clause = ",".join(f"%22{c}%22" for c in batch)
        url = (
            "https://datacenter.eastmoney.com/securities/api/data/v1/get?"
            "reportName=RPT_HKF10_INFO_ORGPROFILE"
            "&columns=SECURITY_CODE,SECURITY_NAME_ABBR,BELONG_INDUSTRY,LISTING_DATE,BELONG_MARKET"
            f"&filter=(SECURITY_CODE%20in%20({in_clause}))&pageNumber=1&pageSize=200"
        )
        try:
            j = json.loads(fetch_url(url, timeout=15))
            for r in ((j.get("result") or {}).get("data") or []):
                c5 = str(r.get("SECURITY_CODE", "")).strip().zfill(5)
                profiles[c5] = {
                    "name": str(r.get("SECURITY_NAME_ABBR") or "").strip(),
                    "industry": str(r.get("BELONG_INDUSTRY") or "").strip(),
                    "listing_date": str(r.get("LISTING_DATE") or "")[:10],
                }
        except Exception:
            continue
    return profiles


def reconcile_universe_with_historical_ds_lists(
    ipo_df: pd.DataFrame,
    hkex_map: dict[str, list[str]] | None = None,
    *,
    ds_dir: str | None = DATA_DIR,
    as_of: str | None = None,
    code_names: dict[str, str] | None = None,
    active_em_codes: set[str] | None = None,
    archive_profiles: dict[str, dict] | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """
    Reconcile Eastmoney's current IPO list against historical HKEX `ds_listYYYYMMDD.csv` short-selling lists.
    Identifies historical shortable Main Board equities that disappeared from Eastmoney's active list
    (delisted / privatized buyout targets) and retains them in the candidate universe instead of silently dropping them.
    """
    as_of_compact = as_of.replace("-", "") if as_of else "99991231"
    merged_map: dict[str, list[str]] = {}
    if hkex_map:
        for d, codes in hkex_map.items():
            if "20180101" <= str(d) <= as_of_compact:
                merged_map[str(d)] = sorted(
                    {str(c).strip().zfill(5) for c in codes if is_clean_hk_main_board_equity(str(c))}
                )

    merged_names: dict[str, str] = dict(code_names or {})
    if ds_dir:
        local_map, local_names = scan_downloaded_ds_lists(ds_dir, as_of=as_of)
        for d, codes in local_map.items():
            existing = set(merged_map.get(d, []))
            merged_map[d] = sorted(existing | set(codes))
        merged_names.update(local_names)

    first_short: dict[str, str] = {}
    last_short: dict[str, str] = {}
    for d in sorted(merged_map.keys()):
        d_iso = f"{d[:4]}-{d[4:6]}-{d[6:]}"
        for c in merged_map[d]:
            if c not in first_short:
                first_short[c] = d_iso
            last_short[c] = d_iso

    base_cols = ["code", "name", "industry", "listing_date", "is_consumer", "is_food18", "is_delisted_recovered"]
    if ipo_df is None or len(ipo_df) == 0:
        df = pd.DataFrame(columns=base_cols)
    else:
        df = ipo_df.copy()
        df["code"] = df["code"].astype(str).str.strip().str.zfill(5)
        if "is_delisted_recovered" not in df.columns:
            df["is_delisted_recovered"] = 0

    known_codes = set(df["code"].tolist())
    active_set = {str(c).strip().zfill(5) for c in active_em_codes} if active_em_codes is not None else None
    arch_map = archive_profiles or {}

    recovered_rows: list[dict] = []
    for c5 in sorted(first_short.keys()):
        if c5 in known_codes:
            continue
        # If Eastmoney's full active Main Board set is known and contains c5, c5 is an active pre-2018 listing (not delisted)
        if active_set is not None and c5 in active_set:
            continue

        prof = arch_map.get(c5, {})
        nm = str(prof.get("name") or merged_names.get(c5) or f"HK{c5}").strip()
        if not is_clean_hk_main_board_equity(c5, nm):
            continue

        ldt = str(prof.get("listing_date") or "")[:10]
        if len(ldt) == 10 and ldt[4:5] == "-" and ldt[7:8] == "-":
            if ldt < "2018-01-01" or (as_of and ldt > as_of):
                continue
        else:
            # Conservative causal fallback when Eastmoney purged the delisted security profile completely
            ldt = first_short[c5]

        ind = str(prof.get("industry") or "").strip() or "未知(退市/私有化)"
        recovered_rows.append(
            {
                "code": c5,
                "name": nm,
                "industry": ind,
                "listing_date": ldt,
                "is_consumer": int(any(k in ind for k in CONSUMER_KEYWORDS) or c5 in FORCE_INCLUDE_FOOD),
                "is_food18": int(c5 in FORCE_INCLUDE_FOOD),
                "is_delisted_recovered": 1,
            }
        )

    if recovered_rows:
        df = pd.concat([df, pd.DataFrame(recovered_rows)], ignore_index=True)

    ever_short = set(first_short.keys())
    df["ever_shortable"] = df["code"].isin(ever_short).astype(int)
    df["first_short_date"] = df["code"].map(first_short)
    df["last_short_date"] = df["code"].map(last_short)
    df = df.sort_values(["listing_date", "code"]).reset_index(drop=True)
    return df, merged_map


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

    ds_cache_dir = os.path.join(DATA_DIR, "ds_lists")
    os.makedirs(ds_cache_dir, exist_ok=True)
    local_map, code_names = scan_downloaded_ds_lists(DATA_DIR, as_of=as_of)
    for d_loc, c_loc in local_map.items():
        date_to_codes.setdefault(d_loc, c_loc)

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
                codes, names = parse_ds_list_csv(raw)
                if len(codes) > 100:
                    try:
                        with open(os.path.join(ds_cache_dir, f"ds_list{d}.csv"), "w", encoding="utf-8") as f_csv:
                            f_csv.write(raw)
                    except Exception:
                        pass
                    return d, codes, names
            except Exception:
                time.sleep(0.8 * (attempt + 1))
        return d, None, {}

    if missing:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            for d, codes, names in ex.map(_one, missing):
                if codes is not None:
                    date_to_codes[d] = sorted(codes)
                    code_names.update(names)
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


def fetch_sfc_short_positions(target_codes, as_of: str, force_full: bool = False):
    """
    Incrementally fetch SFC Weekly Aggregated Reportable Short Positions up to as_of.
    Pass force_full=True when expanding the universe or backfilling missed weeks.
    Records all successfully fetched report dates in sfc_valid_weeks.json so downstream
    can distinguish 'missing SFC week' (NaN) from 'reported zero / below threshold' (0).
    """
    print(f"[3/3] Fetching SFC Weekly Short Positions ({'FULL' if force_full else 'incremental'} up to {as_of})...")
    sfc_path = os.path.join(DATA_DIR, "sfc_short_weekly.parquet")
    weeks_path = os.path.join(DATA_DIR, "sfc_valid_weeks.json")

    if force_full or not os.path.exists(sfc_path):
        cached_df = pd.DataFrame(columns=["report_date", "code", "short_shares", "short_hkd"])
        cached_weeks = set()
    else:
        cached_df = pd.read_parquet(sfc_path)
        if len(cached_df) > 0:
            cached_df["code"] = cached_df["code"].astype(str).str.zfill(5)
        if os.path.exists(weeks_path):
            with open(weeks_path) as f:
                cached_weeks = set(json.load(f))
        elif len(cached_df) > 0:
            cached_weeks = set(cached_df["report_date"].unique().tolist())
        else:
            cached_weeks = set()

    end_d = datetime.date.fromisoformat(as_of)
    fridays = []
    d = datetime.date(2018, 1, 5)
    while d <= end_d:
        fridays.append(d)
        d += datetime.timedelta(days=7)

    latest_cached = max(cached_weeks) if cached_weeks else "2017-12-31"
    pending = fridays if force_full else [dt for dt in fridays if dt.isoformat() > latest_cached]
    print(f"    Cached SFC weeks={len(cached_weeks)} (latest={latest_cached}), pending Fridays={len(pending)}")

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
    from zoneinfo import ZoneInfo

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--as-of",
        default=datetime.datetime.now(ZoneInfo("Asia/Hong_Kong")).date().isoformat(),
        help="As-of date YYYY-MM-DD",
    )
    parser.add_argument("--force-sfc", action="store_true", help="Force full SFC weekly re-fetch (use after universe expansion)")
    args = parser.parse_args()
    as_of = args.as_of

    ipo_df = fetch_em_ipos(as_of)
    hkex_map = fetch_hkex_short_lists(as_of)

    active_em_codes = fetch_em_active_main_board_codes()
    ever_short_raw = {c for codes in hkex_map.values() for c in codes}
    disappeared_candidates = sorted(ever_short_raw - set(ipo_df["code"]) - active_em_codes)
    archive_profiles = fetch_em_archive_profiles(disappeared_candidates) if disappeared_candidates else {}

    # Reconcile against historical HKEX ds_list snapshots so delisted / privatized stocks that vanished
    # from Eastmoney's current active list are explicitly retained in `universe_ipos.csv` (zero silent drops!).
    ipo_df, hkex_map = reconcile_universe_with_historical_ds_lists(
        ipo_df,
        hkex_map,
        ds_dir=DATA_DIR,
        as_of=as_of,
        active_em_codes=active_em_codes,
        archive_profiles=archive_profiles,
    )
    n_rec = int(ipo_df["is_delisted_recovered"].sum()) if "is_delisted_recovered" in ipo_df.columns else 0

    print(
        f"\n==> Final Research Universe (ALL Main Board IPOs + recovered delisted shortables): "
        f"{len(ipo_df)} stocks (recovered_delisted={n_rec}, ever_shortable={ipo_df['ever_shortable'].sum()}, "
        f"consumer={ipo_df['is_consumer'].sum()}, food18={ipo_df['is_food18'].sum()})"
    )

    ipo_df.to_csv(os.path.join(DATA_DIR, "universe_ipos.csv"), index=False)
    with open(os.path.join(DATA_DIR, "hkex_short_lists.json"), "w") as f:
        json.dump(hkex_map, f)

    fetch_sfc_short_positions(ipo_df["code"].tolist(), as_of, force_full=args.force_sfc)
    print("Step 1 completed cleanly.")


if __name__ == "__main__":
    main()
