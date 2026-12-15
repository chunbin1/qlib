"""Fetch and cache full forensic dataset for 诺安多策略 (320016.OF / 023350.OF).

Sources:
1. Pre-fetched Hithink NAV scratch file (`320016_nav.json`)
2. Hithink Financial-API (`HithinkProvider._api`, never logging keys/URLs):
   profile, financials (indicators, income statements, balance sheets), asset allocation, diagnostics.
3. Eastmoney FundArchivesDatas via AkShare helper:
   - Full semi-annual & annual holdings (month=6 & month=12, ALL stocks, not truncated to 10/100!)
   - Quarterly top holdings (Q1/Q3)
   - Scale & flow history (`gmbd`) for both A-class (320016) and C-class (023350)
   - Cumulative buy/sell stock disclosures (`fund_portfolio_change_em`)
   - Industry allocation (`fund_portfolio_industry_allocation_em`)
"""
from __future__ import annotations

import json
import os
import re
import time
from io import StringIO
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import akshare as ak
import pandas as pd
from akshare.fund.fund_portfolio_em import _get_fund_archives_data
from bs4 import BeautifulSoup

from cn_data_hub.providers.hithink import HithinkProvider

CACHE_DIR = Path("~/.qlib/cn_limit_lab_cache/forensics").expanduser()
SCRATCH_NAV = Path("/Users/lee/.gemini/antigravity/brain/2333a8ef-4960-427a-8117-3d52909db03e/scratch/320016_nav.json")


def _clean_holdings_table(tb: pd.DataFrame, period_label: str) -> pd.DataFrame:
    df = tb.copy()
    # Normalize whitespace inside column names
    df.columns = [re.sub(r"\s+", "", str(c)) for c in df.columns]
    code_col = next(c for c in df.columns if "股票代码" in c)
    name_col = next(c for c in df.columns if "股票名称" in c)
    ratio_col = next(c for c in df.columns if "占净值比例" in c)
    shares_col = next((c for c in df.columns if "持股数" in c), None)
    mv_col = next((c for c in df.columns if "持仓市值" in c), None)

    out = pd.DataFrame()
    out["ticker"] = df[code_col].astype(str).str.strip().str.zfill(6)
    out["name"] = df[name_col].astype(str).str.strip()
    out["hold_ratio_pct"] = pd.to_numeric(
        df[ratio_col].astype(str).str.replace("%", "", regex=False).str.replace(",", "", regex=False),
        errors="coerce",
    )
    out["shares_wan"] = (
        pd.to_numeric(df[shares_col].astype(str).str.replace(",", "", regex=False), errors="coerce")
        if shares_col
        else float("nan")
    )
    out["mv_wan"] = (
        pd.to_numeric(df[mv_col].astype(str).str.replace(",", "", regex=False), errors="coerce")
        if mv_col
        else float("nan")
    )
    out["period_label"] = period_label
    # Extract YYYY and quarter
    m = re.search(r"(\d{4})年(\d)季度", period_label)
    if m:
        yr, q = int(m.group(1)), int(m.group(2))
        q_end = {1: f"{yr}-03-31", 2: f"{yr}-06-30", 3: f"{yr}-09-30", 4: f"{yr}-12-31"}[q]
        out["report_date"] = q_end
        out["quarter"] = f"{yr}Q{q}"
    else:
        out["report_date"] = ""
        out["quarter"] = period_label
    out["rank"] = range(1, len(out) + 1)
    return out


def fetch_all_holdings(symbol: str = "320016", years: tuple[str, ...] = ("2022", "2023", "2024", "2025", "2026")) -> pd.DataFrame:
    """Pull ALL available holdings, preferring full semi-annual (Q2) and annual (Q4) lists."""
    best_by_quarter: dict[str, pd.DataFrame] = {}

    for yr in years:
        for mo in ("", "6", "12"):
            try:
                d = _get_fund_archives_data(
                    symbol=symbol,
                    data_type="jjcc",
                    referer_page="ccmx",
                    extra_params={"topline": "100", "year": yr, "month": mo},
                )
            except Exception as exc:
                print(f"  [warn] jjcc {yr} mo={mo} failed: {exc}")
                continue
            html = d.get("content", "")
            if not html or "<table" not in html:
                continue
            soup = BeautifulSoup(html, "lxml")
            labels = [x.text.split("\xa0\xa0")[1].strip() if "\xa0\xa0" in x.text else x.text.strip() for x in soup.find_all("h4", class_="t")]
            try:
                tables = pd.read_html(StringIO(html), converters={"股票代码": str})
            except Exception as exc:
                print(f"  [warn] read_html {yr} mo={mo} failed: {exc}")
                continue
            for lbl, tb in zip(labels, tables):
                if tb.empty:
                    continue
                cleaned = _clean_holdings_table(tb, lbl)
                qkey = str(cleaned["quarter"].iloc[0])
                # Keep the largest disclosure for each quarter (e.g., full 354 rows over truncated 100 rows)
                if qkey not in best_by_quarter or len(cleaned) > len(best_by_quarter[qkey]):
                    best_by_quarter[qkey] = cleaned
            time.sleep(0.15)

    if not best_by_quarter:
        return pd.DataFrame()
    all_df = pd.concat(best_by_quarter.values(), ignore_index=True)
    all_df = all_df.sort_values(["report_date", "rank"]).reset_index(drop=True)
    return all_df


def fetch_scale_history(symbol: str) -> pd.DataFrame:
    d = _get_fund_archives_data(symbol=symbol, data_type="gmbd", referer_page="gmbd", extra_params={})
    html = d.get("content", "")
    if not html or "<table" not in html:
        return pd.DataFrame()
    tb = pd.read_html(StringIO(html))[0]
    tb.columns = [re.sub(r"\s+", "", str(c)) for c in tb.columns]
    for col in tb.columns:
        tb[col] = tb[col].astype(str).str.strip()
    tb["symbol"] = symbol
    return tb


def fetch_hithink_bundle() -> dict[str, Any]:
    p = HithinkProvider()
    out: dict[str, Any] = {}
    if not p.available():
        print("  [warn] HithinkProvider not available")
        return out
    calls = [
        ("profile_A", "/api/fund/profile/detail", {"thscode": "320016.OF"}),
        ("profile_C", "/api/fund/profile/detail", {"thscode": "023350.OF"}),
        ("holdings_latest", "/api/fund/portfolio/holdings", {"thscode": "320016.OF"}),
        ("asset_allocation", "/api/fund/portfolio/asset-allocation", {"thscode": "320016.OF"}),
        ("financial_indicators", "/api/fund/financials/indicators", {"thscode": "320016.OF"}),
        ("income_statements", "/api/fund/financials/income-statements", {"thscode": "320016.OF"}),
        ("balance_sheets", "/api/fund/financials/balance-sheets", {"thscode": "320016.OF"}),
        ("diagnostics", "/api/fund/diagnostics/detail", {"thscode": "320016.OF"}),
        ("holders_detail", "/api/fund/holders/detail", {"thscode": "320016.OF", "merge_scope": "all"}),
    ]
    for key, path, params in calls:
        try:
            out[key] = p._api(path, params)
            print(f"  [hithink] OK {key}")
        except Exception as exc:
            print(f"  [hithink] ERR {key}: {type(exc).__name__}: {exc}")
    # Also try manager style / experience if manager_id found
    try:
        mgrs = out.get("profile_A", {}).get("item", [{}])[0].get("manager_info", [])
        out["managers"] = {}
        for m in mgrs:
            mid = m.get("manager_id")
            if mid:
                try:
                    out["managers"][mid] = {
                        "detail": p._api("/api/fund/managers/detail", {"manager_id": mid}),
                        "style": p._api("/api/fund/managers/investment-style", {"manager_id": mid}),
                    }
                    print(f"  [hithink] OK manager {mid}")
                except Exception as exc:
                    print(f"  [hithink] ERR manager {mid}: {exc}")
    except Exception:
        pass
    return out


def fetch_portfolio_changes(symbol: str = "320016") -> pd.DataFrame:
    frames = []
    for yr in ("2023", "2024", "2025", "2026"):
        for ind in ("累计买入", "累计卖出"):
            try:
                df = ak.fund_portfolio_change_em(symbol=symbol, indicator=ind, date=yr)
                if df is not None and not df.empty:
                    df["indicator"] = ind
                    df["year"] = yr
                    frames.append(df)
            except Exception as exc:
                print(f"  [warn] change_em {yr} {ind}: {exc}")
            time.sleep(0.1)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def fetch_industry_alloc(symbol: str = "320016") -> pd.DataFrame:
    frames = []
    for yr in ("2023", "2024", "2025", "2026"):
        try:
            df = ak.fund_portfolio_industry_allocation_em(symbol=symbol, date=yr)
            if df is not None and not df.empty:
                frames.append(df)
        except Exception as exc:
            print(f"  [warn] industry_alloc {yr}: {exc}")
        time.sleep(0.1)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates().reset_index(drop=True)


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print("=== 1. Parsing 320016 NAV ===")
    nav_raw = json.loads(SCRATCH_NAV.read_text(encoding="utf-8"))
    nav_df = pd.DataFrame(nav_raw["item"])
    nav_df["date"] = pd.to_datetime(nav_df["nav_date"], unit="ms", utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize()
    nav_df = nav_df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    nav_df.to_parquet(CACHE_DIR / "320016_nav.parquet", index=False)
    print(f"  Saved 320016_nav.parquet: {len(nav_df)} rows ({nav_df['date'].min().date()} ~ {nav_df['date'].max().date()})")

    print("\n=== 2. Fetching Full Holdings (Eastmoney jjcc) ===")
    hold_df = fetch_all_holdings("320016")
    hold_df.to_parquet(CACHE_DIR / "320016_holdings_full.parquet", index=False)
    summary = hold_df.groupby(["report_date", "quarter"]).agg(
        n_stocks=("ticker", "count"),
        sum_ratio_pct=("hold_ratio_pct", "sum"),
        sum_mv_wan=("mv_wan", "sum"),
        top10_ratio_pct=("hold_ratio_pct", lambda s: s.iloc[:10].sum()),
    )
    print(summary.to_string())

    print("\n=== 3. Fetching AUM / Scale History (320016 A + 023350 C) ===")
    scale_frames = []
    for sym in ("320016", "023350"):
        try:
            sdf = fetch_scale_history(sym)
            if not sdf.empty:
                scale_frames.append(sdf)
                print(f"  {sym} gmbd rows: {len(sdf)}")
        except Exception as exc:
            print(f"  [warn] gmbd {sym}: {exc}")
    if scale_frames:
        scale_df = pd.concat(scale_frames, ignore_index=True)
        scale_df.to_parquet(CACHE_DIR / "320016_scale_history.parquet", index=False)

    print("\n=== 4. Fetching Portfolio Cumulative Buy/Sell & Industry Allocation ===")
    chg_df = fetch_portfolio_changes("320016")
    if not chg_df.empty:
        chg_df.to_parquet(CACHE_DIR / "320016_portfolio_changes.parquet", index=False)
        print(f"  Saved 320016_portfolio_changes.parquet: {len(chg_df)} rows")

    ind_df = fetch_industry_alloc("320016")
    if not ind_df.empty:
        ind_df.to_parquet(CACHE_DIR / "320016_industry_alloc.parquet", index=False)
        print(f"  Saved 320016_industry_alloc.parquet: {len(ind_df)} rows")

    print("\n=== 5. Fetching Hithink Financials & Metadata ===")
    ht = fetch_hithink_bundle()
    (CACHE_DIR / "320016_hithink_meta.json").write_text(json.dumps(ht, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  Saved 320016_hithink_meta.json ({len(ht)} sections)")


if __name__ == "__main__":
    main()
