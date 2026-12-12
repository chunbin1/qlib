"""US Apex Step 1: Build dynamic SPX+NDX universe, clean daily/5m data, and prepare PIT news for FinBERT."""
from __future__ import annotations

import argparse
import bisect
import concurrent.futures
import gzip
import json
import os
import re
import time
from collections.abc import Callable
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml

CBQ_DATA = Path("/Users/lee/code/cb-quant/data")
CACHE_DIR = Path("~/.qlib/us_apex_cache").expanduser()
CACHE_DIR.mkdir(parents=True, exist_ok=True)

ET = ZoneInfo("America/New_York")
START_DATE = "2014-01-01"
MACRO_ETFS = ["SPY", "QQQ", "SPMO", "BIL", "TLT", "GLD", "IWM"]

RENAMES: dict[str, str] = {
    "FB": "META", "ANTM": "ELV", "ABC": "COR", "BLL": "BALL", "FBHS": "FBIN", "FLT": "CPAY", "GPS": "GAP",
    "HFC": "DINO", "NLOK": "GEN", "PEAK": "DOC", "PKI": "RVTY", "RE": "EG", "WLTW": "WTW", "FI": "FISV",
    "DISCA": "WBD", "ERTS": "EA", "HANS": "MNST", "RIMM": "BB", "KFT": "MDLZ", "CTRP": "TCOM",
    "UAUA": "UAL", "MICC": "TIGO", "VIP": "VEON",
}
RENAME_DEPTH = 3


def load_rename_map() -> dict[str, str]:
    table = dict(RENAMES)
    sym_path = CBQ_DATA / "symbols.json"
    if sym_path.is_file():
        try:
            raw = json.loads(sym_path.read_text(encoding="utf-8"))
            for old, info in (raw or {}).items():
                if isinstance(info, dict) and info.get("rename"):
                    table[str(old).strip().upper()] = str(info["rename"]).strip().upper()
        except Exception:
            pass
    return table


def make_renamer(table: dict[str, str] | None = None) -> Callable[[str], str]:
    mp = load_rename_map() if table is None else table

    def rename(sym: str) -> str:
        s = sym.strip().upper()
        for _ in range(RENAME_DEPTH):
            nxt = mp.get(s)
            if not nxt or nxt == s:
                break
            s = nxt
        return s

    return rename


def _to_parquet_atomic(df: pd.DataFrame, path: Path, *, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=index)
    tmp.replace(path)

NOISE_RE = re.compile(
    r"Invested .* In|Would Be Worth|10 Years Ago|20 Years Ago|5 Years Ago|If You Invested|"
    r"Ex-Dividend|Dividend Date|Porsche|Net Worth|Fun Fact|Here's How Much|"
    r"Earnings Preview|Preview:|A Preview Of|Earnings Outlook For|Unusual Options|Options Activity|"
    r"Short Interest|Whales|Analyst Ratings for|Analysts Have This to Say|What Analysts Are Saying|"
    r"Price Over Earnings|P/E|Looking Into|A Look Into|How Is The Market Feeling|Stands With Analysts|"
    r"Analyst Expectations for|Earnings Scheduled|Stocks Moving|Mid-Day|Mid-Afternoon|Pre-Market|"
    r"Premarket|After-Hours|Movers|Trading Higher|Trading Lower|Shares Are|Final Trades|"
    r"Insiders Are|Stocks To Watch|\d+ Stocks|Market Update|What's Going On With|Why .* Shares|"
    r"Here's Why|Is It Time|Should You|Benzinga's|Price Action:|Technical Alert|Debt\b|Market Cap|"
    r"Dividend Yield|Peers|Short Sellers",
    re.I,
)
BOT_AUTHORS = {"Benzinga Insights", "Benzinga Neuro"}
EARN_RE = re.compile(
    r"\b(?:Q[1-4]|EPS|Earnings|Sales|Revenues?|Guidance|Outlook|Forecast)\b.*\b(?:Beats?|Miss(?:es)?|Raises?|Lowers?|Cuts?|Reports?|Tops?|In-Line)\b"
    r"|\bReports Q[1-4]\b|\bRaises (?:FY|Guidance|Outlook)|\bCuts (?:FY|Guidance|Outlook)",
    re.I,
)
ANALYST_RE = re.compile(
    r"\b(?:Upgrades?|Downgrades?|Price Target|Initiates|Maintains|Reiterates|Outperform|Overweight|Underperform|Underweight)\b",
    re.I,
)


def pick_best_daily_file(sym: str) -> Path | None:
    ib_dir = CBQ_DATA / "ib"
    for suffix in ["_1d_20y.csv", "_1d_10y.csv", "_1d_5y.csv", "_1d_3y.csv", "_1d_1y.csv"]:
        p = ib_dir / f"{sym}{suffix}"
        if p.exists() and p.stat().st_size > 100:
            return p
    alp = CBQ_DATA / "alpaca" / f"{sym}_1d.csv"
    if alp.exists() and alp.stat().st_size > 100:
        return alp
    return None


def load_daily_csv(sym: str, end_date: str | None = None) -> pd.DataFrame | None:
    p = pick_best_daily_file(sym)
    if p is None:
        return None
    df = pd.read_csv(p)
    if df.empty or "date" not in df.columns:
        return None
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d", errors="coerce")
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"]).copy()
    df = df[(df["volume"] > 0) & (df["open"] > 0) & (df["close"] > 0)]
    df = df.drop_duplicates(subset=["date"]).sort_values("date")
    df = df[df["date"] >= START_DATE]
    if end_date:
        df = df[df["date"] <= end_date]
    if len(df) < 10:
        return None
    df["symbol"] = sym
    return df[["date", "symbol", "open", "high", "low", "close", "volume"]]


def load_ndx_snapshots(rename: Callable[[str], str] | None = None) -> tuple[list[tuple[pd.Timestamp, set[str]]], set[str]]:
    ren = rename or make_renamer()
    ndx_dir = CBQ_DATA / "universes" / "NDX"
    snaps: list[tuple[pd.Timestamp, set[str]]] = []
    all_ndx: set[str] = set()
    for yf in sorted(ndx_dir.glob("*.yaml")):
        yr = int(yf.stem)
        if yr < 2014:
            continue
        data = yaml.safe_load(yf.read_text(encoding="utf-8")) or {}
        cur = {ren(str(t)) for t in (data.get("tickers_on_Jan_1") or []) if str(t).strip()}
        all_ndx |= cur
        snaps.append((pd.Timestamp(f"{yr}-01-01"), set(cur)))
        changes = data.get("changes") or {}
        for d_str in sorted(changes.keys()):
            ch = changes[d_str] or {}
            diffs = {ren(str(t)) for t in (ch.get("difference") or []) if str(t).strip()}
            unions = {ren(str(t)) for t in (ch.get("union") or []) if str(t).strip()}
            cur = (cur - diffs) | unions
            all_ndx |= cur
            snaps.append((pd.Timestamp(d_str), set(cur)))
    snaps.sort(key=lambda x: x[0])
    return snaps, all_ndx


def build_universe_and_daily(
    end_date: str | None = None,
    rename: Callable[[str], str] | None = None,
) -> tuple[pd.DatetimeIndex, set[str]]:
    t0 = time.time()
    ren = rename or make_renamer()
    spx_df = pd.read_csv(CBQ_DATA / "universes" / "SPX_history.csv")
    spx_df["date"] = pd.to_datetime(spx_df["date"])
    spx_df = spx_df.sort_values("date").reset_index(drop=True)
    pre_snaps = spx_df[spx_df["date"] <= START_DATE]
    init_idx = pre_snaps.index[-1] if len(pre_snaps) > 0 else 0
    rel_snaps = spx_df.iloc[init_idx:].copy()

    spx_snaps: list[tuple[pd.Timestamp, set[str]]] = []
    all_spx: set[str] = set()
    for _, row in rel_snaps.iterrows():
        ts = {ren(t) for t in str(row["tickers"]).split(",") if t.strip()}
        all_spx |= ts
        spx_snaps.append((row["date"], ts))

    ndx_snaps, all_ndx = load_ndx_snapshots(ren)
    all_syms = all_spx | all_ndx | set(MACRO_ETFS)
    print(f"[Universe] SPX={len(all_spx)}, NDX={len(all_ndx)}, Union+ETFs={len(all_syms)}")

    spy_df = load_daily_csv("SPY", end_date=end_date)
    assert spy_df is not None and not spy_df.empty
    calendar = pd.DatetimeIndex(spy_df["date"].sort_values().unique())
    eff_end = calendar[-1].strftime("%Y-%m-%d")
    print(f"[Daily] Dynamic calendar end_date={eff_end} ({len(calendar)} trading days)")

    dfs = []
    missing = []
    for sym in sorted(all_syms):
        d = load_daily_csv(sym, end_date=eff_end)
        if d is None:
            missing.append(sym)
        else:
            dfs.append(d)
    raw = pd.concat(dfs, ignore_index=True)
    raw = raw[raw["date"].isin(calendar)].copy()

    # Objective IB corrupt reverse-split filter (e.g. PARA 16M price with <1000 vol)
    corrupt_mask = ((raw["open"] > 50000.0) | (raw["close"] > 50000.0)) & (raw["volume"] < 1000.0)
    if corrupt_mask.any():
        bad_syms = raw.loc[corrupt_mask, "symbol"].value_counts().to_dict()
        print(f"[Hygiene] Dropped {int(corrupt_mask.sum())} corrupt price rows: {bad_syms}")
        raw = raw[~corrupt_mask].copy()

    open_m = raw.pivot(index="date", columns="symbol", values="open").reindex(calendar)
    high_m = raw.pivot(index="date", columns="symbol", values="high").reindex(calendar)
    low_m = raw.pivot(index="date", columns="symbol", values="low").reindex(calendar)
    close_m = raw.pivot(index="date", columns="symbol", values="close").reindex(calendar)
    vol_m = raw.pivot(index="date", columns="symbol", values="volume").reindex(calendar)

    valid_cols = set(close_m.columns)
    spx_mask = pd.DataFrame(False, index=calendar, columns=close_m.columns)
    ndx_mask = pd.DataFrame(False, index=calendar, columns=close_m.columns)

    sp_ptr, sp_cur = 0, set()
    nd_ptr, nd_cur = 0, set()
    for dt in calendar:
        while sp_ptr < len(spx_snaps) and spx_snaps[sp_ptr][0] <= dt:
            sp_cur = spx_snaps[sp_ptr][1] & valid_cols
            sp_ptr += 1
        while nd_ptr < len(ndx_snaps) and ndx_snaps[nd_ptr][0] <= dt:
            nd_cur = ndx_snaps[nd_ptr][1] & valid_cols
            nd_ptr += 1
        if sp_cur:
            spx_mask.loc[dt, list(sp_cur)] = True
        if nd_cur:
            ndx_mask.loc[dt, list(nd_cur)] = True

    univ_mask = (spx_mask | ndx_mask) & close_m.notna()
    for m in MACRO_ETFS:
        if m in univ_mask.columns:
            univ_mask[m] = False

    for yr in range(2015, int(calendar[-1].year) + 1):
        ym = calendar.year == yr
        if ym.any():
            cnt = univ_mask.loc[ym].sum(axis=1).mean()
            print(f"  {yr}: avg active SPX|NDX with daily data = {cnt:.1f}")

    _to_parquet_atomic(open_m, CACHE_DIR / "wide_open.parquet", index=True)
    _to_parquet_atomic(high_m, CACHE_DIR / "wide_high.parquet", index=True)
    _to_parquet_atomic(low_m, CACHE_DIR / "wide_low.parquet", index=True)
    _to_parquet_atomic(close_m, CACHE_DIR / "wide_close.parquet", index=True)
    _to_parquet_atomic(vol_m, CACHE_DIR / "wide_vol.parquet", index=True)
    _to_parquet_atomic(univ_mask, CACHE_DIR / "wide_univ_mask.parquet", index=True)
    _to_parquet_atomic(spx_mask, CACHE_DIR / "wide_spx_mask.parquet", index=True)
    _to_parquet_atomic(ndx_mask, CACHE_DIR / "wide_ndx_mask.parquet", index=True)
    print(f"[Daily] Saved wide matrices ({len(calendar)} days x {len(valid_cols)} syms) in {time.time() - t0:.1f}s")
    return calendar, valid_cols


def _process_one_5m(path_str: str) -> pd.DataFrame | None:
    p = Path(path_str)
    sym = p.name.replace("_5m_raw.csv", "")
    try:
        df = pd.read_csv(p)
    except Exception:
        return None
    if df.empty or "date" not in df.columns:
        return None
    s = df["date"].astype(str)
    df["d"] = s.str.slice(0, 8)
    df["hm"] = s.str.slice(9, 14)
    df = df[(df["hm"] >= "09:35") & (df["hm"] <= "16:00")].copy()
    if df.empty:
        return None
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    df = df[(df["open"] > 0) & (df["close"] > 0)]
    if df.empty:
        return None

    df["prev_c"] = df.groupby("d")["close"].shift(1)
    df["r"] = np.where(df["prev_c"].notna(), np.log(df["close"] / df["prev_c"]), np.log(df["close"] / df["open"]))
    df["r2"] = df["r"] ** 2
    df["r2_pos"] = np.where(df["r"] > 0, df["r2"], 0.0)
    df["r2_neg"] = np.where(df["r"] < 0, df["r2"], 0.0)
    df["dv"] = df["close"] * df["volume"]
    df["rv_vol"] = df["r"] * df["volume"]
    df["absr_dv"] = np.abs(df["r"]) / (df["dv"] + 1.0)
    df["is_last30"] = df["hm"] >= "15:35"
    df["is_first30"] = df["hm"] <= "10:00"
    df["vol_last30"] = np.where(df["is_last30"], df["volume"], 0.0)

    g = df.groupby("d", sort=True)
    cnt = g["close"].count()
    valid_days = cnt[cnt >= 10].index
    if len(valid_days) == 0:
        return None

    agg = pd.DataFrame(index=valid_days)
    o_first = g["open"].first().loc[valid_days]
    c_last = g["close"].last().loc[valid_days]
    h_max = g["high"].max().loc[valid_days]
    l_min = g["low"].min().loc[valid_days]
    v_sum = g["volume"].sum().loc[valid_days]
    dv_sum = g["dv"].sum().loc[valid_days]
    rv = g["r2"].sum().loc[valid_days]
    r2_pos = g["r2_pos"].sum().loc[valid_days]
    r2_neg = g["r2_neg"].sum().loc[valid_days]
    r_mean = g["r"].mean().loc[valid_days]

    agg["m5_rv"] = rv
    agg["m5_rsj"] = (r2_pos - r2_neg) / (rv + 1e-12)
    vwap_day = dv_sum / (v_sum + 1e-9)
    agg["m5_close_vwap"] = (c_last - vwap_day) / (h_max - l_min + 1e-9)
    agg["m5_vol_last30_ratio"] = g["vol_last30"].sum().loc[valid_days] / (v_sum + 1e-9)
    agg["m5_smart_money"] = g["rv_vol"].sum().loc[valid_days] / (v_sum + 1e-9) - r_mean
    agg["m5_amihud"] = g["absr_dv"].mean().loc[valid_days] * 1e9

    first30 = df[df["is_first30"]].groupby("d")["close"].last().reindex(valid_days)
    last30_o = df[df["is_last30"]].groupby("d")["open"].first().reindex(valid_days)
    agg["m5_first30_ret"] = (first30 / o_first - 1.0).fillna(0.0)
    agg["m5_last30_ret"] = (c_last / last30_o - 1.0).fillna(0.0)
    agg["m5_late_early_diff"] = agg["m5_last30_ret"] - agg["m5_first30_ret"]

    agg = agg.reset_index().rename(columns={"d": "date"})
    agg["date"] = pd.to_datetime(agg["date"], format="%Y%m%d")
    agg["symbol"] = sym
    return agg


def build_5m_cache(valid_cols: set[str]) -> None:
    t0 = time.time()
    files = sorted(str(p) for p in (CBQ_DATA / "ib").glob("*_5m_raw.csv") if p.name.replace("_5m_raw.csv", "") in valid_cols)
    print(f"[5m] Processing {len(files)} 5m files...")
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_process_one_5m, files, chunksize=16):
            if res is not None:
                rows.append(res)
    m5 = pd.concat(rows, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
    g = m5.groupby("symbol", sort=False)
    for col in ["m5_rsj", "m5_close_vwap", "m5_vol_last30_ratio", "m5_smart_money", "m5_late_early_diff", "m5_amihud"]:
        m5[f"{col}_5d"] = g[col].transform(lambda s: s.rolling(5, min_periods=3).mean())
        m5[f"{col}_20d"] = g[col].transform(lambda s: s.rolling(20, min_periods=10).mean())
    _to_parquet_atomic(m5, CACHE_DIR / "micro_5m.parquet", index=False)
    print(f"[5m] Saved micro_5m.parquet ({len(m5):,} rows) in {time.time() - t0:.1f}s")


def build_clean_news(
    calendar: pd.DatetimeIndex,
    valid_cols: set[str],
    rename: Callable[[str], str] | None = None,
) -> None:
    t0 = time.time()
    ren = rename or make_renamer()
    cal_dates = [d.date() for d in calendar]
    cal_set = set(cal_dates)

    def map_td(utc_str: str) -> pd.Timestamp | None:
        try:
            dt_utc = datetime.fromisoformat(utc_str.replace("Z", "+00:00"))
        except Exception:
            return None
        dt_et = dt_utc.astimezone(ET)
        d = dt_et.date()
        if d in cal_set and dt_et.time() < dtime(16, 0, 0):
            return pd.Timestamp(d)
        idx = bisect.bisect_right(cal_dates, d)
        return pd.Timestamp(cal_dates[idx]) if idx < len(cal_dates) else None

    seen: set[int] = set()
    records = []
    for f in sorted((CBQ_DATA / "news").glob("20*.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                nid = obj.get("id")
                if nid in seen:
                    continue
                seen.add(nid)
                syms = [ren(s) for s in (obj.get("s") or []) if str(s).strip()]
                if not syms or len(syms) >= 4:
                    continue
                rel = list(dict.fromkeys(s for s in syms if s in valid_cols))
                if not rel:
                    continue
                h = (obj.get("h") or "").strip()
                a = (obj.get("a") or "").strip()
                if not h or a in BOT_AUTHORS or NOISE_RE.search(h):
                    continue
                td = map_td(obj.get("t") or "")
                if td is None:
                    continue
                records.append({
                    "id": int(nid),
                    "trade_date": td,
                    "symbols": "|".join(rel),
                    "headline": h,
                    "author": a,
                    "is_earnings": bool(EARN_RE.search(h)),
                    "is_analyst": bool(ANALYST_RE.search(h)),
                })
    news_df = pd.DataFrame(records)
    _to_parquet_atomic(news_df, CACHE_DIR / "clean_news_for_finbert.parquet")
    print(f"[News] Saved clean_news_for_finbert.parquet ({len(news_df):,} unique hard headlines) in {time.time() - t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="US Apex Step 1: Universe, 5m & PIT News Prep")
    parser.add_argument("--end-date", default=None, help="Optional max date YYYY-MM-DD (default: latest SPY bar)")
    args = parser.parse_args()

    t_all = time.time()
    ren = make_renamer()
    cal, valid_cols = build_universe_and_daily(end_date=args.end_date, rename=ren)
    build_5m_cache(valid_cols)
    build_clean_news(cal, valid_cols, rename=ren)
    print(f"[DONE] Phase 1 local prep finished in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
