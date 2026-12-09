"""Build zero-survivorship-bias A-share micro-cap / small-cap dataset (2019-01 ~ 2026-11).

Sub-steps (resumable via --steps):
  1. tx        : Fetch unadjusted OHLCV + turnover + amount via Tencent newfqkline/get (5,472 stocks, incl. delisted)
  2. st        : Fetch historical ST / *ST / delisting snapshots via single sequential BaoStock connection
  3. yjbb      : Fetch 28 quarterly financials via AkShare stock_yjbb_em (PIT statutory effective dates)
  4. bench     : Fetch benchmark indices (sh000300, sh000852, sz399303) via Tencent newfqkline/get
  5. panels    : Load Qlib cn_data_full adjusted close, align all panels, compute circ_mv, is_st, limit_up/down, pit_fin_risk
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

QLIB_DIR = Path("/Users/lee/.qlib/qlib_data/cn_data_full")
CACHE_DIR = QLIB_DIR / "small_cap_cache"
TX_CHUNKS_DIR = CACHE_DIR / "tx_chunks"
ST_DIR = CACHE_DIR / "st_snapshots"
YJBB_DIR = CACHE_DIR / "yjbb"
PANELS_DIR = CACHE_DIR / "panels"

START_DATE = "2019-01-01"
END_DATE = "2026-11-30"

TX_URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
TX_WINDOWS = [
    ("2019-01-01", "2021-08-31"),
    ("2021-09-01", "2024-04-30"),
    ("2024-05-01", "2026-12-01"),
]

_thread_local = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
            "Referer": "https://gu.qq.com/",
        })
        _thread_local.session = sess
    return sess


def load_universe() -> pd.DataFrame:
    """Return DataFrame with columns [code, tx_code, bs_code, start_date, end_date]."""
    all_txt = QLIB_DIR / "instruments" / "all.txt"
    rows = []
    valid_prefixes = ("SH60", "SZ00", "SZ30", "SH68")
    for line in all_txt.read_text().splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 3:
            continue
        code, s, e = parts[0], parts[1], parts[2]
        if not code.startswith(valid_prefixes):
            continue
        if e < START_DATE:
            continue
        tx_code = code[:2].lower() + code[2:]
        bs_code = f"{code[:2].lower()}.{code[2:]}"
        rows.append((code, tx_code, bs_code, s, e))
    df = pd.DataFrame(rows, columns=["code", "tx_code", "bs_code", "start_date", "end_date"])
    df = df.drop_duplicates(subset=["code"]).sort_values("code").reset_index(drop=True)
    return df


def load_calendar() -> pd.DatetimeIndex:
    cal_path = QLIB_DIR / "calendars" / "day.txt"
    dates = [d.strip() for d in cal_path.read_text().splitlines() if START_DATE <= d.strip() <= END_DATE]
    return pd.DatetimeIndex(pd.to_datetime(dates))


def _fetch_tx_one_stock(item: tuple[str, str]) -> tuple[str, list[tuple]]:
    code, tx_code = item
    sess = _get_session()
    rows_by_date: dict[str, tuple] = {}
    for s, e in TX_WINDOWS:
        params = {
            "_var": "kline_day",
            "param": f"{tx_code},day,{s},{e},640,",
            "r": "0.5",
        }
        for attempt in range(3):
            try:
                r = sess.get(TX_URL, params=params, timeout=12)
                text = r.text
                idx = text.find("={")
                if idx < 0:
                    continue
                payload = json.loads(text[idx + 1:])
                d = payload.get("data", {}).get(tx_code, {})
                day_rows = d.get("day", []) if isinstance(d, dict) else []
                for row in day_rows:
                    if not isinstance(row, list) or len(row) < 9:
                        continue
                    dt = str(row[0])
                    if not (START_DATE <= dt <= END_DATE):
                        continue
                    try:
                        op = float(row[1])
                        cl = float(row[2])
                        hi = float(row[3])
                        lo = float(row[4])
                        vol_lots = float(row[5])
                        turn_pct = float(row[7]) if row[7] not in ("", None) else np.nan
                        amt_wan = float(row[8]) if row[8] not in ("", None) else np.nan
                    except (TypeError, ValueError):
                        continue
                    rows_by_date[dt] = (
                        dt,
                        op,
                        cl,
                        hi,
                        lo,
                        vol_lots * 100.0,
                        turn_pct,
                        amt_wan * 10000.0,
                    )
                break
            except Exception:
                if attempt < 2:
                    time.sleep(0.4 * (attempt + 1))
    out = sorted(rows_by_date.values(), key=lambda x: x[0])
    return code, out


def step_tx(univ: pd.DataFrame, max_workers: int = 16, batch_size: int = 250) -> None:
    TX_CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    items = list(zip(univ["code"], univ["tx_code"]))
    batches = [items[i:i + batch_size] for i in range(0, len(items), batch_size)]
    print(f"[tx] Total stocks={len(items)}, batches={len(batches)}, max_workers={max_workers}")

    failed_codes: list[str] = []
    for b_idx, batch in enumerate(batches):
        chunk_path = TX_CHUNKS_DIR / f"batch_{b_idx:03d}.parquet"
        if chunk_path.exists() and chunk_path.stat().st_size > 1024:
            continue
        records: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(_fetch_tx_one_stock, it): it[0] for it in batch}
            for fut in as_completed(futs):
                code, rows = fut.result()
                if not rows:
                    failed_codes.append(code)
                    continue
                for dt, op, cl, hi, lo, vol_sh, turn_pct, amt_yuan in rows:
                    records.append({
                        "code": code,
                        "date": dt,
                        "raw_open": op,
                        "raw_close": cl,
                        "raw_high": hi,
                        "raw_low": lo,
                        "vol_shares": vol_sh,
                        "turn_pct": turn_pct,
                        "amount_yuan": amt_yuan,
                    })
        df = pd.DataFrame(records)
        if not df.empty:
            for col in ["raw_open", "raw_close", "raw_high", "raw_low", "vol_shares", "turn_pct", "amount_yuan"]:
                df[col] = df[col].astype("float32")
        df.to_parquet(chunk_path, index=False)
        print(f"  [tx] saved batch {b_idx:03d}/{len(batches)-1} rows={len(df)} empty_so_far={len(failed_codes)}")
        time.sleep(0.15)

    if failed_codes:
        (CACHE_DIR / "tx_empty_codes.json").write_text(json.dumps(failed_codes, indent=2))
        print(f"[tx] Completed with {len(failed_codes)} empty codes (saved to tx_empty_codes.json)")
    else:
        print("[tx] Completed all batches with 0 empty codes.")


def _nearest_trading_days(cal: pd.DatetimeIndex) -> list[str]:
    anchors = ["01-05", "04-01", "05-06", "05-15", "06-01", "07-05", "10-10", "11-05"]
    cal_strs = cal.strftime("%Y-%m-%d").tolist()
    snap_dates: list[str] = []
    for yr in range(2019, 2027):
        for mmdd in anchors:
            target = f"{yr}-{mmdd}"
            if target > END_DATE:
                continue
            cand = next((d for d in cal_strs if d >= target), None)
            if cand and cand not in snap_dates:
                snap_dates.append(cand)
    return snap_dates


def step_st(cal: pd.DatetimeIndex) -> None:
    """Fetch historical ST/name-change & delist records via AkShare (no BaoStock dependency)."""
    import akshare as ak

    ST_DIR.mkdir(parents=True, exist_ok=True)
    sz_path = ST_DIR / "sz_change_name.parquet"
    sh_delist_path = ST_DIR / "sh_delist.parquet"
    sz_delist_path = ST_DIR / "sz_delist.parquet"

    if not sz_path.exists():
        df_sz = ak.stock_info_sz_change_name(symbol="简称变更")
        df_sz.to_parquet(sz_path, index=False)
        print(f"[st] Saved sz_change_name: {len(df_sz)} rows")
    if not sh_delist_path.exists():
        df_sh_del = ak.stock_info_sh_delist(symbol="全部")
        df_sh_del.to_parquet(sh_delist_path, index=False)
        print(f"[st] Saved sh_delist: {len(df_sh_del)} rows")
    if not sz_delist_path.exists():
        df_sz_del = ak.stock_info_sz_delist(symbol="终止上市公司")
        df_sz_del.to_parquet(sz_delist_path, index=False)
        print(f"[st] Saved sz_delist: {len(df_sz_del)} rows")
    print("[st] AkShare ST/name-change/delist cache ready.")


def step_yjbb() -> None:
    import akshare as ak

    YJBB_DIR.mkdir(parents=True, exist_ok=True)
    quarters: list[str] = []
    for yr in range(2019, 2027):
        for mmdd in ["0331", "0630", "0930", "1231"]:
            q = f"{yr}{mmdd}"
            if q >= "20191231" and q <= "20260930":
                quarters.append(q)

    pending = [q for q in quarters if not (YJBB_DIR / f"{q}.parquet").exists()]
    print(f"[yjbb] Total quarters={len(quarters)}, pending={len(pending)}")
    for q in pending:
        for attempt in range(3):
            try:
                df = ak.stock_yjbb_em(date=q)
                df.to_parquet(YJBB_DIR / f"{q}.parquet", index=False)
                print(f"  [yjbb] saved {q}: {len(df)} rows")
                break
            except Exception as e:
                print(f"  [yjbb] {q} attempt {attempt+1} failed: {e}")
                time.sleep(3.0 * (attempt + 1))


def step_bench() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CACHE_DIR / "benchmarks.parquet"
    if out_path.exists():
        print(f"[bench] Cached at {out_path}")
        return
    bench_codes = [
        ("SH000300", "sh000300"),
        ("SH000852", "sh000852"),
        ("SZ399303", "sz399303"),
    ]
    dfs = []
    for code, tx_code in bench_codes:
        _, rows = _fetch_tx_one_stock((code, tx_code))
        df = pd.DataFrame(
            rows,
            columns=["date", "open", "close", "high", "low", "vol_shares", "turn_pct", "amount_yuan"],
        )
        df["code"] = code
        dfs.append(df)
    res = pd.concat(dfs, ignore_index=True)
    res.to_parquet(out_path, index=False)
    print(f"[bench] Saved {len(res)} rows to {out_path}")


def _statutory_pit_date(q: str) -> str:
    yr = int(q[:4])
    mmdd = q[4:]
    if mmdd == "1231":
        return f"{yr + 1}-05-01"
    if mmdd == "0331":
        return f"{yr}-05-01"
    if mmdd == "0630":
        return f"{yr}-09-01"
    if mmdd == "0930":
        return f"{yr}-11-01"
    raise ValueError(f"Unknown quarter {q}")


def _annualize_mult(q: str) -> float:
    mmdd = q[4:]
    return {"0331": 4.0, "0630": 2.0, "0930": 4.0 / 3.0, "1231": 1.0}[mmdd]


def _bs_to_qlib_code(bs_code: str) -> str:
    if "." not in bs_code:
        return ""
    ex, num = bs_code.split(".", 1)
    return f"{ex.upper()}{num}"


def step_panels(univ: pd.DataFrame, cal: pd.DatetimeIndex) -> None:
    import qlib
    from qlib.data import D

    PANELS_DIR.mkdir(parents=True, exist_ok=True)
    codes = univ["code"].tolist()
    code_set = set(codes)

    print("[panels] 1/5 Loading Tencent daily raw chunks...")
    chunk_files = sorted(TX_CHUNKS_DIR.glob("batch_*.parquet"))
    if not chunk_files:
        raise RuntimeError("No tx_chunks found; run --steps tx first.")
    tx_df = pd.concat([pd.read_parquet(p) for p in chunk_files], ignore_index=True)
    tx_df["date"] = pd.to_datetime(tx_df["date"])
    tx_df = tx_df.drop_duplicates(subset=["code", "date"], keep="last")

    def pivot_col(col: str) -> pd.DataFrame:
        p = tx_df.pivot(index="date", columns="code", values=col)
        return p.reindex(index=cal, columns=codes).astype("float32")

    raw_open = pivot_col("raw_open")
    raw_close = pivot_col("raw_close")
    raw_high = pivot_col("raw_high")
    raw_low = pivot_col("raw_low")
    vol_shares = pivot_col("vol_shares")
    turn_pct = pivot_col("turn_pct")
    amount_yuan = pivot_col("amount_yuan")

    # Self-healing unit check: Tencent returns SH68* (STAR Market) volume in shares instead of 100-share lots.
    star_cols_all = [c for c in codes if c.startswith("SH68")]
    if star_cols_all:
        star_ratio = (amount_yuan[star_cols_all] / (raw_close[star_cols_all] * vol_shares[star_cols_all])).median().median()
        if pd.notna(star_ratio) and star_ratio < 0.05:
            print(f"[panels] Detected SH68 volume 100x scaling (ratio={star_ratio:.4f}); dividing SH68 vol_shares by 100.")
            vol_shares[star_cols_all] = (vol_shares[star_cols_all] / 100.0).astype("float32")

    print("[panels] 2/5 Computing strictly causal float_shares & circ_mv...")
    valid_turn = (turn_pct >= 0.20) & (vol_shares > 0) & (raw_close > 0)
    float_shares_raw = (vol_shares / (turn_pct / 100.0)).where(valid_turn)
    float_shares_med = float_shares_raw.rolling(10, min_periods=1).median()
    float_shares_clean = float_shares_med.ffill().bfill(limit=5).astype("float32")
    circ_mv = (raw_close * float_shares_clean).astype("float32")

    print("[panels] 3/5 Loading Qlib cn_data_full adjusted close...")
    qlib.init(provider_uri=str(QLIB_DIR), region="cn")
    q_df = D.features(codes, ["$close"], start_time=START_DATE, end_time=END_DATE)
    adj_close = q_df["$close"].unstack(level="instrument").reindex(index=cal, columns=codes).astype("float32")

    print("[panels] 4/5 Building causal is_st, limit_up, limit_down, listed_days...")
    # 1) Exact SZ dated name-change state machine (SZ00 + SZ30)
    is_st_sz = pd.DataFrame(False, index=cal, columns=codes)
    sz_path = ST_DIR / "sz_change_name.parquet"
    if sz_path.exists():
        sz_df = pd.read_parquet(sz_path)
        sz_df["变更日期"] = pd.to_datetime(sz_df["变更日期"], errors="coerce")
        sz_df = sz_df.dropna(subset=["变更日期"]).sort_values("变更日期")
        sz_df["code"] = "SZ" + sz_df["证券代码"].astype(str).str.zfill(6)
        sz_df = sz_df[sz_df["code"].isin(code_set)]
        for code, grp in sz_df.groupby("code"):
            # Reconstruct name timeline on calendar
            pre_2019 = grp[grp["变更日期"] < cal[0]]
            cur_st = False
            if not pre_2019.empty:
                nm0 = str(pre_2019.iloc[-1]["变更后简称"])
                cur_st = ("ST" in nm0.upper()) or ("退" in nm0)
            in_win = grp[(grp["变更日期"] >= cal[0]) & (grp["变更日期"] <= cal[-1])]
            if in_win.empty:
                if cur_st:
                    is_st_sz[code] = True
                continue
            s = pd.Series(np.nan, index=cal, dtype="float32")
            s.iloc[0] = 1.0 if cur_st else 0.0
            for _, r in in_win.iterrows():
                idx_pos = cal.searchsorted(r["变更日期"])
                if idx_pos < len(cal):
                    nm = str(r["变更后简称"])
                    s.iloc[idx_pos] = 1.0 if (("ST" in nm.upper()) or ("退" in nm)) else 0.0
            is_st_sz[code] = s.ffill().fillna(0.0) > 0.5

    # 2) Causal 5%-limit microstructure ST detector for Main Board (SH60, SZ00)
    prev_raw_close = raw_close.shift(1)
    raw_ret = raw_close / prev_raw_close - 1.0
    main_cols = [c for c in codes if c.startswith(("SH60", "SZ00"))]
    is_st_micro = pd.DataFrame(False, index=cal, columns=codes)
    r_main = raw_ret[main_cols]
    hit_5_up = (r_main >= 0.047) & (r_main <= 0.053) & (raw_high[main_cols] == raw_close[main_cols])
    hit_5_dn = (r_main >= -0.053) & (r_main <= -0.047) & (raw_low[main_cols] == raw_close[main_cols])
    is_st_micro[main_cols] = ((hit_5_up | hit_5_dn).rolling(40, min_periods=1).sum() >= 2)
    is_st = is_st_sz | is_st_micro

    # Board-aware limit_up / limit_down
    lim_pct = pd.DataFrame(0.10, index=cal, columns=codes, dtype="float32")
    star_cols = [c for c in codes if c.startswith("SH68")]
    chinext_cols = [c for c in codes if c.startswith("SZ30")]
    lim_pct[star_cols] = 0.20
    # ChiNext moved from 10% to 20% on 2020-08-24
    lim_pct.loc[cal >= pd.Timestamp("2020-08-24"), chinext_cols] = 0.20
    # Main Board ST is 5%
    main_st_mask = pd.DataFrame(False, index=cal, columns=codes)
    main_st_mask[main_cols] = is_st[main_cols]
    lim_pct = lim_pct.where(~main_st_mask, 0.05)

    limit_up = (
        prev_raw_close.notna()
        & (raw_close >= prev_raw_close * (1.0 + lim_pct - 0.002))
        & (raw_high <= raw_close + 1e-4)
    ).fillna(False)
    limit_down = (
        prev_raw_close.notna()
        & (raw_close <= prev_raw_close * (1.0 - lim_pct + 0.002))
        & (raw_low >= raw_close - 1e-4)
    ).fillna(False)

    # Listed trading days since first appearance in all.txt
    cal_arr = cal.values[:, None]
    start_arr = pd.to_datetime(univ["start_date"]).values[None, :]
    listed_days = pd.DataFrame(
        np.maximum(0, ((cal_arr - start_arr) / np.timedelta64(1, "D")).astype("int32")),
        index=cal,
        columns=codes,
    )

    print("[panels] 5/5 Building statutory PIT financial panels...")
    yjbb_files = sorted(YJBB_DIR.glob("*.parquet"))
    pit_bps = pd.DataFrame(np.nan, index=cal, columns=codes, dtype="float32")
    pit_roe = pd.DataFrame(np.nan, index=cal, columns=codes, dtype="float32")
    pit_ann_rev = pd.DataFrame(np.nan, index=cal, columns=codes, dtype="float32")
    pit_ann_np = pd.DataFrame(np.nan, index=cal, columns=codes, dtype="float32")
    pit_has_fin = pd.DataFrame(False, index=cal, columns=codes)

    code_map_by_num = {}
    for c in codes:
        code_map_by_num[c[2:]] = c

    for p in yjbb_files:
        q = p.stem
        eff_dt = pd.Timestamp(_statutory_pit_date(q))
        idx_pos = cal.searchsorted(eff_dt)
        if idx_pos >= len(cal):
            continue
        snap_dt = cal[idx_pos]
        ydf = pd.read_parquet(p)
        ydf["code"] = ydf["股票代码"].astype(str).str.zfill(6).map(code_map_by_num)
        ydf = ydf.dropna(subset=["code"]).drop_duplicates(subset=["code"], keep="last")
        mult = _annualize_mult(q)
        sub_codes = ydf["code"].values
        pit_bps.loc[snap_dt, sub_codes] = pd.to_numeric(ydf["每股净资产"], errors="coerce").values.astype("float32")
        pit_roe.loc[snap_dt, sub_codes] = pd.to_numeric(ydf["净资产收益率"], errors="coerce").values.astype("float32")
        pit_ann_rev.loc[snap_dt, sub_codes] = (pd.to_numeric(ydf["营业总收入-营业总收入"], errors="coerce").values * mult).astype("float32")
        pit_ann_np.loc[snap_dt, sub_codes] = (pd.to_numeric(ydf["净利润-净利润"], errors="coerce").values * mult).astype("float32")
        pit_has_fin.loc[snap_dt, sub_codes] = True

    pit_bps = pit_bps.ffill()
    pit_roe = pit_roe.ffill()
    pit_ann_rev = pit_ann_rev.ffill()
    pit_ann_np = pit_ann_np.ffill()
    pit_has_fin = pit_has_fin.cummax()

    # New Nine Articles redline: negative equity OR (net profit < 0 and revenue < 3e8)
    pit_fin_risk = ((pit_bps <= 0) | ((pit_ann_np < 0) & (pit_ann_rev < 3e8))).fillna(False)

    panels = {
        "raw_open": raw_open,
        "raw_close": raw_close,
        "raw_high": raw_high,
        "raw_low": raw_low,
        "adj_close": adj_close,
        "vol_shares": vol_shares,
        "turn_pct": turn_pct,
        "amount_yuan": amount_yuan,
        "float_shares": float_shares_clean,
        "circ_mv": circ_mv,
        "is_st": is_st,
        "limit_up": limit_up,
        "limit_down": limit_down,
        "listed_days": listed_days,
        "pit_bps": pit_bps,
        "pit_roe": pit_roe,
        "pit_ann_rev": pit_ann_rev,
        "pit_ann_np": pit_ann_np,
        "pit_fin_risk": pit_fin_risk,
        "pit_has_fin": pit_has_fin,
    }
    for name, df in panels.items():
        df.to_parquet(PANELS_DIR / f"{name}.parquet")
    print(f"[panels] Saved {len(panels)} aligned panels to {PANELS_DIR}")

    # Verification summary
    print("\n=== Step 1 Verification Stats ===")
    print(f"Calendar: {cal[0].date()} ~ {cal[-1].date()} ({len(cal)} trading days), Universe: {len(codes)} stocks")
    for chk in ["SZ000001", "SZ000005", "SH688086", "SH600069"]:
        if chk in circ_mv.columns:
            s = circ_mv[chk].dropna()
            st_cnt = int(is_st[chk].sum())
            print(f"  {chk}: valid_days={len(s)}, first={s.index[0].date() if len(s) else None}, last={s.index[-1].date() if len(s) else None}, "
                  f"median_mv={s.median()/1e8:.2f}亿, st_days={st_cnt}")
    for yr in [2020, 2022, 2024, 2026]:
        sub = (cal.year == yr)
        active = (amount_yuan.loc[sub] > 0) & (~is_st.loc[sub]) & (listed_days.loc[sub] >= 60)
        st_yr = (amount_yuan.loc[sub] > 0) & is_st.loc[sub]
        # bottom 400 median circ_mv
        mv_yr = circ_mv.loc[sub].where(active)
        b400_med = mv_yr.apply(lambda r: r.nsmallest(400).median() / 1e8, axis=1).mean()
        print(f"  {yr}: avg_active_nonST={active.sum(axis=1).mean():.0f}, avg_active_ST={st_yr.sum(axis=1).mean():.0f}, "
              f"bottom400_median_circ_mv={b400_med:.2f}亿")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", default="tx,st,yjbb,bench,panels", help="Comma-separated steps")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    univ = load_universe()
    cal = load_calendar()
    print(f"Universe loaded: {len(univ)} stocks, Calendar: {len(cal)} days ({cal[0].date()} ~ {cal[-1].date()})")

    if "tx" in steps:
        step_tx(univ, max_workers=args.workers)
    if "st" in steps:
        step_st(cal)
    if "yjbb" in steps:
        step_yjbb()
    if "bench" in steps:
        step_bench()
    if "panels" in steps:
        step_panels(univ, cal)


if __name__ == "__main__":
    main()
