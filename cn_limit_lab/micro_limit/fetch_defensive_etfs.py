"""Fetch and cross-validate 2019-2026 daily bars for liquid QMT-tradable defensive ETFs.

Combines:
  1. Hithink Financial-API `/api/fund/market/historical` (5y qfq daily bars, 2021-12..2026-12)
     via `cn_data_hub.providers.hithink.HithinkProvider` (NEVER logs/prints API keys or URLs).
  2. AkShare `fund_etf_hist_em` (2019-01..2026-12 raw + qfq + hfq daily bars) for full 2019-2026
     coverage and exact raw-price 100-unit lot sizing, cross-checked against Hithink on overlap.

Outputs:
  - `/Users/lee/.qlib/cn_limit_lab_cache/micro_limit/etf_defensive_panels.parquet`
  - `/Users/lee/.qlib/cn_limit_lab_cache/micro_limit/etf_defensive_audit.json`
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cn_data_hub.providers.hithink import HithinkProvider, _ms, _ms_to_date

OUT_DIR = Path("/Users/lee/.qlib/cn_limit_lab_cache/micro_limit")
CAL_PANEL_PATH = Path("/Users/lee/.qlib/qlib_data/cn_data_full/small_cap_cache/panels/adj_close.parquet")

ETF_SPECS: list[tuple[str, str, str]] = [
    ("518880.SH", "SH518880", "华安黄金ETF"),
    ("513100.SH", "SH513100", "国泰纳指100ETF"),
    ("513500.SH", "SH513500", "博时标普500ETF"),
    ("511010.SH", "SH511010", "国泰5年国债ETF"),
    ("511260.SH", "SH511260", "国泰10年国债ETF"),
    ("510300.SH", "SH510300", "华泰柏瑞沪深300ETF"),
    ("510880.SH", "SH510880", "华泰柏瑞红利ETF"),
]


def fetch_hithink_etf_5y(hp: HithinkProvider, thscode: str, end_day: str = "2026-12-14") -> pd.DataFrame:
    """Fetch 5-year qfq ETF daily bars from Hithink `/api/fund/market/historical` safely."""
    # Max window is 5 natural years; use 4y 360d chunk + optional earlier chunk if available
    end_dt = pd.Timestamp(end_day)
    start_dt = end_dt - pd.Timedelta(days=365 * 5 - 3)
    data = hp._api(
        "/api/fund/market/historical",
        {
            "thscode": thscode,
            "interval": "1d",
            "start": _ms(start_dt.strftime("%Y-%m-%d")),
            "end": _ms(end_dt.strftime("%Y-%m-%d")) + 86_399_000,
        },
    )
    items = (data or {}).get("item") or []
    if not items:
        return pd.DataFrame()
    df = pd.DataFrame(items)
    df["date"] = pd.to_datetime(_ms_to_date(df["date_ms"]))
    df = df.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    return df[["open_price", "high_price", "low_price", "close_price", "volume", "turnover"]].astype(float)


def fetch_akshare_etf_full(symbol6: str, start_ymd: str = "20190101", end_ymd: str = "20261214") -> dict[str, pd.DataFrame]:
    """Fetch raw and qfq daily bars from EastMoney via AkShare (with Sina fallback if needed)."""
    import akshare as ak

    out: dict[str, pd.DataFrame] = {}
    for adj_key, adj_param in [("raw", ""), ("qfq", "qfq"), ("hfq", "hfq")]:
        df = ak.fund_etf_hist_em(
            symbol=symbol6,
            period="daily",
            start_date=start_ymd,
            end_date=end_ymd,
            adjust=adj_param,
        )
        if df is None or df.empty:
            raise RuntimeError(f"AkShare fund_etf_hist_em empty for {symbol6} adjust={adj_param}")
        ren = {
            "日期": "date",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "amount",
        }
        df = df.rename(columns=ren)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
        cols = [c for c in ("open", "high", "low", "close", "volume", "amount") if c in df.columns]
        out[adj_key] = df[cols].apply(pd.to_numeric, errors="coerce")
    return out


def fetch_sina_etf_fallback(qlib_code: str) -> pd.DataFrame:
    """Fallback unadjusted daily ETF bars via AkShare Sina endpoint (e.g., sh518880)."""
    import akshare as ak

    df = ak.fund_etf_hist_sina(symbol=qlib_code.lower())
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["amount"] = df["close"] * df["volume"]
    return df[["open", "high", "low", "close", "volume", "amount"]]


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cal = pd.DatetimeIndex(pd.read_parquet(CAL_PANEL_PATH).index)
    end_day = cal.max().strftime("%Y-%m-%d")

    hp = HithinkProvider()
    has_hp = hp.available()
    print(f"Fetching defensive ETFs for calendar {cal.min().date()}..{cal.max().date()} (n={len(cal)}, hithink={has_hp})")

    rows: list[pd.DataFrame] = []
    audit: dict[str, Any] = {"calendar_start": str(cal.min().date()), "calendar_end": str(cal.max().date()), "etfs": {}}

    for thscode, qcode, label in ETF_SPECS:
        sym6 = thscode.split(".")[0]
        ht_df = pd.DataFrame()
        if has_hp:
            try:
                ht_df = fetch_hithink_etf_5y(hp, thscode, end_day=end_day)
            except Exception as exc:
                print(f"[WARN] Hithink fetch failed for {thscode}: {type(exc).__name__}")

        ak_data: dict[str, pd.DataFrame] | None = None
        ak_source = "eastmoney"
        try:
            ak_data = fetch_akshare_etf_full(sym6, start_ymd="20190101", end_ymd=cal.max().strftime("%Y%m%d"))
        except Exception as exc:
            print(f"[WARN] EastMoney ETF fetch failed for {thscode} ({type(exc).__name__}), trying Sina fallback...")
            ak_source = "sina"
            sina_raw = fetch_sina_etf_fallback(qcode)
            ak_data = {"raw": sina_raw, "qfq": sina_raw.copy(), "hfq": sina_raw.copy()}

        raw_df = ak_data["raw"].reindex(cal)
        qfq_df = ak_data["qfq"].reindex(cal)
        hfq_df = ak_data["hfq"].reindex(cal)

        # Cross-validate Hithink 5y qfq vs AkShare qfq on overlap dates
        overlap_days = 0
        ret_corr = None
        max_ret_diff_bps = None
        if not ht_df.empty:
            ht_al = ht_df.reindex(cal)
            ht_ret = ht_al["close_price"].pct_change(fill_method=None)
            ak_ret = qfq_df["close"].pct_change(fill_method=None)
            both = ht_ret.notna() & ak_ret.notna()
            overlap_days = int(both.sum())
            if overlap_days > 10:
                ret_corr = round(float(ht_ret[both].corr(ak_ret[both])), 6)
                diff_bps = (ht_ret[both] - ak_ret[both]).abs() * 10_000.0
                max_ret_diff_bps = round(float(diff_bps.quantile(0.99)), 2)

            # Splice Hithink verified qfq returns cleanly on 5y window if Sina fallback (which lacks dividend adj) was used
            if ak_source == "sina" and overlap_days > 10:
                # Reconstruct unified adj series using Sina pre-2021-12 and Hithink qfq post-2021-12 anchored at first Hithink date
                first_ht = ht_al["close_price"].first_valid_index()
                if first_ht is not None and pd.notna(raw_df.loc[first_ht, "close"]) and raw_df.loc[first_ht, "close"] > 0:
                    scale = float(ht_al.loc[first_ht, "close_price"] / raw_df.loc[first_ht, "close"])
                    qfq_close = raw_df["close"] * scale
                    qfq_open = raw_df["open"] * scale
                    ht_valid = ht_al["close_price"].notna()
                    qfq_close.loc[ht_valid] = ht_al.loc[ht_valid, "close_price"]
                    qfq_open.loc[ht_valid] = ht_al.loc[ht_valid, "open_price"]
                    qfq_df["close"] = qfq_close
                    qfq_df["open"] = qfq_open
                    raw_df.loc[ht_valid, "amount"] = ht_al.loc[ht_valid, "turnover"]

        # Use hfq (or qfq when positive everywhere — ETFs have small cash dividends so qfq > 0 everywhere in 2019-2026)
        # Prefer hfq if strictly positive, else qfq, and derive adj_open = raw_open * (adj_close / raw_close) for exact intraday ratio!
        use_hfq = bool((hfq_df["close"].dropna() > 0).all()) and ak_source == "eastmoney"
        adj_c = hfq_df["close"].copy() if use_hfq else qfq_df["close"].copy()
        # Overlay Hithink 5y return chain if any trailing dates in EastMoney were missing
        if not ht_df.empty:
            ht_al = ht_df.reindex(cal)
            miss_tail = adj_c.isna() & ht_al["close_price"].notna()
            if miss_tail.any():
                last_ok = adj_c.last_valid_index()
                if last_ok is not None and pd.notna(ht_al.loc[last_ok, "close_price"]):
                    factor_ht = float(adj_c.loc[last_ok] / ht_al.loc[last_ok, "close_price"])
                    adj_c.loc[miss_tail] = ht_al.loc[miss_tail, "close_price"] * factor_ht
                    raw_df.loc[miss_tail, "close"] = ht_al.loc[miss_tail, "close_price"]
                    raw_df.loc[miss_tail, "open"] = ht_al.loc[miss_tail, "open_price"]
                    raw_df.loc[miss_tail, "amount"] = ht_al.loc[miss_tail, "turnover"]

        adj_factor = (adj_c / raw_df["close"].where(raw_df["close"] > 0)).replace([np.inf, -np.inf], np.nan)
        adj_o = raw_df["open"] * adj_factor

        panel_one = pd.DataFrame(
            {
                "date": cal,
                "code": qcode,
                "thscode": thscode,
                "raw_open": raw_df["open"].astype("float32").values,
                "raw_close": raw_df["close"].astype("float32").values,
                "adj_open": adj_o.astype("float32").values,
                "adj_close": adj_c.astype("float32").values,
                "amount_yuan": raw_df["amount"].astype("float32").values,
            }
        )
        rows.append(panel_one)

        valid_2020 = panel_one[panel_one["date"] >= pd.Timestamp("2020-01-02")]["adj_close"].notna()
        c2020 = panel_one[panel_one["date"] >= pd.Timestamp("2020-01-02")].set_index("date")["adj_close"].dropna()
        tot_ret_7y = round(float(c2020.iloc[-1] / c2020.iloc[0] - 1.0) * 100.0, 2) if len(c2020) > 10 else None

        audit["etfs"][qcode] = {
            "thscode": thscode,
            "label": label,
            "ak_source": ak_source,
            "hithink_rows": int(len(ht_df)),
            "overlap_days": overlap_days,
            "hithink_vs_ak_ret_corr": ret_corr,
            "p99_abs_ret_diff_bps": max_ret_diff_bps,
            "coverage_2020_2026_pct": round(float(valid_2020.mean()) * 100.0, 2),
            "first_valid_date": str(c2020.index.min().date()) if len(c2020) else None,
            "last_valid_date": str(c2020.index.max().date()) if len(c2020) else None,
            "total_ret_2020_2026_pct": tot_ret_7y,
        }
        print(
            f"  {qcode} ({label}): cov_2020_2026={audit['etfs'][qcode]['coverage_2020_2026_pct']:.1f}%, "
            f"ht_rows={len(ht_df)}, corr={ret_corr}, 7y_ret={tot_ret_7y}%"
        )

    all_df = pd.concat(rows, ignore_index=True)
    out_pq = OUT_DIR / "etf_defensive_panels.parquet"
    out_js = OUT_DIR / "etf_defensive_audit.json"
    all_df.to_parquet(out_pq, index=False, compression="zstd")
    out_js.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_pq} ({len(all_df)} rows) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
