"""Build verified, split/dividend-adjusted Cross-Asset & High-Elasticity ETF dataset (2019-2026).

Combines:
  1. MiniQMT `xtdata` (`xt_etf_1d.csv.gz` exported read-only from `win-gpu`): full `2019-01-02..2026-12-14`
     raw unadjusted (`raw_*`, for exact 100-unit RMB integer-lot execution) AND backward-adjusted (`adj_*`,
     handling `513100.SH` 1:5 split, `159941.SZ` 1:4 split, and all cash dividends cleanly).
  2. Hithink Financial-API (`/api/fund/market/historical` 5y front-adjusted daily bars `2021-12-17..2026-12-14`
     + `/api/fund/corporate-actions/dividends`) — NEVER prints/logs API key or URLs!
  3. AkShare (`fund_etf_hist_sina`) independent listing-date & raw-close cross-check.

Anti-Leakage & Zero-Splicing Guarantees:
  - Strictly ZERO synthetic pre-listing history splicing: ETFs listed after 2020-01-02 (`588000.SH` 2020-11-16,
    `513180.SH` 2021-05-25, `159740.SZ` 2021-05-27) remain strictly `NaN` prior to their verified listing date.
  - Cross-checks daily adjusted returns between `xtdata` (`back`/`front`) and `Hithink` (`front`) across the
    entire 5-year overlap (`2021-12-17..2026-12-14`).

Outputs to `/Users/lee/.qlib/cn_limit_lab_cache/t0_multi/`:
  - `etf_daily_panel.parquet`
  - `etf_crosscheck_report.json`
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cn_data_hub.providers.hithink import HithinkProvider, _ms, _ms_to_date

CACHE_DIR = Path("/Users/lee/.qlib/cn_limit_lab_cache/t0_multi")
SMALL_CAP_PANELS_DIR = Path("/Users/lee/.qlib/qlib_data/cn_data_full/small_cap_cache/panels")

ETF_SPECS: list[dict[str, Any]] = [
    {"code": "518880.SH", "name": "华安黄金ETF", "category": "commodity_gold", "is_t0": True, "lim_pct": 0.10},
    {"code": "513100.SH", "name": "国泰纳指100ETF", "category": "qdii_us_tech", "is_t0": True, "lim_pct": 0.10},
    {"code": "159941.SZ", "name": "广发纳指100ETF", "category": "qdii_us_tech", "is_t0": True, "lim_pct": 0.10},
    {"code": "513500.SH", "name": "博时标普500ETF", "category": "qdii_us_broad", "is_t0": True, "lim_pct": 0.10},
    {"code": "513180.SH", "name": "华泰柏瑞恒生科技ETF", "category": "qdii_hk_tech", "is_t0": True, "lim_pct": 0.10},
    {"code": "159740.SZ", "name": "大成恒生科技ETF", "category": "qdii_hk_tech", "is_t0": True, "lim_pct": 0.10},
    {"code": "511010.SH", "name": "国泰5年期国债ETF", "category": "cn_bond", "is_t0": True, "lim_pct": 0.10},
    {"code": "511260.SH", "name": "国泰10年期国债ETF", "category": "cn_bond", "is_t0": True, "lim_pct": 0.10},
    {"code": "510300.SH", "name": "华泰柏瑞沪深300ETF", "category": "cn_broad", "is_t0": False, "lim_pct": 0.10},
    {"code": "588000.SH", "name": "华夏科创50ETF", "category": "cn_growth_20cm", "is_t0": False, "lim_pct": 0.20},
    {"code": "159915.SZ", "name": "易方达创业板ETF", "category": "cn_growth_20cm", "is_t0": False, "lim_pct": 0.20},
    {"code": "512480.SH", "name": "国联安半导体ETF", "category": "cn_theme", "is_t0": False, "lim_pct": 0.10},
    {"code": "510880.SH", "name": "华泰柏瑞红利ETF", "category": "cn_dividend", "is_t0": False, "lim_pct": 0.10},
]


def fetch_hithink_etf_5y(hp: HithinkProvider, code: str, start: str = "2021-12-17", end: str = "2026-12-14") -> tuple[pd.DataFrame, int]:
    data = hp._api(
        "/api/fund/market/historical",
        {"thscode": code, "interval": "1d", "start": _ms(start), "end": _ms(end) + 86_400_000 - 1},
    )
    items = (data or {}).get("item") or []
    if not items:
        df = pd.DataFrame(columns=["date", "ht_open", "ht_high", "ht_low", "ht_close", "ht_volume", "ht_amount"])
    else:
        raw = pd.DataFrame(items)
        df = pd.DataFrame(
            {
                "date": _ms_to_date(raw["date_ms"]),
                "ht_open": pd.to_numeric(raw["open_price"], errors="coerce"),
                "ht_high": pd.to_numeric(raw["high_price"], errors="coerce"),
                "ht_low": pd.to_numeric(raw["low_price"], errors="coerce"),
                "ht_close": pd.to_numeric(raw["close_price"], errors="coerce"),
                "ht_volume": pd.to_numeric(raw["volume"], errors="coerce"),
                "ht_amount": pd.to_numeric(raw["turnover"], errors="coerce"),
            }
        )
        df = df[(df["ht_close"] > 0) & (df["date"] <= end)].drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    div_data = hp._api("/api/fund/corporate-actions/dividends", {"thscode": code})
    n_divs = len((div_data or {}).get("item") or [])
    return df, n_divs


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    xt_csv = CACHE_DIR / "xt_etf_1d.csv.gz"
    if not xt_csv.is_file():
        raise FileNotFoundError(f"Missing {xt_csv}; sync from win-gpu:~/code/cn_limit_lab/t0_multi/xt_export/xt_etf_1d.csv.gz first.")

    # Load canonical A-share trading calendar from small_cap_cache (2019-01-02 .. 2026-12-14)
    cal_idx = pd.DatetimeIndex(pd.read_parquet(SMALL_CAP_PANELS_DIR / "adj_close.parquet", columns=[]).index)
    cal_strs = set(cal_idx.strftime("%Y-%m-%d"))
    max_cal_date = cal_idx.max().strftime("%Y-%m-%d")

    xt_all = pd.read_csv(xt_csv)
    xt_all = xt_all[xt_all["date"].isin(cal_strs)].copy()

    hp = HithinkProvider()
    if not hp.available():
        raise RuntimeError("HithinkProvider API key is not configured.")

    import akshare as ak

    panel_rows: list[pd.DataFrame] = []
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "calendar_start": cal_idx.min().strftime("%Y-%m-%d"),
        "calendar_end": max_cal_date,
        "calendar_days": int(len(cal_idx)),
        "zero_synthetic_splicing": True,
        "etfs": {},
    }

    for spec in ETF_SPECS:
        code = spec["code"]
        sub_xt = xt_all[xt_all["code"] == code].sort_values("date").reset_index(drop=True)
        ht_df, n_divs = fetch_hithink_etf_5y(hp, code, start="2021-12-17", end=max_cal_date)

        # Independent listing-date verification from Sina full raw history
        sym_sina = ("sh" if code.endswith(".SH") else "sz") + code[:6]
        sn_df = ak.fund_etf_hist_sina(symbol=sym_sina)
        sn_df["date"] = pd.to_datetime(sn_df["date"]).dt.strftime("%Y-%m-%d")
        true_list_date = str(sn_df["date"].min())

        # Strictly drop any rows prior to verified listing date (zero synthetic splicing!)
        sub_xt = sub_xt[sub_xt["date"] >= true_list_date].copy().reset_index(drop=True)

        # Cross-check Hithink front-adjusted daily returns vs xtdata back-adjusted daily returns (2021-12-17..2026-12-14)
        merged = sub_xt.merge(ht_df, on="date", how="left")
        ov = merged[merged["ht_close"].notna()].copy()
        if len(ov) >= 5:
            xt_ret = ov["adj_close"].pct_change().iloc[1:]
            ht_ret = ov["ht_close"].pct_change().iloc[1:]
            ret_diff_bps = (xt_ret - ht_ret).abs() * 10_000.0
            corr = float(xt_ret.corr(ht_ret))
            med_diff_bps = float(ret_diff_bps.median())
            p99_diff_bps = float(ret_diff_bps.quantile(0.99))
        else:
            corr, med_diff_bps, p99_diff_bps = float("nan"), float("nan"), float("nan")

        # Derive board-aware open limit-up / limit-down masks (using raw_open vs raw_preclose; ChiNext 159915 became 20% on 2020-08-24)
        lim_arr = np.full(len(merged), float(spec["lim_pct"]), dtype=np.float64)
        if code == "159915.SZ":
            lim_arr = np.where(merged["date"] >= "2020-08-24", 0.20, 0.10)
        # On split day (e.g. 513100 1:5 split, 159941 1:4 split), raw_preclose in xtdata already reflects split-adjusted preClose,
        # but guard with adj_open / prev_adj_close parity when |adj_factor_chg| >= 0.005!
        af = merged["adj_close"] / merged["raw_close"].where(merged["raw_close"] > 0)
        af_chg = (af / af.shift(1) - 1.0).abs().fillna(0.0)
        prev_adj_c = merged["adj_close"].shift(1)
        ref_pre_raw = merged["raw_preclose"].where(merged["raw_preclose"] > 0, merged["raw_close"].shift(1))

        up_raw = merged["raw_open"] >= ref_pre_raw * (1.0 + lim_arr - 0.002)
        dn_raw = merged["raw_open"] <= ref_pre_raw * (1.0 - lim_arr + 0.002)
        up_adj = merged["adj_open"] >= prev_adj_c * (1.0 + lim_arr - 0.002)
        dn_adj = merged["adj_open"] <= prev_adj_c * (1.0 - lim_arr + 0.002)

        merged["limit_up_open"] = np.where(af_chg >= 0.005, up_adj, up_raw).astype(bool)
        merged["limit_down_open"] = np.where(af_chg >= 0.005, dn_adj, dn_raw).astype(bool)
        merged["listed_days"] = np.arange(1, len(merged) + 1, dtype=np.int32)
        merged["name"] = spec["name"]
        merged["category"] = spec["category"]
        merged["is_t0"] = bool(spec["is_t0"])
        merged["true_list_date"] = true_list_date

        keep_cols = [
            "date", "code", "name", "category", "is_t0", "true_list_date", "listed_days",
            "raw_open", "raw_high", "raw_low", "raw_close", "raw_preclose",
            "adj_open", "adj_high", "adj_low", "adj_close",
            "volume", "amount_yuan", "ht_close", "ht_amount",
            "limit_up_open", "limit_down_open",
        ]
        panel_rows.append(merged[keep_cols])

        report["etfs"][code] = {
            "name": spec["name"],
            "category": spec["category"],
            "is_t0": bool(spec["is_t0"]),
            "true_list_date": true_list_date,
            "panel_first_date": str(merged["date"].min()) if len(merged) else None,
            "panel_last_date": str(merged["date"].max()) if len(merged) else None,
            "panel_rows_2019_2026": int(len(merged)),
            "hithink_5y_rows": int(len(ht_df)),
            "hithink_dividend_events": int(n_divs),
            "xt_vs_hithink_ret_corr": round(corr, 6),
            "xt_vs_hithink_median_abs_diff_bps": round(med_diff_bps, 4),
            "xt_vs_hithink_p99_abs_diff_bps": round(p99_diff_bps, 4),
            "median_daily_amount_mn_rmb_2023_2026": round(
                float(merged[merged["date"] >= "2023-01-01"]["amount_yuan"].median() / 1e6), 2
            ),
        }
        print(
            f"[ETF] {code:10s} ({spec['name']:12s}) | list={true_list_date} | rows={len(merged):4d} | "
            f"HT_corr={corr:.5f} | med_diff={med_diff_bps:.2f}bp | med_amt_oos={report['etfs'][code]['median_daily_amount_mn_rmb_2023_2026']:.1f}M"
        )

    full_panel = pd.concat(panel_rows, ignore_index=True)
    full_panel["date"] = pd.to_datetime(full_panel["date"])
    full_panel = full_panel.sort_values(["date", "code"]).reset_index(drop=True)
    out_pq = CACHE_DIR / "etf_daily_panel.parquet"
    full_panel.to_parquet(out_pq, index=False)
    out_json = CACHE_DIR / "etf_crosscheck_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ETF] Saved {len(full_panel)} rows -> {out_pq}")


if __name__ == "__main__":
    main()
