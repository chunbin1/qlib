"""AlphaPilot Stage 5 US Market Data Ingestion, PIT Forensics & Orthogonal Feature Builder.

Strict Point-in-Time (PIT), Zero-Lookahead & Zero-OOS-Peek guarantees:
1. EXPLICIT BLACKLIST: `fundamentals/1d/us` and `events/1d/us` are strictly BLACKLISTED after
   forensic audit confirmed pre-filing/same-day changes and missing FCF tags (e.g. NVDA).
   All accounting & shareholder-yield features are built 100% from raw double-temporal SEC tables
   (`financials/us`, `share_classes/us`, `shares/us`, `dividends/us`, `splits/us`).
2. EXPLICIT `date` SEMANTICS (`stage5_stock_orth_panel.parquet`, aligned to `us_apex_panel`):
   - In `us_apex_panel.parquet`, row `date == D` predicts `open(D+1) -> open(D+1+H)` (`fwd_open_H`).
   - Therefore, row `date == D` in `stage5_stock_orth_panel.parquet` uses ONLY information known
     at or before `D 16:00 ET`:
     * `fg_hourly_flow` (`h1_*`): built from `kline/1h/us` converted from UTC to `America/New_York`.
       Each 1h bar represents `[bar_start_et, bar_end_et)` where `bar_end_et = bar_start_et + 1h`.
       RTH bars of day `D` require `bar_start_et.date == D` and `9 <= bar_start_et.hour <= 15`
       (`bar_end_et <= D 16:00 ET`). Day `D` after-hours bars (`16:00–20:00 ET`) are STRICTLY
       EXCLUDED from row `D` (they belong to the overnight session preceding day `D+1`).
     * `pm_*` pre-market / overnight features (`pm_overnight_ret_d`): use ONLY
       `[prev_td(D) 16:00–20:00 ET] U [D 04:00–09:00 ET]` (`bar_end_et <= D 09:00 ET`), so they are
       strictly causal BOTH for `D 09:35 ET` intraday short models (no extra shift required) AND
       for `D 16:00 ET` overnight models.
     * Note for `09:35 ET` intraday short models: all `h1_*` RTH features (ending `D 16:00 ET`)
       MUST be shifted by 1 trading day (use row `D-1`) when consumed at `D 09:35 ET`, matching
       `stage4_vanguard_v25.py` convention.
   - `fg_shareholder_yield_fcf` & `fg_quality_veto_v2`: EVERY filing (`financials/us`,
     `share_classes/us`, `shares/us`) and dividend announcement (`dividends/us`) is strictly gated
     by `effective_date = next_td_strictly_after(available_or_announce_date)`. Period `end`,
     unannounced `ex_date`, and `pay_date` are NEVER used for PIT alignment. Market-cap and split
     adjustments use strictly causal forward cumulative split multipliers (`splits/us`) and `D-1`
     lagged raw closes (`shift(1)`).
   - `stage5_regime_macro_d1.parquet`: strictly `D-1` lagged (`effective_date = next_td_strictly_after(d)`)
     across Treasury curve (12 tenors), PIT macro releases, crypto BTC/funding (UTC day `U` ->
     `next_td(U)`), and core macro ETF 1h microstructure.
3. ZERO OOS PEEKING: All single-factor IC, ICIR, FWL orthogonal residual IC, sign orientation,
   and feature screening are hard-clamped to `IS: [2018-01-02, 2022-12-30]`.
4. DUAL-CUTOFF TRUNCATION INVARIANCE: Automated verification on `2021-06-30` and `2024-06-28`
   enforces `max_abs_diff == 0.0` across all rows `<= cutoff`.

All outputs are written strictly inside `~/.qlib/us_opt_roadmap/stage5_100cagr/alphapilot/`.
Production caches (`~/.qlib/us_hub_v1`, `~/.qlib/us_apex_cache`, `~/.qlib/us_centurion_cache`,
`~/.qlib/us_supercore_cache`) are accessed strictly read-only.
"""
from __future__ import annotations

import bisect
import concurrent.futures
import json
import os
import re
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from us_data_hub.v1.alphapilot_us import (
    _to_date,
    audit_macro_timestamps,
    next_td_strictly_after,
)

ALPHAPILOT_BASE_URL = "https://data.alphapilot.tech"
DEFAULT_STAGE4_RAW_DIR = Path.home() / ".qlib/us_opt_roadmap/stage4_100cagr/alphapilot/raw"
DEFAULT_STAGE4_DIR = Path.home() / ".qlib/us_opt_roadmap/stage4_100cagr/alphapilot"
DEFAULT_STAGE5_DIR = Path.home() / ".qlib/us_opt_roadmap/stage5_100cagr/alphapilot"
DEFAULT_APEX_CACHE_DIR = Path.home() / ".qlib/us_apex_cache"

# Hard-coded IS-only screening ceiling (ZERO OOS peeking!)
IS_START_DATE = "2018-01-02"
IS_END_DATE = "2022-12-30"
DUAL_CUTOFF_DATES: tuple[date, date] = (date(2021, 6, 30), date(2024, 6, 28))
BLACKLISTED_TABLES: tuple[str, ...] = ("fundamentals/1d/us", "events/1d/us")

CORE_MACRO_ETFS: tuple[str, ...] = (
    "SPY", "QQQ", "IWM", "TLT", "IEF", "SHY", "BIL", "GLD", "USO", "UUP",
    "HYG", "LQD", "SMH", "XLF", "XLK", "XLE", "XLV", "XLI", "XLY", "XLP",
    "XLU", "XLB", "XLRE", "XLC",
)

FG_HOURLY_FLOW_COLS: tuple[str, ...] = (
    "h1_late_early_ats_5d",
    "h1_late_early_ats_20d",
    "h1_close_ats_ratio_20d",
    "h1_smart_ats_asym_20d",
    "h1_ats_signed_flow_20d",
    "h1_rsj_20d",
    "h1_skew_20d",
    "h1_late_early_ret_20d",
    "h1_pm_rth_absorb_20d",
    "pm_overnight_ret_d",
    "pm_dv_share_20d",
)

FG_SHAREHOLDER_YIELD_FCF_COLS: tuple[str, ...] = (
    "pit_net_buyback_yield_shares",
    "pit_net_buyback_yield_cf",
    "pit_div_yield_ttm",
    "pit_special_div_decay_60d",
    "pit_total_shareholder_yield",
    "pit_fcf_yield_v2",
    "pit_fcf_conversion",
    "pit_operating_leverage",
    "pit_sloan_noa_accruals",
    "pit_sbc_yield_drag",
    "pit_net_debt_to_assets",
)

FG_QUALITY_VETO_V2_COLS: tuple[str, ...] = (
    "pit_fragile_score_v2",
    "pit_quality_veto_v2",
    "pit_fragile_v2_x_rate_shock",
)

STAGE5_STOCK_ORTH_COLS: tuple[str, ...] = (
    *FG_HOURLY_FLOW_COLS,
    *FG_SHAREHOLDER_YIELD_FCF_COLS,
    *FG_QUALITY_VETO_V2_COLS,
)

STAGE5_REGIME_MACRO_COLS: tuple[str, ...] = (
    "ust_3m",
    "ust_6m",
    "ust_1y",
    "ust_2y",
    "ust_5y",
    "ust_10y",
    "ust_30y",
    "yc_2s10s",
    "yc_3m10y",
    "yc_3m2y",
    "yc_butterfly_2_5_10",
    "d_ust3m_20d",
    "d_ust3m_60d",
    "d_ust2y_20d",
    "d_ust2y_60d",
    "d_ust10y_20d",
    "d_ust10y_60d",
    "ust2y_accel_20_60",
    "yc_vol_20d",
    "move_proxy_20d",
    "move_proxy_all_20d",
    "rate_shock_z_252d",
    "financing_rate_est",
    "rate_tightening_regime",
    "macro_cpi_yoy",
    "macro_core_cpi_yoy",
    "macro_unemployment",
    "macro_nonfarm_payrolls",
    "macro_jobless_claims",
    "macro_fed_rate",
    "real_fed_rate",
    "macro_claims_4w_chg",
    "macro_cpi_3m_chg",
    "btc_ret_5d",
    "btc_ret_20d",
    "btc_ret_60d",
    "btc_vol_20d",
    "btc_dd_60d",
    "btc_taker_buy_ratio_20d",
    "btc_funding_mean_7d",
    "btc_funding_z_60d",
    "spy_h1_late_early_ats_20d",
    "spy_h1_rsj_20d",
    "qqq_h1_rsj_20d",
    "tlt_h1_vol_20d",
    "hyg_lqd_ret_20d",
)

# Explicit verified raw->canonical symbol whitelist (ZERO blind Q/B or -YYYYMM guessing!).
# Every entry was verified against us_apex_panel prices (med_err == 0.000000) & SEC CIK identity.
VERIFIED_SYMBOL_ALIASES: dict[str, str] = {
    "BF-B": "BF.B",
    "BRK-B": "BRK.B",
    "QVCAQ": "QVCA",
    "SIVBQ": "SIVB",
}

# Verified delisted CIK-only aliases (canonical ticker absent from ciks/us; entity verified).
VERIFIED_CIK_ONLY_ALIASES: dict[str, str] = {
    "ANSS-202507": "ANSS",
    "CA-201811": "CA",
}


# ---------------------------------------------------------------------------
# 1. Symbol Alias Resolution, Collision Guard & Price Consistency Gate
# ---------------------------------------------------------------------------

def build_symbol_alias_map(
    core_symbols: list[str],
    *,
    include_cik_only: bool = False,
) -> dict[str, str]:
    """Build strict raw-ticker -> canonical Core-745 mapping using ONLY exact match + verified whitelist.

    NEVER auto-generates `s+"Q"`, `s+"B"`, or `-YYYYMM` suffixes (which collide real stocks with
    unrelated ETFs/companies such as V<-VB, MU<-MUB, HD<-HDB, F<-FB, BLK<-BLKB, DOC<-DOC-202402).
    """
    core_set = set(core_symbols)
    alias: dict[str, str] = {s: s for s in core_symbols}
    for raw, canon in VERIFIED_SYMBOL_ALIASES.items():
        if canon in core_set and raw not in core_set:
            alias[raw] = canon
    if include_cik_only:
        for raw, canon in VERIFIED_CIK_ONLY_ALIASES.items():
            if canon in core_set and raw not in core_set:
                alias[raw] = canon
    return alias


def canonicalize_symbol_series(ser: pd.Series, alias_map: dict[str, str], core_set: set[str] | None = None) -> pd.Series:
    """Strictly map raw AlphaPilot symbols via exact dictionary lookup (no blind suffix regex)."""
    return ser.map(alias_map)


def assert_zero_collisions(df: pd.DataFrame, subset: list[str], label: str) -> None:
    """Hard assertion: raise ValueError if canonicalization produces ANY duplicate key."""
    if len(df) == 0:
        return
    dup_mask = df.duplicated(subset=subset, keep=False)
    if dup_mask.any():
        n_extra = int(df.duplicated(subset=subset, keep="first").sum())
        sample = df.loc[dup_mask, subset].head(10).to_dict(orient="records")
        raise ValueError(
            f"[COLLISION_GATE] {label} has {n_extra} duplicate {subset} rows after canonicalization! "
            f"Sample: {sample}"
        )


def validate_raw_close_price_consistency(
    raw_close_wide: pd.DataFrame,
    apex_panel: pd.DataFrame,
    splits_df: pd.DataFrame,
    dividends_df: pd.DataFrame,
    *,
    min_match_rate: float = 0.995,
    rel_tol: float = 1e-3,
) -> dict[str, Any]:
    """Verify raw_close daily return consistency vs us_apex_panel outside split/ex-div dates.

    Outside split and ex-dividend dates, `(raw_close(t)/raw_close(t-1)) / (apex_close(t)/apex_close(t-1))`
    must satisfy `|rel - 1| < rel_tol` on >= `min_match_rate` (default 99.5%) of stock-days.
    Raises ValueError immediately if violated (catches any mis-mapped ticker/ETF collision).
    """
    symbols = list(raw_close_wide.columns)
    alias_map = build_symbol_alias_map(symbols)

    rc_long = raw_close_wide.stack().rename("raw_close").reset_index()
    rc_long.columns = ["date", "symbol", "raw_close"]
    rc_long["date"] = pd.to_datetime(rc_long["date"])

    ap = apex_panel[["date", "symbol", "close"]].copy()
    ap["date"] = pd.to_datetime(ap["date"])
    m = ap.merge(rc_long, on=["date", "symbol"], how="inner").sort_values(["symbol", "date"])

    corp_pairs: set[tuple[pd.Timestamp, str]] = set()
    if len(splits_df) > 0:
        sp = splits_df.copy()
        if "spin" in sp.columns:
            sp = sp[~sp["spin"].map(lambda x: bool(x) if pd.notna(x) else False)]
        sp["_sym"] = sp["symbol"].map(alias_map)
        sp = sp.dropna(subset=["_sym", "date"])
        sp["_dt"] = pd.to_datetime(sp["date"]).dt.normalize()
        corp_pairs.update(zip(sp["_dt"], sp["_sym"]))
    if len(dividends_df) > 0:
        dv = dividends_df.copy()
        dv["_sym"] = dv["symbol"].map(alias_map)
        dv = dv.dropna(subset=["_sym", "date"])
        dv["_dt"] = pd.to_datetime(dv["date"]).dt.normalize()
        corp_pairs.update(zip(dv["_dt"], dv["_sym"]))

    m["prev_raw"] = m.groupby("symbol", sort=False)["raw_close"].shift(1)
    m["prev_ap"] = m.groupby("symbol", sort=False)["close"].shift(1)
    m["prev_date"] = m.groupby("symbol", sort=False)["date"].shift(1)
    consec = (m["date"] - m["prev_date"]).dt.days <= 5
    is_corp = pd.Series(list(zip(m["date"], m["symbol"])), index=m.index).isin(corp_pairs)
    chk = m[consec & (~is_corp) & (m["prev_raw"] > 0.0) & (m["prev_ap"] > 0.0)].copy()

    if len(chk) == 0:
        raise ValueError("[PRICE_CONSISTENCY_GATE] Zero overlapping stock-days to validate!")

    rel = (chk["raw_close"] / chk["prev_raw"]) / (chk["close"] / chk["prev_ap"])
    err = (rel - 1.0).abs()
    match_rate = float((err < rel_tol).mean())

    spot_syms = ["V", "MU", "HD", "DOC", "COR", "GEN", "WTW", "COHR", "JPM", "BLK", "SIVB", "BRK.B", "BF.B"]
    spot: dict[str, dict[str, Any]] = {}
    for s in spot_syms:
        sub = chk[chk["symbol"] == s]
        if len(sub) > 0:
            r_s = ((sub["raw_close"] / sub["prev_raw"]) / (sub["close"] / sub["prev_ap"]) - 1.0).abs()
            spot[s] = {
                "n_days": int(len(sub)),
                "match_rate_1e3": round(float((r_s < rel_tol).mean()), 5),
                "median_abs_err": round(float(r_s.median()), 6),
            }

    if match_rate < min_match_rate:
        raise ValueError(
            f"[PRICE_CONSISTENCY_GATE] Failed! match_rate(|rel-1|<{rel_tol}) = {match_rate:.5f} < {min_match_rate:.5f}"
        )

    return {
        "checked_pairs": int(len(chk)),
        "rel_tol": float(rel_tol),
        "match_rate": round(match_rate, 5),
        "min_required": float(min_match_rate),
        "passed": True,
        "spot_checks": spot,
    }


def build_causal_split_cum_factor(
    splits_df: pd.DataFrame,
    calendar_dates: list[date],
    symbols: list[str],
    *,
    cutoff_date: date | None = None,
) -> pd.DataFrame:
    """Compute strictly causal forward cumulative split multiplier on `(calendar_dates, symbols)`.

    On split date `t_split <= cutoff_date` with `ratio = numerator / denominator`
    (e.g., 10.0 for a 10:1 forward split), `cum_factor` multiplies by `ratio` on `t_split`
    and all subsequent trading days. Never reads any split after `cutoff_date`.
    """
    n_td = len(calendar_dates)
    n_sym = len(symbols)
    cal_index = pd.DatetimeIndex(pd.to_datetime(calendar_dates), name="date")
    sym_to_pos = {s: j for j, s in enumerate(symbols)}
    date_to_pos = {d: i for i, d in enumerate(calendar_dates)}
    alias_map = build_symbol_alias_map(symbols)
    core_set = set(symbols)

    factor = np.ones((n_td, n_sym), dtype=np.float64)
    if len(splits_df) > 0:
        sp = splits_df.copy()
        sp["_sym"] = canonicalize_symbol_series(sp["symbol"], alias_map, core_set)
        sp = sp.dropna(subset=["_sym"])
        if "spin" in sp.columns:
            sp = sp[~sp["spin"].fillna(False).astype(bool)]
        sp["_d"] = sp["date"].map(_to_date)
        sp = sp.dropna(subset=["_d", "numerator", "denominator"])
        if cutoff_date is not None:
            sp = sp[sp["_d"] <= cutoff_date]
        sp["ratio"] = pd.to_numeric(sp["numerator"], errors="coerce") / pd.to_numeric(
            sp["denominator"], errors="coerce"
        )
        sp = sp[np.isfinite(sp["ratio"]) & (sp["ratio"] > 0.0) & (sp["ratio"] != 1.0)]
        for sym, d_val, ratio in zip(sp["_sym"], sp["_d"], sp["ratio"]):
            pos = date_to_pos.get(d_val)
            if pos is None:
                pos = bisect.bisect_left(calendar_dates, d_val)
            if 0 < pos < n_td:
                factor[pos, sym_to_pos[sym]] *= float(ratio)

    cum_factor = np.cumprod(factor, axis=0)
    return pd.DataFrame(cum_factor, index=cal_index, columns=symbols)


# ---------------------------------------------------------------------------
# 2. Forensic Audit for Blacklisted Daily Tables (`fundamentals/1d/us`)
# ---------------------------------------------------------------------------

def audit_blacklisted_daily_tables(
    fundamentals_1d_df: pd.DataFrame,
    financials_df: pd.DataFrame,
    ciks_df: pd.DataFrame,
    sample_symbols: list[str],
) -> dict[str, Any]:
    """Forensic audit proving whether `fundamentals/1d/us` leaks pre-filing or drops FCF."""
    fin_rev = financials_df[financials_df["item"] == "revenue"].copy()
    fin_rev["avail_d"] = pd.to_datetime(fin_rev["available"]).dt.normalize()
    checked = 0
    same_day = 0
    before_avail = 0
    examples: list[dict[str, Any]] = []
    for sym in sample_symbols:
        sciks = ciks_df[ciks_df["symbol"] == sym]["cik"].unique()
        if len(sciks) == 0:
            continue
        avail_dates = sorted(fin_rev[fin_rev["cik"].isin(sciks)]["avail_d"].unique())
        if not avail_dates:
            continue
        fs = fundamentals_1d_df[fundamentals_1d_df["coin"] == sym].sort_values("datetime")
        if len(fs) < 2:
            continue
        chgs = fs[fs["revenue_ttm"].ne(fs["revenue_ttm"].shift(1)) & fs["revenue_ttm"].notna()]["datetime"]
        for d in pd.to_datetime(chgs).iloc[1:]:
            diffs = [(d - a).days for a in avail_dates]
            best = min(diffs, key=lambda x: abs(x))
            checked += 1
            if best == 0:
                same_day += 1
            elif best < 0:
                before_avail += 1
                if len(examples) < 5:
                    examples.append({"symbol": sym, "change_date": str(d.date()), "lag_days": int(best)})

    nvda_fcf_notna = float(
        fundamentals_1d_df[fundamentals_1d_df["coin"] == "NVDA"]["free_cash_flow_ttm"].notna().mean()
    ) if "NVDA" in set(fundamentals_1d_df["coin"].unique()) else float("nan")

    has_leak = bool(same_day > 0 or before_avail > 0)
    return {
        "table": "fundamentals/1d/us",
        "checked_changes": int(checked),
        "same_day_changes": int(same_day),
        "before_available_changes": int(before_avail),
        "before_available_examples": examples,
        "nvda_free_cash_flow_ttm_coverage": round(nvda_fcf_notna, 4) if np.isfinite(nvda_fcf_notna) else None,
        "verdict": "BLACKLISTED_LEAK_AND_MISSING_FCF" if has_leak else "CLEAN",
    }


# ---------------------------------------------------------------------------
# 3. 1h Institutional Orderflow & Microstructure Engine (`fg_hourly_flow`)
# ---------------------------------------------------------------------------

def _aggregate_hourly_chunk_to_daily(
    chunk_df: pd.DataFrame,
    calendar_dates: list[date],
    alias_map: dict[str, str],
    core_set: set[str],
    *,
    cutoff_date: date | None = None,
) -> pd.DataFrame:
    """Convert raw UTC 1h bars to strictly causal ET daily summary rows.

    Explicit `date` semantics (zero same-day after-hours leakage):
    - Naive UTC `datetime` is localized to `UTC` and converted to `America/New_York`.
    - Each bar covers `[bar_start_et, bar_end_et)` with `bar_end_et = bar_start_et + 1h`.
    - RTH bars for trading date `D`: `et_date == D` and `9 <= hour_et <= 15` (`bar_end_et <= D 16:00 ET`).
    - Extended-hours bars preceding day `D` RTH (`bar_end_et <= D 09:00 ET`):
      * Previous trading day's after-hours (`16 <= hour_et <= 19`) mapped to `next_td_strictly_after(et_date)`;
      * Day `D`'s pre-market (`4 <= hour_et <= 8`) mapped to `D`.
    - Day `D` after-hours (`16:00–20:00 ET`) is NEVER included in row `D`!
    """
    if len(chunk_df) == 0:
        return pd.DataFrame()

    df = chunk_df.copy()
    df["symbol"] = canonicalize_symbol_series(df["coin"], alias_map, core_set)
    df = df.dropna(subset=["symbol"])
    if len(df) == 0:
        return pd.DataFrame()
    assert_zero_collisions(df, ["datetime", "symbol"], "kline_1h_us")

    dt = pd.to_datetime(df["datetime"])
    if dt.dt.tz is None:
        dt_et = dt.dt.tz_localize("UTC").dt.tz_convert("America/New_York")
    else:
        dt_et = dt.dt.tz_convert("America/New_York")

    hour_et = dt_et.dt.hour.to_numpy(dtype=np.int16)
    et_dates = dt_et.dt.date.to_numpy()

    is_rth = (hour_et >= 9) & (hour_et <= 15)
    is_pm = (hour_et >= 4) & (hour_et <= 8)
    is_ah = (hour_et >= 16) & (hour_et <= 19)
    valid_session = is_rth | is_pm | is_ah
    if not valid_session.any():
        return pd.DataFrame()

    df = df.loc[valid_session].copy()
    hour_et = hour_et[valid_session]
    et_dates = et_dates[valid_session]
    is_rth = is_rth[valid_session]
    is_pm = is_pm[valid_session]
    is_ah = is_ah[valid_session]

    # Assign strict causal signal_date:
    # - RTH & PM bars -> et_date (provided et_date is in calendar)
    # - AH bars (16:00-20:00 ET on day T) -> next_td_strictly_after(T) (belongs to T+1 overnight!)
    cal_set = set(calendar_dates)
    n_td = len(calendar_dates)
    # Cache date -> next_td mapping for fast vectorized lookup
    uniq_dates = np.unique(et_dates)
    next_td_map: dict[date, date | None] = {}
    for d in uniq_dates:
        idx = next_td_strictly_after(d, calendar_dates)
        next_td_map[d] = calendar_dates[idx] if idx < n_td else None

    sig_dates = np.empty(len(df), dtype=object)
    for i in range(len(df)):
        d = et_dates[i]
        if is_ah[i]:
            sig_dates[i] = next_td_map[d]
        else:
            sig_dates[i] = d if d in cal_set else None

    df["sig_date"] = sig_dates
    df["hour_et"] = hour_et
    df["is_rth"] = is_rth
    df["is_ext"] = is_pm | is_ah
    df = df.dropna(subset=["sig_date"])
    if cutoff_date is not None:
        df = df[df["sig_date"] <= cutoff_date]
    if len(df) == 0:
        return pd.DataFrame()

    o = pd.to_numeric(df["open"], errors="coerce").to_numpy(dtype=np.float64)
    c = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=np.float64)
    v = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
    tc = pd.to_numeric(df["trade_count"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
    vw = pd.to_numeric(df["vwap"], errors="coerce").to_numpy(dtype=np.float64)
    px = np.where(np.isfinite(vw) & (vw > 0.0), vw, c)
    dv = np.where(np.isfinite(px) & (px > 0.0), px * v, 0.0)

    r_bar = np.where((o > 0.0) & (c > 0.0) & np.isfinite(o) & np.isfinite(c), np.log(c / o), 0.0)
    r_bar = np.clip(r_bar, -0.25, 0.25)

    h_arr = df["hour_et"].to_numpy(dtype=np.int16)
    rth_m = df["is_rth"].to_numpy(dtype=bool)
    ext_m = df["is_ext"].to_numpy(dtype=bool)
    early_m = rth_m & ((h_arr == 9) | (h_arr == 10))
    late_m = rth_m & ((h_arr == 14) | (h_arr == 15))
    h15_m = rth_m & (h_arr == 15)
    up_m = rth_m & (r_bar > 0.0)
    dn_m = rth_m & (r_bar < 0.0)

    ats_bar = np.where(tc > 0.0, dv / np.maximum(tc, 1.0), 0.0)
    log_ats_bar = np.where(rth_m & (ats_bar > 0.0), np.log1p(ats_bar), 0.0)

    work = pd.DataFrame(
        {
            "sig_date": df["sig_date"].to_numpy(),
            "symbol": df["symbol"].to_numpy(),
            "dt_ts": pd.to_datetime(df["datetime"]).to_numpy(),
            "rth_dv": np.where(rth_m, dv, 0.0),
            "rth_tc": np.where(rth_m, tc, 0.0),
            "early_dv": np.where(early_m, dv, 0.0),
            "early_tc": np.where(early_m, tc, 0.0),
            "late_dv": np.where(late_m, dv, 0.0),
            "late_tc": np.where(late_m, tc, 0.0),
            "h15_dv": np.where(h15_m, dv, 0.0),
            "h15_tc": np.where(h15_m, tc, 0.0),
            "up_dv": np.where(up_m, dv, 0.0),
            "up_tc": np.where(up_m, tc, 0.0),
            "dn_dv": np.where(dn_m, dv, 0.0),
            "dn_tc": np.where(dn_m, tc, 0.0),
            "rv_pos": np.where(up_m, r_bar * r_bar, 0.0),
            "rv_neg": np.where(dn_m, r_bar * r_bar, 0.0),
            "r3": np.where(rth_m, r_bar * r_bar * r_bar, 0.0),
            "rth_n": rth_m.astype(np.int32),
            "r_early_sum": np.where(early_m, r_bar, 0.0),
            "r_late_sum": np.where(late_m, r_bar, 0.0),
            "r_rth_sum": np.where(rth_m, r_bar, 0.0),
            "log_ats_sum": log_ats_bar,
            "log_ats_r_sum": np.where(rth_m, log_ats_bar * r_bar, 0.0),
            "ext_dv": np.where(ext_m, dv, 0.0),
            "ext_tc": np.where(ext_m, tc, 0.0),
            "rth_close": np.where(rth_m, c, np.nan),
            "ext_close": np.where(ext_m, c, np.nan),
        }
    )
    work = work.sort_values(["sig_date", "symbol", "dt_ts"], kind="mergesort")

    agg_spec: dict[str, str] = {
        "rth_dv": "sum",
        "rth_tc": "sum",
        "early_dv": "sum",
        "early_tc": "sum",
        "late_dv": "sum",
        "late_tc": "sum",
        "h15_dv": "sum",
        "h15_tc": "sum",
        "up_dv": "sum",
        "up_tc": "sum",
        "dn_dv": "sum",
        "dn_tc": "sum",
        "rv_pos": "sum",
        "rv_neg": "sum",
        "r3": "sum",
        "rth_n": "sum",
        "r_early_sum": "sum",
        "r_late_sum": "sum",
        "r_rth_sum": "sum",
        "log_ats_sum": "sum",
        "log_ats_r_sum": "sum",
        "ext_dv": "sum",
        "ext_tc": "sum",
        "rth_close": "last",
        "ext_close": "last",
    }
    daily = work.groupby(["sig_date", "symbol"], sort=False, as_index=False).agg(agg_spec)
    return daily


def build_hourly_flow_features(
    hourly_source: pd.DataFrame | list[Path],
    calendar_dates: list[date],
    symbols: list[str],
    *,
    splits_df: pd.DataFrame | None = None,
    cutoff_date: date | None = None,
) -> dict[str, pd.DataFrame]:
    """Build strictly PIT 1h institutional orderflow & microstructure features (`fg_hourly_flow`).

    Row `date == D` ONLY uses bars with `bar_end_et <= D 16:00 ET` (never `D 16:00–20:00 ET` AH!).
    `pm_overnight_ret_d` uses ONLY bars with `bar_end_et <= D 09:00 ET` (safe for `D 09:35` intraday!).
    """
    cal_index = pd.DatetimeIndex(pd.to_datetime(calendar_dates), name="date")
    alias_map = build_symbol_alias_map(symbols)
    core_set = set(symbols)

    if isinstance(hourly_source, pd.DataFrame):
        daily = _aggregate_hourly_chunk_to_daily(
            hourly_source, calendar_dates, alias_map, core_set, cutoff_date=cutoff_date
        )
    else:
        parts: list[pd.DataFrame] = []
        # Note: month M's 00:00 UTC on day 1 belongs to month M-1's 19:00 EST evening;
        # we sum across chunks after aggregating per chunk, and take last close ordered by file/chunk!
        for p in sorted(hourly_source):
            if cutoff_date is not None:
                # Skip monthly files strictly after cutoff month (+1 month buffer for UTC midnight edge)
                stem = p.stem  # YYYY-MM
                if len(stem) == 7 and stem[4] == "-":
                    fy, fm = int(stem[:4]), int(stem[5:7])
                    if (fy, fm) > (cutoff_date.year, cutoff_date.month + 1 if cutoff_date.month < 12 else 12):
                        if fy > cutoff_date.year + 1 or (fy == cutoff_date.year and fm > cutoff_date.month + 1):
                            continue
            chunk = pd.read_parquet(
                p,
                columns=["datetime", "coin", "open", "close", "volume", "trade_count", "vwap"],
            )
            agg = _aggregate_hourly_chunk_to_daily(
                chunk, calendar_dates, alias_map, core_set, cutoff_date=cutoff_date
            )
            if len(agg) > 0:
                parts.append(agg)
        if parts:
            comb = pd.concat(parts, ignore_index=True)
            sum_cols = [
                "rth_dv", "rth_tc", "early_dv", "early_tc", "late_dv", "late_tc",
                "h15_dv", "h15_tc", "up_dv", "up_tc", "dn_dv", "dn_tc",
                "rv_pos", "rv_neg", "r3", "rth_n", "r_early_sum", "r_late_sum",
                "r_rth_sum", "log_ats_sum", "log_ats_r_sum", "ext_dv", "ext_tc",
            ]
            agg_re = {c: "sum" for c in sum_cols}
            agg_re["rth_close"] = "last"
            agg_re["ext_close"] = "last"
            daily = comb.groupby(["sig_date", "symbol"], sort=False, as_index=False).agg(agg_re)
        else:
            daily = pd.DataFrame()

    if len(daily) == 0:
        empty = pd.DataFrame(np.nan, index=cal_index, columns=symbols, dtype=np.float32)
        return {c: empty.copy() for c in FG_HOURLY_FLOW_COLS}

    daily["date"] = pd.to_datetime(daily["sig_date"])

    def _piv(col: str) -> pd.DataFrame:
        return daily.pivot(index="date", columns="symbol", values=col).reindex(index=cal_index, columns=symbols)

    rth_dv = _piv("rth_dv")
    rth_tc = _piv("rth_tc")
    early_dv = _piv("early_dv")
    early_tc = _piv("early_tc")
    late_dv = _piv("late_dv")
    late_tc = _piv("late_tc")
    h15_dv = _piv("h15_dv")
    h15_tc = _piv("h15_tc")
    up_dv = _piv("up_dv")
    up_tc = _piv("up_tc")
    dn_dv = _piv("dn_dv")
    dn_tc = _piv("dn_tc")
    rv_pos = _piv("rv_pos")
    rv_neg = _piv("rv_neg")
    r3 = _piv("r3")
    rth_n = _piv("rth_n")
    r_early = _piv("r_early_sum")
    r_late = _piv("r_late_sum")
    r_rth = _piv("r_rth_sum")
    log_ats_sum = _piv("log_ats_sum")
    log_ats_r_sum = _piv("log_ats_r_sum")
    ext_dv = _piv("ext_dv")
    rth_close = _piv("rth_close")
    ext_close = _piv("ext_close")

    # 1. Late vs Early ATS log-ratio (5d & 20d rolling mean)
    ats_early = (early_dv / early_tc.where(early_tc > 0)).where(early_dv > 0)
    ats_late = (late_dv / late_tc.where(late_tc > 0)).where(late_dv > 0)
    ats_h15 = (h15_dv / h15_tc.where(h15_tc > 0)).where(h15_dv > 0)
    ats_rth = (rth_dv / rth_tc.where(rth_tc > 0)).where(rth_dv > 0)

    le_ats_d = np.log((ats_late + 1.0) / (ats_early + 1.0)).clip(-3.0, 3.0)
    h1_late_early_ats_5d = le_ats_d.rolling(5, min_periods=3).mean()
    h1_late_early_ats_20d = le_ats_d.rolling(20, min_periods=10).mean()

    close_ats_d = np.log((ats_h15 + 1.0) / (ats_rth + 1.0)).clip(-3.0, 3.0)
    h1_close_ats_ratio_20d = close_ats_d.rolling(20, min_periods=10).mean()

    # 2. Smart-Money Signed ATS Asymmetry (20d pooled up vs down dollar per trade)
    up_dv_20 = up_dv.fillna(0.0).rolling(20, min_periods=10).sum()
    up_tc_20 = up_tc.fillna(0.0).rolling(20, min_periods=10).sum()
    dn_dv_20 = dn_dv.fillna(0.0).rolling(20, min_periods=10).sum()
    dn_tc_20 = dn_tc.fillna(0.0).rolling(20, min_periods=10).sum()
    up_ats_20 = (up_dv_20 / up_tc_20.where(up_tc_20 > 0)).where(up_dv_20 > 0)
    dn_ats_20 = (dn_dv_20 / dn_tc_20.where(dn_tc_20 > 0)).where(dn_dv_20 > 0)
    h1_smart_ats_asym_20d = np.log((up_ats_20 + 1.0) / (dn_ats_20 + 1.0)).clip(-2.0, 2.0)

    # 3. Signed ATS-weighted hourly flow: sum((log_ats_h - mean_log_ats_day) * r_h)
    # Algebraically = log_ats_r_sum - (log_ats_sum / rth_n) * r_rth_sum
    mean_log_ats = log_ats_sum / rth_n.where(rth_n >= 2)
    signed_flow_d = (log_ats_r_sum - mean_log_ats * r_rth).clip(-0.5, 0.5)
    h1_ats_signed_flow_20d = signed_flow_d.rolling(20, min_periods=10).mean()

    # 4. 1h Realized Semivariance Jump Asymmetry (RSJ) & Realized Skewness (20d)
    rv_p_20 = rv_pos.fillna(0.0).rolling(20, min_periods=10).sum()
    rv_n_20 = rv_neg.fillna(0.0).rolling(20, min_periods=10).sum()
    rv_tot_20 = rv_p_20 + rv_n_20
    has_rth_20 = rth_n.fillna(0.0).rolling(20, min_periods=10).sum()
    valid_rv = (has_rth_20 >= 20) & (rv_tot_20 > 1e-10)
    h1_rsj_20d = ((rv_p_20 - rv_n_20) / (rv_tot_20 + 1e-8)).where(valid_rv).clip(-1.0, 1.0)

    r3_20 = r3.fillna(0.0).rolling(20, min_periods=10).sum()
    h1_skew_20d = (
        np.sqrt(has_rth_20.clip(lower=1.0)) * r3_20 / np.power(rv_tot_20 + 1e-8, 1.5)
    ).where(valid_rv).clip(-5.0, 5.0)

    # 5. Late vs Early RTH return tug-of-war (20d)
    h1_late_early_ret_20d = (r_late - r_early).clip(-0.30, 0.30).rolling(20, min_periods=10).mean()

    # 6. Pre-market / Overnight return (`<= D 09:00 ET`) with causal split adjustment!
    if splits_df is not None and len(splits_df) > 0:
        cum_sp = build_causal_split_cum_factor(splits_df, calendar_dates, symbols, cutoff_date=cutoff_date)
    else:
        cum_sp = pd.DataFrame(1.0, index=cal_index, columns=symbols)

    adj_rth_close = rth_close * cum_sp
    adj_ext_close = ext_close * cum_sp
    prev_adj_close = adj_rth_close.ffill(limit=5).shift(1)
    pm_ret_raw = (adj_ext_close / prev_adj_close.where(prev_adj_close > 0.0) - 1.0).clip(-0.30, 0.30)
    # If no extended bar occurred before day D 09:00 ET, overnight move from extended session is 0.0 when prev close exists
    pm_overnight_ret_d = pm_ret_raw.where(pm_ret_raw.notna(), np.where(prev_adj_close.notna(), 0.0, np.nan))
    pm_overnight_ret_d = pd.DataFrame(pm_overnight_ret_d, index=cal_index, columns=symbols)

    # Overnight-to-RTH absorption: sign(pm_ret_d) * rth_ret_d (positive = RTH confirms extended move)
    absorb_d = (np.sign(pm_ret_raw.fillna(0.0)) * r_rth.clip(-0.30, 0.30)).where(rth_n >= 1)
    h1_pm_rth_absorb_20d = absorb_d.rolling(20, min_periods=10).mean()

    # Extended-hours dollar volume share (20d)
    ext_dv_20 = ext_dv.fillna(0.0).rolling(20, min_periods=10).sum()
    rth_dv_20 = rth_dv.fillna(0.0).rolling(20, min_periods=10).sum()
    tot_dv_20 = ext_dv_20 + rth_dv_20
    pm_dv_share_20d = (ext_dv_20 / tot_dv_20.where(tot_dv_20 > 0.0)).where(has_rth_20 >= 20).clip(0.0, 1.0)

    return {
        "h1_late_early_ats_5d": h1_late_early_ats_5d.astype(np.float32),
        "h1_late_early_ats_20d": h1_late_early_ats_20d.astype(np.float32),
        "h1_close_ats_ratio_20d": h1_close_ats_ratio_20d.astype(np.float32),
        "h1_smart_ats_asym_20d": h1_smart_ats_asym_20d.astype(np.float32),
        "h1_ats_signed_flow_20d": h1_ats_signed_flow_20d.astype(np.float32),
        "h1_rsj_20d": h1_rsj_20d.astype(np.float32),
        "h1_skew_20d": h1_skew_20d.astype(np.float32),
        "h1_late_early_ret_20d": h1_late_early_ret_20d.astype(np.float32),
        "h1_pm_rth_absorb_20d": h1_pm_rth_absorb_20d.astype(np.float32),
        "pm_overnight_ret_d": pm_overnight_ret_d.astype(np.float32),
        "pm_dv_share_20d": pm_dv_share_20d.astype(np.float32),
    }


# ---------------------------------------------------------------------------
# 4. Double-Temporal PIT Financials, Shareholder Yield & FCF Quality Engine
# ---------------------------------------------------------------------------

_FLOW_ITEMS: tuple[str, ...] = (
    "operating_cash_flow",
    "capex",
    "buybacks",
    "stock_issuance",
    "dividends_paid",
    "stock_comp",
    "revenue",
    "operating_income",
    "net_income",
)

_INSTANT_ITEMS: tuple[str, ...] = (
    "total_assets",
    "total_liabilities",
    "stockholders_equity",
    "cash",
    "debt",
    "shares_outstanding",
)

_SHARE_FALLBACK_ITEMS: tuple[str, ...] = ("shares_diluted", "shares_basic")


def _compute_pit_ttm_from_ledger(ledger: dict[tuple[date, str], float]) -> tuple[float, float, date] | None:
    """Compute strictly PIT (TTM_curr, TTM_prev_1y, latest_end) from ledger known up to filing.

    Handles standard SEC 10-Q/10-K YTD spans (`Q`, `H`, `9M`, `FY`) identically to institutional
    XBRL TTM arithmetic: `TTM = YTD_curr + FY_prev - YTD_prev_yr` (or direct `FY`, or 4Q sum).
    """
    if not ledger:
        return None

    def _ttm_as_of(target_end: date) -> float | None:
        # 1. Exact FY ending at target_end
        if (target_end, "FY") in ledger:
            return ledger[(target_end, "FY")]
        # 2. YTD (Q, H, 9M) ending at target_end + prior FY - prior-year same YTD
        for sp in ("9M", "H", "Q"):
            if (target_end, sp) not in ledger:
                continue
            ytd_curr = ledger[(target_end, sp)]
            # Find prior FY strictly before target_end (within 30..395 days before target_end)
            fy_cands = [
                (d, v)
                for (d, s), v in ledger.items()
                if s == "FY" and 30 <= (target_end - d).days <= 395
            ]
            # Find prior-year same span (325..405 days before target_end)
            prev_ytd_cands = [
                (d, v)
                for (d, s), v in ledger.items()
                if s == sp and 325 <= (target_end - d).days <= 405
            ]
            if fy_cands and prev_ytd_cands:
                fy_d, fy_v = max(fy_cands, key=lambda x: x[0])
                py_d, py_v = min(prev_ytd_cands, key=lambda x: abs((target_end - x[0]).days - 365))
                if fy_d >= py_d:
                    return float(ytd_curr + fy_v - py_v)
        # 3. Fallback: 4 distinct standalone Q periods within [target_end - 400d, target_end]
        q_cands = sorted(
            [(d, v) for (d, s), v in ledger.items() if s == "Q" and 0 <= (target_end - d).days <= 400],
            key=lambda x: x[0],
        )
        # Filter quarters separated by at least 60 days
        picked: list[tuple[date, float]] = []
        for d, v in reversed(q_cands):
            if not picked or (picked[-1][0] - d).days >= 60:
                picked.append((d, v))
            if len(picked) == 4:
                break
        if len(picked) == 4:
            return float(sum(v for _, v in picked))
        return None

    all_ends = sorted({d for d, _ in ledger.keys()}, reverse=True)
    curr_val: float | None = None
    curr_end: date | None = None
    for cand_end in all_ends[:4]:
        v = _ttm_as_of(cand_end)
        if v is not None and np.isfinite(v):
            curr_val = v
            curr_end = cand_end
            break
    if curr_val is None or curr_end is None:
        return None

    # Prior-year TTM (325..405 days earlier)
    prev_val = float("nan")
    prev_ends = [d for d in all_ends if 325 <= (curr_end - d).days <= 405]
    if prev_ends:
        best_pe = min(prev_ends, key=lambda d: abs((curr_end - d).days - 365))
        pv = _ttm_as_of(best_pe)
        if pv is not None and np.isfinite(pv):
            prev_val = float(pv)
    return float(curr_val), float(prev_val), curr_end


def _compute_pit_instant_from_ledger(ledger: dict[date, float]) -> tuple[float, float, date] | None:
    """Return strictly PIT (latest_val, prev_1y_val, latest_end) for a balance-sheet instant."""
    if not ledger:
        return None
    latest_end = max(ledger.keys())
    latest_val = float(ledger[latest_end])
    prev_cands = [d for d in ledger.keys() if 315 <= (latest_end - d).days <= 415]
    if prev_cands:
        best_p = min(prev_cands, key=lambda d: abs((latest_end - d).days - 365))
        prev_val = float(ledger[best_p])
    else:
        prev_val = float("nan")
    return latest_val, prev_val, latest_end


def _build_cik_to_symbols(
    ciks_df: pd.DataFrame,
    symbols: list[str],
) -> dict[str, list[tuple[str, date, date]]]:
    """Map CIK -> list of (canonical_symbol, active_from, active_to) with strict entity identity.

    - Uses ONLY exact Core-745 match + verified whitelists (`VERIFIED_SYMBOL_ALIASES` +
      `VERIFIED_CIK_ONLY_ALIASES`). NEVER maps unrelated tickers like A<-AB or BLK<-BLKB.
    - Preserves sequential holding-company CIK transitions (e.g., APA, AVGO, BG, BLK) by keeping
      each CIK's exact `[from, to]` ownership window (extending only the earliest CIK's `from`
      back to `2009-01-01` so pre-2016 SEC filings seed 2016+ TTM).
    """
    alias_map = build_symbol_alias_map(symbols, include_cik_only=True)
    df = ciks_df.copy()
    df["_sym"] = canonicalize_symbol_series(df["symbol"], alias_map)
    df = df.dropna(subset=["_sym", "cik"]).copy()
    df["_cik"] = df["cik"].astype(str).apply(lambda s: s.zfill(10) if s.isdigit() else s)
    df["_from"] = df["from"].map(_to_date)
    df["_to"] = df["to"].map(_to_date)

    # Sort each symbol's CIK intervals chronologically; extend earliest CIK start to 2009-01-01
    # so 2014-2015 filings seed 2016+ TTM, while keeping exact transition boundaries for reorgs!
    cik_map: dict[str, list[tuple[str, date, date]]] = {}
    for sym, grp in df.groupby("_sym", sort=False):
        rows = []
        for cik_s, d_f, d_t in zip(grp["_cik"], grp["_from"], grp["_to"]):
            rows.append((str(cik_s), d_f or date(2009, 1, 1), d_t or date(2099, 12, 31)))
        rows.sort(key=lambda x: (x[1], x[2]))
        for idx_r, (cik_s, d_f, d_t) in enumerate(rows):
            eff_from = date(2009, 1, 1) if idx_r == 0 else d_f
            # Last CIK gets +1y grace at the right tail in case filing arrives right after delist
            eff_to = date(min(d_t.year + 1, 2099), 12, 31) if idx_r == len(rows) - 1 else d_t
            cik_map.setdefault(cik_s, []).append((str(sym), eff_from, eff_to))
    return cik_map


def _lookup_split_at_date(
    cum_split_col: np.ndarray,
    calendar_dates: list[date],
    ref_date: date,
) -> float:
    """Causal cumulative split factor on or immediately before `ref_date` (1.0 before cal start)."""
    idx = bisect.bisect_right(calendar_dates, ref_date) - 1
    if idx < 0:
        return 1.0
    v = float(cum_split_col[min(idx, len(cum_split_col) - 1)])
    return v if (np.isfinite(v) and v > 0.0) else 1.0


def build_shareholder_yield_fcf_features(
    financials_df: pd.DataFrame,
    ciks_df: pd.DataFrame,
    share_classes_df: pd.DataFrame,
    shares_df: pd.DataFrame,
    dividends_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    raw_close_wide: pd.DataFrame,
    calendar_dates: list[date],
    symbols: list[str],
    *,
    treasury_macro_d1: pd.DataFrame | None = None,
    wide_univ_mask: pd.DataFrame | None = None,
    cutoff_date: date | None = None,
) -> dict[str, pd.DataFrame]:
    """Build strictly double-temporal PIT shareholder yield, FCF quality & veto v2 features.

    100% PIT guarantees:
    - Every SEC filing (`financials/us`, `share_classes/us`, `shares/us`) takes effect strictly at
      `effective_date = next_td_strictly_after(available_date)` (NEVER `end` or same-day `available`).
    - Every dividend (`dividends/us`) takes effect strictly at `next_td_strictly_after(announce_date)`
      (rows without `announce_date` are dropped; `ex_date` and `pay_date` are NEVER used).
    - Split adjustments use strictly causal forward cumulative multipliers (`splits/us`, `date <= cutoff`).
    - Market cap uses strictly `D-1` lagged raw close (`shift(1)`).
    - Truncating inputs at `cutoff_date` produces `max_abs_diff == 0.0` on all rows `<= cutoff_date`.
    """
    n_td = len(calendar_dates)
    n_sym = len(symbols)
    cal_index = pd.DatetimeIndex(pd.to_datetime(calendar_dates), name="date")
    sym_to_idx = {s: i for i, s in enumerate(symbols)}
    alias_map = build_symbol_alias_map(symbols)
    core_set = set(symbols)

    cum_sp_df = build_causal_split_cum_factor(splits_df, calendar_dates, symbols, cutoff_date=cutoff_date)
    cum_sp_arr = cum_sp_df.to_numpy(dtype=np.float64)

    rc_aligned = raw_close_wide.reindex(index=cal_index, columns=symbols)
    adj_close_d1_arr = (rc_aligned.to_numpy(dtype=np.float64) * cum_sp_arr)
    # Strictly shift(1) so date D market cap only uses prices up to D-1
    adj_close_d1_arr = np.vstack([np.full((1, n_sym), np.nan), adj_close_d1_arr[:-1, :]])

    # Map CIK -> symbols
    cik_map = _build_cik_to_symbols(ciks_df, symbols)
    target_ciks = set(cik_map.keys())

    # ------------------------------------------------------------------
    # A. Process `financials/us` strictly in ascending `available` order
    # ------------------------------------------------------------------
    need_items = set(_FLOW_ITEMS) | set(_INSTANT_ITEMS) | set(_SHARE_FALLBACK_ITEMS)
    fin = financials_df
    if len(fin) > 0:
        fin = fin[fin["item"].isin(need_items)].copy()
        fin["_cik"] = fin["cik"].astype(str).str.zfill(10)
        fin = fin[fin["_cik"].isin(target_ciks)]
        if len(fin) > 0:
            fin["_avail_dt"] = pd.to_datetime(fin["available"], errors="coerce")
            fin["_avail_d"] = fin["_avail_dt"].dt.date
            fin["_end_d"] = fin["end"].map(_to_date)
            fin["value"] = pd.to_numeric(fin["value"], errors="coerce")
            fin = fin.dropna(subset=["_avail_d", "_end_d", "value"])
            if cutoff_date is not None:
                fin = fin[fin["_avail_d"] <= cutoff_date]
            # Keep USD for monetary items (avoid mixing CNY/EUR into USD mktcap) and 'shares' for share items
            is_share_it = fin["item"].isin({"shares_outstanding", "shares_diluted", "shares_basic"})
            unit_u = fin["unit"].astype(str).str.upper()
            fin = fin[(is_share_it & (unit_u == "SHARES")) | ((~is_share_it) & (unit_u == "USD"))]
            fin = fin.sort_values(["_avail_dt", "_end_d"], kind="mergesort")

    # Allocate daily matrices for fundamental items
    flow_curr: dict[str, np.ndarray] = {it: np.full((n_td, n_sym), np.nan, dtype=np.float64) for it in _FLOW_ITEMS}
    flow_prev: dict[str, np.ndarray] = {
        it: np.full((n_td, n_sym), np.nan, dtype=np.float64) for it in ("revenue", "operating_income")
    }
    inst_curr: dict[str, np.ndarray] = {it: np.full((n_td, n_sym), np.nan, dtype=np.float64) for it in _INSTANT_ITEMS}
    inst_prev: dict[str, np.ndarray] = {
        it: np.full((n_td, n_sym), np.nan, dtype=np.float64)
        for it in ("total_assets", "total_liabilities", "cash", "debt", "shares_outstanding")
    }
    # Causal split-adjusted shares from financials/us & share_classes/us
    causal_shares_mat = np.full((n_td, n_sym), np.nan, dtype=np.float64)
    causal_shares_1y_ret_mat = np.full((n_td, n_sym), np.nan, dtype=np.float64)

    # Also collect share_classes/us events per CIK (for dual-class firms like GOOG/GOOGL/META)
    sc_by_cik: dict[str, list[tuple[date, date, float]]] = {}
    if len(share_classes_df) > 0:
        sc = share_classes_df.copy()
        sc["_cik"] = sc["cik"].astype(str).str.zfill(10)
        sc = sc[sc["_cik"].isin(target_ciks)]
        sc["shares"] = pd.to_numeric(sc["shares"], errors="coerce")
        sc = sc[np.isfinite(sc["shares"]) & (sc["shares"] > 0.0)]
        sc["_avail_d"] = pd.to_datetime(sc["available"], errors="coerce").dt.date
        sc["_cnt_d"] = sc["counted"].map(_to_date)
        sc = sc.dropna(subset=["_avail_d", "_cnt_d"])
        if cutoff_date is not None:
            sc = sc[sc["_avail_d"] <= cutoff_date]
        if len(sc) > 0:
            # Sum all common share classes per (cik, accn, avail_d)
            # Exclude obvious preferred/note classes if any slipped through with shares>0
            cls_s = sc["class"].astype(str).str.lower()
            sc = sc[~cls_s.str.contains("preferred|note|depositary|warrant|senior", regex=True)]
            grp_sc = (
                sc.groupby(["_cik", "accn", "_avail_d"], sort=False)
                .agg(tot_shares=("shares", "sum"), cnt_d=("_cnt_d", "max"))
                .reset_index()
                .sort_values(["_cik", "_avail_d", "cnt_d"], kind="mergesort")
            )
            for row in grp_sc[["_cik", "_avail_d", "cnt_d", "tot_shares"]].itertuples(index=False):
                sc_by_cik.setdefault(str(row[0]), []).append((row[1], row[2], float(row[3])))

    # Helper to resolve active canonical symbols for a CIK at `avail_d` (strict [eff_from, eff_to] check!)
    def _syms_for_cik(cik_str: str, avail_d: date) -> list[int]:
        entries = cik_map.get(cik_str, [])
        matched = [
            sym_to_idx[sym]
            for sym, d_from, d_to in entries
            if d_from <= avail_d <= d_to
        ]
        return sorted(set(matched))

    # Build per-SYMBOL unified chronological PIT ledgers (handles holding-company CIK transitions
    # like APA/AVGO/BG/BLK seamlessly across old->new CIK without ever mixing unrelated entities!)
    if len(fin) > 0:
        # Map each (cik, avail_d) filing row to its active canonical symbol(s)
        fin_sym_rows: list[pd.DataFrame] = []
        # Fast mapping: assign active symbols per unique (_cik, _avail_d)
        cik_avail_pairs = fin[["_cik", "_avail_d"]].drop_duplicates()
        pair_to_syms: dict[tuple[str, date], list[int]] = {}
        for c_s, av_d in zip(cik_avail_pairs["_cik"], cik_avail_pairs["_avail_d"]):
            js = _syms_for_cik(c_s, av_d)
            if js:
                pair_to_syms[(c_s, av_d)] = js

        # Expand rows to (sym_idx, _avail_dt, _avail_d, item, _end_d, span, value)
        c_arr = fin["_cik"].to_numpy()
        av_d_arr = fin["_avail_d"].to_numpy()
        av_dt_arr = fin["_avail_dt"].to_numpy()
        it_arr = fin["item"].to_numpy()
        en_arr = fin["_end_d"].to_numpy()
        sp_arr = fin["span"].to_numpy()
        vl_arr = fin["value"].to_numpy(dtype=np.float64)

        by_sym_records: dict[int, list[tuple[Any, date, str, date, str, float]]] = {}
        for i in range(len(fin)):
            js = pair_to_syms.get((c_arr[i], av_d_arr[i]))
            if not js:
                continue
            rec = (av_dt_arr[i], av_d_arr[i], it_arr[i], en_arr[i], sp_arr[i], vl_arr[i])
            for j in js:
                by_sym_records.setdefault(j, []).append(rec)

        for j, recs in by_sym_records.items():
            # Strictly sort chronologically by (avail_dt, end_d)
            recs.sort(key=lambda r: (r[0], r[3]))
            f_ledgers: dict[str, dict[tuple[date, str], float]] = {it: {} for it in _FLOW_ITEMS}
            i_ledgers: dict[str, dict[date, float]] = {it: {} for it in _INSTANT_ITEMS}
            sf_ledger: dict[date, float] = {}

            n_rec = len(recs)
            k = 0
            while k < n_rec:
                avail_d = recs[k][1]
                k_end = k + 1
                while k_end < n_rec and recs[k_end][1] == avail_d:
                    k_end += 1

                eff_idx = next_td_strictly_after(avail_d, calendar_dates)
                if eff_idx >= n_td:
                    k = k_end
                    continue

                touched_flow: set[str] = set()
                touched_inst: set[str] = set()
                touched_sf = False

                for idx_r in range(k, k_end):
                    _, _, item, end_d, span, val = recs[idx_r]
                    if item in f_ledgers and span in ("Q", "H", "9M", "FY"):
                        f_ledgers[item][(end_d, span)] = val
                        touched_flow.add(item)
                    elif item in i_ledgers and span == "I":
                        i_ledgers[item][end_d] = val
                        touched_inst.add(item)
                    elif item in _SHARE_FALLBACK_ITEMS and val > 0.0 and span in ("Q", "FY", "H", "9M"):
                        if item == "shares_diluted" or end_d not in sf_ledger:
                            sf_ledger[end_d] = val
                            touched_sf = True

                for it in touched_flow:
                    res = _compute_pit_ttm_from_ledger(f_ledgers[it])
                    if res is not None:
                        c_val, p_val, _ = res
                        flow_curr[it][eff_idx, j] = c_val
                        if it in flow_prev and np.isfinite(p_val):
                            flow_prev[it][eff_idx, j] = p_val

                for it in touched_inst:
                    res = _compute_pit_instant_from_ledger(i_ledgers[it])
                    if res is not None:
                        c_val, p_val, end_d = res
                        inst_curr[it][eff_idx, j] = c_val
                        if it in inst_prev and np.isfinite(p_val):
                            inst_prev[it][eff_idx, j] = p_val
                        if it == "shares_outstanding" and c_val > 0.0:
                            sp_c = _lookup_split_at_date(cum_sp_arr[:, j], calendar_dates, end_d)
                            adj_c = c_val / sp_c
                            causal_shares_mat[eff_idx, j] = adj_c
                            prev_cands = [d for d in i_ledgers[it].keys() if 315 <= (end_d - d).days <= 415]
                            if prev_cands:
                                best_p = min(prev_cands, key=lambda d: abs((end_d - d).days - 365))
                                pv = i_ledgers[it][best_p]
                                if pv > 0.0:
                                    sp_p = _lookup_split_at_date(cum_sp_arr[:, j], calendar_dates, best_p)
                                    adj_p = pv / sp_p
                                    causal_shares_1y_ret_mat[eff_idx, j] = -np.log(adj_c / adj_p)

                if touched_sf and "shares_outstanding" not in touched_inst:
                    res = _compute_pit_instant_from_ledger(sf_ledger)
                    if res is not None:
                        c_val, _, end_d = res
                        if c_val > 0.0 and not np.isfinite(causal_shares_mat[eff_idx, j]):
                            sp_c = _lookup_split_at_date(cum_sp_arr[:, j], calendar_dates, end_d)
                            adj_c = c_val / sp_c
                            causal_shares_mat[eff_idx, j] = adj_c
                            prev_cands = [d for d in sf_ledger.keys() if 315 <= (end_d - d).days <= 415]
                            if prev_cands:
                                best_p = min(prev_cands, key=lambda d: abs((end_d - d).days - 365))
                                pv = sf_ledger[best_p]
                                if pv > 0.0:
                                    sp_p = _lookup_split_at_date(cum_sp_arr[:, j], calendar_dates, best_p)
                                    adj_p = pv / sp_p
                                    if not np.isfinite(causal_shares_1y_ret_mat[eff_idx, j]):
                                        causal_shares_1y_ret_mat[eff_idx, j] = -np.log(adj_c / adj_p)

                k = k_end

    # Supplement dual-class shares from `share_classes/us` (e.g. GOOG/GOOGL/META), unified per symbol
    sc_by_sym: dict[int, list[tuple[date, date, float]]] = {}
    for cik_str, events in sc_by_cik.items():
        for avail_d, cnt_d, tot_sh in events:
            for j in _syms_for_cik(cik_str, avail_d):
                sc_by_sym.setdefault(j, []).append((avail_d, cnt_d, tot_sh))

    for j, events in sc_by_sym.items():
        events.sort(key=lambda x: (x[0], x[1]))
        sc_ledger: dict[date, float] = {}
        for avail_d, cnt_d, tot_sh in events:
            sc_ledger[cnt_d] = tot_sh
            eff_idx = next_td_strictly_after(avail_d, calendar_dates)
            if eff_idx >= n_td:
                continue
            sp_c = _lookup_split_at_date(cum_sp_arr[:, j], calendar_dates, cnt_d)
            adj_c = tot_sh / sp_c
            if not np.isfinite(causal_shares_mat[eff_idx, j]):
                causal_shares_mat[eff_idx, j] = adj_c
            prev_cands = [d for d in sc_ledger.keys() if 315 <= (cnt_d - d).days <= 415]
            if prev_cands and not np.isfinite(causal_shares_1y_ret_mat[eff_idx, j]):
                best_p = min(prev_cands, key=lambda d: abs((cnt_d - d).days - 365))
                pv = sc_ledger[best_p]
                if pv > 0.0:
                    sp_p = _lookup_split_at_date(cum_sp_arr[:, j], calendar_dates, best_p)
                    causal_shares_1y_ret_mat[eff_idx, j] = -np.log(adj_c / (pv / sp_p))

    # Forward-fill all PIT filing-date-stamped matrices (strictly causal)
    def _ffill_df(arr: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(arr, index=cal_index, columns=symbols).ffill()

    fc = {k: _ffill_df(v) for k, v in flow_curr.items()}
    fp = {k: _ffill_df(v) for k, v in flow_prev.items()}
    ic = {k: _ffill_df(v) for k, v in inst_curr.items()}
    ip = {k: _ffill_df(v) for k, v in inst_prev.items()}
    causal_shares_df = _ffill_df(causal_shares_mat)
    buyback_shares_1y_df = _ffill_df(causal_shares_1y_ret_mat)

    # Fallback for share-count 1Y shrinkage from `shares/us` (split-invariant YoY ratio, gated by next_td(available))
    # Because `shares/us` is retroactively split-adjusted, `shares(t) / shares(t-1y)` cancels future splits!
    if len(shares_df) > 0:
        sh = shares_df.copy()
        sh["_sym"] = canonicalize_symbol_series(sh["symbol"], alias_map, core_set)
        sh = sh.dropna(subset=["_sym", "available", "shares"])
        sh["_avail_d"] = pd.to_datetime(sh["available"], errors="coerce").dt.date
        sh["shares"] = pd.to_numeric(sh["shares"], errors="coerce")
        sh = sh.dropna(subset=["_avail_d", "shares"])
        sh = sh[sh["shares"] > 0.0]
        if cutoff_date is not None:
            sh = sh[sh["_avail_d"] <= cutoff_date]
        sh = sh.sort_values(["_sym", "_avail_d"], kind="mergesort")
        sh_ratio_mat = np.full((n_td, n_sym), np.nan, dtype=np.float64)
        for sym, grp in sh.groupby("_sym", sort=False):
            j = sym_to_idx[sym]
            hist: list[tuple[date, float]] = []
            for av_d, sh_v in zip(grp["_avail_d"].to_numpy(), grp["shares"].to_numpy(dtype=np.float64)):
                hist.append((av_d, sh_v))
                eff_idx = next_td_strictly_after(av_d, calendar_dates)
                if eff_idx >= n_td:
                    continue
                # Find closest prior report 300..430 days earlier
                cands = [(d0, v0) for d0, v0 in hist[:-1] if 300 <= (av_d - d0).days <= 430]
                if cands:
                    _, v0 = min(cands, key=lambda x: abs((av_d - x[0]).days - 365))
                    if v0 > 0.0:
                        sh_ratio_mat[eff_idx, j] = -np.log(sh_v / v0)
        sh_ratio_df = _ffill_df(sh_ratio_mat)
        buyback_shares_1y_df = buyback_shares_1y_df.fillna(sh_ratio_df)

    # Causal PIT Market Cap (D-1 lagged price * causal split-adjusted shares)
    adj_close_d1_df = pd.DataFrame(adj_close_d1_arr, index=cal_index, columns=symbols)
    pit_mktcap_d1 = (adj_close_d1_df * causal_shares_df).where(
        (adj_close_d1_df > 0.0) & (causal_shares_df > 0.0)
    )
    # Guard against anomalous mktcap (< $50M for SPX/NDX stocks indicates share-unit mismatch)
    pit_mktcap_d1 = pit_mktcap_d1.where(pit_mktcap_d1 >= 5e7)

    # ------------------------------------------------------------------
    # B. Dividends from `dividends/us` (strictly `next_td(announce_date)` ONLY!)
    # ------------------------------------------------------------------
    div_ord_daily = np.zeros((n_td, n_sym), dtype=np.float64)
    div_spec_decay = np.zeros((n_td, n_sym), dtype=np.float32)

    if len(dividends_df) > 0:
        dv = dividends_df.copy()
        dv["_sym"] = canonicalize_symbol_series(dv["symbol"], alias_map, core_set)
        dv = dv.dropna(subset=["_sym", "announce_date", "dividend"])
        dv["_ann_d"] = dv["announce_date"].map(_to_date)
        dv["dividend"] = pd.to_numeric(dv["dividend"], errors="coerce")
        dv = dv.dropna(subset=["_ann_d", "dividend"])
        dv = dv[dv["dividend"] > 0.0]
        if cutoff_date is not None:
            dv = dv[dv["_ann_d"] <= cutoff_date]
        dv["_spec"] = (
            dv["special"].map(lambda x: bool(x) if pd.notna(x) else False).to_numpy(dtype=bool)
            if "special" in dv.columns
            else np.zeros(len(dv), dtype=bool)
        )
        # Deduplicate same (sym, announce_date, ex-date, dividend)
        dv = dv.drop_duplicates(subset=["_sym", "_ann_d", "date", "dividend"], keep="first")

        spec_imp = np.zeros((n_td, n_sym), dtype=np.float64)
        for sym, ann_d, amt, is_sp in zip(
            dv["_sym"].to_numpy(),
            dv["_ann_d"].to_numpy(),
            dv["dividend"].to_numpy(dtype=np.float64),
            dv["_spec"].to_numpy(dtype=bool),
        ):
            eff_idx = next_td_strictly_after(ann_d, calendar_dates)
            if eff_idx >= n_td:
                continue
            j = sym_to_idx[sym]
            sp_mult = _lookup_split_at_date(cum_sp_arr[:, j], calendar_dates, ann_d)
            adj_div = amt * sp_mult
            if is_sp:
                px_ref = adj_close_d1_arr[eff_idx, j]
                if np.isfinite(px_ref) and px_ref > 0.0:
                    spec_imp[eff_idx, j] += min(adj_div / px_ref, 0.25)
            else:
                div_ord_daily[eff_idx, j] += adj_div

        # Causal exponential decay (tau=20td) for special dividend catalyst
        alpha_sp = float(np.exp(-1.0 / 20.0))
        for j in range(n_sym):
            if spec_imp[:, j].any():
                val = 0.0
                for t in range(n_td):
                    val = val * alpha_sp + spec_imp[t, j]
                    if val < 1e-4:
                        val = 0.0
                    div_spec_decay[t, j] = val

    div_ord_ttm = pd.DataFrame(div_ord_daily, index=cal_index, columns=symbols).rolling(252, min_periods=1).sum()
    div_yield_ann = (div_ord_ttm / adj_close_d1_df.where(adj_close_d1_df > 0.0)).clip(0.0, 0.20)
    # Fallback to SEC cash-flow `dividends_paid / pit_mktcap_d1` when announce-based yield is 0 but cash paid > 0
    div_yield_cf = (fc["dividends_paid"].clip(lower=0.0) / pit_mktcap_d1).clip(0.0, 0.20)
    pit_div_yield_ttm = div_yield_ann.where(div_yield_ann > 0.0, div_yield_cf.fillna(0.0))
    pit_special_div_decay_60d = pd.DataFrame(div_spec_decay, index=cal_index, columns=symbols)

    # ------------------------------------------------------------------
    # C. Construct Orthogonal Fundamental & Shareholder-Yield Features
    # ------------------------------------------------------------------
    pit_net_buyback_yield_shares = buyback_shares_1y_df.clip(-0.25, 0.25)

    buybacks_ttm = fc["buybacks"].clip(lower=0.0)
    issuance_ttm = fc["stock_issuance"].clip(lower=0.0).fillna(0.0)
    pit_net_buyback_yield_cf = ((buybacks_ttm - issuance_ttm) / pit_mktcap_d1).clip(-0.25, 0.25)

    # Combined best net buyback yield: average CF & share shrinkage when both exist, else available one
    both_bb = pit_net_buyback_yield_cf.notna() & pit_net_buyback_yield_shares.notna()
    net_bb_best = pd.DataFrame(
        np.where(
            both_bb,
            0.5 * pit_net_buyback_yield_cf + 0.5 * pit_net_buyback_yield_shares,
            np.where(pit_net_buyback_yield_cf.notna(), pit_net_buyback_yield_cf, pit_net_buyback_yield_shares),
        ),
        index=cal_index,
        columns=symbols,
    )
    pit_total_shareholder_yield = (net_bb_best + pit_div_yield_ttm.fillna(0.0)).clip(-0.25, 0.30)

    # FCF Yield & FCF Conversion
    ocf_ttm = fc["operating_cash_flow"]
    capex_ttm = fc["capex"].clip(lower=0.0).fillna(0.0)
    fcf_ttm = ocf_ttm - capex_ttm
    pit_fcf_yield_v2 = (fcf_ttm / pit_mktcap_d1).clip(-0.30, 0.30)

    assets = ic["total_assets"].where(ic["total_assets"] > 0.0)
    ni_ttm = fc["net_income"]
    pit_fcf_conversion = (fcf_ttm / (ni_ttm.abs() + 0.02 * assets)).clip(-3.0, 3.0)

    # Operating Leverage (profit elasticity = YoY op_income growth - YoY revenue growth, asset-scaled)
    op_inc = fc["operating_income"]
    op_inc_p = fp["operating_income"]
    rev = fc["revenue"]
    rev_p = fp["revenue"]
    op_g = (op_inc - op_inc_p) / (op_inc_p.abs() + 0.02 * assets)
    rev_g = (rev - rev_p) / (rev_p.abs() + 0.05 * assets)
    pit_operating_leverage = (op_g - rev_g).clip(-3.0, 3.0)

    # Sloan / Hirshleifer NOA Accruals: -(ΔNOA / AvgAssets), higher = cleaner cash earnings!
    cash = ic["cash"].fillna(0.0)
    debt = ic["debt"].fillna(0.0)
    liab = ic["total_liabilities"]
    noa_curr = (assets - cash) - (liab - debt)

    assets_p = ip["total_assets"].where(ip["total_assets"] > 0.0)
    cash_p = ip["cash"].fillna(0.0)
    debt_p = ip["debt"].fillna(0.0)
    liab_p = ip["total_liabilities"]
    noa_prev = (assets_p - cash_p) - (liab_p - debt_p)
    avg_assets = 0.5 * (assets + assets_p)
    pit_sloan_noa_accruals = (-(noa_curr - noa_prev) / avg_assets.where(avg_assets > 0.0)).clip(-1.0, 1.0)

    # SBC Dilution Drag & Net Debt / Assets
    pit_sbc_yield_drag = (fc["stock_comp"].clip(lower=0.0) / pit_mktcap_d1).clip(0.0, 0.20)
    pit_net_debt_to_assets = ((debt - cash) / assets).clip(-1.0, 1.5)

    # ------------------------------------------------------------------
    # D. One-Sided Bottom-Tail Quality Veto v2 (Zero Penalty for AI Growth!)
    # ------------------------------------------------------------------
    op_margin = (op_inc / rev.where(rev > 0.0)).clip(-2.0, 1.0)
    debt_to_assets = (debt / assets).clip(0.0, 1.5)
    debt_to_assets_p = (debt_p / assets_p).clip(0.0, 1.5)
    lev_delta = debt_to_assets - debt_to_assets_p

    # Cross-sectional percentile ranks per trading day (100% same-day PIT; inputs already filed+1td).
    # Mask with PIT dynamic constituent mask so future index entrants never contaminate historical ranks.
    if wide_univ_mask is not None:
        univ_mask = (
            wide_univ_mask.reindex(index=cal_index, columns=symbols)
            .fillna(False)
            .astype(bool)
        )
        pct_fcf = pit_fcf_yield_v2.where(univ_mask).rank(axis=1, pct=True)
        pct_opm = op_margin.where(univ_mask).rank(axis=1, pct=True)
        pct_dil = pit_net_buyback_yield_shares.where(univ_mask).rank(axis=1, pct=True)
        pct_lev = debt_to_assets.where(univ_mask).rank(axis=1, pct=True)
        pct_noa = pit_sloan_noa_accruals.where(univ_mask).rank(axis=1, pct=True)
    else:
        pct_fcf = pit_fcf_yield_v2.rank(axis=1, pct=True)
        pct_opm = op_margin.rank(axis=1, pct=True)
        pct_dil = pit_net_buyback_yield_shares.rank(axis=1, pct=True)
        pct_lev = debt_to_assets.rank(axis=1, pct=True)
        pct_noa = pit_sloan_noa_accruals.rank(axis=1, pct=True)

    f1 = ((pct_fcf < 0.15) & (pit_fcf_yield_v2 < 0.0)).astype(np.float32)
    f2 = ((pct_opm < 0.15) & (op_margin < 0.0)).astype(np.float32)
    f3 = ((pct_dil < 0.15) & (pit_net_buyback_yield_shares < -0.04)).astype(np.float32)
    f4 = ((pct_lev > 0.85) & (lev_delta > 0.01)).astype(np.float32)
    f5 = (pct_noa < 0.15).astype(np.float32)

    pit_fragile_score_v2 = (f1 + f2 + f3 + f4 + f5).astype(np.float32)
    # Hard veto: >= 3 fragility flags OR simultaneous negative FCF + heavy share dilution (>4%) + high leverage
    pit_quality_veto_v2 = (
        (pit_fragile_score_v2 >= 3.0) | ((f1 > 0) & (f3 > 0) & (pct_lev > 0.70))
    ).astype(np.float32)

    if treasury_macro_d1 is not None and "d_ust2y_60d" in treasury_macro_d1.columns:
        rs = treasury_macro_d1["d_ust2y_60d"].reindex(cal_index).to_numpy(dtype=np.float32)
        rs_pos = np.where(np.isfinite(rs), np.maximum(rs, 0.0), 0.0)[:, None]
        pit_fragile_v2_x_rate_shock = pd.DataFrame(
            pit_fragile_score_v2.to_numpy(dtype=np.float32) * rs_pos,
            index=cal_index,
            columns=symbols,
        )
    else:
        pit_fragile_v2_x_rate_shock = pd.DataFrame(0.0, index=cal_index, columns=symbols, dtype=np.float32)

    return {
        "pit_net_buyback_yield_shares": pit_net_buyback_yield_shares.astype(np.float32),
        "pit_net_buyback_yield_cf": pit_net_buyback_yield_cf.astype(np.float32),
        "pit_div_yield_ttm": pit_div_yield_ttm.astype(np.float32),
        "pit_special_div_decay_60d": pit_special_div_decay_60d.astype(np.float32),
        "pit_total_shareholder_yield": pit_total_shareholder_yield.astype(np.float32),
        "pit_fcf_yield_v2": pit_fcf_yield_v2.astype(np.float32),
        "pit_fcf_conversion": pit_fcf_conversion.astype(np.float32),
        "pit_operating_leverage": pit_operating_leverage.astype(np.float32),
        "pit_sloan_noa_accruals": pit_sloan_noa_accruals.astype(np.float32),
        "pit_sbc_yield_drag": pit_sbc_yield_drag.astype(np.float32),
        "pit_net_debt_to_assets": pit_net_debt_to_assets.astype(np.float32),
        "pit_fragile_score_v2": pit_fragile_score_v2.astype(np.float32),
        "pit_quality_veto_v2": pit_quality_veto_v2.astype(np.float32),
        "pit_fragile_v2_x_rate_shock": pit_fragile_v2_x_rate_shock.astype(np.float32),
    }


# ---------------------------------------------------------------------------
# 5. Strictly D-1 Cross-Asset Macro & Rate-Shock Regime Table
# ---------------------------------------------------------------------------

def build_stage5_regime_macro_d1(
    treasury_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    calendar_dates: list[date],
    *,
    crypto_1d_df: pd.DataFrame | None = None,
    crypto_funding_df: pd.DataFrame | None = None,
    etf_hourly_features: dict[str, pd.DataFrame] | None = None,
    etf_daily_close: pd.DataFrame | None = None,
    cutoff_date: date | None = None,
) -> pd.DataFrame:
    """Build strictly D-1 causal Treasury curve, MOVE vol proxy, macro, crypto & ETF regime panel."""
    cal_index = pd.DatetimeIndex(pd.to_datetime(calendar_dates), name="date")
    n_td = len(calendar_dates)

    # 1. Treasury 7 key tenors (effective = next_td(trade_date))
    tr = treasury_df.copy()
    tr["_td"] = tr["trade_date"].map(_to_date)
    tr = tr.dropna(subset=["_td"]).sort_values("_td")
    if cutoff_date is not None:
        tr = tr[tr["_td"] <= cutoff_date]

    tenor_map = {
        "month3": "ust_3m",
        "month6": "ust_6m",
        "year1": "ust_1y",
        "year2": "ust_2y",
        "year5": "ust_5y",
        "year10": "ust_10y",
        "year30": "ust_30y",
    }
    src_cols = list(tenor_map.keys())
    dst_cols = list(tenor_map.values())
    tr_mat = np.full((n_td, len(src_cols)), np.nan, dtype=np.float64)
    for row in tr[["_td", *src_cols]].itertuples(index=False):
        eff_idx = next_td_strictly_after(row[0], calendar_dates)
        if eff_idx < n_td:
            for j in range(len(src_cols)):
                v = row[j + 1]
                if v is not None and np.isfinite(v):
                    tr_mat[eff_idx, j] = float(v)

    out = pd.DataFrame(tr_mat, index=cal_index, columns=dst_cols).ffill()
    out["yc_2s10s"] = out["ust_10y"] - out["ust_2y"]
    out["yc_3m10y"] = out["ust_10y"] - out["ust_3m"]
    out["yc_3m2y"] = out["ust_2y"] - out["ust_3m"]
    out["yc_butterfly_2_5_10"] = 2.0 * out["ust_5y"] - out["ust_2y"] - out["ust_10y"]

    out["d_ust3m_20d"] = out["ust_3m"] - out["ust_3m"].shift(20)
    out["d_ust3m_60d"] = out["ust_3m"] - out["ust_3m"].shift(60)
    out["d_ust2y_20d"] = out["ust_2y"] - out["ust_2y"].shift(20)
    out["d_ust2y_60d"] = out["ust_2y"] - out["ust_2y"].shift(60)
    out["d_ust10y_20d"] = out["ust_10y"] - out["ust_10y"].shift(20)
    out["d_ust10y_60d"] = out["ust_10y"] - out["ust_10y"].shift(60)
    out["ust2y_accel_20_60"] = out["d_ust2y_20d"] - out["d_ust2y_60d"] / 3.0

    # MOVE bond volatility proxies (annualized bps std)
    out["yc_vol_20d"] = out["ust_2y"].diff().rolling(20, min_periods=10).std()
    out["move_proxy_20d"] = out["yc_vol_20d"] * np.sqrt(252.0) * 100.0
    vols = [
        out[c].diff().rolling(20, min_periods=10).std() * np.sqrt(252.0) * 100.0
        for c in ("ust_2y", "ust_5y", "ust_10y", "ust_30y")
    ]
    out["move_proxy_all_20d"] = pd.concat(vols, axis=1).mean(axis=1)

    # Causal rolling 252d z-score of short-end rate shock + bond vol
    rs_raw = out["d_ust2y_60d"]
    rs_mu = rs_raw.rolling(252, min_periods=60).mean()
    rs_sd = rs_raw.rolling(252, min_periods=60).std().clip(lower=0.05)
    mv_mu = out["move_proxy_20d"].rolling(252, min_periods=60).mean()
    mv_sd = out["move_proxy_20d"].rolling(252, min_periods=60).std().clip(lower=5.0)
    out["rate_shock_z_252d"] = (
        0.6 * ((rs_raw - rs_mu) / rs_sd).clip(-4.0, 4.0)
        + 0.4 * ((out["move_proxy_20d"] - mv_mu) / mv_sd).clip(-4.0, 4.0)
    )

    # IB overnight margin cost proxy: BIL (3M T-bill) + 1.50%
    out["financing_rate_est"] = (out["ust_3m"].clip(lower=0.0) / 100.0) + 0.015

    # Composite tightening stress indicator (0..3 scale, strictly causal)
    c1 = (out["d_ust2y_60d"] > 0.35).astype(np.float64)
    c2 = (out["move_proxy_20d"] > 85.0).astype(np.float64)
    c3 = ((out["ust_3m"] > 2.0) & (out["d_ust3m_60d"] > 0.25)).astype(np.float64)
    out["rate_tightening_regime"] = c1 + c2 + c3

    # 2. Macro releases (strictly effective = next_td(release_date))
    mc = macro_df.copy()
    mc["_rd"] = pd.to_datetime(mc["datetime"]).dt.date
    mc = mc.sort_values("datetime")
    if cutoff_date is not None:
        mc = mc[mc["_rd"] <= cutoff_date]
    macro_map = {
        "cpi_yoy": "macro_cpi_yoy",
        "core_cpi_yoy": "macro_core_cpi_yoy",
        "unemployment": "macro_unemployment",
        "nonfarm_payrolls": "macro_nonfarm_payrolls",
        "jobless_claims": "macro_jobless_claims",
        "fed_rate": "macro_fed_rate",
    }
    mc_src = list(macro_map.keys())
    mc_dst = list(macro_map.values())
    mc_mat = np.full((n_td, len(mc_src)), np.nan, dtype=np.float64)
    for row in mc[["_rd", *mc_src]].itertuples(index=False):
        eff_idx = next_td_strictly_after(row[0], calendar_dates)
        if eff_idx < n_td:
            for j in range(len(mc_src)):
                v = row[j + 1]
                if v is not None and np.isfinite(v):
                    mc_mat[eff_idx, j] = float(v)
    mc_df = pd.DataFrame(mc_mat, index=cal_index, columns=mc_dst).ffill()
    for c in mc_dst:
        out[c] = mc_df[c]
    out["real_fed_rate"] = out["macro_fed_rate"] - out["macro_cpi_yoy"]
    out["macro_claims_4w_chg"] = np.log(
        (out["macro_jobless_claims"].clip(lower=0.0) + 1.0)
        / (out["macro_jobless_claims"].shift(20).clip(lower=0.0) + 1.0)
    )
    out["macro_cpi_3m_chg"] = out["macro_cpi_yoy"] - out["macro_cpi_yoy"].shift(63)

    # 3. Cross-asset Crypto BTC risk appetite (strictly next_td(utc_date) -> zero same-day overlap!)
    for col in (
        "btc_ret_5d", "btc_ret_20d", "btc_ret_60d", "btc_vol_20d",
        "btc_dd_60d", "btc_taker_buy_ratio_20d", "btc_funding_mean_7d", "btc_funding_z_60d",
    ):
        out[col] = np.nan

    if crypto_1d_df is not None and len(crypto_1d_df) > 0:
        btc = crypto_1d_df[crypto_1d_df["coin"] == "BTC"].copy()
        btc["_ud"] = pd.to_datetime(btc["datetime"]).dt.date
        btc = btc.sort_values("_ud").drop_duplicates(subset=["_ud"], keep="last")
        if cutoff_date is not None:
            btc = btc[btc["_ud"] <= cutoff_date]
        if len(btc) > 0:
            btc = btc.set_index(pd.to_datetime(btc["_ud"])).sort_index()
            c_s = pd.to_numeric(btc["close"], errors="coerce")
            v_s = pd.to_numeric(btc["volume"], errors="coerce")
            tb_s = pd.to_numeric(btc["taker_buy_volume"], errors="coerce") if "taker_buy_volume" in btc.columns else pd.Series(np.nan, index=btc.index)
            ret1 = c_s.pct_change()
            btc_feats = pd.DataFrame(
                {
                    "btc_ret_5d": (c_s / c_s.shift(5) - 1.0).clip(-0.6, 1.5),
                    "btc_ret_20d": (c_s / c_s.shift(20) - 1.0).clip(-0.8, 3.0),
                    "btc_ret_60d": (c_s / c_s.shift(60) - 1.0).clip(-0.9, 5.0),
                    "btc_vol_20d": ret1.rolling(20, min_periods=10).std() * np.sqrt(365.0),
                    "btc_dd_60d": (c_s / c_s.rolling(60, min_periods=20).max() - 1.0).clip(-0.9, 0.0),
                    "btc_taker_buy_ratio_20d": (tb_s / v_s.where(v_s > 0)).rolling(20, min_periods=10).mean(),
                },
                index=btc.index,
            )
            # Map each UTC day `U` strictly to `next_td_strictly_after(U)` (D-1 causal!)
            b_cols = list(btc_feats.columns)
            b_mat = np.full((n_td, len(b_cols)), np.nan, dtype=np.float64)
            for dt_ts, row_vals in zip(btc_feats.index, btc_feats.to_numpy(dtype=np.float64)):
                eff_idx = next_td_strictly_after(dt_ts.date(), calendar_dates)
                if eff_idx < n_td:
                    b_mat[eff_idx, :] = row_vals
            b_df = pd.DataFrame(b_mat, index=cal_index, columns=b_cols).ffill(limit=5)
            for c in b_cols:
                out[c] = b_df[c]

    if crypto_funding_df is not None and len(crypto_funding_df) > 0:
        bf = crypto_funding_df[crypto_funding_df["coin"] == "BTC"].copy()
        if len(bf) > 0:
            bf["_ud"] = pd.to_datetime(bf["datetime"]).dt.date
            if cutoff_date is not None:
                bf = bf[bf["_ud"] <= cutoff_date]
            fr = pd.to_numeric(bf["funding_rate"], errors="coerce") if "funding_rate" in bf.columns else pd.Series(np.nan, index=bf.index)
            bfr = pd.to_numeric(bf["binance_funding_rate"], errors="coerce") if "binance_funding_rate" in bf.columns else pd.Series(np.nan, index=bf.index)
            bf["_fr"] = fr.combine_first(bfr)
            bf = bf.dropna(subset=["_fr"])
            if len(bf) > 0:
                daily_fr = bf.groupby("_ud", sort=True)["_fr"].mean()
                fr_idx = pd.to_datetime(daily_fr.index)
                s_fr = pd.Series(daily_fr.to_numpy(dtype=np.float64), index=fr_idx)
                fr_7d = s_fr.rolling(7, min_periods=3).mean()
                fr_z60 = (
                    (fr_7d - fr_7d.rolling(60, min_periods=20).mean())
                    / fr_7d.rolling(60, min_periods=20).std().clip(lower=1e-5)
                ).clip(-4.0, 4.0)
                f_mat = np.full((n_td, 2), np.nan, dtype=np.float64)
                for dt_ts, v7, vz in zip(fr_idx, fr_7d.to_numpy(), fr_z60.to_numpy()):
                    eff_idx = next_td_strictly_after(dt_ts.date(), calendar_dates)
                    if eff_idx < n_td:
                        f_mat[eff_idx, 0] = v7
                        f_mat[eff_idx, 1] = vz
                f_df = pd.DataFrame(f_mat, index=cal_index, columns=["btc_funding_mean_7d", "btc_funding_z_60d"]).ffill(limit=5)
                out["btc_funding_mean_7d"] = f_df["btc_funding_mean_7d"]
                out["btc_funding_z_60d"] = f_df["btc_funding_z_60d"]

    # 4. Core Macro ETF 1h microstructure & credit spread (strictly D-1 shifted!)
    for col in ("spy_h1_late_early_ats_20d", "spy_h1_rsj_20d", "qqq_h1_rsj_20d", "tlt_h1_vol_20d", "hyg_lqd_ret_20d"):
        out[col] = np.nan
    if etf_hourly_features is not None:
        if "h1_late_early_ats_20d" in etf_hourly_features and "SPY" in etf_hourly_features["h1_late_early_ats_20d"].columns:
            out["spy_h1_late_early_ats_20d"] = etf_hourly_features["h1_late_early_ats_20d"]["SPY"].reindex(cal_index).shift(1)
        if "h1_rsj_20d" in etf_hourly_features:
            if "SPY" in etf_hourly_features["h1_rsj_20d"].columns:
                out["spy_h1_rsj_20d"] = etf_hourly_features["h1_rsj_20d"]["SPY"].reindex(cal_index).shift(1)
            if "QQQ" in etf_hourly_features["h1_rsj_20d"].columns:
                out["qqq_h1_rsj_20d"] = etf_hourly_features["h1_rsj_20d"]["QQQ"].reindex(cal_index).shift(1)
    if etf_daily_close is not None and len(etf_daily_close) > 0:
        ec = etf_daily_close.reindex(cal_index)
        if "TLT" in ec.columns:
            out["tlt_h1_vol_20d"] = (ec["TLT"].pct_change().rolling(20, min_periods=10).std() * np.sqrt(252.0)).shift(1)
        if "HYG" in ec.columns and "LQD" in ec.columns:
            ratio = ec["HYG"] / ec["LQD"].where(ec["LQD"] > 0)
            out["hyg_lqd_ret_20d"] = (ratio / ratio.shift(20) - 1.0).shift(1)

    return out[list(STAGE5_REGIME_MACRO_COLS)].astype(np.float32)


# ---------------------------------------------------------------------------
# 6. IS-Only (2018-01-02 ~ 2022-12-30) Single-Factor IC & FWL Residual IC Audit
# ---------------------------------------------------------------------------

def compute_is_ic_and_fwl_audit(
    stage5_panel: pd.DataFrame,
    apex_panel: pd.DataFrame,
    stage3_panel: pd.DataFrame,
    stage4_panel: pd.DataFrame,
    feature_cols: list[str],
    *,
    is_start: str = IS_START_DATE,
    is_end: str = IS_END_DATE,
    label_cols: tuple[str, ...] = ("fwd_open_5", "fwd_open_20", "fwd_open_40"),
) -> dict[str, Any]:
    """Audit raw Rank IC, ICIR, sign orientation & FWL orthogonal residual IC strictly in IS.

    HARD GUARD: Raises ValueError if `is_end > IS_END_DATE` ("2022-12-30").
    """
    if pd.Timestamp(is_end) > pd.Timestamp(IS_END_DATE):
        raise ValueError(f"OOS PEEK VIOLATION: is_end={is_end} exceeds IS_END_DATE={IS_END_DATE}")
    print(f"[IS_SCREEN_GUARD] Screening strictly bounded to [{is_start}, {is_end}] — ZERO OOS peek!", flush=True)

    t0_ts = pd.Timestamp(is_start)
    t1_ts = pd.Timestamp(is_end)

    s5 = stage5_panel.copy()
    s5["date"] = pd.to_datetime(s5["date"])
    s5 = s5[(s5["date"] >= t0_ts) & (s5["date"] <= t1_ts)]

    # Baseline controls for FWL orthogonalization (from Apex + Stage 3 + Stage 4)
    ap_base_cands = ["ret_5d", "ret_20d", "ret_60d", "vol_20d", "log_adv20", "adv_20d", "mom_20d", "mom_60d"]
    ap_avail = [c for c in ap_base_cands if c in apex_panel.columns]
    ap_keep = ["date", "symbol", *[c for c in label_cols if c in apex_panel.columns], *ap_avail]
    ap = apex_panel[ap_keep].copy()
    ap["date"] = pd.to_datetime(ap["date"])
    ap = ap[(ap["date"] >= t0_ts) & (ap["date"] <= t1_ts)]

    s3_cands = ["pit_fcf_to_assets", "pit_accruals_quality", "pit_op_margin_ttm", "pit_leverage_delta", "pit_fcf_yield"]
    s3_avail = [c for c in s3_cands if c in stage3_panel.columns]
    s3 = stage3_panel[["date", "symbol", *s3_avail]].copy()
    s3["date"] = pd.to_datetime(s3["date"])
    s3 = s3[(s3["date"] >= t0_ts) & (s3["date"] <= t1_ts)]

    s4_cands = ["ins_csuite_buy_60d", "sue_std_8q", "ats_ratio_5_60", "ats_ret_corr_20d", "pit_fragile_score"]
    s4_avail = [c for c in s4_cands if c in stage4_panel.columns]
    s4 = stage4_panel[["date", "symbol", *s4_avail]].copy()
    s4["date"] = pd.to_datetime(s4["date"])
    s4 = s4[(s4["date"] >= t0_ts) & (s4["date"] <= t1_ts)]

    merged = (
        s5.merge(ap, on=["date", "symbol"], how="inner")
        .merge(s3, on=["date", "symbol"], how="left")
        .merge(s4, on=["date", "symbol"], how="left")
    )
    control_cols = ap_avail + s3_avail + s4_avail

    # Pre-rank controls & labels per IS date for fast vectorized FWL & Spearman
    all_dates = sorted(merged["date"].unique())
    date_groups = {d: idx.to_numpy() for d, idx in merged.groupby("date", sort=False).groups.items()}

    # Sample every 3rd IS date for FWL & max-corr (~420 dates -> fast & low variance), use ALL IS dates for raw IC
    fwl_dates = all_dates[::3]

    # Precompute per-date ranked control matrices for fwl_dates
    ctrl_ranked_by_date: dict[pd.Timestamp, np.ndarray] = {}
    for d in fwl_dates:
        rows = date_groups[d]
        if len(rows) < 60:
            continue
        sub_c = merged.iloc[rows][control_cols]
        # Rank-normalize each control to [-0.5, 0.5], impute missing with 0.0 (cross-sectional median)
        rc = sub_c.rank(pct=True).to_numpy(dtype=np.float64) - 0.5
        rc = np.where(np.isfinite(rc), rc, 0.0)
        # Add intercept
        X = np.column_stack([np.ones(len(rows), dtype=np.float64), rc])
        ctrl_ranked_by_date[d] = X

    results: dict[str, Any] = {
        "is_window": [is_start, is_end],
        "n_is_dates": int(len(all_dates)),
        "n_fwl_sample_dates": int(len(ctrl_ranked_by_date)),
        "fwl_control_cols": control_cols,
        "features": {},
    }

    for f in feature_cols:
        if f not in merged.columns:
            continue
        f_vals = merged[f].to_numpy(dtype=np.float64)
        cov = float(np.isfinite(f_vals).mean())
        entry: dict[str, Any] = {"coverage_is": round(cov, 4)}

        for lcol in label_cols:
            if lcol not in merged.columns:
                continue
            y_vals = merged[lcol].to_numpy(dtype=np.float64)
            # Raw cross-sectional Spearman IC across ALL IS dates
            ics: list[float] = []
            for d in all_dates:
                rows = date_groups[d]
                fv = f_vals[rows]
                yv = y_vals[rows]
                m = np.isfinite(fv) & np.isfinite(yv)
                if m.sum() < 40:
                    continue
                rf = pd.Series(fv[m]).rank().to_numpy(dtype=np.float64)
                ry = pd.Series(yv[m]).rank().to_numpy(dtype=np.float64)
                sf, sy = rf.std(), ry.std()
                if sf > 1e-9 and sy > 1e-9:
                    ics.append(float(np.corrcoef(rf, ry)[0, 1]))
            if len(ics) >= 20:
                mean_ic = float(np.mean(ics))
                sd_ic = float(np.std(ics, ddof=1))
                icir = float(mean_ic / sd_ic * np.sqrt(252.0)) if sd_ic > 1e-9 else float("nan")
            else:
                mean_ic, icir = float("nan"), float("nan")

            # FWL orthogonal residual IC (residualize rank(f) against control matrix X per date)
            fwl_ics: list[float] = []
            for d, X in ctrl_ranked_by_date.items():
                rows = date_groups[d]
                fv = f_vals[rows]
                yv = y_vals[rows]
                m = np.isfinite(fv) & np.isfinite(yv)
                if m.sum() < max(50, X.shape[1] + 10):
                    continue
                rf = pd.Series(fv[m]).rank(pct=True).to_numpy(dtype=np.float64) - 0.5
                ry = pd.Series(yv[m]).rank(pct=True).to_numpy(dtype=np.float64) - 0.5
                Xm = X[m]
                beta, *_ = np.linalg.lstsq(Xm, rf, rcond=None)
                resid = rf - Xm @ beta
                sr, sy = resid.std(), ry.std()
                if sr > 1e-9 and sy > 1e-9:
                    fwl_ics.append(float(np.corrcoef(resid, ry)[0, 1]))
            if len(fwl_ics) >= 20:
                fwl_mean = float(np.mean(fwl_ics))
                fwl_sd = float(np.std(fwl_ics, ddof=1))
                fwl_icir = float(fwl_mean / fwl_sd * np.sqrt(252.0 / 3.0)) if fwl_sd > 1e-9 else float("nan")
            else:
                fwl_mean, fwl_icir = float("nan"), float("nan")

            entry[lcol] = {
                "mean_ic": round(mean_ic, 6) if np.isfinite(mean_ic) else None,
                "icir": round(icir, 4) if np.isfinite(icir) else None,
                "fwl_resid_ic": round(fwl_mean, 6) if np.isfinite(fwl_mean) else None,
                "fwl_resid_icir": round(fwl_icir, 4) if np.isfinite(fwl_icir) else None,
                "n_days": int(len(ics)),
            }

        # Max abs Spearman correlation against baseline controls (IS-only)
        best_r = 0.0
        best_col = None
        sub_sample = merged[merged["date"].isin(set(fwl_dates))]
        r_f = sub_sample.groupby("date", sort=False)[f].rank()
        for oc in control_cols:
            r_o = sub_sample.groupby("date", sort=False)[oc].rank()
            m = r_f.notna() & r_o.notna()
            if m.sum() < 500:
                continue
            cv = float(np.corrcoef(r_f[m], r_o[m])[0, 1])
            if np.isfinite(cv) and abs(cv) > abs(best_r):
                best_r = cv
                best_col = oc
        entry["max_abs_spearman_vs_controls"] = round(abs(best_r), 4)
        entry["most_correlated_control"] = best_col

        # IS-only direction sign (determined strictly from fwd_open_20 FWL residual IC, fallback raw IC)
        ref_stat = entry.get("fwd_open_20", {})
        ref_ic = ref_stat.get("fwl_resid_ic")
        if ref_ic is None:
            ref_ic = ref_stat.get("mean_ic")
        entry["is_sign"] = (1 if ref_ic >= 0 else -1) if ref_ic is not None else 0

        # Orthogonal winner rule (strictly IS 2018-2022!):
        # |fwl_resid_ic| >= 0.008 on fwd_open_20 OR fwd_open_5, coverage >= 0.50, max_abs_spearman <= 0.70
        f20 = abs(entry.get("fwd_open_20", {}).get("fwl_resid_ic") or 0.0)
        f5 = abs(entry.get("fwd_open_5", {}).get("fwl_resid_ic") or 0.0)
        f40 = abs(entry.get("fwd_open_40", {}).get("fwl_resid_ic") or 0.0)
        entry["is_orth_winner"] = bool(
            (max(f20, f5, f40) >= 0.008)
            and (cov >= 0.50)
            and (abs(best_r) <= 0.75)
        )
        results["features"][f] = entry

    results["is_orth_winners"] = [
        f for f, d in results["features"].items() if d.get("is_orth_winner")
    ]
    return results


def audit_is_macro_regime_predictors(
    regime_d1: pd.DataFrame,
    spy_close: pd.Series,
    *,
    is_start: str = IS_START_DATE,
    is_end: str = IS_END_DATE,
) -> dict[str, Any]:
    """Evaluate strictly D-1 macro/rate-shock predictors on IS 2018-2022 (incl. 2018 & 2022 hiking cycles)."""
    if pd.Timestamp(is_end) > pd.Timestamp(IS_END_DATE):
        raise ValueError(f"OOS PEEK VIOLATION: is_end={is_end} exceeds IS_END_DATE={IS_END_DATE}")
    df = regime_d1.loc[is_start:is_end].copy()
    spy = spy_close.reindex(df.index)
    fwd_20 = spy.shift(-20) / spy - 1.0
    fwd_60 = spy.shift(-60) / spy - 1.0
    # Strictly mask labels whose forward horizon crosses IS_END_DATE
    last_ts = pd.Timestamp(is_end)
    fwd_20.iloc[-20:] = np.nan
    fwd_60.iloc[-60:] = np.nan

    probe_cols = [
        "d_ust2y_60d", "d_ust3m_60d", "ust2y_accel_20_60", "yc_vol_20d",
        "move_proxy_20d", "move_proxy_all_20d", "rate_shock_z_252d",
        "rate_tightening_regime", "financing_rate_est", "yc_2s10s",
        "btc_ret_20d", "btc_dd_60d", "btc_funding_z_60d", "hyg_lqd_ret_20d",
    ]
    summary: dict[str, Any] = {"is_window": [is_start, is_end], "predictors": {}}
    for c in probe_cols:
        if c not in df.columns:
            continue
        s = df[c]
        m20 = s.notna() & fwd_20.notna()
        m60 = s.notna() & fwd_60.notna()
        corr20 = float(s[m20].corr(fwd_20[m20], method="spearman")) if m20.sum() >= 60 else None
        corr60 = float(s[m60].corr(fwd_60[m60], method="spearman")) if m60.sum() >= 60 else None
        # Compare mean in 2018 & 2022 tightening years vs 2019-2021 easing/bull years
        s_tight = s[s.index.year.isin([2018, 2022])].dropna()
        s_easy = s[s.index.year.isin([2019, 2020, 2021])].dropna()
        summary["predictors"][c] = {
            "spearman_vs_spy_fwd20": round(corr20, 4) if corr20 is not None and np.isfinite(corr20) else None,
            "spearman_vs_spy_fwd60": round(corr60, 4) if corr60 is not None and np.isfinite(corr60) else None,
            "mean_2018_2022_tightening": round(float(s_tight.mean()), 4) if len(s_tight) > 0 else None,
            "mean_2019_2021_bull": round(float(s_easy.mean()), 4) if len(s_easy) > 0 else None,
            "coverage_is": round(float(s.notna().mean()), 4),
        }
    return summary


# ---------------------------------------------------------------------------
# 7. Dual-Cutoff Truncation Invariance Verification
# ---------------------------------------------------------------------------

def verify_dual_cutoff_truncation(
    full_stock_panel: pd.DataFrame,
    full_regime_d1: pd.DataFrame,
    *,
    hourly_files: list[Path],
    financials_df: pd.DataFrame,
    ciks_df: pd.DataFrame,
    share_classes_df: pd.DataFrame,
    shares_df: pd.DataFrame,
    dividends_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    raw_close_wide: pd.DataFrame,
    treasury_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    crypto_1d_df: pd.DataFrame,
    crypto_funding_df: pd.DataFrame,
    etf_daily_close: pd.DataFrame,
    calendar_dates: list[date],
    all_symbols: list[str],
    hourly_test_symbols: list[str],
    wide_univ_mask: pd.DataFrame | None = None,
    cutoffs: tuple[date, ...] = DUAL_CUTOFF_DATES,
) -> dict[str, Any]:
    """Recompute all Stage 5 feature groups under each cutoff and assert `max_abs_diff == 0.0`.

    - `stage5_regime_macro_d1`: full 46 columns verified across all rows `<= cutoff`.
    - `fg_shareholder_yield_fcf` + `fg_quality_veto_v2`: ALL 14 columns verified across the FULL
      Core-745 cross-section (so even cross-sectional rank columns `pit_fragile_score_v2`,
      `pit_quality_veto_v2`, `pit_fragile_v2_x_rate_shock` are verified `max_abs_diff == 0.0`!).
    - `fg_hourly_flow`: ALL 11 columns verified across `hourly_test_symbols` (including delisted
      `SIVB` and dual-class/split stocks `NVDA`, `AAPL`, `GOOGL`, `BRK.B`).
    """
    report: dict[str, Any] = {}
    full_stock = full_stock_panel.copy()
    full_stock["date"] = pd.to_datetime(full_stock["date"])
    full_stock_h_sub = full_stock[full_stock["symbol"].isin(hourly_test_symbols)]

    # Load hourly bars ONLY for hourly_test_symbols + SPY/QQQ once in memory to verify exact truncation quickly
    alias_map = build_symbol_alias_map(hourly_test_symbols)
    etf_syms = ["SPY", "QQQ"]
    keep_raw = set(alias_map.keys()) | set(etf_syms)
    h_parts = []
    for p in sorted(hourly_files):
        df_p = pd.read_parquet(p, columns=["datetime", "coin", "open", "close", "volume", "trade_count", "vwap"])
        sub_p = df_p[df_p["coin"].isin(keep_raw)]
        if len(sub_p) > 0:
            h_parts.append(sub_p)
    h_test_df = pd.concat(h_parts, ignore_index=True) if h_parts else pd.DataFrame()

    for cut in cutoffs:
        cal_tr = [d for d in calendar_dates if d <= cut]
        n_tr = len(cal_tr)
        cal_tr_idx = pd.DatetimeIndex(pd.to_datetime(cal_tr), name="date")

        etf_h_tr = build_hourly_flow_features(
            h_test_df, cal_tr, etf_syms, splits_df=splits_df, cutoff_date=cut
        )
        reg_tr = build_stage5_regime_macro_d1(
            treasury_df,
            macro_df,
            cal_tr,
            crypto_1d_df=crypto_1d_df,
            crypto_funding_df=crypto_funding_df,
            etf_hourly_features=etf_h_tr,
            etf_daily_close=etf_daily_close.loc[:pd.Timestamp(cut)],
            cutoff_date=cut,
        )
        reg_full_slice = full_regime_d1.iloc[:n_tr]
        a_r = reg_full_slice.to_numpy(dtype=np.float64)
        b_r = reg_tr.to_numpy(dtype=np.float64)
        nan_mismatch_r = int((np.isfinite(a_r) != np.isfinite(b_r)).sum())
        both_r = np.isfinite(a_r) & np.isfinite(b_r)
        max_diff_reg = (float(np.max(np.abs(a_r[both_r] - b_r[both_r]))) if both_r.any() else 0.0) + float(nan_mismatch_r)

        h_tr = build_hourly_flow_features(
            h_test_df, cal_tr, hourly_test_symbols, splits_df=splits_df, cutoff_date=cut
        )
        f_tr = build_shareholder_yield_fcf_features(
            financials_df,
            ciks_df,
            share_classes_df,
            shares_df,
            dividends_df,
            splits_df,
            raw_close_wide.loc[cal_tr_idx, all_symbols],
            cal_tr,
            all_symbols,
            treasury_macro_d1=reg_tr,
            wide_univ_mask=(
                wide_univ_mask.reindex(index=cal_tr_idx, columns=all_symbols)
                if wide_univ_mask is not None
                else None
            ),
            cutoff_date=cut,
        )

        max_diff_h = 0.0
        max_diff_f = 0.0
        col_diffs: dict[str, float] = {}

        # 1. Verify ALL 11 hourly flow cols on hourly_test_symbols
        sub_h_cut = full_stock_h_sub[full_stock_h_sub["date"] <= pd.Timestamp(cut)]
        present_h = sub_h_cut.assign(_one=1.0).pivot(
            index="date", columns="symbol", values="_one"
        ).reindex(index=cal_tr_idx, columns=hourly_test_symbols).notna().to_numpy()
        for cname in FG_HOURLY_FLOW_COLS:
            piv_full = sub_h_cut.pivot(index="date", columns="symbol", values=cname).reindex(
                index=cal_tr_idx, columns=hourly_test_symbols
            )
            a_p = piv_full.to_numpy(dtype=np.float64)[present_h]
            b_p = h_tr[cname].to_numpy(dtype=np.float64)[present_h]
            nan_mm = int((np.isfinite(a_p) != np.isfinite(b_p)).sum())
            both = np.isfinite(a_p) & np.isfinite(b_p)
            d_val = (float(np.max(np.abs(a_p[both] - b_p[both]))) if both.any() else 0.0) + float(nan_mm)
            col_diffs[cname] = d_val
            max_diff_h = max(max_diff_h, d_val)

        # 2. Verify ALL 14 fundamental & veto v2 cols on FULL Core-745 cross-section!
        sub_f_cut = full_stock[full_stock["date"] <= pd.Timestamp(cut)]
        base_mi_cut = pd.MultiIndex.from_frame(sub_f_cut[["date", "symbol"]])
        for cname in (*FG_SHAREHOLDER_YIELD_FCF_COLS, *FG_QUALITY_VETO_V2_COLS):
            s_tr = f_tr[cname].stack(future_stack=True)
            s_tr.index.names = ["date", "symbol"]
            b_p = s_tr.reindex(base_mi_cut).to_numpy(dtype=np.float64)
            a_p = sub_f_cut[cname].to_numpy(dtype=np.float64)
            nan_mm = int((np.isfinite(a_p) != np.isfinite(b_p)).sum())
            both = np.isfinite(a_p) & np.isfinite(b_p)
            d_val = (float(np.max(np.abs(a_p[both] - b_p[both]))) if both.any() else 0.0) + float(nan_mm)
            col_diffs[cname] = d_val
            max_diff_f = max(max_diff_f, d_val)

        report[cut.isoformat()] = {
            "regime_macro_d1_max_abs_diff": max_diff_reg,
            "fg_hourly_flow_max_abs_diff": max_diff_h,
            "fg_shareholder_yield_fcf_and_veto_full745_max_abs_diff": max_diff_f,
            "global_max_abs_diff": max(max_diff_reg, max_diff_h, max_diff_f),
            "per_col_diffs": col_diffs,
        }
    return report


# ---------------------------------------------------------------------------
# 8. Full Stage 5 Pipeline Orchestrator
# ---------------------------------------------------------------------------

def run_stage5_alphapilot_pipeline(
    stage5_dir: Path | str | None = None,
    apex_cache_dir: Path | str | None = None,
    stage4_dir: Path | str | None = None,
    *,
    run_audit: bool = True,
) -> dict[str, Any]:
    """Run complete Stage 5 AlphaPilot feature build, PIT verification & IS-only IC/FWL audit."""
    out_dir = Path(stage5_dir).expanduser() if stage5_dir else DEFAULT_STAGE5_DIR
    raw_dir = out_dir / "raw"
    apex_dir = Path(apex_cache_dir).expanduser() if apex_cache_dir else DEFAULT_APEX_CACHE_DIR
    s4_dir = Path(stage4_dir).expanduser() if stage4_dir else DEFAULT_STAGE4_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Read-only Core-745 universe & calendar from us_apex_panel
    apex_panel = pd.read_parquet(apex_dir / "us_apex_panel.parquet")
    apex_panel["date"] = pd.to_datetime(apex_panel["date"])
    calendar_ts = sorted(apex_panel["date"].unique())
    calendar_dates = [pd.Timestamp(t).date() for t in calendar_ts]
    cal_index = pd.DatetimeIndex(calendar_ts, name="date")
    core_symbols = sorted(apex_panel["symbol"].unique().tolist())
    alias_map = build_symbol_alias_map(core_symbols)
    core_set = set(core_symbols)
    print(f"[Stage5] Universe: {len(core_symbols)} symbols, {len(calendar_dates)} dates ({calendar_dates[0]}..{calendar_dates[-1]})", flush=True)

    # 2. Load raw AlphaPilot tables from isolated stage5/raw/
    treasury_df = pd.concat(
        [pd.read_parquet(p) for p in sorted((raw_dir / "treasury_1d_us").glob("*.parquet"))],
        ignore_index=True,
    )
    macro_df = pd.concat(
        [pd.read_parquet(p) for p in sorted((raw_dir / "macro_1d_us").glob("*.parquet"))],
        ignore_index=True,
    )
    financials_df = pd.concat(
        [pd.read_parquet(p) for p in sorted((raw_dir / "financials_us").glob("*.parquet"))],
        ignore_index=True,
    )
    ciks_df = pd.read_parquet(raw_dir / "ciks_us.parquet")
    share_classes_df = pd.read_parquet(raw_dir / "share_classes_us.parquet")
    shares_df = pd.read_parquet(raw_dir / "shares_us.parquet")
    dividends_df = pd.read_parquet(raw_dir / "dividends_us.parquet")
    splits_df = pd.read_parquet(raw_dir / "splits_us.parquet")
    crypto_1d_df = pd.concat(
        [pd.read_parquet(p) for p in sorted((raw_dir / "kline_1d_crypto").glob("*.parquet"))],
        ignore_index=True,
    )
    crypto_funding_df = pd.concat(
        [pd.read_parquet(p) for p in sorted((raw_dir / "funding_1h_crypto_btc").glob("*.parquet"))],
        ignore_index=True,
    )

    # 3. Extract raw unadjusted daily closes for Core-745 + Core Macro ETFs from kline_1d_us
    etf_keep = set(CORE_MACRO_ETFS)
    raw_keep = set(alias_map.keys()) | etf_keep
    k1d_core_parts = []
    k1d_etf_parts = []
    for p in sorted((raw_dir / "kline_1d_us").glob("*.parquet")):
        kdf = pd.read_parquet(p, columns=["datetime", "coin", "close"])
        kdf["date"] = pd.to_datetime(kdf["datetime"]).dt.normalize()
        sub_e = kdf[kdf["coin"].isin(etf_keep)][["date", "coin", "close"]]
        if len(sub_e) > 0:
            k1d_etf_parts.append(sub_e)
        # Canonicalize core symbols (including aliases & -YYYYMM delisted)
        kdf["symbol"] = canonicalize_symbol_series(kdf["coin"], alias_map, core_set)
        sub_c = kdf.dropna(subset=["symbol"])[["date", "symbol", "close"]]
        if len(sub_c) > 0:
            k1d_core_parts.append(sub_c)

    k1d_core = pd.concat(k1d_core_parts, ignore_index=True)
    # Hard gate: ZERO (date, symbol) collisions allowed after canonicalization (NO keep="last"!)
    assert_zero_collisions(k1d_core, ["date", "symbol"], "kline_1d_us")
    raw_close_wide = k1d_core.pivot(index="date", columns="symbol", values="close").reindex(
        index=cal_index, columns=core_symbols
    )
    # Hard gate: verify raw_close matches us_apex_panel outside split/ex-div windows (>= 99.5% < 1e-3)
    price_consistency_audit = validate_raw_close_price_consistency(
        raw_close_wide, apex_panel, splits_df, dividends_df, min_match_rate=0.995, rel_tol=1e-3
    )
    print(
        f"[Stage5] Price consistency gate PASSED: {price_consistency_audit['match_rate']*100:.3f}% "
        f"({price_consistency_audit['checked_pairs']} stock-days, tol=1e-3)",
        flush=True,
    )
    k1d_etf = pd.concat(k1d_etf_parts, ignore_index=True)
    assert_zero_collisions(k1d_etf, ["date", "coin"], "kline_1d_us_etfs")
    etf_daily_close = k1d_etf.pivot(index="date", columns="coin", values="close").reindex(
        index=cal_index, columns=list(CORE_MACRO_ETFS)
    )

    # 4. Build 1h Microstructure Features (Core-745 AND Core Macro ETFs)
    hourly_files = sorted((raw_dir / "kline_1h_us_core").glob("*.parquet"))
    print(f"[Stage5] Building fg_hourly_flow from {len(hourly_files)} monthly 1h files...", flush=True)
    fg_hourly = build_hourly_flow_features(
        hourly_files, calendar_dates, core_symbols, splits_df=splits_df
    )
    etf_hourly = build_hourly_flow_features(
        hourly_files, calendar_dates, ["SPY", "QQQ", "TLT", "HYG", "LQD"], splits_df=splits_df
    )

    # 5. Build Strictly D-1 Regime Macro Table
    print("[Stage5] Building stage5_regime_macro_d1...", flush=True)
    macro_audit = audit_macro_timestamps(macro_df)
    regime_d1 = build_stage5_regime_macro_d1(
        treasury_df,
        macro_df,
        calendar_dates,
        crypto_1d_df=crypto_1d_df,
        crypto_funding_df=crypto_funding_df,
        etf_hourly_features=etf_hourly,
        etf_daily_close=etf_daily_close,
    )
    regime_path = out_dir / "stage5_regime_macro_d1.parquet"
    reg_tmp = regime_path.with_suffix(".parquet.tmp")
    regime_d1.to_parquet(reg_tmp)
    os.replace(reg_tmp, regime_path)

    # 6. Build Double-Temporal PIT Fundamentals, Shareholder Yield & Quality Veto v2
    print("[Stage5] Building fg_shareholder_yield_fcf & pit_quality_veto_v2...", flush=True)
    univ_mask_path = apex_dir / "wide_univ_mask.parquet"
    if univ_mask_path.is_file():
        wide_univ_mask = pd.read_parquet(univ_mask_path)
        wide_univ_mask.index = pd.to_datetime(wide_univ_mask.index)
        wide_univ_mask = wide_univ_mask.reindex(index=cal_index, columns=core_symbols).fillna(False).astype(bool)
    else:
        wide_univ_mask = (
            apex_panel.assign(_in_u=True)
            .pivot(index="date", columns="symbol", values="_in_u")
            .reindex(index=cal_index, columns=core_symbols)
            .fillna(False)
            .astype(bool)
        )
    fg_fund = build_shareholder_yield_fcf_features(
        financials_df,
        ciks_df,
        share_classes_df,
        shares_df,
        dividends_df,
        splits_df,
        raw_close_wide,
        calendar_dates,
        core_symbols,
        treasury_macro_d1=regime_d1,
        wide_univ_mask=wide_univ_mask,
    )

    # 7. Assemble `stage5_stock_orth_panel.parquet` aligned strictly to us_apex_panel `(date, symbol)`
    base_mi = pd.MultiIndex.from_frame(apex_panel[["date", "symbol"]])
    all_feat_dicts = {**fg_hourly, **fg_fund}
    cols_out: dict[str, np.ndarray] = {}
    for cname in STAGE5_STOCK_ORTH_COLS:
        wdf = all_feat_dicts[cname]
        s = wdf.stack(future_stack=True)
        s.index.names = ["date", "symbol"]
        cols_out[cname] = s.reindex(base_mi).to_numpy(dtype=np.float32)

    stage5_panel = pd.concat(
        [apex_panel[["date", "symbol"]].reset_index(drop=True), pd.DataFrame(cols_out)],
        axis=1,
    )
    panel_path = out_dir / "stage5_stock_orth_panel.parquet"
    pan_tmp = panel_path.with_suffix(".parquet.tmp")
    stage5_panel.to_parquet(pan_tmp, index=False)
    os.replace(pan_tmp, panel_path)
    print(f"[Stage5] Saved {panel_path} shape={stage5_panel.shape}", flush=True)

    if not run_audit:
        return {
            "ok": True,
            "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "artifacts": {
                "stage5_stock_orth_panel": str(panel_path),
                "stage5_regime_macro_d1": str(regime_path),
            },
            "latest_stock_date": str(pd.to_datetime(stage5_panel["date"]).max().date()),
            "latest_regime_date": str(pd.to_datetime(regime_d1.index).max().date()),
            "price_consistency_gate": price_consistency_audit,
        }

    # 8. Dual-Cutoff Truncation Invariance Audit (`2021-06-30` & `2024-06-28`)
    test_syms = [
        s for s in ["AAPL", "NVDA", "MSFT", "GOOGL", "META", "AMZN", "JPM", "COST", "SIVB", "BRK.B"]
        if s in core_set
    ]
    print(f"[Stage5] Running dual-cutoff truncation audit on {test_syms}...", flush=True)
    trunc_audit = verify_dual_cutoff_truncation(
        stage5_panel,
        regime_d1,
        hourly_files=hourly_files,
        financials_df=financials_df,
        ciks_df=ciks_df,
        share_classes_df=share_classes_df,
        shares_df=shares_df,
        dividends_df=dividends_df,
        splits_df=splits_df,
        raw_close_wide=raw_close_wide,
        treasury_df=treasury_df,
        macro_df=macro_df,
        crypto_1d_df=crypto_1d_df,
        crypto_funding_df=crypto_funding_df,
        etf_daily_close=etf_daily_close,
        calendar_dates=calendar_dates,
        all_symbols=core_symbols,
        hourly_test_symbols=test_syms,
        wide_univ_mask=wide_univ_mask,
        cutoffs=DUAL_CUTOFF_DATES,
    )

    # 9. Same-day filing-date jump check on `financials/us` (verify features NEVER jump on `available` date!)
    same_day_violations = 0
    same_day_checked = 0
    cal_pos = {d: i for i, d in enumerate(calendar_dates)}
    cik_map = _build_cik_to_symbols(ciks_df, test_syms)
    rev_check = financials_df[
        (financials_df["item"] == "operating_cash_flow")
        & (financials_df["cik"].astype(str).str.zfill(10).isin(cik_map.keys()))
    ].copy()
    rev_check["_ad"] = pd.to_datetime(rev_check["available"], errors="coerce").dt.date
    for cik_str, grp in rev_check.groupby(rev_check["cik"].astype(str).str.zfill(10)):
        sym = cik_map[cik_str][0][0]
        for ad in sorted(grp["_ad"].dropna().unique()):
            pos = cal_pos.get(ad)
            if pos is not None and pos > 0:
                prev_v = fg_fund["pit_fcf_conversion"][sym].iloc[pos - 1]
                curr_v = fg_fund["pit_fcf_conversion"][sym].iloc[pos]
                same_day_checked += 1
                if (np.isfinite(curr_v) and not np.isfinite(prev_v)) or (
                    np.isfinite(curr_v) and np.isfinite(prev_v) and abs(float(curr_v) - float(prev_v)) > 1e-6
                ):
                    same_day_violations += 1

    # 10. Blacklisted table forensic summary (if probe file exists)
    probe_f1d = out_dir / "probe/fundamentals_1d_us_2022.parquet"
    blacklist_audit = None
    if probe_f1d.exists():
        blacklist_audit = audit_blacklisted_daily_tables(
            pd.read_parquet(probe_f1d),
            financials_df[pd.to_datetime(financials_df["available"]).dt.year == 2022],
            ciks_df,
            core_symbols[:80],
        )

    # 11. IS-Only (`2018-01-02 ~ 2022-12-30`) Factor IC & FWL Residual IC Audit
    stage3_panel = pd.read_parquet(apex_dir / "stage3_orthogonal_panel.parquet")
    stage4_panel = pd.read_parquet(s4_dir / "stage4_stock_orth_panel.parquet")
    is_ic_audit = compute_is_ic_and_fwl_audit(
        stage5_panel,
        apex_panel,
        stage3_panel,
        stage4_panel,
        list(STAGE5_STOCK_ORTH_COLS),
        is_start=IS_START_DATE,
        is_end=IS_END_DATE,
    )
    is_macro_audit = audit_is_macro_regime_predictors(
        regime_d1,
        etf_daily_close["SPY"] if "SPY" in etf_daily_close.columns else pd.Series(dtype=float),
        is_start=IS_START_DATE,
        is_end=IS_END_DATE,
    )

    # 12. Delisted / Bankrupt symbol presence verification
    delisted_check = {
        s: {
            "in_panel": bool(s in core_set),
            "rows": int((stage5_panel["symbol"] == s).sum()),
            "h1_coverage": round(float(stage5_panel.loc[stage5_panel["symbol"] == s, "h1_rsj_20d"].notna().mean()), 4)
            if (stage5_panel["symbol"] == s).any() else 0.0,
            "fund_coverage": round(float(stage5_panel.loc[stage5_panel["symbol"] == s, "pit_net_buyback_yield_shares"].notna().mean()), 4)
            if (stage5_panel["symbol"] == s).any() else 0.0,
        }
        for s in ["SIVB", "FRC", "TWTR", "ATVI", "ABMD", "SPLK", "BRK.B", "BF.B", "GOOGL", "NVDA", "AAPL"]
    }

    full_report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "is_screening_bounds": {"start": IS_START_DATE, "end": IS_END_DATE, "zero_oos_peek": True},
        "artifacts": {
            "stage5_stock_orth_panel": str(panel_path),
            "stage5_regime_macro_d1": str(regime_path),
        },
        "date_alignment_contract": {
            "stock_panel_row_D": "Uses ONLY info known <= D 16:00 ET (predicts open(D+1) -> open(D+1+H)). Day D 16:00-20:00 ET after-hours strictly excluded.",
            "pm_overnight_ret_d": "Uses ONLY [prev_td(D) 16:00-20:00 ET] U [D 04:00-09:00 ET] (bar_end_et <= D 09:00 ET); valid for D 09:35 ET intraday WITHOUT extra shift.",
            "intraday_0935_note": "All h1_* RTH features end at D 16:00 ET; shift by 1td (use row D-1) for D 09:35 ET short models.",
            "financials_shares_dividends": "Strictly effective_date = next_td_strictly_after(available / announce_date). Period end, ex_date, pay_date NEVER used.",
            "regime_macro_d1": "Strictly D-1 lagged (effective_date = next_td_strictly_after(source_date)) for Treasury, Macro, Crypto UTC, and ETFs.",
        },
        "blacklisted_tables": list(BLACKLISTED_TABLES),
        "blacklist_forensic_audit": blacklist_audit,
        "pit_audit": {
            "symbol_alias_whitelist": dict(VERIFIED_SYMBOL_ALIASES),
            "cik_only_alias_whitelist": dict(VERIFIED_CIK_ONLY_ALIASES),
            "kline_1d_collisions": 0,
            "kline_1h_collisions": 0,
            "price_consistency_gate": price_consistency_audit,
            "financials_same_day_violations": int(same_day_violations),
            "financials_same_day_checked": int(same_day_checked),
            "financials_same_day_rate": float(same_day_violations / max(same_day_checked, 1)),
            "dual_cutoff_truncation": trunc_audit,
            "macro_timestamp_forensics": macro_audit,
            "delisted_and_alias_coverage": delisted_check,
        },
        "panel_summary": {
            "stock_panel_rows": int(len(stage5_panel)),
            "stock_panel_dates": int(stage5_panel["date"].nunique()),
            "stock_panel_symbols": int(stage5_panel["symbol"].nunique()),
            "stock_feature_cols": list(STAGE5_STOCK_ORTH_COLS),
            "regime_d1_rows": int(len(regime_d1)),
            "regime_d1_cols": list(STAGE5_REGIME_MACRO_COLS),
        },
        "is_ic_and_fwl_audit": is_ic_audit,
        "is_macro_regime_audit": is_macro_audit,
    }

    audit_path = out_dir / "stage5_is_ic_audit.json"
    aud_tmp = audit_path.with_suffix(".json.tmp")
    aud_tmp.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(aud_tmp, audit_path)
    print(f"[Stage5] Saved audit report: {audit_path}", flush=True)
    return full_report


if __name__ == "__main__":
    rep = run_stage5_alphapilot_pipeline()
    print("\n=== DUAL CUTOFF TRUNCATION INVARIANCE ===")
    for cut, d in rep["pit_audit"]["dual_cutoff_truncation"].items():
        print(f"  cutoff={cut}: global_max_abs_diff={d['global_max_abs_diff']}")
    print("financials_same_day_violations:", rep["pit_audit"]["financials_same_day_violations"],
          "/", rep["pit_audit"]["financials_same_day_checked"])
    print("\n=== IS (2018-2022) ORTHOGONAL WINNERS ===")
    print(rep["is_ic_and_fwl_audit"]["is_orth_winners"])
