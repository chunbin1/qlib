"""AlphaPilot US Market Data Ingestion, PIT Timestamp Auditing & Orthogonal Feature Builder.

Strict Point-in-Time (PIT) & Zero-Lookahead guarantees:
1. `insider/us` (SEC Form 4): strictly gated by `effective_date = next_td(filing_date)`
   (`transaction_date` is NEVER used for alignment). Only open-market `code in {'P', 'S'}`.
2. `earnings/us`: strictly gated by `effective_date = next_td(date)` (handles AMC earnings
   with zero same-day leakage). Split-invariant SUE via `(eps - eps_consensus) / (|eps_consensus| + 0.10)`.
3. `kline/1d/us` (`trade_count`, `vwap`, `volume`, `close`): strictly lagged by 1 trading day
   (`D-1`) so features on date `D` only use market data up to `D-1`.
4. `treasury/1d/us` & `macro/1d/us`: audited to confirm release-date semantics (every macro series
   is stamped on its true BLS/DOL/FOMC release timestamp, strictly after its statistical period),
   and conservatively lagged to `effective_date = next_td(release_date)`.
5. Survivorship-bias-free mid-cap expansion (`midcap_expanded_panel.parquet`): built from
   `kline/1d/us` (22,917 symbols incl. 9,659 delisted) + causal forward split adjustment (`splits/us`)
   + PIT shares (`shares/us` gated by `next_td(available)`). NEVER uses `index_members/us` or
   `profile/us.isActivelyTrading`.

All outputs are written strictly inside `~/.qlib/us_opt_roadmap/stage4_100cagr/alphapilot/`.
Production caches (`~/.qlib/us_hub_v1`, `~/.qlib/us_apex_cache`, `~/.qlib/us_centurion_cache`)
are accessed strictly read-only.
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

ALPHAPILOT_BASE_URL = "https://data.alphapilot.tech"
DEFAULT_STAGE4_DIR = Path.home() / ".qlib/us_opt_roadmap/stage4_100cagr/alphapilot"
DEFAULT_APEX_CACHE_DIR = Path.home() / ".qlib/us_apex_cache"

FG_INSIDER_COLS: tuple[str, ...] = (
    "ins_buy_owners_60d",
    "ins_cluster_buy_60d",
    "ins_csuite_buy_60d",
    "ins_net_dollar_to_dv_90d",
    "ins_dip_cluster_buy",
    "ins_csuite_dump_60d",
    "ins_officer_fresh_buy_decay",
)

FG_SUE_COLS: tuple[str, ...] = (
    "sue_raw",
    "sue_std_8q",
    "sue_decay_40d",
    "sue_low_analyst_boost",
    "earn_beat_streak",
    "log_analysts",
    "earn_cycle_window_d1",
)

FG_TRADESIZE_COLS: tuple[str, ...] = (
    "ats_log_20d",
    "ats_ratio_5_60",
    "ats_ret_corr_20d",
    "retail_frenzy_flag",
    "trade_count_surge_5_60",
)

FG_QUALITY_VETO_COLS: tuple[str, ...] = (
    "pit_fragile_score",
    "pit_quality_veto",
    "pit_fragile_x_rate_shock",
)

STAGE4_STOCK_ORTH_COLS: tuple[str, ...] = (
    *FG_INSIDER_COLS,
    *FG_SUE_COLS,
    *FG_TRADESIZE_COLS,
    *FG_QUALITY_VETO_COLS,
)

STAGE4_MACRO_TREASURY_COLS: tuple[str, ...] = (
    "ust_3m",
    "ust_2y",
    "ust_5y",
    "ust_10y",
    "ust_30y",
    "yc_2s10s",
    "yc_3m10y",
    "yc_butterfly_2_5_10",
    "d_ust2y_20d",
    "d_ust2y_60d",
    "d_ust10y_20d",
    "yc_vol_20d",
    "macro_cpi_yoy",
    "macro_core_cpi_yoy",
    "macro_unemployment",
    "macro_nonfarm_payrolls",
    "macro_jobless_claims",
    "macro_fed_rate",
    "macro_claims_4w_chg",
    "macro_cpi_3m_chg",
)

_CSUITE_RE = re.compile(
    r"\b(CEO|CHIEF EXECUTIVE|CFO|CHIEF FINANCIAL|COO|CHIEF OPERATING|CHAIRMAN)\b"
    r"|(?<!VICE\s)(?<!SVP\s)(?<!EVP\s)\bPRESIDENT\b",
    re.IGNORECASE,
)

_NON_COMMON_NAME_RE = re.compile(
    r"\b(ETF|ETN|EXCHANGE TRADED|WARRANT|RIGHTS?|UNITS?|PREFERRED|PREF\.|"
    r"DEPOSITARY|ADR|ADS|CLOSED[- ]END|MUTUAL FUND|INCOME FUND|BOND FUND|"
    r"MUNICIPAL|TRUST\s+SHARES|NOTES\s+DUE|DEBENTURES?)\b",
    re.IGNORECASE,
)


def next_td_strictly_after(d: date, calendar_dates: list[date]) -> int:
    """Return index of the first trading day strictly after `d` (`d + 1` td)."""
    return bisect.bisect_right(calendar_dates, d)


def _to_date(val: Any) -> date | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, pd.Timestamp):
        if pd.isna(val):
            return None
        return val.date()
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    s = str(val).strip()
    if len(s) < 10:
        return None
    try:
        y, m, d = int(s[0:4]), int(s[5:7]), int(s[8:10])
        if y < 1990 or y > 2100:
            return None
        return date(y, m, d)
    except (TypeError, ValueError):
        return None


def download_alphapilot_raw(
    raw_dir: Path | str | None = None,
    *,
    years_kline: range | None = None,
    years_events: range | None = None,
    max_workers: int = 4,
    refresh_active: bool = False,
) -> Path:
    """Download AlphaPilot US Parquet datasets into isolated `raw_dir` (idempotent & 2027+ year-dynamic).

    - Dynamically spans up to `current_year` (no hardcoded 2026 ceiling).
    - Tolerates HTTP 404 for the brand-new `current_year` shard in early January before upstream publishes it.
    - When `refresh_active=True`, uses conditional `curl -z` to refresh single-file tables and active
      current/prior year shards without re-downloading frozen historical years.
    """
    cur_yr = datetime.now(timezone.utc).year
    eff_years_kline = years_kline if years_kline is not None else range(2016, cur_yr + 1)
    eff_years_events = years_events if years_events is not None else range(2015, cur_yr + 1)
    raw_path = Path(raw_dir).expanduser() if raw_dir else (DEFAULT_STAGE4_DIR / "raw")
    raw_path.mkdir(parents=True, exist_ok=True)

    # (url, dst, is_active, allow_404)
    tasks: list[tuple[str, Path, bool, bool]] = []
    for single in ("earnings/us", "ciks/us", "shares/us", "splits/us", "dividends/us", "profile/us"):
        dst = raw_path / f"{single.replace('/', '_')}.parquet"
        tasks.append((f"{ALPHAPILOT_BASE_URL}/{single}.parquet", dst, True, False))

    for part, yrs in (
        ("treasury/1d/us", eff_years_events),
        ("macro/1d/us", eff_years_events),
        ("insider/us", eff_years_events),
        ("kline/1d/us", eff_years_kline),
    ):
        d = raw_path / part.replace("/", "_")
        d.mkdir(parents=True, exist_ok=True)
        for y in yrs:
            tasks.append(
                (f"{ALPHAPILOT_BASE_URL}/{part}/{y}.parquet", d / f"{y}.parquet", y >= cur_yr - 1, y >= cur_yr)
            )

    def _fetch(item: tuple[str, Path, bool, bool]) -> str:
        url, dst, is_active, allow_404 = item
        if dst.exists() and dst.stat().st_size > 0 and not (refresh_active and is_active):
            return f"skip:{dst.name}"
        tmp = dst.with_suffix(".parquet.tmp")
        cmd = ["curl", "-fSL", "--retry", "5", "--retry-delay", "2"]
        if refresh_active and is_active and dst.exists() and dst.stat().st_size > 0:
            cmd.extend(["-z", str(dst)])
        cmd.extend(["-o", str(tmp), url])
        res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=300)
        if res.returncode != 0:
            if tmp.exists():
                tmp.unlink()
            if allow_404 and ("404" in res.stderr or res.returncode == 22):
                return f"not_yet_published:{dst.name}"
            raise RuntimeError(f"Failed downloading {url}: {res.stderr.strip()[:200]}")
        if tmp.exists() and tmp.stat().st_size > 0:
            os.replace(tmp, dst)
            return f"ok:{dst.name}"
        if tmp.exists():
            tmp.unlink()
        return f"unchanged:{dst.name}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        list(ex.map(_fetch, tasks))
    return raw_path


# ---------------------------------------------------------------------------
# 1. Timestamp Forensics for Macro & Treasury
# ---------------------------------------------------------------------------

def audit_macro_timestamps(macro_df: pd.DataFrame) -> dict[str, Any]:
    """Verify whether each macro column in `macro/1d/us` is stamped on release date vs period."""
    df = macro_df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    report: dict[str, Any] = {}
    for col in ("cpi_yoy", "core_cpi_yoy", "unemployment", "nonfarm_payrolls", "jobless_claims", "fed_rate"):
        if col not in df.columns:
            continue
        pcol = f"{col}_period"
        chg = df.loc[df[col].ne(df[col].shift(1)) & df[col].notna()].copy()
        dom_top = {int(k): int(v) for k, v in chg["datetime"].dt.day.value_counts().head(5).items()}
        dow_top = {str(k): int(v) for k, v in chg["datetime"].dt.day_name().value_counts().head(3).items()}
        lag_stats: dict[str, float | None] = {"min": None, "median": None, "max": None}
        if pcol in chg.columns:
            pdt = pd.to_datetime(chg[pcol], errors="coerce")
            lags = (chg["datetime"].dt.normalize() - pdt).dt.days.dropna()
            if len(lags) > 0:
                lag_stats = {
                    "min": float(lags.min()),
                    "median": float(lags.median()),
                    "max": float(lags.max()),
                }
        # Backfill heuristic: monthly macro stamped on day 1 of month with lag <= 0
        is_backfilled = bool(
            col in ("cpi_yoy", "core_cpi_yoy", "unemployment", "nonfarm_payrolls")
            and (lag_stats["median"] is not None and lag_stats["median"] <= 0.0)
        )
        report[col] = {
            "n_changes": int(len(chg)),
            "top_day_of_month": dom_top,
            "top_day_of_week": dow_top,
            "release_minus_period_days": lag_stats,
            "is_backfilled": is_backfilled,
            "verdict": "BACKFILLED_LEAK" if is_backfilled else "TRUE_RELEASE_TIMESTAMP_PIT_SAFE",
        }
    return report


def build_treasury_macro_d1(
    treasury_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    calendar_dates: list[date],
    *,
    cutoff_date: date | None = None,
) -> pd.DataFrame:
    """Build strictly D-1 lagged Treasury curve + PIT macro regime panel on `calendar_dates`."""
    cal_ts = pd.to_datetime(calendar_dates)
    cal_index = pd.DatetimeIndex(cal_ts, name="date")
    n_td = len(calendar_dates)

    # --- Treasury (12 tenors, effective = next_td(trade_date)) ---
    tr = treasury_df.copy()
    tr["_td"] = tr["trade_date"].map(_to_date)
    tr = tr.dropna(subset=["_td"]).sort_values("_td")
    if cutoff_date is not None:
        tr = tr[tr["_td"] <= cutoff_date]

    tenor_map = {
        "month3": "ust_3m",
        "year2": "ust_2y",
        "year5": "ust_5y",
        "year10": "ust_10y",
        "year30": "ust_30y",
    }
    tr_mat = np.full((n_td, len(tenor_map)), np.nan, dtype=np.float64)
    src_cols = list(tenor_map.keys())
    dst_cols = list(tenor_map.values())
    for row in tr[["_td", *src_cols]].itertuples(index=False):
        td_val = row[0]
        eff_idx = next_td_strictly_after(td_val, calendar_dates)
        if eff_idx < n_td:
            for j in range(len(src_cols)):
                v = row[j + 1]
                if v is not None and np.isfinite(v):
                    tr_mat[eff_idx, j] = float(v)

    out = pd.DataFrame(tr_mat, index=cal_index, columns=dst_cols).ffill()
    out["yc_2s10s"] = out["ust_10y"] - out["ust_2y"]
    out["yc_3m10y"] = out["ust_10y"] - out["ust_3m"]
    out["yc_butterfly_2_5_10"] = 2.0 * out["ust_5y"] - out["ust_2y"] - out["ust_10y"]
    out["d_ust2y_20d"] = out["ust_2y"] - out["ust_2y"].shift(20)
    out["d_ust2y_60d"] = out["ust_2y"] - out["ust_2y"].shift(60)
    out["d_ust10y_20d"] = out["ust_10y"] - out["ust_10y"].shift(20)
    out["yc_vol_20d"] = out["ust_2y"].diff().rolling(20, min_periods=10).std()

    # --- Macro (true release timestamps, conservatively effective = next_td(release_date)) ---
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
        rd_val = row[0]
        eff_idx = next_td_strictly_after(rd_val, calendar_dates)
        if eff_idx < n_td:
            for j in range(len(mc_src)):
                v = row[j + 1]
                if v is not None and np.isfinite(v):
                    mc_mat[eff_idx, j] = float(v)

    mc_df = pd.DataFrame(mc_mat, index=cal_index, columns=mc_dst).ffill()
    for c in mc_dst:
        out[c] = mc_df[c]
    out["macro_claims_4w_chg"] = np.log(
        (out["macro_jobless_claims"].clip(lower=0.0) + 1.0)
        / (out["macro_jobless_claims"].shift(20).clip(lower=0.0) + 1.0)
    )
    out["macro_cpi_3m_chg"] = out["macro_cpi_yoy"] - out["macro_cpi_yoy"].shift(63)

    return out[list(STAGE4_MACRO_TREASURY_COLS)].astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Form 4 Insider Features (fg_insider)
# ---------------------------------------------------------------------------

def _parse_bool_flag(val: Any) -> bool | None:
    """Parse SEC Form 4 boolean flag (returns None when missing/NaN)."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return bool(val != 0)
    s = str(val).strip().lower()
    if s in ("true", "1", "yes", "t"):
        return True
    if s in ("false", "0", "no", "f"):
        return False
    return None


def is_csuite_insider(officer: Any, title: Any, director: Any = None) -> bool:
    """Return True if Form 4 filer is a true executive officer.

    Priority (clean PIT rule):
    1. SEC Form 4 statutory `officer` boolean bit (`True` -> True, fixing "See Remarks" misses).
    2. Pure non-executive directors (`officer is False` and `director is True`, e.g. outside Chairman) -> False.
    3. Fallback regex `_CSUITE_RE` on `title` ONLY when `officer` is missing or neither officer nor pure director.
    """
    off_b = _parse_bool_flag(officer)
    if off_b is True:
        return True
    dir_b = _parse_bool_flag(director)
    if off_b is False and dir_b is True:
        return False
    t = "" if title is None or (isinstance(title, float) and np.isnan(title)) else str(title)
    if _CSUITE_RE.search(t):
        return True
    return False


def _is_legacy_csuite_title(title: Any) -> bool:
    t = "" if title is None or (isinstance(title, float) and np.isnan(title)) else str(title)
    return bool(_CSUITE_RE.search(t))


def build_insider_features(
    insider_df: pd.DataFrame,
    calendar_dates: list[date],
    symbols: list[str],
    *,
    adv20_d1_wide: pd.DataFrame | None = None,
    drawdown60_d1_wide: pd.DataFrame | None = None,
    cutoff_date: date | None = None,
    clean_mode: bool = False,
    min_active_buy_dollar: float = 25_000.0,
    fresh_buy_min_dollar: float = 100_000.0,
    fresh_buy_half_tau_td: float = 15.0,
    fresh_buy_zero_floor: float = 0.01,
    mixed_sell_buy_discount: float = 0.5,
) -> dict[str, pd.DataFrame]:
    """Build strictly PIT Form 4 insider features aligned on `(calendar_dates, symbols)`.

    Every event takes effect ONLY at `effective_date = next_td_strictly_after(filing_date)`.
    `transaction_date` is NEVER used for PIT alignment (only used as an event-identity key for
    causal batch-plan filtering and affiliated-entity deduplication under `clean_mode=True`).

    By default `clean_mode=False` preserves the exact legacy distribution used to train the
    frozen production overnight `s4_g5_ap_full_h20` model (preventing rank-tie distribution shift).

    Under `clean_mode=True` (opt-in research / clean-retrain mode):
    1. True executive officer detection via Form 4 `bool(officer)` (+ non-director `_CSUITE_RE` fallback),
       fixing `"See Remarks"` misses (e.g. ETN/CRH/BRK.B) and excluding outside directors.
    2. Causal batch-plan filter: within each `(symbol, tx_date, round(price, 2))` buy group ordered by
       `eff_idx`, once cumulative unique buyer count reaches `>= 3`, non-officer (`officer=False`) rows
       at that `eff_idx` and onward are excluded (removes SPG 11-director dividend reinvestment plans
       with 100% truncation invariance `max_diff == 0.0`).
    3. Causal affiliated-entity deduplication: non-batch rows are deduplicated on
       `(symbol, code, tx_date, round(price, 2), shares)` sorted by
       `(_eff_idx asc, _is_officer desc, _is_direct desc, _owner_key asc)` (fixes ROL double counting
       while maintaining strict `max_diff == 0.0` truncation invariance).
    4. Symbolic noise filter: single open-market buy orders `< $25,000` are excluded from active buys.
    5. `ins_buy_owners_60d`: true executive (`officer=True`) unique 60-td buyer count.
    6. `ins_csuite_buy_60d`: `log1p(60d deduplicated officer buy $)`, discounted by `mixed_sell_buy_discount`
       (`0.5`) when any open-market insider sale (`code='S'`) occurred in the trailing 60 trading days.
    7. `ins_csuite_dump_60d`: true executive (`officer=True`) sell dump when `ins_buy_owners_60d == 0`.
    8. `ins_net_dollar_to_dv_90d`: 90-td net dollar flow from deduplicated, non-batch, `>= $25k` buys minus sells.
    9. `ins_officer_fresh_buy_decay`: causal exponential decay (`exp(-age_td / 15.0)`) of pure-buy
       officer impulses `log1p(daily_officer_buy / 1e5)` injected at `eff_idx` when daily officer buys
       `>= $100,000` AND zero open-market insider sells occurred in the trailing 60 trading days.
    """
    n_td = len(calendar_dates)
    n_sym = len(symbols)
    sym_to_idx = {s: i for i, s in enumerate(symbols)}
    cal_index = pd.DatetimeIndex(pd.to_datetime(calendar_dates), name="date")

    buy_owners_60d = np.zeros((n_td, n_sym), dtype=np.float32)
    csuite_buy_60d = np.zeros((n_td, n_sym), dtype=np.float32)
    net_dollar_90d = np.zeros((n_td, n_sym), dtype=np.float64)
    csuite_dump_60d = np.zeros((n_td, n_sym), dtype=np.float32)
    fresh_buy_decay = np.zeros((n_td, n_sym), dtype=np.float32)

    df = insider_df
    if len(df) > 0:
        from us_data_hub.v1.pit_common import build_symbol_alias_map, canonicalize_symbol_series

        alias_map = build_symbol_alias_map(symbols)
        canon_sym = canonicalize_symbol_series(df["symbol"].astype(str), alias_map, set(symbols))
        sub = df.assign(symbol=canon_sym)
        sub = sub[sub["symbol"].isin(sym_to_idx) & sub["code"].isin(["P", "S"])].copy()
        if len(sub) > 0:
            sub["_fd"] = sub["filing_date"].map(_to_date)
            sub = sub.dropna(subset=["_fd"])
            if cutoff_date is not None:
                sub = sub[sub["_fd"] <= cutoff_date]
            sub["shares"] = pd.to_numeric(sub["shares"], errors="coerce")
            sub["price"] = pd.to_numeric(sub["price"], errors="coerce")
            sub = sub[(sub["shares"] > 0) & (sub["price"] > 0) & (sub["price"] < 1e6)]
            if len(sub) > 0:
                sub["dollar"] = (sub["shares"] * sub["price"]).clip(upper=5e9)
                sub["_eff_idx"] = [next_td_strictly_after(d, calendar_dates) for d in sub["_fd"]]
                sub = sub[sub["_eff_idx"] < n_td]

            if len(sub) > 0:
                owner_cik = sub["owner_cik"].astype(str).replace({"None": "", "nan": "", "<NA>": ""})
                owner_nm = sub["owner"].astype(str).replace({"None": "", "nan": "", "<NA>": ""})
                sub["_owner_key"] = np.where(owner_cik.str.len() > 0, owner_cik, owner_nm)

                off_col = sub["officer"] if "officer" in sub.columns else pd.Series([None] * len(sub), index=sub.index)
                dir_col = sub["director"] if "director" in sub.columns else pd.Series([None] * len(sub), index=sub.index)
                ttl_col = sub["title"] if "title" in sub.columns else pd.Series([""] * len(sub), index=sub.index)

                if clean_mode:
                    sub["_is_officer"] = [
                        is_csuite_insider(o, t, d) for o, t, d in zip(off_col, ttl_col, dir_col)
                    ]
                    if "direct" in sub.columns:
                        sub["_is_direct"] = [
                            True if _parse_bool_flag(v) is None else bool(_parse_bool_flag(v))
                            for v in sub["direct"]
                        ]
                    else:
                        sub["_is_direct"] = True

                    fd_str = [d.isoformat() for d in sub["_fd"]]
                    if "transaction_date" in sub.columns:
                        tx_dates = sub["transaction_date"].map(_to_date)
                        sub["_tx_str"] = [
                            td.isoformat() if td is not None else fds
                            for td, fds in zip(tx_dates, fd_str)
                        ]
                    else:
                        sub["_tx_str"] = fd_str
                    sub["_price_r"] = sub["price"].round(2)

                    # Step A (Strictly Causal): Filter batch-plan buys (>=3 unique owners at same
                    # symbol, tx_date, round(price, 2) up to current eff_idx, affecting non-officers only).
                    buy_mask = (sub["code"] == "P").to_numpy()
                    if buy_mask.any():
                        is_batch = np.zeros(len(sub), dtype=bool)
                        buy_pos = np.flatnonzero(buy_mask)
                        eff_arr = sub["_eff_idx"].to_numpy()
                        sym_arr = sub["symbol"].to_numpy()
                        tx_arr = sub["_tx_str"].to_numpy()
                        px_arr = sub["_price_r"].to_numpy()
                        okey_arr = sub["_owner_key"].to_numpy()
                        off_arr = sub["_is_officer"].to_numpy()

                        # Process buys in non-decreasing eff_idx order; group same-day filings together
                        order = buy_pos[np.argsort(eff_arr[buy_pos], kind="mergesort")]
                        cum_owners: dict[tuple[Any, Any, Any], set[str]] = {}
                        n_ord = len(order)
                        k = 0
                        while k < n_ord:
                            cur_eff = eff_arr[order[k]]
                            k_end = k + 1
                            while k_end < n_ord and eff_arr[order[k_end]] == cur_eff:
                                k_end += 1
                            day_slice = order[k:k_end]
                            for idx_row in day_slice:
                                key = (sym_arr[idx_row], tx_arr[idx_row], px_arr[idx_row])
                                cum_owners.setdefault(key, set()).add(str(okey_arr[idx_row]))
                            for idx_row in day_slice:
                                if not off_arr[idx_row]:
                                    key = (sym_arr[idx_row], tx_arr[idx_row], px_arr[idx_row])
                                    if len(cum_owners[key]) >= 3:
                                        is_batch[idx_row] = True
                            k = k_end
                        sub = sub.loc[~is_batch].copy()

                    # Step B (Strictly Causal): Deduplicate affiliated-entity double counting on
                    # (symbol, code, tx_date, round(price, 2), shares).
                    # Sort by (_eff_idx asc, _is_officer desc, _is_direct desc, _owner_key asc)
                    # so earlier filings are never retroactively altered by later filings (max_diff == 0.0)
                    # while same-day filings prioritize officer=True & direct=True (fixes ROL double count).
                    if len(sub) > 0:
                        sub = sub.sort_values(
                            by=["_eff_idx", "_is_officer", "_is_direct", "_owner_key"],
                            ascending=[True, False, False, True],
                            kind="mergesort",
                        ).drop_duplicates(
                            subset=["symbol", "code", "_tx_str", "_price_r", "shares"],
                            keep="first",
                        )

                    # Step C: Drop symbolic noise buy orders (< min_active_buy_dollar)
                    if len(sub) > 0 and min_active_buy_dollar > 0.0:
                        sub = sub[~((sub["code"] == "P") & (sub["dollar"] < float(min_active_buy_dollar)))]

                    sub["_is_csuite"] = sub["_is_officer"].astype(bool)
                else:
                    sub["_is_csuite"] = [_is_legacy_csuite_title(t) for t in ttl_col]

                # Prefix sums for rolling 60d / 90d dollar flows
                def _roll_sum(arr: np.ndarray, w: int) -> np.ndarray:
                    cs = np.cumsum(arr)
                    res = cs.copy()
                    if n_td > w:
                        res[w:] = cs[w:] - cs[:-w]
                    return res

                # Sweep-line union of [start, end] per unique owner -> exact unique count per day
                def _count_unique_owners(owner_iv: dict[str, list[tuple[int, int]]]) -> np.ndarray:
                    diff = np.zeros(n_td + 1, dtype=np.int32)
                    for ivs in owner_iv.values():
                        ivs.sort()
                        cur_s, cur_e = ivs[0]
                        for s, e in ivs[1:]:
                            if s <= cur_e + 1:
                                if e > cur_e:
                                    cur_e = e
                            else:
                                diff[cur_s] += 1
                                diff[cur_e + 1] -= 1
                                cur_s, cur_e = s, e
                        diff[cur_s] += 1
                        diff[cur_e + 1] -= 1
                    return np.cumsum(diff[:-1])

                decay_alpha = float(np.exp(-1.0 / max(float(fresh_buy_half_tau_td), 1e-6)))

                for sym, grp in sub.groupby("symbol", sort=False):
                    j = sym_to_idx[sym]
                    daily_buy = np.zeros(n_td, dtype=np.float64)
                    daily_sell = np.zeros(n_td, dtype=np.float64)
                    daily_cs_buy = np.zeros(n_td, dtype=np.float64)
                    daily_cs_sell = np.zeros(n_td, dtype=np.float64)

                    buy_owner_intervals: dict[str, list[tuple[int, int]]] = {}
                    cs_sell_owner_intervals: dict[str, list[tuple[int, int]]] = {}

                    for eff, code, dol, okey, is_cs in zip(
                        grp["_eff_idx"].to_numpy(),
                        grp["code"].to_numpy(),
                        grp["dollar"].to_numpy(),
                        grp["_owner_key"].to_numpy(),
                        grp["_is_csuite"].to_numpy(),
                    ):
                        eff_i = int(eff)
                        end_i = min(eff_i + 59, n_td - 1)
                        if code == "P":
                            daily_buy[eff_i] += dol
                            if is_cs:
                                daily_cs_buy[eff_i] += dol
                                buy_owner_intervals.setdefault(str(okey), []).append((eff_i, end_i))
                            elif not clean_mode:
                                buy_owner_intervals.setdefault(str(okey), []).append((eff_i, end_i))
                        else:
                            daily_sell[eff_i] += dol
                            if is_cs:
                                daily_cs_sell[eff_i] += dol
                                cs_sell_owner_intervals.setdefault(str(okey), []).append((eff_i, end_i))

                    net_dollar_90d[:, j] = _roll_sum(daily_buy - daily_sell, 90)
                    cs_buy_60 = _roll_sum(daily_cs_buy, 60)
                    cs_sell_60 = _roll_sum(daily_cs_sell, 60)
                    any_sell_60 = _roll_sum(daily_sell, 60) > 0.0

                    cs_buy_log = np.log1p(np.maximum(cs_buy_60, 0.0))
                    if clean_mode and float(mixed_sell_buy_discount) < 1.0:
                        cs_buy_log = np.where(any_sell_60, float(mixed_sell_buy_discount) * cs_buy_log, cs_buy_log)
                    csuite_buy_60d[:, j] = cs_buy_log.astype(np.float32)

                    if buy_owner_intervals:
                        buy_owners_60d[:, j] = _count_unique_owners(buy_owner_intervals).astype(np.float32)
                    if cs_sell_owner_intervals:
                        cs_sell_cnt = _count_unique_owners(cs_sell_owner_intervals)
                        dump_mask = (
                            ((cs_sell_cnt >= 2) | (cs_sell_60 >= 500_000.0))
                            & (buy_owners_60d[:, j] == 0.0)
                        )
                        csuite_dump_60d[:, j] = np.where(
                            dump_mask,
                            np.log1p(np.maximum(cs_sell_60, 0.0)),
                            0.0,
                        ).astype(np.float32)

                    # Causal fresh officer pure-buy exponential decay (exp(-age_td / 15.0))
                    # Impulse injected ONLY at eff_idx when daily_cs_buy >= $100k AND no insider sell in trailing 60d.
                    # Truncate tiny sub-floor tail (< fresh_buy_zero_floor) causally so stale multi-year 1e-12
                    # residuals never inflate cross-sectional rank(pct=True).
                    pure_big_mask = (daily_cs_buy >= float(fresh_buy_min_dollar)) & (~any_sell_60)
                    if pure_big_mask.any():
                        imp = np.where(pure_big_mask, np.log1p(daily_cs_buy / 1e5), 0.0)
                        dec = np.zeros(n_td, dtype=np.float64)
                        val = 0.0
                        z_floor = float(fresh_buy_zero_floor)
                        for t_i in range(n_td):
                            val = val * decay_alpha + imp[t_i]
                            if z_floor > 0.0 and val < z_floor:
                                val = 0.0
                            dec[t_i] = val
                        fresh_buy_decay[:, j] = dec.astype(np.float32)

    df_buy_owners = pd.DataFrame(buy_owners_60d, index=cal_index, columns=symbols)
    df_cluster = (df_buy_owners >= 2.0).astype(np.float32)
    df_csuite_buy = pd.DataFrame(csuite_buy_60d, index=cal_index, columns=symbols)
    df_csuite_dump = pd.DataFrame(csuite_dump_60d, index=cal_index, columns=symbols)
    df_fresh_decay = pd.DataFrame(fresh_buy_decay, index=cal_index, columns=symbols)

    if adv20_d1_wide is not None:
        adv_arr = adv20_d1_wide.reindex(index=cal_index, columns=symbols).to_numpy(dtype=np.float64)
        denom = np.where(np.isfinite(adv_arr) & (adv_arr > 0), adv_arr + 1e6, np.nan)
        ratio = np.clip(net_dollar_90d / denom, -5.0, 5.0)
        ratio = np.where(np.isfinite(ratio), ratio, 0.0)
    else:
        ratio = np.sign(net_dollar_90d) * np.log1p(np.abs(net_dollar_90d))
    df_net_dv = pd.DataFrame(ratio.astype(np.float32), index=cal_index, columns=symbols)

    if drawdown60_d1_wide is not None:
        dd_arr = drawdown60_d1_wide.reindex(index=cal_index, columns=symbols).to_numpy(dtype=np.float32)
        dip_cluster = np.where(np.isfinite(dd_arr) & (dd_arr < -0.15), buy_owners_60d, 0.0)
    else:
        dip_cluster = np.zeros_like(buy_owners_60d)
    df_dip_cluster = pd.DataFrame(dip_cluster.astype(np.float32), index=cal_index, columns=symbols)

    return {
        "ins_buy_owners_60d": df_buy_owners,
        "ins_cluster_buy_60d": df_cluster,
        "ins_csuite_buy_60d": df_csuite_buy,
        "ins_net_dollar_to_dv_90d": df_net_dv,
        "ins_dip_cluster_buy": df_dip_cluster,
        "ins_csuite_dump_60d": df_csuite_dump,
        "ins_officer_fresh_buy_decay": df_fresh_decay,
    }


# ---------------------------------------------------------------------------
# 3. Earnings Consensus SUE & Causal Calendar Features (fg_sue)
# ---------------------------------------------------------------------------

def build_earnings_sue_features(
    earnings_df: pd.DataFrame,
    calendar_dates: list[date],
    symbols: list[str],
    *,
    cutoff_date: date | None = None,
) -> dict[str, pd.DataFrame]:
    """Build strictly PIT Wall Street consensus SUE features (`effective_date = next_td(date)`).

    Split-invariant relative surprise `(eps - eps_consensus) / (|eps_consensus| + 0.10)` prevents
    retroactive/forward split jumps from distorting rolling 8-quarter SUE dispersion.
    """
    n_td = len(calendar_dates)
    n_sym = len(symbols)
    sym_to_idx = {s: i for i, s in enumerate(symbols)}
    cal_index = pd.DatetimeIndex(pd.to_datetime(calendar_dates), name="date")

    sue_raw_mat = np.full((n_td, n_sym), np.nan, dtype=np.float32)
    sue_std_mat = np.full((n_td, n_sym), np.nan, dtype=np.float32)
    sue_decay_mat = np.full((n_td, n_sym), np.nan, dtype=np.float32)
    sue_low_an_mat = np.full((n_td, n_sym), np.nan, dtype=np.float32)
    beat_streak_mat = np.full((n_td, n_sym), np.nan, dtype=np.float32)
    log_an_mat = np.full((n_td, n_sym), np.nan, dtype=np.float32)
    cycle_win_mat = np.full((n_td, n_sym), np.nan, dtype=np.float32)

    from us_data_hub.v1.pit_common import build_symbol_alias_map, canonicalize_symbol_series

    alias_map = build_symbol_alias_map(symbols)
    canon_sym = canonicalize_symbol_series(earnings_df["symbol"].astype(str), alias_map, set(symbols))
    sub = earnings_df.assign(symbol=canon_sym)
    sub = sub[sub["symbol"].isin(sym_to_idx)].copy()
    sub["_ed"] = sub["date"].map(_to_date)
    sub = sub.dropna(subset=["_ed", "eps", "eps_consensus"])
    if cutoff_date is not None:
        sub = sub[sub["_ed"] <= cutoff_date]
    sub["eps"] = pd.to_numeric(sub["eps"], errors="coerce")
    sub["eps_consensus"] = pd.to_numeric(sub["eps_consensus"], errors="coerce")
    sub["analysts"] = pd.to_numeric(sub["analysts"], errors="coerce").fillna(0.0).clip(lower=0.0)
    sub = sub.dropna(subset=["eps", "eps_consensus"])
    sub = sub.sort_values(["symbol", "_ed"]).drop_duplicates(subset=["symbol", "_ed"], keep="last")

    for sym, grp in sub.groupby("symbol", sort=False):
        j = sym_to_idx[sym]
        hist_sue: list[float] = []
        streak = 0
        events: list[tuple[int, float, float, float, float]] = []

        for ed, eps, cons, an in zip(
            grp["_ed"].to_numpy(),
            grp["eps"].to_numpy(dtype=np.float64),
            grp["eps_consensus"].to_numpy(dtype=np.float64),
            grp["analysts"].to_numpy(dtype=np.float64),
        ):
            eff_idx = next_td_strictly_after(ed, calendar_dates)
            if eff_idx >= n_td:
                continue
            raw = float(np.clip((eps - cons) / (abs(cons) + 0.10), -5.0, 5.0))
            hist_sue.append(raw)
            if len(hist_sue) > 8:
                hist_sue = hist_sue[-8:]
            if len(hist_sue) >= 3:
                sd = float(np.std(hist_sue, ddof=1))
                std_val = float(np.clip(raw / (sd + 0.05), -5.0, 5.0))
            else:
                std_val = float(np.clip(raw / 0.25, -5.0, 5.0))

            if eps > cons + 1e-6:
                streak = min(streak + 1, 8) if streak > 0 else 1
            elif eps < cons - 1e-6:
                streak = max(streak - 1, -8) if streak < 0 else -1
            else:
                streak = 0
            events.append((eff_idx, raw, std_val, float(streak), float(an)))

        if not events:
            continue

        for k, (eff_i, raw, std_val, st_val, an_val) in enumerate(events):
            next_eff = events[k + 1][0] if (k + 1) < len(events) else n_td
            if next_eff <= eff_i:
                continue
            days = np.arange(next_eff - eff_i, dtype=np.float64)
            decay = std_val * np.exp(-days / 40.0)
            low_an = decay / np.log(2.0 + an_val)
            cyc = np.exp(-np.abs(days - 63.0) / 10.0)

            sue_raw_mat[eff_i:next_eff, j] = raw
            sue_std_mat[eff_i:next_eff, j] = std_val
            sue_decay_mat[eff_i:next_eff, j] = decay.astype(np.float32)
            sue_low_an_mat[eff_i:next_eff, j] = low_an.astype(np.float32)
            beat_streak_mat[eff_i:next_eff, j] = st_val
            log_an_mat[eff_i:next_eff, j] = float(np.log1p(an_val))
            cycle_win_mat[eff_i:next_eff, j] = cyc.astype(np.float32)

    return {
        "sue_raw": pd.DataFrame(sue_raw_mat, index=cal_index, columns=symbols),
        "sue_std_8q": pd.DataFrame(sue_std_mat, index=cal_index, columns=symbols),
        "sue_decay_40d": pd.DataFrame(sue_decay_mat, index=cal_index, columns=symbols),
        "sue_low_analyst_boost": pd.DataFrame(sue_low_an_mat, index=cal_index, columns=symbols),
        "earn_beat_streak": pd.DataFrame(beat_streak_mat, index=cal_index, columns=symbols),
        "log_analysts": pd.DataFrame(log_an_mat, index=cal_index, columns=symbols),
        "earn_cycle_window_d1": pd.DataFrame(cycle_win_mat, index=cal_index, columns=symbols),
    }


# ---------------------------------------------------------------------------
# 4. Trade-Count Microstructure Features (fg_tradesize) — Strictly D-1
# ---------------------------------------------------------------------------

def build_tradesize_features_from_wide(
    dv_wide: pd.DataFrame,
    tc_wide: pd.DataFrame,
    adj_ret_wide: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Compute strictly D-1 lagged average-trade-size microstructure features."""
    valid_tc = tc_wide.where(tc_wide > 0)
    ats = (dv_wide / valid_tc).where(dv_wide > 0)
    log_ats = np.log1p(ats.clip(lower=0.0))

    ats_5 = ats.rolling(5, min_periods=3).mean()
    ats_20 = ats.rolling(20, min_periods=10).mean()
    ats_60 = ats.rolling(60, min_periods=20).mean()

    dv_5 = dv_wide.rolling(5, min_periods=3).mean()
    dv_60 = dv_wide.rolling(60, min_periods=20).mean()

    tc_5 = tc_wide.rolling(5, min_periods=3).mean()
    tc_60 = tc_wide.rolling(60, min_periods=20).mean()

    ats_ratio_5_60 = np.log((ats_5 + 1.0) / (ats_60 + 1.0)).clip(-3.0, 3.0)
    dv_ratio_5_60 = np.log((dv_5 + 1.0) / (dv_60 + 1.0)).clip(-3.0, 3.0)
    tc_surge_5_60 = np.log((tc_5 + 1.0) / (tc_60 + 1.0)).clip(-3.0, 3.0)
    retail_frenzy = (dv_ratio_5_60 - ats_ratio_5_60).clip(-3.0, 3.0)

    # Rolling 20d correlation between log(avg_trade_dollar) and adjusted daily return
    ret_c = adj_ret_wide.clip(-0.30, 0.30)
    ats_ret_corr = log_ats.rolling(20, min_periods=12).corr(ret_c).clip(-1.0, 1.0)

    # Strictly shift(1) so date D only uses kline data up to D-1
    return {
        "ats_log_20d": np.log1p(ats_20.clip(lower=0.0)).shift(1).astype(np.float32),
        "ats_ratio_5_60": ats_ratio_5_60.shift(1).astype(np.float32),
        "ats_ret_corr_20d": ats_ret_corr.shift(1).astype(np.float32),
        "retail_frenzy_flag": retail_frenzy.shift(1).astype(np.float32),
        "trade_count_surge_5_60": tc_surge_5_60.shift(1).astype(np.float32),
    }


# ---------------------------------------------------------------------------
# 5. One-Sided Tail Quality Veto (Non-Penalizing for High-Valuation AI Growth)
# ---------------------------------------------------------------------------

def build_one_sided_quality_veto(
    stage3_panel: pd.DataFrame,
    treasury_macro_d1: pd.DataFrame,
    *,
    wide_univ_mask: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Construct one-sided tail fragility score & quality veto from Stage-3 PIT SEC fundamentals.

    High-valuation profitable AI growth stocks receive `pit_fragile_score == 0.0` (zero penalty).
    Only companies simultaneously in the worst market tails across cash flow, margins, margin
    stability, accruals quality, and rising leverage receive positive fragility scores.
    When ``wide_univ_mask`` (or ``in_univ`` column) is provided, cross-sectional percentile ranks
    are computed strictly on active PIT universe members per date via ``pit_cs_rank_pct``.
    """
    from us_data_hub.v1.pit_common import pit_cs_rank_pct

    cols_needed = [
        "date",
        "symbol",
        "pit_fcf_to_assets",
        "pit_accruals_quality",
        "pit_op_margin_ttm",
        "pit_gross_margin_stability",
        "pit_leverage_delta",
    ]
    extra_cols = ["in_univ"] if "in_univ" in stage3_panel.columns else []
    df = stage3_panel[cols_needed + extra_cols].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    active_mask: pd.Series | None = None
    if wide_univ_mask is not None and not wide_univ_mask.empty:
        um = wide_univ_mask.copy()
        um.index = pd.to_datetime(um.index).normalize()
        um_s = um.stack()
        um_s.index.names = ["date", "symbol"]
        mi = pd.MultiIndex.from_arrays([df["date"], df["symbol"].astype(str)], names=["date", "symbol"])
        active_mask = um_s.reindex(mi).fillna(False).astype(bool).reset_index(drop=True)
    elif "in_univ" in df.columns:
        active_mask = df["in_univ"].fillna(False).astype(bool).reset_index(drop=True)

    # Cross-sectional percentile ranks per date strictly within PIT active universe via pit_cs_rank_pct
    rank_cols = [
        "pit_fcf_to_assets",
        "pit_accruals_quality",
        "pit_op_margin_ttm",
        "pit_gross_margin_stability",
        "pit_leverage_delta",
    ]
    pct_by_col: dict[str, pd.Series] = {}
    for rc in rank_cols:
        arr = np.full(len(df), np.nan, dtype=np.float64)
        for _, idxs in df.groupby("date", sort=False).indices.items():
            idx_arr = np.asarray(idxs, dtype=np.int64)
            sub_s = df[rc].iloc[idx_arr]
            sub_m = active_mask.iloc[idx_arr] if active_mask is not None else None
            arr[idx_arr] = pit_cs_rank_pct(sub_s, active_mask=sub_m).to_numpy(dtype=np.float64)
        pct_by_col[rc] = pd.Series(arr, index=df.index, dtype=np.float64)

    pct_fcf = pct_by_col["pit_fcf_to_assets"]
    pct_acc = pct_by_col["pit_accruals_quality"]
    pct_opm = pct_by_col["pit_op_margin_ttm"]
    pct_gms = pct_by_col["pit_gross_margin_stability"]
    pct_lev = pct_by_col["pit_leverage_delta"]

    f1 = ((pct_fcf < 0.15) & (df["pit_fcf_to_assets"] < 0.0)).astype(np.float32)
    f2 = ((pct_opm < 0.15) & (df["pit_op_margin_ttm"] < 0.0)).astype(np.float32)
    f3 = (pct_gms < 0.15).astype(np.float32)
    f4 = (pct_acc < 0.15).astype(np.float32)
    f5 = ((pct_lev > 0.85) & (df["pit_leverage_delta"] > 0.02)).astype(np.float32)

    fragile = (f1 + f2 + f3 + f4 + f5).astype(np.float32)
    veto = (fragile >= 3.0).astype(np.float32)

    rate_shock = treasury_macro_d1["d_ust2y_20d"].reindex(df["date"]).to_numpy(dtype=np.float32)
    rate_shock_pos = np.where(np.isfinite(rate_shock), np.maximum(rate_shock, 0.0), 0.0)
    interact = (fragile.to_numpy(dtype=np.float32) * rate_shock_pos).astype(np.float32)

    return pd.DataFrame(
        {
            "date": df["date"],
            "symbol": df["symbol"],
            "pit_fragile_score": fragile,
            "pit_quality_veto": veto,
            "pit_fragile_x_rate_shock": interact,
        }
    )


# ---------------------------------------------------------------------------
# 6. Causal Forward Split Adjustment & Survivorship-Bias-Free Mid-Cap Probe
# ---------------------------------------------------------------------------

def apply_causal_split_adjustment(
    raw_open: pd.DataFrame,
    raw_close: pd.DataFrame,
    splits_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply strictly causal forward cumulative split multiplier to unadjusted OHLC.

    On split date `t_split` with `ratio = numerator / denominator` (e.g. 10.0 for 10:1 split),
    `cum_factor` multiplies by `ratio` on `t_split` and all subsequent days.
    Then `adj_price(t) = raw_price(t) * cum_factor(t)` is 100% causal (never looks at future splits)
    and cancels splits identically in any return ratio `adj(t2) / adj(t1)`.
    """
    idx = raw_close.index
    cols = raw_close.columns
    sym_set = set(cols)
    factor = np.ones((len(idx), len(cols)), dtype=np.float64)
    date_to_pos = {d.date(): i for i, d in enumerate(idx)}
    sym_to_pos = {s: j for j, s in enumerate(cols)}

    sp = splits_df[splits_df["symbol"].isin(sym_set)].copy()
    if len(sp) > 0:
        sp["_d"] = sp["date"].map(_to_date)
        sp = sp.dropna(subset=["_d", "numerator", "denominator"])
        sp["ratio"] = pd.to_numeric(sp["numerator"], errors="coerce") / pd.to_numeric(
            sp["denominator"], errors="coerce"
        )
        sp = sp[np.isfinite(sp["ratio"]) & (sp["ratio"] > 0.0) & (sp["ratio"] != 1.0)]
        cal_dates = [d.date() for d in idx]
        for sym, d_val, ratio in zip(sp["symbol"], sp["_d"], sp["ratio"]):
            pos = date_to_pos.get(d_val)
            if pos is None:
                pos = bisect.bisect_left(cal_dates, d_val)
            if 0 < pos < len(idx):
                factor[pos, sym_to_pos[sym]] *= float(ratio)

    cum_factor = np.cumprod(factor, axis=0)
    adj_open = pd.DataFrame(raw_open.to_numpy(dtype=np.float64) * cum_factor, index=idx, columns=cols)
    adj_close = pd.DataFrame(raw_close.to_numpy(dtype=np.float64) * cum_factor, index=idx, columns=cols)
    return adj_open, adj_close


def is_eligible_common_stock_symbol(symbol: str, company_name: str | None, is_etf: bool | None) -> bool:
    """Static instrument-type filter (ZERO survivorship bias: never uses isActivelyTrading or Q-suffix).

    Note: Suffix 'Q' (Chapter 11 bankruptcy) is NEVER excluded because AlphaPilot retroactively
    renames delisted bankrupt common stocks (e.g. SIVBQ) across their entire pre-bankruptcy history.
    """
    if is_etf is True:
        return False
    if not symbol or not isinstance(symbol, str):
        return False
    if any(ch in symbol for ch in (".", "-", "/", "^", "$", " ")):
        return False
    if len(symbol) >= 5 and symbol[-1] in ("W", "R", "U"):
        return False
    if company_name and isinstance(company_name, str) and _NON_COMMON_NAME_RE.search(company_name):
        return False
    return True


def compute_delisting_aware_fwd_open(
    adj_open: pd.DataFrame,
    adj_close: pd.DataFrame,
    raw_close: pd.DataFrame,
    horizons: tuple[int, ...] = (5, 10, 20, 40),
    *,
    distress_haircut: float = 0.70,
    active_tail_buffer: int = 5,
) -> tuple[dict[int, pd.DataFrame], dict[str, int]]:
    """Compute forward open returns `open(t+1+k)/open(t+1) - 1` with CRSP/Shumway delisting settlement.

    For permanently delisted stocks (`t_last < T - active_tail_buffer`), any date `t` where entry
    at `t+1` is valid (`adj_open(t+1)` finite) but `t+1+k > t_last` is settled at:
      - `distress_haircut * adj_close(t_last)` if distress delisting (`raw_close(t_last) < $5.0`
        or 5d pre-delist drop `< -40%`), else
      - `adj_close(t_last)` (e.g. cash M&A buyout such as TWTR/HZNP/ABMD).
    """
    o_arr = adj_open.to_numpy(dtype=np.float64)
    c_arr = adj_close.to_numpy(dtype=np.float64)
    rc_arr = raw_close.to_numpy(dtype=np.float64)
    n_td, n_sym = o_arr.shape

    out_mats: dict[int, np.ndarray] = {}
    for k in horizons:
        mat = np.full((n_td, n_sym), np.nan, dtype=np.float64)
        if n_td > k + 1:
            entry = o_arr[1 : n_td - k, :]
            exit_px = o_arr[1 + k : n_td, :]
            valid = np.isfinite(entry) & (entry > 0.0) & np.isfinite(exit_px) & (exit_px > 0.0)
            mat[: n_td - k - 1, :] = np.where(valid, exit_px / np.where(valid, entry, 1.0) - 1.0, np.nan)
        out_mats[k] = mat

    n_delisted_settled = 0
    n_distress_delisted = 0
    rows_settled_total = 0

    for j in range(n_sym):
        valid_c = np.where(np.isfinite(c_arr[:, j]) & (c_arr[:, j] > 0.0))[0]
        if len(valid_c) == 0:
            continue
        t_last = int(valid_c[-1])
        # Only settle permanently delisted stocks (strictly before end-of-dataset tail)
        if t_last >= n_td - active_tail_buffer:
            continue

        last_adj_c = c_arr[t_last, j]
        last_raw_c = rc_arr[t_last, j]
        prev_idx = int(valid_c[max(0, len(valid_c) - 6)])
        prev_adj_c = c_arr[prev_idx, j]
        drop_5d = (last_adj_c / prev_adj_c - 1.0) if (np.isfinite(prev_adj_c) and prev_adj_c > 0.0) else 0.0
        is_distress = bool((np.isfinite(last_raw_c) and last_raw_c < 5.0) or (drop_5d < -0.40))
        settle_px = last_adj_c * (distress_haircut if is_distress else 1.0)

        sym_settled_any = False
        for k in horizons:
            mat = out_mats[k]
            # Dates `t` with entry `t+1 <= t_last` and exit `t+1+k > t_last`
            t_start = max(0, t_last - k)
            t_end = min(t_last - 1, n_td - 2)
            for t in range(t_start, t_end + 1):
                if np.isfinite(mat[t, j]):
                    continue
                entry_px = o_arr[t + 1, j]
                if np.isfinite(entry_px) and entry_px > 0.0:
                    mat[t, j] = settle_px / entry_px - 1.0
                    sym_settled_any = True
                    rows_settled_total += 1
        if sym_settled_any:
            n_delisted_settled += 1
            if is_distress:
                n_distress_delisted += 1

    res = {
        k: pd.DataFrame(
            np.clip(out_mats[k], -0.99, 5.0).astype(np.float32),
            index=adj_open.index,
            columns=adj_open.columns,
        )
        for k in horizons
    }
    stats = {
        "n_delisted_symbols_settled": n_delisted_settled,
        "n_distress_delisted_symbols": n_distress_delisted,
        "rows_settled_across_horizons": rows_settled_total,
    }
    return res, stats


def compute_is_factor_ic(
    panel: pd.DataFrame,
    feature_cols: list[str],
    label_col: str = "fwd_open_5",
    *,
    is_start: str = "2018-01-01",
    is_end: str = "2022-12-31",
) -> dict[str, dict[str, float]]:
    """Compute cross-sectional Spearman Rank IC strictly inside IS (2018-2022)."""
    sub = panel[(panel["date"] >= pd.Timestamp(is_start)) & (panel["date"] <= pd.Timestamp(is_end))]
    out: dict[str, dict[str, float]] = {}
    for f in feature_cols:
        if f not in sub.columns:
            continue
        tmp = sub[["date", f, label_col]].dropna()
        if len(tmp) < 500:
            out[f] = {"mean_ic": float("nan"), "icir": float("nan"), "n_days": 0, "coverage": 0.0}
            continue
        # Fast cross-sectional Spearman via per-date rank + Pearson
        r_f = tmp.groupby("date", sort=False)[f].rank()
        r_y = tmp.groupby("date", sort=False)[label_col].rank()
        tmp2 = pd.DataFrame({"date": tmp["date"].to_numpy(), "rf": r_f.to_numpy(), "ry": r_y.to_numpy()})
        g = tmp2.groupby("date", sort=False)
        n = g["rf"].count()
        valid_dates = n[n >= 30].index
        if len(valid_dates) < 20:
            out[f] = {"mean_ic": float("nan"), "icir": float("nan"), "n_days": int(len(valid_dates)), "coverage": 0.0}
            continue
        tmp2 = tmp2[tmp2["date"].isin(valid_dates)]
        ics = tmp2.groupby("date", sort=False).apply(
            lambda x: float(np.corrcoef(x["rf"], x["ry"])[0, 1]) if np.std(x["rf"]) > 0 and np.std(x["ry"]) > 0 else np.nan,
            include_groups=False,
        ).dropna()
        mean_ic = float(ics.mean()) if len(ics) > 0 else float("nan")
        std_ic = float(ics.std(ddof=1)) if len(ics) > 1 else float("nan")
        icir = float(mean_ic / std_ic * np.sqrt(252.0)) if (np.isfinite(std_ic) and std_ic > 1e-9) else float("nan")
        cov = float(sub[f].notna().mean())
        out[f] = {
            "mean_ic": round(mean_ic, 6),
            "icir": round(icir, 4) if np.isfinite(icir) else float("nan"),
            "n_days": int(len(ics)),
            "coverage": round(cov, 4),
        }
    return out


# ---------------------------------------------------------------------------
# 7. Full Pipeline Orchestrator (Isolated Output to Stage-4 Directory)
# ---------------------------------------------------------------------------

def run_stage4_alphapilot_pipeline(
    stage4_dir: Path | str | None = None,
    apex_cache_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Execute full Stage-4 AlphaPilot feature build, mid-cap probe, and PIT audit."""
    out_dir = Path(stage4_dir).expanduser() if stage4_dir else DEFAULT_STAGE4_DIR
    raw_dir = out_dir / "raw"
    apex_dir = Path(apex_cache_dir).expanduser() if apex_cache_dir else DEFAULT_APEX_CACHE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load read-only existing US Apex calendar & universe
    apex_keys = pd.read_parquet(
        apex_dir / "us_apex_panel.parquet",
        columns=["date", "symbol", "close", "fwd_open_5", "fwd_open_10", "fwd_open_20"],
    )
    apex_keys["date"] = pd.to_datetime(apex_keys["date"])
    wide_close_apex = pd.read_parquet(apex_dir / "wide_close.parquet")
    wide_vol_apex = pd.read_parquet(apex_dir / "wide_vol.parquet")
    wide_close_apex.index = pd.to_datetime(wide_close_apex.index)
    wide_vol_apex.index = pd.to_datetime(wide_vol_apex.index)

    calendar_ts = sorted(apex_keys["date"].unique())
    calendar_dates = [pd.Timestamp(t).date() for t in calendar_ts]
    cal_index = pd.DatetimeIndex(calendar_ts, name="date")
    apex_symbols = sorted(apex_keys["symbol"].unique().tolist())

    # 2. Load raw AlphaPilot tables
    treasury_df = pd.concat(
        [pd.read_parquet(p) for p in sorted((raw_dir / "treasury_1d_us").glob("*.parquet"))],
        ignore_index=True,
    )
    macro_df = pd.concat(
        [pd.read_parquet(p) for p in sorted((raw_dir / "macro_1d_us").glob("*.parquet"))],
        ignore_index=True,
    )
    insider_df = pd.concat(
        [pd.read_parquet(p) for p in sorted((raw_dir / "insider_us").glob("*.parquet"))],
        ignore_index=True,
    )
    earnings_df = pd.read_parquet(raw_dir / "earnings_us.parquet")
    splits_df = pd.read_parquet(raw_dir / "splits_us.parquet")
    profile_df = pd.read_parquet(raw_dir / "profile_us.parquet")

    # 3. Macro timestamp audit + Treasury/Macro D-1 panel
    macro_audit = audit_macro_timestamps(macro_df)
    mkt_tm_d1 = build_treasury_macro_d1(treasury_df, macro_df, calendar_dates)
    mkt_tm_path = out_dir / "market_treasury_macro_d1.parquet"
    if not mkt_tm_path.exists():
        mkt_tmp = mkt_tm_path.with_suffix(".parquet.tmp")
        mkt_tm_d1.to_parquet(mkt_tmp)
        os.replace(mkt_tmp, mkt_tm_path)

    # 4. Build D-1 ADV20 & 60d drawdown for Apex symbols (from read-only wide_close/vol)
    wc_a = wide_close_apex.reindex(index=cal_index, columns=apex_symbols)
    wv_a = wide_vol_apex.reindex(index=cal_index, columns=apex_symbols)
    adv20_d1 = (wc_a * wv_a).rolling(20, min_periods=10).mean().shift(1)
    dd60_d1 = (wc_a / wc_a.rolling(60, min_periods=20).max() - 1.0).shift(1)

    # 5. Build fg_insider & fg_sue on Apex universe
    fg_insider = build_insider_features(
        insider_df,
        calendar_dates,
        apex_symbols,
        adv20_d1_wide=adv20_d1,
        drawdown60_d1_wide=dd60_d1,
    )
    fg_sue = build_earnings_sue_features(earnings_df, calendar_dates, apex_symbols)

    # 6. Load kline/1d/us for Apex symbols (for fg_tradesize) AND full universe (for mid-cap probe)
    kline_files = sorted((raw_dir / "kline_1d_us").glob("*.parquet"))
    apex_sym_set = set(apex_symbols)

    # First pass: extract Apex symbols kline + compute per-symbol liquidity candidates for mid-cap
    apex_kl_parts: list[pd.DataFrame] = []
    # For mid-cap: filter non-common instruments first (zero survivorship bias)
    prof_map = {
        str(r.symbol): (r.companyName, bool(r.isEtf) if pd.notna(r.isEtf) else False)
        for r in profile_df[["symbol", "companyName", "isEtf"]].itertuples(index=False)
    }

    cand_dv_max: dict[str, float] = {}
    for kf in kline_files:
        kdf = pd.read_parquet(
            kf,
            columns=["datetime", "coin", "open", "close", "volume", "trade_count", "vwap"],
        )
        kdf["date"] = pd.to_datetime(kdf["datetime"]).dt.normalize()
        # Keep apex rows
        a_sub = kdf[kdf["coin"].isin(apex_sym_set)][
            ["date", "coin", "close", "volume", "trade_count", "vwap"]
        ]
        apex_kl_parts.append(a_sub)
        # Track max daily dollar volume per symbol to prune micro-caps (< $5M ever) cleanly
        dv_col = np.where(
            np.isfinite(kdf["vwap"]) & (kdf["vwap"] > 0),
            kdf["vwap"] * kdf["volume"],
            kdf["close"] * kdf["volume"],
        )
        kdf_dv = pd.DataFrame({"coin": kdf["coin"], "dv": dv_col, "close": kdf["close"]})
        # A symbol can only ever pass ADV60 >= $25M & close >= $10 if its 90th pct dv >= $15M
        q_dv = kdf_dv.groupby("coin", sort=False)["dv"].quantile(0.85)
        for sym, val in q_dv.items():
            if np.isfinite(val) and val > cand_dv_max.get(sym, 0.0):
                cand_dv_max[sym] = float(val)

    apex_kl = pd.concat(apex_kl_parts, ignore_index=True).drop_duplicates(
        subset=["date", "coin"], keep="last"
    )
    apex_kl["dv"] = np.where(
        np.isfinite(apex_kl["vwap"]) & (apex_kl["vwap"] > 0),
        apex_kl["vwap"] * apex_kl["volume"],
        apex_kl["close"] * apex_kl["volume"],
    )
    dv_wide_a = apex_kl.pivot(index="date", columns="coin", values="dv").reindex(
        index=cal_index, columns=apex_symbols
    )
    tc_wide_a = apex_kl.pivot(index="date", columns="coin", values="trade_count").reindex(
        index=cal_index, columns=apex_symbols
    )
    adj_ret_a = wc_a.pct_change(fill_method=None)
    fg_tradesize = build_tradesize_features_from_wide(dv_wide_a, tc_wide_a, adj_ret_a)

    # 7. One-sided quality veto from Stage-3 panel (strictly PIT-masked to active apex_keys universe per date)
    s3_panel = pd.read_parquet(apex_dir / "stage3_orthogonal_panel.parquet")
    univ_mask_df = (
        apex_keys[["date", "symbol"]]
        .assign(_in=True)
        .drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="_in")
        .reindex(index=cal_index, columns=apex_symbols)
        .fillna(False)
        .astype(bool)
    )
    qv_df = build_one_sided_quality_veto(s3_panel, mkt_tm_d1, wide_univ_mask=univ_mask_df)

    # 8. Assemble stage4_stock_orth_panel.parquet aligned strictly to us_apex_panel (date, symbol)
    def _melt_dict(d: dict[str, pd.DataFrame], base_idx: pd.MultiIndex) -> pd.DataFrame:
        cols_out: dict[str, np.ndarray] = {}
        for cname, wdf in d.items():
            s = wdf.stack(future_stack=True)
            s.index.names = ["date", "symbol"]
            cols_out[cname] = s.reindex(base_idx).to_numpy(dtype=np.float32)
        return pd.DataFrame(cols_out)

    base_mi = pd.MultiIndex.from_frame(apex_keys[["date", "symbol"]])
    part_ins = _melt_dict(fg_insider, base_mi)
    part_sue = _melt_dict(fg_sue, base_mi)
    part_ts = _melt_dict(fg_tradesize, base_mi)

    stage4_panel = pd.concat(
        [apex_keys[["date", "symbol"]].reset_index(drop=True), part_ins, part_sue, part_ts],
        axis=1,
    )
    stage4_panel = stage4_panel.merge(qv_df, on=["date", "symbol"], how="left")
    stage4_path = out_dir / "stage4_stock_orth_panel.parquet"
    if not stage4_path.exists():
        s4_tmp = stage4_path.with_suffix(".parquet.tmp")
        stage4_panel.to_parquet(s4_tmp, index=False)
        os.replace(s4_tmp, stage4_path)

    # 9. PIT Audit: same_day_match == 0.0 & truncation invariance == 0.0
    # 9a. Insider same-day leak check (sample 100 filings on trading days)
    cal_set = set(calendar_dates)
    ins_audit = insider_df[
        insider_df["symbol"].isin(apex_sym_set) & (insider_df["code"] == "P")
    ].copy()
    ins_audit["_fd"] = ins_audit["filing_date"].map(_to_date)
    ins_audit = ins_audit[ins_audit["_fd"].isin(cal_set)].head(500)
    # Check truncation invariance at cutoff = 2022-06-30 on 20 active symbols
    cutoff_test = date(2022, 6, 30)
    test_syms = [s for s in ["AAPL", "NVDA", "MSFT", "AMD", "META", "AMZN", "TSLA", "JPM", "XOM", "AA"] if s in apex_sym_set]
    cal_trunc = [d for d in calendar_dates if d <= cutoff_test]
    trunc_n = len(cal_trunc)

    tm_trunc = build_treasury_macro_d1(treasury_df, macro_df, cal_trunc, cutoff_date=cutoff_test)
    tm_diff = float(
        np.nanmax(
            np.abs(
                mkt_tm_d1.iloc[:trunc_n].to_numpy(dtype=np.float64)
                - tm_trunc.to_numpy(dtype=np.float64)
            )
        )
    )
    if np.isnan(tm_diff):
        tm_diff = 0.0

    ins_trunc = build_insider_features(
        insider_df,
        cal_trunc,
        test_syms,
        adv20_d1_wide=adv20_d1.iloc[:trunc_n][test_syms],
        drawdown60_d1_wide=dd60_d1.iloc[:trunc_n][test_syms],
        cutoff_date=cutoff_test,
    )
    ins_diffs = []
    for k in FG_INSIDER_COLS:
        a = fg_insider[k].iloc[:trunc_n][test_syms].to_numpy(dtype=np.float64)
        b = ins_trunc[k].to_numpy(dtype=np.float64)
        d_val = np.nanmax(np.abs(a - b))
        ins_diffs.append(0.0 if np.isnan(d_val) else float(d_val))
    ins_trunc_diff = max(ins_diffs)

    sue_trunc = build_earnings_sue_features(earnings_df, cal_trunc, test_syms, cutoff_date=cutoff_test)
    sue_diffs = []
    for k in FG_SUE_COLS:
        a = fg_sue[k].iloc[:trunc_n][test_syms].to_numpy(dtype=np.float64)
        b = sue_trunc[k].to_numpy(dtype=np.float64)
        both = np.isfinite(a) & np.isfinite(b)
        mismatch_nan = int((np.isfinite(a) != np.isfinite(b)).sum())
        d_val = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
        sue_diffs.append(d_val + float(mismatch_nan))
    sue_trunc_diff = max(sue_diffs)

    ts_trunc = build_tradesize_features_from_wide(
        dv_wide_a.iloc[:trunc_n][test_syms],
        tc_wide_a.iloc[:trunc_n][test_syms],
        adj_ret_a.iloc[:trunc_n][test_syms],
    )
    ts_diffs = []
    for k in FG_TRADESIZE_COLS:
        a = fg_tradesize[k].iloc[:trunc_n][test_syms].to_numpy(dtype=np.float64)
        b = ts_trunc[k].to_numpy(dtype=np.float64)
        both = np.isfinite(a) & np.isfinite(b)
        mismatch_nan = int((np.isfinite(a) != np.isfinite(b)).sum())
        d_val = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
        ts_diffs.append(d_val + float(mismatch_nan))
    ts_trunc_diff = max(ts_diffs)

    # Verify same_day_match == 0.0 for earnings (on earnings announcement date `d`, sue_raw must NOT jump on `d`, only on `next_td(d)`)
    same_day_violations = 0
    same_day_checked = 0
    earn_chk = earnings_df[earnings_df["symbol"].isin(test_syms)].copy()
    earn_chk["_ed"] = earn_chk["date"].map(_to_date)
    earn_chk = earn_chk.dropna(subset=["_ed", "eps", "eps_consensus"])
    cal_pos = {d: i for i, d in enumerate(calendar_dates)}
    for ed_val, sym_val in zip(earn_chk["_ed"], earn_chk["symbol"]):
        pos = cal_pos.get(ed_val)
        if pos is not None and pos > 0:
            prev_v = fg_sue["sue_raw"].iloc[pos - 1][sym_val]
            curr_v = fg_sue["sue_raw"].iloc[pos][sym_val]
            same_day_checked += 1
            if (np.isfinite(curr_v) and not np.isfinite(prev_v)) or (
                np.isfinite(curr_v) and np.isfinite(prev_v) and abs(curr_v - prev_v) > 1e-6
            ):
                same_day_violations += 1

    # 10. Cross-sectional Spearman correlation vs existing 81 US Apex + Stage-3 OptIV features (IS 2018-2022)
    apex_full = pd.read_parquet(apex_dir / "us_apex_panel.parquet")
    apex_full["date"] = pd.to_datetime(apex_full["date"])
    exclude_cols = {"date", "symbol", "open", "close", "fwd_open_1", "fwd_open_5", "fwd_open_10", "fwd_open_20", "fwd_open_40"}
    existing_feat_cols = [c for c in apex_full.columns if c not in exclude_cols]

    # Sample every 5th trading day in IS 2018-2022 for fast, exact cross-sectional Spearman matrix
    is_dates_all = sorted(
        apex_keys[(apex_keys["date"] >= "2018-01-01") & (apex_keys["date"] <= "2022-12-31")]["date"].unique()
    )
    sample_dates = set(is_dates_all[::5])
    s4_sub = stage4_panel[stage4_panel["date"].isin(sample_dates)].reset_index(drop=True)
    ap_sub = apex_full[apex_full["date"].isin(sample_dates)][["date", "symbol", *existing_feat_cols]].reset_index(drop=True)
    s3_opt_cols = [c for c in s3_panel.columns if c.startswith("opt_")]
    s3_sub = s3_panel[pd.to_datetime(s3_panel["date"]).isin(sample_dates)][["date", "symbol", *s3_opt_cols]].copy()
    s3_sub["date"] = pd.to_datetime(s3_sub["date"])

    merged_corr = s4_sub.merge(ap_sub, on=["date", "symbol"], how="inner").merge(
        s3_sub, on=["date", "symbol"], how="left"
    )
    compare_cols = existing_feat_cols + s3_opt_cols
    max_corr_by_feat: dict[str, dict[str, Any]] = {}
    for nf in STAGE4_STOCK_ORTH_COLS:
        if merged_corr[nf].nunique(dropna=True) <= 1:
            max_corr_by_feat[nf] = {"max_abs_spearman": 0.0, "most_correlated_with": None}
            continue
        r_nf = merged_corr.groupby("date", sort=False)[nf].rank()
        best_r = 0.0
        best_col = None
        for oc in compare_cols:
            r_oc = merged_corr.groupby("date", sort=False)[oc].rank()
            mask = r_nf.notna() & r_oc.notna()
            if mask.sum() < 500:
                continue
            cval = float(np.corrcoef(r_nf[mask], r_oc[mask])[0, 1])
            if np.isfinite(cval) and abs(cval) > abs(best_r):
                best_r = cval
                best_col = oc
        max_corr_by_feat[nf] = {
            "max_abs_spearman": round(abs(best_r), 4),
            "signed_spearman": round(best_r, 4),
            "most_correlated_with": best_col,
        }

    # 11. IS 2018-2022 Single-Factor IC on Core 745 Universe
    s4_with_y = stage4_panel.merge(
        apex_keys[["date", "symbol", "fwd_open_5", "fwd_open_10", "fwd_open_20"]],
        on=["date", "symbol"],
        how="inner",
    )
    is_ic_core_5d = compute_is_factor_ic(s4_with_y, list(STAGE4_STOCK_ORTH_COLS), "fwd_open_5")
    is_ic_core_20d = compute_is_factor_ic(s4_with_y, list(STAGE4_STOCK_ORTH_COLS), "fwd_open_20")

    # 12. Survivorship-Bias-Free Mid-Cap Expansion Probe (Top 1500, ADV60 >= $25M, close >= $10)
    cand_syms = sorted(
        sym
        for sym, dv_q in cand_dv_max.items()
        if dv_q >= 15_000_000.0
        and (
            sym in apex_sym_set
            or is_eligible_common_stock_symbol(
                sym,
                prof_map.get(sym, (None, False))[0],
                prof_map.get(sym, (None, False))[1],
            )
        )
    )
    cand_sym_set = set(cand_syms)

    # Load kline for candidate universe (2016..2026)
    kl_parts_mc: list[pd.DataFrame] = []
    for kf in kline_files:
        kdf = pd.read_parquet(
            kf,
            columns=["datetime", "coin", "open", "close", "volume", "trade_count", "vwap"],
        )
        kdf = kdf[kdf["coin"].isin(cand_sym_set)]
        kdf["date"] = pd.to_datetime(kdf["datetime"]).dt.normalize()
        kl_parts_mc.append(kdf[["date", "coin", "open", "close", "volume", "trade_count", "vwap"]])

    kl_mc = pd.concat(kl_parts_mc, ignore_index=True).drop_duplicates(
        subset=["date", "coin"], keep="last"
    )
    kl_mc["dv"] = np.where(
        np.isfinite(kl_mc["vwap"]) & (kl_mc["vwap"] > 0),
        kl_mc["vwap"] * kl_mc["volume"],
        kl_mc["close"] * kl_mc["volume"],
    )

    mc_cal_ts = sorted(d for d in kl_mc["date"].unique() if d >= pd.Timestamp("2016-01-01"))
    mc_cal_dates = [pd.Timestamp(t).date() for t in mc_cal_ts]
    mc_cal_idx = pd.DatetimeIndex(mc_cal_ts, name="date")

    raw_open_mc = kl_mc.pivot(index="date", columns="coin", values="open").reindex(index=mc_cal_idx, columns=cand_syms)
    raw_close_mc = kl_mc.pivot(index="date", columns="coin", values="close").reindex(index=mc_cal_idx, columns=cand_syms)
    dv_mc = kl_mc.pivot(index="date", columns="coin", values="dv").reindex(index=mc_cal_idx, columns=cand_syms)
    tc_mc = kl_mc.pivot(index="date", columns="coin", values="trade_count").reindex(index=mc_cal_idx, columns=cand_syms)

    # Strictly D-1 dynamic survivorship-bias-free universe mask
    adv60_med_d1 = dv_mc.rolling(60, min_periods=45).median().shift(1)
    raw_close_d1 = raw_close_mc.shift(1)
    elig_mask = (adv60_med_d1 >= 25_000_000.0) & (raw_close_d1 >= 10.0)
    # Rank by ADV60_D1 descending and keep Top 1500
    adv_rank = adv60_med_d1.where(elig_mask).rank(axis=1, ascending=False, method="first")
    univ_mask = elig_mask & (adv_rank <= 1500)

    # Causal forward split adjustment for momentum & forward open returns
    adj_open_mc, adj_close_mc = apply_causal_split_adjustment(raw_open_mc, raw_close_mc, splits_df)
    adj_ret_mc = adj_close_mc.pct_change(fill_method=None)

    # Build core features on expanded universe (strictly PIT / D-1)
    adv20_mc_d1 = dv_mc.rolling(20, min_periods=10).mean().shift(1)
    dd60_mc_d1 = (adj_close_mc / adj_close_mc.rolling(60, min_periods=20).max() - 1.0).shift(1)

    ins_mc = build_insider_features(
        insider_df,
        mc_cal_dates,
        cand_syms,
        adv20_d1_wide=adv20_mc_d1,
        drawdown60_d1_wide=dd60_mc_d1,
    )
    sue_mc = build_earnings_sue_features(earnings_df, mc_cal_dates, cand_syms)
    ts_mc = build_tradesize_features_from_wide(dv_mc, tc_mc, adj_ret_mc)

    # Core momentum & liquidity features (D-1 lagged)
    mom_20d_mc = (adj_close_mc / adj_close_mc.shift(20) - 1.0).shift(1).clip(-0.8, 3.0).astype(np.float32)
    mom_60d_mc = (adj_close_mc / adj_close_mc.shift(60) - 1.0).shift(1).clip(-0.9, 5.0).astype(np.float32)
    mom_126_21_mc = (adj_close_mc.shift(21) / adj_close_mc.shift(126) - 1.0).shift(1).clip(-0.9, 5.0).astype(np.float32)
    vol_20d_mc = adj_ret_mc.clip(-0.30, 0.30).rolling(20, min_periods=12).std().shift(1).astype(np.float32)
    log_adv60_mc = np.log1p(adv60_med_d1.clip(lower=0.0)).astype(np.float32)

    # Forward open labels with CRSP/Shumway delisting settlement (zero right-censoring bias!)
    fwd_open_map, delist_settle_stats = compute_delisting_aware_fwd_open(
        adj_open_mc,
        adj_close_mc,
        raw_close_mc,
        horizons=(5, 10, 20, 40),
        distress_haircut=0.70,
    )
    fwd_open_5_mc = fwd_open_map[5]
    fwd_open_10_mc = fwd_open_map[10]
    fwd_open_20_mc = fwd_open_map[20]
    fwd_open_40_mc = fwd_open_map[40]

    # Extract only rows where univ_mask is True & date >= 2017-01-01
    univ_sub = univ_mask.loc["2017-01-01":]
    row_i, col_j = np.where(univ_sub.to_numpy())
    offset = int(mc_cal_idx.get_loc(univ_sub.index[0]))
    full_i = row_i + offset

    mc_panel = pd.DataFrame(
        {
            "date": mc_cal_idx.to_numpy()[full_i],
            "symbol": np.asarray(cand_syms, dtype=object)[col_j],
            "in_core_745": np.isin(np.asarray(cand_syms, dtype=object)[col_j], list(apex_sym_set)),
            "raw_close_d1": raw_close_d1.to_numpy(dtype=np.float32)[full_i, col_j],
            "log_adv60_d1": log_adv60_mc.to_numpy(dtype=np.float32)[full_i, col_j],
            "mom_20d": mom_20d_mc.to_numpy(dtype=np.float32)[full_i, col_j],
            "mom_60d": mom_60d_mc.to_numpy(dtype=np.float32)[full_i, col_j],
            "mom_126_21": mom_126_21_mc.to_numpy(dtype=np.float32)[full_i, col_j],
            "vol_20d": vol_20d_mc.to_numpy(dtype=np.float32)[full_i, col_j],
            "fwd_open_5": fwd_open_5_mc.to_numpy(dtype=np.float32)[full_i, col_j],
            "fwd_open_10": fwd_open_10_mc.to_numpy(dtype=np.float32)[full_i, col_j],
            "fwd_open_20": fwd_open_20_mc.to_numpy(dtype=np.float32)[full_i, col_j],
            "fwd_open_40": fwd_open_40_mc.to_numpy(dtype=np.float32)[full_i, col_j],
        }
    )
    for d_dict in (ins_mc, sue_mc, ts_mc):
        for cname, wdf in d_dict.items():
            mc_panel[cname] = wdf.to_numpy(dtype=np.float32)[full_i, col_j]

    mc_path = out_dir / "midcap_expanded_panel.parquet"
    mc_tmp = mc_path.with_suffix(".parquet.tmp")
    mc_panel.to_parquet(mc_tmp, index=False)
    os.replace(mc_tmp, mc_path)

    # Check delisted representation in midcap_expanded_panel
    active_last_date = kl_mc["date"].max()
    last_seen = kl_mc.groupby("coin", sort=False)["date"].max()
    delisted_syms_set = set(last_seen[last_seen < (active_last_date - pd.Timedelta(days=30))].index)
    mc_unique_syms = set(mc_panel["symbol"].unique())
    delisted_in_mc = len(mc_unique_syms & delisted_syms_set)

    # Compare IS (2018-2022) factor IC: Core 745 vs Newly-Added Mid-Cap (~600-800 stocks)
    probe_feats = [
        "ins_buy_owners_60d",
        "ins_csuite_buy_60d",
        "ins_net_dollar_to_dv_90d",
        "sue_std_8q",
        "sue_decay_40d",
        "sue_low_analyst_boost",
        "earn_beat_streak",
        "ats_ratio_5_60",
        "ats_ret_corr_20d",
        "retail_frenzy_flag",
        "mom_20d",
        "mom_60d",
        "mom_126_21",
    ]
    ic_mc_core = compute_is_factor_ic(mc_panel[mc_panel["in_core_745"]], probe_feats, "fwd_open_5")
    ic_mc_new = compute_is_factor_ic(mc_panel[~mc_panel["in_core_745"]], probe_feats, "fwd_open_5")
    ic_mc_all = compute_is_factor_ic(mc_panel, probe_feats, "fwd_open_5")

    daily_cnt_all = mc_panel.groupby("date")["symbol"].nunique()
    daily_cnt_new = mc_panel[~mc_panel["in_core_745"]].groupby("date")["symbol"].nunique()

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "output_dir": str(out_dir),
        "artifacts": {
            "stage4_stock_orth_panel": str(stage4_path),
            "market_treasury_macro_d1": str(mkt_tm_path),
            "midcap_expanded_panel": str(mc_path),
        },
        "pit_audit": {
            "same_day_match": float(same_day_violations / max(same_day_checked, 1)),
            "same_day_violations": int(same_day_violations),
            "same_day_checked": int(same_day_checked),
            "truncation_invariance_max_diff": {
                "treasury_macro_d1": tm_diff,
                "fg_insider": ins_trunc_diff,
                "fg_sue": sue_trunc_diff,
                "fg_tradesize": ts_trunc_diff,
                "global_max_diff": max(tm_diff, ins_trunc_diff, sue_trunc_diff, ts_trunc_diff),
            },
            "macro_timestamp_forensics": macro_audit,
            "insider_alignment_rule": "effective_date = next_td_strictly_after(filing_date); transaction_date NEVER used",
            "earnings_alignment_rule": "effective_date = next_td_strictly_after(date); split-invariant relative SUE",
            "tradesize_alignment_rule": "strictly D-1 lagged (.shift(1)) from kline/1d/us",
            "index_members_used": False,
        },
        "stage4_panel_summary": {
            "rows": int(len(stage4_panel)),
            "n_dates": int(stage4_panel["date"].nunique()),
            "n_symbols": int(stage4_panel["symbol"].nunique()),
            "feature_cols": list(STAGE4_STOCK_ORTH_COLS),
        },
        "orthogonality_vs_81_and_optiv_is": max_corr_by_feat,
        "is_2018_2022_ic_core745_fwd5": is_ic_core_5d,
        "is_2018_2022_ic_core745_fwd20": is_ic_core_20d,
        "midcap_expansion_probe": {
            "rows": int(len(mc_panel)),
            "unique_symbols_total": int(len(mc_unique_syms)),
            "delisted_symbols_included": int(delisted_in_mc),
            "delisting_settlement_stats": delist_settle_stats,
            "q_suffix_bankrupt_symbols_included": int(sum(1 for s in mc_unique_syms if len(s) >= 5 and s.endswith("Q"))),
            "avg_daily_stocks_total": round(float(daily_cnt_all.mean()), 1),
            "avg_daily_stocks_new_midcap": round(float(daily_cnt_new.mean()), 1),
            "is_2018_2022_ic_core745_fwd5": ic_mc_core,
            "is_2018_2022_ic_new_midcap_fwd5": ic_mc_new,
            "is_2018_2022_ic_expanded_all_fwd5": ic_mc_all,
        },
    }

    report_path = out_dir / "pit_audit_report.json"
    rep_tmp = report_path.with_suffix(".json.tmp")
    rep_tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(rep_tmp, report_path)
    return report


if __name__ == "__main__":
    rep = run_stage4_alphapilot_pipeline()
    print(json.dumps(rep["pit_audit"]["truncation_invariance_max_diff"], indent=2))
    print("same_day_match:", rep["pit_audit"]["same_day_match"])
    print("midcap avg_daily_total:", rep["midcap_expansion_probe"]["avg_daily_stocks_total"],
          "new_midcap:", rep["midcap_expansion_probe"]["avg_daily_stocks_new_midcap"],
          "delisted_included:", rep["midcap_expansion_probe"]["delisted_symbols_included"])
