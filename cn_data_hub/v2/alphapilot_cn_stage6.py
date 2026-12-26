"""AlphaPilot Stage 6 China A-Share PIT Orthogonal Data Pipeline & Dynamic Theme Cluster (`dyn_v2`).

Strict Point-in-Time (PIT), Zero-Lookahead & Zero-OOS-Peek guarantees:
1. EXPLICIT BLACKLIST: `fundamentals/1d/cn` (forensically proven to contain same-day and
   pre-announcement changes + 81.8% missing `free_cash_flow_ttm`) and `metrics_ttm/cn`
   (survivorship-biased current-only snapshot missing delisted stocks `000005.SZ`/`600146.SH`)
   are strictly BLACKLISTED (`BLACKLISTED_CN_TABLES`). All fundamental features are built 100%
   from raw double-temporal `financials/cn` (`2016..2026`), `dividends/cn`, `splits/cn`, and
   `earnings/cn`.
2. STRICT BITEMPORAL TIMESTAMP GATES (aligned to HubStore `date == D` predicting `open(D+1) -> open(D+1+H)`):
   - `financials/cn` (all 27 items incl. `net_income_low/high`, `shareholders`, `operating_cash_flow`,
     `capex`, `recurring_net_income`, `rnd`, `debt`, `cash`, `shares_outstanding`, `share_capital`):
     strictly `effective_date = next_td_strictly_after(announced)`. Period `end` or same-day
     `announced <= D` is NEVER used. Valuation denominators use strictly `D-1` lagged `circ_mv`
     (`shift(1)`) and causal forward cumulative split multipliers (`splits/cn`).
   - `dividends/cn`: strictly `effective_date = next_td_strictly_after(announce_date)`. Rows with
     missing `announce_date` are dropped; unannounced `date` (ex-date) and `pay_date` are NEVER used.
   - `earnings/cn`: because `scheduled` and `rescheduled` lack independent announcement timestamps,
     they are NEVER exposed before actual disclosure `date`. Both `pit_disclosure_earliness` and
     `pit_disclosure_delayed_flag` take effect strictly at `effective_date = next_td_strictly_after(date)`.
   - `margin/1d/cn`: `trade_date == T` is published before next trading day open at
     `datetime = next_td(T) 00:00:00`. Row `D` strictly enforces `datetime.date <= D` AND
     `trade_date < D` (so `2024-01-02` row ONLY sees `trade_date <= 2023-12-29`).
   - `shares/cn` (broad ETF daily shares) & `treasury/1d/us`: strictly `available.date <= D` with
     `counted < D`, and US Treasury `effective_date = next_td_strictly_after(trade_date)`.
   - `dyn_v2` dynamic theme clusters (`fg_dyn_cluster_cn`): rebalance anchors every 20 trading days
     using ONLY `<= anchor` residual daily returns (market + size stripped) and `<= D` rolling metrics.
   - `popularity/cn` (`2025-12-22 .. 2026-12-24`, pure OOS): STRICTLY EXCLUDED from the 2019-2026
     main panel; audited separately in `popularity_1y_mechanism_audit.json`.
3. ZERO OOS PEEKING: Single-factor RankIC/ICIR & FWL orthogonal residual IC screening is hard-clamped
   to `IS: [2020-01-02, 2022-12-30]` with forward return exit dates strictly `<= 2022-12-30`.
4. DUAL-CUTOFF TRUNCATION INVARIANCE: Automated verification on `2021-06-30` and `2024-06-28`
   enforces `max_abs_diff == 0.0` across all stock and macro columns for all rows `<= cutoff`.

All raw downloads & outputs are written strictly under `~/.qlib/cn_opt_roadmap/stage6_alphapilot/`.
Production caches (`~/.qlib/hub_v2/`, `~/.qlib/cn_limit_lab_cache/`) are accessed strictly read-only.
"""
from __future__ import annotations

import bisect
import concurrent.futures
from datetime import date, datetime, timezone
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from cn_data_hub.v2.bitemporal import resolve_interval_membership
from cn_data_hub.v2.contract import SILVER_CSI300_INTERVALS_RELPATH
from cn_data_hub.v2.query import HubStore
from cn_data_hub.v2._alphapilot_cn_stage6_dyn_audit import (
    DUAL_CUTOFF_DATES,
    DYN_ANCHOR_STEP_TD,
    DYN_KNN_K,
    DYN_MAX_CLUSTER_SIZE,
    DYN_MIN_CLUSTER_SIZE,
    DYN_MIN_HISTORY_TD,
    FG_DYN_CLUSTER_CN_COLS,
    FWL_CONTROL_COLS,
    IS_END_DATE,
    IS_START_DATE,
    audit_popularity_1y_mechanism as _audit_popularity_1y_mechanism_impl,
    build_dyn_cluster_and_veto_cn_features,
    compute_cn_is_ic_and_fwl_audit,
)

ALPHAPILOT_BASE_URL = "https://data.alphapilot.tech"
DEFAULT_STAGE6_DIR = Path.home() / ".qlib/cn_opt_roadmap/stage6_alphapilot"
BLACKLISTED_CN_TABLES: tuple[str, ...] = ("fundamentals/1d/cn", "metrics_ttm/cn")

BROAD_ETF_BUCKETS: dict[str, tuple[str, ...]] = {
    "csi300": ("510300.SH", "159919.SZ"),
    "csi500": ("510500.SH",),
    "csi1000": ("512100.SH", "159845.SZ"),
    "star50": ("588000.SH",),
}

FG_PIT_CN_ORTH_COLS: tuple[str, ...] = (
    "pit_yjyg_mid_yoy",
    "pit_yjyg_loss_veto",
    "pit_yjyg_active_60d",
    "pit_holder_chg_qoq",
    "pit_avg_mv_per_holder_chg",
    "pit_fcf_yield_cn",
    "pit_fcf_conversion_cn",
    "pit_recurring_np_ratio",
    "pit_sloan_accruals_cn",
    "pit_rnd_intensity",
    "pit_rnd_yoy",
    "pit_net_debt_to_assets_cn",
    "pit_current_ratio_cn",
    "pit_share_dilution_yoy",
    "pit_div_yield_ttm_cn",
    "pit_div_continuity_3y",
    "pit_disclosure_earliness",
    "pit_disclosure_delayed_flag",
)

FG_MARGIN_CN_COLS: tuple[str, ...] = (
    "mrg_fin_to_mv",
    "mrg_fin_chg_5d",
    "mrg_fin_chg_20d",
    "mrg_buy_share_5d",
    "mrg_short_to_fin",
)

STAGE6_CN_STOCK_ORTH_COLS: tuple[str, ...] = (
    *FG_PIT_CN_ORTH_COLS,
    *FG_MARGIN_CN_COLS,
    *FG_DYN_CLUSTER_CN_COLS,
)

STAGE6_CN_REGIME_MACRO_COLS: tuple[str, ...] = (
    "cn_mrg_total_fin_bal",
    "cn_mrg_fin_chg_5d",
    "cn_mrg_fin_chg_20d",
    "cn_mrg_delev_z_60d",
    "cn_mrg_buy_share_5d",
    "cn_mrg_short_to_fin",
    "etf_csi300_flow_5d",
    "etf_csi300_flow_20d",
    "etf_csi500_flow_5d",
    "etf_csi500_flow_20d",
    "etf_csi1000_flow_5d",
    "etf_csi1000_flow_20d",
    "etf_star50_flow_5d",
    "etf_star50_flow_20d",
    "etf_broad_flow_5d",
    "etf_broad_flow_20d",
    "etf_national_team_pulse_z60",
    "ust_2y_d1",
    "ust_10y_d1",
    "yc_2s10s_d1",
    "d_ust2y_20d",
    "d_ust2y_60d",
    "d_ust10y_20d",
    "d_ust10y_60d",
    "ust_rate_shock_z_252d",
)

_CN_AP_SYM_RE = re.compile(r"^(\d{6})\.(SH|SZ|BJ)$", re.IGNORECASE)
_CN_HUB_CODE_RE = re.compile(r"^(SH|SZ|BJ)(\d{6})$", re.IGNORECASE)

_FLOW_ITEMS_CN: tuple[str, ...] = (
    "operating_cash_flow",
    "capex",
    "net_income",
    "recurring_net_income",
    "revenue",
    "rnd",
)

_INSTANT_ITEMS_CN: tuple[str, ...] = (
    "total_assets",
    "debt",
    "cash",
    "current_assets",
    "current_liabilities",
    "shares_outstanding",
    "share_capital",
    "shareholders",
)

_YJYG_ITEMS_CN: tuple[str, ...] = ("net_income_low", "net_income_high")


# ---------------------------------------------------------------------------
# 1. Date, Symbol Canonicalization, Collision Guards & Download Helpers
# ---------------------------------------------------------------------------


def next_td_strictly_after(d: date, calendar_dates: list[date]) -> int:
    """Return index of the first trading day strictly after `d` (`d + 1` td)."""
    return bisect.bisect_right(calendar_dates, d)


def _to_date(val: Any) -> date | None:
    if val is None:
        return None
    if isinstance(val, float) and np.isnan(val):
        return None
    if isinstance(val, pd.Timestamp):
        return None if pd.isna(val) else val.date()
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
    except ValueError:
        return None


def alphapilot_to_hub_code(symbol: Any) -> str | None:
    """Bijectively map AlphaPilot CN symbol (`000001.SZ`) -> HubStore code (`SZ000001`)."""
    if symbol is None or (isinstance(symbol, float) and np.isnan(symbol)):
        return None
    s = str(symbol).strip().upper()
    m = _CN_AP_SYM_RE.match(s)
    if m:
        return f"{m.group(2)}{m.group(1)}"
    m2 = _CN_HUB_CODE_RE.match(s)
    if m2:
        return f"{m2.group(1)}{m2.group(2)}"
    return None


def canonicalize_cn_symbol_series(ser: pd.Series, valid_codes: set[str] | None = None) -> pd.Series:
    """Vectorized bijective conversion of AlphaPilot CN symbols to HubStore codes."""
    uniq = ser.dropna().unique()
    mapping: dict[Any, str | None] = {}
    for u in uniq:
        c = alphapilot_to_hub_code(u)
        if c is not None and (valid_codes is None or c in valid_codes):
            mapping[u] = c
    return ser.map(mapping)


def assert_zero_collisions(df: pd.DataFrame, subset: list[str], label: str) -> None:
    """Hard gate: raise ValueError if canonicalization produces ANY duplicate key."""
    if len(df) == 0:
        return
    dup_mask = df.duplicated(subset=subset, keep=False)
    if dup_mask.any():
        n_extra = int(df.duplicated(subset=subset, keep="first").sum())
        sample = df.loc[dup_mask, subset].head(10).to_dict(orient="records")
        raise ValueError(
            f"[COLLISION_GATE] {label} has {n_extra} duplicate {subset} rows! Sample: {sample}"
        )


def download_alphapilot_cn_raw(
    stage6_dir: Path | str | None = None,
    *,
    years_financials: range | None = None,
    years_margin: range | None = None,
    years_treasury: range | None = None,
    include_probes: bool = True,
    max_workers: int = 8,
    refresh_active: bool = False,
) -> Path:
    """Download AlphaPilot CN & US-Treasury Parquet tables into isolated `stage6_alphapilot/raw/` (2027+ year-dynamic)."""
    cur_yr = date.today().year
    eff_years_fin = years_financials if years_financials is not None else range(2016, cur_yr + 1)
    eff_years_mgn = years_margin if years_margin is not None else range(2017, cur_yr + 1)
    eff_years_tsy = years_treasury if years_treasury is not None else range(2017, cur_yr + 1)
    out_dir = Path(stage6_dir).expanduser() if stage6_dir else DEFAULT_STAGE6_DIR
    raw_dir = out_dir / "raw"
    probe_dir = out_dir / "probe"
    raw_dir.mkdir(parents=True, exist_ok=True)
    probe_dir.mkdir(parents=True, exist_ok=True)

    # (url, dst, is_active, allow_404)
    tasks: list[tuple[str, Path, bool, bool]] = []
    for single in ("dividends/cn", "splits/cn", "earnings/cn", "shares/cn", "popularity/cn"):
        tasks.append((f"{ALPHAPILOT_BASE_URL}/{single}.parquet", raw_dir / f"{single.replace('/', '_')}.parquet", True, False))

    for part, yrs in (
        ("financials/cn", eff_years_fin),
        ("margin/1d/cn", eff_years_mgn),
        ("treasury/1d/us", eff_years_tsy),
    ):
        d = raw_dir / part.replace("/", "_")
        d.mkdir(parents=True, exist_ok=True)
        for y in yrs:
            tasks.append(
                (f"{ALPHAPILOT_BASE_URL}/{part}/{y}.parquet", d / f"{y}.parquet", y >= cur_yr - 1, y >= cur_yr)
            )

    if include_probes:
        tasks.append((f"{ALPHAPILOT_BASE_URL}/fundamentals/1d/cn/2022.parquet", probe_dir / "fundamentals_1d_cn_2022.parquet", False, False))
        tasks.append((f"{ALPHAPILOT_BASE_URL}/fundamentals/1d/cn/2023.parquet", probe_dir / "fundamentals_1d_cn_2023.parquet", False, False))
        tasks.append((f"{ALPHAPILOT_BASE_URL}/metrics_ttm/cn.parquet", probe_dir / "metrics_ttm_cn.parquet", False, False))

    def _fetch(item: tuple[str, Path, bool, bool]) -> str:
        url, dst, is_active, allow_404 = item
        if dst.exists() and dst.stat().st_size > 0 and not (refresh_active and is_active):
            return f"skip:{dst.name}"
        tmp = dst.with_suffix(".parquet.tmp")
        cmd = ["curl", "-fSL", "--retry", "4", "--retry-delay", "2"]
        if refresh_active and is_active and dst.exists() and dst.stat().st_size > 0:
            cmd.extend(["-z", str(dst)])
        cmd.extend(["-o", str(tmp), url])
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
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
    return raw_dir


# ---------------------------------------------------------------------------
# 2. Forensic Blacklist Audit (`fundamentals/1d/cn` & `metrics_ttm/cn`)
# ---------------------------------------------------------------------------


def audit_blacklisted_cn_tables(
    fundamentals_1d_df: pd.DataFrame,
    metrics_ttm_df: pd.DataFrame,
    financials_df: pd.DataFrame,
    delisted_probe_symbols: Sequence[str] = ("000005.SZ", "600146.SH"),
) -> dict[str, Any]:
    """Forensic audit proving why `fundamentals/1d/cn` and `metrics_ttm/cn` are blacklisted."""
    fin_rev = financials_df[financials_df["item"] == "revenue"][["symbol", "announced"]].drop_duplicates().copy()
    fin_rev["ann_d"] = pd.to_datetime(fin_rev["announced"], errors="coerce").dt.normalize()
    ann_map = fin_rev.groupby("symbol")["ann_d"].apply(lambda s: sorted(s.dropna().unique())).to_dict()

    f1d = fundamentals_1d_df.copy()
    f1d["dt"] = pd.to_datetime(f1d["datetime"], errors="coerce").dt.normalize()
    checked = 0
    same_day = 0
    before_ann = 0
    examples: list[dict[str, Any]] = []

    for sym, grp in f1d.groupby("coin", sort=False):
        ad = ann_map.get(sym)
        if not ad:
            continue
        grp = grp.sort_values("dt")
        chgs = grp[grp["revenue_ttm"].ne(grp["revenue_ttm"].shift(1)) & grp["revenue_ttm"].notna()]["dt"]
        for d in chgs.iloc[1:]:
            diffs = [(d - a).days for a in ad]
            best = min(diffs, key=lambda x: abs(x))
            checked += 1
            if best == 0:
                same_day += 1
                if len(examples) < 5:
                    examples.append({"type": "same_day", "symbol": str(sym), "change_date": str(d.date()), "lag_days": 0})
            elif best < 0:
                before_ann += 1
                if len(examples) < 10:
                    examples.append({"type": "before_announced", "symbol": str(sym), "change_date": str(d.date()), "lag_days": int(best)})

    fcf_null_rate = float(f1d["free_cash_flow_ttm"].isna().mean()) if "free_cash_flow_ttm" in f1d.columns and len(f1d) > 0 else 1.0
    f1d_has_leak = bool(same_day > 0 or before_ann > 0 or fcf_null_rate > 0.50)

    mt_syms = set(metrics_ttm_df["symbol"].dropna().astype(str).unique()) if len(metrics_ttm_df) > 0 else set()
    mt_dates = pd.to_datetime(metrics_ttm_df["date"], errors="coerce").dropna() if len(metrics_ttm_df) > 0 else pd.Series(dtype="datetime64[ns]")
    delisted_presence = {s: bool(s in mt_syms) for s in delisted_probe_symbols}
    mt_span_days = int((mt_dates.max() - mt_dates.min()).days) if len(mt_dates) > 0 else 0
    mt_is_snapshot = bool(mt_span_days < 30 or not all(delisted_presence.values()))

    return {
        "blacklisted_tables": list(BLACKLISTED_CN_TABLES),
        "fundamentals_1d_cn": {
            "checked_changes": int(checked),
            "same_day_changes": int(same_day),
            "before_announced_changes": int(before_ann),
            "free_cash_flow_ttm_null_rate": round(fcf_null_rate, 4),
            "examples": examples,
            "verdict": "BLACKLISTED_PRE_ANNOUNCED_AND_SAME_DAY_LEAK" if f1d_has_leak else "CLEAN",
        },
        "metrics_ttm_cn": {
            "n_rows": int(len(metrics_ttm_df)),
            "n_symbols": int(len(mt_syms)),
            "date_min": str(mt_dates.min().date()) if len(mt_dates) > 0 else None,
            "date_max": str(mt_dates.max().date()) if len(mt_dates) > 0 else None,
            "date_span_days": int(mt_span_days),
            "delisted_probe_present": delisted_presence,
            "verdict": "BLACKLISTED_SURVIVORSHIP_SNAPSHOT_ONLY" if mt_is_snapshot else "CLEAN",
        },
    }


# ---------------------------------------------------------------------------
# 3. Causal Split Multiplier & Double-Temporal PIT Fundamental Engine
# ---------------------------------------------------------------------------


def build_causal_cn_split_cum_factor(
    splits_df: pd.DataFrame,
    calendar_dates: list[date],
    codes: list[str],
    *,
    cutoff_date: date | None = None,
) -> pd.DataFrame:
    """Compute strictly causal forward cumulative split multiplier on `(calendar_dates, codes)`.

    On split date `t_split <= cutoff_date` with `ratio = numerator / denominator` (e.g. `1.4` for 10转4),
    `cum_factor` multiplies by `ratio` from `t_split` onward. Never reads splits after `cutoff_date`.
    """
    n_td = len(calendar_dates)
    n_sym = len(codes)
    cal_index = pd.DatetimeIndex(pd.to_datetime(calendar_dates), name="date")
    code_to_pos = {c: j for j, c in enumerate(codes)}
    code_set = set(codes)
    date_to_pos = {d: i for i, d in enumerate(calendar_dates)}

    factor = np.ones((n_td, n_sym), dtype=np.float64)
    if len(splits_df) > 0:
        sp = splits_df.copy()
        sp["_code"] = canonicalize_cn_symbol_series(sp["symbol"], code_set)
        sp = sp.dropna(subset=["_code"])
        sp["_d"] = sp["date"].map(_to_date)
        sp["ratio"] = pd.to_numeric(sp["numerator"], errors="coerce") / pd.to_numeric(
            sp["denominator"], errors="coerce"
        )
        sp = sp.dropna(subset=["_d", "ratio"])
        if cutoff_date is not None:
            sp = sp[sp["_d"] <= cutoff_date]
        sp = sp[np.isfinite(sp["ratio"]) & (sp["ratio"] > 0.0) & (sp["ratio"] != 1.0)]
        # Deduplicate exact duplicate split announcements on same (code, date, ratio)
        sp = sp.drop_duplicates(subset=["_code", "_d", "ratio"], keep="first")
        for code_s, d_val, ratio in zip(sp["_code"], sp["_d"], sp["ratio"]):
            pos = date_to_pos.get(d_val)
            if pos is None:
                pos = bisect.bisect_left(calendar_dates, d_val)
            if 0 < pos < n_td:
                factor[pos, code_to_pos[code_s]] *= float(ratio)

    cum_factor = np.cumprod(factor, axis=0)
    return pd.DataFrame(cum_factor, index=cal_index, columns=codes)


def _lookup_split_at_date(cum_split_col: np.ndarray, calendar_dates: list[date], ref_date: date) -> float:
    """Causal cumulative split factor on or immediately before `ref_date` (1.0 before calendar start)."""
    idx = bisect.bisect_right(calendar_dates, ref_date) - 1
    if idx < 0:
        return 1.0
    v = float(cum_split_col[min(idx, len(cum_split_col) - 1)])
    return v if (np.isfinite(v) and v > 0.0) else 1.0


def _infer_cn_span(start_d: date | None, end_d: date) -> str:
    """Classify CAS period span (`I`, `Q`, `H`, `9M`, `FY`) from `(start, end)`."""
    if start_d is None:
        return "I"
    if start_d.month == 1 and start_d.year == end_d.year:
        if end_d.month == 12:
            return "FY"
        if end_d.month == 9:
            return "9M"
        if end_d.month == 6:
            return "H"
        if end_d.month == 3:
            return "Q"
    days = (end_d - start_d).days
    if days >= 330:
        return "FY"
    if days >= 240:
        return "9M"
    if days >= 150:
        return "H"
    if days >= 55:
        return "Q"
    return "OTHER"


def _compute_pit_ttm_from_ledger(ledger: dict[tuple[date, str], float]) -> tuple[float, float, date] | None:
    """Compute strictly PIT `(TTM_curr, TTM_prev_1y, latest_end)` from CAS YTD ledger known so far."""
    if not ledger:
        return None

    def _ttm_as_of(target_end: date) -> float | None:
        if (target_end, "FY") in ledger:
            return ledger[(target_end, "FY")]
        for sp in ("9M", "H", "Q"):
            if (target_end, sp) not in ledger:
                continue
            ytd_curr = ledger[(target_end, sp)]
            fy_cands = [
                (d, v)
                for (d, s), v in ledger.items()
                if s == "FY" and 30 <= (target_end - d).days <= 395
            ]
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

    prev_val = float("nan")
    prev_ends = [d for d in all_ends if 325 <= (curr_end - d).days <= 405]
    if prev_ends:
        best_pe = min(prev_ends, key=lambda d: abs((curr_end - d).days - 365))
        pv = _ttm_as_of(best_pe)
        if pv is not None and np.isfinite(pv):
            prev_val = float(pv)
    return float(curr_val), float(prev_val), curr_end


def _compute_pit_instant_from_ledger(ledger: dict[date, float]) -> tuple[float, float, date] | None:
    """Return strictly PIT `(latest_val, prev_1y_val, latest_end)` for balance-sheet / instant item."""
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


def build_pit_cn_orth_features(
    financials_df: pd.DataFrame,
    dividends_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    earnings_df: pd.DataFrame,
    circ_mv_wide: pd.DataFrame,
    raw_close_wide: pd.DataFrame,
    calendar_dates: list[date],
    codes: list[str],
    *,
    cutoff_date: date | None = None,
) -> dict[str, pd.DataFrame]:
    """Build strictly double-temporal PIT CN fundamental, yjyg, holder, dividend & disclosure features.

    100% PIT guarantees:
    - `financials/cn`: strictly `effective_date = next_td_strictly_after(announced)`.
    - `dividends/cn`: strictly `effective_date = next_td_strictly_after(announce_date)` (null dropped).
    - `earnings/cn`: strictly `effective_date = next_td_strictly_after(date)` (`scheduled`/`rescheduled`
      NEVER exposed before actual `date`).
    - All valuation ratios use strictly `D-1` lagged `circ_mv` and `raw_close` (`shift(1)`).
    - Share dilution adjusts raw shares via causal forward `splits/cn` cumulative multiplier.
    """
    n_td = len(calendar_dates)
    n_sym = len(codes)
    cal_index = pd.DatetimeIndex(pd.to_datetime(calendar_dates), name="date")
    code_to_idx = {c: i for i, c in enumerate(codes)}
    code_set = set(codes)

    cum_sp_df = build_causal_cn_split_cum_factor(splits_df, calendar_dates, codes, cutoff_date=cutoff_date)
    cum_sp_arr = cum_sp_df.to_numpy(dtype=np.float64)

    # Strictly D-1 lagged circulating market cap and causal split-adjusted close
    cmv_aligned = circ_mv_wide.reindex(index=cal_index, columns=codes).to_numpy(dtype=np.float64)
    cmv_d1_arr = np.vstack([np.full((1, n_sym), np.nan), cmv_aligned[:-1, :]])
    cmv_d1_df = pd.DataFrame(cmv_d1_arr, index=cal_index, columns=codes).where(lambda x: x > 1e7)

    rc_aligned = raw_close_wide.reindex(index=cal_index, columns=codes).to_numpy(dtype=np.float64)
    adj_rc_arr = rc_aligned * cum_sp_arr
    adj_rc_d1_arr = np.vstack([np.full((1, n_sym), np.nan), adj_rc_arr[:-1, :]])
    adj_rc_d1_df = pd.DataFrame(adj_rc_d1_arr, index=cal_index, columns=codes).where(lambda x: x > 0.0)

    # ------------------------------------------------------------------
    # A. Process `financials/cn` strictly in ascending `announced` order
    # ------------------------------------------------------------------
    need_items = set(_FLOW_ITEMS_CN) | set(_INSTANT_ITEMS_CN) | set(_YJYG_ITEMS_CN)
    flow_curr: dict[str, np.ndarray] = {it: np.full((n_td, n_sym), np.nan, dtype=np.float64) for it in _FLOW_ITEMS_CN}
    flow_prev_rnd = np.full((n_td, n_sym), np.nan, dtype=np.float64)
    inst_curr: dict[str, np.ndarray] = {
        it: np.full((n_td, n_sym), np.nan, dtype=np.float64)
        for it in ("total_assets", "debt", "cash", "current_assets", "current_liabilities")
    }
    inst_prev_assets = np.full((n_td, n_sym), np.nan, dtype=np.float64)

    holder_qoq_mat = np.full((n_td, n_sym), np.nan, dtype=np.float64)
    avg_mv_holder_chg_mat = np.full((n_td, n_sym), np.nan, dtype=np.float64)
    share_dilution_mat = np.full((n_td, n_sym), np.nan, dtype=np.float64)

    yjyg_mid_yoy_mat = np.full((n_td, n_sym), np.nan, dtype=np.float64)
    yjyg_loss_veto_mat = np.zeros((n_td, n_sym), dtype=np.float32)
    yjyg_active_mat = np.zeros((n_td, n_sym), dtype=np.float32)

    if len(financials_df) > 0:
        fin = financials_df[financials_df["item"].isin(need_items)].copy()
        fin["_code"] = canonicalize_cn_symbol_series(fin["symbol"], code_set)
        fin = fin.dropna(subset=["_code"])
        if len(fin) > 0:
            fin["_ann_d"] = fin["announced"].map(_to_date)
            fin["_end_d"] = fin["end"].map(_to_date)
            fin["_start_d"] = fin["start"].map(_to_date)
            fin["value"] = pd.to_numeric(fin["value"], errors="coerce")
            fin = fin.dropna(subset=["_ann_d", "_end_d", "value"])
            if cutoff_date is not None:
                fin = fin[fin["_ann_d"] <= cutoff_date]
            # Sort deterministically by (code, announced, end, item)
            fin = fin.sort_values(["_code", "_ann_d", "_end_d", "item"], kind="mergesort")

            code_arr = fin["_code"].to_numpy()
            ann_arr = fin["_ann_d"].to_numpy()
            start_arr = fin["_start_d"].to_numpy()
            end_arr = fin["_end_d"].to_numpy()
            item_arr = fin["item"].to_numpy()
            val_arr = fin["value"].to_numpy(dtype=np.float64)

            n_fin = len(fin)
            pos_c = 0
            while pos_c < n_fin:
                c_str = code_arr[pos_c]
                pos_c_end = pos_c + 1
                while pos_c_end < n_fin and code_arr[pos_c_end] == c_str:
                    pos_c_end += 1

                j = code_to_idx[c_str]
                f_ledgers: dict[str, dict[tuple[date, str], float]] = {it: {} for it in _FLOW_ITEMS_CN}
                i_ledgers: dict[str, dict[date, float]] = {it: {} for it in _INSTANT_ITEMS_CN}
                # Track shareholder mv_per_holder history: (end_d, holders, cmv_at_eff)
                holder_hist: dict[date, tuple[float, float]] = {}
                # Track active yjyg state for causal 60td window & superseding by formal net_income
                yjyg_events: list[tuple[int, date, float, float]] = []  # (eff_idx, end_d, mid_yoy, loss_flag)
                formal_ni_max_end: list[tuple[int, date]] = []

                k = pos_c
                while k < pos_c_end:
                    ann_d = ann_arr[k]
                    k_end = k + 1
                    while k_end < pos_c_end and ann_arr[k_end] == ann_d:
                        k_end += 1

                    eff_idx = next_td_strictly_after(ann_d, calendar_dates)
                    touched_flow: set[str] = set()
                    touched_inst: set[str] = set()
                    yj_batch: dict[tuple[date, str], dict[str, float]] = {}

                    for idx_r in range(k, k_end):
                        it = item_arr[idx_r]
                        st_d = start_arr[idx_r]
                        en_d = end_arr[idx_r]
                        val = val_arr[idx_r]
                        sp = _infer_cn_span(st_d, en_d)
                        if it in f_ledgers and sp in ("Q", "H", "9M", "FY"):
                            f_ledgers[it][(en_d, sp)] = val
                            touched_flow.add(it)
                            if it == "net_income" and eff_idx < n_td:
                                formal_ni_max_end.append((eff_idx, en_d))
                        elif it in i_ledgers and sp == "I":
                            i_ledgers[it][en_d] = val
                            touched_inst.add(it)
                        elif it in _YJYG_ITEMS_CN and sp in ("Q", "H", "9M", "FY"):
                            yj_batch.setdefault((en_d, sp), {})[it] = val

                    if eff_idx < n_td:
                        for it in touched_flow:
                            res = _compute_pit_ttm_from_ledger(f_ledgers[it])
                            if res is not None:
                                c_val, p_val, _ = res
                                flow_curr[it][eff_idx, j] = c_val
                                if it == "rnd" and np.isfinite(p_val):
                                    flow_prev_rnd[eff_idx, j] = p_val

                        for it in ("total_assets", "debt", "cash", "current_assets", "current_liabilities"):
                            if it in touched_inst:
                                res = _compute_pit_instant_from_ledger(i_ledgers[it])
                                if res is not None:
                                    c_val, p_val, _ = res
                                    inst_curr[it][eff_idx, j] = c_val
                                    if it == "total_assets" and np.isfinite(p_val):
                                        inst_prev_assets[eff_idx, j] = p_val

                        # Shareholders concentration (`shareholders`): fewer holders = +1 (accumulation)
                        if "shareholders" in touched_inst:
                            sh_led = i_ledgers["shareholders"]
                            latest_e = max(sh_led.keys())
                            curr_h = sh_led[latest_e]
                            if curr_h > 0.0:
                                cmv_now = cmv_d1_arr[eff_idx, j]
                                holder_hist[latest_e] = (curr_h, cmv_now)
                                prev_ends = [d for d in sh_led.keys() if 20 <= (latest_e - d).days <= 200]
                                if prev_ends:
                                    best_pe = max(prev_ends)
                                    prev_h = sh_led[best_pe]
                                    if prev_h > 0.0:
                                        holder_qoq_mat[eff_idx, j] = -np.log(curr_h / prev_h)
                                        if best_pe in holder_hist:
                                            _, cmv_prev = holder_hist[best_pe]
                                            if (
                                                np.isfinite(cmv_now)
                                                and np.isfinite(cmv_prev)
                                                and cmv_now > 1e7
                                                and cmv_prev > 1e7
                                            ):
                                                avg_now = cmv_now / curr_h
                                                avg_prev = cmv_prev / prev_h
                                                avg_mv_holder_chg_mat[eff_idx, j] = np.log(avg_now / avg_prev)

                        # Share dilution YoY (`shares_outstanding`, fallback `share_capital`), split-adjusted!
                        sh_key = None
                        if "shares_outstanding" in touched_inst:
                            sh_key = "shares_outstanding"
                        elif "share_capital" in touched_inst and not i_ledgers["shares_outstanding"]:
                            sh_key = "share_capital"
                        if sh_key is not None:
                            s_led = i_ledgers[sh_key]
                            latest_e = max(s_led.keys())
                            c_sh = s_led[latest_e]
                            if c_sh > 0.0:
                                prev_cands = [d for d in s_led.keys() if 315 <= (latest_e - d).days <= 415]
                                if prev_cands:
                                    best_p = min(prev_cands, key=lambda d: abs((latest_e - d).days - 365))
                                    p_sh = s_led[best_p]
                                    if p_sh > 0.0:
                                        sp_c = _lookup_split_at_date(cum_sp_arr[:, j], calendar_dates, latest_e)
                                        sp_p = _lookup_split_at_date(cum_sp_arr[:, j], calendar_dates, best_p)
                                        adj_c = c_sh / sp_c
                                        adj_p = p_sh / sp_p
                                        if adj_c > 0.0 and adj_p > 0.0:
                                            share_dilution_mat[eff_idx, j] = np.log(adj_c / adj_p)

                        # Earnings pre-announcement (`yjyg`: net_income_low / net_income_high)
                        if yj_batch:
                            # Pick latest period end in this announcement batch
                            (y_end, y_sp), bounds = max(yj_batch.items(), key=lambda x: x[0][0])
                            lo = bounds.get("net_income_low")
                            hi = bounds.get("net_income_high")
                            if lo is not None and hi is not None:
                                mid = 0.5 * (lo + hi)
                            elif lo is not None:
                                mid = lo
                            else:
                                mid = float(hi) if hi is not None else float("nan")
                            if np.isfinite(mid):
                                ni_led = f_ledgers["net_income"]
                                prev_ni_cands = [
                                    (d, v)
                                    for (d, s), v in ni_led.items()
                                    if s == y_sp and 325 <= (y_end - d).days <= 405
                                ]
                                cmv_now = cmv_d1_arr[eff_idx, j]
                                scale_floor = 0.01 * cmv_now if (np.isfinite(cmv_now) and cmv_now > 1e7) else 1e7
                                if prev_ni_cands:
                                    _, prev_ni = min(
                                        prev_ni_cands, key=lambda x: abs((y_end - x[0]).days - 365)
                                    )
                                    yoy_val = (mid - prev_ni) / (abs(prev_ni) + scale_floor)
                                    is_loss = float((mid < 0.0) or (prev_ni > 0.0 and mid < 0.5 * prev_ni))
                                else:
                                    ann_mult = {"Q": 4.0, "H": 2.0, "9M": 4.0 / 3.0, "FY": 1.0}.get(y_sp, 1.0)
                                    yoy_val = (mid * ann_mult) / (cmv_now if (np.isfinite(cmv_now) and cmv_now > 1e7) else 1e9)
                                    is_loss = float(mid < 0.0)
                                yjyg_events.append((eff_idx, y_end, float(np.clip(yoy_val, -3.0, 3.0)), is_loss))

                    k = k_end

                # Materialize causal 60-td yjyg window (cleared when formal net_income for >= y_end arrives)
                if yjyg_events:
                    formal_ni_max_end.sort(key=lambda x: x[0])
                    for ev_idx, y_end, y_val, y_loss in yjyg_events:
                        stop_idx = min(n_td, ev_idx + 60)
                        for f_idx, f_end in formal_ni_max_end:
                            if f_idx >= ev_idx and f_end >= y_end:
                                stop_idx = min(stop_idx, f_idx)
                                break
                        if stop_idx > ev_idx:
                            yjyg_mid_yoy_mat[ev_idx:stop_idx, j] = y_val
                            yjyg_loss_veto_mat[ev_idx:stop_idx, j] = y_loss
                            yjyg_active_mat[ev_idx:stop_idx, j] = 1.0

                pos_c = pos_c_end

    def _ffill_df(arr: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(arr, index=cal_index, columns=codes).ffill()

    fc = {k: _ffill_df(v) for k, v in flow_curr.items()}
    fp_rnd = _ffill_df(flow_prev_rnd)
    ic = {k: _ffill_df(v) for k, v in inst_curr.items()}
    ip_assets = _ffill_df(inst_prev_assets)

    # ------------------------------------------------------------------
    # B. Dividends (`dividends/cn`, strictly `next_td(announce_date)`!)
    # ------------------------------------------------------------------
    div_daily = np.zeros((n_td, n_sym), dtype=np.float64)
    div_flag_daily = np.zeros((n_td, n_sym), dtype=np.float32)

    if len(dividends_df) > 0:
        dv = dividends_df.copy()
        dv["_code"] = canonicalize_cn_symbol_series(dv["symbol"], code_set)
        dv = dv.dropna(subset=["_code", "announce_date", "dividend"])
        dv["_ann_d"] = dv["announce_date"].map(_to_date)
        dv["dividend"] = pd.to_numeric(dv["dividend"], errors="coerce")
        dv = dv.dropna(subset=["_ann_d", "dividend"])
        dv = dv[dv["dividend"] > 0.0]
        if cutoff_date is not None:
            dv = dv[dv["_ann_d"] <= cutoff_date]
        dv = dv.drop_duplicates(subset=["_code", "_ann_d", "date", "dividend"], keep="first")

        for code_s, ann_d, amt in zip(dv["_code"], dv["_ann_d"], dv["dividend"]):
            eff_idx = next_td_strictly_after(ann_d, calendar_dates)
            if eff_idx >= n_td:
                continue
            j = code_to_idx[code_s]
            sp_mult = _lookup_split_at_date(cum_sp_arr[:, j], calendar_dates, ann_d)
            div_daily[eff_idx, j] += float(amt) * sp_mult
            div_flag_daily[eff_idx, j] = 1.0

    div_ttm = pd.DataFrame(div_daily, index=cal_index, columns=codes).rolling(252, min_periods=1).sum()
    pit_div_yield_ttm_cn = (div_ttm / adj_rc_d1_df).clip(0.0, 0.20)
    # 3-year dividend continuity: how many of the past 3 non-overlapping 252td years announced a dividend
    d_yr1 = (pd.DataFrame(div_flag_daily, index=cal_index, columns=codes).rolling(252, min_periods=1).max() > 0).astype(np.float32)
    d_yr2 = d_yr1.shift(252).fillna(0.0)
    d_yr3 = d_yr1.shift(504).fillna(0.0)
    pit_div_continuity_3y = (d_yr1 + d_yr2 + d_yr3).astype(np.float32)

    # ------------------------------------------------------------------
    # C. Earnings Disclosure Governance (`earnings/cn`, strictly `next_td(date)`!)
    # ------------------------------------------------------------------
    earliness_mat = np.full((n_td, n_sym), np.nan, dtype=np.float64)
    delayed_mat = np.full((n_td, n_sym), np.nan, dtype=np.float64)

    if len(earnings_df) > 0:
        er = earnings_df.copy()
        er["_code"] = canonicalize_cn_symbol_series(er["symbol"], code_set)
        # ZERO LOOKAHEAD: drop any row without actual disclosure `date`!
        er = er.dropna(subset=["_code", "period", "date"])
        er["_period_d"] = er["period"].map(_to_date)
        er["_date_d"] = er["date"].map(_to_date)
        er["_sched_d"] = er["scheduled"].map(_to_date)
        er["_resched_d"] = er["rescheduled"].map(_to_date)
        er = er.dropna(subset=["_period_d", "_date_d"])
        if cutoff_date is not None:
            er = er[er["_date_d"] <= cutoff_date]
        er = er.sort_values(["_code", "_date_d", "_period_d"], kind="mergesort")

        # Statutory A-share disclosure deadline windows (days after period end)
        win_by_month = {3: 30.0, 6: 62.0, 9: 31.0, 12: 120.0}
        for code_s, p_d, act_d, sc_d, rs_d in zip(
            er["_code"], er["_period_d"], er["_date_d"], er["_sched_d"], er["_resched_d"]
        ):
            eff_idx = next_td_strictly_after(act_d, calendar_dates)
            if eff_idx >= n_td:
                continue
            j = code_to_idx[code_s]
            lag_days = float((act_d - p_d).days)
            if lag_days < 0.0:
                continue
            win = win_by_month.get(p_d.month, 60.0)
            # Higher = earlier ("靓女先嫁"), lower/negative = last-day or overdue
            earliness_mat[eff_idx, j] = 1.0 - float(np.clip(lag_days / win, 0.0, 1.5))
            is_delayed = 1.0 if (rs_d is not None and sc_d is not None and rs_d > sc_d) else 0.0
            delayed_mat[eff_idx, j] = is_delayed

    pit_disclosure_earliness = _ffill_df(earliness_mat).clip(-0.5, 1.0)
    pit_disclosure_delayed_flag = _ffill_df(delayed_mat).fillna(0.0)

    # ------------------------------------------------------------------
    # D. Compose All 18 Orthogonal Fundamental Features
    # ------------------------------------------------------------------
    ocf_ttm = fc["operating_cash_flow"]
    capex_ttm = fc["capex"].clip(lower=0.0).fillna(0.0)
    fcf_ttm = ocf_ttm - capex_ttm
    ni_ttm = fc["net_income"]
    rec_ni_ttm = fc["recurring_net_income"]
    rev_ttm = fc["revenue"]
    rnd_ttm = fc["rnd"]
    assets = ic["total_assets"].where(ic["total_assets"] > 0.0)
    assets_p = ip_assets.where(ip_assets > 0.0)
    avg_assets = (0.5 * (assets + assets_p)).combine_first(assets)

    pit_fcf_yield_cn = (fcf_ttm / cmv_d1_df).clip(-0.30, 0.30)
    pit_fcf_conversion_cn = (fcf_ttm / (ni_ttm.abs() + 0.02 * assets)).clip(-3.0, 3.0)
    pit_recurring_np_ratio = (rec_ni_ttm / (ni_ttm.abs() + 0.005 * assets)).clip(-2.0, 2.0)
    pit_sloan_accruals_cn = (-(ni_ttm - ocf_ttm) / avg_assets.where(avg_assets > 0.0)).clip(-0.50, 0.50)

    pit_rnd_intensity = (rnd_ttm.clip(lower=0.0) / rev_ttm.where(rev_ttm > 0.0)).clip(0.0, 1.0)
    pit_rnd_yoy = ((rnd_ttm - fp_rnd) / (fp_rnd.abs() + 0.005 * assets)).clip(-2.0, 3.0)

    debt = ic["debt"].fillna(0.0).where(assets.notna())
    cash = ic["cash"].fillna(0.0).where(assets.notna())
    pit_net_debt_to_assets_cn = ((debt - cash) / assets).clip(-1.0, 1.5)

    cur_a = ic["current_assets"]
    cur_l = ic["current_liabilities"].where(ic["current_liabilities"] > 0.0)
    pit_current_ratio_cn = (cur_a / cur_l).clip(0.0, 10.0)

    pit_holder_chg_qoq = _ffill_df(holder_qoq_mat).clip(-1.0, 1.0)
    pit_avg_mv_per_holder_chg = _ffill_df(avg_mv_holder_chg_mat).clip(-1.5, 1.5)
    pit_share_dilution_yoy = _ffill_df(share_dilution_mat).clip(-0.50, 0.50)

    return {
        "pit_yjyg_mid_yoy": pd.DataFrame(yjyg_mid_yoy_mat, index=cal_index, columns=codes).astype(np.float32),
        "pit_yjyg_loss_veto": pd.DataFrame(yjyg_loss_veto_mat, index=cal_index, columns=codes).astype(np.float32),
        "pit_yjyg_active_60d": pd.DataFrame(yjyg_active_mat, index=cal_index, columns=codes).astype(np.float32),
        "pit_holder_chg_qoq": pit_holder_chg_qoq.astype(np.float32),
        "pit_avg_mv_per_holder_chg": pit_avg_mv_per_holder_chg.astype(np.float32),
        "pit_fcf_yield_cn": pit_fcf_yield_cn.astype(np.float32),
        "pit_fcf_conversion_cn": pit_fcf_conversion_cn.astype(np.float32),
        "pit_recurring_np_ratio": pit_recurring_np_ratio.astype(np.float32),
        "pit_sloan_accruals_cn": pit_sloan_accruals_cn.astype(np.float32),
        "pit_rnd_intensity": pit_rnd_intensity.astype(np.float32),
        "pit_rnd_yoy": pit_rnd_yoy.astype(np.float32),
        "pit_net_debt_to_assets_cn": pit_net_debt_to_assets_cn.astype(np.float32),
        "pit_current_ratio_cn": pit_current_ratio_cn.astype(np.float32),
        "pit_share_dilution_yoy": pit_share_dilution_yoy.astype(np.float32),
        "pit_div_yield_ttm_cn": pit_div_yield_ttm_cn.astype(np.float32),
        "pit_div_continuity_3y": pit_div_continuity_3y.astype(np.float32),
        "pit_disclosure_earliness": pit_disclosure_earliness.astype(np.float32),
        "pit_disclosure_delayed_flag": pit_disclosure_delayed_flag.astype(np.float32),
    }


# ---------------------------------------------------------------------------
# 4. Per-Stock Margin Engine (`margin/1d/cn`, strictly `datetime.date <= D` & `trade_date < D`)
# ---------------------------------------------------------------------------


def build_margin_cn_features(
    margin_df: pd.DataFrame,
    circ_mv_wide: pd.DataFrame,
    amount_yuan_wide: pd.DataFrame,
    calendar_dates: list[date],
    codes: list[str],
    *,
    cutoff_date: date | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Build strictly PIT per-stock margin features AND market-wide margin macro series.

    CRITICAL PIT RULE:
    - In `margin/1d/cn`, `trade_date == T` is published before next trading day open at
      `datetime = next_td(T) 00:00:00`.
    - Effective date is enforced as `max(datetime.date, next_td_strictly_after(trade_date))`.
    - Therefore row `date == D` NEVER contains `trade_date == D` (e.g., `2024-01-02` row ONLY sees
      `trade_date == 2023-12-29`).
    - Denominators `circ_mv_d1` and `amount_yuan_d1` are shifted by 1 trading day (`shift(1)`) so
      numerator (`trade_date == D-1`) and denominator (`D-1`) match on the exact same day!
    """
    n_td = len(calendar_dates)
    n_sym = len(codes)
    cal_index = pd.DatetimeIndex(pd.to_datetime(calendar_dates), name="date")
    code_to_idx = {c: i for i, c in enumerate(codes)}
    code_set = set(codes)
    date_to_pos = {d: i for i, d in enumerate(calendar_dates)}

    fin_bal_mat = np.full((n_td, n_sym), np.nan, dtype=np.float64)
    fin_buy_mat = np.full((n_td, n_sym), np.nan, dtype=np.float64)
    short_bal_mat = np.full((n_td, n_sym), np.nan, dtype=np.float64)

    mkt_fin_bal = np.zeros(n_td, dtype=np.float64)
    mkt_fin_buy = np.zeros(n_td, dtype=np.float64)
    mkt_short_bal = np.zeros(n_td, dtype=np.float64)
    mkt_has_data = np.zeros(n_td, dtype=bool)

    if len(margin_df) > 0:
        m = margin_df.copy()
        m["_dt_d"] = pd.to_datetime(m["datetime"], errors="coerce").dt.date
        m["_td_d"] = m["trade_date"].map(_to_date)
        m = m.dropna(subset=["_dt_d", "_td_d"])
        if calendar_dates:
            m = m[m["_dt_d"] >= calendar_dates[0]]
        if cutoff_date is not None:
            m = m[(m["_dt_d"] <= cutoff_date) & (m["_td_d"] < cutoff_date)]
        if len(m) > 0:
            # Map each unique (_dt_d, _td_d) pair to exact causal effective calendar index
            pairs = m[["_dt_d", "_td_d"]].drop_duplicates()
            pair_to_idx: dict[tuple[date, date], int] = {}
            for dt_d, td_d in zip(pairs["_dt_d"], pairs["_td_d"]):
                # Strictly after trade_date AND >= publication datetime.date
                idx_after_td = next_td_strictly_after(td_d, calendar_dates)
                idx_dt = date_to_pos.get(dt_d)
                if idx_dt is None:
                    idx_dt = bisect.bisect_left(calendar_dates, dt_d)
                eff = max(idx_after_td, idx_dt)
                if eff < n_td:
                    pair_to_idx[(dt_d, td_d)] = eff

            eff_indices = [pair_to_idx.get((dt_d, td_d), -1) for dt_d, td_d in zip(m["_dt_d"], m["_td_d"])]
            m["_eff_idx"] = np.asarray(eff_indices, dtype=np.int32)
            m = m[m["_eff_idx"] >= 0]

            fb = pd.to_numeric(m["financing_balance"], errors="coerce").to_numpy(dtype=np.float64)
            fby = pd.to_numeric(m["financing_buys"], errors="coerce").to_numpy(dtype=np.float64)
            sb = pd.to_numeric(m["short_balance"], errors="coerce").to_numpy(dtype=np.float64)
            e_arr = m["_eff_idx"].to_numpy(dtype=np.int32)

            # Aggregate market-wide totals across ALL marginable A-shares (strictly on _eff_idx!)
            valid_fb = np.where(np.isfinite(fb), fb, 0.0)
            valid_fby = np.where(np.isfinite(fby), fby, 0.0)
            valid_sb = np.where(np.isfinite(sb), sb, 0.0)
            np.add.at(mkt_fin_bal, e_arr, valid_fb)
            np.add.at(mkt_fin_buy, e_arr, valid_fby)
            np.add.at(mkt_short_bal, e_arr, valid_sb)
            mkt_has_data[e_arr] = True

            # Per-stock placement with strict zero-collision guarantee
            m["_code"] = canonicalize_cn_symbol_series(m["coin"], code_set)
            m_st = m.dropna(subset=["_code"])
            assert_zero_collisions(m_st, ["_eff_idx", "_code"], "margin_1d_cn")

            if len(m_st) > 0:
                r_idx = m_st["_eff_idx"].to_numpy(dtype=np.int32)
                c_idx = np.asarray([code_to_idx[c] for c in m_st["_code"]], dtype=np.int32)
                fin_bal_mat[r_idx, c_idx] = pd.to_numeric(m_st["financing_balance"], errors="coerce").to_numpy(dtype=np.float64)
                fin_buy_mat[r_idx, c_idx] = pd.to_numeric(m_st["financing_buys"], errors="coerce").to_numpy(dtype=np.float64)
                short_bal_mat[r_idx, c_idx] = pd.to_numeric(m_st["short_balance"], errors="coerce").to_numpy(dtype=np.float64)

    fin_bal_df = pd.DataFrame(fin_bal_mat, index=cal_index, columns=codes)
    fin_buy_df = pd.DataFrame(fin_buy_mat, index=cal_index, columns=codes)
    short_bal_df = pd.DataFrame(short_bal_mat, index=cal_index, columns=codes)

    cmv_d1 = circ_mv_wide.reindex(index=cal_index, columns=codes).shift(1).where(lambda x: x > 1e7)
    amt_d1 = amount_yuan_wide.reindex(index=cal_index, columns=codes).shift(1).clip(lower=0.0)

    # Per-stock margin features (all strictly D-1 aligned)
    mrg_fin_to_mv = (fin_bal_df / cmv_d1).clip(0.0, 0.50)
    # Use ffill(limit=5) on fin_bal only across brief stock suspension days for smooth 5d/20d change
    fb_s = fin_bal_df.ffill(limit=5)
    mrg_fin_chg_5d = np.log((fb_s.clip(lower=0.0) + 1e6) / (fb_s.shift(5).clip(lower=0.0) + 1e6)).where(fin_bal_df.notna()).clip(-1.0, 1.0)
    mrg_fin_chg_20d = np.log((fb_s.clip(lower=0.0) + 1e6) / (fb_s.shift(20).clip(lower=0.0) + 1e6)).where(fin_bal_df.notna()).clip(-1.5, 1.5)

    buy_5d = fin_buy_df.fillna(0.0).rolling(5, min_periods=3).sum()
    amt_5d = amt_d1.fillna(0.0).rolling(5, min_periods=3).sum()
    mrg_buy_share_5d = (buy_5d / amt_5d.where(amt_5d > 1e6)).where(fin_buy_df.notna()).clip(0.0, 1.0)
    mrg_short_to_fin = (short_bal_df.clip(lower=0.0) / (fin_bal_df.clip(lower=0.0) + 1e6)).where(fin_bal_df.notna()).clip(0.0, 2.0)

    stock_feats = {
        "mrg_fin_to_mv": mrg_fin_to_mv.astype(np.float32),
        "mrg_fin_chg_5d": mrg_fin_chg_5d.astype(np.float32),
        "mrg_fin_chg_20d": mrg_fin_chg_20d.astype(np.float32),
        "mrg_buy_share_5d": mrg_buy_share_5d.astype(np.float32),
        "mrg_short_to_fin": mrg_short_to_fin.astype(np.float32),
    }

    # Market-wide margin macro series (strictly D-1 aligned!)
    s_fb = pd.Series(np.where(mkt_has_data, mkt_fin_bal, np.nan), index=cal_index).ffill(limit=3)
    s_fby = pd.Series(np.where(mkt_has_data, mkt_fin_buy, np.nan), index=cal_index)
    s_sb = pd.Series(np.where(mkt_has_data, mkt_short_bal, np.nan), index=cal_index).ffill(limit=3)
    mkt_amt_d1 = amount_yuan_wide.reindex(index=cal_index, columns=codes).sum(axis=1).shift(1)

    chg_5 = (s_fb / s_fb.shift(5) - 1.0).clip(-0.30, 0.30)
    chg_20 = (s_fb / s_fb.shift(20) - 1.0).clip(-0.50, 0.50)
    mu_60 = chg_5.rolling(60, min_periods=20).mean()
    sd_60 = chg_5.rolling(60, min_periods=20).std().clip(lower=1e-4)
    delev_z60 = ((chg_5 - mu_60) / sd_60).clip(-5.0, 5.0)
    buy_share_5 = (s_fby.rolling(5, min_periods=3).sum() / mkt_amt_d1.rolling(5, min_periods=3).sum().where(lambda x: x > 1e8)).clip(0.0, 0.50)
    short_ratio = (s_sb / s_fb.where(s_fb > 1e8)).clip(0.0, 0.50)

    macro_mrg = pd.DataFrame(
        {
            "cn_mrg_total_fin_bal": s_fb,
            "cn_mrg_fin_chg_5d": chg_5,
            "cn_mrg_fin_chg_20d": chg_20,
            "cn_mrg_delev_z_60d": delev_z60,
            "cn_mrg_buy_share_5d": buy_share_5,
            "cn_mrg_short_to_fin": short_ratio,
        },
        index=cal_index,
    )
    return stock_feats, macro_mrg


# ---------------------------------------------------------------------------
# 5. Strictly D-1 Macro Regime Panel (`margin` + `shares/cn` ETF Flows + `treasury/1d/us`)
# ---------------------------------------------------------------------------


def build_stage6_cn_regime_macro_d1(
    macro_margin_d1: pd.DataFrame,
    shares_cn_df: pd.DataFrame,
    treasury_us_df: pd.DataFrame,
    calendar_dates: list[date],
    *,
    cutoff_date: date | None = None,
) -> pd.DataFrame:
    """Build strictly D-1 causal A-share margin + broad-ETF creation/redemption + US Treasury macro table."""
    n_td = len(calendar_dates)
    cal_index = pd.DatetimeIndex(pd.to_datetime(calendar_dates), name="date")
    date_to_pos = {d: i for i, d in enumerate(calendar_dates)}

    out = pd.DataFrame(index=cal_index)
    for col in (
        "cn_mrg_total_fin_bal",
        "cn_mrg_fin_chg_5d",
        "cn_mrg_fin_chg_20d",
        "cn_mrg_delev_z_60d",
        "cn_mrg_buy_share_5d",
        "cn_mrg_short_to_fin",
    ):
        out[col] = macro_margin_d1[col].reindex(cal_index) if col in macro_margin_d1.columns else np.nan

    # 1. Core Broad-Based ETF Shares Flow (`shares/cn`: strictly `available.date <= D` & `counted < D`)
    all_etfs = [sym for syms in BROAD_ETF_BUCKETS.values() for sym in syms]
    etf_to_j = {s: j for j, s in enumerate(all_etfs)}
    etf_mat = np.full((n_td, len(all_etfs)), np.nan, dtype=np.float64)

    if len(shares_cn_df) > 0:
        sh = shares_cn_df[shares_cn_df["symbol"].isin(etf_to_j.keys())].copy()
        sh["_av_d"] = pd.to_datetime(sh["available"], errors="coerce").dt.date
        sh["_cnt_d"] = sh["counted"].map(_to_date)
        sh["shares"] = pd.to_numeric(sh["shares"], errors="coerce")
        sh = sh.dropna(subset=["_av_d", "_cnt_d", "shares"])
        sh = sh[sh["shares"] > 0.0]
        if cutoff_date is not None:
            sh = sh[(sh["_av_d"] <= cutoff_date) & (sh["_cnt_d"] < cutoff_date)]
        sh = sh.sort_values(["symbol", "_av_d", "_cnt_d"], kind="mergesort")
        for sym, av_d, cnt_d, val in zip(sh["symbol"], sh["_av_d"], sh["_cnt_d"], sh["shares"]):
            idx_after_cnt = next_td_strictly_after(cnt_d, calendar_dates)
            idx_av = date_to_pos.get(av_d)
            if idx_av is None:
                idx_av = bisect.bisect_left(calendar_dates, av_d)
            eff = max(idx_after_cnt, idx_av)
            if eff < n_td:
                etf_mat[eff, etf_to_j[sym]] = float(val)

    etf_sh_df = pd.DataFrame(etf_mat, index=cal_index, columns=all_etfs).ffill(limit=5)
    etf_f5 = (etf_sh_df / etf_sh_df.shift(5) - 1.0).clip(-0.50, 0.80)
    etf_f20 = (etf_sh_df / etf_sh_df.shift(20) - 1.0).clip(-0.80, 1.50)

    for bname, bsyms in BROAD_ETF_BUCKETS.items():
        cols_b = list(bsyms)
        out[f"etf_{bname}_flow_5d"] = etf_f5[cols_b].mean(axis=1)
        out[f"etf_{bname}_flow_20d"] = etf_f20[cols_b].mean(axis=1)

    out["etf_broad_flow_5d"] = out[[f"etf_{b}_flow_5d" for b in BROAD_ETF_BUCKETS]].mean(axis=1)
    out["etf_broad_flow_20d"] = out[[f"etf_{b}_flow_20d" for b in BROAD_ETF_BUCKETS]].mean(axis=1)
    # National team rescue / bleeding pulse: 60d causal Z-score of CSI300 + CSI1000 5d net creation
    nt_raw = out[["etf_csi300_flow_5d", "etf_csi1000_flow_5d"]].mean(axis=1)
    nt_mu = nt_raw.rolling(60, min_periods=20).mean()
    nt_sd = nt_raw.rolling(60, min_periods=20).std().clip(lower=1e-4)
    out["etf_national_team_pulse_z60"] = ((nt_raw - nt_mu) / nt_sd).clip(-5.0, 5.0)

    # 2. US Treasury 2Y/10Y Rate Shock (strictly `next_td_strictly_after(trade_date)`)
    ust_mat = np.full((n_td, 2), np.nan, dtype=np.float64)
    if len(treasury_us_df) > 0:
        tr = treasury_us_df.copy()
        tr["_td"] = tr["trade_date"].map(_to_date)
        tr = tr.dropna(subset=["_td"]).sort_values("_td")
        if cutoff_date is not None:
            tr = tr[tr["_td"] <= cutoff_date]
        for td_d, y2, y10 in zip(
            tr["_td"],
            pd.to_numeric(tr["year2"], errors="coerce"),
            pd.to_numeric(tr["year10"], errors="coerce"),
        ):
            eff = next_td_strictly_after(td_d, calendar_dates)
            if eff < n_td:
                if np.isfinite(y2):
                    ust_mat[eff, 0] = float(y2)
                if np.isfinite(y10):
                    ust_mat[eff, 1] = float(y10)

    ust_df = pd.DataFrame(ust_mat, index=cal_index, columns=["ust_2y_d1", "ust_10y_d1"]).ffill()
    out["ust_2y_d1"] = ust_df["ust_2y_d1"]
    out["ust_10y_d1"] = ust_df["ust_10y_d1"]
    out["yc_2s10s_d1"] = out["ust_10y_d1"] - out["ust_2y_d1"]
    out["d_ust2y_20d"] = out["ust_2y_d1"] - out["ust_2y_d1"].shift(20)
    out["d_ust2y_60d"] = out["ust_2y_d1"] - out["ust_2y_d1"].shift(60)
    out["d_ust10y_20d"] = out["ust_10y_d1"] - out["ust_10y_d1"].shift(20)
    out["d_ust10y_60d"] = out["ust_10y_d1"] - out["ust_10y_d1"].shift(60)
    rs_mu = out["d_ust2y_60d"].rolling(252, min_periods=60).mean()
    rs_sd = out["d_ust2y_60d"].rolling(252, min_periods=60).std().clip(lower=0.05)
    out["ust_rate_shock_z_252d"] = ((out["d_ust2y_60d"] - rs_mu) / rs_sd).clip(-4.0, 4.0)

    return out[list(STAGE6_CN_REGIME_MACRO_COLS)].astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Popularity 1Y Mechanism Audit Wrapper (dyn_v2 & IS IC live in _alphapilot_cn_stage6_dyn_audit)
# ---------------------------------------------------------------------------


def audit_popularity_1y_mechanism(
    popularity_df: pd.DataFrame,
    adj_open_wide: pd.DataFrame,
    calendar_dates: list[date],
) -> dict[str, Any]:
    """Standalone 1Y retail crowding mechanism audit for `popularity/cn` (NEVER added to main panel!)."""
    return _audit_popularity_1y_mechanism_impl(
        popularity_df,
        adj_open_wide,
        calendar_dates,
        canonicalize_fn=canonicalize_cn_symbol_series,
        to_date_fn=_to_date,
    )


# ---------------------------------------------------------------------------
# 9. Dual-Cutoff Truncation Invariance Audit (`2021-06-30` & `2024-06-28`)
# ---------------------------------------------------------------------------


def verify_cn_dual_cutoff_truncation(
    full_stock_panel: pd.DataFrame,
    full_regime_d1: pd.DataFrame,
    *,
    financials_df: pd.DataFrame,
    dividends_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    earnings_df: pd.DataFrame,
    margin_df: pd.DataFrame,
    shares_cn_df: pd.DataFrame,
    treasury_us_df: pd.DataFrame,
    bars_wide: dict[str, pd.DataFrame],
    calendar_dates: list[date],
    codes: list[str],
    cutoffs: tuple[date, ...] = DUAL_CUTOFF_DATES,
) -> dict[str, Any]:
    """Recompute ALL Stage 6 stock (29 cols) & macro (25 cols) features under each cutoff (`max_abs_diff == 0.0`)."""
    report: dict[str, Any] = {}
    full_stock = full_stock_panel.copy()
    full_stock["date"] = pd.to_datetime(full_stock["date"])

    for cut in cutoffs:
        cal_tr = [d for d in calendar_dates if d <= cut]
        n_tr = len(cal_tr)
        cal_tr_idx = pd.DatetimeIndex(pd.to_datetime(cal_tr), name="date")

        bw_tr = {k: v.loc[cal_tr_idx, codes] for k, v in bars_wide.items()}

        fg_pit_tr = build_pit_cn_orth_features(
            financials_df,
            dividends_df,
            splits_df,
            earnings_df,
            bw_tr["circ_mv"],
            bw_tr["raw_close"],
            cal_tr,
            codes,
            cutoff_date=cut,
        )
        fg_mrg_tr, macro_mrg_tr = build_margin_cn_features(
            margin_df,
            bw_tr["circ_mv"],
            bw_tr["amount_yuan"],
            cal_tr,
            codes,
            cutoff_date=cut,
        )
        reg_tr = build_stage6_cn_regime_macro_d1(
            macro_mrg_tr,
            shares_cn_df,
            treasury_us_df,
            cal_tr,
            cutoff_date=cut,
        )
        fg_dyn_tr = build_dyn_cluster_and_veto_cn_features(
            bw_tr["adj_close"],
            bw_tr["raw_open"],
            bw_tr["raw_high"],
            bw_tr["raw_low"],
            bw_tr["raw_close"],
            bw_tr["amount_yuan"],
            bw_tr["circ_mv"],
            fg_pit_tr,
            cal_tr,
            codes,
        )

        # 1. Macro regime table diff
        a_r = full_regime_d1.iloc[:n_tr].to_numpy(dtype=np.float64)
        b_r = reg_tr.to_numpy(dtype=np.float64)
        nan_mm_r = int((np.isfinite(a_r) != np.isfinite(b_r)).sum())
        both_r = np.isfinite(a_r) & np.isfinite(b_r)
        max_diff_reg = (float(np.max(np.abs(a_r[both_r] - b_r[both_r]))) if both_r.any() else 0.0) + float(nan_mm_r)

        # 2. All 29 stock features across FULL universe rows <= cutoff
        sub_cut = full_stock[full_stock["date"] <= pd.Timestamp(cut)]
        row_dates = pd.DatetimeIndex(sub_cut["date"])
        d_pos = cal_tr_idx.get_indexer(row_dates)
        code_to_j = {c: j for j, c in enumerate(codes)}
        c_pos = np.fromiter((code_to_j[c] for c in sub_cut["code"]), dtype=np.int32, count=len(sub_cut))

        all_tr = {**fg_pit_tr, **fg_mrg_tr, **fg_dyn_tr}
        col_diffs: dict[str, float] = {}
        max_diff_stock = 0.0
        for cname in STAGE6_CN_STOCK_ORTH_COLS:
            mat_b = all_tr[cname].to_numpy(dtype=np.float64)
            b_p = mat_b[d_pos, c_pos]
            a_p = sub_cut[cname].to_numpy(dtype=np.float64)
            nan_mm = int((np.isfinite(a_p) != np.isfinite(b_p)).sum())
            both = np.isfinite(a_p) & np.isfinite(b_p)
            d_val = (float(np.max(np.abs(a_p[both] - b_p[both]))) if both.any() else 0.0) + float(nan_mm)
            col_diffs[cname] = d_val
            max_diff_stock = max(max_diff_stock, d_val)

        report[cut.isoformat()] = {
            "regime_macro_d1_max_abs_diff": max_diff_reg,
            "stock_panel_all29_max_abs_diff": max_diff_stock,
            "global_max_abs_diff": max(max_diff_reg, max_diff_stock),
            "per_col_diffs": col_diffs,
        }
    return report


# ---------------------------------------------------------------------------
# 10. Full Stage 6 Pipeline Orchestrator
# ---------------------------------------------------------------------------


def _pivot_bars_wide(bars: pd.DataFrame, cal_index: pd.DatetimeIndex, codes: list[str]) -> dict[str, pd.DataFrame]:
    """Fast NumPy scatter-pivot of HubStore Silver equity bars onto `(cal_index, codes)`."""
    n_td = len(cal_index)
    n_sym = len(codes)
    d_pos = cal_index.get_indexer(pd.to_datetime(bars["date"]))
    code_to_j = {c: j for j, c in enumerate(codes)}
    c_pos = np.fromiter((code_to_j.get(c, -1) for c in bars["code"]), dtype=np.int32, count=len(bars))
    valid = (d_pos >= 0) & (c_pos >= 0)
    r_idx = d_pos[valid]
    col_idx = c_pos[valid]

    out: dict[str, pd.DataFrame] = {}
    for col in ("raw_open", "raw_high", "raw_low", "raw_close", "adj_open", "adj_close", "circ_mv", "amount_yuan"):
        mat = np.full((n_td, n_sym), np.nan, dtype=np.float64)
        mat[r_idx, col_idx] = bars[col].to_numpy(dtype=np.float64)[valid]
        out[col] = pd.DataFrame(mat, index=cal_index, columns=codes)
    return out


def run_stage6_alphapilot_cn_pipeline(
    stage6_dir: Path | str | None = None,
    hub_root: Path | str | None = None,
    *,
    download_if_missing: bool = False,
    run_audit: bool = True,
) -> dict[str, Any]:
    """Run complete Stage 6 CN AlphaPilot ingestion, PIT build, dual-cutoff & IS-only FWL audit."""
    out_dir = Path(stage6_dir).expanduser() if stage6_dir else DEFAULT_STAGE6_DIR
    raw_dir = out_dir / "raw"
    probe_dir = out_dir / "probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    if download_if_missing:
        download_alphapilot_cn_raw(out_dir)

    # 1. Read-only HubStore universe grid & Silver equity bars
    store = HubStore(hub_root) if hub_root is not None else HubStore()
    um = store.load_universe_masks(columns=["board_id", "base_elig", "elig_safe", "in_bot400"])
    um["date"] = pd.to_datetime(um["date"]).dt.tz_localize(None)
    um = um.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
    assert_zero_collisions(um, ["date", "code"], "hub_v2_universe_masks")

    calendar_ts = sorted(um["date"].unique())
    calendar_dates = [pd.Timestamp(t).date() for t in calendar_ts]
    cal_index = pd.DatetimeIndex(calendar_ts, name="date")
    codes = sorted(um["code"].unique().tolist())
    code_set = set(codes)
    shsz_codes = [c for c in codes if c.startswith(("SH", "SZ"))]
    code_max_dt = um.groupby("code")["date"].max()
    delist_cutoff = cal_index[-1] - pd.Timedelta(days=20)
    delisted_codes = sorted(code_max_dt[code_max_dt < delist_cutoff].index.tolist())
    print(
        f"[Stage6-CN] HubStore grid: {len(codes)} codes ({len(shsz_codes)} SH+SZ, {len(delisted_codes)} delisted), "
        f"{len(calendar_dates)} dates ({calendar_dates[0]}..{calendar_dates[-1]}), rows={len(um)}",
        flush=True,
    )

    bars = store.load_bars(
        "equities",
        columns=["raw_open", "raw_high", "raw_low", "raw_close", "adj_open", "adj_close", "circ_mv", "amount_yuan"],
    )
    bars["date"] = pd.to_datetime(bars["date"]).dt.tz_localize(None)
    bars_wide = _pivot_bars_wide(bars, cal_index, codes)

    # 2. Load raw AlphaPilot CN + US Treasury tables
    financials_df = pd.concat(
        [pd.read_parquet(p) for p in sorted((raw_dir / "financials_cn").glob("*.parquet"))],
        ignore_index=True,
    )
    dividends_df = pd.read_parquet(raw_dir / "dividends_cn.parquet")
    splits_df = pd.read_parquet(raw_dir / "splits_cn.parquet")
    earnings_df = pd.read_parquet(raw_dir / "earnings_cn.parquet")
    margin_df = pd.concat(
        [pd.read_parquet(p) for p in sorted((raw_dir / "margin_1d_cn").glob("*.parquet"))],
        ignore_index=True,
    )
    shares_cn_df = pd.read_parquet(raw_dir / "shares_cn.parquet")
    treasury_us_df = pd.concat(
        [pd.read_parquet(p) for p in sorted((raw_dir / "treasury_1d_us").glob("*.parquet"))],
        ignore_index=True,
    )
    popularity_df = pd.read_parquet(raw_dir / "popularity_cn.parquet")

    # 3. Forensic Blacklist Audit (`fundamentals/1d/cn` & `metrics_ttm/cn`)
    blacklist_audit = None
    p_f1d = probe_dir / "fundamentals_1d_cn_2022.parquet"
    p_mt = probe_dir / "metrics_ttm_cn.parquet"
    if p_f1d.exists() and p_mt.exists():
        fin_21_22 = financials_df[
            pd.to_datetime(financials_df["announced"], errors="coerce").dt.year.isin([2021, 2022])
        ]
        blacklist_audit = audit_blacklisted_cn_tables(
            pd.read_parquet(p_f1d),
            pd.read_parquet(p_mt),
            fin_21_22,
        )
        print(
            f"[Stage6-CN] Blacklist audit: f1d={blacklist_audit['fundamentals_1d_cn']['verdict']}, "
            f"metrics_ttm={blacklist_audit['metrics_ttm_cn']['verdict']}",
            flush=True,
        )

    # 4. Build PIT Fundamental, Margin, Macro Regime, and Dynamic Theme Cluster Features
    print("[Stage6-CN] Building fg_pit_cn_orth (18 features)...", flush=True)
    fg_pit = build_pit_cn_orth_features(
        financials_df,
        dividends_df,
        splits_df,
        earnings_df,
        bars_wide["circ_mv"],
        bars_wide["raw_close"],
        calendar_dates,
        codes,
    )

    print("[Stage6-CN] Building fg_margin_cn (5 features) + market margin macro...", flush=True)
    fg_mrg, macro_mrg = build_margin_cn_features(
        margin_df,
        bars_wide["circ_mv"],
        bars_wide["amount_yuan"],
        calendar_dates,
        codes,
    )

    print("[Stage6-CN] Building stage6_cn_regime_macro_d1 (25 features)...", flush=True)
    regime_d1 = build_stage6_cn_regime_macro_d1(
        macro_mrg,
        shares_cn_df,
        treasury_us_df,
        calendar_dates,
    )
    regime_path = out_dir / "stage6_cn_regime_macro_d1.parquet"
    reg_tmp = regime_path.with_suffix(".parquet.tmp")
    regime_d1.to_parquet(reg_tmp)
    os.replace(reg_tmp, regime_path)

    print("[Stage6-CN] Building fg_dyn_cluster_cn (`dyn_v2`, 6 features)...", flush=True)
    fg_dyn = build_dyn_cluster_and_veto_cn_features(
        bars_wide["adj_close"],
        bars_wide["raw_open"],
        bars_wide["raw_high"],
        bars_wide["raw_low"],
        bars_wide["raw_close"],
        bars_wide["amount_yuan"],
        bars_wide["circ_mv"],
        fg_pit,
        calendar_dates,
        codes,
    )

    # 5. Assemble `stage6_cn_stock_orth_panel.parquet` aligned 1:1 to HubStore `(date, code)`
    d_pos = cal_index.get_indexer(um["date"])
    code_to_j = {c: j for j, c in enumerate(codes)}
    c_pos = np.fromiter((code_to_j[c] for c in um["code"]), dtype=np.int32, count=len(um))

    all_feat_dicts = {**fg_pit, **fg_mrg, **fg_dyn}
    cols_out: dict[str, np.ndarray] = {}
    non_finite_inf_count = 0
    for cname in STAGE6_CN_STOCK_ORTH_COLS:
        mat = all_feat_dicts[cname].to_numpy(dtype=np.float32)
        vec = mat[d_pos, c_pos]
        non_finite_inf_count += int(np.isinf(vec).sum())
        cols_out[cname] = vec

    if non_finite_inf_count > 0:
        raise ValueError(f"[FINITE_GATE] Found {non_finite_inf_count} +/-inf values in stock panel!")

    stage6_panel = pd.concat([um[["date", "code"]].reset_index(drop=True), pd.DataFrame(cols_out)], axis=1)
    panel_path = out_dir / "stage6_cn_stock_orth_panel.parquet"
    pan_tmp = panel_path.with_suffix(".parquet.tmp")
    stage6_panel.to_parquet(pan_tmp, index=False)
    os.replace(pan_tmp, panel_path)
    print(f"[Stage6-CN] Saved {panel_path} shape={stage6_panel.shape}", flush=True)

    # 6. Standalone 1Y `popularity/cn` Mechanism Audit (strictly separate from main panel!)
    pop_audit = audit_popularity_1y_mechanism(popularity_df, bars_wide["adj_open"], calendar_dates)
    pop_path = out_dir / "popularity_1y_mechanism_audit.json"
    pop_tmp = pop_path.with_suffix(".json.tmp")
    pop_tmp.write_text(json.dumps(pop_audit, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(pop_tmp, pop_path)
    print(f"[Stage6-CN] Saved standalone popularity audit: {pop_path}", flush=True)

    if not run_audit:
        return {
            "ok": True,
            "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "artifacts": {
                "stage6_cn_stock_orth_panel": str(panel_path),
                "stage6_cn_regime_macro_d1": str(regime_path),
                "popularity_1y_mechanism_audit": str(pop_path),
            },
        }

    # 7. Dual-Cutoff Truncation Invariance Audit (`2021-06-30` & `2024-06-28`)
    print("[Stage6-CN] Running dual-cutoff truncation audit (2021-06-30 & 2024-06-28)...", flush=True)
    trunc_audit = verify_cn_dual_cutoff_truncation(
        stage6_panel,
        regime_d1,
        financials_df=financials_df,
        dividends_df=dividends_df,
        splits_df=splits_df,
        earnings_df=earnings_df,
        margin_df=margin_df,
        shares_cn_df=shares_cn_df,
        treasury_us_df=treasury_us_df,
        bars_wide=bars_wide,
        calendar_dates=calendar_dates,
        codes=codes,
        cutoffs=DUAL_CUTOFF_DATES,
    )

    # 8. Same-day announcement jump check & margin 2024-01-02 spot check
    same_day_violations = 0
    same_day_checked = 0
    cal_pos = {d: i for i, d in enumerate(calendar_dates)}
    probe_codes = [c for c in ("SZ000001", "SH600519", "SH688981", "SZ000005", "SH600146") if c in code_set]
    fin_probe = financials_df[
        (financials_df["item"] == "operating_cash_flow")
        & (canonicalize_cn_symbol_series(financials_df["symbol"], set(probe_codes)).notna())
    ].copy()
    fin_probe["_code"] = canonicalize_cn_symbol_series(fin_probe["symbol"], set(probe_codes))
    fin_probe["_ad"] = fin_probe["announced"].map(_to_date)
    for c_str, grp in fin_probe.groupby("_code"):
        for ad in sorted(grp["_ad"].dropna().unique()):
            pos = cal_pos.get(ad)
            if pos is not None and pos > 0:
                prev_v = fg_pit["pit_fcf_conversion_cn"][c_str].iloc[pos - 1]
                curr_v = fg_pit["pit_fcf_conversion_cn"][c_str].iloc[pos]
                same_day_checked += 1
                if (np.isfinite(curr_v) and not np.isfinite(prev_v)) or (
                    np.isfinite(curr_v) and np.isfinite(prev_v) and abs(float(curr_v) - float(prev_v)) > 1e-6
                ):
                    same_day_violations += 1

    # Margin 2024-01-02 causal spot check (must equal trade_date==2023-12-29 / circ_mv(2023-12-29))
    mrg_spot: dict[str, Any] = {}
    if pd.Timestamp("2024-01-02") in cal_index and "SZ000001" in code_set:
        m24 = margin_df[
            (margin_df["coin"] == "000001.SZ")
            & (pd.to_datetime(margin_df["datetime"]).dt.date == date(2024, 1, 2))
        ]
        if len(m24) == 1:
            td_seen = str(_to_date(m24["trade_date"].iloc[0]))
            fb_20231229 = float(m24["financing_balance"].iloc[0])
            pos_0102 = cal_pos[date(2024, 1, 2)]
            cmv_prev = float(bars_wide["circ_mv"]["SZ000001"].iloc[pos_0102 - 1])
            expected_ratio = float(np.clip(fb_20231229 / cmv_prev, 0.0, 0.50))
            actual_ratio = float(fg_mrg["mrg_fin_to_mv"].loc[pd.Timestamp("2024-01-02"), "SZ000001"])
            mrg_spot = {
                "symbol": "SZ000001",
                "panel_date": "2024-01-02",
                "source_trade_date_seen": td_seen,
                "expected_mrg_fin_to_mv": round(expected_ratio, 6),
                "actual_mrg_fin_to_mv": round(actual_ratio, 6),
                "abs_diff": round(abs(expected_ratio - actual_ratio), 8),
                "passed": bool(td_seen == "2023-12-29" and abs(expected_ratio - actual_ratio) < 1e-5),
            }

    # 9. IS-Only (`2020-01-02 .. 2022-12-30`) Single-Factor & FWL Audit across Bot400 / Dual20 / STAR / CSI300
    print("[Stage6-CN] Running zero-peek IS-only (2020-2022) IC & FWL audit...", flush=True)
    controls_df = store.load_features(columns=list(FWL_CONTROL_COLS), start=IS_START_DATE, end=IS_END_DATE)
    csi_iv = pd.read_parquet(store.silver_dir / SILVER_CSI300_INTERVALS_RELPATH)
    is_dates_only = [t for t in calendar_ts if pd.Timestamp(IS_START_DATE) <= pd.Timestamp(t) <= pd.Timestamp(IS_END_DATE)]
    csi_mask_df = resolve_interval_membership(csi_iv, is_dates_only)
    csi_set = set(zip(pd.to_datetime(csi_mask_df["date"]), csi_mask_df["code"]))
    in_csi300 = pd.Series(
        [(d, c) in csi_set for d, c in zip(um["date"], um["code"])], index=um.index, dtype=bool
    )
    pool_masks = {
        "Bot400": um["in_bot400"].fillna(False).astype(bool),
        "Dual20_3y": um["board_id"].isin([1, 2]) & um["base_elig"].fillna(False).astype(bool),
        "STAR": (um["board_id"] == 2) & um["base_elig"].fillna(False).astype(bool),
        "CSI300": in_csi300,
    }
    is_ic_audit = compute_cn_is_ic_and_fwl_audit(
        stage6_panel,
        bars_wide["adj_open"],
        controls_df,
        pool_masks,
        list(STAGE6_CN_STOCK_ORTH_COLS),
        is_start=IS_START_DATE,
        is_end=IS_END_DATE,
    )

    # 10. Delisted & Universe Completeness Audit
    delisted_spot = {}
    for c_del in ("SZ000005", "SH600146", "SZ000018", "SH600068", "SZ300104"):
        sub_d = stage6_panel[stage6_panel["code"] == c_del]
        delisted_spot[c_del] = {
            "in_panel": bool(c_del in code_set),
            "rows": int(len(sub_d)),
            "fcf_coverage": round(float(sub_d["pit_fcf_yield_cn"].notna().mean()), 4) if len(sub_d) > 0 else 0.0,
            "holder_coverage": round(float(sub_d["pit_holder_chg_qoq"].notna().mean()), 4) if len(sub_d) > 0 else 0.0,
            "earliness_coverage": round(float(sub_d["pit_disclosure_earliness"].notna().mean()), 4) if len(sub_d) > 0 else 0.0,
        }

    full_report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "is_screening_bounds": {"start": IS_START_DATE, "end": IS_END_DATE, "zero_oos_peek": True},
        "artifacts": {
            "stage6_cn_stock_orth_panel": str(panel_path),
            "stage6_cn_regime_macro_d1": str(regime_path),
            "popularity_1y_mechanism_audit": str(pop_path),
        },
        "date_alignment_contract": {
            "stock_panel_row_D": "Uses ONLY info known <= D 15:00 CST (predicts open(D+1) -> open(D+1+H)).",
            "financials_cn": "Strictly effective_date = next_td_strictly_after(announced). Never uses period end or same-day announced.",
            "dividends_cn": "Strictly effective_date = next_td_strictly_after(announce_date). Rows without announce_date dropped.",
            "earnings_cn": "Strictly effective_date = next_td_strictly_after(date). Never exposes scheduled/rescheduled prior to actual date.",
            "margin_1d_cn": "Strictly datetime.date <= D AND trade_date < D (e.g., 2024-01-02 row sees trade_date == 2023-12-29).",
            "shares_cn_and_treasury_us": "Strictly available.date <= D (counted < D) and next_td_strictly_after(ust_trade_date).",
            "dyn_v2_clusters": "Rebalance anchors every 20td using ONLY <= anchor residual returns; daily metrics strictly <= D.",
            "popularity_cn": "STRICTLY EXCLUDED from 2019-2026 main panel (pure OOS 2025-12-22..2026-12-24).",
        },
        "blacklisted_tables": list(BLACKLISTED_CN_TABLES),
        "blacklist_forensic_audit": blacklist_audit,
        "pit_audit": {
            "hub_v2_manifest_sha256": store.manifest_sha256,
            "total_codes": int(len(codes)),
            "sh_sz_codes": int(len(shsz_codes)),
            "delisted_codes_present": int(len(delisted_codes)),
            "collisions": 0,
            "non_finite_inf_values": int(non_finite_inf_count),
            "financials_same_day_violations": int(same_day_violations),
            "financials_same_day_checked": int(same_day_checked),
            "margin_2024_01_02_spot_check": mrg_spot,
            "dual_cutoff_truncation": trunc_audit,
            "delisted_spot_checks": delisted_spot,
        },
        "panel_summary": {
            "stock_panel_rows": int(len(stage6_panel)),
            "stock_panel_dates": int(stage6_panel["date"].nunique()),
            "stock_panel_codes": int(stage6_panel["code"].nunique()),
            "stock_feature_cols": list(STAGE6_CN_STOCK_ORTH_COLS),
            "popularity_included": False,
            "regime_d1_rows": int(len(regime_d1)),
            "regime_d1_cols": list(STAGE6_CN_REGIME_MACRO_COLS),
        },
        "is_ic_and_fwl_audit": is_ic_audit,
    }

    audit_path = out_dir / "stage6_cn_is_ic_audit.json"
    aud_tmp = audit_path.with_suffix(".json.tmp")
    aud_tmp.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(aud_tmp, audit_path)
    print(f"[Stage6-CN] Saved IS IC & PIT audit report: {audit_path}", flush=True)
    return full_report


if __name__ == "__main__":
    rep = run_stage6_alphapilot_cn_pipeline()
    print("\n=== DUAL CUTOFF TRUNCATION INVARIANCE ===")
    for cut, d in rep["pit_audit"]["dual_cutoff_truncation"].items():
        print(f"  cutoff={cut}: global_max_abs_diff={d['global_max_abs_diff']}")
    print("financials_same_day_violations:", rep["pit_audit"]["financials_same_day_violations"],
          "/", rep["pit_audit"]["financials_same_day_checked"])
    print("margin_2024_01_02_spot_check:", rep["pit_audit"]["margin_2024_01_02_spot_check"])
    for pname, pdat in rep["is_ic_and_fwl_audit"]["pools"].items():
        print(f"\n=== IS (2020-2022) TOP FWL FACTORS: {pname} ===")
        for row in pdat["top_by_abs_fwl_icir_10d"][:5]:
            print(" ", row)
