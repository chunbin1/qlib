"""Reusable Point-in-Time (PIT) SEC EDGAR XBRL Fundamentals & CBOE Option IV Module.

Designed for optional, zero-breaking integration into `us_data_hub/v1` and `us_apex`:
- SEC EDGAR XBRL fundamentals strictly gated by official `filed` date with
  `effective_date = next_trading_day_strictly_after(filed)` (`filed + 1` trading day)
  to eliminate after-hours filing leakage.
- Chronological PIT replay prevents future restatements from leaking backward.
- Exact standalone quarter derivation (Q2 = YTD6 - Q1, Q3 = YTD9 - YTD6, Q4 = FY - YTD9)
  and exact `TTM = FY_prev + YTD_curr - YTD_prev`.
- Split-proof earnings & valuation:
  - Total Net Income SUE (`pit_sue_ni`) is split-invariant.
  - Same-filing (`accn`-matched) comparative EPS YoY (`pit_eps_yoy_growth`, `pit_eps_yoy_accel`)
    is split-invariant.
  - `MktCap_PIT(t) = EntityPublicFloat(d_pf) * close(t-1) / close(d_pf)` cancels all
    retroactive future splits identically and uses strictly `D-1` close.
- CBOE Option IV term structure (`VIX`, `VIX3M`, `VIX9D`, `VVIX`, `SKEW`, `VRP`) and
  Frisch-Waugh-Lovell orthogonalized 60d stock IV shock betas are strictly `D-1` lagged.
"""
from __future__ import annotations

import bisect
import gzip
import json
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

VALID_SEC_FORMS: frozenset[str] = frozenset({"10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "20-F/A"})

DEFAULT_ETFS: frozenset[str] = frozenset({
    "SPY", "QQQ", "SPMO", "BIL", "TLT", "GLD", "IWM",
    "QLD", "SSO", "TNA", "TQQQ", "UPRO",
})

# Canonical 26 orthogonal Stage-3 features (max |Spearman r| <= 0.270 vs existing 81 US Apex features)
# Note: `opt_rv20_to_vix` is excluded because it has r=0.978 cross-sectional redundancy with `vol_20d`.
STAGE3_PIT_FUND_COLS: tuple[str, ...] = (
    "pit_sue_ni",
    "pit_eps_yoy_growth",
    "pit_eps_yoy_accel",
    "pit_rev_yoy_growth",
    "pit_rev_yoy_accel",
    "pit_fcf_to_assets",
    "pit_accruals_quality",
    "pit_op_margin_ttm",
    "pit_gross_margin_ttm",
    "pit_gross_margin_stability",
    "pit_roe_ttm",
    "pit_leverage_delta",
    "pit_earnings_yield",
    "pit_fcf_yield",
    "pit_bm",
    "pit_days_since_filing",
)

STAGE3_OPT_IV_PURE_COLS: tuple[str, ...] = (
    "opt_beta_dvix_60",
    "opt_beta_vrp_60",
    "opt_beta_term_60",
    "opt_beta_skew_60",
    "opt_beta_dvix_x_vrp",
    "opt_beta_dvix_x_term",
)

STAGE3_FILING_IV_COLS: tuple[str, ...] = (
    "pit_filing_freshness",
    "opt_filing_vrp_interact",
    "opt_filing_term_interact",
    "opt_sue_x_vrp",
)

STAGE3_ORTHOGONAL_26_COLS: tuple[str, ...] = (
    *STAGE3_PIT_FUND_COLS,
    *STAGE3_OPT_IV_PURE_COLS,
    *STAGE3_FILING_IV_COLS,
)

STAGE3_OPT_IV_MKT_COLS: tuple[str, ...] = (
    "opt_vix",
    "opt_vix3m",
    "opt_vix_term_ratio",
    "opt_vix_short_slope",
    "opt_vvix",
    "opt_skew",
    "opt_vrp",
    "opt_vrp_z60",
    "opt_vix_z60",
)

FLOW_TAGS: dict[str, list[tuple[str, str]]] = {
    "revenue": [
        ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
        ("us-gaap", "Revenues"),
        ("us-gaap", "SalesRevenueNet"),
        ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax"),
        ("us-gaap", "RevenuesNetOfInterestExpense"),
        ("us-gaap", "RegulatedAndUnregulatedOperatingRevenue"),
        ("us-gaap", "RealEstateRevenueNet"),
        ("us-gaap", "SalesRevenueGoodsNet"),
        ("us-gaap", "SalesRevenueServicesNet"),
        ("us-gaap", "InterestAndDividendIncomeOperating"),
        ("us-gaap", "HealthCareOrganizationRevenue"),
        ("ifrs-full", "Revenue"),
    ],
    "net_income": [
        ("us-gaap", "NetIncomeLoss"),
        ("us-gaap", "NetIncomeLossAvailableToCommonStockholdersBasic"),
        ("us-gaap", "ProfitLoss"),
        ("ifrs-full", "ProfitLossAttributableToOwnersOfParent"),
        ("ifrs-full", "ProfitLoss"),
    ],
    "op_income": [
        ("us-gaap", "OperatingIncomeLoss"),
        ("us-gaap", "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"),
        ("us-gaap", "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"),
        ("ifrs-full", "ProfitLossFromOperatingActivities"),
    ],
    "gross_profit": [
        ("us-gaap", "GrossProfit"),
        ("ifrs-full", "GrossProfit"),
    ],
    "cost_of_rev": [
        ("us-gaap", "CostOfGoodsAndServicesSold"),
        ("us-gaap", "CostOfRevenue"),
        ("us-gaap", "CostOfGoodsSold"),
        ("us-gaap", "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization"),
        ("ifrs-full", "CostOfSales"),
    ],
    "ocf": [
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivities"),
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
        ("ifrs-full", "CashFlowsFromUsedInOperatingActivities"),
    ],
    "capex": [
        ("us-gaap", "PaymentsToAcquirePropertyPlantAndEquipment"),
        ("us-gaap", "PaymentsToAcquireProductiveAssets"),
        ("us-gaap", "PaymentsForCapitalImprovements"),
        ("us-gaap", "PaymentsToAcquireOilAndGasPropertyAndEquipment"),
        ("ifrs-full", "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities"),
    ],
    "eps_diluted": [
        ("us-gaap", "EarningsPerShareDiluted"),
        ("us-gaap", "EarningsPerShareBasic"),
        ("ifrs-full", "DilutedEarningsLossPerShare"),
    ],
}

INSTANT_TAGS: dict[str, list[tuple[str, str]]] = {
    "assets": [("us-gaap", "Assets"), ("ifrs-full", "Assets")],
    "equity": [
        ("us-gaap", "StockholdersEquity"),
        ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
        ("ifrs-full", "EquityAttributableToOwnersOfParent"),
        ("ifrs-full", "Equity"),
    ],
    "lt_debt": [
        ("us-gaap", "LongTermDebtNoncurrent"),
        ("us-gaap", "LongTermDebt"),
        ("us-gaap", "LongTermDebtAndCapitalLeaseObligations"),
        ("us-gaap", "DebtAndCapitalLeaseObligations"),
        ("us-gaap", "LongTermNotesPayable"),
        ("ifrs-full", "NoncurrentFinancialLiabilities"),
    ],
    "public_float": [("dei", "EntityPublicFloat")],
}


def next_trading_day_strictly_after(filed: date, calendar_dates: list[date]) -> int:
    """Return index of first trading day strictly after `filed` (`filed + 1` td)."""
    return bisect.bisect_right(calendar_dates, filed)


def _parse_d(s: str | None) -> date | None:
    if not s or len(s) < 10:
        return None
    try:
        return date(int(s[0:4]), int(s[5:7]), int(s[8:10]))
    except Exception:
        return None


def _classify_dur(days: int) -> str | None:
    if 65 <= days <= 115:
        return "Q"
    if 150 <= days <= 205:
        return "YTD6"
    if 240 <= days <= 295:
        return "YTD9"
    if 330 <= days <= 385:
        return "FY"
    return None


def _pick_unit_records(
    units_dict: dict[str, list[dict[str, Any]]],
    *,
    is_eps: bool,
    preferred_ccy: str | None,
) -> tuple[str | None, list[dict[str, Any]]]:
    if not units_dict:
        return None, []
    if is_eps:
        if preferred_ccy and f"{preferred_ccy}/shares" in units_dict:
            return preferred_ccy, units_dict[f"{preferred_ccy}/shares"]
        if "USD/shares" in units_dict:
            return "USD", units_dict["USD/shares"]
        for k, v in units_dict.items():
            if "/shares" in k:
                return k.split("/")[0], v
        return None, []
    if preferred_ccy and preferred_ccy in units_dict:
        return preferred_ccy, units_dict[preferred_ccy]
    if "USD" in units_dict:
        return "USD", units_dict["USD"]
    best_k = max(units_dict.keys(), key=lambda k: len(units_dict[k]))
    return best_k, units_dict[best_k]


def extract_pit_facts(
    companyfacts_obj: dict[str, Any],
    *,
    cutoff_filed: date | None = None,
) -> tuple[str, dict[str, list[tuple]], dict[str, list[tuple]]]:
    """Extract raw flow/instant XBRL tuples strictly gated by `filed <= cutoff_filed`."""
    facts = companyfacts_obj.get("facts", {})
    ccy_counts: dict[str, int] = defaultdict(int)
    for m_tags in (INSTANT_TAGS["assets"], FLOW_TAGS["net_income"], FLOW_TAGS["revenue"]):
        for tax, tag in m_tags:
            node = facts.get(tax, {}).get(tag)
            if node and "units" in node:
                for u, recs in node["units"].items():
                    if len(u) == 3 and u.isalpha():
                        if cutoff_filed is None:
                            ccy_counts[u] += len(recs)
                        else:
                            ccy_counts[u] += sum(
                                1 for r in recs
                                if (fd := _parse_d(r.get("filed"))) is not None and fd <= cutoff_filed
                            )
    primary_ccy = "USD" if ccy_counts.get("USD", 0) >= 4 else (
        max(ccy_counts, key=lambda k: ccy_counts[k]) if ccy_counts else "USD"
    )

    flow_facts: dict[str, list[tuple]] = {m: [] for m in FLOW_TAGS}
    for metric, tag_list in FLOW_TAGS.items():
        is_eps = metric == "eps_diluted"
        for prio, (tax, tag) in enumerate(tag_list):
            node = facts.get(tax, {}).get(tag)
            if not node or "units" not in node:
                continue
            ccy, recs = _pick_unit_records(node["units"], is_eps=is_eps, preferred_ccy=primary_ccy)
            if ccy != primary_ccy or not recs:
                continue
            for r in recs:
                form = r.get("form", "")
                if form not in VALID_SEC_FORMS:
                    continue
                fd = _parse_d(r.get("filed"))
                sd = _parse_d(r.get("start"))
                ed = _parse_d(r.get("end"))
                val = r.get("val")
                if fd is None or sd is None or ed is None or val is None:
                    continue
                if cutoff_filed is not None and fd > cutoff_filed:
                    continue
                if (ed - fd).days > 15:
                    continue
                dk = _classify_dur((ed - sd).days)
                if dk is None:
                    continue
                try:
                    fval = float(val)
                except Exception:
                    continue
                if np.isfinite(fval):
                    flow_facts[metric].append((fd, prio, sd, ed, dk, fval, str(r.get("accn", "")), form))

    inst_facts: dict[str, list[tuple]] = {m: [] for m in INSTANT_TAGS}
    for metric, tag_list in INSTANT_TAGS.items():
        target_ccy = "USD" if metric == "public_float" else primary_ccy
        for prio, (tax, tag) in enumerate(tag_list):
            node = facts.get(tax, {}).get(tag)
            if not node or "units" not in node:
                continue
            ccy, recs = _pick_unit_records(node["units"], is_eps=False, preferred_ccy=target_ccy)
            if ccy != target_ccy or not recs:
                continue
            for r in recs:
                form = r.get("form", "")
                if form not in VALID_SEC_FORMS:
                    continue
                fd = _parse_d(r.get("filed"))
                ed = _parse_d(r.get("end"))
                val = r.get("val")
                if fd is None or ed is None or val is None:
                    continue
                if cutoff_filed is not None and fd > cutoff_filed:
                    continue
                if (ed - fd).days > 15:
                    continue
                try:
                    fval = float(val)
                except Exception:
                    continue
                if np.isfinite(fval):
                    inst_facts[metric].append((fd, prio, ed, fval, str(r.get("accn", "")), form))

    return primary_ccy, flow_facts, inst_facts


def dedup_flow_state(recs: list[tuple]) -> dict[tuple[date, date], tuple[str, float, date, str]]:
    """Keep latest-filed (tie-break: lowest tag priority index) value for each (start, end)."""
    best: dict[tuple[date, date], tuple[date, int, str, float, str]] = {}
    for fd, prio, sd, ed, dk, val, accn, _form in recs:
        key = (sd, ed)
        prev = best.get(key)
        if prev is None or (fd > prev[0]) or (fd == prev[0] and prio < prev[1]):
            best[key] = (fd, prio, dk, val, accn)
    return {k: (v[2], v[3], v[0], v[4]) for k, v in best.items()}


def derive_quarters_and_ttm(
    period_map: dict[tuple[date, date], tuple[str, float, date, str]],
) -> tuple[list[tuple[date, float]], float | None, date | None]:
    """Derive exact standalone quarters (Q1..Q4) and exact TTM without mixing YTD and Q."""
    if not period_map:
        return [], None, None

    by_kind: dict[str, list[tuple[date, date, float, date]]] = defaultdict(list)
    for (sd, ed), (dk, val, fd, _accn) in period_map.items():
        by_kind[dk].append((sd, ed, val, fd))

    q_by_end: dict[date, tuple[date, float, date]] = {}
    for sd, ed, val, fd in by_kind["Q"]:
        prev = q_by_end.get(ed)
        if prev is None or fd > prev[2]:
            q_by_end[ed] = (sd, val, fd)

    def _has_q_near(ed: date) -> bool:
        return any(abs((qe - ed).days) <= 10 for qe in q_by_end)

    for sd6, ed6, v6, fd6 in by_kind["YTD6"]:
        if not _has_q_near(ed6):
            for sd1, ed1, v1, _ in by_kind["Q"]:
                if abs((sd6 - sd1).days) <= 7 and 65 <= (ed6 - ed1).days <= 115:
                    q_by_end[ed6] = (ed1 + timedelta(days=1), v6 - v1, fd6)
                    break

    for sd9, ed9, v9, fd9 in by_kind["YTD9"]:
        if not _has_q_near(ed9):
            for sd6, ed6, v6, _ in by_kind["YTD6"]:
                if abs((sd9 - sd6).days) <= 7 and 65 <= (ed9 - ed6).days <= 115:
                    q_by_end[ed9] = (ed6 + timedelta(days=1), v9 - v6, fd9)
                    break

    for sd12, ed12, v12, fd12 in by_kind["FY"]:
        if not _has_q_near(ed12):
            for sd9, ed9, v9, _ in by_kind["YTD9"]:
                if abs((sd12 - sd9).days) <= 7 and 65 <= (ed12 - ed9).days <= 115:
                    q_by_end[ed12] = (ed9 + timedelta(days=1), v12 - v9, fd12)
                    break

    q_clean: list[tuple[date, float]] = []
    for ed, (_sd, val, _fd) in sorted(q_by_end.items(), key=lambda x: x[0]):
        if q_clean and (ed - q_clean[-1][0]).days <= 15:
            q_clean[-1] = (ed, val)
        else:
            q_clean.append((ed, val))

    latest_end = max(ed for (_sd, ed) in period_map)
    ttm: float | None = None
    fys = sorted(by_kind["FY"], key=lambda x: x[1])
    if fys and abs((fys[-1][1] - latest_end).days) <= 10:
        ttm = fys[-1][2]
    else:
        ytd_cands = [
            (dk, sd, ed, val, fd)
            for dk in ("YTD9", "YTD6", "Q")
            for sd, ed, val, fd in by_kind[dk]
            if abs((ed - latest_end).days) <= 10
        ]
        if ytd_cands and fys:
            dk_rank = {"YTD9": 3, "YTD6": 2, "Q": 1}
            ytd_cands.sort(key=lambda x: (dk_rank[x[0]], x[4]), reverse=True)
            dk_c, sd_c, ed_c, v_c, _ = ytd_cands[0]
            fy_prev = next(((sd_f, ed_f, v_f) for sd_f, ed_f, v_f, _ in reversed(fys) if -10 <= (sd_c - ed_f).days <= 15), None)
            if fy_prev is not None:
                for sd_p, ed_p, v_p, _ in by_kind[dk_c]:
                    if abs((sd_p - fy_prev[0]).days) <= 10 and 345 <= (ed_c - ed_p).days <= 385:
                        ttm = fy_prev[2] + v_c - v_p
                        break
        if ttm is None and len(q_clean) >= 4:
            q4 = q_clean[-4:]
            if 240 <= (q4[-1][0] - q4[0][0]).days <= 310:
                ttm = float(sum(v for _, v in q4))
        if ttm is None and fys:
            ttm = fys[-1][2]

    return q_clean, ttm, latest_end


def compute_same_filing_eps_yoy(eps_recs: list[tuple]) -> list[tuple[date, float]]:
    """Split-proof EPS YoY growth computed strictly from comparative periods within the SAME `accn`."""
    by_accn: dict[str, list[tuple[date, date, str, float, date, int]]] = defaultdict(list)
    for fd, prio, sd, ed, dk, val, accn, _form in eps_recs:
        if dk in ("Q", "FY"):
            by_accn[accn].append((sd, ed, dk, val, fd, prio))

    yoy_by_end: dict[date, tuple[date, float]] = {}
    for _accn, items in by_accn.items():
        ded: dict[tuple[date, date, str], tuple[float, date, int]] = {}
        for sd, ed, dk, val, fd, prio in items:
            k = (sd, ed, dk)
            if k not in ded or prio < ded[k][2]:
                ded[k] = (val, fd, prio)
        for target_dk in ("Q", "FY"):
            sub = sorted([(sd, ed, v, fd) for (sd, ed, dk), (v, fd, _) in ded.items() if dk == target_dk], key=lambda x: x[1])
            if len(sub) < 2:
                continue
            _sd_c, ed_c, v_c, fd_c = sub[-1]
            prior_v, best_dist = None, 999
            for _sd_p, ed_p, v_p, _ in sub[:-1]:
                diff = (ed_c - ed_p).days
                if 340 <= diff <= 390 and abs(diff - 365) < best_dist:
                    best_dist = abs(diff - 365)
                    prior_v = v_p
            if prior_v is not None:
                g = float(np.clip((v_c - prior_v) / (abs(prior_v) + 0.10), -5.0, 5.0))
                prev = yoy_by_end.get(ed_c)
                if prev is None or fd_c > prev[0]:
                    yoy_by_end[ed_c] = (fd_c, g)
                if target_dk == "Q":
                    break
    return [(ed, val) for ed, (_fd, val) in sorted(yoy_by_end.items(), key=lambda x: x[0])]


def compute_split_safe_pit_mktcap(
    public_float_usd: float,
    close_d_pf: float,
    close_t_minus_1: np.ndarray,
) -> np.ndarray:
    """Compute split-invariant PIT market cap using D-1 close and EntityPublicFloat anchor."""
    if not (np.isfinite(public_float_usd) and public_float_usd > 1e6 and np.isfinite(close_d_pf) and close_d_pf > 0):
        return np.full_like(close_t_minus_1, np.nan, dtype=np.float64)
    return np.where(
        np.isfinite(close_t_minus_1) & (close_t_minus_1 > 0),
        public_float_usd * (close_t_minus_1 / close_d_pf),
        np.nan,
    )


def rolling_bivariate_beta_x2(
    R: pd.DataFrame,
    x1: pd.Series,
    x2: pd.Series,
    *,
    win: int = 60,
    min_periods: int = 40,
) -> pd.DataFrame:
    """Causal Frisch-Waugh-Lovell rolling OLS partial slope of R on x2 controlling for x1."""
    r_arr = np.clip(R.to_numpy(dtype=np.float64), -0.30, 0.30)
    x1_arr = x1.to_numpy(dtype=np.float64)
    x2_arr = x2.to_numpy(dtype=np.float64)
    T, N = r_arr.shape
    out = np.full((T, N), np.nan, dtype=np.float32)

    valid_x = np.isfinite(x1_arr) & np.isfinite(x2_arr)
    for t in range(min_periods - 1, T):
        s0 = max(0, t - win + 1)
        vx = valid_x[s0 : t + 1]
        if vx.sum() < min_periods:
            continue
        sub_r = r_arr[s0 : t + 1, :][vx]
        sub_x1 = x1_arr[s0 : t + 1][vx]
        sub_x2 = x2_arr[s0 : t + 1][vx]

        ok = np.isfinite(sub_r)
        cnt = ok.sum(axis=0)
        elig = cnt >= min_periods
        if not elig.any():
            continue

        r_e = np.where(ok[:, elig], sub_r[:, elig], 0.0)
        m_e = ok[:, elig].astype(np.float64)
        n_e = cnt[elig].astype(np.float64)
        x1_e = sub_x1[:, None] * m_e
        x2_e = sub_x2[:, None] * m_e

        dr = (r_e - (r_e.sum(axis=0) / n_e)[None, :]) * m_e
        d1 = (x1_e - (x1_e.sum(axis=0) / n_e)[None, :]) * m_e
        d2 = (x2_e - (x2_e.sum(axis=0) / n_e)[None, :]) * m_e

        s11 = (d1 * d1).sum(axis=0)
        s22 = (d2 * d2).sum(axis=0)
        s12 = (d1 * d2).sum(axis=0)
        s1r = (d1 * dr).sum(axis=0)
        s2r = (d2 * dr).sum(axis=0)

        det = s11 * s22 - s12 * s12
        denom_ok = (det > 1e-12 * s11 * s22) & (s11 > 1e-12) & (s22 > 1e-12)
        beta2 = np.where(denom_ok, (s11 * s2r - s12 * s1r) / np.where(denom_ok, det, 1.0), np.nan)
        out[t, elig] = beta2.astype(np.float32)

    return pd.DataFrame(out, index=R.index, columns=R.columns)


def load_optional_stage3_panels(
    hub_root: Path | str | None = None,
    fallback_dir: Path | str | None = None,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Gracefully load optional Stage-3 orthogonal panel & D-1 market IV table (None if absent)."""
    candidates = []
    if hub_root is not None:
        hr = Path(hub_root).expanduser()
        candidates.append((
            hr / "silver" / "fundamentals" / "stage3_orthogonal_panel.parquet",
            hr / "silver" / "regime" / "market_opt_iv_d1.parquet",
        ))
    if fallback_dir is not None:
        fd = Path(fallback_dir).expanduser()
        candidates.append((
            fd / "stage3_orthogonal_panel.parquet",
            fd / "market_opt_iv_d1.parquet",
        ))
    for panel_p, mkt_p in candidates:
        if panel_p.is_file() and mkt_p.is_file():
            return pd.read_parquet(panel_p), pd.read_parquet(mkt_p)
    return None, None
