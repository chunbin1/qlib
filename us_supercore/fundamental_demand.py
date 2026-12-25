"""Strict Point-in-Time (PIT) SEC EDGAR Front-End Demand & Supply-Chain Resonance Builder.

Zero-Lookahead Guarantees:
1. Every SEC XBRL fact is gated strictly by SEC official `filed` date and becomes visible
   on `effective_date = next_td_strictly_after(filed)` (`bisect_right` on trading calendar).
   Facts filed on date `D` are NEVER visible on date `D` (prevents after-hours leakage).
2. Chronological PIT replay: at each `filed` date `f`, only facts with `filed <= f` enter
   the cumulative state; future restatements NEVER leak backward. Primary currency detection
   is also strictly gated by `filed <= cutoff_filed`.
3. Truncation invariance: building up to `end_date = D` strictly truncates SEC facts to
   `filed < D` (since `filed >= D` cannot be effective on or before `D`) and all price/panel
   inputs to `<= D`, guaranteeing 0.0 max diff on all dates `<= D`.
4. Supply-chain resonance (`sc_customer_capex_pull`, `sc_upstream_confirm`, `sc_peer_breadth`)
   is computed strictly within each single date `D` cross-section using only `<= D` PIT
   values, with strict leave-one-out exclusion of self (`j != i`).
5. Asset-light industries (banks, insurers, pure SaaS) without meaningful physical inventory
   yield `NaN` for inventory metrics (`pit_inv_tightness`, `pit_dio_days`, `pit_dio_yoy_delta`)
   without crashing or distorting `z_demand_fund`.
"""
from __future__ import annotations

import bisect
import gzip
import json
import math
import os
import time
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from us_data_hub.v1.hub import LEGACY_SUPERCORE_CACHE
from us_supercore.supply_chain_graph import (
    ECOSYSTEM_DEFS,
    collect_supply_chain_regime_boundaries,
    load_supply_chain_map,
    resolve_ecosystem_edges_as_of,
    resolve_symbol_ecosystem,
)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

DEFAULT_STAGE3_RAW_SEC_DIR = Path("~/.qlib/us_opt_roadmap/stage3/raw_sec").expanduser()
DEFAULT_STAGE3_FACTS_DIR = DEFAULT_STAGE3_RAW_SEC_DIR / "companyfacts"
DEFAULT_STAGE3_CIK_MAP_PATH = DEFAULT_STAGE3_RAW_SEC_DIR / "symbol_cik_map.json"
DEFAULT_SEC_ON_DEMAND_DIR = LEGACY_SUPERCORE_CACHE / "sec_on_demand"
DEFAULT_ALPHAPILOT_CIKS_PATH = LEGACY_SUPERCORE_CACHE / "alphapilot_raw" / "ciks_us.parquet"

SEC_USER_AGENT = "cb-quant-research/1.0 (quant-research@cb-quant.local)"
VALID_FORMS = frozenset({"10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "20-F/A"})

PIT_DEMAND_RAW_COLS: tuple[str, ...] = (
    "pit_inv_tightness",
    "pit_dio_days",
    "pit_dio_yoy_delta",
    "pit_gm_ttm",
    "pit_gm_qoq_delta",
    "pit_rev_yoy",
    "pit_rev_accel",
    "pit_backlog_yoy",
    "pit_capex_yoy",
)

SC_RESONANCE_COLS: tuple[str, ...] = (
    "sc_customer_capex_pull",
    "sc_upstream_confirm",
    "sc_peer_breadth",
)

FUNDAMENTAL_SIGNAL_COLS: tuple[str, ...] = (
    "date",
    "symbol",
    "score_supercore_fund",
    "score_fund_raw_pre_veto",
    "z_demand_fund",
    "z_tree_cond",
    "is_blowoff_reversal",
    "demand_cycle_stage",
    "sc_ecosystem",
    "sc_ecosystem_label",
    "pit_inv_tightness",
    "pit_dio_days",
    "pit_dio_yoy_delta",
    "pit_gm_ttm",
    "pit_gm_qoq_delta",
    "pit_rev_yoy",
    "pit_rev_accel",
    "pit_backlog_yoy",
    "pit_capex_yoy",
    "sc_customer_capex_pull",
    "sc_upstream_confirm",
    "sc_peer_breadth",
)

DEMAND_CYCLE_LABELS: dict[str, str] = {
    "expansion": "景气扩张共振",
    "divergence": "高位量价/景气背离",
    "reversal_risk": "暴涨高位退潮风险",
    "recovery": "低位底部修复",
    "neutral": "供需中性震荡",
}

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
    "capex": [
        ("us-gaap", "PaymentsToAcquirePropertyPlantAndEquipment"),
        ("us-gaap", "PaymentsToAcquireProductiveAssets"),
        ("us-gaap", "PaymentsForCapitalImprovements"),
        ("us-gaap", "PaymentsToAcquireOilAndGasPropertyAndEquipment"),
        ("ifrs-full", "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities"),
    ],
}

INSTANT_TAGS: dict[str, list[tuple[str, str]]] = {
    "inventory": [
        ("us-gaap", "InventoryNet"),
        ("us-gaap", "Inventories"),
        ("us-gaap", "InventoryGross"),
        ("us-gaap", "InventoryFinishedGoodsAndWorkInProcess"),
        ("ifrs-full", "Inventories"),
    ],
    "backlog": [
        ("us-gaap", "ContractWithCustomerLiability"),
        ("us-gaap", "DeferredRevenue"),
        ("us-gaap", "ContractWithCustomerLiabilityCurrent"),
        ("us-gaap", "DeferredRevenueCurrent"),
        ("us-gaap", "ContractWithCustomerLiabilityNoncurrent"),
        ("ifrs-full", "ContractLiabilities"),
        ("ifrs-full", "DeferredIncome"),
    ],
}


# ---------------------------------------------------------------------------
# Low-Level XBRL Parsing & Strictly Causal PIT Timeline Replay
# ---------------------------------------------------------------------------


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


def _pick_unit_records(units_dict: dict[str, Any], preferred_ccy: str | None) -> tuple[str | None, list[dict[str, Any]]]:
    if not units_dict:
        return None, []
    if preferred_ccy and preferred_ccy in units_dict:
        return preferred_ccy, units_dict[preferred_ccy]
    if "USD" in units_dict:
        return "USD", units_dict["USD"]
    alpha3 = [k for k in units_dict if len(k) == 3 and k.isalpha()]
    if not alpha3:
        return None, []
    best_k = max(alpha3, key=lambda k: len(units_dict[k]))
    return best_k, units_dict[best_k]


def _extract_demand_raw_facts(
    obj: dict[str, Any],
    cutoff_filed: date | None = None,
) -> tuple[str, dict[str, list[tuple]], dict[str, list[tuple]]]:
    """Extract raw flow & instant facts strictly gated by `filed <= cutoff_filed`."""
    facts = obj.get("facts", {})
    if not isinstance(facts, dict):
        return "USD", {m: [] for m in FLOW_TAGS}, {m: [] for m in INSTANT_TAGS}

    # Primary currency detection strictly gated by cutoff_filed (zero future leakage!)
    ccy_counts: dict[str, int] = defaultdict(int)
    for m_tags in (FLOW_TAGS["revenue"], FLOW_TAGS["capex"], INSTANT_TAGS["inventory"]):
        for tax, tag in m_tags:
            node = facts.get(tax, {}).get(tag)
            if not node or "units" not in node:
                continue
            for u, recs in node["units"].items():
                if len(u) == 3 and u.isalpha():
                    if cutoff_filed is None:
                        ccy_counts[u] += len(recs)
                    else:
                        cnt = 0
                        for r in recs:
                            fd = _parse_d(r.get("filed"))
                            if fd is not None and fd <= cutoff_filed:
                                cnt += 1
                        ccy_counts[u] += cnt

    primary_ccy = (
        "USD"
        if ccy_counts.get("USD", 0) >= 4
        else (max(ccy_counts, key=lambda k: ccy_counts[k]) if ccy_counts else "USD")
    )

    flow_facts: dict[str, list[tuple]] = {m: [] for m in FLOW_TAGS}
    for metric, tag_list in FLOW_TAGS.items():
        for prio, (tax, tag) in enumerate(tag_list):
            node = facts.get(tax, {}).get(tag)
            if not node or "units" not in node:
                continue
            ccy, recs = _pick_unit_records(node["units"], preferred_ccy=primary_ccy)
            if ccy != primary_ccy or not recs:
                continue
            for r in recs:
                form = r.get("form", "")
                if form not in VALID_FORMS:
                    continue
                fd = _parse_d(r.get("filed"))
                sd = _parse_d(r.get("start"))
                ed = _parse_d(r.get("end"))
                val = r.get("val")
                if fd is None or sd is None or ed is None or val is None:
                    continue
                if cutoff_filed is not None and fd > cutoff_filed:
                    continue
                # Guard against corrupted future-dated end dates (> filed + 15d impossible)
                if (ed - fd).days > 15:
                    continue
                dk = _classify_dur((ed - sd).days)
                if dk is None:
                    continue
                try:
                    fval = float(val)
                except Exception:
                    continue
                if not math.isfinite(fval):
                    continue
                flow_facts[metric].append((fd, prio, sd, ed, dk, fval, str(r.get("accn", "")), form))

    inst_facts: dict[str, list[tuple]] = {m: [] for m in INSTANT_TAGS}
    for metric, tag_list in INSTANT_TAGS.items():
        for prio, (tax, tag) in enumerate(tag_list):
            node = facts.get(tax, {}).get(tag)
            if not node or "units" not in node:
                continue
            ccy, recs = _pick_unit_records(node["units"], preferred_ccy=primary_ccy)
            if ccy != primary_ccy or not recs:
                continue
            for r in recs:
                form = r.get("form", "")
                if form not in VALID_FORMS:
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
                if not math.isfinite(fval):
                    continue
                inst_facts[metric].append((fd, prio, ed, fval, str(r.get("accn", "")), form))

    return primary_ccy, flow_facts, inst_facts


def _dedup_flow_state(recs: list[tuple]) -> dict[tuple[date, date], tuple[str, float, date, str]]:
    """Keep latest-filed (tie-break: lowest prio) value for each (start, end) period."""
    best: dict[tuple[date, date], tuple[date, int, str, float, str]] = {}
    for fd, prio, sd, ed, dk, val, accn, _form in recs:
        key = (sd, ed)
        prev = best.get(key)
        if prev is None or (fd > prev[0]) or (fd == prev[0] and prio < prev[1]):
            best[key] = (fd, prio, dk, val, accn)
    return {k: (v[2], v[3], v[0], v[4]) for k, v in best.items()}


def _dedup_inst_state(recs: list[tuple]) -> dict[date, tuple[float, date, int]]:
    """Keep latest-filed (tie-break: lowest prio) value for each instant end date."""
    best: dict[date, tuple[date, int, float]] = {}
    for fd, prio, ed, val, _accn, _form in recs:
        prev = best.get(ed)
        if prev is None or (fd > prev[0]) or (fd == prev[0] and prio < prev[1]):
            best[ed] = (fd, prio, val)
    return {k: (v[2], v[0], v[1]) for k, v in best.items()}


def _derive_quarters_and_ttm(
    period_map: dict[tuple[date, date], tuple[str, float, date, str]],
) -> tuple[list[tuple[date, float]], list[tuple[date, float]], float | None, date | None]:
    """Derive exact standalone quarters, FY series, latest TTM, and latest period end."""
    if not period_map:
        return [], [], None, None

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
        if _has_q_near(ed6):
            continue
        for sd1, ed1, v1, _ in by_kind["Q"]:
            if abs((sd6 - sd1).days) <= 7 and 65 <= (ed6 - ed1).days <= 115:
                q_by_end[ed6] = (ed1 + timedelta(days=1), v6 - v1, fd6)
                break

    for sd9, ed9, v9, fd9 in by_kind["YTD9"]:
        if _has_q_near(ed9):
            continue
        for sd6, ed6, v6, _ in by_kind["YTD6"]:
            if abs((sd9 - sd6).days) <= 7 and 65 <= (ed9 - ed6).days <= 115:
                q_by_end[ed9] = (ed6 + timedelta(days=1), v9 - v6, fd9)
                break

    for sd12, ed12, v12, fd12 in by_kind["FY"]:
        if _has_q_near(ed12):
            continue
        for sd9, ed9, v9, _ in by_kind["YTD9"]:
            if abs((sd12 - sd9).days) <= 7 and 65 <= (ed12 - ed9).days <= 115:
                q_by_end[ed12] = (ed9 + timedelta(days=1), v12 - v9, fd12)
                break

    q_sorted_raw = sorted(q_by_end.items(), key=lambda x: x[0])
    q_clean: list[tuple[date, float]] = []
    for ed, (_sd, val, _fd) in q_sorted_raw:
        if q_clean and (ed - q_clean[-1][0]).days <= 15:
            q_clean[-1] = (ed, val)
        else:
            q_clean.append((ed, val))

    fy_raw = sorted(by_kind["FY"], key=lambda x: (x[1], x[3]))
    fy_clean: list[tuple[date, float]] = []
    for _sd, ed, val, _fd in fy_raw:
        if fy_clean and (ed - fy_clean[-1][0]).days <= 15:
            fy_clean[-1] = (ed, val)
        else:
            fy_clean.append((ed, val))

    all_ends = [ed for (_sd, ed) in period_map]
    latest_end = max(all_ends)

    ttm: float | None = None
    fys = sorted(by_kind["FY"], key=lambda x: x[1])
    if fys and abs((fys[-1][1] - latest_end).days) <= 10:
        ttm = fys[-1][2]
    else:
        ytd_cands = []
        for dk in ("YTD9", "YTD6", "Q"):
            for sd, ed, val, fd in by_kind[dk]:
                if abs((ed - latest_end).days) <= 10:
                    ytd_cands.append((dk, sd, ed, val, fd))
        if ytd_cands and fys:
            dk_rank = {"YTD9": 3, "YTD6": 2, "Q": 1}
            ytd_cands.sort(key=lambda x: (dk_rank[x[0]], x[4]), reverse=True)
            dk_c, sd_c, ed_c, v_c, _ = ytd_cands[0]
            fy_prev = None
            for sd_f, ed_f, v_f, _ in reversed(fys):
                if -10 <= (sd_c - ed_f).days <= 15:
                    fy_prev = (sd_f, ed_f, v_f)
                    break
            if fy_prev is not None:
                for sd_p, ed_p, v_p, _ in by_kind[dk_c]:
                    if abs((sd_p - fy_prev[0]).days) <= 10 and 345 <= (ed_c - ed_p).days <= 385:
                        ttm = fy_prev[2] + v_c - v_p
                        break
        if ttm is None and len(q_clean) >= 4:
            q4 = q_clean[-4:]
            span = (q4[-1][0] - q4[0][0]).days
            if 240 <= span <= 310:
                ttm = float(sum(v for _, v in q4))
        if ttm is None and fys:
            ttm = fys[-1][2]

    return q_clean, fy_clean, ttm, latest_end


def _find_near_val(series: list[tuple[date, float]], target_end: date, max_days: int = 15) -> float | None:
    best = None
    best_dist = max_days + 1
    for ed, val in series:
        dist = abs((target_end - ed).days)
        if dist <= max_days and dist < best_dist:
            best_dist = dist
            best = val
    return best


def _find_yoy_val(series: list[tuple[date, float]], target_end: date) -> float | None:
    """Find value roughly 1 year before target_end (340..390 days)."""
    best = None
    best_dist = 999
    for ed, val in series:
        diff = (target_end - ed).days
        if 340 <= diff <= 390:
            dist = abs(diff - 365)
            if dist < best_dist:
                best_dist = dist
                best = val
    return best


def _compute_same_tag_backlog_yoy(backlog_recs: list[tuple]) -> float:
    """Compute YoY deferred revenue / contract liability growth strictly within the same XBRL tag priority."""
    if not backlog_recs:
        return np.nan
    by_prio: dict[int, list[tuple]] = defaultdict(list)
    for rec in backlog_recs:
        by_prio[rec[1]].append(rec)

    # Determine latest overall backlog end date to avoid using stale abandoned tags
    all_ends = [rec[2] for rec in backlog_recs]
    if not all_ends:
        return np.nan
    latest_overall = max(all_ends)

    for prio in sorted(by_prio.keys()):
        ded = _dedup_inst_state(by_prio[prio])
        series = sorted([(ed, v) for ed, (v, _fd, _p) in ded.items()])
        if len(series) < 2:
            continue
        ed_c, v_c = series[-1]
        if (latest_overall - ed_c).days > 180:
            continue
        v_p = _find_yoy_val(series[:-1], ed_c)
        if v_p is not None and v_p > 1e5 and v_c >= 0.0:
            return float(np.clip((v_c - v_p) / v_p, -1.0, 3.0))
    return np.nan


def build_cik_demand_timeline_from_obj(
    obj: dict[str, Any],
    *,
    cutoff_filed: date | None = None,
    min_eval_date: date = date(2012, 1, 1),
) -> dict[str, Any]:
    """Chronologically replay SEC XBRL companyfacts dict and emit strictly PIT demand snapshots.

    Each snapshot at `filed` uses ONLY facts with `filed <= f_date` (zero backward restatement leak).
    """
    primary_ccy, flow_facts, inst_facts = _extract_demand_raw_facts(obj, cutoff_filed=cutoff_filed)

    all_filed_dates: set[date] = set()
    for m in ("revenue", "gross_profit", "cost_of_rev", "capex"):
        for r in flow_facts[m]:
            all_filed_dates.add(r[0])
    for m in ("inventory", "backlog"):
        for r in inst_facts[m]:
            all_filed_dates.add(r[0])

    if not all_filed_dates:
        return {"primary_ccy": primary_ccy, "snapshots": []}

    sorted_fds = sorted(all_filed_dates)
    eval_fds = [d for d in sorted_fds if d >= min_eval_date]
    if not eval_fds:
        return {"primary_ccy": primary_ccy, "snapshots": []}

    for m in flow_facts:
        flow_facts[m].sort(key=lambda x: x[0])
    for m in inst_facts:
        inst_facts[m].sort(key=lambda x: x[0])

    flow_ptrs = {m: 0 for m in flow_facts}
    inst_ptrs = {m: 0 for m in inst_facts}
    cum_flow: dict[str, list[tuple]] = {m: [] for m in flow_facts}
    cum_inst: dict[str, list[tuple]] = {m: [] for m in inst_facts}

    snapshots: list[dict[str, Any]] = []

    for f_date in eval_fds:
        for m, recs in flow_facts.items():
            p = flow_ptrs[m]
            n = len(recs)
            while p < n and recs[p][0] <= f_date:
                cum_flow[m].append(recs[p])
                p += 1
            flow_ptrs[m] = p

        for m, recs in inst_facts.items():
            p = inst_ptrs[m]
            n = len(recs)
            while p < n and recs[p][0] <= f_date:
                cum_inst[m].append(recs[p])
                p += 1
            inst_ptrs[m] = p

        rev_q, rev_fy, rev_ttm, rev_end = _derive_quarters_and_ttm(_dedup_flow_state(cum_flow["revenue"]))
        gp_q, _gp_fy, gp_ttm, _ = _derive_quarters_and_ttm(_dedup_flow_state(cum_flow["gross_profit"]))
        cor_q, _cor_fy, cor_ttm, _ = _derive_quarters_and_ttm(_dedup_flow_state(cum_flow["cost_of_rev"]))
        capex_q, capex_fy, capex_ttm, _ = _derive_quarters_and_ttm(_dedup_flow_state(cum_flow["capex"]))

        if gp_ttm is None and rev_ttm is not None and cor_ttm is not None:
            gp_ttm = rev_ttm - cor_ttm
        if not gp_q and rev_q and cor_q:
            gp_q = []
            for ed, rv in rev_q:
                cv = _find_near_val(cor_q, ed, max_days=7)
                if cv is not None:
                    gp_q.append((ed, rv - cv))

        inv_map = _dedup_inst_state(cum_inst["inventory"])
        inv_series = sorted([(ed, v) for ed, (v, _fd, _p) in inv_map.items()])

        if rev_end is None and not inv_series:
            continue

        # 1. Revenue YoY & Acceleration
        pit_rev_yoy = np.nan
        pit_rev_accel = np.nan
        if len(rev_q) >= 5:
            rev_yoys: list[float] = []
            for ed, v in rev_q[-6:]:
                vp = _find_yoy_val(rev_q, ed)
                if vp is not None and vp > 1e5:
                    rev_yoys.append(float(np.clip((v - vp) / vp, -1.0, 3.0)))
            if rev_yoys:
                pit_rev_yoy = rev_yoys[-1]
                if len(rev_yoys) >= 2:
                    pit_rev_accel = float(np.clip(rev_yoys[-1] - rev_yoys[-2], -2.0, 2.0))
        elif len(rev_fy) >= 2:
            # Annual-only 20-F fallback (e.g. ADRs)
            ed_c, v_c = rev_fy[-1]
            vp = _find_yoy_val(rev_fy[:-1], ed_c)
            if vp is not None and vp > 1e5:
                pit_rev_yoy = float(np.clip((v_c - vp) / vp, -1.0, 3.0))
                if len(rev_fy) >= 3:
                    ed_p, v_p = rev_fy[-2]
                    vpp = _find_yoy_val(rev_fy[:-2], ed_p)
                    if vpp is not None and vpp > 1e5:
                        g_prev = float(np.clip((v_p - vpp) / vpp, -1.0, 3.0))
                        pit_rev_accel = float(np.clip(pit_rev_yoy - g_prev, -2.0, 2.0))

        # 2. Gross Margin TTM & Sequential QoQ Inflection
        pit_gm_ttm = np.nan
        if gp_ttm is not None and rev_ttm is not None and rev_ttm > 1e6:
            pit_gm_ttm = float(np.clip(gp_ttm / rev_ttm, -0.5, 1.0))

        pit_gm_qoq_delta = np.nan
        if len(gp_q) >= 2 and len(rev_q) >= 2:
            gm_q_series: list[tuple[date, float]] = []
            for ed, gv in gp_q[-8:]:
                rv = _find_near_val(rev_q, ed, max_days=7)
                if rv is not None and rv > 1e5:
                    gm_q_series.append((ed, float(np.clip(gv / rv, -0.5, 1.0))))
            if len(gm_q_series) >= 2:
                gap_d = (gm_q_series[-1][0] - gm_q_series[-2][0]).days
                if 60 <= gap_d <= 130:
                    pit_gm_qoq_delta = float(np.clip(gm_q_series[-1][1] - gm_q_series[-2][1], -0.5, 0.5))

        # 3. Inventory Tightness Cycle (DIO, ΔDIO YoY, Rev_YoY - Inv_YoY)
        # Asset-light industries without meaningful inventory stay NaN!
        pit_dio_days = np.nan
        pit_dio_yoy_delta = np.nan
        pit_inv_tightness = np.nan
        if inv_series and (rev_q or (rev_ttm is not None and rev_end is not None)):
            inv_end, inv_val = inv_series[-1]
            # Ensure inventory snapshot is not stale relative to latest revenue
            inv_fresh = rev_end is None or abs((rev_end - inv_end).days) <= 190
            if inv_fresh and inv_val > 0.0:
                q_rev_curr = _find_near_val(rev_q, inv_end, max_days=15) if rev_q else None
                if (q_rev_curr is None or q_rev_curr <= 1e5) and rev_ttm is not None and rev_ttm > 4e5:
                    if rev_end is not None and abs((rev_end - inv_end).days) <= 15:
                        q_rev_curr = rev_ttm / 4.0
                if q_rev_curr is not None and q_rev_curr > 1e5:
                    # Exclude negligible incidental supplies/accessories in asset-light cloud/software/financials (DIO < 4.5d)
                    if (inv_val / q_rev_curr) >= 0.05:
                        pit_dio_days = float(np.clip(inv_val / q_rev_curr * 90.0, 4.5, 720.0))
                        inv_prev = _find_yoy_val(inv_series[:-1], inv_end)
                        q_rev_prev = _find_yoy_val(rev_q, inv_end) if rev_q else None
                        if inv_prev is not None and inv_prev > 1e5:
                            inv_yoy = float(np.clip((inv_val - inv_prev) / inv_prev, -1.0, 3.0))
                            if q_rev_prev is not None and q_rev_prev > 1e5:
                                dio_prev = float(np.clip(inv_prev / q_rev_prev * 90.0, 1.0, 720.0))
                                pit_dio_yoy_delta = float(np.clip(pit_dio_days - dio_prev, -180.0, 180.0))
                                rev_q_yoy = float(np.clip((q_rev_curr - q_rev_prev) / q_rev_prev, -1.0, 3.0))
                                pit_inv_tightness = float(np.clip(rev_q_yoy - inv_yoy, -2.0, 2.0))
                            elif math.isfinite(pit_rev_yoy):
                                pit_inv_tightness = float(np.clip(pit_rev_yoy - inv_yoy, -2.0, 2.0))

        # 4. Order Backlog / Deferred Revenue Reservoir (strictly same-tag YoY)
        pit_backlog_yoy = _compute_same_tag_backlog_yoy(cum_inst["backlog"])

        # 5. CapEx Expansion YoY (prefer smoothed 4Q sum YoY -> standalone Q YoY -> FY YoY)
        pit_capex_yoy = np.nan
        if len(capex_q) >= 8:
            c_end = capex_q[-1][0]
            # Trailing 4 quarters vs prior-year 4 quarters
            q4_curr = capex_q[-4:]
            span_c = (q4_curr[-1][0] - q4_curr[0][0]).days
            if 240 <= span_c <= 315:
                cap4_c = abs(sum(v for _, v in q4_curr))
                # Find prior-year 4Q window ending ~365 days before c_end
                prev_idx = None
                best_d = 999
                for idx in range(3, len(capex_q) - 1):
                    diff = (c_end - capex_q[idx][0]).days
                    if 340 <= diff <= 390 and abs(diff - 365) < best_d:
                        best_d = abs(diff - 365)
                        prev_idx = idx
                if prev_idx is not None:
                    q4_prev = capex_q[prev_idx - 3 : prev_idx + 1]
                    span_p = (q4_prev[-1][0] - q4_prev[0][0]).days
                    if 240 <= span_p <= 315:
                        cap4_p = abs(sum(v for _, v in q4_prev))
                        if cap4_p > 1e5:
                            pit_capex_yoy = float(np.clip((cap4_c - cap4_p) / cap4_p, -1.0, 3.0))
        if not math.isfinite(pit_capex_yoy) and len(capex_q) >= 5:
            ed_c, v_c = capex_q[-1]
            vp = _find_yoy_val(capex_q[:-1], ed_c)
            if vp is not None and abs(vp) > 1e5:
                pit_capex_yoy = float(np.clip((abs(v_c) - abs(vp)) / abs(vp), -1.0, 3.0))
        if not math.isfinite(pit_capex_yoy) and len(capex_fy) >= 2:
            ed_c, v_c = capex_fy[-1]
            vp = _find_yoy_val(capex_fy[:-1], ed_c)
            if vp is not None and abs(vp) > 1e5:
                pit_capex_yoy = float(np.clip((abs(v_c) - abs(vp)) / abs(vp), -1.0, 3.0))

        snapshots.append(
            {
                "filed": f_date,
                "stmt_end": rev_end or (inv_series[-1][0] if inv_series else f_date),
                "pit_inv_tightness": pit_inv_tightness,
                "pit_dio_days": pit_dio_days,
                "pit_dio_yoy_delta": pit_dio_yoy_delta,
                "pit_gm_ttm": pit_gm_ttm,
                "pit_gm_qoq_delta": pit_gm_qoq_delta,
                "pit_rev_yoy": pit_rev_yoy,
                "pit_rev_accel": pit_rev_accel,
                "pit_backlog_yoy": pit_backlog_yoy,
                "pit_capex_yoy": pit_capex_yoy,
            }
        )

    return {"primary_ccy": primary_ccy, "snapshots": snapshots}


def _load_json_or_gz(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def build_cik_demand_timeline(
    cik_path: Path,
    *,
    cutoff_filed: date | None = None,
    min_eval_date: date = date(2012, 1, 1),
) -> dict[str, Any]:
    obj = _load_json_or_gz(cik_path)
    return build_cik_demand_timeline_from_obj(obj, cutoff_filed=cutoff_filed, min_eval_date=min_eval_date)


# ---------------------------------------------------------------------------
# CIK Resolution & On-Demand SEC EDGAR Fetch (Out-of-Pool Fail-Safe)
# ---------------------------------------------------------------------------


def _normalize_cik(raw_cik: Any) -> str | None:
    if raw_cik is None:
        return None
    s = "".join(ch for ch in str(raw_cik).strip() if ch.isdigit())
    if not s:
        return None
    return s.zfill(10)


def resolve_cik_for_symbol(
    symbol: str,
    *,
    as_of_date: date | None = None,
    stage3_cik_map: dict[str, Any] | None = None,
    stage3_cik_map_path: Path = DEFAULT_STAGE3_CIK_MAP_PATH,
    ciks_parquet_path: Path = DEFAULT_ALPHAPILOT_CIKS_PATH,
) -> str | None:
    """Resolve 10-digit zero-padded SEC CIK for any US ticker via Stage-3 map or AlphaPilot `ciks_us.parquet`."""
    sym = str(symbol or "").strip().upper()
    if not sym:
        return None
    variants = [sym]
    if "." in sym:
        variants.append(sym.replace(".", "-"))
    if "-" in sym:
        variants.append(sym.replace("-", "."))

    # 1. Stage-3 symbol_cik_map.json
    cmap = stage3_cik_map
    if cmap is None and stage3_cik_map_path.is_file():
        try:
            raw_m = json.loads(stage3_cik_map_path.read_text(encoding="utf-8"))
            cmap = raw_m.get("mapping", raw_m)
        except Exception:
            cmap = {}
    if isinstance(cmap, dict):
        for v in variants:
            info = cmap.get(v)
            if isinstance(info, dict) and info.get("cik"):
                cik = _normalize_cik(info["cik"])
                if cik:
                    return cik
            elif isinstance(info, (str, int)):
                cik = _normalize_cik(info)
                if cik:
                    return cik

    # 2. AlphaPilot ciks_us.parquet (covers 13,144 US symbols)
    if ciks_parquet_path.is_file():
        try:
            cdf = pq.read_table(
                ciks_parquet_path,
                columns=["symbol", "cik", "from", "to"],
                filters=[("symbol", "in", variants)],
            ).to_pandas()
            if not cdf.empty:
                if as_of_date is not None and "from" in cdf.columns and "to" in cdf.columns:
                    ts = pd.Timestamp(as_of_date)
                    cdf["_from"] = pd.to_datetime(cdf["from"], errors="coerce")
                    cdf["_to"] = pd.to_datetime(cdf["to"], errors="coerce")
                    hit = cdf[(cdf["_from"].isna() | (cdf["_from"] <= ts)) & (cdf["_to"].isna() | (cdf["_to"] >= ts))]
                    if not hit.empty:
                        cdf = hit
                    else:
                        prior = cdf[cdf["_from"].isna() | (cdf["_from"] <= ts)].sort_values("_to")
                        if not prior.empty:
                            cdf = prior.tail(1)
                cik = _normalize_cik(cdf.iloc[-1]["cik"])
                if cik:
                    return cik
        except Exception:
            return None
    return None


def load_or_fetch_companyfacts(
    cik: str,
    *,
    stage3_facts_dir: Path = DEFAULT_STAGE3_FACTS_DIR,
    on_demand_dir: Path = DEFAULT_SEC_ON_DEMAND_DIR,
    allow_network: bool = True,
    allow_cache_write: bool = True,
    timeout: int = 8,
) -> dict[str, Any] | None:
    """Load SEC XBRL companyfacts JSON from local Stage-3 cache, on-demand cache, or SEC EDGAR API (no key).

    Fail-safe: any HTTP/network/IO/JSON error returns `None` instead of crashing.
    """
    cik10 = _normalize_cik(cik)
    if not cik10:
        return None

    for base_dir in (Path(stage3_facts_dir).expanduser(), Path(on_demand_dir).expanduser()):
        for name in (f"CIK{cik10}.json.gz", f"CIK{cik10}.json"):
            cand = base_dir / name
            if cand.is_file():
                try:
                    return _load_json_or_gz(cand)
                except Exception:
                    continue

    if not allow_network:
        return None

    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json"
    req = Request(url, headers={"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            if resp.headers.get("Content-Encoding", "").lower() == "gzip" or raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
        obj = json.loads(raw.decode("utf-8"))
        if not isinstance(obj, dict) or "facts" not in obj:
            return None
        if allow_cache_write:
            try:
                od = Path(on_demand_dir).expanduser()
                od.mkdir(parents=True, exist_ok=True)
                dst = od / f"CIK{cik10}.json.gz"
                tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
                with gzip.open(tmp, "wt", encoding="utf-8") as fh:
                    json.dump(obj, fh)
                os.replace(tmp, dst)
            except Exception:
                pass
        return obj
    except Exception:
        return None


def align_snapshots_to_calendar(
    snapshots: Sequence[dict[str, Any]],
    cal_dates: Sequence[date],
    *,
    max_stale_days: int = 420,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Map PIT snapshots strictly to trading calendar via `effective_date = next_td_strictly_after(filed)`.

    Returns:
      values_by_col: dict[col, np.ndarray of shape (T,), float32]
      last_filed_ord: np.ndarray of shape (T,), int32 (-1 if unavailable)
    """
    T = len(cal_dates)
    out = {c: np.full(T, np.nan, dtype=np.float32) for c in PIT_DEMAND_RAW_COLS}
    last_filed_ord = np.full(T, -1, dtype=np.int32)
    if T == 0 or not snapshots:
        return out, last_filed_ord

    cal_ordinals = np.array([d.toordinal() for d in cal_dates], dtype=np.int32)

    eff_idxs: list[int] = []
    valid_snaps: list[dict[str, Any]] = []
    for s in snapshots:
        eidx = bisect.bisect_right(cal_dates, s["filed"])
        if eidx < T:
            if eff_idxs and eff_idxs[-1] == eidx:
                valid_snaps[-1] = s
            else:
                eff_idxs.append(eidx)
                valid_snaps.append(s)

    for k, s in enumerate(valid_snaps):
        t_start = eff_idxs[k]
        t_end = eff_idxs[k + 1] if k + 1 < len(eff_idxs) else T
        f_ord = s["filed"].toordinal()
        days_arr = cal_ordinals[t_start:t_end] - f_ord
        fresh_mask = (days_arr >= 1) & (days_arr <= max_stale_days)
        if not fresh_mask.any():
            continue
        ts_slice = np.arange(t_start, t_end)[fresh_mask]
        last_filed_ord[ts_slice] = f_ord
        for c in PIT_DEMAND_RAW_COLS:
            v = s.get(c)
            if v is not None and math.isfinite(float(v)):
                out[c][ts_slice] = np.float32(v)

    return out, last_filed_ord


def resolve_cik_intervals_for_symbol(
    symbol: str,
    *,
    stage3_cik_map: dict[str, Any] | None = None,
    stage3_cik_map_path: Path = DEFAULT_STAGE3_CIK_MAP_PATH,
    ciks_parquet_path: Path = DEFAULT_ALPHAPILOT_CIKS_PATH,
    ciks_df_by_symbol: dict[str, list[tuple[str, date | None, date | None]]] | None = None,
) -> list[tuple[str, date | None, date | None]]:
    """Return date-bounded `[(cik10, from_date, to_date), ...]` to prevent reused-ticker financial leakage."""
    sym = str(symbol or "").strip().upper()
    if not sym:
        return []
    variants = [sym]
    if "." in sym:
        variants.append(sym.replace(".", "-"))
    if "-" in sym:
        variants.append(sym.replace("-", "."))

    # 1. Check historical date-bounded intervals from ciks_us.parquet first (handles ticker reuse!)
    if ciks_df_by_symbol is not None:
        for v in variants:
            ivs = ciks_df_by_symbol.get(v)
            if ivs:
                return ivs
    elif ciks_parquet_path.is_file():
        try:
            cdf = pq.read_table(
                ciks_parquet_path,
                columns=["symbol", "cik", "from", "to"],
                filters=[("symbol", "in", variants)],
            ).to_pandas()
            if not cdf.empty:
                out_ivs: list[tuple[str, date | None, date | None]] = []
                for r in cdf.itertuples(index=False):
                    c10 = _normalize_cik(r.cik)
                    if not c10:
                        continue
                    fd = pd.to_datetime(r._2, errors="coerce") if hasattr(r, "_2") else pd.NaT
                    td = pd.to_datetime(r.to, errors="coerce") if hasattr(r, "to") else pd.NaT
                    out_ivs.append((c10, None if pd.isna(fd) else fd.date(), None if pd.isna(td) else td.date()))
                if out_ivs:
                    return out_ivs
        except Exception:
            pass

    # 2. Fallback to Stage-3 symbol_cik_map.json (single unbounded interval)
    cik = resolve_cik_for_symbol(
        sym,
        stage3_cik_map=stage3_cik_map,
        stage3_cik_map_path=stage3_cik_map_path,
        ciks_parquet_path=ciks_parquet_path,
    )
    return [(cik, None, None)] if cik else []


def _load_ciks_interval_index(ciks_parquet_path: Path) -> dict[str, list[tuple[str, date | None, date | None]]]:
    """Load ciks_us.parquet once into a fast `{symbol: [(cik10, from_d, to_d), ...]}` index."""
    if not ciks_parquet_path.is_file():
        return {}
    try:
        cdf = pd.read_parquet(ciks_parquet_path, columns=["symbol", "cik", "from", "to"])
    except Exception:
        return {}
    idx: dict[str, list[tuple[str, date | None, date | None]]] = defaultdict(list)
    f_s = pd.to_datetime(cdf["from"], errors="coerce")
    t_s = pd.to_datetime(cdf["to"], errors="coerce")
    for sym_raw, cik_raw, fd, td in zip(cdf["symbol"], cdf["cik"], f_s, t_s):
        s = str(sym_raw or "").strip().upper()
        c10 = _normalize_cik(cik_raw)
        if not s or not c10:
            continue
        idx[s].append((c10, None if pd.isna(fd) else fd.date(), None if pd.isna(td) else td.date()))
    return dict(idx)


def build_pit_demand_panel(
    panel_keys: pd.DataFrame,
    *,
    end_date: pd.Timestamp | date | str | None = None,
    stage3_facts_dir: Path = DEFAULT_STAGE3_FACTS_DIR,
    stage3_cik_map_path: Path = DEFAULT_STAGE3_CIK_MAP_PATH,
    on_demand_dir: Path = DEFAULT_SEC_ON_DEMAND_DIR,
    ciks_parquet_path: Path = DEFAULT_ALPHAPILOT_CIKS_PATH,
    allow_network: bool = False,
    allow_cache_write: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build strictly PIT daily SEC demand panel for all `(date, symbol)` pairs in `panel_keys`.

    Strict truncation invariance:
      When `end_date` is set to `D`, both `panel_keys` are truncated to `<= D` AND SEC facts
      are truncated to `filed <= D - 1 day` (since facts filed on `D` cannot become effective
      until `D + 1 trading day`). Therefore values on all dates `<= D` are 100% invariant.
    """
    t0 = time.time()
    keys = panel_keys[["date", "symbol"]].copy()
    keys["date"] = pd.to_datetime(keys["date"]).dt.normalize()
    keys["symbol"] = keys["symbol"].astype(str).str.strip().str.upper()

    cutoff_filed: date | None = None
    if end_date is not None:
        end_ts = pd.Timestamp(end_date).normalize()
        keys = keys[keys["date"] <= end_ts].copy()
        # A filing on date D is only effective on the next trading day strictly > D.
        cutoff_filed = end_ts.date() - timedelta(days=1)

    keys = keys.drop_duplicates(["date", "symbol"]).sort_values(["date", "symbol"]).reset_index(drop=True)
    if keys.empty:
        empty = pd.DataFrame(columns=["date", "symbol", *PIT_DEMAND_RAW_COLS])
        empty_meta = pd.DataFrame(columns=["date", "symbol", "date_ord", "last_filed_ord"])
        return empty, empty_meta, {"n_symbols": 0, "n_ciks_parsed": 0, "panel_rows": 0, "elapsed_sec": 0.0}

    cal_ts = pd.DatetimeIndex(np.sort(keys["date"].unique()))
    cal_dates = [d.date() for d in cal_ts]
    cal_ordinals = np.array([d.toordinal() for d in cal_dates], dtype=np.int32)
    T = len(cal_dates)
    d_pos = {ts: i for i, ts in enumerate(cal_ts)}

    syms = sorted(keys["symbol"].unique())
    S = len(syms)
    s_pos = {s: j for j, s in enumerate(syms)}

    stage3_cik_map: dict[str, Any] = {}
    if stage3_cik_map_path.is_file():
        try:
            raw_m = json.loads(stage3_cik_map_path.read_text(encoding="utf-8"))
            stage3_cik_map = raw_m.get("mapping", raw_m)
        except Exception:
            stage3_cik_map = {}

    ciks_iv_index = _load_ciks_interval_index(ciks_parquet_path)

    wide_out: dict[str, np.ndarray] = {c: np.full((T, S), np.nan, dtype=np.float32) for c in PIT_DEMAND_RAW_COLS}
    filed_ord_mat = np.full((T, S), -1, dtype=np.int32)

    cik_cache: dict[str, dict[str, Any]] = {}
    n_ciks_parsed = 0
    n_syms_with_snaps = 0

    def _get_cik_snaps(cik_code: str) -> list[dict[str, Any]]:
        nonlocal n_ciks_parsed
        if cik_code not in cik_cache:
            obj = load_or_fetch_companyfacts(
                cik_code,
                stage3_facts_dir=stage3_facts_dir,
                on_demand_dir=on_demand_dir,
                allow_network=allow_network,
                allow_cache_write=allow_cache_write,
            )
            if obj is not None:
                cik_cache[cik_code] = build_cik_demand_timeline_from_obj(obj, cutoff_filed=cutoff_filed)
                n_ciks_parsed += 1
            else:
                cik_cache[cik_code] = {"primary_ccy": "USD", "snapshots": []}
        return cik_cache[cik_code]["snapshots"]

    for si, sym in enumerate(syms):
        ivs = resolve_cik_intervals_for_symbol(
            sym,
            stage3_cik_map=stage3_cik_map,
            stage3_cik_map_path=stage3_cik_map_path,
            ciks_parquet_path=ciks_parquet_path,
            ciks_df_by_symbol=ciks_iv_index,
        )
        # Keep only distinct CIKs and check if ticker was reused across multiple CIKs
        distinct_ciks = list(dict.fromkeys(c for c, _, _ in ivs))
        if not distinct_ciks:
            continue

        if len(distinct_ciks) == 1:
            # Fast path (99%+ of symbols): single CIK over entire timeline
            snaps = _get_cik_snaps(distinct_ciks[0])
            if not snaps:
                # Fallback to Stage-3 map if ciks_us CIK has no local companyfacts
                alt_cik = resolve_cik_for_symbol(sym, stage3_cik_map=stage3_cik_map, ciks_parquet_path=Path("/nonexistent"))
                if alt_cik and alt_cik != distinct_ciks[0]:
                    snaps = _get_cik_snaps(alt_cik)
            if not snaps:
                continue
            n_syms_with_snaps += 1
            col_arrs, f_ords = align_snapshots_to_calendar(snaps, cal_dates)
            for c in PIT_DEMAND_RAW_COLS:
                wide_out[c][:, si] = col_arrs[c]
            filed_ord_mat[:, si] = f_ords
        else:
            # Reused ticker path: strictly gate each CIK's snapshots to its active [from_d, to_d] window!
            got_any = False
            for cik_code, from_d, to_d in ivs:
                snaps = _get_cik_snaps(cik_code)
                if not snaps:
                    continue
                col_arrs, f_ords = align_snapshots_to_calendar(snaps, cal_dates)
                mask_iv = np.ones(T, dtype=bool)
                if from_d is not None:
                    mask_iv &= cal_ordinals >= from_d.toordinal()
                if to_d is not None:
                    mask_iv &= cal_ordinals <= to_d.toordinal()
                if not mask_iv.any():
                    continue
                got_any = True
                for c in PIT_DEMAND_RAW_COLS:
                    wide_out[c][mask_iv, si] = col_arrs[c][mask_iv]
                filed_ord_mat[mask_iv, si] = f_ords[mask_iv]
            if got_any:
                n_syms_with_snaps += 1

    ti = keys["date"].map(d_pos).to_numpy(dtype=np.int64)
    si_arr = keys["symbol"].map(s_pos).to_numpy(dtype=np.int64)

    panel = keys.copy()
    for c in PIT_DEMAND_RAW_COLS:
        panel[c] = wide_out[c][ti, si_arr]

    audit_meta = pd.DataFrame(
        {
            "date": keys["date"],
            "symbol": keys["symbol"],
            "date_ord": cal_ordinals[ti],
            "last_filed_ord": filed_ord_mat[ti, si_arr],
        }
    )

    stats = {
        "n_symbols": S,
        "n_ciks_parsed": n_ciks_parsed,
        "n_symbols_with_snaps": n_syms_with_snaps,
        "panel_rows": int(len(panel)),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return panel, audit_meta, stats


def build_single_ticker_pit_demand(
    symbol: str,
    target_dates: Sequence[pd.Timestamp],
    *,
    stage3_facts_dir: Path = DEFAULT_STAGE3_FACTS_DIR,
    stage3_cik_map_path: Path = DEFAULT_STAGE3_CIK_MAP_PATH,
    on_demand_dir: Path = DEFAULT_SEC_ON_DEMAND_DIR,
    ciks_parquet_path: Path = DEFAULT_ALPHAPILOT_CIKS_PATH,
    allow_network: bool = True,
    allow_cache_write: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build strictly causal PIT demand features for a single ticker on `target_dates` (fail-safe NaN)."""
    ts_list = sorted({pd.Timestamp(d).normalize() for d in target_dates})
    cal_dates = [d.date() for d in ts_list]
    sym = str(symbol or "").strip().upper()

    base = pd.DataFrame({"date": ts_list, "symbol": sym})
    for c in PIT_DEMAND_RAW_COLS:
        base[c] = np.float32(np.nan)
    meta: dict[str, Any] = {"cik": None, "has_sec_facts": False, "last_filed": None}
    if not ts_list:
        return base, meta

    cutoff_filed = cal_dates[-1] - timedelta(days=1)
    cik = resolve_cik_for_symbol(
        sym,
        as_of_date=cal_dates[-1],
        stage3_cik_map_path=stage3_cik_map_path,
        ciks_parquet_path=ciks_parquet_path,
    )
    meta["cik"] = cik
    if not cik:
        return base, meta

    obj = load_or_fetch_companyfacts(
        cik,
        stage3_facts_dir=stage3_facts_dir,
        on_demand_dir=on_demand_dir,
        allow_network=allow_network,
        allow_cache_write=allow_cache_write,
    )
    if obj is None:
        return base, meta

    tl = build_cik_demand_timeline_from_obj(obj, cutoff_filed=cutoff_filed)
    snaps = tl.get("snapshots") or []
    if not snaps:
        return base, meta

    col_arrs, f_ords = align_snapshots_to_calendar(snaps, cal_dates)
    for c in PIT_DEMAND_RAW_COLS:
        base[c] = col_arrs[c]
    meta["has_sec_facts"] = True
    if f_ords[-1] > 0:
        meta["last_filed"] = date.fromordinal(int(f_ords[-1])).isoformat()
    return base, meta


# ---------------------------------------------------------------------------
# Strictly Causal Cross-Sectional Supply-Chain Resonance & Demand Composites
# ---------------------------------------------------------------------------


def _cs_z_matrix(mat: np.ndarray, active: np.ndarray, clip_val: float | None = 3.5) -> np.ndarray:
    """Row-wise (per-date) cross-sectional Z-score over active finite entries (zero cross-day leak)."""
    valid = active & np.isfinite(mat)
    cnt = valid.sum(axis=1, keepdims=True)
    x_zero = np.where(valid, mat, 0.0)
    with np.errstate(all="ignore"):
        mu = np.where(cnt > 0, x_zero.sum(axis=1, keepdims=True) / cnt, np.nan)
        diff = np.where(valid, mat - mu, 0.0)
        var = np.where(cnt > 1, (diff * diff).sum(axis=1, keepdims=True) / cnt, np.nan)
        sd = np.sqrt(var)
        z = np.where(valid & (sd > 1e-9), (mat - mu) / sd, np.nan)
    if clip_val is not None:
        z = np.clip(z, -clip_val, clip_val)
    return z.astype(np.float64)


def _cs_rank_matrix(mat: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Row-wise (per-date) percentile rank in [-1, 1] over active entries (NaN -> 0.0)."""
    T, N = mat.shape
    out = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        row = mat[t]
        m = active[t] & np.isfinite(row)
        cnt = int(m.sum())
        if cnt < 2:
            continue
        vals = row[m]
        # Average rank for ties via pandas Series (fast for N~515)
        rks = pd.Series(vals).rank(pct=True).to_numpy(dtype=np.float64)
        out[t, m] = (rks * 2.0 - 1.0).astype(np.float32)
    return out


def compute_trend_conditioned_features(panel_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly per-date causal trend-conditioned liquidity & blowoff extension penalty.

    Solves the original monotone tree bug (`log_dv_20d` unconditionally `+1` rewarding
    high-volume distribution during blowoff reversals):
      - Healthy trend (`idio_mom_120d >= 0`): `trend_mult = +1.0`
      - Non-blowoff pullback (`idio_mom_120d < 0` and `mom_252_21 <= 0.50`): `trend_mult = +0.25`
      - Blowoff reversal (`mom_252_21 > 0.50` and `idio_mom_120d < 0`): `trend_mult = -1.0`
        (high volume during blowoff breakdown becomes a negative distribution warning!)
    """
    df = panel_df.copy()
    dates = pd.to_datetime(df["date"]).dt.normalize()
    mom252 = pd.to_numeric(df["mom_252_21"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    idio120 = pd.to_numeric(df["idio_mom_120d"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    hi252 = pd.to_numeric(df["high_252_ratio"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)

    dv_rk = (
        pd.to_numeric(df["log_dv_20d"], errors="coerce")
        .groupby(dates, sort=False)
        .rank(pct=True)
        .fillna(0.5)
        .to_numpy(dtype=np.float64)
        * 2.0
        - 1.0
    )

    trend_mult = np.where(
        idio120 >= 0.0,
        1.0,
        np.where(mom252 > 0.50, -1.0, 0.25),
    )
    cond_log_dv = (dv_rk * trend_mult).astype(np.float32)

    blowoff_ext_pen = (
        np.maximum(0.0, mom252 - 0.40)
        * np.maximum(0.0, -idio120)
        * np.maximum(0.0, 0.85 - hi252)
    ).astype(np.float32)

    df["cond_log_dv_20d"] = cond_log_dv
    df["blowoff_ext_pen"] = blowoff_ext_pen
    return df


def compute_supply_chain_resonance(
    panel_df: pd.DataFrame,
    sc_map: dict[str, Any] | None = None,
    *,
    company_name_by_symbol: dict[str, str] | None = None,
    is_etf_by_symbol: dict[str, bool] | None = None,
) -> pd.DataFrame:
    """Compute strictly causal per-date supply-chain resonance, `z_demand_fund`, blowoff gate, and cycle stage.

    Required columns in `panel_df`:
      `date`, `symbol`, `idio_mom_120d`, `anal_fb_60d`, `mom_252_21`, `high_252_ratio`,
      `log_dv_20d`, and `PIT_DEMAND_RAW_COLS` (missing demand columns gracefully filled as NaN).
      `z_rule_35` is used if present; otherwise computed strictly per-date from available rule features.
    """
    if sc_map is None:
        sc_map = load_supply_chain_map()
    ecosystems = sc_map.get("ecosystems") or ECOSYSTEM_DEFS

    df = panel_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()

    for c in PIT_DEMAND_RAW_COLS:
        if c not in df.columns:
            df[c] = np.float32(np.nan)
    for c in ("idio_mom_120d", "anal_fb_60d", "mom_252_21", "high_252_ratio", "log_dv_20d"):
        if c not in df.columns:
            df[c] = np.float32(np.nan)

    # Ensure z_rule_35 exists and has no NaNs (strictly per-date cross-sectional)
    if "z_rule_35" not in df.columns or df["z_rule_35"].isna().any():
        rule_cols = ["m5_amihud_20d_fill", "idio_mom_120d", "fip_cont_60d", "anal_fb_60d", "fb_sent_20d"]
        if all(c in df.columns for c in rule_cols):
            grp = df.groupby("date", sort=False)
            rks = {c: grp[c].rank(pct=True).fillna(0.5) for c in rule_cols}
            raw_r = (
                (1.0 - rks["m5_amihud_20d_fill"])
                + rks["idio_mom_120d"]
                + rks["fip_cont_60d"]
                + 0.5 * rks["anal_fb_60d"]
                + 0.5 * rks["fb_sent_20d"]
            )
            mu = raw_r.groupby(df["date"], sort=False).transform("mean")
            sd = raw_r.groupby(df["date"], sort=False).transform(lambda s: float(np.nanstd(s.to_numpy(dtype=np.float64))))
            calc_zr = ((raw_r - mu) / (sd.where(sd > 1e-9, np.nan) + 1e-9)).fillna(0.0).astype(np.float32)
            if "z_rule_35" in df.columns:
                df["z_rule_35"] = df["z_rule_35"].where(df["z_rule_35"].notna(), calc_zr).astype(np.float32)
            else:
                df["z_rule_35"] = calc_zr
        elif "z_rule_35" not in df.columns:
            df["z_rule_35"] = np.float32(0.0)
        else:
            df["z_rule_35"] = df["z_rule_35"].fillna(0.0).astype(np.float32)

    df = compute_trend_conditioned_features(df)

    # Build (T, N) dense matrices for ultra-fast strictly per-date vectorized supply-chain ops
    dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    syms = sorted(df["symbol"].unique())
    T, N = len(dates), len(syms)
    d_idx = {d: i for i, d in enumerate(dates)}
    s_idx = {s: j for j, s in enumerate(syms)}
    ti = df["date"].map(d_idx).to_numpy(dtype=np.int64)
    si = df["symbol"].map(s_idx).to_numpy(dtype=np.int64)

    active = np.zeros((T, N), dtype=bool)
    row_valid_mask = np.ones(len(df), dtype=bool)
    for ucol in ("in_univ", "univ_mask", "active_mask"):
        if ucol in df.columns:
            u_vals = pd.to_numeric(df[ucol], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
            row_valid_mask &= u_vals > 0.0
    if "close" in df.columns:
        c_s = pd.to_numeric(df["close"], errors="coerce")
        c_vals = c_s.to_numpy(dtype=np.float64)
        day_has_close = c_s.notna().groupby(df["date"], sort=False).transform("any").to_numpy(dtype=bool)
        row_valid_mask &= np.where(day_has_close, np.isfinite(c_vals) & (c_vals > 0.0), ~(np.isfinite(c_vals) & (c_vals <= 0.0)))
    core_obs_cols = [
        c for c in ("idio_mom_120d", "mom_252_21", "high_252_ratio", "log_dv_20d", "anal_fb_60d", *PIT_DEMAND_RAW_COLS)
        if c in df.columns
    ]
    if core_obs_cols:
        any_obs = np.zeros(len(df), dtype=bool)
        for oc in core_obs_cols:
            any_obs |= np.isfinite(pd.to_numeric(df[oc], errors="coerce").to_numpy(dtype=np.float64))
        row_valid_mask &= any_obs
    active[ti, si] = row_valid_mask

    def _to_mat(col: str) -> np.ndarray:
        m = np.full((T, N), np.nan, dtype=np.float64)
        m[ti, si] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        return m

    m_capex = _to_mat("pit_capex_yoy")
    m_anal = _to_mat("anal_fb_60d")
    m_idio = _to_mat("idio_mom_120d")
    m_zrule = _to_mat("z_rule_35")
    m_inv_tight = _to_mat("pit_inv_tightness")
    m_gm_qoq = _to_mat("pit_gm_qoq_delta")
    m_rev_accel = _to_mat("pit_rev_accel")
    m_rev_yoy = _to_mat("pit_rev_yoy")
    m_backlog = _to_mat("pit_backlog_yoy")

    z_capex = _cs_z_matrix(m_capex, active, clip_val=3.5)
    z_anal = _cs_z_matrix(m_anal, active, clip_val=3.5)
    z_idio = _cs_z_matrix(m_idio, active, clip_val=3.5)

    # Downstream customer signal per stock j: 0.55 * z_capex + 0.45 * z_anal (graceful partial NaN blend)
    has_c = np.isfinite(z_capex)
    has_a = np.isfinite(z_anal)
    dn_sig = np.where(
        has_c & has_a,
        0.55 * z_capex + 0.45 * z_anal,
        np.where(has_c, z_capex, np.where(has_a, z_anal, np.nan)),
    )

    # Upstream supplier confirmation signal per stock j: 0.50 * z_anal + 0.50 * z_idio
    has_i = np.isfinite(z_idio)
    up_sig = np.where(
        has_a & has_i,
        0.50 * z_anal + 0.50 * z_idio,
        np.where(has_i, z_idio, np.where(has_a, z_anal, np.nan)),
    )

    # Peer health boolean matrix (strictly <= D): idio_mom_120d > 0 & (anal_fb_60d >= 0 | z_rule_35 > 0)
    peer_healthy = (
        active
        & np.isfinite(m_idio)
        & (m_idio > 0.0)
        & (
            (np.isfinite(m_anal) & (m_anal >= 0.0))
            | (np.isfinite(m_zrule) & (m_zrule > 0.0))
        )
    )

    # Partition trading dates into contiguous PIT supply-chain regimes so post-2023 AI cross-sector
    # bindings (`ai_regime_valid_from = "2023-06-01"`, post-IPO `edge_valid_from`, and MSTR/HVAC transitions)
    # NEVER leak backward into 2018-2022 historical dates!
    cname_map = company_name_by_symbol or {}
    etf_map = is_etf_by_symbol or {}
    date_isos = np.array([d.strftime("%Y-%m-%d") for d in dates], dtype="U10")
    boundaries = collect_supply_chain_regime_boundaries(sc_map)
    split_pts = sorted(
        {0, T}
        | {int(np.searchsorted(date_isos, b, side="left")) for b in boundaries if 0 < int(np.searchsorted(date_isos, b, side="left")) < T}
    )

    raw_cust_pull = np.full((T, N), np.nan, dtype=np.float64)
    raw_up_conf = np.full((T, N), np.nan, dtype=np.float64)
    peer_breadth = np.full((T, N), np.nan, dtype=np.float64)
    eco_key_mat = np.empty((T, N), dtype=object)
    eco_label_mat = np.empty((T, N), dtype=object)

    for t0, t1 in zip(split_pts[:-1], split_pts[1:]):
        if t0 >= t1:
            continue
        rep_iso = str(date_isos[t0])
        sym_eco_key_slice: list[str] = []
        sym_eco_label_slice: list[str] = []
        eco_members: dict[str, list[int]] = defaultdict(list)

        for j, sym in enumerate(syms):
            ek, emeta = resolve_symbol_ecosystem(
                sym,
                company_name=cname_map.get(sym, ""),
                is_etf=bool(etf_map.get(sym, False)),
                sc_map=sc_map,
                as_of_date=rep_iso,
            )
            lbl = str(emeta.get("label", ek))
            sym_eco_key_slice.append(ek)
            sym_eco_label_slice.append(lbl)
            eco_members[ek].append(j)
            eco_key_mat[t0:t1, j] = ek
            eco_label_mat[t0:t1, j] = lbl

        for ek, member_js in eco_members.items():
            ecfg = resolve_ecosystem_edges_as_of(ek, as_of_date=rep_iso, sc_map=sc_map)
            dn_js = [s_idx[s] for s in ecfg.get("downstream", []) if s in s_idx]
            up_js = [s_idx[s] for s in ecfg.get("upstream", []) if s in s_idx]
            peer_js_set = {s_idx[s] for s in ecfg.get("peers", []) if s in s_idx} | set(member_js)
            peer_js = sorted(peer_js_set)

            # Precompute slice group sums & counts over strictly active/listed nodes on each date t in [t0, t1)
            if dn_js:
                dn_sub = dn_sig[t0:t1, dn_js]
                dn_valid = active[t0:t1, dn_js] & np.isfinite(dn_sub)
                dn_sum = np.where(dn_valid, dn_sub, 0.0).sum(axis=1)
                dn_cnt = dn_valid.sum(axis=1)
                dn_pos_map = {j: k for k, j in enumerate(dn_js)}
                for j in member_js:
                    if j in dn_pos_map:
                        k = dn_pos_map[j]
                        v_j = dn_valid[:, k]
                        s_loo = dn_sum - np.where(v_j, dn_sub[:, k], 0.0)
                        c_loo = dn_cnt - v_j.astype(np.int64)
                    else:
                        s_loo = dn_sum
                        c_loo = dn_cnt
                    with np.errstate(all="ignore"):
                        raw_cust_pull[t0:t1, j] = np.where(c_loo > 0, s_loo / c_loo, np.nan)

            if up_js:
                up_sub = up_sig[t0:t1, up_js]
                up_valid = active[t0:t1, up_js] & np.isfinite(up_sub)
                up_sum = np.where(up_valid, up_sub, 0.0).sum(axis=1)
                up_cnt = up_valid.sum(axis=1)
                up_pos_map = {j: k for k, j in enumerate(up_js)}
                for j in member_js:
                    if j in up_pos_map:
                        k = up_pos_map[j]
                        v_j = up_valid[:, k]
                        s_loo = up_sum - np.where(v_j, up_sub[:, k], 0.0)
                        c_loo = up_cnt - v_j.astype(np.int64)
                    else:
                        s_loo = up_sum
                        c_loo = up_cnt
                    with np.errstate(all="ignore"):
                        raw_up_conf[t0:t1, j] = np.where(c_loo > 0, s_loo / c_loo, np.nan)

            if peer_js:
                p_act = active[t0:t1, peer_js]
                p_hlt = peer_healthy[t0:t1, peer_js]
                p_act_cnt = p_act.sum(axis=1)
                p_hlt_cnt = p_hlt.sum(axis=1)
                p_pos_map = {j: k for k, j in enumerate(peer_js)}
                for j in member_js:
                    if j in p_pos_map:
                        k = p_pos_map[j]
                        a_loo = p_act_cnt - p_act[:, k].astype(np.int64)
                        h_loo = p_hlt_cnt - p_hlt[:, k].astype(np.int64)
                    else:
                        a_loo = p_act_cnt
                        h_loo = p_hlt_cnt
                    with np.errstate(all="ignore"):
                        peer_breadth[t0:t1, j] = np.where(a_loo > 0, h_loo / a_loo, np.nan)

    # Cross-sectionally standardize customer pull & upstream confirm per date (mean=0, std=1)
    z_cust_pull = _cs_z_matrix(raw_cust_pull, active, clip_val=3.5)
    z_up_conf = _cs_z_matrix(raw_up_conf, active, clip_val=3.5)

    # Composite Fundamental & Supply-Chain Demand Score `z_demand_fund` (graceful NaN weighting!)
    comp_specs: list[tuple[np.ndarray, float]] = [
        (_cs_z_matrix(m_inv_tight, active, clip_val=3.0), 0.20),
        (_cs_z_matrix(m_gm_qoq, active, clip_val=3.0), 0.15),
        (_cs_z_matrix(m_rev_accel, active, clip_val=3.0), 0.15),
        (_cs_z_matrix(m_rev_yoy, active, clip_val=3.0), 0.10),
        (_cs_z_matrix(m_backlog, active, clip_val=3.0), 0.10),
        (z_cust_pull, 0.10),
        (z_up_conf, 0.10),
        (_cs_z_matrix(peer_breadth, active, clip_val=3.0), 0.10),
    ]
    num_acc = np.zeros((T, N), dtype=np.float64)
    wt_acc = np.zeros((T, N), dtype=np.float64)
    cnt_acc = np.zeros((T, N), dtype=np.int32)
    for z_mat, w in comp_specs:
        ok = active & np.isfinite(z_mat)
        num_acc += np.where(ok, z_mat * w, 0.0)
        wt_acc += np.where(ok, w, 0.0)
        cnt_acc += ok.astype(np.int32)

    with np.errstate(all="ignore"):
        raw_demand = np.where((cnt_acc >= 2) & (wt_acc > 1e-6), num_acc / wt_acc, np.nan)
    z_demand_mat = _cs_z_matrix(raw_demand, active, clip_val=3.5)
    z_demand_mat = np.where(np.isfinite(z_demand_mat), z_demand_mat, 0.0)

    # Extract back to long dataframe
    df["sc_ecosystem"] = eco_key_mat[ti, si].astype(str)
    df["sc_ecosystem_label"] = eco_label_mat[ti, si].astype(str)
    df["sc_customer_capex_pull"] = z_cust_pull[ti, si].astype(np.float32)
    df["sc_upstream_confirm"] = z_up_conf[ti, si].astype(np.float32)
    df["sc_peer_breadth"] = peer_breadth[ti, si].astype(np.float32)
    df["z_demand_fund"] = z_demand_mat[ti, si].astype(np.float32)

    # Causal Blowoff Reversal Gate & Demand Cycle Stage
    df = apply_blowoff_and_cycle_stage(df)
    return df


def apply_blowoff_and_cycle_stage(df: pd.DataFrame) -> pd.DataFrame:
    """Apply strictly causal `is_blowoff_reversal` gate and `demand_cycle_stage` classification."""
    out = df.copy()
    mom252 = pd.to_numeric(out["mom_252_21"], errors="coerce").to_numpy(dtype=np.float64)
    idio120 = pd.to_numeric(out["idio_mom_120d"], errors="coerce").to_numpy(dtype=np.float64)
    hi252 = pd.to_numeric(out["high_252_ratio"], errors="coerce").to_numpy(dtype=np.float64)
    z_rule = pd.to_numeric(out["z_rule_35"], errors="coerce").to_numpy(dtype=np.float64)
    z_dem = pd.to_numeric(out["z_demand_fund"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    breadth = pd.to_numeric(out["sc_peer_breadth"], errors="coerce").to_numpy(dtype=np.float64)
    up_conf = pd.to_numeric(out["sc_upstream_confirm"], errors="coerce").to_numpy(dtype=np.float64)
    cust_pull = pd.to_numeric(out["sc_customer_capex_pull"], errors="coerce").to_numpy(dtype=np.float64)
    inv_t = pd.to_numeric(out["pit_inv_tightness"], errors="coerce").to_numpy(dtype=np.float64)
    gm_qoq = pd.to_numeric(out["pit_gm_qoq_delta"], errors="coerce").to_numpy(dtype=np.float64)
    rev_yoy = pd.to_numeric(out["pit_rev_yoy"], errors="coerce").to_numpy(dtype=np.float64)
    rev_acc = pd.to_numeric(out["pit_rev_accel"], errors="coerce").to_numpy(dtype=np.float64)

    # Strong industry expansion consensus exempts a pullback from blowoff veto
    strong_industry_expansion = (
        np.isfinite(breadth)
        & (breadth >= 0.65)
        & np.isfinite(up_conf)
        & (up_conf > 0.30)
        & (z_dem > 0.50)
    )

    # Exact causal Blowoff Reversal Gate (NEVER triggers on bear-market recoveries where mom_252_21 <= 0.50!)
    is_blowoff = (
        np.isfinite(mom252)
        & (mom252 > 0.50)
        & np.isfinite(idio120)
        & (idio120 < 0.0)
        & (
            (np.isfinite(hi252) & (hi252 < 0.75))
            | (np.isfinite(z_rule) & (z_rule < 0.50))
        )
        & (~strong_industry_expansion)
    )

    # Classify into 5 canonical stages: expansion | divergence | reversal_risk | recovery | neutral
    is_rev_risk = is_blowoff | (
        np.isfinite(mom252)
        & (mom252 > 0.40)
        & np.isfinite(idio120)
        & (idio120 < -0.25)
        & (
            (np.isfinite(breadth) & (breadth < 0.35))
            | (np.isfinite(inv_t) & (inv_t < -0.15))
            | (np.isfinite(gm_qoq) & (gm_qoq < -0.02))
        )
    )

    breadth_fill = np.where(np.isfinite(breadth), breadth, 0.50)
    cust_fill = np.where(np.isfinite(cust_pull), cust_pull, 0.0)
    up_fill = np.where(np.isfinite(up_conf), up_conf, 0.0)

    is_expansion = (
        (~is_rev_risk)
        & (z_dem >= 0.45)
        & np.isfinite(idio120)
        & (idio120 > 0.0)
        & (breadth_fill >= 0.50)
        & ((cust_fill >= 0.0) | (up_fill >= 0.0))
    )

    is_divergence = (
        (~is_rev_risk)
        & (~is_expansion)
        & (
            (np.isfinite(mom252) & (mom252 > 0.30) & (z_dem < -0.20))
            | (np.isfinite(z_rule) & (z_rule > 0.50) & np.isfinite(breadth) & (breadth < 0.35))
            | (
                np.isfinite(rev_yoy)
                & (rev_yoy > 0.15)
                & (
                    (np.isfinite(inv_t) & (inv_t < -0.15))
                    | (np.isfinite(gm_qoq) & (gm_qoq < -0.02))
                )
            )
        )
    )

    is_recovery = (
        (~is_rev_risk)
        & (~is_expansion)
        & (~is_divergence)
        & np.isfinite(mom252)
        & (mom252 <= 0.15)
        & ((np.isfinite(idio120) & (idio120 > 0.0)) | (z_dem >= 0.30))
        & (
            (np.isfinite(rev_acc) & (rev_acc > 0.03))
            | (np.isfinite(gm_qoq) & (gm_qoq > 0.005))
            | (np.isfinite(inv_t) & (inv_t > 0.10))
            | (z_dem >= 0.50)
        )
    )

    stage = np.full(len(out), "neutral", dtype=object)
    stage[is_recovery] = "recovery"
    stage[is_divergence] = "divergence"
    stage[is_expansion] = "expansion"
    stage[is_rev_risk] = "reversal_risk"

    out["is_blowoff_reversal"] = is_blowoff.astype(bool)
    out["demand_cycle_stage"] = stage
    return out


def describe_blowoff_and_demand(row: dict[str, Any]) -> tuple[str | None, str]:
    """Generate concise Chinese `blowoff_reason` and one-sentence `demand_summary` for UI display."""
    stage = str(row.get("demand_cycle_stage") or "neutral")
    is_blowoff = bool(row.get("is_blowoff_reversal"))
    eco_label = str(row.get("sc_ecosystem_label") or "")

    def _f(k: str) -> float | None:
        v = row.get(k)
        if v is None:
            return None
        try:
            fv = float(v)
            return fv if math.isfinite(fv) else None
        except Exception:
            return None

    mom252 = _f("mom_252_21")
    idio120 = _f("idio_mom_120d")
    hi252 = _f("high_252_ratio")
    breadth = _f("sc_peer_breadth")
    inv_t = _f("pit_inv_tightness")
    dio = _f("pit_dio_days")
    dio_d = _f("pit_dio_yoy_delta")
    gm_qoq = _f("pit_gm_qoq_delta")
    rev_yoy = _f("pit_rev_yoy")
    cust = _f("sc_customer_capex_pull")
    up = _f("sc_upstream_confirm")

    blowoff_reason: str | None = None
    if is_blowoff:
        parts = []
        if mom252 is not None:
            parts.append(f"近一年涨幅 {mom252 * 100:+.0f}%")
        if hi252 is not None:
            parts.append(f"距52周高点回撤 {(1.0 - hi252) * 100:.0f}%")
        if idio120 is not None:
            parts.append(f"特质动量转负 ({idio120:+.2f})")
        if breadth is not None:
            parts.append(f"同赛道健康度仅 {breadth * 100:.0f}%")
        blowoff_reason = "暴涨后高位破位退潮：" + "、".join(parts)

    snippets: list[str] = []
    if inv_t is not None and dio is not None:
        if inv_t >= 0.10:
            snippets.append(f"库存紧平衡(DIO {dio:.0f}天, 紧缺度 {inv_t:+.2f})")
        elif inv_t <= -0.10:
            snippets.append(f"渠道累库承压(DIO {dio:.0f}天, 同比{dio_d:+.0f}天)" if dio_d is not None else f"库存增速快于营收({inv_t:+.2f})")
        else:
            snippets.append(f"库存周转平稳(DIO {dio:.0f}天)")
    if gm_qoq is not None:
        if gm_qoq >= 0.01:
            snippets.append(f"毛利率环比扩张 {gm_qoq * 100:+.1f}pp")
        elif gm_qoq <= -0.01:
            snippets.append(f"毛利率环比回落 {gm_qoq * 100:+.1f}pp")
    if rev_yoy is not None:
        snippets.append(f"营收同比 {rev_yoy * 100:+.1f}%")
    if breadth is not None:
        snippets.append(f"同赛道健康占比 {breadth * 100:.0f}%")
    if cust is not None and abs(cust) >= 0.5:
        snippets.append("下游客户CapEx拉动强劲" if cust > 0 else "下游需求拉动偏弱")
    if up is not None and abs(up) >= 0.5:
        snippets.append("上游供应链景气确认" if up > 0 else "上游供应链趋势走弱")

    prefix = f"[{eco_label}] " if eco_label else ""
    stage_lbl = DEMAND_CYCLE_LABELS.get(stage, "供需中性")
    if blowoff_reason:
        summary = f"{prefix}{blowoff_reason}；" + ("，".join(snippets[:3]) if snippets else "建议防范周期见顶反转。")
    elif snippets:
        summary = f"{prefix}{stage_lbl}：" + "，".join(snippets[:4]) + "。"
    else:
        summary = f"{prefix}{stage_lbl}（当前缺乏存货/订单细节，综合产业景气与趋势评估）。"
    return blowoff_reason, summary
