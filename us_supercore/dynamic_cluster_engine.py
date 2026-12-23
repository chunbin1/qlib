"""Zero-Lookahead Dynamic Sector/Theme Self-Discovery & Causal Lead-Lag Engine (`us_supercore.dynamic_cluster_engine`).

Eliminates 100% of static human-curated sector/supply-chain hindsight bias (`supply_chain_graph.py`)
by discovering peer communities, emergent cross-sector themes, human-readable labels, 4-tier supply-chain
positions, and directed upstream/downstream lead-lag transmission edges strictly Point-in-Time (`<= D`).

Strict Zero-Lookahead Guarantees:
1. Rebalance anchors `t_0, t_1, ...` run every `ANCHOR_STEP_TD = 20` trading days using ONLY:
   - Daily stock returns strictly `<= t_k`, orthogonalized against the active universe's equal-weight
     market return `r_eqw(tau)` (`tau <= t_k`, computed strictly over `syms_active(t_k)`).
   - FinBERT multi-ticker news co-mentions strictly `trade_date <= t_k` (`2 <= |S| <= 6`, half-life 120d).
   - SEC XBRL balance-sheet & accounting taxonomy DNA strictly `filed <= t_k - 1 day` (`filed + 1td`).
2. Inter-anchor days `t_k <= d < t_{k+1}` use the frozen graph & directed edges discovered at `t_k`
   (newly entering mid-period stocks attach causally via `<= d` return affinity to `t_k` clusters).
3. Truncation invariance: running up to `end_date = D` produces bit-for-bit identical (`0.0` max diff)
   cluster memberships, directed edges, and resonance features on all dates `<= D`.
4. Zero external graph/ML heavy dependencies: deterministic pure-NumPy/Python Shared-Nearest-Neighbor
   (SNN) multi-pass Louvain modularity clustering + recursive size-balancing + Jaccard lifecycle tracking.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
import gzip
import json
import math
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

try:
    from us_data_hub.v1.hub import (
        DEFAULT_US_HUB_ROOT,
        LEGACY_APEX_CACHE,
        LEGACY_SUPERCORE_CACHE,
        SUPERCORE_FILE_MAP,
    )
except ImportError:
    DEFAULT_US_HUB_ROOT = Path(os.environ.get("CBQ_US_HUB_ROOT", str(Path.home() / ".qlib" / "us_hub_v1"))).expanduser()
    LEGACY_APEX_CACHE = Path("~/.qlib/us_apex_cache").expanduser()
    LEGACY_SUPERCORE_CACHE = Path("~/.qlib/us_supercore_cache").expanduser()
    SUPERCORE_FILE_MAP = {}
from us_supercore.fundamental_demand import (
    DEFAULT_ALPHAPILOT_CIKS_PATH,
    DEFAULT_SEC_ON_DEMAND_DIR,
    DEFAULT_STAGE3_CIK_MAP_PATH,
    DEFAULT_STAGE3_FACTS_DIR,
    DEMAND_CYCLE_LABELS,
    PIT_DEMAND_RAW_COLS,
    _cs_z_matrix,
    _load_ciks_interval_index,
    _parse_d,
    load_or_fetch_companyfacts,
    resolve_cik_for_symbol,
    resolve_cik_intervals_for_symbol,
)

SCHEMA_DYNAMIC_MAP_VERSION = "us_supercore.dynamic_cluster_map.v1"
DYNAMIC_MAP_FILENAME = "supercore_dynamic_map.json"
DYNAMIC_ANCHORS_FILENAME = "supercore_dynamic_anchors.parquet"
DYNAMIC_SIGNALS_FILENAME = "supercore_dynamic_signals.parquet"

ANCHOR_STEP_TD = 20
KNN_K = 12
LOUVAIN_RESOLUTION = 1.15
MIN_CLUSTER_SIZE = 5
MAX_CLUSTER_SIZE = 40
JACCARD_MATCH_THR = 0.28

DYNAMIC_EXTRA_COLS: tuple[str, ...] = (
    "dyn_knn_rel_mom_20d",
    "dyn_cluster_breadth_delta_20d",
    "dyn_cluster_cohesion",
)

DYNAMIC_SIGNAL_COLS: tuple[str, ...] = (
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
    "dyn_knn_rel_mom_20d",
    "dyn_cluster_breadth_delta_20d",
    "dyn_cluster_cohesion",
)

LIFECYCLE_LABELS: dict[str, str] = {
    "stable": "稳态共振簇",
    "recombined": "动态重组簇",
    "split_emerged": "分化独立新簇",
    "newly_born": "新涌现主题簇",
}

# Strictly generic corporate-name token -> Chinese business concept glossary (ZERO ticker hardcoding!)
_CORP_STOPWORDS: frozenset[str] = frozenset({
    "inc", "incorporated", "corp", "corporation", "co", "company", "companies",
    "ltd", "limited", "plc", "llc", "lp", "nv", "sa", "ag", "se", "group",
    "holdings", "holding", "common", "stock", "shares", "ordinary", "class",
    "series", "new", "the", "and", "of", "for", "americas", "america", "american",
    "international", "global", "worldwide", "national", "united", "states",
    "first", "general", "enterprises", "enterprise", "solutions", "technologies",
    "technology", "systems", "services", "partners", "brands", "industries",
    "trust", "depositary", "adr", "ads", "sponsored", "registered",
})

_CONCEPT_WORDS_TO_ZH: tuple[tuple[frozenset[str], str], ...] = (
    (frozenset({"memory", "storage", "disk", "flash", "nand", "dram", "data", "digital"}), "数据与存储"),
    (frozenset({"computer", "computers", "server", "servers", "hardware", "devices", "appliance"}), "计算机硬件"),
    (frozenset({"semiconductor", "semiconductors", "microchip", "silicon", "chip", "chips", "analog", "circuits", "photonics", "wafer", "lithography", "instruments", "electronics", "research"}), "半导体算力"),
    (frozenset({"optical", "network", "networks", "networking", "communications", "telecom", "telecommunications", "wireless", "fiber", "interconnect", "broadband"}), "光通与网络"),
    (frozenset({"cyber", "cybersecurity", "security", "firewall", "identity"}), "网络安全"),
    (frozenset({"software", "cloud", "saas", "analytics", "computing", "design", "applications", "payroll", "information"}), "云与软件"),
    (frozenset({"internet", "platforms", "platform", "interactive", "streaming", "media", "entertainment", "broadcasting", "gaming", "booking", "commerce"}), "互联网传媒"),
    (frozenset({"electric", "utilities", "utility", "grid", "water", "power", "generation", "solar", "nuclear", "energy"}), "电力与能源"),
    (frozenset({"oil", "petroleum", "drilling", "refining", "pipeline", "midstream", "hydrocarbon", "resources", "natural", "fuel"}), "油气与资源"),
    (frozenset({"bank", "banks", "bancorp", "bancshares", "banking", "financial"}), "银行与金融"),
    (frozenset({"insurance", "reinsurance", "casualty", "assurance", "indemnity", "underwriters", "brokerage"}), "保险保障"),
    (frozenset({"capital", "asset", "investment", "exchange", "markets", "credit", "payment", "payments", "mercantile", "clearing"}), "资本与支付"),
    (frozenset({"pharma", "pharmaceutical", "pharmaceuticals", "therapeutics", "biotech", "biotechnology", "biosciences", "oncology", "medicines", "biologics", "genetics"}), "生物医药"),
    (frozenset({"medical", "health", "healthcare", "surgical", "diagnostics", "scientific", "laboratories", "hospital", "hospitals", "care", "dental"}), "医疗器械服务"),
    (frozenset({"realty", "estate", "properties", "property", "reit", "residential", "apartment", "apartments", "towers", "centers"}), "地产与机房"),
    (frozenset({"space", "rocket", "rockets", "satellite", "aerospace", "defense", "aviation"}), "航天与军工"),
    (frozenset({"airlines", "airways", "rail", "railway", "railroad", "freight", "transport", "transportation", "logistics", "express", "shipping"}), "交运与物流"),
    (frozenset({"motors", "motor", "automotive", "auto", "vehicle", "vehicles", "mobility", "parts", "genuine"}), "汽车与汽配"),
    (frozenset({"builders", "homebuilders", "homes", "home", "building", "construction"}), "地产链建材"),
    (frozenset({"retail", "stores", "supermarkets", "wholesale", "hotels", "resorts", "restaurants", "apparel", "footwear"}), "消费与零售"),
    (frozenset({"foods", "food", "beverage", "beverages", "brewing", "consumer", "household", "nutrition", "snacks"}), "必选食品日化"),
    (frozenset({"chemical", "chemicals", "materials", "metals", "steel", "copper", "gold", "mining", "packaging", "paper", "coatings", "aggregates"}), "材料与化工"),
    (frozenset({"industrial", "machinery", "equipment", "manufacturing", "engineering", "automation", "electrical", "controls", "filtration"}), "电网与工业"),
)

# Strictly PIT XBRL structural accounting tags (checked with `filed <= cutoff_filed`)
_XBRL_DNA_TAGS: dict[str, tuple[str, ...]] = {
    "is_bank": (
        "Deposits",
        "RevenuesNetOfInterestExpense",
        "InterestAndFeeIncomeLoansAndLeases",
        "LoansAndLeasesReceivableNetReportedAmount",
    ),
    "is_insurer": (
        "PremiumsEarnedNet",
        "PolicyholderBenefitsAndClaimsIncurredNet",
        "LiabilityForClaimsAndClaimsAdjustmentExpense",
        "InsuranceCommissionsAndFees",
    ),
    "is_reit": (
        "RealEstateRevenueNet",
        "RealEstateInvestmentPropertyNet",
    ),
    "is_utility": (
        "RegulatedAndUnregulatedOperatingRevenue",
        "PublicUtilitiesPropertyPlantAndEquipmentNet",
        "ElectricUtilityRevenue",
    ),
    "is_extractive": (
        "PaymentsToAcquireOilAndGasPropertyAndEquipment",
        "OilAndGasPropertySuccessfulEffortsMethodNet",
        "ResultsOfOperationsRevenueFromOilAndGasProducingActivities",
    ),
    "has_rd": (
        "ResearchAndDevelopmentExpense",
        "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
    ),
}


def _norm_sym(sym: Any) -> str:
    return str(sym or "").strip().upper()


def _tokenize_company_name(name: str) -> list[str]:
    words = re.findall(r"[a-zA-Z]{3,}", str(name or "").lower())
    return [w for w in words if w not in _CORP_STOPWORDS]


# ---------------------------------------------------------------------------
# 1. Strictly PIT SEC XBRL Accounting Taxonomy DNA (`filed <= anchor - 1d`)
# ---------------------------------------------------------------------------


def extract_cik_xbrl_earliest_filed(
    obj: dict[str, Any],
    *,
    cutoff_filed: date | None = None,
) -> dict[str, date]:
    """Return earliest official SEC `filed` date (`<= cutoff_filed`) for each structural XBRL DNA flag."""
    facts = obj.get("facts", {})
    if not isinstance(facts, dict):
        return {}
    gaap = facts.get("us-gaap", {})
    if not isinstance(gaap, dict):
        return {}

    earliest: dict[str, date] = {}
    for flag_key, tag_names in _XBRL_DNA_TAGS.items():
        min_fd: date | None = None
        for tag in tag_names:
            node = gaap.get(tag)
            if not isinstance(node, dict) or "units" not in node:
                continue
            for recs in node["units"].values():
                if not isinstance(recs, list):
                    continue
                for r in recs:
                    fd = _parse_d(r.get("filed"))
                    if fd is None:
                        continue
                    if cutoff_filed is not None and fd > cutoff_filed:
                        continue
                    if min_fd is None or fd < min_fd:
                        min_fd = fd
        if min_fd is not None:
            earliest[flag_key] = min_fd
    return earliest


def build_pit_xbrl_dna_index(
    symbols: Sequence[str],
    *,
    cutoff_filed: date | None = None,
    stage3_facts_dir: Path = DEFAULT_STAGE3_FACTS_DIR,
    stage3_cik_map_path: Path = DEFAULT_STAGE3_CIK_MAP_PATH,
    on_demand_dir: Path = DEFAULT_SEC_ON_DEMAND_DIR,
    ciks_parquet_path: Path = DEFAULT_ALPHAPILOT_CIKS_PATH,
) -> dict[str, list[tuple[date | None, date | None, dict[str, date]]]]:
    """Pre-index per-symbol date-bounded CIK XBRL DNA earliest-filing maps (strictly `<= cutoff_filed`)."""
    stage3_cik_map: dict[str, Any] = {}
    if stage3_cik_map_path.is_file():
        try:
            raw_m = json.loads(stage3_cik_map_path.read_text(encoding="utf-8"))
            stage3_cik_map = raw_m.get("mapping", raw_m)
        except Exception:
            stage3_cik_map = {}

    ciks_iv_index = _load_ciks_interval_index(ciks_parquet_path)
    cik_dna_cache: dict[str, dict[str, date]] = {}

    def _get_cik_dna(cik10: str) -> dict[str, date]:
        if cik10 not in cik_dna_cache:
            obj = load_or_fetch_companyfacts(
                cik10,
                stage3_facts_dir=stage3_facts_dir,
                on_demand_dir=on_demand_dir,
                allow_network=False,
                allow_cache_write=False,
            )
            cik_dna_cache[cik10] = (
                extract_cik_xbrl_earliest_filed(obj, cutoff_filed=cutoff_filed)
                if obj is not None
                else {}
            )
        return cik_dna_cache[cik10]

    out: dict[str, list[tuple[date | None, date | None, dict[str, date]]]] = {}
    for raw_s in symbols:
        sym = _norm_sym(raw_s)
        if not sym:
            continue
        ivs = resolve_cik_intervals_for_symbol(
            sym,
            stage3_cik_map=stage3_cik_map,
            stage3_cik_map_path=stage3_cik_map_path,
            ciks_parquet_path=ciks_parquet_path,
            ciks_df_by_symbol=ciks_iv_index,
        )
        entries: list[tuple[date | None, date | None, dict[str, date]]] = []
        for cik10, fd, td in ivs:
            dna = _get_cik_dna(cik10)
            if not dna and len(ivs) == 1:
                alt = resolve_cik_for_symbol(sym, stage3_cik_map=stage3_cik_map, ciks_parquet_path=Path("/nonexistent"))
                if alt and alt != cik10:
                    dna = _get_cik_dna(alt)
            entries.append((fd, td, dna))
        if entries:
            out[sym] = entries
    return out


def query_pit_xbrl_flags_at_date(
    dna_index: dict[str, list[tuple[date | None, date | None, dict[str, date]]]],
    symbols: Sequence[str],
    anchor_d: date,
) -> np.ndarray:
    """Return `(N, 6)` binary matrix of XBRL flags strictly effective on `anchor_d` (`filed <= anchor_d - 1d`)."""
    cutoff = anchor_d - timedelta(days=1)
    flag_keys = tuple(_XBRL_DNA_TAGS.keys())
    mat = np.zeros((len(symbols), len(flag_keys)), dtype=np.float64)
    for i, s in enumerate(symbols):
        entries = dna_index.get(s)
        if not entries:
            continue
        chosen: dict[str, date] | None = None
        best_hist_td: date | None = None
        for fd, td, dna in entries:
            if (fd is None or anchor_d >= fd) and (td is None or anchor_d <= td):
                chosen = dna
        if chosen is None:
            # Never fall back to a future reused-ticker CIK (fd > anchor_d); only allow prior intervals <= anchor_d
            for fd, td, dna in entries:
                if fd is not None and fd > anchor_d:
                    continue
                if td is not None and td < anchor_d:
                    if best_hist_td is None or td >= best_hist_td:
                        best_hist_td = td
                        chosen = dna
                elif td is None and chosen is None:
                    chosen = dna
        if chosen is None:
            continue
        for k_idx, fk in enumerate(flag_keys):
            ef = chosen.get(fk)
            if ef is not None and ef <= cutoff:
                mat[i, k_idx] = 1.0
    return mat


# ---------------------------------------------------------------------------
# 2. Multi-Modal Zero-Lookahead Affinity Graph & Deterministic SNN Louvain
# ---------------------------------------------------------------------------


def compute_eqw_stripped_corr(
    ret_sub: np.ndarray,
    *,
    min_obs: int = 20,
    shrinkage: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(N, N)` residual correlation stripping ONLY active-universe equal-weight market return.

    `ret_sub` has shape `(W, N)` covering strictly `tau <= anchor_t` over active symbols at `anchor_t`.
    Returns `(corr_mat, has_valid_history_mask)`.
    """
    W, N = ret_sub.shape
    if W < min_obs or N < 2:
        return np.zeros((N, N), dtype=np.float64), np.zeros(N, dtype=bool)

    finite = np.isfinite(ret_sub)
    valid_cnt = finite.sum(axis=0)
    ok_sym = valid_cnt >= min_obs

    # Equal-weight market return per day strictly across active symbols on this anchor
    day_cnt = np.maximum(finite.sum(axis=1, keepdims=True), 1)
    eqw_mkt = np.where(finite, ret_sub, 0.0).sum(axis=1, keepdims=True) / day_cnt

    # Centered OLS slope beta_i on eqw_mkt per stock (handles missing bars cleanly per stock!)
    m_mat = np.where(finite, eqw_mkt, 0.0)
    n_col = np.maximum(valid_cnt.astype(np.float64), 1.0)[None, :]
    m_mean = m_mat.sum(axis=0, keepdims=True) / n_col
    y_safe = np.where(finite, ret_sub, 0.0)
    y_mean = y_safe.sum(axis=0, keepdims=True) / n_col

    dm = np.where(finite, eqw_mkt - m_mean, 0.0)
    dy = np.where(finite, ret_sub - y_mean, 0.0)
    m_var = (dm * dm).sum(axis=0, keepdims=True)
    beta = np.where(m_var > 1e-10, (dm * dy).sum(axis=0, keepdims=True) / np.maximum(m_var, 1e-10), 0.0)
    resid = np.where(finite, dy - beta * dm, np.nan)

    r_safe = np.where(finite, resid, 0.0)
    r_mu = r_safe.sum(axis=0, keepdims=True) / n_col
    r_diff = np.where(finite, resid - r_mu, 0.0)
    r_sd = np.sqrt((r_diff * r_diff).sum(axis=0, keepdims=True) / n_col)
    z_mat = np.where(finite & (r_sd > 1e-8), r_diff / np.maximum(r_sd, 1e-8), 0.0)

    f_f64 = finite.astype(np.float64)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        overlap = np.maximum(f_f64.T @ f_f64, float(min_obs))
        corr = (z_mat.T @ z_mat) / overlap
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = np.clip(corr, -1.0, 1.0)
    corr = (1.0 - shrinkage) * corr
    corr[~ok_sym, :] = 0.0
    corr[:, ~ok_sym] = 0.0
    np.fill_diagonal(corr, 0.0)
    return corr, ok_sym


def compute_pit_news_comention_affinity(
    news_events: Sequence[tuple[int, tuple[str, ...]]],
    anchor_ord: int,
    sym_to_idx: dict[str, int],
    n_syms: int,
    *,
    lookback_days: int = 270,
    half_life_days: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(N, N)` PIT news co-mention cosine similarity strictly for `trade_date_ord <= anchor_ord`."""
    co_mat = np.zeros((n_syms, n_syms), dtype=np.float64)
    self_wt = np.zeros(n_syms, dtype=np.float64)
    min_ord = anchor_ord - lookback_days
    decay_k = math.log(2.0) / max(float(half_life_days), 1.0)

    # news_events sorted ascending by trade_date_ord
    for d_ord, toks in news_events:
        if d_ord < min_ord:
            continue
        if d_ord > anchor_ord:
            break
        idxs = [sym_to_idx[s] for s in toks if s in sym_to_idx]
        m = len(idxs)
        if m < 2 or m > 6:
            continue
        w = math.exp(-decay_k * float(anchor_ord - d_ord)) / float(m - 1)
        for a in range(m):
            ia = idxs[a]
            self_wt[ia] += w
            for b in range(a + 1, m):
                ib = idxs[b]
                co_mat[ia, ib] += w
                co_mat[ib, ia] += w

    has_news = self_wt > 0.15
    denom = np.sqrt(np.outer(self_wt, self_wt)) + 0.35
    sim = np.where(denom > 1e-8, co_mat / denom, 0.0)
    sim = np.clip(sim, 0.0, 1.0)
    np.fill_diagonal(sim, 0.0)
    return sim, has_news


def compute_pit_dna_affinity(
    xbrl_flags: np.ndarray,
    pit_row_mat: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(N, N)` positive cosine similarity on PIT SEC XBRL structural DNA at `anchor_t`."""
    N = xbrl_flags.shape[0]
    dio = pit_row_mat["pit_dio_days"]
    gm = pit_row_mat["pit_gm_ttm"]
    capex = pit_row_mat["pit_capex_yoy"]
    backlog = pit_row_mat["pit_backlog_yoy"]

    has_inv = np.isfinite(dio).astype(np.float64)
    log_dio = np.where(np.isfinite(dio), np.log1p(np.clip(dio, 0.0, 365.0)) / 6.0, 0.0)
    gm_clean = np.where(np.isfinite(gm), np.clip(gm, -0.2, 1.0), np.nan)
    gm_mu = float(np.nanmean(gm_clean)) if np.isfinite(gm_clean).any() else 0.40
    gm_sd = float(np.nanstd(gm_clean)) if np.isfinite(gm_clean).sum() > 2 else 0.25
    gm_z = np.where(np.isfinite(gm_clean), np.clip((gm_clean - gm_mu) / max(gm_sd, 0.05), -2.0, 2.0) * 0.5, 0.0)
    has_bkl = np.isfinite(backlog).astype(np.float64)
    cap_clean = np.where(np.isfinite(capex), np.clip(capex, -0.8, 1.5) * 0.35, 0.0)

    # Weight structural industry taxonomy flags strongly so Banks/Insurers/REITs/Utilities/Extractive stay distinct
    dna_vecs = np.column_stack([
        xbrl_flags[:, 0] * 1.8,   # is_bank
        xbrl_flags[:, 1] * 1.8,   # is_insurer
        xbrl_flags[:, 2] * 1.8,   # is_reit
        xbrl_flags[:, 3] * 1.6,   # is_utility
        xbrl_flags[:, 4] * 1.6,   # is_extractive
        xbrl_flags[:, 5] * 0.9,   # has_rd
        has_inv * 0.85,
        log_dio * 0.75,
        gm_z * 0.65,
        has_bkl * 0.65,
        cap_clean * 0.40,
    ])
    norms = np.linalg.norm(dna_vecs, axis=1, keepdims=True)
    has_dna = (norms.squeeze(-1) > 1e-6)
    unit = np.where(norms > 1e-6, dna_vecs / np.maximum(norms, 1e-6), 0.0)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        sim = np.maximum(0.0, np.nan_to_num(unit @ unit.T, nan=0.0))
    np.fill_diagonal(sim, 0.0)
    return sim, has_dna


def build_snn_sparse_affinity(
    raw_aff: np.ndarray,
    *,
    k: int = KNN_K,
) -> np.ndarray:
    """Build symmetrized Shared-Nearest-Neighbor (SNN) weighted adjacency matrix from `raw_aff`."""
    N = raw_aff.shape[0]
    if N <= 2:
        out = np.maximum(0.0, raw_aff.copy())
        np.fill_diagonal(out, 0.0)
        return out

    k_eff = min(k, N - 1)
    knn_w = np.zeros((N, N), dtype=np.float64)
    knn_bin = np.zeros((N, N), dtype=np.float64)

    for i in range(N):
        row = raw_aff[i]
        # Deterministic tie-break by index
        top_idx = np.argsort(-row, kind="mergesort")[:k_eff]
        pos_idx = [j for j in top_idx if j != i and row[j] > 1e-4]
        for rank_p, j in enumerate(pos_idx):
            rank_decay = 1.0 - 0.35 * (rank_p / max(k_eff, 1))
            knn_w[i, j] = row[j] * rank_decay
            knn_bin[i, j] = 1.0

    # Mutual + top-1 guaranteed connectivity + shared-neighbor Jaccard boost
    sym_direct = 0.5 * (knn_w + knn_w.T)
    mutual_boost = np.where((knn_bin > 0) & (knn_bin.T > 0), 1.25, 0.65)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        shared_cnt = np.nan_to_num(knn_bin @ knn_bin.T, nan=0.0)
    snn_sim = shared_cnt / float(k_eff)

    adj = sym_direct * mutual_boost * (0.65 + 0.35 * snn_sim) + 0.12 * snn_sim * np.maximum(0.0, raw_aff)
    np.fill_diagonal(adj, 0.0)
    return adj


def _louvain_single_level(
    adj: np.ndarray,
    *,
    resolution: float = LOUVAIN_RESOLUTION,
    max_passes: int = 15,
) -> np.ndarray:
    """Deterministic modularity maximization (Louvain local-move + coarsening) in pure NumPy/Python."""
    N = adj.shape[0]
    if N == 0:
        return np.empty(0, dtype=np.int32)
    if N == 1:
        return np.zeros(1, dtype=np.int32)

    total_2m = float(adj.sum())
    if total_2m <= 1e-12:
        return np.zeros(N, dtype=np.int32)

    # Multi-level coarsening loop
    cur_adj = adj.copy()
    node_to_super = np.arange(N, dtype=np.int32)

    for _level in range(4):
        n_cur = cur_adj.shape[0]
        if n_cur <= 2:
            break
        k_deg = cur_adj.sum(axis=1)
        comm = np.arange(n_cur, dtype=np.int32)
        sigma_tot = k_deg.copy()

        # Precompute neighbor lists for sparse fast local moves
        nbrs: list[tuple[np.ndarray, np.ndarray]] = []
        for i in range(n_cur):
            row = cur_adj[i].copy()
            row[i] = 0.0
            nz = np.flatnonzero(row > 1e-9)
            nbrs.append((nz, row[nz]))

        moved_any = False
        for _p in range(max_passes):
            moved = 0
            for i in range(n_cur):
                ci = int(comm[i])
                ki = float(k_deg[i])
                if ki <= 1e-12:
                    continue
                nz_idx, nz_w = nbrs[i]
                if len(nz_idx) == 0:
                    continue

                # Accumulate weight to neighboring communities
                c_weights: dict[int, float] = defaultdict(float)
                for j, wij in zip(nz_idx.tolist(), nz_w.tolist()):
                    c_weights[int(comm[j])] += wij

                k_i_in_old = c_weights.get(ci, 0.0)
                sigma_tot[ci] -= ki

                best_c = ci
                best_gain = 0.0
                # Baseline cost of staying in ci
                base_score = k_i_in_old - resolution * sigma_tot[ci] * ki / total_2m

                for c_cand in sorted(c_weights.keys()):
                    k_i_in = c_weights[c_cand]
                    cand_score = k_i_in - resolution * sigma_tot[c_cand] * ki / total_2m
                    gain = cand_score - base_score
                    if gain > best_gain + 1e-11:
                        best_gain = gain
                        best_c = c_cand

                comm[i] = best_c
                sigma_tot[best_c] += ki
                if best_c != ci:
                    moved += 1
                    moved_any = True
            if moved == 0:
                break

        if not moved_any:
            break

        # Renumber communities compactly in deterministic ascending order of first appearance
        uniq_c: dict[int, int] = {}
        compact = np.empty(n_cur, dtype=np.int32)
        for i, c_val in enumerate(comm.tolist()):
            if c_val not in uniq_c:
                uniq_c[c_val] = len(uniq_c)
            compact[i] = uniq_c[c_val]

        n_comms = len(uniq_c)
        if n_comms >= n_cur:
            break

        node_to_super = compact[node_to_super]

        # Coarsen adjacency matrix: M.T @ cur_adj @ M
        M = np.zeros((n_cur, n_comms), dtype=np.float64)
        M[np.arange(n_cur), compact] = 1.0
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            cur_adj = np.nan_to_num(M.T @ cur_adj @ M, nan=0.0)

    # Final deterministic compact re-index
    final_map: dict[int, int] = {}
    labels = np.empty(N, dtype=np.int32)
    for i, c_val in enumerate(node_to_super.tolist()):
        if c_val not in final_map:
            final_map[c_val] = len(final_map)
        labels[i] = final_map[c_val]
    return labels


def discover_balanced_communities(
    snn_adj: np.ndarray,
    raw_aff: np.ndarray,
    *,
    resolution: float = LOUVAIN_RESOLUTION,
    min_size: int = MIN_CLUSTER_SIZE,
    max_size: int = MAX_CLUSTER_SIZE,
) -> np.ndarray:
    """Run deterministic Louvain + recursive split of mega-clusters + absorption of tiny singletons."""
    N = snn_adj.shape[0]
    if N <= min_size * 2:
        return np.zeros(N, dtype=np.int32)

    labels = _louvain_single_level(snn_adj, resolution=resolution)

    # 1. Recursively split oversized clusters (> max_size) up to 2 rounds
    for res_split in (1.18, 1.35):
        next_id = int(labels.max()) + 1
        changed = False
        for cid in sorted(set(labels.tolist())):
            members = np.flatnonzero(labels == cid)
            if len(members) <= max_size:
                continue
            sub_raw = raw_aff[np.ix_(members, members)]
            sub_snn = build_snn_sparse_affinity(sub_raw, k=min(8, max(3, len(members) // 4)))
            sub_lbl = _louvain_single_level(sub_snn, resolution=res_split)
            if len(set(sub_lbl.tolist())) > 1:
                for sub_c in sorted(set(sub_lbl.tolist())):
                    if sub_c == 0:
                        continue
                    labels[members[sub_lbl == sub_c]] = next_id
                    next_id += 1
                changed = True
        if not changed:
            break

    # 2. Absorb tiny fragments (< min_size) into highest mean raw_aff valid cluster
    counts = Counter(labels.tolist())
    valid_cids = sorted(c for c, cnt in counts.items() if cnt >= min_size)
    if not valid_cids:
        # Keep largest cluster if all fragments were tiny
        largest_c = max(counts.keys(), key=lambda c: (counts[c], -c))
        valid_cids = [largest_c]

    valid_members = {c: np.flatnonzero(labels == c) for c in valid_cids}
    for cid in sorted(counts.keys()):
        if cid in valid_members:
            continue
        frag_js = np.flatnonzero(labels == cid)
        for j in frag_js.tolist():
            best_c = valid_cids[0]
            best_aff = -1.0
            for vc in valid_cids:
                vm = valid_members[vc]
                aff = float(raw_aff[j, vm].mean()) if len(vm) > 0 else 0.0
                if aff > best_aff + 1e-12:
                    best_aff = aff
                    best_c = vc
            labels[j] = best_c

    # Compact renumber
    remap: dict[int, int] = {}
    out = np.empty(N, dtype=np.int32)
    for i, c in enumerate(labels.tolist()):
        if c not in remap:
            remap[c] = len(remap)
        out[i] = remap[c]
    return out


# ---------------------------------------------------------------------------
# 3. Automatic Human-Readable Cluster Naming, Tiering & Temporal Tracking
# ---------------------------------------------------------------------------


def auto_name_and_tier_cluster(
    cluster_id: str,
    member_syms: list[str],
    member_indices: np.ndarray,
    *,
    raw_aff: np.ndarray,
    log_dv_vec: np.ndarray,
    xbrl_flags_mat: np.ndarray,
    pit_row_mat: dict[str, np.ndarray],
    company_names: dict[str, str],
    universe_token_df: Counter[str],
    n_universe: int,
    net_lead_flow: float = 0.0,
) -> dict[str, Any]:
    """Generate 100% automatic human-readable Chinese label, short_label, demand_focus & chain_tier."""
    m_cnt = len(member_syms)
    sub_aff = raw_aff[np.ix_(member_indices, member_indices)]
    cohesion = float(sub_aff.sum() / max(m_cnt * (m_cnt - 1), 1)) if m_cnt > 1 else 0.0

    # Centrality + liquidity leader ranking strictly at anchor_t
    deg = sub_aff.mean(axis=1) if m_cnt > 1 else np.ones(m_cnt, dtype=np.float64)
    dv = np.where(np.isfinite(log_dv_vec[member_indices]), log_dv_vec[member_indices], 15.0)
    dv_norm = (dv - dv.min()) / max(float(dv.max() - dv.min()), 1.0)
    leader_score = 0.72 * deg + 0.28 * dv_norm * max(float(deg.max()), 0.1)
    order = np.argsort(-leader_score, kind="mergesort")
    top_leaders = [member_syms[int(k)] for k in order[:3]]
    leader_tag = "/".join(top_leaders[:2])

    # 1. XBRL structural dominance check
    xb = xbrl_flags_mat[member_indices].mean(axis=0)  # [bank, insurer, reit, utility, extractive, rd]
    dio_sub = pit_row_mat["pit_dio_days"][member_indices]
    bkl_sub = pit_row_mat["pit_backlog_yoy"][member_indices]
    inv_cov = float(np.isfinite(dio_sub).mean()) if m_cnt > 0 else 0.0
    bkl_cov = float(np.isfinite(bkl_sub).mean()) if m_cnt > 0 else 0.0

    # 2. TF-IDF over member companyName tokens vs active universe
    tok_counts: Counter[str] = Counter()
    for s in member_syms:
        for w in set(_tokenize_company_name(company_names.get(s, ""))):
            tok_counts[w] += 1

    concept_scores: Counter[str] = Counter()
    for (word_set, zh_lbl) in _CONCEPT_WORDS_TO_ZH:
        sc = 0.0
        for w, tf in tok_counts.items():
            if w in word_set:
                df_u = max(universe_token_df.get(w, 1), 1)
                idf = math.log(1.0 + float(n_universe) / float(df_u))
                sc += (float(tf) / float(m_cnt)) * idf
        if sc > 0:
            concept_scores[zh_lbl] += sc

    # Reinforce with PIT XBRL structural evidence
    if xb[0] >= 0.45:
        concept_scores["银行与金融"] += 2.5
    if xb[1] >= 0.40:
        concept_scores["保险保障"] += 2.5
    if xb[2] >= 0.45:
        concept_scores["地产与机房"] += 2.5
    if xb[3] >= 0.35:
        concept_scores["电力与能源"] += 2.0
    if xb[4] >= 0.35:
        concept_scores["油气与资源"] += 2.5

    if concept_scores:
        theme_zh = concept_scores.most_common(1)[0][0]
    elif xb[5] >= 0.50 and inv_cov >= 0.45:
        theme_zh = "科技硬件"
    elif xb[5] >= 0.50:
        theme_zh = "研发创新"
    elif inv_cov >= 0.50:
        theme_zh = "实体制造"
    else:
        # Fallback to top raw English TF-IDF stem if a totally new industry vocabulary appears!
        best_en = ""
        best_idf = 0.0
        for w, tf in tok_counts.items():
            if tf >= 2:
                val = (tf / m_cnt) * math.log(1.0 + n_universe / max(universe_token_df.get(w, 1), 1))
                if val > best_idf:
                    best_idf = val
                    best_en = w.capitalize()
        theme_zh = f"{best_en}主题" if best_en else "自聚主题"

    short_label = f"{theme_zh}·{leader_tag}"
    c_num = cluster_id.replace("dyn_c", "#")
    full_label = f"动态自聚 {c_num} · {theme_zh} ({leader_tag} 等 {m_cnt} 只)"

    # Auto-infer supply-chain tier (0=Terminal/App/Finance, 1=Platform/Infra/REIT/Staples, 2=Core Tech/Mfg/Pharma, 3=Upstream Resource/Equip/Power)
    if xb[3] >= 0.30 or xb[4] >= 0.25 or theme_zh in ("油气与资源", "电力与能源", "材料与化工", "航天与军工", "电网与工业"):
        chain_tier = 3
    elif xb[0] >= 0.35 or xb[1] >= 0.35 or (theme_zh in ("银行与金融", "保险保障", "网络安全", "互联网传媒", "云与软件") and inv_cov < 0.35):
        chain_tier = 0
    elif xb[2] >= 0.35 or (theme_zh in ("地产与机房", "资本与支付", "汽车与汽配", "消费与零售", "必选食品日化", "地产链建材", "交运与物流") and xb[5] < 0.35):
        chain_tier = 1
    elif inv_cov >= 0.30 or xb[5] >= 0.30 or theme_zh in ("半导体算力", "数据与存储", "计算机硬件", "光通与网络", "生物医药", "医疗器械服务"):
        chain_tier = 2
    else:
        chain_tier = 1 if net_lead_flow > 0.10 else 0

    # Auto-infer PIT fundamental demand focus explanation
    if xb[0] >= 0.35 or xb[1] >= 0.35:
        demand_focus = "自发现金融服务簇：重点跟踪营收增速加速度、利率/信用周期敏感度与同簇动量健康扩散度"
    elif inv_cov >= 0.45:
        demand_focus = "自发现实体/硬件供需簇：重点跟踪 PIT 库存紧平衡(DIO周转拐点)、毛利率环比扩张与因果上下游拉动"
    elif bkl_cov >= 0.35:
        demand_focus = "自发现订单/订阅驱动簇：重点跟踪 PIT 合同负债(递延收入/RPO)增速、营收加速度与客户 CapEx 传导"
    else:
        demand_focus = "自发现景气共振簇：重点跟踪 PIT 营收与毛利环比二阶拐点、簇内健康扩散度与跨簇先行滞后传导"

    return {
        "cluster_id": cluster_id,
        "theme_zh": theme_zh,
        "short_label": short_label,
        "label": full_label,
        "demand_focus": demand_focus,
        "chain_tier": int(chain_tier),
        "cohesion": round(cohesion, 4),
        "leaders": top_leaders,
    }


# ---------------------------------------------------------------------------
# 4. Strictly Causal Directed Lead-Lag Supply-Chain Edge Discovery (`<= t_k`)
# ---------------------------------------------------------------------------


def discover_causal_cluster_edges(
    clusters: dict[str, list[int]],
    *,
    ret_window_252: np.ndarray,
    anal_window_252: np.ndarray,
    capex_q_hist: np.ndarray,
    backlog_q_hist: np.ndarray,
    rev_acc_q_hist: np.ndarray,
    gm_qoq_q_hist: np.ndarray,
    news_sim: np.ndarray,
    raw_aff: np.ndarray,
    syms_active: list[str],
) -> tuple[list[dict[str, Any]], dict[str, list[str]], dict[str, list[str]], dict[str, float]]:
    """Discover asymmetric directed transmission edges `Cluster A (driver) -> Cluster B (receiver)` strictly `<= t_k`.

    Combines:
      1. Non-overlapping 10-day block Granger lead-lag `t`-stat over trailing <= 252 trading days:
         Does Cluster A's lagged 10d return + analyst revision impulse predict Cluster B's next-10d
         market-stripped return controlling for Cluster B's own lagged 10d return?
      2. Trailing quarterly (63d-stepped, <= 12 quarters) PIT CapEx/Backlog(t-1Q) -> RevAccel/GM_QoQ(t) `t`-stat.
      3. Cross-cluster PIT news co-mention density (`<= t_k`).

    Returns:
      `(edges_list, downstream_driver_syms_by_cluster, upstream_receiver_syms_by_cluster, net_lead_flow_by_cluster)`
      Note: Following `supply_chain_graph` convention, for cluster `C`:
        - `downstream` = stocks in driver clusters `A` (`A -> C`) whose demand/CapEx pulls `C`!
        - `upstream`   = stocks in receiver/supplier clusters `B` (`C -> B`) that confirm `C`'s expansion!
    """
    cids = sorted(clusters.keys())
    K = len(cids)
    if K <= 1:
        return [], {c: [] for c in cids}, {c: [] for c in cids}, {c: 0.0 for c in cids}

    W = ret_window_252.shape[0]
    # Equal-weight market strip on ret_window_252 strictly across syms_active
    fin_r = np.isfinite(ret_window_252)
    eqw_r = np.where(fin_r, ret_window_252, 0.0).sum(axis=1, keepdims=True) / np.maximum(fin_r.sum(axis=1, keepdims=True), 1)
    res_r = np.where(fin_r, ret_window_252 - eqw_r, np.nan)

    # Build cluster daily residual return & analyst revision series (W, K)
    c_ret = np.zeros((W, K), dtype=np.float64)
    c_anal = np.zeros((W, K), dtype=np.float64)
    for k_i, cid in enumerate(cids):
        js = clusters[cid]
        sub = res_r[:, js]
        f_sub = np.isfinite(sub)
        c_ret[:, k_i] = np.where(f_sub, sub, 0.0).sum(axis=1) / np.maximum(f_sub.sum(axis=1), 1)
        if anal_window_252.shape[0] == W:
            a_sub = anal_window_252[:, js]
            fa = np.isfinite(a_sub)
            c_anal[:, k_i] = np.where(fa, a_sub, 0.0).sum(axis=1) / np.maximum(fa.sum(axis=1), 1)

    # Build non-overlapping 10-day block returns ending at W (strictly <= t_k)
    block_len = 10
    n_blocks = W // block_len
    t_ret_mat = np.zeros((K, K), dtype=np.float64)
    if n_blocks >= 8:
        start0 = W - n_blocks * block_len
        blk_r = c_ret[start0:].reshape(n_blocks, block_len, K).sum(axis=1)  # (n_blocks, K)
        blk_a = c_anal[start0:].reshape(n_blocks, block_len, K).mean(axis=1)
        # Standardize blocks per cluster
        r_sd = np.maximum(blk_r.std(axis=0, keepdims=True), 1e-6)
        r_z = (blk_r - blk_r.mean(axis=0, keepdims=True)) / r_sd
        a_sd = np.maximum(blk_a.std(axis=0, keepdims=True), 1e-6)
        a_z = np.where(blk_a.std(axis=0, keepdims=True) > 1e-6, (blk_a - blk_a.mean(axis=0, keepdims=True)) / a_sd, 0.0)
        impulse_lag = 0.75 * r_z[:-1] + 0.25 * a_z[:-1]  # (n_blocks - 1, K) at tau - 1
        resp_curr = r_z[1:]                               # (n_blocks - 1, K) at tau
        own_lag = r_z[:-1]
        m_obs = resp_curr.shape[0]

        for b_i in range(K):
            y = resp_curr[:, b_i]
            x_own = own_lag[:, b_i]
            # Partial out B's own lag
            oo = float(np.dot(x_own, x_own))
            y_orth = y - (float(np.dot(x_own, y)) / oo) * x_own if oo > 1e-8 else y
            y_norm = float(np.linalg.norm(y_orth))
            if y_norm <= 1e-8:
                continue
            for a_i in range(K):
                if a_i == b_i:
                    continue
                xa = impulse_lag[:, a_i]
                xa_orth = xa - (float(np.dot(x_own, xa)) / oo) * x_own if oo > 1e-8 else xa
                xa_norm = float(np.linalg.norm(xa_orth))
                if xa_norm <= 1e-8:
                    continue
                p_corr = float(np.dot(xa_orth, y_orth) / (xa_norm * y_norm))
                p_corr = max(-0.95, min(0.95, p_corr))
                df_eff = max(m_obs - 3, 2)
                t_val = p_corr * math.sqrt(df_eff / max(1.0 - p_corr * p_corr, 1e-4))
                t_ret_mat[a_i, b_i] = t_val

    # Channel 2: Quarterly PIT Fundamental CapEx/Backlog(q-1) -> RevAccel/GM_QoQ(q) lead-lag
    t_fund_mat = np.zeros((K, K), dtype=np.float64)
    Q = capex_q_hist.shape[0]
    if Q >= 5:
        c_imp_q = np.full((Q, K), np.nan, dtype=np.float64)
        c_rsp_q = np.full((Q, K), np.nan, dtype=np.float64)
        z_cap_q = _cs_z_matrix(capex_q_hist, np.isfinite(capex_q_hist), clip_val=3.0)
        z_bkl_q = _cs_z_matrix(backlog_q_hist, np.isfinite(backlog_q_hist), clip_val=3.0)
        z_rac_q = _cs_z_matrix(rev_acc_q_hist, np.isfinite(rev_acc_q_hist), clip_val=3.0)
        z_gmq_q = _cs_z_matrix(gm_qoq_q_hist, np.isfinite(gm_qoq_q_hist), clip_val=3.0)

        for k_i, cid in enumerate(cids):
            js = clusters[cid]
            for q_i in range(Q):
                vals_i = []
                for arr_z, wt in ((z_cap_q[q_i, js], 0.65), (z_bkl_q[q_i, js], 0.35)):
                    fin = arr_z[np.isfinite(arr_z)]
                    if len(fin) > 0:
                        vals_i.append((float(fin.mean()), wt))
                if vals_i:
                    c_imp_q[q_i, k_i] = sum(v * w for v, w in vals_i) / sum(w for _, w in vals_i)

                vals_r = []
                for arr_z, wt in ((z_rac_q[q_i, js], 0.50), (z_gmq_q[q_i, js], 0.50)):
                    fin = arr_z[np.isfinite(arr_z)]
                    if len(fin) > 0:
                        vals_r.append((float(fin.mean()), wt))
                if vals_r:
                    c_rsp_q[q_i, k_i] = sum(v * w for v, w in vals_r) / sum(w for _, w in vals_r)

        imp_prev = c_imp_q[:-1]
        rsp_next = c_rsp_q[1:]
        for a_i in range(K):
            for b_i in range(K):
                if a_i == b_i:
                    continue
                x = imp_prev[:, a_i]
                y = rsp_next[:, b_i]
                ok = np.isfinite(x) & np.isfinite(y)
                n_ok = int(ok.sum())
                if n_ok < 5:
                    continue
                xv = x[ok] - x[ok].mean()
                yv = y[ok] - y[ok].mean()
                denom = float(np.linalg.norm(xv) * np.linalg.norm(yv))
                if denom <= 1e-8:
                    continue
                rc = max(-0.92, min(0.92, float(np.dot(xv, yv) / denom)))
                shrink = min(1.0, n_ok / 10.0)
                t_fund_mat[a_i, b_i] = shrink * rc * math.sqrt(max(n_ok - 2, 1) / max(1.0 - rc * rc, 0.05))

    # Channel 3: Cross-cluster news co-mention + return boundary bridge density
    cross_bridge = np.zeros((K, K), dtype=np.float64)
    for a_i, ca in enumerate(cids):
        ja = clusters[ca]
        for b_i in range(a_i + 1, K):
            jb = clusters[cids[b_i]]
            n_ab = float(news_sim[np.ix_(ja, jb)].mean()) if news_sim.size else 0.0
            r_ab = float(np.maximum(0.0, raw_aff[np.ix_(ja, jb)]).mean())
            val = 0.60 * n_ab * 10.0 + 0.40 * r_ab * 2.5
            cross_bridge[a_i, b_i] = val
            cross_bridge[b_i, a_i] = val

    # Directed causal score T_{A -> B} with asymmetry filter (net lead direction wins!)
    T_mat = (
        0.55 * np.maximum(0.0, t_ret_mat - 0.55)
        + 0.35 * np.maximum(0.0, t_fund_mat - 0.45)
        + 0.10 * np.clip(cross_bridge, 0.0, 2.0)
    )
    np.fill_diagonal(T_mat, 0.0)

    cand_edges: list[tuple[float, int, int]] = []
    for a_i in range(K):
        for b_i in range(K):
            if a_i == b_i:
                continue
            tab = float(T_mat[a_i, b_i])
            tba = float(T_mat[b_i, a_i])
            # Require positive causal transmission and net asymmetry (or clear lead t-stat)
            if tab >= 0.22 and (tab >= tba + 0.06 or (tab >= tba and a_i < b_i and tab >= 0.40)):
                cand_edges.append((tab, a_i, b_i))

    cand_edges.sort(key=lambda x: (-x[0], x[1], x[2]))

    # Guarantee every cluster has at least its strongest incoming or outgoing causal link if > 0.12
    out_deg: Counter[int] = Counter()
    in_deg: Counter[int] = Counter()
    selected_pairs: list[tuple[int, int, float]] = []
    used_undirected: set[tuple[int, int]] = set()

    for score, a_i, b_i in cand_edges:
        undir = (min(a_i, b_i), max(a_i, b_i))
        if undir in used_undirected:
            continue
        if out_deg[a_i] >= 4 or in_deg[b_i] >= 4:
            continue
        selected_pairs.append((a_i, b_i, score))
        used_undirected.add(undir)
        out_deg[a_i] += 1
        in_deg[b_i] += 1

    # Ensure no isolated node lacks at least 1 backbone edge when positive link exists
    for k_i in range(K):
        if out_deg[k_i] + in_deg[k_i] > 0:
            continue
        best_other = -1
        best_dir = (k_i, 0)
        best_sc = 0.08
        for o_i in range(K):
            if o_i == k_i:
                continue
            if T_mat[o_i, k_i] > best_sc:
                best_sc = float(T_mat[o_i, k_i])
                best_other = o_i
                best_dir = (o_i, k_i)
            if T_mat[k_i, o_i] > best_sc:
                best_sc = float(T_mat[k_i, o_i])
                best_other = o_i
                best_dir = (k_i, o_i)
        if best_other >= 0:
            undir = (min(best_dir[0], best_dir[1]), max(best_dir[0], best_dir[1]))
            if undir not in used_undirected:
                selected_pairs.append((best_dir[0], best_dir[1], best_sc))
                used_undirected.add(undir)
                out_deg[best_dir[0]] += 1
                in_deg[best_dir[1]] += 1

    edges_out: list[dict[str, Any]] = []
    dn_syms_by_c: dict[str, list[str]] = {c: [] for c in cids}
    up_syms_by_c: dict[str, list[str]] = {c: [] for c in cids}
    net_flow: dict[str, float] = {c: 0.0 for c in cids}

    for a_i, b_i, sc in selected_pairs:
        ca, cb = cids[a_i], cids[b_i]
        ja, jb = clusters[ca], clusters[cb]
        net_flow[ca] += sc
        net_flow[cb] -= sc

        # Identify top bridge stocks in driver A and receiver B by cross-cluster affinity <= t_k
        cross_sub = raw_aff[np.ix_(ja, jb)] + 0.5 * (news_sim[np.ix_(ja, jb)] if news_sim.size else 0.0)
        a_scores = cross_sub.max(axis=1)
        b_scores = cross_sub.max(axis=0)
        top_a_syms = [syms_active[ja[int(k)]] for k in np.argsort(-a_scores, kind="mergesort")[:4]]
        top_b_syms = [syms_active[jb[int(k)]] for k in np.argsort(-b_scores, kind="mergesort")[:4]]

        for s in top_a_syms:
            if s not in dn_syms_by_c[cb]:
                dn_syms_by_c[cb].append(s)
        for s in top_b_syms:
            if s not in up_syms_by_c[ca]:
                up_syms_by_c[ca].append(s)

        bridge_syms = list(dict.fromkeys([*top_a_syms[:2], *top_b_syms[:2]]))
        weight_int = max(2, min(8, int(round(2.0 + sc * 3.5))))
        edges_out.append({
            "source": ca,
            "target": cb,
            "causal_score": round(sc, 4),
            "ret_lead_tstat": round(float(t_ret_mat[a_i, b_i]), 3),
            "fund_lead_tstat": round(float(t_fund_mat[a_i, b_i]), 3),
            "weight": weight_int,
            "bridge_symbols": bridge_syms,
        })

    return edges_out, dn_syms_by_c, up_syms_by_c, net_flow


# ---------------------------------------------------------------------------
# 5. Full Historical Zero-Lookahead Dynamic Cluster & Resonance Pipeline
# ---------------------------------------------------------------------------


def _load_pit_news_events(
    finbert_path: Path,
    *,
    max_date: pd.Timestamp | None = None,
) -> list[tuple[int, tuple[str, ...]]]:
    """Load and sort multi-symbol news events `(trade_date_ordinal, (SYM1, SYM2, ...))` strictly `<= max_date`."""
    if not finbert_path.is_file():
        return []
    try:
        fb = pd.read_parquet(finbert_path, columns=["trade_date", "symbols"])
    except Exception:
        return []
    if fb.empty:
        return []

    s_col = fb["symbols"].astype(str)
    multi_mask = s_col.str.contains(r"\|", regex=True, na=False)
    fb = fb.loc[multi_mask].copy()
    if fb.empty:
        return []

    td = pd.to_datetime(fb["trade_date"], errors="coerce").dt.normalize()
    valid = td.notna()
    if max_date is not None:
        valid &= td <= pd.Timestamp(max_date).normalize()
    fb = fb.loc[valid]
    td = td.loc[valid]

    events: list[tuple[int, tuple[str, ...]]] = []
    for d_ts, raw_syms in zip(td, fb["symbols"].astype(str)):
        toks = tuple(dict.fromkeys(t.strip().upper() for t in raw_syms.split("|") if t.strip()))
        if 2 <= len(toks) <= 6:
            events.append((d_ts.date().toordinal(), toks))
    events.sort(key=lambda x: x[0])
    return events


def _load_company_names_map(profile_path: Path) -> dict[str, str]:
    if not profile_path.is_file():
        return {}
    try:
        df = pd.read_parquet(profile_path, columns=["symbol", "companyName"])
        return {
            _norm_sym(r.symbol): str(r.companyName or "").strip()
            for r in df.itertuples(index=False)
            if _norm_sym(r.symbol)
        }
    except Exception:
        return {}


def build_dynamic_clusters_and_resonance(
    panel_df: pd.DataFrame,
    *,
    end_date: pd.Timestamp | date | str | None = None,
    wide_close_path: Path = LEGACY_APEX_CACHE / "wide_close.parquet",
    finbert_path: Path = LEGACY_APEX_CACHE / "finbert_scored.parquet",
    profile_path: Path = LEGACY_SUPERCORE_CACHE / "alphapilot_raw" / "profile_us.parquet",
    stage3_facts_dir: Path = DEFAULT_STAGE3_FACTS_DIR,
    stage3_cik_map_path: Path = DEFAULT_STAGE3_CIK_MAP_PATH,
    on_demand_dir: Path = DEFAULT_SEC_ON_DEMAND_DIR,
    ciks_parquet_path: Path = DEFAULT_ALPHAPILOT_CIKS_PATH,
    anchor_step_td: int = ANCHOR_STEP_TD,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build 100% zero-lookahead dynamic sector clusters, causal lead-lag edges, and daily resonance panel.

    Returns:
      - `enriched_panel_df`: `panel_df` enriched with dynamic `sc_ecosystem`, `sc_ecosystem_label`,
        `sc_customer_capex_pull`, `sc_upstream_confirm`, `sc_peer_breadth`, `z_demand_fund`,
        `dyn_knn_rel_mom_20d`, `dyn_cluster_breadth_delta_20d`, `dyn_cluster_cohesion`,
        `is_blowoff_reversal`, `demand_cycle_stage`, `cond_log_dv_20d`, `blowoff_ext_pen`.
      - `anchors_df`: Compact historical anchor topology table (`supercore_dynamic_anchors.parquet`)
        enabling `< 3ms` zero-lookahead historical playback in `#us-panorama` on any date.
      - `latest_dynamic_map`: Latest-anchor supply-chain map dict compatible with `supercore_supply_chain_map.json`.
    """
    from us_supercore.fundamental_demand import compute_trend_conditioned_features

    t0 = time.time()
    df = panel_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()

    cutoff_ts: pd.Timestamp | None = None
    cutoff_filed: date | None = None
    if end_date is not None:
        cutoff_ts = pd.Timestamp(end_date).normalize()
        df = df[df["date"] <= cutoff_ts].copy()
        cutoff_filed = cutoff_ts.date() - timedelta(days=1)

    df = df.sort_values(["date", "symbol"]).reset_index(drop=True)
    if df.empty:
        return df, pd.DataFrame(), {"schema_version": SCHEMA_DYNAMIC_MAP_VERSION, "ecosystems": {}, "symbol_to_ecosystem": {}}

    for c in PIT_DEMAND_RAW_COLS:
        if c not in df.columns:
            df[c] = np.float32(np.nan)

    # Ensure strictly per-date z_rule_35 exists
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
            df["z_rule_35"] = df["z_rule_35"].where(df["z_rule_35"].notna(), calc_zr).astype(np.float32) if "z_rule_35" in df.columns else calc_zr
        else:
            df["z_rule_35"] = np.float32(0.0)

    df = compute_trend_conditioned_features(df)

    dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    syms = sorted(df["symbol"].unique())
    T, N = len(dates), len(syms)
    d_idx = {d: i for i, d in enumerate(dates)}
    s_idx = {s: j for j, s in enumerate(syms)}
    ti = df["date"].map(d_idx).to_numpy(dtype=np.int64)
    si = df["symbol"].map(s_idx).to_numpy(dtype=np.int64)

    active = np.zeros((T, N), dtype=bool)
    active[ti, si] = True

    def _to_mat(col: str) -> np.ndarray:
        m = np.full((T, N), np.nan, dtype=np.float64)
        if col in df.columns:
            m[ti, si] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        return m

    # Load daily returns strictly <= max(dates) (prefer wide_close for pre-2015 252d warm-up, fallback to panel close/ret_1d)
    max_panel_ts = dates[-1]
    if wide_close_path.is_file():
        wc = pd.read_parquet(wide_close_path)
        wc.index = pd.to_datetime(wc.index).normalize()
        wc = wc[~wc.index.duplicated(keep="last")].sort_index()
        wc = wc[wc.index <= max_panel_ts]
        # Align columns strictly to `syms` (no out-of-panel columns enter!)
        wc_aligned = wc.reindex(columns=syms)
        ret_full_df = wc_aligned.pct_change(fill_method=None).clip(-0.35, 0.35)
    else:
        c_mat = _to_mat("close")
        c_df = pd.DataFrame(c_mat, index=dates, columns=syms)
        ret_full_df = c_df.pct_change(fill_method=None).clip(-0.35, 0.35)

    # Ensure every panel date exists in ret_full_df
    ret_cal = ret_full_df.index.union(dates).sort_values()
    ret_full_df = ret_full_df.reindex(index=ret_cal, columns=syms)
    ret_full_arr = ret_full_df.to_numpy(dtype=np.float64)
    ret_cal_pos = {d: i for i, d in enumerate(ret_cal)}

    # 20-day trailing stock return matrix aligned to `dates` (strictly <= d, for peer momentum spillover!)
    ret_on_panel = ret_full_df.reindex(dates).to_numpy(dtype=np.float64)
    log1p_r = np.where(np.isfinite(ret_on_panel), np.log1p(np.clip(ret_on_panel, -0.35, 0.35)), 0.0)
    csum_r = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(log1p_r, axis=0)])
    cnt_r = np.vstack([np.zeros((1, N), dtype=np.int32), np.cumsum(np.isfinite(ret_on_panel).astype(np.int32), axis=0)])
    mom20_mat = np.full((T, N), np.nan, dtype=np.float64)
    for t_i in range(T):
        t_lo = max(0, t_i + 1 - 20)
        n_v = cnt_r[t_i + 1] - cnt_r[t_lo]
        s_v = csum_r[t_i + 1] - csum_r[t_lo]
        mom20_mat[t_i] = np.where(active[t_i] & (n_v >= 10), np.expm1(s_v), np.nan)

    m_capex = _to_mat("pit_capex_yoy")
    m_anal = _to_mat("anal_fb_60d")
    m_idio = _to_mat("idio_mom_120d")
    m_zrule = _to_mat("z_rule_35")
    m_logdv = _to_mat("log_dv_20d")
    m_dio = _to_mat("pit_dio_days")
    m_gm_ttm = _to_mat("pit_gm_ttm")
    m_gm_qoq = _to_mat("pit_gm_qoq_delta")
    m_inv_tight = _to_mat("pit_inv_tightness")
    m_rev_yoy = _to_mat("pit_rev_yoy")
    m_rev_accel = _to_mat("pit_rev_accel")
    m_backlog = _to_mat("pit_backlog_yoy")

    z_capex = _cs_z_matrix(m_capex, active, clip_val=3.5)
    z_anal = _cs_z_matrix(m_anal, active, clip_val=3.5)
    z_idio = _cs_z_matrix(m_idio, active, clip_val=3.5)
    z_mom20 = _cs_z_matrix(mom20_mat, active, clip_val=3.5)

    has_c = np.isfinite(z_capex)
    has_a = np.isfinite(z_anal)
    has_i = np.isfinite(z_idio)
    dn_sig = np.where(
        has_c & has_a,
        0.55 * z_capex + 0.45 * z_anal,
        np.where(has_c, z_capex, np.where(has_a, z_anal, np.nan)),
    )
    up_sig = np.where(
        has_a & has_i,
        0.50 * z_anal + 0.50 * z_idio,
        np.where(has_i, z_idio, np.where(has_a, z_anal, np.nan)),
    )
    peer_healthy = (
        active
        & np.isfinite(m_idio)
        & (m_idio > 0.0)
        & ((np.isfinite(m_anal) & (m_anal >= 0.0)) | (np.isfinite(m_zrule) & (m_zrule > 0.0)))
    )

    # Load PIT XBRL DNA index (strictly gated by cutoff_filed), PIT news events, and static company names
    dna_index = build_pit_xbrl_dna_index(
        syms,
        cutoff_filed=cutoff_filed,
        stage3_facts_dir=stage3_facts_dir,
        stage3_cik_map_path=stage3_cik_map_path,
        on_demand_dir=on_demand_dir,
        ciks_parquet_path=ciks_parquet_path,
    )
    news_events = _load_pit_news_events(finbert_path, max_date=max_panel_ts)
    company_names = _load_company_names_map(profile_path)

    # Output matrices (T, N)
    eco_key_mat = np.full((T, N), "", dtype=object)
    eco_lbl_mat = np.full((T, N), "", dtype=object)
    raw_cust_pull = np.full((T, N), np.nan, dtype=np.float64)
    raw_up_conf = np.full((T, N), np.nan, dtype=np.float64)
    peer_breadth = np.full((T, N), np.nan, dtype=np.float64)
    knn_mom_lead = np.full((T, N), np.nan, dtype=np.float64)
    cluster_cohesion_mat = np.full((T, N), np.nan, dtype=np.float64)
    cluster_raw_breadth = np.full((T, N), np.nan, dtype=np.float64)

    # Persistent temporal cluster tracking state (strictly causal forward state!)
    next_persist_num = 1
    # Recent clusters history: cid -> (last_seen_anchor_idx, set_of_symbols, age_anchors)
    recent_clusters: dict[str, tuple[int, set[str], int]] = {}
    anchor_rows: list[dict[str, Any]] = []
    latest_dynamic_map: dict[str, Any] = {}

    anchor_t_list = list(range(0, T, max(1, int(anchor_step_td))))

    for a_ord_idx, t_anc in enumerate(anchor_t_list):
        t_next = anchor_t_list[a_ord_idx + 1] if (a_ord_idx + 1) < len(anchor_t_list) else T
        anc_ts = dates[t_anc]
        anc_iso = anc_ts.strftime("%Y-%m-%d")
        anc_date = anc_ts.date()

        act_js = np.flatnonzero(active[t_anc])
        n_act = len(act_js)
        if n_act < 4:
            continue
        syms_act = [syms[int(j)] for j in act_js.tolist()]
        act_sym_to_local = {s: k for k, s in enumerate(syms_act)}

        # 1. Equal-weight market-stripped residual correlations over 60d and 252d strictly <= anc_ts
        rc_pos = ret_cal_pos[anc_ts]
        r60 = ret_full_arr[max(0, rc_pos + 1 - 60) : rc_pos + 1, :][:, act_js]
        r252 = ret_full_arr[max(0, rc_pos + 1 - 252) : rc_pos + 1, :][:, act_js]
        c60, ok60 = compute_eqw_stripped_corr(r60, min_obs=18, shrinkage=0.15)
        c252, ok252 = compute_eqw_stripped_corr(r252, min_obs=45, shrinkage=0.15)
        s_ret = np.where(
            ok252[:, None] & ok252[None, :],
            0.52 * np.maximum(0.0, c60) + 0.48 * np.maximum(0.0, c252),
            np.maximum(0.0, c60),
        )

        # 2. PIT News Co-Mention Affinity strictly <= anc_date
        s_news, has_news = compute_pit_news_comention_affinity(
            news_events, anc_date.toordinal(), act_sym_to_local, n_act
        )

        # 3. PIT SEC XBRL DNA Affinity strictly filed <= anc_date - 1d
        xbrl_flags = query_pit_xbrl_flags_at_date(dna_index, syms_act, anc_date)
        pit_anc = {
            "pit_dio_days": m_dio[t_anc, act_js],
            "pit_gm_ttm": m_gm_ttm[t_anc, act_js],
            "pit_capex_yoy": m_capex[t_anc, act_js],
            "pit_backlog_yoy": m_backlog[t_anc, act_js],
        }
        s_dna, has_dna = compute_pit_dna_affinity(xbrl_flags, pit_anc)

        # Graceful per-pair modality weight renormalization
        w_ret = np.full((n_act, n_act), 0.74, dtype=np.float64)
        w_news = np.where(has_news[:, None] & has_news[None, :], 0.14, 0.0)
        w_dna = np.where(has_dna[:, None] & has_dna[None, :], 0.12, 0.0)
        w_tot = w_ret + w_news + w_dna
        raw_aff = (w_ret * s_ret + w_news * s_news + w_dna * s_dna) / np.maximum(w_tot, 1e-6)
        np.fill_diagonal(raw_aff, 0.0)

        snn_adj = build_snn_sparse_affinity(raw_aff, k=KNN_K)
        raw_labels = discover_balanced_communities(snn_adj, raw_aff)

        # Group local indices by discovered community
        raw_groups: dict[int, list[int]] = defaultdict(list)
        for loc_i, c_int in enumerate(raw_labels.tolist()):
            raw_groups[int(c_int)].append(loc_i)
        raw_c_keys = sorted(raw_groups.keys())

        # Temporal Jaccard matching against active clusters from last 3 anchors (strictly causal!)
        elig_prev = {
            pid: info
            for pid, info in recent_clusters.items()
            if (a_ord_idx - info[0]) <= 3
        }
        cand_matches: list[tuple[float, str, int]] = []
        for rk in raw_c_keys:
            cur_set = {syms_act[i] for i in raw_groups[rk]}
            for pid, (_last_a, prev_set, _age) in elig_prev.items():
                inter = len(cur_set & prev_set)
                if inter == 0:
                    continue
                jacc = inter / float(len(cur_set | prev_set))
                if jacc >= JACCARD_MATCH_THR:
                    cand_matches.append((jacc, pid, rk))
        cand_matches.sort(key=lambda x: (-x[0], x[1], x[2]))

        used_prev: set[str] = set()
        assigned_cid: dict[int, tuple[str, float, str, str | None, int]] = {}
        for jacc, pid, rk in cand_matches:
            if pid in used_prev or rk in assigned_cid:
                continue
            used_prev.add(pid)
            prev_age = elig_prev[pid][2]
            lifecycle = "stable" if jacc >= 0.62 else "recombined"
            assigned_cid[rk] = (pid, round(jacc, 4), lifecycle, None, prev_age + 1)

        # Unmatched communities: classify as `split_emerged` (if >=50% came from one prior cluster) or `newly_born`
        for rk in raw_c_keys:
            if rk in assigned_cid:
                continue
            cur_set = {syms_act[i] for i in raw_groups[rk]}
            parent_id: str | None = None
            best_frac = 0.0
            for pid, (last_a, prev_set, _age) in elig_prev.items():
                if last_a == a_ord_idx - 1 and len(cur_set) > 0:
                    frac = len(cur_set & prev_set) / float(len(cur_set))
                    if frac > best_frac:
                        best_frac = frac
                        parent_id = pid
            new_cid = f"dyn_c{next_persist_num:03d}"
            next_persist_num += 1
            if a_ord_idx == 0:
                lc = "stable"
                p_out = None
            elif best_frac >= 0.50 and parent_id is not None:
                lc = "split_emerged"
                p_out = parent_id
            else:
                lc = "newly_born"
                p_out = None
            assigned_cid[rk] = (new_cid, 0.0, lc, p_out, 1)

        clusters_local: dict[str, list[int]] = {}
        lifecycle_meta: dict[str, dict[str, Any]] = {}
        for rk in raw_c_keys:
            cid, jacc, lc, p_out, age_n = assigned_cid[rk]
            clusters_local[cid] = raw_groups[rk]
            cur_set = {syms_act[i] for i in raw_groups[rk]}
            recent_clusters[cid] = (a_ord_idx, cur_set, age_n)
            lifecycle_meta[cid] = {
                "jaccard_prev": jacc,
                "lifecycle": lc,
                "lifecycle_label": LIFECYCLE_LABELS.get(lc, lc),
                "parent_cluster_id": p_out,
                "age_anchors": age_n,
            }

        # 4. Discover causal directed lead-lag edges strictly <= t_anc
        anal_raw = m_anal[max(0, t_anc + 1 - r252.shape[0]) : t_anc + 1, :][:, act_js]
        if anal_raw.shape[0] == r252.shape[0]:
            anal_w252 = anal_raw
        elif 0 < anal_raw.shape[0] < r252.shape[0]:
            pad_top = np.zeros((r252.shape[0] - anal_raw.shape[0], anal_raw.shape[1]), dtype=np.float64)
            anal_w252 = np.vstack([pad_top, anal_raw])
        else:
            anal_w252 = np.zeros_like(r252)
        q_idxs = list(range(t_anc, max(-1, t_anc - 12 * 63), -63))[::-1]
        edges_anc, dn_syms_by_c, up_syms_by_c, net_flow = discover_causal_cluster_edges(
            clusters_local,
            ret_window_252=r252,
            anal_window_252=anal_w252,
            capex_q_hist=m_capex[np.ix_(q_idxs, act_js)],
            backlog_q_hist=m_backlog[np.ix_(q_idxs, act_js)],
            rev_acc_q_hist=m_rev_accel[np.ix_(q_idxs, act_js)],
            gm_qoq_q_hist=m_gm_qoq[np.ix_(q_idxs, act_js)],
            news_sim=s_news,
            raw_aff=raw_aff,
            syms_active=syms_act,
        )

        # 5. Auto-name & tier every cluster strictly from <= t_anc information
        univ_tok_df: Counter[str] = Counter()
        for s in syms_act:
            for w in set(_tokenize_company_name(company_names.get(s, ""))):
                univ_tok_df[w] += 1

        cluster_infos: dict[str, dict[str, Any]] = {}
        tier_buckets: dict[int, list[str]] = defaultdict(list)
        for cid in sorted(clusters_local.keys()):
            loc_js = np.asarray(clusters_local[cid], dtype=np.int64)
            m_syms = [syms_act[int(k)] for k in loc_js.tolist()]
            cinfo = auto_name_and_tier_cluster(
                cid,
                m_syms,
                loc_js,
                raw_aff=raw_aff,
                log_dv_vec=m_logdv[t_anc, act_js],
                xbrl_flags_mat=xbrl_flags,
                pit_row_mat=pit_anc,
                company_names=company_names,
                universe_token_df=univ_tok_df,
                n_universe=n_act,
                net_lead_flow=net_flow.get(cid, 0.0),
            )
            cinfo.update(lifecycle_meta[cid])
            cinfo["peers"] = m_syms
            cinfo["downstream"] = dn_syms_by_c.get(cid, [])[:8]
            cinfo["upstream"] = up_syms_by_c.get(cid, [])[:8]
            cluster_infos[cid] = cinfo
            tier_buckets[cinfo["chain_tier"]].append(cid)

        # Assign deterministic slot order within each tier
        for t_tier, cid_list in tier_buckets.items():
            for slot_i, cid in enumerate(sorted(cid_list)):
                cluster_infos[cid]["chain_slot"] = slot_i

        # Deduplicate short_labels if two distinct sub-clusters share the same theme_zh (leader_tag already differentiates them!)
        edges_json_str = json.dumps(edges_anc, ensure_ascii=False)
        for cid in sorted(cluster_infos.keys()):
            ci = cluster_infos[cid]
            anchor_rows.append({
                "anchor_date": anc_iso,
                "cluster_id": cid,
                "label": ci["label"],
                "short_label": ci["short_label"],
                "theme_zh": ci["theme_zh"],
                "demand_focus": ci["demand_focus"],
                "chain_tier": int(ci["chain_tier"]),
                "chain_slot": int(ci["chain_slot"]),
                "member_count": len(ci["peers"]),
                "cohesion": float(ci["cohesion"]),
                "lifecycle": ci["lifecycle"],
                "lifecycle_label": ci["lifecycle_label"],
                "jaccard_prev": float(ci["jaccard_prev"]),
                "age_anchors": int(ci["age_anchors"]),
                "parent_cluster_id": ci["parent_cluster_id"] or "",
                "leaders_json": json.dumps(ci["leaders"], ensure_ascii=False),
                "peers_json": json.dumps(ci["peers"], ensure_ascii=False),
                "downstream_json": json.dumps(ci["downstream"], ensure_ascii=False),
                "upstream_json": json.dumps(ci["upstream"], ensure_ascii=False),
                "edges_json": edges_json_str,
            })

        # Precompute normalized k-NN weights per local active stock for fast daily peer breadth & momentum spillover
        knn_norm = snn_adj.copy()
        np.fill_diagonal(knn_norm, 0.0)
        row_sums = knn_norm.sum(axis=1, keepdims=True)
        knn_prob = np.where(row_sums > 1e-9, knn_norm / np.maximum(row_sums, 1e-9), 0.0)

        # Directed incoming & outgoing causal edge weights by cluster
        in_edges_by_c: dict[str, list[tuple[str, float]]] = defaultdict(list)
        out_edges_by_c: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for ed in edges_anc:
            in_edges_by_c[ed["target"]].append((ed["source"], float(ed["causal_score"])))
            out_edges_by_c[ed["source"]].append((ed["target"], float(ed["causal_score"])))

        # 6. Emit daily features across [t_anc, t_next) using ONLY frozen t_anc graph!
        t_slice = slice(t_anc, t_next)
        n_days_blk = t_next - t_anc

        # Cluster-level daily downstream impulse & upstream confirmation averages
        c_dn_day: dict[str, np.ndarray] = {}
        c_up_day: dict[str, np.ndarray] = {}
        for cid, loc_js in clusters_local.items():
            g_js = act_js[loc_js]
            d_sub = dn_sig[t_slice][:, g_js]
            d_val = active[t_slice][:, g_js] & np.isfinite(d_sub)
            with np.errstate(all="ignore"):
                c_dn_day[cid] = np.where(d_val.sum(axis=1) > 0, np.where(d_val, d_sub, 0.0).sum(axis=1) / np.maximum(d_val.sum(axis=1), 1), np.nan)

            u_sub = up_sig[t_slice][:, g_js]
            u_val = active[t_slice][:, g_js] & np.isfinite(u_sub)
            with np.errstate(all="ignore"):
                c_up_day[cid] = np.where(u_val.sum(axis=1) > 0, np.where(u_val, u_sub, 0.0).sum(axis=1) / np.maximum(u_val.sum(axis=1), 1), np.nan)

        # Assign cluster keys, causal pull/confirm, leave-one-out cluster + kNN breadth, and kNN momentum lead
        act_global_set = set(act_js.tolist())
        for cid, loc_js in clusters_local.items():
            ci = cluster_infos[cid]
            g_js = act_js[loc_js]

            # Incoming causal pull from leading driver clusters A -> cid
            in_eds = in_edges_by_c.get(cid, [])
            pull_series = np.full(n_days_blk, np.nan, dtype=np.float64)
            if in_eds:
                num_p = np.zeros(n_days_blk, dtype=np.float64)
                den_p = np.zeros(n_days_blk, dtype=np.float64)
                for src_c, w_e in in_eds:
                    sv = c_dn_day[src_c]
                    ok_s = np.isfinite(sv)
                    num_p += np.where(ok_s, sv * w_e, 0.0)
                    den_p += np.where(ok_s, w_e, 0.0)
                pull_series = np.where(den_p > 1e-9, num_p / np.maximum(den_p, 1e-9), np.nan)

            # Outgoing causal confirm from receiver/supplier clusters cid -> B
            out_eds = out_edges_by_c.get(cid, [])
            conf_series = np.full(n_days_blk, np.nan, dtype=np.float64)
            if out_eds:
                num_u = np.zeros(n_days_blk, dtype=np.float64)
                den_u = np.zeros(n_days_blk, dtype=np.float64)
                for dst_c, w_e in out_eds:
                    uv = c_up_day[dst_c]
                    ok_u = np.isfinite(uv)
                    num_u += np.where(ok_u, uv * w_e, 0.0)
                    den_u += np.where(ok_u, w_e, 0.0)
                conf_series = np.where(den_u > 1e-9, num_u / np.maximum(den_u, 1e-9), np.nan)

            # Leave-one-out cluster peer breadth
            p_act = active[t_slice][:, g_js]
            p_hlt = peer_healthy[t_slice][:, g_js]
            p_act_sum = p_act.sum(axis=1)
            p_hlt_sum = p_hlt.sum(axis=1)

            for pos_k, loc_i in enumerate(loc_js):
                gj = int(act_js[loc_i])
                eco_key_mat[t_slice, gj] = cid
                eco_lbl_mat[t_slice, gj] = ci["short_label"]
                cluster_cohesion_mat[t_slice, gj] = float(ci["cohesion"])

                a_loo = p_act_sum - p_act[:, pos_k].astype(np.int64)
                h_loo = p_hlt_sum - p_hlt[:, pos_k].astype(np.int64)
                c_br = np.where(a_loo > 0, h_loo / np.maximum(a_loo, 1), np.nan)
                cluster_raw_breadth[t_slice, gj] = c_br

                # k-NN affinity-weighted breadth & 20d momentum lead (leave-one-out guaranteed since diag=0)
                w_nbr = knn_prob[loc_i]  # (n_act,)
                nz_loc = np.flatnonzero(w_nbr > 1e-6)
                if len(nz_loc) > 0:
                    nbr_g = act_js[nz_loc]
                    wn = w_nbr[nz_loc][None, :]
                    nbr_act = active[t_slice][:, nbr_g].astype(np.float64)
                    nbr_hlt = peer_healthy[t_slice][:, nbr_g].astype(np.float64)
                    w_act = (nbr_act * wn).sum(axis=1)
                    k_br = np.where(w_act > 1e-6, (nbr_hlt * wn).sum(axis=1) / np.maximum(w_act, 1e-6), c_br)
                    peer_breadth[t_slice, gj] = np.where(
                        np.isfinite(c_br) & np.isfinite(k_br),
                        0.60 * c_br + 0.40 * k_br,
                        np.where(np.isfinite(c_br), c_br, k_br),
                    )

                    # k-NN 20d peer momentum spillover + k-NN fallback for pull/confirm when no inter-cluster edge fired
                    nbr_m20 = z_mom20[t_slice][:, nbr_g]
                    ok_m = np.isfinite(nbr_m20).astype(np.float64)
                    wm_den = (ok_m * wn).sum(axis=1)
                    knn_m = np.where(wm_den > 1e-6, (np.where(ok_m > 0, nbr_m20, 0.0) * wn).sum(axis=1) / np.maximum(wm_den, 1e-6), np.nan)
                    own_m = z_mom20[t_slice, gj]
                    knn_mom_lead[t_slice, gj] = np.where(
                        np.isfinite(knn_m) & np.isfinite(own_m),
                        knn_m - 0.30 * own_m,
                        knn_m,
                    )

                    nbr_up = up_sig[t_slice][:, nbr_g]
                    ok_up = np.isfinite(nbr_up).astype(np.float64)
                    wu_den = (ok_up * wn).sum(axis=1)
                    knn_up = np.where(wu_den > 1e-6, (np.where(ok_up > 0, nbr_up, 0.0) * wn).sum(axis=1) / np.maximum(wu_den, 1e-6), np.nan)
                    raw_up_conf[t_slice, gj] = np.where(
                        np.isfinite(conf_series) & np.isfinite(knn_up),
                        0.65 * conf_series + 0.35 * knn_up,
                        np.where(np.isfinite(conf_series), conf_series, knn_up),
                    )

                    nbr_dn = dn_sig[t_slice][:, nbr_g]
                    ok_dn = np.isfinite(nbr_dn).astype(np.float64)
                    wd_den = (ok_dn * wn).sum(axis=1)
                    knn_dn = np.where(wd_den > 1e-6, (np.where(ok_dn > 0, nbr_dn, 0.0) * wn).sum(axis=1) / np.maximum(wd_den, 1e-6), np.nan)
                    raw_cust_pull[t_slice, gj] = np.where(
                        np.isfinite(pull_series),
                        pull_series,
                        0.50 * knn_dn,
                    )
                else:
                    peer_breadth[t_slice, gj] = c_br
                    raw_cust_pull[t_slice, gj] = pull_series
                    raw_up_conf[t_slice, gj] = conf_series

        # Mid-anchor newly entering symbols (not active at t_anc, active on some t in (t_anc, t_next)):
        # Attach causally on their entry day using returns strictly <= entry_day against syms_act!
        mid_entrants = np.flatnonzero(active[t_slice].any(axis=0))
        for gj in mid_entrants.tolist():
            if gj in act_global_set:
                continue
            first_rel = int(np.flatnonzero(active[t_slice, gj])[0])
            t_ent = t_anc + first_rel
            rc_ent = ret_cal_pos[dates[t_ent]]
            r_sub = ret_full_arr[max(0, rc_ent + 1 - 60) : rc_ent + 1, :]
            r_new = r_sub[:, gj]
            best_cid = sorted(clusters_local.keys())[0]
            best_c = -1.0
            if np.isfinite(r_new).sum() >= 10:
                rn_c = r_new - np.nanmean(r_new)
                rn_n = float(np.linalg.norm(np.where(np.isfinite(rn_c), rn_c, 0.0)))
                if rn_n > 1e-8:
                    for cid_c, loc_js in clusters_local.items():
                        sub_c = r_sub[:, act_js[loc_js]]
                        fin_c = np.isfinite(sub_c)
                        c_cnt = fin_c.sum(axis=1)
                        c_mean = np.where(c_cnt > 0, np.where(fin_c, sub_c, 0.0).sum(axis=1) / np.maximum(c_cnt, 1), np.nan)
                        ok_b = np.isfinite(r_new) & np.isfinite(c_mean)
                        if ok_b.sum() >= 10:
                            cm_c = c_mean[ok_b] - c_mean[ok_b].mean()
                            denom = float(np.linalg.norm(rn_c[ok_b]) * np.linalg.norm(cm_c))
                            if denom > 1e-8:
                                corr_v = float(np.dot(rn_c[ok_b], cm_c) / denom)
                                if corr_v > best_c:
                                    best_c = corr_v
                                    best_cid = cid_c
            ci_b = cluster_infos[best_cid]
            eco_key_mat[t_ent:t_next, gj] = best_cid
            eco_lbl_mat[t_ent:t_next, gj] = ci_b["short_label"]
            def _safe_peer_row_mean(mat_slice: np.ndarray) -> np.ndarray:
                fin_m = np.isfinite(mat_slice)
                cnt_m = fin_m.sum(axis=1)
                sum_m = np.where(fin_m, mat_slice, 0.0).sum(axis=1)
                return np.divide(sum_m, cnt_m, out=np.full(mat_slice.shape[0], np.nan, dtype=np.float64), where=cnt_m > 0)

            g_peers = act_js[clusters_local[best_cid]]
            peer_breadth[t_ent:t_next, gj] = _safe_peer_row_mean(peer_breadth[t_ent:t_next][:, g_peers])
            raw_cust_pull[t_ent:t_next, gj] = _safe_peer_row_mean(raw_cust_pull[t_ent:t_next][:, g_peers])
            raw_up_conf[t_ent:t_next, gj] = _safe_peer_row_mean(raw_up_conf[t_ent:t_next][:, g_peers])
            cluster_cohesion_mat[t_ent:t_next, gj] = float(ci_b["cohesion"])

        # Save latest anchor snapshot as supply_chain_map-compatible dict
        if a_ord_idx == len(anchor_t_list) - 1:
            ecos_dict: dict[str, dict[str, Any]] = {}
            sym_to_eco: dict[str, str] = {}
            for cid in sorted(cluster_infos.keys()):
                ci = cluster_infos[cid]
                ecos_dict[cid] = {
                    "label": ci["label"],
                    "short_label": ci["short_label"],
                    "theme_zh": ci["theme_zh"],
                    "demand_focus": ci["demand_focus"],
                    "chain_tier": ci["chain_tier"],
                    "chain_slot": ci["chain_slot"],
                    "cohesion": ci["cohesion"],
                    "lifecycle": ci["lifecycle"],
                    "lifecycle_label": ci["lifecycle_label"],
                    "jaccard_prev": ci["jaccard_prev"],
                    "age_anchors": ci["age_anchors"],
                    "parent_cluster_id": ci["parent_cluster_id"],
                    "leaders": ci["leaders"],
                    "upstream": ci["upstream"],
                    "downstream": ci["downstream"],
                    "peers": ci["peers"],
                }
                for s in ci["peers"]:
                    sym_to_eco[s] = cid
            latest_dynamic_map = {
                "schema_version": SCHEMA_DYNAMIC_MAP_VERSION,
                "is_dynamic": True,
                "anchor_date": anc_iso,
                "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "ecosystems": ecos_dict,
                "symbol_to_ecosystem": dict(sorted(sym_to_eco.items())),
                "edges": edges_anc,
            }

    # 20-day change in dynamic peer breadth (strictly causal: d vs d-20!)
    breadth_delta_20d = np.zeros((T, N), dtype=np.float64)
    for t_i in range(T):
        if t_i >= 20:
            cur_b = peer_breadth[t_i]
            prv_b = peer_breadth[t_i - 20]
            ok_d = active[t_i] & np.isfinite(cur_b) & np.isfinite(prv_b)
            breadth_delta_20d[t_i] = np.where(ok_d, cur_b - prv_b, 0.0)

    z_cust_pull = _cs_z_matrix(raw_cust_pull, active, clip_val=3.5)
    z_up_conf = _cs_z_matrix(raw_up_conf, active, clip_val=3.5)
    z_knn_lead = _cs_z_matrix(knn_mom_lead, active, clip_val=3.5)
    z_b_delta = _cs_z_matrix(breadth_delta_20d, active, clip_val=3.5)
    z_cohesion = _cs_z_matrix(cluster_cohesion_mat, active, clip_val=3.0)

    # Composite Fundamental & Dynamic Supply-Chain Demand Score `z_demand_fund`
    comp_specs: list[tuple[np.ndarray, float]] = [
        (_cs_z_matrix(m_inv_tight, active, clip_val=3.0), 0.18),
        (_cs_z_matrix(m_gm_qoq, active, clip_val=3.0), 0.14),
        (_cs_z_matrix(m_rev_accel, active, clip_val=3.0), 0.14),
        (_cs_z_matrix(m_rev_yoy, active, clip_val=3.0), 0.09),
        (_cs_z_matrix(m_backlog, active, clip_val=3.0), 0.09),
        (z_cust_pull, 0.11),
        (z_up_conf, 0.11),
        (_cs_z_matrix(peer_breadth, active, clip_val=3.0), 0.08),
        (z_b_delta, 0.06),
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

    df["sc_ecosystem"] = [str(eco_key_mat[t, s] or "dyn_c001") for t, s in zip(ti, si)]
    df["sc_ecosystem_label"] = [str(eco_lbl_mat[t, s] or "动态自聚簇") for t, s in zip(ti, si)]
    df["sc_customer_capex_pull"] = z_cust_pull[ti, si].astype(np.float32)
    df["sc_upstream_confirm"] = z_up_conf[ti, si].astype(np.float32)
    df["sc_peer_breadth"] = peer_breadth[ti, si].astype(np.float32)
    df["dyn_knn_rel_mom_20d"] = np.where(np.isfinite(z_knn_lead[ti, si]), z_knn_lead[ti, si], 0.0).astype(np.float32)
    df["dyn_cluster_breadth_delta_20d"] = np.where(np.isfinite(z_b_delta[ti, si]), z_b_delta[ti, si], 0.0).astype(np.float32)
    df["dyn_cluster_cohesion"] = np.where(np.isfinite(z_cohesion[ti, si]), z_cohesion[ti, si], 0.0).astype(np.float32)
    df["z_demand_fund"] = z_demand_mat[ti, si].astype(np.float32)

    df = apply_dynamic_blowoff_and_cycle_stage(df)
    anchors_df = pd.DataFrame(anchor_rows)
    print(
        f"[dynamic_cluster_engine] Built {len(anchor_t_list)} PIT anchors ({len(anchors_df)} cluster-snapshots) "
        f"across {T} days x {N} syms in {time.time() - t0:.2f}s",
        flush=True,
    )
    return df, anchors_df, latest_dynamic_map


def apply_dynamic_blowoff_and_cycle_stage(df: pd.DataFrame) -> pd.DataFrame:
    """Apply strictly causal dynamic-cluster-conditioned blowoff gate & 5-stage demand cycle classification.

    Unlike static 50-stock industry buckets whose breadth stays diluted (~45%) during focused sub-theme
    rallies, tight dynamic clusters (e.g. 6-15 tightly correlated peers) accurately distinguish:
      - Healthy theme pullback: dynamic peer breadth >= 0.55 or strong causal lead-pull -> NOT vetoed!
      - True parabolic blowoff breakdown: prior 1Y surge `mom_252_21 > 0.75` (or `> 0.50` with severe
        cluster breadth collapse `< 0.35`), medium-term idiosyncratic momentum negative (`idio_mom_120d < 0`),
        and price broken down (`high_252_ratio < 0.76` or `z_rule_35 < 0.35`) without cluster consensus.
    """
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

    dynamic_cluster_healthy = (
        np.isfinite(breadth)
        & (breadth >= 0.55)
        & ((np.isfinite(up_conf) & (up_conf > 0.15)) | (np.isfinite(cust_pull) & (cust_pull > 0.25)) | (z_dem > 0.45))
    )

    parabolic_surge = (
        (np.isfinite(mom252) & (mom252 > 0.75))
        | (np.isfinite(mom252) & (mom252 > 0.50) & np.isfinite(breadth) & (breadth < 0.35))
    )

    is_blowoff = (
        parabolic_surge
        & np.isfinite(idio120)
        & (idio120 < 0.0)
        & (
            (np.isfinite(hi252) & (hi252 < 0.76))
            | (np.isfinite(z_rule) & (z_rule < 0.35))
        )
        & (~dynamic_cluster_healthy)
    )

    is_rev_risk = is_blowoff | (
        np.isfinite(mom252)
        & (mom252 > 0.45)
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
                & ((np.isfinite(inv_t) & (inv_t < -0.15)) | (np.isfinite(gm_qoq) & (gm_qoq < -0.02)))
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


# ---------------------------------------------------------------------------
# 6. Out-of-Pool Single-Ticker On-Demand Causal Attachment (`14,300+` tickers)
# ---------------------------------------------------------------------------


_ANCHORS_PARQUET_CACHE: dict[str, tuple[tuple[int, int], pd.DataFrame]] = {}


def _load_cached_anchors_df(anchors_p: Path) -> pd.DataFrame | None:
    try:
        resolved = str(anchors_p.resolve())
        st = anchors_p.stat()
        sig = (st.st_mtime_ns, st.st_size)
        hit = _ANCHORS_PARQUET_CACHE.get(resolved)
        if hit is not None and hit[0] == sig:
            return hit[1]
        adf = pd.read_parquet(anchors_p)
        if len(_ANCHORS_PARQUET_CACHE) >= 4:
            _ANCHORS_PARQUET_CACHE.clear()
        _ANCHORS_PARQUET_CACHE[resolved] = (sig, adf)
        return adf
    except Exception:
        return None


def attach_ticker_to_dynamic_cluster_on_date(
    symbol: str,
    ticker_close_series: pd.Series,
    eff_ts: pd.Timestamp,
    *,
    cache_dir: Path = LEGACY_SUPERCORE_CACHE,
    wide_close_path: Path = LEGACY_APEX_CACHE / "wide_close.parquet",
) -> tuple[str, dict[str, Any], list[tuple[str, float]]] | None:
    """Attach any US ticker (in-pool or out-of-pool) causally to the active dynamic cluster on `eff_ts`.

    Uses strictly `<= eff_ts` equal-weight market-stripped 60d/252d return correlation against pool peers.
    """
    sym = _norm_sym(symbol)
    eff_iso = pd.Timestamp(eff_ts).strftime("%Y-%m-%d")
    anchors_p = Path(cache_dir).expanduser() / DYNAMIC_ANCHORS_FILENAME
    if not anchors_p.is_file():
        alt_p = DEFAULT_US_HUB_ROOT / "gold" / "us_supercore" / DYNAMIC_ANCHORS_FILENAME
        if alt_p.is_file():
            anchors_p = alt_p
    if not anchors_p.is_file():
        return None

    adf = _load_cached_anchors_df(anchors_p)
    if adf is None or adf.empty or "anchor_date" not in adf.columns:
        return None

    avail_ancs = sorted(adf["anchor_date"].astype(str).unique())
    prior_ancs = [d for d in avail_ancs if d <= eff_iso]
    if not prior_ancs:
        # Strict zero-lookahead fail-closed: never fall back to a future anchor > eff_iso
        return None
    picked_anc = prior_ancs[-1]
    sub_a = adf[adf["anchor_date"] == picked_anc]
    if sub_a.empty:
        return None

    clusters_meta: dict[str, dict[str, Any]] = {}
    sym_to_cid: dict[str, str] = {}
    for row in sub_a.itertuples(index=False):
        cid = str(row.cluster_id)
        peers = json.loads(row.peers_json) if row.peers_json else []
        dn = json.loads(row.downstream_json) if row.downstream_json else []
        up = json.loads(row.upstream_json) if row.upstream_json else []
        leaders = json.loads(row.leaders_json) if row.leaders_json else []
        clusters_meta[cid] = {
            "cluster_id": cid,
            "anchor_date": picked_anc,
            "label": str(row.label),
            "short_label": str(row.short_label),
            "demand_focus": str(row.demand_focus),
            "chain_tier": int(row.chain_tier),
            "cohesion": float(row.cohesion),
            "lifecycle": str(row.lifecycle),
            "lifecycle_label": str(row.lifecycle_label),
            "jaccard_prev": float(row.jaccard_prev),
            "age_anchors": int(row.age_anchors),
            "leaders": leaders,
            "peers": peers,
            "downstream": dn,
            "upstream": up,
        }
        for p in peers:
            sym_to_cid[_norm_sym(p)] = cid

    # Fast path if symbol is already an active pool member at picked_anc
    if sym in sym_to_cid:
        cid = sym_to_cid[sym]
        return cid, clusters_meta[cid], []

    # Out-of-pool causal correlation attachment strictly <= eff_ts
    if not wide_close_path.is_file() or ticker_close_series.empty:
        first_cid = sorted(clusters_meta.keys())[0]
        return first_cid, clusters_meta[first_cid], []

    pool_syms = sorted(sym_to_cid.keys())
    wc = pd.read_parquet(wide_close_path)
    wc.index = pd.to_datetime(wc.index).normalize()
    wc = wc[wc.index <= pd.Timestamp(eff_ts).normalize()].sort_index()
    avail_pool = [s for s in pool_syms if s in wc.columns]
    if not avail_pool:
        first_cid = sorted(clusters_meta.keys())[0]
        return first_cid, clusters_meta[first_cid], []

    tc = ticker_close_series.copy()
    tc.index = pd.to_datetime(tc.index).normalize()
    tc = tc[tc.index <= pd.Timestamp(eff_ts).normalize()].sort_index()

    comb_c = wc[avail_pool].tail(260).copy()
    comb_c[sym] = tc.reindex(comb_c.index)
    rets = comb_c.pct_change(fill_method=None).clip(-0.35, 0.35)
    pool_r = rets[avail_pool].to_numpy(dtype=np.float64)
    fin_pool = np.isfinite(pool_r)
    cnt_pool = fin_pool.sum(axis=1, keepdims=True)
    sum_pool = np.where(fin_pool, pool_r, 0.0).sum(axis=1, keepdims=True)
    eqw = np.divide(sum_pool, cnt_pool, out=np.full_like(sum_pool, np.nan), where=cnt_pool > 0)
    res_pool = pool_r - eqw
    res_sym = rets[sym].to_numpy(dtype=np.float64) - eqw.squeeze(-1)

    def _corr_vec(win: int) -> np.ndarray:
        rp = res_pool[-win:]
        rs = res_sym[-win:]
        out_c = np.zeros(len(avail_pool), dtype=np.float64)
        ok_s = np.isfinite(rs)
        if ok_s.sum() < 12:
            return out_c
        for j in range(len(avail_pool)):
            ok = ok_s & np.isfinite(rp[:, j])
            if ok.sum() < 12:
                continue
            a = rs[ok] - rs[ok].mean()
            b = rp[ok, j] - rp[ok, j].mean()
            den = float(np.linalg.norm(a) * np.linalg.norm(b))
            if den > 1e-8:
                out_c[j] = max(0.0, float(np.dot(a, b) / den))
        return out_c

    sim_vec = 0.55 * _corr_vec(60) + 0.45 * _corr_vec(252)
    top_js = np.argsort(-sim_vec, kind="mergesort")[:10]
    nearest_peers = [(avail_pool[int(j)], round(float(sim_vec[int(j)]), 3)) for j in top_js if sim_vec[int(j)] > 0.01]

    c_votes: Counter[str] = Counter()
    for p_sym, w_sim in nearest_peers:
        c_votes[sym_to_cid[p_sym]] += w_sim
    best_cid = c_votes.most_common(1)[0][0] if c_votes else sorted(clusters_meta.keys())[0]
    meta_out = dict(clusters_meta[best_cid])
    # Put nearest correlated dynamic peers first so out-of-pool peer display shows exact closest comps!
    near_syms = [p for p, _ in nearest_peers if sym_to_cid.get(p) == best_cid]
    meta_out["peers"] = list(dict.fromkeys([*near_syms, *meta_out["peers"]]))
    return best_cid, meta_out, nearest_peers


def align_incremental_dynamic_anchors_and_signals(
    *,
    dyn_sub: pd.DataFrame,
    dyn_anchors_new: pd.DataFrame,
    anchors_old: pd.DataFrame | None,
    min_target_iso: str,
    min_publish_anchor_iso: str = "2018-01-01",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Preserve frozen historical anchors (`< min_target_iso`) and align new cluster IDs via Jaccard continuity."""
    sub_out = dyn_sub.copy()
    has_old = anchors_old is not None and not anchors_old.empty and "anchor_date" in anchors_old.columns
    if not has_old:
        anc_final = dyn_anchors_new[dyn_anchors_new["anchor_date"].astype(str) >= min_publish_anchor_iso].reset_index(
            drop=True
        )
    else:
        assert anchors_old is not None
        old_df = anchors_old.copy()
        old_df["anchor_date"] = old_df["anchor_date"].astype(str).str.slice(0, 10)
        keep_old = old_df[old_df["anchor_date"] < min_target_iso].copy()
        cand_new = dyn_anchors_new[dyn_anchors_new["anchor_date"].astype(str).str.slice(0, 10) >= min_target_iso].copy()
        if keep_old.empty:
            anc_final = dyn_anchors_new[
                dyn_anchors_new["anchor_date"].astype(str) >= min_publish_anchor_iso
            ].reset_index(drop=True)
        elif cand_new.empty:
            anc_final = keep_old[keep_old["anchor_date"] >= min_publish_anchor_iso].reset_index(drop=True)
        else:
            max_num = 0
            for cid_s in keep_old["cluster_id"].astype(str):
                m = re.search(r"(\d+)$", cid_s)
                if m:
                    max_num = max(max_num, int(m.group(1)))
            next_num = max_num + 1

            last_frozen_d = str(keep_old["anchor_date"].max())
            last_frozen_rows = keep_old[keep_old["anchor_date"] == last_frozen_d]
            prev_sets: dict[str, set[str]] = {}
            prev_ages: dict[str, int] = {}
            for r in last_frozen_rows.itertuples(index=False):
                ocid = str(r.cluster_id)
                plist = json.loads(r.peers_json) if getattr(r, "peers_json", "") else []
                prev_sets[ocid] = {str(s).strip().upper() for s in plist if str(s).strip()}
                prev_ages[ocid] = int(getattr(r, "age_anchors", 1) or 1)

            aligned_chunks: list[pd.DataFrame] = []
            cand_new["anchor_date"] = cand_new["anchor_date"].astype(str).str.slice(0, 10)
            for _anc_d, grp in cand_new.groupby("anchor_date", sort=True):
                grp_c = grp.copy().reset_index(drop=True)
                cur_sets: dict[int, set[str]] = {}
                for idx_r, r in enumerate(grp_c.itertuples(index=False)):
                    plist = json.loads(r.peers_json) if getattr(r, "peers_json", "") else []
                    cur_sets[idx_r] = {str(s).strip().upper() for s in plist if str(s).strip()}

                pairs: list[tuple[float, int, str]] = []
                for idx_r, cset in cur_sets.items():
                    if not cset:
                        continue
                    for pcid, pset in prev_sets.items():
                        inter = len(cset & pset)
                        if inter == 0:
                            continue
                        jacc = inter / float(len(cset | pset))
                        if jacc >= JACCARD_MATCH_THR:
                            pairs.append((jacc, idx_r, pcid))
                pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
                used_idx: set[int] = set()
                used_pcid: set[str] = set()
                idx_to_new_cid: dict[int, tuple[str, float, str, int]] = {}
                for jacc, idx_r, pcid in pairs:
                    if idx_r in used_idx or pcid in used_pcid:
                        continue
                    used_idx.add(idx_r)
                    used_pcid.add(pcid)
                    lc = "stable" if jacc >= 0.62 else "recombined"
                    idx_to_new_cid[idx_r] = (pcid, round(jacc, 4), lc, prev_ages.get(pcid, 1) + 1)

                old_to_new_cid: dict[str, str] = {}
                new_prev_sets: dict[str, set[str]] = {}
                new_prev_ages: dict[str, int] = {}
                for idx_r in range(len(grp_c)):
                    orig_cid = str(grp_c.at[idx_r, "cluster_id"])
                    cset = cur_sets[idx_r]
                    if idx_r in idx_to_new_cid:
                        ncid, jv, lc, age_v = idx_to_new_cid[idx_r]
                        parent_id = ""
                    else:
                        ncid = f"dyn_c{next_num:03d}"
                        next_num += 1
                        best_ov = 0.0
                        best_parent = ""
                        for pcid, pset in prev_sets.items():
                            if cset:
                                ov_r = len(cset & pset) / float(len(cset))
                                if ov_r > best_ov:
                                    best_ov = ov_r
                                    best_parent = pcid
                        lc = "split_emerged" if best_ov >= 0.50 else "newly_born"
                        jv = 0.0
                        age_v = 1
                        parent_id = best_parent if lc == "split_emerged" else ""
                    old_to_new_cid[orig_cid] = ncid
                    new_prev_sets[ncid] = cset
                    new_prev_ages[ncid] = age_v
                    grp_c.at[idx_r, "cluster_id"] = ncid
                    old_lbl = str(grp_c.at[idx_r, "label"])
                    num_m = re.search(r"(\d+)$", ncid)
                    if num_m:
                        grp_c.at[idx_r, "label"] = re.sub(r"#\d+", f"#{int(num_m.group(1)):03d}", old_lbl, count=1)
                    grp_c.at[idx_r, "jaccard_prev"] = jv
                    grp_c.at[idx_r, "lifecycle"] = lc
                    grp_c.at[idx_r, "lifecycle_label"] = LIFECYCLE_LABELS.get(lc, lc)
                    grp_c.at[idx_r, "age_anchors"] = age_v
                    grp_c.at[idx_r, "parent_cluster_id"] = parent_id

                raw_ej = str(grp_c.at[0, "edges_json"]) if len(grp_c) > 0 and "edges_json" in grp_c.columns else "[]"
                try:
                    ed_list = json.loads(raw_ej) if raw_ej else []
                except Exception:
                    ed_list = []
                remapped_edges = []
                for ed in ed_list:
                    sk = old_to_new_cid.get(str(ed.get("source") or ""), str(ed.get("source") or ""))
                    tk = old_to_new_cid.get(str(ed.get("target") or ""), str(ed.get("target") or ""))
                    if sk and tk and sk != tk:
                        remapped_edges.append({**ed, "source": sk, "target": tk})
                grp_c["edges_json"] = json.dumps(remapped_edges, ensure_ascii=False)

                prev_sets = new_prev_sets
                prev_ages = new_prev_ages
                aligned_chunks.append(grp_c)

            keep_pub = keep_old[keep_old["anchor_date"] >= min_publish_anchor_iso]
            anc_final = pd.concat([keep_pub, *aligned_chunks], ignore_index=True)

    latest_map_out: dict[str, Any] = {
        "schema_version": SCHEMA_DYNAMIC_MAP_VERSION,
        "is_dynamic": True,
        "anchor_date": None,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ecosystems": {},
        "symbol_to_ecosystem": {},
        "edges": [],
    }
    if not anc_final.empty:
        anc_final = anc_final.sort_values(["anchor_date", "chain_tier", "chain_slot", "cluster_id"]).reset_index(
            drop=True
        )
        anc_lookup: dict[str, tuple[dict[str, tuple[str, str]], tuple[str, str]]] = {}
        anc_dates_sorted = sorted(anc_final["anchor_date"].astype(str).unique())
        for ad, grp in anc_final.groupby("anchor_date", sort=True):
            sym_map_a: dict[str, tuple[str, str]] = {}
            first_pair: tuple[str, str] = ("", "")
            for r in grp.itertuples(index=False):
                cid_a = str(r.cluster_id)
                slbl_a = str(r.short_label)
                if not first_pair[0]:
                    first_pair = (cid_a, slbl_a)
                for ps in json.loads(r.peers_json) if getattr(r, "peers_json", "") else []:
                    s_u = str(ps).strip().upper()
                    if s_u:
                        sym_map_a[s_u] = (cid_a, slbl_a)
            anc_lookup[str(ad)] = (sym_map_a, first_pair)

        if not sub_out.empty:
            d_isos = pd.to_datetime(sub_out["date"]).dt.strftime("%Y-%m-%d").tolist()
            syms_l = sub_out["symbol"].astype(str).str.strip().str.upper().tolist()
            new_ecos: list[str] = []
            new_lbls: list[str] = []
            cur_ecos = sub_out["sc_ecosystem"].astype(str).tolist() if "sc_ecosystem" in sub_out.columns else [""] * len(sub_out)
            cur_lbls = (
                sub_out["sc_ecosystem_label"].astype(str).tolist()
                if "sc_ecosystem_label" in sub_out.columns
                else [""] * len(sub_out)
            )
            for idx_i, (d_iso, sym_u) in enumerate(zip(d_isos, syms_l)):
                priors = [a for a in anc_dates_sorted if a <= d_iso]
                if not priors:
                    new_ecos.append(cur_ecos[idx_i])
                    new_lbls.append(cur_lbls[idx_i])
                    continue
                smap, fb_pair = anc_lookup[priors[-1]]
                hit_pair = smap.get(sym_u)
                if hit_pair is not None:
                    new_ecos.append(hit_pair[0])
                    new_lbls.append(hit_pair[1])
                elif cur_ecos[idx_i] in {v[0] for v in smap.values()}:
                    new_ecos.append(cur_ecos[idx_i])
                    new_lbls.append(cur_lbls[idx_i])
                else:
                    new_ecos.append(fb_pair[0])
                    new_lbls.append(fb_pair[1])
            sub_out["sc_ecosystem"] = new_ecos
            sub_out["sc_ecosystem_label"] = new_lbls

        last_ad = anc_dates_sorted[-1]
        last_grp = anc_final[anc_final["anchor_date"] == last_ad]
        ecos_d: dict[str, dict[str, Any]] = {}
        s2e: dict[str, str] = {}
        edges_last: list[dict[str, Any]] = []
        parsed_e = False
        for r in last_grp.itertuples(index=False):
            cid_l = str(r.cluster_id)
            peers_l = json.loads(r.peers_json) if getattr(r, "peers_json", "") else []
            if not parsed_e and getattr(r, "edges_json", ""):
                try:
                    edges_last = json.loads(r.edges_json)
                except Exception:
                    edges_last = []
                parsed_e = True
            ecos_d[cid_l] = {
                "label": str(r.label),
                "short_label": str(r.short_label),
                "theme_zh": str(getattr(r, "theme_zh", "") or ""),
                "demand_focus": str(r.demand_focus),
                "chain_tier": int(r.chain_tier),
                "chain_slot": int(r.chain_slot),
                "cohesion": float(r.cohesion),
                "lifecycle": str(r.lifecycle),
                "lifecycle_label": str(r.lifecycle_label),
                "jaccard_prev": float(r.jaccard_prev),
                "age_anchors": int(r.age_anchors),
                "parent_cluster_id": str(getattr(r, "parent_cluster_id", "") or "") or None,
                "leaders": json.loads(r.leaders_json) if getattr(r, "leaders_json", "") else [],
                "upstream": json.loads(r.upstream_json) if getattr(r, "upstream_json", "") else [],
                "downstream": json.loads(r.downstream_json) if getattr(r, "downstream_json", "") else [],
                "peers": peers_l,
            }
            for ps in peers_l:
                s2e[str(ps).strip().upper()] = cid_l
        latest_map_out = {
            "schema_version": SCHEMA_DYNAMIC_MAP_VERSION,
            "is_dynamic": True,
            "anchor_date": last_ad,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ecosystems": ecos_d,
            "symbol_to_ecosystem": dict(sorted(s2e.items())),
            "edges": edges_last,
        }

    return sub_out, anc_final, latest_map_out


def publish_dynamic_artifacts(
    *,
    anchors_df: pd.DataFrame,
    dynamic_map: dict[str, Any],
    dynamic_signals_df: pd.DataFrame | None = None,
    cache_dir: Path = LEGACY_SUPERCORE_CACHE,
    hub_root: Path | None = DEFAULT_US_HUB_ROOT,
) -> None:
    """Atomically write dynamic cluster artifacts to `cache_dir`, `hub_root/gold/us_supercore/`, and `views/`."""
    cache_dir = Path(cache_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)

    def _atomic_parquet(df_obj: pd.DataFrame, path: Path) -> None:
        target = path.resolve() if path.is_symlink() else path
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
        try:
            df_obj.to_parquet(tmp, index=False)
            os.replace(tmp, target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def _atomic_json(obj: dict[str, Any], path: Path) -> None:
        target = path.resolve() if path.is_symlink() else path
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
        try:
            tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    items: list[tuple[str, Any]] = [
        (DYNAMIC_ANCHORS_FILENAME, anchors_df),
        (DYNAMIC_MAP_FILENAME, dynamic_map),
    ]
    if dynamic_signals_df is not None:
        items.append((DYNAMIC_SIGNALS_FILENAME, dynamic_signals_df))

    for fname, obj in items:
        if isinstance(obj, pd.DataFrame):
            _atomic_parquet(obj, cache_dir / fname)
        else:
            _atomic_json(obj, cache_dir / fname)

        if hub_root is not None:
            hub_p = Path(hub_root).expanduser()
            rel_gold = SUPERCORE_FILE_MAP.get(fname, f"gold/us_supercore/{fname}")
            gold_dst = hub_p / rel_gold
            if isinstance(obj, pd.DataFrame):
                _atomic_parquet(obj, gold_dst)
            else:
                _atomic_json(obj, gold_dst)

            vdir = hub_p / "views" / "us_supercore_cache"
            vdir.mkdir(parents=True, exist_ok=True)
            link = vdir / fname
            rel_link = os.path.relpath(gold_dst, vdir)
            if link.is_symlink():
                if os.readlink(link) != rel_link:
                    link.unlink()
                    os.symlink(rel_link, link)
            elif link.exists():
                link.unlink()
                os.symlink(rel_link, link)
            else:
                os.symlink(rel_link, link)
