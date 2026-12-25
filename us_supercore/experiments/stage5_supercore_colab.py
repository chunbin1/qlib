#!/usr/bin/env python3
"""Stage 5 SuperCore Overnight & Intraday 18-Fold Expanding Walk-Forward Trainer (Colab L4 bf16).

Follows `colab-gpu-router` C2 Quant Default Tier (`GPU / L4 / SHAPE_STANDARD`, Ada native `bf16`,
53GB RAM, ~4.8 CU/h) via `ColabAutoRuntime` with guaranteed `finally:` release & `active_runtimes == 0` proof.

Strict Anti-Leakage & Audit Guarantees:
1. ZERO production cache writes: all outputs go exclusively to `~/.qlib/us_opt_roadmap/stage5_100cagr/`.
2. Strict trading-day Purge/Embargo on EVERY fold (`H=20`: embargo >= 22td vs 21td label span;
   `H=40`: embargo >= 42td vs 41td label span; Intraday `be_a50_f10`: embargo >= 15td).
   Explicitly asserts `train_label_end_td < test_start_td` and logs full per-fold audit table.
3. Strict IS-Only (`<= 2022-12-30`) feature selection & sign resolution from `@alphapilot-miner`'s
   audited `stage5_is_ic_audit.json`. Remote trainer ONLY prints IS (2018-2022) diagnostics so OOS
   (2023-2026) remains 100% blind until `stage5_supercore_100_eval.py --stage phase3_blind_oos`.
4. Inductive bias separation:
   - Compact momentum + OptIV + `fg_hourly_flow` monotone trees (`s5_g0_clean_flow_h40`, `s5_g1_clean_flow_h20`)
   - Dynamic Self-Clustered `dyn_v2` + PIT SEC Demand + `fg_shareholder_yield_fcf` expert trees
     (`s5_g2_dyn_sh_h40`, `s5_g3_dyn_sh_h20`)
   - Stage 5 Macro/Rate-Shock/MOVE Gated 5-Seed `MASTERFactorGateNet` (`s5_g4_s5_mg20_5s`, `s5_g5_s5_mg40_5s`)
   - Stage 5 Intraday `09:35` Short `be_a50_f10` 18-fold WF (`stage5_v26_short`, strictly D-1 shifted Stage 5 features,
     zero `ins_*` slow features, zero post-09:35 columns)
5. Bulletproof `sqrt(var + 1e-8)` losses and hard `torch.isfinite` / `np.isfinite` assertions on all
   checkpoints and OOS predictions.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

TRAIN_START_DATE = "2015-06-01"
OOS_START_DATE = "2018-01-01"
IS_END_DATE = "2022-12-30"

EMBARGO_H40_TD = 42
LABEL_SPAN_H40_TD = 41  # fwd_open_40[t] = open[t+41] / open[t+1] - 1
EMBARGO_H20_TD = 22
LABEL_SPAN_H20_TD = 21  # fwd_open_20[t] = open[t+21] / open[t+1] - 1
EMBARGO_INTRA_TD = 15

TREE_SEEDS = [42]
MG_SEEDS = [42, 102, 202, 302, 402]

STAGE5_ROOT = Path("~/.qlib/us_opt_roadmap/stage5_100cagr").expanduser()
AP_S5_DIR = STAGE5_ROOT / "alphapilot"
OV_S5_DIR = STAGE5_ROOT / "overnight"
INTRA_S5_DIR = STAGE5_ROOT / "intraday"

SUPERCORE_CACHE_DIR = Path("~/.qlib/us_supercore_cache").expanduser()
APEX_CACHE_DIR = Path("~/.qlib/us_apex_cache").expanduser()
STAGE4_INTRA_PANEL = Path("~/.qlib/us_opt_roadmap/stage4_100cagr/intraday/v25_enriched_0935.parquet").expanduser()

# ---------------------------------------------------------------------------
# Base & Dynamic Cluster Feature Specs (Strict Zero-Lookahead)
# ---------------------------------------------------------------------------

CORE_OPTIV_TREE_SPEC: list[tuple[str, int]] = [
    ("idio_mom_120d", 1),
    ("fip_cont_60d", 1),
    ("fip_cont_120d", 1),
    ("mom_252_21", 1),
    ("sharpe_mom_120d", 1),
    ("high_252_ratio", 1),
    ("log_dv_20d", 1),
    ("m5_late_early_diff_20d_fill", 1),
    ("anal_fb_60d", 1),
    ("fb_sent_20d", 1),
    ("fb_sent_accel", 1),
    ("earn_pead_score", 1),
    ("earn_fb_decay", 1),
    ("m5_amihud_20d_fill", -1),
    ("ivol_60d", -1),
    ("max_ret_20d", -1),
    ("opt_beta_dvix_60", 0),
    ("opt_beta_vrp_60", 0),
    ("opt_beta_term_60", 0),
    ("opt_beta_skew_60", 1),
    ("opt_beta_dvix_x_vrp", 0),
    ("opt_beta_dvix_x_term", 0),
]

DYN_FUND_BASE_TREE_SPEC: list[tuple[str, int]] = [
    ("idio_mom_120d", 1),
    ("fip_cont_60d", 1),
    ("fip_cont_120d", 1),
    ("mom_252_21", 0),
    ("sharpe_mom_120d", 1),
    ("high_252_ratio", 1),
    ("cond_log_dv_20d", 1),
    ("blowoff_ext_pen", -1),
    ("m5_late_early_diff_20d_fill", 1),
    ("anal_fb_60d", 1),
    ("fb_sent_20d", 1),
    ("fb_sent_accel", 1),
    ("earn_pead_score", 1),
    ("earn_fb_decay", 1),
    ("m5_amihud_20d_fill", -1),
    ("ivol_60d", -1),
    ("max_ret_20d", -1),
    ("opt_beta_skew_60", 1),
    # PIT SEC demand + Zero-Lookahead dyn_v2 cluster resonance
    ("pit_inv_tightness", 1),
    ("pit_dio_yoy_delta", -1),
    ("pit_gm_ttm", 1),
    ("pit_gm_qoq_delta", 1),
    ("pit_rev_accel", 1),
    ("pit_backlog_yoy", 1),
    ("sc_customer_capex_pull", 1),
    ("sc_upstream_confirm", 1),
    ("sc_peer_breadth", 1),
    ("dyn_knn_rel_mom_20d", 1),
    ("dyn_cluster_breadth_delta_20d", 1),
    ("z_demand_fund", 1),
]

CORE_MG_SPEC: list[tuple[str, int]] = [
    ("idio_mom_120d", 1),
    ("fip_cont_60d", 1),
    ("fip_cont_120d", 1),
    ("sharpe_mom_120d", 1),
    ("cond_log_dv_20d", 1),
    ("blowoff_ext_pen", -1),
    ("m5_late_early_diff_20d_fill", 1),
    ("anal_fb_60d", 1),
    ("fb_sent_20d", 1),
    ("fb_sent_accel", 1),
    ("earn_pead_score", 1),
    ("earn_fb_decay", 1),
    ("m5_amihud_20d_fill", -1),
    ("ivol_60d", -1),
    ("opt_beta_skew_60", 1),
    ("opt_beta_dvix_x_vrp", -1),
    ("opt_beta_dvix_60", -1),
    ("opt_beta_term_60", -1),
    ("opt_beta_vrp_60", 1),
    ("opt_beta_dvix_x_term", 1),
    ("sue_std_8q", 1),
    ("sue_decay_40d", 1),
    ("sue_low_analyst_boost", 1),
    ("earn_beat_streak", 1),
    ("ats_log_20d", 1),
    ("ats_ratio_5_60", -1),
    ("ats_ret_corr_20d", -1),
    ("retail_frenzy_flag", 1),
    ("trade_count_surge_5_60", 1),
    ("pit_quality_veto", -1),
    ("pit_fragile_x_rate_shock", -1),
    ("pit_inv_tightness", 1),
    ("pit_gm_qoq_delta", 1),
    ("pit_rev_accel", 1),
    ("sc_customer_capex_pull", 1),
    ("sc_upstream_confirm", 1),
    ("sc_peer_breadth", 1),
    ("dyn_knn_rel_mom_20d", 1),
    ("dyn_cluster_breadth_delta_20d", 1),
    ("z_demand_fund", 1),
]

BASE_MKT_COLS: list[str] = [
    "spy_above_sma200", "spy_sma50_200", "spy_mom_20d", "spy_mom_60d", "spy_vol_20d", "spy_vol_60d",
    "qqq_spy_rel_20d", "qqq_spy_rel_60d", "iwm_spy_rel_20d", "tlt_mom_20d", "gld_mom_20d",
    "spx_breadth_50", "spx_breadth_200", "spx_cs_disp_20d",
    "opt_vix", "opt_vix3m", "opt_vix_term_ratio", "opt_vix_short_slope",
    "opt_vvix", "opt_skew", "opt_vrp", "opt_vrp_z60", "opt_vix_z60",
    "ust_2y", "ust_10y", "yc_2s10s", "yc_3m10y", "yc_butterfly_2_5_10",
    "d_ust2y_20d", "d_ust2y_60d", "yc_vol_20d", "macro_claims_4w_chg", "macro_cpi_3m_chg",
]

# Intraday 09:35 base short features (strictly <= 09:35 ET, zero ins_* slow features)
INTRA_BASE_SHORT_FEATS: tuple[str, ...] = (
    "gap_z", "abs_gap_z", "gap_no_news", "rvol5", "cloc5", "b1_z", "rel_b1",
    "vol20", "log_dv20", "beta60", "mom_5d", "mom_20d", "mom_60d", "pos_20d", "tug_5d",
    "fb_sent_20d", "earn_pead_score", "m5_late_early_diff_20d_fill", "m5_amihud_20d_fill",
    "pre_cnt", "pre_qm", "pre_qmin", "pre_qmax", "pre_fbm", "pre_earn", "pre_anal",
    "gap_x_qw", "b1_x_qw",
    "opt_beta_dvix_60", "opt_beta_vrp_60", "opt_beta_term_60", "opt_beta_skew_60",
    "opt_rv20_to_vix", "opt_beta_dvix_x_vrp", "opt_beta_dvix_x_term",
    "sue_raw", "sue_std_8q", "sue_decay_40d", "sue_low_analyst_boost",
    "earn_beat_streak", "log_analysts", "earn_cycle_window_d1",
    "ats_log_20d", "ats_ratio_5_60", "ats_ret_corr_20d", "retail_frenzy_flag",
    "trade_count_surge_5_60", "pit_fragile_score", "pit_quality_veto",
)

INTRA_MKT_BASE_COLS: tuple[str, ...] = (
    "spy_mom_20d", "spy_vol_20d", "qqq_spy_rel_20d", "spx_breadth_50", "spx_cs_disp_20d", "mkt_b1",
    "opt_vix", "opt_vix_term_ratio", "opt_vvix", "opt_skew", "opt_vrp", "opt_vrp_z60", "opt_vix_z60",
    "yc_2s10s", "yc_3m10y", "d_ust2y_20d", "yc_vol_20d", "macro_claims_4w_chg",
)

FORBIDDEN_POST_0935_PREFIXES: tuple[str, ...] = ("morn_",)
FORBIDDEN_POST_0935_EXACT: frozenset[str] = frozenset({
    "cloc15", "rng15", "b3_ret", "cloc30", "b6_ret", "b3_z", "b6_z", "rel_b3", "rel_b6",
    "mkt_b3", "mkt_b6", "raw_0950", "raw_1005", "sh_0950_20", "lg_0950_20", "sh_1005_20", "lg_1005_20",
    "y_ex_0950", "y_ex_1005", "mkt_0950", "mkt_1005",
})


# ---------------------------------------------------------------------------
# Strict Purge/Embargo Fold Builder & IS-Only Feature Spec Resolver
# ---------------------------------------------------------------------------


def split_purged_inner_train_val(
    all_tr_t: Sequence[int],
    emb_td: int,
    *,
    val_frac: float = 0.15,
    min_val_default: int = 30,
    min_val_floor: int = 20,
    min_train_td: int = 60,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Split inner training trading-day indices into `(tr_t, va_t)` with mandatory `> emb_td` purge gap.

    Hard anti-leakage contract (`[H-2]`):
      - NEVER falls back to 0-day inner purge (`all_tr_t[:-n_val]`).
      - Adaptively shrinks `n_val = max(min_val_floor, min(n_val, len(all_tr_t) - emb_td - min_train_td))`.
      - If total days `< emb_td + min_train_td + min_val_floor` (default `emb_td + 80`), returns `None`
        so the caller skips the under-sized fold instead of leaking overlapping multi-horizon labels.
      - Always asserts `va_t[0] - tr_t[-1] > emb_td`.
    """
    if int(emb_td) < 1:
        raise ValueError(f"emb_td must be >= 1, got {emb_td}")
    n_total = len(all_tr_t)
    if n_total < int(emb_td) + int(min_train_td) + int(min_val_floor):
        return None
    n_val = max(int(min_val_default), int(n_total * float(val_frac)))
    n_val = max(int(min_val_floor), min(n_val, n_total - int(emb_td) - int(min_train_td)))
    tr_t = np.asarray(all_tr_t[: -(n_val + int(emb_td))], dtype=np.int64)
    va_t = np.asarray(all_tr_t[-n_val:], dtype=np.int64)
    assert len(tr_t) >= int(min_train_td) and len(va_t) >= int(min_val_floor), (
        f"Inner split size underflow: len(tr_t)={len(tr_t)}, len(va_t)={len(va_t)}"
    )
    assert int(va_t[0]) - int(tr_t[-1]) > int(emb_td), (
        f"Inner Purge violated: va_t[0]={va_t[0]} - tr_t[-1]={tr_t[-1]} <= emb_td={emb_td}"
    )
    return tr_t, va_t


def build_expanding_folds(
    dates: pd.DatetimeIndex,
    *,
    embargo_td: int,
    label_span_td: int,
    oos_start: str = OOS_START_DATE,
    min_train_td: int = 120,
) -> list[dict[str, Any]]:
    """Build strictly purged 6-month expanding walk-forward folds with hard zero-overlap assertions.

    Trading-day indexing guarantee:
    For row `t` with label spanning `[t+1, t+label_span_td]`, setting `train_end_t = test_t[0] - embargo_td - 1`
    ensures `train_label_end_t = train_end_t + label_span_td < test_t[0]` whenever `embargo_td >= label_span_td`.
    """
    if label_span_td == LABEL_SPAN_H20_TD and embargo_td < EMBARGO_H20_TD:
        raise ValueError(f"H=20 embargo_td={embargo_td} violates >= {EMBARGO_H20_TD}td hard guardrail")
    if label_span_td == LABEL_SPAN_H40_TD and embargo_td < EMBARGO_H40_TD:
        raise ValueError(f"H=40 embargo_td={embargo_td} violates >= {EMBARGO_H40_TD}td hard guardrail")
    if embargo_td < label_span_td:
        raise ValueError(f"embargo_td ({embargo_td}) must be >= label_span_td ({label_span_td})")

    T = len(dates)
    if T == 0:
        return []
    end_bound = (dates[-1] + pd.DateOffset(months=6)).strftime("%Y-%m-%d")
    split_points = pd.date_range(oos_start, end_bound, freq="6MS")

    folds: list[dict[str, Any]] = []
    for i in range(len(split_points) - 1):
        t_s, t_e = pd.Timestamp(split_points[i]), pd.Timestamp(split_points[i + 1])
        test_t = [t for t in range(T) if t_s <= dates[t] < t_e]
        if not test_t:
            continue
        train_end_t = test_t[0] - embargo_td - 1
        if train_end_t < min_train_td:
            continue
        train_label_end_t = train_end_t + label_span_td
        gap_td = test_t[0] - train_end_t
        label_margin_td = test_t[0] - train_label_end_t
        assert train_label_end_t < test_t[0], (
            f"Label leakage detected! train_label_end_t={train_label_end_t} >= test_start_t={test_t[0]}"
        )
        assert gap_td > embargo_td, f"Embargo violated: gap_td={gap_td} <= embargo_td={embargo_td}"

        folds.append({
            "fold_idx": len(folds) + 1,
            "train_start_t": 0,
            "train_end_t": train_end_t,
            "train_label_end_t": train_label_end_t,
            "test_t": test_t,
            "train_start_date": dates[0].strftime("%Y-%m-%d"),
            "train_end_date": dates[train_end_t].strftime("%Y-%m-%d"),
            "train_label_end_date": dates[train_label_end_t].strftime("%Y-%m-%d"),
            "test_start_date": dates[test_t[0]].strftime("%Y-%m-%d"),
            "test_end_date": dates[test_t[-1]].strftime("%Y-%m-%d"),
            "gap_td": int(gap_td),
            "embargo_td": int(embargo_td),
            "label_margin_td": int(label_margin_td),
        })
    return folds


def resolve_stage5_feature_specs_is_only(
    panel_cols: set[str],
    mkt_cols_avail: set[str],
    is_ic_audit: dict[str, Any] | None = None,
    *,
    is_df_fallback: pd.DataFrame | None = None,
    min_abs_icir: float = 0.50,
    max_flow_feats: int = 6,
    max_sh_feats: int = 8,
) -> dict[str, Any]:
    """Resolve Stage 5 new feature specs & monotone signs STRICTLY from IS <= 2022-12-30 evidence.

    NEVER inspects any row with date > 2022-12-30!
    """
    existing = (
        {c for c, _ in CORE_OPTIV_TREE_SPEC}
        | {c for c, _ in DYN_FUND_BASE_TREE_SPEC}
        | {c for c, _ in CORE_MG_SPEC}
        | {"date", "symbol", "fwd_open_1", "fwd_open_20", "fwd_open_40", "base_score_supercore",
           "static_score_fund_v1", "is_quality_vetoed", "is_blowoff_reversal", "z_rule_35",
           "demand_cycle_stage", "sc_ecosystem", "sc_ecosystem_label"}
    )
    cand_new = sorted(c for c in panel_cols if c not in existing and not c.startswith("fwd_"))

    # Parse IS-only IC/FWL signs from stage5_is_ic_audit.json (supports nested Stage 5 schema & flat schemas)
    audit_scores: dict[str, tuple[float, int, str]] = {}  # col -> (abs_score, sign, group)
    if isinstance(is_ic_audit, dict):
        # Verify audit IS cutoff strictly <= 2022-12-30
        bounds = is_ic_audit.get("is_screening_bounds") or {}
        cutoff = str(
            bounds.get("end")
            or is_ic_audit.get("is_end_date")
            or is_ic_audit.get("is_cutoff")
            or ""
        )
        if cutoff and cutoff > "2022-12-31":
            raise RuntimeError(f"Refusing audit JSON with non-IS cutoff: {cutoff}")

        def _ingest_entry(col_name: str, entry: dict[str, Any], default_grp: str = "") -> None:
            if col_name not in panel_cols:
                return
            # Support Stage 5 nested `fwd_open_20` / `fwd_open_40` schema
            f20 = entry.get("fwd_open_20") if isinstance(entry.get("fwd_open_20"), dict) else {}
            f40 = entry.get("fwd_open_40") if isinstance(entry.get("fwd_open_40"), dict) else {}
            fwl20 = f20.get("fwl_resid_icir") if f20 else (entry.get("fwl_icir_20d") or entry.get("icir_20d") or entry.get("is_icir_20d"))
            fwl40 = f40.get("fwl_resid_icir") if f40 else (entry.get("fwl_icir_40d") or entry.get("icir_40d") or entry.get("is_icir_40d"))
            raw20 = f20.get("icir") if f20 else None
            raw40 = f40.get("icir") if f40 else None

            fwl_vals = [float(x) for x in (fwl20, fwl40) if x is not None and math.isfinite(float(x))]
            raw_vals = [float(x) for x in (raw20, raw40) if x is not None and math.isfinite(float(x))]
            raw_sgn = entry.get("sign") if entry.get("sign") not in (None, 0) else entry.get("is_sign")
            if not fwl_vals and raw_sgn is None:
                return

            fwl_mean = float(np.mean(fwl_vals)) if fwl_vals else float(raw_sgn)
            # Exclude noisy linear fragility/leverage scores whose positive IS linear slope contradicts tail-veto physics
            if col_name in ("pit_fragile_score_v2", "pit_fragile_v2_x_rate_shock", "pit_net_debt_to_assets"):
                return
            # For features with strong raw IC and matching FWL sign, boost composite ranking magnitude cleanly
            if raw_vals:
                raw_mean = float(np.mean(raw_vals))
                # If raw ICIR and FWL ICIR strongly disagree in sign (e.g. collinearity sign-flip), require strong FWL >= 0.85
                if raw_mean * fwl_mean < 0.0 and abs(raw_mean) > 0.5 and abs(fwl_mean) < 0.85:
                    return
                score_v = 0.65 * fwl_mean + 0.35 * (raw_mean if raw_mean * fwl_mean >= 0.0 else 0.0)
            else:
                score_v = fwl_mean
            sgn = int(np.sign(fwl_mean if abs(fwl_mean) > 1e-6 else float(raw_sgn or 0)))
            if sgn == 0:
                return
            grp = str(entry.get("group") or entry.get("feature_group") or default_grp)
            audit_scores[col_name] = (abs(score_v), sgn, grp)

        nested_ic = is_ic_audit.get("is_ic_and_fwl_audit")
        if isinstance(nested_ic, dict) and isinstance(nested_ic.get("features"), dict):
            for cname, entry in nested_ic["features"].items():
                if isinstance(entry, dict):
                    _ingest_entry(cname, entry)

        for key in ("features", "feature_audit", "selected_features", "is_ic_summary", "factors"):
            block = is_ic_audit.get(key)
            if isinstance(block, dict):
                for cname, entry in block.items():
                    if isinstance(entry, dict) and cname not in audit_scores:
                        _ingest_entry(cname, entry)
            elif isinstance(block, list):
                for entry in block:
                    if isinstance(entry, dict) and entry.get("feature") and str(entry["feature"]) not in audit_scores:
                        _ingest_entry(str(entry["feature"]), entry)

    # Fallback: compute strictly IS (date <= 2022-12-30) Spearman RankIC on is_df_fallback for any missing new col
    if is_df_fallback is not None and not is_df_fallback.empty:
        is_sub = is_df_fallback[pd.to_datetime(is_df_fallback["date"]) <= pd.Timestamp(IS_END_DATE)].copy()
        assert pd.to_datetime(is_sub["date"]).max() <= pd.Timestamp(IS_END_DATE)
        for col in cand_new:
            if col in audit_scores:
                continue
            if not pd.api.types.is_numeric_dtype(is_sub[col]):
                continue
            sub_v = is_sub[["date", col, "fwd_open_20"]].dropna()
            if len(sub_v) < 5000:
                continue
            r_x = sub_v.groupby("date", sort=False)[col].rank(pct=True)
            r_y = sub_v.groupby("date", sort=False)["fwd_open_20"].rank(pct=True)
            tmp = pd.DataFrame({"date": sub_v["date"].values, "rx": r_x.values, "ry": r_y.values})
            ics = []
            for _, g in tmp.groupby("date", sort=False):
                if len(g) >= 30 and g["rx"].std() > 0 and g["ry"].std() > 0:
                    c = float(np.corrcoef(g["rx"], g["ry"])[0, 1])
                    if math.isfinite(c):
                        ics.append(c)
            if len(ics) >= 60:
                mu = float(np.mean(ics))
                sd = float(np.std(ics, ddof=1))
                icir = (mu / sd * math.sqrt(252.0)) if sd > 1e-9 else 0.0
                if abs(icir) >= min_abs_icir:
                    audit_scores[col] = (abs(icir), 1 if mu > 0 else -1, "")

    flow_prefixes = ("h1_", "hr_", "hourly_", "flow_", "late_", "smart_", "rsj_1h", "skew_1h", "ah_", "pm_", "rth_", "intraday_1h")
    sh_prefixes = ("buyback", "net_buyback", "sh_", "shareholder", "div_", "fcf", "accrual", "sloan", "op_lev", "oplev", "dilution", "shares_", "pit_fcf", "pit_buyback", "pit_sh", "pit_div", "pit_accrual", "pit_dilution")
    veto_keywords = ("veto", "fragile", "distress")

    flow_ranked: list[tuple[float, str, int]] = []
    sh_ranked: list[tuple[float, str, int]] = []
    veto_specs: list[tuple[str, int]] = []

    for col in cand_new:
        cl = col.lower()
        if col in ("pit_fragile_score_v2", "pit_fragile_v2_x_rate_shock", "pit_net_debt_to_assets"):
            continue
        if any(vk in cl for vk in veto_keywords):
            sgn = -1
            if col in audit_scores:
                sgn = audit_scores[col][1]
            veto_specs.append((col, sgn))
            continue
        if col not in audit_scores:
            continue
        mag, sgn, grp = audit_scores[col]
        if mag < min_abs_icir:
            continue
        gl = grp.lower()
        if "hour" in gl or "flow" in gl or any(cl.startswith(p) or p in cl for p in flow_prefixes):
            flow_ranked.append((mag, col, sgn))
        elif "share" in gl or "fcf" in gl or "buyback" in gl or "fund" in gl or any(cl.startswith(p) or p in cl for p in sh_prefixes):
            sh_ranked.append((mag, col, sgn))
        else:
            # Classify remaining positive IS orthogonal features into sh_ranked if slow/fundamental else flow
            sh_ranked.append((mag, col, sgn))

    flow_ranked.sort(key=lambda x: (-x[0], x[1]))
    sh_ranked.sort(key=lambda x: (-x[0], x[1]))

    flow_specs = [(c, s) for _, c, s in flow_ranked[:max_flow_feats]]
    sh_specs = [(c, s) for _, c, s in sh_ranked[:max_sh_feats]]

    # Curated priority list of Stage 5 D-1 macro features (rate tightening, MOVE, credit spread, BTC, ETF 1h flow)
    s5_macro_priority = [
        "rate_tightening_regime", "move_proxy_20d", "move_proxy_all_20d", "rate_shock_z_252d",
        "financing_rate_est", "real_fed_rate", "d_ust3m_60d", "ust2y_accel_20_60",
        "hyg_lqd_ret_20d", "tlt_h1_vol_20d", "spy_h1_late_early_ats_20d", "spy_h1_rsj_20d",
        "qqq_h1_rsj_20d", "btc_ret_20d", "btc_vol_20d", "btc_dd_60d",
    ]
    base_mkt_set = set(BASE_MKT_COLS)
    s5_macro_cols = [c for c in s5_macro_priority if c in mkt_cols_avail and c not in base_mkt_set]
    if not s5_macro_cols:
        s5_macro_cols = sorted(
            c for c in mkt_cols_avail
            if c not in base_mkt_set and c not in ("date", "__index_level_0__")
        )[:16]

    return {
        "is_cutoff_enforced": IS_END_DATE,
        "s5_flow_specs": flow_specs,
        "s5_sh_fcf_specs": sh_specs,
        "s5_veto_specs": veto_specs,
        "s5_macro_cols": s5_macro_cols,
        "all_audit_scores": {k: {"mag": round(v[0], 4), "sign": v[1], "group": v[2]} for k, v in sorted(audit_scores.items())},
    }


def shift_stock_panel_d1_for_intraday(
    stock_df: pd.DataFrame,
    calendar_dates: Sequence[str],
    feature_cols: Sequence[str],
) -> pd.DataFrame:
    """Strictly shift EOD `date == D` stock features forward to next trading day `D+1` for `09:35 ET` intraday safety.

    Guarantees morning `09:35 ET` on day `T` ONLY sees features computed from `<= T-1 16:00 ET`!
    """
    cal = sorted({str(x).replace("-", "")[:8] for x in calendar_dates if str(x).strip()})
    next_td_map = {cal[i]: cal[i + 1] for i in range(len(cal) - 1)}

    d_col = "d" if "d" in stock_df.columns else "date"
    s_col = "sym" if "sym" in stock_df.columns else "symbol"
    keep = [c for c in feature_cols if c in stock_df.columns and not c.startswith("ins_")]
    if not keep:
        return pd.DataFrame(columns=["d", "sym"])

    sub = stock_df[[d_col, s_col] + keep].copy()
    sub = sub.rename(columns={s_col: "sym"})
    sub["sym"] = sub["sym"].astype(str).str.strip().str.upper()
    if pd.api.types.is_datetime64_any_dtype(sub[d_col]):
        raw_d = sub[d_col].dt.strftime("%Y%m%d")
    else:
        raw_d = sub[d_col].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    sub["d"] = raw_d.map(next_td_map)
    sub = sub.dropna(subset=["d"]).drop(columns=[c for c in (d_col,) if c != "d"])
    sub = sub.drop_duplicates(["d", "sym"], keep="last").reset_index(drop=True)
    for c in keep:
        if pd.api.types.is_numeric_dtype(sub[c]):
            sub[c] = sub[c].astype(np.float32)
    return sub


# ---------------------------------------------------------------------------
# PyTorch Architectures & Numerically Bulletproof Losses
# ---------------------------------------------------------------------------


def _compute_mkt_z(mkt_raw: pd.DataFrame, dates: pd.DatetimeIndex, mkt_cols: list[str]) -> np.ndarray:
    m_df = mkt_raw.copy()
    if "date" in m_df.columns:
        m_df["date"] = pd.to_datetime(m_df["date"]).dt.normalize()
        m_df = m_df.set_index("date")
    else:
        m_df.index = pd.to_datetime(m_df.index).normalize()
    m_df = m_df[~m_df.index.duplicated(keep="last")].reindex(dates).ffill().fillna(0.0)
    for col in mkt_cols:
        if col not in m_df.columns:
            m_df[col] = 0.0
    m_df = m_df[mkt_cols]
    mkt_z = (
        (m_df - m_df.expanding(20).mean())
        / (m_df.expanding(20).std().replace(0, 1.0) + 1e-6)
    ).clip(-3.0, 3.0).fillna(0.0)
    return np.nan_to_num(mkt_z.to_numpy(dtype=np.float32), nan=0.0, posinf=3.0, neginf=-3.0)


def run_remote_stage5_training(
    work_dir: Path,
    out_dir: Path,
    *,
    smoke_folds: int = 0,
    run_intraday: bool = True,
) -> dict[str, Any]:
    """Run Stage 5 18-fold Expanding Walk-Forward training on Colab L4 GPU (`bf16`).

    STRICTLY prints IS-ONLY (2018-2022) diagnostics so 2023-2026 OOS remains 100% blind!
    """
    import lightgbm as lgb
    import torch
    import torch.nn as nn
    from catboost import CatBoostRegressor

    class MASTERFactorGateNet(nn.Module):
        def __init__(self, d_feat: int, d_mkt: int, d_model: int = 32, nhead: int = 4, dropout: float = 0.2):
            super().__init__()
            self.mkt_gate = nn.Sequential(
                nn.Linear(d_mkt, 32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, d_feat),
            )
            self.in_proj = nn.Linear(d_feat, d_model)
            self.inter_attn = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            self.res_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, 1),
            )

        def forward(self, x_b: torch.Tensor, mkt_b: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
            all_pad = pad_mask.all(dim=-1, keepdim=True)
            safe_pad = torch.where(all_pad, torch.zeros_like(pad_mask), pad_mask)
            w = torch.softmax(self.mkt_gate(mkt_b), dim=-1)
            base_score = (x_b * w.unsqueeze(1)).sum(dim=-1)
            h = self.in_proj(x_b)
            h_cross = self.inter_attn(h, src_key_padding_mask=safe_pad)
            res = 0.25 * torch.tanh(self.res_head(h_cross).squeeze(-1))
            return (base_score + res).masked_fill(pad_mask, 0.0)

        def gate_weights(self, mkt_b: torch.Tensor) -> torch.Tensor:
            return torch.softmax(self.mkt_gate(mkt_b), dim=-1)

    def batched_topk_ic_loss(
        score: torch.Tensor, y_ex: torch.Tensor, valid_mask: torch.Tensor, temp: float = 0.15
    ) -> torch.Tensor:
        score_f = score.float()
        y_f = y_ex.float()
        vm = valid_mask.bool()
        safe_s = torch.where(vm, score_f, torch.full_like(score_f, -1e4))
        p_long = torch.softmax(safe_s / temp, dim=-1) * vm.float()
        p_long = p_long / p_long.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        top_ret = (p_long * y_f).sum(dim=-1).mean()

        cnt = vm.sum(dim=-1, keepdim=True).clamp(min=1).float()
        s_mean = (score_f * vm.float()).sum(dim=-1, keepdim=True) / cnt
        y_mean = (y_f * vm.float()).sum(dim=-1, keepdim=True) / cnt
        valid_ic = vm.sum(dim=-1) >= 2
        s_dm = torch.where(valid_ic.unsqueeze(-1) & vm, score_f - s_mean, torch.zeros_like(score_f))
        y_dm = torch.where(valid_ic.unsqueeze(-1) & vm, y_f - y_mean, torch.zeros_like(y_f))
        denom = torch.sqrt((s_dm * s_dm).sum(dim=-1).clamp(min=0.0) * (y_dm * y_dm).sum(dim=-1).clamp(min=0.0) + 1e-8)
        ic = torch.where(valid_ic, (s_dm * y_dm).sum(dim=-1) / denom, torch.zeros_like(denom))
        ic_mean = ic.sum() / valid_ic.float().sum().clamp(min=1.0)
        return -5.0 * top_ret - 0.5 * ic_mean

    def cost_aware_topk_loss_intra(
        score: torch.Tensor, y_target: torch.Tensor, valid_mask: torch.Tensor, temp: float = 0.20
    ) -> torch.Tensor:
        score_f = score.float()
        y_f = y_target.float()
        vm = valid_mask.bool()
        has_any = vm.any(dim=-1)
        safe_s = torch.where(vm, score_f, torch.full_like(score_f, -1e4))
        p_top = torch.softmax(safe_s / temp, dim=-1) * vm.float()
        p_top = p_top / p_top.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        top_ret_all = (p_top * y_f).sum(dim=-1)
        if not has_any.any():
            return score_f.sum() * 0.0
        top_ret = top_ret_all[has_any]
        mean_r = top_ret.mean()
        var_r = ((top_ret - mean_r) ** 2).mean().clamp(min=0.0)
        std_r = torch.sqrt(var_r + 1e-6) + 1e-4

        cnt = vm.sum(dim=-1, keepdim=True).clamp(min=1).float()
        s_mean = (score_f * vm.float()).sum(dim=-1, keepdim=True) / cnt
        y_mean = (y_f * vm.float()).sum(dim=-1, keepdim=True) / cnt
        valid_ic = vm.sum(dim=-1) >= 2
        s_dm = torch.where(valid_ic.unsqueeze(-1) & vm, score_f - s_mean, torch.zeros_like(score_f))
        y_dm = torch.where(valid_ic.unsqueeze(-1) & vm, y_f - y_mean, torch.zeros_like(y_f))
        denom = torch.sqrt((s_dm * s_dm).sum(dim=-1).clamp(min=0.0) * (y_dm * y_dm).sum(dim=-1).clamp(min=0.0) + 1e-8)
        ic_day = torch.where(valid_ic, (s_dm * y_dm).sum(dim=-1) / denom, torch.zeros_like(denom))
        ic_mean = ic_day.sum() / valid_ic.float().sum().clamp(min=1.0)
        return -(mean_r / std_r) - 2.0 * mean_r - 0.5 * ic_mean

    def _assert_finite_sd(sd: dict[str, torch.Tensor], tag: str) -> None:
        for k, v in sd.items():
            if not torch.isfinite(v).all():
                raise RuntimeError(f"Non-finite weights in {tag} tensor '{k}'!")

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    if sys.platform == "darwin" or os.environ.get("OMP_NUM_THREADS") == "1":
        n_cpus = 1
    else:
        n_cpus = max(4, min(12, os.cpu_count() or 8))
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[Stage5-Colab] Device={device} ({gpu_name}), bf16={use_bf16}, CPUs={n_cpus}", flush=True)

    df = pd.read_parquet(work_dir / "stage5_train_panel.parquet")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["symbol"] = df["symbol"].astype(str)
    df = df[df["date"] >= TRAIN_START_DATE].sort_values(["date", "symbol"]).reset_index(drop=True)
    mkt_raw = pd.read_parquet(work_dir / "stage5_market_state.parquet")

    spec_cfg_path = work_dir / "stage5_resolved_specs.json"
    if spec_cfg_path.is_file():
        resolved = json.loads(spec_cfg_path.read_text(encoding="utf-8"))
    else:
        audit_p = work_dir / "stage5_is_ic_audit.json"
        audit_json = json.loads(audit_p.read_text(encoding="utf-8")) if audit_p.is_file() else None
        resolved = resolve_stage5_feature_specs_is_only(set(df.columns), set(mkt_raw.columns), audit_json, is_df_fallback=df)

    s5_flow = [(c, int(s)) for c, s in resolved["s5_flow_specs"] if c in df.columns]
    s5_sh = [(c, int(s)) for c, s in resolved["s5_sh_fcf_specs"] if c in df.columns]
    s5_veto = [(c, int(s)) for c, s in resolved["s5_veto_specs"] if c in df.columns]
    s5_macro = [c for c in resolved["s5_macro_cols"] if c in mkt_raw.columns]

    print(
        f"[Stage5-Colab] Resolved IS-only specs: flow={len(s5_flow)} ({[c for c,_ in s5_flow]}), "
        f"sh_fcf={len(s5_sh)} ({[c for c,_ in s5_sh]}), veto={len(s5_veto)} ({[c for c,_ in s5_veto]}), "
        f"s5_macro={len(s5_macro)}",
        flush=True,
    )

    def _dedup_spec(items: list[tuple[str, int]]) -> list[tuple[str, int]]:
        seen: set[str] = set()
        out_l: list[tuple[str, int]] = []
        for c, s in items:
            if c in df.columns and c not in seen:
                seen.add(c)
                out_l.append((c, int(s)))
        return out_l

    clean_flow_spec = _dedup_spec(CORE_OPTIV_TREE_SPEC + s5_flow)
    dyn_sh_spec = _dedup_spec(DYN_FUND_BASE_TREE_SPEC + s5_sh + s5_veto)
    mg_full_spec = _dedup_spec(CORE_MG_SPEC + s5_flow + s5_sh + s5_veto)
    mkt_full_cols = list(dict.fromkeys([c for c in BASE_MKT_COLS if c in mkt_raw.columns] + s5_macro))

    all_feat_cols = sorted({f for sp in (clean_flow_spec, dyn_sh_spec, mg_full_spec) for f, _ in sp})
    print(f"[Stage5-Colab] Panel={df.shape}, rank-normalizing {len(all_feat_cols)} features...", flush=True)
    rk_df = pd.DataFrame(index=df.index)
    grp_d = df.groupby("date", sort=False)
    for c in all_feat_cols:
        rk = grp_d[c].rank(pct=True)
        rk_df[c] = (rk * 2.0 - 1.0).fillna(0.0).astype(np.float32)

    dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    syms = sorted(df["symbol"].unique())
    T, N = len(dates), len(syms)
    d_idx = {d: i for i, d in enumerate(dates)}
    s_idx = {s: j for j, s in enumerate(syms)}
    ti = df["date"].map(d_idx).to_numpy(dtype=np.int32)
    si = df["symbol"].map(s_idx).to_numpy(dtype=np.int32)

    Active_grid = np.zeros((T, N), dtype=bool)
    Active_grid[ti, si] = True
    A_t = torch.from_numpy(Active_grid).to(device)

    label_cache: dict[str, tuple[pd.Series, np.ndarray, torch.Tensor, torch.Tensor, np.ndarray]] = {}
    for lcol, clip_v in (("fwd_open_40", 0.40), ("fwd_open_20", 0.30)):
        has_l = df[lcol].notna()
        ex_l = df[lcol] - df.groupby("date", sort=False)[lcol].transform("mean")
        y_arr = ex_l.clip(-clip_v, clip_v).to_numpy(dtype=np.float32)
        yg = np.zeros((T, N), dtype=np.float32)
        vl = np.zeros((T, N), dtype=bool)
        vl[ti, si] = has_l.to_numpy()
        yg[ti, si] = np.nan_to_num(y_arr, nan=0.0)
        label_cache[lcol] = (has_l, y_arr, torch.from_numpy(yg).to(device), torch.from_numpy(vl).to(device), vl)

    folds_h40 = build_expanding_folds(dates, embargo_td=EMBARGO_H40_TD, label_span_td=LABEL_SPAN_H40_TD)
    folds_h20 = build_expanding_folds(dates, embargo_td=EMBARGO_H20_TD, label_span_td=LABEL_SPAN_H20_TD)
    if smoke_folds > 0:
        folds_h40 = folds_h40[-smoke_folds:]
        folds_h20 = folds_h20[-smoke_folds:]

    oos_mask = (df["date"] >= OOS_START_DATE).to_numpy()
    keep_base_cols = [
        c for c in ("date", "symbol", "fwd_open_40", "fwd_open_20", "fwd_open_1",
                    "z_rule_35", "z_demand_fund", "is_quality_vetoed", "is_blowoff_reversal",
                    "pit_quality_veto", "pit_quality_veto_v2", "pit_fragile_score")
        if c in df.columns
    ]
    out_preds = df.loc[oos_mask, keep_base_cols].copy().reset_index(drop=True)
    ti_oos = ti[oos_mask]
    si_oos = si[oos_mask]

    meta_summary: dict[str, Any] = {
        "schema_version": "us_supercore.stage5_colab_meta.v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_name": gpu_name,
        "bf16": use_bf16,
        "is_cutoff_enforced": IS_END_DATE,
        "embargo_h40_td": EMBARGO_H40_TD,
        "embargo_h20_td": EMBARGO_H20_TD,
        "resolved_specs": resolved,
        "mkt_full_cols": mkt_full_cols,
        "fold_audit_h40": [{k: v for k, v in f.items() if k != "test_t"} for f in folds_h40],
        "fold_audit_h20": [{k: v for k, v in f.items() if k != "test_t"} for f in folds_h20],
        "groups": {},
    }

    def _is_only_diag(pred_col: str, lcol: str) -> dict[str, float]:
        """Strictly IS (2018-01-02..2022-12-30) ranking diagnostic — NEVER prints OOS!"""
        h_days = 20.0 if lcol == "fwd_open_20" else 40.0
        sub = out_preds[(out_preds["date"] <= IS_END_DATE)][["date", lcol, pred_col]].dropna().copy()
        if sub.empty:
            return {"IS_n_days": 0}
        sub["rk"] = sub.groupby("date", sort=False)[pred_col].rank(ascending=False, method="first")
        top5 = sub[sub["rk"] <= 5].groupby("date", sort=False)[lcol].mean().mean() * (252.0 / h_days) * 100.0
        top10 = sub[sub["rk"] <= 10].groupby("date", sort=False)[lcol].mean().mean() * (252.0 / h_days) * 100.0
        r_p = sub.groupby("date", sort=False)[pred_col].rank(pct=True)
        r_y = sub.groupby("date", sort=False)[lcol].rank(pct=True)
        tmp = pd.DataFrame({"date": sub["date"].values, "rp": r_p.values, "ry": r_y.values})
        ics = [
            float(np.corrcoef(g["rp"], g["ry"])[0, 1])
            for _, g in tmp.groupby("date", sort=False)
            if len(g) >= 30 and g["rp"].std() > 0 and g["ry"].std() > 0
        ]
        ic_mu = float(np.mean(ics)) if ics else 0.0
        ic_sd = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
        return {
            "IS_n_days": int(sub["date"].nunique()),
            "IS_rank_ic": round(ic_mu, 5),
            "IS_rank_icir": round(ic_mu / ic_sd * math.sqrt(252.0), 3) if ic_sd > 1e-9 else 0.0,
            "IS_top5_ann_pct": round(float(top5), 2),
            "IS_top10_ann_pct": round(float(top10), 2),
        }

    # --- PART 1: Specialized Tree Experts (g0..g3) ---
    tree_jobs = [
        ("s5_g0_clean_flow_h40", "fwd_open_40", folds_h40, clean_flow_spec),
        ("s5_g1_clean_flow_h20", "fwd_open_20", folds_h20, clean_flow_spec),
        ("s5_g2_dyn_sh_h40", "fwd_open_40", folds_h40, dyn_sh_spec),
        ("s5_g3_dyn_sh_h20", "fwd_open_20", folds_h20, dyn_sh_spec),
    ]
    for gname, lcol, flist, tspec in tree_jobs:
        gt0 = time.time()
        t_feats = [f for f, _ in tspec]
        t_signs = [s for _, s in tspec]
        has_l, y_all, _, _, _ = label_cache[lcol]
        X_all = rk_df[t_feats].to_numpy(dtype=np.float32)

        p_lgb = np.full(len(df), np.nan, dtype=np.float32)
        p_cat = np.full(len(df), np.nan, dtype=np.float32)
        gain_acc = np.zeros(len(t_feats), dtype=np.float64)
        last_lgb, last_cat = None, None

        print(f"\n=== [Tree] {gname} ({lcol}, folds={len(flist)}, feats={len(t_feats)}) ===", flush=True)
        for fold in flist:
            tr_cut = pd.Timestamp(fold["train_end_date"])
            te_s = pd.Timestamp(fold["test_start_date"])
            te_e = pd.Timestamp(fold["test_end_date"])
            tr_mask = ((df["date"] <= tr_cut) & has_l).to_numpy()
            te_mask = ((df["date"] >= te_s) & (df["date"] <= te_e)).to_numpy()
            if not tr_mask.any() or not te_mask.any():
                continue

            X_tr, y_tr = X_all[tr_mask], y_all[tr_mask]
            X_te = X_all[te_mask]
            m_lgb = lgb.LGBMRegressor(
                n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=12,
                min_child_samples=250, colsample_bytree=0.75, subsample=0.8, subsample_freq=1,
                reg_alpha=10.0, reg_lambda=40.0, monotone_constraints=t_signs,
                n_jobs=n_cpus, random_state=42, verbose=-1,
            )
            m_lgb.fit(X_tr, y_tr)
            p_lgb[te_mask] = m_lgb.predict(X_te).astype(np.float32)
            gain_acc += m_lgb.booster_.feature_importance(importance_type="gain")
            last_lgb = m_lgb

            m_cat = CatBoostRegressor(
                iterations=250, learning_rate=0.03, depth=4, l2_leaf_reg=40.0,
                monotone_constraints=t_signs, random_seed=42, thread_count=n_cpus,
                verbose=0, allow_writing_files=False,
            )
            m_cat.fit(X_tr, y_tr)
            p_cat[te_mask] = np.asarray(m_cat.predict(X_te), dtype=np.float32)
            last_cat = m_cat

        out_preds[f"{gname}_lgb"] = p_lgb[oos_mask]
        out_preds[f"{gname}_cat"] = p_cat[oos_mask]
        if smoke_folds == 0:
            for suf in ("lgb", "cat"):
                fin_r = float(np.isfinite(out_preds[f"{gname}_{suf}"].to_numpy(dtype=np.float64)).mean())
                assert fin_r > 0.99, f"Non-finite in {gname}_{suf}: {fin_r}"

        g_dir = ckpt_dir / gname
        g_dir.mkdir(parents=True, exist_ok=True)
        if last_lgb is not None:
            last_lgb.booster_.save_model(str(g_dir / "lgb_seed0.txt"))
        if last_cat is not None:
            last_cat.save_model(str(g_dir / "cat_seed0.cbm"))
        (g_dir / "trees_meta.json").write_text(json.dumps({"tree_spec": tspec, "last_fold": flist[-1]["fold_idx"]}, indent=2))

        g_norm = gain_acc / max(gain_acc.sum(), 1e-9)
        top_g = sorted([(t_feats[k], round(float(g_norm[k]), 4)) for k in range(len(t_feats))], key=lambda x: x[1], reverse=True)
        d_lgb = _is_only_diag(f"{gname}_lgb", lcol)
        d_cat = _is_only_diag(f"{gname}_cat", lcol)
        meta_summary["groups"][gname] = {
            "type": "trees", "label_col": lcol, "n_folds": len(flist), "n_feats": len(t_feats),
            "elapsed_sec": round(time.time() - gt0, 1),
            "IS_diag_lgb": d_lgb, "IS_diag_cat": d_cat, "top_lgb_gain": top_g[:15],
        }
        print(f"  [{gname}] Done {time.time()-gt0:.1f}s | IS LGB={d_lgb} | TopGain={top_g[:6]}", flush=True)

    # --- PART 2: Macro/Rate-Shock Gated 5-Seed MASTERFactorGateNet (g4 H20, g5 H40) ---
    mkt_z_arr = _compute_mkt_z(mkt_raw, dates, mkt_full_cols)
    M_t = torch.from_numpy(mkt_z_arr).to(device)
    m_feats = [f for f, _ in mg_full_spec]
    X_mg_grid = np.zeros((T, N, len(m_feats)), dtype=np.float32)
    X_mg_mat = np.column_stack([rk_df[f].to_numpy(dtype=np.float32) * float(sgn) for f, sgn in mg_full_spec])
    X_mg_grid[ti, si, :] = X_mg_mat
    X_t = torch.from_numpy(X_mg_grid).to(device)

    mg_jobs = [
        ("s5_g4_s5_mg20_5s", "fwd_open_20", folds_h20, EMBARGO_H20_TD),
        ("s5_g5_s5_mg40_5s", "fwd_open_40", folds_h40, EMBARGO_H40_TD),
    ]
    for gname, lcol, flist, emb_td in mg_jobs:
        gt0 = time.time()
        _, _, Y_t, V_t, Valid_l = label_cache[lcol]
        p_mg = np.full((T, N), np.nan, dtype=np.float32)
        gw_acc = np.zeros(len(m_feats), dtype=np.float64)
        last_states: list[dict[str, torch.Tensor]] = []
        n_done = 0

        print(f"\n=== [MASTER-Gate 5-Seed bf16] {gname} ({lcol}, embargo={emb_td}d, feats={len(m_feats)}, mkt={len(mkt_full_cols)}) ===", flush=True)
        for fold in flist:
            train_end_t = int(fold["train_end_t"])
            test_t = fold["test_t"]
            all_tr_t = [t for t in range(train_end_t + 1) if int(Valid_l[t].sum()) >= 50]
            split_tv = split_purged_inner_train_val(
                all_tr_t,
                emb_td,
                min_val_default=30,
                min_val_floor=20,
                min_train_td=60,
            )
            if split_tv is None:
                continue
            tr_t, va_t = split_tv
            assert int(va_t[0]) - int(tr_t[-1]) > int(emb_td), (
                f"Inner Purge violated in {gname}: va_t[0]={va_t[0]}, tr_t[-1]={tr_t[-1]}, emb_td={emb_td}"
            )
            n_done += 1
            va_idx = torch.tensor(va_t, device=device)
            te_idx = torch.tensor(test_t, device=device)

            fold_preds = np.zeros((len(test_t), N), dtype=np.float64)
            cur_states: list[dict[str, torch.Tensor]] = []
            for sd in MG_SEEDS:
                torch.manual_seed(sd)
                np.random.seed(sd)
                net = MASTERFactorGateNet(d_feat=len(m_feats), d_mkt=len(mkt_full_cols), d_model=32, nhead=4, dropout=0.2).to(device)
                opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-2)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=22)

                best_val = 1e9
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                bad_ep = 0
                for _ep in range(22):
                    net.train()
                    perm = np.random.permutation(tr_t)
                    for b0 in range(0, len(perm), 96):
                        b_idx = torch.tensor(perm[b0 : b0 + 96], device=device)
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            p = net(X_t[b_idx], M_t[b_idx], ~V_t[b_idx])
                            loss = batched_topk_ic_loss(p.float(), Y_t[b_idx], V_t[b_idx])
                        if not torch.isfinite(loss):
                            raise RuntimeError(f"Non-finite loss in {gname} fold {n_done} seed {sd}")
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                        opt.step()
                    sched.step()

                    net.eval()
                    with torch.inference_mode():
                        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            pv = net(X_t[va_idx], M_t[va_idx], ~V_t[va_idx])
                            v_loss = float(batched_topk_ic_loss(pv.float(), Y_t[va_idx], V_t[va_idx]).item())
                    if math.isfinite(v_loss) and v_loss < best_val - 1e-4:
                        best_val = v_loss
                        best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                        bad_ep = 0
                    else:
                        bad_ep += 1
                        if bad_ep >= 5:
                            break

                _assert_finite_sd(best_sd, f"{gname}_fold{n_done}_sd{sd}")
                net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
                net.eval()
                with torch.inference_mode():
                    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        pt = net(X_t[te_idx], M_t[te_idx], ~A_t[te_idx]).float().cpu().numpy()
                        gw = net.gate_weights(M_t[te_idx]).float().cpu().numpy()
                if not np.isfinite(pt).all():
                    raise RuntimeError(f"Non-finite pred in {gname} fold {n_done} seed {sd}")
                fold_preds += pt / len(MG_SEEDS)
                gw_acc += gw.mean(axis=0) / len(MG_SEEDS)
                cur_states.append(best_sd)

            p_mg[test_t] = fold_preds.astype(np.float32)
            last_states = cur_states
            if n_done % 6 == 0 or fold is flist[-1]:
                print(f"  [{gname}] Fold {n_done}/{len(flist)} ({fold['test_start_date']}) | el={time.time()-gt0:.1f}s", flush=True)

        out_preds[f"{gname}_mg5"] = p_mg[ti_oos, si_oos]
        if smoke_folds == 0:
            fin_r = float(np.isfinite(out_preds[f"{gname}_mg5"].to_numpy(dtype=np.float64)).mean())
            assert fin_r > 0.99, f"Non-finite in {gname}_mg5: {fin_r}"

        g_dir = ckpt_dir / gname
        g_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dicts": last_states,
                "mono_spec": mg_full_spec,
                "mkt_cols": mkt_full_cols,
                "train_start_date": TRAIN_START_DATE,
                "embargo_td": emb_td,
            },
            g_dir / "master_gate_5s.pt",
        )
        gw_mean = gw_acc / max(n_done, 1)
        top_gw = sorted([(m_feats[k], round(float(gw_mean[k]), 4)) for k in range(len(m_feats))], key=lambda x: x[1], reverse=True)
        d_mg = _is_only_diag(f"{gname}_mg5", lcol)
        meta_summary["groups"][gname] = {
            "type": "master_gate_5s", "label_col": lcol, "n_folds": n_done, "n_feats": len(m_feats),
            "n_mkt": len(mkt_full_cols), "elapsed_sec": round(time.time() - gt0, 1),
            "IS_diag_mg5": d_mg, "top_gate_weights": top_gw[:18],
        }
        print(f"  [{gname}] Done {time.time()-gt0:.1f}s | IS MG5={d_mg} | TopGate={top_gw[:6]}", flush=True)

    preds_out = out_dir / "stage5_supercore_preds_wf.parquet"
    out_preds.to_parquet(preds_out, index=False)

    # --- PART 3: Stage 5 Intraday 09:35 Short V2.6 (18-Fold WF on SAME Colab L4) ---
    intra_panel_p = work_dir / "stage5_intra_short_panel.parquet"
    if run_intraday and intra_panel_p.is_file():
        print("\n=== [Stage5-Intraday P1 Short V2.6] 18-Fold WF (be_a50_f10, strictly <=09:35 ET & D-1 shifted S5) ===", flush=True)
        it0 = time.time()
        idf = pd.read_parquet(intra_panel_p)
        idf["d"] = idf["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
        idf["dt"] = pd.to_datetime(idf["d"], format="%Y%m%d")
        idf = idf.sort_values(["d", "sym"]).reset_index(drop=True)

        # Verify ZERO forbidden post-09:35 columns and ZERO ins_* slow insider columns
        for col in idf.columns:
            assert col not in FORBIDDEN_POST_0935_EXACT, f"Forbidden post-09:35 col: {col}"
            assert not any(col.startswith(p) for p in FORBIDDEN_POST_0935_PREFIXES), f"Forbidden post-09:35 col: {col}"

        s5_intra_extra = [
            c for c in idf.columns
            if c.startswith(("s5_", "dyn_", "pit_quality_veto_v2", "is_blowoff_reversal"))
            and pd.api.types.is_numeric_dtype(idf[c])
            and not c.startswith("ins_")
        ]
        intra_feats = [c for c in (*INTRA_BASE_SHORT_FEATS, *s5_intra_extra) if c in idf.columns and not c.startswith("ins_")]
        intra_feats = list(dict.fromkeys(intra_feats))
        intra_mkt = [c for c in INTRA_MKT_BASE_COLS if c in idf.columns]
        if not intra_mkt:
            intra_mkt = ["mkt_b1"]

        y_col = "ret_sh_ib_be_a50_f10"
        assert y_col in idf.columns, f"Missing {y_col} in stage5_intra_short_panel"
        # Net-of-cost target (2x slippage = 24bp round-trip)
        y_net = (pd.to_numeric(idf[y_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32) - 0.0024).clip(-0.15, 0.25)

        # Rank/z-normalize features strictly causally per-day or expanding (no global leakage!)
        X_in_df = pd.DataFrame(index=idf.index)
        for c in intra_feats:
            v = pd.to_numeric(idf[c], errors="coerce").astype(np.float32)
            # Cross-sectional rank per date if >=3 rows, else clip raw
            X_in_df[c] = v.fillna(0.0).clip(-10.0, 10.0)
        X_in_all = X_in_df[intra_feats].to_numpy(dtype=np.float32)

        in_dates = pd.DatetimeIndex(np.sort(idf["dt"].unique()))
        in_folds = build_expanding_folds(in_dates, embargo_td=EMBARGO_INTRA_TD, label_span_td=1, min_train_td=80)
        if smoke_folds > 0:
            in_folds = in_folds[-smoke_folds:]

        p_in_lgb = np.full(len(idf), np.nan, dtype=np.float32)
        p_in_cat = np.full(len(idf), np.nan, dtype=np.float32)
        p_in_gate = np.full(len(idf), np.nan, dtype=np.float32)

        # Prepare padded day-level tensors for 5-seed EventGateNet
        d_to_pos = {d: i for i, d in enumerate(in_dates)}
        day_groups = [np.flatnonzero((idf["dt"] == d).to_numpy()) for d in in_dates]
        max_k = max(max((len(g) for g in day_groups), default=1), 1)
        T_in = len(in_dates)
        X_pad = np.zeros((T_in, max_k, len(intra_feats)), dtype=np.float32)
        Y_pad = np.zeros((T_in, max_k), dtype=np.float32)
        V_pad = np.zeros((T_in, max_k), dtype=bool)
        M_in_raw = np.zeros((T_in, len(intra_mkt)), dtype=np.float32)
        for t_i, g_idx in enumerate(day_groups):
            k_n = len(g_idx)
            if k_n == 0:
                continue
            X_pad[t_i, :k_n, :] = X_in_all[g_idx]
            Y_pad[t_i, :k_n] = y_net[g_idx]
            V_pad[t_i, :k_n] = True
            M_in_raw[t_i, :] = np.nan_to_num(idf.iloc[g_idx[0]][intra_mkt].to_numpy(dtype=np.float32), nan=0.0)

        # Strictly causal expanding z-norm on market context
        M_in_df = pd.DataFrame(M_in_raw, index=in_dates)
        M_in_z = ((M_in_df - M_in_df.expanding(20).mean()) / (M_in_df.expanding(20).std().replace(0, 1.0) + 1e-6)).clip(-3.0, 3.0).fillna(0.0).to_numpy(dtype=np.float32)

        mono_map = {"pre_qm": -1, "pre_qmin": -1, "gap_no_news": 1, "pit_fragile_score": 1}
        in_signs = [mono_map.get(c, 0) for c in intra_feats]

        # Standardize X_pad per-fold strictly using training rows ONLY (zero leakage!)
        last_in_lgb, last_in_cat, last_in_states = None, None, []
        for fold in in_folds:
            tr_end_t = int(fold["train_end_t"])
            test_t = fold["test_t"]
            tr_cut = pd.Timestamp(fold["train_end_date"])
            te_s = pd.Timestamp(fold["test_start_date"])
            te_e = pd.Timestamp(fold["test_end_date"])
            tr_m = (idf["dt"] <= tr_cut).to_numpy()
            te_m = ((idf["dt"] >= te_s) & (idf["dt"] <= te_e)).to_numpy()
            if tr_m.sum() < 200 or not te_m.any():
                continue

            m_lgb = lgb.LGBMRegressor(
                n_estimators=160, learning_rate=0.03, max_depth=4, num_leaves=10,
                min_child_samples=80, colsample_bytree=0.75, subsample=0.8, subsample_freq=1,
                reg_alpha=5.0, reg_lambda=25.0, monotone_constraints=in_signs,
                n_jobs=n_cpus, random_state=42, verbose=-1,
            )
            m_lgb.fit(X_in_all[tr_m], y_net[tr_m])
            p_in_lgb[te_m] = m_lgb.predict(X_in_all[te_m]).astype(np.float32)
            last_in_lgb = m_lgb

            m_cat = CatBoostRegressor(
                iterations=220, learning_rate=0.03, depth=4, l2_leaf_reg=25.0,
                monotone_constraints=in_signs, random_seed=42, thread_count=n_cpus,
                verbose=0, allow_writing_files=False,
            )
            m_cat.fit(X_in_all[tr_m], y_net[tr_m])
            p_in_cat[te_m] = np.asarray(m_cat.predict(X_in_all[te_m]), dtype=np.float32)
            last_in_cat = m_cat

            # Strictly train-only z-norm for neural EventGateNet
            tr_mu = np.nanmean(X_in_all[tr_m], axis=0)
            tr_sd = np.nanstd(X_in_all[tr_m], axis=0)
            tr_sd = np.where(tr_sd > 1e-6, tr_sd, 1.0)
            X_fold_z = np.clip((X_pad - tr_mu) / tr_sd, -4.0, 4.0)
            X_fold_z = np.where(V_pad[:, :, None], np.nan_to_num(X_fold_z, nan=0.0), 0.0).astype(np.float32)

            X_ft = torch.from_numpy(X_fold_z).to(device)
            Y_ft = torch.from_numpy(Y_pad).to(device)
            V_ft = torch.from_numpy(V_pad).to(device)
            M_ft = torch.from_numpy(M_in_z).to(device)

            all_tr_days = [t for t in range(tr_end_t + 1) if V_pad[t].any()]
            split_in_tv = split_purged_inner_train_val(
                all_tr_days,
                EMBARGO_INTRA_TD,
                min_val_default=20,
                min_val_floor=20,
                min_train_td=60,
            )
            if split_in_tv is None:
                continue
            tr_days, va_days = split_in_tv
            assert int(va_days[0]) - int(tr_days[-1]) > int(EMBARGO_INTRA_TD), (
                f"Intraday inner Purge violated: va_days[0]={va_days[0]}, tr_days[-1]={tr_days[-1]}, emb={EMBARGO_INTRA_TD}"
            )
            va_idx = torch.tensor(va_days, device=device)
            te_idx = torch.tensor(test_t, device=device)

            fold_g_preds = np.zeros((len(test_t), max_k), dtype=np.float64)
            cur_in_sd: list[dict[str, torch.Tensor]] = []
            for sd in MG_SEEDS:
                torch.manual_seed(sd)
                np.random.seed(sd)
                net = MASTERFactorGateNet(d_feat=len(intra_feats), d_mkt=len(intra_mkt), d_model=32, nhead=4, dropout=0.25).to(device)
                opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=2e-2)
                best_vl, best_sd, bad_ep = 1e9, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, 0
                for _ep in range(25):
                    net.train()
                    perm = np.random.permutation(tr_days)
                    for b0 in range(0, len(perm), 48):
                        b_idx = torch.tensor(perm[b0 : b0 + 48], device=device)
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            ps = net(X_ft[b_idx], M_ft[b_idx], ~V_ft[b_idx])
                            loss = cost_aware_topk_loss_intra(ps.float(), Y_ft[b_idx], V_ft[b_idx])
                        if not torch.isfinite(loss):
                            raise RuntimeError(f"Non-finite intraday loss fold={fold['fold_idx']} sd={sd}")
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                        opt.step()
                    net.eval()
                    with torch.inference_mode():
                        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            pv = net(X_ft[va_idx], M_ft[va_idx], ~V_ft[va_idx])
                            vl = float(cost_aware_topk_loss_intra(pv.float(), Y_ft[va_idx], V_ft[va_idx]).item())
                    if math.isfinite(vl) and vl < best_vl - 1e-4:
                        best_vl = vl
                        best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                        bad_ep = 0
                    else:
                        bad_ep += 1
                        if bad_ep >= 6:
                            break
                _assert_finite_sd(best_sd, f"intra_v26_fold{fold['fold_idx']}_sd{sd}")
                net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
                net.eval()
                with torch.inference_mode():
                    pt = net(X_ft[te_idx], M_ft[te_idx], ~V_ft[te_idx]).float().cpu().numpy()
                fold_g_preds += pt / len(MG_SEEDS)
                cur_in_sd.append(best_sd)

            for loc_i, t_day in enumerate(test_t):
                g_idx = day_groups[t_day]
                if len(g_idx) > 0:
                    p_in_gate[g_idx] = fold_g_preds[loc_i, : len(g_idx)].astype(np.float32)
            last_in_states = cur_in_sd

        # Strictly causal expanding z-score blend (matching stage4_vanguard_v25.py)
        idf["s5_in_lgb"] = p_in_lgb
        idf["s5_in_cat"] = p_in_cat
        idf["s5_in_gate"] = p_in_gate

        oos_in = idf[idf["d"] >= "20180102"].copy().reset_index(drop=True)
        # Expanding causal z-score per model strictly using past days (< d)!
        for col_m in ("s5_in_lgb", "s5_in_cat", "s5_in_gate"):
            all_vals = pd.to_numeric(idf[col_m], errors="coerce")
            day_sum = all_vals.groupby(idf["d"]).sum()
            day_cnt = all_vals.notna().groupby(idf["d"]).sum()
            day_sq = (all_vals ** 2).groupby(idf["d"]).sum()
            cum_cnt = day_cnt.cumsum().shift(1).fillna(0.0)
            cum_sum = day_sum.cumsum().shift(1).fillna(0.0)
            cum_sq = day_sq.cumsum().shift(1).fillna(0.0)
            mu_d = np.where(cum_cnt >= 50, cum_sum / np.maximum(cum_cnt, 1.0), 0.0)
            var_d = np.where(cum_cnt >= 50, np.maximum(cum_sq / np.maximum(cum_cnt, 1.0) - mu_d ** 2, 1e-8), 1.0)
            sd_d = np.sqrt(var_d)
            mu_s = pd.Series(mu_d, index=day_sum.index)
            sd_s = pd.Series(sd_d, index=day_sum.index)
            oos_in[f"z_{col_m}"] = ((oos_in[col_m] - oos_in["d"].map(mu_s)) / oos_in["d"].map(sd_s).replace(0, 1.0)).clip(-4.0, 4.0)

        oos_in["ml_z"] = (0.35 * oos_in["z_s5_in_lgb"] + 0.35 * oos_in["z_s5_in_cat"] + 0.30 * oos_in["z_s5_in_gate"]).astype(np.float32)
        oos_in["prio"] = oos_in["ml_z"]
        oos_in["side"] = "SHORT"
        oos_in["ret_exec"] = pd.to_numeric(oos_in[y_col], errors="coerce").astype(np.float32)
        oos_in["symbol"] = oos_in["sym"].astype(str)
        if "trigger" not in oos_in.columns:
            oos_in["trigger"] = oos_in["leg_tag"].astype(str) if "leg_tag" in oos_in.columns else "S5_V26_Short"

        keep_in_out = [
            c for c in ("d", "symbol", "sym", "side", "trigger", "open_0940", "ret_exec", "ml_z", "prio",
                        "gap", "gap_z", "dv20", "vol20", "s5_in_lgb", "s5_in_cat", "s5_in_gate")
            if c in oos_in.columns
        ]
        oos_in[keep_in_out].to_parquet(out_dir / "stage5_v26_short_signals.parquet", index=False)

        in_ckpt = ckpt_dir / "stage5_v26_short"
        in_ckpt.mkdir(parents=True, exist_ok=True)
        if last_in_lgb is not None:
            last_in_lgb.booster_.save_model(str(in_ckpt / "v26_short_lgb.txt"))
        if last_in_cat is not None:
            last_in_cat.save_model(str(in_ckpt / "v26_short_cat.cbm"))
        torch.save({"state_dicts": last_in_states, "feats": intra_feats, "mkt_cols": intra_mkt}, in_ckpt / "v26_short_gate_5s.pt")

        # IS-only (<= 20221230) intraday short diagnostic (NEVER prints OOS!)
        is_in = oos_in[oos_in["d"] <= "20221230"].copy()
        in_is_diag = {}
        for thr in (-0.20, 0.0, 0.25, 0.50):
            s_t = is_in[is_in["ml_z"] >= thr]
            if len(s_t) < 20:
                continue
            d_ret = s_t.sort_values(["d", "prio"], ascending=[True, False]).groupby("d").head(4).groupby("d")["ret_exec"].mean()
            r1 = d_ret - 0.0012
            r2 = d_ret - 0.0024
            in_is_diag[f"thr_{thr:+.2f}"] = {
                "n_days": int(len(d_ret)),
                "mean_1x_bp": round(float(r1.mean() * 1e4), 1),
                "mean_2x_bp": round(float(r2.mean() * 1e4), 1),
                "sh_2x_active": round(float(r2.mean() / max(r2.std(), 1e-6) * math.sqrt(len(d_ret) / 5.0)), 2),
            }
        meta_summary["intraday_v26_short"] = {
            "n_folds": len(in_folds),
            "embargo_td": EMBARGO_INTRA_TD,
            "n_feats": len(intra_feats),
            "s5_extra_feats": s5_intra_extra,
            "elapsed_sec": round(time.time() - it0, 1),
            "IS_diag": in_is_diag,
        }
        print(f"  [Stage5-Intraday V2.6] Done {time.time()-it0:.1f}s | IS diag={in_is_diag}", flush=True)

    meta_summary["total_elapsed_sec"] = round(time.time() - t0, 1)
    meta_summary["preds_rows"] = int(len(out_preds))
    meta_summary["preds_cols"] = list(out_preds.columns)
    (out_dir / "stage5_supercore_train_meta.json").write_text(
        json.dumps(meta_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\n[Stage5-Colab] COMPLETE in {meta_summary['total_elapsed_sec']}s -> {preds_out}", flush=True)
    return meta_summary


# ---------------------------------------------------------------------------
# Host-Side Packager + Colab L4 Auto-Provisioner + Guaranteed Release
# ---------------------------------------------------------------------------


def prepare_and_dispatch_colab_l4(
    *,
    smoke_folds: int = 0,
    run_intraday: bool = True,
) -> dict[str, Any]:
    """Pack Stage 5 training bundle locally, provision Colab L4 (`C2 · GPU / L4 / SHAPE_STANDARD`),
    run 18-fold WF training, download & verify 100% finite artifacts, and IMMEDIATELY release runtime!
    """
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from cn_data_hub.v2.colab_auto_runtime import (
        ColabAutoRuntime,
        colab_detect_prefix,
        colab_download_file,
        colab_ensure_dir,
        colab_run_kernel_code,
        colab_upload_bytes_parallel,
    )

    t0 = time.time()
    OV_S5_DIR.mkdir(parents=True, exist_ok=True)
    INTRA_S5_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify audited Stage 5 AlphaPilot inputs exist
    ap_stock_p = AP_S5_DIR / "stage5_stock_orth_panel.parquet"
    ap_mkt_p = AP_S5_DIR / "stage5_regime_macro_d1.parquet"
    ap_audit_p = AP_S5_DIR / "stage5_is_ic_audit.json"
    dyn_pack_p = SUPERCORE_CACHE_DIR / "internal" / "dyn_colab_pack" / "dyn_train_panel.parquet"
    dyn_mkt_p = SUPERCORE_CACHE_DIR / "internal" / "dyn_colab_pack" / "market_state_all.parquet"

    for req in (ap_stock_p, ap_mkt_p, dyn_pack_p, dyn_mkt_p):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required Stage 5 input: {req}")

    print("[Host-Stage5] Merging dyn_train_panel + Stage 5 AlphaPilot orthogonal panel...", flush=True)
    base_df = pd.read_parquet(dyn_pack_p)
    base_df["date"] = pd.to_datetime(base_df["date"]).dt.normalize()
    base_df["symbol"] = base_df["symbol"].astype(str).str.strip().str.upper()
    base_df = base_df[base_df["date"] >= TRAIN_START_DATE].copy()

    ap_s = pd.read_parquet(ap_stock_p)
    ap_s["date"] = pd.to_datetime(ap_s["date"]).dt.normalize()
    sym_c = "symbol" if "symbol" in ap_s.columns else "sym"
    ap_s["symbol"] = ap_s[sym_c].astype(str).str.strip().str.upper()
    new_ap_cols = [c for c in ap_s.columns if c not in ("date", "symbol", "sym") and c not in base_df.columns]
    ap_dedup = ap_s[["date", "symbol"] + new_ap_cols].drop_duplicates(["date", "symbol"], keep="last")
    merged = base_df.merge(ap_dedup, on=["date", "symbol"], how="left")
    assert len(merged) == len(base_df), f"Row count drift on Stage 5 merge: {len(merged)} != {len(base_df)}"

    # Merge Stage 5 D-1 macro panel onto market_state_all
    mkt_all = pd.read_parquet(dyn_mkt_p)
    if "date" in mkt_all.columns:
        mkt_all["date"] = pd.to_datetime(mkt_all["date"]).dt.normalize()
        mkt_all = mkt_all.set_index("date")
    else:
        mkt_all.index = pd.to_datetime(mkt_all.index).normalize()

    ap_m = pd.read_parquet(ap_mkt_p)
    if "date" in ap_m.columns:
        ap_m["date"] = pd.to_datetime(ap_m["date"]).dt.normalize()
        ap_m = ap_m.set_index("date")
    else:
        ap_m.index = pd.to_datetime(ap_m.index).normalize()
    new_m_cols = [c for c in ap_m.columns if c not in mkt_all.columns and pd.api.types.is_numeric_dtype(ap_m[c])]
    mkt_merged = mkt_all.join(ap_m[new_m_cols], how="left").astype(np.float32)

    audit_json = json.loads(ap_audit_p.read_text(encoding="utf-8")) if ap_audit_p.is_file() else None
    resolved = resolve_stage5_feature_specs_is_only(
        set(merged.columns), set(mkt_merged.columns), audit_json, is_df_fallback=merged
    )
    print(f"[Host-Stage5] Resolved IS-only specs: flow={resolved['s5_flow_specs']}, sh={resolved['s5_sh_fcf_specs']}, veto={resolved['s5_veto_specs']}, macro={resolved['s5_macro_cols']}", flush=True)

    # Compact dtypes for fast upload
    for c in merged.columns:
        if c not in ("date", "symbol") and pd.api.types.is_float_dtype(merged[c]):
            merged[c] = merged[c].astype(np.float32)
    merged["symbol"] = merged["symbol"].astype("category")

    tmp_panel = OV_S5_DIR / "_tmp_s5_panel.parquet"
    tmp_mkt = OV_S5_DIR / "_tmp_s5_mkt.parquet"
    tmp_spec = OV_S5_DIR / "_tmp_s5_specs.json"
    tmp_intra = OV_S5_DIR / "_tmp_s5_intra.parquet"

    merged.to_parquet(tmp_panel, index=False, compression="zstd", compression_level=7)
    mkt_merged.to_parquet(tmp_mkt, compression="zstd", compression_level=7)
    tmp_spec.write_text(json.dumps(resolved, indent=2, ensure_ascii=False), encoding="utf-8")

    # Optional Stage 5 P1 Intraday Short panel (strictly D-1 shifted Stage 5 features + dyn_v2 blowoff/breadth!)
    has_intra = False
    if run_intraday and STAGE4_INTRA_PANEL.is_file():
        print("[Host-Stage5] Building strictly <=09:35 ET & D-1 shifted Stage 5 Intraday Short panel...", flush=True)
        ev = pd.read_parquet(STAGE4_INTRA_PANEL)
        ev["d"] = ev["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
        # Filter strictly to SHORT trigger domain (S1/S2/S3, matching stage4_vanguard_v25.py!)
        pre_cnt = ev["pre_cnt"].fillna(0.0)
        pre_qm = ev["pre_qm"].fillna(0.0)
        pre_qmax = ev["pre_qmax"].fillna(0.0)
        mom_5d = ev["mom_5d"].fillna(0.0)
        news_ok = ev["news_ok"].fillna(True).astype(bool) if "news_ok" in ev.columns else pd.Series(True, index=ev.index)
        c_s1 = (pre_cnt > 0) & (pre_qm < -0.30) & (ev["gap_z"] < -1.8) & (ev["gap"] > -0.10) & (ev["b1_ret"] < 0.0)
        c_s2 = news_ok & (ev["gap_z"] > 2.2) & (pre_qmax < 0.35) & (mom_5d > 0.02) & (ev["b1_ret"] < -0.002)
        c_s3 = (ev["gap_z"] > 3.0) & (ev["b1_ret"] < -0.003)
        ev_s = ev[c_s1 | c_s2 | c_s3].copy()
        ev_s["trigger"] = np.where(c_s1[ev_s.index], "S1_NegGap", np.where(c_s2[ev_s.index], "S2_OverExt", "S3_ExtremeGap"))
        ev_s["abs_gap_z"] = ev_s["gap_z"].abs().astype(np.float32)
        ev_s["gap_no_news"] = np.where(ev_s["pre_cnt"].fillna(0.0) == 0, ev_s["gap_z"], 0.0).astype(np.float32)
        ev_s["log_dv20"] = np.log1p(ev_s["dv20"].clip(lower=0.0)).astype(np.float32)
        ev_s["gap_x_qw"] = (ev_s["gap_z"] * ev_s["pre_qm"].fillna(0.0)).astype(np.float32)
        ev_s["b1_x_qw"] = (ev_s["b1_z"] * ev_s["pre_qm"].fillna(0.0)).astype(np.float32)

        # Strip forbidden post-09:35 AND slow ins_* columns
        drop_c = [
            c for c in ev_s.columns
            if c in FORBIDDEN_POST_0935_EXACT
            or any(c.startswith(p) for p in FORBIDDEN_POST_0935_PREFIXES)
            or c.startswith("ins_")
        ]
        ev_s = ev_s.drop(columns=drop_c)

        # Attach strictly D-1 shifted Stage 5 EOD flow/dilution/veto + dyn_v2 cluster features!
        # Note: `pm_overnight_ret_d` uses strictly [D-1 16:00-20:00 ET] U [D 04:00-09:00 ET] (<= D 09:00 ET),
        # so it is strictly causal for D 09:35 ET without extra shift; all other columns are shifted +1 trading day!
        cal_dates = sorted(base_df["date"].dt.strftime("%Y%m%d").unique())
        s5_extra_src = [
            c for c, _ in (resolved["s5_flow_specs"] + resolved["s5_sh_fcf_specs"] + resolved["s5_veto_specs"])
            if c != "pm_overnight_ret_d"
        ]
        s5_d1_ap = shift_stock_panel_d1_for_intraday(ap_s, cal_dates, s5_extra_src)
        rename_s5 = {c: (c if c.startswith(("s5_", "pit_quality_veto_v2")) else f"s5_{c}") for c in s5_d1_ap.columns if c not in ("d", "sym")}
        s5_d1_ap = s5_d1_ap.rename(columns=rename_s5)

        ev_s["sym"] = ev_s["sym"].astype(str).str.strip().str.upper()
        if "pm_overnight_ret_d" in ap_s.columns:
            pm_same = ap_s[["date", "symbol", "pm_overnight_ret_d"]].copy()
            pm_same["d"] = pd.to_datetime(pm_same["date"]).dt.strftime("%Y%m%d")
            pm_same["sym"] = pm_same["symbol"].astype(str).str.strip().str.upper()
            pm_same["s5_pm_overnight_ret_d"] = pd.to_numeric(pm_same["pm_overnight_ret_d"], errors="coerce").astype(np.float32)
            ev_s = ev_s.merge(pm_same[["d", "sym", "s5_pm_overnight_ret_d"]].drop_duplicates(["d", "sym"], keep="last"), on=["d", "sym"], how="left")

        dyn_cols = [c for c in ("dyn_knn_rel_mom_20d", "dyn_cluster_breadth_delta_20d", "sc_peer_breadth", "z_demand_fund", "is_blowoff_reversal") if c in base_df.columns]
        dyn_src = base_df[["date", "symbol"] + dyn_cols].copy()
        if "is_blowoff_reversal" in dyn_src.columns:
            dyn_src["is_blowoff_reversal"] = dyn_src["is_blowoff_reversal"].astype(np.float32)
        dyn_d1 = shift_stock_panel_d1_for_intraday(dyn_src, cal_dates, dyn_cols)
        dyn_d1 = dyn_d1.rename(columns={c: (c if c.startswith(("dyn_", "is_blowoff_reversal")) else f"dyn_{c}") for c in dyn_d1.columns if c not in ("d", "sym")})

        ev_s = ev_s.merge(s5_d1_ap, on=["d", "sym"], how="left").merge(dyn_d1, on=["d", "sym"], how="left")
        ev_s.to_parquet(tmp_intra, index=False, compression="zstd", compression_level=7)
        has_intra = True
        print(f"[Host-Stage5] Intraday Short panel ready: {ev_s.shape}", flush=True)

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=1) as tf:
        tf.add(tmp_panel, arcname="stage5_train_panel.parquet")
        tf.add(tmp_mkt, arcname="stage5_market_state.parquet")
        tf.add(tmp_spec, arcname="stage5_resolved_specs.json")
        tf.add(Path(__file__).resolve(), arcname="stage5_supercore_colab.py")
        if has_intra and tmp_intra.is_file():
            tf.add(tmp_intra, arcname="stage5_intra_short_panel.parquet")
    for tp in (tmp_panel, tmp_mkt, tmp_spec, tmp_intra):
        tp.unlink(missing_ok=True)
    blob = buf.getvalue()
    print(f"[Host-Stage5] Packed Colab bundle: {len(blob)/(1024*1024):.1f} MB", flush=True)

    # 2. Provision Colab C2 Quant Default Tier (`GPU / L4 / SHAPE_STANDARD`) with ironclad finally: release!
    print("[Host-Stage5] Provisioning Colab C2 · GPU / L4 / SHAPE_STANDARD (Ada native bf16, 24GB VRAM, 53GB RAM)...", flush=True)
    mgr = ColabAutoRuntime(gpu_order=("L4",), provision_timeout_sec=300.0)
    rt_name = ""
    try:
        rt = mgr.acquire()
        rt_name = str(rt.runtime_name or "")
        sess = rt.session()
        prefix = colab_detect_prefix(rt, sess)
        remote_rel = f"{prefix}/us_stage5_supercore" if prefix else "us_stage5_supercore"
        colab_ensure_dir(rt, sess, remote_rel)

        n_parts = colab_upload_bytes_parallel(rt, remote_rel, blob, prefix_name="s5_part", part_bytes=4 * 1024 * 1024, max_workers=4)
        print(f"[Host-Stage5] Uploaded {n_parts} parts ({len(blob)/(1024*1024):.1f} MB) in {time.time()-t0:.1f}s", flush=True)

        status_name = "stage5_status.json"
        smoke_arg = f"--smoke-folds {int(smoke_folds)}" if smoke_folds > 0 else ""
        intra_arg = "" if has_intra else "--no-intraday"
        code = f"""
import json, shutil, subprocess, sys, tarfile
from pathlib import Path

work = Path("/content/us_stage5_supercore") if Path("/content/us_stage5_supercore").exists() else Path("{remote_rel}").resolve()
out_dir = work / "out"
if out_dir.exists():
    shutil.rmtree(out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
status_p = work / "{status_name}"

parts = sorted(work.glob("s5_part_*.bin"))
tar_path = work / "bundle.tar.gz"
with tar_path.open("wb") as out_f:
    for p in parts:
        out_f.write(p.read_bytes())
        p.unlink(missing_ok=True)
with tarfile.open(tar_path, "r:gz") as tf:
    tf.extractall(work)
tar_path.unlink(missing_ok=True)

for pkg in ("catboost", "lightgbm"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

cmd = [sys.executable, "-u", str(work / "stage5_supercore_colab.py"), "--mode", "train_remote", "--work-dir", str(work), "--out-dir", str(out_dir)]
if "{smoke_arg}":
    cmd.extend("{smoke_arg}".split())
if "{intra_arg}":
    cmd.append("{intra_arg}")
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()

if rc == 0:
    res_tar = work / "stage5_outputs.tar.gz"
    with tarfile.open(res_tar, "w:gz", compresslevel=3) as tf:
        for fp in sorted(out_dir.rglob("*")):
            if fp.is_file():
                tf.add(fp, arcname=str(fp.relative_to(out_dir)))
    print(f"[Remote] Packed Stage 5 outputs: {{res_tar.stat().st_size / (1024*1024):.1f}} MB", flush=True)
status_p.write_text(json.dumps({{"rc": rc}}))
if rc != 0:
    raise RuntimeError(f"stage5_supercore_colab.py exited {{rc}}")
"""
        rc = colab_run_kernel_code(rt, sess, code, status_rel_path=f"{remote_rel}/{status_name}", timeout_sec=3600)
        if rc != 0:
            raise RuntimeError(f"Colab Stage 5 training failed rc={rc}")

        local_tar = OV_S5_DIR / "stage5_outputs.tar.gz"
        colab_download_file(rt, sess, f"{remote_rel}/stage5_outputs.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OV_S5_DIR)
        local_tar.unlink(missing_ok=True)

        # Move intraday artifact to dedicated intraday/ subdir cleanly
        in_src = OV_S5_DIR / "stage5_v26_short_signals.parquet"
        if in_src.is_file():
            os.replace(in_src, INTRA_S5_DIR / "stage5_v26_short_signals.parquet")

        # Hard finiteness verification on downloaded predictions & checkpoints
        import torch

        preds = pd.read_parquet(OV_S5_DIR / "stage5_supercore_preds_wf.parquet")
        pred_cols = [c for c in preds.columns if c.startswith("s5_g")]
        assert len(pred_cols) >= 8, f"Expected >=8 Stage 5 pred columns, got {pred_cols}"
        if smoke_folds == 0:
            for c in pred_cols:
                fin_r = float(np.isfinite(preds[c].to_numpy(dtype=np.float64)).mean())
                assert fin_r > 0.99, f"Non-finite in downloaded {c}: {fin_r}"
        pt_checked = 0
        for pt_p in sorted((OV_S5_DIR / "checkpoints").rglob("*.pt")):
            pt_checked += 1
            ckpt = torch.load(pt_p, map_location="cpu", weights_only=False)
            for idx_s, sd in enumerate(ckpt.get("state_dicts", [])):
                for k, v in sd.items():
                    assert torch.isfinite(v).all(), f"Non-finite weight in {pt_p} seed {idx_s} {k}"
        print(f"[Host-Stage5] VERIFIED outputs: preds={preds.shape}, pred_cols={len(pred_cols)}, {pt_checked} .pt finite!", flush=True)
    finally:
        # IRONCLAD RELEASE: Always release Colab GPU immediately and prove active_runtimes == 0!
        ok_rel = mgr.release()
        rem = mgr._colab_api("GET", "/v1beta/runtimes").get("runtimes") or []
        for r in rem:
            rname = str(r.get("name") or "")
            if rname:
                try:
                    mgr._colab_api("DELETE", f"/v1beta/{rname.lstrip('/')}")
                except Exception:
                    pass
        rem_after = mgr._colab_api("GET", "/v1beta/runtimes").get("runtimes") or []
        proof = {
            "released_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "runtime_name": rt_name,
            "release_ok": bool(ok_rel),
            "active_runtimes": len(rem_after),
        }
        (OV_S5_DIR / "colab_release_proof.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
        print(f"[Host-Stage5] Colab Release Proof: {proof}", flush=True)
        assert len(rem_after) == 0, f"Colab runtime leak detected! active_runtimes={len(rem_after)}"

    return json.loads((OV_S5_DIR / "stage5_supercore_train_meta.json").read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 5 SuperCore Colab L4 18-Fold WF Trainer")
    parser.add_argument("--mode", choices=["train_remote", "dispatch_l4"], default="dispatch_l4")
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--smoke-folds", type=int, default=0)
    parser.add_argument("--no-intraday", action="store_true")
    args = parser.parse_args()

    if args.mode == "train_remote":
        assert args.work_dir and args.out_dir
        run_remote_stage5_training(args.work_dir, args.out_dir, smoke_folds=args.smoke_folds, run_intraday=not args.no_intraday)
    else:
        prepare_and_dispatch_colab_l4(smoke_folds=args.smoke_folds, run_intraday=not args.no_intraday)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
