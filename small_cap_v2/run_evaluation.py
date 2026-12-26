"""SmallCap V2 Comprehensive Evaluation Pipeline (GBDT-only & GBDT+Deep Fusion).

Loads:
  - small_cap_cache panels + small_cap_v2 exec_aux_panels + small_cap_v2_regime
  - V1 baseline (pred_lgb_5d.parquet, pred_lgb_10d.parquet)
  - V2 GBDT OOS predictions (pred_gbdt_oof.parquet)
  - Optional V2 Deep OOS predictions (pred_deep_oof.parquet)
  - CSI300 V3+V1 & STAR daily NAV curves for Track B defensive sleeve & 3-strategy synergy

Runs 5 evaluation modules (strictly IS 2020-2022 for all model/rule selections; OOS 2023-2026 untouched):
  1. Decile monotonicity diagnostics (D1..D10 + Top5%) across Bot400 / Bot800 / Bot1500 (IS & OOS)
  2. Track A full ablation (pool, board, score blend, Cascade vs Buffer, NextOpen vs NextClose)
  3. Track B anti-stampede overlays x defensive sleeves (Cash 2% MMF / CSI300 Index / CSI300 V3+V1)
  4. 25w & 50w exact RMB integer-lot stress tests (免5 & ¥5 min, 0/20/30/50 bps slip, -20% delist haircut)
  5. 3-strategy portfolio synergy (SmallCap V2 + CSI300 V3+V1 + STAR on 2023-2026 OOS)

Writes:
  - /Users/lee/code/qlib/outputs/small_cap_v2/evaluation_results.json
  - /Users/lee/code/qlib/outputs/small_cap_v2/comparison_report.md

Usage:
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 /Users/lee/code/qlib/.venv/bin/python \\
        /Users/lee/code/qlib/small_cap_v2/run_evaluation.py
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from small_cap_v2.backtest_engine import (
    RAW_CACHE_DIR,
    V2_CACHE_DIR,
    BufferConfig,
    CascadeConfig,
    CashLotSimConfig,
    SleeveType,
    V2PanelStore,
    WeightSimConfig,
    build_buffer_weights,
    build_cascade_weights,
    build_causal_regime_frame,
    build_defensive_sleeve,
    compute_decile_diagnostics,
    compute_eligibility_masks,
    compute_metrics,
    cs_rank_pct,
    cs_zscore_panel,
    load_v2_panels,
    overlay_composite_brake_trend,
    overlay_fast_crash_brake,
    overlay_legacy_slow_ma,
    overlay_vol_target_crowding,
    pivot_flat_predictions,
    run_cash_lot_backtest,
    run_weight_backtest,
    sim_portfolio_allocator,
)

V1_MODEL_DIR = Path("/Users/lee/.qlib/models/rolling_small_cap")
OUT_DIR_DEFAULT = REPO_ROOT / "outputs" / "small_cap_v2"
CSI300_DAILY_PICKS_SUMMARY = REPO_ROOT / "outputs" / "daily_picks" / "backtest_summary.json"
STAR_SUMMARY = REPO_ROOT / "outputs" / "star_picks" / "backtest_summary.json"

IS_START = "2020-01-02"
IS_END = "2022-12-30"
OOS_START = "2023-01-03"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(obj).date())
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# External Strategy NAV Loaders (CSI300 V3+V1 & STAR)
# ---------------------------------------------------------------------------


def load_external_strategy_navs(
    csi300_summary_path: Path = CSI300_DAILY_PICKS_SUMMARY,
    star_summary_path: Path = STAR_SUMMARY,
) -> dict[str, pd.Series | None]:
    """Load CSI300 V3+V1 (2020-2026 & 2023-2026) and STAR (2023-2026) daily NAV series."""
    out: dict[str, pd.Series | None] = {
        "csi300_v3v1_full": None,
        "csi300_v3v1_oos": None,
        "star_oos": None,
    }
    from cn_limit_lab._live_signals_common import resolve_summary_window

    if csi300_summary_path.is_file():
        d = json.loads(csi300_summary_path.read_text(encoding="utf-8"))
        for prefer, key_out in [("full", "csi300_v3v1_full"), ("oos", "csi300_v3v1_oos")]:
            _, win = resolve_summary_window(d, prefer=prefer)
            ser = win.get("series", {})
            strats = ser.get("strategies", {})
            pick_key = "v3_v1_open50_top20_hold5" if "v3_v1_open50_top20_hold5" in strats else (
                "rank50_top20" if "rank50_top20" in strats else None
            )
            if pick_key is not None and "dates" in ser:
                dts = pd.to_datetime(ser["dates"])
                nav = pd.Series(strats[pick_key]["nav"], index=dts, dtype="float64", name=f"CSI300_{pick_key}")
                out[key_out] = nav.sort_index()

    if star_summary_path.is_file():
        ds = json.loads(star_summary_path.read_text(encoding="utf-8"))
        _, win_obj = resolve_summary_window(ds, prefer="oos")
        win_s = win_obj.get("strategies", {})
        pick_s = "star_dual5d_liq30_t20" if "star_dual5d_liq30_t20" in win_s else (next(iter(win_s), None))
        if pick_s is not None:
            pts = win_s[pick_s].get("series", [])
            if pts:
                dts = pd.to_datetime([x["date"] for x in pts])
                nav = pd.Series([x["nav"] for x in pts], index=dts, dtype="float64", name=f"STAR_{pick_s}")
                out["star_oos"] = nav.sort_index()

    return out


# ---------------------------------------------------------------------------
# Prediction Loading & Fusion (GBDT-Only & GBDT+Deep Graceful Support)
# ---------------------------------------------------------------------------


def _zscore_blend(
    panels_list: list[tuple[pd.DataFrame, float]],
    mask: pd.DataFrame,
    clip: float = 3.0,
) -> pd.DataFrame:
    """Weighted cross-sectional z-score blend strictly per date inside `mask`."""
    total: pd.DataFrame | None = None
    w_sum = 0.0
    for df, w in panels_list:
        z = cs_zscore_panel(df, mask=mask, clip=clip).fillna(0.0)
        part = z * float(w)
        total = part if total is None else (total + part)
        w_sum += float(w)
    assert total is not None and w_sum > 0
    return (total / w_sum).where(mask)


def load_all_signals(
    panels: V2PanelStore,
    masks: dict[str, pd.DataFrame],
    v1_dir: Path,
    v2_cache_dir: Path,
    gbdt_only: bool = False,
    v1_only: bool = False,
) -> dict[str, Any]:
    """Load V1, V2 GBDT, and optional V2 Deep predictions into aligned (cal x codes) score panels."""
    cal = panels.cal
    codes = panels.codes
    univ_mask = masks["tradable"]

    signals: dict[str, pd.DataFrame] = {}
    meta: dict[str, Any] = {
        "mode": "v1_only" if v1_only else "gbdt_only",
        "v1_loaded": False,
        "gbdt_loaded": False,
        "deep_loaded": False,
        "gbdt_cols": [],
        "deep_cols": [],
    }

    # 1) V1 baseline predictions (wide DataFrames)
    p5_path = v1_dir / "pred_lgb_5d.parquet"
    p10_path = v1_dir / "pred_lgb_10d.parquet"
    if p5_path.is_file():
        p5 = pd.read_parquet(p5_path).reindex(index=cal, columns=codes).astype("float32")
        signals["v1_lgb_5d"] = p5
        meta["v1_loaded"] = True
        if p10_path.is_file():
            p10 = pd.read_parquet(p10_path).reindex(index=cal, columns=codes).astype("float32")
            signals["v1_lgb_10d"] = p10
            signals["v1_blend"] = (
                0.5 * cs_rank_pct(p5, univ_mask).fillna(0.5)
                + 0.5 * cs_rank_pct(p10, univ_mask).fillna(0.5)
            ).where(p5.notna() | p10.notna())
        else:
            signals["v1_blend"] = p5

    if v1_only:
        if "v1_blend" not in signals:
            raise FileNotFoundError(f"V1 predictions not found in {v1_dir}")
        signals["v2_primary_open"] = signals["v1_blend"]
        signals["v2_primary_szneut"] = signals["v1_blend"]
        return {"signals": signals, "meta": meta}

    # 2) V2 GBDT OOS predictions
    gbdt_path = v2_cache_dir / "pred_gbdt_oof.parquet"
    if not gbdt_path.is_file():
        raise FileNotFoundError(
            f"Missing V2 GBDT OOS predictions at {gbdt_path}. "
            "Run train_gbdt.py (or pass --v1-only for dry-run)."
        )
    gdf = pd.read_parquet(gbdt_path)
    want_gbdt = [
        "lgb_open_1d",
        "lgb_open_3d",
        "lgb_open_5d",
        "lgb_szneut_3d",
        "lgb_rank_3d",
        "cat_open_3d",
        "cat_szneut_3d",
        "gbdt_open_blend",
        "gbdt_szneut_blend",
    ]
    avail_gbdt = [c for c in want_gbdt if c in gdf.columns]
    for col in avail_gbdt:
        signals[col] = pivot_flat_predictions(gdf, col, cal, codes)
    meta["gbdt_loaded"] = True
    meta["gbdt_cols"] = avail_gbdt

    # Ensure gbdt_open_blend & gbdt_szneut_blend exist even if subset trained
    if "gbdt_open_blend" not in signals:
        open_cands = [signals[c] for c in ("lgb_open_1d", "lgb_open_3d", "lgb_open_5d", "lgb_rank_3d", "cat_open_3d") if c in signals]
        if not open_cands:
            raise ValueError(f"No open-target GBDT columns found in {gbdt_path}; got {list(gdf.columns)}")
        signals["gbdt_open_blend"] = _zscore_blend([(df, 1.0) for df in open_cands], univ_mask)
    if "gbdt_szneut_blend" not in signals:
        sz_cands = [signals[c] for c in ("lgb_szneut_3d", "lgb_rank_3d", "cat_szneut_3d") if c in signals]
        if sz_cands:
            signals["gbdt_szneut_blend"] = _zscore_blend([(df, 1.0) for df in sz_cands], univ_mask)
        else:
            signals["gbdt_szneut_blend"] = signals["gbdt_open_blend"]

    # Clean GBDT blends excluding lgb_rank_3d (equal z-score mean of LGB + CatBoost)
    if "lgb_open_3d" in signals and "cat_open_3d" in signals:
        signals["gbdt_clean_open"] = _zscore_blend(
            [(signals["lgb_open_3d"], 0.5), (signals["cat_open_3d"], 0.5)], univ_mask
        )
    if "lgb_szneut_3d" in signals and "cat_szneut_3d" in signals:
        signals["gbdt_clean_szneut"] = _zscore_blend(
            [(signals["lgb_szneut_3d"], 0.5), (signals["cat_szneut_3d"], 0.5)], univ_mask
        )

    # Select clean GBDT base strictly on IS 2020-2022 Rank IC (before optional Deep fusion)
    gbdt_base_open = signals["gbdt_open_blend"]
    gbdt_base_szneut = signals["gbdt_szneut_blend"]
    if "gbdt_clean_open" in signals:
        fwd_3d_open = panels.adj_open.shift(-4) / panels.adj_open.shift(-1) - 1.0
        ic_blend = float(
            compute_decile_diagnostics(
                signals["gbdt_open_blend"], fwd_3d_open, masks["pool_bot800"], start=IS_START, end=IS_END
            ).get("ic_mean", -1e9)
        )
        ic_clean = float(
            compute_decile_diagnostics(
                signals["gbdt_clean_open"], fwd_3d_open, masks["pool_bot800"], start=IS_START, end=IS_END
            ).get("ic_mean", -1e9)
        )
        use_clean = ic_clean > ic_blend
        meta["gbdt_is_primary_selection"] = {
            "selected": "gbdt_clean_open" if use_clean else "gbdt_open_blend",
            "is_ic_bot800_3d_open": {"gbdt_open_blend": ic_blend, "gbdt_clean_open": ic_clean},
        }
        if use_clean:
            gbdt_base_open = signals["gbdt_clean_open"]
            if "gbdt_clean_szneut" in signals:
                gbdt_base_szneut = signals["gbdt_clean_szneut"]

    # 3) Optional V2 Deep OOS predictions
    deep_path = v2_cache_dir / "pred_deep_oof.parquet"
    if (not gbdt_only) and deep_path.is_file():
        ddf = pd.read_parquet(deep_path)
        want_deep = [
            "master_open",
            "master_szneut",
            "gru_open",
            "gru_szneut",
            "deep_open_blend",
            "deep_szneut_blend",
        ]
        avail_deep = [c for c in want_deep if c in ddf.columns]
        if avail_deep:
            for col in avail_deep:
                signals[col] = pivot_flat_predictions(ddf, col, cal, codes)
            meta["deep_loaded"] = True
            meta["deep_cols"] = avail_deep
            meta["mode"] = "gbdt_plus_deep_fusion"

            if "deep_open_blend" not in signals:
                d_open = [signals[c] for c in ("master_open", "gru_open") if c in signals]
                if d_open:
                    signals["deep_open_blend"] = _zscore_blend([(df, 1.0) for df in d_open], univ_mask)
            if "deep_szneut_blend" not in signals:
                d_sz = [signals[c] for c in ("master_szneut", "gru_szneut") if c in signals]
                if d_sz:
                    signals["deep_szneut_blend"] = _zscore_blend([(df, 1.0) for df in d_sz], univ_mask)
                elif "deep_open_blend" in signals:
                    signals["deep_szneut_blend"] = signals["deep_open_blend"]

            # Build candidate GBDT+Deep fusions (using IS-selected clean GBDT base; weights validated strictly on IS 2020-2022!)
            if "deep_open_blend" in signals:
                for w_g, w_d, tag in [(0.7, 0.3, "70_30"), (0.5, 0.5, "50_50"), (0.3, 0.7, "30_70")]:
                    signals[f"v2_fusion_open_{tag}"] = _zscore_blend(
                        [(gbdt_base_open, w_g), (signals["deep_open_blend"], w_d)],
                        univ_mask,
                    )
                    signals[f"v2_fusion_szneut_{tag}"] = _zscore_blend(
                        [(gbdt_base_szneut, w_g), (signals["deep_szneut_blend"], w_d)],
                        univ_mask,
                    )

                # Select GBDT/Deep fusion weight strictly by IS 2020-2022 Rank IC on Bot800 y_3d_open
                fwd_3d_open = panels.adj_open.shift(-4) / panels.adj_open.shift(-1) - 1.0
                best_tag = "50_50"
                best_ic = -1e9
                fusion_is_audit: dict[str, float] = {}
                for tag in ("70_30", "50_50", "30_70"):
                    d_is = compute_decile_diagnostics(
                        signals[f"v2_fusion_open_{tag}"], fwd_3d_open, masks["pool_bot800"], start=IS_START, end=IS_END
                    )
                    ic_val = float(d_is.get("ic_mean", -1e9))
                    fusion_is_audit[tag] = ic_val
                    if ic_val > best_ic:
                        best_ic = ic_val
                        best_tag = tag
                # Also compare pure GBDT base on IS
                d_gbdt_is = compute_decile_diagnostics(
                    gbdt_base_open, fwd_3d_open, masks["pool_bot800"], start=IS_START, end=IS_END
                )
                fusion_is_audit["gbdt_base"] = float(d_gbdt_is.get("ic_mean", -1e9))
                meta["fusion_is_selection"] = {
                    "selected_tag": best_tag,
                    "is_ic_bot800_3d_open": fusion_is_audit,
                }
                signals["v2_fusion_open"] = signals[f"v2_fusion_open_{best_tag}"]
                signals["v2_fusion_szneut"] = signals[f"v2_fusion_szneut_{best_tag}"]
                signals["v2_primary_open"] = signals["v2_fusion_open"]
                signals["v2_primary_szneut"] = signals["v2_fusion_szneut"]

    if "v2_primary_open" not in signals:
        signals["v2_primary_open"] = gbdt_base_open
        signals["v2_primary_szneut"] = gbdt_base_szneut

    return {"signals": signals, "meta": meta}


# ---------------------------------------------------------------------------
# Section 1: Decile Monotonicity Diagnostics
# ---------------------------------------------------------------------------


def run_decile_section(
    panels: V2PanelStore,
    masks: dict[str, pd.DataFrame],
    signals: dict[str, pd.DataFrame],
    end_date: str,
) -> dict[str, Any]:
    """Compute D1..D10 + Top5% monotonicity across Bot400 / Bot800 / Bot1500 for IS & OOS."""
    fwd_3d_open = panels.adj_open.shift(-4) / panels.adj_open.shift(-1) - 1.0
    fwd_5d_open = panels.adj_open.shift(-6) / panels.adj_open.shift(-1) - 1.0

    sig_order = [
        "v1_lgb_5d",
        "v1_blend",
        "lgb_open_3d",
        "lgb_szneut_3d",
        "lgb_rank_3d",
        "cat_open_3d",
        "cat_szneut_3d",
        "gbdt_clean_open",
        "gbdt_clean_szneut",
        "gbdt_open_blend",
        "gbdt_szneut_blend",
        "master_open",
        "gru_open",
        "deep_open_blend",
        "v2_fusion_open",
        "v2_fusion_szneut",
    ]
    eval_sigs = [s for s in sig_order if s in signals]
    pools = {
        "Bot400": masks["pool_bot400"],
        "Bot800": masks["pool_bot800"],
        "Bot1500": masks["pool_bot1500"],
    }
    windows = {
        "IS_2020_2022": (IS_START, IS_END),
        "OOS_2023_2026": (OOS_START, end_date),
    }

    res: dict[str, Any] = {"target_3d_open": {}, "target_5d_open": {}}
    for tgt_key, fwd_df in [("target_3d_open", fwd_3d_open), ("target_5d_open", fwd_5d_open)]:
        for p_name, p_mask in pools.items():
            res[tgt_key][p_name] = {}
            for w_name, (sd, ed) in windows.items():
                res[tgt_key][p_name][w_name] = {}
                for s_name in eval_sigs:
                    res[tgt_key][p_name][w_name][s_name] = compute_decile_diagnostics(
                        signals[s_name], fwd_df, p_mask, start=sd, end=ed
                    )
    return res


# ---------------------------------------------------------------------------
# Section 2: Track A Full Ablation
# ---------------------------------------------------------------------------


def _make_blend_score(
    kind: str,
    v2_open: pd.DataFrame,
    v2_szneut: pd.DataFrame,
    circ_mv: pd.DataFrame,
    pool_mask: pd.DataFrame,
    signals: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct (score_df, buy_elig_df) for a Track A score blend strictly per date inside pool_mask.

    Gates `buy_elig_df` on prediction availability (`notna()`) so pre-OOS warmup dates with no
    model predictions are never traded.
    """
    elig_open = (pool_mask & v2_open.notna()).fillna(False)
    elig_sz = (pool_mask & v2_szneut.notna()).fillna(False)
    rk_open = cs_rank_pct(v2_open, elig_open)
    rk_sz = cs_rank_pct(v2_szneut, elig_sz)
    rk_size_open = cs_rank_pct(-circ_mv, elig_open)
    rk_size_sz = cs_rank_pct(-circ_mv, elig_sz)

    if kind == "pure_v2_open":
        return v2_open.where(elig_open), elig_open
    if kind == "pure_v2_szneut":
        return v2_szneut.where(elig_sz), elig_sz
    if kind == "v2_open_size_70_30":
        return (0.70 * rk_open + 0.30 * rk_size_open).where(elig_open), elig_open
    if kind == "v2_open_size_50_50":
        return (0.50 * rk_open + 0.50 * rk_size_open).where(elig_open), elig_open
    if kind == "v2_open_size_20_80":
        return (0.20 * rk_open + 0.80 * rk_size_open).where(elig_open), elig_open
    if kind == "v2_szneut_size_70_30":
        return (0.70 * rk_sz + 0.30 * rk_size_sz).where(elig_sz), elig_sz
    if kind == "v2_szneut_size_50_50":
        return (0.50 * rk_sz + 0.50 * rk_size_sz).where(elig_sz), elig_sz
    if kind == "v2_szneut_size_20_80":
        return (0.20 * rk_sz + 0.80 * rk_size_sz).where(elig_sz), elig_sz
    if kind == "v2_minesweep25_size":
        return (-circ_mv).where(elig_open), (elig_open & (rk_open > 0.25))
    if kind == "v2_minesweep35_size":
        return (-circ_mv).where(elig_open), (elig_open & (rk_open > 0.35))
    if kind == "v2_minesweep45_size":
        return (-circ_mv).where(elig_open), (elig_open & (rk_open > 0.45))
    if kind == "v2_ms35_size75_szneut25":
        elig_ms = (elig_open & (rk_open > 0.35) & v2_szneut.notna()).fillna(False)
        rk_mv_ms = cs_rank_pct(-circ_mv, elig_ms)
        rk_sz_ms = cs_rank_pct(v2_szneut, elig_ms)
        return (0.75 * rk_mv_ms + 0.25 * rk_sz_ms).where(elig_ms), elig_ms

    # Named individual/clean GBDT signals & their Size-tilted variants
    if signals is not None:
        for base_sig in (
            "gbdt_open_blend",
            "gbdt_szneut_blend",
            "gbdt_clean_open",
            "gbdt_clean_szneut",
            "cat_open_3d",
            "cat_szneut_3d",
        ):
            if base_sig not in signals:
                continue
            elig_b = (pool_mask & signals[base_sig].notna()).fillna(False)
            rk_b = cs_rank_pct(signals[base_sig], elig_b)
            rk_sz_b = cs_rank_pct(-circ_mv, elig_b)
            if kind == f"pure_{base_sig}":
                return signals[base_sig].where(elig_b), elig_b
            if kind == f"{base_sig}_size_70_30":
                return (0.70 * rk_b + 0.30 * rk_sz_b).where(elig_b), elig_b
            if kind == f"{base_sig}_size_50_50":
                return (0.50 * rk_b + 0.50 * rk_sz_b).where(elig_b), elig_b
    raise ValueError(f"Unknown blend kind: {kind}")


def run_track_a_section(
    panels: V2PanelStore,
    masks: dict[str, pd.DataFrame],
    signals: dict[str, pd.DataFrame],
    start_date: str,
    end_date: str,
    quick: bool = False,
    max_is_turnover: float | None = None,
) -> dict[str, Any]:
    """Run Track A full ablation (V1 baselines, pools/boards, score blends, Cascade vs Buffer, NextOpen vs NextClose)."""
    v2_open = signals["v2_primary_open"]
    v2_szneut = signals["v2_primary_szneut"]

    out: dict[str, Any] = {
        "v1_baselines": {},
        "pool_board_ablation": {},
        "score_blend_ablation": {},
        "builder_exec_ablation": {},
        "is_selection": {},
    }
    nav_store: dict[str, pd.Series] = {}

    def _pack(bt: dict[str, Any], meta_d: dict[str, Any]) -> dict[str, Any]:
        return {
            "meta": meta_d,
            "stats": bt["stats"],
            "full": bt["metrics_full"],
            "is_2020_2022": bt["metrics_is_2020_2022"],
            "oos_2023_2026": bt["metrics_oos_2023_2026"],
        }

    # 2.1 V1 Baselines (both NextOpen and NextClose)
    if "v1_blend" in signals:
        v1_rk_400 = cs_rank_pct(signals["v1_blend"], masks["pool_bot400"]).fillna(0.5)
        w_v1_full = build_buffer_weights(
            -panels.circ_mv, masks["pool_bot400"] & (v1_rk_400 > 0.25), top_k=50, hold_buffer=150, rebal_freq=5, end_date=end_date
        )
        w_v1_k20_mc = build_buffer_weights(
            -panels.circ_mv, masks["elig_safe_mc"], top_k=20, hold_buffer=70, rebal_freq=5, end_date=end_date
        )
        for nm, w_df in [("V1_ML25_K50_Full", w_v1_full), ("V1_Safe_K20_MC", w_v1_k20_mc)]:
            for em in ("NextOpen", "NextClose"):
                bt = run_weight_backtest(
                    panels, w_df, WeightSimConfig(exec_mode=em, start_date=start_date, end_date=end_date, slip_rt_bps=30.0)
                )
                key = f"{nm}_{em}"
                out["v1_baselines"][key] = _pack(bt, {"baseline": nm, "exec_mode": em})
                nav_store[key] = bt["nav"]

    # 2.2 Universe & Board Ablation (Bot400 / Bot800 / Bot1500 x All-A vs Main+ChiNext)
    pool_specs = [
        ("Bot400_AllA", masks["pool_bot400"], masks["hold_safe"]),
        ("Bot800_AllA", masks["pool_bot800"], masks["hold_safe"]),
        ("Bot1500_AllA", masks["pool_bot1500"], masks["hold_safe"]),
        ("Bot400_MainChiNext", masks["pool_bot400_mc"], masks["hold_safe_mc"]),
        ("Bot800_MainChiNext", masks["pool_bot800_mc"], masks["hold_safe_mc"]),
        ("Bot1500_MainChiNext", masks["pool_bot1500_mc"], masks["hold_safe_mc"]),
    ]
    best_pool_is = "Bot800_AllA"
    best_pool_sharpe = -1e9
    for p_name, p_mask, h_mask in pool_specs:
        w_p = build_cascade_weights(
            v2_open, p_mask, top_k=20, n_drop=2, hold_thresh=5, hold_elig_df=h_mask, end_date=end_date
        )
        bt = run_weight_backtest(
            panels, w_p, WeightSimConfig(exec_mode="NextOpen", start_date=start_date, end_date=end_date, slip_rt_bps=30.0)
        )
        out["pool_board_ablation"][p_name] = _pack(
            bt, {"pool": p_name, "builder": "Cascade_K20_D2_H5", "exec_mode": "NextOpen"}
        )
        nav_store[f"pool_{p_name}"] = bt["nav"]
        if p_name.endswith("_AllA"):
            is_sh = float(bt["metrics_is_2020_2022"].get("sharpe", -1e9))
            if is_sh > best_pool_sharpe:
                best_pool_sharpe = is_sh
                best_pool_is = p_name

    # Pick pool masks for IS-selected pool (and matching Main+ChiNext counterpart)
    pool_map = {name: (pm, hm) for name, pm, hm in pool_specs}
    sel_pool_mask, sel_hold_mask = pool_map[best_pool_is]
    sel_pool_prefix = best_pool_is.replace("_AllA", "")
    sel_mc_mask, sel_mc_hold = pool_map[f"{sel_pool_prefix}_MainChiNext"]

    # 2.3 Score Blend Ablation (strictly selected on IS 2020-2022)
    blend_kinds = (
        ["pure_v2_open", "v2_open_size_70_30", "v2_open_size_50_50", "v2_open_size_20_80", "v2_minesweep25_size"]
        if quick
        else [
            "pure_v2_open",
            "pure_v2_szneut",
            "v2_open_size_70_30",
            "v2_open_size_50_50",
            "v2_open_size_20_80",
            "v2_szneut_size_70_30",
            "v2_szneut_size_50_50",
            "v2_szneut_size_20_80",
            "v2_minesweep25_size",
            "v2_minesweep35_size",
            "v2_minesweep45_size",
        ]
    )
    if not quick:
        # Include individual high-monotonicity CatBoost & clean LGB+CatBoost GBDT signals in IS selection
        for extra_k, req_sig in [
            ("pure_gbdt_open_blend", "gbdt_open_blend"),
            ("pure_gbdt_szneut_blend", "gbdt_szneut_blend"),
            ("pure_cat_open_3d", "cat_open_3d"),
            ("pure_cat_szneut_3d", "cat_szneut_3d"),
            ("cat_szneut_3d_size_70_30", "cat_szneut_3d"),
            ("cat_szneut_3d_size_50_50", "cat_szneut_3d"),
            ("pure_gbdt_clean_open", "gbdt_clean_open"),
            ("pure_gbdt_clean_szneut", "gbdt_clean_szneut"),
            ("gbdt_clean_szneut_size_70_30", "gbdt_clean_szneut"),
            ("gbdt_clean_szneut_size_50_50", "gbdt_clean_szneut"),
        ]:
            if req_sig in signals:
                blend_kinds.append(extra_k)

    best_blend_is = "pure_v2_open"
    best_blend_sharpe = -1e9
    for b_kind in blend_kinds:
        sc_b, el_b = _make_blend_score(b_kind, v2_open, v2_szneut, panels.circ_mv, sel_pool_mask, signals=signals)
        w_b = build_cascade_weights(
            sc_b, el_b, top_k=20, n_drop=2, hold_thresh=5, hold_elig_df=sel_hold_mask, end_date=end_date
        )
        bt = run_weight_backtest(
            panels, w_b, WeightSimConfig(exec_mode="NextOpen", start_date=start_date, end_date=end_date, slip_rt_bps=30.0)
        )
        key = f"{sel_pool_prefix}_{b_kind}"
        out["score_blend_ablation"][key] = _pack(
            bt, {"pool": best_pool_is, "blend": b_kind, "builder": "Cascade_K20_D2_H5", "exec_mode": "NextOpen"}
        )
        nav_store[f"blend_{key}"] = bt["nav"]
        is_sh = float(bt["metrics_is_2020_2022"].get("sharpe", -1e9))
        if is_sh > best_blend_sharpe:
            best_blend_sharpe = is_sh
            best_blend_is = b_kind

    # If Deep is loaded, also log apples-to-apples GBDT-only vs Deep-only vs Fusion comparisons on selected pool
    if "deep_open_blend" in signals:
        gbdt_cmp_sig = signals.get("gbdt_clean_open", signals["gbdt_open_blend"])
        cmp_list: list[tuple[str, pd.DataFrame, pd.DataFrame]] = [
            ("GBDT_Only_Open", gbdt_cmp_sig, (sel_pool_mask & gbdt_cmp_sig.notna()).fillna(False)),
            ("Deep_Only_Open", signals["deep_open_blend"], (sel_pool_mask & signals["deep_open_blend"].notna()).fillna(False)),
            ("Fusion_Open", signals["v2_fusion_open"], (sel_pool_mask & signals["v2_fusion_open"].notna()).fillna(False)),
        ]
        if "master_open" in signals:
            cmp_list.append(("Master_Only_Open", signals["master_open"], (sel_pool_mask & signals["master_open"].notna()).fillna(False)))
        if "gru_open" in signals:
            cmp_list.append(("GRU_Only_Open", signals["gru_open"], (sel_pool_mask & signals["gru_open"].notna()).fillna(False)))
        if "deep_szneut_blend" in signals:
            cmp_list.append(("Deep_Only_SzNeut", signals["deep_szneut_blend"], (sel_pool_mask & signals["deep_szneut_blend"].notna()).fillna(False)))
        # Apples-to-apples MineSweep25+Size comparison: GBDT-only vs Deep-only vs Fusion
        for tag_ms, sig_ms in [
            ("GBDT_Only_MineSweep25", gbdt_cmp_sig),
            ("Deep_Only_MineSweep25", signals["deep_open_blend"]),
            ("Fusion_MineSweep25", signals["v2_fusion_open"]),
        ]:
            el_m = (sel_pool_mask & sig_ms.notna()).fillna(False)
            rk_m = cs_rank_pct(sig_ms, el_m)
            cmp_list.append((tag_ms, (-panels.circ_mv).where(el_m), (el_m & (rk_m > 0.25)).fillna(False)))

        for m_tag, m_sig, m_el in cmp_list:
            w_m = build_cascade_weights(
                m_sig, m_el, top_k=20, n_drop=2, hold_thresh=5, hold_elig_df=sel_hold_mask, end_date=end_date
            )
            bt = run_weight_backtest(
                panels, w_m, WeightSimConfig(exec_mode="NextOpen", start_date=start_date, end_date=end_date, slip_rt_bps=30.0)
            )
            out["score_blend_ablation"][f"ModelCmp_{m_tag}"] = _pack(
                bt, {"pool": best_pool_is, "model": m_tag, "builder": "Cascade_K20_D2_H5", "exec_mode": "NextOpen"}
            )

    # 2.4 Portfolio Builder (Cascade vs Buffer) & Execution Mode (NextOpen vs NextClose) Ablation
    if max_is_turnover is not None:
        # Joint IS selection over (pool, blend, cost-aware builder) strictly subject to IS ann_turnover <= max_is_turnover
        joint_pools = [
            ("Bot400_AllA", masks["pool_bot400"], masks["hold_safe"], masks["pool_bot400_mc"], masks["hold_safe_mc"]),
            ("Bot800_AllA", masks["pool_bot800"], masks["hold_safe"], masks["pool_bot800_mc"], masks["hold_safe_mc"]),
        ]
        joint_blends = (
            ["v2_minesweep25_size", "v2_ms35_size75_szneut25", "v2_open_size_50_50"]
            if quick
            else [
                "v2_minesweep25_size",
                "v2_minesweep35_size",
                "v2_minesweep45_size",
                "v2_ms35_size75_szneut25",
                "v2_open_size_20_80",
                "v2_open_size_50_50",
            ]
        )
        joint_builders: list[tuple[str, CascadeConfig | BufferConfig]] = (
            [
                ("Cascade_K20_D1_H5", CascadeConfig(top_k=20, n_drop=1, hold_thresh=5)),
                ("Cascade_K20_D2_H5", CascadeConfig(top_k=20, n_drop=2, hold_thresh=5)),
                ("Buffer_K20_B70_R5", BufferConfig(top_k=20, hold_buffer=70, rebal_freq=5)),
            ]
            if quick
            else [
                ("Cascade_K20_D1_H5", CascadeConfig(top_k=20, n_drop=1, hold_thresh=5)),
                ("Cascade_K20_D1_H10", CascadeConfig(top_k=20, n_drop=1, hold_thresh=10)),
                ("Cascade_K20_D2_H5", CascadeConfig(top_k=20, n_drop=2, hold_thresh=5)),
                ("Buffer_K20_B70_R5", BufferConfig(top_k=20, hold_buffer=70, rebal_freq=5)),
                ("Buffer_K25_B80_R5", BufferConfig(top_k=25, hold_buffer=80, rebal_freq=5)),
                ("Buffer_K30_B100_R5", BufferConfig(top_k=30, hold_buffer=100, rebal_freq=5)),
            ]
        )

        out["joint_lowturn_ablation"] = {}
        best_j_sharpe = -1e9
        best_j_key = ""
        best_j_tuple: tuple[str, str, str, CascadeConfig | BufferConfig] | None = None
        best_j_weights: pd.DataFrame | None = None
        best_j_nav: pd.Series | None = None
        fallback_min_turn = 1e9
        fallback_tuple: tuple[str, str, str, CascadeConfig | BufferConfig, pd.DataFrame, pd.Series, str] | None = None

        for jp_name, jp_mask, jh_mask, _, _ in joint_pools:
            jp_pref = jp_name.replace("_AllA", "")
            for jb_kind in joint_blends:
                sc_j, el_j = _make_blend_score(jb_kind, v2_open, v2_szneut, panels.circ_mv, jp_mask, signals=signals)
                for b_name, ctor in joint_builders:
                    if isinstance(ctor, CascadeConfig):
                        w_df = build_cascade_weights(
                            sc_j,
                            el_j,
                            top_k=ctor.top_k,
                            n_drop=ctor.n_drop,
                            hold_thresh=ctor.hold_thresh,
                            hold_elig_df=jh_mask,
                            end_date=end_date,
                        )
                    else:
                        w_df = build_buffer_weights(
                            sc_j,
                            el_j,
                            top_k=ctor.top_k,
                            hold_buffer=ctor.hold_buffer,
                            rebal_freq=ctor.rebal_freq,
                            end_date=end_date,
                        )
                    bt_open = run_weight_backtest(
                        panels,
                        w_df,
                        WeightSimConfig(exec_mode="NextOpen", start_date=start_date, end_date=end_date, slip_rt_bps=30.0),
                    )
                    j_key = f"{jp_pref}__{jb_kind}__{b_name}"
                    m_is_j = bt_open["metrics_is_2020_2022"]
                    is_sh_j = float(m_is_j.get("sharpe", -1e9))
                    is_turn_j = float(m_is_j.get("ann_turnover", 1e9))
                    feasible = is_turn_j <= max_is_turnover
                    out["joint_lowturn_ablation"][j_key] = _pack(
                        bt_open,
                        {
                            "pool": jp_name,
                            "blend": jb_kind,
                            "builder": b_name,
                            "exec_mode": "NextOpen",
                            "is_turnover": is_turn_j,
                            "feasible": feasible,
                        },
                    )
                    if is_turn_j < fallback_min_turn:
                        fallback_min_turn = is_turn_j
                        fallback_tuple = (jp_name, jb_kind, b_name, ctor, w_df, bt_open["nav"], j_key)
                    if feasible and is_sh_j > best_j_sharpe:
                        best_j_sharpe = is_sh_j
                        best_j_key = j_key
                        best_j_tuple = (jp_name, jb_kind, b_name, ctor)
                        best_j_weights = w_df
                        best_j_nav = bt_open["nav"]

        if best_j_tuple is None:
            assert fallback_tuple is not None
            best_pool_is, best_blend_is, best_builder_name, best_builder_ctor, win_w, win_nav, best_j_key = fallback_tuple
        else:
            best_pool_is, best_blend_is, best_builder_name, best_builder_ctor = best_j_tuple
            assert best_j_weights is not None and best_j_nav is not None
            win_w = best_j_weights
            win_nav = best_j_nav

        jp_lookup = {jp_name: (jp_mask, jh_mask, jmc_mask, jmc_hold) for jp_name, jp_mask, jh_mask, jmc_mask, jmc_hold in joint_pools}
        sel_pool_mask, sel_hold_mask, sel_mc_mask, sel_mc_hold = jp_lookup[best_pool_is]
        win_score, win_buy_elig = _make_blend_score(
            best_blend_is, v2_open, v2_szneut, panels.circ_mv, sel_pool_mask, signals=signals
        )
        win_mc_score, win_mc_elig = _make_blend_score(
            best_blend_is, v2_open, v2_szneut, panels.circ_mv, sel_mc_mask, signals=signals
        )
        nav_store[f"{best_builder_name}_NextOpen"] = win_nav

        # Populate builder_exec_ablation with Winner NextOpen + Winner NextClose parity
        out["builder_exec_ablation"][f"{best_j_key}_NextOpen"] = out["joint_lowturn_ablation"][best_j_key]
        bt_cls = run_weight_backtest(
            panels,
            win_w,
            WeightSimConfig(exec_mode="NextClose", start_date=start_date, end_date=end_date, slip_rt_bps=30.0),
        )
        out["builder_exec_ablation"][f"{best_j_key}_NextClose"] = _pack(
            bt_cls, {"pool": best_pool_is, "blend": best_blend_is, "builder": best_builder_name, "exec_mode": "NextClose"}
        )
        winner_key_out = f"{best_j_key}_NextOpen"
        sel_criterion = f"Joint IS 2020-2022 Sharpe subject to IS ann_turnover <= {max_is_turnover:.1f}x (NextOpen, 30bps RT, zero OOS peeking)"
    else:
        win_score, win_buy_elig = _make_blend_score(
            best_blend_is, v2_open, v2_szneut, panels.circ_mv, sel_pool_mask, signals=signals
        )
        win_mc_score, win_mc_elig = _make_blend_score(
            best_blend_is, v2_open, v2_szneut, panels.circ_mv, sel_mc_mask, signals=signals
        )

        builder_grid: list[tuple[str, CascadeConfig | BufferConfig]] = (
            [
                ("Cascade_K20_D2_H5", CascadeConfig(top_k=20, n_drop=2, hold_thresh=5)),
                ("Cascade_K20_D2_H3", CascadeConfig(top_k=20, n_drop=2, hold_thresh=3)),
                ("Buffer_K20_B60_R5", BufferConfig(top_k=20, hold_buffer=60, rebal_freq=5)),
            ]
            if quick
            else [
                ("Cascade_K15_D2_H3", CascadeConfig(top_k=15, n_drop=2, hold_thresh=3)),
                ("Cascade_K15_D2_H5", CascadeConfig(top_k=15, n_drop=2, hold_thresh=5)),
                ("Cascade_K20_D2_H3", CascadeConfig(top_k=20, n_drop=2, hold_thresh=3)),
                ("Cascade_K20_D2_H5", CascadeConfig(top_k=20, n_drop=2, hold_thresh=5)),
                ("Cascade_K20_D3_H5", CascadeConfig(top_k=20, n_drop=3, hold_thresh=5)),
                ("Cascade_K25_D3_H5", CascadeConfig(top_k=25, n_drop=3, hold_thresh=5)),
                ("Buffer_K20_B60_R5", BufferConfig(top_k=20, hold_buffer=60, rebal_freq=5)),
                ("Buffer_K25_B75_R5", BufferConfig(top_k=25, hold_buffer=75, rebal_freq=5)),
                ("Buffer_K30_B100_R5", BufferConfig(top_k=30, hold_buffer=100, rebal_freq=5)),
            ]
        )

        best_builder_name = "Cascade_K20_D2_H5"
        best_builder_ctor = CascadeConfig(top_k=20, n_drop=2, hold_thresh=5)
        best_builder_sharpe = -1e9
        builder_weights_cache: dict[str, pd.DataFrame] = {}

        for b_name, ctor in builder_grid:
            if isinstance(ctor, CascadeConfig):
                w_df = build_cascade_weights(
                    win_score,
                    win_buy_elig,
                    top_k=ctor.top_k,
                    n_drop=ctor.n_drop,
                    hold_thresh=ctor.hold_thresh,
                    hold_elig_df=sel_hold_mask,
                    end_date=end_date,
                )
            else:
                w_df = build_buffer_weights(
                    win_score,
                    win_buy_elig,
                    top_k=ctor.top_k,
                    hold_buffer=ctor.hold_buffer,
                    rebal_freq=ctor.rebal_freq,
                    end_date=end_date,
                )
            builder_weights_cache[b_name] = w_df
            bt_open = run_weight_backtest(
                panels, w_df, WeightSimConfig(exec_mode="NextOpen", start_date=start_date, end_date=end_date, slip_rt_bps=30.0)
            )
            out["builder_exec_ablation"][f"{b_name}_NextOpen"] = _pack(
                bt_open, {"pool": best_pool_is, "blend": best_blend_is, "builder": b_name, "exec_mode": "NextOpen"}
            )
            nav_store[f"{b_name}_NextOpen"] = bt_open["nav"]
            is_sh = float(bt_open["metrics_is_2020_2022"].get("sharpe", -1e9))
            if is_sh > best_builder_sharpe:
                best_builder_sharpe = is_sh
                best_builder_name = b_name
                best_builder_ctor = ctor

        # NextClose comparison on Track A winner + canonical Cascade_K20_D2_H5 & Buffer_K20_B60_R5
        close_cmp_names = list(dict.fromkeys([best_builder_name, "Cascade_K20_D2_H5", "Buffer_K20_B60_R5"]))
        for b_name in close_cmp_names:
            if b_name not in builder_weights_cache:
                continue
            bt_cls = run_weight_backtest(
                panels,
                builder_weights_cache[b_name],
                WeightSimConfig(exec_mode="NextClose", start_date=start_date, end_date=end_date, slip_rt_bps=30.0),
            )
            out["builder_exec_ablation"][f"{b_name}_NextClose"] = _pack(
                bt_cls, {"pool": best_pool_is, "blend": best_blend_is, "builder": b_name, "exec_mode": "NextClose"}
            )
        win_w = builder_weights_cache[best_builder_name]
        winner_key_out = f"{best_builder_name}_NextOpen"
        sel_criterion = "IS 2020-2022 Sharpe (NextOpen, 30bps RT, zero OOS peeking)"

    # Weight-level slippage & delisting stress on Track A winner (NextOpen)
    out["winner_weight_stress"] = {}
    for sbps in (0.0, 20.0, 30.0, 50.0):
        bt_s = run_weight_backtest(
            panels, win_w, WeightSimConfig(exec_mode="NextOpen", start_date=start_date, end_date=end_date, slip_rt_bps=sbps)
        )
        out["winner_weight_stress"][f"slip_{int(sbps)}bps"] = _pack(bt_s, {"slip_rt_bps": sbps, "delist_haircut": 0.0})
    bt_del = run_weight_backtest(
        panels,
        win_w,
        WeightSimConfig(exec_mode="NextOpen", start_date=start_date, end_date=end_date, slip_rt_bps=30.0, delist_haircut=0.20),
    )
    out["winner_weight_stress"]["slip_30bps_delist20pct"] = _pack(bt_del, {"slip_rt_bps": 30.0, "delist_haircut": 0.20})

    out["is_selection"] = {
        "criterion": sel_criterion,
        "max_is_turnover": max_is_turnover,
        "selected_pool": best_pool_is,
        "selected_blend": best_blend_is,
        "selected_builder": best_builder_name,
        "winner_key": winner_key_out,
    }

    return {
        "report": out,
        "winner": {
            "pool_name": best_pool_is,
            "blend_kind": best_blend_is,
            "builder_name": best_builder_name,
            "ctor": best_builder_ctor,
            "score_df": win_score,
            "buy_elig_df": win_buy_elig,
            "hold_elig_df": sel_hold_mask,
            "mc_score_df": win_mc_score,
            "mc_buy_elig_df": win_mc_elig,
            "mc_hold_elig_df": sel_mc_hold,
            "nav_next_open": nav_store[f"{best_builder_name}_NextOpen"],
        },
    }


# ---------------------------------------------------------------------------
# Section 3: Track B Anti-Stampede Overlays x Defensive Sleeves
# ---------------------------------------------------------------------------


def run_track_b_section(
    panels: V2PanelStore,
    masks: dict[str, pd.DataFrame],
    signals: dict[str, pd.DataFrame],
    regime_df: pd.DataFrame,
    track_a_winner: dict[str, Any],
    ext_navs: dict[str, pd.Series | None],
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    """Evaluate Track B overlays x defensive sleeves (Cash 2% MMF / CSI300 Index / CSI300 V3+V1)."""
    out: dict[str, Any] = {
        "legacy_v1_benchmark": {},
        "overlay_sleeve_matrix": {},
        "is_selection": {},
    }

    def _pack(bt: dict[str, Any], meta_d: dict[str, Any]) -> dict[str, Any]:
        return {
            "meta": meta_d,
            "stats": bt["stats"],
            "full": bt["metrics_full"],
            "is_2020_2022": bt["metrics_is_2020_2022"],
            "oos_2023_2026": bt["metrics_oos_2023_2026"],
        }

    # Build all 4 strictly causal Track B overlays
    overlays: dict[str, pd.Series] = {
        "B0_Legacy_SlowMA60_120": overlay_legacy_slow_ma(regime_df),
        "B1_CrashBrake": overlay_fast_crash_brake(regime_df),
        "B2_VolTarget_Crowding": overlay_vol_target_crowding(regime_df),
        "B3_Composite": overlay_composite_brake_trend(regime_df),
    }

    # Legacy V1 Benchmark: micro_ml25_k50_slowrot (SlowMA60/120 -> CSI300 Index)
    if "v1_blend" in signals:
        v1_rk_400 = cs_rank_pct(signals["v1_blend"], masks["pool_bot400"]).fillna(0.5)
        exp_slow = overlays["B0_Legacy_SlowMA60_120"]
        sl_v1 = build_defensive_sleeve(exp_slow, "csi300_index", panels, mmf_annual=0.0, gate_csi300_bull=True)
        w_v1_rot = build_buffer_weights(
            -panels.circ_mv,
            masks["pool_bot400"] & (v1_rk_400 > 0.25),
            top_k=50,
            hold_buffer=150,
            rebal_freq=5,
            exposure_s=exp_slow,
            end_date=end_date,
        )
        for em in ("NextOpen", "NextClose"):
            bt_v1 = run_weight_backtest(
                panels,
                w_v1_rot,
                WeightSimConfig(
                    exec_mode=em,
                    start_date=start_date,
                    end_date=end_date,
                    slip_rt_bps=30.0,
                    defensive_cost=sl_v1["defensive_cost"],
                    cash_yield_annual=sl_v1["cash_yield_annual"],
                ),
                defensive_weights=sl_v1["defensive_weights"],
                defensive_ret=sl_v1["defensive_ret"],
            )
            out["legacy_v1_benchmark"][f"V1_ML25_K50_SlowRot_{em}"] = _pack(
                bt_v1, {"overlay": "B0_Legacy_SlowMA60_120", "sleeve": "csi300_index", "exec_mode": em}
            )

    # Track A winner base builder
    ctor = track_a_winner["ctor"]
    sc_df = track_a_winner["score_df"]
    el_df = track_a_winner["buy_elig_df"]
    hl_df = track_a_winner["hold_elig_df"]

    sleeves: list[SleeveType] = ["cash_mmf", "csi300_index"]
    if ext_navs.get("csi300_v3v1_full") is not None:
        sleeves.append("csi300_v3v1")

    nav_map: dict[str, pd.Series] = {}
    weight_map: dict[str, pd.DataFrame] = {}
    sleeve_cfg_map: dict[str, dict[str, Any]] = {}

    best_key = ""
    best_is_score = -1e9
    best_overlay_name = "B3_Composite"
    best_sleeve_name: SleeveType = "cash_mmf"

    for ov_name, exp_s in overlays.items():
        if isinstance(ctor, CascadeConfig):
            w_ov = build_cascade_weights(
                sc_df,
                el_df,
                top_k=ctor.top_k,
                n_drop=ctor.n_drop,
                hold_thresh=ctor.hold_thresh,
                exposure_s=exp_s,
                hold_elig_df=hl_df,
                end_date=end_date,
            )
        else:
            w_ov = build_buffer_weights(
                sc_df,
                el_df,
                top_k=ctor.top_k,
                hold_buffer=ctor.hold_buffer,
                rebal_freq=ctor.rebal_freq,
                exposure_s=exp_s,
                end_date=end_date,
            )

        for sl_name in sleeves:
            sl = build_defensive_sleeve(
                exp_s,
                sl_name,
                panels,
                csi300_v3v1_nav=ext_navs.get("csi300_v3v1_full"),
                mmf_annual=0.02,
                gate_csi300_bull=True,
            )
            bt = run_weight_backtest(
                panels,
                w_ov,
                WeightSimConfig(
                    exec_mode="NextOpen",
                    start_date=start_date,
                    end_date=end_date,
                    slip_rt_bps=30.0,
                    defensive_cost=sl["defensive_cost"],
                    cash_yield_annual=sl["cash_yield_annual"],
                ),
                defensive_weights=sl["defensive_weights"],
                defensive_ret=sl["defensive_ret"],
            )
            key = f"{ov_name}__{sl_name}"
            out["overlay_sleeve_matrix"][key] = _pack(
                bt, {"overlay": ov_name, "sleeve": sl_name, "exec_mode": "NextOpen"}
            )
            nav_map[key] = bt["nav"]
            weight_map[key] = w_ov
            sleeve_cfg_map[key] = sl

            # Strict IS 2020-2022 selection: prefer non-legacy V2 anti-stampede overlays (B1/B2/B3) by IS Calmar + Sharpe,
            # while still allowing B0 if it strictly dominates on IS Calmar
            m_is = bt["metrics_is_2020_2022"]
            is_cal = float(m_is.get("calmar", 0.0))
            is_sh = float(m_is.get("sharpe", 0.0))
            is_mdd = float(m_is.get("mdd_pct", -100.0))
            # Composite IS score rewarding Calmar & Sharpe with smooth penalty if IS MDD deeper than -25%
            mdd_pen = max(0.0, (-25.0 - is_mdd) * 0.05)
            score_is = 0.5 * is_cal + 0.5 * is_sh - mdd_pen
            if score_is > best_is_score:
                best_is_score = score_is
                best_key = key
                best_overlay_name = ov_name
                best_sleeve_name = sl_name

    # NextClose parity check for Track B winner
    sl_win = sleeve_cfg_map[best_key]
    bt_win_cls = run_weight_backtest(
        panels,
        weight_map[best_key],
        WeightSimConfig(
            exec_mode="NextClose",
            start_date=start_date,
            end_date=end_date,
            slip_rt_bps=30.0,
            defensive_cost=sl_win["defensive_cost"],
            cash_yield_annual=sl_win["cash_yield_annual"],
        ),
        defensive_weights=sl_win["defensive_weights"],
        defensive_ret=sl_win["defensive_ret"],
    )
    out["winner_next_close_parity"] = _pack(
        bt_win_cls, {"overlay": best_overlay_name, "sleeve": best_sleeve_name, "exec_mode": "NextClose"}
    )

    # Also identify strict anti-stampede (B1/B3) best IS candidate for transparent MDD <= -25% reporting
    anti_keys = [k for k in out["overlay_sleeve_matrix"] if k.startswith(("B1_CrashBrake__", "B3_Composite__"))]
    best_anti_key = ""
    best_anti_is = -1e9
    for ak in anti_keys:
        m_is_a = out["overlay_sleeve_matrix"][ak]["is_2020_2022"]
        sc_a = 0.5 * float(m_is_a.get("calmar", 0.0)) + 0.5 * float(m_is_a.get("sharpe", 0.0))
        if sc_a > best_anti_is:
            best_anti_is = sc_a
            best_anti_key = ak

    out["is_selection"] = {
        "criterion": "IS 2020-2022 (0.5*Calmar + 0.5*Sharpe - MDD_penalty, NextOpen 30bps RT, zero OOS peeking)",
        "winner_key": best_key,
        "selected_overlay": best_overlay_name,
        "selected_sleeve": best_sleeve_name,
        "anti_stampede_is_best_key": best_anti_key,
    }

    return {
        "report": out,
        "winner": {
            "key": best_key,
            "overlay_name": best_overlay_name,
            "sleeve_name": best_sleeve_name,
            "exposure_s": overlays[best_overlay_name],
            "sleeve_cfg": sl_win,
            "nav_next_open": nav_map[best_key],
        },
    }


# ---------------------------------------------------------------------------
# Section 4: 25w & 50w Exact RMB Integer-Lot Stress Tests
# ---------------------------------------------------------------------------


def run_lot_stress_section(
    panels: V2PanelStore,
    track_a_winner: dict[str, Any],
    track_b_winner: dict[str, Any],
    start_date: str,
    end_date: str,
    quick: bool = False,
) -> dict[str, Any]:
    """Run 25w & 50w integer-lot stress tests (免5 & ¥5 min, 0/20/30/50 bps slip, -20% delist haircut)."""
    ctor = track_a_winner["ctor"]
    results: dict[str, Any] = {}

    targets = [
        (
            "TrackA_AllA",
            track_a_winner["score_df"],
            track_a_winner["buy_elig_df"],
            track_a_winner["hold_elig_df"],
            None,
            None,
        ),
        (
            "TrackA_MainChiNext",
            track_a_winner["mc_score_df"],
            track_a_winner["mc_buy_elig_df"],
            track_a_winner["mc_hold_elig_df"],
            None,
            None,
        ),
        (
            "TrackB_Winner",
            track_a_winner["score_df"],
            track_a_winner["buy_elig_df"],
            track_a_winner["hold_elig_df"],
            track_b_winner["exposure_s"],
            track_b_winner["sleeve_cfg"],
        ),
    ]

    for t_name, sc_df, el_df, hl_df, exp_s, sl_cfg in targets:
        results[t_name] = {}
        def_w = sl_cfg["defensive_weights"] if sl_cfg is not None else None
        def_ret = sl_cfg["defensive_ret"] if sl_cfg is not None else None
        def_cost = sl_cfg["defensive_cost"] if sl_cfg is not None else 0.0005
        cash_y = sl_cfg["cash_yield_annual"] if sl_cfg is not None else 0.0

        # Grid: (capital, min_comm, slip_rt_bps, delist_haircut, exec_mode)
        grid: list[tuple[float, float, float, float, str]] = []
        if quick:
            for cap in (250_000.0, 500_000.0):
                for mc in (0.0, 5.0):
                    grid.append((cap, mc, 30.0, 0.0, "NextOpen"))
            grid.append((250_000.0, 5.0, 30.0, 0.20, "NextOpen"))
        else:
            for cap in (250_000.0, 500_000.0):
                # Slippage curve at 免5 (min_comm=0) & ¥5 min (min_comm=5)
                for sbps in (0.0, 20.0, 30.0, 50.0):
                    grid.append((cap, 0.0, sbps, 0.0, "NextOpen"))
                    grid.append((cap, 5.0, sbps, 0.0, "NextOpen"))
                # Delisting -20% stress at 30 bps RT (both 免5 and ¥5 min)
                grid.append((cap, 0.0, 30.0, 0.20, "NextOpen"))
                grid.append((cap, 5.0, 30.0, 0.20, "NextOpen"))
            # NextClose comparison at 50w / 30bps / 免5
            grid.append((500_000.0, 0.0, 30.0, 0.0, "NextClose"))

        for cap, mc, sbps, dh, em in grid:
            cap_lbl = f"{int(cap // 10_000)}w"
            mc_lbl = "mian5" if mc == 0.0 else "min5"
            dh_lbl = f"_delist{int(dh * 100)}" if dh > 0 else ""
            em_lbl = "" if em == "NextOpen" else f"_{em}"
            run_key = f"{cap_lbl}_{mc_lbl}_slip{int(sbps)}bps{dh_lbl}{em_lbl}"

            bt = run_cash_lot_backtest(
                panels=panels,
                score_df=sc_df,
                elig_df=el_df,
                ctor=ctor,
                cfg=CashLotSimConfig(
                    capital=cap,
                    exec_mode=em,  # type: ignore[arg-type]
                    start_date=start_date,
                    end_date=end_date,
                    slip_rt_bps=sbps,
                    min_comm=mc,
                    delist_haircut=dh,
                    defensive_cost=def_cost,
                    cash_yield_annual=cash_y,
                ),
                hold_elig_df=hl_df,
                exposure_s=exp_s,
                defensive_weights=def_w,
                defensive_ret=def_ret,
            )
            results[t_name][run_key] = {
                "stats": bt["stats"],
                "full": bt["metrics_full"],
                "is_2020_2022": bt["metrics_is_2020_2022"],
                "oos_2023_2026": bt["metrics_oos_2023_2026"],
            }

    return results


# ---------------------------------------------------------------------------
# Section 5: 3-Strategy Portfolio Synergy (2023-2026 OOS & 2020-2026 2-Way)
# ---------------------------------------------------------------------------


def _eval_synergy_window(nav_df: pd.DataFrame, is_3way: bool) -> dict[str, Any]:
    """Evaluate correlation, single-strategy metrics, and causal multi-strategy allocators."""
    nav_df = nav_df.dropna().copy()
    if len(nav_df) < 30:
        return {"error": "insufficient_overlap", "n_days": int(len(nav_df))}
    for c in nav_df.columns:
        nav_df[c] = nav_df[c] / float(nav_df[c].iloc[0])

    ret_df = nav_df.pct_change().fillna(0.0)
    idx = nav_df.index
    cols = list(nav_df.columns)
    n_s = len(cols)

    # 1) Static equal weight
    w_ew = pd.DataFrame(1.0 / n_s, index=idx, columns=cols)

    # 2) Practical static allocation
    if is_3way:
        w_prac = pd.DataFrame({"CSI300_V3V1": 0.40, "STAR": 0.30, "SmallCap_V2": 0.30}, index=idx)[cols]
    else:
        w_prac = pd.DataFrame({"CSI300_V3V1": 0.50, "SmallCap_V2": 0.50}, index=idx)[cols]

    # 3) Inverse-vol risk parity (60d vol, biweekly, strictly causal)
    rvol = ret_df.rolling(60, min_periods=20).std().clip(lower=1e-4)
    inv_v = 1.0 / rvol
    w_rp_raw = inv_v.div(inv_v.sum(axis=1), axis=0)
    w_rp = pd.DataFrame(np.nan, index=idx, columns=cols)
    w_rp.iloc[::10] = w_rp_raw.iloc[::10]
    w_rp = w_rp.ffill().fillna(1.0 / n_s)

    # 4) Core 50% EW + Mobile 50% top-1 by 40d Sharpe-momentum (cash if top mom <= 0), biweekly
    mom40 = nav_df / nav_df.shift(40) - 1.0
    vol40 = ret_df.rolling(40, min_periods=15).std().clip(lower=1e-4)
    sh40 = mom40 / vol40
    w_core_rot = pd.DataFrame(np.nan, index=idx, columns=cols)
    for i in range(0, len(idx), 10):
        row_w = np.full(n_s, 0.5 / n_s)
        sc = sh40.iloc[i].to_numpy(dtype=np.float64)
        rm = mom40.iloc[i].to_numpy(dtype=np.float64)
        if np.all(np.isfinite(sc)):
            bj = int(np.argmax(sc))
            if rm[bj] > 0.0:
                row_w[bj] += 0.5
        w_core_rot.iloc[i] = row_w
    w_core_rot = w_core_rot.ffill().fillna(1.0 / n_s)

    alloc_specs = [
        ("Static_EW", w_ew),
        ("Static_50w_40_30_30" if is_3way else "Static_50_50", w_prac),
        ("RiskParity_InvVol60_10d", w_rp),
        ("Core50_Rot50_Mom40_10d", w_core_rot),
    ]

    allocs_out: dict[str, Any] = {}
    for aname, w_a in alloc_specs:
        sim = sim_portfolio_allocator(ret_df, w_a, switch_cost_oneway=0.0015)
        allocs_out[aname] = sim["metrics"]

    singles = {c: compute_metrics(nav_df[c]) for c in cols}
    corr = ret_df.corr().round(3).to_dict()

    return {
        "start_date": str(idx[0].date()),
        "end_date": str(idx[-1].date()),
        "n_days": int(len(idx)),
        "correlation": corr,
        "single_strategies": singles,
        "allocators": allocs_out,
    }


def run_synergy_section(
    track_a_nav: pd.Series,
    track_b_nav: pd.Series,
    ext_navs: dict[str, pd.Series | None],
) -> dict[str, Any]:
    """Evaluate 3-strategy synergy (SmallCap V2 + CSI300 V3+V1 + STAR on 2023-2026 OOS) & 2-way full."""
    out: dict[str, Any] = {"oos_2023_2026_3way": {}, "full_2020_2026_2way": {}}
    csi_oos = ext_navs.get("csi300_v3v1_oos")
    csi_full = ext_navs.get("csi300_v3v1_full")
    star_oos = ext_navs.get("star_oos")

    for label, sc_nav in [("SmallCap_V2_TrackA", track_a_nav), ("SmallCap_V2_TrackB", track_b_nav)]:
        if csi_oos is not None and star_oos is not None:
            common_3 = csi_oos.index.intersection(star_oos.index).intersection(sc_nav.index)
            df_3 = pd.DataFrame(
                {
                    "CSI300_V3V1": csi_oos.reindex(common_3),
                    "STAR": star_oos.reindex(common_3),
                    "SmallCap_V2": sc_nav.reindex(common_3),
                }
            )
            out["oos_2023_2026_3way"][label] = _eval_synergy_window(df_3, is_3way=True)
        if csi_full is not None:
            common_2 = csi_full.index.intersection(sc_nav.index)
            df_2 = pd.DataFrame(
                {
                    "CSI300_V3V1": csi_full.reindex(common_2),
                    "SmallCap_V2": sc_nav.reindex(common_2),
                }
            )
            out["full_2020_2026_2way"][label] = _eval_synergy_window(df_2, is_3way=False)

    return out


# ---------------------------------------------------------------------------
# Markdown Report Generator
# ---------------------------------------------------------------------------


def _fmt_pct(v: Any) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{float(v):+.2f}%"


def _fmt_num(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{float(v):.{digits}f}"


def _metrics_row(name: str, m_is: dict[str, Any], m_oos: dict[str, Any], m_full: dict[str, Any]) -> str:
    return (
        f"| {name} "
        f"| {_fmt_pct(m_is.get('cagr_252_pct'))} | {_fmt_num(m_is.get('sharpe'))} | {_fmt_pct(m_is.get('mdd_pct'))} "
        f"| {_fmt_pct(m_oos.get('cagr_252_pct'))} | {_fmt_num(m_oos.get('sharpe'))} | {_fmt_pct(m_oos.get('mdd_pct'))} "
        f"| {_fmt_num(m_oos.get('calmar'))} | {_fmt_pct(m_oos.get('quake_2024_jf_pct'))} "
        f"| {_fmt_pct(m_full.get('cagr_252_pct'))} | {_fmt_num(m_full.get('ann_turnover'), 1)}x |"
    )


def render_comparison_report(payload: dict[str, Any]) -> str:
    """Render structured Markdown comparison report covering all 5 evaluation modules."""
    lines: list[str] = []
    meta = payload["meta"]
    mode = meta["signal_meta"]["mode"]
    ta = payload["track_a"]
    tb = payload["track_b"]

    lines.append("# SmallCap V2 (25w–50w) Comprehensive Evaluation Report")
    lines.append("")
    lines.append(f"- **Generated (UTC)**: `{meta['generated_at_utc']}`")
    lines.append(f"- **Evaluation Mode**: `{mode}` (GBDT loaded: `{meta['signal_meta']['gbdt_loaded']}`, Deep loaded: `{meta['signal_meta']['deep_loaded']}`)")
    lines.append(f"- **Evaluation Window**: `{meta['start_date']}` ~ `{meta['end_date']}` (`IS = 2020-01-02..2022-12-30`, `OOS = 2023-01-03..{meta['end_date']}`)")
    lines.append(f"- **Track A IS Winner**: `{ta['is_selection']['selected_pool']}` / `{ta['is_selection']['selected_blend']}` / `{ta['is_selection']['selected_builder']}` (`NextOpen`, 30bps RT)")
    lines.append(f"- **Track B IS Winner**: `{tb['is_selection']['selected_overlay']}` + `{tb['is_selection']['selected_sleeve']}` (`NextOpen`, 30bps RT)")
    if tb["is_selection"].get("anti_stampede_is_best_key"):
        lines.append(f"- **Track B Anti-Stampede (B1/B3) IS Best**: `{tb['is_selection']['anti_stampede_is_best_key']}`")
    if meta["signal_meta"].get("fusion_is_selection"):
        fsel = meta["signal_meta"]["fusion_is_selection"]
        lines.append(f"- **GBDT+Deep IS Fusion Weight**: `{fsel['selected_tag']}` (`is_ic_bot800_3d_open={fsel['is_ic_bot800_3d_open']}`)")
    lines.append("")

    # Section 1: Decile Monotonicity
    lines.append("## 1. Decile Monotonicity Diagnostics (`y_3d_open`, D1..D10 + Top5%)")
    lines.append("")
    dec_3d = payload["decile_diagnostics"]["target_3d_open"]
    for p_name in ("Bot400", "Bot800", "Bot1500"):
        lines.append(f"### Pool: `{p_name}`")
        for w_name in ("IS_2020_2022", "OOS_2023_2026"):
            lines.append(f"**{w_name}**")
            lines.append("")
            lines.append("| Signal | IC | ICIR | Mono ρ | D1 | D5 | D8 | D10 | Top5% | D10-D1 | D10-D8 |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for s_name, d in dec_3d[p_name][w_name].items():
                if d.get("n_days", 0) == 0:
                    continue
                dec = d["deciles_pct"]
                lines.append(
                    f"| `{s_name}` | {_fmt_num(d['ic_mean'], 4)} | {_fmt_num(d['icir'], 3)} | {_fmt_num(d['monotonicity_rho'], 3)} "
                    f"| {_fmt_pct(dec['D1'])} | {_fmt_pct(dec['D5'])} | {_fmt_pct(dec['D8'])} | {_fmt_pct(dec['D10'])} "
                    f"| {_fmt_pct(dec['Top5pct'])} | {_fmt_pct(d['d10_minus_d1_pct'])} | {_fmt_pct(d['d10_minus_d8_pct'])} |"
                )
            lines.append("")

    # Section 2: Track A Ablation
    lines.append("## 2. Track A — Pure Aggressive Alpha Ablation (30bps RT)")
    lines.append("")
    hdr = "| Strategy | IS CAGR | IS Sh | IS MDD | OOS CAGR | OOS Sh | OOS MDD | OOS Cal | Q24 JF | Full CAGR | Turn |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"

    for sub_title, sub_key in [
        ("### 2.1 V1 Baselines (NextOpen vs NextClose)", "v1_baselines"),
        ("### 2.2 Universe & Board Ablation (All-A vs Main+ChiNext)", "pool_board_ablation"),
        ("### 2.3 Score Blend & Model Family Ablation (IS-Selected Pool)", "score_blend_ablation"),
        ("### 2.4 Joint Low-Turnover Cost-Aware IS Grid (Top 15 Feasible by IS Sharpe)", "joint_lowturn_ablation"),
        ("### 2.5 Cascade vs Buffer & NextOpen vs NextClose Ablation", "builder_exec_ablation"),
        ("### 2.6 Track A Winner Weight-Level Slippage & Delist Stress", "winner_weight_stress"),
    ]:
        block = ta.get(sub_key, {})
        if not block:
            continue
        lines.append(sub_title)
        lines.append("")
        lines.append(hdr)
        lines.append(sep)
        items = list(block.items())
        if sub_key == "joint_lowturn_ablation":
            items = sorted(
                [it for it in items if it[1].get("meta", {}).get("feasible", False)],
                key=lambda kv: float(kv[1]["is_2020_2022"].get("sharpe", -1e9)),
                reverse=True,
            )[:15]
        for k, v in items:
            lines.append(_metrics_row(f"`{k}`", v["is_2020_2022"], v["oos_2023_2026"], v["full"]))
        lines.append("")

    # Section 3: Track B Overlays x Sleeves
    lines.append("## 3. Track B — Anti-Stampede Overlays × Defensive Sleeves (NextOpen, 30bps RT)")
    lines.append("")
    lines.append(hdr)
    lines.append(sep)
    for k, v in tb.get("legacy_v1_benchmark", {}).items():
        lines.append(_metrics_row(f"`{k}`", v["is_2020_2022"], v["oos_2023_2026"], v["full"]))
    for k, v in tb.get("overlay_sleeve_matrix", {}).items():
        tag = " **(IS Winner)**" if k == tb["is_selection"]["winner_key"] else ""
        lines.append(_metrics_row(f"`{k}`{tag}", v["is_2020_2022"], v["oos_2023_2026"], v["full"]))
    if "winner_next_close_parity" in tb:
        v = tb["winner_next_close_parity"]
        lines.append(_metrics_row("`TrackB_Winner_NextClose`", v["is_2020_2022"], v["oos_2023_2026"], v["full"]))
    lines.append("")

    # Section 4: 25w & 50w Integer-Lot Stress Tests
    lot_sec = payload.get("lot_stress_tests", {})
    if lot_sec:
        lines.append("## 4. Exact 25w & 50w RMB Integer-Lot Stress Tests (Main/ChiNext 100sh, STAR 200+1sh)")
        lines.append("")
        for t_name, runs in lot_sec.items():
            lines.append(f"### `{t_name}`")
            lines.append("")
            lines.append("| Config | Full CAGR | OOS CAGR | OOS Sh | OOS MDD | Turn | Fees (RMB) | Avg Pos | Cash% | STAR Skips | LimUp Skips | LimDn Locks |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r_key, r_val in runs.items():
                mf = r_val["full"]
                m4 = r_val["oos_2023_2026"]
                st = r_val["stats"]
                lines.append(
                    f"| `{r_key}` | {_fmt_pct(mf.get('cagr_252_pct'))} | {_fmt_pct(m4.get('cagr_252_pct'))} "
                    f"| {_fmt_num(m4.get('sharpe'))} | {_fmt_pct(m4.get('mdd_pct'))} | {_fmt_num(mf.get('ann_turnover'), 1)}x "
                    f"| {st['total_fees_rmb']:,.0f} | {_fmt_num(st['avg_n_pos'], 1)} | {_fmt_num(st['avg_cash_pct'], 1)}% "
                    f"| {st['star_lot_skips']} | {st['limit_up_skips']} | {st['limit_down_locks']} |"
                )
            lines.append("")

    # Section 5: 3-Strategy Synergy
    syn = payload.get("synergy", {})
    lines.append("## 5. Multi-Strategy Portfolio Synergy (SmallCap V2 + CSI300 V3+V1 + STAR)")
    lines.append("")
    for win_lbl, win_key in [("### 5.1 3-Strategy Synergy (2023–2026 OOS)", "oos_2023_2026_3way"), ("### 5.2 2-Strategy Synergy (2020–2026 Full)", "full_2020_2026_2way")]:
        block = syn.get(win_key, {})
        if not block:
            continue
        lines.append(win_lbl)
        lines.append("")
        for sc_lbl, sdata in block.items():
            if "error" in sdata:
                continue
            lines.append(f"#### Variant: `{sc_lbl}` (`{sdata['start_date']}` ~ `{sdata['end_date']}`, {sdata['n_days']}d)")
            lines.append("")
            corr = sdata["correlation"]
            c_cols = list(corr.keys())
            lines.append("**Daily Return Correlation**: " + ", ".join(
                f"`{c1}-{c2}`={corr[c1][c2]:.3f}"
                for i1, c1 in enumerate(c_cols)
                for c2 in c_cols[i1 + 1 :]
            ))
            lines.append("")
            lines.append("| Portfolio / Single | Total Ret | CAGR | Sharpe | MDD | Calmar | Q24 JF | Turn |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for k, m in sdata["single_strategies"].items():
                lines.append(
                    f"| Single: `{k}` | {_fmt_pct(m.get('total_ret_pct'))} | {_fmt_pct(m.get('cagr_252_pct'))} "
                    f"| {_fmt_num(m.get('sharpe'))} | {_fmt_pct(m.get('mdd_pct'))} | {_fmt_num(m.get('calmar'))} "
                    f"| {_fmt_pct(m.get('quake_2024_jf_pct'))} | — |"
                )
            for k, m in sdata["allocators"].items():
                lines.append(
                    f"| Alloc: `{k}` | {_fmt_pct(m.get('total_ret_pct'))} | {_fmt_pct(m.get('cagr_252_pct'))} "
                    f"| {_fmt_num(m.get('sharpe'))} | {_fmt_pct(m.get('mdd_pct'))} | {_fmt_num(m.get('calmar'))} "
                    f"| {_fmt_pct(m.get('quake_2024_jf_pct'))} | {_fmt_num(m.get('ann_turnover'), 2)}x |"
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def run_full_evaluation(
    raw_cache_dir: Path = RAW_CACHE_DIR,
    v2_cache_dir: Path = V2_CACHE_DIR,
    v1_dir: Path = V1_MODEL_DIR,
    out_dir: Path = OUT_DIR_DEFAULT,
    start_date: str = IS_START,
    end_date: str = "2026-12-14",
    gbdt_only: bool = False,
    v1_only: bool = False,
    skip_lot_sim: bool = False,
    quick: bool = False,
    max_is_turnover: float | None = None,
) -> dict[str, Any]:
    """Run all 5 evaluation modules and write evaluation_results.json + comparison_report.md."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[eval] Loading panels from {raw_cache_dir} + {v2_cache_dir} ...")
    panels = load_v2_panels(raw_cache_dir=raw_cache_dir, v2_cache_dir=v2_cache_dir)
    # Clamp end_date to panel calendar end
    max_cal = str(panels.cal[-1].date())
    if end_date > max_cal:
        end_date = max_cal

    masks = compute_eligibility_masks(panels)
    regime_df = build_causal_regime_frame(panels, pool_bot400=masks["pool_bot400"])
    ext_navs = load_external_strategy_navs()

    sig_pack = load_all_signals(
        panels=panels,
        masks=masks,
        v1_dir=v1_dir,
        v2_cache_dir=v2_cache_dir,
        gbdt_only=gbdt_only,
        v1_only=v1_only,
    )
    signals = sig_pack["signals"]
    sig_meta = sig_pack["meta"]
    print(f"[eval] Signal mode={sig_meta['mode']} | signals={sorted(signals.keys())}")

    print("[eval] 1/5 Computing decile monotonicity diagnostics (Bot400/800/1500, IS & OOS)...")
    deciles = run_decile_section(panels, masks, signals, end_date=end_date)

    print("[eval] 2/5 Running Track A full ablation...")
    ta_pack = run_track_a_section(
        panels, masks, signals, start_date=start_date, end_date=end_date, quick=quick, max_is_turnover=max_is_turnover
    )

    print("[eval] 3/5 Running Track B anti-stampede overlays x defensive sleeves...")
    tb_pack = run_track_b_section(
        panels, masks, signals, regime_df, ta_pack["winner"], ext_navs, start_date=start_date, end_date=end_date
    )

    lot_stress: dict[str, Any] = {}
    if not skip_lot_sim:
        print("[eval] 4/5 Running 25w & 50w exact RMB integer-lot stress tests...")
        lot_stress = run_lot_stress_section(
            panels, ta_pack["winner"], tb_pack["winner"], start_date=start_date, end_date=end_date, quick=quick
        )
    else:
        print("[eval] 4/5 Skipping integer-lot stress tests (--skip-lot-sim).")

    print("[eval] 5/5 Running 3-strategy portfolio synergy (SmallCap V2 + CSI300 V3+V1 + STAR)...")
    synergy = run_synergy_section(
        track_a_nav=ta_pack["winner"]["nav_next_open"],
        track_b_nav=tb_pack["winner"]["nav_next_open"],
        ext_navs=ext_navs,
    )

    elapsed = round(time.time() - t0, 2)
    payload: dict[str, Any] = {
        "meta": {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "elapsed_sec": elapsed,
            "start_date": start_date,
            "end_date": end_date,
            "is_window": [IS_START, IS_END],
            "oos_window": [OOS_START, end_date],
            "signal_meta": sig_meta,
            "quick": quick,
        },
        "decile_diagnostics": deciles,
        "track_a": ta_pack["report"],
        "track_b": tb_pack["report"],
        "lot_stress_tests": lot_stress,
        "synergy": synergy,
    }

    json_path = out_dir / "evaluation_results.json"
    md_path = out_dir / "comparison_report.md"
    _atomic_write_text(json_path, json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default))
    report_md = render_comparison_report(payload)
    _atomic_write_text(md_path, report_md)
    print(f"[eval] Done in {elapsed:.1f}s -> {json_path} & {md_path}")
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SmallCap V2 Dual-Track & 25w/50w Evaluation Pipeline")
    parser.add_argument("--raw-cache-dir", type=Path, default=RAW_CACHE_DIR)
    parser.add_argument("--cache-dir", type=Path, default=V2_CACHE_DIR, help="small_cap_v2_cache directory")
    parser.add_argument("--v1-dir", type=Path, default=V1_MODEL_DIR, help="V1 rolling_small_cap directory")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    parser.add_argument("--start-date", default=IS_START)
    parser.add_argument("--end-date", default="2026-12-14")
    parser.add_argument("--gbdt-only", action="store_true", help="Ignore pred_deep_oof.parquet even if present")
    parser.add_argument("--v1-only", action="store_true", help="Dry-run using V1 predictions only")
    parser.add_argument("--skip-lot-sim", action="store_true", help="Skip 25w/50w integer-lot stress tests")
    parser.add_argument("--quick", action="store_true", help="Reduced ablation grid for fast verification")
    parser.add_argument(
        "--max-is-turnover",
        type=float,
        default=None,
        help="Optional IS annual turnover cap (e.g. 20.0) enabling joint IS selection over (pool, blend, builder)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_full_evaluation(
        raw_cache_dir=args.raw_cache_dir,
        v2_cache_dir=args.cache_dir,
        v1_dir=args.v1_dir,
        out_dir=args.out_dir,
        start_date=args.start_date,
        end_date=args.end_date,
        gbdt_only=args.gbdt_only,
        v1_only=args.v1_only,
        skip_lot_sim=args.skip_lot_sim,
        quick=args.quick,
        max_is_turnover=args.max_is_turnover,
    )


if __name__ == "__main__":
    main()
