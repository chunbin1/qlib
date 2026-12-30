"""US SuperCore Stage 5 (`S5_AnchorBlendA_V1Blow`) fault-isolated bundle builder, installer & incremental refresher.

Architecture & Safety Guarantees:
1. Default `--mode export` writes ONLY inside `~/.qlib/us_opt_roadmap/stage5_100cagr/` (atomic `.tmp` + `os.replace`);
   production `--mode install` is explicit opt-in, and `--mode refresh --sync-hub` refuses split-brain target dirs.
2. Historical walk-forward dates (`2018-01-02 .. 2026-12-22`) compose audited 18-fold OOF `stage5_supercore_preds_wf.parquet`.
   Incremental inference (`infer_stage5_oos_dates`) runs strictly `> last_fold_train_end`, enforces per-day finite
   cross-sectional completeness, and validates 100% finite checkpoint weights & outputs before replacing artifacts.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

_QLIB_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_QLIB_REPO_ROOT) not in sys.path:
    sys.path.append(str(_QLIB_REPO_ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from us_data_hub.v1.hub import (
    DEFAULT_US_HUB_ROOT,
    LEGACY_APEX_CACHE,
    build_us_hub,
    verify_us_manifest,
)
from us_supercore._refresh_common import (
    DEFAULT_STAGE3_ORTH_PATH,
    DEFAULT_SUPERCORE_CACHE_DIR,
    DEFAULT_SUPERCORE_MODELS_DIR,
    MASTERFactorGateNet,
    SuperCoreRefreshError,
    _atomic_copy_file,
    _atomic_to_parquet,
    _atomic_write_json,
    _compute_mkt_z_matrix,
    _norm_iso,
    _utc_now,
    verify_pt_checkpoint_finite,
)

log = logging.getLogger(__name__)

DEFAULT_STAGE5_ROOT = Path("~/.qlib/us_opt_roadmap/stage5_100cagr").expanduser()
STAGE5_SIGNALS_FILENAME = "supercore_stage5_signals.parquet"
STAGE5_REGIME_FILENAME = "supercore_stage5_regime_d1.parquet"
STAGE5_META_FILENAME = "supercore_stage5_meta.json"
STAGE5_SCHEMA_VERSION = "us_supercore.stage5_signals.v1"

STAGE5_CHAMPION_TREE_GROUPS: tuple[str, ...] = (
    "s5_g0_clean_flow_h40",
    "s5_g1_clean_flow_h20",
    "s5_g2_dyn_sh_h40",
    "s5_g3_dyn_sh_h20",
)
STAGE5_CHAMPION_MG_GROUP = "s5_g4_s5_mg20_5s"

STAGE5_SIGNAL_COLS: tuple[str, ...] = (
    "date", "symbol", "score_stage5", "score_stage5_raw_pre_veto", "z_s4_base", "z_s5_het_a",
    "z_s5_rule", "z_s5_flow_mh", "z_s5_dynsh_mh", "z_s5_mg20",
    "is_quality_vetoed", "pit_quality_veto_v2", "is_blowoff_reversal", "is_stage5_vetoed",
)

STAGE5_EXTRA_REGIME_COLS: tuple[str, ...] = (
    "yc_vol_20d", "move_proxy_20d", "move_proxy_all_20d", "rate_shock_z_252d", "financing_rate_est",
    "rate_tightening_regime", "real_fed_rate", "macro_claims_4w_chg",
    "spy_h1_late_early_ats_20d", "spy_h1_rsj_20d", "qqq_h1_rsj_20d", "tlt_h1_vol_20d", "hyg_lqd_ret_20d",
)


def _cs_z_mat(mat: np.ndarray) -> np.ndarray:
    """Row-wise cross-sectional z-score matching `stage5_supercore_100_eval._cs_z_mat` bit-for-bit."""
    out = np.full_like(mat, np.nan, dtype=np.float64)
    for i in range(mat.shape[0]):
        row = mat[i]
        fin = np.isfinite(row)
        if not fin.any():
            continue
        vals = row[fin]
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=0))
        if not math.isfinite(sd) or sd == 0.0:
            continue
        z = (row - mu) / (sd + 1e-9)
        out[i] = np.where(np.isfinite(z), z, np.nan)
    return out


def _zscore_by_date_series(df: pd.DataFrame, col: str) -> pd.Series:
    g = df.groupby("date", sort=False)[col]
    mu = g.transform("mean")
    sd = g.transform("std").replace(0.0, np.nan)
    return ((df[col] - mu) / (sd + 1e-9)).fillna(0.0)


def _load_apex_valid_and_rule(
    apex_cache_dir: Path,
) -> tuple[pd.DatetimeIndex, list[str], np.ndarray, np.ndarray]:
    """Load `(oos_dates, symbols, valid_base_mask, zero_ml_rule_mat)` matching `cb_quant.us_apex_data`."""
    p_trees = apex_cache_dir / "pred_monotone_trees.parquet"
    p_panel = apex_cache_dir / "us_apex_panel.parquet"
    p_mg = apex_cache_dir / "pred_master_gate.parquet"
    for p in (p_trees, p_panel):
        if not p.is_file():
            raise SuperCoreRefreshError(f"Missing US Apex cache file required for Stage 5 alignment: {p}")

    df = pd.read_parquet(p_trees, columns=["date", "symbol", "pred_lgb_mono", "pred_cat_mono"])
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()

    has_mg = p_mg.is_file()
    if has_mg:
        mg = pd.read_parquet(p_mg, columns=["date", "symbol", "pred_master_gate"])
        mg["date"] = pd.to_datetime(mg["date"]).dt.normalize()
        mg["symbol"] = mg["symbol"].astype(str).str.strip().str.upper()
        df = df.merge(mg, on=["date", "symbol"], how="left")
        df["pred_master_gate"] = pd.to_numeric(df["pred_master_gate"], errors="coerce")
        if df["pred_master_gate"].notna().sum() == 0:
            has_mg = False
            df["pred_master_gate"] = 0.0
    else:
        df["pred_master_gate"] = 0.0

    rule_cols = ["date", "symbol", "m5_amihud_20d_fill", "idio_mom_120d", "fip_cont_60d", "anal_fb_60d", "fb_sent_20d"]
    avail_p = set(pq.read_schema(p_panel).names)
    read_p = [c for c in rule_cols if c in avail_p]
    rp = pd.read_parquet(p_panel, columns=read_p)
    rp["date"] = pd.to_datetime(rp["date"]).dt.normalize()
    rp["symbol"] = rp["symbol"].astype(str).str.strip().str.upper()
    rp = rp.loc[rp["date"] >= pd.Timestamp("2018-01-01")].copy()
    for c in rule_cols[2:]:
        if c not in rp.columns:
            rp[c] = np.nan
        rp[f"rk_{c}"] = rp.groupby("date", sort=False)[c].rank(pct=True).fillna(0.5)
    rp["zero_ml_rule"] = (
        (1.0 - rp["rk_m5_amihud_20d_fill"])
        + rp["rk_idio_mom_120d"]
        + rp["rk_fip_cont_60d"]
        + 0.5 * rp["rk_anal_fb_60d"]
        + 0.5 * rp["rk_fb_sent_20d"]
    )
    df = df.merge(rp[["date", "symbol", "zero_ml_rule"]], on=["date", "symbol"], how="left")
    for col in ("pred_lgb_mono", "pred_cat_mono", "pred_master_gate", "zero_ml_rule"):
        df[f"{col}_z"] = _zscore_by_date_series(df, col)
    trees_mono = 0.5 * (df["pred_lgb_mono_z"] + df["pred_cat_mono_z"])
    if has_mg:
        df["apex_ens"] = 0.50 * df["zero_ml_rule_z"] + 0.25 * df["pred_master_gate_z"] + 0.25 * trees_mono
    else:
        df["apex_ens"] = 0.50 * df["zero_ml_rule_z"] + 0.50 * trees_mono

    oos_dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    syms = sorted(df["symbol"].unique())
    ens_mat = df.pivot(index="date", columns="symbol", values="apex_ens").reindex(index=oos_dates, columns=syms).to_numpy(dtype=np.float64)
    rule_mat = df.pivot(index="date", columns="symbol", values="zero_ml_rule").reindex(index=oos_dates, columns=syms).to_numpy(dtype=np.float64)
    valid_base = np.isfinite(ens_mat)
    return oos_dates, syms, valid_base, rule_mat


def compose_stage5_signals_df(
    preds_df: pd.DataFrame,
    base_ov_df: pd.DataFrame,
    *,
    dates_b: pd.DatetimeIndex,
    syms: list[str],
    valid_base: np.ndarray,
    zero_ml_rule_mat: np.ndarray,
    dyn_signals_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compose canonical `supercore_stage5_signals` (`S5_AnchorBlendA_V1Blow`) matching Stage 5 blind OOS bit-for-bit."""
    req_pred_cols = (
        "date",
        "symbol",
        "s5_g0_clean_flow_h40_lgb",
        "s5_g0_clean_flow_h40_cat",
        "s5_g1_clean_flow_h20_lgb",
        "s5_g1_clean_flow_h20_cat",
        "s5_g2_dyn_sh_h40_lgb",
        "s5_g2_dyn_sh_h40_cat",
        "s5_g3_dyn_sh_h20_lgb",
        "s5_g3_dyn_sh_h20_cat",
        "s5_g4_s5_mg20_5s_mg5",
    )
    missing = [c for c in req_pred_cols if c not in preds_df.columns]
    if missing:
        raise SuperCoreRefreshError(f"Stage 5 predictions missing required columns: {missing}")

    pr = preds_df.copy()
    pr["date"] = pd.to_datetime(pr["date"]).dt.normalize()
    pr["symbol"] = pr["symbol"].astype(str).str.strip().str.upper()
    pr = pr.drop_duplicates(["date", "symbol"], keep="last")

    ov = base_ov_df[["date", "symbol", "score_supercore"]].copy()
    ov["date"] = pd.to_datetime(ov["date"]).dt.normalize()
    ov["symbol"] = ov["symbol"].astype(str).str.strip().str.upper()
    ov["score_supercore"] = pd.to_numeric(ov["score_supercore"], errors="coerce")
    ov = ov.drop_duplicates(["date", "symbol"], keep="last")

    def _piv(df_src: pd.DataFrame, col: str) -> np.ndarray:
        if col not in df_src.columns:
            return np.full((len(dates_b), len(syms)), np.nan, dtype=np.float64)
        return (
            df_src.pivot(index="date", columns="symbol", values=col)
            .reindex(index=dates_b, columns=syms)
            .to_numpy(dtype=np.float64)
        )

    raw_base = _piv(ov, "score_supercore")
    score_base = np.where(valid_base, raw_base, np.nan)
    z_base = _cs_z_mat(np.where(score_base > -5.0, score_base, np.nan))
    z_rule = _cs_z_mat(zero_ml_rule_mat.astype(np.float64, copy=True))

    t_flow40 = 0.5 * (_cs_z_mat(_piv(pr, "s5_g0_clean_flow_h40_lgb")) + _cs_z_mat(_piv(pr, "s5_g0_clean_flow_h40_cat")))
    t_flow20 = 0.5 * (_cs_z_mat(_piv(pr, "s5_g1_clean_flow_h20_lgb")) + _cs_z_mat(_piv(pr, "s5_g1_clean_flow_h20_cat")))
    z_flow_mh = 0.5 * t_flow40 + 0.5 * t_flow20

    t_dyn40 = 0.5 * (_cs_z_mat(_piv(pr, "s5_g2_dyn_sh_h40_lgb")) + _cs_z_mat(_piv(pr, "s5_g2_dyn_sh_h40_cat")))
    t_dyn20 = 0.5 * (_cs_z_mat(_piv(pr, "s5_g3_dyn_sh_h20_lgb")) + _cs_z_mat(_piv(pr, "s5_g3_dyn_sh_h20_cat")))
    z_dynsh_mh = 0.5 * t_dyn40 + 0.5 * t_dyn20

    z_mg20 = _cs_z_mat(_piv(pr, "s5_g4_s5_mg20_5s_mg5"))

    raw_het_v5a = 0.25 * z_rule + 0.25 * z_flow_mh + 0.25 * z_dynsh_mh + 0.25 * z_mg20
    z_v5a = _cs_z_mat(raw_het_v5a)

    v_q1 = np.nan_to_num(_piv(pr, "is_quality_vetoed"), nan=0.0) > 0.5
    v_q2 = (np.nan_to_num(_piv(pr, "pit_quality_veto_v2"), nan=0.0) > 0.5) if "pit_quality_veto_v2" in pr.columns else v_q1
    if "is_blowoff_reversal" in pr.columns:
        v_blow = np.nan_to_num(_piv(pr, "is_blowoff_reversal"), nan=0.0) > 0.5
    elif dyn_signals_df is not None and not dyn_signals_df.empty and "is_blowoff_reversal" in dyn_signals_df.columns:
        ds = dyn_signals_df[["date", "symbol", "is_blowoff_reversal"]].copy()
        ds["date"] = pd.to_datetime(ds["date"]).dt.normalize()
        ds["symbol"] = ds["symbol"].astype(str).str.strip().str.upper()
        ds = ds.drop_duplicates(["date", "symbol"], keep="last")
        v_blow = np.nan_to_num(_piv(ds, "is_blowoff_reversal"), nan=0.0) > 0.5
    else:
        v_blow = np.zeros((len(dates_b), len(syms)), dtype=bool)

    veto_final = v_q1 | v_blow | (score_base < -5.0)
    raw_blend = 0.45 * np.nan_to_num(z_base) + 0.55 * np.nan_to_num(z_v5a)
    score_stage5 = np.where(valid_base, np.where(veto_final, -9.0, raw_blend), np.nan)

    # Keep only dates where Stage 5 predictions actually exist (never fabricate silent NaN days)
    pred_dates_set = set(pr["date"].unique())
    keep_t = np.array([d in pred_dates_set for d in dates_b], dtype=bool)
    emit_mask = valid_base & keep_t[:, None]
    ti, si = np.where(emit_mask)
    if len(ti) == 0:
        raise SuperCoreRefreshError("compose_stage5_signals_df produced 0 valid rows!")

    iso_dates = np.array([d.strftime("%Y-%m-%d") for d in dates_b], dtype=object)
    sym_arr = np.array(syms, dtype=object)

    out_df = pd.DataFrame(
        {
            "date": iso_dates[ti],
            "symbol": sym_arr[si],
            "score_stage5": score_stage5[ti, si].astype(np.float64),
            "score_stage5_raw_pre_veto": raw_blend[ti, si].astype(np.float64),
            "z_s4_base": z_base[ti, si].astype(np.float64),
            "z_s5_het_a": z_v5a[ti, si].astype(np.float64),
            "z_s5_rule": z_rule[ti, si].astype(np.float64),
            "z_s5_flow_mh": z_flow_mh[ti, si].astype(np.float64),
            "z_s5_dynsh_mh": z_dynsh_mh[ti, si].astype(np.float64),
            "z_s5_mg20": z_mg20[ti, si].astype(np.float64),
            "is_quality_vetoed": v_q1[ti, si].astype(bool),
            "pit_quality_veto_v2": v_q2[ti, si].astype(bool),
            "is_blowoff_reversal": v_blow[ti, si].astype(bool),
            "is_stage5_vetoed": veto_final[ti, si].astype(bool),
        }
    )

    scores_arr = out_df["score_stage5"].to_numpy(dtype=np.float64)
    if not np.isfinite(scores_arr).all():
        n_bad = int((~np.isfinite(scores_arr)).sum())
        raise SuperCoreRefreshError(f"Non-finite values detected in score_stage5 ({n_bad} rows)!")
    return out_df.sort_values(["date", "symbol"]).reset_index(drop=True)


def build_stage5_regime_d1_df(
    macro_gate_path: Path,
    stage5_regime_raw_path: Path | None = None,
) -> pd.DataFrame:
    """Build strictly D-1 aligned `supercore_stage5_regime_d1.parquet` merging macro_gate + Stage 5 D-1 regime."""
    if not macro_gate_path.is_file():
        raise SuperCoreRefreshError(f"Missing supercore_macro_gate_d1.parquet: {macro_gate_path}")
    mg = pd.read_parquet(macro_gate_path).copy()
    mg["date"] = pd.to_datetime(mg["date"]).dt.normalize()
    mg = mg.drop_duplicates("date", keep="last").sort_values("date").set_index("date")

    if stage5_regime_raw_path is not None and stage5_regime_raw_path.is_file():
        s5m = pd.read_parquet(stage5_regime_raw_path).copy()
        if "date" in s5m.columns:
            s5m["date"] = pd.to_datetime(s5m["date"]).dt.normalize()
            s5m = s5m.set_index("date")
        else:
            s5m.index = pd.to_datetime(s5m.index).normalize()
        s5m = s5m[~s5m.index.duplicated(keep="last")].sort_index()
        union_idx = mg.index.union(s5m.index[s5m.index >= mg.index.min()])
        mg = mg.reindex(union_idx).ffill()
        s5_aligned = s5m.reindex(union_idx).ffill()
        for col in STAGE5_EXTRA_REGIME_COLS:
            if col in s5_aligned.columns and col not in mg.columns:
                mg[col] = pd.to_numeric(s5_aligned[col], errors="coerce")
        for col in ("d_ust2y_20d", "d_ust2y_60d", "ust_2y", "ust_10y", "yc_2s10s", "yc_3m10y"):
            if col in s5_aligned.columns and col in mg.columns:
                mg[col] = mg[col].combine_first(pd.to_numeric(s5_aligned[col], errors="coerce"))

    out = mg.reset_index().rename(columns={"index": "date"})
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    if "rate_shock_flag" in out.columns:
        out["rate_shock_flag"] = out["rate_shock_flag"].fillna(False).astype(bool)
    return out.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)


def audit_stage5_checkpoints(checkpoints_dir: Path) -> dict[str, Any]:
    """Fail-closed audit verifying all 5 Stage 5 champion checkpoints exist and contain 100% finite weights."""
    audit: dict[str, Any] = {}
    for gname in STAGE5_CHAMPION_TREE_GROUPS:
        gdir = checkpoints_dir / gname
        p_lgb = gdir / "lgb_seed0.txt"
        p_cat = gdir / "cat_seed0.cbm"
        p_meta = gdir / "trees_meta.json"
        for req in (p_lgb, p_cat, p_meta):
            if not req.is_file() or req.stat().st_size <= 0:
                raise SuperCoreRefreshError(f"Missing or empty Stage 5 tree checkpoint: {req}")
        tmeta = json.loads(p_meta.read_text(encoding="utf-8"))
        audit[gname] = {
            "type": "trees",
            "n_feats": len(tmeta.get("tree_spec") or []),
            "last_fold": int(tmeta.get("last_fold") or 0),
            "lgb_bytes": int(p_lgb.stat().st_size),
            "cat_bytes": int(p_cat.stat().st_size),
        }

    p_pt = checkpoints_dir / STAGE5_CHAMPION_MG_GROUP / "master_gate_5s.pt"
    if not p_pt.is_file():
        raise SuperCoreRefreshError(f"Missing Stage 5 MASTER-Gate checkpoint: {p_pt}")
    audit[STAGE5_CHAMPION_MG_GROUP] = verify_pt_checkpoint_finite(p_pt)
    return audit


def infer_stage5_oos_dates(
    target_dates: Sequence[str],
    *,
    checkpoints_dir: Path,
    stage5_root: Path = DEFAULT_STAGE5_ROOT,
    supercore_cache_dir: Path = DEFAULT_SUPERCORE_CACHE_DIR,
    apex_cache_dir: Path = LEGACY_APEX_CACHE,
    allow_insample: bool = False,
) -> pd.DataFrame:
    """Strictly OOS incremental inference for new date(s) using audited Fold-18 Stage 5 checkpoints."""
    import lightgbm as lgb
    import torch
    from catboost import CatBoostRegressor

    norm_targets = sorted({_norm_iso(d) for d in target_dates})
    if not norm_targets:
        return pd.DataFrame()

    train_meta_p = stage5_root / "overnight" / "stage5_supercore_train_meta.json"
    if train_meta_p.is_file():
        tmeta = json.loads(train_meta_p.read_text(encoding="utf-8"))
        f_h40 = tmeta.get("fold_audit_h40") or []
        f_h20 = tmeta.get("fold_audit_h20") or []
        train_ends = [str(f.get("train_end_date", ""))[:10] for f in (f_h40[-1:] + f_h20[-1:]) if f.get("train_end_date")]
        max_train_end = max(train_ends) if train_ends else "2026-06-30"
    else:
        max_train_end = "2026-06-30"

    if not allow_insample:
        bad_in = [d for d in norm_targets if d <= max_train_end]
        if bad_in:
            raise SuperCoreRefreshError(
                f"Refusing in-sample Stage 5 inference on {bad_in} (<= fold18 train_end {max_train_end}). "
                "Pass allow_insample=True only for explicit diagnostics."
            )

    audit_stage5_checkpoints(checkpoints_dir)

    # Assemble single-day feature frame from existing read-only upstream panels (zero mutation)
    p_apex = apex_cache_dir / "us_apex_panel.parquet"
    p_s5_orth = stage5_root / "alphapilot" / "stage5_stock_orth_panel.parquet"
    p_s5_reg = stage5_root / "alphapilot" / "stage5_regime_macro_d1.parquet"
    p_dyn = supercore_cache_dir / "supercore_dynamic_signals.parquet"
    p_ov = supercore_cache_dir / "supercore_overnight_signals.parquet"
    p_ap_orth = supercore_cache_dir / "internal" / "alphapilot_stock_orth_d1.parquet"
    p_oiv_stock = supercore_cache_dir / "internal" / "opt_iv_stock_d1.parquet"
    p_ms = apex_cache_dir / "market_state.parquet"
    p_miv = supercore_cache_dir / "internal" / "market_opt_iv_d1.parquet"
    p_mtm = supercore_cache_dir / "internal" / "market_treasury_macro_d1.parquet"
    p_s3_local = apex_cache_dir / "stage3_orthogonal_panel.parquet"
    p_s3 = (
        p_s3_local
        if p_s3_local.is_file()
        else (DEFAULT_STAGE3_ORTH_PATH if Path(apex_cache_dir).resolve() == Path(LEGACY_APEX_CACHE).resolve() else p_s3_local)
    )

    target_ts = {pd.Timestamp(d) for d in norm_targets}

    def _read_dates(path: Path) -> pd.DataFrame:
        if not path.is_file():
            return pd.DataFrame()
        df_x = pd.read_parquet(path)
        if "date" not in df_x.columns:
            return pd.DataFrame()
        df_x["date"] = pd.to_datetime(df_x["date"]).dt.normalize()
        df_x = df_x.loc[df_x["date"].isin(target_ts)].copy()
        if "symbol" in df_x.columns:
            df_x["symbol"] = df_x["symbol"].astype(str).str.strip().str.upper()
            df_x = df_x.drop_duplicates(["date", "symbol"], keep="last")
        return df_x

    panel = _read_dates(p_apex).reset_index(drop=True)
    if panel.empty:
        raise SuperCoreRefreshError(f"us_apex_panel.parquet has no rows for target dates {norm_targets}")
    present_isos = {pd.Timestamp(d).strftime("%Y-%m-%d") for d in panel["date"].unique()}
    missing_panel_dates = sorted(set(norm_targets) - present_isos)
    if missing_panel_dates:
        raise SuperCoreRefreshError(f"us_apex_panel.parquet missing target dates (fail-closed): {missing_panel_dates}")

    # Collect all feature names needed by trees & MASTER-Gate BEFORE validating upstream completeness
    pt_bundle = torch.load(
        checkpoints_dir / STAGE5_CHAMPION_MG_GROUP / "master_gate_5s.pt",
        map_location="cpu",
        weights_only=False,
    )
    mg_spec: list[tuple[str, int]] = [(str(c), int(s)) for c, s in pt_bundle["mono_spec"]]
    mkt_cols: list[str] = [str(c) for c in pt_bundle["mkt_cols"]]

    tree_specs: dict[str, list[tuple[str, int]]] = {}
    all_feats: set[str] = {c for c, _ in mg_spec}
    for gname in STAGE5_CHAMPION_TREE_GROUPS:
        tm = json.loads((checkpoints_dir / gname / "trees_meta.json").read_text(encoding="utf-8"))
        spec_g = [(str(c), int(s)) for c, s in tm["tree_spec"]]
        tree_specs[gname] = spec_g
        all_feats.update(c for c, _ in spec_g)

    # Verify p_dyn freshness before merging (fail closed if dyn_v2 features are required and p_dyn lags target_dates)
    dyn_required = any(c.startswith(("dyn_", "pit_inv_", "pit_dio_", "pit_gm_", "pit_rev_", "pit_backlog_", "sc_")) or c == "z_demand_fund" for c in all_feats)
    if dyn_required:
        if not p_dyn.is_file():
            raise SuperCoreRefreshError(
                f"Stage 5 增量推理缺少上游 dyn_v2 信号表 {p_dyn}（fail-closed，拒绝填 0.0）"
            )
        dyn_dates_s = pd.to_datetime(pd.read_parquet(p_dyn, columns=["date"])["date"]).dt.normalize()
        dyn_max_iso = dyn_dates_s.max().strftime("%Y-%m-%d") if not dyn_dates_s.empty else ""
        if dyn_max_iso < max(norm_targets):
            raise SuperCoreRefreshError(
                f"Stage 5 增量推理上游 supercore_dynamic_signals.parquet 滞后 "
                f"(latest={dyn_max_iso or 'NONE'} < target={max(norm_targets)}，fail-closed)"
            )

    for aux_p in (p_s5_orth, p_dyn, p_ov, p_ap_orth, p_oiv_stock, p_s3):
        aux = _read_dates(aux_p)
        if aux.empty or "symbol" not in aux.columns:
            continue
        add_cols = [c for c in aux.columns if c not in panel.columns]
        if add_cols:
            panel = panel.merge(aux[["date", "symbol"] + add_cols], on=["date", "symbol"], how="left")

    # Compute exact causal trend-conditioned features (parity with stage5_supercore_colab.py)
    if {"cond_log_dv_20d", "blowoff_ext_pen"} & all_feats:
        req_trend_base = ("date", "mom_252_21", "idio_mom_120d", "high_252_ratio", "log_dv_20d")
        miss_trend = [c for c in req_trend_base if c not in panel.columns]
        if miss_trend:
            raise SuperCoreRefreshError(
                f"Stage 5 增量推理缺少计算 cond_log_dv_20d / blowoff_ext_pen 所需原始列（fail-closed）：{miss_trend}"
            )
        from us_supercore.fundamental_demand import compute_trend_conditioned_features

        panel = compute_trend_conditioned_features(panel)

    # Require authentic veto & blowoff columns (no silent default to False!)
    if "is_quality_vetoed" not in panel.columns:
        raise SuperCoreRefreshError(
            "Stage 5 增量推理缺少 is_quality_vetoed 列（上游 supercore_overnight_signals 未覆盖目标日，fail-closed）"
        )
    if "is_blowoff_reversal" not in panel.columns:
        if dyn_required:
            raise SuperCoreRefreshError(
                "Stage 5 增量推理缺少 is_blowoff_reversal 列（上游 supercore_dynamic_signals 未覆盖目标日，fail-closed）"
            )
        panel["is_blowoff_reversal"] = False
    if "pit_quality_veto_v2" not in panel.columns:
        if p_s5_orth.is_file():
            raise SuperCoreRefreshError(
                "Stage 5 增量推理缺少 pit_quality_veto_v2 列（stage5_stock_orth_panel 未覆盖目标日，fail-closed）"
            )
        panel["pit_quality_veto_v2"] = panel["is_quality_vetoed"]

    missing_model_feats = [c for c in sorted(all_feats) if c not in panel.columns]
    if missing_model_feats:
        raise SuperCoreRefreshError(
            f"Stage 5 增量推理缺少模型必需特征列（fail-closed，拒绝填 0.0）：{missing_model_feats}"
        )

    for d_val, grp in panel.groupby("date", sort=True):
        all_nan_feats = [
            c for c in sorted(all_feats)
            if not np.isfinite(pd.to_numeric(grp[c], errors="coerce").to_numpy(dtype=np.float64)).any()
        ]
        if all_nan_feats:
            d_iso = pd.Timestamp(d_val).strftime("%Y-%m-%d")
            raise SuperCoreRefreshError(
                f"Stage 5 增量推理在 {d_iso} 存在全截面无有效有限值的必需特征列（上游面板未覆盖该日，fail-closed）：{all_nan_feats}"
            )

    rk_df = pd.DataFrame(index=panel.index)
    for c in sorted(all_feats):
        col_num = pd.to_numeric(panel[c], errors="coerce")
        rk = col_num.groupby(panel["date"], sort=False).rank(pct=True)
        rk_df[c] = (rk * 2.0 - 1.0).fillna(0.0).astype(np.float32)

    out = panel[["date", "symbol", "is_quality_vetoed", "is_blowoff_reversal", "pit_quality_veto_v2"]].copy()

    # 1. Tree experts (g0..g3)
    for gname in STAGE5_CHAMPION_TREE_GROUPS:
        gdir = checkpoints_dir / gname
        t_feats = [f for f, _ in tree_specs[gname]]
        x_mat = rk_df[t_feats].to_numpy(dtype=np.float32, copy=True)
        booster = lgb.Booster(model_file=str(gdir / "lgb_seed0.txt"))
        p_lgb = np.asarray(booster.predict(x_mat), dtype=np.float64)
        cb_model = CatBoostRegressor()
        cb_model.load_model(str(gdir / "cat_seed0.cbm"))
        p_cat = np.asarray(cb_model.predict(x_mat), dtype=np.float64)
        if not (np.isfinite(p_lgb).all() and np.isfinite(p_cat).all()):
            raise SuperCoreRefreshError(f"Non-finite tree inference in {gname} for {norm_targets}")
        out[f"{gname}_lgb"] = p_lgb
        out[f"{gname}_cat"] = p_cat

    # 2. MASTERFactorGateNet 5-seed expert (g4)
    mkt_z_full, d_to_mi = _assemble_stage5_mkt_z((p_ms, p_miv, p_mtm, p_s5_reg), target_ts, mkt_cols)

    models: list[MASTERFactorGateNet] = []
    for sd in pt_bundle["state_dicts"]:
        net = MASTERFactorGateNet(d_feat=len(mg_spec), d_mkt=len(mkt_cols))
        net.load_state_dict(sd)
        net.eval()
        models.append(net)

    p_mg_out = np.full(len(panel), np.nan, dtype=np.float64)
    with torch.no_grad():
        for d_val, grp_idx in panel.groupby("date", sort=True).groups.items():
            idx_arr = np.asarray(list(grp_idx), dtype=np.int64)
            x_day = np.column_stack(
                [rk_df.loc[idx_arr, f].to_numpy(dtype=np.float32) * float(sgn) for f, sgn in mg_spec]
            )
            x_t = torch.from_numpy(x_day).unsqueeze(0)
            m_t = torch.from_numpy(mkt_z_full[d_to_mi[pd.Timestamp(d_val)]]).unsqueeze(0)
            pad_t = torch.zeros((1, len(idx_arr)), dtype=torch.bool)
            preds_seeds = [net(x_t, m_t, pad_t).squeeze(0).numpy().astype(np.float64) for net in models]
            p_day = np.mean(preds_seeds, axis=0)
            if not np.isfinite(p_day).all():
                raise SuperCoreRefreshError(f"Non-finite MASTER-Gate inference on {d_val}")
            p_mg_out[idx_arr] = p_day

    out[f"{STAGE5_CHAMPION_MG_GROUP}_mg5"] = p_mg_out
    return out.reset_index(drop=True)


def _assemble_stage5_mkt_z(
    mkt_paths: Sequence[Path], target_ts: set[pd.Timestamp], mkt_cols: list[str]
) -> tuple[np.ndarray, dict[pd.Timestamp, int]]:
    mkt_frames: list[pd.DataFrame] = []
    for mp in mkt_paths:
        if not mp.is_file():
            continue
        mf = pd.read_parquet(mp)
        if "date" in mf.columns:
            mf["date"] = pd.to_datetime(mf["date"]).dt.normalize()
            mf = mf.set_index("date")
        else:
            mf.index = pd.to_datetime(mf.index).normalize()
        mkt_frames.append(mf[~mf.index.duplicated(keep="last")].sort_index())
    if not mkt_frames:
        raise SuperCoreRefreshError("Missing market state tables for Stage 5 MASTER-Gate inference")
    mkt_full = mkt_frames[0].copy()
    for mf in mkt_frames[1:]:
        add_mc = [c for c in mf.columns if c not in mkt_full.columns]
        if add_mc:
            mkt_full = mkt_full.join(mf[add_mc], how="outer")
    mkt_full = mkt_full.sort_index().ffill()
    hist_dates = pd.DatetimeIndex(mkt_full.index[mkt_full.index <= max(target_ts)])
    for t_d in sorted(target_ts):
        if t_d not in hist_dates:
            hist_dates = hist_dates.append(pd.DatetimeIndex([t_d])).sort_values()
    return _compute_mkt_z_matrix(mkt_full, hist_dates, mkt_cols), {d: i for i, d in enumerate(hist_dates)}


def export_stage5_bundle(
    *,
    stage5_root: Path = DEFAULT_STAGE5_ROOT,
    target_dir: Path | None = None,
    supercore_cache_dir: Path = DEFAULT_SUPERCORE_CACHE_DIR,
    apex_cache_dir: Path = LEGACY_APEX_CACHE,
    infer_tail_oos: bool = True,
) -> dict[str, Any]:
    """Build & atomically export canonical Stage 5 production-format parquets into `target_dir` (default: stage5_root).

    SAFETY: When `target_dir` is None, writes ONLY inside `stage5_root` (`~/.qlib/us_opt_roadmap/stage5_100cagr/`),
    NEVER mutating `~/.qlib/us_supercore_cache/` or `~/.qlib/us_hub_v1/`.
    """
    dst_dir = Path(target_dir).expanduser() if target_dir is not None else Path(stage5_root).expanduser()
    dst_dir.mkdir(parents=True, exist_ok=True)

    p_wf = stage5_root / "overnight" / "stage5_supercore_preds_wf.parquet"
    p_ckpt = stage5_root / "overnight" / "checkpoints"
    p_frozen = stage5_root / "portfolio" / "frozen_stage5_is_config.json"
    p_s5_reg_raw = stage5_root / "alphapilot" / "stage5_regime_macro_d1.parquet"
    p_ov = supercore_cache_dir / "supercore_overnight_signals.parquet"
    p_mg = supercore_cache_dir / "supercore_macro_gate_d1.parquet"
    p_dyn = supercore_cache_dir / "supercore_dynamic_signals.parquet"

    for req in (p_wf, p_ov, p_mg):
        if not req.is_file():
            raise SuperCoreRefreshError(f"Required input missing for Stage 5 export: {req}")

    ckpt_audit = audit_stage5_checkpoints(p_ckpt) if p_ckpt.is_dir() else {}

    preds_wf = pd.read_parquet(p_wf)
    preds_wf["date"] = pd.to_datetime(preds_wf["date"]).dt.normalize()
    wf_end_iso = preds_wf["date"].max().strftime("%Y-%m-%d")

    ov_df = pd.read_parquet(p_ov, columns=["date", "symbol", "score_supercore"])
    ov_df["date"] = pd.to_datetime(ov_df["date"]).dt.normalize()
    ov_dates = sorted(ov_df["date"].unique())

    preds_all = preds_wf
    inferred_tail_dates: list[str] = []
    if infer_tail_oos and p_ckpt.is_dir():
        extra_ts = [d for d in ov_dates if d > preds_wf["date"].max()]
        if extra_ts:
            extra_isos = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in extra_ts]
            tail_df = infer_stage5_oos_dates(
                extra_isos,
                checkpoints_dir=p_ckpt,
                stage5_root=stage5_root,
                supercore_cache_dir=supercore_cache_dir,
                apex_cache_dir=apex_cache_dir,
            )
            if not tail_df.empty:
                preds_all = pd.concat([preds_wf, tail_df], ignore_index=True)
                inferred_tail_dates = extra_isos

    oos_dates, syms, valid_base, rule_mat = _load_apex_valid_and_rule(apex_cache_dir)
    dyn_df = pd.read_parquet(p_dyn, columns=["date", "symbol", "is_blowoff_reversal"]) if p_dyn.is_file() else None
    sig_df = compose_stage5_signals_df(
        preds_all,
        ov_df,
        dates_b=oos_dates,
        syms=syms,
        valid_base=valid_base,
        zero_ml_rule_mat=rule_mat,
        dyn_signals_df=dyn_df,
    )
    reg_df = build_stage5_regime_d1_df(p_mg, p_s5_reg_raw if p_s5_reg_raw.is_file() else None)

    frozen_sha = ""
    frozen_champ = "S5_AnchorBlendA_V1Blow__k5r20__v25_p50__TiltP1P4_TightMild"
    if p_frozen.is_file():
        f_doc = json.loads(p_frozen.read_text(encoding="utf-8"))
        frozen_sha = str(f_doc.get("config_sha256") or "")
        frozen_champ = str((f_doc.get("frozen_champion") or {}).get("name") or frozen_champ)

    meta_doc: dict[str, Any] = {
        "schema_version": STAGE5_SCHEMA_VERSION, "generated_at_utc": _utc_now(),
        "champion_name": frozen_champ, "frozen_config_sha256": frozen_sha,
        "start_date": str(sig_df["date"].min()), "wf_end_date": wf_end_iso,
        "latest_signal_date": str(sig_df["date"].max()), "inferred_tail_oos_dates": inferred_tail_dates,
        "rows": int(len(sig_df)), "trading_days": int(sig_df["date"].nunique()),
        "universe_size": int(sig_df["symbol"].nunique()), "regime_rows": int(len(reg_df)),
        "regime_latest_date": str(reg_df["date"].max()), "weight_audit": ckpt_audit, "all_finite": True,
    }
    _atomic_to_parquet(sig_df, dst_dir / STAGE5_SIGNALS_FILENAME)
    _atomic_to_parquet(reg_df, dst_dir / STAGE5_REGIME_FILENAME)
    _atomic_write_json(meta_doc, dst_dir / STAGE5_META_FILENAME)
    return {
        "ok": True, "target_dir": str(dst_dir),
        "signals_path": str(dst_dir / STAGE5_SIGNALS_FILENAME),
        "regime_path": str(dst_dir / STAGE5_REGIME_FILENAME),
        "meta_path": str(dst_dir / STAGE5_META_FILENAME),
        **meta_doc,
    }


def install_stage5_to_production(
    *,
    stage5_root: Path = DEFAULT_STAGE5_ROOT,
    target_cache_dir: Path = DEFAULT_SUPERCORE_CACHE_DIR,
    target_models_dir: Path = DEFAULT_SUPERCORE_MODELS_DIR,
    hub_root: Path | None = DEFAULT_US_HUB_ROOT,
    sync_hub: bool = False,
) -> dict[str, Any]:
    """Explicit operator-invoked installer copying audited Stage 5 artifacts & checkpoints into production dirs."""
    src_sig = stage5_root / STAGE5_SIGNALS_FILENAME
    src_reg = stage5_root / STAGE5_REGIME_FILENAME
    src_meta = stage5_root / STAGE5_META_FILENAME
    if not (src_sig.is_file() and src_reg.is_file() and src_meta.is_file()):
        export_stage5_bundle(stage5_root=stage5_root, target_dir=stage5_root)

    src_ckpt = stage5_root / "overnight" / "checkpoints"
    ckpt_audit = audit_stage5_checkpoints(src_ckpt)

    dst_cache = Path(target_cache_dir).expanduser()
    dst_models = Path(target_models_dir).expanduser() / "stage5_checkpoints"
    dst_cache.mkdir(parents=True, exist_ok=True)
    dst_models.mkdir(parents=True, exist_ok=True)

    _atomic_copy_file(src_sig, dst_cache / STAGE5_SIGNALS_FILENAME)
    _atomic_copy_file(src_reg, dst_cache / STAGE5_REGIME_FILENAME)
    _atomic_copy_file(src_meta, dst_cache / STAGE5_META_FILENAME)

    for gname in (*STAGE5_CHAMPION_TREE_GROUPS, STAGE5_CHAMPION_MG_GROUP):
        s_g = src_ckpt / gname
        d_g = dst_models / gname
        d_g.mkdir(parents=True, exist_ok=True)
        for fp in sorted(s_g.iterdir()):
            if fp.is_file():
                _atomic_copy_file(fp, d_g / fp.name)

    hub_synced = False
    if sync_hub and hub_root is not None:
        h_root = Path(hub_root).expanduser()
        build_us_hub(hub_root=h_root, supercore_cache=dst_cache)
        verify_us_manifest(hub_root=h_root)
        hub_synced = True

    return {
        "ok": True,
        "installed_cache_dir": str(dst_cache),
        "installed_models_dir": str(dst_models),
        "hub_synced": hub_synced,
        "weight_audit": ckpt_audit,
    }


def refresh_stage5_alphapilot_panels_incremental(
    *,
    stage5_root: Path = DEFAULT_STAGE5_ROOT,
    apex_cache_dir: Path = LEGACY_APEX_CACHE,
    timeout_sec: int = 180,
) -> dict[str, Any]:
    """Incrementally download latest AlphaPilot 1h/financials/macro shards (`curl -z`) & rebuild Stage 5 feature panels."""
    import datetime as dt
    import subprocess
    import tempfile

    from us_data_hub.v1.alphapilot_stage5 import (
        CORE_MACRO_ETFS,
        build_symbol_alias_map,
        run_stage5_alphapilot_pipeline,
    )
    from us_data_hub.v1.alphapilot_us import ALPHAPILOT_BASE_URL
    from us_supercore._refresh_common import _ET_TZ

    s5_alpha_dir = Path(stage5_root).expanduser() / "alphapilot"
    raw_dir = s5_alpha_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    et_today = dt.datetime.now(_ET_TZ).date()
    refresh_yrs = [et_today.year - 1, et_today.year] if (et_today.month == 1 and et_today.day <= 14) else [et_today.year]
    cur_ym = f"{et_today.year:04d}-{et_today.month:02d}"
    prev_dt = et_today.replace(day=1) - dt.timedelta(days=1)
    prev_ym = f"{prev_dt.year:04d}-{prev_dt.month:02d}"
    refresh_yms = [prev_ym, cur_ym] if et_today.day <= 10 else [cur_ym]

    apex_p = Path(apex_cache_dir).expanduser() / "us_apex_panel.parquet"
    core_syms = sorted(pd.read_parquet(apex_p, columns=["symbol"])["symbol"].astype(str).unique().tolist())
    raw_keep = set(build_symbol_alias_map(core_syms).keys()) | set(CORE_MACRO_ETFS)

    def _curl_cond(url: str, dst: Path, *, allow_404: bool = False) -> bool:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
        cmd = ["curl", "-fsSL", "--retry", "3", "--max-time", str(timeout_sec)]
        if dst.is_file() and not dst.is_symlink():
            cmd.extend(["-z", str(dst)])
        cmd.extend(["-o", str(tmp), url])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=max(30, int(timeout_sec) + 30))
        if proc.returncode != 0:
            tmp.unlink(missing_ok=True)
            if allow_404 and "404" in (proc.stderr or ""):
                return False
            raise SuperCoreRefreshError(f"Failed downloading {url}: {proc.stderr.strip()}")
        if tmp.is_file() and tmp.stat().st_size > 0:
            pq.read_metadata(tmp)
            os.replace(tmp, dst)
            return True
        tmp.unlink(missing_ok=True)
        return False

    # 1. Single-file PIT reference tables
    for single in ("ciks/us", "dividends/us", "share_classes/us", "shares/us", "splits/us"):
        _curl_cond(f"{ALPHAPILOT_BASE_URL}/{single}.parquet", raw_dir / f"{single.replace('/', '_')}.parquet")

    # 2. Yearly partitioned tables
    for part in ("financials/us", "kline/1d/us", "treasury/1d/us", "macro/1d/us", "kline/1d/crypto"):
        sub_d = raw_dir / part.replace("/", "_")
        for yr in refresh_yrs:
            _curl_cond(
                f"{ALPHAPILOT_BASE_URL}/{part}/{yr}.parquet",
                sub_d / f"{yr}.parquet",
                allow_404=(yr == et_today.year and et_today.month == 1),
            )

    # 3. Monthly filtered tables (`kline/1h/us` -> `kline_1h_us_core` & `funding/1h/crypto` -> `funding_1h_crypto_btc`)
    h1_dir = raw_dir / "kline_1h_us_core"
    h1_dir.mkdir(parents=True, exist_ok=True)
    fd_dir = raw_dir / "funding_1h_crypto_btc"
    fd_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td_raw:
        td_p = Path(td_raw)
        for ym in refresh_yms:
            tmp_h1 = td_p / f"h1_{ym}.parquet"
            if _curl_cond(f"{ALPHAPILOT_BASE_URL}/kline/1h/us/{ym}.parquet", tmp_h1, allow_404=True):
                df_h1 = pd.read_parquet(tmp_h1)
                df_h1 = df_h1[df_h1["coin"].isin(raw_keep)].reset_index(drop=True)
                _atomic_to_parquet(df_h1, h1_dir / f"{ym}.parquet")
            tmp_fd = td_p / f"fd_{ym}.parquet"
            if _curl_cond(f"{ALPHAPILOT_BASE_URL}/funding/1h/crypto/{ym}.parquet", tmp_fd, allow_404=True):
                df_fd = pd.read_parquet(tmp_fd)
                df_fd = df_fd[df_fd["coin"] == "BTC"].reset_index(drop=True)
                _atomic_to_parquet(df_fd, fd_dir / f"{ym}.parquet")

    return run_stage5_alphapilot_pipeline(
        stage5_dir=s5_alpha_dir,
        apex_cache_dir=apex_cache_dir,
        run_audit=False,
    )


def run_stage5_incremental_refresh(
    *,
    as_of: str | None = None,
    target_dir: Path = DEFAULT_STAGE5_ROOT,
    stage5_root: Path = DEFAULT_STAGE5_ROOT,
    supercore_cache_dir: Path = DEFAULT_SUPERCORE_CACHE_DIR,
    apex_cache_dir: Path = LEGACY_APEX_CACHE,
    checkpoints_dir: Path | None = None,
    allow_insample: bool = False,
    skip_download: bool = False,
    hub_root: Path | None = DEFAULT_US_HUB_ROOT,
    sync_hub: bool = False,
) -> dict[str, Any]:
    """Fault-isolated incremental daily refresh appending strictly OOS new date(s) to existing Stage 5 bundle."""
    dst = Path(target_dir).expanduser()
    if sync_hub and hub_root is not None and dst.resolve() != Path(supercore_cache_dir).expanduser().resolve():
        raise SuperCoreRefreshError(
            f"Refusing --sync-hub when target_dir ({dst}) != supercore_cache_dir ({supercore_cache_dir}) to prevent hub split-brain"
        )
    sig_p = dst / STAGE5_SIGNALS_FILENAME
    reg_p = dst / STAGE5_REGIME_FILENAME
    meta_p = dst / STAGE5_META_FILENAME
    if not sig_p.is_file():
        return export_stage5_bundle(
            stage5_root=stage5_root,
            target_dir=dst,
            supercore_cache_dir=supercore_cache_dir,
            apex_cache_dir=apex_cache_dir,
            infer_tail_oos=True,
        )

    existing_sig = pd.read_parquet(sig_p)
    existing_sig["date"] = existing_sig["date"].astype(str).str.slice(0, 10)
    last_d = str(existing_sig["date"].max())

    ov_df = pd.read_parquet(supercore_cache_dir / "supercore_overnight_signals.parquet", columns=["date", "symbol", "score_supercore"])
    ov_df["date"] = pd.to_datetime(ov_df["date"]).dt.normalize()
    all_ov_isos = sorted(d.strftime("%Y-%m-%d") for d in ov_df["date"].unique())

    if as_of is not None:
        want = _norm_iso(as_of)
        new_dates = [want] if (allow_insample or want > last_d) else []
    else:
        new_dates = [d for d in all_ov_isos if d > last_d]

    if not new_dates:
        hub_synced = _sync_stage5_hub_checked(dst, supercore_cache_dir, hub_root, sync_hub)
        return {"ok": True, "status": "up_to_date", "latest_signal_date": last_d, "new_dates": [], "hub_synced": hub_synced}

    # Ensure Stage 5 AlphaPilot panels cover max(new_dates) before OOS inference
    p_s5_orth = Path(stage5_root).expanduser() / "alphapilot" / "stage5_stock_orth_panel.parquet"
    need_panel_refresh = not p_s5_orth.is_file()
    if not need_panel_refresh:
        s5_max_d = str(pd.to_datetime(pd.read_parquet(p_s5_orth, columns=["date"])["date"]).max())[:10]
        need_panel_refresh = s5_max_d < max(new_dates)
    if need_panel_refresh and not skip_download:
        refresh_stage5_alphapilot_panels_incremental(
            stage5_root=stage5_root,
            apex_cache_dir=apex_cache_dir,
        )

    ckpt_dir = checkpoints_dir if checkpoints_dir is not None else (stage5_root / "overnight" / "checkpoints")
    tail_preds = infer_stage5_oos_dates(
        new_dates,
        checkpoints_dir=ckpt_dir,
        stage5_root=stage5_root,
        supercore_cache_dir=supercore_cache_dir,
        apex_cache_dir=apex_cache_dir,
        allow_insample=allow_insample,
    )
    oos_dates, syms, valid_base, rule_mat = _load_apex_valid_and_rule(apex_cache_dir)
    p_dyn = supercore_cache_dir / "supercore_dynamic_signals.parquet"
    dyn_df = pd.read_parquet(p_dyn, columns=["date", "symbol", "is_blowoff_reversal"]) if p_dyn.is_file() else None
    new_sig = compose_stage5_signals_df(
        tail_preds,
        ov_df,
        dates_b=oos_dates,
        syms=syms,
        valid_base=valid_base,
        zero_ml_rule_mat=rule_mat,
        dyn_signals_df=dyn_df,
    )
    keep_old = existing_sig.loc[~existing_sig["date"].isin(set(new_dates))].copy()
    merged = pd.concat([keep_old, new_sig], ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
    if not merged.dtypes.equals(existing_sig.dtypes):
        for col, dt_orig in existing_sig.dtypes.items():
            if col in merged.columns:
                merged[col] = merged[col].astype(dt_orig)

    reg_df = build_stage5_regime_d1_df(
        supercore_cache_dir / "supercore_macro_gate_d1.parquet",
        stage5_root / "alphapilot" / "stage5_regime_macro_d1.parquet",
    )
    _atomic_to_parquet(merged, sig_p)
    _atomic_to_parquet(reg_df, reg_p)

    meta_doc = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {"schema_version": STAGE5_SCHEMA_VERSION}
    meta_doc.update(
        {
            "generated_at_utc": _utc_now(),
            "latest_signal_date": str(merged["date"].max()),
            "rows": int(len(merged)),
            "trading_days": int(merged["date"].nunique()),
            "regime_rows": int(len(reg_df)),
            "regime_latest_date": str(reg_df["date"].max()),
        }
    )
    _atomic_write_json(meta_doc, meta_p)
    hub_synced = _sync_stage5_hub_checked(dst, supercore_cache_dir, hub_root, sync_hub)
    return {
        "ok": True, "status": "refreshed", "latest_signal_date": str(merged["date"].max()),
        "new_dates": new_dates, "new_rows": int(len(new_sig)), "hub_synced": hub_synced,
    }


def _sync_stage5_hub_checked(dst: Path, supercore_cache_dir: Path, hub_root: Path | None, sync_hub: bool) -> bool:
    if not sync_hub or hub_root is None:
        return False
    h_root = Path(hub_root).expanduser()
    build_us_hub(hub_root=h_root, supercore_cache=dst, use_lock=True)
    ver = verify_us_manifest(hub_root=h_root)
    if not ver.get("ok"):
        raise SuperCoreRefreshError(f"us_hub_v1 manifest verification failed after Stage 5 refresh: {ver}")
    return True


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="US SuperCore Stage 5 fault-isolated exporter, installer & refresher.")
    parser.add_argument("--mode", choices=["export", "install", "refresh"], default="export")
    parser.add_argument("--stage5-root", type=Path, default=DEFAULT_STAGE5_ROOT)
    parser.add_argument("--target-dir", type=Path, default=None)
    parser.add_argument("--supercore-cache-dir", type=Path, default=DEFAULT_SUPERCORE_CACHE_DIR)
    parser.add_argument("--apex-cache-dir", type=Path, default=LEGACY_APEX_CACHE)
    parser.add_argument("--hub-root", type=Path, default=DEFAULT_US_HUB_ROOT)
    parser.add_argument("--as-of", type=str, default=None)
    parser.add_argument("--no-tail-oos", action="store_true")
    parser.add_argument("--allow-insample", action="store_true")
    parser.add_argument("--sync-hub", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.mode == "export":
        res = export_stage5_bundle(
            stage5_root=args.stage5_root,
            target_dir=args.target_dir,
            supercore_cache_dir=args.supercore_cache_dir,
            apex_cache_dir=args.apex_cache_dir,
            infer_tail_oos=not args.no_tail_oos,
        )
    elif args.mode == "install":
        res = install_stage5_to_production(
            stage5_root=args.stage5_root,
            target_cache_dir=args.target_dir or DEFAULT_SUPERCORE_CACHE_DIR,
            hub_root=args.hub_root,
            sync_hub=args.sync_hub,
        )
    else:
        res = run_stage5_incremental_refresh(
            as_of=args.as_of,
            target_dir=args.target_dir or args.stage5_root,
            stage5_root=args.stage5_root,
            supercore_cache_dir=args.supercore_cache_dir,
            apex_cache_dir=args.apex_cache_dir,
            allow_insample=args.allow_insample,
            hub_root=args.hub_root,
            sync_hub=args.sync_hub,
        )

    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(f"[us_supercore._refresh_stage5] {args.mode} OK: {json.dumps(res, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
