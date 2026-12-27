"""Macro gate, intraday short, overnight, and fundamental signal inference & composition for US SuperCore."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor

_QLIB_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_QLIB_REPO_ROOT) not in sys.path:
    sys.path.append(str(_QLIB_REPO_ROOT))

from us_centurion.experiments.stage4_vanguard_v25 import (
    CenturionEventGateNet,
    _cs_rank_norm,
    compute_v25_trigger_masks,
)
from us_supercore._refresh_common import (
    BE_ARM_PCT,
    BE_LOCK_PCT,
    INTRADAY_ML_Z_FLOOR,
    INTRADAY_SIGNAL_COLS,
    MACRO_GATE_COLS,
    MASTERFactorGateNet,
    OVERNIGHT_SIGNAL_COLS,
    OVERNIGHT_START_DATE,
    ZERO_ML_RULE_COLS,
    SuperCoreRefreshError,
    _compute_mkt_z_matrix,
    _compute_zero_ml_rule,
    _cs_z_series_by_date,
    verify_pt_checkpoint_finite,
)
from us_supercore.fundamental_demand import (
    FUNDAMENTAL_SIGNAL_COLS,
)


def _build_macro_gate_df(
    treasury_macro_d1: pd.DataFrame,
    market_opt_iv_d1: pd.DataFrame,
    start_date: str = OVERNIGHT_START_DATE,
) -> pd.DataFrame:
    """Build strictly D-1 aligned `supercore_macro_gate_d1.parquet`."""
    tm = treasury_macro_d1.copy()
    if "date" in tm.columns:
        tm["date"] = pd.to_datetime(tm["date"])
        tm = tm.set_index("date")
    else:
        tm.index = pd.to_datetime(tm.index)
    tm = tm.sort_index()

    iv = market_opt_iv_d1.copy()
    if "date" in iv.columns:
        iv["date"] = pd.to_datetime(iv["date"])
        iv = iv.set_index("date")
    else:
        iv.index = pd.to_datetime(iv.index)
    iv = iv.sort_index()

    req_tm = ("ust_2y", "ust_10y", "yc_2s10s", "yc_3m10y", "yc_butterfly_2_5_10", "d_ust2y_20d", "d_ust2y_60d")
    missing_tm = [c for c in req_tm if c not in tm.columns]
    if missing_tm:
        raise SuperCoreRefreshError(f"Missing Treasury columns in market_treasury_macro_d1: {missing_tm}")

    req_iv = ("opt_vix", "opt_vix3m", "opt_skew", "opt_vrp")
    missing_iv = [c for c in req_iv if c not in iv.columns]
    if missing_iv:
        raise SuperCoreRefreshError(f"Missing Opt-IV columns in market_opt_iv_d1: {missing_iv}")

    dates_idx = tm.index[tm.index >= pd.Timestamp(start_date)]
    if len(dates_idx) == 0:
        raise SuperCoreRefreshError(f"No macro dates >= {start_date}")

    tm_s = tm.reindex(dates_idx).ffill()
    iv_s = iv.reindex(dates_idx).ffill()

    d20 = pd.to_numeric(tm_s["d_ust2y_20d"], errors="coerce")
    d60 = pd.to_numeric(tm_s["d_ust2y_60d"], errors="coerce")
    rate_shock = ((d20 > 0.40) | (d60 > 0.75)).fillna(False).astype(bool)

    out = pd.DataFrame(
        {
            "date": dates_idx.strftime("%Y-%m-%d"),
            "ust_2y": pd.to_numeric(tm_s["ust_2y"], errors="coerce").astype(np.float64),
            "ust_10y": pd.to_numeric(tm_s["ust_10y"], errors="coerce").astype(np.float64),
            "yc_2s10s": pd.to_numeric(tm_s["yc_2s10s"], errors="coerce").astype(np.float64),
            "yc_3m10y": pd.to_numeric(tm_s["yc_3m10y"], errors="coerce").astype(np.float64),
            "yc_butterfly_2_5_10": pd.to_numeric(tm_s["yc_butterfly_2_5_10"], errors="coerce").astype(np.float64),
            "d_ust2y_20d": d20.astype(np.float64),
            "d_ust2y_60d": d60.astype(np.float64),
            "rate_shock_flag": rate_shock,
            "vix_d1": pd.to_numeric(iv_s["opt_vix"], errors="coerce").astype(np.float64),
            "vix3m_d1": pd.to_numeric(iv_s["opt_vix3m"], errors="coerce").astype(np.float64),
            "skew_d1": pd.to_numeric(iv_s["opt_skew"], errors="coerce").astype(np.float64),
            "vrp_d1": pd.to_numeric(iv_s["opt_vrp"], errors="coerce").astype(np.float64),
        }
    )
    num_cols = [c for c in MACRO_GATE_COLS if c not in ("date", "rate_shock_flag")]
    for c in num_cols:
        if not np.isfinite(out[c].to_numpy(dtype=np.float64)).all():
            bad_cnt = int((~np.isfinite(out[c].to_numpy(dtype=np.float64))).sum())
            raise SuperCoreRefreshError(f"Non-finite values in supercore_macro_gate_d1.{c}: {bad_cnt}")
    return out[list(MACRO_GATE_COLS)].reset_index(drop=True)


def _format_intraday_short_signals(
    wf_df: pd.DataFrame,
    *,
    ml_z_series: pd.Series | np.ndarray,
    ret_col: str = "ret_sh_ib_be_a50_f10",
    ml_z_floor: float = INTRADAY_ML_Z_FLOOR,
) -> pd.DataFrame:
    """Format strictly causal SHORT candidate signals (`be_a50_f10`) matching frozen schema."""
    df = wf_df.copy()
    df["d"] = df["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    if "is_event_0940" in df.columns:
        df = df[df["is_event_0940"].fillna(False).astype(bool)].copy()
    if df.empty:
        return pd.DataFrame(columns=list(INTRADAY_SIGNAL_COLS))

    ml_z_arr = np.asarray(ml_z_series, dtype=np.float32)
    if len(ml_z_arr) != len(df):
        raise SuperCoreRefreshError(f"ml_z length mismatch: {len(ml_z_arr)} != {len(df)}")
    if not np.isfinite(ml_z_arr).all():
        raise SuperCoreRefreshError("Non-finite ml_z detected in intraday short signal builder")

    df["ml_z_short"] = ml_z_arr
    if "open_0940" not in df.columns:
        df["open_0940"] = (df["open_1d"] * (1.0 + df["b1_ret"].fillna(0.0))).astype(np.float32)
    df["stop_pct"] = np.maximum(0.025, 2.0 * df["vol20"].fillna(0.02).to_numpy(dtype=np.float64)).astype(np.float32)

    masks = compute_v25_trigger_masks(df)
    m_sh = masks["c_short"] & (df["ml_z_short"] >= float(ml_z_floor))
    if not m_sh.any():
        return pd.DataFrame(columns=list(INTRADAY_SIGNAL_COLS))

    sub = df.loc[m_sh].copy()
    c_s2_sub = masks["c_s2"].loc[m_sh]
    c_s3_sub = masks["c_s3"].loc[m_sh]

    sym_col = "symbol" if "symbol" in sub.columns else "sym"
    pre_qmin_s = sub["pre_qmin"].fillna(0.0) if "pre_qmin" in sub.columns else 0.0
    ml_z_v = sub["ml_z_short"].astype(np.float32)
    prio = (
        sub["gap_z"].abs()
        * (1.0 + (-pre_qmin_s).clip(0.0, 1.0))
        * (1.0 + 0.4 * ml_z_v.clip(-1.0, 3.0))
    ).astype(np.float32)
    trigger = np.where(c_s2_sub, "S2_Overheat", np.where(c_s3_sub, "S3_ExtGap", "S1_BadNews"))

    if ret_col not in sub.columns:
        raise SuperCoreRefreshError(f"Missing intraday exit return column {ret_col!r}")
    ret_exec = pd.to_numeric(sub[ret_col], errors="coerce").astype(np.float32)
    if not np.isfinite(ret_exec.to_numpy(dtype=np.float64)).all():
        raise SuperCoreRefreshError(f"Non-finite ret_exec values in {ret_col!r}")

    out = pd.DataFrame(
        {
            "d": sub["d"].astype(str),
            "symbol": sub[sym_col].astype(str),
            "side": "SHORT",
            "trigger": trigger,
            "open_0940": pd.to_numeric(sub["open_0940"], errors="coerce").astype(np.float32),
            "ret_exec": ret_exec,
            "stop_pct": sub["stop_pct"].astype(np.float32),
            "be_arm_pct": np.float32(BE_ARM_PCT),
            "be_lock_pct": np.float32(BE_LOCK_PCT),
            "ml_z": ml_z_v,
            "gap_z": pd.to_numeric(sub["gap_z"], errors="coerce").astype(np.float32),
            "prio": prio,
            "gap": pd.to_numeric(sub.get("gap", 0.0), errors="coerce").fillna(0.0).astype(np.float32),
            "dv20": pd.to_numeric(sub.get("dv20", 0.0), errors="coerce").fillna(0.0).astype(np.float32),
            "vol20": pd.to_numeric(sub.get("vol20", 0.02), errors="coerce").fillna(0.02).astype(np.float32),
            "b1_ret": pd.to_numeric(sub.get("b1_ret", 0.0), errors="coerce").fillna(0.0).astype(np.float32),
            "cloc5": pd.to_numeric(sub.get("cloc5", 0.5), errors="coerce").fillna(0.5).astype(np.float32),
            "pre_cnt": pd.to_numeric(sub.get("pre_cnt", 0.0), errors="coerce").fillna(0.0).astype(np.float32),
            "pre_qm": pd.to_numeric(sub.get("pre_qm", 0.0), errors="coerce").fillna(0.0).astype(np.float32),
            "pre_qmin": pd.to_numeric(sub.get("pre_qmin", 0.0), errors="coerce").fillna(0.0).astype(np.float32),
            "pre_qmax": pd.to_numeric(sub.get("pre_qmax", 0.0), errors="coerce").fillna(0.0).astype(np.float32),
            "mom_5d": pd.to_numeric(sub.get("mom_5d", 0.0), errors="coerce").fillna(0.0).astype(np.float32),
            "pos_20d": pd.to_numeric(sub.get("pos_20d", 0.5), errors="coerce").fillna(0.5).astype(np.float32),
            "ib_exit_name": "be_a50_f10",
            "ib_exit_mode": "breakeven",
        }
    )
    out = (
        out.sort_values(["d", "prio", "symbol"], ascending=[True, False, True])
        .drop_duplicates(subset=["d", "symbol"], keep="first")
        .reset_index(drop=True)
    )
    return out[list(INTRADAY_SIGNAL_COLS)]


def _predict_intraday_short_single_day(
    day_df: pd.DataFrame,
    *,
    feats_short: Sequence[str],
    mkt_cols: Sequence[str],
    mkt_scale_div: Sequence[float] | None,
    lgb_path: Path,
    cat_path: Path,
    gate_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run LGB + CatBoost + 5-seed Gate inference for a single trading day with fail-closed feature & weight checks."""
    verify_pt_checkpoint_finite(gate_path)
    req_cols = sorted(set(feats_short) | set(mkt_cols))
    missing_cols = [c for c in req_cols if c not in day_df.columns]
    if missing_cols:
        raise SuperCoreRefreshError(
            f"Missing required intraday feature/market columns for {gate_path.name} (fail-closed): {missing_cols}"
        )

    df_d = day_df.copy()
    for c in mkt_cols:
        vals = pd.to_numeric(df_d[c], errors="coerce")
        if vals.isna().all():
            raise SuperCoreRefreshError(
                f"Intraday market feature {c!r} is 100% NaN for {gate_path.name} (fail-closed)"
            )
        df_d[c] = vals.fillna(0.0).astype(np.float32)
    for c in feats_short:
        df_d[c] = pd.to_numeric(df_d[c], errors="coerce").fillna(0.0).astype(np.float32)

    scale = np.asarray(mkt_scale_div if mkt_scale_div else [1.0] * len(mkt_cols), dtype=np.float32)
    mkt_mat_day = np.clip(df_d[list(mkt_cols)].to_numpy(dtype=np.float32) / scale[None, :], -5.0, 5.0).astype(
        np.float32
    )
    x_mat = _cs_rank_norm(df_d, list(feats_short), "d")

    m_lgb = lgb.Booster(model_file=str(lgb_path))
    m_cat = CatBoostRegressor()
    m_cat.load_model(str(cat_path))
    p_lgb = np.asarray(m_lgb.predict(x_mat), dtype=np.float32)
    p_cat = np.asarray(m_cat.predict(x_mat), dtype=np.float32)

    ckpt = torch.load(gate_path, map_location="cpu", weights_only=False)
    states = list(ckpt.get("states") or ckpt.get("state_dicts") or [])
    xt = torch.from_numpy(x_mat).float().unsqueeze(0)
    mt = torch.from_numpy(mkt_mat_day[0:1]).float()
    pad = torch.zeros((1, len(df_d)), dtype=torch.bool)
    p_gate = np.zeros(len(df_d), dtype=np.float32)
    with torch.no_grad():
        for st in states:
            net = CenturionEventGateNet(int(ckpt["d_feat"]), int(ckpt["d_mkt"]), d_model=32, nhead=4, dropout=0.25)
            net.load_state_dict(st)
            net.eval()
            p_gate += net(xt, mt, pad).squeeze(0).cpu().numpy().astype(np.float32) / float(len(states))

    if not (np.isfinite(p_cat).all() and np.isfinite(p_lgb).all() and np.isfinite(p_gate).all()):
        raise SuperCoreRefreshError(f"Non-finite intraday predictions from {gate_path.name}")
    return p_cat, p_lgb, p_gate


# ---------------------------------------------------------------------------
# Overnight Model Inference Helpers (Last-Fold Trees + 5-Seed MASTER-Gate)
# ---------------------------------------------------------------------------


def _infer_overnight_models_on_dates(
    panel_df: pd.DataFrame,
    mkt_all: pd.DataFrame,
    target_dates: Sequence[pd.Timestamp],
    *,
    models_dir: Path,
) -> pd.DataFrame:
    """Run last-fold `s4_g0_optiv_h40`, `s4_g3_optiv_h20`, and `s4_g5_ap_full_h20` on `target_dates`.

    Strictly causal:
    - Cross-sectional feature ranks computed strictly within each individual `date` (zero cross-day leak).
    - Market-state Z-scores computed via expanding window strictly `<= date` on `mkt_all`.
    - Enforces 100% finite weights & predictions (zero silent fallback).
    """
    t_set = {pd.Timestamp(d).normalize() for d in target_dates}
    sub = panel_df[panel_df["date"].isin(t_set)].sort_values(["date", "symbol"]).reset_index(drop=True)
    if sub.empty:
        raise SuperCoreRefreshError("No panel rows found for requested target_dates")

    # Load metas & verify all checkpoints first (fail fast before compute)
    g_cfgs: dict[str, dict[str, Any]] = {}
    all_feat_cols: set[str] = set()
    for gname in ("s4_g0_optiv_h40", "s4_g3_optiv_h20"):
        gdir = models_dir / gname
        tmeta = json.loads((gdir / "trees_meta.json").read_text(encoding="utf-8"))
        tree_spec = [(str(f), int(s)) for f, s in tmeta["tree_spec"]]
        g_cfgs[gname] = {"tree_spec": tree_spec, "dir": gdir}
        all_feat_cols.update(f for f, _ in tree_spec)

    g5_dir = models_dir / "s4_g5_ap_full_h20"
    g5_pt = g5_dir / "master_gate_5s.pt"
    verify_pt_checkpoint_finite(g5_pt)
    g5_ckpt = torch.load(g5_pt, map_location="cpu", weights_only=False)
    mg_spec = [(str(f), int(s)) for f, s in g5_ckpt["mono_spec"]]
    mg_mkt_cols = [str(c) for c in g5_ckpt["mkt_cols"]]
    all_feat_cols.update(f for f, _ in mg_spec)

    missing_feats = [c for c in sorted(all_feat_cols) if c not in sub.columns]
    if missing_feats:
        raise SuperCoreRefreshError(f"Missing required overnight model feature columns: {missing_feats}")

    # Cross-sectional rank-normalization strictly within each target date
    rk_df = pd.DataFrame(index=sub.index)
    grp = sub.groupby("date", sort=False)
    for c in sorted(all_feat_cols):
        rk = grp[c].rank(pct=True)
        rk_df[c] = (rk * 2.0 - 1.0).fillna(0.0).astype(np.float32)

    out = sub[["date", "symbol"]].copy()

    # 1. Compact 22f Opt-IV H40 & H20 Monotone Trees (LGB + CatBoost)
    for gname in ("s4_g0_optiv_h40", "s4_g3_optiv_h20"):
        gdir = g_cfgs[gname]["dir"]
        t_feats = [f for f, _ in g_cfgs[gname]["tree_spec"]]
        x_tree = rk_df[t_feats].to_numpy(dtype=np.float32)
        m_lgb = lgb.Booster(model_file=str(gdir / "lgb_seed0.txt"))
        m_cat = CatBoostRegressor()
        m_cat.load_model(str(gdir / "cat_seed0.cbm"))
        p_lgb = np.asarray(m_lgb.predict(x_tree), dtype=np.float32)
        p_cat = np.asarray(m_cat.predict(x_tree), dtype=np.float32)
        if not (np.isfinite(p_lgb).all() and np.isfinite(p_cat).all()):
            raise SuperCoreRefreshError(f"Non-finite tree predictions in {gname}")
        out[f"{gname}_lgb"] = p_lgb
        out[f"{gname}_cat"] = p_cat

    # 2. Treasury-Gated AlphaPilot 5-seed MASTER-Gate H20 (`s4_g5_ap_full_h20`)
    train_start = pd.Timestamp(g5_ckpt.get("train_start_date", "2015-06-01"))
    max_t = max(t_set)
    mkt_hist = mkt_all.copy()
    mkt_hist.index = pd.to_datetime(mkt_hist.index)
    mkt_hist = mkt_hist.sort_index()
    # Strictly <= max_t so expanding Z-score is 100% causal (truncation invariant!)
    mkt_cal = mkt_hist.index[(mkt_hist.index >= train_start) & (mkt_hist.index <= max_t)]
    if len(mkt_cal) == 0:
        raise SuperCoreRefreshError("Empty market state calendar for MASTER-Gate inference")
    mkt_z_all = _compute_mkt_z_matrix(mkt_hist.loc[mkt_cal], mkt_cal, mg_mkt_cols)
    mkt_z_by_date = {pd.Timestamp(d).normalize(): mkt_z_all[i] for i, d in enumerate(mkt_cal)}

    states = list(g5_ckpt["state_dicts"])
    models: list[MASTERFactorGateNet] = []
    for sd in states:
        net = MASTERFactorGateNet(d_feat=len(mg_spec), d_mkt=len(mg_mkt_cols), d_model=32, nhead=4, dropout=0.2)
        net.load_state_dict(sd)
        net.eval()
        models.append(net)

    mg_preds = np.full(len(sub), np.nan, dtype=np.float32)
    x_mg_all = np.column_stack([rk_df[f].to_numpy(dtype=np.float32) * float(sgn) for f, sgn in mg_spec])

    with torch.no_grad():
        for d_val, idxs in sub.groupby("date", sort=True).groups.items():
            d_ts = pd.Timestamp(d_val).normalize()
            if d_ts not in mkt_z_by_date:
                raise SuperCoreRefreshError(f"Market state missing date {d_ts.strftime('%Y-%m-%d')} for MASTER-Gate")
            pos = np.asarray(idxs, dtype=np.int64)
            xt = torch.from_numpy(x_mg_all[pos]).float().unsqueeze(0)
            mt = torch.from_numpy(mkt_z_by_date[d_ts]).float().unsqueeze(0)
            pad = torch.zeros((1, len(pos)), dtype=torch.bool)
            acc = np.zeros(len(pos), dtype=np.float64)
            for net in models:
                acc += net(xt, mt, pad).squeeze(0).cpu().numpy().astype(np.float64) / float(len(models))
            if not np.isfinite(acc).all():
                raise SuperCoreRefreshError(f"Non-finite MASTER-Gate predictions on {d_ts.strftime('%Y-%m-%d')}")
            mg_preds[pos] = acc.astype(np.float32)

    out["s4_g5_ap_full_h20_mg5"] = mg_preds
    return out


def _infer_fundamental_models_on_dates(
    panel_df: pd.DataFrame,
    mkt_all: pd.DataFrame,
    target_dates: Sequence[pd.Timestamp],
    *,
    models_dir: Path,
    model_subdir: str = "fund_v1",
    file_prefix: str = "fund_v1",
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run last-fold `fund_v1` or `dyn_v2` (H40/H20 conditioned-liquidity + PIT demand trees & 5-seed MASTER-Gate).

    Strictly causal:
    - Cross-sectional feature ranks computed strictly within each individual `date` (zero cross-day leak).
    - Market-state Z-scores computed via expanding window strictly `<= max(target_dates)`.
    - Enforces 100% finite checkpoint weights & predictions (fail-closed).
    """
    t_set = {pd.Timestamp(d).normalize() for d in target_dates}
    sub = panel_df[panel_df["date"].isin(t_set)].sort_values(["date", "symbol"]).reset_index(drop=True)
    if sub.empty:
        raise SuperCoreRefreshError("No panel rows found for requested fundamental target_dates")

    fdir = Path(models_dir).expanduser() / model_subdir
    meta_p = fdir / f"{file_prefix}_meta.json"
    if not meta_p.is_file():
        raise SuperCoreRefreshError(f"Missing {file_prefix} model metadata: {meta_p}")
    fmeta = json.loads(meta_p.read_text(encoding="utf-8"))
    tree_spec = [(str(f), int(s)) for f, s in fmeta["tree_spec"]]
    ens_w = {str(k): float(v) for k, v in (fmeta.get("ensemble_weights") or {}).items()}
    if not ens_w:
        ens_w = {"z_rule_35": 0.30, "z_tree_cond": 0.35, "z_mg_fund": 0.20, "z_demand_fund": 0.15}

    mg_pt = fdir / f"{file_prefix}_mg_5s.pt"
    verify_pt_checkpoint_finite(mg_pt)
    mg_ckpt = torch.load(mg_pt, map_location="cpu", weights_only=False)
    mg_spec = [(str(f), int(s)) for f, s in mg_ckpt["mono_spec"]]
    mg_mkt_cols = [str(c) for c in mg_ckpt["mkt_cols"]]

    all_feat_cols = sorted({f for f, _ in tree_spec} | {f for f, _ in mg_spec})
    cond_missing = {"cond_log_dv_20d", "blowoff_ext_pen"} & (set(all_feat_cols) - set(sub.columns))
    if cond_missing and {"idio_mom_120d", "anal_fb_60d", "mom_252_21", "high_252_ratio", "log_dv_20d"}.issubset(
        sub.columns
    ):
        from us_supercore.fundamental_demand import compute_trend_conditioned_features

        sub = compute_trend_conditioned_features(sub)
    missing_feat_cols = [c for c in all_feat_cols if c not in sub.columns]
    if missing_feat_cols:
        raise SuperCoreRefreshError(
            f"Missing required feature columns for {file_prefix} inference (refusing silent 0.0 fallback): {missing_feat_cols}"
        )
    rk_df = pd.DataFrame(index=sub.index)
    grp = sub.groupby("date", sort=False)
    for c in all_feat_cols:
        rk = grp[c].rank(pct=True)
        rk_df[c] = (rk * 2.0 - 1.0).fillna(0.0).astype(np.float32)

    out = sub[["date", "symbol"]].copy()

    # 1. H40 & H20 Conditioned-Liquidity + PIT Demand Trees (LGB + CatBoost)
    t_feats = [f for f, _ in tree_spec]
    x_tree = rk_df[t_feats].to_numpy(dtype=np.float32)
    for horizon in ("h40", "h20"):
        lgb_p = fdir / f"{file_prefix}_{horizon}_lgb.txt"
        cat_p = fdir / f"{file_prefix}_{horizon}_cat.cbm"
        if not lgb_p.is_file() or not cat_p.is_file():
            raise SuperCoreRefreshError(f"Missing {file_prefix} {horizon} tree weights in {fdir}")
        m_lgb = lgb.Booster(model_file=str(lgb_p))
        m_cat = CatBoostRegressor()
        m_cat.load_model(str(cat_p))
        p_lgb = np.asarray(m_lgb.predict(x_tree), dtype=np.float32)
        p_cat = np.asarray(m_cat.predict(x_tree), dtype=np.float32)
        if not (np.isfinite(p_lgb).all() and np.isfinite(p_cat).all()):
            raise SuperCoreRefreshError(f"Non-finite {file_prefix} {horizon} tree predictions")
        out[f"{file_prefix}_{horizon}_lgb"] = p_lgb
        out[f"{file_prefix}_{horizon}_cat"] = p_cat

    # 2. 5-Seed MASTER-FactorGate (`fund_v1_mg_5s.pt`)
    train_start = pd.Timestamp(mg_ckpt.get("train_start_date", "2015-06-01"))
    max_t = max(t_set)
    mkt_hist = mkt_all.copy()
    mkt_hist.index = pd.to_datetime(mkt_hist.index).normalize()
    mkt_hist = mkt_hist.sort_index()
    mkt_cal = mkt_hist.index[(mkt_hist.index >= train_start) & (mkt_hist.index <= max_t)]
    if len(mkt_cal) == 0:
        raise SuperCoreRefreshError(f"Empty market state calendar for {file_prefix} MASTER-Gate inference")
    mkt_z_all = _compute_mkt_z_matrix(mkt_hist.loc[mkt_cal], mkt_cal, mg_mkt_cols)
    mkt_z_by_date = {pd.Timestamp(d).normalize(): mkt_z_all[i] for i, d in enumerate(mkt_cal)}

    states = list(mg_ckpt["state_dicts"])
    models: list[MASTERFactorGateNet] = []
    for sd in states:
        net = MASTERFactorGateNet(
            d_feat=len(mg_spec),
            d_mkt=len(mg_mkt_cols),
            d_model=int(mg_ckpt.get("d_model", 32)),
            nhead=int(mg_ckpt.get("nhead", 4)),
            dropout=float(mg_ckpt.get("dropout", 0.2)),
        )
        net.load_state_dict(sd)
        net.eval()
        models.append(net)

    mg_preds = np.full(len(sub), np.nan, dtype=np.float32)
    x_mg_all = np.column_stack([rk_df[f].to_numpy(dtype=np.float32) * float(sgn) for f, sgn in mg_spec])

    with torch.no_grad():
        for d_val, idxs in sub.groupby("date", sort=True).groups.items():
            d_ts = pd.Timestamp(d_val).normalize()
            if d_ts not in mkt_z_by_date:
                raise SuperCoreRefreshError(
                    f"Market state missing date {d_ts.strftime('%Y-%m-%d')} for {file_prefix} MASTER-Gate"
                )
            pos = np.asarray(idxs, dtype=np.int64)
            xt = torch.from_numpy(x_mg_all[pos]).float().unsqueeze(0)
            mt = torch.from_numpy(mkt_z_by_date[d_ts]).float().unsqueeze(0)
            pad = torch.zeros((1, len(pos)), dtype=torch.bool)
            acc = np.zeros(len(pos), dtype=np.float64)
            for net in models:
                acc += net(xt, mt, pad).squeeze(0).cpu().numpy().astype(np.float64) / float(len(models))
            if not np.isfinite(acc).all():
                raise SuperCoreRefreshError(f"Non-finite {file_prefix} MASTER-Gate predictions on {d_ts.strftime('%Y-%m-%d')}")
            mg_preds[pos] = acc.astype(np.float32)

    out[f"{file_prefix}_mg_5s"] = mg_preds
    return out, ens_w


def _compose_fundamental_signals_df(
    panel_with_sc: pd.DataFrame,
    preds_df: pd.DataFrame,
    *,
    ensemble_weights: dict[str, float] | None = None,
    file_prefix: str = "fund_v1",
    extra_cols: Sequence[str] = (),
) -> pd.DataFrame:
    """Assemble exact frozen contract `supercore_fundamental_signals.parquet` (or `supercore_dynamic_signals.parquet`)."""
    w = ensemble_weights or {"z_rule_35": 0.30, "z_tree_cond": 0.35, "z_mg_fund": 0.20, "z_demand_fund": 0.15}
    df = panel_with_sc.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()

    p = preds_df.copy()
    p["date"] = pd.to_datetime(p["date"]).dt.normalize()
    p["symbol"] = p["symbol"].astype(str).str.strip().str.upper()

    merged = df.merge(
        p[
            [
                "date",
                "symbol",
                f"{file_prefix}_h40_lgb",
                f"{file_prefix}_h40_cat",
                f"{file_prefix}_h20_lgb",
                f"{file_prefix}_h20_cat",
                f"{file_prefix}_mg_5s",
            ]
        ],
        on=["date", "symbol"],
        how="left",
    ).sort_values(["date", "symbol"]).reset_index(drop=True)

    t40 = 0.5 * (
        _cs_z_series_by_date(merged, f"{file_prefix}_h40_lgb")
        + _cs_z_series_by_date(merged, f"{file_prefix}_h40_cat")
    )
    t20 = 0.5 * (
        _cs_z_series_by_date(merged, f"{file_prefix}_h20_lgb")
        + _cs_z_series_by_date(merged, f"{file_prefix}_h20_cat")
    )
    z_tree_cond = (0.5 * t40 + 0.5 * t20).astype(np.float64)
    z_mg_fund = _cs_z_series_by_date(merged, f"{file_prefix}_mg_5s").astype(np.float64)

    if "z_rule_35" in merged.columns and merged["z_rule_35"].notna().all():
        z_rule = pd.to_numeric(merged["z_rule_35"], errors="coerce").astype(np.float64)
    else:
        merged["_zero_ml_rule"] = _compute_zero_ml_rule(merged, date_col="date")
        z_rule = _cs_z_series_by_date(merged, "_zero_ml_rule").astype(np.float64)

    z_demand = pd.to_numeric(merged["z_demand_fund"], errors="coerce").fillna(0.0).astype(np.float64)

    score_raw = (
        float(w.get("z_rule_35", 0.30)) * z_rule
        + float(w.get("z_tree_cond", 0.35)) * z_tree_cond
        + float(w.get("z_mg_fund", 0.20)) * z_mg_fund
        + float(w.get("z_demand_fund", 0.15)) * z_demand
    ).astype(np.float64)

    pit_qv_fb = pd.to_numeric(merged.get("pit_quality_veto", 0.0), errors="coerce").fillna(0.0) > 0.5
    if "is_quality_vetoed" in merged.columns:
        qv_raw = merged["is_quality_vetoed"]
        qv = qv_raw.where(qv_raw.notna(), pit_qv_fb).astype(bool)
    else:
        qv = pit_qv_fb.astype(bool)
    blowoff = merged["is_blowoff_reversal"].fillna(False).astype(bool)
    veto_any = (qv | blowoff).to_numpy(dtype=bool)
    score_final = np.where(veto_any, -9.0, score_raw.to_numpy(dtype=np.float64)).astype(np.float64)

    for col_name, arr in (
        ("z_tree_cond", z_tree_cond.to_numpy(dtype=np.float64)),
        ("z_demand_fund", z_demand.to_numpy(dtype=np.float64)),
        ("score_fund_raw_pre_veto", score_raw.to_numpy(dtype=np.float64)),
        ("score_supercore_fund", score_final),
    ):
        bad = int((~np.isfinite(arr)).sum())
        if bad > 0:
            raise SuperCoreRefreshError(f"Non-finite values in fundamental signal column {col_name!r}: {bad}/{len(arr)}")

    def _f32(col: str) -> np.ndarray:
        if col in merged.columns:
            return pd.to_numeric(merged[col], errors="coerce").to_numpy(dtype=np.float32)
        return np.full(len(merged), np.nan, dtype=np.float32)

    out = pd.DataFrame(
        {
            "date": merged["date"].dt.strftime("%Y-%m-%d"),
            "symbol": merged["symbol"].astype(str),
            "score_supercore_fund": score_final,
            "score_fund_raw_pre_veto": score_raw.to_numpy(dtype=np.float64),
            "z_demand_fund": z_demand.to_numpy(dtype=np.float32),
            "z_tree_cond": z_tree_cond.to_numpy(dtype=np.float32),
            "is_blowoff_reversal": blowoff.to_numpy(dtype=bool),
            "demand_cycle_stage": merged["demand_cycle_stage"].astype(str),
            "sc_ecosystem": merged["sc_ecosystem"].astype(str),
            "sc_ecosystem_label": merged["sc_ecosystem_label"].astype(str),
            "pit_inv_tightness": _f32("pit_inv_tightness"),
            "pit_dio_days": _f32("pit_dio_days"),
            "pit_dio_yoy_delta": _f32("pit_dio_yoy_delta"),
            "pit_gm_ttm": _f32("pit_gm_ttm"),
            "pit_gm_qoq_delta": _f32("pit_gm_qoq_delta"),
            "pit_rev_yoy": _f32("pit_rev_yoy"),
            "pit_rev_accel": _f32("pit_rev_accel"),
            "pit_backlog_yoy": _f32("pit_backlog_yoy"),
            "pit_capex_yoy": _f32("pit_capex_yoy"),
            "sc_customer_capex_pull": _f32("sc_customer_capex_pull"),
            "sc_upstream_confirm": _f32("sc_upstream_confirm"),
            "sc_peer_breadth": _f32("sc_peer_breadth"),
            **{ec: _f32(ec) for ec in extra_cols},
        }
    )
    return out[[*FUNDAMENTAL_SIGNAL_COLS, *extra_cols]].reset_index(drop=True)


def _compose_overnight_signals_df(
    base_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    orth_df: pd.DataFrame,
    opt_beta_skew_df: pd.DataFrame,
) -> pd.DataFrame:
    """Assemble exact `supercore_overnight_signals.parquet` schema (`Het_G5MG20_VetoHard`)."""
    base_keep = ["date", "symbol", *[c for c in ZERO_ML_RULE_COLS if c in base_df.columns]]
    df = base_df[base_keep].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["symbol"] = df["symbol"].astype(str)

    p = preds_df.copy()
    p["date"] = pd.to_datetime(p["date"]).dt.normalize()
    p["symbol"] = p["symbol"].astype(str)

    merged = df.merge(
        p[
            [
                "date",
                "symbol",
                "s4_g0_optiv_h40_lgb",
                "s4_g0_optiv_h40_cat",
                "s4_g3_optiv_h20_lgb",
                "s4_g3_optiv_h20_cat",
                "s4_g5_ap_full_h20_mg5",
            ]
        ],
        on=["date", "symbol"],
        how="left",
    )

    orth = orth_df.copy()
    orth["date"] = pd.to_datetime(orth["date"]).dt.normalize()
    orth["symbol"] = orth["symbol"].astype(str)
    orth_cols = [
        "date",
        "symbol",
        "pit_quality_veto",
        "pit_fragile_score",
        "sue_std_8q",
        "ins_buy_owners_60d",
        "ins_net_dollar_to_dv_90d",
        "ats_ratio_5_60",
    ]
    orth_avail = [c for c in orth_cols if c in orth.columns]
    merged = merged.merge(
        orth[orth_avail].drop_duplicates(["date", "symbol"], keep="last"),
        on=["date", "symbol"],
        how="left",
    )

    obs = opt_beta_skew_df.copy()
    obs["date"] = pd.to_datetime(obs["date"]).dt.normalize()
    obs["symbol"] = obs["symbol"].astype(str)
    merged = merged.merge(
        obs[["date", "symbol", "opt_beta_skew_60"]].drop_duplicates(["date", "symbol"], keep="last"),
        on=["date", "symbol"],
        how="left",
    )

    merged = merged.sort_values(["date", "symbol"]).reset_index(drop=True)

    def _num_col(col: str, default: float) -> pd.Series:
        if col in merged.columns:
            return pd.to_numeric(merged[col], errors="coerce")
        return pd.Series(default, index=merged.index, dtype=np.float64)

    # 1. Zero-ML rule anchor (35%)
    merged["_zero_ml_rule"] = _compute_zero_ml_rule(merged, date_col="date")
    z_rule = _cs_z_series_by_date(merged, "_zero_ml_rule")

    # 2. Compact 22f Opt-IV H40 + H20 monotone trees (35%)
    t40 = 0.5 * (
        _cs_z_series_by_date(merged, "s4_g0_optiv_h40_lgb")
        + _cs_z_series_by_date(merged, "s4_g0_optiv_h40_cat")
    )
    t20 = 0.5 * (
        _cs_z_series_by_date(merged, "s4_g3_optiv_h20_lgb")
        + _cs_z_series_by_date(merged, "s4_g3_optiv_h20_cat")
    )
    z_tree_mh = 0.5 * t40 + 0.5 * t20

    # 3. Treasury-gated AlphaPilot 5-seed MASTER-Gate H20 (30%)
    z_mg20 = _cs_z_series_by_date(merged, "s4_g5_ap_full_h20_mg5")

    score_raw = (0.35 * z_rule + 0.35 * z_tree_mh + 0.30 * z_mg20).astype(np.float64)
    veto_flag = (_num_col("pit_quality_veto", 0.0).fillna(0.0) > 0.5).astype(bool)
    score_sc = np.where(veto_flag.to_numpy(dtype=bool), -9.0, score_raw.to_numpy(dtype=np.float64))

    for name, arr in (
        ("z_rule_35", z_rule.to_numpy(dtype=np.float64)),
        ("z_tree_mh_35", z_tree_mh.to_numpy(dtype=np.float64)),
        ("z_mg20_ap_30", z_mg20.to_numpy(dtype=np.float64)),
        ("score_raw_pre_veto", score_raw.to_numpy(dtype=np.float64)),
        ("score_supercore", score_sc),
    ):
        bad = int((~np.isfinite(arr)).sum())
        if bad > 0:
            raise SuperCoreRefreshError(f"Non-finite values in overnight signal column {name!r}: {bad}/{len(arr)}")

    out = pd.DataFrame(
        {
            "date": merged["date"].dt.strftime("%Y-%m-%d"),
            "symbol": merged["symbol"].astype(str),
            "score_supercore": score_sc.astype(np.float64),
            "score_raw_pre_veto": score_raw.to_numpy(dtype=np.float64),
            "z_rule_35": z_rule.to_numpy(dtype=np.float32),
            "z_tree_mh_35": z_tree_mh.to_numpy(dtype=np.float32),
            "z_mg20_ap_30": z_mg20.to_numpy(dtype=np.float32),
            "is_quality_vetoed": veto_flag.to_numpy(dtype=bool),
            "pit_fragile_score": _num_col("pit_fragile_score", 0.0).fillna(0.0).astype(np.float32),
            "sue_std_8q": _num_col("sue_std_8q", np.nan).astype(np.float32),
            "ins_buy_owners_60d": _num_col("ins_buy_owners_60d", 0.0).fillna(0.0).astype(np.float32),
            "ins_net_dollar_to_dv_90d": _num_col("ins_net_dollar_to_dv_90d", 0.0).fillna(0.0).astype(np.float32),
            "ats_ratio_5_60": _num_col("ats_ratio_5_60", np.nan).astype(np.float32),
            "opt_beta_skew_60": _num_col("opt_beta_skew_60", np.nan).astype(np.float32),
        }
    )
    return out[list(OVERNIGHT_SIGNAL_COLS)].reset_index(drop=True)
