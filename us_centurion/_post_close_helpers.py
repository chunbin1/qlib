"""Fail-closed post-close helpers for US Centurion (`zero_ml_rule` & 5-seed H40/H10 MASTER-Gate)."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch

ZERO_ML_RULE_COLS: tuple[str, ...] = (
    "m5_amihud_20d_fill",
    "idio_mom_120d",
    "fip_cont_60d",
    "anal_fb_60d",
    "fb_sent_20d",
)


def compute_exact_zero_ml_rule(df: pd.DataFrame, *, date_col: str = "date_dt") -> pd.Series:
    """Compute exact 5-factor `zero_ml_rule` matching `03_export_and_audit.py` / `us_apex_recommend.py`.

    Fails closed (`RuntimeError`) if any of the 5 canonical factor columns is absent or all-NaN.
    """
    missing = [c for c in ZERO_ML_RULE_COLS if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"post_close 计算 zero_ml_rule 缺少必需基础因子列（fail-closed，拒绝伪造 2 因子公式）：{missing}"
        )
    all_nan = [c for c in ZERO_ML_RULE_COLS if pd.to_numeric(df[c], errors="coerce").isna().all()]
    if all_nan:
        raise RuntimeError(
            f"post_close 计算 zero_ml_rule 基础因子列全为空（fail-closed）：{all_nan}"
        )
    g = df.groupby(date_col, sort=False)
    rk_amihud = g["m5_amihud_20d_fill"].rank(pct=True).fillna(0.5)
    rk_idio = g["idio_mom_120d"].rank(pct=True).fillna(0.5)
    rk_fip = g["fip_cont_60d"].rank(pct=True).fillna(0.5)
    rk_anal = g["anal_fb_60d"].rank(pct=True).fillna(0.5)
    rk_fb = g["fb_sent_20d"].rank(pct=True).fillna(0.5)
    return ((1.0 - rk_amihud) + rk_idio + rk_fip + 0.5 * rk_anal + 0.5 * rk_fb).astype(np.float32)


def _infer_5seed_master_gate(
    panel_full: pd.DataFrame,
    target_dates: Sequence[pd.Timestamp],
    mkt_raw: pd.DataFrame,
    ckpt_path: Path,
    col_name: str,
) -> pd.DataFrame:
    """Run authentic 5-seed MASTERFactorGateNet inference from `ckpt_path` on `target_dates`."""
    from us_supercore._refresh_common import (
        MASTERFactorGateNet,
        _compute_mkt_z_matrix,
        verify_pt_checkpoint_finite,
    )

    verify_pt_checkpoint_finite(ckpt_path)
    bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    states = list(bundle.get("state_dicts") or bundle.get("states") or [])
    if len(states) < 2:
        raise RuntimeError(
            f"{ckpt_path.name} 仅包含 {len(states)} 个 seed 权重（需要真实多 seed 5s checkpoint），拒绝单种子冒充"
        )
    mono_spec: list[tuple[str, int]] = [(str(c), int(s)) for c, s in bundle["mono_spec"]]
    mkt_cols: list[str] = [str(c) for c in bundle["mkt_cols"]]

    t_set = {pd.Timestamp(d).normalize() for d in target_dates}
    sub = panel_full.copy()
    sub["_dt"] = pd.to_datetime(sub["date"]).dt.normalize()
    sub = sub[sub["_dt"].isin(t_set)].copy().reset_index(drop=True)
    if sub.empty:
        return pd.DataFrame(columns=["date_dt", "symbol", col_name])

    req_feats = [f for f, _ in mono_spec]
    miss = [c for c in req_feats if c not in sub.columns]
    if miss:
        raise RuntimeError(f"{ckpt_path.name} 推理缺少特征列（fail-closed）：{miss}")

    rk_cols: dict[str, np.ndarray] = {}
    for f, sgn in mono_spec:
        rk = pd.to_numeric(sub[f], errors="coerce").groupby(sub["_dt"], sort=False).rank(pct=True)
        rk_cols[f] = ((rk * 2.0 - 1.0).fillna(0.0).to_numpy(dtype=np.float32) * float(sgn))

    mf = mkt_raw.copy()
    if "date" in mf.columns:
        mf["date"] = pd.to_datetime(mf["date"]).dt.normalize()
        mf = mf.set_index("date")
    else:
        mf.index = pd.to_datetime(mf.index).normalize()
    mf = mf[~mf.index.duplicated(keep="last")].sort_index()
    max_t = max(t_set)
    hist_dates = pd.DatetimeIndex(mf.index[mf.index <= max_t])
    for td in sorted(t_set):
        if td not in hist_dates:
            hist_dates = hist_dates.append(pd.DatetimeIndex([td])).sort_values()
    mkt_z = _compute_mkt_z_matrix(mf, hist_dates, mkt_cols)
    d_to_mi = {d: i for i, d in enumerate(hist_dates)}

    nets: list[MASTERFactorGateNet] = []
    for sd in states:
        net = MASTERFactorGateNet(d_feat=len(mono_spec), d_mkt=len(mkt_cols))
        net.load_state_dict(sd)
        net.eval()
        nets.append(net)

    preds = np.full(len(sub), np.nan, dtype=np.float32)
    with torch.no_grad():
        for d_val, grp_idx in sub.groupby("_dt", sort=True).groups.items():
            idx_arr = np.asarray(list(grp_idx), dtype=np.int64)
            x_day = np.column_stack([rk_cols[f][idx_arr] for f, _ in mono_spec]).astype(np.float32)
            x_t = torch.from_numpy(x_day).unsqueeze(0)
            m_t = torch.from_numpy(mkt_z[d_to_mi[pd.Timestamp(d_val)]]).unsqueeze(0)
            pad_t = torch.zeros((1, len(idx_arr)), dtype=torch.bool)
            p_day = np.mean([net(x_t, m_t, pad_t).squeeze(0).numpy() for net in nets], axis=0)
            if not np.isfinite(p_day).all():
                raise RuntimeError(f"{ckpt_path.name} 在 {d_val} 推理产生非有限值（fail-closed）")
            preds[idx_arr] = p_day.astype(np.float32)

    return pd.DataFrame({"date_dt": sub["_dt"], "symbol": sub["symbol"].astype(str), col_name: preds})


def attach_authentic_h40_h10_5s(
    new_dp: pd.DataFrame,
    *,
    panel_full: pd.DataFrame,
    apex_cache: Path,
    models_dir: Path,
    mg_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach authentic `pred_master_h40_5s` & `pred_master_h10_5s` from parquets or 5-seed checkpoints.

    Refuses silent substitution of single-seed `pred_master_gate` into H40/H10 5-seed columns!
    """
    out = new_dp.copy()
    apex_models_dir = Path(apex_cache).parent / "us_apex_models"
    target_dts = sorted(pd.to_datetime(out["date_dt"]).dt.normalize().unique())

    for col_name, pq_name, ckpt_name in (
        ("pred_master_h40_5s", "pred_master_h40_5s.parquet", "master_h40_5s.pt"),
        ("pred_master_h10_5s", "pred_master_h10_5s.parquet", "master_h10_5s.pt"),
    ):
        if col_name in out.columns and out[col_name].notna().any():
            continue
        # 1) Check if column already exists inside pred_master_gate.parquet
        if mg_df is not None and col_name in mg_df.columns and mg_df[col_name].notna().any():
            out = out.merge(
                mg_df[["date_dt", "symbol", col_name]].drop_duplicates(["date_dt", "symbol"], keep="last"),
                on=["date_dt", "symbol"],
                how="left",
            )
            if out[col_name].notna().any():
                continue
            out = out.drop(columns=[col_name], errors="ignore")

        # 2) Check dedicated parquet in apex_cache
        pq_p = apex_cache / pq_name
        if pq_p.is_file():
            sub_p = pd.read_parquet(pq_p)
            if col_name in sub_p.columns:
                sub_p["date_dt"] = pd.to_datetime(sub_p["date"]).dt.normalize()
                out = out.merge(
                    sub_p[["date_dt", "symbol", col_name]].drop_duplicates(["date_dt", "symbol"], keep="last"),
                    on=["date_dt", "symbol"],
                    how="left",
                )
                if out[col_name].notna().any():
                    continue
                out = out.drop(columns=[col_name], errors="ignore")

        # 3) Check authentic 5-seed checkpoint in models_dir or apex_models_dir
        ckpt_p = next(
            (p for p in (models_dir / ckpt_name, apex_models_dir / ckpt_name) if p.is_file()),
            None,
        )
        ms_p = apex_cache / "market_state.parquet"
        if ckpt_p is not None and ms_p.is_file():
            mkt_raw = pd.read_parquet(ms_p)
            inf_df = _infer_5seed_master_gate(panel_full, target_dts, mkt_raw, ckpt_p, col_name)
            out = out.merge(inf_df, on=["date_dt", "symbol"], how="left")
            if out[col_name].notna().any():
                continue
            out = out.drop(columns=[col_name], errors="ignore")

        raise RuntimeError(
            f"post_close 缺少真实的 5-seed 预测列 {col_name}（未在 {pq_name} / pred_master_gate.parquet 找到，"
            f"也缺少 5-seed 权重 {ckpt_name}）。拒绝用单种子 pred_master_gate 冒充 5-seed H40/H10（fail-closed）！"
        )

    return out


def require_columns(df: pd.DataFrame, cols: Sequence[str], *, context: str) -> None:
    """Fail closed with ValueError if any required feature/market column is missing from `df`."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{context} 缺少必填特征/大盘列（fail-closed，拒绝填 0.0 静默降级）：{missing}")
