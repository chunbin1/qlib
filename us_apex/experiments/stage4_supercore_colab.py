#!/usr/bin/env python3
"""Stage 4 Overnight Super-Core Colab A100 Trainer & Unified GPU Dispatcher.

Supports four modes:
  1. --mode train_remote      : Runs on Colab A100-SXM4-80GB (bf16) for 18-fold Expanding Walk-Forward
                                ablation across H=40 (42d embargo) and H=20 (22d embargo), plus optional
                                survivorship-bias-free Mid-Cap expanded universe 18-fold WF.
  2. --mode dispatch_overnight: Host-side packer + uploader + live log streamer + verified downloader
                                to ~/.qlib/us_opt_roadmap/stage4_100cagr/overnight/.
  3. --mode dispatch_intraday : Host-side generic runner for @intraday-v25's prepared training bundle
                                on the SAME active A100 runtime, downloading & verifying non-NaN outputs.
  4. --mode release_colab     : Releases active Colab runtime(s) and asserts active_runtimes == 0.

STRICT SAFETY:
- Zero writes to ~/.qlib/us_hub_v1, us_apex_cache, us_apex_models, us_centurion_cache, us_centurion_models.
- Epsilon strictly INSIDE torch.sqrt(...) in Top-K IC loss to prevent single-sample/zero-var NaN gradients.
- Hard finiteness assertions on EVERY saved .pt checkpoint tensor and EVERY OOS prediction column.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TRAIN_START_DATE = "2015-06-01"
TREE_SEEDS = [42]
MG_SEEDS = [42, 102, 202, 302, 402]

BASE_TREE_SPEC: list[tuple[str, int]] = [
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
]

BASE_MG_SPEC: list[tuple[str, int]] = [
    ("idio_mom_120d", 1),
    ("fip_cont_60d", 1),
    ("fip_cont_120d", 1),
    ("sharpe_mom_120d", 1),
    ("m5_late_early_diff_20d_fill", 1),
    ("anal_fb_60d", 1),
    ("fb_sent_20d", 1),
    ("fb_sent_accel", 1),
    ("earn_pead_score", 1),
    ("earn_fb_decay", 1),
    ("m5_amihud_20d_fill", -1),
    ("ivol_60d", -1),
]

OPT_IV_TREE_SPEC: list[tuple[str, int]] = [
    ("opt_beta_dvix_60", 0),
    ("opt_beta_vrp_60", 0),
    ("opt_beta_term_60", 0),
    ("opt_beta_skew_60", 1),
    ("opt_beta_dvix_x_vrp", 0),
    ("opt_beta_dvix_x_term", 0),
]

OPT_IV_MG_SPEC: list[tuple[str, int]] = [
    ("opt_beta_skew_60", 1),
    ("opt_beta_dvix_x_vrp", -1),
    ("opt_beta_dvix_60", -1),
    ("opt_beta_term_60", -1),
    ("opt_beta_vrp_60", 1),
    ("opt_beta_dvix_x_term", 1),
]

# Candidate AlphaPilot orthogonal stock features aligned strictly to IS (2018-2022) IC signs!
# Sign convention: (col_name, tree_sign, mg_sign); mg_sign == 0 omits from MASTER-Gate softmax w>=0.
ALPHAPILOT_ORTH_CANDIDATES: list[tuple[str, int, int]] = [
    ("ins_buy_owners_60d", 1, 1),
    ("ins_cluster_buy_60d", 0, 0),
    ("ins_csuite_buy_60d", 1, 1),
    ("ins_net_dollar_to_dv_90d", 0, 0),
    ("ins_dip_cluster_buy", 0, 0),
    ("ins_csuite_dump_60d", -1, -1),
    ("ins_officer_fresh_buy_decay", 1, 1),
    ("sue_raw", 0, 0),
    ("sue_std_8q", 1, 1),
    ("sue_decay_40d", 1, 1),
    ("sue_low_analyst_boost", 1, 1),
    ("earn_beat_streak", 1, 1),
    ("log_analysts", 0, 0),
    ("earn_cycle_window_d1", 0, 0),
    ("ats_log_20d", 1, 1),
    ("ats_ratio_5_60", -1, -1),
    ("ats_ret_corr_20d", -1, -1),
    ("retail_frenzy_flag", 1, 1),
    ("trade_count_surge_5_60", 1, 1),
]

ALPHAPILOT_QUALITY_CANDIDATES: list[tuple[str, int, int]] = [
    ("pit_quality_veto", -1, -1),
    ("pit_fragile_x_rate_shock", -1, -1),
    ("pit_fragile_score", 0, 0),
]

DEFAULT_MKT_COLS = [
    "spy_above_sma200", "spy_sma50_200", "spy_mom_20d", "spy_mom_60d", "spy_vol_20d", "spy_vol_60d",
    "qqq_spy_rel_20d", "qqq_spy_rel_60d", "iwm_spy_rel_20d", "tlt_mom_20d", "gld_mom_20d",
    "spx_breadth_50", "spx_breadth_200", "spx_cs_disp_20d",
]

OPT_IV_MKT_COLS = [
    "opt_vix", "opt_vix3m", "opt_vix_term_ratio", "opt_vix_short_slope",
    "opt_vvix", "opt_skew", "opt_vrp", "opt_vrp_z60", "opt_vix_z60",
]

TREASURY_MKT_CANDIDATES = [
    "ust_2y", "ust_10y", "yc_2s10s", "yc_3m10y", "yc_butterfly_2_5_10",
    "d_ust2y_20d", "d_ust2y_60d", "yc_vol_20d",
    "macro_claims_4w_chg", "macro_cpi_3m_chg",
]


def _resolve_dynamic_specs(
    df_cols: set[str],
    mkt_cols_avail: set[str],
) -> tuple[list[tuple[str, int]], list[tuple[str, int]], list[tuple[str, int]], list[tuple[str, int]], list[str]]:
    ap_tree: list[tuple[str, int]] = []
    ap_mg: list[tuple[str, int]] = []
    for col, tsgn, msgn in ALPHAPILOT_ORTH_CANDIDATES:
        if col in df_cols:
            ap_tree.append((col, tsgn))
            if msgn != 0:
                ap_mg.append((col, msgn))

    # Also auto-include any extra ins_*, sue_*, ats_* numeric cols not in canonical list (unconstrained in trees)
    seen = {c for c, _ in ap_tree} | {c for c, _ in BASE_TREE_SPEC} | {c for c, _ in OPT_IV_TREE_SPEC}
    for col in sorted(df_cols):
        if col in seen:
            continue
        if col.startswith(("ins_", "sue_", "ats_", "earn_beat", "retail_")):
            ap_tree.append((col, 0))
            seen.add(col)

    q_tree: list[tuple[str, int]] = []
    q_mg: list[tuple[str, int]] = []
    for col, tsgn, msgn in ALPHAPILOT_QUALITY_CANDIDATES:
        if col in df_cols and col not in seen:
            q_tree.append((col, tsgn))
            if msgn != 0:
                q_mg.append((col, msgn))
            seen.add(col)

    treas_mkt = [c for c in TREASURY_MKT_CANDIDATES if c in mkt_cols_avail]
    return ap_tree, ap_mg, q_tree, q_mg, treas_mkt


def split_train_val_with_embargo(
    all_tr_t: list[int] | np.ndarray,
    embargo_td: int,
    *,
    horizon_td: int | None = None,
    val_frac: float = 0.15,
    min_val: int = 30,
    min_train: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Split sorted training day indices into `(tr_t, va_t)` with a strict embargo gap."""
    arr = np.asarray(all_tr_t, dtype=np.int64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("all_tr_t must be a non-empty 1D sequence of trading-day indices")
    eff_embargo = max(int(embargo_td), int(horizon_td) if horizon_td is not None else 0)
    n_val = max(int(min_val), int(len(arr) * float(val_frac)))
    n_tr = len(arr) - n_val - eff_embargo
    if n_tr < int(min_train):
        raise ValueError(
            f"Insufficient training days after embargo: total={len(arr)}, n_val={n_val}, "
            f"embargo_td={eff_embargo}, remaining_tr={n_tr}"
        )
    tr_t = arr[:n_tr]
    va_t = arr[-n_val:]
    eff_horizon = int(horizon_td) if horizon_td is not None else eff_embargo
    if int(va_t[0]) - int(tr_t[-1]) <= eff_horizon:
        raise AssertionError(
            f"Embargo violation: va_t[0]={int(va_t[0])} - tr_t[-1]={int(tr_t[-1])} <= horizon={eff_horizon}"
        )
    return tr_t, va_t


def _parse_horizon_td(label_col: str, default: int = 40) -> int:
    tail = label_col.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else default


def _compute_mkt_z(mkt_raw: pd.DataFrame, dates: pd.DatetimeIndex, mkt_cols: list[str]) -> np.ndarray:
    m_df = mkt_raw.copy()
    m_df.index = pd.to_datetime(m_df.index)
    m_df = m_df.reindex(dates).ffill().fillna(0.0)
    for col in mkt_cols:
        if col not in m_df.columns:
            m_df[col] = 0.0
    m_df = m_df[mkt_cols]
    mkt_z = (
        (m_df - m_df.expanding(20).mean())
        / (m_df.expanding(20).std().replace(0, 1.0) + 1e-6)
    ).clip(-3.0, 3.0).fillna(0.0)
    arr = mkt_z.to_numpy(dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=3.0, neginf=-3.0)


def run_remote_training(work_dir: Path, out_dir: Path, run_midcap: bool = False) -> None:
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
            w = torch.softmax(self.mkt_gate(mkt_b), dim=-1)
            base_score = (x_b * w.unsqueeze(1)).sum(dim=-1)
            h = self.in_proj(x_b)
            h_cross = self.inter_attn(h, src_key_padding_mask=pad_mask)
            res = 0.25 * torch.tanh(self.res_head(h_cross).squeeze(-1))
            return base_score + res

        def gate_weights(self, mkt_b: torch.Tensor) -> torch.Tensor:
            return torch.softmax(self.mkt_gate(mkt_b), dim=-1)

    def batched_topk_ic_loss(
        score: torch.Tensor, y_ex: torch.Tensor, valid_mask: torch.Tensor, temp: float = 0.15
    ) -> torch.Tensor:
        masked_s = score.masked_fill(~valid_mask, -1e9)
        p_long = torch.softmax(masked_s / temp, dim=-1)
        top_ret = (p_long * y_ex).sum(dim=-1).mean()

        cnt = valid_mask.sum(dim=-1, keepdim=True).clamp(min=1).float()
        s_mean = (score * valid_mask).sum(dim=-1, keepdim=True) / cnt
        y_mean = (y_ex * valid_mask).sum(dim=-1, keepdim=True) / cnt
        s_dm = (score - s_mean) * valid_mask
        y_dm = (y_ex - y_mean) * valid_mask
        # CRITICAL: epsilon strictly INSIDE sqrt to prevent infinite grad at var==0!
        denom = torch.sqrt((s_dm ** 2).sum(dim=-1) * (y_dm ** 2).sum(dim=-1) + 1e-8)
        ic = (s_dm * y_dm).sum(dim=-1) / denom
        return -5.0 * top_ret - 0.5 * ic.mean()

    def _assert_finite_state_dict(sd: dict[str, torch.Tensor], label: str) -> None:
        for k, v in sd.items():
            if not torch.isfinite(v).all():
                raise RuntimeError(f"Non-finite weights detected in {label} tensor '{k}'!")

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    n_cpus = max(4, min(12, os.cpu_count() or 8))
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[Stage4-Colab] Device={device} ({gpu_name}), bf16={use_bf16}, CPUs={n_cpus}", flush=True)

    df = pd.read_parquet(work_dir / "stage4_train_panel.parquet")
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] >= TRAIN_START_DATE].sort_values(["date", "symbol"]).reset_index(drop=True)
    mkt_raw = pd.read_parquet(work_dir / "stage4_market_state.parquet")

    ap_tree, ap_mg, q_tree, q_mg, treas_mkt = _resolve_dynamic_specs(set(df.columns), set(mkt_raw.columns))
    print(
        f"[Stage4-Colab] Resolved dynamic specs: ap_tree={len(ap_tree)} ({[c for c,_ in ap_tree]}), "
        f"q_tree={len(q_tree)} ({[c for c,_ in q_tree]}), treas_mkt={len(treas_mkt)} ({treas_mkt})",
        flush=True,
    )

    opt_tree_full = BASE_TREE_SPEC + OPT_IV_TREE_SPEC
    opt_mg_full = BASE_MG_SPEC + OPT_IV_MG_SPEC
    opt_mkt_full = DEFAULT_MKT_COLS + OPT_IV_MKT_COLS

    groups: dict[str, dict[str, Any]] = {
        "s4_g0_optiv_h40": {
            "label_col": "fwd_open_40",
            "embargo_td": 42,
            "clip_y": 0.40,
            "tree_spec": opt_tree_full,
            "mg_spec": opt_mg_full,
            "mkt_cols": opt_mkt_full,
        },
        "s4_g1_ap_orth_h40": {
            "label_col": "fwd_open_40",
            "embargo_td": 42,
            "clip_y": 0.40,
            "tree_spec": opt_tree_full + ap_tree,
            "mg_spec": opt_mg_full + ap_mg,
            "mkt_cols": opt_mkt_full + treas_mkt,
        },
        "s4_g2_ap_full_h40": {
            "label_col": "fwd_open_40",
            "embargo_td": 42,
            "clip_y": 0.40,
            "tree_spec": opt_tree_full + ap_tree + q_tree,
            "mg_spec": opt_mg_full + ap_mg + q_mg,
            "mkt_cols": opt_mkt_full + treas_mkt,
        },
        "s4_g3_optiv_h20": {
            "label_col": "fwd_open_20",
            "embargo_td": 22,
            "clip_y": 0.30,
            "tree_spec": opt_tree_full,
            "mg_spec": opt_mg_full,
            "mkt_cols": opt_mkt_full,
        },
        "s4_g4_ap_orth_h20": {
            "label_col": "fwd_open_20",
            "embargo_td": 22,
            "clip_y": 0.30,
            "tree_spec": opt_tree_full + ap_tree,
            "mg_spec": opt_mg_full + ap_mg,
            "mkt_cols": opt_mkt_full + treas_mkt,
        },
        "s4_g5_ap_full_h20": {
            "label_col": "fwd_open_20",
            "embargo_td": 22,
            "clip_y": 0.30,
            "tree_spec": opt_tree_full + ap_tree + q_tree,
            "mg_spec": opt_mg_full + ap_mg + q_mg,
            "mkt_cols": opt_mkt_full + treas_mkt,
        },
    }

    # If q_tree is empty, skip duplicate g2/g5
    if not q_tree:
        groups.pop("s4_g2_ap_full_h40", None)
        groups.pop("s4_g5_ap_full_h20", None)

    all_feat_cols = sorted({
        f for g in groups.values() for f, _ in (g["tree_spec"] + g["mg_spec"])
    })
    print(f"[Stage4-Colab] Panel shape={df.shape}, rank-normalizing {len(all_feat_cols)} features...", flush=True)
    rk_df = pd.DataFrame(index=df.index)
    for c in all_feat_cols:
        rk = df.groupby("date")[c].rank(pct=True)
        rk_df[c] = (rk * 2.0 - 1.0).fillna(0.0).astype(np.float32)

    dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    syms = sorted(df["symbol"].unique())
    T, N = len(dates), len(syms)
    d_idx = {d: i for i, d in enumerate(dates)}
    s_idx = {s: i for i, s in enumerate(syms)}
    ti = np.array([d_idx[d] for d in df["date"]], dtype=np.int32)
    si = np.array([s_idx[s] for s in df["symbol"]], dtype=np.int32)

    Active_grid = np.zeros((T, N), dtype=bool)
    Active_grid[ti, si] = True
    A_t = torch.from_numpy(Active_grid).to(device)

    # Precompute label grids for H=40 and H=20
    label_cache: dict[str, tuple[pd.Series, np.ndarray, torch.Tensor, torch.Tensor, np.ndarray]] = {}
    for lcol, clip_v in (("fwd_open_40", 0.40), ("fwd_open_20", 0.30)):
        has_l = df[lcol].notna()
        ex_l = df[lcol] - df.groupby("date")[lcol].transform("mean")
        y_arr = ex_l.clip(-clip_v, clip_v).to_numpy(dtype=np.float32)
        yg = np.zeros((T, N), dtype=np.float32)
        vl = np.zeros((T, N), dtype=bool)
        vl[ti, si] = has_l.to_numpy()
        yg[ti, si] = np.nan_to_num(y_arr, nan=0.0)
        label_cache[lcol] = (has_l, y_arr, torch.from_numpy(yg).to(device), torch.from_numpy(vl).to(device), vl)

    max_date = dates[-1]
    end_bound = (max_date + pd.DateOffset(months=6)).strftime("%Y-%m-%d")
    split_points = pd.date_range("2018-01-01", end_bound, freq="6MS")

    oos_mask = (df["date"] >= "2018-01-01").to_numpy()
    out_preds = df.loc[oos_mask, ["date", "symbol", "fwd_open_40", "fwd_open_20", "fwd_open_1"]].copy()
    ti_oos = ti[oos_mask]
    si_oos = si[oos_mask]

    meta_summary: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gpu_name": gpu_name,
        "bf16": use_bf16,
        "tree_seeds": TREE_SEEDS,
        "mg_seeds": MG_SEEDS,
        "ap_tree_feats": [c for c, _ in ap_tree],
        "q_tree_feats": [c for c, _ in q_tree],
        "treas_mkt_cols": treas_mkt,
        "groups": {},
    }

    for gname, gcfg in groups.items():
        gt0 = time.time()
        lcol = gcfg["label_col"]
        embargo_td = int(gcfg["embargo_td"])
        tree_spec = gcfg["tree_spec"]
        mg_spec = gcfg["mg_spec"]
        mkt_cols = gcfg["mkt_cols"]
        t_feats = [f for f, _ in tree_spec]
        t_signs = [s for _, s in tree_spec]
        m_feats = [f for f, _ in mg_spec]

        has_label, y_all, Y_t, V_t, Valid_label = label_cache[lcol]
        print(
            f"\n=== Training {gname} ({lcol}, embargo={embargo_td}d): "
            f"trees={len(t_feats)}, MG={len(m_feats)} / mkt={len(mkt_cols)} ===",
            flush=True,
        )

        X_mg_grid = np.zeros((T, N, len(m_feats)), dtype=np.float32)
        X_mg_mat = np.column_stack([rk_df[f].to_numpy(dtype=np.float32) * float(sgn) for f, sgn in mg_spec])
        X_mg_grid[ti, si, :] = X_mg_mat
        X_t = torch.from_numpy(X_mg_grid).to(device)

        mkt_z_arr = _compute_mkt_z(mkt_raw, dates, mkt_cols)
        M_t = torch.from_numpy(mkt_z_arr).to(device)
        X_tree_all = rk_df[t_feats].to_numpy(dtype=np.float32)

        p_lgb = np.full(len(df), np.nan, dtype=np.float32)
        p_cat = np.full(len(df), np.nan, dtype=np.float32)
        p_mg = np.full((T, N), np.nan, dtype=np.float32)

        lgb_gain_acc = np.zeros(len(t_feats), dtype=np.float64)
        mg_gate_acc = np.zeros(len(m_feats), dtype=np.float64)
        mg_gate_2022_acc = np.zeros(len(m_feats), dtype=np.float64)
        mg_gate_2022_n = 0
        n_folds = 0
        last_lgb_models, last_cat_models, last_mg_states = [], [], []
        last_fold_meta: dict[str, Any] = {}

        for i in range(len(split_points) - 1):
            t_s, t_e = pd.Timestamp(split_points[i]), pd.Timestamp(split_points[i + 1])
            te_mask = ((df["date"] >= t_s) & (df["date"] < t_e)).to_numpy()
            test_t = [t for t in range(T) if t_s <= dates[t] < t_e]
            if not te_mask.any() or not test_t:
                continue
            train_end_t = test_t[0] - embargo_td - 1
            if train_end_t < 120:
                continue
            train_cutoff = dates[train_end_t]
            tr_mask = ((df["date"] <= train_cutoff) & has_label).to_numpy()
            all_tr_t = [t for t in range(train_end_t + 1) if int(Valid_label[t].sum()) >= 50]
            if not tr_mask.any() or len(all_tr_t) < 120:
                continue

            n_folds += 1
            X_tr, y_tr = X_tree_all[tr_mask], y_all[tr_mask]
            X_te = X_tree_all[te_mask]

            fold_lgb_preds = np.zeros(X_te.shape[0], dtype=np.float64)
            fold_cat_preds = np.zeros(X_te.shape[0], dtype=np.float64)
            cur_lgbs, cur_cats = [], []

            for sd in TREE_SEEDS:
                m_lgb = lgb.LGBMRegressor(
                    n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=12,
                    min_child_samples=250, colsample_bytree=0.75, subsample=0.8, subsample_freq=1,
                    reg_alpha=10.0, reg_lambda=40.0, monotone_constraints=t_signs,
                    n_jobs=n_cpus, random_state=sd, verbose=-1,
                )
                m_lgb.fit(X_tr, y_tr)
                fold_lgb_preds += m_lgb.predict(X_te) / len(TREE_SEEDS)
                lgb_gain_acc += m_lgb.booster_.feature_importance(importance_type="gain") / len(TREE_SEEDS)
                cur_lgbs.append(m_lgb)

                m_cat = CatBoostRegressor(
                    iterations=250, learning_rate=0.03, depth=4, l2_leaf_reg=40.0,
                    monotone_constraints=t_signs, random_seed=sd, thread_count=n_cpus,
                    verbose=0, allow_writing_files=False,
                )
                m_cat.fit(X_tr, y_tr)
                fold_cat_preds += np.asarray(m_cat.predict(X_te), dtype=np.float64) / len(TREE_SEEDS)
                cur_cats.append(m_cat)

            p_lgb[te_mask] = fold_lgb_preds.astype(np.float32)
            p_cat[te_mask] = fold_cat_preds.astype(np.float32)

            # 5-seed bf16 MASTER-FactorGate
            tr_t, va_t = split_train_val_with_embargo(
                all_tr_t, embargo_td=embargo_td, horizon_td=_parse_horizon_td(lcol)
            )
            va_idx = torch.tensor(va_t, device=device)
            te_idx = torch.tensor(test_t, device=device)

            fold_mg_preds = np.zeros((len(test_t), N), dtype=np.float64)
            cur_mg_states = []

            for sd in MG_SEEDS:
                torch.manual_seed(sd)
                np.random.seed(sd)
                model = MASTERFactorGateNet(d_feat=len(m_feats), d_mkt=len(mkt_cols)).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)

                best_val, best_state, bad_ep = 1e9, None, 0
                for _ep in range(20):
                    model.train()
                    perm = np.random.permutation(tr_t)
                    for b_start in range(0, len(perm), 128):
                        b_idx = torch.tensor(perm[b_start : b_start + 128], device=device)
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            p = model(X_t[b_idx], M_t[b_idx], ~V_t[b_idx])
                            loss = batched_topk_ic_loss(p.float(), Y_t[b_idx], V_t[b_idx])
                        if not torch.isfinite(loss):
                            raise RuntimeError(f"Non-finite loss in {gname} fold {n_folds} seed {sd}")
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    sched.step()

                    model.eval()
                    with torch.inference_mode():
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            pv = model(X_t[va_idx], M_t[va_idx], ~V_t[va_idx])
                            v_loss = float(batched_topk_ic_loss(pv.float(), Y_t[va_idx], V_t[va_idx]).item())
                    if np.isfinite(v_loss) and v_loss < best_val:
                        best_val = v_loss
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        bad_ep = 0
                    else:
                        bad_ep += 1
                        if bad_ep >= 5:
                            break

                final_sd = best_state if best_state is not None else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                _assert_finite_state_dict(final_sd, f"{gname}_fold{n_folds}_sd{sd}")
                model.load_state_dict(final_sd)
                model.eval()
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        pt = model(X_t[te_idx], M_t[te_idx], ~A_t[te_idx]).float().cpu().numpy()
                        gw = model.gate_weights(M_t[te_idx]).float().cpu().numpy()
                if not np.isfinite(pt).all():
                    raise RuntimeError(f"Non-finite MG pred in {gname} fold {n_folds} seed {sd}")
                fold_mg_preds += pt / len(MG_SEEDS)
                mg_gate_acc += gw.mean(axis=0) / len(MG_SEEDS)
                if t_s.year == 2022:
                    mg_gate_2022_acc += gw.mean(axis=0) / len(MG_SEEDS)
                    mg_gate_2022_n += 1
                cur_mg_states.append(final_sd)

            p_mg[test_t] = fold_mg_preds.astype(np.float32)
            last_lgb_models, last_cat_models, last_mg_states = cur_lgbs, cur_cats, cur_mg_states
            last_fold_meta = {
                "fold_start": t_s.strftime("%Y-%m-%d"),
                "train_end_date": pd.Timestamp(train_cutoff).strftime("%Y-%m-%d"),
                "label_col": lcol,
                "embargo_td": embargo_td,
            }
            if n_folds % 6 == 0 or i == len(split_points) - 2:
                print(
                    f"  [{gname}] Fold {n_folds} ({t_s.strftime('%Y-%m-%d')}) done | el={time.time()-gt0:.1f}s",
                    flush=True,
                )

        out_preds[f"{gname}_lgb"] = p_lgb[oos_mask]
        out_preds[f"{gname}_cat"] = p_cat[oos_mask]
        out_preds[f"{gname}_mg5"] = p_mg[ti_oos, si_oos]

        for suf in ("lgb", "cat", "mg5"):
            arr_chk = out_preds[f"{gname}_{suf}"].to_numpy(dtype=np.float64)
            assert np.isfinite(arr_chk).mean() > 0.99, f"NaN/inf in {gname}_{suf}: {np.isfinite(arr_chk).mean()}"

        g_ckpt_dir = ckpt_dir / gname
        g_ckpt_dir.mkdir(parents=True, exist_ok=True)
        for idx_s, m_l in enumerate(last_lgb_models):
            m_l.booster_.save_model(str(g_ckpt_dir / f"lgb_seed{idx_s}.txt"))
        for idx_s, m_c in enumerate(last_cat_models):
            m_c.save_model(str(g_ckpt_dir / f"cat_seed{idx_s}.cbm"))
        torch.save(
            {
                "state_dicts": last_mg_states,
                "mono_spec": mg_spec,
                "mkt_cols": mkt_cols,
                "train_start_date": TRAIN_START_DATE,
                **last_fold_meta,
            },
            g_ckpt_dir / "master_gate_5s.pt",
        )
        (g_ckpt_dir / "trees_meta.json").write_text(
            json.dumps({"tree_spec": tree_spec, "seeds": TREE_SEEDS, **last_fold_meta}, indent=2)
        )

        # IS-ONLY diagnostic (2018-2022, zero OOS peeking!)
        h_days = 20.0 if lcol == "fwd_open_20" else 40.0
        is_df = out_preds[out_preds["date"] <= "2022-12-31"].dropna(subset=[lcol]).copy()
        is_diag = {}
        for suf in ("lgb", "cat", "mg5"):
            col = f"{gname}_{suf}"
            sub = is_df[["date", lcol, col]].dropna().copy()
            sub["rk"] = sub.groupby("date")[col].rank(ascending=False, method="first")
            top5 = sub[sub["rk"] <= 5].groupby("date")[lcol].mean().mean() * (252.0 / h_days) * 100
            top15 = sub[sub["rk"] <= 15].groupby("date")[lcol].mean().mean() * (252.0 / h_days) * 100
            is_diag[f"IS_top5_ann_{suf}"] = round(float(top5), 2)
            is_diag[f"IS_top15_ann_{suf}"] = round(float(top15), 2)

        lgb_gain_norm = lgb_gain_acc / max(lgb_gain_acc.sum(), 1e-9)
        top_lgb = sorted(
            [(t_feats[k], round(float(lgb_gain_norm[k]), 4)) for k in range(len(t_feats))],
            key=lambda x: x[1], reverse=True,
        )
        mg_w_mean = mg_gate_acc / max(n_folds, 1)
        top_mg = sorted(
            [(m_feats[k], round(float(mg_w_mean[k]), 4)) for k in range(len(m_feats))],
            key=lambda x: x[1], reverse=True,
        )
        meta_summary["groups"][gname] = {
            "label_col": lcol,
            "embargo_td": embargo_td,
            "n_folds": n_folds,
            "n_tree_feats": len(t_feats),
            "n_mg_feats": len(m_feats),
            "n_mkt_cols": len(mkt_cols),
            "elapsed_sec": round(time.time() - gt0, 1),
            "is_diag": is_diag,
            "top_lgb_gain": top_lgb[:18],
            "top_mg_gate_weights": top_mg[:18],
        }
        print(f"  [{gname}] Done in {time.time()-gt0:.1f}s | IS diag: {is_diag}", flush=True)

    preds_path = out_dir / "stage4_supercore_preds_wf.parquet"
    out_preds.to_parquet(preds_path, index=False)

    # Optional Survivorship-Bias-Free Mid-Cap Expanded Universe 18-fold WF
    midcap_path = work_dir / "midcap_expanded_panel.parquet"
    if run_midcap and midcap_path.is_file():
        print("\n=== Training Mid-Cap Expanded Universe (18-fold WF, H=20 & H=10) ===", flush=True)
        mt0 = time.time()
        mdf = pd.read_parquet(midcap_path)
        mdf["date"] = pd.to_datetime(mdf["date"])
        mdf = mdf[mdf["date"] >= TRAIN_START_DATE].sort_values(["date", "symbol"]).reset_index(drop=True)
        # Identify feature columns cleanly (exclude date/symbol/labels/prices/universe flags)
        exclude_cols = {
            "date", "symbol", "open", "high", "low", "close", "volume", "vwap", "trade_count",
            "fwd_open_1", "fwd_open_5", "fwd_open_10", "fwd_open_20", "fwd_open_40",
            "is_large_cap", "in_base_univ", "in_spx_ndx", "in_core_745", "raw_close_d1",
            "open_next", "adv60",
        }
        m_feats = [
            c for c in mdf.columns
            if c not in exclude_cols and pd.api.types.is_numeric_dtype(mdf[c]) and not c.startswith("fwd_")
        ]
        print(f"  [MidCap] shape={mdf.shape}, n_syms={mdf['symbol'].nunique()}, n_feats={len(m_feats)}: {m_feats}", flush=True)
        mrk = pd.DataFrame(index=mdf.index)
        for c in m_feats:
            mrk[c] = (mdf.groupby("date")[c].rank(pct=True) * 2.0 - 1.0).fillna(0.0).astype(np.float32)
        X_m_all = mrk[m_feats].to_numpy(dtype=np.float32)

        m_dates = pd.DatetimeIndex(np.sort(mdf["date"].unique()))
        m_oos_mask = (mdf["date"] >= "2018-01-01").to_numpy()
        keep_id = [
            c for c in ("date", "symbol", "in_core_745", "raw_close_d1", "log_adv60_d1", "fwd_open_5", "fwd_open_10", "fwd_open_20", "fwd_open_40")
            if c in mdf.columns
        ]
        m_out = mdf.loc[m_oos_mask, keep_id].copy()

        mid_meta: dict[str, Any] = {"n_feats": len(m_feats), "feats": m_feats, "horizons": {}}
        for h_tag, lcol, emb_td, clip_v in (("h20", "fwd_open_20", 22, 0.30), ("h40", "fwd_open_40", 42, 0.40)):
            if lcol not in mdf.columns:
                continue
            has_l = mdf[lcol].notna()
            ex_l = mdf[lcol] - mdf.groupby("date")[lcol].transform("mean")
            y_m = ex_l.clip(-clip_v, clip_v).to_numpy(dtype=np.float32)
            pm_lgb = np.full(len(mdf), np.nan, dtype=np.float32)
            pm_cat = np.full(len(mdf), np.nan, dtype=np.float32)
            nf = 0
            for i in range(len(split_points) - 1):
                t_s, t_e = pd.Timestamp(split_points[i]), pd.Timestamp(split_points[i + 1])
                te_m = ((mdf["date"] >= t_s) & (mdf["date"] < t_e)).to_numpy()
                if not te_m.any():
                    continue
                pos = int(np.searchsorted(m_dates, t_s))
                tr_end_pos = pos - emb_td - 1
                if tr_end_pos < 120:
                    continue
                tr_cut = m_dates[tr_end_pos]
                tr_m = ((mdf["date"] <= tr_cut) & has_l).to_numpy()
                if tr_m.sum() < 5000:
                    continue
                nf += 1
                m_lgb = lgb.LGBMRegressor(
                    n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=12,
                    min_child_samples=300, colsample_bytree=0.75, subsample=0.8, subsample_freq=1,
                    reg_alpha=10.0, reg_lambda=40.0, n_jobs=n_cpus, random_state=42, verbose=-1,
                )
                m_lgb.fit(X_m_all[tr_m], y_m[tr_m])
                pm_lgb[te_m] = m_lgb.predict(X_m_all[te_m]).astype(np.float32)

                m_cat = CatBoostRegressor(
                    iterations=250, learning_rate=0.03, depth=4, l2_leaf_reg=40.0,
                    random_seed=42, thread_count=n_cpus, verbose=0, allow_writing_files=False,
                )
                m_cat.fit(X_m_all[tr_m], y_m[tr_m])
                pm_cat[te_m] = np.asarray(m_cat.predict(X_m_all[te_m]), dtype=np.float32)
            m_out[f"midcap_{h_tag}_lgb"] = pm_lgb[m_oos_mask]
            m_out[f"midcap_{h_tag}_cat"] = pm_cat[m_oos_mask]
            mid_meta["horizons"][h_tag] = {"n_folds": nf, "embargo_td": emb_td}
            print(f"  [MidCap {h_tag}] Done {nf} folds", flush=True)

        m_out.to_parquet(out_dir / "stage4_midcap_preds_wf.parquet", index=False)
        mid_meta["elapsed_sec"] = round(time.time() - mt0, 1)
        meta_summary["midcap"] = mid_meta

    meta_summary["total_elapsed_sec"] = round(time.time() - t0, 1)
    meta_summary["preds_rows"] = int(len(out_preds))
    meta_summary["preds_cols"] = list(out_preds.columns)
    (out_dir / "stage4_supercore_train_meta.json").write_text(json.dumps(meta_summary, indent=2))
    print(f"\n[Stage4-Colab] COMPLETE in {time.time()-t0:.1f}s -> {preds_path}", flush=True)


def _repo_root() -> Path:
    """Dynamically resolve current Qlib repository / worktree root (zero hardcoded paths)."""
    return Path(__file__).resolve().parents[2]


def _ensure_repo_on_sys_path() -> Path:
    root = _repo_root()
    if str(root) not in sys.path:
        sys.path.append(str(root))
    return root


# Canonical non-insider 29f MASTER-Gate spec matching live `s4_g5_ap_full_h20` exact order
_NON_INS_SUE_ATS_MG_SPEC: list[tuple[str, int]] = [
    ("sue_std_8q", 1),
    ("sue_decay_40d", 1),
    ("sue_low_analyst_boost", 1),
    ("earn_beat_streak", 1),
    ("ats_log_20d", 1),
    ("ats_ratio_5_60", -1),
    ("ats_ret_corr_20d", -1),
    ("retail_frenzy_flag", 1),
    ("trade_count_surge_5_60", 1),
]

_QUALITY_MG_SPEC: list[tuple[str, int]] = [
    ("pit_quality_veto", -1),
    ("pit_fragile_x_rate_shock", -1),
]

INSIDER_ABLATION_ARMS: tuple[str, ...] = (
    "arm0_raw_3f",
    "arm1_zero_ins",
    "arm2_clean_3f",
    "arm3_clean_4f_decay",
)

RAW_INS_PREFIX = "__raw_"
RAW_INS_COLS: tuple[str, ...] = (
    "ins_buy_owners_60d",
    "ins_csuite_buy_60d",
    "ins_csuite_dump_60d",
)


def _build_insider_ablation_arm_specs() -> dict[str, list[tuple[str, str, int]]]:
    """Return `{arm_name: [(panel_col, canonical_col, mg_sign), ...]}` matching live 32f order."""
    head = [(c, c, s) for c, s in (BASE_MG_SPEC + OPT_IV_MG_SPEC)]
    tail = [(c, c, s) for c, s in (_NON_INS_SUE_ATS_MG_SPEC + _QUALITY_MG_SPEC)]
    raw_ins = [
        (f"{RAW_INS_PREFIX}ins_buy_owners_60d", "ins_buy_owners_60d", 1),
        (f"{RAW_INS_PREFIX}ins_csuite_buy_60d", "ins_csuite_buy_60d", 1),
        (f"{RAW_INS_PREFIX}ins_csuite_dump_60d", "ins_csuite_dump_60d", -1),
    ]
    clean_ins_3f = [
        ("ins_buy_owners_60d", "ins_buy_owners_60d", 1),
        ("ins_csuite_buy_60d", "ins_csuite_buy_60d", 1),
        ("ins_csuite_dump_60d", "ins_csuite_dump_60d", -1),
    ]
    clean_ins_4f = clean_ins_3f + [
        ("ins_officer_fresh_buy_decay", "ins_officer_fresh_buy_decay", 1),
    ]
    return {
        "arm0_raw_3f": head + raw_ins + tail,
        "arm1_zero_ins": head + tail,
        "arm2_clean_3f": head + clean_ins_3f + tail,
        "arm3_clean_4f_decay": head + clean_ins_4f + tail,
    }


def _compute_period_ranking_diagnostics(
    preds_df: pd.DataFrame,
    pred_col: str,
    label_col: str = "fwd_open_20",
) -> dict[str, Any]:
    """Compute RankIC, Top-5 / Top-10 / Top-20 20d excess return mean, annualized %, and IR."""
    sub = preds_df[["date", label_col, pred_col]].dropna().copy()
    if sub.empty:
        return {"n_days": 0, "n_rows": 0}
    sub["ex_y"] = sub[label_col] - sub.groupby("date", sort=False)[label_col].transform("mean")
    sub["rk_pred"] = sub.groupby("date", sort=False)[pred_col].rank(ascending=False, method="first")
    sub["r_p"] = sub.groupby("date", sort=False)[pred_col].rank()
    sub["r_y"] = sub.groupby("date", sort=False)[label_col].rank()

    # Cross-sectional Spearman RankIC per date
    ics: list[float] = []
    for _, grp in sub.groupby("date", sort=True):
        if len(grp) < 30:
            continue
        rp = grp["r_p"].to_numpy(dtype=np.float64)
        ry = grp["r_y"].to_numpy(dtype=np.float64)
        if np.std(rp) > 0.0 and np.std(ry) > 0.0:
            c = float(np.corrcoef(rp, ry)[0, 1])
            if np.isfinite(c):
                ics.append(c)
    ic_arr = np.asarray(ics, dtype=np.float64)
    ic_mean = float(ic_arr.mean()) if len(ic_arr) else float("nan")
    ic_std = float(ic_arr.std(ddof=1)) if len(ic_arr) > 1 else float("nan")
    ic_ir_daily = float(ic_mean / ic_std) if (np.isfinite(ic_std) and ic_std > 1e-12) else float("nan")
    ic_ir_ann = float(ic_ir_daily * np.sqrt(252.0)) if np.isfinite(ic_ir_daily) else float("nan")

    h_days = 20.0 if label_col == "fwd_open_20" else 40.0
    out: dict[str, Any] = {
        "n_days": int(len(ic_arr)),
        "n_rows": int(len(sub)),
        "rank_ic_mean": round(ic_mean, 6) if np.isfinite(ic_mean) else None,
        "rank_ic_std": round(ic_std, 6) if np.isfinite(ic_std) else None,
        "rank_ic_ir_daily": round(ic_ir_daily, 4) if np.isfinite(ic_ir_daily) else None,
        "rank_ic_ir_ann": round(ic_ir_ann, 4) if np.isfinite(ic_ir_ann) else None,
    }
    for k in (5, 10, 20):
        tk = sub[sub["rk_pred"] <= k].groupby("date", sort=True)["ex_y"].mean()
        mu = float(tk.mean()) if len(tk) else float("nan")
        sd = float(tk.std(ddof=1)) if len(tk) > 1 else float("nan")
        ir = float(mu / sd * np.sqrt(252.0 / h_days)) if (np.isfinite(sd) and sd > 1e-12) else float("nan")
        out[f"top{k}_ex20_mean_pct"] = round(mu * 100.0, 4) if np.isfinite(mu) else None
        out[f"top{k}_ex20_ann_pct"] = round(mu * (252.0 / h_days) * 100.0, 2) if np.isfinite(mu) else None
        out[f"top{k}_ex20_ir"] = round(ir, 4) if np.isfinite(ir) else None
    return out


def _assemble_ablation_inputs(work_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load pre-packed `stage4_ablation_panel.parquet` OR assemble directly from raw parquets in `work_dir`."""
    packed_panel = work_dir / "stage4_ablation_panel.parquet"
    packed_mkt = work_dir / "stage4_market_state.parquet"

    if packed_panel.is_file():
        df = pd.read_parquet(packed_panel)
    else:
        apex_p = work_dir / "us_apex_panel.parquet"
        s3_p = work_dir / "stage3_orthogonal_panel.parquet"
        raw_p = work_dir / "stage4_stock_orth_panel.parquet"
        clean_p = work_dir / "stage4_stock_orth_panel_clean.parquet"
        for req in (apex_p, s3_p, raw_p, clean_p):
            if not req.is_file():
                raise FileNotFoundError(f"Missing required ablation input parquet: {req}")

        base_cols = [
            "date", "symbol", "fwd_open_40", "fwd_open_20", "fwd_open_1", "vol_20d", "log_dv_20d",
            "idio_mom_120d", "fip_cont_60d", "fip_cont_120d", "mom_252_21", "sharpe_mom_120d",
            "high_252_ratio", "m5_late_early_diff_20d_fill", "anal_fb_60d", "fb_sent_20d",
            "fb_sent_accel", "earn_pead_score", "earn_fb_decay", "m5_amihud_20d_fill",
            "ivol_60d", "max_ret_20d",
        ]
        df = pd.read_parquet(apex_p, columns=base_cols)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["symbol"] = df["symbol"].astype(str)
        df = df[df["date"] >= TRAIN_START_DATE].copy()

        s3_cols = ["date", "symbol"] + [c for c, _ in OPT_IV_TREE_SPEC]
        s3 = pd.read_parquet(s3_p, columns=s3_cols)
        s3["date"] = pd.to_datetime(s3["date"]).dt.normalize()
        s3["symbol"] = s3["symbol"].astype(str)
        df = df.merge(s3.drop_duplicates(["date", "symbol"]), on=["date", "symbol"], how="left")

        clean_df = pd.read_parquet(clean_p)
        clean_df["date"] = pd.to_datetime(clean_df["date"]).dt.normalize()
        clean_df["symbol"] = clean_df["symbol"].astype(str)
        clean_keep = ["date", "symbol"] + [c for c in clean_df.columns if c not in df.columns]
        df = df.merge(clean_df[clean_keep].drop_duplicates(["date", "symbol"]), on=["date", "symbol"], how="left")

        raw_df = pd.read_parquet(raw_p, columns=["date", "symbol", *RAW_INS_COLS])
        raw_df["date"] = pd.to_datetime(raw_df["date"]).dt.normalize()
        raw_df["symbol"] = raw_df["symbol"].astype(str)
        raw_df = raw_df.rename(columns={c: f"{RAW_INS_PREFIX}{c}" for c in RAW_INS_COLS})
        # Align panel end date to overlap with raw panel so all 4 arms share exact identical dates
        max_raw_d = raw_df["date"].max()
        df = df[df["date"] <= max_raw_d].copy()
        df = df.merge(raw_df.drop_duplicates(["date", "symbol"]), on=["date", "symbol"], how="left")

    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["symbol"] = df["symbol"].astype(str)
    df = df[df["date"] >= TRAIN_START_DATE].sort_values(["date", "symbol"]).reset_index(drop=True)

    if packed_mkt.is_file():
        mkt_raw = pd.read_parquet(packed_mkt)
        if "date" in mkt_raw.columns:
            mkt_raw["date"] = pd.to_datetime(mkt_raw["date"])
            mkt_raw = mkt_raw.set_index("date")
        else:
            mkt_raw.index = pd.to_datetime(mkt_raw.index)
    else:
        ms = pd.read_parquet(work_dir / "market_state.parquet")
        ms.index = pd.to_datetime(ms.index)
        iv_m = pd.read_parquet(work_dir / "market_opt_iv_d1.parquet")
        iv_m.index = pd.to_datetime(iv_m.index)
        ap_m = pd.read_parquet(work_dir / "market_treasury_macro_d1.parquet")
        if "date" in ap_m.columns:
            ap_m["date"] = pd.to_datetime(ap_m["date"])
            ap_m = ap_m.set_index("date")
        else:
            ap_m.index = pd.to_datetime(ap_m.index)
        ap_m_new = ap_m[[c for c in ap_m.columns if c not in ms.columns and c not in iv_m.columns]]
        mkt_raw = ms.join(iv_m, how="left").join(ap_m_new, how="left").astype("float32")

    return df, mkt_raw


def run_insider_ablation_remote(
    work_dir: Path,
    out_dir: Path,
    *,
    arms: list[str] | None = None,
    smoke_folds: int = 0,
    epochs: int = 20,
) -> dict[str, Any]:
    """Run controlled 4-arm 18-fold 5-seed MASTER-Gate insider ablation on Colab A100 (NO g5 trees).

    Arms (identical seeds [42, 102, 202, 302, 402], embargo=22d, label=fwd_open_20, clip=0.30):
      - arm0_raw_3f         : Production raw dirty 3 insider features (32f baseline anchor)
      - arm1_zero_ins       : Zero insider features baseline (29f)
      - arm2_clean_3f       : Clean officer 3 insider features (32f)
      - arm3_clean_4f_decay : Clean officer 3f + ins_officer_fresh_buy_decay (33f)
    """
    import torch
    import torch.nn as nn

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
            w = torch.softmax(self.mkt_gate(mkt_b), dim=-1)
            base_score = (x_b * w.unsqueeze(1)).sum(dim=-1)
            h = self.in_proj(x_b)
            h_cross = self.inter_attn(h, src_key_padding_mask=pad_mask)
            res = 0.25 * torch.tanh(self.res_head(h_cross).squeeze(-1))
            return base_score + res

        def gate_weights(self, mkt_b: torch.Tensor) -> torch.Tensor:
            return torch.softmax(self.mkt_gate(mkt_b), dim=-1)

    def batched_topk_ic_loss(
        score: torch.Tensor, y_ex: torch.Tensor, valid_mask: torch.Tensor, temp: float = 0.15
    ) -> torch.Tensor:
        masked_s = score.masked_fill(~valid_mask, -1e9)
        p_long = torch.softmax(masked_s / temp, dim=-1)
        top_ret = (p_long * y_ex).sum(dim=-1).mean()

        cnt = valid_mask.sum(dim=-1, keepdim=True).clamp(min=1).float()
        s_mean = (score * valid_mask).sum(dim=-1, keepdim=True) / cnt
        y_mean = (y_ex * valid_mask).sum(dim=-1, keepdim=True) / cnt
        s_dm = (score - s_mean) * valid_mask
        y_dm = (y_ex - y_mean) * valid_mask
        denom = torch.sqrt((s_dm ** 2).sum(dim=-1) * (y_dm ** 2).sum(dim=-1) + 1e-8)
        ic = (s_dm * y_dm).sum(dim=-1) / denom
        return -5.0 * top_ret - 0.5 * ic.mean()

    def _assert_finite_state_dict(sd: dict[str, torch.Tensor], label: str) -> None:
        for k, v in sd.items():
            if not torch.isfinite(v).all():
                raise RuntimeError(f"Non-finite weights detected in {label} tensor '{k}'!")

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[InsiderAblation] Device={device} ({gpu_name}), bf16={use_bf16}, epochs={epochs}", flush=True)

    df, mkt_raw = _assemble_ablation_inputs(work_dir)
    arm_specs_all = _build_insider_ablation_arm_specs()
    selected_arms = [a for a in (arms or list(INSIDER_ABLATION_ARMS)) if a in arm_specs_all]
    if not selected_arms:
        raise ValueError(f"No valid ablation arms selected: {arms}")

    mkt_cols = [
        c for c in (DEFAULT_MKT_COLS + OPT_IV_MKT_COLS + TREASURY_MKT_CANDIDATES)
        if c in mkt_raw.columns
    ]
    all_panel_cols = sorted({pcol for a in selected_arms for pcol, _, _ in arm_specs_all[a]})
    missing_cols = [c for c in all_panel_cols if c not in df.columns]
    if missing_cols:
        raise RuntimeError(f"Missing required ablation panel columns: {missing_cols}")

    print(
        f"[InsiderAblation] Panel shape={df.shape}, dates={df['date'].min().date()}..{df['date'].max().date()}, "
        f"arms={selected_arms}, mkt_cols={len(mkt_cols)}, rank-normalizing {len(all_panel_cols)} cols...",
        flush=True,
    )
    rk_df = pd.DataFrame(index=df.index)
    for c in all_panel_cols:
        rk = df.groupby("date", sort=False)[c].rank(pct=True)
        rk_df[c] = (rk * 2.0 - 1.0).fillna(0.0).astype(np.float32)

    dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    syms = sorted(df["symbol"].unique())
    T, N = len(dates), len(syms)
    d_idx = {d: i for i, d in enumerate(dates)}
    s_idx = {s: i for i, s in enumerate(syms)}
    ti = np.array([d_idx[d] for d in df["date"]], dtype=np.int32)
    si = np.array([s_idx[s] for s in df["symbol"]], dtype=np.int32)

    Active_grid = np.zeros((T, N), dtype=bool)
    Active_grid[ti, si] = True
    A_t = torch.from_numpy(Active_grid).to(device)

    lcol = "fwd_open_20"
    embargo_td = 22
    clip_v = 0.30
    has_l = df[lcol].notna()
    ex_l = df[lcol] - df.groupby("date", sort=False)[lcol].transform("mean")
    y_arr = ex_l.clip(-clip_v, clip_v).to_numpy(dtype=np.float32)
    yg = np.zeros((T, N), dtype=np.float32)
    vl = np.zeros((T, N), dtype=bool)
    vl[ti, si] = has_l.to_numpy()
    yg[ti, si] = np.nan_to_num(y_arr, nan=0.0)
    Y_t = torch.from_numpy(yg).to(device)
    V_t = torch.from_numpy(vl).to(device)

    mkt_z_arr = _compute_mkt_z(mkt_raw, dates, mkt_cols)
    M_t = torch.from_numpy(mkt_z_arr).to(device)

    max_date = dates[-1]
    end_bound = (max_date + pd.DateOffset(months=6)).strftime("%Y-%m-%d")
    split_points = pd.date_range("2018-01-01", end_bound, freq="6MS")
    fold_windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for i in range(len(split_points) - 1):
        t_s, t_e = pd.Timestamp(split_points[i]), pd.Timestamp(split_points[i + 1])
        test_t = [t for t in range(T) if t_s <= dates[t] < t_e]
        if not test_t:
            continue
        train_end_t = test_t[0] - embargo_td - 1
        if train_end_t < 120:
            continue
        all_tr_t = [t for t in range(train_end_t + 1) if int(vl[t].sum()) >= 50]
        if len(all_tr_t) < 120:
            continue
        fold_windows.append((t_s, t_e))
    if smoke_folds > 0:
        fold_windows = fold_windows[-int(smoke_folds):]

    oos_start = fold_windows[0][0] if smoke_folds > 0 else pd.Timestamp("2018-01-01")
    oos_mask = (df["date"] >= oos_start).to_numpy()
    id_cols = [c for c in ("date", "symbol", "fwd_open_40", "fwd_open_20", "fwd_open_1") if c in df.columns]
    combined_preds = df.loc[oos_mask, id_cols].copy().reset_index(drop=True)
    ti_oos = ti[oos_mask]
    si_oos = si[oos_mask]

    diag_report: dict[str, Any] = {
        "schema_version": "us_supercore.insider_ablation.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gpu_name": gpu_name,
        "bf16": use_bf16,
        "label_col": lcol,
        "embargo_td": embargo_td,
        "clip_y": clip_v,
        "mg_seeds": MG_SEEDS,
        "epochs": int(epochs),
        "n_folds_configured": len(fold_windows),
        "panel_date_range": [dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")],
        "mkt_cols": mkt_cols,
        "arms": {},
        "comparisons": {},
    }

    for arm in selected_arms:
        at0 = time.time()
        triples = arm_specs_all[arm]
        canonical_spec = [(canon, sgn) for _, canon, sgn in triples]
        canon_feats = [canon for _, canon, _ in triples]

        print(f"\n=== [InsiderAblation] Arm={arm} | d_feat={len(triples)}, d_mkt={len(mkt_cols)}, folds={len(fold_windows)} ===", flush=True)
        X_mg_grid = np.zeros((T, N, len(triples)), dtype=np.float32)
        X_mg_mat = np.column_stack([rk_df[pcol].to_numpy(dtype=np.float32) * float(sgn) for pcol, _, sgn in triples])
        X_mg_grid[ti, si, :] = X_mg_mat
        X_t = torch.from_numpy(X_mg_grid).to(device)

        p_mg = np.full((T, N), np.nan, dtype=np.float32)
        mg_gate_acc = np.zeros(len(triples), dtype=np.float64)
        last_fold_gate = np.zeros(len(triples), dtype=np.float64)
        last_mg_states: list[dict[str, torch.Tensor]] = []
        last_fold_meta: dict[str, Any] = {}
        n_folds = 0

        for fi, (t_s, t_e) in enumerate(fold_windows):
            test_t = [t for t in range(T) if t_s <= dates[t] < t_e]
            train_end_t = test_t[0] - embargo_td - 1
            train_cutoff = dates[train_end_t]
            all_tr_t = [t for t in range(train_end_t + 1) if int(vl[t].sum()) >= 50]
            n_folds += 1

            tr_t, va_t = split_train_val_with_embargo(
                all_tr_t, embargo_td=embargo_td, horizon_td=_parse_horizon_td(lcol)
            )
            va_idx = torch.tensor(va_t, device=device)
            te_idx = torch.tensor(test_t, device=device)

            fold_mg_preds = np.zeros((len(test_t), N), dtype=np.float64)
            fold_gw = np.zeros(len(triples), dtype=np.float64)
            cur_mg_states: list[dict[str, torch.Tensor]] = []

            for sd in MG_SEEDS:
                torch.manual_seed(sd)
                np.random.seed(sd)
                model = MASTERFactorGateNet(d_feat=len(triples), d_mkt=len(mkt_cols)).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)))

                best_val, best_state, bad_ep = 1e9, None, 0
                for _ep in range(int(epochs)):
                    model.train()
                    perm = np.random.permutation(tr_t)
                    for b_start in range(0, len(perm), 128):
                        b_idx = torch.tensor(perm[b_start : b_start + 128], device=device)
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            p = model(X_t[b_idx], M_t[b_idx], ~V_t[b_idx])
                            loss = batched_topk_ic_loss(p.float(), Y_t[b_idx], V_t[b_idx])
                        if not torch.isfinite(loss):
                            raise RuntimeError(f"Non-finite loss in {arm} fold {n_folds} seed {sd}")
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    sched.step()

                    model.eval()
                    with torch.inference_mode():
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            pv = model(X_t[va_idx], M_t[va_idx], ~V_t[va_idx])
                            v_loss = float(batched_topk_ic_loss(pv.float(), Y_t[va_idx], V_t[va_idx]).item())
                    if np.isfinite(v_loss) and v_loss < best_val:
                        best_val = v_loss
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        bad_ep = 0
                    else:
                        bad_ep += 1
                        if bad_ep >= 5:
                            break

                final_sd = (
                    best_state
                    if best_state is not None
                    else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                )
                _assert_finite_state_dict(final_sd, f"{arm}_fold{n_folds}_sd{sd}")
                model.load_state_dict(final_sd)
                model.eval()
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        pt = model(X_t[te_idx], M_t[te_idx], ~A_t[te_idx]).float().cpu().numpy()
                        gw = model.gate_weights(M_t[te_idx]).float().cpu().numpy()
                if not np.isfinite(pt).all():
                    raise RuntimeError(f"Non-finite MG pred in {arm} fold {n_folds} seed {sd}")
                fold_mg_preds += pt / len(MG_SEEDS)
                fold_gw += gw.mean(axis=0) / len(MG_SEEDS)
                cur_mg_states.append(final_sd)

            p_mg[test_t] = fold_mg_preds.astype(np.float32)
            mg_gate_acc += fold_gw
            last_fold_gate = fold_gw
            last_mg_states = cur_mg_states
            last_fold_meta = {
                "fold_start": t_s.strftime("%Y-%m-%d"),
                "train_end_date": pd.Timestamp(train_cutoff).strftime("%Y-%m-%d"),
                "label_col": lcol,
                "embargo_td": embargo_td,
            }
            if n_folds % 6 == 0 or fi == len(fold_windows) - 1:
                print(
                    f"  [{arm}] Fold {n_folds}/{len(fold_windows)} ({t_s.strftime('%Y-%m-%d')}) done | el={time.time()-at0:.1f}s",
                    flush=True,
                )

        arm_pred_vec = p_mg[ti_oos, si_oos]
        fin_rate = float(np.isfinite(arm_pred_vec).mean())
        assert fin_rate > 0.99, f"Non-finite preds in {arm}: fin_rate={fin_rate}"

        combined_preds[f"{arm}_mg5"] = arm_pred_vec
        arm_df = combined_preds[id_cols].copy()
        arm_df["s4_g5_ap_full_h20_mg5"] = arm_pred_vec
        arm_df[f"{arm}_mg5"] = arm_pred_vec
        arm_df.to_parquet(out_dir / f"{arm}_preds_wf.parquet", index=False)

        arm_ckpt_dir = ckpt_dir / arm
        arm_ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dicts": last_mg_states,
                "mono_spec": canonical_spec,
                "feat_cols": canon_feats,
                "mkt_cols": mkt_cols,
                "train_start_date": TRAIN_START_DATE,
                "arm_name": arm,
                **last_fold_meta,
            },
            arm_ckpt_dir / "master_gate_5s.pt",
        )

        # Strictly separated IS (2018-2022) and OOS (2023-2026) diagnostics
        is_slice = arm_df[(arm_df["date"] >= "2018-01-01") & (arm_df["date"] <= "2022-12-31")]
        oos_slice = arm_df[arm_df["date"] >= "2023-01-01"]
        is_diag = _compute_period_ranking_diagnostics(is_slice, f"{arm}_mg5", lcol)
        oos_diag = _compute_period_ranking_diagnostics(oos_slice, f"{arm}_mg5", lcol)

        gw_mean = mg_gate_acc / max(n_folds, 1)
        gw_all_dict = {canon_feats[k]: round(float(gw_mean[k]), 5) for k in range(len(canon_feats))}
        gw_last_dict = {canon_feats[k]: round(float(last_fold_gate[k]), 5) for k in range(len(canon_feats))}
        ins_w_all = sum(v for k, v in gw_all_dict.items() if k.startswith("ins_"))
        ins_w_last = sum(v for k, v in gw_last_dict.items() if k.startswith("ins_"))

        diag_report["arms"][arm] = {
            "n_feats": len(canon_feats),
            "feat_cols": canon_feats,
            "mono_spec": canonical_spec,
            "n_folds": n_folds,
            "last_fold": last_fold_meta,
            "elapsed_sec": round(time.time() - at0, 1),
            "IS_2018_2022": is_diag,
            "OOS_2023_2026": oos_diag,
            "ins_gate_weight_sum_all_folds": round(float(ins_w_all), 5),
            "ins_gate_weight_sum_last_fold": round(float(ins_w_last), 5),
            "gate_weights_all_folds": dict(sorted(gw_all_dict.items(), key=lambda kv: kv[1], reverse=True)),
            "gate_weights_last_fold": dict(sorted(gw_last_dict.items(), key=lambda kv: kv[1], reverse=True)),
            "checkpoint_path": str(arm_ckpt_dir / "master_gate_5s.pt"),
            "preds_path": str(out_dir / f"{arm}_preds_wf.parquet"),
        }
        print(
            f"  [{arm}] Done in {time.time()-at0:.1f}s | "
            f"IS RankIC={is_diag.get('rank_ic_mean')} Top5={is_diag.get('top5_ex20_mean_pct')}% | "
            f"OOS RankIC={oos_diag.get('rank_ic_mean')} Top5={oos_diag.get('top5_ex20_mean_pct')}% | "
            f"ins_gw={ins_w_all:.4f}",
            flush=True,
        )

    # Delta summary vs arm0_raw_3f and arm1_zero_ins
    for ref_arm in ("arm0_raw_3f", "arm1_zero_ins"):
        if ref_arm not in diag_report["arms"]:
            continue
        ref_oos = diag_report["arms"][ref_arm]["OOS_2023_2026"]
        deltas: dict[str, dict[str, Any]] = {}
        for arm in selected_arms:
            if arm == ref_arm:
                continue
            cur_oos = diag_report["arms"][arm]["OOS_2023_2026"]
            d_entry: dict[str, Any] = {}
            for mkey in ("rank_ic_mean", "top5_ex20_mean_pct", "top5_ex20_ir", "top10_ex20_mean_pct", "top10_ex20_ir", "top20_ex20_mean_pct", "top20_ex20_ir"):
                v_cur = cur_oos.get(mkey)
                v_ref = ref_oos.get(mkey)
                if v_cur is not None and v_ref is not None:
                    d_entry[f"delta_{mkey}"] = round(float(v_cur) - float(v_ref), 6)
            deltas[arm] = d_entry
        diag_report["comparisons"][f"OOS_vs_{ref_arm}"] = deltas

    combined_preds.to_parquet(out_dir / "insider_ablation_preds_wf.parquet", index=False)
    diag_report["total_elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / "insider_ablation_diagnostics.json").write_text(
        json.dumps(diag_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[InsiderAblation] COMPLETE in {time.time()-t0:.1f}s -> {out_dir}", flush=True)
    return diag_report


# ---------------------------------------------------------------------------
# Host-Side Colab A100 Dispatchers & Clean Release
# ---------------------------------------------------------------------------
def _attach_active_runtime():
    _ensure_repo_on_sys_path()
    from cn_data_hub.v2.colab_auto_runtime import (
        ColabAutoRuntime,
        ColabRuntimeHandle,
        _extract_connection_info,
    )

    mgr = ColabAutoRuntime(install_signal_handlers=False)
    rts = mgr._colab_api("GET", "/v1beta/runtimes").get("runtimes") or []
    if not rts:
        raise RuntimeError("No active Colab runtime found!")
    r = rts[0]
    url, tok = _extract_connection_info(r)
    rt = ColabRuntimeHandle(
        url=url,
        token=tok,
        owned=False,
        runtime_name=str(r.get("name") or ""),
        accelerator="A100",
        shape="HIGHMEM",
        proxy_url=mgr.proxy_url,
        _secrets=list(mgr._secrets),
    )
    mgr.handle = rt
    return mgr, rt


def dispatch_overnight(run_midcap: bool = False) -> None:
    _ensure_repo_on_sys_path()
    from cn_data_hub.v2.colab_auto_runtime import (
        colab_detect_prefix,
        colab_download_file,
        colab_ensure_dir,
        colab_run_kernel_code,
        colab_upload_bytes_parallel,
    )

    t0 = time.time()
    ap_dir = Path("~/.qlib/us_opt_roadmap/stage4_100cagr/alphapilot").expanduser()
    out_dir = Path("~/.qlib/us_opt_roadmap/stage4_100cagr/overnight").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    apex_p = Path("~/.qlib/us_hub_v1/gold/us_apex/us_apex_panel.parquet").expanduser()
    s3_p = Path("~/.qlib/us_opt_roadmap/stage3/processed/stage3_orthogonal_panel.parquet").expanduser()
    ms_p = Path("~/.qlib/us_hub_v1/silver/regime/market_state.parquet").expanduser()
    iv_m_p = Path("~/.qlib/us_apex_cache/market_opt_iv_d1.parquet").expanduser()
    ap_stock_p = ap_dir / "stage4_stock_orth_panel.parquet"
    ap_mkt_p = ap_dir / "market_treasury_macro_d1.parquet"
    midcap_p = ap_dir / "midcap_expanded_panel.parquet"

    assert ap_stock_p.is_file(), f"Missing {ap_stock_p}"
    assert ap_mkt_p.is_file(), f"Missing {ap_mkt_p}"

    base_cols = [
        "date", "symbol", "fwd_open_40", "fwd_open_20", "fwd_open_1", "vol_20d", "log_dv_20d",
        "idio_mom_120d", "fip_cont_60d", "fip_cont_120d", "mom_252_21", "sharpe_mom_120d",
        "high_252_ratio", "m5_late_early_diff_20d_fill", "anal_fb_60d", "fb_sent_20d",
        "fb_sent_accel", "earn_pead_score", "earn_fb_decay", "m5_amihud_20d_fill",
        "ivol_60d", "max_ret_20d",
    ]
    print("[Host] Packing Stage 4 Overnight Super-Core training bundle...", flush=True)
    apex = pd.read_parquet(apex_p, columns=base_cols)
    apex["date"] = pd.to_datetime(apex["date"])
    apex = apex[apex["date"] >= TRAIN_START_DATE].copy()

    s3_cols = ["date", "symbol"] + [c for c, _ in OPT_IV_TREE_SPEC] + ["pit_fcf_to_assets", "pit_gross_margin_stability"]
    s3 = pd.read_parquet(s3_p, columns=s3_cols)
    s3["date"] = pd.to_datetime(s3["date"])
    merged = apex.merge(s3, on=["date", "symbol"], how="left")
    assert len(merged) == len(apex), f"Stage3 merge drift: {len(merged)} != {len(apex)}"

    ap_s = pd.read_parquet(ap_stock_p)
    ap_s["date"] = pd.to_datetime(ap_s["date"])
    ap_keep = ["date", "symbol"] + [c for c in ap_s.columns if c not in merged.columns]
    merged = merged.merge(ap_s[ap_keep].drop_duplicates(["date", "symbol"]), on=["date", "symbol"], how="left")
    assert len(merged) == len(apex), f"AlphaPilot merge drift: {len(merged)} != {len(apex)}"

    for c in merged.columns:
        if c not in ("date", "symbol") and pd.api.types.is_numeric_dtype(merged[c]):
            merged[c] = merged[c].astype("float32")
    merged["symbol"] = merged["symbol"].astype("category")

    ms = pd.read_parquet(ms_p)
    ms.index = pd.to_datetime(ms.index)
    iv_m = pd.read_parquet(iv_m_p)
    iv_m.index = pd.to_datetime(iv_m.index)
    ap_m = pd.read_parquet(ap_mkt_p)
    if "date" in ap_m.columns:
        ap_m["date"] = pd.to_datetime(ap_m["date"])
        ap_m = ap_m.set_index("date")
    else:
        ap_m.index = pd.to_datetime(ap_m.index)
    ap_m_new = ap_m[[c for c in ap_m.columns if c not in ms.columns and c not in iv_m.columns]]
    mkt_all = ms.join(iv_m, how="left").join(ap_m_new, how="left").astype("float32")

    tmp_panel = out_dir / "_tmp_stage4_panel.parquet"
    tmp_mkt = out_dir / "_tmp_stage4_mkt.parquet"
    tmp_mid = out_dir / "_tmp_stage4_midcap.parquet"
    merged.to_parquet(tmp_panel, index=False, compression="zstd", compression_level=9)
    mkt_all.to_parquet(tmp_mkt, compression="zstd", compression_level=9)
    if run_midcap and midcap_p.is_file():
        mdf_raw = pd.read_parquet(midcap_p)
        mdf_raw["date"] = pd.to_datetime(mdf_raw["date"])
        mdf_raw = mdf_raw[mdf_raw["date"] >= TRAIN_START_DATE].copy()
        for c in mdf_raw.columns:
            if c not in ("date", "symbol") and pd.api.types.is_float_dtype(mdf_raw[c]):
                mdf_raw[c] = mdf_raw[c].astype("float32")
        mdf_raw["symbol"] = mdf_raw["symbol"].astype("category")
        mdf_raw.to_parquet(tmp_mid, index=False, compression="zstd", compression_level=9)

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=1) as tf:
        tf.add(tmp_panel, arcname="stage4_train_panel.parquet")
        tf.add(tmp_mkt, arcname="stage4_market_state.parquet")
        tf.add(Path(__file__).resolve(), arcname="stage4_supercore_colab.py")
        if tmp_mid.is_file():
            tf.add(tmp_mid, arcname="midcap_expanded_panel.parquet")
    tmp_panel.unlink(missing_ok=True)
    tmp_mkt.unlink(missing_ok=True)
    tmp_mid.unlink(missing_ok=True)
    blob = buf.getvalue()
    print(f"[Host] Packed overnight bundle: {len(blob)/(1024*1024):.1f} MB (panel={merged.shape}, mkt={mkt_all.shape})", flush=True)

    _, rt = _attach_active_runtime()
    sess = rt.session()
    prefix = colab_detect_prefix(rt, sess)
    remote_rel = f"{prefix}/us_stage4_overnight_v2" if prefix else "us_stage4_overnight_v2"
    colab_ensure_dir(rt, sess, remote_rel)

    n_parts = colab_upload_bytes_parallel(rt, remote_rel, blob, prefix_name="s4_part", part_bytes=4 * 1024 * 1024, max_workers=4)
    print(f"[Host] Uploaded {n_parts} parts ({len(blob)/(1024*1024):.1f} MB) in {time.time()-t0:.1f}s", flush=True)

    mid_flag = "--run-midcap" if (run_midcap and midcap_p.is_file()) else ""
    status_name = "stage4_overnight_status.json"
    code = f"""
import json, shutil, subprocess, sys, tarfile
from pathlib import Path

work = Path("/content/us_stage4_overnight_v2") if Path("/content/us_stage4_overnight_v2").exists() else Path("{remote_rel}").resolve()
out_dir = work / "out"
if out_dir.exists():
    shutil.rmtree(out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
status_p = work / "{status_name}"

parts = sorted(work.glob("s4_part_*.bin"))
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

cmd = [sys.executable, "-u", str(work / "stage4_supercore_colab.py"), "--mode", "train_remote", "--work-dir", str(work), "--out-dir", str(out_dir)]
if "{mid_flag}":
    cmd.append("{mid_flag}")
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()

if rc == 0:
    res_tar = work / "stage4_overnight_outputs.tar.gz"
    with tarfile.open(res_tar, "w:gz", compresslevel=3) as tf:
        for fp in sorted(out_dir.rglob("*")):
            if fp.is_file():
                tf.add(fp, arcname=str(fp.relative_to(out_dir)))
    print(f"[Remote] Packed outputs: {{res_tar.stat().st_size / (1024*1024):.1f}} MB", flush=True)
status_p.write_text(json.dumps({{"rc": rc}}))
if rc != 0:
    raise RuntimeError(f"stage4_supercore_colab.py exited {{rc}}")
"""
    rc = colab_run_kernel_code(rt, sess, code, status_rel_path=f"{remote_rel}/{status_name}", timeout_sec=3600)
    if rc != 0:
        raise RuntimeError(f"Colab overnight training failed rc={rc}")

    local_tar = out_dir / "stage4_overnight_outputs.tar.gz"
    colab_download_file(rt, sess, f"{remote_rel}/stage4_overnight_outputs.tar.gz", local_tar)
    with tarfile.open(local_tar, "r:gz") as tf:
        tf.extractall(out_dir)
    local_tar.unlink(missing_ok=True)

    # Verify non-NaN finiteness on all downloaded predictions & checkpoints
    import torch

    preds = pd.read_parquet(out_dir / "stage4_supercore_preds_wf.parquet")
    pred_cols = [c for c in preds.columns if c.startswith("s4_g")]
    assert pred_cols, "No s4_g* prediction columns found!"
    for c in pred_cols:
        arr = preds[c].to_numpy(dtype=np.float64)
        fin_rate = float(np.isfinite(arr).mean())
        assert fin_rate > 0.99, f"Non-finite pred column {c}: {fin_rate}"
    for pt_p in sorted((out_dir / "checkpoints").rglob("*.pt")):
        ckpt = torch.load(pt_p, map_location="cpu", weights_only=False)
        for idx_s, sd in enumerate(ckpt.get("state_dicts", [])):
            for k, v in sd.items():
                assert torch.isfinite(v).all(), f"Non-finite weight in {pt_p} seed {idx_s} {k}"
    print(f"[Host] VERIFIED Stage 4 overnight outputs: preds={preds.shape}, cols={len(pred_cols)}, all .pt finite!", flush=True)


def dispatch_intraday(bundle_tar: Path, run_cmd: str, out_dir: Path) -> None:
    """Execute @intraday-v25's prepared training archive on the SAME active Colab A100."""
    _ensure_repo_on_sys_path()
    from cn_data_hub.v2.colab_auto_runtime import (
        colab_detect_prefix,
        colab_download_file,
        colab_ensure_dir,
        colab_run_kernel_code,
        colab_upload_bytes_parallel,
    )

    assert bundle_tar.is_file(), f"Missing intraday bundle: {bundle_tar}"
    out_dir.mkdir(parents=True, exist_ok=True)
    blob = bundle_tar.read_bytes()
    _, rt = _attach_active_runtime()
    sess = rt.session()
    prefix = colab_detect_prefix(rt, sess)
    remote_rel = f"{prefix}/us_stage4_intraday" if prefix else "us_stage4_intraday"
    colab_ensure_dir(rt, sess, remote_rel)

    t0 = time.time()
    n_parts = colab_upload_bytes_parallel(rt, remote_rel, blob, prefix_name="v25_part", part_bytes=4 * 1024 * 1024, max_workers=4)
    print(f"[Host-Intraday] Uploaded {n_parts} parts ({len(blob)/(1024*1024):.1f} MB) in {time.time()-t0:.1f}s", flush=True)

    status_name = "stage4_intraday_status.json"
    code = f"""
import json, shlex, shutil, subprocess, sys, tarfile
from pathlib import Path

work = Path("/content/us_stage4_intraday") if Path("/content/us_stage4_intraday").exists() else Path("{remote_rel}").resolve()
out_dir = work / "out"
if out_dir.exists():
    shutil.rmtree(out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
status_p = work / "{status_name}"

parts = sorted(work.glob("v25_part_*.bin"))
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

cmd_str = {run_cmd!r}.format(work=str(work), out=str(out_dir), py=sys.executable)
print("[Remote-Intraday] Running:", cmd_str, flush=True)
proc = subprocess.Popen(shlex.split(cmd_str), cwd=str(work), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()

if rc == 0:
    res_tar = work / "stage4_intraday_outputs.tar.gz"
    with tarfile.open(res_tar, "w:gz", compresslevel=3) as tf:
        for fp in sorted(out_dir.rglob("*")):
            if fp.is_file():
                tf.add(fp, arcname=str(fp.relative_to(out_dir)))
    print(f"[Remote-Intraday] Packed outputs: {{res_tar.stat().st_size / (1024*1024):.1f}} MB", flush=True)
status_p.write_text(json.dumps({{"rc": rc}}))
if rc != 0:
    raise RuntimeError(f"Intraday V2.5 remote command exited {{rc}}")
"""
    rc = colab_run_kernel_code(rt, sess, code, status_rel_path=f"{remote_rel}/{status_name}", timeout_sec=3600)
    if rc != 0:
        raise RuntimeError(f"Colab intraday V2.5 failed rc={rc}")

    local_tar = out_dir / "stage4_intraday_outputs.tar.gz"
    colab_download_file(rt, sess, f"{remote_rel}/stage4_intraday_outputs.tar.gz", local_tar)
    with tarfile.open(local_tar, "r:gz") as tf:
        tf.extractall(out_dir)
    local_tar.unlink(missing_ok=True)

    # Verify non-NaN finiteness on all downloaded .pt files
    import torch

    pt_count = 0
    for pt_p in sorted(out_dir.rglob("*.pt")):
        pt_count += 1
        ckpt = torch.load(pt_p, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            sds = ckpt.get("state_dicts") or ([ckpt.get("state_dict")] if ckpt.get("state_dict") else [])
            if not sds and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
                sds = [ckpt]
            for idx_s, sd in enumerate(sds):
                if isinstance(sd, dict):
                    for k, v in sd.items():
                        if isinstance(v, torch.Tensor):
                            assert torch.isfinite(v).all(), f"Non-finite weight in {pt_p} [{idx_s}] {k}"
    print(f"[Host-Intraday] VERIFIED intraday outputs in {out_dir} ({pt_count} .pt files finite)", flush=True)


def dispatch_insider_ablation(
    *,
    clean_panel_path: Path | None = None,
    raw_panel_path: Path | None = None,
    out_dir: Path | None = None,
) -> None:
    """Pack & run the 4-arm 5-seed MASTER-Gate insider ablation on an active Colab A100."""
    _ensure_repo_on_sys_path()
    from cn_data_hub.v2.colab_auto_runtime import (
        colab_detect_prefix,
        colab_download_file,
        colab_ensure_dir,
        colab_run_kernel_code,
        colab_upload_bytes_parallel,
    )

    t0 = time.time()
    ap_dir = Path("~/.qlib/us_opt_roadmap/stage4_100cagr/alphapilot").expanduser()
    exp_dir = Path("~/.qlib/us_opt_roadmap/stage4_100cagr/clean_insider_exp").expanduser()
    out_dir = Path(out_dir).expanduser() if out_dir is not None else (exp_dir / "results" / "overnight_ablation")
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_p = Path(raw_panel_path).expanduser() if raw_panel_path is not None else (ap_dir / "stage4_stock_orth_panel.parquet")
    clean_p = Path(clean_panel_path).expanduser() if clean_panel_path is not None else (exp_dir / "stage4_stock_orth_panel_clean.parquet")
    apex_p = Path("~/.qlib/us_hub_v1/gold/us_apex/us_apex_panel.parquet").expanduser()
    s3_p = Path("~/.qlib/us_opt_roadmap/stage3/processed/stage3_orthogonal_panel.parquet").expanduser()
    ms_p = Path("~/.qlib/us_hub_v1/silver/regime/market_state.parquet").expanduser()
    iv_m_p = Path("~/.qlib/us_apex_cache/market_opt_iv_d1.parquet").expanduser()
    ap_mkt_p = ap_dir / "market_treasury_macro_d1.parquet"

    for req in (raw_p, clean_p, apex_p, s3_p, ms_p, iv_m_p, ap_mkt_p):
        assert req.is_file(), f"Missing required file: {req}"

    base_cols = [
        "date", "symbol", "fwd_open_40", "fwd_open_20", "fwd_open_1",
        "idio_mom_120d", "fip_cont_60d", "fip_cont_120d", "sharpe_mom_120d",
        "m5_late_early_diff_20d_fill", "anal_fb_60d", "fb_sent_20d",
        "fb_sent_accel", "earn_pead_score", "earn_fb_decay", "m5_amihud_20d_fill",
        "ivol_60d",
    ]
    print("[Host-Ablation] Packing 4-arm insider ablation bundle...", flush=True)
    apex = pd.read_parquet(apex_p, columns=base_cols)
    apex["date"] = pd.to_datetime(apex["date"]).dt.normalize()
    apex["symbol"] = apex["symbol"].astype(str)
    apex = apex[apex["date"] >= TRAIN_START_DATE].copy()

    s3_cols = ["date", "symbol"] + [c for c, _ in OPT_IV_MG_SPEC]
    s3 = pd.read_parquet(s3_p, columns=s3_cols)
    s3["date"] = pd.to_datetime(s3["date"]).dt.normalize()
    s3["symbol"] = s3["symbol"].astype(str)
    merged = apex.merge(s3.drop_duplicates(["date", "symbol"]), on=["date", "symbol"], how="left")

    clean_df = pd.read_parquet(clean_p)
    clean_df["date"] = pd.to_datetime(clean_df["date"]).dt.normalize()
    clean_df["symbol"] = clean_df["symbol"].astype(str)
    clean_keep = ["date", "symbol"] + [c for c in clean_df.columns if c not in merged.columns]
    merged = merged.merge(clean_df[clean_keep].drop_duplicates(["date", "symbol"]), on=["date", "symbol"], how="left")

    raw_df = pd.read_parquet(raw_p, columns=["date", "symbol", *RAW_INS_COLS])
    raw_df["date"] = pd.to_datetime(raw_df["date"]).dt.normalize()
    raw_df["symbol"] = raw_df["symbol"].astype(str)
    max_raw_d = raw_df["date"].max()
    merged = merged[merged["date"] <= max_raw_d].copy()
    raw_df = raw_df.rename(columns={c: f"{RAW_INS_PREFIX}{c}" for c in RAW_INS_COLS})
    merged = merged.merge(raw_df.drop_duplicates(["date", "symbol"]), on=["date", "symbol"], how="left")

    for c in merged.columns:
        if c not in ("date", "symbol") and pd.api.types.is_numeric_dtype(merged[c]):
            merged[c] = merged[c].astype("float32")
    merged["symbol"] = merged["symbol"].astype("category")

    ms = pd.read_parquet(ms_p)
    ms.index = pd.to_datetime(ms.index)
    iv_m = pd.read_parquet(iv_m_p)
    iv_m.index = pd.to_datetime(iv_m.index)
    ap_m = pd.read_parquet(ap_mkt_p)
    if "date" in ap_m.columns:
        ap_m["date"] = pd.to_datetime(ap_m["date"])
        ap_m = ap_m.set_index("date")
    else:
        ap_m.index = pd.to_datetime(ap_m.index)
    ap_m_new = ap_m[[c for c in ap_m.columns if c not in ms.columns and c not in iv_m.columns]]
    mkt_all = ms.join(iv_m, how="left").join(ap_m_new, how="left").astype("float32")

    tmp_panel = out_dir / "_tmp_ablation_panel.parquet"
    tmp_mkt = out_dir / "_tmp_ablation_mkt.parquet"
    merged.to_parquet(tmp_panel, index=False, compression="zstd", compression_level=9)
    mkt_all.to_parquet(tmp_mkt, compression="zstd", compression_level=9)

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=1) as tf:
        tf.add(tmp_panel, arcname="stage4_ablation_panel.parquet")
        tf.add(tmp_mkt, arcname="stage4_market_state.parquet")
        tf.add(Path(__file__).resolve(), arcname="stage4_supercore_colab.py")
    tmp_panel.unlink(missing_ok=True)
    tmp_mkt.unlink(missing_ok=True)
    blob = buf.getvalue()
    print(f"[Host-Ablation] Packed bundle: {len(blob)/(1024*1024):.1f} MB (panel={merged.shape})", flush=True)

    _, rt = _attach_active_runtime()
    sess = rt.session()
    prefix = colab_detect_prefix(rt, sess)
    remote_rel = f"{prefix}/us_stage4_insider_ablation" if prefix else "us_stage4_insider_ablation"
    colab_ensure_dir(rt, sess, remote_rel)

    n_parts = colab_upload_bytes_parallel(rt, remote_rel, blob, prefix_name="abl_part", part_bytes=4 * 1024 * 1024, max_workers=4)
    print(f"[Host-Ablation] Uploaded {n_parts} parts in {time.time()-t0:.1f}s", flush=True)

    status_name = "insider_ablation_status.json"
    code = f"""
import json, shutil, subprocess, sys, tarfile
from pathlib import Path

work = Path("/content/us_stage4_insider_ablation") if Path("/content/us_stage4_insider_ablation").exists() else Path("{remote_rel}").resolve()
out_dir = work / "out"
if out_dir.exists():
    shutil.rmtree(out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
status_p = work / "{status_name}"

parts = sorted(work.glob("abl_part_*.bin"))
tar_path = work / "bundle.tar.gz"
with tar_path.open("wb") as out_f:
    for p in parts:
        out_f.write(p.read_bytes())
        p.unlink(missing_ok=True)
with tarfile.open(tar_path, "r:gz") as tf:
    tf.extractall(work)
tar_path.unlink(missing_ok=True)

cmd = [sys.executable, "-u", str(work / "stage4_supercore_colab.py"), "--mode", "insider_ablation_remote", "--insider-ablation", "--work-dir", str(work), "--out-dir", str(out_dir)]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()

if rc == 0:
    res_tar = work / "insider_ablation_outputs.tar.gz"
    with tarfile.open(res_tar, "w:gz", compresslevel=3) as tf:
        for fp in sorted(out_dir.rglob("*")):
            if fp.is_file():
                tf.add(fp, arcname=str(fp.relative_to(out_dir)))
    print(f"[Remote-Ablation] Packed outputs: {{res_tar.stat().st_size / (1024*1024):.1f}} MB", flush=True)
status_p.write_text(json.dumps({{"rc": rc}}))
if rc != 0:
    raise RuntimeError(f"insider_ablation exited {{rc}}")
"""
    rc = colab_run_kernel_code(rt, sess, code, status_rel_path=f"{remote_rel}/{status_name}", timeout_sec=3600)
    if rc != 0:
        raise RuntimeError(f"Colab insider ablation failed rc={rc}")

    local_tar = out_dir / "insider_ablation_outputs.tar.gz"
    colab_download_file(rt, sess, f"{remote_rel}/insider_ablation_outputs.tar.gz", local_tar)
    with tarfile.open(local_tar, "r:gz") as tf:
        tf.extractall(out_dir)
    local_tar.unlink(missing_ok=True)

    import torch

    for pt_p in sorted((out_dir / "checkpoints").rglob("*.pt")):
        ckpt = torch.load(pt_p, map_location="cpu", weights_only=False)
        for idx_s, sd in enumerate(ckpt.get("state_dicts", [])):
            for k, v in sd.items():
                assert torch.isfinite(v).all(), f"Non-finite weight in {pt_p} seed {idx_s} {k}"
    print(f"[Host-Ablation] VERIFIED insider ablation outputs in {out_dir}", flush=True)


def release_colab() -> None:
    mgr, rt = _attach_active_runtime()
    mgr.handle.owned = True
    mgr._released = False
    ok = mgr.release()
    rem = mgr._colab_api("GET", "/v1beta/runtimes").get("runtimes") or []
    print(f"[Host] Released Colab runtime {rt.runtime_name}: ok={ok}, active_runtimes={len(rem)}", flush=True)
    if rem:
        for r in rem:
            name = str(r.get("name") or "")
            if name:
                mgr._colab_api("DELETE", f"/v1beta/{name}")
        rem2 = mgr._colab_api("GET", "/v1beta/runtimes").get("runtimes") or []
        print(f"[Host] After cleanup active_runtimes={len(rem2)}", flush=True)
        assert len(rem2) == 0, f"Still active runtimes: {rem2}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=[
            "train_remote",
            "insider_ablation_remote",
            "dispatch_overnight",
            "dispatch_insider_ablation",
            "dispatch_intraday",
            "release_colab",
        ],
        default="train_remote",
    )
    parser.add_argument("--insider-ablation", action="store_true", help="Run 4-arm 5-seed MASTER-Gate insider ablation")
    parser.add_argument("--arms", type=str, default="", help="Optional comma-separated subset of ablation arms")
    parser.add_argument("--smoke-folds", type=int, default=0, help=">0 runs only last N folds for smoke verification")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--clean-panel", type=Path, default=None)
    parser.add_argument("--raw-panel", type=Path, default=None)
    parser.add_argument("--run-midcap", action="store_true")
    parser.add_argument("--bundle-tar", type=Path, default=None)
    parser.add_argument("--run-cmd", type=str, default="")
    args = parser.parse_args()

    arm_list = [x.strip() for x in args.arms.split(",") if x.strip()] or None
    if args.mode == "insider_ablation_remote" or (args.mode == "train_remote" and args.insider_ablation):
        assert args.work_dir and args.out_dir
        run_insider_ablation_remote(
            args.work_dir,
            args.out_dir,
            arms=arm_list,
            smoke_folds=args.smoke_folds,
            epochs=args.epochs,
        )
    elif args.mode == "train_remote":
        assert args.work_dir and args.out_dir
        run_remote_training(args.work_dir, args.out_dir, run_midcap=args.run_midcap)
    elif args.mode == "dispatch_insider_ablation" or (args.mode == "dispatch_overnight" and args.insider_ablation):
        dispatch_insider_ablation(
            clean_panel_path=args.clean_panel,
            raw_panel_path=args.raw_panel,
            out_dir=args.out_dir,
        )
    elif args.mode == "dispatch_overnight":
        dispatch_overnight(run_midcap=args.run_midcap)
    elif args.mode == "dispatch_intraday":
        assert args.bundle_tar and args.run_cmd and args.out_dir
        dispatch_intraday(args.bundle_tar, args.run_cmd, args.out_dir)
    elif args.mode == "release_colab":
        release_colab()


if __name__ == "__main__":
    main()
