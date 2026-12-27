#!/usr/bin/env python3
"""Stage 3 Colab A100 4-Group 18-Fold Expanding Walk-Forward Ablation Trainer.

Trains all 4 orthogonal ablation groups identically on H=40 with 42d embargo:
  1. g1_base      : Production 16-feat Monotone Trees + 12-feat / 14-mkt 5-seed MASTER-FactorGate
  2. g2_pit_fund  : Base + 16 SEC EDGAR PIT Fundamental features (strictly filed + 1td, split-proof)
  3. g3_opt_iv    : Base + 6 pure CBOE D-1 Orthogonal IV Stock features + 9 D-1 Macro IV cols in MASTER-Gate
  4. g4_both      : Base + all 26 Orthogonal Stage-3 features (16 PIT Fund + 6 Opt IV + 4 Filing/Event-IV)
                    + 9 D-1 Macro IV cols in MASTER-Gate

Strictly zero-lookahead:
- All inputs pre-audited (same_day == 0.0000, truncation_max_diff == 0.0).
- Expanding walk-forward 6-month folds from 2018-01-01 to latest, 42 trading-day embargo.
- Cross-sectional rank normalization per date; causal expanding Z-score for macro market state.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostRegressor

TRAIN_START_DATE = "2015-06-01"
EMBARGO_TD = 42
TREE_SEEDS = [42]  # Exact match to production 04_train_monotone_qlib.py
MG_SEEDS = [42, 102, 202, 302, 402]  # Full 5-seed bf16 MASTER-FactorGate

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

# 16 SEC EDGAR PIT Fundamental features (strictly filed + 1td, split-proof)
# Economic monotone signs for trees: +1 for unambiguous quality/profitability/acceleration,
# 0 (unconstrained) for valuation/growth/leverage/calendar-age whose regime sign can vary.
PIT_FUND_TREE_SPEC: list[tuple[str, int]] = [
    ("pit_sue_ni", 0),
    ("pit_eps_yoy_growth", 0),
    ("pit_eps_yoy_accel", 1),
    ("pit_rev_yoy_growth", 0),
    ("pit_rev_yoy_accel", 1),
    ("pit_fcf_to_assets", 1),
    ("pit_accruals_quality", 1),
    ("pit_op_margin_ttm", 1),
    ("pit_gross_margin_ttm", 1),
    ("pit_gross_margin_stability", 1),
    ("pit_roe_ttm", 1),
    ("pit_leverage_delta", 0),
    ("pit_earnings_yield", 0),
    ("pit_fcf_yield", 0),
    ("pit_bm", 0),
    ("pit_days_since_filing", 0),
]

# Sign-aligned core PIT Quality/Acceleration/Valuation features for MASTER-FactorGate (w >= 0)
PIT_FUND_MG_SPEC: list[tuple[str, int]] = [
    ("pit_eps_yoy_accel", 1),
    ("pit_rev_yoy_accel", 1),
    ("pit_fcf_to_assets", 1),
    ("pit_accruals_quality", 1),
    ("pit_op_margin_ttm", 1),
    ("pit_gross_margin_stability", 1),
    ("pit_roe_ttm", 1),
    ("pit_fcf_yield", 1),
    ("pit_earnings_yield", 1),
    ("pit_sue_ni", 1),
]

# 6 pure CBOE D-1 orthogonal stock-level IV sensitivity features (excl. redundant opt_rv20_to_vix)
OPT_IV_PURE_TREE_SPEC: list[tuple[str, int]] = [
    ("opt_beta_dvix_60", 0),
    ("opt_beta_vrp_60", 0),
    ("opt_beta_term_60", 0),
    ("opt_beta_skew_60", 1),  # Tail-risk convexity beta
    ("opt_beta_dvix_x_vrp", 0),
    ("opt_beta_dvix_x_term", 0),
]

OPT_IV_PURE_MG_SPEC: list[tuple[str, int]] = [
    ("opt_beta_skew_60", 1),
    ("opt_beta_dvix_x_vrp", -1),
    ("opt_beta_dvix_60", -1),
    ("opt_beta_term_60", -1),
    ("opt_beta_vrp_60", 1),
    ("opt_beta_dvix_x_term", 1),
]

# 4 SEC filing-event x CBOE IV interaction features (only in Group 4: Both)
FILING_IV_TREE_SPEC: list[tuple[str, int]] = [
    ("pit_filing_freshness", 0),
    ("opt_filing_vrp_interact", 0),
    ("opt_filing_term_interact", 0),
    ("opt_sue_x_vrp", 0),
]

FILING_IV_MG_SPEC: list[tuple[str, int]] = [
    ("opt_filing_term_interact", 1),
    ("opt_sue_x_vrp", 1),
    ("opt_filing_vrp_interact", -1),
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

GROUPS = {
    "g1_base": {
        "tree_spec": BASE_TREE_SPEC,
        "mg_spec": BASE_MG_SPEC,
        "mkt_cols": DEFAULT_MKT_COLS,
    },
    "g2_pit_fund": {
        "tree_spec": BASE_TREE_SPEC + PIT_FUND_TREE_SPEC,
        "mg_spec": BASE_MG_SPEC + PIT_FUND_MG_SPEC,
        "mkt_cols": DEFAULT_MKT_COLS,
    },
    "g3_opt_iv": {
        "tree_spec": BASE_TREE_SPEC + OPT_IV_PURE_TREE_SPEC,
        "mg_spec": BASE_MG_SPEC + OPT_IV_PURE_MG_SPEC,
        "mkt_cols": DEFAULT_MKT_COLS + OPT_IV_MKT_COLS,
    },
    "g4_both": {
        "tree_spec": BASE_TREE_SPEC + PIT_FUND_TREE_SPEC + OPT_IV_PURE_TREE_SPEC + FILING_IV_TREE_SPEC,
        "mg_spec": BASE_MG_SPEC + PIT_FUND_MG_SPEC + OPT_IV_PURE_MG_SPEC + FILING_IV_MG_SPEC,
        "mkt_cols": DEFAULT_MKT_COLS + OPT_IV_MKT_COLS,
    },
}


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
        w = torch.softmax(self.mkt_gate(mkt_b), dim=-1)  # (B, d_feat) >= 0
        base_score = (x_b * w.unsqueeze(1)).sum(dim=-1)
        h = self.in_proj(x_b)
        h_cross = self.inter_attn(h, src_key_padding_mask=pad_mask)
        res = 0.25 * torch.tanh(self.res_head(h_cross).squeeze(-1))
        return base_score + res

    def gate_weights(self, mkt_b: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.mkt_gate(mkt_b), dim=-1)


def batched_topk_ic_loss(score: torch.Tensor, y_ex: torch.Tensor, valid_mask: torch.Tensor, temp: float = 0.15) -> torch.Tensor:
    masked_s = score.masked_fill(~valid_mask, -1e9)
    p_long = torch.softmax(masked_s / temp, dim=-1)
    top_ret = (p_long * y_ex).sum(dim=-1).mean()

    cnt = valid_mask.sum(dim=-1, keepdim=True).clamp(min=1).float()
    s_mean = (score * valid_mask).sum(dim=-1, keepdim=True) / cnt
    y_mean = (y_ex * valid_mask).sum(dim=-1, keepdim=True) / cnt
    s_dm = (score - s_mean) * valid_mask
    y_dm = (y_ex - y_mean) * valid_mask
    ic = (s_dm * y_dm).sum(dim=-1) / (torch.sqrt((s_dm ** 2).sum(dim=-1) * (y_dm ** 2).sum(dim=-1)) + 1e-8)
    return -5.0 * top_ret - 0.5 * ic.mean()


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
    return mkt_z.to_numpy(dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    n_cpus = max(4, min(12, os.cpu_count() or 8))
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[Stage3-Colab] Device={device} ({gpu_name}), bf16={use_bf16}, CPUs={n_cpus}", flush=True)

    df = pd.read_parquet(args.work_dir / "apex_stage3_train_panel.parquet")
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] >= TRAIN_START_DATE].sort_values(["date", "symbol"]).reset_index(drop=True)
    mkt_raw = pd.read_parquet(args.work_dir / "market_state_plus_iv.parquet")

    # Cross-sectional rank normalize ALL candidate features once (strictly per-date, zero lookahead)
    all_feat_cols = sorted({
        f for g in GROUPS.values() for f, _ in (g["tree_spec"] + g["mg_spec"])
    })
    print(f"[Stage3-Colab] Panel shape={df.shape}, normalizing {len(all_feat_cols)} unique features...", flush=True)
    rk_df = pd.DataFrame(index=df.index)
    for c in all_feat_cols:
        rk = df.groupby("date")[c].rank(pct=True)
        rk_df[c] = (rk * 2.0 - 1.0).fillna(0.0).astype(np.float32)

    has_label = df["fwd_open_40"].notna()
    ex40 = df["fwd_open_40"] - df.groupby("date")["fwd_open_40"].transform("mean")
    y_all = ex40.clip(-0.40, 0.40).to_numpy(dtype=np.float32)

    dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    syms = sorted(df["symbol"].unique())
    T, N = len(dates), len(syms)
    d_idx = {d: i for i, d in enumerate(dates)}
    s_idx = {s: i for i, s in enumerate(syms)}
    ti = np.array([d_idx[d] for d in df["date"]], dtype=np.int32)
    si = np.array([s_idx[s] for s in df["symbol"]], dtype=np.int32)

    Y_grid = np.zeros((T, N), dtype=np.float32)
    Valid_label = np.zeros((T, N), dtype=bool)
    Active_grid = np.zeros((T, N), dtype=bool)
    Valid_label[ti, si] = has_label.to_numpy()
    Y_grid[ti, si] = np.nan_to_num(y_all, nan=0.0)
    Active_grid[ti, si] = True

    Y_t = torch.from_numpy(Y_grid).to(device)
    V_t = torch.from_numpy(Valid_label).to(device)
    A_t = torch.from_numpy(Active_grid).to(device)

    max_date = dates[-1]
    end_bound = (max_date + pd.DateOffset(months=6)).strftime("%Y-%m-%d")
    split_points = pd.date_range("2018-01-01", end_bound, freq="6MS")

    oos_mask = (df["date"] >= "2018-01-01").to_numpy()
    out_preds = df.loc[oos_mask, ["date", "symbol", "fwd_open_40", "fwd_open_1"]].copy()
    ti_oos = ti[oos_mask]
    si_oos = si[oos_mask]

    meta_summary: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gpu_name": gpu_name,
        "bf16": use_bf16,
        "embargo_td": EMBARGO_TD,
        "tree_seeds": TREE_SEEDS,
        "mg_seeds": MG_SEEDS,
        "n_folds_total": 0,
        "groups": {},
    }

    for gname, gcfg in GROUPS.items():
        gt0 = time.time()
        tree_spec = gcfg["tree_spec"]
        mg_spec = gcfg["mg_spec"]
        mkt_cols = gcfg["mkt_cols"]
        t_feats = [f for f, _ in tree_spec]
        t_signs = [s for _, s in tree_spec]
        m_feats = [f for f, _ in mg_spec]

        print(
            f"\n=== Training {gname}: trees={len(t_feats)} feats, MG={len(m_feats)} feats / {len(mkt_cols)} mkt_cols ===",
            flush=True,
        )

        # Build 3D grid for MASTER-FactorGate (sign-aligned!)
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

        last_lgb_models = []
        last_cat_models = []
        last_mg_states = []
        last_fold_meta = {}

        for i in range(len(split_points) - 1):
            t_s, t_e = pd.Timestamp(split_points[i]), pd.Timestamp(split_points[i + 1])
            te_mask = ((df["date"] >= t_s) & (df["date"] < t_e)).to_numpy()
            test_t = [t for t in range(T) if t_s <= dates[t] < t_e]
            if not te_mask.any() or not test_t:
                continue
            train_end_t = test_t[0] - EMBARGO_TD - 1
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

            # 1. 3-seed Monotone LightGBM + 3-seed Monotone CatBoost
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

            # 2. 5-seed bf16 MASTER-FactorGate
            tr_t, va_t = split_train_val_with_embargo(all_tr_t, embargo_td=EMBARGO_TD, horizon_td=40)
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
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    sched.step()

                    model.eval()
                    with torch.inference_mode():
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            pv = model(X_t[va_idx], M_t[va_idx], ~V_t[va_idx])
                            v_loss = float(batched_topk_ic_loss(pv.float(), Y_t[va_idx], V_t[va_idx]).item())
                    if v_loss < best_val:
                        best_val = v_loss
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        bad_ep = 0
                    else:
                        bad_ep += 1
                        if bad_ep >= 5:
                            break

                if best_state is not None:
                    model.load_state_dict(best_state)
                model.eval()
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        pt = model(X_t[te_idx], M_t[te_idx], ~A_t[te_idx]).float().cpu().numpy()
                        gw = model.gate_weights(M_t[te_idx]).float().cpu().numpy()
                fold_mg_preds += pt / len(MG_SEEDS)
                mg_gate_acc += gw.mean(axis=0) / len(MG_SEEDS)
                if t_s.year == 2022:
                    mg_gate_2022_acc += gw.mean(axis=0) / len(MG_SEEDS)
                    mg_gate_2022_n += 1
                cur_mg_states.append(best_state if best_state is not None else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

            p_mg[test_t] = fold_mg_preds.astype(np.float32)
            last_lgb_models = cur_lgbs
            last_cat_models = cur_cats
            last_mg_states = cur_mg_states
            last_fold_meta = {
                "fold_start": t_s.strftime("%Y-%m-%d"),
                "train_end_date": pd.Timestamp(train_cutoff).strftime("%Y-%m-%d"),
            }
            if n_folds % 6 == 0 or i == len(split_points) - 2:
                print(
                    f"  [{gname}] Fold {n_folds} ({t_s.strftime('%Y-%m-%d')}) done | group_el={time.time()-gt0:.1f}s",
                    flush=True,
                )

        out_preds[f"{gname}_lgb"] = p_lgb[oos_mask]
        out_preds[f"{gname}_cat"] = p_cat[oos_mask]
        out_preds[f"{gname}_mg5"] = p_mg[ti_oos, si_oos]

        # Persist last-fold checkpoints for this group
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

        # Diagnostic IS-ONLY (2018-2022) Top15 spread (zero OOS peeking in logs!)
        is_df = out_preds[out_preds["date"] <= "2022-12-31"].dropna(subset=["fwd_open_40"]).copy()
        is_diag = {}
        for suffix in ("lgb", "cat", "mg5"):
            col = f"{gname}_{suffix}"
            sub = is_df[["date", "fwd_open_40", col]].dropna().copy()
            sub["rk"] = sub.groupby("date")[col].rank(ascending=False, method="first")
            top15 = sub[sub["rk"] <= 15].groupby("date")["fwd_open_40"].mean().mean() * (252.0 / 40.0) * 100
            is_diag[f"IS_top15_ann_{suffix}"] = round(float(top15), 2)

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
        mg_w_2022 = (mg_gate_2022_acc / max(mg_gate_2022_n, 1)) if mg_gate_2022_n else mg_w_mean
        top_mg_2022 = sorted(
            [(m_feats[k], round(float(mg_w_2022[k]), 4)) for k in range(len(m_feats))],
            key=lambda x: x[1], reverse=True,
        )

        meta_summary["n_folds_total"] = n_folds
        meta_summary["groups"][gname] = {
            "n_tree_feats": len(t_feats),
            "n_mg_feats": len(m_feats),
            "n_mkt_cols": len(mkt_cols),
            "elapsed_sec": round(time.time() - gt0, 1),
            "is_diag": is_diag,
            "top_lgb_gain": top_lgb[:15],
            "top_mg_gate_weights_all": top_mg[:15],
            "top_mg_gate_weights_2022": top_mg_2022[:15],
        }
        print(f"  [{gname}] Done in {time.time()-gt0:.1f}s | IS diag: {is_diag}", flush=True)

    preds_path = args.out_dir / "stage3_ablation_preds_wf.parquet"
    out_preds.to_parquet(preds_path, index=False)
    meta_summary["total_elapsed_sec"] = round(time.time() - t0, 1)
    meta_summary["preds_rows"] = int(len(out_preds))
    meta_summary["preds_cols"] = list(out_preds.columns)
    (args.out_dir / "stage3_ablation_train_meta.json").write_text(json.dumps(meta_summary, indent=2))
    print(f"\n[Stage3-Colab] ALL 4 GROUPS COMPLETE in {time.time()-t0:.1f}s -> {preds_path}", flush=True)


if __name__ == "__main__":
    main()
