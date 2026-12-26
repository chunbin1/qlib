"""US Centurion Step 2: 18-Fold Expanding Walk-Forward Training (Colab A100/L4/T4 or Local GPU).

Trains strictly causal models across 18 semi-annual OOS folds (2018 H1 .. 2026 H2):
1. Intraday 09:40 Short Breakdown/Fade (`sh_0940_20`) using ONLY <= 09:35 ET features.
2. Intraday 09:50 Beta-Hedged Event Alpha (`y_ex_0950`) using ONLY <= 09:45 ET features.
3. Intraday 10:05 Beta-Hedged Event Alpha (`y_ex_1005`) using ONLY <= 10:00 ET features.
4. Daily 5-Day Short-Horizon Cross-Sectional Alpha (`y5_cs`) with 15-trading-day Purge Embargo.

Model families:
- Economic Monotone-Constrained LightGBM & CatBoost
- 5-Seed PyTorch `CenturionEventGateNet` (bf16 + cost-aware differentiable Top-K Sharpe loss)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostRegressor

SEEDS = [42, 102, 202, 302, 402]

# Strict semi-annual Walk-Forward folds: (train_end_intraday, train_end_daily_purge, test_start, test_end)
FOLDS = [
    ("20171222", "20171208", "20180102", "20180629"),
    ("20180622", "20180608", "20180702", "20181231"),
    ("20181221", "20181207", "20190102", "20190628"),
    ("20190621", "20190607", "20190701", "20191231"),
    ("20191220", "20191206", "20200102", "20200630"),
    ("20200622", "20200608", "20200701", "20201231"),
    ("20201221", "20201207", "20210104", "20210630"),
    ("20210622", "20210608", "20210701", "20211231"),
    ("20211222", "20211208", "20220103", "20220630"),
    ("20220622", "20220608", "20220701", "20221230"),
    ("20221221", "20221207", "20230103", "20230630"),
    ("20230622", "20230608", "20230703", "20231229"),
    ("20231221", "20231207", "20240102", "20240628"),
    ("20240621", "20240607", "20240701", "20241231"),
    ("20241220", "20241206", "20250102", "20250630"),
    ("20250620", "20250606", "20250701", "20251231"),
    ("20251219", "20251205", "20260102", "20260630"),
    ("20260622", "20260608", "20260701", "20261231"),
]


def build_dynamic_centurion_folds(max_ymd: str | None = None) -> list[tuple[str, str, str, str]]:
    """Preserve all pre-2027 historical folds verbatim and dynamically append semi-annual folds for > 20261231."""
    out = list(FOLDS)
    if not max_ymd or str(max_ymd) <= "20261231":
        return out
    end_yr = int(str(max_ymd)[:4])
    for yr in range(2027, end_yr + 1):
        out.append((f"{yr - 1}1220", f"{yr - 1}1206", f"{yr}0101", f"{yr}0630"))
        if str(max_ymd) >= f"{yr}0701":
            out.append((f"{yr}0620", f"{yr}0606", f"{yr}0701", f"{yr}1231"))
    return out

# Strictly <= 09:35 ET features (for 09:40 entry)
FEATS_0940 = [
    "gap_z", "abs_gap_z", "gap_no_news", "rvol5", "cloc5", "b1_z", "rel_b1",
    "vol20", "log_dv20", "beta60", "mom_5d", "mom_20d", "mom_60d", "pos_20d", "tug_5d",
    "fb_sent_20d", "earn_pead_score", "m5_late_early_diff_20d_fill", "m5_amihud_20d_fill",
    "pre_cnt", "pre_qm", "pre_qmin", "pre_qmax", "pre_fbm", "pre_earn", "pre_anal",
    "gap_x_qw", "b1_x_qw",
]
# Monotone constraints for 09:40 Short Breakdown/Fade:
# pre_qm(-1: worse news -> higher short score), pre_qmin(-1), gap_no_news(+1: overextended no-news gap -> fade short)
MONO_0940 = {
    "pre_qm": -1, "pre_qmin": -1, "gap_no_news": 1, "b1_z": 0,
}

# Strictly <= 09:45 ET features (for 09:50 entry)
FEATS_0950 = FEATS_0940 + ["cloc15", "rng15_z", "b3_z", "rel_b3", "b3_x_qw"]

# Strictly <= 10:00 ET features (for 10:05 entry)
FEATS_1005 = FEATS_0950 + ["cloc30", "b6_z", "rel_b6", "morn_cnt", "morn_qm", "morn_fbm"]

# Daily H=5 short-horizon features
FEATS_DAILY_H5 = [
    "ret_1d", "mom_5d", "mom_10d", "mom_20d", "mom_60d", "idio_mom_20d", "idio_mom_60d",
    "vol_20d", "ivol_60d", "log_dv_20d", "beta_spy_60", "tug_5d", "tug_20d",
    "pca5_s_1", "pca5_s_3", "pca5_s_5", "pca5_s_10", "pca5_s_20",
    "fb_sent_5d", "fb_sent_20d", "fb_sent_accel", "earn_pead_score", "anal_fb_60d", "no_news_rev_5d",
    "m5_late_early_diff_5d_fill", "m5_late_early_diff_20d_fill", "m5_amihud_20d_fill",
    "m5_smart_money_5d_fill", "m5_rsj_5d_fill", "m5_close_vwap_5d_fill",
]


class CenturionEventGateNet(nn.Module):
    """Market-gated cross-event attention network trained with differentiable Top-K net-of-cost Sharpe loss."""

    def __init__(self, d_feat: int, d_mkt: int, d_model: int = 32, nhead: int = 4, dropout: float = 0.25):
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
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )

    def forward(self, x_b: torch.Tensor, mkt_b: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.mkt_gate(mkt_b), dim=-1)
        base = (x_b * w.unsqueeze(1)).sum(dim=-1)
        h = self.in_proj(x_b)
        h_cross = self.inter_attn(h, src_key_padding_mask=pad_mask)
        res = 0.30 * torch.tanh(self.head(h_cross).squeeze(-1))
        return base + res


def cost_aware_topk_loss(score: torch.Tensor, y_target: torch.Tensor, valid_mask: torch.Tensor, temp: float = 0.20) -> torch.Tensor:
    masked_s = score.masked_fill(~valid_mask, -1e9)
    p_top = torch.softmax(masked_s / temp, dim=-1)
    top_ret = (p_top * y_target).sum(dim=-1)
    # Sharpe-like mean / std + IC regularization
    mean_r = top_ret.mean()
    std_r = top_ret.std(unbiased=False) + 1e-4
    cnt = valid_mask.sum(dim=-1, keepdim=True).clamp(min=1).float()
    s_dm = (score - (score * valid_mask).sum(dim=-1, keepdim=True) / cnt) * valid_mask
    y_dm = (y_target - (y_target * valid_mask).sum(dim=-1, keepdim=True) / cnt) * valid_mask
    ic = (s_dm * y_dm).sum(dim=-1) / (torch.sqrt((s_dm ** 2).sum(dim=-1) * (y_dm ** 2).sum(dim=-1)) + 1e-8)
    return -(mean_r / std_r) - 2.0 * mean_r - 0.5 * ic.mean()


def _cs_rank_norm(df: pd.DataFrame, cols: list[str], date_col: str = "d") -> np.ndarray:
    out = np.zeros((len(df), len(cols)), dtype=np.float32)
    grp = df.groupby(date_col)
    for j, c in enumerate(cols):
        rk = grp[c].rank(pct=True)
        out[:, j] = (rk * 2.0 - 1.0).fillna(0.0).to_numpy(dtype=np.float32)
    return out


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_3d_batches(df: pd.DataFrame, x_mat: np.ndarray, mkt_mat: np.ndarray, y_vec: np.ndarray, date_col: str = "d"):
    """Group variable-size daily cross-sections into padded 3D tensors (T, N_max, F)."""
    dates = df[date_col].values
    _, idx_starts, counts = np.unique(dates, return_index=True, return_counts=True)
    # Sort by date order of appearance (df must be sorted by date_col!)
    order = np.argsort(idx_starts)
    idx_starts = idx_starts[order]
    counts = counts[order]
    t_days = len(idx_starts)
    n_max = int(counts.max())
    d_feat = x_mat.shape[1]
    d_mkt = mkt_mat.shape[1]

    x_3d = np.zeros((t_days, n_max, d_feat), dtype=np.float32)
    mkt_2d = np.zeros((t_days, d_mkt), dtype=np.float32)
    y_2d = np.zeros((t_days, n_max), dtype=np.float32)
    mask_2d = np.zeros((t_days, n_max), dtype=bool)
    slices = []
    for t, (st, cnt) in enumerate(zip(idx_starts, counts)):
        ed = st + cnt
        x_3d[t, :cnt, :] = x_mat[st:ed]
        mkt_2d[t, :] = mkt_mat[st]
        y_2d[t, :cnt] = y_vec[st:ed]
        mask_2d[t, :cnt] = True
        slices.append((st, ed, cnt))
    return x_3d, mkt_2d, y_2d, mask_2d, slices


def train_5seed_gate(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    x_tr: np.ndarray,
    x_te: np.ndarray,
    mkt_tr: np.ndarray,
    mkt_te: np.ndarray,
    y_tr: np.ndarray,
    device: torch.device,
    date_col: str = "d",
    epochs: int = 18,
    save_path: Path | None = None,
) -> np.ndarray:
    x3_tr, m2_tr, y2_tr, v2_tr, _ = _build_3d_batches(tr_df, x_tr, mkt_tr, y_tr, date_col)
    x3_te, m2_te, _, v2_te, sl_te = _build_3d_batches(te_df, x_te, mkt_te, np.zeros(len(te_df), dtype=np.float32), date_col)

    use_bf16 = device.type == "cuda"
    d_feat, d_mkt = x_tr.shape[1], mkt_tr.shape[1]
    preds_all = np.zeros(len(te_df), dtype=np.float32)

    xt_tr = torch.from_numpy(x3_tr).float().to(device)
    mt_tr = torch.from_numpy(m2_tr).float().to(device)
    yt_tr = torch.from_numpy(y2_tr).float().to(device)
    vt_tr = torch.from_numpy(v2_tr).to(device)

    xt_te = torch.from_numpy(x3_te).float().to(device)
    mt_te = torch.from_numpy(m2_te).float().to(device)
    vt_te = torch.from_numpy(v2_te).to(device)

    t_tr = xt_tr.shape[0]
    bs = 64
    saved_states: list[dict[str, torch.Tensor]] = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = CenturionEventGateNet(d_feat, d_mkt, d_model=32, nhead=4, dropout=0.25).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-2)
        net.train()
        for _ in range(epochs):
            perm = torch.randperm(t_tr, device=device)
            for i in range(0, t_tr, bs):
                idx = perm[i : i + bs]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    sc = net(xt_tr[idx], mt_tr[idx], ~vt_tr[idx])
                    loss = cost_aware_topk_loss(sc.float(), yt_tr[idx], vt_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

        net.eval()
        if save_path is not None:
            saved_states.append({k: v.detach().cpu() for k, v in net.state_dict().items()})
        fold_p = np.zeros(len(te_df), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, xt_te.shape[0], bs):
                j = min(i + bs, xt_te.shape[0])
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    sc = net(xt_te[i:j], mt_te[i:j], ~vt_te[i:j]).float().cpu().numpy()
                for loc_t in range(j - i):
                    st, ed, cnt = sl_te[i + loc_t]
                    fold_p[st:ed] = sc[loc_t, :cnt]
        preds_all += fold_p / len(SEEDS)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = save_path.with_name(f".{save_path.name}.tmp.{os.getpid()}")
        torch.save({"d_feat": d_feat, "d_mkt": d_mkt, "states": saved_states}, tmp_path)
        os.replace(tmp_path, save_path)
    return preds_all


REQUIRED_LIVE_WEIGHT_FILES: tuple[str, ...] = (
    "lgb_0940.txt",
    "cat_0940.cbm",
    "gate_0940_5s.pt",
    "lgb_h5.txt",
    "cat_h5.cbm",
)


def verify_centurion_live_weights(
    models_dir: Path,
    *,
    intraday_saved: bool,
    daily_saved: bool,
) -> None:
    """Assert both live folds ran and all 5 weight files exist and are non-empty before writing meta."""
    if not intraday_saved or not daily_saved:
        raise RuntimeError(
            f"US Centurion live-fold training incomplete (intraday_saved={intraday_saved}, daily_saved={daily_saved}); refusing to write centurion_live_meta.json"
        )
    missing_or_empty = [
        fn for fn in REQUIRED_LIVE_WEIGHT_FILES
        if not (models_dir / fn).is_file() or (models_dir / fn).stat().st_size == 0
    ]
    if missing_or_empty:
        raise RuntimeError(
            f"Missing or empty US Centurion live weights before meta write: {missing_or_empty}"
        )


def compute_dynamic_centurion_cutoffs(
    intraday_dates: Sequence[Any],
    daily_dates: Sequence[Any],
    *,
    intraday_purge_td: int = 5,
    daily_purge_td: int = 15,
) -> dict[str, Any]:
    """Compute strictly leak-free US Centurion live-fold cutoffs (5 td intraday, 15 td daily purge)."""
    ev_cal = sorted({str(d).replace("-", "")[:8] for d in intraday_dates if str(d).strip()})
    dp_cal = sorted({str(d).replace("-", "")[:8] for d in daily_dates if str(d).strip()})
    if len(ev_cal) < intraday_purge_td + 60 or len(dp_cal) < daily_purge_td + 60:
        raise ValueError(
            f"Insufficient Centurion calendar length (intraday={len(ev_cal)}, daily={len(dp_cal)})"
        )
    ev_cut_idx = len(ev_cal) - 1 - int(intraday_purge_td)
    dp_cut_idx = len(dp_cal) - 1 - int(daily_purge_td)
    ev_te_s_idx = min(len(ev_cal) - 1, ev_cut_idx + 1)
    dp_te_s_idx = min(len(dp_cal) - 1, dp_cut_idx + 1)
    return {
        "train_end_intraday": ev_cal[ev_cut_idx],
        "test_start_intraday": ev_cal[ev_te_s_idx],
        "latest_intraday_date": ev_cal[-1],
        "intraday_purge_td": len(ev_cal) - 1 - ev_cut_idx,
        "train_end_daily_purge": dp_cal[dp_cut_idx],
        "test_start_daily": dp_cal[dp_te_s_idx],
        "latest_daily_date": dp_cal[-1],
        "daily_purge_td": len(dp_cal) - 1 - dp_cut_idx,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="~/.qlib/us_centurion_cache")
    parser.add_argument("--out-dir", default="~/.qlib/us_centurion_cache")
    parser.add_argument("--models-dir", default=os.environ.get("CENTURION_MODELS_DIR", "~/.qlib/us_centurion_models"))
    parser.add_argument("--only-live-fold", action="store_true", help="Train & export only the latest fold weights for daily inference without touching WF parquets")
    parser.add_argument("--dynamic-live-cutoff", action="store_true", help="Compute dynamic live cutoff (5td intraday / 15td daily purge) from latest panel dates")
    parser.add_argument("--backend-label", default="", help="Backend label stamped into centurion_live_meta.json")
    parser.add_argument("--dry-run", action="store_true", help="Compute dynamic cutoffs and exit without training")
    args = parser.parse_args()

    data_dir = Path(args.data_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    models_dir = Path(args.models_dir).expanduser()

    if args.dry_run:
        ev_d = pd.read_parquet(data_dir / "intraday_event_panel.parquet", columns=["d"])["d"]
        dp_d = pd.to_datetime(
            pd.read_parquet(data_dir / "daily_short_horizon_panel.parquet", columns=["date"])["date"]
        ).dt.strftime("%Y%m%d")
        cutoffs = compute_dynamic_centurion_cutoffs(ev_d, dp_d)
        print(
            json.dumps(
                {
                    "ok": True,
                    "dry_run": True,
                    "data_dir": str(data_dir),
                    "models_dir": str(models_dir),
                    "cutoffs": cutoffs,
                },
                indent=2,
            ),
            flush=True,
        )
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    device = _pick_device()
    print(f"Using compute device: {device} (only_live_fold={args.only_live_fold}, dynamic={args.dynamic_live_cutoff})")

    t0 = time.time()
    ev = pd.read_parquet(data_dir / "intraday_event_panel.parquet").sort_values(["d", "sym"]).reset_index(drop=True)
    ev["abs_gap_z"] = ev["gap_z"].abs().astype(np.float32)
    ev["gap_no_news"] = np.where(ev["pre_cnt"] == 0, ev["gap_z"], 0.0).astype(np.float32)
    ev["log_dv20"] = np.log1p(ev["dv20"].clip(lower=0.0)).astype(np.float32)
    ev["rng15_z"] = (ev["rng15"] / (ev["vol20"] + 1e-6)).astype(np.float32)
    ev["gap_x_qw"] = (ev["gap_z"] * ev["pre_qm"]).astype(np.float32)
    ev["b1_x_qw"] = (ev["b1_z"] * ev["pre_qm"]).astype(np.float32)
    ev["b3_x_qw"] = (ev["b3_z"] * ev["pre_qm"]).astype(np.float32)

    for c in FEATS_1005:
        if c not in ev.columns:
            ev[c] = 0.0
        ev[c] = ev[c].fillna(0.0).astype(np.float32)

    mkt_cols = [c for c in ["spy_mom_20d", "spy_vol_20d", "qqq_spy_rel_20d", "spx_breadth_50", "spx_cs_disp_20d", "mkt_b1"] if c in ev.columns]
    mkt_mat_ev = ev[mkt_cols].fillna(0.0).to_numpy(dtype=np.float32)
    mkt_mat_ev = np.clip(mkt_mat_ev, -5.0, 5.0)

    # Strictly isolate <=09:40 event universe (exclude morn_cnt>0-only rows that depend on 09:25..09:55 news!)
    if "is_event_0940" in ev.columns:
        mask_0940 = ev["is_event_0940"].astype(bool).to_numpy()
    else:
        mask_0940 = ((ev["gap_z"].abs() >= 1.1) | (ev["rvol5"] >= 1.6) | (ev["pre_cnt"] > 0)).to_numpy()
    ev_940 = ev.loc[mask_0940].reset_index(drop=True)
    mkt_mat_940 = mkt_mat_ev[mask_0940]

    x_0940_all = _cs_rank_norm(ev_940, FEATS_0940, "d")
    x_0950_all = _cs_rank_norm(ev_940, FEATS_0950, "d")
    x_1005_all = _cs_rank_norm(ev, FEATS_1005, "d")

    active_folds = build_dynamic_centurion_folds(str(ev["d"].max()) if len(ev) else None)
    dyn_cutoffs: dict[str, Any] | None = None
    if args.only_live_fold and args.dynamic_live_cutoff:
        dp_dates_only = pd.to_datetime(
            pd.read_parquet(data_dir / "daily_short_horizon_panel.parquet", columns=["date"])["date"]
        ).dt.strftime("%Y%m%d")
        dyn_cutoffs = compute_dynamic_centurion_cutoffs(ev["d"], dp_dates_only)
        active_folds[-1] = (
            dyn_cutoffs["train_end_intraday"],
            dyn_cutoffs["train_end_daily_purge"],
            dyn_cutoffs["test_start_intraday"],
            dyn_cutoffs["latest_intraday_date"],
        )

    fold_indices = [len(active_folds) - 1] if args.only_live_fold else list(range(len(active_folds)))
    oos_ev_chunks = []
    live_tr_e = active_folds[-1][0]
    live_tr_d5 = active_folds[-1][1]
    intraday_live_saved = False
    daily_live_saved = False
    for fi in fold_indices:
        tr_e, _, te_s, te_e = active_folds[fi]
        m_tr = (ev_940["d"] <= tr_e).to_numpy()
        m_te = ((ev_940["d"] >= te_s) & (ev_940["d"] <= te_e)).to_numpy()
        m_tr_1005 = (ev["d"] <= tr_e).to_numpy()
        m_te_1005 = ((ev["d"] >= te_s) & (ev["d"] <= te_e)).to_numpy()
        if m_tr.sum() < 200 or m_te.sum() == 0:
            continue
        tr_df = ev_940.loc[m_tr].reset_index(drop=True)
        te_df = ev_940.loc[m_te].reset_index(drop=True)
        is_last_fold = fi == len(active_folds) - 1

        # 1. 09:40 Short Breakdown/Fade (target = sh_0940_20)
        y_940 = np.clip(tr_df["sh_0940_20"].to_numpy(dtype=np.float32), -0.10, 0.15)
        mono_list_940 = [MONO_0940.get(c, 0) for c in FEATS_0940]
        lgb_940 = lgb.LGBMRegressor(
            n_estimators=220, learning_rate=0.03, num_leaves=15, min_child_samples=150,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=6.0, reg_lambda=15.0,
            monotone_constraints=mono_list_940, random_state=42 + fi, verbose=-1,
        )
        lgb_940.fit(x_0940_all[m_tr], y_940)
        cat_940 = CatBoostRegressor(
            iterations=300, learning_rate=0.04, depth=5, l2_leaf_reg=12.0,
            random_seed=42 + fi, verbose=0, task_type="GPU" if device.type == "cuda" else "CPU",
        )
        cat_940.fit(x_0940_all[m_tr], y_940)
        gate_940 = train_5seed_gate(
            tr_df, te_df, x_0940_all[m_tr], x_0940_all[m_te], mkt_mat_940[m_tr], mkt_mat_940[m_te],
            y_940 - 0.0012, device, "d", epochs=16,
            save_path=(models_dir / "gate_0940_5s.pt") if is_last_fold else None,
        )
        if is_last_fold:
            tmp_lgb = models_dir / f".lgb_0940.txt.tmp.{os.getpid()}"
            lgb_940.booster_.save_model(str(tmp_lgb))
            os.replace(tmp_lgb, models_dir / "lgb_0940.txt")
            tmp_cat = models_dir / f".cat_0940.cbm.tmp.{os.getpid()}"
            cat_940.save_model(str(tmp_cat))
            os.replace(tmp_cat, models_dir / "cat_0940.cbm")
            intraday_live_saved = True
            if args.only_live_fold:
                print(f"  [Live Intraday Fold {fi+1}/18] Saved 09:40 models to {models_dir}")
                continue

        # 2. 09:50 Beta-Hedged Event Alpha (target = y_ex_0950)
        y_950 = np.clip(tr_df["y_ex_0950"].to_numpy(dtype=np.float32), -0.12, 0.12)
        lgb_950 = lgb.LGBMRegressor(
            n_estimators=220, learning_rate=0.03, num_leaves=15, min_child_samples=150,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=6.0, reg_lambda=15.0,
            random_state=142 + fi, verbose=-1,
        )
        lgb_950.fit(x_0950_all[m_tr], y_950)
        cat_950 = CatBoostRegressor(
            iterations=300, learning_rate=0.04, depth=5, l2_leaf_reg=12.0,
            random_seed=142 + fi, verbose=0, task_type="GPU" if device.type == "cuda" else "CPU",
        )
        cat_950.fit(x_0950_all[m_tr], y_950)
        gate_950 = train_5seed_gate(
            tr_df, te_df, x_0950_all[m_tr], x_0950_all[m_te], mkt_mat_940[m_tr], mkt_mat_940[m_te],
            y_950, device, "d", epochs=16,
        )

        # 3. 10:05 Beta-Hedged Event Alpha (target = y_ex_1005, full event universe including morn_*)
        y_1005 = np.clip(ev.loc[m_tr_1005, "y_ex_1005"].to_numpy(dtype=np.float32), -0.12, 0.12)
        lgb_1005 = lgb.LGBMRegressor(
            n_estimators=220, learning_rate=0.03, num_leaves=15, min_child_samples=150,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=6.0, reg_lambda=15.0,
            random_state=242 + fi, verbose=-1,
        )
        lgb_1005.fit(x_1005_all[m_tr_1005], y_1005)
        pred_1005_map = pd.DataFrame({
            "d": ev.loc[m_te_1005, "d"].values,
            "sym": ev.loc[m_te_1005, "sym"].values,
            "pred_lgb_ex1005": lgb_1005.predict(x_1005_all[m_te_1005]).astype(np.float32),
        })

        out_cols = [
            c
            for c in [
                "d", "sym", "open_1d", "open_0940", "prev_c", "gap", "gap_z", "vol20", "dv20", "beta60",
                "rvol5", "cloc5", "b1_ret", "b3_ret", "pre_cnt", "pre_qm", "pre_qmin", "pre_qmax", "pre_earn",
                "raw_0940", "raw_0950", "raw_1005", "sh_0940_15", "sh_0940_20", "lg_0940_20",
                "sh_0950_20", "lg_0950_20", "sh_1005_20", "lg_1005_20", "y_ex_0940", "y_ex_0950", "y_ex_1005",
                "mkt_0940", "mkt_0950", "mkt_1005",
            ]
            if c in te_df.columns
        ]
        out_te = te_df[out_cols].copy()
        out_te["pred_lgb_sh940"] = lgb_940.predict(x_0940_all[m_te]).astype(np.float32)
        out_te["pred_cat_sh940"] = np.asarray(cat_940.predict(x_0940_all[m_te]), dtype=np.float32)
        out_te["pred_gate_sh940"] = gate_940
        out_te["pred_lgb_ex950"] = lgb_950.predict(x_0950_all[m_te]).astype(np.float32)
        out_te["pred_cat_ex950"] = np.asarray(cat_950.predict(x_0950_all[m_te]), dtype=np.float32)
        out_te["pred_gate_ex950"] = gate_950
        out_te = out_te.merge(pred_1005_map, on=["d", "sym"], how="left")
        out_te["pred_lgb_ex1005"] = out_te["pred_lgb_ex1005"].fillna(0.0).astype(np.float32)
        oos_ev_chunks.append(out_te)
        print(f"  [Intraday Fold {fi+1:2d}/18] {te_s}->{te_e} tr={len(tr_df)} te={len(te_df)} elapsed={time.time()-t0:.1f}s")

    if not args.only_live_fold:
        preds_intra = pd.concat(oos_ev_chunks, ignore_index=True)
        preds_intra.to_parquet(out_dir / "preds_intraday_wf.parquet", index=False)
        print(f"Saved preds_intraday_wf.parquet: {preds_intra.shape}")
    else:
        preds_intra = pd.DataFrame()

    # --- PART B: Daily H=5 Short-Horizon Cross-Sectional Walk-Forward (15d Purge Embargo) ---
    dp = pd.read_parquet(data_dir / "daily_short_horizon_panel.parquet")
    dp["d"] = pd.to_datetime(dp["date"]).dt.strftime("%Y%m%d")
    dp = dp.sort_values(["d", "symbol"]).reset_index(drop=True)
    f_d5 = [c for c in FEATS_DAILY_H5 if c in dp.columns]
    for c in f_d5:
        dp[c] = dp[c].fillna(0.0).astype(np.float32)
    x_d5_all = _cs_rank_norm(dp, f_d5, "d")
    mkt_d5 = dp[["vol_20d", "beta_spy_60", "log_dv_20d"]].fillna(0.0).to_numpy(dtype=np.float32)

    oos_d5_chunks = []
    for fi in fold_indices:
        _, tr_e_purge, te_s, te_e = active_folds[fi]
        if args.only_live_fold and dyn_cutoffs is not None:
            te_s = dyn_cutoffs["test_start_daily"]
            te_e = dyn_cutoffs["latest_daily_date"]
        m_tr = ((dp["d"] <= tr_e_purge) & dp["y5_cs"].notna()).to_numpy()
        m_te = ((dp["d"] >= te_s) & (dp["d"] <= te_e)).to_numpy()
        if m_tr.sum() < 1000 or m_te.sum() == 0:
            continue
        tr_df = dp.loc[m_tr].reset_index(drop=True)
        te_df = dp.loc[m_te].reset_index(drop=True)
        y5 = np.clip(tr_df["y5_cs"].to_numpy(dtype=np.float32), -0.20, 0.20)
        is_last_fold = fi == len(active_folds) - 1

        lgb_5 = lgb.LGBMRegressor(
            n_estimators=280, learning_rate=0.03, num_leaves=23, min_child_samples=250,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=5.0, reg_lambda=15.0,
            random_state=342 + fi, verbose=-1,
        )
        lgb_5.fit(x_d5_all[m_tr], y5)
        cat_5 = CatBoostRegressor(
            iterations=320, learning_rate=0.04, depth=5, l2_leaf_reg=15.0,
            random_seed=342 + fi, verbose=0, task_type="GPU" if device.type == "cuda" else "CPU",
        )
        cat_5.fit(x_d5_all[m_tr], y5)
        if is_last_fold:
            tmp_lgb5 = models_dir / f".lgb_h5.txt.tmp.{os.getpid()}"
            lgb_5.booster_.save_model(str(tmp_lgb5))
            os.replace(tmp_lgb5, models_dir / "lgb_h5.txt")
            tmp_cat5 = models_dir / f".cat_h5.cbm.tmp.{os.getpid()}"
            cat_5.save_model(str(tmp_cat5))
            os.replace(tmp_cat5, models_dir / "cat_h5.cbm")
            daily_live_saved = True
            if args.only_live_fold:
                print(f"  [Live Daily H5 Fold {fi+1}/18] Saved H5 models to {models_dir}")
                continue
        gate_5 = train_5seed_gate(
            tr_df, te_df, x_d5_all[m_tr], x_d5_all[m_te], mkt_d5[m_tr], mkt_d5[m_te],
            y5, device, "d", epochs=14,
        )

        out_d = te_df[[
            "date", "symbol", "fwd_open_1", "fwd_open_5", "fwd_open_10", "fwd_open_40",
            "zero_ml_rule", "pred_master_h40_5s", "pred_lgb_mono", "pred_cat_mono",
            "pred_master_h10_5s", "pred_lgb_h10", "pred_cat_h10",
            "vol_20d", "beta_spy_60", "log_dv_20d", "no_news_rev_5d",
        ]].copy()
        out_d["pred_lgb_h5"] = lgb_5.predict(x_d5_all[m_te]).astype(np.float32)
        out_d["pred_cat_h5"] = np.asarray(cat_5.predict(x_d5_all[m_te]), dtype=np.float32)
        out_d["pred_gate_h5"] = gate_5
        oos_d5_chunks.append(out_d)
        print(f"  [Daily H5 Fold {fi+1:2d}/18] {te_s}->{te_e} tr={len(tr_df)} te={len(te_df)} elapsed={time.time()-t0:.1f}s")

    if args.only_live_fold:
        verify_centurion_live_weights(
            models_dir,
            intraday_saved=intraday_live_saved,
            daily_saved=daily_live_saved,
        )

    live_meta = {
        "fold_index": len(active_folds) - 1,
        "train_end_intraday": live_tr_e,
        "train_end_daily_purge": live_tr_d5,
        "latest_intraday_date": dyn_cutoffs["latest_intraday_date"] if dyn_cutoffs else active_folds[-1][3],
        "latest_daily_date": dyn_cutoffs["latest_daily_date"] if dyn_cutoffs else active_folds[-1][3],
        "daily_purge_td": dyn_cutoffs["daily_purge_td"] if dyn_cutoffs else 15,
        "backend": args.backend_label or ("local-cuda" if device.type == "cuda" else str(device)),
        "feats_0940": FEATS_0940,
        "mkt_cols": mkt_cols,
        "feats_h5": f_d5,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp_meta = models_dir / f".centurion_live_meta.json.tmp.{os.getpid()}"
    tmp_meta.write_text(json.dumps(live_meta, indent=2), encoding="utf-8")
    os.replace(tmp_meta, models_dir / "centurion_live_meta.json")

    if args.only_live_fold:
        print("LIVE FOLD EXPORT COMPLETE:", live_meta)
        return

    preds_short = pd.concat(oos_d5_chunks, ignore_index=True)
    preds_short.to_parquet(out_dir / "preds_short_wf.parquet", index=False)

    meta = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "folds": len(active_folds),
        "intraday_rows": len(preds_intra),
        "short_rows": len(preds_short),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "centurion_model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("TRAINING COMPLETE:", meta)


if __name__ == "__main__":
    main()
