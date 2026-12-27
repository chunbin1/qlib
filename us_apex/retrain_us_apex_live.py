"""US Apex Live-Fold Retrain Runner (Local CUDA / win-gpu / Unattended Colab GPU).

Trains the single latest live fold of US Apex with strict 42-trading-day embargo for H=40 labels:
  - `lgb_mono.txt`, `cat_mono.cbm`, `lgb_nofb.txt`, `lgb_no5m.txt` (exact 16-feature monotone spec)
  - `master_gate.pt` (exact 3D `MASTERFactorGateNet` with differentiable Top-K + IC loss)
  - Atomically writes `trees_meta.json` AND `us_apex_live_meta.json` with UTC ISO `trained_at`,
    dynamic `train_end` / `train_end_date`, `latest_date`, `embargo_td=42`, and `backend`.

Colab mode uses `cn_data_hub.v2.colab_auto_runtime.ColabAutoRuntime` (`L4 -> T4 -> A100`)
with atomic temporary staging and ironclad `DELETE` in `finally:` (0 leaked CU).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import time
import uuid
from typing import Any, Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

DEFAULT_CACHE_DIR = Path(
    os.environ.get("CBQ_US_APEX_CACHE_DIR", str(Path.home() / ".qlib" / "us_apex_cache"))
).expanduser()
DEFAULT_MODELS_DIR = Path(
    os.environ.get("CBQ_US_APEX_MODELS_DIR", str(Path.home() / ".qlib" / "us_apex_models"))
).expanduser()
DEFAULT_US_HUB_ROOT = Path(
    os.environ.get("CBQ_US_HUB_ROOT", str(Path.home() / ".qlib" / "us_hub_v1"))
).expanduser()

EMBARGO_TD = 42  # H=40 open-to-open forward label -> strict >= 42 trading-day embargo
EMBARGO_TD_H10 = 12  # H=10 open-to-open forward label -> strict >= 12 trading-day embargo
HORIZON_TD_H40 = 40
HORIZON_TD_H10 = 10
MASTER_5S_SEEDS: tuple[int, ...] = (42, 1042, 2042, 3042, 4042)
TRAIN_START_DATE = "2015-06-01"


def split_train_val_with_embargo(
    all_tr_t: Sequence[int] | np.ndarray,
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
    if eff_embargo < 0:
        raise ValueError(f"embargo_td must be non-negative, got {embargo_td}")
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

MONO_SPEC_16: list[tuple[str, int]] = [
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
FEATS_16 = [f for f, _ in MONO_SPEC_16]
SIGNS_16 = [s for _, s in MONO_SPEC_16]
NOFB_FEATS = [f for f in FEATS_16 if not (f.startswith("fb_") or f.startswith("earn_") or f.startswith("anal_"))]
NOFB_SIGNS = [s for f, s in MONO_SPEC_16 if f in NOFB_FEATS]
NO5M_FEATS = [f for f in FEATS_16 if not f.startswith("m5_")]
NO5M_SIGNS = [s for f, s in MONO_SPEC_16 if f in NO5M_FEATS]

MASTER_SPEC_12: list[tuple[str, int]] = [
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
DEFAULT_MKT_COLS = [
    "spy_above_sma200", "spy_sma50_200", "spy_mom_20d", "spy_mom_60d", "spy_vol_20d", "spy_vol_60d",
    "qqq_spy_rel_20d", "qqq_spy_rel_60d", "iwm_spy_rel_20d", "tlt_mom_20d", "gld_mom_20d",
    "spx_breadth_50", "spx_breadth_200", "spx_cs_disp_20d",
]


def _pick_fresher_file(hub_path: Path, cache_path: Path) -> Path:
    """Pick the fresher file by mtime between `us_hub_v1` and legacy cache (tie -> `us_hub_v1`)."""
    hub_ok = hub_path.is_file()
    cache_ok = cache_path.is_file()
    if hub_ok and cache_ok:
        if cache_path.stat().st_mtime > hub_path.stat().st_mtime:
            return cache_path
        return hub_path
    if hub_ok:
        return hub_path
    return cache_path


def resolve_apex_inputs(cache_dir: Path, hub_root: Path) -> tuple[Path, Path]:
    """Pick fresher of canonical `us_hub_v1` vs legacy `us_apex_cache` (tie -> `us_hub_v1`)."""
    hub_panel = hub_root / "gold" / "us_apex" / "us_apex_panel.parquet"
    hub_mkt = hub_root / "silver" / "regime" / "market_state.parquet"
    panel_p = _pick_fresher_file(hub_panel, cache_dir / "us_apex_panel.parquet")
    mkt_p = _pick_fresher_file(hub_mkt, cache_dir / "market_state.parquet")
    return panel_p, mkt_p


def compute_dynamic_apex_cutoff(
    dates: pd.DatetimeIndex | Sequence[Any],
    *,
    embargo_td: int = EMBARGO_TD,
) -> dict[str, Any]:
    """Compute strictly leak-free US Apex live-fold cutoff with >= 42 trading-day embargo for H=40."""
    idx = pd.DatetimeIndex(pd.to_datetime(list(dates))).sort_values().unique()
    if len(idx) < embargo_td + 260:
        raise ValueError(f"Insufficient US Apex calendar length ({len(idx)}) for H=40 live fold")
    latest_pos = len(idx) - 1
    train_end_pos = latest_pos - int(embargo_td)
    val_start_pos = max(0, train_end_pos - 126)
    gap = latest_pos - train_end_pos
    assert gap >= int(embargo_td), f"Embargo gap {gap} < {embargo_td}"
    return {
        "train_start": str(idx[0].date()),
        "train_end": str(idx[train_end_pos].date()),
        "val_start": str(idx[val_start_pos].date()),
        "latest_date": str(idx[latest_pos].date()),
        "embargo_td": int(gap),
        "cal_days_embargo": int((idx[latest_pos] - idx[train_end_pos]).days),
    }


def _cs_rank_norm(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        rk = out.groupby("date")[c].rank(pct=True)
        out[c] = (rk * 2.0 - 1.0).fillna(0.0).astype(np.float32)
    return out


def build_cs_excess_target(df: pd.DataFrame, col: str = "fwd_open_40", clip_bound: float = 0.40) -> pd.Series:
    """Cross-sectionally demean target per date, then clip to [-clip_bound, +clip_bound] (exact 04/05 parity)."""
    ex = df[col] - df.groupby("date")[col].transform("mean")
    return ex.clip(-clip_bound, clip_bound).astype(np.float32)


def train_us_apex_live_fold_local(
    panel_path: Path,
    mkt_path: Path,
    out_dir: Path,
    *,
    backend_label: str = "local-cuda",
    embargo_td: int = EMBARGO_TD,
    embargo_td_h10: int = EMBARGO_TD_H10,
    n_jobs: int = 8,
    epochs: int = 20,
    seeds_5s: Sequence[int] = MASTER_5S_SEEDS,
) -> dict[str, Any]:
    """Train US Apex live fold (LGB_Mono, Cat_Mono, ablations, MASTER-FactorGate 1s + 5s H40/H10)."""
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    import pyarrow.parquet as pq
    import torch
    import torch.nn as nn

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[US-Apex:{backend_label}] Loading panel={panel_path.name} (device={device})", flush=True)

    avail_cols = set(pq.ParquetFile(panel_path).schema.names)
    if "fwd_open_10" not in avail_cols:
        raise ValueError(f"Panel {panel_path} missing required `fwd_open_10` column for master_h10_5s.pt")
    need_cols = list(
        dict.fromkeys(
            ["date", "symbol", "fwd_open_40", "fwd_open_10", "fwd_open_1", "vol_20d", "log_dv_20d", *FEATS_16]
        )
    )
    df = pd.read_parquet(panel_path, columns=need_cols)
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df = df[df["date"] >= pd.Timestamp(TRAIN_START_DATE)].sort_values(["date", "symbol"]).reset_index(drop=True)

    all_dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    cutoffs = compute_dynamic_apex_cutoff(all_dates, embargo_td=embargo_td)
    cutoffs_h10 = compute_dynamic_apex_cutoff(all_dates, embargo_td=embargo_td_h10)
    train_end_ts = pd.Timestamp(cutoffs["train_end"])
    train_end_h10_ts = pd.Timestamp(cutoffs_h10["train_end"])

    # 1) Monotone Trees (LGB_Mono, Cat_Mono, LGB_NoFB, LGB_No5m) — exact parity with 04_train_monotone_qlib.py
    df_norm = _cs_rank_norm(df, FEATS_16)
    df_norm["y"] = build_cs_excess_target(df_norm, col="fwd_open_40", clip_bound=0.40)
    tr_mask = (df_norm["date"] <= train_end_ts) & df_norm["fwd_open_40"].notna()
    y_tr = df_norm.loc[tr_mask, "y"].to_numpy(dtype=np.float32)
    X_tr = df_norm.loc[tr_mask, FEATS_16].to_numpy(dtype=np.float32)

    m_lgb = lgb.LGBMRegressor(
        n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=12,
        min_child_samples=250, colsample_bytree=0.75, subsample=0.8, subsample_freq=1,
        reg_alpha=10.0, reg_lambda=40.0, monotone_constraints=SIGNS_16,
        n_jobs=n_jobs, random_state=42, verbose=-1,
    )
    m_lgb.fit(X_tr, y_tr)

    m_cat = CatBoostRegressor(
        iterations=250, learning_rate=0.03, depth=4, l2_leaf_reg=40.0,
        monotone_constraints=SIGNS_16, random_seed=42,
        thread_count=max(1, int(n_jobs)),
        allow_writing_files=False, verbose=0,
    )
    m_cat.fit(X_tr, y_tr)

    m_nf = lgb.LGBMRegressor(
        n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=12,
        min_child_samples=250, colsample_bytree=0.75, subsample=0.8, subsample_freq=1,
        reg_alpha=10.0, reg_lambda=40.0, monotone_constraints=NOFB_SIGNS,
        n_jobs=n_jobs, random_state=42, verbose=-1,
    )
    m_nf.fit(df_norm.loc[tr_mask, NOFB_FEATS].to_numpy(dtype=np.float32), y_tr)

    m_n5 = lgb.LGBMRegressor(
        n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=12,
        min_child_samples=250, colsample_bytree=0.75, subsample=0.8, subsample_freq=1,
        reg_alpha=10.0, reg_lambda=40.0, monotone_constraints=NO5M_SIGNS,
        n_jobs=n_jobs, random_state=42, verbose=-1,
    )
    m_n5.fit(df_norm.loc[tr_mask, NO5M_FEATS].to_numpy(dtype=np.float32), y_tr)
    print(f"[US-Apex:{backend_label}] Monotone trees fit done (tr_rows={int(tr_mask.sum())}) in {time.time()-t0:.1f}s", flush=True)

    # 2) MASTER-FactorGate (exact architecture from 05_train_master_gate_gpu.py)
    class MASTERFactorGateNet(nn.Module):
        def __init__(self, d_feat: int, d_mkt: int, d_model: int = 32, nhead: int = 4, dropout: float = 0.2):
            super().__init__()
            self.mkt_gate = nn.Sequential(
                nn.Linear(d_mkt, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, d_feat),
            )
            self.in_proj = nn.Linear(d_feat, d_model)
            self.inter_attn = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            self.res_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

        def forward(self, x_b: torch.Tensor, mkt_b: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
            w = torch.softmax(self.mkt_gate(mkt_b), dim=-1)
            base_score = (x_b * w.unsqueeze(1)).sum(dim=-1)
            h = self.in_proj(x_b)
            h_cross = self.inter_attn(h, src_key_padding_mask=pad_mask)
            res = 0.25 * torch.tanh(self.res_head(h_cross).squeeze(-1))
            return base_score + res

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

    mkt_raw = pd.read_parquet(mkt_path)
    mkt_raw.index = pd.to_datetime(mkt_raw.index).tz_localize(None)
    mkt_cols = [c for c in DEFAULT_MKT_COLS if c in mkt_raw.columns] or list(DEFAULT_MKT_COLS)
    m_df = mkt_raw.reindex(all_dates).ffill().fillna(0.0)
    for c in mkt_cols:
        if c not in m_df.columns:
            m_df[c] = 0.0
    m_df = m_df[mkt_cols]
    mkt_z = ((m_df - m_df.expanding(20).mean()) / (m_df.expanding(20).std().replace(0, 1.0) + 1e-6)).clip(-3.0, 3.0).fillna(0.0).to_numpy(dtype=np.float32)

    m_feats = [f for f, _ in MASTER_SPEC_12]
    df_m = df[["date", "symbol", "fwd_open_40", "fwd_open_10", *m_feats]].copy()
    for c, sgn in MASTER_SPEC_12:
        rk = df_m.groupby("date")[c].rank(pct=True)
        df_m[c] = ((rk * 2.0 - 1.0) * sgn).fillna(0.0).astype(np.float32)

    df_m["y_ex_h40"] = build_cs_excess_target(df_m, col="fwd_open_40", clip_bound=0.40)
    df_m["y_ex_h10"] = build_cs_excess_target(df_m, col="fwd_open_10", clip_bound=0.25)

    syms = np.sort(df_m["symbol"].unique())
    T, N, F = len(all_dates), len(syms), len(m_feats)
    ti = pd.Index(all_dates).get_indexer(df_m["date"])
    si = pd.Index(syms).get_indexer(df_m["symbol"])

    X_grid = np.zeros((T, N, F), dtype=np.float32)
    A_grid = np.zeros((T, N), dtype=bool)
    X_grid[ti, si] = df_m[m_feats].to_numpy(dtype=np.float32)
    A_grid[ti, si] = True

    X_t = torch.from_numpy(X_grid).float().to(device)
    A_t = torch.from_numpy(A_grid).to(device)
    M_t = torch.from_numpy(mkt_z).float().to(device)

    seed_list = [int(s) for s in seeds_5s]
    if len(seed_list) < 2:
        raise ValueError(f"seeds_5s must contain >= 2 distinct seeds, got {seed_list}")

    def _assert_state_finite(sd: dict[str, torch.Tensor], tag: str) -> None:
        for k, v in sd.items():
            if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all():
                raise RuntimeError(f"Non-finite weight tensor in {tag}:{k}")

    def _train_master_multi_seed(
        y_col: str,
        cutoff_ts: pd.Timestamp,
        *,
        horizon_td: int,
        emb_td: int,
        tag: str,
    ) -> tuple[list[dict[str, torch.Tensor]], list[float]]:
        y_grid = np.zeros((T, N), dtype=np.float32)
        v_grid = np.zeros((T, N), dtype=bool)
        y_vals = df_m[y_col].to_numpy(dtype=np.float32)
        v_grid[ti, si] = np.isfinite(y_vals)
        y_grid[ti, si] = np.nan_to_num(y_vals, nan=0.0)

        end_idx = int(all_dates.get_loc(cutoff_ts))
        all_tr_t = [t for t in range(end_idx + 1) if int(v_grid[t].sum()) >= 50]
        if len(all_tr_t) < 120:
            raise ValueError(f"Insufficient valid MASTER-FactorGate training days for {tag} ({len(all_tr_t)})")
        tr_days, va_days = split_train_val_with_embargo(all_tr_t, embargo_td=emb_td, horizon_td=horizon_td)

        Y_t = torch.from_numpy(y_grid).float().to(device)
        V_t = torch.from_numpy(v_grid).to(device)
        vb = torch.tensor(va_days, device=device)

        states: list[dict[str, torch.Tensor]] = []
        val_losses: list[float] = []
        for sd_val in seed_list:
            torch.manual_seed(sd_val)
            np.random.seed(sd_val)
            model = MASTERFactorGateNet(d_feat=F, d_mkt=len(mkt_cols)).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            best_val = float("inf")
            best_state: dict[str, torch.Tensor] | None = None
            bad_ep = 0
            for _ep in range(epochs):
                model.train()
                perm = np.random.permutation(tr_days)
                for i in range(0, len(perm), 64):
                    b = torch.tensor(perm[i : i + 64], device=device)
                    opt.zero_grad()
                    sc = model(X_t[b], M_t[b], ~A_t[b])
                    loss = batched_topk_ic_loss(sc, Y_t[b], V_t[b])
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite loss in {tag} seed={sd_val}")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                model.eval()
                with torch.inference_mode():
                    vsc = model(X_t[vb], M_t[vb], ~A_t[vb])
                    v_loss = float(batched_topk_ic_loss(vsc, Y_t[vb], V_t[vb]).item())
                if np.isfinite(v_loss) and v_loss < best_val:
                    best_val = v_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad_ep = 0
                else:
                    bad_ep += 1
                    if bad_ep >= 5:
                        break

            final_sd = best_state if best_state is not None else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            _assert_state_finite(final_sd, f"{tag}_s{sd_val}")
            states.append(final_sd)
            val_losses.append(round(float(best_val), 5))
            print(f"[US-Apex:{backend_label}] {tag} seed={sd_val} done: val_loss={best_val:.5f}", flush=True)
        return states, val_losses

    h40_states, h40_vlosses = _train_master_multi_seed(
        "y_ex_h40", train_end_ts, horizon_td=HORIZON_TD_H40, emb_td=int(cutoffs["embargo_td"]), tag="master_h40_5s"
    )
    h10_states, h10_vlosses = _train_master_multi_seed(
        "y_ex_h10", train_end_h10_ts, horizon_td=HORIZON_TD_H10, emb_td=int(cutoffs_h10["embargo_td"]), tag="master_h10_5s"
    )
    best_val = h40_vlosses[0]

    trained_at_iso = datetime.now(timezone.utc).isoformat()
    ckpt = {
        "state_dict": h40_states[0],
        "mono_spec": MASTER_SPEC_12,
        "mkt_cols": mkt_cols,
        "horizon_td": HORIZON_TD_H40,
        "embargo_td": int(cutoffs["embargo_td"]),
        "train_start_date": TRAIN_START_DATE,
        "fold_start": cutoffs["latest_date"],
        "train_end_date": cutoffs["train_end"],
        "trained_at": trained_at_iso,
        "backend": backend_label,
    }
    ckpt_h40_5s = {
        "state_dicts": h40_states,
        "state_dict": h40_states[0],
        "seeds": seed_list,
        "mono_spec": MASTER_SPEC_12,
        "mkt_cols": mkt_cols,
        "horizon_td": HORIZON_TD_H40,
        "embargo_td": int(cutoffs["embargo_td"]),
        "train_start_date": TRAIN_START_DATE,
        "fold_start": cutoffs["latest_date"],
        "train_end_date": cutoffs["train_end"],
        "trained_at": trained_at_iso,
        "backend": backend_label,
    }
    ckpt_h10_5s = {
        "state_dicts": h10_states,
        "state_dict": h10_states[0],
        "seeds": seed_list,
        "mono_spec": MASTER_SPEC_12,
        "mkt_cols": mkt_cols,
        "horizon_td": HORIZON_TD_H10,
        "embargo_td": int(cutoffs_h10["embargo_td"]),
        "train_start_date": TRAIN_START_DATE,
        "fold_start": cutoffs_h10["latest_date"],
        "train_end_date": cutoffs_h10["train_end"],
        "trained_at": trained_at_iso,
        "backend": backend_label,
    }
    trees_meta = {
        "feats": FEATS_16,
        "signs": SIGNS_16,
        "nofb_feats": NOFB_FEATS,
        "no5m_feats": NO5M_FEATS,
        "fold_start": cutoffs["latest_date"],
        "train_end": cutoffs["train_end"],
        "train_end_date": cutoffs["train_end"],
        "train_end_h10": cutoffs_h10["train_end"],
        "latest_date": cutoffs["latest_date"],
        "embargo_td": cutoffs["embargo_td"],
        "embargo_td_h10": cutoffs_h10["embargo_td"],
        "backend": backend_label,
        "trained_at": trained_at_iso,
    }
    live_meta = {
        "schema_version": "us_apex_live_v2",
        "strategy_key": "us_apex",
        "trained_at": trained_at_iso,
        "train_start": cutoffs["train_start"],
        "train_end": cutoffs["train_end"],
        "train_end_date": cutoffs["train_end"],
        "train_end_h10": cutoffs_h10["train_end"],
        "latest_date": cutoffs["latest_date"],
        "embargo_td": cutoffs["embargo_td"],
        "embargo_td_h10": cutoffs_h10["embargo_td"],
        "seeds_5s": seed_list,
        "backend": backend_label,
        "device": str(device),
        "val_loss_master_gate": round(best_val, 5),
        "val_loss_master_h40_5s": h40_vlosses,
        "val_loss_master_h10_5s": h10_vlosses,
        "elapsed_sec": round(time.time() - t0, 2),
        "artifacts": [
            "lgb_mono.txt",
            "cat_mono.cbm",
            "lgb_nofb.txt",
            "lgb_no5m.txt",
            "master_gate.pt",
            "master_h40_5s.pt",
            "master_h10_5s.pt",
            "trees_meta.json",
        ],
    }

    # Atomic stage -> install
    out_dir.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    for fn, saver in (
        ("lgb_mono.txt", lambda p: m_lgb.booster_.save_model(str(p))),
        ("cat_mono.cbm", lambda p: m_cat.save_model(str(p))),
        ("lgb_nofb.txt", lambda p: m_nf.booster_.save_model(str(p))),
        ("lgb_no5m.txt", lambda p: m_n5.booster_.save_model(str(p))),
        ("master_gate.pt", lambda p: torch.save(ckpt, p)),
        ("master_h40_5s.pt", lambda p: torch.save(ckpt_h40_5s, p)),
        ("master_h10_5s.pt", lambda p: torch.save(ckpt_h10_5s, p)),
        ("trees_meta.json", lambda p: p.write_text(json.dumps(trees_meta, ensure_ascii=False, indent=2), encoding="utf-8")),
        ("us_apex_live_meta.json", lambda p: p.write_text(json.dumps(live_meta, ensure_ascii=False, indent=2), encoding="utf-8")),
    ):
        tmp_p = out_dir / f".{fn}.tmp.{pid}"
        try:
            saver(tmp_p)
            os.replace(tmp_p, out_dir / fn)
        except BaseException:
            tmp_p.unlink(missing_ok=True)
            raise

    print(f"[US-Apex:{backend_label}] Saved live fold weights & metas -> {out_dir} in {time.time()-t0:.1f}s", flush=True)
    return live_meta


_COLAB_APEX_RUNNER_CODE = r'''
import json, pathlib, subprocess, sys, tarfile, time

p = pathlib.Path(__REMOTE_DIR_ABS__)
status_p = p / __STATUS_NAME__
try:
    t0 = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm", "catboost", "pyarrow"], check=True)
    raw = b"".join((p / f"apex_bundle_part_{i:03d}.bin").read_bytes() for i in range(__N_PARTS__))
    bundle_tar = p / "apex_bundle.tar.gz"
    bundle_tar.write_bytes(raw)
    work = p / "work"
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_tar, "r:gz") as tf:
        tf.extractall(work)
    out_dir = p / "out_models"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-u", str(work / "retrain_us_apex_live.py"),
        "--local-gpu",
        "--backend-label", "colab-gpu",
        "--panel-path", str(work / "us_apex_panel.parquet"),
        "--mkt-path", str(work / "market_state.parquet"),
        "--out-dir", str(out_dir),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"retrain_us_apex_live.py exited {rc}")

    out_tar = p / "us_apex_models.tar.gz"
    with tarfile.open(out_tar, "w:gz") as tf:
        for item in sorted(out_dir.iterdir()):
            tf.add(item, arcname=item.name)
    status_p.write_text(json.dumps({"status": "ok", "rc": 0, "elapsed_sec": round(time.time() - t0, 2)}))
except Exception as e:
    status_p.write_text(json.dumps({"status": "err", "rc": 1, "error": str(e)}))
    raise
'''


def _pack_apex_bundle(panel_p: Path, mkt_p: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=5) as tf:
        tf.add(panel_p, arcname="us_apex_panel.parquet")
        tf.add(mkt_p, arcname="market_state.parquet")
        tf.add(Path(__file__).resolve(), arcname="retrain_us_apex_live.py")
    return buf.getvalue()


def run_us_apex_on_colab_auto(
    panel_p: Path,
    mkt_p: Path,
    out_dir: Path,
    *,
    gpu_order: Sequence[str] = ("L4", "T4", "A100"),
) -> dict[str, Any]:
    from cn_data_hub.v2.colab_auto_runtime import (
        ColabAutoRuntime,
        colab_detect_prefix,
        colab_download_file,
        colab_ensure_dir,
        colab_run_kernel_code,
        colab_upload_bytes_parallel,
    )

    blob = _pack_apex_bundle(panel_p, mkt_p)
    print(f"[US-Apex-Colab] Packed compact bundle ({len(blob)/1e6:.2f} MB)", flush=True)
    remote_dir_name = "us_apex_live_colab"

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        out_tar = td_path / "us_apex_models.tar.gz"
        with ColabAutoRuntime(gpu_order=gpu_order) as rt:
            sess = rt.session()
            prefix = colab_detect_prefix(rt, sess)
            remote_rel = f"{prefix}/{remote_dir_name}" if prefix else remote_dir_name
            remote_abs = f"/content/{remote_dir_name}"
            colab_ensure_dir(rt, sess, remote_rel)

            n_parts = colab_upload_bytes_parallel(
                rt, remote_rel, blob, prefix_name="apex_bundle_part", part_bytes=3 * 1024 * 1024, max_workers=6,
            )
            status_name = f".status_apex_{uuid.uuid4().hex[:8]}.json"
            code = (
                _COLAB_APEX_RUNNER_CODE
                .replace("__REMOTE_DIR_ABS__", repr(remote_abs))
                .replace("__STATUS_NAME__", repr(status_name))
                .replace("__N_PARTS__", str(n_parts))
            )
            rc = colab_run_kernel_code(rt, sess, code, status_rel_path=f"{remote_rel}/{status_name}", timeout_sec=1800)
            if rc != 0:
                raise SystemExit(f"Colab US Apex training failed (rc={rc})")
            colab_download_file(rt, sess, f"{remote_rel}/us_apex_models.tar.gz", out_tar)

        extracted = td_path / "extracted"
        extracted.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_tar, "r:gz") as tf:
            tf.extractall(extracted)

        req_weights = (
            "lgb_mono.txt",
            "cat_mono.cbm",
            "lgb_nofb.txt",
            "lgb_no5m.txt",
            "master_gate.pt",
            "master_h40_5s.pt",
            "master_h10_5s.pt",
        )
        req_metas = ("trees_meta.json", "us_apex_live_meta.json")
        for req in (*req_weights, *req_metas):
            fp = extracted / req
            if not fp.is_file() or fp.stat().st_size == 0:
                raise RuntimeError(f"Missing or empty US Apex artifact from Colab: {req}")

        # Verify every downloaded PyTorch checkpoint is finite & multi-seed before atomic install
        from us_supercore._refresh_common import verify_pt_checkpoint_finite
        import torch

        for pt_name in ("master_gate.pt", "master_h40_5s.pt", "master_h10_5s.pt"):
            verify_pt_checkpoint_finite(extracted / pt_name)
        for multi_name in ("master_h40_5s.pt", "master_h10_5s.pt"):
            bundle = torch.load(extracted / multi_name, map_location="cpu", weights_only=False)
            if len(bundle.get("state_dicts") or []) < 5:
                raise RuntimeError(f"Downloaded {multi_name} has fewer than 5 seed state_dicts!")

        out_dir.mkdir(parents=True, exist_ok=True)
        install_order = [
            *(extracted / fn for fn in req_weights),
            *(item for item in sorted(extracted.iterdir()) if item.is_file() and item.name not in (*req_weights, *req_metas)),
            *(extracted / fn for fn in req_metas),
        ]
        for item in install_order:
            tmp_dst = out_dir / f".{item.name}.tmp.{os.getpid()}"
            shutil.copy2(item, tmp_dst)
            os.replace(tmp_dst, out_dir / item.name)
        return json.loads((out_dir / "us_apex_live_meta.json").read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="US Apex Live-Fold Retrain Runner")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--hub-root", default=str(DEFAULT_US_HUB_ROOT))
    ap.add_argument("--models-dir", "--out-dir", dest="out_dir", default=str(DEFAULT_MODELS_DIR))
    ap.add_argument("--panel-path", default="")
    ap.add_argument("--mkt-path", default="")
    ap.add_argument("--local-gpu", action="store_true")
    ap.add_argument("--colab-auto", action="store_true")
    ap.add_argument("--gpu-order", default="L4,T4,A100")
    ap.add_argument("--backend-label", default="")
    ap.add_argument("--build-bundle-only", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    cache_dir = Path(args.cache_dir).expanduser()
    hub_root = Path(args.hub_root).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    panel_p, mkt_p = resolve_apex_inputs(cache_dir, hub_root)
    if args.panel_path:
        panel_p = Path(args.panel_path).expanduser()
    if args.mkt_path:
        mkt_p = Path(args.mkt_path).expanduser()

    if args.dry_run:
        dates = pd.to_datetime(pd.read_parquet(panel_p, columns=["date"])["date"]).dt.tz_localize(None)
        dates = dates[dates >= pd.Timestamp(TRAIN_START_DATE)]
        cutoffs = compute_dynamic_apex_cutoff(dates)
        print(
            json.dumps(
                {
                    "ok": panel_p.is_file() and mkt_p.is_file(),
                    "dry_run": True,
                    "panel_path": str(panel_p),
                    "mkt_path": str(mkt_p),
                    "out_dir": str(out_dir),
                    "cutoffs": cutoffs,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    if args.build_bundle_only:
        dst = Path(args.build_bundle_only).expanduser()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(_pack_apex_bundle(panel_p, mkt_p))
        return 0

    if args.local_gpu:
        train_us_apex_live_fold_local(
            panel_p, mkt_p, out_dir, backend_label=args.backend_label or "local-cuda",
        )
        return 0

    gpu_order = [g.strip() for g in args.gpu_order.split(",") if g.strip()]
    run_us_apex_on_colab_auto(panel_p, mkt_p, out_dir, gpu_order=gpu_order)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
