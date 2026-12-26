"""Colab A100 14-Fold Walk-Forward Purged Trainer for Catalyst & Dual-20cm Mainline Engine.

Trains 3 diverse non-linear model families across 14 expanding semi-annual folds (`2020H1 .. 2026H2`):
  1. `cat_gpu_5d`   : GPU CatBoost Regressor (`RMSE` on cross-sectional rank-centered `y_5d_open_rk`)
  2. `cat_gpu_10d`  : GPU CatBoost Regressor (`RMSE` on cross-sectional rank-centered `y_10d_open_rk`)
  3. `lgb_huber_5d` : LightGBM Huber Regressor (`huber` on Winsorized `y_5d_open_rk`, avoiding LambdaRank lottery inversion!)
  4. `mlp_gpu_5d`   : PyTorch A100 Residual Tabular Gated-MLP with Huber loss & CosineAnnealingLR

Anti-Leakage Purge Guarantees:
  - `y_5d_open` spans `T+1 .. T+6` open; `y_10d_open` spans `T+1 .. T+11` open.
  - Every fold enforces a HARD >= 12-TRADING-DAY PURGE GAP between `train_end` and `valid_start`, AND between
    `valid_end` and `test_start` (verified programmatically with `assert gap_td >= 12` before training starts!).
  - Ensemble blend weights (`cat_gpu_5d`, `cat_gpu_10d`, `lgb_huber_5d`, `mlp_gpu_5d`) are calibrated STRICTLY on
    IS OOF folds (`2020H1 .. 2022H2`, `date <= 2022-12-15`) and applied frozen to Pure OOS folds (`2023H1 .. 2026H2`)!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


FOLDS_14: list[dict[str, str]] = [
    # For 2020H1 (first IS fold, 1y 2019 history): train 2019-01..2019-09, valid 2019-10..2019-12, test 2020H1
    {"name": "2020H1", "train_end": "2019-09-12", "valid_start": "2019-10-08", "valid_end": "2019-12-12", "test_start": "2020-01-02", "test_end": "2020-06-30"},
    {"name": "2020H2", "train_end": "2019-12-12", "valid_start": "2020-01-02", "valid_end": "2020-06-11", "test_start": "2020-07-01", "test_end": "2020-12-31"},
    {"name": "2021H1", "train_end": "2020-06-11", "valid_start": "2020-07-01", "valid_end": "2020-12-14", "test_start": "2021-01-04", "test_end": "2021-06-30"},
    {"name": "2021H2", "train_end": "2020-12-14", "valid_start": "2021-01-04", "valid_end": "2021-06-10", "test_start": "2021-07-01", "test_end": "2021-12-31"},
    {"name": "2022H1", "train_end": "2021-06-10", "valid_start": "2021-07-01", "valid_end": "2021-12-14", "test_start": "2022-01-04", "test_end": "2022-06-30"},
    {"name": "2022H2", "train_end": "2021-12-14", "valid_start": "2022-01-04", "valid_end": "2022-06-13", "test_start": "2022-07-01", "test_end": "2022-12-30"},
    {"name": "2023H1", "train_end": "2022-06-13", "valid_start": "2022-07-01", "valid_end": "2022-12-13", "test_start": "2023-01-03", "test_end": "2023-06-30"},
    {"name": "2023H2", "train_end": "2022-12-13", "valid_start": "2023-01-03", "valid_end": "2023-06-12", "test_start": "2023-07-03", "test_end": "2023-12-29"},
    {"name": "2024H1", "train_end": "2023-06-12", "valid_start": "2023-07-03", "valid_end": "2023-12-13", "test_start": "2024-01-02", "test_end": "2024-06-28"},
    {"name": "2024H2", "train_end": "2023-12-13", "valid_start": "2024-01-02", "valid_end": "2024-06-12", "test_start": "2024-07-01", "test_end": "2024-12-31"},
    {"name": "2025H1", "train_end": "2024-06-12", "valid_start": "2024-07-01", "valid_end": "2024-12-12", "test_start": "2025-01-02", "test_end": "2025-06-30"},
    {"name": "2025H2", "train_end": "2024-12-12", "valid_start": "2025-01-02", "valid_end": "2025-06-12", "test_start": "2025-07-01", "test_end": "2025-12-31"},
    {"name": "2026H1", "train_end": "2025-06-12", "valid_start": "2025-07-01", "valid_end": "2025-12-12", "test_start": "2026-01-05", "test_end": "2026-06-30"},
    {"name": "2026H2", "train_end": "2025-12-12", "valid_start": "2026-01-05", "valid_end": "2026-06-11", "test_start": "2026-07-01", "test_end": "2026-12-31"},
]


def build_dynamic_catalyst_folds(cal: pd.DatetimeIndex, min_td_gap: int = 12) -> list[dict[str, str]]:
    """Preserve all pre-2027 FOLDS_14 verbatim and dynamically extend semi-annually beyond 2026-12-31."""
    cal_sorted = pd.DatetimeIndex(sorted(pd.DatetimeIndex(cal).unique()))
    folds = [dict(f) for f in FOLDS_14]
    if len(cal_sorted) == 0 or cal_sorted[-1] <= pd.Timestamp("2026-12-31"):
        return folds
    for yr in range(2027, int(cal_sorted[-1].year) + 1):
        for half, te_s_nom, te_e_nom, va_s_nom in (
            (1, f"{yr}-01-01", f"{yr}-06-30", f"{yr - 1}-07-01"),
            (2, f"{yr}-07-01", f"{yr}-12-31", f"{yr}-01-01"),
        ):
            te_c = cal_sorted[(cal_sorted >= pd.Timestamp(te_s_nom)) & (cal_sorted <= pd.Timestamp(te_e_nom))]
            if len(te_c) == 0:
                continue
            te_s_pos = int(cal_sorted.searchsorted(te_c[0], side="left"))
            va_e_pos = max(0, te_s_pos - min_td_gap - 1)
            va_c = cal_sorted[(cal_sorted >= pd.Timestamp(va_s_nom)) & (cal_sorted <= cal_sorted[va_e_pos])]
            if len(va_c) == 0:
                continue
            va_s_pos = int(cal_sorted.searchsorted(va_c[0], side="left"))
            tr_e_pos = max(0, va_s_pos - min_td_gap - 1)
            folds.append({
                "name": f"{yr}H{half}",
                "train_end": cal_sorted[tr_e_pos].strftime("%Y-%m-%d"),
                "valid_start": cal_sorted[va_s_pos].strftime("%Y-%m-%d"),
                "valid_end": cal_sorted[va_e_pos].strftime("%Y-%m-%d"),
                "test_start": te_c[0].strftime("%Y-%m-%d"),
                "test_end": te_c[-1].strftime("%Y-%m-%d"),
            })
    return folds


def verify_purge_gaps(cal: pd.DatetimeIndex, min_td_gap: int = 12) -> list[dict[str, Any]]:
    audit = []
    for f in build_dynamic_catalyst_folds(cal, min_td_gap=min_td_gap):
        tr_pos = int(cal.searchsorted(pd.Timestamp(f["train_end"]), side="right")) - 1
        va_s_pos = int(cal.searchsorted(pd.Timestamp(f["valid_start"]), side="left"))
        va_e_pos = int(cal.searchsorted(pd.Timestamp(f["valid_end"]), side="right")) - 1
        te_s_pos = int(cal.searchsorted(pd.Timestamp(f["test_start"]), side="left"))
        gap1 = va_s_pos - tr_pos
        gap2 = te_s_pos - va_e_pos
        if gap1 < min_td_gap or gap2 < min_td_gap:
            raise AssertionError(f"PURGE VIOLATION in {f['name']}: gap1={gap1}, gap2={gap2} (< {min_td_gap} trading days!)")
        audit.append({"fold": f["name"], "train_valid_td_gap": gap1, "valid_test_td_gap": gap2})
    return audit


def daily_rank_ic(df_sub: pd.DataFrame, pred_col: str, target_col: str = "y_5d_open") -> tuple[float, float, float]:
    """Compute mean daily Spearman Rank IC, ICIR, and Top5% - EW spread."""
    sub = df_sub[["date", pred_col, target_col]].dropna()
    if sub.empty:
        return 0.0, 0.0, 0.0
    ics: list[float] = []
    top5_ex: list[float] = []
    for _, g in sub.groupby("date", sort=False):
        if len(g) < 30:
            continue
        p = g[pred_col].to_numpy(dtype=np.float64)
        y = g[target_col].to_numpy(dtype=np.float64)
        pr = pd.Series(p).rank().to_numpy()
        yr = pd.Series(y).rank().to_numpy()
        pc = pr - pr.mean()
        yc = yr - yr.mean()
        den = math.sqrt(float(np.dot(pc, pc) * np.dot(yc, yc)))
        if den > 1e-12:
            ics.append(float(np.dot(pc, yc) / den))
        k5 = max(1, int(len(y) * 0.05))
        top_idx = np.argpartition(-p, k5)[:k5]
        top5_ex.append(float(y[top_idx].mean() - y.mean()))
    if not ics:
        return 0.0, 0.0, 0.0
    arr = np.asarray(ics)
    mu = float(arr.mean())
    sd = float(arr.std())
    return round(mu, 5), round(mu / sd if sd > 1e-9 else 0.0, 3), round(float(np.mean(top5_ex)) * 100.0, 4)


def train_pytorch_res_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    in_dim = X_tr.shape[1]

    class ResGatedMLP(nn.Module):
        def __init__(self, d_in: int, d_hid: int = 192) -> None:
            super().__init__()
            self.in_proj = nn.Sequential(nn.Linear(d_in, d_hid), nn.LayerNorm(d_hid), nn.SiLU())
            self.b1 = nn.Sequential(nn.Linear(d_hid, d_hid), nn.LayerNorm(d_hid), nn.SiLU(), nn.Dropout(0.20), nn.Linear(d_hid, d_hid))
            self.g1 = nn.Sequential(nn.Linear(d_hid, d_hid), nn.Sigmoid())
            self.norm1 = nn.LayerNorm(d_hid)
            self.b2 = nn.Sequential(nn.Linear(d_hid, d_hid), nn.LayerNorm(d_hid), nn.SiLU(), nn.Dropout(0.20), nn.Linear(d_hid, d_hid))
            self.head = nn.Linear(d_hid, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(x)
            h = self.norm1(h + self.b1(h) * self.g1(h))
            h = h + 0.5 * self.b2(h)
            return self.head(h).squeeze(-1)

    model = ResGatedMLP(in_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-3)
    epochs = 14
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.HuberLoss(delta=0.25)

    ds_tr = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    dl_tr = DataLoader(ds_tr, batch_size=4096, shuffle=True, drop_last=False)

    X_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)

    best_loss = float("inf")
    best_state = None
    patience = 4
    bad = 0

    for _ in range(epochs):
        model.train()
        for xb, yb in dl_tr:
            xb_d = xb.to(device, non_blocking=True)
            yb_d = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(xb_d)
            loss = loss_fn(pred, yb_d)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_preds = []
            for i in range(0, len(X_va_t), 16384):
                va_preds.append(model(X_va_t[i : i + 16384]))
            va_p = torch.cat(va_preds, dim=0)
            v_loss = float(loss_fn(va_p, y_va_t).item())
        if v_loss < best_loss - 1e-6:
            best_loss = v_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    te_preds: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(X_te), 16384):
            xb = torch.from_numpy(X_te[i : i + 16384]).to(device)
            te_preds.append(model(xb).cpu().numpy().astype(np.float32))
    del model, X_va_t, y_va_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(te_preds, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.json"

    try:
        t0 = time.time()
        import torch
        from catboost import CatBoostRegressor
        import lightgbm as lgb

        use_gpu = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if use_gpu else "CPU"
        print(f"[Colab-Catalyst] Device: {gpu_name} (CUDA={use_gpu})", flush=True)

        meta = json.loads((data_dir / "catalyst_ml_meta.json").read_text())
        feat_cols: list[str] = meta["feature_cols"]
        cal = pd.DatetimeIndex(pd.to_datetime(meta["calendar_dates"]))
        gap_audit = verify_purge_gaps(cal, min_td_gap=12)
        print(f"[Colab-Catalyst] Verified all 14 fold purge gaps >= 12 trading days!", flush=True)

        df = pd.read_parquet(data_dir / "catalyst_ml_dataset.parquet")
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df = df.sort_values(["date", "code"]).reset_index(drop=True)
        print(f"[Colab-Catalyst] Loaded dataset: {len(df):,} rows x {len(feat_cols)} features", flush=True)

        if meta.get("encoding") == "uint8_200":
            X_all = (df[feat_cols].to_numpy(dtype=np.float32, copy=True) * (1.0 / 200.0)) - 0.5
            r5_u8 = df["y_5d_open_rk"].to_numpy()
            r10_u8 = df["y_10d_open_rk"].to_numpy()
            y5_rk = np.where(r5_u8 <= 200, r5_u8.astype(np.float32) * (1.0 / 200.0) - 0.5, np.nan).astype(np.float32)
            y10_rk = np.where(r10_u8 <= 200, r10_u8.astype(np.float32) * (1.0 / 200.0) - 0.5, np.nan).astype(np.float32)
            y5_bp = df["y_5d_open"].to_numpy(dtype=np.int32)
            y10_bp = df["y_10d_open"].to_numpy(dtype=np.int32)
            df["y_5d_open"] = np.where(y5_bp > -32000, y5_bp.astype(np.float32) * 1e-4, np.nan).astype(np.float32)
            df["y_10d_open"] = np.where(y10_bp > -32000, y10_bp.astype(np.float32) * 1e-4, np.nan).astype(np.float32)
        else:
            X_all = df[feat_cols].to_numpy(dtype=np.float32, copy=True)
            if meta.get("quantized_int16_scale"):
                scale = float(meta["quantized_int16_scale"])
                X_all *= (1.0 / scale)
            y5_rk = df["y_5d_open_rk"].to_numpy(dtype=np.float32, copy=False)
            y10_rk = df["y_10d_open_rk"].to_numpy(dtype=np.float32, copy=False)
            if meta.get("quantized_int16_scale"):
                y5_rk = y5_rk * (1.0 / float(meta["quantized_int16_scale"]))
                y10_rk = y10_rk * (1.0 / float(meta["quantized_int16_scale"]))
        dts = df["date"].to_numpy()

        oof_chunks: list[pd.DataFrame] = []
        fold_logs: list[dict[str, Any]] = []

        cal_df = pd.DatetimeIndex(sorted(df["date"].unique()))
        active_folds = build_dynamic_catalyst_folds(cal_df)
        for idx_f, f in enumerate(active_folds):
            tf0 = time.time()
            tr_m5 = (dts <= np.datetime64(f["train_end"])) & np.isfinite(y5_rk)
            va_m5 = (dts >= np.datetime64(f["valid_start"])) & (dts <= np.datetime64(f["valid_end"])) & np.isfinite(y5_rk)
            tr_m10 = (dts <= np.datetime64(f["train_end"])) & np.isfinite(y10_rk)
            va_m10 = (dts >= np.datetime64(f["valid_start"])) & (dts <= np.datetime64(f["valid_end"])) & np.isfinite(y10_rk)
            te_m = (dts >= np.datetime64(f["test_start"])) & (dts <= np.datetime64(f["test_end"]))

            X_tr5, y_tr5 = X_all[tr_m5], y5_rk[tr_m5]
            X_va5, y_va5 = X_all[va_m5], y5_rk[va_m5]
            X_tr10, y_tr10 = X_all[tr_m10], y10_rk[tr_m10]
            X_va10, y_va10 = X_all[va_m10], y10_rk[va_m10]
            X_te = X_all[te_m]

            # 1. GPU CatBoost 5d
            cb_params5: dict[str, Any] = {
                "iterations": 1600,
                "learning_rate": 0.035,
                "depth": 6,
                "l2_leaf_reg": 15.0,
                "loss_function": "RMSE",
                "eval_metric": "RMSE",
                "random_seed": 42 + idx_f,
                "verbose": False,
            }
            if use_gpu:
                cb_params5["task_type"] = "GPU"
            cb5 = CatBoostRegressor(**cb_params5)
            cb5.fit(X_tr5, y_tr5, eval_set=(X_va5, y_va5), early_stopping_rounds=120, verbose=False)
            p_cb5 = cb5.predict(X_te).astype(np.float32)

            # 2. GPU CatBoost 10d (medium-horizon sector/catalyst drift)
            cb_params10 = dict(cb_params5, random_seed=142 + idx_f)
            cb10 = CatBoostRegressor(**cb_params10)
            cb10.fit(X_tr10, y_tr10, eval_set=(X_va10, y_va10), early_stopping_rounds=120, verbose=False)
            p_cb10 = cb10.predict(X_te).astype(np.float32)

            # 3. LightGBM Huber 5d (immune to extreme right-tail lottery noise!)
            dtr = lgb.Dataset(X_tr5, label=y_tr5)
            dva = lgb.Dataset(X_va5, label=y_va5, reference=dtr)
            lgb_p = {
                "objective": "huber",
                "alpha": 0.25,
                "metric": "huber",
                "learning_rate": 0.03,
                "num_leaves": 63,
                "max_depth": 6,
                "min_child_samples": 80,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.65,
                "reg_alpha": 30.0,
                "reg_lambda": 120.0,
                "n_jobs": 4,
                "verbose": -1,
                "seed": 42 + idx_f,
            }
            gbm = lgb.train(
                lgb_p,
                dtr,
                num_boost_round=1400,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            p_lgb5 = gbm.predict(X_te, num_iteration=gbm.best_iteration).astype(np.float32)

            # 4. PyTorch A100 Residual Gated-MLP 5d
            p_mlp5 = train_pytorch_res_mlp(X_tr5, y_tr5, X_va5, y_va5, X_te, seed=42 + idx_f)

            chunk = pd.DataFrame(
                {
                    "date": df.loc[te_m, "date"].to_numpy(),
                    "code": df.loc[te_m, "code"].to_numpy(),
                    "fold": f["name"],
                    "is_20cm": df.loc[te_m, "is_20cm"].to_numpy(),
                    "y_5d_open": df.loc[te_m, "y_5d_open"].to_numpy(),
                    "y_10d_open": df.loc[te_m, "y_10d_open"].to_numpy(),
                    "cat_gpu_5d": p_cb5,
                    "cat_gpu_10d": p_cb10,
                    "lgb_huber_5d": p_lgb5,
                    "mlp_gpu_5d": p_mlp5,
                }
            )
            ic_cb5, ir_cb5, top5_cb5 = daily_rank_ic(chunk, "cat_gpu_5d", "y_5d_open")
            ic_lgb, _, top5_lgb = daily_rank_ic(chunk, "lgb_huber_5d", "y_5d_open")
            ic_mlp, _, top5_mlp = daily_rank_ic(chunk, "mlp_gpu_5d", "y_5d_open")
            print(
                f"  [Fold {f['name']}] n={len(chunk):,} ({time.time()-tf0:.1f}s) | "
                f"Cat5d IC={ic_cb5:+.4f} (Top5% {top5_cb5:+.2f}%) | "
                f"LGB5d IC={ic_lgb:+.4f} (Top5% {top5_lgb:+.2f}%) | "
                f"MLP5d IC={ic_mlp:+.4f} (Top5% {top5_mlp:+.2f}%)",
                flush=True,
            )
            fold_logs.append(
                {
                    "fold": f["name"],
                    "rows": int(len(chunk)),
                    "cat_gpu_5d_ic": ic_cb5,
                    "cat_gpu_5d_ir": ir_cb5,
                    "cat_gpu_5d_top5_ex_pct": top5_cb5,
                    "lgb_huber_5d_ic": ic_lgb,
                    "mlp_gpu_5d_ic": ic_mlp,
                }
            )
            oof_chunks.append(chunk)
            del cb5, cb10, gbm, dtr, dva
            gc.collect()

        oof = pd.concat(oof_chunks, ignore_index=True)

        # Per-date cross-sectional rank normalization of each model before blending
        model_cols = ["cat_gpu_5d", "cat_gpu_10d", "lgb_huber_5d", "mlp_gpu_5d"]
        for mc in model_cols:
            oof[f"{mc}_rk"] = oof.groupby("date")[mc].rank(pct=True).astype(np.float32)

        # Calibrate blend strictly on IS OOF (`date <= 2022-12-15`, zero OOS peeking!)
        is_sub = oof[oof["date"] <= pd.Timestamp("2022-12-15")].copy()
        cand_blends = {
            "equal_25_25_25_25": (0.25, 0.25, 0.25, 0.25),
            "cat_heavy_35_25_25_15": (0.35, 0.25, 0.25, 0.15),
            "short5d_40_10_30_20": (0.40, 0.10, 0.30, 0.20),
            "tree_deep_30_20_20_30": (0.30, 0.20, 0.20, 0.30),
        }
        best_bname = "cat_heavy_35_25_25_15"
        best_is_score = -1e9
        blend_is_diag: dict[str, Any] = {}
        for bname, (w1, w2, w3, w4) in cand_blends.items():
            is_sub["tmp_b"] = w1 * is_sub["cat_gpu_5d_rk"] + w2 * is_sub["cat_gpu_10d_rk"] + w3 * is_sub["lgb_huber_5d_rk"] + w4 * is_sub["mlp_gpu_5d_rk"]
            ic_v, ir_v, t5_v = daily_rank_ic(is_sub, "tmp_b", "y_5d_open")
            sc_v = ic_v * 100.0 + 0.5 * t5_v
            blend_is_diag[bname] = {"weights": [w1, w2, w3, w4], "is_ic": ic_v, "is_ir": ir_v, "is_top5_ex_pct": t5_v, "is_obj": round(sc_v, 4)}
            if sc_v > best_is_score:
                best_is_score = sc_v
                best_bname = bname

        w1, w2, w3, w4 = cand_blends[best_bname]
        oof["catalyst_ml_blend"] = (
            w1 * oof["cat_gpu_5d_rk"]
            + w2 * oof["cat_gpu_10d_rk"]
            + w3 * oof["lgb_huber_5d_rk"]
            + w4 * oof["mlp_gpu_5d_rk"]
        ).astype(np.float32)

        is_eval = oof[oof["date"] <= pd.Timestamp("2022-12-30")]
        oos_eval = oof[oof["date"] >= pd.Timestamp("2023-01-03")]

        summary_metrics: dict[str, Any] = {}
        for col in model_cols + ["catalyst_ml_blend"]:
            is_ic, is_ir, is_t5 = daily_rank_ic(is_eval, col, "y_5d_open")
            oos_ic, oos_ir, oos_t5 = daily_rank_ic(oos_eval, col, "y_5d_open")
            summary_metrics[col] = {
                "is_2020_2022": {"rank_ic_5d": is_ic, "icir": is_ir, "top5_minus_ew_5d_pct": is_t5},
                "oos_2023_2026": {"rank_ic_5d": oos_ic, "icir": oos_ir, "top5_minus_ew_5d_pct": oos_t5},
            }
            print(
                f"  [Summary {col:18s}] IS IC={is_ic:+.4f} (IR {is_ir:+.2f}, Top5% {is_t5:+.2f}%) | "
                f"OOS IC={oos_ic:+.4f} (IR {oos_ir:+.2f}, Top5% {oos_t5:+.2f}%)",
                flush=True,
            )

        out_cols = ["date", "code", "fold", "cat_gpu_5d", "cat_gpu_10d", "lgb_huber_5d", "mlp_gpu_5d", "catalyst_ml_blend"]
        oof[out_cols].to_parquet(out_dir / "pred_catalyst_colab_oof.parquet", index=False, compression="zstd")

        metrics_doc = {
            "device": gpu_name,
            "cuda_enabled": use_gpu,
            "elapsed_sec": round(time.time() - t0, 1),
            "purge_gap_audit": gap_audit,
            "selected_is_blend": best_bname,
            "blend_is_calibration": blend_is_diag,
            "model_summary": summary_metrics,
            "fold_logs": fold_logs,
        }
        (out_dir / "catalyst_colab_metrics.json").write_text(json.dumps(metrics_doc, indent=2), encoding="utf-8")
        status_path.write_text(json.dumps({"status": "ok", "rc": 0, "elapsed_sec": metrics_doc["elapsed_sec"]}), encoding="utf-8")
        print(f"[Colab-Catalyst] ALL 14 FOLDS DONE in {metrics_doc['elapsed_sec']}s!", flush=True)
    except Exception as exc:
        status_path.write_text(json.dumps({"status": "error", "rc": 1, "error": f"{type(exc).__name__}: {exc}"}), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
