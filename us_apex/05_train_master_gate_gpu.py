"""US Apex Step 3b: Batched 3D MASTER-FactorGate with Differentiable Top-K Portfolio Loss (CUDA / MPS / CPU)."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

CACHE_DIR = Path(os.environ.get("CBQ_US_APEX_CACHE_DIR", "~/.qlib/us_apex_cache")).expanduser()
MODELS_DIR = Path(os.environ.get("CBQ_US_APEX_MODELS_DIR", "~/.qlib/us_apex_models")).expanduser()
TRAIN_START_DATE = "2015-06-01"

MONO_SPEC: list[tuple[str, int]] = [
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
FEATS = [f for f, _ in MONO_SPEC]
DEFAULT_MKT_COLS = [
    "spy_above_sma200", "spy_sma50_200", "spy_mom_20d", "spy_mom_60d", "spy_vol_20d", "spy_vol_60d",
    "qqq_spy_rel_20d", "qqq_spy_rel_60d", "iwm_spy_rel_20d", "tlt_mom_20d", "gld_mom_20d",
    "spx_breadth_50", "spx_breadth_200", "spx_cs_disp_20d",
]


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
        # x_b: (B, N, d_feat), mkt_b: (B, d_mkt), pad_mask: (B, N) True where padded/inactive
        w = torch.softmax(self.mkt_gate(mkt_b), dim=-1)  # (B, d_feat) >= 0
        base_score = (x_b * w.unsqueeze(1)).sum(dim=-1)  # (B, N)
        h = self.in_proj(x_b)  # (B, N, d_model)
        h_cross = self.inter_attn(h, src_key_padding_mask=pad_mask)
        res = 0.25 * torch.tanh(self.res_head(h_cross).squeeze(-1))
        return base_score + res


def split_train_val_with_embargo(
    all_tr_t: Sequence[int] | np.ndarray,
    embargo_td: int,
    *,
    horizon_td: int | None = None,
    val_frac: float = 0.15,
    min_val: int = 30,
    min_train: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Split sorted training day indices into `(tr_t, va_t)` with a strict embargo gap.

    Guarantees `int(va_t[0]) - int(tr_t[-1]) > eff_horizon` so that multi-horizon
    labels at the end of `tr_t` never overlap with early-stopping validation `va_t`.
    """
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


def batched_topk_ic_loss(score: torch.Tensor, y_ex: torch.Tensor, valid_mask: torch.Tensor, temp: float = 0.15) -> torch.Tensor:
    # score, y_ex: (B, N), valid_mask: (B, N) bool
    masked_s = score.masked_fill(~valid_mask, -1e9)
    p_long = torch.softmax(masked_s / temp, dim=-1)  # (B, N)
    top_ret = (p_long * y_ex).sum(dim=-1).mean()

    cnt = valid_mask.sum(dim=-1, keepdim=True).clamp(min=1).float()
    s_mean = (score * valid_mask).sum(dim=-1, keepdim=True) / cnt
    y_mean = (y_ex * valid_mask).sum(dim=-1, keepdim=True) / cnt
    s_dm = (score - s_mean) * valid_mask
    y_dm = (y_ex - y_mean) * valid_mask
    ic = (s_dm * y_dm).sum(dim=-1) / (torch.sqrt((s_dm ** 2).sum(dim=-1) * (y_dm ** 2).sum(dim=-1)) + 1e-8)
    return -5.0 * top_ret - 0.5 * ic.mean()


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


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


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def predict_master_from_model(
    panel_df: pd.DataFrame,
    mkt_raw: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
    min_date: str | None = None,
) -> pd.DataFrame:
    """加载已保存的 MASTER-FactorGate 权重，对指定日期起（默认全量）做前向打分。"""
    ckpt_path = models_dir / "master_gate.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"未找到 MASTER-FactorGate 持久化权重：{ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    feats_spec: list[tuple[str, int]] = list(ckpt["mono_spec"])
    feats = [f for f, _ in feats_spec]
    mkt_cols: list[str] = list(ckpt["mkt_cols"])
    train_start_date = str(ckpt.get("train_start_date") or TRAIN_START_DATE)

    df = panel_df[["date", "symbol", "fwd_open_40", *feats]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] >= pd.Timestamp(train_start_date)].sort_values(["date", "symbol"]).reset_index(drop=True)
    for c, sgn in feats_spec:
        rk = df.groupby("date")[c].rank(pct=True)
        df[c] = ((rk * 2.0 - 1.0) * sgn).fillna(0.0).astype(np.float32)

    all_dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    mkt_z_all = _compute_mkt_z(mkt_raw, all_dates, mkt_cols)
    if min_date is not None:
        ts_min = pd.Timestamp(min_date)
        keep_d = all_dates >= ts_min
        sub_dates = all_dates[keep_d]
        mkt_z = mkt_z_all[keep_d]
        df = df[df["date"] >= ts_min].reset_index(drop=True)
    else:
        sub_dates = all_dates
        mkt_z = mkt_z_all

    syms = sorted(df["symbol"].unique())
    T, N = len(sub_dates), len(syms)
    d_idx = {d: i for i, d in enumerate(sub_dates)}
    s_idx = {s: i for i, s in enumerate(syms)}

    X_grid = np.zeros((T, N, len(feats)), dtype=np.float32)
    Active_grid = np.zeros((T, N), dtype=bool)
    ti = np.array([d_idx[d] for d in df["date"]], dtype=np.int32)
    si = np.array([s_idx[s] for s in df["symbol"]], dtype=np.int32)
    X_grid[ti, si, :] = df[feats].to_numpy(dtype=np.float32)
    Active_grid[ti, si] = True

    device = _pick_device()
    model = MASTERFactorGateNet(d_feat=len(feats), d_mkt=len(mkt_cols)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    pred_grid = np.full((T, N), np.nan, dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, T, 256):
            end = min(T, start + 256)
            xb = torch.from_numpy(X_grid[start:end]).float().to(device)
            mb = torch.from_numpy(mkt_z[start:end]).float().to(device)
            pb = torch.from_numpy(~Active_grid[start:end]).to(device)
            pred_grid[start:end] = model(xb, mb, pb).cpu().numpy()

    out = df[["date", "symbol", "fwd_open_40"]].copy()
    out["pred_master_gate"] = pred_grid[ti, si]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, default=CACHE_DIR / "us_apex_panel.parquet")
    parser.add_argument("--mkt", type=Path, default=CACHE_DIR / "market_state.parquet")
    parser.add_argument("--output", type=Path, default=CACHE_DIR / "pred_master_gate.parquet")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = _pick_device()
    print(f"[MASTER-Gate] Device={device}, {len(FEATS)} aligned features, Batched 3D H=40", flush=True)

    need_cols = ["date", "symbol", "fwd_open_40"] + FEATS
    df = pd.read_parquet(args.panel, columns=need_cols)
    df = df[df["date"] >= TRAIN_START_DATE].sort_values(["date", "symbol"]).reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])

    for c, sgn in MONO_SPEC:
        rk = df.groupby("date")[c].rank(pct=True)
        df[c] = ((rk * 2.0 - 1.0) * sgn).fillna(0.0).astype(np.float32)

    ex40 = df["fwd_open_40"] - df.groupby("date")["fwd_open_40"].transform("mean")
    df["y_ex"] = ex40.clip(-0.40, 0.40).astype(np.float32)

    dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    syms = sorted(df["symbol"].unique())
    T, N = len(dates), len(syms)
    d_idx = {d: i for i, d in enumerate(dates)}
    s_idx = {s: i for i, s in enumerate(syms)}

    X_grid = np.zeros((T, N, len(FEATS)), dtype=np.float32)
    Y_grid = np.zeros((T, N), dtype=np.float32)
    Valid_label = np.zeros((T, N), dtype=bool)
    Active_grid = np.zeros((T, N), dtype=bool)

    ti = np.array([d_idx[d] for d in df["date"]], dtype=np.int32)
    si = np.array([s_idx[s] for s in df["symbol"]], dtype=np.int32)
    X_grid[ti, si, :] = df[FEATS].to_numpy(dtype=np.float32)
    y_vals = df["y_ex"].to_numpy(dtype=np.float32)
    Valid_label[ti, si] = ~np.isnan(y_vals)
    Y_grid[ti, si] = np.nan_to_num(y_vals, nan=0.0)
    Active_grid[ti, si] = True

    mkt_raw = pd.read_parquet(args.mkt)
    mkt_cols = [c for c in DEFAULT_MKT_COLS if c in mkt_raw.columns] or DEFAULT_MKT_COLS
    mkt_z_arr = _compute_mkt_z(mkt_raw, dates, mkt_cols)

    X_t = torch.from_numpy(X_grid).float().to(device)
    Y_t = torch.from_numpy(Y_grid).float().to(device)
    V_t = torch.from_numpy(Valid_label).to(device)
    A_t = torch.from_numpy(Active_grid).to(device)
    M_t = torch.from_numpy(mkt_z_arr).float().to(device)

    max_date = dates[-1]
    end_bound = (max_date + pd.DateOffset(months=6)).strftime("%Y-%m-%d")
    split_points = pd.date_range("2018-01-01", end_bound, freq="6MS")
    embargo = 42
    pred_grid = np.full((T, N), np.nan, dtype=np.float32)

    last_ckpt: dict | None = None
    for i in range(len(split_points) - 1):
        t_s, t_e = pd.Timestamp(split_points[i]), pd.Timestamp(split_points[i + 1])
        test_t = [t for t in range(T) if t_s <= dates[t] < t_e]
        if not test_t:
            continue
        train_end_t = test_t[0] - embargo - 1
        all_tr_t = [t for t in range(train_end_t + 1) if int(Valid_label[t].sum()) >= 50]
        if len(all_tr_t) < 120:
            continue

        tr_t, va_t = split_train_val_with_embargo(all_tr_t, embargo_td=embargo, horizon_td=40)

        model = MASTERFactorGateNet(d_feat=len(FEATS), d_mkt=M_t.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)

        best_val, best_state, bad_ep = 1e9, None, 0
        for _ep in range(20):
            model.train()
            perm = np.random.permutation(tr_t)
            for b_start in range(0, len(perm), 64):
                b_idx = torch.tensor(perm[b_start : b_start + 64], device=device)
                opt.zero_grad()
                p = model(X_t[b_idx], M_t[b_idx], ~V_t[b_idx])
                loss = batched_topk_ic_loss(p, Y_t[b_idx], V_t[b_idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.inference_mode():
                va_idx = torch.tensor(va_t, device=device)
                pv = model(X_t[va_idx], M_t[va_idx], ~V_t[va_idx])
                v_loss = float(batched_topk_ic_loss(pv, Y_t[va_idx], V_t[va_idx]).item())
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
            te_idx = torch.tensor(test_t, device=device)
            pt = model(X_t[te_idx], M_t[te_idx], ~A_t[te_idx]).cpu().numpy()
            pred_grid[test_t] = pt
        last_ckpt = {
            "state_dict": best_state if best_state is not None else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "mono_spec": MONO_SPEC,
            "mkt_cols": mkt_cols,
            "train_start_date": TRAIN_START_DATE,
            "fold_start": t_s.strftime("%Y-%m-%d"),
            "train_end_date": dates[train_end_t].strftime("%Y-%m-%d"),
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        print(f"  [MASTER-Gate] Fold {t_s.strftime('%Y-%m-%d')}..{t_e.strftime('%Y-%m-%d')} (val={best_val:.4f}, {time.time()-t0:.1f}s)", flush=True)

    oos_mask = df["date"] >= "2018-01-01"
    out = df.loc[oos_mask, ["date", "symbol", "fwd_open_40"]].copy()
    out["pred_master_gate"] = pred_grid[ti[oos_mask.to_numpy()], si[oos_mask.to_numpy()]]
    _atomic_to_parquet(out, args.output)

    if last_ckpt is not None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        tmp_pt = MODELS_DIR / f"master_gate.pt.{os.getpid()}.tmp"
        torch.save(last_ckpt, tmp_pt)
        tmp_pt.replace(MODELS_DIR / "master_gate.pt")
        print(f"[MASTER-Gate] Saved latest checkpoint to {MODELS_DIR / 'master_gate.pt'} (fold_start={last_ckpt['fold_start']})")

    s = out.dropna().copy()
    s["rk"] = s.groupby("date")["pred_master_gate"].rank(ascending=False, method="first")
    s["rk_b"] = s.groupby("date")["pred_master_gate"].rank(ascending=True, method="first")
    top15 = s[s["rk"] <= 15].groupby("date")["fwd_open_40"].mean().mean() * (252.0 / 40.0) * 100
    bot15 = s[s["rk_b"] <= 15].groupby("date")["fwd_open_40"].mean().mean() * (252.0 / 40.0) * 100
    print(f"[MASTER-Gate H=40] Top15 Ann={top15:+.2f}%, Bot15 Ann={bot15:+.2f}%, Spread={top15-bot15:+.2f}% in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
