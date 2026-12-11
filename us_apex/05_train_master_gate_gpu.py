"""US Apex Step 3b: Batched 3D GPU MASTER-FactorGate with Differentiable Top-K Portfolio Loss on RTX 4070 Ti SUPER."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, default=Path("~/code/qlib/us_apex_gpu/us_apex_panel.parquet").expanduser())
    parser.add_argument("--mkt", type=Path, default=Path("~/code/qlib/us_apex_gpu/market_state.parquet").expanduser())
    parser.add_argument("--output", type=Path, default=Path("~/code/qlib/us_apex_gpu/pred_master_gate.parquet").expanduser())
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"[MASTER-Gate] Device={device}, {len(FEATS)} aligned features, Batched 3D H=40", flush=True)

    need_cols = ["date", "symbol", "fwd_open_40"] + FEATS
    df = pd.read_parquet(args.panel, columns=need_cols)
    df = df[df["date"] >= "2015-06-01"].sort_values(["date", "symbol"]).reset_index(drop=True)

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

    mkt_df = pd.read_parquet(args.mkt).reindex(dates).ffill().fillna(0.0)
    mkt_cols = [c for c in ["spy_above_sma200", "spy_sma50_200", "spy_mom_20d", "spy_mom_60d", "spy_vol_20d", "spy_vol_60d",
                            "qqq_spy_rel_20d", "qqq_spy_rel_60d", "iwm_spy_rel_20d", "tlt_mom_20d", "gld_mom_20d",
                            "spx_breadth_50", "spx_breadth_200", "spx_cs_disp_20d"] if c in mkt_df.columns]
    mkt_df = mkt_df[mkt_cols]
    mkt_z = ((mkt_df - mkt_df.expanding(20).mean()) / (mkt_df.expanding(20).std().replace(0, 1.0) + 1e-6)).clip(-3.0, 3.0).fillna(0.0)

    X_t = torch.tensor(X_grid, device=device)
    Y_t = torch.tensor(Y_grid, device=device)
    V_t = torch.tensor(Valid_label, device=device)
    A_t = torch.tensor(Active_grid, device=device)
    M_t = torch.tensor(mkt_z.to_numpy(dtype=np.float32), device=device)

    split_points = pd.date_range("2018-01-01", "2027-01-01", freq="6MS")
    embargo = 42
    pred_grid = np.full((T, N), np.nan, dtype=np.float32)

    for i in range(len(split_points) - 1):
        t_s, t_e = pd.Timestamp(split_points[i]), pd.Timestamp(split_points[i + 1])
        test_t = [t for t in range(T) if t_s <= dates[t] < t_e]
        if not test_t:
            continue
        train_end_t = test_t[0] - embargo - 1
        all_tr_t = [t for t in range(train_end_t + 1) if int(Valid_label[t].sum()) >= 50]
        if len(all_tr_t) < 120:
            continue

        n_val = max(30, int(len(all_tr_t) * 0.15))
        tr_t = np.array(all_tr_t[:-n_val], dtype=np.int64)
        va_t = np.array(all_tr_t[-n_val:], dtype=np.int64)

        model = MASTERFactorGateNet(d_feat=len(FEATS), d_mkt=M_t.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)

        best_val, best_state, bad_ep = 1e9, None, 0
        for ep in range(20):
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
        print(f"  [MASTER-Gate] Fold {t_s.strftime('%Y-%m-%d')}..{t_e.strftime('%Y-%m-%d')} (val={best_val:.4f}, {time.time()-t0:.1f}s)", flush=True)

    oos_mask = df["date"] >= "2018-01-01"
    out = df.loc[oos_mask, ["date", "symbol", "fwd_open_40"]].copy()
    out["pred_master_gate"] = pred_grid[ti[oos_mask.to_numpy()], si[oos_mask.to_numpy()]]
    out.to_parquet(args.output, index=False)

    s = out.dropna().copy()
    s["rk"] = s.groupby("date")["pred_master_gate"].rank(ascending=False, method="first")
    s["rk_b"] = s.groupby("date")["pred_master_gate"].rank(ascending=True, method="first")
    top15 = s[s["rk"] <= 15].groupby("date")["fwd_open_40"].mean().mean() * (252.0 / 40.0) * 100
    bot15 = s[s["rk_b"] <= 15].groupby("date")["fwd_open_40"].mean().mean() * (252.0 / 40.0) * 100
    print(f"[MASTER-Gate H=40] Top15 Ann={top15:+.2f}%, Bot15 Ann={bot15:+.2f}%, Spread={top15-bot15:+.2f}% in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
