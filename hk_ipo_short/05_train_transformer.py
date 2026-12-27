#!/usr/bin/env python3
"""
Step 5: Temporal Sequence Transformer (20-day lookback, Pre-LN TransformerEncoder,
Cross-Sectional IC + MSE Loss) trained via Rolling Walk-Forward (2021-2026 OOS)
on Apple MPS / CUDA / CPU, and benchmarked head-to-head against Shallow LightGBM
and a 50/50 Rank-Blended Ensemble (LightGBM + Transformer).
"""
import argparse
import datetime
import inspect
import json
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn

# Reuse exact data loader, LightGBM walk-forward, and backtest engine from 04_train_and_backtest.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
import importlib.util

spec = importlib.util.spec_from_file_location("bt04", os.path.join(BASE_DIR, "04_train_and_backtest.py"))
bt04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bt04)

OUT_DIR = os.path.join(BASE_DIR, "output")
MODEL_CKPT_PATH = os.path.join(OUT_DIR, "tf_live_models.pt")
TARGET_VERSION = "v2_shortable_clip"
FEATURES = bt04.FEATURES
SEQ_LEN = 20


def _atomic_json_dump(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=float)
    os.replace(tmp_path, path)


def _save_live_models(models, seeds, trained_as_of, path=None):
    path = path or MODEL_CKPT_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "target_version": TARGET_VERSION,
        "features": list(FEATURES),
        "seq_len": SEQ_LEN,
        "trained_as_of": str(trained_as_of),
        "seeds": list(seeds),
        "state_dicts": [
            {k: v.detach().cpu() for k, v in m.state_dict().items()}
            for m in models
        ],
    }
    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _load_live_models(device, infer_date=None, path=None):
    path = path or MODEL_CKPT_PATH
    if not os.path.isfile(path):
        return None
    try:
        load_kwargs = {"map_location": "cpu"}
        if "weights_only" in inspect.signature(torch.load).parameters:
            load_kwargs["weights_only"] = True
        ckpt = torch.load(path, **load_kwargs)
    except Exception:
        return None
    if not isinstance(ckpt, dict):
        return None
    if ckpt.get("target_version") != TARGET_VERSION:
        return None
    if ckpt.get("features") != list(FEATURES) or ckpt.get("seq_len") != SEQ_LEN:
        return None
    trained_as_of = ckpt.get("trained_as_of")
    if infer_date is not None and trained_as_of:
        try:
            if pd.Timestamp(infer_date) < pd.Timestamp(trained_as_of):
                print(f"  Cached Transformer (trained_as_of={trained_as_of}) is newer than infer_date={infer_date}; skipping cache to avoid look-ahead.")
                return None
        except Exception:
            pass
    state_dicts = ckpt.get("state_dicts")
    if not isinstance(state_dicts, list) or len(state_dicts) == 0:
        return None
    models = []
    try:
        for sd in state_dicts:
            m = TemporalAlphaTransformer(n_feat=len(FEATURES), seq_len=SEQ_LEN).to(device)
            m.load_state_dict(sd)
            m.eval()
            models.append(m)
    except Exception:
        return None
    return models, trained_as_of


def build_transformer_fold_masks(
    df: pd.DataFrame,
    has_seq: np.ndarray,
    *,
    train_end: pd.Timestamp,
    val_start: pd.Timestamp,
    val_end: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct walk-forward `(tr_mask, va_mask, te_mask)` purging long-suspended rows whose actual
    resumption/settlement `exit_date_20d` crosses into `>= val_start` (for train) or `>= test_start` (for val)."""
    if "exit_date_20d" in df.columns:
        exit_ts = pd.to_datetime(df["exit_date_20d"].replace("", pd.NA), errors="coerce")
        tr_no_leak = exit_ts.isna() | (exit_ts < val_start)
        va_no_leak = exit_ts.isna() | (exit_ts < test_start)
    else:
        tr_no_leak = True
        va_no_leak = True

    base_elig = df["liquid"] & (df["is_shortable"] == 1) & has_seq & df["target_clip"].notna()
    tr_mask = ((df["date"] <= train_end) & tr_no_leak & base_elig).to_numpy(dtype=bool)
    va_mask = ((df["date"] >= val_start) & (df["date"] <= val_end) & va_no_leak & base_elig).to_numpy(dtype=bool)
    te_mask = ((df["date"] >= test_start) & (df["date"] <= test_end) & df["liquid"] & has_seq).to_numpy(dtype=bool)
    return tr_mask, va_mask, te_mask


def build_transformer_live_masks(
    df: pd.DataFrame,
    has_seq: np.ndarray,
    *,
    latest_dt: pd.Timestamp,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct `--infer-only` live bootstrap `(tr_live_mask, va_live_mask)` purging cross-boundary resumptions."""
    val_end = latest_dt - pd.Timedelta(days=45)
    val_start = val_end - pd.Timedelta(days=135)
    train_end = val_start - pd.Timedelta(days=45)

    if "exit_date_20d" in df.columns:
        exit_ts = pd.to_datetime(df["exit_date_20d"].replace("", pd.NA), errors="coerce")
        tr_no_leak = exit_ts.notna() & (exit_ts < val_start)
        va_no_leak = exit_ts.notna() & (exit_ts <= latest_dt)
    else:
        tr_no_leak = True
        va_no_leak = True

    base_elig = df["liquid"] & (df["is_shortable"] == 1) & has_seq & df["target_clip"].notna()
    tr_live_mask = ((df["date"] <= train_end) & tr_no_leak & base_elig).to_numpy(dtype=bool)
    va_live_mask = ((df["date"] >= val_start) & (df["date"] <= val_end) & va_no_leak & base_elig).to_numpy(dtype=bool)
    return tr_live_mask, va_live_mask


def _prepare_live_columns(df):
    """Ensure causal `liquid` and V1/V2 target columns exist (matching 04_train_and_backtest.py)."""
    return bt04.add_causal_targets(df)


def _write_live_ensemble_outputs(
    live_lgb_df,
    latest_dt,
    models_trained_as_of,
    device_str,
    update_summary_only=False,
):
    os.makedirs(OUT_DIR, exist_ok=True)
    live_food = live_lgb_df[live_lgb_df["is_food18"] == 1].sort_values("live_ens_rank")
    live_food.to_csv(os.path.join(OUT_DIR, "live_signals_food18_ensemble.csv"), index=False)

    live_liq = live_lgb_df[
        (live_lgb_df["turnover_20d_hkd"] >= bt04.MIN_TURNOVER_HKD)
        & (live_lgb_df["days_since_ipo"] >= 20)
        & (live_lgb_df["is_stale_quote"] == 0)
        & live_lgb_df["live_ens_rank"].notna()
    ]
    live_liq.sort_values("live_ens_rank", ascending=False).head(15).to_csv(
        os.path.join(OUT_DIR, "live_top15_long_ensemble.csv"), index=False
    )
    bt04.select_live_short_candidates(
        live_liq, "live_ens_rank", n=bt04.LIVE_SHORT_EXPORT_N, max_ipo_days=bt04.YOUNG_IPO_MAX_DAYS
    ).to_csv(os.path.join(OUT_DIR, "live_top15_short_ensemble.csv"), index=False)
    bt04.export_live_signals_all(
        live_lgb_df, OUT_DIR, filename="live_signals_all_ensemble.csv", sort_col="live_ens_rank"
    )

    # Keep LightGBM-only CSVs synchronized on the exact same latest_dt
    live_lgb_df[live_lgb_df["is_food18"] == 1].sort_values("live_score_lgb").to_csv(
        os.path.join(OUT_DIR, "live_signals_food18.csv"), index=False
    )
    live_lgb_liq = live_lgb_df[
        (live_lgb_df["turnover_20d_hkd"] >= bt04.MIN_TURNOVER_HKD)
        & (live_lgb_df["days_since_ipo"] >= 20)
        & (live_lgb_df["is_stale_quote"] == 0)
    ]
    live_lgb_liq.sort_values("live_score_lgb", ascending=False).head(15).to_csv(
        os.path.join(OUT_DIR, "live_top15_long.csv"), index=False
    )
    bt04.select_live_short_candidates(
        live_lgb_liq, "live_score_lgb", n=bt04.LIVE_SHORT_EXPORT_N, max_ipo_days=bt04.YOUNG_IPO_MAX_DAYS
    ).to_csv(os.path.join(OUT_DIR, "live_top15_short.csv"), index=False)
    bt04.export_live_signals_all(
        live_lgb_df, OUT_DIR, filename="live_signals_all.csv", sort_col="live_score_lgb"
    )

    if update_summary_only:
        lgb_sum_path = os.path.join(OUT_DIR, "summary.json")
        if os.path.isfile(lgb_sum_path):
            with open(lgb_sum_path, "r", encoding="utf-8") as f:
                lgb_sum = json.load(f)
            lgb_sum["live_latest_date"] = str(latest_dt.date())
            lgb_sum.setdefault("latest_date", str(latest_dt.date()))
            _atomic_json_dump(lgb_sum_path, lgb_sum)

        tf_sum_path = os.path.join(OUT_DIR, "transformer_summary.json")
        if os.path.isfile(tf_sum_path):
            with open(tf_sum_path, "r", encoding="utf-8") as f:
                tf_sum = json.load(f)
        else:
            tf_sum = {
                "device": str(device_str),
                "corr_lgb_tf": None,
                "ic_table": {},
                "bt_results": [],
                "yearly_cmp": {},
            }
        tf_sum["live_latest_date"] = str(latest_dt.date())
        tf_sum.setdefault("latest_date", str(latest_dt.date()))
        tf_sum["models_trained_as_of"] = models_trained_as_of
        tf_sum["infer_device"] = str(device_str)
        _atomic_json_dump(tf_sum_path, tf_sum)

    return live_food


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TemporalAlphaTransformer(nn.Module):
    """Compact Pre-LN Temporal Transformer designed for noisy financial panels."""
    def __init__(self, n_feat, seq_len=20, d_model=64, nhead=4, num_layers=2, dropout=0.25):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(n_feat, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, 32),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        # x: [B, T, F] float32
        h = self.input_proj(x) + self.pos_emb
        h = self.encoder(h)
        # Concatenate final-day representation and temporal mean pool
        pooled = torch.cat([h[:, -1, :], h.mean(dim=1)], dim=-1)
        return self.head(pooled).squeeze(-1)


def ic_mse_loss(pred, target):
    """Combined MSE + Cross-Sectional Pearson IC loss."""
    mse = torch.mean((pred - target) ** 2)
    if pred.numel() < 5:
        return mse
    px = pred - pred.mean()
    py = target - target.mean()
    denom = (px.norm() * py.norm()).clamp(min=1e-6)
    corr = torch.sum(px * py) / denom
    return 0.5 * mse + 0.5 * (1.0 - corr)


def build_sequences(df):
    """
    Build causal [N, SEQ_LEN, F] float32 arrays using cross-sectionally z-scored
    daily features (zero future leakage).
    """
    print(f"Building {SEQ_LEN}-day cross-sectionally standardized sequences...")
    df = df.sort_values(["date", "symbol"]).reset_index(drop=True)
    # Vectorized per-date cross-sectional z-score (clipped [-3, 3], NaN -> 0)
    z_mat = np.zeros((len(df), len(FEATURES)), dtype=np.float32)
    grp_indices = df.groupby("date", sort=False).indices
    raw_vals = df[FEATURES].to_numpy(dtype=np.float32, copy=True)
    is_traded_arr = (
        (df["is_traded"].fillna(0.0).to_numpy(dtype=np.float32) >= 0.5)
        if "is_traded" in df.columns
        else np.ones(len(df), dtype=bool)
    )

    for idxs in grp_indices.values():
        sub = raw_vals[idxs]
        # Compute daily cross-sectional median/std strictly on active tradable stocks (exclude ffill zombies!)
        act = is_traded_arr[idxs]
        ref_sub = sub[act] if int(act.sum()) >= 5 else sub
        med = np.nanmedian(ref_sub, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        ref_filled = np.where(np.isnan(ref_sub), med, ref_sub)
        std = np.std(ref_filled, axis=0)
        safe_std = np.where(std < 1e-6, 1.0, std)
        filled = np.where(np.isnan(sub), med, sub)
        z = np.clip((filled - med) / safe_std, -3.0, 3.0)
        z = np.where(std < 1e-6, 0.0, z)
        z_mat[idxs] = z

    # Build sliding windows per symbol
    seq_tensor = np.zeros((len(df), SEQ_LEN, len(FEATURES)), dtype=np.float32)
    has_seq = np.zeros(len(df), dtype=bool)
    sym_groups = df.groupby("symbol", sort=False).indices
    for idxs in sym_groups.values():
        # Ensure chronological order within symbol
        idxs = np.asarray(idxs)
        n = len(idxs)
        if n < SEQ_LEN:
            continue
        sym_z = z_mat[idxs]
        # sliding_window_view -> shape [n - SEQ_LEN + 1, SEQ_LEN, F]
        win = np.lib.stride_tricks.sliding_window_view(sym_z, SEQ_LEN, axis=0)
        win = np.transpose(win, (0, 2, 1))  # [M, SEQ_LEN, F]
        valid_idxs = idxs[SEQ_LEN - 1:]
        seq_tensor[valid_idxs] = win
        has_seq[valid_idxs] = True

    print(f"  Built sequences: {has_seq.sum():,}/{len(df):,} rows valid (shape={seq_tensor.shape})")
    return df, seq_tensor, has_seq


def train_one_fold(X_tr, y_tr, dates_tr, X_val, y_val, dates_val, device, seed=42, epochs=16):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TemporalAlphaTransformer(n_feat=X_tr.shape[-1], seq_len=X_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Group training indices by date; batch 12 trading days into a single MPS forward pass!
    uniq_tr_dates = np.unique(dates_tr)
    date_to_idx = {d: np.where(dates_tr == d)[0] for d in uniq_tr_dates}
    valid_dates = [d for d in uniq_tr_dates if len(date_to_idx[d]) >= 15]

    uniq_val_dates = np.unique(dates_val)
    val_date_idx = {d: np.where(dates_val == d)[0] for d in uniq_val_dates if np.sum(dates_val == d) >= 10}
    # Pre-stack val arrays for single batched inference per epoch
    val_all_idx = np.concatenate(list(val_date_idx.values())) if val_date_idx else np.array([], dtype=int)
    val_slices = []
    pos = 0
    for idx in val_date_idx.values():
        val_slices.append((pos, pos + len(idx)))
        pos += len(idx)

    best_ic = -999.0
    best_state = None
    patience = 4
    no_imp = 0
    days_per_batch = 12

    for ep in range(epochs):
        model.train()
        rng = np.random.default_rng(seed + ep)
        shuffled = rng.permutation(valid_dates)
        for i in range(0, len(shuffled), days_per_batch):
            batch_days = shuffled[i:i + days_per_batch]
            day_idxs = [date_to_idx[d] for d in batch_days]
            cat_idx = np.concatenate(day_idxs)
            xb = torch.from_numpy(X_tr[cat_idx]).float().to(device)
            yb = torch.from_numpy(y_tr[cat_idx]).float().to(device)

            opt.zero_grad()
            preds = model(xb)
            # Compute exact per-day IC + MSE loss inside the single GPU batch
            losses = []
            off = 0
            for idx in day_idxs:
                n = len(idx)
                losses.append(ic_mse_loss(preds[off:off + n], yb[off:off + n]))
                off += n
            loss = torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        scheduler.step()

        # Fast batched validation Rank IC
        model.eval()
        val_ics = []
        if len(val_all_idx) > 0:
            v_preds = predict_batched(model, X_val[val_all_idx], device, batch_size=4096)
            v_y = y_val[val_all_idx]
            for s0, s1 in val_slices:
                ic = spearmanr(v_preds[s0:s1], v_y[s0:s1])[0]
                if not np.isnan(ic):
                    val_ics.append(ic)
        mean_val_ic = float(np.mean(val_ics)) if val_ics else -1.0
        if mean_val_ic > best_ic:
            best_ic = mean_val_ic
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_ic


def predict_batched(model, X, device, batch_size=2048):
    model.eval()
    preds = np.empty(len(X), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size]).float().to(device)
            preds[i:i + batch_size] = model(xb).cpu().numpy()
    return preds


def main():
    from zoneinfo import ZoneInfo

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--as-of",
        default=datetime.datetime.now(ZoneInfo("Asia/Hong_Kong")).date().isoformat(),
        help="As-of date YYYY-MM-DD",
    )
    parser.add_argument("--infer-only", action="store_true", help="Fast daily inference using cached Transformer weights")
    args = parser.parse_args()

    t0 = time.time()
    device = get_device()
    print(f"Running Temporal Transformer on device: {device}")

    df = bt04.load_from_qlib(as_of=args.as_of)

    if args.infer_only:
        print("\n[Infer-Only] Preparing causal columns & 20-day sequences for latest trading day...")
        df = _prepare_live_columns(df)
        df, seq_tensor, has_seq = build_sequences(df)
        latest_dt = df["date"].max()
        recent_mask = (df["date"] == latest_dt) & has_seq
        recent_idx = np.where(recent_mask)[0]

        ckpt_exists_newer = False
        if os.path.isfile(MODEL_CKPT_PATH):
            try:
                _kw = {"map_location": "cpu"}
                if "weights_only" in inspect.signature(torch.load).parameters:
                    _kw["weights_only"] = True
                _raw = torch.load(MODEL_CKPT_PATH, **_kw)
                _tas = _raw.get("trained_as_of") if isinstance(_raw, dict) else None
                if _tas and pd.Timestamp(latest_dt) < pd.Timestamp(_tas):
                    ckpt_exists_newer = True
            except Exception:
                pass

        loaded = _load_live_models(device, infer_date=latest_dt)
        if loaded is not None:
            live_models, trained_as_of = loaded
            age_days = (latest_dt - pd.Timestamp(trained_as_of)).days if trained_as_of else None
            print(f"  Loaded cached Transformer weights (trained_as_of={trained_as_of}, age={age_days}d, n_models={len(live_models)})")
            live_tf_preds = [predict_batched(m, seq_tensor[recent_idx], device) for m in live_models]
        else:
            if ckpt_exists_newer:
                print("  Existing checkpoint is newer than historical --as-of; bootstrapping temporary live fold without overwriting cache...")
            else:
                print("  No compatible tf_live_models.pt found; bootstrapping live 2-seed fold only...")
            tr_live_mask, va_live_mask = build_transformer_live_masks(df, has_seq, latest_dt=latest_dt)
            tr_idx, va_idx = np.where(tr_live_mask)[0], np.where(va_live_mask)[0]
            live_models = []
            live_tf_preds = []
            seeds = [42, 1024]
            for s in seeds:
                m_live, _ = train_one_fold(
                    seq_tensor[tr_idx], (df["target_clip"].values[tr_idx] * 3.0).astype(np.float32), df["date"].values[tr_idx],
                    seq_tensor[va_idx], (df["target_clip"].values[va_idx] * 3.0).astype(np.float32), df["date"].values[va_idx],
                    device=device, seed=s + int(latest_dt.year), epochs=16,
                )
                live_models.append(m_live)
                live_tf_preds.append(predict_batched(m_live, seq_tensor[recent_idx], device))
            trained_as_of = str(latest_dt.date())
            if not ckpt_exists_newer:
                _save_live_models(live_models, seeds, trained_as_of)

        live_lgb_df, _ = bt04.generate_live_signals(df)
        tf_map = dict(zip(df.loc[recent_idx, "symbol"], np.mean(live_tf_preds, axis=0)))
        live_lgb_df["live_score_tf"] = live_lgb_df["symbol"].map(tf_map)
        live_lgb_df["live_ens_rank"] = (2.0 / 3.0) * bt04.cs_rank_pct(live_lgb_df["live_score_lgb"]) + (1.0 / 3.0) * bt04.cs_rank_pct(live_lgb_df["live_score_tf"])

        live_food = _write_live_ensemble_outputs(
            live_lgb_df,
            latest_dt,
            models_trained_as_of=trained_as_of,
            device_str=str(device),
            update_summary_only=True,
        )
        print(f"\n=== Live Food18 Ensemble Signals ({latest_dt.date()}) ===")
        print(live_food[["symbol", "name", "close", "is_shortable", "live_score_lgb", "live_score_tf", "live_ens_rank", "live_prob_squeeze"]].to_string(index=False))
        print(f"\nInfer-only done in {time.time() - t0:.1f}s -> latest_date={latest_dt.date()}")
        return
    # Run exact same LightGBM + Ridge walk-forward first so predictions align 1-to-1
    print("\n[1/3] Running LightGBM + Ridge + SqueezeGuard baseline walk-forward...")
    df, _ = bt04.fit_predict_walk_forward(df)

    print("\n[2/3] Building 20-day causal sequences & training Temporal Transformer (2021-present OOS)...")
    df, seq_tensor, has_seq = build_sequences(df)
    df["has_seq"] = has_seq
    df["pred_tf"] = np.nan

    max_yr = int(df["date"].dt.year.max())
    test_years = list(range(2021, max_yr + 1))
    for yr in test_years:
        # Strict 45-day embargo before test year; last ~5 months of train window used as val for early stopping
        val_end = pd.Timestamp(f"{yr - 1}-11-15")
        val_start = pd.Timestamp(f"{yr - 1}-06-15")
        train_end = pd.Timestamp(f"{yr - 1}-05-01")  # 45-day embargo between train and val too!
        test_start = pd.Timestamp(f"{yr}-01-01")
        test_end = pd.Timestamp(f"{yr}-12-31")

        tr_mask, va_mask, te_mask = build_transformer_fold_masks(
            df,
            has_seq,
            train_end=train_end,
            val_start=val_start,
            val_end=val_end,
            test_start=test_start,
            test_end=test_end,
        )

        tr_idx = np.where(tr_mask)[0]
        va_idx = np.where(va_mask)[0]
        te_idx = np.where(te_mask)[0]
        if len(tr_idx) < 300 or len(te_idx) == 0:
            continue

        # Multi-seed ensemble (2 seeds per fold) to reduce Transformer initialization variance
        fold_preds = []
        val_ics = []
        for s in [42, 1024]:
            model, v_ic = train_one_fold(
                seq_tensor[tr_idx], (df["target_clip"].values[tr_idx] * 3.0).astype(np.float32), df["date"].values[tr_idx],
                seq_tensor[va_idx], (df["target_clip"].values[va_idx] * 3.0).astype(np.float32), df["date"].values[va_idx],
                device=device, seed=s + yr, epochs=18,
            )
            fold_preds.append(predict_batched(model, seq_tensor[te_idx], device))
            val_ics.append(v_ic)

        df.iloc[te_idx, df.columns.get_loc("pred_tf")] = np.mean(fold_preds, axis=0)

        eval_te = df.iloc[te_idx]
        eval_te = eval_te[eval_te["fwd_excess_20d"].notna()]
        ic_tf = eval_te.groupby("date").apply(
            lambda g: spearmanr(g["pred_tf"], g["fwd_excess_20d"])[0] if len(g) >= 10 else np.nan
        ).mean()
        ic_lgb = eval_te.groupby("date").apply(
            lambda g: spearmanr(g["pred_tab_v2"], g["fwd_excess_20d"])[0] if len(g) >= 10 else np.nan
        ).mean()
        print(f"  OOS {yr}: val_IC={np.mean(val_ics):+.4f} | Test RankIC: Transformer={ic_tf:+.4f}, TabularV2={ic_lgb:+.4f}")

    # Tri-Model Champion Ensemble: 2/3 Tabular V2 (Ridge+LGB) + 1/3 Temporal Transformer (20D)
    df["rank_tab"] = df.groupby("date")["pred_tab_v2"].transform(bt04.cs_rank_pct)
    df["rank_tf"] = df.groupby("date")["pred_tf"].transform(bt04.cs_rank_pct)
    df["pred_ens_v2"] = (2.0 / 3.0) * df["rank_tab"] + (1.0 / 3.0) * df["rank_tf"]
    df["pred_ens_50_50"] = 0.5 * df["rank_tab"] + 0.5 * df["rank_tf"]

    print("\n[3/3] Head-to-Head Evaluation (2021-2026 OOS)...")
    oos = df[(df["date"] >= "2021-01-01") & df["liquid"] & df["fwd_excess_20d"].notna() & df["pred_tf"].notna()]
    corr_lgb_tf = oos.groupby("date").apply(
        lambda g: spearmanr(g["pred_tab_v2"], g["pred_tf"])[0] if len(g) >= 10 else np.nan
    ).mean()
    print(f"  Avg Daily Rank Correlation (TabularV2 vs Transformer): {corr_lgb_tf:+.3f}")

    ic_table = {}
    for col, name in [
        ("pred_ridge", "Ridge (Shortable Clipped)"),
        ("pred_lgb", "Shallow LightGBM (Shortable)"),
        ("pred_tab_v2", "V2 Tabular Dual-Target"),
        ("pred_tf", "Temporal Transformer V2 (20D)"),
        ("pred_ens_v2", "V2 Tri-Model (2/3 Tab + 1/3 TF)"),
    ]:
        dic = oos.groupby("date").apply(
            lambda g, _c=col: spearmanr(g[_c], g["fwd_excess_20d"])[0] if g[_c].notna().sum() >= 10 else np.nan
        ).dropna()
        ic_table[name] = {
            "mean_ic": round(float(dic.mean()), 4),
            "icir": round(float(dic.mean() / (dic.std() + 1e-8)), 3),
            "pos_ic_pct": round(float((dic > 0).mean() * 100), 1),
        }
        print(f"  {name:32s}: RankIC={dic.mean():+.4f} | ICIR={dic.mean()/(dic.std()+1e-8):+.3f} | PosIC={(dic>0).mean()*100:4.1f}%")

    aligned_filter = lambda d: d["has_seq"]
    v2_kw = dict(
        top_k=bt04.DEFAULT_SHORT_K,
        long_mode="bench",
        max_ipo_days=bt04.YOUNG_IPO_MAX_DAYS,
        buffer_mult=bt04.HOLD_BUFFER_MULT,
        real_turnover=True,
        sub_filter=aligned_filter,
    )
    bt_configs = [
        ("V2 Tri-Model + 2800.HK Hedge (8% Fee)", "pred_ens_v2", False, {**v2_kw, "borrow_fee_annual": 0.08}),
        ("V2 Tri-Model + 2800.HK (12% Stress)", "pred_ens_v2", False, {**v2_kw, "borrow_fee_annual": 0.12}),
        ("V2 Tri-Model + SqueezeGuard (8% Fee)", "pred_ens_v2", True, {**v2_kw, "borrow_fee_annual": 0.08}),
        ("V2 Temporal Transformer (20D) + 2800.HK", "pred_tf", False, {**v2_kw, "borrow_fee_annual": 0.08}),
        ("V2 Tabular (Ridge+LGB) + 2800.HK", "pred_tab_v2", False, {**v2_kw, "borrow_fee_annual": 0.08}),
        ("Legacy: Tri-Model IPO L/S (No 2800.HK)", "pred_ens_v2", False, {"top_k": 10, "long_mode": "ipo_topk", "real_turnover": True, "sub_filter": aligned_filter}),
    ]

    bt_results = []
    bt_map = {}
    print("\n=== Realistic V2 20D Rebalance Backtest (Aligned has_seq, 2800.HK Hedge + Real Turnover) ===")
    for label, col, sq, kw in bt_configs:
        bt = bt04.run_rebalance_backtest(df, col, use_squeeze_guard=sq, **kw)
        bt_map[label] = bt
        s_ls = bt04.perf_stats(bt["ls_net"])
        s_l = bt04.perf_stats(bt["long_net"])
        s_s = bt04.perf_stats(bt["short_net"])
        sq_hit = round(float(bt["short_squeeze_rate"].mean() * 100), 1)
        bt_results.append({
            "strategy": label,
            "ls_net": s_ls,
            "long_net": s_l,
            "short_net": s_s,
            "sq_hit_pct": sq_hit,
        })
        print(
            f"  {label:40s} | L/S Net: Ann={s_ls['ann_ret_pct']:+5.1f}% Sh={s_ls['sharpe']:+4.2f} DD={s_ls['max_dd_pct']:+5.1f}% Win={s_ls['win_rate_pct']:4.1f}% "
            f"| Long={s_l['ann_ret_pct']:+5.1f}% Short={s_s['ann_ret_pct']:+5.1f}% | SqHit={sq_hit}%"
        )

    # Year-by-year breakdown for V2 Champion
    yearly_cmp = {}
    print("\n=== Year-by-Year L/S Net Return: TabularV2 vs TransformerV2 vs Tri-Model V2 ===")
    for yr in test_years:
        r_lgb = ((1 + bt_map["V2 Tabular (Ridge+LGB) + 2800.HK"].query("year == @yr")["ls_net"]).prod() - 1) * 100
        r_tf = ((1 + bt_map["V2 Temporal Transformer (20D) + 2800.HK"].query("year == @yr")["ls_net"]).prod() - 1) * 100
        r_ens = ((1 + bt_map["V2 Tri-Model + 2800.HK Hedge (8% Fee)"].query("year == @yr")["ls_net"]).prod() - 1) * 100
        r_ens_sq = ((1 + bt_map["V2 Tri-Model + SqueezeGuard (8% Fee)"].query("year == @yr")["ls_net"]).prod() - 1) * 100
        yearly_cmp[yr] = {
            "lgb": round(float(r_lgb), 1),
            "tf": round(float(r_tf), 1),
            "ens": round(float(r_ens), 1),
            "ens_sq": round(float(r_ens_sq), 1),
        }
        print(f"  {yr}: TabV2={r_lgb:+6.1f}% | TF_V2={r_tf:+6.1f}% | TriModel_8%={r_ens:+6.1f}% | TriModel_SqGuard={r_ens_sq:+6.1f}%")

    phase20_summary = {
        "v2_tri_8pct": bt04.eval_20_phases(df, "pred_ens_v2", **{**v2_kw, "borrow_fee_annual": 0.08}),
        "v2_tri_12pct": bt04.eval_20_phases(df, "pred_ens_v2", **{**v2_kw, "borrow_fee_annual": 0.12}),
        "v2_tri_15pct": bt04.eval_20_phases(df, "pred_ens_v2", **{**v2_kw, "borrow_fee_annual": 0.15}),
        "v2_tab_8pct": bt04.eval_20_phases(df, "pred_tab_v2", **{**v2_kw, "borrow_fee_annual": 0.08}),
    }
    p8 = phase20_summary["v2_tri_8pct"]
    print(f"\n=== 20-Phase Robustness (V2 Tri-Model 8% Fee): ALL Ann={p8.get('ann_ret_pct')}% Sh={p8.get('sharpe')} DD={p8.get('max_dd_pct')}% | 21-25 Ann={p8.get('ann_2021_2025_pct')}% Sh={p8.get('sharpe_2021_2025')} ===")

    # Live Transformer + Ensemble predictions strictly aligned on latest_dt (purged via build_transformer_live_masks!)
    latest_dt = df["date"].max()
    tr_live_mask, va_live_mask = build_transformer_live_masks(df, has_seq, latest_dt=latest_dt)
    tr_idx, va_idx = np.where(tr_live_mask)[0], np.where(va_live_mask)[0]

    recent_mask = (df["date"] == latest_dt) & has_seq
    recent_idx = np.where(recent_mask)[0]

    live_models = []
    live_tf_preds = []
    live_seeds = [42, 1024]
    for s in live_seeds:
        m_live, _ = train_one_fold(
            seq_tensor[tr_idx], (df["target_clip"].values[tr_idx] * 3.0).astype(np.float32), df["date"].values[tr_idx],
            seq_tensor[va_idx], (df["target_clip"].values[va_idx] * 3.0).astype(np.float32), df["date"].values[va_idx],
            device=device, seed=s + int(latest_dt.year), epochs=16,
        )
        live_models.append(m_live)
        live_tf_preds.append(predict_batched(m_live, seq_tensor[recent_idx], device))

    _save_live_models(live_models, live_seeds, str(latest_dt.date()))

    # Merge with live Tabular V2 predictions (same single trading date latest_dt); rank active tradable subset only!
    live_lgb_df, _ = bt04.generate_live_signals(df)
    tf_map = dict(zip(df.loc[recent_idx, "symbol"], np.mean(live_tf_preds, axis=0)))
    live_lgb_df["live_score_tf"] = live_lgb_df["symbol"].map(tf_map)
    act_live = live_lgb_df["is_stale_quote"] == 0 if "is_stale_quote" in live_lgb_df.columns else pd.Series(True, index=live_lgb_df.index)
    live_lgb_df["live_ens_rank"] = np.nan
    if bool(act_live.any()):
        live_lgb_df.loc[act_live, "live_ens_rank"] = (
            (2.0 / 3.0) * bt04.cs_rank_pct(live_lgb_df.loc[act_live, "live_score_lgb"])
            + (1.0 / 3.0) * bt04.cs_rank_pct(live_lgb_df.loc[act_live, "live_score_tf"])
        )

    from cn_data_hub import io as hub_io

    hub_io.write_csv_atomic(os.path.join(OUT_DIR, "backtest_tf_all.csv"), bt_map["V2 Temporal Transformer (20D) + 2800.HK"], index=False)
    hub_io.write_csv_atomic(os.path.join(OUT_DIR, "backtest_ens_all.csv"), bt_map["V2 Tri-Model + 2800.HK Hedge (8% Fee)"], index=False)
    hub_io.write_csv_atomic(os.path.join(OUT_DIR, "backtest_ens_sq_all.csv"), bt_map["V2 Tri-Model + SqueezeGuard (8% Fee)"], index=False)
    _, ens_trades = bt04.run_rebalance_backtest(
        df,
        "pred_ens_v2",
        use_squeeze_guard=False,
        return_trades=True,
        **{**v2_kw, "borrow_fee_annual": 0.08},
    )
    hub_io.write_csv_atomic(os.path.join(OUT_DIR, "backtest_trades_ens.csv"), ens_trades, index=False)
    live_food = _write_live_ensemble_outputs(
        live_lgb_df,
        latest_dt,
        models_trained_as_of=str(latest_dt.date()),
        device_str=str(device),
        update_summary_only=False,
    )
    print(f"\n=== Live Food18 Ensemble Signals ({latest_dt.date()}) ===")
    print(live_food[["symbol", "name", "close", "is_shortable", "live_score_lgb", "live_score_tf", "live_ens_rank", "live_prob_squeeze"]].to_string(index=False))

    _atomic_json_dump(os.path.join(OUT_DIR, "transformer_summary.json"), {
        "strategy_version": "v2_2800_hedge",
        "device": str(device),
        "latest_date": str(latest_dt.date()),
        "live_latest_date": str(latest_dt.date()),
        "models_trained_as_of": str(latest_dt.date()),
        "elapsed_sec": round(time.time() - t0, 1),
        "corr_lgb_tf": round(float(corr_lgb_tf), 3),
        "ic_table": ic_table,
        "bt_results": bt_results,
        "yearly_cmp": yearly_cmp,
        "phase20_summary": phase20_summary,
    })
    lgb_sum_path = os.path.join(OUT_DIR, "summary.json")
    if os.path.isfile(lgb_sum_path):
        with open(lgb_sum_path, "r", encoding="utf-8") as f:
            lgb_sum = json.load(f)
        lgb_sum["latest_date"] = str(latest_dt.date())
        lgb_sum["live_latest_date"] = str(latest_dt.date())
        _atomic_json_dump(lgb_sum_path, lgb_sum)
    print(f"\nDone in {time.time() - t0:.1f}s -> saved to {OUT_DIR}/transformer_summary.json")


if __name__ == "__main__":
    main()
